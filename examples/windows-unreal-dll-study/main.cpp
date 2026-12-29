// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "frames.hpp"
#include "gpu.hpp"
#include "unwind.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {

void require(bool pass, const char* message)
{
    if (!pass) {
        throw std::runtime_error(message);
    }
}

Options parse(int argc, char** argv)
{
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto next = [&]() -> std::string {
            require(++i < argc, "missing option value");
            return argv[i];
        };
        auto number = [&](unsigned maximum) {
            const auto text = next();
            unsigned n = 0;
            const auto end = text.data() + text.size();
            const auto result = std::from_chars(text.data(), end, n);
            require(result.ec == std::errc() && result.ptr == end &&
                    n && n <= maximum, "invalid numeric option");
            return n;
        };
        if (flag == "--workspace") opt.workspace = next();
        else if (flag == "--samples") opt.samples = next();
        else if (flag == "--train") opt.training = next();
        else if (flag == "--expect-fallback") opt.fallback = true;
        else if (flag == "--only") opt.only = next();
        else if (flag == "--pipeline") opt.pipeline = next();
        else if (flag == "--consumer") opt.consumer = next();
        else if (flag == "--banks") opt.banks = number(4);
        else if (flag == "--threads") opt.threads = number(64);
        else if (flag == "--frames") opt.frames = number(1000000);
        else if (flag == "--events") opt.events = number(10000000);
        else if (flag == "--repeat") opt.repeat = number(10000);
        else if (flag == "--hz") opt.hz = number(1000);
        else if (flag == "--preset") opt.preset = number(2);
        else if (flag == "--subset") opt.subset = number(1000000);
        else if (flag == "--expect") opt.expect = number(INT32_MAX);
        else if (flag == "--packed") opt.packed = true;
        else if (flag == "--large-pages") opt.large = true;
        else if (flag == "--hooks") opt.hooks = true;
        else if (flag == "--require-downsize") opt.downsize = true;
        else if (flag == "--gpu") opt.gpu = true;
        else if (flag == "--chm02") opt.chm02 = opt.gpu = true;
        else throw std::runtime_error("unknown option " + flag);
    }
    require(opt.banks == 2 || opt.banks == 4, "use two or four banks");
    require(opt.hooks + opt.packed + !opt.workspace.empty() <= 1, "conflicting input");
    require(opt.samples.empty() || !opt.workspace.empty(), "samples need a workspace");
    require(opt.training.empty() || (opt.subset && !opt.workspace.empty()),
            "training needs --subset and --workspace");
    require(opt.samples.empty() || !opt.subset || !opt.training.empty(),
            "provide --train SAMPLES for subset tuning on captured input");
    require(opt.samples != "-" || !opt.only.empty(), "streaming needs --only METHOD");
    require(opt.pipeline == "none" || opt.pipeline == "all" || opt.pipeline == "hash",
            "pipeline must be all, hash or none");
    require(opt.pipeline != "hash" || opt.only.empty() || opt.only.rfind("ph-", 0) == 0,
            "selected baseline is excluded from the hash pipeline");
    require(opt.pipeline != "none" || (opt.samples.empty() && !opt.gpu),
            "samples and GPU require the pipeline");
    return opt;
}

template<class T>
std::vector<T> read(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = file.tellg();
    require(size >= 0 && size % sizeof(T) == 0, "missing or partial workspace file");
    std::vector<T> data(size / sizeof(T));
    if (size) {
        file.seekg(0);
        require(bool(file.read(reinterpret_cast<char*>(data.data()), size)), "short read");
    }
    return data;
}

void load(Domain& data, const Options& opt)
{
    const fs::path dir(opt.workspace);
    std::ifstream manifest(dir / "modules.txt");
    std::string line;
    uint64_t high = 0;
    while (std::getline(manifest, line)) {
        Module m{};
        size_t id;
        std::string extra;
        std::istringstream row(line);
        require((row >> m.base >> m.size >> id) && !(row >> extra) &&
                id == data.modules.size() && m.base >= high && m.base &&
                m.base <= UINT64_MAX - m.size, "invalid module range");
        high = m.base + m.size;
        const auto stem = std::to_string(id);
        m.keys = read<uint32_t>(dir / (stem + ".keys"));
        require(!m.keys.empty() && m.keys.back() < m.size &&
                std::adjacent_find(m.keys.begin(), m.keys.end(),
                                  std::greater_equal<>()) == m.keys.end(), "invalid keys");
        for (const auto rva : m.keys) {
            data.flat.push_back(m.base + rva);
        }
        if (!opt.samples.empty() || !opt.training.empty()) {
            auto ranges = read<uint32_t>(dir / (stem + ".ranges"));
            require(ranges.size() == 2 * m.keys.size(), "samples require pdata keys");
            for (size_t i = 0; i < m.keys.size(); ++i) {
                auto end = ranges[2 * i + 1];
                auto limit = i + 1 == m.keys.size() ? m.size : m.keys[i + 1];
                require(m.keys[i] == ranges[2 * i] && end > m.keys[i] && end <= limit,
                        "invalid pdata range");
                data.ends.push_back(m.base + end);
            }
        }
        data.modules.push_back(std::move(m));
    }
    require(manifest.eof() && !data.flat.empty() && data.flat.size() <= INT32_MAX &&
            data.flat == read<uint64_t>(dir / "process-64.keys"), "workspace mismatch");
}

void synthetic(Domain& data, bool packed)
{
    constexpr unsigned count = 131072, modules = 50;
    for (unsigned id = 0; id < modules; ++id) {
        // A common prefix and a geometric progression of image gaps
        // stress projection even when most RVA bits are shared.
        const uint64_t gap = packed || id < 28 ? uint64_t(id) << 20 :
                             uint64_t{1} << (id - 3);
        const uint64_t base = 0x100000000ull + gap;
        Module m{base, 1u << 20, {}};
        for (unsigned i = id; i < count; i += modules) {
            auto rva = 4096 + (i / modules) * 48;
            m.keys.push_back(rva);
            data.flat.push_back(base + rva);
        }
        data.modules.push_back(std::move(m));
    }
}

// Exercise every key, then time identical shuffled orders. Clear stale
// ordinals and validate every result outside the timed intervals.
void measure(const Domain& data, const Lookup& lookup, const Options& opt)
{
    const auto size = static_cast<uint32_t>(data.flat.size());
    VAs queries = data.flat;
    std::mt19937 engine(164);
    std::shuffle(queries.begin(), queries.end(), engine);
    std::vector<uint32_t> slots(size);
    auto validate = [&]() {
        for (size_t i = 0; i < size; ++i) {
            require(slots[i] < size && data.flat[slots[i]] == queries[i],
                    "incorrect lookup ordinal");
        }
    };
    for (bool batch : {false, true}) {
        auto execute = [&]() {
            if (batch) {
                lookup.batch(queries.data(), size, slots.data());
            } else {
                for (size_t i = 0; i < size; ++i) {
                    slots[i] = lookup.scalar(queries[i]);
                }
            }
        };
        std::fill(slots.begin(), slots.end(), UINT32_MAX);
        execute();
        validate();
        std::vector<double> ns;
        for (unsigned i = 0; i < opt.repeat; ++i) {
            std::fill(slots.begin(), slots.end(), UINT32_MAX);
            auto start = Clock::now();
            execute();
            ns.push_back(std::chrono::duration<double, std::nano>(
                Clock::now() - start).count() / size);
            validate();
        }
        std::sort(ns.begin(), ns.end());
        std::cout << (batch ? " batch_ns=" : " scalar_ns=") << ns[ns.size() / 2];
    }
    std::cout << std::endl;
}

} // namespace

uint32_t Domain::resolve(uint64_t pc) const
{
    auto it = std::upper_bound(flat.begin(), flat.end(), pc);
    if (it == flat.begin()) return UINT32_MAX;
    auto slot = static_cast<uint32_t>(it - flat.begin() - 1);
    return pc < ends[slot] ? slot : UINT32_MAX;
}

int main(int argc, char** argv)
try {
#ifdef STUDY_UNWIND
    if (argc >= 2 && std::string(argv[1]) == "--unwind-bench") {
        return unwind::benchmark(argc, argv);
    }
#endif
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "unreal_va_profiler [--workspace DIR | --packed | --hooks]\n"
                  << "  [--samples FILE|-] [--threads N] [--frames N] [--events N]\n"
                  << "  [--hz N] [--banks 2|4] [--consumer p-core|e-core|freq|vcache]\n"
                  << "  [--preset 1|2] [--large-pages] [--subset K [--train FILE]]\n"
                  << "  [--repeat N] [--gpu] [--chm02] [--pipeline all|hash|none]\n"
                  << "  [--only pdata-two-level-bsearch|flat-va64-bsearch|\n"
                  << "          ph-two-level-rva32|ph-unified-downsize64|\n"
                  << "          ph-unified-compactpilot]\n";
#ifdef STUDY_UNWIND
        std::cout << "unreal_va_profiler --unwind-bench [--modules N | --slabs N | --verify]\n"
                  << "  [--threads N] [--events N] [--repeat N]\n";
#endif
        return 0;
    }
    const auto opt = parse(argc, argv);
    if (opt.gpu) {
#ifdef STUDY_CUDA
        if (!Gpu::Available()) {
            std::cerr << "CUDA device unavailable\n";
            return 77;
        }
#else
        throw std::runtime_error("reconfigure with STUDY_CUDA=ON");
#endif
    }

    Domain data;
    if (opt.hooks) discover_hooks(data);
    else if (!opt.workspace.empty()) load(data, opt);
    else synthetic(data, opt.packed);
    require(!opt.expect || opt.expect == data.flat.size(), "unexpected key count");
    std::cout << "modules=" << data.modules.size() << " keys=" << data.flat.size()
              << " threads=" << opt.threads << " banks=" << opt.banks << std::endl;
    VAs subset;
    if (opt.subset) {
        Frame training(data, opt);
        if (opt.training.empty()) {
            training = simulate(data, opt, 0);
        } else {
            std::ifstream file(opt.training);
            std::string line;
            while (std::getline(file, line)) {
                auto slot = data.resolve(parse_sample(line).pc);
                if (slot != UINT32_MAX) {
                    require(training.oracle[slot] != UINT32_MAX, "too many probes");
                    ++training.oracle[slot];
                }
            }
            require(file.eof(), "cannot read training stream");
        }
        std::vector<uint32_t> order;
        for (uint32_t i = 0; i < training.oracle.size(); ++i) {
            if (training.oracle[i]) order.push_back(i);
        }
        require(!order.empty(), "no usable training probes");
        auto n = std::min<size_t>(opt.subset, order.size());
        std::partial_sort(order.begin(), order.begin() + n, order.end(),
            [&](auto a, auto b) {
                return training.oracle[a] == training.oracle[b] ? a < b :
                       training.oracle[a] > training.oracle[b];
            });
        for (size_t i = 0; i < n; ++i) subset.push_back(data.flat[order[i]]);
        std::sort(subset.begin(), subset.end());
    }

    bool ran = false, projected = false, declined = false, pilot = false;
    for (auto method : {Method::Pdata, Method::Flat, Method::Rva32,
                        Method::Downsize64, Method::CompactPilot}) {
        const std::string name = method_name(method);
        if (!opt.only.empty() && name != opt.only) continue;
        std::cout << "method=" << name << std::flush;
        const auto start = Clock::now();
        Lookup lookup(method, data.modules, data.flat, subset, opt.preset, opt.large);
        std::cout << " build_ms=" << std::chrono::duration<double, std::milli>(
            Clock::now() - start).count() << " " << lookup.report();
        if (!lookup.available()) {
            declined = method == Method::Downsize64;
            std::cout << std::endl;
            continue;
        }
        ran = true;
        projected |= method == Method::Downsize64;
        pilot |= method == Method::CompactPilot;
        measure(data, lookup, opt);
        if (opt.pipeline == "none" || (opt.pipeline == "hash" &&
            (method == Method::Pdata || method == Method::Flat))) continue;
        if (opt.samples.empty()) {
            run_frames(data, opt, lookup, nullptr);
        } else if (opt.samples == "-") {
            run_frames(data, opt, lookup, &std::cin);
        } else {
            std::ifstream file(opt.samples);
            require(bool(file), "cannot open samples");
            run_frames(data, opt, lookup, &file);
        }
    }
    require(!opt.fallback || (declined && pilot), "expected CompactPilot fallback");
    require(ran, "no selected method available");
    require(projected || !opt.downsize, "Downsize64 required");
    return 0;
} catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}

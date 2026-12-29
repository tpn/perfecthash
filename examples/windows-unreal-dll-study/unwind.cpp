// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "unwind_index.hpp"
#include "unwind_windows.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>

namespace unwind {
namespace {

struct Config {
    unsigned count = 50, events = 65536, threads = 1, repeat = 5;
    bool slabs = false, verify = false;
};

Config parse(int argc, char** argv)
{
    Config config;
    bool input = false;
    for (int i = 2; i < argc; ++i) {
        const std::string flag = argv[i];
        auto number = [&](unsigned max) {
            if (++i == argc) throw std::runtime_error("missing " + flag + " value");
            const std::string value = argv[i];
            unsigned n;
            const auto end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, n);
            if (result.ec != std::errc() || result.ptr != end || !n || n > max) {
                throw std::runtime_error("invalid " + flag + " value");
            }
            return n;
        };
        if (flag == "--threads") config.threads = number(32);
        else if (flag == "--repeat") config.repeat = number(1000);
        else if (flag == "--events") config.events = number(10000000);
        else if (flag == "--modules" || flag == "--slabs" || flag == "--verify") {
            if (input) throw std::runtime_error("select one unwind workload");
            input = true;
            config.verify = flag == "--verify";
            config.slabs = flag == "--slabs";
            config.count = config.verify ? 3 : number(config.slabs ? 2048 : 1024);
            if (config.count < 2) throw std::runtime_error("need at least two tables");
        } else {
            throw std::runtime_error("unknown unwind option " + flag);
        }
    }
    if (config.threads > 1 && !config.slabs) {
        throw std::runtime_error("use --slabs for threaded queries");
    }
    if (config.threads > config.events) {
        throw std::runtime_error("need at least one query per worker");
    }
    return config;
}

void generate(Images& images, bool nested)
{
    std::mt19937 rng(901);
    uint64_t base = 0x100000000ull;
    for (auto& image : images) {
        base += (uint64_t(rng() % 65535) + 2) << 16;
        image.base = base;
        uint32_t pc = 4096;
        // Adjacent records, short pads, a full 16-byte miss run and a
        // multi-block carry. Every length is valid for packed ARM64.
        constexpr unsigned gaps[] = {0, 8, 12, 16, 4, 20, 16, 8};
        for (unsigned i = 0; i < 128; ++i) {
            pc += gaps[i % 8];
            const auto length = i == 17 ? 832u : 16u + 4u * (i % 11);
            image.ranges.push_back({pc, pc + length});
            image.returns.push_back(pc + 8);
            pc += length;
        }
        if (nested) {
            image.ranges.insert(image.ranges.end(),
                {{16384, 17700}, {16388, 16420}, {16400, 16412}, {16420, 16428},
                 {16640, 16700}, {16900, 17000}, {16950, 17200}, {17600, 17800},
                 // The enclosing record supplies the end before this 8-byte pad.
                 {17640, 17680}, {17808, 17812}});
            image.returns.push_back(16404);
            image.returns.push_back(16980);
            // Exact lower/upper accepted gaps, then one too long.
            image.ranges.insert(image.ranges.end(),
                {{18000, 18024}, {18029, 18040}, {18055, 18070}, {18086, 18100}});
            for (unsigned i = 0; i < 20; ++i) {
                image.ranges.push_back({20000 + 4 * i, 20001 + 4 * i});
            }
        }
    }
}

using Clock = std::chrono::steady_clock;
using Work = std::function<void(size_t, size_t, uint32_t*)>;

// One copy of work per worker, including a private history when requested.
// Exclude thread creation and joining. Measure elapsed wall time from the
// first start to the last finish, including any scheduling skew.
double pass(const Work& work, unsigned threads, Ordinals& out)
{
    auto run = [&](const Work& copy, unsigned id) {
        const auto first = id * out.size() / threads;
        const auto limit = (id + 1) * out.size() / threads;
        const auto start = Clock::now();
        copy(first, limit - first, out.data() + first);
        return std::make_pair(start, Clock::now());
    };
    auto elapsed = [&](auto start, auto end) {
        return std::chrono::duration<double, std::nano>(end - start).count() / out.size();
    };
    if (threads == 1) {
        auto copy = work;
        auto times = run(copy, 0);
        return elapsed(times.first, times.second);
    }

    std::vector<std::thread> workers;
    std::mutex lock;
    std::condition_variable changed;
    unsigned ready = 0;
    bool go = false;
    auto start = Clock::time_point::max(), end = Clock::time_point::min();
    std::exception_ptr error;
    {
        std::unique_lock<std::mutex> guard(lock);
        try {
            for (unsigned id = 0; id < threads; ++id) {
                workers.emplace_back([&, id, copy = work] {
                    std::unique_lock<std::mutex> guard(lock);
                    ++ready;
                    changed.notify_all();
                    changed.wait(guard, [&] { return go; });
                    guard.unlock();
                    try {
                        const auto times = run(copy, id);
                        guard.lock();
                        start = std::min(start, times.first);
                        end = std::max(end, times.second);
                    } catch (...) {
                        guard.lock();
                        error = std::current_exception();
                    }
                });
            }
            changed.wait(guard, [&] { return ready == threads; });
        } catch (...) {
            error = std::current_exception();
        }
        go = true;
    }
    changed.notify_all();
    for (auto& worker : workers) worker.join();
    if (error) std::rethrow_exception(error);
    return elapsed(start, end);
}

struct Trial {
    const char* workload;
    unsigned threads, repeat;
    Ordinals expected;

    void measure(const char* method, const Work& scalar, const Work& batch = {}) const
    {
        Ordinals out(expected.size());
        auto median = [&](const Work& work) {
            std::vector<double> times;
            for (unsigned i = 0; i <= repeat; ++i) {
                std::fill(out.begin(), out.end(), miss - 1);
                auto ns = pass(work, threads, out);
                if (out != expected) {
                    auto it = std::mismatch(out.begin(), out.end(), expected.begin());
                    throw std::runtime_error(std::string(method) + " " + workload +
                        " query " + std::to_string(it.first - out.begin()) +
                        " got " + std::to_string(*it.first) +
                        " expected " + std::to_string(*it.second));
                }
                if (i) times.push_back(ns);
            }
            if (!repeat) return 0.0;
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };
        const auto single = median(scalar);
        const auto bulk = batch ? median(batch) : 0.0;
        if (repeat) {
            std::cout << "workload=" << workload << " threads=" << threads
                      << " queries=" << out.size() << " method=" << method
                      << " scalar_ns=" << single;
            if (batch) std::cout << " batch_ns=" << bulk;
            std::cout << std::endl;
        }
    }
};

template<class Lookup>
Work scalar(const PCs& pcs, Lookup lookup)
{
    return [&, lookup](size_t first, size_t count, uint32_t* out) mutable {
        for (size_t i = 0; i < count; ++i) out[i] = lookup(pcs[first + i]);
    };
}

#ifdef _WIN32
template<class F>
void native_rows(const Native* native, F row)
{
    if (native) {
        row("ntdll-rtl-lookup-null", NativeCursor(*native, false));
        row("ntdll-rtl-lookup-history", NativeCursor(*native, true));
    }
}
#endif

// Pre-pad byte d-1 is the byte d positions behind the entry. Only the last
// five may be NOPs. The preceding function's final byte must be observable
// within the sixteen probes, so a full sixteen-byte gap is rejected.
struct Pad {
    uint32_t image, rva;
    std::array<uint8_t, 16> bytes;
};

uint32_t boundary(const Directory& data, const Boundaries& hash, const Pad& pad)
{
    const auto slot = hash.entry(pad.image, pad.rva);
    if (slot == miss || slot == data.offsets[pad.image]) return miss;
    const auto end = data.prefix_end[slot - 1];
    const auto gap = pad.rva - end;
    if (gap < 5 || gap >= 16) return miss;
    for (unsigned i = 0; i < gap; ++i) {
        if (pad.bytes[i] != 0xcc && (i >= 5 || pad.bytes[i] != 0x90)) return miss;
    }
    // Ordinary .pdata is disjoint. For nested test records locate the
    // latest containing start at the earlier high-water mark.
    const auto previous = data.flat[slot - 1];
    const auto va = data.images[pad.image].base + end;
    return previous.end == va ? slot - 1 : data.local(pad.image, va - 1);
}

template<class Lookup>
uint32_t backward(const Directory& data, const Pad& pad, Lookup& lookup)
{
    const auto base = data.images[pad.image].base;
    for (unsigned d = 1; d <= 16; ++d) {
        const auto byte = pad.bytes[d - 1];
        if (d <= 5 && byte != 0xcc && byte != 0x90) break;
        const auto pc = base + pad.rva - d;
        const auto slot = lookup(pc);
        if (slot != miss) {
            if (d > 5 && data.flat[slot].end == pc + 1) return slot;
            break;
        }
        if (d > 5 && byte != 0xcc) break;
    }
    return miss;
}

struct Study {
    const Config& config;
    const Directory& data;
    Blocks blocks{data};
#if defined(__x86_64__) || defined(_M_X64)
    CheckLeaf simd = has_avx2() ? check_avx2 : check_leaf;
#else
    CheckLeaf simd = check_leaf;
#endif
    Returns calls{data, blocks, simd};
    Boundaries boundaries{data};
    std::unique_ptr<Slabs> slabs{};
#ifdef _WIN32
    const Native* native = nullptr;
#endif

    void queries(const char* name, const PCs& pcs, unsigned threads, unsigned repeat) const
    {
        Trial trial{name, threads, repeat, {}};
        for (auto pc : pcs) trial.expected.push_back(data.oracle(pc));
        // Check the exact stage separately so a broken return index cannot
        // silently turn every hit into a successful block fallback.
        if (!config.slabs || !repeat) {
            Ordinals tags(pcs.size());
            calls.probe_batch(pcs.data(), pcs.size(), tags.data());
            size_t hits = 0;
            for (size_t i = 0; i < pcs.size(); ++i) {
                const auto pc = pcs[i];
                const auto member = std::binary_search(
                    data.returns.begin(), data.returns.end(), pc);
                const auto wanted = member ? trial.expected[i] : miss;
                if (tags[i] != wanted || calls.probe(pc) != wanted) {
                    throw std::runtime_error("incorrect return tag or ordinal");
                }
                hits += member;
            }
            std::cout << "workload=" << name << " callsite_hits=" << hits
                      << " block_fallbacks=" << pcs.size() - hits << std::endl;
        }
        trial.measure("pdata-range-two-level-bsearch",
                      scalar(pcs, [&](auto pc) { return data.two_level(pc); }));
        trial.measure("flat-range-va64-bsearch",
                      scalar(pcs, [&](auto pc) { return data.global(pc); }));
#ifdef _WIN32
        native_rows(native, [&](auto method, auto lookup) {
            trial.measure(method, scalar(pcs, lookup));
        });
#endif
        if (slabs) {
            trial.measure("ph-jitslab-64k",
                scalar(pcs, [&](auto pc) { return slabs->lookup(pc); }),
                [&](size_t first, size_t count, uint32_t* out) {
                    slabs->batch(pcs.data() + first, count, out);
                });
        }
        if (config.slabs && repeat) return;
        trial.measure("ph-callsite-ret-pilot",
            scalar(pcs, [&](auto pc) { return calls.lookup(pc); }),
            [&](size_t first, size_t count, uint32_t* out) {
                calls.batch(pcs.data() + first, count, out);
            });
        auto block = [&](CheckLeaf check, const char* method) {
            trial.measure(method,
                scalar(pcs, [&](auto pc) { return blocks.lookup(pc, check); }),
                [&](size_t first, size_t count, uint32_t* out) {
                    blocks.batch(pcs.data() + first, count, out, check);
                });
        };
#if defined(__x86_64__) || defined(_M_X64)
        block(check_leaf, "ph-block256-simd isa=sse2");
        if (simd == check_avx2) block(simd, "ph-block256-simd isa=avx2");
#else
        block(simd, "ph-block256-simd isa=neon");
#endif
    }

    void pads(const std::vector<Pad>& probes, unsigned repeat) const
    {
        Trial trial{"hotpatch", 1, repeat, {}};
        auto oracle = [&](auto pc) { return data.oracle(pc); };
        for (const auto& pad : probes) {
            trial.expected.push_back(backward(data, pad, oracle));
        }
        auto run = [&](auto lookup) {
            return [&, lookup](size_t first, size_t count, uint32_t* out) mutable {
                for (size_t i = 0; i < count; ++i) {
                    out[i] = backward(data, probes[first + i], lookup);
                }
            };
        };
        trial.measure("pdata-range-two-level-bsearch",
                      run([&](auto pc) { return data.two_level(pc); }));
        trial.measure("flat-range-va64-bsearch",
                      run([&](auto pc) { return data.global(pc); }));
#ifdef _WIN32
        native_rows(native, [&](auto method, auto lookup) {
            trial.measure(method, run(lookup));
        });
#endif
        trial.measure("ph-hotpatch-boundary", [&](size_t first, size_t n, uint32_t* out) {
            for (size_t i = 0; i < n; ++i) {
                out[i] = boundary(data, boundaries, probes[first + i]);
            }
        });
    }
};

void run(const Study& study, uint64_t gap)
{
    const auto& data = study.data;
    const auto& config = study.config;
    std::mt19937 rng(6521);
    PCs edges{gap};
    PCs misses;
    std::vector<Pad> pads;
    for (uint32_t id = 0; id < data.images.size(); ++id) {
        const auto& image = data.images[id];
        if (config.verify) {
            for (unsigned i = 0; i < 65536; ++i) edges.push_back(image.base + i);
            edges.push_back(image.base - 1);
            edges.push_back(image.base + 65536);
        }
        for (uint32_t i = 0; i < image.ranges.size(); ++i) {
            const auto [begin, end] = image.ranges[i];
            const auto entry = image.base + begin;
            edges.insert(edges.end(), {entry, entry - 1, image.base + end - 1,
                                       image.base + end});
            if (study.boundaries.entry(id, begin) != data.offsets[id] + i ||
                study.boundaries.entry(id, begin - 1) != miss) {
                throw std::runtime_error("invalid boundary ordinal");
            }
            Pad pad{id, begin, {}};
            pad.bytes.fill(0xcc);
            if (i % 2) std::fill_n(pad.bytes.begin(), 5, 0x90);
#ifdef _WIN32
            // The patch byte test is specific to x64. For native Arm
            // instructions keep the modeled bytes, but read the actual
            // pad in our non-executable slabs on both architectures.
            bool mapped = config.slabs;
#if defined(__x86_64__) || defined(_M_X64)
            mapped = study.native != nullptr;
#endif
            if (mapped) {
                if (begin < pad.bytes.size()) {
                    throw std::runtime_error("fixture entry too close to base");
                }
                const auto address = reinterpret_cast<const uint8_t*>(entry);
                std::reverse_copy(address - pad.bytes.size(), address, pad.bytes.begin());
            }
#endif
            pads.push_back(pad);
            if (config.verify) {
                pad.bytes[0] = 0x41;
                pads.push_back(pad);
                pad.bytes.fill(0x90);
                pads.push_back(pad);
            }
            if (!config.slabs && i && begin >= image.ranges[i - 1].end + 16) {
                for (unsigned d = 1; d <= 16; ++d) misses.push_back(entry - d);
                misses.push_back(image.base + image.ranges[i - 1].end - 1);
            }
        }
    }
    if (config.verify) {
        edges.insert(edges.end(), {0, UINT64_MAX});
        for (uint32_t id = 0; id < data.images.size(); ++id) {
            const auto& image = data.images[id];
            for (uint32_t rva = 0; rva < 65536; ++rva) {
                const auto pc = image.base + rva;
                const auto ord = data.oracle(pc);
                const auto start = ord != miss && data.flat[ord].begin == pc;
                if (study.boundaries.entry(id, rva) != (start ? ord : miss)) {
                    throw std::runtime_error("incorrect boundary membership");
                }
            }
        }
    }
    study.queries("boundaries", edges, 1, 0);
    std::shuffle(pads.begin(), pads.end(), rng);
    study.pads(pads, config.verify ? 0 : config.repeat);
    std::cout << "verified_pcs=" << edges.size() << " verified_pads=" << pads.size()
              << std::endl;
    if (config.verify) return;

    PCs interior;
    for (unsigned i = 0; i < config.events; ++i) {
        const auto range = data.flat[rng() % data.flat.size()];
        interior.push_back(range.begin + rng() % (range.end - range.begin));
    }
    for (unsigned threads : {1u, 8u, 16u}) {
        if (threads < config.threads) {
            study.queries("interior", interior, threads, config.repeat);
        }
    }
    study.queries("interior", interior, config.threads, config.repeat);
    if (config.slabs) return;

    PCs uniform = data.returns, hot;
    std::shuffle(uniform.begin(), uniform.end(), rng);
    std::vector<double> weights;
    for (size_t rank = 1; rank <= uniform.size(); ++rank) {
        weights.push_back(1.0 / std::pow(double(rank), 1.1));
    }
    std::discrete_distribution<size_t> zipf(weights.begin(), weights.end());
    for (unsigned i = 0; i < config.events; ++i) hot.push_back(uniform[zipf(rng)]);
    study.queries("return-shuffle", uniform, 1, config.repeat);
    study.queries("return-zipf", hot, 1, config.repeat);
    if (!misses.empty()) {
        for (size_t i = 0; i < misses.size(); ++i) {
            if ((data.oracle(misses[i]) != miss) != (i % 17 == 16)) {
                throw std::runtime_error("expected 16 misses and a predecessor hit");
            }
        }
        study.queries("pad16-and-hit", misses, 1, config.repeat);
    }
}

} // namespace

int benchmark(int argc, char** argv)
{
    const auto config = parse(argc, argv);
    const auto cuda = std::getenv("PERFECT_HASH_PILOT_CUDA");
    if (cuda && std::string(cuda) == "1") {
        throw std::runtime_error("set PERFECT_HASH_PILOT_CUDA=0 for CPU measurements");
    }
    Images images(config.count);
    uint64_t gap;
    const char* source = "synthetic";
#ifdef _WIN32
    std::unique_ptr<Native> native;
    if (!config.verify) {
        if (config.slabs) generate(images, false);
        native = std::make_unique<Native>(images, config.slabs);
        gap = native->unmapped();
        source = config.slabs ? "RtlAddFunctionTable" : "LoadLibrary";
    } else
#endif
    {
        generate(images, config.verify);
        gap = images.front().base + 65536;
    }
    Directory data(images);
    Study study{config, data};
#ifdef _WIN32
    study.native = native.get();
#endif
    if (config.slabs || config.verify) study.slabs = std::make_unique<Slabs>(data);
    std::cout << std::fixed << std::setprecision(2)
              << "source=" << source << (config.slabs ? " slabs=" : " modules=")
              << images.size() << " ranges=" << data.flat.size()
              << " returns=" << data.returns.size() << " repeat=" << config.repeat
              << " rawdog=1" << std::endl;
    run(study, gap);
    return 0;
}

} // namespace unwind

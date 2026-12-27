// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "lookup.hpp"
#include "ring.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#ifdef __linux__
#include <sched.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
using Keys = std::vector<uint32_t>;
using study::Table;
using study::Ring;
namespace fs = std::filesystem;

void require(bool ok, std::string_view message) {
    if (!ok) {
        throw std::runtime_error(std::string(message));
    }
}

struct Options {
    fs::path dir, plan;
    std::string method;
    bool gpu = false, solveOnly = false, ordered = false;
    uint32_t samples = 4096, attempts = 32, repeat = 1;
    uint32_t epochs = UINT32_MAX, worker = UINT32_MAX;

    Options(int argc, char** argv) {
        require(argc > 1, "usage: clang_phase_bench DIR [--plan OUT] [--method NAME] "
                "[--events | --samples N] [--epochs N] [--attempts N] "
                "[--repeat N] [--worker CPU] [--gpu] [--solve-only]");
        dir = plan = argv[1];
        bool sampled = false;
        for (int i = 2; i < argc; ++i) {
            std::string flag = argv[i];
            if (flag == "--gpu") gpu = true;
            else if (flag == "--solve-only") solveOnly = true;
            else if (flag == "--events") ordered = true;
            else {
                require(++i < argc, "Missing value for " + flag);
                std::string value = argv[i];
                if (flag == "--plan") plan = value;
                else if (flag == "--method") method = value;
                else {
                    uint32_t n = 0;
                    auto end = value.data() + value.size();
                    auto result = std::from_chars(value.data(), end, n);
                    require(result.ec == std::errc{} && result.ptr == end, "Invalid " + flag);
                    if (flag == "--samples") {
                        sampled = true;
                        samples = n;
                    } else if (flag == "--epochs") epochs = n;
                    else if (flag == "--attempts") attempts = n;
                    else if (flag == "--repeat") repeat = n;
                    else if (flag == "--worker") worker = n;
                    else throw std::invalid_argument("Unknown option " + flag);
                }
            }
        }
        require(!ordered || !sampled, "Choose either --events or --samples");
        require(attempts && epochs && repeat, "Expected positive attempts, epochs and repeat");
        if (method.empty() && (gpu || solveOnly)) method = "ph-phase-switched";
        require(!gpu || method == "ph-phase-switched", "Use --gpu for phase solves");
    }
};

Keys words(const fs::path& file) {
    const auto bytes = fs::file_size(file);
    require(bytes && bytes % 4 == 0 && bytes / 4 <= UINT32_MAX,
            "Invalid length for " + file.string());
    Keys keys(bytes / 4);
    std::ifstream input(file, std::ios::binary);
    input.read(reinterpret_cast<char*>(keys.data()), static_cast<std::streamsize>(bytes));
    require(input.good(), "Cannot read " + file.string());
    return keys;
}

template<class T>
T read(std::ifstream& in) {
    T value;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    require(in.good(), "Truncated epoch or event stream");
    return value;
}

struct Trace {
    std::vector<Keys> rows;
    Keys counts;
    uint64_t calls = 0, checksum = 0;

    void load(const Options& opt, const Keys& keys) {
        std::ifstream hist(opt.dir / "epochs.bin", std::ios::binary);
        char magic[8];
        hist.read(magic, 8);
        require(hist.good() && std::string(magic, 8) == "PHEPOCH1" &&
                read<uint32_t>(hist) == keys.size() && read<uint32_t>(hist),
                "Invalid epoch header");
        std::ifstream events;
        std::unordered_map<uint32_t, uint32_t> ordinal;
        counts.resize(keys.size());
        Keys remaining(keys.size());
        if (opt.ordered) {
            events.open(opt.dir / "events.bin", std::ios::binary);
            for (uint32_t i = 0; i < keys.size(); ++i) ordinal.emplace(keys[i], i);
        }

        std::mt19937 rng(123);
        uint64_t previous = 0;
        while (rows.size() < opt.epochs && hist.peek() != EOF) {
            uint64_t end = read<uint64_t>(hist);
            uint32_t n = read<uint32_t>(hist);
            require(end >= previous && n <= keys.size(), "Invalid epoch boundary");
            previous = end;
            Keys active(n);
            uint64_t total = 0;
            for (uint32_t i = 0; i < n; ++i) {
                auto key = active[i] = read<uint32_t>(hist);
                auto count = read<uint32_t>(hist);
                require(key < keys.size() && count && (!i || key > active[i-1]),
                        "Invalid histogram");
                remaining[key] = count;
                total += count;
            }
            Keys& row = rows.emplace_back();
            if (opt.ordered) {
                uint32_t size = read<uint32_t>(events);
                require(size <= total, "Event prefix longer than epoch");
                row.resize(size);
                if (size) {
                    events.read(reinterpret_cast<char*>(row.data()), 4LL * size);
                }
                require(events.good(), "Truncated events");
                for (uint32_t rva : row) {
                    auto entry = ordinal.find(rva);
                    require(entry != ordinal.end(), "Unknown event RVA");
                    auto i = entry->second;
                    require(remaining[i] && counts[i] < UINT32_MAX,
                            "Event disagrees with histogram or overflows counter");
                    --remaining[i];
                    ++counts[i];
                }
                for (auto i : active) remaining[i] = 0;
            } else if (total) {
                // Systematic sample of the CDF, then destroy RVA ordering.
                // Zero asks for exact multiplicities, still shuffled.
                const auto limit = opt.samples ? std::min<uint64_t>(total, opt.samples) : total;
                require(total <= UINT32_MAX, "Epoch too large to resample");
                row.reserve(limit);
                uint64_t cumulative = rng() % total;
                for (auto i : active) {
                    cumulative += remaining[i] * limit;
                    auto size = static_cast<uint32_t>(cumulative / total - row.size());
                    require(size <= UINT32_MAX - counts[i], "Replay counter overflow");
                    row.insert(row.end(), size, keys[i]);
                    counts[i] += size;
                }
                std::shuffle(row.begin(), row.end(), rng);
            }
            calls += row.size();
        }
        require(calls != 0, "Empty replay");
        if (opt.ordered && hist.peek() == EOF) {
            require(events.peek() == EOF, "Trailing event data");
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            checksum += uint64_t(keys[i]) * counts[i];
        }
    }
};

void pin(uint32_t cpu) {
    if (cpu == UINT32_MAX) return;
#ifdef __linux__
    cpu_set_t mask;
    require(cpu < CPU_SETSIZE, "Invalid worker CPU");
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    require(sched_setaffinity(0, sizeof(mask), &mask) == 0, "Cannot pin worker");
#else
    throw std::invalid_argument("--worker requires Linux");
#endif
}

double ringReplay(const Table& table, const Trace& trace, Keys& counters, uint32_t cpu) {
    Ring ring;
    std::promise<void> ready;
    auto signal = ready.get_future();
    auto consumer = std::async(std::launch::async, [&] {
        try {
            pin(cpu);
        } catch (...) {
            ready.set_exception(std::current_exception());
            throw;
        }
        ready.set_value();
        std::exception_ptr error;
        for (uint64_t left = trace.calls; left;) {
            uint32_t buffer[Ring::chunk];
            const auto n = left >= Ring::chunk ? ring.popChunk(buffer)
                                               : ring.popUntil(buffer, ring.snapshot());
            if (n && !error) {
                try {
                    table.scatter(buffer, n, counters.data());
                } catch (...) {
                    // Drain the ring so a blocked producer can finish.
                    error = std::current_exception();
                }
            }
            left -= n;
        }
        if (error) std::rethrow_exception(error);
        return Clock::now();
    });
    signal.get();
    auto start = Clock::now();
    for (auto& row : trace.rows) {
        for (auto key : row) ring.push(key);
    }
    return std::chrono::duration<double, std::milli>(consumer.get() - start).count();
}

using Tables = std::vector<std::unique_ptr<Table>>;

#if defined(__clang__)
__attribute__((no_sanitize("function")))
#endif
double inlineReplay(const Tables& tables, const Keys& routes, const Trace& trace,
                    Keys& counters) {
    auto start = Clock::now();
    for (size_t i = 0; i < trace.rows.size(); ++i) {
        const Table& table = *tables[routes.empty() ? 0 : routes[i]];
        if (auto scalar = table.scalar) {
            for (auto key : trace.rows[i]) ++counters[scalar(key)];
        } else {
            for (auto key : trace.rows[i]) ++counters[table.index(key)];
        }
    }
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// This is a process-wide delta during creation. It is not proof of the
// backing page size of an individual Assigned array.
int64_t hugeKiB() {
#ifdef __linux__
    std::ifstream input("/proc/self/smaps_rollup");
    std::string field;
    int64_t kib;
    while (input >> field) {
        if (field == "AnonHugePages:" && input >> kib) return kib;
    }
#endif
    return -1;
}

std::string isa(uint32_t width) {
    if (width == 1) return "scalar";
#if defined(__aarch64__) || defined(_M_ARM64)
    return "neon";
#else
#if defined(__x86_64__) && !defined(_MSC_VER)
    if (width == 16 && __builtin_cpu_supports("avx512f")) return "avx512";
    if (__builtin_cpu_supports("avx2")) return "avx2";
    return "avx";
#else
    return "x86-auto";
#endif
#endif
}

void run(const Options& opt, std::string method, const Keys& keys, Trace& trace) {
    const bool switched = method == "ph-phase-switched";
    const bool preserve = method == "ph-preserve-order";
    Keys routes, order;
    if (switched) routes = words(opt.plan / "routes.bin");
    if (preserve) {
        order = words(opt.plan / "order.keys");
        auto sorted = order;
        std::sort(sorted.begin(), sorted.end());
        require(sorted == keys, "Order is not a domain permutation");
    }
    const auto& domain = preserve ? order : keys;
    const auto phases = switched ? *std::max_element(routes.begin(), routes.end()) + 1 : 1;
    require(phases >= 1 && phases <= 6, "Invalid route");
    Tables tables;
    auto solve = std::async(std::launch::async, [&] {
        for (uint32_t phase = 0; phase < phases; ++phase) {
            Keys subset;
            if (switched) {
                subset = words(opt.plan / ("phase-" + std::to_string(phase) + ".keys"));
            } else if (method == "ph-whole-subset") {
                subset = words(opt.plan / "whole.keys");
            }
            const auto before = hugeKiB();
            tables.emplace_back(std::make_unique<Table>(domain, method, subset,
                                                         opt.attempts, opt.gpu));
            const auto after = hugeKiB();
            const Table& table = *tables.back();
            if (method == "ph-ring-batch") {
                method += "-x" + std::to_string(table.width());
            }
            const Keys perm = table.permutation(domain);
            for (size_t i = 0; i < perm.size(); ++i) {
                require(perm[i] == i, "Graph changed key order");
            }
            if (table.scalar) {
                const auto& m = table.metrics;
                const auto& info = table.info;
                std::cout << "solve," << method << ",Chm0" << m.AlgorithmId << ','
                    << keys.size() << ',' << phase << ',' << subset.size() << ','
                    << m.TableDataSizeInBytes << ',' << m.AssignedElementSizeInBytes << ','
                    << m.NumberOfAttempts << ',' << m.NumberOfSolutionsFound << ','
                    << info.Seed1 << ',' << info.Seed2 << ',' << info.Seed3 << ','
                    << table.solveMs << ',';
                if (before >= 0 && after >= 0) std::cout << after - before;
                std::cout << ',' << table.width() << ',' << isa(table.width())
                          << ",,,,,,,,\n";
            }
        }
    });
    if (!opt.solveOnly && trace.rows.empty()) trace.load(opt, keys);
    solve.get();
    if (opt.solveOnly) return;
    const auto& table = *tables[0];
    Keys expected = trace.counts;
    if (preserve) {
        auto perm = table.permutation(keys);
        for (size_t i = 0; i < keys.size(); ++i) expected[perm[i]] = trace.counts[i];
    }
    size_t switches = 0;
    if (switched) {
        require(routes.size() >= trace.rows.size() &&
                (routes.size() == trace.rows.size() || trace.rows.size() == opt.epochs),
                "Wrong number of phase routes");
        for (size_t i = 1; i < trace.rows.size(); ++i) switches += routes[i-1] != routes[i];
    }
    for (uint32_t r = 0; r < opt.repeat; ++r) {
        Keys counts(keys.size());
        const double ms = table.width() > 1
            ? ringReplay(table, trace, counts, opt.worker)
            : inlineReplay(tables, routes, trace, counts);
        require(counts == expected, "Per-key counter mismatch for " + method);
        std::cout << "replay," << method << ',';
        if (table.scalar) std::cout << "Chm0" << table.metrics.AlgorithmId;
        std::cout << ',' << keys.size() << ",,,,,,,,,,,," << table.width() << ','
                  << isa(table.width()) << ',' << (opt.ordered ? "events" : "histogram")
                  << ',' << trace.rows.size() << ',' << trace.calls << ',' << switches
                  << ',' << r + 1 << ',' << ms << ',' << ms * 1e6 / trace.calls
                  << ',' << trace.checksum << '\n';
    }
}
} // namespace

int main(int argc, char** argv) try {
    Options opt(argc, argv);
    Keys keys = words(opt.dir / "image.keys");
    require(std::is_sorted(keys.begin(), keys.end()) &&
            std::adjacent_find(keys.begin(), keys.end()) == keys.end(),
            "Expected strictly increasing RVAs");
    Trace trace;
    std::cout << "kind,method,solver,keys,phase,subset,assigned_bytes,element_bytes,"
                 "attempts,solutions,seed1,seed2,seed3,solve_ms,process_thp_delta_kib,"
                 "width,cpu_isa,stream,epochs,calls,switches,repeat,elapsed_ms,ns_per_call,checksum\n";
    if (!opt.method.empty()) {
        run(opt, opt.method, keys, trace);
    } else {
        for (auto method : {"bsearch-branchless", "bsearch-eytzinger", "hash-open-addr",
                            "ph-first", "ph-fastrange-l1", "ph-fastrange-l2", "ph-large-pages",
                            "ph-global-best", "ph-whole-subset", "ph-phase-switched",
                            "ph-preserve-order", "ph-ring-batch"}) {
            run(opt, method, keys, trace);
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

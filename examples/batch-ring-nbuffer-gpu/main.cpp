// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "pipeline.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

using namespace nbuf;

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    size_t keys = 0, events = 0, chunk = 1024, slots = 4;
    size_t banks = 4, epoch_chunks = 1024, repeats = 5;
    int producer = -1, consumer = -1;
    std::string trace;
    Method method = Method::Scalar;
};

Options parse(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; i += 2) {
        const std::string flag = argv[i];
        if (i + 1 >= argc) {
            throw std::invalid_argument("missing value for " + flag);
        }
        const std::string value = argv[i + 1];
        if (flag == "--trace" && !value.empty()) {
            opt.trace = value;
            continue;
        }
        if (flag == "--method") {
            opt.method = parse_method(value);
            continue;
        }
        size_t n = 0;
        const auto end = value.data() + value.size();
        auto parsed = std::from_chars(value.data(), end, n);
        if (parsed.ec != std::errc() || parsed.ptr != end) {
            throw std::invalid_argument("invalid integer for " + flag);
        }
        if (flag == "--consumer" && n < 65536) opt.consumer = int(n);
        else if (flag == "--producer" && n < 65536) opt.producer = int(n);
        else if (flag == "--keys" && n >= 256 && n <= 1048576) opt.keys = n;
        else if (flag == "--events" && n && n <= UINT32_MAX) opt.events = n;
        else if (flag == "--chunk" && n && n <= 8192) opt.chunk = n;
        else if (flag == "--slots" && n >= 2 && n <= 64) opt.slots = n;
        else if (flag == "--banks" && n >= 2 && n <= 8) opt.banks = n;
        else if (flag == "--epoch-chunks" && n && n <= UINT32_MAX) opt.epoch_chunks = n;
        else if (flag == "--repeats" && n && n <= 1000) opt.repeats = n;
        else throw std::invalid_argument("unknown option or out of range: " + flag);
    }
    if ((!opt.trace.empty() && opt.keys) ||
        (opt.producer >= 0 && opt.consumer == opt.producer) ||
        opt.epoch_chunks > UINT32_MAX / opt.chunk) {
        throw std::invalid_argument("incompatible options");
    }
    return opt;
}

// Windows targets here use a single processor group. Never silently time a
// requested placement when the OS rejected affinity.
class Placement {
public:
    explicit Placement(int cpu) {
        if (cpu < 0) {
            return;
        }
#ifdef _WIN32
        if (size_t(cpu) < 8 * sizeof(DWORD_PTR)) {
            previous_ = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu);
            pinned_ = previous_ != 0;
        }
#elif defined(__linux__)
        if (cpu < CPU_SETSIZE &&
            !pthread_getaffinity_np(pthread_self(), sizeof(previous_), &previous_)) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            pinned_ = !pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
#endif
        if (!pinned_) {
            throw std::runtime_error("cannot pin CPU " + std::to_string(cpu));
        }
    }

    ~Placement() {
        if (pinned_) {
#ifdef _WIN32
            SetThreadAffinityMask(GetCurrentThread(), previous_);
#elif defined(__linux__)
            pthread_setaffinity_np(pthread_self(), sizeof(previous_), &previous_);
#endif
        }
    }

private:
    bool pinned_ = false;
#ifdef _WIN32
    DWORD_PTR previous_{};
#elif defined(__linux__)
    cpu_set_t previous_{};
#endif
};

uint64_t ticks() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_lfence();
    const auto t = __rdtsc();
    _mm_lfence();
    return t;
#else
    return 0;
#endif
}

// Count this thread, excluding time scheduled out. Leave the CSV field
// empty when the OS or virtual machine does not expose a cycle counter.
uint64_t thread_cycles() {
#ifdef _WIN32
    ULONG64 cycles;
    return QueryThreadCycleTime(GetCurrentThread(), &cycles) ? cycles : 0;
#elif defined(__linux__)
    struct Counter {
        int fd;
        Counter() {
            perf_event_attr attr{};
            attr.size = sizeof(attr);
            attr.type = PERF_TYPE_HARDWARE;
            attr.config = PERF_COUNT_HW_CPU_CYCLES;
            attr.exclude_kernel = attr.exclude_hv = 1;
            attr.pinned = 1;
            fd = int(syscall(SYS_perf_event_open, &attr, 0, -1, -1,
                             PERF_FLAG_FD_CLOEXEC));
        }
        ~Counter() {
            if (fd >= 0) {
                close(fd);
            }
        }
    };
    thread_local Counter counter;
    uint64_t cycles;
    if (counter.fd >= 0 && ::read(counter.fd, &cycles, sizeof(cycles)) == sizeof(cycles)) {
        return cycles;
    }
#endif
    return 0;
}

struct Timing {
    uint64_t first = thread_cycles();
    Clock::time_point start = Clock::now();
    uint64_t begin = ticks();
    double ns = 0, tsc = 0, cycles = 0;

    void stop(size_t events) {
        tsc = double(ticks() - begin) / events;
        ns = std::chrono::duration<double, std::nano>(
                 Clock::now() - start).count() / events;
        const auto last = thread_cycles();
        if (first && last > first) {
            cycles = double(last - first) / events;
        }
    }
};

void report(const Options& opt, size_t keys, const std::string& workload,
            const char* mode, const char* method, size_t trial, size_t events,
            const Timing& sample, size_t stalls = 0, double drained = 0) {
    std::cout << isa() << ',' << opt.producer << ',' << opt.consumer << ','
              << keys << ',' << workload << ',' << mode << ',' << method
              << ',' << opt.chunk << ',' << opt.slots << ',' << opt.banks
              << ',' << opt.epoch_chunks << ',' << trial << ',' << events
              << ',' << sample.ns << ',' << 1000 / sample.ns << ',';
    if (sample.tsc) {
        std::cout << sample.tsc;
    }
    std::cout << ',';
    if (sample.cycles) {
        std::cout << sample.cycles;
    }
    std::cout << ',' << stalls << ',' << drained << '\n';
}

// Generate member RVAs once, outside every timed region.
Words synthetic(const Words& keys, size_t events, const std::string& type) {
    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> uniform(0, keys.size() - 1);
    Words rvas(events);
    if (type == "uniform" || type == "burst") {
        for (size_t i = 0; i < events; ++i) {
            rvas[i] = type == "burst" && i % 32 ? rvas[i - 1] : keys[uniform(rng)];
        }
    } else {
        std::vector<double> weights(keys.size());
        const double s = type == "zipf1.1" ? 1.1 : 1.4;
        for (size_t i = 0; i < keys.size(); ++i) {
            weights[i] = std::pow(double(i + 1), -s);
        }
        std::discrete_distribution<size_t> zipf(weights.begin(), weights.end());
        for (auto& rva : rvas) {
            rva = keys[zipf(rng)];
        }
    }
    return rvas;
}

// Little-endian image.keys and packed (RVA, window) pairs from function-trace-bench.
Words read_trace(const std::string& path, size_t stride, size_t limit) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file.tellg();
    if (bytes <= 0 || bytes % stride || size_t(bytes) / stride > UINT32_MAX) {
        throw std::runtime_error("missing or malformed " + path);
    }
    const auto n = size_t(bytes) / stride;
    Words data(limit ? std::min(n, limit) : n);
    file.seekg(0);
    for (auto& rva : data) {
        file.read(reinterpret_cast<char*>(&rva), 4);
        if (stride == 6) {
            file.ignore(2);
        }
    }
    if (!file) {
        throw std::runtime_error("short read");
    }
    return data;
}

void consumer(const Options& opt, const Table& table, const Words& keys,
              const Words& rvas, const std::string& type) {
    Placement placement(opt.consumer);
    Words expected(keys.size()), indices(rvas.size()), scratch(opt.chunk);
    const auto lookup = table.scalar();
    for (size_t i = 0; i < rvas.size(); ++i) {
        auto index = invoke_rawdog(lookup, rvas[i]);
        if (index >= keys.size() || keys[index] != rvas[i]) {
            throw std::runtime_error("nonmember trace RVA");
        }
        indices[i] = index;
        ++expected[index];
    }

    for (size_t trial = 0; trial <= opt.repeats; ++trial) {
        for (size_t step = 0; step < std::size(methods); ++step) {
            const auto method = methods[(step + trial) % std::size(methods)];
            Scatter scatter(method, keys.size(), opt.chunk);
            for (bool batch : {false, true}) {
                // Sort mutates its input. Give every scatter the same fresh
                // stream of ordinals and keep setup outside its measurement.
                Words direct;
                if (!batch) {
                    direct = indices;
                }
                Words counts(keys.size());
                size_t chunks = 0;
                Timing sample;
                for (size_t offset = 0; offset < rvas.size(); offset += opt.chunk) {
                    const size_t n = std::min(opt.chunk, rvas.size() - offset);
                    if (batch) {
                        table.batch(rvas.data() + offset, n, scratch.data());
                    }
                    scatter.update(counts.data(),
                                   batch ? scratch.data() : direct.data() + offset, n);
                    if (++chunks == opt.epoch_chunks || offset + n == rvas.size()) {
                        scatter.finish(counts.data());
                        chunks = 0;
                    }
                }
                sample.stop(rvas.size());
                if (counts != expected) {
                    throw std::runtime_error("consumer histogram mismatch");
                }
                if (trial) {
                    report(opt, keys.size(), type, batch ? "batch" : "scatter",
                           name(method), trial, rvas.size(), sample);
                }
            }
        }
    }
}

// A random permutation cycle over 256 KiB, with four dependent loads per
// simulated function entry. Keep the address chain observable in every mode.
template<class Hook>
uint32_t walk(const Words& next, const Words& calls, Hook hook) {
    uint32_t node = 0;
    for (auto rva : calls) {
        node = next[next[next[next[node]]]];
        hook(rva);
    }
    return node;
}

void application(const Options& opt, const Table& table, const Words& keys) {
    std::mt19937 rng(45);
    Words perm(65536), next(perm.size());
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < perm.size(); ++i) {
        next[perm[i]] = perm[(i + 1) % perm.size()];
    }
    auto hot = keys;
    std::shuffle(hot.begin(), hot.end(), rng);
    hot.resize(std::min<size_t>(2000, keys.size()));
    auto calls = synthetic(hot, opt.events, "uniform");
    const auto lookup = table.scalar();
    Words expected(keys.size());
    const auto end = walk(next, calls, [&](uint32_t rva) { ++expected[invoke_rawdog(lookup, rva)]; });

    for (size_t trial = 0; trial <= opt.repeats; ++trial) {
        for (bool async : {bool(trial % 2), !bool(trial % 2)}) {
            Ring ring(opt.chunk, opt.slots);
            Pipeline pipeline(table, opt.method, keys.size(), opt.chunk,
                              opt.banks, opt.epoch_chunks);
            Words counts(keys.size());
            if (async) {
                pipeline.start({&ring}, calls.size(), [cpu = opt.consumer] {
                    if (cpu >= 0) {
                        // Affinity lasts until the worker exits.
                        thread_local Placement placement(cpu);
                    }
                });
            }
            Placement placement(opt.producer);
            size_t stalls = 0;
            Timing sample;
            uint32_t result;
            if (async) {
                result = walk(next, calls, [&](uint32_t rva) {
                    if (!ring.try_push(rva)) {
                        ++stalls;
                        do {
                            if (pipeline.cancelled()) {
                                pipeline.join();
                            }
                            std::this_thread::yield();
                        } while (!ring.try_push(rva));
                    }
                });
                ring.flush();
            } else {
                result = walk(next, calls, [&](uint32_t rva) { ++counts[invoke_rawdog(lookup, rva)]; });
            }
            sample.stop(calls.size());
            const auto& actual = async ? pipeline.join() : counts;
            const double drained = std::chrono::duration<double, std::nano>(
                                      Clock::now() - sample.start).count() / calls.size();
            if (result != end || actual != expected) {
                throw std::runtime_error("application result mismatch");
            }
            if (trial) {
                report(opt, keys.size(), "walk", async ? "ring" : "inline",
                       async ? name(opt.method) : "scalar", trial, calls.size(),
                       sample, stalls, drained);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) try {
    auto opt = parse(argc, argv);
    std::cout << "isa,producer,consumer,keys,trace,mode,method,chunk,slots,banks,"
                 "epoch_chunks,trial,events,ns_per_event,Mevents_per_s,"
                 "tsc_per_event,thread_cycles_per_event,blocked_pushes,drained_ns_per_event\n";
    if (!opt.trace.empty()) {
        const auto keys = read_trace(opt.trace + "/image.keys", 4, 0);
        const auto rvas = read_trace(opt.trace + "/trace.bin", 6, opt.events);
        Table table(keys);
        consumer(opt, table, keys, rvas, "replay");
        return 0;
    }
    if (!opt.events) {
        opt.events = 1048576;
    }
    for (size_t n : opt.keys ? std::vector<size_t>{opt.keys} :
                               std::vector<size_t>{8063, 31016, 131072, 262144}) {
        Words keys(n);
        for (size_t i = 0; i < n; ++i) {
            keys[i] = uint32_t(4096 + i * 16);
        }
        Table table(keys);
        for (auto type : {"uniform", "zipf1.1", "zipf1.4", "burst"}) {
            consumer(opt, table, keys, synthetic(keys, opt.events, type), type);
        }
        if (n == 262144 || opt.keys) {
            application(opt, table, keys);
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

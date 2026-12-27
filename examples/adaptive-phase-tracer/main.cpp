// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "controller.hpp"
#include <charconv>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#ifdef __linux__
#include <unistd.h>
#include <poll.h>
#endif

using namespace adaptive;

struct Options {
    std::string keys, trace, profile, cache, method = "mlp";
    unsigned k = 4, repeat = 1;
    Policy policy{false, 128, 0.5, 0.5};
    bool perf = false;

    Options(int argc, char **argv)
    {
        for (int i = 1; i < argc; ++i) {
            std::string arg(argv[i]);
            auto eq = arg.find('=');
            auto name = arg.substr(0, eq);
            auto value = arg.substr(eq + 1);
            if (arg == "--perf") {
                perf = true;
                continue;
            }
            if (eq == std::string::npos || value.empty()) {
                throw std::invalid_argument("expected --option=value");
            }
            auto number = [&] {
                unsigned n = 0;
                auto end = value.data() + value.size();
                auto result = std::from_chars(value.data(), end, n);
                if (result.ec != std::errc{} || result.ptr != end || !n) {
                    throw std::invalid_argument("expected positive integer");
                }
                return n;
            };
            auto decimal = [&] {
                size_t pos;
                double n = std::stod(value, &pos);
                if (pos != value.size() || !std::isfinite(n) || n < 0) {
                    throw std::invalid_argument("expected nonnegative number");
                }
                return n;
            };
            if (name == "--keys") {
                keys = value;
            } else if (name == "--trace") {
                trace = value;
            } else if (name == "--profile") {
                profile = value;
            } else if (name == "--cache") {
                cache = value;
            } else if (name == "--method") {
                method = value;
            } else if (name == "--phases") {
                k = number();
            } else if (name == "--attempts") {
                policy.attempts = number();
            } else if (name == "--repeat") {
                repeat = number();
            } else if (name == "--tau") {
                policy.tau = decimal();
            } else if (name == "--saving-ns") {
                policy.savingNs = decimal();
            } else {
                throw std::invalid_argument("unknown option " + name);
            }
        }
        policy.neural = method == "mlp";
        if (keys.empty() || trace.empty() || k < 2 || k > 6 || policy.tau > 1 ||
            (!cache.empty() && std::filesystem::path(cache).extension() != ".phphase")) {
            throw std::invalid_argument("check --keys, --trace, --phases, --tau and --cache");
        }
    }
};

static void perfControl(bool enabled, bool start)
{
    if (!enabled) {
        return;
    }
#ifdef __linux__
    const char *message = start ? "enable\n" : "disable\n";
    ssize_t length = start ? 7 : 8;
    pollfd ack{4, POLLIN, 0};
    char reply[32];
    if (write(3, message, length) == length && poll(&ack, 1, 5000) == 1 &&
        read(4, reply, sizeof(reply)) >= 4 &&
        std::string_view(reply, 4) == "ack\n") {
        return;
    }
#endif
    throw std::runtime_error("--perf needs Linux perf stat -D -1 --control=fd:3,4");
}

static size_t branchless(const Keys &keys, uint32_t key)
{
    size_t base = 0;
    for (size_t n = keys.size(); n > 1; n -= n / 2) {
        auto mid = base + n / 2;
        base = keys[mid] <= key ? mid : base;
    }
    return base;
}

static double elapsed(Clock::time_point start)
{
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

int main(int argc, char **argv)
try {
    Options options(argc, argv);
    const auto &method = options.method;
    bool live = method == "drift" || method == "mlp";
    bool phased = live || method == "oracle";
    bool sampled = live || method == "sample";
    auto keys = readKeys(options.keys);
    auto trace = readTrace(options.trace, keys);
    auto start = Clock::now();
    Profile profile;
    std::unique_ptr<Table> single;
    unsigned attempts = options.policy.attempts;
    bool warm = false;
    Entry first = nullptr;
    if (phased) {
        warm = !options.cache.empty() && std::filesystem::exists(options.cache);
        if (warm) {
            profile.load(options.cache, keys, options.k, attempts);
            if (!options.profile.empty() &&
                profile.fingerprint != readTrace(options.profile, keys).fingerprint) {
                throw std::runtime_error("cache does not match --profile");
            }
        } else {
            if (options.profile.empty()) {
                profile.train(keys, trace, options.k, attempts);
            } else {
                profile.train(keys, readTrace(options.profile, keys), options.k, attempts);
            }
        }
        if (!live && (profile.fingerprint != trace.fingerprint ||
            profile.labels.size() != (trace.events.size() + windowCalls - 1) / windowCalls)) {
            throw std::runtime_error("oracle requires a schedule from this exact stream");
        }
        if (!warm && !options.cache.empty()) {
            profile.save(options.cache, keys, attempts);
        }
        first = profile.tables[profile.labels.front()]->fn;
    } else {
        if (!options.cache.empty() || !options.profile.empty()) {
            throw std::invalid_argument("only phased methods use --profile or --cache");
        }
        if (method == "subset") {
            single = build(keys, Mode::Subset, hottest(keys, trace.hits), attempts);
        } else if (method == "global") {
            single = build(keys, Mode::Global, {}, attempts);
        } else if (method == "first" || method == "sample" || method == "atomic") {
            single = build(keys, Mode::First, {}, attempts);
        } else if (method != "bsearch") {
            throw std::invalid_argument("unknown method");
        }
        if (single) {
            first = single->fn;
        }
    }
    auto setupNs = elapsed(start);
    Dispatch dispatch{first};
    thread_local Reader local(keys.size());
    auto &reader = local;
    std::unique_ptr<Controller> controller;
    if (live) {
        controller = std::make_unique<Controller>(keys, profile, options.policy, dispatch, reader);
    }
    std::atomic<bool> ready{false};
    std::exception_ptr failure;
    std::thread worker;
    Statistics stats;
    perfControl(options.perf, true);
    auto batchStart = Clock::now();
    if (sampled) {
        worker = std::thread([&] {
            ready.store(true);
            try {
                if (controller) {
                    controller->run();
                    stats = controller->stats;
                } else {
                    Sample sample;
                    while (!reader.done()) {
                        if (reader.ring.pop(sample)) {
                            ++stats.samples;
                        } else {
                            std::this_thread::yield();
                        }
                    }
                    while (reader.ring.pop(sample)) {
                        ++stats.samples;
                    }
                }
            } catch (...) {
                failure = std::current_exception();
            }
        });
        while (!ready.load()) {
            std::this_thread::yield();
        }
    }
    start = Clock::now();
    for (unsigned pass = 0; pass < options.repeat; ++pass) {
        if (sampled) {
            for (auto key : trace.events) {
                reader.hit(dispatch, key);
            }
        } else if (method == "bsearch") {
            for (auto key : trace.events) {
                ++reader.counters[branchless(keys, key)];
            }
        } else if (method == "atomic") {
            for (auto key : trace.events) {
                ++reader.counters[dispatch.active.load(std::memory_order_acquire)(key)];
            }
        } else if (method == "oracle") {
            for (size_t pos = 0; pos < trace.events.size(); pos += windowCalls) {
                unsigned phase = profile.labels[pos / windowCalls];
                auto fn = profile.tables[phase]->fn;
                if (fn != first) {
                    dispatch.active.store(fn, std::memory_order_release);
                    first = fn;
                    ++stats.swaps;
                }
                auto end = std::min(trace.events.size(), pos + windowCalls);
                for (size_t j = pos; j < end; ++j) {
                    auto fn = dispatch.active.load(std::memory_order_acquire);
                    ++reader.counters[fn(trace.events[j])];
                }
            }
        } else {
            for (auto key : trace.events) {
                ++reader.counters[first(key)];
            }
        }
    }
    auto replayNs = elapsed(start);
    reader.finish();
    if (worker.joinable()) {
        worker.join();
    }
    auto batchNs = elapsed(batchStart);
    perfControl(options.perf, false);
    if (failure) {
        std::rethrow_exception(failure);
    }
    uint64_t calls = trace.events.size() * options.repeat;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (reader.counters[i] != trace.hits[i] * options.repeat) {
            throw std::runtime_error("counter mismatch");
        }
    }
    if (sampled && stats.samples + reader.dropped != calls / stride) {
        throw std::runtime_error("sample accounting mismatch");
    }
    std::cout << "method,cache,keys,calls,ns_per_lookup,setup_ms,batch_ms,samples,dropped,"
                 "windows,swaps,novel,gated,rebuilt,late,stale,solve_ms,mean_dwell_calls\n"
              << std::fixed << std::setprecision(5) << method << ','
              << (warm ? "warm" : phased ? "cold" : "none") << ','
              << keys.size() << ',' << calls << ',' << replayNs / calls << ','
              << setupNs / 1e6 << ',' << batchNs / 1e6 << ',' << stats.samples << ','
              << reader.dropped << ',' << stats.windows << ',' << stats.swaps << ','
              << stats.novel << ',' << stats.gated << ',' << stats.rebuilt << ','
              << stats.late << ',' << stats.stale << ',' << stats.solveNs / 1e6 << ','
              << double(stats.predictedCalls) / std::max<uint64_t>(stats.windows, 1) << '\n';
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << "\nUsage: adaptive-phase-tracer --keys=image.keys "
                 "--trace=trace.bin [--method=bsearch|first|global|subset|oracle|drift|mlp|atomic|sample] "
                 "[--cache=run.phphase] [--profile=train.bin] [--phases=4] [--repeat=1] "
                 "[--attempts=128] [--tau=0.5] [--saving-ns=0.5] [--perf]\n";
    return 1;
}

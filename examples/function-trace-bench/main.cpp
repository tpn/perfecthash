// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "trace.hpp"
#include "terminal.hpp"
#ifdef HAVE_FIXED_GRAPH
#include "FixedGraph.hpp"
#endif

#include <atomic>
#include <charconv>
#include <iomanip>
#include <thread>
#ifdef __linux__
#include <poll.h>
#include <unistd.h>
#endif

namespace {
struct Options {
    bool live = false, interactive = false, atomic = false, perf = false, test = false;
    unsigned repeat = 1, threads = 1, zipf = 0;
    std::string keys, trace, capture, solves, method, simd, emit;
    Workload workload = Workload::Bank;
};

unsigned number(const std::string &value)
{
    unsigned n;
    auto end = value.data() + value.size();
    auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || !n) {
        throw std::runtime_error("expected a positive integer");
    }
    return n;
}

Options parse(int argc, char **argv)
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto pos = arg.find('=');
        auto name = arg.substr(0, pos);
        auto value = pos == arg.npos ? "" : arg.substr(pos + 1);
        if (arg == "--live") o.live = true;
        else if (arg == "--interactive") o.interactive = o.live = true;
        else if (arg == "--self-test") o.test = true;
        else if (arg == "--perf") o.perf = true;
        else if (arg == "--counters=atomic") o.atomic = true;
        else if (arg == "--counters=tls") o.atomic = false;
        else if (arg == "--workload=bank") o.workload = Workload::Bank;
        else if (arg == "--workload=sqlite") o.workload = Workload::Sqlite;
        else if (arg == "--workload=mixed") o.workload = Workload::Mixed;
        else if (value.empty()) throw std::runtime_error("unexpected argument " + arg);
        else if (name == "--repeat") o.repeat = number(value);
        else if (name == "--threads") o.threads = number(value);
        else if (name == "--zipf") o.zipf = number(value);
        else if (name == "--keys") o.keys = value;
        else if (name == "--trace") o.trace = value;
        else if (name == "--capture") o.capture = value;
        else if (name == "--emit-aot") o.emit = value;
        else if (name == "--solves") o.solves = value;
        else if (name == "--method") o.method = value;
        else if (name == "--simd") o.simd = value;
        else throw std::runtime_error("unknown argument " + arg);
    }
    if (o.test) {
        if (!o.keys.empty()) {
            throw std::runtime_error("self-test generates its own keys");
        }
        o.zipf = 2048;
    }
    if (int(o.live) + int(!o.trace.empty()) + int(o.zipf != 0) != 1 ||
        (!o.test && o.keys.empty()) || (!o.capture.empty() && !o.trace.empty()) ||
        o.threads > 64 || (o.threads > 1 && (o.live || o.perf)) ||
        (o.perf && (o.method.empty() || o.interactive)) ||
        (o.interactive && !o.method.empty())) {
        throw std::runtime_error(
            "use --self-test or --keys=FILE with exactly one of --live, "
            "--trace=FILE, --zipf=N (events/phase). --threads=2..64 is replay only. "
            "--perf needs one --method and one thread");
    }
    return o;
}

#ifdef HAVE_WORKLOAD
Trace *capture;
uint32_t collect(Trace &trace, Workload workload)
{
    capture = &trace;
    // Exclude SQLite's once-per-process initialization from both passes.
    if (workload != Workload::Bank) {
        RunWorkload(workload, [](uint32_t) {});
    }
    trace.start = Clock::now();
    SetHook([](uint32_t rva) { capture->record(rva); }, workload != Workload::Bank);
    auto result = RunWorkload(workload, [](uint32_t id) { capture->phase(id); });
    SetHook(nullptr, false);
    return result;
}
#endif

struct alignas(64) Line {
    uint32_t slots[16]{};
};
using Counters = std::vector<Line>;
using Index = uint32_t (*)(uint32_t);
const Lookup *tables;
std::atomic<Index> active;
thread_local Line *counters;
thread_local bool invalid;

template<bool Atomic>
void count(uint32_t key)
{
    auto slot = active.load(std::memory_order_relaxed)(key);
    if (slot >= tables->keys.size()) {
        invalid = true;
        return;
    }
    auto &value = counters[slot / 16].slots[slot % 16];
    if constexpr (Atomic) {
#ifdef _MSC_VER
        _InterlockedIncrement(reinterpret_cast<volatile long*>(&value));
#else
        __atomic_fetch_add(&value, 1u, __ATOMIC_RELAXED);
#endif
    } else {
        ++value;
    }
}

template<unsigned Id>
uint32_t lookup(uint32_t key)
{
    return tables->find<Id>(key);
}

struct Method {
    const char *name;
    Index index;
};

void perfSwitch(bool enable)
{
#ifdef __linux__
    // perf stat -D -1 --control=fd:3,4. Wait for both transitions.
    std::string command = enable ? "enable\n" : "disable\n";
    pollfd ack{4, POLLIN, 0};
    char reply[5];
    if (write(3, command.data(), command.size()) == static_cast<ssize_t>(command.size()) &&
        poll(&ack, 1, 5000) == 1 && read(4, reply, sizeof(reply)) >= 4 &&
        std::string(reply, 4) == "ack\n") {
        return;
    }
#endif
    throw std::runtime_error("perf control unavailable");
}

double run(const Options &o, const Trace &trace, const Profile &profile,
           unsigned id, const Method &method, uint32_t reference)
{
    // Verify each ordinal, even those of keys absent from this run.
    const auto &order = id == 11 ? profile.hot : tables->keys;
    for (size_t slot = 0; slot < order.size(); ++slot) {
        if (method.index(order[slot]) != slot) {
            throw std::runtime_error(std::string(method.name) + " ordinal mismatch");
        }
    }
    active.store(method.index);
    auto callback = o.atomic ? count<true> : count<false>;
    std::vector<Counters> storage(o.atomic ? 1 : o.threads,
                                  Counters((order.size() + 15) / 16));
    std::atomic<bool> failed{false};
    std::atomic<unsigned> ready{0};
    std::atomic<bool> start{false};
    auto worker = [&](unsigned thread) {
        counters = storage[o.atomic ? 0 : thread].data();
        invalid = false;
        if (o.threads > 1) {
            ++ready;
            while (!start.load()) {
                std::this_thread::yield();
            }
        }
        for (unsigned pass = 0; pass < o.repeat; ++pass) {
#ifdef HAVE_WORKLOAD
            if (o.live) {
                if (RunWorkload(o.workload, [](uint32_t) {}) != reference) {
                    invalid = true;
                }
                continue;
            }
#endif
            for (auto key : trace.events) {
                callback(key);
            }
        }
        if (invalid) {
            failed = true;
        }
    };

#ifdef HAVE_WORKLOAD
    if (o.live) {
        SetHook(callback, o.workload != Workload::Bank);
    }
#endif
    std::vector<std::thread> team;
    if (o.threads > 1) {
        try {
            for (unsigned i = 0; i < o.threads; ++i) {
                team.emplace_back(worker, i);
            }
        } catch (...) {
            start = true;
            for (auto &thread : team) {
                thread.join();
            }
            throw;
        }
        while (ready != o.threads) {
            std::this_thread::yield();
        }
    }

    if (o.perf) {
        perfSwitch(true);
    }
    auto begin = Clock::now();
    if (team.empty()) {
        worker(0);
    } else {
        start = true;
        for (auto &thread : team) {
            thread.join();
        }
    }
    double ns = std::chrono::duration<double, std::nano>(Clock::now() - begin).count();
    if (o.perf) {
        perfSwitch(false);
    }
#ifdef HAVE_WORKLOAD
    if (o.live) {
        SetHook(nullptr, false);
    }
#endif
    if (failed) {
        throw std::runtime_error("invalid lookup or workload checksum");
    }
    for (size_t slot = 0; slot < order.size(); ++slot) {
        auto canonical = id == 11 ? profile.rank[slot] : slot;
        uint64_t total = 0;
        for (auto &bank : storage) {
            total += bank[slot / 16].slots[slot % 16];
        }
        auto expected = profile.hits[canonical] * o.repeat * o.threads;
        if (total != expected) {
            throw std::runtime_error(std::string(method.name) + " count mismatch for " +
                std::to_string(order[slot]) + ", got " + std::to_string(total) +
                ", expected " + std::to_string(expected));
        }
    }
    auto calls = trace.events.size() * o.repeat * o.threads;
    std::cout << method.name << ',' << (o.atomic ? "atomic" : "tls")
              << ',' << o.threads << ',' << calls << ',' << std::fixed
              << std::setprecision(3) << ns / calls << ',' << 1000 * calls / ns
              << std::endl;
    return ns;
}

void benchmark(Options o)
{
    Keys keys;
    Trace trace;
    uint32_t reference = 0;
    if (o.test) {
        for (unsigned i = 0; i < 1031; ++i) {
            keys.push_back(0x80000000u + i * 37);
        }
    } else {
        keys = readKeys(o.keys);
    }
    if (o.live) {
#ifdef HAVE_WORKLOAD
        reference = collect(trace, o.workload);
#else
        throw std::runtime_error("replay-only build");
#endif
    } else if (o.zipf) {
        trace.zipf(keys, o.zipf);
    } else {
        trace.load(o.trace);
    }
    Profile profile(keys, trace.events);
    if (!o.capture.empty()) {
        auto sidecar = fs::path(o.capture).parent_path() / "windows.csv";
        auto overlaps = [](const fs::path &a, const fs::path &b) {
            return fs::exists(a) && fs::exists(b) && fs::equivalent(a, b);
        };
        auto graph = fs::path(o.solves) / "graphs.txt";
        if (overlaps(o.capture, o.keys) || overlaps(sidecar, o.keys) ||
            overlaps(sidecar, o.capture) || (!o.solves.empty() &&
            (overlaps(o.capture, graph) || overlaps(sidecar, graph)))) {
            throw std::runtime_error("overlapping input or capture files");
        }
        trace.save(o.capture);
    }
    auto limit = UINT32_MAX / (o.atomic ? o.threads : 1) / o.repeat;
    if (profile.hits[profile.rank[0]] > limit) {
        throw std::runtime_error("reduce repeats to avoid 32-bit counter overflow");
    }
    auto scan = selectSimd(o.simd);
    std::cerr << "SIMD: " << (scan ? o.simd : "unavailable") << '\n';
    Lookup model(keys, profile.hot, profile.rank, scan, o.solves);
    tables = &model;
    if (!o.emit.empty()) {
        if (fs::exists(o.emit)) {
            throw std::runtime_error("choose a new path for the AOT header");
        }
        std::ofstream header(o.emit);
        model.perfect.emit(header);
        header.close();
        if (!header) {
            throw std::runtime_error("cannot write AOT header");
        }
    }
    model.perfect.describe(std::cerr, profile.hot);

    const Method methods[] = {
        {"off", nullptr},
        {"linear-scalar", lookup<1>}, {"linear-simd", lookup<2>},
        {"linear-hot-front", lookup<3>}, {"bsearch-branchy", lookup<4>},
        {"bsearch-branchless", lookup<5>}, {"bsearch-eytzinger", lookup<6>},
        {"hash-open-addr", lookup<7>}, {"ph-first", lookup<8>},
        {"ph-best-global", lookup<9>}, {"ph-subset-l1", lookup<10>},
        {o.solves.empty() ? "ph-first-preserve-order" : "ph-subset-preserve-order",
         lookup<11>}, {"ph-aot", lookup<12>}
    };
    auto available = [&](unsigned id) {
        return id == 2 ? scan != nullptr : id < 8 || model.perfect.available(id - 8);
    };
    std::cout << "method,counters,threads,calls,ns/call,Mcalls/sec\n";
#ifdef HAVE_FIXED_GRAPH
    if (o.method == "ph-aot-fixed") {
        run(o, trace, profile, 13, {"ph-aot-fixed", fixedIndex}, reference);
        return;
    }
#endif
    if (o.interactive) {
        Terminal tty;
        unsigned id = 8;
        std::cerr << "0 pause, 1..7 searches, 8 RawDog First, q quit\n";
        for (;;) {
            int key = tty.poll();
            if (key == 'q' || key == 3) {
                return;
            }
            if (key >= '0' && key <= '8' && available(key - '0')) {
                id = key - '0';
            }
            if (id) {
                run(o, trace, profile, id, methods[id], reference);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    bool ran = false;
    for (unsigned i = 1; i < std::size(methods); ++i) {
        if (available(i) && (o.method.empty() || o.method == methods[i].name)) {
            run(o, trace, profile, i, methods[i], reference);
            ran = true;
        }
    }
    if (!ran) {
        throw std::runtime_error("unknown or unavailable method (check --solves and SIMD)");
    }
}
} // namespace

int main(int argc, char **argv)
{
    try {
        benchmark(parse(argc, argv));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

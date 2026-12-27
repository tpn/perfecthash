// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "lookup.hpp"
#include "ring.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#ifdef __linux__
#include <link.h>
#include <pthread.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {
using namespace study;
using Clock = std::chrono::steady_clock;
using Words = std::vector<uint32_t>;
namespace fs = std::filesystem;

thread_local bool recording;

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "phase recorder: %s\n", message);
    std::_Exit(2);
}

std::string env(const char* name, const char* fallback = "") {
    auto value = std::getenv(name);
    return value ? value : fallback;
}

unsigned option(const char* name, unsigned fallback, unsigned limit) {
    auto value = std::getenv(name);
    if (!value) {
        return fallback;
    }
    char* end;
    auto n = std::strtoul(value, &end, 10);
    if (end == value || *end || n > limit) {
        fail(name);
    }
    return static_cast<unsigned>(n);
}

Words load(const fs::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto bytes = file.tellg();
    if (bytes <= 0 || bytes % 4 || bytes > 4 * 1024 * 1024) {
        throw std::runtime_error("invalid key file " + path.string());
    }
    Words data(static_cast<size_t>(bytes) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(data.data()), bytes)) {
        fail("key read failed");
    }
    return data;
}

struct Bank {
    Words counts, prefix;
};

struct Thread {
    explicit Thread(size_t n, unsigned banks, unsigned limit) : values(banks) {
        for (auto& bank : values) {
            bank.counts.resize(n);
            bank.prefix.reserve(limit);
        }
    }

    std::vector<Bank> values;
    Ring queue;
    uint32_t boundary = 0;
    alignas(64) std::atomic<bool> busy{false};
    uint64_t calls = 0;
};

struct Graph {
    Table table;
    Words slots, hot;

    Graph(const Words& domain, const Words& input, const std::string& method,
          const Words& subset, unsigned attempts)
        : table(input, method, subset, attempts), slots(table.permutation(domain)) {
        for (auto key : subset) {
            hot.push_back(static_cast<uint32_t>(
                std::lower_bound(domain.begin(), domain.end(), key) - domain.begin()));
        }
    }
};

template<class T>
void write(std::ofstream& file, T value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

class Profile {
    const std::string mode = env("PH_PROFILER_MODE");
    const fs::path base = env("PH_DIR", "."), plan = env("PH_PLAN", ".");
    const fs::path out = env("PH_OUT", ".");
    const Words keys = load(base / "image.keys");
    const bool ring = mode == "ring-batch-nbuf";
    const unsigned period = option("PH_MS", 10, 1000);
    const unsigned banks = option("PH_BANKS", 4, 4);
    const unsigned limit = option("PH_PREFIX", 4096, 1048576);
    std::vector<std::unique_ptr<Graph>> graphs;
    Words route, totals, pairs, events;
    std::ofstream epochs, prefixes, log;
    std::mutex registry;
    std::vector<std::unique_ptr<Thread>> threads;
    std::vector<Thread*> readers;
    alignas(64) std::atomic<unsigned> active{0};
    std::atomic<bool> done{false};
    std::condition_variable wake;
    Clock::time_point start;
    std::thread worker;
    uint64_t recorded = 0;

    void prepare() {
        std::string method;
        if (mode == "inline-atomic-nbuf") {
            method = env("PH_METHOD", "ph-first");
            if (method.rfind("ph-", 0) != 0 || method.rfind("ph-ring-batch", 0) == 0) {
                fail("PH_METHOD must select an inline RawDog method");
            }
        } else if (mode == "bsearch-inline" || ring) {
            method = ring ? "ph-ring-batch" : mode;
        } else {
            fail("unknown PH_PROFILER_MODE");
        }
        auto input = keys;
        if (method == "ph-preserve-order") {
            input = load(plan / "order.keys");
            auto sorted = input;
            std::sort(sorted.begin(), sorted.end());
            if (sorted != keys) {
                fail("order differs from image");
            }
        }
        auto add = [&](const Words& subset) {
            graphs.emplace_back(std::make_unique<Graph>(
                keys, input, method, subset, option("PH_ATTEMPTS", 32, 4096)));
        };
        if (method == "ph-phase-switched") {
            auto routes = load(plan / "routes.bin");
            auto maximum = *std::max_element(routes.begin(), routes.end());
            if (maximum < 3 || maximum > 5) {
                fail("expected four to six phase subsets");
            }
            for (unsigned i = 0; i <= maximum; ++i) {
                add(load(plan / ("phase-" + std::to_string(i) + ".keys")));
            }
        } else {
            add(method == "ph-whole-subset" ? load(plan / "whole.keys") : Words{});
        }
    }

    // Only the worker reads the registry after registration. Release the
    // mutex before any wait or scatter so a new producer cannot block it.
    void refresh() {
        std::lock_guard<std::mutex> lock(registry);
        while (readers.size() < threads.size()) {
            readers.push_back(threads[readers.size()].get());
        }
    }

    void consume(Thread& t, unsigned bank, bool closing) {
        uint32_t batch[Ring::chunk];
        auto& b = t.values[bank];
        do {
            auto n = closing ? t.queue.popUntil(batch, t.boundary)
                             : t.queue.popChunk(batch);
            if (!n) {
                return;
            }
            graphs.front()->table.scatter(batch, n, b.counts.data());
            auto keep = std::min<size_t>(limit - b.prefix.size(), n);
            b.prefix.insert(b.prefix.end(), batch, batch + keep);
        } while (closing);
    }

    Clock::time_point cut() {
        auto old = active.load();
        auto next = (old + 1) % banks;
        // Publish the already prepared graph and bank together. A writer
        // that could have seen the old bank set busy before loading active.
        // After the flip either it has left or we wait for its release.
        active.store(next);
        auto now = Clock::now();
        // Registering after this refresh takes the same registry mutex.
        // The flip then happens before that producer's first bank load.
        refresh();
        if (ring) {
            for (auto t : readers) {
                t->boundary = t->queue.snapshot();
            }
            now = Clock::now();
        }
        const auto& graph = *graphs[route[old]];
        events.clear();
        std::fill(totals.begin(), totals.end(), 0);
        for (auto t : readers) {
            if (ring) {
                consume(*t, old, true);
            } else {
                while (t->busy.load()) {
                    std::this_thread::yield();
                }
            }
            auto& b = t->values[old];
            for (size_t i = 0; i < keys.size(); ++i) {
                totals[i] += b.counts[graph.slots[i]];
            }
            std::fill(b.counts.begin(), b.counts.end(), 0);
            auto keep = std::min(limit - events.size(), b.prefix.size());
            events.insert(events.end(), b.prefix.begin(), b.prefix.begin() + keep);
            b.prefix.clear();
        }

        // Use the measured mass on each pre-solved subset to route the
        // next unpublished bank. With two banks that is the retired one.
        uint64_t best = 0;
        uint32_t pick = route[next];
        for (uint32_t i = 0; graphs.size() > 1 && i < graphs.size(); ++i) {
            uint64_t score = 0;
            for (auto ordinal : graphs[i]->hot) {
                score += totals[ordinal];
            }
            if (score > best) {
                pick = i;
                best = score;
            }
        }
        auto used = route[old];
        route[(next + 1) % banks] = pick;

        uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          now - start).count();
        pairs.clear();
        uint64_t calls = 0;
        for (uint32_t i = 0; i < totals.size(); ++i) {
            if (totals[i]) {
                pairs.push_back(i);
                pairs.push_back(totals[i]);
                calls += totals[i];
            }
        }
        recorded += calls;
        write(epochs, ns);
        write(epochs, static_cast<uint32_t>(pairs.size() / 2));
        epochs.write(reinterpret_cast<const char*>(pairs.data()), pairs.size() * 4);
        write(prefixes, static_cast<uint32_t>(events.size()));
        prefixes.write(reinterpret_cast<const char*>(events.data()), events.size() * 4);
        log << ns << ',' << calls << ',' << used << ',' << readers.size()
            << ',' << graph.table.width() << '\n';
        return now;
    }

    void run() {
        recording = true;
#ifdef __linux__
        if (std::getenv("PH_WORKER")) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(option("PH_WORKER", 0, CPU_SETSIZE - 1), &set);
            if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set)) {
                fail("cannot pin worker");
            }
        }
#endif
        auto delta = std::chrono::milliseconds(period);
        auto end = start + delta;
        while (!done.load()) {
            if (ring) {
                refresh();
                auto bank = active.load();
                for (auto t : readers) {
                    consume(*t, bank, false);
                }
            } else {
                std::unique_lock<std::mutex> lock(registry);
                wake.wait_until(lock, end, [&] { return done.load(); });
            }
            if (Clock::now() >= end) {
                auto now = cut();
                end += delta;
                if (end <= now) {
                    end = now + delta;
                }
            }
        }
        cut();
        uint64_t expected = 0;
        for (auto t : readers) {
            expected += t->calls;
        }
        if (expected != recorded) {
            fail("entry total mismatch or count overflow");
        }
        epochs.close();
        prefixes.close();
        log.close();
    }

public:
    uintptr_t bias = 0;

    Profile() {
        if (!period || (banks != 2 && banks != 4) ||
            !std::is_sorted(keys.begin(), keys.end()) ||
            std::adjacent_find(keys.begin(), keys.end()) != keys.end()) {
            fail("expected a sorted domain, positive period and 2 or 4 banks");
        }
#ifdef __linux__
        dl_iterate_phdr([](dl_phdr_info* image, size_t, void* p) {
            *static_cast<uintptr_t*>(p) = image->dlpi_addr;
            return 1;
        }, &bias);
#elif defined(__APPLE__)
        bias = reinterpret_cast<uintptr_t>(_dyld_get_image_header(0));
#endif
        prepare();
        route.resize(banks);
        totals.resize(keys.size());
        pairs.reserve(keys.size() * 2);
        events.reserve(limit);
        fs::create_directories(out);
        for (auto f : {&epochs, &prefixes, &log}) {
            f->exceptions(std::ios::badbit | std::ios::failbit);
        }
        epochs.open(out / "epochs.bin", std::ios::binary);
        prefixes.open(out / "events.bin", std::ios::binary);
        log.open(out / "live.csv");
        log << "end_ns,calls,phase,threads,width\n";
        epochs.write("PHEPOCH1", 8);
        write(epochs, static_cast<uint32_t>(keys.size()));
        write(epochs, period);
        start = Clock::now();
        worker = std::thread([this] {
            try {
                run();
            } catch (const std::exception& error) {
                fail(error.what());
            }
        });
    }

    ~Profile() {
        {
            std::lock_guard<std::mutex> lock(registry);
            done.store(true);
        }
        wake.notify_one();
        worker.join();
    }

    void record(uintptr_t pc) {
        auto rva = pc - bias;
        if (rva < keys.front() || rva > keys.back()) {
            return;
        }
        static thread_local Thread* local;
        if (!local) {
            auto thread = std::make_unique<Thread>(keys.size(), banks, limit);
            local = thread.get();
            std::lock_guard<std::mutex> lock(registry);
            threads.push_back(std::move(thread));
        }
        ++local->calls;
        auto key = static_cast<uint32_t>(rva);
        if (ring) {
            local->queue.push(key);
            return;
        }
        local->busy.store(true);
        auto bank = active.load();
        auto& b = local->values[bank];
        auto slot = graphs[route[bank]]->table.index(key);
        if (slot >= keys.size()) {
            fail("unknown entry");
        }
        ++b.counts[slot];
        if (b.prefix.size() < limit) {
            b.prefix.push_back(key);
        }
        local->busy.store(false, std::memory_order_release);
    }
};

// Profile one process with joined producers. Never instrument this library,
// its dependencies or the worker. Disable dispatch before tearing down JITs.
std::atomic<Profile*> current{nullptr};
struct Session {
    Session() {
        if (std::getenv("PH_PROFILER_MODE")) {
            try {
                current.store(new Profile);
            } catch (const std::exception& error) {
                fail(error.what());
            }
        }
    }
    ~Session() { delete current.exchange(nullptr); }
} session;
} // namespace

extern "C" void ph_record(uintptr_t pc) {
    auto profile = current.load(std::memory_order_acquire);
    if (profile && !recording) {
        recording = true;
        int saved = errno;
        try {
            profile->record(pc);
        } catch (const std::exception& error) {
            fail(error.what());
        }
        errno = saved;
        recording = false;
    }
}

extern "C" void __cyg_profile_func_enter(void* address, void*) {
    ph_record(reinterpret_cast<uintptr_t>(address));
}

extern "C" void __cyg_profile_func_exit(void*, void*) {}

// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

using namespace adaptive;

static void require(bool condition)
{
    if (!condition) {
        throw std::runtime_error("stress invariant failed");
    }
}

static void checkRing()
{
    Ring ring;
    Sample sample;
    for (unsigned pass = 0; pass < 3; ++pass) {
        require(!ring.pop(sample));
        for (unsigned i = 0; i < Ring::capacity; ++i) {
            require(ring.push({i, {}}));
        }
        require(!ring.push({42, {}}));
        for (unsigned i = 0; i < Ring::capacity; ++i) {
            require(ring.pop(sample) && sample.key == i);
        }
    }
}

int main(int argc, char **argv)
try {
    checkRing();
    const unsigned count = argc > 1 ? std::stoul(argv[1]) : 32;
    require(count == 16 || count == 32);
    Keys keys;
    for (unsigned i = 0; i < 257; ++i) {
        keys.push_back(7 + i * 131);
    }

    auto initial = build(keys, Mode::First, {}, 256);
    Dispatch dispatch{initial->fn};
    std::vector<std::unique_ptr<Reader>> owners;
    std::vector<Reader *> slots;
    for (unsigned i = 0; i < count; ++i) {
        owners.emplace_back(std::make_unique<Reader>(keys.size()));
        slots.push_back(owners.back().get());
    }
    Publisher publisher(dispatch, slots);
    std::atomic<bool> stop{false};
    std::atomic<unsigned> ready{0};
    std::atomic<bool> mismatch{false};
    std::vector<std::thread> threads;
    auto join = [&] {
        stop.store(true);
        for (auto &thread : threads) {
            thread.join();
        }
    };
    try {
        for (auto *slot : slots) {
            threads.emplace_back([&, slot] {
                thread_local Reader *local = slot;
                ++ready;
                do {
                    for (size_t i = 0; i < keys.size(); ++i) {
                        if (local->hit(dispatch, keys[i]) != i) {
                            mismatch.store(true);
                        }
                    }
                    // Exercise different reader speeds and avoid starving
                    // the instrumented solver on oversubscribed machines.
                    if ((local->tick / keys.size()) % 4 == 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                } while (!stop.load());
                local->finish();
            });
        }
        while (ready.load() != count) {
            std::this_thread::yield();
        }
        // This thread is the solver. Every retirement requires progress
        // from every reader, including when the rings overflow.
        for (unsigned i = 0; i < 105; ++i) {
            auto begin = keys.begin() + i * 37 % 240;
            publisher.replace(build(keys, Mode::Subset, Keys(begin, begin + 16), 64));
        }
        publisher.cached(*initial);
    } catch (...) {
        join();
        throw;
    }
    join();
    uint64_t calls = 0;
    for (auto *slot : slots) {
        require(slot->done() && slot->tick >= stride * publisher.retired);
        for (auto value : slot->counters) {
            require(value * keys.size() == slot->tick);
        }
        Sample sample;
        uint64_t samples = slot->dropped;
        while (slot->ring.pop(sample)) {
            ++samples;
        }
        require(samples == slot->tick / stride);
        calls += slot->tick;
    }
    require(!mismatch.load() && publisher.retired == 105);
    std::cout << count << " readers, " << calls << " calls, "
              << publisher.retired << " rebuilt and retired\n";
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}

// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "controller.hpp"
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace adaptive;

static void require(bool value)
{
    if (!value) {
        throw std::runtime_error("profile test failed");
    }
}

template<class Operation>
static void reject(Operation operation)
{
    try {
        operation();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("bad profile accepted");
}

static void generate()
{
    std::ofstream keys("test.keys", std::ios::binary);
    std::ofstream trace("test.bin", std::ios::binary);
    for (uint32_t i = 0; i < 257; ++i) {
        uint32_t key = i * 131 + 7;
        keys.write(reinterpret_cast<const char *>(&key), 4);
    }
    // Six disjoint phases. All capture IDs deliberately have the same
    // value so a solution based on those tags would fail.
    uint16_t id = 0;
    for (uint32_t phase = 0; phase < 6; ++phase) {
        for (unsigned i = 0; i < windowCalls * 4; ++i) {
            uint32_t key = (phase * 32 + i % 4) * 131 + 7;
            trace.write(reinterpret_cast<const char *>(&key), 4);
            trace.write(reinterpret_cast<const char *>(&id), 2);
        }
    }
    require(keys && trace);
}

int main()
try {
    generate();
    auto keys = readKeys("test.keys");
    auto trace = readTrace("test.bin", keys);
    Profile cold;
    cold.train(keys, trace, 6, 64);
    for (size_t i = 0; i < cold.labels.size(); ++i) {
        auto &hot = cold.subsets[cold.labels[i]];
        require(hot.size() == 4 && hot.front() == keys[i / 4 * 32]);
    }
    cold.save("test.phphase", keys, 64);
    Profile profile;
    profile.load("test.phphase", keys, 6, 64);
    require(cold.labels == profile.labels && cold.subsets == profile.subsets);
    for (size_t i = 0; i < profile.tables.size(); ++i) {
        require(profile.tables[i]->attempts == 1);
        require(profile.tables[i]->seeds.words == cold.tables[i]->seeds.words);
    }
    reject([&] { Profile().load("test.phphase", keys, 2, 64); });
    Keys wrong(keys.begin() + 1, keys.end());
    reject([&] { Profile().load("test.phphase", wrong, 6, 64); });
    reject([&] { readTrace("test.bin", wrong); });
    std::ofstream("bad.phphase", std::ios::binary) << "bad checksum";
    reject([&] { Profile().load("bad.phphase", keys, 6, 64); });

    // Change to a cached regime, then to a sustained uncached one. Keep
    // probing while the real solver runs and observe both publications.
    auto initial = profile.tables[profile.labels[0]]->fn;
    auto second = profile.tables[profile.labels[4]]->fn;
    Dispatch dispatch{initial};
    Reader reader(keys.size());
    Controller manager(keys, profile, {false, 64, 0.5, 0}, dispatch, reader);
    std::exception_ptr failure;
    std::thread worker([&] {
        try {
            manager.run();
        } catch (...) {
            failure = std::current_exception();
        }
    });
    auto run = [&](unsigned index, Entry before) {
        auto deadline = Clock::now() + std::chrono::seconds(15);
        do {
            for (unsigned j = 0; j < windowCalls; ++j) {
                if (reader.hit(dispatch, keys[index]) != index) {
                    return false;
                }
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        } while (dispatch.active.load() == before && Clock::now() < deadline);
        return dispatch.active.load() != before;
    };
    bool ok = run(32, initial) && dispatch.active.load() == second && run(256, second);
    reader.finish();
    worker.join();
    if (failure) {
        std::rethrow_exception(failure);
    }
    require(ok && manager.stats.swaps >= 2 && manager.stats.rebuilt >= 1);

    if (std::getenv("PHASE_TIME")) {
        constexpr unsigned reps = 1000000;
        Publisher publisher(dispatch, {});
        auto start = Clock::now();
        for (unsigned i = 0; i < reps; ++i) {
            publisher.cached(*profile.tables[i & 1]);
        }
        std::chrono::duration<double, std::nano> ns = Clock::now() - start;
        std::cout << ns.count() / reps << " ns/cached publication\n";
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}

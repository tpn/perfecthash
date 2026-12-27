// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "router.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace adaptive;

static void require(bool result, const char *message)
{
    if (!result) {
        throw std::runtime_error(message);
    }
}

int main(int argc, char **argv)
try {
    constexpr unsigned window = 8192;
    Router router;
    require(!router.valid(4, window), "accepted untrained model");
    std::vector<Observation> samples;
    std::vector<unsigned> labels;
    // Repeat a batch of 1, 2, 4 and 8 windows per phase. A router that
    // simply returns the most recent phase gets 11/15 windows right.
    for (unsigned batch = 0; batch < 16; ++batch) {
        for (unsigned phase = 0; phase < 4; ++phase) {
            Observation x{{}, 4e8};
            x.counts[phase * 16] = 8;
            samples.insert(samples.end(), 1u << phase, x);
            labels.insert(labels.end(), 1u << phase, phase);
        }
    }
    router.train(samples, labels, 4, window);
    require(router.valid(4, window) && !router.valid(3, window) &&
            !router.valid(4, window / 2), "model metadata mismatch");
    auto copy = router;
    auto slow = router;
    auto fast = router;
    for (auto observation : samples) {
        observation.callsPerSecond = 1e6;
        auto low = slow.predict(observation);
        observation.callsPerSecond = 1e9;
        auto high = fast.predict(observation);
        require(low.phase == high.phase && low.dwellCalls == high.dwellCalls,
                "constant training rate leaked into predictions");
    }
    unsigned correct = 0;
    uint64_t shortRun = 0, longRun = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
        auto p = router.predict(samples[i]);
        require(p.dwellCalls >= window && p.dwellCalls <= window * 8,
                "prediction outside training horizon");
        correct += p.phase == labels[(i + 1) % labels.size()];
        if (i % 15 == 0) {
            shortRun += p.dwellCalls;
        } else if (i % 15 == 6) {
            longRun += p.dwellCalls;
        }
    }
    require(correct >= 13 * 16, "router missed phase transitions");
    require(longRun > shortRun, "dwell head ignored run length");
    router.reset();
    auto a = router.predict(samples.front());
    auto b = copy.predict(samples.front());
    require(a.phase == b.phase && a.dwellCalls == b.dwellCalls, "stale history");

    unsigned novel = 0;
    for (unsigned j = 1; j < 16; ++j) {
        Observation x{{}, 4e8};
        x.counts[j] = 8;
        for (unsigned i = 0; i < 4; ++i) {
            router.predict(x);
        }
        novel += router.predict(x).phase == 4;
    }
    require(novel > 7, "router did not recognize unseen bucket patterns");
    if (argc == 2 && std::string_view(argv[1]) == "--time") {
        using Clock = std::chrono::steady_clock;
        uint64_t checksum = 0;
        constexpr unsigned repeats = 5000;
        auto start = Clock::now();
        for (unsigned r = 0; r < repeats; ++r) {
            for (const auto &sample : samples) {
                auto p = router.predict(sample);
                checksum += p.phase + p.dwellCalls;
            }
        }
        std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
        std::cout << elapsed.count() / static_cast<double>(repeats * samples.size()) << " ns/window, "
                  << sizeof(router) << " bytes, checksum " << checksum << '\n';
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

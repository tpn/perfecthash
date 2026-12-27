// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace adaptive {

using Sketch = std::array<uint32_t, 64>;

struct Observation {
    Sketch counts;
    double callsPerSecond;
};

struct Prediction {
    unsigned phase; // K denotes Novel.
    uint64_t dwellCalls;
};

// One instance per ordered stream. Call reset() at a cold batch boundary.
class Router {
public:
    void train(const std::vector<Observation> &observations,
               const std::vector<unsigned> &labels,
               unsigned phases, unsigned windowCalls);
    Prediction predict(const Observation &observation);
    void reset() noexcept { features = {}; }
    bool valid(unsigned phases, unsigned windowCalls) const noexcept;

private:
    // Four sketches, absolute delta, collision entropy and rate.
    // Pad the input to a multiple of 32 for byte dot products.
    using Features = std::array<uint8_t, 352>;
    void observe(const Observation &observation);

    template<std::size_t N>
    struct Row {
        std::array<int8_t, N> weights{};
        float scale = 0;
        float bias = 0;
    };
    std::array<Row<352>, 8> hidden{};
    std::array<Row<8>, 8> output{}; // Six phases, Novel and log2 dwell.
    Features features{};
    unsigned k = 0;
    unsigned calls = 0;
    float horizon = 0;
};

static_assert(std::is_trivially_copyable_v<Router> && sizeof(Router) <= 4096);

} // namespace adaptive

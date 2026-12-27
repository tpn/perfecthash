// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

// Compile separately with -DSHARDS=16 and -DSHARDS=32. Each specialization
// instantiates ranges algorithms with a distinct comparator and projection.
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <ranges>
#include <utility>
#include <vector>

#ifndef SHARDS
#define SHARDS 16
#endif

namespace {
constexpr uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x;
}

template<unsigned I>
uint64_t partition_sum(const std::vector<uint32_t>& input) {
    constexpr auto table = [] {
        std::array<uint32_t, 512> a{};
        for (unsigned i = 0; i < a.size(); ++i) {
            a[i] = mix(i + I * 512);
        }
        return a;
    }();
    auto items = input | std::views::filter([](uint32_t x) {
        return mix(x) % SHARDS == I;
    });
    std::vector<uint32_t> shard(items.begin(), items.end());
    std::ranges::sort(shard, std::ranges::less{}, [&](uint32_t x) {
        return table[x & 511] ^ mix(x);
    });
    return std::accumulate(shard.begin(), shard.end(), uint64_t{},
                           [](uint64_t a, uint32_t x) { return a * 33 + x; });
}

template<unsigned... I>
uint64_t summarize(const std::vector<uint32_t>& data, std::integer_sequence<unsigned, I...>) {
    return (partition_sum<I>(data) ^ ...);
}
} // namespace

uint64_t analyze(const std::vector<uint32_t>& data, std::integral_constant<unsigned, SHARDS>) {
    return summarize(data, std::make_integer_sequence<unsigned, SHARDS>{});
}

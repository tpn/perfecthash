// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "scatter.hpp"

#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace nbuf;

namespace {

void compare(Method method, const std::vector<uint32_t>& got,
             const std::vector<uint32_t>& expected)
{
    auto wrong = std::mismatch(got.begin(), got.end(), expected.begin());
    if (wrong.first != got.end()) {
        std::cerr << name(method) << " at ordinal " << wrong.first - got.begin()
                  << " expected " << *wrong.second << " got " << *wrong.first << '\n';
        throw std::runtime_error("histogram mismatch");
    }
}

// Every 16-bit subset of lanes repeats one key. This includes a full
// dependency chain, nonadjacent repeats and every possible last lane.
void conflicts(Method method)
{
    Scatter scatter(method, 17, 16);
    std::vector<uint32_t> got(17), expected(17);
    for (unsigned mask = 0; mask < 65536; ++mask) {
        uint32_t ids[16];
        for (unsigned lane = 0; lane < 16; ++lane) {
            ids[lane] = (mask & (1u << lane)) ? 16 : lane;
            ++expected[ids[lane]];
        }
        scatter.update(got.data(), ids, 16);
        scatter.finish(got.data());
        compare(method, got, expected);
    }
}

void epochs(Method method, uint32_t keys)
{
    std::mt19937 rng(17);
    Scatter scatter(method, keys, 8192);
    for (unsigned epoch = 0; epoch < 3; ++epoch) {
        std::vector<uint32_t> got(keys, UINT32_MAX - epoch);
        auto expected = got;
        auto update = [&](size_t n) {
            std::vector<uint32_t> ids(n);
            for (size_t i = 0; i < n; ++i) {
                if (epoch == 0) ids[i] = rng() % keys;
                if (epoch == 1) ids[i] = i % 7 ? keys - 1 : 0;
                if (epoch == 2) ids[i] = (n - i - 1) % keys;
                ++expected[ids[i]];
            }
            scatter.update(got.data(), ids.data(), n);
        };
        for (size_t n = 0; n <= 67; ++n) update(n);
        for (size_t n : {127, 128, 129, 1024, 2047, 2048, 2049, 4096, 8191, 8192}) {
            update(n);
        }
        scatter.finish(got.data());
        compare(method, got, expected);
        scatter.finish(got.data());
        compare(method, got, expected);
    }
}

} // namespace

int main()
{
    for (auto method : {Method::Scalar, Method::Gather, Method::Conflict,
                        Method::Banks, Method::Radix, Method::Sort}) {
        conflicts(method);
        for (uint32_t keys : {1, 7, 8063, 8192, 8193, 31016, 131072, 262144, 524288}) {
            epochs(method, keys);
        }
        std::cout << isa() << ' ' << name(method) << " passed\n";
    }
}

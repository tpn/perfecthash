// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "tables.hpp"

#include <iostream>
#include <stdexcept>
#include <type_traits>

using namespace adaptive;

static_assert(std::is_trivially_copyable_v<Seeds>);

static void verify(const Keys &keys, Mode mode, const Keys &subset)
{
    constexpr unsigned budget = 128;
    auto cold = build(keys, mode, subset, budget);
    if (!cold->attempts || cold->attempts > budget ||
        (mode != Mode::First && cold->attempts != budget)) {
        throw std::runtime_error("unexpected search budget");
    }

    auto warm = build(keys, mode, subset, budget, &cold->seeds);
    if (warm->attempts != 1 || warm->seeds.words != cold->seeds.words) {
        throw std::runtime_error("seed replay started another search");
    }
    warm.reset();
    for (size_t i = 0; i < keys.size(); ++i) {
        if (cold->fn(keys[i]) != i) {
            throw std::runtime_error("lost the old entry after replay");
        }
    }

    auto stale = cold->seeds;
    ++stale.secondOffset;
    try {
        build(keys, mode, subset, budget, &stale);
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("cached geometry mismatch went undetected");
}

int main()
try {
    Keys keys;
    for (uint32_t i = 0; i < 257; ++i) {
        keys.push_back(i * 65537);
    }
    verify(keys, Mode::First, {});
    // Zero bytes in both multiplier words and both outer Seed3 bytes.
    const Seeds zeros{{0x2a003d41, 0xfa43001b, 0x000f0400}, 288, 576};
    auto pinned = build(keys, Mode::First, {}, 1, &zeros);
    if (pinned->seeds.words != zeros.words) {
        throw std::runtime_error("lost a zero seed byte");
    }
    verify(keys, Mode::Global, {});
    verify(keys, Mode::Subset, Keys(keys.begin(), keys.begin() + 16));
    verify(keys, Mode::Subset, Keys(keys.end() - 16, keys.end()));
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

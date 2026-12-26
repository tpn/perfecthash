// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "perfect.hpp"
#include <stdexcept>
#ifdef _MSC_VER
#include <intrin.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

using Keys = std::vector<uint32_t>;
using Scan = uint32_t(const uint32_t *, uint32_t, uint32_t);
extern Scan avx2, avx512, neon;

inline Scan *selectSimd(std::string &name)
{
#if defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 1);
    auto state = (regs[2] & (1 << 27)) ? _xgetbv(0) : 0;
    bool fma = (regs[2] & (1 << 12)) != 0;
    __cpuidex(regs, 7, 0);
    // MSVC /arch permits BMI1, AVX2, BMI2 and the F, DQ, CD, BW, VL set.
    constexpr unsigned avx2Bits = (1u << 3) | (1u << 5) | (1u << 8);
    constexpr unsigned wideBits = (1u << 16) | (1u << 17) | (1u << 28) |
                                  (1u << 30) | (1u << 31);
    bool narrow = fma && (state & 6) == 6 && (regs[1] & avx2Bits) == avx2Bits;
    bool wide = narrow && (state & 0xe6) == 0xe6 && (regs[1] & wideBits) == wideBits;
#else
    bool narrow = __builtin_cpu_supports("avx2");
    bool wide = __builtin_cpu_supports("avx512f");
#endif
    if (wide && (name.empty() || name == "avx512")) {
        name = "avx512";
        return avx512;
    }
    if (narrow && (name.empty() || name == "avx2")) {
        name = "avx2";
        return avx2;
    }
#else
    if (name.empty() || name == "neon") {
        name = "neon";
        return neon;
    }
#endif
    if (!name.empty()) {
        throw std::runtime_error("requested SIMD ISA unavailable");
    }
    return nullptr;
}

struct Lookup {
    struct Entry {
        uint32_t key = 0, slot = UINT32_MAX;
    };

    const Keys &keys, &hot;
    Keys padded, rank, tree, remap;
    std::vector<Entry> hash;
    uint32_t shift = 32;
    Scan *simd;
    Perfect perfect;

    uint32_t bucket(uint32_t key) const
    {
        return (key * 2654435769u) >> shift;
    }

    void buildTree(size_t node, uint32_t &slot)
    {
        if (node < tree.size()) {
            buildTree(node * 2, slot);
            tree[node] = keys[slot];
            remap[node] = slot++;
            buildTree(node * 2 + 1, slot);
        }
    }

    Lookup(const Keys &sorted, const Keys &order, const Keys &ordinals,
           Scan *scan, const std::string &solves)
        : keys(sorted), hot(order), padded(keys), rank(ordinals),
          tree(keys.size() + 1), remap(tree.size()), simd(scan),
          perfect(keys, hot, solves)
    {
        padded.resize(keys.size() + 15, keys.back());
        uint32_t slot = 0;
        buildTree(1, slot);
        size_t size = 1;
        while (size < 2 * keys.size()) {
            size *= 2;
            --shift;
        }
        hash.resize(size);
        for (slot = 0; slot < keys.size(); ++slot) {
            auto key = keys[slot];
            size_t pos = bucket(key);
            while (hash[pos].slot != UINT32_MAX) {
                pos = (pos + 1) & (size - 1);
            }
            hash[pos] = { key, slot };
        }
    }

    // Traces are validated once, before timing. RawDog is a member-only index.
    template<unsigned Method>
    uint32_t find(uint32_t key) const
    {
        auto n = static_cast<uint32_t>(keys.size());
        if constexpr (Method == 1 || Method == 3) {
            const auto &scan = Method == 1 ? keys : hot;
            for (uint32_t i = 0; i < n; ++i) {
                if (scan[i] == key) {
                    return Method == 1 ? i : rank[i];
                }
            }
        } else if constexpr (Method == 2) {
            return simd(padded.data(), n, key);
        } else if constexpr (Method == 4) {
            int low = 0, high = static_cast<int>(n) - 1;
            while (low <= high) {
                int mid = low + (high - low) / 2;
                if (key == keys[mid]) {
                    return mid;
                }
                if (key < keys[mid]) {
                    high = mid - 1;
                } else {
                    low = mid + 1;
                }
            }
        } else if constexpr (Method == 5) {
            uint32_t base = 0;
            while (n > 1) {
                auto half = n / 2;
                base = keys[base + half] <= key ? base + half : base;
                n -= half;
            }
            return keys[base] == key ? base : UINT32_MAX;
        } else if constexpr (Method == 6) {
            size_t i = 1;
            while (i <= n) {
                if (2 * i <= n) {
#ifdef _M_X64
                    _mm_prefetch(reinterpret_cast<const char*>(&tree[2*i]), _MM_HINT_T0);
#elif !defined(_MSC_VER)
                    __builtin_prefetch(&tree[2*i]);
#elif defined(_M_ARM64)
                    __prefetch(&tree[2*i]);
#endif
                }
                i = 2 * i + (key > tree[i]);
            }
            // Remove the final left edge and all trailing right edges.
            while (i & 1) {
                i >>= 1;
            }
            i >>= 1;
            if (i && tree[i] == key) {
                return remap[i];
            }
        } else if constexpr (Method == 7) {
            size_t pos = bucket(key);
            while (hash[pos].slot != UINT32_MAX) {
                if (hash[pos].key == key) {
                    return hash[pos].slot;
                }
                pos = (pos + 1) & (hash.size() - 1);
            }
        } else {
            return perfect.lookup(Method - 8, key);
        }
        return UINT32_MAX;
    }
};

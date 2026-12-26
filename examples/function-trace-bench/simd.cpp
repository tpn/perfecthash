// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif

uint32_t neon(const uint32_t *keys, uint32_t count, uint32_t key)
{
    const auto target = vdupq_n_u32(key);
    for (uint32_t i = 0; i < count; i += 4) {
        auto mask = vceqq_u32(target, vld1q_u32(keys + i));
        if (vmaxvq_u32(mask)) {
            const uint32_t lanes[] = {0, 1, 2, 3};
            return i + vminvq_u32(vorrq_u32(vmvnq_u32(mask), vld1q_u32(lanes)));
        }
    }
    return UINT32_MAX;
}
#else
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

static unsigned firstBit(unsigned bits)
{
#ifdef _MSC_VER
    unsigned long index;
    _BitScanForward(&index, bits);
    return index;
#else
    return __builtin_ctz(bits);
#endif
}

// The backing allocation includes 15 extra copies of the last member.
#ifdef WIDE
uint32_t avx512(const uint32_t *keys, uint32_t count, uint32_t key)
{
    auto target = _mm512_set1_epi32(key);
    for (uint32_t i = 0; i < count; i += 16) {
        auto match = _mm512_cmpeq_epi32_mask(target, _mm512_loadu_si512(keys + i));
        if (match) {
            return i + firstBit(match);
        }
    }
    return UINT32_MAX;
}
#else
uint32_t avx2(const uint32_t *keys, uint32_t count, uint32_t key)
{
    auto target = _mm256_set1_epi32(key);
    for (uint32_t i = 0; i < count; i += 8) {
        auto chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(keys + i));
        auto mask = _mm256_cmpeq_epi32(target, chunk);
        auto match = _mm256_movemask_ps(_mm256_castsi256_ps(mask));
        if (match) {
            return i + firstBit(match);
        }
    }
    return UINT32_MAX;
}
#endif
#endif

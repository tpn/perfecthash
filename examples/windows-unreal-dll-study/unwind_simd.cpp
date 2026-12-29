// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "unwind_simd.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
#include <intrin.h>
#endif
#include <immintrin.h>
#else
#error "Unwind SIMD lookup requires x64 or ARM64"
#endif

namespace unwind {

#if defined(__aarch64__) || defined(_M_ARM64)

uint32_t check_leaf(const Leaf& leaf, uint32_t rva)
{
    const auto pc = vdupq_n_u32(rva);
    auto match = [&](unsigned i) {
        return vandq_u32(vcleq_u32(vld1q_u32(leaf.begin + i), pc),
                         vcgtq_u32(vld1q_u32(leaf.end + i), pc));
    };
    const uint32_t bits[] = {1, 2, 4, 8};
    const auto lanes = vld1q_u32(bits);
    return vaddvq_u32(vorrq_u32(vandq_u32(match(0), lanes),
                                vandq_u32(match(4), vshlq_n_u32(lanes, 4))));
}

bool has_avx2() { return false; }

#else

uint32_t check_leaf(const Leaf& leaf, uint32_t rva)
{
    // Flip the high bit to compare unsigned RVAs with signed PCMPGTD.
    const auto pc = _mm_set1_epi32(static_cast<int32_t>(int64_t(rva) + INT32_MIN));
    auto load = [](const uint32_t* p) {
        const auto v = _mm_load_si128(reinterpret_cast<const __m128i*>(p));
        return _mm_xor_si128(v, _mm_set1_epi32(INT32_MIN));
    };
    auto match = [&](unsigned i) {
        const auto mask = _mm_andnot_si128(
            _mm_cmpgt_epi32(load(leaf.begin + i), pc),
            _mm_cmpgt_epi32(load(leaf.end + i), pc));
        return _mm_movemask_ps(_mm_castsi128_ps(mask));
    };
    return match(0) | (match(4) << 4);
}

bool has_avx2()
{
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuid(regs, 1);
    // /arch:AVX2 also permits FMA and BMI instructions. Check OSXSAVE
    // before reading XCR0 and require both XMM and YMM state.
    constexpr int avx = (1 << 12) | (1 << 27) | (1 << 28);
    if ((regs[2] & avx) != avx || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    constexpr int avx2 = (1 << 3) | (1 << 5) | (1 << 8);
    return (regs[1] & avx2) == avx2;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

#endif

} // namespace unwind

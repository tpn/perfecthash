// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "unwind_simd.hpp"

#include <immintrin.h>

namespace unwind {

uint32_t check_avx2(const Leaf& leaf, uint32_t rva)
{
    const auto pc = _mm256_set1_epi32(static_cast<int32_t>(int64_t(rva) + INT32_MIN));
    auto load = [](const uint32_t* p) {
        const auto v = _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
        return _mm256_xor_si256(v, _mm256_set1_epi32(INT32_MIN));
    };
    const auto mask = _mm256_andnot_si256(
        _mm256_cmpgt_epi32(load(leaf.begin), pc),
        _mm256_cmpgt_epi32(load(leaf.end), pc));
    return _mm256_movemask_ps(_mm256_castsi256_ps(mask));
}

} // namespace unwind

// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace unwind {

// One cache line. Empty lanes have begin == end and can never match.
struct alignas(64) Leaf {
    uint32_t begin[8]{}, end[8]{};
};

// Bit i represents begin[i] <= rva < end[i], including overlapping ranges.
using CheckLeaf = uint32_t (*)(const Leaf&, uint32_t);
uint32_t check_leaf(const Leaf& leaf, uint32_t rva);
bool has_avx2();
#if defined(__x86_64__) || defined(_M_X64)
uint32_t check_avx2(const Leaf& leaf, uint32_t rva);
#endif

} // namespace unwind

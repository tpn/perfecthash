/*++

Copyright (c) 2023-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashTableHashExCpp.hpp

Abstract:

    This module implements templated C++ hash routines suitable for both host
    and CUDA device execution across the curated solver hash set.

--*/

#pragma once

#include "stdafx.h"

enum class PhCuGraphLayout : uint8_t {
    ClassicPow2,
    BipartitePow2,
    FastRange
};

FORCEINLINE
HOST
DEVICE
ULONG
RotateRight(
    _In_ ULONG Value,
    _In_ ULONG Shift
    )
{
#ifdef __CUDA_ARCH__
    return __funnelshift_r(Value, Value, Shift);
#else
    return (Value >> Shift) | (Value << ((32u - Shift) & 31u));
#endif
}

FORCEINLINE
HOST
DEVICE
ULONG
GraphCuFastRange(
    _In_ ULONG Value,
    _In_ ULONG Range
    )
{
#ifdef __CUDA_ARCH__
    return __umulhi(Value, Range);
#else
    return (ULONG)(((ULONGLONG)Value * Range) >> 32);
#endif
}

//
// Keep both products at full width until the final range reduction.
// MultiplyShiftR rotates for FastRange and shifts and masks for Pow2.
// The RX variants need only the common final shift for Pow2.
//

template<typename GraphType, PERFECT_HASH_HASH_FUNCTION_ID HashId,
         PhCuGraphLayout Layout, typename Shape>
FORCEINLINE
HOST
DEVICE
typename GraphType::VertexPairType
GraphCuHashKey(
    _In_ const Shape *Graph,
    _In_ typename GraphType::KeyType Key,
    _In_ const GRAPH_SEEDS &GraphSeeds
    )
{
    using VertexType = typename GraphType::VertexType;
    constexpr bool ShiftR = HashId == PerfectHashHashMultiplyShiftRFunctionId;
    [[maybe_unused]] const ULONG Shift1 = GraphSeeds.Seed3Bytes.Byte1 & 31u;
    [[maybe_unused]] const ULONG Shift2 = GraphSeeds.Seed3Bytes.Byte2 & 31u;
    [[maybe_unused]] const ULONG Shift3 = GraphSeeds.Seed3Bytes.Byte3 & 31u;
    typename GraphType::VertexPairType Pair;
    ULONG A = Key;
    ULONG B = Key;

    if constexpr (HashId == PerfectHashHashXorShiftMultiplyRXFunctionId) {
        A ^= A >> Shift2;
        B ^= B >> Shift3;
    }
    A *= GraphSeeds.Seed1;
    B *= GraphSeeds.Seed2;

    if constexpr (ShiftR && Layout == PhCuGraphLayout::FastRange) {
        A = RotateRight(A, Shift1);
        B = RotateRight(B, Shift2);
    } else if constexpr (HashId == PerfectHashHashMulshrolate2RXFunctionId ||
                         HashId == PerfectHashHashMulshrolate4RXFunctionId) {
        A = RotateRight(A, Shift2);
        B = RotateRight(B, Shift3);
    } else if constexpr (
        HashId == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId) {
        A ^= A >> Shift2;
        B ^= B >> Shift3;
    } else {
        static_assert(ShiftR ||
                      HashId == PerfectHashHashMultiplyShiftRXFunctionId ||
                      HashId == PerfectHashHashXorShiftMultiplyRXFunctionId);
    }
    if constexpr (
        HashId == PerfectHashHashMulshrolate4RXFunctionId ||
        HashId == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId) {
        A *= GraphSeeds.Seed4;
        B *= GraphSeeds.Seed5;
    }

    if constexpr (Layout == PhCuGraphLayout::FastRange) {
        A = GraphCuFastRange(A, Graph->Bank1Vertices);
        B = Graph->Bank1Vertices + GraphCuFastRange(B, Graph->Bank2Vertices);
    } else {
        if constexpr (ShiftR) {
            A = (A >> Shift1) & Graph->VertexMask;
            B = (B >> Shift2) & Graph->VertexMask;
        } else {
            A >>= Shift1;
            B >>= Shift1;
        }
        if constexpr (Layout == PhCuGraphLayout::BipartitePow2) {
            B += Graph->Bank1Vertices;
        }
    }

    Pair.Vertex1 = (VertexType)A;
    Pair.Vertex2 = (VertexType)B;
    return Pair;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookReduce.c

Abstract:

    SIMD reduction of four independent partial histograms and 64 thread
    stripes. All private rows have a multiple of 16 counters. Shared
    output is dense. Preserve the high word of any overflowing lane.

--*/

#include "WinHookAgent.h"

#if PH_HOOK_ARM64
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif

static
uint32x4_t
PhAddLanes(
    _In_ uint32x4_t Left,
    _In_ uint32x4_t Right,
    _Inout_updates_(4) PULONG Wraps
    )
{
    uint32x4_t Sum;
    uint32x4_t Carry;
    uint32_t Lanes[4];
    ULONG Lane;

    Sum = vaddq_u32(Left, Right);
    Carry = vcgtq_u32(Left, Sum);
    if (vmaxvq_u32(Carry)) {
        vst1q_u32(Lanes, Carry);
        for (Lane = 0; Lane < 4; Lane++) {
            if (Lanes[Lane]) {
                InterlockedIncrement((PLONG)&Wraps[Lane]);
            }
        }
    }
    return Sum;
}
#else
#include <immintrin.h>

//
// Treat the unsigned sign bit as a bias for signed vector comparison.
// The high word is shared with the hook and updated only on actual wrap.
//

static
__m256i
PhAddLanes(
    _In_ __m256i Left,
    _In_ __m256i Right,
    _Inout_updates_(8) PULONG Wraps
    )
{
    __m256i Sum;
    __m256i Sign;
    __m256i Carry;
    ULONG Mask;
    ULONG Lane;

    Sum = _mm256_add_epi32(Left, Right);
    Sign = _mm256_set1_epi32(INT32_MIN);
    Carry = _mm256_cmpgt_epi32(_mm256_xor_si256(Left, Sign),
                               _mm256_xor_si256(Sum, Sign));
    Mask = (ULONG)_mm256_movemask_ps(_mm256_castsi256_ps(Carry));
    while (_BitScanForward(&Lane, Mask)) {
        InterlockedIncrement((PLONG)&Wraps[Lane]);
        Mask &= Mask - 1;
    }
    return Sum;
}
#endif

VOID
PhMergeBatch(
    _Inout_ PPH_WIN_BANK Bank,
    _In_ ULONG Stride
    )
{
    ULONG Index;
#if PH_HOOK_ARM64
    uint32x4_t A;
    uint32x4_t B;
    uint32x4_t Sum;
    uint32_t *Values;
    uint32_t *Totals;

    //
    // A batch contains at most the drain threshold plus one ring.
    // Only the addition to the running epoch can overflow.
    //

    for (Index = 0; Index < Stride; Index += 4) {
        Values = (uint32_t *)(Bank->Histogram + Index);
        A = vaddq_u32(vld1q_u32(Values), vld1q_u32(Values + Stride));
        B = vaddq_u32(vld1q_u32(Values + 2 * Stride),
                      vld1q_u32(Values + 3 * Stride));
        Totals = (uint32_t *)(Bank->Reduced + Index);
        Sum = PhAddLanes(vld1q_u32(Totals), vaddq_u32(A, B),
                         &Bank->Wraps[Index]);
        vst1q_u32(Totals, Sum);
    }
#else
    __m256i A;
    __m256i B;
    __m256i *Values;
    __m256i *Totals;

    for (Index = 0; Index < Stride; Index += 8) {
        Values = (__m256i *)(Bank->Histogram + Index);
        A = _mm256_add_epi32(Values[0], Values[Stride / 8]);
        B = _mm256_add_epi32(Values[2 * Stride / 8], Values[3 * Stride / 8]);
        Totals = (__m256i *)(Bank->Reduced + Index);
        //
        // Pending events are bounded by the batch threshold plus one ring.
        // Only the addition into the running epoch can wrap here.
        //
        *Totals = PhAddLanes(*Totals, _mm256_add_epi32(A, B),
                             &Bank->Wraps[Index]);
    }
#endif
    ZeroMemory(Bank->Histogram, PH_HISTOGRAM_BANKS * Stride * sizeof(ULONG));
    Bank->Pending = 0;
}

VOID
PhFoldCounters(
    _Inout_ PPH_WIN_BANK Bank,
    _In_ ULONG Count,
    _In_ ULONG Stride,
    _Inout_ PPH_WIN_HOOK_STATUS Status
    )
{
    ULONG Index;
    ULONG Row;
    ULONG64 Total;
#if PH_HOOK_ARM64
    uint32x4_t Sum;
    uint32_t *Values;
#else
    __m256i Sum;
    __m256i *Values;
#endif

    if (Bank->Pending) {
        PhMergeBatch(Bank, Stride);
    }
#if PH_HOOK_ARM64
    for (Index = 0; Index < Stride; Index += 4) {
        Sum = vld1q_u32((uint32_t *)(Bank->Reduced + Index));
        for (Row = 0; Row < PH_STRIPES; Row++) {
            Values = (uint32_t *)(Bank->Stripes + Row * Stride + Index);
            Sum = PhAddLanes(Sum, vld1q_u32(Values), &Bank->Wraps[Index]);
        }
        vst1q_u32((uint32_t *)(Bank->Reduced + Index), Sum);
    }
#else
    for (Index = 0; Index < Count; Index += 8) {
        Sum = _mm256_load_si256((__m256i *)(Bank->Reduced + Index));
        for (Row = 0; Row < PH_STRIPES; Row++) {
            Values = (__m256i *)(Bank->Stripes + Row * Stride + Index);
            Sum = PhAddLanes(Sum, *Values, &Bank->Wraps[Index]);
        }
        _mm256_store_si256((__m256i *)(Bank->Reduced + Index), Sum);
    }
#endif
    Status->EventsDrained += Bank->Drained;
    Status->RingDrops += Bank->Drops;
    Bank->Drained = 0;
    Bank->Drops = 0;
    Status->SaturatedFunctions = 0;
    for (Index = 0; Index < Count; Index++) {
        Total = ((ULONG64)Bank->Wraps[Index] << 32) + Bank->Reduced[Index] +
                Bank->Counts[Index];
        Status->TotalEvents += Total;
        Status->SaturatedFunctions += Total > UINT32_MAX;
        Bank->Counts[Index] = (ULONG)min(Total, UINT32_MAX);
    }
    ZeroMemory(Bank->Wraps, Stride * sizeof(ULONG));
    ZeroMemory(Bank->Reduced, Stride * sizeof(ULONG));
    ZeroMemory(Bank->Stripes, PH_STRIPES * Stride * sizeof(ULONG));
}

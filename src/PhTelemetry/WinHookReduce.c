/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookReduce.c

Abstract:

    AVX2 reduction of four independent partial histograms and 64 thread
    stripes. All private rows have a multiple of 16 counters. Shared
    output is dense, so the last vector needs a bounded store.

--*/

#include "WinHookAgent.h"
#include <immintrin.h>

VOID
PhMergeBatch(
    _Inout_ PPH_WIN_BANK Bank,
    _In_ ULONG Stride
    )
{
    ULONG Index;
    __m256i A;
    __m256i B;
    __m256i *Values;
    __m256i *Totals;

    for (Index = 0; Index < Stride; Index += 8) {
        Values = (__m256i *)(Bank->Histogram + Index);
        A = _mm256_add_epi32(Values[0], Values[Stride / 8]);
        B = _mm256_add_epi32(Values[2 * Stride / 8], Values[3 * Stride / 8]);
        Totals = (__m256i *)(Bank->Reduced + Index);
        *Totals = _mm256_add_epi32(*Totals, _mm256_add_epi32(A, B));
    }
    ZeroMemory(Bank->Histogram, PH_HISTOGRAM_BANKS * Stride * sizeof(ULONG));
    Bank->Pending = 0;
}

VOID
PhFoldCounters(
    _Inout_ PPH_WIN_BANK Bank,
    _In_ ULONG Count,
    _In_ ULONG Stride
    )
{
    ULONG Index;
    ULONG Row;
    ULONG Tail[8];
    ULONG Lane;
    __m256i Sum;
    __m256i *Values;

    if (Bank->Pending) {
        PhMergeBatch(Bank, Stride);
    }
    for (Index = 0; Index < Count; Index += 8) {
        Sum = _mm256_load_si256((__m256i *)(Bank->Reduced + Index));
        for (Row = 0; Row < PH_STRIPES; Row++) {
            Values = (__m256i *)(Bank->Stripes + Row * Stride + Index);
            Sum = _mm256_add_epi32(Sum, *Values);
        }
        if (Index + 8 <= Count) {
            Values = (__m256i *)(Bank->Counts + Index);
            Sum = _mm256_add_epi32(Sum, _mm256_loadu_si256(Values));
            _mm256_storeu_si256(Values, Sum);
        } else {
            _mm256_storeu_si256((__m256i *)Tail, Sum);
            for (Lane = 0; Index + Lane < Count; Lane++) {
                Bank->Counts[Index + Lane] += Tail[Lane];
            }
        }
    }
    ZeroMemory(Bank->Reduced, Stride * sizeof(ULONG));
    ZeroMemory(Bank->Stripes, PH_STRIPES * Stride * sizeof(ULONG));
}

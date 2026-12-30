/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaSourceEmit.h

Abstract:

    This header defines shared internal helpers for emitting CUDA C++ runtime
    lookup routines across both offline (.cu) file generation and online NVRTC
    source emission.

--*/

#pragma once

#include "stdafx.h"
#include <stdint.h>

#define PERFECT_HASH_MAX_CUDA_DOWNSIZE_INLINE_RUNS 8u
#define PERFECT_HASH_MAX_CUDA_DOWNSIZE_BIT_RUNS 32u

typedef struct _PERFECT_HASH_CUDA_DOWNSIZE_BIT_RUN {
    ULONG StartBit;
    ULONG RunLength;
    ULONG OutOffset;
} PERFECT_HASH_CUDA_DOWNSIZE_BIT_RUN;
typedef PERFECT_HASH_CUDA_DOWNSIZE_BIT_RUN *PPERFECT_HASH_CUDA_DOWNSIZE_BIT_RUN;

//
// Share the host-side bit extraction plan with the AOT descriptor. Each
// consumer chooses its own cutoff for switching from runs to prefix masks.
//

FORCEINLINE
ULONG
PhGetCudaDownsizeRuns(
    _In_ ULONGLONG DownsizeBitmap,
    _Out_writes_to_(PERFECT_HASH_MAX_CUDA_DOWNSIZE_BIT_RUNS, return)
        PPERFECT_HASH_CUDA_DOWNSIZE_BIT_RUN Runs
    )
{
    ULONG Bit;
    ULONG RunCount;
    ULONG StartBit;
    ULONG RunLength;
    ULONG OutOffset;

    //
    // Decompose DownsizeBitmap into contiguous 1-bit runs (at most 32 runs
    // can exist in a 64-bit word).
    //

    Bit = 0;
    RunCount = 0;
    OutOffset = 0;

    while (Bit < 64u) {
        if (((DownsizeBitmap >> Bit) & 1ULL) == 0ULL) {
            Bit++;
            continue;
        }

        StartBit = Bit;
        RunLength = 0;
        while (Bit < 64u && ((DownsizeBitmap >> Bit) & 1ULL) != 0ULL) {
            RunLength++;
            Bit++;
        }

        Runs[RunCount].StartBit = StartBit;
        Runs[RunCount].RunLength = RunLength;
        Runs[RunCount].OutOffset = OutOffset;
        OutOffset += RunLength;
        RunCount++;
    }

    return RunCount;
}

FORCEINLINE
VOID
PhGetCudaDownsizeMoveMasks(
    _In_ ULONGLONG DownsizeBitmap,
    _Out_writes_(6) uint64_t *MoveMasks
    )
{
    ULONG Stage;
    ULONG Shift;
    ULONGLONG Mask;
    ULONGLONG Mk;
    ULONGLONG Mp;
    ULONGLONG Mv;

    Mask = DownsizeBitmap;
    Mk = (~Mask) << 1;

    for (Stage = 0; Stage < 6u; Stage++) {
        Mp = Mk ^ (Mk << 1);
        Mp = Mp ^ (Mp << 2);
        Mp = Mp ^ (Mp << 4);
        Mp = Mp ^ (Mp << 8);
        Mp = Mp ^ (Mp << 16);
        Mp = Mp ^ (Mp << 32);
        Mv = Mp & Mask;
        MoveMasks[Stage] = Mv;
        Shift = (1u << Stage);
        Mask = (Mask ^ Mv) | (Mv >> Shift);
        Mk = Mk & (~Mp);
    }
}

/*++

Routine Description:

    Emits a constant-time CUDA C++ `downsize_key()` helper specialized to the
    supplied 64-bit DownsizeBitmap.  When the bitmap decomposes into at most
    PERFECT_HASH_MAX_CUDA_DOWNSIZE_INLINE_RUNS contiguous 1-bit runs, emits
    fused right-shift and mask expressions (`StartBit >= OutOffset` holds for
    every run).  Otherwise emits a 6-stage constant-mask parallel-prefix
    compress (Hacker's Delight 7-4) with zero loops and zero warp divergence.

Arguments:

    OutputPointer - Supplies the address of the output character cursor;
        updated on return to point past the emitted routine.

    DownsizeBitmap - Supplies the 64-bit key downsize extraction mask, or 0ULL
        when keys were not downsized.

    UseStdNamespace - Supplies TRUE to qualify `uint64_t` as `std::uint64_t`
        (offline `<cstdint>` emission), or FALSE to emit unqualified `uint64_t`
        (online `<stdint.h>` NVRTC emission).

Return Value:

    None.

--*/
FORCEINLINE
VOID
EmitPerfectHashCudaDownsizeKeyRoutine(
    _Inout_ PCHAR *OutputPointer,
    _In_ ULONGLONG DownsizeBitmap,
    _In_ BOOLEAN UseStdNamespace
    )
{
    PCHAR Output;
    ULONG Stage;
    ULONG Shift;
    ULONG RunCount;
    ULONG RunIndex;
    ULONG StartBit;
    ULONG RunLength;
    ULONG OutOffset;
    ULONG RightShift;
    ULONGLONG RunMask;
    ULONGLONG ShiftedMask;
    uint64_t MoveMasks[6];
    PERFECT_HASH_CUDA_DOWNSIZE_BIT_RUN Runs[
        PERFECT_HASH_MAX_CUDA_DOWNSIZE_BIT_RUNS
    ];

    Output = *OutputPointer;

    if (UseStdNamespace != FALSE) {
        OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE key_type "
                   "downsize_key(std::uint64_t key) noexcept {\n");
    } else {
        OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE key_type "
                   "downsize_key(uint64_t key) noexcept {\n");
    }
    OUTPUT_RAW("    key &= original_key_mask;\n");

    if (DownsizeBitmap == 0ULL) {
        OUTPUT_RAW("    return static_cast<key_type>(key & key_mask);\n");
        OUTPUT_RAW("}\n\n");
        *OutputPointer = Output;
        return;
    }

    RunCount = PhGetCudaDownsizeRuns(DownsizeBitmap, Runs);
    if (RunCount <= PERFECT_HASH_MAX_CUDA_DOWNSIZE_INLINE_RUNS) {
        if (UseStdNamespace != FALSE) {
            OUTPUT_RAW("    std::uint64_t result = ");
        } else {
            OUTPUT_RAW("    uint64_t result = ");
        }

        for (RunIndex = 0; RunIndex < RunCount; RunIndex++) {
            StartBit = Runs[RunIndex].StartBit;
            RunLength = Runs[RunIndex].RunLength;
            OutOffset = Runs[RunIndex].OutOffset;
            RightShift = StartBit - OutOffset;

            if (RunLength >= 64u) {
                ShiftedMask = ~0ULL;
            } else {
                RunMask = (1ULL << RunLength) - 1ULL;
                ShiftedMask = RunMask << OutOffset;
            }

            if (RunIndex > 0u) {
                OUTPUT_RAW(" |\n        ");
            }

            if (RightShift == 0u) {
                OUTPUT_RAW("(key & ");
                OUTPUT_HEX64(ShiftedMask);
                OUTPUT_RAW("ULL)");
            } else {
                OUTPUT_RAW("((key >> ");
                OUTPUT_INT(RightShift);
                OUTPUT_RAW("u) & ");
                OUTPUT_HEX64(ShiftedMask);
                OUTPUT_RAW("ULL)");
            }
        }

        OUTPUT_RAW(";\n");
        OUTPUT_RAW("    return static_cast<key_type>(result & key_mask);\n");
        OUTPUT_RAW("}\n\n");
        *OutputPointer = Output;
        return;
    }

    PhGetCudaDownsizeMoveMasks(DownsizeBitmap, MoveMasks);

    if (UseStdNamespace != FALSE) {
        OUTPUT_RAW("    std::uint64_t x = key & downsize_bitmap;\n");
        OUTPUT_RAW("    std::uint64_t t;\n");
    } else {
        OUTPUT_RAW("    uint64_t x = key & downsize_bitmap;\n");
        OUTPUT_RAW("    uint64_t t;\n");
    }

    for (Stage = 0; Stage < 6u; Stage++) {
        if (MoveMasks[Stage] == 0ULL) {
            continue;
        }

        Shift = (1u << Stage);
        OUTPUT_RAW("    t = x & ");
        OUTPUT_HEX64(MoveMasks[Stage]);
        OUTPUT_RAW("ULL;\n");
        OUTPUT_RAW("    x = (x ^ t) | (t >> ");
        OUTPUT_INT(Shift);
        OUTPUT_RAW("u);\n");
    }

    OUTPUT_RAW("    return static_cast<key_type>(x & key_mask);\n");
    OUTPUT_RAW("}\n\n");

    *OutputPointer = Output;
    return;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

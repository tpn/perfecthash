/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Downsize64.h

Abstract:

    Internal declarations and runtime dispatch helpers for 64-bit to 32-bit
    parallel bit-extraction key downsizing across x86-64 BMI2 (PEXT), ARMv9
    SVE2 BitPerm (FEAT_SVE_BitPerm / BEXT), and portable C fallback paths.

--*/

#pragma once

#include "stdafx.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER) && !defined(__clang__) && \
    (defined(_M_AMD64) || defined(_M_X64))
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

//
// Filling a gap between runs costs its width and eliminates one run.
// Fill the smallest remaining gap first. Neither the selected bits nor
// the ordering guaranteed by the critical positions can be lost.
//

static inline
ULONGLONG
PhJoinDownsizeRuns(
    _In_ PRTL Rtl,
    _In_ ULONGLONG Mask,
    _In_ ULONG Limit
    )
{
    ULONGLONG Rest;
    ULONGLONG Start;
    ULONGLONG Gap;
    ULONGLONG Best;
    ULONG Width;
    ULONG Shortest;
    ULONG Used;

    Used = (ULONG)Rtl->PopulationCount64(Mask);
    while (Used < Limit) {
        Rest = Mask;
        Shortest = Limit - Used + 1;
        Best = 0;
        while (Rest) {
            Start = Rest & (0ULL - Rest);
            Rest &= Rest + Start;
            if (!Rest) {
                break;
            }
            Gap = ((Rest & (0ULL - Rest)) - Start) & ~Mask;
            Width = (ULONG)Rtl->PopulationCount64(Gap);
            if (Width < Shortest) {
                Shortest = Width;
                Best = Gap;
            }
        }
        if (!Best) {
            break;
        }
        Mask |= Best;
        Used += Shortest;
    }
    return Mask;
}

BOOLEAN
PhHasArm64Sve2BitPerm(
    VOID
    );

VOID
PhResetArm64Sve2BitPermCacheForTesting(
    VOID
    );

DECLSPEC_NOINLINE
uint64_t
PhExtractBits64Sve2BitPerm(
    _In_ uint64_t Value,
    _In_ uint64_t Mask
    );

DECLSPEC_NOINLINE
VOID
PhDownsizeChunk64Sve2BitPerm(
    _In_reads_bytes_(Count * sizeof(uint64_t)) const void *Keys,
    _In_ size_t Count,
    _In_ uint64_t Mask,
    _Out_writes_bytes_(Count * sizeof(uint32_t)) void *Out32
    );

#if (defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__))

#define PH_HAS_X86_BMI2_DISPATCH 1

__attribute__((target("bmi2")))
static inline
uint64_t
PhExtractBits64Bmi2Fast(
    _In_ uint64_t Value,
    _In_ uint64_t Mask
    )
{
    return (uint64_t)__builtin_ia32_pext_di(
        (unsigned long long)Value,
        (unsigned long long)Mask
    );
}

__attribute__((target("bmi2")))
static inline
VOID
PhDownsizeChunk64Bmi2Fast(
    _In_reads_bytes_(Count * sizeof(uint64_t)) const void *Keys,
    _In_ size_t Count,
    _In_ uint64_t Mask,
    _Out_writes_bytes_(Count * sizeof(uint32_t)) void *Out32
    )
{
    const char *KeyBytes;
    char *OutBytes;
    size_t Index;
    ULONGLONG KeyValue;
    ULONG Downsized;

    KeyBytes = (const char *)Keys;
    OutBytes = (char *)Out32;

    for (Index = 0; Index < Count; Index++) {
        memcpy(&KeyValue,
               KeyBytes + (Index * sizeof(KeyValue)),
               sizeof(KeyValue));
        Downsized = (ULONG)__builtin_ia32_pext_di(
            (unsigned long long)KeyValue,
            (unsigned long long)Mask
        );
        memcpy(OutBytes + (Index * sizeof(Downsized)),
               &Downsized,
               sizeof(Downsized));
    }
}

#elif defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_X64))

#define PH_HAS_X86_BMI2_DISPATCH 1

static inline
uint64_t
PhExtractBits64Bmi2Fast(
    _In_ uint64_t Value,
    _In_ uint64_t Mask
    )
{
    return (uint64_t)_pext_u64(
        (unsigned __int64)Value,
        (unsigned __int64)Mask
    );
}

static inline
VOID
PhDownsizeChunk64Bmi2Fast(
    _In_reads_bytes_(Count * sizeof(uint64_t)) const void *Keys,
    _In_ size_t Count,
    _In_ uint64_t Mask,
    _Out_writes_bytes_(Count * sizeof(uint32_t)) void *Out32
    )
{
    const char *KeyBytes;
    char *OutBytes;
    size_t Index;
    ULONGLONG KeyValue;
    ULONG Downsized;

    KeyBytes = (const char *)Keys;
    OutBytes = (char *)Out32;

    for (Index = 0; Index < Count; Index++) {
        memcpy(&KeyValue,
               KeyBytes + (Index * sizeof(KeyValue)),
               sizeof(KeyValue));
        Downsized = (ULONG)_pext_u64(
            (unsigned __int64)KeyValue,
            (unsigned __int64)Mask
        );
        memcpy(OutBytes + (Index * sizeof(Downsized)),
               &Downsized,
               sizeof(Downsized));
    }
}

#endif

static inline
VOID
PhDownsizeChunk64Scalar(
    _In_reads_bytes_(Count * sizeof(uint64_t)) const void *Keys,
    _In_ size_t Count,
    _In_ uint64_t Mask,
    _Out_writes_bytes_(Count * sizeof(uint32_t)) void *Out32
    )
{
    const char *KeyBytes;
    char *OutBytes;
    size_t Index;
    ULONGLONG KeyValue;
    ULONG Downsized;

    KeyBytes = (const char *)Keys;
    OutBytes = (char *)Out32;

    for (Index = 0; Index < Count; Index++) {
        memcpy(&KeyValue,
               KeyBytes + (Index * sizeof(KeyValue)),
               sizeof(KeyValue));
        Downsized = (ULONG)ExtractBits64_C(KeyValue, (ULONGLONG)Mask);
        memcpy(OutBytes + (Index * sizeof(Downsized)),
               &Downsized,
               sizeof(Downsized));
    }
}

static inline
uint64_t
PhExtractBits64Fast(
    _In_opt_ PRTL Rtl,
    _In_ uint64_t Value,
    _In_ uint64_t Mask
    )
{
#if defined(PH_HAS_X86_BMI2_DISPATCH)
    if (Rtl != NULL && Rtl->CpuFeatures.BMI2 != FALSE) {
        return PhExtractBits64Bmi2Fast(Value, Mask);
    }
#elif defined(PH_HAS_ARM64_SVE2_BITPERM) && \
    (defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    UNREFERENCED_PARAMETER(Rtl);
    if (PhHasArm64Sve2BitPerm() != FALSE) {
        return PhExtractBits64Sve2BitPerm(Value, Mask);
    }
#else
    UNREFERENCED_PARAMETER(Rtl);
#endif

    return (uint64_t)ExtractBits64_C((ULONGLONG)Value, (ULONGLONG)Mask);
}

//
// Downsize Count naturally element-aligned 64-bit keys into 32-bit values.
// Void pointers are used so LP64/LLP64 callers may pass either uint64_t*/ULONG*
// or ULONGLONG*/uint32_t* storage without strict-aliasing pointer casts; Keys
// and Out32 must remain 8-byte and 4-byte aligned respectively.
//

static inline
VOID
PhDownsizeKeys64To32(
    _In_opt_ PRTL Rtl,
    _In_reads_bytes_(Count * sizeof(uint64_t)) const void *Keys,
    _In_ size_t Count,
    _In_ uint64_t Mask,
    _Out_writes_bytes_(Count * sizeof(uint32_t)) void *Out32
    )
{
    if (Count == 0) {
        return;
    }

#if defined(PH_HAS_X86_BMI2_DISPATCH)
    if (Rtl != NULL && Rtl->CpuFeatures.BMI2 != FALSE) {
        PhDownsizeChunk64Bmi2Fast(Keys, Count, Mask, Out32);
        return;
    }
#elif defined(PH_HAS_ARM64_SVE2_BITPERM) && \
    (defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    UNREFERENCED_PARAMETER(Rtl);
    if (PhHasArm64Sve2BitPerm() != FALSE) {
        PhDownsizeChunk64Sve2BitPerm(Keys, Count, Mask, Out32);
        return;
    }
#else
    UNREFERENCED_PARAMETER(Rtl);
#endif

    PhDownsizeChunk64Scalar(Keys, Count, Mask, Out32);
}

#ifdef __cplusplus
}
#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Downsize64Test.c

Abstract:

    Unit tests verifying exact bit-for-bit parity between portable scalar
    ExtractBits64_C, x86-64 BMI2 PEXT, and ARMv9 FEAT_SVE_BitPerm (BEXT)
    across edge masks, non-vector-aligned element offsets, zero counts, and
    predicated SVE vector tails.

--*/

#include "stdafx.h"
#include "Downsize64.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64)) && \
    defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#if defined(__linux__) && (defined(__aarch64__) || defined(__arm64__))
#include <asm/hwcap.h>
#include <sys/auxv.h>

#ifndef AT_HWCAP
#define AT_HWCAP 16
#endif

#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif

#ifndef HWCAP_SVE
#define HWCAP_SVE (1UL << 22)
#endif

#ifndef HWCAP2_SVEBITPERM
#define HWCAP2_SVEBITPERM (1UL << 4)
#endif
#elif defined(_WIN32) && \
    (defined(_M_ARM64) || defined(__aarch64__) || defined(__arm64__))
#ifndef PF_ARM_SVE_INSTRUCTIONS_AVAILABLE
#define PF_ARM_SVE_INSTRUCTIONS_AVAILABLE 46
#endif

#ifndef PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE
#define PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE 47
#endif

#ifndef PF_ARM_SVE_BITPERM_INSTRUCTIONS_AVAILABLE
#define PF_ARM_SVE_BITPERM_INSTRUCTIONS_AVAILABLE 51
#endif
#endif

static RTL TestRtlBmi2;

static
BOOLEAN
HostSupportsArm64Sve2BitPerm(
    VOID
    )
{
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm64__)) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    unsigned long HwCap;
    unsigned long HwCap2;

    HwCap = getauxval(AT_HWCAP);
    HwCap2 = getauxval(AT_HWCAP2);
    if ((HwCap & HWCAP_SVE) != 0 &&
        (HwCap2 & HWCAP2_SVEBITPERM) != 0) {
        return TRUE;
    }
#elif defined(_WIN32) && \
    (defined(_M_ARM64) || defined(__aarch64__) || defined(__arm64__)) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    if (IsProcessorFeaturePresent(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE) != FALSE &&
        IsProcessorFeaturePresent(PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE) != FALSE &&
        IsProcessorFeaturePresent(
            PF_ARM_SVE_BITPERM_INSTRUCTIONS_AVAILABLE) != FALSE) {
        return TRUE;
    }
#endif

    return FALSE;
}

static
BOOLEAN
QueryRequireSve2BitPermMode(
    _In_ int Argc,
    _In_reads_(Argc) char **Argv
    )
{
    int ArgIndex;
#if defined(_WIN32)
    CHAR EnvBuffer[16] = { 0 };
    DWORD EnvLength;
#else
    const char *EnvValue;
#endif

    for (ArgIndex = 1; ArgIndex < Argc; ArgIndex++) {
        if (strcmp(Argv[ArgIndex], "--require-sve2-bitperm") == 0) {
            return TRUE;
        }
    }

#if defined(_WIN32)
    EnvLength = GetEnvironmentVariableA("PERFECT_HASH_REQUIRE_SVE2_BITPERM",
                                        EnvBuffer,
                                        ARRAYSIZE(EnvBuffer));
    if (EnvLength > 0 && !(EnvLength == 1 && EnvBuffer[0] == '0')) {
        return TRUE;
    }
#else
    EnvValue = getenv("PERFECT_HASH_REQUIRE_SVE2_BITPERM");
    if (EnvValue != NULL && EnvValue[0] != '\0' &&
        !(EnvValue[0] == '0' && EnvValue[1] == '\0')) {
        return TRUE;
    }
#endif

    return FALSE;
}

static
BOOLEAN
HostSupportsX86Bmi2(
    VOID
    )
{
#if (defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64))
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return (__builtin_cpu_supports("bmi2") != 0) ? TRUE : FALSE;
#elif defined(_MSC_VER)
    int CpuInfo[4] = {0, 0, 0, 0};

    __cpuid(CpuInfo, 0);
    if (CpuInfo[0] < 7) {
        return FALSE;
    }
    __cpuidex(CpuInfo, 7, 0);
    return ((CpuInfo[1] & (1 << 8)) != 0) ? TRUE : FALSE;
#else
    return FALSE;
#endif
#else
    return FALSE;
#endif
}

static
uint64_t
NextSplitMix64(
    _Inout_ uint64_t *State
    )
{
    uint64_t Value;

    *State += 0x9E3779B97F4A7C15ULL;
    Value = *State;
    Value = (Value ^ (Value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    Value = (Value ^ (Value >> 27)) * 0x94D049BB133111EBULL;
    return Value ^ (Value >> 31);
}

static
void
SetDisableSve2Env(
    _In_opt_ const char *Value
    )
{
#if defined(_WIN32)
    (VOID)SetEnvironmentVariableA("PERFECT_HASH_DISABLE_SVE2_BITPERM", Value);
#else
    if (Value == NULL) {
        unsetenv("PERFECT_HASH_DISABLE_SVE2_BITPERM");
    } else {
        setenv("PERFECT_HASH_DISABLE_SVE2_BITPERM", Value, 1);
    }
#endif
    PhResetArm64Sve2BitPermCacheForTesting();
}

int
main(
    int Argc,
    char **Argv
    )
{
    static const uint64_t Masks[] = {
        0x0000000000000000ULL,
        0x0000000000000001ULL,
        0x8000000000000000ULL,
        0x8000000000000001ULL,
        0x00000000FFFFFFFFULL,
        0xFFFFFFFF00000000ULL,
        0x5555555555555555ULL,
        0xAAAAAAAAAAAAAAAAULL,
        0x800000FF00FF0001ULL,
        0xF00F0FF000F0F00FULL,
        0x0102040810204080ULL,
        0xC3C3C3C33C3C3C3CULL,
    };
    uint64_t KeysBuffer[160];
    uint32_t Expected[160];
    uint32_t Actual[160];
    uint64_t RngState;
    size_t MaskIndex;
    size_t Count;
    size_t Offset;
    size_t Index;
    BOOLEAN HostArm64Sve2BitPerm;
    BOOLEAN RequireSve2BitPerm;
    BOOLEAN ExpectedSve2Dispatch;
    BOOLEAN HwHasSve2BitPerm;
    BOOLEAN HwHasX86Bmi2;
    PRTL ActiveRtl;

    RngState = 0x20261212B17BEEFULL;
    for (Index = 0; Index < ARRAYSIZE(KeysBuffer); Index++) {
        KeysBuffer[Index] = NextSplitMix64(&RngState);
    }
    KeysBuffer[0] = 0ULL;
    KeysBuffer[1] = ~0ULL;
    KeysBuffer[2] = 0x8000000000000001ULL;
    KeysBuffer[3] = 0x7FFFFFFFFFFFFFFEULL;

    SetDisableSve2Env(NULL);
    HostArm64Sve2BitPerm = HostSupportsArm64Sve2BitPerm();
    RequireSve2BitPerm = QueryRequireSve2BitPermMode(Argc, Argv);
#if defined(PH_HAS_ARM64_SVE2_BITPERM)
    ExpectedSve2Dispatch = HostArm64Sve2BitPerm;
#else
    UNREFERENCED_PARAMETER(HostArm64Sve2BitPerm);
    ExpectedSve2Dispatch = FALSE;
#endif

    HwHasSve2BitPerm = PhHasArm64Sve2BitPerm();
    if (HwHasSve2BitPerm != ExpectedSve2Dispatch) {
        fprintf(stderr,
                "PhHasArm64Sve2BitPerm() mismatch against independent host "
                "probe: got=%u expected=%u\n",
                (unsigned)HwHasSve2BitPerm,
                (unsigned)ExpectedSve2Dispatch);
        return 1;
    }

    if (RequireSve2BitPerm != FALSE && HwHasSve2BitPerm == FALSE) {
        fprintf(stderr,
                "SVE2 BitPerm acceleration required (--require-sve2-bitperm), "
                "but PhHasArm64Sve2BitPerm() returned FALSE.\n");
        return 1;
    }

    HwHasX86Bmi2 = HostSupportsX86Bmi2();
    memset(&TestRtlBmi2, 0, sizeof(TestRtlBmi2));
    if (HwHasX86Bmi2 != FALSE) {
        TestRtlBmi2.CpuFeatures.BMI2 = TRUE;
        ActiveRtl = &TestRtlBmi2;
    } else {
        ActiveRtl = NULL;
    }

    //
    // Zero-length downsize must be a safe no-op even with NULL pointers.
    //

    PhDownsizeKeys64To32(NULL, NULL, 0, Masks[6], NULL);
    PhDownsizeKeys64To32(ActiveRtl, NULL, 0, Masks[6], NULL);
    if (HwHasSve2BitPerm != FALSE) {
        PhDownsizeChunk64Sve2BitPerm(NULL, 0, Masks[6], NULL);
    }

    for (MaskIndex = 0; MaskIndex < ARRAYSIZE(Masks); MaskIndex++) {
        const uint64_t Mask = Masks[MaskIndex];

        for (Index = 0; Index < 32; Index++) {
            const uint64_t Key = KeysBuffer[Index];
            const uint64_t Exp64 = (uint64_t)ExtractBits64_C(
                (ULONGLONG)Key,
                (ULONGLONG)Mask
            );
            const uint64_t GotScalar = PhExtractBits64Fast(NULL, Key, Mask);
            const uint64_t GotFast = PhExtractBits64Fast(ActiveRtl, Key, Mask);

            if (GotScalar != Exp64 || GotFast != Exp64) {
                fprintf(stderr,
                        "PhExtractBits64Fast mismatch: mask=0x%llx key=0x%llx "
                        "exp=0x%llx scalar=0x%llx fast=0x%llx\n",
                        (unsigned long long)Mask,
                        (unsigned long long)Key,
                        (unsigned long long)Exp64,
                        (unsigned long long)GotScalar,
                        (unsigned long long)GotFast);
                return 1;
            }

            if (HwHasSve2BitPerm != FALSE) {
                const uint64_t GotSve = PhExtractBits64Sve2BitPerm(Key, Mask);

                if (GotSve != Exp64) {
                    fprintf(stderr,
                            "PhExtractBits64Sve2BitPerm mismatch: mask=0x%llx "
                            "key=0x%llx exp=0x%llx got=0x%llx\n",
                            (unsigned long long)Mask,
                            (unsigned long long)Key,
                            (unsigned long long)Exp64,
                            (unsigned long long)GotSve);
                    return 1;
                }
            }
        }

        //
        // Sweep every count 1..137 and alignment offsets 0..3 with sentinel
        // guard bytes around the output slice to verify predicated SVE tails
        // never write past Count elements.
        //

        for (Offset = 0; Offset <= 3; Offset++) {
            for (Count = 1; Count <= 137; Count++) {
                for (Index = 0; Index < Count; Index++) {
                    Expected[Index] = (uint32_t)ExtractBits64_C(
                        (ULONGLONG)KeysBuffer[Offset + Index],
                        (ULONGLONG)Mask
                    );
                }

                memset(Actual, 0xA5, sizeof(Actual));
                PhDownsizeKeys64To32(ActiveRtl,
                                     KeysBuffer + Offset,
                                     Count,
                                     Mask,
                                     Actual + Offset);

                if (memcmp(Expected,
                           Actual + Offset,
                           Count * sizeof(uint32_t)) != 0) {
                    fprintf(stderr,
                            "Batch mismatch: mask_idx=%zu offset=%zu count=%zu\n",
                            MaskIndex,
                            Offset,
                            Count);
                    return 1;
                }

                if (Offset > 0 && Actual[Offset - 1] != 0xA5A5A5A5u) {
                    fprintf(stderr,
                            "Head sentinel clobbered: offset=%zu count=%zu\n",
                            Offset,
                            Count);
                    return 1;
                }

                if (Actual[Offset + Count] != 0xA5A5A5A5u) {
                    fprintf(stderr,
                            "Tail sentinel clobbered: offset=%zu count=%zu\n",
                            Offset,
                            Count);
                    return 1;
                }

                if (ActiveRtl != NULL) {
                    memset(Actual, 0x5A, sizeof(Actual));
                    PhDownsizeKeys64To32(NULL,
                                         KeysBuffer + Offset,
                                         Count,
                                         Mask,
                                         Actual + Offset);
                    if (memcmp(Expected,
                               Actual + Offset,
                               Count * sizeof(uint32_t)) != 0) {
                        fprintf(stderr,
                                "Scalar fallback batch mismatch: mask_idx=%zu "
                                "offset=%zu count=%zu\n",
                                MaskIndex,
                                Offset,
                                Count);
                        return 1;
                    }
                }
            }
        }
    }

    //
    // Verify environment override disables SVE2 BitPerm cleanly and restores it
    // when unset.
    //

    SetDisableSve2Env("1");
    if (PhHasArm64Sve2BitPerm() != FALSE) {
        fprintf(stderr, "Expected SVE2 BitPerm disabled when env=1\n");
        return 1;
    }

    PhDownsizeKeys64To32(NULL, KeysBuffer, 37, Masks[8], Actual);
    for (Index = 0; Index < 37; Index++) {
        const uint32_t Exp32 = (uint32_t)ExtractBits64_C(
            (ULONGLONG)KeysBuffer[Index],
            (ULONGLONG)Masks[8]
        );
        if (Actual[Index] != Exp32) {
            fprintf(stderr, "Fallback mismatch at index %zu\n", Index);
            return 1;
        }
    }

    SetDisableSve2Env(NULL);
    if (PhHasArm64Sve2BitPerm() != ExpectedSve2Dispatch) {
        fprintf(stderr, "Expected SVE2 BitPerm state to restore after unset\n");
        return 1;
    }

    return 0;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Downsize64.c

Abstract:

    Runtime feature detection for ARMv9 SVE2 BitPerm (FEAT_SVE_BitPerm / BEXT).
    Kept in a baseline-ISA translation unit separate from Downsize64Sve2.c so
    runtime feature queries never execute instructions compiled with SVE/SVE2
    target flags on non-SVE AArch64 hosts.

--*/

#include "stdafx.h"
#include "Downsize64.h"

#if !defined(PH_WINDOWS)
#include <stdlib.h>
#endif

#if defined(PH_HAS_ARM64_SVE2_BITPERM) && \
    (defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))

#if defined(PH_LINUX)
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
#elif defined(PH_WINDOWS)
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

//
// Tri-state runtime feature cache:
//   0 = Uninitialized
//   1 = Unavailable or explicitly disabled via environment
//   2 = Available
//

static volatile LONG PhSve2BitPermState = 0;

static inline
LONG
PhSve2BitPermStateLoadAcquire(
    _In_ volatile LONG *State
    )
{
#if defined(_MSC_VER) && !defined(__clang__)
    return ReadAcquire(State);
#else
    return __atomic_load_n(State, __ATOMIC_ACQUIRE);
#endif
}

static inline
VOID
PhSve2BitPermStateStoreRelease(
    _Inout_ volatile LONG *State,
    _In_ LONG Value
    )
{
#if defined(_MSC_VER) && !defined(__clang__)
    WriteRelease(State, Value);
#else
    __atomic_store_n(State, Value, __ATOMIC_RELEASE);
#endif
}

static
BOOLEAN
PhQueryEnvDisableSve2BitPerm(
    VOID
    )
{
#if defined(PH_WINDOWS)
    CHAR EnvBuffer[16] = { 0 };
    DWORD EnvLength;

    EnvLength = GetEnvironmentVariableA("PERFECT_HASH_DISABLE_SVE2_BITPERM",
                                        EnvBuffer,
                                        ARRAYSIZE(EnvBuffer));
    if (EnvLength == 0) {
        return FALSE;
    }

    if (EnvLength == 1 && EnvBuffer[0] == '0') {
        return FALSE;
    }

    return TRUE;
#else
    const char *EnvValue;

    EnvValue = getenv("PERFECT_HASH_DISABLE_SVE2_BITPERM");
    if (EnvValue == NULL || EnvValue[0] == '\0') {
        return FALSE;
    }

    if (EnvValue[0] == '0' && EnvValue[1] == '\0') {
        return FALSE;
    }

    return TRUE;
#endif
}

static
BOOLEAN
PhDetectArm64Sve2BitPermHw(
    VOID
    )
{
#if defined(PH_LINUX)
    unsigned long HwCap;
    unsigned long HwCap2;

    HwCap = getauxval(AT_HWCAP);
    HwCap2 = getauxval(AT_HWCAP2);

    if ((HwCap & HWCAP_SVE) != 0 &&
        (HwCap2 & HWCAP2_SVEBITPERM) != 0) {
        return TRUE;
    }
#elif defined(PH_WINDOWS)
    if (IsProcessorFeaturePresent(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE) != FALSE &&
        IsProcessorFeaturePresent(PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE) != FALSE &&
        IsProcessorFeaturePresent(
            PF_ARM_SVE_BITPERM_INSTRUCTIONS_AVAILABLE) != FALSE) {
        return TRUE;
    }
#endif

    return FALSE;
}

BOOLEAN
PhHasArm64Sve2BitPerm(
    VOID
    )
{
    LONG Cached;
    LONG Computed;

    Cached = PhSve2BitPermStateLoadAcquire(&PhSve2BitPermState);
    if (Cached != 0) {
        return (Cached == 2) ? TRUE : FALSE;
    }

    if (PhQueryEnvDisableSve2BitPerm() != FALSE) {
        Computed = 1;
    } else if (PhDetectArm64Sve2BitPermHw() != FALSE) {
        Computed = 2;
    } else {
        Computed = 1;
    }

    PhSve2BitPermStateStoreRelease(&PhSve2BitPermState, Computed);
    return (Computed == 2) ? TRUE : FALSE;
}

VOID
PhResetArm64Sve2BitPermCacheForTesting(
    VOID
    )
{
    PhSve2BitPermStateStoreRelease(&PhSve2BitPermState, 0);
}

#else

BOOLEAN
PhHasArm64Sve2BitPerm(
    VOID
    )
{
    return FALSE;
}

VOID
PhResetArm64Sve2BitPermCacheForTesting(
    VOID
    )
{
    return;
}

#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

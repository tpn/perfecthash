/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotJitNeon.c

Abstract:

    Check Linux ARM64 pilot support with the library's C build flags,
    independently of the C++ test driver's architecture settings.
    Access the private CHM batch function for dispatch tests.

--*/

#include "stdafx.h"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include "PerfectHashOnlineJitPrivate.h"

#include <asm/hwcap.h>
#include <sys/auxv.h>

BOOL
PhTestPilotHasNeon(
    VOID
    )
{
#if defined(PH_HAS_ARM64_NEON)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#else
    return FALSE;
#endif
}

BOOL
PhTestPilotHasSve2(
    VOID
    )
{
#if defined(HWCAP_SVE) && defined(HWCAP2_SVE2)
    return ((getauxval(AT_HWCAP) & HWCAP_SVE) != 0 &&
            (getauxval(AT_HWCAP2) & HWCAP2_SVE2) != 0);
#else
    return FALSE;
#endif
}

PVOID
PhTestExchangeChmBatch(
    _Inout_ PH_ONLINE_JIT_TABLE *Table,
    _In_ PVOID Function
    )
{
    PPERFECT_HASH_TABLE_JIT Jit;
    PVOID Original;

    Jit = Table->Table->Jit;
    Original = Jit->Index32BatchFunction;
    Jit->Index32BatchFunction = Function;
    return Original;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotJitNeon.c

Abstract:

    Check Linux ARM64 pilot support with the library's C build flags,
    independently of the C++ test driver's architecture settings.

--*/

#include "stdafx.h"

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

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

#if defined(PH_HAS_ARM64_NEON)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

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

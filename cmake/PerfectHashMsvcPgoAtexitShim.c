/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashMsvcPgoAtexitShim.c

Abstract:

    This module provides a minimal atexit() forwarding shim to _crt_atexit()
    in ucrt.lib for Windows /NODEFAULTLIB targets during MSVC /GENPROFILE
    instrumented builds, satisfying pgort.lib without linking msvcrt.lib.
    Production /USEPROFILE builds do not compile or link this module.

--*/

#include <sal.h>

typedef void (__cdecl *PPH_PGO_ATEXIT_CALLBACK)(void);

__declspec(dllimport)
int
__cdecl
_crt_atexit(
    _In_ PPH_PGO_ATEXIT_CALLBACK Function
    );

int
__cdecl
atexit(
    _In_ PPH_PGO_ATEXIT_CALLBACK Function
    );

_Use_decl_annotations_
int
__cdecl
atexit(
    PPH_PGO_ATEXIT_CALLBACK Function
    )
{
    return _crt_atexit(Function);
}

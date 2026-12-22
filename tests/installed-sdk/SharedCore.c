/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    SharedCore.c

Abstract:

    Exercise the C ABI when the installed DLL and the consumer have
    different runtime configurations.

--*/

#ifdef _MSC_VER
#include <PerfectHash/PerfectHash.h>
#endif
#include <PerfectHash/PerfectHashOnlineJit.h>

#if defined(PH_SDK_EXPECT_RELEASE) && (defined(_DEBUG) || !defined(NDEBUG))
#error Expected Release definitions in the shared core client.
#endif
#if defined(PH_SDK_EXPECT_DEBUG) && (!defined(_DEBUG) || defined(NDEBUG))
#error Expected Debug definitions in the shared core client.
#endif

int
main(
    void
    )
{
    PH_ONLINE_JIT_CONTEXT *Context = NULL;

    if (PhOnlineJitOpen(&Context) != 0 || !Context) {
        return 1;
    }
    PhOnlineJitClose(Context);
    return 0;
}

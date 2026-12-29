/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    SharedCore.c

Abstract:

    Exercise the installed shared and static Core APIs, including shared
    clients with a different runtime configuration from the DLL.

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

#if defined(_MSC_VER) && defined(PERFECT_HASH_ONLINE_JIT_STATIC)
    //
    // Linking the static archive must leave the host exception handler
    // usable before Core has initialized its own runtime.
    //

    __try {
        RaiseException(0xe0000001, 0, 0, NULL);
        return 1;
    } __except (GetExceptionCode() == 0xe0000001 ?
                EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        // Expected.
    }
#endif

    if (PhOnlineJitOpen(&Context) != 0 || !Context) {
        return 1;
    }
    PhOnlineJitClose(Context);
    return 0;
}

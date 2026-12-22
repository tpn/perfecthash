/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    Exception.c

Abstract:

    Verify that a static OnlineCore consumer can catch a Windows exception
    before the first PerfectHash context initializes the native runtime.

--*/

#include <windows.h>
#include <PerfectHash/PerfectHashOnlineJit.h>

#define TEST_EXCEPTION 0xE0000001UL

int
main(
    void
    )
{
    PH_ONLINE_JIT_CONTEXT *Context = NULL;

    __try {
        RaiseException(TEST_EXCEPTION, 0, 0, NULL);
        return 1;
    } __except (GetExceptionCode() == TEST_EXCEPTION ?
                EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        if (PhOnlineJitOpen(&Context) < 0 || !Context) {
            return 2;
        }
        PhOnlineJitClose(Context);
    }

    return 0;
}

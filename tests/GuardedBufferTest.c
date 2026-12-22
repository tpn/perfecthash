/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    GuardedBufferTest.c

Abstract:

    Exercise a smaller-page build of RtlCreateBuffer with a 64 KiB host
    page size.  Allocation and protection still use real Linux mappings.

--*/

#include "stdafx.h"

#define TEST_PAGE_SIZE (64 * 1024)

VOID
WINAPI
TestGetSystemInfo(
    _Out_ LPSYSTEM_INFO SystemInfo
    )
{
    ZeroStructPointerInline(SystemInfo);
    SystemInfo->dwPageSize = TEST_PAGE_SIZE;
}

int
main(
    void
    )
{
    INT File;
    RTL Runtime = { 0 };
    PVOID Buffer;
    HRESULT Result;
    HANDLE Process = GetCurrentProcess();
    ULONGLONG Usable;
    BOOLEAN Protected;

    Result = RtlCreateBuffer(&Runtime, &Process, 2, NULL, &Usable, &Buffer);
    if (FAILED(Result)) {
        return 1;
    }

    //
    // A write to the entire reported region must succeed.  Probe the next
    // byte via the kernel so a protected guard returns EFAULT.
    //

    if (Usable != TEST_PAGE_SIZE) {
        return 2;
    }
    memset(Buffer, 0xAB, Usable);
    File = open("/dev/zero", O_RDONLY);
    if (File < 0) {
        return 3;
    }
    Protected = (read(File, (PBYTE)Buffer + Usable, 1) == -1 && errno == EFAULT);
    close(File);
    Result = RtlDestroyBuffer(&Runtime, Process, &Buffer, Usable);
    return (Protected && SUCCEEDED(Result)) ? 0 : 4;
}

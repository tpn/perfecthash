/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Exception.c

Abstract:

    Verify that a static OnlineCore consumer can catch a Windows exception
    before the first PerfectHash context initializes the native runtime.
    Opening the runtime must not alter the process token. A single-solver
    build must apply its cap before requesting any main pool workers.

--*/

#include <windows.h>
#include <PerfectHash/PerfectHashOnlineJit.h>

#define TEST_EXCEPTION 0xE0000001UL

typedef BOOL (WINAPI *PSET_MINIMUM)(PTP_POOL, DWORD);

static DWORD MainRequests;

static
BOOL
WINAPI
CheckMinimum(
    _In_ PTP_POOL Pool,
    _In_ DWORD Count
    )
{
    PSET_MINIMUM SetMinimum;

    //
    // The main pool needs one solver plus console and timer capacity.
    // The Finished and Error pools request one worker each.
    //

    if (Count > 3) {
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return FALSE;
    }
    if (Count == 3) {
        MainRequests++;
    }

    SetMinimum = (PSET_MINIMUM)GetProcAddress(GetModuleHandleW(L"kernel32"),
                                              "SetThreadpoolThreadMinimum");
    return SetMinimum && SetMinimum(Pool, Count);
}

//
// Supply the x64 import pointer only in this test executable. The wrapper
// resolves the system function directly so it cannot recurse.
//

PSET_MINIMUM __imp_SetThreadpoolThreadMinimum = CheckMinimum;

static
BOOL
QueryLockMemoryPrivilege(
    _Out_ PBOOL Enabled
    )
{
    LUID Id;
    DWORD Size;
    DWORD Index;
    HANDLE Token;
    BOOL Success;
    PTOKEN_PRIVILEGES Privileges;
    PLUID_AND_ATTRIBUTES Entry;

    *Enabled = FALSE;
    if (!LookupPrivilegeValueW(NULL, L"SeLockMemoryPrivilege", &Id) ||
        !OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &Token)) {
        return FALSE;
    }

    Success = FALSE;
    Size = 0;
    GetTokenInformation(Token, TokenPrivileges, NULL, 0, &Size);
    if (Size != 0) {
        Privileges = HeapAlloc(GetProcessHeap(), 0, Size);
        if (Privileges) {
            Success = GetTokenInformation(Token,
                                          TokenPrivileges,
                                          Privileges,
                                          Size,
                                          &Size);
            if (Success) {
                for (Index = 0; Index < Privileges->PrivilegeCount; Index++) {
                    Entry = &Privileges->Privileges[Index];
                    if (Entry->Luid.LowPart == Id.LowPart &&
                        Entry->Luid.HighPart == Id.HighPart) {
                        *Enabled = (Entry->Attributes & SE_PRIVILEGE_ENABLED) != 0;
                        break;
                    }
                }
            }
            HeapFree(GetProcessHeap(), 0, Privileges);
        }
    }
    CloseHandle(Token);
    return Success;
}

int
main(
    void
    )
{
    PH_ONLINE_JIT_CONTEXT *Context = NULL;
    PH_ONLINE_JIT_TABLE *Table = NULL;
    PH_ONLINE_JIT_CREATE_FLAGS Flags = { 0 };
    uint32_t Keys[128];
    ULONG Index;
    BOOL Before;
    BOOL During;
    BOOL After;
    BOOL Success;

    if (!QueryLockMemoryPrivilege(&Before)) {
        return 3;
    }
    __try {
        RaiseException(TEST_EXCEPTION, 0, 0, NULL);
        return 1;
    } __except (GetExceptionCode() == TEST_EXCEPTION ?
                EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        if (PhOnlineJitOpen(&Context) < 0 || !Context) {
            return 2;
        }
        Success = QueryLockMemoryPrivilege(&During);
        for (Index = 0; Index < ARRAYSIZE(Keys); Index++) {
            Keys[Index] = Index * 2654435761UL;
        }
        Flags.Bipartite = 1;
        if (PhOnlineJitSetMaxConcurrency(Context, 4) < 0 ||
            PhOnlineJitCreateTable32Ex(Context,
                                       PhOnlineJitHashMultiplyShiftRX,
                                       Keys,
                                       ARRAYSIZE(Keys),
                                       &Flags,
                                       &Table) < 0 || !Table) {
            PhOnlineJitClose(Context);
            return 5;
        }
        PhOnlineJitReleaseTable(Table);
        PhOnlineJitClose(Context);
        if (MainRequests != 1) {
            return 6;
        }
        if (!Success || !QueryLockMemoryPrivilege(&After) ||
            Before != During || Before != After) {
            return 4;
        }
    }

    return 0;
}

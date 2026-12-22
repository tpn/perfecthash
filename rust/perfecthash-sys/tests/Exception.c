/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    Exception.c

Abstract:

    Verify that a static OnlineCore consumer can catch a Windows exception
    before the first PerfectHash context initializes the native runtime.
    Opening the runtime must not alter the process token.

--*/

#include <windows.h>
#include <PerfectHash/PerfectHashOnlineJit.h>

#define TEST_EXCEPTION 0xE0000001UL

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
        PhOnlineJitClose(Context);
        if (!Success || !QueryLockMemoryPrivilege(&After) ||
            Before != During || Before != After) {
            return 4;
        }
    }

    return 0;
}

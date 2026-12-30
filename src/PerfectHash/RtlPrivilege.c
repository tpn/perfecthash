/*++

Copyright (c) 2016 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Privilege.c

Abstract:

    This module implements functionality related to system security components.
    Routines are provided for setting or revoking generic token privileges
    and enabling the lock memory privilege for large pages.

--*/

#include "stdafx.h"

SET_PRIVILEGE SetPrivilege;

_Use_decl_annotations_
HRESULT
SetPrivilege(
    PRTL Rtl,
    PWSTR PrivilegeName,
    BOOLEAN Enable
    )
/*++

Routine Description:

    This routine enables or disables a given privilege name for the current
    process token.

Arguments:

    Rtl - Supplies a pointer to an RTL instance.

    PrivilegeName - Supplies a pointer to a NULL-terminated wide string that
        represents the privilege name.

    Enable - Supplies a boolean value indicating that the privilege should be
        enabled when set to TRUE, disabled when set to FALSE.

Return Value:

    TRUE on success, FALSE on failure.

--*/
{
    BOOL Success;
    HRESULT Result;
    DWORD LastError;
    DWORD DesiredAccess;
    DWORD TokenAttributes;
    HANDLE ProcessHandle;
    HANDLE TokenHandle;
    TOKEN_PRIVILEGES TokenPrivileges;

    UNREFERENCED_PARAMETER(Rtl);

    //
    // Initialize local variables.
    //

    ProcessHandle = GetCurrentProcess();
    DesiredAccess = TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY;

    if (Enable) {
        TokenAttributes = SE_PRIVILEGE_ENABLED;
    } else {
        TokenAttributes = 0;
    }

    //
    // Obtain a token handle for the current process.
    //

    Success = OpenProcessToken(ProcessHandle, DesiredAccess, &TokenHandle);

    if (!Success) {
        SYS_ERROR(OpenProcessToken);
        return E_FAIL;
    }

    //
    // Lookup the privilege value for the name passed in by the caller.
    //

    Success = LookupPrivilegeValueW(NULL,
                                    PrivilegeName,
                                    &TokenPrivileges.Privileges[0].Luid);

    if (!Success) {
        SYS_ERROR(LookupPrivilegeValueW);
        goto Error;
    }

    //
    // Fill in the remaining token privilege fields.
    //

    TokenPrivileges.PrivilegeCount = 1;
    TokenPrivileges.Privileges[0].Attributes = TokenAttributes;

    //
    // Attempt to adjust the token privileges.
    //

    Success = AdjustTokenPrivileges(TokenHandle,
                                    FALSE,
                                    &TokenPrivileges,
                                    0,
                                    NULL,
                                    0);

    LastError = GetLastError();

    if (Success && LastError == ERROR_SUCCESS) {
        Result = S_OK;
        goto End;
    }

    //
    // If the error indicates anything other than the call failing because the
    // user does not have the required privileges (ERROR_NOT_ALL_ASSIGNED), then
    // report it.
    //

    if (LastError != ERROR_NOT_ALL_ASSIGNED) {
        SYS_ERROR(AdjustTokenPrivileges);
    }

    //
    // Intentional follow-on to Error.
    //

Error:

    Result = E_FAIL;

    //
    // Intentional follow-on to End.
    //

End:

    CloseHandle(TokenHandle);

    return Result;
}

ENABLE_PRIVILEGE EnablePrivilege;

_Use_decl_annotations_
HRESULT
EnablePrivilege(
    PRTL Rtl,
    PWSTR PrivilegeName
    )
{
    return SetPrivilege(Rtl, PrivilegeName, TRUE);
}

////////////////////////////////////////////////////////////////////////////////
// SE_LOCK_MEMORY/SeLockMemory
////////////////////////////////////////////////////////////////////////////////

ENABLE_LOCK_MEMORY_PRIVILEGE EnableLockMemoryPrivilege;

_Use_decl_annotations_
HRESULT
EnableLockMemoryPrivilege(
    PRTL Rtl
    )
{
    return EnablePrivilege(Rtl, SE_LOCK_MEMORY_NAME);
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashDirectory.c

Abstract:

    This is the module for the PERFECT_HASH_DIRECTORY component of the perfect
    hash library.  Routines are provided for initialization, rundown, getting
    flags, getting the path, scheduling and doing renames.

--*/

//
// Expose O_PATH for search-only access to POSIX output archives.
//

#if defined(PH_LINUX) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "stdafx.h"

PERFECT_HASH_DIRECTORY_INITIALIZE PerfectHashDirectoryInitialize;

_Use_decl_annotations_
HRESULT
PerfectHashDirectoryInitialize(
    PPERFECT_HASH_DIRECTORY Directory
    )
/*++

Routine Description:

    Initializes a perfect hash directory structure.  This is a relatively simple
    method that just primes the COM scaffolding; the bulk of the work is done
    when opening or creating the directory.

Arguments:

    Directory - Supplies a pointer to a PERFECT_HASH_DIRECTORY structure for
        which initialization is to be performed.

Return Value:

    S_OK - Success.

    E_POINTER - Directory is NULL.

    E_UNEXPECTED - All other errors.

--*/
{
    HRESULT Result = S_OK;

    if (!ARGUMENT_PRESENT(Directory)) {
        return E_POINTER;
    }

    Directory->SizeOfStruct = sizeof(*Directory);

    //
    // Create Rtl, Allocator and GuardedList components.
    //

    Result = Directory->Vtbl->CreateInstance(Directory,
                                             NULL,
                                             &IID_PERFECT_HASH_RTL,
                                             &Directory->Rtl);

    if (FAILED(Result)) {
        goto Error;
    }

    Result = Directory->Vtbl->CreateInstance(Directory,
                                             NULL,
                                             &IID_PERFECT_HASH_ALLOCATOR,
                                             &Directory->Allocator);

    if (FAILED(Result)) {
        goto Error;
    }


    Result = Directory->Vtbl->CreateInstance(Directory,
                                             NULL,
                                             &IID_PERFECT_HASH_GUARDED_LIST,
                                             &Directory->FilesList);

    if (FAILED(Result)) {
        goto Error;
    }

    //
    // We're done!  Indicate success and finish up.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

PERFECT_HASH_DIRECTORY_RUNDOWN PerfectHashDirectoryRundown;

_Use_decl_annotations_
VOID
PerfectHashDirectoryRundown(
    PPERFECT_HASH_DIRECTORY Directory
    )
/*++

Routine Description:

    Release all resources associated with a perfect hash directory.

Arguments:

    Directory - Supplies a pointer to a PERFECT_HASH_DIRECTORY structure for
        which rundown is to be performed.

Return Value:

    None.

--*/
{
    HRESULT Result;

    //
    // Sanity check structure size.
    //

    ASSERT(Directory->SizeOfStruct == sizeof(*Directory));

    //
    // Close the directory if necessary.
    //

    if (IsDirectorySet(Directory) && !IsDirectoryClosed(Directory)) {
        Result = Directory->Vtbl->Close(Directory);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashDirectoryClose, Result);
        }
    }

    //
    // Release COM references.
    //

    RELEASE(Directory->FilesList);
    RELEASE(Directory->Path);
    RELEASE(Directory->RenamePath);
    RELEASE(Directory->Rtl);
    RELEASE(Directory->Allocator);

    return;
}

//
// Keep Open and Create consistent. Windows accepts an ordinary file
// with FILE_FLAG_BACKUP_SEMANTICS. Check the handle before publishing
// it. POSIX CloseDirectory requires a DIR stream from opendir.
//

static
HRESULT
OpenPerfectHashDirectoryHandle(
    _Inout_ PPERFECT_HASH_DIRECTORY Directory
    )
{
#ifdef PH_WINDOWS
    HANDLE Handle;
    ULONG Error;
    ULONG ShareMode;
    ULONG DesiredAccess;
    BY_HANDLE_FILE_INFORMATION Information;

    DesiredAccess = GENERIC_READ;
    if (!IsDirectoryReadOnly(Directory)) {
        DesiredAccess |= GENERIC_WRITE;
    }
    ShareMode = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    Handle = CreateFileW(Directory->Path->FullPath.Buffer,
                         DesiredAccess,
                         ShareMode,
                         NULL,
                         OPEN_EXISTING,
                         FILE_FLAG_BACKUP_SEMANTICS,
                         NULL);

    if (!IsValidHandle(Handle)) {
        SYS_ERROR(CreateFileW);
        return PH_E_SYSTEM_CALL_FAILED;
    }

    if (!GetFileInformationByHandle(Handle, &Information)) {
        Error = GetLastError();
    } else if (!(Information.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
        Error = ERROR_DIRECTORY;
    } else {
        Directory->DirectoryHandle = Handle;
        return S_OK;
    }

    if (!CloseHandle(Handle)) {
        SYS_ERROR(CloseHandle);
    }
    SetLastError(Error);
    return PH_E_SYSTEM_CALL_FAILED;
#else
    PSTR AnsiPath;
    INT Error;

    AnsiPath = CreateStringFromWide(Directory->Path->FullPath.Buffer);
    if (!AnsiPath) {
        return GetLastError() == EILSEQ ? PH_E_INVALID_PATH : E_OUTOFMEMORY;
    }

    Directory->DirectoryHandle = (HANDLE)opendir(AnsiPath);
    Error = errno;
    FREE_PTR(&AnsiPath);
    if (!Directory->DirectoryHandle) {
        SetLastError(Error);
        SYS_ERROR(opendir);
        return PH_E_SYSTEM_CALL_FAILED;
    }

    return S_OK;
#endif
}

PERFECT_HASH_DIRECTORY_OPEN PerfectHashDirectoryOpen;

_Use_decl_annotations_
HRESULT
PerfectHashDirectoryOpen(
    PPERFECT_HASH_DIRECTORY Directory,
    PPERFECT_HASH_PATH SourcePath,
    PPERFECT_HASH_DIRECTORY_OPEN_FLAGS DirectoryOpenFlagsPointer
    )
/*++

Routine Description:

    Opens a a directory.

Arguments:

    Directory - Supplies a pointer to the directory to open.

    SourcePath - Supplies a pointer to the path instance to open.

    DirectoryOpenFlags - Optionally supplies a pointer to directory open flags
        that can be used to customize open behavior.

Return Value:

    S_OK - Directory was closed successfully.

    E_POINTER - Directory or Path parameters were NULL.

    PH_E_INVALID_DIRECTORY_OPEN_FLAGS - Invalid directory open flags.

    PH_E_SOURCE_PATH_LOCKED - Source path is locked.

    PH_E_SOURCE_PATH_NO_PATH_SET - Source path has not been set.

    PH_E_DIRECTORY_LOCKED - The directory is locked.

    PH_E_DIRECTORY_ALREADY_SET - An existing directory has already been
        opened or created.

    PH_E_DIRECTORY_ALREADY_CLOSED - Directory has been opened and then
        subsequently closed.

    PH_E_SYSTEM_CALL_FAILED - A system call failed.

--*/
{
    HRESULT Result = S_OK;
    BOOLEAN Opened = FALSE;
    PERFECT_HASH_DIRECTORY_OPEN_FLAGS DirectoryOpenFlags = { 0 };

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Directory)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(SourcePath)) {
        return E_POINTER;
    }

    VALIDATE_FLAGS(DirectoryOpen, DIRECTORY_OPEN, ULong);

    if (!TryAcquirePerfectHashPathLockShared(SourcePath)) {
        return PH_E_SOURCE_PATH_LOCKED;
    }

    if (!IsPathSet(SourcePath)) {
        ReleasePerfectHashPathLockShared(SourcePath);
        return PH_E_SOURCE_PATH_NO_PATH_SET;
    }

    if (!TryAcquirePerfectHashDirectoryLockExclusive(Directory)) {
        ReleasePerfectHashPathLockShared(SourcePath);
        return PH_E_DIRECTORY_LOCKED;
    }

    if (IsDirectorySet(Directory)) {
        Result = PH_E_DIRECTORY_ALREADY_SET;
        goto End;
    }

    if (IsDirectoryClosed(Directory)) {
        Result = PH_E_DIRECTORY_ALREADY_CLOSED;
        goto End;
    }

    //
    // Invariant check: Directory->Path and Directory->RenamePath should both be
    // NULL at this point.
    //

    if (Directory->Path) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PerfectHashDirectoryOpen, Result);
        goto End;
    }

    if (Directory->RenamePath) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PerfectHashDirectoryOpen, Result);
        goto End;
    }

    //
    // Argument validation complete, continue with opening.
    //

    Directory->State.IsReadOnly = TRUE;
    Directory->State.WasCreatedByUs = FALSE;

    //
    // Add a reference to the source path.
    //

    SourcePath->Vtbl->AddRef(SourcePath);
    Directory->Path = SourcePath;

    //
    // Open a handle.
    //

    Result = OpenPerfectHashDirectoryHandle(Directory);
    if (FAILED(Result)) {
        goto Error;
    }

    Opened = TRUE;
    SetDirectoryOpened(Directory);

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    RELEASE(Directory->Path);

    //
    // Intentional follow-on to End.
    //

End:

    ReleasePerfectHashPathLockShared(SourcePath);
    ReleasePerfectHashDirectoryLockExclusive(Directory);

    if (Opened && FAILED(Result)) {
        HRESULT CloseResult;

        CloseResult = Directory->Vtbl->Close(Directory);
        if (FAILED(CloseResult)) {
            PH_ERROR(PerfectHashDirectoryClose, CloseResult);
        }
    }

    return Result;
}

_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Path->Lock)
HRESULT
CreateIntermediateDirectoriesVisitCallback(
    _In_ PPERFECT_HASH_PATH Path,
    _In_ PUNICODE_STRING Part,
    _In_opt_ PVOID Context
    )
/*++

Routine Description:

    Path visit callback routine responsible for creating intermediate
    directories.

Arguments:

    Path - Supplies a pointer to the path instance being visited.  This is
        the full path that was supplied to the original visit call.

    Part - Supplies a pointer to the part being visited.

    Context - Supplies an optional context pointer.

Return Value:

    S_OK on success, otherwise, an appropriate HRESULT.
--*/
{
    USHORT End;
    HRESULT Result;
    WCHAR Separator;

    UNREFERENCED_PARAMETER(Context);

    if (!IsValidMinimumDirectoryUnicodeString(Part)) {
        Result = PH_E_INVALID_PATH;
        PH_ERROR(CreateIntermediateDirectoriesVisitCallback_InvalidPath,
                 Result);
        goto Error;
    }

    //
    // CreateDirectoryW() expects a NUL-terminated string.  However, the
    // parts we're passed are UNICODE_STRING instances, so we'll need to
    // temporarily overwrite one past the last character with a NUL, and
    // then restore it after the directory is created.
    //

    //
    // Invariant checks: we shouldn't be called for the final path, as we
    // requested VisitIntermediateDirectoriesOnly.  There should be at least
    // one character left in the underlying buffer, and that character should
    // be a path separator.
    //

    if (Path->FullPath.Length == Part->Length) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(CreateIntermediateDirectoriesVisitCallback_LastDir, Result);
        goto Error;
    }

    if (Part->MaximumLength < (Part->Length + sizeof(WCHAR))) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(CreateIntermediateDirectoriesVisitCallback_BufferTooSmall,
                 Result);
        goto Error;
    }

    End = Part->Length / sizeof(WCHAR);
    Separator = Part->Buffer[End];
    if (Separator != PATHSEP) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(CreateIntermediateDirectoriesVisitCallback_MissingSeparator,
                 Result);
        goto Error;
    }

    //
    // Invariant checks complete.  We can safely NUL-terminate the part.
    //

    Part->Buffer[End] = L'\0';

    if (!CreateDirectoryW(Part->Buffer, NULL)) {
        ULONG LastError = GetLastError();
        if (LastError != ERROR_ALREADY_EXISTS) {
            SYS_ERROR(CreateDirectoryW);
            Result = PH_E_SYSTEM_CALL_FAILED;
        } else {
            Result = S_OK;
        }
    } else {
        Result = S_OK;
    }

    //
    // Restore the separator.
    //

    Part->Buffer[End] = Separator;

    if (SUCCEEDED(Result)) {
        goto End;
    }

    //
    // Intentional follow-on to Error.
    //

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}



PERFECT_HASH_DIRECTORY_CREATE PerfectHashDirectoryCreate;

_Use_decl_annotations_
HRESULT
PerfectHashDirectoryCreate(
    PPERFECT_HASH_DIRECTORY Directory,
    PPERFECT_HASH_PATH SourcePath,
    PPERFECT_HASH_DIRECTORY_CREATE_FLAGS DirectoryCreateFlagsPointer
    )
/*++

Routine Description:

    Creates a directory.

Arguments:

    Directory - Supplies a pointer to the directory to create.

    SourcePath - Supplies a pointer to the path instance.

    DirectoryCreateFlags - Optionally supplies a pointer to directory create
        flags that can be used to customize create behavior.

Return Value:

    S_OK - Directory was created successfully.

    E_POINTER - Directory or SourcePath parameters were NULL.

    PH_E_INVALID_DIRECTORY_CREATE_FLAGS - Invalid directory create flags.

    PH_E_SOURCE_PATH_LOCKED - Source path is locked.

    PH_E_SOURCE_PATH_NO_PATH_SET - Source path has not been set.

    PH_E_DIRECTORY_LOCKED - The directory is locked.

    PH_E_DIRECTORY_ALREADY_SET - An existing directory has already been opened
        or created.

    PH_E_DIRECTORY_ALREADY_CLOSED - Directory has been opened and then
        subsequently closed already.

    PH_E_SYSTEM_CALL_FAILED - A system call failed.

--*/
{
    ULONG LastError;
    BOOLEAN CreateIntermediates = TRUE;
    HRESULT Result = S_OK;
    BOOLEAN Opened = FALSE;
    PERFECT_HASH_DIRECTORY_CREATE_FLAGS DirectoryCreateFlags = { 0 };

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Directory)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(SourcePath)) {
        return E_POINTER;
    }

    VALIDATE_FLAGS(DirectoryCreate, DIRECTORY_CREATE, ULong);

    if (DirectoryCreateFlags.DoNotCreateIntermediateDirectories) {
        CreateIntermediates = FALSE;
    }

    //
    // We need an exclusive lock on the path as we may be fiddling with the
    // path separators when creating intermediate directories (specifically,
    // we'll temporary replace an intermediate path separator with a NUL
    // before calling CreateDirectoryW()).
    //

    if (!TryAcquirePerfectHashPathLockExclusive(SourcePath)) {
        return PH_E_SOURCE_PATH_LOCKED;
    }

    if (!IsPathSet(SourcePath)) {
        ReleasePerfectHashPathLockExclusive(SourcePath);
        return PH_E_SOURCE_PATH_NO_PATH_SET;
    }

    if (!TryAcquirePerfectHashDirectoryLockExclusive(Directory)) {
        ReleasePerfectHashPathLockExclusive(SourcePath);
        return PH_E_DIRECTORY_LOCKED;
    }

    if (IsDirectorySet(Directory)) {
        Result = PH_E_DIRECTORY_ALREADY_SET;
        goto End;
    }

    if (IsDirectoryClosed(Directory)) {
        Result = PH_E_DIRECTORY_ALREADY_CLOSED;
        goto End;
    }

    //
    // Invariant check: Directory->Path and Directory->RenamePath should both be
    // NULL at this point.
    //

    if (Directory->Path) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PerfectHashDirectoryCreate, Result);
        goto End;
    }

    if (Directory->RenamePath) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PerfectHashDirectoryCreate, Result);
        goto End;
    }

    //
    // Argument validation complete, continue with creation.
    //

    Directory->State.IsReadOnly = FALSE;
    Directory->State.WasCreatedByUs = FALSE;

    //
    // Add a reference to the source path.
    //

    SourcePath->Vtbl->AddRef(SourcePath);
    Directory->Path = SourcePath;

    //
    // Attempt to create the directory first, regardless of whether we've
    // been asked to create intermediate directories or not.  This allows
    // us to avoid the visit overhead if the directory already exists.
    //

    LastError = ERROR_SUCCESS;
    if (!CreateDirectoryW(Directory->Path->FullPath.Buffer, NULL)) {
        LastError = GetLastError();
        if (LastError == ERROR_ALREADY_EXISTS) {
            goto OpenDirectory;
        } else if (LastError != ERROR_PATH_NOT_FOUND) {
            goto CreateDirectoryError;
        }
    } else {
        Directory->State.WasCreatedByUs = TRUE;
        goto OpenDirectory;
    }

    ASSERT(LastError == ERROR_PATH_NOT_FOUND);

    if (CreateIntermediates) {
        PPERFECT_HASH_PATH_VISIT_CALLBACK Callback;
        PERFECT_HASH_PATH_VISIT_FLAGS Flags;
        Flags.AsULong = 0;
        Flags.VisitIntermediateDirectoriesOnly = TRUE;

        Callback = CreateIntermediateDirectoriesVisitCallback;
        Result = SourcePath->Vtbl->Visit(SourcePath,
                                         Callback,
                                         &Flags,
                                         NULL);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashDirectoryCreate_Visit, Result);
            goto Error;
        }
    } else {
        Result = PH_E_DIRECTORY_DOES_NOT_EXIST;
        PH_ERROR(PerfectHashDirectoryCreate_IntermediatesNotCreated, Result);
        goto Error;
    }

    //
    // Attempt to create the directory.
    //

    if (!CreateDirectoryW(Directory->Path->FullPath.Buffer, NULL)) {
        LastError = GetLastError();
        if (LastError != ERROR_ALREADY_EXISTS) {
            goto CreateDirectoryError;
        }
    } else {
        Directory->State.WasCreatedByUs = TRUE;
    }

OpenDirectory:

    //
    // Open the directory using the newly created path.
    //

    Result = OpenPerfectHashDirectoryHandle(Directory);
    if (FAILED(Result)) {
        goto Error;
    }

    Opened = TRUE;
    SetDirectoryCreated(Directory);

    //
    // We're done, finish up.
    //

    goto End;

CreateDirectoryError:

#ifndef PH_WINDOWS
    if (LastError == EILSEQ) {
        Result = PH_E_INVALID_PATH;
        goto Error;
    }
    if (LastError == ENOMEM) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }
#endif

    SYS_ERROR(CreateDirectoryW);
    Result = PH_E_SYSTEM_CALL_FAILED;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // If mkdir succeeded but the handle could not be opened, undo
    // this attempt's creation while we still own the path reference.
    // RemoveDirectoryW only succeeds for an empty directory.
    //

    if (DirectoryWasCreatedByUs(Directory) && !Opened) {
        LastError = GetLastError();
        RemoveDirectoryW(Directory->Path->FullPath.Buffer);
        Directory->State.WasCreatedByUs = FALSE;
        SetLastError(LastError);
    }

    RELEASE(Directory->Path);

    //
    // Intentional follow-on to End.
    //

End:

    ReleasePerfectHashPathLockExclusive(SourcePath);
    ReleasePerfectHashDirectoryLockExclusive(Directory);

    if (Opened && FAILED(Result)) {
        HRESULT CloseResult;

        CloseResult = Directory->Vtbl->Close(Directory);
        if (FAILED(CloseResult)) {
            PH_ERROR(PerfectHashDirectoryClose, CloseResult);
        }
    }

    return Result;
}

PERFECT_HASH_DIRECTORY_CLOSE PerfectHashDirectoryClose;

_Use_decl_annotations_
HRESULT
PerfectHashDirectoryClose(
    PPERFECT_HASH_DIRECTORY Directory
    )
/*++

Routine Description:

    Closes a previously opened or created directory.

    If this routine returns success, the instance enters a 'closed' state, and
    no further operations may be performed on it.

Arguments:

    Directory - Supplies a pointer to the directory to close.

Return Value:

    S_OK - Directory was closed successfully.

    E_POINTER - Directory parameter was NULL.

    PH_E_DIRECTORY_LOCKED - The directory is locked.

    PH_E_DIRECTORY_NOT_SET - The directory is not set.

    PH_E_SYSTEM_CALL_FAILED - A system call failed.

--*/
{
    HRESULT Result = S_OK;
    ULONG LastError;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Directory)) {
        return E_POINTER;
    }

    if (!TryAcquirePerfectHashDirectoryLockExclusive(Directory)) {
        return PH_E_DIRECTORY_LOCKED;
    }

    if (!IsDirectorySet(Directory)) {
        ReleasePerfectHashDirectoryLockExclusive(Directory);
        return PH_E_DIRECTORY_NOT_SET;
    }

    //
    // Close the directory handle, if applicable.
    //

    if (Directory->DirectoryHandle) {
        if (!CloseDirectory(Directory->DirectoryHandle)) {
            SYS_ERROR(CloseHandle);
            Result = PH_E_SYSTEM_CALL_FAILED;
        }
        Directory->DirectoryHandle = NULL;
    }

    SetDirectoryClosed(Directory);

    if (DirectoryWasCreatedByUs(Directory)) {

        //
        // Attempt to delete the directory, which will fail if there are any
        // files under it.  If it succeeds, and a rename was scheduled, release
        // the rename path's lock and ref count.
        //

        if (!RemoveDirectoryW(Directory->Path->FullPath.Buffer)) {

            //
            // Ignore ERROR_DIR_NOT_EMPTY.
            //

            LastError = GetLastError();
            if (LastError == ERROR_DIR_NOT_EMPTY) {
                SetLastError(ERROR_SUCCESS);
            } else {
                SYS_ERROR(RemoveDirectoryW);
                Result = PH_E_SYSTEM_CALL_FAILED;
            }
        } else if (IsDirectoryRenameScheduled(Directory)) {
            Directory->RenamePath->Vtbl->Release(Directory->RenamePath);
            Directory->RenamePath = NULL;
        }
    }

    //
    // If a rename has been scheduled, do it now.
    //

    if (IsDirectoryRenameScheduled(Directory)) {
        if (IsDirectoryReadOnly(Directory)) {
            PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
        }
        Result = Directory->Vtbl->DoRename(Directory);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashDirectoryDoRename, Result);
        }
    }

    ReleasePerfectHashDirectoryLockExclusive(Directory);

    return Result;
}

PERFECT_HASH_DIRECTORY_GET_FLAGS PerfectHashDirectoryGetFlags;

_Use_decl_annotations_
HRESULT
PerfectHashDirectoryGetFlags(
    PPERFECT_HASH_DIRECTORY Directory,
    ULONG SizeOfFlags,
    PPERFECT_HASH_DIRECTORY_FLAGS Flags
    )
/*++

Routine Description:

    Returns the flags associated with a loaded directory instance.

Arguments:

    Directory - Supplies a pointer to a PERFECT_HASH_DIRECTORY structure for
        which the flags are to be obtained.

    SizeOfFlags - Supplies the size of the structure pointed to by the Flags
        parameter, in bytes.

    Flags - Supplies the address of a variable that receives the flags.

Return Value:

    S_OK - Success.

    E_POINTER - Directory or Flags is NULL.

    E_INVALIDARG - SizeOfFlags does not match the size of the flags structure.

    PH_E_DIRECTORY_LOCKED - The directory is locked.

    PH_E_DIRECTORY_NOT_SET - The directory is not set.

--*/
{
    if (!ARGUMENT_PRESENT(Directory)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(Flags)) {
        return E_POINTER;
    }

    if (SizeOfFlags != sizeof(*Flags)) {
        return E_INVALIDARG;
    }

    if (!TryAcquirePerfectHashDirectoryLockShared(Directory)) {
        return PH_E_DIRECTORY_LOCKED;
    }

    if (!IsDirectorySet(Directory)) {
        ReleasePerfectHashDirectoryLockShared(Directory);
        return PH_E_DIRECTORY_NOT_SET;
    }

    Flags->AsULong = Directory->Flags.AsULong;

    ReleasePerfectHashDirectoryLockShared(Directory);

    return S_OK;
}

PERFECT_HASH_DIRECTORY_GET_PATH PerfectHashDirectoryGetPath;

_Use_decl_annotations_
HRESULT
PerfectHashDirectoryGetPath(
    PPERFECT_HASH_DIRECTORY Directory,
    PPERFECT_HASH_PATH *Path
    )
/*++

Routine Description:

    Obtains the path instance for a given directory.

Arguments:

    Directory - Supplies a pointer to a PERFECT_HASH_DIRECTORY structure for
        which the path is to be obtained.

    Path - Supplies the address of a variable that receives a pointer to the
        path instance.  The caller must release this reference when finished
        with it via Path->Vtbl->Release(Path).

Return Value:

    S_OK - Success.

    E_POINTER - Directory or Path parameters were NULL.

    PH_E_DIRECTORY_LOCKED - The directory is locked exclusively.

    PH_E_DIRECTORY_NEVER_SET - No directory has ever been opened or created.

--*/
{

    if (!ARGUMENT_PRESENT(Directory)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(Path)) {
        return E_POINTER;
    } else {
        *Path = NULL;
    }

    if (!TryAcquirePerfectHashDirectoryLockShared(Directory)) {
        return PH_E_DIRECTORY_LOCKED;
    }

    if (DirectoryNeverSet(Directory)) {
        ReleasePerfectHashDirectoryLockShared(Directory);
        return PH_E_DIRECTORY_NEVER_SET;
    }

    //
    // Argument validation complete.  Add a reference to the path and update
    // the caller's pointer, then return success.
    //

    Directory->Path->Vtbl->AddRef(Directory->Path);
    *Path = Directory->Path;

    ReleasePerfectHashDirectoryLockShared(Directory);

    return S_OK;
}

PERFECT_HASH_DIRECTORY_SCHEDULE_RENAME PerfectHashDirectoryScheduleRename;

_Use_decl_annotations_
HRESULT
PerfectHashDirectoryScheduleRename(
    PPERFECT_HASH_DIRECTORY Directory,
    PPERFECT_HASH_PATH NewPath
    )
/*++

Routine Description:

    Schedules the renaming of the underlying directory once it has been closed.
    If this routine is called after a previous rename request has been scheduled
    but not issued, the previous path is released.  That is, it is safe to call
    this routine multiple times prior to the underlying directory being closed.

Arguments:

    Directory - Supplies a pointer to the directory for which a rename will
        be scheduled.

    NewPath - Supplies the new path to rename.

Return Value:

    S_OK - Directory rename scheduled successfully.

    E_POINTER - Directory or NewPath parameters were NULL.

    E_UNEXPECTED - Internal error.

    E_INVALIDARG - NewPath was invalid.

    PH_E_DIRECTORY_LOCKED - Directory was locked.

    PH_E_PATH_LOCKED - NewPath was locked.

    PH_E_DIRECTORY_NEVER_SET - The directory has never been set.

    PH_E_DIRECTORY_READONLY - The directory is read-only.

    PH_E_RENAME_PATH_IS_SAME_AS_CURRENT_PATH - The rename path requested is the
        same as the current path.

--*/
{
    PRTL Rtl;
    BOOLEAN Equal;
    HRESULT Result = S_OK;
    PVOID OldAddress;
    PVOID OriginalAddress;
    PPERFECT_HASH_PATH OldPath;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Directory)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(NewPath)) {
        return E_POINTER;
    }

    if (!TryAcquirePerfectHashDirectoryLockExclusive(Directory)) {
        return PH_E_DIRECTORY_LOCKED;
    }

    if (!TryAcquirePerfectHashPathLockExclusive(NewPath)) {
        ReleasePerfectHashDirectoryLockExclusive(Directory);
        return PH_E_PATH_LOCKED;
    }

    if (DirectoryNeverSet(Directory)) {
        Result = PH_E_DIRECTORY_NEVER_SET;
        goto Error;
    }

    if (IsDirectoryReadOnly(Directory)) {
        Result = PH_E_DIRECTORY_READONLY;
        goto Error;
    }


    //
    // Verify the requested new path and current path differ.
    //

    Rtl = Directory->Rtl;
    Equal = Rtl->RtlEqualUnicodeString(&Directory->Path->FullPath,
                                       &NewPath->FullPath,
                                       PH_PATH_CASE_INSENSITIVE);

    if (Equal) {
        Result = PH_E_RENAME_PATH_IS_SAME_AS_CURRENT_PATH;
        goto Error;
    }

    //
    // Argument validation complete.  Atomically exchange the underlying rename
    // path pointer with the new path.
    //

    do {
        OriginalAddress = Directory->RenamePath;
        OldAddress = InterlockedCompareExchangePointer(&Directory->RenamePath,
                                                       NewPath,
                                                       OriginalAddress);
    } while (OriginalAddress != OldAddress);

    OldPath = (PPERFECT_HASH_PATH)OriginalAddress;

    //
    // Release the old path if one was present and add ref on the new path.
    //

    RELEASE(OldPath);

    NewPath->Vtbl->AddRef(NewPath);

    //
    // If the directory has already been closed, do the rename now.
    //

    if (IsDirectoryClosed(Directory)) {
        Result = Directory->Vtbl->DoRename(Directory);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashDirectoryDoRename, Result);
        }
    }

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    ReleasePerfectHashPathLockExclusive(NewPath);
    ReleasePerfectHashDirectoryLockExclusive(Directory);

    return Result;
}

#ifndef PH_WINDOWS

static
BOOL
ArchiveAndReplaceDirectory(
    _In_ PPERFECT_HASH_DIRECTORY Directory,
    _In_ PPERFECT_HASH_PATH Archive
    )
{
    INT Old;
    INT Flags = O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    INT Length;
    ULONG Index;
    PSTR Name;
    PSTR Suffix;
    PSTR Destination;
    PSTR ArchivePath;
    CHAR UniqueName[NAME_MAX + 1];
    SIZE_T NameLimit = NAME_MAX;
    BOOL Success = FALSE;

    Destination = CreateStringFromWide(Directory->RenamePath->FullPath.Buffer);
    if (!Destination) {
        return FALSE;
    }

    ArchivePath = CreateStringFromWide(Archive->FullPath.Buffer);
    if (!ArchivePath) {
        FREE_PTR(&Destination);
        return FALSE;
    }

    //
    // Pin the "old" directory for both the move and any rollback. Never
    // follow a symlink at this component, even if it replaces a directory
    // we just created.
    //

    Suffix = strrchr(ArchivePath, '/');
    if (!Suffix || !Suffix[1]) {
        SetLastError(EINVAL);
        goto End;
    }
    *Suffix++ = '\0';

#if defined(PATH_MAX)
    //
    // The old directory may contain longer names than the new one.
    // If the archive and a child could reach PATH_MAX, keep the entire
    // archive path no longer than the directory being replaced. Retain
    // the end of the timestamp and leave room for collision suffixes.
    //

    if (strlen(ArchivePath) + 2 * (1 + NAME_MAX) >= PATH_MAX) {
        SIZE_T Prefix = strlen(ArchivePath) + 1;
        SIZE_T Available;

        if (strlen(Destination) <= Prefix) {
            SetLastError(ENAMETOOLONG);
            goto End;
        }

        NameLimit = min(NameLimit, strlen(Destination) - Prefix);
        Available = (NameLimit > 11 ? NameLimit - 11 : 1);
        if (strlen(Suffix) > Available) {
            Suffix += strlen(Suffix) - Available;
        }
    }
#endif

#if defined(O_PATH)
    Flags |= O_PATH;
#elif defined(O_SEARCH)
    Flags |= O_SEARCH;
#else
    Flags |= O_RDONLY;
#endif
    Old = open(ArchivePath, Flags);
    if (Old == -1) {
        SetLastError(errno);
        goto End;
    }

    //
    // Reserve an empty directory that renameat can replace. If the clock
    // repeats a timestamp, keep the prior archive and try a new suffix.
    //

    Name = Suffix;
    for (Index = 1; mkdirat(Old, Name, 0755) != 0; Index++) {
        if (errno != EEXIST || Index == 0) {
            SetLastError(errno);
            goto Close;
        }
        Length = snprintf(UniqueName, sizeof(UniqueName), "%s_%u",
                          Suffix, (unsigned)Index);
        if (Length < 0 || (SIZE_T)Length > NameLimit) {
            SetLastError(ENAMETOOLONG);
            goto Close;
        }
        Name = UniqueName;
    }

    if (renameat(AT_FDCWD, Destination, Old, Name) != 0) {
        SetLastError(errno);
        unlinkat(Old, Name, AT_REMOVEDIR);
        goto Close;
    }

    Success = MoveFileExW(Directory->Path->FullPath.Buffer,
                          Directory->RenamePath->FullPath.Buffer,
                          0);

    //
    // Reserve the destination before restoring the prior output. If
    // another directory already occupies the name, leave the prior
    // table in the archive.
    //

    if (!Success && mkdir(Destination, 0755) == 0) {
        if (renameat(Old, Name, AT_FDCWD, Destination) != 0) {
            ULONG Error = GetLastError();

            SetLastError(errno);
            SYS_ERROR(renameat);
            rmdir(Destination);
            SetLastError(Error);
        }
    }

Close:
    close(Old);

End:
    FREE_PTR(&ArchivePath);
    FREE_PTR(&Destination);

    return Success;
}

#endif

static
_Success_(return >= 0)
HRESULT
PrepareRenamedFilePath(
    _In_ PPERFECT_HASH_FILE File,
    _In_ PCUNICODE_STRING NewDirectory,
    _Outptr_result_nullonfailure_ PPERFECT_HASH_PATH *NewPath
    )
{
    HRESULT Result;
    PPERFECT_HASH_PATH Path = NULL;

    *NewPath = NULL;
    AcquirePerfectHashFileLockShared(File);

    if (IsFileReadOnly(File) ||
        !IsFileClosed(File) ||
        IsFileRenameScheduled(File) ||
        File->Rtl->RtlEqualUnicodeString(&File->Path->Directory,
                                         NewDirectory,
                                         PH_PATH_CASE_INSENSITIVE)) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        goto End;
    }

    Result = File->Vtbl->CreateInstance(File,
                                        NULL,
                                        &IID_PERFECT_HASH_PATH,
                                        PPV(&Path));
    if (FAILED(Result)) {
        goto End;
    }

    Result = Path->Vtbl->Create(Path,
                                File->Path,
                                NewDirectory,
                                NULL,           // DirectorySuffix
                                NULL,           // NewBaseName
                                NULL,           // BaseNameSuffix
                                NULL,           // NewExtension
                                NULL,           // NewStreamName
                                NULL,           // Parts
                                NULL);          // Reserved
    if (FAILED(Result)) {
        RELEASE(Path);
        goto End;
    }

    *NewPath = Path;

End:
    ReleasePerfectHashFileLockShared(File);
    return Result;
}

PERFECT_HASH_DIRECTORY_DO_RENAME PerfectHashDirectoryDoRename;

_Use_decl_annotations_
HRESULT
PerfectHashDirectoryDoRename(
    PPERFECT_HASH_DIRECTORY Directory
    )
/*++

Routine Description:

    Renames a closed directory based on a previous rename request via
    ScheduleRename().

Arguments:

    Directory - Supplies a pointer to the directory to be renamed.

Return Value:

    S_OK - Directory renamed successfully.

    E_POINTER - Directory was NULL.

    PH_E_DIRECTORY_NEVER_SET - The directory was never set.

    PH_E_DIRECTORY_NOT_CLOSED - The directory is not closed.

    PH_E_DIRECTORY_NO_RENAME_SCHEDULED - No rename is scheduled.

    PH_E_SYSTEM_CALL_FAILED - A system call failed.

--*/
{
    BOOL Success;
    SIZE_T Count;
    SIZE_T Index;
    PALLOCATOR Allocator;
    ULONG LastError;
    ULONG MoveFileFlags;
    HRESULT Result = S_OK;
    PGUARDED_LIST List;
    PLIST_ENTRY Entry;
    PPERFECT_HASH_PATH OldPath;
    PPERFECT_HASH_FILE File = NULL;
    PPERFECT_HASH_PATH Path;
    PCUNICODE_STRING NewDirectory;
    PPERFECT_HASH_PATH *Paths = NULL;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Directory)) {
        return E_POINTER;
    }

    if (DirectoryNeverSet(Directory)) {
        return PH_E_DIRECTORY_NEVER_SET;
    }

    if (!IsDirectoryClosed(Directory)) {
        return PH_E_DIRECTORY_NOT_CLOSED;
    }

    if (!IsDirectoryRenameScheduled(Directory)) {
        return PH_E_DIRECTORY_NO_RENAME_SCHEDULED;
    }

    //
    // Directory->Path should be non-NULL, and point to a 'set' path.
    //

    if (!Directory->Path || !IsPathSet(Directory->Path)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    //
    // Prepare all file paths before moving either directory. The exclusive
    // directory lock keeps the list stable until the paths are installed.
    // On failure the caller can still release the original files normally.
    //

    Allocator = Directory->Allocator;
    List = Directory->FilesList;
    Count = List->NumberOfEntries;
    NewDirectory = &Directory->RenamePath->FullPath;
    if (Count) {
        Paths = Allocator->Vtbl->Calloc(Allocator, Count, sizeof(*Paths));
        if (!Paths) {
            return E_OUTOFMEMORY;
        }
    }

    Entry = List->ListHead.Flink;
    for (Index = 0; Index < Count; Index++) {
        if (Entry == &List->ListHead) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            goto Error;
        }

        File = CONTAINING_RECORD(Entry, PERFECT_HASH_FILE, ListEntry);
        Result = PrepareRenamedFilePath(File, NewDirectory, &Paths[Index]);
        if (FAILED(Result)) {
            PH_ERROR(PrepareRenamedFilePath, Result);
            goto Error;
        }

#if !defined(PH_WINDOWS) && defined(PATH_MAX)
        if (GetPosixStringLengthInBytes(&Paths[Index]->FullPath) >= PATH_MAX) {
            Result = PH_E_STRING_BUFFER_OVERFLOW;
            goto Error;
        }
#endif
        Entry = Entry->Flink;
    }

    if (Entry != &List->ListHead) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        goto Error;
    }

    //
    // Argument validation complete.  Continue with rename.  Unlike files,
    // we can't just specify "replace existing" when moving directories.  As
    // it's highly likely there will already be a directory in place with our
    // desired final name (i.e. the path currently captured in RenamePath), we
    // will move the existing one into an "old" subdirectory (that we may need
    // to create first), appending a timestamp to the archived name.
    //

    MoveFileFlags = 0;

    Success = MoveFileExW(Directory->Path->FullPath.Buffer,
                          Directory->RenamePath->FullPath.Buffer,
                          MoveFileFlags);

    LastError = GetLastError();

    if (Success) {

        NOTHING;

    } else if (LastError != ERROR_ALREADY_EXISTS) {

        SYS_ERROR(MoveDirectoryEx);
        Result = PH_E_SYSTEM_CALL_FAILED;
        goto Error;

    } else {

        //
        // N.B. This should probably be moved into its own subroutine.
        //

#ifdef PH_WINDOWS
        HANDLE Handle;
        BY_HANDLE_FILE_INFORMATION Information;
        ULONG Collision = 0;
        USHORT TimestampLength;
#endif
        ULONG Value;
        SYSTEMTIME CreationSysTime = { 0 };
        const UNICODE_STRING Old = RTL_CONSTANT_STRING(L"old");
        WCHAR Buffer[] = L"_YYYY-MM-DD_hhmmss.SSS_0000000000";
        UNICODE_STRING Suffix;
        UNICODE_STRING ArchiveBaseName;
        PUNICODE_STRING String = &Suffix;
        PUNICODE_STRING Dir;
        PPERFECT_HASH_PATH ExistingPath;
        PCUNICODE_STRING BaseNameSuffix;

#ifdef PH_WINDOWS
        Handle = CreateFileW(Directory->RenamePath->FullPath.Buffer,
                             FILE_READ_ATTRIBUTES,
                             FILE_SHARE_READ | FILE_SHARE_WRITE |
                                 FILE_SHARE_DELETE,
                             NULL,
                             OPEN_EXISTING,
                             FILE_FLAG_BACKUP_SEMANTICS |
                                 FILE_FLAG_OPEN_REPARSE_POINT,
                             NULL);

        if (!IsValidHandle(Handle)) {
            SYS_ERROR(CreateFileW);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }

        Success = GetFileInformationByHandle(Handle, &Information);
        if (!Success) {
            SYS_ERROR(GetFileInformationByHandle);
            CloseHandle(Handle);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }

        if (!CloseHandle(Handle)) {
            SYS_ERROR(CloseHandle);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }

        if (!(Information.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
            (Information.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
            SetLastError(ERROR_ACCESS_DENIED);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }

        Success = FileTimeToSystemTime(&Information.ftCreationTime,
                                       &CreationSysTime);
        if (!Success) {
            SYS_ERROR(FileTimeToSystemTime);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }

#else
        //
        // POSIX directories have no portable creation time. Archive them
        // using the current UTC time.
        //

        GetSystemTime(&CreationSysTime);
#endif

#define APPEND_TIME_FIELD(Field, Digits, Trailer)                        \
    Value = CreationSysTime.Field;                                       \
    if (!AppendIntegerToUnicodeString(String, Value, Digits, Trailer)) { \
        Result = PH_E_STRING_BUFFER_OVERFLOW;                            \
        PH_ERROR(PerfectHashDirectoryDoRename_AppendTimeField, Result);  \
        goto Error;                                                      \
    }

        //
        // Wire up the length such that we skip the leading underscore.
        //

        String->Length = sizeof(WCHAR);
        String->MaximumLength = sizeof(Buffer);
        String->Buffer = (PWSTR)Buffer;

        APPEND_TIME_FIELD(wYear,          4, L'-');
        APPEND_TIME_FIELD(wMonth,         2, L'-');
        APPEND_TIME_FIELD(wDay,           2, L'-');
        APPEND_TIME_FIELD(wHour,          2,    0);
        APPEND_TIME_FIELD(wMinute,        2,    0);
        APPEND_TIME_FIELD(wSecond,        2, L'-');
        APPEND_TIME_FIELD(wMilliseconds,  3,    0);

        //
        // Construct a new path name.
        //

        ExistingPath = Directory->RenamePath;
        NewDirectory = &Directory->RenamePath->Directory;
        BaseNameSuffix = (PCUNICODE_STRING)&Suffix;

        //
        // Leave space in a 255-character component for the timestamp
        // and a possible underscore followed by ten decimal digits.
        //

        ArchiveBaseName = ExistingPath->BaseName;
        Value = (255 - 11) * sizeof(WCHAR) - Suffix.Length;
        if (ArchiveBaseName.Length > Value) {
            ArchiveBaseName.Length = (USHORT)Value;
        }

#ifdef PH_WINDOWS
        TimestampLength = String->Length;

RetryArchiveName:
        if (Collision) {
            Buffer[TimestampLength / sizeof(WCHAR)] = L'_';
            String->Length = TimestampLength + sizeof(WCHAR);
            if (!AppendIntegerToUnicodeString(String, Collision, 10, 0)) {
                Result = PH_E_STRING_BUFFER_OVERFLOW;
                goto Error;
            }
        }
#endif

        //
        // Create a new path instance.
        //

        Result = Directory->Vtbl->CreateInstance(Directory,
                                                 NULL,
                                                 &IID_PERFECT_HASH_PATH,
                                                 &Path);

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashPathCreateInstance, Result);
            goto Error;
        }

        Result = Path->Vtbl->Create(Path,
                                    ExistingPath,
                                    NewDirectory,
                                    &Old,           // DirectorySuffix
                                    &ArchiveBaseName,
                                    BaseNameSuffix,
                                    NULL,           // NewExtension
                                    NULL,           // NewStreamName
                                    NULL,           // Parts
                                    NULL);          // Reserved

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashDirectoryDoRename_PathCreate, Result);
            RELEASE(Path);
            goto Error;
        }

        //
        // Attempt to create the underlying directory (i.e. the "old" part).
        // Temporarily NULL-terminate the Path->Directory buffer so that we
        // can pass it directly to CreateDirectoryW().
        //

        Dir = &Path->Directory;

        ASSERT(RTL_LAST_CHAR(Dir) == PATHSEP);
        RTL_LAST_CHAR(Dir) = L'\0';

        Success = CreateDirectoryW(Dir->Buffer, NULL);

        if (!Success && GetLastError() != ERROR_ALREADY_EXISTS) {
            RTL_LAST_CHAR(Dir) = PATHSEP;
            SYS_ERROR(CreateDirectoryW);
            Result = PH_E_SYSTEM_CALL_FAILED;
            RELEASE(Path);
            goto Error;
        }

#ifdef PH_WINDOWS
        //
        // Traverse access makes the handle participate in sharing checks
        // without requiring enumeration rights. Permit child moves but
        // deny delete sharing to keep the archive directory in place.
        //

        Handle = CreateFileW(Dir->Buffer,
                             FILE_READ_ATTRIBUTES | FILE_TRAVERSE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE,
                             NULL,
                             OPEN_EXISTING,
                             FILE_FLAG_BACKUP_SEMANTICS |
                                 FILE_FLAG_OPEN_REPARSE_POINT,
                             NULL);
        RTL_LAST_CHAR(Dir) = PATHSEP;
        if (!IsValidHandle(Handle)) {
            SYS_ERROR(CreateFileW);
            Result = PH_E_SYSTEM_CALL_FAILED;
            RELEASE(Path);
            goto Error;
        }

        Success = GetFileInformationByHandle(Handle, &Information);
        if (Success &&
            (!(Information.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
             (Information.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))) {
            SetLastError(ERROR_ACCESS_DENIED);
            Success = FALSE;
        }
        if (!Success) {
            LastError = GetLastError();
            SYS_ERROR(GetFileInformationByHandle);
            CloseHandle(Handle);
            Result = PH_E_SYSTEM_CALL_FAILED;
            RELEASE(Path);
            SetLastError(LastError);
            goto Error;
        }

        //
        // We can now try moving the path at our desired location to the new
        // location in the old subdirectory.
        //

        Success = MoveFileExW(Directory->RenamePath->FullPath.Buffer,
                              Path->FullPath.Buffer,
                              MoveFileFlags);

        if (!Success) {
            LastError = GetLastError();
            CloseHandle(Handle);
            RELEASE(Path);
            if ((LastError == ERROR_ALREADY_EXISTS ||
                 LastError == ERROR_FILE_EXISTS) && ++Collision != 0) {
                goto RetryArchiveName;
            }
            SetLastError(LastError);
            SYS_ERROR(MoveFileEx);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }

        //
        // Move was successful.  Attempt the original move again.
        //

        Success = MoveFileExW(Directory->Path->FullPath.Buffer,
                              Directory->RenamePath->FullPath.Buffer,
                              MoveFileFlags);

        if (!Success) {
            LastError = GetLastError();
            SYS_ERROR(MoveFileEx);
            Result = PH_E_SYSTEM_CALL_FAILED;

            //
            // Attempt to restore the original directory without replacing
            // an existing destination.
            //

            if (!MoveFileExW(Path->FullPath.Buffer,
                             Directory->RenamePath->FullPath.Buffer,
                             MoveFileFlags)) {
                SYS_ERROR(MoveFileEx);
            }
            CloseHandle(Handle);
            SetLastError(LastError);
            RELEASE(Path);
            goto Error;
        }

        CloseHandle(Handle);
#else
        RTL_LAST_CHAR(Dir) = PATHSEP;
        Success = ArchiveAndReplaceDirectory(Directory, Path);
        if (!Success) {
            SYS_ERROR(ArchiveAndReplaceDirectory);
            Result = PH_E_SYSTEM_CALL_FAILED;
            RELEASE(Path);
            goto Error;
        }
#endif

        RELEASE(Path);
    }

    //
    // Directory was renamed successfully.  Update the path variables
    // accordingly.
    //

    OldPath = Directory->Path;
    Directory->Path = Directory->RenamePath;
    Directory->RenamePath = NULL;

    //
    // Release the old path, then proceed with processing files that have been
    // added to us, if applicable.
    //

    OldPath->Vtbl->Release(OldPath);

    ASSERT(Directory->ReferenceCount >= 1);

    Index = 0;
    while (List->Vtbl->RemoveHeadEx(List, &Entry)) {
        File = CONTAINING_RECORD(Entry, PERFECT_HASH_FILE, ListEntry);
        AcquirePerfectHashFileLockExclusive(File);
        InitializeListHead(&File->ListEntry);

        OldPath = File->Path;
        File->Path = Paths[Index];
        Paths[Index++] = NULL;
        OldPath->Vtbl->Release(OldPath);

        //
        // Drop the directory references from AddFile and File->Create,
        // then release the file reference owned by the list.
        //

        Directory->Vtbl->Release(Directory);
        RELEASE(File->ParentDirectory);
        ReleasePerfectHashFileLockExclusive(File);
        File->Vtbl->Release(File);
    }

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    if (Paths) {
        for (Index = 0; Index < Count; Index++) {
            RELEASE(Paths[Index]);
        }
        Allocator->Vtbl->FreePointer(Allocator, (PVOID *)&Paths);
    }

    //
    // Invariant check: the directory's reference count should be 1 here
    // if we did not encounter any failures.
    //

    if (SUCCEEDED(Result) && Directory->ReferenceCount != 1) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    return Result;
}

PERFECT_HASH_DIRECTORY_ADD_FILE PerfectHashDirectoryAddFile;

_Use_decl_annotations_
HRESULT
PerfectHashDirectoryAddFile(
    PPERFECT_HASH_DIRECTORY Directory,
    PPERFECT_HASH_FILE File
    )
/*++

Routine Description:

    Associates a given file instance with the directory.

Arguments:

    Directory - Supplies a pointer to the directory instance for which the
        file will be added.

    File - Supplies a pointer to the file instance to add.

Return Value:

    S_OK - File added to directory successfully.

    E_POINTER - Directory or File parameters were NULL.

    PH_E_DIRECTORY_NOT_SET - The directory is not set.

    PH_E_DIRECTORY_READONLY - The directory is readonly.

    PH_E_DIRECTORY_CLOSED - The directory is closed.

    PH_E_FILE_NOT_OPEN - The file has not yet been opened, or has been closed.

    PH_E_FILE_ALREADY_ADDED_TO_A_DIRECTORY - The file has already been added
        to a directory.

    PH_E_DIRECTORY_RENAME_ALREADY_SCHEDULED - A directory rename has already
        been scheduled.  Files must be added to a directory prior to this.

--*/
{
    HRESULT Result = S_OK;
    PGUARDED_LIST List;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Directory)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(File)) {
        return E_POINTER;
    }

    if (File->ParentDirectory) {
        return PH_E_FILE_ALREADY_ADDED_TO_A_DIRECTORY;
    }

    //
    // If the parent directory isn't set; the list entry should indicate empty.
    //

    if (!IsListEmpty(&File->ListEntry)) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PerfectHashDirectoryAddFile_FileListEntry, Result);
        return Result;
    }

    AcquirePerfectHashDirectoryLockShared(Directory);

    if (!IsDirectorySet(Directory)) {
        Result = PH_E_DIRECTORY_NOT_SET;
        goto Error;
    }

    if (IsDirectoryReadOnly(Directory)) {
        Result = PH_E_DIRECTORY_READONLY;
        goto Error;
    }

    if (IsDirectoryRenameScheduled(Directory)) {
        Result = PH_E_DIRECTORY_RENAME_ALREADY_SCHEDULED;
        goto Error;
    }

    if (IsDirectoryClosed(Directory)) {
        Result = PH_E_DIRECTORY_CLOSED;
        goto Error;
    }

    //
    // Argument validation complete.  Add the file to the files list and
    // increment the reference counts for both the file and the directory.
    //

    List = Directory->FilesList;
    List->Vtbl->InsertTail(List, &File->ListEntry);

    Directory->Vtbl->AddRef(Directory);
    File->Vtbl->AddRef(File);

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    ReleasePerfectHashDirectoryLockShared(Directory);

    return Result;
}

PERFECT_HASH_DIRECTORY_REMOVE_FILE PerfectHashDirectoryRemoveFile;

_Use_decl_annotations_
HRESULT
PerfectHashDirectoryRemoveFile(
    PPERFECT_HASH_DIRECTORY Directory,
    PPERFECT_HASH_FILE File
    )
/*++

Routine Description:

    Removes a file previously added to a directory.

Arguments:

    Directory - Supplies a pointer to the directory instance for which the
        file will be removed.

    File - Supplies a pointer to the file instance to remove.

Return Value:

    S_OK - File added to directory successfully.

    E_POINTER - Directory or File parameters were NULL.

    PH_E_DIRECTORY_NOT_SET - The directory is not set.

    PH_E_DIRECTORY_READONLY - The directory is readonly.

    PH_E_FILE_NOT_OPEN - The file has not yet been opened, or has been closed.

    PH_E_FILE_ADDED_TO_DIFFERENT_DIRECTORY - The file has already been added
        to a different directory.

    PH_E_FILE_NOT_ADDED_TO_DIRECTORY - The file has not been added to a
        directory.

--*/
{
    HRESULT Result = S_OK;
    PGUARDED_LIST List;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Directory)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(File)) {
        return E_POINTER;
    }

    if (!File->ParentDirectory) {
        return PH_E_FILE_NOT_ADDED_TO_DIRECTORY;
    }

    if (File->ParentDirectory != Directory) {
        return PH_E_FILE_ADDED_TO_DIFFERENT_DIRECTORY;
    }

    //
    // If the parent directory is set; the list entry shouldn't be empty.
    //

    if (IsListEmpty(&File->ListEntry)) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PerfectHashDirectoryRemoveFile_FileListEntry, Result);
        return Result;
    }

    AcquirePerfectHashDirectoryLockShared(Directory);

    if (!IsDirectorySet(Directory)) {
        Result = PH_E_DIRECTORY_NOT_SET;
        goto Error;
    }

    if (IsDirectoryReadOnly(Directory)) {
        Result = PH_E_DIRECTORY_READONLY;
        goto Error;
    }

    //
    // Argument validation complete.  Remove the file from the directory.
    //

    List = Directory->FilesList;
    List->Vtbl->RemoveEntry(List, &File->ListEntry);
    InitializeListHead(&File->ListEntry);

    File->Vtbl->Release(File);
    RELEASE(File->ParentDirectory);
    Directory->Vtbl->Release(Directory);

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    ReleasePerfectHashDirectoryLockShared(Directory);

    return Result;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashContextBulkCreate.c

Abstract:

    This module implements the bulk-create routine for the perfect hash library.

--*/

#if defined(PH_LINUX) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "stdafx.h"

#ifndef PH_ONLINE_ONLY


#ifdef PH_LINUX
#include <fcntl.h>
#include <limits.h>
#include <sys/mman.h>
#include <sys/stat.h>

//
// Linux UAPI values for libc headers that predate memfd seals.
//

#ifndef F_GET_SEALS
#define F_GET_SEALS 1034
#endif
#ifndef F_SEAL_SHRINK
#define F_SEAL_SHRINK 0x0002
#endif
#ifndef F_SEAL_GROW
#define F_SEAL_GROW 0x0004
#endif

//
// Private BulkCreate launcher protocol. The launcher owns the inherited
// memfd and immutable directory. A cache line per input holds the only
// mutable value, its one-based global winner (zero until first success).
//

#define PH_BULK_NAME_SIZE 256
typedef struct _PH_BULK_RECORD {
    CHAR Name[PH_BULK_NAME_SIZE];
    ULONGLONG Winner;
    BYTE Reserved[56];
} PH_BULK_RECORD, *PPH_BULK_RECORD;

typedef struct _PH_BULK_BOUNDS {
    CHAR Magic[8];
    ULONG Width;
    ULONG Count;
    BYTE Reserved[48];
    PH_BULK_RECORD Records[];
} PH_BULK_BOUNDS, *PPH_BULK_BOUNDS;

C_ASSERT(sizeof(PH_BULK_BOUNDS) == 64);
C_ASSERT(sizeof(PH_BULK_RECORD) == 320);
C_ASSERT(FIELD_OFFSET(PH_BULK_RECORD, Winner) == 256);

static
PPH_BULK_BOUNDS
MapBulkBounds(
    _In_ PCSTR Descriptor,
    _In_ SIZE_T Count,
    _Out_ PSIZE_T Size
    )
{
    INT File = 0;
    INT Seals;
    INT Required = F_SEAL_SHRINK | F_SEAL_GROW;
    struct stat Status;
    SIZE_T Index;
    SIZE_T Length;
    BYTE Zero[PH_BULK_NAME_SIZE] = { 0 };
    PPH_BULK_RECORD Record;
    PPH_BULK_BOUNDS Bounds;

    while (*Descriptor) {
        INT Digit = *Descriptor++ - '0';

        if (Digit < 0 || Digit > 9 || File > (INT_MAX - Digit) / 10) {
            return NULL;
        }
        File = File * 10 + Digit;
    }
    if (File < 3 || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__ ||
        !__atomic_always_lock_free(sizeof(ULONGLONG), 0) ||
        Count > (SIZE_MAX - sizeof(*Bounds)) / sizeof(*Record)) {
        return NULL;
    }

    //
    // Check seals before size so the mapping cannot be truncated under us.
    //

    Seals = fcntl(File, F_GET_SEALS);
    *Size = sizeof(*Bounds) + Count * sizeof(*Record);
    if (Seals < 0 || (Seals & Required) != Required ||
        fstat(File, &Status) || !S_ISREG(Status.st_mode) ||
        (ULONGLONG)Status.st_size != *Size) {
        return NULL;
    }
    Bounds = mmap(NULL, *Size, PROT_READ | PROT_WRITE, MAP_SHARED, File, 0);
    if (Bounds == MAP_FAILED) {
        return NULL;
    }
    if (memcmp(Bounds->Magic, "PHBOUND1", sizeof(Bounds->Magic)) ||
        !Bounds->Width || Bounds->Count != Count ||
        memcmp(Bounds->Reserved, Zero, sizeof(Bounds->Reserved))) {
        goto Invalid;
    }
    for (Index = 0; Index < Count; Index++) {
        Record = &Bounds->Records[Index];
        Length = strnlen(Record->Name, sizeof(Record->Name));
        if (Length <= 5 || Length == sizeof(Record->Name) ||
            memcmp(Record->Name + Length - 5, ".keys", 5) ||
            memcmp(Record->Name + Length, Zero, sizeof(Zero) - Length) ||
            memcmp(Record->Reserved, Zero, sizeof(Record->Reserved)) ||
            (Index && memcmp(Record[-1].Name, Record->Name,
                             sizeof(Record->Name)) >= 0)) {
            goto Invalid;
        }
    }
    return Bounds;

Invalid:
    munmap(Bounds, *Size);
    return NULL;
}

static
PULONGLONG
FindBulkWinner(
    _In_ PPH_BULK_BOUNDS Bounds,
    _In_ ULONG Count,
    _In_ PCWSTR FileName,
    _Out_writes_(PH_BULK_NAME_SIZE) PCHAR Name
    )
{
    ULONG Index;
    ULONG Low = 0;
    INT Order;

    //
    // Directory enumeration order can differ across ranks. Match the
    // entire padded basename byte-for-byte, including the extension.
    //

    memset(Name, 0, PH_BULK_NAME_SIZE);
    for (Index = 0; FileName[Index]; Index++) {
        WCHAR Character = FileName[Index];

        if (Index >= PH_BULK_NAME_SIZE - 1 ||
            Character < L'!' || Character > L'~' ||
            Character == L'/' || Character == L'\\') {
            return NULL;
        }
        Name[Index] = (CHAR)Character;
    }
    while (Low < Count) {
        Index = Low + (Count - Low) / 2;
        Order = memcmp(Name, Bounds->Records[Index].Name, PH_BULK_NAME_SIZE);
        if (!Order) {
            return &Bounds->Records[Index].Winner;
        } else if (Order < 0) {
            Count = Index;
        } else {
            Low = Index + 1;
        }
    }
    return NULL;
}

static
HRESULT
FinishBulkBound(
    _In_ PCSTR Name,
    _In_ PPH_BULK_BOUND Bound,
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ LONGLONG Attempts,
    _In_ HRESULT Result
    )
{
    ULONGLONG Previous;
    ULONGLONG Winner;

    //
    // Only Create returning S_OK after verification can lower the bound.
    // A peer may already have found an earlier winner while we verified.
    //

    if (Result == S_OK) {
        Winner = Table->RngSubsequence;
        if (Attempts <= 0 || Winner != GetSeedAttempt(Table, Attempts)) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        Previous = __atomic_load_n(Bound->Winner, __ATOMIC_ACQUIRE);
        while (!Previous || Winner < Previous) {
            if (__atomic_compare_exchange_n(Bound->Winner, &Previous, Winner,
                                            FALSE, __ATOMIC_ACQ_REL,
                                            __ATOMIC_ACQUIRE)) {
                break;
            }
        }
    }
    if (fprintf(stderr, "PHBOUND1 %s %llu\n", Name,
                (unsigned long long)Bound->Stop) < 0) {
        return PH_E_SYSTEM_CALL_FAILED;
    }
    return Result;
}
#endif

//
// Both scans must use the same selection. Binary mode uses the existing
// wildcard. Text mode checks the long name so a Windows short alias
// cannot select a file with a different extension.
//

static
BOOLEAN
IsBulkKeysFile(
    _In_ PWIN32_FIND_DATAW FindData,
    _In_ BOOLEAN TextKeys
    )
{
    UNICODE_STRING Name;

    if (FindData->dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
        return FALSE;
    }

    if (!TextKeys) {
        return TRUE;
    }

    //
    // Windows can enumerate case-sensitive directories. Check the long
    // file name explicitly so all spellings of .txt are accepted.
    //

    Name.Buffer = FindData->cFileName;
    Name.Length = (USHORT)(wcslen(Name.Buffer) * sizeof(WCHAR));
    Name.MaximumLength = (USHORT)(Name.Length + sizeof(WCHAR));
    return IsTextKeysPath(&Name);
}

//
// Compare the generated C prefixes using ASCII case folding. On POSIX
// the wide characters can be individual bytes of a UTF-8 filename.
//

static
WCHAR
TextTableNameCharacter(
    _In_ WCHAR Character
    )
{
    if (IsReplaceableBaseNameChar(Character)) {
        return L'_';
    }
    if (Character >= L'a' && Character <= L'z') {
        return (WCHAR)(Character - L'a' + L'A');
    }

    return Character;
}

static
INT
CompareTextKeysStems(
    _In_ const VOID *Left,
    _In_ const VOID *Right
    )
{
    PCWSTR First = *(PWSTR const *)Left;
    PCWSTR Second = *(PWSTR const *)Right;
    SIZE_T FirstLength = wcslen(First);
    SIZE_T SecondLength = wcslen(Second);
    SIZE_T Index;

    if (FirstLength != SecondLength) {
        return FirstLength < SecondLength ? -1 : 1;
    }

    for (Index = 0; Index + 4 < FirstLength; Index++) {
        WCHAR A = TextTableNameCharacter(First[Index]);
        WCHAR B = TextTableNameCharacter(Second[Index]);

        if (A != B) {
            return A < B ? -1 : 1;
        }
    }

    return 0;
}

//
// Encode paths for diagnostics using the native file API encoding.
//

static
PCHAR
AppendBulkKeysPath(
    _In_z_ PWSTR Path,
    _Out_writes_bytes_(Limit - Output) PCHAR Output,
    _In_ PCHAR Limit
    )
{
#ifdef PH_WINDOWS
    INT Bytes;
#endif

    if (Output >= Limit) {
        return Limit;
    }
#ifdef PH_WINDOWS
    Bytes = WideCharToMultiByte(CP_UTF8,
                                0,
                                Path,
                                (INT)wcslen(Path),
                                Output,
                                (INT)(Limit - Output),
                                NULL,
                                NULL);
    if (Bytes > 0 && Bytes <= Limit - Output) {
        Output += Bytes;
    }
#else
    Output = AppendPosixString(Output,
                              (SIZE_T)(Limit - Output),
                              Path,
                              wcslen(Path));
#endif
    return Output;
}

//
// Method implementations.
//

PERFECT_HASH_CONTEXT_BULK_CREATE PerfectHashContextBulkCreate;

_Use_decl_annotations_
HRESULT
PerfectHashContextBulkCreate(
    PPERFECT_HASH_CONTEXT Context,
    PCUNICODE_STRING KeysDirectory,
    PCUNICODE_STRING BaseOutputDirectory,
    PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    PPERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS ContextBulkCreateFlagsPointer,
    PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlagsPointer,
    PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlagsPointer,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlagsPointer,
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    )
/*++

Routine Description:

    Attempts to create perfect hash tables for all key files in a directory.

Arguments:

    Context - Supplies an instance of PERFECT_HASH_CONTEXT.

    KeysDirectory - Supplies a pointer to a UNICODE_STRING structure that
        represents a fully-qualified path of the keys directory.

    BaseOutputDirectory - Supplies a pointer to a UNICODE_STRING structure that
        represents a fully-qualified path of the directory where the perfect
        hash table files generated as part of this routine will be saved.

    AlgorithmId - Supplies the algorithm to use.

    HashFunctionId - Supplies the hash function to use.

    MaskFunctionId - Supplies the type of masking to use.

    ContextBulkCreateFlags - Optionally supplies a pointer to a bulk-create flags
        structure that can be used to customize bulk-create behavior.

    KeysLoadFlags - Optionally supplies a pointer to a key loading flags
        structure that can be used to customize key loading behavior.

    TableCreateFlags - Optionally supplies a pointer to a table create flags
        structure that can be used to customize table creation behavior.

    TableCompileFlags - Optionally supplies a pointer to a compile table flags
        structure that can be used to customize table compilation behavior.

    TableCreateParameters - Optionally supplies a pointer to a table create
        parameters struct that can be used to further customize table creation
        behavior.

Return Value:

    S_OK - Success.

    The following error codes may also be returned.  Note that this list is not
    guaranteed to be exhaustive; that is, error codes other than the ones listed
    below may also be returned.

    E_POINTER - One or more mandatory parameters were NULL pointers.

    E_INVALIDARG - KeysDirectory or BaseOutputDirectory were invalid.

    PH_E_INVALID_ALGORITHM_ID - Invalid algorithm ID.

    PH_E_INVALID_HASH_FUNCTION_ID - Invalid hash function ID.

    PH_E_INVALID_MASK_FUNCTION_ID - Invalid mask function ID.

    PH_E_INVALID_MAXIMUM_CONCURRENCY - Invalid maximum concurrency.

    PH_E_INVALID_KEYS_LOAD_FLAGS - Invalid keys load flags.

    PH_E_INVALID_TABLE_CREATE_FLAGS - Invalid table create flags.

    PH_E_INVALID_TABLE_LOAD_FLAGS - Invalid table load flags.

    PH_E_INVALID_TABLE_COMPILE_FLAGS - Invalid table compile flags.

    PH_E_INVALID_CONTEXT_BULK_CREATE_FLAGS - Invalid context bulk create flags.

    PH_E_NO_KEYS_FOUND_IN_DIRECTORY - No keys found in directory.

    PH_E_DUPLICATE_DETECTED - Two text files map to the same table name.

--*/
{
    PRTL Rtl;
    PWSTR Dest;
    PWSTR Source;
    ULONG LastError;
    SIZE_T PathSize;
    SIZE_T BaseLength;
    USHORT NumberOfPages;
    ULONG ReferenceCount;
    ULONG NumberOfKeysFiles = 0;
    ULONG TextIndex = 0;
    PWSTR *TextNames = NULL;
    SIZE_T TextBytes = 0;
    BOOLEAN TextKeys;
    CHAR Diagnostic[4096] = { 0 };
    PERFECT_HASH_CREATE_OUTPUT CreateOutput = { 0 };
    BOOLEAN Silent;
    BOOLEAN Terminate;
    BOOLEAN MonitorLowMemory;
    HRESULT Result;
    HRESULT CleanupResult;
    HRESULT BatchResult = S_OK;
    PCHAR BaseBuffer = NULL;
    PALLOCATOR Allocator;
    HANDLE FindHandle = NULL;
    HANDLE OutputHandle = NULL;
    HANDLE ProcessHandle = NULL;
    ULONG KeySizeInBytes;
    ULONGLONG BufferSize = 0;
    ULONG BytesWritten = 0;
    WIN32_FIND_DATAW FindData;
    UNICODE_STRING KeysPathString = { 0 };
    PPERFECT_HASH_KEYS Keys = NULL;
    PPERFECT_HASH_TABLE Table = NULL;
    PPERFECT_HASH_DIRECTORY BaseOutputDir = NULL;
#ifdef PH_WINDOWS
    const UNICODE_STRING TextSuffix = RTL_CONSTANT_STRING(L"*");
#else
    const UNICODE_STRING TextSuffix = RTL_CONSTANT_STRING(L"*.txt");
#endif
    PCUNICODE_STRING Suffix;
    PERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS ContextBulkCreateFlags;
    PERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    PERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags;
    PERFECT_HASH_CPU_ARCH_ID CpuArchId;
#ifdef PH_LINUX
    PCSTR Descriptor;
    CHAR BoundName[PH_BULK_NAME_SIZE];
    PH_BULK_BOUND Bound;
    PPH_BULK_BOUNDS Bounds = NULL;
    SIZE_T BoundsSize = 0;
#endif

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Context)) {
        return E_POINTER;
    } else {
        Rtl = Context->Rtl;
        Allocator = Context->Allocator;
    }

    VALIDATE_FLAGS(ContextBulkCreate, CONTEXT_BULK_CREATE, ULong);
    VALIDATE_FLAGS(KeysLoad, KEYS_LOAD, ULong);
    VALIDATE_FLAGS(TableCompile, TABLE_COMPILE, ULong);

    //
    // IsValidTableCreateFlags() returns a more specific error code than the
    // other validation routines invoked above (which would be converted into
    // PH_E_INVALID_TABLE_CREATE_FLAGS if we used the VALIDATE_FLAGS macro).
    //

    if (ARGUMENT_PRESENT(TableCreateFlagsPointer)) {
        Result = IsValidTableCreateFlags(TableCreateFlagsPointer);
        if (FAILED(Result)) {
            return Result;
        } else {
            TableCreateFlags.AsULongLong = TableCreateFlagsPointer->AsULongLong;
        }
    } else {
        TableCreateFlags.AsULongLong = 0;
    }

    Result = PerfectHashContextPrepareTableCreateFlags(
        &TableCreateFlags,
        ContextBulkCreateFlags.SkipTestAfterCreate,
        ContextBulkCreateFlags.Compile,
        TableCompileFlags.Jit
    );
    if (FAILED(Result)) {
        return Result;
    }

    if (!ARGUMENT_PRESENT(KeysDirectory)) {
        return E_POINTER;
    } else if (!IsValidMinimumDirectoryUnicodeString(KeysDirectory) ||
               KeysDirectory->Length % sizeof(WCHAR) != 0) {
        return E_INVALIDARG;
    }

    if (!IsSupportedPerfectHashMaskFunctionId(MaskFunctionId)) {
        return PH_E_INVALID_MASK_FUNCTION_ID;
    }

    if (!ARGUMENT_PRESENT(BaseOutputDirectory)) {
        return E_POINTER;
    } else if (!IsValidMinimumDirectoryUnicodeString(BaseOutputDirectory)) {
        return E_INVALIDARG;
    }
    else {
        Result = Context->Vtbl->SetBaseOutputDirectory(Context,
                                                       BaseOutputDirectory);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashContextSetBaseOutputDirectory, Result);
            return Result;
        }

        Result = Context->Vtbl->GetBaseOutputDirectory(Context, &BaseOutputDir);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashContextGetBaseOutputDirectory, Result);
            return Result;
        }
        RELEASE(BaseOutputDir);
    }

    if (!IsValidPerfectHashAlgorithmId(AlgorithmId)) {
        return E_INVALIDARG;
    }

    if (!IsValidPerfectHashHashFunctionId(HashFunctionId)) {
        return E_INVALIDARG;
    }

    //
    // Arguments have been validated, proceed.
    //

    TextKeys = (ContextBulkCreateFlags.TextKeys != FALSE);
    Suffix = TextKeys ? &TextSuffix : &KeysWildcardSuffix;

    MonitorLowMemory = (ContextBulkCreateFlags.MonitorLowMemory != FALSE);
    Result = PerfectHashContextInitializeLowMemoryMonitor(
        Context,
        MonitorLowMemory
    );
    if (FAILED(Result)) {
        PH_ERROR(PerfectHashContextInitializeLowMemoryMonitor, Result);
        return Result;
    }

    AcquireSRWLockShared(&Context->CommandLineLock);

#ifdef PH_WINDOWS
    Result = PerfectHashContextTryPrepareCallbackTableValuesFile(
        Context,
        TableCreateFlags
    );

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashContextTryPrepareCallbackTableValuesFile, Result);
        goto Error;
    }
#endif

    //
    // Create a buffer we can use for temporary path construction.  We want it
    // to be MAX_USHORT in size, so (1 << 16) >> PAGE_SHIFT converts this into
    // the number of pages we need.
    //

    NumberOfPages = (1 << 16) >> PAGE_SHIFT;

    Result = Rtl->Vtbl->CreateBuffer(Rtl,
                                     &ProcessHandle,
                                     NumberOfPages,
                                     NULL,
                                     &BufferSize,
                                     &BaseBuffer);

    if (FAILED(Result)) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    SetContextBulkCreate(Context);

    Result = PerfectHashContextPrepareCreateOutput(Context,
                                                   &CreateOutput,
                                                   TableCreateParameters,
                                                   &TableCreateFlags);
    if (FAILED(Result)) {
        goto Error;
    }
    Silent = (TableCreateFlags.Silent != FALSE);

    //
    // Get a reference to the stdout handle.
    //

    if (!Context->OutputHandle) {
        Context->OutputHandle = GetStdHandle(STD_OUTPUT_HANDLE);
        if (!Context->OutputHandle) {
            SYS_ERROR(GetStdHandle);
            goto Error;
        }
    }

    OutputHandle = Context->OutputHandle;

    //
    // Keep the directory and separator in place for both searches and
    // every file. Include the terminator in the guarded buffer and
    // UNICODE_STRING limits before narrowing any length to USHORT.
    //

    BaseLength = KeysDirectory->Length;
    if (BaseLength == sizeof(WCHAR) ||
        KeysDirectory->Buffer[BaseLength / sizeof(WCHAR) - 1] != PATHSEP) {
        BaseLength += sizeof(WCHAR);
    }
    PathSize = BaseLength + Suffix->Length + sizeof(WCHAR);
    if (PathSize > BufferSize || PathSize > UINT16_MAX) {
        Result = PH_E_STRING_BUFFER_OVERFLOW;
        PH_ERROR(PerfectHashContextBulkCreate_Wildcard, Result);
        goto Error;
    }

    KeysPathString.Buffer = (PWSTR)BaseBuffer;
    CopyMemory(BaseBuffer, KeysDirectory->Buffer, KeysDirectory->Length);
    Dest = (PWSTR)RtlOffsetToPointer(BaseBuffer, KeysDirectory->Length);
    if (BaseLength > KeysDirectory->Length) {
        *Dest++ = PATHSEP;
    }
    CopyMemory(Dest, Suffix->Buffer, PathSize - BaseLength);

    //
    // Count inputs for shared bounds and reserve space for text names.
    //

    FindHandle = FindFirstFileW(KeysPathString.Buffer, &FindData);

    if (!IsValidHandle(FindHandle)) {

        //
        // Check to see if we failed because there were no files matching the
        // wildcard in the keys directory.  In this case, GetLastError()
        // will report ERROR_FILE_NOT_FOUND.
        //

        FindHandle = NULL;
        LastError = GetLastError();

        if (LastError == ERROR_FILE_NOT_FOUND) {
            Result = PH_E_NO_KEYS_FOUND_IN_DIRECTORY;
            PH_MESSAGE(Result);
        } else {
            SYS_ERROR(FindFirstFileW);
            Result = PH_E_SYSTEM_CALL_FAILED;
        }

        goto Error;
    }

    //
    // Count the number of keys files in the directory.
    //

    NumberOfKeysFiles = 0;

    do {
        if (IsBulkKeysFile(&FindData, TextKeys)) {
            if (TextKeys) {
                SIZE_T Bytes = (wcslen(FindData.cFileName) + 1) * sizeof(WCHAR);

                if (NumberOfKeysFiles == UINT32_MAX ||
                    TextBytes > SIZE_MAX - sizeof(PWSTR) - Bytes) {
                    Result = E_OUTOFMEMORY;
                    goto Error;
                }
                TextBytes += sizeof(PWSTR) + Bytes;
            }
            NumberOfKeysFiles++;
        }
    } while (FindNextFileW(FindHandle, &FindData));

    if (GetLastError() != ERROR_NO_MORE_FILES) {
        SYS_ERROR(FindNextFileW);
        Result = PH_E_SYSTEM_CALL_FAILED;
        goto Error;
    }

    //
    // Sanity check we saw at least one matching input.
    //

    if (NumberOfKeysFiles == 0) {
        Result = PH_E_NO_KEYS_FOUND_IN_DIRECTORY;
        PH_MESSAGE(Result);
        goto Error;
    }

    //
    // Close the find handle, then create a new one.
    //

    if (!FindClose(FindHandle)) {
        SYS_ERROR(FindClose);
        Result = PH_E_SYSTEM_CALL_FAILED;
        goto Error;
    }
    FindHandle = NULL;

#ifdef PH_LINUX
    Descriptor = getenv("PH_BULK_BOUND_FD");
    if (Descriptor) {
        if (TextKeys || AlgorithmId != PerfectHashChm02AlgorithmId ||
            !TableCreateParameters || !TableCreateFlags.NoFileIo ||
            TableCreateFlags.SkipGraphVerification ||
            !ContextBulkCreateFlags.SkipTestAfterCreate ||
            ContextBulkCreateFlags.Compile) {
            fprintf(stderr, "PH_BULK_BOUND_FD: incompatible BulkCreate flags "
                            "or algorithm.\n");
            Result = PH_E_INVALID_TABLE_CREATE_PARAMETERS;
            goto Error;
        }
        Bounds = MapBulkBounds(Descriptor, NumberOfKeysFiles, &BoundsSize);
        if (!Bounds) {
            fprintf(stderr, "PH_BULK_BOUND_FD: invalid descriptor, seals, "
                            "or input records.\n");
            Result = E_INVALIDARG;
            goto Error;
        }
    }
#endif

    //
    // Scan again to collect the text names or stream the binary inputs.
    //

    FindHandle = FindFirstFileW(KeysPathString.Buffer, &FindData);

    if (!IsValidHandle(FindHandle)) {

        //
        // Duplicate the error handling logic from above.
        //

        FindHandle = NULL;
        LastError = GetLastError();

        if (LastError == ERROR_FILE_NOT_FOUND) {
            Result = PH_E_NO_KEYS_FOUND_IN_DIRECTORY;
            PH_MESSAGE(Result);
        } else {
            SYS_ERROR(FindFirstFileW);
            Result = PH_E_SYSTEM_CALL_FAILED;
        }

        goto Error;
    }

    //
    // Keep the exact set of text names that we validate. Sort pointers to
    // strings packed after the pointer array, then check adjacent stems
    // before creating any tables.
    //

    if (TextKeys) {
        ULONG Count = 0;
        ULONG Index;
        SIZE_T Remaining;
        PWSTR Name;

        TextNames = Allocator->Vtbl->Malloc(Allocator, TextBytes);
        if (!TextNames) {
            Result = E_OUTOFMEMORY;
            goto Error;
        }
        Name = (PWSTR)(TextNames + NumberOfKeysFiles);
        Remaining = TextBytes - NumberOfKeysFiles * sizeof(PWSTR);
        do {
            SIZE_T Bytes;

            if (!IsBulkKeysFile(&FindData, TRUE)) {
                continue;
            }
            Bytes = (wcslen(FindData.cFileName) + 1) * sizeof(WCHAR);
            if (Count == NumberOfKeysFiles || Bytes > Remaining) {
                static const CHAR Message[] =
                    "Text keys directory changed during scan. Retry.\n";

                WriteFile(GetStdHandle(STD_ERROR_HANDLE),
                          Message,
                          sizeof(Message) - 1,
                          &BytesWritten,
                          NULL);
                Result = PH_E_STRING_BUFFER_OVERFLOW;
                goto Error;
            }
            TextNames[Count++] = Name;
            CopyInline(Name, FindData.cFileName, Bytes);
            Name += Bytes / sizeof(WCHAR);
            Remaining -= Bytes;
        } while (FindNextFileW(FindHandle, &FindData));

        if (GetLastError() != ERROR_NO_MORE_FILES) {
            SYS_ERROR(FindNextFileW);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }
        if (!FindClose(FindHandle)) {
            SYS_ERROR(FindClose);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }
        FindHandle = NULL;
        if (!Count) {
            Result = PH_E_NO_KEYS_FOUND_IN_DIRECTORY;
            PH_MESSAGE(Result);
            goto Error;
        }

        NumberOfKeysFiles = Count;
        qsort(TextNames, Count, sizeof(PWSTR), CompareTextKeysStems);
        for (Index = 1; Index < Count; Index++) {
            if (CompareTextKeysStems(&TextNames[Index - 1],
                                     &TextNames[Index]) == 0) {
                PCHAR Output = Diagnostic;
                PCHAR Limit = Output + sizeof(Diagnostic) - 1;

                OUTPUT_RAW("Conflicting text keys files: ");
                Output = AppendBulkKeysPath(TextNames[Index - 1],
                                            Output,
                                            Limit - 5);
                OUTPUT_RAW(" and ");
                Output = AppendBulkKeysPath(TextNames[Index], Output, Limit);
                OUTPUT_CHR('\n');
                WriteFile(GetStdHandle(STD_ERROR_HANDLE),
                          Diagnostic,
                          (ULONG)(Output - Diagnostic),
                          &BytesWritten,
                          NULL);
                Result = PH_E_DUPLICATE_DETECTED;
                goto Error;
            }
        }
    }

    //
    // Initialize the key size based on keys load flags or table create params.
    // We pass this value to Keys->Vtbl->Load().
    //

    Result = PerfectHashContextInitializeKeySize(&KeysLoadFlags,
                                                 TableCreateParameters,
                                                 TextKeys,
                                                 &KeySizeInBytes);
    if (FAILED(Result)) {
        PH_ERROR(PerfectHashContextInitializeKeySize, Result);
        goto Error;
    }

    //
    // Initialize local variables and then begin the main loop.
    //

    Terminate = FALSE;

    CpuArchId = PerfectHashGetCurrentCpuArch();

    do {

        //
        // Helper macro for testing if Ctrl-C has been pressed.
        //

#define CHECK_CTRL_C()                \
    if (CtrlCPressed) {               \
        Terminate = TRUE;             \
        Result = PH_E_CTRL_C_PRESSED; \
        goto ReleaseTable;            \
    }

        if (!TextKeys && !IsBulkKeysFile(&FindData, FALSE)) {
            goto NextFile;
        }

        //
        // Neither search needs the wildcard any longer. Replace just
        // the suffix with the current filename and its terminator.
        // PerfectHashPathCopy also stores the pointer-aligned maximum
        // length in a USHORT for the basename buffers.
        //

        Source = TextKeys ? TextNames[TextIndex] : FindData.cFileName;
        PathSize = BaseLength + (wcslen(Source) + 1) * sizeof(WCHAR);
        if (PathSize > BufferSize || ALIGN_UP_POINTER(PathSize) > UINT16_MAX) {
            Result = PH_E_STRING_BUFFER_OVERFLOW;
            PH_ERROR(PerfectHashContextBulkCreate_KeysPath, Result);
            goto Error;
        }

        CopyMemory(Dest, Source, PathSize - BaseLength);
        KeysPathString.Length = (USHORT)(PathSize - sizeof(WCHAR));
        KeysPathString.MaximumLength = (USHORT)PathSize;
        ASSERT(RTL_LAST_CHAR(&KeysPathString) == L'\0');

        Result = Context->Vtbl->CreateInstance(Context,
                                               NULL,
                                               &IID_PERFECT_HASH_KEYS,
                                               &Keys);

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashKeysCreateInstance, Result);
            Terminate = TRUE;
            goto ReleaseKeys;
        }

        Result = Keys->Vtbl->Load(Keys,
                                  &KeysLoadFlags,
                                  &KeysPathString,
                                  KeySizeInBytes);

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashKeysLoad, Result);
            Terminate = TRUE;
            goto ReleaseKeys;
        }

        Result = PerfectHashContextEnsureCreateOutputOpen(&CreateOutput,
                                                          Context,
                                                          &KeysPathString,
                                                          KeysDirectory,
                                                          TextKeys);
        if (FAILED(Result)) {
            Terminate = TRUE;
            goto ReleaseKeys;
        }

        //
        // Keys were loaded successfully.  Proceed with table creation.
        //

        ASSERT(Table == NULL);

        Result = Context->Vtbl->CreateInstance(Context,
                                               NULL,
                                               &IID_PERFECT_HASH_TABLE,
                                               &Table);

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashTableCreateInstance, Result);
            Terminate = TRUE;
            goto ReleaseKeys;
        }

#ifdef PH_LINUX
        if (Bounds) {
            ZeroStruct(Bound);
            Bound.Width = Bounds->Width;
            Bound.Winner = FindBulkWinner(Bounds,
                                          NumberOfKeysFiles,
                                          FindData.cFileName,
                                          BoundName);
            if (!Bound.Winner) {
                fprintf(stderr, "PH_BULK_BOUND_FD: keys filename missing "
                                "from shared bounds.\n");
                Result = E_INVALIDARG;
                Terminate = TRUE;
                goto ReleaseTable;
            }
            Table->BulkBound = &Bound;
        }
#endif

        //
        // Match Table->Create's default for omitted flags after the loader
        // has resolved this file's key width.
        //

        if (!ARGUMENT_PRESENT(TableCreateFlagsPointer)) {
            TableCreateFlags.HashAllKeysFirst = (
                Keys->KeySizeInBytes == sizeof(ULONGLONG)
            );
        }

        Table->DeferResultsCallback = TRUE;
        Result = Table->Vtbl->Create(Table,
                                     Context,
                                     AlgorithmId,
                                     HashFunctionId,
                                     MaskFunctionId,
                                     Keys,
                                     &TableCreateFlags,
                                     TableCreateParameters);

#ifdef PH_LINUX
        if (Bounds) {
            Table->BulkBound = NULL;
            Result = FinishBulkBound(BoundName,
                                     &Bound,
                                     Table,
                                     Context->Attempts,
                                     Result);
        }
#endif

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashTableCreate, Result);
            goto ReleaseTable;
        }

        PRINT_CHAR_FOR_TABLE_CREATE_RESULT(Result);

        if (Result != S_OK) {

            if (Result == PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION &&
                Context->State.FixedAttemptsReached) {
                Result = S_OK;
            }

        } else {

            CHECK_CTRL_C();

            //
            // Test the table, if applicable.
            //

            if (!ContextBulkCreateFlags.SkipTestAfterCreate) {

                Result = Table->Vtbl->Test(Table, Keys, FALSE);

                if (FAILED(Result)) {
                    PH_ERROR(PerfectHashTableTest, Result);
                    goto ReleaseTable;
                }
            }

            CHECK_CTRL_C();

            //
            // Compile the table.
            //

            if (ContextBulkCreateFlags.Compile) {

                Result = Table->Vtbl->Compile(Table,
                                              &TableCompileFlags,
                                              CpuArchId);

                if (FAILED(Result)) {
                    PH_ERROR(PerfectHashTableCompile, Result);
                    goto ReleaseTable;
                }
            }
        }

        CleanupResult = PerfectHashContextCommitCreateResult(
            &CreateOutput,
            Context,
            &KeysPathString,
            Table,
            TRUE
        );
        if (FAILED(CleanupResult)) {
            Result = CleanupResult;
            Terminate = TRUE;
        }

    ReleaseTable:

        //
        // Release the table.
        //

        ReferenceCount = Table->Vtbl->Release(Table);
        Table = NULL;

        if (ReferenceCount != 0) {
            PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
        }

        //
        // Intentional follow-on to ReleaseKeys.
        //

    ReleaseKeys:

        if (Result != S_OK && Result != PH_E_CTRL_C_PRESSED) {
            PCHAR Start;
            PCHAR Output = Diagnostic;
            PCHAR Limit = Diagnostic + sizeof(Diagnostic) - 1;

            //
            // Informational outcomes such as an attempt limit can produce
            // a nonzero batch exit without a hard failure. Distinguish
            // them from errors. Fixed-attempt completion is already S_OK.
            //

            if (SUCCEEDED(Result)) {
                OUTPUT_RAW("Informational result 0x");
                OUTPUT_HEX_RAW((ULONG)Result);
                OUTPUT_RAW(" for ");
            }

            //
            // If the full UTF-8 path will not fit, identify the file
            // within this directory by name.
            //

            Start = Output;
            Output = AppendBulkKeysPath(KeysPathString.Buffer, Start, Limit);
            if (Output == Start) {
                Output = AppendBulkKeysPath(Source, Start, Limit);
            }
            if (Output != Start) {
                OUTPUT_CHR('\n');
                WriteFile(GetStdHandle(STD_ERROR_HANDLE),
                          Diagnostic,
                          (ULONG)(Output - Diagnostic),
                          &BytesWritten,
                          NULL);
            }
        }

        RELEASE(Keys);

        //
        // Keep the first hard failure, or the first informational outcome
        // if every input completed without a hard failure.
        //

        if (BatchResult == S_OK || (SUCCEEDED(BatchResult) && FAILED(Result))) {
            BatchResult = Result;
        }

    NextFile:

        if (Terminate || CtrlCPressed) {
            break;
        }

        if (TextKeys) {
            if (++TextIndex == NumberOfKeysFiles) {
                break;
            }
        } else if (!FindNextFileW(FindHandle, &FindData)) {
            if (GetLastError() != ERROR_NO_MORE_FILES) {
                SYS_ERROR(FindNextFileW);
                if (SUCCEEDED(BatchResult)) {
                    BatchResult = PH_E_SYSTEM_CALL_FAILED;
                }
            }
            break;
        }

    } while (TRUE);

    //
    // Bulk create complete!
    //

    NEWLINE();

    if (SUCCEEDED(BatchResult) && CtrlCPressed) {
        Result = PH_E_CTRL_C_PRESSED;
    } else {
        Result = BatchResult;
    }
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    //
    // Release any references we still hold.
    //

    RELEASE(Keys);
    RELEASE(Table);

    if (TextNames) {
        Allocator->Vtbl->FreePointer(Allocator, PPV(&TextNames));
    }

#ifdef PH_LINUX
    if (Bounds && munmap(Bounds, BoundsSize) && SUCCEEDED(Result)) {
        Result = PH_E_SYSTEM_CALL_FAILED;
    }
#endif

    if (BaseBuffer) {
        ASSERT(BufferSize != 0);
        CleanupResult = Rtl->Vtbl->DestroyBuffer(Rtl,
                                                 ProcessHandle,
                                                 &BaseBuffer,
                                                 BufferSize);
        if (FAILED(CleanupResult)) {
            SYS_ERROR(VirtualFree);
            if (Result == S_OK) {
                Result = PH_E_SYSTEM_CALL_FAILED;
            }
        }
        BaseBuffer = NULL;
    }

    if (FindHandle) {
        if (!FindClose(FindHandle)) {
            SYS_ERROR(FindClose);
            if (Result == S_OK) {
                Result = PH_E_SYSTEM_CALL_FAILED;
            }
        }
        FindHandle = NULL;
    }

    ClearContextBulkCreate(Context);

    CleanupResult = CloseTelemetryJson(&CreateOutput.Json,
                                       FAILED(Result) || CtrlCPressed);
    if (FAILED(CleanupResult) && SUCCEEDED(Result)) {
        Result = CleanupResult;
    }

    ReleaseSRWLockShared(&Context->CommandLineLock);

    return Result;
}

//
// Helper macros for argument extraction.
//

#define GET_LENGTH(Name) ((USHORT)wcslen(Name->Buffer) * (USHORT)sizeof(WCHAR))
#define GET_MAX_LENGTH(Name) Name->Length + sizeof(WCHAR)

#define VALIDATE_ID(Name, Upper)                                       \
    if (FAILED(Rtl->RtlUnicodeStringToInteger(String,                  \
                                              10,                      \
                                              (PULONG)Name##Id))) {    \
        return PH_E_INVALID_##Upper##_ID;                              \
    } else if (*Name##Id == 0) {                                       \
        Result = PerfectHashLookupIdForName(Rtl,                       \
                                            PerfectHash##Name##EnumId, \
                                            String,                    \
                                            (PULONG)Name##Id);         \
        if (FAILED(Result)) {                                          \
            return PH_E_INVALID_##Upper##_ID;                          \
        }                                                              \
    }                                                                  \
    if (!IsValidPerfectHash##Name##Id(*Name##Id)) {                    \
        return PH_E_INVALID_##Upper##_ID;                              \
    }

#define EXTRACT_ID(Name, Upper)                     \
    CurrentArg++;                                   \
    String->Buffer = *ArgW++;                       \
    String->Length = GET_LENGTH(String);            \
    String->MaximumLength = GET_MAX_LENGTH(String); \
    VALIDATE_ID(Name, Upper)

PERFECT_HASH_CONTEXT_EXTRACT_BULK_CREATE_ARGS_FROM_ARGVW
    PerfectHashContextExtractBulkCreateArgsFromArgvW;

_Use_decl_annotations_
HRESULT
PerfectHashContextExtractBulkCreateArgsFromArgvW(
    PPERFECT_HASH_CONTEXT Context,
    ULONG NumberOfArguments,
    LPWSTR *ArgvW,
    LPWSTR CommandLineW,
    PUNICODE_STRING KeysDirectory,
    PUNICODE_STRING BaseOutputDirectory,
    PPERFECT_HASH_ALGORITHM_ID AlgorithmId,
    PPERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    PPERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    PULONG MaximumConcurrency,
    PPERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS ContextBulkCreateFlags,
    PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags,
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    )
/*++

Routine Description:

    Extracts arguments for the bulk-create functionality from an argument vector
    array, typically obtained from a commandline invocation.

Arguments:

    Context - Supplies a pointer to the PERFECT_HASH_CONTEXT instance
        for which the arguments are to be extracted.

    NumberOfArguments - Supplies the number of elements in the ArgvW array.

    ArgvW - Supplies a pointer to an array of wide C string arguments.

    CommandLineW - Supplies a pointer to the original command line used to
        construct the ArgvW array above. Telemetry and generated source
        include this text without checking it against ArgvW.

    KeysDirectory - Supplies a pointer to a UNICODE_STRING structure that
        will be filled out with the keys directory.

    BaseOutputDirectory - Supplies a pointer to a UNICODE_STRING structure that
        will be filled out with the output directory.

    AlgorithmId - Supplies the address of a variable that will receive the
        algorithm ID.

    HashFunctionId - Supplies the address of a variable that will receive the
        hash function ID.

    MaskFunctionId - Supplies the address of a variable that will receive the
        mask function ID.

    MaximumConcurrency - Supplies the address of a variable that will receive
        the maximum concurrency.

    ContextBulkCreateFlags - Supplies the address of a variable that will
        receive the bulk-create flags.

    KeysLoadFlags - Supplies the address of a variable that will receive
        the keys load flags.

    TableCreateFlags - Supplies the address of a variable that will receive
        the table create flags.

    TableLoadFlags - Supplies the address of a variable that will receive the
        the load table flags.

    TableCompileFlags - Supplies the address of a variable that will receive
        the table compile flags.

    TableCreateParameters - Supplies the address of a variable that will receive
        a pointer to a table create parameters structure.

Return Value:

    S_OK - Arguments extracted successfully.

    E_POINTER - One or more mandatory parameters were NULL pointers.

    E_INVALIDARG - An argument was missing or too long.

    PH_E_CONTEXT_BULK_CREATE_INVALID_NUM_ARGS - Invalid number of arguments.

    PH_E_INVALID_ALGORITHM_ID - Invalid algorithm ID.

    PH_E_INVALID_HASH_FUNCTION_ID - Invalid hash function ID.

    PH_E_INVALID_MASK_FUNCTION_ID - Invalid mask function ID.

    PH_E_INVALID_MAXIMUM_CONCURRENCY - Invalid maximum concurrency.

--*/
{
    PRTL Rtl;
    LPWSTR *ArgW;
    LPWSTR Arg;
    HRESULT Result = S_OK;
    HRESULT CleanupResult;
    ULONG CurrentArg = 1;
    PALLOCATOR Allocator;
    UNICODE_STRING Temp;
    PUNICODE_STRING String;
    BOOLEAN InvalidPrefix;
    BOOLEAN ValidNumberOfArguments;

    String = &Temp;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Context)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(ArgvW)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(CommandLineW)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(KeysDirectory)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(BaseOutputDirectory)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(AlgorithmId)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(HashFunctionId)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(MaskFunctionId)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(MaximumConcurrency)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(ContextBulkCreateFlags)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(KeysLoadFlags)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(TableCreateFlags)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(TableCompileFlags)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(TableCreateParameters)) {
        return E_POINTER;
    }

    ValidNumberOfArguments = (
        NumberOfArguments >= 7
    );

    if (!ValidNumberOfArguments) {
        return PH_E_CONTEXT_BULK_CREATE_INVALID_NUM_ARGS;
    }

    if (!PhCreateArgumentsFit(NumberOfArguments, ArgvW)) {
        return E_INVALIDARG;
    }

    //
    // Argument validation complete, continue.
    //

    ArgW = &ArgvW[1];
    Rtl = Context->Rtl;
    Allocator = Context->Allocator;

    //
    // The first six arguments (keys directory, base output directory, algo ID,
    // hash function ID, mask function ID and maximum concurrency) are special
    // in that they're mandatory and expected to appear sequentially, prior to
    // any additional arguments (i.e. table create parameters) appearing.
    //

    //
    // Extract keys directory.
    //

    CurrentArg++;
    KeysDirectory->Buffer = *ArgW++;
    KeysDirectory->Length = GET_LENGTH(KeysDirectory);
    KeysDirectory->MaximumLength = GET_MAX_LENGTH(KeysDirectory);

    //
    // Extract base output directory.
    //

    CurrentArg++;
    BaseOutputDirectory->Buffer = *ArgW++;
    BaseOutputDirectory->Length = GET_LENGTH(BaseOutputDirectory);
    BaseOutputDirectory->MaximumLength = GET_MAX_LENGTH(BaseOutputDirectory);

    //
    // Originally, the numerical value for algo, hash function and masking type
    // was required.  We've since relaxed that to support both the numerical
    // value (i.e. for hash function, you can supply either 1 or MultiplyShiftR).
    // Extract these values now.
    //

    EXTRACT_ID(Algorithm, ALGORITHM);
    EXTRACT_ID(HashFunction, HASH_FUNCTION);
    EXTRACT_ID(MaskFunction, MASK_FUNCTION);

    //
    // Extract maximum concurrency.
    //

    CurrentArg++;
    String->Buffer = *ArgW++;
    String->Length = GET_LENGTH(String);
    String->MaximumLength = GET_MAX_LENGTH(String);

    if (FAILED(Rtl->RtlUnicodeStringToInteger(String,
                                              10,
                                              MaximumConcurrency))) {
        return PH_E_INVALID_MAXIMUM_CONCURRENCY;
    }

    //
    // Zero all flags (except for table create flags, as these may have
    // default values) and table create parameters.
    //

    KeysLoadFlags->AsULong = 0;
    TableCompileFlags->AsULong = 0;
    ContextBulkCreateFlags->AsULong = 0;

    for (; CurrentArg < NumberOfArguments; CurrentArg++, ArgW++) {

        String->Buffer = Arg = *ArgW;
        String->Length = GET_LENGTH(String);
        String->MaximumLength = GET_MAX_LENGTH(String);

        //
        // If the argument doesn't start with two dashes, report it.
        //

        InvalidPrefix = (
            (String->Length <= 2 * sizeof(WCHAR)) ||
            (!(*Arg++ == L'-' && *Arg++ == L'-'))
        );

        if (InvalidPrefix) {
            goto InvalidArg;
        }

        //
        // Advance the buffer past the two dashes and update lengths
        // accordingly.
        //

        String->Buffer += 2;
        String->Length -= (sizeof(WCHAR) * 2);
        String->MaximumLength -= (sizeof(WCHAR) * 2);

        //
        // Try each argument extraction routine for this argument; if it
        // indicates an error, report it and break out of the loop.  If it
        // indicates it successfully extracted the argument (Result == S_OK),
        // continue onto the next argument.  Otherwise, verify it indicates
        // that no argument was extracted (S_FALSE), then try the next routine.
        //

#define TRY_EXTRACT_ARG(Name)                                                 \
    Result = TryExtractArg##Name##Flags(Rtl, Allocator, String, Name##Flags); \
    if (FAILED(Result)) {                                                     \
        PH_ERROR(ExtractBulkCreateArgs_TryExtractArg##Name##Flags, Result);   \
        break;                                                                \
    } else if (Result == S_OK) {                                              \
        continue;                                                             \
    } else {                                                                  \
        ASSERT(Result == S_FALSE);                                            \
    }

        TRY_EXTRACT_ARG(ContextBulkCreate);
        TRY_EXTRACT_ARG(KeysLoad);
        TRY_EXTRACT_ARG(TableCreate);
        TRY_EXTRACT_ARG(TableCompile);

        //
        // If we get here, none of the previous extraction routines claimed the
        // argument, so, provide the table create parameters extraction routine
        // an opportunity to run.
        //

        Result = TryExtractArgTableCreateParameters(Rtl,
                                                    String,
                                                    TableCreateParameters);

        if (FAILED(Result)) {
            PH_ERROR(ExtractBulkCreateArgs_TryExtractTableCreateParams, Result);
            break;
        }

        if (Result == S_OK) {
            continue;
        }

        if (Result == PH_E_COMMANDLINE_ARG_MISSING_VALUE) {
            PH_MESSAGE_ARGS(Result, String);
            break;
        }

        if (FAILED(Result)) {
            PH_ERROR(ExtractBulkCreateArgs_TryExtractTableCreateParams, Result);
            break;
        }

        ASSERT(Result == S_FALSE);

InvalidArg:

        //
        // If we get here, we don't recognize the argument.
        //


        Result = PH_E_INVALID_COMMANDLINE_ARG;
        PH_MESSAGE_ARGS(Result, String);
        break;
    }

    if (SUCCEEDED(Result)) {
        CleanupResult = PerfectHashContextSaveCommandLine(Context,
                                                          CommandLineW);
        if (SUCCEEDED(CleanupResult)) {
            CleanupResult = PerfectHashContextSaveKeysSubsetPath(
                Context,
                NumberOfArguments,
                ArgvW
            );
        }
        if (FAILED(CleanupResult)) {
            Result = CleanupResult;
        }
    }

    //
    // If we failed, clean up the table create parameters.  If that fails,
    // report the error, then replace our return value error code with that
    // error code.
    //

    if (FAILED(Result)) {
        CleanupResult = CleanupTableCreateParameters(TableCreateParameters);
        if (FAILED(CleanupResult)) {
            PH_ERROR(CleanupTableCreateParameters, CleanupResult);
            Result = CleanupResult;
        }
    }

    return Result;
}

PERFECT_HASH_CONTEXT_BULK_CREATE_ARGVW PerfectHashContextBulkCreateArgvW;

_Use_decl_annotations_
HRESULT
PerfectHashContextBulkCreateArgvW(
    PPERFECT_HASH_CONTEXT Context,
    ULONG NumberOfArguments,
    LPWSTR *ArgvW,
    LPWSTR CommandLineW
    )
/*++

Routine Description:

    Extracts arguments for the bulk-create functionality from an argument vector
    array and then invokes the context bulk-create functionality.

Arguments:

    Context - Supplies a pointer to the PERFECT_HASH_CONTEXT instance
        for which the arguments are to be extracted.

    NumberOfArguments - Supplies the number of elements in the ArgvW array.

    ArgvW - Supplies a pointer to an array of wide C string arguments.

    CommandLineW - Supplies a pointer to the original command line used to
        construct the ArgvW array above. Telemetry and generated source
        include this text without checking it against ArgvW.

Return Value:

    S_OK - Arguments extracted successfully.

    E_POINTER - One or more mandatory parameters were NULL pointers.

    PH_E_CONTEXT_BULK_CREATE_INVALID_NUM_ARGS - Invalid number of arguments.

    PH_E_INVALID_ALGORITHM_ID - Invalid algorithm ID.

    PH_E_INVALID_HASH_FUNCTION_ID - Invalid hash function ID.

    PH_E_INVALID_MASK_FUNCTION_ID - Invalid mask function ID.

    PH_E_INVALID_MAXIMUM_CONCURRENCY - Invalid maximum concurrency.

    PH_E_INVALID_CONTEXT_BULK_CREATE_FLAGS - Invalid bulk create flags.

    PH_E_INVALID_KEYS_LOAD_FLAGS - Invalid keys load flags.

    PH_E_INVALID_TABLE_LOAD_FLAGS - Invalid table load flags.

    PH_E_INVALID_TABLE_COMPILE_FLAGS - Invalid table compile flags.

--*/
{
    HRESULT Result;
    HRESULT CleanupResult;
    UNICODE_STRING KeysDirectory = { 0 };
    UNICODE_STRING BaseOutputDirectory = { 0 };
    PERFECT_HASH_ALGORITHM_ID AlgorithmId = 0;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId = 0;
    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId = 0;
    ULONG MaximumConcurrency = 0;
    PERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS ContextBulkCreateFlags = { 0 };
    PERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags = { 0 };
    PERFECT_HASH_TABLE_COMPILE_FLAGS TableCompileFlags = { 0 };
    PPERFECT_HASH_CONTEXT_EXTRACT_BULK_CREATE_ARGS_FROM_ARGVW
        ExtractBulkCreateArgs;
    PERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters = { 0 };

    Result = LoadDefaultTableCreateFlags(&TableCreateFlags);
    if (FAILED(Result)) {
        return Result;
    }

    TableCreateParameters.SizeOfStruct = sizeof(TableCreateParameters);
    TableCreateParameters.Allocator = Context->Allocator;

    ExtractBulkCreateArgs = Context->Vtbl->ExtractBulkCreateArgsFromArgvW;
    Result = ExtractBulkCreateArgs(Context,
                                   NumberOfArguments,
                                   ArgvW,
                                   CommandLineW,
                                   &KeysDirectory,
                                   &BaseOutputDirectory,
                                   &AlgorithmId,
                                   &HashFunctionId,
                                   &MaskFunctionId,
                                   &MaximumConcurrency,
                                   &ContextBulkCreateFlags,
                                   &KeysLoadFlags,
                                   &TableCreateFlags,
                                   &TableCompileFlags,
                                   &TableCreateParameters);

    if (FAILED(Result)) {
        return Result;
    }

#ifdef PH_WINDOWS
    Result = PerfectHashContextInitializeFunctionHookCallbackDll(
        Context,
        &TableCreateFlags,
        &TableCreateParameters
    );

    if (FAILED(Result)) {
        PH_ERROR(
            PerfectHashContextTableCreateArgvW_InitFunctionHookCallbackDll,
            Result
        );
        goto Cleanup;
    }
#endif


    if (MaximumConcurrency > 0) {
        Result = Context->Vtbl->SetMaximumConcurrency(Context,
                                                      MaximumConcurrency);
        if (FAILED(Result)) {
            Result = PH_E_SET_MAXIMUM_CONCURRENCY_FAILED;
            PH_ERROR(PerfectHashContextBulkCreateArgvW, Result);
            goto Cleanup;
        }
    }

    PerfectHashContextApplyThreadpoolPriorities(Context,
                                                &TableCreateParameters);

    Result = PerfectHashContextInitializeRng(Context,
                                             &TableCreateFlags,
                                             &TableCreateParameters);
    if (FAILED(Result)) {
        PH_ERROR(PerfectHashContextBulkCreateArgvW_InitRng, Result);
        goto Cleanup;
    }

    Result = Context->Vtbl->BulkCreate(Context,
                                       &KeysDirectory,
                                       &BaseOutputDirectory,
                                       AlgorithmId,
                                       HashFunctionId,
                                       MaskFunctionId,
                                       &ContextBulkCreateFlags,
                                       &KeysLoadFlags,
                                       &TableCreateFlags,
                                       &TableCompileFlags,
                                       &TableCreateParameters);

    if (FAILED(Result)) {

        //
        // There's is nothing we can do here.  We don't PH_ERROR() the return
        // code as BulkCreate() will have done that multiple times each time
        // the error bubbled back up the stack.
        //

        NOTHING;
    }

Cleanup:
#ifdef PH_WINDOWS
    //
    // The hook path borrows a string descriptor from the parameter array.
    //
    Context->CallbackDllPath = NULL;
#endif
    PerfectHashContextClearCommandLine(Context);
    CleanupResult = CleanupTableCreateParameters(&TableCreateParameters);
    if (FAILED(CleanupResult)) {
        PH_ERROR(BulkCreateArgvW_CleanupTableCreateParams, CleanupResult);
        Result = CleanupResult;
    }

    return Result;
}

#ifndef PH_WINDOWS
PERFECT_HASH_CONTEXT_BULK_CREATE_ARGVA PerfectHashContextBulkCreateArgvA;

_Use_decl_annotations_
HRESULT
PerfectHashContextBulkCreateArgvA(
    PPERFECT_HASH_CONTEXT Context,
    ULONG NumberOfArguments,
    LPSTR *ArgvA
    )
/*++

Routine Description:

    This is a helper routine that converts the argument array into a wide
    version, and then calls PerfectHashContextBulkCreateArgvW().

Arguments:

    Context - Supplies a pointer to the PERFECT_HASH_CONTEXT instance
        for which the arguments are to be extracted.

    NumberOfArguments - Supplies the number of elements in the ArgvA array.

    ArgvA - Supplies a pointer to an array of C string arguments.

Return Value:

    S_OK or an appropriate error code.

--*/
{
    PWSTR *ArgvW;
    PWSTR CommandLineW;
    HRESULT Result;

    CommandLineW = CommandLineArgvAToStringW(NumberOfArguments, ArgvA);
    if (!CommandLineW) {
        return E_OUTOFMEMORY;
    }

    ArgvW = CommandLineArgvAToArgvW(NumberOfArguments, ArgvA);
    if (!ArgvW) {
        FREE_PTR(&CommandLineW);
        return E_OUTOFMEMORY;
    }

    Result = PerfectHashContextBulkCreateArgvW(Context,
                                                NumberOfArguments,
                                                ArgvW,
                                                CommandLineW);

    FREE_PTR(&ArgvW);
    FREE_PTR(&CommandLineW);

    return Result;
}
#endif // PH_WINDOWS
#endif // PH_ONLINE_ONLY

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

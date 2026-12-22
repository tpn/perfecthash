/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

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

#include "BulkCreateCsv.h"
#include "BulkCreateBestCsv.h"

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

#define PH_ERROR_EX(Name, Result, ...) \
    PH_ERROR(Name, Result)

#define PH_KEYS_ERROR(Name, Result) \
    PH_ERROR(Name, Result)

#define PH_TABLE_ERROR(Name, Result) \
    PH_ERROR(Name, Result)

//
// Forward decls.
//

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PREPARE_BULK_CREATE_CSV_FILE)(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG NumberOfKeysFiles,
    _In_ LONGLONG RowSize,
    _In_ BOOLEAN FindBestGraph
    );
typedef PREPARE_BULK_CREATE_CSV_FILE *PPREPARE_BULK_CREATE_CSV_FILE;
extern PREPARE_BULK_CREATE_CSV_FILE PrepareBulkCreateCsvFile;

//
// Both scans must use the same selection, including on Windows where a
// wildcard can match a short alias for a file with a different extension.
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
// Match the uppercase C prefix produced by PerfectHashPathCreate. This
// also protects case-insensitive destinations when the inputs are on a
// different filesystem.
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
// Windows supplies UTF-16 names. The POSIX compatibility layer widens
// the original filename bytes individually, so narrow them back.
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
    if (wcslen(Path) <= (SIZE_T)(Limit - Output)) {
        OUTPUT_WSTR_FAST(Path);
    }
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
    USHORT Length;
    USHORT BaseLength;
    USHORT NumberOfPages;
    ULONG ReferenceCount;
    ULONG NumberOfKeysFiles = 0;
    ULONG TextIndex = 0;
    PWSTR *TextNames = NULL;
    SIZE_T TextBytes = 0;
    BOOLEAN TextKeys;
    BOOLEAN Silent;
    BOOLEAN Terminate;
    BOOLEAN FindBestGraph;
    BOOLEAN MonitorLowMemory;
    HRESULT Result;
    HRESULT CleanupResult;
    HRESULT BatchResult = S_OK;
    HRESULT TableCreateResult;
    PCHAR Buffer;
    PCHAR BaseBuffer = NULL;
    PCHAR RowBuffer = NULL;
    PALLOCATOR Allocator;
    PVOID KeysBaseAddress;
    ULARGE_INTEGER NumberOfKeys;
    HANDLE FindHandle = NULL;
    HANDLE OutputHandle = NULL;
    HANDLE ProcessHandle = NULL;
    ULONG KeySizeInBytes;
    ULONGLONG BufferSize = 0;
    ULONGLONG RowBufferSize = 0;
    LONGLONG CsvRowSize = 0;
    LONG_INTEGER AllocSize;
    ULONG BytesWritten = 0;
    WIN32_FIND_DATAW FindData;
    UNICODE_STRING WildcardPath;
    UNICODE_STRING KeysPathString;
    LARGE_INTEGER CompletedCsvEndOfFile = { 0 };
    PLARGE_INTEGER EndOfFile;
    PPERFECT_HASH_KEYS Keys = NULL;
    PPERFECT_HASH_TABLE Table = NULL;
    PPERFECT_HASH_FILE CsvFile = NULL;
    PPERFECT_HASH_FILE TableFile = NULL;
    PPERFECT_HASH_PATH TablePath = NULL;
    PPERFECT_HASH_DIRECTORY BaseOutputDir = NULL;
    PERFECT_HASH_KEYS_FLAGS KeysFlags;
    PERFECT_HASH_KEYS_BITMAP KeysBitmap;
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
    ASSIGNED_MEMORY_COVERAGE EmptyCoverage;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    BOOLEAN UnknownTableCreateResult = FALSE;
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
    } else if (!IsValidMinimumDirectoryUnicodeString(KeysDirectory)) {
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
    Silent = (TableCreateFlags.Silent != FALSE);
    FindBestGraph = (TableCreateFlags.FindBestGraph != FALSE);
    ZeroStruct(EmptyCoverage);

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

    Buffer = BaseBuffer;

    //
    // Create a "row buffer" we can use for the CSV file.
    //

    if (FindBestGraph) {
        NumberOfPages = BULK_CREATE_BEST_CSV_ROW_BUFFER_NUMBER_OF_PAGES;
    } else {
        NumberOfPages = BULK_CREATE_CSV_ROW_BUFFER_NUMBER_OF_PAGES;

    }

    Result = Rtl->Vtbl->CreateBuffer(Rtl,
                                     &ProcessHandle,
                                     NumberOfPages,
                                     NULL,
                                     &RowBufferSize,
                                     &RowBuffer);

    if (FAILED(Result)) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    SetContextBulkCreate(Context);

    Context->RowBuffer = Context->BaseRowBuffer = RowBuffer;
    Context->RowBufferSize = RowBufferSize;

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
    // Calculate the size required for a new concatenated wide string buffer
    // that combines the keys directory with the selected wildcard.  The
    // `sizeof(WCHAR) * 2` accounts for the joining slash and trailing NULL.
    //

    AllocSize.LongPart = KeysDirectory->Length;
    AllocSize.LongPart += Suffix->Length + (sizeof(WCHAR) * 2);

    //
    // Sanity check we haven't overflowed.
    //

    if (AllocSize.HighPart) {
        Result = PH_E_STRING_BUFFER_OVERFLOW;
        PH_ERROR(PerfectHashContextBulkCreate_AllocSize, Result);
        goto Error;
    }


    WildcardPath.Buffer = (PWSTR)Buffer;

    if (!WildcardPath.Buffer) {
        goto Error;
    }

    //
    // Copy incoming keys directory name.
    //

    Length = KeysDirectory->Length;
    CopyInline(WildcardPath.Buffer,
               KeysDirectory->Buffer,
               Length);

    //
    // Advance our Dest pointer to the end of the directory name, write a
    // slash, then copy the suffix over.
    //

    Dest = (PWSTR)RtlOffsetToPointer(WildcardPath.Buffer, Length);
    *Dest++ = PATHSEP;
    CopyInline(Dest, Suffix->Buffer, Suffix->Length);

    //
    // Wire up the search path length and maximum length variables.
    // The max length will be our AllocSize, length will be this value
    // minus sizeof(*Dest) to account for the trailing NULL.
    //

    WildcardPath.MaximumLength = AllocSize.LowPart;
    WildcardPath.Length = AllocSize.LowPart - sizeof(*Dest);
    ASSERT(RTL_LAST_CHAR(&WildcardPath) == L'\0');

    //
    // Advance the buffer past this string allocation, up to the next 16-byte
    // boundary.
    //

    Buffer = (PSTR)(
        RtlOffsetToPointer(
            Buffer,
            ALIGN_UP(WildcardPath.MaximumLength, 16)
        )
    );

    //
    // Count matching keys files before creating the CSV to reserve space
    // for one row per file. Include space for each text name and pointer.
    //

    FindHandle = FindFirstFileW(WildcardPath.Buffer, &FindData);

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
            TableCreateFlags.DisableCsvOutputFile ||
            TableCreateFlags.OmitCsvRowIfTableCreateFailed ||
            TableCreateFlags.OmitCsvRowIfTableCreateSucceeded ||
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

    FindHandle = FindFirstFileW(WildcardPath.Buffer, &FindData);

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
    // before creating any CSV or table files.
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
                PCHAR Output = RowBuffer;
                PCHAR Limit = Output + RowBufferSize - 1;

                OUTPUT_RAW("Conflicting text keys files: ");
                Output = AppendBulkKeysPath(TextNames[Index - 1],
                                            Output,
                                            Limit - 5);
                OUTPUT_RAW(" and ");
                Output = AppendBulkKeysPath(TextNames[Index], Output, Limit);
                OUTPUT_CHR('\n');
                WriteFile(GetStdHandle(STD_ERROR_HANDLE),
                          RowBuffer,
                          (ULONG)(Output - RowBuffer),
                          &BytesWritten,
                          NULL);
                Result = PH_E_DUPLICATE_DETECTED;
                goto Error;
            }
        }
    }

    //
    // Now that we know how many inputs to expect in the target directory,
    // ignoring the unlikely case where keys are being added/deleted from the
    // directory whilst this routine is running, we can prepare our .csv file,
    // if applicable.
    //

    if (TableCreateFlags.DisableCsvOutputFile == FALSE) {

        ULONG ParamIndex;
        PPERFECT_HASH_TABLE_CREATE_PARAMETER Param;

        //
        // Budget the fixed columns in bytes, independent of host page
        // size. Allow 20 per integer and 350 per fixed-point double.
        // The standard row has at most 129 integers and 10 doubles.
        // The best row has 1,539 integers plus up to 42 doubles. Leave
        // room for separators, hex, bitmaps, names and timestamps.
        //

        CsvRowSize = FindBestGraph ? 52 * 1024 : 8 * 1024;

        //
        // Count variable strings separately even when they also appear
        // in CommandLineW. The writers emit one byte per WCHAR. Allow
        // for the keys filename in both the basename and full path.
        //

        CsvRowSize += 2 * MAX_PATH + 1;
        CsvRowSize += KeysDirectory->Length / sizeof(WCHAR);
        if (Context->CommandLineW) {
            CsvRowSize += (LONGLONG)wcslen(Context->CommandLineW);
        }
        if (TableCreateParameters && TableCreateParameters->Params) {
            Param = TableCreateParameters->Params;
            for (ParamIndex = 0;
                 ParamIndex < TableCreateParameters->NumberOfElements;
                 ParamIndex++, Param++) {
                if (Param->Id == TableCreateParameterRemarkId) {
                    CsvRowSize += Param->AsUnicodeString.Length / sizeof(WCHAR);
                } else if (IsSeedMaskCountParameter(Param->Id)) {
                    CsvRowSize += Param->AsSeedMaskCounts.CountsString.Length /
                                  sizeof(WCHAR);
                }
            }
        }

        Result = PrepareBulkCreateCsvFile(Context,
                                          NumberOfKeysFiles,
                                          CsvRowSize,
                                          FindBestGraph);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashContextBulkCreate_PrepareCsvFile, Result);
            goto Error;
        }
        CsvFile = Context->BulkCreateCsvFile;
    }

    //
    // Initialize the fully-qualified keys path.
    //

    KeysPathString.Buffer = (PWSTR)Buffer;
    CopyInline(KeysPathString.Buffer, KeysDirectory->Buffer, Length);

    //
    // Advance our Dest pointer to the end of the directory name, then write
    // a slash.
    //

    Dest = (PWSTR)RtlOffsetToPointer(KeysPathString.Buffer, Length);
    *Dest++ = PATHSEP;

    //
    // Update the length to account for the slash we just wrote, then make a
    // copy of it in the variable BaseLength.
    //

    Length += sizeof(*Dest);
    BaseLength = Length;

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
    ZeroStruct(KeysBitmap);

    Table = NULL;
    KeysBaseAddress = NULL;
    NumberOfKeys.QuadPart = 0;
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
        // Copy the filename over to the fully-qualified keys path.
        //

        Dest = (PWSTR)RtlOffsetToPointer(KeysPathString.Buffer, BaseLength);
        Source = TextKeys ? TextNames[TextIndex] : FindData.cFileName;

        while (*Source) {
            *Dest++ = *Source++;
        }
        *Dest = L'\0';

        Length = (USHORT)RtlPointerToOffset(KeysPathString.Buffer, Dest);
        KeysPathString.Length = Length;
        KeysPathString.MaximumLength = Length + sizeof(*Dest);
        ASSERT(RTL_LAST_CHAR(&KeysPathString) == L'\0');
        ASSERT(&RTL_LAST_CHAR(&KeysPathString) == Dest);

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
            PCHAR Output = RowBuffer;

            //
            // Reuse the idle CSV buffer to report the failing path without
            // writing raw wide characters to a byte stream.
            //

            PH_KEYS_ERROR(PerfectHashKeysLoad, Result);
            Output = AppendBulkKeysPath(KeysPathString.Buffer,
                                        Output,
                                        Output + RowBufferSize - 1);
            if (Output != RowBuffer) {
                OUTPUT_CHR('\n');
                WriteFile(GetStdHandle(STD_ERROR_HANDLE),
                          RowBuffer,
                          (ULONG)(Output - RowBuffer),
                          &BytesWritten,
                          NULL);
            }
            Terminate = TRUE;
            goto ReleaseKeys;
        }

        Result = Keys->Vtbl->GetFlags(Keys,
                                      sizeof(KeysFlags),
                                      &KeysFlags);

        if (FAILED(Result)) {
            PH_KEYS_ERROR(PerfectHashKeysGetFlags, Result);
            Terminate = TRUE;
            goto ReleaseKeys;
        }

        Result = Keys->Vtbl->GetAddress(Keys,
                                        &KeysBaseAddress,
                                        &NumberOfKeys);

        if (FAILED(Result)) {
            PH_KEYS_ERROR(PerfectHashKeysGetAddress, Result);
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

        TableCreateResult = Result;

        if (FAILED(Result)) {
            PH_KEYS_ERROR(PerfectHashTableCreate, Result);
            goto ReleaseTable;
        }

        PRINT_CHAR_FOR_TABLE_CREATE_RESULT(Result);

        if (Result != S_OK) {

            Coverage = &EmptyCoverage;
            if (Result == PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION &&
                Context->State.FixedAttemptsReached) {
                Result = S_OK;
            }

        } else {

            CHECK_CTRL_C();
            Coverage = Table->Coverage;

            //
            // Test the table, if applicable.
            //

            if (!ContextBulkCreateFlags.SkipTestAfterCreate) {

                Result = Table->Vtbl->Test(Table, Keys, FALSE);

                if (FAILED(Result)) {
                    PH_TABLE_ERROR(PerfectHashTableTest, Result);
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
                    PH_TABLE_ERROR(PerfectHashTableCompile, Result);
                    goto ReleaseTable;
                }
            }

            CHECK_CTRL_C();

        }

        //
        // Write the .csv row if applicable.
        //

        if (TableCreateFlags.DisableCsvOutputFile != FALSE) {
            goto ReleaseTable;
        }

        if (SkipWritingCsvRow(TableCreateFlags, TableCreateResult)) {
            goto ReleaseTable;
        }

        _Analysis_assume_(CsvFile != NULL);

        //
        // Leave completed rows intact if the directory grew between
        // the initial count and enumeration.
        //

        if (CsvFile->FileInfo.EndOfFile.QuadPart -
            CsvFile->NumberOfBytesWritten.QuadPart < CsvRowSize) {
            Result = PH_E_STRING_BUFFER_OVERFLOW;
            Terminate = TRUE;
            goto ReleaseTable;
        }

        //
        // N.B. The SAL annotations are required to suppress the concurrency
        //      warnings for accessing various best graph members outside of
        //      the critical section (e.g. Context->NewBestGraphCount,
        //      Context->EqualBestGraphCount, etc).
        //

        _No_competing_thread_begin_
        if (FindBestGraph) {
            WRITE_BULK_CREATE_BEST_CSV_ROW();
        } else {
            WRITE_BULK_CREATE_CSV_ROW();
        }
        _No_competing_thread_end_
        CompletedCsvEndOfFile = CsvFile->NumberOfBytesWritten;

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
        // Release the table path and file.
        //

        RELEASE(TablePath);
        RELEASE(TableFile);

        //
        // Intentional follow-on to ReleaseKeys.
        //

    ReleaseKeys:

        RELEASE(Keys);
        // Keep the first hard failure, or the first informational outcome if
        // every input completed without a hard failure.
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

    // A signal can stop the batch after Create returned a timeout. Keep
    // the completed input's outcome, just as single-table creation does.
    if (Result == S_OK && SUCCEEDED(BatchResult) && CtrlCPressed) {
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
    RELEASE(TablePath);
    RELEASE(TableFile);

    if (TextNames) {
        Allocator->Vtbl->FreePointer(Allocator, PPV(&TextNames));
    }

#ifdef PH_LINUX
    if (Bounds && munmap(Bounds, BoundsSize) && SUCCEEDED(Result)) {
        Result = PH_E_SYSTEM_CALL_FAILED;
    }
#endif

    if (RowBuffer) {
        ASSERT(Context->RowBuffer);
        CleanupResult = Rtl->Vtbl->DestroyBuffer(Rtl,
                                                 ProcessHandle,
                                                 &RowBuffer,
                                                 RowBufferSize);
        if (FAILED(CleanupResult)) {
            SYS_ERROR(VirtualFree);
            if (Result == S_OK) {
                Result = PH_E_SYSTEM_CALL_FAILED;
            }
        }
        Context->RowBuffer = RowBuffer = NULL;
    }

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

    //
    // On interruption or failure, retain rows through the last complete one.
    // Zero restores the original file if this batch completed no rows.
    //

    if (Result != S_OK) {
        EndOfFile = &CompletedCsvEndOfFile;
    } else {
        EndOfFile = NULL;
    }

    if (CsvFile) {
        CleanupResult = CsvFile->Vtbl->Close(CsvFile, EndOfFile);
        if (FAILED(CleanupResult)) {
            PH_ERROR(PerfectHashBulkCreate_CloseCsvFile, CleanupResult);
            if (SUCCEEDED(Result)) {
                Result = CleanupResult;
            }
        }
    }

    RELEASE(Context->BulkCreateCsvFile);
    ReleaseSRWLockShared(&Context->CommandLineLock);

    return Result;
}


PREPARE_BULK_CREATE_CSV_FILE PrepareBulkCreateCsvFile;

_Use_decl_annotations_
HRESULT
PrepareBulkCreateCsvFile(
    PPERFECT_HASH_CONTEXT Context,
    ULONG NumberOfKeysFiles,
    LONGLONG RowSize,
    BOOLEAN FindBestGraph
    )
/*++

Routine Description:

    Prepares the <BaseOutputDir>\PerfectHashBulkCreate(Best)?_<HeaderHash>.csv
    file.  This involves determining the header hash, constructing a path
    instance, creating a file instance, and opening it for append.

Arguments:

    Context - Supplies the context for which the .csv file is to be prepared.

    NumberOfKeysFiles - Supplies the number of keys files anticipated to be
        processed during the bulk create operation.  This is used to derive
        an appropriate file size to use for the .csv file.

    RowSize - Supplies the reserved bytes per row including paths.

    FindBestGraph - Supplies a boolean indicating whether or not the "find
        best graph" solving mode is active.  This is used to select the base
        file name used for the .csv file, as well as the header used.

Return Value:

    S_OK on success, an appropriate error code otherwise.

--*/
{
    PRTL Rtl;
    PCHAR Base;
    PCHAR Output;
    PWCHAR WideOutput;
    STRING Header;
    STRING HexHash;
    UNICODE_STRING Suffix;
    HRESULT Result = S_OK;
    ULONG_PTR BufferBytesConsumed;
    PPERFECT_HASH_PATH ExistingPath;
    PPERFECT_HASH_PATH Path = NULL;
    PPERFECT_HASH_FILE File = NULL;
    LARGE_INTEGER EndOfFile;
    PCUNICODE_STRING BaseName;
    PCUNICODE_STRING NewDirectory;
    PERFECT_HASH_FILE_CREATE_FLAGS FileCreateFlags = { 0 };

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Context)) {
        return E_POINTER;
    }

    //
    // Initialize aliases.
    //

    Rtl = Context->Rtl;
    Header.Buffer = Base = Output = Context->BaseRowBuffer;

    //
    // Construct an ASCII representation of all column names concatenated
    // together, wire up a STRING structure, then generate a hash.
    //

#define EXPAND_AS_COLUMN_NAME_THEN_COMMA(Name, Value, OutputMacro) \
    OUTPUT_RAW(#Name);                                             \
    OUTPUT_CHR(',');

#define EXPAND_AS_COLUMN_NAME_THEN_NEWLINE(Name, Value, OutputMacro) \
    OUTPUT_RAW(#Name);                                               \
    OUTPUT_CHR('\n');

    if (FindBestGraph) {
        BULK_CREATE_BEST_CSV_ROW_TABLE(EXPAND_AS_COLUMN_NAME_THEN_COMMA,
                                       EXPAND_AS_COLUMN_NAME_THEN_COMMA,
                                       EXPAND_AS_COLUMN_NAME_THEN_NEWLINE);
    } else {
        BULK_CREATE_CSV_ROW_TABLE(EXPAND_AS_COLUMN_NAME_THEN_COMMA,
                                  EXPAND_AS_COLUMN_NAME_THEN_COMMA,
                                  EXPAND_AS_COLUMN_NAME_THEN_NEWLINE);
    }

    Header.Length = (USHORT)RtlPointerToOffset(Base, Output);
    Header.MaximumLength = Header.Length;

    HashString(&Header);

    //
    // Convert the hash into an ASCII hex representation, then wire it up into
    // a STRING structure.
    //

    Output = (PSTR)ALIGN_UP(Output, 8);
    HexHash.Buffer = Base = Output;

    *Output++ = '_';

    AppendIntegerToCharBufferAsHexRaw(&Output, Header.Hash);

    HexHash.Length = (USHORT)RtlPointerToOffset(Base, Output);
    HexHash.MaximumLength = HexHash.Length;

    //
    // Convert the ASCII hex representation into a wide character version.
    //

    Base = Output = (PSTR)ALIGN_UP(Output, 8);
    Suffix.Buffer = WideOutput = (PWSTR)Output;

    AppendStringToWideCharBufferFast(&WideOutput, &HexHash);

    Output = (PSTR)WideOutput;

    Suffix.Length = (USHORT)RtlPointerToOffset(Base, Output);
    Suffix.MaximumLength = Suffix.Length;

    //
    // Capture the total number of bytes of the row buffer we consumed at this
    // point such that we can zero the memory at the end of this routine.
    //

    BufferBytesConsumed = RtlPointerToOffset(Context->BaseRowBuffer, Output);

    //
    // Create a path instance.
    //

    Result = Context->Vtbl->CreateInstance(Context,
                                           NULL,
                                           &IID_PERFECT_HASH_PATH,
                                           &Path);

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashPathCreateInstance, Result);
        goto Error;
    }

    //
    // Create the .csv file's path name.
    //

    if (FindBestGraph) {
        BaseName = &PerfectHashBulkCreateBestCsvBaseName;
    } else {
        BaseName = &PerfectHashBulkCreateCsvBaseName;
    }

    ExistingPath = Context->BaseOutputDirectory->Path;
    NewDirectory = &Context->BaseOutputDirectory->Path->FullPath;

    Result = Path->Vtbl->Create(Path,
                                ExistingPath,
                                NewDirectory,   // NewDirectory
                                NULL,           // DirectorySuffix
                                BaseName,       // NewBaseName
                                &Suffix,        // BaseNameSuffix
                                &CsvExtension,  // NewExtension
                                NULL,           // NewStreamName
                                NULL,           // Parts
                                NULL);          // Reserved

    if (FAILED(Result)) {
        PH_ERROR(PrepareBulkCreateCsvFile_PathCreate, Result);
        goto Error;
    }

    //
    // Create a file instance.
    //

    Result = Context->Vtbl->CreateInstance(Context,
                                           NULL,
                                           &IID_PERFECT_HASH_FILE,
                                           &File);

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashFileCreateInstance, Result);
        goto Error;
    }

    //
    // Include the header separately. Keep the aligned mapping within
    // both pointer range and the signed file size limit.
    //

    if (RowSize <= 0 || !NumberOfKeysFiles ||
        RowSize > ((LONGLONG)(((ULONG_PTR)-1) >> 1) -
                   Context->SystemAllocationGranularity -
                   Header.Length) / NumberOfKeysFiles) {
        Result = PH_E_STRING_BUFFER_OVERFLOW;
        goto Error;
    }
    EndOfFile.QuadPart = RowSize * NumberOfKeysFiles + Header.Length;
    EndOfFile.QuadPart = ALIGN_UP(EndOfFile.QuadPart,
                                  Context->SystemAllocationGranularity);

    FileCreateFlags.NoTruncate = TRUE;
    FileCreateFlags.EndOfFileIsExtensionSizeIfFileExists = TRUE;

    Result = File->Vtbl->Create(File,
                                Path,
                                &EndOfFile,
                                NULL,
                                &FileCreateFlags);

    if (FAILED(Result)) {
        PH_ERROR(PrepareBulkCreateCsvFile_FileCreate, Result);
        goto Error;
    }

    if (File->NumberOfBytesWritten.QuadPart > 0) {
        SIZE_T BytesMatched;
        BOOLEAN HeaderMatches;

        //
        // Compare the on-disk CSV header to the header we just constructed.
        // This should always match unless there's a hash collision between
        // two header strings, which will hopefully be very unlikely.
        //

        BytesMatched = Rtl->RtlCompareMemory(Header.Buffer,
                                             File->BaseAddress,
                                             Header.Length);

        HeaderMatches = (BytesMatched == Header.Length);

        if (!HeaderMatches) {
            Result = PH_E_BULK_CREATE_CSV_HEADER_MISMATCH;
            goto Error;
        }

    } else {

        //
        // Write the header to the newly created file and update the number of
        // bytes written.
        //

        CopyMemory(File->BaseAddress,
                   Header.Buffer,
                   Header.Length);

        File->NumberOfBytesWritten.QuadPart += Header.Length;

    }

    //
    // Capture the file pointer in the context and add a reference to offset
    // the RELEASE(File) at the end of the routine.
    //

    Context->BulkCreateCsvFile = File;
    File->Vtbl->AddRef(File);

    //
    // Capture the header hash in the context.
    //

    Context->HexHeaderHash.Length = sizeof(Context->HexHeaderHashBuffer);
    Context->HexHeaderHash.MaximumLength = Context->HexHeaderHash.Length;
    ASSERT(Context->HexHeaderHash.Length >= HexHash.Length - 1);

    ZeroMemory(&Context->HexHeaderHashBuffer, Context->HexHeaderHash.Length);
    CopyMemory(Context->HexHeaderHashBuffer,
               HexHash.Buffer + 1,
               HexHash.Length - 1);

    Context->HexHeaderHash.Buffer = (PCHAR)&Context->HexHeaderHashBuffer;
    Context->HexHeaderHash.Length =
        (USHORT)strlen(Context->HexHeaderHash.Buffer);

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

    //
    // Clear the bytes we wrote, release the path if applicable, then return.
    //

    ZeroMemory(Context->BaseRowBuffer, BufferBytesConsumed);

    RELEASE(Path);
    RELEASE(File);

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
        construct the ArgvW array above.  This is only used for inclusion in
        things like CSV output; it is not used programmatically (and is not
        checked for correctness against ArgvW).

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
            (String->Length <= (sizeof(L'-') + sizeof(L'-'))) ||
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
        construct the ArgvW array above.  This is only used for inclusion in
        things like CSV output; it is not used programmatically (and is not
        checked for correctness against ArgvW).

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

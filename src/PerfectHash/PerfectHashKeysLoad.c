/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    PerfectHashKeysLoad.c

Abstract:

    This module implements the key load and stats load routines for the perfect
    hash library's PERFECT_HASH_KEYS component.

--*/

#include "stdafx.h"
#include "Downsize64.h"

static
int
CompareUlongKeys(
    const void *Left,
    const void *Right
    )
{
    const ULONG A = *(const ULONG *)Left;
    const ULONG B = *(const ULONG *)Right;

    if (A < B) {
        return -1;
    }

    if (A > B) {
        return 1;
    }

    return 0;
}

static
int
CompareUlongLongKeys(
    const void *Left,
    const void *Right
    )
{
    const ULONGLONG A = *(const ULONGLONG *)Left;
    const ULONGLONG B = *(const ULONGLONG *)Right;

    if (A < B) {
        return -1;
    }

    if (A > B) {
        return 1;
    }

    return 0;
}

PERFECT_HASH_KEYS_LOAD PerfectHashKeysLoad;

#ifdef PH_ONLINE_ONLY

_Use_decl_annotations_
HRESULT
PerfectHashKeysLoad(
    PPERFECT_HASH_KEYS Keys,
    PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlagsPointer,
    PCUNICODE_STRING KeysPath,
    ULONG KeySizeInBytes
    )
{
    UNREFERENCED_PARAMETER(Keys);
    UNREFERENCED_PARAMETER(KeysLoadFlagsPointer);
    UNREFERENCED_PARAMETER(KeysPath);
    UNREFERENCED_PARAMETER(KeySizeInBytes);

    return PH_E_NOT_IMPLEMENTED;
}

#else

//
// The input is a bounded mapping without a terminating NUL. Count and
// choose the width before allocating, then parse into the exact buffer.
// Recheck both bounds on the second pass in case the mapping changed.
//

static
HRESULT
ParseTextKeys(
    _In_reads_bytes_(Length) const BYTE *Input,
    _In_ SIZE_T Length,
    _Inout_ PULONG KeySize,
    _Inout_ PULONG NumberOfKeys,
    _Out_opt_ PVOID Buffer,
    _Out_ PULONGLONG LineNumber
    )
{
    BYTE Char;
    ULONG Base;
    ULONG Digit;
    ULONG Count = 0;
    SIZE_T Start;
    SIZE_T Offset = 0;
    ULONGLONG Value;
    ULONGLONG Limit;
    ULONG Width = *KeySize;

    *LineNumber = 1;
    Limit = (!Width || Width == 8) ? UINT64_MAX :
            (1ULL << (Width * 8)) - 1;
    if (Length >= 3 && Input[0] == 0xef &&
        Input[1] == 0xbb && Input[2] == 0xbf) {
        Offset = 3;
    }

    while (Offset < Length) {
        while (Offset < Length &&
               (Input[Offset] == ' ' || Input[Offset] == '\t')) {
            Offset++;
        }

        if (Offset < Length && Input[Offset] >= '0' && Input[Offset] <= '9') {
            Base = 10;
            if (Length - Offset >= 2 && Input[Offset] == '0' &&
                (Input[Offset + 1] == 'x' || Input[Offset + 1] == 'X')) {
                Base = 16;
                Offset += 2;
            }
            Start = Offset;
            Value = 0;
            while (Offset < Length) {
                Char = Input[Offset];
                if (Char >= '0' && Char <= '9') {
                    Digit = Char - '0';
                } else if (Base == 16 && Char >= 'a' && Char <= 'f') {
                    Digit = Char - 'a' + 10;
                } else if (Base == 16 && Char >= 'A' && Char <= 'F') {
                    Digit = Char - 'A' + 10;
                } else {
                    break;
                }
                if (Value > (Limit - Digit) / Base) {
                    return PH_E_TEXT_KEY_OVERFLOW;
                }
                Value = Value * Base + Digit;
                Offset++;
            }
            if (Offset == Start) {
                return PH_E_INVALID_TEXT_KEY;
            }
            if (Count >= PH_MAXIMUM_CHM_KEYS ||
                (Buffer && Count >= *NumberOfKeys)) {
                return PH_E_TOO_MANY_KEYS;
            }
            if (Value > UINT32_MAX) {
                Width = sizeof(ULONGLONG);
            }
            if (Buffer) {
                if (Width == sizeof(ULONGLONG)) {
                    ((PULONGLONG)Buffer)[Count] = Value;
                } else {
                    ((PULONG)Buffer)[Count] = (ULONG)Value;
                }
            }
            Count++;

            while (Offset < Length &&
                   (Input[Offset] == ' ' || Input[Offset] == '\t')) {
                Offset++;
            }
        }

        if ((Offset < Length && Input[Offset] == '#') ||
            (Length - Offset >= 2 && Input[Offset] == '/' &&
             Input[Offset + 1] == '/')) {
            while (Offset < Length && Input[Offset] != '\n') {
                Offset++;
            }
        }
        if (Offset < Length) {
            if (Input[Offset] == '\r') {
                Offset++;
            }
            if (Offset == Length || Input[Offset++] != '\n') {
                return PH_E_INVALID_TEXT_KEY;
            }
            (*LineNumber)++;
        }
    }

    *NumberOfKeys = Count;
    *KeySize = Width ? Width : sizeof(ULONG);
    return Count ? S_OK : PH_E_NUM_KEYS_IS_ZERO;
}

static
HRESULT
DecodeKeysFile(
    _Inout_ PPERFECT_HASH_KEYS Keys,
    _In_ BOOLEAN Text,
    _In_ ULONG KeySize
    )
{
    HRESULT Result;
    ULONG Index;
    ULONG Width;
    ULONG Count = 0;
    ULONGLONG LineNumber;
    ULONGLONG Size;
    PVOID Buffer;
    PBYTE Input;
    PALLOCATOR Allocator;

    Input = Keys->File->BaseAddress;
    Size = (ULONGLONG)Keys->File->FileInfo.EndOfFile.QuadPart;
#if SIZE_MAX < UINT64_MAX
    if (Size > SIZE_MAX) {
        return PH_E_TOO_MANY_KEYS;
    }
#endif

    if (Text) {
        Result = ParseTextKeys(Input, (SIZE_T)Size, &KeySize, &Count,
                               NULL, &LineNumber);
        if (FAILED(Result)) {
            goto ParseError;
        }
    } else {
        if (Size / KeySize > PH_MAXIMUM_CHM_KEYS) {
            return PH_E_TOO_MANY_KEYS;
        }
        if (Size % KeySize != 0) {
            return PH_E_KEYS_FILE_SIZE_NOT_MULTIPLE_OF_KEY_SIZE;
        }
        Count = (ULONG)(Size / KeySize);
        if (!Count) {
            return PH_E_NUM_KEYS_IS_ZERO;
        }
    }

    //
    // CHM operates on at least a full word. Keep the requested unsigned
    // type for the compiled interface and zero-extend smaller inputs.
    //

    Width = KeySize < sizeof(ULONG) ? sizeof(ULONG) : KeySize;
    if (Text || Width != KeySize) {
#if SIZE_MAX < UINT64_MAX
        if (Count > SIZE_MAX / Width) {
            return PH_E_TOO_MANY_KEYS;
        }
#endif
        Allocator = Keys->Allocator;
        Buffer = Allocator->Vtbl->Malloc(Allocator, (SIZE_T)Count * Width);
        if (!Buffer) {
            return E_OUTOFMEMORY;
        }
        if (Text) {
            Result = ParseTextKeys(Input, (SIZE_T)Size, &KeySize, &Count,
                                   Buffer, &LineNumber);
            if (FAILED(Result)) {
                Allocator->Vtbl->FreePointer(Allocator, &Buffer);
                goto ParseError;
            }
            qsort(Buffer, Count, Width, Width == sizeof(ULONG) ?
                  CompareUlongKeys : CompareUlongLongKeys);
        } else {
            for (Index = 0; Index < Count; Index++) {
                ((PULONG)Buffer)[Index] = (KeySize == sizeof(BYTE) ?
                    Input[Index] : ((PUSHORT)Input)[Index]);
            }
        }
        Keys->Flags.KeyArrayIsHeapAllocated = TRUE;
    } else {
        Buffer = Input;
        Keys->Flags.KeysDataUsesLargePages = Keys->File->Flags.UsesLargePages;
    }

    Keys->OriginalKeyArrayBaseAddress = Keys->KeyArrayBaseAddress = Buffer;
    Keys->NumberOfKeys.QuadPart = Count;
    Keys->KeySizeInBytes = Width;
    Keys->KeySizeType = Width == sizeof(ULONG) ? LongType : LongLongType;
    Keys->OriginalKeySizeInBytes = KeySize;
    Keys->OriginalKeySizeType = KeySize == 1 ? ByteType :
                                KeySize == 2 ? ShortType : Keys->KeySizeType;
    return S_OK;

ParseError:

    PerfectHashPrintError("ParseTextKeys", "Text keys", (ULONG)LineNumber,
                          (ULONG)Result);
    return Result;
}

_Use_decl_annotations_
HRESULT
PerfectHashKeysLoad(
    PPERFECT_HASH_KEYS Keys,
    PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlagsPointer,
    PCUNICODE_STRING KeysPath,
    ULONG KeySizeInBytes
    )
/*++

Routine Description:

    Loads a keys file from the file system.

Arguments:

    Keys - Supplies a pointer to the PERFECT_HASH_KEYS structure for
        which the keys are to be loaded.

    KeysLoadFlags - Optionally supplies a pointer to a keys load flags structure
        that can be used to customize key loading behavior.

    KeysPath - Supplies a pointer to a UNICODE_STRING structure that represents
        a fully-qualified path of the keys to use for the perfect hash table.

        N.B. Path must be NULL-terminated, which is not normally required for
             UNICODE_STRING structures.  Howver, the underlying buffer is passed
             to CreateFileW(), which requires a NULL-terminated wstr.

    KeySizeInBytes - Supplies the unsigned input width in bytes (1, 2, 4
        or 8). Zero selects the width from .txt values. Filename inference
        overrides this argument for binary files only.

Return Value:

    S_OK - Success.

    E_POINTER - Keys or KeysPath was NULL.

    E_INVALIDARG - KeysPath was invalid.

    PH_E_INVALID_KEY_SIZE - The key size provided was not valid.

    PH_E_INVALID_KEYS_LOAD_FLAGS - The provided load flags were invalid.

    PH_E_KEYS_NOT_SORTED - Keys were not sorted.

    PH_E_DUPLICATE_KEYS_DETECTED - Duplicate keys were detected.

    PH_E_KEYS_LOCKED - The keys are locked.

    PH_E_KEYS_ALREADY_LOADED - A keys file has already been loaded.

    PH_E_KEYS_FILE_BASENAME_NOT_VALID_C_IDENTIFIER - The basename of the file
        is not a valid C identifier.

    E_UNEXPECTED - All other errors.

--*/
{
    PRTL Rtl = NULL;
    BOOLEAN Text;
    HRESULT Result = S_OK;
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_PATH Path = NULL;
    LARGE_INTEGER EndOfFile = { 0 };
    PPERFECT_HASH_PATH_PARTS Parts = NULL;
    PERFECT_HASH_FILE_LOAD_FLAGS FileLoadFlags;
    PERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Keys)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(KeysPath)) {
        return E_POINTER;
    }

    if (!IsValidMinimumDirectoryNullTerminatedUnicodeString(KeysPath)) {
        return E_INVALIDARG;
    }

    VALIDATE_FLAGS(KeysLoad, KEYS_LOAD, ULong);

    Text = IsTextKeysPath(KeysPath);
    if ((!Text && KeysLoadFlags.SortKeys) ||
        (Text && KeysLoadFlags.PreserveKeyOrder)) {
        return PH_E_INVALID_KEYS_LOAD_FLAGS;
    }

    if (!TryAcquirePerfectHashKeysLockExclusive(Keys)) {
        return PH_E_KEYS_LOCKED;
    }

    if (IsLoadedKeys(Keys)) {
        ReleasePerfectHashKeysLockExclusive(Keys);
        return PH_E_KEYS_ALREADY_LOADED;
    }

    //
    // Argument validation complete.  Continue with loading.
    //

    //
    // Create a path instance.
    //

    Result = Keys->Vtbl->CreateInstance(Keys,
                                        NULL,
                                        &IID_PERFECT_HASH_PATH,
                                        PPV(&Path));

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashPathCreateInstance, Result);
        goto Error;
    }

    Result = Path->Vtbl->Copy(Path, KeysPath, &Parts, NULL);

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashPathCopy, Result);
        goto Error;
    }

    if (!IsBaseNameValidCIdentifier(Path)) {
        Result = PH_E_KEYS_FILE_BASENAME_NOT_VALID_C_IDENTIFIER;
        PH_ERROR(PerfectHashKeysLoad, Result);
        goto Error;
    }

    //
    // If we've been asked to try infer the key size from the .keys file name,
    // attempt that now.
    //

    if (Text || !KeysLoadFlags.TryInferKeySizeFromKeysFilename) {

        //
        // Don't try and infer key size; just use the size provided by the
        // caller, it will be verified below.
        //

        NOTHING;

    } else {

        Result = TryExtractKeySizeFromFilename(Path, &KeySizeInBytes);

        if (Result == S_OK) {

            //
            // Key size was successfully extracted.
            //

            NOTHING;

        } else if (Result == PH_S_NO_KEY_SIZE_EXTRACTED_FROM_FILENAME) {

            //
            // No key size was extracted; use the default.
            //

            KeySizeInBytes = DEFAULT_KEY_SIZE_IN_BYTES;

        } else {

            //
            // Invariant check: Result should be indicating an error code here.
            //

            ASSERT(FAILED(Result));
            PH_ERROR(PerfectHashKeysLoad_TryExtractKeySizeFromFilename, Result);
            goto Error;

        }
    }

    //
    // A zero width requests automatic promotion for text files.
    //

    if (!(Text && KeySizeInBytes == 0) &&
        KeySizeInBytes != sizeof(BYTE) && KeySizeInBytes != sizeof(USHORT) &&
        KeySizeInBytes != sizeof(ULONG) && KeySizeInBytes != sizeof(ULONGLONG)) {
        Result = PH_E_INVALID_KEY_SIZE;
        goto Error;
    }

    //
    // Create a file instance.
    //

    Result = Keys->Vtbl->CreateInstance(Keys,
                                        NULL,
                                        &IID_PERFECT_HASH_FILE,
                                        PPV(&Keys->File));

    if (FAILED(Result)) {
        PH_ERROR(CreateInstancePerfectHashFile, Result);
        goto Error;
    }

    File = Keys->File;

    //
    // Initialize load flags, then load the path.
    //

    FileLoadFlags.AsULong = 0;

    FileLoadFlags.TryLargePagesForFileData = (
        !Text && KeySizeInBytes >= sizeof(ULONG) &&
        KeysLoadFlags.TryLargePagesForKeysData
    );

    Result = File->Vtbl->Load(File, Path, &EndOfFile, &FileLoadFlags);

    if (FAILED(Result)) {
        PH_ERROR(PerfectHashFileLoad, Result);
        goto Error;
    }

    //
    // Keep the decoded original keys available to all offline emitters
    // even when the graph subsequently projects them to a smaller width.
    //

    Result = DecodeKeysFile(Keys, Text, KeySizeInBytes);
    if (FAILED(Result)) {
        goto Error;
    }
    if (Text) {
        KeysLoadFlags.SortKeys = FALSE;
        KeysLoadFlags.KeysAreSorted = TRUE;
        KeysLoadFlags.SkipKeysVerification = FALSE;
    }

    Keys->LoadFlags.AsULong = KeysLoadFlags.AsULong;

    Rtl = Keys->Rtl;
    Keys->NumberOfEdges.QuadPart = (
        Rtl->RoundUpPowerOfTwo64(Keys->NumberOfKeys.QuadPart)
    );

    if (Keys->NumberOfKeys.QuadPart ==
        Keys->NumberOfEdges.QuadPart) {

        Keys->KeysToEdgesRatio = 1.0;
    } else {
        Keys->KeysToEdgesRatio = (DOUBLE)(
            ((DOUBLE)Keys->NumberOfKeys.QuadPart) /
            ((DOUBLE)Keys->NumberOfEdges.QuadPart)
        );
    }

    //
    // Dispatch to the relevant LoadStats() routine.
    //

    if (!SkipKeysVerification(Keys)) {
        if (Keys->KeySizeInBytes == sizeof(ULONG)) {
            Result = PerfectHashKeysLoadStats32(Keys);
        } else {
            Result = PerfectHashKeysLoadStats64(Keys);
        }
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashKeysLoadStats, Result);
            goto Error;
        }
    } else if (Keys->OriginalKeySizeInBytes != sizeof(ULONG)) {
        ULONG Index;
        PVOID Source = Keys->KeyArrayBaseAddress;

        //
        // Even when skipping validation, zero needs separate banks to
        // avoid a self-loop for every seed. Unchecked files need not be
        // sorted, so the first key alone cannot tell us this.
        //

        for (Index = 0; Index < Keys->NumberOfKeys.LowPart; Index++) {
            if (Keys->KeySizeInBytes == sizeof(ULONGLONG) ?
                ((PULONGLONG)Source)[Index] == 0 :
                ((PULONG)Source)[Index] == 0) {
                Keys->Stats.KeysBitmap.Flags.HasZero = TRUE;
                break;
            }
        }
    }

    //
    // We've completed initialization, indicate success and jump to the end.
    //

    Keys->State.Loaded = TRUE;
    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Allow a failed load to be retried on the same keys object.
    //

    ReleaseKeysData(Keys);

    //
    // Intentional follow-on to End.
    //

End:

    RELEASE(Path);

    ReleasePerfectHashKeysLockExclusive(Keys);

    return Result;
}

#endif // PH_ONLINE_ONLY

PERFECT_HASH_KEYS_LOAD_FROM_ARRAY PerfectHashKeysLoadFromArray;

_Use_decl_annotations_
HRESULT
PerfectHashKeysLoadFromArray(
    PPERFECT_HASH_KEYS Keys,
    PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlagsPointer,
    ULONG KeySizeInBytes,
    ULONGLONG NumberOfKeys,
    PVOID KeysArray
    )
/*++

Routine Description:

    Initializes a keys instance from an in-memory key array.

Arguments:

    Keys - Supplies a pointer to the PERFECT_HASH_KEYS structure for
        which the keys are to be loaded.

    KeysLoadFlags - Optionally supplies a pointer to a keys load flags structure
        that can be used to customize key loading behavior.

    KeySizeInBytes - Supplies the size of each key element, in bytes.

    NumberOfKeys - Supplies the number of elements in the KeysArray buffer.

    KeysArray - Supplies the base address of the keys array.

Return Value:

    S_OK - Success.

    E_POINTER - Keys or KeysArray was NULL.

    E_INVALIDARG - NumberOfKeys was zero.

    PH_E_INVALID_KEY_SIZE - The key size provided was not valid.

    PH_E_INVALID_KEYS_LOAD_FLAGS - The provided load flags were invalid.

    PH_E_KEYS_LOCKED - The keys are locked.

    PH_E_KEYS_ALREADY_LOADED - Keys have already been loaded.

    E_OUTOFMEMORY - Out of memory.

--*/
{
    PRTL Rtl = NULL;
    PVOID Buffer;
    BOOLEAN Is32Bit;
    HRESULT Result = S_OK;
    SIZE_T AllocationSize;
    PALLOCATOR Allocator;
    PERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Keys)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(KeysArray)) {
        return E_POINTER;
    }

    if (NumberOfKeys == 0) {
        return E_INVALIDARG;
    }

    VALIDATE_FLAGS(KeysLoad, KEYS_LOAD, ULong);

    if (!TryAcquirePerfectHashKeysLockExclusive(Keys)) {
        return PH_E_KEYS_LOCKED;
    }

    if (IsLoadedKeys(Keys)) {
        ReleasePerfectHashKeysLockExclusive(Keys);
        return PH_E_KEYS_ALREADY_LOADED;
    }

    //
    // Validate key size.  Support 32-bit and 64-bit keys.
    //

    if (KeySizeInBytes == sizeof(ULONG)) {
        Is32Bit = TRUE;
    } else if (KeySizeInBytes == sizeof(ULONGLONG)) {
        Is32Bit = FALSE;
    } else {
        Result = PH_E_INVALID_KEY_SIZE;
        goto Error;
    }

    if (NumberOfKeys > ((ULONGLONG)((SIZE_T)-1) / KeySizeInBytes)) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    AllocationSize = (SIZE_T)NumberOfKeys * KeySizeInBytes;
    Allocator = Keys->Allocator;
    Rtl = Keys->Rtl;
    Buffer = Allocator->Vtbl->Malloc(Allocator, AllocationSize);

    if (!Buffer) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    CopyMemory(Buffer, KeysArray, AllocationSize);

    if (KeysLoadFlags.SortKeys) {
        size_t Count = (size_t)NumberOfKeys;

        if (Is32Bit) {
            qsort(Buffer, Count, sizeof(ULONG), CompareUlongKeys);
        } else {
            qsort(Buffer, Count, sizeof(ULONGLONG), CompareUlongLongKeys);
        }

        KeysLoadFlags.KeysAreSorted = TRUE;
    }

    Keys->KeyArrayBaseAddress = Buffer;
    Keys->Flags.KeyArrayIsHeapAllocated = TRUE;
    Keys->Flags.KeysDataUsesLargePages = FALSE;

    Keys->OriginalKeySizeInBytes = Keys->KeySizeInBytes = KeySizeInBytes;
    Keys->OriginalKeySizeType = Keys->KeySizeType = (
        Is32Bit ? LongType : LongLongType
    );

    Keys->NumberOfKeys.QuadPart = NumberOfKeys;

    Keys->NumberOfEdges.QuadPart = (
        Rtl->RoundUpPowerOfTwo64(Keys->NumberOfKeys.QuadPart)
    );

    if (Keys->NumberOfKeys.QuadPart ==
        Keys->NumberOfEdges.QuadPart) {

        Keys->KeysToEdgesRatio = 1.0;
    } else {
        Keys->KeysToEdgesRatio = (DOUBLE)(
            ((DOUBLE)Keys->NumberOfKeys.QuadPart) /
            ((DOUBLE)Keys->NumberOfEdges.QuadPart)
        );
    }

    Keys->LoadFlags.AsULong = KeysLoadFlags.AsULong;

    if (!KeysLoadFlags.SkipKeysVerification) {
        if (Is32Bit) {
            Result = PerfectHashKeysLoadStats32(Keys);
        } else {
            Result = PerfectHashKeysLoadStats64(Keys);
        }
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashKeysLoadStats, Result);
            goto Error;
        }
    }

    Keys->State.Loaded = TRUE;
    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    ReleaseKeysData(Keys);

    //
    // Intentional follow-on to End.
    //

End:

    ReleasePerfectHashKeysLockExclusive(Keys);

    return Result;
}


PERFECT_HASH_KEYS_LOAD_STATS PerfectHashKeysLoadStats32;

_Use_decl_annotations_
HRESULT
PerfectHashKeysLoadStats32(
    PPERFECT_HASH_KEYS Keys
    )
/*++

Routine Description:

    Loads statistics about a set of 32-bit keys during initialization.

Arguments:

    Keys - Supplies a pointer to the PERFECT_HASH_KEYS structure for
        which the stats are to be gathered.

Return Value:

    S_OK - Success.

    E_POINTER - Keys was NULL.

    PH_E_TOO_MANY_KEYS - Too many keys were present.

    PH_E_KEYS_NOT_SORTED - Keys were not sorted.

    PH_E_DUPLICATE_KEYS_DETECTED - Duplicate keys were detected.

--*/
{
    PRTL Rtl;
    ULONG Key;
    ULONG Prev;
    ULONG Bitmap;
    BYTE PopCount;
    ULONG Longest;
    ULONG Start;
    PULONG Values;
    PULONG KeyArray;
    PCHAR String;
    const ULONG_PTR One = 1;
    ULONG_PTR Bit;
    ULONG_PTR Mask;
    ULONG_PTR Index;
    ULONG_PTR Offset;
    ULONG_PTR Shifted;
    ULONG_PTR Leading;
    ULONG_PTR Trailing;
    ULONG_PTR NumberOfKeys;
    ULONG InvertedBitmap;
    RTL_BITMAP RtlBitmap;
    PERFECT_HASH_KEYS_STATS Stats;
    PPERFECT_HASH_KEYS_BITMAP KeysBitmap;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Keys)) {
        return E_POINTER;
    }

    if (Keys->NumberOfKeys.HighPart) {
        return PH_E_TOO_MANY_KEYS;
    }

    ASSERT(!SkipKeysVerification(Keys));

    //
    // Zero the stats struct, initialize local variables, then loop through
    // the key array, verify the keys are sorted and unique, and update the
    // bit position histogram and population count histogram.
    //

    Rtl = Keys->Rtl;
    ZeroStruct(Stats);
    Bitmap = 0;
    Prev = (ULONG)-1;
    KeyArray = (PULONG)Keys->KeyArrayBaseAddress;
    NumberOfKeys = Keys->NumberOfKeys.LowPart;
    KeysBitmap = &Stats.KeysBitmap;

    if (NumberOfKeys == 0) {
        return PH_E_NUM_KEYS_IS_ZERO;
    }

    Stats.MinValue = (ULONG)-1;
    Stats.MaxValue = 0;

    Values = KeyArray;

    if (Keys->LoadFlags.PreserveKeyOrder) {
        PALLOCATOR Allocator = Keys->Allocator;
        PULONG SortedCopy = (PULONG)Allocator->Vtbl->Malloc(
            Allocator,
            NumberOfKeys * sizeof(ULONG)
        );
        if (!SortedCopy) {
            return E_OUTOFMEMORY;
        }

        CopyMemory(SortedCopy, KeyArray, NumberOfKeys * sizeof(ULONG));
        qsort(SortedCopy, (size_t)NumberOfKeys, sizeof(ULONG), CompareUlongKeys);

        for (Index = 1; Index < NumberOfKeys; Index++) {
            if (SortedCopy[Index - 1] == SortedCopy[Index]) {
                Allocator->Vtbl->FreePointer(Allocator, PPV(&SortedCopy));
                return PH_E_DUPLICATE_KEYS_DETECTED;
            }
        }

        Stats.MinValue = SortedCopy[0];
        Stats.MaxValue = SortedCopy[NumberOfKeys - 1];
        if (SortedCopy[0] == 0) {
            KeysBitmap->Flags.HasZero = TRUE;
        }
        Allocator->Vtbl->FreePointer(Allocator, PPV(&SortedCopy));

        for (Index = 0; Index < NumberOfKeys; Index++) {
            Key = *Values++;
            Bitmap |= Key;
            PopCount = 0;

            while (Key) {
                Bit = PhTrailingZeros32NonZero(Key);
                Key &= Key - 1U;
                Stats.BitCount[Bit] += 1;
                PopCount++;
            }
            Stats.PopCount[PopCount] += 1;
        }
    } else {

        //
        // If the first value is zero, toggle the relevant bitmap flag.
        //

        if (*Values == 0) {
            KeysBitmap->Flags.HasZero = TRUE;
        }

        //
        // Count each bit position in a separate byte.  Accumulate at most
        // 255 keys before merging into the histogram so that counts never
        // carry into the next byte.
        //

        Index = 0;
        while (Index < NumberOfKeys) {
            const ULONG_PTR Remaining = NumberOfKeys - Index;
            const ULONG_PTR End = Index + (Remaining < 255 ? Remaining : 255);
            const ULONGLONG LowBits = 0x0101010101010101ULL;
            ULONGLONG Counts[4] = { 0 };

            for (; Index < End; Index++) {
                ULONGLONG Expanded;

                Key = KeyArray[Index];
                if (Index != 0 && Key <= Prev) {
                    if (Key == Prev) {
                        return PH_E_DUPLICATE_KEYS_DETECTED;
                    }
                    return PH_E_KEYS_NOT_SORTED;
                }

                Prev = Key;
                Bitmap |= Key;
                if (Rtl->CpuFeatures.POPCNT) {
                    PopCount = (BYTE)PhPopulationCount32Popcnt(Key);
                } else {
                    PopCount = (BYTE)Rtl->PopulationCount32(Key);
                }
                Stats.PopCount[PopCount] += 1;

                //
                // The low four counters start at bits 0, 8, 16 and 24.
                // Shift a copy left by 32 - 4 so bits 4, 12, 20 and 28
                // start the high four counters.  With at most three right
                // shifts the overlapping bits 28 through 31 are never read.
                //

                Expanded = (ULONGLONG)Key | ((ULONGLONG)Key << 28);
                for (Bit = 0; Bit < 4; Bit++) {
                    Counts[Bit] += (Expanded >> Bit) & LowBits;
                }
            }

            for (Bit = 0; Bit < 4; Bit++) {
                for (Offset = 0; Offset < 32; Offset += 8) {
                    Stats.BitCount[Bit + Offset] +=
                        (BYTE)(Counts[Bit] >> Offset);
                    Stats.BitCount[Bit + Offset + 4] +=
                        (BYTE)(Counts[Bit] >> (Offset + 32));
                }
            }
        }

        //
        // We've verified the keys are sorted and unique, so we can obtain the
        // min/max values from the start and end of the array.
        //

        Stats.MinValue = KeyArray[0];
        Stats.MaxValue = KeyArray[NumberOfKeys - 1];
    }

    //
    // Set the linear flag if the array of keys represents a linear sequence of
    // values with no gaps.
    //

    Keys->Flags.Linear = (
        (Stats.MaxValue - Stats.MinValue) == (NumberOfKeys - 1)
    );

    //
    // Determine if the set bits in the bitmap are all contiguous.
    //

    KeysBitmap->Bitmap = Bitmap;

    if (Bitmap == 0) {
        Leading = 32;
        Trailing = 32;
        PopCount = 0;
        Mask = 0;
    } else {
        Leading = Rtl->LeadingZeros32(Bitmap);
        Trailing = Rtl->TrailingZeros32(Bitmap);
        PopCount = (BYTE)Rtl->PopulationCount32(Bitmap);
        Mask = ((32 - Leading - Trailing) >= 32)
            ? (ULONG_PTR)0xFFFFFFFFUL
            : ((One << (32 - Leading - Trailing)) - One);
    }

    KeysBitmap->LeadingZeros = (BYTE)Leading;
    KeysBitmap->TrailingZeros = (BYTE)Trailing;
    KeysBitmap->NumberOfSetBits = PopCount;

    if (PopCount == 0) {
        KeysBitmap->Flags.Contiguous = FALSE;
    } else if (PopCount == 32) {
        KeysBitmap->Flags.Contiguous = TRUE;
    } else if (Leading == 0) {
        KeysBitmap->Flags.Contiguous = FALSE;
    } else {
        Shifted = Bitmap;
        Shifted >>= Trailing;
        KeysBitmap->Flags.Contiguous = (Mask == Shifted);
    }

    if (KeysBitmap->Flags.Contiguous) {
        KeysBitmap->ShiftedMask = Mask;
    }

    //
    // Wire up the RTL_BITMAP structure and obtain the longest run of set bits.
    // We invert the bitmap first as we rely on RtlFindLongestRunClear().
    //

    InvertedBitmap = ~Bitmap;
    RtlBitmap.Buffer = &InvertedBitmap;
    RtlBitmap.SizeOfBitMap = 32;

    Start = 0;
    Longest = Rtl->RtlFindLongestRunClear(&RtlBitmap, &Start);
    KeysBitmap->LongestRunLength = (BYTE)Longest;
    KeysBitmap->LongestRunStart = (BYTE)Start;

    //
    // Construct a string representation of the bitmap.
    //

    Key = Bitmap;
    String = (PCHAR)&KeysBitmap->String;

    for (Bit = 0; Bit < 64; Bit++) {
        Offset = (63 - Bit);
        String[Offset] = ((Bit < 32) && ((Key & (1U << Bit)) != 0)) ? '1' : '0';
    }

    //
    // Copy the local stack structure back to the keys instance and return
    // success.
    //

    CopyMemory(&Keys->Stats, &Stats, sizeof(Keys->Stats));

    return S_OK;
}


PERFECT_HASH_KEYS_LOAD_STATS PerfectHashKeysLoadStats64;

_Use_decl_annotations_
HRESULT
PerfectHashKeysLoadStats64(
    PPERFECT_HASH_KEYS Keys
    )
/*++

Routine Description:

    Loads statistics about a set of 64-bit keys during initialization.

    Keep validation and statistics consistent with the 32-bit routine.
    Only the sorted 32-bit path batches bit counts.

Arguments:

    Keys - Supplies a pointer to the PERFECT_HASH_KEYS structure for
        which the stats are to be gathered.

Return Value:

    S_OK - Success.

    E_POINTER - Keys was NULL.

    PH_E_TOO_MANY_KEYS - Too many keys were present.

    PH_E_KEYS_NOT_SORTED - Keys were not sorted.

    PH_E_DUPLICATE_KEYS_DETECTED - Duplicate keys were detected.

--*/
{
    PRTL Rtl;
    ULONGLONG Key;
    ULONGLONG Prev;
    ULONGLONG Bitmap;
    BYTE PopCount;
    ULONGLONG Common = ~0ULL;
    ULONGLONG Critical = 0;
    ULONGLONG Difference;
    ULONGLONG Projection;
    BOOLEAN HasCompleteOrbit = FALSE;
    ULONG Longest;
    ULONG Start;
    PULONGLONG SortedCopy = NULL;
    PULONGLONG Values;
    PULONGLONG KeyArray;
    PCHAR String;
    HRESULT Result = S_OK;
    const ULONG_PTR One = 1;
    ULONG_PTR Bit;
    ULONG_PTR Mask;
    ULONG_PTR Index;
    ULONG_PTR Offset;
    ULONG_PTR Shifted;
    ULONG_PTR Leading;
    ULONG_PTR Trailing;
    ULONGLONG NumberOfKeys;
    ULONGLONG InvertedBitmap;
    PALLOCATOR Allocator;
    PULONG DownsizedKeyArray = NULL;
    RTL_BITMAP RtlBitmap;
    PERFECT_HASH_KEYS_STATS Stats;
    PPERFECT_HASH_KEYS_BITMAP KeysBitmap;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Keys)) {
        return E_POINTER;
    }

    if (Keys->NumberOfKeys.HighPart) {
        return PH_E_TOO_MANY_KEYS;
    }

    ASSERT(!SkipKeysVerification(Keys));

    //
    // Validate the keys and collect the masks needed for projection.
    // A successful projection will use the 32-bit histograms instead.
    //

    Rtl = Keys->Rtl;
    Allocator = Keys->Allocator;
    ZeroStruct(Stats);
    Bitmap = 0;
    Prev = (ULONGLONG)-1;
    KeyArray = (PULONGLONG)Keys->KeyArrayBaseAddress;
    NumberOfKeys = Keys->NumberOfKeys.QuadPart;
    KeysBitmap = &Stats.KeysBitmap;

    if (NumberOfKeys == 0) {
        return PH_E_NUM_KEYS_IS_ZERO;
    }

    Values = KeyArray;
    if (Keys->LoadFlags.PreserveKeyOrder) {
        SIZE_T Size;

        if (NumberOfKeys > ((SIZE_T)-1) / sizeof(*Values)) {
            return PH_E_TOO_MANY_KEYS;
        }
        Size = (SIZE_T)NumberOfKeys * sizeof(*Values);
        SortedCopy = (PULONGLONG)Allocator->Vtbl->Malloc(Allocator, Size);
        if (!SortedCopy) {
            return E_OUTOFMEMORY;
        }

        CopyMemory(SortedCopy, KeyArray, Size);
        qsort(SortedCopy,
              (size_t)NumberOfKeys,
              sizeof(*Values),
              CompareUlongLongKeys);
        Values = SortedCopy;
    }

    for (Index = 0; Index < NumberOfKeys; Index++) {
        Key = Values[Index];
        if (Index && Prev >= Key) {
            if (SortedCopy) {
                Allocator->Vtbl->FreePointer(Allocator, PPV(&SortedCopy));
            }
            return Prev == Key ? PH_E_DUPLICATE_KEYS_DETECTED :
                                 PH_E_KEYS_NOT_SORTED;
        }

        Prev = Key;
        Common &= Key;
        Bitmap |= Key;
    }

    Stats.MinValue = Values[0];
    Stats.MaxValue = Values[NumberOfKeys - 1];
    KeysBitmap->Flags.HasZero = (Stats.MinValue == 0);

    //
    // Set the linear flag if the array of keys represents a linear sequence of
    // values with no gaps.
    //

    Keys->Flags.Linear = (
        (Stats.MaxValue - Stats.MinValue) == (NumberOfKeys - 1)
    );

    //
    // Determine if the set bits in the bitmap are all contiguous.
    //

    KeysBitmap->Bitmap = Bitmap;

    {
        ULONGLONG Mask64;
        ULONGLONG Shifted64;

        if (Bitmap == 0) {
            Leading = 64;
            Trailing = 64;
            PopCount = 0;
            Mask64 = 0;
        } else {
            Leading = Rtl->LeadingZeros64(Bitmap);
            Trailing = Rtl->TrailingZeros64(Bitmap);
            PopCount = (BYTE)Rtl->PopulationCount64(Bitmap);
            Mask64 = ((64 - Leading - Trailing) >= 64)
                ? ~0ULL
                : ((1ULL << (64 - Leading - Trailing)) - 1ULL);
        }

        Mask = (ULONG_PTR)Mask64;
        KeysBitmap->LeadingZeros = (BYTE)Leading;
        KeysBitmap->TrailingZeros = (BYTE)Trailing;
        KeysBitmap->NumberOfSetBits = PopCount;

        if (PopCount == 0) {
            KeysBitmap->Flags.Contiguous = FALSE;
        } else if (PopCount == 64) {
            KeysBitmap->Flags.Contiguous = TRUE;
        } else if (Leading == 0) {
            KeysBitmap->Flags.Contiguous = FALSE;
        } else {
            Shifted64 = Bitmap >> Trailing;
            KeysBitmap->Flags.Contiguous = (Mask64 == Shifted64);
        }

        if (KeysBitmap->Flags.Contiguous) {
            KeysBitmap->ShiftedMask = Mask64;
        }
    }
    UNREFERENCED_PARAMETER(One);
    UNREFERENCED_PARAMETER(Shifted);

    //
    // Wire up the RTL_BITMAP structure and obtain the longest run of set bits.
    // We invert the bitmap first as we rely on RtlFindLongestRunClear().
    //

    InvertedBitmap = ~Bitmap;

    RtlBitmap.Buffer = (PULONG)&InvertedBitmap;
    RtlBitmap.SizeOfBitMap = 64;

    Start = 0;
    Longest = Rtl->RtlFindLongestRunClear(&RtlBitmap, &Start);
    KeysBitmap->LongestRunLength = (BYTE)Longest;
    KeysBitmap->LongestRunStart = (BYTE)Start;

    //
    // Loaded tables recover the original mask from their keys, so retain
    // any legacy OR mask that fits. Otherwise strip constant ones, then
    // keep the highest differing bit of each sorted adjacent pair. PEXT
    // retains that pair's order, even if we add bits to join adjacent runs.
    //

    Projection = Bitmap;
    if (PopCount > 32 && !DisableImplicitKeyDownsizing(Keys)) {
        ULONG Width;
        ULONG Limit = 32;
        ULONGLONG Guard;
        BOOLEAN JoinRuns;

        Projection ^= Common;
        Width = (ULONG)Rtl->PopulationCount64(Projection);
        JoinRuns = (Width >= 32 ||
                    (Width == 31 && Stats.MinValue &&
                     !(Stats.MinValue & Projection)));
        if (JoinRuns) {
            for (Index = 1; Index < NumberOfKeys; Index++) {
                Difference = Values[Index - 1] ^ Values[Index];
                Critical |= PhHighestSetBitMask64NonZero(Difference);
            }
            Projection = Critical;
        }

        //
        // The minimum stays first under this projection. If it would
        // become zero, keep one of its bits when space permits. This
        // avoids a multiplicative self-loop on ordinary graphs, keeps
        // LLVM available, and gives wide singletons a nonzero mask.
        //

        if (Stats.MinValue && !(Stats.MinValue & Projection)) {
            Guard = Stats.MinValue & (0ULL - Stats.MinValue);

            //
            // An isolated top bit hashes to the same vertex on both
            // legs with odd multipliers. Do not put a new guard into
            // bit 31. Leave zero for the bipartite solver if needed.
            //

            if (Guard > Projection) {
                Limit = 31;
            }
            if (Rtl->PopulationCount64(Projection) < Limit) {
                Projection |= Guard;
            }
        }

        //
        // Never spend the final bit on an optional gap. This avoids
        // introducing a high-bit fixed point just to join two runs.
        //

        if (JoinRuns) {
            Projection = PhJoinDownsizeRuns(Rtl, Projection, 31);
        }
    }

    if (SortedCopy) {
        Allocator->Vtbl->FreePointer(Allocator, PPV(&SortedCopy));
    }

    if (!DisableImplicitKeyDownsizing(Keys) &&
        Rtl->PopulationCount64(Projection) <= 32) {

        const ULONG DownsizedKeySizeInBytes = sizeof(ULONG);

        C_ASSERT(sizeof(ULONGLONG) == sizeof(uint64_t));
        C_ASSERT(sizeof(ULONG) == sizeof(uint32_t));

        //
        // Allocate a new array for the downsized keys.
        //

        DownsizedKeyArray = Allocator->Vtbl->Calloc(Allocator,
                                                    NumberOfKeys,
                                                    DownsizedKeySizeInBytes);

        if (!DownsizedKeyArray) {
            Result = E_OUTOFMEMORY;
            goto Error;
        }

        //
        // Downsize all 64-bit keys into the newly-allocated 32-bit array using
        // hardware parallel bit extraction (BMI2 PEXT or ARMv9 SVE2 BEXT) when
        // available, falling back to portable scalar extraction otherwise.
        //

        ASSERT(Rtl->PopulationCount64(Projection) <= 32);
        PhDownsizeKeys64To32(Rtl,
                             KeyArray,
                             (size_t)NumberOfKeys,
                             (uint64_t)Projection,
                             DownsizedKeyArray);

        //
        // Odd multipliers permute all words with the same number of
        // trailing zeros. If every word of one such class is present,
        // a common shift gives both legs the same vertices. There are at
        // most as many vertices as edges, so an ordinary graph cannot
        // peel. The smallest classes are {0x80000000} and the pair
        // {0x40000000, 0xc0000000}. Preserve legacy graph choices.
        //

        if (PopCount > 32 && Rtl->PopulationCount64(Projection) == 32) {
            ULONG Counts[32] = { 0 };
            ULONG Word;
            ULONG Zeros;

            for (Index = 0; Index < NumberOfKeys; Index++) {
                Word = DownsizedKeyArray[Index];
                if (!Word) {
                    continue;
                }
                Zeros = PhTrailingZeros32NonZero(Word);
                if (++Counts[Zeros] == (1u << (31 - Zeros))) {
                    HasCompleteOrbit = TRUE;
                    break;
                }
            }
        }

        //
        // Keys have been downsized successfully.  Update the key size, capture
        // the downsize bitmap we used, and set the "downsizing occurred" flag.
        //

        Keys->KeySizeInBytes = DownsizedKeySizeInBytes;
        Keys->KeySizeType = LongType;
        Keys->DownsizeBitmap = Projection;
        Keys->Flags.DownsizingOccurred = TRUE;

        //
        // Retain the decoded source array for file-backed tables.
        //

        if (Keys->File) {
            ASSERT(Keys->KeyArrayBaseAddress == Keys->OriginalKeyArrayBaseAddress);
        }

        //
        // Update the array address to point at our new downsized array and
        // clear the local pointer.  If the previous 64-bit array was heap
        // allocated (LoadFromArray), free it first so it does not leak.
        //

        if (!Keys->File &&
            Keys->KeyArrayBaseAddress != NULL &&
            KeysKeyArrayWasHeapAllocated(Keys)) {
            Allocator->Vtbl->FreePointer(Allocator,
                                         PPV(&Keys->KeyArrayBaseAddress));
        }

        Keys->KeyArrayBaseAddress = DownsizedKeyArray;
        DownsizedKeyArray = NULL;

        //
        // Now that we've got 32-bit keys active, run the equivalent load stats
        // routine to ensure the main invariants are still being complied with.
        //

        Result = PerfectHashKeysLoadStats32(Keys);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashKeysLoadStats32_Downsized, Result);
            goto Error;
        }

        //
        // All new projections need bounded attempt reservations.
        // Only a zero introduced by projection requires a graph change.
        //

        Keys->State.HasNewProjection = (PopCount > 32);
        Keys->State.ProjectionHasLiteralZero = (
            PopCount > 32 && KeysBitmap->Flags.HasZero
        );
        Keys->State.ProjectionHasCompleteOrbit = HasCompleteOrbit;

        //
        // Skip the final bitmap representation and copying of stats; the
        // 32-bit load stats routine above takes precedence now that we've
        // downsized our keys.
        //

        goto End;
    }

    //
    // Only retained 64-bit keys need these histograms.  Counts are
    // independent of order, and the sorted copy has already been freed.
    // Each iteration clears exactly one set bit, giving us the population
    // count without a separate scan.
    //

    for (Index = 0; Index < NumberOfKeys; Index++) {
        Key = KeyArray[Index];
        PopCount = 0;
        while (Key) {
            Bit = PhTrailingZeros64NonZero(Key);
            Key &= Key - 1ULL;
            Stats.BitCount[Bit] += 1;
            PopCount++;
        }
        Stats.PopCount[PopCount] += 1;
    }

    //
    // Construct a string representation of the bitmap.
    //

    Key = Bitmap;
    String = (PCHAR)&KeysBitmap->String;

    for (Bit = 0; Bit < 64; Bit++) {
        Offset = (63 - Bit);
        String[Offset] = ((Key & (1ULL << Bit)) != 0) ? '1' : '0';
    }

    //
    // Copy the local stack structure back to the keys instance then finish
    // up.
    //

    CopyMemory(&Keys->Stats, &Stats, sizeof(Keys->Stats));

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
    // Free the downsized array if non-null.
    //

    if (DownsizedKeyArray) {
        Allocator->Vtbl->FreePointer(Allocator, PPV(&DownsizedKeyArray));
    }

    return Result;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

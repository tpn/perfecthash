/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    PerfectHashKeys.h

Abstract:

    This is the private header file for the PERFECT_HASH_KEYS component of the
    perfect hash table library.  It defines the structure, and function pointer
    typedefs for the initialize and rundown functions.

--*/

#pragma once

#include "stdafx.h"

//
// N.B. It is critical that these two macros are kept in sync; if you change
//      one, change the other.
//

#define DEFAULT_KEY_SIZE_IN_BYTES sizeof(ULONG)
#define DEFAULT_KEY_TYPE LongType
#define PH_MAXIMUM_CHM_KEYS 2000000000u

FORCEINLINE
BOOLEAN
IsTextKeysPath(
    _In_ PCUNICODE_STRING KeysPath
    )
{
    PCWSTR Suffix;
    SIZE_T Length = KeysPath->Length / sizeof(WCHAR);

    if (Length < 4) {
        return FALSE;
    }

    Suffix = KeysPath->Buffer + Length - 4;
    return (Suffix[0] == L'.' &&
            (Suffix[1] == L't' || Suffix[1] == L'T') &&
            (Suffix[2] == L'x' || Suffix[2] == L'X') &&
            (Suffix[3] == L't' || Suffix[3] == L'T'));
}

//
// Define the PERFECT_HASH_KEYS_FLAGS structure.
//

typedef union _PERFECT_HASH_KEYS_STATE {
    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // When set, indicates a keys file has been loaded successfully.
        //

        ULONG Loaded:1;

        //
        // Hazards of a new projection. Preserve legacy graph choices.
        //

        ULONG HasNewProjection:1;
        ULONG ProjectionHasCompleteOrbit:1;
        ULONG ProjectionHasLiteralZero:1;
        ULONG Unused:28;
    };

    LONG AsLong;
    ULONG AsULong;
} PERFECT_HASH_KEYS_STATE;
C_ASSERT(sizeof(PERFECT_HASH_KEYS_STATE) == sizeof(ULONG));
typedef PERFECT_HASH_KEYS_STATE *PPERFECT_HASH_KEYS_STATE;

#ifndef PH_CUDA

//
// Odd multipliers permute keys with the same number of trailing
// zeros. A complete class gives both legs the same vertex set under
// a common shift, so the graph has at most as many vertices as edges.
// The smallest classes are the high bit and the pair at one and three
// quarters of the key domain. Repeated inputs to a multiplier also
// count as separate edges and cannot increase the vertex bound.
//

static
inline
BOOLEAN
PhSaturatesOrbit(
    _In_ ULONGLONG Key,
    _In_ ULONG HighBit,
    _Inout_updates_(HighBit + 1) PULONG Counts
    )
{
    ULONG Zeros;

    if (!Key) {
        return FALSE;
    }
    Zeros = PhTrailingZeros64NonZero(Key);
    return (++Counts[Zeros] == (1ULL << (HighBit - Zeros)));
}

//
// Each set bit identifies a complete class by its lowest set bit.
// The lowest bit of the mask identifies the largest complete class.
//

static
inline
ULONGLONG
PhCompleteOrbitMask(
    _In_ const VOID *Array,
    _In_ ULONGLONG Count,
    _In_ BOOLEAN Native
    )
{
    ULONGLONG Index;
    ULONG Counts[64] = { 0 };
    ULONG HighBit = Native ? 63 : 31;
    ULONGLONG Mask = 0;
    ULONGLONG Key;

    for (Index = 0; Index < Count; Index++) {
        Key = Native ? ((const ULONGLONG *)Array)[Index] :
                       ((const ULONG *)Array)[Index];
        if (PhSaturatesOrbit(Key, HighBit, Counts)) {
            Mask |= Key & (0ULL - Key);
        }
    }
    return Mask;
}

#endif // PH_CUDA

#define IsLoadedKeys(Keys) ((Keys)->State.Loaded == TRUE)
#define SkipKeysVerification(Keys) \
    ((Keys)->LoadFlags.SkipKeysVerification == TRUE)

#define DisableImplicitKeyDownsizing(Keys) \
    ((Keys)->LoadFlags.DisableImplicitKeyDownsizing == TRUE)

#define KeysWereDownsized(Keys) \
    ((Keys)->Flags.DownsizingOccurred == TRUE)

#define KeysKeyArrayWasHeapAllocated(Keys) \
    ((Keys)->Flags.KeyArrayIsHeapAllocated == TRUE)

//
// Define the PERFECT_HASH_KEYS_STATS structure.
//

typedef struct _PERFECT_HASH_KEYS_STATS {

    PERFECT_HASH_KEYS_BITMAP KeysBitmap;

    ULONGLONG MinValue;
    ULONGLONG MaxValue;

    //
    // Histograms for capturing the count of each bit in the key set, and count
    // of popcounts (number of set bits) for each key in the set.
    //

    ULONG BitCount[64];
    ULONG PopCount[65];
    ULONG Padding;

} PERFECT_HASH_KEYS_STATS;
typedef PERFECT_HASH_KEYS_STATS *PPERFECT_HASH_KEYS_STATS;

//
// Define the PERFECT_HASH_KEYS structure.
//

typedef struct _Struct_size_bytes_(SizeOfStruct) _PERFECT_HASH_KEYS {

    COMMON_COMPONENT_HEADER(PERFECT_HASH_KEYS);

    //
    // Size of each key element, in bytes.  If downsizing has occurred, this
    // will reflect the downsized key size.
    //

    ULONG KeySizeInBytes;
    TYPE KeySizeType;

    //
    // Original size of each key element, in bytes.  If downsizing has occurred,
    // this will reflect the original key size specified during Load(); if not,
    // it will be identical to SizeOfKeyInBytes.
    //

    ULONG OriginalKeySizeInBytes;
    TYPE OriginalKeySizeType;

    //
    // Load flags provided to the Load() routine.
    //

    PERFECT_HASH_KEYS_LOAD_FLAGS LoadFlags;

    //
    // Pad out to an 8-byte boundary.
    //

    ULONG Padding;

    //
    // The bitmap used to perform key downsizing, if applicable.  This is used
    // to extract up to 32 bits from a 64 bit value via _pext_u64().
    //
    // Invariant:
    //
    //      PopulationCount64(DownsizeBitmap) <= 32
    //

    ULONGLONG DownsizeBitmap;

    //
    // Number of keys in the mapping.
    //

    ULARGE_INTEGER NumberOfKeys;

    //
    // Number of keys rounded up to a power of 2 is referred to as the number of
    // edges.  Calling it 'NumberOfEdges' instead of 'NumberOfKeysRoundedUpPow2'
    // is a bit of a leaky abstraction, as keys shouldn't need to know details
    // about the perfect hash algorithm implementation.  On the flip side, we
    // use the terms NumberOfEdges and KeysToEdgesRatio frequently throughout
    // the code base, so pragmatism beats perfection in this case.
    //

    ULARGE_INTEGER NumberOfEdges;

    //
    // Ratio of keys to edges.
    //

    DOUBLE KeysToEdgesRatio;

    //
    // Reference to a file instance backing the keys.
    //

    PPERFECT_HASH_FILE File;

    //
    // Original file keys (mapped or decoded) and active solver keys.
    // Only a successful projection introduces a second allocation.
    //

    PVOID OriginalKeyArrayBaseAddress;
    PVOID KeyArrayBaseAddress;

    //
    // Capture simple statistics about the keys that were loaded.
    //

    PERFECT_HASH_KEYS_STATS Stats;

    //
    // Backing interface.
    //

    PERFECT_HASH_KEYS_VTBL Interface;

} PERFECT_HASH_KEYS;
typedef PERFECT_HASH_KEYS *PPERFECT_HASH_KEYS;

//
// For a file the heap bit describes the decoded original array (text
// or widened binary keys). Projection alone does not set it.
//

FORCEINLINE
BOOLEAN
PhDecodedOrNativeFileKeys(
    _In_ PPERFECT_HASH_KEYS Keys
    )
{
    return (Keys->File &&
            (KeysKeyArrayWasHeapAllocated(Keys) ||
             Keys->KeySizeInBytes == sizeof(ULONGLONG)));
}

#define TryAcquirePerfectHashKeysLockExclusive(Keys) \
    TryAcquireSRWLockExclusive(&Keys->Lock)

#define AcquirePerfectHashKeysLockExclusive(Keys) \
    AcquireSRWLockExclusive(&Keys->Lock)

#define ReleasePerfectHashKeysLockExclusive(Keys) \
    ReleaseSRWLockExclusive(&Keys->Lock)

#define TryAcquirePerfectHashKeysLockShared(Keys) \
    TryAcquireSRWLockShared(&Keys->Lock)

#define AcquirePerfectHashKeysLockShared(Keys) \
    AcquireSRWLockShared(&Keys->Lock)

#define ReleasePerfectHashKeysLockShared(Keys) \
    ReleaseSRWLockShared(&Keys->Lock)

typedef
_Must_inspect_result_
HRESULT
(NTAPI PERFECT_HASH_KEYS_INITIALIZE)(
    _In_ PPERFECT_HASH_KEYS Keys
    );
typedef PERFECT_HASH_KEYS_INITIALIZE
      *PPERFECT_HASH_KEYS_INITIALIZE;

typedef
VOID
(NTAPI PERFECT_HASH_KEYS_RUNDOWN)(
    _In_ _Post_ptr_invalid_ PPERFECT_HASH_KEYS Keys
    );
typedef PERFECT_HASH_KEYS_RUNDOWN
      *PPERFECT_HASH_KEYS_RUNDOWN;

typedef
_Must_inspect_result_
HRESULT
(NTAPI PERFECT_HASH_KEYS_LOAD_STATS)(
    _In_ PPERFECT_HASH_KEYS Keys
    );
typedef PERFECT_HASH_KEYS_LOAD_STATS
      *PPERFECT_HASH_KEYS_LOAD_STATS;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PERFECT_HASH_KEYS_LOAD_FROM_ARRAY)(
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_opt_ PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    _In_ ULONG KeySizeInBytes,
    _In_ ULONGLONG NumberOfKeys,
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) PVOID KeysArray
    );
typedef PERFECT_HASH_KEYS_LOAD_FROM_ARRAY
      *PPERFECT_HASH_KEYS_LOAD_FROM_ARRAY;

typedef
_Must_inspect_result_
HRESULT
(NTAPI TRY_EXTRACT_KEY_SIZE_FROM_FILENAME)(
    _In_ PPERFECT_HASH_PATH KeysPath,
    _Out_ PULONG KeySizeInBytes
    );
typedef TRY_EXTRACT_KEY_SIZE_FROM_FILENAME *PTRY_EXTRACT_KEY_SIZE_FROM_FILENAME;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PERFECT_HASH_KEYS_LOAD_TABLE_SIZE)(
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _Out_opt_ PPERFECT_HASH_FILE *File,
    _Out_ PULARGE_INTEGER RequestedNumberOfTableElements
    );
typedef PERFECT_HASH_KEYS_LOAD_TABLE_SIZE *PPERFECT_HASH_KEYS_LOAD_TABLE_SIZE;

//
// Forward decl for CUDA.
//

struct _CU;
struct _PH_CU_DEVICE;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PERFECT_HASH_KEYS_COPY_TO_CU_DEVICE)(
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ struct _CU *Cu,
    _In_ struct _PH_CU_DEVICE *Device
    );
typedef PERFECT_HASH_KEYS_COPY_TO_CU_DEVICE
      *PPERFECT_HASH_KEYS_COPY_TO_CU_DEVICE;

#ifndef __INTELLISENSE__
extern TRY_EXTRACT_KEY_SIZE_FROM_FILENAME TryExtractKeySizeFromFilename;
extern PERFECT_HASH_KEYS_INITIALIZE PerfectHashKeysInitialize;
extern PERFECT_HASH_KEYS_RUNDOWN PerfectHashKeysRundown;
extern PERFECT_HASH_KEYS_LOAD_STATS PerfectHashKeysLoadStats32;
extern PERFECT_HASH_KEYS_LOAD_STATS PerfectHashKeysLoadStats64;
extern PERFECT_HASH_KEYS_LOAD_TABLE_SIZE PerfectHashKeysLoadTableSize;
extern PERFECT_HASH_KEYS_LOAD PerfectHashKeysLoad;
extern PERFECT_HASH_KEYS_LOAD_FROM_ARRAY PerfectHashKeysLoadFromArray;
extern PERFECT_HASH_KEYS_GET_FLAGS PerfectHashKeysGetFlags;
extern PERFECT_HASH_KEYS_GET_ADDRESS PerfectHashKeysGetAddress;
extern PERFECT_HASH_KEYS_GET_BITMAP PerfectHashKeysGetBitmap;
extern PERFECT_HASH_KEYS_GET_FILE PerfectHashKeysGetFile;
extern PERFECT_HASH_KEYS_COPY_TO_CU_DEVICE PerfectHashKeysCopyToCuDevice;
#endif

VOID
ReleaseKeysData(
    _Inout_ PPERFECT_HASH_KEYS Keys
    );

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

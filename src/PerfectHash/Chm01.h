/*++

Copyright (c) 2018-2022 Trent Nelson <trent@trent.me>

Module Name:

    Chm01.h

Abstract:

    This is the header file for the Chm01.c module, which is our first pass
    at the CHM perfect hash table algorithm.  It defines types related to the
    implementation of the CHM algorithm.  Chm02.c is based on Chm01.c, and is
    used to explore the viability of CUDA support.  Thus, some symbols in this
    file have 02 appended to them if they're specific to the Chm02.c module
    (instead of the 01 suffix for Chm01.c functionality).

--*/

#pragma once

#include "stdafx.h"

//
// Declare the main work and file work callback functions.
//

extern PERFECT_HASH_MAIN_WORK_CALLBACK ProcessGraphCallbackChm01;
extern PERFECT_HASH_MAIN_WORK_CALLBACK ProcessGraphCallbackChm02;
extern PERFECT_HASH_CONSOLE_WORK_CALLBACK ProcessConsoleCallbackChm01;
extern PERFECT_HASH_FILE_WORK_CALLBACK FileWorkCallbackChm01;

typedef
_Must_inspect_result_
_Success_(return >= 0)
_When_(
    Item->Flags.PrepareOnce == TRUE,
    _Pre_satisfies_(*Item->FilePointer == NULL)
)
HRESULT
(NTAPI PREPARE_FILE)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PFILE_WORK_ITEM Item,
    _In_ PPERFECT_HASH_PATH Path,
    _In_ PLARGE_INTEGER EndOfFile,
    _In_opt_ HANDLE DependentEvent
    );
typedef PREPARE_FILE *PPREPARE_FILE;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI UNMAP_FILE)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PFILE_WORK_ITEM Item
    );
typedef UNMAP_FILE *PUNMAP_FILE;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI CLOSE_FILE)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PFILE_WORK_ITEM Item
    );
typedef CLOSE_FILE *PCLOSE_FILE;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PREPARE_GRAPH_INFO)(
    _In_ PPERFECT_HASH_TABLE Table,
    _When_(PrevInfo == NULL, _Out_)
    _When_(PrevInfo != NULL, _Inout_)
        PGRAPH_INFO Info,
    _Out_opt_ PGRAPH_INFO PrevInfo
    );
typedef PREPARE_GRAPH_INFO *PPREPARE_GRAPH_INFO;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PREPARE_TABLE_OUTPUT_DIRECTORY)(
    _In_ PPERFECT_HASH_TABLE Table
    );
typedef PREPARE_TABLE_OUTPUT_DIRECTORY *PPREPARE_TABLE_OUTPUT_DIRECTORY;

extern PREPARE_FILE PrepareFileChm01;
extern UNMAP_FILE UnmapFileChm01;
extern CLOSE_FILE CloseFileChm01;

extern PREPARE_TABLE_OUTPUT_DIRECTORY PrepareTableOutputDirectory;

extern PREPARE_GRAPH_INFO PrepareGraphInfoChm01;
extern PREPARE_GRAPH_INFO PrepareGraphInfoChm02;

//
//
// Internal methods private to Chm01.c and Chm01Compat.c.
//

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PREPARE_GRAPH_INFO)(
    _In_ PPERFECT_HASH_TABLE Table,
    _When_(PrevInfo == NULL, _Out_)
    _When_(PrevInfo != NULL, _Inout_)
        PGRAPH_INFO Info,
    _Out_opt_ PGRAPH_INFO PrevInfo
    );
typedef PREPARE_GRAPH_INFO *PPREPARE_GRAPH_INFO;

extern PREPARE_GRAPH_INFO PrepareGraphInfoChm01;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PREPARE_TABLE_OUTPUT_DIRECTORY)(
    _In_ PPERFECT_HASH_TABLE Table
    );
typedef PREPARE_TABLE_OUTPUT_DIRECTORY *PPREPARE_TABLE_OUTPUT_DIRECTORY;

extern PREPARE_TABLE_OUTPUT_DIRECTORY PrepareTableOutputDirectory;

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
PrintCurrentContextStatsChm01(
    _In_ PPERFECT_HASH_CONTEXT Context
    );

//
// Helper macro for adding a 4-space indent to the output stream.
//

#define INDENT() {            \
    Long = (PULONG)Output;    \
    *Long = Indent;           \
    Output += sizeof(Indent); \
}

//
// Define helper macros for checking prepare and save file work errors.
//

#define EXPAND_AS_CHECK_ERRORS(                                      \
    Verb, VUpper, Name, Upper,                                       \
    EofType, EofValue,                                               \
    Suffix, Extension, Stream, Base                                  \
)                                                                    \
    if (Verb##Name.NumberOfErrors > 0) {                             \
        Result = Verb##Name.LastResult;                              \
        if (Result == S_OK || Result == E_UNEXPECTED) {              \
            Result = PH_E_ERROR_DURING_##VUpper##_##Upper;           \
        }                                                            \
        PH_ERROR(                                                    \
            CreatePerfectHashTableImplChm01_ErrorDuring##Verb##Name, \
            Result                                                   \
        );                                                           \
        goto Error;                                                  \
    }

#define CHECK_ALL_PREPARE_ERRORS() \
    PREPARE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_CHECK_ERRORS)

#define CHECK_ALL_SAVE_ERRORS() \
    SAVE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_CHECK_ERRORS)

//
// Shared Lemire FastRange32 non-power-of-two sizing & Bipartite CHM01 hash
// helpers.  HalfVertices is always rounded up to a multiple of 16 so total
// vertices (2 * HalfVertices) is a multiple of 32, keeping Assigned arrays an
// exact multiple of 64-byte cache lines for both 16-bit and 32-bit elements.
//

FORCEINLINE
ULONGLONG
PhChm01ComputeInitialFastRangeVertices(
    _In_ ULONG NumberOfKeys
    )
{
    ULONGLONG Keys = (ULONGLONG)NumberOfKeys;
    ULONGLONG Half = ALIGN_UP(Keys + ((Keys + 19ULL) / 20ULL) + 8ULL, 16ULL);
    if (Half < 16ULL) {
        Half = 16ULL;
    }
    return (Half << 1ULL);
}

//
// Keep the second bank 33 cache lines past a 4 KiB boundary once the
// first bank exceeds 32 KiB.  The extra elements belong to Bank 1.
//

FORCEINLINE
ULONGLONG
PhChm01SkewBank(
    _In_ ULONGLONG Bank,
    _In_ BOOLEAN Assigned16
    )
{
    ULONGLONG Page = Assigned16 ? 2048 : 1024;
    ULONGLONG Target = Assigned16 ? 1056 : 528;

    if (Bank > 8 * Page) {
        Bank += (Target - Bank) & (Page - 1);
    }
    return Bank;
}

FORCEINLINE
ULONGLONG
PhChm01ComputeCacheSkewedFastRangeVertices(
    _In_ ULONG NumberOfKeys,
    _In_ BOOLEAN UsingAssigned16
    )
{
    ULONGLONG Half = PhChm01ComputeInitialFastRangeVertices(NumberOfKeys) / 2;
    ULONGLONG Alignment = UsingAssigned16 ? 32 : 16;

    return 2 * PhChm01SkewBank(ALIGN_UP(Half, Alignment), UsingAssigned16);
}

//
// Compute in 64 bits and publish the pair together only on success.
//

FORCEINLINE
BOOLEAN
PhChm01GrowFastRangeBanks(
    _Inout_ PULONG Bank1,
    _Inout_ PULONG Bank2,
    _In_ BOOLEAN Assigned16,
    _In_ BOOLEAN Skew
    )
{
    ULONGLONG Alignment = Assigned16 ? 32 : 16;
    ULONGLONG First = *Bank1;
    ULONGLONG Second = *Bank2;

    First = ALIGN_UP(First + (First >> 2) + Alignment, Alignment);
    Second = ALIGN_UP(Second + (Second >> 2) + Alignment, Alignment);
    if (Skew) {
        First = PhChm01SkewBank(First, Assigned16);
        if (*Bank1 == *Bank2) {
            Second = First;
        }
    }
    if (First + Second > 0xffffffffULL) {
        return FALSE;
    }

    *Bank1 = (ULONG)First;
    *Bank2 = (ULONG)Second;
    return TRUE;
}

//
// Keep the cache targets in elements.  Converting the target to a ratio
// and back can round a full cache line up, or move the skew to the next
// page.  Derive the other bank again after applying the DTLB cap.
//

FORCEINLINE
VOID
PhChm01PresetCounts(
    _In_ ULONG Preset,
    _In_ ULONG NumberOfKeys,
    _In_ ULONG ElementBytes,
    _In_ ULONG PageBytes,
    _Out_ DOUBLE *Count1,
    _Out_ DOUBLE *Count2
    )
{
    DOUBLE Keys = NumberOfKeys;
    DOUBLE Product = 1.10 * Keys * Keys;
    DOUBLE Limit = (8u << 20) / ElementBytes;
    DOUBLE L1 = (24u << 10) / ElementBytes;
    DOUBLE L2 = ((512u << 10) - 4096 + 2112) / ElementBytes;
    DOUBLE First;
    DOUBLE Second;

    if (Preset == FastRangePresetAuto) {
        if (Keys * 0.18 <= L1) {
            Preset = FastRangePresetL1;
        } else if (Keys * 1.05 > Limit) {
            Preset = FastRangePresetL3;
        } else {
            Preset = FastRangePresetL2;
        }
    }

    if (Preset == FastRangePresetL3) {
        First = 0.44 * Keys;
        Second = 2.50 * Keys;
    } else {
        if (Preset == FastRangePresetL1) {
            First = L1 < 0.18 * Keys ? 0.18 * Keys : L1;
        } else {
            First = L2 < 0.20 * Keys ? 0.20 * Keys : L2;
        }
        First = First > Keys ? Keys : First;
        Second = Product / First;
    }

    if (PageBytes == 4096 && Limit >= 1.05 * Keys && Second > Limit) {
        Second = Limit;
        First = Product / Second;
        First = First < 0.44 * Keys ? 0.44 * Keys : First;
    }
    *Count1 = First;
    *Count2 = Second;
}

typedef struct _PH_FAST_RANGE_OPTIONS {
    DOUBLE Ratio1;
    DOUBLE Ratio2;
    ULONG Elements1;
    ULONG Elements2;
    ULONG Preset;
    ULONG Padding;
} PH_FAST_RANGE_OPTIONS, *PPH_FAST_RANGE_OPTIONS;

HRESULT
PhChm01InitializeFastRangeBanks(
    _Inout_ PPERFECT_HASH_TABLE Table,
    _In_ PPH_FAST_RANGE_OPTIONS Options
    );

HRESULT
PhChm01ResizeFastRangeBanks(
    _Inout_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Count
    );

FORCEINLINE
ULONGLONG
PhChm01GrowFastRangeVertices(
    _In_ ULONGLONG CurrentVertices
    )
{
    ULONG First = (ULONG)((CurrentVertices + 1) >> 1);
    ULONG Second = First;

    if (CurrentVertices > 0xffffffffULL ||
        !PhChm01GrowFastRangeBanks(&First, &Second, FALSE, FALSE)) {
        return 0x100000000ULL;
    }
    return (ULONGLONG)First + Second;
}

FORCEINLINE
ULONG
PhFastRange32(
    _In_ ULONG Hash,
    _In_ ULONG Range
    )
{
    return (ULONG)(((ULONGLONG)Hash * (ULONGLONG)Range) >> 32ULL);
}

//
// Derive the high word using SplitMix64 and retain the seed as the low
// word so the solver controls multiplier parity. Multiplying every seed
// by one fixed constant would make its inverse collide with zero for
// every seed when we take the high word of the product.
//

FORCEINLINE
ULONGLONG
PhChm01NativeMultiplier(
    _In_ ULONG Seed
    )
{
    ULONGLONG Value;

    Value = Seed + 0x9E3779B97F4A7C15ULL;
    Value ^= Value >> 30;
    Value *= 0xBF58476D1CE4E5B9ULL;
    Value ^= Value >> 27;
    Value *= 0x94D049BB133111EBULL;
    Value ^= Value >> 31;
    return (Value & 0xFFFFFFFF00000000ULL) | Seed;
}

//
// Expand the seeds once per pass over a set of native keys.
//

typedef struct _CHM01_NATIVE_HASH {
    ULONGLONG Multiplier1;
    ULONGLONG Multiplier2;
    ULONG Shift1;
    ULONG Shift2;
    ULONG Mask;
    BOOL SharedShift;
} CHM01_NATIVE_HASH, *PCHM01_NATIVE_HASH;
typedef const CHM01_NATIVE_HASH *PCCHM01_NATIVE_HASH;

FORCEINLINE
VOID
PhChm01PrepareHash64(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_reads_(3) PULONG Seeds,
    _Out_ PCHM01_NATIVE_HASH Hash
    )
{
    Hash->Mask = Table->HashMask;
    Hash->Multiplier1 = PhChm01NativeMultiplier(Seeds[0]);
    Hash->Multiplier2 = PhChm01NativeMultiplier(Seeds[1]);
    Hash->SharedShift = (Table->HashFunctionId ==
                         PerfectHashHashMultiplyShiftRXFunctionId);
    Hash->Shift1 = Seeds[2] & 31u;
    Hash->Shift2 = Hash->SharedShift ? Hash->Shift1 : ((Seeds[2] >> 8) & 31u);
}

FORCEINLINE
ULONGLONG
PhChm01HashPair64(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONGLONG Key,
    _In_ PCCHM01_NATIVE_HASH Hash
    )
{
    ULONG U1;
    ULONG U2;
    ULARGE_INTEGER Pair;

    U1 = (ULONG)((Key * Hash->Multiplier1) >> 32);
    U2 = (ULONG)((Key * Hash->Multiplier2) >> 32);

    if (Table->State.UsingFastRange) {
        if (!Hash->SharedShift) {
            U1 = RotateRight32(U1, Hash->Shift1);
            U2 = RotateRight32(U2, Hash->Shift2);
        }
        Pair.LowPart = PhFastRange32(U1, Table->Bank1Elements);
        Pair.HighPart = Table->Bank1Elements +
                        PhFastRange32(U2, Table->Bank2Elements);
    } else {
        Pair.LowPart = (U1 >> Hash->Shift1) & Hash->Mask;
        Pair.HighPart = (U2 >> Hash->Shift2) & Hash->Mask;
        if (Table->State.UsingBipartite) {
            Pair.HighPart += Table->Bank1Elements;
        }
    }

    return Pair.QuadPart;
}

FORCEINLINE
ULONG
PhChm01Index64(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONGLONG Key,
    _In_ PCCHM01_NATIVE_HASH Hash,
    _In_ PVOID Assigned,
    _In_ BOOLEAN UsingAssigned16
    )
{
    ULONG ValueHigh;
    ULONG ValueLow;
    ULARGE_INTEGER Pair;

    Pair.QuadPart = PhChm01HashPair64(Table, Key, Hash);
    if (UsingAssigned16) {
        ValueHigh = ((PUSHORT)Assigned)[Pair.HighPart];
        ValueLow = ((PUSHORT)Assigned)[Pair.LowPart];
    } else {
        ValueHigh = ((PULONG)Assigned)[Pair.HighPart];
        ValueLow = ((PULONG)Assigned)[Pair.LowPart];
    }
    return (ValueLow + ValueHigh) & Table->IndexMask;
}

FORCEINLINE
ULONGLONG
PhChm01HashPair32(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _In_reads_(2) PULONG Seeds,
    _In_ ULONG Mask
    )
{
    ULARGE_INTEGER Result;

    if (Table->State.UsingFastRange != FALSE) {
        ULONG U1 = 0;
        ULONG U2 = 0;
        const ULONG Seed1 = Seeds[0];
        const ULONG Seed2 = Seeds[1];
        ULONG_BYTES Seed3;

        Seed3.AsULong = Seeds[2];

        switch ((ULONG)Table->HashFunctionId) {
            case PerfectHashHashMultiplyShiftRFunctionId:
                U1 = RotateRight32(Key * Seed1, Seed3.Byte1 & 31u);
                U2 = RotateRight32(Key * Seed2, Seed3.Byte2 & 31u);
                break;

            case PerfectHashHashMultiplyShiftRXFunctionId:
                U1 = Key * Seed1;
                U2 = Key * Seed2;
                break;

            case PerfectHashHashMulshrolate2RXFunctionId:
                U1 = RotateRight32(Key * Seed1, Seed3.Byte2 & 31u);
                U2 = RotateRight32(Key * Seed2, Seed3.Byte3 & 31u);
                break;

            case PerfectHashHashMulshrolate4RXFunctionId:
                U1 = RotateRight32(Key * Seed1, Seed3.Byte2 & 31u) * Seeds[3];
                U2 = RotateRight32(Key * Seed2, Seed3.Byte3 & 31u) * Seeds[4];
                break;

            case PerfectHashHashXorShiftMultiplyRXFunctionId:
                U1 = (Key ^ (Key >> (Seed3.Byte2 & 31u))) * Seed1;
                U2 = (Key ^ (Key >> (Seed3.Byte3 & 31u))) * Seed2;
                break;

            case PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId:
                U1 = Key * Seed1;
                U1 = (U1 ^ (U1 >> (Seed3.Byte2 & 31u))) * Seeds[3];
                U2 = Key * Seed2;
                U2 = (U2 ^ (U2 >> (Seed3.Byte3 & 31u))) * Seeds[4];
                break;

            default:
                ASSERT(FALSE);
                Result.QuadPart = 0;
                return Result.QuadPart;
        }

        Result.LowPart = PhFastRange32(U1, Table->Bank1Elements);
        Result.HighPart = Table->Bank1Elements +
                          PhFastRange32(U2, Table->Bank2Elements);
        return Result.QuadPart;
    }

    Result.QuadPart = SeededHashExRoutines[Table->HashFunctionId](
        Key,
        Seeds,
        Mask
    );

    if (Table->State.UsingBipartite != FALSE) {
        Result.HighPart += Table->Bank1Elements;
    }

    return Result.QuadPart;
}

FORCEINLINE
ULONG
PhChm01HashPair16(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _In_reads_(2) PULONG Seeds,
    _In_ USHORT Mask
    )
{
    if (Table->State.UsingBipartite != FALSE ||
        Table->State.UsingFastRange != FALSE) {
        ULARGE_INTEGER Pair32;
        ULONG_INTEGER Result16;

        Pair32.QuadPart = PhChm01HashPair32(Table, Key, Seeds, Table->HashMask);
        Result16.LowPart = (USHORT)Pair32.LowPart;
        Result16.HighPart = (USHORT)Pair32.HighPart;
        return Result16.LongPart;
    }

    return SeededHash16ExRoutines[Table->HashFunctionId](Key, Seeds, Mask);
}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

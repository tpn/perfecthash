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
// Computes a cache-set-skewed FastRange vertex count (2 * HalfVertices) such
// that Bank 2 starts at an odd +33 cache-line (2,112-byte = half-L1d + 1 set)
// offset mod 4,096 relative to Bank 1 whenever total assignment storage exceeds
// 32 KiB (L1d capacity).  Adjusting HalfVertices directly avoids introducing
// an unindexed gap between Bank 1 [0, Half) and Bank 2 [Half, 2 * Half) while
// growing each bank by less than one 4 KiB page.
//
// N.B. Staged as an opt-in helper (exercised by tests/GraphKeysSubsetTest.c)
//      rather than replacing PhChm01ComputeInitialFastRangeVertices by default
//      so persisted .pht1 table dimensions and pinned benchmark seeds remain
//      unchanged.
//

FORCEINLINE
ULONGLONG
PhChm01ComputeCacheSkewedFastRangeVertices(
    _In_ ULONG NumberOfKeys,
    _In_ BOOLEAN UsingAssigned16
    )
{
    ULONGLONG TotalVertices;
    ULONGLONG Half;
    ULONGLONG MinSkewHalf;
    ULONGLONG PageElements;
    ULONGLONG TargetResidue;
    ULONGLONG CurrentResidue;

    TotalVertices = PhChm01ComputeInitialFastRangeVertices(NumberOfKeys);
    Half = TotalVertices >> 1ULL;
    MinSkewHalf = UsingAssigned16 ? 8192ULL : 4096ULL;
    PageElements = UsingAssigned16 ? 2048ULL : 1024ULL;
    TargetResidue = UsingAssigned16 ? 1056ULL : 528ULL;

    if (Half > MinSkewHalf) {
        CurrentResidue = Half & (PageElements - 1ULL);
        if (CurrentResidue <= TargetResidue) {
            Half += (TargetResidue - CurrentResidue);
        } else {
            Half += (PageElements - CurrentResidue + TargetResidue);
        }
    }

    return (Half << 1ULL);
}

FORCEINLINE
ULONGLONG
PhChm01GrowFastRangeVertices(
    _In_ ULONGLONG CurrentVertices
    )
{
    ULONGLONG PrevHalf = (CurrentVertices + 1ULL) >> 1ULL;
    ULONGLONG NewHalf = ALIGN_UP(PrevHalf + (PrevHalf >> 2ULL) + 16ULL, 16ULL);
    if (NewHalf <= PrevHalf) {
        NewHalf = PrevHalf + 16ULL;
    }
    return (NewHalf << 1ULL);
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
        const ULONG HalfVertices = Mask;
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

        Result.LowPart = PhFastRange32(U1, HalfVertices);
        Result.HighPart = HalfVertices + PhFastRange32(U2, HalfVertices);
        return Result.QuadPart;
    }

    Result.QuadPart = SeededHashExRoutines[Table->HashFunctionId](
        Key,
        Seeds,
        Mask
    );

    if (Table->State.UsingBipartite != FALSE) {
        Result.HighPart += Table->HashModulus;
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

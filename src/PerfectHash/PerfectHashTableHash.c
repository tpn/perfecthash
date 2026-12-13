/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    PerfectHashTableHash.c

Abstract:

    This module implements routines that hash a 32-bit value into a 64-bit
    value comprised of two independent 32-bit hashes.  Each routine corresponds
    to one of the PERFECT_HASH_HASH_FUNCTION_ID enumerations.

--*/

#include "stdafx.h"

#define SEED1 Seed1
#define SEED2 Seed2
#define SEED3 Seed3
#define SEED4 Seed4
#define SEED5 Seed5

#define SEED3_BYTE1 (Seed3.Byte1 & 31u)
#define SEED3_BYTE2 (Seed3.Byte2 & 31u)
#define SEED3_BYTE3 (Seed3.Byte3 & 31u)
#define SEED3_BYTE4 (Seed3.Byte4 & 31u)

NOINLINE
HRESULT
PerfectHashTableSeededHashNull(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    ULONG NumberOfSeeds,
    PULONG Seeds,
    PULONGLONG Hash
    )
{
    UNREFERENCED_PARAMETER(Table);
    UNREFERENCED_PARAMETER(Key);
    UNREFERENCED_PARAMETER(NumberOfSeeds);
    UNREFERENCED_PARAMETER(Seeds);
    UNREFERENCED_PARAMETER(Hash);
    return S_OK;
}

NOINLINE
HRESULT
PerfectHashTableHashNull(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    PULONGLONG Hash
    )
{
    PTABLE_INFO_ON_DISK TableInfo = Table->TableInfoOnDisk;
    return PerfectHashTableSeededHashNull(Table,
                                          Key,
                                          TableInfo->NumberOfSeeds,
                                          &TableInfo->FirstSeed,
                                          Hash);
}

_Use_decl_annotations_
HRESULT
PerfectHashTableSeededHashMultiplyShiftR(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    ULONG NumberOfSeeds,
    PULONG Seeds,
    PULONGLONG Hash
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG_BYTES Seed3;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG DownsizedKey;
    ULARGE_INTEGER Result;

    UNREFERENCED_PARAMETER(Table);

    if (!ARGUMENT_PRESENT(Seeds) || !ARGUMENT_PRESENT(Hash)) {
        return E_POINTER;
    }

    if (NumberOfSeeds < 3) {
        return PH_E_INVALID_NUMBER_OF_SEEDS;
    }

    Seed1 = Seeds[0];
    Seed2 = Seeds[1];
    Seed3.AsULong = Seeds[2];
    DownsizedKey = Key;

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = Vertex1 >> SEED3_BYTE1;

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = Vertex2 >> SEED3_BYTE2;

    if (Vertex1 == Vertex2) {
        return E_FAIL;
    }

    Result.LowPart = Vertex1;
    Result.HighPart = Vertex2;

    *Hash = Result.QuadPart;

    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableSeededHashMultiplyShiftRX(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    ULONG NumberOfSeeds,
    PULONG Seeds,
    PULONGLONG Hash
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG_BYTES Seed3;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG DownsizedKey;
    ULARGE_INTEGER Result;

    UNREFERENCED_PARAMETER(Table);

    if (!ARGUMENT_PRESENT(Seeds) || !ARGUMENT_PRESENT(Hash)) {
        return E_POINTER;
    }

    if (NumberOfSeeds < 3) {
        return PH_E_INVALID_NUMBER_OF_SEEDS;
    }

    Seed1 = Seeds[0];
    Seed2 = Seeds[1];
    Seed3.AsULong = Seeds[2];
    DownsizedKey = Key;

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = Vertex1 >> SEED3_BYTE1;

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = Vertex2 >> SEED3_BYTE1;

    if (Vertex1 == Vertex2) {
        return E_FAIL;
    }

    Result.LowPart = Vertex1;
    Result.HighPart = Vertex2;

    *Hash = Result.QuadPart;

    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableSeededHashMulshrolate2RX(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    ULONG NumberOfSeeds,
    PULONG Seeds,
    PULONGLONG Hash
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG_BYTES Seed3;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG DownsizedKey;
    ULARGE_INTEGER Result;

    UNREFERENCED_PARAMETER(Table);

    if (!ARGUMENT_PRESENT(Seeds) || !ARGUMENT_PRESENT(Hash)) {
        return E_POINTER;
    }

    if (NumberOfSeeds < 3) {
        return PH_E_INVALID_NUMBER_OF_SEEDS;
    }

    Seed1 = Seeds[0];
    Seed2 = Seeds[1];
    Seed3.AsULong = Seeds[2];
    DownsizedKey = Key;

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = RotateRight32(Vertex1, SEED3_BYTE2);
    Vertex1 = Vertex1 >> SEED3_BYTE1;

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = RotateRight32(Vertex2, SEED3_BYTE3);
    Vertex2 = Vertex2 >> SEED3_BYTE1;

    if (Vertex1 == Vertex2) {
        return E_FAIL;
    }

    Result.LowPart = Vertex1;
    Result.HighPart = Vertex2;

    *Hash = Result.QuadPart;

    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableSeededHashMulshrolate4RX(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    ULONG NumberOfSeeds,
    PULONG Seeds,
    PULONGLONG Hash
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG_BYTES Seed3;
    ULONG Seed4;
    ULONG Seed5;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG DownsizedKey;
    ULARGE_INTEGER Result;

    UNREFERENCED_PARAMETER(Table);

    if (!ARGUMENT_PRESENT(Seeds) || !ARGUMENT_PRESENT(Hash)) {
        return E_POINTER;
    }

    if (NumberOfSeeds < 5) {
        return PH_E_INVALID_NUMBER_OF_SEEDS;
    }

    Seed1 = Seeds[0];
    Seed2 = Seeds[1];
    Seed3.AsULong = Seeds[2];
    Seed4 = Seeds[3];
    Seed5 = Seeds[4];
    DownsizedKey = Key;

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = RotateRight32(Vertex1, SEED3_BYTE2);
    Vertex1 = Vertex1 * SEED4;
    Vertex1 = Vertex1 >> SEED3_BYTE1;

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = RotateRight32(Vertex2, SEED3_BYTE3);
    Vertex2 = Vertex2 * SEED5;
    Vertex2 = Vertex2 >> SEED3_BYTE1;

    if (Vertex1 == Vertex2) {
        return E_FAIL;
    }

    Result.LowPart = Vertex1;
    Result.HighPart = Vertex2;

    *Hash = Result.QuadPart;

    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableSeededHashXorShiftMultiplyRX(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    ULONG NumberOfSeeds,
    PULONG Seeds,
    PULONGLONG Hash
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG_BYTES Seed3;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG DownsizedKey;
    ULARGE_INTEGER Result;

    UNREFERENCED_PARAMETER(Table);

    if (!ARGUMENT_PRESENT(Seeds) || !ARGUMENT_PRESENT(Hash)) {
        return E_POINTER;
    }

    if (NumberOfSeeds < 3) {
        return PH_E_INVALID_NUMBER_OF_SEEDS;
    }

    Seed1 = Seeds[0];
    Seed2 = Seeds[1];
    Seed3.AsULong = Seeds[2];
    DownsizedKey = Key;

    Vertex1 = (DownsizedKey ^ (DownsizedKey >> SEED3_BYTE2)) * SEED1;
    Vertex1 = Vertex1 >> SEED3_BYTE1;

    Vertex2 = (DownsizedKey ^ (DownsizedKey >> SEED3_BYTE3)) * SEED2;
    Vertex2 = Vertex2 >> SEED3_BYTE1;

    if (Vertex1 == Vertex2) {
        return E_FAIL;
    }

    Result.LowPart = Vertex1;
    Result.HighPart = Vertex2;

    *Hash = Result.QuadPart;

    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableSeededHashMultiplyXorShiftMultiplyRX(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    ULONG NumberOfSeeds,
    PULONG Seeds,
    PULONGLONG Hash
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG_BYTES Seed3;
    ULONG Seed4;
    ULONG Seed5;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG DownsizedKey;
    ULARGE_INTEGER Result;

    UNREFERENCED_PARAMETER(Table);

    if (!ARGUMENT_PRESENT(Seeds) || !ARGUMENT_PRESENT(Hash)) {
        return E_POINTER;
    }

    if (NumberOfSeeds < 5) {
        return PH_E_INVALID_NUMBER_OF_SEEDS;
    }

    Seed1 = Seeds[0];
    Seed2 = Seeds[1];
    Seed3.AsULong = Seeds[2];
    Seed4 = Seeds[3];
    Seed5 = Seeds[4];
    DownsizedKey = Key;

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = (Vertex1 ^ (Vertex1 >> SEED3_BYTE2)) * SEED4;
    Vertex1 = Vertex1 >> SEED3_BYTE1;

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = (Vertex2 ^ (Vertex2 >> SEED3_BYTE3)) * SEED5;
    Vertex2 = Vertex2 >> SEED3_BYTE1;

    if (Vertex1 == Vertex2) {
        return E_FAIL;
    }

    Result.LowPart = Vertex1;
    Result.HighPart = Vertex2;

    *Hash = Result.QuadPart;

    return S_OK;
}

#define EXPAND_AS_HASH_ROUTINE_WRAPPER(Name, SeedCount, SeedMasks)     \
_Use_decl_annotations_                                                 \
HRESULT                                                                \
PerfectHashTableHash##Name(                                            \
    PPERFECT_HASH_TABLE Table,                                         \
    ULONG Key,                                                         \
    PULONGLONG Hash                                                    \
    )                                                                  \
{                                                                      \
    PTABLE_INFO_ON_DISK TableInfo = Table->TableInfoOnDisk;            \
    return PerfectHashTableSeededHash##Name(                           \
        Table,                                                         \
        Key,                                                           \
        TableInfo->NumberOfSeeds,                                      \
        &TableInfo->FirstSeed,                                         \
        Hash                                                           \
    );                                                                 \
}

PERFECT_HASH_HASH_FUNCTION_TABLE_ENTRY(EXPAND_AS_HASH_ROUTINE_WRAPPER);

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

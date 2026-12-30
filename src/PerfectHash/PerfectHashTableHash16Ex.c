/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashTableHash16Ex.c

Abstract:

    This module implements routines that hash a 32-bit value into a 32-bit
    value comprised of two independent 16-bit hashes.  Each routine corresponds
    to one of the PERFECT_HASH_HASH_FUNCTION_ID enumerations.

    This module is based on PerfectHashTableHashEx.c.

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
ULONG
PerfectHashTableSeededHash16ExNull(
    ULONG Key,
    PULONG Seeds,
    USHORT Mask
    )
{
    UNREFERENCED_PARAMETER(Key);
    UNREFERENCED_PARAMETER(Seeds);
    UNREFERENCED_PARAMETER(Mask);
    return 0;
}

_Use_decl_annotations_
ULONG
PerfectHashTableSeededHash16ExMultiplyShiftR(
    ULONG Key,
    PULONG Seeds,
    USHORT Mask
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG_BYTES Seed3;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG DownsizedKey;
    ULONG_INTEGER Result;

    Seed1 = Seeds[0];
    Seed2 = Seeds[1];
    Seed3.AsULong = Seeds[2];
    DownsizedKey = Key;

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = Vertex1 >> SEED3_BYTE1;

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = Vertex2 >> SEED3_BYTE2;

    Result.LowPart = (USHORT)(Vertex1 & Mask);
    Result.HighPart = (USHORT)(Vertex2 & Mask);

    return Result.LongPart;
}

_Use_decl_annotations_
ULONG
PerfectHashTableSeededHash16ExMultiplyShiftRX(
    ULONG Key,
    PULONG Seeds,
    USHORT Mask
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG_BYTES Seed3;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG DownsizedKey;
    ULONG_INTEGER Result;

    UNREFERENCED_PARAMETER(Mask);

    Seed1 = Seeds[0];
    Seed2 = Seeds[1];
    Seed3.AsULong = Seeds[2];
    DownsizedKey = Key;

    Vertex1 = DownsizedKey * SEED1;
    Vertex1 = Vertex1 >> SEED3_BYTE1;

    Vertex2 = DownsizedKey * SEED2;
    Vertex2 = Vertex2 >> SEED3_BYTE1;

    Result.LowPart = (USHORT)Vertex1;
    Result.HighPart = (USHORT)Vertex2;

    return Result.LongPart;
}

_Use_decl_annotations_
ULONG
PerfectHashTableSeededHash16ExMulshrolate2RX(
    ULONG Key,
    PULONG Seeds,
    USHORT Mask
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG_BYTES Seed3;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG DownsizedKey;
    ULONG_INTEGER Result;

    UNREFERENCED_PARAMETER(Mask);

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

    Result.LowPart = (USHORT)Vertex1;
    Result.HighPart = (USHORT)Vertex2;

    return Result.LongPart;
}

_Use_decl_annotations_
ULONG
PerfectHashTableSeededHash16ExMulshrolate4RX(
    ULONG Key,
    PULONG Seeds,
    USHORT Mask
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
    ULONG_INTEGER Result;

    UNREFERENCED_PARAMETER(Mask);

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

    Result.LowPart = (USHORT)Vertex1;
    Result.HighPart = (USHORT)Vertex2;

    return Result.LongPart;
}

_Use_decl_annotations_
ULONG
PerfectHashTableSeededHash16ExXorShiftMultiplyRX(
    ULONG Key,
    PULONG Seeds,
    USHORT Mask
    )
{
    ULONG Seed1;
    ULONG Seed2;
    ULONG_BYTES Seed3;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG DownsizedKey;
    ULONG_INTEGER Result;

    UNREFERENCED_PARAMETER(Mask);

    Seed1 = Seeds[0];
    Seed2 = Seeds[1];
    Seed3.AsULong = Seeds[2];
    DownsizedKey = Key;

    Vertex1 = (DownsizedKey ^ (DownsizedKey >> SEED3_BYTE2)) * SEED1;
    Vertex1 = Vertex1 >> SEED3_BYTE1;

    Vertex2 = (DownsizedKey ^ (DownsizedKey >> SEED3_BYTE3)) * SEED2;
    Vertex2 = Vertex2 >> SEED3_BYTE1;

    Result.LowPart = (USHORT)Vertex1;
    Result.HighPart = (USHORT)Vertex2;

    return Result.LongPart;
}

_Use_decl_annotations_
ULONG
PerfectHashTableSeededHash16ExMultiplyXorShiftMultiplyRX(
    ULONG Key,
    PULONG Seeds,
    USHORT Mask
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
    ULONG_INTEGER Result;

    UNREFERENCED_PARAMETER(Mask);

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

    Result.LowPart = (USHORT)Vertex1;
    Result.HighPart = (USHORT)Vertex2;

    return Result.LongPart;
}

#define EXPAND_AS_HASH16_EX_ROUTINE(Name, NumberOfSeeds, SeedMasks) \
ULONGLONG                                                           \
PerfectHashTableHash16Ex##Name(                                     \
    PPERFECT_HASH_TABLE Table,                                      \
    ULONG Key                                                       \
    )                                                               \
{                                                                   \
    PTABLE_INFO_ON_DISK TableInfo = Table->TableInfoOnDisk;         \
    return PerfectHashTableSeededHash16Ex##Name(                    \
        Key,                                                        \
        &TableInfo->FirstSeed,                                      \
        (USHORT)TableInfo->HashMask                                 \
    );                                                              \
}

PERFECT_HASH_HASH_FUNCTION_TABLE_ENTRY(EXPAND_AS_HASH16_EX_ROUTINE);

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

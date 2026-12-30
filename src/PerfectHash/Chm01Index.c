/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Chm01Index.c

Abstract:

    This module implements the Index() routines for the CHM v1 algorithm.

--*/

#include "stdafx.h"

//
// The table methods take a ULONG. Zero-extend that key and return the
// same pair of vertex indices used by the native solver, including the
// second bank offset. SeededHashEx and SeededHash16Ex have no table
// argument and remain the standalone 32-bit hash primitives.
//

_Use_decl_annotations_
HRESULT
PerfectHashTableSeededHashNative64Chm01(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    ULONG NumberOfSeeds,
    PULONG Seeds,
    PULONGLONG Hash
    )
{
    ULARGE_INTEGER Pair;
    CHM01_NATIVE_HASH NativeHash;

    if (!ARGUMENT_PRESENT(Seeds) || !ARGUMENT_PRESENT(Hash)) {
        return E_POINTER;
    }

    if (NumberOfSeeds < 3) {
        return PH_E_INVALID_NUMBER_OF_SEEDS;
    }

    PhChm01PrepareHash64(Table, Seeds, &NativeHash);
    Pair.QuadPart = PhChm01HashPair64(Table, Key, &NativeHash);
    if (Pair.LowPart == Pair.HighPart) {
        return E_FAIL;
    }

    *Hash = Pair.QuadPart;
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableHashNative64ImplChm01(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    PULONGLONG Hash
    )
{
    PTABLE_INFO_ON_DISK TableInfo = Table->TableInfoOnDisk;

    return PerfectHashTableSeededHashNative64Chm01(Table,
                                                  Key,
                                                  TableInfo->NumberOfSeeds,
                                                  &TableInfo->FirstSeed,
                                                  Hash);
}

_Use_decl_annotations_
ULONGLONG
PerfectHashTableHashExNative64ImplChm01(
    PPERFECT_HASH_TABLE Table,
    ULONG Key
    )
{
    CHM01_NATIVE_HASH NativeHash;
    PTABLE_INFO_ON_DISK TableInfo = Table->TableInfoOnDisk;

    PhChm01PrepareHash64(Table, &TableInfo->FirstSeed, &NativeHash);
    return PhChm01HashPair64(Table, Key, &NativeHash);
}

PERFECT_HASH_TABLE_INDEX PerfectHashTableIndexNative64ImplChm01;

_Use_decl_annotations_
HRESULT
PerfectHashTableIndexNative64ImplChm01(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    PULONG Index
    )
{
    CHM01_NATIVE_HASH NativeHash;
    PTABLE_INFO_ON_DISK TableInfo = Table->TableInfoOnDisk;

    PhChm01PrepareHash64(Table, &TableInfo->FirstSeed, &NativeHash);
    *Index = PhChm01Index64(Table,
                            Key,
                            &NativeHash,
                            Table->TableDataBaseAddress,
                            (Table->State.UsingAssigned16 != FALSE));
    if (*Index >= TableInfo->NumberOfKeys.QuadPart) {
        *Index = 0;
        return E_FAIL;
    }
    return S_OK;
}

PERFECT_HASH_TABLE_INDEX PerfectHashTableIndexImplChm01;

_Use_decl_annotations_
HRESULT
PerfectHashTableIndexImplChm01(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    PULONG Index
    )
/*++

Routine Description:

    Looks up given key in a perfect hash table and returns its index.

Arguments:

    Table - Supplies a pointer to the table for which the key lookup is to be
        performed.

    Key - Supplies the key to look up.

    Index - Receives the index associated with this key. Loaded tables
        reject slots outside the value array. In-memory online tables
        return raw slots for checked batch probes, including misses.

Return Value:

    S_OK on success, E_FAIL if the underlying hash function returned a failure.

--*/
{
    ULONG Masked;
    ULONG Vertex1;
    ULONG Vertex2;
    ULONG MaskedLow;
    ULONG MaskedHigh;
    PULONG Assigned;
    ULONGLONG Combined;
    ULARGE_INTEGER Hash;

    if (Table->State.UsingBipartite != FALSE ||
        Table->State.UsingFastRange != FALSE) {
        PTABLE_INFO_ON_DISK TableInfo = Table->TableInfoOnDisk;
        Hash.QuadPart = PhChm01HashPair32(Table,
                                          Key,
                                          &TableInfo->FirstSeed,
                                          TableInfo->HashMask);
        if (Hash.LowPart == Hash.HighPart) {
            goto Error;
        }
        Assigned = Table->Assigned;
        // Start the potentially cold Bank 2 load first.
        Vertex2 = Assigned[Hash.HighPart];
        Vertex1 = Assigned[Hash.LowPart];
        *Index = (ULONG)((Vertex1 + Vertex2) & TableInfo->IndexMask);
        if (Table->Flags.Loaded &&
            *Index >= TableInfo->NumberOfTableElements.QuadPart) {
            goto Error;
        }
        return S_OK;
    }

    if (FAILED(Table->Vtbl->Hash(Table, Key, &Hash.QuadPart))) {
        goto Error;
    }

    if (FAILED(Table->Vtbl->MaskHash(Table, Hash.LowPart, &MaskedLow))) {
        goto Error;
    }

    if (FAILED(Table->Vtbl->MaskHash(Table, Hash.HighPart, &MaskedHigh))) {
        goto Error;
    }

    Assigned = Table->Assigned;

    Vertex1 = Assigned[MaskedLow];
    Vertex2 = Assigned[MaskedHigh];

    Combined = (ULONGLONG)Vertex1 + (ULONGLONG)Vertex2;

    if (FAILED(Table->Vtbl->MaskIndex(Table, Combined, &Masked))) {
        goto Error;
    }

    *Index = Masked;
    return S_OK;

Error:

    *Index = 0;
    return E_FAIL;
}

PERFECT_HASH_TABLE_INDEX PerfectHashTableIndex16ImplChm01;

_Use_decl_annotations_
HRESULT
PerfectHashTableIndex16ImplChm01(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    PULONG Index
    )
/*++

Routine Description:

    Looks up given key in a perfect hash table and returns its index.
    This is the 16-bit variant used for Assigned16 tables.

--*/
{
    PULONG Seeds;
    USHORT Masked;
    USHORT Vertex1;
    USHORT Vertex2;
    USHORT MaskedLow;
    USHORT MaskedHigh;
    USHORT HashMask;
    USHORT IndexMask;
    PUSHORT Assigned;
    ULONG Combined;
    ULONG_INTEGER Hash;
    PTABLE_INFO_ON_DISK TableInfo;
    PPERFECT_HASH_TABLE_SEEDED_HASH16_EX SeededHashEx;

    TableInfo = Table->TableInfoOnDisk;
    if (Table->State.UsingBipartite != FALSE ||
        Table->State.UsingFastRange != FALSE) {
        ULARGE_INTEGER Pair32;
        Seeds = &TableInfo->FirstSeed;
        Pair32.QuadPart = PhChm01HashPair32(Table,
                                            Key,
                                            Seeds,
                                            TableInfo->HashMask);
        if (Pair32.LowPart == Pair32.HighPart) {
            goto Error;
        }
        Assigned = Table->Assigned16;
        // Start the potentially cold Bank 2 load first.
        Vertex2 = Assigned[Pair32.HighPart];
        Vertex1 = Assigned[Pair32.LowPart];
        Combined = (ULONG)Vertex1 + (ULONG)Vertex2;
        *Index = Combined & TableInfo->IndexMask;
        if (Table->Flags.Loaded &&
            *Index >= TableInfo->NumberOfTableElements.QuadPart) {
            goto Error;
        }
        return S_OK;
    }

    HashMask = (USHORT)TableInfo->HashMask;
    IndexMask = (USHORT)TableInfo->IndexMask;
    Seeds = &TableInfo->FirstSeed;
    SeededHashEx = SeededHash16ExRoutines[Table->HashFunctionId];

    Hash.LongPart = SeededHashEx(Key, Seeds, HashMask);
    if (Hash.LowPart == Hash.HighPart) {
        goto Error;
    }

    MaskedLow = (Hash.LowPart & HashMask);
    MaskedHigh = (Hash.HighPart & HashMask);

    Assigned = Table->Assigned16;

    Vertex1 = Assigned[MaskedLow];
    Vertex2 = Assigned[MaskedHigh];

    Combined = (ULONG)Vertex1 + (ULONG)Vertex2;
    Masked = (USHORT)(Combined & (ULONG)IndexMask);

    *Index = Masked;
    return S_OK;

Error:

    *Index = 0;
    return E_FAIL;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

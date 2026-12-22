/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    Chm01Index.c

Abstract:

    This module implements the Index() routines for the CHM v1 algorithm.

--*/

#include "stdafx.h"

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

    Index - Receives the index associated with this key.  The index will be
        between 0 and Table->HashSize-1, and can be safely used to offset
        directly into an appropriately sized array (e.g. Table->Values[]).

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

    if (Table->TableInfoOnDisk->KeySizeInBytes == sizeof(ULONGLONG)) {
        CHM01_NATIVE_HASH NativeHash;

        PhChm01PrepareHash64(Table,
                             &Table->TableInfoOnDisk->FirstSeed,
                             &NativeHash);
        *Index = PhChm01Index64(Table,
                                Key,
                                &NativeHash,
                                Table->Assigned,
                                FALSE);
        if (*Index >= Table->TableInfoOnDisk->NumberOfKeys.QuadPart) {
            goto Error;
        }
        return S_OK;
    }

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
    if (TableInfo->KeySizeInBytes == sizeof(ULONGLONG)) {
        CHM01_NATIVE_HASH NativeHash;

        PhChm01PrepareHash64(Table, &TableInfo->FirstSeed, &NativeHash);
        *Index = PhChm01Index64(Table,
                                Key,
                                &NativeHash,
                                Table->Assigned16,
                                TRUE);
        if (*Index >= Table->TableInfoOnDisk->NumberOfKeys.QuadPart) {
            goto Error;
        }
        return S_OK;
    }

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

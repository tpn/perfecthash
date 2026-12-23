/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphKeyDelta.h

Abstract:

    Optional seed screening for locality searches on sorted 32-bit keys.

--*/

#pragma once

typedef struct _KEY_DELTA_BUCKET {
    ULONG Delta;
    ULONG Count;
} KEY_DELTA_BUCKET, *PKEY_DELTA_BUCKET;

static
INLINE
HRESULT
GraphInitializeKeyDeltas(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PGRAPH_INFO Info
    )
{
    ULONG Slot;
    ULONG Rank;
    ULONG Index;
    ULONG Count;
    ULONG Delta;
    ULONG Capacity;
    ULONG NumberOfKeys;
    PULONG Keys;
    PALLOCATOR Allocator;
    PKEY_DELTA_BUCKET Buckets;
    PPERFECT_HASH_CONTEXT Context;

    //
    // The coordinator clears Info before each sizing pass. Share the same
    // four most frequent nonzero deltas across all workers and resizes.
    //

    Context = Table->Context;
    if (!Table->TableCreateFlags.UseKeyDeltaPreFilter ||
        !FindBestMemoryCoverage(Context) ||
        Context->AlgorithmId != PerfectHashChm01AlgorithmId ||
        Table->Keys->OriginalKeySizeInBytes != sizeof(ULONG) ||
        (Table->HashFunctionId != PerfectHashHashMultiplyShiftRFunctionId &&
         Table->HashFunctionId != PerfectHashHashMultiplyShiftRXFunctionId) ||
        (Context->BestCoverageType !=
             BestCoverageTypeLowestWindowedEndpointCacheLinesId &&
         Context->BestCoverageType !=
             BestCoverageTypeLowestWindowedEndpointPagesId)) {
        return S_OK;
    }

    if (Info->PrevInfo) {
        for (Index = 0; Index < 4; Index++) {
            Info->KeyDeltas[Index] = Info->PrevInfo->KeyDeltas[Index];
            Info->KeyDeltaCounts[Index] = Info->PrevInfo->KeyDeltaCounts[Index];
        }
        return S_OK;
    }

    if (Context->KeysSubset) {
        Keys = Context->KeysSubset->Values;
        NumberOfKeys = Context->KeysSubset->NumberOfValues;
    } else {
        Keys = (PULONG)Table->Keys->KeyArrayBaseAddress;
        NumberOfKeys = Table->Keys->NumberOfKeys.LowPart;
    }
    if (NumberOfKeys < 2) {
        return S_OK;
    }

    //
    // Sorted adjacent deltas sum to at most UINT32_MAX. D distinct positive
    // deltas sum to at least D*(D+1)/2, so D <= 92,681. Cap the temporary
    // histogram at 2 MiB while keeping the load factor below one half.
    //

    Capacity = 8;
    while (Capacity < (1u << 18) && Capacity / 2 < NumberOfKeys) {
        Capacity <<= 1;
    }

    Allocator = Table->Allocator;
    Buckets = (PKEY_DELTA_BUCKET)Allocator->Vtbl->Calloc(Allocator,
                                                        Capacity,
                                                        sizeof(*Buckets));
    if (!Buckets) {
        return E_OUTOFMEMORY;
    }

    for (Index = 1; Index < NumberOfKeys; Index++) {
        if (Keys[Index] < Keys[Index - 1]) {
            goto End;
        }
        Delta = Keys[Index] - Keys[Index - 1];
        if (!Delta) {
            continue;
        }
        Slot = PhFastRange32(Delta * 2654435769u, Capacity);
        while (Buckets[Slot].Delta && Buckets[Slot].Delta != Delta) {
            Slot = (Slot + 1) & (Capacity - 1);
        }
        Buckets[Slot].Delta = Delta;
        Buckets[Slot].Count++;
    }

    //
    // Prefer smaller deltas on ties, independent of bucket order.
    //

    for (Slot = 0; Slot < Capacity; Slot++) {
        Count = Buckets[Slot].Count;
        if (!Count) {
            continue;
        }
        Delta = Buckets[Slot].Delta;
        for (Rank = 0; Rank < 4; Rank++) {
            if (Count < Info->KeyDeltaCounts[Rank] ||
                (Count == Info->KeyDeltaCounts[Rank] &&
                 Delta > Info->KeyDeltas[Rank])) {
                continue;
            }
            for (Index = 3; Index > Rank; Index--) {
                Info->KeyDeltas[Index] = Info->KeyDeltas[Index - 1];
                Info->KeyDeltaCounts[Index] = Info->KeyDeltaCounts[Index - 1];
            }
            Info->KeyDeltas[Rank] = Delta;
            Info->KeyDeltaCounts[Rank] = Count;
            break;
        }
    }

End:
    Allocator->Vtbl->FreePointer(Allocator, PPV(&Buckets));
    return S_OK;
}

FORCEINLINE
ULONG
GraphKeyDeltaStep(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Product,
    _In_ ULONG Shift,
    _In_ ULONG Range
    )
{
    ULONG Mask;
    ULONG Step;
    ULONG Rotated;
    ULONG Wrapped;

    //
    // Use the shorter circular distance in emitted words. A shifted
    // product can gain one word from a carry across the discarded bits.
    //

    if (!Table->State.UsingFastRange) {
        Mask = min(Table->HashMask, 0xffffffffu >> Shift);
        Step = (Product >> Shift) & Mask;
        return min(Step, Mask - Step);
    }

    //
    // FastRange MultiplyShiftR rotates before reducing. A 32-bit wrap
    // subtracts one unit in the rotated upper field, and carry from the
    // lower Shift bits can add one to the result. Take the smaller
    // estimate across both wrap cases, allowing for that carry.
    //

    Step = min(Product, 0u - Product);
    if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId &&
        Shift) {
        Rotated = RotateRight32(Product, Shift);
        Wrapped = Rotated - (1u << (32 - Shift));
        Step = min(Rotated, 0u - Rotated);
        Step = min(Step, min(Wrapped, 0u - Wrapped));
        if (Step) {
            Step--;
        }
    }
    return PhFastRange32(Step, Range);
}

static
INLINE
BOOLEAN
GraphShouldFilterSeeds(
    _In_ PGRAPH Graph,
    _In_ ULONG PageShift
    )
{
    ULONG Index;
    ULONG Delta;
    ULONG Count;
    ULONG Shift1;
    ULONG Shift2;
    ULONG UnitShift;
    ULONG ElementShift;
    ULONGLONG Weight = 0;
    ULONGLONG Cost1 = 0;
    ULONGLONG Cost2 = 0;
    ULONGLONG Limit;
    PGRAPH_INFO Info;
    PPERFECT_HASH_TABLE Table;

    //
    // The caller has already observed a winner for this geometry.
    // Keep all four seed phases in each block of sixteen draws.
    // Always admitting the same phase can starve searches that
    // need an even multiplier or the periodic raw seeds.
    //

    if ((Graph->Attempt & 15u) >= 12u) {
        return FALSE;
    }

    Info = Graph->Info;
    Table = Graph->Context->Table;
    Shift1 = Graph->Seed3Bytes.Byte1 & 31u;
    Shift2 = Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId ?
        Graph->Seed3Bytes.Byte2 & 31u : Shift1;

    for (Index = 0; Index < 4 && Info->KeyDeltaCounts[Index]; Index++) {
        Delta = Info->KeyDeltas[Index];
        Count = Info->KeyDeltaCounts[Index];
        Weight += Count;
        Cost1 += (ULONGLONG)Count * GraphKeyDeltaStep(Table,
                                                     Delta * Graph->Seed1,
                                                     Shift1,
                                                     Table->Bank1Elements);
        Cost2 += (ULONGLONG)Count * GraphKeyDeltaStep(Table,
                                                     Delta * Graph->Seed2,
                                                     Shift2,
                                                     Table->Bank2Elements);
    }

    //
    // A short stride on either leg is useful. Reject only if both
    // frequency-weighted mean steps exceed four lines or four pages.
    //

    UnitShift = Graph->Context->BestCoverageType ==
        BestCoverageTypeLowestWindowedEndpointPagesId ?
            PageShift : CACHE_LINE_SHIFT;
    ElementShift = Table->State.UsingAssigned16 ?
        ASSIGNED16_SHIFT : ASSIGNED_SHIFT;
    Limit = (Weight * 4) << (UnitShift - ElementShift);
    return Cost1 > Limit && Cost2 > Limit;
}

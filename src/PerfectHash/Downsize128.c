/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Downsize128.c

Abstract:

    Select and verify projections of two-word input keys. Keep membership
    independent of the projection and the inner solver.

--*/

#include "stdafx.h"
#include "Downsize64.h"
#include "PilotMphf.h"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include "PerfectHashOnlineJitPrivate.h"
#include <stdlib.h>
#include <string.h>

static
int
__cdecl
PhCompareProjection(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    uint64_t A = *(const uint64_t *)Left;
    uint64_t B = *(const uint64_t *)Right;

    return (A > B) - (A < B);
}

static
int
__cdecl
PhCompareKey128(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    const PH_KEY128 *A = (const PH_KEY128 *)Left;
    const PH_KEY128 *B = (const PH_KEY128 *)Right;

    if (A->High == B->High) {
        return PhCompareProjection(&A->Low, &B->Low);
    }
    return (A->High > B->High) - (A->High < B->High);
}

static inline
BOOLEAN
PhKeys128AreSorted(
    _In_reads_(Count) const PH_KEY128 *Keys,
    _In_ SIZE_T Count
    )
{
    SIZE_T Index;

    for (Index = 1; Index < Count; Index++) {
        if (PhCompareKey128(&Keys[Index - 1], &Keys[Index]) > 0) {
            return FALSE;
        }
    }
    return TRUE;
}

FORCEINLINE
uint64_t
PhProject128(
    _In_ PRTL Rtl,
    _In_ const PH_DOWNSIZE_PLAN128 *Plan,
    _In_ PH_KEY128 Key
    )
{
    uint64_t Value;

    if (Plan->Mask.Low == UINT64_MAX) {
        return Plan->Seed ? Key.Low ^ (Key.High * Plan->Seed) : Key.Low;
    }
    if (Plan->Seed) {
        Value = PhFoldKey128(Key, Plan->Seed);
        return Plan->OutputBits == 32 ? (uint32_t)Value : Value;
    }
    Value = PhExtractBits64Fast(Rtl, Key.Low, Plan->Mask.Low);
    if (Plan->Mask.High) {
        Value |= PhExtractBits64Fast(Rtl, Key.High, Plan->Mask.High) <<
                 Plan->LowBits;
    }
    return Value;
}

static
BOOLEAN
PhFits128(
    _In_ PRTL Rtl,
    _Inout_ PPH_DOWNSIZE_PLAN128 Plan
    )
{
    Plan->LowBits = (uint32_t)Rtl->PopulationCount64(Plan->Mask.Low);
    return Plan->LowBits + Rtl->PopulationCount64(Plan->Mask.High) <=
           Plan->OutputBits;
}

//
// A fixed low window can isolate a counter under a changing high word.
// If that fails, try at most four seeded folds. At 2^18
// keys a uniform 32-bit projection succeeds about once in 3000 tries.
// Bound that work without imposing any cutoff on structured projections.
//

static
HRESULT
PhTryProjection128(
    _In_ PRTL Rtl,
    _In_reads_(Count) const PH_KEY128 *Keys,
    _In_ SIZE_T Count,
    _Inout_ PPH_DOWNSIZE_PLAN128 Plan
    )
{
    ULONG Attempt;
    SIZE_T Index;
    uint64_t *Values;
    HRESULT Result = PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED;

    if (Count > SIZE_MAX / sizeof(*Values)) {
        return E_INVALIDARG;
    }
    Values = (uint64_t *)calloc(Count, sizeof(*Values));
    if (!Values) {
        return E_OUTOFMEMORY;
    }
    for (Attempt = 0; Attempt <= 4; Attempt++) {
        if (!Attempt) {
            Plan->Mask.Low = Plan->OutputBits == 32 ? UINT32_MAX : UINT64_MAX;
            Plan->Mask.High = 0;
            Plan->LowBits = Plan->OutputBits;
        } else {
            if (Plan->OutputBits == 32 && Count >= 262144) {
                break;
            }
            Plan->Mask.Low = 0;
            Plan->LowBits = 0;
            Plan->Seed = 0x9E3779B97F4A7C15ULL * Attempt;
        }
        for (Index = 0; Index < Count; Index++) {
            Values[Index] = PhProject128(Rtl, Plan, Keys[Index]);
        }
        qsort(Values, Count, sizeof(*Values), PhCompareProjection);
        for (Index = 1; Index < Count; Index++) {
            if (Values[Index - 1] == Values[Index]) {
                break;
            }
        }
        if (Index == Count) {
            Result = S_OK;
            break;
        }
    }
    free(Values);
    return Result;
}

static
HRESULT
PhPlanKeys128(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_reads_(NumberOfKeys) const PH_KEY128 *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t OutputBits,
    _Out_ PH_DOWNSIZE_PLAN128 *Plan,
    _In_ BOOLEAN CheckSorted,
    _Out_opt_ PH_KEY128 **SortedCopy
    )
{
    PRTL Rtl;
    SIZE_T Count;
    SIZE_T Index;
    HRESULT Result;
    uint64_t Difference;
    const PH_KEY128 *Sorted = Keys;
    PH_KEY128 *Copy = NULL;
    PH_KEY128 Common = { UINT64_MAX, UINT64_MAX };
    PH_KEY128 Critical = { 0, 0 };
    PH_DOWNSIZE_PLAN128 Candidate = { 0 };

    if (!Context || !Context->Online || !Keys || !Plan || !NumberOfKeys ||
        NumberOfKeys > UINT32_MAX || NumberOfKeys > SIZE_MAX / sizeof(*Keys) ||
        (OutputBits != 32 && OutputBits != 64)) {
        return E_INVALIDARG;
    }
    Count = (SIZE_T)NumberOfKeys;
    Rtl = Context->Online->Rtl;
    Candidate.OutputBits = OutputBits;
    if (!PhKeys128AreSorted(Keys, Count)) {
        if (CheckSorted) {
            return PH_E_KEYS_NOT_SORTED;
        }
        Copy = (PH_KEY128 *)malloc(Count * sizeof(*Keys));
        if (!Copy) {
            return E_OUTOFMEMORY;
        }
        memcpy(Copy, Keys, Count * sizeof(*Keys));
        qsort(Copy, Count, sizeof(*Copy), PhCompareKey128);
        Sorted = Copy;
    }

    //
    // The highest differing bit of each adjacent pair preserves that
    // comparison after extraction. Transitivity then proves uniqueness.
    //

    for (Index = 0; Index < Count; Index++) {
        Candidate.Mask.Low |= Sorted[Index].Low;
        Candidate.Mask.High |= Sorted[Index].High;
        Common.Low &= Sorted[Index].Low;
        Common.High &= Sorted[Index].High;
        if (!Index) {
            continue;
        }
        Difference = Sorted[Index].High ^ Sorted[Index - 1].High;
        if (Difference) {
            Critical.High |= PhHighestSetBitMask64NonZero(Difference);
        } else {
            Difference = Sorted[Index].Low ^ Sorted[Index - 1].Low;
            if (!Difference) {
                free(Copy);
                return PH_E_DUPLICATE_KEYS_DETECTED;
            }
            Critical.Low |= PhHighestSetBitMask64NonZero(Difference);
        }
    }
    //
    // Sort CHM ordinals by the original pair, even if a verified
    // window or fold subsequently permutes the projected words.
    //

    if (SortedCopy) {
        *SortedCopy = Copy;
        Keys = Sorted;
    } else {
        free(Copy);
    }

    Candidate.Mask.Low ^= Common.Low;
    Candidate.Mask.High ^= Common.High;
    if (!PhFits128(Rtl, &Candidate)) {
        Candidate.Mask = Critical;
        if (PhFits128(Rtl, &Candidate)) {
            ULONG HighBits;
            ULONG LowBits;

            HighBits = (ULONG)Rtl->PopulationCount64(Critical.High);
            Candidate.Mask.Low = PhJoinDownsizeRuns(Rtl, Critical.Low,
                                                    OutputBits - HighBits);
            LowBits = (ULONG)Rtl->PopulationCount64(Candidate.Mask.Low);
            Candidate.LowBits = LowBits;
            Candidate.Mask.High = PhJoinDownsizeRuns(Rtl, Critical.High,
                                                     OutputBits - LowBits);
        } else {
            Result = PhTryProjection128(Rtl, Keys, Count, &Candidate);
            if (FAILED(Result)) {
                return Result;
            }
        }
    }

    *Plan = Candidate;
    return S_OK;
}

static
VOID
PhProjectKeys128(
    _In_ PRTL Rtl,
    _In_reads_(Count) const PH_KEY128 *Keys,
    _In_ SIZE_T Count,
    _In_ const PH_DOWNSIZE_PLAN128 *Plan,
    _Out_writes_bytes_(Count * (Plan->OutputBits / 8)) PVOID Projected
    )
{
    SIZE_T Index;
    uint64_t Value;

    for (Index = 0; Index < Count; Index++) {
        Value = PhProject128(Rtl, Plan, Keys[Index]);
        if (Plan->OutputBits == 32) {
            ((uint32_t *)Projected)[Index] = (uint32_t)Value;
        } else {
            ((uint64_t *)Projected)[Index] = Value;
        }
    }
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhDownsizeKeys128(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_reads_(NumberOfKeys) const PH_KEY128 *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t OutputBits,
    _Out_ PH_DOWNSIZE_PLAN128 *Plan,
    _Out_writes_bytes_opt_(NumberOfKeys * (OutputBits / 8)) void *Projected
    )
{
    HRESULT Result;

    Result = PhPlanKeys128(Context,
                           Keys,
                           NumberOfKeys,
                           OutputBits,
                           Plan,
                           FALSE,
                           NULL);
    if (SUCCEEDED(Result) && Projected) {
        PhProjectKeys128(Context->Online->Rtl,
                         Keys,
                         (SIZE_T)NumberOfKeys,
                         Plan,
                         Projected);
    }
    return Result;
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitCreateTable128(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_reads_(NumberOfKeys) const PH_KEY128 *Keys,
    _In_ uint64_t NumberOfKeys,
    _Outptr_ PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    return PhOnlineJitCreateTable128Ex(Context,
                                       HashFunction,
                                       Keys,
                                       NumberOfKeys,
                                       0,
                                       TablePointer);
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitCreateTable128Ex(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_reads_(NumberOfKeys) const PH_KEY128 *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t Flags,
    _Outptr_ PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    PH_DOWNSIZE_PLAN128 Plan = { 0 };
    PH_ONLINE_JIT_TABLE *Table = NULL;
    const uint32_t Pilot = Flags & PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT;
    const uint32_t Aes = Flags & PH_ONLINE_JIT_CREATE_FLAG_PILOT_AES;
    const uint32_t Bits = Pilot ? 64 : 32;
    uint32_t TryFlags = Flags & (PH_ONLINE_JIT_CREATE_FLAG_PILOT_TRY_LOW64 |
                                 PH_ONLINE_JIT_CREATE_FLAG_PILOT_TRY_FOLD);
    SIZE_T Index;
    uint32_t Slot;
    HRESULT Result;
    PVOID Projected = NULL;
    BOOLEAN CheckSorted;
    BOOLEAN SortPairs;
    PH_KEY128 *SortedCopy = NULL;
    PERFECT_HASH_HASH_FUNCTION_ID HashId;

    if (!TablePointer) {
        return E_INVALIDARG;
    }
    *TablePointer = NULL;
    if (!Context || !Context->Online || !Keys || !NumberOfKeys ||
        NumberOfKeys > UINT32_MAX || NumberOfKeys > SIZE_MAX / sizeof(*Keys)) {
        return E_INVALIDARG;
    }

    if (TryFlags && (!Pilot || Aes || (TryFlags & (TryFlags - 1)))) {
        return E_INVALIDARG;
    }
    Flags &= ~TryFlags;
    Result = PhValidateOnlineJitCreate(Context, HashFunction, Flags, &HashId);
    if (FAILED(Result)) {
        return Result;
    }

    if (!Pilot) {
        Result = PhOnlineJitCheckProjectedSize(Context,
                                                (ULONG)NumberOfKeys,
                                                Flags);
        if (FAILED(Result)) {
            return Result;
        }
    }

    CheckSorted = ((Flags & PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED) != 0);
    SortPairs = (!Pilot &&
                 !(Flags & PH_ONLINE_JIT_CREATE_FLAG_PRESERVE_KEY_ORDER));

    if ((Aes || TryFlags) && CheckSorted &&
        !PhKeys128AreSorted(Keys, (SIZE_T)NumberOfKeys)) {
        return PH_E_KEYS_NOT_SORTED;
    }
    if (Aes) {
        //
        // Solve directly over the original pairs. Equal hashes can mean
        // distinct inputs. Fall back to the checked projection planner,
        // retaining the CPU-only mapping on its 64-bit output.
        //

        Result = PhCreateOnlineJitTable(Context,
                                        HashFunction,
                                        Keys,
                                        sizeof(*Keys),
                                        NumberOfKeys,
                                        Flags,
                                        &Table);
        if (Result == S_OK) {
            goto Scatter;
        }
        if (Result != PH_E_DUPLICATE_KEYS_DETECTED &&
            Result != (HRESULT)PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED) {
            return Result;
        }
    }

PlanKeys:
    if (TryFlags) {
        Plan.Mask.Low = UINT64_MAX;
        Plan.LowBits = 64;
        Plan.OutputBits = 64;
        if (TryFlags & PH_ONLINE_JIT_CREATE_FLAG_PILOT_TRY_FOLD) {
            Plan.Seed = PH_ONLINE_JIT_PILOT_FOLD_MULTIPLIER;
        }
    } else {
        Result = PhPlanKeys128(Context,
                               Keys,
                               NumberOfKeys,
                               Bits,
                               &Plan,
                               CheckSorted,
                               SortPairs ? &SortedCopy : NULL);
        if (FAILED(Result)) {
            goto End;
        }
        if (SortedCopy) {
            Keys = SortedCopy;
        }
    }

    Projected = malloc((SIZE_T)NumberOfKeys * (Bits / 8));
    if (!Projected) {
        Result = E_OUTOFMEMORY;
        goto End;
    }
    PhProjectKeys128(Context->Online->Rtl,
                     Keys,
                     (SIZE_T)NumberOfKeys,
                     &Plan,
                     Projected);

    if (SortPairs) {
        Flags &= ~PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS;
        Flags |= PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED;
        if (Plan.Seed || Plan.LowBits == 32) {
            const uint32_t *Values = (const uint32_t *)Projected;

            //
            // Only a fold or the low-word window can break the
            // ordering proved by critical positions.
            //

            for (Index = 1; Index < NumberOfKeys; Index++) {
                if (Values[Index - 1] > Values[Index]) {
                    Flags &= ~PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED;
                    Flags |= PH_ONLINE_JIT_CREATE_FLAG_PRESERVE_KEY_ORDER;
                    break;
                }
            }
        }
    }
    if (Pilot) {
        //
        // Ordering flags describe the original pairs. A verified fold
        // may reorder them and Pilot assigns its own slots.
        //

        Result = PhOnlineJitCreateTable64Ex(Context, HashFunction, Projected,
                                            NumberOfKeys, Pilot | Aes, &Table);
        if (TryFlags && Result == PH_E_DUPLICATE_KEYS_DETECTED) {
            //
            // A repeated word can also mean two distinct original keys.
            // Let the normal planner distinguish these cases exactly once.
            //

            TryFlags = 0;
            free(Projected);
            Projected = NULL;
            goto PlanKeys;
        }
    } else {
        Flags |= PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE;
        Result = PhOnlineJitCreateTable32Ex(Context, HashFunction, Projected,
                                            NumberOfKeys, Flags, &Table);
    }
    if (FAILED(Result)) {
        goto End;
    }

Scatter:
    //
    // CHM assigns ordinals in the order fed to the solver. Reuse the
    // sorted key copy for verification after checking those ordinals.
    // Pilot assigns its own slots and always needs a scatter.
    //

    if (!SortedCopy) {
        Table->Ordered128 = (PH_KEY128 *)malloc((SIZE_T)NumberOfKeys *
                                                sizeof(*Keys));
        if (!Table->Ordered128) {
            Result = E_OUTOFMEMORY;
            goto End;
        }
    }
    Table->Count128 = NumberOfKeys;
    Table->Plan128 = Plan;
    if (Projected) {
        Table->ProjectionRtl = Context->Online->Rtl;
        Table->ProjectionRtl->Vtbl->AddRef(Table->ProjectionRtl);
    }

    for (Index = 0; Index < NumberOfKeys; Index++) {
        if (!Projected) {
            PhPilotMphfIndex128Batch(Table->PilotTable, &Keys[Index], 1, &Slot);
            Result = S_OK;
        } else if (Pilot) {
            Result = PhOnlineJitIndex64(Table, ((uint64_t *)Projected)[Index],
                                        &Slot);
        } else {
            Result = PhOnlineJitIndex32(Table, ((uint32_t *)Projected)[Index],
                                        &Slot);
        }
        if (FAILED(Result) || Slot >= NumberOfKeys) {
            Result = E_UNEXPECTED;
            goto End;
        }
        if (SortedCopy) {
            if (Slot != Index) {
                Result = E_UNEXPECTED;
                goto End;
            }
        } else {
            Table->Ordered128[Slot] = Keys[Index];
        }
    }
    if (SortedCopy) {
        Table->Ordered128 = SortedCopy;
        SortedCopy = NULL;
    }
    *TablePointer = Table;
    Table = NULL;

End:
    free(SortedCopy);
    free(Projected);
    PhOnlineJitReleaseTable(Table);
    return Result;
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitGetDownsizePlan128(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _Out_ PH_DOWNSIZE_PLAN128 *Plan
    )
{
    if (!Table || !Table->Ordered128 || !Plan) {
        return E_INVALIDARG;
    }
    if (!Table->Plan128.OutputBits) {
        return PH_E_NOT_IMPLEMENTED;
    }
    *Plan = Table->Plan128;
    return S_OK;
}

FORCEINLINE
VOID
PhVerify128Slots(
    _In_ const PH_ONLINE_JIT_TABLE *Table,
    _In_reads_(Count) const PH_KEY128 *Keys,
    _In_ SIZE_T Count,
    _Inout_updates_(Count) uint32_t *Indexes
    )
{
    SIZE_T Index;
    uint32_t Slot;
    PH_KEY128 Exact;

    for (Index = 0; Index < Count; Index++) {
        Slot = Indexes[Index];
        if (Slot < Table->Count128) {
            Exact = Table->Ordered128[Slot];
            if (Exact.Low == Keys[Index].Low &&
                Exact.High == Keys[Index].High) {
                continue;
            }
        }
        Indexes[Index] = UINT32_MAX;
    }
}

static
DECLSPEC_NOINLINE
int32_t
PhIndexProjected128(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ PH_KEY128 Key,
    _Out_ uint32_t *Index
    )
{
    const PH_DOWNSIZE_PLAN128 *Plan = &Table->Plan128;
    uint64_t Projected;

    Projected = PhProject128(Table->ProjectionRtl, Plan, Key);
    if (Plan->OutputBits == 32) {
        return PhOnlineJitIndex32(Table, (uint32_t)Projected, Index);
    }
    return PhOnlineJitIndex64(Table, Projected, Index);
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitIndex128(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ PH_KEY128 Key,
    _Out_ uint32_t *Index
    )
{
    if (!Table || !Table->Ordered128 || !Index) {
        return E_INVALIDARG;
    }

    //
    // A native pair needs neither projection nor batch dispatch. Use
    // the same scalar lookup before and after compiling a batch kernel.
    //

    if (!Table->Plan128.OutputBits) {
        return PhPilotMphfLookup128(Table->PilotTable,
                                    Key.Low,
                                    Key.High,
                                    Index);
    }
    return PhIndexProjected128(Table, Key, Index);
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitIndex128Batch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _When_(NumberOfKeys != 0, _In_reads_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _In_reads_opt_(0)) const PH_KEY128 *Keys,
    _In_ size_t NumberOfKeys,
    _When_(NumberOfKeys != 0, _Out_writes_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _Out_writes_opt_(0)) uint32_t *Indexes
    )
{
    uint64_t Wide[64];
    uint32_t Narrow[64];
    SIZE_T Index;
    SIZE_T Count;
    HRESULT Result;
    const PH_DOWNSIZE_PLAN128 *Plan;

    if (!Table || !Table->Ordered128 ||
        (NumberOfKeys && (!Keys || !Indexes))) {
        return E_INVALIDARG;
    }
    Plan = &Table->Plan128;
    if (!Plan->OutputBits) {
        if (NumberOfKeys) {
            if (Table->PilotBatch) {
                PhRunPilotBatch(Table, Keys, Indexes, NumberOfKeys);
            } else {
                PhPilotMphfIndex128Batch(Table->PilotTable,
                                         Keys,
                                         NumberOfKeys,
                                         Indexes);
            }
        }
        return S_OK;
    }
    while (NumberOfKeys) {
        Count = NumberOfKeys < 64 ? NumberOfKeys : 64;
        if (Plan->OutputBits == 32) {
            for (Index = 0; Index < Count; Index++) {
                Narrow[Index] = (uint32_t)PhProject128(Table->ProjectionRtl,
                                                       Plan, Keys[Index]);
            }
            Result = PhOnlineJitIndex32Batch(Table, Narrow, Count, Indexes);
        } else {
            for (Index = 0; Index < Count; Index++) {
                Wide[Index] = PhProject128(Table->ProjectionRtl,
                                           Plan, Keys[Index]);
            }
            Result = PhIndex64BatchInternal(Table, Wide, Count, Indexes);
        }
        if (FAILED(Result)) {
            return Result;
        }
        Keys += Count;
        Indexes += Count;
        NumberOfKeys -= Count;
    }
    return S_OK;
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitFind128Batch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _When_(NumberOfKeys != 0, _In_reads_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _In_reads_opt_(0)) const PH_KEY128 *Keys,
    _In_ size_t NumberOfKeys,
    _When_(NumberOfKeys != 0, _Out_writes_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _Out_writes_opt_(0)) uint32_t *Indexes
    )
{
    SIZE_T Count;
    HRESULT Result;

    if (!Table || !Table->Ordered128 ||
        (NumberOfKeys && (!Keys || !Indexes))) {
        return E_INVALIDARG;
    }
    while (NumberOfKeys) {
        Count = Table->Plan128.OutputBits ? 64 : 512;
        if (Count > NumberOfKeys) {
            Count = NumberOfKeys;
        }
        Result = PhOnlineJitIndex128Batch(Table, Keys, Count, Indexes);
        if (FAILED(Result)) {
            return Result;
        }
        PhVerify128Slots(Table, Keys, Count, Indexes);
        Keys += Count;
        Indexes += Count;
        NumberOfKeys -= Count;
    }
    return S_OK;
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitFind128(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ PH_KEY128 Key,
    _Out_ uint32_t *Index
    )
{
    uint64_t Projected;

    if (!Table || !Table->Ordered128 || !Index) {
        return E_INVALIDARG;
    }
    if (!Table->PilotBatch) {
        return PhOnlineJitFind128Batch(Table, &Key, 1, Index);
    }

    //
    // The scalar RawDog entry accepts one key without batch scratch,
    // including on tables compiled for deep prefetch.
    //

    if (Table->Plan128.OutputBits) {
        Projected = PhProject128(Table->ProjectionRtl, &Table->Plan128, Key);
        Table->PilotBatch(&Projected, Index, 1, NULL);
    } else {
        Table->PilotBatch(&Key, Index, 1, NULL);
    }
    PhVerify128Slots(Table, &Key, 1, Index);
    return S_OK;
}

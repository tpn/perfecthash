/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Metrics.c

Abstract:

    Single-pass epoch reductions on address-ordered function records.

--*/

#include "PhTelemetryInternal.h"
#include <math.h>

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhComputeEpoch(
    _In_reads_(NumberOfFunctions) PCPH_SCOPE_FUNCTION_RECORD Functions,
    _In_ uint32_t NumberOfFunctions,
    _In_reads_(NumberOfFunctions) const uint32_t *Counts,
    _In_reads_opt_(NumberOfFunctions) const uint32_t *PreviousCounts,
    _Inout_updates_opt_(NumberOfFunctions) double *Ema,
    _Out_writes_opt_(NumberOfFunctions) double *Deltas,
    _Inout_ PPH_SCOPE_EPOCH_META Meta
    )
{
    uint32_t Ordinal;
    uint32_t Active = 0;
    uint64_t Total = 0;
    uint64_t Pages = 0;
    uint64_t Packed = 0;
    uint64_t NextPage = 0;
    uint64_t First;
    uint64_t Last;
    uint64_t Size;
    uint64_t Entry;
    double Count;
    double Previous;
    double Dot = 0;
    double Norm = 0;
    double PreviousNorm = 0;
    double WeightedLog = 0;
    double Delta;
    double Best = 0;

    Meta->TopSpikeOrdinal = PH_TELEMETRY_INVALID_ORDINAL;
    for (Ordinal = 0; Ordinal < NumberOfFunctions; Ordinal++) {
        Count = Counts[Ordinal];
        Previous = PreviousCounts ? PreviousCounts[Ordinal] : 0;
        PreviousNorm += Previous * Previous;
        Delta = Count - (Ema ? Ema[Ordinal] : 0);
        if (Deltas) {
            Deltas[Ordinal] = Delta;
        }
        if (Delta > Best) {
            Best = Delta;
            Meta->TopSpikeOrdinal = Ordinal;
        }
        if (!Count) {
            continue;
        }
        Active++;
        Total += Counts[Ordinal];
        Dot += Count * Previous;
        Norm += Count * Count;
        WeightedLog += Count * log2(Count);

        //
        // Take the union of sorted page intervals, including overlaps.
        // Saturate the final address at the end of the address space.
        //
        Entry = Functions[Ordinal].EntryVa;
        Size = Functions[Ordinal].ByteSize;
        Packed += Size < 16 ? 16 : Size;
        First = Entry >> 12;
        Size -= Size != 0;
        Last = (Size > UINT64_MAX - Entry ? UINT64_MAX : Entry + Size) >> 12;
        if (First < NextPage) {
            First = NextPage;
        }
        if (Last >= First) {
            Pages += Last - First + 1;
            NextPage = Last + 1;
        }
    }
    Packed = (Packed >> 12) + ((Packed & 4095) != 0);
    if (Pages > UINT32_MAX || Packed > UINT32_MAX) {
        return PH_TELEMETRY_OVERFLOW;
    }
    Meta->TotalEvents = Total;
    Meta->ActiveFunctions = Active;
    Meta->ActivePages4K = (uint32_t)Pages;
    Meta->IdealPackedPages4K = (uint32_t)Packed;
    Meta->TopSpikeDelta = (float)Best;
    Meta->AdjacentCosine = Norm && PreviousNorm ?
        (float)fmin(1.0, Dot / sqrt(Norm * PreviousNorm)) : 0;
    Meta->EntropyBits = Active > 1 ?
        (float)fmax(0.0, log2((double)Total) - WeightedLog / (double)Total) : 0;
    if (Ema) {
        for (Ordinal = 0; Ordinal < NumberOfFunctions; Ordinal++) {
            Ema[Ordinal] += (Counts[Ordinal] - Ema[Ordinal]) * (2.0 / 61);
        }
    }
    return PH_TELEMETRY_SUCCESS;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphTune.h

Abstract:

    Compare distinct Chm01 finalists on the target CPU. All lookup kernels
    read from the same address, with the emitted table's element width.

--*/

#pragma once

#include <stdlib.h>
#include <string.h>

static
INLINE
ULONG
GraphTuneSelectWinner(
    _In_ ULONG Count,
    _In_reads_(Count) LONGLONG Ticks[][4],
    _Out_ DOUBLE *Speedup
    )
{
    ULONG Index;
    ULONG Winner;
    DOUBLE Baseline;
    DOUBLE Fastest;
    DOUBLE Forward;
    DOUBLE Reverse;
    DOUBLE Median;
    DOUBLE Minimum;
    DOUBLE Maximum;
    DOUBLE First;
    DOUBLE Second;
    DOUBLE Third;
    DOUBLE Fourth;

    //
    // Pair rounds with identical order (1,3 and 2,4). Require a win in
    // both directions and at least 1.5% lower median time vs. the primary.
    // The middle two samples are the sum minus the two extremes.
    //

    Winner = 0;
    Baseline = Fastest = Forward = Reverse = 0;
    for (Index = 0; Index < Count; Index++) {
        First = (DOUBLE)Ticks[Index][0];
        Second = (DOUBLE)Ticks[Index][1];
        Third = (DOUBLE)Ticks[Index][2];
        Fourth = (DOUBLE)Ticks[Index][3];
        Minimum = min(min(First, Second), min(Third, Fourth));
        Maximum = max(max(First, Second), max(Third, Fourth));
        if (Minimum <= 0) {
            if (!Index) {
                break;
            }
            continue;
        }

        Median = (First + Second + Third + Fourth - Minimum - Maximum) * 0.5;
        if (!Index) {
            Baseline = Fastest = Median;
            Forward = First + Third;
            Reverse = Second + Fourth;
        } else if (First + Third < Forward && Second + Fourth < Reverse &&
                   Median <= 0.985 * Baseline && Median < Fastest) {
            Fastest = Median;
            Winner = Index;
        }
    }
    *Speedup = Winner ? Baseline / Fastest : 1.0;
    return Winner;
}

static
int
__cdecl
GraphTuneCompareKeys(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    ULONG A;
    ULONG B;

    A = *(const ULONG *)Left;
    B = *(const ULONG *)Right;
    return (A > B) - (A < B);
}

static
VOID
GraphTuneSortProbes(
    _Inout_updates_(Count) PULONG Probes,
    _In_ ULONG Count
    )
{
    ULONG Index;

    for (Index = 1; Index < Count; Index++) {
        if (Probes[Index] < Probes[Index - 1]) {
            qsort(Probes, Count, sizeof(*Probes), GraphTuneCompareKeys);
            break;
        }
    }
}

static
ULONG
GraphTuneOrderedCount(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG Count
    )
{
    ULONG Ordered;
    PERFECT_HASH_TUNE_BEST_GRAPH_ORDER Order;

    Order = Context->TuneBestGraphOrder;

    //
    // Auto replays a supplied trace in order, including repeated keys.
    // For an unspecified primary or a composite objective, split the
    // budget evenly between ordered and uniform random lookups.
    //

    Ordered = Count;
    if (Order == TuneBestGraphOrderAuto && !Context->KeysSubset) {
        switch (Context->TuneBestGraphDefaultCoverage ?
                0 : Context->BestCoverageType) {
            case BestCoverageTypeLowestWindowedEndpointCacheLinesId:
            case BestCoverageTypeHighestWindowedEndpointCacheLinesId:
            case BestCoverageTypeLowestWindowedEndpointPagesId:
            case BestCoverageTypeHighestWindowedEndpointPagesId:
            case BestCoverageTypeLowestSimulatedDtlbMissesId:
            case BestCoverageTypeHighestSimulatedDtlbMissesId:
                break;

            case BestCoverageTypeHighestScoreId:
            case BestCoverageTypeHighestRankId:
            case BestCoverageTypeHighestEndpointReadConcentrationId:
            case BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId:
                Ordered = 0;
                break;

            default:
                Ordered = Count / 2;
                break;
        }
    } else if (Order == TuneBestGraphOrderRandom) {
        Ordered = 0;
    }

    return Ordered;
}

static
HRESULT
GraphTunePrepareProbes(
    _In_ PGRAPH Primary,
    _In_ ULONG Count,
    _Out_writes_(Count) PULONG Probes
    )
{
    ULONG Index;
    ULONG Length;
    ULONG Ordered;
    ULONG Random;
    ULONG Sample;
    ULONG Contiguous;
    ULONG First;
    ULONG Scattered;
    ULONG Offset;
    PULONG Keys;
    HRESULT Result;
    RNG Rng = { 0 };
    PPERFECT_HASH_CONTEXT Context;
    PERFECT_HASH_TUNE_BEST_GRAPH_ORDER Order;

    Context = Primary->Context;
    Order = Context->TuneBestGraphOrder;
    if (Context->KeysSubset) {
        Keys = Context->KeysSubset->Values;
        Length = Context->KeysSubset->NumberOfValues;
    } else {
        Keys = (PULONG)Primary->Keys->KeyArrayBaseAddress;
        Length = Primary->NumberOfKeys;
    }

    Ordered = GraphTuneOrderedCount(Context, Count);

    //
    // Keep half of a partial ordered sweep in two long runs. At the
    // probe limit each run spans 64K keys (32K for mixed Auto), long
    // enough to expose reuse across many pages. Then sample the gap
    // between the runs in distributed 256-key windows. Excluding both
    // ends avoids repeating keys even just above the probe limit.
    //
    // Sorted order applies within each run or window. Time the long
    // runs together before restarting in the gap, even for sorted input.
    // A global sort would interleave the two parts of this workload.
    //

    Sample = min(Length, Ordered);
    Contiguous = (!Context->KeysSubset && Length > Ordered) ? Ordered / 2 : 0;
    First = Contiguous / 2;
    if (Contiguous) {
        ULONG Last;

        Last = Contiguous - First;
        memcpy(Probes, Keys, First * sizeof(ULONG));
        memcpy(Probes + First, Keys + (Length - Last), Last * sizeof(ULONG));
        GraphTuneSortProbes(Probes, First);
        GraphTuneSortProbes(Probes + First, Last);
    }

    Scattered = Sample - Contiguous;
    for (Index = 0; Index < Scattered; Index += 256) {
        ULONG Block;
        PULONG Window;

        Block = min(256u, Scattered - Index);
        if (Contiguous) {
            ULONG LastWindow;

            //
            // Anchor the outer windows at opposite ends of the gap.
            // Space any others evenly, allowing a short final window.
            //

            LastWindow = ((Scattered - 1) / 256) * 256;
            Offset = First + Index;
            if (LastWindow) {
                Offset += (ULONG)(((ULONGLONG)Index * (Length - Sample)) /
                                  LastWindow);
            }
        } else {
            Offset = (ULONG)(((ULONGLONG)Index * Length) / Scattered);
        }
        Window = Probes + Contiguous + Index;
        memcpy(Window, Keys + Offset, Block * sizeof(ULONG));
        if (Contiguous) {
            GraphTuneSortProbes(Window, Block);
        }
    }

    //
    // Keep complete sweeps and subset traces in their original order
    // unless sorting is required. Repeat short sweeps to fill the budget.
    //

    if (!Contiguous &&
        (!Context->KeysSubset || Order == TuneBestGraphOrderSorted)) {
        GraphTuneSortProbes(Probes, Sample);
    }
    for (Index = Sample; Index < Ordered; Index++) {
        Probes[Index] = Probes[Index - Sample];
    }

    Random = Count - Ordered;
    if (Random) {
        Rng.Seed = Context->RngSeed;
        RngPhilox43210Init(&Rng.Philox43210);
        Result = RngPhilox43210GenerateRandomBytes(
            &Rng.Philox43210,
            Random * sizeof(ULONG),
            (PBYTE)(Probes + Ordered)
        );
        if (FAILED(Result)) {
            return Result;
        }
        for (Index = Ordered; Index < Count; Index++) {
            Probes[Index] = Keys[PhFastRange32(Probes[Index], Length)];
        }
    }

    return S_OK;
}

static
PVOID
GraphTuneBorrowVertices(
    _Inout_ PGRAPH Graph,
    _In_ SIZE_T Bytes
    )
{
    SYSTEM_INFO SystemInfo;
    SIZE_T PageSize;

    if (Graph->Impl != 3 || IsCuGraph(Graph) || !Graph->Vertices3) {
        return NULL;
    }

    GetSystemInfo(&SystemInfo);
    PageSize = SystemInfo.dwPageSize;
    if (!PageSize || Graph->Info->Vertices3SizeInBytes <
                     (ULONGLONG)Bytes + PageSize + sizeof(ULONG)) {
        return NULL;
    }

    //
    // Alignment can push the last page beyond the packed words. Use
    // the same full-width reset as a promotion to unpacked vertices.
    //

    Graph->Flags.Vertices3Dirty = TRUE;
    if (Graph->Flags.UsingPackedVertices3) {
        Graph->Flags.AttemptPromotedVertices3 = TRUE;
    }
    return (PVOID)ALIGN_UP(Graph->Vertices3, PageSize);
}

#ifndef PH_GRAPH_TUNE_SELECTION_ONLY

#include "ChmOnline01RawDogEmit.h"

typedef struct _GRAPH_TUNE_FINALIST {
    PULONG Seeds;
    PVOID Assigned;
} GRAPH_TUNE_FINALIST, *PGRAPH_TUNE_FINALIST;

static
HRESULT
GraphTuneProbe(
    _In_ PPERFECT_HASH_TABLE Lookup,
    _In_opt_ PBYTE Code,
    _In_ ULONG Count,
    _In_reads_(Count) PULONG Probes,
    _Out_ PULONGLONG Checksum
    )
{
    ULONG Index;
    ULONG Value;
    ULONGLONG Sum;
    HRESULT Result;
    PPERFECT_HASH_TABLE_INDEX LookupIndex;

    Sum = 0;
#ifdef PH_HAS_RAWDOG_JIT
    if (Code) {
        PPH_JIT_INDEX32_SCALAR_FUNCTION Scalar;

        Scalar = (PPH_JIT_INDEX32_SCALAR_FUNCTION)Code;
        for (Index = 0; Index < Count; Index++) {
            Sum += Scalar(Probes[Index]);
        }
        *Checksum = Sum;
        return S_OK;
    }
#else
    UNREFERENCED_PARAMETER(Code);
#endif

    LookupIndex = Lookup->Vtbl->Index;
    for (Index = 0; Index < Count; Index++) {
        Result = LookupIndex(Lookup, Probes[Index], &Value);
        if (FAILED(Result)) {
            //
            // A trace may contain nonmembers with a coincident hash pair.
            //

            if (!Lookup->Context->KeysSubset || Result != E_FAIL) {
                return Result;
            }
            Value = 0;
        }
        Sum += Value;
    }
    *Checksum = Sum;
    return S_OK;
}

typedef struct _GRAPH_TUNE_TIMING_CONTEXT {
    PGRAPH Primary;
    PPERFECT_HASH_TABLE Lookup;
    PTABLE_INFO_ON_DISK Info;
    PGRAPH_TUNE_FINALIST Finalists;
    PBYTE *Code;
    PULONG Probes;
    LONGLONG (*Ticks)[4];
    SIZE_T Bytes;
    ULONG Count;
    ULONG ProbeCount;
    HRESULT Result;
    BOOLEAN UseRawDog;
    BOOLEAN Pinned;
    BYTE Padding[2];
    RTL_RECOMMENDED_CPU_AFFINITY Affinity;
} GRAPH_TUNE_TIMING_CONTEXT, *PGRAPH_TUNE_TIMING_CONTEXT;

static
HRESULT
GraphTuneRunTimingRounds(
    _Inout_ PGRAPH_TUNE_TIMING_CONTEXT Timing
    )
{
    ULONG Round;
    ULONG Slot;
    ULONG Index;
    ULONG Element;
    HRESULT Result;
    LARGE_INTEGER Start;
    LARGE_INTEGER End;
    ULONGLONG Checksum;
    ULONGLONG Previous[MAX_BEST_GRAPH_SHORTLIST + 1];
    PPERFECT_HASH_TABLE Lookup = Timing->Lookup;
    PRTL Rtl = Lookup->Rtl;
    PTABLE_INFO_ON_DISK Info = Timing->Info;

    for (Round = 0; Round < 4; Round++) {
        for (Slot = 0; Slot < Timing->Count; Slot++) {
            PBYTE Kernel;
            PULONG Assigned;

            Index = (Round & 1) ? Timing->Count - 1 - Slot : Slot;
            Kernel = NULL;
#ifdef PH_HAS_RAWDOG_JIT
            if (Timing->UseRawDog) {
                Kernel = Timing->Code[Index];
            }
#endif
            CopyMemory(&Info->FirstSeed,
                       Timing->Finalists[Index].Seeds,
                       Info->NumberOfSeeds * sizeof(ULONG));
            Assigned = (PULONG)Timing->Finalists[Index].Assigned;
            if (Lookup->State.UsingAssigned16 &&
                !IsUsingAssigned16(Timing->Primary)) {
                for (Element = 0; Element < Info->NumberOfTableElements.LowPart;
                     Element++) {
                    Lookup->Assigned16[Element] = (USHORT)Assigned[Element];
                }
            } else {
                CopyMemory(Lookup->TableDataBaseAddress,
                           Assigned,
                           Timing->Bytes);
            }

            Result = GraphTuneProbe(Lookup,
                                    Kernel,
                                    16384,
                                    Timing->Probes,
                                    &Checksum);
            if (FAILED(Result)) {
                return Result;
            }
            QueryPerformanceCounter(&Start);
            Result = GraphTuneProbe(Lookup,
                                    Kernel,
                                    Timing->ProbeCount,
                                    Timing->Probes,
                                    &Checksum);
            QueryPerformanceCounter(&End);
            if (FAILED(Result)) {
                return Result;
            }
            Timing->Ticks[Index][Round] = End.QuadPart - Start.QuadPart;

            //
            // Nonmember indices in subset traces can differ by finalist.
            // Member-only streams must also match the primary checksum.
            //

            if ((Round && Previous[Index] != Checksum) ||
                (Index && !Timing->Primary->Context->KeysSubset &&
                 Previous[0] != Checksum)) {
                return PH_E_INVARIANT_CHECK_FAILED;
            }
            Previous[Index] = Checksum;
        }
    }

    return S_OK;
}

#if defined(PH_WINDOWS)
static
DWORD
WINAPI
GraphTuneTimingWorker(
    _In_ PVOID Parameter
    )
{
    PGRAPH_TUNE_TIMING_CONTEXT Timing = (PGRAPH_TUNE_TIMING_CONTEXT)Parameter;

    Timing->Pinned = PhRtlPinCurrentThreadToRecommendedCpu(&Timing->Affinity);
    if (Timing->Pinned) {
        Timing->Result = GraphTuneRunTimingRounds(Timing);
    }
    return 0;
}
#elif defined(PH_LINUX)
static
PVOID
GraphTuneTimingWorker(
    _In_ PVOID Parameter
    )
{
    PGRAPH_TUNE_TIMING_CONTEXT Timing = (PGRAPH_TUNE_TIMING_CONTEXT)Parameter;

    Timing->Pinned = PhRtlPinCurrentThreadToRecommendedCpu(&Timing->Affinity);
    if (Timing->Pinned) {
        Timing->Result = GraphTuneRunTimingRounds(Timing);
    }
    return NULL;
}
#endif

static
HRESULT
GraphTuneFinalists(
    _Inout_ PGRAPH Primary,
    _In_ ULONG Count,
    _In_reads_(Count) PGRAPH_TUNE_FINALIST Finalists,
    _Out_ PULONG WinnerIndex,
    _Out_ DOUBLE *Speedup
    )
{
    ULONG Index;
    PGRAPH_TUNE_SELECT_WINNER SelectWinner;
    ULONG ProbeCount;
    SIZE_T Bytes;
    HRESULT Result;
    BOOLEAN LargePages;
    BOOLEAN UseRawDog = FALSE;
    BOOLEAN TimedOnWorker = FALSE;
    PVOID Allocation = NULL;
    PALLOCATOR Allocator;
    PRTL Rtl;
    PULONG Probes;
    LONGLONG Ticks[MAX_BEST_GRAPH_SHORTLIST + 1][4];
    PBYTE Code[MAX_BEST_GRAPH_SHORTLIST + 1] = { 0 };
    PPERFECT_HASH_TABLE Table;
    TABLE_INFO_ON_DISK Info;
    PERFECT_HASH_TABLE Lookup = { 0 };
    GRAPH_TUNE_TIMING_CONTEXT Timing = { 0 };
#ifdef PH_HAS_RAWDOG_JIT
    RAWDOG_EMIT_SPEC Spec;
#endif

    if (Count < 2 || Count > ARRAYSIZE(Ticks)) {
        return E_INVALIDARG;
    }

    //
    // The live table is still under construction. Give the existing
    // dispatch a private view of the seeds and a page-aligned buffer.
    // Match the RawDog Assigned16 padding contract for the final load.
    //

    Table = Primary->Context->Table;
    Rtl = Table->Rtl;
    Allocator = Table->Allocator;
    Info = *Table->TableInfoOnDisk;
    Lookup.Vtbl = Table->Vtbl;
    Lookup.Rtl = Rtl;
    Lookup.Context = Primary->Context;
    Lookup.State = Table->State;
    Lookup.HashFunctionId = Table->HashFunctionId;
    Lookup.MaskFunctionId = Table->MaskFunctionId;
    Lookup.HashMask = Table->HashMask;  // Also Bank2Elements in FastRange.
    Lookup.IndexMask = Table->IndexMask;
    Lookup.Bank1Elements = Table->Bank1Elements;
    Lookup.TableInfoOnDisk = &Info;
    Bytes = (SIZE_T)Info.NumberOfTableElements.QuadPart *
            Info.AssignedElementSizeInBytes;
    LargePages = Table->TableCreateFlags.TryLargePagesForTableData != FALSE;
    ProbeCount = max(65536u, min(Primary->NumberOfKeys, 262144u));

    //
    // A large partial sweep can spend more time on lookups. Avoid
    // faulting in another table-sized buffer. Once peeling is complete,
    // verification reads Assigned and its bitmap. The degree array is idle.
    // Only the separate scratch graph can be replayed after timing.
    //

    if (!LargePages && Primary->NumberOfKeys > ProbeCount &&
        !Lookup.Context->KeysSubset &&
        GraphTuneOrderedCount(Lookup.Context, ProbeCount)) {
        Lookup.TableDataBaseAddress = GraphTuneBorrowVertices(Primary, Bytes);
    }
    if (!Lookup.TableDataBaseAddress) {
        Allocation = Rtl->Vtbl->TryLargePageVirtualAlloc(
            Rtl,
            NULL,
            LargePages ? ROUND_TO_LARGE_PAGES(Bytes + sizeof(ULONG)) :
                         Bytes + sizeof(ULONG),
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
            &LargePages
        );
        if (!Allocation) {
            return E_OUTOFMEMORY;
        }
        Lookup.TableDataBaseAddress = Allocation;
    }
    Probes = Allocator->Vtbl->Calloc(Allocator, ProbeCount, sizeof(ULONG));
    if (!Probes) {
        Result = E_OUTOFMEMORY;
        goto Cleanup;
    }

    Result = GraphTunePrepareProbes(Primary, ProbeCount, Probes);
    if (FAILED(Result)) {
        goto Cleanup;
    }

    //
    // Emit once per finalist using the online scalar ABI. Fall back to
    // the installed table dispatch for the whole field if JIT is absent
    // or unavailable. Never compare two different lookup backends.
    //

#ifdef PH_HAS_RAWDOG_JIT
    UseRawDog = Info.KeySizeInBytes == sizeof(ULONG);
    for (Index = 0; UseRawDog && Index < Count; Index++) {
        CopyMemory(&Info.FirstSeed,
                   Finalists[Index].Seeds,
                   Info.NumberOfSeeds * sizeof(ULONG));
        Result = RawDogBuildEmitSpecFromTable(
            &Lookup,
            (ULONGLONG)(ULONG_PTR)Lookup.TableDataBaseAddress,
            &Spec
        );
        if (FAILED(Result) ||
            FAILED(RawDogEmitScalarIndex32(&Spec, &Code[Index]))) {
            UseRawDog = FALSE;
        }
    }
#endif

    Timing.Primary = Primary;
    Timing.Lookup = &Lookup;
    Timing.Info = &Info;
    Timing.Finalists = Finalists;
    Timing.Code = Code;
    Timing.Probes = Probes;
    Timing.Ticks = Ticks;
    Timing.Bytes = Bytes;
    Timing.Count = Count;
    Timing.ProbeCount = ProbeCount;
    Timing.UseRawDog = UseRawDog;
    Timing.Result = E_UNEXPECTED;

    //
    // On hosts with unequal L3 cache slices across permitted cores (e.g.
    // dual-CCD 3D V-Cache), run the timing rounds on a short-lived worker
    // pinned to the table's target CCD so finalist selection cannot migrate
    // across chiplets or alter the caller thread's affinity.
    //

#if defined(PH_WINDOWS) || defined(PH_LINUX)
    if (Rtl->CpuFeatures.Flags.HasAsymmetricL3Cache) {
        PhRtlQueryRecommendedCpuAffinity((ULONGLONG)Bytes, &Timing.Affinity);
        if (Timing.Affinity.HasRecommendation &&
            Timing.Affinity.PermittedAsymmetricL3 &&
            Timing.Affinity.PermittedCpuCount > 1u) {
#if defined(PH_WINDOWS)
            HANDLE Worker = CreateThread(NULL,
                                         0,
                                         GraphTuneTimingWorker,
                                         &Timing,
                                         0,
                                         NULL);
            if (Worker) {
                if (WaitForSingleObject(Worker, INFINITE) == WAIT_OBJECT_0 &&
                    Timing.Pinned) {
                    TimedOnWorker = TRUE;
                }
                CloseHandle(Worker);
            }
#elif defined(PH_LINUX)
            pthread_t Worker;
            if (pthread_create(&Worker,
                               NULL,
                               GraphTuneTimingWorker,
                               &Timing) == 0) {
                if (pthread_join(Worker, NULL) == 0 && Timing.Pinned) {
                    TimedOnWorker = TRUE;
                }
            }
#endif
        }
    }
#endif

    if (TimedOnWorker) {
        Result = Timing.Result;
    } else {
        Result = GraphTuneRunTimingRounds(&Timing);
    }
    if (FAILED(Result)) {
        goto Cleanup;
    }

    //
    // Tests can select a specific challenger on a private context. Keep
    // replay, lookup, checksums and final materialization on the real path.
    //

    SelectWinner = Primary->Context->SelectTuneWinner;
    if (!SelectWinner) {
        SelectWinner = GraphTuneSelectWinner;
    }
    *WinnerIndex = SelectWinner(Count, Ticks, Speedup);
    Result = S_OK;

Cleanup:
#ifdef PH_HAS_RAWDOG_JIT
    for (Index = 0; Index < Count; Index++) {
        if (Code[Index]) {
            RawDogFreeExecutableBytes(Code[Index]);
        }
    }
#endif
    if (Probes) {
        Allocator->Vtbl->FreePointer(Allocator, PPV(&Probes));
    }
    if (Allocation) {
        VirtualFree(Allocation, 0, MEM_RELEASE);
    }
    return Result;
}

#endif // PH_GRAPH_TUNE_SELECTION_ONLY

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

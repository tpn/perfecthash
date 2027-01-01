/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphCoverage.cpp

Abstract:

    Verify solved graphs and score, compare and retain candidates for
    FindBestGraph. The solver's pair width and the emitted table's
    element width can differ.

--*/

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4365 4505 4514 4996 5029 5220)
#if _MSC_VER >= 1950
#pragma warning(disable: 4865)
#endif
#endif

#ifndef EXTERN_C_BEGIN
#define EXTERN_C_BEGIN extern "C" {
#define EXTERN_C_END }
#endif

EXTERN_C_BEGIN
#include "stdafx.h"
#include "PerfectHashEventsPrivate.h"
#ifdef PH_USE_CUDA
#include "Chm02Private.h"
#endif
EXTERN_C_END

#ifdef PH_HAS_ARM64_NEON
#include <arm_neon.h>
#endif
#include "GraphSolver.hpp"

#ifdef _MSC_VER
#pragma warning(pop)
// The ETW manifest uses signed attempts and unsigned HRESULTs.
#pragma warning(disable: 4365 4710 4711 5045)
#endif

#ifndef PH_WINDOWS
#define EventEnabledGraphFoundEvent() (0)
#define EventEnabledGraphFoundEqualBestEvent() (0)
#endif

namespace {

typedef struct _COVERAGE_TRAITS_32 {
    using Assigned = ASSIGNED;
    using Pair = VERTEX_PAIR;
    using Coverage = ASSIGNED_MEMORY_COVERAGE;
    static constexpr bool Is16 = false;
    static constexpr ULONG PerLine = NUM_ASSIGNED_PER_CACHE_LINE;
    static constexpr ULONG PerSector = NUM_ASSIGNED_PER_GPU_SECTOR;

    static
    Coverage *
    GetCoverage(
        _In_ PGRAPH Graph
        )
    {
        return &Graph->AssignedMemoryCoverage;
    }

    static
    Assigned *
    GetAssigned(
        _In_ PGRAPH Graph
        )
    {
        return Graph->Assigned;
    }
} COVERAGE_TRAITS_32;

typedef struct _COVERAGE_TRAITS_16 {
    using Assigned = ASSIGNED16;
    using Pair = VERTEX16_PAIR;
    using Coverage = ASSIGNED16_MEMORY_COVERAGE;
    static constexpr bool Is16 = true;
    static constexpr ULONG PerLine = NUM_ASSIGNED16_PER_CACHE_LINE;
    static constexpr ULONG PerSector = NUM_ASSIGNED16_PER_GPU_SECTOR;

    static
    Coverage *
    GetCoverage(
        _In_ PGRAPH Graph
        )
    {
        return &Graph->Assigned16MemoryCoverage;
    }

    static
    Assigned *
    GetAssigned(
        _In_ PGRAPH Graph
        )
    {
        return Graph->Assigned16;
    }
} COVERAGE_TRAITS_16;

//
// The bitmap suffices to detect collisions. No consumer needs the
// previous key or its recomputed index, so avoid a second key array.
//

template<typename Traits, typename HashType>
static
HRESULT
GraphVerifyImpl(
    _Inout_ PGRAPH Graph,
    _In_ const HashType &Hash
    )
{
    ULONG Edge;
    ULONG Index;
    ULONG IndexMask;
    ULONG Collisions = 0;
    bool WrongOrdinal = false;
    const ULONG NumberOfKeys = Graph->NumberOfKeys;
    GRAPH_SEEDS Seeds = Graph->GraphSeeds;
    PPERFECT_HASH_TABLE Table;
    const KEY *Keys;
    const typename Traits::Assigned *Assigned;
    typename Traits::Pair Pair;

    Table = Graph->Info->Context->Table;
    IndexMask = (typename Traits::Assigned)Table->IndexMask;
    Keys = (const KEY *)Table->Keys->KeyArrayBaseAddress;
    Assigned = Traits::GetAssigned(Graph);

    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        Pair = Hash.template Pair<typename Traits::Pair>(Keys[Edge], Seeds);
        ASSERT(Pair.Vertex1 != Pair.Vertex2);
        Index = (Assigned[Pair.Vertex1] + Assigned[Pair.Vertex2]) & IndexMask;

        //
        // A permutation of the ordinals is still unique. Reject it, but
        // preserve the collision diagnostic for duplicate indices. An
        // invalid FastRange sum need not fit the verification bitmap.
        //

        if (Index != Edge) {
            if (Index >= Graph->AssignedBitmap.SizeOfBitMap) {
                return PH_E_TABLE_VERIFICATION_FAILED;
            }
            WrongOrdinal = true;
        }
        if (TestGraphBit(AssignedBitmap, Index)) {
            Collisions++;
        }
        SetGraphBit(AssignedBitmap, Index);
    }

    if (Collisions) {
        return PH_E_COLLISIONS_ENCOUNTERED_DURING_GRAPH_VERIFICATION;
    }
    return WrongOrdinal ? PH_E_TABLE_VERIFICATION_FAILED : S_OK;
}

template<typename Traits>
static
HRESULT
GraphVerifyAssigned(
    _Inout_ PGRAPH Graph
    )
{
    PRTL Rtl;
    HRESULT Result;
    PGRAPH_INFO Info;
    PPERFECT_HASH_TABLE Table;

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }
    ASSERT(IsUsingAssigned16(Graph) == Traits::Is16);
    if (SkipGraphVerification(Graph)) {
        return PH_S_GRAPH_VERIFICATION_SKIPPED;
    }

    Info = Graph->Info;
    Rtl = Info->Context->Rtl;
    Table = Info->Context->Table;
    if (Graph->Flags.AssignedBitmapDirty &&
        Info->AssignedBitmapBufferSizeInBytes) {
        ZeroMemory((PDWORD64)Graph->AssignedBitmap.Buffer,
                   Info->AssignedBitmapBufferSizeInBytes);
    }
    ASSERT(Rtl->RtlNumberOfSetBits(&Graph->AssignedBitmap) == 0);
    Graph->Flags.AssignedBitmapDirty = TRUE;

    auto Verify = [Graph](const auto &Hash) {
        return GraphVerifyImpl<Traits>(Graph, Hash);
    };
    Result = GraphDispatchHash<typename Traits::Pair>(Table, Verify);

    if (Graph->Values) {
        Graph->Allocator->Vtbl->FreePointer(Graph->Allocator,
                                            PPV(&Graph->Values));
    }
    if (SUCCEEDED(Result) &&
        Rtl->RtlNumberOfSetBits(&Graph->AssignedBitmap) != Graph->NumberOfKeys) {
        return
            PH_E_NUM_ASSIGNMENTS_NOT_EQUAL_TO_NUM_KEYS_DURING_GRAPH_VERIFICATION;
    }

    return Result;
}

template<typename LeftType, typename RightType>
constexpr auto
GraphMinimum(
    _In_ LeftType Left,
    _In_ RightType Right
    )
{
    return (Left < Right ? Left : Right);
}

template<typename LeftType, typename RightType>
constexpr auto
GraphMaximum(
    _In_ LeftType Left,
    _In_ RightType Right
    )
{
    return (Left > Right ? Left : Right);
}

}

EXTERN_C_BEGIN

GRAPH_CALCULATE_MEMORY_COVERAGE_CACHE_LINE_COUNTS
    GraphCalculateMemoryCoverageCacheLineCounts;
GRAPH_CALCULATE_MEMORY_COVERAGE_CACHE_LINE_COUNTS
    GraphCalculateMemoryCoverage16CacheLineCounts;

_Use_decl_annotations_
HRESULT
GraphVerify(
    PGRAPH Graph
    )
{
    return GraphVerifyAssigned<COVERAGE_TRAITS_32>(Graph);
}

_Use_decl_annotations_
HRESULT
GraphVerify16(
    PGRAPH Graph
    )
{
    return GraphVerifyAssigned<COVERAGE_TRAITS_16>(Graph);
}

HRESULT
GraphCaptureSolvedTime(
    _Inout_ PGRAPH Graph
    )
{
    SYSTEMTIME SystemTime;

    GetLocalTime(&SystemTime);
    if (!SystemTimeToFileTime(&SystemTime, &Graph->SolvedTime.AsFileTime)) {
        SYS_ERROR(SystemTimeToFileTime);
        return PH_E_SYSTEM_CALL_FAILED;
    }
    return S_OK;
}

_Requires_exclusive_lock_held_(Graph->Lock)
VOID
GraphCalculateSolvedCoverage(
    _Inout_ PGRAPH Graph
    )
{
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED16_MEMORY_COVERAGE Coverage16;

    //
    // Calculate memory coverage information if applicable.
    //

    if (WantsAssignedMemoryCoverage(Graph)) {
        Graph->Flags.CoverageDirty = TRUE;
        Graph->Vtbl->CalculateAssignedMemoryCoverage(Graph);
    } else if (WantsAssignedMemoryCoverageForKeysSubset(Graph)) {
        Graph->Flags.CoverageDirty = TRUE;
        Graph->Vtbl->CalculateAssignedMemoryCoverageForKeysSubset(Graph);
    }

    if (!IsUsingAssigned16(Graph)) {
        Coverage = &Graph->AssignedMemoryCoverage;
        Coverage->MaxGraphTraversalDepth = Graph->MaximumTraversalDepth;
        Coverage->TotalGraphTraversals = Graph->TotalTraversals;
        Coverage->NumberOfEmptyVertices = Graph->NumberOfEmptyVertices;
        Coverage->NumberOfCollisionsDuringAssignment = Graph->Collisions;
    } else {
        Coverage16 = &Graph->Assigned16MemoryCoverage;
        Coverage16->MaxGraphTraversalDepth = Graph->MaximumTraversalDepth;
        Coverage16->TotalGraphTraversals = Graph->TotalTraversals;
        Coverage16->NumberOfEmptyVertices = Graph->NumberOfEmptyVertices;
        Coverage16->NumberOfCollisionsDuringAssignment = Graph->Collisions;
    }
}

FORCEINLINE
VOID
GraphStoreSolverValue(
    _Inout_ volatile LONGLONG *Slot,
    _In_ LONGLONG Value
    )
{
#ifdef PH_WINDOWS
    InterlockedExchange64(Slot, Value);
#else
    __atomic_store_n(Slot, Value, __ATOMIC_RELEASE);
#endif
}

LONGLONG
GraphCountSolution(
    _In_ PGRAPH Graph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;

    GraphStoreSolverValue(
        (volatile LONGLONG *)&Context->MostRecentSolvedAttempt,
        (LONGLONG)Graph->Attempt
    );
    return InterlockedIncrement64(&Context->FinishedCount);
}

//
// The only mutable payload is a single atomic word.  Publish it before
// the geometry on the first win.  Subsequent stores can only improve the
// threshold, so comparing against an older word is conservative.  The
// coordinator drains workers before changing geometry or predicate.
//

FORCEINLINE
LONGLONG
GraphShadowGeometry(
    _In_ PGRAPH Graph
    )
{
    return (LONGLONG)(((ULONGLONG)Graph->NumberOfVertices << 32) |
                      Graph->NumberOfKeys);
}

FORCEINLINE
VOID
GraphCopyShadowBits(
    _Out_writes_bytes_all_(sizeof(DOUBLE)) PVOID Destination,
    _In_reads_bytes_(sizeof(DOUBLE)) const VOID *Source
    )
{
    //
    // CopyInline uses DWORD64 accesses.  On strict-aliasing compilers
    // use an inline byte copy to preserve the double representation.
    //

#if defined(_MSC_VER) && !defined(__clang__)
    CopyInline(Destination, Source, sizeof(DOUBLE));
#else
    memcpy(Destination, Source, sizeof(DOUBLE));
#endif
}

FORCEINLINE
BOOLEAN
GraphReachedSolutionLimit(
    _In_ PGRAPH Graph
    )
{
    return (GraphHasSolutionLimit(Graph->Context) &&
            Graph->SolutionNumber == Graph->Context->TargetNumberOfSolutions);
}

static
VOID
GraphPublishBestValue(
    _In_ PGRAPH Graph,
    _In_ ULONGLONG Value,
    _In_ DOUBLE ValueAsDouble
    )
{
    LONGLONG Bits;
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;
    if (Context->AlgorithmId != PerfectHashChm01AlgorithmId) {
        return;
    }

    if (DoesBestCoverageTypeUseDouble(Context->BestCoverageType)) {
        GraphCopyShadowBits(&Bits, &ValueAsDouble);
    } else {
        GraphCopyShadowBits(&Bits, &Value);
    }
    GraphStoreSolverValue(&Context->BestGraphShadowValueBits, Bits);
    GraphStoreSolverValue(&Context->BestGraphShadowGeometry,
                          GraphShadowGeometry(Graph));
}

_Success_(return != FALSE)
BOOLEAN
GraphReadBestValue(
    _In_ PGRAPH Graph,
    _Out_ PLONGLONG Bits
    )
{
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;
    if (Context->AlgorithmId != PerfectHashChm01AlgorithmId ||
        IsCuGraph(Graph) || StopSolving(Context) ||
        GraphReachedSolutionLimit(Graph) ||
        EventEnabledGraphFoundEvent() || !Graph->NumberOfVertices ||
        PhLoadSolverCounter(&Context->BestGraphShadowGeometry) !=
            GraphShadowGeometry(Graph)) {
        return FALSE;
    }

    *Bits = PhLoadSolverCounter(&Context->BestGraphShadowValueBits);
    return TRUE;
}

BOOLEAN
GraphIsStrictlyWorse(
    _In_ PGRAPH Graph
    )
/*++

Routine Description:

    Compare the best value against the candidate in predicate order.
    Equal slopes must reach the locked intercept and correlation tests.

--*/
{
    LONGLONG Bits;
    DOUBLE BestDouble;
    BOOLEAN UseDouble;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type;

    if (!GraphReadBestValue(Graph, &Bits)) {
        return FALSE;
    }

    Type = Graph->Context->BestCoverageType;
    UseDouble = DoesBestCoverageTypeUseDouble(Type);
    GraphCopyShadowBits(&BestDouble, &Bits);

#define CANDIDATE_FIELD(Name) (IsUsingAssigned16(Graph) ?                      \
    Graph->Assigned16MemoryCoverage.Name : Graph->AssignedMemoryCoverage.Name)

#define CHECK_STRICT_LOSER(Name, Comparison, Comparator)                      \
    case BestCoverageType##Comparison##Name##Id:                              \
        if (UseDouble) {                                                      \
            return (BestDouble Comparator (DOUBLE)CANDIDATE_FIELD(Name));     \
        }                                                                     \
        return ((ULONGLONG)Bits Comparator (ULONGLONG)CANDIDATE_FIELD(Name));

    switch (Type) {
        BEST_COVERAGE_TYPE_TABLE_ENTRY(CHECK_STRICT_LOSER)
        case BestCoverageTypeNullId:
        case BestCoverageTypeInvalidId:
        default:
            return FALSE;
    }

#undef CHECK_STRICT_LOSER
#undef CANDIDATE_FIELD
}

//
// Slots minimize line count, maximize concentration or assigned-array
// score, then minimize page count, used lines and misses. Positive window
// means sort like their unsigned bit patterns. Page and miss ties need the
// locked line comparison because that secondary value can move either way.
//

BOOLEAN
GraphCheckShortlist(
    _In_ PGRAPH Graph,
    _In_ BOOLEAN Publish
    )
/*++

Routine Description:

    Before taking the winner lock, reject only candidates that cannot
    improve any slot. Under the lock store seeds, never worker pointers.

--*/
{
    ULONG Slot;
    ULONG Index;
    ULONG Used;
    DOUBLE Lines;
    DOUBLE Pages;
    ULONGLONG Value;
    ULONGLONG Previous;
    ULONGLONG SecondMetric;
    ULONGLONG Concentration;
    ULONGLONG Misses;
    LONGLONG Bits;
    BOOLEAN Better;
    BOOLEAN BreakTies;
    PBEST_GRAPH_SHORTLIST_ENTRY Entry;
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;
#define READ_METRIC(Name) (IsUsingAssigned16(Graph) ?                          \
    Graph->Assigned16MemoryCoverage.Name : Graph->AssignedMemoryCoverage.Name)

    Lines = READ_METRIC(WindowedEndpointCacheLines);
    Pages = READ_METRIC(WindowedEndpointPages);
    Concentration = READ_METRIC(EndpointReadConcentration);
    SecondMetric = (Context->Table->TableCreateFlags.TuneBestGraphWithScore ?
                    READ_METRIC(Score) : Concentration);
    Used = READ_METRIC(NumberOfEndpointUsedCacheLines);
    Misses = READ_METRIC(SimulatedDtlbMisses);
#undef READ_METRIC

    for (Slot = 0; Slot < Context->BestGraphShortlistCount; Slot++) {
        switch (Slot) {
            case 0:
                GraphCopyShadowBits(&Value, &Lines);
                break;
            case 1:
                Value = SecondMetric;
                break;
            case 2:
                GraphCopyShadowBits(&Value, &Pages);
                break;
            case 3:
                Value = Used;
                break;
            default:
                Value = Misses;
                break;
        }

        Bits = PhLoadSolverCounter(&Context->ShortlistThresholds[Slot]);
        Previous = (ULONGLONG)Bits;
        Better = Slot == 1 ? Value > Previous : Value < Previous;
        BreakTies = (Slot == 2 || Slot == 4) && Value == Previous;
        if (!Publish) {
            if (Better || BreakTies) {
                return TRUE;
            }
            continue;
        }

        Entry = &Context->Shortlist[Slot];
        if (Entry->Attempt && !Better &&
            !(BreakTies && Lines < Entry->WindowedEndpointCacheLines)) {
            continue;
        }
        Entry->Attempt = Graph->Attempt;
        Entry->SolutionNumber = Graph->SolutionNumber;
        if (Context->RngId == PerfectHashRngPhilox43210Id) {
            Entry->RngSeed = Graph->Rng->Seed;
            Entry->RngSubsequence = Graph->Rng->Subsequence;
            Entry->RngCurrentOffset = Graph->Rng->Philox43210.TotalCount;
        }
        Entry->WindowedEndpointCacheLines = Lines;
        Entry->WindowedEndpointPages = Pages;
        Entry->EndpointReadConcentration = Concentration;
        Entry->NumberOfEndpointUsedCacheLines = Used;
        Entry->SimulatedDtlbMisses = Misses;
        for (Index = 0; Index < Graph->NumberOfSeeds; Index++) {
            Entry->Seeds[Index] = Graph->Seeds[Index];
        }
        GraphStoreSolverValue(&Context->ShortlistThresholds[Slot],
                              (LONGLONG)Value);
    }

    return FALSE;
}

VOID
VerifyMemoryCoverageInvariants(
    _In_ PGRAPH Graph,
    _In_ PASSIGNED_MEMORY_COVERAGE Coverage
    );

VOID
VerifyMemoryCoverage16Invariants(
    _In_ PGRAPH Graph,
    _In_ PASSIGNED16_MEMORY_COVERAGE Coverage
    );

typedef struct _ENDPOINT_LOCALITY_SUMMARY {
    ULONG SameLargePageCount;
    ULONG SamePageCount;
    ULONG SameLineCount;
    ULONG EndpointUsedLines;
    ULONG EndpointEmptyLines;
    ULONG Padding;
    DOUBLE WindowedEndpointCacheLines;
    DOUBLE HardwareLocalityScore;
    DOUBLE WindowedEndpointPages;
    ULONGLONG EndpointReadConcentration;
    ULONGLONG SimulatedDtlbMisses;
} ENDPOINT_LOCALITY_SUMMARY;
typedef ENDPOINT_LOCALITY_SUMMARY *PENDPOINT_LOCALITY_SUMMARY;

typedef struct _ENDPOINT_SCRATCH_STATE {
    ULONG Epoch;
    ULONG ReuseSummary;
    DOUBLE StagedWindowMean;
    DOUBLE StagedWindowPages;
    ULONGLONG StagedMissesPlusOne;
} ENDPOINT_SCRATCH_STATE, *PENDPOINT_SCRATCH_STATE;

C_ASSERT(sizeof(ENDPOINT_SCRATCH_STATE) <= sizeof(YMMWORD));

FORCEINLINE
PENDPOINT_SCRATCH_STATE
GraphEndpointScratchState(
    _In_ PGRAPH Graph
    )
{
    SIZE_T Bytes;

    //
    // GraphLoadInfo allocates a private tail.  Standalone callers can
    // supply just the arrays, with no graph info or persistent state.
    //

    if (!IsGraphInfoLoaded(Graph) || !Graph->Info ||
        !Graph->EndpointLocalityScratch) {
        return NULL;
    }
    Bytes = (SIZE_T)Graph->Info->EndpointLocalityScratchSizeInBytes;
    if (!Bytes || Graph->EndpointLocalityScratchSizeInBytes <
                  Bytes + sizeof(YMMWORD)) {
        return NULL;
    }

    return (PENDPOINT_SCRATCH_STATE)((PBYTE)Graph->EndpointLocalityScratch +
                                     Bytes);
}

FORCEINLINE
BOOLEAN
ShouldCalculateEndpointLocalityCoverage(
    _In_ PGRAPH Graph
    )
/*++

Routine Description:

    Returns TRUE when FindBestMemoryCoverage mode is active and the selected
    --BestCoverageType predicate requires host-side endpoint-locality
    evaluation over Graph->VertexPairs.

Arguments:

    Graph - Supplies a pointer to the graph instance.

Return Value:

    TRUE if endpoint-locality metrics are required; FALSE otherwise.

--*/
{
    PENDPOINT_SCRATCH_STATE State;

    if (!Graph->Context || !FindBestMemoryCoverage(Graph->Context) ||
        !DoesBestCoverageTypeRequireHostVertexPairs(
            Graph->Context->BestCoverageType
        )) {
        return FALSE;
    }

    State = GraphEndpointScratchState(Graph);
    return (!State || !State->ReuseSummary);
}

FORCEINLINE
VOID
GetGraphEmittedEndpointLineGeometry(
    _In_ PGRAPH Graph,
    _In_ ULONG FallbackTotalLines,
    _In_ BOOLEAN UseAssigned16Pairs,
    _Out_ PULONG EmittedElementShiftOut,
    _Out_ PULONG TotalEndpointLinesOut
    )
/*++

Routine Description:

    Derives the emitted assignment element shift (ASSIGNED16_SHIFT vs
    ASSIGNED_SHIFT) and emitted 64-byte cache-line count for endpoint-locality
    evaluation and early-exit bounds, accounting for mixed-width FastRange
    solves (32,769..65,536 keys) that solve with 32-bit VertexPairs while
    emitting a 16-bit USHORT table.

Arguments:

    Graph - Supplies a pointer to the graph instance.

    FallbackTotalLines - Supplies the solver coverage struct's
        TotalNumberOfCacheLines.

    UseAssigned16Pairs - Supplies TRUE when the graph uses 16-bit Vertex16Pairs.

    EmittedElementShiftOut - Receives the emitted element byte shift.

    TotalEndpointLinesOut - Receives the total number of 64-byte cache lines in
        the emitted assignment table.

Return Value:

    None.

--*/
{
    BOOLEAN UsingEmittedAssigned16;
    ULONG EmittedElementShift;
    ULONG TotalEndpointLines;

    UsingEmittedAssigned16 = (
        UseAssigned16Pairs != FALSE ||
        (Graph->Context != NULL &&
         Graph->Context->Table != NULL &&
         Graph->Context->Table->State.UsingAssigned16 != FALSE)
    );
    EmittedElementShift = UsingEmittedAssigned16
        ? ASSIGNED16_SHIFT
        : ASSIGNED_SHIFT;
    TotalEndpointLines = (
        (UsingEmittedAssigned16 &&
         !UseAssigned16Pairs &&
         Graph->NumberOfVertices > 0)
            ? (ULONG)BYTES_TO_CACHE_LINES(
                  ((ULONGLONG)Graph->NumberOfVertices) << ASSIGNED16_SHIFT
              )
            : FallbackTotalLines
    );

    *EmittedElementShiftOut = EmittedElementShift;
    *TotalEndpointLinesOut = TotalEndpointLines;
}

FORCEINLINE
ULONG
GraphEndpointCount(
    _In_ PGRAPH Graph
    )
{
    return (Graph->Context && Graph->Context->KeysSubset ?
            Graph->Context->KeysSubset->NumberOfValues : Graph->NumberOfKeys);
}

FORCEINLINE
ULONG
GraphEndpointPageShift(
    _In_ PGRAPH Graph
    )
{
    if (Graph->Info && Graph->Info->EndpointPageShift) {
        return Graph->Info->EndpointPageShift;
    }
    return PAGE_SHIFT;
}

FORCEINLINE
ULONG
GraphDtlbEntries(
    _In_ PGRAPH Graph
    )
{
    ULONG Entries;

    Entries = Graph->Context->BestCoverageDtlbEntries;
    return (Entries >= MIN_BEST_COVERAGE_DTLB_ENTRIES &&
            Entries <= MAX_BEST_COVERAGE_DTLB_ENTRIES ?
            Entries : DEFAULT_BEST_COVERAGE_DTLB_ENTRIES);
}

FORCEINLINE
ULONG
GraphEndpointUnits(
    _In_ ULONG TotalLines,
    _In_ ULONG UnitShift
    )
{
    return 1u + ((TotalLines - 1u) >> (UnitShift - CACHE_LINE_SHIFT));
}

static
ULONG
GraphDisjointBankUnits(
    _In_ PGRAPH Graph,
    _In_ ULONG UnitsShift
    )
/*++

Routine Description:

    Return the first bank's line or page count if the banks are disjoint
    at this granularity. A line-aligned split can still share a page.

--*/
{
    ULONG Split;
    PPERFECT_HASH_TABLE Table;

    Table = Graph->Context ? Graph->Context->Table : NULL;
    if (!Table || !(Table->State.UsingBipartite ||
                    Table->State.UsingFastRange)) {
        return 0;
    }
    Split = (Table->State.UsingAsymmetricBipartite ?
             Graph->Bank1Vertices : (Graph->NumberOfVertices >> 1));
    if ((Split & ((1u << UnitsShift) - 1u)) != 0 ||
        Split >= Graph->NumberOfVertices) {
        return 0;
    }
    return Split >> UnitsShift;
}

static
ULONG
GraphMinimumEndpointUnits(
    _In_ PGRAPH Graph,
    _In_ ULONG Count,
    _In_ ULONG UnitsShift,
    _In_ ULONG FirstBankUnits
    )
{
    ULONG Minimum;
    ULONG Excluded;

    //
    // N distinct forest edges span at least N + 1 vertices. Exclude
    // repeated and foreign probes. At worst all exclusions fall in
    // this window. Standalone callers may have no resolved edges.
    //

    if (Graph->Context && Graph->Context->KeysSubset) {
        Excluded = GraphEndpointCount(Graph) - Graph->DistinctSubsetEdges;
        Count -= GraphMinimum(Count, Excluded);
    }
    Minimum = 1u + (Count >> UnitsShift);
    return FirstBankUnits ? GraphMaximum(2u, Minimum) : Minimum;
}

static
ULONGLONG
GraphMaximumEndpointUnits(
    _In_ PGRAPH Graph,
    _In_ ULONG Count,
    _In_ ULONG TotalUnits,
    _In_ ULONG FirstBankUnits
    )
{
    if (Graph->EndpointSubsetEdges) {
        Count = GraphMinimum(Count, Graph->MaximumDistinctProbes);
    }
    if (FirstBankUnits) {
        return (ULONGLONG)GraphMinimum(Count, FirstBankUnits) +
               GraphMinimum(Count, TotalUnits - FirstBankUnits);
    }
    return GraphMinimum(2ULL * Count, TotalUnits);
}

static
ULONGLONG
GraphMinimumConcentration(
    _In_ ULONGLONG Reads,
    _In_ ULONG Lines
    )
{
    ULONGLONG Quotient;

    //
    // Distribute integer hits as evenly as possible. The remainder
    // contributes (q + 1)^2 - q^2 extra for each of its lines.
    //

    Quotient = Reads / Lines;
    return Quotient * Quotient * Lines +
           (Reads % Lines) * (2 * Quotient + 1);
}

static
BOOLEAN
GraphBreaksWindowTies(
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type
    )
{
    return (Type == BestCoverageTypeLowestWindowedEndpointPagesId ||
            Type == BestCoverageTypeLowestSimulatedDtlbMissesId);
}

static
BOOLEAN
HasReachedOptimalEndpointCoverageBound(
    _In_ PGRAPH BestGraph,
    _In_ ULONG FallbackTotalLines,
    _In_ BOOLEAN UseAssigned16Pairs,
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType,
    _In_ ULONGLONG BestCoverageValue,
    _In_ DOUBLE BestCoverageValueAsDouble
    )
/*++

Routine Description:

    Determines whether BestCoverageValue or BestCoverageValueAsDouble has
    reached a tight proven optimum across all endpoint-locality coverage
    predicates (IDs 63..78), including constant one-line and two-line
    disjoint-bank tables, integer used/empty/same-line bounds, per-window
    [MinWindowLines, MaxWindowLines] bounds for WindowedEndpointCacheLines,
    and the zero-penalty ceiling for HighestHardwareLocalityScore.

Arguments:

    BestGraph - Supplies a pointer to the current winning graph instance.

    FallbackTotalLines - Supplies the solver coverage struct's
        TotalNumberOfCacheLines.

    UseAssigned16Pairs - Supplies TRUE when BestGraph uses 16-bit Vertex16Pairs.

    CoverageType - Supplies the active best coverage predicate ID.

    BestCoverageValue - Supplies the active best graph's integer predicate
        value.

    BestCoverageValueAsDouble - Supplies the active best graph's floating-point
        predicate value.

Return Value:

    TRUE if no candidate graph can improve upon the active best graph's
    endpoint-locality score; FALSE otherwise.

--*/
{
    ULONG NumberOfKeys;
    ULONG EmittedElementShift;
    ULONG TotalEndpointLines;
    ULONG LineShift;
    ULONG FirstBank;
    ULONG WindowSize;
    ULONG MinEndpointUsedLines;
    ULONGLONG MaxEndpointUsedLines;
    ULONG MinWindowLines;
    ULONGLONG MaxWindowLines;
    ULONGLONG MaxSameLineCount;
    DOUBLE MaxHardwareScore;

    if (!DoesBestCoverageTypeRequireHostVertexPairs(CoverageType)) {
        return FALSE;
    }

    GetGraphEmittedEndpointLineGeometry(
        BestGraph,
        FallbackTotalLines,
        UseAssigned16Pairs,
        &EmittedElementShift,
        &TotalEndpointLines
    );

    NumberOfKeys = GraphEndpointCount(BestGraph);
    LineShift = CACHE_LINE_SHIFT - EmittedElementShift;
    FirstBank = GraphDisjointBankUnits(BestGraph, LineShift);
    if (TotalEndpointLines <= 1u || !NumberOfKeys ||
        (TotalEndpointLines == 2u && FirstBank == 1u)) {
        return TRUE;
    }

    if (CoverageType == BestCoverageTypeHighestEndpointReadConcentrationId) {
        return BestCoverageValue >=
               (FirstBank ? 2ULL : 4ULL) * NumberOfKeys * NumberOfKeys;
    }
    if (CoverageType == BestCoverageTypeLowestEndpointReadConcentrationId) {
        ULONGLONG Minimum;

        Minimum = FirstBank ?
            GraphMinimumConcentration(NumberOfKeys, FirstBank) +
            GraphMinimumConcentration(NumberOfKeys,
                                       TotalEndpointLines - FirstBank) :
            GraphMinimumConcentration(2ULL * NumberOfKeys, TotalEndpointLines);
        return BestCoverageValue <= Minimum;
    }

    WindowSize = GraphMinimum(NumberOfKeys, PH_ENDPOINT_WINDOW_MAX_KEYS);
    MinWindowLines = GraphMinimumEndpointUnits(BestGraph,
                                               WindowSize,
                                               LineShift,
                                               FirstBank);
    if (CoverageType == BestCoverageTypeLowestWindowedEndpointPagesId ||
        CoverageType == BestCoverageTypeHighestWindowedEndpointPagesId ||
        CoverageType == BestCoverageTypeLowestSimulatedDtlbMissesId ||
        CoverageType == BestCoverageTypeHighestSimulatedDtlbMissesId) {
        ULONG PageShift;
        ULONG TotalPages;
        DOUBLE WindowMean;

        PageShift = GraphEndpointPageShift(BestGraph);
        TotalPages = GraphEndpointUnits(TotalEndpointLines, PageShift);
        PageShift -= EmittedElementShift;
        FirstBank = GraphDisjointBankUnits(BestGraph, PageShift);
        WindowMean = (UseAssigned16Pairs ?
            BestGraph->Assigned16MemoryCoverage.WindowedEndpointCacheLines :
            BestGraph->AssignedMemoryCoverage.WindowedEndpointCacheLines);

        if (CoverageType == BestCoverageTypeLowestWindowedEndpointPagesId) {
            return (WindowMean <= MinWindowLines &&
                    BestCoverageValueAsDouble <=
                        GraphMinimumEndpointUnits(BestGraph,
                                                  WindowSize,
                                                  PageShift,
                                                  FirstBank));
        }
        if (CoverageType == BestCoverageTypeHighestWindowedEndpointPagesId) {
            return BestCoverageValueAsDouble >=
                   (DOUBLE)GraphMaximumEndpointUnits(BestGraph,
                                                       WindowSize,
                                                       TotalPages,
                                                       FirstBank);
        }
        //
        // A small probe stream can fit even when the table does not.
        //

        if (GraphMaximumEndpointUnits(BestGraph,
                                      NumberOfKeys,
                                      TotalPages,
                                      FirstBank) <=
            GraphDtlbEntries(BestGraph)) {
            return TRUE;
        }
        if (CoverageType == BestCoverageTypeLowestSimulatedDtlbMissesId) {
            return (BestCoverageValue == 0 && WindowMean <= MinWindowLines);
        }
        return BestCoverageValue >= 2ULL * NumberOfKeys;
    }

    MinEndpointUsedLines = GraphMinimumEndpointUnits(BestGraph,
                                                     NumberOfKeys,
                                                     LineShift,
                                                     FirstBank);
    MaxEndpointUsedLines = GraphMaximumEndpointUnits(BestGraph,
                                                     NumberOfKeys,
                                                     TotalEndpointLines,
                                                     FirstBank);
    MaxSameLineCount = FirstBank ? 0 : NumberOfKeys;

    if (DoesBestCoverageTypeUseDouble(CoverageType)) {
        MaxWindowLines = GraphMaximumEndpointUnits(BestGraph,
                                                   WindowSize,
                                                   TotalEndpointLines,
                                                   FirstBank);

        if (CoverageType ==
            BestCoverageTypeLowestWindowedEndpointCacheLinesId) {
            return (BestCoverageValueAsDouble <= (DOUBLE)MinWindowLines);
        }

        if (CoverageType ==
            BestCoverageTypeHighestWindowedEndpointCacheLinesId) {
            return (BestCoverageValueAsDouble >= (DOUBLE)MaxWindowLines);
        }

        if (CoverageType == BestCoverageTypeHighestHardwareLocalityScoreId) {
            MaxHardwareScore = (
                (PH_ENDPOINT_SCORE_SAME_LINE_WEIGHT *
                 (DOUBLE)MaxSameLineCount) +
                (PH_ENDPOINT_SCORE_WINDOW_REUSE_WEIGHT *
                 ((DOUBLE)(2ULL * (ULONGLONG)WindowSize) -
                  (DOUBLE)MinWindowLines)) +
                (PH_ENDPOINT_SCORE_EMPTY_LINE_WEIGHT *
                 (DOUBLE)((ULONGLONG)TotalEndpointLines -
                          MinEndpointUsedLines))
            );
            return (BestCoverageValueAsDouble >= MaxHardwareScore);
        }

        return FALSE;
    }

    if (CoverageType ==
        BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId) {
        return (BestCoverageValue <= MinEndpointUsedLines);
    }

    if (CoverageType ==
        BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId) {
        return (
            TotalEndpointLines > 0 &&
            BestCoverageValue >= MaxEndpointUsedLines
        );
    }

    if (CoverageType ==
        BestCoverageTypeHighestNumberOfEndpointEmptyCacheLinesId) {
        return (
            BestCoverageValue >=
            ((ULONGLONG)TotalEndpointLines - MinEndpointUsedLines)
        );
    }

    if (CoverageType ==
        BestCoverageTypeLowestNumberOfEndpointEmptyCacheLinesId) {
        return (
            BestCoverageValue <=
            ((ULONGLONG)TotalEndpointLines - MaxEndpointUsedLines)
        );
    }

    if (CoverageType ==
        BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId)
    {
        return (BestCoverageValue >= MaxSameLineCount);
    }

    if (CoverageType ==
        BestCoverageTypeLowestNumberOfKeysWithVerticesMappingToSameCacheLineId)
    {
        return (BestCoverageValue == 0ULL);
    }

    return FALSE;
}

FORCEINLINE
USHORT
GraphNextLineEpoch(
    _Inout_ PULONG LastEpoch,
    _Inout_updates_(TotalLines) PUSHORT LineEpochs,
    _In_ ULONG TotalLines
    )
{
    if (*LastEpoch == 0 || *LastEpoch >= 0xffffu) {

        //
        // An odd line count places the stamps on a four-byte boundary.
        //

        memset(LineEpochs, 0, (SIZE_T)TotalLines * sizeof(USHORT));
        *LastEpoch = 0;
    }
    (*LastEpoch)++;
    return (USHORT)*LastEpoch;
}

EXTERN_C_END

namespace {

template<typename PairType>
static
VERTEX_PAIR
GraphHashEndpointProbe(
    _In_ PGRAPH Graph,
    _In_ ULONG Index
    )
{
    ULONG Key;
    VERTEX_PAIR Pair;
    PPERFECT_HASH_TABLE Table;

    Table = Graph->Context->Table;
    Key = Graph->Context->KeysSubset->Values[Index];
    if constexpr (sizeof(PairType) == sizeof(VERTEX16_PAIR)) {
        VERTEX16_PAIR Pair16;

        Pair16.AsULong = PhChm01HashPair16(Table,
                                           Key,
                                           &Graph->FirstSeed,
                                           (USHORT)Table->HashMask);
        Pair.Vertex1 = Pair16.Vertex1;
        Pair.Vertex2 = Pair16.Vertex2;
    } else {
        Pair.AsULongLong = PhChm01HashPair32(Table,
                                              Key,
                                              &Graph->FirstSeed,
                                              Table->HashMask);
    }
    return Pair;
}

template<typename PairType>
FORCEINLINE
VERTEX_PAIR
GraphEndpointLines(
    _In_ PGRAPH Graph,
    _In_ ULONG Index,
    _In_ ULONG LineShift,
    _In_ ULONG TotalLines
    )
{
    ULONG EdgeIndex;
    VERTEX_PAIR Lines;

    EdgeIndex = Index;
    if (Graph->Context->KeysSubset) {
        if (!Graph->EndpointSubsetEdges ||
            Graph->EndpointSubsetEdges[Index] == Graph->NumberOfKeys) {
            Lines = GraphHashEndpointProbe<PairType>(Graph, Index);
            goto Shift;
        }
        EdgeIndex = Graph->EndpointSubsetEdges[Index];
    }
    if constexpr (sizeof(PairType) == sizeof(VERTEX16_PAIR)) {
        VERTEX16_PAIR Pair;

        Pair = Graph->Vertex16Pairs[EdgeIndex];
        Lines.Vertex1 = Pair.Vertex1;
        Lines.Vertex2 = Pair.Vertex2;
    } else {
        Lines = Graph->VertexPairs[EdgeIndex];
    }

Shift:
    Lines.Vertex1 >>= LineShift;
    Lines.Vertex2 >>= LineShift;
    if (Lines.Vertex1 >= TotalLines || Lines.Vertex2 >= TotalLines) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    return Lines;
}

FORCEINLINE
ULONG
GraphStampEndpointLines(
    _Inout_ PUSHORT LineEpochs,
    _In_ USHORT Epoch,
    _In_ VERTEX_PAIR Lines
    )
{
    ULONG Count;

    Count = (LineEpochs[Lines.Vertex1] != Epoch);
    LineEpochs[Lines.Vertex1] = Epoch;
    Count += (LineEpochs[Lines.Vertex2] != Epoch);
    LineEpochs[Lines.Vertex2] = Epoch;
    return Count;
}

template<typename PairType, ULONG ElementShift>
static
_Success_(return != FALSE)
BOOLEAN
GraphCalculateWindowedUnits(
    _In_ PGRAPH Graph,
    _In_ ULONG UnitShift,
    _In_ ULONG TotalLines,
    _Inout_ PUSHORT LineEpochs,
    _Inout_ PULONG LastEpoch,
    _In_ DOUBLE BestWindowMean,
    _Out_ PDOUBLE WindowMean
    )
/*++

Routine Description:

    Decode and validate each edge once.  Retain the previous window's
    line indices in a ring for the overlapping half and for the final
    window anchored at the last key.  Return FALSE only for a strict
    loser, including when pruning before the last window.

--*/
{
    ULONG EdgeIndex;
    ULONG NumberOfKeys;
    ULONG TotalUnits;
    ULONG WindowSize;
    ULONG WindowStep;
    ULONG WindowStart;
    ULONG WindowEnd;
    ULONG PreviousEnd;
    ULONG Remaining;
    ULONG WindowCount;
    ULONG WindowsCompleted;
    ULONG Distinct;
    ULONG Minimum;
    ULONG LineShift;
    USHORT Epoch;
    ULONGLONG Sum;
    ULONGLONG BestSum;
    VERTEX_PAIR Lines;
    VERTEX_PAIR Ring[PH_ENDPOINT_WINDOW_MAX_KEYS];

    C_ASSERT((PH_ENDPOINT_WINDOW_MAX_KEYS &
              (PH_ENDPOINT_WINDOW_MAX_KEYS - 1u)) == 0);

    //
    // PageEpochs use the prefix of LineEpochs. Share the epoch counter
    // and always clear the entire array on wrap, even in a page pass.
    //

    NumberOfKeys = GraphEndpointCount(Graph);
    TotalUnits = GraphEndpointUnits(TotalLines, UnitShift);
    LineShift = UnitShift - ElementShift;
    WindowSize = GraphMinimum(NumberOfKeys, PH_ENDPOINT_WINDOW_MAX_KEYS);
    WindowStep = GraphMaximum(1u, WindowSize >> 1);
    Remaining = NumberOfKeys - WindowSize;
    WindowCount = 1u + (Remaining / WindowStep) +
                  ((Remaining % WindowStep) != 0);
    Minimum = 0;
    BestSum = 0;
    if (BestWindowMean > 0.0) {

        //
        // At most 2^25 windows of at most 512 lines.  Multiplying the
        // published double mean by the same window count recovers the
        // integer sum with error far below half a line.
        //

        BestSum = (ULONGLONG)(BestWindowMean * (DOUBLE)WindowCount + 0.5);
        Minimum = GraphMinimumEndpointUnits(
            Graph,
            WindowSize,
            LineShift,
            GraphDisjointBankUnits(Graph, LineShift)
        );
    }

    Sum = 0;
    WindowStart = 0;
    PreviousEnd = 0;
    for (WindowsCompleted = 1; ; WindowsCompleted++) {
        Epoch = GraphNextLineEpoch(LastEpoch, LineEpochs, TotalLines);
        Distinct = 0;
        WindowEnd = WindowStart + WindowSize;

        for (EdgeIndex = WindowStart; EdgeIndex < PreviousEnd; EdgeIndex++) {
            Lines = Ring[EdgeIndex & (PH_ENDPOINT_WINDOW_MAX_KEYS - 1u)];
            Distinct += GraphStampEndpointLines(LineEpochs, Epoch, Lines);
        }
        for (EdgeIndex = PreviousEnd; EdgeIndex < WindowEnd; EdgeIndex++) {
            Lines = GraphEndpointLines<PairType>(
                Graph,
                EdgeIndex,
                LineShift,
                TotalUnits
            );
            Ring[EdgeIndex & (PH_ENDPOINT_WINDOW_MAX_KEYS - 1u)] = Lines;
            Distinct += GraphStampEndpointLines(LineEpochs, Epoch, Lines);
        }

        Sum += Distinct;
        if (BestSum &&
            Sum + (ULONGLONG)(WindowCount - WindowsCompleted) * Minimum >
                BestSum &&
            !StopSolving(Graph->Context) && !EventEnabledGraphFoundEvent()) {
            return FALSE;
        }
        if (WindowEnd == NumberOfKeys) {
            break;
        }
        PreviousEnd = WindowEnd;
        WindowStart += GraphMinimum(WindowStep, NumberOfKeys - WindowEnd);
    }

    ASSERT(WindowsCompleted == WindowCount);
    *WindowMean = (DOUBLE)Sum / (DOUBLE)WindowCount;
    return TRUE;
}

//
// Circular MRU list. A page's slot is a hint validated by the tag,
// so evictions never need to invalidate the old page's slot. The
// entire list fits in 1536 bytes even at the maximum capacity.
//

typedef struct _ENDPOINT_DTLB {
    ULONG Tags[MAX_BEST_COVERAGE_DTLB_ENTRIES];
    BYTE Next[MAX_BEST_COVERAGE_DTLB_ENTRIES];
    BYTE Previous[MAX_BEST_COVERAGE_DTLB_ENTRIES];
    ULONG Used;
    ULONG Head;
} ENDPOINT_DTLB, *PENDPOINT_DTLB;

FORCEINLINE
ULONG
GraphTouchEndpointPage(
    _Inout_ PENDPOINT_DTLB Dtlb,
    _Inout_ PBYTE Slots,
    _In_ ULONG Capacity,
    _In_ ULONG Page
    )
{
    ULONG Slot;
    ULONG Next;
    ULONG Previous;
    ULONG Head;
    ULONG Tail;
    ULONG Miss;

    Head = Dtlb->Head;
    Slot = Slots[Page];
    Miss = (Slot >= Dtlb->Used || Dtlb->Tags[Slot] != Page);
    if (Miss) {
        if (Dtlb->Used == Capacity) {
            //
            // Promote the recycled tail by rotating the ring.
            //

            Slot = Dtlb->Previous[Head];
            Slots[Page] = (BYTE)Slot;
            Dtlb->Tags[Slot] = Page;
            Dtlb->Head = Slot;
            return 1;
        }

        Slot = Dtlb->Used++;
        Slots[Page] = (BYTE)Slot;
        Dtlb->Tags[Slot] = Page;
        if (!Slot) {
            Dtlb->Next[Slot] = 0;
            Dtlb->Previous[Slot] = 0;
            return 1;
        }
    } else {
        if (Slot == Head) {
            return 0;
        }
        Next = Dtlb->Next[Slot];
        Previous = Dtlb->Previous[Slot];
        Dtlb->Next[Previous] = (BYTE)Next;
        Dtlb->Previous[Next] = (BYTE)Previous;
    }

    Tail = Dtlb->Previous[Head];
    Dtlb->Next[Tail] = (BYTE)Slot;
    Dtlb->Previous[Slot] = (BYTE)Tail;
    Dtlb->Next[Slot] = (BYTE)Head;
    Dtlb->Previous[Head] = (BYTE)Slot;
    Dtlb->Head = Slot;
    return Miss;
}

template<typename PairType, ULONG ElementShift>
static
_Success_(return != FALSE)
BOOLEAN
GraphSimulateEndpointDtlb(
    _In_ PGRAPH Graph,
    _In_ ULONG TotalLines,
    _Inout_ PBYTE Slots,
    _In_ ULONGLONG BestMisses,
    _Out_ PULONGLONG Misses
    )
{
    ULONG Pass;
    ULONG Index;
    ULONG Count;
    ULONG PageShift;
    ULONG TotalPages;
    ULONG Capacity;
    ULONGLONG MissCount = 0;
    ENDPOINT_DTLB Dtlb;
    VERTEX_PAIR Pages;

    PageShift = GraphEndpointPageShift(Graph);
    TotalPages = GraphEndpointUnits(TotalLines, PageShift);
    Capacity = GraphDtlbEntries(Graph);
    Count = GraphEndpointCount(Graph);
    if (TotalPages <= Capacity ||
        GraphMaximumEndpointUnits(
            Graph,
            Count,
            TotalPages,
            GraphDisjointBankUnits(Graph, PageShift - ElementShift)
        ) <= Capacity) {
        *Misses = 0;
        return TRUE;
    }

    //
    // Borrow one byte per page from the line counts before histogram
    // construction. No page-sized clear is needed between candidates.
    //

    Dtlb.Head = 0;
    Dtlb.Used = 0;
    for (Pass = 0; Pass < 2; Pass++) {
        MissCount = 0;
        for (Index = 0; Index < Count; Index++) {
            Pages = GraphEndpointLines<PairType>(
                Graph,
                Index,
                PageShift - ElementShift,
                TotalPages
            );
            //
            // The model defines a stable first-then-second endpoint
            // stream independent of generated instruction order.
            //

            MissCount += GraphTouchEndpointPage(&Dtlb, Slots, Capacity,
                                                Pages.Vertex1);
            MissCount += GraphTouchEndpointPage(&Dtlb, Slots, Capacity,
                                                Pages.Vertex2);
            if (Pass && MissCount > BestMisses &&
                !StopSolving(Graph->Context) &&
                !EventEnabledGraphFoundEvent()) {
                return FALSE;
            }
        }
    }

    *Misses = MissCount;
    return TRUE;
}

//
// Window numbers are zero based. For each endpoint, the windows that
// contain its key form a contiguous interval [First, Limit). The stamp
// records the exclusive upper bound of the last interval for that unit.
// Count only the suffix not covered by the previous occurrence. This
// includes the extra, end-anchored window on a partial final stride.
//

FORCEINLINE
ULONG
GraphCountNewWindows(
    _Inout_ PULONG Stamp,
    _In_ ULONG First,
    _In_ ULONG Limit
    )
{
    ULONG Count;

    Count = Limit - GraphMaximum(First, *Stamp);
    *Stamp = Limit;
    return Count;
}

template<typename PairType, ULONG ElementShift>
static
VOID
GraphScoreShortlistWindows(
    _In_ PGRAPH Graph,
    _In_ ULONG TotalLines,
    _Inout_ PULONG Hits,
    _Out_ PENDPOINT_LOCALITY_SUMMARY Summary
    )
/*++

Routine Description:

    Decode each pair once for both windows and the exact read histogram.
    The table may emit narrower elements than the solver uses.

--*/
{
    ULONG Index;
    ULONG First;
    ULONG Limit;
    ULONG Count;
    ULONG Size;
    ULONG Step;
    ULONG Tail;
    ULONG Last;
    ULONG Shift;
    ULONG PageShift;
    ULONG TotalPages;
    ULONG Line1;
    ULONG Line2;
    ULONG Page1;
    ULONG Page2;
    PULONG Lines;
    PULONG Pages;
    VERTEX_PAIR Pair;
    ULONGLONG LineSum = 0;
    ULONGLONG PageSum = 0;

    Count = GraphEndpointCount(Graph);

    //
    // A short input has only one window. Otherwise the stride is fixed,
    // so neither endpoint requires integer division in the hot loop.
    //

    Size = GraphMinimum(Count, PH_ENDPOINT_WINDOW_MAX_KEYS);
    Step = PH_ENDPOINT_WINDOW_MAX_KEYS >> 1;
    Tail = Count - Size;
    Last = Tail / Step + ((Tail % Step) != 0);
    Shift = CACHE_LINE_SHIFT - ElementShift;
    PageShift = GraphEndpointPageShift(Graph) - CACHE_LINE_SHIFT;
    TotalPages = GraphEndpointUnits(TotalLines, GraphEndpointPageShift(Graph));
    Lines = (PULONG)((PBYTE)Graph->EndpointLocalityScratch +
                     GetEndpointLocalityScratchSizeInBytes(TotalLines));
    Pages = Lines + TotalLines;
    ZeroInline(Lines, ((SIZE_T)TotalLines + TotalPages) * sizeof(ULONG));

    Summary->SameLineCount = 0;
    Summary->SamePageCount = 0;
    Summary->SameLargePageCount = 0;

    for (Index = 0; Index < Count; Index++) {
        First = Index < Size ? 0 : 1 + (Index - Size) / Step;
        Limit = 1 + (Index < Tail ? Index / Step : Last);
        Pair = GraphEndpointLines<PairType>(
            Graph,
            Index,
            Shift,
            TotalLines
        );
        Line1 = Pair.Vertex1;
        Line2 = Pair.Vertex2;
        Page1 = Line1 >> PageShift;
        Page2 = Line2 >> PageShift;

        Hits[Line1]++;
        Hits[Line2]++;
        LineSum += GraphCountNewWindows(&Lines[Line1], First, Limit);
        LineSum += GraphCountNewWindows(&Lines[Line2], First, Limit);
        PageSum += GraphCountNewWindows(&Pages[Page1], First, Limit);
        PageSum += GraphCountNewWindows(&Pages[Page2], First, Limit);

        Summary->SameLineCount += (Line1 == Line2);
        Summary->SamePageCount += (
            (Line1 >> (PAGE_SHIFT - CACHE_LINE_SHIFT)) ==
            (Line2 >> (PAGE_SHIFT - CACHE_LINE_SHIFT))
        );
        Summary->SameLargePageCount += (
            (Line1 >> (LARGE_PAGE_SHIFT - CACHE_LINE_SHIFT)) ==
            (Line2 >> (LARGE_PAGE_SHIFT - CACHE_LINE_SHIFT))
        );
    }

    Summary->WindowedEndpointCacheLines = (DOUBLE)LineSum / (Last + 1);
    Summary->WindowedEndpointPages = (DOUBLE)PageSum / (Last + 1);
}

template<typename PairType, ULONG ElementShift>
static
BOOLEAN
GraphCalculateEndpointLocalityCoverageImpl(
    _In_ PGRAPH Graph,
    _In_ ULONG TotalLines,
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Predicate,
    _Out_ PENDPOINT_LOCALITY_SUMMARY Summary
    )
/*++

Routine Description:

    Evaluates hardware-true cache-line locality metrics directly over the
    solved graph's endpoint pairs (Graph->VertexPairs or Graph->Vertex16Pairs),
    completely independent of Assigned[] values, tree root selection, or
    bipartite +t/-t color shifts.

Arguments:

    Graph - Supplies a pointer to the solved graph instance.

    TotalLines - Supplies the number of cache lines in the emitted table.

    Predicate - Supplies the single candidate predicate or Null for full
        coverage of a materialized graph.

    Summary - Receives the requested endpoint-locality metrics.

Return Value:

    FALSE if the partial window sum proves the candidate strictly worse.

--*/
{
    ULONG EdgeIndex;
    ULONG LineIndex;
    ULONG LineIndex1;
    ULONG LineIndex2;
    ULONG PageIndex1;
    ULONG PageIndex2;
    ULONG LargePageIndex1;
    ULONG LargePageIndex2;
    ULONG SetIndex;
    ULONG NumberOfKeys;
    ULONG SameLineCount;
    ULONG SamePageCount;
    ULONG SameLargePageCount;
    ULONG EndpointUsedLines;
    ULONG ActiveL2Sets;
    ULONG BaseLinesPerSet;
    ULONG ExtraLineSets;
    ULONG LinesInSet;
    ULONG WindowSize;
    ULONG LineShift;
    ULONG LocalEpoch;
    BOOLEAN Tune;
    PULONG LastEpoch;
    PENDPOINT_SCRATCH_STATE State;
    LONGLONG Bits;
    DOUBLE BestWindowMean;
    VERTEX_PAIR Lines;
    USHORT Epoch;
    ULONGLONG BestMisses;
    ULONGLONG Concentration;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type;
    ULONGLONG RequiredScratchBytes;
    DOUBLE TotalAccesses;
    DOUBLE InvTotalLines;
    DOUBLE ExpectedSetAccesses;
    DOUBLE Diff;
    DOUBLE ChiSquare;
    DOUBLE WindowMeanLines;
    DOUBLE ReuseWindow;
    DOUBLE EmptyLines;
    DOUBLE ImbalancePenalty;
    PULONG L2SetAccessCounts;
    PULONG LineHitCounts;
    PUSHORT LineEpochs;

    NumberOfKeys = GraphEndpointCount(Graph);
    Type = Predicate ? Predicate : Graph->Context->BestCoverageType;
    Tune = !Predicate && Graph->Context->BestGraphShortlistCount;
    Summary->WindowedEndpointPages = 0.0;
    Summary->SimulatedDtlbMisses = 0;

    if (NumberOfKeys == 0 || TotalLines == 0) {
        ZeroInline(Summary, sizeof(*Summary));
        return TRUE;
    }

    if (!Graph->VertexPairs) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    LineShift = CACHE_LINE_SHIFT - ElementShift;
    if (Predicate ==
        BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId ||
        Predicate ==
        BestCoverageTypeLowestNumberOfKeysWithVerticesMappingToSameCacheLineId) {

        SameLineCount = 0;
        for (EdgeIndex = 0; EdgeIndex < NumberOfKeys; EdgeIndex++) {
            Lines = GraphEndpointLines<PairType>(
                Graph,
                EdgeIndex,
                LineShift,
                TotalLines
            );
            SameLineCount += (Lines.Vertex1 == Lines.Vertex2);
        }
        Summary->SameLineCount = SameLineCount;
        return TRUE;
    }

    RequiredScratchBytes = GetEndpointLocalityScratchSizeInBytes(TotalLines);
    State = GraphEndpointScratchState(Graph);
    if (!Graph->EndpointLocalityScratch ||
        Graph->EndpointLocalityScratchSizeInBytes < RequiredScratchBytes ||
        (State && Graph->Info->EndpointLocalityScratchSizeInBytes <
                  RequiredScratchBytes)) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    LocalEpoch = 0;
    LastEpoch = (State ? &State->Epoch : &LocalEpoch);
    L2SetAccessCounts = (PULONG)Graph->EndpointLocalityScratch;
    LineHitCounts = L2SetAccessCounts + PH_ENDPOINT_L2_NUM_SETS;
    LineEpochs = (PUSHORT)(LineHitCounts + TotalLines);

    if (Predicate == BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId ||
        Predicate == BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId ||
        Predicate == BestCoverageTypeLowestNumberOfEndpointEmptyCacheLinesId ||
        Predicate == BestCoverageTypeHighestNumberOfEndpointEmptyCacheLinesId) {

        Epoch = GraphNextLineEpoch(LastEpoch, LineEpochs, TotalLines);
        EndpointUsedLines = 0;
        for (EdgeIndex = 0; EdgeIndex < NumberOfKeys; EdgeIndex++) {
            Lines = GraphEndpointLines<PairType>(
                Graph,
                EdgeIndex,
                LineShift,
                TotalLines
            );
            EndpointUsedLines += GraphStampEndpointLines(LineEpochs,
                                                        Epoch,
                                                        Lines);
        }
        Summary->EndpointUsedLines = EndpointUsedLines;
        Summary->EndpointEmptyLines = TotalLines - EndpointUsedLines;
        return TRUE;
    }

    if (Predicate == BestCoverageTypeLowestEndpointReadConcentrationId ||
        Predicate == BestCoverageTypeHighestEndpointReadConcentrationId) {

        //
        // Each access increments the sum of squares by 2 * old + 1.
        // Count both reads even when the two addresses share a line.
        //

        ZeroInline(LineHitCounts, (SIZE_T)TotalLines * sizeof(ULONG));
        Concentration = 0;
        for (EdgeIndex = 0; EdgeIndex < NumberOfKeys; EdgeIndex++) {
            Lines = GraphEndpointLines<PairType>(
                Graph,
                EdgeIndex,
                LineShift,
                TotalLines
            );
            Concentration += 2ULL * LineHitCounts[Lines.Vertex1]++ + 1;
            Concentration += 2ULL * LineHitCounts[Lines.Vertex2]++ + 1;
        }
        Summary->EndpointReadConcentration = Concentration;
        return TRUE;
    }

    if (State && State->StagedWindowPages > 0.0) {
        Summary->WindowedEndpointPages = State->StagedWindowPages;
    } else if (!Tune &&
               (Type == BestCoverageTypeLowestWindowedEndpointPagesId ||
                Type == BestCoverageTypeHighestWindowedEndpointPagesId)) {
        BestWindowMean = 0.0;
        if (Predicate == BestCoverageTypeLowestWindowedEndpointPagesId &&
            GraphReadBestValue(Graph, &Bits)) {
            GraphCopyShadowBits(&BestWindowMean, &Bits);
        }
        if (!GraphCalculateWindowedUnits<PairType, ElementShift>(
            Graph,
            GraphEndpointPageShift(Graph),
            TotalLines,
            LineEpochs,
            LastEpoch,
            BestWindowMean,
            &Summary->WindowedEndpointPages
        )) {
            return FALSE;
        }
        if (Predicate == BestCoverageTypeHighestWindowedEndpointPagesId) {
            return TRUE;
        }
    }

    if (State && State->StagedMissesPlusOne) {
        Summary->SimulatedDtlbMisses = State->StagedMissesPlusOne - 1;
    } else if ((Tune && Graph->Context->BestGraphShortlistCount ==
                        MAX_BEST_GRAPH_SHORTLIST) ||
               Type == BestCoverageTypeLowestSimulatedDtlbMissesId ||
               Type == BestCoverageTypeHighestSimulatedDtlbMissesId) {
        BestMisses = ~0ULL;
        if (Predicate == BestCoverageTypeLowestSimulatedDtlbMissesId &&
            GraphReadBestValue(Graph, &Bits)) {
            BestMisses = (ULONGLONG)Bits;
        }
        if (!GraphSimulateEndpointDtlb<PairType, ElementShift>(
            Graph,
            TotalLines,
            (PBYTE)LineHitCounts,
            BestMisses,
            &Summary->SimulatedDtlbMisses
        )) {
            return FALSE;
        }
        if (Predicate == BestCoverageTypeHighestSimulatedDtlbMissesId) {
            return TRUE;
        }
    }

    if (Predicate == BestCoverageTypeLowestWindowedEndpointCacheLinesId ||
        Predicate == BestCoverageTypeHighestWindowedEndpointCacheLinesId ||
        GraphBreaksWindowTies(Predicate)) {
        BestWindowMean = 0.0;
        if (Predicate == BestCoverageTypeLowestWindowedEndpointCacheLinesId &&
            GraphReadBestValue(Graph, &Bits)) {
            GraphCopyShadowBits(&BestWindowMean, &Bits);
        }
        return GraphCalculateWindowedUnits<PairType, ElementShift>(
            Graph,
            CACHE_LINE_SHIFT,
            TotalLines,
            LineEpochs,
            LastEpoch,
            BestWindowMean,
            &Summary->WindowedEndpointCacheLines
        );
    }

    //
    // Hardware score and winner summaries need both passes.  Leave the
    // stamps intact even when refreshing the hit and L2 set counts.
    //

    ZeroInline(L2SetAccessCounts,
               (PH_ENDPOINT_L2_NUM_SETS + (SIZE_T)TotalLines) * sizeof(ULONG));

    if (Tune) {
        GraphScoreShortlistWindows<PairType, ElementShift>(
            Graph,
            TotalLines,
            LineHitCounts,
            Summary
        );
        SameLineCount = Summary->SameLineCount;
        SamePageCount = Summary->SamePageCount;
        SameLargePageCount = Summary->SameLargePageCount;
        goto HistogramReady;
    }

    SameLineCount = 0;
    SamePageCount = 0;
    SameLargePageCount = 0;

    for (EdgeIndex = 0; EdgeIndex < NumberOfKeys; EdgeIndex++) {
        Lines = GraphEndpointLines<PairType>(
            Graph,
            EdgeIndex,
            LineShift,
            TotalLines
        );
        LineIndex1 = Lines.Vertex1;
        LineIndex2 = Lines.Vertex2;
        LineHitCounts[LineIndex1]++;
        LineHitCounts[LineIndex2]++;

        PageIndex1 = LineIndex1 >> (PAGE_SHIFT - CACHE_LINE_SHIFT);
        PageIndex2 = LineIndex2 >> (PAGE_SHIFT - CACHE_LINE_SHIFT);
        LargePageIndex1 = LineIndex1 >> (LARGE_PAGE_SHIFT - CACHE_LINE_SHIFT);
        LargePageIndex2 = LineIndex2 >> (LARGE_PAGE_SHIFT - CACHE_LINE_SHIFT);

        if (LargePageIndex1 == LargePageIndex2) {
            SameLargePageCount++;
            if (PageIndex1 == PageIndex2) {
                SamePageCount++;
                if (LineIndex1 == LineIndex2) {
                    SameLineCount++;
                }
            }
        }
    }

HistogramReady:
    Concentration = 0;
    EndpointUsedLines = 0;
    for (LineIndex = 0; LineIndex < TotalLines; LineIndex++) {
        if (LineHitCounts[LineIndex] > 0) {
            EndpointUsedLines++;
            Concentration += (ULONGLONG)LineHitCounts[LineIndex] *
                             LineHitCounts[LineIndex];
            L2SetAccessCounts[LineIndex & (PH_ENDPOINT_L2_NUM_SETS - 1u)] +=
                LineHitCounts[LineIndex];
        }
    }

    ActiveL2Sets = (TotalLines < PH_ENDPOINT_L2_NUM_SETS)
        ? TotalLines
        : PH_ENDPOINT_L2_NUM_SETS;
    BaseLinesPerSet = TotalLines / PH_ENDPOINT_L2_NUM_SETS;
    ExtraLineSets = TotalLines % PH_ENDPOINT_L2_NUM_SETS;
    TotalAccesses = (DOUBLE)(2ULL * (ULONGLONG)NumberOfKeys);
    InvTotalLines = 1.0 / (DOUBLE)TotalLines;
    ChiSquare = 0.0;
    if (TotalAccesses > 0.0 && ActiveL2Sets > 0) {
        for (SetIndex = 0; SetIndex < ActiveL2Sets; SetIndex++) {
            LinesInSet = BaseLinesPerSet +
                         ((SetIndex < ExtraLineSets) ? 1u : 0u);
            ExpectedSetAccesses = (
                TotalAccesses * (DOUBLE)LinesInSet * InvTotalLines
            );
            Diff = (DOUBLE)L2SetAccessCounts[SetIndex] - ExpectedSetAccesses;
            ChiSquare += (Diff * Diff) / ExpectedSetAccesses;
        }
        ChiSquare /= (DOUBLE)ActiveL2Sets;
    }

    WindowSize = (NumberOfKeys < PH_ENDPOINT_WINDOW_MAX_KEYS)
        ? NumberOfKeys
        : PH_ENDPOINT_WINDOW_MAX_KEYS;
    if (Tune) {
        WindowMeanLines = Summary->WindowedEndpointCacheLines;
    } else if (State && State->StagedWindowMean > 0.0) {
        WindowMeanLines = State->StagedWindowMean;
    } else {
        GraphCalculateWindowedUnits<PairType, ElementShift>(
            Graph,
            CACHE_LINE_SHIFT,
            TotalLines,
            LineEpochs,
            LastEpoch,
            0.0,
            &WindowMeanLines
        );
    }

    ReuseWindow = (DOUBLE)(2u * WindowSize) - WindowMeanLines;
    EmptyLines = (DOUBLE)(TotalLines - EndpointUsedLines);
    ImbalancePenalty = (ChiSquare > PH_ENDPOINT_L2_CHISQ_THRESHOLD)
        ? (PH_ENDPOINT_L2_CHISQ_PENALTY_WEIGHT *
           (ChiSquare - PH_ENDPOINT_L2_CHISQ_THRESHOLD))
        : 0.0;

    Summary->EndpointReadConcentration = Concentration;
    Summary->SameLargePageCount = SameLargePageCount;
    Summary->SamePageCount = SamePageCount;
    Summary->SameLineCount = SameLineCount;
    Summary->EndpointUsedLines = EndpointUsedLines;
    Summary->EndpointEmptyLines = TotalLines - EndpointUsedLines;
    Summary->WindowedEndpointCacheLines = WindowMeanLines;
    Summary->HardwareLocalityScore = (
        (PH_ENDPOINT_SCORE_SAME_LINE_WEIGHT * (DOUBLE)SameLineCount) +
        (PH_ENDPOINT_SCORE_WINDOW_REUSE_WEIGHT * ReuseWindow) +
        (PH_ENDPOINT_SCORE_EMPTY_LINE_WEIGHT * EmptyLines) -
        ImbalancePenalty
    );
    return TRUE;
}

//
// A 32-bit solver can emit 16-bit assignments. Select pair storage and
// byte stride independently, before any of the endpoint walks.
//

static
BOOLEAN
GraphCalculateEndpointLocalityCoverageCore(
    _In_ PGRAPH Graph,
    _In_ ULONG FallbackTotalLines,
    _In_ BOOLEAN UseAssigned16Pairs,
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Predicate,
    _Out_ PENDPOINT_LOCALITY_SUMMARY Summary
    )
{
    ULONG ElementShift;
    ULONG TotalLines;

    GetGraphEmittedEndpointLineGeometry(
        Graph,
        FallbackTotalLines,
        UseAssigned16Pairs,
        &ElementShift,
        &TotalLines
    );

    if (UseAssigned16Pairs) {
        return GraphCalculateEndpointLocalityCoverageImpl<VERTEX16_PAIR,
                                                          ASSIGNED16_SHIFT>(
            Graph, TotalLines, Predicate, Summary);
    }
    if (ElementShift == ASSIGNED16_SHIFT) {
        return GraphCalculateEndpointLocalityCoverageImpl<VERTEX_PAIR,
                                                          ASSIGNED16_SHIFT>(
            Graph, TotalLines, Predicate, Summary);
    }
    return GraphCalculateEndpointLocalityCoverageImpl<VERTEX_PAIR,
                                                      ASSIGNED_SHIFT>(
        Graph, TotalLines, Predicate, Summary);
}

}

EXTERN_C_BEGIN

BOOLEAN
GraphScoreEndpointCandidate(
    _Inout_ PGRAPH Graph,
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type
    )
/*++

Routine Description:

    Stage the selected field without dirtying the histograms.  Hardware
    scoring already computes the full line summary, so retain it for
    the assignment pass if this candidate wins.

--*/
{
    ULONG TotalLines;
    BOOLEAN Use16;
    ENDPOINT_LOCALITY_SUMMARY Summary;

    Use16 = IsUsingAssigned16(Graph);
    TotalLines = (Use16 ?
                  Graph->Assigned16MemoryCoverage.TotalNumberOfCacheLines :
                  Graph->AssignedMemoryCoverage.TotalNumberOfCacheLines);

    if (!GraphCalculateEndpointLocalityCoverageCore(Graph,
                                                    TotalLines,
                                                    Use16,
                                                    Type,
                                                    &Summary)) {
        return FALSE;
    }

#define SET_FIELD(Name, Value)                          \
    if (Use16) {                                        \
        Graph->Assigned16MemoryCoverage.Name = (Value); \
    } else {                                            \
        Graph->AssignedMemoryCoverage.Name = (Value);   \
    }

    switch ((ULONG)Type) {
        case BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId:
        case BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId:
            SET_FIELD(NumberOfEndpointUsedCacheLines,
                      Summary.EndpointUsedLines);
            break;
        case BestCoverageTypeLowestNumberOfEndpointEmptyCacheLinesId:
        case BestCoverageTypeHighestNumberOfEndpointEmptyCacheLinesId:
            SET_FIELD(NumberOfEndpointEmptyCacheLines,
                      Summary.EndpointEmptyLines);
            break;
        case BestCoverageTypeHighestEndpointReadConcentrationId:
        case BestCoverageTypeLowestEndpointReadConcentrationId:
            SET_FIELD(EndpointReadConcentration,
                      Summary.EndpointReadConcentration);
            break;
        case BestCoverageTypeLowestWindowedEndpointPagesId:
        case BestCoverageTypeHighestWindowedEndpointPagesId:
            SET_FIELD(WindowedEndpointPages, Summary.WindowedEndpointPages);
            if (GraphBreaksWindowTies(Type)) {
                SET_FIELD(WindowedEndpointCacheLines,
                          Summary.WindowedEndpointCacheLines);
            }
            break;
        case BestCoverageTypeLowestSimulatedDtlbMissesId:
        case BestCoverageTypeHighestSimulatedDtlbMissesId:
            SET_FIELD(SimulatedDtlbMisses, Summary.SimulatedDtlbMisses);
            if (GraphBreaksWindowTies(Type)) {
                SET_FIELD(WindowedEndpointCacheLines,
                          Summary.WindowedEndpointCacheLines);
            }
            break;
        case BestCoverageTypeLowestWindowedEndpointCacheLinesId:
        case BestCoverageTypeHighestWindowedEndpointCacheLinesId:
            SET_FIELD(WindowedEndpointCacheLines,
                      Summary.WindowedEndpointCacheLines);
            break;
        case BestCoverageTypeNullId:
        case BestCoverageTypeHighestHardwareLocalityScoreId:
        case BestCoverageTypeLowestHardwareLocalityScoreId:
            SET_FIELD(WindowedEndpointPages, Summary.WindowedEndpointPages);
            SET_FIELD(SimulatedDtlbMisses, Summary.SimulatedDtlbMisses);
            SET_FIELD(NumberOfKeysWithVerticesMappingToSameLargePage,
                      Summary.SameLargePageCount);
            SET_FIELD(NumberOfKeysWithVerticesMappingToSamePage,
                      Summary.SamePageCount);
            SET_FIELD(NumberOfKeysWithVerticesMappingToSameCacheLine,
                      Summary.SameLineCount);
            SET_FIELD(NumberOfEndpointUsedCacheLines,
                      Summary.EndpointUsedLines);
            SET_FIELD(NumberOfEndpointEmptyCacheLines,
                      Summary.EndpointEmptyLines);
            SET_FIELD(WindowedEndpointCacheLines,
                      Summary.WindowedEndpointCacheLines);
            SET_FIELD(EndpointReadConcentration,
                      Summary.EndpointReadConcentration);
            SET_FIELD(HardwareLocalityScore, Summary.HardwareLocalityScore);
            break;
        case BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId:
        case BestCoverageTypeLowestNumberOfKeysWithVerticesMappingToSameCacheLineId:
            SET_FIELD(NumberOfKeysWithVerticesMappingToSameCacheLine,
                      Summary.SameLineCount);
            break;
        default:
            PH_RAISE(PH_E_INVALID_BEST_COVERAGE_TYPE_ID);
            break;
    }

#undef SET_FIELD

    return TRUE;
}

VOID
GraphCompleteEndpointPageCoverage(
    _Inout_ PGRAPH Graph
    )
/*++

Routine Description:

    Fill in the missing page metrics once for the final Chm01 winner.
    Keep the extra passes out of candidate scoring and the winner lock.
    The Highest variants request just the metric, without pruning or
    computing the line tie-breaker.

--*/
{
    LONG Count;
    PBEST_GRAPH_INFO Winner;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type;

    if (!Graph->Context || (!Graph->Context->BestGraphShortlistCount &&
                            !ShouldCalculateEndpointLocalityCoverage(Graph))) {
        return;
    }

    Type = Graph->Context->BestCoverageType;
    if (!Graph->Context->BestGraphShortlistCount &&
        Type != BestCoverageTypeLowestWindowedEndpointPagesId &&
        Type != BestCoverageTypeHighestWindowedEndpointPagesId) {
        GraphScoreEndpointCandidate(
            Graph,
            BestCoverageTypeHighestWindowedEndpointPagesId
        );
    }
    if (Graph->Context->BestGraphShortlistCount != MAX_BEST_GRAPH_SHORTLIST &&
        Type != BestCoverageTypeLowestSimulatedDtlbMissesId &&
        Type != BestCoverageTypeHighestSimulatedDtlbMissesId) {
        GraphScoreEndpointCandidate(
            Graph,
            BestCoverageTypeHighestSimulatedDtlbMissesId
        );
    }

    //
    // Preserve the same completed coverage in the final best-graph
    // record. Only the first MAX_BEST_GRAPH_INFO promotions are saved.
    //

    Count = Graph->Context->NewBestGraphCount;
    if (Count > 0 && Count <= MAX_BEST_GRAPH_INFO) {
        Winner = &Graph->Context->BestGraphInfo[Count - 1];
        if (Graph->Context->BestGraphShortlistCount &&
            (ULONGLONG)Winner->Attempt != Graph->Attempt) {
            //
            // The timed winner can differ from the last search promotion.
            // Preserve the primary's original ranking record in that case.
            //

            return;
        }
        if (IsUsingAssigned16(Graph)) {
            CopyCoverage16(&Winner->Coverage16,
                           &Graph->Assigned16MemoryCoverage);
        } else {
            CopyCoverage(&Winner->Coverage, &Graph->AssignedMemoryCoverage);
        }
    }
}

EXTERN_C_END

namespace {

template<typename Traits>
static
VOID
GraphCalculateEndpointLocalityCoverage(
    _In_ PGRAPH Graph,
    _Inout_ typename Traits::Coverage *Coverage
    )
{
    ENDPOINT_LOCALITY_SUMMARY Summary;

    if (!ShouldCalculateEndpointLocalityCoverage(Graph)) {
        return;
    }

    GraphCalculateEndpointLocalityCoverageCore(
        Graph,
        Coverage->TotalNumberOfCacheLines,
        Traits::Is16,
        BestCoverageTypeNullId,
        &Summary
    );

    Coverage->NumberOfKeysWithVerticesMappingToSameLargePage =
        Summary.SameLargePageCount;
    Coverage->NumberOfKeysWithVerticesMappingToSamePage =
        Summary.SamePageCount;
    Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine =
        Summary.SameLineCount;
    Coverage->NumberOfEndpointUsedCacheLines = Summary.EndpointUsedLines;
    Coverage->NumberOfEndpointEmptyCacheLines = Summary.EndpointEmptyLines;
    Coverage->WindowedEndpointCacheLines = Summary.WindowedEndpointCacheLines;
    Coverage->WindowedEndpointPages = Summary.WindowedEndpointPages;
    Coverage->EndpointReadConcentration = Summary.EndpointReadConcentration;
    Coverage->SimulatedDtlbMisses = Summary.SimulatedDtlbMisses;
    Coverage->HardwareLocalityScore = Summary.HardwareLocalityScore;
}

template<typename AssignedType>
FORCEINLINE
BYTE
GraphCountAssignedHalfCacheLine(
    _In_reads_(Limit) const AssignedType *Assigned,
    _In_ ULONG Limit,
    _In_ BOOLEAN UseNeon
    )
{
    ULONG Index;
    BYTE Count = 0;

#ifdef PH_HAS_ARM64_NEON
    if (UseNeon && sizeof(AssignedType) == sizeof(ASSIGNED) &&
        Limit == 8) {
        const uint32_t *Values = (const uint32_t *)Assigned;
        uint32x4_t Low;
        uint32x4_t High;

        //
        // Two vectors cover a full 32-byte sector.  Each zero lane
        // contributes one after shifting its all-ones mask.
        //

        Low = vceqzq_u32(vld1q_u32(Values));
        High = vceqzq_u32(vld1q_u32(Values + 4));
        Low = vshrq_n_u32(Low, 31);
        High = vshrq_n_u32(High, 31);
        return (BYTE)(8u - vaddvq_u32(vaddq_u32(Low, High)));
    }
#else
    UNREFERENCED_PARAMETER(UseNeon);
#endif

    for (Index = 0; Index < Limit; Index++) {
        if (Assigned[Index]) {
            Count++;
        }
    }

    return Count;
}

template<typename Traits>
FORCEINLINE
VOID
GraphCalculateAssignedMemoryCoverageCore(
    _In_ PGRAPH Graph,
    _In_ BOOLEAN UseNeon
    )
/*++

Routine Description:

    Calculate the memory coverage of a solved, assigned graph.  This routine
    walks the entire assigned array (see comments at the start of Graph.h for
    more info about the role of the assigned array) and calculates how many
    cache lines, pages and large pages are empty vs used.  ("Used" means one
    or more assigned values were found.)

Arguments:

    Graph - Supplies a pointer to the graph for which memory coverage of the
        assigned array is to be calculated.

    UseNeon - Selects NEON for each complete 32-byte sector on ARM64.

Return Value:

    None.

--*/
{
    BYTE Count;
    BYTE FirstCount;
    BYTE SecondCount;
    BYTE GpuCacheLineCount;
    USHORT PageCount;
    ULONG LargePageCount;
    ULONG PageIndex;
    ULONG CacheLineIndex;
    ULONG LargePageIndex;
    ULONG NumberOfCacheLines;
    ULONG NumberOfGpuSectors;
    ULONG TotalNumberOfVertices;
    ULONG BaseVertex;
    ULONG SecondBase;
    ULONG FirstLimit;
    ULONG SecondLimit;
    ULONG SecondGpuSectorIndex;
    ULONG PageSizeBytesProcessed;
    ULONG LargePageSizeBytesProcessed;
    BOOLEAN FoundFirst = FALSE;
    BOOLEAN IsLastCacheLine = FALSE;
    BOOLEAN NarrowOutput;
    typename Traits::Coverage *Coverage;
    const typename Traits::Assigned *Assigned;

    ASSERT(IsUsingAssigned16(Graph) == Traits::Is16);

    Coverage = Traits::GetCoverage(Graph);
    Coverage->Attempt = (LONGLONG)Graph->Attempt;
    NumberOfCacheLines = Coverage->TotalNumberOfCacheLines;
    NarrowOutput = (
        !Traits::Is16 &&
        Graph->Context != NULL &&
        Graph->Context->Table != NULL &&
        Graph->Context->Table->State.UsingAssigned16 != FALSE
    );
    TotalNumberOfVertices = Graph->NumberOfVertices ?
        Graph->NumberOfVertices : NumberOfCacheLines * Traits::PerLine;
    NumberOfGpuSectors =
        Coverage->TotalNumberOfGpuSectors
            ? Coverage->TotalNumberOfGpuSectors
            : (NarrowOutput
                   ? ((TotalNumberOfVertices +
                       NUM_ASSIGNED16_PER_GPU_SECTOR - 1) /
                      NUM_ASSIGNED16_PER_GPU_SECTOR)
                   : ((TotalNumberOfVertices +
                       Traits::PerSector - 1) /
                      Traits::PerSector));

    PageIndex = 0;
    LargePageIndex = 0;
    GpuCacheLineCount = 0;
    PageSizeBytesProcessed = 0;
    LargePageSizeBytesProcessed = 0;

    Coverage->SolutionNumber = Graph->SolutionNumber;

    //
    // Enumerate the assigned array in cache-line-sized strides.
    //

    for (CacheLineIndex = 0;
         CacheLineIndex < NumberOfCacheLines;
         CacheLineIndex++) {

        SecondCount = 0;
        IsLastCacheLine = (CacheLineIndex == NumberOfCacheLines - 1);

        //
        // Point at the first element in this cache line and bound element reads
        // strictly by TotalNumberOfVertices so odd-sector tails never read past
        // the end of the vertex array.
        //

        BaseVertex = CacheLineIndex * Traits::PerLine;
        Assigned = Traits::GetAssigned(Graph) + BaseVertex;
        FirstLimit = BaseVertex < TotalNumberOfVertices ?
            GraphMinimum(Traits::PerSector, TotalNumberOfVertices - BaseVertex) :
            0;
        SecondBase = BaseVertex + Traits::PerSector;
        SecondLimit = SecondBase < TotalNumberOfVertices ?
            GraphMinimum(Traits::PerSector, TotalNumberOfVertices - SecondBase) :
            0;

        FirstCount = GraphCountAssignedHalfCacheLine(Assigned,
                                                     FirstLimit,
                                                     UseNeon);
        if (SecondLimit) {
            SecondCount = GraphCountAssignedHalfCacheLine(
                Assigned + Traits::PerSector,
                SecondLimit,
                UseNeon
            );
        }

        Count = (BYTE)(FirstCount + SecondCount);
        Coverage->TotalNumberOfAssigned += Count;

        ASSERT(FirstCount <= Traits::PerSector);
        ASSERT(SecondCount <= Traits::PerSector);
        ASSERT(Count <= Traits::PerLine);
        Coverage->NumberOfAssignedPerCacheLineCounts[Count]++;

        if (NarrowOutput) {
            if (CacheLineIndex < NumberOfGpuSectors) {
                Coverage->NumberOfAssignedPerGpuSectorCounts[Count]++;
                if (!Count) {
                    Coverage->NumberOfEmptyGpuSectors++;
                } else {
                    Coverage->NumberOfUsedGpuSectors++;
                    if (Coverage->MaxAssignedPerGpuSectorCount < Count) {
                        Coverage->MaxAssignedPerGpuSectorCount = Count;
                    }
                }
            }

            GpuCacheLineCount = (BYTE)(GpuCacheLineCount + Count);
            if (((CacheLineIndex & 3) == 3) || IsLastCacheLine) {
                if (!GpuCacheLineCount) {
                    Coverage->NumberOfEmptyGpuCacheLines++;
                } else {
                    Coverage->NumberOfUsedGpuCacheLines++;
                    if (Coverage->MaxAssignedPerGpuCacheLineCount <
                        GpuCacheLineCount) {
                        Coverage->MaxAssignedPerGpuCacheLineCount =
                            GpuCacheLineCount;
                    }
                }
                GpuCacheLineCount = 0;
            }
        } else {
            Coverage->NumberOfAssignedPerGpuSectorCounts[FirstCount]++;
            if (!FirstCount) {
                Coverage->NumberOfEmptyGpuSectors++;
            } else {
                Coverage->NumberOfUsedGpuSectors++;
                if (Coverage->MaxAssignedPerGpuSectorCount < FirstCount) {
                    Coverage->MaxAssignedPerGpuSectorCount = FirstCount;
                }
            }

            SecondGpuSectorIndex = (CacheLineIndex << 1) + 1;
            if (SecondGpuSectorIndex < NumberOfGpuSectors) {
                Coverage->NumberOfAssignedPerGpuSectorCounts[SecondCount]++;
                if (!SecondCount) {
                    Coverage->NumberOfEmptyGpuSectors++;
                } else {
                    Coverage->NumberOfUsedGpuSectors++;
                    if (Coverage->MaxAssignedPerGpuSectorCount < SecondCount) {
                        Coverage->MaxAssignedPerGpuSectorCount = SecondCount;
                    }
                }
            }

            GpuCacheLineCount = (BYTE)(GpuCacheLineCount + Count);
            if (((CacheLineIndex & 1) != 0) || IsLastCacheLine) {
                if (!GpuCacheLineCount) {
                    Coverage->NumberOfEmptyGpuCacheLines++;
                } else {
                    Coverage->NumberOfUsedGpuCacheLines++;
                    if (Coverage->MaxAssignedPerGpuCacheLineCount <
                        GpuCacheLineCount) {
                        Coverage->MaxAssignedPerGpuCacheLineCount =
                            GpuCacheLineCount;
                    }
                }
                GpuCacheLineCount = 0;
            }
        }

        //
        // Increment the empty or used counters depending on whether or not
        // any assigned elements were detected.
        //

        if (!Count) {

            Coverage->NumberOfEmptyCacheLines++;

        } else {

            Coverage->NumberOfUsedCacheLines++;

            if (!FoundFirst) {
                FoundFirst = TRUE;
                Coverage->FirstCacheLineUsed = CacheLineIndex;
                Coverage->FirstPageUsed = PageIndex;
                Coverage->FirstLargePageUsed = LargePageIndex;
                Coverage->LastCacheLineUsed = CacheLineIndex;
                Coverage->LastPageUsed = PageIndex;
                Coverage->LastLargePageUsed = LargePageIndex;
                Coverage->MaxAssignedPerCacheLineCount = Count;
            } else {
                Coverage->LastCacheLineUsed = CacheLineIndex;
                Coverage->LastPageUsed = PageIndex;
                Coverage->LastLargePageUsed = LargePageIndex;
                if (Coverage->MaxAssignedPerCacheLineCount < Count) {
                    Coverage->MaxAssignedPerCacheLineCount = Count;
                }
            }

        }

        //
        // Update histograms based on the count we just observed.
        //

        Coverage->NumberOfAssignedPerCacheLine[CacheLineIndex] = Count;
        Coverage->NumberOfAssignedPerLargePage[LargePageIndex] += Count;
        Coverage->NumberOfAssignedPerPage[PageIndex] += Count;

        PageSizeBytesProcessed += CACHE_LINE_SIZE;
        LargePageSizeBytesProcessed += CACHE_LINE_SIZE;

        //
        // If we've hit a page boundary, or this is the last cache line we'll
        // be processing, finalize counts for this page.  Likewise for large
        // pages.
        //

        if (PageSizeBytesProcessed == PAGE_SIZE || IsLastCacheLine) {

            PageSizeBytesProcessed = 0;
            PageCount = Coverage->NumberOfAssignedPerPage[PageIndex];

            if (PageCount) {
                Coverage->NumberOfUsedPages++;
            } else {
                Coverage->NumberOfEmptyPages++;
            }

            PageIndex++;

            if (LargePageSizeBytesProcessed == LARGE_PAGE_SIZE ||
                IsLastCacheLine) {

                LargePageSizeBytesProcessed = 0;
                LargePageCount =
                    Coverage->NumberOfAssignedPerLargePage[LargePageIndex];

                if (LargePageCount) {
                    Coverage->NumberOfUsedLargePages++;
                } else {
                    Coverage->NumberOfEmptyLargePages++;
                }

                LargePageIndex++;
            }
        }
    }

    //
    // Enumeration of the assigned array complete.  Perform a linear regression
    // against the NumberOfAssignedPerCacheLineCounts array, then score it.
    //

    constexpr auto Regress = Traits::Is16 ?
        LinearRegressionNumberOfAssigned16PerCacheLineCounts :
        LinearRegressionNumberOfAssignedPerCacheLineCounts;
    constexpr auto Score = Traits::Is16 ?
        ScoreNumberOfAssigned16PerCacheLineCounts :
        ScoreNumberOfAssignedPerCacheLineCounts;

    Regress(
        (PULONG)&Coverage->NumberOfAssignedPerCacheLineCounts,
        &Coverage->Slope,
        &Coverage->Intercept,
        &Coverage->CorrelationCoefficient,
        &Coverage->PredictedNumberOfFilledCacheLines
    );

    Score(
        (PULONG)&Coverage->NumberOfAssignedPerCacheLineCounts,
        Coverage->TotalNumberOfAssigned,
        &Coverage->Score,
        &Coverage->Rank
    );

    if (Traits::Is16 || NarrowOutput) {
        ScoreNumberOfAssigned16PerGpuSectorCounts(
            (PULONG)&Coverage->NumberOfAssignedPerGpuSectorCounts,
            Coverage->TotalNumberOfAssigned,
            &Coverage->GpuSectorScore,
            &Coverage->GpuSectorRank
        );
    } else {
        ScoreNumberOfAssignedPerGpuSectorCounts(
            (PULONG)&Coverage->NumberOfAssignedPerGpuSectorCounts,
            Coverage->TotalNumberOfAssigned,
            &Coverage->GpuSectorScore,
            &Coverage->GpuSectorRank
        );
    }

    //
    // Evaluate endpoint-true locality metrics and verify invariants.
    //

    GraphCalculateEndpointLocalityCoverage<Traits>(Graph, Coverage);

    if constexpr (Traits::Is16) {
        VerifyMemoryCoverage16Invariants(Graph, Coverage);
    } else {
        VerifyMemoryCoverageInvariants(Graph, Coverage);
    }

    return;
}

template<typename Traits>
static
VOID
GraphCalculateMemoryCoverageCacheLineCountsImpl(
    _In_ PGRAPH Graph
    )
/*++

Routine Description:

    This routine is intended to be called after a best graph has been found.
    It walks the entire assigned array and calculates cache line occupancy
    counts for each page, and then emits a corresponding ETW event.

    If the relevant ETW event (GraphMemoryCoverageCacheLineCountsEvent())
    hasn't been enabled, this routine returns immediately.

    N.B. The logic used to count assigned array occupancy is identical to the
         logic used in GraphCalculateAssignedMemoryCoverage().  However, that
         routine gets called far more frequently, which would result in orders
         of magnitude more ETW event traffic, i.e., events would be emitted for
         every solved graph, not every best graph.

Arguments:

    Graph - Supplies a pointer to the graph for which cache line counts are
        to be calculated and corresponding ETW events are to be emitted.

Return Value:

    None.

--*/
{
    PRTL Rtl;
    BYTE Count;
    ULONG PageIndex;
    ULONG CacheLineIndex;
    ULONG NumberOfCacheLines;
    ULONG LocalCacheLineIndex;
    ULONG PageSizeBytesProcessed;
    BOOLEAN IsLastCacheLine = FALSE;
    typename Traits::Coverage *Coverage;
    PAGE_CACHE_LINE_COUNT CacheLineCountsPerPage = { 0, };

    ULONG Index;
    const typename Traits::Assigned *Assigned;

    ASSERT(IsUsingAssigned16(Graph) == Traits::Is16);

    if (!EventEnabledGraphMemoryCoverageCacheLineCountsEvent()) {

        //
        // No ETW tracing is active for this event; we're done.
        //

        return;
    }

#ifdef PH_USE_CUDA
    if (IsCuGraph(Graph) && FAILED(GraphCuCopyAssigned(Graph))) {
        return;
    }
#endif

    //
    // Initialize aliases.
    //

    Rtl = Graph->Rtl;
    Coverage = Traits::GetCoverage(Graph);
    NumberOfCacheLines = Coverage->TotalNumberOfCacheLines;

    PageIndex = 0;
    PageSizeBytesProcessed = 0;

    //
    // Enumerate the assigned array in cache-line-sized strides.
    //

    for (CacheLineIndex = 0;
         CacheLineIndex < NumberOfCacheLines;
         CacheLineIndex++) {

        Count = 0;
        LocalCacheLineIndex = CacheLineIndex % NUM_CACHE_LINES_PER_PAGE;
        IsLastCacheLine = (CacheLineIndex == NumberOfCacheLines - 1);

        //
        // Point at the first element in this cache line.
        //

        Assigned = Traits::GetAssigned(Graph) +
                   CacheLineIndex * Traits::PerLine;

        //
        // For each cache line, enumerate over each individual element, and,
        // if it is not NULL, increment the local count.
        //

        for (Index = 0; Index < Traits::PerLine; Index++) {
            if (*Assigned++) {
                Count++;
            }
        }

        ASSERT(Count <= Traits::PerLine);
        CacheLineCountsPerPage[LocalCacheLineIndex] = Count;

        //
        // If we've hit a page boundary, or this is the last cache line we'll
        // be processing, emit the event and reset the counts.
        //

        PageSizeBytesProcessed += CACHE_LINE_SIZE;

        if (PageSizeBytesProcessed == PAGE_SIZE || IsLastCacheLine) {
            PageIndex++;
            PageSizeBytesProcessed = 0;
            EVENT_WRITE_GRAPH_MEMORY_COVERAGE_CACHE_LINE_COUNTS();
            ZeroStruct(CacheLineCountsPerPage);
        }
    }

    return;
}

}

EXTERN_C_BEGIN

_Use_decl_annotations_
VOID
GraphCalculateAssignedMemoryCoverage(
    PGRAPH Graph
    )
{
    GraphCalculateAssignedMemoryCoverageCore<COVERAGE_TRAITS_32>(Graph, FALSE);
}

#ifdef PH_HAS_ARM64_NEON
_Use_decl_annotations_
VOID
GraphCalculateAssignedMemoryCoverage_NEON(
    PGRAPH Graph
    )
{
    GraphCalculateAssignedMemoryCoverageCore<COVERAGE_TRAITS_32>(Graph, TRUE);
}
#endif

_Use_decl_annotations_
VOID
GraphCalculateAssigned16MemoryCoverage(
    PGRAPH Graph
    )
{
    GraphCalculateAssignedMemoryCoverageCore<COVERAGE_TRAITS_16>(Graph, FALSE);
}

_Use_decl_annotations_
VOID
GraphCalculateMemoryCoverageCacheLineCounts(
    PGRAPH Graph
    )
{
    GraphCalculateMemoryCoverageCacheLineCountsImpl<COVERAGE_TRAITS_32>(Graph);
}

_Use_decl_annotations_
VOID
GraphCalculateMemoryCoverage16CacheLineCounts(
    PGRAPH Graph
    )
{
    GraphCalculateMemoryCoverageCacheLineCountsImpl<COVERAGE_TRAITS_16>(Graph);
}

#if defined(_M_X64) || defined(_M_AMD64) || defined(__x86_64__)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,popcnt")))
#endif
_Use_decl_annotations_
VOID
GraphCalculateAssignedMemoryCoverage_AVX2(
    PGRAPH Graph
    )
/*++

Routine Description:

    AVX2 implementation of GraphCalculateAssignedMemoryCoverage().

Arguments:

    Graph - Supplies a pointer to the graph for which memory coverage of the
        assigned array is to be calculated.

Return Value:

    None.

--*/
{
    BYTE Count;
    BYTE FirstCount;
    BYTE SecondCount;
    BYTE GpuCacheLineCount;
    USHORT PageCount;
    ULONG LargePageCount;
    ULONG PageIndex;
    ULONG CacheLineIndex;
    ULONG LargePageIndex;
    ULONG NumberOfCacheLines;
    ULONG NumberOfGpuSectors;
    ULONG TotalNumberOfVertices;
    ULONG BaseVertex;
    ULONG SecondBase;
    ULONG FirstLimit;
    ULONG SecondLimit;
    ULONG TailIndex;
    ULONG SecondGpuSectorIndex;
    ULONG TotalBytesProcessed;
    ULONG PageSizeBytesProcessed;
    ULONG LargePageSizeBytesProcessed;
    BOOLEAN FoundFirst = FALSE;
    BOOLEAN IsLastCacheLine = FALSE;
    BOOLEAN UsingEmittedAssigned16 = FALSE;
    PASSIGNED_CACHE_LINE AssignedCacheLine;
    PASSIGNED_MEMORY_COVERAGE Coverage;

    ULONG Mask;
    PBYTE Assigned;
    PASSIGNED AssignedElements;
    YMMWORD NotZerosYmm;
    YMMWORD AssignedYmm;
    YMMWORD ShiftedYmm;
    const YMMWORD AllZeros = _mm256_set1_epi8(0);

    ASSERT(!IsUsingAssigned16(Graph));

    Coverage = &Graph->AssignedMemoryCoverage;
    Coverage->Attempt = (LONGLONG)Graph->Attempt;
    NumberOfCacheLines = Coverage->TotalNumberOfCacheLines;
    UsingEmittedAssigned16 = (
        Graph->Context != NULL &&
        Graph->Context->Table != NULL &&
        Graph->Context->Table->State.UsingAssigned16 != FALSE
    );
    TotalNumberOfVertices = Graph->NumberOfVertices
                                ? Graph->NumberOfVertices
                                : (NumberOfCacheLines *
                                   NUM_ASSIGNED_PER_CACHE_LINE);
    NumberOfGpuSectors =
        Coverage->TotalNumberOfGpuSectors
            ? Coverage->TotalNumberOfGpuSectors
            : (UsingEmittedAssigned16
                   ? ((TotalNumberOfVertices +
                       NUM_ASSIGNED16_PER_GPU_SECTOR - 1) /
                      NUM_ASSIGNED16_PER_GPU_SECTOR)
                   : ((TotalNumberOfVertices +
                       NUM_ASSIGNED_PER_GPU_SECTOR - 1) /
                      NUM_ASSIGNED_PER_GPU_SECTOR));
    AssignedCacheLine = (PASSIGNED_CACHE_LINE)Graph->Assigned;

    PageIndex = 0;
    LargePageIndex = 0;
    GpuCacheLineCount = 0;
    TotalBytesProcessed = 0;
    PageSizeBytesProcessed = 0;
    LargePageSizeBytesProcessed = 0;

    Coverage->SolutionNumber = Graph->SolutionNumber;

    //
    // Enumerate the assigned array in cache-line-sized strides.
    //

    for (CacheLineIndex = 0;
         CacheLineIndex < NumberOfCacheLines;
         CacheLineIndex++) {

        Count = 0;
        IsLastCacheLine = (CacheLineIndex == NumberOfCacheLines - 1);

        //
        // Load 32 bytes into a YMM register and compare it against a YMM
        // register that is all zeros.  Shift the resulting comparison result
        // right 24 bits, then generate a ULONG mask (we need the shift because
        // we have to use the intrinsic _mm256_movemask_epi8() as there's no
        // _mm256_movemask_epi32()).  The population count of the resulting
        // mask provides us with the number of non-zero ULONG elements within
        // that 32 byte chunk.  Update the counts and then repeat for the
        // second 32 byte chunk.
        //

        //
        // First 32 bytes of the cache line.  Use unsigned equality against
        // AllZeros (8 - popcnt(ZeroLanes)) rather than signed _mm256_cmpgt_epi32
        // so 32-bit Assigned values >= 0x80000000 are counted accurately.
        //

        Assigned = (PBYTE)AssignedCacheLine;
        AssignedElements = (PASSIGNED)Assigned;
        BaseVertex = CacheLineIndex * NUM_ASSIGNED_PER_CACHE_LINE;
        if (BaseVertex + NUM_ASSIGNED_PER_GPU_SECTOR <= TotalNumberOfVertices) {
            AssignedYmm = _mm256_stream_load_si256((PYMMWORD)Assigned);
            NotZerosYmm = _mm256_cmpeq_epi32(AssignedYmm, AllZeros);
            ShiftedYmm = _mm256_srli_epi32(NotZerosYmm, 24);
            Mask = (ULONG)_mm256_movemask_epi8(ShiftedYmm);
            FirstCount = (BYTE)(8 - __popcnt(Mask));
        } else {
            FirstCount = 0;
            FirstLimit = (BaseVertex < TotalNumberOfVertices)
                             ? (TotalNumberOfVertices - BaseVertex)
                             : 0;
            for (TailIndex = 0; TailIndex < FirstLimit; TailIndex++) {
                if (AssignedElements[TailIndex]) {
                    FirstCount++;
                }
            }
        }
        ASSERT(FirstCount >= 0 && FirstCount <= 8);

        //
        // Second 32 bytes of the cache line (only read when in bounds of
        // TotalNumberOfVertices).
        //

        SecondBase = BaseVertex + NUM_ASSIGNED_PER_GPU_SECTOR;
        if (SecondBase + NUM_ASSIGNED_PER_GPU_SECTOR <= TotalNumberOfVertices) {
            Assigned += 32;
            AssignedYmm = _mm256_stream_load_si256((PYMMWORD)Assigned);
            NotZerosYmm = _mm256_cmpeq_epi32(AssignedYmm, AllZeros);
            ShiftedYmm = _mm256_srli_epi32(NotZerosYmm, 24);
            Mask = (ULONG)_mm256_movemask_epi8(ShiftedYmm);
            SecondCount = (BYTE)(8 - __popcnt(Mask));
        } else {
            SecondCount = 0;
            SecondLimit = (SecondBase < TotalNumberOfVertices)
                              ? (TotalNumberOfVertices - SecondBase)
                              : 0;
            for (TailIndex = 0; TailIndex < SecondLimit; TailIndex++) {
                if (AssignedElements[NUM_ASSIGNED_PER_GPU_SECTOR + TailIndex]) {
                    SecondCount++;
                }
            }
        }
        ASSERT(SecondCount >= 0 && SecondCount <= 8);

        Count = (BYTE)(FirstCount + SecondCount);
        Coverage->TotalNumberOfAssigned += Count;

        ASSERT(Count >= 0 && Count <= 16);
        Coverage->NumberOfAssignedPerCacheLineCounts[Count]++;

        if (UsingEmittedAssigned16) {
            if (CacheLineIndex < NumberOfGpuSectors) {
                Coverage->NumberOfAssignedPerGpuSectorCounts[Count]++;
                if (!Count) {
                    Coverage->NumberOfEmptyGpuSectors++;
                } else {
                    Coverage->NumberOfUsedGpuSectors++;
                    if (Coverage->MaxAssignedPerGpuSectorCount < Count) {
                        Coverage->MaxAssignedPerGpuSectorCount = Count;
                    }
                }
            }

            GpuCacheLineCount = (BYTE)(GpuCacheLineCount + Count);
            if (((CacheLineIndex & 3) == 3) || IsLastCacheLine) {
                if (!GpuCacheLineCount) {
                    Coverage->NumberOfEmptyGpuCacheLines++;
                } else {
                    Coverage->NumberOfUsedGpuCacheLines++;
                    if (Coverage->MaxAssignedPerGpuCacheLineCount <
                        GpuCacheLineCount) {
                        Coverage->MaxAssignedPerGpuCacheLineCount =
                            GpuCacheLineCount;
                    }
                }
                GpuCacheLineCount = 0;
            }
        } else {
            Coverage->NumberOfAssignedPerGpuSectorCounts[FirstCount]++;
            if (!FirstCount) {
                Coverage->NumberOfEmptyGpuSectors++;
            } else {
                Coverage->NumberOfUsedGpuSectors++;
                if (Coverage->MaxAssignedPerGpuSectorCount < FirstCount) {
                    Coverage->MaxAssignedPerGpuSectorCount = FirstCount;
                }
            }

            SecondGpuSectorIndex = (CacheLineIndex << 1) + 1;
            if (SecondGpuSectorIndex < NumberOfGpuSectors) {
                Coverage->NumberOfAssignedPerGpuSectorCounts[SecondCount]++;
                if (!SecondCount) {
                    Coverage->NumberOfEmptyGpuSectors++;
                } else {
                    Coverage->NumberOfUsedGpuSectors++;
                    if (Coverage->MaxAssignedPerGpuSectorCount < SecondCount) {
                        Coverage->MaxAssignedPerGpuSectorCount = SecondCount;
                    }
                }
            }

            GpuCacheLineCount = (BYTE)(GpuCacheLineCount + Count);
            if (((CacheLineIndex & 1) != 0) || IsLastCacheLine) {
                if (!GpuCacheLineCount) {
                    Coverage->NumberOfEmptyGpuCacheLines++;
                } else {
                    Coverage->NumberOfUsedGpuCacheLines++;
                    if (Coverage->MaxAssignedPerGpuCacheLineCount <
                        GpuCacheLineCount) {
                        Coverage->MaxAssignedPerGpuCacheLineCount =
                            GpuCacheLineCount;
                    }
                }
                GpuCacheLineCount = 0;
            }
        }

        //
        // Advance the cache line pointer.
        //

        AssignedCacheLine++;

        //
        // Increment the empty or used counters depending on whether or not
        // any assigned elements were detected.
        //

        if (!Count) {

            Coverage->NumberOfEmptyCacheLines++;

        } else {

            Coverage->NumberOfUsedCacheLines++;

            if (!FoundFirst) {
                FoundFirst = TRUE;
                Coverage->FirstCacheLineUsed = CacheLineIndex;
                Coverage->FirstPageUsed = PageIndex;
                Coverage->FirstLargePageUsed = LargePageIndex;
                Coverage->LastCacheLineUsed = CacheLineIndex;
                Coverage->LastPageUsed = PageIndex;
                Coverage->LastLargePageUsed = LargePageIndex;
                Coverage->MaxAssignedPerCacheLineCount = Count;
            } else {
                Coverage->LastCacheLineUsed = CacheLineIndex;
                Coverage->LastPageUsed = PageIndex;
                Coverage->LastLargePageUsed = LargePageIndex;
                if (Coverage->MaxAssignedPerCacheLineCount < Count) {
                    Coverage->MaxAssignedPerCacheLineCount = Count;
                }
            }

        }

        //
        // Update histograms based on the count we just observed.
        //

        Coverage->NumberOfAssignedPerCacheLine[CacheLineIndex] = Count;
        Coverage->NumberOfAssignedPerLargePage[LargePageIndex] += Count;
        Coverage->NumberOfAssignedPerPage[PageIndex] += Count;

        TotalBytesProcessed += CACHE_LINE_SIZE;
        PageSizeBytesProcessed += CACHE_LINE_SIZE;
        LargePageSizeBytesProcessed += CACHE_LINE_SIZE;

        //
        // If we've hit a page boundary, or this is the last cache line we'll
        // be processing, finalize counts for this page.  Likewise for large
        // pages.
        //

        if (PageSizeBytesProcessed == PAGE_SIZE || IsLastCacheLine) {

            PageSizeBytesProcessed = 0;
            PageCount = Coverage->NumberOfAssignedPerPage[PageIndex];

            if (PageCount) {
                Coverage->NumberOfUsedPages++;
            } else {
                Coverage->NumberOfEmptyPages++;
            }

            PageIndex++;

            if (LargePageSizeBytesProcessed == LARGE_PAGE_SIZE ||
                IsLastCacheLine) {

                LargePageSizeBytesProcessed = 0;
                LargePageCount =
                    Coverage->NumberOfAssignedPerLargePage[LargePageIndex];

                if (LargePageCount) {
                    Coverage->NumberOfUsedLargePages++;
                } else {
                    Coverage->NumberOfEmptyLargePages++;
                }

                LargePageIndex++;
            }
        }
    }

    //
    // Enumeration of the assigned array complete.  Perform a linear regression
    // against the NumberOfAssignedPerCacheLineCounts array, then score it.
    //

    LinearRegressionNumberOfAssignedPerCacheLineCounts(
        (PULONG)&Coverage->NumberOfAssignedPerCacheLineCounts,
        &Coverage->Slope,
        &Coverage->Intercept,
        &Coverage->CorrelationCoefficient,
        &Coverage->PredictedNumberOfFilledCacheLines
    );

    ScoreNumberOfAssignedPerCacheLineCounts(
        (PULONG)&Coverage->NumberOfAssignedPerCacheLineCounts,
        Coverage->TotalNumberOfAssigned,
        &Coverage->Score,
        &Coverage->Rank
    );

    if (UsingEmittedAssigned16) {
        ScoreNumberOfAssigned16PerGpuSectorCounts(
            (PULONG)&Coverage->NumberOfAssignedPerGpuSectorCounts,
            Coverage->TotalNumberOfAssigned,
            &Coverage->GpuSectorScore,
            &Coverage->GpuSectorRank
        );
    } else {
        ScoreNumberOfAssignedPerGpuSectorCounts(
            (PULONG)&Coverage->NumberOfAssignedPerGpuSectorCounts,
            Coverage->TotalNumberOfAssigned,
            &Coverage->GpuSectorScore,
            &Coverage->GpuSectorRank
        );
    }

    //
    // Evaluate endpoint-true locality metrics and verify invariants.
    //

    GraphCalculateEndpointLocalityCoverage<COVERAGE_TRAITS_32>(Graph, Coverage);

    VerifyMemoryCoverageInvariants(Graph, Coverage);

    return;
}
#else
_Use_decl_annotations_
VOID
GraphCalculateAssignedMemoryCoverage_AVX2(
    PGRAPH Graph
    )
{
#ifdef PH_HAS_ARM64_NEON
    if (GraphHasNeon()) {
        GraphCalculateAssignedMemoryCoverage_NEON(Graph);
        return;
    }
#endif
    GraphCalculateAssignedMemoryCoverage(Graph);
}
#endif

GRAPH_CALCULATE_ASSIGNED_MEMORY_COVERAGE_FOR_KEYS_SUBSET
    GraphCalculateAssignedMemoryCoverageForKeysSubset;

_Use_decl_annotations_
VOID
GraphCalculateAssignedMemoryCoverageForKeysSubset(
    PGRAPH Graph
    )
/*++

Routine Description:

    Calculate the memory coverage of a solved, assigned graph for a subset of
    keys.  This routine enumerates each key (edge) in the subset, recalculates
    the two hash values (vertices), then increments the relevant counts for
    where each vertex resides based on cache line, page and large page.  Then,
    these counts are enumerated and for those where a count greater than zero
    is observed, the coverage's NumberOfUsedPages, NumberOfUsedLargePages and
    NumberOfUsedCacheLines counts are incremented.  A histogram is also kept
    of cache line counts (NumberOfAssignedPerCacheLineCounts).

Arguments:

    Graph - Supplies a pointer to the graph for which memory coverage of the
        assigned array for a subset of keys is to be calculated.

Return Value:

    None.

--*/
{
    KEY Key;
    ULONG Index;
    ULONG Count;
    ULONG GpuLineHits;
    ULONG EffectiveVertices;
    ULONG EffectiveGpuSectors;
    PULONG Value;
    VERTEX Vertex1;
    VERTEX Vertex2;
    ULONG_PTR Offset1;
    ULONG_PTR Offset2;
    ULONG PageIndex1;
    ULONG PageIndex2;
    ULONG LargePageIndex1;
    ULONG LargePageIndex2;
    ULONG CacheLineIndex1;
    ULONG CacheLineIndex2;
    ULONG GpuSectorIndex1;
    ULONG GpuSectorIndex2;
    ULONG GpuCacheLineIndex1;
    ULONG GpuCacheLineIndex2;
    PKEYS_SUBSET Subset;
    ULARGE_INTEGER Hash;
    HRESULT Result = S_OK;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_CONTEXT Context;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PULONG PageCount;
    PASSIGNED_LARGE_PAGE_COUNT LargePageCount;
    PULONG CacheLineCount;
    PULONG GpuSectorCount;

    ASSERT(!IsUsingAssigned16(Graph));

    //
    // Initialize aliases.
    //

    Context = Graph->Context;
    Table = Context->Table;
    Subset = Context->KeysSubset;
    Value = Subset->Values;
    Coverage = &Graph->AssignedMemoryCoverage;
    Coverage->Attempt = (LONGLONG)Graph->Attempt;
    if (Context->BestGraphShortlistCount) {
        //
        // The fused endpoint pass already counted these probes. The
        // legacy subset histogram below accumulates them again.
        //

        Coverage->SolutionNumber = Graph->SolutionNumber;
        Coverage->NumberOfKeysWithVerticesMappingToSameLargePage = 0;
        Coverage->NumberOfKeysWithVerticesMappingToSamePage = 0;
        Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine = 0;
    }

    //
    // Walk the key subset, hash each key, identify the assigned array location,
    // increment the relevant counters.
    //

    for (Index = 0; Index < Subset->NumberOfValues; Index++) {
        Key = *Value++;

        if (Context->BestGraphShortlistCount) {
            VERTEX_PAIR Pair;

            //
            // Reuse the same pairs as the shortlist. Nonmembers can
            // hash to one vertex and still contribute two reads.
            //

            Pair = GraphEndpointLines<VERTEX_PAIR>(
                Graph,
                Index,
                0,
                Graph->NumberOfVertices
            );
            Vertex1 = Pair.Vertex1;
            Vertex2 = Pair.Vertex2;
        } else if (IsValidPerfectHashHashFunctionId(Table->HashFunctionId)) {

            //
            // Subset probes need not be construction keys. The ordinary
            // seeded hash rejects coincident endpoints, but both reads
            // count even when the endpoints coincide.
            //

            Hash.QuadPart = PhChm01HashPair32(Table,
                                              Key,
                                              &Graph->FirstSeed,
                                              Table->HashMask);
            Vertex1 = Hash.LowPart;
            Vertex2 = Hash.HighPart;
        } else {

            //
            // Retain custom hash and mask callbacks without an ID.
            //

            SEEDED_HASH(Key, &Hash.QuadPart);

            //
            // Mask the individual vertices.
            //

            MASK_HASH(Hash.LowPart, &Vertex1);
            MASK_HASH(Hash.HighPart, &Vertex2);
        }

        //
        // Process the first vertex.
        //

        Offset1 = ((ULONG_PTR)Vertex1) << ASSIGNED_SHIFT;

        PageIndex1 = (ULONG)(Offset1 >> PAGE_SHIFT);
        LargePageIndex1 = (ULONG)(Offset1 >> LARGE_PAGE_SHIFT);
        CacheLineIndex1 = (ULONG)(Offset1 >> CACHE_LINE_SHIFT);
        GpuSectorIndex1 = (ULONG)(Offset1 >> GPU_SECTOR_SHIFT);
        GpuCacheLineIndex1 = (ULONG)(Offset1 >> GPU_CACHE_LINE_SHIFT);

        Coverage->SubsetHitsPerPage[PageIndex1]++;
        Coverage->NumberOfAssignedPerLargePage[LargePageIndex1]++;
        Coverage->SubsetHitsPerCacheLine[CacheLineIndex1]++;
        if (Coverage->SubsetHitsPerGpuSector != NULL) {
            Coverage->SubsetHitsPerGpuSector[GpuSectorIndex1]++;
        }

        //
        // Process the second vertex.
        //

        Offset2 = ((ULONG_PTR)Vertex2) << ASSIGNED_SHIFT;

        PageIndex2 = (ULONG)(Offset2 >> PAGE_SHIFT);
        LargePageIndex2 = (ULONG)(Offset2 >> LARGE_PAGE_SHIFT);
        CacheLineIndex2 = (ULONG)(Offset2 >> CACHE_LINE_SHIFT);
        GpuSectorIndex2 = (ULONG)(Offset2 >> GPU_SECTOR_SHIFT);
        GpuCacheLineIndex2 = (ULONG)(Offset2 >> GPU_CACHE_LINE_SHIFT);

        Coverage->SubsetHitsPerPage[PageIndex2]++;
        Coverage->NumberOfAssignedPerLargePage[LargePageIndex2]++;
        Coverage->SubsetHitsPerCacheLine[CacheLineIndex2]++;
        if (Coverage->SubsetHitsPerGpuSector != NULL) {
            Coverage->SubsetHitsPerGpuSector[GpuSectorIndex2]++;
        }

        //
        // Increment relevant counters if the same large page, page, cache line,
        // GPU 128-byte cache line, or GPU 32-byte sector is shared between the
        // vertices.
        //

        if (LargePageIndex1 == LargePageIndex2) {
            Coverage->NumberOfKeysWithVerticesMappingToSameLargePage++;
            if (PageIndex1 == PageIndex2) {
                Coverage->NumberOfKeysWithVerticesMappingToSamePage++;
                if (GpuCacheLineIndex1 == GpuCacheLineIndex2) {
                    Coverage->NumberOfKeysWithVerticesMappingToSameGpuCacheLine
                        += 1;
                    if (CacheLineIndex1 == CacheLineIndex2) {
                        Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine
                            += 1;
                        if (GpuSectorIndex1 == GpuSectorIndex2) {
                            Coverage->
                                NumberOfKeysWithVerticesMappingToSameGpuSector
                                    += 1;
                        }
                    }
                }
            }
        }
    }

    //
    // Sum the counts captured above.
    //

    PageCount = Coverage->SubsetHitsPerPage;
    for (Index = 0; Index < Coverage->TotalNumberOfPages; Index++) {
        Count = *PageCount++;
        if (Count > 0) {
            Coverage->NumberOfUsedPages++;
        }
    }

    LargePageCount = Coverage->NumberOfAssignedPerLargePage;
    for (Index = 0; Index < Coverage->TotalNumberOfLargePages; Index++) {
        Count = *LargePageCount++;
        if (Count > 0) {
            Coverage->NumberOfUsedLargePages++;
        }
    }

    CacheLineCount = Coverage->SubsetHitsPerCacheLine;
    for (Index = 0; Index < Coverage->TotalNumberOfCacheLines; Index++) {
        Count = *CacheLineCount++;
        if (Count > 0) {
            Coverage->NumberOfUsedCacheLines++;
            if (Coverage->MaxAssignedPerCacheLineCount < Count) {
                Coverage->MaxAssignedPerCacheLineCount = Count;
            }
        }
        // The occupancy histogram has one bin per possible number of
        // distinct assigned values. Repeated subset visits can exceed it.
        if (Count < ARRAYSIZE(Coverage->NumberOfAssignedPerCacheLineCounts)) {
            Coverage->NumberOfAssignedPerCacheLineCounts[Count]++;
        }
    }

    for (Index = 0; Index < Coverage->TotalNumberOfCacheLines; Index += 2) {
        GpuLineHits = Coverage->SubsetHitsPerCacheLine[Index];
        if ((Index + 1) < Coverage->TotalNumberOfCacheLines) {
            GpuLineHits += Coverage->SubsetHitsPerCacheLine[Index + 1];
        }
        if (GpuLineHits > 0) {
            Coverage->NumberOfUsedGpuCacheLines++;
            if (Coverage->MaxAssignedPerGpuCacheLineCount < GpuLineHits) {
                Coverage->MaxAssignedPerGpuCacheLineCount = GpuLineHits;
            }
        }
    }

    if (Coverage->SubsetHitsPerGpuSector != NULL) {
        EffectiveVertices = Graph->NumberOfVertices
                                ? Graph->NumberOfVertices
                                : (Coverage->TotalNumberOfCacheLines *
                                   NUM_ASSIGNED_PER_CACHE_LINE);
        EffectiveGpuSectors =
            Coverage->TotalNumberOfGpuSectors
                ? Coverage->TotalNumberOfGpuSectors
                : ((EffectiveVertices + NUM_ASSIGNED_PER_GPU_SECTOR - 1) /
                   NUM_ASSIGNED_PER_GPU_SECTOR);
        GpuSectorCount = Coverage->SubsetHitsPerGpuSector;
        for (Index = 0; Index < EffectiveGpuSectors; Index++) {
            Count = *GpuSectorCount++;
            if (Count > 0) {
                Coverage->NumberOfUsedGpuSectors++;
                if (Coverage->MaxAssignedPerGpuSectorCount < Count) {
                    Coverage->MaxAssignedPerGpuSectorCount = Count;
                }
            }
            if (Count <
                ARRAYSIZE(Coverage->NumberOfAssignedPerGpuSectorCounts)) {
                Coverage->NumberOfAssignedPerGpuSectorCounts[Count]++;
            }
        }
    }

    return;

    //
    // Custom hash and mask callbacks must accept every subset probe.
    //

Error:

    Result = PH_E_UNREACHABLE_CODE;
    PH_ERROR(GraphCalculateAssignedMemoryCoverageForKeysSubset_Error, Result);
    PH_RAISE(Result);

}

//
// Disable optimization for this routine to prevent grouping of the PH_RAISE()
// statements (i.e. such that you can't tell exactly what line triggered the
// exception).
//
// N.B. This would be better addressed by individual error codes for each
//      invariant failure.
//

EXTERN_C_END

namespace {

#pragma optimize("", off)
template<typename Traits>
static
VOID
VerifyMemoryCoverageImpl(
    _In_ PGRAPH Graph,
    _In_ typename Traits::Coverage *Coverage
    )
{

    ASSERT(IsUsingAssigned16(Graph) == Traits::Is16);

    //
    // Preserve the existing 16-bit bound of two assignments per vertex.
    //

    if (Coverage->TotalNumberOfAssigned >
        (Graph->NumberOfVertices << (Traits::Is16 ? 1 : 0))) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    //
    // Invariant check: the number of used plus number of empty should equal
    // the total for each element type.
    //

    if (Coverage->NumberOfUsedPages + Coverage->NumberOfEmptyPages !=
        Coverage->TotalNumberOfPages) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->NumberOfUsedLargePages + Coverage->NumberOfEmptyLargePages !=
        Coverage->TotalNumberOfLargePages) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->NumberOfUsedCacheLines + Coverage->NumberOfEmptyCacheLines !=
        Coverage->TotalNumberOfCacheLines) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->TotalNumberOfGpuSectors > 0 &&
        Coverage->NumberOfUsedGpuSectors + Coverage->NumberOfEmptyGpuSectors !=
            Coverage->TotalNumberOfGpuSectors) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->TotalNumberOfGpuCacheLines > 0 &&
        Coverage->NumberOfUsedGpuCacheLines +
                Coverage->NumberOfEmptyGpuCacheLines !=
            Coverage->TotalNumberOfGpuCacheLines) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    //
    // Invariant check: the last used element should be greater than or equal
    // to the first used element.
    //

    if (Coverage->LastPageUsed < Coverage->FirstPageUsed) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->LastLargePageUsed < Coverage->FirstLargePageUsed) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->LastCacheLineUsed < Coverage->FirstCacheLineUsed) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }
}
#pragma optimize("", on)

}

EXTERN_C_BEGIN

VOID
VerifyMemoryCoverageInvariants(
    _In_ PGRAPH Graph,
    _In_ PASSIGNED_MEMORY_COVERAGE Coverage
    )
{
    VerifyMemoryCoverageImpl<COVERAGE_TRAITS_32>(Graph, Coverage);
}

VOID
VerifyMemoryCoverage16Invariants(
    _In_ PGRAPH Graph,
    _In_ PASSIGNED16_MEMORY_COVERAGE Coverage
    )
{
    VerifyMemoryCoverageImpl<COVERAGE_TRAITS_16>(Graph, Coverage);
}

// Called under the best-graph critical section when a new winner is retained.
PGRAPH
GraphGetReplacementForNewBest(
    _In_ PGRAPH Graph,
    _In_opt_ PGRAPH PreviousBest
    )
{
    PGRAPH NextGraph;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;

#ifdef PH_USE_CUDA
    if (IsCuGraph(Graph)) {
        // Each CUDA worker owns two graphs on one solve stream.  Another
        // worker may still be using the previous winner's stream.
        if (PreviousBest && !IsCuGraph(PreviousBest)) {
            ASSERT(Context->SpareGraph == NULL);
            Context->SpareGraph = PreviousBest;
        }
        NextGraph = (Graph == Graph->CuHostGraph ?
                     Graph->CuHostSpareGraph : Graph->CuHostGraph);
        ASSERT(NextGraph != NULL);
        ASSERT(NextGraph->CuSolveContext == Graph->CuSolveContext);
        NextGraph->Flags.IsSpare = FALSE;
        return NextGraph;
    }
#endif

    // A displaced CPU winner is available immediately.  When the winner
    // was on a GPU, the CPU spare was left in the context for this worker.
    if (PreviousBest && !IsCuGraph(PreviousBest)) {
        ASSERT(Context->SpareGraph == NULL);
        return PreviousBest;
    }
    NextGraph = Context->SpareGraph;
    ASSERT(NextGraph != NULL);
    Context->SpareGraph = NULL;
    if (IsSpareGraph(NextGraph)) {
        NextGraph->Flags.IsSpare = FALSE;
    }
    return NextGraph;
}

static
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphFinalizeCandidate(
    _Inout_ PGRAPH Graph,
    _In_ BOOLEAN Deferred,
    _In_ BOOLEAN Winner,
    _In_ BOOLEAN Equal,
    _Out_ PBOOLEAN Notify
    )
/*++

Routine Description:

    Keep the winner lock until assignment and coverage are complete.
    This confines the extra work to promotions without exposing a
    partially assigned graph to a competing worker.

    A traced tie needs the same coverage as a winner.  Only the
    general Found event needs that information for arbitrary losers.

--*/
{
    HRESULT Result;
    PENDPOINT_SCRATCH_STATE State;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type;

    //
    // Decide once whether to prepare and report this candidate.  A
    // provider attaching after this point must not see a graph that
    // skipped assignment or elapsed-time sampling.
    //

    *Notify = (Winner || EventEnabledGraphFoundEvent() ||
               (Equal &&
                (EventEnabledGraphFoundEqualBestEvent() ||
                 EventEnabledGraphMemoryCoverageCacheLineCountsEvent())));
    if (Deferred && *Notify) {
        Result = Graph->Vtbl->Assign(Graph);
        if (FAILED(Result)) {
            return Result;
        }
        //
        // Only skip the endpoint passes during this specific call.  The
        // regular coverage routine still computes all assigned metrics.
        //

        Type = Graph->Context->BestCoverageType;
        State = GraphEndpointScratchState(Graph);
        if (State) {
            if (Graph->Context->BestGraphShortlistCount ||
                Type == BestCoverageTypeHighestHardwareLocalityScoreId ||
                Type == BestCoverageTypeLowestHardwareLocalityScoreId) {
                State->ReuseSummary = TRUE;
            } else if (
                Type == BestCoverageTypeLowestWindowedEndpointCacheLinesId ||
                Type == BestCoverageTypeHighestWindowedEndpointCacheLinesId ||
                GraphBreaksWindowTies(Type)
            ) {
                State->StagedWindowMean = (IsUsingAssigned16(Graph) ?
                    Graph->Assigned16MemoryCoverage.WindowedEndpointCacheLines :
                    Graph->AssignedMemoryCoverage.WindowedEndpointCacheLines);
            }
        }
        if (State && (Type == BestCoverageTypeLowestWindowedEndpointPagesId ||
                      Type == BestCoverageTypeHighestWindowedEndpointPagesId)) {
            State->StagedWindowPages = (IsUsingAssigned16(Graph) ?
                Graph->Assigned16MemoryCoverage.WindowedEndpointPages :
                Graph->AssignedMemoryCoverage.WindowedEndpointPages);
        }
        if (State && (Type == BestCoverageTypeLowestSimulatedDtlbMissesId ||
                      Type == BestCoverageTypeHighestSimulatedDtlbMissesId)) {
            State->StagedMissesPlusOne = 1 + (IsUsingAssigned16(Graph) ?
                Graph->Assigned16MemoryCoverage.SimulatedDtlbMisses :
                Graph->AssignedMemoryCoverage.SimulatedDtlbMisses);
        }
        GraphCalculateSolvedCoverage(Graph);
        if (State) {
            State->ReuseSummary = FALSE;
            State->StagedWindowMean = 0.0;
            State->StagedWindowPages = 0.0;
            State->StagedMissesPlusOne = 0;
        }
    }

    if (Winner && !Graph->SolvedTime.AsULongLong) {
        return GraphCaptureSolvedTime(Graph);
    }
    return S_OK;
}

//
// A worker may finish peeling after a peer has closed ranking.
// Preserve the winner and tie count under the winner lock.
// Other stops, including a solution cap, still drain admitted draws.
//

FORCEINLINE
BOOLEAN
GraphRankingClosed(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    if (!StopSolving(Context) || Context->FixedAttempts ||
        !GraphRetainsCpuWinner(Context)) {
        return FALSE;
    }

    return ((Context->MaxNumberOfEqualBestGraphs &&
             Context->CurrentBestGraphEqualCount >=
                 Context->MaxNumberOfEqualBestGraphs) ||
            (Context->BestCoverageAttempts &&
             !IsLookingForBestCoverageTargetValue(Context) &&
             (ULONGLONG)Context->NewBestGraphCount >=
                 Context->BestCoverageAttempts));
}

EXTERN_C_END

namespace {

//
// The assigned cache-line histogram uses the solver's width. GPU sector
// and line counts use the emitted width, even for a 32-bit solver.
//

template<typename Traits>
BOOLEAN
GraphReachedHighestCoverageLimit(
    _In_ PGRAPH Graph,
    _In_ const typename Traits::Coverage *BestCoverage,
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType,
    _In_ ULONGLONG BestCoverageValue
    )
{
    ULONGLONG Limit;
    BOOLEAN UsingEmittedAssigned16;
    BOOLEAN Subset;
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;
    UsingEmittedAssigned16 = Traits::Is16 ||
        (Context->Table && Context->Table->State.UsingAssigned16);

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4061)
#endif

    switch (CoverageType) {

        case BestCoverageTypeHighestNumberOfEmptyCacheLinesId:
            Limit = BestCoverage->TotalNumberOfCacheLines;
            break;

        case BestCoverageTypeHighestNumberOfEmptyGpuSectorsId:
            Limit = BestCoverage->TotalNumberOfGpuSectors;
            break;

        case BestCoverageTypeHighestNumberOfEmptyGpuCacheLinesId:
            Limit = BestCoverage->TotalNumberOfGpuCacheLines;
            break;

        case BestCoverageTypeHighestNumberOfUsedGpuSectorsId:
        case BestCoverageTypeHighestNumberOfGpuSectorsUsedByKeysSubsetId:
        case BestCoverageTypeHighestNumberOfUsedGpuCacheLinesId:
        case BestCoverageTypeHighestNumberOfGpuCacheLinesUsedByKeysSubsetId:
            if (CoverageType ==
                BestCoverageTypeHighestNumberOfUsedGpuSectorsId ||
                CoverageType ==
                BestCoverageTypeHighestNumberOfGpuSectorsUsedByKeysSubsetId) {
                Limit = BestCoverage->TotalNumberOfGpuSectors;
            } else {
                Limit = BestCoverage->TotalNumberOfGpuCacheLines;
            }
            if (!Limit) {
                return FALSE;
            }
            Subset = DoesBestCoverageTypeRequireKeysSubset(CoverageType);
            if (Subset && Context->KeysSubset &&
                2ULL * Context->KeysSubset->NumberOfValues < Limit) {
                Limit = 2ULL * Context->KeysSubset->NumberOfValues;
            }
            return BestCoverageValue >= Limit;

        case BestCoverageTypeHighestMaxAssignedPerCacheLineCountId:
            return BestCoverageValue >= CACHE_LINE_SIZE /
                                        sizeof(typename Traits::Assigned);

        case BestCoverageTypeHighestMaxAssignedPerGpuSectorCountId:
            return BestCoverageValue >= (UsingEmittedAssigned16 ?
                                         NUM_ASSIGNED16_PER_GPU_SECTOR :
                                         NUM_ASSIGNED_PER_GPU_SECTOR);

        case BestCoverageTypeHighestMaxAssignedPerGpuCacheLineCountId:
            return BestCoverageValue >= (UsingEmittedAssigned16 ?
                                         NUM_ASSIGNED16_PER_GPU_CACHE_LINE :
                                         NUM_ASSIGNED_PER_GPU_CACHE_LINE);

        default:
            return FALSE;
    }

#ifdef _MSC_VER
#pragma warning(pop)
#endif

    //
    // With two or more keys, at least one unit must be nonempty.
    //

    if (Graph->NumberOfKeys >= 2 && Limit) {
        Limit--;
    }
    return BestCoverageValue >= Limit;
}

template<typename Traits>
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphRegisterSolvedImpl(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraphPointer,
    _In_ BOOLEAN Deferred
    )
/*++

Routine Description:

    Attempts to register a solved graph with a context if the graph's memory
    coverage is the best that's been encountered so far.

Arguments:

    Graph - Supplies a pointer to the solved graph to register.

    NewGraphPointer - Supplies the address of a variable which will receive the
        address of a new graph instance to be used for solving if the routine
        returns PH_S_USE_NEW_GRAPH_FOR_SOLVING.

    Deferred - TRUE if only the endpoint predicate has been evaluated.

Return Value:

    PH_S_CONTINUE_GRAPH_SOLVING - Continue graph solving with the current graph.

    PH_S_USE_NEW_GRAPH_FOR_SOLVING - Continue graph solving but use the graph
        returned via the NewGraphPointer parameter.

    PH_S_GRAPH_SOLVING_STOPPED - The context indicated that graph solving was
        to stop (due to a best solution already being found, or a limit being
        hit, for example).  No graph registration is performed in this instance.

--*/
{
    HRESULT Result;
    BOOLEAN Notify;
    BOOLEAN RankingClosed = FALSE;
    BOOLEAN IsLowestComparator = FALSE;
    BOOLEAN FoundBestGraph = FALSE;
    BOOLEAN StopGraphSolving = FALSE;
    BOOLEAN FoundEqualBestGraph = FALSE;
    BOOLEAN IsCoverageValueDouble;
    ULONG Index;
    ULONG EqualCount = 0;
    ULONG BestGraphIndex = 0;
    ULONGLONG TargetValue = 0;
    ULONGLONG CoverageValue = 0;
    ULONGLONG BestCoverageValue = 0;
    DOUBLE TargetValueAsDouble = 0.0;
    DOUBLE CoverageValueAsDouble = 0.0;
    DOUBLE BestCoverageValueAsDouble = 0.0;
    LONG EqualBestGraphIndex = 0;
    LONGLONG Attempt;
    PGRAPH BestGraph;
    ULONGLONG ElapsedMilliseconds;
    PBEST_GRAPH_INFO BestGraphInfo = NULL;
    PPERFECT_HASH_CONTEXT Context;
    typename Traits::Coverage *Coverage;
    typename Traits::Coverage *CurrentBestCoverage;
    typename Traits::Coverage *PreviousBestCoverage;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType;

    static_assert(sizeof(((PBEST_GRAPH_INFO)0)->Seeds) ==
                  sizeof(((PGRAPH)0)->Seeds));

    ASSERT(IsUsingAssigned16(Graph) == Traits::Is16);

    //
    // Initialize aliases.
    //

    Context = Graph->Context;
    Coverage = Traits::GetCoverage(Graph);
    CoverageType = Context->BestCoverageType;
    Attempt = (Deferred ? (LONGLONG)Graph->Attempt : Coverage->Attempt);
    IsCoverageValueDouble = DoesBestCoverageTypeUseDouble(CoverageType);

    //
    // Indicate continue graph solving unless we find a best graph, or reach
    // a fixed number of attempts.
    //

    Result = PH_S_CONTINUE_GRAPH_SOLVING;

    //
    // Enter the best graph critical section.
    //

    EnterCriticalSection(&Context->BestGraphCriticalSection);

    //
    // Check ranking closure under the winner lock. An admitted candidate
    // can finish peeling after another worker has reached a ranked limit.
    //

    BestGraph = Context->BestGraph;
    if (!BestGraph) {
        ASSERT(Context->NewBestGraphCount == 0);
        ASSERT(Context->FirstAttemptSolved == 0);
        FoundBestGraph = TRUE;
    } else {
        ASSERT(Context->NewBestGraphCount > 0);
        RankingClosed = GraphRankingClosed(Context);
    }

    if (BestGraph && !RankingClosed) {
        PreviousBestCoverage = Traits::GetCoverage(BestGraph);

        //
        // Compare each field in its native type. Integer scores may be too
        // large for an exact double representation.
        //

#define COMPARE_COVERAGE(Name, Comparison, Comparator)          \
        case BestCoverageType##Comparison##Name##Id:            \
            FoundBestGraph = (Coverage->Name Comparator         \
                              PreviousBestCoverage->Name);      \
            FoundEqualBestGraph = (Coverage->Name ==            \
                                   PreviousBestCoverage->Name); \
            break;

        switch (CoverageType) {
            BEST_COVERAGE_TYPE_TABLE_ENTRY(COMPARE_COVERAGE)

            case BestCoverageTypeNullId:
            case BestCoverageTypeInvalidId:
                LeaveCriticalSection(&Context->BestGraphCriticalSection);
                PH_RAISE(PH_E_UNREACHABLE_CODE);
                break;

            default:
                Result = PH_E_INVALID_BEST_COVERAGE_TYPE_ID;
                break;
        }

#undef COMPARE_COVERAGE

        //
        // Equal slopes prefer the intercept in the same direction, then
        // the higher correlation. Selected endpoint ties prefer fewer lines.
        //

        if (FoundEqualBestGraph &&
            (CoverageType == BestCoverageTypeLowestSlopeId ||
             CoverageType == BestCoverageTypeHighestSlopeId)) {
            if (Coverage->Intercept == PreviousBestCoverage->Intercept) {
                FoundBestGraph = (Coverage->CorrelationCoefficient >
                                  PreviousBestCoverage->CorrelationCoefficient);
                FoundEqualBestGraph = (
                    Coverage->CorrelationCoefficient ==
                    PreviousBestCoverage->CorrelationCoefficient
                );
            } else {
                FoundBestGraph = (
                    CoverageType == BestCoverageTypeLowestSlopeId ?
                    Coverage->Intercept < PreviousBestCoverage->Intercept :
                    Coverage->Intercept > PreviousBestCoverage->Intercept
                );
                FoundEqualBestGraph = FALSE;
            }
        } else if (FoundEqualBestGraph &&
                   CoverageType ==
                       BestCoverageTypeLowestGpuSectorsThenCacheLinesId) {
            ULONG Lines;
            ULONG PreviousLines;

            //
            // Break sector ties on 64-byte lines. Keep the incumbent on
            // an exact tie, just as for a single integer predicate.
            //

            Lines = Coverage->NumberOfUsedCacheLines;
            PreviousLines = PreviousBestCoverage->NumberOfUsedCacheLines;
            FoundBestGraph = (Lines < PreviousLines);
            FoundEqualBestGraph = (Lines == PreviousLines);
        } else if (FoundEqualBestGraph && GraphBreaksWindowTies(CoverageType)) {
            FoundBestGraph = (Coverage->WindowedEndpointCacheLines <
                              PreviousBestCoverage->WindowedEndpointCacheLines);
            FoundEqualBestGraph = (
                Coverage->WindowedEndpointCacheLines ==
                PreviousBestCoverage->WindowedEndpointCacheLines
            );
        }

        if (FoundEqualBestGraph) {
            Context->EqualBestGraphCount++;
            EqualBestGraphIndex = Context->NewBestGraphCount - 1;
        }
    }

    if (!RankingClosed && Context->BestGraphShortlistCount) {
        GraphCheckShortlist(Graph, TRUE);
    }

    StopGraphSolving = RankingClosed;
    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        PH_RAISE(Result);
    }

    Result = GraphFinalizeCandidate(Graph,
                                    Deferred,
                                    FoundBestGraph,
                                    FoundEqualBestGraph,
                                    &Notify);
    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        return Result;
    }
    ElapsedMilliseconds = (Notify ?
                           GetTickCount64() - Context->StartMilliseconds : 0);
    Result = PH_S_CONTINUE_GRAPH_SOLVING;

    if (FoundEqualBestGraph) {

        //
        // If this graph was found to be equal to the current best graph, update
        // the existing best graph info's equal count.
        //

        ASSERT(!FoundBestGraph);
        ASSERT(EqualBestGraphIndex >= 0);

        EqualCount = ++Context->CurrentBestGraphEqualCount;
        if (EqualBestGraphIndex < MAX_BEST_GRAPH_INFO) {
            Context->BestGraphInfo[EqualBestGraphIndex].EqualCount = EqualCount;
        }

        //
        // If we've hit the maximum number of equal graphs, we can stop solving.
        //

        if (Context->MaxNumberOfEqualBestGraphs > 0 &&
            Context->MaxNumberOfEqualBestGraphs <= EqualCount)
        {
            StopGraphSolving = TRUE;
        }

    } else if (FoundBestGraph) {

        if (BestGraph == NULL) {
            Context->FirstAttemptSolved = Graph->Attempt;
        }
        *NewGraphPointer = GraphGetReplacementForNewBest(Graph, BestGraph);
        BestGraph = Context->BestGraph = Graph;
        BestGraphIndex = (ULONG)Context->NewBestGraphCount++;
        Result = PH_S_USE_NEW_GRAPH_FOR_SOLVING;
        Context->CurrentBestGraphEqualCount = 0;

        Coverage->BestGraphNumber = BestGraphIndex + 1;

        //
        // If we're still within the limits for the maximum number of best
        // graphs (captured within our context), then use the relevant element
        // from that array.
        //

        if (BestGraphIndex < MAX_BEST_GRAPH_INFO) {

            BestGraphInfo = &Context->BestGraphInfo[BestGraphIndex];

            //
            // Invariant check: address of BestGraphInfo element in the array
            // should be less than the address of next element in the struct
            // (the LowMemoryEvent handle).
            //

            ASSERT((ULONG_PTR)(BestGraphInfo) <
                   (ULONG_PTR)(&Context->LowMemoryEvent));
        }
    }

    //
    // Determine if we've found sufficient "best" graphs whilst we still have
    // the critical section acquired (as NewBestGraphCount is protected by it).
    //

    if (Context->BestCoverageAttempts &&
        !IsLookingForBestCoverageTargetValue(Context) && !StopGraphSolving) {
        StopGraphSolving = (
            (ULONGLONG)Context->NewBestGraphCount >=
            Context->BestCoverageAttempts
        );
    }

    //
    // Update the solutions found ratio while holding the critical section.
    //

    UpdateRunningSolutionsFoundRatio(Context);

    //
    // Capture the comparator direction, this graph's predicate values (for ETW
    // and target evaluation), and the active best graph's predicate value and
    // bounds while still holding BestGraphCriticalSection so a losing worker
    // never reads a displaced and recycled BestGraph.
    //

    CurrentBestCoverage = Traits::GetCoverage(BestGraph);

#define EXPAND_AS_DETERMINE_IF_LOWEST(Name, Comparison, Comparator)       \
    case BestCoverageType##Comparison##Name##Id:                          \
        IsLowestComparator = (0 Comparator 1);                            \
        CoverageValue = (IsCoverageValueDouble                            \
                             ? 0ULL                                       \
                             : (ULONGLONG)Coverage->Name);                \
        CoverageValueAsDouble = (DOUBLE)Coverage->Name;                   \
        BestCoverageValue = (IsCoverageValueDouble                        \
                                 ? 0ULL                                   \
                                 : (ULONGLONG)CurrentBestCoverage->Name); \
        BestCoverageValueAsDouble = (DOUBLE)CurrentBestCoverage->Name;    \
        break;

    switch (CoverageType) {

        case BestCoverageTypeNullId:
        case BestCoverageTypeInvalidId:
            LeaveCriticalSection(&Context->BestGraphCriticalSection);
            PH_RAISE(PH_E_UNREACHABLE_CODE);
            break;

        BEST_COVERAGE_TYPE_TABLE_ENTRY(EXPAND_AS_DETERMINE_IF_LOWEST)

        default:
            Result = PH_E_INVALID_BEST_COVERAGE_TYPE_ID;
            break;
    }

#undef EXPAND_AS_DETERMINE_IF_LOWEST

    //
    // Any failure code at this point is a critical internal invariant failure.
    //

    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        PH_RAISE(Result);
    }

    //
    // Save the final predicate after deferred coverage has run. The bounded
    // history never retains pointers to the graph's scratch arrays.
    //

    if (BestGraphInfo) {
        if constexpr (Traits::Is16) {
            CopyCoverage16(&BestGraphInfo->Coverage16, Coverage);
        } else {
            CopyCoverage(&BestGraphInfo->Coverage, Coverage);
        }
        BestGraphInfo->Value = CoverageValue;
        BestGraphInfo->ValueAsDouble = CoverageValueAsDouble;
        BestGraphInfo->Attempt = Attempt;
        BestGraphInfo->ElapsedMilliseconds = ElapsedMilliseconds;
        for (Index = 0; Index < Graph->NumberOfSeeds; Index++) {
            BestGraphInfo->Seeds[Index] = Graph->Seeds[Index];
        }
    }

    if (FoundBestGraph) {
        GraphPublishBestValue(Graph,
                              BestCoverageValue,
                              BestCoverageValueAsDouble);
    }

    //
    // Evaluate endpoint-locality optimum bounds first (including one-line
    // tables where even floating-point endpoint scores are constant), then
    // skip integer floor/ceiling checks for floating-point predicates.
    //

    if (!StopGraphSolving &&
        HasReachedOptimalEndpointCoverageBound(
            BestGraph,
            CurrentBestCoverage->TotalNumberOfCacheLines,
            Traits::Is16,
            CoverageType,
            BestCoverageValue,
            BestCoverageValueAsDouble)) {
        StopGraphSolving = TRUE;
    }

    if (!StopGraphSolving && !IsCoverageValueDouble &&
        CoverageType != BestCoverageTypeLowestSimulatedDtlbMissesId) {
        if (IsLowestComparator) {
            StopGraphSolving = (BestCoverageValue == 0);
        } else {
            StopGraphSolving = GraphReachedHighestCoverageLimit<Traits>(
                Graph,
                CurrentBestCoverage,
                CoverageType,
                BestCoverageValue
            );
        }
    }

    //
    // FixedAttempts trumps everything else.  We handle stopping graph solving
    // when FixedAttempts is active in GraphReset(), though, so there's nothing
    // more to do here.
    //

    if (Context->FixedAttempts > 0) {
        StopGraphSolving = FALSE;
    }

    //
    // The limiting solution always reaches registration, even if it
    // loses.  Give it a chance to win before honoring the solution cap.
    //

    if (GraphReachedSolutionLimit(Graph)) {
        StopGraphSolving = TRUE;
    }

    //
    // If we found a best graph and have been told to look for a target value,
    // check whether our coverage value meets the target criteria even if the
    // theoretical floor/ceiling check above also set StopGraphSolving so
    // BestCoverageTargetValueFound reflects reaching an exact boundary target.
    //

    if ((FoundBestGraph != FALSE) &&
        IsLookingForBestCoverageTargetValue(Context)) {

        BOOLEAN ReachedTarget;

        if (IsCoverageValueDouble) {
            ASSERT(BestCoverageTargetValueIsDouble(Context));
            TargetValueAsDouble = Context->BestCoverageTargetValue.AsDouble;
            ReachedTarget = (IsLowestComparator ?
                             CoverageValueAsDouble <= TargetValueAsDouble :
                             CoverageValueAsDouble >= TargetValueAsDouble);
        } else {
            ASSERT(!BestCoverageTargetValueIsDouble(Context));
            TargetValue = Context->BestCoverageTargetValue.AsULongLong;
            ReachedTarget = (IsLowestComparator ?
                             CoverageValue <= TargetValue :
                             CoverageValue >= TargetValue);
        }

        if (ReachedTarget) {
            Context->State.BestCoverageTargetValueFound = TRUE;
            StopGraphSolving = TRUE;
        }
    }

    if (StopGraphSolving && !RankingClosed) {
        Context->State.RankingStopped = TRUE;
        SetStopSolving(Context);
    }

    LeaveCriticalSection(&Context->BestGraphCriticalSection);

    if (StopGraphSolving) {

        //
        // Submit the finished threadpool work regardless of whether or
        // not a graph was found.  The finished callback will set the
        // appropriate success or failure events after waiting for all
        // the graph contexts to finish and then assessing the context.
        //

        if (!RankingClosed) {
            SubmitThreadpoolWork(Context->FinishedWork);
        }

        //
        // Clear the caller's NewGraphPointer, as we're not going to be doing
        // any more graph solving.
        //

        *NewGraphPointer = NULL;

        //
        // Return graph solving stopped.
        //

        Result = PH_S_GRAPH_SOLVING_STOPPED;
    }

    if (!Notify) {
        ASSERT(!FoundBestGraph);
        return Result;
    }

    //
    // Emit the relevant ETW event.  (We use different ETW events for graph
    // found, found equal best, and found new best, because they occur at very
    // different frequencies, and have separate ETW keywords (to facilitate
    // isolation of just the specific event you're interested in).
    //

    if (FoundBestGraph != FALSE) {
        EVENT_WRITE_GRAPH_FOUND(FoundNewBest);
    } else if (FoundEqualBestGraph != FALSE) {
        EVENT_WRITE_GRAPH_FOUND(FoundEqualBest);
    }

    if (FoundBestGraph || FoundEqualBestGraph) {
        if constexpr (Traits::Is16) {
            GraphCalculateMemoryCoverage16CacheLineCounts(Graph);
        } else {
            GraphCalculateMemoryCoverageCacheLineCounts(Graph);
        }
    }

    EVENT_WRITE_GRAPH_FOUND(Found);

    if (FoundBestGraph != FALSE && (Result == PH_S_USE_NEW_GRAPH_FOR_SOLVING)) {
        if (!SetEvent(Context->NewBestGraphFoundEvent)) {
            SYS_ERROR(SetEvent);
            Result = PH_E_SYSTEM_CALL_FAILED;
        }
    }

    return Result;
}

template<typename Traits>
HRESULT
GraphRegisterSolvedNoBestCoverageImpl(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraphPointer
    )
/*++

Routine Description:

    Keep the first unranked solution for verification and report each
    solved graph to ETW. Return a spare when solving must continue.

--*/
{
    HRESULT Result;
    PGRAPH SpareGraph = NULL;
    BOOLEAN FoundBestGraph = FALSE;
    BOOLEAN StopGraphSolving = FALSE;
    BOOLEAN FoundEqualBestGraph = FALSE;
    BOOLEAN IsCoverageValueDouble = FALSE;
    ULONG EqualCount = 0;
    ULONGLONG CoverageValue = 0;
    DOUBLE CoverageValueAsDouble = 0.0;
    LONGLONG Attempt;
    ULONGLONG ElapsedMilliseconds;
    PPERFECT_HASH_CONTEXT Context;
    typename Traits::Coverage *Coverage;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType;
    BOOLEAN DebugCudaSolve;

    ASSERT(IsUsingAssigned16(Graph) == Traits::Is16);

    //
    // Initialize aliases.
    //

    Context = Graph->Context;
    Coverage = Traits::GetCoverage(Graph);
    CoverageType = Context->BestCoverageType;
    Attempt = Coverage->Attempt;
    ElapsedMilliseconds = GetTickCount64() - Context->StartMilliseconds;
    DebugCudaSolve = Traits::Is16 && IsCuGraph(Graph) &&
                     IsCudaDebugGraph(Graph);

    //
    // Indicate continue graph solving by default.
    //

    Result = PH_S_CONTINUE_GRAPH_SOLVING;

    //
    // Unranked searches keep the first winner for the generation.
    // Its published geometry suffices.  Never read the pointer here.
    //

    if (PhLoadSolverCounter(&Context->BestGraphShadowGeometry)) {
        goto CheckLimit;
    }

    EnterCriticalSection(&Context->BestGraphCriticalSection);

    if (DebugCudaSolve && IsCuGraph(Graph)) {
        fprintf(stderr,
                "[GraphRegisterSolved16NoBestCoverage] Enter "
                "BestGraph=%p SpareGraph=%p SolutionNumber=%llu\n",
                (PVOID)Context->BestGraph,
                (PVOID)Context->SpareGraph,
                (unsigned long long)Graph->SolutionNumber);
    }

    //
    // If there is no best graph currently set, proceed with setting it to
    // our current graph, then use the spare graph to continue solving.
    //

    if (Context->BestGraph == NULL) {
        ASSERT(Context->NewBestGraphCount == 0);
        ASSERT(Context->FirstAttemptSolved == 0);
        if (!Graph->SolvedTime.AsULongLong) {
            Result = GraphCaptureSolvedTime(Graph);
            if (FAILED(Result)) {
                LeaveCriticalSection(&Context->BestGraphCriticalSection);
                return Result;
            }
        }
        SpareGraph = Context->SpareGraph;
        Context->BestGraph = Graph;
        FoundBestGraph = TRUE;
        Coverage->BestGraphNumber = (ULONG)++Context->NewBestGraphCount;
        Context->FirstAttemptSolved = Graph->Attempt;
        if (IsCuGraph(Graph) && CHM02_NEEDS_SPARE_GRAPHS(Context)) {
            SpareGraph = GraphGetReplacementForNewBest(Graph, NULL);
            Result = PH_S_USE_NEW_GRAPH_FOR_SOLVING;
        } else if (SpareGraph != NULL) {
            ASSERT(IsSpareGraph(SpareGraph));
            SpareGraph->Flags.IsSpare = FALSE;
            Context->SpareGraph = NULL;
            Result = PH_S_USE_NEW_GRAPH_FOR_SOLVING;
        } else {
            //
            // The legacy invariant is that a spare graph exists whenever we
            // want to keep solving after capturing the first solved graph.
            // The current Chm02 CUDA correctness path can legitimately run
            // without a spare graph under the covered single-graph settings,
            // in which case we preserve the solved graph by stopping.
            //
            if (IsCuGraph(Graph)) {
                StopGraphSolving = TRUE;
                Result = PH_S_STOP_GRAPH_SOLVING;
            } else {
                ASSERT(SpareGraph != NULL);
            }
        }

        GraphStoreSolverValue(&Context->BestGraphShadowGeometry,
                              GraphShadowGeometry(Graph));
    }

    //
    // Leave the critical section and complete processing.
    //

    LeaveCriticalSection(&Context->BestGraphCriticalSection);

    if (DebugCudaSolve && IsCuGraph(Graph)) {
        fprintf(stderr,
                "[GraphRegisterSolved16NoBestCoverage] AfterCS "
                "FoundBestGraph=%u Result=0x%08x SpareGraph=%p\n",
                (unsigned)FoundBestGraph,
                (unsigned)Result,
                (PVOID)SpareGraph);
    }

CheckLimit:

    if (GraphReachedSolutionLimit(Graph) ||
        (Context->AlgorithmId == PerfectHashChm02AlgorithmId &&
         Context->TargetNumberOfSolutions &&
         Graph->SolutionNumber >= Context->TargetNumberOfSolutions)) {
        StopGraphSolving = TRUE;
    }

    if (StopGraphSolving) {
        PerfectHashContextEndSolveTimers(Context);
        SetStopSolving(Context);
        Result = PH_S_STOP_GRAPH_SOLVING;
    } else if (FoundBestGraph) {

        //
        // We only want to update the new graph pointer if we're using a new
        // graph for solving, otherwise, a downstream assertion will trip.
        //

        ASSERT(Result == PH_S_USE_NEW_GRAPH_FOR_SOLVING);
        ASSERT(SpareGraph != NULL);
        *NewGraphPointer = SpareGraph;
    }

    if (DebugCudaSolve && IsCuGraph(Graph)) {
        fprintf(stderr,
                "[GraphRegisterSolved16NoBestCoverage] Exit Result=0x%08x "
                "NewGraph=%p Stop=%u\n",
                (unsigned)Result,
                (PVOID)*NewGraphPointer,
                (unsigned)StopGraphSolving);
    }

    EVENT_WRITE_GRAPH_FOUND(Found);

    return Result;
}

}

EXTERN_C_BEGIN

_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphRegisterSolvedCore(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraphPointer,
    _In_ BOOLEAN Deferred
    )
{
    return GraphRegisterSolvedImpl<COVERAGE_TRAITS_32>(Graph,
                                                       NewGraphPointer,
                                                       Deferred);
}

_Use_decl_annotations_
HRESULT
GraphRegisterSolved(
    PGRAPH Graph,
    PGRAPH *NewGraphPointer
    )
{
    return GraphRegisterSolvedCore(Graph, NewGraphPointer, FALSE);
}

_Use_decl_annotations_
HRESULT
GraphRegisterSolvedNoBestCoverage(
    PGRAPH Graph,
    PGRAPH *NewGraphPointer
    )
{
    return GraphRegisterSolvedNoBestCoverageImpl<COVERAGE_TRAITS_32>(
        Graph,
        NewGraphPointer
    );
}

_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphRegisterSolved16Core(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraphPointer,
    _In_ BOOLEAN Deferred
    )
{
    return GraphRegisterSolvedImpl<COVERAGE_TRAITS_16>(Graph,
                                                       NewGraphPointer,
                                                       Deferred);
}

_Use_decl_annotations_
HRESULT
GraphRegisterSolved16(
    PGRAPH Graph,
    PGRAPH *NewGraphPointer
    )
{
    return GraphRegisterSolved16Core(Graph, NewGraphPointer, FALSE);
}

_Use_decl_annotations_
HRESULT
GraphRegisterSolved16NoBestCoverage(
    PGRAPH Graph,
    PGRAPH *NewGraphPointer
    )
{
    return GraphRegisterSolvedNoBestCoverageImpl<COVERAGE_TRAITS_16>(
        Graph,
        NewGraphPointer
    );
}

EXTERN_C_END

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

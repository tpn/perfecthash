/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    FindBestGraphShortlistTest.c

Abstract:

    Compare shortlist slots with independent single-predicate solves.
    Replay the selected seeds and check each lookup before and after JIT.

--*/

#include "stdafx.h"
#define PH_GRAPH_TUNE_SELECTION_ONLY
#include "GraphTune.h"
#include <stdio.h>
#include <string.h>

extern GRAPH_VTBL GraphInterface;
extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

typedef PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID COVERAGE_TYPE;

typedef struct _TUNING_CASE {
    ULONG Workers;
    ULONG Slots;
    ULONG Attempts;
    PERFECT_HASH_TUNE_BEST_GRAPH_ORDER Order;
    BOOLEAN FastRange;
    BOOLEAN Assigned16;
    BOOLEAN Asymmetric;
    BOOLEAN Subset;
    BOOLEAN Bipartite;
    COVERAGE_TYPE Primary;
    BOOLEAN WithScore;
} TUNING_CASE, *PTUNING_CASE;

static const COVERAGE_TYPE Predicates[] = {
    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
    BestCoverageTypeHighestEndpointReadConcentrationId,
    BestCoverageTypeLowestWindowedEndpointPagesId,
    BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId,
    BestCoverageTypeLowestSimulatedDtlbMissesId
};

#define LARGE_KEY_COUNT 300000u

static ULONG Values[777];
static ULONG ProbeKeys[2000000];
static ULONG Probes[317];
static PTABLE_INFO_ON_DISK ReplayInfo;
static ULONG Challenge;

static
ULONG
SelectChallenger(
    _In_ ULONG Count,
    _In_reads_(Count) LONGLONG Ticks[][4],
    _Out_ DOUBLE *Speedup
    )
{
    UNREFERENCED_PARAMETER(Ticks);
    *Speedup = 2.0;
    return Challenge == 1 ? 1 : Count - 1;
}

//
// Use the complete winning seed words on a single replay worker. The CLI's
// --Seeds override leaves individual zero shift bytes unspecified.
//

static
HRESULT
STDAPICALLTYPE
ReplaySeeds(
    _In_ PGRAPH Graph
    )
{
    if (Graph->NumberOfSeeds != ReplayInfo->NumberOfSeeds) {
        return E_UNEXPECTED;
    }
    memcpy(Graph->Seeds, &ReplayInfo->FirstSeed,
           Graph->NumberOfSeeds * sizeof(ULONG));
    return S_OK;
}

static
BOOLEAN
CheckProbeLayout(
    _In_ PGRAPH Graph,
    _In_ ULONG Count,
    _In_ BOOLEAN Descending
    )
{
    static ULONG Actual[262144];
    static ULONG Random[262144];
    ULONG Index;
    ULONG Length;
    ULONG Ordered;
    ULONG Offset;
    ULONG Size;
    ULONG Position;
    ULONG PreviousEnd;
    ULONG Pass;
    ULONG Expected;
    SIZE_T RandomBytes;
    PPERFECT_HASH_CONTEXT Context;
    RNG Rng = { 0 };

    Context = Graph->Context;
    Length = Graph->NumberOfKeys;
    for (Index = 0; Index < Length; Index++) {
        ProbeKeys[Index] = Descending ? Length - Index : Index + 1;
    }

    //
    // Both random-only orders and the random suffix of Auto must use
    // the same Philox draws and index the original, unmodified keys.
    //

    Rng.Seed = Context->RngSeed;
    RngPhilox43210Init(&Rng.Philox43210);
    if (RngPhilox43210GenerateRandomBytes(&Rng.Philox43210,
                                          Count * sizeof(ULONG),
                                          (PBYTE)Random) != S_OK) {
        return FALSE;
    }
    for (Index = 0; Index < Count; Index++) {
        Offset = PhFastRange32(Random[Index], Length);
        Random[Index] = Descending ? Length - Offset : Offset + 1;
    }

    Context->TuneBestGraphDefaultCoverage = FALSE;
    Context->TuneBestGraphOrder = TuneBestGraphOrderRandom;
    if (GraphTunePrepareProbes(Graph, Count, Actual) != S_OK ||
        memcmp(Actual, Random, Count * sizeof(ULONG))) {
        return FALSE;
    }
    Context->TuneBestGraphOrder = TuneBestGraphOrderAuto;
    Context->BestCoverageType = BestCoverageTypeHighestScoreId;
    if (GraphTunePrepareProbes(Graph, Count, Actual) != S_OK ||
        memcmp(Actual, Random, Count * sizeof(ULONG))) {
        return FALSE;
    }

    Context->BestCoverageType = BestCoverageTypeLowestWindowedEndpointPagesId;
    for (Pass = 0; Pass < 3; Pass++) {
        Context->TuneBestGraphOrder = Pass == 0 ? TuneBestGraphOrderSorted :
                                                  TuneBestGraphOrderAuto;
        Context->TuneBestGraphDefaultCoverage = (Pass == 2);
        Ordered = Pass == 2 ? Count / 2 : Count;
        RandomBytes = (Count - Ordered) * sizeof(ULONG);
        if (GraphTunePrepareProbes(Graph, Count, Actual) != S_OK ||
            (RandomBytes && memcmp(Actual + Ordered, Random, RandomBytes))) {
            return FALSE;
        }

        //
        // For descending input the lowest key in a sorted source range
        // comes from its last element. Check every key in each range.
        //

        PreviousEnd = Ordered / 4;
        for (Index = 0; Index < Ordered; Index += Size) {
            if (Length <= Ordered) {
                Size = min(Length, Ordered - Index);
                Expected = 1;
            } else if (Index == 0) {
                Size = Ordered / 4;
                Expected = Descending ? Length - Size + 1 : 1;
            } else if (Index < Ordered / 2) {
                Size = Ordered / 2 - Index;
                Expected = Descending ? 1 : Length - Size + 1;
            } else {
                ULONG Copied;
                ULONG Gaps;

                Size = min(256u, Ordered - Index);
                Gaps = (Ordered - Ordered / 2 - 1) / 256;
                Copied = Index - Ordered / 2;
                Offset = Ordered / 4 + Copied;
                if (Gaps) {
                    Offset += (ULONG)(((ULONGLONG)(Copied / 256) *
                                       (Length - Ordered)) / Gaps);
                }
                if (Offset < PreviousEnd ||
                    Offset + Size > Length - (Ordered / 2 - Ordered / 4)) {
                    return FALSE;
                }
                PreviousEnd = Offset + Size;
                Expected = Descending ? Length - Offset - Size + 1 :
                                        Offset + 1;
            }
            for (Position = 0; Position < Size; Position++) {
                if (Actual[Index + Position] != Expected + Position) {
                    fprintf(stderr, "Invalid probe %u of %u for %u keys\n",
                            (unsigned)(Index + Position), (unsigned)Ordered,
                            (unsigned)Length);
                    return FALSE;
                }
            }
        }
    }
    return TRUE;
}

static
BOOLEAN
CheckProbeOrder(
    VOID
    )
{
    static GRAPH Graph;
    static PERFECT_HASH_KEYS Keys;
    static PERFECT_HASH_CONTEXT Context;
    static const ULONG Lengths[] = {
        777, 131072, 131073, 262144, 262145, LARGE_KEY_COUNT, 2000000
    };
    ULONG Trace[] = { 11, 7, 7, 3, 1 };
    ULONG Sorted[] = { 1, 3, 7, 7, 11 };
    ULONG LateInversion[] = { 1, 3, 7, 11, 7 };
    KEYS_SUBSET Subset = { 0 };
    ULONG Index;
    ULONG Actual[512];
    ULONG Pass;
    PULONG Expected;

    Keys.KeyArrayBaseAddress = ProbeKeys;
    Graph.Keys = &Keys;
    Graph.Context = &Context;
    Context.RngSeed = 1234;
    for (Index = 0; Index < ARRAYSIZE(Lengths); Index++) {
        Graph.NumberOfKeys = Lengths[Index];
        if (!CheckProbeLayout(&Graph, 262144, FALSE) ||
            !CheckProbeLayout(&Graph, 262144, TRUE)) {
            return FALSE;
        }
    }
    Graph.NumberOfKeys = 65539;
    if (!CheckProbeLayout(&Graph, Graph.NumberOfKeys, TRUE)) {
        return FALSE;
    }
    Graph.NumberOfKeys = ARRAYSIZE(ProbeKeys);
    if (!CheckProbeLayout(&Graph, 65539, TRUE)) {
        return FALSE;
    }

    GraphTuneSortProbes(LateInversion, ARRAYSIZE(LateInversion));
    if (memcmp(LateInversion, Sorted, sizeof(Sorted))) {
        return FALSE;
    }

    Subset.Values = Trace;
    Subset.NumberOfValues = ARRAYSIZE(Trace);
    Context.KeysSubset = &Subset;
    for (Pass = 0; Pass < 2; Pass++) {
        Context.TuneBestGraphOrder = Pass ? TuneBestGraphOrderSorted :
                                           TuneBestGraphOrderAuto;
        Expected = Pass ? Sorted : Trace;
        if (GraphTunePrepareProbes(&Graph, ARRAYSIZE(Actual), Actual) != S_OK) {
            return FALSE;
        }
        for (Index = 0; Index < ARRAYSIZE(Actual); Index++) {
            if (Actual[Index] != Expected[Index % ARRAYSIZE(Trace)]) {
                return FALSE;
            }
        }
    }

    //
    // An oversized trace still samples in trace order at the original
    // 256-key stride. Its second window starts halfway through the trace.
    //

    Subset.Values = ProbeKeys;
    Subset.NumberOfValues = ARRAYSIZE(ProbeKeys);
    Context.TuneBestGraphOrder = TuneBestGraphOrderAuto;
    if (GraphTunePrepareProbes(&Graph, ARRAYSIZE(Actual), Actual) != S_OK ||
        memcmp(Actual, ProbeKeys, 256 * sizeof(ULONG)) ||
        memcmp(Actual + 256, ProbeKeys + 1000000, 256 * sizeof(ULONG))) {
        return FALSE;
    }
    Context.TuneBestGraphOrder = TuneBestGraphOrderSorted;
    if (GraphTunePrepareProbes(&Graph, ARRAYSIZE(Actual), Actual) != S_OK) {
        return FALSE;
    }
    for (Index = 0; Index < 256; Index++) {
        if (Actual[Index] != ProbeKeys[1000000 + 255 - Index] ||
            Actual[256 + Index] != ProbeKeys[255 - Index]) {
            return FALSE;
        }
    }
    Context.KeysSubset = NULL;
    return TRUE;
}

static
BOOLEAN
CheckBorrowedVertices(
    VOID
    )
{
    static GRAPH Graph;
    static GRAPH_INFO Info;
    SYSTEM_INFO SystemInfo;
    SIZE_T Bytes;
    PVOID Buffer;

    //
    // A packed graph has space for twice as many bytes as its packed
    // words occupy. Force the lookup buffer to cross that boundary.
    //

    GetSystemInfo(&SystemInfo);
    Bytes = LARGE_KEY_COUNT * sizeof(ULONG);
    Graph.Impl = 3;
    Graph.Info = &Info;
    Graph.Flags.UsingPackedVertices3 = TRUE;
    Graph.Vertices3 = (PVERTEX3)(ALIGN_UP(ProbeKeys, SystemInfo.dwPageSize) +
                                 sizeof(VERTEX3));
    Info.Vertices3SizeInBytes = Bytes;
    if (GraphTuneBorrowVertices(&Graph, Bytes) ||
        Graph.Flags.Vertices3Dirty || Graph.Flags.AttemptPromotedVertices3) {
        return FALSE;
    }
    Info.Vertices3SizeInBytes = Bytes * 2;
    Buffer = GraphTuneBorrowVertices(&Graph, Bytes);
    return (Buffer && Buffer != Graph.Vertices3 &&
            ((ULONG_PTR)Buffer % SystemInfo.dwPageSize) == 0 &&
            Graph.Flags.Vertices3Dirty && Graph.Flags.AttemptPromotedVertices3);
}

static
BOOLEAN
CheckSelection(
    VOID
    )
{
    LONGLONG Ticks[][4] = {
        { 1000, 1000, 1000, 1000 },
        { 1000, 1000, 1000, 1000 }, // A/A.
        {  986,  986,  986,  986 }, // Below the margin.
        {  700, 1100,  700, 1100 }, // Faster median, loses the BA split.
        {  985,  985,  985,  985 }  // Exactly at the required margin.
    };
    DOUBLE Speedup;

    return (GraphTuneSelectWinner(4, Ticks, &Speedup) == 0 &&
            Speedup == 1.0 &&
            GraphTuneSelectWinner(5, Ticks, &Speedup) == 4 &&
            Speedup == 1000.0 / 985.0);
}

static
_Success_(return == S_OK)
HRESULT
Solve(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ PTUNING_CASE Test,
    _In_ COVERAGE_TYPE Type,
    _In_ BOOLEAN Tune,
    _In_opt_ PTABLE_INFO_ON_DISK Replay,
    _Outptr_ PPERFECT_HASH_TABLE *TablePointer
    )
{
    HRESULT Result;
    ULONG Count = 0;
    PGRAPH_LOAD_NEW_SEEDS LoadSeeds;
    PPERFECT_HASH_TABLE Table = NULL;
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[12] = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };

    *TablePointer = NULL;
    Result = Context->Vtbl->SetMaximumConcurrency(Context,
                                                   Tune ? Test->Workers : 1);
    if (FAILED(Result)) {
        return Result;
    }

    Flags.NoFileIo = TRUE;
    Flags.Quiet = TRUE;
    Flags.HashAllKeysFirst = TRUE;
    Flags.FindBestGraph = !Tune;
    Flags.TuneBestGraph = Tune && !Test->WithScore;
    Flags.TuneBestGraphWithScore = Tune && Test->WithScore;
    Flags.UseFastRange = Test->FastRange;
    Flags.UseBipartiteGraph = Test->Bipartite;
    Flags.DoNotTryUseHash16Impl = !Test->Assigned16;

    Params[Count].Id = TableCreateParameterGraphImplId;
    Params[Count++].AsULong = 3;
    Params[Count].Id = TableCreateParameterRngId;
    Params[Count++].AsRngId = PerfectHashRngPhilox43210Id;
    //
    // Use a known solution for the single draw. Seed 3 separates the
    // score and line winners in both FastRange widths over 64 draws.
    //

    Params[Count].Id = TableCreateParameterRngSeedId;
    if (Test->Attempts == 1) {
        Params[Count++].AsULongLong = 0x2021050819811025ULL;
    } else {
        Params[Count++].AsULongLong = Test->WithScore && Test->FastRange ?
                                      3 : 1;
    }
    Params[Count].Id = TableCreateParameterMinNumberOfKeysForFindBestGraphId;
    Params[Count++].AsULong = 1;
    Params[Count].Id = TableCreateParameterFixedAttemptsId;
    Params[Count++].AsULong = Replay ? 1 : Test->Attempts;
    if (Type != BestCoverageTypeNullId) {
        Params[Count].Id = TableCreateParameterBestCoverageTypeId;
        Params[Count++].AsBestCoverageType = Type;
    }
    if (Test->Asymmetric) {
        SYSTEM_INFO SystemInfo;

        //
        // Span 32 native pages in bank two of the 32-bit case, even on
        // hosts with 16 or 64 KiB pages. For 16-bit output, exceed the
        // 16-bit vertex limit to force a 32-bit solver and narrowing.
        //

        GetSystemInfo(&SystemInfo);
        Params[Count].Id = TableCreateParameterFastRangeBank1ElementsId;
        Params[Count++].AsULong = 8192;
        Params[Count].Id = TableCreateParameterFastRangeBank2ElementsId;
        Params[Count++].AsULong = Test->Assigned16 ?
                                  65568u : 8u * SystemInfo.dwPageSize;
        if (!Test->Assigned16) {
            Params[Count].Id = TableCreateParameterBestCoverageDtlbEntriesId;
            Params[Count++].AsULong = 16;
        }
    }
    if (Test->Subset) {
        Params[Count].Id = TableCreateParameterKeysSubsetId;
        Params[Count].AsKeysSubset.Values = Probes;
        Params[Count].AsKeysSubset.NumberOfValues = ARRAYSIZE(Probes);
        Params[Count++].AsKeysSubset.ValueSizeInBytes = sizeof(ULONG);
    }
    if (Tune) {
        Params[Count].Id = TableCreateParameterTuneBestGraphOrderId;
        Params[Count++].AsTuneBestGraphOrder = Test->Order;
        if (Test->Slots == 5) {
            Params[Count].Id = TableCreateParameterBestGraphShortlistCountId;
            Params[Count++].AsULong = Test->Slots;
        }
    }
    Create.SizeOfStruct = sizeof(Create);
    Create.NumberOfElements = Count;
    Create.Params = Params;
    Result = PerfectHashContextInitializeRng(Context, &Flags, &Create);
    if (FAILED(Result)) {
        return Result;
    }
    Result = Context->Vtbl->CreateInstance(Context,
                                            NULL,
                                            &IID_PERFECT_HASH_TABLE,
                                            PPV(&Table));
    if (FAILED(Result)) {
        return Result;
    }
    LoadSeeds = GraphInterface.LoadNewSeeds;
    if (Replay) {
        ReplayInfo = Replay;
        GraphInterface.LoadNewSeeds = ReplaySeeds;
    }
    Result = Table->Vtbl->Create(
        Table,
        Context,
        PerfectHashChm01AlgorithmId,
        PerfectHashHashXorShiftMultiplyRXFunctionId,
        PerfectHashAndMaskFunctionId,
        Keys,
        &Flags,
        &Create
    );
    GraphInterface.LoadNewSeeds = LoadSeeds;
    ReplayInfo = NULL;
    if (Result == S_OK) {
        *TablePointer = Table;
    } else {
        RELEASE(Table);
    }
    return Result;
}

static
BOOLEAN
CheckIndexes(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PPERFECT_HASH_KEYS Keys
    )
{
    ULONG Index;
    ULONG Actual;
    PULONG Members = (PULONG)Keys->KeyArrayBaseAddress;

    for (Index = 0; Index < Keys->NumberOfKeys.LowPart; Index++) {
        if (Table->Vtbl->Index(Table, Members[Index], &Actual) != S_OK ||
            Actual != Index) {
            fprintf(stderr, "Lookup failed for key %u\n", (unsigned)Index);
            return FALSE;
        }
    }
    return TRUE;
}

static
BOOLEAN
CheckLegacySubset(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_KEYS Keys
    )
{
    TUNING_CASE Test = {
        1, 3, 64, TuneBestGraphOrderAuto, 0, 0, 0, 1, 0,
        BestCoverageTypeLowestNumberOfCacheLinesUsedByKeysSubsetId, FALSE
    };
    ULONG Index;
    ULONG SameLine = 0;
    ULONG SamePage = 0;
    ULONG SameLargePage = 0;
    ULONG Difference;
    ULARGE_INTEGER Pair;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PPERFECT_HASH_TABLE Table = NULL;
    BOOLEAN Passed = FALSE;

    //
    // This final trace includes two nonmembers. Zero hashes to identical
    // vertices. Count its shared line and page exactly once.
    //

    for (Index = 2; Index < ARRAYSIZE(Probes); Index++) {
        Probes[Index] = Values[Index * 2];
    }
    Probes[0] = 0;
    Probes[1] = 1;
    if (Solve(Context, Keys, &Test, Test.Primary, TRUE, NULL, &Table) != S_OK ||
        !CheckIndexes(Table, Keys)) {
        goto End;
    }
    if (Context->TuneFinalistCount < 2) {
        fprintf(stderr, "Nonmember trace needs two distinct finalists\n");
        goto End;
    }
    for (Index = 0; Index < ARRAYSIZE(Probes); Index++) {
        Pair.QuadPart = PhChm01HashPair32(Table,
                                         Probes[Index],
                                         &Table->TableInfoOnDisk->FirstSeed,
                                         Table->HashMask);
        Difference = (Pair.LowPart ^ Pair.HighPart) << ASSIGNED_SHIFT;
        SameLine += (Difference < CACHE_LINE_SIZE);
        SamePage += (Difference < PAGE_SIZE);
        SameLargePage += (Difference < LARGE_PAGE_SIZE);
    }
    Coverage = Table->Coverage;
    Passed = (SameLine != 0 &&
              Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine ==
                  SameLine &&
              Coverage->NumberOfKeysWithVerticesMappingToSamePage == SamePage &&
              Coverage->NumberOfKeysWithVerticesMappingToSameLargePage ==
                  SameLargePage &&
              Coverage->NumberOfCacheLinesUsedByKeysSubset ==
                  Coverage->NumberOfEndpointUsedCacheLines);

End:

    RELEASE(Table);
    return Passed;
}

static
BOOLEAN
CheckCase(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ PTUNING_CASE Test
    )
{
    HRESULT Result;
    ULONG Slot;
    ULONG Previous;
    ULONG Unique = 0;
    ULONG Expected = 0;
    ULONG Winner;
    BEST_GRAPH_SHORTLIST_ENTRY Reference[MAX_BEST_GRAPH_SHORTLIST] = { 0 };
    ULONG PrimarySeeds[MAX_NUMBER_OF_SEEDS] = { 0 };
    ULONGLONG PrimaryAttempt = 0;
    ULONGLONG BestScore = 0;
    TABLE_INFO_ON_DISK ScoreInfo = { 0 };
    SIZE_T Bytes;
    PTABLE_INFO_ON_DISK Info;
    PPERFECT_HASH_TABLE Table = NULL;
    PPERFECT_HASH_TABLE Other = NULL;
    BOOLEAN Passed = FALSE;
    COVERAGE_TYPE Type = Test->Primary;
#ifdef PH_HAS_RAWDOG_JIT
    PERFECT_HASH_TABLE_COMPILE_FLAGS Compile = { 0 };
#else
    UNREFERENCED_PARAMETER(Online);
#endif

    //
    // Replay exactly the same Philox stream for each standalone predicate.
    // Parallel workers may reach tied candidates in different orders.
    //

    if (Test->Workers == 1 || Test->WithScore) {
        for (Slot = 0; Slot < Test->Slots; Slot++) {
            COVERAGE_TYPE Rule = Test->WithScore && Slot == 1 ?
                                 BestCoverageTypeHighestScoreId :
                                 Predicates[Slot];

            if (Test->Workers > 1 && Slot != 1) {
                continue;
            }
            Result = Solve(Context, Keys, Test, Rule, FALSE, NULL, &Other);
            if (Result != S_OK || Context->TuneFinalistCount) {
                goto End;
            }
            Info = Other->TableInfoOnDisk;
            if (!Info || Info->NumberOfSeeds != 3) {
                goto End;
            }
            memcpy(Reference[Slot].Seeds, &Info->FirstSeed, 3 * sizeof(ULONG));
            if (Rule == BestCoverageTypeHighestScoreId) {
                BestScore = Other->State.CoverageUsesAssigned16 ?
                            Other->Coverage16->Score : Other->Coverage->Score;
            }
#define REFERENCE_FIELD(Name)                                    \
    Reference[Slot].Name = Other->State.CoverageUsesAssigned16 ? \
        Other->Coverage16->Name : Other->Coverage->Name

            REFERENCE_FIELD(WindowedEndpointCacheLines);
            REFERENCE_FIELD(WindowedEndpointPages);
            REFERENCE_FIELD(EndpointReadConcentration);
            REFERENCE_FIELD(NumberOfEndpointUsedCacheLines);
            REFERENCE_FIELD(SimulatedDtlbMisses);
#undef REFERENCE_FIELD
            RELEASE(Other);
        }
    }

    //
    // The fifth slot must see differing misses before its W256 tie break.
    //

    if (Test->Workers == 1 && Test->Asymmetric && !Test->Assigned16) {
        Result = Solve(Context, Keys, Test,
                       BestCoverageTypeHighestSimulatedDtlbMissesId,
                       FALSE, NULL, &Other);
        if (Result != S_OK || !Reference[4].SimulatedDtlbMisses ||
            Other->Coverage->SimulatedDtlbMisses <=
                Reference[4].SimulatedDtlbMisses) {
            fprintf(stderr, "Expected distinct nonzero DTLB miss counts\n");
            goto End;
        }
        RELEASE(Other);
    }
    if (Type == BestCoverageTypeHighestScoreId) {
        Result = Solve(Context, Keys, Test, Type, FALSE, NULL, &Other);
        if (Result != S_OK) {
            goto End;
        }
        memcpy(PrimarySeeds, &Other->TableInfoOnDisk->FirstSeed,
               3 * sizeof(ULONG));
        PrimaryAttempt = Other->State.CoverageUsesAssigned16 ?
                         Other->Coverage16->Attempt : Other->Coverage->Attempt;
        RELEASE(Other);
    }
    Context->SelectTuneWinner = Challenge ? SelectChallenger : NULL;
    Result = Solve(Context, Keys, Test, Type, TRUE, NULL, &Table);
    Context->SelectTuneWinner = NULL;
    if (Result != S_OK) {
        goto End;
    }
    Info = Table->TableInfoOnDisk;
    Winner = Context->TuneWinningSlot;
    if (!Info || Info->NumberOfSeeds != 3 ||
        Info->NumberOfAttempts != Test->Attempts ||
        Table->State.UsingAssigned16 != Test->Assigned16 ||
        Table->State.UsingFastRange != Test->FastRange ||
        Table->State.UsingBipartite != (Test->Bipartite || Test->FastRange) ||
        (Test->Asymmetric && Table->State.CoverageUsesAssigned16) ||
        Table->State.UsingAsymmetricBipartite != Test->Asymmetric ||
        Context->BestGraphShortlistCount != Test->Slots ||
        Context->TuneBestGraphOrder != Test->Order ||
        (Winner >= Test->Slots &&
         !(PrimaryAttempt && Winner == MAX_BEST_GRAPH_SHORTLIST))) {
        goto End;
    }
    Bytes = Info->NumberOfSeeds * sizeof(ULONG);
    for (Slot = 0; Slot < Test->Slots; Slot++) {
        PBEST_GRAPH_SHORTLIST_ENTRY Entry = &Context->Shortlist[Slot];

        //
        // An independent HighestScore solve has no endpoint summary.
        // Compare its winning seeds and exact integer score instead.
        //

        if (Test->Workers == 1 && Test->WithScore && Slot == 1) {
            if (!BestScore ||
                (ULONGLONG)Context->ShortlistThresholds[1] != BestScore ||
                memcmp(Reference[Slot].Seeds, Entry->Seeds, Bytes)) {
                fprintf(stderr, "Incorrect HighestScore finalist\n");
                goto End;
            }
        }
        if (!Entry->Attempt || !Entry->SolutionNumber ||
            Entry->Attempt > Test->Attempts ||
            Entry->SolutionNumber > Info->NumberOfSolutionsFound ||
            (Test->Workers == 1 && !(Test->WithScore && Slot == 1) &&
             (memcmp(Reference[Slot].Seeds, Entry->Seeds, Bytes) ||
              Entry->WindowedEndpointCacheLines !=
                  Reference[Slot].WindowedEndpointCacheLines ||
              Entry->WindowedEndpointPages !=
                  Reference[Slot].WindowedEndpointPages ||
              Entry->EndpointReadConcentration !=
                  Reference[Slot].EndpointReadConcentration ||
              Entry->NumberOfEndpointUsedCacheLines !=
                  Reference[Slot].NumberOfEndpointUsedCacheLines ||
              (Test->Slots == 5 && Entry->SimulatedDtlbMisses !=
                                   Reference[Slot].SimulatedDtlbMisses)))) {
            fprintf(stderr, "Invalid slot %u\n", (unsigned)Slot);
            goto End;
        }
        for (Previous = 0; Previous < Slot; Previous++) {
            if (!memcmp(Context->Shortlist[Previous].Seeds,
                        Entry->Seeds,
                        Bytes)) {
                break;
            }
        }
        if (Previous == Slot) {
            if (Challenge && Slot && (Challenge == 2 || Unique == 1)) {
                Expected = Slot;
            }
            Unique++;
        }
    }

#define FIELD(Name) (Table->State.CoverageUsesAssigned16 ?            \
                     Table->Coverage16->Name : Table->Coverage->Name)

    if (PrimaryAttempt) {
        for (Slot = 0; Slot < Test->Slots; Slot++) {
            if (!memcmp(Context->Shortlist[Slot].Seeds, PrimarySeeds, Bytes)) {
                break;
            }
        }
        if (Slot == Test->Slots) {
            Unique++;
        }
    }
    if (Challenge) {
        PBEST_GRAPH_SHORTLIST_ENTRY Entry = &Context->Shortlist[Expected];

        if (Unique < (Test->WithScore ? 2u : 3u) ||
            (Test->WithScore && Winner != 1) ||
            Winner != Expected || Context->TuneSpeedup != 2.0 ||
            Table->RngSeed != Entry->RngSeed ||
            Table->RngSubsequence != Entry->RngSubsequence ||
            Table->RngCurrentOffset != Entry->RngCurrentOffset) {
            fprintf(stderr, "Incorrect promotion %u of %u, slot %u vs %u\n",
                    (unsigned)Challenge, (unsigned)Unique,
                    (unsigned)Winner, (unsigned)Expected);
            goto End;
        }
    }
    if (Winner == MAX_BEST_GRAPH_SHORTLIST) {
        if (Context->TuneWinningAttempt != PrimaryAttempt ||
            memcmp(&Info->FirstSeed, PrimarySeeds, Bytes)) {
            goto End;
        }
    } else if (
        Context->TuneWinningAttempt != Context->Shortlist[Winner].Attempt ||
        FIELD(SolutionNumber) != Context->Shortlist[Winner].SolutionNumber ||
        memcmp(&Info->FirstSeed, Context->Shortlist[Winner].Seeds, Bytes)
    ) {
        goto End;
    }
    if (!FIELD(WindowedEndpointCacheLines) || !FIELD(WindowedEndpointPages) ||
        !FIELD(EndpointReadConcentration) ||
        Unique != Context->TuneFinalistCount ||
        (Test->Attempts == 1 && Unique != 1) ||
        ((Test->WithScore || Test->Workers == 1) &&
         Test->Attempts > 1 && Unique < 2) ||
        (Unique == 1) != (Context->TuneElapsedMicroseconds == 0) ||
        !(Context->TuneSpeedup >= 1.0) ||
        (Unique == 1 && Context->TuneSpeedup != 1.0) ||
        FIELD(Attempt) != Context->TuneWinningAttempt ||
        !CheckIndexes(Table, Keys)) {
        goto End;
    }
#undef FIELD

    //
    // Workers can publish tied scores in different orders. Replay the
    // actual score finalist before the next solve clears the shortlist.
    //

    if (Test->WithScore && Test->Workers > 1) {
        ULONGLONG ReplayScore;

        if ((ULONGLONG)Context->ShortlistThresholds[1] != BestScore) {
            fprintf(stderr, "Parallel search missed the maximum score\n");
            goto End;
        }
        ScoreInfo.NumberOfSeeds = Info->NumberOfSeeds;
        memcpy(&ScoreInfo.FirstSeed, Context->Shortlist[1].Seeds, Bytes);
        Result = Solve(Context, Keys, Test, BestCoverageTypeHighestScoreId,
                       FALSE, &ScoreInfo, &Other);
        if (Result != S_OK) {
            goto End;
        }
        ReplayScore = Other->State.CoverageUsesAssigned16 ?
                      Other->Coverage16->Score : Other->Coverage->Score;
        if (!BestScore || ReplayScore != BestScore) {
            fprintf(stderr, "Incorrect parallel score finalist\n");
            goto End;
        }
        RELEASE(Other);
    }

    //
    // Reuse the same context without tuning. A single seeded draw must
    // pass the solver's Verify() and reconstruct the exact winning array.
    //

    Result = Solve(Context, Keys, Test, Predicates[0], FALSE, Info, &Other);
    if (Result != S_OK || Context->TuneFinalistCount ||
        memcmp(&Other->TableInfoOnDisk->FirstSeed, &Info->FirstSeed, Bytes) ||
        Other->TableDataSizeInBytes != Table->TableDataSizeInBytes ||
        memcmp(Other->TableDataBaseAddress,
               Table->TableDataBaseAddress,
               (SIZE_T)Table->TableDataSizeInBytes)) {
        goto End;
    }
#ifdef PH_HAS_RAWDOG_JIT
    Compile.Jit = TRUE;
    Compile.JitBackendRawDog = TRUE;
    Result = Online->Vtbl->CompileTable(Online, Table, &Compile);
    if (Result != S_OK || !Table->Flags.JitEnabled ||
        !CheckIndexes(Table, Keys)) {
        goto End;
    }
#endif
    Passed = TRUE;

End:

    if (!Passed) {
        fprintf(stderr,
                "Shortlist failed: workers %u, slots %u, attempts %u, "
                "order %u, fast %u, 16-bit %u, asymmetric %u, subset %u, "
                "distinct %u, result %#x\n",
                (unsigned)Test->Workers, (unsigned)Test->Slots,
                (unsigned)Test->Attempts, (unsigned)Test->Order,
                (unsigned)Test->FastRange, (unsigned)Test->Assigned16,
                (unsigned)Test->Asymmetric, (unsigned)Test->Subset,
                (unsigned)Unique, (unsigned)Result);
    }
    RELEASE(Other);
    RELEASE(Table);
    return Passed;
}

INT
main(
    VOID
    )
{
    ULONG Index;
    HRESULT Result;
    BOOLEAN Passed = FALSE;
    PICLASSFACTORY Factory = NULL;
    PPERFECT_HASH_CONTEXT Context = NULL;
    PPERFECT_HASH_KEYS Keys = NULL;
    PPERFECT_HASH_ONLINE Online = NULL;
    PERFECT_HASH_KEYS_LOAD_FLAGS Load = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    TUNING_CASE Test = {
        1, 3, 1, TuneBestGraphOrderAuto, 0, 0, 0, 0, 0,
        BestCoverageTypeNullId, FALSE
    };
    TUNING_CASE Large = {
        1, 3, 16, TuneBestGraphOrderSorted, 0, 0, 0, 0, 0,
        BestCoverageTypeLowestWindowedEndpointCacheLinesId, FALSE
    };

    //
    // Both context entry points select the CSV schema before Table->Create.
    // A raw caller need only supply the score flag.
    //

    Flags.TuneBestGraphWithScore = TRUE;
    if (PerfectHashContextPrepareTableCreateFlags(&Flags, 0, 0, 0) != S_OK ||
        !Flags.TuneBestGraph || !Flags.FindBestGraph) {
        return 1;
    }

    if (!CheckBorrowedVertices()) {
        fprintf(stderr, "Incorrect lookup buffer or reset flags\n");
        return 1;
    }
    if (!CheckSelection()) {
        fprintf(stderr, "Incorrect timing noise guard\n");
        return 1;
    }
    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          PPV(&Factory));
    if (FAILED(Result)) {
        goto End;
    }
    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_CONTEXT,
                                           PPV(&Context));
    if (FAILED(Result)) {
        goto End;
    }
    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_ONLINE,
                                           PPV(&Online));
    if (FAILED(Result)) {
        goto End;
    }
    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_KEYS,
                                           PPV(&Keys));
    if (FAILED(Result)) {
        goto End;
    }
    for (Index = 0; Index < ARRAYSIZE(Values); Index++) {
        Values[Index] = (Index + 1) * 100003u;
    }
    for (Index = 0; Index < ARRAYSIZE(Probes); Index++) {
        Probes[Index] = Values[Index * 2];
    }
    Load.KeysAreSorted = TRUE;
    Result = PerfectHashKeysLoadFromArray(Keys,
                                          &Load,
                                          sizeof(ULONG),
                                          ARRAYSIZE(Values),
                                          Values);
    if (FAILED(Result) ||
        FAILED(PerfectHashContextInitializeLowMemoryMonitor(Context, FALSE)) ||
        !CheckProbeOrder() ||
        !CheckCase(Context, Keys, Online, &Test)) {
        goto End;
    }

    //
    // Force promotion of the score winner at both assignment widths,
    // then check real timing with one and eight workers.
    //

    Test.Attempts = 64;
    Test.WithScore = TRUE;
    Challenge = 1;
    for (Index = 0; Index < 2; Index++) {
        Test.Assigned16 = (Index != 0);
        if (!CheckCase(Context, Keys, Online, &Test)) {
            goto End;
        }
    }
    Challenge = 0;
    for (Index = 0; Index < 8; Index++) {
        Test.Workers = (Index & 1) ? 8 : 1;
        Test.Assigned16 = (Index & 2) != 0;
        Test.FastRange = (Index & 4) != 0;
        if (!CheckCase(Context, Keys, Online, &Test)) {
            goto End;
        }
    }

    //
    // Check the standalone HighestScore result when the 32-bit solver
    // narrows the table to 16 bits and Auto follows a supplied subset.
    //

    Test.Workers = 1;
    Test.Primary = Predicates[0];
    Test.FastRange = TRUE;
    Test.Assigned16 = TRUE;
    Test.Asymmetric = TRUE;
    Test.Subset = TRUE;
    Challenge = 1;
    if (!CheckCase(Context, Keys, Online, &Test)) {
        goto End;
    }
    Challenge = 0;
    Test.Asymmetric = FALSE;
    Test.Subset = FALSE;
    Test.WithScore = FALSE;
    Test.Assigned16 = FALSE;
    Test.FastRange = FALSE;
    Test.Primary = BestCoverageTypeHighestScoreId;
    if (!CheckCase(Context, Keys, Online, &Test)) {
        goto End;
    }
    Test.Assigned16 = TRUE;
    if (!CheckCase(Context, Keys, Online, &Test)) {
        goto End;
    }
    Test.Primary = Predicates[0];
    Test.Bipartite = TRUE;
    for (Index = 0; Index < 2; Index++) {
        Test.Assigned16 = (Index != 0);
        if (!CheckCase(Context, Keys, Online, &Test)) {
            goto End;
        }
    }
    Test.Bipartite = FALSE;
    for (Index = 0; Index < 32; Index++) {
        Test.Workers = (Index & 1) ? 8 : 1;
        Test.Assigned16 = (Index & 2) != 0;
        Test.FastRange = (Index & 4) != 0;
        Test.Subset = (Index >> 3) == 3;
        Test.Order = Test.Subset ? TuneBestGraphOrderAuto :
                     (PERFECT_HASH_TUNE_BEST_GRAPH_ORDER)(Index >> 3);
        Test.Asymmetric = Test.Subset && Test.FastRange;
        Test.Slots = Test.Subset ? 5 : 3;
        Test.Primary = Test.Subset ? Predicates[1] :
                       Test.Order == TuneBestGraphOrderAuto ?
                       BestCoverageTypeNullId : Predicates[0];
        if (!CheckCase(Context, Keys, Online, &Test)) {
            goto End;
        }
    }
    //
    // With W256 as primary, force both replay paths on a full stream.
    // The first challenger must be reconstructed again. The last one
    // already occupies the borrowed graph.
    //

    Test.Workers = 1;
    Test.Slots = 5;
    Test.Order = TuneBestGraphOrderAuto;
    Test.FastRange = TRUE;
    Test.Asymmetric = TRUE;
    Test.Assigned16 = FALSE;
    Test.Subset = FALSE;
    Test.Primary = Predicates[0];
    for (Challenge = 1; Challenge <= 2; Challenge++) {
        if (!CheckCase(Context, Keys, Online, &Test)) {
            goto End;
        }
    }
    Challenge = 0;

    //
    // Pass a descending trace with repeated members through the API.
    //

    for (Index = 0; Index < ARRAYSIZE(Probes); Index++) {
        Probes[Index] = Values[ARRAYSIZE(Values) - 1 - Index / 2];
    }
    Test.Subset = TRUE;
    if (!CheckCase(Context, Keys, Online, &Test)) {
        goto End;
    }
    if (!CheckLegacySubset(Context, Keys)) {
        fprintf(stderr, "Incorrect tuned subset coverage\n");
        goto End;
    }

    //
    // Force both challenger paths over the sorted probe limit, then
    // check random and mixed orders with real timing. The first three
    // draws suffice to separate window and concentration winners.
    //

    RELEASE(Keys);
    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_KEYS,
                                           PPV(&Keys));
    if (FAILED(Result)) {
        goto End;
    }
    for (Index = 0; Index < LARGE_KEY_COUNT; Index++) {
        ProbeKeys[Index] = Index + 1;
    }
    Result = PerfectHashKeysLoadFromArray(Keys, &Load, sizeof(ULONG),
                                          LARGE_KEY_COUNT, ProbeKeys);
    if (FAILED(Result)) {
        goto End;
    }
    for (Challenge = 1; Challenge <= 2; Challenge++) {
        if (!CheckCase(Context, Keys, Online, &Large)) {
            goto End;
        }
    }
    Challenge = 0;
    Large.Attempts = 3;
    Large.Order = TuneBestGraphOrderRandom;
    if (!CheckCase(Context, Keys, Online, &Large)) {
        goto End;
    }
    Large.Order = TuneBestGraphOrderAuto;
    Large.Primary = BestCoverageTypeNullId;
    Passed = CheckCase(Context, Keys, Online, &Large);

End:

    RELEASE(Keys);
    RELEASE(Online);
    RELEASE(Context);
    RELEASE(Factory);
    return Passed ? 0 : 1;
}

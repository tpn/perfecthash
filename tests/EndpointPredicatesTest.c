/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    EndpointPredicatesTest.c

Abstract:

    Recount endpoint reads independently for each successful Chm01 peel.
    Check the selected seeds and the coverage copied to the final table.

--*/

#include "stdafx.h"
#include <stdio.h>
#include <string.h>

extern GRAPH_VTBL GraphInterface;
extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

C_ASSERT(BestCoverageTypeLowestWindowedEndpointPagesId == 73);
C_ASSERT(BestCoverageTypeHighestWindowedEndpointPagesId == 74);
C_ASSERT(BestCoverageTypeHighestEndpointReadConcentrationId == 75);
C_ASSERT(BestCoverageTypeLowestEndpointReadConcentrationId == 76);
C_ASSERT(BestCoverageTypeLowestSimulatedDtlbMissesId == 77);
C_ASSERT(BestCoverageTypeHighestSimulatedDtlbMissesId == 78);

#define REPEATED_PROBES 65536u
#define MAX_DTLB_ENTRIES 256u

typedef PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID COVERAGE_TYPE;

typedef struct _ENDPOINT_CASE {
    ULONG Keys;
    ULONG Subset;
    ULONG FirstBank;
    ULONG SecondBank;
    ULONG Entries;
    BOOLEAN Emit16;
    BOOLEAN ForeignKeys;
    BOOLEAN StopAtOptimum;
    BOOLEAN Filter;
} ENDPOINT_CASE, *PENDPOINT_CASE;

typedef struct _REFERENCE_SCORE {
    DOUBLE Pages;
    DOUBLE Lines;
    DOUBLE Hardware;
    ULONGLONG Concentration;
    ULONGLONG Misses;
    ULONG Used;
    ULONG Same;
} REFERENCE_SCORE, *PREFERENCE_SCORE;

//
// Only one worker uses this executable's private graph vtable. Recount
// successful candidates even when the solver prunes them before Assign.
//

//
// Classic MultiplyShiftRX maps 0x80000000 to a self-loop when both
// multipliers are odd. The subset deltas make even draws subject to
// filtering. A periodic bypass restricted to odd draws cannot make
// progress toward a second solution.
//

static ENDPOINT_CASE EvenSeeds = {
    2048, 5, 0, 0, 0, FALSE, TRUE, FALSE, TRUE
};

static ENDPOINT_CASE LargePages = {
    777, 0, 8192, 262144, 16, FALSE, FALSE, TRUE, FALSE
};

static PENDPOINT_CASE Test;
static PGRAPH_ADD_KEYS OriginalAddKeys;
static ULONG PageSize;
static ULONG Subset[REPEATED_PROBES];
static ULONG BestSeeds[MAX_NUMBER_OF_SEEDS];
static REFERENCE_SCORE Best;
static ULONG Solutions;
static ULONG HashCalls;
static ULONG TieWins;
static BOOLEAN Failed;

static
DOUBLE
WindowMean(
    _In_reads_(2 * Count) PULONG Offsets,
    _In_ ULONG Count,
    _In_ ULONG Unit
    )
{
    static BYTE Seen[32768];
    ULONG Width = min(Count, 256u);
    ULONG Start = 0;
    ULONG Windows = 0;
    ULONG Distinct = 0;
    ULONG Index;
    ULONG Tag;

    for (;;) {
        memset(Seen, 0, sizeof(Seen));
        Windows++;
        for (Index = 2 * Start; Index < 2 * (Start + Width); Index++) {
            Tag = Offsets[Index] / Unit;
            if (!Seen[Tag]) {
                Seen[Tag] = TRUE;
                Distinct++;
            }
        }
        if (Start + Width == Count) {
            return (DOUBLE)Distinct / Windows;
        }
        Start = min(Start + 128u, Count - Width);
    }
}

static
ULONG
CountMisses(
    _In_reads_(Count) PULONG Offsets,
    _In_ ULONG Count,
    _In_ ULONG Capacity
    )
{
    ULONG Tags[MAX_DTLB_ENTRIES] = { 0 };
    ULONG Resident = 0;
    ULONG Misses = 0;
    ULONG Page;
    ULONG Position;
    ULONG Index;
    ULONG Pass;

    //
    // Literal move-to-front list, retained between warm and counted passes.
    //

    for (Pass = 0; Pass < 2; Pass++) {
        for (Index = 0; Index < Count; Index++) {
            Page = Offsets[Index] / PageSize;
            for (Position = 0; Position < Resident; Position++) {
                if (Tags[Position] == Page) {
                    break;
                }
            }
            if (Position == Resident) {
                Misses += Pass;
                if (Resident < Capacity) {
                    Resident++;
                } else {
                    Position--;
                }
            }
            memmove(&Tags[1], Tags, Position * sizeof(ULONG));
            Tags[0] = Page;
        }
    }
    return Misses;
}

static
_Success_(return != FALSE)
BOOLEAN
Recount(
    _In_ PGRAPH Graph,
    _Out_ PREFERENCE_SCORE Score
    )
{
    static ULONG Offsets[2 * REPEATED_PROBES];
    static ULONG Hits[32768];
    PPERFECT_HASH_TABLE Table = Graph->Context->Table;
    ULONG Count = Test->Subset ? Test->Subset : Test->Keys;
    ULONG Bytes = Test->Emit16 ? 2u : 4u;
    ULONG Capacity = Test->Entries ? Test->Entries : 64u;
    ULONG Lines = (Graph->NumberOfVertices * Bytes + 63u) / 64u;
    ULONG Index;
    ULONG Edge;
    ULONG First;
    ULONG Second;
    ULARGE_INTEGER Pair;

    memset(Score, 0, sizeof(*Score));
    if (Lines > ARRAYSIZE(Hits) || Count > ARRAYSIZE(Offsets) / 2 ||
        Capacity > MAX_DTLB_ENTRIES ||
        (Test->Subset == Test->Keys && Graph->NumberOfVertices != 64) ||
        (Test == &LargePages &&
         Graph->Info->EndpointPageShift != LARGE_PAGE_SHIFT) ||
        Graph->Context->BestCoverageDtlbEntries != Capacity) {
        return FALSE;
    }
    memset(Hits, 0, Lines * sizeof(ULONG));
    for (Index = 0; Index < Count; Index++) {
        Edge = (Test->Subset && Test->Subset != Test->Keys) ?
               2 * Index : Index;
        if (Test->Subset == REPEATED_PROBES) {
            Edge = 0;
        }
        if (Test->ForeignKeys) {
            //
            // For FastRange the compact hash packs the same two
            // vertices. Check it against the full-width hash.
            //

            Pair.QuadPart = PhChm01HashPair32(Table,
                                              Subset[Index],
                                              Graph->Seeds,
                                              Table->HashMask);
            First = Pair.LowPart;
            Second = Pair.HighPart;
        } else if (IsUsingAssigned16(Graph)) {
            First = Graph->Vertex16Pairs[Edge].Vertex1;
            Second = Graph->Vertex16Pairs[Edge].Vertex2;
        } else {
            First = Graph->VertexPairs[Edge].Vertex1;
            Second = Graph->VertexPairs[Edge].Vertex2;
        }
        if (First >= Graph->NumberOfVertices ||
            Second >= Graph->NumberOfVertices ||
            (Test->FirstBank &&
             (First >= Table->Bank1Elements ||
              Second < Table->Bank1Elements))) {
            return FALSE;
        }
        First *= Bytes;
        Second *= Bytes;
        Offsets[2 * Index] = First;
        Offsets[2 * Index + 1] = Second;
        Hits[First / 64]++;
        Hits[Second / 64]++;
        Score->Same += (First / 64 == Second / 64);
    }
    for (Index = 0; Index < Lines; Index++) {
        Score->Used += (Hits[Index] != 0);
        Score->Concentration += (ULONGLONG)Hits[Index] * Hits[Index];
    }
    Score->Pages = WindowMean(Offsets, Count, PageSize);
    Score->Lines = WindowMean(Offsets, Count, 64);
    Score->Misses = CountMisses(Offsets, Count * 2, Capacity);
    if (Lines <= PH_ENDPOINT_L2_NUM_SETS) {
        DOUBLE Expected = (2.0 * Count) / Lines;
        DOUBLE ChiSquare = 0.0;

        for (Index = 0; Index < Lines; Index++) {
            DOUBLE Diff = (DOUBLE)Hits[Index] - Expected;

            ChiSquare += Diff * Diff / Expected;
        }
        Score->Hardware = 4.0 * Score->Same +
                          20.0 * (2.0 * min(Count, 256u) - Score->Lines) +
                          0.5 * (Lines - Score->Used) -
                          150.0 * max(0.0, ChiSquare / Lines - 2.2);
    }
    return TRUE;
}

static
BOOLEAN
IsBetter(
    _In_ COVERAGE_TYPE Type,
    _In_ PREFERENCE_SCORE Candidate
    )
{
    if (!Solutions) {
        return TRUE;
    }
    switch ((ULONG)Type) {
        case BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId:
        case BestCoverageTypeHighestNumberOfEndpointEmptyCacheLinesId:
            return Candidate->Used < Best.Used;
        case BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId:
        case BestCoverageTypeLowestNumberOfEndpointEmptyCacheLinesId:
            return Candidate->Used > Best.Used;
        case BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId:
            return Candidate->Same > Best.Same;
        case BestCoverageTypeLowestNumberOfKeysWithVerticesMappingToSameCacheLineId:
            return Candidate->Same < Best.Same;
        case BestCoverageTypeHighestWindowedEndpointCacheLinesId:
            return Candidate->Lines > Best.Lines;
        case BestCoverageTypeHighestHardwareLocalityScoreId:
            return Candidate->Hardware > Best.Hardware;
        case BestCoverageTypeLowestHardwareLocalityScoreId:
            return Candidate->Hardware < Best.Hardware;
        case BestCoverageTypeLowestWindowedEndpointPagesId:
            if (Candidate->Pages != Best.Pages) {
                return Candidate->Pages < Best.Pages;
            }
            break;
        case BestCoverageTypeLowestSimulatedDtlbMissesId:
            if (Candidate->Misses != Best.Misses) {
                return Candidate->Misses < Best.Misses;
            }
            break;
        case BestCoverageTypeHighestWindowedEndpointPagesId:
            return Candidate->Pages > Best.Pages;
        case BestCoverageTypeHighestSimulatedDtlbMissesId:
            return Candidate->Misses > Best.Misses;
        case BestCoverageTypeHighestEndpointReadConcentrationId:
            return Candidate->Concentration > Best.Concentration;
        case BestCoverageTypeLowestEndpointReadConcentrationId:
            return Candidate->Concentration < Best.Concentration;
        case BestCoverageTypeLowestWindowedEndpointCacheLinesId:
            return Candidate->Lines < Best.Lines;
        default:
            Failed = TRUE;
            return FALSE;
    }
    if (Candidate->Lines < Best.Lines) {
        TieWins++;
        return TRUE;
    }
    return FALSE;
}

static
HRESULT
STDAPICALLTYPE
CountAddKeys(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys
    )
{
    HashCalls++;
    return OriginalAddKeys(Graph, NumberOfKeys, Keys);
}

static
HRESULT
STDAPICALLTYPE
ObserveSolve(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    HRESULT Result;
    ULONG PreviousCalls = HashCalls;
    REFERENCE_SCORE Score;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    BOOLEAN CheckFilter;
    BOOLEAN ExpectSkip = FALSE;

    //
    // Force known strides after a winner. Multiplying the key delta
    // 100003 by Seed1 gives 0x01000067 or 0x66000001. Rotating right
    // by 8 makes the first stride long and the second short. Without
    // rotation (MultiplyShiftRX) their roles reverse. Both exceed four
    // lines. Only the long stride exceeds four pages for all base page
    // sizes from 4 through 64 KiB. Seed2 gives 0x66666667, always long.
    //

    CheckFilter = (Test->Filter && Test->FirstBank && Solutions &&
                   (Graph->Attempt & 15u) < 12u);
    if (CheckFilter) {
        BOOLEAN Odd = (Graph->Attempt & 1u) != 0;
        BOOLEAN Rotate = (Context->Table->HashFunctionId ==
                          PerfectHashHashMultiplyShiftRFunctionId);

        Graph->Seed1 = Odd ? 0x31b36f6du : 0x76425d0bu;
        Graph->Seed2 = 0x0c27d16du;
        Graph->Seed3Bytes.Byte1 = 8;
        Graph->Seed3Bytes.Byte2 = 8;
        ExpectSkip = (Context->BestCoverageType ==
                      BestCoverageTypeLowestWindowedEndpointCacheLinesId ||
                      Odd == Rotate);
    }
    OriginalAddKeys = Graph->Vtbl->AddKeys;
    Graph->Vtbl->AddKeys = CountAddKeys;
    Result = GraphSolve(Graph, NewGraph);
    Graph->Vtbl->AddKeys = OriginalAddKeys;
    if (CheckFilter && (HashCalls == PreviousCalls) != ExpectSkip) {
        Failed = TRUE;
    }
    if (HashCalls == PreviousCalls &&
        (!Test->Filter || !Solutions || (Graph->Attempt & 15u) >= 12u)) {
        Failed = TRUE;
    }
    if (Test->Filter && Test != &EvenSeeds &&
        (Graph->Info->KeyDeltas[0] != 100003u ||
         Graph->Info->KeyDeltaCounts[0] != Test->Keys - 1 ||
         Graph->Info->KeyDeltaCounts[1])) {
        Failed = TRUE;
    }
    if (Context->FinishedCount > Solutions) {
        if (!Recount(Graph, &Score)) {
            Failed = TRUE;
        } else if (IsBetter(Context->BestCoverageType, &Score)) {
            Best = Score;
            memcpy(BestSeeds, Graph->Seeds, sizeof(BestSeeds));
        }
        Solutions++;
    }
    return Result;
}

static
BOOLEAN
CheckWinner(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ COVERAGE_TYPE Type,
    _In_ ULONG Budget
    )
{
    PTABLE_INFO_ON_DISK Info = Table->TableInfoOnDisk;
    BOOLEAN Solver16 = (Test->Emit16 && Test->Keys <= 32767);

#define FIELD(Name) (Solver16 ? Table->Coverage16->Name : Table->Coverage->Name)

    if (!Info || !Info->NumberOfSeeds ||
        Info->NumberOfSeeds > ARRAYSIZE(BestSeeds) ||
        memcmp(BestSeeds,
               &Info->FirstSeed,
               Info->NumberOfSeeds * sizeof(ULONG)) ||
        (Test == &EvenSeeds && Info->NumberOfTableElements.QuadPart != 131072) ||
        Info->NumberOfSolutionsFound != Solutions ||
        Table->State.UsingAssigned16 != Test->Emit16 ||
        Table->State.CoverageUsesAssigned16 != Solver16 ||
        (Test->FirstBank && !Table->State.UsingAsymmetricBipartite) ||
        FIELD(NumberOfEndpointUsedCacheLines) != Best.Used ||
        FIELD(NumberOfKeysWithVerticesMappingToSameCacheLine) != Best.Same ||
        FIELD(WindowedEndpointCacheLines) != Best.Lines ||
        FIELD(EndpointReadConcentration) != Best.Concentration ||
        FIELD(WindowedEndpointPages) != Best.Pages ||
        FIELD(SimulatedDtlbMisses) != Best.Misses) {
        return FALSE;
    }
#undef FIELD

    if (Test == &EvenSeeds) {
        return (Solutions == 2 && Info->NumberOfAttempts < Budget &&
                HashCalls < Info->NumberOfAttempts);
    }
    if (Test->StopAtOptimum) {
        if (Best.Misses ||
            (Test == &LargePages && Best.Pages != 1.0) ||
            (Test->Subset == Test->Keys &&
             (Best.Lines != 2.0 || Best.Pages != 1.0))) {
            return FALSE;
        }
        if (Test->Subset == REPEATED_PROBES) {
            //
            // Each disjoint bank receives all N probes on a single line.
            // The ceiling must be evaluated and copied at 64-bit width.
            //

            if (Best.Concentration !=
                2ULL * REPEATED_PROBES * REPEATED_PROBES) {
                return FALSE;
            }
        }
        return (Solutions == 1 && Info->NumberOfAttempts < Budget);
    }
    if (Test->Subset == 31 &&
        (Type == BestCoverageTypeLowestWindowedEndpointPagesId ||
         Type == BestCoverageTypeLowestSimulatedDtlbMissesId) && !TieWins) {
        return FALSE;
    }
    return (Solutions > 1 && Info->NumberOfAttempts == Budget &&
            (Test->Filter ? HashCalls < Budget : HashCalls == Budget));
}

static
BOOLEAN
Search(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ COVERAGE_TYPE Type,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID Hash
    )
{
    static ULONG Keys[35000];
    static ULONG Seeds[3] = { 1, 0, 0 };
    ULONG Index;
    ULONG Count = 0;
    ULONG Budget = Test->Filter && !Test->FirstBank ? 256u : 64u;
    HRESULT Result;
    BOOLEAN Passed;
    PGRAPH_SOLVE OriginalSolve;
    PPERFECT_HASH_TABLE Table = NULL;
    PERFECT_HASH_KEYS_LOAD_FLAGS Load = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[16] = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };

    for (Index = 0; Index < Test->Keys; Index++) {
        Keys[Index] = (Index + 1) * 100003u;
    }
    for (Index = 0; Index < Test->Subset; Index++) {
        ULONG Edge = Test->Subset == Test->Keys ? Index : 2 * Index;

        Subset[Index] = Test->Subset == REPEATED_PROBES ?
                        Keys[0] : Keys[Edge] + Test->ForeignKeys;
    }
    if (Test == &EvenSeeds) {
        static const ULONG Probes[] = { 1, 2, 258, 65794, 16843010 };

        for (Index = 0; Index < Test->Keys - 1; Index++) {
            Keys[Index] = Index + 1;
        }
        Keys[Index] = 0x80000000u;
        memcpy(Subset, Probes, sizeof(Probes));
    }
    Load.KeysAreSorted = TRUE;
    Flags.Quiet = TRUE;
    Flags.HashAllKeysFirst = TRUE;
    Flags.FindBestGraph = TRUE;
    Flags.DoNotTryUseHash16Impl = !Test->Emit16;
    Flags.UseKeyDeltaPreFilter = Test->Filter;
    Flags.TryLargePagesForTableData = (Test == &LargePages);

    Params[Count].Id = TableCreateParameterGraphImplId;
    Params[Count++].AsULong = 3;
    Params[Count].Id = TableCreateParameterRngId;
    Params[Count++].AsRngId = PerfectHashRngPhilox43210Id;
    Params[Count].Id = TableCreateParameterRngSeedId;
    Params[Count++].AsULongLong = 0x2021050819811025ULL;
    Params[Count].Id = TableCreateParameterMinNumberOfKeysForFindBestGraphId;
    Params[Count++].AsULong = 1;
    Params[Count].Id = TableCreateParameterBestCoverageTypeId;
    Params[Count++].AsBestCoverageType = Type;
    Params[Count].Id = TableCreateParameterBestCoverageAttemptsId;
    Params[Count++].AsULongLong = Budget;
    Params[Count].Id = (Test->StopAtOptimum || Test == &EvenSeeds) ?
                       TableCreateParameterMaxAttemptsId :
                       TableCreateParameterFixedAttemptsId;
    Params[Count++].AsULong = Budget;
    if (Test == &EvenSeeds) {
        Params[Count].Id = TableCreateParameterTableElementsId;
        Params[Count++].AsULongLong = 131072;
        Params[Count].Id = TableCreateParameterTargetNumberOfSolutionsId;
        Params[Count++].AsULong = 2;
        Params[Count].Id = TableCreateParameterSeedsId;
        Params[Count].AsValueArray.Values = Seeds;
        Params[Count].AsValueArray.NumberOfValues = ARRAYSIZE(Seeds);
        Params[Count++].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
    }
    if (Test->FirstBank) {
        Params[Count].Id = TableCreateParameterFastRangeBank1ElementsId;
        Params[Count++].AsULong = Test->FirstBank;
        Params[Count].Id = TableCreateParameterFastRangeBank2ElementsId;
        Params[Count++].AsULong = Test->SecondBank;
    }
    if (Test->Entries) {
        Params[Count].Id = TableCreateParameterBestCoverageDtlbEntriesId;
        Params[Count++].AsULong = Test->Entries;
    }
    if (Test->Subset) {
        Params[Count].Id = TableCreateParameterKeysSubsetId;
        Params[Count].AsKeysSubset.Values = Subset;
        Params[Count].AsKeysSubset.ValueSizeInBytes = sizeof(ULONG);
        Params[Count++].AsKeysSubset.NumberOfValues = Test->Subset;
    }
    ASSERT(Count <= ARRAYSIZE(Params));
    Create.SizeOfStruct = sizeof(Create);
    Create.NumberOfElements = Count;
    Create.Params = Params;

    Failed = FALSE;
    Solutions = HashCalls = TieWins = 0;
    OriginalSolve = GraphInterface.Solve;
    GraphInterface.Solve = ObserveSolve;
    Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
        Online,
        PerfectHashChm01AlgorithmId,
        Hash,
        PerfectHashAndMaskFunctionId,
        sizeof(ULONG),
        Test->Keys,
        Keys,
        &Load,
        &Flags,
        &Create,
        1,
        &Table
    );
    GraphInterface.Solve = OriginalSolve;
    Passed = (Result == S_OK && Table && !Failed &&
              CheckWinner(Table, Type, Budget));
    if (!Passed) {
        fprintf(stderr,
                "Predicate %u, hash %u, keys %u, subset %u, entries %u, "
                "solutions %u, hashes %u, tie wins %u, result %#x\n",
                (unsigned)Type, (unsigned)Hash,
                (unsigned)Test->Keys, (unsigned)Test->Subset,
                (unsigned)Test->Entries, (unsigned)Solutions,
                (unsigned)HashCalls, (unsigned)TieWins, (unsigned)Result);
    }
    if (Table) {
        Table->Vtbl->Release(Table);
    }
    return Passed;
}

INT
main(
    VOID
    )
{
    static ENDPOINT_CASE Cases[] = {
        // Keys, subset, banks, DTLB, emit16, foreign, optimum, filter.
        { 777, 31, 0, 0, 0, TRUE, FALSE, FALSE, FALSE },
        { 777, 0, 0, 0, 0, FALSE, FALSE, FALSE, FALSE },
        { 777, 317, 8192, 32768, 16, TRUE, FALSE, FALSE, FALSE },
        { 777, 317, 8192, 32800, 16, TRUE, TRUE, FALSE, FALSE },
        { 35000, 317, 24576, 131072, 16, TRUE, TRUE, FALSE, FALSE },
        { 777, 0, 8192, 262144, 256, FALSE, FALSE, FALSE, FALSE },
        { 777, 0, 0, 0, 0, TRUE, FALSE, TRUE, FALSE },

        //
        // The table spans more than 16 pages even on 64 KiB hosts.
        // Two probes can visit at most four of those pages.
        //

        { 777, 2, 8192, 262144, 16, FALSE, FALSE, TRUE, FALSE },
        { 777, REPEATED_PROBES, 8192, 262144, 16, FALSE, FALSE, TRUE, FALSE },
        { 32, 32, 0, 0, 0, TRUE, FALSE, TRUE, FALSE },
        { 777, REPEATED_PROBES, 8192, 32768, 0, TRUE, FALSE, TRUE, FALSE },
        { 4095, 0, 0, 0, 0, FALSE, FALSE, FALSE, TRUE },
        { 777, 0, 196608, 245760, 16, FALSE, FALSE, FALSE, TRUE }
    };
    SYSTEM_INFO SystemInfo;
    PICLASSFACTORY Factory;
    PPERFECT_HASH_ONLINE Online;
    ULONG Index;
    ULONG Id;
    HRESULT Result;
    BOOLEAN Passed = TRUE;

    GetSystemInfo(&SystemInfo);
    PageSize = SystemInfo.dwPageSize;
    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          PPV(&Factory));
    if (FAILED(Result)) {
        return 1;
    }
    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_ONLINE,
                                           PPV(&Online));
    Factory->Vtbl->Release(Factory);
    if (FAILED(Result)) {
        return 1;
    }
    for (Index = 0; Passed && Index < ARRAYSIZE(Cases); Index++) {
        Test = &Cases[Index];
        if (Test->Subset == Test->Keys) {
            //
            // A forest of 32 distinct edges spans at least 33 vertices.
            // Both lines are unavoidable even as a page tie-breaker.
            //

            Passed = Search(
                Online,
                BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                PerfectHashHashXorShiftMultiplyRXFunctionId
            ) && Search(Online,
                        BestCoverageTypeLowestWindowedEndpointPagesId,
                        PerfectHashHashXorShiftMultiplyRXFunctionId);
        } else if (Test->Subset == REPEATED_PROBES && Test->Emit16) {
            Passed = Search(
                Online,
                BestCoverageTypeHighestEndpointReadConcentrationId,
                PerfectHashHashXorShiftMultiplyRXFunctionId
            );
        } else if (Test->Filter) {
            static const PERFECT_HASH_HASH_FUNCTION_ID Hashes[] = {
                PerfectHashHashMultiplyShiftRFunctionId,
                PerfectHashHashMultiplyShiftRXFunctionId
            };
            ULONG Slot;
            ULONG Count = Test->FirstBank ? (ULONG)ARRAYSIZE(Hashes) : 1;

            for (Slot = 0; Passed && Slot < Count; Slot++) {
                Passed = Search(
                    Online,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    Hashes[Slot]
                );
                if (Passed && Test->FirstBank) {
                    Passed = Search(
                        Online,
                        BestCoverageTypeLowestWindowedEndpointPagesId,
                        Hashes[Slot]
                    );
                }
            }
        } else {
            Id = Test->StopAtOptimum ? 77 : (Test->Subset == 31 ? 63 : 73);
            for (; Passed && Id <= 78; Id++) {
                Passed = Search(Online,
                                (COVERAGE_TYPE)Id,
                                PerfectHashHashXorShiftMultiplyRXFunctionId);
            }
        }
    }
    if (Passed) {
        Test = &EvenSeeds;
        Passed = Search(Online,
                        BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                        PerfectHashHashMultiplyShiftRXFunctionId);
    }
    if (Passed) {
        Test = &LargePages;
        PageSize = 1u << LARGE_PAGE_SHIFT;
        Passed = Search(Online,
                        BestCoverageTypeLowestSimulatedDtlbMissesId,
                        PerfectHashHashXorShiftMultiplyRXFunctionId);
    }
    Online->Vtbl->Release(Online);
    return Passed ? 0 : 1;
}

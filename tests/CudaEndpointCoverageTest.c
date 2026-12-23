/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaEndpointCoverageTest.c

Abstract:

    Replay a ranked Chm02 Philox search on Chm01. Compare every draw,
    promotion and tie, and all endpoint fields on the selected table.

--*/

#include "stdafx.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef PH_WINDOWS
#include <unistd.h>
#endif

extern GRAPH_VTBL GraphInterface;
extern GRAPH_CU_VTBL GraphCuInterface;
extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

extern
int
SelectChm02TestDevice(
    _In_ int Workers,
    _Out_ int *Ordinal
    );

typedef PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID COVERAGE_TYPE;

typedef struct _GEOMETRY {
    ULONG FirstBank;
    ULONG SecondBank;
    ULONG Subset;
    BOOLEAN FastRange;
    BOOLEAN Emit16;
} GEOMETRY, *PGEOMETRY;

typedef struct _DRAW {
    ULONG Seeds[MAX_NUMBER_OF_SEEDS];
    LONG NewBest;
    LONG EqualBest;
    LONGLONG Solutions;
} DRAW, *PDRAW;

//
// A single solver owns this executable's private vtable probes. Exercise
// one full wide packet and a partial tail beyond the widening threshold.
//

#define FIRST_PACKET 13u
#define WIDE_BUDGET (FIRST_PACKET + PH_CU_WIDEN_AFTER_ATTEMPTS + \
                     PH_CU_MAX_WIDE_CANDIDATES + 7u)
static DRAW Reference[WIDE_BUDGET];
static ULONG Keys[777];
static ULONG Subset[65536];
static ULONG Device;
static ULONG Draws;
static ULONG Assignments;
static ULONG Widest;
static ULONG Limit;
static ULONG DtlbEntries = 16;
static ULONGLONG Misses;
static BOOLEAN Mixed;
static BOOLEAN CpuWinner;
static volatile LONG AssignmentPhase;
static BOOLEAN HideWide;
static BOOLEAN CanBatch;
static BOOLEAN Gpu;
static PGRAPH_RESET Reset;
static PGRAPH_ASSIGN Assign;

//
// Chm02 reserves odd subsequences for GPU draws. Reinitialize only the
// CPU oracle, leaving normalization and the logical attempt unchanged.
//

static
HRESULT
STDAPICALLTYPE
PairedSeeds(
    _In_ PGRAPH Graph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PRNG Rng = Graph->Rng;
    HRESULT Result;

    Result = Rng->Vtbl->InitializePseudo(Rng,
                                         Context->RngId,
                                         &Context->RngFlags,
                                         Context->RngSeed,
                                         Context->RngSubsequence +
                                             2 * Graph->Attempt - 1,
                                         Context->RngOffset);
    return FAILED(Result) ? Result : GraphLoadNewSeeds(Graph);
}

static
HRESULT
STDAPICALLTYPE
ObserveReset(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PPH_CU_RUNTIME_CONTEXT Runtime = Graph->Context->CuRuntimeContext;
    PPH_CU_LAUNCH_BATCH Launch = Runtime->LaunchWideBatch;

    if (CpuWinner) {
        return PH_S_GRAPH_SOLVING_STOPPED;
    }
    if (HideWide) {
        Runtime->LaunchWideBatch = NULL;
    }
    Result = Reset(Graph);
    Runtime->LaunchWideBatch = Launch;
    if (Result == PH_S_CONTINUE_GRAPH_SOLVING && Runtime->Current) {
        if (Runtime->Cursor == 1 &&
            (Graph->Attempt + Runtime->Available - 1 > Limit ||
             (!Graph->Context->FinishedCount &&
              Graph->Attempt + Runtime->Available - 1 >
                  Graph->Context->ResizeTableThreshold))) {
            return E_UNEXPECTED;
        }
        Widest = max(Widest, Runtime->Available);
    }
    return Result;
}

//
// Hold the CPU worker until the GPU has claimed the limiting solution.
// Its real Chm02 reset must fail to reserve another attempt before the
// GPU can finish assigning and publish the stop.
//

static
BOOLEAN
WaitForPhase(
    _In_ LONG Phase
    )
{
    ULONGLONG Start = GetTickCount64();

    while (InterlockedCompareExchange(&AssignmentPhase, 0, 0) != Phase) {
        if (GetTickCount64() - Start > 10000) {
            return FALSE;
        }
#ifdef PH_WINDOWS
        Sleep(1);
#else
        usleep(1000);
#endif
    }
    return TRUE;
}

static
HRESULT
STDAPICALLTYPE
ReserveDuringAssign(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;

    if (!WaitForPhase(1)) {
        return E_UNEXPECTED;
    }
    Result = GraphReset(Graph);
    InterlockedIncrement(&AssignmentPhase);
    return Result == PH_S_GRAPH_SOLVING_STOPPED ? Result : E_UNEXPECTED;
}

static
HRESULT
STDAPICALLTYPE
ObserveAssign(
    _In_ PGRAPH Graph
    )
{
    Assignments++;
    if (Mixed) {
        InterlockedIncrement(&AssignmentPhase);
        if (!WaitForPhase(2)) {
            return E_UNEXPECTED;
        }
    }
    return Assign(Graph);
}

static
HRESULT
STDAPICALLTYPE
ObserveSolve(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    HRESULT Result;
    PDRAW Draw;
    SIZE_T Bytes;
    BOOLEAN DeviceGraph = Gpu && !CpuWinner;

    if (Draws >= Limit || Graph->Attempt != Draws + 1 ||
        IsCuGraph(Graph) != DeviceGraph || !FindBestMemoryCoverage(Context) ||
        (DeviceGraph && !Graph->CuDeviceVertexPairs) ||
        (Gpu && CpuWinner &&
         (Context->AlgorithmId != PerfectHashChm02AlgorithmId ||
          Context->NumberOfCpuThreads != 1 || Context->CuConcurrency != 1))) {
        return E_UNEXPECTED;
    }

    Draw = &Reference[Draws++];
    Result = GraphSolve(Graph, NewGraph);
    Bytes = Graph->NumberOfSeeds * sizeof(ULONG);
    if (!Gpu) {
        memcpy(Draw->Seeds, Graph->Seeds, Bytes);
        Draw->NewBest = Context->NewBestGraphCount;
        Draw->EqualBest = Context->EqualBestGraphCount;
        Draw->Solutions = Context->FinishedCount;
    } else if (Context->BestCoverageType != BestCoverageTypeHighestRankId &&
               (memcmp(Draw->Seeds, Graph->Seeds, Bytes) ||
                Draw->NewBest != Context->NewBestGraphCount ||
                Draw->EqualBest != Context->EqualBestGraphCount ||
                Draw->Solutions != Context->FinishedCount)) {
        fprintf(stderr, "Chm02 diverged on draw %u, new %d/%d, equal %d/%d, "
                "solutions %u/%u\n", (unsigned)Draws,
                (int)Context->NewBestGraphCount, (int)Draw->NewBest,
                (int)Context->EqualBestGraphCount, (int)Draw->EqualBest,
                (unsigned)Context->FinishedCount, (unsigned)Draw->Solutions);
        return E_UNEXPECTED;
    }
    return Result;
}

static
BOOLEAN
Search(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ PGEOMETRY Test,
    _In_ COVERAGE_TYPE Type,
    _In_ BOOLEAN Fixed,
    _In_ ULONG Target,
    _Out_ PPERFECT_HASH_TABLE *Table
    )
{
    ULONG Count = 0;
    HRESULT Result;
    PTABLE_INFO_ON_DISK Info;
    BOOLEAN Narrow = (Test->Emit16 &&
                      Test->FirstBank + Test->SecondBank <= 65536);
    PERFECT_HASH_KEYS_LOAD_FLAGS Load = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[16] = { 0 };

    Flags.Quiet = TRUE;
    Flags.FindBestGraph = TRUE;
    Flags.HashAllKeysFirst = TRUE;
    Flags.UseFastRange = Test->FastRange;
    Flags.DoNotTryUseHash16Impl = !Test->Emit16;
    Load.KeysAreSorted = TRUE;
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
    Params[Count].Id = Fixed ? TableCreateParameterFixedAttemptsId :
                               TableCreateParameterMaxAttemptsId;
    Params[Count++].AsULong = Limit;
    Params[Count].Id = TableCreateParameterAttemptsBeforeTableResizeId;
    Params[Count++].AsULong = Limit == WIDE_BUDGET ? FIRST_PACKET : 512;
    Params[Count].Id = TableCreateParameterBestCoverageAttemptsId;
    Params[Count++].AsULongLong = max(Limit, 512u);
    if (Type == BestCoverageTypeHighestRankId) {
        Params[Count].Id = TableCreateParameterBestCoverageTargetValueId;
        Params[Count++].AsDouble = 2.0;
    } else {
        if (DtlbEntries != DEFAULT_BEST_COVERAGE_DTLB_ENTRIES) {
            Params[Count].Id = TableCreateParameterBestCoverageDtlbEntriesId;
            Params[Count++].AsULong = DtlbEntries;
        }
        Params[Count].Id = TableCreateParameterRngSubsequenceId;
        Params[Count++].AsULongLong = 19;
    }
    if (Target) {
        Params[Count].Id = TableCreateParameterTargetNumberOfSolutionsId;
        Params[Count++].AsULong = Target;
    }
    if (Test->FirstBank) {
        Params[Count].Id = TableCreateParameterFastRangeBank1ElementsId;
        Params[Count++].AsULong = Test->FirstBank;
        Params[Count].Id = TableCreateParameterFastRangeBank2ElementsId;
        Params[Count++].AsULong = Test->SecondBank;
    }
    if (Test->Subset) {
        Params[Count].Id = TableCreateParameterKeysSubsetId;
        Params[Count].AsKeysSubset.Values = Subset;
        Params[Count].AsKeysSubset.ValueSizeInBytes = sizeof(ULONG);
        Params[Count++].AsKeysSubset.NumberOfValues = Test->Subset;
    }
    if (Gpu) {
        Params[Count].Id = TableCreateParameterCuConcurrencyId;
        Params[Count++].AsULong = 1;
        Params[Count].Id = TableCreateParameterCuDevicesId;
        Params[Count].AsValueArray.Values = &Device;
        Params[Count].AsValueArray.NumberOfValues = 1;
        Params[Count++].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
    }
    Create.SizeOfStruct = sizeof(Create);
    Create.Params = Params;
    Create.NumberOfElements = Count;
    Draws = Assignments = Widest = 0;

    Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
        Online,
        Gpu ? PerfectHashChm02AlgorithmId : PerfectHashChm01AlgorithmId,
        PerfectHashHashXorShiftMultiplyRXFunctionId,
        PerfectHashAndMaskFunctionId,
        sizeof(ULONG),
        ARRAYSIZE(Keys),
        Keys,
        &Load,
        &Flags,
        &Create,
        Gpu && (Mixed || CpuWinner) ? 2 : 1,
        Table
    );
    if (Result != S_OK || !*Table || !(*Table)->TableInfoOnDisk) {
        fprintf(stderr, "Create failed with %#x after %u draws\n",
                (unsigned)Result, (unsigned)Draws);
        return FALSE;
    }
    Info = (*Table)->TableInfoOnDisk;
    if (Type == BestCoverageTypeHighestRankId || Limit == WIDE_BUDGET) {
        printf("Chm0%u %u-bit %s %u, target %u, draws %u, solutions %u, "
               "GPU assignments %u, widest packet %u\n",
               Gpu ? 2u : 1u, Narrow ? 16u : 32u, Fixed ? "fixed" : "max",
               (unsigned)Limit, (unsigned)Target, (unsigned)Draws,
               (unsigned)Info->NumberOfSolutionsFound,
               (unsigned)Assignments, (unsigned)Widest);
    }
    if (!Draws || Info->NumberOfAttempts != Draws ||
        Info->NumberOfTableResizeEvents || !Info->NumberOfSolutionsFound ||
        (*Table)->State.UsingAssigned16 != Test->Emit16 ||
        (*Table)->State.CoverageUsesAssigned16 != Narrow ||
        (*Table)->State.UsingFastRange != Test->FastRange ||
        (*Table)->State.UsingAsymmetricBipartite !=
            (Test->FirstBank != Test->SecondBank) ||
        (Gpu && (CpuWinner ? Assignments != 0 : Assignments == 0)) ||
        ((Fixed || !Target) && Draws != Limit) ||
        (Target && !Fixed && Info->NumberOfSolutionsFound != Target) ||
        (Target && Fixed && Info->NumberOfSolutionsFound <= Target)) {
        return FALSE;
    }
    if (Type == BestCoverageTypeHighestRankId) {
        //
        // The first odd Philox draw solves. Four of the eight solve if
        // ranking is allowed to exhaust the fixed budget.
        //

        return (Draws == (Fixed ? 8u : 1u) &&
                Info->NumberOfSolutionsFound == (Fixed ? 4u : 1u));
    }
    if (Gpu && Limit == WIDE_BUDGET && CanBatch &&
        (!Widest || (Widest > PH_CU_MAX_CANDIDATES) == HideWide)) {
        return FALSE;
    }
    if (Gpu && !CpuWinner &&
        Assignments != (ULONG)Reference[Draws - 1].NewBest) {
        fprintf(stderr, "Expected %u promotions, got %u assignments\n",
                (unsigned)Reference[Draws - 1].NewBest, (unsigned)Assignments);
        return FALSE;
    }
    return TRUE;
}

static
BOOLEAN
SameWinner(
    _In_ PPERFECT_HASH_TABLE Cpu,
    _In_ PPERFECT_HASH_TABLE Cuda
    )
{
    PTABLE_INFO_ON_DISK Left = Cpu->TableInfoOnDisk;
    PTABLE_INFO_ON_DISK Right = Cuda->TableInfoOnDisk;

    if (Left->NumberOfAttempts != Right->NumberOfAttempts ||
        Left->NumberOfSolutionsFound != Right->NumberOfSolutionsFound ||
        !Left->NumberOfSeeds || Left->NumberOfSeeds != Right->NumberOfSeeds ||
        memcmp(&Left->FirstSeed, &Right->FirstSeed,
               Left->NumberOfSeeds * sizeof(ULONG))) {
        return FALSE;
    }

#define FIELD(Table, Name)                                         \
    ((Table)->State.CoverageUsesAssigned16 ?                      \
     &(Table)->Coverage16->Name : &(Table)->Coverage->Name)
#define CHECK(Name)                                                      \
    if (memcmp(FIELD(Cpu, Name), FIELD(Cuda, Name),                     \
               sizeof(Cpu->Coverage->Name))) {                          \
        fprintf(stderr, "Different winner field " #Name "\n");         \
        return FALSE;                                                   \
    }

    CHECK(Attempt);
    CHECK(SolutionNumber);
    CHECK(BestGraphNumber);
    CHECK(NumberOfKeysWithVerticesMappingToSameCacheLine);
    CHECK(NumberOfKeysWithVerticesMappingToSamePage);
    CHECK(NumberOfKeysWithVerticesMappingToSameLargePage);
    CHECK(NumberOfEndpointUsedCacheLines);
    CHECK(NumberOfEndpointEmptyCacheLines);
    CHECK(WindowedEndpointCacheLines);
    CHECK(HardwareLocalityScore);
    CHECK(WindowedEndpointPages);
    CHECK(EndpointReadConcentration);
    CHECK(SimulatedDtlbMisses);
    Misses = *FIELD(Cuda, SimulatedDtlbMisses);
    if (CpuWinner && (!Misses || !*FIELD(Cuda, WindowedEndpointPages))) {
        return FALSE;
    }
#undef CHECK
#undef FIELD
    return TRUE;
}

static
BOOLEAN
Replay(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ PGEOMETRY Test,
    _In_ COVERAGE_TYPE Type,
    _In_ BOOLEAN Fixed,
    _In_ ULONG Target
    )
{
    BOOLEAN Passed;
    PPERFECT_HASH_TABLE Cpu = NULL;
    PPERFECT_HASH_TABLE Cuda = NULL;

    Gpu = FALSE;
    Passed = Search(Online, Test, Type, Fixed, Target, &Cpu);
    if (Passed) {
        Gpu = TRUE;
        Passed = Search(Online, Test, Type, Fixed, Target, &Cuda) &&
                 SameWinner(Cpu, Cuda);
    }
    if (Passed && Limit == WIDE_BUDGET && CanBatch) {
        Cuda->Vtbl->Release(Cuda);
        Cuda = NULL;
        HideWide = TRUE;
        Passed = Search(Online, Test, Type, Fixed, Target, &Cuda) &&
                 SameWinner(Cpu, Cuda);
        HideWide = FALSE;
    }
    if (Cuda) {
        Cuda->Vtbl->Release(Cuda);
    }
    if (Cpu) {
        Cpu->Vtbl->Release(Cpu);
    }
    if (!Passed) {
        fprintf(stderr, "Chm0%u predicate %u, banks %u/%u, subset %u, "
                "emit16 %u, draws %u\n", Gpu ? 2u : 1u, (unsigned)Type,
                (unsigned)Test->FirstBank, (unsigned)Test->SecondBank,
                (unsigned)Test->Subset, (unsigned)Test->Emit16,
                (unsigned)Draws);
    }
    return Passed;
}

//
// The first solution is identical at all capacities. A lower miss count
// at 33 than 32 proves a hit at rank 32. A further drop at 64 exercises
// the rest of the second stripe. Warm misses require more than 64 pages.
//

static
BOOLEAN
CheckDtlbStripes(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ BOOLEAN CanMix
    )
{
    const ULONG Capacities[] = { 32, 33, 64 };
    ULONGLONG Previous = ~0ULL;
    GEOMETRY Test = { 0, 0, 0, TRUE, FALSE };
    SYSTEM_INFO Info;
    ULONG Index;

    GetSystemInfo(&Info);
    Test.FirstBank = 32 * (Info.dwPageSize / sizeof(ULONG));
    Test.SecondBank = 96 * (Info.dwPageSize / sizeof(ULONG));
    for (Index = 0; Index < ARRAYSIZE(Capacities); Index++) {
        DtlbEntries = Capacities[Index];
        if (!Replay(Online, &Test, BestCoverageTypeLowestSimulatedDtlbMissesId,
                    FALSE, 1) || !Misses || Misses >= Previous) {
            return FALSE;
        }
        printf("DTLB entries %u, misses %u\n", (unsigned)DtlbEntries,
               (unsigned)Misses);
        Previous = Misses;
    }
    DtlbEntries = 16;
    if (CanMix) {
        BOOLEAN Passed;

        //
        // Retire the GPU before its first reservation. Both CPU workers
        // use PairedSeeds. Ranking on concentration leaves both page
        // metrics for winner materialization, checked by SameWinner.
        //

        CpuWinner = TRUE;
        Passed = Replay(Online, &Test,
                        BestCoverageTypeHighestEndpointReadConcentrationId,
                        FALSE, 1);
        CpuWinner = FALSE;
        return Passed;
    }
    return TRUE;
}

static
BOOLEAN
RunTests(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ BOOLEAN LimitsOnly,
    _In_ BOOLEAN WindowsOnly
    )
{
    static GEOMETRY Cases[] = {
        // Banks, subset count, FastRange, emitted 16-bit table.
        { 0, 0, 0, FALSE, TRUE },
        { 0, 0, 31, FALSE, FALSE },
        { 0, 0, 0, TRUE, FALSE },
        { 2048, 4096, 317, TRUE, TRUE },
        { 8192, 131072, 317, TRUE, TRUE },
        { 8192, 131072, 0, TRUE, FALSE }
    };
    GEOMETRY Repeated = { 2048, 4096, ARRAYSIZE(Subset), TRUE, TRUE };
    PPERFECT_HASH_TABLE Table = NULL;
    BOOLEAN Passed = TRUE;
    ULONG Index;
    COVERAGE_TYPE Concentration =
        BestCoverageTypeHighestEndpointReadConcentrationId;
    ULONG Type;
    ULONG Fixed;
    const char *Cap = getenv("PERFECT_HASH_ONLINE_MAX_CONCURRENCY");
    BOOLEAN CanMix = (GetMaximumProcessorCount(ALL_PROCESSOR_GROUPS) > 1 &&
                      (!Cap || strtoull(Cap, NULL, 10) != 1));

    for (Index = 0; Index < ARRAYSIZE(Keys); Index++) {
        Keys[Index] = (Index + 1) * 100003u;
    }
    for (Index = 0; Index < 317; Index++) {
        Subset[Index] = Keys[2 * Index];
    }

    //
    // Bound an unreachable rank target with a solution cap, then check
    // that a ranked fixed budget takes precedence over that same cap.
    //

    if (!WindowsOnly) {
        Limit = 8;
        Gpu = TRUE;
        for (Index = 0; Index < 2; Index++) {
            GEOMETRY Classic = { 0, 0, 0, FALSE, (BOOLEAN)Index };

            for (Fixed = 0; Fixed <= 1; Fixed++) {
                if (!Search(Online, &Classic, BestCoverageTypeHighestRankId,
                            (BOOLEAN)Fixed, 1, &Table)) {
                    Passed = FALSE;
                }
                if (Table) {
                    Table->Vtbl->Release(Table);
                    Table = NULL;
                }
            }
        }
        if (Passed && CanMix) {
            Mixed = TRUE;
            GraphInterface.Reset = ReserveDuringAssign;
            Passed = Search(Online, &Cases[0], BestCoverageTypeHighestRankId,
                            FALSE, 1, &Table) && AssignmentPhase == 2;
            GraphInterface.Reset = GraphReset;
            Mixed = FALSE;
            if (Table) {
                Table->Vtbl->Release(Table);
                Table = NULL;
            }
        }
        if (!Passed || LimitsOnly) {
            return Passed;
        }
    }

    Limit = WindowsOnly ? 8 : 32;
    for (Index = 0; Index < ARRAYSIZE(Cases); Index++) {
        for (Type = BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId;
             Type <= BestCoverageTypeHighestSimulatedDtlbMissesId;
             Type++) {
            if (WindowsOnly &&
                Type != BestCoverageTypeLowestWindowedEndpointPagesId) {
                continue;
            }
            if (!Replay(Online, &Cases[Index], (COVERAGE_TYPE)Type, TRUE, 0)) {
                return FALSE;
            }
        }
    }
    if (!CheckDtlbStripes(Online, CanMix)) {
        return FALSE;
    }
    if (WindowsOnly) {
        return TRUE;
    }
    if (!Replay(Online, &Cases[0],
                BestCoverageTypeLowestWindowedEndpointCacheLinesId, FALSE, 2)) {
        return FALSE;
    }
    Limit = WIDE_BUDGET;
    if (!Replay(Online, &Cases[2], Concentration, TRUE, 1) ||
        !Replay(Online, &Cases[3], Concentration, FALSE, 0)) {
        return FALSE;
    }

    //
    // Foreign probes must be hashed, preserving input order. Repeating
    // one in-set key 65536 times puts the concentration above ULONG_MAX.
    //

    Limit = 8;
    for (Index = 1; Index < 317; Index += 2) {
        Subset[Index]++;
    }
    if (!Replay(Online, &Cases[3], Concentration, TRUE, 0) ||
        !Replay(Online, &Cases[4],
                BestCoverageTypeLowestSimulatedDtlbMissesId, TRUE, 0)) {
        return FALSE;
    }
    for (Index = 0; Index < ARRAYSIZE(Subset); Index++) {
        Subset[Index] = Keys[0];
    }
    return Replay(Online, &Repeated, Concentration, TRUE, 0);
}

INT
main(
    _In_ INT Argc,
    _In_reads_(Argc) PCHAR *Argv
    )
{
    INT Ordinal;
    INT Cooperative;
    INT Status;
    HRESULT Result;
    BOOLEAN Passed;
    PICLASSFACTORY Factory;
    PPERFECT_HASH_ONLINE Online;
    const char *Force = getenv("PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK");

    Status = SelectChm02TestDevice(1, &Ordinal);
    if (Status) {
        return Status;
    }
    Device = (ULONG)Ordinal;
    if (cudaDeviceGetAttribute(&Cooperative, cudaDevAttrCooperativeLaunch,
                               Ordinal) != cudaSuccess) {
        return 1;
    }
    CanBatch = Cooperative && !IsPerfectHashCudaDebugEnabled() &&
               !(Force && *Force && *Force != '0');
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
    Reset = GraphCuInterface.Reset;
    Assign = GraphCuInterface.Assign;
    GraphCuInterface.Reset = ObserveReset;
    GraphCuInterface.Assign = ObserveAssign;
    GraphCuInterface.Solve = ObserveSolve;
    GraphInterface.Solve = ObserveSolve;
    GraphInterface.LoadNewSeeds = PairedSeeds;
    Passed = RunTests(Online,
                      Argc == 2 && !strcmp(Argv[1], "--limits"),
                      Argc == 2 && !strcmp(Argv[1], "--windows"));
    Online->Vtbl->Release(Online);
    return Passed ? 0 : 1;
}

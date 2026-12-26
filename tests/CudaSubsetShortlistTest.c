/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaSubsetShortlistTest.c

Abstract:

    Replay fixed Chm02 searches with ranking disabled or scratch limited.
    Compare the selected graph and every byte of the emitted assignment.

--*/

#include "stdafx.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern GRAPH_CU_VTBL GraphCuInterface;
extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

extern
INT
SelectChm02TestDevice(
    _In_ INT Workers,
    _Out_ PINT Ordinal
    );

typedef enum _TEST_LAYOUT {
    Classic,
    Bipartite,
    Symmetric,
    Asymmetric
} TEST_LAYOUT;

typedef struct _SUBSET_CASE {
    PERFECT_HASH_HASH_FUNCTION_ID Hash;
    TEST_LAYOUT Layout;
    ULONG KeyCount;
    ULONG ProbeCount;
    ULONG Budget;
    ULONG Emit16;
    ULONG RawSeeds;
} SUBSET_CASE;

#define WIDE_BUDGET 65537u

static PGRAPH_ASSIGN Assign;
static PGRAPH_RESET Reset;
static PPH_CU_RANK_SUBSET RankSubset;
static HRESULT RankResult;
static BOOLEAN Replay;
static BOOLEAN CallerError;
static BOOLEAN CheckedVisits;
static BOOLEAN Limited;
static ULONG Keys[35000];
static ULONG Probes[PH_CU_MAX_RANK_SUBSET_KEYS + 1];

//
// In a 96 + 96 vertex graph these probes all map to the first sector in
// each bank on attempt 65,536. Serial Philox generation and union-find
// replay put every other feasible draw above two sectors.
//

static const ULONG WideProbes[] = {
    71, 181, 291, 401, 805, 915, 1025, 1135
};

//
// One worker owns the private vtable probe. Distinguish a genuine ranked
// winner from a successful ordered retry, even on a one-solution budget.
//

static
HRESULT
ObserveRank(
    _In_ PGRAPH Graph,
    _In_ PPH_CU_BATCH Batch,
    _In_ CU_STREAM Stream,
    _In_ ULONG Budget,
    _Out_ PPH_CU_CANDIDATE Winner,
    _Out_ PULONG Attempt
    )
{
    //
    // Exercise a stale runtime error on the worker itself. Check the
    // error slot before returning to the ordinary assignment kernels.
    //

    if (CallerError &&
        (cudaSetDevice(-1) != cudaErrorInvalidDevice ||
         cudaPeekAtLastError() != cudaErrorInvalidDevice)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    RankResult = RankSubset(Graph, Batch, Stream, Budget, Winner, Attempt);
    if (CallerError && cudaGetLastError() != cudaErrorInvalidDevice) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    return RankResult;
}

//
// Leave room for the ordinary packet but too little for 65,537 scores.
//

static
CU_RESULT
STDAPICALLTYPE
LimitScratch(
    _Out_ PSIZE_T FreeBytes,
    _Out_ PSIZE_T TotalBytes
    )
{
    Limited = TRUE;
    *FreeBytes = *TotalBytes = 1u << 20;
    return CUDA_SUCCESS;
}

static
HRESULT
STDAPICALLTYPE
ObserveReset(
    _In_ PGRAPH Graph
    )
{
    PPH_CU_RUNTIME_CONTEXT Runtime = Graph->Context->CuRuntimeContext;
    PPH_CU_MEMORY_INFO MemoryInfo = Runtime->MemoryInfo;
    HRESULT Result;

    RankSubset = Runtime->RankSubset;
    if (RankSubset) {
        Runtime->RankSubset = ObserveRank;
    }
    if (Replay) {
        if (Graph->Context->FixedAttempts == WIDE_BUDGET ||
            Graph->Context->KeysSubset->NumberOfValues >
                PH_CU_MAX_RANK_SUBSET_KEYS) {
            Runtime->MemoryInfo = LimitScratch;
        } else {
            Runtime->RankSubset = NULL;
        }
    }
    Result = Reset(Graph);
    Runtime->MemoryInfo = MemoryInfo;
    Runtime->RankSubset = RankSubset;
    return Result;
}

static
BOOLEAN
SameWinner(
    _In_ const SUBSET_CASE *Test,
    _In_ PPERFECT_HASH_TABLE Ranked,
    _In_ PPERFECT_HASH_TABLE Ordered
    )
{
    PTABLE_INFO_ON_DISK Left = Ranked->TableInfoOnDisk;
    PTABLE_INFO_ON_DISK Right = Ordered->TableInfoOnDisk;
    BOOLEAN Oversized = Test->ProbeCount > PH_CU_MAX_RANK_SUBSET_KEYS;
    BOOLEAN Mixed = Ranked->State.UsingAssigned16 &&
                    !Ranked->State.CoverageUsesAssigned16;

#define FIELD(Table, Name)                                       \
    ((Table)->State.CoverageUsesAssigned16 ?                      \
     (Table)->Coverage16->Name : (Table)->Coverage->Name)

    return (Left && Right && Ranked->Coverage && Ordered->Coverage &&
            Left->NumberOfAttempts == Test->Budget &&
            Right->NumberOfAttempts == Test->Budget &&
            (Oversized ?
             (Limited && Left->NumberOfSolutionsFound > 1 &&
              Left->NumberOfSolutionsFound == Right->NumberOfSolutionsFound) :
             (Left->NumberOfSolutionsFound == 1 &&
              Ranked->SolutionsFoundRatio == 0.0)) &&
            Right->NumberOfSolutionsFound > 0 &&
            Ranked->State.UsingBipartite == (Test->Layout != Classic) &&
            Ranked->State.UsingFastRange == (Test->Layout >= Symmetric) &&
            Ranked->State.UsingAsymmetricBipartite ==
                (Test->Layout == Asymmetric) &&
            Ranked->State.UsingCacheSkew == (Test->Layout == Asymmetric) &&
            Ranked->State.UsingAssigned16 == Test->Emit16 &&
            Ranked->State.CoverageUsesAssigned16 ==
                (Test->Emit16 && Test->KeyCount <= 32767) &&
            (!Mixed || FIELD(Ranked, TotalNumberOfCacheLines) ==
                BYTES_TO_CACHE_LINES(2 * Ranked->TableDataSizeInBytes)) &&
            FIELD(Ranked, Attempt) > 0 &&
            (Test->Budget != WIDE_BUDGET ||
             (Limited && FIELD(Ranked, Attempt) == 65536 &&
              FIELD(Ranked, NumberOfUsedGpuSectors) == 2)) &&
            FIELD(Ranked, Attempt) == FIELD(Ordered, Attempt) &&
            FIELD(Ranked, NumberOfUsedGpuSectors) ==
                FIELD(Ordered, NumberOfUsedGpuSectors) &&
            FIELD(Ranked, NumberOfUsedCacheLines) ==
                FIELD(Ordered, NumberOfUsedCacheLines) &&
            FIELD(Ranked, NumberOfEndpointUsedCacheLines) ==
                FIELD(Ordered, NumberOfEndpointUsedCacheLines) &&
            Left->NumberOfSeeds &&
            Left->NumberOfSeeds == Right->NumberOfSeeds &&
            !memcmp(&Left->FirstSeed, &Right->FirstSeed,
                    Left->NumberOfSeeds * sizeof(ULONG)) &&
            Ranked->Assigned && Ordered->Assigned &&
            Ranked->TableDataSizeInBytes &&
            Ranked->TableDataSizeInBytes == Ordered->TableDataSizeInBytes &&
            !memcmp(Ranked->Assigned, Ordered->Assigned,
                    (SIZE_T)Ranked->TableDataSizeInBytes));
#undef FIELD
}

//
// Repeated zero probes in a classic graph visit element zero twice per
// probe. Check a bin above 16 and a count beyond the last bin without
// relying on the other solve to validate a shared coverage kernel.
//

static
HRESULT
STDAPICALLTYPE
CheckZeroVisits(
    _In_ PGRAPH Graph
    )
{
    PASSIGNED16_MEMORY_COVERAGE Coverage = &Graph->Assigned16MemoryCoverage;
    ULONG Hits = 2 * Graph->Context->KeysSubset->NumberOfValues;
    ULONG Index;
    HRESULT Result = Assign(Graph);

    if (FAILED(Result)) {
        return Result;
    }
    if (!IsUsingAssigned16(Graph) || Coverage->NumberOfUsedCacheLines != 1 ||
        Coverage->MaxAssignedPerCacheLineCount != Hits) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    for (Index = 1; Index <= NUM_ASSIGNED16_PER_CACHE_LINE; Index++) {
        if (Coverage->NumberOfAssignedPerCacheLineCounts[Index] !=
            (ULONG)(Index == Hits)) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
    }

    Result = Graph->Context->Cu->AssignedCoverage(Graph, CuCoverageCopy);
    if (FAILED(Result)) {
        return Result;
    }
    if (((PULONG)Coverage->NumberOfAssignedPerPage)[0] != Hits ||
        ((PULONG)Coverage->NumberOfAssignedPerCacheLine)[0] != Hits ||
        Coverage->SubsetHitsPerGpuSector[0] != Hits) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    CheckedVisits = TRUE;
    return S_OK;
}

static
BOOLEAN
CheckCase(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ ULONG Device,
    _In_ const SUBSET_CASE *Test,
    _In_ BOOLEAN LinesOnly,
    _In_ BOOLEAN Exhaust
    )
{
    BOOLEAN Wide = Test->Budget == WIDE_BUDGET;
    BOOLEAN Repeated = Test->ProbeCount == 11 || Test->ProbeCount == 17;
    BOOLEAN Oversized = Test->ProbeCount > PH_CU_MAX_RANK_SUBSET_KEYS;
    ULONG Count = 0;
    ULONG Index;
    HRESULT Result;
    HRESULT Expected = Exhaust ?
        PH_E_ONLINE_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION : S_OK;
    HRESULT ExpectedRank = Exhaust ? S_FALSE : S_OK;
    BOOLEAN Passed = FALSE;
    PPERFECT_HASH_TABLE Tables[2] = { NULL, NULL };
    PERFECT_HASH_KEYS_LOAD_FLAGS Load = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[13] = { 0 };

    //
    // Use a zero probe (coincident classic endpoints), scattered members,
    // a prefix, and probes entirely above the construction keys.
    //

    for (Index = 0; Index < Test->ProbeCount; Index++) {
        if (Wide) {
            Probes[Index] = WideProbes[Index];
        } else if (Test->ProbeCount == 1 || Repeated) {
            Probes[Index] = 0;
        } else if (Test->ProbeCount == 317) {
            Probes[Index] = Keys[2 * Index + 1];
        } else if (Test->ProbeCount >= 2048) {
            Probes[Index] = 0xffff0000u + Index;
        } else {
            Probes[Index] = Keys[Index];
        }
    }

    Load.KeysAreSorted = TRUE;
    Load.SkipKeysVerification = Exhaust;
    Flags.Quiet = TRUE;
    Flags.FindBestGraph = TRUE;
    Flags.HashAllKeysFirst = TRUE;
    Flags.UseBipartiteGraph = Test->Layout != Classic;
    Flags.UseFastRange = Test->Layout >= Symmetric;
    Flags.UseCacheSkew = Test->Layout == Asymmetric;

    //
    // Emit16 describes the expected result. For oversized probes let
    // the sizer choose. Its legacy CPU subset histogram requires wide
    // elements even when narrow tables are allowed by the caller.
    //

    if (Oversized) {
        ExpectedRank = E_UNEXPECTED;
    }
    Flags.DoNotTryUseHash16Impl = !Test->Emit16 && !Oversized;
    Flags.DisableOddSeeds = Test->RawSeeds != 0;

    Params[Count].Id = TableCreateParameterGraphImplId;
    Params[Count++].AsULong = 3;
    Params[Count].Id = TableCreateParameterCuConcurrencyId;
    Params[Count++].AsULong = 1;
    Params[Count].Id = TableCreateParameterCuDevicesId;
    Params[Count].AsValueArray.Values = &Device;
    Params[Count].AsValueArray.NumberOfValues = 1;
    Params[Count++].AsValueArray.ValueSizeInBytes = sizeof(Device);
    Params[Count].Id = TableCreateParameterRngId;
    Params[Count++].AsRngId = PerfectHashRngPhilox43210Id;
    Params[Count].Id = TableCreateParameterRngSeedId;
    Params[Count++].AsULongLong = Wide ? 0x12345678876543c0ULL :
                                          0x1234567887654321ULL;
    Params[Count].Id = TableCreateParameterRngSubsequenceId;
    Params[Count++].AsULongLong = 0x100000013ULL;
    Params[Count].Id = TableCreateParameterRngOffsetId;
    Params[Count++].AsULongLong = 0x400000007ULL;
    Params[Count].Id = TableCreateParameterMinNumberOfKeysForFindBestGraphId;
    Params[Count++].AsULong = 1;
    Params[Count].Id = TableCreateParameterBestCoverageTypeId;
    Params[Count++].AsBestCoverageType = LinesOnly ?
        BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId :
        BestCoverageTypeLowestGpuSectorsThenCacheLinesId;
    Params[Count].Id = TableCreateParameterFixedAttemptsId;
    Params[Count++].AsULong = Test->Budget;
    Params[Count].Id = TableCreateParameterKeysSubsetId;
    Params[Count].AsKeysSubset.Values = Probes;
    Params[Count].AsKeysSubset.ValueSizeInBytes = sizeof(ULONG);
    Params[Count++].AsKeysSubset.NumberOfValues = Test->ProbeCount;
    if (Test->Layout == Asymmetric) {
        Params[Count].Id = TableCreateParameterFastRangeBank1ElementsId;
        Params[Count++].AsULong = 40960;
        Params[Count].Id = TableCreateParameterFastRangeBank2ElementsId;
        Params[Count++].AsULong = 81920;
    } else {
        Params[Count].Id = TableCreateParameterTableElementsId;
        Params[Count++].AsULongLong = Wide ? 192 :
            (Test->Layout == Symmetric ? 12288 : 16384);
    }
    Create.SizeOfStruct = sizeof(Create);
    Create.Params = Params;
    Create.NumberOfElements = Count;

    if (Repeated) {
        GraphCuInterface.Assign = CheckZeroVisits;
    }
    for (Index = 0; Index < ARRAYSIZE(Tables); Index++) {
        RankResult = E_UNEXPECTED;
        CheckedVisits = FALSE;
        Limited = FALSE;
        Replay = Index != 0;
        Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
            Online,
            PerfectHashChm02AlgorithmId,
            Test->Hash,
            PerfectHashAndMaskFunctionId,
            sizeof(ULONG),
            Test->KeyCount,
            Keys,
            &Load,
            &Flags,
            &Create,
            1,
            &Tables[Index]
        );
        if (Result != Expected || (Tables[Index] != NULL) == Exhaust ||
            (Repeated && !CheckedVisits) ||
            RankResult != (Replay ? E_UNEXPECTED : ExpectedRank)) {
            goto End;
        }
    }
    Passed = Exhaust || SameWinner(Test, Tables[0], Tables[1]);

End:
    GraphCuInterface.Assign = Assign;
    if (!Passed) {
        fprintf(stderr, "Chm02 subset mismatch, hash %u, probes %u, "
                "lines only %u, replay %u, result %#x, rank %#x\n",
                (unsigned)Test->Hash, (unsigned)Test->ProbeCount,
                (unsigned)LinesOnly, (unsigned)Replay, (unsigned)Result,
                (unsigned)RankResult);
    }
    RELEASE(Tables[0]);
    RELEASE(Tables[1]);
    return Passed;
}

INT
main(
    _In_ INT Argc,
    _In_reads_(Argc) CHAR **Argv
    )
{
    static const SUBSET_CASE Cases[] = {
        { PerfectHashHashMultiplyShiftRFunctionId,
          Classic, 127, 1, 64, FALSE, FALSE },
        { PerfectHashHashMultiplyShiftRXFunctionId,
          Bipartite, 4096, 317, 257, TRUE, TRUE },
        { PerfectHashHashMulshrolate2RXFunctionId,
          Symmetric, 4096, 255, 129, TRUE, FALSE },
        { PerfectHashHashMulshrolate4RXFunctionId,
          Asymmetric, 35000, 2048, 101, TRUE, FALSE },
        { PerfectHashHashXorShiftMultiplyRXFunctionId,
          Classic, 4096, 4096, 99, FALSE, TRUE },
        { PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
          Asymmetric, 35000, 317, 128, FALSE, FALSE }
    };
    static const SUBSET_CASE Repeated[] = {
        { PerfectHashHashMultiplyShiftRXFunctionId,
          Classic, 4096, 11, 64, TRUE, FALSE },
        { PerfectHashHashMultiplyShiftRXFunctionId,
          Classic, 4096, 17, 64, TRUE, FALSE }
    };
    static const SUBSET_CASE Oversized = {
        PerfectHashHashXorShiftMultiplyRXFunctionId,
        Classic, 4096, ARRAYSIZE(Probes), 99, FALSE, TRUE
    };
    static const SUBSET_CASE Wide = {
        PerfectHashHashMultiplyShiftRXFunctionId,
        Symmetric, 137, ARRAYSIZE(WideProbes), WIDE_BUDGET, FALSE, FALSE
    };
    INT Ordinal;
    INT Cooperative;
    INT Status;
    ULONG Index;
    ULONG State = 1;
    PICLASSFACTORY Factory;
    PPERFECT_HASH_ONLINE Online;
    HRESULT Result;
    const char *Force = getenv("PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK");
    const char *Verify = getenv("PH_VERIFY_CUDA_BATCH");

    CallerError = (Argc == 2 && strcmp(Argv[1], "--caller-error") == 0);
    if (Argc != 1 && !CallerError) {
        return 1;
    }
    Status = SelectChm02TestDevice(1, &Ordinal);
    if (Status) {
        return Status;
    }
    if (cudaDeviceGetAttribute(&Cooperative, cudaDevAttrCooperativeLaunch,
                               Ordinal) != cudaSuccess) {
        return 1;
    }
    if (!Cooperative || IsPerfectHashCudaDebugEnabled() ||
        (Force && *Force && *Force != '0') ||
        (Verify && *Verify && *Verify != '0')) {
        return 77;
    }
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
    for (Index = 0; Index < ARRAYSIZE(Keys); Index++) {
        State = State * 1664525u + 1013904223u;
        Keys[Index] = (Index << 16) | (State >> 16);
    }
    Assign = GraphCuInterface.Assign;
    Reset = GraphCuInterface.Reset;
    GraphCuInterface.Reset = ObserveReset;
    if (CallerError) {
        Status = CheckCase(Online, (ULONG)Ordinal, &Cases[0], FALSE, FALSE) ?
                 0 : 1;
        goto End;
    }
    for (Index = 0; Index < ARRAYSIZE(Cases); Index++) {
        if (!CheckCase(Online, (ULONG)Ordinal, &Cases[Index], FALSE, FALSE) ||
            !CheckCase(Online, (ULONG)Ordinal, &Cases[Index], TRUE, FALSE)) {
            break;
        }
    }

    Status = 1;
    if (Index == ARRAYSIZE(Cases) &&
        CheckCase(Online, (ULONG)Ordinal, &Repeated[0], FALSE, FALSE) &&
        CheckCase(Online, (ULONG)Ordinal, &Repeated[1], FALSE, FALSE) &&
        CheckCase(Online, (ULONG)Ordinal, &Oversized, FALSE, FALSE) &&
        CheckCase(Online, (ULONG)Ordinal, &Wide, FALSE, FALSE)) {
        //
        // Parallel edges force a complete refill followed by ordered replay.
        //

        Keys[0] = Keys[1];
        if (CheckCase(Online, (ULONG)Ordinal, &Cases[0], FALSE, TRUE)) {
            Status = 0;
        }
    }

End:
    GraphCuInterface.Reset = Reset;
    Online->Vtbl->Release(Online);
    return Status;
}

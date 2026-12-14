/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaSolveFailureTest.c

Abstract:

    Exercise Chm02 worker failures, contended budgets and a retained winner.
    This executable owns a private static copy of the CUDA graph vtable.

--*/

#include "stdafx.h"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include "PerfectHashOnlineJitPrivate.h"
#include "Chm02Private.h"
#include <stdio.h>
#include <string.h>
#ifndef PH_WINDOWS
#include <unistd.h>
#endif

extern
int
SelectChm02TestDevice(
    _In_ int Workers,
    _Out_ int *Ordinal
    );

extern GRAPH_VTBL GraphInterface;
extern GRAPH_CU_VTBL GraphCuInterface;

static HRESULT OperationError;
static volatile LONG OperationCalls;
static PGRAPH_RESET OriginalReset;
static PGRAPH_RESET OriginalCpuReset;
static BOOLEAN GpuFirst;
static BOOLEAN FailCpuSpare;
static volatile LONG CpuAddFailures;
static volatile LONG RetiredPass;
static volatile LONG CancelledPeers;
static volatile LONG SpareResets;
static BOOLEAN ResizeAfterWinner;
static PGRAPH_LOAD_INFO OriginalLoadInfo;
static BOOLEAN FailSpareLoad;
static PGRAPH OrderGraph;
static PCU_MEMCPY_DEVICE_TO_HOST_ASYNC OriginalOrderCopy;
static PPERFECT_HASH_CONTEXT_CREATE_INSTANCE OriginalCreateInstance;

static
HRESULT
STDAPICALLTYPE
FailGraphOperation(
    _In_ PGRAPH Graph
    )
{
    UNREFERENCED_PARAMETER(Graph);
    InterlockedIncrement(&OperationCalls);
    return OperationError;
}

static
int
CheckAssignmentFailures(
    _In_ PH_ONLINE_JIT_CONTEXT *Online
    )
{
    const uint32_t Keys[] = {
        1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53
    };
    const uint32_t Flags = PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE;
    const HRESULT Errors[] = {
        PH_E_CUDA_DRIVER_API_CALL_FAILED, E_OUTOFMEMORY
    };
    int ExitCode = 1;
    ULONG Index;
    HRESULT Result;
    HRESULT Expected;
    PGRAPH_ASSIGN Assign;
    PH_ONLINE_JIT_TABLE *Table = NULL;

    //
    // Fail after the winner has incremented FinishedCount. The online
    // wrapper translates an out-of-memory solve outcome to its own HRESULT.
    //

    Assign = GraphCuInterface.Assign;
    for (Index = 0; Index < ARRAYSIZE(Errors); Index++) {
        OperationCalls = 0;
        OperationError = Errors[Index];
        Expected = (OperationError == E_OUTOFMEMORY ?
                    PH_E_ONLINE_OUT_OF_MEMORY : OperationError);
        GraphCuInterface.Assign = FailGraphOperation;
        Result = PhOnlineJitCreateTable32Ex(Online,
                                            PhOnlineJitHashMulshrolate4RX,
                                            Keys,
                                            ARRAYSIZE(Keys),
                                            Flags,
                                            &Table);
        GraphCuInterface.Assign = Assign;

        if (OperationCalls != 1 || Result != Expected || Table != NULL) {
            fprintf(stderr,
                    "Assignment failure: calls=%ld expected=0x%08x "
                    "result=0x%08x table=%p\n",
                    (long)OperationCalls,
                    (unsigned)Expected,
                    (unsigned)Result,
                    (void *)Table);
            goto End;
        }
    }

    Result = PhOnlineJitCreateTable32Ex(Online,
                                        PhOnlineJitHashMulshrolate4RX,
                                        Keys,
                                        ARRAYSIZE(Keys),
                                        Flags,
                                        &Table);
    if (Result != S_OK || !Table || !Table->Table) {
        fprintf(stderr, "CUDA retry failed: 0x%08x\n", (unsigned)Result);
        goto End;
    }

    if (Table->Table->Context != NULL) {
        fprintf(stderr, "The online table retained its solving context.\n");
        goto End;
    }
    ExitCode = 0;

End:

    if (Table) {
        PhOnlineJitReleaseTable(Table);
    }
    return ExitCode;
}

static
HRESULT
WaitForPeer(
    _In_ PGRAPH Graph,
    _In_opt_ volatile LONG *Counter,
    _In_ LONG Expected
    )
{
    ULONGLONG Start = GetTickCount64();

    while (Counter ? InterlockedCompareExchange(Counter, 0, 0) != Expected :
                     GraphShouldWeContinueTryingToSolve(Graph)) {
        if (GetTickCount64() - Start >= 5000) {
            fprintf(stderr, "Timed out waiting for CUDA solver peer.\n");
            return PH_E_SOLVE_TIMEOUT_EXPIRED;
        }
#ifdef PH_WINDOWS
        Sleep(1);
#else
        usleep(1000);
#endif
    }
    return S_OK;
}

static
HRESULT
STDAPICALLTYPE
FailCpuAddKeys(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys
    )
{
    UNREFERENCED_PARAMETER(NumberOfKeys);
    UNREFERENCED_PARAMETER(Keys);
    if (Graph->Context->Table->TableCreateFlags.CompareGpuAndCpuGraphs) {
        return PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
    }
    InterlockedIncrement(&CpuAddFailures);
    return PH_E_SYSTEM_CALL_FAILED;
}

static
HRESULT
STDAPICALLTYPE
ContendedReset(
    _In_ PGRAPH Graph
    )
{
    LONG Pass;
    HRESULT Result;
    HRESULT Wait;
    BOOLEAN Mixed = (Graph->Context->NumberOfCpuThreads != 0);

    //
    // In the mixed case, let the winner reserve its spare before the other
    // worker tries to claim a third attempt.
    //

    if (Mixed && IsCuGraph(Graph) != GpuFirst) {
        Wait = WaitForPeer(Graph, &SpareResets, 1);
        if (FAILED(Wait)) {
            return Wait;
        }
    }

    Pass = (LONG)Graph->Context->NumberOfTableResizeEvents + 1;
    Result = (IsCuGraph(Graph) ? OriginalReset : OriginalCpuReset)(Graph);
    if (Result == PH_S_TABLE_RESIZE_IMMINENT ||
        Result == PH_S_FIXED_ATTEMPTS_REACHED ||
        Result == PH_S_MAX_ATTEMPTS_REACHED) {
        InterlockedCompareExchange(&RetiredPass, Pass, Pass - 1);
        if (Graph->Vtbl->Assign == FailGraphOperation) {
            Wait = WaitForPeer(Graph, NULL, 0);
            if (FAILED(Wait)) {
                return Wait;
            }
            InterlockedIncrement(&CancelledPeers);
        }
    } else if (Result == PH_S_CONTINUE_GRAPH_SOLVING) {
        if (Mixed) {
            if (Graph->Attempt == 1) {
                return Result;
            }

            //
            // Fail the independent CPU worker after its first solution.
            // The retained winner must not hide the second attempt's error.
            //

            if (FailCpuSpare && !IsCuGraph(Graph)) {
                Graph->Vtbl->AddKeys = FailCpuAddKeys;
            }
            InterlockedIncrement(&SpareResets);
        }

        //
        // Hold the last admitted attempt before hashing until the other
        // worker observes the exhausted budget at this graph size.
        //

        Wait = WaitForPeer(Graph, &RetiredPass, Pass);
        if (FAILED(Wait)) {
            return Wait;
        }
    }
    return Result;
}

static
int
CheckBudget(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ uint32_t FirstSeed,
    _In_ uint32_t SecondSeed,
    _In_ ULONG ExpectedResizes,
    _In_ BOOLEAN InjectFailure
    )
{
    const uint32_t Keys[] = { 0, 1 };
    const uint32_t Seeds[] = { FirstSeed, SecondSeed, 0 };
    const uint32_t Flags = (PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE |
                            PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE);
    HRESULT Result;
    PGRAPH_ASSIGN Assign;
    PH_ONLINE_JIT_TABLE *Table = NULL;
    PH_ONLINE_JIT_TABLE_METRICS Metrics = { 0 };

    Result = PhOnlineJitSetCudaSolveOptions(Online, Online->CuDeviceOrdinal, 2, 1);
    if (Result == S_OK) {
        Result = PhOnlineJitSetCreateSeeds(Online, 0, Seeds, ARRAYSIZE(Seeds));
    }
    if (Result != S_OK) {
        fprintf(stderr, "Budget setup failed: 0x%08x\n", (unsigned)Result);
        return 1;
    }

    RetiredPass = 0;
    Assign = GraphCuInterface.Assign;
    if (InjectFailure) {
        OperationCalls = 0;
        CancelledPeers = 0;
        OperationError = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        GraphCuInterface.Assign = FailGraphOperation;
    }
    OriginalReset = GraphCuInterface.Reset;
    GraphCuInterface.Reset = ContendedReset;
    Result = PhOnlineJitCreateTable32Ex(Online,
                                        PhOnlineJitHashMultiplyShiftRX,
                                        Keys,
                                        ARRAYSIZE(Keys),
                                        Flags,
                                        &Table);
    GraphCuInterface.Reset = OriginalReset;
    GraphCuInterface.Assign = Assign;
    if (InjectFailure) {
        if (Result == OperationError && !Table && OperationCalls == 1 &&
            CancelledPeers == 1 && RetiredPass == 1) {
            return 0;
        }
        fprintf(stderr,
                "Concurrent failure: result=0x%08x calls=%ld cancelled=%ld\n",
                (unsigned)Result,
                (long)OperationCalls,
                (long)CancelledPeers);
        if (Table) {
            PhOnlineJitReleaseTable(Table);
        }
        return 1;
    }
    if (Result == S_OK && Table) {
        Result = PhOnlineJitGetTableMetrics(Table, &Metrics);
    }
    if (Table) {
        PhOnlineJitReleaseTable(Table);
    }

    if (Result != S_OK ||
        RetiredPass != (LONG)ExpectedResizes + 1 ||
        Metrics.NumberOfAttempts != 1 ||
        Metrics.NumberOfFailedAttempts != 0 ||
        Metrics.NumberOfTableResizeEvents != ExpectedResizes ||
        Metrics.TotalNumberOfAttemptsWithSmallerTableSizes != ExpectedResizes) {
        fprintf(stderr,
                "One-attempt budget failed: result=0x%08x passes=%ld "
                "attempts=%llu failed=%llu resizes=%llu expected=%lu "
                "prior attempts=%llu\n",
                (unsigned)Result,
                (long)RetiredPass,
                (unsigned long long)Metrics.NumberOfAttempts,
                (unsigned long long)Metrics.NumberOfFailedAttempts,
                (unsigned long long)Metrics.NumberOfTableResizeEvents,
                (unsigned long)ExpectedResizes,
                (unsigned long long)
                    Metrics.TotalNumberOfAttemptsWithSmallerTableSizes);
        return 1;
    }
    return 0;
}

static
VOID
InitializeTableOptions(
    _In_ ULONG Workers,
    _In_ PULONG Ordinal,
    _Inout_ PPERFECT_HASH_TABLE_CREATE_FLAGS Flags,
    _Inout_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS Create,
    _Inout_updates_(7) PPERFECT_HASH_TABLE_CREATE_PARAMETER Params
    )
{
    static ULONG Seeds[] = { 0x80000001u, 0xc0000001u, 0 };

    Flags->UseFastRange = TRUE;
    Flags->UseBipartiteGraph = TRUE;
    Flags->Quiet = TRUE;
    Flags->HashAllKeysFirst = TRUE;

    Create->SizeOfStruct = sizeof(*Create);
    Create->Params = Params;
    Create->NumberOfElements = 5;
    Params[0].Id = TableCreateParameterCuConcurrencyId;
    Params[0].AsULong = Workers;
    Params[1].Id = TableCreateParameterRngId;
    Params[1].AsRngId = PerfectHashRngPhilox43210Id;
    Params[2].Id = TableCreateParameterSeedsId;
    Params[2].AsValueArray.Values = Seeds;
    Params[2].AsValueArray.NumberOfValues = ARRAYSIZE(Seeds);
    Params[2].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
    Params[3].Id = TableCreateParameterCuDevicesId;
    Params[3].AsValueArray.Values = Ordinal;
    Params[3].AsValueArray.NumberOfValues = 1;
    Params[3].AsValueArray.ValueSizeInBytes = sizeof(*Ordinal);
    Params[5].Id = TableCreateParameterMinNumberOfKeysForFindBestGraphId;
    Params[6].Id = TableCreateParameterBestCoverageTypeId;
    Params[6].AsBestCoverageType =
        BestCoverageTypeHighestNumberOfEmptyCacheLinesId;
}

//
// The simple online wrapper exposes the resize threshold. Use the underlying
// online API to exercise solve-wide caps with CPU reference graphs enabled.
//

static
HRESULT
CreateCappedTable(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ PERFECT_HASH_TABLE_CREATE_PARAMETER_ID LimitId,
    _In_ BOOLEAN RetainBest,
    _In_ BOOLEAN Mixed,
    _Out_ PH_ONLINE_JIT_TABLE_METRICS *Metrics
    )
{
    ULONG Keys[] = { 0, 1 };
    ULONG Workers = (RetainBest ? 1 : 2);
    ULONG Ordinal = Online->CuDeviceOrdinal;
    ULONG Index;
    ULONG Actual;
    HRESULT Result;
    PPERFECT_HASH_TABLE Table = NULL;
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[8] = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };

    InitializeTableOptions(Mixed ? 1 : Workers,
                           &Ordinal,
                           &Flags,
                           &Create,
                           Params);
    Params[4].Id = LimitId;
    Params[4].AsULong = (RetainBest || Mixed ? 2 : 1);

    if (RetainBest) {
        Flags.FindBestGraph = TRUE;
        Flags.SkipGraphVerification = TRUE;
        Params[5].AsULong = ARRAYSIZE(Keys);
        Create.NumberOfElements = 7;
        if (ResizeAfterWinner) {
            Params[4].AsULong = 3;
            Params[7].Id = TableCreateParameterAttemptsBeforeTableResizeId;
            Params[7].AsULong = 1;
            Create.NumberOfElements++;
        }
    }

    Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
        Online->Online,
        PerfectHashChm02AlgorithmId,
        PerfectHashHashMultiplyShiftRXFunctionId,
        PerfectHashAndMaskFunctionId,
        sizeof(ULONG),
        ARRAYSIZE(Keys),
        Keys,
        NULL,
        &Flags,
        &Create,
        Workers,
        &Table
    );
    if (Result == S_OK && Table) {
        Result = PhOnlineGetRawTableMetrics(Table, Metrics);
        for (Index = 0; Result == S_OK && Index < ARRAYSIZE(Keys); Index++) {
            Result = Table->Vtbl->Index(Table, Keys[Index], &Actual);
            if (Result == S_OK && Actual != Index) {
                Result = PH_E_TABLE_VERIFICATION_FAILED;
            }
        }
    } else if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }
    RELEASE(Table);
    return Result;
}

static
int
CheckAttemptCap(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ PERFECT_HASH_TABLE_CREATE_PARAMETER_ID LimitId
    )
{
    HRESULT Result;
    PH_ONLINE_JIT_TABLE_METRICS Metrics = { 0 };

    RetiredPass = 0;
    OriginalReset = GraphCuInterface.Reset;
    GraphCuInterface.Reset = ContendedReset;
    Result = CreateCappedTable(Online, LimitId, FALSE, FALSE, &Metrics);
    GraphCuInterface.Reset = OriginalReset;
    if (Result != S_OK || RetiredPass != 1 ||
        Metrics.NumberOfAttempts != 1 || Metrics.NumberOfFailedAttempts != 0 ||
        Metrics.NumberOfTableResizeEvents != 0) {
        fprintf(stderr,
                "Attempt cap %u: result=0x%08x retired=%ld attempts=%llu\n",
                (unsigned)LimitId,
                (unsigned)Result,
                (long)RetiredPass,
                (unsigned long long)Metrics.NumberOfAttempts);
        return 1;
    }
    return 0;
}

static
HRESULT
STDAPICALLTYPE
EnterWithCpuLoadFailure(
    _In_ PGRAPH Graph
    )
{
    //
    // Only an independent worker enters the loop. Leave the GPU worker's
    // CPU verification graph intact.
    //

    Graph->Vtbl->LoadInfo = FailGraphOperation;
    return GraphEnterSolvingLoop(Graph);
}

static
int
CheckMixedLoadFailure(
    _In_ PH_ONLINE_JIT_CONTEXT *Online
    )
{
    HRESULT Result;
    PGRAPH_ENTER_SOLVING_LOOP Enter;
    PH_ONLINE_JIT_TABLE_METRICS Metrics = { 0 };

    OperationCalls = 0;
    OperationError = PH_E_SYSTEM_CALL_FAILED;
    Enter = GraphInterface.EnterSolvingLoop;
    GraphInterface.EnterSolvingLoop = EnterWithCpuLoadFailure;
    Result = CreateCappedTable(Online,
                               TableCreateParameterMinAttemptsId,
                               FALSE,
                               TRUE,
                               &Metrics);
    GraphInterface.EnterSolvingLoop = Enter;
    if (Result != PH_E_SYSTEM_CALL_FAILED || OperationCalls != 1) {
        fprintf(stderr, "Mixed CPU LoadInfo failure: result=0x%08x calls=%ld\n",
                (unsigned)Result, (long)OperationCalls);
        return 1;
    }
    return 0;
}

static
int
CheckMixedMinimum(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ BOOLEAN GpuWins,
    _In_ BOOLEAN InjectFailure
    )
{
    HRESULT Result;
    PH_ONLINE_JIT_TABLE_METRICS Metrics = { 0 };

    RetiredPass = 0;
    SpareResets = 0;
    GpuFirst = GpuWins;
    FailCpuSpare = InjectFailure;
    CpuAddFailures = 0;
    OriginalReset = GraphCuInterface.Reset;
    OriginalCpuReset = GraphInterface.Reset;
    GraphCuInterface.Reset = ContendedReset;
    GraphInterface.Reset = ContendedReset;
    Result = CreateCappedTable(Online,
                               TableCreateParameterMinAttemptsId,
                               FALSE,
                               TRUE,
                               &Metrics);
    GraphInterface.Reset = OriginalCpuReset;
    GraphCuInterface.Reset = OriginalReset;
    if (InjectFailure) {
        if (Result == PH_E_SYSTEM_CALL_FAILED && CpuAddFailures == 1 &&
            RetiredPass == 1 && SpareResets == 1) {
            return 0;
        }
        fprintf(stderr, "Mixed CPU AddKeys failure: result=0x%08x calls=%ld\n",
                (unsigned)Result, (long)CpuAddFailures);
        return 1;
    }
    if (Result != S_OK || RetiredPass != 1 || SpareResets != 1 ||
        Metrics.NumberOfAttempts != 2 || Metrics.NumberOfSolutionsFound != 2) {
        fprintf(stderr,
                "Mixed %s winner: result=0x%08x attempts=%llu solutions=%llu\n",
                GpuWins ? "GPU" : "CPU", (unsigned)Result,
                (unsigned long long)Metrics.NumberOfAttempts,
                (unsigned long long)Metrics.NumberOfSolutionsFound);
        return 1;
    }
    return 0;
}

static
HRESULT
STDAPICALLTYPE
StopAfterSpareReset(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PGRAPH Winner;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;

    if (Context->NumberOfTableResizeEvents ||
        Graph != Graph->CuSolveContext->HostSpareGraph) {
        return OriginalReset(Graph);
    }

    //
    // This worker retained its first graph. Stop once the spare has queued
    // its reset on the same stream, before hashing or verification can
    // synchronize that stream for the caller.
    //

    EnterCriticalSection(&Context->BestGraphCriticalSection);
    Winner = Context->BestGraph;
    LeaveCriticalSection(&Context->BestGraphCriticalSection);
    if (!Winner || Winner != Graph->CuSolveContext->HostGraph ||
        !SkipGraphVerification(Winner)) {
        return E_UNEXPECTED;
    }

    Result = OriginalReset(Graph);
    if (Result != PH_S_CONTINUE_GRAPH_SOLVING) {
        return Result;
    }
    InterlockedIncrement(&SpareResets);
    if (ResizeAfterWinner) {

        //
        // Simulate a manual resize after two reservations. The first
        // attempt won, so the second ran past the automatic threshold.
        //

        Context->State.UserRequestedResize = TRUE;
        SetStopSolving(Context);
        if (!SetEvent(Context->TryLargerTableSizeEvent)) {
            return PH_E_SYSTEM_CALL_FAILED;
        }
    }
    return PH_S_GRAPH_SOLVING_STOPPED;
}

static
int
CheckRetainedWinner(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ BOOLEAN Resize
    )
{
    HRESULT Result;
    PH_ONLINE_JIT_TABLE_METRICS Metrics = { 0 };

    SpareResets = 0;
    OriginalReset = GraphCuInterface.Reset;
    ResizeAfterWinner = Resize;
    GraphCuInterface.Reset = StopAfterSpareReset;
    Result = CreateCappedTable(Online,
                               TableCreateParameterFixedAttemptsId,
                               TRUE,
                               FALSE,
                               &Metrics);
    GraphCuInterface.Reset = OriginalReset;
    ResizeAfterWinner = FALSE;
    if (Result != S_OK || SpareResets != 1 ||
        Metrics.NumberOfTableResizeEvents != (Resize ? 1u : 0u) ||
        Metrics.TotalNumberOfAttemptsWithSmallerTableSizes !=
            (Resize ? 2u : 0u) ||
        Metrics.NumberOfAttempts != (Resize ? 1u : 2u) ||
        Metrics.NumberOfSolutionsFound != 1) {
        fprintf(stderr,
                "Retained winner: result=0x%08x spare resets=%ld "
                "attempts=%llu solutions=%llu\n",
                (unsigned)Result,
                (long)SpareResets,
                (unsigned long long)Metrics.NumberOfAttempts,
                (unsigned long long)Metrics.NumberOfSolutionsFound);
        return 1;
    }
    return 0;
}

static
HRESULT
STDAPICALLTYPE
FailSpareCreation(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_opt_ PIUNKNOWN UnknownOuter,
    _In_ REFIID InterfaceId,
    _COM_Outptr_ PVOID *Interface
    )
{
    if (InlineIsEqualGUID(InterfaceId, &IID_PERFECT_HASH_GRAPH_CU) &&
        Context->GpuGraphs && Context->GpuGraphs[0]) {
        *Interface = NULL;
        return E_OUTOFMEMORY;
    }
    return OriginalCreateInstance(Context,
                                  UnknownOuter,
                                  InterfaceId,
                                  Interface);
}

static
CU_RESULT
CopyInvalidOrder(
    _Out_writes_bytes_(ByteCount) PVOID Destination,
    _In_ CU_DEVICE_POINTER Source,
    _In_ SIZE_T ByteCount,
    _In_opt_ CU_STREAM Stream
    )
{
    if (Destination != OrderGraph->Order ||
        Source != (CU_DEVICE_POINTER)OrderGraph->CuDeviceOrder ||
        ByteCount != OrderGraph->Info->OrderSizeInBytes) {
        return OriginalOrderCopy(Destination, Source, ByteCount, Stream);
    }

    //
    // An out-of-range edge in either width. Leave the device order intact.
    //

    memset(Destination, 0xff, ByteCount);
    InterlockedIncrement(&OperationCalls);
    return CUDA_SUCCESS;
}

static
HRESULT
STDAPICALLTYPE
CheckInvalidOrder(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PCU Cu = Graph->CuSolveContext->DeviceContext->Cu;

    //
    // Only the single-worker case replaces the download during comparison.
    //

    Graph->Vtbl->IsAcyclic = GraphCuInterface.IsAcyclic;
    OrderGraph = Graph;
    OriginalOrderCopy = Cu->MemcpyDtoHAsync;
    Cu->MemcpyDtoHAsync = CopyInvalidOrder;
    Result = GraphCuInterface.IsAcyclic(Graph);
    Cu->MemcpyDtoHAsync = OriginalOrderCopy;
    OrderGraph = NULL;
    return Result;
}

static
HRESULT
STDAPICALLTYPE
LoadWithSpareFailure(
    _In_ PGRAPH Graph
    )
{
    PGRAPH Winner;
    HRESULT Result;

    if (FailSpareLoad && Graph == Graph->CuSolveContext->HostSpareGraph) {
        Winner = Graph->Context->BestGraph;
        if (Graph->Attempt != 2 || Graph->Context->FinishedCount != 1 ||
            !Winner || Winner != Graph->CuSolveContext->HostGraph ||
            !Winner->CuDeviceAssigned) {
            return E_UNEXPECTED;
        }
        Result = OriginalLoadInfo(Graph);
        if (Result != S_OK || !Graph->CuDeviceAssigned) {
            return E_UNEXPECTED;
        }
        return E_OUTOFMEMORY;
    }
    Result = OriginalLoadInfo(Graph);
    if (Result == S_OK &&
        Graph->Context->Table->TableCreateFlags.CompareGpuAndCpuGraphs) {

        //
        // Simulate a disagreement after the GPU accepts the known seeds.
        //

        if (OperationError == PH_E_INVARIANT_CHECK_FAILED) {
            Graph->Vtbl->IsAcyclic = CheckInvalidOrder;
        } else if (OperationError == PH_E_GRAPH_CYCLIC_FAILURE) {
            Graph->CpuGraph->Vtbl->IsAcyclic = FailGraphOperation;
        } else {
            Graph->CpuGraph->Vtbl->AddKeys = FailCpuAddKeys;
        }
    }
    return Result;
}

static
CU_RESULT
FailStreamSync(
    _In_ CU_STREAM Stream
    )
{
    UNREFERENCED_PARAMETER(Stream);
    return CUDA_ERROR_INVALID_VALUE;
}

static
CU_RESULT
FailKeyCopy(
    _In_ CU_DEVICE_POINTER Destination,
    _In_reads_bytes_(ByteCount) PVOID Source,
    _In_ SIZE_T ByteCount,
    _In_opt_ CU_STREAM Stream
    )
{
    UNREFERENCED_PARAMETER(Destination);
    UNREFERENCED_PARAMETER(Source);
    UNREFERENCED_PARAMETER(ByteCount);
    UNREFERENCED_PARAMETER(Stream);
    return CUDA_ERROR_INVALID_VALUE;
}

//
// Keep the pool alive so context destruction cannot mask an unmatched push.
//

static
HRESULT
CheckFailedKeyCopy(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_KEYS Keys
    )
{
    HRESULT Result;
    PCU_CONTEXT Before;
    PCU_CONTEXT After;
    PCU Cu = Context->Cu;
    PCU_MEMCPY_HOST_TO_DEVICE_ASYNC Copy = Cu->MemcpyHtoDAsync;

    if (CU_FAILED(Cu->CtxGetCurrent(&Before))) {
        return E_UNEXPECTED;
    }
    Cu->MemcpyHtoDAsync = FailKeyCopy;
    Result = CopyKeysToDevices(Context, Keys);
    Cu->MemcpyHtoDAsync = Copy;
    if (Result != PH_E_CUDA_DRIVER_API_CALL_FAILED ||
        CU_FAILED(Cu->CtxGetCurrent(&After)) || Before != After) {
        return E_UNEXPECTED;
    }

    return S_OK;
}

typedef enum _SOLVER_REUSE_ACTION {
    SolveNormally,
    FailCreation,
    ToggleQuiet,
    FailLoad,
    SkipCheck,
    ChangeHash,
    MinimumAttempts,
    MaximumAttempts,
    WarpCollision,
    FailWorker,
    FailVerify,
    CpuCollision,
    CpuCycle,
    InvalidGpuOrder,
    FailSync,
    SolutionTarget,
    InvalidDevice,
    InvalidLaunch,
    TwoGpuWorkers,
    OneGpuWorker
} SOLVER_REUSE_ACTION;

typedef struct _SOLVER_REUSE_CASE {
    ULONG Budget;
    ULONG CoverageKeys;
    SOLVER_REUSE_ACTION Action;
} SOLVER_REUSE_CASE, *PSOLVER_REUSE_CASE;

//
// Online table creation normally uses a fresh context. Exercise consecutive
// creates on one raw context, changing the budget and crossing the minimum
// key count for coverage in both directions. The final hash change rotates
// the first product by two bits, so an old assignment fails the index check.
//

static
int
CheckSolverReuse(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ BOOLEAN Mixed
    )
{
    const SOLVER_REUSE_CASE Cases[] = {
        { 1, 0, SolveNormally },
        { 2, 0, FailCreation },
        { 1, 0, FailWorker },
        { 1, 0, FailVerify },
        { 2, 0, CpuCollision },
        { 2, 0, CpuCycle },
        { 2, 0, InvalidGpuOrder },
        { 1, 0, SolveNormally },
        { 2, 0, FailLoad },
        { 1, 0, SolveNormally },
        { 2, 0, SolveNormally },
        { 2, 0, ToggleQuiet },
        { 1, 0, SolveNormally },
        { 0, 0, SolveNormally },
        { 2, 0, SolveNormally },
        { 0, 0, SolveNormally },
        { 2, 0, MinimumAttempts },
        { 2, 0, MaximumAttempts },
        { 1, 0, WarpCollision },
        { 1, 0, SolveNormally },
        { 2, 0, SolutionTarget },
        { 1, 0, InvalidDevice },
        { 1, 0, InvalidLaunch },
        { 1, 2, SolveNormally },
        { 1, 3, SolveNormally },
        { 1, 3, SolveNormally },
        { 1, 2, SolveNormally },
        { 1, 3, SolveNormally },
        { 1, 3, TwoGpuWorkers },
        { 1, 3, SolveNormally },
        { 1, 3, OneGpuWorker },
        { 1, 0, SkipCheck },
        { 2, 0, SolveNormally },
        { 1, 0, ChangeHash },
        { 1, 0, SolveNormally },
        { 1, 0, FailSync },
        { 1, 0, SolveNormally },
    };
    ULONG Values[] = { 0, 1, 2 };
    ULONG Seeds[] = { 0x80000001u, 0x08000001u, 0x00200200u };
    PGRAPH_ASSIGN Assign;
    PGRAPH_VERIFY Verify;
    ULONG CollidingSeeds[] = { 1, 1, 0 };
    ULONG Ordinal = Online->CuDeviceOrdinal;
    ULONG Threads[] = { 128, 256 };
    ULONG GpuWorkers;
    SOLVER_REUSE_ACTION Action;
    ULONG Count;
    ULONG KeyIndex;
    ULONG Actual;
    ULONG Index = 0;
    ULONG Expected;
    BOOLEAN Coverage;
    PGRAPH Spare;
    HRESULT Result;
    PERFECT_HASH_HASH_FUNCTION_ID Hash;
    PPERFECT_HASH_KEYS Keys = NULL;
    PPERFECT_HASH_TABLE Table = NULL;
    PPERFECT_HASH_CONTEXT Context = NULL;
    PERFECT_HASH_KEYS_LOAD_FLAGS Load = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[7] = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };

    InitializeTableOptions(1, &Ordinal, &Flags, &Create, Params);
    Flags.NoFileIo = TRUE;
    Params[5].AsULong = ARRAYSIZE(Values);
    Create.NumberOfElements = 4;

    OriginalLoadInfo = GraphCuInterface.LoadInfo;
    GraphCuInterface.LoadInfo = LoadWithSpareFailure;
    Result = Online->Online->Vtbl->CreateInstance(Online->Online,
                                                  NULL,
                                                  &IID_PERFECT_HASH_CONTEXT,
                                                  PPV(&Context));
    if (Result != S_OK) {
        goto End;
    }
    Result = Context->Vtbl->SetMaximumConcurrency(Context, Mixed ? 2 : 1);
    if (Result != S_OK) {
        goto End;
    }
    Result = PerfectHashContextInitializeRng(Context, &Flags, &Create);
    if (Result != S_OK) {
        goto End;
    }
    Result = PerfectHashContextInitializeLowMemoryMonitor(Context, FALSE);
    if (Result != S_OK) {
        goto End;
    }
    OriginalCreateInstance = Context->Vtbl->CreateInstance;
    for (Index = 0; Index < ARRAYSIZE(Cases); Index++) {
        Action = Cases[Index].Action;
        if ((Mixed && !Cases[Index].CoverageKeys) ||
            (!Mixed && (Action == TwoGpuWorkers || Action == OneGpuWorker))) {
            continue;
        }
        if (Action == OneGpuWorker) {
            Result = Context->Vtbl->SetMaximumConcurrency(Context, 1);
            if (Result != S_OK) {
                goto End;
            }
        }
        GpuWorkers = (Action == TwoGpuWorkers ? 2 : 1);
        Params[0].AsULong = GpuWorkers;
        Params[2].AsValueArray.Values = (Action == WarpCollision ?
                                         CollidingSeeds : Seeds);
        FailSpareLoad = (Action == FailLoad);
        Hash = (Action == ChangeHash ?
                PerfectHashHashMulshrolate2RXFunctionId :
                PerfectHashHashMultiplyShiftRXFunctionId);
        Flags.Quiet = (Action != ToggleQuiet);
        Flags.SkipGraphVerification = (Action == SkipCheck);
        Flags.CompareGpuAndCpuGraphs = (Action == CpuCollision ||
                                        Action == CpuCycle ||
                                        Action == InvalidGpuOrder);
        if (Action == InvalidGpuOrder) {
            OperationCalls = 0;
            OperationError = PH_E_INVARIANT_CHECK_FAILED;
        } else if (Flags.CompareGpuAndCpuGraphs) {
            OperationError = (Action == CpuCycle ?
                              PH_E_GRAPH_CYCLIC_FAILURE :
                              PH_E_GRAPH_VERTEX_COLLISION_FAILURE);
        }
        Flags.FindBestGraph = (Cases[Index].CoverageKeys != 0);
        Count = (Flags.FindBestGraph ? Cases[Index].CoverageKeys :
                                      ARRAYSIZE(Values));
        Params[4].Id = (Flags.FindBestGraph ?
                        TableCreateParameterBestCoverageAttemptsId :
                        TableCreateParameterFixedAttemptsId);
        Params[4].AsULongLong = Cases[Index].Budget;
        if (Action == MinimumAttempts) {
            Params[4].Id = TableCreateParameterMinAttemptsId;
        } else if (Action == MaximumAttempts) {
            Params[4].Id = TableCreateParameterMaxAttemptsId;
        } else if (Action == SolutionTarget) {
            Params[4].Id = TableCreateParameterTargetNumberOfSolutionsId;
        }
        Ordinal = (Action == InvalidDevice ? 0x7fffffffu :
                   Online->CuDeviceOrdinal);
        Create.NumberOfElements = (Flags.FindBestGraph ? 7 :
                                   Cases[Index].Budget ? 5 : 4);
        if (Action == InvalidLaunch) {
            Create.NumberOfElements = 5;
            Params[4].Id = TableCreateParameterCuDevicesThreadsPerBlockId;
            Params[4].AsValueArray.Values = Threads;
            Params[4].AsValueArray.NumberOfValues = ARRAYSIZE(Threads);
            Params[4].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
        }
        Result = Context->Vtbl->CreateInstance(Context,
                                               NULL,
                                               &IID_PERFECT_HASH_KEYS,
                                               PPV(&Keys));
        if (Result != S_OK) {
            goto End;
        }
        Result = PerfectHashKeysLoadFromArray(Keys, &Load, sizeof(ULONG),
                                              Count, Values);
        if (Result != S_OK) {
            goto End;
        }
        Result = Context->Vtbl->CreateInstance(Context,
                                               NULL,
                                               &IID_PERFECT_HASH_TABLE,
                                               PPV(&Table));
        if (Result != S_OK) {
            goto End;
        }
        Assign = GraphCuInterface.Assign;
        Verify = GraphCuInterface.Verify;
        if (Action == FailWorker) {
            OperationError = PH_E_CUDA_ERROR;
            GraphCuInterface.Assign = FailGraphOperation;
        } else if (Action == FailVerify) {
            OperationError = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            GraphCuInterface.Verify = FailGraphOperation;
        } else if (Action == FailSync) {

            //
            // Fail the key upload barrier on the previous table's pool.
            // Without console input, shutdown must stop the console loop
            // before it can drain. The failed pool must be discarded.
            //

            if (!Context->Cu) {
                Result = E_UNEXPECTED;
                goto End;
            }
#ifdef PH_WINDOWS
            Context->InputHandle = NULL;
#endif
            OperationError = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            Context->Cu->StreamSynchronize = FailStreamSync;
        }
        //
        // Changing only the output policy must reuse the previous pair.
        // Fail a new spare allocation so any rebuild fails the test.
        //

        if (Action == FailCreation || Action == ToggleQuiet) {
            Context->Vtbl->CreateInstance = FailSpareCreation;
        }
        Result = Table->Vtbl->Create(Table, Context,
                                     PerfectHashChm02AlgorithmId,
                                     Hash,
                                     PerfectHashAndMaskFunctionId,
                                     Keys, &Flags, &Create);
        GraphCuInterface.Assign = Assign;
        GraphCuInterface.Verify = Verify;
        Context->Vtbl->CreateInstance = OriginalCreateInstance;
        for (KeyIndex = 0; Result == S_OK && KeyIndex < Count; KeyIndex++) {
            Result = Table->Vtbl->Index(Table, Values[KeyIndex], &Actual);
            if (Result == S_OK && Actual != KeyIndex) {
                Result = PH_E_TABLE_VERIFICATION_FAILED;
            }
        }
        if (Index == 0 && Result == S_OK) {
            Result = CheckFailedKeyCopy(Context, Keys);
        }
        RELEASE(Table);
        RELEASE(Keys);
        if (Flags.CompareGpuAndCpuGraphs) {
            if (Result != PH_E_INVARIANT_CHECK_FAILED ||
                Context->Attempts != 1 ||
                Context->CyclicGraphFailures != 0 ||
                Context->GpuAndCpuIsAcyclicSuccess != 0 ||
                (Action == InvalidGpuOrder &&
                 (OperationCalls != 1 ||
                  Context->GpuAndCpuAddKeysSuccess != 1)) ||
                Context->GpuAddKeysSuccessButCpuAddKeysFailures !=
                    (Action == CpuCollision) ||
                Context->GpuIsAcyclicButCpuIsCyclicFailures !=
                    (Action == CpuCycle)) {
                Result = E_UNEXPECTED;
                goto End;
            }
            continue;
        }
        if (Action == FailSync && !StopSolving(Context)) {
            Result = E_UNEXPECTED;
            goto End;
        }
        if (Action == FailWorker || Action == FailVerify ||
            Action == FailSync) {
            HRESULT Failure = (Action == FailVerify ?
                               PH_E_TABLE_VERIFICATION_FAILED :
                               OperationError);

            if (Result != Failure || Context->Cu ||
                Context->CuSolveContexts || Context->CuRuntimeContext) {
                Result = E_UNEXPECTED;
                goto End;
            }
            continue;
        }
        if (Action == WarpCollision) {
            if (Result != PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION ||
                Context->WarpVertexCollisionFailures != 1) {
                Result = E_UNEXPECTED;
                goto End;
            }
            continue;
        }
        if (Action == InvalidLaunch) {
            if (Result !=
                PH_E_CU_THREADS_PER_BLOCK_COUNT_MUST_MATCH_CU_DEVICES_COUNT) {
                Result = E_UNEXPECTED;
                goto End;
            }
            continue;
        }
        if (Action == InvalidDevice) {
            if (Result != PH_E_INVALID_CU_DEVICES) {
                Result = E_UNEXPECTED;
                goto End;
            }
            continue;
        }
        if (FailSpareLoad || Action == FailCreation) {
            if (Result != PH_I_OUT_OF_MEMORY || Context->GpuGraphs ||
                Context->Cu || Context->CuSolveContexts ||
                Context->CuRuntimeContext) {
                Result = E_UNEXPECTED;
                goto End;
            }
            continue;
        }
        if (Result != S_OK) {
            goto End;
        }
        Coverage = (Cases[Index].CoverageKeys == ARRAYSIZE(Values));
        if (Mixed) {
            Expected = (Coverage ? 2 : 1);
            if (FindBestGraph(Context) != Coverage ||
                Context->CuConcurrency != GpuWorkers ||
                Context->NumberOfCpuGraphs !=
                    (Context->MaximumConcurrency - GpuWorkers) * Expected ||
                Context->NumberOfGpuGraphs != GpuWorkers * Expected) {
                Result = E_UNEXPECTED;
                goto End;
            }
            continue;
        }
        Expected = (Cases[Index].Budget ? Cases[Index].Budget : 1);
        Spare = Context->CuSolveContexts->SolveContexts[0].HostSpareGraph;
        if (Context->Attempts != Expected ||
            Context->WarpVertexCollisionFailures != 0 ||
            Context->FinishedCount != Expected ||
            FindBestGraph(Context) != Coverage ||
            SkipGraphVerification(Context->GpuGraphs[0]) !=
                (Action == SkipCheck) ||
            (Spare && IsGraphInfoLoaded(Spare)) != (Expected > 1 || Coverage)) {
            Result = E_UNEXPECTED;
            goto End;
        }
    }

End:
    GraphCuInterface.LoadInfo = OriginalLoadInfo;
    RELEASE(Table);
    RELEASE(Keys);
    RELEASE(Context);
    if (Result != S_OK) {
        fprintf(stderr, "Solver reuse case %u failed: 0x%08x\n",
                (unsigned)Index, (unsigned)Result);
        return 1;
    }
    return 0;
}

int
main(
    _In_ int Argc,
    _In_reads_(Argc) char **Argv
    )
{
    int Ordinal = 0;
    int ExitCode;
    HRESULT Result;
    PH_ONLINE_JIT_CONTEXT *Online = NULL;
    BOOLEAN Budget = (Argc == 2 && strcmp(Argv[1], "--budget") == 0);

    if (!Budget && Argc != 1) {
        return 1;
    }
    if (Budget && GetMaximumProcessorCount(ALL_PROCESSOR_GROUPS) < 2) {
        fprintf(stderr, "Budget test requires two host processors.\n");
        return 77;
    }

    ExitCode = SelectChm02TestDevice(Budget ? 2 : 1, &Ordinal);
    if (ExitCode != 0) {
        if (ExitCode == 77) {
            fprintf(stderr, "No compatible CUDA device for Chm02.\n");
        }
        return ExitCode;
    }

    Result = PhOnlineJitOpen(&Online);
    if (Result != S_OK) {
        fprintf(stderr, "Online open failed: 0x%08x\n", (unsigned)Result);
        return 1;
    }

    Result = PhOnlineJitSetCudaSolveOptions(Online, Ordinal, 1, 32);
    if (Result != S_OK) {
        PhOnlineJitClose(Online);
        return 1;
    }

    if (Budget) {
        ExitCode = CheckBudget(Online, 0x80000001u, 0xc0000001u, 0, TRUE);
        if (ExitCode == 0) {
            ExitCode = CheckBudget(Online, 0x80000001u, 0xc0000001u, 0, FALSE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckBudget(Online, 0x08000001u, 0x08000003u, 1, FALSE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckBudget(Online, 0x02000001u, 0x02000003u, 3, FALSE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckAttemptCap(Online,
                                       TableCreateParameterFixedAttemptsId);
        }
        if (ExitCode == 0) {
            ExitCode = CheckAttemptCap(Online,
                                       TableCreateParameterMaxAttemptsId);
        }
        if (ExitCode == 0) {
            ExitCode = CheckMixedLoadFailure(Online);
        }
        if (ExitCode == 0) {
            ExitCode = CheckMixedMinimum(Online, FALSE, TRUE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckMixedMinimum(Online, FALSE, FALSE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckMixedMinimum(Online, TRUE, FALSE);
        }
    } else {
        ExitCode = CheckAssignmentFailures(Online);
        if (ExitCode == 0) {
            ExitCode = CheckRetainedWinner(Online, FALSE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckRetainedWinner(Online, TRUE);
        }
    }
    if (ExitCode == 0) {
        ExitCode = CheckSolverReuse(Online, Budget);
    }

    PhOnlineJitClose(Online);
    return ExitCode;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

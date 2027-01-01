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
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <string.h>
#ifndef PH_WINDOWS
#include <unistd.h>
#endif
#ifdef PH_LINUX
#include <errno.h>
#include <sys/mman.h>
#endif

extern
int
SelectChm02TestDevice(
    _In_ int Workers,
    _Out_ int *Ordinal
    );

extern
int
SelectNextChm02TestDevice(
    _In_ int First,
    _In_ int Workers,
    _Out_ int *Ordinal
    );

extern GRAPH_VTBL GraphInterface;
extern GRAPH_CU_VTBL GraphCuInterface;

static HRESULT OperationError;
static volatile LONG OperationCalls;
static PGRAPH_VERIFY OriginalVerify;
static PGRAPH_RESET OriginalReset;
static PGRAPH_RESET OriginalCpuReset;
static BOOLEAN GpuFirst;
static BOOLEAN FailCpuSpare;
static volatile LONG CpuAddFailures;
static volatile LONG RetiredPass;
static volatile LONG CancelledPeers;
static volatile LONG SpareResets;
static PGRAPH_LOAD_INFO OriginalLoadInfo;
static BOOLEAN FailSpareLoad;
static BOOLEAN InjectComparison;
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

static GRAPH_VERIFY VerifyWithInvalidGrid;

static
int
CheckAssignmentFailures(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ BOOLEAN PendingError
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

    //
    // Keep intentional CUDA errors in the dedicated caller-error test.
    // A rejected verification launch must leave its error for the caller.
    //

    if (PendingError) {
        cudaError_t Error;
        BOOLEAN ErrorMatches;

        OriginalVerify = GraphCuInterface.Verify;
        GraphCuInterface.Verify = VerifyWithInvalidGrid;
        Result = PhOnlineJitCreateTable32Ex(Online,
                                            PhOnlineJitHashMulshrolate4RX,
                                            Keys,
                                            ARRAYSIZE(Keys),
                                            Flags,
                                            &Table);
        GraphCuInterface.Verify = OriginalVerify;
        Error = cudaGetLastError();
#if defined(PH_TEST_STATIC_CUDART) && PH_TEST_STATIC_CUDART
        ErrorMatches = (Error == cudaSuccess);
#else
        ErrorMatches = (Error == cudaErrorInvalidConfiguration ||
                        Error == cudaErrorInvalidValue);
#endif
        if (OperationError != PH_E_CUDA_ERROR ||
            Result != PH_E_TABLE_VERIFICATION_FAILED || Table ||
            !ErrorMatches) {
            fprintf(stderr,
                    "Invalid CUDA grid: verify=0x%08x result=0x%08x "
                    "table=%p error=%d\n",
                    (unsigned)OperationError, (unsigned)Result,
                    (void *)Table, (int)Error);
            goto End;
        }

        if (cudaSetDevice(-1) != cudaErrorInvalidDevice ||
            cudaPeekAtLastError() != cudaErrorInvalidDevice) {
            fprintf(stderr, "Could not set the caller's CUDA error.\n");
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

    if (PendingError && cudaGetLastError() != cudaErrorInvalidDevice) {
        fprintf(stderr, "CUDA retry changed the caller's pending error.\n");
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
    _Inout_opt_ _Interlocked_operand_ volatile LONG *Counter,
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

    Result = (IsCuGraph(Graph) ? OriginalReset : OriginalCpuReset)(Graph);
    if (Result == PH_S_GRAPH_SOLVING_STOPPED ||
        Result == PH_S_FIXED_ATTEMPTS_REACHED ||
        Result == PH_S_MAX_ATTEMPTS_REACHED) {
        InterlockedCompareExchange(&RetiredPass, 1, 0);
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

        Wait = WaitForPeer(Graph, &RetiredPass, 1);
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
    _In_ BOOLEAN ExpectExhaustion,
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
        Result = PhOnlineJitSetCreateSeeds(Online, Seeds, ARRAYSIZE(Seeds));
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

    if (ExpectExhaustion) {
        return (Result != PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED ||
                Table || RetiredPass != 1);
    }
    if (Result != S_OK || RetiredPass != 1 ||
        Metrics.NumberOfAttempts != 1 ||
        Metrics.NumberOfFailedAttempts != 0) {
        fprintf(stderr,
                "One-attempt budget failed: result=0x%08x retired=%ld\n",
                (unsigned)Result,
                (long)RetiredPass);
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

static
int
CompareTestKeys(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    ULONG A;
    ULONG B;

    // The online and internal entry points take uint32_t and ULONG.
    memcpy(&A, Left, sizeof(A));
    memcpy(&B, Right, sizeof(B));

    return (A > B) - (A < B);
}

//
// Scope driver hooks to the ordered coordinator's Reset. This prevents
// graph rundown from hiding a missing wait on a partially submitted wave.
//

typedef enum _BATCH_FAULT {
    CorruptRejectedSeed,
    PromoteCyclicGraph,
    RejectAcyclicGraph,
    FailFirstDrain,
    FailSecondLaunch,
    FailLaunchAndDrain,
    FailLaunchAndPop,
    FailLoadAndPop,
    FailFallbackDrain,
    FailSecondCopy,
    FailSecondDrain,
    FallBackAfterWave,
    FailFirstGraphLoad,
    FailGraphRundown,
    FailPoolRundown,
    FailOnlineRundown,
    DenyFirstDeferredFree,
    FailAfterDeferredFree,
    DenyIdentityQueries,
    FailGraphRundownPush,
    FailBothGraphPushes,
    FailPoolRundownPush,
    FailFirstPoolPass,
    FailInstalledPush,
    FailPendingPop,
    FailEagerSpareLoad,
    TimedWinner,
    ExpireDuringSetup,
    ExpireDuringGraphLoad,
    ExpireDuringLastLoad,
    FailBothGraphLoads,
    LimitToOneRow,
    LimitToThreeRows,
    RetryWithoutFault,
    ScreenOnSecondWorker,
    DenyFirstScratch,
    DenyLastScratch,
    SecondDeviceWinner,
    ObserveHash,
    ObserveWideBatch,
    HideWideBatch,
    HideShardBatch,
    DenyWideScratch
} BATCH_FAULT;

typedef struct _BATCH_PROBE {
    BATCH_FAULT Fault;
    PERFECT_HASH_HASH_FUNCTION_ID Hash;
    uint32_t Mode;
    volatile LONG Loads;
    PCU_MEM_ALLOC MemAlloc;
    PPH_CU_ALLOCATE_ASYNC AllocateAsync;
    PCU_MEM_FREE MemFree;
    CU_DEVICE_POINTER FailFree;
    ULONG FreeCalls;
    ULONG PoolPushes;
    ULONG DeniedPops;
    ULONG PoolUnbinds;
    PPH_CU_POINTER_GET_ATTRIBUTES Query;
    ULONG IdentityQueries;
    ULONG FailedObservations;
    PGRAPH Target;
    BOOLEAN OrderAllocated;
    BOOLEAN RolledBack;
    BOOLEAN Verified;
    ULONG ExpectedMask;
    LONG OtherOrdinal;
    ULONG LaunchMask;
    PPH_CU_MEMORY_INFO MemoryInfo;
    SIZE_T AllocationLimit;
    SIZE_T ExpectedBytes;
    BOOLEAN ClampSms;
    BOOLEAN Declined;
    BOOLEAN ReducedRamp;
    BOOLEAN NarrowTail;
    ULONG Workers;
    ULONG MemoryQueries;
    ULONG DeniedQuery;
    ULONG RowLimit;
    ULONG Launches;
    ULONG CopyMask;
    ULONG DrainMask;
    BOOLEAN Injected;
    BOOLEAN EarlyCopy;
    BOOLEAN Published;
    BOOLEAN HighDegree;
    BOOLEAN Asymmetric;
    BOOLEAN Wide;
    BOOLEAN Fallback;
    PPERFECT_HASH_CONTEXT Retained;
    PPH_CU_DEVICE_CONTEXT Devices;
    PPH_CU_LAUNCH_BATCH Launch;
    PCU_MEMCPY_DEVICE_TO_HOST_ASYNC Copy;
    PCU_STREAM_SYNCHRONIZE Wait;
    PCU WorkerCu;
    PCU_CTX_POP_CURRENT Pop;
    PCU_CTX_SET_CURRENT SetCurrent;
    PCU_CTX_PUSH_CURRENT Push;
    PCU_CTX_GET_CURRENT GetCurrent;
    PCU_CONTEXT Caller;
} BATCH_PROBE;

static BATCH_PROBE Probe;
static PGRAPH_SET_INFO OriginalSetInfo;

//
// Expire the compatibility coordinator's deadline after the uploads but
// before worker submission. No worker should call LoadInfo on this pass.
//

static
HRESULT
STDAPICALLTYPE
ExpireBeforeSubmission(
    _In_ PGRAPH Graph,
    _In_ PGRAPH_INFO Info
    )
{
    HRESULT Result = OriginalSetInfo(Graph, Info);

    if (Result == S_OK && Graph->Context->SolveDeadlineMilliseconds) {
        Graph->Context->SolveDeadlineMilliseconds = 1;
        Probe.Injected = TRUE;
    }
    return Result;
}

//
// Repeat device selection before worker submission. Mask cooperative
// support on the first record only, even when both share one ordinal.
//

static
HRESULT
STDAPICALLTYPE
SelectSecondWorker(
    _In_ PGRAPH Graph,
    _In_ PGRAPH_INFO Info
    )
{
    PPERFECT_HASH_CONTEXT Context = Info->Context;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;
    PPH_CU_DEVICE_CONTEXT Devices;
    PPH_CU_DEVICE Saved;
    PH_CU_DEVICE First;

    if (Graph == Context->GpuGraphs[0]) {
        Devices = Runtime->CuDeviceContexts->DeviceContexts;
        Saved = Devices[0].Device;
        First = *Saved;
        First.Attributes.CooperativeLaunch = FALSE;
        Devices[0].Device = &First;
        ResetChm02GraphRolesAndSolveState(Context);
        Devices[0].Device = Saved;
        if (!Runtime->UseBatch || Runtime->DeviceCount != 1 ||
            Runtime->BatchDevices[0] != &Devices[1]) {
            return E_UNEXPECTED;
        }
    }
    return OriginalSetInfo(Graph, Info);
}

//
// Budget for one or three resident rows. On a pair, leave just enough
// for the result records on the first or last device, denying all rows.
//

static
CU_RESULT
STDAPICALLTYPE
LimitedMemoryInfo(
    _Out_ PSIZE_T FreeBytes,
    _Out_ PSIZE_T TotalBytes
    )
{
    SIZE_T PerRow = Probe.Target->NumberOfVertices * sizeof(ULONGLONG);
    ULONG Rows = (Probe.RowLimit ? Probe.RowLimit : 1);

    if (++Probe.MemoryQueries == Probe.DeniedQuery) {
        Rows = 0;
        Probe.Injected = TRUE;
    }
    *FreeBytes = 4 * (PH_CU_BATCH_RESULT_BYTES + Rows * PerRow);
    *TotalBytes = *FreeBytes;
    return CUDA_SUCCESS;
}

static
HRESULT
LaunchBatchWithFault(
    _In_ PPH_CU_BATCH Batch,
    _In_ CU_STREAM Stream
    )
{
    HRESULT Result;
    ULONG Mask = 1;

    if (Probe.Fault == ObserveHash) {
        BOOLEAN Fast = (Probe.Mode == PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE);

        if (Batch->HashFunctionId != Probe.Hash || !Batch->Normalize ||
            Batch->Bipartite != (Probe.Mode != 0) ||
            Batch->FastRange != Fast ||
            (Fast && (Batch->Bank1Vertices != Batch->Bank2Vertices) !=
                     Probe.Asymmetric)) {
            return E_UNEXPECTED;
        }
    } else if (Stream == Probe.Devices[1].Stream) {
        Mask = 2;
    }

    if (Probe.Fault == FallBackAfterWave && Probe.DrainMask &&
        (Probe.ExpectedMask == 1 || Mask == 2)) {
        Probe.Injected = TRUE;
        return PH_E_NOT_IMPLEMENTED;
    }
    if (Probe.Fault == FailSecondLaunch && Mask == 2) {
        Probe.Injected = TRUE;
        return PH_E_CUDA_ERROR;
    }
    if (Probe.Fault == SecondDeviceWinner && Mask == 2 &&
        (Batch->Attempt != 5 || Batch->Width != 4)) {
        return E_UNEXPECTED;
    }
    if (Probe.Fault == RetryWithoutFault && !Probe.LaunchMask) {
        PH_CU_BATCH Invalid = *Batch;

        if (Batch->Offset != 3) {
            return E_UNEXPECTED;
        }

        //
        // Reject an unknown packet version before submitting any work.
        //

        Invalid.SizeOfStruct--;
        if (Probe.Launch(&Invalid, Stream) != E_INVALIDARG) {
            return E_UNEXPECTED;
        }
        Invalid = *Batch;
        Invalid.Reserved = 1;
        if (Probe.Launch(&Invalid, Stream) != E_INVALIDARG) {
            return E_UNEXPECTED;
        }
    }
    Result = Probe.Launch(Batch, Stream);

    //
    // A cooperative device can run each of these small packets. Once
    // scratch is available, no curated hash may decline the launch.
    //

    if (Probe.Fault == ObserveHash && Result == PH_E_NOT_IMPLEMENTED) {
        return E_UNEXPECTED;
    }
    if (Result == S_OK) {
        Probe.LaunchMask |= Mask;
        if (Probe.DeniedQuery) {
            if (Mask != Probe.ExpectedMask || Batch->Rows != 1) {
                return E_UNEXPECTED;
            }
            Probe.Launches++;
        } else if (Probe.RowLimit) {
            ULONG Width = 8;

            //
            // One row runs eight candidates per grid. Three rows
            // follow the first-winner ramp up to 24 candidates.
            //

            if (Probe.RowLimit == 3 && Probe.Launches) {
                Width = (Probe.Launches == 1 ? 16 : 24);
            }
            if (Batch->Rows != Probe.RowLimit || Batch->Width != Width) {
                return E_UNEXPECTED;
            }
            Probe.Launches++;
        }

        //
        // Report the submission error after queueing real work. The
        // coordinator must drain every stream, even without a copy.
        //

        if (Probe.ExpectedMask == 1 || Mask == 2) {
            if (Probe.Fault == FailLaunchAndDrain ||
                Probe.Fault == FailLaunchAndPop) {
                return PH_E_CUDA_ERROR;
            }
            if (Probe.Fault == FailFallbackDrain) {
                return PH_E_NOT_IMPLEMENTED;
            }
        }
    }
    return Result;
}

static
CU_RESULT
CopyBatchResults(
    _Out_writes_bytes_(Bytes) PVOID Target,
    _In_ CU_DEVICE_POINTER Source,
    _In_ SIZE_T Bytes,
    _In_opt_ CU_STREAM Stream
    )
{
    ULONG Index = (Stream == Probe.Devices[1].Stream ? 1 : 0);

    if (Target == Probe.Devices[Index].BatchResults) {
        Probe.CopyMask |= 1u << Index;
        if (Probe.LaunchMask != Probe.ExpectedMask) {
            Probe.EarlyCopy = TRUE;
        }
        if (Probe.Fault == FailSecondCopy && Index == 1) {
            Probe.Injected = TRUE;
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return Probe.Copy(Target, Source, Bytes, Stream);
}

static
CU_RESULT
DrainBatchStream(
    _In_ CU_STREAM Stream
    )
{
    CU_RESULT Status;
    PPH_CU_CANDIDATE Lane;
    ULONG Mask = (Stream == Probe.Devices[1].Stream ? 2 : 1);

    //
    // Refuse the wait on a submitted copy. Only teardown can drain it.
    //

    if ((Probe.CopyMask & Mask) &&
        ((Probe.Fault == FailFirstDrain && Mask == 1) ||
         (Probe.Fault == FailSecondDrain && Mask == 2))) {
        Probe.Injected = TRUE;
        Probe.DrainMask |= Mask;
        return CUDA_ERROR_INVALID_VALUE;
    }
    Status = Probe.Wait(Stream);
    if (CU_FAILED(Status)) {
        return Status;
    }
    Probe.DrainMask |= Mask;
    if (Mask == 1 && !Probe.CopyMask &&
        (Probe.Fault == FailLaunchAndDrain ||
         Probe.Fault == FailFallbackDrain)) {
        Probe.Injected = TRUE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (!(Probe.CopyMask & Mask)) {
        return Status;
    }

    //
    // Serial peeling rejects the first candidate. Alter the completed
    // result before the coordinator can copy it into the attempt queue.
    //

    Lane = Probe.Devices[0].BatchResults;
    if (Mask == 1 && Probe.Fault == RejectAcyclicGraph &&
        Lane->Deleted == 4096) {
        Lane->Deleted--;
        Probe.Injected = TRUE;
    } else if (Mask == 1 && Lane->Deleted < 4096) {
        if (Probe.Fault == CorruptRejectedSeed) {
            Lane->Seeds[0] ^= 2;
            Probe.Injected = TRUE;
        } else if (Probe.Fault == PromoteCyclicGraph) {
            Lane->Deleted = 4096;
            Probe.Injected = TRUE;
        }
    }
    return Status;
}

//
// Fail Assigned after Order on the targeted primary or eager spare.
// Match the output field so intervening allocations stay untouched.
//

static
_Success_(return != FALSE)
BOOLEAN
DenyAssignedAllocation(
    _Out_ PCU_DEVICE_POINTER DevicePointer
    )
{
    if (DevicePointer == (PCU_DEVICE_POINTER)&Probe.Target->CuDeviceAssigned) {
        Probe.Retained = Probe.Target->Context;
        Probe.Retained->Vtbl->AddRef(Probe.Retained);
        if (Probe.Fault == ExpireDuringLastLoad) {
            Probe.Retained->SolveDeadlineMilliseconds = 1;
        }
        Probe.OrderAllocated = (Probe.Target->CuDeviceOrder != NULL);
        *DevicePointer = 0;
        Probe.Injected = TRUE;
        return TRUE;
    }
    return FALSE;
}

static
CU_RESULT
FailAssignedAllocation(
    _Out_ PCU_DEVICE_POINTER Pointer,
    _In_ SIZE_T Bytes
    )
{
    return (DenyAssignedAllocation(Pointer) ? CUDA_ERROR_OUT_OF_MEMORY :
            Probe.MemAlloc(Pointer, Bytes));
}

static
CU_RESULT
STDAPICALLTYPE
FailAssignedAllocationAsync(
    _Out_ PCU_DEVICE_POINTER Pointer,
    _In_ SIZE_T Bytes,
    _In_ PVOID Pool,
    _In_ CU_STREAM Stream
    )
{
    return (DenyAssignedAllocation(Pointer) ? CUDA_ERROR_OUT_OF_MEMORY :
            Probe.AllocateAsync(Pointer, Bytes, Pool, Stream));
}

static
BOOLEAN
HasSolverState(
    _In_ PGRAPH Graph
    )
{
    PASSIGNED_MEMORY_COVERAGE Coverage = &Graph->AssignedMemoryCoverage;

    return (IsGraphInfoLoaded(Graph) || Graph->LastLoadedNumberOfVertices ||
            Graph->CpuGraph || Graph->VertexPairs || Graph->Vertices3 ||
            Graph->Order || Graph->Assigned || Graph->CuDeviceGraphStaging ||
            Coverage->NumberOfAssignedPerPage ||
            Coverage->NumberOfAssignedPerCacheLine ||
            Coverage->NumberOfAssignedPerLargePage ||
            Coverage->SubsetHitsPerGpuSector ||
            Graph->CuDeviceOrder || Graph->CuDeviceAssigned ||
            Graph->CuDeviceVertices3 || Graph->CuDeviceVertexPairs ||
            Graph->PeeledVertices || Graph->CuVertexLocks ||
            Graph->CuEdgeLocks);
}

//
// Inspect the retained context before dropping its last reference. An
// earlier timeout or a successful peer can hide the allocation failure.
//

static
BOOLEAN
ReleasedFailedPool(
    VOID
    )
{
    PPERFECT_HASH_CONTEXT Context = Probe.Retained;

    return (Probe.OrderAllocated && Probe.RolledBack && Context &&
            !Context->Cu && !Context->GpuGraphs &&
            !Context->CuSolveContexts && !Context->CuRuntimeContext);
}

static
HRESULT
STDAPICALLTYPE
LoadWithAssignedFailure(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PCU Cu = Graph->Context->Cu;
    PPH_CU_DEVICE_CONTEXT Device = Graph->CuSolveContext->DeviceContext;

    Probe.Target = (Probe.Fault == FailEagerSpareLoad ?
                    Graph->CuSolveContext->HostSpareGraph : Graph);
    if (!Probe.Target) {
        return E_UNEXPECTED;
    }
    Probe.MemAlloc = Cu->MemAlloc;
    Probe.AllocateAsync = Device->AllocateAsync;
    Cu->MemAlloc = FailAssignedAllocation;
    if (Probe.AllocateAsync) {
        Device->AllocateAsync = FailAssignedAllocationAsync;
    }
    Result = OriginalLoadInfo(Graph);
    Device->AllocateAsync = Probe.AllocateAsync;
    Cu->MemAlloc = Probe.MemAlloc;
    Probe.RolledBack = (Result == E_OUTOFMEMORY &&
                        !HasSolverState(Graph) &&
                        !HasSolverState(Probe.Target));
    return Result;
}

//
// Report a pop failure after the real driver restores its frame.
//

static
CU_RESULT
FailWorkerPop(
    _Outptr_opt_result_maybenull_ PPCU_CONTEXT Context
    )
{
    CU_RESULT Status;

    Probe.WorkerCu->CtxPopCurrent = Probe.Pop;
    Status = Probe.Pop(Context);
    Probe.Injected = !CU_FAILED(Status);
    return CUDA_ERROR_INVALID_VALUE;
}

static
VOID
FailNextPop(
    _Inout_ PCU Cu
    )
{
    Probe.WorkerCu = Cu;
    Probe.Pop = Cu->CtxPopCurrent;
    Cu->CtxPopCurrent = FailWorkerPop;
}

//
// Detach the primary around caller-side driver faults. A matching
// current context would skip the push and pop entirely.
//

static
BOOLEAN
RestoreCaller(
    _In_ PCU Cu,
    _In_ PCU_CONTEXT Caller
    )
{
    PCU_CONTEXT Current;
    BOOLEAN Empty = (CU_SUCCEEDED(Cu->CtxGetCurrent(&Current)) && !Current);

    return (CU_SUCCEEDED(Cu->CtxPushCurrent(Caller)) && Empty);
}

//
// Observe the original verification error before the coordinator maps it
// to PH_E_TABLE_VERIFICATION_FAILED. The pop must still restore the frame.
//

static
HRESULT
STDAPICALLTYPE
VerifyWithInvalidGrid(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PPH_CU_DEVICE_CONTEXT Device = Graph->CuSolveContext->DeviceContext;
    PCU Cu = Device->Cu;
    ULONG BlocksPerGrid = Graph->CuBlocksPerGrid;
    PCU_CONTEXT Caller;
    PCU_CONTEXT Current;

    if (CU_FAILED(Cu->CtxGetCurrent(&Caller)) ||
        (Caller == Device->Context && CU_FAILED(Cu->CtxPopCurrent(NULL)))) {
        return E_UNEXPECTED;
    }
    Probe.Injected = FALSE;
    FailNextPop(Cu);
    Graph->CuBlocksPerGrid = 0xffffffffu;
    Result = OriginalVerify(Graph);
    Graph->CuBlocksPerGrid = BlocksPerGrid;
    Cu->CtxPopCurrent = Probe.Pop;
    if ((Caller == Device->Context && !RestoreCaller(Cu, Caller)) ||
        CU_FAILED(Cu->CtxGetCurrent(&Current)) || Current != Caller) {
        OperationError = (Result == PH_E_CUDA_ERROR ? E_UNEXPECTED : Result);
        return E_UNEXPECTED;
    }
    //
    // The driver already popped the solver frame. A pending retry here
    // could detach the primary just restored on the caller's behalf.
    //

    OperationError = (Probe.Injected && !Device->Caller->Pending ?
                      Result : E_UNEXPECTED);
    return Result;
}

//
// Exhaust the ordinary recovery queries after an installed push.
// Do not supply a context handle on failure.
//

static
CU_RESULT
FailRecoveryQuery(
    _Out_ PPCU_CONTEXT Context
    )
{
    if (++Probe.FailedObservations <= 4) {
        Probe.Injected = (Probe.FailedObservations == 4);
        return CUDA_ERROR_INVALID_VALUE;
    }

    //
    // With context IDs available the installed frame should be identified
    // before any further ordinary query. Still allow actual cleanup.
    //

    Probe.WorkerCu->CtxGetCurrent = Probe.GetCurrent;
    if (!Probe.RolledBack &&
        GetProcAddress(Probe.WorkerCu->NvCudaModule, "cuCtxGetId")) {
        Probe.Injected = FALSE;
    }
    return Probe.GetCurrent(Context);
}

//
// Fail a push after verification. For pool teardown, pass through
// graph cleanup until ReleaseChm02Graphs clears the graph array.
//

static
CU_RESULT
FailFirstRundownPush(
    _In_ PCU_CONTEXT Context
    )
{
    if (Probe.Retained && Probe.Retained->GpuGraphs) {
        return Probe.Push(Context);
    }
    //
    // Refuse all four pushes for the first primary. When both workers
    // use it, exhaust both activation windows before allowing a retry.
    //

    if (Probe.Fault == FailFirstPoolPass &&
        ++Probe.PoolPushes < (Probe.ExpectedMask == 1 ? 8 : 4)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (Probe.Fault == FailBothGraphPushes && !Probe.Injected) {
        Probe.Injected = TRUE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (Probe.Fault == FailPoolRundownPush && Probe.ExpectedMask == 1) {
        if (Probe.Injected) {
            Probe.PoolPushes++;
            return Probe.Push(Context);
        }
    } else {
        Probe.WorkerCu->CtxPushCurrent = Probe.Push;
    }
    if (Probe.Fault == FailInstalledPush) {
        if (CU_SUCCEEDED(Probe.Push(Context))) {
            Probe.GetCurrent = Probe.WorkerCu->CtxGetCurrent;
            Probe.WorkerCu->CtxGetCurrent = FailRecoveryQuery;
        }
        return CUDA_ERROR_INVALID_VALUE;
    }
    Probe.Injected = TRUE;
    return CUDA_ERROR_INVALID_VALUE;
}

//
// Refuse every pre-free query, the query after a refused free and
// both queries on the first drain. Only the ID saved at allocation
// can establish ownership on the final pass.
//

static
CU_RESULT
STDAPICALLTYPE
FailIdentityQueries(
    _In_ ULONG Count,
    _In_reads_(Count) PULONG Attributes,
    _In_reads_(Count) PVOID *Data,
    _In_ CU_DEVICE_POINTER Address
    )
{
    if (Address == Probe.FailFree) {
        if (!Probe.FreeCalls || ++Probe.IdentityQueries < 4) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return Probe.Query(Count, Attributes, Data, Address);
}

static
ULONG
ExpectedFreeCalls(
    VOID
    )
{
    return (Probe.Fault == DenyFirstDeferredFree ? 6u :
            Probe.Fault == FailAfterDeferredFree ? 5u :
            Probe.Fault == DenyIdentityQueries ? 2u : 1u);
}

//
// Refuse all four inline calls, then fail the first deferred free
// either before or after CUDA releases the buffer. Only the first
// case may reach a sixth call. Never forward a duplicate to CUDA.
//

static
CU_RESULT
FailRundownFree(
    _In_ CU_DEVICE_POINTER Pointer
    )
{
    CU_RESULT Status;

    if (Pointer != Probe.FailFree) {
        return Probe.MemFree(Pointer);
    }
    if (++Probe.FreeCalls != ExpectedFreeCalls()) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    Status = Probe.MemFree(Pointer);
    if (Probe.Push) {
        Probe.RolledBack = Probe.Injected && CU_SUCCEEDED(Status);
        return Status;
    }

    Probe.Injected = CU_SUCCEEDED(Status);
    return (Probe.Fault == DenyFirstDeferredFree ||
            Probe.Fault == DenyIdentityQueries ?
            Status : CUDA_ERROR_INVALID_VALUE);
}

//
// Exercise the private pool even when the coherent path needs no key
// allocation. The worker owns its graph descriptors for the same lifetime.
//

static
CU_DEVICE_POINTER
PoolProbeAddress(
    _In_ PPH_CU_DEVICE_CONTEXT Device
    )
{
    return Device->KeysInPlace ? (CU_DEVICE_POINTER)Device->DeviceGraphs :
                                 Device->KeysBaseAddress;
}

//
// Fail the first worker before it reserves an attempt. Identify workers
// by their solve contexts so a single GPU can exercise both loads.
//

static
HRESULT
STDAPICALLTYPE
LoadWithCoordinatorFailure(
    _In_ PGRAPH Graph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PPH_CU_SOLVE_CONTEXTS Workers = Context->CuSolveContexts;
    LONG Call = InterlockedIncrement(&Probe.Loads);
    PGRAPH Spare;

    if (!Context->CuRuntimeContext->Ordered || Context->Attempts ||
        Workers->NumberOfSolveContexts != 2 || Call > 2 ||
        Graph->CuSolveContext != &Workers->SolveContexts[Call - 1]) {
        return E_UNEXPECTED;
    }
    if (Probe.Fault == TimedWinner) {
        //
        // A deadline allows batching, and a single ordered worker
        // still owns the Philox sequence for both configured workers.
        //
        if (!Context->Table->MaxSolveTimeInSeconds ||
            !Context->CuRuntimeContext->UseBatch ||
            Context->ActiveSolvingLoops != 1 ||
            Context->RemainingSolverLoops != 1) {
            return E_UNEXPECTED;
        }
        return OriginalLoadInfo(Graph);
    }
    if (Probe.Fault == FailLoadAndPop) {
        FailNextPop(Context->Cu);
        return E_OUTOFMEMORY;
    }
    if (Probe.Fault == ExpireDuringLastLoad) {
        if (!!Context->CuRuntimeContext->UseBatch != (Call == 1) ||
            !Context->SolveDeadlineMilliseconds) {
            return E_UNEXPECTED;
        }
        return (Call == 1 ? E_OUTOFMEMORY : LoadWithAssignedFailure(Graph));
    }
    if (Probe.Fault == ExpireDuringGraphLoad ||
        Probe.Fault == FailBothGraphLoads) {
        if (Probe.Fault == ExpireDuringGraphLoad) {
            Context->SolveDeadlineMilliseconds = 1;
        }
        Probe.Injected = TRUE;
        return E_OUTOFMEMORY;
    }
    if (Call == 1) {
        return LoadWithAssignedFailure(Graph);
    }

    //
    // Check before the second load. Graph rundown would hide a leak.
    //

    Spare = Workers->SolveContexts[0].HostSpareGraph;
    if (!Probe.OrderAllocated || !Probe.Injected || !Probe.RolledBack ||
        HasSolverState(Workers->SolveContexts[0].HostGraph) ||
        (Spare && HasSolverState(Spare))) {
        return E_UNEXPECTED;
    }
    if (Probe.Fault == FailGraphRundown || Probe.Fault == FailPoolRundown) {
        HRESULT Result = OriginalLoadInfo(Graph);

        if (Result == S_OK) {
            Probe.Injected = FALSE;
            Probe.FailFree = (Probe.Fault == FailGraphRundown ?
                (CU_DEVICE_POINTER)Graph->CuDeviceOrder :
                PoolProbeAddress(Graph->CuSolveContext->DeviceContext));
            Context->Cu->Vtbl->AddRef(Context->Cu);
            Probe.WorkerCu = Context->Cu;
            Probe.MemFree = Context->Cu->MemFree;
            Context->Cu->MemFree = FailRundownFree;
        }
        return Result;
    }
    return OriginalLoadInfo(Graph);
}

static
HRESULT
STDAPICALLTYPE
ResetWithBatchFault(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PPH_CU_MEMORY_INFO MemoryInfo;
    PCU Cu = Graph->Context->Cu;
    PPH_CU_RUNTIME_CONTEXT Runtime = Graph->Context->CuRuntimeContext;

    //
    // Only the second worker may continue after the allocation failure.
    //

    if (Probe.Loads) {
        if (!Runtime->Ordered || Runtime->UseBatch ||
            Graph->CuSolveContext !=
                &Graph->Context->CuSolveContexts->SolveContexts[1]) {
            return E_UNEXPECTED;
        }
        return OriginalReset(Graph);
    }

    if (!Runtime->Ordered || !Runtime->UseBatch ||
        (Probe.Injected && !Probe.DeniedQuery)) {
        return OriginalReset(Graph);
    }
    if (Probe.Fault == ObserveHash) {
        PPH_CU_CANDIDATE Candidate;

        //
        // Replay rejected rows as well as winners through the single-seed
        // CUDA kernels. Check the solver width before any output narrowing.
        //

        if (!Probe.HighDegree && IsUsingAssigned16(Graph) == Probe.Wide) {
            return E_UNEXPECTED;
        }
        Runtime->ValidateBatch = TRUE;
        Probe.Launch = Runtime->LaunchBatch;
        Runtime->LaunchBatch = LaunchBatchWithFault;
        Result = OriginalReset(Graph);
        Runtime->LaunchBatch = Probe.Launch;

        //
        // Entry required UseBatch. A failed scratch reservation can
        // explicitly switch the coordinator to ordered scalar attempts.
        //

        Probe.Fallback = !Runtime->UseBatch;
        Candidate = Runtime->Current;
        if (FAILED(Result) || !Candidate) {
            return Result;
        }
        if (Probe.HighDegree) {
            //
            // A zero shift maps every right endpoint to one vertex.
            // Exactly 2,058 left endpoints occur once. All other
            // edges are parallel pairs or larger parallel groups.
            //

            if (Graph->Attempt == 68) {
                Probe.Published = (Candidate->Seeds[2] == 7936 &&
                                   !Candidate->VertexCollision &&
                                   !Candidate->WarpCollision &&
                                   Candidate->Deleted == 2058);
            }
        } else if (Candidate->Deleted == Graph->NumberOfKeys) {
            Probe.Published = TRUE;
        }
        return Result;
    }
    if (Runtime->CuDeviceContexts->NumberOfDeviceContexts != 2) {
        return OriginalReset(Graph);
    }
    MemoryInfo = Runtime->MemoryInfo;
    if (Probe.RowLimit || Probe.DeniedQuery) {
        Probe.Target = Graph;
        Runtime->MemoryInfo = LimitedMemoryInfo;
    }
    Probe.Devices = Runtime->CuDeviceContexts->DeviceContexts;
    Probe.Launch = Runtime->LaunchBatch;
    Probe.Copy = Cu->MemcpyDtoHAsync;
    Probe.Wait = Cu->StreamSynchronize;
    Runtime->LaunchBatch = LaunchBatchWithFault;
    Cu->MemcpyDtoHAsync = CopyBatchResults;
    Cu->StreamSynchronize = DrainBatchStream;
    Result = OriginalReset(Graph);
    Runtime->LaunchBatch = Probe.Launch;
    Runtime->MemoryInfo = MemoryInfo;
    Cu->MemcpyDtoHAsync = Probe.Copy;
    Cu->StreamSynchronize = Probe.Wait;
    if (Probe.Fault == FailFirstDrain || Probe.Fault == FailSecondDrain) {
        Probe.Injected = (
            Probe.Injected &&
            Probe.Devices[0].PendingBatch == (Probe.Fault == FailFirstDrain) &&
            Probe.Devices[1].PendingBatch == (Probe.Fault == FailSecondDrain)
        );
    }
    Probe.Devices = NULL;
    if (Probe.Fault == FailLaunchAndPop && Result == PH_E_CUDA_ERROR) {
        FailNextPop(Cu);
    }
    if (Probe.Injected && Runtime->Ordered && !Runtime->UseBatch &&
        !Runtime->Current) {
        ULONG Index;
        PPH_CU_DEVICE_CONTEXT Device;

        for (Index = 0; Index < Runtime->DeviceCount; Index++) {
            Device = Runtime->BatchDevices[Index];
            if (Device->BatchScratch || Device->BatchBytes) {
                return E_UNEXPECTED;
            }
        }
        Probe.Fallback = TRUE;
    }
    if (FAILED(Result) && (Runtime->Available || Runtime->Current)) {
        Probe.Published = TRUE;
    }
    return Result;
}

static
CU_RESULT
DenyCoordinatorPop(
    _Outptr_opt_result_maybenull_ PPCU_CONTEXT Context
    )
{
    UNREFERENCED_PARAMETER(Context);
    Probe.DeniedPops++;
    return CUDA_ERROR_INVALID_VALUE;
}

static
CU_RESULT
DenyCoordinatorUnbind(
    _In_opt_ PCU_CONTEXT Context
    )
{
    PCU Cu = Probe.Retained->Cu;

    //
    // Keep the frame through graph cleanup and the first visit to both
    // workers. Only the final restore can unblock the skipped workers.
    //

    if (Context || Probe.DeniedPops != 4) {
        Probe.Injected = FALSE;
    }
    Probe.DeniedPops = 0;
    if (!Probe.Retained->GpuGraphs && ++Probe.PoolUnbinds == 2) {
        Cu->CtxPopCurrent = Probe.Pop;
        Cu->CtxSetCurrent = Probe.SetCurrent;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

//
// Determine pool support independently of the solver. A legacy key
// allocation on a capable device could block teardown on caller work.
//

static
BOOLEAN
CheckKeyPool(
    _In_ PPH_CU_DEVICE_CONTEXT Device
    )
{
    LONG Supported;
    PCU Cu = Device->Cu;
    HMODULE Module = Cu->NvCudaModule;
#if CUDART_VERSION >= 11020
    cudaMemPool_t DefaultPool;
#endif
    PVOID Pool = NULL;
    PVOID Data = &Pool;
    ULONG Attribute = 17;  // CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE

    if (!GetProcAddress(Module, "cuMemPoolCreate") ||
        !GetProcAddress(Module, "cuMemPoolDestroy") ||
        !GetProcAddress(Module, "cuMemAllocFromPoolAsync") ||
        !GetProcAddress(Module, "cuMemFreeAsync")) {
        return Device->MemoryPool == NULL;
    }

    //
    // CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED
    //

    if (CU_FAILED(Cu->DeviceGetAttribute(&Supported,
                                         (CU_DEVICE_ATTRIBUTE)115,
                                         Device->Handle))) {
        return FALSE;
    }
    if (!Supported) {
        return Device->MemoryPool == NULL;
    }

#if CUDART_VERSION >= 11020
    if (cudaDeviceGetDefaultMemPool(&DefaultPool, (int)Device->Ordinal) !=
            cudaSuccess || Device->MemoryPool == DefaultPool) {
        return FALSE;
    }
#endif

    return Device->MemoryPool && Device->PointerGetAttributes &&
           CU_SUCCEEDED(Device->PointerGetAttributes(
               1, &Attribute, &Data, PoolProbeAddress(Device)
           )) && Pool == Device->MemoryPool;
}

//
// Check scratch and the second device's actual winner while the online
// context is still live. Its pool must be gone before the table returns.
//

static
HRESULT
STDAPICALLTYPE
VerifyWithBatchFault(
    _In_ PGRAPH Graph
    )
{
    ULONG Index;
    HRESULT Result;
    PPH_CU_DEVICE_CONTEXT Device;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;

    if (Runtime->DeviceCount != (Probe.ExpectedMask == 3 ? 2 : 1)) {
        return E_UNEXPECTED;
    }
    for (Index = 0; Index < Runtime->DeviceCount; Index++) {
        Device = Runtime->BatchDevices[Index];
        if (Device->BatchScratch || Device->BatchBytes) {
            fprintf(stderr, "Idle batch scratch on ordinal %d.\n",
                    (int)Device->Ordinal);
            return E_UNEXPECTED;
        }
    }
    //
    // One row screens eight candidates per wave. Denying the last
    // device leaves only four issued in the first wave, so reaching
    // attempt 37 takes six launches instead of five.
    //

    if (Probe.DeniedQuery &&
        (Probe.MemoryQueries != 2 ||
         Probe.Launches != (Probe.DeniedQuery == 1 ? 5u : 6u) ||
         Probe.CopyMask != Probe.ExpectedMask ||
         Probe.DrainMask != Probe.ExpectedMask || !Runtime->Current ||
         Runtime->Current->Deleted != Graph->NumberOfKeys)) {
        return E_UNEXPECTED;
    }
    if (Probe.Fault == SecondDeviceWinner) {
        PPH_CU_CANDIDATE Winner;
        PTABLE_INFO_ON_DISK Info = Context->Table->TableInfoOnDisk;

        // Subsequence 37 wins on attempt 6 from base 31.
        Device = Runtime->BatchDevices[1];
        Winner = &Device->BatchResults[1];
        if (Device->Ordinal != Probe.OtherOrdinal || Probe.CopyMask != 3 ||
            Winner->Deleted != Graph->NumberOfKeys || !Info ||
            Winner->Seeds[0] != Info->Seed1 ||
            Winner->Seeds[1] != Info->Seed2 ||
            Winner->Seeds[2] != Info->Seed3) {
            return E_UNEXPECTED;
        }
    }
    Result = OriginalVerify(Graph);
    Probe.Verified = (Result == S_OK);
    if (Probe.Verified &&
        (Probe.Fault == FailOnlineRundown ||
         Probe.Fault == DenyFirstDeferredFree ||
         Probe.Fault == FailAfterDeferredFree ||
         Probe.Fault == DenyIdentityQueries ||
         Probe.Fault == FailInstalledPush ||
         Probe.Fault == FailPendingPop ||
         Probe.Fault == FailGraphRundownPush ||
         Probe.Fault == FailBothGraphPushes ||
         Probe.Fault == FailPoolRundownPush ||
         Probe.Fault == FailFirstPoolPass)) {
        if (Runtime->DiscardPool || Context->Attempts != 37) {
            return E_UNEXPECTED;
        }
        if (Probe.Fault == FailInstalledPush ||
            Probe.Fault == FailPendingPop ||
            Probe.Fault == FailPoolRundownPush ||
            Probe.Fault == FailFirstPoolPass) {
            Probe.Retained = Context;
            Context->Vtbl->AddRef(Context);
        }
        Device = &Runtime->CuDeviceContexts->DeviceContexts[0];

        if (Probe.Fault == FailOnlineRundown && !CheckKeyPool(Device)) {
            return E_UNEXPECTED;
        }

        //
        // Both records share a primary. After one refused push, the
        // single retry must also release the second worker's keys.
        //

        if (Probe.Fault == FailPoolRundownPush && Probe.ExpectedMask == 1) {
            Device = &Runtime->CuDeviceContexts->DeviceContexts[1];
        }
        if (Probe.Fault == DenyIdentityQueries) {
            Probe.Query = Device->PointerGetAttributes;
            if (!Probe.Query ||
                CU_FAILED(Context->Cu->CtxGetCurrent(&Probe.Caller))) {
                return E_UNEXPECTED;
            }
            Device->PointerGetAttributes = FailIdentityQueries;
        } else if (Probe.Fault != FailOnlineRundown &&
                   Probe.Fault != DenyFirstDeferredFree &&
                   Probe.Fault != FailAfterDeferredFree) {
            if (CU_FAILED(Context->Cu->CtxPopCurrent(&Probe.Caller))) {
                return E_UNEXPECTED;
            }
            Probe.Push = Context->Cu->CtxPushCurrent;
            if (Probe.Fault == FailPendingPop) {
                PCU Cu = Context->Cu;

                Probe.Injected = TRUE;
                Probe.Pop = Cu->CtxPopCurrent;
                Probe.SetCurrent = Cu->CtxSetCurrent;
                Cu->CtxPopCurrent = DenyCoordinatorPop;
                Cu->CtxSetCurrent = DenyCoordinatorUnbind;
                Result = SynchronizeChm02Stream(Device, Device->Stream);
                Probe.Injected = (Probe.Injected &&
                    Result == PH_E_CUDA_DRIVER_API_CALL_FAILED &&
                    Runtime->Caller.Pending == Device &&
                    !Runtime->Caller.Previous);
            } else {
                Context->Cu->CtxPushCurrent = FailFirstRundownPush;
            }
        }
        Probe.FailFree = (Probe.Fault == FailGraphRundownPush ||
                          Probe.Fault == FailBothGraphPushes ?
            (CU_DEVICE_POINTER)Graph->CuDeviceOrder : PoolProbeAddress(Device));
        Context->Cu->Vtbl->AddRef(Context->Cu);
        Probe.WorkerCu = Context->Cu;
        Probe.MemFree = Context->Cu->MemFree;
        Context->Cu->MemFree = FailRundownFree;
    }
    return Result;
}

static
HRESULT
BatchSupport(
    _In_ ULONG Ordinal
    )
{
    int Cooperative;
    const char *Force = getenv("PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK");

    if (IsPerfectHashCudaDebugEnabled() || (Force && *Force && *Force != '0')) {
        return S_FALSE;
    }
    if (cudaDeviceGetAttribute(&Cooperative, cudaDevAttrCooperativeLaunch,
                               (int)Ordinal) != cudaSuccess) {
        return E_FAIL;
    }
    return Cooperative ? S_OK : S_FALSE;
}

#define HASH_PAIR(Name)                                           \
    { PhOnlineJitHash##Name, PerfectHashHash##Name##FunctionId },
static const struct {
    PH_ONLINE_JIT_HASH_FUNCTION Jit;
    PERFECT_HASH_HASH_FUNCTION_ID Id;
} BatchHashes[] = {
    PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(HASH_PAIR)
};
#undef HASH_PAIR

//
// Check device seed normalization with a single worker. The solver replays
// the host Philox draw for every committed candidate, including rejections.
//

static
int
CheckBatchHashes(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ BOOLEAN Wide
    )
{
    const uint32_t Flags = PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE |
        (Wide ? PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16 : 0u);
    const uint32_t Modes[] = {
        0, PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE,
        PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE
    };
    uint32_t Keys[128];
    uint32_t Indexes[ARRAYSIZE(Keys)];
    ULONG Index;
    ULONG Mode;
    ULONG Offset;
    HRESULT Result;
    HRESULT Support = BatchSupport(Online->CuDeviceOrdinal);
    PH_ONLINE_JIT_TABLE *Table = NULL;

    if (FAILED(Support) ||
        PhOnlineJitSetDeterministicRngSeed(Online, 70, 1) != S_OK) {
        return 1;
    }
    for (Offset = 0; Offset < ARRAYSIZE(Keys); Offset++) {
        Keys[Offset] = (Offset + 1) * 2654435761u;
    }
    qsort(Keys, ARRAYSIZE(Keys), sizeof(Keys[0]), CompareTestKeys);

    for (Index = 0; Index < ARRAYSIZE(BatchHashes); Index++) {
        for (Mode = 0; Mode < ARRAYSIZE(Modes); Mode++) {
            memset(&Probe, 0, sizeof(Probe));
            Probe.Fault = ObserveHash;
            Probe.Hash = BatchHashes[Index].Id;
            Probe.Mode = Modes[Mode];
            Probe.Wide = Wide;
            OriginalReset = GraphCuInterface.Reset;
            if (Support == S_OK) {
                GraphCuInterface.Reset = ResetWithBatchFault;
            }
            Result = PhOnlineJitCreateTable32Ex(
                Online, BatchHashes[Index].Jit, Keys, ARRAYSIZE(Keys),
                Flags | Probe.Mode, &Table
            );
            GraphCuInterface.Reset = OriginalReset;
            if (Result != S_OK || !Table || !Table->Table ||
                (Support == S_OK &&
                 (Probe.Fallback || !Probe.LaunchMask || !Probe.Published))) {
                goto Error;
            }
            Result = PhOnlineJitIndex32Batch(Table, Keys, ARRAYSIZE(Keys),
                                             Indexes);
            if (Result != S_OK) {
                goto Error;
            }
            for (Offset = 0; Offset < ARRAYSIZE(Keys); Offset++) {
                ULONG Actual;

                Result = Table->Table->Vtbl->Index(Table->Table,
                                                   Keys[Offset],
                                                   &Actual);
                if (Result != S_OK || Actual != Offset ||
                    Indexes[Offset] != Offset) {
                    goto Error;
                }
            }
            PhOnlineJitReleaseTable(Table);
            Table = NULL;
        }
    }
    if (Support == S_OK) {
        printf("CUDA %u-bit batch and scalar parity passed for %u hashes "
               "across %u layouts.\n", Wide ? 32u : 16u,
               (unsigned)ARRAYSIZE(BatchHashes), (unsigned)ARRAYSIZE(Modes));
    } else {
        fprintf(stderr, "Skipping %u-bit batch checks: "
                        "cooperative launch unavailable or disabled.\n",
                Wide ? 32u : 16u);
    }
    return PhOnlineJitSetDeterministicRngSeed(Online, 0, 0) != S_OK;

Error:
    fprintf(stderr, "CUDA hash %u mode %u width %u launch=%u winner=%u "
                    "fallback=%u: 0x%08x\n",
            (unsigned)Probe.Hash, (unsigned)Probe.Mode, Wide ? 32u : 16u,
            (unsigned)Probe.LaunchMask, (unsigned)Probe.Published,
            (unsigned)Probe.Fallback, (unsigned)Result);
    if (Table) {
        PhOnlineJitReleaseTable(Table);
    }
    return 1;
}

static
int
CheckBatchFaults(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_reads_(Count) PULONG Keys,
    _In_ ULONG Count
    )
{
    const struct {
        BATCH_FAULT Fault;
        BOOLEAN Pair;
        HRESULT Result;
    } Cases[] = {
        { LimitToOneRow, FALSE, S_OK },
        { LimitToThreeRows, FALSE, S_OK },
        { CorruptRejectedSeed, FALSE, PH_E_INVARIANT_CHECK_FAILED },
        { PromoteCyclicGraph, FALSE, PH_E_INVARIANT_CHECK_FAILED },
        { RejectAcyclicGraph, FALSE, PH_E_INVARIANT_CHECK_FAILED },
        { FailFirstDrain, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailLaunchAndDrain, FALSE, PH_E_CUDA_ERROR },
        { FailLaunchAndPop, FALSE, PH_E_CUDA_ERROR },
        { FailLoadAndPop, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailFallbackDrain, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FallBackAfterWave, FALSE, S_OK },
        { FailEagerSpareLoad, FALSE, S_OK },
        { FailFirstGraphLoad, FALSE, S_OK },
        { FailGraphRundown, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailPoolRundown, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailOnlineRundown, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { DenyFirstDeferredFree, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailAfterDeferredFree, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { DenyIdentityQueries, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailGraphRundownPush, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailBothGraphPushes, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailPoolRundownPush, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailFirstPoolPass, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailPendingPop, FALSE, PH_E_TABLE_VERIFICATION_FAILED },
        { FailInstalledPush, FALSE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { TimedWinner, FALSE, S_OK },
        { ExpireDuringGraphLoad, FALSE, PH_E_SOLVE_TIMEOUT_EXPIRED },
        { ExpireDuringLastLoad, FALSE, PH_E_SOLVE_TIMEOUT_EXPIRED },
#ifndef PH_WINDOWS
        { ExpireDuringSetup, FALSE, PH_E_SOLVE_TIMEOUT_EXPIRED },
#endif
        { FailBothGraphLoads, FALSE,
          PH_E_ONLINE_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS },
        { ScreenOnSecondWorker, FALSE, S_OK },
        { RetryWithoutFault, FALSE, S_OK },
        { FailSecondLaunch, TRUE, PH_E_CUDA_ERROR },
        { FailLaunchAndDrain, TRUE, PH_E_CUDA_ERROR },
        { FailFallbackDrain, TRUE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailSecondCopy, TRUE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailFirstDrain, TRUE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailSecondDrain, TRUE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FallBackAfterWave, TRUE, S_OK },
        { FailEagerSpareLoad, TRUE, S_OK },
        { FailFirstGraphLoad, TRUE, S_OK },
        { FailGraphRundownPush, TRUE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailBothGraphPushes, TRUE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailPoolRundownPush, TRUE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { FailFirstPoolPass, TRUE, PH_E_CUDA_DRIVER_API_CALL_FAILED },
        { ExpireDuringGraphLoad, TRUE, PH_E_SOLVE_TIMEOUT_EXPIRED },
        { FailBothGraphLoads, TRUE,
          PH_E_ONLINE_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS },
        { DenyFirstScratch, TRUE, S_OK },
        { DenyLastScratch, TRUE, S_OK },
        { RetryWithoutFault, TRUE, S_OK },
        { SecondDeviceWinner, TRUE, S_OK }
    };
    int Cooperative;
    int Other = -1;
    int Status;
    BOOLEAN LoadFault;
    BOOLEAN RundownFault;
    BOOLEAN SecondWinner;
    BOOLEAN OffsetRetry;
    ULONG ExpectedAttempts;
    ULONG Ordinals[] = { Online->CuDeviceOrdinal, 0 };
    ULONG Index;
    HRESULT Result;
    PTABLE_INFO_ON_DISK Info;
    PPERFECT_HASH_TABLE Table = NULL;
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[7] = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };
    const char *Verify = "PH_VERIFY_CUDA_BATCH";
#ifdef PH_WINDOWS
    const char *Saved = getenv(Verify);
#else
    char *Saved = NULL;
#endif

    Result = BatchSupport(Ordinals[0]);
    if (Result != S_OK) {
        return FAILED(Result);
    }
    Status = SelectNextChm02TestDevice((int)Ordinals[0] + 1, 2, &Other);
    if ((Status && Status != 77) ||
        cudaSetDevice((int)Ordinals[0]) != cudaSuccess) {
        return 1;
    }
    if (Other >= 0) {
        if (cudaDeviceGetAttribute(&Cooperative, cudaDevAttrCooperativeLaunch,
                                   Other) != cudaSuccess) {
            return 1;
        }
        if (!Cooperative) {
            Other = -1;
        }
    }

    //
    // With two workers on one physical device only its first record
    // should launch. Use two explicit ordinals for cross-device faults.
    //

    InitializeTableOptions(2, Ordinals, &Flags, &Create, Params);
    Params[2].Id = TableCreateParameterRngSeedId;
    Params[2].AsULongLong = 14721;
    Params[3].AsValueArray.NumberOfValues = ARRAYSIZE(Ordinals);
    for (Index = 0; Index < ARRAYSIZE(Cases); Index++) {
        if (Cases[Index].Pair && Other < 0) {
            continue;
        }
        Ordinals[1] = (Cases[Index].Pair ? (ULONG)Other : Ordinals[0]);
        memset(&Probe, 0, sizeof(Probe));
        Probe.Fault = Cases[Index].Fault;
        if (Probe.Fault == LimitToOneRow) {
            Probe.RowLimit = 1;
        } else if (Probe.Fault == LimitToThreeRows) {
            Probe.RowLimit = 3;
        }
        Flags.FindBestGraph = (Probe.Fault == FailEagerSpareLoad);
        Flags.SkipMemoryCoverageInFirstGraphWinsMode = !Flags.FindBestGraph;
        Create.NumberOfElements = (Flags.FindBestGraph ? 7 : 5);
        Params[4].Id = (Flags.FindBestGraph ?
                        TableCreateParameterBestCoverageAttemptsId :
                        TableCreateParameterMaxSolveAttemptsId);
        Params[4].AsULongLong = (Flags.FindBestGraph ? 1 : 128);
        SecondWinner = (Probe.Fault == SecondDeviceWinner);
        OffsetRetry = (Probe.Fault == RetryWithoutFault);
        if (OffsetRetry) {
            //
            // Start at the last word of a Philox block. These retries
            // require actual launches on every selected device.
            //

            Create.NumberOfElements = 6;
            Params[5].Id = TableCreateParameterRngOffsetId;
            Params[5].AsULongLong = 3;
        } else if (SecondWinner) {
            Create.NumberOfElements = 6;
            Params[5].Id = TableCreateParameterRngSubsequenceId;
            Params[5].AsULongLong = 31;
        } else if (Probe.Fault == RejectAcyclicGraph) {
#ifndef PH_WINDOWS
            const char *Value = getenv(Verify);
#endif

            //
            // Make attempt 37 the first row. Only scalar replay can
            // detect a false rejection. On Windows change the OS
            // setting without updating the CRT's startup copy.
            //

            Create.NumberOfElements = 6;
            Params[5].Id = TableCreateParameterRngSubsequenceId;
            Params[5].AsULongLong = 36;
#ifdef PH_WINDOWS
            if (!SetEnvironmentVariableA(Verify, "1")) {
                return 1;
            }
#else
            if (Value) {
                Saved = strdup(Value);
                if (!Saved) {
                    return 1;
                }
            }
            if (setenv(Verify, "1", 1)) {
                free(Saved);
                return 1;
            }
#endif
        } else if (Probe.Fault == TimedWinner ||
                   Probe.Fault == ExpireDuringSetup ||
                   Probe.Fault == ExpireDuringLastLoad) {
            Create.NumberOfElements = 6;
            Params[5].Id = TableCreateParameterMaxSolveTimeInSecondsId;
            Params[5].AsULong = 60;
        } else {
            Params[5].Id =
                TableCreateParameterMinNumberOfKeysForFindBestGraphId;
            Params[5].AsULong = Count;
        }
        RundownFault = (Probe.Fault == FailGraphRundown ||
                        Probe.Fault == FailPoolRundown);
        LoadFault = (RundownFault || Probe.Fault == FailLoadAndPop ||
                     Probe.Fault == FailEagerSpareLoad ||
                     Probe.Fault == FailFirstGraphLoad ||
                     Probe.Fault == TimedWinner ||
                     Probe.Fault == ExpireDuringSetup ||
                     Probe.Fault == ExpireDuringGraphLoad ||
                     Probe.Fault == ExpireDuringLastLoad ||
                     Probe.Fault == FailBothGraphLoads);
        Probe.ExpectedMask = LoadFault ? 0 : (Cases[Index].Pair ? 3 : 1);
        OriginalLoadInfo = GraphCuInterface.LoadInfo;
        OriginalSetInfo = GraphCuInterface.SetInfo;
        if (Probe.Fault == DenyFirstScratch || Probe.Fault == DenyLastScratch) {
            Probe.DeniedQuery = (Probe.Fault == DenyFirstScratch ? 1 : 2);
            Probe.ExpectedMask = 3 - Probe.DeniedQuery;
        } else if (Probe.Fault == ExpireDuringSetup) {
            GraphCuInterface.SetInfo = ExpireBeforeSubmission;
        } else if (Probe.Fault == ScreenOnSecondWorker) {
            GraphCuInterface.SetInfo = SelectSecondWorker;
            Probe.ExpectedMask = 2;
        }
        OriginalVerify = GraphCuInterface.Verify;
        if (LoadFault) {
            GraphCuInterface.LoadInfo = LoadWithCoordinatorFailure;
        } else {
            Probe.OtherOrdinal = Other;
            GraphCuInterface.Verify = VerifyWithBatchFault;
        }
        OriginalReset = GraphCuInterface.Reset;
        if (Probe.Fault != TimedWinner) {
            GraphCuInterface.Reset = ResetWithBatchFault;
        }
        Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
            Online->Online,
            PerfectHashChm02AlgorithmId,
            PerfectHashHashMulshrolate2RXFunctionId,
            PerfectHashAndMaskFunctionId,
            sizeof(ULONG),
            Count,
            Keys,
            NULL,
            &Flags,
            &Create,
            2,
            &Table
        );
        GraphCuInterface.Reset = OriginalReset;
        GraphCuInterface.LoadInfo = OriginalLoadInfo;
        GraphCuInterface.SetInfo = OriginalSetInfo;
        GraphCuInterface.Verify = OriginalVerify;
        if (Probe.Fault == RejectAcyclicGraph) {
#ifdef PH_WINDOWS
            if (!SetEnvironmentVariableA(Verify, Saved)) {
                Result = E_UNEXPECTED;
            }
#else
            if (Saved ? setenv(Verify, Saved, 1) : unsetenv(Verify)) {
                Result = E_UNEXPECTED;
            }
            free(Saved);
            Saved = NULL;
#endif
        }
        if (Probe.MemFree) {
            Probe.WorkerCu->MemFree = Probe.MemFree;
            if (Probe.Push) {
                Probe.WorkerCu->CtxPushCurrent = Probe.Push;
                if (Probe.SetCurrent) {
                    Probe.WorkerCu->CtxPopCurrent = Probe.Pop;
                    Probe.WorkerCu->CtxSetCurrent = Probe.SetCurrent;
                    if (Probe.PoolUnbinds != 2) {
                        Result = E_UNEXPECTED;
                    }
                }
                if (Probe.GetCurrent) {
                    Probe.WorkerCu->CtxGetCurrent = Probe.GetCurrent;
                }
                if (!RestoreCaller(Probe.WorkerCu, Probe.Caller)) {
                    Result = E_UNEXPECTED;
                }
            }
            if (Probe.Query) {
                PCU_CONTEXT Current;

                if (Probe.IdentityQueries != 4 ||
                    CU_FAILED(Probe.WorkerCu->CtxGetCurrent(&Current)) ||
                    Current != Probe.Caller) {
                    Result = E_UNEXPECTED;
                }
            }
            if (Probe.FreeCalls != ExpectedFreeCalls()) {
                //
                // If recovery stopped at a denial, the buffer is live.
                // The caller still has the target primary current.
                //
                if (Probe.FreeCalls > 0 &&
                    Probe.FreeCalls < ExpectedFreeCalls() &&
                    CU_FAILED(Probe.MemFree(Probe.FailFree))) {
                    fprintf(stderr, "Failed to release withheld buffer.\n");
                }
                Result = E_UNEXPECTED;
            }
            RELEASE(Probe.WorkerCu);
        }
        if (Probe.RowLimit && (Probe.MemoryQueries != 1 ||
            Probe.Launches != (Probe.RowLimit == 1 ? 5 : 3))) {
            fprintf(stderr, "Row limit=%u memory queries=%u launches=%u\n",
                    (unsigned)Probe.RowLimit,
                    (unsigned)Probe.MemoryQueries,
                    (unsigned)Probe.Launches);
            goto Error;
        }
        if (Result != Cases[Index].Result || Probe.Published ||
            (Probe.Push && !Probe.RolledBack) ||
            (Probe.Fault == FailPoolRundownPush && !Cases[Index].Pair &&
             Probe.PoolPushes != 1) ||
            (LoadFault && Probe.Loads !=
             (Probe.Fault == ExpireDuringSetup ? 0 :
              Probe.Fault == FailLoadAndPop || Probe.Fault == TimedWinner ||
              Probe.Fault == ExpireDuringGraphLoad ? 1 : 2)) ||
            Probe.EarlyCopy || (Table != NULL) != (Result == S_OK) ||
            Probe.Injected != (!Probe.RowLimit &&
                               !OffsetRetry &&
                               Probe.Fault != TimedWinner &&
                               Probe.Fault != ScreenOnSecondWorker &&
                               !SecondWinner) ||
            Probe.LaunchMask != (Probe.Fault == FailSecondLaunch ?
                                 1 : Probe.ExpectedMask) ||
            (Probe.DrainMask & Probe.LaunchMask) != Probe.LaunchMask ||
            (Probe.Fault == FailSecondLaunch && Probe.CopyMask) ||
            (Probe.Fault == ScreenOnSecondWorker && Probe.CopyMask != 2) ||
            (Probe.Fault == FallBackAfterWave && !Probe.Fallback)) {
            goto Error;
        }
        if (RundownFault &&
            (!Probe.Retained || Probe.Retained->Attempts != 37 ||
             Probe.Retained->FinishedCount != 1)) {
            goto Error;
        }
        if ((RundownFault || Probe.Fault == FailEagerSpareLoad ||
             Probe.Fault == FailFirstGraphLoad ||
             Probe.Fault == ExpireDuringLastLoad) &&
            !ReleasedFailedPool()) {
            fprintf(stderr, "Incomplete pool cleanup after load failure.\n");
            goto Error;
        }
        if (Table && !LoadFault && !Probe.Verified) {
            goto Error;
        }
        RELEASE(Probe.Retained);
        if (!Table) {
            continue;
        }

        //
        // At offset zero the first winner is subsequence 37. Best
        // coverage draws odd subsequences and wins on attempt 19.
        // At offset three the scalar reference wins on attempt 11.
        //

        Info = Table->TableInfoOnDisk;
        ExpectedAttempts = (OffsetRetry ? 11 : SecondWinner ? 6 :
                            Probe.Fault == FailEagerSpareLoad ? 19 : 37);
        if (!Info || Info->NumberOfAttempts != ExpectedAttempts ||
            Info->NumberOfFailedAttempts != ExpectedAttempts - 1 ||
            Info->NumberOfSolutionsFound != 1 ||
            Info->Seed1 != (OffsetRetry ? 2942792667u : 2443198333u) ||
            Info->Seed2 != (OffsetRetry ? 2690639637u : 1294488891u) ||
            Info->Seed3 != (OffsetRetry ? 521346048u : 421337344u)) {
            goto Error;
        }
        if (SecondWinner || OffsetRetry || Probe.Fault == TimedWinner) {
            ULONG Offset;
            ULONG Actual;

            for (Offset = 0; Offset < Count; Offset++) {
                Result = Table->Vtbl->Index(Table, Keys[Offset], &Actual);
                if (Result != S_OK || Actual != Offset) {
                    goto Error;
                }
            }
        }
        if (SecondWinner) {
            fprintf(stderr, "Chm02 attempt 6 verified on CUDA ordinal %d.\n",
                    Other);
        }
        RELEASE(Table);
    }
    if (Other >= 0) {
        fprintf(stderr, "Chm02 batch faults passed on CUDA ordinals %u,%u.\n",
                (unsigned)Ordinals[0], (unsigned)Ordinals[1]);
    }
    return 0;

Error:
    fprintf(stderr, "Batch fault %u loads=%ld injected=%u published=%u "
            "early=%u launch=%u copy=%u drain=%u result=0x%08x\n",
            (unsigned)Index, (long)Probe.Loads, (unsigned)Probe.Injected,
            (unsigned)Probe.Published, (unsigned)Probe.EarlyCopy,
            (unsigned)Probe.LaunchMask, (unsigned)Probe.CopyMask,
            (unsigned)Probe.DrainMask, (unsigned)Result);
    RELEASE(Probe.Retained);
    RELEASE(Table);
    return 1;
}

//
// Model a device with enough space for the spare only after the ordered
// worker frees the completed wave. These cases have a single worker.
//

static PCU_MEM_ALLOC OriginalAllocate;
static PPH_CU_ALLOCATE_ASYNC OriginalAllocateAsync;
static PPH_CU_DEVICE_CONTEXT LimitedDevice;
static BOOLEAN SawBatchScratch;
static BOOLEAN AllocatedSpare;

static
BOOLEAN
CanAllocateSpare(
    VOID
    )
{
    if (LimitedDevice->BatchScratch) {
        return FALSE;
    }
    AllocatedSpare = TRUE;
    return TRUE;
}

static
CU_RESULT
AllocateUnderPressure(
    _Out_ PCU_DEVICE_POINTER Pointer,
    _In_ SIZE_T Bytes
    )
{
    return (CanAllocateSpare() ? OriginalAllocate(Pointer, Bytes) :
            CUDA_ERROR_OUT_OF_MEMORY);
}

static
CU_RESULT
STDAPICALLTYPE
AllocateAsyncUnderPressure(
    _Out_ PCU_DEVICE_POINTER Pointer,
    _In_ SIZE_T Bytes,
    _In_ PVOID Pool,
    _In_ CU_STREAM Stream
    )
{
    if (!CanAllocateSpare()) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    return OriginalAllocateAsync(Pointer, Bytes, Pool, Stream);
}

static
HRESULT
STDAPICALLTYPE
LoadUnderPressure(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PCU Cu = Graph->Context->Cu;

    if (Graph != Graph->CuSolveContext->HostSpareGraph) {
        return OriginalLoadInfo(Graph);
    }
    LimitedDevice = Graph->CuSolveContext->DeviceContext;
    SawBatchScratch = (LimitedDevice->BatchScratch != 0);
    if (Graph->Context->CuRuntimeContext->Current && !SawBatchScratch) {
        LimitedDevice = NULL;
        return E_UNEXPECTED;
    }
    OriginalAllocate = Cu->MemAlloc;
    OriginalAllocateAsync = LimitedDevice->AllocateAsync;
    Cu->MemAlloc = AllocateUnderPressure;
    if (OriginalAllocateAsync) {
        LimitedDevice->AllocateAsync = AllocateAsyncUnderPressure;
    }
    Result = OriginalLoadInfo(Graph);
    LimitedDevice->AllocateAsync = OriginalAllocateAsync;
    Cu->MemAlloc = OriginalAllocate;
    LimitedDevice = NULL;
    return Result;
}

//
// Start both Pow2 layouts at 2^22 vertices. Exercise the sparse reset on
// repeated GPU attempts, then repeat with the CPU oracle and full clears.
//

static
int
CheckSparsePow2(
    _In_ PH_ONLINE_JIT_CONTEXT *Online
    )
{
    const ULONG Count = 1u << 18;
    ULONG Ordinal = Online->CuDeviceOrdinal;
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[7] = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };
    PPERFECT_HASH_TABLE Table = NULL;
    PTABLE_INFO_ON_DISK Info;
    PULONG Keys;
    ULONG Mode;
    ULONG Index;
    ULONG Actual;
    HRESULT Result;

    Keys = (PULONG)malloc(Count * sizeof(*Keys));
    if (!Keys) {
        return 1;
    }
    for (Index = 0; Index < Count; Index++) {
        Keys[Index] = Index + 1;
    }

    InitializeTableOptions(1, &Ordinal, &Flags, &Create, Params);
    Flags.UseFastRange = FALSE;
    Params[2].Id = TableCreateParameterRngSeedId;
    Params[2].AsULongLong = 70;
    Params[4].Id = TableCreateParameterTableElementsId;
    Params[4].AsULongLong = 1u << 22;
    Params[5].Id = TableCreateParameterFixedAttemptsId;
    Params[5].AsULong = 4;
    Create.NumberOfElements = 6;

    for (Mode = 0; Mode < 4; Mode++) {
        Flags.UseBipartiteGraph = (Mode & 1u) != 0;
        Flags.CompareGpuAndCpuGraphs = (Mode & 2u) != 0;
        Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
            Online->Online,
            PerfectHashChm02AlgorithmId,
            PerfectHashHashMulshrolate4RXFunctionId,
            PerfectHashAndMaskFunctionId,
            sizeof(ULONG),
            Count,
            Keys,
            NULL,
            &Flags,
            &Create,
            1,
            &Table
        );
        if (Result != S_OK || !Table || !Table->TableInfoOnDisk) {
            goto Error;
        }
        Info = Table->TableInfoOnDisk;
        if (Info->NumberOfTableElements.QuadPart != (1u << 22) ||
            Info->NumberOfAttempts != 4 || Info->NumberOfSolutionsFound < 2 ||
            Table->State.UsingBipartite != Flags.UseBipartiteGraph ||
            Table->State.UsingFastRange) {
            goto Error;
        }
        for (Index = 0; Index < Count; Index++) {
            Result = Table->Vtbl->Index(Table, Keys[Index], &Actual);
            if (Result != S_OK || Actual != Index) {
                goto Error;
            }
        }
        RELEASE(Table);
    }

    free(Keys);
    return 0;

Error:
    fprintf(stderr, "Sparse CUDA Pow2 mode %u failed: 0x%08x\n",
            (unsigned)Mode, (unsigned)Result);
    RELEASE(Table);
    free(Keys);
    return 1;
}

//
// The first solvable Philox subsequence for this sorted permutation is 51.
// With coverage enabled, attempts use 23,25,... and the first winner is
// attempt 15. The next winners are 46,48,49. Without coverage the stream
// is 23,24,... and the winner is attempt 29. These counts were established
// by independent serial peeling. Exercise the boundary before success and
// partial speculative batches on both sides of 32 candidates.
//

static
int
CheckSeedOrder(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ BOOLEAN Budget
    )
{
    const struct {
        PERFECT_HASH_TABLE_CREATE_PARAMETER_ID Limit;
        ULONG Attempts;
        ULONG Solutions;
        BOOLEAN SkipCoverage;
    } Cases[] = {
        { TableCreateParameterFixedAttemptsId, 14, 0, FALSE },
        { TableCreateParameterMaxAttemptsId, 15, 1, FALSE },
        { TableCreateParameterMinAttemptsId, 31, 1, FALSE },
        { TableCreateParameterFixedAttemptsId, 33, 1, FALSE },
        { TableCreateParameterFixedAttemptsId, 49, 4, FALSE },
        { TableCreateParameterMaxSolveAttemptsId, 28, 0, TRUE },
        { TableCreateParameterMaxSolveAttemptsId, 29, 1, TRUE }
    };
    static ULONG Keys[4096];
    ULONG Ordinal = Online->CuDeviceOrdinal;
    ULONG Index;
    ULONG Offset;
    ULONG Value;
    ULONG Actual;
    ULONG Wide;
    HRESULT Result;
    PTABLE_INFO_ON_DISK Info;
    PPERFECT_HASH_TABLE Table = NULL;
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[7] = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };

    for (Offset = 0; Offset < ARRAYSIZE(Keys); Offset++) {
        Value = (Offset + 2u) * 0x9e3779b9u;
        Value = (Value ^ (Value >> 16)) * 0x85ebca6bu;
        Value = (Value ^ (Value >> 13)) * 0xc2b2ae35u;
        Keys[Offset] = Value ^ (Value >> 16);
    }
    qsort(Keys, ARRAYSIZE(Keys), sizeof(Keys[0]), CompareTestKeys);
    if (Budget) {
        return CheckBatchFaults(Online, Keys, ARRAYSIZE(Keys));
    }

    InitializeTableOptions(1, &Ordinal, &Flags, &Create, Params);
    //
    // InitializeTableOptions writes seven slots. This solve uses the first
    // six, replacing the coverage minimum with its attempt limit.
    //

    Create.NumberOfElements = 6;
    Params[2].Id = TableCreateParameterRngSeedId;
    Params[2].AsULongLong = 12391;
    Params[4].Id = TableCreateParameterRngSubsequenceId;
    Params[4].AsULongLong = 22;

    for (Index = 0; Index < ARRAYSIZE(Cases); Index++) {
        Flags.SkipMemoryCoverageInFirstGraphWinsMode =
            Cases[Index].SkipCoverage;
        Params[5].Id = Cases[Index].Limit;
        Params[5].AsULong = Cases[Index].Attempts;
        OriginalLoadInfo = GraphCuInterface.LoadInfo;
        SawBatchScratch = FALSE;
        AllocatedSpare = FALSE;
        GraphCuInterface.LoadInfo = LoadUnderPressure;
        Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
            Online->Online,
            PerfectHashChm02AlgorithmId,
            PerfectHashHashMulshrolate2RXFunctionId,
            PerfectHashAndMaskFunctionId,
            sizeof(ULONG),
            ARRAYSIZE(Keys),
            Keys,
            NULL,
            &Flags,
            &Create,
            1,
            &Table
        );
        GraphCuInterface.LoadInfo = OriginalLoadInfo;
        //
        // A batched solve must make room before the first spare allocation.
        // Scalar fallback and debug solves can run without a batch.
        //

        if ((SawBatchScratch || Cases[Index].Solutions > 1) &&
            !AllocatedSpare) {
            goto Error;
        }
        if (!Cases[Index].Solutions) {
            HRESULT Expected = (Cases[Index].SkipCoverage ?
                PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED :
                PH_E_ONLINE_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION);

            if (Table || Result != Expected) {
                goto Error;
            }
            continue;
        }
        if (Result != S_OK || !Table || !Table->TableInfoOnDisk) {
            goto Error;
        }
        Info = Table->TableInfoOnDisk;
        if (Info->Seed1 != 462591749 || Info->Seed2 != 59960107 ||
            Info->Seed3 != 370279168 ||
            Info->NumberOfAttempts != Cases[Index].Attempts ||
            Info->NumberOfSolutionsFound != Cases[Index].Solutions ||
            Info->NumberOfFailedAttempts !=
                Cases[Index].Attempts - Cases[Index].Solutions) {
            goto Error;
        }
        for (Offset = 0; Offset < ARRAYSIZE(Keys); Offset++) {
            Result = Table->Vtbl->Index(Table, Keys[Offset], &Actual);
            if (Result != S_OK || Actual != Offset) {
                goto Error;
            }
        }
        RELEASE(Table);
    }

    //
    // Require the first raw Philox draw at attempt 68 to pass through
    // the batch peeler, then replay it with the scalar solver.
    //

    Result = BatchSupport(Ordinal);
    if (Result == S_FALSE) {
        fprintf(stderr, "Skipping high-degree and unequal-bank batches: "
                        "cooperative launch unavailable or disabled.\n");
        return 0;
    }
    if (FAILED(Result)) {
        goto Error;
    }
    for (Offset = 0; Offset < ARRAYSIZE(Keys); Offset++) {
        Keys[Offset] = Offset;
    }
    Flags.SkipMemoryCoverageInFirstGraphWinsMode = FALSE;
    Params[2].AsULongLong = 2315137215790911525ULL;
    Params[4].AsULongLong = 2552;
    Params[5].Id = TableCreateParameterFixedAttemptsId;
    Params[5].AsULong = 68;
    memset(&Probe, 0, sizeof(Probe));
    Probe.Fault = ObserveHash;
    Probe.Hash = PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId;
    Probe.Mode = PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE;
    Probe.HighDegree = TRUE;
    OriginalReset = GraphCuInterface.Reset;
    GraphCuInterface.Reset = ResetWithBatchFault;
    Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
        Online->Online,
        PerfectHashChm02AlgorithmId,
        PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
        PerfectHashAndMaskFunctionId,
        sizeof(ULONG),
        ARRAYSIZE(Keys),
        Keys,
        NULL,
        &Flags,
        &Create,
        1,
        &Table
    );
    GraphCuInterface.Reset = OriginalReset;
    if (Probe.Fallback) {
        fprintf(stderr, "Skipping high-degree batch check: no scratch.\n");
    }
    if (Result != S_OK || !Table || !Table->TableInfoOnDisk ||
        (!Probe.Fallback && (!Probe.LaunchMask || !Probe.Published)) ||
        Table->TableInfoOnDisk->NumberOfAttempts != 68 ||
            Table->TableInfoOnDisk->NumberOfSolutionsFound != 27) {
        goto Error;
    }
    RELEASE(Table);

    //
    // Unequal banks use the raw solver interface. Require a real batch
    // for each hash and compare every key against the scalar CPU index.
    //

    Params[5].Id = TableCreateParameterFastRangeBank1RatioId;
    Params[5].AsDouble = 0.5;
    for (Index = 0; Index < ARRAYSIZE(BatchHashes); Index++) {
        for (Wide = 0; Wide < 2; Wide++) {
            Flags.DoNotTryUseHash16Impl = (Wide != 0);
            memset(&Probe, 0, sizeof(Probe));
            Probe.Fault = ObserveHash;
            Probe.Hash = BatchHashes[Index].Id;
            Probe.Mode = PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE;
            Probe.Asymmetric = TRUE;
            Probe.Wide = (Wide != 0);
            GraphCuInterface.Reset = ResetWithBatchFault;
            Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
                Online->Online,
                PerfectHashChm02AlgorithmId,
                Probe.Hash,
                PerfectHashAndMaskFunctionId,
                sizeof(ULONG),
                ARRAYSIZE(Keys),
                Keys,
                NULL,
                &Flags,
                &Create,
                1,
                &Table
            );
            GraphCuInterface.Reset = OriginalReset;
            if (Result != S_OK || !Table ||
                !Table->State.UsingAsymmetricBipartite || Probe.Fallback ||
                !Probe.LaunchMask || !Probe.Published) {
                fprintf(stderr, "Unequal CUDA hash %u width %u launch=%u "
                                "winner=%u fallback=%u\n",
                        (unsigned)Probe.Hash, Wide ? 32u : 16u,
                        (unsigned)Probe.LaunchMask, (unsigned)Probe.Published,
                        (unsigned)Probe.Fallback);
                goto Error;
            }
            for (Offset = 0; Offset < ARRAYSIZE(Keys); Offset++) {
                Result = Table->Vtbl->Index(Table, Keys[Offset], &Actual);
                if (Result != S_OK || Actual != Offset) {
                    goto Error;
                }
            }
            RELEASE(Table);
        }
    }
    printf("CUDA unequal-bank batch and scalar parity passed for %u hashes "
           "at 16 and 32 bits.\n", (unsigned)ARRAYSIZE(BatchHashes));
    return 0;

Error:
    fprintf(stderr, "Philox order case %u failed: 0x%08x\n",
            (unsigned)Index, (unsigned)Result);
    RELEASE(Table);
    return 1;
}

//
// Only excuse a missing wide launch when the device lacks the resources
// for 32 rows, or a real allocation fails. A flag set by the solver alone
// cannot prove that the upgrade was attempted.
//

static
CU_RESULT
STDAPICALLTYPE
ObserveWideMemory(
    _Out_ PSIZE_T FreeBytes,
    _Out_ PSIZE_T TotalBytes
    )
{
    PPH_CU_DEVICE_CONTEXT Device;
    SIZE_T Vertices = Probe.Target->NumberOfVertices;
    SIZE_T PerRow = Vertices * sizeof(ULONGLONG);
    SIZE_T Bytes;
    SIZE_T Rows;
    SIZE_T Sms;
    CU_RESULT Result = Probe.MemoryInfo(FreeBytes, TotalBytes);

    if (CU_FAILED(Result)) {
        return Result;
    }
    Device = Probe.Target->CuSolveContext->DeviceContext;
    if (!Device->BatchScratch) {
        Probe.Fallback = (*FreeBytes / 4 < PH_CU_BATCH_RESULT_BYTES + PerRow);
        return Result;
    }
    Probe.MemoryQueries++;
    Bytes = sizeof(Device->BatchResults) + PH_CU_MAX_CANDIDATES * PerRow;
    Sms = Device->Device->Attributes.MultiprocessorCount;
    Probe.Fallback = (*FreeBytes / 4 < Bytes ||
                      Vertices * PH_CU_MAX_CANDIDATES > Sms * 32768);
    if (Probe.ClampSms && !Probe.Fallback) {
        Rows = (*FreeBytes / 4 - sizeof(Device->BatchResults)) / PerRow;
        Rows = min(Rows, Sms * 32768 / Vertices);
        if (Rows > PH_CU_MAX_CANDIDATES) {
            Probe.AllocationLimit = Bytes;
            Probe.ExpectedBytes = sizeof(Device->BatchResults) + Rows * PerRow;
        }
    }
    return Result;
}

static
CU_RESULT
CheckWideRequest(
    _In_ SIZE_T Bytes
    )
{
    if (Probe.ExpectedBytes) {
        if (Bytes != Probe.ExpectedBytes) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (!Probe.Injected) {
            Probe.Injected = TRUE;
            Probe.ExpectedBytes = Probe.AllocationLimit;
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return CUDA_SUCCESS;
}

static
CU_RESULT
ObserveWideAllocation(
    _Out_ PCU_DEVICE_POINTER Pointer,
    _In_ SIZE_T Bytes
    )
{
    CU_RESULT Result = CheckWideRequest(Bytes);

    if (CU_FAILED(Result)) {
        return Result;
    }
    Result = Probe.MemAlloc(Pointer, Bytes);
    Probe.Fallback = (Result == CUDA_ERROR_OUT_OF_MEMORY);
    return Result;
}

static
CU_RESULT
STDAPICALLTYPE
ObserveWideAllocationAsync(
    _Out_ PCU_DEVICE_POINTER Pointer,
    _In_ SIZE_T Bytes,
    _In_ PVOID Pool,
    _In_ CU_STREAM Stream
    )
{
    CU_RESULT Result = CheckWideRequest(Bytes);

    if (CU_FAILED(Result)) {
        return Result;
    }
    Result = Probe.AllocateAsync(Pointer, Bytes, Pool, Stream);
    Probe.Fallback = (Result == CUDA_ERROR_OUT_OF_MEMORY);
    return Result;
}

static
HRESULT
ObserveBatchPacket(
    _In_ PPH_CU_BATCH Batch,
    _In_ CU_STREAM Stream
    )
{
    HRESULT Result = Probe.Launch(Batch, Stream);

    if (Batch->Reserved) {
        Probe.Published = (Result == S_OK);
        Probe.Declined = (Result == PH_E_NOT_IMPLEMENTED);
    } else if (Batch->Attempt == 1) {
        Probe.Declined = (Result == PH_E_NOT_IMPLEMENTED);
        Probe.ReducedRamp = (Batch->Rows * 8 < PH_CU_MAX_CANDIDATES);
    } else if (Batch->Attempt == 1817 && Batch->Width == 32 &&
               Probe.Target->CuSolveContext->DeviceContext->WideBatch &&
               Result == S_OK) {
        Probe.NarrowTail = TRUE;
    }
    return Result;
}

//
// Keep all hooks local to the coordinator's reset. Simulate an older
// CUDA library or deny the upgrade without denying the original scratch.
//

static
HRESULT
STDAPICALLTYPE
ResetWithBatchCheck(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PPH_CU_RUNTIME_CONTEXT Runtime = Graph->Context->CuRuntimeContext;
    PPH_CU_LAUNCH_BATCH Wide = Runtime->LaunchWideBatch;
    PPH_CU_MEMORY_INFO Memory = Runtime->MemoryInfo;
    PPH_CU_DEVICE_CONTEXT Device = Graph->CuSolveContext->DeviceContext;
    PCU Cu = Device->Cu;
    PH_CU_DEVICE Bounded;
    PPH_CU_DEVICE Saved = Device->Device;
    CU_DEVICE_POINTER Original = Device->BatchScratch;
    BOOLEAN Observe = (!Original || (Probe.Fault == ObserveWideBatch &&
                                     !Device->TriedWideBatch));
    BOOLEAN Sharded = (Graph->Context->Table->CuAttemptStride != 0);
    PPH_CU_LAUNCH_BATCH *Launch = Sharded ? &Runtime->LaunchShardBatch :
                                          &Runtime->LaunchBatch;

    Probe.Target = Graph;
    Probe.Launch = *Launch;
    if (Sharded && (!Probe.Launch || !Runtime->Ordered ||
                    (!Graph->Context->Attempts && !Runtime->UseBatch))) {
        return E_UNEXPECTED;
    }
    *Launch = (Probe.Fault == HideShardBatch ? NULL : ObserveBatchPacket);
    if (Probe.Fault == HideWideBatch) {
        Runtime->LaunchWideBatch = NULL;
    }
    if (Probe.Fault == DenyWideScratch && Original) {
        Probe.DeniedQuery = 1;
        Runtime->MemoryInfo = LimitedMemoryInfo;
    } else if (Observe) {
        if (Original && Probe.ClampSms &&
            Saved->Attributes.MultiprocessorCount > 8) {
            Bounded = *Saved;
            Bounded.Attributes.MultiprocessorCount = 8;
            Device->Device = &Bounded;
        }
        Probe.MemoryInfo = Memory;
        Probe.MemAlloc = Cu->MemAlloc;
        Probe.AllocateAsync = Device->AllocateAsync;
        Runtime->MemoryInfo = ObserveWideMemory;
        Cu->MemAlloc = ObserveWideAllocation;
        if (Probe.AllocateAsync) {
            Device->AllocateAsync = ObserveWideAllocationAsync;
        }
    }
    Runtime->ValidateBatch = TRUE;
    Result = OriginalReset(Graph);
    *Launch = Probe.Launch;
    Device->Device = Saved;
    if (Observe) {
        Cu->MemAlloc = Probe.MemAlloc;
        Device->AllocateAsync = Probe.AllocateAsync;
    }
    Runtime->MemoryInfo = Memory;
    Runtime->LaunchWideBatch = Wide;

    if (Result != PH_S_CONTINUE_GRAPH_SOLVING) {
        return Result;
    }
    if (Sharded) {
        if (Probe.Fault == HideShardBatch &&
            (Runtime->UseBatch || Runtime->Current)) {
            return E_UNEXPECTED;
        }
        return Result;
    }
    if (!Runtime->Current) {
        if (Probe.LaunchMask || (!Probe.Fallback && !Probe.Declined)) {
            return E_UNEXPECTED;
        }
        return Result;
    }
    if (!Probe.LaunchMask) {
        Probe.Fallback = FALSE;
        Probe.LaunchMask = 1;
    }
    if (Probe.Fault == DenyWideScratch && Original &&
        Device->BatchScratch != Original) {
        return E_UNEXPECTED;
    }
    if (Runtime->Cursor == 1) {
        BOOLEAN Eligible = (Graph->Attempt > PH_CU_WIDEN_AFTER_ATTEMPTS &&
                            Probe.Fault != HideWideBatch);

        if (Device->TriedWideBatch != Eligible ||
            Probe.MemoryQueries != (ULONG)Eligible ||
            (Eligible && Probe.Fault == ObserveWideBatch &&
             !Probe.Fallback && !Device->WideBatch)) {
            return E_UNEXPECTED;
        }
    }
    if (Device->WideBatch) {
        ULONG Remaining = Graph->Context->MaxSolveAttempts -
                          (ULONG)Graph->Attempt + 1;

        if (Probe.Fault != ObserveWideBatch ||
            (Runtime->Cursor == 1 && Runtime->Available !=
             min(Remaining, PH_CU_MAX_WIDE_CANDIDATES))) {
            return E_UNEXPECTED;
        }
        if (Runtime->Available == PH_CU_MAX_WIDE_CANDIDATES) {
            Probe.Published = TRUE;
        }
    } else if (Runtime->Available > PH_CU_MAX_CANDIDATES) {
        return E_UNEXPECTED;
    }
    return Result;
}

//
// The known winner at subsequence 1,900 needs a raw multiplier. With a
// base of 1,832, rank 3 of 8 must switch to raw draws at global attempt
// 68 (local attempt 9). Advancing just the RNG would normalize that draw.
//

static
int
CheckAttemptShard(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ BOOLEAN CanBatch,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PULONG Keys
    )
{
    const struct {
        ULONG Rank;
        ULONG Count;
        ULONG Limit;
        ULONGLONG Base;
        HRESULT Expected;
        BOOLEAN Hide;
    } Cases[] = {
        { 3, 8, 8, 1832,
          PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED, FALSE },
        { 3, 8, 9, 1832, S_OK, FALSE },
        { 3, 8, 9, 1832, S_OK, TRUE },
        { 3, 8, 238, 0, S_OK, FALSE },
        { 1, 2, 950, 0, S_OK, FALSE },
        { 0, 1, 1900, 0, S_OK, FALSE },
        { 3, 8, 9, ~0ULL - 67, PH_E_INVALID_TABLE_CREATE_PARAMETERS, FALSE },
        { 3, 8, 0, 0, PH_E_INVALID_TABLE_CREATE_PARAMETERS, FALSE },
        { 8, 8, 1, 0, E_INVALIDARG, FALSE }
    };
    ULONG Index;
    ULONG Ordinal = Online->CuDeviceOrdinal;
    HRESULT Result;
    PTABLE_INFO_ON_DISK Info;
    PPERFECT_HASH_TABLE Table = NULL;
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[7] = { 0 };

    InitializeTableOptions(1, &Ordinal, &Flags, &Create, Params);
    Flags.SkipMemoryCoverageInFirstGraphWinsMode = TRUE;
    Create.NumberOfElements = ARRAYSIZE(Params);
    Params[2].Id = TableCreateParameterRngSeedId;
    Params[2].AsULongLong = 12345;
    Params[4].Id = TableCreateParameterMaxSolveAttemptsId;
    Params[5].Id = TableCreateParameterRngSubsequenceId;
    Params[6].Id = TableCreateParameterCuAttemptShardId;
    for (Index = 0; Index < ARRAYSIZE(Cases); Index++) {
        BOOLEAN Observe = (CanBatch && Cases[Index].Expected == S_OK);

        if (Observe) {
            memset(&Probe, 0, sizeof(Probe));
            if (Cases[Index].Hide) {
                Probe.Fault = HideShardBatch;
            }
            OriginalReset = GraphCuInterface.Reset;
            GraphCuInterface.Reset = ResetWithBatchCheck;
        }
        Params[4].AsULong = Cases[Index].Limit;
        Params[5].AsULongLong = Cases[Index].Base;
        Params[6].AsCuAttemptShard[0] = Cases[Index].Rank;
        Params[6].AsCuAttemptShard[1] = Cases[Index].Count;
        Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
            Online->Online,
            PerfectHashChm02AlgorithmId,
            PerfectHashHashMulshrolate2RXFunctionId,
            PerfectHashAndMaskFunctionId,
            sizeof(ULONG),
            NumberOfKeys,
            Keys,
            NULL,
            &Flags,
            &Create,
            1,
            &Table
        );
        if (Observe) {
            GraphCuInterface.Reset = OriginalReset;
            if (!Cases[Index].Hide && !Probe.Published &&
                !Probe.Declined && !Probe.Fallback) {
                goto Error;
            }
        }
        if (Result != Cases[Index].Expected) {
            goto Error;
        }
        if (Result != S_OK && !Table) {
            continue;
        }
        if (Result != S_OK || !Table || !Table->TableInfoOnDisk) {
            goto Error;
        }
        Info = Table->TableInfoOnDisk;
        if (Table->RngSubsequence != 1900 ||
            Info->NumberOfAttempts != Cases[Index].Limit ||
            Info->Seed1 != 1828714831u || Info->Seed2 != 3552235572u ||
            Info->Seed3 != 153033472u) {
            goto Error;
        }
        RELEASE(Table);
    }
    return 0;

Error:
    fprintf(stderr, "Shard case %u: 0x%08x\n",
            (unsigned)Index, (unsigned)Result);
    RELEASE(Table);
    return 1;
}

//
// Observe each initial allocation and upgrade. Fail one of them on
// request, leaving the other workers' scratch limits unchanged.
//

static
CU_RESULT
STDAPICALLTYPE
ObserveWorkerMemory(
    _Out_ PSIZE_T FreeBytes,
    _Out_ PSIZE_T TotalBytes
    )
{
    if (++Probe.MemoryQueries == Probe.DeniedQuery) {
        Probe.Injected = TRUE;
        *FreeBytes = 0;
        *TotalBytes = 0;
        return CUDA_SUCCESS;
    }
    return Probe.MemoryInfo(FreeBytes, TotalBytes);
}

//
// Use real streams and scratch allocations on one ordinal. Reinsert the
// extra workers just for this test after normal device deduplication.
//

static
HRESULT
STDAPICALLTYPE
ResetWithWideWorkers(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;
    PPH_CU_DEVICE_CONTEXT Devices = Runtime->CuDeviceContexts->DeviceContexts;
    PPH_CU_LAUNCH_BATCH Wide = Runtime->LaunchWideBatch;
    BOOLEAN Hide = (Probe.Fault == HideWideBatch);
    BOOLEAN Deny = (Probe.Fault == DenyWideScratch);
    BOOLEAN Widen = (!Hide && Probe.Workers <= 8);
    ULONG Index;
    ULONG Count = 0;
    ULONG Remaining;
    ULONG Issued = 0;

    if (!Context->Attempts) {
        if (Runtime->NumberOfContexts != Probe.Workers ||
            Runtime->DeviceCount != 1 || Runtime->BatchDevices[0] != Devices) {
            return E_UNEXPECTED;
        }
        for (Index = 1; Index < Probe.Workers; Index++) {
            Runtime->BatchDevices[Index] = &Devices[Index];
        }
        Runtime->DeviceCount = Probe.Workers;
        if (Deny) {
            Probe.DeniedQuery = Probe.Workers + 1;
        } else if (Probe.Fault == DenyLastScratch) {
            Probe.DeniedQuery = Probe.Workers;
        }
    }

    Probe.MemoryInfo = Runtime->MemoryInfo;
    Runtime->MemoryInfo = ObserveWorkerMemory;
    if (Hide) {
        Runtime->LaunchWideBatch = NULL;
    }
    Runtime->ValidateBatch = TRUE;
    Result = OriginalReset(Graph);
    Runtime->MemoryInfo = Probe.MemoryInfo;
    Runtime->LaunchWideBatch = Wide;
    if (Result != PH_S_CONTINUE_GRAPH_SOLVING) {
        return Result;
    }

    //
    // A worker may drop out after trying and failing to reserve even
    // one row. Still check the attempt budget and the exact winner.
    //

    if (Runtime->DeviceCount < Probe.Workers && !Probe.Fallback) {
        for (Index = 0; Index < Probe.Workers; Index++) {
            if (Devices[Index].BatchScratch) {
                Count++;
            }
        }
        if (Probe.MemoryQueries != Probe.Workers ||
            Count != Runtime->DeviceCount) {
            return E_UNEXPECTED;
        }
        Probe.Fallback = TRUE;
    }
    if (Runtime->Cursor != 1) {
        return Result;
    }
    Remaining = Context->MaxSolveAttempts - (ULONG)Graph->Attempt + 1;
    if (Runtime->Available > Remaining) {
        return E_UNEXPECTED;
    }
    if (Graph->Attempt <= PH_CU_WIDEN_AFTER_ATTEMPTS ||
        Probe.Published || Probe.Fallback) {
        return Result;
    }
    for (Index = 0; Index < Probe.Workers; Index++) {
        PPH_CU_DEVICE_CONTEXT Device = &Devices[Index];
        ULONG Width = Device->BatchWidth;

        if ((Widen && !Device->TriedWideBatch) ||
            (Deny && !Index && (!Probe.Injected || Device->WideBatch)) ||
            (Widen && Device->WideBatch &&
             Width != PH_CU_MAX_WIDE_CANDIDATES) ||
            (!Device->WideBatch && Width > PH_CU_MAX_CANDIDATES)) {
            return E_UNEXPECTED;
        }
        Issued += Width;
    }
    if (Runtime->Available != Issued ||
        (Widen && Probe.MemoryQueries != Probe.Workers * 2) ||
        (Hide && Issued > PH_CU_MAX_CANDIDATES) ||
        (!Widen && Issued > PH_CU_MAX_WIDE_CANDIDATES)) {
        return E_UNEXPECTED;
    }
    Probe.Published = TRUE;
    return Result;
}

//
// The first acyclic graph for these sorted keys is attempt 1,900, inside
// a partial final wave. Stopping at 1,848 leaves a final 32-candidate V1
// packet on wide scratch. A limit of 2,072 allows a full 1,024-candidate
// wave at eight workers. Replay each committed candidate with scalar CUDA.
//

static
int
CheckWideBatch(
    _In_ PH_ONLINE_JIT_CONTEXT *Online
    )
{
    const struct {
        BATCH_FAULT Fault;
        ULONG Limit;
        ULONG Workers;
    } Cases[] = {
        { ObserveWideBatch, 1899, 1 },
        { ObserveWideBatch, 1848, 1 },
        { ObserveWideBatch, 1900, 1 },
        { HideWideBatch, 1900, 1 },
        { DenyWideScratch, 1900, 1 },
        { ObserveWideBatch, 1899, 2 },
        { ObserveWideBatch, 1900, 2 },
        { HideWideBatch, 1900, 2 },
        { DenyWideScratch, 1900, 2 },
        { DenyLastScratch, 1900, 2 },
        { ObserveWideBatch, 2072, 8 },
        { ObserveWideBatch, 2072, 9 }
    };
    ULONG Keys[3008];
    ULONG Index;
    ULONG Offset;
    ULONG Ordinals[9];
    ULONG Processors = GetMaximumProcessorCount(ALL_PROCESSOR_GROUPS);
    const char *Limit = getenv("PERFECT_HASH_ONLINE_MAX_CONCURRENCY");
    ULONGLONG Cap = (Limit ? strtoull(Limit, NULL, 10) : 0);
    HRESULT Result = BatchSupport(Online->CuDeviceOrdinal);
    PTABLE_INFO_ON_DISK Info;
    PPERFECT_HASH_TABLE Table = NULL;
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[7] = { 0 };

    for (Offset = 0; Offset < ARRAYSIZE(Keys); Offset++) {
        ULONG Mix = (Offset ^ (Offset >> 7)) * 0x9e3779b9u;
        Keys[Offset] = 1 + Offset * 4 + (Mix >> 30);
    }
    if (CheckAttemptShard(Online, Result == S_OK, ARRAYSIZE(Keys), Keys)) {
        return 1;
    }
    if (Result != S_OK) {
        return FAILED(Result) ? 1 : 0;
    }

    for (Index = 0; Index < ARRAYSIZE(Ordinals); Index++) {
        Ordinals[Index] = Online->CuDeviceOrdinal;
    }
    InitializeTableOptions(1, Ordinals, &Flags, &Create, Params);
    Flags.SkipMemoryCoverageInFirstGraphWinsMode = TRUE;
    Create.NumberOfElements = 5;
    Params[2].Id = TableCreateParameterRngSeedId;
    Params[2].AsULongLong = 12345;
    Params[4].Id = TableCreateParameterMaxSolveAttemptsId;
    for (Index = 0; Index < ARRAYSIZE(Cases); Index++) {
        ULONG Workers = Cases[Index].Workers;

        if (Workers > 1 && (Workers > Processors || (Cap && Workers > Cap))) {
            continue;
        }
        Params[0].AsULong = Workers;
        Params[3].AsValueArray.NumberOfValues = Workers;
        Params[4].AsULong = Cases[Index].Limit;
        memset(&Probe, 0, sizeof(Probe));
        Probe.Workers = Workers;
        Probe.Fault = Cases[Index].Fault;

        //
        // Eight SMs allow 41 rows. Require a request for all 41, deny
        // it, then require a retry at 32. Respect tighter device limits.
        //

        Probe.ClampSms = (Cases[Index].Limit == 1899);
        OriginalReset = GraphCuInterface.Reset;
        GraphCuInterface.Reset = (Workers > 1 ? ResetWithWideWorkers :
                                                ResetWithBatchCheck);
        Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
            Online->Online,
            PerfectHashChm02AlgorithmId,
            PerfectHashHashMulshrolate2RXFunctionId,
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
        GraphCuInterface.Reset = OriginalReset;
        if (Workers > 1) {
            if ((!Probe.Published && !Probe.Fallback) ||
                (Probe.Fault == DenyLastScratch &&
                 (!Probe.Fallback || !Probe.Injected))) {
                goto Error;
            }
        } else if (!Probe.LaunchMask) {
            if (Probe.Declined) {
                fprintf(stderr, "Skipping batch check: V1 declined.\n");
            } else if (Probe.Fallback) {
                fprintf(stderr, "Skipping batch check: no initial scratch.\n");
            } else {
                goto Error;
            }
        } else if (Probe.Fault == ObserveWideBatch) {
            if ((Probe.ExpectedBytes && !Probe.Injected) ||
                (!Probe.Published && !Probe.Fallback) ||
                (Cases[Index].Limit == 1848 && Probe.Published &&
                 !Probe.ReducedRamp && !Probe.NarrowTail)) {
                goto Error;
            }
            if (!Probe.Published) {
                fprintf(stderr, "Skipping wide launch: limited resources.\n");
            }
        } else if (Probe.Fault == DenyWideScratch &&
                   (Probe.MemoryQueries != 1 || !Probe.Injected)) {
            goto Error;
        }
        if (Cases[Index].Limit < 1900) {
            if (Table || Result !=
                PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED) {
                goto Error;
            }
            continue;
        }
        if (Result != S_OK || !Table || !Table->TableInfoOnDisk) {
            goto Error;
        }
        Info = Table->TableInfoOnDisk;
        if (Info->NumberOfAttempts != 1900 ||
            Info->NumberOfSolutionsFound != 1 || Info->Seed1 != 1828714831u ||
            Info->Seed2 != 3552235572u || Info->Seed3 != 153033472u) {
            goto Error;
        }
        RELEASE(Table);
    }
    return 0;

Error:
    fprintf(stderr, "Wide case %u used=%u fallback=%u queries=%u: 0x%08x\n",
            (unsigned)Index, (unsigned)Probe.Published,
            (unsigned)Probe.Fallback, (unsigned)Probe.MemoryQueries,
            (unsigned)Result);
    RELEASE(Table);
    return 1;
}

//
// Exercise solve-wide caps with CPU reference graphs enabled.
//

static
_Success_(return == S_OK)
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
    ULONG Workers = (RetainBest && !Mixed ? 1 : 2);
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
    Params[4].AsULong = (Mixed ? 2 : 1);
    if (LimitId == TableCreateParameterMaxSolveAttemptsId) {
        Flags.CompareGpuAndCpuGraphs = TRUE;
        Params[4].AsULong = 1;
    }

    if (RetainBest) {
        Flags.FindBestGraph = TRUE;
        Flags.CompareGpuAndCpuGraphs = Mixed;
        Flags.SkipGraphVerification = !Mixed;
        Params[4].AsULong = (Mixed ? 1 : 2);
        Params[5].AsULong = ARRAYSIZE(Keys);
        Create.NumberOfElements = 7;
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
        Metrics.NumberOfAttempts != 1 || Metrics.NumberOfFailedAttempts != 0) {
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
CheckMixedCpuLoadFailure(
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

//
// The CPU peer rejects the first graph. Leave the retry to the GPU, which
// must recreate its comparison graph after the initial allocation failure.
//

static
int
CheckMixedGpuOutOfMemory(
    _In_ PH_ONLINE_JIT_CONTEXT *Online,
    _In_ PERFECT_HASH_TABLE_CREATE_PARAMETER_ID LimitId
    )
{
    HRESULT Result;
    BOOLEAN EagerSpare =
        (LimitId == TableCreateParameterBestCoverageAttemptsId);
    BOOLEAN FirstWinner = (LimitId == TableCreateParameterMaxSolveAttemptsId);
    ULONG Expected = (EagerSpare || FirstWinner ? 1 : 2);
    PH_ONLINE_JIT_TABLE_METRICS Metrics = { 0 };

    //
    // The CPU can still win when GPU setup runs out of memory. Check
    // rollback on return from LoadInfo, before pool rundown can mask it.
    // A failed eager spare must also release the primary's loaded oracle.
    //

    memset(&Probe, 0, sizeof(Probe));
    Probe.Fault = (EagerSpare ? FailEagerSpareLoad : FailFirstGraphLoad);
    OriginalLoadInfo = GraphCuInterface.LoadInfo;
    GraphCuInterface.LoadInfo = LoadWithAssignedFailure;
    Result = CreateCappedTable(Online, LimitId, EagerSpare, TRUE, &Metrics);
    GraphCuInterface.LoadInfo = OriginalLoadInfo;
    if (Result != S_OK || !Probe.Injected || !ReleasedFailedPool() ||
        Metrics.NumberOfAttempts != Expected ||
        Metrics.NumberOfSolutionsFound != Expected) {
        fprintf(stderr, "Mixed GPU OOM result=0x%08x injected=%u rollback=%u\n",
                (unsigned)Result, (unsigned)Probe.Injected,
                (unsigned)Probe.RolledBack);
        RELEASE(Probe.Retained);
        return 1;
    }
    RELEASE(Probe.Retained);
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

    if (Graph != Graph->CuSolveContext->HostSpareGraph) {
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
    return PH_S_GRAPH_SOLVING_STOPPED;
}

static
int
CheckRetainedWinner(
    _In_ PH_ONLINE_JIT_CONTEXT *Online
    )
{
    HRESULT Result;
    PH_ONLINE_JIT_TABLE_METRICS Metrics = { 0 };

    SpareResets = 0;
    OriginalReset = GraphCuInterface.Reset;
    GraphCuInterface.Reset = StopAfterSpareReset;
    Result = CreateCappedTable(Online,
                               TableCreateParameterFixedAttemptsId,
                               TRUE,
                               FALSE,
                               &Metrics);
    GraphCuInterface.Reset = OriginalReset;
    if (Result != S_OK || SpareResets != 1 ||
        Metrics.NumberOfAttempts != 2 ||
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
    if (Result == S_OK && InjectComparison) {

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

static PCU_CTX_POP_CURRENT OriginalPop;
static ULONG PopCalls;
static ULONG DeniedPops;

static
CU_RESULT
FailCallerPop(
    _Outptr_opt_result_maybenull_ PPCU_CONTEXT Context
    )
{
    if (++PopCalls <= DeniedPops) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (PopCalls == 1) {
        CU_RESULT Status = OriginalPop(Context);

        return CU_FAILED(Status) ? Status : CUDA_ERROR_INVALID_VALUE;
    }
    return OriginalPop(Context);
}

//
// Leave the secondary frame installed after four refused pops. The
// worker must finish both pops before the thread returns to its pool.
//

static
CU_RESULT
DenyBatchUnbind(
    _In_opt_ PCU_CONTEXT Context
    )
{
    if (!Context && PopCalls == 4) {
        DeniedPops = 0;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

//
// Block both contexts, then block the second again after the first
// drains. The final observation restores the caller on each pass.
//

static PPH_CU_DEVICE_CONTEXT ReplayDevices;
static ULONG ReplayMask;

static
CU_RESULT
STDAPICALLTYPE
CheckReplayRelease(
    _In_ CU_DEVICE Index
    )
{
    if ((ULONG)Index < 2 && ReplayDevices[Index].BuffersProcessed) {
        ReplayMask |= 1u << Index;
    }
    return CUDA_SUCCESS;
}

static
CU_RESULT
RefuseReplayPop(
    _Outptr_opt_result_maybenull_ PPCU_CONTEXT Context
    )
{
    //
    // Each group of eight denials blocks two four-attempt recoveries.
    // Let the final check on each pass observe a successful pop.
    //

    if (++PopCalls == 9 || PopCalls > 17) {
        return OriginalPop(Context);
    }
    return CUDA_ERROR_INVALID_VALUE;
}

static
HRESULT
CheckRepeatedRundown(
    _In_ PPH_CU_DEVICE_CONTEXT Device,
    _In_ PCU_CONTEXT Caller
    )
{
    ULONG Index;
    HRESULT Result;
    PCU_CONTEXT Current;
    PCU Cu = Device->Cu;
    PALLOCATOR Allocator = Cu->Allocator;
    PCU_CTX_SET_CURRENT Set = Cu->CtxSetCurrent;
    PPH_CU_RUNTIME_CONTEXT Runtime;
    PPH_CU_DEVICE_CONTEXTS Group;

    Runtime = Allocator->Vtbl->Calloc(Allocator, 1, sizeof(*Runtime));
    if (!Runtime) {
        return E_OUTOFMEMORY;
    }
    Group = Allocator->Vtbl->Calloc(Allocator, 1, sizeof(*Group) +
                                    sizeof(*Device));
    if (!Group || CU_FAILED(Cu->CtxPushCurrent(Device->Context))) {
        Allocator->Vtbl->FreePointer(Allocator, PPV(&Runtime));
        Allocator->Vtbl->FreePointer(Allocator, PPV(&Group));
        return E_UNEXPECTED;
    }

    Runtime->Cu = Cu;
    Cu->Vtbl->AddRef(Cu);
    Runtime->CuDeviceContexts = Group;
    Runtime->PrimaryRelease = CheckReplayRelease;
    Group->NumberOfDeviceContexts = 2;
    ReplayDevices = Group->DeviceContexts;
    for (Index = 0; Index < 2; Index++) {
        ReplayDevices[Index].Cu = Cu;
        ReplayDevices[Index].Caller = &Runtime->Caller;
        ReplayDevices[Index].Handle = Index;
        ReplayDevices[Index].Context = Index ? Caller : Device->Context;
    }
    Runtime->Caller.Pending = ReplayDevices;
    Runtime->Caller.Previous = Caller;
    ReplayMask = 0;
    PopCalls = 0;
    OriginalPop = Cu->CtxPopCurrent;
    Cu->CtxPopCurrent = RefuseReplayPop;
    Cu->CtxSetCurrent = DenyBatchUnbind;
    Result = DestroyCuRuntimeContext(&Runtime);
    Cu->CtxPopCurrent = OriginalPop;
    Cu->CtxSetCurrent = Set;
    ReplayDevices = NULL;
    return (Result == PH_E_CUDA_DRIVER_API_CALL_FAILED &&
            ReplayMask == 3 && PopCalls == 18 &&
            CU_SUCCEEDED(Cu->CtxGetCurrent(&Current)) &&
            Current == Caller ? S_OK : E_UNEXPECTED);
}

static
HRESULT
STDAPICALLTYPE
ReleaseNestedBatch(
    _In_ PGRAPH Graph
    )
{
    return ReleaseChm02Batch(Graph->Context->CuRuntimeContext);
}

#ifdef PH_WINDOWS
static DWORD RecoveryThreadId;

static
HRESULT
STDAPICALLTYPE
CheckRecoveryThread(
    _In_ PGRAPH Graph
    )
{
    PCU_CONTEXT Current;
    PPH_CU_DEVICE_CONTEXT Device = Graph->CuSolveContext->DeviceContext;

    RecoveryThreadId = GetCurrentThreadId();
    return (CU_SUCCEEDED(Device->Cu->CtxGetCurrent(&Current)) &&
            Current == Device->Context ? S_OK : E_UNEXPECTED);
}
#endif

//
// Reuse the private caller context as a distinct batch context.
// The stack must go from caller to worker to caller and back.
//

static
HRESULT
CheckNestedBatchPop(
    _In_ PPH_CU_SOLVE_CONTEXT Worker,
    _In_ PCU_CONTEXT Secondary
    )
{
    PCU Cu = Worker->DeviceContext->Cu;
    PCU_CTX_SET_CURRENT SetCurrent = Cu->CtxSetCurrent;
    static PH_CU_DEVICE_CONTEXT Peer;
    static PH_CU_RUNTIME_CONTEXT Runtime;
    static PERFECT_HASH_CONTEXT Context;
    static GRAPH Graph;
    static GRAPH_VTBL Vtbl;
    PCU_CONTEXT Current;

    //
    // The driver hooks run one case at a time. Keep the large, aligned
    // fixtures off the stack and reset them between cases.
    //

    memset(&Peer, 0, sizeof(Peer));
    memset(&Runtime, 0, sizeof(Runtime));
    memset(&Context, 0, sizeof(Context));
    memset(&Graph, 0, sizeof(Graph));
    memset(&Vtbl, 0, sizeof(Vtbl));
    Peer.Cu = Cu;
    Peer.Context = Secondary;
    if (CU_FAILED(AllocateChm02Buffer(&Peer, &Peer.BatchScratch, 4))) {
        return E_UNEXPECTED;
    }
    Runtime.Cu = Cu;
    Runtime.Ordered = TRUE;
    Runtime.DeviceCount = 1;
    Runtime.BatchDevices[0] = &Peer;
    Context.CuRuntimeContext = &Runtime;
    Graph.Context = &Context;
    Graph.Flags.IsCuGraph = TRUE;
    Graph.CuSolveContext = Worker;
    Graph.Vtbl = &Vtbl;
    Vtbl.EnterSolvingLoop = ReleaseNestedBatch;
    PopCalls = 0;
    DeniedPops = 4;
    OriginalPop = Cu->CtxPopCurrent;
    Cu->CtxPopCurrent = FailCallerPop;
    Cu->CtxSetCurrent = DenyBatchUnbind;
    SolveChm02Graph(&Graph);
    Cu->CtxSetCurrent = SetCurrent;
    Cu->CtxPopCurrent = OriginalPop;
    if (CU_FAILED(Cu->CtxGetCurrent(&Current)) || Current != Secondary) {
        return E_UNEXPECTED;
    }
    if (Peer.BatchScratch) {
        ReleaseChm02BatchScratch(&Peer);
        return E_UNEXPECTED;
    }
    if (Context.Chm02WorkerError != PH_E_CUDA_DRIVER_API_CALL_FAILED ||
        DeniedPops || PopCalls != 6) {
        return E_UNEXPECTED;
    }

#ifdef PH_WINDOWS
    //
    // Reuse the context with the driver's ordinary callbacks restored.
    // The private frame stands in for a binding left on the pool thread.
    // The next solve must make progress without touching that binding.
    //

    Context.Cu = Cu;
    Context.Chm02WorkerError = S_OK;
    Context.RemainingSolverLoops = 2;
    Vtbl.EnterSolvingLoop = CheckRecoveryThread;
    RecoveryThreadId = 0;
    ProcessGraphCallbackChm02(NULL, &Context, &Graph.ListEntry);
    if (Context.Chm02WorkerError != S_OK || Context.ActiveSolvingLoops ||
        Context.RemainingSolverLoops != 1 || !RecoveryThreadId ||
        RecoveryThreadId == GetCurrentThreadId() ||
        CU_FAILED(Cu->CtxGetCurrent(&Current)) || Current != Secondary) {
        return E_UNEXPECTED;
    }
#endif

    return S_OK;
}

static
CU_RESULT
ReturnWrongFrame(
    _Outptr_opt_result_maybenull_ PPCU_CONTEXT Context
    )
{
    PCU_CONTEXT Actual;
    CU_RESULT Status = OriginalPop(&Actual);

    if (Context) {
        *Context = NULL;
    }
    return Status;
}

static PCU_MEMCPY_HOST_TO_DEVICE_ASYNC OriginalKeyCopy;
static BOOLEAN KeyCopySubmitted;

static
CU_RESULT
FailKeyCopy(
    _In_ CU_DEVICE_POINTER Destination,
    _In_reads_bytes_(ByteCount) PVOID Source,
    _In_ SIZE_T ByteCount,
    _In_opt_ CU_STREAM Stream
    )
{
    if (OriginalKeyCopy) {
        KeyCopySubmitted = CU_SUCCEEDED(OriginalKeyCopy(Destination,
                                                        Source,
                                                        ByteCount,
                                                        Stream));
    }
    return CUDA_ERROR_INVALID_VALUE;
}

static
CU_RESULT
DenyUploadCompletion(
    _In_ CU_STREAM Stream
    )
{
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
    HRESULT Status = E_UNEXPECTED;
    ULONG Index;
    PCU_CONTEXT Before;
    PCU_CONTEXT After;
    PCU_CONTEXT Caller = NULL;
    PCU Cu = Context->Cu;
    PCU_MEMCPY_HOST_TO_DEVICE_ASYNC Copy = Cu->MemcpyHtoDAsync;
    PCU_STREAM_SYNCHRONIZE Wait = Cu->StreamSynchronize;
    PCU_STREAM_QUERY Query = Cu->StreamQuery;
    LONG References = Keys->ReferenceCount;
    PPH_CU_SOLVE_CONTEXT Worker = Context->CuSolveContexts->SolveContexts;
    PPH_CU_DEVICE_CONTEXT Device = Worker->DeviceContext;
    BOOLEAN Coherent = Device->LocalityInfo.IsCoherentHost;

    if (CU_FAILED(Cu->CtxGetCurrent(&Before))) {
        return E_UNEXPECTED;
    }

    //
    // StartCallerStack leaves a private frame above the primary when
    // permitted. A mismatched pop must put that caller frame back.
    //

    if (Before && Before != Worker->DeviceContext->Context) {
        PH_CU_CALLER_FRAME Frame = { 0 };

        if (FAILED(CheckNestedBatchPop(Worker, Before)) ||
            FAILED(CheckRepeatedRundown(Worker->DeviceContext, Before))) {
            return E_UNEXPECTED;
        }
        Result = PopChm02Context(Device, &Frame);
        if (Result != PH_E_INVARIANT_CHECK_FAILED ||
            CU_FAILED(Cu->CtxGetCurrent(&After)) || Before != After) {
            return E_UNEXPECTED;
        }
    } else if (Before) {
        if (CU_FAILED(Cu->CtxPopCurrent(&Caller))) {
            return E_UNEXPECTED;
        }
        Before = NULL;
    }

    //
    // A matching primary needs no push or pop. A distinct or empty
    // caller needs a retry only if the first pop did nothing.
    //

    if (CU_FAILED(Cu->CtxPushCurrent(Worker->DeviceContext->Context))) {
        goto End;
    }
    OriginalPop = Cu->CtxPopCurrent;
    PopCalls = 0;
    DeniedPops = 0;
    Cu->CtxPopCurrent = FailCallerPop;
    Result = SynchronizeChm02Stream(Worker->DeviceContext, Worker->Stream);
    Cu->CtxPopCurrent = OriginalPop;
    if (CU_FAILED(OriginalPop(&After)) ||
        After != Worker->DeviceContext->Context || Result != S_OK || PopCalls) {
        goto End;
    }

    //
    // Denying all four pops exercises the alternate unbind on this
    // thread. It must leave the caller's own context intact.
    //

    for (Index = 0; Index <= 4; Index++) {
        DeniedPops = Index;
        PopCalls = 0;
        Cu->CtxPopCurrent = FailCallerPop;
        Result = SynchronizeChm02Stream(Worker->DeviceContext, Worker->Stream);
        Cu->CtxPopCurrent = OriginalPop;
        if (Result != PH_E_CUDA_DRIVER_API_CALL_FAILED ||
            PopCalls != (DeniedPops < 4 ? DeniedPops + 1 : 4) ||
            CU_FAILED(Cu->CtxGetCurrent(&After)) || Before != After) {
            goto End;
        }
    }

    //
    // The driver really pops, but the returned identity is wrong.
    // Detect the mismatch without retrying the pop on the caller's frame.
    //

    Cu->CtxPopCurrent = ReturnWrongFrame;
    Result = SynchronizeChm02Stream(Worker->DeviceContext, Worker->Stream);
    Cu->CtxPopCurrent = OriginalPop;
    if (SUCCEEDED(Result) || CU_FAILED(Cu->CtxGetCurrent(&After)) ||
        Before != After) {
        goto End;
    }

    //
    // Refuse the copy, then report an error after a real submission.
    // Neither a failed wait nor a failed query permits dropping the
    // key reference. Confirm completion on the uploading stream.
    //
    // This probe requires a real DMA even on a coherent host where the
    // original tiny key array was used directly.
    //

    Device->LocalityInfo.IsCoherentHost = FALSE;
    for (Index = 0; Index < 2; Index++) {
        OriginalKeyCopy = Index ? Copy : NULL;
        KeyCopySubmitted = FALSE;
        Cu->MemcpyHtoDAsync = FailKeyCopy;
        Result = CopyKeysToDevices(Context, Keys);
        Cu->MemcpyHtoDAsync = Copy;
        if (Result != PH_E_CUDA_DRIVER_API_CALL_FAILED ||
            KeyCopySubmitted != (Index != 0) ||
            Device->PendingKeys != Keys ||
            Keys->ReferenceCount != References + 1 ||
            CU_FAILED(Cu->CtxGetCurrent(&After)) || Before != After) {
            goto End;
        }

        Cu->StreamSynchronize = DenyUploadCompletion;
        Cu->StreamQuery = DenyUploadCompletion;
        Result = SynchronizeChm02Stream(Device, Device->Stream);
        Cu->StreamSynchronize = Wait;
        Cu->StreamQuery = Query;
        if (Result != PH_E_CUDA_DRIVER_API_CALL_FAILED ||
            Device->PendingKeys != Keys ||
            Keys->ReferenceCount != References + 1 ||
            SynchronizeChm02Stream(Device, Device->Stream) != S_OK ||
            Device->PendingKeys || Keys->ReferenceCount != References ||
            CU_FAILED(Cu->CtxGetCurrent(&After)) || Before != After) {
            goto End;
        }
    }

    Status = S_OK;

End:
    Device->LocalityInfo.IsCoherentHost = Coherent;
    if (Caller && !RestoreCaller(Cu, Caller)) {
        return E_UNEXPECTED;
    }
    return Status;
}

//
// Keep a caller-owned primary and stream alive across raw pool rebuilds.
// Stack a distinct context above the primary when compute mode permits it.
// Popping that frame must reveal the original primary after each create.
//

typedef struct _CALLER_STACK {
    PCU Cu;
    PCU_CONTEXT Primary;
    PCU_CONTEXT OtherPrimary;
    PCU_CONTEXT Private;
    cudaStream_t Stream;
    unsigned int Flags;
    LONG Ordinal;
    int OtherDevice;
} CALLER_STACK, *PCALLER_STACK;

static
HRESULT
StartCallerStack(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _Inout_ PCALLER_STACK Caller,
    _In_ LONG Ordinal
    )
{
    int Mode;
    int Status;
    CU_DEVICE Device;
    HRESULT Result;

    Result = CreateCuInstance(Context, &Caller->Cu);
    if (FAILED(Result)) {
        return Result;
    }

    Caller->Ordinal = Ordinal;
    Status = SelectNextChm02TestDevice(Ordinal + 1, 1,
                                       &Caller->OtherDevice);
    if (Status == 77) {
        Caller->OtherDevice = -1;
    } else if (Status ||
               CU_FAILED(Caller->Cu->CtxGetCurrent(&Caller->OtherPrimary)) ||
               !Caller->OtherPrimary) {
        return E_UNEXPECTED;
    }

    if (cudaDeviceGetAttribute(&Mode, cudaDevAttrComputeMode, Ordinal) !=
            cudaSuccess ||
        cudaSetDevice(Ordinal) != cudaSuccess ||
        cudaStreamCreateWithFlags(&Caller->Stream, cudaStreamNonBlocking) !=
            cudaSuccess ||
        cudaGetDeviceFlags(&Caller->Flags) != cudaSuccess ||
        CU_FAILED(Caller->Cu->CtxGetCurrent(&Caller->Primary)) ||
        !Caller->Primary) {
        return E_UNEXPECTED;
    }

    if (Mode == cudaComputeModeExclusiveProcess) {
        return S_OK;
    }
    if (CU_FAILED(Caller->Cu->DeviceGet(&Device, Ordinal)) ||
        CU_FAILED(Caller->Cu->CtxCreate(&Caller->Private,
                                       CU_CTX_SCHED_YIELD, Device))) {
        return E_UNEXPECTED;
    }
    return S_OK;
}

static
HRESULT
CheckCallerStack(
    _In_ PCALLER_STACK Caller,
    _In_opt_ PPERFECT_HASH_CONTEXT Context,
    _In_ LONG Ordinal,
    _In_ ULONG Workers
    )
{
    PCU Cu = Caller->Cu;
    PCU_CONTEXT Top;
    PCU_CONTEXT Current;
    unsigned int Flags;
    ULONG Index;
    HRESULT Result = E_UNEXPECTED;
    PPH_CU_SOLVE_CONTEXT Worker;
    PPH_CU_SOLVE_CONTEXTS Pool;

    if (Caller->Private &&
        (CU_FAILED(Cu->CtxPopCurrent(&Top)) || Top != Caller->Private)) {
        return E_UNEXPECTED;
    }

    if (CU_FAILED(Cu->CtxGetCurrent(&Current)) ||
        Current != Caller->Primary ||
        cudaGetDeviceFlags(&Flags) != cudaSuccess ||
        Flags != Caller->Flags ||
        cudaStreamSynchronize(Caller->Stream) != cudaSuccess) {
        goto End;
    }

    if (Context) {
        Pool = Context->CuSolveContexts;
        if (!Pool || Pool->NumberOfSolveContexts != Workers) {
            goto End;
        }
        for (Index = 0; Index < Workers; Index++) {
            Worker = &Pool->SolveContexts[Index];
            if (!Worker->DeviceContext || !Worker->Stream ||
                Worker->DeviceContext->Ordinal != Ordinal ||
                (cudaStream_t)Worker->Stream == Caller->Stream ||
                (Index && Worker->Stream == Pool->SolveContexts[0].Stream)) {
                goto End;
            }

            if (Ordinal == Caller->Ordinal) {
                if (Worker->DeviceContext->Context != Caller->Primary ||
                    cudaStreamGetFlags((cudaStream_t)Worker->Stream,
                                       &Flags) != cudaSuccess ||
                    !(Flags & cudaStreamNonBlocking)) {
                    goto End;
                }
            } else if (Worker->DeviceContext->Context != Caller->OtherPrimary) {
                goto End;
            }
        }
    }

    Result = S_OK;

End:
    if (Caller->Private && CU_FAILED(Cu->CtxPushCurrent(Caller->Private))) {
        Result = E_UNEXPECTED;
    }
    return Result;
}

static
HRESULT
StopCallerStack(
    _Inout_ PCALLER_STACK Caller
    )
{
    HRESULT Result = S_OK;

    if (Caller->Private) {
        if (CU_FAILED(Caller->Cu->CtxDestroy(Caller->Private))) {
            Result = E_UNEXPECTED;
        }
        Caller->Private = NULL;
    }
    if (Caller->Stream) {
        if (FAILED(CheckCallerStack(Caller, NULL, 0, 0))) {
            Result = E_UNEXPECTED;
        }
        if (cudaStreamDestroy(Caller->Stream) != cudaSuccess) {
            Result = E_UNEXPECTED;
        }
    }
    RELEASE(Caller->Cu);
    return Result;
}

//
// Inject a false rejection on the same three-key graph that just won.
//

static
HRESULT
ReportFalseCycle(
    _Inout_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    UNREFERENCED_PARAMETER(Graph);
    UNREFERENCED_PARAMETER(BlocksPerGrid);
    UNREFERENCED_PARAMETER(ThreadsPerBlock);
    UNREFERENCED_PARAMETER(SharedMemoryInBytes);
    InterlockedIncrement(&OperationCalls);
    return PH_E_GRAPH_CYCLIC_FAILURE;
}

//
// With the reuse seeds, keys 0..3 form a four-cycle. Only key 4 peels.
// Report that the GPU stopped one edge early but still found the cycle.
//

static PPERFECT_HASH_CUDA_IS_GRAPH_ACYCLIC OriginalPeel;

static
HRESULT
ReportShortPeel(
    _Inout_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    HRESULT Result;

    Result = OriginalPeel(Graph, BlocksPerGrid, ThreadsPerBlock,
                          SharedMemoryInBytes);
    if (Result == PH_E_GRAPH_CYCLIC_FAILURE && Graph->DeletedEdgeCount == 1) {
        Graph->DeletedEdgeCount--;
        Graph->OrderIndex++;
        InterlockedIncrement(&OperationCalls);
    }
    return Result;
}

//
// First require the real GPU result. Then invert a collision or success
// through both status channels, or corrupt just the graph's copy.
//

static PPERFECT_HASH_CUDA_ADD_KEYS OriginalAddKeys;
static HRESULT ExpectedHashResult;
static HRESULT HashResult;

static
HRESULT
ReportWrongHashResult(
    _Inout_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    HRESULT Result;

    Result = OriginalAddKeys(Graph, BlocksPerGrid, ThreadsPerBlock,
                             SharedMemoryInBytes);
    if (Result == ExpectedHashResult && Graph->CuHashKeysResult == Result) {
        InterlockedIncrement(&OperationCalls);
        Graph->CuHashKeysResult = (Result == S_OK && HashResult == S_OK ?
                                   PH_E_GRAPH_VERTEX_COLLISION_FAILURE :
                                   HashResult);
        return HashResult;
    }
    return Result;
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
    ParanoidCycle,
    InvalidGpuOrder,
    FailSync,
    FailOutputCopy,
    FailOutputSync,
    FailOutputQuery,
    FailOutputFence,
    FailOutputRecord,
    FailOutputFinalDrain,
    FailOutputLateFence,
    FailOutputEventSync,
    FailStagedWait,
    FailSubsetWait,
    SolutionTarget,
    InvalidDevice,
    InvalidLaunch,
    OtherDevice,
    ParanoidImpl1,
    CompareImpl2,
    ParanoidCheck,
    CompareGraphs,
    RejectWinner,
    ParanoidRejectWinner,
    RejectVertex,
    RejectWarp,
    WrongHashStatus,
    AcceptWarp,
    CompareWarp,
    CompareSelfLoop,
    ShortPeel,
    TwoGpuWorkers,
    OneGpuWorker
} SOLVER_REUSE_ACTION;

//
// These probes run on the caller during single-worker, first-winner
// creates. Fail the key barrier once, so cleanup can still drain it.
// For direct output, require an exact-width transfer to unpublished
// storage. Refuse both waits without draining the real copy. Check
// that rundown owns the same destination before allowing completion.
//

typedef struct _TRANSFER_PROBE {
    PPERFECT_HASH_TABLE Table;
    PCU_MEMCPY_DEVICE_TO_HOST_ASYNC Copy;
    PCU_MEMCPY_HOST_TO_DEVICE_ASYNC Upload;
    PCU_STREAM_SYNCHRONIZE Wait;
    PCU_STREAM_QUERY Query;
    PCU_STREAM_DESTROY Destroy;
    PCU_EVENT_RECORD Record;
    PCU_EVENT_SYNCHRONIZE Fence;
    PCU_EVENT_QUERY Poll;
    PCU_EVENT Event;
    PALLOCATOR Owner;
    CU_STREAM Stream;
    SOLVER_REUSE_ACTION Action;
    BOOLEAN Injected;
    BOOLEAN Drained;
    BOOLEAN Released;
    BOOLEAN UseEvent;
    ULONG Refused;
    ULONG Waits;
    PCU_MEM_FREE Free;
    ULONG ExpectedFrees;
    ULONG CompletedFrees;
    PPH_CU_FREE_ASYNC FreeAsync;
    CU_DEVICE_POINTER Queued;
    PVOID Output;
    PPH_CU_DEVICE_CONTEXT Device;
} TRANSFER_PROBE;

static TRANSFER_PROBE Transfer;

//
// Observe the mapping at driver boundaries, before the address can
// be recycled for the next solve. Residency is irrelevant to mincore.
//

static
BOOLEAN
CheckOutputMapping(
    _In_ BOOLEAN Mapped
    )
{
#ifdef PH_WINDOWS
    MEMORY_BASIC_INFORMATION Info;

    return (VirtualQuery(Transfer.Output, &Info, sizeof(Info)) ==
            sizeof(Info) &&
            Info.State == (Mapped ? MEM_COMMIT : MEM_FREE));
#elif defined(PH_LINUX)
    unsigned char State;
    int Saved = errno;
    int Result = mincore(Transfer.Output, 1, &State);
    BOOLEAN Match = (Mapped ? Result == 0 : Result < 0 && errno == ENOMEM);

    errno = Saved;
    return Match;
#else
    //
    // Only the ownership transition is observable here. The caller
    // retains the mapping until the first two waits have failed.
    //

    if (Transfer.Waits <= 2) {
        return Mapped;
    }
    return ((Transfer.Device->PendingOutput == Transfer.Output) == Mapped);
#endif
}

static
CU_RESULT
CheckOutputRelease(
    _In_ CU_STREAM Stream
    )
{
    PPH_CU_DEVICE_CONTEXT Device = Transfer.Device;

    if (Transfer.Action == FailStagedWait ||
        Transfer.Action == FailSubsetWait) {
        Transfer.Released = (Transfer.Drained && Stream == Transfer.Stream &&
                             !Device->PendingHost[0].Allocator);
        return Transfer.Destroy(Stream);
    }

    //
    // A late event must retire the output before all remaining
    // allocations are released synchronously.
    //

    if (Transfer.Action == FailOutputLateFence && Device->MemoryPool &&
        (!Transfer.Queued || Transfer.Refused != 2 ||
         !Transfer.CompletedFrees ||
         Transfer.CompletedFrees != Transfer.ExpectedFrees)) {
        Transfer.Injected = FALSE;
    }

    //
    // A refused record provides no completion evidence. Check that
    // the solver kept the mapping, then use the real driver to drain
    // the copy and reclaim the deliberately stranded test mapping.
    //

    if (Transfer.Action == FailOutputRecord ||
        (Transfer.Action == FailOutputFinalDrain && !Transfer.Drained)) {
        if (Device->MemoryPool &&
            (Transfer.Action == FailOutputFinalDrain ||
             Transfer.Refused != 4 || !Transfer.Queued)) {
            Transfer.Injected = FALSE;
        }
        if (!Transfer.Refused || Stream != Transfer.Stream ||
            Device->PendingOutput != Transfer.Output ||
            !CheckOutputMapping(TRUE) || CU_FAILED(Transfer.Wait(Stream)) ||
            !VirtualFree(Transfer.Output, VFS(Device->PendingOutputSize),
                         MEM_RELEASE)) {
            Transfer.Injected = FALSE;
            return Transfer.Destroy(Stream);
        }
        Device->PendingOutput = NULL;
        Device->PendingOutputSize = 0;
        Transfer.Drained = TRUE;
    }
    Transfer.Released = (Transfer.Drained && Stream == Transfer.Stream &&
                         !Device->PendingOutput &&
                         CheckOutputMapping(FALSE));
    return Transfer.Destroy(Stream);
}

//
// The driver takes the stream handle by value. Check its identity
// before forwarding through the actual cuEventRecord signature.
//

static PH_CU_RECORD_EVENT CheckOutputRecord;

static
CU_RESULT
STDAPICALLTYPE
CheckOutputRecord(
    _In_ PCU_EVENT Event,
    _In_ CU_STREAM Stream
    )
{
    PPH_CU_RECORD_EVENT Record;
    CU_RESULT Status;

    if (!Event || Transfer.Event ||
        Transfer.Refused >= (Transfer.Device->MemoryPool ? 4u : 1u) ||
        Stream != Transfer.Stream || !CheckOutputMapping(TRUE)) {
        Transfer.Injected = FALSE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (Transfer.Action == FailOutputRecord ||
        Transfer.Action == FailOutputFinalDrain ||
        (Transfer.Action == FailOutputLateFence &&
         Transfer.Device->MemoryPool && !Transfer.Queued)) {
        Transfer.Refused++;
        return CUDA_ERROR_INVALID_VALUE;
    }
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
    Record = (PPH_CU_RECORD_EVENT)Transfer.Record;
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    Status = Record(Event, Stream);
    if (CU_SUCCEEDED(Status)) {
        Transfer.Event = Event;
    }
    return Status;
}

static
CU_RESULT
CheckOutputFence(
    _In_ PCU_EVENT Event
    )
{
    if (!Event || Event != Transfer.Event || !CheckOutputMapping(TRUE) ||
        CU_FAILED(Transfer.Fence(Event))) {
        Transfer.Injected = FALSE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (Transfer.Action == FailOutputEventSync) {
        Transfer.Refused = TRUE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    Transfer.Drained = TRUE;
    return CUDA_SUCCESS;
}

static
CU_RESULT
CheckOutputPoll(
    _In_ PCU_EVENT Event
    )
{
    if (!Event || Event != Transfer.Event || !Transfer.Refused ||
        Transfer.Action != FailOutputEventSync || !CheckOutputMapping(TRUE) ||
        CU_FAILED(Transfer.Poll(Event))) {
        Transfer.Injected = FALSE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    Transfer.Drained = TRUE;
    return CUDA_SUCCESS;
}

static
CU_RESULT
CheckOutputQuery(
    _In_ CU_STREAM Stream
    )
{
    CU_RESULT Status;

    if (Transfer.UseEvent || Transfer.Action == FailStagedWait ||
        Transfer.Action == FailSubsetWait) {
        return CUDA_ERROR_NOT_READY;
    }
    Status = Transfer.Query(Stream);
    Transfer.Drained = (CU_SUCCEEDED(Status) && Stream == Transfer.Stream &&
                        CheckOutputMapping(TRUE));
    return Status;
}

//
// In the terminal case no queued pointer may be queried, even after
// an error reported by the driver following a successful enqueue.
//

static
CU_RESULT
STDAPICALLTYPE
RejectQueuedId(
    _In_ ULONG Count,
    _In_reads_(Count) PULONG Attributes,
    _In_reads_(Count) PVOID *Data,
    _In_ CU_DEVICE_POINTER Address
    )
{
    UNREFERENCED_PARAMETER(Count);
    UNREFERENCED_PARAMETER(Attributes);
    UNREFERENCED_PARAMETER(Data);
    UNREFERENCED_PARAMETER(Address);

    Transfer.Injected = FALSE;
    return CUDA_ERROR_INVALID_VALUE;
}

//
// Never pass the address of the already queued free to the driver.
//

static
CU_RESULT
CheckOutputSyncFree(
    _In_ CU_DEVICE_POINTER Address
    )
{
    CU_RESULT Status;

    if (Address == Transfer.Queued) {
        Transfer.Injected = FALSE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    Status = Transfer.Free(Address);
    if (Transfer.Drained && !Transfer.Device->PendingOutput &&
        CU_SUCCEEDED(Status)) {
        Transfer.CompletedFrees++;
    }
    return Status;
}

//
// Withhold completion until at least one free is queued. One case
// recovers with a final wait, another requires a fresh event.
//

static
CU_RESULT
STDAPICALLTYPE
CheckOutputFree(
    _In_ CU_DEVICE_POINTER Address,
    _In_ CU_STREAM Stream
    )
{
    CU_RESULT Status;

    if (Stream != Transfer.Stream || !Transfer.Refused ||
        Transfer.Device->PendingOutput != Transfer.Output ||
        !CheckOutputMapping(TRUE) || Address == Transfer.Queued) {
        Transfer.Injected = FALSE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    Status = Transfer.FreeAsync(Address, Stream);
    if (CU_SUCCEEDED(Status) && !Transfer.Queued) {
        Transfer.Queued = Address;
        if (Transfer.Action == FailOutputLateFence) {
            ULONG Index;
            PPH_CU_BUFFER Buffers = Transfer.Device->Buffers;

            for (Index = 0; Index < ARRAYSIZE(Transfer.Device->Buffers);
                 Index++) {
                if (Buffers[Index].Address &&
                    Buffers[Index].Address != Address &&
                    !Buffers[Index].Deferred) {
                    Transfer.ExpectedFrees++;
                }
            }
            Transfer.Device->Cu->MemFree = CheckOutputSyncFree;
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (Transfer.Action == FailOutputRecord) {
            Transfer.Device->PointerGetAttributes = RejectQueuedId;
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return Status;
}

static
CU_RESULT
FailStreamSync(
    _In_ CU_STREAM Stream
    )
{
    PPERFECT_HASH_TABLE Table = Transfer.Table;

    if (!Transfer.Injected && Transfer.Action == FailSync) {
        Transfer.Stream = Stream;
        Transfer.Injected = TRUE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (Transfer.Action == FailSync) {
        CU_RESULT Status = Transfer.Wait(Stream);

        Table->Context->Cu->StreamSynchronize = Transfer.Wait;
        Transfer.Drained = (CU_SUCCEEDED(Status) && Stream == Transfer.Stream);
        return Status;
    }
    if (Transfer.Action == FailStagedWait ||
        Transfer.Action == FailSubsetWait) {
        PPH_CU_HOST_ARRAYS Host = &Transfer.Device->PendingHost[0];
        CU_RESULT Status;
        ULONG Index;

        //
        // Deny completion until graph rundown has passed ownership
        // of the transfer buffer to the device.
        //

        if (Stream != Transfer.Stream) {
            Transfer.Injected = FALSE;
        }
        if (!Host->Allocator) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        for (Index = 0; Index < ARRAYSIZE(Host->Addresses); Index++) {
            if (Host->Addresses[Index] == Transfer.Output) {
                break;
            }
        }
        Status = Transfer.Wait(Stream);
        Transfer.Drained = (Host->Allocator == Transfer.Owner &&
                            Index < ARRAYSIZE(Host->Addresses) &&
                            CU_SUCCEEDED(Status));
        return Status;
    }
    if (++Transfer.Waits <= 2) {
        if (Stream != Transfer.Stream || Table->TableDataBaseAddress ||
            WasTableDataHeapAllocated(Table) || !CheckOutputMapping(TRUE)) {
            Transfer.Injected = FALSE;
        }
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (Transfer.Device->PendingOutput != Transfer.Output ||
        Stream != Transfer.Stream || !CheckOutputMapping(TRUE)) {
        Transfer.Injected = FALSE;
    }
    if (Transfer.UseEvent && (Transfer.Action != FailOutputFinalDrain ||
                              !Transfer.Queued)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    Table->Context->Cu->StreamSynchronize = Transfer.Wait;
    if (CU_FAILED(Transfer.Wait(Stream))) {
        Transfer.Injected = FALSE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (Transfer.Action == FailOutputQuery) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    Transfer.Drained = TRUE;
    return CUDA_SUCCESS;
}

static
CU_RESULT
FailSubsetUploadWait(
    _In_ CU_DEVICE_POINTER Destination,
    _In_reads_bytes_(Bytes) PVOID Source,
    _In_ SIZE_T Bytes,
    _In_opt_ CU_STREAM Stream
    )
{
    PPERFECT_HASH_CONTEXT Context = Transfer.Table->Context;
    PGRAPH Graph = Context->GpuGraphs ? Context->GpuGraphs[0] : NULL;
    PCU Cu = Context->Cu;
    CU_RESULT Status;

    Status = Transfer.Upload(Destination, Source, Bytes, Stream);
    if (CU_SUCCEEDED(Status) && Graph &&
        Destination == (CU_DEVICE_POINTER)Graph->EndpointSubsetEdges &&
        Source == Graph->EndpointLocalityScratch) {
        Transfer.Injected = TRUE;
        Transfer.Output = Source;
        Transfer.Owner = Graph->Allocator;
        Transfer.Device = Graph->CuSolveContext->DeviceContext;
        Transfer.Stream = Stream;
        Cu->MemcpyHtoDAsync = Transfer.Upload;
        Cu->StreamDestroy = CheckOutputRelease;
        Cu->StreamQuery = CheckOutputQuery;
        Cu->StreamSynchronize = FailStreamSync;
    }
    return Status;
}

static
CU_RESULT
FailWinnerCopy(
    _Out_writes_bytes_(Bytes) PVOID Destination,
    _In_ CU_DEVICE_POINTER Source,
    _In_ SIZE_T Bytes,
    _In_opt_ CU_STREAM Stream
    )
{
    CU_RESULT Status;
    PPERFECT_HASH_TABLE Table = Transfer.Table;
    PCU Cu = Table->Context->Cu;
    PGRAPH Graph = Table->Context->GpuGraphs[0];
    PTABLE_INFO_ON_DISK Info = Table->TableInfoOnDisk;

    if (Source != (CU_DEVICE_POINTER)Graph->CuDeviceAssigned) {
        return Transfer.Copy(Destination, Source, Bytes, Stream);
    }
    Cu->MemcpyDtoHAsync = Transfer.Copy;
    if (!Destination || Table->TableDataBaseAddress ||
        WasTableDataHeapAllocated(Table)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (Transfer.Action == FailStagedWait) {
        if (Destination != Graph->Assigned ||
            Bytes != Graph->Info->AssignedSizeInBytes) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        Transfer.Owner = Graph->Allocator;
    } else if (Graph->Assigned ||
               Bytes != Info->NumberOfTableElements.QuadPart *
                        Info->AssignedElementSizeInBytes) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (Transfer.Action == FailOutputCopy) {
        Transfer.Injected = TRUE;
        return CUDA_ERROR_INVALID_VALUE;
    }
    Status = Transfer.Copy(Destination, Source, Bytes, Stream);
    if (CU_SUCCEEDED(Status)) {
        Transfer.Output = Destination;
        Transfer.Device = Graph->CuSolveContext->DeviceContext;
        Transfer.Stream = Stream;
        Transfer.Waits = 0;
        Transfer.Queued = 0;
        if ((Transfer.Action == FailOutputLateFence ||
             Transfer.Action == FailOutputFinalDrain ||
             Transfer.Action == FailOutputRecord) &&
            Transfer.Device->MemoryPool) {
            Transfer.FreeAsync = Transfer.Device->FreeAsync;
            Transfer.Device->FreeAsync = CheckOutputFree;
        }
        Transfer.Injected = TRUE;
        Cu->StreamDestroy = CheckOutputRelease;
        if (Transfer.Action != FailOutputSync) {
            Cu->StreamQuery = CheckOutputQuery;
        }
        if (Transfer.UseEvent) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
            Cu->EventRecord = (PCU_EVENT_RECORD)CheckOutputRecord;
#ifdef _MSC_VER
#pragma warning(pop)
#endif
            Cu->EventSynchronize = CheckOutputFence;
            Cu->EventQuery = CheckOutputPoll;
        }
        Cu->StreamSynchronize = FailStreamSync;
    }
    return Status;
}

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
        { 0, 0, SolveNormally },
        { 0, 0, FailOutputCopy },
        { 0, 0, SolveNormally },
        { 0, 0, FailOutputSync },
        { 0, 0, SolveNormally },
        { 0, 0, FailOutputQuery },
        { 0, 0, SolveNormally },
        { 0, 0, FailOutputFence },
        { 0, 0, SolveNormally },
        { 0, 0, FailOutputLateFence },
        { 0, 0, SolveNormally },
        { 0, 0, FailOutputFinalDrain },
        { 0, 0, SolveNormally },
        { 0, 0, FailOutputRecord },
        { 0, 0, SolveNormally },
        { 0, 0, FailOutputEventSync },
        { 0, 0, CompareGraphs },
        { 0, 0, FailStagedWait },
        { 2, 0, CpuCollision },
        { 2, 0, CpuCycle },
        { 2, 0, ParanoidCycle },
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
        { 1, 0, SolveNormally },
        { 1, 0, OtherDevice },
        { 1, 0, SolveNormally },
        { 0, 0, ParanoidImpl1 },
        { 0, 0, CompareImpl2 },
        { 1, 0, ParanoidCheck },
        { 1, 0, ParanoidRejectWinner },
        { 1, 0, SolveNormally },
        { 1, 0, CompareGraphs },
        { 1, 0, ShortPeel },
        { 1, 0, CompareGraphs },
        { 1, 0, RejectWinner },
        { 1, 0, CompareWarp },
        { 1, 0, AcceptWarp },
        { 1, 0, CompareSelfLoop },
        { 1, 0, CompareGraphs },
        { 1, 0, RejectVertex },
        { 1, 0, CompareGraphs },
        { 1, 0, RejectWarp },
        { 1, 0, CompareGraphs },
        { 1, 0, WrongHashStatus },
        { 1, 0, SolveNormally },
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
        { 1, 3, SolveNormally },
        { 1, 3, FailSubsetWait },
        { 1, 0, SolveNormally },
    };
    ULONG Values[] = { 0, 1, 2 };
    ULONG Cycle[] = { 0, 1, 2, 3, 4 };
    ULONG Seeds[] = { 0x80000001u, 0x08000001u, 0x00200200u };
    PGRAPH_ASSIGN Assign;
    PGRAPH_VERIFY Verify;
    PCU Cu = NULL;
    PULONG Input;
    BOOLEAN InjectPeel;
    BOOLEAN OutputWait;
    BOOLEAN LegacyImpl;
    ULONG CollidingSeeds[] = { 1, 1, 0 };
    ULONG Ordinal = Online->CuDeviceOrdinal;
    ULONG GraphIndex;
    BOOLEAN Debug = IsPerfectHashCudaDebugEnabled();
    BOOLEAN Oracle;
    BOOLEAN InjectCycle;
    PGRAPH Graph;
    CALLER_STACK Caller = { 0 };
    ULONG Threads[] = { 128, 256 };
    ULONG GpuWorkers;
    BOOLEAN InjectHash;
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
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[8] = { 0 };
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

    //
    // Omit the RNG parameters after an earlier caller chose System and
    // set a position. The next solve should start at the default stream.
    //

    Context->RngId = PerfectHashRngSystemId;
    Context->RngSubsequence = 1;
    Context->RngOffset = 4;
    Create.NumberOfElements = 1;
    Result = PerfectHashContextInitializeRng(Context, &Flags, &Create);
    Create.NumberOfElements = 4;
    if (Result != S_OK) {
        goto End;
    }
    if (Context->RngId != RNG_DEFAULT_ID ||
        Context->RngSubsequence || Context->RngOffset) {
        Result = E_UNEXPECTED;
        goto End;
    }
    Result = PerfectHashContextInitializeLowMemoryMonitor(Context, FALSE);
    if (Result != S_OK) {
        goto End;
    }
    Result = StartCallerStack(Context, &Caller, (LONG)Ordinal);
    if (FAILED(Result)) {
        goto End;
    }
    OriginalCreateInstance = Context->Vtbl->CreateInstance;
    for (Index = 0; Index < ARRAYSIZE(Cases); Index++) {
        Action = Cases[Index].Action;
        if ((Mixed && (!Cases[Index].CoverageKeys ||
                       Action == FailSubsetWait)) ||
            (!Mixed && (Action == TwoGpuWorkers || Action == OneGpuWorker))) {
            continue;
        }
        Transfer.UseEvent = (Action == FailOutputFence ||
                             Action == FailOutputRecord ||
                             Action == FailOutputFinalDrain ||
                             Action == FailOutputLateFence ||
                             Action == FailOutputEventSync);
        OutputWait = (Action == FailOutputSync || Action == FailOutputQuery ||
                      Action == FailStagedWait || Action == FailSubsetWait ||
                      Transfer.UseEvent);
        if (Debug && (Action == FailOutputCopy || OutputWait)) {
            continue;
        }
        if (Action == OtherDevice && Caller.OtherDevice < 0) {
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
        Params[2].AsValueArray.Values =
            (Action == WarpCollision || Action == CompareWarp ||
             Action == AcceptWarp ?
             CollidingSeeds : Seeds);
        FailSpareLoad = (Action == FailLoad);
        Hash = (Action == ChangeHash ?
                PerfectHashHashMulshrolate2RXFunctionId :
                PerfectHashHashMultiplyShiftRXFunctionId);
        Flags.Quiet = (Action != ToggleQuiet);
        Flags.SkipGraphVerification = (Action == SkipCheck);
        LegacyImpl = (Action == ParanoidImpl1 || Action == CompareImpl2);
        Flags.SkipMemoryCoverageInFirstGraphWinsMode = LegacyImpl;
        Flags.HashAllKeysFirst = (Action != CompareImpl2);
        Flags.Paranoid = (Action == ParanoidCheck || Action == ParanoidCycle ||
                          Action == ParanoidRejectWinner ||
                          Action == ParanoidImpl1);
        InjectPeel = (Action == RejectWinner || Action == ShortPeel ||
                      Action == ParanoidRejectWinner);
        InjectCycle = (Action == CpuCycle || Action == ParanoidCycle);
        InjectComparison = (Action == CpuCollision || InjectCycle ||
                            Action == InvalidGpuOrder);
        Flags.CompareGpuAndCpuGraphs = (
            Action == CompareGraphs || Action == CompareImpl2 ||
            Action == FailStagedWait ||
            ((InjectComparison || InjectPeel) && !Flags.Paranoid)
        );
        if (Action == InvalidGpuOrder) {
            OperationCalls = 0;
            OperationError = PH_E_INVARIANT_CHECK_FAILED;
        } else if (InjectComparison) {
            OperationError = (InjectCycle ?
                              PH_E_GRAPH_CYCLIC_FAILURE :
                              PH_E_GRAPH_VERTEX_COLLISION_FAILURE);
        }
        Flags.FindBestGraph = (Cases[Index].CoverageKeys != 0);
        Count = (Flags.FindBestGraph ? Cases[Index].CoverageKeys :
                                      ARRAYSIZE(Values));
        InjectHash = (Action == RejectVertex || Action == RejectWarp ||
                      Action == WrongHashStatus || Action == AcceptWarp);
        Flags.UseFastRange = (!LegacyImpl && Action != CompareSelfLoop);
        Flags.UseBipartiteGraph = Flags.UseFastRange;
        if (InjectHash || Action == CompareWarp || Action == CompareSelfLoop) {
            Flags.CompareGpuAndCpuGraphs = TRUE;
        }
        Input = Values;
        if (LegacyImpl || Action == CompareSelfLoop) {
            static ULONG ClassicSeeds[] = { 0x80000001u, 0xc0000001u, 0 };
            static ULONG Loops[] = { 0x80000001u, 0x80000001u, 0 };

            Params[2].AsValueArray.Values = (LegacyImpl ? ClassicSeeds : Loops);
            Input = &Values[1];
            Count = 2;
        } else if (Action == ShortPeel) {
            Input = Cycle;
            Count = ARRAYSIZE(Cycle);
        }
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
                   Action == OtherDevice ? (ULONG)Caller.OtherDevice :
                   Online->CuDeviceOrdinal);
        Create.NumberOfElements = (Flags.FindBestGraph ? 7 :
                                   Cases[Index].Budget ? 5 : 4);
        if (Action == FailSubsetWait) {
            Create.NumberOfElements = 8;
            Params[6].AsBestCoverageType =
                BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId;
            Params[7].Id = TableCreateParameterKeysSubsetId;
            Params[7].AsKeysSubset.Values = Values;
            Params[7].AsKeysSubset.NumberOfValues = ARRAYSIZE(Values);
            Params[7].AsKeysSubset.ValueSizeInBytes = sizeof(ULONG);
        } else if (LegacyImpl) {
            Create.NumberOfElements = 5;
            Params[4].Id = TableCreateParameterGraphImplId;
            Params[4].AsULong = (Action == ParanoidImpl1 ? 1 : 2);
        } else if (Action == InvalidLaunch) {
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
                                              Count, Input);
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
        if (InjectHash || InjectPeel) {
            if (!Context->Cu) {
                Result = E_UNEXPECTED;
                goto End;
            }
            OperationCalls = 0;
            OperationError = PH_E_INVARIANT_CHECK_FAILED;
            Cu = Context->Cu;
            Cu->Vtbl->AddRef(Cu);
            if (InjectHash) {
                ExpectedHashResult =
                    (Action == AcceptWarp ?
                     PH_E_GRAPH_GPU_WARP_VERTEX_COLLISION_FAILURE : S_OK);
                HashResult = (Action == RejectVertex ?
                              PH_E_GRAPH_VERTEX_COLLISION_FAILURE :
                              Action == RejectWarp ?
                              PH_E_GRAPH_GPU_WARP_VERTEX_COLLISION_FAILURE :
                              S_OK);
                OriginalAddKeys = Cu->AddKeys;
                Cu->AddKeys = ReportWrongHashResult;
            } else {
                OriginalPeel = Cu->IsAcyclic;
                Cu->IsAcyclic = (Action == ShortPeel ? ReportShortPeel :
                                                       ReportFalseCycle);
            }
        } else if (Action == FailWorker) {
            OperationError = PH_E_CUDA_ERROR;
            GraphCuInterface.Assign = FailGraphOperation;
        } else if (Action == FailVerify) {
            OperationError = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            GraphCuInterface.Verify = FailGraphOperation;
        } else if (Action == FailSync || Action == FailOutputCopy ||
                   OutputWait) {
            if (!Context->Cu) {
                Result = E_UNEXPECTED;
                goto End;
            }
            OperationError = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            Cu = Context->Cu;
            Cu->Vtbl->AddRef(Cu);
            Transfer.Table = Table;
            Transfer.Action = Action;
            Transfer.Injected = FALSE;
            Transfer.Drained = FALSE;
            Transfer.Released = FALSE;
            Transfer.Wait = Cu->StreamSynchronize;
            Transfer.Query = Cu->StreamQuery;
            Transfer.Destroy = Cu->StreamDestroy;
            Transfer.Event = NULL;
            Transfer.Refused = 0;
            Transfer.Record = Cu->EventRecord;
            Transfer.Fence = Cu->EventSynchronize;
            Transfer.Poll = Cu->EventQuery;
            Transfer.Copy = Cu->MemcpyDtoHAsync;
            Transfer.Upload = Cu->MemcpyHtoDAsync;
            Transfer.Free = Cu->MemFree;
            Transfer.ExpectedFrees = 0;
            Transfer.CompletedFrees = 0;
            if (Action == FailSync) {
#ifdef PH_WINDOWS
                // Force shutdown to stop the console loop without input.
                Context->InputHandle = NULL;
#endif
                Context->Cu->StreamSynchronize = FailStreamSync;
            } else if (Action == FailSubsetWait) {
                Cu->MemcpyHtoDAsync = FailSubsetUploadWait;
            } else {
                Context->Cu->MemcpyDtoHAsync = FailWinnerCopy;
            }
        }

        //
        // Changing only the output policy must reuse the previous pair.
        // Fail a new spare allocation so any rebuild fails the test.
        //

        if (Action == ToggleQuiet &&
            CU_FAILED(Caller.Cu->CtxPushCurrent(Caller.Primary))) {
            Result = E_UNEXPECTED;
            goto End;
        }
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
        if (InjectHash) {
            Cu->AddKeys = OriginalAddKeys;
            RELEASE(Cu);
        } else if (InjectPeel) {
            Cu->IsAcyclic = OriginalPeel;
            RELEASE(Cu);
        }
        if (Action == ToggleQuiet) {
            PCU_CONTEXT Top;

            //
            // The primary was already current on entry. The next stack
            // check must still find the private frame directly below it.
            //

            if (CU_FAILED(Caller.Cu->CtxPopCurrent(&Top)) ||
                Top != Caller.Primary) {
                Result = E_UNEXPECTED;
                goto End;
            }
        }
        if (Transfer.Table) {
            Cu->StreamSynchronize = Transfer.Wait;
            Cu->StreamQuery = Transfer.Query;
            Cu->StreamDestroy = Transfer.Destroy;
            Cu->EventRecord = Transfer.Record;
            Cu->EventSynchronize = Transfer.Fence;
            Cu->EventQuery = Transfer.Poll;
            Cu->MemcpyDtoHAsync = Transfer.Copy;
            Cu->MemcpyHtoDAsync = Transfer.Upload;
            Cu->MemFree = Transfer.Free;
            RELEASE(Cu);
            Transfer.Table = NULL;
            if (!Transfer.Injected ||
                (Action == FailSync && !Transfer.Drained) ||
                (OutputWait && (!Transfer.Drained || !Transfer.Released)) ||
                Table->TableDataBaseAddress ||
                WasTableDataHeapAllocated(Table)) {
                Result = E_UNEXPECTED;
                goto End;
            }
        }
        for (KeyIndex = 0; Result == S_OK && KeyIndex < Count; KeyIndex++) {
            Result = Table->Vtbl->Index(Table, Input[KeyIndex], &Actual);
            if (Result == S_OK && Actual != KeyIndex) {
                Result = PH_E_TABLE_VERIFICATION_FAILED;
            }
        }
        if (Index == 0 && Result == S_OK) {
            Result = CheckFailedKeyCopy(Context, Keys);
        }
        RELEASE(Table);
        RELEASE(Keys);
        if (Context->AlgorithmContext || Context->GraphInfoOnDisk ||
            FAILED(CheckCallerStack(&Caller,
                                    Result == S_OK ? Context : NULL,
                                    (LONG)Ordinal,
                                    GpuWorkers))) {
            Result = E_UNEXPECTED;
            goto End;
        }
        if (InjectComparison) {
            if (Result != PH_E_INVARIANT_CHECK_FAILED ||
                Context->Attempts != 1 ||
                Context->CyclicGraphFailures != 0 ||
                Context->GpuAndCpuIsAcyclicSuccess != 0 ||
                (Action == InvalidGpuOrder &&
                 (OperationCalls != 1 ||
                  Context->GpuAndCpuAddKeysSuccess != 1)) ||
                Context->GpuAddKeysSuccessButCpuAddKeysFailures !=
                    (Action == CpuCollision) ||
                Context->GpuIsAcyclicButCpuIsCyclicFailures != InjectCycle) {
                Result = E_UNEXPECTED;
                goto End;
            }
            continue;
        }
        if (Action == FailSync && !StopSolving(Context)) {
            Result = E_UNEXPECTED;
            goto End;
        }
        if (InjectHash || InjectPeel || Action == FailWorker ||
            Action == FailVerify || Action == FailSync ||
            Action == FailOutputCopy || OutputWait) {
            HRESULT Failure = (Action == FailVerify ?
                               PH_E_TABLE_VERIFICATION_FAILED :
                               OperationError);

            if (((InjectHash || InjectPeel) && OperationCalls != 1) ||
                (InjectHash && (Context->VertexCollisionFailures ||
                                Context->WarpVertexCollisionFailures ||
                                Context->CyclicGraphFailures)) ||
                Result != Failure || Context->Cu ||
                Context->CuSolveContexts || Context->CuRuntimeContext) {
                Result = E_UNEXPECTED;
                goto End;
            }
            continue;
        }
        if (Action == WarpCollision || Action == CompareWarp ||
            Action == CompareSelfLoop) {
            if (Result != PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION ||
                Context->WarpVertexCollisionFailures !=
                    (Action != CompareSelfLoop) ||
                Context->VertexCollisionFailures !=
                    (Action == CompareSelfLoop)) {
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
        //
        // Skipping coverage must still reset and run the Classic CPU graph.
        //
        if (LegacyImpl && (Context->GpuAndCpuAddKeysSuccess != 1 ||
                           Context->GpuAndCpuIsAcyclicSuccess != 1)) {
            Result = E_UNEXPECTED;
            goto End;
        }
        Oracle = (Debug || LegacyImpl || Action == ParanoidCheck ||
                  Action == CompareGraphs);
        for (GraphIndex = 0; GraphIndex < Context->NumberOfGpuGraphs;
             GraphIndex++) {
            Graph = Context->GpuGraphs[GraphIndex];
            if (!Graph || IsCudaDebugGraph(Graph) != Debug ||
                (Graph->CpuGraph != NULL) != Oracle) {
                Result = E_UNEXPECTED;
                goto End;
            }
            if (LegacyImpl &&
                (Graph->CpuGraph->Impl != Params[4].AsULong ||
                 (Graph->CpuGraph->VertexPairs != NULL) !=
                     (Action == ParanoidImpl1))) {
                Result = E_UNEXPECTED;
                goto End;
            }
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
    if (FAILED(StopCallerStack(&Caller))) {
        Result = E_UNEXPECTED;
    }
    if (Result != S_OK) {
        fprintf(stderr, "Solver reuse case %u failed: 0x%08x\n",
                (unsigned)Index, (unsigned)Result);
        return 1;
    }
    return 0;
}

//
// Exercise ownership across failed releases without requiring a NUMA
// host or a partition-capable GPU. Refuse each operation on its first
// call, then let the next drain complete it.
//

static
CU_RESULT
CompleteLocalityStream(
    _In_ CU_STREAM Stream
    )
{
    UNREFERENCED_PARAMETER(Stream);
    return CUDA_SUCCESS;
}

static
CU_RESULT
RetryLocalityUnregister(
    _In_ PVOID Address
    )
{
    PULONG Calls = (PULONG)Address;

    return ++(*Calls) == 1 ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}

static
VOID
ReleaseLocalityHost(
    _In_ PVOID Address,
    _In_ ULONGLONG Bytes
    )
{
    PULONG Calls = (PULONG)Address;

    *Calls = (*Calls == 2 && Bytes == sizeof(*Calls)) ? 3 : 0;
}

static
HRESULT
RetryLocalityMapping(
    _Inout_ PPH_CU_LARGE_ALLOCATION Mapping
    )
{
    static ULONG Calls;

    if (++Calls == 1) {
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }
    ZeroInline(Mapping, sizeof(*Mapping));
    return S_OK;
}

static
BOOLEAN
CheckLocalityCleanup(
    VOID
    )
{
    CU Cu = { 0 };
    PH_CU_DEVICE_CONTEXT Device = { 0 };
    PH_CU_LOCALITY_INTERFACE Api = { 0 };
    BOOLEAN Drained = FALSE;
    ULONG Calls = 0;

    Cu.StreamSynchronize = CompleteLocalityStream;
    Cu.MemHostUnregister = RetryLocalityUnregister;
    Api.FreeHost = ReleaseLocalityHost;
    Api.LargeFree = RetryLocalityMapping;
    Device.Cu = &Cu;
    Device.Locality = &Api;
    Device.StagedKeys = &Calls;
    Device.StagedBytes = sizeof(Calls);
    Device.KeysRegistered = TRUE;
    if (DrainChm02RundownStream(&Device, &Drained) != CUDA_ERROR_INVALID_VALUE ||
        !Drained || !Device.RundownFailed || !Device.KeysRegistered ||
        Device.StagedKeys != &Calls || Device.StagedBytes != sizeof(Calls) ||
        Calls != 1 || CU_FAILED(DrainChm02RundownStream(&Device, NULL)) ||
        Device.StagedKeys || Device.StagedBytes || Device.KeysRegistered ||
        Calls != 3) {
        return FALSE;
    }

    Device.RundownFailed = FALSE;
    Device.Buffers[0].Address = 1;
    Device.Mappings[0].Address = 1;
    return (CU_FAILED(FreeChm02Buffer(&Device, 1)) && Device.RundownFailed &&
            Device.Buffers[0].Address == 1 && Device.Mappings[0].Address == 1 &&
            CU_SUCCEEDED(FreeChm02Buffer(&Device, 1)) &&
            !Device.Buffers[0].Address && !Device.Mappings[0].Address);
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
    BOOLEAN PendingError = (Argc == 2 &&
                            strcmp(Argv[1], "--caller-error") == 0);

    if (!Budget && !PendingError && Argc != 1) {
        return 1;
    }
    if (Budget && GetMaximumProcessorCount(ALL_PROCESSOR_GROUPS) < 2) {
        fprintf(stderr, "Budget test requires two host processors.\n");
        return 77;
    }

    if (!CheckLocalityCleanup()) {
        fprintf(stderr, "Locality cleanup lost ownership.\n");
        return 1;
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

    if (PendingError) {
        ExitCode = CheckAssignmentFailures(Online, TRUE);
        PhOnlineJitClose(Online);
        return ExitCode;
    }

    if (Budget) {
        ExitCode = CheckBudget(Online, 0x80000001u, 0xc0000001u, FALSE, TRUE);
        if (ExitCode == 0) {
            ExitCode = CheckBudget(Online, 0x80000001u, 0xc0000001u, FALSE, FALSE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckBudget(Online, 0x08000001u, 0x08000003u, TRUE, FALSE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckBudget(Online, 0x02000001u, 0x02000003u, TRUE, FALSE);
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
            ExitCode = CheckMixedCpuLoadFailure(Online);
        }
        if (ExitCode == 0) {
            ExitCode = CheckMixedGpuOutOfMemory(
                Online, TableCreateParameterMinAttemptsId
            );
        }
        if (ExitCode == 0) {
            ExitCode = CheckMixedGpuOutOfMemory(
                Online, TableCreateParameterBestCoverageAttemptsId
            );
        }
        if (ExitCode == 0) {
            ExitCode = CheckMixedGpuOutOfMemory(
                Online, TableCreateParameterMaxSolveAttemptsId
            );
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
        if (ExitCode == 0) {
            ExitCode = CheckSeedOrder(Online, TRUE);
        }
    } else {
        ExitCode = CheckAssignmentFailures(Online, FALSE);
        if (ExitCode == 0) {
            ExitCode = CheckBatchHashes(Online, FALSE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckBatchHashes(Online, TRUE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckSeedOrder(Online, FALSE);
        }
        if (ExitCode == 0) {
            ExitCode = CheckSparsePow2(Online);
        }
        if (ExitCode == 0) {
            ExitCode = CheckWideBatch(Online);
        }
        if (ExitCode == 0) {
            ExitCode = CheckRetainedWinner(Online);
        }
    }
    if (ExitCode == 0) {
        ExitCode = CheckSolverReuse(Online, Budget);
    }

    PhOnlineJitClose(Online);
    return ExitCode;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

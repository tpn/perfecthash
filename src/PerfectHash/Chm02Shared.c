/*++

Copyright (c) 2020-2024 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Chm02Shared.c

Abstract:

    Logic shared between the PH_WINDOWS and PH_COMPAT Chm02 implementations.

--*/

#include "stdafx.h"
#include "Chm01.h"
#include "Chm02Private.h"

#ifndef PH_WINDOWS
#include <dlfcn.h>
#endif

#ifdef PH_LINUX
#include <errno.h>
#include <sys/mman.h>
#endif

//
// The ordered worker has drained every submitted stream. Release scratch
// before switching to scalar attempts or reporting completion so neither
// the scalar solver nor an idle pool retains batch allocations. On failure,
// pool rundown drains and frees any remaining buffers.
//

_Use_decl_annotations_
HRESULT
ReleaseChm02Batch(
    PPH_CU_RUNTIME_CONTEXT Runtime
    )
{
    ULONG Index;
    PCU Cu = Runtime->Cu;
    CU_RESULT CuResult;
    PPH_CU_CALLER_FRAME Caller = &Runtime->BatchCaller;
    PPH_CU_DEVICE_CONTEXT Device;

    for (Index = 0; Index < Runtime->DeviceCount; Index++) {
        Device = Runtime->BatchDevices[Index];
        if (!Device->BatchScratch) {
            continue;
        }

        CuResult = PushChm02Context(Device, Caller);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(CtxPushCurrent, CuResult);
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }

        CuResult = ReleaseChm02BatchScratch(Device);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(MemFree, CuResult);
        }
        if (FAILED(PopChm02Context(Device, Caller)) || CU_FAILED(CuResult)) {
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    }

    return S_OK;
}

//
// An initial allocation failure can transfer work to another worker.
// A later failure is fatal as assignment may have claimed the winner.
// Cancellation and seed exhaustion have their own termination paths.
// Do not let these nonfatal results hide a failed context pop.
//

static
BOOLEAN
IsChm02WorkerError(
    _In_ PGRAPH Graph,
    _In_ HRESULT Result
    )
{
    return (BOOLEAN)(FAILED(Result) &&
                     Result != PH_E_NO_MORE_SEEDS &&
                     Result != PH_E_CTRL_C_PRESSED &&
                     (Result != E_OUTOFMEMORY || IsGraphInfoLoaded(Graph)));
}

//
// The worker thread may be reused before pool teardown. Allow one
// more observation if identity is unavailable at worker exit, while
// we still own the stack. A failed pop may already have taken effect.
//

static
BOOLEAN
RestoreChm02WorkerFrame(
    _Inout_ PPH_CU_CALLER_FRAME Caller
    )
{
    ULONG Attempt;

    for (Attempt = 0; Attempt < 2; Attempt++) {
        if (RestoreChm02CallerContext(Caller)) {
            return TRUE;
        }
    }
    PH_ERROR(RestoreChm02WorkerFrame, PH_E_CUDA_DRIVER_API_CALL_FAILED);
    return FALSE;
}

//
// Keep the worker's primary current until its solving loop exits.
// Preserve the solving error if the matching pop also fails.
//

static
HRESULT
EnterChm02SolvingLoop(
    _Inout_ PGRAPH Graph
    )
{
    PCU Cu;
    HRESULT Result;
    CU_RESULT CuResult;
    PH_CU_CALLER_FRAME Worker = { 0 };
    PPH_CU_RUNTIME_CONTEXT Runtime = Graph->Context->CuRuntimeContext;
    PPH_CU_DEVICE_CONTEXT DeviceContext;

    if (!IsCuGraph(Graph)) {
        return Graph->Vtbl->EnterSolvingLoop(Graph);
    }

    DeviceContext = Graph->CuSolveContext->DeviceContext;
    Cu = DeviceContext->Cu;
    CuResult = PushChm02Context(DeviceContext, &Worker);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(EnterChm02SolvingLoop_CtxPushCurrent, CuResult);
        RestoreChm02WorkerFrame(&Worker);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    Result = Graph->Vtbl->EnterSolvingLoop(Graph);

    //
    // Restore any frame left by a batch operation inside the loop
    // before popping the worker's own context. SolveChm02Graph
    // releases any remaining scratch after this pop.
    //

    if (Runtime->Ordered && !RestoreChm02WorkerFrame(&Runtime->BatchCaller)) {
        return (IsChm02WorkerError(Graph, Result) ?
                Result : PH_E_CUDA_DRIVER_API_CALL_FAILED);
    }
    //
    // No more draws will use this workspace. Release it with the
    // primary still current, before an idle pool can stage new keys.
    // On failure leave the state for rundown, as for a failed solve.
    //

    if (DeviceContext->Retry.State && Runtime->ReleaseLink64 &&
        !IsChm02WorkerError(Graph, Result)) {
        HRESULT Release = Runtime->ReleaseLink64(&DeviceContext->Retry);

        if (FAILED(Release)) {
            Result = Release;
        }
    }
    if (FAILED(PopChm02Context(DeviceContext, &Worker))) {
        RestoreChm02WorkerFrame(&Worker);
        if (!IsChm02WorkerError(Graph, Result)) {
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    }

    return Result;
}

//
// Always restore the caller's CUDA context, including when synchronization
// reports an earlier asynchronous failure.
//

_Use_decl_annotations_
HRESULT
SynchronizeChm02Stream(
    PPH_CU_DEVICE_CONTEXT DeviceContext,
    CU_STREAM Stream
    )
{
    CU_RESULT CuResult;
    HRESULT Result = S_OK;
    PCU Cu = DeviceContext->Cu;

    CuResult = PushChm02CallerContext(DeviceContext);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(CtxPushCurrent, CuResult);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    if (Stream == DeviceContext->Stream) {
        CuResult = DrainChm02RundownStream(DeviceContext, NULL);
    } else {
        CuResult = Cu->StreamSynchronize(Stream);
    }
    if (CU_FAILED(CuResult)) {
        CU_ERROR(StreamSynchronize, CuResult);
        Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    if (FAILED(PopChm02CallerContext(DeviceContext))) {
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    return Result;
}

static
HRESULT
WaitForChm02WinnerStream(
    _In_ PGRAPH Graph,
    _Out_writes_bytes_opt_(SizeInBytes) PVOID Output,
    _In_ SIZE_T SizeInBytes,
    _Out_ PBOOLEAN CopyPending
    )
{
    PCU Cu;
    CU_RESULT CuResult;
    HRESULT Result = S_OK;
    HRESULT PopResult;
    PPH_CU_SOLVE_CONTEXT SolveContext;
    PPH_CU_DEVICE_CONTEXT DeviceContext;

    *CopyPending = FALSE;
    SolveContext = Graph->CuSolveContext;
    DeviceContext = SolveContext->DeviceContext;
    Cu = DeviceContext->Cu;
    CuResult = PushChm02CallerContext(DeviceContext);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(WaitForChm02WinnerStream_CtxPushCurrent, CuResult);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    //
    // The device scratch may include cache-line padding. A direct copy
    // must stop at the logical table length. A create-only NoFileIo solve
    // has no reader of Assigned, but must still report stream errors.
    //

    if (!Graph->Assigned) {
        if (Output) {
            *CopyPending = TRUE;
            CuResult = Cu->MemcpyDtoHAsync(
                Output,
                (CU_DEVICE_POINTER)Graph->CuDeviceAssigned,
                SizeInBytes,
                SolveContext->Stream
            );
            if (CU_FAILED(CuResult)) {
                CU_ERROR(WaitForChm02WinnerStream_MemcpyDtoHAsync, CuResult);
                Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            }
        }
        if (SUCCEEDED(Result)) {
            CuResult = Cu->StreamSynchronize(SolveContext->Stream);
            if (CU_FAILED(CuResult)) {
                CU_ERROR(WaitForChm02WinnerStream_StreamSynchronize, CuResult);
                Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            } else {
                *CopyPending = FALSE;
            }
        }
    } else {
        Result = GraphCuCopyAssigned(Graph);
    }

    if (SUCCEEDED(Result) && USES_CU_COVERAGE(Graph)) {
        Result = Cu->AssignedCoverage(Graph, CuCoverageCopy);
    }

    //
    // Only the final winner needs an unranked DTLB replay. Preserve
    // that result in its saved best-graph record as well as the table.
    //

    if (SUCCEEDED(Result) && Graph->Info->EndpointLocalityScratchSizeInBytes &&
        CU_ENDPOINT_HOST(Graph)->NeedsDtlb) {
        LONG Count = Graph->Context->NewBestGraphCount;
        PBEST_GRAPH_INFO Winner = Count > 0 && Count <= MAX_BEST_GRAPH_INFO ?
            &Graph->Context->BestGraphInfo[Count - 1] : NULL;
        ULONGLONG Misses;

        Result = Cu->AssignedCoverage(Graph, CuCoverageFinishDtlb);
        if (SUCCEEDED(Result)) {
            Misses = CU_ENDPOINT_HOST(Graph)->Summary.Misses;
            if (IsUsingAssigned16(Graph)) {
                Graph->Assigned16MemoryCoverage.SimulatedDtlbMisses = Misses;
                if (Winner) {
                    Winner->Coverage16.SimulatedDtlbMisses = Misses;
                }
            } else {
                Graph->AssignedMemoryCoverage.SimulatedDtlbMisses = Misses;
                if (Winner) {
                    Winner->Coverage.SimulatedDtlbMisses = Misses;
                }
            }
        }
    }

    //
    // Even a failed submit can leave a transfer in flight. If recovery
    // fails too, keep the unpublished mapping through pool rundown.
    //

    if (FAILED(Result)) {
        CuResult = Cu->StreamSynchronize(SolveContext->Stream);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(WaitForChm02WinnerStream_Drain, CuResult);
        } else {
            *CopyPending = FALSE;
        }
    }

    PopResult = PopChm02CallerContext(DeviceContext);
    if (SUCCEEDED(Result) && FAILED(PopResult)) {
        Result = PopResult;
    }

    if (SUCCEEDED(Result) && IsPerfectHashCudaDebugEnabled()) {
        fprintf(stderr, "[Chm02] Winning CUDA stream synchronized.\n");
    }
    return Result;
}

//
// Retain only the selected NoFileIo output.  On a matching-width GPU
// solve with no host readers, copy directly into its final allocation.
// Publish the allocation after transfer, synchronization, coverage and
// context restoration succeed.  The table owns any later rollback.
//

_Use_decl_annotations_
HRESULT
MaterializeChm02Winner(
    PGRAPH Graph
    )
{
    PRTL Rtl;
    ULONG Index;
    ULONG ElementSize;
    ULONG SourceSize;
    HRESULT Result;
    PVOID Output = NULL;
    SIZE_T SizeInBytes = 0;
    BOOLEAN LargePages = FALSE;
    BOOLEAN Retain;
    BOOLEAN CopyPending;
    PPERFECT_HASH_TABLE Table = Graph->Context->Table;
    PTABLE_INFO_ON_DISK Info = Table->TableInfoOnDisk;

    Rtl = Table->Rtl;
    Retain = (NoFileIo(Table) && !IsTableCreateOnly(Table));
    if (IsCuGraph(Graph)) {
        if (Chm02NeedsHostAssigned(Graph) != (Graph->Assigned != NULL)) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
    } else {
        if (Retain && !Graph->Assigned) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        //
        // A CPU worker in a mixed pool defers the unranked page metrics
        // until selection, just as in a standalone Chm01 search.
        //

        GraphCompleteEndpointPageCoverage(Graph);
    }

    if (Retain) {
        ElementSize = (Table->State.UsingAssigned16 ?
                       sizeof(USHORT) : sizeof(ULONG));
        SourceSize = (IsUsingAssigned16(Graph) ?
                      sizeof(USHORT) : sizeof(ULONG));
        if (Table->TableDataBaseAddress || !Graph->NumberOfVertices ||
            Info->NumberOfTableElements.QuadPart != Graph->NumberOfVertices ||
            Info->AssignedElementSizeInBytes != ElementSize ||
            SourceSize < ElementSize ||
            Graph->NumberOfVertices > SIZE_MAX / SourceSize ||
            Graph->NumberOfVertices >
                Graph->Info->AssignedSizeInBytes / SourceSize) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        SizeInBytes = (SIZE_T)Graph->NumberOfVertices * ElementSize;
        LargePages = (Table->TableCreateFlags.TryLargePagesForTableData != 0);
        Output = Rtl->Vtbl->TryLargePageVirtualAlloc(
            Rtl,
            NULL,
            SizeInBytes,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
            &LargePages
        );
        if (!Output) {
            return E_OUTOFMEMORY;
        }

#if defined(PH_LINUX) && defined(MADV_HUGEPAGE)
        //
        // Advise only a fresh, entire anonymous mapping dedicated to the
        // retained table.  Avoid explicit hugetlb and allocator storage.
        // The kernel may decline the hint without changing ownership.
        //

        if (!LargePages && !Graph->Assigned && SizeInBytes >= (32u << 20)) {
            const int SavedErrno = errno;

            (void)madvise(Output, SizeInBytes, MADV_HUGEPAGE);
            errno = SavedErrno;
        }
#endif
    }

    if (IsCuGraph(Graph)) {
        PPH_CU_DEVICE_CONTEXT Device = Graph->CuSolveContext->DeviceContext;

        //
        // Place the fresh output before its first CPU or DMA write.
        // Large-page mappings already have a fixed placement.
        //

        if (Output && !LargePages && Device->Locality) {
            Device->Locality->PlaceHost(&Device->LocalityInfo,
                                         Output,
                                         SizeInBytes);
        }
        Result = WaitForChm02WinnerStream(Graph, Output, SizeInBytes,
                                          &CopyPending);
        if (FAILED(Result)) {
            SIZE_T ReleaseSize = (
                LargePages ? ALIGN_UP(SizeInBytes, GetLargePageMinimum()) :
                             SizeInBytes
            );

            if (CopyPending) {
                ASSERT(!Device->PendingOutput);
                Device->PendingOutput = Output;
                Device->PendingOutputSize = ReleaseSize;
            } else if (Output && !VirtualFree(Output,
                                              VFS(ReleaseSize),
                                              MEM_RELEASE)) {
                SYS_ERROR(VirtualFree);
                PH_RAISE(E_UNEXPECTED);
            }
            return Result;
        }
    }

    if (Retain) {
        if (Table->State.UsingAssigned16 && !IsUsingAssigned16(Graph)) {
            PUSHORT Dest16 = (PUSHORT)Output;

            for (Index = 0; Index < Graph->NumberOfVertices; Index++) {
                Dest16[Index] = (USHORT)Graph->Assigned[Index];
            }
        } else if (Graph->Assigned) {
            CopyMemory(Output, Graph->Assigned, SizeInBytes);
        }

        Table->TableDataBaseAddress = Output;
        Table->TableDataSizeInBytes = SizeInBytes;
        Table->State.TableDataWasHeapAllocated = TRUE;
        Table->Flags.TableDataUsesLargePages = LargePages;
    }

    return S_OK;
}

//
// A failed rebuild must leave the context ready to initialize a new pool.
// Release graphs before dropping the primary context references.
//

static
HRESULT
ReleaseChm02Pool(
    _Inout_ PPERFECT_HASH_CONTEXT Context
    )
{
    HRESULT Result;
    PALLOCATOR Allocator = Context->Allocator;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;

    //
    // Resolve any outstanding caller frame before graph teardown can
    // take a new snapshot. This path runs on the solve thread only.
    //

    if (Runtime) {
        RestoreChm02CallerContext(&Runtime->Caller);
    }

    ReleaseChm02Graphs(Context);
    Result = DestroyCuRuntimeContext(&Context->CuRuntimeContext);
    Allocator->Vtbl->FreePointer(Allocator, PPV(&Context->CuSolveContexts));
    RELEASE(Context->Cu);
    return Result;
}

//
// Split only a group of independent workers on the same primary. Wait
// until its last record is initialized before transferring ownership of
// one stream to each record. Every subsequent allocation must obtain the
// same domain or the worker returns to its ordinary stream.
//

static
VOID
InitializeChm02Locality(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG WorkerIndex
    )
{
    ULONG Index;
    ULONG Count = 0;
    PH_CU_PARTITION_SET Set;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;
    PPH_CU_DEVICE_CONTEXT Workers = Runtime->CuDeviceContexts->DeviceContexts;
    PPH_CU_DEVICE_CONTEXT Device = &Workers[WorkerIndex];
    PPH_CU_LOCALITY_INFO Info = &Device->LocalityInfo;
    PCPH_CU_LOCALITY_INTERFACE Api;

    if (!Runtime->GetLocality) {
        return;
    }
    Api = Runtime->GetLocality(sizeof(*Api));
    if (!Api || Api->Query(Device->Ordinal, Info) != S_OK) {
        return;
    }
    Device->Locality = Api;
    if (!Info->LocalityDomainSplitSupported ||
        !Info->VirtualAddressManagementSupported ||
        Info->LocalityDomainCount < 2 ||
        !Context->Table || !Context->Table->Keys ||
        Context->Table->Keys->NumberOfKeys.QuadPart <= (1u << 20) ||
        Context->Table->CuAttemptStride ||
        Runtime->CuPtxPath || Runtime->CuCudaDevRuntimeLibPath) {
        return;
    }
    for (Index = 0; Index < Runtime->NumberOfContexts; Index++) {
        if (Workers[Index].Ordinal == Device->Ordinal) {
            if (Index > WorkerIndex || !Workers[Index].Locality) {
                return;
            }
            Count++;
        }
    }
    if (Count != Info->LocalityDomainCount ||
        Api->PartitionCreate(Device->Ordinal, Count, NULL, &Set) != S_OK) {
        return;
    }
    if (!Set.SplitByLocalityDomain) {
        Api->PartitionDestroy(&Set);
        return;
    }

    Count = 0;
    for (Index = 0; Index <= WorkerIndex; Index++) {
        PPH_CU_DEVICE_CONTEXT Worker = &Workers[Index];

        if (Worker->Ordinal != Device->Ordinal) {
            continue;
        }
        Worker->Domain.NumberOfPartitions = 1;
        Worker->Domain.SplitByLocalityDomain = TRUE;
        Worker->Domain.DeviceOrdinal = Device->Ordinal;
        Worker->Domain.Partitions[0] = Set.Partitions[Count++];
        Worker->DefaultStream = Worker->Stream;
        Worker->Stream = (CU_STREAM)Worker->Domain.Partitions[0].Stream;
    }
}

//
// Main initialization routine.
//

_Use_decl_annotations_
HRESULT
InitializeCudaAndGraphsChm02(
    PPERFECT_HASH_CONTEXT Context,
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    )
/*++

Routine Description:

    Attempts to initialize CUDA and all supporting graphs for the given context.

Arguments:

    Context - Supplies a pointer to the PERFECT_HASH_CONTEXT instance for which
        the routine will try and initialize CUDA and all supporting graphs.

    TableCreateParameters - Supplies a pointer to the table create parameters.

Return Value:

    S_OK - Initialized successfully.

    S_FALSE - Already initialized.

    Otherwise, an appropriate error code.

--*/
{
    PCU Cu = NULL;
    ULONG Index;
    ULONG Inner;
    BOOLEAN Found;
    BOOLEAN DebugCuda = IsPerfectHashCudaDebugEnabled();
    CU_RESULT CuResult;
    PPH_CU_DEVICE_CONTEXT PushedDevice = NULL;
    ULONG NumberOfDevices;
    ULONG NumberOfContexts;
    PULONG BitmapBuffer = NULL;
    HRESULT Result;
    PCHAR PtxString;
    PALLOCATOR Allocator;
    PGRAPH Graph;
    PGRAPH *Graphs;
    PGRAPH *CpuGraphs;
    PGRAPH *GpuGraphs;
    PGRAPH DeviceGraphs;
    PCHAR LinkedModule;
    SIZE_T LinkedModuleSizeInBytes;
    SIZE_T PtxSizeInBytes;
    PPH_CU_DEVICE Device;
    PCU_LINK_STATE LinkState = NULL;
    PCU_CONTEXT Primary;
    PUNICODE_STRING CuPtxPath;
    PUNICODE_STRING CuCudaDevRuntimeLibPath;
    ULONG NumberOfGpuGraphs;
    ULONG NumberOfCpuGraphs;
    ULONG TotalNumberOfGraphs;
    ULONG SpareGraphCount;
    ULONG NumberOfGraphsForDevice;
    ULONG NumberOfSolveContexts;
    ULARGE_INTEGER AllocSizeInBytes;
    PPH_CU_DEVICE_CONTEXT DeviceContext;
    PPH_CU_DEVICE_CONTEXTS DeviceContexts;
    PPH_CU_SOLVE_CONTEXT SolveContext;
    PPH_CU_SOLVE_CONTEXTS SolveContexts;
    PPH_CU_RUNTIME_CONTEXT CuRuntimeContext;
    PPERFECT_HASH_TLS_CONTEXT TlsContext = NULL;
    PERFECT_HASH_TLS_CONTEXT LocalTlsContext;
    PERFECT_HASH_TLS_CONTEXT SavedTlsContext = { 0 };
    //PERFECT_HASH_CU_RNG_ID CuRngId = PerfectHashCuNullRngId;
    PPERFECT_HASH_PATH PtxPath;
    PPERFECT_HASH_FILE PtxFile;
    PPERFECT_HASH_PATH RuntimeLibPath;
    PPERFECT_HASH_FILE RuntimeLibFile;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    PERFECT_HASH_TABLE_CREATE_FLAGS GraphFlags = { 0 };
    PERFECT_HASH_FILE_LOAD_FLAGS FileLoadFlags = { 0 };
    LARGE_INTEGER EndOfFile = { 0 };

#ifdef PH_WINDOWS
    //
    // Required for DO_OUTPUT/PRINT_CSTR.
    //

    BOOLEAN Silent = FALSE;
    DWORD BytesWritten = 0;
    PRTL Rtl = Context->Rtl;
    HANDLE OutputHandle = Rtl->SysErrorOutputHandle;
#endif

    CU_JIT_OPTION JitOptions[] = {
        CU_JIT_INFO_LOG_BUFFER,
        CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_ERROR_LOG_BUFFER,
        CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
#ifdef _DEBUG
        CU_JIT_GENERATE_DEBUG_INFO,
#else
        CU_JIT_GENERATE_LINE_INFO,
#endif
        CU_JIT_LOG_VERBOSE,
    };

    PVOID JitOptionValues[ARRAYSIZE(JitOptions)];
    USHORT NumberOfJitOptions = ARRAYSIZE(JitOptions);

    TableCreateFlags.AsULongLong =
        Context->Table->TableCreateFlags.AsULongLong;

    //
    // Only the routines and memory policies bound to a graph at creation
    // affect reuse. Output and progress flags may vary across a bulk solve.
    //

    GraphFlags.SkipGraphVerification = TRUE;
    GraphFlags.CompareGpuAndCpuGraphs = TRUE;
    GraphFlags.Paranoid = TRUE;
    GraphFlags.HashAllKeysFirst = TRUE;
    GraphFlags.UseOriginalSeededHashRoutines = TRUE;
    GraphFlags.TryUseAvx2HashFunction = TRUE;
    GraphFlags.TryUseAvx512HashFunction = TRUE;
    GraphFlags.TryUseJitHashFunction = TRUE;
    GraphFlags.DoNotTryUseNeonHashFunction = TRUE;
    GraphFlags.DoNotTryUseAvx2MemoryCoverageFunction = TRUE;
    GraphFlags.EnableWriteCombineForVertexPairs = TRUE;
    GraphFlags.RemoveWriteCombineAfterSuccessfulHashKeys = TRUE;
    GraphFlags.TryLargePagesForVertexPairs = TRUE;
    GraphFlags.TryLargePagesForGraphEdgeAndVertexArrays = TRUE;
    GraphFlags.TryLargePagesForGraphTableData = TRUE;
    GraphFlags.AsULongLong &= TableCreateFlags.AsULongLong;

    if (Context->Cu != NULL) {
        if (!Context->CuRuntimeContext || !Context->CuSolveContexts ||
            !Context->GpuGraphs) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }

        //
        // Graph construction binds the hash, routines and allocation flags.
        // GPU pools can keep spares. Mixed pools also need the right number
        // of CPU graphs, including one shared spare when retaining a winner.
        //

        Result = CheckChm02WorkerLayout(Context, TableCreateParameters);
        if (FAILED(Result)) {
            return Result;
        }
        NumberOfGpuGraphs = Context->CuConcurrency;
        NumberOfCpuGraphs = Context->NumberOfCpuThreads;
        if (CHM02_NEEDS_SPARE_GRAPHS(Context)) {
            NumberOfGpuGraphs *= 2;
            if (NumberOfCpuGraphs != 0) {
                NumberOfCpuGraphs++;
            }
        }

        Graph = Context->GpuGraphs[0];
        if (Result == S_OK &&
            Context->NumberOfGpuGraphs >= NumberOfGpuGraphs &&
            Context->NumberOfCpuGraphs == NumberOfCpuGraphs &&
            Graph->HashFunctionId == Context->Table->HashFunctionId &&
            IsCudaDebugGraph(Graph) == DebugCuda &&
            Context->CuRuntimeContext->GraphFlags.AsULongLong ==
                GraphFlags.AsULongLong) {
            return S_FALSE;
        }

        Result = ReleaseChm02Pool(Context);
        if (FAILED(Result)) {
            return Result;
        }
    }

    PtxPath = NULL;
    PtxFile = NULL;
    RuntimeLibFile = NULL;
    RuntimeLibPath = NULL;
    SolveContexts = NULL;
    DeviceContexts = NULL;
    CuCudaDevRuntimeLibPath = NULL;

    Result = CreateCuInstance(Context, &Context->Cu);
    if (FAILED(Result)) {
        PH_ERROR(InitializeCudaAndGraphsChm02_CreateCuInstance, Result);
        goto Error;
    }

    //
    // Create and initialize the CU runtime context.
    //

    Cu = Context->Cu;
    Result = CreateCuRuntimeContext(Cu, &Context->CuRuntimeContext);
    if (FAILED(Result)) {
        PH_ERROR(InitializeCudaAndGraphsChm02_CreateCuRuntimeContext, Result);
        goto Error;
    }
    CuRuntimeContext = Context->CuRuntimeContext;
    CuRuntimeContext->GraphFlags = GraphFlags;

    Result = InitializeCuRuntimeContext(Context,
                                        TableCreateParameters,
                                        Context->CuRuntimeContext);
    if (FAILED(Result)) {
        PH_ERROR(InitializeCudaAndGraphsChm02_InitializeCuRuntimeContext,
                 Result);
        goto Error;
    }

    //
    // TODO: continue hoisting out logic below into separate routines.
    //

    CuPtxPath = CuRuntimeContext->CuPtxPath;
    PtxString = NULL;
    PtxSizeInBytes = 0;

    if (CuPtxPath != NULL) {

        //
        // --CuPtxPath was supplied.  Create a path instance to encapsulate the
        // argument, then a corresponding file object that can be loaded, such
        // that we can access the PTX as a raw C string.
        //

        //
        // Construct a path instance.
        //

        Result = Context->Vtbl->CreateInstance(Context,
                                               NULL,
                                               &IID_PERFECT_HASH_PATH,
                                               &PtxPath);

        if (FAILED(Result)) {
            PH_ERROR(InitializeCudaAndGraphsChm02_CreatePtxPath, Result);
            goto Error;
        }

        Result = PtxPath->Vtbl->Copy(PtxPath, CuPtxPath, NULL, NULL);
        if (FAILED(Result)) {
            PH_ERROR(InitializeCudaAndGraphsChm02_PtxPathCopy, Result);
            goto Error;
        }

        //
        // Create a file instance.
        //

        Result = Context->Vtbl->CreateInstance(Context,
                                               NULL,
                                               &IID_PERFECT_HASH_FILE,
                                               &PtxFile);

        if (FAILED(Result)) {
            PH_ERROR(InitializeCudaAndGraphsChm02_CreatePtxFile, Result);
            goto Error;
        }

        //
        // Load the PTX file (map it into memory).  We can then use the base
        // address as the PTX string.  EndOfFile will capture the PTX size in
        // bytes.
        //

        Result = PtxFile->Vtbl->Load(PtxFile,
                                     PtxPath,
                                     &EndOfFile,
                                     &FileLoadFlags);
        if (FAILED(Result)) {
            PH_ERROR(InitializeCudaAndGraphsChm02_LoadPtxFile, Result);
            goto Error;
        }

        PtxString = (PCHAR)PtxFile->BaseAddress;
        PtxSizeInBytes = EndOfFile.QuadPart;
    }

    CuCudaDevRuntimeLibPath = CuRuntimeContext->CuCudaDevRuntimeLibPath;

    if (CuCudaDevRuntimeLibPath != NULL) {

        //
        // Open the cudadevrt.lib path.
        //

        Result = Context->Vtbl->CreateInstance(Context,
                                               NULL,
                                               &IID_PERFECT_HASH_PATH,
                                               &RuntimeLibPath);

        if (FAILED(Result)) {
            PH_ERROR(InitializeCudaAndGraphsChm02_CreateRuntimeLibPath, Result);
            goto Error;
        }

        Result = RuntimeLibPath->Vtbl->Copy(RuntimeLibPath,
                                            CuCudaDevRuntimeLibPath,
                                            NULL,
                                            NULL);
        if (FAILED(Result)) {
            PH_ERROR(InitializeCudaAndGraphsChm02_RuntimeLibPathCopy, Result);
            goto Error;
        }

        //
        // Create a file instance.
        //

        Result = Context->Vtbl->CreateInstance(Context,
                                               NULL,
                                               &IID_PERFECT_HASH_FILE,
                                               &RuntimeLibFile);

        if (FAILED(Result)) {
            PH_ERROR(InitializeCudaAndGraphsChm02_CreateRuntimeLibFile, Result);
            goto Error;
        }

        EndOfFile.QuadPart = 0;
        Result = RuntimeLibFile->Vtbl->Load(RuntimeLibFile,
                                            RuntimeLibPath,
                                            &EndOfFile,
                                            &FileLoadFlags);

        if (FAILED(Result)) {
            PH_ERROR(InitializeCudaAndGraphsChm02_LoadRuntimeLibFile, Result);
            goto Error;
        }

    }

    //
    // Initialize the JIT options.
    //

    JitOptionValues[0] = (PVOID)JitInfoLogBuffer;
    JitOptionValues[1] = (PVOID)sizeof(JitInfoLogBuffer);

    JitOptionValues[2] = (PVOID)JitErrorLogBuffer;
    JitOptionValues[3] = (PVOID)sizeof(JitErrorLogBuffer);

    //
    // Debug or lineinfo mode.
    //

    JitOptionValues[4] = (PVOID)1;

    //
    // Verbose linking.
    //

    JitOptionValues[5] = (PVOID)1;

    //
    // Second pass: wire-up each device context (identified by ordinal, set
    // in the first pass above) to the corresponding PH_CU_DEVICE instance
    // for that device, create CUDA contexts for each device context, load
    // the module, get the solver entry function, and calculate occupancy.
    //

    Device = NULL;
    NumberOfDevices = CuRuntimeContext->NumberOfDevices;
    NumberOfContexts = CuRuntimeContext->NumberOfContexts;
    DeviceContexts = CuRuntimeContext->CuDeviceContexts;

    for (Index = 0; Index < NumberOfContexts; Index++) {
        DeviceContext = &DeviceContexts->DeviceContexts[Index];

        DeviceContext->Rtl = Context->Rtl;

        //
        // Find the PH_CU_DEVICE instance with the same ordinal.
        //

        Found = FALSE;
        Device = NULL;
        for (Inner = 0; Inner < NumberOfDevices; Inner++) {
            Device = &CuRuntimeContext->CuDevices.Devices[Inner];
            if (Device->Ordinal == DeviceContext->Ordinal) {
                DeviceContext->Device = Device;
                Found = TRUE;
                break;
            }
        }

        if (!Found) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(PerfectHashContextInitializeCuda_OrdinalNotFound, Result);
            PH_RAISE(Result);
        }

        ASSERT(Device != NULL);

        DeviceContext->PointerGetAttributes =
            CuRuntimeContext->PointerGetAttributes;
        DeviceContext->Caller = &CuRuntimeContext->Caller;
        DeviceContext->Handle = Device->Handle;
        DeviceContext->Cu = Cu;

        //
        // Retain does not modify the caller's context stack or flags.
        // Each record owns one reference even for repeated ordinals.
        // A fatal device error can invalidate other users of this
        // primary context. Never reset it on the caller's behalf.
        //

        CuResult = CuRuntimeContext->PrimaryRetain(&Primary, Device->Handle);
        CU_CHECK(CuResult, PrimaryRetain);
        DeviceContext->Context = Primary;

        CuResult = PushChm02CallerContext(DeviceContext);
        CU_CHECK(CuResult, CtxPushCurrent);
        PushedDevice = DeviceContext;

        CuResult = Cu->StreamCreate(&DeviceContext->Stream,
                                    CU_STREAM_NON_BLOCKING);
        CU_CHECK(CuResult, StreamCreate);

        CuResult = InitializeChm02MemoryPool(DeviceContext);
        CU_CHECK(CuResult, InitializeChm02MemoryPool);
        InitializeChm02Locality(Context, Index);

        if (CuCudaDevRuntimeLibPath != NULL) {
            CuResult = Cu->Vtbl->LoadCuDeviceAttributes(Cu,
                                                        &Device->Attributes,
                                                        Device->Handle);
            CU_CHECK(CuResult, DeviceGetAttribute);

            //
            // Our solver kernel uses dynamic parallelism (that is, it launches
            // other kernels).  For this to work, we can't just load the PTX
            // directly; we need to perform a linking step which also adds the
            // cudadevrt.lib (CUDA device runtime static library) into the mix.
            // We do this by issuing a cuLinkCreate(), cuLinkAddData() for the
            // static .lib and our .ptx string, then cuLinkComplete() to get the
            // final module that we can pass to cuLoadModuleEx().
            //

            CuResult = Cu->LinkCreate(NumberOfJitOptions,
                                      JitOptions,
                                      JitOptionValues,
                                      &LinkState);
            CU_CHECK(CuResult, LinkCreate);

            //
            // Add cudadevrt.lib.
            //

            CuResult = Cu->LinkAddData(LinkState,
                                       CU_JIT_INPUT_LIBRARY,
                                       RuntimeLibFile->BaseAddress,
                                       EndOfFile.QuadPart,
                                       "cudadevrt.lib",
                                       0,
                                       NULL,
                                       NULL);
            CU_LINK_CHECK(CuResult, LinkAddData);

            //
            // Add the PTX file.
            //

            CuResult = Cu->LinkAddData(LinkState,
                                       CU_JIT_INPUT_PTX,
                                       PtxString,
                                       PtxSizeInBytes,
                                       "Graph.ptx",
                                       0,
                                       NULL,
                                       NULL);
            CU_LINK_CHECK(CuResult, LinkAddData);

            //
            // Complete the link.
            //

            CuResult = Cu->LinkComplete(LinkState,
                                        &LinkedModule,
                                        &LinkedModuleSizeInBytes);
            CU_LINK_CHECK(CuResult, LinkComplete);

            //
            // Load the module from the embedded PTX.
            //

            CuResult = Cu->ModuleLoadDataEx(&DeviceContext->Module,
                                            LinkedModule,
                                            NumberOfJitOptions,
                                            JitOptions,
                                            JitOptionValues);
            CU_LINK_CHECK(CuResult, ModuleLoadDataEx);

            //
            // We can now destroy the linker state.
            //

            CuResult = Cu->LinkDestroy(LinkState);
            LinkState = NULL;
            CU_CHECK(CuResult, LinkDestroy);

            //
            // Module loaded successfully, resolve the kernels.
            //

            Result = CuDeviceContextInitializeKernels(DeviceContext);
            if (FAILED(Result)) {
                PH_ERROR(PerfectHashContextInitializeCuda_InitializeKernels,
                         Result);
                goto Error;
            }
        }

        //
        // Restore the caller's context.
        //

        PushedDevice = NULL;
        Result = PopChm02CallerContext(DeviceContext);
        if (FAILED(Result)) {
            goto Error;
        }

    }

    //
    // Allocate space for solver contexts; one per CUDA solving thread.
    //

    AllocSizeInBytes.QuadPart = sizeof(*Context->CuSolveContexts);

    //
    // Account for additional solve context structures if we're creating more
    // than one.  (We get one for free via ANYSIZE_ARRAY.)
    //

    if (Context->CuConcurrency > 1) {
        AllocSizeInBytes.QuadPart += (
            (Context->CuConcurrency - 1) *
            sizeof(Context->CuSolveContexts->SolveContexts[0])
        );
    }

    //
    // Sanity check we haven't overflowed.
    //

    if (AllocSizeInBytes.HighPart > 0) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PerfectHashContextInitializeCuda_SolveContextAllocOverflow,
                 Result);
        PH_RAISE(Result);
    }

    Allocator = Cu->Allocator;
    SolveContexts = Allocator->Vtbl->Calloc(Allocator,
                                            1,
                                            AllocSizeInBytes.LowPart);
    if (SolveContexts == NULL) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    Context->CuSolveContexts = SolveContexts;
    SolveContexts->NumberOfSolveContexts = Context->CuConcurrency;
    NumberOfSolveContexts = Context->CuConcurrency;

    //
    // Wire up the solve contexts to their respective device context.
    //

    ASSERT(NumberOfSolveContexts == NumberOfContexts);

    for (Index = 0; Index < NumberOfSolveContexts; Index++) {
        SolveContext = &SolveContexts->SolveContexts[Index];

        //
        // Device contexts are initialized in solver order, including when
        // several workers select the same physical device.
        //

        DeviceContext = &DeviceContexts->DeviceContexts[Index];

        //
        // Increment the count of solve contexts for this device context.
        //

        DeviceContext->NumberOfSolveContexts++;

        //
        // Link this solve context to the corresponding device context.
        //

        SolveContext->DeviceContext = DeviceContext;

        //
        // Uploads, primary graph and spare run on one owned stream.
        //

        SolveContext->Stream = DeviceContext->Stream;
        DeviceContext->WorkerStream = &SolveContext->Stream;

        if (DebugCuda) {
            fprintf(stderr, "[Chm02] Solver %u CUDA device %d\n",
                    (unsigned)Index, (int)DeviceContext->Handle);
        }
    }

    //
    // For each device context, allocate device memory to hold sufficient
    // graphs, including a spare per solve context when a worker may need
    // to continue solving after retaining a winner.
    //

    for (Index = 0; Index < NumberOfContexts; Index++) {

        DeviceContext = &DeviceContexts->DeviceContexts[Index];

        ASSERT(DeviceContext->NumberOfSolveContexts > 0);

        NumberOfGraphsForDevice = DeviceContext->NumberOfSolveContexts;

        if (CHM02_NEEDS_SPARE_GRAPHS(Context)) {

            //
            // Account for the spare graphs.
            //

            NumberOfGraphsForDevice *= 2;
        }

        AllocSizeInBytes.QuadPart = NumberOfGraphsForDevice * sizeof(GRAPH);
        ASSERT(AllocSizeInBytes.HighPart == 0);

        //
        // Set the context, then allocate the array of graphs.
        //

        CuResult = PushChm02CallerContext(DeviceContext);
        CU_CHECK(CuResult, CtxPushCurrent);
        PushedDevice = DeviceContext;

        SolveContext = &SolveContexts->SolveContexts[Index];
        ASSERT(SolveContext->DeviceContext == DeviceContext);
        CuResult = AllocateChm02Buffer(
            DeviceContext,
            (PCU_DEVICE_POINTER)&DeviceGraphs,
            AllocSizeInBytes.LowPart
        );
        CU_CHECK(CuResult, MemAlloc);

        DeviceContext->DeviceGraphs = DeviceGraphs;
        SolveContext->DeviceGraph = DeviceGraphs;
        if (CHM02_NEEDS_SPARE_GRAPHS(Context)) {
            SolveContext->DeviceSpareGraph = DeviceGraphs + 1;
        }

        if (CuCudaDevRuntimeLibPath != NULL) {
            //
            // Allocate device memory to hold the CU_DEVICE_ATTRIBUTES structure.
            //

            CuResult = AllocateChm02Buffer(
                DeviceContext,
                &DeviceContext->DeviceAttributes,
                sizeof(CU_DEVICE_ATTRIBUTES)
            );
            CU_CHECK(CuResult, MemAlloc);

            //
            // The array of host devices can be destroyed even if CUDA
            // cannot confirm completion of this upload.
            //

            DeviceContext->PendingAttributes = malloc(
                sizeof(CU_DEVICE_ATTRIBUTES)
            );
            if (!DeviceContext->PendingAttributes) {
                Result = E_OUTOFMEMORY;
                goto Error;
            }
            CopyMemory(DeviceContext->PendingAttributes,
                       &DeviceContext->Device->Attributes,
                       sizeof(CU_DEVICE_ATTRIBUTES));
            CuResult = Cu->MemcpyHtoDAsync(DeviceContext->DeviceAttributes,
                                           DeviceContext->PendingAttributes,
                                           sizeof(CU_DEVICE_ATTRIBUTES),
                                           DeviceContext->Stream);
            CU_CHECK(CuResult, MemcpyHtoDAsync);

        }

        //
        // Finally, pop the context.
        //

        PushedDevice = NULL;
        Result = PopChm02CallerContext(DeviceContext);
        if (FAILED(Result)) {
            goto Error;
        }

    }

    //
    // Time to allocate graph instances.
    //

    Graph = NULL;
    GpuGraphs = NULL;
    CpuGraphs = NULL;

    NumberOfGpuGraphs = Context->NumberOfGpuGraphs;
    NumberOfCpuGraphs = Context->NumberOfCpuGraphs;
    TotalNumberOfGraphs = NumberOfCpuGraphs + NumberOfGpuGraphs;
    Context->TotalNumberOfGraphs = TotalNumberOfGraphs;

    Graphs = Allocator->Vtbl->Calloc(Allocator,
                                     TotalNumberOfGraphs,
                                     sizeof(Graphs[0]));
    if (Graphs == NULL) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    GpuGraphs = Graphs;
    CpuGraphs = Graphs + NumberOfGpuGraphs;

    Context->GpuGraphs = GpuGraphs;
    Context->CpuGraphs = CpuGraphs;

    TlsContext = PerfectHashTlsGetOrSetContext(&LocalTlsContext);
    SavedTlsContext = *TlsContext;

    TlsContextDisableGlobalAllocator(TlsContext);
    TlsContext->Flags.CustomAllocatorDetailsPresent = TRUE;
    TlsContext->HeapCreateFlags = HEAP_NO_SERIALIZE;
    TlsContext->HeapMinimumSize = 0;

    //
    // Copy the table create flags into the TLS context as well; they are now
    // used by GraphInitialize() to tweak vtbl construction.
    //

    TlsContext->TableCreateFlags.AsULongLong = TableCreateFlags.AsULongLong;

    //
    // ....and, many years later, we find ourselves in the position of wanting
    // to access the table's hash function from within GraphInitialize() as
    // well, so, we just stash the table pointer in the TLS context now too.
    // This is a bit sloppy; we don't need TableCreateFlags if we're storing
    // a pointer to the table directly.  Future refactoring opportunity.
    //

    TlsContext->Table = Context->Table;

    //
    // Create GPU graphs and assign one to each solve context.
    //

    SpareGraphCount = 0;
    DeviceContext = &DeviceContexts->DeviceContexts[0];
    SolveContext = &SolveContexts->SolveContexts[0];

    for (Index = 0; Index < NumberOfGpuGraphs; Index++) {

        Result = Context->Vtbl->CreateInstance(Context,
                                               NULL,
                                               &IID_PERFECT_HASH_GRAPH_CU,
                                               &Graph);

        if (FAILED(Result)) {

            //
            // Suppress logging for out-of-memory errors (as we communicate
            // memory issues back to the caller via informational return codes).
            //

            if (Result != E_OUTOFMEMORY) {
                PH_ERROR(InitializeCudaAndGraphsChm02_CreateGpuGraph, Result);
            }

            goto Error;
        }

        ASSERT(IsCuGraph(Graph));

        Graph->Index = Index;
        Graphs[Index] = Graph;
        Graph->Flags.SkipVerification =
            (TableCreateFlags.SkipGraphVerification != FALSE);

        // Preserve the one-based graph index for diagnostics.
        Graph->CuDeviceIndex = (SolveContext->HostGraph ? 2 : 1);
        Graph->CuSolveContext = SolveContext;

        ASSERT(SolveContext->DeviceGraph != NULL);

        Graph->CuRngId = CuRuntimeContext->CuRngId;
        Graph->CuRngSeed = CuRuntimeContext->CuRngSeed;
        Graph->CuRngSubsequence = CuRuntimeContext->CuRngSubsequence;
        Graph->CuRngOffset = CuRuntimeContext->CuRngOffset;

        if (!CHM02_NEEDS_SPARE_GRAPHS(Context)) {
            SolveContext->HostGraph = Graph;
            SolveContext++;
        } else {

            ASSERT(SolveContext->DeviceSpareGraph != NULL);

            //
            // If the index is even (least significant bit is not set), this is
            // a normal graph.  If it's odd (LSB is 1), it's a spare graph.  We
            // advance the solve context pointer after every spare graph.  E.g.
            // if we have two solve contexts, we'll have four GPU graphs, which
            // will be mapped as follows:
            //
            //      Graph #0            -> SolveContext #0
            //      Graph #1 (spare)    -> SolveContext #0; SolveContext++
            //      Graph #2            -> SolveContext #1
            //      Graph #3 (spare)    -> SolveContext #1; SolveContext++
            //      etc.
            //

            if ((Index & 0x1) == 0) {

                //
                // This is a normal graph.
                //

                Graph->Flags.IsSpare = FALSE;
                SolveContext->HostGraph = Graph;
                ASSERT(SolveContext->HostSpareGraph == NULL);

            } else {

                //
                // This is a spare graph.
                //

                Graph->Flags.IsSpare = TRUE;
                SolveContext->HostSpareGraph = Graph;
                ASSERT(SolveContext->HostGraph != NULL);

                //
                // Advance the solve context.
                //

                SolveContext++;
            }
        }
    }

    if (FAILED(Result)) {
        goto Error;
    }

    //
    // If there are CPU solver threads, create CPU graph instances.
    //

    if (Context->NumberOfCpuThreads > 0) {

        SpareGraphCount = 0;

        for (Index = NumberOfGpuGraphs;
             Index < (NumberOfGpuGraphs + NumberOfCpuGraphs);
             Index++)
        {

            Result = Context->Vtbl->CreateInstance(Context,
                                                   NULL,
                                                   &IID_PERFECT_HASH_GRAPH,
                                                   &Graph);

            if (FAILED(Result)) {

                //
                // Suppress logging for out-of-memory errors (as we communicate
                // memory issues back to the caller via informational return
                // codes).
                //

                if (Result != E_OUTOFMEMORY) {
                    PH_ERROR(InitializeCudaAndGraphsChm02_CreateCpuGraph,
                             Result);
                }

                goto Error;
            }

            ASSERT(!IsCuGraph(Graph));

            Graph->Index = Index;
            Graphs[Index] = Graph;

            if (Index == NumberOfGpuGraphs) {

                //
                // This is the first CPU graph, verify we've captured the
                // correct CPU graph starting point.
                //

                ASSERT(&Graphs[Index] == CpuGraphs);
            }

            if (CHM02_NEEDS_SPARE_GRAPHS(Context)) {

                if ((Index - NumberOfGpuGraphs) < Context->NumberOfCpuThreads) {

                    NOTHING;

                } else {

                    //
                    // There should only ever be one spare CPU graph.
                    //

                    SpareGraphCount++;
                    ASSERT(SpareGraphCount == 1);

                    Graph->Flags.IsSpare = TRUE;

                    //
                    // Context->SpareGraph is guarded by the best graph critical
                    // section.  We know that no worker threads will be running
                    // at this point; inform SAL accordingly by suppressing the
                    // concurrency warnings.
                    //

                    _Benign_race_begin_
                    Context->SpareGraph = Graph;
                    _Benign_race_end_
                }
            }

            //
            // Copy relevant flags over.
            //

            Graph->Flags.SkipVerification =
                (TableCreateFlags.SkipGraphVerification != FALSE);

            Graph->Flags.WantsWriteCombiningForVertexPairsArray =
                (TableCreateFlags.EnableWriteCombineForVertexPairs != FALSE);

            Graph->Flags.RemoveWriteCombineAfterSuccessfulHashKeys =
                (TableCreateFlags.RemoveWriteCombineAfterSuccessfulHashKeys
                 != FALSE);
        }
    }

    if (FAILED(Result)) {
        goto Error;
    }

    //
    // Retain the path objects, which own copies of the supplied strings.
    // The parameter array can change or go away before the next table.
    //

    if (PtxPath) {
        CuRuntimeContext->PtxPath = PtxPath;
        CuRuntimeContext->CuPtxPath = &PtxPath->FullPath;
        PtxPath = NULL;
    }
    if (RuntimeLibPath) {
        CuRuntimeContext->RuntimeLibPath = RuntimeLibPath;
        CuRuntimeContext->CuCudaDevRuntimeLibPath = &RuntimeLibPath->FullPath;
        RuntimeLibPath = NULL;
    }

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    if (LinkState != NULL) {
        CuResult = Cu->LinkDestroy(LinkState);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(LinkDestroy, CuResult);
        }
    }
    if (PushedDevice) {
        PopChm02CallerContext(PushedDevice);
    }
    ReleaseChm02Pool(Context);

    //
    // Intentional follow-on to End.
    //

End:

    // Direct COM calls can install LocalTlsContext on this thread.  Restore
    // the caller's graph-construction settings and leave no stack pointer in TLS.
    if (TlsContext) {
        TlsContext->Flags.DisableGlobalAllocatorComponent =
            SavedTlsContext.Flags.DisableGlobalAllocatorComponent;
        TlsContext->Flags.CustomAllocatorDetailsPresent =
            SavedTlsContext.Flags.CustomAllocatorDetailsPresent;
        TlsContext->HeapCreateFlags = SavedTlsContext.HeapCreateFlags;
        TlsContext->HeapMinimumSize = SavedTlsContext.HeapMinimumSize;
        TlsContext->TableCreateFlags = SavedTlsContext.TableCreateFlags;
        TlsContext->Table = SavedTlsContext.Table;
        PerfectHashTlsClearContextIfActive(&LocalTlsContext);
    }

    //
    // Release any temporary component references.
    //

    RELEASE(PtxPath);
    RELEASE(PtxFile);
    RELEASE(RuntimeLibPath);
    RELEASE(RuntimeLibFile);

    Allocator = Context->Allocator;
    if (BitmapBuffer != NULL) {
        Allocator->Vtbl->FreePointer(Allocator, &BitmapBuffer);
    }

    return Result;
}


_Use_decl_annotations_
HRESULT
LoadPerfectHashTableImplChm02(
    PPERFECT_HASH_TABLE Table
    )
/*++

Routine Description:

    Loads a previously created perfect hash table.

Arguments:

    Table - Supplies a pointer to a partially-initialized PERFECT_HASH_TABLE
        structure.

Return Value:

    S_OK - Table was loaded successfully.

--*/
{
    return LoadPerfectHashTableImplChm01(Table);
}

_Use_decl_annotations_
HRESULT
PrepareGraphInfoChm02(
    PPERFECT_HASH_TABLE Table,
    PGRAPH_INFO Info
    )
/*++

Routine Description:

    Prepares the GRAPH_INFO structure for a given table.

Arguments:

    Table - Supplies a pointer to the table.

    Info - Supplies a pointer to the graph info structure to prepare.

Return Value:

    S_OK - Graph info prepared successfully.

    The following error codes may also be returned.  Note that this list is not
    guaranteed to be exhaustive; that is, error codes other than the ones listed
    below may also be returned.

    E_POINTER - Table or Info were NULL.

    E_UNEXPECTED - Catastrophic internal error.

    PH_E_TOO_MANY_KEYS - Too many keys.

    PH_E_TOO_MANY_EDGES - Too many edges.

    PH_E_TOO_MANY_TOTAL_EDGES - Too many total edges.

    PH_E_TOO_MANY_VERTICES - Too many vertices.

--*/
{
    HRESULT Result;
    BOOLEAN UseAssigned16;
    ULONG NumberOfKeys;
    ULONG NumberOfVertices;

    //
    // Call out to the Chm01 preparation version first.
    //

    Result = PrepareGraphInfoChm01(Table, Info);
    if (FAILED(Result)) {
        return Result;
    }

    //
    // CUDA-specific logic.
    //

    NumberOfKeys = Table->Keys->NumberOfKeys.LowPart;
    NumberOfVertices = Info->Dimensions.NumberOfVertices;
    UseAssigned16 = (
        Table->State.UsingAssigned16 != FALSE &&
        Table->Keys->NumberOfKeys.QuadPart <= 0x7fffULL &&
        ((NumberOfVertices - 1) <= 0x0000ffff) &&
        (Info->Dimensions.NumberOfEdges <= 0x00008000)
    );

    Info->VertexPairsSizeInBytes = (
        RTL_ELEMENT_SIZE(GRAPH, VertexPairs) *
        (ULONGLONG)NumberOfKeys
    );

    if (Info->PeeledVerticesSizeInBytes == 0) {
        Info->PeeledVerticesSizeInBytes = ALIGN_UP_YMMWORD(
            (UseAssigned16
                ? RTL_ELEMENT_SIZE(GRAPH, PeeledVertices16)
                : RTL_ELEMENT_SIZE(GRAPH, PeeledVertices)) *
            (ULONGLONG)Info->Dimensions.NumberOfEdges
        );
    }

    //
    // CuVertexLocks holds dual ping-pong 32-bit vertex frontiers (2 * V), and
    // CuEdgeLocks holds 16 device control counters + (NumberOfEdges + 16)
    // level-boundary indices for parallel GPU peeling & reverse assignment.
    //

    Info->CuVertexLocksSizeInBytes = (
        //
        // A narrow incidence array cannot hold one Link64 per vertex.
        // Reserve a second pair of frontiers for its forest.
        //
        sizeof(ULONG) * (UseAssigned16 ? 4ULL : 2ULL) * NumberOfVertices
    );

    Info->CuEdgeLocksSizeInBytes = (
        sizeof(ULONG) * ((ULONGLONG)Info->Dimensions.NumberOfEdges + 32ULL)
    );

    return Result;
}

//
// Give the worker a local copy when its host can span NUMA nodes.
// Small coherent jobs use the local pages directly. The ordinary
// device upload remains available if placement or registration fails.
//

static
CU_RESULT
StageChm02Keys(
    _Inout_ PPH_CU_DEVICE_CONTEXT Device,
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ SIZE_T Bytes,
    _In_ BOOLEAN Sharded
    )
{
    PPH_CU_LOCALITY_INFO Info = &Device->LocalityInfo;
    PCPH_CU_LOCALITY_INTERFACE Api = Device->Locality;
    PCU Cu = Device->Cu;
    CU_RESULT CuResult;
    PH_CU_HOST_ALLOC_FLAGS HostFlags = { 0 };
    CU_MEM_HOST_REGISTER_FLAGS Flags = { 0 };
    PVOID Staging = NULL;
    ULONGLONG Count = Keys->NumberOfKeys.QuadPart;
    BOOLEAN InPlace;
#ifdef PH_WINDOWS
    PRTL Rtl = Keys->Rtl;
#endif

    //
    // A bulk solve can move from independent workers to a single
    // ordered coordinator. Its cooperative grid needs the whole device.
    //

    if (Device->Domain.NumberOfPartitions &&
        (Count <= (1u << 20) || Sharded)) {
        CuResult = DisableChm02Partition(Device);
        if (CU_FAILED(CuResult)) {
            return CuResult;
        }
    }
    if (Device->StagedKeys && !Device->KeysInPlace) {
        //
        // A previous unregister may have failed. Never overwrite an
        // outstanding registration with the next table's staging range.
        //

        CuResult = DrainChm02RundownStream(Device, NULL);
        if (CU_FAILED(CuResult)) {
            return CuResult;
        }
    }
    if (Device->KeysInPlace) {
        CuResult = Cu->StreamSynchronize(Device->Stream);
        if (CU_FAILED(CuResult)) {
            return CuResult;
        }
        Api->FreeHost(Device->StagedKeys, Device->StagedBytes);
        Device->StagedKeys = NULL;
        Device->StagedBytes = 0;
        Device->KeysInPlace = FALSE;
        Device->KeysBaseAddress = 0;
        Device->KeysSizeInBytes = 0;
    }
    if (!Api || Info->HostNumaNode < 0 ||
        (!Info->IsCoherentHost &&
         Info->NumberOfBindableCpus == Info->NumberOfAllowedCpus)) {
        return CUDA_SUCCESS;
    }
    //
    // Touch pages only after placement succeeds. Registration or the
    // coherent host copy will populate them before the first GPU read.
    //

    HostFlags.Bind = TRUE;
    if (Api->AllocateHost(Info, Bytes, &HostFlags, &Staging) != S_OK) {
        Api->FreeHost(Staging, Bytes);
        return CUDA_SUCCESS;
    }

    InPlace = PhCuLocalityUseHost(Info, Count);
    if (InPlace) {
        if (Device->KeysBaseAddress) {
            CuResult = FreeChm02Buffer(Device, Device->KeysBaseAddress);
            Device->KeysBaseAddress = 0;
            Device->KeysSizeInBytes = 0;
            if (CU_FAILED(CuResult)) {
                Api->FreeHost(Staging, Bytes);
                return CuResult;
            }
        }
        Device->KeysBaseAddress = (CU_DEVICE_POINTER)Staging;
        Device->KeysSizeInBytes = Bytes;
        Device->KeysInPlace = TRUE;
    } else {
        Device->KeysRegistered = CU_SUCCEEDED(
            Cu->MemHostRegister(Staging, Bytes, Flags)
        );
    }
    CopyMemory(Staging, Keys->KeyArrayBaseAddress, Bytes);
    Device->StagedKeys = Staging;
    Device->StagedBytes = Bytes;
    return CUDA_SUCCESS;
}

HRESULT
CopyKeysToDevices(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_KEYS Keys
    )
/*++

Routine Description:

    Copies the keys to each device.

Arguments:

    Context - Supplies a pointer to a PERFECT_HASH_CONTEXT structure.

    Keys - Supplies a pointer to a PERFECT_HASH_KEYS structure.

Return Value:

    HRESULT - S_OK on success, appropriate HRESULT otherwise.

--*/
{
    PCU Cu;
    ULONG Index;
    HRESULT Result;
    CU_RESULT CuResult;
    PVOID KeysBaseAddress;
    SIZE_T KeysSizeInBytes;
    ULONG NumberOfDeviceContexts;
    PPH_CU_DEVICE_CONTEXT DeviceContext;
    PPH_CU_DEVICE_CONTEXTS DeviceContexts;
    PPH_CU_RUNTIME_CONTEXT CuRuntimeContext;

    //
    // Initialize aliases.
    //

    CuRuntimeContext = Context->CuRuntimeContext;
    Cu = CuRuntimeContext->Cu;
    DeviceContexts = CuRuntimeContext->CuDeviceContexts;
    NumberOfDeviceContexts = DeviceContexts->NumberOfDeviceContexts;

    KeysBaseAddress = Keys->KeyArrayBaseAddress;
    KeysSizeInBytes = Keys->NumberOfKeys.QuadPart * Keys->KeySizeInBytes;

    for (Index = 0; Index < NumberOfDeviceContexts; Index++) {

        DeviceContext = &DeviceContexts->DeviceContexts[Index];

        //
        // Activate the context.
        //

        CuResult = PushChm02CallerContext(DeviceContext);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(CtxPushCurrent, CuResult);
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }

        CuResult = ReleaseChm02BatchScratch(DeviceContext);
        CU_CHECK(CuResult, MemFree);

        CuResult = StageChm02Keys(DeviceContext,
                                  Keys,
                                  KeysSizeInBytes,
                                  (BOOLEAN)(Context->Table &&
                                            Context->Table->CuAttemptStride));
        CU_CHECK(CuResult, StageChm02Keys);

        if (DeviceContext->KeysBaseAddress == 0) {

            //
            // No device memory has been allocated for keys before, so,
            // allocate some now.
            //

            ASSERT(DeviceContext->KeysSizeInBytes == 0);

            CuResult = AllocateChm02Buffer(
                DeviceContext,
                &DeviceContext->KeysBaseAddress,
                KeysSizeInBytes
            );
            CU_CHECK(CuResult, MemAlloc);

            DeviceContext->KeysSizeInBytes = KeysSizeInBytes;

        } else {

            //
            // Device memory has already been allocated.  If it's less than what
            // we need, free what's there and allocate new memory.
            //

            ASSERT(DeviceContext->KeysSizeInBytes > 0);

            if (DeviceContext->KeysSizeInBytes < KeysSizeInBytes) {

                CuResult = FreeChm02Buffer(DeviceContext,
                                            DeviceContext->KeysBaseAddress);
                DeviceContext->KeysBaseAddress = 0;
                DeviceContext->KeysSizeInBytes = 0;
                CU_CHECK(CuResult, MemFree);

                CuResult = AllocateChm02Buffer(
                    DeviceContext,
                    &DeviceContext->KeysBaseAddress,
                    KeysSizeInBytes
                );
                CU_CHECK(CuResult, MemAlloc);

                DeviceContext->KeysSizeInBytes = KeysSizeInBytes;

            } else {

                //
                // The existing device memory will fit the keys array, so
                // there's nothing more to do here.
                //

                ASSERT(DeviceContext->KeysSizeInBytes >= KeysSizeInBytes);
            }
        }

        //
        // Keep the original array alive until this stream drains. A
        // submission error can report an earlier asynchronous failure.
        //

        ASSERT(!DeviceContext->PendingKeys);
        if (!DeviceContext->KeysInPlace) {
            PVOID Source = DeviceContext->StagedKeys;

            Keys->Vtbl->AddRef(Keys);
            DeviceContext->PendingKeys = Keys;
            CuResult = Cu->MemcpyHtoDAsync(DeviceContext->KeysBaseAddress,
                                           Source ? Source : KeysBaseAddress,
                                           KeysSizeInBytes,
                                           DeviceContext->Stream);
            CU_CHECK(CuResult, MemcpyHtoDAsync);
        }

        //
        // Pop the context off this thread.
        //

        Result = PopChm02CallerContext(DeviceContext);
        if (FAILED(Result)) {
            return Result;
        }
    }

    return S_OK;

Error:

    PopChm02CallerContext(DeviceContext);
    return Result;
}

HRESULT
CopyGraphInfoToDevices(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PGRAPH_INFO Info
    )
/*++

Routine Description:

    Copies the graph info to each device.

Arguments:

    Context - Supplies a pointer to a PERFECT_HASH_CONTEXT structure.

    Info - Supplies a pointer to a GRAPH_INFO structure.

Return Value:

    HRESULT - S_OK on success, appropriate HRESULT otherwise.

--*/
{
    PCU Cu;
    ULONG Index;
    HRESULT Result;
    CU_RESULT CuResult;
    ULONG NumberOfDeviceContexts;
    PPH_CU_DEVICE_CONTEXT DeviceContext;
    PPH_CU_DEVICE_CONTEXTS DeviceContexts;
    PPH_CU_RUNTIME_CONTEXT CuRuntimeContext;
#ifdef PH_WINDOWS
    PRTL Rtl = Context->Rtl;
#endif

    //
    // Initialize aliases.
    //

    CuRuntimeContext = Context->CuRuntimeContext;
    Cu = CuRuntimeContext->Cu;

    //
    // An older solver treats unequal banks as an And mask.  Check the
    // module before submitting either scalar or batch attempts, including
    // when a bulk solve reuses a pool from a symmetric table.
    //

    if (Context->Table->State.UsingAsymmetricBipartite) {
        PCSTR Name = "GraphCuSupportsAsymmetricBipartite";

#ifdef PH_WINDOWS
        if (!GetProcAddress(Cu->PerfectHashCudaModule, Name)) {
#else
        if (!dlsym(Cu->PerfectHashCudaModule, Name)) {
            (VOID)dlerror();
#endif
            return PH_E_NOT_IMPLEMENTED;
        }
    }

    if (FindBestMemoryCoverage(Context) &&
        DoesBestCoverageTypeRequireHostVertexPairs(Context->BestCoverageType)) {
        PCSTR Name = "GraphCuSupportsEndpointCoverage";

#ifdef PH_WINDOWS
        if (!GetProcAddress(Cu->PerfectHashCudaModule, Name)) {
#else
        if (!dlsym(Cu->PerfectHashCudaModule, Name)) {
            (VOID)dlerror();
#endif
            return PH_E_NOT_IMPLEMENTED;
        }
    }

    //
    // AOT kernels consume the graph snapshot. Only linked PTX reads
    // this separate copy of the per-size metadata.
    //

    if (!CuRuntimeContext->CuCudaDevRuntimeLibPath) {
        return S_OK;
    }
    DeviceContexts = CuRuntimeContext->CuDeviceContexts;
    NumberOfDeviceContexts = DeviceContexts->NumberOfDeviceContexts;

    for (Index = 0; Index < NumberOfDeviceContexts; Index++) {

        DeviceContext = &DeviceContexts->DeviceContexts[Index];

        //
        // Activate the context.
        //

        CuResult = PushChm02CallerContext(DeviceContext);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(CtxPushCurrent, CuResult);
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }

        if (DeviceContext->DeviceGraphInfoAddress == 0) {

            //
            // Allocate memory for the graph info.
            //

            CuResult = AllocateChm02Buffer(
                DeviceContext,
                &DeviceContext->DeviceGraphInfoAddress,
                sizeof(*Info)
            );
            CU_CHECK(CuResult, MemAlloc);
        }

        //
        // The coordinator's stack can go away before a failed upload
        // drains.
        //

        ASSERT(!DeviceContext->PendingGraphInfo);
        DeviceContext->PendingGraphInfo = malloc(sizeof(*Info));
        if (!DeviceContext->PendingGraphInfo) {
            Result = E_OUTOFMEMORY;
            goto Error;
        }
        CopyMemory(DeviceContext->PendingGraphInfo, Info, sizeof(*Info));
        CuResult = Cu->MemcpyHtoDAsync(DeviceContext->DeviceGraphInfoAddress,
                                       DeviceContext->PendingGraphInfo,
                                       sizeof(*Info),
                                       DeviceContext->Stream);

        CU_CHECK(CuResult, MemcpyHtoDAsync);

        //
        // Pop the context off this thread.
        //

        Result = PopChm02CallerContext(DeviceContext);
        if (FAILED(Result)) {
            return Result;
        }
    }

    return S_OK;

Error:

    PopChm02CallerContext(DeviceContext);
    return Result;
}

_Use_decl_annotations_
VOID
SolveChm02Graph(
    PGRAPH Graph
    )
{
    ULONG Index;
    HRESULT Result;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;

    //
    // The ordered worker can try each configured primary in turn, but
    // only before reserving the first attempt. GraphEnterSolvingLoop
    // counts each initial allocation failure and signals exhaustion.
    // Under memory pressure keep the same Philox order on the next
    // worker without asking the failed device for speculative storage.
    //

    for (Index = 1; ; Index++) {
        Result = EnterChm02SolvingLoop(Graph);
        if (Result != E_OUTOFMEMORY) {
            break;
        }

        //
        // GraphMemoryFailures is
        // reset on each pass, and a timeout or a peer's win can mask
        // an initial allocation failure in the final result.
        //

        InterlockedCompareExchange(&Runtime->DiscardPool, 1, 0);
        if (IsGraphInfoLoaded(Graph) ||
            !GraphShouldWeContinueTryingToSolve(Graph) ||
            !Runtime->Ordered || Context->Attempts ||
            Index >= Context->CuConcurrency) {
            break;
        }

        Runtime->UseBatch = FALSE;
        Graph = Context->CuSolveContexts->SolveContexts[Index].HostGraph;
    }

    //
    // Release remaining scratch after leaving the outer context so a
    // failed secondary activation cannot strand both frames. Recover
    // on this same thread before returning it to the pool. Attempt
    // exhaustion and a stop request end the loop successfully. The
    // coordinator reports cancellation and tears down failed solves.
    //

    if (SUCCEEDED(Result) && Runtime->Ordered) {
        Result = ReleaseChm02Batch(Runtime);
        if (!RestoreChm02WorkerFrame(&Runtime->BatchCaller)) {
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    }
    if (!IsChm02WorkerError(Graph, Result)) {
        return;
    }

    //
    // Publish cancellation through the error itself. Peers check it in
    // GraphShouldWeContinueTryingToSolve(). Leave the packed state alone
    // and let the last solver callback signal FailedEvent after they exit.
    //

    InterlockedCompareExchange(&Context->Chm02WorkerError, Result, S_OK);
}

//
// Match the multi-launch override. An empty or zero-prefixed value
// disables replay. On Windows consult the live process environment,
// including changes made by SetEnvironmentVariable after CRT startup.
//

static
BOOLEAN
IsChm02BatchVerificationEnabled(
    VOID
    )
{
    const char *Name = "PH_VERIFY_CUDA_BATCH";
#ifdef PH_WINDOWS
    DWORD Length;
    BOOLEAN Enabled;
    DWORD Size = GetEnvironmentVariableA(Name, NULL, 0);
    PCHAR Value;

    if (Size < 2) {
        return FALSE;
    }
    Value = (PCHAR)malloc(Size);
    if (!Value) {
        return FALSE;
    }
    Length = GetEnvironmentVariableA(Name, Value, Size);
    Enabled = (Length && Length < Size && *Value != '0');
    free(Value);
    return Enabled;
#else
    const char *Value = getenv(Name);

    return (Value && *Value && *Value != '0');
#endif
}

//
// A deterministic GPU-only solve has one owner of the reservation counter,
// the promotion graph and its spare. Even when a deadline or unavailable
// batch support forces scalar solving, keep that single owner. Multiple
// independent workers would commit attempts in completion order.
// Other modes continue to run their independent solver loops.
//

static
VOID
ResetChm02Batch(
    _Inout_ PPERFECT_HASH_CONTEXT Context
    )
{
    ULONG Index;
    ULONG Other;
    PPH_CU_DEVICE_CONTEXT Device;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;
    PPERFECT_HASH_TABLE Table = Context->Table;

    Runtime->Cursor = 0;
    Runtime->Available = 0;
    Runtime->Current = NULL;
    Runtime->DeviceCount = 0;
    Runtime->RankedSubset = FALSE;
    Runtime->ValidateBatch = FALSE;
    Runtime->Ordered = (BOOLEAN)(
        Context->CuConcurrency == Context->MaximumConcurrency &&
        Context->RngId == PerfectHashRngPhilox43210Id &&
        !Context->RngFlags.UseRandomStartSeed && !Context->UserSeeds &&
        (!Table->TableCreateParameters ||
         !Table->TableCreateParameters->Flags.HasSeedMaskCounts) &&
        IsGoodPerfectHashHashFunctionId(Table->HashFunctionId) &&
        !Runtime->LaunchOverrides &&
        !Runtime->CuPtxPath && !Runtime->CuCudaDevRuntimeLibPath &&
        !Chm02NeedsCpuGraph(Context->GpuGraphs[0], Runtime->GraphFlags) &&
        Table->Keys->NumberOfKeys.QuadPart >= 128 &&
        Table->Keys->NumberOfKeys.QuadPart <= (1u << 20)
    );

    //
    // Ordered attempts have one owner even with CuConcurrency > 1.
    // The other devices can screen candidates, but cannot race the
    // owner on a scalar fallback. When a solve deadline is active,
    // PrepareChm02Candidates keeps waves capped at PH_CU_MAX_CANDIDATES
    // and checks the deadline before every wave and candidate.
    //

    Runtime->UseBatch = FALSE;

    //
    // A shard must commit attempts in order even when only scalar
    // solving is available.
    //

    if (Table->CuAttemptStride && !Runtime->Ordered) {
        Runtime->Ordered = TRUE;
        return;
    }
    if (!Runtime->Ordered || !Runtime->LaunchBatch || !Runtime->MemoryInfo) {
        return;
    }

    //
    // Screen on each capable ordinal once, in caller order. The first
    // worker still owns promotion even if another device screens its rows.
    //

    for (Index = 0; Index < Runtime->NumberOfContexts; Index++) {
        Device = &Runtime->CuDeviceContexts->DeviceContexts[Index];
        if (!Device->Device->Attributes.CooperativeLaunch ||
            !Device->Device->Attributes.MultiprocessorCount) {
            continue;
        }

        for (Other = 0; Other < Runtime->DeviceCount; Other++) {
            if (Runtime->BatchDevices[Other]->Ordinal == Device->Ordinal) {
                break;
            }
        }
        if (Other == Runtime->DeviceCount) {
            Runtime->BatchDevices[Runtime->DeviceCount++] = Device;
            if (Runtime->DeviceCount == PH_CU_MAX_CANDIDATES) {
                break;
            }
        }
    }

    //
    // Diagnostic cross-check for false rejections. Run every committed row
    // through the original scalar CUDA implementation as well.
    //

    Runtime->ValidateBatch = IsChm02BatchVerificationEnabled();
    Runtime->UseBatch = (Runtime->DeviceCount != 0);
}

_Use_decl_annotations_
HRESULT
TryChm02FixedSeed1Contraction(
    PPERFECT_HASH_CONTEXT Context,
    PGRAPH_INFO Info,
    ULONGLONG SolveDeadlineMilliseconds,
    PVALUE_ARRAY OutSeedsArray,
    PULONG OutSeedValues,
    PULONGLONG OutContractionAttempts
    )
/*++

Routine Description:

    Runs the multi-GPU Fixed-Seed1 collision contraction search for classic
    power-of-two MultiplyShiftRX tables and populates a 3-seed VALUE_ARRAY
    on success so standard Chm02 can perform full Assign + Verify + Save.

Arguments:

    Context - Supplies the active PerfectHash context.

    Info - Supplies the prepared Chm02 graph info.

    SolveDeadlineMilliseconds - Supplies the GetTickCount64() deadline, or 0.

    OutSeedsArray - Receives the populated 3-element seed VALUE_ARRAY.

    OutSeedValues - Receives the winning (Seed1, Seed2, Seed3) triple.

    OutContractionAttempts - Receives the number of screened Seed2 attempts.

Return Value:

    S_OK - Winning seed triple found and written to OutSeedsArray.

    PH_I_SOLVE_TIMEOUT_EXPIRED - Solve deadline expired.

    PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED - MaxSolveAttempts budget exhausted.

    PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION - Exhausted search.

    PH_E_CTRL_C_PRESSED - Interrupted by Ctrl-C.

    PH_E_NOT_IMPLEMENTED - PerfectHashCuda lacks contraction export.

--*/
{
    HRESULT Result;
    ULONG Index;
    ULONG Other;
    ULONG DeviceCount = 0;
    ULONG Limit;
    LONG DeviceOrdinals[PH_CU_MAX_CANDIDATES];
    ULONGLONG NowMilliseconds;
    ULONGLONG BaseSeed;
    PPERFECT_HASH_TABLE Table = Context->Table;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;
    PPH_CU_DEVICE_CONTEXTS DeviceContexts;
    PH_CU_FIXED_SEED1_SEARCH Search;
    PH_CU_FIXED_SEED1_RESULT SearchResult;
#ifdef PH_WINDOWS
    PRTL Rtl = Context->Rtl;
#endif

    ZeroStructInline(Search);
    ZeroStructInline(SearchResult);
    ZeroMemory(OutSeedsArray, sizeof(*OutSeedsArray));
    OutSeedValues[0] = 0;
    OutSeedValues[1] = 0;
    OutSeedValues[2] = 0;
    *OutContractionAttempts = 0;

    if (!Runtime || !Runtime->SearchFixedSeed1Contraction ||
        !Runtime->CuDeviceContexts) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (CtrlCPressed) {
        return PH_E_CTRL_C_PRESSED;
    }

    DeviceContexts = Runtime->CuDeviceContexts;
    for (Index = 0;
         Index < (ULONG)DeviceContexts->NumberOfDeviceContexts;
         Index++) {
        LONG Ordinal = DeviceContexts->DeviceContexts[Index].Ordinal;

        for (Other = 0; Other < DeviceCount; Other++) {
            if (DeviceOrdinals[Other] == Ordinal) {
                break;
            }
        }
        if (Other == DeviceCount) {
            DeviceOrdinals[DeviceCount++] = Ordinal;
            if (DeviceCount == ARRAYSIZE(DeviceOrdinals)) {
                break;
            }
        }
    }
    if (DeviceCount == 0) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (SolveDeadlineMilliseconds != 0) {
        NowMilliseconds = GetTickCount64();
        if (NowMilliseconds >= SolveDeadlineMilliseconds) {
            return PH_I_SOLVE_TIMEOUT_EXPIRED;
        }
        Search.TimeoutMilliseconds =
            SolveDeadlineMilliseconds - NowMilliseconds;
    }

    if (Context->RngFlags.UseRandomStartSeed) {
        BaseSeed = GetTickCount64() ^
                   ((ULONGLONG)(ULONG_PTR)Context << 17);
    } else if (Context->RngFlags.UseDefaultStartSeed) {
        BaseSeed = RNG_DEFAULT_SEED;
    } else {
        BaseSeed = Context->RngSeed;
    }
    if (Context->RngSubsequence != 0) {
        BaseSeed ^= (Context->RngSubsequence * 0x9e3779b97f4a7c15ULL);
    }

    Limit = PhGraphAttemptLimit(Context);

    Search.SizeOfStruct = sizeof(Search);
    Search.NumberOfKeys = Table->Keys->NumberOfKeys.LowPart;
    Search.NumberOfVertices = Info->Dimensions.NumberOfVertices;
    Search.HashShift = Table->HashShift;
    Search.NumberOfDevices = DeviceCount;
    Search.BaseSeed = BaseSeed;
    //
    // PhGraphAttemptLimit() returns (~0U) (UNBOUNDED_GRAPH_SOLVING_ATTEMPTS)
    // when no explicit --MaxSolveAttempts budget was supplied. Map that
    // 32-bit sentinel to 0 (unbounded 64-bit) so multi-GPU contraction
    // searches are not truncated at 4.29B candidates.
    //

    Search.MaxAttempts = (Limit == (~0U)) ? 0ULL : (ULONGLONG)Limit;
    Search.HostKeys = (const ULONG *)Table->Keys->KeyArrayBaseAddress;
    Search.DeviceOrdinals = DeviceOrdinals;
    Search.StopFlag = &CtrlCPressed;

    SearchResult.SizeOfStruct = sizeof(SearchResult);

    Result = Runtime->SearchFixedSeed1Contraction(&Search, &SearchResult);
    *OutContractionAttempts = SearchResult.TotalAttempts;

    if (Result == S_OK && SearchResult.Found != 0) {
        OutSeedValues[0] = SearchResult.Seed1;
        OutSeedValues[1] = SearchResult.Seed2;
        OutSeedValues[2] = SearchResult.Seed3;
        OutSeedsArray->Values = OutSeedValues;
        OutSeedsArray->NumberOfValues = 3;
        OutSeedsArray->ValueSizeInBytes = sizeof(ULONG);
        return S_OK;
    }

    if (SearchResult.TotalAttempts > 0) {
        Context->Attempts = (LONGLONG)SearchResult.TotalAttempts;
        Context->FailedAttempts = (LONGLONG)SearchResult.TotalAttempts;
    }

    if (CtrlCPressed || Result == PH_E_CTRL_C_PRESSED) {
        return PH_E_CTRL_C_PRESSED;
    }
    if (Result == PH_I_SOLVE_TIMEOUT_EXPIRED) {
        return PH_I_SOLVE_TIMEOUT_EXPIRED;
    }
    if (Result == PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED) {
        return PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED;
    }
    if (Result == PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION ||
        Result == PH_S_GRAPH_SOLVING_STOPPED) {
        return PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION;
    }
    if (SUCCEEDED(Result)) {
        return PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION;
    }
    return Result;
}

_Use_decl_annotations_
VOID
ResetChm02GraphRolesAndSolveState(
    PPERFECT_HASH_CONTEXT Context
    )
/*++

Routine Description:

    Restore primary and spare graph roles before reusing a solve context.

--*/
{
    ULONG Index;
    ULONG NumberOfSolveContexts;
    PGRAPH PrimaryGraph;
    PGRAPH SpareGraph;
    PPH_CU_SOLVE_CONTEXT SolveContext;
    PPH_CU_SOLVE_CONTEXTS SolveContexts;

    ResetChm02Batch(Context);
    Context->Chm02WorkerError = S_OK;

    SolveContexts = Context->CuSolveContexts;
    if (SolveContexts != NULL && Context->GpuGraphs != NULL) {
        NumberOfSolveContexts = SolveContexts->NumberOfSolveContexts;
        for (Index = 0; Index < NumberOfSolveContexts; Index++) {
            SolveContext = &SolveContexts->SolveContexts[Index];
            if (Context->NumberOfGpuGraphs == (NumberOfSolveContexts * 2)) {
                PrimaryGraph = Context->GpuGraphs[Index * 2];
                SpareGraph = Context->GpuGraphs[(Index * 2) + 1];
                PrimaryGraph->Flags.IsSpare = FALSE;
                SpareGraph->Flags.IsSpare = TRUE;
                SolveContext->HostGraph = PrimaryGraph;
                SolveContext->HostSpareGraph = SpareGraph;
            } else if (Index < Context->NumberOfGpuGraphs) {
                PrimaryGraph = Context->GpuGraphs[Index];
                PrimaryGraph->Flags.IsSpare = FALSE;
                SolveContext->HostGraph = PrimaryGraph;
                SolveContext->HostSpareGraph = NULL;
            }
        }
    }

    if (Context->CpuGraphs != NULL && Context->NumberOfCpuGraphs > 0) {
        _Benign_race_begin_
        Context->SpareGraph = NULL;
        for (Index = 0; Index < Context->NumberOfCpuGraphs; Index++) {
            PrimaryGraph = Context->CpuGraphs[Index];
            if (PrimaryGraph == NULL) {
                continue;
            }
            if (Index >= Context->NumberOfCpuThreads) {
                PrimaryGraph->Flags.IsSpare = TRUE;
                Context->SpareGraph = PrimaryGraph;
            } else {
                PrimaryGraph->Flags.IsSpare = FALSE;
            }
        }
        _Benign_race_end_
    }
}

//
// The online and single-table argv wrappers bind their context to
// this thread. Finish teardown while errors can still prevent output.
// Direct callers and bulk creation can reuse a healthy solver pool.
//

static
BOOLEAN
ShouldReleaseChm02Pool(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    PPERFECT_HASH_TLS_CONTEXT Tls = PerfectHashTlsGetContext();

    return ((Tls && Tls->Context == Context &&
             !IsContextBulkCreate(Context)) ||
            (Context->CuRuntimeContext &&
             Context->CuRuntimeContext->DiscardPool));
}

//
// Even file preparation can truncate an existing table. After verification
// transfer the winner out of a retiring pool. Save callbacks only need the
// host graph, so free its device buffers while their context is still live.
//

_Use_decl_annotations_
HRESULT
PrepareChm02WinnerForFiles(
    PPERFECT_HASH_CONTEXT Context,
    PGRAPH Graph,
    PGRAPH *RetainedGraph
    )
{
    HRESULT Result;

    *RetainedGraph = NULL;
    if (!ShouldReleaseChm02Pool(Context)) {
        return S_OK;
    }

    if (Graph->Index >= Context->TotalNumberOfGraphs ||
        Context->GpuGraphs[Graph->Index] != Graph) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    Context->GpuGraphs[Graph->Index] = NULL;
    *RetainedGraph = Graph;
    if (IsCuGraph(Graph)) {
        ReleaseChm02GraphDeviceArrays(Graph);
    }

    Result = FinishChm02Solve(Context, S_OK);
    if (SUCCEEDED(Result)) {
        Context->SolvedContext = Graph;
    }
    return Result;
}

_Use_decl_annotations_
HRESULT
FinishChm02Solve(
    PPERFECT_HASH_CONTEXT Context,
    HRESULT Result
    )
/*++

Routine Description:

    Clears per-table pointers from context-owned Chm02 graphs before
    CreatePerfectHashTableImplChm02 returns. The next table in a bulk
    solve has its own keys object and filename. Preserve the first hard
    failure and report pool teardown errors before committing output.

--*/
{
    ULONG Index;
    PGRAPH Graph;
    HRESULT ReleaseResult;

    //
    // A failed launch can invalidate a solver pool, even when the
    // caller sees a translated error such as PH_E_TABLE_VERIFICATION_FAILED.
    // Drain pending winner copies in rundown. Discard the pool
    // after an allocation failure, including any remaining device keys
    // and CPU oracle storage, even when another worker succeeded.
    //

    if (FAILED(Result) ||
        ShouldReleaseChm02Pool(Context) ||
        Result == PH_I_OUT_OF_MEMORY ||
        Result == PH_I_CUDA_OUT_OF_MEMORY ||
        Result == PH_I_LOW_MEMORY ||
        Result == PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS) {
        Context->BestGraph = NULL;
        Context->SpareGraph = NULL;
        Context->SolvedContext = NULL;
        ReleaseResult = ReleaseChm02Pool(Context);
        return (FAILED(ReleaseResult) && SUCCEEDED(Result) ?
                ReleaseResult : Result);
    }

    if (Context->GpuGraphs == NULL) {
        return Result;
    }
    Context->CuRuntimeContext->Current = NULL;
    Context->CuRuntimeContext->Available = 0;
    Context->CuRuntimeContext->Cursor = 0;

    for (Index = 0; Index < Context->TotalNumberOfGraphs; Index++) {
        Graph = Context->GpuGraphs[Index];
        if (Graph != NULL) {
            Graph->Info = NULL;
            Graph->HostKeys = NULL;
            Graph->KeysFileName = NULL;
            RELEASE(Graph->Keys);
            if (Graph->CpuGraph != NULL) {
                Graph->CpuGraph->Info = NULL;
                Graph->CpuGraph->KeysFileName = NULL;
                RELEASE(Graph->CpuGraph->Keys);
            }
        }
    }

    return Result;
}

_Use_decl_annotations_
VOID
ReleaseChm02Graphs(
    PPERFECT_HASH_CONTEXT Context
    )
/*++

Routine Description:

    Releases all context-owned Chm02 GPU/CPU graph instances while the CUDA
    device contexts are still valid.

--*/
{
    ULONG Index;
    PGRAPH Graph;
    PALLOCATOR Allocator;

    if (Context == NULL || Context->GpuGraphs == NULL) {
        return;
    }

    for (Index = 0; Index < Context->TotalNumberOfGraphs; Index++) {
        Graph = Context->GpuGraphs[Index];
        if (Graph != NULL) {
            Graph->Info = NULL;
            if (Graph->CpuGraph != NULL) {
                Graph->CpuGraph->Info = NULL;
            }
            RELEASE(Context->GpuGraphs[Index]);
        }
    }

    Allocator = Context->Allocator;
    if (Allocator != NULL) {
        Allocator->Vtbl->FreePointer(Allocator, (PVOID *)&Context->GpuGraphs);
    } else {
        Context->GpuGraphs = NULL;
    }

    Context->CpuGraphs = NULL;
    Context->TotalNumberOfGraphs = 0;
    Context->NumberOfGpuGraphs = 0;
    Context->NumberOfCpuGraphs = 0;
}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

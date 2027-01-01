/*++

Copyright (c) 2020-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphCu.c

Abstract:

    This module implements a CUDA version of the original GRAPH module.

--*/

#include "stdafx.h"
#include "Chm02Private.h"

#ifndef PH_WINDOWS
#include <dlfcn.h>
#endif

//
// Forward decls.
//

_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphResetForAttempt(
    _In_ PGRAPH Graph,
    _In_ ULONGLONG ReservedAttempt
    );

_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphAddKeys3(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys
    );

_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphAddKeys16(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys
    );

_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphAssign16(
    _In_ PGRAPH Graph
    );

_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphIsAcyclic3(
    _In_ PGRAPH Graph
    );

_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphIsAcyclic16(
    _In_ PGRAPH Graph
    );

_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphAssign3(
    _In_ PGRAPH Graph
    );

_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphAssign16(
    _In_ PGRAPH Graph
    );

//
// COM scaffolding routines for initialization and rundown.
//

GRAPH_SET_INFO GraphCuSetInfo;
GRAPH_INITIALIZE GraphCuInitialize;

_Use_decl_annotations_
HRESULT
GraphCuInitialize(
    PGRAPH Graph
    )
/*++

Routine Description:

    Initializes a graph structure.  This is a relatively simple method that
    just primes the COM scaffolding.

Arguments:

    Graph - Supplies a pointer to a GRAPH structure for which initialization
        is to be performed.

Return Value:

    S_OK - Success.

    E_POINTER - Graph is NULL.

    E_UNEXPECTED - All other errors.

--*/
{
    HRESULT Result = S_OK;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TLS_CONTEXT TlsContext;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }

    Graph->SizeOfStruct = sizeof(*Graph);
    Graph->Flags.DebugCudaChm02 = IsPerfectHashCudaDebugEnabled();

    //
    // Create Rtl and Allocator components.
    //

    Result = Graph->Vtbl->CreateInstance(Graph,
                                         NULL,
                                         &IID_PERFECT_HASH_RTL,
                                         &Graph->Rtl);

    if (FAILED(Result)) {
        goto Error;
    }

    Result = Graph->Vtbl->CreateInstance(Graph,
                                         NULL,
                                         &IID_PERFECT_HASH_ALLOCATOR,
                                         &Graph->Allocator);

    if (FAILED(Result)) {
        goto Error;
    }

    Result = Graph->Vtbl->CreateInstance(Graph,
                                         NULL,
                                         &IID_PERFECT_HASH_RNG,
                                         PPV(&Graph->Rng));

    if (FAILED(Result)) {
        goto Error;
    }

    //
    // Set the IsCuGraph flag indicating we're a CUDA graph.
    //

    Graph->Flags.IsCuGraph = TRUE;

    //
    // Create an activity GUID to track this graph in ETW events.
    //

    Result = Graph->Rtl->Vtbl->GenerateRandomBytes(Graph->Rtl,
                                                   sizeof(Graph->Activity),
                                                   (PBYTE)&Graph->Activity);
    if (FAILED(Result)) {
        goto Error;
    }

    //
    // Load the items we need from the TLS context.
    //

    TlsContext = PerfectHashTlsEnsureContext();
    Table = TlsContext->Table;
    if (!Table) {
        return E_UNEXPECTED;
    }

    TableCreateFlags.AsULongLong = TlsContext->TableCreateFlags.AsULongLong;

    Graph->Context = Table->Context;
    Graph->HashFunctionId = TlsContext->Table->HashFunctionId;
    Graph->Flags.UsingAssigned16 = (
        Table->State.UsingAssigned16 != FALSE &&
        (Table->Keys == NULL ||
         Table->Keys->NumberOfKeys.QuadPart <= 0x7fffULL)
    );

    //
    // Keep a host oracle only for diagnostics or explicit validation
    // fallbacks. CPU workers own separate graphs in mixed pools.
    //

    if (Chm02NeedsCpuGraph(Graph, TableCreateFlags)) {
        Result = Graph->Vtbl->CreateInstance(Graph,
                                             NULL,
                                             &IID_PERFECT_HASH_GRAPH,
                                             PPV(&Graph->CpuGraph));
        if (FAILED(Result)) {
            goto Error;
        }
    }

    //
    // The shared vtable starts with GraphSetInfo. Keep any caller
    // override and specialize only this CUDA instance.
    //

    if (Graph->Vtbl->SetInfo == GraphSetInfo) {
        Graph->Vtbl->SetInfo = GraphCuSetInfo;
    }
    Graph->Vtbl->RegisterSolved = (IsUsingAssigned16(Graph) ?
                                    GraphRegisterSolved16 :
                                    GraphRegisterSolved);
    Graph->Vtbl->CalculateAssignedMemoryCoverage = GraphCuFinalizeCoverage;
    Graph->Vtbl->CalculateAssignedMemoryCoverageForKeysSubset =
        GraphCuFinalizeCoverage;

    //
    // We're done!  Indicate success and finish up.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}


static
VOID
ReleaseGraphCuHostArrays(
    _Inout_ PGRAPH Graph,
    _Inout_opt_ PPH_CU_HOST_ARRAYS Pending
    )
{
    ULONG Index;
    PALLOCATOR Allocator = Graph->Allocator;
    PASSIGNED_MEMORY_COVERAGE Coverage = &Graph->AssignedMemoryCoverage;
    PVOID *Addresses[] = {
        PPV(&Graph->Order),
        PPV(&Graph->Assigned),
        PPV(&Graph->CuDeviceGraphStaging),
        PPV(&Coverage->NumberOfAssignedPerPage),
        PPV(&Coverage->NumberOfAssignedPerCacheLine),
        PPV(&Coverage->NumberOfAssignedPerLargePage),
        PPV(&Coverage->SubsetHitsPerGpuSector),
        PPV(&Graph->EndpointLocalityScratch)
    };

    //
    // Free host buffers allocated from Graph->Allocator (which may reference
    // the process-wide GlobalAllocatorComponent singleton).  Note that
    // AssignedMemoryCoverage and Assigned16MemoryCoverage share identical
    // pointer offsets within their enclosing union on GRAPH, while
    // Graph->Vertices3 and Graph->VertexPairs are non-owning aliases of
    // Graph->CpuGraph's host allocations.
    //

    if (Allocator && Pending) {
        C_ASSERT(ARRAYSIZE(Addresses) == ARRAYSIZE(Pending->Addresses));
        ASSERT(!Pending->Allocator);
        Allocator->Vtbl->AddRef(Allocator);
        Pending->Allocator = Allocator;
        for (Index = 0; Index < ARRAYSIZE(Addresses); Index++) {
            Pending->Addresses[Index] = *Addresses[Index];
            *Addresses[Index] = NULL;
        }
    } else if (Allocator) {
        for (Index = 0; Index < ARRAYSIZE(Addresses); Index++) {
            Allocator->Vtbl->AlignedFreePointer(Allocator, Addresses[Index]);
        }
    }

    Graph->EndpointSubsetEdges = NULL;
    Graph->Vertices3 = NULL;
    Graph->VertexPairs = NULL;
    Graph->Flags.IsInfoLoaded = FALSE;
    Graph->LastLoadedNumberOfVertices = 0;
}

_Use_decl_annotations_
VOID
ReleaseChm02GraphDeviceArrays(
    PGRAPH Graph
    )
{
    PCU Cu;
    CU_RESULT CuResult;
    PPERFECT_HASH_CONTEXT Context;
    PPH_CU_DEVICE_CONTEXT DeviceContext;

    //
    // Sanity check structure size.
    //

    ASSERT(Graph->SizeOfStruct == sizeof(*Graph));

    //
    // Free pure device-memory solver buffers if allocated on a valid device
    // context.
    //

    DeviceContext = NULL;
    Context = Graph->Context;
    if (Context == NULL && Graph->Info != NULL) {
        Context = Graph->Info->Context;
    }

    if (Context != NULL) {
        Cu = Context->Cu;

        if (Graph->CuSolveContext &&
            Graph->CuSolveContext->DeviceContext &&
            Graph->CuSolveContext->DeviceContext->Context) {
            DeviceContext = Graph->CuSolveContext->DeviceContext;
        }

        if (Cu &&
            DeviceContext != NULL &&
            (Graph->CuDeviceOrder != NULL ||
             Graph->CuDeviceAssigned != NULL ||
             Graph->CuDeviceVertices3 != NULL ||
             Graph->CuDeviceVertexPairs != NULL ||
             Graph->PeeledVertices != NULL ||
             Graph->CuVertexLocks != NULL ||
             Graph->CuEdgeLocks != NULL)) {

            CU_DEVICE_POINTER Buffers[7];
            BOOLEAN Drained = FALSE;

            //
            // Clear graph aliases now. If we cannot enter the primary,
            // the device record still owns every allocation.
            //

#define TAKE_DEVICE_ARRAY(Index, Name)                       \
            Buffers[Index] = (CU_DEVICE_POINTER)Graph->Name; \
            Graph->Name = NULL

            TAKE_DEVICE_ARRAY(0, CuDeviceOrder);
            TAKE_DEVICE_ARRAY(1, CuDeviceAssigned);
            TAKE_DEVICE_ARRAY(2, CuDeviceVertices3);
            TAKE_DEVICE_ARRAY(3, CuDeviceVertexPairs);
            TAKE_DEVICE_ARRAY(4, PeeledVertices);
            TAKE_DEVICE_ARRAY(5, CuVertexLocks);
            TAKE_DEVICE_ARRAY(6, CuEdgeLocks);

#undef TAKE_DEVICE_ARRAY

            if (PushChm02RundownContext(DeviceContext, 2)) {
                CuResult = DrainChm02RundownStream(DeviceContext, &Drained);
                if (CU_FAILED(CuResult)) {
                    CU_ERROR(GraphCuRundown_StreamSynchronize, CuResult);
                    DeviceContext->RundownFailed = TRUE;
                }

                if (Drained) {
                    ReleaseChm02Retry(&DeviceContext->Retry);
                }
                if (Drained || !DeviceContext->MemoryPool) {
                    FreeChm02Buffers(DeviceContext,
                                     ARRAYSIZE(Buffers),
                                     Buffers);
                }

                if (FAILED(PopChm02CallerContext(DeviceContext))) {
                    DeviceContext->RundownFailed = TRUE;
                }
            }

            //
            // A failed push or wait can leave a transfer in flight.
            // The graph may already be at refcount zero. Keep its
            // arrays and allocator in the primary or spare slot until
            // the device confirms completion. A failed detach also
            // prevents publication of a retained file winner.
            //

            if (!Drained) {
                ASSERT(Graph->CuDeviceIndex == 1 || Graph->CuDeviceIndex == 2);
                ReleaseGraphCuHostArrays(
                    Graph,
                    &DeviceContext->PendingHost[Graph->CuDeviceIndex - 1]
                );
            }
        }
    }

    Graph->CuSolveContext = NULL;
}

GRAPH_RUNDOWN GraphCuRundown;

_Use_decl_annotations_
VOID
GraphCuRundown(
    PGRAPH Graph
    )
/*++

Routine Description:

    Release all resources associated with a graph.

Arguments:

    Graph - Supplies a pointer to a GRAPH structure for which rundown is to
        be performed.

Return Value:

    None.

--*/
{
    if (Graph->CuSolveContext) {
        ReleaseChm02GraphDeviceArrays(Graph);
    }

    ReleaseGraphCuHostArrays(Graph, NULL);

    //
    // Release applicable COM references.
    //

    RELEASE(Graph->Rtl);
    RELEASE(Graph->Allocator);
    RELEASE(Graph->Rng);
    RELEASE(Graph->Keys);
    RELEASE(Graph->CpuGraph);

    return;
}

//
// Main interface entry points.
//

//
// Older modules assume the first 512 keys and wide vertex pairs. Check
// for the general probe and coverage support before selecting a layout.
//

static
BOOLEAN
GraphCuSupportsGeneralSubset(
    _In_ PCU Cu
    )
{
    PCSTR Name = "GraphCuSupportsGeneralSubset";

#ifdef PH_WINDOWS
    return GetProcAddress(Cu->PerfectHashCudaModule, Name) != NULL;
#else
    if (!dlsym(Cu->PerfectHashCudaModule, Name)) {
        (VOID)dlerror();
        return FALSE;
    }
    return TRUE;
#endif
}

static
BOOLEAN
GraphCuHasRankableProbes(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    PKEYS_SUBSET Subset = Context->KeysSubset;

    return (Subset && Subset->Values && Subset->NumberOfValues &&
            Subset->NumberOfValues <= PH_CU_MAX_RANK_SUBSET_KEYS &&
            Context->FixedAttempts &&
            Context->FixedAttempts <= PH_CU_MAX_RANK_SUBSET_ATTEMPTS);
}

//
// Shared preparation reserves wide elements for the legacy CPU subset
// histogram. Once the single CUDA worker and its module are known, use
// ordinary table sizing for the composite predicate. The coordinator
// sets info before launching either graph. Reapply the original bank
// options so alignment and cache skew use the emitted element size.
//

static
HRESULT
GraphCuPrepareSubsetLayout(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH_INFO Info
    )
{
    PPERFECT_HASH_CONTEXT Context = Info->Context;
    PPERFECT_HASH_TABLE Table = Context->Table;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS Params = Table->TableCreateParameters;
    PH_FAST_RANGE_OPTIONS Banks = { 0 };
    ULONGLONG Requested = 0;
    ULONG Index;
    HRESULT Result = S_OK;

    if (!BestMemoryCoverageForKeysSubset(Context) ||
        !GraphCuHasRankableProbes(Context) ||
        Context->BestCoverageType !=
            BestCoverageTypeLowestGpuSectorsThenCacheLinesId ||
        Context->MaximumConcurrency != 1 ||
        Table->GraphImpl != 3 ||
        Table->TableCreateFlags.DoNotTryUseHash16Impl ||
        Table->TableCreateFlags.UseKeyDeltaPreFilter ||
        Table->TableCreateFlags.TuneBestGraph ||
        Context->BestGraphShortlistCount || Runtime->CuPtxPath ||
        Runtime->CuCudaDevRuntimeLibPath ||
        Chm02NeedsCpuGraph(Graph, Runtime->GraphFlags) ||
        Table->Keys->NumberOfKeys.QuadPart > 65536 ||
        (!Table->State.UsingFastRange &&
         (Table->Keys->NumberOfKeys.LowPart > 32767 ||
          Info->Dimensions.NumberOfVertices > 65536)) ||
        !GraphCuSupportsGeneralSubset(Context->Cu)) {
        return S_OK;
    }

    if (Table->State.UsingFastRange) {
        for (Index = 0; Params && Index < Params->NumberOfElements; Index++) {
            PPERFECT_HASH_TABLE_CREATE_PARAMETER Param = &Params->Params[Index];

            switch ((ULONG)Param->Id) {
                case TableCreateParameterTableElementsId:
                    Requested = Param->AsULongLong;
                    break;
                case TableCreateParameterFastRangeBank1RatioId:
                    Banks.Ratio1 = Param->AsDouble;
                    break;
                case TableCreateParameterFastRangeBank2RatioId:
                    Banks.Ratio2 = Param->AsDouble;
                    break;
                case TableCreateParameterFastRangeBank1ElementsId:
                    Banks.Elements1 = Param->AsULong;
                    break;
                case TableCreateParameterFastRangeBank2ElementsId:
                    Banks.Elements2 = Param->AsULong;
                    break;
                case TableCreateParameterFastRangeAsymmetryPresetId:
                    Banks.Preset = Param->AsULong;
                    break;
            }
        }
        if (Requested % (2 * NUM_ASSIGNED16_PER_CACHE_LINE)) {
            return S_OK;
        }
        Table->RequestedNumberOfTableElements.QuadPart = Requested;
    }

    Context->State.BestMemoryCoverageForKeysSubset = FALSE;
    if (Table->State.UsingFastRange) {
        Result = PhChm01InitializeFastRangeBanks(Table, &Banks);
    }
    if (SUCCEEDED(Result)) {
        Result = PrepareGraphInfoChm02(Table, Info);
    }
    Context->State.BestMemoryCoverageForKeysSubset = TRUE;
    if (FAILED(Result)) {
        return Result;
    }

    //
    // Keep the solver dimensions for assignment tracing. In mixed
    // mode it scans ULONGs even though the subset kernel groups probes
    // by the emitted USHORT size. Only widen the hit counters, since
    // visits need not be bounded by the number of elements per line.
    //

    Info->NumberOfAssignedPerPageSizeInBytes =
        Info->AssignedArrayNumberOfPages * sizeof(ULONG);
    Info->NumberOfAssignedPerLargePageSizeInBytes =
        Info->AssignedArrayNumberOfLargePages * sizeof(ULONG);
    Info->NumberOfAssignedPerCacheLineSizeInBytes =
        Info->AssignedArrayNumberOfCacheLines * sizeof(ULONG);
    Info->SubsetHitsPerGpuSectorSizeInBytes =
        Info->AssignedArrayNumberOfGpuSectors * sizeof(ULONG);
    return S_OK;
}

//
// This optimization requires a fixed, deterministic objective. Keep the
// ordinary registration order for targets, progress limits, diagnostics
// and tuning. Older modules only know how to score a fixed prefix.
// Even a matching graph shape cannot establish which probes they score.
//

static
BOOLEAN
GraphCuHasFixedSubsetObjective(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    PPERFECT_HASH_TABLE Table = Context->Table;

    if (Context->MaximumConcurrency != 1 ||
        !FindBestMemoryCoverage(Context) ||
        (Context->BestCoverageType !=
            BestCoverageTypeLowestGpuSectorsThenCacheLinesId &&
         Context->BestCoverageType !=
            BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId) ||
        !GraphCuHasRankableProbes(Context) ||
        Context->TargetNumberOfSolutions || Context->BestCoverageAttempts ||
        Context->MaxNumberOfEqualBestGraphs ||
        IsLookingForBestCoverageTargetValue(Context) ||
        Context->BestGraphShortlistCount || Table->CuAttemptStride ||
        Table->TableCreateFlags.TuneBestGraph) {
        return FALSE;
    }

    return TRUE;
}

static
BOOLEAN
CanRankChm02Subset(
    _In_ PGRAPH Graph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;

    return (Graph->Attempt == 1 && Runtime->RankSubset &&
            Runtime->Ordered && !Runtime->ValidateBatch &&
            !Context->Table->MaxSolveTimeInSeconds &&
            Runtime->DeviceCount == 1 &&
            GraphCuHasFixedSubsetObjective(Context) &&
            GraphCuSupportsGeneralSubset(Context->Cu));
}

//
// Match the diagnostic override in ResetChm02Batch, including changes
// made to the process environment after the Windows CRT was initialized.
//

static
BOOLEAN
GraphCuVerifySubsetBatch(
    VOID
    )
{
    PCSTR Name = "PH_VERIFY_CUDA_BATCH";
#ifdef PH_WINDOWS
    DWORD Size = GetEnvironmentVariableA(Name, NULL, 0);
    DWORD Length;
    BOOLEAN Enabled;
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
    PCSTR Value = getenv(Name);

    return (Value && *Value && *Value != '0');
#endif
}

//
// The ordinary ordered batch has a key-count crossover. Ranking only
// needs storage proportional to the probes and a single peel row. Allow
// this one worker to opt in outside that range, with the same seed and
// device restrictions as ResetChm02Batch. Leave validation runs alone.
//

static
VOID
GraphCuEnableSubsetBatch(
    _In_ PGRAPH Graph,
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;
    PPERFECT_HASH_TABLE Table = Context->Table;
    PPH_CU_DEVICE_CONTEXT Device;

    if (Runtime->Ordered || !Runtime->RankSubset || !Runtime->LaunchBatch ||
        !Runtime->MemoryInfo || Table->MaxSolveTimeInSeconds ||
        !GraphCuHasFixedSubsetObjective(Context) ||
        Context->CuConcurrency != 1 ||
        Context->RngId != PerfectHashRngPhilox43210Id ||
        Context->RngFlags.UseRandomStartSeed || Context->UserSeeds ||
        (Table->TableCreateParameters &&
         Table->TableCreateParameters->Flags.HasSeedMaskCounts) ||
        !IsGoodPerfectHashHashFunctionId(Table->HashFunctionId) ||
        Runtime->LaunchOverrides || Runtime->CuPtxPath ||
        Runtime->CuCudaDevRuntimeLibPath ||
        Chm02NeedsCpuGraph(Graph, Runtime->GraphFlags) ||
        GraphCuVerifySubsetBatch() ||
        !GraphCuSupportsGeneralSubset(Context->Cu)) {
        return;
    }
    Device = Graph->CuSolveContext->DeviceContext;
    if (!Device->Device->Attributes.CooperativeLaunch ||
        !Device->Device->Attributes.MultiprocessorCount) {
        return;
    }

    Runtime->BatchDevices[0] = Device;
    Runtime->DeviceCount = 1;
    Runtime->ValidateBatch = FALSE;
    Runtime->Ordered = TRUE;
    Runtime->UseBatch = TRUE;
}

_Use_decl_annotations_
HRESULT
GraphCuSetInfo(
    PGRAPH Graph,
    PGRAPH_INFO Info
    )
/*++

Routine Description:

    Registers information about a graph with an individual graph instance.
    Called once before solving.

Arguments:

    Graph - Supplies a pointer to the graph instance.

    Info - Supplies a pointer to the graph info instance.

Return Value:

    S_OK - Success.

    E_POINTER - Graph or Info were NULL.

--*/
{
    HRESULT Result;
    PPERFECT_HASH_CONTEXT Context;

    //
    // Validate the current table on every solve, including pool reuse.
    // The coordinator sets info on the CPU oracle separately.
    //

    Result = GraphSetInfo(Graph, Info);
    if (FAILED(Result)) {
        return Result;
    }

    Context = Info->Context;
    if (Context && Context->CuRuntimeContext && Context->GpuGraphs &&
        Graph == Context->GpuGraphs[0]) {
        Result = GraphCuPrepareSubsetLayout(Graph, Info);
        if (FAILED(Result)) {
            return Result;
        }
        GraphCuEnableSubsetBatch(Graph, Context);
    }
    return S_OK;
}

static
CU_RESULT
GraphCuSyncHostGraphToDevice(
    _In_ PGRAPH Graph,
    _In_ PCU Cu,
    _In_ PGRAPH DeviceGraph,
    _In_ CU_STREAM Stream
    )
{
    PRTL Rtl;
    PGRAPH Staging;

    Rtl = Graph->Rtl;
    Staging = Graph->CuDeviceGraphStaging;
    ASSERT(Staging != NULL);

    CopyMemory(Staging, Graph, Graph->SizeOfStruct);
    Staging->Order = (PLONG)Graph->CuDeviceOrder;
    Staging->Assigned = (PASSIGNED)Graph->CuDeviceAssigned;
    Staging->Vertices3 = (PVERTEX3)Graph->CuDeviceVertices3;
    Staging->VertexPairs = (PVERTEX_PAIR)Graph->CuDeviceVertexPairs;

    return Cu->MemcpyHtoDAsync((CU_DEVICE_POINTER)DeviceGraph,
                               Staging,
                               Graph->SizeOfStruct,
                               Stream);
}

//
// The worker has the graph's device current. Drain any outstanding
// accesses before reloading a graph or abandoning a partial load.
//

static
HRESULT
ReleaseGraphCuDeviceArrays(
    _Inout_ PGRAPH Graph
    )
{
    CU_RESULT CuResult;
    PPH_CU_DEVICE_CONTEXT Device = Graph->CuSolveContext->DeviceContext;
    PCU Cu = Device->Cu;

    if (Graph->CuDeviceOrder != NULL ||
        Graph->CuDeviceAssigned != NULL ||
        Graph->CuDeviceVertices3 != NULL ||
        Graph->CuDeviceVertexPairs != NULL ||
        Graph->PeeledVertices != NULL ||
        Graph->CuVertexLocks != NULL ||
        Graph->CuEdgeLocks != NULL) {

        CuResult = Cu->StreamSynchronize(Graph->CuSolveContext->Stream);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(StreamSynchronize, CuResult);
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    }

#define FREE_EXISTING_CUDA_ARRAY(Field)                                     \
    if (Graph->Field != NULL) {                                             \
        CuResult = FreeChm02Buffer(Device,                                  \
                                    (CU_DEVICE_POINTER)Graph->Field);       \
        Graph->Field = NULL;                                                \
        if (CU_FAILED(CuResult)) {                                          \
            CU_ERROR(ReleaseGraphCuDeviceArrays_MemFree_##Field, CuResult); \
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;                        \
        }                                                                   \
    }

    FREE_EXISTING_CUDA_ARRAY(CuDeviceOrder);
    FREE_EXISTING_CUDA_ARRAY(CuDeviceAssigned);
    FREE_EXISTING_CUDA_ARRAY(CuDeviceVertices3);
    FREE_EXISTING_CUDA_ARRAY(CuDeviceVertexPairs);
    FREE_EXISTING_CUDA_ARRAY(PeeledVertices);
    FREE_EXISTING_CUDA_ARRAY(CuVertexLocks);
    FREE_EXISTING_CUDA_ARRAY(CuEdgeLocks);

#undef FREE_EXISTING_CUDA_ARRAY

    return S_OK;
}

//
// Recreate only on retry. Give the oracle its own heap as in pool
// initialization. Workers must not replace the shared hash JIT.
//

static
HRESULT
RecreateGraphCuOracle(
    _Inout_ PGRAPH Graph
    )
{
    HRESULT Result;
    PERFECT_HASH_TLS_CONTEXT Local;
    PPERFECT_HASH_TLS_CONTEXT Tls = PerfectHashTlsGetOrSetContext(&Local);
    PERFECT_HASH_TLS_CONTEXT Saved = *Tls;

    TlsContextDisableGlobalAllocator(Tls);
    Tls->Flags.CustomAllocatorDetailsPresent = TRUE;
    Tls->HeapCreateFlags = HEAP_NO_SERIALIZE;
    Tls->HeapMinimumSize = 0;
    Tls->Table = Graph->Context->Table;
    Tls->TableCreateFlags = Tls->Table->TableCreateFlags;
    Tls->TableCreateFlags.TryUseJitHashFunction = FALSE;

    Result = Graph->Vtbl->CreateInstance(Graph,
                                         NULL,
                                         &IID_PERFECT_HASH_GRAPH,
                                         PPV(&Graph->CpuGraph));
    *Tls = Saved;
    PerfectHashTlsClearContextIfActive(&Local);
    if (FAILED(Result)) {
        return Result;
    }

    Graph->CpuGraph->Context = Graph->Context;
    return Graph->CpuGraph->Vtbl->SetInfo(Graph->CpuGraph, Graph->Info);
}

//
// The device always uses implementation 3. Keep the shared size zero
// for implementation 1 and 2 CPU workers, which allocate adjacency lists
// instead of a Vertices3 array and use the sizes in GRAPH_INFO to reset.
// PrepareGraphInfoChm01 enables 16-bit vertices only for implementation
// 3. In that case Vertices3SizeInBytes already includes the narrow size.
// The adjacency-list fallback below therefore always uses 32-bit IDs.
//

static
SIZE_T
GraphCuVertexBytes(
    _In_ PGRAPH_INFO Info
    )
{
    if (Info->Vertices3SizeInBytes) {
        return (SIZE_T)Info->Vertices3SizeInBytes;
    }
    return ALIGN_UP_YMMWORD(
        sizeof(VERTEX3) * (SIZE_T)Info->Dimensions.NumberOfVertices
    );
}

//
// Keep the probe order, including duplicates. The immutable edge map lives
// beyond both peeling frontiers. A probe absent from the table has no edge.
// For that case stage the probe pairs with the current seeds on each draw.
// The registration bounds need the same distinct counts in either case.
//

static
HRESULT
GraphCuPrepareEndpointSubset(
    _Inout_ PGRAPH Graph
    )
{
    PALLOCATOR Allocator = Graph->Allocator;
    PKEYS_SUBSET Subset = Graph->Context->KeysSubset;
    PCU Cu = Graph->Context->Cu;
    ULONG Count = Subset->NumberOfValues;
    PULONG Keys = (PULONG)Graph->HostKeys;
    ULONG Index;
    ULONG Low;
    ULONG High;
    ULONG Middle;
    ULONG Key;
    ULONG Bit;
    PULONG Map;
    PULONG Seen;
    CU_RESULT Result;
    BOOLEAN Missing = FALSE;
    SIZE_T Words = ((SIZE_T)Graph->NumberOfKeys + 31) / 32;

    Words = max(Words, (SIZE_T)Count);
    if (Words > SIZE_MAX / sizeof(ULONG) ||
        Count > SIZE_MAX / sizeof(ULONG) - Words) {
        return E_OUTOFMEMORY;
    }
    Map = Allocator->Vtbl->AlignedMalloc(Allocator,
                                         (Words + Count) * sizeof(ULONG),
                                         YMMWORD_ALIGNMENT);
    if (!Map) {
        return E_OUTOFMEMORY;
    }
    //
    // Retain the transfer source through rundown if the stream fails.
    //

    Graph->EndpointLocalityScratch = Map;
    Seen = Map + Count;
    memset(Seen, 0, Words * sizeof(ULONG));
    for (Index = 0; Index < Count; Index++) {
        Key = Subset->Values[Index];
        Low = 0;
        High = Graph->NumberOfKeys;
        while (Low < High) {
            Middle = Low + ((High - Low) >> 1);
            if (Keys[Middle] < Key) {
                Low = Middle + 1;
            } else {
                High = Middle;
            }
        }
        if (Low < Graph->NumberOfKeys && Keys[Low] == Key) {
            Map[Index] = Low;
            Bit = 1u << (Low & 31u);
            if (!(Seen[Low >> 5] & Bit)) {
                Seen[Low >> 5] |= Bit;
                Graph->DistinctSubsetEdges++;
                Graph->MaximumDistinctProbes++;
            }
        } else {
            Missing = TRUE;
            if (!Index || Key != Subset->Values[Index - 1]) {
                Graph->MaximumDistinctProbes++;
            }
        }
    }

    Graph->EndpointSubsetEdges = (PULONG)(
        (PBYTE)Graph->CuVertexLocks + CU_COVERAGE_SCRATCH_BYTES(Graph->Info)
    );
    if (Missing) {
        return S_OK;
    }

    Result = Cu->MemcpyHtoDAsync((CU_DEVICE_POINTER)Graph->EndpointSubsetEdges,
                                 Map,
                                 (SIZE_T)Count * sizeof(ULONG),
                                 Graph->CuSolveContext->Stream);
    if (CU_SUCCEEDED(Result)) {
        Result = Cu->StreamSynchronize(Graph->CuSolveContext->Stream);
    }
    if (CU_FAILED(Result)) {
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }
    Allocator->Vtbl->AlignedFreePointer(Allocator,
                                        &Graph->EndpointLocalityScratch);
    return S_OK;
}

GRAPH_LOAD_INFO GraphCuLoadInfo;

_Use_decl_annotations_
HRESULT
GraphCuLoadInfo(
    PGRAPH Graph
    )
/*++

Routine Description:

    This routine is called by graph solving worker threads prior to attempting
    any solving; it is responsible for initializing the graph structure and
    allocating the necessary buffers required for graph solving, using the sizes
    indicated by the info structure previously set by the main thread via
    SetInfo().

Arguments:

    Graph - Supplies a pointer to the graph instance.

Return Value:

    S_OK - Success.

    E_POINTER - Graph was NULL.

    E_OUTOFMEMORY - Out of memory.

    PH_E_GRAPH_NO_INFO_SET - No graph information has been set for this graph.

    PH_E_GRAPH_INFO_ALREADY_LOADED - Graph information has already been loaded
        for this graph.

--*/
{
    PCU Cu;
    PRTL Rtl;
    HRESULT Result;
    PVOID Allocation;
    BOOLEAN WantAssigned16;
    BOOLEAN MapSubset;
    ULONGLONG ScratchBytes;
    CU_RESULT CuResult;
    PGRAPH SpareGraph = NULL;
    PGRAPH DeviceGraph;
    PGRAPH_INFO Info;
    PCWSTR KeysFileName;
    PALLOCATOR Allocator;
    PPERFECT_HASH_KEYS Keys;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_CONTEXT Context;
    PPH_CU_SOLVE_CONTEXT SolveContext;
    PPH_CU_DEVICE_CONTEXT DeviceContext;
    PTABLE_INFO_ON_DISK TableInfoOnDisk;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED16_MEMORY_COVERAGE Coverage16;
    PASSIGNED_PAGE_COUNT NumberOfAssignedPerPage;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    PASSIGNED_LARGE_PAGE_COUNT NumberOfAssignedPerLargePage;
    PASSIGNED_CACHE_LINE_COUNT NumberOfAssignedPerCacheLine;
    PULONG SubsetHitsPerGpuSector;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }

    if (!IsGraphInfoSet(Graph)) {
        return PH_E_GRAPH_NO_INFO_SET;
    } else if (IsGraphInfoLoaded(Graph)) {
        return PH_E_GRAPH_INFO_ALREADY_LOADED;
    } else {
        Info = Graph->Info;
    }

    //
    // Sanity check the graph size is correct.
    //

    ASSERT(sizeof(*Graph) == Info->SizeOfGraphStruct);
    ASSERT(Graph->SizeOfStruct == sizeof(GRAPH));

    //
    // Initialize aliases.
    //

    Context = Info->Context;
    Cu = Context->Cu;
    Rtl = Context->Rtl;
    Allocator = Graph->Allocator;
    Table = Context->Table;
    TableInfoOnDisk = Table->TableInfoOnDisk;
    TableCreateFlags.AsULongLong = Table->TableCreateFlags.AsULongLong;
    SolveContext = Graph->CuSolveContext;
    DeviceContext = SolveContext->DeviceContext;

    //
    // Set the relevant graph fields based on the provided info.
    //

    Graph->Context = Context;
    Graph->NumberOfSeeds = Table->TableInfoOnDisk->NumberOfSeeds;
    Graph->HostKeys = (PKEY)Table->Keys->KeyArrayBaseAddress;
    Graph->NumberOfKeys = Table->Keys->NumberOfKeys.LowPart;

    Graph->ThreadId = GetCurrentThreadId();
    Graph->ThreadAttempt = 0;

    Graph->EdgeMask = Table->IndexMask;
    Graph->VertexMask = Table->HashMask;
    Graph->EdgeCount = Table->NumberOfEdges;
    Graph->Bank1Vertices = Table->Bank1Elements;
    Graph->MaskFunctionId = Info->Context->MaskFunctionId;

    Graph->Flags.Paranoid = IsParanoid(Table);
    Graph->Flags.FindBestGraph = FindBestGraph(Context);
    Graph->Flags.AlwaysRespectCuKernelRuntimeLimit =
        (TableCreateFlags.AlwaysRespectCuKernelRuntimeLimit != FALSE);

    CopyInline(&Graph->Dimensions,
               &Info->Dimensions,
               sizeof(Graph->Dimensions));

    WantAssigned16 = (
        (Table->State.UsingAssigned16 != FALSE) &&
        ((Info->Dimensions.NumberOfVertices - 1) <= 0x0000ffff) &&
        (Info->Dimensions.NumberOfEdges <= 0x00008000) &&
        (Graph->NumberOfKeys <= 0x00007fff)
    );
    Graph->Flags.UsingAssigned16 = WantAssigned16;
    Graph->Vtbl->RegisterSolved = (WantAssigned16 ?
                                    GraphRegisterSolved16 :
                                    GraphRegisterSolved);

    //
    // Wire up the keys pointer and file name buffer pointer.
    //

    Keys = Context->Table->Keys;

    if (Keys->File && Keys->File->Path && Keys->File->Path->FileName.Buffer) {
        KeysFileName = Keys->File->Path->FileName.Buffer;
    } else {
        static const WCHAR InMemoryKeysFileName[] = L"<memory>";
        KeysFileName = InMemoryKeysFileName;
    }

    if (Graph->Keys != NULL) {
        ASSERT(Graph->Keys == Keys);
        ASSERT(Graph->KeysFileName == KeysFileName);
    } else {
        Graph->Keys = Context->Table->Keys;
        Graph->Keys->Vtbl->AddRef(Keys);
        Graph->KeysFileName = KeysFileName;
    }

    Result = S_OK;

    //
    // GPU graphs are always v3.
    //

    Graph->Impl = 3;

    //
    // CUDA-specific fields.
    //

    Graph->DeviceKeys = DeviceContext->KeysBaseAddress;

    Graph->CuDeviceAttributes = DeviceContext->DeviceAttributes;
    Graph->CuGraphInfo = (PGRAPH_INFO)DeviceContext->DeviceGraphInfoAddress;

    //
    // The worker holds this context for the entire solving loop.
    //

    if (Graph == SolveContext->HostGraph && IsCudaDebugGraph(Graph)) {
        CU_DEVICE ActiveDevice;
        ULONG Solver = (ULONG)(SolveContext -
                                Context->CuSolveContexts->SolveContexts);
        CuResult = Cu->CtxGetDevice(&ActiveDevice);
        CU_CHECK(CuResult, CtxGetDevice);
        fprintf(stderr, "[Chm02] Worker %u CUDA device %d\n",
                (unsigned)Solver, (int)ActiveDevice);
    }

    if (SolveContext->HostSpareGraph == NULL) {
        DeviceGraph = SolveContext->DeviceGraph;
        Graph->CuHostGraph = Graph;
        Graph->CuDeviceGraph = DeviceGraph;
    } else {
        if (Graph == SolveContext->HostGraph) {
            DeviceGraph = SolveContext->DeviceGraph;
            Graph->CuHostGraph = Graph;
            Graph->CuDeviceGraph = DeviceGraph;

            SpareGraph = SolveContext->HostSpareGraph;
            Graph->CuHostSpareGraph = SpareGraph;
            Graph->CuDeviceSpareGraph = SolveContext->DeviceSpareGraph;

            ASSERT(SpareGraph->CuHostGraph == NULL ||
                   SpareGraph->CuHostGraph == Graph);
            ASSERT(SpareGraph->CuHostSpareGraph == NULL ||
                   SpareGraph->CuHostSpareGraph == SpareGraph);
            ASSERT(SpareGraph->CuDeviceGraph == NULL ||
                   SpareGraph->CuDeviceGraph == SolveContext->DeviceSpareGraph);
            ASSERT(SpareGraph->CuDeviceSpareGraph == NULL ||
                   SpareGraph->CuDeviceSpareGraph == SolveContext->DeviceSpareGraph);

            SpareGraph->CuHostGraph = Graph;
            SpareGraph->CuHostSpareGraph = SpareGraph;
            // Keep the device descriptor with this graph when it becomes best.
            SpareGraph->CuDeviceGraph = SolveContext->DeviceSpareGraph;
            SpareGraph->CuDeviceSpareGraph = SolveContext->DeviceSpareGraph;
        } else {
            DeviceGraph = Graph->CuDeviceGraph;
            ASSERT(Graph->CuHostGraph != NULL);
            ASSERT(Graph->CuHostSpareGraph == Graph);
            ASSERT(Graph->CuDeviceGraph != NULL);
            ASSERT(Graph->CuDeviceSpareGraph != NULL);
        }
    }

    ASSERT(DeviceGraph != NULL);

    ReleaseChm02Retry(&DeviceContext->Retry);
    Result = ReleaseGraphCuDeviceArrays(Graph);
    if (FAILED(Result)) {
        goto Error;
    }

    if (!Graph->CpuGraph && Chm02NeedsCpuGraph(Graph, TableCreateFlags)) {
        Result = RecreateGraphCuOracle(Graph);
        if (FAILED(Result)) {
            goto Error;
        }
    }

    CuResult = ReleaseChm02BatchScratch(DeviceContext);
    CU_CHECK(CuResult, MemFree);

    if (!Graph->CuDeviceGraphStaging) {
        Graph->CuDeviceGraphStaging = (PGRAPH)(
            Allocator->Vtbl->AlignedMalloc(
                Allocator,
                sizeof(*Graph->CuDeviceGraphStaging) +
                    CU_ENDPOINT_STAGING_BYTES,
                YMMWORD_ALIGNMENT
            )
        );
        if (!Graph->CuDeviceGraphStaging) {
            Result = E_OUTOFMEMORY;
            goto Error;
        }
    }

#define ALLOC_DEVICE_BYTES(Field, Bytes)                              \
    ASSERT(Graph->Field == NULL);                                     \
    CuResult = AllocateChm02Buffer(                                   \
        DeviceContext,                                                \
        (PCU_DEVICE_POINTER)&Graph->Field,                            \
        (SIZE_T)(Bytes)                                               \
    );                                                                \
    if (CU_FAILED(CuResult)) {                                        \
        Graph->Field = NULL;                                          \
        CU_ERROR(GraphCuLoadInfo_MemAlloc_##Field##_Array, CuResult); \
        if (CuResult == CUDA_ERROR_OUT_OF_MEMORY) {                   \
            Result = PH_E_CUDA_OUT_OF_MEMORY;                         \
        } else {                                                      \
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;                \
        }                                                             \
        goto Error;                                                   \
    }

    //
    // Allocate all GPU solver arrays in device memory so
    // coherent NVLink-C2C platforms (e.g. Grace-Blackwell GB300) place them in
    // HBM3e rather than pinning backing pages in host LPDDR5X via
    // CU_MEM_ATTACH_HOST.  Host-accessible Order and Assigned buffers live in
    // Graph->Allocator memory.  Assigned is materialized for the winner or
    // on demand by a tracing reader.
    //

#define ALLOC_PURE_DEVICE_ARRAY(Field, SizeName)           \
    ALLOC_DEVICE_BYTES(Field, Info->SizeName##SizeInBytes)

    ALLOC_PURE_DEVICE_ARRAY(CuDeviceOrder, Order);
    ALLOC_PURE_DEVICE_ARRAY(CuDeviceAssigned, Assigned);
    ALLOC_DEVICE_BYTES(CuDeviceVertices3, GraphCuVertexBytes(Info));
    ALLOC_PURE_DEVICE_ARRAY(CuDeviceVertexPairs, VertexPairs);
    ALLOC_PURE_DEVICE_ARRAY(PeeledVertices, PeeledVertices);
    CU_ENDPOINT_HOST(Graph)->ScoredAttempt = 0;
    CU_ENDPOINT_HOST(Graph)->NeedsDtlb = FALSE;
    ScratchBytes = CU_COVERAGE_SCRATCH_BYTES(Info);
    if (Graph->EndpointLocalityScratch) {
        Allocator->Vtbl->AlignedFreePointer(Allocator,
                                            &Graph->EndpointLocalityScratch);
    }
    Graph->EndpointSubsetEdges = NULL;
    Graph->DistinctSubsetEdges = 0;
    Graph->MaximumDistinctProbes = 0;
    MapSubset = Context->KeysSubset &&
        (Info->EndpointLocalityScratchSizeInBytes ||
         (BestMemoryCoverageForKeysSubset(Context) &&
          Table->State.UsingAssigned16));
    if (MapSubset) {
        ScratchBytes += (ULONGLONG)Context->KeysSubset->NumberOfValues *
                        sizeof(VERTEX_PAIR);
    }
    if (ScratchBytes > SIZE_MAX) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }
    ALLOC_DEVICE_BYTES(CuVertexLocks, ScratchBytes);
    if (MapSubset) {
        Result = GraphCuPrepareEndpointSubset(Graph);
        if (FAILED(Result)) {
            goto Error;
        }
    }
    ALLOC_PURE_DEVICE_ARRAY(CuEdgeLocks, CuEdgeLocks);

#undef ALLOC_DEVICE_BYTES
#undef ALLOC_PURE_DEVICE_ARRAY

//
// Preserve the previous allocation on failure so rundown can release it.
//

#define RESIZE_HOST_ARRAY(Owner, Name, Type)          \
    if (!(Owner)->Name) {                             \
        Allocation = Allocator->Vtbl->AlignedMalloc(  \
            Allocator,                                \
            (SIZE_T)Info->Name##SizeInBytes,          \
            YMMWORD_ALIGNMENT                         \
        );                                            \
    } else {                                          \
        Allocation = Allocator->Vtbl->AlignedReAlloc( \
            Allocator,                                \
            (Owner)->Name,                            \
            (SIZE_T)Info->Name##SizeInBytes,          \
            YMMWORD_ALIGNMENT                         \
        );                                            \
    }                                                 \
    if (!Allocation) {                                \
        Result = E_OUTOFMEMORY;                       \
        goto Error;                                   \
    }                                                 \
    (Owner)->Name = (Type)Allocation

    if (Graph->CpuGraph) {
        RESIZE_HOST_ARRAY(Graph, Order, PLONG);
    }
    if (Chm02NeedsHostAssigned(Graph)) {
        RESIZE_HOST_ARRAY(Graph, Assigned, PASSIGNED);
    } else if (Graph->Assigned) {
        Allocator->Vtbl->AlignedFreePointer(Allocator, PPV(&Graph->Assigned));
    }

    Graph->Flags.Vertices3Dirty = TRUE;
    Graph->Flags.CoverageDirty = FALSE;

    //
    // Check to see if we're in "first graph wins" mode, and have also been
    // asked to skip memory coverage information.  If so, we can jump straight
    // to the finalization step.
    //

    if (FirstSolvedGraphWinsAndSkipMemoryCoverage(Context)) {
        Graph->Flags.WantsAssignedMemoryCoverage = FALSE;
        Graph->Flags.WantsAssignedMemoryCoverageForKeysSubset = FALSE;
        goto Finalize;
    }

    Graph->Flags.WantsAssignedMemoryCoverageForKeysSubset =
        BestMemoryCoverageForKeysSubset(Context);
    Graph->Flags.WantsAssignedMemoryCoverage =
        !BestMemoryCoverageForKeysSubset(Context);

    //
    // Fill out the assigned memory coverage structure and allocate host
    // coverage arrays.
    //

    if (!IsUsingAssigned16(Graph)) {

        Coverage = &Graph->AssignedMemoryCoverage;

        RESIZE_HOST_ARRAY(Coverage,
                          NumberOfAssignedPerPage,
                          PASSIGNED_PAGE_COUNT);
        RESIZE_HOST_ARRAY(Coverage,
                          NumberOfAssignedPerCacheLine,
                          PASSIGNED_CACHE_LINE_COUNT);
        RESIZE_HOST_ARRAY(Coverage,
                          NumberOfAssignedPerLargePage,
                          PASSIGNED_LARGE_PAGE_COUNT);

        if (Info->SubsetHitsPerGpuSectorSizeInBytes > 0) {
            RESIZE_HOST_ARRAY(Coverage, SubsetHitsPerGpuSector, PULONG);
        }

        NumberOfAssignedPerPage = Coverage->NumberOfAssignedPerPage;
        NumberOfAssignedPerLargePage = Coverage->NumberOfAssignedPerLargePage;
        NumberOfAssignedPerCacheLine = Coverage->NumberOfAssignedPerCacheLine;
        SubsetHitsPerGpuSector = Coverage->SubsetHitsPerGpuSector;

        ZeroStructPointer(Coverage);

        Coverage->TotalNumberOfPages = Info->AssignedArrayNumberOfPages;
        Coverage->TotalNumberOfLargePages =
            Info->AssignedArrayNumberOfLargePages;
        Coverage->TotalNumberOfCacheLines =
            Info->AssignedArrayNumberOfCacheLines;
        Coverage->TotalNumberOfGpuSectors =
            Info->AssignedArrayNumberOfGpuSectors;
        Coverage->TotalNumberOfGpuCacheLines =
            Info->AssignedArrayNumberOfGpuCacheLines;

        Coverage->NumberOfAssignedPerPage = NumberOfAssignedPerPage;
        Coverage->NumberOfAssignedPerLargePage = NumberOfAssignedPerLargePage;
        Coverage->NumberOfAssignedPerCacheLine = NumberOfAssignedPerCacheLine;
        Coverage->SubsetHitsPerGpuSector = SubsetHitsPerGpuSector;

        ZeroMemory(Coverage->NumberOfAssignedPerPage,
                   (SIZE_T)Info->NumberOfAssignedPerPageSizeInBytes);
        ZeroMemory(Coverage->NumberOfAssignedPerLargePage,
                   (SIZE_T)Info->NumberOfAssignedPerLargePageSizeInBytes);
        ZeroMemory(Coverage->NumberOfAssignedPerCacheLine,
                   (SIZE_T)Info->NumberOfAssignedPerCacheLineSizeInBytes);
        if (Coverage->SubsetHitsPerGpuSector != NULL &&
            Info->SubsetHitsPerGpuSectorSizeInBytes > 0) {
            ZeroMemory(Coverage->SubsetHitsPerGpuSector,
                       (SIZE_T)Info->SubsetHitsPerGpuSectorSizeInBytes);
        }

    } else {

        Coverage16 = &Graph->Assigned16MemoryCoverage;

        RESIZE_HOST_ARRAY(Coverage16,
                          NumberOfAssignedPerPage,
                          PASSIGNED_PAGE_COUNT);
        RESIZE_HOST_ARRAY(Coverage16,
                          NumberOfAssignedPerCacheLine,
                          PASSIGNED_CACHE_LINE_COUNT);
        RESIZE_HOST_ARRAY(Coverage16,
                          NumberOfAssignedPerLargePage,
                          PASSIGNED_LARGE_PAGE_COUNT);

        if (Info->SubsetHitsPerGpuSectorSizeInBytes > 0) {
            RESIZE_HOST_ARRAY(Coverage16, SubsetHitsPerGpuSector, PULONG);
        }
        NumberOfAssignedPerPage = Coverage16->NumberOfAssignedPerPage;
        NumberOfAssignedPerLargePage = Coverage16->NumberOfAssignedPerLargePage;
        NumberOfAssignedPerCacheLine = Coverage16->NumberOfAssignedPerCacheLine;
        SubsetHitsPerGpuSector = Coverage16->SubsetHitsPerGpuSector;

        ZeroStructPointer(Coverage16);

        Coverage16->TotalNumberOfPages = Info->AssignedArrayNumberOfPages;
        Coverage16->TotalNumberOfLargePages =
            Info->AssignedArrayNumberOfLargePages;
        Coverage16->TotalNumberOfCacheLines =
            Info->AssignedArrayNumberOfCacheLines;
        Coverage16->TotalNumberOfGpuSectors =
            Info->AssignedArrayNumberOfGpuSectors;
        Coverage16->TotalNumberOfGpuCacheLines =
            Info->AssignedArrayNumberOfGpuCacheLines;

        Coverage16->NumberOfAssignedPerPage = NumberOfAssignedPerPage;
        Coverage16->NumberOfAssignedPerLargePage = NumberOfAssignedPerLargePage;
        Coverage16->NumberOfAssignedPerCacheLine = NumberOfAssignedPerCacheLine;
        Coverage16->SubsetHitsPerGpuSector = SubsetHitsPerGpuSector;

        ZeroMemory(Coverage16->NumberOfAssignedPerPage,
                   (SIZE_T)Info->NumberOfAssignedPerPageSizeInBytes);
        ZeroMemory(Coverage16->NumberOfAssignedPerLargePage,
                   (SIZE_T)Info->NumberOfAssignedPerLargePageSizeInBytes);
        ZeroMemory(Coverage16->NumberOfAssignedPerCacheLine,
                   (SIZE_T)Info->NumberOfAssignedPerCacheLineSizeInBytes);
    }

#undef RESIZE_HOST_ARRAY

    //
    // Intentional follow-on to Finalize.
    //

Finalize:

    ASSERT(Result == S_OK);

    //
    // Upload the shared subset map once, into the spare's unused tail.
    // A single graph owns its own map.  Neither case requires extra VRAM.
    //

    Graph->Vtbl->CalculateAssignedMemoryCoverageForKeysSubset =
        GraphCuFinalizeCoverage;
    if (!SpareGraph && WantsAssignedMemoryCoverageForKeysSubset(Graph) &&
        !Table->State.UsingAssigned16) {
        Result = Cu->AssignedCoverage(Graph, CuCoveragePrepare);
        if (Result == S_FALSE) {
            Graph->Vtbl->CalculateAssignedMemoryCoverageForKeysSubset =
                GraphCalculateAssignedMemoryCoverageForKeysSubset;
            Result = S_OK;
        } else if (SUCCEEDED(Result)) {
            Result = Cu->AssignedCoverage(Graph, CuCoverageUpload);
        }
        if (FAILED(Result)) {
            goto Error;
        }
    }

    if (Graph->CpuGraph) {
        Result = Graph->CpuGraph->Vtbl->LoadInfo(Graph->CpuGraph);
        if (FAILED(Result)) {
            PH_ERROR(GraphCuLoadInfo_CpuGraph_LoadInfo, Result);
            goto Error;
        }
        Graph->Vertices3 = Graph->CpuGraph->Vertices3;
        Graph->VertexPairs = Graph->CpuGraph->VertexPairs;
    }

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Convert the CUDA out-of-memory error code to the corresponding HRESULT,
    // if applicable.
    //

    if (Result == PH_E_CUDA_OUT_OF_MEMORY) {
        Result = E_OUTOFMEMORY;
    }

    //
    // Intentional follow-on to End.
    //

End:

    if (SUCCEEDED(Result) &&
        FindBestGraph(Context) &&
        Graph == SolveContext->HostGraph)
    {

        //
        // Best-coverage workers can switch graphs repeatedly. Other workers
        // only need a spare after retaining their first winner.
        //

        ASSERT(SolveContext->HostSpareGraph != Graph);
        ASSERT(SolveContext->HostSpareGraph == Graph->CuHostSpareGraph);
        Result = GraphCuLoadInfo(SpareGraph);
        if (SUCCEEDED(Result)) {
            Graph->Vtbl->CalculateAssignedMemoryCoverageForKeysSubset =
                SpareGraph->Vtbl->CalculateAssignedMemoryCoverageForKeysSubset;
        }
    }

    //
    // Publish only after the oracle and any required spare have loaded.
    //

    if (SUCCEEDED(Result)) {
        Graph->Flags.IsInfoLoaded = TRUE;
        Graph->LastLoadedNumberOfVertices = Graph->NumberOfVertices;
        return Result;
    }

    //
    // Another worker can still solve the table. The pool is discarded
    // after all workers and output callbacks finish.
    // Both graphs belong to this worker during its initial load, even
    // if the recursive spare load failed midway. A lazy spare load after
    // a win must leave the retained winner intact.
    //

    if (Result == E_OUTOFMEMORY && Graph == SolveContext->HostGraph) {
        if (FAILED(ReleaseGraphCuDeviceArrays(Graph)) ||
            (SpareGraph && FAILED(ReleaseGraphCuDeviceArrays(SpareGraph)))) {
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
        ReleaseGraphCuHostArrays(Graph, NULL);
        RELEASE(Graph->CpuGraph);
        if (SpareGraph) {
            ReleaseGraphCuHostArrays(SpareGraph, NULL);
            RELEASE(SpareGraph->CpuGraph);
        }
    }

    return Result;

}

//
// Reserve one attempt per independent Chm02 solver. An exhausted worker
// retires without stopping its peers. The last worker signals completion.
//

static
HRESULT
TryReserveChm02Attempt(
    _Inout_ PGRAPH Graph
    )
{
    ULONG Limit;
    LONGLONG Attempts;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;

    for (;;) {
#ifdef PH_WINDOWS
        Attempts = InterlockedCompareExchange64(&Context->Attempts, 0, 0);
#else
        Attempts = __atomic_load_n(&Context->Attempts, __ATOMIC_RELAXED);
#endif
        if (Context->FixedAttempts && Attempts >= Context->FixedAttempts) {
            return PH_S_FIXED_ATTEMPTS_REACHED;
        }
        if (Context->MaxAttempts && Attempts >= Context->MaxAttempts) {
            return PH_S_MAX_ATTEMPTS_REACHED;
        }

#ifdef PH_LINUX
        //
        // One ordered worker admits each wave. Finish already queued work
        // and let actual exhaustion take precedence over a concurrent win.
        // Scalar fallback admits a single attempt on every iteration.
        //

        if (Context->Table->BulkBound &&
            Attempts < Context->MaxSolveAttempts &&
            Context->CuRuntimeContext->Cursor ==
                Context->CuRuntimeContext->Available) {
            PPH_BULK_BOUND Bound = Context->Table->BulkBound;

            Bound->Wave = __atomic_load_n(Bound->Winner, __ATOMIC_ACQUIRE);
            if (Bound->Wave &&
                GetSeedAttempt(Context->Table, Attempts + 1) >= Bound->Wave) {
                Bound->Stop = Bound->Wave;
                return PH_S_STOP_GRAPH_SOLVING;
            }
        }
#endif

        Limit = PhGraphAttemptLimit(Context);
        if (Limit && Attempts >= Limit) {
            return PH_S_GRAPH_SOLVING_STOPPED;
        }

#ifdef PH_WINDOWS
        if (InterlockedCompareExchange64(&Context->Attempts,
                                          Attempts + 1,
                                          Attempts) == Attempts) {
#else
        if (__atomic_compare_exchange_n(&Context->Attempts,
                                        &Attempts,
                                        Attempts + 1,
                                        FALSE,
                                        __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED)) {
#endif
            Graph->Attempt = (ULONGLONG)Attempts + 1;
            return S_OK;
        }
    }
}

_Use_decl_annotations_
HRESULT
ReserveChm02Attempt(
    PGRAPH Graph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    HRESULT Result;

    if (!GraphHasSolutionLimit(Context)) {
        return TryReserveChm02Attempt(Graph);
    }

    //
    // Chm02 reserves directly from Attempts. Close admission when GraphSolve
    // counts the limiting solution, before the winner finishes assignment.
    //

    EnterCriticalSection(&Context->SolveLimitCriticalSection);
    if (PhLoadSolverCounter(&Context->FinishedCount) >=
        Context->TargetNumberOfSolutions) {
        Result = PH_S_GRAPH_SOLVING_STOPPED;
    } else {
        Result = TryReserveChm02Attempt(Graph);
    }
    LeaveCriticalSection(&Context->SolveLimitCriticalSection);
    return Result;
}


//
// Each resident candidate needs one packed degree and neighbor sum per
// vertex. Limit simultaneous rows to 32K vertices per SM and at most a
// quarter of available memory. Reuse those rows across up to eight rounds
// of the same grid. Reserve S_FALSE for a safe scalar retry.
//

static
HRESULT
SubmitChm02Candidates(
    _In_ PGRAPH Graph,
    _Inout_ PPH_CU_DEVICE_CONTEXT Device,
    _In_ PPH_CU_RUNTIME_CONTEXT Runtime,
    _Inout_ PPH_CU_BATCH Batch,
    _In_ ULONG RankBudget,
    _Inout_ PULONG Winner
    )
{
    PCU Cu = Device->Cu;
    HRESULT Result;
    CU_RESULT CuResult;
    SIZE_T FreeBytes;
    SIZE_T TotalBytes;
    SIZE_T Size;
    SIZE_T PerRow;
    SIZE_T RankBytes = 0;
    SIZE_T ResultBytes;
    ULONG Rows;
    ULONG MinimumRows;
    ULONG Sms;
    BOOLEAN Grow;
    CU_DEVICE_POINTER Scratch;
    CU_DEVICE_POINTER Previous;
    PPH_CU_LAUNCH_BATCH Launch;

    //
    // A long search can amortize a larger allocation. The previous wave
    // has drained and its prefix is on the host. Keep the original scratch
    // until its replacement is tracked. Under pressure, continue with
    // the original capacity without retrying on every wave.
    //

    PerRow = (SIZE_T)Batch->NumberOfVertices * sizeof(ULONGLONG);
    if (RankBudget) {
        RankBytes = PH_CU_RANK_SUBSET_BYTES(
            RankBudget, Graph->Context->KeysSubset->NumberOfValues
        );
    }
    Grow = (Device->BatchScratch && !Device->TriedWideBatch &&
            Batch->Width > PH_CU_MAX_CANDIDATES);
    if (!Device->BatchScratch || Grow) {
        Device->TriedWideBatch = Grow;
        ResultBytes = Grow ? sizeof(Device->BatchResults) :
                             PH_CU_BATCH_RESULT_BYTES;
        MinimumRows = Grow ? PH_CU_MAX_CANDIDATES : 1u;
        Sms = Device->Device->Attributes.MultiprocessorCount;
        Rows = min(max(Batch->Width, Batch->Rows),
                   Grow ? PH_CU_MAX_WIDE_ROWS : PH_CU_MAX_CANDIDATES);
        if (Grow) {
            Rows = (ULONG)min(Rows, (ULONGLONG)Sms * 32768 /
                                    Batch->NumberOfVertices);
        } else {
            while (Rows > 1 &&
                   (ULONGLONG)Batch->NumberOfVertices * Rows >
                       (ULONGLONG)Sms * 32768) {
                Rows = (Rows + 1) >> 1;
            }
        }

        CuResult = Runtime->MemoryInfo(&FreeBytes, &TotalBytes);
        CU_CHECK(CuResult, MemGetInfo);

        //
        // Reserve result records first, then fit whole rows. Keep the
        // original allocation if the replacement cannot hold 32 rows.
        //

        Size = FreeBytes / 4;
        Rows = Size > ResultBytes ?
               (ULONG)min(Rows, (Size - ResultBytes) / PerRow) : 0;

        //
        // Reuse the tracked degree rows for scores and probe values before
        // peeling. Small graphs may need more space for scores than rows.
        // Keep the ordinary allocation available under memory pressure.
        //

        if (Size < ResultBytes || RankBytes > Size - ResultBytes) {
            RankBytes = 0;
            RankBudget = 0;
        }
        while (Rows >= MinimumRows) {
            if (PerRow > (SIZE_MAX - ResultBytes) / Rows ||
                RankBytes > SIZE_MAX - ResultBytes) {
                return S_FALSE;
            }
            Size = max(PerRow * Rows, RankBytes) + ResultBytes;
            CuResult = AllocateChm02Buffer(Device, &Scratch, Size);
            if (CuResult == CUDA_ERROR_OUT_OF_MEMORY) {
                if (RankBytes > PerRow * Rows) {
                    RankBytes = 0;
                    RankBudget = 0;
                    continue;
                }
                if (Rows == MinimumRows) {
                    break;
                }
                Rows = max(MinimumRows, Rows >> 1);
                continue;
            }
            CU_CHECK(CuResult, MemAlloc);
            Previous = Device->BatchScratch;
            Device->BatchScratch = Scratch;
            Device->BatchBytes = Size;
            Device->WideBatch = Grow;
            if (Previous) {
                CuResult = FreeChm02Buffer(Device, Previous);
                CU_CHECK(CuResult, MemFree);
            }
            break;
        }
    }
    if (!Device->BatchScratch) {
        return S_FALSE;
    }

    //
    // A device may accept fewer than its share, including after another
    // device dropped out. Advance the ordered prefix by actual work only.
    //

    ResultBytes = Device->WideBatch ? sizeof(Device->BatchResults) :
                                      PH_CU_BATCH_RESULT_BYTES;
    Rows = (ULONG)((Device->BatchBytes - ResultBytes) / PerRow);
    if (!Rows) {
        return S_FALSE;
    }
    if (!Device->WideBatch) {
        Batch->Width = min(Batch->Width, PH_CU_MAX_CANDIDATES);
    }
    Batch->Rows = min(Batch->Width, Rows);
    Batch->Width = min(Batch->Width, Rows * 8);
    if (Batch->Width * sizeof(PH_CU_CANDIDATE) > ResultBytes ||
        ResultBytes + Batch->Rows * PerRow > Device->BatchBytes) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    Batch->Keys = (PULONG)Device->KeysBaseAddress;
    Batch->Results = (PPH_CU_CANDIDATE)Device->BatchScratch;
    Batch->Vertices = (PVOID)(Device->BatchScratch + ResultBytes);

    if (RankBudget && RankBytes <= Device->BatchBytes - ResultBytes) {
        Result = Runtime->RankSubset(Graph,
                                     Batch,
                                     Device->Stream,
                                     RankBudget,
                                     Device->BatchResults,
                                     Winner);
        if (Result == S_OK) {
            if (!*Winner || *Winner > RankBudget ||
                Device->BatchResults[0].Deleted != Batch->NumberOfKeys) {
                return PH_E_INVARIANT_CHECK_FAILED;
            }
            Device->BatchWidth = 1;
            return S_OK;
        }
        if (Result != S_FALSE) {
            return Result;
        }
        MAYBE_STOP_GRAPH_SOLVING(Graph);
    }

    Device->BatchWidth = Batch->Width;
    if (Batch->Reserved) {
        Launch = Runtime->LaunchShardBatch;
    } else {
        Launch = Batch->Width > PH_CU_MAX_CANDIDATES ?
                 Runtime->LaunchWideBatch : Runtime->LaunchBatch;
    }
    Result = Launch(Batch, Device->Stream);
    if (Result == PH_E_NOT_IMPLEMENTED) {
        return S_FALSE;
    }
    if (Result != S_OK && SUCCEEDED(Result)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

Error:
    return Result;
}

//
// A small pageable transfer can wait for its stream. Submit all kernels
// before starting any copy. Drain every submitted stream on partial failure
// and keep the result records private until the entire prefix is available.
//

static
HRESULT
CollectChm02Candidates(
    _Inout_ PPH_CU_DEVICE_CONTEXT Device,
    _Inout_ PPH_CU_CALLER_FRAME Caller,
    _In_ BOOLEAN Copy
    )
{
    HRESULT Result = S_OK;
    PCU Cu = Device->Cu;
    CU_RESULT CuResult;

    CuResult = PushChm02Context(Device, Caller);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(CtxPushCurrent, CuResult);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    if (Copy) {
        CuResult = Cu->MemcpyDtoHAsync(
            Device->BatchResults,
            Device->BatchScratch,
            Device->BatchWidth * sizeof(PH_CU_CANDIDATE),
            Device->Stream
        );
        if (CU_FAILED(CuResult)) {
            CU_ERROR(MemcpyDtoHAsync, CuResult);
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    }

    CuResult = Cu->StreamSynchronize(Device->Stream);
    if (CU_FAILED(CuResult)) {
        if (Copy) {
            Device->PendingBatch = TRUE;
        }
        CU_ERROR(StreamSynchronize, CuResult);
        Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    if (FAILED(PopChm02Context(Device, Caller))) {
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }
    return Result;
}

//
// The first attempt has already been reserved. Bound speculation by the
// remaining attempt budget. Only subsequent
// successful calls to ReserveChm02Attempt can consume the tail. Thus an
// early winner, target, timeout or cancellation discards unused work.
//

static
HRESULT
PrepareChm02Candidates(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result = S_OK;
    HRESULT WaitResult;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PPERFECT_HASH_TABLE Table = Context->Table;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;
    PCU Cu = Context->Cu;
    PPH_CU_DEVICE_CONTEXT Device;
    CU_RESULT CuResult;
    PPH_CU_CALLER_FRAME Caller = &Runtime->BatchCaller;
    PPH_CU_DEVICE_CONTEXTS Group = Runtime->CuDeviceContexts;
    ULONG Index;
    ULONG RankBudget = 0;
    ULONG Winner = 0;
    ULONG Issued = 0;
    ULONG Launched = 0;
    ULONG Capacity;
    ULONG Limit;
    ULONG Width = PH_CU_MAX_CANDIDATES;
    ULONG Count = Runtime->DeviceCount;
    ULONGLONG First = Graph->Attempt;
    ULONGLONG Total = First - 1;
    PH_CU_BATCH Batch = { 0 };

    Runtime->Available = 0;
    Runtime->Cursor = 0;

    MAYBE_STOP_GRAPH_SOLVING(Graph);

    //
    // V1 and V2 advance logical attempts by one. Fall back to ordered
    // scalar draws before allocating any scratch in an older library.
    //

    if (Table->CuAttemptStride && !Runtime->LaunchShardBatch) {
        return S_FALSE;
    }
    if (CanRankChm02Subset(Graph)) {
        RankBudget = Context->FixedAttempts;
    }
    if (!Graph->NumberOfVertices ||
        (!RankBudget && Graph->NumberOfVertices > (1u << 22)) ||
        Graph->NumberOfSeeds > ARRAYSIZE(Batch.SeedMasks)) {
        return S_FALSE;
    }

    //
    // Widen long searches at this size. Ranked searches keep their
    // paired Philox subsequences and consume solutions in attempt order.
    // A full 64-row replacement uses at most 16 MiB per device.
    //

    if (First > PH_CU_WIDEN_AFTER_ATTEMPTS && Runtime->LaunchWideBatch &&
        !Table->MaxSolveTimeInSeconds &&
        (FirstSolvedGraphWinsAndSkipMemoryCoverage(Context) ||
         FindBestMemoryCoverage(Context)) &&
        IsGraphFastRange(Graph) &&
        Graph->NumberOfVertices <= PH_CU_MAX_WIDE_VERTICES) {
        Width = PH_CU_MAX_WIDE_CANDIDATES;

        //
        // Splitting one packet across many devices can leave each
        // below the scratch upgrade threshold. Give each a full
        // packet, then cap the entire wave by the remaining budget.
        // Preserve the existing schedule for shards and larger pools.
        //

        if (!Table->CuAttemptStride &&
            Count > 1 && Count <= PH_CU_MAX_WIDE_DEVICES) {
            Width *= Count;
        }
    }

    Limit = PhGraphAttemptLimit(Context);
    if (Limit && Width > Limit - Total) {
        Width = (ULONG)(Limit - Total);
    }

#ifdef PH_LINUX
    //
    // Use the same snapshot that admitted First. Every candidate must
    // precede the observed winner in the original one-based sequence.
    //

    if (Table->BulkBound && Table->BulkBound->Wave) {
        ULONGLONG Start = GetSeedAttempt(Table, First);
        ULONGLONG Remaining = Table->BulkBound->Wave - 1 - Start;
        ULONGLONG Allowed = 1 + Remaining / Table->CuAttemptStride;

        if (Width > Allowed) {
            Width = (ULONG)Allowed;
        }
    }
#endif

    //
    // Size the initial allocation for this pass's bounded wave, even
    // when the first-winner policy starts by issuing fewer candidates.
    //

    Capacity = Width;
    if (FirstSolvedGraphWins(Context)) {
        if (First <= 8) {
            Width = min(Width, 8u);
        } else if (First <= 24) {
            Width = min(Width, 16u);
        }
    }
    Count = min(Count, Width);
    if (!Count) {
        return S_FALSE;
    }

    Batch.SizeOfStruct = sizeof(Batch);
    Batch.Seed = Context->RngFlags.UseDefaultStartSeed ?
                 RNG_DEFAULT_SEED : Context->RngSeed;
    Batch.Offset = Context->RngOffset;
    Batch.Reserved = Table->CuAttemptStride;
    Batch.Stride = Table->CuAttemptStride;
    if (!Batch.Stride) {
        Batch.Stride = FirstSolvedGraphWinsAndSkipMemoryCoverage(Context) ?
                       1 : 2;
    }
    Batch.HashFunctionId = Table->HashFunctionId;
    Batch.HashShift = Table->HashShift;
    Batch.NumberOfSeeds = Graph->NumberOfSeeds;
    Batch.NumberOfKeys = Graph->NumberOfKeys;
    Batch.NumberOfVertices = Graph->NumberOfVertices;
    Batch.Bank1Vertices = Graph->Bank1Vertices;
    Batch.VertexMask = Graph->VertexMask;
    Batch.Normalize = !IsDisableOddSeeds(Table);
    Batch.Bipartite = Table->State.UsingBipartite;
    Batch.FastRange = IsGraphFastRange(Graph);
    if (Context->SeedMasks) {
        CopyInline(Batch.SeedMasks, &Context->SeedMasks->Mask1,
                   Batch.NumberOfSeeds * sizeof(ULONG));
    }

    while (Launched < Count) {
        ULONG Remaining = Count - Launched;

        Device = Runtime->BatchDevices[Launched];
        Batch.Rows = (Capacity + Count - 1) / Count;
        Batch.Attempt = GetSeedAttempt(Table, First + Issued);
        Batch.Subsequence = Context->RngSubsequence + Batch.Attempt;
        if (!Table->CuAttemptStride && Batch.Stride == 2) {
            Batch.Subsequence += Batch.Attempt - 1;
        }

        //
        // A previous worker may accept less or drop out. Never send a
        // larger packet to another worker. Defer the unissued suffix.
        //

        Batch.Width = min(PH_CU_MAX_WIDE_CANDIDATES,
                          (Width - Issued + Remaining - 1) / Remaining);

        CuResult = PushChm02Context(Device, Caller);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(CtxPushCurrent, CuResult);
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            break;
        }

        Result = SubmitChm02Candidates(Graph,
                                       Device,
                                       Runtime,
                                       &Batch,
                                       RankBudget,
                                       &Winner);
        if (FAILED(PopChm02Context(Device, Caller)) && SUCCEEDED(Result)) {
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }

        //
        // A worker without scratch submitted nothing. Remove it for
        // this size and offer the same prefix to the next device. Once
        // scratch exists even a declined launch must be drained.
        //

        if (Result == S_FALSE && !Device->BatchScratch) {
            Runtime->DeviceCount--;
            for (Index = Launched; Index < Runtime->DeviceCount; Index++) {
                Runtime->BatchDevices[Index] = Runtime->BatchDevices[Index + 1];
            }
            Count = min(Runtime->DeviceCount, Width);
            Result = (Count ? S_OK : S_FALSE);
            continue;
        }

        Launched++;
        if (Result != S_OK) {
            break;
        }
        Issued += Device->BatchWidth;
    }

    //
    // Drain even after a failed submission. Keep the first hard error.
    // A requested scalar retry is safe only if all waits succeeded.
    //

    for (Index = 0; Index < Launched; Index++) {
        Device = Runtime->BatchDevices[Index];
        WaitResult = CollectChm02Candidates(Device,
                                            Caller,
                                            Result == S_OK && !Winner);
        if (FAILED(WaitResult) && SUCCEEDED(Result)) {
            Result = WaitResult;
        }
    }
    if (Result != S_OK) {
        return Result;
    }

    if (Winner) {
        //
        // The sole worker scored the entire budget. Only the winning
        // draw goes through host seed replay, assignment and registration.
        // Preserve its original ordinal independently of the high-water
        // mark. Unpeeled candidates are neither solutions nor failures.
        //

        Runtime->RankedSubset = TRUE;
        PhPublishAttempt(Context, RankBudget);
        Graph->Attempt = Winner;
    }

    if (Issued > ARRAYSIZE(Group->Batch)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    for (Index = 0; Index < Count; Index++) {
        Device = Runtime->BatchDevices[Index];
        CopyInline(&Group->Batch[Runtime->Available],
                   Device->BatchResults,
                   Device->BatchWidth * sizeof(PH_CU_CANDIDATE));
        Runtime->Available += Device->BatchWidth;
    }
    return S_OK;
}

GRAPH_RESET GraphCuReset;

_Use_decl_annotations_
HRESULT
GraphCuReset(
    PGRAPH Graph
    )
/*++

Routine Description:

    Resets the state of a graph instance after a solving attempt, such that it
    can be used for a subsequent attempt.

Arguments:

    Graph - Supplies a pointer to the graph instance to reset.

Return Value:

    PH_S_CONTINUE_GRAPH_SOLVING - Graph was successfully reset and graph solving
        should continue.

    PH_S_GRAPH_SOLVING_STOPPED - Graph solving has been stopped.  The graph is
        not reset and solving should not continue.

    PH_E_SYSTEM_CALL_FAILED - A system call failed.

--*/
{
    PCU Cu;
    PRTL Rtl;
    PRNG Rng;
    PGRAPH_INFO Info;
    HRESULT Result;
    CU_RESULT CuResult;
    PPH_CU_RUNTIME_CONTEXT Runtime;
    BOOLEAN GpuOnly;
    BOOLEAN PairedSubsequences;
    ULONG TotalNumberOfPages;
    ULONG TotalNumberOfLargePages;
    ULONG TotalNumberOfCacheLines;
    ULONG TotalNumberOfGpuSectors;
    ULONG TotalNumberOfGpuCacheLines;
    PPERFECT_HASH_CONTEXT Context;
    PPH_CU_SOLVE_CONTEXT SolveContext;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED16_MEMORY_COVERAGE Coverage16;
    PASSIGNED_PAGE_COUNT NumberOfAssignedPerPage;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    PASSIGNED_LARGE_PAGE_COUNT NumberOfAssignedPerLargePage;
    PASSIGNED_CACHE_LINE_COUNT NumberOfAssignedPerCacheLine;
    PULONG SubsetHitsPerGpuSector;

    //
    // Initialize aliases.
    //

    Result = S_OK;
    Context = Graph->Context;
    Cu = Context->Cu;
    Runtime = Context->CuRuntimeContext;
    Info = Graph->Info;
    Rtl = Context->Rtl;
    TableCreateFlags.AsULongLong = Context->Table->TableCreateFlags.AsULongLong;
    SolveContext = Graph->CuSolveContext;

    MAYBE_STOP_GRAPH_SOLVING(Graph);

    Result = ReserveChm02Attempt(Graph);
    if (Result != S_OK) {
        return Result;
    }

    //
    // A retained winner's spare only needs buffers for an admitted attempt,
    // whether the other workers are CPU or CUDA solvers.
    //

    if (!IsGraphInfoLoaded(Graph)) {
        ASSERT(Graph == SolveContext->HostSpareGraph);
        Result = Graph->Vtbl->LoadInfo(Graph);
        if (FAILED(Result)) {
            return Result;
        }
    }
    ++Graph->ThreadAttempt;

    //
    // A large first-winner solve often succeeds immediately. Start that
    // case on the scalar path. Subsequent attempts can amortize a batch.
    //

    if (Runtime->UseBatch &&
        !(Graph->Attempt == 1 && FirstSolvedGraphWins(Context) &&
          (Graph->NumberOfKeys > 65536 ||
           (Context->KeysSubset && Runtime->PrepareLink64 &&
            !IsDisableOddSeeds(Context->Table) &&
            !Runtime->ValidateBatch && !Context->Table->CuAttemptStride)))) {
        Runtime->Current = NULL;
        if (Runtime->Cursor == Runtime->Available) {
            Result = PrepareChm02Candidates(Graph);
            if (FAILED(Result) || Result == PH_S_GRAPH_SOLVING_STOPPED) {
                return Result;
            }
            if (Result == S_FALSE) {
                Runtime->UseBatch = FALSE;
                Result = ReleaseChm02Batch(Runtime);
                if (FAILED(Result)) {
                    return Result;
                }
            }
        }
        if (Runtime->UseBatch) {
            PPH_CU_DEVICE_CONTEXTS Group = Runtime->CuDeviceContexts;

            MAYBE_STOP_GRAPH_SOLVING(Graph);
            Runtime->Current = &Group->Batch[Runtime->Cursor++];
        }
    }

    //
    // Only clear device Vertices3 when a previous attempt actually populated
    // it (failed HashKeys collision checks exit before touching Vertices3).
    // Order, PeeledVertices, and VertexPairs are overwritten on use, and
    // Assigned is zeroed on device inside GraphCuAssign on the winning solve.
    //

    SolveContext->DeviceContext->Retry.LinkIsClear = FALSE;
    if (Graph->Flags.Vertices3Dirty &&
        (!Runtime->Current || Runtime->ValidateBatch ||
         Runtime->Current->Deleted == Graph->NumberOfKeys)) {
        CuResult = Cu->MemsetD8Async(
            Graph->CuDeviceVertices3,
            0,
            GraphCuVertexBytes(Info),
            SolveContext->Stream
        );
        if (CU_FAILED(CuResult)) {
            CU_ERROR(GraphCuReset_MemsetD8Async_Vertices3_ZeroArray,
                     CuResult);
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
            goto Error;
        }
        Graph->Flags.Vertices3Dirty = FALSE;
        SolveContext->DeviceContext->Retry.LinkIsClear =
            (BOOLEAN)!IsUsingAssigned16(Graph);
    }

    Graph->OrderIndex = (LONG)Graph->NumberOfKeys;
    ASSERT(Graph->OrderIndex > 0);
    Graph->CuHashKeysCollisionFailures.QuadPart = 0;
    Graph->CuHashKeysResult = S_OK;
    Graph->CuIsAcyclicResult = S_OK;

    //
    // Clear any remaining values.
    //

    Graph->Collisions = 0;
    Graph->NumberOfEmptyVertices = 0;
    Graph->DeletedEdgeCount = 0;
    Graph->VisitedVerticesCount = 0;

    Graph->TraversalDepth = 0;
    Graph->TotalTraversals = 0;
    Graph->MaximumTraversalDepth = 0;
    Graph->CuAddKeysElapsedMicroseconds.QuadPart = 0;
    Graph->CuIsAcyclicElapsedMicroseconds.QuadPart = 0;
    Graph->CuAssignElapsedMicroseconds.QuadPart = 0;
    Graph->CuVerifyElapsedMicroseconds.QuadPart = 0;

    Graph->SolvedTime.AsULongLong = 0;

    Graph->Flags.Shrinking = FALSE;
    Graph->Flags.IsAcyclic = FALSE;

    RESET_GRAPH_COUNTERS();

    //
    // GPU-only coverage solves historically drew the odd subsequences
    // for GPU attempts. Preserve that schedule even without a CPU oracle.
    //

    GpuOnly = (Context->CuConcurrency == Context->MaximumConcurrency);
    PairedSubsequences = (GpuOnly &&
                          !FirstSolvedGraphWinsAndSkipMemoryCoverage(Context));
    Rng = Graph->Rng;
    Result = Rng->Vtbl->InitializePseudo(
        Rng,
        Context->RngId,
        &Context->RngFlags,
        Context->RngSeed,
        Context->RngSubsequence +
            GetSeedAttempt(Context->Table, Graph->Attempt) +
            (PairedSubsequences ? Graph->Attempt - 1 : 0),
        Context->RngOffset
    );

    if (FAILED(Result)) {
        PH_ERROR(GraphLoadInfo_RngInitializePseudo, Result);
        goto Error;
    }

    //
    // Avoid resetting host memory coverage unless a prior solved attempt on
    // this graph actually dirtied its coverage buffers.
    //

    if (FirstSolvedGraphWinsAndSkipMemoryCoverage(Context) ||
        Graph->Flags.CoverageDirty == FALSE) {
        goto ResetCpuGraph;
    }

    Graph->Flags.CoverageDirty = FALSE;

    //
    // Clear the summary.  Device kernels overwrite all details.  Only
    // the host fallback for unresolvable subset values accumulates into
    // host arrays.
    //

    if (!IsUsingAssigned16(Graph)) {
        Coverage = &Graph->AssignedMemoryCoverage;

        //
        // Capture the totals and pointers prior to zeroing the struct.
        //

        TotalNumberOfPages = Coverage->TotalNumberOfPages;
        TotalNumberOfLargePages = Coverage->TotalNumberOfLargePages;
        TotalNumberOfCacheLines = Coverage->TotalNumberOfCacheLines;
        TotalNumberOfGpuSectors = Coverage->TotalNumberOfGpuSectors;
        TotalNumberOfGpuCacheLines = Coverage->TotalNumberOfGpuCacheLines;

        NumberOfAssignedPerPage = Coverage->NumberOfAssignedPerPage;
        NumberOfAssignedPerLargePage = Coverage->NumberOfAssignedPerLargePage;
        NumberOfAssignedPerCacheLine = Coverage->NumberOfAssignedPerCacheLine;
        SubsetHitsPerGpuSector = Coverage->SubsetHitsPerGpuSector;

        ZeroStructPointer(Coverage);

        //
        // Restore the totals and pointers.
        //

        Coverage->TotalNumberOfPages = TotalNumberOfPages;
        Coverage->TotalNumberOfLargePages = TotalNumberOfLargePages;
        Coverage->TotalNumberOfCacheLines = TotalNumberOfCacheLines;
        Coverage->TotalNumberOfGpuSectors = TotalNumberOfGpuSectors;
        Coverage->TotalNumberOfGpuCacheLines = TotalNumberOfGpuCacheLines;

        Coverage->NumberOfAssignedPerPage = NumberOfAssignedPerPage;
        Coverage->NumberOfAssignedPerLargePage = NumberOfAssignedPerLargePage;
        Coverage->NumberOfAssignedPerCacheLine = NumberOfAssignedPerCacheLine;
        Coverage->SubsetHitsPerGpuSector = SubsetHitsPerGpuSector;

        if (WantsAssignedMemoryCoverageForKeysSubset(Graph) &&
            Graph->Vtbl->CalculateAssignedMemoryCoverageForKeysSubset !=
                GraphCuFinalizeCoverage) {
            ZeroMemory(Coverage->SubsetHitsPerPage,
                       (SIZE_T)Info->NumberOfAssignedPerPageSizeInBytes);
            ZeroMemory(Coverage->NumberOfAssignedPerLargePage,
                       (SIZE_T)Info->NumberOfAssignedPerLargePageSizeInBytes);
            ZeroMemory(Coverage->SubsetHitsPerCacheLine,
                       (SIZE_T)Info->NumberOfAssignedPerCacheLineSizeInBytes);
            ZeroMemory(Coverage->SubsetHitsPerGpuSector,
                       (SIZE_T)Info->SubsetHitsPerGpuSectorSizeInBytes);
        }

    } else {

        Coverage16 = &Graph->Assigned16MemoryCoverage;

        //
        // Capture the totals and pointers prior to zeroing the struct.
        //

        TotalNumberOfPages = Coverage16->TotalNumberOfPages;
        TotalNumberOfLargePages = Coverage16->TotalNumberOfLargePages;
        TotalNumberOfCacheLines = Coverage16->TotalNumberOfCacheLines;
        TotalNumberOfGpuSectors = Coverage16->TotalNumberOfGpuSectors;
        TotalNumberOfGpuCacheLines = Coverage16->TotalNumberOfGpuCacheLines;

        NumberOfAssignedPerPage = Coverage16->NumberOfAssignedPerPage;
        NumberOfAssignedPerLargePage = Coverage16->NumberOfAssignedPerLargePage;
        NumberOfAssignedPerCacheLine = Coverage16->NumberOfAssignedPerCacheLine;
        SubsetHitsPerGpuSector = Coverage16->SubsetHitsPerGpuSector;

        ZeroStructPointer(Coverage16);

        //
        // Restore the totals and pointers.
        //

        Coverage16->TotalNumberOfPages = TotalNumberOfPages;
        Coverage16->TotalNumberOfLargePages = TotalNumberOfLargePages;
        Coverage16->TotalNumberOfCacheLines = TotalNumberOfCacheLines;
        Coverage16->TotalNumberOfGpuSectors = TotalNumberOfGpuSectors;
        Coverage16->TotalNumberOfGpuCacheLines = TotalNumberOfGpuCacheLines;

        Coverage16->NumberOfAssignedPerPage = NumberOfAssignedPerPage;
        Coverage16->NumberOfAssignedPerLargePage = NumberOfAssignedPerLargePage;
        Coverage16->NumberOfAssignedPerCacheLine = NumberOfAssignedPerCacheLine;
        Coverage16->SubsetHitsPerGpuSector = SubsetHitsPerGpuSector;
    }

ResetCpuGraph:

    if (Graph->CpuGraph) {
        Result = GraphResetForAttempt(Graph->CpuGraph, Graph->Attempt);
        if (FAILED(Result)) {
            PH_ERROR(GraphReset_CpuGraphReset, Result);
            goto End;
        }
    }

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    //
    // Normalize a successful error code to our code used to communicate that
    // graph solving should continue.
    //

    if (Result == S_OK) {
        Result = PH_S_CONTINUE_GRAPH_SOLVING;
    }

    return Result;
}

FORCEINLINE
VOID
CaptureCuElapsedMicroseconds(
    _In_ PGRAPH Graph,
    _In_ LARGE_INTEGER Start,
    _In_ LARGE_INTEGER End,
    _Out_ PLARGE_INTEGER Elapsed
    );

GRAPH_LOAD_NEW_SEEDS GraphCuLoadNewSeeds;

_Use_decl_annotations_
HRESULT
GraphCuLoadNewSeeds(
    PGRAPH Graph
    )
{
    PCU Cu;
    PRTL Rtl;
    HRESULT Result;
    CU_RESULT CuResult;
    PPH_CU_RUNTIME_CONTEXT Runtime = Graph->Context->CuRuntimeContext;
    PPH_CU_CANDIDATE Candidate = Runtime->Current;
    PPH_CU_LINK64_RETRY Retry = &Graph->CuSolveContext->DeviceContext->Retry;
    LARGE_INTEGER Start;
    LARGE_INTEGER EndTime;

    Retry->Verdict = S_FALSE;
    Result = GraphLoadNewSeeds(Graph);
    if (FAILED(Result)) {
        PH_ERROR(GraphCuLoadNewSeeds, Result);
        goto End;
    }

    //
    // Reusing the first bank changes the seed stream. Preserve explicit
    // seeds, sharded searches, coverage rankings and ordered batches.
    // Match GraphLoadNewSeeds for raw draws, including its periodic
    // fallback. On unsharded searches Attempt is the seed attempt.
    // Each retry still consumes one ordinary attempt and one RNG draw.
    //

    if (Runtime->PrepareLink64 && !Candidate && !Graph->CpuGraph &&
        FirstSolvedGraphWins(Graph->Context) &&
        !Graph->Context->UserSeeds &&
        !Graph->Context->Table->CuAttemptStride &&
        !IsDisableOddSeeds(Graph->Context->Table) &&
        !(Graph->Attempt > 64 && (Graph->Attempt & 3) == 0) &&
        (!Graph->Context->Table->TableCreateParameters ||
         !Graph->Context->Table->TableCreateParameters->Flags.HasSeedMaskCounts) &&
        (Graph->ThreadAttempt > 2 || Graph->Context->KeysSubset)) {
        QueryPerformanceCounter(&Start);
        Result = Runtime->PrepareLink64(Graph, Retry);
        QueryPerformanceCounter(&EndTime);
        CaptureCuElapsedMicroseconds(Graph, Start, EndTime,
                                     &Retry->ElapsedMicroseconds);
        if (FAILED(Result)) {
            return Result;
        }
        if (Retry->Verdict == PH_E_GRAPH_CYCLIC_FAILURE) {
            Graph->Flags.Vertices3Dirty = TRUE;
            return S_OK;
        }
    }

    //
    // Independently replay every committed draw, including rejections.
    // Only a promoted candidate needs device graph metadata and seeds.
    //

    if (Candidate) {
        if (Candidate->Deleted > Graph->NumberOfKeys ||
            (Candidate->Deleted &&
             (Candidate->WarpCollision || Candidate->VertexCollision)) ||
            memcmp(Candidate->Seeds, Graph->Seeds,
                   Graph->NumberOfSeeds * sizeof(ULONG)) != 0) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        if (!Runtime->ValidateBatch &&
            Candidate->Deleted != Graph->NumberOfKeys) {
            return S_OK;
        }
    }

    Cu = Graph->CuSolveContext->DeviceContext->Cu;
    CuResult = GraphCuSyncHostGraphToDevice(Graph,
                                            Cu,
                                            Graph->CuDeviceGraph,
                                            Graph->CuSolveContext->Stream);

    if (CU_FAILED(CuResult)) {
        CU_ERROR(GraphCuLoadNewSeeds_MemcpyHtoDAsync, CuResult);
        Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        goto End;
    }

    if (Graph->CpuGraph) {

        //
        // Just copy the GPU seeds explicitly to the CPU graph to ensure they're
        // identical (which they might not be if we were to call LoadNewSeeds()
        // and the user hasn't provided a command line --Seeds argument).
        //

        Rtl = Graph->Rtl;
        CopyMemory(Graph->CpuGraph->Seeds,
                   Graph->Seeds,
                   Graph->NumberOfSeeds * sizeof(ULONG));
    }

End:

    return Result;
}

FORCEINLINE
VOID
CaptureCuElapsedMicroseconds(
    _In_ PGRAPH Graph,
    _In_ LARGE_INTEGER Start,
    _In_ LARGE_INTEGER End,
    _Out_ PLARGE_INTEGER ElapsedMicroseconds
    )
{
    LONGLONG Cycles;

    Cycles = End.QuadPart - Start.QuadPart;
    ElapsedMicroseconds->QuadPart = (
        (Cycles * 1000000) / Graph->Context->Frequency.QuadPart
    );
}

//
// For graph implementations 1 and 2, GraphAddEdge stores endpoints
// in separate halves of Edges. Reconstruct the degrees in the existing
// validation buffer, as the vertex pair array is optional.
//

#define DEFINE_VALIDATE_GPU_ORDER(Name,                            \
                                  OrderType,                       \
                                  EdgeType,                        \
                                  Vertex3Type,                     \
                                  Edge3Type,                       \
                                  OrderField,                      \
                                  VerticesField,                   \
                                  EdgesField)                      \
static                                                             \
HRESULT                                                            \
Name(                                                              \
    _In_ PGRAPH Graph,                                             \
    _Out_opt_ PULONG InvalidIndexPointer,                          \
    _Out_opt_ PLONG InvalidEdgePointer,                            \
    _Out_opt_ PULONG Degree1Pointer,                               \
    _Out_opt_ PULONG Degree2Pointer,                               \
    _Out_opt_ PCSTR *ReasonPointer                                 \
    )                                                              \
{                                                                  \
    LONG SignedEdge;                                               \
    ULONG Index;                                                   \
    ULONG NumberOfKeys;                                            \
    ULONG NumberOfVertices;                                        \
    PGRAPH CpuGraph;                                               \
    PRTL Rtl = Graph->Rtl;                                         \
    PBYTE Seen = NULL;                                             \
    HRESULT Result = S_OK;                                         \
    OrderType *Order;                                              \
    EdgeType Edge;                                                 \
    Edge3Type *Edge3 = NULL;                                       \
    Edge3Type *Edges;                                              \
    Vertex3Type *Vertex1 = NULL;                                   \
    Vertex3Type *Vertex2 = NULL;                                   \
    Vertex3Type *ScratchVertices = NULL;                           \
                                                                   \
    CpuGraph = Graph->CpuGraph;                                    \
    NumberOfKeys = CpuGraph->NumberOfKeys;                         \
    NumberOfVertices = CpuGraph->NumberOfVertices;                 \
    Order = (OrderType *)Graph->OrderField;                        \
    Edges = (Edge3Type *)CpuGraph->EdgesField;                     \
                                                                   \
    if (InvalidIndexPointer) {                                     \
        *InvalidIndexPointer = (ULONG)-1;                          \
    }                                                              \
    if (InvalidEdgePointer) {                                      \
        *InvalidEdgePointer = -1;                                  \
    }                                                              \
    if (Degree1Pointer) {                                          \
        *Degree1Pointer = 0;                                       \
    }                                                              \
    if (Degree2Pointer) {                                          \
        *Degree2Pointer = 0;                                       \
    }                                                              \
    if (ReasonPointer) {                                           \
        *ReasonPointer = "unknown";                                \
    }                                                              \
                                                                   \
    ScratchVertices = (Vertex3Type *)(                             \
        calloc(NumberOfVertices, sizeof(*ScratchVertices))         \
    );                                                             \
    Seen = (PBYTE)calloc(NumberOfKeys, sizeof(*Seen));             \
                                                                   \
    if (!ScratchVertices || !Seen) {                               \
        Result = E_OUTOFMEMORY;                                    \
        if (ReasonPointer) {                                       \
            *ReasonPointer = "oom";                                \
        }                                                          \
        goto End;                                                  \
    }                                                              \
                                                                   \
    if (CpuGraph->Impl != 3) {                                     \
        for (Index = 0; Index < NumberOfKeys; Index++) {           \
            ULONG First = CpuGraph->Edges[Index];                  \
            ULONG Second = CpuGraph->Edges[                        \
                Index + CpuGraph->NumberOfEdges                    \
            ];                                                     \
                                                                   \
            if (First >= NumberOfVertices ||                       \
                Second >= NumberOfVertices) {                      \
                Result = PH_E_INVARIANT_CHECK_FAILED;              \
                goto End;                                          \
            }                                                      \
            ScratchVertices[First].Degree++;                       \
            ScratchVertices[Second].Degree++;                      \
        }                                                          \
    } else if (CpuGraph->Flags.UsingPackedVertices3 &&             \
        CpuGraph->Flags.AttemptPromotedVertices3 == FALSE &&       \
        sizeof(*ScratchVertices) == sizeof(VERTEX3)) {             \
        for (Index = 0; Index < NumberOfVertices; Index++) {       \
            ULONG Packed = CpuGraph->PackedVertices3[Index];       \
            ScratchVertices[Index].Degree =                        \
                (EdgeType)(Packed >> 24);                          \
            ScratchVertices[Index].Edges =                         \
                (EdgeType)(Packed & 0x00FFFFFFu);                  \
        }                                                          \
    } else {                                                       \
        CopyMemory(ScratchVertices,                                \
                   CpuGraph->VerticesField,                        \
                   NumberOfVertices * sizeof(*ScratchVertices));   \
    }                                                              \
                                                                   \
    for (Index = NumberOfKeys; Index > 0; Index--) {               \
        ULONG OrderIndex;                                          \
                                                                   \
        Vertex1 = NULL;                                            \
        Vertex2 = NULL;                                            \
                                                                   \
        OrderIndex = Index - 1;                                    \
                                                                   \
        SignedEdge = (LONG)Order[OrderIndex];                      \
                                                                   \
        if (SignedEdge < 0 || (ULONG)SignedEdge >= NumberOfKeys) { \
            Result = PH_E_INVARIANT_CHECK_FAILED;                  \
            if (ReasonPointer) {                                   \
                *ReasonPointer = "out_of_range";                   \
            }                                                      \
            goto Invalid;                                          \
        }                                                          \
                                                                   \
        Edge = (EdgeType)SignedEdge;                               \
                                                                   \
        if (Seen[Edge]) {                                          \
            Result = PH_E_INVARIANT_CHECK_FAILED;                  \
            if (ReasonPointer) {                                   \
                *ReasonPointer = "duplicate_edge";                 \
            }                                                      \
            goto Invalid;                                          \
        }                                                          \
                                                                   \
        Seen[Edge] = TRUE;                                         \
        if (CpuGraph->Impl != 3) {                                 \
            ULONG Other = Edge + CpuGraph->NumberOfEdges;          \
                                                                   \
            Vertex1 = &ScratchVertices[CpuGraph->Edges[Other]];    \
            Vertex2 = &ScratchVertices[CpuGraph->Edges[Edge]];     \
        } else {                                                   \
            Edge3 = &Edges[Edge];                                  \
            Vertex1 = &ScratchVertices[Edge3->Vertex1];            \
            Vertex2 = &ScratchVertices[Edge3->Vertex2];            \
        }                                                          \
        if (Vertex1->Degree == 0 || Vertex2->Degree == 0) {        \
            Result = PH_E_INVARIANT_CHECK_FAILED;                  \
            if (ReasonPointer) {                                   \
                *ReasonPointer = "edge_already_removed";           \
            }                                                      \
            goto Invalid;                                          \
        }                                                          \
                                                                   \
        if (Vertex1->Degree != 1 && Vertex2->Degree != 1) {        \
            Result = PH_E_INVARIANT_CHECK_FAILED;                  \
            if (ReasonPointer) {                                   \
                *ReasonPointer = "no_degree1_endpoint";            \
            }                                                      \
            goto Invalid;                                          \
        }                                                          \
                                                                   \
        Vertex1->Degree -= 1;                                      \
        Vertex1->Edges ^= Edge;                                    \
        Vertex2->Degree -= 1;                                      \
        Vertex2->Edges ^= Edge;                                    \
    }                                                              \
                                                                   \
    for (Index = 0; Index < NumberOfVertices; Index++) {           \
        if (ScratchVertices[Index].Degree != 0) {                  \
            Result = PH_E_INVARIANT_CHECK_FAILED;                  \
            if (ReasonPointer) {                                   \
                *ReasonPointer = "residual_degree";                \
            }                                                      \
            if (InvalidIndexPointer) {                             \
                *InvalidIndexPointer = Index;                      \
            }                                                      \
            if (Degree1Pointer) {                                  \
                *Degree1Pointer = ScratchVertices[Index].Degree;   \
            }                                                      \
            if (InvalidEdgePointer) {                              \
                *InvalidEdgePointer = -1;                          \
            }                                                      \
            goto End;                                              \
        }                                                          \
    }                                                              \
                                                                   \
    if (ReasonPointer) {                                           \
        *ReasonPointer = "ok";                                     \
    }                                                              \
    goto End;                                                      \
                                                                   \
Invalid:                                                           \
    if (InvalidIndexPointer) {                                     \
        *InvalidIndexPointer = (Index > 0 ? Index - 1 : 0);        \
    }                                                              \
    if (InvalidEdgePointer) {                                      \
        *InvalidEdgePointer = SignedEdge;                          \
    }                                                              \
    if (Degree1Pointer) {                                          \
        *Degree1Pointer = Vertex1 ? (ULONG)Vertex1->Degree : 0;    \
    }                                                              \
    if (Degree2Pointer) {                                          \
        *Degree2Pointer = Vertex2 ? (ULONG)Vertex2->Degree : 0;    \
    }                                                              \
                                                                   \
End:                                                               \
    if (Seen) {                                                    \
        free(Seen);                                                \
    }                                                              \
    if (ScratchVertices) {                                         \
        free(ScratchVertices);                                     \
    }                                                              \
    return Result;                                                 \
}

DEFINE_VALIDATE_GPU_ORDER(ValidateGpuOrder16,
                          ORDER16,
                          EDGE16,
                          VERTEX163,
                          EDGE163,
                          Order16,
                          Vertices163,
                          Edges163);

DEFINE_VALIDATE_GPU_ORDER(ValidateGpuOrder32,
                          ORDER,
                          EDGE,
                          VERTEX3,
                          EDGE3,
                          Order,
                          Vertices3,
                          Edges3);

//
// Hash on the CPU without building or dirtying the comparison graph.
// A duplicate unordered pair within a warp takes precedence over any
// self-loop, even one seen earlier. Warps restart at each block.
//

static
HRESULT
GraphCuCpuHashResult(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys
    )
{
    ULONG Edge;
    ULONGLONG Pairs[32];
    HRESULT Result = S_OK;
    ULONG Threads = Graph->CuThreadsPerBlock;
    PGRAPH Cpu = Graph->CpuGraph;
    PPERFECT_HASH_TABLE Table = Graph->Context->Table;

    if (!Cpu) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        ULONG Other;
        ULONG Lane = (Threads ? Edge % Threads : Edge) % ARRAYSIZE(Pairs);
        ULARGE_INTEGER Pair;

        if (IsUsingAssigned16(Cpu)) {
            ULONG_INTEGER Small;

            Small.LongPart = PhChm01HashPair16(Table, Keys[Edge],
                                               &Cpu->FirstSeed,
                                               (USHORT)Table->HashMask);
            Pair.LowPart = Small.LowPart;
            Pair.HighPart = Small.HighPart;
        } else {
            Pair.QuadPart = PhChm01HashPair32(Table, Keys[Edge],
                                             &Cpu->FirstSeed,
                                             Table->HashMask);
        }
        if (Pair.LowPart == Pair.HighPart) {
            Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
        } else if (Pair.LowPart > Pair.HighPart) {
            ULONG First = Pair.LowPart;

            Pair.LowPart = Pair.HighPart;
            Pair.HighPart = First;
        }
        for (Other = 0; Other < Lane; Other++) {
            if (Pairs[Other] == Pair.QuadPart) {
                return PH_E_GRAPH_GPU_WARP_VERTEX_COLLISION_FAILURE;
            }
        }
        Pairs[Lane] = Pair.QuadPart;
    }
    return Result;
}

HRESULT
GraphCuAddKeys(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys
    )
{
    LARGE_INTEGER Start;
    LARGE_INTEGER End;
    PCU Cu;
    HRESULT Result;
    HRESULT Expected = S_OK;
    PPH_CU_RUNTIME_CONTEXT Runtime = Graph->Context->CuRuntimeContext;
    PPH_CU_CANDIDATE Candidate = Runtime->Current;

    Cu = Graph->CuSolveContext->DeviceContext->Cu;

    if (Graph->CuSolveContext->DeviceContext->Retry.Verdict ==
        PH_E_GRAPH_CYCLIC_FAILURE) {
        return S_OK;
    }

    if (Candidate) {
        if (Candidate->WarpCollision) {
            Expected = PH_E_GRAPH_GPU_WARP_VERTEX_COLLISION_FAILURE;
        } else if (Candidate->VertexCollision) {
            Expected = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
        }
        if (!Runtime->ValidateBatch &&
            Candidate->Deleted != Graph->NumberOfKeys) {
            Graph->CuHashKeysResult = Expected;
            Graph->CuVertexCollisionFailures = Candidate->VertexCollision;
            Graph->CuWarpVertexCollisionFailures = Candidate->WarpCollision;
            return Expected;
        }
    }

    QueryPerformanceCounter(&Start);

    Result = Cu->AddKeys(Graph,
                         Graph->CuBlocksPerGrid,
                         Graph->CuThreadsPerBlock,
                         Graph->CuSharedMemory);

    if (Candidate && Result != Expected &&
        (SUCCEEDED(Result) ||
         Result == PH_E_GRAPH_GPU_WARP_VERTEX_COLLISION_FAILURE ||
         Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    if (SUCCEEDED(Graph->CuHashKeysResult)) {
        Graph->Flags.Vertices3Dirty = TRUE;
    }

    QueryPerformanceCounter(&End);
    CaptureCuElapsedMicroseconds(Graph,
                                 Start,
                                 End,
                                 &Graph->CuAddKeysElapsedMicroseconds);

    if (IsCudaDebugGraph(Graph)) {
        fprintf(stderr,
                "[GraphCuAddKeys] Result=0x%08x HashKeysResult=0x%08x "
                "VertexFailures=%u WarpFailures=%u\n",
                (unsigned)Result,
                (unsigned)Graph->CuHashKeysResult,
                (unsigned)Graph->CuVertexCollisionFailures,
                (unsigned)Graph->CuWarpVertexCollisionFailures);
    }

    if (Graph->Context->Table->TableCreateFlags.CompareGpuAndCpuGraphs &&
        (SUCCEEDED(Result) ||
         Result == PH_E_GRAPH_GPU_WARP_VERTEX_COLLISION_FAILURE ||
         Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE)) {
        if (Graph->CuHashKeysResult != Result ||
            GraphCuCpuHashResult(Graph, NumberOfKeys, Keys) != Result) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
    }

    return Result;
}

HRESULT
GraphCuIsAcyclic(
    _In_ PGRAPH Graph
    )
{
    LARGE_INTEGER Start;
    LARGE_INTEGER End;
    PCU Cu;
    PRTL Rtl;
    PKEY Keys;
    HRESULT Result;
    BOOLEAN GpuCyclic;
    BOOLEAN Compare;
    PPH_CU_RUNTIME_CONTEXT Runtime = Graph->Context->CuRuntimeContext;
    PPH_CU_CANDIDATE Candidate = Runtime->Current;
    PGRAPH_INFO Info;
    ULONG NumberOfKeys;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_CONTEXT Context;

    PPH_CU_SOLVE_CONTEXT SolveContext;

    SolveContext = Graph->CuSolveContext;
    Cu = SolveContext->DeviceContext->Cu;

    QueryPerformanceCounter(&Start);

    if (SolveContext->DeviceContext->Retry.Verdict != S_FALSE) {
        Result = SolveContext->DeviceContext->Retry.Verdict;
        Graph->CuIsAcyclicPhase1Attempts = 1;
        if (Result == S_OK) {
            Graph->DeletedEdgeCount = Graph->NumberOfKeys;
            Graph->OrderIndex = 0;
            Graph->Flags.IsAcyclic = TRUE;
        }
    } else if (Candidate && !Runtime->ValidateBatch &&
               Candidate->Deleted != Graph->NumberOfKeys) {
        Graph->DeletedEdgeCount = Candidate->Deleted;
        Graph->OrderIndex = (LONG)(Graph->NumberOfKeys - Candidate->Deleted);
        Result = PH_E_GRAPH_CYCLIC_FAILURE;
    } else {
        Result = Cu->IsAcyclic(Graph,
                               Graph->CuBlocksPerGrid,
                               Graph->CuThreadsPerBlock,
                               Graph->CuSharedMemory);
        if (Candidate &&
            (SUCCEEDED(Result) || Result == PH_E_GRAPH_CYCLIC_FAILURE) &&
            (Candidate->Deleted != Graph->DeletedEdgeCount ||
             (Candidate->Deleted == Graph->NumberOfKeys) != (Result == S_OK))) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
    }

    if (IsCudaDebugGraph(Graph)) {
        fprintf(stderr,
                "[GraphCuIsAcyclic] GpuResult=0x%08x Attempts=%u "
                "DeletedEdges=%u OrderIndex=%ld\n",
                (unsigned)Result,
                (unsigned)Graph->CuIsAcyclicPhase1Attempts,
                (unsigned)Graph->DeletedEdgeCount,
                (long)Graph->OrderIndex);
    }

    //
    // Explicit comparison and paranoid mode check rejected peels as
    // well as winners. A cyclic graph has no complete order to validate.
    //

    Compare = (BOOLEAN)(
        IsGraphParanoid(Graph) ||
        Graph->Context->Table->TableCreateFlags.CompareGpuAndCpuGraphs != 0
    );
    GpuCyclic = (Result == PH_E_GRAPH_CYCLIC_FAILURE);
    if (GpuCyclic) {
        ULONG Deleted = Graph->DeletedEdgeCount;
        ULONG Highest = Graph->Context->HighestDeletedEdgesCount;

        while (Highest < Deleted) {
            ULONG Previous = (ULONG)InterlockedCompareExchange(
                (PLONG)&Graph->Context->HighestDeletedEdgesCount,
                (LONG)Deleted,
                (LONG)Highest
            );
            if (Previous == Highest) {
                break;
            }
            Highest = Previous;
        }
        if (!Compare) {
            if (SolveContext->DeviceContext->Retry.Verdict ==
                PH_E_GRAPH_CYCLIC_FAILURE) {
                Graph->CuIsAcyclicElapsedMicroseconds =
                    SolveContext->DeviceContext->Retry.ElapsedMicroseconds;
            }
            return Result;
        }
    } else if (FAILED(Result)) {
        return Result;
    }

    //
    // Initialize aliases.
    //

    Info = Graph->Info;
    Context = Info->Context;
    Rtl = Context->Rtl;
    Table = Context->Table;
    NumberOfKeys = Table->Keys->NumberOfKeys.LowPart;
    Keys = (PKEY)Table->Keys->KeyArrayBaseAddress;

    ASSERT(Graph->Impl == 3);
    if (!Graph->CpuGraph) {
        if (Compare) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        goto Acyclic;
    }

    if (Graph->CpuGraph->Flags.Vertices3Dirty != FALSE &&
        Info->Vertices3SizeInBytes > 0) {
        ZeroMemory(Graph->CpuGraph->Vertices3, Info->Vertices3SizeInBytes);
        Graph->CpuGraph->Flags.Vertices3Dirty = FALSE;
    }

    Result = Graph->CpuGraph->Vtbl->AddKeys(Graph->CpuGraph,
                                            NumberOfKeys,
                                            Keys);
    if (FAILED(Result)) {
        InterlockedIncrement64(
            &Context->GpuAddKeysSuccessButCpuAddKeysFailures);
        if (Compare) {
            Graph->Flags.IsAcyclic = FALSE;
            Graph->CpuGraph->Flags.IsAcyclic = FALSE;
            if (Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE ||
                Result == PH_E_GRAPH_CYCLIC_FAILURE) {
                return PH_E_INVARIANT_CHECK_FAILED;
            }
        }
        return Result;
    }
    InterlockedIncrement64(&Context->GpuAndCpuAddKeysSuccess);

    if (GpuCyclic) {
        Result = Graph->CpuGraph->Vtbl->IsAcyclic(Graph->CpuGraph);
        if (Result == PH_E_GRAPH_CYCLIC_FAILURE &&
            Graph->DeletedEdgeCount != Graph->CpuGraph->DeletedEdgeCount) {
            fprintf(stderr,
                    "[GraphCuIsAcyclic] Cyclic peel counts differ. "
                    "GPU=%u CPU=%u\n",
                    (unsigned)Graph->DeletedEdgeCount,
                    (unsigned)Graph->CpuGraph->DeletedEdgeCount);
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        if (SUCCEEDED(Result)) {
            fprintf(stderr,
                    "[GraphCuIsAcyclic] GPU rejected an acyclic graph.\n");
            Graph->CpuGraph->Flags.IsAcyclic = FALSE;
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        return Result;
    }

    //
    // GPU assignment consumes CuDeviceOrder directly. Only the host
    // oracle needs to read and validate the order.
    //

    {
        CU_RESULT CuResult;
        HRESULT CpuAcyclicResult;
        HRESULT GpuOrderValidationResult;
        LONG InvalidEdge;
        ULONG Index;
        ULONG Degree1;
        ULONG Degree2;
        ULONG MismatchIndex;
        ULONG CpuOrder;
        ULONG GpuOrder;
        PCSTR Reason;

        CuResult = Cu->MemcpyDtoHAsync(Graph->Order,
                                       (CU_DEVICE_POINTER)Graph->CuDeviceOrder,
                                       (SIZE_T)Info->OrderSizeInBytes,
                                       SolveContext->Stream);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(GraphCuIsAcyclic_MemcpyDtoHAsync_Order, CuResult);
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }

        CuResult = Cu->StreamSynchronize(SolveContext->Stream);
        if (CU_FAILED(CuResult)) {
            CU_ERROR(GraphCuIsAcyclic_StreamSynchronize_Order, CuResult);
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }

        // Validate against the original degrees before the CPU oracle peels edges.
        MismatchIndex = (ULONG)-1;
        InvalidEdge = -1;
        Degree1 = 0;
        Degree2 = 0;
        Reason = "unknown";

        if (IsUsingAssigned16(Graph)) {
            GpuOrderValidationResult = ValidateGpuOrder16(Graph,
                                                          &MismatchIndex,
                                                          &InvalidEdge,
                                                          &Degree1,
                                                          &Degree2,
                                                          &Reason);
        } else {
            GpuOrderValidationResult = ValidateGpuOrder32(Graph,
                                                          &MismatchIndex,
                                                          &InvalidEdge,
                                                          &Degree1,
                                                          &Degree2,
                                                          &Reason);
        }

        CpuAcyclicResult = Graph->CpuGraph->Vtbl->IsAcyclic(Graph->CpuGraph);
        if (IsCudaDebugGraph(Graph) || FAILED(GpuOrderValidationResult) ||
            FAILED(CpuAcyclicResult) ||
            (Table->TableCreateFlags.CompareGpuAndCpuGraphs &&
             !Table->TableCreateFlags.Silent &&
             !Table->TableCreateFlags.Quiet)) {
            if (SUCCEEDED(GpuOrderValidationResult)) {
                fprintf(stderr,
                        "[GraphCuIsAcyclic] GpuOrderValidationResult=0x%08x\n",
                        (unsigned)GpuOrderValidationResult);
                fprintf(stderr, "PH_CHM02_CUDA_ORDER_OK\n");
            } else {
                fprintf(stderr,
                        "[GraphCuIsAcyclic] GpuOrderValidationResult=0x%08x "
                        "reason=%s index=%u edge=%ld degree1=%u degree2=%u\n",
                        (unsigned)GpuOrderValidationResult,
                        Reason,
                        (unsigned)MismatchIndex,
                        (long)InvalidEdge,
                        (unsigned)Degree1,
                        (unsigned)Degree2);
            }
            fprintf(stderr,
                    "[GraphCuIsAcyclic] CpuAcyclicOracleResult=0x%08x\n",
                    (unsigned)CpuAcyclicResult);
        }

        if (CpuAcyclicResult == PH_E_GRAPH_CYCLIC_FAILURE) {
            InterlockedIncrement64(
                &Context->GpuIsAcyclicButCpuIsCyclicFailures);
        }
        //
        // This counter records agreement between two successful peels.
        // A GPU-only solve leaves both comparison counters at zero.
        //

        if (SUCCEEDED(GpuOrderValidationResult) && SUCCEEDED(CpuAcyclicResult)) {
            InterlockedIncrement64(&Context->GpuAndCpuIsAcyclicSuccess);
        } else if (Compare) {
            Graph->Flags.IsAcyclic = FALSE;
            Graph->CpuGraph->Flags.IsAcyclic = FALSE;
            if (CpuAcyclicResult == PH_E_GRAPH_CYCLIC_FAILURE &&
                SUCCEEDED(GpuOrderValidationResult)) {
                return PH_E_INVARIANT_CHECK_FAILED;
            }
            return (FAILED(GpuOrderValidationResult) ?
                    GpuOrderValidationResult : CpuAcyclicResult);
        }
        if (IsCudaDebugGraph(Graph) && SUCCEEDED(CpuAcyclicResult)) {
            MismatchIndex = (ULONG)-1;

            if (IsUsingAssigned16(Graph)) {
                for (Index = 0; Index < NumberOfKeys; Index++) {
                    CpuOrder = ((PUSHORT)Graph->CpuGraph->Order16)[Index];
                    GpuOrder = ((PUSHORT)Graph->Order16)[Index];
                    if (CpuOrder != GpuOrder) {
                        MismatchIndex = Index;
                        fprintf(stderr,
                                "[GraphCuIsAcyclic] OrderMismatch16 index=%u "
                                "gpu=%u cpu=%u\n",
                                (unsigned)Index,
                                (unsigned)GpuOrder,
                                (unsigned)CpuOrder);
                        break;
                    }
                }
            } else {
                for (Index = 0; Index < NumberOfKeys; Index++) {
                    CpuOrder = ((PULONG)Graph->CpuGraph->Order)[Index];
                    GpuOrder = ((PULONG)Graph->Order)[Index];
                    if (CpuOrder != GpuOrder) {
                        MismatchIndex = Index;
                        fprintf(stderr,
                                "[GraphCuIsAcyclic] OrderMismatch index=%u "
                                "gpu=%u cpu=%u\n",
                                (unsigned)Index,
                                (unsigned)GpuOrder,
                                (unsigned)CpuOrder);
                        break;
                    }
                }
            }

            if (MismatchIndex == (ULONG)-1) {
                fprintf(stderr,
                        "[GraphCuIsAcyclic] Order arrays match CPU oracle.\n");
            }
        }
    }

Acyclic:

    Graph->Flags.IsAcyclic = TRUE;
    Graph->DeletedEdgeCount = NumberOfKeys;
    Graph->OrderIndex = 0;

    QueryPerformanceCounter(&End);
    CaptureCuElapsedMicroseconds(Graph,
                                 Start,
                                 End,
                                 &Graph->CuIsAcyclicElapsedMicroseconds);
    if (SolveContext->DeviceContext->Retry.Verdict != S_FALSE) {
        Graph->CuIsAcyclicElapsedMicroseconds.QuadPart +=
            SolveContext->DeviceContext->Retry.ElapsedMicroseconds.QuadPart;
    }

    return Result;
}

HRESULT
GraphCuAssign(
    _In_ PGRAPH Graph
    )
{
    LARGE_INTEGER Start;
    LARGE_INTEGER End;
    PCU Cu;
    HRESULT Result;
    PPH_CU_SOLVE_CONTEXT SolveContext;

    SolveContext = Graph->CuSolveContext;
    Cu = SolveContext->DeviceContext->Cu;

    if (IsCudaDebugGraph(Graph)) {
        fprintf(stderr,
                "[GraphCuAssign] Enter IsAcyclic=%u OrderIndex=%ld CpuOrderIndex=%ld\n",
                (unsigned)Graph->Flags.IsAcyclic,
                (long)Graph->OrderIndex,
                (long)Graph->CpuGraph->OrderIndex);
    }

    QueryPerformanceCounter(&Start);

    Result = Cu->Assign(Graph,
                        Graph->CuBlocksPerGrid,
                        Graph->CuThreadsPerBlock,
                        Graph->CuSharedMemory);

    if (FAILED(Result)) {
        if (IsCudaDebugGraph(Graph)) {
            fprintf(stderr,
                    "[GraphCuAssign] GpuAssignResult=0x%08x\n",
                    (unsigned)Result);
        }
        return Result;
    }

    //
    // CuAssignMicroseconds ends at the synchronized return from Assign.
    // The subsequent coverage pass contributes to total solve time.
    //

    QueryPerformanceCounter(&End);
    CaptureCuElapsedMicroseconds(Graph,
                                 Start,
                                 End,
                                 &Graph->CuAssignElapsedMicroseconds);

    if (Graph->Info->EndpointLocalityScratchSizeInBytes) {
        Result = GraphCuScoreEndpoints(Graph, CuCoverageCompleteEndpoints);
        if (FAILED(Result)) {
            return Result;
        }
    }

    if (USES_CU_COVERAGE(Graph)) {
        if (WantsAssignedMemoryCoverageForKeysSubset(Graph) &&
            Graph->EndpointSubsetEdges) {
            Result = GraphCuScoreEndpoints(Graph, CuCoverageCalculate);
        } else {
            Result = Cu->AssignedCoverage(Graph, CuCoverageCalculate);
        }
        if (FAILED(Result)) {
            return Result;
        }
    }

    if (IsCudaDebugGraph(Graph)) {
        fprintf(stderr, "[GraphCuAssign] GpuAssignResult=0x%08x\n", (unsigned)Result);
        fprintf(stderr, "PH_CHM02_CUDA_ASSIGN_OK\n");
    }

    return Result;
}

HRESULT
GraphCuVerify(
    _In_ PGRAPH Graph
    )
{
    LARGE_INTEGER Start;
    LARGE_INTEGER End;
    PCU Cu;
    CU_RESULT CuResult;
    HRESULT Result;
    HRESULT PopResult;
    PPH_CU_DEVICE_CONTEXT DeviceContext;

    if (IsCudaDebugGraph(Graph)) {
        fprintf(stderr, "[GraphCuVerify] Enter\n");
    }

    if (SkipGraphVerification(Graph)) {
        return PH_S_GRAPH_VERIFICATION_SKIPPED;
    }

    // Verification runs on the caller's thread after the solver workers finish.
    // The stream and graph allocations belong to the winning device context.
    DeviceContext = Graph->CuSolveContext->DeviceContext;
    Cu = DeviceContext->Cu;
    CuResult = PushChm02CallerContext(DeviceContext);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(GraphCuVerify_CtxPushCurrent, CuResult);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    QueryPerformanceCounter(&Start);

    Result = Cu->Verify(Graph,
                        Graph->CuBlocksPerGrid,
                        Graph->CuThreadsPerBlock,
                        Graph->CuSharedMemory);

    QueryPerformanceCounter(&End);
    CaptureCuElapsedMicroseconds(Graph,
                                 Start,
                                 End,
                                 &Graph->CuVerifyElapsedMicroseconds);

    PopResult = PopChm02CallerContext(DeviceContext);
    if (SUCCEEDED(Result) && FAILED(PopResult)) {
        Result = PopResult;
    }

    if (IsCudaDebugGraph(Graph)) {
        fprintf(stderr, "[GraphCuVerify] GpuVerifyResult=0x%08x\n", (unsigned)Result);
        if (SUCCEEDED(Result)) {
            fprintf(stderr, "PH_CHM02_CUDA_VERIFY_OK\n");
        }
    }

    return Result;
}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

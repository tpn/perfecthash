/*++

Copyright (c) 2020-2026 Trent Nelson <trent@trent.me>

Module Name:

    GraphCu.c

Abstract:

    This module implements a CUDA version of the original GRAPH module.

--*/

#include "stdafx.h"
#include "Chm02Private.h"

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
    PGRAPH_VTBL Vtbl;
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
    // Create a standalone CPU graph that we will dispatch various routines
    // to that don't currently have GPU equivalents.
    //

    Result = Graph->Vtbl->CreateInstance(Graph,
                                         NULL,
                                         &IID_PERFECT_HASH_GRAPH,
                                         PPV(&Graph->CpuGraph));
    if (FAILED(Result)) {
        goto Error;
    }

    //
    // Load the items we need from the TLS context.
    //

    TlsContext = PerfectHashTlsEnsureContext();
    Table = TlsContext->Table;
    TableCreateFlags.AsULongLong = TlsContext->TableCreateFlags.AsULongLong;

    Graph->Context = Table->Context;
    Graph->HashFunctionId = TlsContext->Table->HashFunctionId;
    Graph->Flags.UsingAssigned16 = (
        Table->State.UsingAssigned16 != FALSE &&
        (Table->Keys == NULL ||
         Table->Keys->NumberOfKeys.QuadPart <= 0x7fffULL)
    );

    //
    // Mirror the CPU registration policy.  Coverage uses the CUDA summary.
    //

    Vtbl = Graph->CpuGraph->Vtbl;

    Graph->Vtbl->RegisterSolved = Vtbl->RegisterSolved;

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
    PCU Cu;
    BOOLEAN PushedContext;
    CU_RESULT CuResult;
    PALLOCATOR Allocator;
    PPERFECT_HASH_CONTEXT Context;
    PPH_CU_DEVICE_CONTEXT DeviceContext;
    PASSIGNED_MEMORY_COVERAGE Coverage;

    //
    // Sanity check structure size.
    //

    ASSERT(Graph->SizeOfStruct == sizeof(*Graph));

    //
    // Free pure device-memory solver buffers if allocated on a valid device
    // context.
    //

    PushedContext = FALSE;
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

            CuResult = Cu->CtxPushCurrent(DeviceContext->Context);
            if (CU_SUCCEEDED(CuResult)) {
                PushedContext = TRUE;
            } else {
                CU_ERROR(GraphCuRundown_CtxPushCurrent, CuResult);
            }

            if (PushedContext != FALSE) {

#define FREE_DEVICE_ARRAY(Name)                                              \
                if (Graph->Name != NULL) {                                   \
                    CuResult = Cu->MemFree((CU_DEVICE_POINTER)Graph->Name);  \
                    if (CU_FAILED(CuResult)) {                               \
                        CU_ERROR(GraphCuRundown_MemFree_##Name##_DeviceArray,\
                                 CuResult);                                  \
                    } else {                                                 \
                        Graph->Name = NULL;                                  \
                    }                                                        \
                }

                FREE_DEVICE_ARRAY(CuDeviceOrder);
                FREE_DEVICE_ARRAY(CuDeviceAssigned);
                FREE_DEVICE_ARRAY(CuDeviceVertices3);
                FREE_DEVICE_ARRAY(CuDeviceVertexPairs);
                FREE_DEVICE_ARRAY(PeeledVertices);
                FREE_DEVICE_ARRAY(CuVertexLocks);
                FREE_DEVICE_ARRAY(CuEdgeLocks);

#undef FREE_DEVICE_ARRAY

                CuResult = Cu->CtxPopCurrent(NULL);
                if (CU_FAILED(CuResult)) {
                    CU_ERROR(GraphCuRundown_CtxPopCurrent, CuResult);
                }
            }
        }
    }

    //
    // Free host buffers allocated from Graph->Allocator (which may reference
    // the process-wide GlobalAllocatorComponent singleton).  Note that
    // AssignedMemoryCoverage and Assigned16MemoryCoverage share identical
    // pointer offsets within their enclosing union on GRAPH, while
    // Graph->Vertices3 and Graph->VertexPairs are non-owning aliases of
    // Graph->CpuGraph's host allocations (reclaimed by RELEASE(Graph->CpuGraph)
    // below).
    //

    Allocator = Graph->Allocator;
    if (Allocator != NULL) {
        Allocator->Vtbl->AlignedFreePointer(Allocator, PPV(&Graph->Order));
        Allocator->Vtbl->AlignedFreePointer(Allocator, PPV(&Graph->Assigned));
        Allocator->Vtbl->AlignedFreePointer(
            Allocator,
            PPV(&Graph->CuDeviceGraphStaging)
        );

        Coverage = &Graph->AssignedMemoryCoverage;
        Allocator->Vtbl->AlignedFreePointer(
            Allocator,
            PPV(&Coverage->NumberOfAssignedPerPage)
        );
        Allocator->Vtbl->AlignedFreePointer(
            Allocator,
            PPV(&Coverage->NumberOfAssignedPerCacheLine)
        );
        Allocator->Vtbl->AlignedFreePointer(
            Allocator,
            PPV(&Coverage->NumberOfAssignedPerLargePage)
        );
        Allocator->Vtbl->AlignedFreePointer(
            Allocator,
            PPV(&Coverage->SubsetHitsPerGpuSector)
        );

        Allocator->Vtbl->FreePointer(
            Allocator,
            PPV(&Graph->DeletedEdgesBitmap.Buffer)
        );
        Allocator->Vtbl->FreePointer(
            Allocator,
            PPV(&Graph->VisitedVerticesBitmap.Buffer)
        );
        Allocator->Vtbl->FreePointer(
            Allocator,
            PPV(&Graph->AssignedBitmap.Buffer)
        );
        Allocator->Vtbl->FreePointer(
            Allocator,
            PPV(&Graph->IndexBitmap.Buffer)
        );
    }

    Graph->Vertices3 = NULL;
    Graph->VertexPairs = NULL;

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

GRAPH_SET_INFO GraphCuSetInfo;

_Use_decl_annotations_
HRESULT
GraphCuSetInfo(
    PGRAPH Graph,
    PGRAPH_INFO Info
    )
/*++

Routine Description:

    Registers information about a graph with an individual graph instance.
    Called prior to initial solving and again whenever a table resize event
    updates the graph dimensions.

Arguments:

    Graph - Supplies a pointer to the graph instance.

    Info - Supplies a pointer to the graph info instance.

Return Value:

    S_OK - Success.

    E_POINTER - Graph or Info were NULL.

--*/
{
    HRESULT Result = S_OK;

    if (!ARGUMENT_PRESENT(Graph)) {
        Result = E_POINTER;
        goto End;
    }

    if (!ARGUMENT_PRESENT(Info)) {
        Result = E_POINTER;
        goto End;
    }

    Graph->Info = Info;
    Graph->Flags.IsInfoSet = TRUE;
    Graph->Flags.IsInfoLoaded = FALSE;

    if (Graph->CpuGraph) {
        Result = Graph->CpuGraph->Vtbl->SetInfo(Graph->CpuGraph, Info);
        if (FAILED(Result)) {
            PH_ERROR(GraphCuSetInfo_CpuGraph_SetInfo, Result);
        } else {
            Graph->CpuGraph->Flags.IsInfoLoaded = FALSE;
        }
    }

End:
    return Result;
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
// For a 32-bit FastRange winner the device verifier rehashes every key
// and checks its assigned index. Keep the CPU graph for coverage,
// diagnostics, explicit comparisons and solves that skip verification.
//

static
BOOLEAN
GraphCuCanSkipCpuReplay(
    _In_ PGRAPH Graph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PPERFECT_HASH_TABLE Table = Context->Table;

    return (BOOLEAN)(
        FirstSolvedGraphWinsAndSkipMemoryCoverage(Context) &&
        Table->State.UsingFastRange &&
        !Table->State.UsingAssigned16 &&
        !IsUsingAssigned16(Graph) &&
        !IsCudaDebugGraph(Graph) &&
        !IsGraphParanoid(Graph) &&
        !SkipGraphVerification(Graph) &&
        !Table->TableCreateFlags.CompareGpuAndCpuGraphs
    );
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
    BOOLEAN WantAssigned16;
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
    Graph->EdgeModulus = Table->IndexModulus;
    Graph->VertexModulus = Table->HashModulus;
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
    // Activate the owning CUDA context on the calling thread and log worker
    // assignment on primary graphs when debug output is enabled.
    //

    CuResult = Cu->CtxSetCurrent(DeviceContext->Context);
    CU_CHECK(CuResult, CtxSetCurrent);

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

    if (Graph->CuDeviceOrder != NULL ||
        Graph->CuDeviceAssigned != NULL ||
        Graph->CuDeviceVertices3 != NULL ||
        Graph->CuDeviceVertexPairs != NULL ||
        Graph->PeeledVertices != NULL ||
        Graph->CuVertexLocks != NULL ||
        Graph->CuEdgeLocks != NULL) {

        CuResult = Cu->StreamSynchronize(SolveContext->Stream);
        CU_CHECK(CuResult, StreamSynchronize);
    }

#define FREE_EXISTING_CUDA_ARRAY(Field)                                     \
    if (Graph->Field != NULL) {                                             \
        CuResult = Cu->MemFree((CU_DEVICE_POINTER)Graph->Field);            \
        if (CU_FAILED(CuResult)) {                                          \
            CU_ERROR(GraphCuLoadInfo_MemFree_##Field##_Array, CuResult);    \
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;                      \
            goto Error;                                                     \
        }                                                                   \
        Graph->Field = NULL;                                                \
    }

    FREE_EXISTING_CUDA_ARRAY(CuDeviceOrder);
    FREE_EXISTING_CUDA_ARRAY(CuDeviceAssigned);
    FREE_EXISTING_CUDA_ARRAY(CuDeviceVertices3);
    FREE_EXISTING_CUDA_ARRAY(CuDeviceVertexPairs);
    FREE_EXISTING_CUDA_ARRAY(PeeledVertices);
    FREE_EXISTING_CUDA_ARRAY(CuVertexLocks);
    FREE_EXISTING_CUDA_ARRAY(CuEdgeLocks);

#undef FREE_EXISTING_CUDA_ARRAY

    if (!Graph->CuDeviceGraphStaging) {
        Graph->CuDeviceGraphStaging = (PGRAPH)(
            Allocator->Vtbl->AlignedMalloc(
                Allocator,
                sizeof(*Graph->CuDeviceGraphStaging),
                YMMWORD_ALIGNMENT
            )
        );
        if (!Graph->CuDeviceGraphStaging) {
            Result = E_OUTOFMEMORY;
            goto Error;
        }
    }

#define ALLOC_DEVICE_BYTES(Field, Bytes)                                  \
    ASSERT(Graph->Field == NULL);                                         \
    CuResult = Cu->MemAlloc(                                              \
        (PCU_DEVICE_POINTER)&Graph->Field,                                \
        (SIZE_T)(Bytes)                                                   \
    );                                                                    \
    if (CU_FAILED(CuResult)) {                                            \
        CU_ERROR(GraphCuLoadInfo_MemAlloc_##Field##_Array, CuResult);     \
        if (CuResult == CUDA_ERROR_OUT_OF_MEMORY) {                       \
            Result = PH_E_CUDA_OUT_OF_MEMORY;                             \
        } else {                                                          \
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;                    \
        }                                                                 \
        goto Error;                                                       \
    }

    //
    // Allocate all GPU solver arrays in pure device VRAM (Cu->MemAlloc) so
    // coherent NVLink-C2C platforms (e.g. Grace-Blackwell GB300) place them in
    // HBM3e rather than pinning backing pages in host LPDDR5X via
    // CU_MEM_ATTACH_HOST.  Host-accessible Order and Assigned buffers live in
    // Graph->Allocator memory.  Assigned is materialized for the winner or
    // on demand by a tracing reader.
    //

#define ALLOC_PURE_DEVICE_ARRAY(Field, SizeName) \
    ALLOC_DEVICE_BYTES(Field, Info->SizeName##SizeInBytes)

    ALLOC_PURE_DEVICE_ARRAY(CuDeviceOrder, Order);
    ALLOC_PURE_DEVICE_ARRAY(CuDeviceAssigned, Assigned);
    ALLOC_PURE_DEVICE_ARRAY(CuDeviceVertices3, Vertices3);
    ALLOC_PURE_DEVICE_ARRAY(CuDeviceVertexPairs, VertexPairs);
    ALLOC_PURE_DEVICE_ARRAY(PeeledVertices, PeeledVertices);
    ALLOC_DEVICE_BYTES(CuVertexLocks, CU_COVERAGE_SCRATCH_BYTES(Info));
    ALLOC_PURE_DEVICE_ARRAY(CuEdgeLocks, CuEdgeLocks);

#undef ALLOC_DEVICE_BYTES
#undef ALLOC_PURE_DEVICE_ARRAY

#define ALLOC_HOST_ALIGNED_ARRAY(Name, Type)        \
    if (!Graph->Name) {                             \
        Graph->Name = (Type)(                       \
            Allocator->Vtbl->AlignedMalloc(         \
                Allocator,                          \
                (ULONG_PTR)Info->Name##SizeInBytes, \
                YMMWORD_ALIGNMENT                   \
            )                                       \
        );                                          \
    } else {                                        \
        Graph->Name = (Type)(                       \
            Allocator->Vtbl->AlignedReAlloc(        \
                Allocator,                          \
                Graph->Name,                        \
                (ULONG_PTR)Info->Name##SizeInBytes, \
                YMMWORD_ALIGNMENT                   \
            )                                       \
        );                                          \
    }                                               \
    if (!Graph->Name) {                             \
        Result = E_OUTOFMEMORY;                     \
        goto Error;                                 \
    }

    ALLOC_HOST_ALIGNED_ARRAY(Order, PLONG);
    ALLOC_HOST_ALIGNED_ARRAY(Assigned, PASSIGNED);

    //
    // Device assignment initializes its own array. The winner copy
    // overwrites the entire host buffer before any host reader uses it.
    //

    if (!GraphCuCanSkipCpuReplay(Graph)) {
        ZeroMemory(Graph->Assigned, (SIZE_T)Info->AssignedSizeInBytes);
    }

#undef ALLOC_HOST_ALIGNED_ARRAY

    Graph->Flags.Vertices3Dirty = TRUE;
    Graph->Flags.CoverageDirty = FALSE;

    //
    // Set the bitmap sizes and then allocate (or reallocate) the host bitmap
    // buffers.
    //

    Graph->DeletedEdgesBitmap.SizeOfBitMap = Graph->TotalNumberOfEdges;
    Graph->VisitedVerticesBitmap.SizeOfBitMap = Graph->NumberOfVertices;
    Graph->AssignedBitmap.SizeOfBitMap = Graph->NumberOfVertices;
    Graph->IndexBitmap.SizeOfBitMap = Graph->NumberOfVertices;

#define ALLOC_HOST_BITMAP_BUFFER(Name)                       \
    if (Info->Name##BufferSizeInBytes > 0) {                 \
        if (!Graph->Name.Buffer) {                           \
            Graph->Name.Buffer = (PULONG)(                   \
                Allocator->Vtbl->Malloc(                     \
                    Allocator,                               \
                    (ULONG_PTR)Info->Name##BufferSizeInBytes \
                )                                            \
            );                                               \
        } else {                                             \
            Graph->Name.Buffer = (PULONG)(                   \
                Allocator->Vtbl->ReAlloc(                    \
                    Allocator,                               \
                    Graph->Name.Buffer,                      \
                    (ULONG_PTR)Info->Name##BufferSizeInBytes \
                )                                            \
            );                                               \
        }                                                    \
        if (!Graph->Name.Buffer) {                           \
            Result = E_OUTOFMEMORY;                          \
            goto Error;                                      \
        }                                                    \
    }

    ALLOC_HOST_BITMAP_BUFFER(DeletedEdgesBitmap);
    ALLOC_HOST_BITMAP_BUFFER(VisitedVerticesBitmap);
    ALLOC_HOST_BITMAP_BUFFER(AssignedBitmap);
    ALLOC_HOST_BITMAP_BUFFER(IndexBitmap);

#undef ALLOC_HOST_BITMAP_BUFFER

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

#define ALLOC_HOST_ASSIGNED_ARRAY(Coverage_, Name, Type) \
    if (!(Coverage_)->Name) {                            \
        (Coverage_)->Name = (PASSIGNED_##Type##_COUNT)(  \
            Allocator->Vtbl->AlignedMalloc(              \
                Allocator,                               \
                (ULONG_PTR)Info->Name##SizeInBytes,      \
                YMMWORD_ALIGNMENT                        \
            )                                            \
        );                                               \
    } else {                                             \
        (Coverage_)->Name = (PASSIGNED_##Type##_COUNT)(  \
            Allocator->Vtbl->AlignedReAlloc(             \
                Allocator,                               \
                (Coverage_)->Name,                       \
                (ULONG_PTR)Info->Name##SizeInBytes,      \
                YMMWORD_ALIGNMENT                        \
            )                                            \
        );                                               \
    }                                                    \
    if (!(Coverage_)->Name) {                            \
        Result = E_OUTOFMEMORY;                          \
        goto Error;                                      \
    }

    //
    // Fill out the assigned memory coverage structure and allocate host
    // coverage arrays.
    //

    if (!IsUsingAssigned16(Graph)) {

        Coverage = &Graph->AssignedMemoryCoverage;

        ALLOC_HOST_ASSIGNED_ARRAY(Coverage, NumberOfAssignedPerPage, PAGE);
        ALLOC_HOST_ASSIGNED_ARRAY(Coverage,
                                  NumberOfAssignedPerCacheLine,
                                  CACHE_LINE);
        ALLOC_HOST_ASSIGNED_ARRAY(Coverage,
                                  NumberOfAssignedPerLargePage,
                                  LARGE_PAGE);

        if (Info->SubsetHitsPerGpuSectorSizeInBytes > 0) {
            if (!Coverage->SubsetHitsPerGpuSector) {
                Coverage->SubsetHitsPerGpuSector = (PULONG)(
                    Allocator->Vtbl->AlignedMalloc(
                        Allocator,
                        (ULONG_PTR)Info->SubsetHitsPerGpuSectorSizeInBytes,
                        YMMWORD_ALIGNMENT
                    )
                );
                if (!Coverage->SubsetHitsPerGpuSector) {
                    Result = E_OUTOFMEMORY;
                    goto Error;
                }
            } else {
                PULONG NewSubsetHitsPerGpuSector;

                NewSubsetHitsPerGpuSector = (PULONG)(
                    Allocator->Vtbl->AlignedReAlloc(
                        Allocator,
                        Coverage->SubsetHitsPerGpuSector,
                        (ULONG_PTR)Info->SubsetHitsPerGpuSectorSizeInBytes,
                        YMMWORD_ALIGNMENT
                    )
                );
                if (!NewSubsetHitsPerGpuSector) {
                    Result = E_OUTOFMEMORY;
                    goto Error;
                }
                Coverage->SubsetHitsPerGpuSector = NewSubsetHitsPerGpuSector;
            }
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

        ALLOC_HOST_ASSIGNED_ARRAY(Coverage16, NumberOfAssignedPerPage, PAGE);
        ALLOC_HOST_ASSIGNED_ARRAY(Coverage16,
                                  NumberOfAssignedPerCacheLine,
                                  CACHE_LINE);
        ALLOC_HOST_ASSIGNED_ARRAY(Coverage16,
                                  NumberOfAssignedPerLargePage,
                                  LARGE_PAGE);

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

#undef ALLOC_HOST_ASSIGNED_ARRAY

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
    if (!SpareGraph && WantsAssignedMemoryCoverageForKeysSubset(Graph)) {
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

    Graph->Flags.IsInfoLoaded = TRUE;
    Graph->LastLoadedNumberOfVertices = Graph->NumberOfVertices;

    if (Graph->CpuGraph) {
        Result = Graph->CpuGraph->Vtbl->LoadInfo(Graph->CpuGraph);
        if (FAILED(Result)) {
            PH_ERROR(GraphCuLoadInfo_CpuGraph_LoadInfo, Result);
            goto Error;
        }
        Graph->Vertices3 = Graph->CpuGraph->Vertices3;
        Graph->VertexPairs = Graph->CpuGraph->VertexPairs;
        Graph->Vtbl->RegisterSolved = Graph->CpuGraph->Vtbl->RegisterSolved;
    }

    //
    // Synchronize the prepared host Graph metadata (with device buffer pointers
    // substituted into the device snapshot) onto DeviceGraph.
    //

    CuResult = GraphCuSyncHostGraphToDevice(Graph,
                                            Cu,
                                            DeviceGraph,
                                            SolveContext->Stream);

    CU_CHECK(CuResult, MemcpyHtoDAsync);

    //
    // We're done, finish up.
    //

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

    return Result;

}

//
// Reserve one attempt per independent Chm02 solver. An exhausted worker
// retires without stopping its peers. The last worker checks whether the
// pass reached a solve-wide cap or needs a resize.
//

_Use_decl_annotations_
HRESULT
ReserveChm02Attempt(
    PGRAPH Graph
    )
{
    LONGLONG Attempts;
    LONGLONG Finished;
    ULONGLONG Total;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;

    for (;;) {
#ifdef PH_WINDOWS
        Attempts = InterlockedCompareExchange64(&Context->Attempts, 0, 0);
#else
        Attempts = __atomic_load_n(&Context->Attempts, __ATOMIC_RELAXED);
#endif
        Total = Context->TotalNumberOfAttemptsWithSmallerTableSizes +
                (ULONGLONG)Attempts;

        if (Context->FixedAttempts && Total >= Context->FixedAttempts) {
            return PH_S_FIXED_ATTEMPTS_REACHED;
        }
        if (Context->MaxAttempts && Total >= Context->MaxAttempts) {
            return PH_S_MAX_ATTEMPTS_REACHED;
        }

        if (Context->ResizeTableThreshold > 0 &&
            Attempts >= Context->ResizeTableThreshold) {
#ifdef PH_WINDOWS
            Finished = InterlockedCompareExchange64(&Context->FinishedCount,
                                                      0,
                                                      0);
#else
            Finished = __atomic_load_n(&Context->FinishedCount,
                                       __ATOMIC_RELAXED);
#endif
            if (FirstSolvedGraphWins(Context) || Finished == 0) {
                return PH_S_TABLE_RESIZE_IMMINENT;
            }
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

    PH_S_TABLE_RESIZE_IMMINENT - The reset was not performed as a table resize
        is imminent (and thus, attempts at solving this current graph can be
        stopped).

    PH_E_SYSTEM_CALL_FAILED - A system call failed.

--*/
{
    PCU Cu;
    PRTL Rtl;
    PRNG Rng;
    PGRAPH_INFO Info;
    HRESULT Result;
    CU_RESULT CuResult;
    PGRAPH DeviceGraph;
    BOOLEAN GpuOnly;
    BOOLEAN UseCpuGraph;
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
    // Only clear device Vertices3 when a previous attempt actually populated
    // it (failed HashKeys collision checks exit before touching Vertices3).
    // Order, PeeledVertices, and VertexPairs are overwritten on use, and
    // Assigned is zeroed on device inside GraphCuAssign on the winning solve.
    //

    if (Graph->Flags.Vertices3Dirty != FALSE) {
        if (Info->Vertices3SizeInBytes > 0) {
            ASSERT(0 == Info->Vertices3SizeInBytes -
                   ((Info->Vertices3SizeInBytes >> 3) << 3));
            CuResult = Cu->MemsetD8Async(
                Graph->CuDeviceVertices3,
                0,
                Info->Vertices3SizeInBytes,
                SolveContext->Stream
            );
            if (CU_FAILED(CuResult)) {
                CU_ERROR(GraphCuReset_MemsetD8Async_Vertices3_ZeroArray,
                         CuResult);
                Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
                goto Error;
            }
        }
        Graph->Flags.Vertices3Dirty = FALSE;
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
    // A GPU-only pool pairs the odd Philox subsequences for the GPU
    // with the even ones for its CPU oracle, relative to --RngSubsequence.
    // This preserves the RNG draws for a single GPU worker. Both graphs
    // share a logical attempt number, so GraphLoadNewSeeds now applies
    // its even-attempt rules to the GPU as well. The final seeds can
    // differ from earlier versions.
    //
    // Without an oracle or in a mixed pool, independent workers use the
    // reserved attempt directly.
    //
    // (Remember that the PRNG we support, Philox4x3210, is primarily included
    // in order to yield consistent benchmarking environments.  If actual graph
    // solving is being done in order to generate perfect hash tables, then the
    // --Rng=System should always be used, as this will yield much better random
    // numbers (at the expense of varying runtimes, so, not useful if you're
    // benchmarking).)
    //

    GpuOnly = (Context->CuConcurrency == Context->MaximumConcurrency);
    UseCpuGraph = (Graph->CpuGraph != NULL &&
                   !FirstSolvedGraphWinsAndSkipMemoryCoverage(Context));
    Rng = Graph->Rng;
    Result = Rng->Vtbl->InitializePseudo(
        Rng,
        Context->RngId,
        &Context->RngFlags,
        Context->RngSeed,
        Context->RngSubsequence + Graph->Attempt +
            (GpuOnly && UseCpuGraph ? Graph->Attempt - 1 : 0),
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
        goto CopyGraphToDevice;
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

CopyGraphToDevice:

    //
    // Synchronize the reset host-backed Graph metadata (with device buffer
    // pointers substituted into the device snapshot) onto DeviceGraph.
    //

    DeviceGraph = Graph->CuDeviceGraph;
    CuResult = GraphCuSyncHostGraphToDevice(Graph,
                                            Cu,
                                            DeviceGraph,
                                            SolveContext->Stream);

    CU_CHECK(CuResult, MemcpyHtoDAsync);

    if (UseCpuGraph) {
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
    PGRAPH DeviceGraph;

    Result = GraphLoadNewSeeds(Graph);
    if (FAILED(Result)) {
        PH_ERROR(GraphCuLoadNewSeeds, Result);
        goto End;
    }

    Cu = Graph->CuSolveContext->DeviceContext->Cu;
    DeviceGraph = Graph->CuDeviceGraph;
    CuResult = Cu->MemcpyHtoDAsync((CU_DEVICE_POINTER)&DeviceGraph->Seeds[0],
                                   Graph->Seeds,
                                   Graph->NumberOfSeeds * sizeof(ULONG),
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

#define DEFINE_VALIDATE_GPU_ORDER(Name,                               \
                                  OrderType,                          \
                                  EdgeType,                           \
                                  Vertex3Type,                        \
                                  Edge3Type,                          \
                                  OrderField,                         \
                                  VerticesField,                      \
                                  EdgesField)                         \
static                                                           \
HRESULT                                                          \
Name(                                                            \
    _In_ PGRAPH Graph,                                           \
    _Out_opt_ PULONG InvalidIndexPointer,                        \
    _Out_opt_ PLONG InvalidEdgePointer,                          \
    _Out_opt_ PULONG Degree1Pointer,                             \
    _Out_opt_ PULONG Degree2Pointer,                             \
    _Out_opt_ PCSTR *ReasonPointer                               \
    )                                                            \
{                                                                \
    LONG SignedEdge;                                             \
    ULONG Index;                                                 \
    ULONG NumberOfKeys;                                          \
    ULONG NumberOfVertices;                                      \
    PGRAPH CpuGraph;                                             \
    PRTL Rtl = Graph->Rtl;                                       \
    PBYTE Seen = NULL;                                           \
    HRESULT Result = S_OK;                                       \
    OrderType *Order;                                            \
    EdgeType Edge;                                               \
    Edge3Type *Edge3 = NULL;                                     \
    Edge3Type *Edges;                                            \
    Vertex3Type *Vertex1 = NULL;                                 \
    Vertex3Type *Vertex2 = NULL;                                 \
    Vertex3Type *ScratchVertices = NULL;                         \
                                                                 \
    CpuGraph = Graph->CpuGraph;                                  \
    NumberOfKeys = CpuGraph->NumberOfKeys;                       \
    NumberOfVertices = CpuGraph->NumberOfVertices;               \
    Order = (OrderType *)Graph->OrderField;                      \
    Edges = (Edge3Type *)CpuGraph->EdgesField;                   \
                                                                 \
    if (InvalidIndexPointer) {                                   \
        *InvalidIndexPointer = (ULONG)-1;                        \
    }                                                            \
    if (InvalidEdgePointer) {                                    \
        *InvalidEdgePointer = -1;                                \
    }                                                            \
    if (Degree1Pointer) {                                        \
        *Degree1Pointer = 0;                                     \
    }                                                            \
    if (Degree2Pointer) {                                        \
        *Degree2Pointer = 0;                                     \
    }                                                            \
    if (ReasonPointer) {                                         \
        *ReasonPointer = "unknown";                              \
    }                                                            \
                                                                 \
    ScratchVertices = (Vertex3Type *)(                           \
        calloc(NumberOfVertices, sizeof(*ScratchVertices))        \
    );                                                           \
    Seen = (PBYTE)calloc(NumberOfKeys, sizeof(*Seen));           \
                                                                 \
    if (!ScratchVertices || !Seen) {                             \
        Result = E_OUTOFMEMORY;                                  \
        if (ReasonPointer) {                                     \
            *ReasonPointer = "oom";                              \
        }                                                        \
        goto End;                                                \
    }                                                            \
                                                                 \
    if (CpuGraph->Flags.UsingPackedVertices3 != FALSE &&         \
        CpuGraph->Flags.AttemptPromotedVertices3 == FALSE &&     \
        sizeof(*ScratchVertices) == sizeof(VERTEX3)) {           \
        for (Index = 0; Index < NumberOfVertices; Index++) {     \
            ULONG Packed = CpuGraph->PackedVertices3[Index];     \
            ScratchVertices[Index].Degree =                      \
                (EdgeType)(Packed >> 24);                        \
            ScratchVertices[Index].Edges =                       \
                (EdgeType)(Packed & 0x00FFFFFFu);                \
        }                                                        \
    } else {                                                     \
        CopyMemory(ScratchVertices,                              \
                   CpuGraph->VerticesField,                      \
                   NumberOfVertices * sizeof(*ScratchVertices)); \
    }                                                            \
                                                                 \
    for (Index = NumberOfKeys; Index > 0; Index--) {             \
        ULONG OrderIndex;                                        \
                                                                 \
        Vertex1 = NULL;                                          \
        Vertex2 = NULL;                                          \
                                                                 \
        OrderIndex = Index - 1;                                  \
                                                                 \
        SignedEdge = (LONG)Order[OrderIndex];                    \
                                                                 \
        if (SignedEdge < 0 || (ULONG)SignedEdge >= NumberOfKeys) { \
            Result = PH_E_INVARIANT_CHECK_FAILED;                \
            if (ReasonPointer) {                                 \
                *ReasonPointer = "out_of_range";                 \
            }                                                    \
            goto Invalid;                                        \
        }                                                        \
                                                                 \
        Edge = (EdgeType)SignedEdge;                             \
                                                                 \
        if (Seen[Edge]) {                                        \
            Result = PH_E_INVARIANT_CHECK_FAILED;                \
            if (ReasonPointer) {                                 \
                *ReasonPointer = "duplicate_edge";               \
            }                                                    \
            goto Invalid;                                        \
        }                                                        \
                                                                 \
        Seen[Edge] = TRUE;                                       \
        Edge3 = &Edges[Edge];                                    \
        Vertex1 = &ScratchVertices[Edge3->Vertex1];              \
        Vertex2 = &ScratchVertices[Edge3->Vertex2];              \
                                                                 \
        if (Vertex1->Degree == 0 || Vertex2->Degree == 0) {      \
            Result = PH_E_INVARIANT_CHECK_FAILED;                \
            if (ReasonPointer) {                                 \
                *ReasonPointer = "edge_already_removed";         \
            }                                                    \
            goto Invalid;                                        \
        }                                                        \
                                                                 \
        if (Vertex1->Degree != 1 && Vertex2->Degree != 1) {      \
            Result = PH_E_INVARIANT_CHECK_FAILED;                \
            if (ReasonPointer) {                                 \
                *ReasonPointer = "no_degree1_endpoint";          \
            }                                                    \
            goto Invalid;                                        \
        }                                                        \
                                                                 \
        Vertex1->Degree -= 1;                                    \
        Vertex1->Edges ^= Edge;                                  \
        Vertex2->Degree -= 1;                                    \
        Vertex2->Edges ^= Edge;                                  \
    }                                                            \
                                                                 \
    for (Index = 0; Index < NumberOfVertices; Index++) {         \
        if (ScratchVertices[Index].Degree != 0) {                \
            Result = PH_E_INVARIANT_CHECK_FAILED;                \
            if (ReasonPointer) {                                 \
                *ReasonPointer = "residual_degree";              \
            }                                                    \
            if (InvalidIndexPointer) {                           \
                *InvalidIndexPointer = Index;                    \
            }                                                    \
            if (Degree1Pointer) {                                \
                *Degree1Pointer = ScratchVertices[Index].Degree; \
            }                                                    \
            if (InvalidEdgePointer) {                            \
                *InvalidEdgePointer = -1;                        \
            }                                                    \
            goto End;                                            \
        }                                                        \
    }                                                            \
                                                                 \
    if (ReasonPointer) {                                         \
        *ReasonPointer = "ok";                                   \
    }                                                            \
    goto End;                                                    \
                                                                 \
Invalid:                                                         \
    if (InvalidIndexPointer) {                                   \
        *InvalidIndexPointer = (Index > 0 ? Index - 1 : 0);      \
    }                                                            \
    if (InvalidEdgePointer) {                                    \
        *InvalidEdgePointer = SignedEdge;                        \
    }                                                            \
    if (Degree1Pointer) {                                        \
        *Degree1Pointer = Vertex1 ? (ULONG)Vertex1->Degree : 0;  \
    }                                                            \
    if (Degree2Pointer) {                                        \
        *Degree2Pointer = Vertex2 ? (ULONG)Vertex2->Degree : 0;  \
    }                                                            \
                                                                 \
End:                                                             \
    if (Seen) {                                                  \
        free(Seen);                                              \
    }                                                            \
    if (ScratchVertices) {                                       \
        free(ScratchVertices);                                   \
    }                                                            \
    return Result;                                               \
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

    //
    // Keys have already been prepared on the GPU, so we don't need to use
    // these parameters.
    //

    UNREFERENCED_PARAMETER(NumberOfKeys);
    UNREFERENCED_PARAMETER(Keys);

    Cu = Graph->CuSolveContext->DeviceContext->Cu;

    QueryPerformanceCounter(&Start);

    Result = Cu->AddKeys(Graph,
                         Graph->CuBlocksPerGrid,
                         Graph->CuThreadsPerBlock,
                         Graph->CuSharedMemory);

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
    BOOLEAN Compare;
    HRESULT Result;
    PGRAPH_INFO Info;
    ULONG NumberOfKeys;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_CONTEXT Context;

#if 0
    PGRAPH DeviceGraph;
    SIZE_T SizeInBytes;
    CU_RESULT CuResult;
    CU_DEVICE_POINTER DeviceVertexPairs;
#endif
    PPH_CU_SOLVE_CONTEXT SolveContext;

    SolveContext = Graph->CuSolveContext;
    Cu = SolveContext->DeviceContext->Cu;

    QueryPerformanceCounter(&Start);

    Result = Cu->IsAcyclic(Graph,
                           Graph->CuBlocksPerGrid,
                           Graph->CuThreadsPerBlock,
                           Graph->CuSharedMemory);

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
    // If we weren't acyclic, return.
    //

    if (Result == PH_E_GRAPH_CYCLIC_FAILURE) {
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
    }
    if (FAILED(Result)) {
        return Result;
    }

#if 0

    //
    // We successfully used the GPU to determine that the graph was acyclic.
    // We now need to repeat the process on the CPU graph as a prerequisite to
    // performing the solving step.
    //
    // First, copy the vertex pairs from the GPU to the CPU.  Then, dispatch
    // a CPU graph call to IsAcyclic(), which will prime the Order[] array
    // correctly.
    //

    DeviceGraph = Graph->CuDeviceGraph;
    DeviceVertexPairs = (CU_DEVICE_POINTER)DeviceGraph->VertexPairs;
    if (IsUsingAssigned16(Graph)) {
        SizeInBytes = Graph->NumberOfVertices * sizeof(VERTEX16_PAIR);
    } else {
        SizeInBytes = Graph->NumberOfVertices * sizeof(VERTEX_PAIR);
    }
    CuResult = Cu->MemcpyDtoHAsync((PVOID)Graph->VertexPairs,
                                  (CU_DEVICE_POINTER)DeviceVertexPairs,
                                  SizeInBytes,
                                  SolveContext->Stream);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(GraphCuIsAcyclic_MemcpyDtoHAsync_VertexPairs, CuResult);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    //
    // Synchronize the stream before calling IsAcyclic() on the CPU graph.
    //

    CuResult = Cu->StreamSynchronize(SolveContext->Stream);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(GraphCuIsAcyclic_StreamSynchronize, CuResult);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    //
    // Now, finally, repeat the IsAcyclic() call on the CPU graph.
    //

#endif

    //
    // Initialize aliases.
    //

    Info = Graph->Info;
    Context = Info->Context;
    Rtl = Context->Rtl;
    Table = Context->Table;
    Compare = (Table->TableCreateFlags.CompareGpuAndCpuGraphs != FALSE);
    NumberOfKeys = Table->Keys->NumberOfKeys.LowPart;
    Keys = (PKEY)Table->Keys->KeyArrayBaseAddress;

    ASSERT(Graph->CpuGraph != NULL);
    ASSERT(Graph->Impl == 3);

    //
    // Only update CPU graph state and comparison counters on replay.
    //

    if (GraphCuCanSkipCpuReplay(Graph)) {
        goto Acyclic;
    }

    //
    // First-winner mode can skip the full CPU reset. A previous peel
    // may have left state behind on a retry or a reused graph. Clear
    // that state without consuming another solver attempt.
    //

    Graph->CpuGraph->Flags.Shrinking = FALSE;
    Graph->CpuGraph->Flags.IsAcyclic = FALSE;
    Graph->CpuGraph->DeletedEdgeCount = 0;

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
        goto End;
    }
    InterlockedIncrement64(&Context->GpuAndCpuAddKeysSuccess);

    //
    // GPU assignment reads the device order directly. Copy it back only
    // for the debug oracle or an explicit CPU comparison.
    //

    if (IsCudaDebugGraph(Graph) || Compare) {

        BOOLEAN Report;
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

        Report = (IsCudaDebugGraph(Graph) ||
                  (!Table->TableCreateFlags.Silent &&
                   !Table->TableCreateFlags.Quiet));

        CpuAcyclicResult = Graph->CpuGraph->Vtbl->IsAcyclic(Graph->CpuGraph);
        if (Report) {
            if (FAILED(GpuOrderValidationResult)) {
                fprintf(stderr,
                        "[GraphCuIsAcyclic] GpuOrderValidationResult=0x%08x "
                        "reason=%s index=%u edge=%ld degree1=%u degree2=%u\n",
                        (unsigned)GpuOrderValidationResult,
                        Reason,
                        (unsigned)MismatchIndex,
                        (long)InvalidEdge,
                        (unsigned)Degree1,
                        (unsigned)Degree2);
            } else {
                fprintf(stderr,
                        "[GraphCuIsAcyclic] GpuOrderValidationResult=0x%08x\n",
                        (unsigned)GpuOrderValidationResult);
                fprintf(stderr, "PH_CHM02_CUDA_ORDER_OK\n");
            }
            fprintf(stderr,
                    "[GraphCuIsAcyclic] CpuAcyclicOracleResult=0x%08x\n",
                    (unsigned)CpuAcyclicResult);
        }

        //
        // A cycle can invalidate the GPU order as well. Account for the
        // CPU result before rejecting either comparison.
        //

        if (CpuAcyclicResult == PH_E_GRAPH_CYCLIC_FAILURE) {
            InterlockedIncrement64(
                &Context->GpuIsAcyclicButCpuIsCyclicFailures);
        }

        if (SUCCEEDED(GpuOrderValidationResult) && SUCCEEDED(CpuAcyclicResult)) {
            InterlockedIncrement64(&Context->GpuAndCpuIsAcyclicSuccess);
        } else if (Compare) {
            Result = (FAILED(GpuOrderValidationResult) ?
                      GpuOrderValidationResult : CpuAcyclicResult);
            goto End;
        }

        //
        // Independent valid peel orders may differ. A direct order
        // comparison is diagnostic only.
        //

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

        CopyMemory(Graph->CpuGraph->Order,
                   Graph->Order,
                   (SIZE_T)Info->OrderSizeInBytes);
    }

    Graph->CpuGraph->Flags.IsAcyclic = TRUE;
    Graph->CpuGraph->DeletedEdgeCount = NumberOfKeys;

    if (IsUsingAssigned16(Graph)) {
        Graph->CpuGraph->Order16Index = 0;
    } else {
        Graph->CpuGraph->OrderIndex = 0;
    }

Acyclic:

    Graph->Flags.IsAcyclic = TRUE;
    Graph->DeletedEdgeCount = NumberOfKeys;
    Graph->OrderIndex = 0;

End:

    //
    // The GPU already accepted this graph. An explicit comparison must
    // report a CPU-only collision or cycle instead of retrying new seeds.
    //

    if (FAILED(Result) && Compare) {
        Graph->Flags.IsAcyclic = FALSE;
        Graph->CpuGraph->Flags.IsAcyclic = FALSE;
        if (Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE ||
            Result == PH_E_GRAPH_CYCLIC_FAILURE) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
        }
    }

    QueryPerformanceCounter(&End);
    CaptureCuElapsedMicroseconds(Graph,
                                 Start,
                                 End,
                                 &Graph->CuIsAcyclicElapsedMicroseconds);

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

    if (USES_CU_COVERAGE(Graph)) {
        Result = Cu->AssignedCoverage(Graph, CuCoverageCalculate);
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
    CuResult = Cu->CtxPushCurrent(DeviceContext->Context);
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

    CuResult = Cu->CtxPopCurrent(NULL);
    if (CU_FAILED(CuResult)) {
        CU_ERROR(GraphCuVerify_CtxPopCurrent, CuResult);
        if (SUCCEEDED(Result)) {
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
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

/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    Graph.c

Abstract:

    This module implements generic graph functionality.

--*/

#include "stdafx.h"
#include "PerfectHashEventsPrivate.h"
#include "GraphKeyDelta.h"
#include "GraphTune.h"
#ifndef PH_WINDOWS
#include <unistd.h>
#endif
#ifdef PH_USE_CUDA
#include "Chm02Private.h"
#endif

//
// Forward decl.
//

GRAPH_ADD_KEYS GraphHashKeysThenAdd;
GRAPH_ADD_KEYS GraphAddKeys3;
GRAPH_ADD_KEYS GraphHashKeysThenAdd3;
GRAPH_ADD_KEYS GraphAddKeysOriginalSeededHashRoutines;
GRAPH_VERIFY GraphVerifyOriginalSeededHashRoutines;
GRAPH_ASSIGN GraphAssign;
GRAPH_ASSIGN GraphAssign2;
GRAPH_ASSIGN GraphAssign3;
GRAPH_IS_ACYCLIC GraphIsAcyclic;
GRAPH_IS_ACYCLIC GraphIsAcyclic3;

#if defined(_M_AMD64) || defined(_M_X64) || defined(__x86_64__)
#if !defined(PH_MAC)
#define PH_DECLARE_AVX_HASH_KEYS(Name)               \
    GRAPH_HASH_KEYS GraphHashKeys##Name##_AVX2;      \
    GRAPH_HASH_KEYS GraphHashKeys##Name##_AVX512;    \
    GRAPH_HASH_KEYS GraphHashKeys16##Name##_AVX2;    \
    GRAPH_HASH_KEYS GraphHashKeys16##Name##_AVX512;

PH_DECLARE_AVX_HASH_KEYS(MultiplyShiftR)
PH_DECLARE_AVX_HASH_KEYS(MultiplyShiftRX)
PH_DECLARE_AVX_HASH_KEYS(Mulshrolate2RX)
PH_DECLARE_AVX_HASH_KEYS(Mulshrolate4RX)
PH_DECLARE_AVX_HASH_KEYS(XorShiftMultiplyRX)
PH_DECLARE_AVX_HASH_KEYS(MultiplyXorShiftMultiplyRX)

#undef PH_DECLARE_AVX_HASH_KEYS
#endif

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("xsave")))
#endif
static
ULONGLONG
PhGraphReadXcr0(
    VOID
    )
{
    return (ULONGLONG)_xgetbv(0);
}

static
BOOLEAN
PhGraphHostHasAvx2(
    _In_opt_ PRTL Rtl
    )
{
    if (!ARGUMENT_PRESENT(Rtl) ||
        Rtl->CpuFeatures.AVX2 == FALSE ||
        Rtl->CpuFeatures.OSXSAVE == FALSE) {
        return FALSE;
    }
    return ((PhGraphReadXcr0() & 0x6ULL) == 0x6ULL);
}

static
BOOLEAN
PhGraphHostHasAvx512(
    _In_opt_ PRTL Rtl
    )
{
    if (!ARGUMENT_PRESENT(Rtl) ||
        Rtl->CpuFeatures.AVX512F == FALSE ||
        Rtl->CpuFeatures.AVX512VL == FALSE ||
        Rtl->CpuFeatures.AVX512BW == FALSE ||
        Rtl->CpuFeatures.AVX512DQ == FALSE ||
        Rtl->CpuFeatures.OSXSAVE == FALSE) {
        return FALSE;
    }
    return ((PhGraphReadXcr0() & 0xE6ULL) == 0xE6ULL);
}
#endif

GRAPH_HASH_KEYS GraphHashKeysJitBound;
GRAPH_HASH_KEYS GraphHashKeys16JitBound;

//
// Forward decls of 16-bit hash/assigned impls.
//

GRAPH_ASSIGN GraphAssign16;
GRAPH_ADD_KEYS GraphAddKeys16;
GRAPH_HASH_KEYS GraphHashKeys16;
GRAPH_IS_ACYCLIC GraphIsAcyclic16;
GRAPH_ADD_KEYS GraphHashKeysThenAdd16;

static
VOID
GraphSelectSimdHashKeysRoutine(
    _Inout_ PGRAPH Graph,
    _In_ PRTL Rtl,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags,
    _In_ BOOLEAN UseAssigned16
    )
{
    Graph->Flags.UsedAvx2HashFunction = FALSE;
    Graph->Flags.UsedAvx512HashFunction = FALSE;

    if (TableCreateFlags.HashAllKeysFirst == FALSE) {
        return;
    }

#if (defined(_M_AMD64) || defined(_M_X64) || defined(__x86_64__)) && !defined(PH_MAC)
    {
        const BOOLEAN UseAvx512 =
            (TableCreateFlags.TryUseAvx512HashFunction != FALSE) &&
            PhGraphHostHasAvx512(Rtl);
        const BOOLEAN UseAvx2 =
            (!UseAvx512) &&
            (TableCreateFlags.TryUseAvx2HashFunction != FALSE) &&
            PhGraphHostHasAvx2(Rtl);

#define PH_DISPATCH_X64_HASH_KEYS(Name)                                        \
        case PerfectHashHash##Name##FunctionId:                                \
            if (UseAvx512) {                                                   \
                Graph->Vtbl->HashKeys = UseAssigned16                          \
                    ? GraphHashKeys16##Name##_AVX512                           \
                    : GraphHashKeys##Name##_AVX512;                            \
                Graph->Flags.UsedAvx512HashFunction = TRUE;                    \
            } else if (UseAvx2) {                                              \
                Graph->Vtbl->HashKeys = UseAssigned16                          \
                    ? GraphHashKeys16##Name##_AVX2                             \
                    : GraphHashKeys##Name##_AVX2;                              \
                Graph->Flags.UsedAvx2HashFunction = TRUE;                      \
            }                                                                  \
            break;

        switch ((ULONG)HashFunctionId) {
            PH_DISPATCH_X64_HASH_KEYS(MultiplyShiftR)
            PH_DISPATCH_X64_HASH_KEYS(MultiplyShiftRX)
            PH_DISPATCH_X64_HASH_KEYS(Mulshrolate2RX)
            PH_DISPATCH_X64_HASH_KEYS(Mulshrolate4RX)
            PH_DISPATCH_X64_HASH_KEYS(XorShiftMultiplyRX)
            PH_DISPATCH_X64_HASH_KEYS(MultiplyXorShiftMultiplyRX)
            default:
                break;
        }

#undef PH_DISPATCH_X64_HASH_KEYS
    }

#else
    UNREFERENCED_PARAMETER(Rtl);
    UNREFERENCED_PARAMETER(HashFunctionId);
    UNREFERENCED_PARAMETER(UseAssigned16);
#endif
}

//
// Native 64-bit keys use the same edge storage, peeling and assignment
// routines as 32-bit keys. Only the pass producing vertex pairs and the
// verification pass consume the original keys.
//

static GRAPH_HASH_KEYS GraphHashKeysNative64;
static GRAPH_VERIFY GraphVerifyNative64;

_Use_decl_annotations_
static
HRESULT
GraphHashKeysNative64(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    ULONG Edge;
    VERTEX_PAIR Pair;
    PULONGLONG Source;
    HRESULT Result = S_OK;
    CHM01_NATIVE_HASH Hash;
    PPERFECT_HASH_TABLE Table;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    //
    // The shared HashKeys callback uses PKEY (32 bits). Obtain the
    // full-width buffer from the keys instance instead.
    //

    UNREFERENCED_PARAMETER(Keys);
    Table = Graph->Context->Table;
    Source = (PULONGLONG)Table->Keys->KeyArrayBaseAddress;
    START_GRAPH_COUNTER();

    PhChm01PrepareHash64(Table, &Graph->FirstSeed, &Hash);
    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        Pair.AsULongLong = PhChm01HashPair64(Table, Source[Edge], &Hash);
        if (Pair.Vertex1 == Pair.Vertex2) {
            Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
            break;
        }
        if (IsUsingAssigned16(Graph)) {
            Graph->Vertex16Pairs[Edge].Vertex1 = (USHORT)Pair.Vertex1;
            Graph->Vertex16Pairs[Edge].Vertex2 = (USHORT)Pair.Vertex2;
        } else {
            Graph->VertexPairs[Edge] = Pair;
        }
    }

    STOP_GRAPH_COUNTER(HashKeys);

    return GraphPostHashKeys(Result, Graph);
}

_Use_decl_annotations_
static
HRESULT
GraphVerifyNative64(
    PGRAPH Graph
    )
{
    ULONG Edge;
    ULONG Index;
    PULONGLONG Keys;
    CHM01_NATIVE_HASH Hash;
    PPERFECT_HASH_TABLE Table;

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }
    if (SkipGraphVerification(Graph)) {
        return PH_S_GRAPH_VERIFICATION_SKIPPED;
    }

    Table = Graph->Context->Table;
    Keys = (PULONGLONG)Table->Keys->KeyArrayBaseAddress;

    PhChm01PrepareHash64(Table, &Graph->FirstSeed, &Hash);
    for (Edge = 0; Edge < Graph->NumberOfKeys; Edge++) {
        Index = PhChm01Index64(Table,
                               Keys[Edge],
                               &Hash,
                               Graph->Assigned,
                               IsUsingAssigned16(Graph));
        if (Index != Edge) {
            return PH_E_COLLISIONS_ENCOUNTERED_DURING_GRAPH_VERIFICATION;
        }
    }
    return S_OK;
}

//
// COM scaffolding routines for initialization and rundown.
//

// Select routines consistently for new graphs and graphs resized to 32 bits.
static
VOID
GraphInitializeRoutines(
    PGRAPH Graph,
    PPERFECT_HASH_TABLE Table,
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags
    )
{
    PRTL Rtl = Graph->Rtl;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId = Table->HashFunctionId;

    //
    // Override vtbl methods based on table state and table create flags.
    // Note that in FastRange mode, Table->State.UsingAssigned16 is enabled up
    // to 65,536 keys, while the 16-bit graph solver (VERTEX16 / ORDER16) is
    // only used when vertices <= 65,536, edges <= 32,768, and keys <= 32,767.
    //

    if (Table->State.UsingAssigned16 != FALSE &&
        (Table->Keys == NULL || Table->Keys->NumberOfKeys.QuadPart <= 0x7fffULL) &&
        ((Graph->Info == NULL) ||
         (((Graph->Info->Dimensions.NumberOfVertices - 1) <= 0x0000ffff) &&
          (Graph->Info->Dimensions.NumberOfEdges <= 0x00008000)))) {

        Graph->Flags.UsingAssigned16 = TRUE;
        Graph->Vtbl->HashKeys = GraphHashKeys16;
        Graph->Vtbl->AddKeys = GraphAddKeys16;
        Graph->Vtbl->Verify = GraphVerify16;
        Graph->Vtbl->IsAcyclic = GraphIsAcyclic16;
        Graph->Vtbl->Assign = GraphAssign16;
        Graph->Vtbl->RegisterSolved = GraphRegisterSolved16;

        Graph->Vtbl->CalculateAssignedMemoryCoverage =
            GraphCalculateAssigned16MemoryCoverage;

        if (TableCreateFlags.HashAllKeysFirst != FALSE) {
            Graph->Vtbl->AddKeys = GraphHashKeysThenAdd16;

            GraphSelectSimdHashKeysRoutine(Graph,
                                           Rtl,
                                           HashFunctionId,
                                           TableCreateFlags,
                                           TRUE);

            if (TableCreateFlags.TryUseJitHashFunction &&
                Table->State.UsingBipartite == FALSE &&
                Table->State.UsingFastRange == FALSE) {
                PERFECT_HASH_TABLE_COMPILE_FLAGS HashJitFlags;
                HRESULT HashJitResult;

                HashJitFlags.AsULong = 0;
                HashJitFlags.Jit = TRUE;
                HashJitFlags.JitHash16Ex = TRUE;
                HashJitFlags.JitHash16Ex32x4 = TRUE;
                HashJitFlags.JitHash16Ex32x8 = TRUE;
                HashJitFlags.JitHash16Ex32x16 = TRUE;
                HashJitFlags.JitVectorHash16Ex32x4 = TRUE;
                HashJitFlags.JitVectorHash16Ex32x8 = TRUE;
                HashJitFlags.JitVectorHash16Ex32x16 = TRUE;
                HashJitFlags.JitMaxIsa = PerfectHashJitMaxIsaAuto;

                HashJitResult = PerfectHashTableCompileHashJit(Table,
                                                               &HashJitFlags);
                if (SUCCEEDED(HashJitResult) &&
                    ARGUMENT_PRESENT(Table->HashJit) &&
                    Table->HashJit->Flags.Valid) {
                    Graph->Vtbl->HashKeys = GraphHashKeys16JitBound;
                    Graph->Flags.UsedAvx2HashFunction = FALSE;
                    Graph->Flags.UsedAvx512HashFunction = FALSE;
                }
            }
        }

    } else if (TableCreateFlags.UseOriginalSeededHashRoutines != FALSE) {

        ASSERT(TableCreateFlags.HashAllKeysFirst == FALSE);
        Graph->Vtbl->AddKeys = GraphAddKeysOriginalSeededHashRoutines;
        Graph->Vtbl->Verify = GraphVerifyOriginalSeededHashRoutines;

    } else {

        ASSERT(Graph->Vtbl->HashKeys == GraphHashKeys);
        ASSERT(Graph->Vtbl->AddKeys == GraphAddKeys);
        ASSERT(Graph->Vtbl->Verify == GraphVerify);

        if (TableCreateFlags.HashAllKeysFirst != FALSE) {
            Graph->Vtbl->AddKeys = GraphHashKeysThenAdd;

            GraphSelectSimdHashKeysRoutine(Graph,
                                           Rtl,
                                           HashFunctionId,
                                           TableCreateFlags,
                                           FALSE);

            if (TableCreateFlags.TryUseJitHashFunction &&
                Graph->Flags.UsingAssigned16 == FALSE &&
                Table->State.UsingBipartite == FALSE &&
                Table->State.UsingFastRange == FALSE) {
                PERFECT_HASH_TABLE_COMPILE_FLAGS HashJitFlags;
                HRESULT HashJitResult;

                HashJitFlags.AsULong = 0;
                HashJitFlags.Jit = TRUE;
                HashJitFlags.JitHashEx = TRUE;
                HashJitFlags.JitHashEx32x4 = TRUE;
                HashJitFlags.JitHashEx32x8 = TRUE;
                HashJitFlags.JitHashEx32x16 = TRUE;
                HashJitFlags.JitVectorHashEx32x4 = TRUE;
                HashJitFlags.JitVectorHashEx32x8 = TRUE;
                HashJitFlags.JitVectorHashEx32x16 = TRUE;
                HashJitFlags.JitMaxIsa = PerfectHashJitMaxIsaAuto;

                HashJitResult = PerfectHashTableCompileHashJit(Table,
                                                               &HashJitFlags);
                if (SUCCEEDED(HashJitResult) &&
                    ARGUMENT_PRESENT(Table->HashJit) &&
                    Table->HashJit->Flags.Valid) {
                    Graph->Vtbl->HashKeys = GraphHashKeysJitBound;
                    Graph->Flags.UsedAvx2HashFunction = FALSE;
                    Graph->Flags.UsedAvx512HashFunction = FALSE;
                }
            }
        }
    }

#ifdef PH_HAS_ARM64_NEON
    if (TableCreateFlags.HashAllKeysFirst &&
        !TableCreateFlags.DoNotTryUseNeonHashFunction &&
        IsGoodPerfectHashHashFunctionId(HashFunctionId) &&
        (Graph->Vtbl->HashKeys == GraphHashKeys ||
         Graph->Vtbl->HashKeys == GraphHashKeys16) &&
        GraphHasNeon()) {
        Graph->Vtbl->HashKeys = GraphHashKeys_NEON;
    }
#endif

#if defined(_M_AMD64) || defined(_M_X64) || defined(__x86_64__)

    //
    // Use the optimized AVX2 routine for calculating assigned memory coverage
    // if the CPU and OS support AVX2 (including OSXSAVE/XCR0) and we haven't
    // been told *not* to use it.
    //

    if (TableCreateFlags.DoNotTryUseAvx2MemoryCoverageFunction == FALSE &&
        PhGraphHostHasAvx2(Rtl) != FALSE &&
        Graph->Flags.UsingAssigned16 == FALSE) {

        Graph->Vtbl->CalculateAssignedMemoryCoverage =
            GraphCalculateAssignedMemoryCoverage_AVX2;
        Graph->Flags.UsedAvx2MemoryCoverageFunction = TRUE;
    }

#elif defined(PH_HAS_ARM64_NEON)

    //
    // DoNotTryUseNeonHashFunction controls hashing only.  Keep coverage
    // dispatch independent so comparisons can isolate the hash routine.
    //

    if (!IsUsingAssigned16(Graph) && GraphHasNeon()) {
        Graph->Vtbl->CalculateAssignedMemoryCoverage =
            GraphCalculateAssignedMemoryCoverage_NEON;
    }

#endif

}

static
HRESULT
GraphValidateInputs(
    _In_ PPERFECT_HASH_TABLE Table
    )
{
    PPERFECT_HASH_CONTEXT Context = Table->Context;

    if (Table->TableCreateFlags.UseOriginalSeededHashRoutines &&
        Table->GraphImpl != 1) {
        return PH_E_INVALID_GRAPH_IMPL;
    }

    //
    // Assigned-memory predicates can score a probe stream without
    // endpoint coverage or tuning. Validate it before any worker uses
    // it. Each probe can contribute two hits to the same ULONG counter.
    //

    if (Context && BestMemoryCoverageForKeysSubset(Context)) {
        PKEYS_SUBSET Subset = Context->KeysSubset;

        if (!Subset || !Subset->Values || !Subset->NumberOfValues ||
            Subset->NumberOfValues > 0x7fffffffu ||
            (Subset->ValueSizeInBytes &&
             Subset->ValueSizeInBytes != sizeof(ULONG))) {
            return PH_E_INVALID_TABLE_CREATE_PARAMETERS_FOR_FIND_BEST_GRAPH;
        }
    }

    return S_OK;
}

GRAPH_INITIALIZE GraphInitialize;

_Use_decl_annotations_
HRESULT
GraphInitialize(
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
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }

    Graph->SizeOfStruct = sizeof(*Graph);
#ifdef PH_HAS_ARM64_NEON
    Graph->NeonCache = NULL;
#endif

    //
    // Load the items we need from the TLS context.
    //

    TlsContext = PerfectHashTlsEnsureContext();
    Table = TlsContext->Table;
    if (!Table) {
        return E_UNEXPECTED;
    }

    //
    // Reject incompatible input before Chm01 starts preparing files or
    // submits console work. SetInfo runs after those callbacks can start.
    //

    Result = GraphValidateInputs(Table);
    if (FAILED(Result)) {
        return Result;
    }

    TableCreateFlags.AsULongLong = TlsContext->TableCreateFlags.AsULongLong;
    HashFunctionId = Table->HashFunctionId;

    //
    // Create Rtl and Allocator components.
    //

    Result = Graph->Vtbl->CreateInstance(Graph,
                                         NULL,
                                         &IID_PERFECT_HASH_RTL,
                                         PPV(&Graph->Rtl));

    if (FAILED(Result)) {
        goto Error;
    }

    Result = Graph->Vtbl->CreateInstance(Graph,
                                         NULL,
                                         &IID_PERFECT_HASH_ALLOCATOR,
                                         PPV(&Graph->Allocator));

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

#ifdef PH_USE_CUDA
    Graph->HashFunctionId = HashFunctionId;
#endif

    GraphInitializeRoutines(Graph, Table, TableCreateFlags);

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


GRAPH_RUNDOWN GraphRundown;

_Use_decl_annotations_
VOID
GraphRundown(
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
    //
    // Sanity check structure size.
    //

    ASSERT(Graph->SizeOfStruct == sizeof(*Graph));

#ifdef PH_HAS_ARM64_NEON
    GraphReleaseNeonCache(Graph);
#endif

    //
    // Release applicable COM references.
    //

    RELEASE(Graph->Rtl);
    RELEASE(Graph->Allocator);
    RELEASE(Graph->Rng);
    RELEASE(Graph->Keys);

    //
    // Free the vertex pairs array if applicable.
    //

    if (Graph->VertexPairs != NULL) {
        if (!VirtualFree(Graph->VertexPairs,
                         VFS(Graph->VertexPairsAllocationSizeInBytes),
                         MEM_RELEASE)) {
            SYS_ERROR(VirtualFree);
        }
    }

    return;
}

//
// Implement main vtbl routines.
//

GRAPH_SHOULD_WE_CONTINUE_TRYING_TO_SOLVE GraphShouldWeContinueTryingToSolve;

_Use_decl_annotations_
BOOLEAN
GraphShouldWeContinueTryingToSolve(
    PGRAPH Graph
    )
/*++

Routine Description:

    Determines if graph solving should continue.  This routine is intended to
    be called periodically by the graph solving loop, particularly before and
    after large pieces of work are completed (such as graph assignment).  If
    this routine returns FALSE, the caller should stop what they're doing and
    return the PH_S_STOP_GRAPH_SOLVING return code.

Arguments:

    Graph - Supplies a pointer to a graph instance.

Return Value:

    TRUE if solving should continue, FALSE otherwise.

--*/
{
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;

#ifdef PH_USE_CUDA
    //
    // A Chm02 pass may include both CPU and CUDA workers.
    //

    if (Context->CuConcurrency && FAILED(READ_CHM02_WORKER_ERROR(Context))) {
        return FALSE;
    }
#endif

    if (Context->SolveDeadlineMilliseconds &&
        GetTickCount64() >= Context->SolveDeadlineMilliseconds) {
        PerfectHashContextExpireSolve(Context);
        return FALSE;
    }

    //
    // If ctrl-C has been pressed, set stop solving.  Continue solving unless
    // stop solving indicates otherwise.
    //

    if (CtrlCPressed) {
        SetStopSolving(Context);
    }

    return (StopSolving(Context) != FALSE ? FALSE : TRUE);
}

#ifndef PH_WINDOWS
#define EventEnabledGraphFoundEvent() (0)
#endif

GRAPH_SOLVE GraphSolve;

_Use_decl_annotations_
HRESULT
GraphSolve(
    PGRAPH Graph,
    PGRAPH *NewGraphPointer
    )
/*++

Routine Description:

    Add all keys to the hypergraph using the unique seeds to hash each key into
    two vertex values, connected by a "hyper-edge".  Determine if the graph is
    acyclic, if it is, we've "solved" the graph.  If not, we haven't.

Arguments:

    Graph - Supplies a pointer to the graph to be solved.

    NewGraphPointer - Supplies the address of a variable which will receive the
        address of a new graph instance to be used for solving if the routine
        returns PH_S_USE_NEW_GRAPH_FOR_SOLVING.

Return Value:

    PH_S_STOP_GRAPH_SOLVING - Stop graph solving.

    PH_S_GRAPH_SOLVING_STOPPED - Graph solving has been stopped.

    PH_S_CONTINUE_GRAPH_SOLVING - Continue graph solving.

    PH_S_USE_NEW_GRAPH_FOR_SOLVING - Continue graph solving but use the graph
        returned via the NewGraphPointer parameter.

--*/
{
    PKEY Keys;
    PEDGE Edges;
    HRESULT Result;
    PGRAPH_INFO Info;
    ULONG NumberOfKeys;
    LONGLONG FinishedCount;
    LONGLONG Bits;
    volatile LONGLONG *FailureCounter;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_CONTEXT Context;
    BOOLEAN DebugCudaSolve;
    BOOLEAN TimedSearch;
    BOOLEAN LockedFailure;

    //
    // Initialize aliases.
    //

    Info = Graph->Info;
    Context = Info->Context;
    Table = Context->Table;
    NumberOfKeys = Table->Keys->NumberOfKeys.LowPart;
    Edges = Keys = (PKEY)Table->Keys->KeyArrayBaseAddress;
    DebugCudaSolve = (IsCuGraph(Graph) ? IsCudaDebugGraph(Graph) : FALSE);
    TimedSearch = (Context->SolveDeadlineMilliseconds &&
                   GraphRetainsCpuWinner(Context));

    //
    // Reset and seed generation follow reservation. Avoid hashing
    // the whole key set if the timed draw expired during that work.
    //

    if (TimedSearch &&
        GetTickCount64() >= Context->SolveDeadlineMilliseconds) {
        PerfectHashContextExpireSolve(Context);
        return PH_S_GRAPH_SOLVING_STOPPED;
    }

    //
    // A published threshold proves a winner exists for this geometry.
    // Charge a filtered draw to the budget without claiming a collision.
    //

    if (Info->KeyDeltaCounts[0] && GraphReadBestValue(Graph, &Bits) &&
        GraphShouldFilterSeeds(Graph, Info->EndpointPageShift)) {
        FailureCounter = NULL;
        goto Failed;
    }

    Result = Graph->Vtbl->AddKeys(Graph, NumberOfKeys, Keys);

    if (DebugCudaSolve && IsCuGraph(Graph)) {
        fprintf(stderr,
                "[GraphSolve] AddKeys result=0x%08x\n",
                (unsigned)Result);
    }

    if (FAILED(Result)) {

        //
        // Count the failure category and the failed draw together
        // after checking the deadline. This also handles GPU warp
        // vertex collisions.
        //
        // For any other reason, the error is considered fatal and graph solving
        // should stop.
        //

        if (Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE) {
            FailureCounter = &Context->VertexCollisionFailures;
            goto Failed;
        } else if (Result == PH_E_GRAPH_GPU_WARP_VERTEX_COLLISION_FAILURE) {
            FailureCounter = &Context->WarpVertexCollisionFailures;
            goto Failed;
        }

        PH_ERROR(GraphSolve_AddKeys, Result);

        //
        // A Chm02 pool can include CPU workers. Its coordinator needs
        // the original failure from either kind of worker.
        //

        if (Context->AlgorithmId != PerfectHashChm02AlgorithmId) {
            Result = PH_S_STOP_GRAPH_SOLVING;
        }
        goto End;
    }

    MAYBE_STOP_GRAPH_SOLVING(Graph);

    //
    // We've added all of the vertices to the graph.  Determine if the graph
    // is acyclic.
    //

    Result = Graph->Vtbl->IsAcyclic(Graph);
    if (DebugCudaSolve && IsCuGraph(Graph)) {
        fprintf(stderr,
                "[GraphSolve] IsAcyclic result=0x%08x DeletedEdgeCount=%u "
                "OrderIndex=%ld\n",
                (unsigned)Result,
                (unsigned)Graph->DeletedEdgeCount,
                (long)Graph->OrderIndex);
    }
    if (FAILED(Result)) {

        //
        // The CUDA path can also fail to launch a kernel or copy its
        // results. Only a cycle or a CPU oracle collision merits a retry.
        //

        if (IsCuGraph(Graph) &&
            Result != PH_E_GRAPH_CYCLIC_FAILURE &&
            Result != PH_E_GRAPH_VERTEX_COLLISION_FAILURE) {
            goto End;
        }

        FailureCounter = &Context->CyclicGraphFailures;
        goto Failed;
    }

    //
    // We created an acyclic graph.
    //

    //
    // Assignment can complete after the deadline. Timed retained
    // searches check the clock when publishing the solution below.
    //

    if (!TimedSearch && Context->SolveDeadlineMilliseconds &&
        GetTickCount64() >= Context->SolveDeadlineMilliseconds) {
        PerfectHashContextExpireSolve(Context);
        Result = PH_S_STOP_GRAPH_SOLVING;
        goto End;
    }

    //
    // Increment the finished count.  If the context indicates "first solved
    // graph wins", and the value is 1, we're the winning thread, so continue
    // with graph assignment.  Otherwise, just return with the stop graph
    // solving code and let the other thread finish up (i.e. perform the
    // assignment step and then persist the result).
    //
    // The console expects a nonzero most recent acyclic attempt as soon
    // as the first solution is visible, including on a bounded search.
    //

    if (TimedSearch || GraphHasSolutionLimit(Context)) {
        EnterCriticalSection(&Context->SolveLimitCriticalSection);
        if (Context->SolveDeadlineMilliseconds &&
            GetTickCount64() >= Context->SolveDeadlineMilliseconds) {
            LeaveCriticalSection(&Context->SolveLimitCriticalSection);
            PerfectHashContextExpireSolve(Context);
            return PH_S_GRAPH_SOLVING_STOPPED;
        }
        if (GraphHasSolutionLimit(Context)) {
            if (Context->FinishedCount >= Context->TargetNumberOfSolutions) {
                LeaveCriticalSection(&Context->SolveLimitCriticalSection);
                return PH_S_GRAPH_SOLVING_STOPPED;
            }

            //
            // Deny new draws before publishing the limiting solution.
            // Its registration still owns the stop and timestamp.
            //

            if (Context->FinishedCount + 1 ==
                Context->TargetNumberOfSolutions) {
                PerfectHashContextCloseAttemptCursor(Context);
            }
        }
        FinishedCount = GraphCountSolution(Graph);
        if (TimedSearch && (Context->FixedAttempts || Context->MaxAttempts)) {
            InterlockedIncrement64(&Context->TimedCompletions);
        }
        LeaveCriticalSection(&Context->SolveLimitCriticalSection);
    } else {
        FinishedCount = GraphCountSolution(Graph);
    }

    Graph->SolutionNumber = FinishedCount;

    if (Context->BestGraphShortlistCount) {
        GraphScoreEndpointCandidate(Graph, BestCoverageTypeNullId);
    }

    if (FirstSolvedGraphWins(Context)) {

        if (FinishedCount != 1) {

            //
            // Some other thread beat us.  Nothing left to do.
            //

            return PH_S_GRAPH_SOLVING_STOPPED;
        }
#ifdef PH_USE_CUDA
    } else if (IsCuGraph(Graph) && FindBestMemoryCoverage(Context) &&
               DoesBestCoverageTypeRequireHostVertexPairs(
                   Context->BestCoverageType
               ) && !EventEnabledGraphFoundEvent()) {
        Result = GraphCuScoreEndpoints(Graph, CuCoverageScoreEndpoints);
        if (FAILED(Result)) {
            return Result;
        }
        if (IsUsingAssigned16(Graph)) {
            return GraphRegisterSolved16Core(Graph, NewGraphPointer, TRUE);
        }
        return GraphRegisterSolvedCore(Graph, NewGraphPointer, TRUE);
#endif
    } else if (!IsCuGraph(Graph) && FindBestMemoryCoverage(Context) &&
               DoesBestCoverageTypeRequireHostVertexPairs(
                   Context->BestCoverageType
               ) && !EventEnabledGraphFoundEvent()) {

        //
        // Peeling left the endpoint pairs intact.  Only a promotion or
        // a subscribed event needs the assignment and full histograms.
        //

        if ((!Context->BestGraphShortlistCount &&
             !GraphScoreEndpointCandidate(Graph, Context->BestCoverageType)) ||
            (GraphIsStrictlyWorse(Graph) &&
             (!Context->BestGraphShortlistCount ||
              !GraphCheckShortlist(Graph, FALSE)))) {
            return PH_S_CONTINUE_GRAPH_SOLVING;
        }
        if (IsUsingAssigned16(Graph)) {
            return GraphRegisterSolved16Core(Graph, NewGraphPointer, TRUE);
        }
        return GraphRegisterSolvedCore(Graph, NewGraphPointer, TRUE);
    }

    //
    // Perform the assignment step.
    //

    Result = Graph->Vtbl->Assign(Graph);

    if (DebugCudaSolve && IsCuGraph(Graph)) {
        fprintf(stderr,
                "[GraphSolve] Assign result=0x%08x\n",
                (unsigned)Result);
    }

    //
    // CPU assignment is infallible. GPU assignment can fail while running
    // the kernel or copying the result back to the host.
    //

    if (FAILED(Result)) {
        if (IsCuGraph(Graph)) {
            goto End;
        }
        PH_RAISE(Result);
    }

    if (FirstSolvedGraphWins(Context) || EventEnabledGraphFoundEvent()) {
        Result = GraphCaptureSolvedTime(Graph);
        if (FAILED(Result)) {
            goto End;
        }
    }

    //
    // If we're in "first graph wins" mode and we reach this point, we're the
    // winning thread, so, push the graph onto the finished list head, then
    // submit the relevant finished threadpool work item and return stop graph
    // solving.
    //

    if (FirstSolvedGraphWins(Context)) {
        ASSERT(Context->MinAttempts == 0);
        ASSERT(Context->FixedAttempts == 0);
        ASSERT(Context->TargetNumberOfSolutions == 0);
        PerfectHashContextEndSolveTimers(Context);
        SetStopSolving(Context);
        if (WantsAssignedMemoryCoverage(Graph)) {
            Graph->Flags.CoverageDirty = TRUE;
            Graph->Vtbl->CalculateAssignedMemoryCoverage(Graph);
            if (IsUsingAssigned16(Graph)) {
                Context->Table->State.CoverageUsesAssigned16 = TRUE;
                CopyCoverage16(Context->Table->Coverage16,
                               &Graph->Assigned16MemoryCoverage);
            } else {
                Context->Table->State.CoverageUsesAssigned16 = FALSE;
                CopyCoverage(Context->Table->Coverage,
                             &Graph->AssignedMemoryCoverage);
            }
        }
        InsertHeadFinishedWork(Context, &Graph->ListEntry);
        SubmitThreadpoolWork(Context->FinishedWork);
        return PH_S_STOP_GRAPH_SOLVING;
    }

    //
    // If we reach this mode, we're either in FindBestMemoryCoverage mode,
    // FixedAttempts mode, or we have a target number of solutions to find.
    //

    ASSERT(FindBestMemoryCoverage(Context) ||
           Context->MinAttempts > 0 ||
           Context->MaxAttempts > 0 ||
           Context->FixedAttempts > 0 ||
           Context->TargetNumberOfSolutions > 0);

    GraphCalculateSolvedCoverage(Graph);

    //
    // Register the solved graph then return the result directly.
    //

    if (FindBestMemoryCoverage(Context)) {
        if (GraphIsStrictlyWorse(Graph) &&
            (!Context->BestGraphShortlistCount ||
             !GraphCheckShortlist(Graph, FALSE))) {
            return PH_S_CONTINUE_GRAPH_SOLVING;
        }
        Result = Graph->Vtbl->RegisterSolved(Graph, NewGraphPointer);
    } else {
        if (!IsUsingAssigned16(Graph)) {
            Result = GraphRegisterSolvedNoBestCoverage(Graph,
                                                       NewGraphPointer);
        } else {
            Result = GraphRegisterSolved16NoBestCoverage(Graph,
                                                         NewGraphPointer);
        }
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;

Failed:

    //
    // Only the last accepted draw must exclude the timer. A reservation
    // alone cannot identify it because workers finish out of order.
    // Retry the clock sample if another completion wins the ticket.
    //

    LockedFailure = FALSE;
    if (TimedSearch) {
        ULONG Limit;
        LONGLONG Previous;
        LONGLONG Observed;

        Limit = (Context->FixedAttempts ?
                 Context->FixedAttempts : Context->MaxAttempts);
        Previous = (Limit ? PhLoadSolverCounter(&Context->TimedCompletions) : 0);
        for (;;) {
            if (Limit && Previous + 1 == Limit) {
                EnterCriticalSection(&Context->SolveLimitCriticalSection);
                LockedFailure = TRUE;
            }
            if (GetTickCount64() >= Context->SolveDeadlineMilliseconds) {
                if (LockedFailure) {
                    LeaveCriticalSection(&Context->SolveLimitCriticalSection);
                }
                PerfectHashContextExpireSolve(Context);
                return PH_S_GRAPH_SOLVING_STOPPED;
            }
            if (!Limit) {
                break;
            }
            if (LockedFailure) {
                InterlockedIncrement64(&Context->TimedCompletions);
                break;
            }
            Observed = PhCompareExchangeAttempt(&Context->TimedCompletions,
                                                Previous + 1,
                                                Previous);
            if (Observed == Previous) {
                break;
            }
            Previous = Observed;
        }
    }
    if (FailureCounter) {
        InterlockedIncrement64(FailureCounter);
    }
    InterlockedIncrement64(&Context->FailedAttempts);
    if (LockedFailure) {
        LeaveCriticalSection(&Context->SolveLimitCriticalSection);
    }

    return PH_S_CONTINUE_GRAPH_SOLVING;
}

GRAPH_ADD_KEYS GraphAddKeys;

_Use_decl_annotations_
HRESULT
GraphAddKeys(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
/*++

Routine Description:

    Add all keys to the hypergraph using the unique seeds to hash each key into
    two vertex values, connected by a "hyper-edge".  This implementation uses
    the newer "Ex" version of the seeded hash routines.

Arguments:

    Graph - Supplies a pointer to the graph for which the keys will be added.

    NumberOfKeys - Supplies the number of keys.

    Keys - Supplies the base address of the keys array.

Return Value:

    S_OK - Success.

    PH_E_GRAPH_VERTEX_COLLISION_FAILURE - The graph encountered two vertices
        that, when masked, were identical.

--*/
{
    KEY Key = 0;
    EDGE Edge;
    PEDGE Edges;
    ULONG Mask;
    ULARGE_INTEGER Hash;
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    ASSERT(!IsUsingAssigned16(Graph));

    //
    // Initialize aliases.
    //

    Table = Graph->Context->Table;
    Mask = Table->HashMask;
    Edges = (PEDGE)Keys;

    //
    // Enumerate all keys in the input set, hash them into two unique vertices,
    // then add them to the hypergraph.
    //

    Result = S_OK;

    START_GRAPH_COUNTER();

    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        Key = *Edges++;

        Hash.QuadPart = PhChm01HashPair32(Table, Key, &Graph->FirstSeed, Mask);

        if (Hash.HighPart == Hash.LowPart) {
            Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
            break;
        }

        //
        // Add the edge to the graph connecting these two vertices.
        //

        GraphAddEdge(Graph, Edge, Hash.LowPart, Hash.HighPart);
    }

    STOP_GRAPH_COUNTER(AddKeys);

    EVENT_WRITE_GRAPH(AddKeys);

    return Result;
}

HRESULT
SaveGraphVertexPairsFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    );

_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphPostHashKeys(
    _In_ HRESULT HashResult,
    _In_ PGRAPH Graph
    )
/*++

Routine Description:

    Performs post-processing after a graph has completed hashing all keys.

Arguments:

    HashResult - Supplies the HRESULT of the hash operation that preceeded
        this call.

    Graph - Supplies a pointer to the graph for which the post-processing will
        take place.

Return Value:

    S_OK - Success.

    PH_E_SYSTEM_CALL_FAILED - A VirtualProtect() call failed.

--*/
{
    BOOL Success;
    HRESULT Result;
    GRAPH_FLAGS Flags;
    ULONG OldProtection;

    Result = HashResult;

    if (SUCCEEDED(HashResult)) {

#if 0
        Result = SaveGraphVertexPairsFileChm01(
            Graph->Context,
            Graph->SaveVertexPairsFileWorkItem
        );
        if (FAILED(Result)) {
            goto End;
        }
#endif

        Flags.AsULong = Graph->Flags.AsULong;

        if (Flags.VertexPairsArrayIsWriteCombined) {

            //
            // Determine if write-combining needs to be removed from the vertex
            // pairs array.  If not, issue a memory barrier to ensure we've
            // got consistency before we start reading the vertices and adding
            // them to the graph.  (We don't do this when removing the page
            // protection as that'll implicitly have a memory barrier.)
            //

            if (!Flags.RemoveWriteCombineAfterSuccessfulHashKeys) {

                MemoryBarrier();

            } else {

                Success = VirtualProtect(Graph->VertexPairs,
                                         Graph->VertexPairsAllocationSizeInBytes,
                                         PAGE_READONLY,
                                         &OldProtection);

                //
                // If the call was successful, clear the write-combine flag,
                // otherwise, error out.
                //

                if (Success) {
                    Graph->Flags.VertexPairsArrayIsWriteCombined = FALSE;
                } else {
                    SYS_ERROR(VirtualProtect);
                    Result = PH_E_SYSTEM_CALL_FAILED;
                }
            }
        }
    }

    return Result;
}


_Use_decl_annotations_
HRESULT
GraphHashKeysJitBound(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
/*++

Routine Description:

    Hashes all keys into vertex pairs using the table's JIT-compiled hash
    routines, when available.  Falls back to GraphHashKeys() if the hash JIT
    is unavailable.  Intended for use with HashAllKeysFirst.

    The routines take this graph's seeds as an argument, so any number of
    graphs can hash concurrently.

Arguments:

    Graph - Supplies a pointer to the graph for which the hash values will be
        created.

    NumberOfKeys - Supplies the number of keys.

    Keys - Supplies the base address of the keys array.

Return Value:

    S_OK - Success.

    PH_E_GRAPH_VERTEX_COLLISION_FAILURE - The graph encountered two vertices
        that, when masked, were identical.

--*/
{
    KEY Key = 0;
    EDGE Edge = 0;
    ULONG Remaining;
    HRESULT Result;
    PULONG KeyPtr;
    PULONGLONG VertexPairs;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;
    PERFECT_HASH_HASH_JIT_SEEDS JitSeeds;
    PPERFECT_HASH_JIT_HASH_EX HashEx;
    PPERFECT_HASH_JIT_HASH_EX_BATCH HashEx32x4;
    PPERFECT_HASH_JIT_HASH_EX_BATCH HashEx32x8;
    PPERFECT_HASH_JIT_HASH_EX_BATCH HashEx32x16;

    C_ASSERT(sizeof(*VertexPairs) == sizeof(Graph->VertexPairs));

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    if (!ARGUMENT_PRESENT(Graph) ||
        !ARGUMENT_PRESENT(Keys)) {
        return E_POINTER;
    }

    if (IsUsingAssigned16(Graph)) {
        return GraphHashKeys16(Graph, NumberOfKeys, Keys);
    }

    Table = Graph->Context->Table;
    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit) ||
        !HashJit->Flags.Valid) {
        return GraphHashKeys(Graph, NumberOfKeys, Keys);
    }

    HashEx = (PPERFECT_HASH_JIT_HASH_EX)HashJit->HashExFunction;
    if (!HashJit->Flags.HashExCompiled || !ARGUMENT_PRESENT(HashEx)) {
        return GraphHashKeys(Graph, NumberOfKeys, Keys);
    }

    HashEx32x4 = NULL;
    HashEx32x8 = NULL;
    HashEx32x16 = NULL;

    if (HashJit->Flags.HashEx32x4Compiled) {
        HashEx32x4 = (PPERFECT_HASH_JIT_HASH_EX_BATCH)(
            HashJit->HashEx32x4Function
        );
    }

    if (HashJit->Flags.HashEx32x8Compiled) {
        HashEx32x8 = (PPERFECT_HASH_JIT_HASH_EX_BATCH)(
            HashJit->HashEx32x8Function
        );
    }

    if (HashJit->Flags.HashEx32x16Compiled) {
        HashEx32x16 = (PPERFECT_HASH_JIT_HASH_EX_BATCH)(
            HashJit->HashEx32x16Function
        );
    }

    InitializeHashJitSeeds(&JitSeeds, &Graph->FirstSeed, Table->HashMask);
    Graph->Flags.UsedJitHashFunction = TRUE;

    VertexPairs = (PULONGLONG)Graph->VertexPairs;
    KeyPtr = (PULONG)Keys;
    Remaining = NumberOfKeys;

    START_GRAPH_COUNTER();

    while (Remaining >= 16 && ARGUMENT_PRESENT(HashEx32x16)) {
        HashEx32x16(KeyPtr, VertexPairs, &JitSeeds);
        for (ULONG Index = 0; Index < 16; Index++) {
            const ULONGLONG Pair = VertexPairs[Index];
            if ((ULONG)Pair == (ULONG)(Pair >> 32)) {
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                goto End;
            }
        }
        KeyPtr += 16;
        VertexPairs += 16;
        Remaining -= 16;
    }

    while (Remaining >= 8 && ARGUMENT_PRESENT(HashEx32x8)) {
        HashEx32x8(KeyPtr, VertexPairs, &JitSeeds);
        for (ULONG Index = 0; Index < 8; Index++) {
            const ULONGLONG Pair = VertexPairs[Index];
            if ((ULONG)Pair == (ULONG)(Pair >> 32)) {
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                goto End;
            }
        }
        KeyPtr += 8;
        VertexPairs += 8;
        Remaining -= 8;
    }

    while (Remaining >= 4 && ARGUMENT_PRESENT(HashEx32x4)) {
        HashEx32x4(KeyPtr, VertexPairs, &JitSeeds);
        for (ULONG Index = 0; Index < 4; Index++) {
            const ULONGLONG Pair = VertexPairs[Index];
            if ((ULONG)Pair == (ULONG)(Pair >> 32)) {
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                goto End;
            }
        }
        KeyPtr += 4;
        VertexPairs += 4;
        Remaining -= 4;
    }

    Result = S_OK;
    while (Remaining--) {
        const ULONGLONG Pair = HashEx(*KeyPtr++, &JitSeeds);
        if ((ULONG)Pair == (ULONG)(Pair >> 32)) {
            Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
            break;
        }
        *VertexPairs++ = Pair;
    }

End:

    STOP_GRAPH_COUNTER(HashKeys);

    EVENT_WRITE_GRAPH(HashKeys);

    Result = GraphPostHashKeys(Result, Graph);

    return Result;
}

_Use_decl_annotations_
HRESULT
GraphHashKeys16JitBound(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
/*++

Routine Description:

    Hashes all keys into vertex pairs using the table's JIT-compiled hash
    routines, when available, for assigned16 graphs.  Falls back to
    GraphHashKeys16() if the hash JIT is unavailable.

    The routines take this graph's seeds as an argument, so any number of
    graphs can hash concurrently.

Arguments:

    Graph - Supplies a pointer to the graph for which the hash values will be
        created.

    NumberOfKeys - Supplies the number of keys.

    Keys - Supplies the base address of the keys array.

Return Value:

    S_OK - Success.

    PH_E_GRAPH_VERTEX_COLLISION_FAILURE - The graph encountered two vertices
        that, when masked, were identical.

--*/
{
    KEY Key = 0;
    EDGE Edge = 0;
    ULONG Remaining;
    HRESULT Result;
    PULONG KeyPtr;
    PULONG VertexPairs;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;
    PERFECT_HASH_HASH_JIT_SEEDS JitSeeds;
    BOOLEAN UseHash16;
    PPERFECT_HASH_JIT_HASH16_EX Hash16Ex;
    PPERFECT_HASH_JIT_HASH16_EX_BATCH Hash16Ex32x4;
    PPERFECT_HASH_JIT_HASH16_EX_BATCH Hash16Ex32x8;
    PPERFECT_HASH_JIT_HASH16_EX_BATCH Hash16Ex32x16;
    PPERFECT_HASH_JIT_HASH_EX HashEx;
    PPERFECT_HASH_JIT_HASH_EX_BATCH HashEx32x4;
    PPERFECT_HASH_JIT_HASH_EX_BATCH HashEx32x8;
    PPERFECT_HASH_JIT_HASH_EX_BATCH HashEx32x16;
    ULONG Pairs32[16];
    ULONGLONG Pairs64[16];

    C_ASSERT(sizeof(*VertexPairs) == sizeof(*Graph->Vertex16Pairs));

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    if (!ARGUMENT_PRESENT(Graph) ||
        !ARGUMENT_PRESENT(Keys)) {
        return E_POINTER;
    }

    if (!IsUsingAssigned16(Graph)) {
        return GraphHashKeys(Graph, NumberOfKeys, Keys);
    }

    Table = Graph->Context->Table;
    HashJit = Table->HashJit;
    if (!ARGUMENT_PRESENT(HashJit) ||
        !HashJit->Flags.Valid) {
        return GraphHashKeys16(Graph, NumberOfKeys, Keys);
    }

    UseHash16 = FALSE;
    Hash16Ex = NULL;
    Hash16Ex32x4 = NULL;
    Hash16Ex32x8 = NULL;
    Hash16Ex32x16 = NULL;
    HashEx = NULL;
    HashEx32x4 = NULL;
    HashEx32x8 = NULL;
    HashEx32x16 = NULL;

    if (HashJit->Flags.Hash16ExCompiled) {
        Hash16Ex = (PPERFECT_HASH_JIT_HASH16_EX)HashJit->Hash16ExFunction;
        UseHash16 = ARGUMENT_PRESENT(Hash16Ex);
    }

    if (UseHash16) {
        if (HashJit->Flags.Hash16Ex32x4Compiled) {
            Hash16Ex32x4 = (PPERFECT_HASH_JIT_HASH16_EX_BATCH)(
                HashJit->Hash16Ex32x4Function
            );
        }

        if (HashJit->Flags.Hash16Ex32x8Compiled) {
            Hash16Ex32x8 = (PPERFECT_HASH_JIT_HASH16_EX_BATCH)(
                HashJit->Hash16Ex32x8Function
            );
        }

        if (HashJit->Flags.Hash16Ex32x16Compiled) {
            Hash16Ex32x16 = (PPERFECT_HASH_JIT_HASH16_EX_BATCH)(
                HashJit->Hash16Ex32x16Function
            );
        }
    } else {
        HashEx = (PPERFECT_HASH_JIT_HASH_EX)HashJit->HashExFunction;
        if (!HashJit->Flags.HashExCompiled || !ARGUMENT_PRESENT(HashEx)) {
            return GraphHashKeys16(Graph, NumberOfKeys, Keys);
        }

        if (HashJit->Flags.HashEx32x4Compiled) {
            HashEx32x4 = (PPERFECT_HASH_JIT_HASH_EX_BATCH)(
                HashJit->HashEx32x4Function
            );
        }

        if (HashJit->Flags.HashEx32x8Compiled) {
            HashEx32x8 = (PPERFECT_HASH_JIT_HASH_EX_BATCH)(
                HashJit->HashEx32x8Function
            );
        }

        if (HashJit->Flags.HashEx32x16Compiled) {
            HashEx32x16 = (PPERFECT_HASH_JIT_HASH_EX_BATCH)(
                HashJit->HashEx32x16Function
            );
        }
    }

    InitializeHashJitSeeds(&JitSeeds, &Graph->FirstSeed, Table->HashMask);
    Graph->Flags.UsedJitHashFunction = TRUE;

    VertexPairs = (PULONG)Graph->Vertex16Pairs;
    KeyPtr = (PULONG)Keys;
    Remaining = NumberOfKeys;

    START_GRAPH_COUNTER();

    if (UseHash16) {
        while (Remaining >= 16 && ARGUMENT_PRESENT(Hash16Ex32x16)) {
            Hash16Ex32x16(KeyPtr, Pairs32, &JitSeeds);
            for (ULONG Index = 0; Index < 16; Index++) {
                const ULONG Pair = Pairs32[Index];
                const USHORT Vertex1 = (USHORT)Pair;
                const USHORT Vertex2 = (USHORT)(Pair >> 16);
                if (Vertex1 == Vertex2) {
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                    goto End;
                }
                VertexPairs[Index] = Pair;
            }
            KeyPtr += 16;
            VertexPairs += 16;
            Remaining -= 16;
        }

        while (Remaining >= 8 && ARGUMENT_PRESENT(Hash16Ex32x8)) {
            Hash16Ex32x8(KeyPtr, Pairs32, &JitSeeds);
            for (ULONG Index = 0; Index < 8; Index++) {
                const ULONG Pair = Pairs32[Index];
                const USHORT Vertex1 = (USHORT)Pair;
                const USHORT Vertex2 = (USHORT)(Pair >> 16);
                if (Vertex1 == Vertex2) {
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                    goto End;
                }
                VertexPairs[Index] = Pair;
            }
            KeyPtr += 8;
            VertexPairs += 8;
            Remaining -= 8;
        }

        while (Remaining >= 4 && ARGUMENT_PRESENT(Hash16Ex32x4)) {
            Hash16Ex32x4(KeyPtr, Pairs32, &JitSeeds);
            for (ULONG Index = 0; Index < 4; Index++) {
                const ULONG Pair = Pairs32[Index];
                const USHORT Vertex1 = (USHORT)Pair;
                const USHORT Vertex2 = (USHORT)(Pair >> 16);
                if (Vertex1 == Vertex2) {
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                    goto End;
                }
                VertexPairs[Index] = Pair;
            }
            KeyPtr += 4;
            VertexPairs += 4;
            Remaining -= 4;
        }

        Result = S_OK;
        while (Remaining--) {
            const ULONG Pair = Hash16Ex(*KeyPtr++, &JitSeeds);
            const USHORT Vertex1 = (USHORT)Pair;
            const USHORT Vertex2 = (USHORT)(Pair >> 16);
            if (Vertex1 == Vertex2) {
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                break;
            }
            *VertexPairs++ = Pair;
        }
    } else {
        while (Remaining >= 16 && ARGUMENT_PRESENT(HashEx32x16)) {
            HashEx32x16(KeyPtr, Pairs64, &JitSeeds);
            for (ULONG Index = 0; Index < 16; Index++) {
                const ULONGLONG Pair = Pairs64[Index];
                const USHORT Vertex1 = (USHORT)Pair;
                const USHORT Vertex2 = (USHORT)(Pair >> 32);
                if (Vertex1 == Vertex2) {
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                    goto End;
                }
                VertexPairs[Index] = (ULONG)Vertex1 |
                                     ((ULONG)Vertex2 << 16);
            }
            KeyPtr += 16;
            VertexPairs += 16;
            Remaining -= 16;
        }

        while (Remaining >= 8 && ARGUMENT_PRESENT(HashEx32x8)) {
            HashEx32x8(KeyPtr, Pairs64, &JitSeeds);
            for (ULONG Index = 0; Index < 8; Index++) {
                const ULONGLONG Pair = Pairs64[Index];
                const USHORT Vertex1 = (USHORT)Pair;
                const USHORT Vertex2 = (USHORT)(Pair >> 32);
                if (Vertex1 == Vertex2) {
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                    goto End;
                }
                VertexPairs[Index] = (ULONG)Vertex1 |
                                     ((ULONG)Vertex2 << 16);
            }
            KeyPtr += 8;
            VertexPairs += 8;
            Remaining -= 8;
        }

        while (Remaining >= 4 && ARGUMENT_PRESENT(HashEx32x4)) {
            HashEx32x4(KeyPtr, Pairs64, &JitSeeds);
            for (ULONG Index = 0; Index < 4; Index++) {
                const ULONGLONG Pair = Pairs64[Index];
                const USHORT Vertex1 = (USHORT)Pair;
                const USHORT Vertex2 = (USHORT)(Pair >> 32);
                if (Vertex1 == Vertex2) {
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                    goto End;
                }
                VertexPairs[Index] = (ULONG)Vertex1 |
                                     ((ULONG)Vertex2 << 16);
            }
            KeyPtr += 4;
            VertexPairs += 4;
            Remaining -= 4;
        }

        Result = S_OK;
        while (Remaining--) {
            const ULONGLONG Pair = HashEx(*KeyPtr++, &JitSeeds);
            const USHORT Vertex1 = (USHORT)Pair;
            const USHORT Vertex2 = (USHORT)(Pair >> 32);
            if (Vertex1 == Vertex2) {
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                break;
            }
            *VertexPairs++ = (ULONG)Vertex1 | ((ULONG)Vertex2 << 16);
        }
    }

End:

    STOP_GRAPH_COUNTER(HashKeys);

    EVENT_WRITE_GRAPH(HashKeys);

    Result = GraphPostHashKeys(Result, Graph);

    return Result;
}

GRAPH_ADD_KEYS GraphHashKeysThenAdd;

_Use_decl_annotations_
HRESULT
GraphHashKeysThenAdd(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
/*++

Routine Description:

    This routine is a drop-in replacement for Graph->Vtbl->AddKeys (handled by
    GraphInitialize()), and is responsible for hashing all keys into vertices
    first, then adding all resulting vertices to the graph.  This differs from
    the normal GraphAddKeys() behavior, which hashes a key into two vertices
    and immediately adds them to the graph via GraphAddEdge().  (This routine
    loops over the keys twice; once to construct all the vertices, then again
    to add them all to the graph.)

    The motivation behind this routine is to separate out the action of hashing
    keys versus adding them to the graph to better analyze performance.

Arguments:

    Graph - Supplies a pointer to the graph for which the keys will be added.

    NumberOfKeys - Supplies the number of keys.

    Keys - Supplies the base address of the keys array.

Return Value:

    S_OK - Success.

    PH_E_GRAPH_VERTEX_COLLISION_FAILURE - The graph encountered two vertices
        that, when masked, were identical.

        N.B. Unlike GraphAddKeys(), when this code is returned, none of the
             vertices will have been added to the graph at this point (versus
             having the graph in a partially-constructed state).  This has no
             impact on the behavior of the graph solving, other than potentially
             being faster overall for graphs encountering a lot of collisions
             (because the overhead of writing to all the graph's First/Next
             arrays will have been avoided).

--*/
{
    EDGE Edge;
    HRESULT Result;
    VERTEX_PAIR VertexPair;
    PVERTEX_PAIR VertexPairs;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    ASSERT(!IsUsingAssigned16(Graph));

    //
    // Attempt to hash the keys first.
    //

    Result = Graph->Vtbl->HashKeys(Graph, NumberOfKeys, Keys);
    if (FAILED(Result)) {
        return Result;
    }

    //
    // No vertex collisions were encountered.  All the vertex pairs have been
    // written to Graph->VertexPairs, indexed by Edge.  Loop through the number
    // of edges and add the vertices to the graph.
    //

    VertexPairs = Graph->VertexPairs;

    START_GRAPH_COUNTER();

    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        VertexPair = *(VertexPairs++);
        GraphAddEdge(Graph, Edge, VertexPair.Vertex1, VertexPair.Vertex2);
    }

    STOP_GRAPH_COUNTER(AddHashedKeys);

    EVENT_WRITE_GRAPH_ADD_HASHED_KEYS();

    return S_OK;
}

_Use_decl_annotations_
HRESULT
GraphAddKeysOriginalSeededHashRoutines(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
/*++

Routine Description:

    Add all keys to the hypergraph using the unique seeds to hash each key into
    two vertex values, connected by a "hyper-edge".

Arguments:

    Graph - Supplies a pointer to the graph for which the keys will be added.

    NumberOfKeys - Supplies the number of keys.

    Keys - Supplies the base address of the keys array.

Return Value:

    S_OK - Success.

    PH_E_GRAPH_VERTEX_COLLISION_FAILURE - The graph encountered two vertices
        that, when masked, were identical.

--*/
{
    KEY Key;
    EDGE Edge;
    PEDGE Edges;
    VERTEX Vertex1;
    VERTEX Vertex2;
    ULARGE_INTEGER Hash;
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    ASSERT(!IsUsingAssigned16(Graph));

    Table = Graph->Context->Table;
    Edges = (PEDGE)Keys;

    //
    // Enumerate all keys in the input set, hash them into two unique vertices,
    // then add them to the hypergraph.
    //

    Result = S_OK;

    START_GRAPH_COUNTER();

    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        Key = *Edges++;

        if (FAILED(Table->Vtbl->SeededHash(Table,
                                           Key,
                                           Graph->NumberOfSeeds,
                                           &Graph->FirstSeed,
                                           &Hash.QuadPart))) {
            Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
            break;
        }

        ASSERT(Hash.HighPart != Hash.LowPart);

        //
        // Mask the individual vertices.
        //

        MASK_HASH(Hash.LowPart, &Vertex1);
        MASK_HASH(Hash.HighPart, &Vertex2);

        //
        // We can't have two vertices point to the same location.
        // Abort this graph attempt.
        //

        if (Vertex1 == Vertex2) {
            Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
            break;
        }

        //
        // Add the edge to the graph connecting these two vertices.
        //

        GraphAddEdge(Graph, Edge, Vertex1, Vertex2);
    }

    STOP_GRAPH_COUNTER(AddKeys);

Error:

    return Result;
}

_Use_decl_annotations_
HRESULT
GraphVerifyOriginalSeededHashRoutines(
    PGRAPH Graph
    )
/*++

Routine Description:

    Verify a solved graph is working correctly.  This walks through the entire
    original key set, captures the index that is returned when the key is hashed
    (i.e. simulates the Index() method), sets a bit in a bitmap for each index,
    verifying that we never see the same index twice, as this would indicate a
    collision, and then finally, verify that the number of set bits in the
    bitmap exactly equals the number of keys we saw.

    N.B. The original chm.c-style modulus-oriented solution fails to pass this
         step, which actually matches the experience I had with it during my
         initial evaluation.

Arguments:

    Graph - Supplies a pointer to the graph to be verified.

Return Value:

    S_OK - Graph was solved successfully.

    PH_S_GRAPH_VERIFICATION_SKIPPED - The verification step was skipped.

    E_POINTER - Graph was NULL.

    E_OUTOFMEMORY - Out of memory.

    E_UNEXPECTED - Internal error.

    PH_E_COLLISIONS_ENCOUNTERED_DURING_GRAPH_VERIFICATION - Collisions were
        detected during graph validation.

    PH_E_NUM_ASSIGNMENTS_NOT_EQUAL_TO_NUM_KEYS_DURING_GRAPH_VERIFICATION -
        The number of value assignments did not equal the number of keys
        during graph validation.

--*/
{
    PRTL Rtl;
    KEY Key;
    KEY PreviousKey;
    PKEY Keys;
    EDGE Edge;
    PEDGE Edges;
    ULONG Bit;
    ULONG Index;
    ULONG PrevIndex;
    PULONG Values = NULL;
    VERTEX Vertex1;
    VERTEX Vertex2;
    VERTEX MaskedLow;
    VERTEX MaskedHigh;
    VERTEX PrevVertex1;
    VERTEX PrevVertex2;
    VERTEX PrevMaskedLow;
    VERTEX PrevMaskedHigh;
    PVERTEX Assigned;
    PGRAPH_INFO Info;
    ULONG NumberOfKeys;
    ULONG NumberOfAssignments;
    ULONG Collisions = 0;
    LONGLONG Combined;
    LONGLONG PrevCombined;
    ULARGE_INTEGER Hash;
    ULARGE_INTEGER PrevHash;
    HRESULT Result = S_OK;
    PALLOCATOR Allocator;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_CONTEXT Context;

    ASSERT(!IsUsingAssigned16(Graph));

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }

    if (SkipGraphVerification(Graph)) {
        return PH_S_GRAPH_VERIFICATION_SKIPPED;
    }

    //
    // Initialize aliases.
    //

    Info = Graph->Info;
    Context = Info->Context;
    Rtl = Context->Rtl;
    Table = Context->Table;
    Allocator = Graph->Allocator;
    NumberOfKeys = Graph->NumberOfKeys;
    Edges = Keys = (PKEY)Table->Keys->KeyArrayBaseAddress;
    Assigned = Graph->Assigned;

    //
    // Sanity check our assigned bitmap is clear.
    //

    if (Graph->Flags.AssignedBitmapDirty != FALSE &&
        Info->AssignedBitmapBufferSizeInBytes > 0) {
        ZeroMemory((PDWORD64)Graph->AssignedBitmap.Buffer,
                   Info->AssignedBitmapBufferSizeInBytes);
        Graph->Flags.AssignedBitmapDirty = FALSE;
    }

    NumberOfAssignments = Rtl->RtlNumberOfSetBits(&Graph->AssignedBitmap);
    ASSERT(NumberOfAssignments == 0);
    Graph->Flags.AssignedBitmapDirty = TRUE;

    //
    // Allocate a values array if one is not present.
    //

    Values = Graph->Values;

    if (!Values) {
        Values = Graph->Values = (PULONG)(
            Allocator->Vtbl->Calloc(
                Allocator,
                Info->ValuesSizeInBytes,
                sizeof(*Graph->Values)
            )
        );
    }

    if (!Values) {
        return E_OUTOFMEMORY;
    }

    //
    // Enumerate all keys in the input set and verify they can be resolved
    // correctly from the assigned vertex array.
    //

    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        Key = *Edges++;

        //
        // Hash the key.
        //

        SEEDED_HASH(Key, &Hash.QuadPart);

        ASSERT(Hash.QuadPart);
        ASSERT(Hash.HighPart != Hash.LowPart);

        //
        // Mask the high and low parts of the hash.
        //

        MASK_HASH(Hash.LowPart, &MaskedLow);
        MASK_HASH(Hash.HighPart, &MaskedHigh);

        //
        // Extract the individual vertices.
        //

        Vertex1 = Assigned[MaskedLow];
        Vertex2 = Assigned[MaskedHigh];

        //
        // Mask the result.
        //

        Combined = (LONGLONG)Vertex1 + (LONGLONG)Vertex2;

        MASK_INDEX(Combined, &Index);

        Bit = Index;

        //
        // Make sure we haven't seen this bit before.
        //

        if (TestGraphBit(AssignedBitmap, Bit)) {

            //
            // We've seen this index before!  Get the key that previously
            // mapped to it.
            //

            PreviousKey = Values[Index];

            SEEDED_HASH(PreviousKey, &PrevHash.QuadPart);

            MASK_HASH(PrevHash.LowPart, &PrevMaskedLow);
            MASK_HASH(PrevHash.HighPart, &PrevMaskedHigh);

            PrevVertex1 = Assigned[MaskedLow];
            PrevVertex2 = Assigned[MaskedHigh];

            PrevCombined = (LONGLONG)PrevVertex1 + (LONGLONG)PrevVertex2;

            MASK_INDEX(PrevCombined, &PrevIndex);

            Collisions++;

        }

        //
        // Set the bit and store this key in the underlying values array.
        //

        SetGraphBit(AssignedBitmap, Bit);
        Values[Index] = Key;

    }

    if (Collisions) {
        Result = PH_E_COLLISIONS_ENCOUNTERED_DURING_GRAPH_VERIFICATION;
        goto Error;
    }

    NumberOfAssignments = Rtl->RtlNumberOfSetBits(&Graph->AssignedBitmap);

    if (NumberOfAssignments != NumberOfKeys) {
        Result =
           PH_E_NUM_ASSIGNMENTS_NOT_EQUAL_TO_NUM_KEYS_DURING_GRAPH_VERIFICATION;
        goto Error;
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

    if (Graph->Values) {
        Allocator->Vtbl->FreePointer(Allocator, PPV(&Graph->Values));
    }

    return Result;
}

static
VOID
GraphResolveEndpointSubset(
    _Inout_ PGRAPH Graph
    )
/*++

Routine Description:

    Resolve the probe stream once per load. A missing key, including one
    missed by binary search on unsorted input, uses the current seeds.
    Preserve caller order and repeated probes.

--*/
{
    ULONG Low;
    ULONG High;
    ULONG Middle;
    ULONG Index;
    ULONG Key;
    ULONG Bit;
    PULONG Seen;
    PULONG Keys;
    PKEYS_SUBSET Subset;
    SIZE_T Bytes;

    Graph->DistinctSubsetEdges = 0;
    Graph->MaximumDistinctProbes = 0;
    Subset = Graph->Context->KeysSubset;
    if (!Subset) {
        return;
    }

    Keys = (PULONG)Graph->Keys->KeyArrayBaseAddress;
    Bytes = (SIZE_T)Graph->Info->EndpointLocalityScratchSizeInBytes;
    Graph->EndpointSubsetEdges = (PULONG)(
        (PBYTE)Graph->EndpointLocalityScratch + Bytes
    ) - Subset->NumberOfValues;

    //
    // Borrow the zeroed histogram as a bitmap before the first solve.
    // Each line holds at most 32 vertices, so one ULONG suffices.
    //

    Seen = (PULONG)Graph->EndpointLocalityScratch;
    for (Index = 0; Index < Subset->NumberOfValues; Index++) {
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
            Graph->EndpointSubsetEdges[Index] = Low;
            Bit = 1u << (Low & 31u);
            if (!(Seen[Low >> 5] & Bit)) {
                Seen[Low >> 5] |= Bit;
                Graph->DistinctSubsetEdges++;
                Graph->MaximumDistinctProbes++;
            }
        } else {
            Graph->EndpointSubsetEdges[Index] = Graph->NumberOfKeys;
            if (!Index || Key != Subset->Values[Index - 1]) {
                Graph->MaximumDistinctProbes++;
            }
        }
    }
}

GRAPH_SET_INFO GraphSetInfo;

_Use_decl_annotations_
HRESULT
GraphSetInfo(
    PGRAPH Graph,
    PGRAPH_INFO Info
    )
/*++

Routine Description:

    Registers information about a graph with an individual graph instance.
    This routine is called once per unique graph info (that is, if a table
    resize event occurs it will be called again with the new graph info).
    The LoadInfo() routine will use the provided info for allocating or
    reallocating the necessary buffers required for graph solving.

    N.B. This routine is intended to be called from the "main" thread, whereas
         LoadInfo() is intended to be called as the first operation by graph
         solving worker threads.  Thus, this routine is pretty simple.

Arguments:

    Graph - Supplies a pointer to the graph instance.

    Info - Supplies a pointer to the graph info instance.

Return Value:

    S_OK - Success.

    E_POINTER - Graph or Info were NULL.

--*/
{
    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(Info)) {
        return E_POINTER;
    }

    //
    // Chm02 may reuse an existing pool or create only GPU graphs.
    // Both paths bypass GraphInitialize for the new table.
    //

    if (Info->Context && Info->Context->Table) {
        HRESULT Result = GraphValidateInputs(Info->Context->Table);

        if (FAILED(Result)) {
            return Result;
        }
    }

    Graph->Info = Info;
    Graph->Flags.IsInfoSet = TRUE;

    return S_OK;
}


static
BOOLEAN
GraphBudgetExhausted(
    _Inout_ PPERFECT_HASH_CONTEXT Context
    )
{
    ULONG Limit;
    LONGLONG Cursor;

    if (StopSolving(Context)) {
        return TRUE;
    }

    Limit = PhChm01AttemptLimit(Context);

    //
    // A peer can be between reserving and publishing its ordinal.
    // The limiting solution also closes this cursor before assignment.
    //

    Cursor = PhLoadSolverCounter(&Context->AttemptCursor);
    return (Cursor < 0 || (Limit && Cursor >= Limit));
}

GRAPH_ENTER_SOLVING_LOOP GraphEnterSolvingLoop;

_Use_decl_annotations_
HRESULT
GraphEnterSolvingLoop(
    PGRAPH Graph
    )
/*++

Routine Description:

    Enters the graph solving loop.

Arguments:

    Graph - Supplies a pointer to a graph instance.

Return Value:

    S_OK - Success.

    E_POINTER - Graph was NULL.

    E_OUTOFMEMORY - Out of memory.

    Non-exhaustive list of additional errors that may be returned:

    PH_E_GRAPH_NO_INFO_SET - No graph information was set.

    PH_E_NO_MORE_SEEDS - No more seed data is available.

--*/
{
    PGRAPH NewGraph;
    HRESULT Result = S_OK;
    BOOLEAN DebugCudaSolve;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }

    DebugCudaSolve = (IsCuGraph(Graph) ? IsCudaDebugGraph(Graph) : FALSE);

    //
    // Acquire the exclusive graph lock for the duration of the routine.  The
    // graph should never be locked at this point; if it is, consider it a
    // fatal error.
    //

    if (!TryAcquireGraphLockExclusive(Graph)) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(GraphEnterSolvingLoop_GraphLocked, Result);
        PH_RAISE(Result);
    }

    //
    // A queued CPU worker may arrive after the last draw was
    // reserved. Skip its allocation but retire it normally. On
    // Windows, LoadInfo would have attached the context here.
    // A temporary resize threshold alone cannot close admission.
    //

    if (!IsCuGraph(Graph) && IsGraphInfoSet(Graph) &&
        GraphRetainsCpuWinner(Graph->Info->Context) &&
        GraphBudgetExhausted(Graph->Info->Context)) {
        Graph->Context = Graph->Info->Context;
        goto End;
    }

    //
    // Load the graph info.
    //

    Result = Graph->Vtbl->LoadInfo(Graph);

    if (DebugCudaSolve && IsCuGraph(Graph)) {
        fprintf(stderr,
                "[GraphEnterSolvingLoop] LoadInfo result=0x%08x\n",
                (unsigned)Result);
    }

    if (FAILED(Result)) {

        if (Result != E_OUTOFMEMORY) {

            //
            // The Chm02 coordinator drains both CPU and GPU workers
            // before returning the original setup error.
            //

            PH_ERROR(GraphLoadInfo, Result);
            if (Graph->Context->AlgorithmId == PerfectHashChm02AlgorithmId) {
                goto End;
            }
            PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);

        }

        //
        // We failed to allocate sufficient memory for the graph.  Check for the
        // edge case where *all* threads failed to allocate memory, and set the
        // context state flag and FailedEvent accordingly.
        //

        Graph->Flags.IsInfoLoaded = FALSE;
        if (InterlockedDecrement(&Graph->Context->GraphMemoryFailures) == 0) {
            Graph->Context->State.AllGraphsFailedMemoryAllocation = TRUE;
            SetStopSolving(Graph->Context);
            if (!SetEvent(Graph->Context->FailedEvent)) {
                SYS_ERROR(SetEvent);
                Result = PH_E_SYSTEM_CALL_FAILED;
            }
        }

        goto End;
    }

    //
    // Begin the solving loop.
    //

    while (GraphShouldWeContinueTryingToSolve(Graph)) {

        Result = Graph->Vtbl->Reset(Graph);
        if (DebugCudaSolve && IsCuGraph(Graph)) {
            fprintf(stderr,
                    "[GraphEnterSolvingLoop] Reset result=0x%08x\n",
                    (unsigned)Result);
        }
        if (FAILED(Result)) {
            PH_ERROR(GraphReset, Result);
            break;
        } else if (Result != PH_S_CONTINUE_GRAPH_SOLVING) {
            break;
        }

        Result = Graph->Vtbl->LoadNewSeeds(Graph);
        if (DebugCudaSolve && IsCuGraph(Graph)) {
            fprintf(stderr,
                    "[GraphEnterSolvingLoop] LoadNewSeeds result=0x%08x "
                    "Seed1=%u Seed2=%u Seed3=%u Seed4=%u\n",
                    (unsigned)Result,
                    (unsigned)Graph->Seed1,
                    (unsigned)Graph->Seed2,
                    (unsigned)Graph->Seed3,
                    (unsigned)Graph->Seed4);
        }
        if (FAILED(Result)) {

            //
            // N.B. This will need to be adjusted when we support the notion
            //      of no more seed data (PH_E_NO_MORE_SEEDS).
            //

            PH_ERROR(GraphLoadNewSeeds, Result);
            break;
        }

        NewGraph = NULL;
        Result = Graph->Vtbl->Solve(Graph, &NewGraph);
        if (DebugCudaSolve && IsCuGraph(Graph)) {
            fprintf(stderr,
                    "[GraphEnterSolvingLoop] Solve result=0x%08x\n",
                    (unsigned)Result);
        }
        if (FAILED(Result)) {
            PH_ERROR(GraphSolve, Result);
            break;
        }

        if (Result == PH_S_STOP_GRAPH_SOLVING ||
            Result == PH_S_GRAPH_SOLVING_STOPPED) {
            if (NewGraph != NULL) {
                PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
            }
            break;
        }

        //
        // Retire after any final draw, including a collision or a
        // strict loser. A later clock sample cannot change its result.
        // Peers still own their admitted draws until they also retire.
        //

        if (GraphRetainsCpuWinner(Graph->Context) &&
            GraphBudgetExhausted(Graph->Context)) {
            break;
        }

        if (Result == PH_S_USE_NEW_GRAPH_FOR_SOLVING) {
            ULONG PreviousNumberOfVertices = Graph->NumberOfVertices;

            if (NewGraph == NULL) {
                PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
            }

            //
            // Assignment and winner coverage may have spanned the
            // deadline. Recheck before allocating a CPU spare.
            //

            if (GraphRetainsCpuWinner(Graph->Context) &&
                !GraphShouldWeContinueTryingToSolve(Graph)) {
                break;
            }

            //
            // Acquire the new graph's lock and release the existing
            // graph's lock.
            //

            AcquireGraphLockExclusive(NewGraph);
            ReleaseGraphLockExclusive(Graph);
            Graph = NewGraph;

            //
            // A CUDA worker retaining its first winner loads the spare only
            // after Reset() has secured another attempt.
            //

            if (IsCuGraph(Graph) && !FindBestGraph(Graph->Context)) {
                continue;
            }

            if (!IsGraphInfoLoaded(Graph) ||
                Graph->LastLoadedNumberOfVertices < PreviousNumberOfVertices) {

                Result = Graph->Vtbl->LoadInfo(Graph);
                if (FAILED(Result)) {
                    PH_ERROR(GraphLoadInfo_NewGraph, Result);
                    goto End;
                }
            }

            continue;
        }

        //
        // Invariant check: result should always be PH_S_CONTINUE_GRAPH_SOLVING
        // at this point.
        //

        ASSERT(Result == PH_S_CONTINUE_GRAPH_SOLVING);

        //
        // Continue the loop and attempt another solve.
        //

    }

    //
    // Intentional follow-on to End.
    //

End:

    if (SUCCEEDED(Result)) {

        //
        // Normalize the success error codes (e.g. PH_S_STOP_GRAPH_SOLVING)
        // into a single S_OK return value.
        //

        Result = S_OK;
    }

    ReleaseGraphLockExclusive(Graph);

    //
    // Compatibility workers can finish without a FinishedWork callback.
    // Each worker refreshes the ratio on exit so the last update
    // includes solutions that skipped registration on any worker.
    //

    if (GraphRetainsCpuWinner(Graph->Context)) {
        PPERFECT_HASH_CONTEXT Context;

        Context = Graph->Context;
        EnterCriticalSection(&Context->BestGraphCriticalSection);
        UpdateRunningSolutionsFoundRatio(Context);

        //
        // Exhaustion closes admission only.  Finish the budget after
        // the last draw, before the outer Chm01 callback can signal
        // success or failure. For bounded file keys the callback
        // already performs this step. If a late callback skips the
        // loop, the last callback finalizes any completed timed budget.
        //

        if (--Context->RemainingBestGraphWorkers == 0 &&
            !PhUsesBoundedChm01Attempts(Context->Table->Keys) &&
            PhFinishProjectedAttempts(Context)) {
            if (SetEvent(Context->TryLargerTableSizeEvent)) {
                SetStopSolving(Context);
            } else {
                SYS_ERROR(SetEvent);
            }
        }

        LeaveCriticalSection(&Context->BestGraphCriticalSection);
    }

    return Result;
}


GRAPH_LOAD_INFO GraphLoadInfo;

_Use_decl_annotations_
HRESULT
GraphLoadInfo(
    PGRAPH Graph
    )
/*++

Routine Description:

    This routine is called by graph solving worker threads prior to attempting
    any solving; it is responsible for initializing the graph structure and
    allocating (or reallocating) the necessary buffers required for graph
    solving, using the sizes indicated by the info structure previously set
    by the main thread via SetInfo().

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
    PRTL Rtl;
    HRESULT Result;
    PGRAPH_INFO Info;
    PCWSTR KeysFileName;
    PALLOCATOR Allocator;
    ULONG ProtectionFlags;
    PPERFECT_HASH_KEYS Keys;
    PPERFECT_HASH_TABLE Table;
    SIZE_T VertexPairsSizeInBytes;
    const SIZE_T Limit = SIZE_MAX - YMMWORD_ALIGNMENT - sizeof(ULONG_PTR);
    PPERFECT_HASH_CONTEXT Context;
    BOOLEAN LargePagesForVertexPairs;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED16_MEMORY_COVERAGE Coverage16;
    PTABLE_INFO_ON_DISK TableInfoOnDisk;
    PRTL_TRY_LARGE_PAGE_VIRTUAL_ALLOC Alloc;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    BOOLEAN WantAssigned16;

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
    Rtl = Context->Rtl;
    Allocator = Graph->Allocator;
    Table = Context->Table;
    TableInfoOnDisk = Table->TableInfoOnDisk;
    TableCreateFlags.AsULongLong = Table->TableCreateFlags.AsULongLong;

    //
    // Set the relevant graph fields based on the provided info.
    //

    Graph->Context = Context;
    Graph->NumberOfSeeds = Table->TableInfoOnDisk->NumberOfSeeds;
    Graph->NumberOfKeys = Table->Keys->NumberOfKeys.LowPart;

    Graph->ThreadId = GetCurrentThreadId();
    Graph->ThreadAttempt = 0;

    Graph->EdgeMask = Table->IndexMask;
    Graph->VertexMask = Table->HashMask;
    Graph->EdgeCount = Table->NumberOfEdges;
    Graph->Bank1Vertices = Table->Bank1Elements;
    Graph->MaskFunctionId = Info->Context->MaskFunctionId;

    Graph->Flags.Paranoid = IsParanoid(Table);

    Graph->Dimensions = Info->Dimensions;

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

    WantAssigned16 = (
        (Table->State.UsingAssigned16 != FALSE) &&
        ((Info->Dimensions.NumberOfVertices - 1) <= 0x0000ffff) &&
        (Info->Dimensions.NumberOfEdges <= 0x00008000) &&
        (Graph->NumberOfKeys <= 0x00007fff)
    );

    // A resize or graph reuse can change the 16-bit vertex width.  Reset every
    // routine that interprets graph storage before selecting the implementation.
    if ((IsUsingAssigned16(Graph) != FALSE) != WantAssigned16) {
        PERFECT_HASH_TABLE_CREATE_FLAGS ResizeFlags = TableCreateFlags;

        // Workers must not replace the shared LLVM execution engine here.
        // Select a native hash routine for the new vertex width after resize;
        // the old hash JIT stays alive until normal table cleanup.
        ResizeFlags.TryUseJitHashFunction = FALSE;
        Graph->Flags.UsingAssigned16 = FALSE;
        Graph->Flags.UsedAvx2HashFunction = FALSE;
        Graph->Flags.UsedAvx512HashFunction = FALSE;
        Graph->Flags.UsedNeonHashFunction = FALSE;
        Graph->Flags.UsedNeonRawDogKernel = FALSE;
        Graph->Flags.UsedJitHashFunction = FALSE;
        Graph->Flags.UsedAvx2MemoryCoverageFunction = FALSE;
        Graph->Vtbl->HashKeys = GraphHashKeys;
        Graph->Vtbl->AddKeys = GraphAddKeys;
        Graph->Vtbl->Verify = GraphVerify;
        Graph->Vtbl->IsAcyclic = GraphIsAcyclic;
        Graph->Vtbl->Assign = GraphAssign;
        Graph->Vtbl->RegisterSolved = GraphRegisterSolved;
        Graph->Vtbl->CalculateAssignedMemoryCoverage =
            GraphCalculateAssignedMemoryCoverage;
        GraphInitializeRoutines(Graph, Table, ResizeFlags);
        Graph->Impl = 0;
    }

    //
    // Do some more gross vtbl hacking based on graph impl.
    //

    if (Graph->Impl && Graph->Impl == Table->GraphImpl) {
        goto SkipGraphVtblHackery;
    }

    Graph->Impl = Table->GraphImpl;

    switch (Graph->Impl) {
        case 1:
            ASSERT(!IsUsingAssigned16(Graph));

            Graph->Vtbl->IsAcyclic = GraphIsAcyclic;
            Graph->Vtbl->Assign = GraphAssign;

            //
            // Preserve the original AddKeys and Verify pair selected by
            // GraphInitializeRoutines for the legacy seeded hash path.
            //

            if (TableCreateFlags.UseOriginalSeededHashRoutines) {
                break;
            }
            Graph->Vtbl->AddKeys = (
                (TableCreateFlags.HashAllKeysFirst != FALSE) ?
                    GraphHashKeysThenAdd : GraphAddKeys
            );
            break;

        case 2:
            ASSERT(!IsUsingAssigned16(Graph));

            Graph->Vtbl->IsAcyclic = GraphIsAcyclic;
            Graph->Vtbl->Assign = GraphAssign2;
            Graph->Vtbl->AddKeys = (
                (TableCreateFlags.HashAllKeysFirst != FALSE) ?
                    GraphHashKeysThenAdd : GraphAddKeys
            );
            break;

        case 3:

            if (!IsUsingAssigned16(Graph)) {
                Graph->Vtbl->IsAcyclic = GraphIsAcyclic3;
                Graph->Vtbl->Assign = GraphAssign3;
                Graph->Vtbl->AddKeys = (
                    (TableCreateFlags.HashAllKeysFirst != FALSE) ?
                        GraphHashKeysThenAdd3 : GraphAddKeys3
                );
            } else {

                ASSERT(Graph->Vtbl->Verify == GraphVerify16);
                ASSERT(Graph->Vtbl->IsAcyclic == GraphIsAcyclic16);
                ASSERT(Graph->Vtbl->Assign == GraphAssign16);
                ASSERT(Graph->Vtbl->RegisterSolved == GraphRegisterSolved16);

                if (TableCreateFlags.HashAllKeysFirst != FALSE) {
                    ASSERT(Graph->Vtbl->AddKeys == GraphHashKeysThenAdd16);
                } else {
                    ASSERT(Graph->Vtbl->AddKeys == GraphAddKeys16);
                }

                ASSERT(Graph->Vtbl->CalculateAssignedMemoryCoverage ==
                       GraphCalculateAssigned16MemoryCoverage);

            }
            break;

        default:
            PH_RAISE(PH_E_UNREACHABLE_CODE);
            break;
    }

    //
    // Intentional follow-on to SkipGraphVtblHackery.
    //

SkipGraphVtblHackery:

    if (Keys->KeySizeInBytes == sizeof(ULONGLONG)) {
        Graph->Flags.UsedAvx2HashFunction = FALSE;
        Graph->Flags.UsedAvx512HashFunction = FALSE;
        Graph->Vtbl->HashKeys = GraphHashKeysNative64;
        Graph->Vtbl->Verify = GraphVerifyNative64;
    }

    //
    // Allocate (or reallocate) arrays.
    //

#define ALLOC_ARRAY_BYTES(Name, Type, Bytes)        \
    if (!Graph->Name) {                             \
        Graph->Name = (Type)(                       \
            Allocator->Vtbl->AlignedMalloc(         \
                Allocator,                          \
                (ULONG_PTR)(Bytes),                 \
                YMMWORD_ALIGNMENT                   \
            )                                       \
        );                                          \
    } else {                                        \
        Graph->Name = (Type)(                       \
            Allocator->Vtbl->AlignedReAlloc(        \
                Allocator,                          \
                Graph->Name,                        \
                (ULONG_PTR)(Bytes),                 \
                YMMWORD_ALIGNMENT                   \
            )                                       \
        );                                          \
    }                                               \
    if (!Graph->Name) {                             \
        Result = E_OUTOFMEMORY;                     \
        goto Error;                                 \
    }

#define ALLOC_ARRAY(Name, Type) \
    ALLOC_ARRAY_BYTES(Name, Type, Info->Name##SizeInBytes)

    //
    // Order and Vertices3 are always resized together. Keeping them in
    // one block lets the heap reuse the peel storage on repeated solves
    // without the verifier's old temporary key array. Both sizes are
    // YMM-aligned. Allow for the aligned allocator's header and padding.
    //

    if (Info->OrderSizeInBytes > Limit ||
        Info->Vertices3SizeInBytes > Limit - Info->OrderSizeInBytes) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }
    ALLOC_ARRAY_BYTES(Order,
                      PLONG,
                      Info->OrderSizeInBytes + Info->Vertices3SizeInBytes);

    Graph->Vertices3 = (Info->Vertices3SizeInBytes ?
                        (PVERTEX3)((PBYTE)Graph->Order +
                                   (SIZE_T)Info->OrderSizeInBytes) :
                        NULL);

    ALLOC_ARRAY(Assigned, PASSIGNED);

    if (Info->PeeledVerticesSizeInBytes > 0) {
        ALLOC_ARRAY(PeeledVertices, PVERTEX);
    }

    if (Graph->Impl == 1 || Graph->Impl == 2) {
        Graph->Flags.UsingPackedVertices3 = FALSE;
        ALLOC_ARRAY(Edges, PEDGE);
        ALLOC_ARRAY(Next, PEDGE);
        ALLOC_ARRAY(First, PVERTEX);
    } else {
        ASSERT(Graph->Impl == 3);
        Graph->Flags.UsingPackedVertices3 =
            GraphUsePackedVertices3(Graph, Table);

        //
        // N.B. We don't do `ALLOC_ARRAY(Edges3, PEDGE3);` as it's handled by
        //      the code block below (via VertexPairs allocation).
        //
    }

#undef ALLOC_ARRAY
#undef ALLOC_ARRAY_BYTES

    Graph->Flags.Vertices3Dirty = TRUE;
    Graph->Flags.OrderDirty = TRUE;
    Graph->Flags.AssignedBitmapDirty = TRUE;
    Graph->Flags.CoverageDirty = TRUE;

    //
    // If we're hashing all keys first, prepare the vertex pairs array if it
    // hasn't already been prepared.  The key count remains constant, but
    // crossing the 16-bit vertex limit doubles the size of each vertex pair.
    //

    if (TableCreateFlags.HashAllKeysFirst || Graph->Impl == 3) {

        VertexPairsSizeInBytes = (SIZE_T)Info->VertexPairsSizeInBytes;
        ASSERT(VertexPairsSizeInBytes != 0);

        if (Graph->VertexPairs != NULL &&
            Graph->VertexPairsLogicalSizeInBytes != VertexPairsSizeInBytes) {
            if (!VirtualFree(Graph->VertexPairs,
                             VFS(Graph->VertexPairsAllocationSizeInBytes),
                             MEM_RELEASE)) {
                SYS_ERROR(VirtualFree);
                Result = PH_E_SYSTEM_CALL_FAILED;
                goto Error;
            }
            Graph->VertexPairs = NULL;
            Graph->VertexPairsAllocationSizeInBytes = 0;
        }

        if (Graph->VertexPairs == NULL) {

            LargePagesForVertexPairs = (BOOLEAN)(
                TableCreateFlags.TryLargePagesForVertexPairs != FALSE
            );

            ProtectionFlags = PAGE_READWRITE;

            if (Graph->Flags.WantsWriteCombiningForVertexPairsArray) {

                //
                // Large pages and write-combine are incompatible.  (This will
                // have been weeded out by IsValidTableCreateFlags(), so we can
                // just ASSERT() instead here.)
                //

                ASSERT(!LargePagesForVertexPairs);

                ProtectionFlags |= PAGE_WRITECOMBINE;
            }

            //
            // Proceed with allocation of the vertex pairs array.
            //

            Alloc = Rtl->Vtbl->TryLargePageVirtualAlloc;
            Graph->VertexPairs = Alloc(Rtl,
                                       NULL,
                                       VertexPairsSizeInBytes,
                                       MEM_RESERVE | MEM_COMMIT,
                                       ProtectionFlags,
                                       &LargePagesForVertexPairs);

            if (Graph->VertexPairs == NULL) {
                Result = E_OUTOFMEMORY;
                goto Error;
            }

            Graph->VertexPairsLogicalSizeInBytes = VertexPairsSizeInBytes;
            Graph->VertexPairsAllocationSizeInBytes = (
                LargePagesForVertexPairs ?
                ALIGN_UP(VertexPairsSizeInBytes, GetLargePageMinimum()) :
                VertexPairsSizeInBytes
            );

            //
            // Update the graph flags indicating whether or not large pages
            // were used, and if write-combining is active.
            //

            Graph->Flags.VertexPairsArrayUsesLargePages =
                LargePagesForVertexPairs;

            Graph->Flags.VertexPairsArrayIsWriteCombined =
                Graph->Flags.WantsWriteCombiningForVertexPairsArray;

        }
    }

    //
    // Set the bitmap sizes and then allocate (or reallocate) the bitmap
    // buffers.
    //

    Graph->DeletedEdgesBitmap.SizeOfBitMap = Graph->TotalNumberOfEdges;
    Graph->VisitedVerticesBitmap.SizeOfBitMap = Graph->NumberOfVertices;
    Graph->AssignedBitmap.SizeOfBitMap = Graph->NumberOfVertices;
    Graph->IndexBitmap.SizeOfBitMap = Graph->NumberOfVertices;

#define ALLOC_BITMAP_BUFFER(Name)                            \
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

    ALLOC_BITMAP_BUFFER(DeletedEdgesBitmap);
    ALLOC_BITMAP_BUFFER(VisitedVerticesBitmap);
    ALLOC_BITMAP_BUFFER(AssignedBitmap);
    ALLOC_BITMAP_BUFFER(IndexBitmap);

    //
    // Check to see if we're in "first graph wins" mode, and have also been
    // asked to skip memory coverage information.  If so, we can jump straight
    // to the end and finish up.
    //

    if (FirstSolvedGraphWinsAndSkipMemoryCoverage(Context)) {
        Graph->Flags.WantsAssignedMemoryCoverage = FALSE;
        goto End;
    }

    Graph->Flags.WantsAssignedMemoryCoverageForKeysSubset =
        BestMemoryCoverageForKeysSubset(Context);
    Graph->Flags.WantsAssignedMemoryCoverage =
        !BestMemoryCoverageForKeysSubset(Context);


#define ALLOC_ASSIGNED_ARRAY(Counts, Name, Type)        \
    do {                                                \
        PASSIGNED_##Type##_COUNT Buffer;                \
        if (!Counts->Name) {                            \
            Buffer = (PASSIGNED_##Type##_COUNT)(        \
                Allocator->Vtbl->AlignedMalloc(         \
                    Allocator,                          \
                    (ULONG_PTR)Info->Name##SizeInBytes, \
                    YMMWORD_ALIGNMENT                   \
                )                                       \
            );                                          \
        } else {                                        \
            Buffer = (PASSIGNED_##Type##_COUNT)(        \
                Allocator->Vtbl->AlignedReAlloc(        \
                    Allocator,                          \
                    Counts->Name,                       \
                    (ULONG_PTR)Info->Name##SizeInBytes, \
                    YMMWORD_ALIGNMENT                   \
                )                                       \
            );                                          \
        }                                               \
        if (!Buffer) {                                  \
            Result = E_OUTOFMEMORY;                     \
            goto Error;                                 \
        }                                               \
        Counts->Name = Buffer;                          \
    } while (0)

    //
    // A cancelled worker can skip one or more resizes. Reuse the large
    // page counts only if this graph loaded the required dimensions.
    //

#define ALLOC_ASSIGNED_LARGE_PAGE_ARRAY(Counts)            \
    if (!Counts->NumberOfAssignedPerLargePage ||           \
        Counts->TotalNumberOfLargePages !=                 \
            Info->AssignedArrayNumberOfLargePages) {       \
        ALLOC_ASSIGNED_ARRAY(Counts,                       \
                             NumberOfAssignedPerLargePage, \
                             LARGE_PAGE);                  \
        Counts->TotalNumberOfLargePages =                  \
            Info->AssignedArrayNumberOfLargePages;         \
    }

    //
    // Fill out the assigned memory coverage structure and allocate buffers.
    //

    if (!IsUsingAssigned16(Graph)) {

        Coverage = &Graph->AssignedMemoryCoverage;

        Coverage->TotalNumberOfPages =
            Info->AssignedArrayNumberOfPages;

        Coverage->TotalNumberOfCacheLines =
            Info->AssignedArrayNumberOfCacheLines;

        Coverage->TotalNumberOfGpuSectors =
            Info->AssignedArrayNumberOfGpuSectors;

        Coverage->TotalNumberOfGpuCacheLines =
            Info->AssignedArrayNumberOfGpuCacheLines;

        ALLOC_ASSIGNED_ARRAY(Coverage, NumberOfAssignedPerPage, PAGE);
        ALLOC_ASSIGNED_ARRAY(Coverage,
                             NumberOfAssignedPerCacheLine,
                             CACHE_LINE);

        ALLOC_ASSIGNED_LARGE_PAGE_ARRAY(Coverage);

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
    } else {

        Coverage16 = &Graph->Assigned16MemoryCoverage;

        Coverage16->TotalNumberOfPages =
            Info->AssignedArrayNumberOfPages;

        Coverage16->TotalNumberOfCacheLines =
            Info->AssignedArrayNumberOfCacheLines;

        Coverage16->TotalNumberOfGpuSectors =
            Info->AssignedArrayNumberOfGpuSectors;

        Coverage16->TotalNumberOfGpuCacheLines =
            Info->AssignedArrayNumberOfGpuCacheLines;

        ALLOC_ASSIGNED_ARRAY(Coverage16, NumberOfAssignedPerPage, PAGE);

        ALLOC_ASSIGNED_ARRAY(Coverage16,
                             NumberOfAssignedPerCacheLine,
                             CACHE_LINE);

        ALLOC_ASSIGNED_LARGE_PAGE_ARRAY(Coverage16);
    }

    Graph->EndpointSubsetEdges = NULL;
    if (Info->EndpointLocalityScratchSizeInBytes > 0) {
        SIZE_T AllocationSize;

        //
        // Reserve a private, aligned epoch slot beyond the advertised
        // arrays.  The page-rounded heap estimate covers the arrays,
        // and the growable heap supplies this extra YMMWORD per graph.
        // A resize can move every array boundary.
        //

        AllocationSize = (SIZE_T)Info->EndpointLocalityScratchSizeInBytes +
                         sizeof(YMMWORD);
        if (AllocationSize < Info->EndpointLocalityScratchSizeInBytes) {
            Result = E_OUTOFMEMORY;
            goto Error;
        }
        if (Graph->EndpointLocalityScratch == NULL) {
            Graph->EndpointLocalityScratch =
                Allocator->Vtbl->AlignedMalloc(
                    Allocator,
                    AllocationSize,
                    YMMWORD_ALIGNMENT
                );
            if (Graph->EndpointLocalityScratch == NULL) {
                Result = E_OUTOFMEMORY;
                goto Error;
            }
        } else {
            PVOID NewEndpointLocalityScratch;

            NewEndpointLocalityScratch =
                Allocator->Vtbl->AlignedReAlloc(
                    Allocator,
                    Graph->EndpointLocalityScratch,
                    AllocationSize,
                    YMMWORD_ALIGNMENT
                );
            if (NewEndpointLocalityScratch == NULL) {
                Result = E_OUTOFMEMORY;
                goto Error;
            }
            Graph->EndpointLocalityScratch = NewEndpointLocalityScratch;
        }
        Graph->EndpointLocalityScratchSizeInBytes = AllocationSize;
        ZeroInline(Graph->EndpointLocalityScratch, AllocationSize);
        GraphResolveEndpointSubset(Graph);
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

    if (SUCCEEDED(Result)) {
        Graph->Flags.IsInfoLoaded = TRUE;
        Graph->LastLoadedNumberOfVertices = Graph->NumberOfVertices;
    }

    return Result;
}


ULONGLONG
GraphReserveAttempt(
    _Inout_ PPERFECT_HASH_CONTEXT Context
    )
{
    BOOLEAN Expired;
    ULONGLONG Attempt;

    Attempt = PhTryReserveProjectedAttempt(Context, &Expired);
    if (Expired) {
        PerfectHashContextExpireSolve(Context);
    }
    return Attempt;
}

static
ULONGLONG
GraphRetryAfterResizeThreshold(
    _Inout_ PGRAPH Graph
    )
/*++

Routine Description:

    A resize threshold closes admission only until the first solution.
    Keep workers available while the last draws could still succeed.
    A fixed or maximum budget cannot reopen.

--*/
{
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;
    if (GraphBudgetExhausted(Context)) {
        return 0;
    }

    //
    // Wait only at the unsolved threshold.  If a draw aborted without
    // contributing a failure, the worker count still lets us drain.
    // Queued workers cannot own a draw. Waiting for all scheduled
    // callbacks could deadlock a pool with fewer threads than callbacks.
    // Never hold the winner lock while waiting for another worker.
    //

    EnterCriticalSection(&Context->BestGraphCriticalSection);
    Context->WaitingBestGraphWorkers++;
    while (Context->WaitingBestGraphWorkers <
               Context->RemainingBestGraphWorkers &&
           Context->WaitingBestGraphWorkers <
               InterlockedCompareExchange(&Context->ActiveSolvingLoops, 0, 0) &&
           !PhLoadSolverCounter(&Context->FinishedCount) &&
           PhLoadSolverCounter(&Context->FailedAttempts) <
               Context->ResizeTableThreshold &&
           !StopSolving(Context)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
#ifdef PH_WINDOWS
        Sleep(1);
#else
        usleep(1000);
#endif
        if (!GraphShouldWeContinueTryingToSolve(Graph)) {
            EnterCriticalSection(&Context->BestGraphCriticalSection);
            break;
        }
        EnterCriticalSection(&Context->BestGraphCriticalSection);
    }
    Context->WaitingBestGraphWorkers--;
    LeaveCriticalSection(&Context->BestGraphCriticalSection);

    if (!GraphShouldWeContinueTryingToSolve(Graph)) {
        return 0;
    }
    return GraphReserveAttempt(Context);
}

#ifndef PH_USE_CUDA
static
#endif
_Must_inspect_result_
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphResetForAttempt(
    _In_ PGRAPH Graph,
    _In_ ULONGLONG ReservedAttempt
    )
/*++

Routine Description:

    Resets the state of a graph instance before a solving attempt, clearing any
    state from the previous solving attempt, if applicable.

Arguments:

    Graph - Supplies a pointer to the graph instance to reset.

    ReservedAttempt - Supplies a CPU finalist or GPU oracle attempt, or
        zero to reserve a new solver attempt.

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
    PRTL Rtl;
    PRNG Rng;
    BOOL Success;
    PGRAPH_INFO Info;
    HRESULT Result;
    ULONG OldProtection;
    ULONG ProtectionFlags;
    ULONG TotalNumberOfPages;
    ULONG TotalNumberOfLargePages;
    ULONG TotalNumberOfCacheLines;
    ULONG TotalNumberOfGpuSectors;
    ULONG TotalNumberOfGpuCacheLines;
    PPERFECT_HASH_CONTEXT Context;
    SIZE_T VertexPairsSizeInBytes;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED16_MEMORY_COVERAGE Coverage16;
    PASSIGNED_PAGE_COUNT NumberOfAssignedPerPage;
    PASSIGNED_LARGE_PAGE_COUNT NumberOfAssignedPerLargePage;
    PASSIGNED_CACHE_LINE_COUNT NumberOfAssignedPerCacheLine;
    PULONG SubsetHitsPerGpuSector;

    //
    // Initialize aliases.
    //

    Result = S_OK;
    Context = Graph->Context;
    Info = Graph->Info;
    Rtl = Context->Rtl;
    TableCreateFlags.AsULongLong = Context->Table->TableCreateFlags.AsULongLong;

    //
    // The Chm01 coordinator replays shortlisted attempts after all
    // workers have stopped. Do not reserve or change any solve counters.
    //

    if (ReservedAttempt && Context->AlgorithmId == PerfectHashChm01AlgorithmId) {
        Graph->Attempt = ReservedAttempt;
        ReservedAttempt = 0;
        goto ResetBuffers;
    }

    MAYBE_STOP_GRAPH_SOLVING(Graph);

    //
    // A CPU oracle resets its buffers for the GPU's attempt.  Only an
    // independent solver reserves an attempt or requests a resize.
    //

    ++Graph->ThreadAttempt;

    if (ReservedAttempt != 0) {
        Graph->Attempt = ReservedAttempt;
        goto ResetBuffers;
    }

#ifdef PH_USE_CUDA
    if (Context->AlgorithmId == PerfectHashChm02AlgorithmId) {
        Result = ReserveChm02Attempt(Graph);
        if (Result != S_OK) {
            return Result;
        }
        goto ResetBuffers;
    }
#endif

    if (PhUsesBoundedChm01Attempts(Context->Table->Keys) ||
        GraphRetainsCpuWinner(Context)) {
        Graph->Attempt = GraphReserveAttempt(Context);
        if (!Graph->Attempt && GraphRetainsCpuWinner(Context)) {
            Graph->Attempt = GraphRetryAfterResizeThreshold(Graph);
        }
        if (!Graph->Attempt) {
            return PH_S_GRAPH_SOLVING_STOPPED;
        }
        goto ResetBuffers;
    }

    Graph->Attempt = InterlockedIncrement64(&Context->Attempts);

    if ((Context->FinishedCount == 0) &&
        Graph->Attempt - 1 == Context->ResizeTableThreshold) {

        if (!SetEvent(Context->TryLargerTableSizeEvent)) {
            SYS_ERROR(SetEvent);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }
        SetStopSolving(Context);
        return PH_S_TABLE_RESIZE_IMMINENT;
    }

    //
    // Check if we're capping fixed or maximum attempts; if so, and we've made
    // sufficient attempts, indicate stop solving.
    //

    if (Context->FixedAttempts > 0) {
        if (Graph->Attempt - 1 == Context->FixedAttempts) {
            Context->State.FixedAttemptsReached = TRUE;
            Result = PH_S_FIXED_ATTEMPTS_REACHED;
        }
    } else if (Context->MaxAttempts > 0) {
        if (Graph->Attempt - 1 == Context->MaxAttempts) {
            Context->State.MaxAttemptsReached = TRUE;
            Result = PH_S_MAX_ATTEMPTS_REACHED;
        }
    }

    if (Result != S_OK) {
        PerfectHashContextEndSolveTimers(Context);
        SetStopSolving(Context);
        SubmitThreadpoolWork(Context->FinishedWork);
        return Result;
    }

ResetBuffers:

    //
    // Clear the bitmap buffers.
    //

#define ZERO_BITMAP_BUFFER(Name)                             \
    if (Info->Name##BufferSizeInBytes > 0) {                 \
        ASSERT(0 == Info->Name##BufferSizeInBytes -          \
               ((Info->Name##BufferSizeInBytes >> 3) << 3)); \
        ZeroMemory((PDWORD64)Graph->Name.Buffer,             \
                   Info->Name##BufferSizeInBytes);           \
    }

    ZERO_BITMAP_BUFFER(DeletedEdgesBitmap);
    ZERO_BITMAP_BUFFER(VisitedVerticesBitmap);
    if (Graph->Impl != 3 || Graph->Flags.AssignedBitmapDirty != FALSE) {
        ZERO_BITMAP_BUFFER(AssignedBitmap);
        Graph->Flags.AssignedBitmapDirty = FALSE;
    }
    ZERO_BITMAP_BUFFER(IndexBitmap);

    //
    // "Empty" all of the nodes.
    //

#define EMPTY_ARRAY(Name)                              \
    if (Info->Name##SizeInBytes > 0) {                 \
        ASSERT(0 == Info->Name##SizeInBytes -          \
               ((Info->Name##SizeInBytes >> 3) << 3)); \
        FillMemory((PDWORD64)Graph->Name,              \
                   Info->Name##SizeInBytes,            \
                   (BYTE)~0);                          \
    }

    EMPTY_ARRAY(Next);
    EMPTY_ARRAY(First);
    EMPTY_ARRAY(Edges);

    //
    // Selective dirty-tracked reset for GraphImpl3 vs full reset for Impl 1/2.
    //

#define ZERO_ARRAY(Name)                               \
    if (Info->Name##SizeInBytes > 0) {                 \
        ASSERT(0 == Info->Name##SizeInBytes -          \
               ((Info->Name##SizeInBytes >> 3) << 3)); \
        ZeroMemory((PDWORD64)Graph->Name,              \
                   Info->Name##SizeInBytes);           \
    }

    if (Graph->Impl == 3 && !IsCuGraph(Graph)) {
        // Order[] is zeroed once per allocation/resize and rewritten across all
        // [0, NumberOfKeys) slots on every acyclic solve (cyclic attempts never
        // read Order[]).
        if (Graph->Flags.OrderDirty != FALSE) {
            ZERO_ARRAY(Order);
            Graph->Flags.OrderDirty = FALSE;
        }
        if (Graph->Flags.Vertices3Dirty != FALSE) {
            if (Graph->Flags.UsingPackedVertices3 != FALSE &&
                Graph->Flags.AttemptPromotedVertices3 == FALSE) {
                ULONGLONG PackedSizeInBytes = ALIGN_UP_YMMWORD(
                    sizeof(ULONG) * (ULONGLONG)Graph->NumberOfVertices
                );
                ZeroMemory((PDWORD64)Graph->PackedVertices3, PackedSizeInBytes);
            } else {
                ZERO_ARRAY(Vertices3);
                Graph->Flags.AttemptPromotedVertices3 = FALSE;
            }
            Graph->Flags.Vertices3Dirty = FALSE;
        } else {
            Graph->Flags.AttemptPromotedVertices3 = FALSE;
        }
    } else {
        ZERO_ARRAY(Order);
        ZERO_ARRAY(Assigned);
        ZERO_ARRAY(Vertices3);
        Graph->Flags.OrderDirty = FALSE;
        Graph->Flags.Vertices3Dirty = FALSE;
    }

    if (!IsUsingAssigned16(Graph)) {
        Graph->OrderIndex = (LONG)Graph->NumberOfKeys;
        ASSERT(Graph->OrderIndex > 0);
    } else {
        Graph->Order16Index = (SHORT)Graph->NumberOfKeys;
        ASSERT(Graph->Order16Index > 0);
    }

    if (TableCreateFlags.HashAllKeysFirst || Graph->Impl == 3) {

        ASSERT(Graph->VertexPairs != NULL);

        if (Graph->Flags.WantsWriteCombiningForVertexPairsArray &&
            !Graph->Flags.VertexPairsArrayIsWriteCombined) {

            //
            // GraphLoadInfo sized this allocation for the current
            // pair width, including after a change of solver width.
            //

            VertexPairsSizeInBytes = Graph->VertexPairsAllocationSizeInBytes;
            ASSERT(VertexPairsSizeInBytes != 0);
            ProtectionFlags = PAGE_READWRITE | PAGE_WRITECOMBINE;

            Success = VirtualProtect(Graph->VertexPairs,
                                     VertexPairsSizeInBytes,
                                     ProtectionFlags,
                                     &OldProtection);

            if (Success) {
                Graph->Flags.VertexPairsArrayIsWriteCombined = TRUE;
            } else {
                SYS_ERROR(VirtualProtect);
                Result = PH_E_SYSTEM_CALL_FAILED;
                goto End;
            }
        }
    }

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

    Graph->SolvedTime.AsULongLong = 0;

    Graph->Flags.Shrinking = FALSE;
    Graph->Flags.IsAcyclic = FALSE;

    RESET_GRAPH_COUNTERS();

    //
    // Initialize the RNG.  The subsequence is derived from whatever the base
    // RNG subsequence was (via --RngSubsequence=N, or 0 default), plus the
    // current solving attempt (Graph->Attempt).  The Chm02 CPU oracle takes
    // the second subsequence of the GPU/CPU pair for each reserved attempt.
    // A shard uses the same global attempt for the GPU and its oracle.
    //
    // (Remember that the PRNG we support, Philox4x3210, is primarily included
    // in order to yield consistent benchmarking environments.  If actual graph
    // solving is being done in order to generate perfect hash tables, then the
    // --Rng=System should always be used, as this will yield much better random
    // numbers (at the expense of varying runtimes, so, not useful if you're
    // benchmarking).)
    //

    Rng = Graph->Rng;
    Result = Rng->Vtbl->InitializePseudo(
        Rng,
        Context->RngId,
        &Context->RngFlags,
        Context->RngSeed,
        Context->RngSubsequence +
            (Context->Table->CuAttemptStride ?
             GetSeedAttempt(Context->Table, Graph->Attempt) :
             Graph->Attempt + ReservedAttempt),
        Context->RngOffset
    );

    if (FAILED(Result)) {
        PH_ERROR(GraphLoadInfo_RngInitializePseudo, Result);
        goto Error;
    }

    //
    // Avoid the overhead of resetting the memory coverage if we're in "first
    // graph wins" mode and have been requested to skip memory coverage.
    //

    if (FirstSolvedGraphWinsAndSkipMemoryCoverage(Context)) {
        goto End;
    }

    if (Graph->Impl == 3 && !IsCuGraph(Graph) &&
        Graph->Flags.CoverageDirty == FALSE) {
        goto End;
    }
    Graph->Flags.CoverageDirty = FALSE;

    //
    // Clear the assigned memory coverage counts and arrays.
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

#define ZERO_ASSIGNED_ARRAY(Name) \
        ZeroMemory(Coverage->Name, Info->Name##SizeInBytes)

        ZERO_ASSIGNED_ARRAY(NumberOfAssignedPerPage);
        ZERO_ASSIGNED_ARRAY(NumberOfAssignedPerLargePage);
        ZERO_ASSIGNED_ARRAY(NumberOfAssignedPerCacheLine);
        if (Coverage->SubsetHitsPerGpuSector != NULL &&
            Info->SubsetHitsPerGpuSectorSizeInBytes > 0) {
            ZERO_ASSIGNED_ARRAY(SubsetHitsPerGpuSector);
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

#define ZERO_ASSIGNED16_ARRAY(Name) \
        ZeroMemory(Coverage16->Name, Info->Name##SizeInBytes)

        ZERO_ASSIGNED16_ARRAY(NumberOfAssignedPerPage);
        ZERO_ASSIGNED16_ARRAY(NumberOfAssignedPerLargePage);
        ZERO_ASSIGNED16_ARRAY(NumberOfAssignedPerCacheLine);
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


//
// Called by the last bounded or retained Chm01 worker. All admitted
// attempts have finished. As in GraphResetForAttempt, a resize
// takes precedence over an equal attempt cap when no graph won.
//

BOOLEAN
PhFinishProjectedAttempts(
    _Inout_ PPERFECT_HASH_CONTEXT Context
    )
{
    BOOLEAN BudgetReached;

    if (StopSolving(Context)) {
        return FALSE;
    }

    //
    // A worker can abort after reservation, e.g. on a protection error.
    // Only completed draws count toward a limit. A solution retained
    // before an abort still needs its elapsed time.
    //

    if (Context->Attempts - Context->FailedAttempts == Context->FinishedCount) {
        if (!Context->FinishedCount &&
            Context->Attempts == Context->ResizeTableThreshold) {

            //
            // The last draw can retire without another loop check.
            // An unsolved resize keeps the deadline live even when
            // that draw also used the last attempt.
            //

            if (GraphRetainsCpuWinner(Context) &&
                Context->SolveDeadlineMilliseconds &&
                GetTickCount64() >= Context->SolveDeadlineMilliseconds) {
                PerfectHashContextExpireSolve(Context);
                return FALSE;
            }
            return TRUE;
        }
        if (Context->FixedAttempts &&
            Context->Attempts >= Context->FixedAttempts) {
            Context->State.FixedAttemptsReached = TRUE;
        } else if (Context->MaxAttempts &&
                   Context->Attempts >= Context->MaxAttempts) {
            Context->State.MaxAttemptsReached = TRUE;
        }
    }

    //
    // Publish the stop before the last callback wakes the console
    // with a success or failure event. All admitted draws have retired.
    //

    BudgetReached = (Context->State.FixedAttemptsReached ||
                     Context->State.MaxAttemptsReached);
    if (BudgetReached && GraphRetainsCpuWinner(Context)) {
        SetStopSolving(Context);
    } else if (BudgetReached || Context->FinishedCount) {
        PerfectHashContextEndSolveTimers(Context);
    }
    return FALSE;
}

GRAPH_RESET GraphReset;

_Use_decl_annotations_
HRESULT
GraphReset(
    PGRAPH Graph
    )
{
    return GraphResetForAttempt(Graph, 0);
}

static
HRESULT
GraphReplayFinalist(
    _Inout_ PGRAPH Graph,
    _In_ PBEST_GRAPH_SHORTLIST_ENTRY Entry
    )
/*++

Routine Description:

    A worker's buffers can be reused after the coordinator drains the
    search. Replay the exact seed words, including zero shift bytes,
    without reserving an attempt or counting another solution.

--*/
{
    HRESULT Result;

    Result = GraphResetForAttempt(Graph, Entry->Attempt);
    if (Result != PH_S_CONTINUE_GRAPH_SOLVING) {
        return FAILED(Result) ? Result : E_UNEXPECTED;
    }
    Graph->SolutionNumber = Entry->SolutionNumber;
    memcpy(Graph->Seeds, Entry->Seeds, Graph->NumberOfSeeds * sizeof(ULONG));
    Result = Graph->Vtbl->AddKeys(Graph,
                                  Graph->NumberOfKeys,
                                  (PKEY)Graph->Keys->KeyArrayBaseAddress);
    if (FAILED(Result)) {
        return Result;
    }
    Result = Graph->Vtbl->IsAcyclic(Graph);
    if (FAILED(Result)) {
        return Result;
    }
    return Graph->Vtbl->Assign(Graph);
}

HRESULT
GraphTuneBestGraph(
    _Inout_ PGRAPH *WinnerPointer,
    _In_ ULONG NumberOfGraphs,
    _In_reads_(NumberOfGraphs) PGRAPH *Graphs
    )
/*++

Routine Description:

    Compare distinct slot leaders against the primary. Keep the primary
    intact, borrow one retired worker for reconstruction and release all
    temporary assignment copies before the normal verification/save path.

--*/
{
    ULONG Count;
    ULONG Index;
    ULONG Slot;
    ULONG Winner;
    ULONG Slots[MAX_BEST_GRAPH_SHORTLIST + 1];
    SIZE_T SeedBytes;
    SIZE_T Bytes;
    HRESULT Result;
    LARGE_INTEGER Start;
    LARGE_INTEGER End;
    PGRAPH Primary;
    PGRAPH Scratch = NULL;
    PPERFECT_HASH_CONTEXT Context;
    PBEST_GRAPH_SHORTLIST_ENTRY Entry;
    GRAPH_TUNE_FINALIST Finalists[MAX_BEST_GRAPH_SHORTLIST + 1] = { 0 };
    PALLOCATOR Allocator;

    Primary = *WinnerPointer;
    Context = Primary->Context;
    Allocator = Primary->Allocator;
    SeedBytes = Primary->NumberOfSeeds * sizeof(ULONG);
    Slots[0] = MAX_BEST_GRAPH_SHORTLIST;
    Finalists[0].Seeds = Primary->Seeds;
    Finalists[0].Assigned = Primary->Assigned;
    Count = 1;

    for (Slot = 0; Slot < Context->BestGraphShortlistCount; Slot++) {
        Entry = &Context->Shortlist[Slot];
        if (!Entry->Attempt) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        for (Index = 0; Index < Count; Index++) {
            if (!memcmp(Finalists[Index].Seeds, Entry->Seeds, SeedBytes)) {
                break;
            }
        }
        if (!Index && Slots[0] == MAX_BEST_GRAPH_SHORTLIST) {
            Slots[0] = Slot;
        } else if (Index == Count) {
            Slots[Count] = Slot;
            Finalists[Count++].Seeds = Entry->Seeds;
        }
    }

    Context->TuneFinalistCount = Count;
    Context->TuneWinningSlot = Slots[0];
    Context->TuneWinningAttempt = Primary->Attempt;
    Context->TuneSpeedup = 1.0;
    if (Count == 1) {
        return S_OK;
    }

    QueryPerformanceCounter(&Start);
    for (Index = 0; Index < NumberOfGraphs; Index++) {
        if (Graphs[Index] != Primary && IsGraphInfoLoaded(Graphs[Index])) {
            Scratch = Graphs[Index];
            break;
        }
    }
    if (!Scratch) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    Bytes = (SIZE_T)Primary->Info->AssignedSizeInBytes;
    AcquireGraphLockExclusive(Scratch);
    for (Index = 1; Index < Count; Index++) {
        Entry = &Context->Shortlist[Slots[Index]];
        Result = GraphReplayFinalist(Scratch, Entry);
        if (FAILED(Result)) {
            goto Cleanup;
        }
        if (Index == Count - 1) {
            Finalists[Index].Assigned = Scratch->Assigned;
            break;
        }
        Finalists[Index].Assigned = Allocator->Vtbl->Malloc(Allocator, Bytes);
        if (!Finalists[Index].Assigned) {
            Result = E_OUTOFMEMORY;
            goto Cleanup;
        }
        memcpy(Finalists[Index].Assigned, Scratch->Assigned, Bytes);
    }

    Result = GraphTuneFinalists(Primary, Count, Finalists, &Winner,
                                &Context->TuneSpeedup);
    if (FAILED(Result) || Winner == 0) {
        goto Cleanup;
    }

    Slot = Slots[Winner];
    Entry = &Context->Shortlist[Slot];
    if (Winner != Count - 1) {
        Result = GraphReplayFinalist(Scratch, Entry);
        if (FAILED(Result)) {
            goto Cleanup;
        }
    }
    Result = GraphCaptureSolvedTime(Scratch);
    if (FAILED(Result)) {
        goto Cleanup;
    }
    if (!DoesBestCoverageTypeRequireHostVertexPairs(Context->BestCoverageType)) {
        GraphScoreEndpointCandidate(Scratch, BestCoverageTypeNullId);
    }
    GraphCalculateSolvedCoverage(Scratch);

    //
    // The coordinator reads the RNG provenance from the selected graph.
    // Restore the original stream position, including discarded draws.
    //

    if (Context->RngId == PerfectHashRngPhilox43210Id) {
        Scratch->Rng->Seed = Entry->RngSeed;
        Scratch->Rng->Subsequence = Entry->RngSubsequence;
        Scratch->Rng->Philox43210.TotalCount = Entry->RngCurrentOffset;
    }
    Context->TuneWinningSlot = Slot;
    Context->TuneWinningAttempt = Entry->Attempt;
    *WinnerPointer = Scratch;

Cleanup:
    ReleaseGraphLockExclusive(Scratch);
    for (Index = 1; Index < Count - 1; Index++) {
        if (Finalists[Index].Assigned) {
            Allocator->Vtbl->FreePointer(Allocator, &Finalists[Index].Assigned);
        }
    }
    QueryPerformanceCounter(&End);
    Context->TuneElapsedMicroseconds = PhElapsedMicroseconds(
        (ULONGLONG)(End.QuadPart - Start.QuadPart),
        (ULONGLONG)Context->Frequency.QuadPart
    );
    return Result;
}

GRAPH_LOAD_NEW_SEEDS GraphLoadNewSeeds;

_Use_decl_annotations_
HRESULT
GraphLoadNewSeeds(
    PGRAPH Graph
    )
/*++

Routine Description:

    Loads new seed data for a graph instance.  This is called prior to each
    solving attempt.

Arguments:

    Graph - Supplies a pointer to the graph instance for which the new seed
        data will be loaded.

Return Value:

    S_OK - Success.

    E_POINTER - Graph was NULL.

    PH_E_NO_MORE_SEEDS - No more seed data is available.  (Not currently
        returned for this implementation.)

    PH_E_SPARE_GRAPH - Graph is indicated as the spare graph.

--*/
{
    PRNG Rng;
    HRESULT Result;
    ULONG SizeInBytes;
    ULONG NumberOfSeeds;
    BOOLEAN UseNormalizedSeeds;
    ULONGLONG SeedAttempt;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_CONTEXT Context;
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS Params;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }

    if (IsSpareGraph(Graph)) {
        return PH_E_SPARE_GRAPH;
    }

    //
    // Arguments valid, continue.  Calculate the size in bytes required for the
    // random data (based on the number of seeds used by the graph), then call
    // out to the RNG component to obtain the random bytes.
    //

    Context = Graph->Context;
    Table = Context->Table;
    NumberOfSeeds = Graph->NumberOfSeeds;
    SizeInBytes = NumberOfSeeds * sizeof(Graph->FirstSeed);
    ASSERT((SizeInBytes % 4) == 0);
    Rng = Graph->Rng;
    Result = Rng->Vtbl->GenerateRandomBytes(Rng,
                                            SizeInBytes,
                                            (PBYTE)&Graph->FirstSeed);

    if (FAILED(Result)) {
        return Result;
    }

    //
    // Successfully obtained the requested number of random bytes.  Apply any
    // seed mask counts and user seeds, if applicable.
    //

    Params = Context->Table->TableCreateParameters;

    if (!IsAndHashMaskRequired(Table->HashFunctionId)) {

        //
        // Hash functions that don't require an AND mask are required to use
        // seed 3's first byte as the final hash shift (in lieu of an extra
        // AND mask).
        //

        Graph->Seed3Bytes.Byte1 = (BYTE)Table->HashShift;
    }

    //
    // By default across all CPU and CUDA solving modes (Classic Pow2,
    // Bipartite Pow2, and FastRange; CUDA Chm02 seeds via GraphCuLoadNewSeeds
    // calling this routine), unless --DisableOddSeeds / --UseRawSeeds is set:
    //
    //   1. Force 32-bit multiplicative seeds to be odd so every multiplier is
    //      an invertible unit in (Z / 2^32 Z)* (bijective modulo 2^32,
    //      eliminating MSB key-pair collisions caused by 2^k factors).  In
    //      Classic (non-bipartite, non-FastRange) mode, key 0x80000000 is the
    //      unique non-zero fixed point of every odd 32-bit multiplier
    //      (0x80000000 * Odd == 0x80000000 mod 2^32); after applying user and
    //      weighted overrides, even-numbered normalized attempts therefore
    //      alternate one non-user-pinned multiplier (Seed2, or Seed1 if Seed2
    //      is user-pinned) to singly-even (2 * odd) on the single-multiply
    //      Classic hashes (MultiplyShiftRX, or MultiplyShiftR /
    //      Mulshrolate2RX when both legs share the same 5-bit shift/rotate
    //      count) whenever both multipliers remain odd, avoiding guaranteed
    //      odd-multiplier fixed-point self-loops whenever the shifted/rotated
    //      0x80000000 bit remains nonzero while preserving user overrides.
    //
    //   2. Normalize shift/rotate seed bytes into valid ranges:
    //      - Non-FastRange MultiplyShiftR clamps Byte1 and Byte2 into
    //        [0, HashShift] to prevent over-shifting high bits to zero.
    //      - FastRange MultiplyShiftR and all rotational / xorshift hashes
    //        (Mulshrolate2RX, Mulshrolate4RX, XorShiftMultiplyRX, and
    //        MultiplyXorShiftMultiplyRX) map zero 5-bit shift/rotate draws
    //        into [1, 31] using unused high/Byte4 RNG entropy so normalized
    //        attempts do not degenerate into unrotated legs or constant-zero
    //        x ^ (x >> 0) == 0 legs.
    //
    //   3. Bounded periodic raw fallback: after 64 attempts at the current
    //      table size, every 4th attempt (Attempt > 64 && (Attempt & 3) == 0)
    //      falls back to raw unfiltered RNG seed draws so corner-case keysets
    //      that require a zero rotation count or non-odd multiplier (such as
    //      eight high-nibble multiples of 2^28 on Classic Mulshrolate2RX at
    //      V = 16) remain solvable without stalling until table resize.
    //
    // Running pre-normalization prior to GraphApplyWeightedSeedMasks,
    // GraphApplyUserSeeds, and GraphApplySeedMasks guarantees explicit
    // --Seed3Byte*MaskCounts and --Seeds overrides are overlaid after
    // normalization while leaving any non-overridden bytes normalized.
    // Finally, clamping Seed3.Byte1 into [HashShift, 31] on non-FastRange
    // maskless RX hashes preserves valid prefix-constraining user shifts
    // (>= HashShift) while preventing out-of-bounds vertex writes
    // (< HashShift).
    //

    SeedAttempt = GetSeedAttempt(Table, Graph->Attempt);
    UseNormalizedSeeds = (
        !IsDisableOddSeeds(Table) &&
        IsGoodPerfectHashHashFunctionId(Table->HashFunctionId) &&
        !(SeedAttempt > 64ULL && (SeedAttempt & 3ULL) == 0ULL)
    );

    if (UseNormalizedSeeds != FALSE) {

        ULONG RawByte4;

        RawByte4 = (ULONG)Graph->Seed3Bytes.Byte4;

        Graph->Seeds[0] |= 1u;
        Graph->Seeds[1] |= 1u;
        if (NumberOfSeeds >= 4) {
            Graph->Seeds[3] |= 1u;
        }
        if (NumberOfSeeds >= 5) {
            Graph->Seeds[4] |= 1u;
        }

        if (Table->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId) {
            if (Table->State.UsingFastRange == FALSE) {
                if (Table->HashShift > 0 && Table->HashShift < 32) {
                    Graph->Seed3Bytes.Byte1 = (BYTE)(
                        Graph->Seed3Bytes.Byte1 % (Table->HashShift + 1u));
                    Graph->Seed3Bytes.Byte2 = (BYTE)(
                        Graph->Seed3Bytes.Byte2 % (Table->HashShift + 1u));
                }
            } else {
                if ((Graph->Seed3Bytes.Byte1 & 31u) == 0u) {
                    Graph->Seed3Bytes.Byte1 = (BYTE)(
                        1u + ((((ULONG)Graph->Seed3Bytes.Byte1 >> 5u) +
                               RawByte4) % 31u));
                }
                if ((Graph->Seed3Bytes.Byte2 & 31u) == 0u) {
                    Graph->Seed3Bytes.Byte2 = (BYTE)(
                        1u + ((((ULONG)Graph->Seed3Bytes.Byte2 >> 5u) +
                               (RawByte4 * 7u)) % 31u));
                }
            }
        } else if (Table->HashFunctionId !=
                   PerfectHashHashMultiplyShiftRXFunctionId) {
            if ((Graph->Seed3Bytes.Byte2 & 31u) == 0u) {
                Graph->Seed3Bytes.Byte2 = (BYTE)(
                    1u + ((((ULONG)Graph->Seed3Bytes.Byte2 >> 5u) +
                           RawByte4) % 31u));
            }
            if ((Graph->Seed3Bytes.Byte3 & 31u) == 0u) {
                Graph->Seed3Bytes.Byte3 = (BYTE)(
                    1u + ((((ULONG)Graph->Seed3Bytes.Byte3 >> 5u) +
                           (RawByte4 * 7u)) % 31u));
            }
        }
    }

    if (Params != NULL && Params->Flags.HasSeedMaskCounts != FALSE) {

        Result = GraphApplyWeightedSeedMasks(Graph,
                                             Context->Seed3Byte1MaskCounts);
        if (FAILED(Result)) {
            PH_ERROR(GraphApplyWeightedSeedMasks_Seed3Byte1, Result);
            goto End;
        }

        Result = GraphApplyWeightedSeedMasks(Graph,
                                             Context->Seed3Byte2MaskCounts);
        if (FAILED(Result)) {
            PH_ERROR(GraphApplyWeightedSeedMasks_Seed3Byte2, Result);
            goto End;
        }

        ASSERT(Result == S_OK || Result == S_FALSE);
        Result = S_OK;
    }

    //
    // Apply user seeds and seed masks if applicable.
    //

    if (Context->UserSeeds) {
        Result = GraphApplyUserSeeds(Graph);
        if (FAILED(Result)) {
            PH_ERROR(GraphApplyUserSeeds, Result);
            goto End;
        }
        Result = S_OK;
    }

    if (Context->SeedMasks) {
        Result = GraphApplySeedMasks(Graph);
        if (FAILED(Result)) {
            PH_ERROR(GraphApplySeedMasks, Result);
            goto End;
        }
        Result = S_OK;
    }

    if (!IsAndHashMaskRequired(Table->HashFunctionId) &&
        Table->State.UsingFastRange == FALSE &&
        (Graph->Seed3Bytes.Byte1 < (BYTE)Table->HashShift ||
         Graph->Seed3Bytes.Byte1 >= 32)) {
        Graph->Seed3Bytes.Byte1 = (BYTE)Table->HashShift;
    }

    if (UseNormalizedSeeds != FALSE &&
        Table->State.UsingBipartite == FALSE &&
        Table->State.UsingFastRange == FALSE &&
        (SeedAttempt & 1ULL) == 0ULL &&
        (Graph->Seeds[0] & 1u) != 0u &&
        (Graph->Seeds[1] & 1u) != 0u) {

        BOOLEAN SameLegShiftOrRotate;
        BOOLEAN UserPinnedSeed1;
        BOOLEAN UserPinnedSeed2;

        SameLegShiftOrRotate = (
            Table->HashFunctionId ==
                PerfectHashHashMultiplyShiftRXFunctionId ||
            (Table->HashFunctionId ==
                 PerfectHashHashMultiplyShiftRFunctionId &&
             (Graph->Seed3Bytes.Byte1 & 31u) ==
                 (Graph->Seed3Bytes.Byte2 & 31u)) ||
            (Table->HashFunctionId ==
                 PerfectHashHashMulshrolate2RXFunctionId &&
             (Graph->Seed3Bytes.Byte2 & 31u) ==
                 (Graph->Seed3Bytes.Byte3 & 31u))
        );

        if (SameLegShiftOrRotate != FALSE) {
            UserPinnedSeed1 = (
                Context->UserSeeds != NULL &&
                Context->UserSeeds->NumberOfValues >= 1 &&
                Context->UserSeeds->Values[0] != 0
            );
            UserPinnedSeed2 = (
                Context->UserSeeds != NULL &&
                Context->UserSeeds->NumberOfValues >= 2 &&
                Context->UserSeeds->Values[1] != 0
            );
            if (!UserPinnedSeed2) {
                Graph->Seeds[1] = (Graph->Seeds[1] | 2u) & ~1u;
            } else if (!UserPinnedSeed1) {
                Graph->Seeds[0] = (Graph->Seeds[0] | 2u) & ~1u;
            }
        }
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}


GRAPH_APPLY_USER_SEEDS GraphApplyUserSeeds;

_Use_decl_annotations_
HRESULT
GraphApplyUserSeeds(
    PGRAPH Graph
    )
/*++

Routine Description:

    Applies user-provided seeds to the graph, if applicable.

Arguments:

    Graph - Supplies a pointer to the graph instance to which the user seed
        data will be applied, if applicable.

Return Value:

    S_OK - User seeds were successfully applied.

    S_FALSE - No user seeds present.

    E_POINTER - Graph was NULL.

    PH_E_SPARE_GRAPH - Graph is indicated as the spare graph (and it's not a
        CUDA graph).

    PH_E_INVALID_USER_SEEDS_ELEMENT_SIZE - The individual value size indicated
        by the user seed value array is invalid (i.e. not sizeof(ULONG)).

--*/
{
    HRESULT Result = S_OK;
    ULONG Index;
    ULONG_BYTES Mask;
    ULONG_BYTES Value;
    ULONG_BYTES NewSeed;
    PULONG ValuePointer;
    PULONG Seed;
    PULONG Seeds;
    const LONG *Masks;
    PVALUE_ARRAY ValueArray;
    PPERFECT_HASH_CONTEXT Context;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }

    if (IsSpareGraph(Graph) && !IsCuGraph(Graph)) {
        return PH_E_SPARE_GRAPH;
    }

    Context = Graph->Context;
    ValueArray = Context->UserSeeds;

    if (!ValueArray) {

        //
        // No user seeds were provided (i.e. no --Seeds command line param).
        //

        return S_FALSE;
    }

    //
    // Ensure the value array size matches our graph seed size.
    //

    if (ValueArray->ValueSizeInBytes != sizeof(Graph->FirstSeed)) {
        return PH_E_INVALID_USER_SEEDS_ELEMENT_SIZE;
    }

    //
    // Validation complete.  The caller has provided valid seed data; loop
    // through it and apply any non-zero members at the relative offset.
    //

    Seeds = &Graph->FirstSeed;

    if (Context->SeedMasks) {
        Masks = &Context->SeedMasks->Mask1;
    } else {
        Masks = NULL;
    }

    for (Index = 0, ValuePointer = ValueArray->Values;
         Index < Graph->NumberOfSeeds && Index < ValueArray->NumberOfValues;
         Index++, ValuePointer++) {

        Seed = Seeds + Index;
        Value.AsULong = *ValuePointer;

        if (Masks) {

            Mask.AsULong = *Masks++;

            if (Mask.AsLong != -1 && Mask.AsLong != 0) {

                //
                // Valid mask bytes detected.  For each mask byte, if it's valid
                // (i.e. not 0 nor -1), *and* the corresponding seed byte is not
                // 0, copy that byte over.  This allows a user to only overwrite
                // a single byte of a seed being used for byte-level shifting.
                // e.g., --Seeds=0,0,4096 corresponds to a seed mask of 0x1000
                // for seed 3, which corresponds to a 0x10 value for the second
                // byte of seed 3, which is the only byte we want to override,
                // keeping the random bytes already present for all other bytes.
                //

                NewSeed.AsULong = *Seed;

#define MAYBE_COPY_BYTE(N)               \
    if ((Mask.Byte##N != 0xff) &&        \
        (Mask.Byte##N != 0x00) &&        \
        (Value.Byte##N != 0x00)) {       \
        NewSeed.Byte##N = Value.Byte##N; \
    }
                MAYBE_COPY_BYTE(1);
                MAYBE_COPY_BYTE(2);
                MAYBE_COPY_BYTE(3);
                MAYBE_COPY_BYTE(4);

                *Seed = NewSeed.AsULong;
                continue;
            }
        }

        //
        // If there are no masks for this particular seed position, just check
        // to see if the value provided is not zero, and copy it if so.
        //

        if (Value.AsULong != 0) {

            //
            // Non-zero seed value detected; overwrite the applicable seed
            // slot with the caller-provided value.
            //

            *Seed = Value.AsULong;
        }
    }

    return Result;
}


GRAPH_APPLY_SEED_MASKS GraphApplySeedMasks;

_Use_decl_annotations_
HRESULT
GraphApplySeedMasks(
    PGRAPH Graph
    )
/*++

Routine Description:

    Applies masks to seeds, if applicable.

Arguments:

    Graph - Supplies a pointer to the graph instance to which the seed masks
        will be applied, if applicable.

Return Value:

    S_OK - User seeds were successfully applied.

    S_FALSE - No seed masks present.

    E_POINTER - Graph was NULL.

    PH_E_SPARE_GRAPH - Graph is indicated as the spare graph.

--*/
{
    ULONG Index;
    LONG Mask;
    ULONG NewSeed;
    PULONG Seed;
    PULONG Seeds;
    const LONG *Masks;
    PCSEED_MASKS SeedMasks;
    PPERFECT_HASH_CONTEXT Context;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }

    if (IsSpareGraph(Graph)) {
        return PH_E_SPARE_GRAPH;
    }

    Context = Graph->Context;
    SeedMasks = Context->SeedMasks;

    if (!SeedMasks) {

        //
        // No seed masks are available for this hash routine.
        //

        return S_FALSE;
    }

    //
    // Validation complete.  Loop through the masks and apply those with a value
    // greater than zero to the seed at the corresponding offset.
    //

    Seeds = &Graph->FirstSeed;
    Masks = &Context->SeedMasks->Mask1;

    for (Index = 0; Index < Graph->NumberOfSeeds; Index++) {

        Mask = *Masks++;

        if (Mask != -1 && Mask != 0) {

            //
            // Valid mask found, apply it to the seed data at this slot.
            //

            Seed = Seeds + Index;
            NewSeed = *Seed & Mask;
            *Seed = NewSeed;
        }
    }

    return S_OK;
}

GRAPH_APPLY_WEIGHTED_SEED_MASKS GraphApplyWeightedSeedMasks;

_Use_decl_annotations_
HRESULT
GraphApplyWeightedSeedMasks(
    PGRAPH Graph,
    PCSEED_MASK_COUNTS SeedMaskCounts
    )
/*++

Routine Description:

    Generates seed data based on weighted mask counts.  The SeedMaskCounts
    parameter indicates the target seed number and byte number.  This routine
    generates a random float between the interval [0.0, 1.0), then bisects the
    array of cumulative weight counts, identifying an insertion point to the
    right.  The insertion point value is written to the target seed's byte.

Arguments:

    Graph - Supplies a pointer to the graph instance.

    SeedMaskCounts - Optionally supplies a pointer to a seed mask count struct.

Return Value:

    S_OK - Weighted seed mask successfully applied.

    S_FALSE - No seed mask counts present.

    E_POINTER - Graph was NULL.

    PH_E_SPARE_GRAPH - Graph is indicated as the spare graph.

--*/
{
    PRTL Rtl;
    PULONG Seed;
    PBYTE Byte;
    HRESULT Result;
    BYTE Low;
    BYTE High;
    BYTE Middle;
    ULONG Target;
    ULONG Cumulative;
    DOUBLE Random;
    DOUBLE TargetDouble;
    ULARGE_INTEGER Large;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Graph)) {
        return E_POINTER;
    }

    if (IsSpareGraph(Graph)) {
        return PH_E_SPARE_GRAPH;
    }

    if (!SeedMaskCounts) {

        //
        // No seed mask counts were provided.
        //

        return S_FALSE;
    }

    //
    // Validation complete.  Generate two 32-bit random ULONGs, then normalize
    // into a [0,1) interval.
    //

    Rtl = Graph->Rtl;
    Large.QuadPart = 0;
    Result = Rtl->Vtbl->GenerateRandomBytes(Rtl,
                                            sizeof(Large),
                                            (PBYTE)&Large);

    if (FAILED(Result)) {
        return Result;
    }

    //
    // Derived from:
    // http://www.math.sci.hiroshima-u.ac.jp/~m-mat/MT/MT2002/CODES/mt19937ar.c
    //

    Large.HighPart >>= 5;
    Large.LowPart >>= 6;

    Random = (
        ((DOUBLE)Large.HighPart * (DOUBLE)67108864.0 + (DOUBLE)Large.LowPart) *
        ((DOUBLE)1.0/(DOUBLE)9007199254740992.0)
    );
    TargetDouble = Random * (DOUBLE)SeedMaskCounts->Total;
    Target = (ULONG)TargetDouble;

    //
    // Bisect the cumulative counts to find an appropriate insertion point to
    // the right.
    //

    Low = 0;
    High = 32;

    while (Low < High) {

        Middle = (Low + High) / 2;

        Cumulative = SeedMaskCounts->Cumulative[Middle];

        if (Target < Cumulative) {

            //
            // Our random value is less than the current middle point of the
            // cumulative counts.  Adjust the high marker to be the current
            // middle.
            //

            High = Middle;

        } else {

            //
            // Our random value is greater than or equal to the current middle
            // point of the cumulative counts.  Adjust the low marker to middle
            // plus 1.
            //

            Low = Middle + 1;
        }
    }

    //
    // Low now represents the 0-based insertion point into the cumulative
    // counts array.  This can be used directly as the seed's byte value.
    // The seed number and byte number fields in the seed mask counts struct
    // are all 1-based, which is why we subtract 1 from each below (for the
    // 0-based array offsets).
    //

    Seed = &Graph->FirstSeed;
    Seed += (SeedMaskCounts->SeedNumber - 1);
    Byte = (PBYTE)Seed;
    Byte += (SeedMaskCounts->ByteNumber - 1);

    //
    // Write the byte value and return success.
    //

    *Byte = Low;

    return S_OK;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

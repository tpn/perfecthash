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
#ifdef PH_HAS_ARM64_NEON
#include <arm_neon.h>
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
GRAPH_REGISTER_SOLVED GraphRegisterSolvedNoBestCoverage;

GRAPH_CALCULATE_ASSIGNED_MEMORY_COVERAGE
    GraphCalculateAssigned16MemoryCoverage;

#ifdef PH_HAS_ARM64_NEON
static GRAPH_CALCULATE_ASSIGNED_MEMORY_COVERAGE
    GraphCalculateAssignedMemoryCoverage_NEON;
#endif

#if defined(_M_AMD64) || defined(_M_X64) || defined(__x86_64__)
GRAPH_CALCULATE_ASSIGNED_MEMORY_COVERAGE
    GraphCalculateAssignedMemoryCoverage_AVX2;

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

GRAPH_CALCULATE_MEMORY_COVERAGE_CACHE_LINE_COUNTS
    GraphCalculateMemoryCoverageCacheLineCounts;

GRAPH_CALCULATE_MEMORY_COVERAGE_CACHE_LINE_COUNTS
    GraphCalculateMemoryCoverage16CacheLineCounts;

//
// Forward decls of 16-bit hash/assigned impls.
//

GRAPH_ASSIGN GraphAssign16;
GRAPH_VERIFY GraphVerify16;
GRAPH_ADD_KEYS GraphAddKeys16;
GRAPH_HASH_KEYS GraphHashKeys16;
GRAPH_IS_ACYCLIC GraphIsAcyclic16;
GRAPH_ADD_KEYS GraphHashKeysThenAdd16;
GRAPH_REGISTER_SOLVED GraphRegisterSolved16;
GRAPH_REGISTER_SOLVED GraphRegisterSolved16NoBestCoverage;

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

    //
    // Load the items we need from the TLS context.
    //

    TlsContext = PerfectHashTlsEnsureContext();
    Table = TlsContext->Table;
    TableCreateFlags.AsULongLong = TlsContext->TableCreateFlags.AsULongLong;
    HashFunctionId = TlsContext->Table->HashFunctionId;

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
#define EventEnabledGraphFoundEqualBestEvent() (0)
#endif

static
HRESULT
GraphRegisterSolvedCore(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraphPointer,
    _In_ BOOLEAN Deferred
    );

static
HRESULT
GraphRegisterSolved16Core(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraphPointer,
    _In_ BOOLEAN Deferred
    );

static
BOOLEAN
GraphScoreEndpointCandidate(
    _Inout_ PGRAPH Graph,
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type
    );

static
HRESULT
GraphCaptureSolvedTime(
    _Inout_ PGRAPH Graph
    )
{
    SYSTEMTIME SystemTime;

    GetLocalTime(&SystemTime);
    if (!SystemTimeToFileTime(&SystemTime, &Graph->SolvedTime.AsFileTime)) {
        SYS_ERROR(SystemTimeToFileTime);
        return PH_E_SYSTEM_CALL_FAILED;
    }
    return S_OK;
}

static
VOID
GraphCalculateSolvedCoverage(
    _Inout_ PGRAPH Graph
    )
{
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED16_MEMORY_COVERAGE Coverage16;

    //
    // Calculate memory coverage information if applicable.
    //

    if (WantsAssignedMemoryCoverage(Graph)) {
        Graph->Flags.CoverageDirty = TRUE;
        Graph->Vtbl->CalculateAssignedMemoryCoverage(Graph);
    } else if (WantsAssignedMemoryCoverageForKeysSubset(Graph)) {
        Graph->Flags.CoverageDirty = TRUE;
        Graph->Vtbl->CalculateAssignedMemoryCoverageForKeysSubset(Graph);
    }

    if (!IsUsingAssigned16(Graph)) {
        Coverage = &Graph->AssignedMemoryCoverage;
        Coverage->MaxGraphTraversalDepth = Graph->MaximumTraversalDepth;
        Coverage->TotalGraphTraversals = Graph->TotalTraversals;
        Coverage->NumberOfEmptyVertices = Graph->NumberOfEmptyVertices;
        Coverage->NumberOfCollisionsDuringAssignment = Graph->Collisions;
    } else {
        Coverage16 = &Graph->Assigned16MemoryCoverage;
        Coverage16->MaxGraphTraversalDepth = Graph->MaximumTraversalDepth;
        Coverage16->TotalGraphTraversals = Graph->TotalTraversals;
        Coverage16->NumberOfEmptyVertices = Graph->NumberOfEmptyVertices;
        Coverage16->NumberOfCollisionsDuringAssignment = Graph->Collisions;
    }
}

FORCEINLINE
VOID
GraphStoreSolverValue(
    _Inout_ volatile LONGLONG *Slot,
    _In_ LONGLONG Value
    )
{
#ifdef PH_WINDOWS
    InterlockedExchange64(Slot, Value);
#else
    __atomic_store_n(Slot, Value, __ATOMIC_RELEASE);
#endif
}

FORCEINLINE
LONGLONG
GraphCountSolution(
    _In_ PGRAPH Graph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;

    GraphStoreSolverValue(
        (volatile LONGLONG *)&Context->MostRecentSolvedAttempt,
        (LONGLONG)Graph->Attempt
    );
    return InterlockedIncrement64(&Context->FinishedCount);
}

//
// The only mutable payload is a single atomic word.  Publish it before
// the geometry on the first win.  Subsequent stores can only improve the
// threshold, so comparing against an older word is conservative.  The
// coordinator drains workers before changing geometry or predicate.
//

FORCEINLINE
LONGLONG
GraphShadowGeometry(
    _In_ PGRAPH Graph
    )
{
    return (LONGLONG)(((ULONGLONG)Graph->NumberOfVertices << 32) |
                      Graph->NumberOfKeys);
}

FORCEINLINE
VOID
GraphCopyShadowBits(
    _Out_writes_bytes_all_(sizeof(DOUBLE)) PVOID Destination,
    _In_reads_bytes_(sizeof(DOUBLE)) const VOID *Source
    )
{
    //
    // CopyInline uses DWORD64 accesses.  On strict-aliasing compilers
    // use an inline byte copy to preserve the double representation.
    //

#if defined(_MSC_VER) && !defined(__clang__)
    CopyInline(Destination, Source, sizeof(DOUBLE));
#else
    memcpy(Destination, Source, sizeof(DOUBLE));
#endif
}

FORCEINLINE
BOOLEAN
GraphReachedSolutionLimit(
    _In_ PGRAPH Graph
    )
{
    return (GraphHasSolutionLimit(Graph->Context) &&
            Graph->SolutionNumber == Graph->Context->TargetNumberOfSolutions);
}

static
VOID
GraphPublishBestValue(
    _In_ PGRAPH Graph,
    _In_ ULONGLONG Value,
    _In_ DOUBLE ValueAsDouble
    )
{
    LONGLONG Bits;
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;
    if (Context->AlgorithmId != PerfectHashChm01AlgorithmId) {
        return;
    }

    if (DoesBestCoverageTypeUseDouble(Context->BestCoverageType)) {
        GraphCopyShadowBits(&Bits, &ValueAsDouble);
    } else {
        GraphCopyShadowBits(&Bits, &Value);
    }
    GraphStoreSolverValue(&Context->BestGraphShadowValueBits, Bits);
    GraphStoreSolverValue(&Context->BestGraphShadowGeometry,
                          GraphShadowGeometry(Graph));
}

static
_Success_(return != FALSE)
BOOLEAN
GraphReadBestValue(
    _In_ PGRAPH Graph,
    _Out_ PLONGLONG Bits
    )
{
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;
    if (Context->AlgorithmId != PerfectHashChm01AlgorithmId ||
        IsCuGraph(Graph) || StopSolving(Context) ||
        GraphReachedSolutionLimit(Graph) ||
        EventEnabledGraphFoundEvent() || !Graph->NumberOfVertices ||
        PhLoadSolverCounter(&Context->BestGraphShadowGeometry) !=
            GraphShadowGeometry(Graph)) {
        return FALSE;
    }

    *Bits = PhLoadSolverCounter(&Context->BestGraphShadowValueBits);
    return TRUE;
}

static
BOOLEAN
GraphIsStrictlyWorse(
    _In_ PGRAPH Graph
    )
/*++

Routine Description:

    Compare the best value against the candidate in predicate order.
    Equal slopes must reach the locked intercept and correlation tests.

--*/
{
    LONGLONG Bits;
    DOUBLE BestDouble;
    BOOLEAN UseDouble;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type;

    if (!GraphReadBestValue(Graph, &Bits)) {
        return FALSE;
    }

    Type = Graph->Context->BestCoverageType;
    UseDouble = DoesBestCoverageTypeUseDouble(Type);
    GraphCopyShadowBits(&BestDouble, &Bits);

#define CANDIDATE_FIELD(Name) (IsUsingAssigned16(Graph) ? \
    Graph->Assigned16MemoryCoverage.Name : Graph->AssignedMemoryCoverage.Name)

#define CHECK_STRICT_LOSER(Name, Comparison, Comparator)                    \
    case BestCoverageType##Comparison##Name##Id:                            \
        if (UseDouble) {                                                   \
            return (BestDouble Comparator (DOUBLE)CANDIDATE_FIELD(Name));  \
        }                                                                  \
        return ((ULONGLONG)Bits Comparator (ULONGLONG)CANDIDATE_FIELD(Name));

    switch (Type) {
        BEST_COVERAGE_TYPE_TABLE_ENTRY(CHECK_STRICT_LOSER)
        case BestCoverageTypeNullId:
        case BestCoverageTypeInvalidId:
        default:
            return FALSE;
    }

#undef CHECK_STRICT_LOSER
#undef CANDIDATE_FIELD
}

//
// Slots minimize line count, maximize concentration, then minimize page
// count, used lines and misses. Positive window means sort in the same
// order as their unsigned bit patterns. Page and miss ties need the
// locked line comparison because that secondary value can move either way.
//

static
BOOLEAN
GraphCheckShortlist(
    _In_ PGRAPH Graph,
    _In_ BOOLEAN Publish
    )
/*++

Routine Description:

    Before taking the winner lock, reject only candidates that cannot
    improve any slot. Under the lock store seeds, never worker pointers.

--*/
{
    ULONG Slot;
    ULONG Index;
    ULONG Used;
    DOUBLE Lines;
    DOUBLE Pages;
    ULONGLONG Value;
    ULONGLONG Previous;
    ULONGLONG Concentration;
    ULONGLONG Misses;
    LONGLONG Bits;
    BOOLEAN Better;
    BOOLEAN BreakTies;
    PBEST_GRAPH_SHORTLIST_ENTRY Entry;
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;
#define READ_METRIC(Name) (IsUsingAssigned16(Graph) ?      \
    Graph->Assigned16MemoryCoverage.Name : Graph->AssignedMemoryCoverage.Name)

    Lines = READ_METRIC(WindowedEndpointCacheLines);
    Pages = READ_METRIC(WindowedEndpointPages);
    Concentration = READ_METRIC(EndpointReadConcentration);
    Used = READ_METRIC(NumberOfEndpointUsedCacheLines);
    Misses = READ_METRIC(SimulatedDtlbMisses);
#undef READ_METRIC

    for (Slot = 0; Slot < Context->BestGraphShortlistCount; Slot++) {
        switch (Slot) {
            case 0:
                GraphCopyShadowBits(&Value, &Lines);
                break;
            case 1:
                Value = Concentration;
                break;
            case 2:
                GraphCopyShadowBits(&Value, &Pages);
                break;
            case 3:
                Value = Used;
                break;
            default:
                Value = Misses;
                break;
        }

        Bits = PhLoadSolverCounter(&Context->ShortlistThresholds[Slot]);
        Previous = (ULONGLONG)Bits;
        Better = Slot == 1 ? Value > Previous : Value < Previous;
        BreakTies = (Slot == 2 || Slot == 4) && Value == Previous;
        if (!Publish) {
            if (Better || BreakTies) {
                return TRUE;
            }
            continue;
        }

        Entry = &Context->Shortlist[Slot];
        if (Entry->Attempt && !Better &&
            !(BreakTies && Lines < Entry->WindowedEndpointCacheLines)) {
            continue;
        }
        Entry->Attempt = Graph->Attempt;
        Entry->SolutionNumber = Graph->SolutionNumber;
        if (Context->RngId == PerfectHashRngPhilox43210Id) {
            Entry->RngSeed = Graph->Rng->Seed;
            Entry->RngSubsequence = Graph->Rng->Subsequence;
            Entry->RngCurrentOffset = Graph->Rng->Philox43210.TotalCount;
        }
        Entry->WindowedEndpointCacheLines = Lines;
        Entry->WindowedEndpointPages = Pages;
        Entry->EndpointReadConcentration = Concentration;
        Entry->NumberOfEndpointUsedCacheLines = Used;
        Entry->SimulatedDtlbMisses = Misses;
        for (Index = 0; Index < Graph->NumberOfSeeds; Index++) {
            Entry->Seeds[Index] = Graph->Seeds[Index];
        }
        GraphStoreSolverValue(&Context->ShortlistThresholds[Slot],
                              (LONGLONG)Value);
    }

    return FALSE;
}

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


GRAPH_HASH_KEYS GraphHashKeys;

_Use_decl_annotations_
HRESULT
GraphHashKeys(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
/*++

Routine Description:

    This routine hashes all keys into vertices without adding the resulting
    vertices to the graph.  It is used by GraphHashKeysThenAdd().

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
    EDGE Edge;
    ULONG Mask;
    PEDGE Edges;
    HRESULT Result;
    VERTEX_PAIR Hash;
    PULONGLONG VertexPairs;
    PPERFECT_HASH_TABLE Table;

    //
    // Sanity check we can enumerate over the vertex pair elements via a
    // ULONGLONG pointer.
    //

    C_ASSERT(sizeof(*VertexPairs) == sizeof(Graph->VertexPairs));

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    ASSERT(!IsUsingAssigned16(Graph));

    //
    // Initialize aliases.
    //

    Result = S_OK;
    Table = Graph->Context->Table;
    Mask = Table->HashMask;
    Edges = (PEDGE)Keys;
    VertexPairs = (PULONGLONG)Graph->VertexPairs;

    //
    // Enumerate all keys in the input set and hash them into the vertex arrays.
    //

    START_GRAPH_COUNTER();

    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        Key = *Edges++;

        Hash.AsULongLong = PhChm01HashPair32(Table,
                                             Key,
                                             &Graph->FirstSeed,
                                             Mask);

        if (Hash.Vertex1 == Hash.Vertex2) {
            Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
            break;
        }

        *VertexPairs++ = Hash.AsULongLong;
    }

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

_Use_decl_annotations_
HRESULT
GraphVerify(
    PGRAPH Graph
    )
/*++

Routine Description:

    Verify a solved graph is working correctly using the new "Ex" hash routines.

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
    ULONG HashMask;
    ULONG IndexMask;
    PULONG Values = NULL;
    VERTEX Vertex1;
    VERTEX Vertex2;
    VERTEX PrevVertex1;
    VERTEX PrevVertex2;
    PVERTEX Assigned;
    PGRAPH_INFO Info;
    ULONG NumberOfKeys;
    ULONG NumberOfAssignments;
    ULONG Collisions = 0;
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
    HashMask = Table->HashMask;
    IndexMask = Table->IndexMask;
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

        Hash.QuadPart = PhChm01HashPair32(Table,
                                          Key,
                                          &Graph->FirstSeed,
                                          HashMask);

        ASSERT(Hash.QuadPart);
        ASSERT(Hash.HighPart != Hash.LowPart);

        //
        // Extract the individual vertices.
        //

        Vertex1 = Assigned[Hash.LowPart];
        Vertex2 = Assigned[Hash.HighPart];

        //
        // Calculate the index by adding the assigned values together.
        //

        Index = (ULONG)((Vertex1 + Vertex2) & IndexMask);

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

            PrevHash.QuadPart = PhChm01HashPair32(Table,
                                                  PreviousKey,
                                                  &Graph->FirstSeed,
                                                  HashMask);

            PrevVertex1 = Assigned[PrevHash.LowPart];
            PrevVertex2 = Assigned[PrevHash.HighPart];

            PrevIndex = (ULONG)((PrevVertex1 + PrevVertex2) & IndexMask);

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

VOID
VerifyMemoryCoverageInvariants(
    _In_ PGRAPH Graph,
    _In_ PASSIGNED_MEMORY_COVERAGE Coverage
    );

typedef struct _ENDPOINT_LOCALITY_SUMMARY {
    ULONG SameLargePageCount;
    ULONG SamePageCount;
    ULONG SameLineCount;
    ULONG EndpointUsedLines;
    ULONG EndpointEmptyLines;
    ULONG Padding;
    DOUBLE WindowedEndpointCacheLines;
    DOUBLE HardwareLocalityScore;
    DOUBLE WindowedEndpointPages;
    ULONGLONG EndpointReadConcentration;
    ULONGLONG SimulatedDtlbMisses;
} ENDPOINT_LOCALITY_SUMMARY;
typedef ENDPOINT_LOCALITY_SUMMARY *PENDPOINT_LOCALITY_SUMMARY;

typedef struct _ENDPOINT_SCRATCH_STATE {
    ULONG Epoch;
    ULONG ReuseSummary;
    DOUBLE StagedWindowMean;
    DOUBLE StagedWindowPages;
    ULONGLONG StagedMissesPlusOne;
} ENDPOINT_SCRATCH_STATE, *PENDPOINT_SCRATCH_STATE;

C_ASSERT(sizeof(ENDPOINT_SCRATCH_STATE) <= sizeof(YMMWORD));

FORCEINLINE
PENDPOINT_SCRATCH_STATE
GraphEndpointScratchState(
    _In_ PGRAPH Graph
    )
{
    SIZE_T Bytes;

    //
    // GraphLoadInfo allocates a private tail.  Standalone callers can
    // supply just the arrays, with no graph info or persistent state.
    //

    if (!IsGraphInfoLoaded(Graph) || !Graph->Info ||
        !Graph->EndpointLocalityScratch) {
        return NULL;
    }
    Bytes = (SIZE_T)Graph->Info->EndpointLocalityScratchSizeInBytes;
    if (!Bytes || Graph->EndpointLocalityScratchSizeInBytes <
                  Bytes + sizeof(YMMWORD)) {
        return NULL;
    }

    return (PENDPOINT_SCRATCH_STATE)((PBYTE)Graph->EndpointLocalityScratch +
                                     Bytes);
}

FORCEINLINE
BOOLEAN
ShouldCalculateEndpointLocalityCoverage(
    _In_ PGRAPH Graph
    )
/*++

Routine Description:

    Returns TRUE when FindBestMemoryCoverage mode is active and the selected
    --BestCoverageType predicate requires host-side endpoint-locality
    evaluation over Graph->VertexPairs.

Arguments:

    Graph - Supplies a pointer to the graph instance.

Return Value:

    TRUE if endpoint-locality metrics are required; FALSE otherwise.

--*/
{
    PENDPOINT_SCRATCH_STATE State;

    if (!Graph->Context || !FindBestMemoryCoverage(Graph->Context) ||
        !DoesBestCoverageTypeRequireHostVertexPairs(
            Graph->Context->BestCoverageType
        )) {
        return FALSE;
    }

    State = GraphEndpointScratchState(Graph);
    return (!State || !State->ReuseSummary);
}

FORCEINLINE
VOID
GetGraphEmittedEndpointLineGeometry(
    _In_ PGRAPH Graph,
    _In_ ULONG FallbackTotalLines,
    _In_ BOOLEAN UseAssigned16Pairs,
    _Out_ PULONG EmittedElementShiftOut,
    _Out_ PULONG TotalEndpointLinesOut
    )
/*++

Routine Description:

    Derives the emitted assignment element shift (ASSIGNED16_SHIFT vs
    ASSIGNED_SHIFT) and emitted 64-byte cache-line count for endpoint-locality
    evaluation and early-exit bounds, accounting for mixed-width FastRange
    solves (32,769..65,536 keys) that solve with 32-bit VertexPairs while
    emitting a 16-bit USHORT table.

Arguments:

    Graph - Supplies a pointer to the graph instance.

    FallbackTotalLines - Supplies the solver coverage struct's
        TotalNumberOfCacheLines.

    UseAssigned16Pairs - Supplies TRUE when the graph uses 16-bit Vertex16Pairs.

    EmittedElementShiftOut - Receives the emitted element byte shift.

    TotalEndpointLinesOut - Receives the total number of 64-byte cache lines in
        the emitted assignment table.

Return Value:

    None.

--*/
{
    BOOLEAN UsingEmittedAssigned16;
    ULONG EmittedElementShift;
    ULONG TotalEndpointLines;

    UsingEmittedAssigned16 = (
        UseAssigned16Pairs != FALSE ||
        (Graph->Context != NULL &&
         Graph->Context->Table != NULL &&
         Graph->Context->Table->State.UsingAssigned16 != FALSE)
    );
    EmittedElementShift = UsingEmittedAssigned16
        ? ASSIGNED16_SHIFT
        : ASSIGNED_SHIFT;
    TotalEndpointLines = (
        (UsingEmittedAssigned16 &&
         !UseAssigned16Pairs &&
         Graph->NumberOfVertices > 0)
            ? (ULONG)BYTES_TO_CACHE_LINES(
                  ((ULONGLONG)Graph->NumberOfVertices) << ASSIGNED16_SHIFT
              )
            : FallbackTotalLines
    );

    *EmittedElementShiftOut = EmittedElementShift;
    *TotalEndpointLinesOut = TotalEndpointLines;
}

FORCEINLINE
ULONG
GraphEndpointCount(
    _In_ PGRAPH Graph
    )
{
    return (Graph->Context && Graph->Context->KeysSubset ?
            Graph->Context->KeysSubset->NumberOfValues : Graph->NumberOfKeys);
}

FORCEINLINE
ULONG
GraphEndpointPageShift(
    _In_ PGRAPH Graph
    )
{
    if (Graph->Info && Graph->Info->EndpointPageShift) {
        return Graph->Info->EndpointPageShift;
    }
    return PAGE_SHIFT;
}

FORCEINLINE
ULONG
GraphDtlbEntries(
    _In_ PGRAPH Graph
    )
{
    ULONG Entries;

    Entries = Graph->Context->BestCoverageDtlbEntries;
    return (Entries >= MIN_BEST_COVERAGE_DTLB_ENTRIES &&
            Entries <= MAX_BEST_COVERAGE_DTLB_ENTRIES ?
            Entries : DEFAULT_BEST_COVERAGE_DTLB_ENTRIES);
}

FORCEINLINE
ULONG
GraphEndpointUnits(
    _In_ ULONG TotalLines,
    _In_ ULONG UnitShift
    )
{
    return 1u + ((TotalLines - 1u) >> (UnitShift - CACHE_LINE_SHIFT));
}

static
ULONG
GraphDisjointBankUnits(
    _In_ PGRAPH Graph,
    _In_ ULONG UnitsShift
    )
/*++

Routine Description:

    Return the first bank's line or page count if the banks are disjoint
    at this granularity. A line-aligned split can still share a page.

--*/
{
    ULONG Split;
    PPERFECT_HASH_TABLE Table;

    Table = Graph->Context ? Graph->Context->Table : NULL;
    if (!Table || !(Table->State.UsingBipartite ||
                    Table->State.UsingFastRange)) {
        return 0;
    }
    Split = (Table->State.UsingAsymmetricBipartite ?
             Graph->Bank1Vertices : (Graph->NumberOfVertices >> 1));
    if ((Split & ((1u << UnitsShift) - 1u)) != 0 ||
        Split >= Graph->NumberOfVertices) {
        return 0;
    }
    return Split >> UnitsShift;
}

static
ULONG
GraphMinimumEndpointUnits(
    _In_ PGRAPH Graph,
    _In_ ULONG Count,
    _In_ ULONG UnitsShift,
    _In_ ULONG FirstBankUnits
    )
{
    ULONG Minimum;
    ULONG Excluded;

    //
    // N distinct forest edges span at least N + 1 vertices. Exclude
    // repeated and foreign probes. At worst all exclusions fall in
    // this window. Standalone callers may have no resolved edges.
    //

    if (Graph->Context && Graph->Context->KeysSubset) {
        Excluded = GraphEndpointCount(Graph) - Graph->DistinctSubsetEdges;
        Count -= min(Count, Excluded);
    }
    Minimum = 1u + (Count >> UnitsShift);
    return FirstBankUnits ? max(2u, Minimum) : Minimum;
}

static
ULONGLONG
GraphMaximumEndpointUnits(
    _In_ PGRAPH Graph,
    _In_ ULONG Count,
    _In_ ULONG TotalUnits,
    _In_ ULONG FirstBankUnits
    )
{
    if (Graph->EndpointSubsetEdges) {
        Count = min(Count, Graph->MaximumDistinctProbes);
    }
    if (FirstBankUnits) {
        return (ULONGLONG)min(Count, FirstBankUnits) +
               min(Count, TotalUnits - FirstBankUnits);
    }
    return min(2ULL * Count, TotalUnits);
}

static
ULONGLONG
GraphMinimumConcentration(
    _In_ ULONGLONG Reads,
    _In_ ULONG Lines
    )
{
    ULONGLONG Quotient;

    //
    // Distribute integer hits as evenly as possible. The remainder
    // contributes (q + 1)^2 - q^2 extra for each of its lines.
    //

    Quotient = Reads / Lines;
    return Quotient * Quotient * Lines +
           (Reads % Lines) * (2 * Quotient + 1);
}

static
BOOLEAN
GraphBreaksWindowTies(
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type
    )
{
    return (Type == BestCoverageTypeLowestWindowedEndpointPagesId ||
            Type == BestCoverageTypeLowestSimulatedDtlbMissesId);
}

static
BOOLEAN
HasReachedOptimalEndpointCoverageBound(
    _In_ PGRAPH BestGraph,
    _In_ ULONG FallbackTotalLines,
    _In_ BOOLEAN UseAssigned16Pairs,
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType,
    _In_ ULONGLONG BestCoverageValue,
    _In_ DOUBLE BestCoverageValueAsDouble
    )
/*++

Routine Description:

    Determines whether BestCoverageValue or BestCoverageValueAsDouble has
    reached a tight proven optimum across all endpoint-locality coverage
    predicates (IDs 63..78), including constant one-line and two-line
    disjoint-bank tables, integer used/empty/same-line bounds, per-window
    [MinWindowLines, MaxWindowLines] bounds for WindowedEndpointCacheLines,
    and the zero-penalty ceiling for HighestHardwareLocalityScore.

Arguments:

    BestGraph - Supplies a pointer to the current winning graph instance.

    FallbackTotalLines - Supplies the solver coverage struct's
        TotalNumberOfCacheLines.

    UseAssigned16Pairs - Supplies TRUE when BestGraph uses 16-bit Vertex16Pairs.

    CoverageType - Supplies the active best coverage predicate ID.

    BestCoverageValue - Supplies the active best graph's integer predicate
        value.

    BestCoverageValueAsDouble - Supplies the active best graph's floating-point
        predicate value.

Return Value:

    TRUE if no candidate graph can improve upon the active best graph's
    endpoint-locality score; FALSE otherwise.

--*/
{
    ULONG NumberOfKeys;
    ULONG EmittedElementShift;
    ULONG TotalEndpointLines;
    ULONG LineShift;
    ULONG FirstBank;
    ULONG WindowSize;
    ULONG MinEndpointUsedLines;
    ULONGLONG MaxEndpointUsedLines;
    ULONG MinWindowLines;
    ULONGLONG MaxWindowLines;
    ULONGLONG MaxSameLineCount;
    DOUBLE MaxHardwareScore;

    if (!DoesBestCoverageTypeRequireHostVertexPairs(CoverageType)) {
        return FALSE;
    }

    GetGraphEmittedEndpointLineGeometry(
        BestGraph,
        FallbackTotalLines,
        UseAssigned16Pairs,
        &EmittedElementShift,
        &TotalEndpointLines
    );

    NumberOfKeys = GraphEndpointCount(BestGraph);
    LineShift = CACHE_LINE_SHIFT - EmittedElementShift;
    FirstBank = GraphDisjointBankUnits(BestGraph, LineShift);
    if (TotalEndpointLines <= 1u || !NumberOfKeys ||
        (TotalEndpointLines == 2u && FirstBank == 1u)) {
        return TRUE;
    }

    if (CoverageType == BestCoverageTypeHighestEndpointReadConcentrationId) {
        return BestCoverageValue >=
               (FirstBank ? 2ULL : 4ULL) * NumberOfKeys * NumberOfKeys;
    }
    if (CoverageType == BestCoverageTypeLowestEndpointReadConcentrationId) {
        ULONGLONG Minimum;

        Minimum = FirstBank ?
            GraphMinimumConcentration(NumberOfKeys, FirstBank) +
            GraphMinimumConcentration(NumberOfKeys,
                                       TotalEndpointLines - FirstBank) :
            GraphMinimumConcentration(2ULL * NumberOfKeys, TotalEndpointLines);
        return BestCoverageValue <= Minimum;
    }

    WindowSize = min(NumberOfKeys, PH_ENDPOINT_WINDOW_MAX_KEYS);
    MinWindowLines = GraphMinimumEndpointUnits(BestGraph,
                                               WindowSize,
                                               LineShift,
                                               FirstBank);
    if (CoverageType == BestCoverageTypeLowestWindowedEndpointPagesId ||
        CoverageType == BestCoverageTypeHighestWindowedEndpointPagesId ||
        CoverageType == BestCoverageTypeLowestSimulatedDtlbMissesId ||
        CoverageType == BestCoverageTypeHighestSimulatedDtlbMissesId) {
        ULONG PageShift;
        ULONG TotalPages;
        DOUBLE WindowMean;

        PageShift = GraphEndpointPageShift(BestGraph);
        TotalPages = GraphEndpointUnits(TotalEndpointLines, PageShift);
        PageShift -= EmittedElementShift;
        FirstBank = GraphDisjointBankUnits(BestGraph, PageShift);
        WindowMean = (UseAssigned16Pairs ?
            BestGraph->Assigned16MemoryCoverage.WindowedEndpointCacheLines :
            BestGraph->AssignedMemoryCoverage.WindowedEndpointCacheLines);

        if (CoverageType == BestCoverageTypeLowestWindowedEndpointPagesId) {
            return (WindowMean <= MinWindowLines &&
                    BestCoverageValueAsDouble <=
                        GraphMinimumEndpointUnits(BestGraph,
                                                  WindowSize,
                                                  PageShift,
                                                  FirstBank));
        }
        if (CoverageType == BestCoverageTypeHighestWindowedEndpointPagesId) {
            return BestCoverageValueAsDouble >=
                   (DOUBLE)GraphMaximumEndpointUnits(BestGraph,
                                                       WindowSize,
                                                       TotalPages,
                                                       FirstBank);
        }
        //
        // A small probe stream can fit even when the table does not.
        //

        if (GraphMaximumEndpointUnits(BestGraph,
                                      NumberOfKeys,
                                      TotalPages,
                                      FirstBank) <=
            GraphDtlbEntries(BestGraph)) {
            return TRUE;
        }
        if (CoverageType == BestCoverageTypeLowestSimulatedDtlbMissesId) {
            return (BestCoverageValue == 0 && WindowMean <= MinWindowLines);
        }
        return BestCoverageValue >= 2ULL * NumberOfKeys;
    }

    MinEndpointUsedLines = GraphMinimumEndpointUnits(BestGraph,
                                                     NumberOfKeys,
                                                     LineShift,
                                                     FirstBank);
    MaxEndpointUsedLines = GraphMaximumEndpointUnits(BestGraph,
                                                     NumberOfKeys,
                                                     TotalEndpointLines,
                                                     FirstBank);
    MaxSameLineCount = FirstBank ? 0 : NumberOfKeys;

    if (DoesBestCoverageTypeUseDouble(CoverageType)) {
        MaxWindowLines = GraphMaximumEndpointUnits(BestGraph,
                                                   WindowSize,
                                                   TotalEndpointLines,
                                                   FirstBank);

        if (CoverageType ==
            BestCoverageTypeLowestWindowedEndpointCacheLinesId) {
            return (BestCoverageValueAsDouble <= (DOUBLE)MinWindowLines);
        }

        if (CoverageType ==
            BestCoverageTypeHighestWindowedEndpointCacheLinesId) {
            return (BestCoverageValueAsDouble >= (DOUBLE)MaxWindowLines);
        }

        if (CoverageType == BestCoverageTypeHighestHardwareLocalityScoreId) {
            MaxHardwareScore = (
                (PH_ENDPOINT_SCORE_SAME_LINE_WEIGHT *
                 (DOUBLE)MaxSameLineCount) +
                (PH_ENDPOINT_SCORE_WINDOW_REUSE_WEIGHT *
                 ((DOUBLE)(2ULL * (ULONGLONG)WindowSize) -
                  (DOUBLE)MinWindowLines)) +
                (PH_ENDPOINT_SCORE_EMPTY_LINE_WEIGHT *
                 (DOUBLE)((ULONGLONG)TotalEndpointLines -
                          MinEndpointUsedLines))
            );
            return (BestCoverageValueAsDouble >= MaxHardwareScore);
        }

        return FALSE;
    }

    if (CoverageType ==
        BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId) {
        return (BestCoverageValue <= MinEndpointUsedLines);
    }

    if (CoverageType ==
        BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId) {
        return (
            TotalEndpointLines > 0 &&
            BestCoverageValue >= MaxEndpointUsedLines
        );
    }

    if (CoverageType ==
        BestCoverageTypeHighestNumberOfEndpointEmptyCacheLinesId) {
        return (
            BestCoverageValue >=
            ((ULONGLONG)TotalEndpointLines - MinEndpointUsedLines)
        );
    }

    if (CoverageType ==
        BestCoverageTypeLowestNumberOfEndpointEmptyCacheLinesId) {
        return (
            BestCoverageValue <=
            ((ULONGLONG)TotalEndpointLines - MaxEndpointUsedLines)
        );
    }

    if (CoverageType ==
        BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId)
    {
        return (BestCoverageValue >= MaxSameLineCount);
    }

    if (CoverageType ==
        BestCoverageTypeLowestNumberOfKeysWithVerticesMappingToSameCacheLineId)
    {
        return (BestCoverageValue == 0ULL);
    }

    return FALSE;
}

FORCEINLINE
USHORT
GraphNextLineEpoch(
    _Inout_ PULONG LastEpoch,
    _Inout_updates_(TotalLines) PUSHORT LineEpochs,
    _In_ ULONG TotalLines
    )
{
    if (*LastEpoch == 0 || *LastEpoch >= 0xffffu) {

        //
        // An odd line count places the stamps on a four-byte boundary.
        //

        memset(LineEpochs, 0, (SIZE_T)TotalLines * sizeof(USHORT));
        *LastEpoch = 0;
    }
    (*LastEpoch)++;
    return (USHORT)*LastEpoch;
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

static
VERTEX_PAIR
GraphHashEndpointProbe(
    _In_ PGRAPH Graph,
    _In_ BOOLEAN UseAssigned16Pairs,
    _In_ ULONG Index
    )
{
    ULONG Key;
    VERTEX_PAIR Pair;
    PPERFECT_HASH_TABLE Table;

    Table = Graph->Context->Table;
    Key = Graph->Context->KeysSubset->Values[Index];
    if (UseAssigned16Pairs) {
        VERTEX16_PAIR Pair16;

        Pair16.AsULong = PhChm01HashPair16(Table,
                                           Key,
                                           &Graph->FirstSeed,
                                           (USHORT)Table->HashMask);
        Pair.Vertex1 = Pair16.Vertex1;
        Pair.Vertex2 = Pair16.Vertex2;
    } else {
        Pair.AsULongLong = PhChm01HashPair32(Table,
                                              Key,
                                              &Graph->FirstSeed,
                                              Table->HashMask);
    }
    return Pair;
}

FORCEINLINE
VERTEX_PAIR
GraphEndpointLines(
    _In_ PGRAPH Graph,
    _In_ BOOLEAN UseAssigned16Pairs,
    _In_ ULONG Index,
    _In_ ULONG LineShift,
    _In_ ULONG TotalLines
    )
{
    ULONG EdgeIndex;
    VERTEX_PAIR Lines;

    EdgeIndex = Index;
    if (Graph->Context->KeysSubset) {
        if (!Graph->EndpointSubsetEdges ||
            Graph->EndpointSubsetEdges[Index] == Graph->NumberOfKeys) {
            Lines = GraphHashEndpointProbe(Graph, UseAssigned16Pairs, Index);
            goto Shift;
        }
        EdgeIndex = Graph->EndpointSubsetEdges[Index];
    }
    if (UseAssigned16Pairs) {
        VERTEX16_PAIR Pair;

        Pair = Graph->Vertex16Pairs[EdgeIndex];
        Lines.Vertex1 = Pair.Vertex1;
        Lines.Vertex2 = Pair.Vertex2;
    } else {
        Lines = Graph->VertexPairs[EdgeIndex];
    }

Shift:
    Lines.Vertex1 >>= LineShift;
    Lines.Vertex2 >>= LineShift;
    if (Lines.Vertex1 >= TotalLines || Lines.Vertex2 >= TotalLines) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    return Lines;
}

FORCEINLINE
ULONG
GraphStampEndpointLines(
    _Inout_ PUSHORT LineEpochs,
    _In_ USHORT Epoch,
    _In_ VERTEX_PAIR Lines
    )
{
    ULONG Count;

    Count = (LineEpochs[Lines.Vertex1] != Epoch);
    LineEpochs[Lines.Vertex1] = Epoch;
    Count += (LineEpochs[Lines.Vertex2] != Epoch);
    LineEpochs[Lines.Vertex2] = Epoch;
    return Count;
}

static
BOOLEAN
GraphCalculateWindowedUnits(
    _In_ PGRAPH Graph,
    _In_ BOOLEAN UseAssigned16Pairs,
    _In_ ULONG ElementShift,
    _In_ ULONG UnitShift,
    _In_ ULONG TotalLines,
    _Inout_ PUSHORT LineEpochs,
    _Inout_ PULONG LastEpoch,
    _In_ DOUBLE BestWindowMean,
    _Out_ PDOUBLE WindowMean
    )
/*++

Routine Description:

    Decode and validate each edge once.  Retain the previous window's
    line indices in a ring for the overlapping half and for the final
    window anchored at the last key.  Return FALSE only for a strict
    loser, including when pruning before the last window.

--*/
{
    ULONG EdgeIndex;
    ULONG NumberOfKeys;
    ULONG TotalUnits;
    ULONG WindowSize;
    ULONG WindowStep;
    ULONG WindowStart;
    ULONG WindowEnd;
    ULONG PreviousEnd;
    ULONG Remaining;
    ULONG WindowCount;
    ULONG WindowsCompleted;
    ULONG Distinct;
    ULONG Minimum;
    ULONG LineShift;
    USHORT Epoch;
    ULONGLONG Sum;
    ULONGLONG BestSum;
    VERTEX_PAIR Lines;
    VERTEX_PAIR Ring[PH_ENDPOINT_WINDOW_MAX_KEYS];

    C_ASSERT((PH_ENDPOINT_WINDOW_MAX_KEYS &
              (PH_ENDPOINT_WINDOW_MAX_KEYS - 1u)) == 0);

    //
    // PageEpochs use the prefix of LineEpochs. Share the epoch counter
    // and always clear the entire array on wrap, even in a page pass.
    //

    NumberOfKeys = GraphEndpointCount(Graph);
    TotalUnits = GraphEndpointUnits(TotalLines, UnitShift);
    LineShift = UnitShift - ElementShift;
    WindowSize = min(NumberOfKeys, PH_ENDPOINT_WINDOW_MAX_KEYS);
    WindowStep = max(1u, WindowSize >> 1);
    Remaining = NumberOfKeys - WindowSize;
    WindowCount = 1u + (Remaining / WindowStep) +
                  ((Remaining % WindowStep) != 0);
    Minimum = 0;
    BestSum = 0;
    if (BestWindowMean > 0.0) {

        //
        // At most 2^25 windows of at most 512 lines.  Multiplying the
        // published double mean by the same window count recovers the
        // integer sum with error far below half a line.
        //

        BestSum = (ULONGLONG)(BestWindowMean * (DOUBLE)WindowCount + 0.5);
        Minimum = GraphMinimumEndpointUnits(
            Graph,
            WindowSize,
            LineShift,
            GraphDisjointBankUnits(Graph, LineShift)
        );
    }

    Sum = 0;
    WindowStart = 0;
    PreviousEnd = 0;
    for (WindowsCompleted = 1; ; WindowsCompleted++) {
        Epoch = GraphNextLineEpoch(LastEpoch, LineEpochs, TotalLines);
        Distinct = 0;
        WindowEnd = WindowStart + WindowSize;

        for (EdgeIndex = WindowStart; EdgeIndex < PreviousEnd; EdgeIndex++) {
            Lines = Ring[EdgeIndex & (PH_ENDPOINT_WINDOW_MAX_KEYS - 1u)];
            Distinct += GraphStampEndpointLines(LineEpochs, Epoch, Lines);
        }
        for (EdgeIndex = PreviousEnd; EdgeIndex < WindowEnd; EdgeIndex++) {
            Lines = GraphEndpointLines(Graph,
                                       UseAssigned16Pairs,
                                       EdgeIndex,
                                       LineShift,
                                       TotalUnits);
            Ring[EdgeIndex & (PH_ENDPOINT_WINDOW_MAX_KEYS - 1u)] = Lines;
            Distinct += GraphStampEndpointLines(LineEpochs, Epoch, Lines);
        }

        Sum += Distinct;
        if (BestSum &&
            Sum + (ULONGLONG)(WindowCount - WindowsCompleted) * Minimum >
                BestSum &&
            !StopSolving(Graph->Context) && !EventEnabledGraphFoundEvent()) {
            return FALSE;
        }
        if (WindowEnd == NumberOfKeys) {
            break;
        }
        PreviousEnd = WindowEnd;
        WindowStart += min(WindowStep, NumberOfKeys - WindowEnd);
    }

    ASSERT(WindowsCompleted == WindowCount);
    *WindowMean = (DOUBLE)Sum / (DOUBLE)WindowCount;
    return TRUE;
}

//
// Circular MRU list. A page's slot is a hint validated by the tag,
// so evictions never need to invalidate the old page's slot. The
// entire list fits in 1536 bytes even at the maximum capacity.
//

typedef struct _ENDPOINT_DTLB {
    ULONG Tags[MAX_BEST_COVERAGE_DTLB_ENTRIES];
    BYTE Next[MAX_BEST_COVERAGE_DTLB_ENTRIES];
    BYTE Previous[MAX_BEST_COVERAGE_DTLB_ENTRIES];
    ULONG Used;
    ULONG Head;
} ENDPOINT_DTLB, *PENDPOINT_DTLB;

FORCEINLINE
ULONG
GraphTouchEndpointPage(
    _Inout_ PENDPOINT_DTLB Dtlb,
    _Inout_ PBYTE Slots,
    _In_ ULONG Capacity,
    _In_ ULONG Page
    )
{
    ULONG Slot;
    ULONG Next;
    ULONG Previous;
    ULONG Head;
    ULONG Tail;
    ULONG Miss;

    Head = Dtlb->Head;
    Slot = Slots[Page];
    Miss = (Slot >= Dtlb->Used || Dtlb->Tags[Slot] != Page);
    if (Miss) {
        if (Dtlb->Used == Capacity) {
            //
            // Promote the recycled tail by rotating the ring.
            //

            Slot = Dtlb->Previous[Head];
            Slots[Page] = (BYTE)Slot;
            Dtlb->Tags[Slot] = Page;
            Dtlb->Head = Slot;
            return 1;
        }

        Slot = Dtlb->Used++;
        Slots[Page] = (BYTE)Slot;
        Dtlb->Tags[Slot] = Page;
        if (!Slot) {
            Dtlb->Next[Slot] = 0;
            Dtlb->Previous[Slot] = 0;
            return 1;
        }
    } else {
        if (Slot == Head) {
            return 0;
        }
        Next = Dtlb->Next[Slot];
        Previous = Dtlb->Previous[Slot];
        Dtlb->Next[Previous] = (BYTE)Next;
        Dtlb->Previous[Next] = (BYTE)Previous;
    }

    Tail = Dtlb->Previous[Head];
    Dtlb->Next[Tail] = (BYTE)Slot;
    Dtlb->Previous[Slot] = (BYTE)Tail;
    Dtlb->Next[Slot] = (BYTE)Head;
    Dtlb->Previous[Head] = (BYTE)Slot;
    Dtlb->Head = Slot;
    return Miss;
}

static
BOOLEAN
GraphSimulateEndpointDtlb(
    _In_ PGRAPH Graph,
    _In_ BOOLEAN UseAssigned16Pairs,
    _In_ ULONG ElementShift,
    _In_ ULONG TotalLines,
    _Inout_ PBYTE Slots,
    _In_ ULONGLONG BestMisses,
    _Out_ PULONGLONG Misses
    )
{
    ULONG Pass;
    ULONG Index;
    ULONG Count;
    ULONG PageShift;
    ULONG TotalPages;
    ULONG Capacity;
    ULONGLONG MissCount = 0;
    ENDPOINT_DTLB Dtlb;
    VERTEX_PAIR Pages;

    PageShift = GraphEndpointPageShift(Graph);
    TotalPages = GraphEndpointUnits(TotalLines, PageShift);
    Capacity = GraphDtlbEntries(Graph);
    Count = GraphEndpointCount(Graph);
    if (TotalPages <= Capacity ||
        GraphMaximumEndpointUnits(
            Graph,
            Count,
            TotalPages,
            GraphDisjointBankUnits(Graph, PageShift - ElementShift)
        ) <= Capacity) {
        *Misses = 0;
        return TRUE;
    }

    //
    // Borrow one byte per page from the line counts before histogram
    // construction. No page-sized clear is needed between candidates.
    //

    Dtlb.Head = 0;
    Dtlb.Used = 0;
    for (Pass = 0; Pass < 2; Pass++) {
        MissCount = 0;
        for (Index = 0; Index < Count; Index++) {
            Pages = GraphEndpointLines(Graph,
                                       UseAssigned16Pairs,
                                       Index,
                                       PageShift - ElementShift,
                                       TotalPages);
            //
            // The model defines a stable first-then-second endpoint
            // stream independent of generated instruction order.
            //

            MissCount += GraphTouchEndpointPage(&Dtlb, Slots, Capacity,
                                                Pages.Vertex1);
            MissCount += GraphTouchEndpointPage(&Dtlb, Slots, Capacity,
                                                Pages.Vertex2);
            if (Pass && MissCount > BestMisses &&
                !StopSolving(Graph->Context) &&
                !EventEnabledGraphFoundEvent()) {
                return FALSE;
            }
        }
    }

    *Misses = MissCount;
    return TRUE;
}

//
// Window numbers are zero based. For each endpoint, the windows that
// contain its key form a contiguous interval [First, Limit). The stamp
// records the exclusive upper bound of the last interval for that unit.
// Count only the suffix not covered by the previous occurrence. This
// includes the extra, end-anchored window on a partial final stride.
//

FORCEINLINE
ULONG
GraphCountNewWindows(
    _Inout_ PULONG Stamp,
    _In_ ULONG First,
    _In_ ULONG Limit
    )
{
    ULONG Count;

    Count = Limit - max(First, *Stamp);
    *Stamp = Limit;
    return Count;
}

static
VOID
GraphScoreShortlistWindows(
    _In_ PGRAPH Graph,
    _In_ BOOLEAN Use16,
    _In_ ULONG ElementShift,
    _In_ ULONG TotalLines,
    _Inout_ PULONG Hits,
    _Out_ PENDPOINT_LOCALITY_SUMMARY Summary
    )
/*++

Routine Description:

    Decode each pair once for both windows and the exact read histogram.
    The table may emit narrower elements than the solver uses.

--*/
{
    ULONG Index;
    ULONG First;
    ULONG Limit;
    ULONG Count;
    ULONG Size;
    ULONG Step;
    ULONG Tail;
    ULONG Last;
    ULONG Shift;
    ULONG PageShift;
    ULONG TotalPages;
    ULONG Line1;
    ULONG Line2;
    ULONG Page1;
    ULONG Page2;
    PULONG Lines;
    PULONG Pages;
    VERTEX_PAIR Pair;
    ULONGLONG LineSum = 0;
    ULONGLONG PageSum = 0;

    Count = GraphEndpointCount(Graph);

    //
    // A short input has only one window. Otherwise the stride is fixed,
    // so neither endpoint requires integer division in the hot loop.
    //

    Size = min(Count, PH_ENDPOINT_WINDOW_MAX_KEYS);
    Step = PH_ENDPOINT_WINDOW_MAX_KEYS >> 1;
    Tail = Count - Size;
    Last = Tail / Step + ((Tail % Step) != 0);
    Shift = CACHE_LINE_SHIFT - ElementShift;
    PageShift = GraphEndpointPageShift(Graph) - CACHE_LINE_SHIFT;
    TotalPages = GraphEndpointUnits(TotalLines, GraphEndpointPageShift(Graph));
    Lines = (PULONG)((PBYTE)Graph->EndpointLocalityScratch +
                     GetEndpointLocalityScratchSizeInBytes(TotalLines));
    Pages = Lines + TotalLines;
    ZeroInline(Lines, ((SIZE_T)TotalLines + TotalPages) * sizeof(ULONG));

    Summary->SameLineCount = 0;
    Summary->SamePageCount = 0;
    Summary->SameLargePageCount = 0;

    for (Index = 0; Index < Count; Index++) {
        First = Index < Size ? 0 : 1 + (Index - Size) / Step;
        Limit = 1 + (Index < Tail ? Index / Step : Last);
        Pair = GraphEndpointLines(Graph, Use16, Index, Shift, TotalLines);
        Line1 = Pair.Vertex1;
        Line2 = Pair.Vertex2;
        Page1 = Line1 >> PageShift;
        Page2 = Line2 >> PageShift;

        Hits[Line1]++;
        Hits[Line2]++;
        LineSum += GraphCountNewWindows(&Lines[Line1], First, Limit);
        LineSum += GraphCountNewWindows(&Lines[Line2], First, Limit);
        PageSum += GraphCountNewWindows(&Pages[Page1], First, Limit);
        PageSum += GraphCountNewWindows(&Pages[Page2], First, Limit);

        Summary->SameLineCount += (Line1 == Line2);
        Summary->SamePageCount += (
            (Line1 >> (PAGE_SHIFT - CACHE_LINE_SHIFT)) ==
            (Line2 >> (PAGE_SHIFT - CACHE_LINE_SHIFT))
        );
        Summary->SameLargePageCount += (
            (Line1 >> (LARGE_PAGE_SHIFT - CACHE_LINE_SHIFT)) ==
            (Line2 >> (LARGE_PAGE_SHIFT - CACHE_LINE_SHIFT))
        );
    }

    Summary->WindowedEndpointCacheLines = (DOUBLE)LineSum / (Last + 1);
    Summary->WindowedEndpointPages = (DOUBLE)PageSum / (Last + 1);
}

static
BOOLEAN
GraphCalculateEndpointLocalityCoverageCore(
    _In_ PGRAPH Graph,
    _In_ ULONG FallbackTotalLines,
    _In_ BOOLEAN UseAssigned16Pairs,
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Predicate,
    _Out_ PENDPOINT_LOCALITY_SUMMARY Summary
    )
/*++

Routine Description:

    Evaluates hardware-true cache-line locality metrics directly over the
    solved graph's endpoint pairs (Graph->VertexPairs or Graph->Vertex16Pairs),
    completely independent of Assigned[] values, tree root selection, or
    bipartite +t/-t color shifts.

Arguments:

    Graph - Supplies a pointer to the solved graph instance.

    FallbackTotalLines - Supplies the solver coverage struct's
        TotalNumberOfCacheLines.

    UseAssigned16Pairs - Supplies TRUE to decode 16-bit Vertex16Pairs, or FALSE
        to decode 32-bit VertexPairs.

    Predicate - Supplies the single candidate predicate or Null for full
        coverage of a materialized graph.

    Summary - Receives the requested endpoint-locality metrics.

Return Value:

    FALSE if the partial window sum proves the candidate strictly worse.

--*/
{
    ULONG EdgeIndex;
    ULONG LineIndex;
    ULONG LineIndex1;
    ULONG LineIndex2;
    ULONG PageIndex1;
    ULONG PageIndex2;
    ULONG LargePageIndex1;
    ULONG LargePageIndex2;
    ULONG SetIndex;
    ULONG NumberOfKeys;
    ULONG TotalLines;
    ULONG ElementShift;
    ULONG SameLineCount;
    ULONG SamePageCount;
    ULONG SameLargePageCount;
    ULONG EndpointUsedLines;
    ULONG ActiveL2Sets;
    ULONG BaseLinesPerSet;
    ULONG ExtraLineSets;
    ULONG LinesInSet;
    ULONG WindowSize;
    ULONG LineShift;
    ULONG LocalEpoch;
    BOOLEAN Tune;
    PULONG LastEpoch;
    PENDPOINT_SCRATCH_STATE State;
    LONGLONG Bits;
    DOUBLE BestWindowMean;
    VERTEX_PAIR Lines;
    USHORT Epoch;
    ULONGLONG BestMisses;
    ULONGLONG Concentration;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type;
    ULONGLONG RequiredScratchBytes;
    DOUBLE TotalAccesses;
    DOUBLE InvTotalLines;
    DOUBLE ExpectedSetAccesses;
    DOUBLE Diff;
    DOUBLE ChiSquare;
    DOUBLE WindowMeanLines;
    DOUBLE ReuseWindow;
    DOUBLE EmptyLines;
    DOUBLE ImbalancePenalty;
    PULONG L2SetAccessCounts;
    PULONG LineHitCounts;
    PUSHORT LineEpochs;

    NumberOfKeys = GraphEndpointCount(Graph);
    Type = Predicate ? Predicate : Graph->Context->BestCoverageType;
    Tune = !Predicate && Graph->Context->BestGraphShortlistCount;
    Summary->WindowedEndpointPages = 0.0;
    Summary->SimulatedDtlbMisses = 0;

    GetGraphEmittedEndpointLineGeometry(
        Graph,
        FallbackTotalLines,
        UseAssigned16Pairs,
        &ElementShift,
        &TotalLines
    );

    if (NumberOfKeys == 0 || TotalLines == 0) {
        ZeroInline(Summary, sizeof(*Summary));
        return TRUE;
    }

    if (!Graph->VertexPairs) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    LineShift = CACHE_LINE_SHIFT - ElementShift;
    if (Predicate ==
        BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId ||
        Predicate ==
        BestCoverageTypeLowestNumberOfKeysWithVerticesMappingToSameCacheLineId) {

        SameLineCount = 0;
        for (EdgeIndex = 0; EdgeIndex < NumberOfKeys; EdgeIndex++) {
            Lines = GraphEndpointLines(Graph,
                                       UseAssigned16Pairs,
                                       EdgeIndex,
                                       LineShift,
                                       TotalLines);
            SameLineCount += (Lines.Vertex1 == Lines.Vertex2);
        }
        Summary->SameLineCount = SameLineCount;
        return TRUE;
    }

    RequiredScratchBytes = GetEndpointLocalityScratchSizeInBytes(TotalLines);
    State = GraphEndpointScratchState(Graph);
    if (!Graph->EndpointLocalityScratch ||
        Graph->EndpointLocalityScratchSizeInBytes < RequiredScratchBytes ||
        (State && Graph->Info->EndpointLocalityScratchSizeInBytes <
                  RequiredScratchBytes)) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    LocalEpoch = 0;
    LastEpoch = (State ? &State->Epoch : &LocalEpoch);
    L2SetAccessCounts = (PULONG)Graph->EndpointLocalityScratch;
    LineHitCounts = L2SetAccessCounts + PH_ENDPOINT_L2_NUM_SETS;
    LineEpochs = (PUSHORT)(LineHitCounts + TotalLines);

    if (Predicate == BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId ||
        Predicate == BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId ||
        Predicate == BestCoverageTypeLowestNumberOfEndpointEmptyCacheLinesId ||
        Predicate == BestCoverageTypeHighestNumberOfEndpointEmptyCacheLinesId) {

        Epoch = GraphNextLineEpoch(LastEpoch, LineEpochs, TotalLines);
        EndpointUsedLines = 0;
        for (EdgeIndex = 0; EdgeIndex < NumberOfKeys; EdgeIndex++) {
            Lines = GraphEndpointLines(Graph,
                                       UseAssigned16Pairs,
                                       EdgeIndex,
                                       LineShift,
                                       TotalLines);
            EndpointUsedLines += GraphStampEndpointLines(LineEpochs,
                                                        Epoch,
                                                        Lines);
        }
        Summary->EndpointUsedLines = EndpointUsedLines;
        Summary->EndpointEmptyLines = TotalLines - EndpointUsedLines;
        return TRUE;
    }

    if (Predicate == BestCoverageTypeLowestEndpointReadConcentrationId ||
        Predicate == BestCoverageTypeHighestEndpointReadConcentrationId) {

        //
        // Each access increments the sum of squares by 2 * old + 1.
        // Count both reads even when the two addresses share a line.
        //

        ZeroInline(LineHitCounts, (SIZE_T)TotalLines * sizeof(ULONG));
        Concentration = 0;
        for (EdgeIndex = 0; EdgeIndex < NumberOfKeys; EdgeIndex++) {
            Lines = GraphEndpointLines(Graph,
                                       UseAssigned16Pairs,
                                       EdgeIndex,
                                       LineShift,
                                       TotalLines);
            Concentration += 2ULL * LineHitCounts[Lines.Vertex1]++ + 1;
            Concentration += 2ULL * LineHitCounts[Lines.Vertex2]++ + 1;
        }
        Summary->EndpointReadConcentration = Concentration;
        return TRUE;
    }

    if (State && State->StagedWindowPages > 0.0) {
        Summary->WindowedEndpointPages = State->StagedWindowPages;
    } else if (!Tune &&
               (Type == BestCoverageTypeLowestWindowedEndpointPagesId ||
                Type == BestCoverageTypeHighestWindowedEndpointPagesId)) {
        BestWindowMean = 0.0;
        if (Predicate == BestCoverageTypeLowestWindowedEndpointPagesId &&
            GraphReadBestValue(Graph, &Bits)) {
            GraphCopyShadowBits(&BestWindowMean, &Bits);
        }
        if (!GraphCalculateWindowedUnits(Graph,
                                         UseAssigned16Pairs,
                                         ElementShift,
                                         GraphEndpointPageShift(Graph),
                                         TotalLines,
                                         LineEpochs,
                                         LastEpoch,
                                         BestWindowMean,
                                         &Summary->WindowedEndpointPages)) {
            return FALSE;
        }
        if (Predicate == BestCoverageTypeHighestWindowedEndpointPagesId) {
            return TRUE;
        }
    }

    if (State && State->StagedMissesPlusOne) {
        Summary->SimulatedDtlbMisses = State->StagedMissesPlusOne - 1;
    } else if ((Tune && Graph->Context->BestGraphShortlistCount ==
                        MAX_BEST_GRAPH_SHORTLIST) ||
               Type == BestCoverageTypeLowestSimulatedDtlbMissesId ||
               Type == BestCoverageTypeHighestSimulatedDtlbMissesId) {
        BestMisses = ~0ULL;
        if (Predicate == BestCoverageTypeLowestSimulatedDtlbMissesId &&
            GraphReadBestValue(Graph, &Bits)) {
            BestMisses = (ULONGLONG)Bits;
        }
        if (!GraphSimulateEndpointDtlb(Graph,
                                       UseAssigned16Pairs,
                                       ElementShift,
                                       TotalLines,
                                       (PBYTE)LineHitCounts,
                                       BestMisses,
                                       &Summary->SimulatedDtlbMisses)) {
            return FALSE;
        }
        if (Predicate == BestCoverageTypeHighestSimulatedDtlbMissesId) {
            return TRUE;
        }
    }

    if (Predicate == BestCoverageTypeLowestWindowedEndpointCacheLinesId ||
        Predicate == BestCoverageTypeHighestWindowedEndpointCacheLinesId ||
        GraphBreaksWindowTies(Predicate)) {
        BestWindowMean = 0.0;
        if (Predicate == BestCoverageTypeLowestWindowedEndpointCacheLinesId &&
            GraphReadBestValue(Graph, &Bits)) {
            GraphCopyShadowBits(&BestWindowMean, &Bits);
        }
        return GraphCalculateWindowedUnits(
            Graph,
            UseAssigned16Pairs,
            ElementShift,
            CACHE_LINE_SHIFT,
            TotalLines,
            LineEpochs,
            LastEpoch,
            BestWindowMean,
            &Summary->WindowedEndpointCacheLines
        );
    }

    //
    // Hardware score and winner summaries need both passes.  Leave the
    // stamps intact even when refreshing the hit and L2 set counts.
    //

    ZeroInline(L2SetAccessCounts,
               (PH_ENDPOINT_L2_NUM_SETS + (SIZE_T)TotalLines) * sizeof(ULONG));

    if (Tune) {
        GraphScoreShortlistWindows(Graph, UseAssigned16Pairs, ElementShift,
                                   TotalLines, LineHitCounts, Summary);
        SameLineCount = Summary->SameLineCount;
        SamePageCount = Summary->SamePageCount;
        SameLargePageCount = Summary->SameLargePageCount;
        goto HistogramReady;
    }

    SameLineCount = 0;
    SamePageCount = 0;
    SameLargePageCount = 0;

    for (EdgeIndex = 0; EdgeIndex < NumberOfKeys; EdgeIndex++) {
        Lines = GraphEndpointLines(Graph,
                                   UseAssigned16Pairs,
                                   EdgeIndex,
                                   LineShift,
                                   TotalLines);
        LineIndex1 = Lines.Vertex1;
        LineIndex2 = Lines.Vertex2;
        LineHitCounts[LineIndex1]++;
        LineHitCounts[LineIndex2]++;

        PageIndex1 = LineIndex1 >> (PAGE_SHIFT - CACHE_LINE_SHIFT);
        PageIndex2 = LineIndex2 >> (PAGE_SHIFT - CACHE_LINE_SHIFT);
        LargePageIndex1 = LineIndex1 >> (LARGE_PAGE_SHIFT - CACHE_LINE_SHIFT);
        LargePageIndex2 = LineIndex2 >> (LARGE_PAGE_SHIFT - CACHE_LINE_SHIFT);

        if (LargePageIndex1 == LargePageIndex2) {
            SameLargePageCount++;
            if (PageIndex1 == PageIndex2) {
                SamePageCount++;
                if (LineIndex1 == LineIndex2) {
                    SameLineCount++;
                }
            }
        }
    }

HistogramReady:
    Concentration = 0;
    EndpointUsedLines = 0;
    for (LineIndex = 0; LineIndex < TotalLines; LineIndex++) {
        if (LineHitCounts[LineIndex] > 0) {
            EndpointUsedLines++;
            Concentration += (ULONGLONG)LineHitCounts[LineIndex] *
                             LineHitCounts[LineIndex];
            L2SetAccessCounts[LineIndex & (PH_ENDPOINT_L2_NUM_SETS - 1u)] +=
                LineHitCounts[LineIndex];
        }
    }

    ActiveL2Sets = (TotalLines < PH_ENDPOINT_L2_NUM_SETS)
        ? TotalLines
        : PH_ENDPOINT_L2_NUM_SETS;
    BaseLinesPerSet = TotalLines / PH_ENDPOINT_L2_NUM_SETS;
    ExtraLineSets = TotalLines % PH_ENDPOINT_L2_NUM_SETS;
    TotalAccesses = (DOUBLE)(2ULL * (ULONGLONG)NumberOfKeys);
    InvTotalLines = 1.0 / (DOUBLE)TotalLines;
    ChiSquare = 0.0;
    if (TotalAccesses > 0.0 && ActiveL2Sets > 0) {
        for (SetIndex = 0; SetIndex < ActiveL2Sets; SetIndex++) {
            LinesInSet = BaseLinesPerSet +
                         ((SetIndex < ExtraLineSets) ? 1u : 0u);
            ExpectedSetAccesses = (
                TotalAccesses * (DOUBLE)LinesInSet * InvTotalLines
            );
            Diff = (DOUBLE)L2SetAccessCounts[SetIndex] - ExpectedSetAccesses;
            ChiSquare += (Diff * Diff) / ExpectedSetAccesses;
        }
        ChiSquare /= (DOUBLE)ActiveL2Sets;
    }

    WindowSize = (NumberOfKeys < PH_ENDPOINT_WINDOW_MAX_KEYS)
        ? NumberOfKeys
        : PH_ENDPOINT_WINDOW_MAX_KEYS;
    if (Tune) {
        WindowMeanLines = Summary->WindowedEndpointCacheLines;
    } else if (State && State->StagedWindowMean > 0.0) {
        WindowMeanLines = State->StagedWindowMean;
    } else {
        GraphCalculateWindowedUnits(Graph,
                                    UseAssigned16Pairs,
                                    ElementShift,
                                    CACHE_LINE_SHIFT,
                                    TotalLines,
                                    LineEpochs,
                                    LastEpoch,
                                    0.0,
                                    &WindowMeanLines);
    }

    ReuseWindow = (DOUBLE)(2u * WindowSize) - WindowMeanLines;
    EmptyLines = (DOUBLE)(TotalLines - EndpointUsedLines);
    ImbalancePenalty = (ChiSquare > PH_ENDPOINT_L2_CHISQ_THRESHOLD)
        ? (PH_ENDPOINT_L2_CHISQ_PENALTY_WEIGHT *
           (ChiSquare - PH_ENDPOINT_L2_CHISQ_THRESHOLD))
        : 0.0;

    Summary->EndpointReadConcentration = Concentration;
    Summary->SameLargePageCount = SameLargePageCount;
    Summary->SamePageCount = SamePageCount;
    Summary->SameLineCount = SameLineCount;
    Summary->EndpointUsedLines = EndpointUsedLines;
    Summary->EndpointEmptyLines = TotalLines - EndpointUsedLines;
    Summary->WindowedEndpointCacheLines = WindowMeanLines;
    Summary->HardwareLocalityScore = (
        (PH_ENDPOINT_SCORE_SAME_LINE_WEIGHT * (DOUBLE)SameLineCount) +
        (PH_ENDPOINT_SCORE_WINDOW_REUSE_WEIGHT * ReuseWindow) +
        (PH_ENDPOINT_SCORE_EMPTY_LINE_WEIGHT * EmptyLines) -
        ImbalancePenalty
    );
    return TRUE;
}

static
BOOLEAN
GraphScoreEndpointCandidate(
    _Inout_ PGRAPH Graph,
    _In_ PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type
    )
/*++

Routine Description:

    Stage the selected field without dirtying the histograms.  Hardware
    scoring already computes the full line summary, so retain it for
    the assignment pass if this candidate wins.

--*/
{
    ULONG TotalLines;
    BOOLEAN Use16;
    ENDPOINT_LOCALITY_SUMMARY Summary;

    Use16 = IsUsingAssigned16(Graph);
    TotalLines = (Use16 ?
                  Graph->Assigned16MemoryCoverage.TotalNumberOfCacheLines :
                  Graph->AssignedMemoryCoverage.TotalNumberOfCacheLines);

    if (!GraphCalculateEndpointLocalityCoverageCore(Graph,
                                                    TotalLines,
                                                    Use16,
                                                    Type,
                                                    &Summary)) {
        return FALSE;
    }

#define SET_FIELD(Name, Value)                              \
    if (Use16) {                                            \
        Graph->Assigned16MemoryCoverage.Name = (Value);      \
    } else {                                                \
        Graph->AssignedMemoryCoverage.Name = (Value);        \
    }

    switch ((ULONG)Type) {
        case BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId:
        case BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId:
            SET_FIELD(NumberOfEndpointUsedCacheLines,
                      Summary.EndpointUsedLines);
            break;
        case BestCoverageTypeLowestNumberOfEndpointEmptyCacheLinesId:
        case BestCoverageTypeHighestNumberOfEndpointEmptyCacheLinesId:
            SET_FIELD(NumberOfEndpointEmptyCacheLines,
                      Summary.EndpointEmptyLines);
            break;
        case BestCoverageTypeHighestEndpointReadConcentrationId:
        case BestCoverageTypeLowestEndpointReadConcentrationId:
            SET_FIELD(EndpointReadConcentration,
                      Summary.EndpointReadConcentration);
            break;
        case BestCoverageTypeLowestWindowedEndpointPagesId:
        case BestCoverageTypeHighestWindowedEndpointPagesId:
            SET_FIELD(WindowedEndpointPages, Summary.WindowedEndpointPages);
            if (GraphBreaksWindowTies(Type)) {
                SET_FIELD(WindowedEndpointCacheLines,
                          Summary.WindowedEndpointCacheLines);
            }
            break;
        case BestCoverageTypeLowestSimulatedDtlbMissesId:
        case BestCoverageTypeHighestSimulatedDtlbMissesId:
            SET_FIELD(SimulatedDtlbMisses, Summary.SimulatedDtlbMisses);
            if (GraphBreaksWindowTies(Type)) {
                SET_FIELD(WindowedEndpointCacheLines,
                          Summary.WindowedEndpointCacheLines);
            }
            break;
        case BestCoverageTypeLowestWindowedEndpointCacheLinesId:
        case BestCoverageTypeHighestWindowedEndpointCacheLinesId:
            SET_FIELD(WindowedEndpointCacheLines,
                      Summary.WindowedEndpointCacheLines);
            break;
        case BestCoverageTypeNullId:
        case BestCoverageTypeHighestHardwareLocalityScoreId:
        case BestCoverageTypeLowestHardwareLocalityScoreId:
            SET_FIELD(WindowedEndpointPages, Summary.WindowedEndpointPages);
            SET_FIELD(SimulatedDtlbMisses, Summary.SimulatedDtlbMisses);
            SET_FIELD(NumberOfKeysWithVerticesMappingToSameLargePage,
                      Summary.SameLargePageCount);
            SET_FIELD(NumberOfKeysWithVerticesMappingToSamePage,
                      Summary.SamePageCount);
            SET_FIELD(NumberOfKeysWithVerticesMappingToSameCacheLine,
                      Summary.SameLineCount);
            SET_FIELD(NumberOfEndpointUsedCacheLines,
                      Summary.EndpointUsedLines);
            SET_FIELD(NumberOfEndpointEmptyCacheLines,
                      Summary.EndpointEmptyLines);
            SET_FIELD(WindowedEndpointCacheLines,
                      Summary.WindowedEndpointCacheLines);
            SET_FIELD(EndpointReadConcentration,
                      Summary.EndpointReadConcentration);
            SET_FIELD(HardwareLocalityScore, Summary.HardwareLocalityScore);
            break;
        case BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId:
        case BestCoverageTypeLowestNumberOfKeysWithVerticesMappingToSameCacheLineId:
            SET_FIELD(NumberOfKeysWithVerticesMappingToSameCacheLine,
                      Summary.SameLineCount);
            break;
        default:
            PH_RAISE(PH_E_INVALID_BEST_COVERAGE_TYPE_ID);
            break;
    }

#undef SET_FIELD

    return TRUE;
}

VOID
GraphCompleteEndpointPageCoverage(
    _Inout_ PGRAPH Graph
    )
/*++

Routine Description:

    Fill in the missing page metrics once for the final Chm01 winner.
    Keep the extra passes out of candidate scoring and the winner lock.
    The Highest variants request just the metric, without pruning or
    computing the line tie-breaker.

--*/
{
    LONG Count;
    PBEST_GRAPH_INFO Winner;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type;

    if (!Graph->Context || (!Graph->Context->BestGraphShortlistCount &&
                            !ShouldCalculateEndpointLocalityCoverage(Graph))) {
        return;
    }

    Type = Graph->Context->BestCoverageType;
    if (!Graph->Context->BestGraphShortlistCount &&
        Type != BestCoverageTypeLowestWindowedEndpointPagesId &&
        Type != BestCoverageTypeHighestWindowedEndpointPagesId) {
        GraphScoreEndpointCandidate(
            Graph,
            BestCoverageTypeHighestWindowedEndpointPagesId
        );
    }
    if (Graph->Context->BestGraphShortlistCount != MAX_BEST_GRAPH_SHORTLIST &&
        Type != BestCoverageTypeLowestSimulatedDtlbMissesId &&
        Type != BestCoverageTypeHighestSimulatedDtlbMissesId) {
        GraphScoreEndpointCandidate(
            Graph,
            BestCoverageTypeHighestSimulatedDtlbMissesId
        );
    }

    //
    // Preserve the same completed coverage in the final best-graph
    // record. Only the first MAX_BEST_GRAPH_INFO promotions are saved.
    //

    Count = Graph->Context->NewBestGraphCount;
    if (Count > 0 && Count <= MAX_BEST_GRAPH_INFO) {
        Winner = &Graph->Context->BestGraphInfo[Count - 1];
        if (Graph->Context->BestGraphShortlistCount &&
            (ULONGLONG)Winner->Attempt != Graph->Attempt) {
            //
            // The timed winner can differ from the last search promotion.
            // Preserve the primary's original ranking record in that case.
            //

            return;
        }
        if (IsUsingAssigned16(Graph)) {
            CopyCoverage16(&Winner->Coverage16,
                           &Graph->Assigned16MemoryCoverage);
        } else {
            CopyCoverage(&Winner->Coverage, &Graph->AssignedMemoryCoverage);
        }
    }
}

static
VOID
GraphCalculateEndpointLocalityCoverage(
    _In_ PGRAPH Graph,
    _Inout_ PASSIGNED_MEMORY_COVERAGE Coverage
    )
/*++

Routine Description:

    Populates endpoint-true cache-locality metrics on a 32-bit solver graph's
    ASSIGNED_MEMORY_COVERAGE structure when requested by the active
    --BestCoverageType predicate.

Arguments:

    Graph - Supplies a pointer to the solved graph instance.

    Coverage - Supplies a pointer to the 32-bit memory coverage structure to
        populate.

Return Value:

    None.

--*/
{
    ENDPOINT_LOCALITY_SUMMARY Summary;

    if (!ShouldCalculateEndpointLocalityCoverage(Graph)) {
        return;
    }

    GraphCalculateEndpointLocalityCoverageCore(
        Graph,
        Coverage->TotalNumberOfCacheLines,
        FALSE,
        BestCoverageTypeNullId,
        &Summary
    );

    Coverage->NumberOfKeysWithVerticesMappingToSameLargePage =
        Summary.SameLargePageCount;
    Coverage->NumberOfKeysWithVerticesMappingToSamePage =
        Summary.SamePageCount;
    Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine =
        Summary.SameLineCount;
    Coverage->NumberOfEndpointUsedCacheLines = Summary.EndpointUsedLines;
    Coverage->NumberOfEndpointEmptyCacheLines = Summary.EndpointEmptyLines;
    Coverage->WindowedEndpointCacheLines = Summary.WindowedEndpointCacheLines;
    Coverage->WindowedEndpointPages = Summary.WindowedEndpointPages;
    Coverage->EndpointReadConcentration = Summary.EndpointReadConcentration;
    Coverage->SimulatedDtlbMisses = Summary.SimulatedDtlbMisses;
    Coverage->HardwareLocalityScore = Summary.HardwareLocalityScore;
}

FORCEINLINE
BYTE
GraphCountAssignedHalfCacheLine(
    _In_reads_(Limit) const ASSIGNED *Assigned,
    _In_ ULONG Limit,
    _In_ BOOLEAN UseNeon
    )
{
    ULONG Index;
    BYTE Count = 0;

#ifdef PH_HAS_ARM64_NEON
    if (UseNeon && Limit == 8) {
        const uint32_t *Values = (const uint32_t *)Assigned;
        uint32x4_t Low;
        uint32x4_t High;

        //
        // Two vectors cover a full 32-byte sector.  Each zero lane
        // contributes one after shifting its all-ones mask.
        //

        Low = vceqzq_u32(vld1q_u32(Values));
        High = vceqzq_u32(vld1q_u32(Values + 4));
        Low = vshrq_n_u32(Low, 31);
        High = vshrq_n_u32(High, 31);
        return (BYTE)(8u - vaddvq_u32(vaddq_u32(Low, High)));
    }
#else
    UNREFERENCED_PARAMETER(UseNeon);
#endif

    for (Index = 0; Index < Limit; Index++) {
        if (Assigned[Index]) {
            Count++;
        }
    }

    return Count;
}

FORCEINLINE
VOID
GraphCalculateAssignedMemoryCoverageCore(
    _In_ PGRAPH Graph,
    _In_ BOOLEAN UseNeon
    )
/*++

Routine Description:

    Calculate the memory coverage of a solved, assigned graph.  This routine
    walks the entire assigned array (see comments at the start of Graph.h for
    more info about the role of the assigned array) and calculates how many
    cache lines, pages and large pages are empty vs used.  ("Used" means one
    or more assigned values were found.)

Arguments:

    Graph - Supplies a pointer to the graph for which memory coverage of the
        assigned array is to be calculated.

    UseNeon - Selects NEON for each complete 32-byte sector on ARM64.

Return Value:

    None.

--*/
{
    BYTE Count;
    BYTE FirstCount;
    BYTE SecondCount;
    BYTE GpuCacheLineCount;
    USHORT PageCount;
    ULONG LargePageCount;
    ULONG PageIndex;
    ULONG CacheLineIndex;
    ULONG LargePageIndex;
    ULONG NumberOfCacheLines;
    ULONG NumberOfGpuSectors;
    ULONG TotalNumberOfVertices;
    ULONG BaseVertex;
    ULONG SecondBase;
    ULONG FirstLimit;
    ULONG SecondLimit;
    ULONG SecondGpuSectorIndex;
    ULONG TotalBytesProcessed;
    ULONG PageSizeBytesProcessed;
    ULONG LargePageSizeBytesProcessed;
    BOOLEAN FoundFirst = FALSE;
    BOOLEAN IsLastCacheLine = FALSE;
    BOOLEAN UsingEmittedAssigned16 = FALSE;
    PASSIGNED_CACHE_LINE AssignedCacheLine;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED Assigned;

    ASSERT(!IsUsingAssigned16(Graph));

    Coverage = &Graph->AssignedMemoryCoverage;
    Coverage->Attempt = Graph->Attempt;
    NumberOfCacheLines = Coverage->TotalNumberOfCacheLines;
    UsingEmittedAssigned16 = (
        Graph->Context != NULL &&
        Graph->Context->Table != NULL &&
        Graph->Context->Table->State.UsingAssigned16 != FALSE
    );
    TotalNumberOfVertices = Graph->NumberOfVertices
                                ? Graph->NumberOfVertices
                                : (NumberOfCacheLines *
                                   NUM_ASSIGNED_PER_CACHE_LINE);
    NumberOfGpuSectors =
        Coverage->TotalNumberOfGpuSectors
            ? Coverage->TotalNumberOfGpuSectors
            : (UsingEmittedAssigned16
                   ? ((TotalNumberOfVertices +
                       NUM_ASSIGNED16_PER_GPU_SECTOR - 1) /
                      NUM_ASSIGNED16_PER_GPU_SECTOR)
                   : ((TotalNumberOfVertices +
                       NUM_ASSIGNED_PER_GPU_SECTOR - 1) /
                      NUM_ASSIGNED_PER_GPU_SECTOR));
    AssignedCacheLine = (PASSIGNED_CACHE_LINE)Graph->Assigned;

    PageIndex = 0;
    LargePageIndex = 0;
    GpuCacheLineCount = 0;
    TotalBytesProcessed = 0;
    PageSizeBytesProcessed = 0;
    LargePageSizeBytesProcessed = 0;

    Coverage->SolutionNumber = Graph->SolutionNumber;

    //
    // Enumerate the assigned array in cache-line-sized strides.
    //

    for (CacheLineIndex = 0;
         CacheLineIndex < NumberOfCacheLines;
         CacheLineIndex++) {

        SecondCount = 0;
        IsLastCacheLine = (CacheLineIndex == NumberOfCacheLines - 1);

        //
        // Point at the first element in this cache line and bound element reads
        // strictly by TotalNumberOfVertices so odd-sector tails never read past
        // the end of the vertex array.
        //

        Assigned = (PASSIGNED)(AssignedCacheLine[CacheLineIndex]);
        BaseVertex = CacheLineIndex * NUM_ASSIGNED_PER_CACHE_LINE;
        FirstLimit = (BaseVertex < TotalNumberOfVertices)
                         ? min((ULONG)NUM_ASSIGNED_PER_GPU_SECTOR,
                               TotalNumberOfVertices - BaseVertex)
                         : 0;
        SecondBase = BaseVertex + NUM_ASSIGNED_PER_GPU_SECTOR;
        SecondLimit = (SecondBase < TotalNumberOfVertices)
                          ? min((ULONG)NUM_ASSIGNED_PER_GPU_SECTOR,
                                TotalNumberOfVertices - SecondBase)
                          : 0;

        FirstCount = GraphCountAssignedHalfCacheLine(Assigned,
                                                     FirstLimit,
                                                     UseNeon);
        if (SecondLimit) {
            SecondCount = GraphCountAssignedHalfCacheLine(
                Assigned + NUM_ASSIGNED_PER_GPU_SECTOR,
                SecondLimit,
                UseNeon
            );
        }

        Count = (BYTE)(FirstCount + SecondCount);
        Coverage->TotalNumberOfAssigned += Count;

        ASSERT(FirstCount <= NUM_ASSIGNED_PER_GPU_SECTOR);
        ASSERT(SecondCount <= NUM_ASSIGNED_PER_GPU_SECTOR);
        ASSERT(Count <= NUM_ASSIGNED_PER_CACHE_LINE);
        Coverage->NumberOfAssignedPerCacheLineCounts[Count]++;

        if (UsingEmittedAssigned16) {
            if (CacheLineIndex < NumberOfGpuSectors) {
                Coverage->NumberOfAssignedPerGpuSectorCounts[Count]++;
                if (!Count) {
                    Coverage->NumberOfEmptyGpuSectors++;
                } else {
                    Coverage->NumberOfUsedGpuSectors++;
                    if (Coverage->MaxAssignedPerGpuSectorCount < Count) {
                        Coverage->MaxAssignedPerGpuSectorCount = Count;
                    }
                }
            }

            GpuCacheLineCount = (BYTE)(GpuCacheLineCount + Count);
            if (((CacheLineIndex & 3) == 3) || IsLastCacheLine) {
                if (!GpuCacheLineCount) {
                    Coverage->NumberOfEmptyGpuCacheLines++;
                } else {
                    Coverage->NumberOfUsedGpuCacheLines++;
                    if (Coverage->MaxAssignedPerGpuCacheLineCount <
                        GpuCacheLineCount) {
                        Coverage->MaxAssignedPerGpuCacheLineCount =
                            GpuCacheLineCount;
                    }
                }
                GpuCacheLineCount = 0;
            }
        } else {
            Coverage->NumberOfAssignedPerGpuSectorCounts[FirstCount]++;
            if (!FirstCount) {
                Coverage->NumberOfEmptyGpuSectors++;
            } else {
                Coverage->NumberOfUsedGpuSectors++;
                if (Coverage->MaxAssignedPerGpuSectorCount < FirstCount) {
                    Coverage->MaxAssignedPerGpuSectorCount = FirstCount;
                }
            }

            SecondGpuSectorIndex = (CacheLineIndex << 1) + 1;
            if (SecondGpuSectorIndex < NumberOfGpuSectors) {
                Coverage->NumberOfAssignedPerGpuSectorCounts[SecondCount]++;
                if (!SecondCount) {
                    Coverage->NumberOfEmptyGpuSectors++;
                } else {
                    Coverage->NumberOfUsedGpuSectors++;
                    if (Coverage->MaxAssignedPerGpuSectorCount < SecondCount) {
                        Coverage->MaxAssignedPerGpuSectorCount = SecondCount;
                    }
                }
            }

            GpuCacheLineCount = (BYTE)(GpuCacheLineCount + Count);
            if (((CacheLineIndex & 1) != 0) || IsLastCacheLine) {
                if (!GpuCacheLineCount) {
                    Coverage->NumberOfEmptyGpuCacheLines++;
                } else {
                    Coverage->NumberOfUsedGpuCacheLines++;
                    if (Coverage->MaxAssignedPerGpuCacheLineCount <
                        GpuCacheLineCount) {
                        Coverage->MaxAssignedPerGpuCacheLineCount =
                            GpuCacheLineCount;
                    }
                }
                GpuCacheLineCount = 0;
            }
        }

        //
        // Increment the empty or used counters depending on whether or not
        // any assigned elements were detected.
        //

        if (!Count) {

            Coverage->NumberOfEmptyCacheLines++;

        } else {

            Coverage->NumberOfUsedCacheLines++;

            if (!FoundFirst) {
                FoundFirst = TRUE;
                Coverage->FirstCacheLineUsed = CacheLineIndex;
                Coverage->FirstPageUsed = PageIndex;
                Coverage->FirstLargePageUsed = LargePageIndex;
                Coverage->LastCacheLineUsed = CacheLineIndex;
                Coverage->LastPageUsed = PageIndex;
                Coverage->LastLargePageUsed = LargePageIndex;
                Coverage->MaxAssignedPerCacheLineCount = Count;
            } else {
                Coverage->LastCacheLineUsed = CacheLineIndex;
                Coverage->LastPageUsed = PageIndex;
                Coverage->LastLargePageUsed = LargePageIndex;
                if (Coverage->MaxAssignedPerCacheLineCount < Count) {
                    Coverage->MaxAssignedPerCacheLineCount = Count;
                }
            }

        }

        //
        // Update histograms based on the count we just observed.
        //

        Coverage->NumberOfAssignedPerCacheLine[CacheLineIndex] = Count;
        Coverage->NumberOfAssignedPerLargePage[LargePageIndex] += Count;
        Coverage->NumberOfAssignedPerPage[PageIndex] += Count;

        TotalBytesProcessed += CACHE_LINE_SIZE;
        PageSizeBytesProcessed += CACHE_LINE_SIZE;
        LargePageSizeBytesProcessed += CACHE_LINE_SIZE;

        //
        // If we've hit a page boundary, or this is the last cache line we'll
        // be processing, finalize counts for this page.  Likewise for large
        // pages.
        //

        if (PageSizeBytesProcessed == PAGE_SIZE || IsLastCacheLine) {

            PageSizeBytesProcessed = 0;
            PageCount = Coverage->NumberOfAssignedPerPage[PageIndex];

            if (PageCount) {
                Coverage->NumberOfUsedPages++;
            } else {
                Coverage->NumberOfEmptyPages++;
            }

            PageIndex++;

            if (LargePageSizeBytesProcessed == LARGE_PAGE_SIZE ||
                IsLastCacheLine) {

                LargePageSizeBytesProcessed = 0;
                LargePageCount =
                    Coverage->NumberOfAssignedPerLargePage[LargePageIndex];

                if (LargePageCount) {
                    Coverage->NumberOfUsedLargePages++;
                } else {
                    Coverage->NumberOfEmptyLargePages++;
                }

                LargePageIndex++;
            }
        }
    }

    //
    // Enumeration of the assigned array complete.  Perform a linear regression
    // against the NumberOfAssignedPerCacheLineCounts array, then score it.
    //

    LinearRegressionNumberOfAssignedPerCacheLineCounts(
        (PULONG)&Coverage->NumberOfAssignedPerCacheLineCounts,
        &Coverage->Slope,
        &Coverage->Intercept,
        &Coverage->CorrelationCoefficient,
        &Coverage->PredictedNumberOfFilledCacheLines
    );

    ScoreNumberOfAssignedPerCacheLineCounts(
        (PULONG)&Coverage->NumberOfAssignedPerCacheLineCounts,
        Coverage->TotalNumberOfAssigned,
        &Coverage->Score,
        &Coverage->Rank
    );

    if (UsingEmittedAssigned16) {
        ScoreNumberOfAssigned16PerGpuSectorCounts(
            (PULONG)&Coverage->NumberOfAssignedPerGpuSectorCounts,
            Coverage->TotalNumberOfAssigned,
            &Coverage->GpuSectorScore,
            &Coverage->GpuSectorRank
        );
    } else {
        ScoreNumberOfAssignedPerGpuSectorCounts(
            (PULONG)&Coverage->NumberOfAssignedPerGpuSectorCounts,
            Coverage->TotalNumberOfAssigned,
            &Coverage->GpuSectorScore,
            &Coverage->GpuSectorRank
        );
    }

    //
    // Evaluate endpoint-true locality metrics and verify invariants.
    //

    GraphCalculateEndpointLocalityCoverage(Graph, Coverage);

    VerifyMemoryCoverageInvariants(Graph, Coverage);

    return;
}

_Use_decl_annotations_
VOID
GraphCalculateAssignedMemoryCoverage(
    PGRAPH Graph
    )
{
    GraphCalculateAssignedMemoryCoverageCore(Graph, FALSE);
}

#ifdef PH_HAS_ARM64_NEON
_Use_decl_annotations_
static
VOID
GraphCalculateAssignedMemoryCoverage_NEON(
    PGRAPH Graph
    )
{
    GraphCalculateAssignedMemoryCoverageCore(Graph, TRUE);
}
#endif

_Use_decl_annotations_
VOID
GraphCalculateMemoryCoverageCacheLineCounts(
    PGRAPH Graph
    )
/*++

Routine Description:

    This routine is intended to be called after a best graph has been found.
    It walks the entire assigned array and calculates cache line occupancy
    counts for each page, and then emits a corresponding ETW event.

    If the relevent ETW event (GraphMemoryCoverageCacheLineCountsEvent())
    hasn't been enabled, this routine returns immediately.

    N.B. The logic used to count assigned array occupancy is identical to the
         logic used in GraphCalculateAssignedMemoryCoverage().  However, that
         routine gets called far more frequently, which would result in orders
         of magnitude more ETW event traffic, i.e., events would be emitted for
         every solved graph, not every best graph.

Arguments:

    Graph - Supplies a pointer to the graph for which cache line counts are
        to be calculated and corresponding ETW events are to be emitted.

Return Value:

    None.

--*/
{
    PRTL Rtl;
    BYTE Count;
    ULONG PageIndex;
    ULONG CacheLineIndex;
    ULONG NumberOfCacheLines;
    ULONG LocalCacheLineIndex;
    ULONG PageSizeBytesProcessed;
    BOOLEAN IsLastCacheLine = FALSE;
    PASSIGNED_CACHE_LINE AssignedCacheLine;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PAGE_CACHE_LINE_COUNT CacheLineCountsPerPage = { 0, };

    ULONG Index;
    PASSIGNED Assigned;

    ASSERT(!IsUsingAssigned16(Graph));

    if (!EventEnabledGraphMemoryCoverageCacheLineCountsEvent()) {

        //
        // No ETW tracing is active for this event; we're done.
        //

        return;
    }

#ifdef PH_USE_CUDA
    if (IsCuGraph(Graph) && FAILED(GraphCuCopyAssigned(Graph))) {
        return;
    }
#endif

    //
    // Initialize aliases.
    //

    Rtl = Graph->Rtl;
    Coverage = &Graph->AssignedMemoryCoverage;
    NumberOfCacheLines = Coverage->TotalNumberOfCacheLines;
    AssignedCacheLine = (PASSIGNED_CACHE_LINE)Graph->Assigned;

    PageIndex = 0;
    PageSizeBytesProcessed = 0;

    //
    // Enumerate the assigned array in cache-line-sized strides.
    //

    for (CacheLineIndex = 0;
         CacheLineIndex < NumberOfCacheLines;
         CacheLineIndex++) {

        Count = 0;
        LocalCacheLineIndex = CacheLineIndex % NUM_CACHE_LINES_PER_PAGE;
        IsLastCacheLine = (CacheLineIndex == NumberOfCacheLines - 1);

        //
        // Point at the first element in this cache line.
        //

        Assigned = (PASSIGNED)(AssignedCacheLine[CacheLineIndex]);

        //
        // For each cache line, enumerate over each individual element, and,
        // if it is not NULL, increment the local count.
        //

        for (Index = 0; Index < NUM_ASSIGNED_PER_CACHE_LINE; Index++) {
            if (*Assigned++) {
                Count++;
            }
        }

        ASSERT(Count >= 0 && Count <= 16);
        CacheLineCountsPerPage[LocalCacheLineIndex] = Count;

        //
        // If we've hit a page boundary, or this is the last cache line we'll
        // be processing, emit the event and reset the counts.
        //

        PageSizeBytesProcessed += CACHE_LINE_SIZE;

        if (PageSizeBytesProcessed == PAGE_SIZE || IsLastCacheLine) {
            PageIndex++;
            PageSizeBytesProcessed = 0;
            EVENT_WRITE_GRAPH_MEMORY_COVERAGE_CACHE_LINE_COUNTS();
            ZeroStruct(CacheLineCountsPerPage);
        }
    }

    return;
}


#if defined(_M_X64) || defined(_M_AMD64) || defined(__x86_64__)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,popcnt")))
#endif
_Use_decl_annotations_
VOID
GraphCalculateAssignedMemoryCoverage_AVX2(
    PGRAPH Graph
    )
/*++

Routine Description:

    AVX2 implementation of GraphCalculateAssignedMemoryCoverage().

Arguments:

    Graph - Supplies a pointer to the graph for which memory coverage of the
        assigned array is to be calculated.

Return Value:

    None.

--*/
{
    BYTE Count;
    BYTE FirstCount;
    BYTE SecondCount;
    BYTE GpuCacheLineCount;
    USHORT PageCount;
    ULONG LargePageCount;
    ULONG PageIndex;
    ULONG CacheLineIndex;
    ULONG LargePageIndex;
    ULONG NumberOfCacheLines;
    ULONG NumberOfGpuSectors;
    ULONG TotalNumberOfVertices;
    ULONG BaseVertex;
    ULONG SecondBase;
    ULONG FirstLimit;
    ULONG SecondLimit;
    ULONG TailIndex;
    ULONG SecondGpuSectorIndex;
    ULONG TotalBytesProcessed;
    ULONG PageSizeBytesProcessed;
    ULONG LargePageSizeBytesProcessed;
    BOOLEAN FoundFirst = FALSE;
    BOOLEAN IsLastCacheLine = FALSE;
    BOOLEAN UsingEmittedAssigned16 = FALSE;
    PASSIGNED_CACHE_LINE AssignedCacheLine;
    PASSIGNED_MEMORY_COVERAGE Coverage;

    ULONG Mask;
    PBYTE Assigned;
    PASSIGNED AssignedElements;
    YMMWORD NotZerosYmm;
    YMMWORD AssignedYmm;
    YMMWORD ShiftedYmm;
    const YMMWORD AllZeros = _mm256_set1_epi8(0);

    ASSERT(!IsUsingAssigned16(Graph));

    Coverage = &Graph->AssignedMemoryCoverage;
    Coverage->Attempt = Graph->Attempt;
    NumberOfCacheLines = Coverage->TotalNumberOfCacheLines;
    UsingEmittedAssigned16 = (
        Graph->Context != NULL &&
        Graph->Context->Table != NULL &&
        Graph->Context->Table->State.UsingAssigned16 != FALSE
    );
    TotalNumberOfVertices = Graph->NumberOfVertices
                                ? Graph->NumberOfVertices
                                : (NumberOfCacheLines *
                                   NUM_ASSIGNED_PER_CACHE_LINE);
    NumberOfGpuSectors =
        Coverage->TotalNumberOfGpuSectors
            ? Coverage->TotalNumberOfGpuSectors
            : (UsingEmittedAssigned16
                   ? ((TotalNumberOfVertices +
                       NUM_ASSIGNED16_PER_GPU_SECTOR - 1) /
                      NUM_ASSIGNED16_PER_GPU_SECTOR)
                   : ((TotalNumberOfVertices +
                       NUM_ASSIGNED_PER_GPU_SECTOR - 1) /
                      NUM_ASSIGNED_PER_GPU_SECTOR));
    AssignedCacheLine = (PASSIGNED_CACHE_LINE)Graph->Assigned;

    PageIndex = 0;
    LargePageIndex = 0;
    GpuCacheLineCount = 0;
    TotalBytesProcessed = 0;
    PageSizeBytesProcessed = 0;
    LargePageSizeBytesProcessed = 0;

    Coverage->SolutionNumber = Graph->SolutionNumber;

    //
    // Enumerate the assigned array in cache-line-sized strides.
    //

    for (CacheLineIndex = 0;
         CacheLineIndex < NumberOfCacheLines;
         CacheLineIndex++) {

        Count = 0;
        IsLastCacheLine = (CacheLineIndex == NumberOfCacheLines - 1);

        //
        // Load 32 bytes into a YMM register and compare it against a YMM
        // register that is all zeros.  Shift the resulting comparison result
        // right 24 bits, then generate a ULONG mask (we need the shift because
        // we have to use the intrinsic _mm256_movemask_epi8() as there's no
        // _mm256_movemask_epi32()).  The population count of the resulting
        // mask provides us with the number of non-zero ULONG elements within
        // that 32 byte chunk.  Update the counts and then repeat for the
        // second 32 byte chunk.
        //

        //
        // First 32 bytes of the cache line.  Use unsigned equality against
        // AllZeros (8 - popcnt(ZeroLanes)) rather than signed _mm256_cmpgt_epi32
        // so 32-bit Assigned values >= 0x80000000 are counted accurately.
        //

        Assigned = (PBYTE)AssignedCacheLine;
        AssignedElements = (PASSIGNED)Assigned;
        BaseVertex = CacheLineIndex * NUM_ASSIGNED_PER_CACHE_LINE;
        if (BaseVertex + NUM_ASSIGNED_PER_GPU_SECTOR <= TotalNumberOfVertices) {
            AssignedYmm = _mm256_stream_load_si256((PYMMWORD)Assigned);
            NotZerosYmm = _mm256_cmpeq_epi32(AssignedYmm, AllZeros);
            ShiftedYmm = _mm256_srli_epi32(NotZerosYmm, 24);
            Mask = _mm256_movemask_epi8(ShiftedYmm);
            FirstCount = (BYTE)(8 - __popcnt(Mask));
        } else {
            FirstCount = 0;
            FirstLimit = (BaseVertex < TotalNumberOfVertices)
                             ? (TotalNumberOfVertices - BaseVertex)
                             : 0;
            for (TailIndex = 0; TailIndex < FirstLimit; TailIndex++) {
                if (AssignedElements[TailIndex]) {
                    FirstCount++;
                }
            }
        }
        ASSERT(FirstCount >= 0 && FirstCount <= 8);

        //
        // Second 32 bytes of the cache line (only read when in bounds of
        // TotalNumberOfVertices).
        //

        SecondBase = BaseVertex + NUM_ASSIGNED_PER_GPU_SECTOR;
        if (SecondBase + NUM_ASSIGNED_PER_GPU_SECTOR <= TotalNumberOfVertices) {
            Assigned += 32;
            AssignedYmm = _mm256_stream_load_si256((PYMMWORD)Assigned);
            NotZerosYmm = _mm256_cmpeq_epi32(AssignedYmm, AllZeros);
            ShiftedYmm = _mm256_srli_epi32(NotZerosYmm, 24);
            Mask = _mm256_movemask_epi8(ShiftedYmm);
            SecondCount = (BYTE)(8 - __popcnt(Mask));
        } else {
            SecondCount = 0;
            SecondLimit = (SecondBase < TotalNumberOfVertices)
                              ? (TotalNumberOfVertices - SecondBase)
                              : 0;
            for (TailIndex = 0; TailIndex < SecondLimit; TailIndex++) {
                if (AssignedElements[NUM_ASSIGNED_PER_GPU_SECTOR + TailIndex]) {
                    SecondCount++;
                }
            }
        }
        ASSERT(SecondCount >= 0 && SecondCount <= 8);

        Count = FirstCount + SecondCount;
        Coverage->TotalNumberOfAssigned += Count;

        ASSERT(Count >= 0 && Count <= 16);
        Coverage->NumberOfAssignedPerCacheLineCounts[Count]++;

        if (UsingEmittedAssigned16) {
            if (CacheLineIndex < NumberOfGpuSectors) {
                Coverage->NumberOfAssignedPerGpuSectorCounts[Count]++;
                if (!Count) {
                    Coverage->NumberOfEmptyGpuSectors++;
                } else {
                    Coverage->NumberOfUsedGpuSectors++;
                    if (Coverage->MaxAssignedPerGpuSectorCount < Count) {
                        Coverage->MaxAssignedPerGpuSectorCount = Count;
                    }
                }
            }

            GpuCacheLineCount = (BYTE)(GpuCacheLineCount + Count);
            if (((CacheLineIndex & 3) == 3) || IsLastCacheLine) {
                if (!GpuCacheLineCount) {
                    Coverage->NumberOfEmptyGpuCacheLines++;
                } else {
                    Coverage->NumberOfUsedGpuCacheLines++;
                    if (Coverage->MaxAssignedPerGpuCacheLineCount <
                        GpuCacheLineCount) {
                        Coverage->MaxAssignedPerGpuCacheLineCount =
                            GpuCacheLineCount;
                    }
                }
                GpuCacheLineCount = 0;
            }
        } else {
            Coverage->NumberOfAssignedPerGpuSectorCounts[FirstCount]++;
            if (!FirstCount) {
                Coverage->NumberOfEmptyGpuSectors++;
            } else {
                Coverage->NumberOfUsedGpuSectors++;
                if (Coverage->MaxAssignedPerGpuSectorCount < FirstCount) {
                    Coverage->MaxAssignedPerGpuSectorCount = FirstCount;
                }
            }

            SecondGpuSectorIndex = (CacheLineIndex << 1) + 1;
            if (SecondGpuSectorIndex < NumberOfGpuSectors) {
                Coverage->NumberOfAssignedPerGpuSectorCounts[SecondCount]++;
                if (!SecondCount) {
                    Coverage->NumberOfEmptyGpuSectors++;
                } else {
                    Coverage->NumberOfUsedGpuSectors++;
                    if (Coverage->MaxAssignedPerGpuSectorCount < SecondCount) {
                        Coverage->MaxAssignedPerGpuSectorCount = SecondCount;
                    }
                }
            }

            GpuCacheLineCount = (BYTE)(GpuCacheLineCount + Count);
            if (((CacheLineIndex & 1) != 0) || IsLastCacheLine) {
                if (!GpuCacheLineCount) {
                    Coverage->NumberOfEmptyGpuCacheLines++;
                } else {
                    Coverage->NumberOfUsedGpuCacheLines++;
                    if (Coverage->MaxAssignedPerGpuCacheLineCount <
                        GpuCacheLineCount) {
                        Coverage->MaxAssignedPerGpuCacheLineCount =
                            GpuCacheLineCount;
                    }
                }
                GpuCacheLineCount = 0;
            }
        }

        //
        // Advance the cache line pointer.
        //

        AssignedCacheLine++;

        //
        // Increment the empty or used counters depending on whether or not
        // any assigned elements were detected.
        //

        if (!Count) {

            Coverage->NumberOfEmptyCacheLines++;

        } else {

            Coverage->NumberOfUsedCacheLines++;

            if (!FoundFirst) {
                FoundFirst = TRUE;
                Coverage->FirstCacheLineUsed = CacheLineIndex;
                Coverage->FirstPageUsed = PageIndex;
                Coverage->FirstLargePageUsed = LargePageIndex;
                Coverage->LastCacheLineUsed = CacheLineIndex;
                Coverage->LastPageUsed = PageIndex;
                Coverage->LastLargePageUsed = LargePageIndex;
                Coverage->MaxAssignedPerCacheLineCount = Count;
            } else {
                Coverage->LastCacheLineUsed = CacheLineIndex;
                Coverage->LastPageUsed = PageIndex;
                Coverage->LastLargePageUsed = LargePageIndex;
                if (Coverage->MaxAssignedPerCacheLineCount < Count) {
                    Coverage->MaxAssignedPerCacheLineCount = Count;
                }
            }

        }

        //
        // Update histograms based on the count we just observed.
        //

        Coverage->NumberOfAssignedPerCacheLine[CacheLineIndex] = Count;
        Coverage->NumberOfAssignedPerLargePage[LargePageIndex] += Count;
        Coverage->NumberOfAssignedPerPage[PageIndex] += Count;

        TotalBytesProcessed += CACHE_LINE_SIZE;
        PageSizeBytesProcessed += CACHE_LINE_SIZE;
        LargePageSizeBytesProcessed += CACHE_LINE_SIZE;

        //
        // If we've hit a page boundary, or this is the last cache line we'll
        // be processing, finalize counts for this page.  Likewise for large
        // pages.
        //

        if (PageSizeBytesProcessed == PAGE_SIZE || IsLastCacheLine) {

            PageSizeBytesProcessed = 0;
            PageCount = Coverage->NumberOfAssignedPerPage[PageIndex];

            if (PageCount) {
                Coverage->NumberOfUsedPages++;
            } else {
                Coverage->NumberOfEmptyPages++;
            }

            PageIndex++;

            if (LargePageSizeBytesProcessed == LARGE_PAGE_SIZE ||
                IsLastCacheLine) {

                LargePageSizeBytesProcessed = 0;
                LargePageCount =
                    Coverage->NumberOfAssignedPerLargePage[LargePageIndex];

                if (LargePageCount) {
                    Coverage->NumberOfUsedLargePages++;
                } else {
                    Coverage->NumberOfEmptyLargePages++;
                }

                LargePageIndex++;
            }
        }
    }

    //
    // Enumeration of the assigned array complete.  Perform a linear regression
    // against the NumberOfAssignedPerCacheLineCounts array, then score it.
    //

    LinearRegressionNumberOfAssignedPerCacheLineCounts(
        (PULONG)&Coverage->NumberOfAssignedPerCacheLineCounts,
        &Coverage->Slope,
        &Coverage->Intercept,
        &Coverage->CorrelationCoefficient,
        &Coverage->PredictedNumberOfFilledCacheLines
    );

    ScoreNumberOfAssignedPerCacheLineCounts(
        (PULONG)&Coverage->NumberOfAssignedPerCacheLineCounts,
        Coverage->TotalNumberOfAssigned,
        &Coverage->Score,
        &Coverage->Rank
    );

    if (UsingEmittedAssigned16) {
        ScoreNumberOfAssigned16PerGpuSectorCounts(
            (PULONG)&Coverage->NumberOfAssignedPerGpuSectorCounts,
            Coverage->TotalNumberOfAssigned,
            &Coverage->GpuSectorScore,
            &Coverage->GpuSectorRank
        );
    } else {
        ScoreNumberOfAssignedPerGpuSectorCounts(
            (PULONG)&Coverage->NumberOfAssignedPerGpuSectorCounts,
            Coverage->TotalNumberOfAssigned,
            &Coverage->GpuSectorScore,
            &Coverage->GpuSectorRank
        );
    }

    //
    // Evaluate endpoint-true locality metrics and verify invariants.
    //

    GraphCalculateEndpointLocalityCoverage(Graph, Coverage);

    VerifyMemoryCoverageInvariants(Graph, Coverage);

    return;
}
#else
_Use_decl_annotations_
VOID
GraphCalculateAssignedMemoryCoverage_AVX2(
    PGRAPH Graph
    )
{
#ifdef PH_HAS_ARM64_NEON
    if (GraphHasNeon()) {
        GraphCalculateAssignedMemoryCoverage_NEON(Graph);
        return;
    }
#endif
    GraphCalculateAssignedMemoryCoverage(Graph);
}
#endif


GRAPH_CALCULATE_ASSIGNED_MEMORY_COVERAGE_FOR_KEYS_SUBSET
    GraphCalculateAssignedMemoryCoverageForKeysSubset;

_Use_decl_annotations_
VOID
GraphCalculateAssignedMemoryCoverageForKeysSubset(
    PGRAPH Graph
    )
/*++

Routine Description:

    Calculate the memory coverage of a solved, assigned graph for a subset of
    keys.  This routine enumerates each key (edge) in the subset, recalculates
    the two hash values (vertices), then increments the relevant counts for
    where each vertex resides based on cache line, page and large page.  Then,
    these counts are enumerated and for those where a count greater than zero
    is observed, the coverage's NumberOfUsedPages, NumberOfUsedLargePages and
    NumberOfUsedCacheLines counts are incremented.  A histogram is also kept
    of cache line counts (NumberOfAssignedPerCacheLineCounts).

Arguments:

    Graph - Supplies a pointer to the graph for which memory coverage of the
        assigned array for a subset of keys is to be calculated.

Return Value:

    None.

--*/
{
    KEY Key;
    ULONG Index;
    ULONG Count;
    ULONG GpuLineHits;
    ULONG EffectiveVertices;
    ULONG EffectiveGpuSectors;
    PULONG Value;
    VERTEX Vertex1;
    VERTEX Vertex2;
    ULONG_PTR Offset1;
    ULONG_PTR Offset2;
    ULONG PageIndex1;
    ULONG PageIndex2;
    ULONG LargePageIndex1;
    ULONG LargePageIndex2;
    ULONG CacheLineIndex1;
    ULONG CacheLineIndex2;
    ULONG GpuSectorIndex1;
    ULONG GpuSectorIndex2;
    ULONG GpuCacheLineIndex1;
    ULONG GpuCacheLineIndex2;
    PKEYS_SUBSET Subset;
    ULARGE_INTEGER Hash;
    HRESULT Result = S_OK;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_CONTEXT Context;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PULONG PageCount;
    PASSIGNED_LARGE_PAGE_COUNT LargePageCount;
    PULONG CacheLineCount;
    PULONG GpuSectorCount;

    ASSERT(!IsUsingAssigned16(Graph));

    //
    // Initialize aliases.
    //

    Context = Graph->Context;
    Table = Context->Table;
    Subset = Context->KeysSubset;
    Value = Subset->Values;
    Coverage = &Graph->AssignedMemoryCoverage;
    Coverage->Attempt = Graph->Attempt;
    if (Context->BestGraphShortlistCount) {
        //
        // The fused endpoint pass already counted these probes. The
        // legacy subset histogram below accumulates them again.
        //

        Coverage->SolutionNumber = Graph->SolutionNumber;
        Coverage->NumberOfKeysWithVerticesMappingToSameLargePage = 0;
        Coverage->NumberOfKeysWithVerticesMappingToSamePage = 0;
        Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine = 0;
    }

    //
    // Walk the key subset, hash each key, identify the assigned array location,
    // increment the relevant counters.
    //

    for (Index = 0; Index < Subset->NumberOfValues; Index++) {
        Key = *Value++;

        if (Context->BestGraphShortlistCount) {
            VERTEX_PAIR Pair;

            //
            // Reuse the same pairs as the shortlist. Nonmembers can
            // hash to one vertex and still contribute two reads.
            //

            Pair = GraphEndpointLines(Graph, FALSE, Index, 0,
                                      Graph->NumberOfVertices);
            Vertex1 = Pair.Vertex1;
            Vertex2 = Pair.Vertex2;
        } else if (Table->State.UsingBipartite != FALSE ||
                   Table->State.UsingFastRange != FALSE) {
            Hash.QuadPart = PhChm01HashPair32(Table,
                                              Key,
                                              &Graph->FirstSeed,
                                              Table->HashMask);
            if (Hash.LowPart == Hash.HighPart) {
                goto Error;
            }
            Vertex1 = Hash.LowPart;
            Vertex2 = Hash.HighPart;
        } else {

            //
            // Generate both hashes for the key.
            //

            SEEDED_HASH(Key, &Hash.QuadPart);

            //
            // Mask the individual vertices.
            //

            MASK_HASH(Hash.LowPart, &Vertex1);
            MASK_HASH(Hash.HighPart, &Vertex2);
        }

        ASSERT(Context->BestGraphShortlistCount || Vertex1 != Vertex2);

        //
        // Process the first vertex.
        //

        Offset1 = ((ULONG_PTR)Vertex1) << ASSIGNED_SHIFT;

        PageIndex1 = (ULONG)(Offset1 >> PAGE_SHIFT);
        LargePageIndex1 = (ULONG)(Offset1 >> LARGE_PAGE_SHIFT);
        CacheLineIndex1 = (ULONG)(Offset1 >> CACHE_LINE_SHIFT);
        GpuSectorIndex1 = (ULONG)(Offset1 >> GPU_SECTOR_SHIFT);
        GpuCacheLineIndex1 = (ULONG)(Offset1 >> GPU_CACHE_LINE_SHIFT);

        Coverage->SubsetHitsPerPage[PageIndex1]++;
        Coverage->NumberOfAssignedPerLargePage[LargePageIndex1]++;
        Coverage->SubsetHitsPerCacheLine[CacheLineIndex1]++;
        if (Coverage->SubsetHitsPerGpuSector != NULL) {
            Coverage->SubsetHitsPerGpuSector[GpuSectorIndex1]++;
        }

        //
        // Process the second vertex.
        //

        Offset2 = ((ULONG_PTR)Vertex2) << ASSIGNED_SHIFT;

        PageIndex2 = (ULONG)(Offset2 >> PAGE_SHIFT);
        LargePageIndex2 = (ULONG)(Offset2 >> LARGE_PAGE_SHIFT);
        CacheLineIndex2 = (ULONG)(Offset2 >> CACHE_LINE_SHIFT);
        GpuSectorIndex2 = (ULONG)(Offset2 >> GPU_SECTOR_SHIFT);
        GpuCacheLineIndex2 = (ULONG)(Offset2 >> GPU_CACHE_LINE_SHIFT);

        Coverage->SubsetHitsPerPage[PageIndex2]++;
        Coverage->NumberOfAssignedPerLargePage[LargePageIndex2]++;
        Coverage->SubsetHitsPerCacheLine[CacheLineIndex2]++;
        if (Coverage->SubsetHitsPerGpuSector != NULL) {
            Coverage->SubsetHitsPerGpuSector[GpuSectorIndex2]++;
        }

        //
        // Increment relevant counters if the same large page, page, cache line,
        // GPU 128-byte cache line, or GPU 32-byte sector is shared between the
        // vertices.
        //

        if (LargePageIndex1 == LargePageIndex2) {
            Coverage->NumberOfKeysWithVerticesMappingToSameLargePage++;
            if (PageIndex1 == PageIndex2) {
                Coverage->NumberOfKeysWithVerticesMappingToSamePage++;
                if (GpuCacheLineIndex1 == GpuCacheLineIndex2) {
                    Coverage->NumberOfKeysWithVerticesMappingToSameGpuCacheLine
                        += 1;
                    if (CacheLineIndex1 == CacheLineIndex2) {
                        Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine
                            += 1;
                        if (GpuSectorIndex1 == GpuSectorIndex2) {
                            Coverage->
                                NumberOfKeysWithVerticesMappingToSameGpuSector
                                    += 1;
                        }
                    }
                }
            }
        }
    }

    //
    // Sum the counts captured above.
    //

    PageCount = Coverage->SubsetHitsPerPage;
    for (Index = 0; Index < Coverage->TotalNumberOfPages; Index++) {
        Count = *PageCount++;
        if (Count > 0) {
            Coverage->NumberOfUsedPages++;
        }
    }

    LargePageCount = Coverage->NumberOfAssignedPerLargePage;
    for (Index = 0; Index < Coverage->TotalNumberOfLargePages; Index++) {
        Count = *LargePageCount++;
        if (Count > 0) {
            Coverage->NumberOfUsedLargePages++;
        }
    }

    CacheLineCount = Coverage->SubsetHitsPerCacheLine;
    for (Index = 0; Index < Coverage->TotalNumberOfCacheLines; Index++) {
        Count = *CacheLineCount++;
        if (Count > 0) {
            Coverage->NumberOfUsedCacheLines++;
            if (Coverage->MaxAssignedPerCacheLineCount < Count) {
                Coverage->MaxAssignedPerCacheLineCount = Count;
            }
        }
        // The occupancy histogram has one bin per possible number of
        // distinct assigned values. Repeated subset visits can exceed it.
        if (Count < ARRAYSIZE(Coverage->NumberOfAssignedPerCacheLineCounts)) {
            Coverage->NumberOfAssignedPerCacheLineCounts[Count]++;
        }
    }

    for (Index = 0; Index < Coverage->TotalNumberOfCacheLines; Index += 2) {
        GpuLineHits = Coverage->SubsetHitsPerCacheLine[Index];
        if ((Index + 1) < Coverage->TotalNumberOfCacheLines) {
            GpuLineHits += Coverage->SubsetHitsPerCacheLine[Index + 1];
        }
        if (GpuLineHits > 0) {
            Coverage->NumberOfUsedGpuCacheLines++;
            if (Coverage->MaxAssignedPerGpuCacheLineCount < GpuLineHits) {
                Coverage->MaxAssignedPerGpuCacheLineCount = GpuLineHits;
            }
        }
    }

    if (Coverage->SubsetHitsPerGpuSector != NULL) {
        EffectiveVertices = Graph->NumberOfVertices
                                ? Graph->NumberOfVertices
                                : (Coverage->TotalNumberOfCacheLines *
                                   NUM_ASSIGNED_PER_CACHE_LINE);
        EffectiveGpuSectors =
            Coverage->TotalNumberOfGpuSectors
                ? Coverage->TotalNumberOfGpuSectors
                : ((EffectiveVertices + NUM_ASSIGNED_PER_GPU_SECTOR - 1) /
                   NUM_ASSIGNED_PER_GPU_SECTOR);
        GpuSectorCount = Coverage->SubsetHitsPerGpuSector;
        for (Index = 0; Index < EffectiveGpuSectors; Index++) {
            Count = *GpuSectorCount++;
            if (Count > 0) {
                Coverage->NumberOfUsedGpuSectors++;
                if (Coverage->MaxAssignedPerGpuSectorCount < Count) {
                    Coverage->MaxAssignedPerGpuSectorCount = Count;
                }
            }
            if (Count <
                ARRAYSIZE(Coverage->NumberOfAssignedPerGpuSectorCounts)) {
                Coverage->NumberOfAssignedPerGpuSectorCounts[Count]++;
            }
        }
    }

    return;

    //
    // We need the following Error: label in order to use the SEEDED_HASH()
    // and MASK_HASH() macros above.  As we've already solved the graph at
    // this point (and thus, all generated vertices were usable), we shouldn't
    // hit this point, so, PH_RAISE() if we do.
    //

Error:

    Result = PH_E_UNREACHABLE_CODE;
    PH_ERROR(GraphCalculateAssignedMemoryCoverageForKeysSubset_Error, Result);
    PH_RAISE(Result);

}


//
// Disable optimization for this routine to prevent grouping of the PH_RAISE()
// statements (i.e. such that you can't tell exactly what line triggered the
// exception).
//
// N.B. This would be better addressed by individual error codes for each
//      invariant failure.
//

#pragma optimize("", off)
VOID
VerifyMemoryCoverageInvariants(
    _In_ PGRAPH Graph,
    _In_ PASSIGNED_MEMORY_COVERAGE Coverage
    )
{

    ASSERT(!IsUsingAssigned16(Graph));

    //
    // Invariant check: the total number of assigned elements we observed
    // should be less than or equal to the number of vertices.
    //

    if (Coverage->TotalNumberOfAssigned > Graph->NumberOfVertices) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    //
    // Invariant check: the number of used plus number of empty should equal
    // the total for each element type.
    //

    if (Coverage->NumberOfUsedPages + Coverage->NumberOfEmptyPages !=
        Coverage->TotalNumberOfPages) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->NumberOfUsedLargePages + Coverage->NumberOfEmptyLargePages !=
        Coverage->TotalNumberOfLargePages) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->NumberOfUsedCacheLines + Coverage->NumberOfEmptyCacheLines !=
        Coverage->TotalNumberOfCacheLines) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->TotalNumberOfGpuSectors > 0 &&
        Coverage->NumberOfUsedGpuSectors + Coverage->NumberOfEmptyGpuSectors !=
            Coverage->TotalNumberOfGpuSectors) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->TotalNumberOfGpuCacheLines > 0 &&
        Coverage->NumberOfUsedGpuCacheLines +
                Coverage->NumberOfEmptyGpuCacheLines !=
            Coverage->TotalNumberOfGpuCacheLines) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    //
    // Invariant check: the last used element should be greater than or equal
    // to the first used element.
    //

    if (Coverage->LastPageUsed < Coverage->FirstPageUsed) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->LastLargePageUsed < Coverage->FirstLargePageUsed) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->LastCacheLineUsed < Coverage->FirstCacheLineUsed) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }
}

VOID
VerifyMemoryCoverage16Invariants(
    _In_ PGRAPH Graph,
    _In_ PASSIGNED16_MEMORY_COVERAGE Coverage
    )
{

    ASSERT(IsUsingAssigned16(Graph));

    //
    // Invariant check: the total number of assigned elements we observed
    // should be less than or equal to the number of vertices times 2.
    //

    if (Coverage->TotalNumberOfAssigned > (Graph->NumberOfVertices << 1)) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    //
    // Invariant check: the number of used plus number of empty should equal
    // the total for each element type.
    //

    if (Coverage->NumberOfUsedPages + Coverage->NumberOfEmptyPages !=
        Coverage->TotalNumberOfPages) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->NumberOfUsedLargePages + Coverage->NumberOfEmptyLargePages !=
        Coverage->TotalNumberOfLargePages) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->NumberOfUsedCacheLines + Coverage->NumberOfEmptyCacheLines !=
        Coverage->TotalNumberOfCacheLines) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->TotalNumberOfGpuSectors > 0 &&
        Coverage->NumberOfUsedGpuSectors + Coverage->NumberOfEmptyGpuSectors !=
            Coverage->TotalNumberOfGpuSectors) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->TotalNumberOfGpuCacheLines > 0 &&
        Coverage->NumberOfUsedGpuCacheLines +
                Coverage->NumberOfEmptyGpuCacheLines !=
            Coverage->TotalNumberOfGpuCacheLines) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    //
    // Invariant check: the last used element should be greater than or equal
    // to the first used element.
    //

    if (Coverage->LastPageUsed < Coverage->FirstPageUsed) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->LastLargePageUsed < Coverage->FirstLargePageUsed) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (Coverage->LastCacheLineUsed < Coverage->FirstCacheLineUsed) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }
}
#pragma optimize("", on)

// Called under the best-graph critical section when a new winner is retained.
PGRAPH
GraphGetReplacementForNewBest(
    _In_ PGRAPH Graph,
    _In_opt_ PGRAPH PreviousBest
    )
{
    PGRAPH NextGraph;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;

#ifdef PH_USE_CUDA
    if (IsCuGraph(Graph)) {
        // Each CUDA worker owns two graphs on one solve stream.  Another
        // worker may still be using the previous winner's stream.
        if (PreviousBest && !IsCuGraph(PreviousBest)) {
            ASSERT(Context->SpareGraph == NULL);
            Context->SpareGraph = PreviousBest;
        }
        NextGraph = (Graph == Graph->CuHostGraph ?
                     Graph->CuHostSpareGraph : Graph->CuHostGraph);
        ASSERT(NextGraph != NULL);
        ASSERT(NextGraph->CuSolveContext == Graph->CuSolveContext);
        NextGraph->Flags.IsSpare = FALSE;
        return NextGraph;
    }
#endif

    // A displaced CPU winner is available immediately.  When the winner
    // was on a GPU, the CPU spare was left in the context for this worker.
    if (PreviousBest && !IsCuGraph(PreviousBest)) {
        ASSERT(Context->SpareGraph == NULL);
        return PreviousBest;
    }
    NextGraph = Context->SpareGraph;
    ASSERT(NextGraph != NULL);
    Context->SpareGraph = NULL;
    if (IsSpareGraph(NextGraph)) {
        NextGraph->Flags.IsSpare = FALSE;
    }
    return NextGraph;
}

static
HRESULT
GraphFinalizeCandidate(
    _Inout_ PGRAPH Graph,
    _In_ BOOLEAN Deferred,
    _In_ BOOLEAN Winner,
    _In_ BOOLEAN Equal,
    _Out_ PBOOLEAN Notify
    )
/*++

Routine Description:

    Keep the winner lock until assignment and coverage are complete.
    This confines the extra work to promotions without exposing a
    partially assigned graph to a competing worker.

    A traced tie needs the same coverage as a winner.  Only the
    general Found event needs that information for arbitrary losers.

--*/
{
    HRESULT Result;
    PENDPOINT_SCRATCH_STATE State;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type;

    //
    // Decide once whether to prepare and report this candidate.  A
    // provider attaching after this point must not see a graph that
    // skipped assignment or elapsed-time sampling.
    //

    *Notify = (Winner || EventEnabledGraphFoundEvent() ||
               (Equal &&
                (EventEnabledGraphFoundEqualBestEvent() ||
                 EventEnabledGraphMemoryCoverageCacheLineCountsEvent())));
    if (Deferred && *Notify) {
        Result = Graph->Vtbl->Assign(Graph);
        if (FAILED(Result)) {
            return Result;
        }
        //
        // Only skip the endpoint passes during this specific call.  The
        // regular coverage routine still computes all assigned metrics.
        //

        Type = Graph->Context->BestCoverageType;
        State = GraphEndpointScratchState(Graph);
        if (State) {
            if (Graph->Context->BestGraphShortlistCount ||
                Type == BestCoverageTypeHighestHardwareLocalityScoreId ||
                Type == BestCoverageTypeLowestHardwareLocalityScoreId) {
                State->ReuseSummary = TRUE;
            } else if (
                Type == BestCoverageTypeLowestWindowedEndpointCacheLinesId ||
                Type == BestCoverageTypeHighestWindowedEndpointCacheLinesId ||
                GraphBreaksWindowTies(Type)
            ) {
                State->StagedWindowMean = (IsUsingAssigned16(Graph) ?
                    Graph->Assigned16MemoryCoverage.WindowedEndpointCacheLines :
                    Graph->AssignedMemoryCoverage.WindowedEndpointCacheLines);
            }
        }
        if (State && (Type == BestCoverageTypeLowestWindowedEndpointPagesId ||
                      Type == BestCoverageTypeHighestWindowedEndpointPagesId)) {
            State->StagedWindowPages = (IsUsingAssigned16(Graph) ?
                Graph->Assigned16MemoryCoverage.WindowedEndpointPages :
                Graph->AssignedMemoryCoverage.WindowedEndpointPages);
        }
        if (State && (Type == BestCoverageTypeLowestSimulatedDtlbMissesId ||
                      Type == BestCoverageTypeHighestSimulatedDtlbMissesId)) {
            State->StagedMissesPlusOne = 1 + (IsUsingAssigned16(Graph) ?
                Graph->Assigned16MemoryCoverage.SimulatedDtlbMisses :
                Graph->AssignedMemoryCoverage.SimulatedDtlbMisses);
        }
        GraphCalculateSolvedCoverage(Graph);
        if (State) {
            State->ReuseSummary = FALSE;
            State->StagedWindowMean = 0.0;
            State->StagedWindowPages = 0.0;
            State->StagedMissesPlusOne = 0;
        }
    }

    if (Winner && !Graph->SolvedTime.AsULongLong) {
        return GraphCaptureSolvedTime(Graph);
    }
    return S_OK;
}

//
// A worker may finish peeling after a peer has closed ranking.
// Preserve the winner and tie count under the winner lock.
// Other stops, including a solution cap, still drain admitted draws.
//

FORCEINLINE
BOOLEAN
GraphRankingClosed(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    if (!StopSolving(Context) || Context->FixedAttempts ||
        !GraphRetainsCpuWinner(Context)) {
        return FALSE;
    }

    return ((Context->MaxNumberOfEqualBestGraphs &&
             Context->CurrentBestGraphEqualCount >=
                 Context->MaxNumberOfEqualBestGraphs) ||
            (Context->BestCoverageAttempts &&
             !IsLookingForBestCoverageTargetValue(Context) &&
             (ULONGLONG)Context->NewBestGraphCount >=
                 Context->BestCoverageAttempts));
}

GRAPH_REGISTER_SOLVED GraphRegisterSolved;

_Use_decl_annotations_
HRESULT
GraphRegisterSolved(
    PGRAPH Graph,
    PGRAPH *NewGraphPointer
    )
{
    return GraphRegisterSolvedCore(Graph, NewGraphPointer, FALSE);
}

static
HRESULT
GraphRegisterSolvedCore(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraphPointer,
    _In_ BOOLEAN Deferred
    )
/*++

Routine Description:

    Attempts to register a solved graph with a context if the graph's memory
    coverage is the best that's been encountered so far.

Arguments:

    Graph - Supplies a pointer to the solved graph to register.

    NewGraphPointer - Supplies the address of a variable which will receive the
        address of a new graph instance to be used for solving if the routine
        returns PH_S_USE_NEW_GRAPH_FOR_SOLVING.

    Deferred - TRUE if only the endpoint predicate has been evaluated.

Return Value:

    PH_S_CONTINUE_GRAPH_SOLVING - Continue graph solving with the current graph.

    PH_S_USE_NEW_GRAPH_FOR_SOLVING - Continue graph solving but use the graph
        returned via the NewGraphPointer parameter.

    PH_S_GRAPH_SOLVING_STOPPED - The context indicated that graph solving was
        to stop (due to a best solution already being found, or a limit being
        hit, for example).  No graph registration is performed in this instance.

--*/
{
    HRESULT Result;
    BOOLEAN HasLimit = FALSE;
    BOOLEAN Notify;
    BOOLEAN RankingClosed = FALSE;
    BOOLEAN IsLowestComparator = FALSE;
    BOOLEAN FoundBestGraph = FALSE;
    BOOLEAN StopGraphSolving = FALSE;
    BOOLEAN FoundEqualBestGraph = FALSE;
    BOOLEAN IsCoverageValueDouble;
    BOOLEAN IsSlopeCoverageType;
    ULONG Index;
    ULONG EqualCount = 0;
    ULONG BestGraphIndex = 0;
    ULONGLONG TargetValue = 0;
    ULONGLONG CoverageValue = 0;
    ULONGLONG BestCoverageValue = 0;
    ULONGLONG CoverageLimit = 0;
    BOOLEAN UsingEmittedAssigned16 = FALSE;
    DOUBLE TargetValueAsDouble = 0.0;
    DOUBLE CoverageValueAsDouble = 0.0;
    DOUBLE BestCoverageValueAsDouble = 0.0;
    LONG EqualBestGraphIndex = 0;
    LONGLONG Attempt;
    PGRAPH BestGraph;
    PGRAPH PreviousBestGraph;
    ULONGLONG ElapsedMilliseconds;
    PBEST_GRAPH_INFO BestGraphInfo = NULL;
    PPERFECT_HASH_CONTEXT Context;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED_MEMORY_COVERAGE BestCoverage = NULL;
    PASSIGNED_MEMORY_COVERAGE CurrentBestCoverage;
    PASSIGNED_MEMORY_COVERAGE PreviousBestCoverage;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType;

    C_ASSERT(sizeof(((PBEST_GRAPH_INFO)0)->Seeds) ==
             sizeof(((PGRAPH)0)->Seeds));

    ASSERT(!IsUsingAssigned16(Graph));

    //
    // Initialize aliases.
    //

    Context = Graph->Context;
    Coverage = &Graph->AssignedMemoryCoverage;
    CoverageType = Context->BestCoverageType;
    Attempt = (Deferred ? (LONGLONG)Graph->Attempt : Coverage->Attempt);
    IsCoverageValueDouble = DoesBestCoverageTypeUseDouble(CoverageType);

    //
    // Indicate continue graph solving unless we find a best graph, or reach
    // a fixed number of attempts.
    //

    Result = PH_S_CONTINUE_GRAPH_SOLVING;

    //
    // Enter the best graph critical section.
    //

    EnterCriticalSection(&Context->BestGraphCriticalSection);

    //
    // If there is no best graph currently set, proceed with setting it to
    // our current graph, then use the spare graph to continue solving.
    //

    BestGraph = Context->BestGraph;
    if (BestGraph) {
        ASSERT(Context->NewBestGraphCount > 0);
        if (GraphRankingClosed(Context)) {
            RankingClosed = TRUE;
            goto End;
        }
    } else {
        ASSERT(Context->NewBestGraphCount == 0);
        ASSERT(Context->FirstAttemptSolved == 0);
        FoundBestGraph = TRUE;
        goto End;
    }

    //
    // Initialize aliases to the previous best graph.
    //
    PreviousBestGraph = Context->BestGraph;
    PreviousBestCoverage = &PreviousBestGraph->AssignedMemoryCoverage;

    //
    // Define helper macros for reducing the amount of duplicate code we'd
    // otherwise have to copy-and-paste when we detect a best or equal-best
    // graph.
    //

#define FOUND_BEST_GRAPH() (FoundBestGraph = TRUE)

#define FOUND_EQUAL_BEST_GRAPH()                         \
    Context->EqualBestGraphCount++;                      \
    FoundEqualBestGraph = TRUE;                          \
    EqualBestGraphIndex = Context->NewBestGraphCount - 1

    //
    // If our coverage type is slope, we also want to factor in the intercept
    // and correlation coefficient; if we're presented with two equal slope
    // values, we want to consult the intercept and correlation coefficient as
    // well to try and break the tie.
    //

    IsSlopeCoverageType = (
        CoverageType == BestCoverageTypeLowestSlopeId ||
        CoverageType == BestCoverageTypeHighestSlopeId
    );

    if (IsSlopeCoverageType) {
        DOUBLE Slope;
        DOUBLE Intercept;
        DOUBLE CorrCoeff;
        DOUBLE PrevSlope;
        DOUBLE PrevIntercept;
        DOUBLE PrevCorrCoeff;

        Slope = Coverage->Slope;
        Intercept = Coverage->Intercept;
        CorrCoeff = Coverage->CorrelationCoefficient;
        PrevSlope = PreviousBestCoverage->Slope;
        PrevIntercept = PreviousBestCoverage->Intercept;
        PrevCorrCoeff = PreviousBestCoverage->CorrelationCoefficient;

        CoverageValueAsDouble = Slope;

        //
        // Helper macro to reduce duplicate code for lowest/highest slope
        // comparisons.
        //

#define IS_BEST_SLOPE(Comparator)                    \
    if (Slope Comparator PrevSlope) {                \
        FOUND_BEST_GRAPH();                          \
    } else if (Slope == PrevSlope) {                 \
        if (Intercept Comparator PrevIntercept) {    \
            FOUND_BEST_GRAPH();                      \
        } else if (Intercept == PrevIntercept) {     \
            if (CorrCoeff > PrevCorrCoeff) {         \
                FOUND_BEST_GRAPH();                  \
            } else if (CorrCoeff == PrevCorrCoeff) { \
                FOUND_EQUAL_BEST_GRAPH();            \
            }                                        \
        }                                            \
    }

        if (CoverageType == BestCoverageTypeLowestSlopeId) {
            IS_BEST_SLOPE(<);
        } else {
            IS_BEST_SLOPE(>);
        }

        goto End;
    }

    //
    // Determine if this graph has the "best" memory coverage and update the
    // best graph accordingly if so.
    //

#define EXPAND_AS_DETERMINE_IF_BEST_GRAPH(Name, Comparison, Comparator) \
    case BestCoverageType##Comparison##Name##Id:                        \
        CoverageValue = (IsCoverageValueDouble                          \
                             ? 0ULL                                     \
                             : (ULONGLONG)Coverage->Name);              \
        if (Coverage->Name Comparator PreviousBestCoverage->Name) {     \
            FOUND_BEST_GRAPH();                                         \
        } else if (Coverage->Name == PreviousBestCoverage->Name) {      \
            if (!GraphBreaksWindowTies(CoverageType) ||                 \
                Coverage->WindowedEndpointCacheLines ==                 \
                PreviousBestCoverage->WindowedEndpointCacheLines) {     \
                FOUND_EQUAL_BEST_GRAPH();                               \
            } else if (Coverage->WindowedEndpointCacheLines <           \
                       PreviousBestCoverage->WindowedEndpointCacheLines) { \
                FOUND_BEST_GRAPH();                                     \
            }                                                           \
        }                                                               \
        break;

    switch (CoverageType) {

        case BestCoverageTypeNullId:
        case BestCoverageTypeInvalidId:
            LeaveCriticalSection(&Context->BestGraphCriticalSection);
            PH_RAISE(PH_E_UNREACHABLE_CODE);
            break;

        BEST_COVERAGE_TYPE_TABLE_ENTRY(EXPAND_AS_DETERMINE_IF_BEST_GRAPH)

        default:
            Result = PH_E_INVALID_BEST_COVERAGE_TYPE_ID;
            break;
    }

    //
    // Intentional follow-on to End.
    //

End:

    if (!RankingClosed && Context->BestGraphShortlistCount) {
        GraphCheckShortlist(Graph, TRUE);
    }

    StopGraphSolving = RankingClosed;
    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        PH_RAISE(Result);
    }

    Result = GraphFinalizeCandidate(Graph,
                                    Deferred,
                                    FoundBestGraph,
                                    FoundEqualBestGraph,
                                    &Notify);
    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        return Result;
    }
    ElapsedMilliseconds = (Notify ?
                           GetTickCount64() - Context->StartMilliseconds : 0);
    Result = PH_S_CONTINUE_GRAPH_SOLVING;

    if (FoundEqualBestGraph) {

        //
        // If this graph was found to be equal to the current best graph, update
        // the existing best graph info's equal count.
        //

        ASSERT(!FoundBestGraph);
        ASSERT(EqualBestGraphIndex >= 0);

        EqualCount = ++Context->CurrentBestGraphEqualCount;
        if (EqualBestGraphIndex < MAX_BEST_GRAPH_INFO) {
            Context->BestGraphInfo[EqualBestGraphIndex].EqualCount = EqualCount;
        }

        //
        // If we've hit the maximum number of equal graphs, we can stop solving.
        //

        if (Context->MaxNumberOfEqualBestGraphs > 0 &&
            Context->MaxNumberOfEqualBestGraphs <= EqualCount)
        {
            StopGraphSolving = TRUE;
        }


    } else if (FoundBestGraph) {

        PreviousBestGraph = Context->BestGraph;
        if (PreviousBestGraph == NULL) {
            Context->FirstAttemptSolved = Graph->Attempt;
        }
        *NewGraphPointer = GraphGetReplacementForNewBest(Graph,
                                                       PreviousBestGraph);
        BestGraph = Context->BestGraph = Graph;
        BestGraphIndex = Context->NewBestGraphCount++;
        Result = PH_S_USE_NEW_GRAPH_FOR_SOLVING;
        Context->CurrentBestGraphEqualCount = 0;

        Graph->AssignedMemoryCoverage.BestGraphNumber = BestGraphIndex + 1;

        //
        // If we're still within the limits for the maximum number of best
        // graphs (captured within our context), then use the relevant element
        // from that array.
        //

        if (BestGraphIndex < MAX_BEST_GRAPH_INFO) {

            BestGraphInfo = &Context->BestGraphInfo[BestGraphIndex];

            //
            // Invariant check: address of BestGraphInfo element in the array
            // should be less than the address of next element in the struct
            // (the LowMemoryEvent handle).
            //

            ASSERT((ULONG_PTR)(BestGraphInfo) <
                   (ULONG_PTR)(&Context->LowMemoryEvent));

            //
            // Initialize the pointer to the best graph info's copy of the
            // coverage structure; we can copy this over outside the critical
            // section.
            //

            BestCoverage = &BestGraphInfo->Coverage;

            //
            // Capture the value used to determine that this graph was the best.
            //

#define EXPAND_AS_SAVE_BEST_GRAPH_VALUE(Name, Comparison, Comparator) \
        case BestCoverageType##Comparison##Name##Id:                      \
            BestGraphInfo->Value = (IsCoverageValueDouble                 \
                                        ? 0ULL                            \
                                        : (ULONGLONG)Coverage->Name);     \
            BestGraphInfo->ValueAsDouble = (DOUBLE)Coverage->Name;        \
            break;

            switch (CoverageType) {

                case BestCoverageTypeNullId:
                case BestCoverageTypeInvalidId:
                    LeaveCriticalSection(&Context->BestGraphCriticalSection);
                    PH_RAISE(PH_E_UNREACHABLE_CODE);
                    break;

                BEST_COVERAGE_TYPE_TABLE_ENTRY(EXPAND_AS_SAVE_BEST_GRAPH_VALUE)

                default:
                    Result = PH_E_INVALID_BEST_COVERAGE_TYPE_ID;
                    break;
            }
        }
    }

    //
    // Determine if we've found sufficient "best" graphs whilst we still have
    // the critical section acquired (as NewBestGraphCount is protected by it).
    //

    if (Context->BestCoverageAttempts &&
        !IsLookingForBestCoverageTargetValue(Context) && !StopGraphSolving) {
        StopGraphSolving = (
            (ULONGLONG)Context->NewBestGraphCount >=
            Context->BestCoverageAttempts
        );
    }

    //
    // Update the solutions found ratio while holding the critical section.
    //

    UpdateRunningSolutionsFoundRatio(Context);

    //
    // Any failure code at this point is a critical internal invariant failure.
    //

    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        PH_RAISE(Result);
    }

    //
    // If we found a new best graph, BestCoverage will be non-NULL.
    //

    if (BestCoverage != NULL) {

        //
        // Copy the coverage, attempt, elapsed milliseconds and seeds.
        //

        CopyCoverage(BestCoverage, Coverage);

        BestGraphInfo->Attempt = Attempt;
        BestGraphInfo->ElapsedMilliseconds = ElapsedMilliseconds;

        ASSERT(BestGraphInfo != NULL);

        for (Index = 0; Index < Graph->NumberOfSeeds; Index++) {
            BestGraphInfo->Seeds[Index] = Graph->Seeds[Index];
        }

    }

    //
    // Capture the comparator direction, this graph's predicate values (for ETW
    // and target evaluation), and the active best graph's predicate value and
    // bounds while still holding BestGraphCriticalSection so a losing worker
    // never reads a displaced and recycled BestGraph.
    //

    CurrentBestCoverage = &BestGraph->AssignedMemoryCoverage;

#define EXPAND_AS_DETERMINE_IF_LOWEST(Name, Comparison, Comparator)       \
    case BestCoverageType##Comparison##Name##Id:                          \
        IsLowestComparator = (0 Comparator 1);                            \
        CoverageValue = (IsCoverageValueDouble                            \
                             ? 0ULL                                       \
                             : (ULONGLONG)Coverage->Name);                \
        CoverageValueAsDouble = (DOUBLE)Coverage->Name;                   \
        BestCoverageValue = (IsCoverageValueDouble                        \
                                 ? 0ULL                                   \
                                 : (ULONGLONG)CurrentBestCoverage->Name); \
        BestCoverageValueAsDouble = (DOUBLE)CurrentBestCoverage->Name;    \
        break;

    switch (CoverageType) {

        case BestCoverageTypeNullId:
        case BestCoverageTypeInvalidId:
            LeaveCriticalSection(&Context->BestGraphCriticalSection);
            PH_RAISE(PH_E_UNREACHABLE_CODE);
            break;

        BEST_COVERAGE_TYPE_TABLE_ENTRY(EXPAND_AS_DETERMINE_IF_LOWEST)

        default:
            Result = PH_E_INVALID_BEST_COVERAGE_TYPE_ID;
            break;
    }

    //
    // Any failure code at this point is a critical internal invariant failure.
    //

    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        PH_RAISE(Result);
    }

    if (FoundBestGraph) {
        GraphPublishBestValue(Graph,
                              BestCoverageValue,
                              BestCoverageValueAsDouble);
    }

    //
    // Evaluate endpoint-locality optimum bounds first (including one-line
    // tables where even floating-point endpoint scores are constant), then
    // skip integer floor/ceiling checks for floating-point predicates.
    //

    if (!StopGraphSolving &&
        HasReachedOptimalEndpointCoverageBound(
            BestGraph,
            CurrentBestCoverage->TotalNumberOfCacheLines,
            FALSE,
            CoverageType,
            BestCoverageValue,
            BestCoverageValueAsDouble)) {
        StopGraphSolving = TRUE;
    }

    if (StopGraphSolving || IsCoverageValueDouble ||
        CoverageType == BestCoverageTypeLowestSimulatedDtlbMissesId) {
        goto SkipComparatorCheck;
    }

    if (IsLowestComparator) {

        //
        // The comparator is "lowest"; if the best value we found was zero, then
        // indicate stop solving, as we'll never be able to get lower than this.
        //

        if (BestCoverageValue == 0) {
            StopGraphSolving = TRUE;
        }

    } else {

        //
        // For highest comparisons, things are a little trickier, as we need to
        // know what is the maximum value to compare things against.  This info
        // isn't available from the X-macro, nor is it applicable to all types,
        // so, the following switch construct extracts limits manually.
        //

        HasLimit = FALSE;
        UsingEmittedAssigned16 = (
            Context->Table != NULL &&
            Context->Table->State.UsingAssigned16 != FALSE
        );

        //
        // Disable "enum not handled in switch statement" warning.
        //
        //      warning C4061: enumerator 'TableCreateParameterNullId' in switch
        //                     of enum 'PERFECT_HASH_TABLE_CREATE_PARAMETER_ID'
        //                     is not explicitly handled by a case label
        //

#pragma warning(push)
#pragma warning(disable: 4061)

        switch (CoverageType) {

            case BestCoverageTypeNullId:
            case BestCoverageTypeInvalidId:
                LeaveCriticalSection(&Context->BestGraphCriticalSection);
                PH_RAISE(PH_E_UNREACHABLE_CODE);
                break;

            case BestCoverageTypeHighestNumberOfEmptyCacheLinesId:
                HasLimit = TRUE;
                CoverageLimit = (
                    (Graph->NumberOfKeys >= 2 &&
                     CurrentBestCoverage->TotalNumberOfCacheLines > 0)
                        ? (CurrentBestCoverage->TotalNumberOfCacheLines - 1)
                        : CurrentBestCoverage->TotalNumberOfCacheLines
                );
                break;

            case BestCoverageTypeHighestNumberOfEmptyGpuSectorsId:
                HasLimit = TRUE;
                CoverageLimit = (
                    (Graph->NumberOfKeys >= 2 &&
                     CurrentBestCoverage->TotalNumberOfGpuSectors > 0)
                        ? (CurrentBestCoverage->TotalNumberOfGpuSectors - 1)
                        : CurrentBestCoverage->TotalNumberOfGpuSectors
                );
                break;

            case BestCoverageTypeHighestNumberOfEmptyGpuCacheLinesId:
                HasLimit = TRUE;
                CoverageLimit = (
                    (Graph->NumberOfKeys >= 2 &&
                     CurrentBestCoverage->TotalNumberOfGpuCacheLines > 0)
                        ? (CurrentBestCoverage->TotalNumberOfGpuCacheLines - 1)
                        : CurrentBestCoverage->TotalNumberOfGpuCacheLines
                );
                break;

            case BestCoverageTypeHighestNumberOfUsedGpuSectorsId:
                HasLimit = (CurrentBestCoverage->TotalNumberOfGpuSectors > 0);
                CoverageLimit = CurrentBestCoverage->TotalNumberOfGpuSectors;
                break;

            case BestCoverageTypeHighestNumberOfGpuSectorsUsedByKeysSubsetId:
                HasLimit = (CurrentBestCoverage->TotalNumberOfGpuSectors > 0);
                CoverageLimit = CurrentBestCoverage->TotalNumberOfGpuSectors;
                if (Context->KeysSubset != NULL &&
                    2ULL * (ULONGLONG)Context->KeysSubset->NumberOfValues <
                        CoverageLimit) {
                    CoverageLimit =
                        2ULL * (ULONGLONG)Context->KeysSubset->NumberOfValues;
                }
                break;

            case BestCoverageTypeHighestNumberOfUsedGpuCacheLinesId:
                HasLimit = (
                    CurrentBestCoverage->TotalNumberOfGpuCacheLines > 0
                );
                CoverageLimit = CurrentBestCoverage->TotalNumberOfGpuCacheLines;
                break;

            case BestCoverageTypeHighestNumberOfGpuCacheLinesUsedByKeysSubsetId:
                HasLimit = (
                    CurrentBestCoverage->TotalNumberOfGpuCacheLines > 0
                );
                CoverageLimit = CurrentBestCoverage->TotalNumberOfGpuCacheLines;
                if (Context->KeysSubset != NULL &&
                    2ULL * (ULONGLONG)Context->KeysSubset->NumberOfValues <
                        CoverageLimit) {
                    CoverageLimit =
                        2ULL * (ULONGLONG)Context->KeysSubset->NumberOfValues;
                }
                break;

            case BestCoverageTypeHighestMaxAssignedPerCacheLineCountId:
                HasLimit = TRUE;
                CoverageLimit = 16;
                break;

            case BestCoverageTypeHighestMaxAssignedPerGpuSectorCountId:
                HasLimit = TRUE;
                CoverageLimit = (UsingEmittedAssigned16 ? 16 : 8);
                break;

            case BestCoverageTypeHighestMaxAssignedPerGpuCacheLineCountId:
                HasLimit = TRUE;
                CoverageLimit = (UsingEmittedAssigned16 ? 64 : 32);
                break;

            default:
                break;
        }

#pragma warning(pop)

        if (HasLimit) {
            if (BestCoverageValue >= CoverageLimit) {
                StopGraphSolving = TRUE;
            }
        }
    }

    //
    // Intentional follow-on to SkipComparatorCheck.
    //

SkipComparatorCheck:

    //
    // FixedAttempts trumps everything else.  We handle stopping graph solving
    // when FixedAttempts is active in GraphReset(), though, so there's nothing
    // more to do here.
    //

    if (Context->FixedAttempts > 0) {
        StopGraphSolving = FALSE;
    }

    //
    // The limiting solution always reaches registration, even if it
    // loses.  Give it a chance to win before honoring the solution cap.
    //

    if (GraphReachedSolutionLimit(Graph)) {
        StopGraphSolving = TRUE;
    }

    //
    // If we found a best graph and have been told to look for a target value,
    // check whether our coverage value meets the target criteria even if the
    // theoretical floor/ceiling check above also set StopGraphSolving so
    // BestCoverageTargetValueFound reflects reaching an exact boundary target.
    //

    if ((FoundBestGraph != FALSE) &&
        IsLookingForBestCoverageTargetValue(Context)) {

        if (IsCoverageValueDouble) {
            ASSERT(BestCoverageTargetValueIsDouble(Context));
            TargetValueAsDouble = Context->BestCoverageTargetValue.AsDouble;
            if (IsLowestComparator) {
                if (CoverageValueAsDouble <= TargetValueAsDouble) {
                    Context->State.BestCoverageTargetValueFound = TRUE;
                    StopGraphSolving = TRUE;
                }
            } else {
                if (CoverageValueAsDouble >= TargetValueAsDouble) {
                    Context->State.BestCoverageTargetValueFound = TRUE;
                    StopGraphSolving = TRUE;
                }
            }
        } else {
            ASSERT(!BestCoverageTargetValueIsDouble(Context));
            TargetValue = Context->BestCoverageTargetValue.AsULongLong;
            if (IsLowestComparator) {
                if (CoverageValue <= TargetValue) {
                    Context->State.BestCoverageTargetValueFound = TRUE;
                    StopGraphSolving = TRUE;
                }
            } else {
                if (CoverageValue >= TargetValue) {
                    Context->State.BestCoverageTargetValueFound = TRUE;
                    StopGraphSolving = TRUE;
                }
            }
        }
    }

    if (StopGraphSolving && !RankingClosed) {
        Context->State.RankingStopped = TRUE;
        SetStopSolving(Context);
    }

    LeaveCriticalSection(&Context->BestGraphCriticalSection);

    if (StopGraphSolving) {

        //
        // Submit the finished threadpool work regardless of whether or
        // not a graph was found.  The finished callback will set the
        // appropriate success or failure events after waiting for all
        // the graph contexts to finish and then assessing the context.
        //

        if (!RankingClosed) {
            SubmitThreadpoolWork(Context->FinishedWork);
        }

        //
        // Clear the caller's NewGraphPointer, as we're not going to be doing
        // any more graph solving.
        //

        *NewGraphPointer = NULL;

        //
        // Return graph solving stopped.
        //

        Result = PH_S_GRAPH_SOLVING_STOPPED;
    }

    if (!Notify) {
        ASSERT(!FoundBestGraph);
        return Result;
    }

    //
    // Emit the relevant ETW event.  (We use different ETW events for graph
    // found, found equal best, and found new best, because they occur at very
    // different frequencies, and have separate ETW keywords (to facilitate
    // isolation of just the specific event you're interested in).
    //

    if (FoundBestGraph != FALSE) {
        EVENT_WRITE_GRAPH_FOUND(FoundNewBest);
        GraphCalculateMemoryCoverageCacheLineCounts(Graph);
    } else if (FoundEqualBestGraph != FALSE) {
        EVENT_WRITE_GRAPH_FOUND(FoundEqualBest);
        GraphCalculateMemoryCoverageCacheLineCounts(Graph);
    }

    EVENT_WRITE_GRAPH_FOUND(Found);

    if (FoundBestGraph != FALSE && (Result == PH_S_USE_NEW_GRAPH_FOR_SOLVING)) {
        if (!SetEvent(Context->NewBestGraphFoundEvent)) {
            SYS_ERROR(SetEvent);
            Result = PH_E_SYSTEM_CALL_FAILED;
        }
    }

    return Result;
}


_Use_decl_annotations_
HRESULT
GraphRegisterSolvedNoBestCoverage(
    PGRAPH Graph,
    PGRAPH *NewGraphPointer
    )
/*++

Routine Description:

    This is a vastly-simplified version of GraphRegisterSolved() that is called
    when we're in FixedAttempts solving mode (which is useful for benchmarking).
    Its main job is to mimic the local variables in the aforementioned routine
    and call `EVENT_WRITE_GRAPH_FOUND(Found)` in order to ensure an ETW event
    is emitted.

    In order to keep all the downstream machinery working (like verification and
    table testing), we register the first graph we find as the "best".

Arguments:

    Graph - Supplies a pointer to the solved graph to register.

    NewGraphPointer - Supplies the address of a variable which will receive the
        address of a new graph instance to be used for solving if the routine
        returns PH_S_USE_NEW_GRAPH_FOR_SOLVING.

Return Value:

    PH_S_CONTINUE_GRAPH_SOLVING - Continue graph solving with the current graph.

    PH_S_USE_NEW_GRAPH_FOR_SOLVING - Continue graph solving but use the graph
        returned via the NewGraphPointer parameter.

    PH_S_GRAPH_SOLVING_STOPPED - The context indicated that graph solving was
        to stop (due to the target number of solutions being found).

--*/
{
    HRESULT Result;
    PGRAPH SpareGraph = NULL;
    BOOLEAN FoundBestGraph = FALSE;
    BOOLEAN StopGraphSolving = FALSE;
    BOOLEAN FoundEqualBestGraph = FALSE;
    BOOLEAN IsCoverageValueDouble = FALSE;
    ULONG EqualCount = 0;
    ULONG CoverageValue = 0;
    DOUBLE CoverageValueAsDouble = 0.0;
    LONGLONG Attempt;
    ULONGLONG ElapsedMilliseconds;
    PPERFECT_HASH_CONTEXT Context;
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType;

    ASSERT(!IsUsingAssigned16(Graph));

    //
    // Initialize aliases.
    //

    Context = Graph->Context;
    Coverage = &Graph->AssignedMemoryCoverage;
    CoverageType = Context->BestCoverageType;
    Attempt = Coverage->Attempt;
    ElapsedMilliseconds = GetTickCount64() - Context->StartMilliseconds;

    //
    // Indicate continue graph solving by default.
    //

    Result = PH_S_CONTINUE_GRAPH_SOLVING;

    //
    // Unranked searches keep the first winner for the generation.
    // Its published geometry suffices.  Never read the pointer here.
    //

    if (PhLoadSolverCounter(&Context->BestGraphShadowGeometry)) {
        goto CheckLimit;
    }

    EnterCriticalSection(&Context->BestGraphCriticalSection);

    //
    // If there is no best graph currently set, proceed with setting it to
    // our current graph, then use the spare graph to continue solving.
    //

    if (Context->BestGraph == NULL) {
        ASSERT(Context->NewBestGraphCount == 0);
        ASSERT(Context->FirstAttemptSolved == 0);
        if (!Graph->SolvedTime.AsULongLong) {
            Result = GraphCaptureSolvedTime(Graph);
            if (FAILED(Result)) {
                LeaveCriticalSection(&Context->BestGraphCriticalSection);
                return Result;
            }
        }
        SpareGraph = Context->SpareGraph;
        Context->BestGraph = Graph;
        FoundBestGraph = TRUE;
        Coverage->BestGraphNumber = ++Context->NewBestGraphCount;
        Context->FirstAttemptSolved = Graph->Attempt;

        if (IsCuGraph(Graph) && CHM02_NEEDS_SPARE_GRAPHS(Context)) {
            SpareGraph = GraphGetReplacementForNewBest(Graph, NULL);
            Result = PH_S_USE_NEW_GRAPH_FOR_SOLVING;
        } else if (SpareGraph != NULL) {
            ASSERT(IsSpareGraph(SpareGraph));
            SpareGraph->Flags.IsSpare = FALSE;
            Context->SpareGraph = NULL;
            Result = PH_S_USE_NEW_GRAPH_FOR_SOLVING;
        } else {
            //
            // The legacy invariant is that a spare graph exists whenever we
            // want to keep solving after capturing the first solved graph.
            // The current Chm02 CUDA correctness path can legitimately run
            // without a spare graph under the covered single-graph settings,
            // in which case we preserve the solved graph by stopping.
            //
            if (IsCuGraph(Graph)) {
                StopGraphSolving = TRUE;
                Result = PH_S_STOP_GRAPH_SOLVING;
            } else {
                ASSERT(SpareGraph != NULL);
            }
        }

        GraphStoreSolverValue(&Context->BestGraphShadowGeometry,
                              GraphShadowGeometry(Graph));
    }

    //
    // Leave the critical section and complete processing.
    //

    LeaveCriticalSection(&Context->BestGraphCriticalSection);

CheckLimit:

    if (GraphReachedSolutionLimit(Graph) ||
        (Context->AlgorithmId == PerfectHashChm02AlgorithmId &&
         Context->TargetNumberOfSolutions &&
         Graph->SolutionNumber >= Context->TargetNumberOfSolutions)) {
        StopGraphSolving = TRUE;
    }

    if (StopGraphSolving) {
        PerfectHashContextEndSolveTimers(Context);
        SetStopSolving(Context);
        Result = PH_S_STOP_GRAPH_SOLVING;
    } else if (FoundBestGraph) {

        //
        // We only want to update the new graph pointer if we're using a new
        // graph for solving, otherwise, a downstream assertion will trip.
        //

        ASSERT(Result == PH_S_USE_NEW_GRAPH_FOR_SOLVING);
        ASSERT(SpareGraph != NULL);
        *NewGraphPointer = SpareGraph;
    }

    EVENT_WRITE_GRAPH_FOUND(Found);

    return Result;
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

    Limit = (Context->FixedAttempts ?
             Context->FixedAttempts : Context->MaxAttempts);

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
        // success or failure.  For projected keys the callback itself
        // already performs this step. If a late callback skips the
        // loop, the last callback finalizes any completed timed budget.
        //

        if (--Context->RemainingBestGraphWorkers == 0 &&
            !(Context->Table->Keys &&
              Context->Table->Keys->State.HasNewProjection) &&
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
    Graph->EdgeModulus = Table->IndexModulus;
    Graph->VertexModulus = Table->HashModulus;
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

    if (TableCreateFlags.UseOriginalSeededHashRoutines != FALSE) {

        //
        // Invariant check: if original seeded hash routines are requested,
        // GraphImpl must be 1.
        //

        ASSERT(Graph->Impl == 1);
        Graph->Vtbl->AddKeys = GraphAddKeysOriginalSeededHashRoutines;
        Graph->Vtbl->Verify = GraphVerifyOriginalSeededHashRoutines;
    }

    switch (Graph->Impl) {
        case 1:
            ASSERT(!IsUsingAssigned16(Graph));

            Graph->Vtbl->IsAcyclic = GraphIsAcyclic;
            Graph->Vtbl->Assign = GraphAssign;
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

#define ALLOC_ARRAY(Name, Type)                     \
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

    ALLOC_ARRAY(Order, PLONG);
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
        Graph->Flags.UsingPackedVertices3 = (
            Table->AlgorithmId == PerfectHashChm01AlgorithmId &&
            !IsUsingAssigned16(Graph) &&
            Graph->NumberOfKeys < (1u << 24)
        );
        ALLOC_ARRAY(Vertices3, PVERTEX3);

        //
        // N.B. We don't do `ALLOC_ARRAY(Edges3, PEDGE3);` as it's handled by
        //      the code block below (via VertexPairs allocation).
        //
    }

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

    if ((Context->Table->Keys &&
         Context->Table->Keys->State.HasNewProjection) ||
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
// Called by the last projected or retained Chm01 worker. All admitted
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

//
// Implementations on the 16-bit hash/assigned impls.
//

GRAPH_VERIFY GraphVerify16;

_Use_decl_annotations_
HRESULT
GraphVerify16(
    PGRAPH Graph
    )
/*++

Routine Description:

    Verify a solved graph is working correctly using the 16-bit "Ex" hash
    routines.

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
    EDGE16 Edge;
    PEDGE Edges;
    ULONG Bit;
    ULONG Index;
    ULONG PrevIndex;
    USHORT HashMask;
    USHORT IndexMask;
    PULONG Values = NULL;
    VERTEX16 Vertex1;
    VERTEX16 Vertex2;
    VERTEX16 PrevVertex1;
    VERTEX16 PrevVertex2;
    PVERTEX16 Assigned;
    PGRAPH_INFO Info;
    ULONG NumberOfKeys;
    ULONG NumberOfAssignments;
    ULONG Collisions = 0;
    ULONG_INTEGER Hash;
    ULONG_INTEGER PrevHash;
    HRESULT Result = S_OK;
    PALLOCATOR Allocator;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_CONTEXT Context;

    ASSERT(IsUsingAssigned16(Graph));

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
    HashMask = (USHORT)Table->HashMask;
    IndexMask = (USHORT)Table->IndexMask;
    Allocator = Graph->Allocator;
    NumberOfKeys = Graph->NumberOfKeys;
    Edges = Keys = (PKEY)Table->Keys->KeyArrayBaseAddress;
    Assigned = Graph->Assigned16;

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

        Hash.LongPart = PhChm01HashPair16(Table,
                                          Key,
                                          &Graph->FirstSeed,
                                          HashMask);

        ASSERT(Hash.LongPart);
        ASSERT(Hash.HighPart != Hash.LowPart);

        //
        // Extract the individual vertices.
        //

        Vertex1 = Assigned[Hash.LowPart];
        Vertex2 = Assigned[Hash.HighPart];

        //
        // Calculate the index by adding the assigned values together.
        //

        Index = (USHORT)((Vertex1 + Vertex2) & IndexMask);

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

            PrevHash.LongPart = PhChm01HashPair16(Table,
                                                  PreviousKey,
                                                  &Graph->FirstSeed,
                                                  HashMask);

            PrevVertex1 = Assigned[PrevHash.LowPart];
            PrevVertex2 = Assigned[PrevHash.HighPart];

            PrevIndex = (ULONG)((PrevVertex1 + PrevVertex2) & IndexMask);

            Collisions++;

        }

        //
        // Set the bit and store this key in the underlying values array.
        //

        SetGraphBit(AssignedBitmap, Bit);
        Values[Index] = Key;

    }

    NumberOfAssignments = Rtl->RtlNumberOfSetBits(&Graph->AssignedBitmap);

    if (Collisions) {
        Result = PH_E_COLLISIONS_ENCOUNTERED_DURING_GRAPH_VERIFICATION;
        goto Error;
    }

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

VOID
VerifyMemoryCoverage16Invariants(
    _In_ PGRAPH Graph,
    _In_ PASSIGNED16_MEMORY_COVERAGE Coverage
    );

static
VOID
GraphCalculateEndpointLocalityCoverage16(
    _In_ PGRAPH Graph,
    _Inout_ PASSIGNED16_MEMORY_COVERAGE Coverage
    )
/*++

Routine Description:

    Populates endpoint-true cache-locality metrics on a 16-bit solver graph's
    ASSIGNED16_MEMORY_COVERAGE structure when requested by the active
    --BestCoverageType predicate.

Arguments:

    Graph - Supplies a pointer to the solved graph instance.

    Coverage - Supplies a pointer to the 16-bit memory coverage structure to
        populate.

Return Value:

    None.

--*/
{
    ENDPOINT_LOCALITY_SUMMARY Summary;

    if (!ShouldCalculateEndpointLocalityCoverage(Graph)) {
        return;
    }

    GraphCalculateEndpointLocalityCoverageCore(
        Graph,
        Coverage->TotalNumberOfCacheLines,
        TRUE,
        BestCoverageTypeNullId,
        &Summary
    );

    Coverage->NumberOfKeysWithVerticesMappingToSameLargePage =
        Summary.SameLargePageCount;
    Coverage->NumberOfKeysWithVerticesMappingToSamePage = Summary.SamePageCount;
    Coverage->NumberOfKeysWithVerticesMappingToSameCacheLine =
        Summary.SameLineCount;
    Coverage->NumberOfEndpointUsedCacheLines = Summary.EndpointUsedLines;
    Coverage->NumberOfEndpointEmptyCacheLines = Summary.EndpointEmptyLines;
    Coverage->WindowedEndpointCacheLines = Summary.WindowedEndpointCacheLines;
    Coverage->WindowedEndpointPages = Summary.WindowedEndpointPages;
    Coverage->EndpointReadConcentration = Summary.EndpointReadConcentration;
    Coverage->SimulatedDtlbMisses = Summary.SimulatedDtlbMisses;
    Coverage->HardwareLocalityScore = Summary.HardwareLocalityScore;
}

GRAPH_CALCULATE_ASSIGNED_MEMORY_COVERAGE GraphCalculateAssigned16MemoryCoverage;

_Use_decl_annotations_
VOID
GraphCalculateAssigned16MemoryCoverage(
    PGRAPH Graph
    )
/*++

Routine Description:

    Calculate the memory coverage of a solved, assigned graph.  This routine
    walks the entire assigned array (see comments at the start of Graph.h for
    more info about the role of the assigned array) and calculates how many
    cache lines, pages and large pages are empty vs used.  ("Used" means one
    or more assigned values were found.)

Arguments:

    Graph - Supplies a pointer to the graph for which memory coverage of the
        assigned array is to be calculated.

Return Value:

    None.

--*/
{
    BYTE Count;
    BYTE FirstCount;
    BYTE SecondCount;
    BYTE GpuCacheLineCount;
    USHORT PageCount;
    ULONG LargePageCount;
    ULONG PageIndex;
    ULONG CacheLineIndex;
    ULONG LargePageIndex;
    ULONG NumberOfCacheLines;
    ULONG NumberOfGpuSectors;
    ULONG TotalNumberOfVertices;
    ULONG BaseVertex;
    ULONG SecondBase;
    ULONG FirstLimit;
    ULONG SecondLimit;
    ULONG SecondGpuSectorIndex;
    ULONG TotalBytesProcessed;
    ULONG PageSizeBytesProcessed;
    ULONG LargePageSizeBytesProcessed;
    BOOLEAN FoundFirst = FALSE;
    BOOLEAN IsLastCacheLine = FALSE;
    PASSIGNED16_CACHE_LINE AssignedCacheLine;
    PASSIGNED16_MEMORY_COVERAGE Coverage;

    ULONG Index;
    PASSIGNED16 Assigned;

    ASSERT(IsUsingAssigned16(Graph));

    Coverage = &Graph->Assigned16MemoryCoverage;
    Coverage->Attempt = Graph->Attempt;
    NumberOfCacheLines = Coverage->TotalNumberOfCacheLines;
    TotalNumberOfVertices = Graph->NumberOfVertices
                                ? Graph->NumberOfVertices
                                : (NumberOfCacheLines *
                                   NUM_ASSIGNED16_PER_CACHE_LINE);
    NumberOfGpuSectors =
        Coverage->TotalNumberOfGpuSectors
            ? Coverage->TotalNumberOfGpuSectors
            : ((TotalNumberOfVertices + NUM_ASSIGNED16_PER_GPU_SECTOR - 1) /
               NUM_ASSIGNED16_PER_GPU_SECTOR);
    AssignedCacheLine = (PASSIGNED16_CACHE_LINE)Graph->Assigned16;

    PageIndex = 0;
    LargePageIndex = 0;
    GpuCacheLineCount = 0;
    TotalBytesProcessed = 0;
    PageSizeBytesProcessed = 0;
    LargePageSizeBytesProcessed = 0;

    Coverage->SolutionNumber = Graph->SolutionNumber;

    //
    // Enumerate the assigned array in cache-line-sized strides.
    //

    for (CacheLineIndex = 0;
         CacheLineIndex < NumberOfCacheLines;
         CacheLineIndex++) {

        FirstCount = 0;
        SecondCount = 0;
        IsLastCacheLine = (CacheLineIndex == NumberOfCacheLines - 1);

        //
        // Point at the first element in this cache line and bound element reads
        // strictly by TotalNumberOfVertices so odd-sector tails never read past
        // the end of the vertex array.
        //

        Assigned = (PASSIGNED16)(AssignedCacheLine[CacheLineIndex]);
        BaseVertex = CacheLineIndex * NUM_ASSIGNED16_PER_CACHE_LINE;
        FirstLimit = (BaseVertex < TotalNumberOfVertices)
                         ? min((ULONG)NUM_ASSIGNED16_PER_GPU_SECTOR,
                               TotalNumberOfVertices - BaseVertex)
                         : 0;
        SecondBase = BaseVertex + NUM_ASSIGNED16_PER_GPU_SECTOR;
        SecondLimit = (SecondBase < TotalNumberOfVertices)
                          ? min((ULONG)NUM_ASSIGNED16_PER_GPU_SECTOR,
                                TotalNumberOfVertices - SecondBase)
                          : 0;

        for (Index = 0; Index < FirstLimit; Index++) {
            if (Assigned[Index]) {
                FirstCount++;
            }
        }

        for (Index = 0; Index < SecondLimit; Index++) {
            if (Assigned[NUM_ASSIGNED16_PER_GPU_SECTOR + Index]) {
                SecondCount++;
            }
        }

        Count = (BYTE)(FirstCount + SecondCount);
        Coverage->TotalNumberOfAssigned += Count;

        ASSERT(FirstCount <= NUM_ASSIGNED16_PER_GPU_SECTOR);
        ASSERT(SecondCount <= NUM_ASSIGNED16_PER_GPU_SECTOR);
        ASSERT(Count <= NUM_ASSIGNED16_PER_CACHE_LINE);
        Coverage->NumberOfAssignedPerCacheLineCounts[Count]++;

        Coverage->NumberOfAssignedPerGpuSectorCounts[FirstCount]++;
        if (!FirstCount) {
            Coverage->NumberOfEmptyGpuSectors++;
        } else {
            Coverage->NumberOfUsedGpuSectors++;
            if (Coverage->MaxAssignedPerGpuSectorCount < FirstCount) {
                Coverage->MaxAssignedPerGpuSectorCount = FirstCount;
            }
        }

        SecondGpuSectorIndex = (CacheLineIndex << 1) + 1;
        if (SecondGpuSectorIndex < NumberOfGpuSectors) {
            Coverage->NumberOfAssignedPerGpuSectorCounts[SecondCount]++;
            if (!SecondCount) {
                Coverage->NumberOfEmptyGpuSectors++;
            } else {
                Coverage->NumberOfUsedGpuSectors++;
                if (Coverage->MaxAssignedPerGpuSectorCount < SecondCount) {
                    Coverage->MaxAssignedPerGpuSectorCount = SecondCount;
                }
            }
        }

        GpuCacheLineCount = (BYTE)(GpuCacheLineCount + Count);
        if (((CacheLineIndex & 1) != 0) || IsLastCacheLine) {
            if (!GpuCacheLineCount) {
                Coverage->NumberOfEmptyGpuCacheLines++;
            } else {
                Coverage->NumberOfUsedGpuCacheLines++;
                if (Coverage->MaxAssignedPerGpuCacheLineCount <
                    GpuCacheLineCount) {
                    Coverage->MaxAssignedPerGpuCacheLineCount =
                        GpuCacheLineCount;
                }
            }
            GpuCacheLineCount = 0;
        }

        //
        // Increment the empty or used counters depending on whether or not
        // any assigned elements were detected.
        //

        if (!Count) {

            Coverage->NumberOfEmptyCacheLines++;

        } else {

            Coverage->NumberOfUsedCacheLines++;

            if (!FoundFirst) {
                FoundFirst = TRUE;
                Coverage->FirstCacheLineUsed = CacheLineIndex;
                Coverage->FirstPageUsed = PageIndex;
                Coverage->FirstLargePageUsed = LargePageIndex;
                Coverage->LastCacheLineUsed = CacheLineIndex;
                Coverage->LastPageUsed = PageIndex;
                Coverage->LastLargePageUsed = LargePageIndex;
                Coverage->MaxAssignedPerCacheLineCount = Count;
            } else {
                Coverage->LastCacheLineUsed = CacheLineIndex;
                Coverage->LastPageUsed = PageIndex;
                Coverage->LastLargePageUsed = LargePageIndex;
                if (Coverage->MaxAssignedPerCacheLineCount < Count) {
                    Coverage->MaxAssignedPerCacheLineCount = Count;
                }
            }

        }

        //
        // Update histograms based on the count we just observed.
        //

        Coverage->NumberOfAssignedPerCacheLine[CacheLineIndex] = Count;
        Coverage->NumberOfAssignedPerLargePage[LargePageIndex] += Count;
        Coverage->NumberOfAssignedPerPage[PageIndex] += Count;

        TotalBytesProcessed += CACHE_LINE_SIZE;
        PageSizeBytesProcessed += CACHE_LINE_SIZE;
        LargePageSizeBytesProcessed += CACHE_LINE_SIZE;

        //
        // If we've hit a page boundary, or this is the last cache line we'll
        // be processing, finalize counts for this page.  Likewise for large
        // pages.
        //

        if (PageSizeBytesProcessed == PAGE_SIZE || IsLastCacheLine) {

            PageSizeBytesProcessed = 0;
            PageCount = Coverage->NumberOfAssignedPerPage[PageIndex];

            if (PageCount) {
                Coverage->NumberOfUsedPages++;
            } else {
                Coverage->NumberOfEmptyPages++;
            }

            PageIndex++;

            if (LargePageSizeBytesProcessed == LARGE_PAGE_SIZE ||
                IsLastCacheLine) {

                LargePageSizeBytesProcessed = 0;
                LargePageCount =
                    Coverage->NumberOfAssignedPerLargePage[LargePageIndex];

                if (LargePageCount) {
                    Coverage->NumberOfUsedLargePages++;
                } else {
                    Coverage->NumberOfEmptyLargePages++;
                }

                LargePageIndex++;
            }
        }
    }

    //
    // Enumeration of the assigned array complete.  Perform a linear regression
    // against the NumberOfAssignedPerCacheLineCounts array, then score it.
    //

    LinearRegressionNumberOfAssigned16PerCacheLineCounts(
        (PULONG)&Coverage->NumberOfAssignedPerCacheLineCounts,
        &Coverage->Slope,
        &Coverage->Intercept,
        &Coverage->CorrelationCoefficient,
        &Coverage->PredictedNumberOfFilledCacheLines
    );

    ScoreNumberOfAssigned16PerCacheLineCounts(
        (PULONG)&Coverage->NumberOfAssignedPerCacheLineCounts,
        Coverage->TotalNumberOfAssigned,
        &Coverage->Score,
        &Coverage->Rank
    );

    ScoreNumberOfAssigned16PerGpuSectorCounts(
        (PULONG)&Coverage->NumberOfAssignedPerGpuSectorCounts,
        Coverage->TotalNumberOfAssigned,
        &Coverage->GpuSectorScore,
        &Coverage->GpuSectorRank
    );

    GraphCalculateEndpointLocalityCoverage16(Graph, Coverage);

    //
    // Everything has been completed; verify invariants, then return.
    //

    VerifyMemoryCoverage16Invariants(Graph, Coverage);

    return;
}

_Use_decl_annotations_
VOID
GraphCalculateMemoryCoverage16CacheLineCounts(
    PGRAPH Graph
    )
/*++

Routine Description:

    This routine is intended to be called after a best graph has been found.
    It walks the entire assigned array and calculates cache line occupancy
    counts for each page, and then emits a corresponding ETW event.

    If the relevent ETW event (GraphMemoryCoverageCacheLineCountsEvent())
    hasn't been enabled, this routine returns immediately.

    N.B. The logic used to count assigned array occupancy is identical to the
         logic used in GraphCalculateAssignedMemoryCoverage().  However, that
         routine gets called far more frequently, which would result in orders
         of magnitude more ETW event traffic, i.e., events would be emitted for
         every solved graph, not every best graph.

Arguments:

    Graph - Supplies a pointer to the graph for which cache line counts are
        to be calculated and corresponding ETW events are to be emitted.

Return Value:

    None.

--*/
{
    PRTL Rtl;
    BYTE Count;
    ULONG PageIndex;
    ULONG CacheLineIndex;
    ULONG NumberOfCacheLines;
    ULONG LocalCacheLineIndex;
    ULONG PageSizeBytesProcessed;
    BOOLEAN IsLastCacheLine = FALSE;
    PASSIGNED16_CACHE_LINE AssignedCacheLine;
    PASSIGNED16_MEMORY_COVERAGE Coverage;
    PAGE_CACHE_LINE_COUNT CacheLineCountsPerPage = { 0, };

    ULONG Index;
    PASSIGNED16 Assigned;

    if (!EventEnabledGraphMemoryCoverageCacheLineCountsEvent()) {

        //
        // No ETW tracing is active for this event; we're done.
        //

        return;
    }

#ifdef PH_USE_CUDA
    if (IsCuGraph(Graph) && FAILED(GraphCuCopyAssigned(Graph))) {
        return;
    }
#endif

    //
    // Initialize aliases.
    //

    Rtl = Graph->Rtl;
    Coverage = &Graph->Assigned16MemoryCoverage;
    NumberOfCacheLines = Coverage->TotalNumberOfCacheLines;
    AssignedCacheLine = (PASSIGNED16_CACHE_LINE)Graph->Assigned16;

    PageIndex = 0;
    PageSizeBytesProcessed = 0;

    //
    // Enumerate the assigned array in cache-line-sized strides.
    //

    for (CacheLineIndex = 0;
         CacheLineIndex < NumberOfCacheLines;
         CacheLineIndex++) {

        Count = 0;
        LocalCacheLineIndex = CacheLineIndex % NUM_CACHE_LINES_PER_PAGE;
        IsLastCacheLine = (CacheLineIndex == NumberOfCacheLines - 1);

        //
        // Point at the first element in this cache line.
        //

        Assigned = (PASSIGNED16)(AssignedCacheLine[CacheLineIndex]);

        //
        // For each cache line, enumerate over each individual element, and,
        // if it is not NULL, increment the local count.
        //

        for (Index = 0; Index < NUM_ASSIGNED16_PER_CACHE_LINE; Index++) {
            if (*Assigned++) {
                Count++;
            }
        }

        ASSERT(Count >= 0 && Count <= 32);
        CacheLineCountsPerPage[LocalCacheLineIndex] = Count;

        //
        // If we've hit a page boundary, or this is the last cache line we'll
        // be processing, emit the event and reset the counts.
        //

        PageSizeBytesProcessed += CACHE_LINE_SIZE;

        if (PageSizeBytesProcessed == PAGE_SIZE || IsLastCacheLine) {
            PageIndex++;
            PageSizeBytesProcessed = 0;
            EVENT_WRITE_GRAPH_MEMORY_COVERAGE_CACHE_LINE_COUNTS();
            ZeroStruct(CacheLineCountsPerPage);
        }
    }

    return;
}

GRAPH_REGISTER_SOLVED GraphRegisterSolved16;

_Use_decl_annotations_
HRESULT
GraphRegisterSolved16(
    PGRAPH Graph,
    PGRAPH *NewGraphPointer
    )
{
    return GraphRegisterSolved16Core(Graph, NewGraphPointer, FALSE);
}

static
HRESULT
GraphRegisterSolved16Core(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraphPointer,
    _In_ BOOLEAN Deferred
    )
/*++

Routine Description:

    Attempts to register a solved graph with a context if the graph's memory
    coverage is the best that's been encountered so far.

Arguments:

    Graph - Supplies a pointer to the solved graph to register.

    NewGraphPointer - Supplies the address of a variable which will receive the
        address of a new graph instance to be used for solving if the routine
        returns PH_S_USE_NEW_GRAPH_FOR_SOLVING.

    Deferred - TRUE if only the endpoint predicate has been evaluated.

Return Value:

    PH_S_CONTINUE_GRAPH_SOLVING - Continue graph solving with the current graph.

    PH_S_USE_NEW_GRAPH_FOR_SOLVING - Continue graph solving but use the graph
        returned via the NewGraphPointer parameter.

    PH_S_GRAPH_SOLVING_STOPPED - The context indicated that graph solving was
        to stop (due to a best solution already being found, or a limit being
        hit, for example).  No graph registration is performed in this instance.

--*/
{
    HRESULT Result;
    BOOLEAN HasLimit = FALSE;
    BOOLEAN Notify;
    BOOLEAN RankingClosed = FALSE;
    BOOLEAN IsLowestComparator = FALSE;
    BOOLEAN FoundBestGraph = FALSE;
    BOOLEAN StopGraphSolving = FALSE;
    BOOLEAN FoundEqualBestGraph = FALSE;
    BOOLEAN IsCoverageValueDouble;
    BOOLEAN IsSlopeCoverageType;
    ULONG Index;
    ULONG EqualCount = 0;
    ULONG BestGraphIndex = 0;
    ULONGLONG TargetValue = 0;
    ULONGLONG CoverageValue = 0;
    ULONGLONG BestCoverageValue = 0;
    ULONGLONG CoverageLimit = 0;
    DOUBLE TargetValueAsDouble = 0.0;
    DOUBLE CoverageValueAsDouble = 0.0;
    DOUBLE BestCoverageValueAsDouble = 0.0;
    LONG EqualBestGraphIndex = 0;
    LONGLONG Attempt;
    PGRAPH BestGraph;
    PGRAPH PreviousBestGraph;
    ULONGLONG ElapsedMilliseconds;
    PBEST_GRAPH_INFO BestGraphInfo = NULL;
    PPERFECT_HASH_CONTEXT Context;
    PASSIGNED16_MEMORY_COVERAGE Coverage;
    PASSIGNED16_MEMORY_COVERAGE BestCoverage = NULL;
    PASSIGNED16_MEMORY_COVERAGE CurrentBestCoverage;
    PASSIGNED16_MEMORY_COVERAGE PreviousBestCoverage;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType;

    C_ASSERT(sizeof(((PBEST_GRAPH_INFO)0)->Seeds) ==
             sizeof(((PGRAPH)0)->Seeds));

    ASSERT(IsUsingAssigned16(Graph));

    //
    // Initialize aliases.
    //

    Context = Graph->Context;
    Coverage = &Graph->Assigned16MemoryCoverage;
    CoverageType = Context->BestCoverageType;
    Attempt = (Deferred ? (LONGLONG)Graph->Attempt : Coverage->Attempt);
    IsCoverageValueDouble = DoesBestCoverageTypeUseDouble(CoverageType);

    //
    // Indicate continue graph solving unless we find a best graph, or reach
    // a fixed number of attempts.
    //

    Result = PH_S_CONTINUE_GRAPH_SOLVING;

    //
    // Enter the best graph critical section.
    //

    EnterCriticalSection(&Context->BestGraphCriticalSection);

    //
    // If there is no best graph currently set, proceed with setting it to
    // our current graph, then use the spare graph to continue solving.
    //

    BestGraph = Context->BestGraph;
    if (BestGraph) {
        ASSERT(Context->NewBestGraphCount > 0);
        if (GraphRankingClosed(Context)) {
            RankingClosed = TRUE;
            goto End;
        }
    } else {
        ASSERT(Context->NewBestGraphCount == 0);
        ASSERT(Context->FirstAttemptSolved == 0);
        FoundBestGraph = TRUE;
        goto End;
    }

    //
    // Initialize aliases to the previous best graph.
    //
    PreviousBestGraph = Context->BestGraph;
    PreviousBestCoverage = &PreviousBestGraph->Assigned16MemoryCoverage;

    //
    // Define helper macros for reducing the amount of duplicate code we'd
    // otherwise have to copy-and-paste when we detect a best or equal-best
    // graph.
    //

#define FOUND_BEST_GRAPH() (FoundBestGraph = TRUE)

#define FOUND_EQUAL_BEST_GRAPH()                         \
    Context->EqualBestGraphCount++;                      \
    FoundEqualBestGraph = TRUE;                          \
    EqualBestGraphIndex = Context->NewBestGraphCount - 1

    //
    // If our coverage type is slope, we also want to factor in the intercept
    // and correlation coefficient; if we're presented with two equal slope
    // values, we want to consult the intercept and correlation coefficient as
    // well to try and break the tie.
    //

    IsSlopeCoverageType = (
        CoverageType == BestCoverageTypeLowestSlopeId ||
        CoverageType == BestCoverageTypeHighestSlopeId
    );

    if (IsSlopeCoverageType) {
        DOUBLE Slope;
        DOUBLE Intercept;
        DOUBLE CorrCoeff;
        DOUBLE PrevSlope;
        DOUBLE PrevIntercept;
        DOUBLE PrevCorrCoeff;

        Slope = Coverage->Slope;
        Intercept = Coverage->Intercept;
        CorrCoeff = Coverage->CorrelationCoefficient;
        PrevSlope = PreviousBestCoverage->Slope;
        PrevIntercept = PreviousBestCoverage->Intercept;
        PrevCorrCoeff = PreviousBestCoverage->CorrelationCoefficient;

        CoverageValueAsDouble = Slope;

        //
        // Helper macro to reduce duplicate code for lowest/highest slope
        // comparisons.
        //

#define IS_BEST_SLOPE(Comparator)                    \
    if (Slope Comparator PrevSlope) {                \
        FOUND_BEST_GRAPH();                          \
    } else if (Slope == PrevSlope) {                 \
        if (Intercept Comparator PrevIntercept) {    \
            FOUND_BEST_GRAPH();                      \
        } else if (Intercept == PrevIntercept) {     \
            if (CorrCoeff > PrevCorrCoeff) {         \
                FOUND_BEST_GRAPH();                  \
            } else if (CorrCoeff == PrevCorrCoeff) { \
                FOUND_EQUAL_BEST_GRAPH();            \
            }                                        \
        }                                            \
    }

        if (CoverageType == BestCoverageTypeLowestSlopeId) {
            IS_BEST_SLOPE(<);
        } else {
            IS_BEST_SLOPE(>);
        }

        goto End;
    }

    //
    // Determine if this graph has the "best" memory coverage and update the
    // best graph accordingly if so.
    //

#define EXPAND_AS_DETERMINE_IF_BEST_GRAPH(Name, Comparison, Comparator) \
    case BestCoverageType##Comparison##Name##Id:                        \
        CoverageValue = (IsCoverageValueDouble                          \
                             ? 0ULL                                     \
                             : (ULONGLONG)Coverage->Name);              \
        if (Coverage->Name Comparator PreviousBestCoverage->Name) {     \
            FOUND_BEST_GRAPH();                                         \
        } else if (Coverage->Name == PreviousBestCoverage->Name) {      \
            if (!GraphBreaksWindowTies(CoverageType) ||                 \
                Coverage->WindowedEndpointCacheLines ==                 \
                PreviousBestCoverage->WindowedEndpointCacheLines) {     \
                FOUND_EQUAL_BEST_GRAPH();                               \
            } else if (Coverage->WindowedEndpointCacheLines <           \
                       PreviousBestCoverage->WindowedEndpointCacheLines) { \
                FOUND_BEST_GRAPH();                                     \
            }                                                           \
        }                                                               \
        break;

    switch (CoverageType) {

        case BestCoverageTypeNullId:
        case BestCoverageTypeInvalidId:
            LeaveCriticalSection(&Context->BestGraphCriticalSection);
            PH_RAISE(PH_E_UNREACHABLE_CODE);
            break;

        BEST_COVERAGE_TYPE_TABLE_ENTRY(EXPAND_AS_DETERMINE_IF_BEST_GRAPH)

        default:
            Result = PH_E_INVALID_BEST_COVERAGE_TYPE_ID;
            break;
    }

    //
    // Intentional follow-on to End.
    //

End:

    if (!RankingClosed && Context->BestGraphShortlistCount) {
        GraphCheckShortlist(Graph, TRUE);
    }

    StopGraphSolving = RankingClosed;
    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        PH_RAISE(Result);
    }

    Result = GraphFinalizeCandidate(Graph,
                                    Deferred,
                                    FoundBestGraph,
                                    FoundEqualBestGraph,
                                    &Notify);
    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        return Result;
    }
    ElapsedMilliseconds = (Notify ?
                           GetTickCount64() - Context->StartMilliseconds : 0);
    Result = PH_S_CONTINUE_GRAPH_SOLVING;

    if (FoundEqualBestGraph) {

        //
        // If this graph was found to be equal to the current best graph, update
        // the existing best graph info's equal count.
        //

        ASSERT(!FoundBestGraph);
        ASSERT(EqualBestGraphIndex >= 0);

        EqualCount = ++Context->CurrentBestGraphEqualCount;
        if (EqualBestGraphIndex < MAX_BEST_GRAPH_INFO) {
            Context->BestGraphInfo[EqualBestGraphIndex].EqualCount = EqualCount;
        }

        //
        // If we've hit the maximum number of equal graphs, we can stop solving.
        //

        if (Context->MaxNumberOfEqualBestGraphs > 0 &&
            Context->MaxNumberOfEqualBestGraphs <= EqualCount)
        {
            StopGraphSolving = TRUE;
        }

    } else if (FoundBestGraph) {

        PreviousBestGraph = Context->BestGraph;
        if (PreviousBestGraph == NULL) {
            Context->FirstAttemptSolved = Graph->Attempt;
        }
        *NewGraphPointer = GraphGetReplacementForNewBest(Graph,
                                                       PreviousBestGraph);
        BestGraph = Context->BestGraph = Graph;
        BestGraphIndex = Context->NewBestGraphCount++;
        Result = PH_S_USE_NEW_GRAPH_FOR_SOLVING;
        Context->CurrentBestGraphEqualCount = 0;

        Graph->Assigned16MemoryCoverage.BestGraphNumber = BestGraphIndex + 1;

        //
        // If we're still within the limits for the maximum number of best
        // graphs (captured within our context), then use the relevant element
        // from that array.
        //

        if (BestGraphIndex < MAX_BEST_GRAPH_INFO) {

            BestGraphInfo = &Context->BestGraphInfo[BestGraphIndex];

            //
            // Invariant check: address of BestGraphInfo element in the array
            // should be less than the address of next element in the struct
            // (the LowMemoryEvent handle).
            //

            ASSERT((ULONG_PTR)(BestGraphInfo) <
                   (ULONG_PTR)(&Context->LowMemoryEvent));

            //
            // Initialize the pointer to the best graph info's copy of the
            // coverage structure; we can copy this over outside the critical
            // section.
            //

            BestCoverage = &BestGraphInfo->Coverage16;

            //
            // Capture the value used to determine that this graph was the best.
            //

#define EXPAND_AS_SAVE_BEST_GRAPH_VALUE(Name, Comparison, Comparator) \
        case BestCoverageType##Comparison##Name##Id:                      \
            BestGraphInfo->Value = (IsCoverageValueDouble                 \
                                        ? 0ULL                            \
                                        : (ULONGLONG)Coverage->Name);     \
            BestGraphInfo->ValueAsDouble = (DOUBLE)Coverage->Name;        \
            break;

            switch (CoverageType) {

                case BestCoverageTypeNullId:
                case BestCoverageTypeInvalidId:
                    LeaveCriticalSection(&Context->BestGraphCriticalSection);
                    PH_RAISE(PH_E_UNREACHABLE_CODE);
                    break;

                BEST_COVERAGE_TYPE_TABLE_ENTRY(EXPAND_AS_SAVE_BEST_GRAPH_VALUE)

                default:
                    Result = PH_E_INVALID_BEST_COVERAGE_TYPE_ID;
                    break;
            }
        }
    }

    //
    // Determine if we've found sufficient "best" graphs whilst we still have
    // the critical section acquired (as NewBestGraphCount is protected by it).
    //

    if (Context->BestCoverageAttempts &&
        !IsLookingForBestCoverageTargetValue(Context) && !StopGraphSolving) {
        StopGraphSolving = (
            (ULONGLONG)Context->NewBestGraphCount >=
            Context->BestCoverageAttempts
        );
    }

    //
    // Update the solutions found ratio while holding the critical section.
    //

    UpdateRunningSolutionsFoundRatio(Context);

    //
    // Any failure code at this point is a critical internal invariant failure.
    //

    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        PH_RAISE(Result);
    }

    //
    // If we found a new best graph, BestCoverage will be non-NULL.
    //

    if (BestCoverage != NULL) {

        //
        // Copy the coverage, attempt, elapsed milliseconds and seeds.
        //

        CopyCoverage16(BestCoverage, Coverage);

        BestGraphInfo->Attempt = Attempt;
        BestGraphInfo->ElapsedMilliseconds = ElapsedMilliseconds;

        ASSERT(BestGraphInfo != NULL);

        for (Index = 0; Index < Graph->NumberOfSeeds; Index++) {
            BestGraphInfo->Seeds[Index] = Graph->Seeds[Index];
        }
    }

    //
    // Capture the comparator direction, this graph's predicate values (for ETW
    // and target evaluation), and the active best graph's predicate value and
    // bounds while still holding BestGraphCriticalSection so a losing worker
    // never reads a displaced and recycled BestGraph.
    //

    CurrentBestCoverage = &BestGraph->Assigned16MemoryCoverage;

#define EXPAND_AS_DETERMINE_IF_LOWEST(Name, Comparison, Comparator)       \
    case BestCoverageType##Comparison##Name##Id:                          \
        IsLowestComparator = (0 Comparator 1);                            \
        CoverageValue = (IsCoverageValueDouble                            \
                             ? 0ULL                                       \
                             : (ULONGLONG)Coverage->Name);                \
        CoverageValueAsDouble = (DOUBLE)Coverage->Name;                   \
        BestCoverageValue = (IsCoverageValueDouble                        \
                                 ? 0ULL                                   \
                                 : (ULONGLONG)CurrentBestCoverage->Name); \
        BestCoverageValueAsDouble = (DOUBLE)CurrentBestCoverage->Name;    \
        break;

    switch (CoverageType) {

        case BestCoverageTypeNullId:
        case BestCoverageTypeInvalidId:
            LeaveCriticalSection(&Context->BestGraphCriticalSection);
            PH_RAISE(PH_E_UNREACHABLE_CODE);
            break;

        BEST_COVERAGE_TYPE_TABLE_ENTRY(EXPAND_AS_DETERMINE_IF_LOWEST)

        default:
            Result = PH_E_INVALID_BEST_COVERAGE_TYPE_ID;
            break;
    }

    //
    // Any failure code at this point is a critical internal invariant failure.
    //

    if (FAILED(Result)) {
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        PH_RAISE(Result);
    }

    if (FoundBestGraph) {
        GraphPublishBestValue(Graph,
                              BestCoverageValue,
                              BestCoverageValueAsDouble);
    }

    //
    // Evaluate endpoint-locality optimum bounds first (including one-line
    // tables where even floating-point endpoint scores are constant), then
    // skip integer floor/ceiling checks for floating-point predicates.
    //

    if (!StopGraphSolving &&
        HasReachedOptimalEndpointCoverageBound(
            BestGraph,
            CurrentBestCoverage->TotalNumberOfCacheLines,
            TRUE,
            CoverageType,
            BestCoverageValue,
            BestCoverageValueAsDouble)) {
        StopGraphSolving = TRUE;
    }

    if (StopGraphSolving || IsCoverageValueDouble ||
        CoverageType == BestCoverageTypeLowestSimulatedDtlbMissesId) {
        goto SkipComparatorCheck;
    }

    if (IsLowestComparator) {

        //
        // The comparator is "lowest"; if the best value we found was zero, then
        // indicate stop solving, as we'll never be able to get lower than this.
        //

        if (BestCoverageValue == 0) {
            StopGraphSolving = TRUE;
        }

    } else {

        //
        // For highest comparisons, things are a little trickier, as we need to
        // know what is the maximum value to compare things against.  This info
        // isn't available from the X-macro, nor is it applicable to all types,
        // so, the following switch construct extracts limits manually.
        //

        HasLimit = FALSE;

        //
        // Disable "enum not handled in switch statement" warning.
        //
        //      warning C4061: enumerator 'TableCreateParameterNullId' in switch
        //                     of enum 'PERFECT_HASH_TABLE_CREATE_PARAMETER_ID'
        //                     is not explicitly handled by a case label
        //

#pragma warning(push)
#pragma warning(disable: 4061)

        switch (CoverageType) {

            case BestCoverageTypeNullId:
            case BestCoverageTypeInvalidId:
                LeaveCriticalSection(&Context->BestGraphCriticalSection);
                PH_RAISE(PH_E_UNREACHABLE_CODE);
                break;

            case BestCoverageTypeHighestNumberOfEmptyCacheLinesId:
                HasLimit = TRUE;
                CoverageLimit = (
                    (Graph->NumberOfKeys >= 2 &&
                     CurrentBestCoverage->TotalNumberOfCacheLines > 0)
                        ? (CurrentBestCoverage->TotalNumberOfCacheLines - 1)
                        : CurrentBestCoverage->TotalNumberOfCacheLines
                );
                break;

            case BestCoverageTypeHighestNumberOfEmptyGpuSectorsId:
                HasLimit = TRUE;
                CoverageLimit = (
                    (Graph->NumberOfKeys >= 2 &&
                     CurrentBestCoverage->TotalNumberOfGpuSectors > 0)
                        ? (CurrentBestCoverage->TotalNumberOfGpuSectors - 1)
                        : CurrentBestCoverage->TotalNumberOfGpuSectors
                );
                break;

            case BestCoverageTypeHighestNumberOfEmptyGpuCacheLinesId:
                HasLimit = TRUE;
                CoverageLimit = (
                    (Graph->NumberOfKeys >= 2 &&
                     CurrentBestCoverage->TotalNumberOfGpuCacheLines > 0)
                        ? (CurrentBestCoverage->TotalNumberOfGpuCacheLines - 1)
                        : CurrentBestCoverage->TotalNumberOfGpuCacheLines
                );
                break;

            case BestCoverageTypeHighestNumberOfUsedGpuSectorsId:
                HasLimit = (CurrentBestCoverage->TotalNumberOfGpuSectors > 0);
                CoverageLimit = CurrentBestCoverage->TotalNumberOfGpuSectors;
                break;

            case BestCoverageTypeHighestNumberOfGpuSectorsUsedByKeysSubsetId:
                HasLimit = (CurrentBestCoverage->TotalNumberOfGpuSectors > 0);
                CoverageLimit = CurrentBestCoverage->TotalNumberOfGpuSectors;
                if (Context->KeysSubset != NULL &&
                    2ULL * (ULONGLONG)Context->KeysSubset->NumberOfValues <
                        CoverageLimit) {
                    CoverageLimit =
                        2ULL * (ULONGLONG)Context->KeysSubset->NumberOfValues;
                }
                break;

            case BestCoverageTypeHighestNumberOfUsedGpuCacheLinesId:
                HasLimit = (
                    CurrentBestCoverage->TotalNumberOfGpuCacheLines > 0
                );
                CoverageLimit = CurrentBestCoverage->TotalNumberOfGpuCacheLines;
                break;

            case BestCoverageTypeHighestNumberOfGpuCacheLinesUsedByKeysSubsetId:
                HasLimit = (
                    CurrentBestCoverage->TotalNumberOfGpuCacheLines > 0
                );
                CoverageLimit = CurrentBestCoverage->TotalNumberOfGpuCacheLines;
                if (Context->KeysSubset != NULL &&
                    2ULL * (ULONGLONG)Context->KeysSubset->NumberOfValues <
                        CoverageLimit) {
                    CoverageLimit =
                        2ULL * (ULONGLONG)Context->KeysSubset->NumberOfValues;
                }
                break;

            case BestCoverageTypeHighestMaxAssignedPerCacheLineCountId:
                HasLimit = TRUE;
                CoverageLimit = 32;
                break;

            case BestCoverageTypeHighestMaxAssignedPerGpuSectorCountId:
                HasLimit = TRUE;
                CoverageLimit = 16;
                break;

            case BestCoverageTypeHighestMaxAssignedPerGpuCacheLineCountId:
                HasLimit = TRUE;
                CoverageLimit = 64;
                break;

            default:
                break;
        }

#pragma warning(pop)

        if (HasLimit) {
            if (BestCoverageValue >= CoverageLimit) {
                StopGraphSolving = TRUE;
            }
        }
    }

    //
    // Intentional follow-on to SkipComparatorCheck.
    //

SkipComparatorCheck:

    //
    // FixedAttempts trumps everything else.  We handle stopping graph solving
    // when FixedAttempts is active in GraphReset(), though, so there's nothing
    // more to do here.
    //

    if (Context->FixedAttempts > 0) {
        StopGraphSolving = FALSE;
    }

    //
    // The limiting solution always reaches registration, even if it
    // loses.  Give it a chance to win before honoring the solution cap.
    //

    if (GraphReachedSolutionLimit(Graph)) {
        StopGraphSolving = TRUE;
    }

    //
    // If we found a best graph and have been told to look for a target value,
    // check whether our coverage value meets the target criteria even if the
    // theoretical floor/ceiling check above also set StopGraphSolving so
    // BestCoverageTargetValueFound reflects reaching an exact boundary target.
    //

    if ((FoundBestGraph != FALSE) &&
        IsLookingForBestCoverageTargetValue(Context)) {

        if (IsCoverageValueDouble) {
            ASSERT(BestCoverageTargetValueIsDouble(Context));
            TargetValueAsDouble = Context->BestCoverageTargetValue.AsDouble;
            if (IsLowestComparator) {
                if (CoverageValueAsDouble <= TargetValueAsDouble) {
                    Context->State.BestCoverageTargetValueFound = TRUE;
                    StopGraphSolving = TRUE;
                }
            } else {
                if (CoverageValueAsDouble >= TargetValueAsDouble) {
                    Context->State.BestCoverageTargetValueFound = TRUE;
                    StopGraphSolving = TRUE;
                }
            }
        } else {
            ASSERT(!BestCoverageTargetValueIsDouble(Context));
            TargetValue = Context->BestCoverageTargetValue.AsULongLong;
            if (IsLowestComparator) {
                if (CoverageValue <= TargetValue) {
                    Context->State.BestCoverageTargetValueFound = TRUE;
                    StopGraphSolving = TRUE;
                }
            } else {
                if (CoverageValue >= TargetValue) {
                    Context->State.BestCoverageTargetValueFound = TRUE;
                    StopGraphSolving = TRUE;
                }
            }
        }
    }

    if (StopGraphSolving && !RankingClosed) {
        Context->State.RankingStopped = TRUE;
        SetStopSolving(Context);
    }

    LeaveCriticalSection(&Context->BestGraphCriticalSection);

    if (StopGraphSolving) {

        //
        // Submit the finished threadpool work regardless of whether or
        // not a graph was found.  The finished callback will set the
        // appropriate success or failure events after waiting for all
        // the graph contexts to finish and then assessing the context.
        //

        if (!RankingClosed) {
            SubmitThreadpoolWork(Context->FinishedWork);
        }

        //
        // Clear the caller's NewGraphPointer, as we're not going to be doing
        // any more graph solving.
        //

        *NewGraphPointer = NULL;

        //
        // Return graph solving stopped.
        //

        Result = PH_S_GRAPH_SOLVING_STOPPED;
    }

    if (!Notify) {
        ASSERT(!FoundBestGraph);
        return Result;
    }

    //
    // Emit the relevant ETW event.  (We use different ETW events for graph
    // found, found equal best, and found new best, because they occur at very
    // different frequencies, and have separate ETW keywords (to facilitate
    // isolation of just the specific event you're interested in).
    //

    if (FoundBestGraph != FALSE) {
        EVENT_WRITE_GRAPH_FOUND(FoundNewBest);
        GraphCalculateMemoryCoverage16CacheLineCounts(Graph);
    } else if (FoundEqualBestGraph != FALSE) {
        EVENT_WRITE_GRAPH_FOUND(FoundEqualBest);
        GraphCalculateMemoryCoverage16CacheLineCounts(Graph);
    }

    EVENT_WRITE_GRAPH_FOUND(Found);

    if (FoundBestGraph != FALSE && (Result == PH_S_USE_NEW_GRAPH_FOR_SOLVING)) {
        if (!SetEvent(Context->NewBestGraphFoundEvent)) {
            SYS_ERROR(SetEvent);
            Result = PH_E_SYSTEM_CALL_FAILED;
        }
    }

    return Result;
}

_Use_decl_annotations_
HRESULT
GraphRegisterSolved16NoBestCoverage(
    PGRAPH Graph,
    PGRAPH *NewGraphPointer
    )
/*++

Routine Description:

    This is a vastly-simplified version of GraphRegisterSolved() that is called
    when we're in FixedAttempts solving mode (which is useful for benchmarking).
    Its main job is to mimic the local variables in the aforementioned routine
    and call `EVENT_WRITE_GRAPH_FOUND(Found)` in order to ensure an ETW event
    is emitted.

    In order to keep all the downstream machinery working (like verification and
    table testing), we register the first graph we find as the "best".

Arguments:

    Graph - Supplies a pointer to the solved graph to register.

    NewGraphPointer - Supplies the address of a variable which will receive the
        address of a new graph instance to be used for solving if the routine
        returns PH_S_USE_NEW_GRAPH_FOR_SOLVING.

Return Value:

    PH_S_CONTINUE_GRAPH_SOLVING - Continue graph solving with the current graph.

    PH_S_USE_NEW_GRAPH_FOR_SOLVING - Continue graph solving but use the graph
        returned via the NewGraphPointer parameter.

    PH_S_GRAPH_SOLVING_STOPPED - The context indicated that graph solving was
        to stop (due to the target number of solutions being found).

--*/
{
    HRESULT Result;
    PGRAPH SpareGraph = NULL;
    BOOLEAN FoundBestGraph = FALSE;
    BOOLEAN StopGraphSolving = FALSE;
    BOOLEAN FoundEqualBestGraph = FALSE;
    BOOLEAN IsCoverageValueDouble = FALSE;
    ULONG EqualCount = 0;
    ULONG CoverageValue = 0;
    DOUBLE CoverageValueAsDouble = 0.0;
    LONGLONG Attempt;
    ULONGLONG ElapsedMilliseconds;
    PPERFECT_HASH_CONTEXT Context;
    PASSIGNED16_MEMORY_COVERAGE Coverage;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType;
    BOOLEAN DebugCudaSolve;

    //
    // Initialize aliases.
    //

    Context = Graph->Context;
    Coverage = &Graph->Assigned16MemoryCoverage;
    CoverageType = Context->BestCoverageType;
    Attempt = Coverage->Attempt;
    ElapsedMilliseconds = GetTickCount64() - Context->StartMilliseconds;
    DebugCudaSolve = (IsCuGraph(Graph) ? IsCudaDebugGraph(Graph) : FALSE);

    //
    // Indicate continue graph solving by default.
    //

    Result = PH_S_CONTINUE_GRAPH_SOLVING;

    //
    // Unranked searches keep the first winner for the generation.
    // Its published geometry suffices.  Never read the pointer here.
    //

    if (PhLoadSolverCounter(&Context->BestGraphShadowGeometry)) {
        goto CheckLimit;
    }

    EnterCriticalSection(&Context->BestGraphCriticalSection);

    if (DebugCudaSolve && IsCuGraph(Graph)) {
        fprintf(stderr,
                "[GraphRegisterSolved16NoBestCoverage] Enter "
                "BestGraph=%p SpareGraph=%p SolutionNumber=%llu\n",
                Context->BestGraph,
                Context->SpareGraph,
                (unsigned long long)Graph->SolutionNumber);
    }

    //
    // If there is no best graph currently set, proceed with setting it to
    // our current graph, then use the spare graph to continue solving.
    //

    if (Context->BestGraph == NULL) {
        ASSERT(Context->NewBestGraphCount == 0);
        ASSERT(Context->FirstAttemptSolved == 0);
        if (!Graph->SolvedTime.AsULongLong) {
            Result = GraphCaptureSolvedTime(Graph);
            if (FAILED(Result)) {
                LeaveCriticalSection(&Context->BestGraphCriticalSection);
                return Result;
            }
        }
        SpareGraph = Context->SpareGraph;
        Context->BestGraph = Graph;
        FoundBestGraph = TRUE;
        Coverage->BestGraphNumber = ++Context->NewBestGraphCount;
        Context->FirstAttemptSolved = Graph->Attempt;
        if (IsCuGraph(Graph) && CHM02_NEEDS_SPARE_GRAPHS(Context)) {
            SpareGraph = GraphGetReplacementForNewBest(Graph, NULL);
            Result = PH_S_USE_NEW_GRAPH_FOR_SOLVING;
        } else if (SpareGraph != NULL) {
            ASSERT(IsSpareGraph(SpareGraph));
            SpareGraph->Flags.IsSpare = FALSE;
            Context->SpareGraph = NULL;
            Result = PH_S_USE_NEW_GRAPH_FOR_SOLVING;
        } else {
            //
            // The legacy invariant is that a spare graph exists whenever we
            // want to keep solving after capturing the first solved graph.
            // The current Chm02 CUDA correctness path can legitimately run
            // without a spare graph under the covered single-graph settings,
            // in which case we preserve the solved graph by stopping.
            //
            if (IsCuGraph(Graph)) {
                StopGraphSolving = TRUE;
                Result = PH_S_STOP_GRAPH_SOLVING;
            } else {
                ASSERT(SpareGraph != NULL);
            }
        }

        GraphStoreSolverValue(&Context->BestGraphShadowGeometry,
                              GraphShadowGeometry(Graph));
    }

    //
    // Leave the critical section and complete processing.
    //

    LeaveCriticalSection(&Context->BestGraphCriticalSection);

    if (DebugCudaSolve && IsCuGraph(Graph)) {
        fprintf(stderr,
                "[GraphRegisterSolved16NoBestCoverage] AfterCS "
                "FoundBestGraph=%u Result=0x%08x SpareGraph=%p\n",
                (unsigned)FoundBestGraph,
                (unsigned)Result,
                SpareGraph);
    }

CheckLimit:

    if (GraphReachedSolutionLimit(Graph) ||
        (Context->AlgorithmId == PerfectHashChm02AlgorithmId &&
         Context->TargetNumberOfSolutions &&
         Graph->SolutionNumber >= Context->TargetNumberOfSolutions)) {
        StopGraphSolving = TRUE;
    }

    if (StopGraphSolving) {
        PerfectHashContextEndSolveTimers(Context);
        SetStopSolving(Context);
        Result = PH_S_STOP_GRAPH_SOLVING;
    } else if (FoundBestGraph) {

        //
        // We only want to update the new graph pointer if we're using a new
        // graph for solving, otherwise, a downstream assertion will trip.
        //

        ASSERT(Result == PH_S_USE_NEW_GRAPH_FOR_SOLVING);
        ASSERT(SpareGraph != NULL);
        *NewGraphPointer = SpareGraph;
    }

    if (DebugCudaSolve && IsCuGraph(Graph)) {
        fprintf(stderr,
                "[GraphRegisterSolved16NoBestCoverage] Exit Result=0x%08x "
                "NewGraph=%p Stop=%u\n",
                (unsigned)Result,
                *NewGraphPointer,
                (unsigned)StopGraphSolving);
    }

    EVENT_WRITE_GRAPH_FOUND(Found);

    return Result;
}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

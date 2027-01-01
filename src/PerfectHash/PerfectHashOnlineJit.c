/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashOnlineJit.c

Abstract:

    Minimal C API wrapper for creating and querying 32-bit perfect hash
    tables with online mode and either RawDog JIT or LLVM JIT backends.

--*/

#include "stdafx.h"
#include "Chm01.h"
#include "Downsize64.h"
#include "PilotMphf.h"
#include "ChmOnline01RawDogEmit.h"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include "PerfectHashCudaSourceEmit.h"
#include "PerfectHashCudaPtxEmit.h"
#include "PerfectHashOnlineJitPrivate.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef PH_LINUX
#include <sys/mman.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PH_JIT_PREFETCH_L1(Addr) __builtin_prefetch((const void *)(Addr), 0, 3)
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#pragma warning(push)
#pragma warning(disable: 4255 4514 4668 4820 28251)
#include <xmmintrin.h>
#pragma warning(pop)
#define PH_JIT_PREFETCH_L1(Addr) _mm_prefetch((const char *)(Addr), _MM_HINT_T0)
#elif defined(_MSC_VER) && defined(_M_ARM64)
#define PH_JIT_PREFETCH_L1(Addr) __prefetch((const void *)(Addr))
#else
#define PH_JIT_PREFETCH_L1(Addr) ((void)(Addr))
#endif

//
// Limit the scalar layout hints to GCC on x86-64. The benefit varied
// with the linked entry address in GCC 13 builds for Zen 4.
//

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define PH_JIT_UNLIKELY(Expr) __builtin_expect(!!(Expr), 0)
#else
#define PH_JIT_UNLIKELY(Expr) (Expr)
#endif

extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

typedef
VOID
(PH_ONLINE_JIT_BATCH32_FN)(
    _In_reads_(Count) const ULONG *Keys,
    _Out_writes_(Count) PULONG Outputs,
    _In_ SIZE_T Count
    );
typedef PH_ONLINE_JIT_BATCH32_FN *PPH_ONLINE_JIT_BATCH32_FN;

#define PH_ONLINE_JIT_PAGE_FLAGS (                \
    PH_ONLINE_JIT_CREATE_FLAG_LARGE_PAGES |       \
    PH_ONLINE_JIT_CREATE_FLAG_DISABLE_LARGE_PAGES \
)

#define PH_ONLINE_JIT_VALID_CREATE_FLAGS (         \
    PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS |          \
    PH_ONLINE_JIT_CREATE_FLAG_PRESERVE_KEY_ORDER | \
    PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED |    \
    PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16 |      \
    PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE |          \
    PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE |          \
    PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT |      \
    PH_ONLINE_JIT_CREATE_FLAG_PILOT_AES |          \
    PH_ONLINE_JIT_CREATE_FLAG_DISABLE_ODD_SEEDS |  \
    PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE |         \
    PH_ONLINE_JIT_CREATE_FLAG_CACHE_SKEW |         \
    PH_ONLINE_JIT_CREATE_FLAG_DISABLE_CACHE_SKEW | \
    PH_ONLINE_JIT_PAGE_FLAGS                       \
)

static
_When_(Result != 0, _Post_satisfies_(return < 0))
int32_t
PhNormalizeOnlineJitResult(
    _In_ HRESULT Result
    )
{
    if (Result == S_OK) {
        return S_OK;
    }

    if (Result == PH_I_OUT_OF_MEMORY ||
        Result == PH_I_LOW_MEMORY ||
        Result == PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS) {
        return E_OUTOFMEMORY;
    }

    if (Result > 0) {
        return (int32_t)((uint32_t)Result | 0x80000000u);
    }

    return (int32_t)Result;
}

//
// Keep the existing context prefix for internal callers that supply their
// own context. PhOnlineJitOpen records the allocation size in Reserved.
// An older or caller-supplied context has no extension.
//

typedef struct _PH_ONLINE_JIT_BEST_GRAPH {
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type;
    ULONG Budget;
    ULONG Flags;
    ULONG Count;
    ULONG Width;
    ULONG Reserved;
    PVOID Keys;
} PH_ONLINE_JIT_BEST_GRAPH, *PPH_ONLINE_JIT_BEST_GRAPH;

typedef struct _PH_ONLINE_JIT_CONTEXT_EX {
    PH_ONLINE_JIT_CONTEXT Base;
    PH_FAST_RANGE_OPTIONS Banks;
    PH_ONLINE_JIT_BEST_GRAPH Best;
} PH_ONLINE_JIT_CONTEXT_EX, *PPH_ONLINE_JIT_CONTEXT_EX;

FORCEINLINE
PPH_FAST_RANGE_OPTIONS
PhOnlineJitBanks(
    _In_ PH_ONLINE_JIT_CONTEXT *Context
    )
{
    PPH_FAST_RANGE_OPTIONS Banks;

    if (Context->Reserved != sizeof(PH_ONLINE_JIT_CONTEXT_EX)) {
        return NULL;
    }
    Banks = &((PPH_ONLINE_JIT_CONTEXT_EX)Context)->Banks;
    return (Banks->Ratio1 || Banks->Ratio2 || Banks->Preset) ? Banks : NULL;
}

FORCEINLINE
PPH_ONLINE_JIT_BEST_GRAPH
PhOnlineJitBestGraph(
    _In_ PH_ONLINE_JIT_CONTEXT *Context
    )
{
    PPH_ONLINE_JIT_BEST_GRAPH Best;

    if (Context->Reserved != sizeof(PH_ONLINE_JIT_CONTEXT_EX)) {
        return NULL;
    }
    Best = &((PPH_ONLINE_JIT_CONTEXT_EX)Context)->Best;
    return Best->Type ? Best : NULL;
}

static
HRESULT
PhResolveOnlineJitCreateFlags(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ uint32_t Flags,
    _Out_ PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags,
    _Out_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags
    )
{
    if (!ARGUMENT_PRESENT(KeysLoadFlags) ||
        !ARGUMENT_PRESENT(TableCreateFlags)) {
        return E_POINTER;
    }

    if ((Flags & PH_ONLINE_JIT_PAGE_FLAGS) == PH_ONLINE_JIT_PAGE_FLAGS) {
        return E_INVALIDARG;
    }

    KeysLoadFlags->AsULong = 0;
    if ((Flags & PH_ONLINE_JIT_CREATE_FLAG_PRESERVE_KEY_ORDER) != 0) {
        KeysLoadFlags->PreserveKeyOrder = TRUE;
    } else if ((Flags & PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED) != 0) {
        KeysLoadFlags->KeysAreSorted = TRUE;
    } else {
        KeysLoadFlags->SortKeys = TRUE;
    }

    TableCreateFlags->AsULongLong = 0;
    TableCreateFlags->NoFileIo = TRUE;
    TableCreateFlags->Quiet = TRUE;
    TableCreateFlags->HashAllKeysFirst = TRUE;
    TableCreateFlags->TryLargePagesForTableData =
        !!(Flags & PH_ONLINE_JIT_CREATE_FLAG_LARGE_PAGES);
#if (defined(_M_AMD64) || defined(_M_X64) || defined(__x86_64__)) && !defined(PH_MAC)
    TableCreateFlags->TryUseAvx2HashFunction = TRUE;
    TableCreateFlags->TryUseAvx512HashFunction = TRUE;
#endif
    TableCreateFlags->DoNotTryUseHash16Impl =
        ((Flags & PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16) != 0) ? TRUE : FALSE;

    TableCreateFlags->UseCacheSkew =
        !!(Flags & PH_ONLINE_JIT_CREATE_FLAG_CACHE_SKEW);
    TableCreateFlags->DisableCacheSkew =
        !!(Flags & PH_ONLINE_JIT_CREATE_FLAG_DISABLE_CACHE_SKEW);

    if ((Flags & PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE) ||
        PhOnlineJitBanks(Context) ||
        TableCreateFlags->UseCacheSkew ||
        TableCreateFlags->DisableCacheSkew) {
        TableCreateFlags->UseFastRange = TRUE;
        TableCreateFlags->UseBipartiteGraph = TRUE;
        if (PhOnlineJitBanks(Context)) {
            TableCreateFlags->UseCacheSkew = !TableCreateFlags->DisableCacheSkew;
        }
    } else if ((Flags & PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE) != 0) {
        TableCreateFlags->UseBipartiteGraph = TRUE;
    }

    TableCreateFlags->DisableOddSeeds =
        ((Flags & PH_ONLINE_JIT_CREATE_FLAG_DISABLE_ODD_SEEDS) != 0)
            ? TRUE
            : FALSE;

    return S_OK;
}

//
// RNG, seed, literal seeds, two CUDA options, two FastRange ratios,
// coverage type, minimum size, two budgets, shortlist and subset.
//

#define PH_ONLINE_JIT_MAX_CREATE_PARAMS 13

//
// Carry the page policy with this synchronous create. Only the online
// JIT supplies this extended block with its inline parameter array.
// Ordinary Create callers still have to opt in to large pages.
//

typedef struct _PH_ONLINE_JIT_CREATE_PARAMETERS {
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Base;
    ULONG Flags;
    BOOL MatchSearchPages;
    const uint64_t *Keys64;
    PKEYS_SUBSET Projection;
    PH_CHM_OUTPUTS32 Outputs;
    HRESULT OutputResult;
    ULONG Reserved;
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[PH_ONLINE_JIT_MAX_CREATE_PARAMS];
} PH_ONLINE_JIT_CREATE_PARAMETERS, *PPH_ONLINE_JIT_CREATE_PARAMETERS;

//
// The online handle exposes no mutable Insert or Lookup methods.
// Allocate the table's zeroed values array in time to hold labels
// for the winning graph. CPU assignment must still finish on error.
// The synchronous creator checks OutputResult before publishing.
//

_Use_decl_annotations_
PPH_CHM_OUTPUTS32
PhPrepareChmOutputs32(
    PPERFECT_HASH_TABLE Table,
    ULONG NumberOfVertices
    )
{
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS Base;
    PPH_ONLINE_JIT_CREATE_PARAMETERS Create;
    PTABLE_INFO_ON_DISK Info;

    Base = Table->TableCreateParameters;
    if (!Base || Base->SizeOfStruct != sizeof(*Create)) {
        return NULL;
    }
    Create = (PPH_ONLINE_JIT_CREATE_PARAMETERS)Base;
    if (Base->Params != Create->Params || !Create->Outputs.Values) {
        return NULL;
    }

    Info = Table->TableInfoOnDisk;
    if (!Info || Info->NumberOfTableElements.QuadPart != NumberOfVertices) {
        return NULL;
    }
    Table->State.UsingOutputLabels32 = TRUE;
    Create->OutputResult = PerfectHashTableCreateValuesArray(Table, 0);
    if (FAILED(Create->OutputResult)) {
        return NULL;
    }
    Create->Outputs.Labels = (uint32_t *)Table->ValuesBaseAddress;
    return &Create->Outputs;
}

static
int
PhCompareProjectedKeys(
    _In_ const VOID *Left,
    _In_ const VOID *Right
    )
{
    ULONG A = *(const ULONG *)Left;
    ULONG B = *(const ULONG *)Right;

    return (A > B) - (A < B);
}

//
// The key loader computes a different projection for each input. Apply
// that same bitmap to a temporary subset for this synchronous solve.
// Never replace the original keys owned by the JIT context.
//

HRESULT
PhProjectOnlineJitKeysSubset(
    _In_ PPERFECT_HASH_KEYS Keys,
    _Inout_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS Base
    )
{
    PPH_ONLINE_JIT_CREATE_PARAMETERS Create;
    PULONG Values;
    ULONG Count;
    ULONG Index;

    if (Base->SizeOfStruct != sizeof(*Create)) {
        return S_OK;
    }
    Create = (PPH_ONLINE_JIT_CREATE_PARAMETERS)Base;
    if (Base->Params != Create->Params || !Create->Projection) {
        return S_OK;
    }
    if (!Keys->Flags.DownsizingOccurred) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Count = Create->Projection->NumberOfValues;
    Values = (PULONG)malloc(Count * sizeof(*Values));
    if (!Values) {
        return E_OUTOFMEMORY;
    }
    Create->Projection->Values = Values;
    PhDownsizeKeys64To32(Keys->Rtl,
                         Create->Keys64,
                         Count,
                         Keys->DownsizeBitmap,
                         Values);
    qsort(Values, Count, sizeof(*Values), PhCompareProjectedKeys);
    for (Index = 1; Index < Count; Index++) {
        if (Values[Index - 1] == Values[Index]) {
            return PH_E_INVALID_KEYS_SUBSET;
        }
    }
    return S_OK;
}

PVOID
PhAllocateChm01TableData(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ SIZE_T Size,
    _Out_ PBOOLEAN LargePages
    )
{
    PRTL Rtl = Table->Rtl;
    PVOID Buffer;
#if defined(PH_LINUX) || defined(PH_WINDOWS)
    SIZE_T Minimum = GetLargePageMinimum();
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS Base = Table->TableCreateParameters;
    BOOLEAN Disable = FALSE;
#endif

    //
    // Bank sizing and graph selection are complete. Only now consider
    // opportunistic backing for the retained Assigned array.
    //

    *LargePages = (Table->TableCreateFlags.TryLargePagesForTableData != 0);
#if defined(PH_LINUX) || defined(PH_WINDOWS)
    if (Base && Base->SizeOfStruct == sizeof(PH_ONLINE_JIT_CREATE_PARAMETERS)) {
        PPH_ONLINE_JIT_CREATE_PARAMETERS Create =
            (PPH_ONLINE_JIT_CREATE_PARAMETERS)Base;

        if (Base->Params == Create->Params) {
            Disable = !!(Create->Flags &
                         PH_ONLINE_JIT_CREATE_FLAG_DISABLE_LARGE_PAGES);
            if (!Create->MatchSearchPages && Minimum && Size >= Minimum) {
                *LargePages = !Disable;
            }
        }
    }
#endif

    Buffer = Rtl->Vtbl->TryLargePageVirtualAlloc(Rtl,
                                                NULL,
                                                Size,
                                                MEM_RESERVE | MEM_COMMIT,
                                                PAGE_READWRITE,
                                                LargePages);
#if defined(PH_LINUX) && defined(MADV_NOHUGEPAGE)
    if (Buffer && Disable) {
        (void)madvise(Buffer, Size, MADV_NOHUGEPAGE);
    }
#endif
    return Buffer;
}

static
VOID
PhPopulateOnlineJitCreateParameters(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ BOOLEAN CudaSolve,
    _In_ ULONG Flags,
    _Inout_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableFlags,
    _Out_ PPH_ONLINE_JIT_CREATE_PARAMETERS Create
    )
{
    ULONG ParamCount = 0;
    PPH_ONLINE_JIT_BEST_GRAPH Best = PhOnlineJitBestGraph(Context);
    PPH_FAST_RANGE_OPTIONS Banks = PhOnlineJitBanks(Context);
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Params = Create->Params;

    memset(Create, 0, sizeof(*Create));
    Create->Flags = Flags;

    if (CudaSolve || Context->HasDeterministicRngSeed != 0) {
        Params[ParamCount].Id = TableCreateParameterRngId;
        Params[ParamCount].AsRngId = PerfectHashRngPhilox43210Id;
        ParamCount++;
    }

    if (CudaSolve) {
        Params[ParamCount].Id = TableCreateParameterCuConcurrencyId;
        Params[ParamCount].AsULong = Context->CuConcurrency;
        ParamCount++;

        Params[ParamCount].Id = TableCreateParameterCuDevicesId;
        Params[ParamCount].AsValueArray.Values = &Context->CuDeviceOrdinal;
        Params[ParamCount].AsValueArray.NumberOfValues = 1;
        Params[ParamCount].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
        ParamCount++;
    }

    if (Best) {
        ULONG Options = Best->Flags;

        TableFlags->FindBestGraph = TRUE;
        TableFlags->TuneBestGraph =
            !!(Options & PH_ONLINE_JIT_BEST_GRAPH_FLAG_TUNE_BEST_GRAPH);
        TableFlags->TuneBestGraphWithScore =
            !!(Options & PH_ONLINE_JIT_BEST_GRAPH_FLAG_TUNE_WITH_SCORE);

        //
        // Keep the solver's page request for the retained buffer.
        // Only an explicit DISABLE_LARGE_PAGES asks Linux to opt out
        // of transparent huge pages on this mapping.
        //

        Create->MatchSearchPages = (
            TableFlags->TuneBestGraph ||
            Best->Type == BestCoverageTypeLowestWindowedEndpointPagesId ||
            Best->Type == BestCoverageTypeLowestSimulatedDtlbMissesId
        );

        Params[ParamCount].Id = TableCreateParameterBestCoverageTypeId;
        Params[ParamCount++].AsBestCoverageType = Best->Type;
        Params[ParamCount].Id =
            TableCreateParameterMinNumberOfKeysForFindBestGraphId;
        Params[ParamCount++].AsULong = 1;

        //
        // BestCoverageAttempts counts improvements. Bound the total
        // number of draws too, even if the first winner is unbeatable.
        // MaxSolveAttempts is only valid in first-graph-wins mode.
        //

        if (Options & PH_ONLINE_JIT_BEST_GRAPH_FLAG_FIXED_ATTEMPTS) {
            Params[ParamCount].Id = TableCreateParameterFixedAttemptsId;
        } else {
            if (!TableFlags->TuneBestGraph) {
                Params[ParamCount].Id =
                    TableCreateParameterBestCoverageAttemptsId;
                Params[ParamCount++].AsULongLong = Best->Budget;
            }
            Params[ParamCount].Id = TableCreateParameterMaxAttemptsId;
        }
        Params[ParamCount++].AsULong = Best->Budget;

        if (Options & PH_ONLINE_JIT_BEST_GRAPH_FLAG_SHORTLIST_5) {
            Params[ParamCount].Id =
                TableCreateParameterBestGraphShortlistCountId;
            Params[ParamCount++].AsULong = 5;
        }

        if (Best->Count) {
            PKEYS_SUBSET Subset = &Params[ParamCount].AsKeysSubset;

            Params[ParamCount++].Id = TableCreateParameterKeysSubsetId;
            Subset->NumberOfValues = Best->Count;
            Subset->ValueSizeInBytes = sizeof(ULONG);
            if (Best->Width == sizeof(ULONG)) {
                Subset->Values = (PULONG)Best->Keys;
            } else {
                Create->Keys64 = Best->Keys;
                Create->Projection = Subset;
            }
        }
    } else {
        Params[ParamCount].Id = TableCreateParameterMaxSolveAttemptsId;
        Params[ParamCount++].AsULong = (CudaSolve ?
            Context->CudaMaxSolveAttempts :
            (Context->MaxSolveAttempts ? Context->MaxSolveAttempts :
             PH_ONLINE_JIT_CPU_DEFAULT_MAX_SOLVE_ATTEMPTS));
    }

    if (Context->HasDeterministicRngSeed != 0) {
        Params[ParamCount].Id = TableCreateParameterRngSeedId;
        Params[ParamCount].AsULongLong =
            (ULONGLONG)Context->DeterministicRngSeed;
        ParamCount++;
    }

    if (Context->SeedCount > 0) {
        Params[ParamCount].Id = TableCreateParameterSeedsId;
        Params[ParamCount].AsValueArray.Values = Context->Seeds;
        Params[ParamCount].AsValueArray.NumberOfValues =
            (ULONG)Context->SeedCount;
        Params[ParamCount].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
        ParamCount++;
    }

    if (Banks) {
        if (Banks->Preset) {
            Params[ParamCount].Id =
                TableCreateParameterFastRangeAsymmetryPresetId;
            Params[ParamCount++].AsULong = Banks->Preset;
        }
        if (Banks->Ratio1) {
            Params[ParamCount].Id = TableCreateParameterFastRangeBank1RatioId;
            Params[ParamCount++].AsDouble = Banks->Ratio1;
        }
        if (Banks->Ratio2) {
            Params[ParamCount].Id = TableCreateParameterFastRangeBank2RatioId;
            Params[ParamCount++].AsDouble = Banks->Ratio2;
        }
    }

    Create->Base.SizeOfStruct = sizeof(*Create);
    Create->Base.NumberOfElements = ParamCount;
    Create->Base.Params = Params;
}

//
// Reject impossible CHM sizes before reading or copying 128-bit keys.
// Use the same element width and bank alignment that the
// solver will receive for the projected 32-bit keys.
//

HRESULT
PhOnlineJitCheckProjectedSize(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ ULONG NumberOfKeys,
    _In_ uint32_t Flags
    )
{
    PRTL Rtl = Context->Online->Rtl;
    PPH_FAST_RANGE_OPTIONS Banks = PhOnlineJitBanks(Context);
    PERFECT_HASH_KEYS_LOAD_FLAGS LoadFlags;
    PERFECT_HASH_TABLE_CREATE_FLAGS CreateFlags;
    HRESULT Result;

    Result = PhResolveOnlineJitCreateFlags(Context,
                                           Flags,
                                           &LoadFlags,
                                           &CreateFlags);
    if (FAILED(Result)) {
        return Result;
    }

    if (NumberOfKeys > PH_MAXIMUM_CHM_KEYS) {
        return PH_E_TOO_MANY_KEYS;
    }

    if (!CreateFlags.UseFastRange) {
        ULONG Edges = max(NumberOfKeys, 8u);
        ULONGLONG Vertices;

        Edges = (ULONG)Rtl->RoundUpPowerOfTwo32(Edges);
        Vertices = Rtl->RoundUpNextPowerOfTwo32(Edges);
        if (Vertices > UINT32_MAX) {
            return PH_E_TOO_MANY_VERTICES;
        }
        return S_OK;
    }

    {
        PERFECT_HASH_TABLE Table = { 0 };
        PPERFECT_HASH_CONTEXT Solver;
        PERFECT_HASH_KEYS Keys = { 0 };
        PH_FAST_RANGE_OPTIONS DefaultBanks = { 0 };
        PERFECT_HASH_TABLE_CREATE_PARAMETER SeedParam = { 0 };

#ifdef PH_WINDOWS
        C_ASSERT(__alignof(PERFECT_HASH_CONTEXT) <= MEMORY_ALLOCATION_ALIGNMENT);
#endif

        Solver = (PPERFECT_HASH_CONTEXT)calloc(1, sizeof(*Solver));
        if (!Solver) {
            return E_OUTOFMEMORY;
        }
        if (Context->SeedCount > 0) {
            Solver->UserSeeds = &SeedParam.AsValueArray;
        }
        Keys.NumberOfKeys.QuadPart = NumberOfKeys;
        Table.Keys = &Keys;
        Table.Context = Solver;
        Table.GraphImpl = 3;
        Table.TableCreateFlags = CreateFlags;
        Table.State.UsingCacheSkew = (CreateFlags.UseCacheSkew != FALSE);
        Result = PhChm01InitializeFastRangeBanks(&Table,
                                                 Banks ? Banks : &DefaultBanks);
        if (SUCCEEDED(Result) &&
            Table.RequestedNumberOfTableElements.QuadPart <= NumberOfKeys) {
            Result = PH_E_NUM_VERTICES_LESS_THAN_OR_EQUAL_NUM_EDGES;
        }
        free(Solver);
        return Result;
    }
}

static
uint32_t
PhEffectiveOnlineJitVectorWidth(
    _In_ PH_ONLINE_JIT_TABLE *Table
    )
{
    PPERFECT_HASH_TABLE_JIT Jit;

    if (!ARGUMENT_PRESENT(Table)) {
        return 0;
    }

    if (Table->CompiledVectorWidth != 0) {
        return Table->CompiledVectorWidth;
    }

    if (!ARGUMENT_PRESENT(Table->Table) ||
        !ARGUMENT_PRESENT(Table->Table->Jit) ||
        !Table->Table->Jit->Flags.Valid) {
        return 0;
    }

    Jit = Table->Table->Jit;
    if (Jit->Flags.Index32x16Compiled) {
        return 16;
    }
    if (Jit->Flags.Index32x8Compiled) {
        return 8;
    }
    if (Jit->Flags.Index32x4Compiled) {
        return 4;
    }
    if (Jit->Flags.Index32x2Compiled) {
        return 2;
    }
    if (Jit->Flags.Index32Compiled) {
        return 1;
    }

    return 0;
}

// The table owns this interface and its executable code. Callers quiesce
// lookups before recompiling or releasing the table (see the public API).
static
HRESULT
PhGetOnlineJitInterface(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _Out_ PPERFECT_HASH_TABLE_JIT_INTERFACE *Interface
    )
{
    if (!Table->Table) {
        return E_INVALIDARG;
    }
    if (!Table->Table->Jit || !Table->Table->Jit->Flags.Valid) {
        return E_NOINTERFACE;
    }
    *Interface = &Table->Table->JitInterface;
    return S_OK;
}

static
HRESULT
PhMapOnlineJitHashFunction(
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _Out_ PPERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    )
{
    if (!ARGUMENT_PRESENT(HashFunctionId)) {
        return E_POINTER;
    }

    switch (HashFunction) {
        case PhOnlineJitHashMultiplyShiftR:
            *HashFunctionId = PerfectHashHashMultiplyShiftRFunctionId;
            break;
        case PhOnlineJitHashMultiplyShiftRX:
            *HashFunctionId = PerfectHashHashMultiplyShiftRXFunctionId;
            break;
        case PhOnlineJitHashMulshrolate2RX:
            *HashFunctionId = PerfectHashHashMulshrolate2RXFunctionId;
            break;
        case PhOnlineJitHashMulshrolate4RX:
            *HashFunctionId = PerfectHashHashMulshrolate4RXFunctionId;
            break;
        case PhOnlineJitHashXorShiftMultiplyRX:
            *HashFunctionId = PerfectHashHashXorShiftMultiplyRXFunctionId;
            break;
        case PhOnlineJitHashMultiplyXorShiftMultiplyRX:
            *HashFunctionId =
                PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId;
            break;
        default:
            return E_INVALIDARG;
    }

    return S_OK;
}

static
HRESULT
PhValidateOnlineJitCreateFlags(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_ uint32_t Flags,
    _Out_ PPERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    )
{
    HRESULT Result;
    uint32_t OrderFlags;
    PPH_ONLINE_JIT_BEST_GRAPH Best = PhOnlineJitBestGraph(Context);

    Result = PhMapOnlineJitHashFunction(HashFunction, HashFunctionId);
    if (FAILED(Result)) {
        return Result;
    }

    if ((Flags & ~PH_ONLINE_JIT_VALID_CREATE_FLAGS) != 0 ||
        (Flags & PH_ONLINE_JIT_PAGE_FLAGS) == PH_ONLINE_JIT_PAGE_FLAGS) {
        return E_INVALIDARG;
    }

    OrderFlags = Flags & (
        PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS |
        PH_ONLINE_JIT_CREATE_FLAG_PRESERVE_KEY_ORDER |
        PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
    );

    if ((OrderFlags & (OrderFlags - 1u)) != 0) {
        return E_INVALIDARG;
    }

    if ((Flags & PH_ONLINE_JIT_CREATE_FLAG_CACHE_SKEW) &&
        (Flags & PH_ONLINE_JIT_CREATE_FLAG_DISABLE_CACHE_SKEW)) {
        return E_INVALIDARG;
    }

    if ((Flags & PH_ONLINE_JIT_CREATE_FLAG_PILOT_AES) &&
        !(Flags & PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT)) {
        return E_INVALIDARG;
    }

    if ((Flags & PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) &&
        (PhOnlineJitBanks(Context) || Best ||
         (Flags & ~(PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT |
                    PH_ONLINE_JIT_CREATE_FLAG_PILOT_AES |
                    PH_ONLINE_JIT_PAGE_FLAGS |
                    PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS |
                    PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED)))) {
        return E_INVALIDARG;
    }

    if (Flags & PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE) {
        if ((Flags & PH_ONLINE_JIT_CREATE_FLAG_DISABLE_LARGE_PAGES) ||
            !IsGoodPerfectHashHashFunctionId(*HashFunctionId) ||
            (Context->MaxConcurrency &&
             Context->CuConcurrency > Context->MaxConcurrency)) {
            return E_INVALIDARG;
        }

#ifdef PH_USE_CUDA
        if (Best &&
            (Best->Flags & PH_ONLINE_JIT_BEST_GRAPH_FLAG_TUNE_BEST_GRAPH)) {
            return PH_E_NOT_IMPLEMENTED;
        }
#else
        return PH_E_NOT_IMPLEMENTED;
#endif
    }

    return S_OK;
}

//
// Validate before projecting 128-bit keys. The CompactPilot projection
// forwards only the layout bit to the 64-bit constructor. Never silently
// turn a page override into automatic allocation.
//

HRESULT
PhValidateOnlineJitCreate(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_ uint32_t Flags,
    _Out_ PPERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    )
{
    PPH_ONLINE_JIT_BEST_GRAPH Best = PhOnlineJitBestGraph(Context);

    if (Best && Best->Count) {
        return E_INVALIDARG;
    }
    if ((Flags & PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) &&
        (Flags & PH_ONLINE_JIT_PAGE_FLAGS)) {
        return E_INVALIDARG;
    }
    return PhValidateOnlineJitCreateFlags(Context,
                                          HashFunction,
                                          Flags,
                                          HashFunctionId);
}

static
HRESULT
PhMapPerfectHashHashFunctionToOnlineJit(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _Out_ PH_ONLINE_JIT_HASH_FUNCTION *HashFunction
    )
{
    if (!ARGUMENT_PRESENT(HashFunction)) {
        return E_POINTER;
    }

    if (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
        *HashFunction = PhOnlineJitHashMultiplyShiftR;
    } else if (HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId) {
        *HashFunction = PhOnlineJitHashMultiplyShiftRX;
    } else if (HashFunctionId == PerfectHashHashMulshrolate2RXFunctionId) {
        *HashFunction = PhOnlineJitHashMulshrolate2RX;
    } else if (HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
        *HashFunction = PhOnlineJitHashMulshrolate4RX;
    } else if (HashFunctionId == PerfectHashHashXorShiftMultiplyRXFunctionId) {
        *HashFunction = PhOnlineJitHashXorShiftMultiplyRX;
    } else if (HashFunctionId ==
               PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId) {
        *HashFunction = PhOnlineJitHashMultiplyXorShiftMultiplyRX;
    } else {
        return E_INVALIDARG;
    }

    return S_OK;
}

static
HRESULT
PhApplyOnlineJitVectorWidth(
    _In_ ULONG VectorWidth,
    _Inout_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags
    )
{
    if (!ARGUMENT_PRESENT(CompileFlags)) {
        return E_POINTER;
    }

    switch (VectorWidth) {
        case 0:
        case 1:
            break;
        case 2:
            CompileFlags->JitIndex32x2 = TRUE;
            break;
        case 4:
            CompileFlags->JitIndex32x4 = TRUE;
            break;
        case 8:
            CompileFlags->JitIndex32x8 = TRUE;
            break;
        case 16:
            CompileFlags->JitIndex32x16 = TRUE;
            break;
        default:
            return E_INVALIDARG;
    }

    return S_OK;
}

static
HRESULT
PhCompileOnlineJitBackend(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ PH_ONLINE_JIT_BACKEND Backend,
    _In_ ULONG VectorWidth,
    _In_ PH_ONLINE_JIT_MAX_ISA JitMaxIsa
    )
{
    HRESULT Result;
    PERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags = {0};

    if (!ARGUMENT_PRESENT(Context) ||
        !ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Table->Table) ||
        !ARGUMENT_PRESENT(Table->Table->TableInfoOnDisk)) {
        return E_INVALIDARG;
    }

    CompileFlags.Jit = TRUE;

    switch (Backend) {
        case PhOnlineJitBackendRawDogJit:
            CompileFlags.JitBackendRawDog = TRUE;
            Result = PhApplyOnlineJitVectorWidth(VectorWidth, &CompileFlags);
            if (FAILED(Result)) {
                return Result;
            }
            break;

        case PhOnlineJitBackendLlvmJit:
            CompileFlags.JitBackendLlvm = TRUE;
            Result = PhApplyOnlineJitVectorWidth(VectorWidth,
                                                 &CompileFlags);
            if (FAILED(Result)) {
                return Result;
            }
            break;

        case PhOnlineJitBackendAuto:
            return E_INVALIDARG;

        default:
            return E_INVALIDARG;
    }

    CompileFlags.JitMaxIsa = (ULONG)JitMaxIsa;

    CompileFlags.JitRequireRequestedWidth = TRUE;
    return Context->Online->Vtbl->CompileTable(Context->Online,
                                               Table->Table,
                                               &CompileFlags);
}

static
HRESULT
PhEstimateCudaSourceBytes(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Flags,
    _Out_ PULONGLONG AllocationSizePointer
    )
{
    PTABLE_INFO_ON_DISK TableInfo;
    ULONGLONG NumberOfTableElements;
    ULONGLONG TableElementBytes;
    ULONGLONG ValuesPerLine;
    ULONGLONG CharsPerValue;
    ULONGLONG NumberOfLines;
    ULONGLONG BaseSize;
    ULONGLONG RequiredSize;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Table->TableInfoOnDisk) ||
        !ARGUMENT_PRESENT(AllocationSizePointer)) {
        return E_POINTER;
    }

    TableInfo = Table->TableInfoOnDisk;

    NumberOfTableElements = TableInfo->NumberOfTableElements.QuadPart;

    BaseSize = (Table->Context && Table->Context->SystemAllocationGranularity)
        ? Table->Context->SystemAllocationGranularity
        : 65536;
    if ((Flags & PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA) != 0) {
        TableElementBytes = 0;
    } else {
        if (TableInfo->AssignedElementSizeInBytes == sizeof(USHORT)) {
            ValuesPerLine = 4;
            CharsPerValue = 12;
        } else {
            ValuesPerLine = 4;
            CharsPerValue = 12;
        }
        NumberOfLines = (NumberOfTableElements + ValuesPerLine - 1) / ValuesPerLine;
        TableElementBytes =
            (NumberOfTableElements * CharsPerValue) +
            (NumberOfLines * 4) +
            32;
    }

    RequiredSize = (
        BaseSize +
        TableElementBytes +
        (256 * 1024)
    );

    *AllocationSizePointer = ALIGN_UP(RequiredSize, BaseSize);

    return S_OK;
}

#define PH_ONLINE_CUDA_INDENT() do { \
    *Output++ = ' ';                 \
    *Output++ = ' ';                 \
    *Output++ = ' ';                 \
    *Output++ = ' ';                 \
} while (0)

/*++

Routine Description:

    Estimates the maximum UTF-8 buffer size required to emit a standalone CUDA
    C++17 / NVRTC translation unit for a compact `PilotMphf` table.

Arguments:

    Pilot - Supplies a pointer to the solved `PH_PILOT_MPHF_TABLE`.

    Flags - Supplies `PH_ONLINE_JIT_CUDA_SOURCE_FLAG_*` emission flags.

    AllocationSizePointer - Receives the aligned allocation byte count.

Return Value:

    `S_OK` on success, `E_POINTER` on null pointers, or `E_OUTOFMEMORY` on
    64-bit arithmetic overflow.

--*/
static
HRESULT
PhEstimatePilotCudaSourceBytes(
    _In_ const PH_PILOT_MPHF_TABLE *Pilot,
    _In_ ULONG Flags,
    _Out_ PULONGLONG AllocationSizePointer
    )
{
    ULONGLONG RemapBytes;
    ULONGLONG PilotBytes;
    ULONGLONG TotalTableBytes;
    ULONGLONG ValuesPerLine;
    ULONGLONG CharsPerValue;
    ULONGLONG NumberOfLines;
    ULONGLONG TableElementBytes;
    ULONGLONG BaseSize;
    ULONGLONG OverheadBytes;
    ULONGLONG RequiredSize;

    if (!ARGUMENT_PRESENT(Pilot) ||
        !ARGUMENT_PRESENT(AllocationSizePointer)) {
        return E_POINTER;
    }

    RemapBytes = (ULONGLONG)Pilot->RemapCount * (ULONGLONG)sizeof(uint32_t);
    PilotBytes = (ULONGLONG)Pilot->TotalBuckets;
    if (PilotBytes > (~0ULL - RemapBytes)) {
        return E_OUTOFMEMORY;
    }
    TotalTableBytes = RemapBytes + PilotBytes;

    BaseSize = 65536ULL;
    OverheadBytes = BaseSize + (256ULL * 1024ULL);

    if ((Flags & PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA) != 0) {
        TableElementBytes = 0ULL;
    } else {
        ValuesPerLine = 12ULL;
        CharsPerValue = 8ULL;
        if (TotalTableBytes > ((~0ULL - OverheadBytes - BaseSize - 1024ULL) /
                               (CharsPerValue + 1ULL))) {
            return E_OUTOFMEMORY;
        }
        NumberOfLines = (TotalTableBytes + ValuesPerLine - 1ULL) /
                        ValuesPerLine;
        TableElementBytes =
            (TotalTableBytes * CharsPerValue) +
            (NumberOfLines * 8ULL) +
            64ULL;
    }

    if (TableElementBytes > (~0ULL - OverheadBytes - BaseSize)) {
        return E_OUTOFMEMORY;
    }
    RequiredSize = OverheadBytes + TableElementBytes;
    *AllocationSizePointer = ALIGN_UP(RequiredSize, BaseSize);

    return S_OK;
}

/*++

Routine Description:

    Emits a standalone CUDA C++17 / NVRTC translation unit implementing runtime
    key-to-index lookup for a compact `PilotMphf` table (supporting both 32-bit
    and full-width 64-bit keys).

Arguments:

    Wrapper - Supplies the online JIT wrapper owning `Wrapper->PilotTable`.

    Name - Supplies the generated C++ namespace identifier.

    Flags - Supplies `PH_ONLINE_JIT_CUDA_SOURCE_FLAG_*` emission flags.

    Capacity - Supplies the size of the zeroed output buffer in bytes.

    Base - Supplies the output buffer sized by `PhEstimatePilotCudaSourceBytes`.

    NumberOfBytesWrittenPointer - Receives the exact number of bytes emitted.

Return Value:

    `S_OK` on success, or an appropriate `HRESULT` error code.

--*/
static
HRESULT
PhEmitOnlinePilotCudaSource(
    _In_ const PH_ONLINE_JIT_TABLE *Wrapper,
    _In_ PCSTRING Name,
    _In_ ULONG Flags,
    _In_ ULONGLONG Capacity,
    _Inout_updates_bytes_(Capacity) PCHAR Base,
    _Out_ PULONGLONG NumberOfBytesWrittenPointer
    )
{
    PCHAR Output;
    const PH_PILOT_MPHF_TABLE *Pilot;
    ULONGLONG RemapBytes;
    ULONGLONG TotalTableBytes;
    ULONGLONG Index;
    ULONG RemapIndex;
    ULONG ByteShift;
    ULONG Count;
    ULONG RemapWord;
    BYTE ByteValue;
    BOOLEAN OmitTableData;
    STRING DecimalString;
    CHAR DecimalBuffer[32];

    if (!ARGUMENT_PRESENT(Wrapper) ||
        !ARGUMENT_PRESENT(Wrapper->PilotTable) ||
        !ARGUMENT_PRESENT(Name) ||
        !ARGUMENT_PRESENT(Name->Buffer) ||
        !ARGUMENT_PRESENT(Base) ||
        !ARGUMENT_PRESENT(NumberOfBytesWrittenPointer)) {
        return E_POINTER;
    }

    Pilot = Wrapper->PilotTable;
    if (!ARGUMENT_PRESENT(Pilot->Pilots) ||
        (Pilot->RemapCount > 0u && !ARGUMENT_PRESENT(Pilot->Remap))) {
        return E_POINTER;
    }

    RemapBytes = (ULONGLONG)Pilot->RemapCount * (ULONGLONG)sizeof(uint32_t);
    TotalTableBytes = RemapBytes + (ULONGLONG)Pilot->TotalBuckets;
    if (TotalTableBytes == 0ULL) {
        return E_INVALIDARG;
    }
    OmitTableData =
        ((Flags & PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA) != 0);

    UNREFERENCED_PARAMETER(Capacity);
    Output = Base;
    DecimalString.Buffer = DecimalBuffer;
    DecimalString.Length = 0;
    DecimalString.MaximumLength = sizeof(DecimalBuffer);

    OUTPUT_RAW("// Auto-generated by Perfect Hash online JIT (PilotMphf).\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_ONLINE_JIT_INDEX_KERNEL_NAME\n");
    OUTPUT_RAW("#define PERFECTHASH_ONLINE_JIT_INDEX_KERNEL_NAME index_kernel\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME\n");
    OUTPUT_RAW("#define PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME "
               "index_smem_kernel\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_CUDA_HOST_DEVICE\n");
    OUTPUT_RAW("#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_HOST_DEVICE "
               "__host__ __device__ __forceinline__\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_HOST_DEVICE inline\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_CUDA_TABLE_STORAGE\n");
    OUTPUT_RAW("#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_TABLE_STORAGE "
               "static __device__ constexpr\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL 1\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_TABLE_STORAGE inline constexpr\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL 0\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL 0\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#endif\n\n");
    OUTPUT_RAW("#if defined(__CUDACC_RTC__)\n");
    OUTPUT_RAW("#if !defined(PERFECTHASH_CUDA_NO_NVRTC_STDINT_ALIASES)\n");
    OUTPUT_RAW("#if defined(__has_include)\n");
    OUTPUT_RAW("#if __has_include(<stddef.h>)\n");
    OUTPUT_RAW("#include <stddef.h>\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#if __has_include(<stdint.h>)\n");
    OUTPUT_RAW("#include <stdint.h>\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_NVRTC_INCLUDED_STDINT 1\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("using size_t = decltype(sizeof(0));\n");
    OUTPUT_RAW("using uint8_t = unsigned char;\n");
    OUTPUT_RAW("using uint16_t = unsigned short;\n");
    OUTPUT_RAW("using uint32_t = unsigned int;\n");
    OUTPUT_RAW("#if !defined(PERFECTHASH_CUDA_NVRTC_INCLUDED_STDINT) && "
               "!defined(UINT64_MAX)\n");
    OUTPUT_RAW("using uint64_t = unsigned long long;\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("#include <stddef.h>\n");
    OUTPUT_RAW("#include <stdint.h>\n");
    OUTPUT_RAW("#endif\n\n");

    OUTPUT_RAW("namespace perfecthash::generated::");
    OUTPUT_STRING(Name);
    OUTPUT_RAW(" {\n\n");

    OUTPUT_RAW("inline constexpr uint32_t algorithm_id = ");
    OUTPUT_INT(PH_ONLINE_JIT_METRICS_ALGORITHM_PILOT_MPHF);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t hash_function_id = ");
    OUTPUT_INT((ULONG)Wrapper->HashFunction);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t mask_function_id = 0u;\n\n");

    OUTPUT_RAW("inline constexpr uint32_t key_size_bytes = ");
    OUTPUT_INT(Pilot->KeySizeInBytes);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t original_key_size_bytes = ");
    OUTPUT_INT(Pilot->KeySizeInBytes);
    OUTPUT_RAW("u;\n");

    OUTPUT_RAW("inline constexpr size_t number_of_keys = ");
    DecimalString.Length = 0;
    AppendLongLongIntegerToString(
        &DecimalString,
        (ULONGLONG)Pilot->NumberOfKeys,
        CountNumberOfLongLongDigitsInline((ULONGLONG)Pilot->NumberOfKeys),
        '\0'
    );
    OUTPUT_STRING(&DecimalString);
    OUTPUT_RAW(";\n");

    OUTPUT_RAW("inline constexpr size_t number_of_table_elements = ");
    DecimalString.Length = 0;
    AppendLongLongIntegerToString(
        &DecimalString,
        TotalTableBytes,
        CountNumberOfLongLongDigitsInline(TotalTableBytes),
        '\0'
    );
    OUTPUT_STRING(&DecimalString);
    OUTPUT_RAW(";\n\n");

    OUTPUT_RAW("inline constexpr uint64_t global_seed = ");
    OUTPUT_HEX64((ULONGLONG)Pilot->GlobalSeed);
    OUTPUT_RAW("ULL;\n");
    OUTPUT_RAW("inline constexpr uint32_t num_parts = ");
    OUTPUT_INT(Pilot->NumParts);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t buckets_per_part = ");
    OUTPUT_INT(Pilot->BucketsPerPart);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t slots_per_part = ");
    OUTPUT_INT(Pilot->SlotsPerPart);
    OUTPUT_RAW("u;\n");

    OUTPUT_RAW("inline constexpr size_t total_buckets = ");
    DecimalString.Length = 0;
    AppendLongLongIntegerToString(
        &DecimalString,
        (ULONGLONG)Pilot->TotalBuckets,
        CountNumberOfLongLongDigitsInline((ULONGLONG)Pilot->TotalBuckets),
        '\0'
    );
    OUTPUT_STRING(&DecimalString);
    OUTPUT_RAW(";\n");

    OUTPUT_RAW("inline constexpr size_t remap_count = ");
    DecimalString.Length = 0;
    AppendLongLongIntegerToString(
        &DecimalString,
        (ULONGLONG)Pilot->RemapCount,
        CountNumberOfLongLongDigitsInline((ULONGLONG)Pilot->RemapCount),
        '\0'
    );
    OUTPUT_STRING(&DecimalString);
    OUTPUT_RAW(";\n");
    OUTPUT_RAW("inline constexpr size_t remap_bytes = remap_count * 4u;\n\n");

    if (Pilot->KeySizeInBytes <= 4u) {
        OUTPUT_RAW("using key_type = uint32_t;\n");
        OUTPUT_RAW("using original_key_type = uint32_t;\n");
    } else {
        OUTPUT_RAW("using key_type = uint64_t;\n");
        OUTPUT_RAW("using original_key_type = uint64_t;\n");
    }
    OUTPUT_RAW("using table_data_type = unsigned char;\n\n");

    OUTPUT_RAW("inline constexpr size_t table_data_bytes =\n"
               "    sizeof(table_data_type) * number_of_table_elements;\n");
    OUTPUT_RAW("inline constexpr size_t required_smem_bytes =\n"
               "    (table_data_bytes + 7u) & ~static_cast<size_t>(7u);\n\n");

    if (OmitTableData) {
        OUTPUT_RAW("inline constexpr bool has_embedded_table_data = false;\n\n");
        OUTPUT_RAW("// table_data is supplied by the consumer at runtime.\n\n");
    } else {
        OUTPUT_RAW("inline constexpr bool has_embedded_table_data = true;\n\n");
        OUTPUT_RAW("alignas(4) PERFECTHASH_CUDA_TABLE_STORAGE table_data_type "
                   "table_data[number_of_table_elements] = {\n");
        Count = 0;
        for (RemapIndex = 0; RemapIndex < Pilot->RemapCount; RemapIndex++) {
            RemapWord = (ULONG)Pilot->Remap[RemapIndex];
            for (ByteShift = 0; ByteShift < 32u; ByteShift += 8u) {
                if (Count == 0u) {
                    PH_ONLINE_CUDA_INDENT();
                }
                ByteValue = (BYTE)((RemapWord >> ByteShift) & 0xFFu);
                *Output++ = '0';
                *Output++ = 'x';
                *Output++ = IntegerToCharTable[(ByteValue >> 4u) & 0xFu];
                *Output++ = IntegerToCharTable[ByteValue & 0xFu];
                *Output++ = ',';
                if (++Count == 12u) {
                    Count = 0u;
                    *Output++ = '\n';
                } else {
                    *Output++ = ' ';
                }
            }
        }
        for (Index = 0; Index < Pilot->TotalBuckets; Index++) {
            if (Count == 0u) {
                PH_ONLINE_CUDA_INDENT();
            }
            ByteValue = (BYTE)Pilot->Pilots[Index];
            *Output++ = '0';
            *Output++ = 'x';
            *Output++ = IntegerToCharTable[(ByteValue >> 4u) & 0xFu];
            *Output++ = IntegerToCharTable[ByteValue & 0xFu];
            *Output++ = ',';
            if (++Count == 12u) {
                Count = 0u;
                *Output++ = '\n';
            } else {
                *Output++ = ' ';
            }
        }
        if (*(Output - 1) == ' ') {
            *(Output - 1) = '\n';
        }
        OUTPUT_RAW("};\n\n");
    }

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE constexpr uint64_t "
               "mask_from_bits(uint32_t bits) noexcept {\n");
    OUTPUT_RAW("    return (bits >= 64u) ? ~0ULL : ((1ULL << bits) - 1ULL);\n");
    OUTPUT_RAW("}\n");
    OUTPUT_RAW("inline constexpr uint64_t key_mask = "
               "mask_from_bits(key_size_bytes * 8u);\n");
    OUTPUT_RAW("inline constexpr uint64_t original_key_mask = "
               "mask_from_bits(original_key_size_bytes * 8u);\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE key_type "
               "downsize_key(uint64_t key) noexcept {\n");
    OUTPUT_RAW("    return static_cast<key_type>(key & key_mask);\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint64_t "
               "pilot_mix64(uint64_t value) noexcept {\n");
    OUTPUT_RAW("    value ^= value >> 30u;\n");
    OUTPUT_RAW("    value *= 0xBF58476D1CE4E5B9ULL;\n");
    OUTPUT_RAW("    value ^= value >> 27u;\n");
    OUTPUT_RAW("    value *= 0x94D049BB133111EBULL;\n");
    OUTPUT_RAW("    value ^= value >> 31u;\n");
    OUTPUT_RAW("    return value;\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint64_t "
               "pilot_coeff64(unsigned char pilot) noexcept {\n");
    OUTPUT_RAW("    uint64_t x = (static_cast<uint64_t>(pilot) + 1ULL) * "
               "0x9E3779B97F4A7C15ULL;\n");
    OUTPUT_RAW("    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;\n");
    OUTPUT_RAW("    return x | 1ULL;\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t\n"
               "pilot_hash_slot_with_coeff(uint64_t hx, uint64_t coeff) "
               "noexcept {\n");
    OUTPUT_RAW("    const uint64_t a = hx ^ coeff;\n");
    OUTPUT_RAW("    uint64_t lo;\n");
    OUTPUT_RAW("    uint64_t hi;\n");
    OUTPUT_RAW("#if defined(__CUDA_ARCH__)\n");
    OUTPUT_RAW("    lo = a * coeff;\n");
    OUTPUT_RAW("    hi = __umul64hi(a, coeff);\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("    const uint64_t a0 = static_cast<uint32_t>(a);\n");
    OUTPUT_RAW("    const uint64_t a1 = a >> 32u;\n");
    OUTPUT_RAW("    const uint64_t b0 = static_cast<uint32_t>(coeff);\n");
    OUTPUT_RAW("    const uint64_t b1 = coeff >> 32u;\n");
    OUTPUT_RAW("    const uint64_t p00 = a0 * b0;\n");
    OUTPUT_RAW("    const uint64_t p01 = a0 * b1;\n");
    OUTPUT_RAW("    const uint64_t p10 = a1 * b0;\n");
    OUTPUT_RAW("    const uint64_t p11 = a1 * b1;\n");
    OUTPUT_RAW("    const uint64_t mid =\n"
               "        (p00 >> 32u) + static_cast<uint32_t>(p01) +\n"
               "        static_cast<uint32_t>(p10);\n");
    OUTPUT_RAW("    lo = (p00 & 0xFFFFFFFFULL) | (mid << 32u);\n");
    OUTPUT_RAW("    hi = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("    const uint64_t fold = lo ^ hi;\n");
    OUTPUT_RAW("    const uint32_t mix32 =\n"
               "        static_cast<uint32_t>(fold >> 32u) ^ "
               "static_cast<uint32_t>(fold);\n");
    OUTPUT_RAW("    return static_cast<uint32_t>(\n"
               "        (static_cast<uint64_t>(mix32) * "
               "static_cast<uint64_t>(slots_per_part)) >> 32u);\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("struct pilot_bucket_info_type {\n");
    OUTPUT_RAW("    uint64_t hx;\n");
    OUTPUT_RAW("    size_t global_bucket;\n");
    OUTPUT_RAW("    uint32_t part;\n");
    OUTPUT_RAW("};\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE pilot_bucket_info_type\n"
               "pilot_bucket_from_key(original_key_type key) noexcept {\n");
    OUTPUT_RAW("    const uint64_t key64 =\n"
               "        static_cast<uint64_t>(key) & original_key_mask;\n");
    OUTPUT_RAW("    const uint64_t hx = pilot_mix64(key64 ^ global_seed);\n");
    OUTPUT_RAW("    const uint32_t h_top = static_cast<uint32_t>(hx >> 32u);\n");
    OUTPUT_RAW("    uint32_t part;\n");
    OUTPUT_RAW("    uint32_t rem;\n");
    OUTPUT_RAW("    if constexpr (num_parts == 1u) {\n");
    OUTPUT_RAW("        part = 0u;\n");
    OUTPUT_RAW("        rem = h_top;\n");
    OUTPUT_RAW("    } else {\n");
    OUTPUT_RAW("        const uint64_t part_prod =\n"
               "            static_cast<uint64_t>(h_top) * "
               "static_cast<uint64_t>(num_parts);\n");
    OUTPUT_RAW("        part = static_cast<uint32_t>(part_prod >> 32u);\n");
    OUTPUT_RAW("        rem = static_cast<uint32_t>(part_prod);\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    const uint32_t sq = static_cast<uint32_t>(\n"
               "        (static_cast<uint64_t>(rem) * "
               "static_cast<uint64_t>(rem)) >> 32u);\n");
    OUTPUT_RAW("    const uint32_t skew = sq - (sq >> 2u) + (rem >> 2u);\n");
    OUTPUT_RAW("    const uint32_t rel_bucket = static_cast<uint32_t>(\n"
               "        (static_cast<uint64_t>(skew) * "
               "static_cast<uint64_t>(buckets_per_part)) >> 32u);\n");
    OUTPUT_RAW("    const size_t global_bucket =\n"
               "        static_cast<size_t>(part) * "
               "static_cast<size_t>(buckets_per_part) +\n"
               "        static_cast<size_t>(rel_bucket);\n");
    OUTPUT_RAW("    return pilot_bucket_info_type{hx, global_bucket, part};\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t\n"
               "load_global_table_value(const table_data_type* global_table,\n"
               "                        size_t index) noexcept {\n");
    OUTPUT_RAW("#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)\n");
    OUTPUT_RAW("    return static_cast<uint32_t>("
               "__ldg(global_table + index));\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("    return static_cast<uint32_t>(global_table[index]);\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t\n"
               "load_remap_value(const table_data_type* table,\n"
               "                 size_t remap_index) noexcept {\n");
    OUTPUT_RAW("    const size_t base = remap_index * 4u;\n");
    OUTPUT_RAW("    return static_cast<uint32_t>(table[base]) |\n"
               "           (static_cast<uint32_t>(table[base + 1u]) << 8u) |\n"
               "           (static_cast<uint32_t>(table[base + 2u]) << 16u) |\n"
               "           (static_cast<uint32_t>(table[base + 3u]) << 24u);\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t\n"
               "load_global_remap_value(const table_data_type* global_table,\n"
               "                        size_t remap_index) noexcept {\n");
    OUTPUT_RAW("    const size_t base = remap_index * 4u;\n");
    OUTPUT_RAW("    return load_global_table_value(global_table, base) |\n"
               "           (load_global_table_value(global_table, base + 1u) "
               "<< 8u) |\n"
               "           (load_global_table_value(global_table, base + 2u) "
               "<< 16u) |\n"
               "           (load_global_table_value(global_table, base + 3u) "
               "<< 24u);\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t\n"
               "pilot_finalize_slot(const pilot_bucket_info_type& info,\n"
               "                    unsigned char pilot,\n"
               "                    const table_data_type* table) noexcept {\n");
    OUTPUT_RAW("    const uint32_t rel_slot =\n"
               "        pilot_hash_slot_with_coeff(info.hx, "
               "pilot_coeff64(pilot));\n");
    OUTPUT_RAW("    const uint64_t global_slot =\n"
               "        static_cast<uint64_t>(info.part) * "
               "static_cast<uint64_t>(slots_per_part) +\n"
               "        static_cast<uint64_t>(rel_slot);\n");
    OUTPUT_RAW("    if (global_slot < static_cast<uint64_t>(number_of_keys)) {\n");
    OUTPUT_RAW("        return static_cast<uint32_t>(global_slot);\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    return load_remap_value(\n"
               "        table,\n"
               "        static_cast<size_t>(global_slot - "
               "static_cast<uint64_t>(number_of_keys)));\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t\n"
               "pilot_finalize_slot_global(\n"
               "    const pilot_bucket_info_type& info,\n"
               "    unsigned char pilot,\n"
               "    const table_data_type* global_table) noexcept {\n");
    OUTPUT_RAW("    const uint32_t rel_slot =\n"
               "        pilot_hash_slot_with_coeff(info.hx, "
               "pilot_coeff64(pilot));\n");
    OUTPUT_RAW("    const uint64_t global_slot =\n"
               "        static_cast<uint64_t>(info.part) * "
               "static_cast<uint64_t>(slots_per_part) +\n"
               "        static_cast<uint64_t>(rel_slot);\n");
    OUTPUT_RAW("    if (global_slot < static_cast<uint64_t>(number_of_keys)) {\n");
    OUTPUT_RAW("        return static_cast<uint32_t>(global_slot);\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    return load_global_remap_value(\n"
               "        global_table,\n"
               "        static_cast<size_t>(global_slot - "
               "static_cast<uint64_t>(number_of_keys)));\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t index_from_key(\n"
               "    original_key_type key, const table_data_type* table) "
               "noexcept {\n");
    OUTPUT_RAW("    const pilot_bucket_info_type info = "
               "pilot_bucket_from_key(key);\n");
    OUTPUT_RAW("    const unsigned char pilot =\n"
               "        table[remap_bytes + info.global_bucket];\n");
    OUTPUT_RAW("    return pilot_finalize_slot(info, pilot, table);\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t\n"
               "index_from_key_global(original_key_type key,\n"
               "                      const table_data_type* global_table) "
               "noexcept {\n");
    OUTPUT_RAW("    const pilot_bucket_info_type info = "
               "pilot_bucket_from_key(key);\n");
    OUTPUT_RAW("    const unsigned char pilot = static_cast<unsigned char>(\n"
               "        load_global_table_value(global_table,\n"
               "                                remap_bytes + "
               "info.global_bucket));\n");
    OUTPUT_RAW("    return pilot_finalize_slot_global("
               "info, pilot, global_table);\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n\n");

    OUTPUT_RAW("__device__ __forceinline__ size_t "
               "dynamic_smem_size_bytes() noexcept {\n");
    OUTPUT_RAW("    unsigned bytes = 0u;\n");
    OUTPUT_RAW("#if defined(__CUDA_ARCH__)\n");
    OUTPUT_RAW("    asm(\"mov.u32 %0, %%dynamic_smem_size;\" : \"=r\"(bytes));\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("    return static_cast<size_t>(bytes);\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__device__ __forceinline__ void load_table_to_smem(\n"
               "    table_data_type* smem_table,\n"
               "    const table_data_type* global_table) noexcept {\n");
    OUTPUT_RAW("    const size_t block_threads =\n"
               "        static_cast<size_t>(blockDim.x) *\n"
               "        static_cast<size_t>(blockDim.y) *\n"
               "        static_cast<size_t>(blockDim.z);\n");
    OUTPUT_RAW("    const size_t flat_tid =\n"
               "        (static_cast<size_t>(threadIdx.z) *\n"
               "             static_cast<size_t>(blockDim.y) +\n"
               "         static_cast<size_t>(threadIdx.y)) *\n"
               "            static_cast<size_t>(blockDim.x) +\n"
               "        static_cast<size_t>(threadIdx.x);\n");
    OUTPUT_RAW("    for (size_t idx = flat_tid;\n"
               "         idx < number_of_table_elements;\n"
               "         idx += block_threads) {\n");
    OUTPUT_RAW("        if constexpr (!has_embedded_table_data ||\n"
               "                      (PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL != 0)) {\n");
    OUTPUT_RAW("            smem_table[idx] = static_cast<table_data_type>(\n"
               "                load_global_table_value(global_table, idx));\n");
    OUTPUT_RAW("        } else {\n");
    OUTPUT_RAW("            smem_table[idx] = global_table[idx];\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    __syncthreads();\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__device__ __forceinline__ uint32_t index_from_key_smem(\n"
               "    original_key_type key,\n"
               "    const table_data_type* smem_table) noexcept {\n");
    OUTPUT_RAW("    return index_from_key(key, smem_table);\n");
    OUTPUT_RAW("}\n\n");

    if ((Flags & PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_KERNELS) == 0) {
        if (OmitTableData) {
            OUTPUT_RAW("__global__ void "
                       "PERFECTHASH_ONLINE_JIT_INDEX_KERNEL_NAME(\n"
                       "    const original_key_type* query_keys,\n"
                       "    const table_data_type* table_data,\n"
                       "    uint32_t* out, size_t count) {\n");
            OUTPUT_RAW("    const table_data_type* tbl = table_data;\n");
        } else {
            OUTPUT_RAW("__global__ void "
                       "PERFECTHASH_ONLINE_JIT_INDEX_KERNEL_NAME(\n"
                       "    const original_key_type* query_keys,\n"
                       "    uint32_t* out, size_t count) {\n");
            OUTPUT_RAW("    const table_data_type* tbl = "
                       "perfecthash::generated::");
            OUTPUT_STRING(Name);
            OUTPUT_RAW("::table_data;\n");
        }
        OUTPUT_RAW("    constexpr size_t kItemsPerThread = 8u;\n");
        OUTPUT_RAW("    const size_t block_threads =\n"
                   "        static_cast<size_t>(blockDim.x) *\n"
                   "        static_cast<size_t>(blockDim.y) *\n"
                   "        static_cast<size_t>(blockDim.z);\n");
        OUTPUT_RAW("    const size_t flat_tid =\n"
                   "        (static_cast<size_t>(threadIdx.z) *\n"
                   "             static_cast<size_t>(blockDim.y) +\n"
                   "         static_cast<size_t>(threadIdx.y)) *\n"
                   "            static_cast<size_t>(blockDim.x) +\n"
                   "        static_cast<size_t>(threadIdx.x);\n");
        OUTPUT_RAW("    const size_t grid_blocks =\n"
                   "        static_cast<size_t>(gridDim.x) *\n"
                   "        static_cast<size_t>(gridDim.y) *\n"
                   "        static_cast<size_t>(gridDim.z);\n");
        OUTPUT_RAW("    const size_t flat_bid =\n"
                   "        (static_cast<size_t>(blockIdx.z) *\n"
                   "             static_cast<size_t>(gridDim.y) +\n"
                   "         static_cast<size_t>(blockIdx.y)) *\n"
                   "            static_cast<size_t>(gridDim.x) +\n"
                   "        static_cast<size_t>(blockIdx.x);\n");
        OUTPUT_RAW("    const size_t tile_items = "
                   "block_threads * kItemsPerThread;\n");
        OUTPUT_RAW("    const size_t full_tiles = count / tile_items;\n");
        OUTPUT_RAW("    const size_t total_tiles =\n"
                   "        full_tiles + ((count % tile_items) != 0u ? 1u : 0u);\n");
        OUTPUT_RAW("    size_t tile_idx = flat_bid;\n");
        OUTPUT_RAW("    while (tile_idx < total_tiles) {\n");
        OUTPUT_RAW("        const size_t tile_base = tile_idx * tile_items;\n");
        OUTPUT_RAW("        if (tile_idx < full_tiles) {\n");
        OUTPUT_RAW("            original_key_type local_keys[kItemsPerThread];\n");
        OUTPUT_RAW("            pilot_bucket_info_type "
                   "local_info[kItemsPerThread];\n");
        OUTPUT_RAW("            unsigned char local_pilots[kItemsPerThread];\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                local_keys[item] =\n"
                   "                    query_keys[tile_base + "
                   "item * block_threads + flat_tid];\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                local_info[item] = "
                   "pilot_bucket_from_key(local_keys[item]);\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                if constexpr (!has_embedded_table_data ||\n"
                   "                              (PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL != 0)) {\n");
        OUTPUT_RAW("                    local_pilots[item] = "
                   "static_cast<unsigned char>(\n"
                   "                        load_global_table_value(\n"
                   "                            tbl,\n"
                   "                            remap_bytes + "
                   "local_info[item].global_bucket));\n");
        OUTPUT_RAW("                } else {\n");
        OUTPUT_RAW("                    local_pilots[item] =\n"
                   "                        tbl[remap_bytes + "
                   "local_info[item].global_bucket];\n");
        OUTPUT_RAW("                }\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                if constexpr (!has_embedded_table_data ||\n"
                   "                              (PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL != 0)) {\n");
        OUTPUT_RAW("                    out[tile_base + item * block_threads + "
                   "flat_tid] =\n"
                   "                        pilot_finalize_slot_global(\n"
                   "                            local_info[item],\n"
                   "                            local_pilots[item],\n"
                   "                            tbl);\n");
        OUTPUT_RAW("                } else {\n");
        OUTPUT_RAW("                    out[tile_base + item * block_threads + "
                   "flat_tid] =\n"
                   "                        pilot_finalize_slot(\n"
                   "                            local_info[item],\n"
                   "                            local_pilots[item],\n"
                   "                            tbl);\n");
        OUTPUT_RAW("                }\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("        } else {\n");
        OUTPUT_RAW("            const size_t tile_rem = count - tile_base;\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                const size_t item_offset =\n"
                   "                    item * block_threads + flat_tid;\n");
        OUTPUT_RAW("                if (item_offset < tile_rem) {\n");
        OUTPUT_RAW("                    const size_t idx = tile_base + item_offset;\n");
        OUTPUT_RAW("                    if constexpr (!has_embedded_table_data ||\n"
                   "                                  (PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL != 0)) {\n");
        OUTPUT_RAW("                        out[idx] =\n"
                   "                            index_from_key_global("
                   "query_keys[idx], tbl);\n");
        OUTPUT_RAW("                    } else {\n");
        OUTPUT_RAW("                        out[idx] =\n"
                   "                            index_from_key("
                   "query_keys[idx], tbl);\n");
        OUTPUT_RAW("                    }\n");
        OUTPUT_RAW("                }\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("        }\n");
        OUTPUT_RAW("        if (total_tiles - tile_idx <= grid_blocks) { break; }\n");
        OUTPUT_RAW("        tile_idx += grid_blocks;\n");
        OUTPUT_RAW("    }\n");
        OUTPUT_RAW("}\n\n");

        OUTPUT_RAW("// Launch with at least `required_smem_bytes` of dynamic "
                   "shared memory.\n");
        if (OmitTableData) {
            OUTPUT_RAW("__global__ void "
                       "PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME(\n"
                       "    const original_key_type* query_keys,\n"
                       "    const table_data_type* table_data,\n"
                       "    uint32_t* out, size_t count) {\n");
            OUTPUT_RAW("    const table_data_type* tbl = table_data;\n");
        } else {
            OUTPUT_RAW("__global__ void "
                       "PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME(\n"
                       "    const original_key_type* query_keys,\n"
                       "    uint32_t* out, size_t count) {\n");
            OUTPUT_RAW("    const table_data_type* tbl = "
                       "perfecthash::generated::");
            OUTPUT_STRING(Name);
            OUTPUT_RAW("::table_data;\n");
        }
        OUTPUT_RAW("    constexpr size_t kItemsPerThread = 8u;\n");
        OUTPUT_RAW("    const size_t block_threads =\n"
                   "        static_cast<size_t>(blockDim.x) *\n"
                   "        static_cast<size_t>(blockDim.y) *\n"
                   "        static_cast<size_t>(blockDim.z);\n");
        OUTPUT_RAW("    const size_t flat_tid =\n"
                   "        (static_cast<size_t>(threadIdx.z) *\n"
                   "             static_cast<size_t>(blockDim.y) +\n"
                   "         static_cast<size_t>(threadIdx.y)) *\n"
                   "            static_cast<size_t>(blockDim.x) +\n"
                   "        static_cast<size_t>(threadIdx.x);\n");
        OUTPUT_RAW("    const size_t grid_blocks =\n"
                   "        static_cast<size_t>(gridDim.x) *\n"
                   "        static_cast<size_t>(gridDim.y) *\n"
                   "        static_cast<size_t>(gridDim.z);\n");
        OUTPUT_RAW("    const size_t flat_bid =\n"
                   "        (static_cast<size_t>(blockIdx.z) *\n"
                   "             static_cast<size_t>(gridDim.y) +\n"
                   "         static_cast<size_t>(blockIdx.y)) *\n"
                   "            static_cast<size_t>(gridDim.x) +\n"
                   "        static_cast<size_t>(blockIdx.x);\n");
        OUTPUT_RAW("    const size_t tile_items = "
                   "block_threads * kItemsPerThread;\n");
        OUTPUT_RAW("    const size_t full_tiles = count / tile_items;\n");
        OUTPUT_RAW("    const size_t total_tiles =\n"
                   "        full_tiles + ((count % tile_items) != 0u ? 1u : 0u);\n");
        OUTPUT_RAW("    size_t tile_idx = flat_bid;\n");
        OUTPUT_RAW("    if (tile_idx >= total_tiles) {\n");
        OUTPUT_RAW("        return;\n");
        OUTPUT_RAW("    }\n");
        OUTPUT_RAW("    if (dynamic_smem_size_bytes() < required_smem_bytes) {\n");
        OUTPUT_RAW("        while (tile_idx < total_tiles) {\n");
        OUTPUT_RAW("            const size_t tile_base = tile_idx * tile_items;\n");
        OUTPUT_RAW("            const size_t tile_rem =\n"
                   "                (tile_idx < full_tiles) ? tile_items : (count - tile_base);\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                const size_t item_offset =\n"
                   "                    item * block_threads + flat_tid;\n");
        OUTPUT_RAW("                if (item_offset < tile_rem) {\n");
        OUTPUT_RAW("                    out[tile_base + item_offset] = 0xFFFFFFFFu;\n");
        OUTPUT_RAW("                }\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("            if (total_tiles - tile_idx <= grid_blocks) { break; }\n");
        OUTPUT_RAW("            tile_idx += grid_blocks;\n");
        OUTPUT_RAW("        }\n");
        OUTPUT_RAW("        return;\n");
        OUTPUT_RAW("    }\n");
        OUTPUT_RAW("    extern __shared__ uint64_t ph_dynamic_smem_u64[];\n");
        OUTPUT_RAW("    table_data_type* smem_table =\n"
                   "        reinterpret_cast<table_data_type*>("
                   "ph_dynamic_smem_u64);\n");
        OUTPUT_RAW("    load_table_to_smem(smem_table, tbl);\n");
        OUTPUT_RAW("    while (tile_idx < total_tiles) {\n");
        OUTPUT_RAW("        const size_t tile_base = tile_idx * tile_items;\n");
        OUTPUT_RAW("        if (tile_idx < full_tiles) {\n");
        OUTPUT_RAW("            original_key_type local_keys[kItemsPerThread];\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                local_keys[item] =\n"
                   "                    query_keys[tile_base + "
                   "item * block_threads + flat_tid];\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                out[tile_base + item * block_threads + "
                   "flat_tid] =\n");
        OUTPUT_RAW("                    index_from_key_smem("
                   "local_keys[item], smem_table);\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("        } else {\n");
        OUTPUT_RAW("            const size_t tile_rem = count - tile_base;\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                const size_t item_offset =\n"
                   "                    item * block_threads + flat_tid;\n");
        OUTPUT_RAW("                if (item_offset < tile_rem) {\n");
        OUTPUT_RAW("                    const size_t idx = tile_base + item_offset;\n");
        OUTPUT_RAW("                    out[idx] =\n"
                   "                        index_from_key_smem("
                   "query_keys[idx], smem_table);\n");
        OUTPUT_RAW("                }\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("        }\n");
        OUTPUT_RAW("        if (total_tiles - tile_idx <= grid_blocks) { break; }\n");
        OUTPUT_RAW("        tile_idx += grid_blocks;\n");
        OUTPUT_RAW("    }\n");
        OUTPUT_RAW("}\n\n");
    }

    OUTPUT_RAW("#endif  // defined(__CUDACC__) || defined(__CUDACC_RTC__)\n\n");

    OUTPUT_RAW("} // namespace perfecthash::generated::");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("\n");

    *NumberOfBytesWrittenPointer = RtlPointerToOffset(Base, Output);
    return S_OK;
}

static
HRESULT
PhEmitOnlineCudaSource(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PCSTRING Name,
    _In_ ULONG Flags,
    _In_ ULONGLONG Capacity,
    _Inout_updates_bytes_(Capacity) PCHAR Base,
    _Out_ PULONGLONG NumberOfBytesWrittenPointer
    )
{
    PCHAR Output;
    ULONG Count;
    ULONGLONG Index;
    ULONG Seed1;
    ULONG Seed2;
    ULONG Seed3;
    ULONG Seed4;
    ULONG Seed5;
    ULONG Seed3Byte1;
    ULONG Seed3Byte2;
    ULONG Seed3Byte3;
    ULONG Seed3Byte4;
    PULONG Source;
    PUSHORT Source16;
    BOOLEAN UsingAssigned16;
    STRING DecimalString;
    CHAR NumberOfKeysBuffer[32];
    CHAR NumberOfTableElementsBuffer[32];
    HRESULT Result = S_OK;
    PTABLE_INFO_ON_DISK TableInfo;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Table->TableInfoOnDisk) ||
        !ARGUMENT_PRESENT(Name) ||
        !ARGUMENT_PRESENT(Name->Buffer) ||
        !ARGUMENT_PRESENT(Base) ||
        !ARGUMENT_PRESENT(NumberOfBytesWrittenPointer)) {
        return E_POINTER;
    }

    TableInfo = Table->TableInfoOnDisk;
    UsingAssigned16 = (TableInfo->AssignedElementSizeInBytes == sizeof(USHORT));
    Seed1 = (TableInfo->NumberOfSeeds >= 1) ? TableInfo->Seed1 : 0;
    Seed2 = (TableInfo->NumberOfSeeds >= 2) ? TableInfo->Seed2 : 0;
    Seed3 = (TableInfo->NumberOfSeeds >= 3) ? TableInfo->Seed3 : 0;
    Seed4 = (TableInfo->NumberOfSeeds >= 4) ? TableInfo->Seed4 : 0;
    Seed5 = (TableInfo->NumberOfSeeds >= 5) ? TableInfo->Seed5 : 0;
    Seed3Byte1 = (Seed3 & 0xff);
    Seed3Byte2 = ((Seed3 >> 8) & 0xff);
    Seed3Byte3 = ((Seed3 >> 16) & 0xff);
    Seed3Byte4 = ((Seed3 >> 24) & 0xff);

    UNREFERENCED_PARAMETER(Capacity);
    Output = Base;
    DecimalString.Buffer = NULL;
    DecimalString.Length = 0;
    DecimalString.MaximumLength = sizeof(NumberOfKeysBuffer);

    OUTPUT_RAW("// Auto-generated by Perfect Hash online JIT.\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_ONLINE_JIT_INDEX_KERNEL_NAME\n");
    OUTPUT_RAW("#define PERFECTHASH_ONLINE_JIT_INDEX_KERNEL_NAME index_kernel\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME\n");
    OUTPUT_RAW("#define PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME "
               "index_smem_kernel\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_CUDA_HOST_DEVICE\n");
    OUTPUT_RAW("#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_HOST_DEVICE "
               "__host__ __device__ __forceinline__\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_HOST_DEVICE inline\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_CUDA_TABLE_STORAGE\n");
    OUTPUT_RAW("#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_TABLE_STORAGE "
               "static __device__ constexpr\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL 1\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_TABLE_STORAGE inline constexpr\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL 0\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("#ifndef PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL 0\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#endif\n\n");
    OUTPUT_RAW("#if defined(__CUDACC_RTC__)\n");
    OUTPUT_RAW("#if !defined(PERFECTHASH_CUDA_NO_NVRTC_STDINT_ALIASES)\n");
    OUTPUT_RAW("#if defined(__has_include)\n");
    OUTPUT_RAW("#if __has_include(<stddef.h>)\n");
    OUTPUT_RAW("#include <stddef.h>\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#if __has_include(<stdint.h>)\n");
    OUTPUT_RAW("#include <stdint.h>\n");
    OUTPUT_RAW("#define PERFECTHASH_CUDA_NVRTC_INCLUDED_STDINT 1\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("using size_t = decltype(sizeof(0));\n");
    OUTPUT_RAW("using uint8_t = unsigned char;\n");
    OUTPUT_RAW("using uint16_t = unsigned short;\n");
    OUTPUT_RAW("using uint32_t = unsigned int;\n");
    OUTPUT_RAW("#if !defined(PERFECTHASH_CUDA_NVRTC_INCLUDED_STDINT) && "
               "!defined(UINT64_MAX)\n");
    OUTPUT_RAW("using uint64_t = unsigned long long;\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("#include <stddef.h>\n");
    OUTPUT_RAW("#include <stdint.h>\n");
    OUTPUT_RAW("#endif\n\n");

    OUTPUT_RAW("namespace perfecthash::generated::");
    OUTPUT_STRING(Name);
    OUTPUT_RAW(" {\n\n");

    OUTPUT_RAW("inline constexpr uint32_t algorithm_id = ");
    OUTPUT_INT(Table->AlgorithmId);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t hash_function_id = ");
    OUTPUT_INT(Table->HashFunctionId);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t mask_function_id = ");
    OUTPUT_INT(Table->MaskFunctionId);
    OUTPUT_RAW("u;\n\n");

    OUTPUT_RAW("inline constexpr uint32_t key_size_bytes = ");
    OUTPUT_INT(TableInfo->KeySizeInBytes);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t original_key_size_bytes = ");
    OUTPUT_INT(TableInfo->OriginalKeySizeInBytes);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr size_t number_of_keys = ");
    DecimalString.Buffer = NumberOfKeysBuffer;
    DecimalString.MaximumLength = sizeof(NumberOfKeysBuffer);
    DecimalString.Length = 0;
    AppendLongLongIntegerToString(&DecimalString,
                                  TableInfo->NumberOfKeys.QuadPart,
                                  CountNumberOfLongLongDigitsInline(
                                      TableInfo->NumberOfKeys.QuadPart
                                  ),
                                  '\0');
    OUTPUT_STRING(&DecimalString);
    OUTPUT_RAW(";\n");
    OUTPUT_RAW("inline constexpr size_t number_of_table_elements = ");
    DecimalString.Buffer = NumberOfTableElementsBuffer;
    DecimalString.MaximumLength = sizeof(NumberOfTableElementsBuffer);
    DecimalString.Length = 0;
    AppendLongLongIntegerToString(&DecimalString,
                                  TableInfo->NumberOfTableElements.QuadPart,
                                  CountNumberOfLongLongDigitsInline(
                                      TableInfo->NumberOfTableElements.QuadPart
                                  ),
                                  '\0');
    OUTPUT_STRING(&DecimalString);
    OUTPUT_RAW(";\n\n");

    OUTPUT_RAW("inline constexpr uint32_t hash_mask = ");
    OUTPUT_HEX(TableInfo->HashMask);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t index_mask = ");
    OUTPUT_HEX(TableInfo->IndexMask);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint64_t downsize_bitmap = ");
    OUTPUT_HEX64(Table->DownsizeBitmap);
    OUTPUT_RAW("ULL;\n\n");

    if (TableInfo->KeySizeInBytes <= 4) {
        OUTPUT_RAW("using key_type = uint32_t;\n");
    } else {
        OUTPUT_RAW("using key_type = uint64_t;\n");
    }

    if (TableInfo->OriginalKeySizeInBytes <= 4) {
        OUTPUT_RAW("using original_key_type = uint32_t;\n");
    } else {
        OUTPUT_RAW("using original_key_type = uint64_t;\n");
    }

    if (UsingAssigned16) {
        OUTPUT_RAW("using table_data_type = uint16_t;\n\n");
    } else {
        OUTPUT_RAW("using table_data_type = uint32_t;\n\n");
    }

    OUTPUT_RAW("inline constexpr size_t table_data_bytes =\n"
               "    sizeof(table_data_type) * number_of_table_elements;\n");
    OUTPUT_RAW("inline constexpr size_t required_smem_bytes =\n"
               "    (table_data_bytes + 7u) & ~static_cast<size_t>(7u);\n\n");

    if ((Flags & PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA) != 0) {
        OUTPUT_RAW("inline constexpr bool has_embedded_table_data = false;\n\n");
    } else {
        OUTPUT_RAW("inline constexpr bool has_embedded_table_data = true;\n\n");
    }

    OUTPUT_RAW("inline constexpr uint32_t seed1 = ");
    OUTPUT_HEX(Seed1);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t seed2 = ");
    OUTPUT_HEX(Seed2);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t seed3 = ");
    OUTPUT_HEX(Seed3);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t seed4 = ");
    OUTPUT_HEX(Seed4);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t seed5 = ");
    OUTPUT_HEX(Seed5);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t seed3_byte1 = ");
    OUTPUT_INT(Seed3Byte1);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t seed3_byte2 = ");
    OUTPUT_INT(Seed3Byte2);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t seed3_byte3 = ");
    OUTPUT_INT(Seed3Byte3);
    OUTPUT_RAW("u;\n");
    OUTPUT_RAW("inline constexpr uint32_t seed3_byte4 = ");
    OUTPUT_INT(Seed3Byte4);
    OUTPUT_RAW("u;\n\n");

    if ((Flags & PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA) == 0) {
        OUTPUT_RAW("PERFECTHASH_CUDA_TABLE_STORAGE table_data_type "
                   "table_data[number_of_table_elements] = {\n");
        if (UsingAssigned16) {
            Source16 = Table->Assigned16;
            for (Index = 0, Count = 0; Index < TableInfo->NumberOfTableElements.QuadPart; Index++) {
                if (Count == 0) {
                    PH_ONLINE_CUDA_INDENT();
                }
                OUTPUT_HEX(*Source16++);
                *Output++ = ',';
                if (++Count == 8) {
                    Count = 0;
                    *Output++ = '\n';
                } else {
                    *Output++ = ' ';
                }
            }
        } else {
            Source = Table->Assigned;
            for (Index = 0, Count = 0; Index < TableInfo->NumberOfTableElements.QuadPart; Index++) {
                if (Count == 0) {
                    PH_ONLINE_CUDA_INDENT();
                }
                OUTPUT_HEX(*Source++);
                *Output++ = ',';
                if (++Count == 4) {
                    Count = 0;
                    *Output++ = '\n';
                } else {
                    *Output++ = ' ';
                }
            }
        }
        if (*(Output - 1) == ' ') {
            *(Output - 1) = '\n';
        }
        OUTPUT_RAW("};\n\n");
    } else {
        OUTPUT_RAW("// table_data is supplied by the consumer at runtime.\n\n");
    }

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE constexpr uint64_t "
               "mask_from_bits(uint32_t bits) noexcept {\n");
    OUTPUT_RAW("    return (bits >= 64u) ? ~0ULL : ((1ULL << bits) - 1ULL);\n");
    OUTPUT_RAW("}\n");
    OUTPUT_RAW("inline constexpr uint64_t key_mask = "
               "mask_from_bits(key_size_bytes * 8u);\n");
    OUTPUT_RAW("inline constexpr uint64_t original_key_mask = "
               "mask_from_bits(original_key_size_bytes * 8u);\n\n");

    EmitPerfectHashCudaDownsizeKeyRoutine(
        &Output,
        Table->DownsizeBitmap,
        FALSE
    );

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t rotr32("
               "uint32_t value, uint32_t shift) noexcept {\n");
    OUTPUT_RAW("    shift &= 31u;\n");
    OUTPUT_RAW("    if (shift == 0u) { return value; }\n");
    OUTPUT_RAW("    return (value >> shift) | (value << (32u - shift));\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("struct slot_pair_type {\n");
    OUTPUT_RAW("    uint32_t first;\n");
    OUTPUT_RAW("    uint32_t second;\n");
    OUTPUT_RAW("};\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t fast_range32("
               "uint32_t value, uint32_t range) noexcept {\n");
    //
    // Keep the high multiply explicit on device.  For a downsized
    // XorShiftMultiplyRX key, ptxas can fold the widened product into
    // a low multiply and index beyond the shared table on SM120.
    //

    OUTPUT_RAW("#if defined(__CUDA_ARCH__)\n");
    OUTPUT_RAW("    return __umulhi(value, range);\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("    return static_cast<uint32_t>("
               "(static_cast<uint64_t>(value) * static_cast<uint64_t>(range)) >> 32u);\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE slot_pair_type slot_pair_from_key("
               "original_key_type key) noexcept {\n");
    OUTPUT_RAW("    const key_type downsized = downsize_key(static_cast<uint64_t>(key));\n");
    if (Table->State.UsingFastRange != FALSE) {
        OUTPUT_RAW("    const uint32_t downsized32 = static_cast<uint32_t>(downsized);\n");
        if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
            OUTPUT_RAW("    const uint32_t u1 = rotr32(downsized32 * seed1, seed3_byte1);\n");
            OUTPUT_RAW("    const uint32_t u2 = rotr32(downsized32 * seed2, seed3_byte2);\n");
        } else if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId) {
            OUTPUT_RAW("    const uint32_t u1 = downsized32 * seed1;\n");
            OUTPUT_RAW("    const uint32_t u2 = downsized32 * seed2;\n");
        } else if (Table->HashFunctionId == PerfectHashHashMulshrolate2RXFunctionId) {
            OUTPUT_RAW("    const uint32_t u1 = rotr32(downsized32 * seed1, seed3_byte2);\n");
            OUTPUT_RAW("    const uint32_t u2 = rotr32(downsized32 * seed2, seed3_byte3);\n");
        } else if (Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
            OUTPUT_RAW("    const uint32_t u1 = rotr32(downsized32 * seed1, seed3_byte2) * seed4;\n");
            OUTPUT_RAW("    const uint32_t u2 = rotr32(downsized32 * seed2, seed3_byte3) * seed5;\n");
        } else if (Table->HashFunctionId == PerfectHashHashXorShiftMultiplyRXFunctionId) {
            OUTPUT_RAW("    const uint32_t u1 = (downsized32 ^ (downsized32 >> (seed3_byte2 & 31u))) * seed1;\n");
            OUTPUT_RAW("    const uint32_t u2 = (downsized32 ^ (downsized32 >> (seed3_byte3 & 31u))) * seed2;\n");
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId) {
            OUTPUT_RAW("    const uint32_t p1 = downsized32 * seed1;\n");
            OUTPUT_RAW("    const uint32_t p2 = downsized32 * seed2;\n");
            OUTPUT_RAW("    const uint32_t u1 = (p1 ^ (p1 >> (seed3_byte2 & 31u))) * seed4;\n");
            OUTPUT_RAW("    const uint32_t u2 = (p2 ^ (p2 >> (seed3_byte3 & 31u))) * seed5;\n");
        } else {
            return PH_E_NOT_IMPLEMENTED;
        }
        OUTPUT_RAW("    constexpr uint32_t bank1_elements = ");
        OUTPUT_HEX(TableInfo->Bank1Elements);
        OUTPUT_RAW("u;\n");
        OUTPUT_RAW("    return slot_pair_type{fast_range32(u1, bank1_elements), "
                   "bank1_elements + fast_range32(u2, hash_mask)};\n");
    } else if (Table->State.UsingBipartite != FALSE) {
        OUTPUT_RAW("    constexpr uint32_t half_elements = hash_mask + 1u;\n");
        if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
            OUTPUT_RAW("    key_type vertex1 = static_cast<key_type>(downsized * static_cast<key_type>(seed1)) >> seed3_byte1;\n");
            OUTPUT_RAW("    key_type vertex2 = static_cast<key_type>(downsized * static_cast<key_type>(seed2)) >> seed3_byte2;\n");
            OUTPUT_RAW("    return slot_pair_type{static_cast<uint32_t>(vertex1 & hash_mask), half_elements + static_cast<uint32_t>(vertex2 & hash_mask)};\n");
        } else if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId) {
            OUTPUT_RAW("    key_type vertex1 = static_cast<key_type>(downsized * static_cast<key_type>(seed1)) >> seed3_byte1;\n");
            OUTPUT_RAW("    key_type vertex2 = static_cast<key_type>(downsized * static_cast<key_type>(seed2)) >> seed3_byte1;\n");
            OUTPUT_RAW("    return slot_pair_type{static_cast<uint32_t>(vertex1), half_elements + static_cast<uint32_t>(vertex2)};\n");
        } else if (Table->HashFunctionId == PerfectHashHashMulshrolate2RXFunctionId) {
            OUTPUT_RAW("    const uint32_t d32 = static_cast<uint32_t>(downsized);\n");
            OUTPUT_RAW("    const uint32_t v1 = rotr32(d32 * seed1, seed3_byte2) >> seed3_byte1;\n");
            OUTPUT_RAW("    const uint32_t v2 = rotr32(d32 * seed2, seed3_byte3) >> seed3_byte1;\n");
            OUTPUT_RAW("    return slot_pair_type{v1, half_elements + v2};\n");
        } else if (Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
            OUTPUT_RAW("    const uint32_t d32 = static_cast<uint32_t>(downsized);\n");
            OUTPUT_RAW("    const uint32_t v1 = (rotr32(d32 * seed1, seed3_byte2) * seed4) >> seed3_byte1;\n");
            OUTPUT_RAW("    const uint32_t v2 = (rotr32(d32 * seed2, seed3_byte3) * seed5) >> seed3_byte1;\n");
            OUTPUT_RAW("    return slot_pair_type{v1, half_elements + v2};\n");
        } else if (Table->HashFunctionId == PerfectHashHashXorShiftMultiplyRXFunctionId) {
            OUTPUT_RAW("    const uint32_t d32 = static_cast<uint32_t>(downsized);\n");
            OUTPUT_RAW("    const uint32_t v1 = ((d32 ^ (d32 >> (seed3_byte2 & 31u))) * seed1) >> seed3_byte1;\n");
            OUTPUT_RAW("    const uint32_t v2 = ((d32 ^ (d32 >> (seed3_byte3 & 31u))) * seed2) >> seed3_byte1;\n");
            OUTPUT_RAW("    return slot_pair_type{v1, half_elements + v2};\n");
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId) {
            OUTPUT_RAW("    const uint32_t d32 = static_cast<uint32_t>(downsized);\n");
            OUTPUT_RAW("    const uint32_t p1 = d32 * seed1;\n");
            OUTPUT_RAW("    const uint32_t p2 = d32 * seed2;\n");
            OUTPUT_RAW("    const uint32_t v1 = ((p1 ^ (p1 >> (seed3_byte2 & 31u))) * seed4) >> seed3_byte1;\n");
            OUTPUT_RAW("    const uint32_t v2 = ((p2 ^ (p2 >> (seed3_byte3 & 31u))) * seed5) >> seed3_byte1;\n");
            OUTPUT_RAW("    return slot_pair_type{v1, half_elements + v2};\n");
        } else {
            return PH_E_NOT_IMPLEMENTED;
        }
    } else if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
        OUTPUT_RAW("    key_type vertex1 = static_cast<key_type>(downsized * static_cast<key_type>(seed1));\n");
        OUTPUT_RAW("    vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("    key_type vertex2 = static_cast<key_type>(downsized * static_cast<key_type>(seed2));\n");
        OUTPUT_RAW("    vertex2 >>= seed3_byte2;\n");
        OUTPUT_RAW("    return slot_pair_type{static_cast<uint32_t>(vertex1 & hash_mask), static_cast<uint32_t>(vertex2 & hash_mask)};\n");
    } else if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId) {
        OUTPUT_RAW("    key_type vertex1 = static_cast<key_type>(downsized * static_cast<key_type>(seed1));\n");
        OUTPUT_RAW("    vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("    key_type vertex2 = static_cast<key_type>(downsized * static_cast<key_type>(seed2));\n");
        OUTPUT_RAW("    vertex2 >>= seed3_byte1;\n");
        OUTPUT_RAW("    return slot_pair_type{static_cast<uint32_t>(vertex1), static_cast<uint32_t>(vertex2)};\n");
    } else if (Table->HashFunctionId == PerfectHashHashMulshrolate2RXFunctionId) {
        OUTPUT_RAW("    const uint32_t downsized32 = static_cast<uint32_t>(downsized);\n");
        OUTPUT_RAW("    uint32_t vertex1 = downsized32 * seed1;\n");
        OUTPUT_RAW("    vertex1 = rotr32(vertex1, seed3_byte2);\n");
        OUTPUT_RAW("    vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("    uint32_t vertex2 = downsized32 * seed2;\n");
        OUTPUT_RAW("    vertex2 = rotr32(vertex2, seed3_byte3);\n");
        OUTPUT_RAW("    vertex2 >>= seed3_byte1;\n");
        OUTPUT_RAW("    return slot_pair_type{vertex1, vertex2};\n");
    } else if (Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
        OUTPUT_RAW("    const uint32_t downsized32 = static_cast<uint32_t>(downsized);\n");
        OUTPUT_RAW("    uint32_t vertex1 = downsized32 * seed1;\n");
        OUTPUT_RAW("    vertex1 = rotr32(vertex1, seed3_byte2);\n");
        OUTPUT_RAW("    vertex1 = vertex1 * seed4;\n");
        OUTPUT_RAW("    vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("    uint32_t vertex2 = downsized32 * seed2;\n");
        OUTPUT_RAW("    vertex2 = rotr32(vertex2, seed3_byte3);\n");
        OUTPUT_RAW("    vertex2 = vertex2 * seed5;\n");
        OUTPUT_RAW("    vertex2 >>= seed3_byte1;\n");
        OUTPUT_RAW("    return slot_pair_type{vertex1, vertex2};\n");
    } else if (Table->HashFunctionId == PerfectHashHashXorShiftMultiplyRXFunctionId) {
        OUTPUT_RAW("    const uint32_t downsized32 = static_cast<uint32_t>(downsized);\n");
        OUTPUT_RAW("    uint32_t vertex1 = (downsized32 ^ (downsized32 >> (seed3_byte2 & 31u))) * seed1;\n");
        OUTPUT_RAW("    vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("    uint32_t vertex2 = (downsized32 ^ (downsized32 >> (seed3_byte3 & 31u))) * seed2;\n");
        OUTPUT_RAW("    vertex2 >>= seed3_byte1;\n");
        OUTPUT_RAW("    return slot_pair_type{vertex1, vertex2};\n");
    } else if (Table->HashFunctionId ==
               PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId) {
        OUTPUT_RAW("    const uint32_t downsized32 = static_cast<uint32_t>(downsized);\n");
        OUTPUT_RAW("    uint32_t vertex1 = downsized32 * seed1;\n");
        OUTPUT_RAW("    vertex1 = (vertex1 ^ (vertex1 >> (seed3_byte2 & 31u))) * seed4;\n");
        OUTPUT_RAW("    vertex1 >>= seed3_byte1;\n");
        OUTPUT_RAW("    uint32_t vertex2 = downsized32 * seed2;\n");
        OUTPUT_RAW("    vertex2 = (vertex2 ^ (vertex2 >> (seed3_byte3 & 31u))) * seed5;\n");
        OUTPUT_RAW("    vertex2 >>= seed3_byte1;\n");
        OUTPUT_RAW("    return slot_pair_type{vertex1, vertex2};\n");
    } else {
        return PH_E_NOT_IMPLEMENTED;
    }
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t\n"
               "load_global_table_value(const table_data_type* global_table,\n"
               "                        uint32_t index) noexcept {\n");
    OUTPUT_RAW("#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)\n");
    OUTPUT_RAW("    return static_cast<uint32_t>("
               "__ldg(global_table + index));\n");
    OUTPUT_RAW("#else\n");
    OUTPUT_RAW("    return static_cast<uint32_t>(global_table[index]);\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t index_from_key(\n"
               "    original_key_type key, const table_data_type* table) "
               "noexcept {\n");
    OUTPUT_RAW("    const slot_pair_type slots = slot_pair_from_key(key);\n");
    OUTPUT_RAW("    const uint32_t value_high = "
               "static_cast<uint32_t>(table[slots.second]);\n");
    OUTPUT_RAW("    const uint32_t value_low = "
               "static_cast<uint32_t>(table[slots.first]);\n");
    OUTPUT_RAW("    return static_cast<uint32_t>("
               "(value_low + value_high) & index_mask);\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("PERFECTHASH_CUDA_HOST_DEVICE uint32_t\n"
               "index_from_key_global(original_key_type key,\n"
               "                      const table_data_type* global_table) "
               "noexcept {\n");
    OUTPUT_RAW("    const slot_pair_type slots = slot_pair_from_key(key);\n");
    OUTPUT_RAW("    const uint32_t value_high =\n"
               "        load_global_table_value(global_table, slots.second);\n");
    OUTPUT_RAW("    const uint32_t value_low =\n"
               "        load_global_table_value(global_table, slots.first);\n");
    OUTPUT_RAW("    return static_cast<uint32_t>("
               "(value_low + value_high) & index_mask);\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("#if defined(__CUDACC__) || defined(__CUDACC_RTC__)\n\n");

    OUTPUT_RAW("__device__ __forceinline__ size_t "
               "dynamic_smem_size_bytes() noexcept {\n");
    OUTPUT_RAW("    unsigned bytes = 0u;\n");
    OUTPUT_RAW("#if defined(__CUDA_ARCH__)\n");
    OUTPUT_RAW("    asm(\"mov.u32 %0, %%dynamic_smem_size;\" : \"=r\"(bytes));\n");
    OUTPUT_RAW("#endif\n");
    OUTPUT_RAW("    return static_cast<size_t>(bytes);\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__device__ __forceinline__ void load_table_to_smem(\n"
               "    table_data_type* smem_table,\n"
               "    const table_data_type* global_table) noexcept {\n");
    OUTPUT_RAW("    const size_t block_threads =\n"
               "        static_cast<size_t>(blockDim.x) *\n"
               "        static_cast<size_t>(blockDim.y) *\n"
               "        static_cast<size_t>(blockDim.z);\n");
    OUTPUT_RAW("    const size_t flat_tid =\n"
               "        (static_cast<size_t>(threadIdx.z) *\n"
               "             static_cast<size_t>(blockDim.y) +\n"
               "         static_cast<size_t>(threadIdx.y)) *\n"
               "            static_cast<size_t>(blockDim.x) +\n"
               "        static_cast<size_t>(threadIdx.x);\n");
    OUTPUT_RAW("    for (size_t idx = flat_tid;\n"
               "         idx < number_of_table_elements;\n"
               "         idx += block_threads) {\n");
    OUTPUT_RAW("        if constexpr (!has_embedded_table_data ||\n"
               "                      (PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL != 0)) {\n");
    OUTPUT_RAW("            smem_table[idx] = static_cast<table_data_type>(\n"
               "                load_global_table_value("
               "global_table, static_cast<uint32_t>(idx)));\n");
    OUTPUT_RAW("        } else {\n");
    OUTPUT_RAW("            smem_table[idx] = global_table[idx];\n");
    OUTPUT_RAW("        }\n");
    OUTPUT_RAW("    }\n");
    OUTPUT_RAW("    __syncthreads();\n");
    OUTPUT_RAW("}\n\n");

    OUTPUT_RAW("__device__ __forceinline__ uint32_t index_from_key_smem(\n"
               "    original_key_type key,\n"
               "    const table_data_type* smem_table) noexcept {\n");
    OUTPUT_RAW("    return index_from_key(key, smem_table);\n");
    OUTPUT_RAW("}\n\n");

    if ((Flags & PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_KERNELS) == 0) {
        if ((Flags & PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA) != 0) {
            OUTPUT_RAW("__global__ void "
                       "PERFECTHASH_ONLINE_JIT_INDEX_KERNEL_NAME(\n"
                       "    const original_key_type* query_keys,\n"
                       "    const table_data_type* table_data,\n"
                       "    uint32_t* out, size_t count) {\n");
            OUTPUT_RAW("    const table_data_type* tbl = table_data;\n");
        } else {
            OUTPUT_RAW("__global__ void "
                       "PERFECTHASH_ONLINE_JIT_INDEX_KERNEL_NAME(\n"
                       "    const original_key_type* query_keys,\n"
                       "    uint32_t* out, size_t count) {\n");
            OUTPUT_RAW("    const table_data_type* tbl = "
                       "perfecthash::generated::");
            OUTPUT_STRING(Name);
            OUTPUT_RAW("::table_data;\n");
        }
        OUTPUT_RAW("    constexpr size_t kItemsPerThread = 4u;\n");
        OUTPUT_RAW("    const size_t block_threads =\n"
                   "        static_cast<size_t>(blockDim.x) *\n"
                   "        static_cast<size_t>(blockDim.y) *\n"
                   "        static_cast<size_t>(blockDim.z);\n");
        OUTPUT_RAW("    const size_t flat_tid =\n"
                   "        (static_cast<size_t>(threadIdx.z) *\n"
                   "             static_cast<size_t>(blockDim.y) +\n"
                   "         static_cast<size_t>(threadIdx.y)) *\n"
                   "            static_cast<size_t>(blockDim.x) +\n"
                   "        static_cast<size_t>(threadIdx.x);\n");
        OUTPUT_RAW("    const size_t grid_blocks =\n"
                   "        static_cast<size_t>(gridDim.x) *\n"
                   "        static_cast<size_t>(gridDim.y) *\n"
                   "        static_cast<size_t>(gridDim.z);\n");
        OUTPUT_RAW("    const size_t flat_bid =\n"
                   "        (static_cast<size_t>(blockIdx.z) *\n"
                   "             static_cast<size_t>(gridDim.y) +\n"
                   "         static_cast<size_t>(blockIdx.y)) *\n"
                   "            static_cast<size_t>(gridDim.x) +\n"
                   "        static_cast<size_t>(blockIdx.x);\n");
        OUTPUT_RAW("    const size_t tile_items = "
                   "block_threads * kItemsPerThread;\n");
        OUTPUT_RAW("    const size_t full_tiles = count / tile_items;\n");
        OUTPUT_RAW("    const size_t total_tiles =\n"
                   "        full_tiles + ((count % tile_items) != 0u ? 1u : 0u);\n");
        OUTPUT_RAW("    size_t tile_idx = flat_bid;\n");
        OUTPUT_RAW("    while (tile_idx < total_tiles) {\n");
        OUTPUT_RAW("        const size_t tile_base = tile_idx * tile_items;\n");
        OUTPUT_RAW("        if (tile_idx < full_tiles) {\n");
        OUTPUT_RAW("            original_key_type local_keys[kItemsPerThread];\n");
        OUTPUT_RAW("            slot_pair_type local_slots[kItemsPerThread];\n");
        OUTPUT_RAW("            uint32_t low_vals[kItemsPerThread];\n");
        OUTPUT_RAW("            uint32_t high_vals[kItemsPerThread];\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                local_keys[item] =\n"
                   "                    query_keys[tile_base + "
                   "item * block_threads + flat_tid];\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                local_slots[item] = "
                   "slot_pair_from_key(local_keys[item]);\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                if constexpr (!has_embedded_table_data ||\n"
                   "                              (PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL != 0)) {\n");
        OUTPUT_RAW("                    high_vals[item] =\n"
                   "                        load_global_table_value("
                   "tbl, local_slots[item].second);\n");
        OUTPUT_RAW("                    low_vals[item] =\n"
                   "                        load_global_table_value("
                   "tbl, local_slots[item].first);\n");
        OUTPUT_RAW("                } else {\n");
        OUTPUT_RAW("                    high_vals[item] = static_cast<uint32_t>("
                   "tbl[local_slots[item].second]);\n");
        OUTPUT_RAW("                    low_vals[item] = static_cast<uint32_t>("
                   "tbl[local_slots[item].first]);\n");
        OUTPUT_RAW("                }\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                out[tile_base + item * block_threads + "
                   "flat_tid] =\n");
        OUTPUT_RAW("                    static_cast<uint32_t>(\n"
                   "                        (low_vals[item] + high_vals[item])"
                   " & index_mask);\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("        } else {\n");
        OUTPUT_RAW("            const size_t tile_rem = count - tile_base;\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                const size_t item_offset =\n"
                   "                    item * block_threads + flat_tid;\n");
        OUTPUT_RAW("                if (item_offset < tile_rem) {\n");
        OUTPUT_RAW("                    const size_t idx = tile_base + item_offset;\n");
        OUTPUT_RAW("                    if constexpr (!has_embedded_table_data ||\n"
                   "                                  (PERFECTHASH_CUDA_EMBEDDED_TABLE_IS_GLOBAL != 0)) {\n");
        OUTPUT_RAW("                        out[idx] =\n"
                   "                            index_from_key_global("
                   "query_keys[idx], tbl);\n");
        OUTPUT_RAW("                    } else {\n");
        OUTPUT_RAW("                        out[idx] =\n"
                   "                            index_from_key("
                   "query_keys[idx], tbl);\n");
        OUTPUT_RAW("                    }\n");
        OUTPUT_RAW("                }\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("        }\n");
        OUTPUT_RAW("        if (total_tiles - tile_idx <= grid_blocks) { break; }\n");
        OUTPUT_RAW("        tile_idx += grid_blocks;\n");
        OUTPUT_RAW("    }\n");
        OUTPUT_RAW("}\n\n");

        OUTPUT_RAW("// Launch with at least `required_smem_bytes` of dynamic "
                   "shared memory.\n");
        if ((Flags & PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA) != 0) {
            OUTPUT_RAW("__global__ void "
                       "PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME(\n"
                       "    const original_key_type* query_keys,\n"
                       "    const table_data_type* table_data,\n"
                       "    uint32_t* out, size_t count) {\n");
            OUTPUT_RAW("    const table_data_type* tbl = table_data;\n");
        } else {
            OUTPUT_RAW("__global__ void "
                       "PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME(\n"
                       "    const original_key_type* query_keys,\n"
                       "    uint32_t* out, size_t count) {\n");
            OUTPUT_RAW("    const table_data_type* tbl = "
                       "perfecthash::generated::");
            OUTPUT_STRING(Name);
            OUTPUT_RAW("::table_data;\n");
        }
        OUTPUT_RAW("    constexpr size_t kItemsPerThread = 8u;\n");
        OUTPUT_RAW("    const size_t block_threads =\n"
                   "        static_cast<size_t>(blockDim.x) *\n"
                   "        static_cast<size_t>(blockDim.y) *\n"
                   "        static_cast<size_t>(blockDim.z);\n");
        OUTPUT_RAW("    const size_t flat_tid =\n"
                   "        (static_cast<size_t>(threadIdx.z) *\n"
                   "             static_cast<size_t>(blockDim.y) +\n"
                   "         static_cast<size_t>(threadIdx.y)) *\n"
                   "            static_cast<size_t>(blockDim.x) +\n"
                   "        static_cast<size_t>(threadIdx.x);\n");
        OUTPUT_RAW("    const size_t grid_blocks =\n"
                   "        static_cast<size_t>(gridDim.x) *\n"
                   "        static_cast<size_t>(gridDim.y) *\n"
                   "        static_cast<size_t>(gridDim.z);\n");
        OUTPUT_RAW("    const size_t flat_bid =\n"
                   "        (static_cast<size_t>(blockIdx.z) *\n"
                   "             static_cast<size_t>(gridDim.y) +\n"
                   "         static_cast<size_t>(blockIdx.y)) *\n"
                   "            static_cast<size_t>(gridDim.x) +\n"
                   "        static_cast<size_t>(blockIdx.x);\n");
        OUTPUT_RAW("    const size_t tile_items = "
                   "block_threads * kItemsPerThread;\n");
        OUTPUT_RAW("    const size_t full_tiles = count / tile_items;\n");
        OUTPUT_RAW("    const size_t total_tiles =\n"
                   "        full_tiles + ((count % tile_items) != 0u ? 1u : 0u);\n");
        OUTPUT_RAW("    size_t tile_idx = flat_bid;\n");
        OUTPUT_RAW("    if (tile_idx >= total_tiles) {\n");
        OUTPUT_RAW("        return;\n");
        OUTPUT_RAW("    }\n");
        OUTPUT_RAW("    if (dynamic_smem_size_bytes() < required_smem_bytes) {\n");
        OUTPUT_RAW("        while (tile_idx < total_tiles) {\n");
        OUTPUT_RAW("            const size_t tile_base = tile_idx * tile_items;\n");
        OUTPUT_RAW("            const size_t tile_rem =\n"
                   "                (tile_idx < full_tiles) ? tile_items : (count - tile_base);\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                const size_t item_offset =\n"
                   "                    item * block_threads + flat_tid;\n");
        OUTPUT_RAW("                if (item_offset < tile_rem) {\n");
        OUTPUT_RAW("                    out[tile_base + item_offset] = 0xFFFFFFFFu;\n");
        OUTPUT_RAW("                }\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("            if (total_tiles - tile_idx <= grid_blocks) { break; }\n");
        OUTPUT_RAW("            tile_idx += grid_blocks;\n");
        OUTPUT_RAW("        }\n");
        OUTPUT_RAW("        return;\n");
        OUTPUT_RAW("    }\n");
        OUTPUT_RAW("    extern __shared__ uint64_t ph_dynamic_smem_u64[];\n");
        OUTPUT_RAW("    table_data_type* smem_table =\n"
                   "        reinterpret_cast<table_data_type*>("
                   "ph_dynamic_smem_u64);\n");
        OUTPUT_RAW("    load_table_to_smem(smem_table, tbl);\n");
        OUTPUT_RAW("    while (tile_idx < total_tiles) {\n");
        OUTPUT_RAW("        const size_t tile_base = tile_idx * tile_items;\n");
        OUTPUT_RAW("        if (tile_idx < full_tiles) {\n");
        OUTPUT_RAW("            original_key_type local_keys[kItemsPerThread];\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                local_keys[item] =\n"
                   "                    query_keys[tile_base + "
                   "item * block_threads + flat_tid];\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                out[tile_base + item * block_threads + "
                   "flat_tid] =\n");
        OUTPUT_RAW("                    index_from_key_smem("
                   "local_keys[item], smem_table);\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("        } else {\n");
        OUTPUT_RAW("            const size_t tile_rem = count - tile_base;\n");
        OUTPUT_RAW("            #pragma unroll\n");
        OUTPUT_RAW("            for (size_t item = 0u;\n"
                   "                 item < kItemsPerThread; ++item) {\n");
        OUTPUT_RAW("                const size_t item_offset =\n"
                   "                    item * block_threads + flat_tid;\n");
        OUTPUT_RAW("                if (item_offset < tile_rem) {\n");
        OUTPUT_RAW("                    const size_t idx = tile_base + item_offset;\n");
        OUTPUT_RAW("                    out[idx] =\n"
                   "                        index_from_key_smem("
                   "query_keys[idx], smem_table);\n");
        OUTPUT_RAW("                }\n");
        OUTPUT_RAW("            }\n");
        OUTPUT_RAW("        }\n");
        OUTPUT_RAW("        if (total_tiles - tile_idx <= grid_blocks) { break; }\n");
        OUTPUT_RAW("        tile_idx += grid_blocks;\n");
        OUTPUT_RAW("    }\n");
        OUTPUT_RAW("}\n\n");
    }

    OUTPUT_RAW("#endif  // defined(__CUDACC__) || defined(__CUDACC_RTC__)\n\n");

    OUTPUT_RAW("} // namespace perfecthash::generated::");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("\n");

    *NumberOfBytesWrittenPointer = RtlPointerToOffset(Base, Output);
    return Result;
}

PH_ONLINE_JIT_API
uint32_t
PhOnlineJitGetHashAbiVersion(
    void
    )
{
    return PH_ONLINE_JIT_HASH_ABI_VERSION;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitOpen(
    PH_ONLINE_JIT_CONTEXT **ContextPointer
    )
{
    HRESULT Result;
    PH_ONLINE_JIT_CONTEXT *Context = NULL;
    PICLASSFACTORY ClassFactory = NULL;
    PPERFECT_HASH_ONLINE Online = NULL;

    if (!ARGUMENT_PRESENT(ContextPointer)) {
        return E_POINTER;
    }

    *ContextPointer = NULL;

    Context = (PH_ONLINE_JIT_CONTEXT *)calloc(
        1,
        sizeof(PH_ONLINE_JIT_CONTEXT_EX)
    );
    if (!Context) {
        return E_OUTOFMEMORY;
    }

    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          (PVOID *)&ClassFactory);
    if (FAILED(Result)) {
        goto Error;
    }

    Result = ClassFactory->Vtbl->CreateInstance(
        ClassFactory,
        NULL,
        &IID_PERFECT_HASH_ONLINE,
        (void **)&Online
    );
    if (FAILED(Result)) {
        goto Error;
    }

    Context->Reserved = sizeof(PH_ONLINE_JIT_CONTEXT_EX);
    Context->ClassFactory = ClassFactory;
    Context->Online = Online;
    Context->CuConcurrency = 1;
    Context->MaxSolveAttempts = PH_ONLINE_JIT_CPU_DEFAULT_MAX_SOLVE_ATTEMPTS;
    Context->CudaMaxSolveAttempts = PH_ONLINE_JIT_CUDA_DEFAULT_MAX_SOLVE_ATTEMPTS;

    *ContextPointer = Context;
    return S_OK;

Error:
    if (Online) {
        Online->Vtbl->Release(Online);
        Online = NULL;
    }

    if (ClassFactory) {
        ClassFactory->Vtbl->Release(ClassFactory);
        ClassFactory = NULL;
    }

    free(Context);
    Context = NULL;

    return Result;
}

PH_ONLINE_JIT_API
void
PhOnlineJitClose(
    PH_ONLINE_JIT_CONTEXT *Context
    )
{
    if (!Context) {
        return;
    }

    if (Context->Online) {
        Context->Online->Vtbl->Release(Context->Online);
        Context->Online = NULL;
    }

    if (Context->ClassFactory) {
        Context->ClassFactory->Vtbl->Release(Context->ClassFactory);
        Context->ClassFactory = NULL;
    }

    PhOnlineJitClearBestGraphOptions(Context);
    free(Context);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetMaxConcurrency(
    PH_ONLINE_JIT_CONTEXT *Context,
    uint32_t MaxConcurrency
    )
{
    if (!ARGUMENT_PRESENT(Context)) {
        return E_INVALIDARG;
    }

    Context->MaxConcurrency = MaxConcurrency;
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetMaxSolveAttempts(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ uint32_t MaxSolveAttempts
    )
{
    if (!ARGUMENT_PRESENT(Context) || !MaxSolveAttempts) {
        return E_INVALIDARG;
    }

    Context->MaxSolveAttempts = MaxSolveAttempts;
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetCudaSolveOptions(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ int32_t DeviceOrdinal,
    _In_ uint32_t CuConcurrency,
    _In_ uint32_t MaxSolveAttempts
    )
{
    if (!ARGUMENT_PRESENT(Context) ||
        DeviceOrdinal < 0 ||
        CuConcurrency == 0 ||
        CuConcurrency > UINT16_MAX ||
        MaxSolveAttempts == 0) {
        return E_INVALIDARG;
    }

    Context->CuDeviceOrdinal = (ULONG)DeviceOrdinal;
    Context->CuConcurrency = CuConcurrency;
    Context->CudaMaxSolveAttempts = MaxSolveAttempts;
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetFastRangeOptions(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ double Bank1Ratio,
    _In_ double Bank2Ratio,
    _In_ uint32_t Preset
    )
{
    PPH_FAST_RANGE_OPTIONS Banks;

    if (!Context || Context->Reserved != sizeof(PH_ONLINE_JIT_CONTEXT_EX) ||
        Preset > FastRangePresetL3 ||
        !(Bank1Ratio >= 0.0 && Bank1Ratio <= UINT32_MAX) ||
        !(Bank2Ratio >= 0.0 && Bank2Ratio <= UINT32_MAX) ||
        (Preset && (Bank1Ratio || Bank2Ratio))) {
        return E_INVALIDARG;
    }

    Banks = &((PPH_ONLINE_JIT_CONTEXT_EX)Context)->Banks;
    Banks->Ratio1 = Bank1Ratio;
    Banks->Ratio2 = Bank2Ratio;
    Banks->Preset = Preset;
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitClearBestGraphOptions(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context
    )
{
    PPH_ONLINE_JIT_BEST_GRAPH Best;

    if (!Context || Context->Reserved != sizeof(PH_ONLINE_JIT_CONTEXT_EX)) {
        return E_INVALIDARG;
    }

    Best = &((PPH_ONLINE_JIT_CONTEXT_EX)Context)->Best;
    free(Best->Keys);
    memset(Best, 0, sizeof(*Best));
    return S_OK;
}

static
HRESULT
PhSetOnlineJitBestGraphOptions(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ ULONG BestCoverageType,
    _In_ ULONG AttemptBudget,
    _In_ ULONG Flags,
    _In_reads_bytes_opt_(Count * Width) const VOID *Keys,
    _In_ ULONGLONG Count,
    _In_ ULONG Width
    )
{
    //
    // Public JIT values are independent of the solver's coverage enum.
    //

    static const PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Types[] = {
        BestCoverageTypeNullId,
        BestCoverageTypeHighestScoreId,
        BestCoverageTypeHighestRankId,
        BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId,
        BestCoverageTypeHighestEndpointReadConcentrationId,
        BestCoverageTypeLowestWindowedEndpointCacheLinesId,
        BestCoverageTypeHighestHardwareLocalityScoreId,
        BestCoverageTypeLowestWindowedEndpointPagesId,
        BestCoverageTypeLowestSimulatedDtlbMissesId,
        BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId,
        BestCoverageTypeHighestGpuSectorScoreId,
        BestCoverageTypeLowestGpuSectorsThenCacheLinesId,
        BestCoverageTypeLowestNumberOfCacheLinesUsedByKeysSubsetId,
        BestCoverageTypeLowestNumberOfGpuSectorsUsedByKeysSubsetId
    };
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID Type;
    PPH_ONLINE_JIT_BEST_GRAPH Best;
    PVOID Copy = NULL;
    ULONG Index;
    SIZE_T Bytes;
    ULONGLONG Value;
    ULONGLONG Previous = 0;

    C_ASSERT(ARRAYSIZE(Types) ==
             PhOnlineJitBestCoverageLowestGpuSectorsForKeysSubset + 1);

    if (!BestCoverageType && !Flags && !Count) {
        return PhOnlineJitClearBestGraphOptions(Context);
    }

    if (!Context || Context->Reserved != sizeof(PH_ONLINE_JIT_CONTEXT_EX) ||
        !BestCoverageType || BestCoverageType >= ARRAYSIZE(Types) ||
        !AttemptBudget || Count > PH_MAXIMUM_CHM_KEYS ||
        Count > SIZE_MAX / Width || (Count && !Keys) ||
        (Flags & ~(PH_ONLINE_JIT_BEST_GRAPH_FLAG_FIXED_ATTEMPTS |
                   PH_ONLINE_JIT_BEST_GRAPH_FLAG_TUNE_BEST_GRAPH |
                   PH_ONLINE_JIT_BEST_GRAPH_FLAG_TUNE_WITH_SCORE |
                   PH_ONLINE_JIT_BEST_GRAPH_FLAG_SHORTLIST_5))) {
        return E_INVALIDARG;
    }

    Type = Types[BestCoverageType];
    if (!Count && DoesBestCoverageTypeRequireKeysSubset(Type)) {
        return E_INVALIDARG;
    }

    if (Flags & PH_ONLINE_JIT_BEST_GRAPH_FLAG_TUNE_WITH_SCORE) {
        if (Type != BestCoverageTypeLowestWindowedEndpointCacheLinesId ||
            (Flags & PH_ONLINE_JIT_BEST_GRAPH_FLAG_SHORTLIST_5)) {
            return E_INVALIDARG;
        }
        Flags |= PH_ONLINE_JIT_BEST_GRAPH_FLAG_TUNE_BEST_GRAPH;
    }

    if ((Flags & PH_ONLINE_JIT_BEST_GRAPH_FLAG_SHORTLIST_5) &&
        !(Flags & PH_ONLINE_JIT_BEST_GRAPH_FLAG_TUNE_BEST_GRAPH)) {
        return E_INVALIDARG;
    }

    if (Count) {
        for (Index = 0; Index < Count; Index++) {
            Value = (Width == sizeof(uint32_t) ?
                     ((const uint32_t *)Keys)[Index] :
                     ((const uint64_t *)Keys)[Index]);
            if (Index && Value <= Previous) {
                return PH_E_INVALID_KEYS_SUBSET;
            }
            Previous = Value;
        }

        Bytes = (SIZE_T)Count * Width;
        Copy = malloc(Bytes);
        if (!Copy) {
            return E_OUTOFMEMORY;
        }
        memcpy(Copy, Keys, Bytes);
    }

    Best = &((PPH_ONLINE_JIT_CONTEXT_EX)Context)->Best;
    free(Best->Keys);
    Best->Type = Type;
    Best->Budget = AttemptBudget;
    Best->Flags = Flags;
    Best->Keys = Copy;
    Best->Count = (ULONG)Count;
    Best->Width = Width;
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetBestGraphOptions32(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ uint32_t BestCoverageType,
    _In_ uint32_t AttemptBudget,
    _In_ uint32_t BestGraphFlags,
    _In_reads_opt_(KeysSubsetCount) const uint32_t *KeysSubset,
    _In_ uint64_t KeysSubsetCount
    )
{
    return PhSetOnlineJitBestGraphOptions(Context,
                                          BestCoverageType,
                                          AttemptBudget,
                                          BestGraphFlags,
                                          KeysSubset,
                                          KeysSubsetCount,
                                          sizeof(*KeysSubset));
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetBestGraphOptions64(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ uint32_t BestCoverageType,
    _In_ uint32_t AttemptBudget,
    _In_ uint32_t BestGraphFlags,
    _In_reads_opt_(KeysSubsetCount) const uint64_t *KeysSubset,
    _In_ uint64_t KeysSubsetCount
    )
{
    return PhSetOnlineJitBestGraphOptions(Context,
                                          BestCoverageType,
                                          AttemptBudget,
                                          BestGraphFlags,
                                          KeysSubset,
                                          KeysSubsetCount,
                                          sizeof(*KeysSubset));
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetDeterministicRngSeed(
    PH_ONLINE_JIT_CONTEXT *Context,
    uint64_t RngSeed,
    uint32_t Enabled
    )
{
    if (!ARGUMENT_PRESENT(Context)) {
        return E_INVALIDARG;
    }

    Context->DeterministicRngSeed = RngSeed;
    Context->HasDeterministicRngSeed = Enabled ? 1u : 0u;
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitSetCreateSeeds(
    PH_ONLINE_JIT_CONTEXT *Context,
    const uint32_t *Seeds,
    uint32_t SeedCount
    )
{
    uint32_t Index;

    if (!ARGUMENT_PRESENT(Context)) {
        return E_INVALIDARG;
    }

    if (SeedCount > 8u || (SeedCount > 0u && !ARGUMENT_PRESENT(Seeds))) {
        return E_INVALIDARG;
    }

    Context->SeedCount = SeedCount;
    memset(Context->Seeds, 0, sizeof(Context->Seeds));
    for (Index = 0; Index < SeedCount; ++Index) {
        Context->Seeds[Index] = (ULONG)Seeds[Index];
    }
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineCreateRawTableWithConcurrency(
    void *RawPerfectHashOnline,
    uint32_t AlgorithmId,
    uint32_t HashFunctionId,
    uint32_t MaskFunctionId,
    uint32_t KeySizeInBytes,
    uint64_t NumberOfKeys,
    void *KeysArray,
    void *KeysLoadFlags,
    void *TableCreateFlags,
    void *TableCreateParameters,
    uint32_t MaximumConcurrency,
    void **RawPerfectHashTablePointer
    )
{
    HRESULT Result;

    if (!ARGUMENT_PRESENT(RawPerfectHashOnline) ||
        !ARGUMENT_PRESENT(RawPerfectHashTablePointer)) {
        return E_INVALIDARG;
    }

    Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
        (PPERFECT_HASH_ONLINE)RawPerfectHashOnline,
        (PERFECT_HASH_ALGORITHM_ID)AlgorithmId,
        (PERFECT_HASH_HASH_FUNCTION_ID)HashFunctionId,
        (PERFECT_HASH_MASK_FUNCTION_ID)MaskFunctionId,
        (ULONG)KeySizeInBytes,
        (ULONGLONG)NumberOfKeys,
        KeysArray,
        (PPERFECT_HASH_KEYS_LOAD_FLAGS)KeysLoadFlags,
        (PPERFECT_HASH_TABLE_CREATE_FLAGS)TableCreateFlags,
        (PPERFECT_HASH_TABLE_CREATE_PARAMETERS)TableCreateParameters,
        (ULONG)MaximumConcurrency,
        (PPERFECT_HASH_TABLE *)RawPerfectHashTablePointer
    );

    return PhNormalizeOnlineJitResult(Result);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable32(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint32_t *Keys,
    uint64_t NumberOfKeys,
    PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    return PhOnlineJitCreateTable32Ex(Context,
                                      HashFunction,
                                      Keys,
                                      NumberOfKeys,
                                      0,
                                      TablePointer);
}

static
_Success_(return == 0)
HRESULT
PhCreateOnlineJitTableInternal(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) const VOID *Keys,
    _In_ ULONG KeySizeInBytes,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t Flags,
    _In_reads_opt_(NumberOfKeys) const uint32_t *Values,
    _Outptr_ PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    HRESULT Result;
    PERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlags = {0};
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags = {0};
    PPH_ONLINE_JIT_BEST_GRAPH Best;
    BOOLEAN CudaSolve;
    ULONG MaximumConcurrency;
    PERFECT_HASH_ALGORITHM_ID AlgorithmId;
    PH_ONLINE_JIT_CREATE_PARAMETERS CreateParams;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    PPERFECT_HASH_TABLE Table = NULL;
    PH_ONLINE_JIT_TABLE *Wrapper = NULL;

    if (!ARGUMENT_PRESENT(TablePointer)) {
        return E_INVALIDARG;
    }
    *TablePointer = NULL;

    if (!ARGUMENT_PRESENT(Context) ||
        !ARGUMENT_PRESENT(Context->Online) ||
        !ARGUMENT_PRESENT(Keys) ||
        NumberOfKeys == 0) {
        return E_INVALIDARG;
    }

    Best = PhOnlineJitBestGraph(Context);
    if (Values && (Context->MaxConcurrency != 1 || Best ||
                   !(Flags & PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED) ||
                   !(Flags & PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE) ||
                   (Flags & PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE))) {
        return E_INVALIDARG;
    }

    Result = PhValidateOnlineJitCreateFlags(Context,
                                            HashFunction,
                                            Flags,
                                            &HashFunctionId);
    if (FAILED(Result)) {
        return Result;
    }

    if (Best && Best->Count && Best->Width != KeySizeInBytes) {
        return E_INVALIDARG;
    }

    if ((Flags & PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) != 0) {
        PPH_PILOT_MPHF_TABLE PilotTable = NULL;
        PH_PILOT_PAGE_POLICY Policy = PhPilotPagesAuto;
        BOOLEAN UseAes = (Flags & PH_ONLINE_JIT_CREATE_FLAG_PILOT_AES) != 0;
        ULONGLONG Seed;

        if (Flags & PH_ONLINE_JIT_CREATE_FLAG_DISABLE_LARGE_PAGES) {
            Policy = PhPilotPagesDisabled;
        } else if (Flags & PH_ONLINE_JIT_CREATE_FLAG_LARGE_PAGES) {
            Policy = PhPilotPagesLarge;
        }
#ifdef PH_WINDOWS
        if (!Context->Online->Rtl->Flags.IsLargePageEnabled) {
            Policy = PhPilotPagesDisabled;
        }
#endif
        Seed = Context->HasDeterministicRngSeed ?
               Context->DeterministicRngSeed : 0;
        Result = PhPilotMphfCreateEx(Keys,
                                     KeySizeInBytes,
                                     NumberOfKeys,
                                     Context->MaxConcurrency,
                                     Seed,
                                     Policy,
                                     UseAes,
                                     &PilotTable);
        if (FAILED(Result)) {
            return PhNormalizeOnlineJitResult(Result);
        }

        Wrapper = (PH_ONLINE_JIT_TABLE *)calloc(1, sizeof(*Wrapper));
        if (!Wrapper) {
            PhPilotMphfDestroy(PilotTable);
            return E_OUTOFMEMORY;
        }
        Wrapper->PilotTable = PilotTable;
        Wrapper->HashFunction = HashFunction;
        *TablePointer = Wrapper;
        return S_OK;
    }

    Result = PhResolveOnlineJitCreateFlags(Context,
                                           Flags,
                                           &KeysLoadFlags,
                                           &TableCreateFlags);
    if (FAILED(Result)) {
        return Result;
    }

    MaximumConcurrency = Context->MaxConcurrency;
    AlgorithmId = PerfectHashChm01AlgorithmId;
    CudaSolve = ((Flags & PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE) != 0);
#ifdef PH_USE_CUDA
    if (CudaSolve) {

        //
        // Chm02 starts CPU solvers for any spare concurrency. Limit the
        // total to the requested GPU count so a CPU graph cannot win.
        //

        MaximumConcurrency = Context->CuConcurrency;
        AlgorithmId = PerfectHashChm02AlgorithmId;
        TableCreateFlags.SkipMemoryCoverageInFirstGraphWinsMode = !Best;
    }
#endif

    PhPopulateOnlineJitCreateParameters(Context,
                                        CudaSolve,
                                        Flags,
                                        &TableCreateFlags,
                                        &CreateParams);

    CreateParams.Outputs.Values = Values;
    Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
        Context->Online,
        AlgorithmId,
        HashFunctionId,
        PerfectHashAndMaskFunctionId,
        KeySizeInBytes,
        (ULONGLONG)NumberOfKeys,
        (PVOID)Keys,
        &KeysLoadFlags,
        &TableCreateFlags,
        &CreateParams.Base,
        MaximumConcurrency,
        &Table
    );

    if (CreateParams.Projection) {
        free(CreateParams.Projection->Values);
    }

    if (Result != S_OK) {
        if (Table) {
            Table->Vtbl->Release(Table);
        }
        if (Result == PH_E_INVALID_CU_DEVICES ||
            Result == PH_E_CU_CONCURRENCY_EXCEEDS_MAX_CONCURRENCY) {
            return E_INVALIDARG;
        }
        return PhNormalizeOnlineJitResult(Result);
    }
    if (!ARGUMENT_PRESENT(Table)) {
        return E_UNEXPECTED;
    }

    if (!ARGUMENT_PRESENT(Table->TableInfoOnDisk) ||
        Table->TableInfoOnDisk->KeySizeInBytes > sizeof(ULONG)) {
        Table->Vtbl->Release(Table);
        return PH_E_NOT_IMPLEMENTED;
    }

    if (Values && !CreateParams.Outputs.Labels) {
        Table->Vtbl->Release(Table);
        return FAILED(CreateParams.OutputResult) ?
               CreateParams.OutputResult : E_UNEXPECTED;
    }

    Wrapper = (PH_ONLINE_JIT_TABLE *)calloc(1, sizeof(*Wrapper));
    if (!Wrapper) {
        Table->Vtbl->Release(Table);
        return E_OUTOFMEMORY;
    }

    Wrapper->Table = Table;
    Wrapper->HashFunction = HashFunction;
    *TablePointer = Wrapper;

    return S_OK;
}

HRESULT
PhCreateOnlineJitTable(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) const VOID *Keys,
    _In_ ULONG KeySizeInBytes,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t Flags,
    _Outptr_ PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    return PhCreateOnlineJitTableInternal(Context,
                                          HashFunction,
                                          Keys,
                                          KeySizeInBytes,
                                          NumberOfKeys,
                                          Flags,
                                          NULL,
                                          TablePointer);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable32Ex(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint32_t *Keys,
    uint64_t NumberOfKeys,
    uint32_t Flags,
    PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    return PhCreateOnlineJitTable(Context,
                                  HashFunction,
                                  Keys,
                                  sizeof(*Keys),
                                  NumberOfKeys,
                                  Flags,
                                  TablePointer);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable64(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint64_t *Keys,
    uint64_t NumberOfKeys,
    PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    return PhOnlineJitCreateTable64Ex(Context,
                                      HashFunction,
                                      Keys,
                                      NumberOfKeys,
                                      0,
                                      TablePointer);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable64Ex(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint64_t *Keys,
    uint64_t NumberOfKeys,
    uint32_t Flags,
    PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    return PhCreateOnlineJitTable(Context,
                                  HashFunction,
                                  Keys,
                                  sizeof(*Keys),
                                  NumberOfKeys,
                                  Flags,
                                  TablePointer);
}

//
// The portable Pilot pipeline needs two full 32-entry rings before it
// prefetches. Keep short batches on the installed probe. For larger
// batches preserve automatic prefetch at the existing 256 KiB threshold.
//

#define PH_PILOT_MIN_PREFETCH_COUNT 64u

static
BOOLEAN
PhPilotLargeFootprint(
    _In_ const PH_PILOT_MPHF_TABLE *Pilot
    )
{
    uint64_t Footprint;

    Footprint = Pilot->TotalBuckets +
                (uint64_t)Pilot->RemapCount * sizeof(uint32_t);
    return Footprint >= 256ULL * 1024ULL;
}

static
BOOLEAN
PhUseNativePilotBatch(
    _In_ const PH_ONLINE_JIT_TABLE *Table,
    _In_ size_t Count,
    _In_ BOOLEAN Prefetch
    )
{
#if defined(PH_RAWDOG_ARM64)
    //
    // Ordinary SVE2 prefetch leads by one vector, just two keys at
    // 128 bits. Keep the portable 32-key lead for long index batches.
    // Exact lookups use the installed producer independently.
    //

    if (!Table->PilotTable->UseAes &&
        Table->PilotHasPrefetch == PH_PILOT_PREFETCH_SHORT &&
        Prefetch && Count >= PH_PILOT_MIN_PREFETCH_COUNT) {
        return FALSE;
    }
#endif

    return Table->PilotBatch && (!Prefetch || Table->PilotHasPrefetch ||
                                 Count < PH_PILOT_MIN_PREFETCH_COUNT);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCompileTable(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_TABLE *Table,
    PH_ONLINE_JIT_BACKEND Backend,
    uint32_t VectorWidth,
    PH_ONLINE_JIT_MAX_ISA JitMaxIsa
    )
{
    return PhOnlineJitCompileTableEx(Context,
                                     Table,
                                     Backend,
                                     VectorWidth,
                                     JitMaxIsa,
                                     0,
                                     NULL,
                                     NULL);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCompileTableEx(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_TABLE *Table,
    PH_ONLINE_JIT_BACKEND Backend,
    uint32_t VectorWidth,
    PH_ONLINE_JIT_MAX_ISA JitMaxIsa,
    uint32_t Flags,
    PH_ONLINE_JIT_BACKEND *EffectiveBackend,
    uint32_t *EffectiveVectorWidth
    )
{
    HRESULT Result;
    HRESULT LastResult;
    HRESULT RawDogFailure = S_OK;
    const PH_ONLINE_JIT_BACKEND Backends[] = {
        PhOnlineJitBackendRawDogJit,
        PhOnlineJitBackendLlvmJit,
    };
    ULONG BackendIndex;
    ULONG CandidateWidths[8] = {0};
    ULONG CandidateCount = 0;
    ULONG Index;
    BOOLEAN StrictVectorWidth;
    BOOLEAN DeepPrefetch;

    if (!ARGUMENT_PRESENT(Context) ||
        !ARGUMENT_PRESENT(Context->Online) ||
        !ARGUMENT_PRESENT(Table) ||
        (!ARGUMENT_PRESENT(Table->Table) && !ARGUMENT_PRESENT(Table->PilotTable))) {
        return E_INVALIDARG;
    }

    DeepPrefetch =
        (Flags & PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH) != 0;
    if ((Flags & ~(PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH |
                   PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH |
                   PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH)) != 0 ||
        (DeepPrefetch && (!Table->PilotTable ||
                          (VectorWidth != 0 && VectorWidth != 16)))) {
        return E_INVALIDARG;
    }

    if (!IsValidPerfectHashJitMaxIsaId((PERFECT_HASH_JIT_MAX_ISA_ID)JitMaxIsa)) {
        return E_INVALIDARG;
    }

    if (Backend != PhOnlineJitBackendAuto &&
        Backend != PhOnlineJitBackendRawDogJit &&
        Backend != PhOnlineJitBackendLlvmJit) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        ULONG Width;
        BOOLEAN Prefetch;
#if defined(PH_HAS_RAWDOG_JIT)
        RAWDOG_PILOT_CODE Code;
        PERFECT_HASH_JIT_MAX_ISA_ID Isa;
        BOOLEAN UseRing;
#endif

        switch (VectorWidth) {
            case 0:
            case 1:
            case 2:
            case 4:
            case 8:
            case 16:
                break;
            default:
                return E_INVALIDARG;
        }
        if (Backend == PhOnlineJitBackendLlvmJit) {
            return PH_E_NOT_IMPLEMENTED;
        }
#if !defined(PH_HAS_RAWDOG_JIT)
        if (DeepPrefetch || Backend == PhOnlineJitBackendRawDogJit) {
            return PH_E_NOT_IMPLEMENTED;
        }
#endif

        if (InterlockedCompareExchange(&Table->PilotCompileLock, 1, 0)) {
            return PH_E_TABLE_LOCKED;
        }
        Width = VectorWidth ? VectorWidth : 16;
        StrictVectorWidth =
            (Flags & PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH) != 0;
        Prefetch = DeepPrefetch ||
            (Flags & PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH) != 0;
#if defined(PH_HAS_RAWDOG_JIT)
        Isa = RawDogPilotIsa(Context->Online->Rtl,
                             (PERFECT_HASH_JIT_MAX_ISA_ID)JitMaxIsa);
        UseRing = DeepPrefetch;
#if defined(PH_RAWDOG_X64)
        //
        // Two ZMM hash vectors fill a block of 16 native pairs. For
        // large tables give those pilot loads a two-block lead. Only
        // an explicit deep request makes the ring mandatory if code
        // generation fails and Auto can use the portable index.
        //

        if (Width == 16 && Isa == PerfectHashJitMaxIsaAvx512 &&
            Table->PilotTable->KeySizeInBytes == sizeof(PH_KEY128) &&
            Table->PilotTable->HardwareAes &&
            PhPilotLargeFootprint(Table->PilotTable) &&
            PhAesVaesAvailable()) {
            UseRing = TRUE;
        }
#endif
        Result = RawDogEmitPilotBatchEx(
            Table->PilotTable,
            Width,
            Isa,
            Prefetch || PhPilotLargeFootprint(Table->PilotTable),
            UseRing,
            &Code
        );
        if (SUCCEEDED(Result)) {
            if (Table->PilotBatch) {
                RawDogFreePilotCode((PVOID)(ULONG_PTR)Table->PilotBatch,
                                    Table->PilotCodeSize);
            }
            Table->PilotBatch =
                (PH_PILOT_BATCH_FUNCTION)(ULONG_PTR)Code.Address;
            Table->PilotCodeSize = Code.Size;
            if (UseRing) {
                Table->PilotHasPrefetch = PH_PILOT_PREFETCH_D32;
#if defined(PH_RAWDOG_ARM64)
            } else if (Code.HasPrefetch && Isa == PerfectHashJitMaxIsaSve2) {
                Table->PilotHasPrefetch = PH_PILOT_PREFETCH_SHORT;
#endif
            } else {
                Table->PilotHasPrefetch = Code.HasPrefetch;
            }
            Backend = PhOnlineJitBackendRawDogJit;
        } else if (DeepPrefetch || Backend != PhOnlineJitBackendAuto ||
                   Table->PilotBatch ||
                   (Result != PH_E_SYSTEM_CALL_FAILED &&
                    Result != E_OUTOFMEMORY &&
                    !(Result == PH_E_NOT_IMPLEMENTED &&
                      Table->PilotTable->UseAes &&
                      !Table->PilotTable->HardwareAes))) {
            //
            // Leave the mapping error in errno on POSIX. Embedding clients
            // control their own diagnostics, including on recompilation.
            //

            InterlockedCompareExchange(&Table->PilotCompileLock, 0, 1);
            return Result;
        }
#endif
        if (Backend == PhOnlineJitBackendAuto && VectorWidth > 1) {
            if (StrictVectorWidth) {
                InterlockedCompareExchange(&Table->PilotCompileLock, 0, 1);
                return PH_E_NOT_IMPLEMENTED;
            }
            Width = 1;
        }
        Table->UsePrefetchBatch = Prefetch;
        Table->CompiledVectorWidth = Width;
        if (EffectiveBackend) {
            *EffectiveBackend = Backend;
        }
        if (EffectiveVectorWidth) {
            *EffectiveVectorWidth = Width;
        }
        InterlockedCompareExchange(&Table->PilotCompileLock, 0, 1);
        return S_OK;
    }

    StrictVectorWidth = ((Flags & PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH) != 0);

    if (ARGUMENT_PRESENT(EffectiveBackend)) {
        *EffectiveBackend = Backend;
    }
    if (ARGUMENT_PRESENT(EffectiveVectorWidth)) {
        *EffectiveVectorWidth = VectorWidth;
    }

    switch (VectorWidth) {
        case 0:
        case 1:
            CandidateWidths[CandidateCount++] = 1;
            break;
        case 2:
            CandidateWidths[CandidateCount++] = 2;
            if (!StrictVectorWidth) {
                CandidateWidths[CandidateCount++] = 1;
            }
            break;
        case 4:
            CandidateWidths[CandidateCount++] = 4;
            if (!StrictVectorWidth) {
                CandidateWidths[CandidateCount++] = 1;
            }
            break;
        case 8:
            CandidateWidths[CandidateCount++] = 8;
            if (!StrictVectorWidth) {
                CandidateWidths[CandidateCount++] = 4;
                CandidateWidths[CandidateCount++] = 1;
            }
            break;
        case 16:
            CandidateWidths[CandidateCount++] = 16;
            if (!StrictVectorWidth) {
                CandidateWidths[CandidateCount++] = 8;
                CandidateWidths[CandidateCount++] = 4;
                CandidateWidths[CandidateCount++] = 1;
            }
            break;
        default:
            return E_INVALIDARG;
    }

    LastResult = PH_E_NOT_IMPLEMENTED;

    for (BackendIndex = 0; BackendIndex < ARRAYSIZE(Backends); BackendIndex++) {
        PH_ONLINE_JIT_BACKEND CandidateBackend = Backends[BackendIndex];
        if (Backend != PhOnlineJitBackendAuto && Backend != CandidateBackend) {
            continue;
        }
        for (Index = 0; Index < CandidateCount; Index++) {
            Result = PhCompileOnlineJitBackend(Context,
                                               Table,
                                               CandidateBackend,
                                               CandidateWidths[Index],
                                               JitMaxIsa);
            if (SUCCEEDED(Result)) {
                Table->UsePrefetchBatch =
                    ((Flags & PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH) != 0);
                Table->CompiledVectorWidth =
                    (CandidateWidths[Index] == 0) ? 1 : CandidateWidths[Index];
                if (ARGUMENT_PRESENT(EffectiveBackend)) {
                    *EffectiveBackend = CandidateBackend;
                }
                if (ARGUMENT_PRESENT(EffectiveVectorWidth)) {
                    *EffectiveVectorWidth = CandidateWidths[Index];
                }
                return S_OK;
            }
            LastResult = Result;
            if (Result == PH_E_NOT_IMPLEMENTED ||
                Result == PH_E_INVARIANT_CHECK_FAILED) {
                continue;
            }
            // A concurrent compile holds the table. Report the contention
            // rather than treating it as a RawDog failure and trying LLVM.
            if (Result != PH_E_TABLE_LOCKED &&
                Backend == PhOnlineJitBackendAuto &&
                CandidateBackend == PhOnlineJitBackendRawDogJit) {
                RawDogFailure = Result;
                break;
            }
            if (Result == PH_E_LLVM_BACKEND_NOT_FOUND &&
                FAILED(RawDogFailure)) {
                break;
            }
            return Result;
        }
    }

    // RawDog failed outright and LLVM is absent or has no routine for the
    // request. Neither of those explains the failure, so report RawDog's.
    return FAILED(RawDogFailure) ? RawDogFailure : LastResult;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetCudaSource(
    PH_ONLINE_JIT_TABLE *Table,
    char **SourceText,
    size_t *SourceSize
    )
{
    return PhOnlineJitGetCudaSourceEx(Table, 0, SourceText, SourceSize);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetCudaSourceEx(
    PH_ONLINE_JIT_TABLE *Table,
    uint32_t Flags,
    char **SourceText,
    size_t *SourceSize
    )
{
    HRESULT Result;
    ULONGLONG AllocationSize;
    PCHAR Buffer = NULL;
    ULONGLONG NumberOfBytesWritten = 0;
    STRING Name = {0};
    CHAR NameBuffer[] = "online_jit_table";

    if (!ARGUMENT_PRESENT(Table) ||
        (!ARGUMENT_PRESENT(Table->Table) &&
         !ARGUMENT_PRESENT(Table->PilotTable)) ||
        !ARGUMENT_PRESENT(SourceText)) {
        return E_INVALIDARG;
    }
    if ((Flags & ~(PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_KERNELS |
                   PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA)) != 0) {
        return E_INVALIDARG;
    }

    *SourceText = NULL;
    if (ARGUMENT_PRESENT(SourceSize)) {
        *SourceSize = 0;
    }

    if (Table->PilotTable != NULL) {
        if (Table->PilotTable->UseAes) {
            return PH_E_NOT_IMPLEMENTED;
        }
        Result = PhEstimatePilotCudaSourceBytes(Table->PilotTable,
                                                Flags,
                                                &AllocationSize);
    } else {
        Result = PhEstimateCudaSourceBytes(Table->Table,
                                           Flags,
                                           &AllocationSize);
    }
    if (FAILED(Result)) {
        return Result;
    }
    if (AllocationSize > ((ULONGLONG)~((size_t)0)) - 1) {
        return E_OUTOFMEMORY;
    }

    Buffer = (PCHAR)calloc(1, (size_t)AllocationSize + 1);
    if (!Buffer) {
        return E_OUTOFMEMORY;
    }

    Name.Buffer = NameBuffer;
    Name.Length = sizeof(NameBuffer) - sizeof(CHAR);
    Name.MaximumLength = sizeof(NameBuffer);

    if (Table->PilotTable != NULL) {
        Result = PhEmitOnlinePilotCudaSource(Table,
                                             &Name,
                                             Flags,
                                             AllocationSize,
                                             Buffer,
                                             &NumberOfBytesWritten);
    } else {
        Result = PhEmitOnlineCudaSource(Table->Table,
                                        &Name,
                                        Flags,
                                        AllocationSize,
                                        Buffer,
                                        &NumberOfBytesWritten);
    }
    if (FAILED(Result)) {
        free(Buffer);
        return Result;
    }

    Buffer[NumberOfBytesWritten] = '\0';

    *SourceText = Buffer;
    if (ARGUMENT_PRESENT(SourceSize)) {
        *SourceSize = (size_t)NumberOfBytesWritten;
    }

    return S_OK;
}

PH_ONLINE_JIT_API
void
PhOnlineJitFreeCudaSource(
    char *SourceText
    )
{
    free(SourceText);
}

PH_ONLINE_JIT_API
uint32_t
PhOnlineJitGetCudaPtxSupportedFlags(
    void
    )
{
    return PH_CUDA_PTX_SUPPORTED_FLAGS;
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitGetCudaPtxEx(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_opt_ const PH_ONLINE_JIT_CUDA_PTX_OPTIONS *Options,
    _Out_ char **PtxText,
    _Out_opt_ size_t *PtxSize
    )
{
    HRESULT Result;
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor;

    if (PtxSize) {
        *PtxSize = 0;
    }
    if (!PtxText) {
        return E_INVALIDARG;
    }
    *PtxText = NULL;

    Descriptor.SizeOfStruct = sizeof(Descriptor);
    Result = PhOnlineJitGetCudaTableDescriptor(Table, &Descriptor);
    if (FAILED(Result)) {
        return Result;
    }

    return PhEmitCudaPtx(&Descriptor, Options, PtxText, PtxSize);
}

PH_ONLINE_JIT_API
void
PhOnlineJitFreeCudaPtx(
    _In_opt_ char *PtxText
    )
{
    free(PtxText);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetCudaTableData(
    PH_ONLINE_JIT_TABLE *Table,
    void **TableData,
    size_t *TableDataSize,
    uint32_t *TableDataElementSize,
    size_t *NumberOfTableElements
    )
{
    PTABLE_INFO_ON_DISK TableInfo;
    ULONGLONG NumberOfTableElements64;
    ULONG ElementSizeInBytes;
    size_t CopySize;
    PVOID Buffer;
    PVOID Source;

    if (!ARGUMENT_PRESENT(Table) ||
        (!ARGUMENT_PRESENT(Table->Table) &&
         !ARGUMENT_PRESENT(Table->PilotTable)) ||
        !ARGUMENT_PRESENT(TableData)) {
        return E_INVALIDARG;
    }

    *TableData = NULL;
    if (ARGUMENT_PRESENT(TableDataSize)) {
        *TableDataSize = 0;
    }
    if (ARGUMENT_PRESENT(TableDataElementSize)) {
        *TableDataElementSize = 0;
    }
    if (ARGUMENT_PRESENT(NumberOfTableElements)) {
        *NumberOfTableElements = 0;
    }

    if (Table->PilotTable != NULL) {
        const PH_PILOT_MPHF_TABLE *Pilot;
        ULONGLONG RemapBytes;
        ULONGLONG PilotBytes;
        ULONGLONG TotalBytes64;
        SIZE_T TotalBytes;
        SIZE_T BaseOffset;
        PUCHAR OutBytes;
        ULONG RemapIndex;
        ULONG RemapWord;

        Pilot = Table->PilotTable;
        if (Pilot->UseAes) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (!ARGUMENT_PRESENT(Pilot->Pilots) ||
            (Pilot->RemapCount > 0u && !ARGUMENT_PRESENT(Pilot->Remap))) {
            return E_POINTER;
        }

        RemapBytes = (ULONGLONG)Pilot->RemapCount *
                     (ULONGLONG)sizeof(uint32_t);
        PilotBytes = (ULONGLONG)Pilot->TotalBuckets;
        if (PilotBytes > (~0ULL - RemapBytes)) {
            return E_OUTOFMEMORY;
        }
        TotalBytes64 = RemapBytes + PilotBytes;
        if (TotalBytes64 == 0ULL ||
            TotalBytes64 > (ULONGLONG)~((SIZE_T)0)) {
            return E_OUTOFMEMORY;
        }
        TotalBytes = (SIZE_T)TotalBytes64;

        OutBytes = (PUCHAR)malloc(TotalBytes);
        if (OutBytes == NULL) {
            return E_OUTOFMEMORY;
        }

        for (RemapIndex = 0; RemapIndex < Pilot->RemapCount; RemapIndex++) {
            RemapWord = (ULONG)Pilot->Remap[RemapIndex];
            BaseOffset = (SIZE_T)RemapIndex * 4u;
            OutBytes[BaseOffset] = (UCHAR)(RemapWord & 0xFFu);
            OutBytes[BaseOffset + 1u] =
                (UCHAR)((RemapWord >> 8u) & 0xFFu);
            OutBytes[BaseOffset + 2u] =
                (UCHAR)((RemapWord >> 16u) & 0xFFu);
            OutBytes[BaseOffset + 3u] =
                (UCHAR)((RemapWord >> 24u) & 0xFFu);
        }

        memmove(OutBytes + (SIZE_T)RemapBytes,
                Pilot->Pilots,
                (SIZE_T)PilotBytes);

        *TableData = OutBytes;
        if (ARGUMENT_PRESENT(TableDataSize)) {
            *TableDataSize = (size_t)TotalBytes;
        }
        if (ARGUMENT_PRESENT(TableDataElementSize)) {
            *TableDataElementSize = sizeof(uint8_t);
        }
        if (ARGUMENT_PRESENT(NumberOfTableElements)) {
            *NumberOfTableElements = (size_t)TotalBytes;
        }

        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table) ||
        !ARGUMENT_PRESENT(Table->Table->TableInfoOnDisk)) {
        return E_INVALIDARG;
    }

    TableInfo = Table->Table->TableInfoOnDisk;
    NumberOfTableElements64 = TableInfo->NumberOfTableElements.QuadPart;
    ElementSizeInBytes = TableInfo->AssignedElementSizeInBytes;
    if (ElementSizeInBytes == 0) {
        return E_INVALIDARG;
    }
    if (NumberOfTableElements64 >
        (((ULONGLONG)~((size_t)0)) / (ULONGLONG)ElementSizeInBytes)) {
        return E_OUTOFMEMORY;
    }
    CopySize = (size_t)(NumberOfTableElements64 * (ULONGLONG)ElementSizeInBytes);

    if (ElementSizeInBytes == sizeof(USHORT)) {
        Source = Table->Table->Assigned16;
    } else if (ElementSizeInBytes == sizeof(ULONG)) {
        Source = Table->Table->Assigned;
    } else {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (Source == NULL) {
        return E_POINTER;
    }

    Buffer = malloc(CopySize);
    if (Buffer == NULL) {
        return E_OUTOFMEMORY;
    }

    memmove(Buffer, Source, CopySize);

    *TableData = Buffer;
    if (ARGUMENT_PRESENT(TableDataSize)) {
        *TableDataSize = CopySize;
    }
    if (ARGUMENT_PRESENT(TableDataElementSize)) {
        *TableDataElementSize = ElementSizeInBytes;
    }
    if (ARGUMENT_PRESENT(NumberOfTableElements)) {
        *NumberOfTableElements = (size_t)NumberOfTableElements64;
    }

    return S_OK;
}

PH_ONLINE_JIT_API
void
PhOnlineJitFreeCudaTableData(
    void *TableData
    )
{
    free(TableData);
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitImportCompactPilot(
    _In_ const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *Descriptor,
    _In_reads_bytes_(TableDataSize) const void *TableData,
    _In_ size_t TableDataSize,
    _Outptr_result_maybenull_ PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    const PH_ONLINE_JIT_TABLE_INFO *Info;
    PH_ONLINE_JIT_TABLE *Wrapper;
    PPH_PILOT_MPHF_TABLE Pilot;
    uint64_t Buckets;
    uint64_t Slots;
    uint64_t RemapBytes;
    uint32_t Index;

    if (!TablePointer) {
        return E_INVALIDARG;
    }
    *TablePointer = NULL;
    if (!Descriptor || Descriptor->SizeOfStruct != sizeof(*Descriptor) ||
        Descriptor->Flags != PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT ||
        Descriptor->HashAbiVersion != PH_ONLINE_JIT_HASH_ABI_VERSION ||
        Descriptor->DownsizeMode != PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE ||
        !TableData || Descriptor->TableDataSizeInBytes != TableDataSize) {
        return E_INVALIDARG;
    }

    Info = &Descriptor->Info;
    Buckets = (uint64_t)Descriptor->NumParts * Info->HashMask;
    Slots = (uint64_t)Descriptor->NumParts * Descriptor->SlotsPerPart;
    RemapBytes = (uint64_t)Descriptor->RemapCount * sizeof(uint32_t);
    if ((Info->KeySizeInBytes != 4 && Info->KeySizeInBytes != 8) ||
        Info->OriginalKeySizeInBytes != Info->KeySizeInBytes ||
        Info->HashFunctionId > PhOnlineJitHashMultiplyXorShiftMultiplyRX ||
        Info->AssignedElementSizeInBytes != 1 ||
        !Info->NumberOfKeys || Info->NumberOfKeys > UINT32_MAX ||
        Slots != Info->NumberOfKeys + Descriptor->RemapCount ||
        !Buckets || Buckets > UINT32_MAX ||
        Buckets + RemapBytes != TableDataSize ||
        Info->NumberOfTableElements != TableDataSize) {
        return E_INVALIDARG;
    }

    Pilot = (PPH_PILOT_MPHF_TABLE)calloc(1, sizeof(*Pilot));
    if (!Pilot) {
        return E_OUTOFMEMORY;
    }
    Pilot->NumberOfKeys = Info->NumberOfKeys;
    Pilot->GlobalSeed = ((uint64_t)Info->Seed2 << 32) | Info->Seed1;
    Pilot->KeySizeInBytes = Info->KeySizeInBytes;
    Pilot->NumParts = Descriptor->NumParts;
    Pilot->BucketsPerPart = Info->HashMask;
    Pilot->SlotsPerPart = Descriptor->SlotsPerPart;
    Pilot->TotalBuckets = Buckets;
    Pilot->TotalSlots = Slots;
    Pilot->RemapCount = Descriptor->RemapCount;
    if (FAILED(PhPilotAllocateTableData(Pilot, PhPilotPagesAuto))) {
        PhPilotMphfDestroy(Pilot);
        return E_OUTOFMEMORY;
    }
    for (Index = 0; Index < Pilot->RemapCount; Index++) {
        const uint8_t *Bytes = (const uint8_t *)TableData + (size_t)Index * 4;

        Pilot->Remap[Index] = (uint32_t)Bytes[0] |
                              ((uint32_t)Bytes[1] << 8) |
                              ((uint32_t)Bytes[2] << 16) |
                              ((uint32_t)Bytes[3] << 24);
        if (Pilot->Remap[Index] >= Pilot->NumberOfKeys) {
            PhPilotMphfDestroy(Pilot);
            return E_INVALIDARG;
        }
    }
    memmove(Pilot->Pilots,
            (const uint8_t *)TableData + (size_t)RemapBytes,
            (size_t)Buckets);

    Wrapper = (PH_ONLINE_JIT_TABLE *)calloc(1, sizeof(*Wrapper));
    if (!Wrapper) {
        PhPilotMphfDestroy(Pilot);
        return E_OUTOFMEMORY;
    }
    Wrapper->HashFunction = (PH_ONLINE_JIT_HASH_FUNCTION)Info->HashFunctionId;
    Wrapper->PilotTable = Pilot;
    *TablePointer = Wrapper;
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetTableInfo(
    PH_ONLINE_JIT_TABLE *Table,
    PH_ONLINE_JIT_TABLE_INFO *TableInfo
    )
{
    HRESULT Result;
    PTABLE_INFO_ON_DISK Info;
    PUCHAR TableInfoBytes;
    size_t Offset;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(TableInfo)) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        const PH_PILOT_MPHF_TABLE *Pilot;

        Pilot = Table->PilotTable;
        memset(TableInfo, 0, sizeof(*TableInfo));
        TableInfo->KeySizeInBytes = Pilot->KeySizeInBytes;
        TableInfo->OriginalKeySizeInBytes = Pilot->KeySizeInBytes;
        TableInfo->AssignedElementSizeInBytes = sizeof(uint8_t);
        TableInfo->HashFunctionId = (uint32_t)Table->HashFunction;
        TableInfo->MaskFunctionId = 0u;
        TableInfo->HashMask = Pilot->BucketsPerPart;
        TableInfo->IndexMask = (Pilot->NumberOfKeys > 0)
                                   ? (uint32_t)(Pilot->NumberOfKeys - 1ULL)
                                   : 0u;
        TableInfo->Seed1 = (uint32_t)Pilot->GlobalSeed;
        TableInfo->Seed2 = (uint32_t)(Pilot->GlobalSeed >> 32);
        TableInfo->NumberOfKeys = Pilot->NumberOfKeys;
        TableInfo->NumberOfTableElements =
            (uint64_t)Pilot->RemapCount * (uint64_t)sizeof(uint32_t) +
            Pilot->TotalBuckets;
        TableInfo->DownsizeBitmap = 0ULL;
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table) ||
        !ARGUMENT_PRESENT(Table->Table->TableInfoOnDisk)) {
        return E_INVALIDARG;
    }

    Info = Table->Table->TableInfoOnDisk;
    TableInfoBytes = (PUCHAR)TableInfo;
    for (Offset = 0; Offset < sizeof(*TableInfo); Offset++) {
        TableInfoBytes[Offset] = 0;
    }

    TableInfo->KeySizeInBytes = Info->KeySizeInBytes;
    TableInfo->OriginalKeySizeInBytes = Info->OriginalKeySizeInBytes;
    TableInfo->AssignedElementSizeInBytes = Info->AssignedElementSizeInBytes;
    {
        PH_ONLINE_JIT_HASH_FUNCTION PublicHashFunction;

        Result = PhMapPerfectHashHashFunctionToOnlineJit(
            Table->Table->HashFunctionId,
            &PublicHashFunction
        );
        if (FAILED(Result)) {
            return Result;
        }
        TableInfo->HashFunctionId = (uint32_t)PublicHashFunction;
    }
    TableInfo->MaskFunctionId = Table->Table->MaskFunctionId;
    TableInfo->HashMask = Info->HashMask;
    TableInfo->IndexMask = Info->IndexMask;
    TableInfo->Seed1 = Info->Seed1;
    TableInfo->Seed2 = Info->Seed2;
    TableInfo->Seed3 = Info->Seed3;
    TableInfo->Seed4 = Info->Seed4;
    TableInfo->Seed5 = Info->Seed5;
    TableInfo->NumberOfKeys = Info->NumberOfKeys.QuadPart;
    TableInfo->NumberOfTableElements = Info->NumberOfTableElements.QuadPart;
    TableInfo->DownsizeBitmap = Table->Table->DownsizeBitmap;

    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetCudaTableDescriptor(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _Inout_ PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *Descriptor
    )
{
    HRESULT Result;
    ULONG Index;
    ULONG ElementSize;
    PH_ONLINE_JIT_TABLE_INFO *Info;
    PERFECT_HASH_CUDA_DOWNSIZE_BIT_RUN Runs[
        PERFECT_HASH_MAX_CUDA_DOWNSIZE_BIT_RUNS
    ];

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Descriptor) ||
        Descriptor->SizeOfStruct < sizeof(*Descriptor)) {
        return E_INVALIDARG;
    }

    memset(Descriptor, 0, sizeof(*Descriptor));
    Descriptor->SizeOfStruct = sizeof(*Descriptor);
    if (Table->PilotTable && Table->PilotTable->UseAes) {
        return PH_E_NOT_IMPLEMENTED;
    }
    Descriptor->HashAbiVersion = PH_ONLINE_JIT_HASH_ABI_VERSION;
    Info = &Descriptor->Info;
    Result = PhOnlineJitGetTableInfo(Table, Info);
    if (FAILED(Result)) {
        return Result;
    }

    ElementSize = Info->AssignedElementSizeInBytes;
    if (!ElementSize || Info->NumberOfTableElements > SIZE_MAX / ElementSize) {
        return E_INVALIDARG;
    }

    Descriptor->TableDataSizeInBytes =
        Info->NumberOfTableElements * ElementSize;
    if (Table->PilotTable) {
        Descriptor->Flags = PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT;
        Descriptor->NumParts = Table->PilotTable->NumParts;
        Descriptor->SlotsPerPart = Table->PilotTable->SlotsPerPart;
        Descriptor->RemapCount = Table->PilotTable->RemapCount;
        return S_OK;
    }

    if (Table->Table->State.UsingBipartite) {
        Descriptor->Flags |= PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE;
        Descriptor->SecondOffset = Table->Table->Bank1Elements;
    }
    if (Table->Table->State.UsingFastRange) {
        Descriptor->Flags |= PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE;
    }
    if (Info->OriginalKeySizeInBytes == sizeof(ULONG)) {
        return S_OK;
    }

    Descriptor->RunCount = PhGetCudaDownsizeRuns(Info->DownsizeBitmap, Runs);
    if (Descriptor->RunCount > ARRAYSIZE(Descriptor->RunMask)) {
        Descriptor->DownsizeMode = PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX;
        PhGetCudaDownsizeMoveMasks(Info->DownsizeBitmap, Descriptor->MoveMask);
    } else {
        Descriptor->DownsizeMode = PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS;
        for (Index = 0; Index < Descriptor->RunCount; Index++) {
            ULONG Offset;
            ULONG Length;

            Offset = Runs[Index].OutOffset;
            Length = Runs[Index].RunLength;
            if (Offset + Length > 32u) {
                return E_INVALIDARG;
            }

            Descriptor->RunShift[Index] = Runs[Index].StartBit - Offset;
            Descriptor->RunMask[Index] = (ULONG)(((1ULL << Length) - 1ULL) <<
                                                  Offset);
        }
    }

    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineGetRawTableMetrics(
    void *RawPerfectHashTable,
    PH_ONLINE_JIT_TABLE_METRICS *Metrics
    )
{
    PPERFECT_HASH_TABLE InnerTable;
    PTABLE_INFO_ON_DISK Info;

    if (!ARGUMENT_PRESENT(RawPerfectHashTable) ||
        !ARGUMENT_PRESENT(Metrics)) {
        return E_INVALIDARG;
    }

    if (Metrics->SizeOfStruct != 0 &&
        Metrics->SizeOfStruct < sizeof(*Metrics)) {
        return E_INVALIDARG;
    }

    InnerTable = (PPERFECT_HASH_TABLE)RawPerfectHashTable;
    Info = InnerTable->TableInfoOnDisk;
    if (!ARGUMENT_PRESENT(Info)) {
        return E_INVALIDARG;
    }

    memset(Metrics, 0, sizeof(*Metrics));
    Metrics->SizeOfStruct = sizeof(*Metrics);
    Metrics->AlgorithmId = (uint32_t)InnerTable->AlgorithmId;
    Metrics->HashFunctionId = (uint32_t)InnerTable->HashFunctionId;
    Metrics->MaskFunctionId = (uint32_t)InnerTable->MaskFunctionId;
    Metrics->AssignedElementSizeInBytes = Info->AssignedElementSizeInBytes;
    Metrics->Flags = Info->Flags.AsULong;
    Metrics->NumberOfKeys = Info->NumberOfKeys.QuadPart;
    Metrics->NumberOfTableElements = Info->NumberOfTableElements.QuadPart;
    Metrics->TableDataSizeInBytes = (InnerTable->TableDataSizeInBytes > 0)
        ? (uint64_t)InnerTable->TableDataSizeInBytes
        : (Info->NumberOfTableElements.QuadPart *
           (uint64_t)Info->AssignedElementSizeInBytes);
    Metrics->NumberOfAttempts = Info->NumberOfAttempts;
    Metrics->NumberOfFailedAttempts = Info->NumberOfFailedAttempts;
    Metrics->NumberOfSolutionsFound = Info->NumberOfSolutionsFound;

    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetTableMetrics(
    PH_ONLINE_JIT_TABLE *Table,
    PH_ONLINE_JIT_TABLE_METRICS *Metrics
    )
{
    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Metrics)) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        const PH_PILOT_MPHF_TABLE *Pilot = Table->PilotTable;
        if (Metrics->SizeOfStruct != 0 &&
            Metrics->SizeOfStruct < sizeof(*Metrics)) {
            return E_INVALIDARG;
        }
        memset(Metrics, 0, sizeof(*Metrics));
        Metrics->SizeOfStruct = sizeof(*Metrics);
        Metrics->AlgorithmId = PH_ONLINE_JIT_METRICS_ALGORITHM_PILOT_MPHF;
        Metrics->HashFunctionId = (uint32_t)Table->HashFunction;
        Metrics->MaskFunctionId = 0u;
        Metrics->AssignedElementSizeInBytes = sizeof(uint8_t);
        Metrics->Flags = PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT;
        if (Pilot->UseAes) {
            Metrics->Flags |= PH_ONLINE_JIT_CREATE_FLAG_PILOT_AES;
        }
        Metrics->NumberOfKeys = Pilot->NumberOfKeys;
        Metrics->NumberOfTableElements = Pilot->TotalBuckets;
        Metrics->TableDataSizeInBytes =
            Pilot->TotalBuckets * (uint64_t)sizeof(uint8_t) +
            (uint64_t)Pilot->RemapCount * (uint64_t)sizeof(uint32_t);
        Metrics->NumberOfAttempts = Pilot->Attempts;
        Metrics->NumberOfFailedAttempts =
            (Pilot->Attempts > 0ULL) ? (Pilot->Attempts - 1ULL) : 0ULL;
        Metrics->NumberOfSolutionsFound = 1ULL;
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table)) {
        return E_INVALIDARG;
    }

    {
        PH_ONLINE_JIT_HASH_FUNCTION PublicHashFunction;
        int32_t Result;

        Result = PhOnlineGetRawTableMetrics(Table->Table, Metrics);
        if (FAILED(Result)) {
            return Result;
        }
        Result = PhMapPerfectHashHashFunctionToOnlineJit(
            Table->Table->HashFunctionId,
            &PublicHashFunction
        );
        if (FAILED(Result)) {
            return Result;
        }
        Metrics->HashFunctionId = (uint32_t)PublicHashFunction;
        return S_OK;
    }
}

C_ASSERT(sizeof(PH_ONLINE_JIT_CPU_AFFINITY_INFO) == 64);

PH_ONLINE_JIT_API
int32_t
PhOnlineJitQueryRecommendedCpuAffinityForSize(
    uint64_t WorkingSetSizeInBytes,
    PH_ONLINE_JIT_CPU_AFFINITY_INFO *AffinityInfo
    )
{
    RTL_RECOMMENDED_CPU_AFFINITY Affinity;
    uint32_t Flags = 0;

    if (!ARGUMENT_PRESENT(AffinityInfo)) {
        return E_INVALIDARG;
    }
    if (AffinityInfo->SizeOfStruct != 0 &&
        AffinityInfo->SizeOfStruct < sizeof(*AffinityInfo)) {
        return E_INVALIDARG;
    }

    PhRtlQueryRecommendedCpuAffinity((ULONGLONG)WorkingSetSizeInBytes,
                                     &Affinity);

    if (Affinity.HasRecommendation) {
        Flags |= PH_ONLINE_JIT_CPU_AFFINITY_FLAG_HAS_RECOMMENDATION;
    }
    if (Affinity.AsymmetricL3) {
        Flags |= PH_ONLINE_JIT_CPU_AFFINITY_FLAG_ASYMMETRIC_L3;
    }
    if (Affinity.PreferLargeL3) {
        Flags |= PH_ONLINE_JIT_CPU_AFFINITY_FLAG_PREFER_LARGE_L3;
    }

    memset(AffinityInfo, 0, sizeof(*AffinityInfo));
    AffinityInfo->SizeOfStruct = sizeof(*AffinityInfo);
    AffinityInfo->Flags = Flags;
    AffinityInfo->WorkingSetSizeInBytes = WorkingSetSizeInBytes;
    AffinityInfo->RecommendedGroupMask = Affinity.RecommendedGroupMask;
    AffinityInfo->RecommendedCpuId = Affinity.RecommendedCpuId;
    AffinityInfo->RecommendedProcessorGroup = Affinity.RecommendedProcessorGroup;
    AffinityInfo->RecommendedGroupProcessorIndex =
        Affinity.RecommendedGroupProcessorIndex;
    AffinityInfo->PermittedCpuCount = Affinity.PermittedCpuCount;
    AffinityInfo->RecommendedMatchingCpuCount =
        Affinity.RecommendedMatchingCpuCount;
    AffinityInfo->L1DataCacheSizeInBytes =
        Affinity.Topology.L1DataCacheSizeInBytes;
    AffinityInfo->L2MaxCoreSizeInBytes = Affinity.Topology.L2MaxCoreSizeInBytes;
    AffinityInfo->L3MinSliceSizeInBytes =
        Affinity.Topology.L3MinSliceSizeInBytes;
    AffinityInfo->L3MaxSliceSizeInBytes =
        Affinity.Topology.L3MaxSliceSizeInBytes;
    AffinityInfo->RecommendedL3SizeInBytes = Affinity.RecommendedL3SizeInBytes;

    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetTableRecommendedCpuAffinity(
    const PH_ONLINE_JIT_TABLE *Table,
    PH_ONLINE_JIT_CPU_AFFINITY_INFO *AffinityInfo
    )
{
    PH_ONLINE_JIT_TABLE_METRICS Metrics;
    int32_t Result;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(AffinityInfo)) {
        return E_INVALIDARG;
    }

    memset(&Metrics, 0, sizeof(Metrics));
    Metrics.SizeOfStruct = sizeof(Metrics);
    Result = PhOnlineJitGetTableMetrics((PH_ONLINE_JIT_TABLE *)Table, &Metrics);
    if (FAILED(Result)) {
        return Result;
    }

    return PhOnlineJitQueryRecommendedCpuAffinityForSize(
        Metrics.TableDataSizeInBytes,
        AffinityInfo
    );
}

static
HRESULT
PhDispatchOnlineJitVectorChunk(
    _In_ PPERFECT_HASH_TABLE_JIT_INTERFACE Jit,
    _In_ uint32_t VectorWidth,
    _In_reads_(VectorWidth) const uint32_t *Keys,
    _Out_writes_(VectorWidth) uint32_t *Indexes
    )
{
    switch (VectorWidth) {
        case 16:
            if (Jit->Vtbl->Index32x16Ptr) {
                return Jit->Vtbl->Index32x16Ptr(Jit, (const ULONG *)Keys, (PULONG)Indexes);
            }
            return Jit->Vtbl->Index32x16(
                Jit,
                (ULONG)Keys[0],  (ULONG)Keys[1],
                (ULONG)Keys[2],  (ULONG)Keys[3],
                (ULONG)Keys[4],  (ULONG)Keys[5],
                (ULONG)Keys[6],  (ULONG)Keys[7],
                (ULONG)Keys[8],  (ULONG)Keys[9],
                (ULONG)Keys[10], (ULONG)Keys[11],
                (ULONG)Keys[12], (ULONG)Keys[13],
                (ULONG)Keys[14], (ULONG)Keys[15],
                (PULONG)&Indexes[0],  (PULONG)&Indexes[1],
                (PULONG)&Indexes[2],  (PULONG)&Indexes[3],
                (PULONG)&Indexes[4],  (PULONG)&Indexes[5],
                (PULONG)&Indexes[6],  (PULONG)&Indexes[7],
                (PULONG)&Indexes[8],  (PULONG)&Indexes[9],
                (PULONG)&Indexes[10], (PULONG)&Indexes[11],
                (PULONG)&Indexes[12], (PULONG)&Indexes[13],
                (PULONG)&Indexes[14], (PULONG)&Indexes[15]
            );

        case 8:
            if (Jit->Vtbl->Index32x8Ptr) {
                return Jit->Vtbl->Index32x8Ptr(Jit, (const ULONG *)Keys, (PULONG)Indexes);
            }
            return Jit->Vtbl->Index32x8(
                Jit,
                (ULONG)Keys[0], (ULONG)Keys[1],
                (ULONG)Keys[2], (ULONG)Keys[3],
                (ULONG)Keys[4], (ULONG)Keys[5],
                (ULONG)Keys[6], (ULONG)Keys[7],
                (PULONG)&Indexes[0], (PULONG)&Indexes[1],
                (PULONG)&Indexes[2], (PULONG)&Indexes[3],
                (PULONG)&Indexes[4], (PULONG)&Indexes[5],
                (PULONG)&Indexes[6], (PULONG)&Indexes[7]
            );

        case 4:
            if (Jit->Vtbl->Index32x4Ptr) {
                return Jit->Vtbl->Index32x4Ptr(Jit, (const ULONG *)Keys, (PULONG)Indexes);
            }
            return Jit->Vtbl->Index32x4(
                Jit,
                (ULONG)Keys[0], (ULONG)Keys[1],
                (ULONG)Keys[2], (ULONG)Keys[3],
                (PULONG)&Indexes[0], (PULONG)&Indexes[1],
                (PULONG)&Indexes[2], (PULONG)&Indexes[3]
            );

        case 2:
            return Jit->Vtbl->Index32x2(
                Jit,
                (ULONG)Keys[0], (ULONG)Keys[1],
                (PULONG)&Indexes[0], (PULONG)&Indexes[1]
            );

        default:
            return PH_E_NOT_IMPLEMENTED;
    }
}

//
// Keep per-call temporary storage in the C frame so the generated leaf
// never adjusts the stack. The allocation covers three blocks of 16
// hashes, parts and bucket offsets on x64. NEON recomputes the part.
// SVE2 rotates 32 hashes, bucket offsets and part numbers in place.
//

static
DECLSPEC_NOINLINE
VOID
PhRunPilotD32Batch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ const void *Keys,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_ size_t Count
    )
{
    PH_PILOT_D32_FUNCTION Deep;
    uint64_t Scratch[PH_PILOT_BATCH_SCRATCH_QWORDS];

    Deep = (PH_PILOT_D32_FUNCTION)((ULONG_PTR)Table->PilotBatch +
                                   PH_PILOT_D32_ENTRY_OFFSET);
    Deep(Keys, Indexes, Count, Scratch);
}

VOID
PhRunPilotBatch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ const void *Keys,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_ size_t Count
    )
{
    if (Table->PilotHasPrefetch == PH_PILOT_PREFETCH_D32) {
        PhRunPilotD32Batch(Table, Keys, Indexes, Count);
    } else {
#if defined(_M_X64) || defined(__x86_64__)
        uint64_t Scratch[3 * 16];

        Table->PilotBatch(Keys, Indexes, Count, Scratch);
#else
        Table->PilotBatch(Keys, Indexes, Count, NULL);
#endif
    }
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32x2(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    uint32_t *Indexes
    )
{
    HRESULT Result;
    PTABLE_INFO_ON_DISK TableInfo;
    PPERFECT_HASH_TABLE_JIT_INTERFACE Jit;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Keys) ||
        !ARGUMENT_PRESENT(Indexes)) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        if (Table->PilotTable->KeySizeInBytes != sizeof(uint32_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (Table->PilotBatch) {
            PhRunPilotBatch(Table, Keys, Indexes, 2u);
            return S_OK;
        }
        PhPilotMphfIndex32BatchScalar(Table->PilotTable, Keys, 2u, Indexes);
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table)) {
        return E_INVALIDARG;
    }

    TableInfo = Table->Table->TableInfoOnDisk;
    if (ARGUMENT_PRESENT(TableInfo) &&
        TableInfo->OriginalKeySizeInBytes > sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = PhGetOnlineJitInterface(Table, &Jit);
    if (FAILED(Result)) {
        return Result;
    }

    return PhDispatchOnlineJitVectorChunk(Jit, 2, Keys, Indexes);
}

//
// Keep the addressable key in its own frame for batch-only mappings.
// At count one even a D32 mapping needs no scratch at its base entry.
//

static
DECLSPEC_NOINLINE
int32_t
PhRunPilotCompiledScalar32(
    _In_ PH_PILOT_BATCH_FUNCTION Batch,
    _In_ uint32_t Key,
    _Out_ uint32_t *Index
    )
{
    Batch(&Key, Index, 1, NULL);
    return S_OK;
}

#if defined(PH_RAWDOG_X64)

//
// Keep the mapping check out of the CHM and portable paths. The
// scalar entry takes the same arguments as PhOnlineJitIndex32.
// Check the current mapping each time. A legacy compiler can
// replace it with one containing only the batch entry.
//

static
DECLSPEC_NOINLINE
int32_t
PhRunPilotScalar32(
    _In_ const PH_ONLINE_JIT_TABLE *Table,
    _In_ uint32_t Key,
    _Out_ uint32_t *Index
    )
{
    const BYTE *Code;
    SIZE_T Size;
    PH_PILOT_SCALAR32_FUNCTION Scalar;

    Code = (const BYTE *)(ULONG_PTR)Table->PilotBatch;
    Size = Table->PilotCodeSize;
    if (PH_JIT_UNLIKELY(Size < PH_PILOT_SCALAR32_SIZE ||
                        Code[Size - 1] != PH_PILOT_SCALAR32_TAG)) {
        return PhRunPilotCompiledScalar32(Table->PilotBatch, Key, Index);
    }

    Scalar = (PH_PILOT_SCALAR32_FUNCTION)(ULONG_PTR)(
        Code + Size - PH_PILOT_SCALAR32_SIZE
    );
    return Scalar(Table, Key, Index);
}

#endif

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitGetScalarIndex32Function(
    _In_ const PH_ONLINE_JIT_TABLE *Table,
    _Out_ PH_ONLINE_JIT_INDEX32_FN *FunctionPointer
    )
{
    PTABLE_INFO_ON_DISK Info;
    PPERFECT_HASH_TABLE_JIT Jit;

    if (!FunctionPointer) {
        return E_INVALIDARG;
    }
    *FunctionPointer = NULL;
    if (!Table) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable || Table->Count128 || !Table->Table) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Info = Table->Table->TableInfoOnDisk;
    Jit = Table->Table->Jit;
    if (!Info || Info->OriginalKeySizeInBytes != sizeof(uint32_t) ||
        !Jit || !Jit->Flags.Valid || !Jit->Flags.Index32Compiled ||
        !Jit->Index32Function) {
        return PH_E_NOT_IMPLEMENTED;
    }

    *FunctionPointer = (PH_ONLINE_JIT_INDEX32_FN)Jit->Index32Function;
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32(
    PH_ONLINE_JIT_TABLE *Table,
    uint32_t Key,
    uint32_t *Index
    )
{
    PTABLE_INFO_ON_DISK TableInfo;
    PPERFECT_HASH_TABLE_JIT Jit;
    ULONG (*IndexFunction)(_In_ ULONG Key);

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Index)) {
        return E_INVALIDARG;
    }

    //
    // Keep CHM on the fall-through path in GCC's x64 scalar dispatcher.
    // Within CompactPilot, let the portable lookup fall through to its
    // tail call so it avoids a second taken conditional branch.
    //

    if (PH_JIT_UNLIKELY(Table->PilotTable != NULL)) {
        if (Table->PilotTable->KeySizeInBytes != sizeof(uint32_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (PH_JIT_UNLIKELY(Table->PilotBatch != NULL)) {
#if defined(PH_RAWDOG_X64)
            return PhRunPilotScalar32(Table, Key, Index);
#else
            return PhRunPilotCompiledScalar32(Table->PilotBatch, Key, Index);
#endif
        }
        return PhPilotMphfLookup32(Table->PilotTable, Key, Index);
    }

    if (!ARGUMENT_PRESENT(Table->Table)) {
        return E_INVALIDARG;
    }

    TableInfo = Table->Table->TableInfoOnDisk;
    if (ARGUMENT_PRESENT(TableInfo) &&
        TableInfo->OriginalKeySizeInBytes > sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    //
    // Both JIT backends bind the scalar entry on the table.  Call it
    // directly so each lookup needs only one indirect call.  Read the
    // current binding on every lookup as compilation can replace it.
    // Test the call target before the flags so GCC can load it before
    // branching to the compiled path. Both flags must still be set.
    //

    Jit = Table->Table->Jit;
    if (Jit && Jit->Index32Function && Jit->Flags.Valid &&
        Jit->Flags.Index32Compiled) {
        IndexFunction = (ULONG (*)(_In_ ULONG Key))Jit->Index32Function;
        *Index = IndexFunction((ULONG)Key);
        return S_OK;
    }

    return Table->Table->Vtbl->Index(Table->Table, (ULONG)Key, (PULONG)Index);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex64(
    PH_ONLINE_JIT_TABLE *Table,
    uint64_t Key,
    uint32_t *Index
    )
{
    PTABLE_INFO_ON_DISK TableInfo;
    ULONG DownsizedKey;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Index)) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        if (Table->PilotTable->KeySizeInBytes != sizeof(uint64_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (Table->PilotBatch) {
            PhRunPilotBatch(Table, &Key, Index, 1);
            return S_OK;
        }
        *Index = PhPilotMphfIndex64(Table->PilotTable, Key);
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table) ||
        !ARGUMENT_PRESENT(Table->Table->TableInfoOnDisk)) {
        return E_INVALIDARG;
    }

    TableInfo = Table->Table->TableInfoOnDisk;
    if (TableInfo->OriginalKeySizeInBytes <= sizeof(uint32_t) ||
        TableInfo->KeySizeInBytes > sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }
    DownsizedKey = (ULONG)PhExtractBits64Fast(
        Table->Table->Rtl,
        (uint64_t)Key,
        (uint64_t)Table->Table->DownsizeBitmap
    );
    return Table->Table->Vtbl->Index(Table->Table, DownsizedKey, (PULONG)Index);
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitFind64(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ uint64_t Key,
    _In_ const uint64_t *OrderedKeys,
    _Out_ uint32_t *Index
    )
{
    HRESULT Result;
    uint32_t Slot;
    ULONGLONG Count;

    if (!Table || Table->Ordered128 || !OrderedKeys || !Index) {
        return E_INVALIDARG;
    }
    Result = PhOnlineJitIndex64(Table, Key, &Slot);
    if (Result == E_FAIL) {
        //
        // An unseen key can map to a self-loop in a non-bipartite graph.
        //
        *Index = UINT32_MAX;
        return S_OK;
    }
    if (FAILED(Result)) {
        return Result;
    }
    Count = (Table->PilotTable ?
             Table->PilotTable->NumberOfKeys :
             Table->Table->TableInfoOnDisk->NumberOfKeys.QuadPart);
    *Index = (Slot < Count && OrderedKeys[Slot] == Key) ?
             Slot : UINT32_MAX;
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32x4(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    uint32_t *Indexes
    )
{
    HRESULT Result;
    PTABLE_INFO_ON_DISK TableInfo;
    PPERFECT_HASH_TABLE_JIT_INTERFACE Jit;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Keys) ||
        !ARGUMENT_PRESENT(Indexes)) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        if (Table->PilotTable->KeySizeInBytes != sizeof(uint32_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (Table->PilotBatch) {
            PhRunPilotBatch(Table, Keys, Indexes, 4u);
            return S_OK;
        }
        PhPilotMphfIndex32BatchScalar(Table->PilotTable, Keys, 4u, Indexes);
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table)) {
        return E_INVALIDARG;
    }

    TableInfo = Table->Table->TableInfoOnDisk;
    if (ARGUMENT_PRESENT(TableInfo) &&
        TableInfo->OriginalKeySizeInBytes > sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = PhGetOnlineJitInterface(Table, &Jit);
    if (FAILED(Result)) {
        return Result;
    }

    return PhDispatchOnlineJitVectorChunk(Jit, 4, Keys, Indexes);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32x8(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    uint32_t *Indexes
    )
{
    HRESULT Result;
    PTABLE_INFO_ON_DISK TableInfo;
    PPERFECT_HASH_TABLE_JIT_INTERFACE Jit;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Keys) ||
        !ARGUMENT_PRESENT(Indexes)) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        if (Table->PilotTable->KeySizeInBytes != sizeof(uint32_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (Table->PilotBatch) {
            PhRunPilotBatch(Table, Keys, Indexes, 8u);
            return S_OK;
        }
        PhPilotMphfIndex32BatchScalar(Table->PilotTable, Keys, 8u, Indexes);
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table)) {
        return E_INVALIDARG;
    }

    TableInfo = Table->Table->TableInfoOnDisk;
    if (ARGUMENT_PRESENT(TableInfo) &&
        TableInfo->OriginalKeySizeInBytes > sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = PhGetOnlineJitInterface(Table, &Jit);
    if (FAILED(Result)) {
        return Result;
    }

    return PhDispatchOnlineJitVectorChunk(Jit, 8, Keys, Indexes);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32x16(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    uint32_t *Indexes
    )
{
    HRESULT Result;
    PTABLE_INFO_ON_DISK TableInfo;
    PPERFECT_HASH_TABLE_JIT_INTERFACE Jit;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Keys) ||
        !ARGUMENT_PRESENT(Indexes)) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        if (Table->PilotTable->KeySizeInBytes != sizeof(uint32_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (Table->PilotBatch) {
            PhRunPilotBatch(Table, Keys, Indexes, 16u);
            return S_OK;
        }
        PhPilotMphfIndex32BatchScalar(Table->PilotTable, Keys, 16u, Indexes);
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table)) {
        return E_INVALIDARG;
    }

    TableInfo = Table->Table->TableInfoOnDisk;
    if (ARGUMENT_PRESENT(TableInfo) &&
        TableInfo->OriginalKeySizeInBytes > sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = PhGetOnlineJitInterface(Table, &Jit);
    if (FAILED(Result)) {
        return Result;
    }

    return PhDispatchOnlineJitVectorChunk(Jit, 16, Keys, Indexes);
}

//
// Portable CHM batch indexing uses a 32-key ring for batches of at least
// 64 keys. Prefetch both vertices during warm-up and on each refill, then
// reuse the saved vertices for the loads. V2 includes any Bank 2 offset.
//

#define PH_CHM_PREFETCH_DISTANCE 32u
#define PH_CHM_PREFETCH_MASK (PH_CHM_PREFETCH_DISTANCE - 1u)

FORCEINLINE
BOOLEAN
PhChm01SupportsPrefetchBatch(
    _In_ PPERFECT_HASH_TABLE InnerTable
    )
{
    return (InnerTable != NULL &&
            InnerTable->TableInfoOnDisk != NULL &&
            (InnerTable->AlgorithmId == PerfectHashChm01AlgorithmId ||
             InnerTable->AlgorithmId == PerfectHashChm02AlgorithmId) &&
            InnerTable->MaskFunctionId == PerfectHashAndMaskFunctionId &&
            IsGoodPerfectHashHashFunctionId(InnerTable->HashFunctionId));
}

FORCEINLINE
BOOLEAN
PhChm01PrefetchSecondOnly(
    _In_ PPERFECT_HASH_TABLE Table
    )
{
    ULONGLONG Bytes;

    Bytes = Table->TableInfoOnDisk->AssignedElementSizeInBytes;
    return Table->State.UsingAsymmetricBipartite &&
           Table->Bank1Elements < Table->Bank2Elements &&
           Table->Bank1Elements * Bytes <= (32u << 20) &&
           Table->Bank2Elements * Bytes >= (2u << 20);
}

FORCEINLINE
VOID
PhChm01ComputeVerticesFastInline(
    _In_ uint32_t Key,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashId,
    _In_ BOOLEAN UsingFastRange,
    _In_ BOOLEAN UsingBipartite,
    _In_ uint32_t Seed1,
    _In_ uint32_t Seed2,
    _In_ uint32_t Seed3Byte1,
    _In_ uint32_t Seed3Byte2,
    _In_ uint32_t Seed3Byte3,
    _In_ uint32_t Seed4,
    _In_ uint32_t Seed5,
    _In_ uint32_t HashMask,
    _In_ uint32_t Bank1Elements,
    _Out_ uint32_t *OutV1,
    _Out_ uint32_t *OutV2
    )
{
    uint32_t U1;
    uint32_t U2;

    if (UsingFastRange) {
        switch ((ULONG)HashId) {
            case PerfectHashHashMultiplyShiftRFunctionId:
                U1 = RotateRight32(Key * Seed1, Seed3Byte1);
                U2 = RotateRight32(Key * Seed2, Seed3Byte2);
                break;
            case PerfectHashHashMultiplyShiftRXFunctionId:
                U1 = Key * Seed1;
                U2 = Key * Seed2;
                break;
            case PerfectHashHashMulshrolate2RXFunctionId:
                U1 = RotateRight32(Key * Seed1, Seed3Byte2);
                U2 = RotateRight32(Key * Seed2, Seed3Byte3);
                break;
            case PerfectHashHashXorShiftMultiplyRXFunctionId:
                U1 = (Key ^ (Key >> Seed3Byte2)) * Seed1;
                U2 = (Key ^ (Key >> Seed3Byte3)) * Seed2;
                break;
            case PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId:
                U1 = Key * Seed1;
                U1 = (U1 ^ (U1 >> Seed3Byte2)) * Seed4;
                U2 = Key * Seed2;
                U2 = (U2 ^ (U2 >> Seed3Byte3)) * Seed5;
                break;
            case PerfectHashHashMulshrolate4RXFunctionId:
            default:
                U1 = RotateRight32(Key * Seed1, Seed3Byte2) * Seed4;
                U2 = RotateRight32(Key * Seed2, Seed3Byte3) * Seed5;
                break;
        }
        //
        // In FastRange mode HashMask holds Bank2Elements. V2 is an
        // absolute vertex, including the base of the second bank.
        //

        *OutV1 = PhFastRange32(U1, Bank1Elements);
        *OutV2 = Bank1Elements + PhFastRange32(U2, HashMask);
        return;
    }

    switch ((ULONG)HashId) {
        case PerfectHashHashMultiplyShiftRFunctionId:
            U1 = ((Key * Seed1) >> Seed3Byte1) & HashMask;
            U2 = ((Key * Seed2) >> Seed3Byte2) & HashMask;
            break;
        case PerfectHashHashMultiplyShiftRXFunctionId:
            U1 = (Key * Seed1) >> Seed3Byte1;
            U2 = (Key * Seed2) >> Seed3Byte1;
            break;
        case PerfectHashHashMulshrolate2RXFunctionId:
            U1 = RotateRight32(Key * Seed1, Seed3Byte2) >> Seed3Byte1;
            U2 = RotateRight32(Key * Seed2, Seed3Byte3) >> Seed3Byte1;
            break;
        case PerfectHashHashXorShiftMultiplyRXFunctionId:
            U1 = ((Key ^ (Key >> Seed3Byte2)) * Seed1) >> Seed3Byte1;
            U2 = ((Key ^ (Key >> Seed3Byte3)) * Seed2) >> Seed3Byte1;
            break;
        case PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId:
            U1 = Key * Seed1;
            U1 = ((U1 ^ (U1 >> Seed3Byte2)) * Seed4) >> Seed3Byte1;
            U2 = Key * Seed2;
            U2 = ((U2 ^ (U2 >> Seed3Byte3)) * Seed5) >> Seed3Byte1;
            break;
        case PerfectHashHashMulshrolate4RXFunctionId:
        default:
            U1 = (RotateRight32(Key * Seed1, Seed3Byte2) * Seed4) >> Seed3Byte1;
            U2 = (RotateRight32(Key * Seed2, Seed3Byte3) * Seed5) >> Seed3Byte1;
            break;
    }

    *OutV1 = U1;
    //
    // Keep the bank offset independent of the key so it can be hoisted
    // out of the batch loop.
    //

    *OutV2 = (UsingBipartite ? Bank1Elements : 0u) + U2;
}

FORCEINLINE
HRESULT
PhChm01Index32BatchPrefetchLoop(
    _In_ PPERFECT_HASH_TABLE InnerTable,
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ size_t NumberOfKeys,
    _Out_writes_(NumberOfKeys) uint32_t *Indexes,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashId
    )
{
    PTABLE_INFO_ON_DISK TableInfo = InnerTable->TableInfoOnDisk;
    BOOLEAN UsingFastRange;
    BOOLEAN UsingBipartite;
    BOOLEAN Is16;
    uint32_t Seed1;
    uint32_t Seed2;
    ULONG_BYTES Seed3;
    uint32_t Seed3Byte1;
    uint32_t Seed3Byte2;
    uint32_t Seed3Byte3;
    uint32_t Seed4;
    uint32_t Seed5;
    uint32_t HashMask;
    uint32_t Bank1Elements;
    uint32_t IndexMask;
    uint32_t RingV1[PH_CHM_PREFETCH_DISTANCE];
    uint32_t RingV2[PH_CHM_PREFETCH_DISTANCE];
    size_t MainLimit;
    size_t Index;

    UsingFastRange = (InnerTable->State.UsingFastRange != FALSE);
    UsingBipartite = (InnerTable->State.UsingBipartite != FALSE);
    Seed1 = TableInfo->Seed1;
    Seed2 = TableInfo->Seed2;
    Seed3.AsULong = TableInfo->Seed3;
    Seed3Byte1 = (uint32_t)(Seed3.Byte1 & 31u);
    Seed3Byte2 = (uint32_t)(Seed3.Byte2 & 31u);
    Seed3Byte3 = (uint32_t)(Seed3.Byte3 & 31u);
    Seed4 = TableInfo->Seed4;
    Seed5 = TableInfo->Seed5;
    HashMask = InnerTable->HashMask;
    Bank1Elements = InnerTable->Bank1Elements;
    IndexMask = InnerTable->IndexMask;
    Is16 = (TableInfo->AssignedElementSizeInBytes == sizeof(USHORT));

    if (NumberOfKeys < PH_CHM_PREFETCH_DISTANCE * 2u) {
        if (Is16) {
            const uint16_t *Assigned16 = (const uint16_t *)InnerTable->Assigned16;
            for (Index = 0; Index < NumberOfKeys; Index++) {
                uint32_t V1;
                uint32_t V2;
                PhChm01ComputeVerticesFastInline(Keys[Index],
                                                 HashId,
                                                 UsingFastRange,
                                                 UsingBipartite,
                                                 Seed1,
                                                 Seed2,
                                                 Seed3Byte1,
                                                 Seed3Byte2,
                                                 Seed3Byte3,
                                                 Seed4,
                                                 Seed5,
                                                 HashMask,
                                                 Bank1Elements,
                                                 &V1,
                                                 &V2);
                Indexes[Index] =
                    ((uint32_t)Assigned16[V1] + (uint32_t)Assigned16[V2]) &
                    IndexMask;
            }
        } else {
            const uint32_t *Assigned32 = (const uint32_t *)InnerTable->Assigned;
            for (Index = 0; Index < NumberOfKeys; Index++) {
                uint32_t V1;
                uint32_t V2;
                PhChm01ComputeVerticesFastInline(Keys[Index],
                                                 HashId,
                                                 UsingFastRange,
                                                 UsingBipartite,
                                                 Seed1,
                                                 Seed2,
                                                 Seed3Byte1,
                                                 Seed3Byte2,
                                                 Seed3Byte3,
                                                 Seed4,
                                                 Seed5,
                                                 HashMask,
                                                 Bank1Elements,
                                                 &V1,
                                                 &V2);
                Indexes[Index] = (Assigned32[V1] + Assigned32[V2]) & IndexMask;
            }
        }
        return S_OK;
    }

    MainLimit = NumberOfKeys - PH_CHM_PREFETCH_DISTANCE;

    if (Is16) {
        const uint16_t *Assigned16 = (const uint16_t *)InnerTable->Assigned16;
        for (Index = 0; Index < PH_CHM_PREFETCH_DISTANCE; Index++) {
            uint32_t V1;
            uint32_t V2;
            PhChm01ComputeVerticesFastInline(Keys[Index],
                                             HashId,
                                             UsingFastRange,
                                             UsingBipartite,
                                             Seed1,
                                             Seed2,
                                             Seed3Byte1,
                                             Seed3Byte2,
                                             Seed3Byte3,
                                             Seed4,
                                             Seed5,
                                             HashMask,
                                             Bank1Elements,
                                             &V1,
                                             &V2);
            PH_JIT_PREFETCH_L1(&Assigned16[V2]);
            PH_JIT_PREFETCH_L1(&Assigned16[V1]);
            RingV1[Index] = V1;
            RingV2[Index] = V2;
        }
        for (Index = 0; Index < MainLimit; Index++) {
            uint32_t NextV1;
            uint32_t NextV2;
            size_t Slot;
            uint32_t CurV1;
            uint32_t CurV2;

            PhChm01ComputeVerticesFastInline(
                Keys[Index + PH_CHM_PREFETCH_DISTANCE],
                HashId,
                UsingFastRange,
                UsingBipartite,
                Seed1,
                Seed2,
                Seed3Byte1,
                Seed3Byte2,
                Seed3Byte3,
                Seed4,
                Seed5,
                HashMask,
                Bank1Elements,
                &NextV1,
                &NextV2
            );
            PH_JIT_PREFETCH_L1(&Assigned16[NextV2]);
            PH_JIT_PREFETCH_L1(&Assigned16[NextV1]);

            Slot = Index & PH_CHM_PREFETCH_MASK;
            CurV1 = RingV1[Slot];
            CurV2 = RingV2[Slot];
            RingV1[Slot] = NextV1;
            RingV2[Slot] = NextV2;
            Indexes[Index] =
                ((uint32_t)Assigned16[CurV1] + (uint32_t)Assigned16[CurV2]) &
                IndexMask;
        }
        for (Index = MainLimit; Index < NumberOfKeys; Index++) {
            const size_t Slot = Index & PH_CHM_PREFETCH_MASK;
            Indexes[Index] = ((uint32_t)Assigned16[RingV1[Slot]] +
                              (uint32_t)Assigned16[RingV2[Slot]]) &
                             IndexMask;
        }
    } else {
        const uint32_t *Assigned32 = (const uint32_t *)InnerTable->Assigned;
        for (Index = 0; Index < PH_CHM_PREFETCH_DISTANCE; Index++) {
            uint32_t V1;
            uint32_t V2;
            PhChm01ComputeVerticesFastInline(Keys[Index],
                                             HashId,
                                             UsingFastRange,
                                             UsingBipartite,
                                             Seed1,
                                             Seed2,
                                             Seed3Byte1,
                                             Seed3Byte2,
                                             Seed3Byte3,
                                             Seed4,
                                             Seed5,
                                             HashMask,
                                             Bank1Elements,
                                             &V1,
                                             &V2);
            PH_JIT_PREFETCH_L1(&Assigned32[V2]);
            PH_JIT_PREFETCH_L1(&Assigned32[V1]);
            RingV1[Index] = V1;
            RingV2[Index] = V2;
        }
        for (Index = 0; Index < MainLimit; Index++) {
            uint32_t NextV1;
            uint32_t NextV2;
            size_t Slot;
            uint32_t CurV1;
            uint32_t CurV2;

            PhChm01ComputeVerticesFastInline(
                Keys[Index + PH_CHM_PREFETCH_DISTANCE],
                HashId,
                UsingFastRange,
                UsingBipartite,
                Seed1,
                Seed2,
                Seed3Byte1,
                Seed3Byte2,
                Seed3Byte3,
                Seed4,
                Seed5,
                HashMask,
                Bank1Elements,
                &NextV1,
                &NextV2
            );
            PH_JIT_PREFETCH_L1(&Assigned32[NextV2]);
            PH_JIT_PREFETCH_L1(&Assigned32[NextV1]);

            Slot = Index & PH_CHM_PREFETCH_MASK;
            CurV1 = RingV1[Slot];
            CurV2 = RingV2[Slot];
            RingV1[Slot] = NextV1;
            RingV2[Slot] = NextV2;
            Indexes[Index] = (Assigned32[CurV1] + Assigned32[CurV2]) & IndexMask;
        }
        for (Index = MainLimit; Index < NumberOfKeys; Index++) {
            const size_t Slot = Index & PH_CHM_PREFETCH_MASK;
            Indexes[Index] =
                (Assigned32[RingV1[Slot]] + Assigned32[RingV2[Slot]]) &
                IndexMask;
        }
    }

    return S_OK;
}

static
HRESULT
PhChm01Index32BatchPrefetchInternal(
    _In_ PPERFECT_HASH_TABLE InnerTable,
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ size_t NumberOfKeys,
    _Out_writes_(NumberOfKeys) uint32_t *Indexes
    )
{
    if (!ARGUMENT_PRESENT(InnerTable->TableInfoOnDisk)) {
        return E_INVALIDARG;
    }

    if (!PhChm01SupportsPrefetchBatch(InnerTable)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (NumberOfKeys == 0u) {
        return S_OK;
    }

    //
    // Select the hash once per batch. Passing a constant through the
    // inlined loops keeps the hash switch out of the per-key path.
    //

#define PH_PREFETCH_HASH(Name)                  \
    case PerfectHashHash##Name##FunctionId:     \
        return PhChm01Index32BatchPrefetchLoop( \
            InnerTable,                         \
            Keys,                               \
            NumberOfKeys,                       \
            Indexes,                            \
            PerfectHashHash##Name##FunctionId);

    switch ((ULONG)InnerTable->HashFunctionId) {
        PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(PH_PREFETCH_HASH)
        default:
            return PH_E_NOT_IMPLEMENTED;
    }

#undef PH_PREFETCH_HASH
}

static
int32_t
PhOnlineJitIndex32BatchChmNoPrefetch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ size_t NumberOfKeys,
    _Out_writes_(NumberOfKeys) uint32_t *Indexes
    )
{
    HRESULT Result;
    size_t Offset = 0;
    uint32_t Width;
    PPERFECT_HASH_TABLE InnerTable = Table->Table;
    PPERFECT_HASH_TABLE_JIT_INTERFACE Jit;
    PPERFECT_HASH_TABLE_INDEX ScalarIndex;

    if (InnerTable->Jit &&
        InnerTable->Jit->Flags.Valid &&
        InnerTable->Jit->Flags.Index32BatchCompiled &&
        InnerTable->Jit->Index32BatchFunction != NULL) {
        PPH_ONLINE_JIT_BATCH32_FN BatchFn =
            (PPH_ONLINE_JIT_BATCH32_FN)InnerTable->Jit->Index32BatchFunction;
        BatchFn((const ULONG *)Keys, (PULONG)Indexes, (SIZE_T)NumberOfKeys);
        return S_OK;
    }

    Width = PhEffectiveOnlineJitVectorWidth(Table);
    if ((Width == 16 || Width == 8 || Width == 4 || Width == 2) &&
        NumberOfKeys >= (size_t)Width &&
        SUCCEEDED(PhGetOnlineJitInterface(Table, &Jit))) {

        //
        // The interface batch loop only dispatches widths 4, 8 and 16.
        // Send pairs to Index32x2 below before handling an odd tail.
        //

        if (Width != 2 && Jit->Vtbl->Index32Batch &&
            SUCCEEDED(Jit->Vtbl->Index32Batch(Jit,
                                              (const ULONG *)Keys,
                                              (PULONG)Indexes,
                                              (SIZE_T)NumberOfKeys))) {
            return S_OK;
        }

        while ((NumberOfKeys - Offset) >= (size_t)Width) {
            Result = PhDispatchOnlineJitVectorChunk(Jit,
                                                    Width,
                                                    Keys + Offset,
                                                    Indexes + Offset);
            if (FAILED(Result)) {
                if (Result == PH_E_NOT_IMPLEMENTED) {
                    break;
                }
                return Result;
            }
            Offset += (size_t)Width;
        }
    }

    ScalarIndex = InnerTable->Vtbl->Index;
    for (; Offset < NumberOfKeys; Offset++) {
        Result = ScalarIndex(InnerTable,
                             (ULONG)Keys[Offset],
                             (PULONG)&Indexes[Offset]);
        if (FAILED(Result)) {
            return Result;
        }
    }

    return S_OK;
}

static
int32_t
PhOnlineJitIndex64BatchChmNoPrefetch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_reads_(NumberOfKeys) const uint64_t *Keys,
    _In_ size_t NumberOfKeys,
    _Out_writes_(NumberOfKeys) uint32_t *Indexes
    )
{
    HRESULT Result;
    size_t Offset = 0;
    uint32_t Width;
    ULONGLONG DownsizeBitmap;
    uint32_t DownsizedChunk[64];
    size_t Chunk;
    size_t ChunkOffset;
    PPERFECT_HASH_TABLE InnerTable = Table->Table;
    PPERFECT_HASH_TABLE_JIT_INTERFACE Jit;
    PPERFECT_HASH_TABLE_INDEX ScalarIndex;

    DownsizeBitmap = InnerTable->DownsizeBitmap;

    if (InnerTable->Jit &&
        InnerTable->Jit->Flags.Valid &&
        InnerTable->Jit->Flags.Index32BatchCompiled &&
        InnerTable->Jit->Index32BatchFunction != NULL) {
        PPH_ONLINE_JIT_BATCH32_FN BatchFn =
            (PPH_ONLINE_JIT_BATCH32_FN)InnerTable->Jit->Index32BatchFunction;
        while (Offset < NumberOfKeys) {
            Chunk = ((NumberOfKeys - Offset) > 64) ? 64 : (NumberOfKeys - Offset);
            PhDownsizeKeys64To32(InnerTable->Rtl,
                                 Keys + Offset,
                                 Chunk,
                                 (uint64_t)DownsizeBitmap,
                                 DownsizedChunk);
            BatchFn((const ULONG *)DownsizedChunk,
                    (PULONG)(Indexes + Offset),
                    (SIZE_T)Chunk);
            Offset += Chunk;
        }
        return S_OK;
    }
    Width = PhEffectiveOnlineJitVectorWidth(Table);
    if ((Width == 16 || Width == 8 || Width == 4 || Width == 2) &&
        NumberOfKeys >= (size_t)Width &&
        SUCCEEDED(PhGetOnlineJitInterface(Table, &Jit))) {

        while ((NumberOfKeys - Offset) >= (size_t)Width) {
            Chunk = (NumberOfKeys - Offset) > 64u ? 64u : (NumberOfKeys - Offset);
            Chunk -= (Chunk % (size_t)Width);
            if (Chunk == 0u) {
                goto ScalarFallback;
            }
            PhDownsizeKeys64To32(InnerTable->Rtl,
                                 Keys + Offset,
                                 Chunk,
                                 (uint64_t)DownsizeBitmap,
                                 DownsizedChunk);

            for (ChunkOffset = 0;
                 ChunkOffset < Chunk;
                 ChunkOffset += (size_t)Width) {
                Result = PhDispatchOnlineJitVectorChunk(
                    Jit,
                    Width,
                    DownsizedChunk + ChunkOffset,
                    Indexes + Offset + ChunkOffset
                );
                if (FAILED(Result)) {
                    if (Result == PH_E_NOT_IMPLEMENTED) {
                        Offset += ChunkOffset;
                        goto ScalarFallback;
                    }
                    return Result;
                }
            }
            Offset += Chunk;
        }
    }

ScalarFallback:
    ScalarIndex = InnerTable->Vtbl->Index;
    while (Offset < NumberOfKeys) {
        Chunk = ((NumberOfKeys - Offset) > 64u) ? 64u : (NumberOfKeys - Offset);
        PhDownsizeKeys64To32(InnerTable->Rtl,
                             Keys + Offset,
                             Chunk,
                             (uint64_t)DownsizeBitmap,
                             DownsizedChunk);
        for (ChunkOffset = 0; ChunkOffset < Chunk; ChunkOffset++) {
            Result = ScalarIndex(InnerTable,
                                 (ULONG)DownsizedChunk[ChunkOffset],
                                 (PULONG)&Indexes[Offset + ChunkOffset]);
            if (FAILED(Result)) {
                return Result;
            }
        }
        Offset += Chunk;
    }

    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32BatchPrefetch(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    )
{
    PTABLE_INFO_ON_DISK TableInfo;

    if (!ARGUMENT_PRESENT(Table)) {
        return E_INVALIDARG;
    }

    if (NumberOfKeys > 0 &&
        (!ARGUMENT_PRESENT(Keys) || !ARGUMENT_PRESENT(Indexes))) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        if (Table->PilotTable->KeySizeInBytes != sizeof(uint32_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (NumberOfKeys == 0u) {
            return S_OK;
        }
        if (PhUseNativePilotBatch(Table, NumberOfKeys, TRUE)) {
            PhRunPilotBatch(Table, Keys, Indexes, NumberOfKeys);
            return S_OK;
        }
        PhPilotMphfIndex32BatchPrefetch(Table->PilotTable,
                                        Keys,
                                        NumberOfKeys,
                                        Indexes);
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table)) {
        return E_INVALIDARG;
    }

    TableInfo = Table->Table->TableInfoOnDisk;
    if (ARGUMENT_PRESENT(TableInfo) &&
        TableInfo->OriginalKeySizeInBytes > sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (NumberOfKeys == 0u) {
        return S_OK;
    }

    if (!PhChm01SupportsPrefetchBatch(Table->Table)) {
        return PhOnlineJitIndex32BatchChmNoPrefetch(Table,
                                                    Keys,
                                                    NumberOfKeys,
                                                    Indexes);
    }

    return PhChm01Index32BatchPrefetchInternal(Table->Table,
                                               Keys,
                                               NumberOfKeys,
                                               Indexes);
}

//
// Keep the default ring local to its existing loop. Sharing caller-owned
// rings between the two paths changes register allocation there. Streaming
// is opt-in and is only valid for asymmetric FastRange CHM tables.
//

#define PH_CHM_STREAM_DISTANCE 64u
#define PH_CHM_STREAM_MASK (PH_CHM_STREAM_DISTANCE - 1u)

FORCEINLINE
HRESULT
PhChm01Index32BatchStreamLoop(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ size_t NumberOfKeys,
    _Out_writes_(NumberOfKeys) uint32_t *Indexes,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashId,
    _In_ BOOLEAN Is16
    )
{
    PTABLE_INFO_ON_DISK Info = Table->TableInfoOnDisk;
    const uint16_t *Assigned16 = (const uint16_t *)Table->Assigned16;
    const uint32_t *Assigned32 = (const uint32_t *)Table->Assigned;
    const uint32_t IndexMask = Table->IndexMask;
    const uint32_t Bank1Elements = Table->Bank1Elements;
    const uint32_t Bank2Elements = Table->Bank2Elements;
    const uint32_t Seed1 = Info->Seed1;
    const uint32_t Seed2 = Info->Seed2;
    const uint32_t Seed4 = Info->Seed4;
    const uint32_t Seed5 = Info->Seed5;
    const size_t MainLimit = NumberOfKeys - PH_CHM_STREAM_DISTANCE;
    ULONG_BYTES Seed3;
    uint32_t RingV1[PH_CHM_STREAM_DISTANCE];
    uint32_t RingV2[PH_CHM_STREAM_DISTANCE];
    size_t Index;

    Seed3.AsULong = Info->Seed3;

    //
    // Each ring slot saves both vertices. V2 includes the Bank 1 offset.
    //

    for (Index = 0; Index < PH_CHM_STREAM_DISTANCE; Index++) {
        uint32_t V1;
        uint32_t V2;

        PhChm01ComputeVerticesFastInline(
            Keys[Index], HashId, TRUE, TRUE, Seed1, Seed2,
            Seed3.Byte1 & 31u, Seed3.Byte2 & 31u, Seed3.Byte3 & 31u,
            Seed4, Seed5, Bank2Elements, Bank1Elements, &V1, &V2
        );
        if (Is16) {
            PH_JIT_PREFETCH_L1(&Assigned16[V2]);
        } else {
            PH_JIT_PREFETCH_L1(&Assigned32[V2]);
        }
        RingV1[Index] = V1;
        RingV2[Index] = V2;
    }

    for (Index = 0; Index < MainLimit; Index++) {
        const size_t Slot = Index & PH_CHM_STREAM_MASK;
        const uint32_t CurV1 = RingV1[Slot];
        const uint32_t CurV2 = RingV2[Slot];
        uint32_t V1;
        uint32_t V2;

        PhChm01ComputeVerticesFastInline(
            Keys[Index + PH_CHM_STREAM_DISTANCE], HashId, TRUE, TRUE,
            Seed1, Seed2, Seed3.Byte1 & 31u, Seed3.Byte2 & 31u,
            Seed3.Byte3 & 31u, Seed4, Seed5, Bank2Elements, Bank1Elements,
            &V1, &V2
        );
        if (Is16) {
            PH_JIT_PREFETCH_L1(&Assigned16[V2]);
        } else {
            PH_JIT_PREFETCH_L1(&Assigned32[V2]);
        }
        RingV1[Slot] = V1;
        RingV2[Slot] = V2;
        Indexes[Index] = (Is16 ? (uint32_t)Assigned16[CurV1] +
                                  Assigned16[CurV2] :
                                  Assigned32[CurV1] + Assigned32[CurV2]) &
                         IndexMask;
    }

    for (Index = MainLimit; Index < NumberOfKeys; Index++) {
        const size_t Slot = Index & PH_CHM_STREAM_MASK;
        const uint32_t V1 = RingV1[Slot];
        const uint32_t V2 = RingV2[Slot];

        Indexes[Index] = (Is16 ? (uint32_t)Assigned16[V1] +
                                  Assigned16[V2] :
                                  Assigned32[V1] + Assigned32[V2]) &
                         IndexMask;
    }

    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32BatchStreaming(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    )
{
    PPERFECT_HASH_TABLE InnerTable;
    BOOLEAN Is16;

    //
    // Masking requires a power of two. The short path must fit
    // entirely within the default loop's direct-load range.
    //

    C_ASSERT((PH_CHM_STREAM_DISTANCE & PH_CHM_STREAM_MASK) == 0u);
    C_ASSERT(PH_CHM_STREAM_DISTANCE <= PH_CHM_PREFETCH_DISTANCE * 2u);

    if (!Table || (NumberOfKeys && (!Keys || !Indexes))) {
        return E_INVALIDARG;
    }

    InnerTable = Table->Table;
    if (Table->PilotTable || Table->Count128 ||
        !PhChm01SupportsPrefetchBatch(InnerTable) ||
        !InnerTable->State.UsingFastRange ||
        !InnerTable->State.UsingAsymmetricBipartite ||
        InnerTable->TableInfoOnDisk->OriginalKeySizeInBytes !=
            sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (NumberOfKeys < PH_CHM_STREAM_DISTANCE) {
        return PhChm01Index32BatchPrefetchInternal(InnerTable,
                                                   Keys,
                                                   NumberOfKeys,
                                                   Indexes);
    }

    //
    // Specialize both the hash and assigned width outside the hot loop.
    //

    Is16 = (InnerTable->TableInfoOnDisk->AssignedElementSizeInBytes ==
            sizeof(USHORT));

#define PH_STREAM_HASH(Name)                              \
    case PerfectHashHash##Name##FunctionId:               \
        if (Is16) {                                       \
            return PhChm01Index32BatchStreamLoop(         \
                InnerTable, Keys, NumberOfKeys, Indexes,  \
                PerfectHashHash##Name##FunctionId, TRUE); \
        }                                                 \
        return PhChm01Index32BatchStreamLoop(             \
            InnerTable, Keys, NumberOfKeys, Indexes,      \
            PerfectHashHash##Name##FunctionId, FALSE);

    switch ((ULONG)InnerTable->HashFunctionId) {
        PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(PH_STREAM_HASH)
        default:
            return PH_E_NOT_IMPLEMENTED;
    }

#undef PH_STREAM_HASH
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex64BatchPrefetch(
    PH_ONLINE_JIT_TABLE *Table,
    const uint64_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    )
{
    size_t Offset = 0;
    uint32_t DownsizedChunk[256];
    PPERFECT_HASH_TABLE InnerTable;
    PTABLE_INFO_ON_DISK TableInfo;
    ULONGLONG DownsizeBitmap;

    if (!ARGUMENT_PRESENT(Table)) {
        return E_INVALIDARG;
    }

    if (NumberOfKeys > 0 &&
        (!ARGUMENT_PRESENT(Keys) || !ARGUMENT_PRESENT(Indexes))) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        if (Table->PilotTable->KeySizeInBytes != sizeof(uint64_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (NumberOfKeys == 0u) {
            return S_OK;
        }
        if (PhUseNativePilotBatch(Table, NumberOfKeys, TRUE)) {
            PhRunPilotBatch(Table, Keys, Indexes, NumberOfKeys);
            return S_OK;
        }
        PhPilotMphfIndex64BatchPrefetch(Table->PilotTable,
                                        Keys,
                                        NumberOfKeys,
                                        Indexes);
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table) ||
        !ARGUMENT_PRESENT(Table->Table->TableInfoOnDisk)) {
        return E_INVALIDARG;
    }

    InnerTable = Table->Table;
    TableInfo = InnerTable->TableInfoOnDisk;
    if (TableInfo->OriginalKeySizeInBytes <= sizeof(uint32_t) ||
        TableInfo->KeySizeInBytes > sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (NumberOfKeys == 0u) {
        return S_OK;
    }

    if (!PhChm01SupportsPrefetchBatch(InnerTable)) {
        return PhOnlineJitIndex64BatchChmNoPrefetch(Table,
                                                    Keys,
                                                    NumberOfKeys,
                                                    Indexes);
    }

    DownsizeBitmap = InnerTable->DownsizeBitmap;

    while (Offset < NumberOfKeys) {
        HRESULT Hr;
        const size_t Chunk =
            (NumberOfKeys - Offset > 256u) ? 256u : (NumberOfKeys - Offset);

        PhDownsizeKeys64To32(InnerTable->Rtl,
                             Keys + Offset,
                             Chunk,
                             (uint64_t)DownsizeBitmap,
                             DownsizedChunk);
        Hr = PhChm01Index32BatchPrefetchInternal(InnerTable,
                                                 DownsizedChunk,
                                                 Chunk,
                                                 Indexes + Offset);
        if (FAILED(Hr)) {
            return Hr;
        }
        Offset += Chunk;
    }

    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex32Batch(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    )
{
    PPERFECT_HASH_TABLE InnerTable;
    PTABLE_INFO_ON_DISK TableInfo;

    if (!ARGUMENT_PRESENT(Table)) {
        return E_INVALIDARG;
    }

    if (NumberOfKeys > 0 &&
        (!ARGUMENT_PRESENT(Keys) || !ARGUMENT_PRESENT(Indexes))) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        const PH_PILOT_MPHF_TABLE *Pilot = Table->PilotTable;
        BOOLEAN Prefetch;

        if (Pilot->KeySizeInBytes != sizeof(uint32_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (NumberOfKeys == 0u) {
            return S_OK;
        }
        Prefetch = Table->UsePrefetchBatch || PhPilotLargeFootprint(Pilot);
        if (PhUseNativePilotBatch(Table, NumberOfKeys, Prefetch)) {
            PhRunPilotBatch(Table, Keys, Indexes, NumberOfKeys);
            return S_OK;
        }
        if (Prefetch && NumberOfKeys >= PH_PILOT_MIN_PREFETCH_COUNT) {
            PhPilotMphfIndex32BatchPrefetch(Pilot, Keys, NumberOfKeys, Indexes);
        } else {
            PhPilotMphfIndex32BatchScalar(Pilot, Keys, NumberOfKeys, Indexes);
        }
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table)) {
        return E_INVALIDARG;
    }

    InnerTable = Table->Table;
    TableInfo = InnerTable->TableInfoOnDisk;
    if (ARGUMENT_PRESENT(TableInfo) &&
        TableInfo->OriginalKeySizeInBytes > sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (NumberOfKeys == 0) {
        return S_OK;
    }

    if (Table->UsePrefetchBatch && PhChm01SupportsPrefetchBatch(InnerTable)) {
        return PhChm01Index32BatchPrefetchInternal(InnerTable,
                                                   Keys,
                                                   NumberOfKeys,
                                                   Indexes);
    }

    return PhOnlineJitIndex32BatchChmNoPrefetch(Table,
                                                Keys,
                                                NumberOfKeys,
                                                Indexes);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitIndex64Batch(
    PH_ONLINE_JIT_TABLE *Table,
    const uint64_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    )
{
    return PhIndex64BatchInternal(Table, Keys, NumberOfKeys, Indexes);
}

_Use_decl_annotations_
int32_t
PhIndex64BatchInternal(
    PH_ONLINE_JIT_TABLE *Table,
    const uint64_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    )
{
    PPERFECT_HASH_TABLE InnerTable;
    PTABLE_INFO_ON_DISK TableInfo;

    if (!ARGUMENT_PRESENT(Table)) {
        return E_INVALIDARG;
    }

    if (NumberOfKeys > 0 &&
        (!ARGUMENT_PRESENT(Keys) || !ARGUMENT_PRESENT(Indexes))) {
        return E_INVALIDARG;
    }

    if (Table->PilotTable != NULL) {
        const PH_PILOT_MPHF_TABLE *Pilot = Table->PilotTable;
        BOOLEAN Prefetch;

        if (Pilot->KeySizeInBytes != sizeof(uint64_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        if (NumberOfKeys == 0u) {
            return S_OK;
        }
        Prefetch = Table->UsePrefetchBatch || PhPilotLargeFootprint(Pilot);
        if (PhUseNativePilotBatch(Table, NumberOfKeys, Prefetch)) {
            PhRunPilotBatch(Table, Keys, Indexes, NumberOfKeys);
            return S_OK;
        }
        if (Prefetch && NumberOfKeys >= PH_PILOT_MIN_PREFETCH_COUNT) {
            PhPilotMphfIndex64BatchPrefetch(Pilot, Keys, NumberOfKeys, Indexes);
        } else {
            PhPilotMphfIndex64BatchScalar(Pilot, Keys, NumberOfKeys, Indexes);
        }
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Table) ||
        !ARGUMENT_PRESENT(Table->Table->TableInfoOnDisk)) {
        return E_INVALIDARG;
    }

    InnerTable = Table->Table;
    TableInfo = InnerTable->TableInfoOnDisk;
    if (TableInfo->OriginalKeySizeInBytes <= sizeof(uint32_t) ||
        TableInfo->KeySizeInBytes > sizeof(uint32_t)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (NumberOfKeys == 0) {
        return S_OK;
    }

    if (Table->UsePrefetchBatch && PhChm01SupportsPrefetchBatch(InnerTable)) {
        return PhOnlineJitIndex64BatchPrefetch(Table, Keys, NumberOfKeys, Indexes);
    }

    return PhOnlineJitIndex64BatchChmNoPrefetch(Table,
                                                Keys,
                                                NumberOfKeys,
                                                Indexes);
}

//
// The checked pipeline rotates blocks of independent queries. Issue the next
// block before consuming the previous one's hints. Only four counts need
// initialization. A zero count also represents a bubble during fill/drain.
//

#define PH_LOOKUP_BLOCK_SIZE 32u

C_ASSERT(PH_LOOKUP_BLOCK_SIZE == 32);

typedef struct _PH_LOOKUP_BLOCK {
    SIZE_T Offset;
    SIZE_T Count;
    union {
        PH_PILOT_RING_ENTRY Pilot[PH_LOOKUP_BLOCK_SIZE];
        struct {
            uint32_t First[PH_LOOKUP_BLOCK_SIZE];
            uint32_t Second[PH_LOOKUP_BLOCK_SIZE];
        } Chm;
    } Pending;
    uint32_t Slots[PH_LOOKUP_BLOCK_SIZE];
    uint32_t Selection;
    uint32_t Reserved;
} PH_LOOKUP_BLOCK, *PPH_LOOKUP_BLOCK;

static
VOID
PhLocateChmBlock(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ const VOID *Keys,
    _In_ BOOLEAN Wide,
    _Inout_ PPH_LOOKUP_BLOCK Block
    )
{
    PTABLE_INFO_ON_DISK Info;
    ULONG_BYTES Seed3;
    const uint32_t *Input;
    BOOLEAN SecondOnly;
    uint32_t Narrow[PH_LOOKUP_BLOCK_SIZE];
    SIZE_T Index;

    Info = Table->TableInfoOnDisk;
    SecondOnly = PhChm01PrefetchSecondOnly(Table);
    Seed3.AsULong = Info->Seed3;
    if (Wide) {
        PhDownsizeKeys64To32(Table->Rtl,
                             Keys,
                             Block->Count,
                             Table->DownsizeBitmap,
                             Narrow);
        Input = Narrow;
    } else {
        Input = Keys;
    }

    for (Index = 0; Index < Block->Count; Index++) {
        uint32_t First;
        uint32_t Second;

        PhChm01ComputeVerticesFastInline(Input[Index],
                                         Table->HashFunctionId,
                                         Table->State.UsingFastRange != FALSE,
                                         Table->State.UsingBipartite != FALSE,
                                         Info->Seed1,
                                         Info->Seed2,
                                         Seed3.Byte1 & 31u,
                                         Seed3.Byte2 & 31u,
                                         Seed3.Byte3 & 31u,
                                         Info->Seed4,
                                         Info->Seed5,
                                         Table->HashMask,
                                         Table->Bank1Elements,
                                         &First,
                                         &Second);
        Block->Pending.Chm.First[Index] = First;
        Block->Pending.Chm.Second[Index] = Second;
        if (Info->AssignedElementSizeInBytes == sizeof(USHORT)) {
            PH_JIT_PREFETCH_L1(&Table->Assigned16[Second]);
            if (!SecondOnly) {
                PH_JIT_PREFETCH_L1(&Table->Assigned16[First]);
            }
        } else {
            PH_JIT_PREFETCH_L1(&Table->Assigned[Second]);
            if (!SecondOnly) {
                PH_JIT_PREFETCH_L1(&Table->Assigned[First]);
            }
        }
    }
}

static
VOID
PhResolveChmBlock(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PPH_LOOKUP_BLOCK Block
    )
{
    BOOLEAN Is16;
    SIZE_T Index;

    Is16 = Table->TableInfoOnDisk->AssignedElementSizeInBytes == sizeof(USHORT);
    for (Index = 0; Index < Block->Count; Index++) {
        uint32_t First;
        uint32_t Second;
        uint32_t Sum;

        First = Block->Pending.Chm.First[Index];
        Second = Block->Pending.Chm.Second[Index];
        if (Is16) {
            Sum = (uint32_t)Table->Assigned16[First] +
                  (uint32_t)Table->Assigned16[Second];
        } else {
            Sum = Table->Assigned[First] + Table->Assigned[Second];
        }
        Block->Slots[Index] = Sum & Table->IndexMask;
    }
}

FORCEINLINE
uint64_t
PhLookupKey(
    _In_ const VOID *Keys,
    _In_ SIZE_T Index,
    _In_ BOOLEAN Wide
    )
{
    return Wide ? ((const uint64_t *)Keys)[Index] :
                  ((const uint32_t *)Keys)[Index];
}

//
// For small tagged tables, even 16-byte records plus tags occupy at
// most 272 KiB. Skip the extra passes over slots for these arrays.
//

#define PH_LOOKUP_SMALL_TAGGED_SLOTS (16u * 1024u)

//
// Ashton Six, "A Hash Table for Data-Intensive Work" (IkeaHT, Consurgent,
// December 2026), describes the cost of unpredictable mixed hits and misses.
// https://consurgent.net/blog/2026-12-31-a-hash-table-for-data-intensive-work/
//
// Apply Kenneth A. Ross's selection technique (Selection Conditions in Main
// Memory, 2004). A 32-probe window fits its selection vector in one word.
// Set one bit per candidate without branching on the range or tag test.
// For a mixed block, preset the disjoint output to misses and visit only
// set bits in probe order. Full blocks can use sequential probes directly.
// A matching tag still requires a full key comparison.
//

FORCEINLINE
VOID
PhPrefetchLookupTags(
    _In_ const PH_ONLINE_JIT_VERIFY *Verify,
    _In_reads_(Count) const uint32_t *Slots,
    _In_ SIZE_T Count
    )
{
    SIZE_T Index;

    if (Verify->NumberOfSlots <= PH_LOOKUP_SMALL_TAGGED_SLOTS) {
        return;
    }

    for (Index = 0; Index < Count; Index++) {
        uint32_t Slot = Slots[Index];
        uint32_t SafeSlot = Slot < Verify->NumberOfSlots ? Slot : 0;

        PH_JIT_PREFETCH_L1(&Verify->Tags[SafeSlot]);
    }
}

//
// Warm and retire only see nonempty blocks. Shift by 0..31, including
// a zero shift for a full block. CompactPilot always remaps into range,
// so its untagged windows need no selection pass.
//

FORCEINLINE
uint32_t
PhAllLookupSlots(
    _In_ SIZE_T Count
    )
{
    return UINT32_MAX >> (PH_LOOKUP_BLOCK_SIZE - Count);
}

static
uint32_t
PhWarmLookupSlots(
    _In_ const PH_ONLINE_JIT_VERIFY *Verify,
    _In_ const VOID *Keys,
    _In_ BOOLEAN Wide,
    _In_ BOOLEAN Pilot,
    _In_ SIZE_T Count,
    _In_reads_(Count) const uint32_t *Slots
    )
{
    SIZE_T Index;
    SIZE_T Stride;
    uint32_t All;
    uint32_t Mask;
    uint32_t Pending;
    const BYTE *Base;

    All = PhAllLookupSlots(Count);
    Mask = 0;
    if (Verify->Tags && Pilot) {
        //
        // The same remap guarantee that lets us skip selection without
        // tags also makes every tag index valid here.
        //

        for (Index = 0; Index < Count; Index++) {
            uint32_t Slot = Slots[Index];
            uint64_t Key = PhLookupKey(Keys, Index, Wide);
            uint32_t Keep = Verify->Tags[Slot] == PH_ONLINE_JIT_TAG8(Key);

            Mask |= Keep << Index;
        }
    } else if (Verify->Tags) {
        for (Index = 0; Index < Count; Index++) {
            uint32_t Slot = Slots[Index];
            uint32_t Keep = Slot < Verify->NumberOfSlots;
            uint32_t SafeSlot = Slot & (0u - Keep);
            uint64_t Key = PhLookupKey(Keys, Index, Wide);

#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
            //
            // GCC 13.3 targeting Neoverse can drop even the arithmetic
            // clamp when Keep also masks the result. Make the clamped
            // index opaque before the load. This emits no instruction.
            //

            __asm__("" : "+r"(SafeSlot));
#endif
            Keep &= (uint32_t)(Verify->Tags[SafeSlot] ==
                               PH_ONLINE_JIT_TAG8(Key));
            Mask |= Keep << Index;
        }
    } else if (Pilot) {
        Mask = All;
    } else {
        for (Index = 0; Index < Count; Index++) {
            Mask |= (uint32_t)(Slots[Index] < Verify->NumberOfSlots) << Index;
        }
    }

    if (Verify->Tags &&
        Verify->NumberOfSlots <= PH_LOOKUP_SMALL_TAGGED_SLOTS) {
        return Mask;
    }

    if (Verify->Entries) {
        Base = Verify->Entries;
        Stride = Wide ? sizeof(PH_ONLINE_JIT_ENTRY64) :
                        sizeof(PH_ONLINE_JIT_ENTRY32);
    } else {
        Base = Verify->Keys;
        Stride = Wide ? sizeof(uint64_t) : sizeof(uint32_t);
    }

    if (Mask == All) {
        for (Index = 0; Index < Count; Index++) {
            PH_JIT_PREFETCH_L1(Base + Stride * Slots[Index]);
        }
        if (Verify->Rows) {
            for (Index = 0; Index < Count; Index++) {
                PH_JIT_PREFETCH_L1(&Verify->Rows[Slots[Index]]);
            }
        }
    } else if (Verify->Rows) {
        for (Pending = Mask; Pending; Pending &= Pending - 1u) {
            uint32_t Slot = Slots[PhTrailingZeros32NonZero(Pending)];

            PH_JIT_PREFETCH_L1(Base + Stride * Slot);
            PH_JIT_PREFETCH_L1(&Verify->Rows[Slot]);
        }
    } else {
        for (Pending = Mask; Pending; Pending &= Pending - 1u) {
            uint32_t Slot = Slots[PhTrailingZeros32NonZero(Pending)];

            PH_JIT_PREFETCH_L1(Base + Stride * Slot);
        }
    }
    return Mask;
}

FORCEINLINE
uint32_t
PhVerifyLookupSlot(
    _In_ const PH_ONLINE_JIT_VERIFY *Verify,
    _In_ BOOLEAN Wide,
    _In_ uint32_t Slot,
    _In_ uint64_t Key
    )
{
    uint32_t Row;
    uint64_t Stored;

    if (!Verify->Entries) {
        Stored = PhLookupKey(Verify->Keys, Slot, Wide);
        Row = Verify->Rows ? Verify->Rows[Slot] : Slot;
    } else if (Wide) {
        const PH_ONLINE_JIT_ENTRY64 *Entries = Verify->Entries;

        Stored = Entries[Slot].Key;
        Row = Entries[Slot].Row;
    } else {
        const PH_ONLINE_JIT_ENTRY32 *Entries = Verify->Entries;

        Stored = Entries[Slot].Key;
        Row = Entries[Slot].Row;
    }
    return Row | (0u - (uint32_t)(Stored != Key));
}

static
VOID
PhRetireLookupSlots(
    _In_ const PH_ONLINE_JIT_VERIFY *Verify,
    _In_ const VOID *Keys,
    _In_ BOOLEAN Wide,
    _In_ SIZE_T Count,
    _In_reads_(Count) const uint32_t *Slots,
    _In_ uint32_t Mask,
    _Out_writes_(Count) uint32_t *Rows
    )
{
    SIZE_T Index;

    if (Mask == PhAllLookupSlots(Count)) {
        for (Index = 0; Index < Count; Index++) {
            uint64_t Key = PhLookupKey(Keys, Index, Wide);

            Rows[Index] = PhVerifyLookupSlot(Verify, Wide, Slots[Index], Key);
        }
    } else {
        memset(Rows, 0xff, Count * sizeof(*Rows));
        while (Mask) {
            uint32_t Probe = PhTrailingZeros32NonZero(Mask);
            uint64_t Key = PhLookupKey(Keys, Probe, Wide);

            Mask &= Mask - 1u;
            Rows[Probe] = PhVerifyLookupSlot(Verify, Wide, Slots[Probe], Key);
        }
    }
}

//
// Prime the first window, then drain the last one separately to avoid a
// lookahead check per key. Keep each record stride constant in the loop.
//

static
VOID
PhVerifyPackedPilot(
    _In_ const VOID *Keys,
    _In_ BOOLEAN Wide,
    _In_ const VOID *Entries,
    _In_reads_(Count) const uint32_t *Slots,
    _In_ SIZE_T Count,
    _Out_writes_(Count) uint32_t *Rows
    )
{
    SIZE_T Index;

    if (Wide) {
        const PH_ONLINE_JIT_ENTRY64 *Packed = Entries;
        const uint64_t *Probes = Keys;

        for (Index = 0; Index < min(Count, PH_LOOKUP_BLOCK_SIZE); Index++) {
            PH_JIT_PREFETCH_L1(&Packed[Slots[Index]]);
        }
        for (Index = 0; Index + PH_LOOKUP_BLOCK_SIZE < Count; Index++) {
            const PH_ONLINE_JIT_ENTRY64 *Entry;
            uint32_t Different;

            PH_JIT_PREFETCH_L1(&Packed[Slots[Index + PH_LOOKUP_BLOCK_SIZE]]);
            Entry = &Packed[Slots[Index]];
            Different = (uint32_t)(Entry->Key != Probes[Index]);
            Rows[Index] = Entry->Row | (0u - Different);
        }
        for (; Index < Count; Index++) {
            const PH_ONLINE_JIT_ENTRY64 *Entry = &Packed[Slots[Index]];
            uint32_t Different = (uint32_t)(Entry->Key != Probes[Index]);

            Rows[Index] = Entry->Row | (0u - Different);
        }
    } else {
        const PH_ONLINE_JIT_ENTRY32 *Packed = Entries;
        const uint32_t *Probes = Keys;

        for (Index = 0; Index < min(Count, PH_LOOKUP_BLOCK_SIZE); Index++) {
            PH_JIT_PREFETCH_L1(&Packed[Slots[Index]]);
        }
        for (Index = 0; Index + PH_LOOKUP_BLOCK_SIZE < Count; Index++) {
            const PH_ONLINE_JIT_ENTRY32 *Entry;
            uint32_t Different;

            PH_JIT_PREFETCH_L1(&Packed[Slots[Index + PH_LOOKUP_BLOCK_SIZE]]);
            Entry = &Packed[Slots[Index]];
            Different = (uint32_t)(Entry->Key != Probes[Index]);
            Rows[Index] = Entry->Row | (0u - Different);
        }
        for (; Index < Count; Index++) {
            const PH_ONLINE_JIT_ENTRY32 *Entry = &Packed[Slots[Index]];
            uint32_t Different = (uint32_t)(Entry->Key != Probes[Index]);

            Rows[Index] = Entry->Row | (0u - Different);
        }
    }
}

//
// The same one-window lookahead works for separate keys and optional
// rows. The choice of arrays is constant throughout the chunk.
//

static
VOID
PhVerifyPilotKeys(
    _In_ const VOID *Keys,
    _In_ BOOLEAN Wide,
    _In_ const VOID *Ordered,
    _In_opt_ const uint32_t *SlotRows,
    _In_reads_(Count) const uint32_t *Slots,
    _In_ SIZE_T Count,
    _Out_writes_(Count) uint32_t *Rows
    )
{
    SIZE_T Index;
    SIZE_T Width;
    const BYTE *Base;

    Base = Ordered;
    Width = Wide ? sizeof(uint64_t) : sizeof(uint32_t);
    for (Index = 0; Index < min(Count, PH_LOOKUP_BLOCK_SIZE); Index++) {
        PH_JIT_PREFETCH_L1(Base + Width * Slots[Index]);
        if (SlotRows) {
            PH_JIT_PREFETCH_L1(&SlotRows[Slots[Index]]);
        }
    }
    for (Index = 0; Index + PH_LOOKUP_BLOCK_SIZE < Count; Index++) {
        uint32_t Ahead = Slots[Index + PH_LOOKUP_BLOCK_SIZE];
        uint32_t Slot = Slots[Index];
        uint32_t Row;
        uint64_t Key;
        uint64_t Stored;

        PH_JIT_PREFETCH_L1(Base + Width * Ahead);
        if (SlotRows) {
            PH_JIT_PREFETCH_L1(&SlotRows[Ahead]);
        }
        Key = PhLookupKey(Keys, Index, Wide);
        Stored = PhLookupKey(Ordered, Slot, Wide);
        Row = SlotRows ? SlotRows[Slot] : Slot;
        Rows[Index] = Row | (0u - (uint32_t)(Stored != Key));
    }
    for (; Index < Count; Index++) {
        uint32_t Slot = Slots[Index];
        uint64_t Key = PhLookupKey(Keys, Index, Wide);
        uint64_t Stored = PhLookupKey(Ordered, Slot, Wide);
        uint32_t Row = SlotRows ? SlotRows[Slot] : Slot;

        Rows[Index] = Row | (0u - (uint32_t)(Stored != Key));
    }
}

//
// Keep the native producer's batch schedule. Each chunk starts with two
// windows of tags and one window of verifier records in flight. Save the
// next selection before retiring the current window.
//

static
HRESULT
PhLookupCompiledBatch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ const VOID *Keys,
    _In_ SIZE_T Count,
    _In_ SIZE_T Width,
    _In_ const PH_ONLINE_JIT_VERIFY *Verify,
    _Out_writes_(Count) uint32_t *Rows
    )
{
    uint32_t Slots[512];
    uint32_t Selection;
    BOOLEAN Wide;

    Wide = Width == sizeof(uint64_t);
    while (Count) {
        SIZE_T Length;
        SIZE_T Index;
        HRESULT Result;

        Length = Count;
        if (Length > ARRAYSIZE(Slots)) {
            Length = ARRAYSIZE(Slots);
        }
        if (Table->PilotTable) {
            PhRunPilotBatch(Table, Keys, Slots, Length);
        } else {
            if (Wide) {
                Result = PhOnlineJitIndex64BatchChmNoPrefetch(Table,
                                                              Keys,
                                                              Length,
                                                              Slots);
            } else {
                Result = PhOnlineJitIndex32BatchChmNoPrefetch(Table,
                                                              Keys,
                                                              Length,
                                                              Slots);
            }
            if (FAILED(Result)) {
                return Result;
            }
        }

        //
        // CompactPilot remaps every overflow slot into range, including
        // unoccupied ones. Select the untagged layout once per chunk
        // and verify every slot without branching on the comparison.
        //

        if (Table->PilotTable && !Verify->Tags) {
            if (Verify->Entries) {
                PhVerifyPackedPilot(Keys, Wide, Verify->Entries, Slots,
                                    Length, Rows);
            } else {
                PhVerifyPilotKeys(Keys, Wide, Verify->Keys, Verify->Rows,
                                  Slots, Length, Rows);
            }
        } else {
            const BYTE *Probes = Keys;

            if (Verify->Tags) {
                PhPrefetchLookupTags(Verify,
                                     Slots,
                                     min(Length, 2 * PH_LOOKUP_BLOCK_SIZE));
            }
            Selection = PhWarmLookupSlots(Verify,
                                          Keys,
                                          Wide,
                                          Table->PilotTable != NULL,
                                          min(Length, PH_LOOKUP_BLOCK_SIZE),
                                          Slots);
            for (Index = 0; Index < Length; Index += PH_LOOKUP_BLOCK_SIZE) {
                SIZE_T Ahead = Index + PH_LOOKUP_BLOCK_SIZE;
                SIZE_T Tag = Ahead + PH_LOOKUP_BLOCK_SIZE;
                SIZE_T Remaining = Length - Index;
                uint32_t NextSelection = 0;

                if (Verify->Tags && Tag < Length) {
                    PhPrefetchLookupTags(
                        Verify,
                        Slots + Tag,
                        min(Length - Tag, PH_LOOKUP_BLOCK_SIZE)
                    );
                }
                if (Ahead < Length) {
                    NextSelection = PhWarmLookupSlots(
                        Verify,
                        Probes + Ahead * Width,
                        Wide,
                        Table->PilotTable != NULL,
                        min(Length - Ahead, PH_LOOKUP_BLOCK_SIZE),
                        Slots + Ahead
                    );
                }
                if (Remaining > PH_LOOKUP_BLOCK_SIZE) {
                    Remaining = PH_LOOKUP_BLOCK_SIZE;
                }
                PhRetireLookupSlots(Verify,
                                    Probes + Index * Width,
                                    Wide,
                                    Remaining,
                                    Slots + Index,
                                    Selection,
                                    Rows + Index);
                Selection = NextSelection;
            }
        }
        Keys = (const BYTE *)Keys + Length * Width;
        Rows += Length;
        Count -= Length;
    }
    return S_OK;
}

static
HRESULT
PhLookupBatch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_opt_ const VOID *Keys,
    _In_ SIZE_T Count,
    _In_ SIZE_T Width,
    _In_opt_ const PH_ONLINE_JIT_VERIFY *Verify,
    _Out_writes_opt_(Count) uint32_t *Rows
    )
{
    PH_LOOKUP_BLOCK Ring[4];
    const PH_PILOT_MPHF_TABLE *Pilot;
    uint64_t NumberOfSlots;
    BOOLEAN Compiled;
    BOOLEAN Wide;
    SIZE_T Next;
    SIZE_T Done;
    SIZE_T Head;
    SIZE_T RingMask;

    if (!Table || Count > SIZE_MAX / Width ||
        (Count && (!Keys || !Rows || !Verify))) {
        return E_INVALIDARG;
    }

    Pilot = Table->PilotTable;
    if (Table->Count128) {
        return PH_E_NOT_IMPLEMENTED;
    }
    if (Pilot) {
        if (Pilot->KeySizeInBytes != Width) {
            return PH_E_NOT_IMPLEMENTED;
        }
        NumberOfSlots = Pilot->NumberOfKeys;
        Compiled = Table->PilotBatch != NULL;
    } else {
        PTABLE_INFO_ON_DISK Info;
        PPERFECT_HASH_TABLE_JIT Jit;

        if (!PhChm01SupportsPrefetchBatch(Table->Table)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        Info = Table->Table->TableInfoOnDisk;
        if (Info->OriginalKeySizeInBytes != Width ||
            Info->KeySizeInBytes > sizeof(uint32_t)) {
            return PH_E_NOT_IMPLEMENTED;
        }
        NumberOfSlots = Info->NumberOfKeys.QuadPart;
        //
        // RawDog handles tails in its pointer batch. For vector-only
        // batches the scalar tail calls the installed JIT index. Both
        // RawDogTableIndexJit and PerfectHashTableIndexJit return a
        // candidate even for self-loops. The verifier rejects the miss.
        //

        Jit = Table->Table->Jit;
        Compiled = Jit && Jit->Flags.Valid &&
                   ((Jit->Flags.Index32BatchCompiled &&
                     Jit->Index32BatchFunction) ||
                    PhEffectiveOnlineJitVectorWidth(Table) > 1);
    }

    if (!Count) {
        return S_OK;
    }
    if (Verify->SizeOfStruct < sizeof(*Verify) || Verify->Reserved != 0 ||
        !NumberOfSlots || Verify->NumberOfSlots != NumberOfSlots ||
        (Verify->Keys != NULL) == (Verify->Entries != NULL) ||
        (Verify->Entries && Verify->Rows)) {
        return E_INVALIDARG;
    }

    if (Compiled) {
        return PhLookupCompiledBatch(Table, Keys, Count, Width, Verify, Rows);
    }

    Wide = Width == sizeof(uint64_t);
    for (Head = 0; Head < ARRAYSIZE(Ring); Head++) {
        Ring[Head].Count = 0;
    }

    //
    // A single block has nothing to overlap. Map every stage to the
    // same entry and run them in order without draining the ring.
    //

    RingMask = Count <= PH_LOOKUP_BLOCK_SIZE ? 0u : 3u;
    Next = Done = Head = 0;
    while (Done < Count) {
        PPH_LOOKUP_BLOCK Input;
        PPH_LOOKUP_BLOCK Resolve;
        PPH_LOOKUP_BLOCK Warm;
        PPH_LOOKUP_BLOCK Retire;

        Input = &Ring[Head];
        Resolve = &Ring[(Head + 3u) & RingMask];
        Warm = Verify->Tags ? &Ring[(Head + 2u) & RingMask] : Resolve;
        Retire = &Ring[(Head + (Verify->Tags ? 1u : 2u)) & RingMask];
        Head = (Head + 1u) & 3u;

        Input->Count = min(Count - Next, PH_LOOKUP_BLOCK_SIZE);
        Input->Offset = Next;
        if (Input->Count) {
            const BYTE *Probes = (const BYTE *)Keys + Next * Width;

            if (Pilot) {
                PhPilotLocateBatch(Pilot,
                                   Probes,
                                   Input->Count,
                                   Input->Pending.Pilot);
            } else {
                PhLocateChmBlock(Table->Table, Probes, Wide, Input);
            }
            Next += Input->Count;
        }

        if (Resolve->Count) {
            if (Pilot) {
                PhPilotResolveBatch(Pilot,
                                    Resolve->Pending.Pilot,
                                    Resolve->Count,
                                    Resolve->Slots);
            } else {
                PhResolveChmBlock(Table->Table, Resolve);
            }

            //
            // A nonmember may map beyond the CHM key count. Check bounds
            // before forming even a prefetch address in caller storage.
            //

            if (Verify->Tags) {
                PhPrefetchLookupTags(Verify, Resolve->Slots, Resolve->Count);
            }
        }
        if (Warm->Count) {
            Warm->Selection = PhWarmLookupSlots(
                Verify,
                (const BYTE *)Keys + Warm->Offset * Width,
                Wide,
                Pilot != NULL,
                Warm->Count,
                Warm->Slots
            );
        }
        if (Retire->Count) {
            PhRetireLookupSlots(Verify,
                                (const BYTE *)Keys + Retire->Offset * Width,
                                Wide,
                                Retire->Count,
                                Retire->Slots,
                                Retire->Selection,
                                Rows + Done);
            Done += Retire->Count;
        }
    }
    return S_OK;
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitPrepareExactEntries(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ const void *Keys,
    _In_ size_t NumberOfKeys,
    _In_ size_t KeySizeInBytes,
    _Out_writes_bytes_(NumberOfKeys * KeySizeInBytes * 2) void *Entries
    )
{
    PH_ONLINE_JIT_TABLE_INFO Info;
    uint32_t Slots[256];
    SIZE_T Offset;
    SIZE_T Index;
    SIZE_T Count;
    HRESULT Result;
    const uint32_t *Keys32 = (const uint32_t *)Keys;
    const uint64_t *Keys64 = (const uint64_t *)Keys;
    PPH_ONLINE_JIT_ENTRY32 Packed32 = Entries;
    PPH_ONLINE_JIT_ENTRY64 Packed64 = Entries;

    if (!Table || !Keys || !Entries) {
        return E_INVALIDARG;
    }
    if (Table->Count128) {
        return PH_E_NOT_IMPLEMENTED;
    }
    if ((KeySizeInBytes != sizeof(*Keys32) &&
         KeySizeInBytes != sizeof(*Keys64)) ||
        NumberOfKeys > SIZE_MAX / (KeySizeInBytes * 2)) {
        return E_INVALIDARG;
    }
    Result = PhOnlineJitGetTableInfo(Table, &Info);
    if (FAILED(Result)) {
        return Result;
    }
    if (Info.NumberOfKeys != NumberOfKeys ||
        Info.OriginalKeySizeInBytes != KeySizeInBytes) {
        return E_INVALIDARG;
    }

    Result = PhLookupBatch(Table, NULL, 0, KeySizeInBytes, NULL, NULL);
    if (FAILED(Result)) {
        return Result;
    }

    //
    // Mark empty rows with the miss sentinel so that two keys mapping to
    // the same slot cannot leave an unwritten entry in a successful build.
    // Stage a block of slots at a time to bound temporary storage.
    //

    memset(Entries, 0xff, NumberOfKeys * KeySizeInBytes * 2);

    for (Offset = 0; Offset < NumberOfKeys; Offset += Count) {
        Count = min(ARRAYSIZE(Slots), NumberOfKeys - Offset);
        if (KeySizeInBytes == sizeof(*Keys32)) {
            Result = PhOnlineJitIndex32Batch(Table, Keys32 + Offset,
                                             Count, Slots);
        } else {
            Result = PhOnlineJitIndex64Batch(Table, Keys64 + Offset,
                                             Count, Slots);
        }
        if (FAILED(Result)) {
            return Result;
        }
        for (Index = 0; Index < Count; Index++) {
            uint32_t Slot = Slots[Index];

            if (Slot >= NumberOfKeys) {
                return E_INVALIDARG;
            }
            if (KeySizeInBytes == sizeof(*Keys32)) {
                if (Packed32[Slot].Row != UINT32_MAX) {
                    return E_INVALIDARG;
                }
                Packed32[Slot].Key = Keys32[Offset + Index];
                Packed32[Slot].Row = Slot;
            } else {
                if (Packed64[Slot].Row != UINT32_MAX) {
                    return E_INVALIDARG;
                }
                Packed64[Slot].Key = Keys64[Offset + Index];
                Packed64[Slot].Row = Slot;
                Packed64[Slot].Reserved = 0;
            }
        }
    }
    return S_OK;
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitLookupExact32(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _When_(NumberOfKeys != 0, _In_reads_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _In_reads_opt_(0)) const uint32_t *Keys,
    _In_ size_t NumberOfKeys,
    _When_(NumberOfKeys != 0, _In_)
    _When_(NumberOfKeys == 0, _In_opt_) const PH_ONLINE_JIT_VERIFY *Verify,
    _When_(NumberOfKeys != 0, _Out_writes_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _Out_writes_opt_(0)) uint32_t *Rows
    )
{
    return PhLookupBatch(Table,
                         Keys,
                         NumberOfKeys,
                         sizeof(*Keys),
                         Verify,
                         Rows);
}

PH_ONLINE_JIT_API
_Success_(return == 0)
int32_t
PhOnlineJitLookupExact64(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _When_(NumberOfKeys != 0, _In_reads_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _In_reads_opt_(0)) const uint64_t *Keys,
    _In_ size_t NumberOfKeys,
    _When_(NumberOfKeys != 0, _In_)
    _When_(NumberOfKeys == 0, _In_opt_) const PH_ONLINE_JIT_VERIFY *Verify,
    _When_(NumberOfKeys != 0, _Out_writes_(NumberOfKeys))
    _When_(NumberOfKeys == 0, _Out_writes_opt_(0)) uint32_t *Rows
    )
{
    return PhLookupBatch(Table,
                         Keys,
                         NumberOfKeys,
                         sizeof(*Keys),
                         Verify,
                         Rows);
}

PH_ONLINE_JIT_API
void
PhOnlineJitReleaseTable(
    PH_ONLINE_JIT_TABLE *Table
    )
{
    if (!Table) {
        return;
    }

#if defined(PH_HAS_RAWDOG_JIT)
    if (Table->PilotBatch) {
        RawDogFreePilotCode((PVOID)(ULONG_PTR)Table->PilotBatch,
                            Table->PilotCodeSize);
    }
#endif

    if (Table->PilotTable) {
        PhPilotMphfDestroy(Table->PilotTable);
        Table->PilotTable = NULL;
    }

    if (Table->Table) {
        Table->Table->Vtbl->Release(Table->Table);
        Table->Table = NULL;
    }

    if (Table->ProjectionRtl) {
        Table->ProjectionRtl->Vtbl->Release(Table->ProjectionRtl);
    }
    free(Table->Ordered128);
    free(Table);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable32WithOutputs32(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint32_t *Keys,
    uint64_t NumberOfKeys,
    uint32_t Flags,
    const uint32_t *Values,
    PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    if (!Values) {
        if (TablePointer) {
            *TablePointer = NULL;
        }
        return E_INVALIDARG;
    }

    return PhCreateOnlineJitTableInternal(Context,
                                          HashFunction,
                                          Keys,
                                          sizeof(*Keys),
                                          NumberOfKeys,
                                          Flags,
                                          Values,
                                          TablePointer);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitCreateTable64WithOutputs32(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    const uint64_t *Keys,
    uint64_t NumberOfKeys,
    uint32_t Flags,
    const uint32_t *Values,
    PH_ONLINE_JIT_TABLE **TablePointer
    )
{
    if (!Values) {
        if (TablePointer) {
            *TablePointer = NULL;
        }
        return E_INVALIDARG;
    }

    return PhCreateOnlineJitTableInternal(Context,
                                          HashFunction,
                                          Keys,
                                          sizeof(*Keys),
                                          NumberOfKeys,
                                          Flags,
                                          Values,
                                          TablePointer);
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetOutput32(
    PH_ONLINE_JIT_TABLE *Table,
    uint64_t Key,
    uint32_t *Value
    )
{
    PPERFECT_HASH_TABLE Inner;
    PTABLE_INFO_ON_DISK Info;
    const uint32_t *Labels;
    ULARGE_INTEGER Pair;
    ULONG Word;

    if (!Table || !Table->Table || !Value ||
        !Table->Table->State.UsingOutputLabels32) {
        return E_INVALIDARG;
    }

    Inner = Table->Table;
    Info = Inner->TableInfoOnDisk;
    if (Info->OriginalKeySizeInBytes == sizeof(uint64_t)) {
        Word = (ULONG)PhExtractBits64Fast(Inner->Rtl,
                                          Key,
                                          Inner->DownsizeBitmap);
    } else {
        if (Key > UINT32_MAX) {
            return E_INVALIDARG;
        }
        Word = (ULONG)Key;
    }

    Pair.QuadPart = PhChm01HashPair32(Inner,
                                      Word,
                                      &Info->FirstSeed,
                                      Info->HashMask);
    Labels = (const uint32_t *)Inner->ValuesBaseAddress;
    *Value = Labels[Pair.HighPart] + Labels[Pair.LowPart];
    return S_OK;
}

PH_ONLINE_JIT_API
int32_t
PhOnlineJitGetOutputLabels32(
    PH_ONLINE_JIT_TABLE *Table,
    const uint32_t **Labels,
    size_t *Count
    )
{
    if (!Table || !Table->Table || !Labels || !Count ||
        !Table->Table->State.UsingOutputLabels32) {
        return E_INVALIDARG;
    }

    *Labels = (const uint32_t *)Table->Table->ValuesBaseAddress;
    *Count = (size_t)Table->Table->TableInfoOnDisk->
                         NumberOfTableElements.QuadPart;
    return S_OK;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Link64Contraction.cu

Abstract:

    Sort keys by first-bank vertex once. Within each group replace
    consecutive keys i and j by G(B[i]) - G(B[j]) = i - j. These
    differences form a spanning path, eliminating the common unknown
    G(A) and one edge per group. Connected components on B are unchanged.
    Removing an equal number of vertices and edges preserves the cycle
    count, including loops and parallel edges in the contracted graph.

    Each retry hashes only the stored pairs against the new second bank.
    A successful draw replays through Link64 to keep the same canonical
    root and the same assigned bytes as a direct build.

--*/

#ifndef PH_LINK64_CONTRACTION_TEST
#include <stdio.h>
#include <cub/device/device_radix_sort.cuh>
#include "Link64Private.cuh"
#include <PerfectHash/PerfectHashCudaLink64Contraction.h>
#include "../PerfectHash/CuLocality.h"
#endif

#define CONTRACT_THREADS 256u

//
// Each warp ballot describes a row of 32 sorted records. A zero bit
// starts a run. A one bit contributes the difference from its immediate
// predecessor, even when the two records belong to different tiles.
//

#define CONTRACT_TILE_ITEMS 1024u
#define CONTRACT_ROWS (CONTRACT_TILE_ITEMS / 32u)
#define CONTRACT_RUN_LIMIT 65536u
#define CONTRACT_WARPS (CONTRACT_THREADS / 32u)
#define CONTRACT_ITEMS (CONTRACT_TILE_ITEMS / CONTRACT_THREADS)
#define CONTRACT_WINDOW 4u

typedef struct _LINK64_PAIRS {
    uint32_t *Keys;
    uint32_t *Priors;
    uint32_t *Deltas;
} LINK64_PAIRS;

typedef struct _LINK64_GROUP_COUNTS {
    unsigned long long Moment;
    uint32_t Edges;
    uint32_t NextTile;
} LINK64_GROUP_COUNTS, *PLINK64_GROUP_COUNTS;

DEVICE
static
__forceinline__
uint32_t
Link64WarpSum(
    _In_ uint32_t Value
    )
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__clang__)
    return __reduce_add_sync(UINT32_MAX, Value);
#else
    int Distance;

    for (Distance = 16; Distance; Distance >>= 1) {
        Value += __shfl_xor_sync(UINT32_MAX, Value, Distance);
    }
    return Value;
#endif
}

//
// Only the leading run can already have consumed part of the degree
// limit. Preserve the old cap even for a rejected first bank. Clipping
// never changes the absolute position of the next run head.
//

DEVICE
static
__forceinline__
uint32_t
Link64ClippedEdges(
    _In_ uint32_t Open,
    _In_ uint32_t Leading
    )
{
    return Leading - min(Leading, CONTRACT_RUN_LIMIT -
                                  min(Open, CONTRACT_RUN_LIMIT));
}

//
// The complete publication is one atomic word. Bits 0..10 hold the
// edge count, 11..20 and 21..30 the first and last head positions,
// and 31 marks it ready. A tile of 1024 edges has no head. No other
// payload needs to become visible with the word, so relaxed device
// scope suffices. The initial clear is ordered by the stream.
//

DEVICE
static
__forceinline__
VOID
Link64Lookahead(
    _In_ uint32_t *States,
    _In_ uint32_t Tile,
    _Inout_ uint32_t &Cursor,
    _Inout_ uint32_t &Base,
    _Inout_ uint32_t &Head
    )
{
    const uint32_t Lane = threadIdx.x & 31;
    const uint32_t Bit = 1u << Lane;

    //
    // Resume from this worker's preceding tile. Issue independent
    // loads together and fold only the contiguous ready prefix.
    //

    while (Cursor < Tile) {
        uint32_t Window[CONTRACT_WINDOW] = {};
        uint32_t Slot;

        #pragma unroll
        for (Slot = 0; Slot < CONTRACT_WINDOW; Slot++) {
            uint32_t Index = Cursor + Slot * 32 + Lane;

            if (Index < Tile) {
#if defined(__CUDACC_DEVICE_ATOMIC_BUILTINS__)
                Window[Slot] = __nv_atomic_load_n(&States[Index],
                                                 __NV_ATOMIC_RELAXED,
                                                 __NV_THREAD_SCOPE_DEVICE);
#else
                Window[Slot] = atomicCAS(&States[Index], 0u, 0u);
#endif
            }
        }
        #pragma unroll
        for (Slot = 0; Slot < CONTRACT_WINDOW; Slot++) {
            uint32_t Index = Cursor + Lane;
            uint32_t State = Window[Slot];
            uint32_t Ready;
            uint32_t Edges;
            uint32_t Heads;
            uint32_t Previous;
            uint32_t Last;
            uint32_t First;
            uint32_t Open;

            Ready = __ballot_sync(UINT32_MAX, State != 0);
            Ready &= ~Ready - 1;
            if (!Ready) {
                break;
            }

            //
            // For each ready tile find the last head in earlier lanes.
            // A whole window of continuations inherits Head unchanged.
            //

            Edges = State & 2047u;
            Heads = __ballot_sync(UINT32_MAX, Edges < CONTRACT_TILE_ITEMS);
            Heads &= Ready;
            Previous = Heads & (Bit - 1);
            Last = Index * CONTRACT_TILE_ITEMS + ((State >> 21) & 1023u);
            First = Edges == CONTRACT_TILE_ITEMS ? CONTRACT_TILE_ITEMS :
                                                   (State >> 11) & 1023u;
            Open = __shfl_sync(UINT32_MAX, Last, 31 - __clz(Previous | 1u));
            Open = Index * CONTRACT_TILE_ITEMS - (Previous ? Open : Head);
            Edges -= Link64ClippedEdges(Open, First);
            Base += Link64WarpSum((Ready & Bit) ? Edges : 0);
            Last = __shfl_sync(UINT32_MAX, Last, 31 - __clz(Heads | 1u));
            Head = Heads ? Last : Head;
            Cursor += __popc(Ready);
            if (Ready != UINT32_MAX) {
                break;
            }
        }
    }
}

GLOBAL
static
VOID
Link64ContractGroupsKernel(
    _In_ ULONG Count,
    _In_reads_(Count) const uint32_t *Vertices,
    _In_reads_(Count) const uint2 *Records,
    _In_ LINK64_PAIRS Pairs,
    _Inout_ PLINK64_GROUP_COUNTS Counts
    )
{
    __shared__ uint32_t Tile;
    __shared__ uint32_t Masks[CONTRACT_ROWS];
    __shared__ uint32_t Prefix[CONTRACT_ROWS];
    __shared__ uint32_t Heads[CONTRACT_ROWS];
    __shared__ uint32_t Keys[CONTRACT_TILE_ITEMS];
    __shared__ uint32_t Priors[CONTRACT_TILE_ITEMS];
    __shared__ uint32_t Deltas[CONTRACT_TILE_ITEMS];
    __shared__ uint32_t Leading;
    __shared__ uint32_t Total;
    __shared__ uint32_t Offset;
    __shared__ uint32_t Open;
    const uint32_t Lane = threadIdx.x & 31;
    const uint32_t Warp = threadIdx.x >> 5;
    const uint32_t Bit = 1u << Lane;
    uint32_t *States = (uint32_t *)(Counts + 1);
    uint32_t Cursor = 0;
    uint32_t Base = 0;
    uint32_t Head = 0;

    for (;;) {
        uint2 Current[CONTRACT_ITEMS];
        uint2 Previous[CONTRACT_ITEMS];
        uint32_t Start;
        uint32_t Item;
        uint32_t Index;
        uint32_t Skip;
        uint32_t Moment = 0;

        //
        // Issue work only to resident blocks. A missing predecessor
        // always has a worker and can publish without waiting for its
        // prefix. Scheduling never selects an output position.
        //

        if (!threadIdx.x) {
            Tile = atomicAdd(&Counts->NextTile, 1u);
        }
        __syncthreads();
        Start = Tile * CONTRACT_TILE_ITEMS;
        if (Start >= Count) {
            return;
        }

        #pragma unroll
        for (Item = 0; Item < CONTRACT_ITEMS; Item++) {
            uint32_t Row = Warp + Item * CONTRACT_WARPS;
            uint32_t I = Start + Row * 32 + Lane;
            bool Edge = I && I < Count && Vertices[I] == Vertices[I - 1];
            uint32_t Mask = __ballot_sync(UINT32_MAX, Edge);

            if (Edge) {
                Current[Item] = Records[I];
                Previous[Item] = Records[I - 1];
            }
            if (!Lane) {
                Masks[Row] = Mask;
            }
        }
        __syncthreads();

        //
        // Warp zero scans row counts and publishes the tile independently
        // of warp one's incoming prefix. Heads stores one plus the latest
        // preceding head position, or zero to use the incoming open run.
        //

        if (!Warp) {
            uint32_t Mask = Masks[Lane];
            uint32_t Runs = __ballot_sync(UINT32_MAX, ~Mask != 0);
            uint32_t PrevRows = Runs & (Bit - 1);
            uint32_t Last = Lane * 32 + 32 - __clz(~Mask);
            uint32_t First = Lane * 32 + __ffs(~Mask) - 1;
            uint32_t Sum = __popc(Mask);
            uint32_t Prior;
            uint32_t Distance;

            Prior = __shfl_sync(UINT32_MAX, Last, 31 - __clz(PrevRows | 1u));
            Heads[Lane] = PrevRows ? Prior : 0;
            Last = __shfl_sync(UINT32_MAX, Last, 31 - __clz(Runs | 1u));
            First = __shfl_sync(UINT32_MAX, First,
                                __ffs(Runs | 0x80000000u) - 1);
            for (Distance = 1; Distance < 32; Distance <<= 1) {
                Prior = __shfl_up_sync(UINT32_MAX, Sum, Distance);
                if (Lane >= Distance) {
                    Sum += Prior;
                }
            }
            Prefix[Lane] = Sum - __popc(Mask);
            if (Lane == 31) {
                uint32_t State = 0x80000000u | Sum;

                if (Runs) {
                    State |= (First << 11) | ((Last - 1) << 21);
                }
                atomicExch(&States[Tile], State);
                Total = Sum;
                Leading = Runs ? First : CONTRACT_TILE_ITEMS;
            }
        } else if (Warp == 1) {
            Link64Lookahead(States, Tile, Cursor, Base, Head);
            if (!Lane) {
                Offset = Base;
                Open = Start - Head;
            }
        }
        __syncthreads();

        //
        // The distance to the last head is k for the k-th edge.
        // Twice the sum of these distances is degree * (degree - 1).
        // Per warp this fits in 32 bits even at the degree limit.
        //

        Skip = Link64ClippedEdges(Open, Leading);
        #pragma unroll
        for (Item = 0; Item < CONTRACT_ITEMS; Item++) {
            uint32_t Row = Warp + Item * CONTRACT_WARPS;
            uint32_t Mask = Masks[Row];
            uint32_t Earlier = Mask & (Bit - 1);
            uint32_t LocalHeads = ~Mask & (Bit - 1);
            uint32_t Position = Row * 32 + Lane;
            uint32_t Prior = Heads[Row];
            uint32_t Distance = LocalHeads ?
                Lane + __clz(LocalHeads) - 31 :
                (Prior ? Position + 1 - Prior : Open + Position);

            if (Mask & Bit) {
                uint32_t Out = Prefix[Row] + __popc(Earlier);

                Keys[Out] = Current[Item].x;
                Priors[Out] = Previous[Item].x;
                Deltas[Out] = Current[Item].y - Previous[Item].y;
                Moment += Distance < CONTRACT_RUN_LIMIT ? 2 * Distance : 0;
            }
        }
        Moment = Link64WarpSum(Moment);
        if (!Lane && Moment) {
            atomicAdd(&Counts->Moment, (unsigned long long)Moment);
        }
        __syncthreads();

        if (!threadIdx.x && Start + CONTRACT_TILE_ITEMS >= Count) {
            Counts->Edges = Offset + Total - Skip;
        }

        //
        // Leave any clipped suffix of the leading run in shared memory.
        // All following pairs move down by Skip in the global arrays.
        //

        for (Index = threadIdx.x; Index < Total - Skip;
             Index += CONTRACT_THREADS) {
            uint32_t Source = Index + (Index >= Leading - Skip ? Skip : 0);

            Pairs.Keys[Offset + Index] = Keys[Source];
            Pairs.Priors[Offset + Index] = Priors[Source];
            Pairs.Deltas[Offset + Index] = Deltas[Source];
        }
        __syncthreads();
    }
}

HOST
static
SIZE_T
Link64ContractScratchBytes(
    _In_ ULONG Count
    )
{
    ULONG Tiles = (Count + CONTRACT_TILE_ITEMS - 1) / CONTRACT_TILE_ITEMS;

    return (SIZE_T)((Tiles + 1) & ~1u) * sizeof(uint32_t);
}

HOST
static
cudaError_t
Link64ContractGroups(
    _In_ ULONG Count,
    _In_reads_(Count) const uint32_t *Vertices,
    _In_reads_(Count) const uint2 *Records,
    _In_ LINK64_PAIRS Pairs,
    _Inout_ PLINK64_GROUP_COUNTS Counts,
    _In_ cudaStream_t Stream
    )
{
    ULONG Tiles = (Count + CONTRACT_TILE_ITEMS - 1) / CONTRACT_TILE_ITEMS;
    ULONG Blocks = Tiles < 256 ? Tiles : 256;
    SIZE_T Bytes = sizeof(*Counts) + Link64ContractScratchBytes(Count);
    cudaError_t Error = cudaMemsetAsync(Counts, 0, Bytes, Stream);

    if (Error != cudaSuccess) {
        return Error;
    }
    Link64ContractGroupsKernel<<<Blocks, CONTRACT_THREADS, 0, Stream>>>(
        Count, Vertices, Records, Pairs, Counts);
    return cudaGetLastError();
}

#ifndef PH_LINK64_CONTRACTION_TEST

#define CONTRACT_CUDA(Call)                          \
    do {                                             \
        const cudaError_t Error = (Call);            \
        if (Error == cudaErrorMemoryAllocation) {    \
            (void)cudaGetLastError();                \
            return PH_E_CUDA_OUT_OF_MEMORY;          \
        }                                            \
        if (Error != cudaSuccess) {                  \
            return PH_E_CUDA_DRIVER_API_CALL_FAILED; \
        }                                            \
    } while (0)

typedef struct _LINK64_CONTRACTION {
    PH_CU_LINK64_REQUEST Base;
    PH_CU_LARGE_ALLOCATION Storage;
    LINK64_PAIRS Pairs;
    ULONG NumberOfPairs;
    PH_CU_LARGE_ALLOCATION Temporary;
    PVOID Context;
    BOOLEAN Prepared;
} LINK64_CONTRACTION, *PLINK64_CONTRACTION;

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout>
GLOBAL
VOID
Link64HashFirstKernel(
    _In_ const __grid_constant__ LINK64_SHAPE Shape,
    _In_ ULONG Count,
    _In_reads_(Count) const ULONG *Keys,
    _Out_writes_(Count) uint32_t *Vertices,
    _Out_writes_(Count) uint2 *Records,
    _In_ const __grid_constant__ GRAPH_SEEDS Seeds
    )
{
    const ULONG Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Count) {
        const ULONG Key = Keys[Index];

        Vertices[Index] = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            &Shape, Key, Seeds).Vertex1;
        Records[Index] = make_uint2(Key, Index);
    }
}

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout>
GLOBAL
VOID
Link64RetryKernel(
    _In_ const __grid_constant__ LINK64_SHAPE Shape,
    _In_ ULONG Count,
    _In_ const __grid_constant__ LINK64_PAIRS Pairs,
    _Inout_ PLINK64 Link,
    _Inout_ ULONG *Abort,
    _In_ const __grid_constant__ GRAPH_SEEDS Seeds
    )
{
    const ULONG Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Count && !Link64IsAborted(Abort)) {
        const ULONG First = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            &Shape, Pairs.Keys[Index], Seeds).Vertex2;
        const ULONG Prior = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            &Shape, Pairs.Priors[Index], Seeds).Vertex2;

        if (!Link64Unite<false>(Link, First, Prior, Pairs.Deltas[Index],
                                Abort)) {
            Link64RaiseAbort(Abort, PH_CU_LINK64_ABORT_CYCLE);
        }
    }
}

//
// A split stream must use its own locality domain for both the compact
// pairs and the sort workspace. Never fall back to unrestricted pages
// while still running on a split stream.
//

HOST
static
HRESULT
Link64ContractAllocate(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _In_ SIZE_T Bytes,
    _Inout_ PPH_CU_LARGE_ALLOCATION Allocation
    )
{
    const PH_CU_PARTITION_SET *Set = Request->Partitions;
    int Device;
    ULONG Index;

    if (Allocation->Address) {
        return Bytes <= Allocation->Size ? S_OK : E_INVALIDARG;
    }
    if (!Set) {
        CONTRACT_CUDA(cudaGetDevice(&Device));
        return PhCuLargeAllocate(Device, Bytes, PH_CU_NO_LOCALITY_DOMAIN,
                                 Allocation);
    }
    if (Set->NumberOfPartitions > PH_CU_MAX_PARTITIONS) {
        return E_INVALIDARG;
    }
    for (Index = 0; Index < Set->NumberOfPartitions; Index++) {
        if (Set->Partitions[Index].Stream == Request->Stream) {
            return PhCuPartitionAllocate(Set, Index, Bytes, Allocation);
        }
    }
    return E_INVALIDARG;
}

HOST
static
HRESULT
Link64PreparePairs(
    _Inout_ PLINK64_CONTRACTION Contract,
    _Inout_ PPH_CU_LARGE_ALLOCATION Temporary
    )
{
    PPH_CU_LINK64_REQUEST Base = &Contract->Base;
    cudaStream_t Stream = (cudaStream_t)Base->Stream;
    ULONG Count = Base->NumberOfKeys;
    ULONG BankB = Base->NumberOfVertices - Base->Bank1Vertices;
    ULONG Blocks = (Count + CONTRACT_THREADS - 1) / CONTRACT_THREADS;
    SIZE_T Bytes = (SIZE_T)Count * 3 * sizeof(uint32_t);
    SIZE_T Scratch = sizeof(LINK64_GROUP_COUNTS) +
                     Link64ContractScratchBytes(Count);
    SIZE_T SortBytes = 0;
    SIZE_T Aligned;
    uint32_t *Vertices;
    uint2 *Records;
    uint32_t *SortedVertices = nullptr;
    uint2 *SortedRecords = nullptr;
    PLINK64_GROUP_COUNTS Counts;
    LINK64_GROUP_COUNTS Totals;
    GRAPH_SEEDS Seeds = {};
    LINK64_SHAPE Shape = { Base->Bank1Vertices, { Base->VertexMask } };
    PVOID Kernel;
    PVOID Sort;
    int Bits = 1;
    HRESULT Result;

    //
    // Reprepare keeps both allocations for the next first bank.
    // The one-shot Prepare path uses the following policy.
    //
    // Reuse the sort input buffer for the compacted pairs once the
    // sort has finished. Three contiguous arrays give each retry
    // coalesced reads without increasing the 12 bytes per input key.
    //

    static_assert(sizeof(uint2) == 2 * sizeof(uint32_t));
    Result = Link64ContractAllocate(Base, Bytes, &Contract->Storage);
    if (Result != S_OK) {
        return Result;
    }
    Contract->Pairs.Keys = (uint32_t *)Contract->Storage.Address;
    Contract->Pairs.Priors = Contract->Pairs.Keys + Count;
    Contract->Pairs.Deltas = Contract->Pairs.Priors + Count;
    Records = (uint2 *)Contract->Storage.Address;
    Vertices = (uint32_t *)(Records + Count);
    while ((1ull << Bits) < Base->Bank1Vertices) {
        Bits++;
    }
    CONTRACT_CUDA(cub::DeviceRadixSort::SortPairs(
        nullptr, SortBytes, Vertices, SortedVertices, Records, SortedRecords,
        (int)Count, 0, Bits, Stream));

    //
    // Sorting is complete before the first clear. Reuse its workspace
    // for the counts and tile states, keeping the sorted output separate.
    //

    Aligned = (SortBytes + 7u) & ~(SIZE_T)7u;
    if (Aligned < Scratch) {
        Aligned = Scratch;
    }
    Result = Link64ContractAllocate(Base, Aligned + Bytes, Temporary);
    if (Result != S_OK) {
        return Result;
    }
    Sort = (PVOID)Temporary->Address;
    Counts = (PLINK64_GROUP_COUNTS)Sort;
    SortedRecords = (uint2 *)((PBYTE)Sort + Aligned);
    SortedVertices = (uint32_t *)(SortedRecords + Count);

    Seeds.NumberOfSeeds = PH_CU_LINK64_MAX_SEEDS;
    memcpy(Seeds.Seeds, Base->Seeds, sizeof(Base->Seeds));
    Kernel = Link64Select(Base->HashFunctionId, Base->Layout,
        [](auto Id, auto Kind) {
            return (PVOID)Link64HashFirstKernel<decltype(Id)::value,
                                                decltype(Kind)::value>;
        });
    {
        PVOID Args[] = {
            &Shape, &Count, &Base->Keys, &Vertices, &Records, &Seeds
        };

        CONTRACT_CUDA(cudaLaunchKernel(Kernel, dim3(Blocks),
                                       dim3(CONTRACT_THREADS), Args, 0,
                                       Stream));
    }
    CONTRACT_CUDA(cub::DeviceRadixSort::SortPairs(
        Sort, SortBytes, Vertices, SortedVertices, Records, SortedRecords,
        (int)Count, 0, Bits, Stream));
    CONTRACT_CUDA(Link64ContractGroups(Count, SortedVertices, SortedRecords,
                                        Contract->Pairs, Counts, Stream));
    CONTRACT_CUDA(cudaMemcpyAsync(&Totals, Counts, sizeof(Totals),
                                  cudaMemcpyDeviceToHost, Stream));
    CONTRACT_CUDA(cudaStreamSynchronize(Stream));

    //
    // Redraw when sum(degree * (degree - 1)) reaches 95 percent of
    // the second bank. Scale only the bank to avoid overflowing the
    // potentially large sum.
    //

    if (Totals.Moment >= (19ull * BankB + 19) / 20) {
        return S_FALSE;
    }
    Contract->NumberOfPairs = Totals.Edges;
    return S_OK;
}

//
// Retry a failed release once while we still have the allocation
// record. Report the original error even if the retry succeeds.
//

HOST
static
HRESULT
Link64ReleaseBuffer(
    _Inout_ PPH_CU_LARGE_ALLOCATION Allocation
    )
{
    HRESULT Result = PhCuLargeFree(Allocation);

    if (FAILED(Result) &&
        (!Allocation->Address || FAILED(PhCuLargeFree(Allocation)))) {
        fprintf(stderr, "Link64 contraction release failed (0x%08x)\n",
                (unsigned)Result);
    }
    return Result;
}

EXTERN_C
HOST
VOID
PhCuLink64ContractDestroy(
    _In_opt_ PVOID State
    )
{
    PLINK64_CONTRACTION Contract = (PLINK64_CONTRACTION)State;

    if (Contract) {
        (void)Link64ReleaseBuffer(&Contract->Temporary);
        (void)Link64ReleaseBuffer(&Contract->Storage);
        free(Contract);
    }
}

//
// The worker must report a release failure even after a winning draw.
// Keep the allocation records available to Destroy during rundown.
//

EXTERN_C
HOST
HRESULT
GraphCuReleaseLink64V1(
    _Inout_ PPH_CU_LINK64_RETRY Retry
    )
{
    PLINK64_CONTRACTION Contract = (PLINK64_CONTRACTION)Retry->State;
    HRESULT Result;

    if (Contract) {
        Contract->Prepared = FALSE;
        Result = Link64ReleaseBuffer(&Contract->Temporary);
        if (FAILED(Result)) {
            return Result;
        }
        Result = Link64ReleaseBuffer(&Contract->Storage);
        if (FAILED(Result)) {
            return Result;
        }
        free(Contract);
        Retry->State = nullptr;
    }
    Retry->Draws = 0;
    Retry->Verdict = S_FALSE;
    return S_OK;
}

HOST
static
HRESULT
Link64ValidateWorkspace(
    _In_ PLINK64_CONTRACTION Contract,
    _In_ PPH_CU_LINK64_REQUEST Request
    )
{
    const PH_CU_LINK64_REQUEST *Base = &Contract->Base;
    PVOID Context;
    HRESULT Result;

    if (Request->Stream != Base->Stream ||
        Request->Partitions != Base->Partitions ||
        Request->HashFunctionId != Base->HashFunctionId ||
        Request->Layout != Base->Layout ||
        Request->NumberOfKeys != Base->NumberOfKeys ||
        Request->NumberOfVertices != Base->NumberOfVertices ||
        Request->Bank1Vertices != Base->Bank1Vertices ||
        Request->VertexMask != Base->VertexMask) {
        return E_INVALIDARG;
    }
    if (Contract->Context) {
        Result = PhCuLocalityGetCurrentContext(&Context);
        if (FAILED(Result)) {
            return Result;
        }
        if (Context != Contract->Context) {
            return E_INVALIDARG;
        }
    }
    return S_OK;
}

HOST
static
HRESULT
Link64PrepareBank(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Inout_ PVOID *State,
    _In_ bool Reusable
    )
{
    PLINK64_CONTRACTION Contract = (PLINK64_CONTRACTION)*State;
    HRESULT Result;
    HRESULT Release;

    if (Contract) {
        Contract->Prepared = FALSE;
    }
    Result = Link64ValidateRequest(Request, true);
    if (FAILED(Result)) {
        return Result;
    }
    if (Request->Layout == PH_CU_LINK64_LAYOUT_CLASSIC_POW2 ||
        (Request->Flags & PH_CU_LINK64_FLAG_PRESTRIP)) {
        return E_INVALIDARG;
    }

    if (Contract) {
        if (!Contract->Context) {
            return E_INVALIDARG;
        }
        Result = Link64ValidateWorkspace(Contract, Request);
        if (FAILED(Result)) {
            return Result;
        }
    } else {
        Contract = (PLINK64_CONTRACTION)calloc(1, sizeof(*Contract));
        if (!Contract) {
            return E_OUTOFMEMORY;
        }
        if (Reusable) {
            Result = PhCuLocalityGetCurrentContext(&Contract->Context);
            if (FAILED(Result)) {
                free(Contract);
                return Result;
            }
        }
    }

    Contract->Base = *Request;
    Result = Link64PreparePairs(Contract, &Contract->Temporary);
    Contract->Prepared = (Result == S_OK);
    if (Reusable && (*State || SUCCEEDED(Result))) {
        //
        // Even a skewed bank can reuse both buffers on the next draw.
        // Drain any partially submitted preparation before returning.
        //

        *State = Contract;
        if (FAILED(Result)) {
            CONTRACT_CUDA(cudaStreamSynchronize((cudaStream_t)Request->Stream));
        }
        return Result;
    }

    Release = Link64ReleaseBuffer(&Contract->Temporary);
    if (FAILED(Release)) {
        Result = Release;
    }
    if (Result == S_OK) {
        *State = Contract;
        return S_OK;
    }

    Release = Link64ReleaseBuffer(&Contract->Storage);
    free(Contract);
    return FAILED(Release) ? Release : Result;
}

EXTERN_C
HOST
HRESULT
PhCuLink64ContractPrepare(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Outptr_ PVOID *State
    )
{
    if (!State) {
        return E_INVALIDARG;
    }
    *State = nullptr;
    return Link64PrepareBank(Request, State, false);
}

EXTERN_C
HOST
HRESULT
PhCuLink64ContractReprepare(
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Inout_ PVOID *State
    )
{
    if (!State) {
        return E_INVALIDARG;
    }
    return Link64PrepareBank(Request, State, true);
}

EXTERN_C
HOST
HRESULT
PhCuLink64ContractBuild(
    _In_ PVOID State,
    _In_ PPH_CU_LINK64_REQUEST Request,
    _Out_ PPH_CU_LINK64_STATUS Status
    )
{
    PLINK64_CONTRACTION Contract = (PLINK64_CONTRACTION)State;
    PPH_CU_LINK64_REQUEST Base;
    PH_CU_LINK64_REQUEST Winner;
    ULONG FixedBits;
    HRESULT Result;

    if (!Contract || !Contract->Prepared || !Status) {
        return E_INVALIDARG;
    }
    Result = Link64ValidateRequest(Request, true);
    if (FAILED(Result)) {
        return Result;
    }
    Result = Link64ValidateWorkspace(Contract, Request);
    if (FAILED(Result)) {
        return Result;
    }
    Base = &Contract->Base;
    FixedBits =
        Base->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId ?
        0xffu : 0xffffu;
    if (Request->Keys != Base->Keys ||
        Request->Seeds[0] != Base->Seeds[0] ||
        ((Request->Seeds[2] ^ Base->Seeds[2]) & FixedBits) ||
        Request->Seeds[3] != Base->Seeds[3] ||
        (Request->Flags & PH_CU_LINK64_FLAG_PRESTRIP)) {
        return E_INVALIDARG;
    }

    if (Contract->NumberOfPairs) {
        cudaStream_t Stream = (cudaStream_t)Request->Stream;
        PLINK64 Link = (PLINK64)Request->Link;
        ULONG BankB = Base->NumberOfVertices - Base->Bank1Vertices;
        ULONG *Abort = &Request->Status->Abort;
        ULONG Count = Contract->NumberOfPairs;
        ULONG Blocks = (Count + CONTRACT_THREADS - 1) / CONTRACT_THREADS;
        GRAPH_SEEDS Seeds = {};
        LINK64_SHAPE Shape = { Base->Bank1Vertices, { Base->VertexMask } };
        PVOID Args[] = {
            &Shape, &Count, &Contract->Pairs, &Link, &Abort, &Seeds
        };
        PVOID Kernel;

        Seeds.NumberOfSeeds = PH_CU_LINK64_MAX_SEEDS;
        memcpy(Seeds.Seeds, Request->Seeds, sizeof(Request->Seeds));
        Kernel = Link64Select(Base->HashFunctionId, Base->Layout,
            [](auto Id, auto Kind) {
                return (PVOID)Link64RetryKernel<decltype(Id)::value,
                                               decltype(Kind)::value>;
            });
        CONTRACT_CUDA(cudaMemsetAsync(Link + Base->Bank1Vertices, 0,
                                       (SIZE_T)BankB * sizeof(LINK64), Stream));
        CONTRACT_CUDA(cudaMemsetAsync(Request->Status, 0, sizeof(*Status),
                                       Stream));
        CONTRACT_CUDA(cudaLaunchKernel(Kernel, dim3(Blocks),
                                       dim3(CONTRACT_THREADS), Args, 0,
                                       Stream));
        Result = PhCuLink64Collect(Request, Status);
        if (Result != S_OK) {
            return Result;
        }
    }

    Winner = *Request;
    Winner.Flags &= ~PH_CU_LINK64_FLAG_LINK_IS_CLEAR;
    Result = PhCuLink64SubmitBuild(&Winner);
    if (FAILED(Result)) {
        return Result;
    }
    return PhCuLink64Collect(&Winner, Status);
}

#endif

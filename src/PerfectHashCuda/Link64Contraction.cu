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

#include <stdio.h>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include "Link64Private.cuh"
#include <PerfectHash/PerfectHashCudaLink64Contraction.h>
#include "../PerfectHash/CuLocality.h"

#define CONTRACT_THREADS 256u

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

typedef struct _LINK64_PAIR {
    ULONG Key;
    ULONG Prior;
    ULONG Delta;
} LINK64_PAIR, *PLINK64_PAIR;

typedef struct _LINK64_GROUP_COUNTS {
    unsigned long long Moment;
    uint32_t Edges;
} LINK64_GROUP_COUNTS, *PLINK64_GROUP_COUNTS;

typedef struct _LINK64_CONTRACTION {
    PH_CU_LINK64_REQUEST Base;
    PH_CU_LARGE_ALLOCATION Storage;
    PLINK64_PAIR Pairs;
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

//
// Only a group's first lane walks its keys, including groups that cross
// block boundaries. Reserve the output once per block. A single group
// of 65536 keys already exceeds the skew limit for any 32-bit bank, so
// no walk needs to exceed that length. Such a buffer is always discarded.
//

GLOBAL
static
VOID
Link64ContractGroupsKernel(
    _In_ ULONG Count,
    _In_reads_(Count) const uint32_t *Vertices,
    _In_reads_(Count) const uint2 *Records,
    _Out_writes_(Count) PLINK64_PAIR Pairs,
    _Inout_ PLINK64_GROUP_COUNTS Counts
    )
{
    using Scan = cub::BlockScan<uint32_t, CONTRACT_THREADS>;
    __shared__ typename Scan::TempStorage Storage;
    __shared__ uint32_t Base;
    const uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t A = Index < Count ? Vertices[Index] : 0;
    uint32_t Degree = 0;
    uint32_t Prefix;
    uint32_t Total;
    unsigned long long Moment;
    int Distance;

    if (Index < Count && (!Index || Vertices[Index - 1] != A)) {
        Degree = 1;
        while (Degree < 65536 && Index + Degree < Count &&
               Vertices[Index + Degree] == A) {
            Degree++;
        }
    }
    Scan(Storage).ExclusiveSum(Degree ? Degree - 1 : 0, Prefix, Total);
    if (!threadIdx.x) {
        Base = atomicAdd(&Counts->Edges, Total);
    }

    Moment = (unsigned long long)Degree * (Degree - 1);
    for (Distance = 16; Distance; Distance >>= 1) {
        Moment += __shfl_down_sync(UINT32_MAX, Moment, Distance);
    }
    if (!(threadIdx.x & 31) && Moment) {
        atomicAdd(&Counts->Moment, Moment);
    }
    __syncthreads();

    if (Degree > 1) {
        uint2 Prior = Records[Index];
        uint32_t Offset;

        for (Offset = 1; Offset < Degree; Offset++) {
            const uint2 Next = Records[Index + Offset];

            Pairs[Base + Prefix + Offset - 1] = {
                Next.x, Prior.x, Next.y - Prior.y
            };
            Prior = Next;
        }
    }
}

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout>
GLOBAL
VOID
Link64RetryKernel(
    _In_ const __grid_constant__ LINK64_SHAPE Shape,
    _In_ ULONG Count,
    _In_reads_(Count) const LINK64_PAIR *Pairs,
    _Inout_ PLINK64 Link,
    _Inout_ ULONG *Abort,
    _In_ const __grid_constant__ GRAPH_SEEDS Seeds
    )
{
    const ULONG Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Count && !Link64IsAborted(Abort)) {
        const LINK64_PAIR Pair = Pairs[Index];
        const ULONG First = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            &Shape, Pair.Key, Seeds).Vertex2;
        const ULONG Prior = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            &Shape, Pair.Prior, Seeds).Vertex2;

        if (!Link64Unite<false>(Link, First, Prior, Pair.Delta, Abort)) {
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
    SIZE_T Bytes = (SIZE_T)Count * sizeof(LINK64_PAIR);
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
    // sort has finished. Keep only this buffer across retries.
    //

    static_assert(sizeof(LINK64_PAIR) == sizeof(uint2) + sizeof(uint32_t));
    Result = Link64ContractAllocate(Base, Bytes, &Contract->Storage);
    if (Result != S_OK) {
        return Result;
    }
    Contract->Pairs = (PLINK64_PAIR)Contract->Storage.Address;
    Records = (uint2 *)Contract->Pairs;
    Vertices = (uint32_t *)(Records + Count);
    while ((1ull << Bits) < Base->Bank1Vertices) {
        Bits++;
    }
    CONTRACT_CUDA(cub::DeviceRadixSort::SortPairs(
        nullptr, SortBytes, Vertices, SortedVertices, Records, SortedRecords,
        (int)Count, 0, Bits, Stream));
    Aligned = (SortBytes + 7u) & ~(SIZE_T)7u;
    Result = Link64ContractAllocate(Base, Aligned + sizeof(Totals) + Bytes,
                                    Temporary);
    if (Result != S_OK) {
        return Result;
    }
    Sort = (PVOID)Temporary->Address;
    Counts = (PLINK64_GROUP_COUNTS)((PBYTE)Sort + Aligned);
    SortedRecords = (uint2 *)(Counts + 1);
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
    CONTRACT_CUDA(cudaMemsetAsync(Counts, 0, sizeof(Totals), Stream));
    Link64ContractGroupsKernel<<<Blocks, CONTRACT_THREADS, 0, Stream>>>(
        Count, SortedVertices, SortedRecords, Contract->Pairs, Counts);
    CONTRACT_CUDA(cudaGetLastError());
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

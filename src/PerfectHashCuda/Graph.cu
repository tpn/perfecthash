/*++

Copyright (c) 2020-2024 Trent Nelson <trent@trent.me>

Module Name:

    Graph.cu

Abstract:

    CUDA graph implementation.

--*/

#include <algorithm>
#include <atomic>
#include <memory>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <thread>
#include <type_traits>
#include <fstream>
#include <cstring>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda.h>
#include <cuda_device_runtime_api.h>

#include <curand_kernel.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/memcpy_async.h>

#define PH_CU

#ifndef PH_USE_CUDA
#error PH_USE_CUDA must be defined by this stage.
#endif

#include <PerfectHash/PerfectHash.h>

EXTERN_C_BEGIN
#include "../PerfectHash/CuDeviceAttributes.h"
#include "../PerfectHash/stdafx.h"
#include "../PerfectHash/Graph.h"
EXTERN_C_END

#include "Graph.cuh"
#include <PerfectHash/PerfectHashCudaLink64Contraction.h>

#include "../PerfectHash/PerfectHashTableHashExCpp.hpp"

#include <stdio.h>

#include "CuDeviceAttributes.cuh"

namespace cg = cooperative_groups;

#define DEFAULT_BLOCK_SIZE 128
#define PH_CU_COOP_THREADS 256u

//
// Define helper macros.
//

#undef ASSERT

#define ASSERT(x) if (!(x)) {                                  \
    printf("Assertion failed at %s:%d\n", __FILE__, __LINE__); \
    assert(x);                                                 \
}

#undef EMPTY
#undef IsEmpty

#define EMPTY (-1)
#define IsEmpty(Value) (Value == ((decltype(Value))EMPTY))

//
// Resolve the hash and layout on the host for both occupancy and launch.
// GRAPH and PH_CU_BATCH both store the first bank size and either
// a power-of-two mask or the second bank size.
// Test the sum first, since equal FastRange banks also halve the total.
//

template<PERFECT_HASH_HASH_FUNCTION_ID Id>
using GRAPH_CU_HASH_ID = std::integral_constant<PERFECT_HASH_HASH_FUNCTION_ID,
                                              Id>;

template<PhCuGraphLayout Layout>
using GRAPH_CU_LAYOUT = std::integral_constant<PhCuGraphLayout, Layout>;

template<typename Shape, typename Selector>
HOST
static
PVOID
GraphCuSelectHashLayoutKernel(
    _In_ const Shape *Graph,
    _In_ Selector Select
    )
{
    using Layout = PhCuGraphLayout;

    const auto SelectLayout = [&](auto Id) {
        if (IsGraphFastRange(Graph)) {
            return Select(Id, GRAPH_CU_LAYOUT<Layout::FastRange>{});
        }
        if (Graph->Bank1Vertices == (Graph->NumberOfVertices >> 1u)) {
            return Select(Id, GRAPH_CU_LAYOUT<Layout::BipartitePow2>{});
        }
        return Select(Id, GRAPH_CU_LAYOUT<Layout::ClassicPow2>{});
    };

#define EXPAND_AS_HASH_KERNEL(Name)                               \
    case PerfectHashHash##Name##FunctionId:                       \
        return SelectLayout(                                      \
            GRAPH_CU_HASH_ID<PerfectHashHash##Name##FunctionId>{} \
        );

    switch (Graph->HashFunctionId) {
        PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(EXPAND_AS_HASH_KERNEL)
        default:
            return nullptr;
    }

#undef EXPAND_AS_HASH_KERNEL
}

//
// At high vertex-to-key ratios, use Seen and Many bitmaps to identify
// first-round leaves without building the full incidence table. Avoid the
// extra clear and bitmap traffic on small, cache-resident graphs.
//

HOST
DEVICE
FORCEINLINE
bool
GraphCuUseBitmaps(
    _In_ const GRAPH *Graph
    )
{
    return Graph->NumberOfVertices >= (1u << 22) &&
           (Graph->NumberOfKeys <= Graph->NumberOfVertices / 8u ||
            (IsGraphFastRange(Graph) &&
             Graph->NumberOfKeys <= Graph->NumberOfVertices / 2u));
}

//
// Once the residual graph is typically small, clearing its endpoints
// and revisiting those edges costs less than clearing all vertices.
// Every residual count up to the full key count still fits the list.
//

HOST
DEVICE
FORCEINLINE
bool
GraphCuUseSparseReset(
    _In_ const GRAPH *Graph
    )
{
    return GraphCuUseBitmaps(Graph) &&
           Graph->NumberOfKeys <= Graph->NumberOfVertices / 8u;
}

HOST
DEVICE
FORCEINLINE
size_t
GraphCuBitmapWords(
    _In_ const GRAPH *Graph
    )
{
    return Threshold2BitsetWordCount<uint32_t>((size_t)Graph->NumberOfVertices);
}

DEVICE
FORCEINLINE
void
GraphCuMarkEndpoint(
    _Inout_ uint32_t *Seen,
    _Inout_ uint32_t *Many,
    _In_ uint32_t Vertex
    )
{
    const uint32_t Word = Vertex >> 5;
    const uint32_t Bit = 1u << (Vertex & 31u);

    Threshold2BitsetMarkOne<uint32_t, false>(Seen + Word, Many + Word, Bit);
}

//
// The device graph uses a modular sum in the high half instead of XOR.
// A degree-one vertex still contains its sole edge ID. While a vertex
// is live, its degree fits in the low half and only incident edges are
// removed. A single atomic add can update both fields without a carry
// or borrow across their boundary, even for the 16-bit graph.
//

template<typename GraphType>
FORCEINLINE
DEVICE
typename GraphType::AtomicVertex3CASType
GraphCuIncidence(
    _In_ typename GraphType::EdgeType Edge
    )
{
    using PackedType = typename GraphType::AtomicVertex3CASType;
    using Vertex3Type = typename GraphType::Vertex3Type;

    static_assert(sizeof(Vertex3Type) == sizeof(PackedType));
    static_assert(alignof(Vertex3Type) >= alignof(PackedType));
    static_assert(offsetof(Vertex3Type, Degree) == 0);
    static_assert(offsetof(Vertex3Type, Edges) == sizeof(Edge));
    static_assert(sizeof(Edge) * 2 == sizeof(PackedType));

    return ((PackedType)Edge << (sizeof(Edge) * 8u)) | 1u;
}

template<typename GraphType>
FORCEINLINE
DEVICE
void
GraphCuAddEdge(
    _Inout_ GraphType *Graph,
    _In_ typename GraphType::EdgeType Edge,
    _In_ typename GraphType::VertexType VertexIndex
    )
{
    using PackedType = typename GraphType::AtomicVertex3CASType;

    auto *Vertices = (PackedType *)Graph->Vertices3;

    atomicAdd(&Vertices[VertexIndex], GraphCuIncidence<GraphType>(Edge));
}

//
// Only ClassicPow2 can have a self-loop or reversed endpoints.
//

template<PhCuGraphLayout Layout>
DEVICE
FORCEINLINE
void
GraphCuCountCollisions(
    _Inout_ volatile ULONG *VertexCollisions,
    _Inout_ volatile ULONG *WarpCollisions,
    _In_ uint32_t A,
    _In_ uint32_t B,
    _In_ uint32_t Live
    )
{
    constexpr bool Classic = Layout == PhCuGraphLayout::ClassicPow2;
    const uint32_t First = Classic ? min(A, B) : A;
    const uint32_t Second = Classic ? max(A, B) : B;
    const unsigned long long Signature =
        ((unsigned long long)First << 32) | Second;
    const uint32_t Peers = __match_any_sync(Live, Signature);
    const uint32_t Count = __popc(Peers);
    const uint32_t Increment = Count * (Count - 1u);
    auto *Address = (uint32_t *)WarpCollisions;
    uint32_t Previous = 0;
    uint32_t Expected;

    if constexpr (Classic) {
        if (A == B) {
            AtomicAggIncCGV(VertexCollisions);
        }
    }

    if (Count == 1u || (threadIdx.x & 31u) != (uint32_t)(__ffs(Peers) - 1)) {
        return;
    }

    //
    // Preserve ordered pairs, including reversed endpoints. Saturate the
    // 32-bit diagnostic so overflow can never turn a rejection into success.
    //

    do {
        const uint32_t Value = Previous + Increment;

        Expected = Previous;
        Previous = atomicCAS(Address, Expected,
                             Value < Expected ? UINT32_MAX : Value);
    } while (Previous != Expected);
}

//
// Pass the key count, array addresses and reduction parameters directly
// to hash and verify. This avoids serialized reads of the device graph.
// The second word holds the vertex mask or the FastRange bank 2 size.
//

typedef struct _PH_CU_HASH_SHAPE {
    ULONG Bank1Vertices;
    union {
        ULONG VertexMask;
        ULONG Bank2Vertices;
    };
} PH_CU_HASH_SHAPE;

template<typename GraphType, PERFECT_HASH_HASH_FUNCTION_ID HashId,
         PhCuGraphLayout Layout>
GLOBAL
VOID
GraphCuHashKeysKernel(
    _Inout_ GraphType *Graph,
    _In_ const __grid_constant__ PH_CU_HASH_SHAPE Shape,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) const typename GraphType::KeyType *Keys,
    _Out_writes_(NumberOfKeys) typename GraphType::VertexPairType *Pairs,
    _Inout_opt_ uint32_t *Seen,
    _Inout_opt_ uint32_t *Many,
    _In_ bool HashOnly,
    _In_ const __grid_constant__ GRAPH_SEEDS GraphSeeds
    )
{
    const size_t Stride = (size_t)gridDim.x * blockDim.x;
    size_t Index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    for (;; Index += Stride) {
        const bool Valid = Index < NumberOfKeys;
        const uint32_t Live = __ballot_sync(UINT32_MAX, Valid);

        if (Live == 0u) {
            break;
        }
        if (Valid) {
            const auto Pair = GraphCuHashKey<GraphType, HashId, Layout>(
                &Shape, Keys[Index], GraphSeeds);
            const uint32_t A = Pair.Vertex1;
            const uint32_t B = Pair.Vertex2;

            GraphCuCountCollisions<Layout>(
                &Graph->CuVertexCollisionFailures,
                &Graph->CuWarpVertexCollisionFailures,
                A,
                B,
                Live
            );
            Pairs[Index] = Pair;

            if (Seen) {
                GraphCuMarkEndpoint(Seen, Many, A);
                GraphCuMarkEndpoint(Seen, Many, B);
                continue;
            }
            if (HashOnly) {
                continue;
            }
            if constexpr (Layout == PhCuGraphLayout::FastRange) {
                GraphCuAddEdge(Graph, Index, A);
                GraphCuAddEdge(Graph, Index, B);
            }
        }
    }
}

template<typename GraphType>
GLOBAL
VOID
GraphCuAddHashedKeysKernel(
    _Inout_ GraphType *Graph
    )
{
    using VertexPairType = typename GraphType::VertexPairType;

    const auto *Pairs = (const VertexPairType *)Graph->VertexPairs;
    const size_t Count = Graph->NumberOfKeys;
    const size_t Stride = (size_t)gridDim.x * blockDim.x;
    size_t Index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (Graph->CuHashKeysCollisionFailures.QuadPart != 0) {
        return;
    }

    for (; Index < Count; Index += Stride) {
        const VertexPairType Pair = Pairs[Index];

        GraphCuAddEdge(Graph, Index, Pair.Vertex1);
        GraphCuAddEdge(Graph, Index, Pair.Vertex2);
    }
}

template<typename GraphType>
DEVICE
bool
GraphCuAddEdge1(
    GraphType* Graph,
    typename GraphType::EdgeType Edge,
    typename GraphType::VertexType VertexIndex
    )
{
    using EdgeType = typename GraphType::EdgeType;
    using DegreeType = typename GraphType::DegreeType;
    using VertexType = typename GraphType::VertexType;
    using Vertex3Type = typename GraphType::Vertex3Type;
    using AtomicCASType = typename GraphType::AtomicVertex3CASType;

    bool Retry = false;
    Vertex3Type *Vertex;
    Vertex3Type *Vertices3;

    PLOCK VertexLocks = (PLOCK)Graph->CuVertexLocks;
    PLOCK EdgeLocks = (PLOCK)Graph->CuEdgeLocks;

    if (!VertexLocks[VertexIndex].TryLock()) {
        Retry = true;
        goto End;
    }

    if (!EdgeLocks[Edge].TryLock()) {
        VertexLocks[VertexIndex].Unlock();
        Retry = true;
        goto End;
    }

    Vertices3 = (decltype(Vertices3))Graph->Vertices3;
    Vertex = &Vertices3[VertexIndex];

    if constexpr (sizeof(VertexType) == sizeof(uint32_t) ||
                  sizeof(VertexType) == sizeof(uint16_t))
    {

        Vertex3Type PrevVertex3;
        EdgeType NextEdges;
        DegreeType NextDegree;
        Vertex3Type NextVertex3;
        AtomicCASType PrevAtomic;
        AtomicCASType NextAtomic;
        AtomicCASType *Address = reinterpret_cast<AtomicCASType*>(Vertex);

        do {
            PrevVertex3 = *Vertex;

            NextDegree = PrevVertex3.Degree + 1;

            NextEdges = PrevVertex3.Edges;
            NextEdges += Edge;

            NextVertex3.Degree = NextDegree;
            NextVertex3.Edges = NextEdges;

            PrevAtomic = PrevVertex3.Combined.AsLargestIntegral;
            NextAtomic = NextVertex3.Combined.AsLargestIntegral;

        } while (atomicCAS(Address, PrevAtomic, NextAtomic) != PrevAtomic);

    } else if constexpr (sizeof(VertexType) == sizeof(uint8_t)) {

        //
        // Not yet implemented.
        //
    }

    //
    // Unlock edge and vertex locks in the reverse order in which they were
    // acquired.
    //

    EdgeLocks[Edge].Unlock();
    VertexLocks[VertexIndex].Unlock();

    //
    // Intentional fall-through.
    //

End:

    return Retry;
}

template<typename GraphType>
GLOBAL
VOID
GraphCuAddHashedKeysKernel1(
    GraphType* Graph
    )
{
    uint32_t Index;
    uint32_t NumberOfKeys = Graph->NumberOfKeys;
    typename GraphType::EdgeType Edge;
    typename GraphType::VertexPairType VertexPair;
    typename GraphType::VertexPairType *VertexPairs;

    const int32_t Stride = gridDim.x * blockDim.x;

    bool Retry1 = true;
    bool Retry2 = true;

    VertexPairs = (typename GraphType::VertexPairType *)Graph->VertexPairs;

    Index = GlobalThreadIndex();

    while (Index < NumberOfKeys) {

        VertexPair = VertexPairs[Index];
        Edge = Index;

        do {
            if (Retry1) {
                Retry1 = GraphCuAddEdge1(Graph,
                                        Edge,
                                        VertexPair.Vertex1);
            }

            if (Retry2) {
                Retry2 = GraphCuAddEdge1(Graph,
                                        Edge,
                                        VertexPair.Vertex2);
            }
        } while (Retry1 || Retry2);

        Index += Stride;
    }
}

struct PH_CU_CACHED_DEVICE_ATTRS {
    int MultiProcessorCount;
    int SupportsCooperativeLaunch;
    std::atomic<int> Initialized;
};

static PH_CU_CACHED_DEVICE_ATTRS CuCachedDeviceAttrs[32];
static std::mutex CuCachedDeviceAttrsMutex;

HOST
static
HRESULT
GetCachedCuDeviceAttrs(
    _Out_ int &MultiProcessorCount,
    _Out_ int &SupportsCooperativeLaunch
    )
{
    int Device = 0;
    CUDA_CALL(cudaGetDevice(&Device));
    if ((ULONG)Device >= ARRAYSIZE(CuCachedDeviceAttrs)) {
        CUDA_CALL(cudaDeviceGetAttribute(
            &MultiProcessorCount, cudaDevAttrMultiProcessorCount, Device));
        CUDA_CALL(cudaDeviceGetAttribute(
            &SupportsCooperativeLaunch, cudaDevAttrCooperativeLaunch, Device));
        return S_OK;
    }

    if (CuCachedDeviceAttrs[Device].Initialized.load(std::memory_order_acquire)) {
        MultiProcessorCount = CuCachedDeviceAttrs[Device].MultiProcessorCount;
        SupportsCooperativeLaunch =
            CuCachedDeviceAttrs[Device].SupportsCooperativeLaunch;
        return S_OK;
    }

    std::lock_guard<std::mutex> Lock(CuCachedDeviceAttrsMutex);
    if (!CuCachedDeviceAttrs[Device].Initialized.load(std::memory_order_relaxed)) {
        int MpCount = 1;
        int Coop = 0;
        CUDA_CALL(cudaDeviceGetAttribute(
            &MpCount, cudaDevAttrMultiProcessorCount, Device));
        CUDA_CALL(cudaDeviceGetAttribute(
            &Coop, cudaDevAttrCooperativeLaunch, Device));
        CuCachedDeviceAttrs[Device].MultiProcessorCount =
            (MpCount > 0) ? MpCount : 1;
        CuCachedDeviceAttrs[Device].SupportsCooperativeLaunch = Coop;
        CuCachedDeviceAttrs[Device].Initialized.store(
            1, std::memory_order_release);
    }

    MultiProcessorCount = CuCachedDeviceAttrs[Device].MultiProcessorCount;
    SupportsCooperativeLaunch =
        CuCachedDeviceAttrs[Device].SupportsCooperativeLaunch;
    return S_OK;
}

HOST
HRESULT
GetKernelConfig(
    _In_ PGRAPH Graph,
    _In_ PVOID Kernel,
    _In_ ULONG& BlocksPerGrid,
    _In_ ULONG& ThreadsPerBlock,
    _In_ ULONG& SharedMemory
    )
{
    int NumberOfBlocksPerSm = 0;
    int MultiProcessorCount = 1;
    int SupportsCoop = 0;
    ULONG LocalBlocksPerGrid;
    HRESULT Result;

    //
    // Large sparse graphs benefit from larger thread blocks for both
    // bitmap updates and random loads during verification.
    //

    if (ThreadsPerBlock == 0) {
        ThreadsPerBlock = (!BlocksPerGrid && GraphCuUseBitmaps(Graph)) ?
            512u : DEFAULT_BLOCK_SIZE;
    }

    if (BlocksPerGrid == 0) {
        BlocksPerGrid = (
            ((Graph->NumberOfKeys + ThreadsPerBlock) - 1) / ThreadsPerBlock
        );
    }

    Result = GetCachedCuDeviceAttrs(MultiProcessorCount, SupportsCoop);
    if (FAILED(Result)) {
        return Result;
    }

    CUDA_CALL(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &NumberOfBlocksPerSm,
            Kernel,
            (int)ThreadsPerBlock,
            (size_t)SharedMemory
        )
    );

    LocalBlocksPerGrid = (ULONG)(MultiProcessorCount * NumberOfBlocksPerSm);
    BlocksPerGrid = max(BlocksPerGrid, LocalBlocksPerGrid);

    return S_OK;
}

HOST
static
HRESULT
GetCoopKernelConfig(
    _In_ PVOID Kernel,
    _In_ ULONG WorkItems,
    _Out_ ULONG &CoopBlocks,
    _Out_ ULONG &CoopThreads
    )
{
    int MultiProcessorCount = 1;
    int SupportsCoop = 0;
    int MaxBlocksPerSm = 0;
    ULONG MaxResidentBlocks;
    ULONG NeededBlocks;
    const char *ForceFallback;
    HRESULT Result;

    CoopBlocks = 0;
    CoopThreads = PH_CU_COOP_THREADS;

    ForceFallback = std::getenv("PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK");
    if (ForceFallback && ForceFallback[0] != '\0' && ForceFallback[0] != '0') {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = GetCachedCuDeviceAttrs(MultiProcessorCount, SupportsCoop);
    if (FAILED(Result)) {
        return Result;
    }

    if (!SupportsCoop) {
        return PH_E_NOT_IMPLEMENTED;
    }

    CUDA_CALL(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &MaxBlocksPerSm,
            Kernel,
            (int)CoopThreads,
            0
        )
    );

    if (MaxBlocksPerSm <= 0) {
        return PH_E_NOT_IMPLEMENTED;
    }

    MaxResidentBlocks = (ULONG)MultiProcessorCount * (ULONG)MaxBlocksPerSm;
    NeededBlocks = (ULONG)(((size_t)WorkItems + CoopThreads - 1) / CoopThreads);
    if (NeededBlocks == 0) {
        NeededBlocks = 1;
    }

    CoopBlocks = (NeededBlocks < MaxResidentBlocks)
                     ? NeededBlocks
                     : MaxResidentBlocks;
    return S_OK;
}

HOST
static
BOOLEAN
GraphCuUseLink64(
    _In_ PGRAPH Graph
    );

//
// A coverage score can depend on the assigned values. Rank the same
// assignment whether the winner is kept in memory or written to disk.
//

HOST
static
bool
GraphCuNeedsReferenceRoot(
    _In_ PGRAPH Graph
    )
{
    return Graph->Flags.FindBestGraph || !NoFileIo(Graph->Context->Table);
}

template<typename GraphType>
HOST
static
HRESULT
GraphCuLaunchAddKeys(
    _In_ PGRAPH Graph,
    _In_ CUstream_st *Stream,
    _In_ ULONG Blocks,
    _In_ ULONG Threads,
    _In_ ULONG Shared
    )
{
    auto *DeviceGraph = (GraphType *)Graph->CuDeviceGraph;
    bool HashOnly = GraphCuUseLink64(Graph);
    const bool Sparse = HashOnly ? GraphCuNeedsReferenceRoot(Graph) :
        std::is_same_v<GraphType, GRAPH32> && GraphCuUseBitmaps(Graph);
    const bool Separate = !HashOnly && !Sparse && !IsGraphFastRange(Graph);
    auto *Seen = Sparse ? (uint32_t *)Graph->CuVertexLocks +
                         (HashOnly ? Graph->NumberOfVertices : 0u) : nullptr;
    auto *Many = Sparse ? Seen + GraphCuBitmapWords(Graph) : nullptr;
    PH_CU_HASH_SHAPE Shape = {
        Graph->Bank1Vertices,
        { Graph->VertexMask }
    };
    PVOID Args[] = {
        &DeviceGraph,
        &Shape,
        &Graph->NumberOfKeys,
        &Graph->DeviceKeys,
        &Graph->CuDeviceVertexPairs,
        &Seen,
        &Many,
        &HashOnly,
        &Graph->GraphSeeds
    };
    PVOID Kernel;
    ULONG AddBlocks = Blocks;
    ULONG AddThreads = Threads;
    HRESULT Result;

    Kernel = GraphCuSelectHashLayoutKernel(Graph, [](auto Id, auto Kind) {
        constexpr auto Hash = decltype(Id)::value;
        constexpr auto Layout = decltype(Kind)::value;

        return (PVOID)GraphCuHashKeysKernel<GraphType, Hash, Layout>;
    });
    if (!Kernel) {
        return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
    }

    Result = GetKernelConfig(Graph, Kernel, Blocks, Threads, Shared);
    if (FAILED(Result)) {
        return Result;
    }

    if (Separate) {
        Result = GetKernelConfig(
            Graph, (PVOID)GraphCuAddHashedKeysKernel<GraphType>,
            AddBlocks, AddThreads, Shared);
        if (FAILED(Result)) {
            return Result;
        }
    }

    if (Sparse) {
        CUDA_CALL(cudaMemsetAsync(Seen, 0,
                                  2 * GraphCuBitmapWords(Graph) *
                                      sizeof(uint32_t),
                                  Stream));
    }

    //
    // cudaPeekAtLastError() also sees failures from the calling thread.
    // Start each sequence of checked launches with a clean error slot.
    //

    (void)cudaGetLastError();
    CUDA_CALL(cudaLaunchKernel(Kernel,
                               dim3(Blocks),
                               dim3(Threads),
                               Args,
                               Shared,
                               Stream));

    if (Separate) {
        GraphCuAddHashedKeysKernel<GraphType>
            <<<AddBlocks, AddThreads, Shared, Stream>>>(DeviceGraph);
        CUDA_CALL(cudaPeekAtLastError());
    }
    return S_OK;
}

//
// Presence of this export certifies support for unequal FastRange banks
// in both the scalar and batched solver entry points.
//

EXTERN_C
#ifdef PH_WINDOWS
__declspec(dllexport)
#endif
HOST
BOOLEAN
GraphCuSupportsAsymmetricBipartite(
    VOID
    )
{
    return TRUE;
}

EXTERN_C
HOST
HRESULT
GraphCuAddKeysV3(
    _In_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    PGRAPH DeviceGraph = Graph->CuDeviceGraph;
    CUstream_st *Stream;
    const bool FastRange = IsGraphFastRange(Graph);
    const bool Small = IsUsingAssigned16(Graph);
    const bool Sparse = !Small && GraphCuUseBitmaps(Graph);
    PGRAPH Staging = Graph->CuDeviceGraphStaging;
    HRESULT Result;

    if (!IsGoodPerfectHashHashFunctionId(Graph->HashFunctionId)) {
        return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
    }

    //
    // The packed degree cannot carry into the edge sum, and OrderIndex
    // must represent the full key count before the first reservation.
    //

    if ((Small && Graph->NumberOfKeys > UINT16_MAX) ||
        Graph->NumberOfKeys > INT32_MAX) {
        return PH_E_TOO_MANY_KEYS;
    }

    Stream = (CUstream_st *)Graph->CuSolveContext->Stream;

    //
    // A bitmap is cleared before each attempt, so build it even if
    // hashing later fails. Fuse full insertion only for FastRange.
    // Pow2 checks the collision counters before touching Vertices3.
    //

    if (Small) {
        Result = GraphCuLaunchAddKeys<GRAPH16>(
            Graph, Stream, BlocksPerGrid, ThreadsPerBlock, SharedMemoryInBytes);
    } else {
        Result = GraphCuLaunchAddKeys<GRAPH32>(
            Graph, Stream, BlocksPerGrid, ThreadsPerBlock, SharedMemoryInBytes);
    }
    if (FAILED(Result)) {
        return Result;
    }

    //
    // The upload and all readbacks use one stream. Reuse the host
    // descriptor after the upload. Graph rundown keeps this storage
    // alive even when an error leaves the copy in flight. Never target
    // the caller's stack with an asynchronous transfer.
    //

    CUDA_CALL(cudaMemcpyAsync(
        &Staging->CuHashKeysCollisionFailures.QuadPart,
        &DeviceGraph->CuHashKeysCollisionFailures.QuadPart,
        sizeof(Staging->CuHashKeysCollisionFailures.QuadPart),
        cudaMemcpyDeviceToHost,
        Stream));

    CUDA_CALL(cudaStreamSynchronize(Stream));

    if (Staging->CuHashKeysCollisionFailures.HighPart > 0) {
        Result = PH_E_GRAPH_GPU_WARP_VERTEX_COLLISION_FAILURE;
    } else if (Staging->CuHashKeysCollisionFailures.LowPart > 0) {
        Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
    } else {
        Result = S_OK;
    }

    //
    // GraphCuReset skips the next clear after a failed hash. Undo fused
    // insertion on this stream before reporting the collision.
    //

    if (FastRange && !Sparse && FAILED(Result) && !GraphCuUseLink64(Graph)) {
        const size_t Width = Small ? sizeof(VERTEX163) : sizeof(VERTEX3);

        CUDA_CALL(cudaMemsetAsync(Graph->CuDeviceVertices3, 0,
                                  Width * Graph->NumberOfVertices, Stream));
        CUDA_CALL(cudaStreamSynchronize(Stream));
    }

    Graph->CuHashKeysResult = Result;
    return Result;
}

//
// IsAcyclic logic.
//

template<typename GraphType>
DEVICE
bool
GraphCuRemoveEdgeVertex(
    _In_ GraphType* Graph,
    _In_ typename GraphType::VertexType VertexIndex,
    _In_ typename GraphType::EdgeType Edge,
    _Out_ bool &Removed
    )
{
    using EdgeType = typename GraphType::EdgeType;
    using DegreeType = typename GraphType::DegreeType;
    using VertexType = typename GraphType::VertexType;
    using Vertex3Type = typename GraphType::Vertex3Type;
    using AtomicCASType = typename GraphType::AtomicVertex3CASType;

    bool Retry = false;
    bool DidNotRemove = false;
    Vertex3Type *Vertex;
    Vertex3Type *Vertices3;
    PLOCK VertexLocks = (PLOCK)Graph->CuVertexLocks;
    PLOCK EdgeLocks = (PLOCK)Graph->CuEdgeLocks;

    Removed = false;

    if (!VertexLocks[VertexIndex].TryLock()) {
        Retry = true;
        goto End;
    }

    if (!EdgeLocks[Edge].TryLock()) {
        VertexLocks[VertexIndex].Unlock();
        Retry = true;
        goto End;
    }

    Vertices3 = (decltype(Vertices3))Graph->Vertices3;
    Vertex = (decltype(Vertex))&Vertices3[VertexIndex];
    if (Vertex->Degree == 0) {
        goto Unlock;
    }

    if constexpr (sizeof(VertexType) == sizeof(uint32_t) ||
                  sizeof(VertexType) == sizeof(uint16_t))
    {
        Vertex3Type PrevVertex3;
        EdgeType NextEdges;
        DegreeType NextDegree;
        Vertex3Type NextVertex3;
        AtomicCASType PrevAtomic;
        AtomicCASType NextAtomic;
        AtomicCASType *Address = reinterpret_cast<AtomicCASType*>(Vertex);

        do {
            PrevVertex3 = *Vertex;

            if (PrevVertex3.Degree == 0) {
                DidNotRemove = true;
                break;
            }

            NextDegree = PrevVertex3.Degree;
            NextDegree -= 1;

            NextEdges = PrevVertex3.Edges;
            NextEdges -= Edge;

            NextVertex3.Degree = NextDegree;
            NextVertex3.Edges = NextEdges;

            PrevAtomic = PrevVertex3.Combined.AsLargestIntegral;
            NextAtomic = NextVertex3.Combined.AsLargestIntegral;

        } while (atomicCAS(Address, PrevAtomic, NextAtomic) != PrevAtomic);

        if (!DidNotRemove) {
            Removed = true;
        }

    } else if constexpr (sizeof(VertexType) == sizeof(uint8_t)) {

        //
        // Not yet implemented.
        //
    }

Unlock:

    //
    // Unlock edge and vertex locks in the reverse order in which they were
    // acquired.
    //

    EdgeLocks[Edge].Unlock();
    VertexLocks[VertexIndex].Unlock();

    //
    // Intentional fall-through.
    //

End:

    return Retry;
}

template<typename GraphType>
DEVICE
bool
GraphCuRemoveVertex(
    _In_ GraphType* Graph,
    _In_ typename GraphType::VertexType VertexIndex
    )
{
    using EdgeType = typename GraphType::EdgeType;
    using DegreeType = typename GraphType::DegreeType;
    using Edge3Type = typename GraphType::Edge3Type;
    using OrderType = typename GraphType::OrderType;
    using VertexType = typename GraphType::VertexType;
    using Vertex3Type = typename GraphType::Vertex3Type;
    using VertexPairType = typename GraphType::VertexPairType;
    using AtomicVertex3Type = typename GraphType::AtomicVertex3Type;
    using OrderIndexType = int32_t;

    bool Retry = false;
    bool Retry1 = true;
    bool Retry2 = true;
    bool Removed1 = false;
    bool Removed2 = false;
    EdgeType Edge;
    //DegreeType Degree;
    Edge3Type Edge3;
    Edge3Type *Edges3 = (decltype(Edges3))Graph->Edges3;
    OrderType *Order = (decltype(Order))Graph->Order;
    OrderIndexType OrderIndex;
    OrderIndexType *GraphOrderIndex =
        (decltype(GraphOrderIndex))&Graph->OrderIndex;

    Vertex3Type Vertex;
    Vertex3Type *Vertices3;

    Vertices3 = (decltype(Vertices3))Graph->Vertices3;

    Vertex = Vertices3[VertexIndex];

    if (Vertex.Degree != 1) {
        goto End;
    }

    Edge = Vertex.Edges;
    Edge3 = Edges3[Edge];

    do {

        if (Retry1) {
            Retry1 = GraphCuRemoveEdgeVertex(Graph,
                                             Edge3.Vertex1,
                                             Edge,
                                             Removed1);
        }

        if (Retry2) {
            Retry2 = GraphCuRemoveEdgeVertex(Graph,
                                             Edge3.Vertex2,
                                             Edge,
                                             Removed2);
        }

    } while (Retry1 || Retry2);

    if (Removed1 || Removed2) {
        AtomicAggIncCGV(&Graph->DeletedEdgeCount);
        OrderIndex = atomicSub(GraphOrderIndex, 1) - 1;

        if (OrderIndex >= 0) {
            Order[OrderIndex] = (OrderType)Edge;
        }
    }

End:
    return Retry;
}


template<typename GraphType>
GLOBAL
VOID
GraphCuIsAcyclicPhase1Kernel(
    GraphType* Graph
    )
{
    using VertexType = typename GraphType::VertexType;

    int32_t Index;

    const int32_t Stride = gridDim.x * blockDim.x;
    const uint32_t NumberOfVertices = Graph->NumberOfVertices;

    Index = GlobalThreadIndex();

    while (Index < NumberOfVertices) {
        bool Retry = true;

        while (Retry) {
            Retry = GraphCuRemoveVertex(Graph, (VertexType)Index);
        }

        Index += Stride;
    }

    return;
}

//
// Parallel Frontier-Driven GPU Peeling & Reverse Level-Order GPU Assignment
//
// Scratch buffer layout in pure device VRAM:
//   Graph->CuVertexLocks:
//     [0 .. V - 1]         -> FrontierA or bitmaps and residual edge IDs
//     [V .. 2*V - 1]       -> FrontierB or cached neighbors
//   Graph->CuEdgeLocks:
//     [0]                  -> NextFrontierCount (uint32_t)
//     [1]                  -> CurrFrontierCount (uint32_t)
//     [2]                  -> RoundCount        (uint32_t)
//     [3]                  -> PrevOrderIndex    (uint32_t)
//     [4]                  -> VerifyFailures    (uint32_t)
//     [5]                  -> Neighbor cache valid for assignment
//     [16 .. 16 + N + 1]   -> LevelStarts       (uint32_t)
//

#define PH_CU_COUNTER_NEXT_FRONTIER 0u
#define PH_CU_COUNTER_CURR_FRONTIER 1u
#define PH_CU_COUNTER_ROUND_COUNT   2u
#define PH_CU_COUNTER_PREV_ORDER    3u
#define PH_CU_COUNTER_VERIFY_FAILS  4u
#define PH_CU_COUNTER_CACHE_VALID   5u
#define PH_CU_LEVEL_STARTS_OFFSET   16u

__forceinline__ __device__
int32_t
GraphCuClaimOrderSlot(
    _Inout_ int32_t *OrderIndexAddress
    )
{
    cg::coalesced_group Group = cg::coalesced_threads();
    int32_t Prev = 0;
    if (Group.thread_rank() == 0) {
        Prev = atomicSub(OrderIndexAddress, (int32_t)Group.size());
    }
    return Group.shfl(Prev, 0) - 1 - (int32_t)Group.thread_rank();
}

__forceinline__ __device__
uint32_t
GraphCuClaimFrontierSlot(
    _Inout_ uint32_t *CounterAddress
    )
{
    cg::coalesced_group Group = cg::coalesced_threads();
    uint32_t Base = 0;
    if (Group.thread_rank() == 0) {
        Base = atomicAdd(CounterAddress, (uint32_t)Group.size());
    }
    return Group.shfl(Base, 0) + (uint32_t)Group.thread_rank();
}

template<typename GraphType>
__forceinline__ __device__
void
GraphCuTryClaimLeafVertex(
    _In_ const typename GraphType::Vertex3Type *Vertices3,
    _In_ const typename GraphType::Edge3Type *Edges3,
    _Inout_ int32_t *OrderIndexAddress,
    _Out_ typename GraphType::OrderType *Order,
    _Out_ typename GraphType::VertexType *PeeledVertices,
    _In_ uint32_t VertexRaw
    )
{
    using EdgeType = typename GraphType::EdgeType;
    using Edge3Type = typename GraphType::Edge3Type;
    using OrderType = typename GraphType::OrderType;
    using VertexType = typename GraphType::VertexType;
    using Vertex3Type = typename GraphType::Vertex3Type;

    const VertexType VertexIndex = (VertexType)VertexRaw;
    const Vertex3Type Vtx = Vertices3[VertexIndex];
    EdgeType Edge;
    Edge3Type Pair;
    VertexType NeighborIndex;
    Vertex3Type Neighbor;
    int32_t Slot;

    if (Vtx.Degree != 1) {
        return;
    }

    Edge = Vtx.Edges;
    Pair = Edges3[Edge];
    NeighborIndex = (VertexType)(Pair.Vertex1 ^ Pair.Vertex2 ^ VertexIndex);
    Neighbor = Vertices3[NeighborIndex];

    //
    // Deterministic K_2 isolated-edge tie-break: when both endpoints of an
    // isolated single-edge component have Degree == 1, only the smaller vertex
    // claims the edge (leaving the larger vertex as the unassigned 0-valued
    // root during reverse assignment).
    //

    if (Neighbor.Degree == 1 && Neighbor.Edges == Edge &&
        VertexIndex > NeighborIndex) {
        return;
    }

    Slot = GraphCuClaimOrderSlot(OrderIndexAddress);
    if (Slot >= 0) {
        Order[Slot] = (OrderType)Edge;
        PeeledVertices[Slot] = VertexIndex;
    }
}

template<typename GraphType>
FORCEINLINE
DEVICE
bool
GraphCuRemoveIncidentEdge(
    _Inout_ typename GraphType::Vertex3Type *Vertex,
    _In_ typename GraphType::EdgeType Edge
    )
{
    using PackedType = typename GraphType::AtomicVertex3CASType;
    using DegreeType = typename GraphType::DegreeType;

    const PackedType Delta = GraphCuIncidence<GraphType>(Edge);
    const PackedType Previous = atomicAdd((PackedType *)Vertex,
                                          PackedType(0) - Delta);

    return (DegreeType)Previous == 2;
}

template<typename GraphType>
FORCEINLINE
DEVICE
void
GraphCuPeelNeighborVertex(
    _Inout_ typename GraphType::Vertex3Type *Vertices3,
    _In_ typename GraphType::VertexType NeighborIndex,
    _In_ typename GraphType::EdgeType Edge,
    _Out_ uint32_t *NextFrontier,
    _Inout_ uint32_t *NextFrontierCount
    )
{
    if (GraphCuRemoveIncidentEdge<GraphType>(&Vertices3[NeighborIndex], Edge)) {
        const uint32_t Slot = GraphCuClaimFrontierSlot(NextFrontierCount);

        NextFrontier[Slot] = NeighborIndex;
    }
}

//
// Every lane in a tile participates, including lanes past the last item.
// Reserve one contiguous interval per nonempty block. Order grows downward
// and the frontier grows upward. Only claimants consume the returned slot.
//

template<typename CounterType>
FORCEINLINE
DEVICE
uint32_t
GraphCuReserveSlots(
    _Inout_ CounterType *Counter,
    _In_ bool Claim
    )
{
    using BlockScan = cub::BlockScan<uint32_t, PH_CU_COOP_THREADS,
                                     cub::BLOCK_SCAN_WARP_SCANS>;

    __shared__ typename BlockScan::TempStorage Storage;
    __shared__ uint32_t Base;
    uint32_t Prefix;
    uint32_t Count;
    uint32_t Slot;

    BlockScan(Storage).ExclusiveSum((uint32_t)Claim, Prefix, Count);
    if (threadIdx.x == 0u) {
        if (Count == 0u) {
            Base = 0u;
        } else if constexpr (std::is_signed_v<CounterType>) {
            Base = atomicSub(Counter, (int32_t)Count);
        } else {
            Base = atomicAdd(Counter, Count);
        }
    }
    __syncthreads();
    Slot = std::is_signed_v<CounterType> ? Base - Prefix - 1u : Base + Prefix;
    __syncthreads();
    return Slot;
}

template<typename GraphType>
GLOBAL
VOID
GraphCuIsAcyclicCoopKernel(
    _Inout_ GraphType *Graph
    )
{
    using EdgeType = typename GraphType::EdgeType;
    using Edge3Type = typename GraphType::Edge3Type;
    using OrderType = typename GraphType::OrderType;
    using VertexType = typename GraphType::VertexType;
    using Vertex3Type = typename GraphType::Vertex3Type;

    cg::grid_group Grid = cg::this_grid();
    const uint32_t Tid = GlobalThreadIndex();
    const uint32_t NumberOfVertices = Graph->NumberOfVertices;
    const uint32_t NumberOfKeys = Graph->NumberOfKeys;
    const bool Sparse = std::is_same_v<GraphType, GRAPH32> &&
                        GraphCuUseBitmaps(Graph);
    const bool SparseReset = Sparse && GraphCuUseSparseReset(Graph);
    auto *Vertices3 = (Vertex3Type *)Graph->Vertices3;
    const auto *Edges3 = (const Edge3Type *)Graph->Edges3;
    auto *Order = (OrderType *)Graph->Order;
    auto *Peeled = (VertexType *)Graph->PeeledVertices;
    auto *OrderIndex = (int32_t *)&Graph->OrderIndex;
    auto *Frontier = (uint32_t *)Graph->CuVertexLocks;
    const size_t Words = GraphCuBitmapWords(Graph);
    const auto *Many = Frontier + Words;
    auto *Residual = Frontier + 2 * Words;
    auto *Neighbors = Frontier + NumberOfVertices;
    auto *Counters = (uint32_t *)Graph->CuEdgeLocks;
    auto *LevelStarts = Counters + PH_CU_LEVEL_STARTS_OFFSET;
    uint32_t Count = NumberOfKeys;
    uint32_t Round = 0;
    uint32_t Previous = NumberOfKeys;
    uint32_t Current;
    size_t Stride = (size_t)gridDim.x * blockDim.x;
    bool Single = false;

    if (Tid == 0u) {
        Graph->Flags.Shrinking = TRUE;
        Counters[PH_CU_COUNTER_CACHE_VALID] = 1u;
        LevelStarts[0] = NumberOfKeys;
    }

    for (;;) {
        //
        // Alternate counts so clearing the next one cannot race readers
        // of the previous count. The claim barrier publishes the clear.
        //

        uint32_t *Next = Counters + (Round & 1u);
        size_t Base;
        const bool Classify = Sparse && Round == 0u;
        const bool ScanResidual = Sparse && Round == 1u;

        if (Tid == 0u) {
            *Next = 0u;
        }
        if (Classify) {
            Grid.sync();
        }

        //
        // Read a stable snapshot. Scan contiguous edges in round zero,
        // then only recheck vertices that reached degree one. If a vertex
        // lost its last edge in the same round, discard it here.
        //

        for (Base = (size_t)blockIdx.x * blockDim.x;
             Base < Count;
             Base += Stride) {
            const size_t Index = Base + threadIdx.x;
            VertexType Leaf = 0;
            EdgeType Edge = 0;
            uint32_t Neighbor = UINT32_MAX;
            bool Claim = false;
            uint32_t Slot;

            if (Index < Count && (Round == 0u || ScanResidual)) {
                const EdgeType Id = (EdgeType)(ScanResidual ?
                                               Residual[Index] : Index);
                const Edge3Type Pair = Edges3[Id];
                const VertexType A = Pair.Vertex1;
                const VertexType B = Pair.Vertex2;
                bool First;
                bool Second;
                bool PickFirst;

                if (Classify) {
                    First = (Many[A >> 5] & (1u << (A & 31u))) == 0;
                    Second = (Many[B >> 5] & (1u << (B & 31u))) == 0;
                    if (!First && !Second) {
                        if (SparseReset) {
                            //
                            // Several edges may store zero to one endpoint.
                            // Only residual endpoints are read in later
                            // rounds. The grid barrier precedes all adds.
                            //

                            using Word =
                                typename GraphType::AtomicVertex3CASType;
                            using Ref = cuda::atomic_ref<
                                Word, cuda::thread_scope_device>;
                            auto *Vertices = (Word *)Vertices3;
                            constexpr auto Relaxed =
                                cuda::memory_order_relaxed;

                            Ref(Vertices[A]).store(0, Relaxed);
                            Ref(Vertices[B]).store(0, Relaxed);
                        } else {
                            GraphCuAddEdge(Graph, Id, A);
                            GraphCuAddEdge(Graph, Id, B);
                        }
                    }
                } else {
                    First = Vertices3[A].Degree == 1;
                    Second = Vertices3[B].Degree == 1;
                }
                PickFirst = First && (!Second || A < B);
                Claim = First || Second;
                Leaf = PickFirst ? A : B;
                Edge = Id;
                if (!(First && Second)) {
                    Neighbor = PickFirst ? B : A;
                }
            } else if (Index < Count) {
                Leaf = (VertexType)Frontier[Index];
                if (Vertices3[Leaf].Degree == 1) {
                    Edge3Type Pair;
                    VertexType Other;
                    bool Both;

                    Edge = Vertices3[Leaf].Edges;
                    Pair = Edges3[Edge];
                    Other = (VertexType)(Pair.Vertex1 ^ Pair.Vertex2 ^ Leaf);
                    Both = Vertices3[Other].Degree == 1;
                    Claim = !Both || Leaf < Other;
                    if (!Both) {
                        Neighbor = Other;
                    }
                }
            }

            //
            // In an isolated pair only the smaller vertex claims the edge.
            // Its neighbor stays a zero-valued root. Cache the sentinel
            // instead of touching that root during removal and assignment.
            //

            Slot = GraphCuReserveSlots(OrderIndex, Claim);
            if (Claim) {
                Order[Slot] = (OrderType)Edge;
                Peeled[Slot] = Leaf;
                Neighbors[Slot] = Neighbor;
            }

            //
            // Only edges with two repeated endpoints survive round zero.
            // Record their edge IDs. Seen, Many and the residual list
            // fit in V words (N <= V/2).
            //

            if (Classify) {
                const bool Keep = Index < Count && !Claim;

                Slot = GraphCuReserveSlots(Next, Keep);
                if (Keep) {
                    Residual[Slot] = (uint32_t)Index;
                }
            }
        }
        if (Single) {
            __syncthreads();
        } else {
            Grid.sync();
        }

        //
        // Classification skips apply. Read the equivalent residual count
        // from this round's queue, since other blocks can already start
        // decrementing OrderIndex for the next round.
        //

        Current = Classify ? *Next : (uint32_t)*OrderIndex;
        if (Current == Previous) {
            break;
        }
        ++Round;
        if (Tid == 0u) {
            LevelStarts[Round] = Current;
        }
        if (Current == 0u) {
            break;
        }

        if (Classify) {
            //
            // Round one scans the remaining edges before switching to
            // vertices. Only these edges enter the incidence table.
            //

            if (SparseReset) {
                //
                // The preceding grid barrier publishes all zero stores,
                // including repeated endpoints. Finish incidence updates
                // before scanning the residual in the next round.
                //

                for (Base = (size_t)Tid; Base < Current; Base += Stride) {
                    const EdgeType Id = (EdgeType)Residual[Base];
                    const Edge3Type Pair = Edges3[Id];

                    GraphCuAddEdge(Graph, Id, Pair.Vertex1);
                    GraphCuAddEdge(Graph, Id, Pair.Vertex2);
                }
                Grid.sync();
            }
            Count = Current;
            Previous = Current;
            continue;
        }

        //
        // All readers of Frontier have finished.
        // A peeled leaf has no live incident edges and is never read again.
        //

        for (Base = Current + (size_t)blockIdx.x * blockDim.x;
             Base < Previous;
             Base += Stride) {
            const size_t Offset = Base + threadIdx.x;
            uint32_t Neighbor = UINT32_MAX;
            bool Push = false;
            uint32_t Slot;

            if (Offset < Previous) {
                Neighbor = Neighbors[Offset];
                if (Neighbor != UINT32_MAX) {
                    Push = GraphCuRemoveIncidentEdge<GraphType>(
                        &Vertices3[Neighbor], (EdgeType)Order[Offset]);
                }
            }

            Slot = GraphCuReserveSlots(Next, Push);
            if (Push) {
                Frontier[Slot] = Neighbor;
            }
        }
        if (Single) {
            __syncthreads();
        } else {
            Grid.sync();
        }

        Count = *Next;
        if (Count == 0u) {
            break;
        }
        Previous = Current;

        //
        // Each candidate can enqueue at most one neighbor. Once the queue
        // fits in one block it stays there. Retire the rest of the grid
        // together and use only block barriers from this point on.
        //

        if (!Single && Count <= blockDim.x) {
            Grid.sync();
            if (blockIdx.x != 0u) {
                return;
            }
            Single = true;
            Stride = blockDim.x;
        }
    }

    if (Tid == 0u) {
        Counters[PH_CU_COUNTER_ROUND_COUNT] = Round;
        Graph->DeletedEdgeCount = NumberOfKeys - Current;
        Graph->CuIsAcyclicPhase1Attempts = Round;
        if (Current == 0u) {
            Graph->Flags.IsAcyclic = TRUE;
        }
    }
}

//
// Multi-launch fallback kernels for devices without cudaLaunchCooperativeKernel.
//

template<typename GraphType>
GLOBAL
VOID
GraphCuPeelInitKernel(
    _Inout_ GraphType *Graph
    )
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t *Counters = (uint32_t *)Graph->CuEdgeLocks;
        uint32_t *LevelStarts = Counters + PH_CU_LEVEL_STARTS_OFFSET;
        Graph->Flags.Shrinking = TRUE;
        Counters[PH_CU_COUNTER_CACHE_VALID] = 0u;
        Counters[PH_CU_COUNTER_NEXT_FRONTIER] = 0u;
        Counters[PH_CU_COUNTER_CURR_FRONTIER] = 0u;
        Counters[PH_CU_COUNTER_ROUND_COUNT] = 0u;
        Counters[PH_CU_COUNTER_PREV_ORDER] = Graph->NumberOfKeys;
        LevelStarts[0] = Graph->NumberOfKeys;
    }
}

template<typename GraphType>
GLOBAL
VOID
GraphCuPeelScanAllKernel(
    _Inout_ GraphType *Graph
    )
{
    using Edge3Type = typename GraphType::Edge3Type;
    using OrderType = typename GraphType::OrderType;
    using VertexType = typename GraphType::VertexType;
    using Vertex3Type = typename GraphType::Vertex3Type;

    const uint32_t Tid = GlobalThreadIndex();
    const uint32_t Stride = gridDim.x * blockDim.x;
    const uint32_t NumberOfVertices = Graph->NumberOfVertices;
    const auto *Vertices3 = (const Vertex3Type *)Graph->Vertices3;
    const auto *Edges3 = (const Edge3Type *)Graph->Edges3;
    auto *Order = (OrderType *)Graph->Order;
    auto *Peeled = (VertexType *)Graph->PeeledVertices;
    int32_t *OrderIndexAddr = (int32_t *)&Graph->OrderIndex;
    size_t Vertex;

    for (Vertex = Tid; Vertex < NumberOfVertices; Vertex += Stride) {
        GraphCuTryClaimLeafVertex<GraphType>(Vertices3,
                                             Edges3,
                                             OrderIndexAddr,
                                             Order,
                                             Peeled,
                                             Vertex);
    }
}

template<typename GraphType>
GLOBAL
VOID
GraphCuPeelScanFrontierKernel(
    _Inout_ GraphType *Graph,
    _In_ const uint32_t *Frontier,
    _In_ uint32_t FrontierCount
    )
{
    using Edge3Type = typename GraphType::Edge3Type;
    using OrderType = typename GraphType::OrderType;
    using VertexType = typename GraphType::VertexType;
    using Vertex3Type = typename GraphType::Vertex3Type;

    const uint32_t Tid = GlobalThreadIndex();
    const uint32_t Stride = gridDim.x * blockDim.x;
    const auto *Vertices3 = (const Vertex3Type *)Graph->Vertices3;
    const auto *Edges3 = (const Edge3Type *)Graph->Edges3;
    auto *Order = (OrderType *)Graph->Order;
    auto *Peeled = (VertexType *)Graph->PeeledVertices;
    int32_t *OrderIndexAddr = (int32_t *)&Graph->OrderIndex;
    uint32_t Index;

    for (Index = Tid; Index < FrontierCount; Index += Stride) {
        GraphCuTryClaimLeafVertex<GraphType>(Vertices3,
                                             Edges3,
                                             OrderIndexAddr,
                                             Order,
                                             Peeled,
                                             Frontier[Index]);
    }
}

template<typename GraphType>
GLOBAL
VOID
GraphCuPeelApplyKernel(
    _Inout_ GraphType *Graph,
    _In_ int32_t NewOrder,
    _In_ int32_t PrevOrder,
    _Out_ uint32_t *NextFrontier
    )
{
    using EdgeType = typename GraphType::EdgeType;
    using Edge3Type = typename GraphType::Edge3Type;
    using OrderType = typename GraphType::OrderType;
    using VertexType = typename GraphType::VertexType;
    using Vertex3Type = typename GraphType::Vertex3Type;

    const uint32_t Tid = GlobalThreadIndex();
    const uint32_t Stride = gridDim.x * blockDim.x;
    auto *Vertices3 = (Vertex3Type *)Graph->Vertices3;
    const auto *Edges3 = (const Edge3Type *)Graph->Edges3;
    const auto *Order = (const OrderType *)Graph->Order;
    const auto *Peeled = (const VertexType *)Graph->PeeledVertices;
    uint32_t *Counters = (uint32_t *)Graph->CuEdgeLocks;
    int32_t OrderOffset;

    for (OrderOffset = NewOrder + (int32_t)Tid;
         OrderOffset < PrevOrder;
         OrderOffset += (int32_t)Stride)
    {
        const EdgeType Edge = (EdgeType)Order[OrderOffset];
        const VertexType Leaf = Peeled[OrderOffset];
        const Edge3Type Pair = Edges3[Edge];
        const VertexType Neighbor =
            (VertexType)(Pair.Vertex1 ^ Pair.Vertex2 ^ Leaf);
        Vertex3Type ZeroVtx;

        ZeroVtx.Combined.AsLargestIntegral = 0;
        Vertices3[Leaf] = ZeroVtx;

        GraphCuPeelNeighborVertex<GraphType>(
            Vertices3,
            Neighbor,
            Edge,
            NextFrontier,
            &Counters[PH_CU_COUNTER_NEXT_FRONTIER]);
    }
}

//
// Cap single-block non-cooperative peel/assign kernels at 512 threads with
// explicit __launch_bounds__ so per-block register pressure stays comfortably
// below the 65,536-register SM limit across all CUDA architectures (including
// SM 89 where peeling uses ~65-66 registers/thread).
//

#define PH_CU_SINGLE_BLOCK_MAX_VERTICES 262144u
#define PH_CU_SINGLE_BLOCK_THREADS      512u

template<typename GraphType>
GLOBAL
__launch_bounds__(PH_CU_SINGLE_BLOCK_THREADS)
VOID
GraphCuIsAcyclicSingleBlockKernel(
    _Inout_ GraphType *Graph
    )
{
    using EdgeType = typename GraphType::EdgeType;
    using Edge3Type = typename GraphType::Edge3Type;
    using OrderType = typename GraphType::OrderType;
    using VertexType = typename GraphType::VertexType;
    using Vertex3Type = typename GraphType::Vertex3Type;

    const uint32_t Tid = threadIdx.x;
    const uint32_t Stride = blockDim.x;
    const uint32_t NumberOfVertices = Graph->NumberOfVertices;
    const uint32_t NumberOfKeys = Graph->NumberOfKeys;

    auto *Vertices3 = (Vertex3Type *)Graph->Vertices3;
    const auto *Edges3 = (const Edge3Type *)Graph->Edges3;
    auto *Order = (OrderType *)Graph->Order;
    auto *Peeled = (VertexType *)Graph->PeeledVertices;
    int32_t *OrderIndexAddr = (int32_t *)&Graph->OrderIndex;

    uint32_t *FrontierA = (uint32_t *)Graph->CuVertexLocks;
    uint32_t *FrontierB = FrontierA + NumberOfVertices;
    uint32_t *Counters = (uint32_t *)Graph->CuEdgeLocks;
    uint32_t *LevelStarts = Counters + PH_CU_LEVEL_STARTS_OFFSET;
    uint32_t *CurrFrontier = FrontierA;
    uint32_t *NextFrontier = FrontierB;
    uint32_t Vertex;
    int32_t OrderOffset;
    uint32_t Index;

    if (Tid == 0u) {
        Graph->Flags.Shrinking = TRUE;
        Counters[PH_CU_COUNTER_CACHE_VALID] = 0u;
        Counters[PH_CU_COUNTER_NEXT_FRONTIER] = 0u;
        Counters[PH_CU_COUNTER_CURR_FRONTIER] = 0u;
        Counters[PH_CU_COUNTER_ROUND_COUNT] = 0u;
        Counters[PH_CU_COUNTER_PREV_ORDER] = NumberOfKeys;
        LevelStarts[0] = NumberOfKeys;
    }
    __syncthreads();

    for (Vertex = Tid; Vertex < NumberOfVertices; Vertex += Stride) {
        GraphCuTryClaimLeafVertex<GraphType>(Vertices3,
                                             Edges3,
                                             OrderIndexAddr,
                                             Order,
                                             Peeled,
                                             Vertex);
    }
    __syncthreads();

    for (;;) {
        const int32_t PrevOrder = (int32_t)Counters[PH_CU_COUNTER_PREV_ORDER];
        const int32_t NewOrder = *(const volatile int32_t *)OrderIndexAddr;
        uint32_t NextCount;
        uint32_t *SwapFrontier;

        if (NewOrder >= PrevOrder) {
            break;
        }

        if (Tid == 0u) {
            const uint32_t Round = Counters[PH_CU_COUNTER_ROUND_COUNT];
            LevelStarts[Round + 1u] = (uint32_t)(NewOrder > 0 ? NewOrder : 0);
            Counters[PH_CU_COUNTER_ROUND_COUNT] = Round + 1u;
            Counters[PH_CU_COUNTER_NEXT_FRONTIER] = 0u;
        }

        if (NewOrder <= 0) {
            __syncthreads();
            break;
        }

        __syncthreads();

        for (OrderOffset = NewOrder + (int32_t)Tid;
             OrderOffset < PrevOrder;
             OrderOffset += (int32_t)Stride)
        {
            const EdgeType Edge = (EdgeType)Order[OrderOffset];
            const VertexType Leaf = Peeled[OrderOffset];
            const Edge3Type Pair = Edges3[Edge];
            const VertexType Neighbor =
                (VertexType)(Pair.Vertex1 ^ Pair.Vertex2 ^ Leaf);
            Vertex3Type ZeroVtx;

            ZeroVtx.Combined.AsLargestIntegral = 0;
            Vertices3[Leaf] = ZeroVtx;

            GraphCuPeelNeighborVertex<GraphType>(
                Vertices3,
                Neighbor,
                Edge,
                NextFrontier,
                &Counters[PH_CU_COUNTER_NEXT_FRONTIER]);
        }

        __syncthreads();

        NextCount = Counters[PH_CU_COUNTER_NEXT_FRONTIER];
        if (Tid == 0u) {
            Counters[PH_CU_COUNTER_PREV_ORDER] = (uint32_t)NewOrder;
            Counters[PH_CU_COUNTER_CURR_FRONTIER] = NextCount;
        }

        if (NextCount == 0u) {
            __syncthreads();
            break;
        }

        SwapFrontier = CurrFrontier;
        CurrFrontier = NextFrontier;
        NextFrontier = SwapFrontier;

        __syncthreads();

        for (Index = Tid; Index < NextCount; Index += Stride) {
            GraphCuTryClaimLeafVertex<GraphType>(Vertices3,
                                                 Edges3,
                                                 OrderIndexAddr,
                                                 Order,
                                                 Peeled,
                                                 CurrFrontier[Index]);
        }

        __syncthreads();
    }

    if (Tid == 0u) {
        int32_t FinalOrder = *(const volatile int32_t *)OrderIndexAddr;
        uint32_t Deleted;
        if (FinalOrder < 0) {
            FinalOrder = 0;
            *OrderIndexAddr = 0;
        }
        Deleted = NumberOfKeys - (uint32_t)FinalOrder;
        Graph->DeletedEdgeCount = Deleted;
        Graph->CuIsAcyclicPhase1Attempts = Counters[PH_CU_COUNTER_ROUND_COUNT];
        if (FinalOrder == 0) {
            Graph->Flags.IsAcyclic = TRUE;
        }
    }
}

#if CUDART_VERSION >= 12000

template<typename GraphType>
GLOBAL
VOID
GraphCuPeelAfterApplyDeviceKernel(
    _Inout_ GraphType *Graph,
    _In_ int32_t NewOrder,
    _In_ uint32_t CurrParity
    );

template<typename GraphType>
GLOBAL
VOID
GraphCuPeelAfterScanDeviceKernel(
    _Inout_ GraphType *Graph,
    _In_ uint32_t Parity
    )
{
    uint32_t *Counters;
    uint32_t *LevelStarts;
    uint32_t *FrontierA;
    uint32_t *NextFrontier;
    int32_t PrevOrder;
    int32_t NewOrder;
    int32_t FinalOrder;
    uint32_t Round;
    uint32_t ClampedOrder;
    uint32_t PeeledThisRound;
    uint32_t ApplyBlocks;

    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }

    Counters = (uint32_t *)Graph->CuEdgeLocks;
    LevelStarts = Counters + PH_CU_LEVEL_STARTS_OFFSET;
    PrevOrder = (int32_t)Counters[PH_CU_COUNTER_PREV_ORDER];
    NewOrder = *(const volatile int32_t *)&Graph->OrderIndex;

    if (NewOrder >= PrevOrder) {
        FinalOrder = (NewOrder < 0) ? 0 : NewOrder;
        Graph->OrderIndex = FinalOrder;
        Graph->DeletedEdgeCount = Graph->NumberOfKeys - (uint32_t)FinalOrder;
        Graph->CuIsAcyclicPhase1Attempts = Counters[PH_CU_COUNTER_ROUND_COUNT];
        if (FinalOrder == 0) {
            Graph->Flags.IsAcyclic = TRUE;
        }
        return;
    }

    Round = Counters[PH_CU_COUNTER_ROUND_COUNT];
    ClampedOrder = (uint32_t)(NewOrder > 0 ? NewOrder : 0);
    LevelStarts[Round + 1u] = ClampedOrder;
    Counters[PH_CU_COUNTER_ROUND_COUNT] = Round + 1u;

    if (NewOrder <= 0) {
        Graph->OrderIndex = 0;
        Graph->DeletedEdgeCount = Graph->NumberOfKeys;
        Graph->CuIsAcyclicPhase1Attempts = Round + 1u;
        Graph->Flags.IsAcyclic = TRUE;
        return;
    }

    Counters[PH_CU_COUNTER_NEXT_FRONTIER] = 0u;
    FrontierA = (uint32_t *)Graph->CuVertexLocks;
    NextFrontier =
        (Parity == 0u) ? (FrontierA + Graph->NumberOfVertices) : FrontierA;

    PeeledThisRound = (uint32_t)(PrevOrder - NewOrder);
    ApplyBlocks = (PeeledThisRound + 255u) / 256u;
    if (ApplyBlocks == 0u) {
        ApplyBlocks = 1u;
    }
    if (ApplyBlocks > 4096u) {
        ApplyBlocks = 4096u;
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 350)
    GraphCuPeelApplyKernel<GraphType>
        <<<ApplyBlocks, 256u, 0, cudaStreamTailLaunch>>>(
            Graph,
            NewOrder,
            PrevOrder,
            NextFrontier);
    GraphCuPeelAfterApplyDeviceKernel<GraphType>
        <<<1u, 1u, 0, cudaStreamTailLaunch>>>(
            Graph,
            NewOrder,
            Parity ^ 1u);
#endif
}

template<typename GraphType>
GLOBAL
VOID
GraphCuPeelAfterApplyDeviceKernel(
    _Inout_ GraphType *Graph,
    _In_ int32_t NewOrder,
    _In_ uint32_t CurrParity
    )
{
    uint32_t *Counters;
    uint32_t *FrontierA;
    const uint32_t *CurrFrontier;
    uint32_t NextCount;
    uint32_t ScanBlocks;
    int32_t FinalOrder;

    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }

    Counters = (uint32_t *)Graph->CuEdgeLocks;
    NextCount = Counters[PH_CU_COUNTER_NEXT_FRONTIER];

    Counters[PH_CU_COUNTER_PREV_ORDER] = (uint32_t)NewOrder;
    Counters[PH_CU_COUNTER_CURR_FRONTIER] = NextCount;

    if (NextCount == 0u) {
        FinalOrder = (NewOrder < 0) ? 0 : NewOrder;
        Graph->OrderIndex = FinalOrder;
        Graph->DeletedEdgeCount = Graph->NumberOfKeys - (uint32_t)FinalOrder;
        Graph->CuIsAcyclicPhase1Attempts = Counters[PH_CU_COUNTER_ROUND_COUNT];
        if (FinalOrder == 0) {
            Graph->Flags.IsAcyclic = TRUE;
        }
        return;
    }

    FrontierA = (uint32_t *)Graph->CuVertexLocks;
    CurrFrontier =
        (CurrParity == 0u) ? FrontierA : (FrontierA + Graph->NumberOfVertices);

    ScanBlocks = (NextCount + 255u) / 256u;
    if (ScanBlocks == 0u) {
        ScanBlocks = 1u;
    }
    if (ScanBlocks > 4096u) {
        ScanBlocks = 4096u;
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 350)
    GraphCuPeelScanFrontierKernel<GraphType>
        <<<ScanBlocks, 256u, 0, cudaStreamTailLaunch>>>(
            Graph,
            CurrFrontier,
            NextCount);
    GraphCuPeelAfterScanDeviceKernel<GraphType>
        <<<1u, 1u, 0, cudaStreamTailLaunch>>>(
            Graph,
            CurrParity);
#endif
}

#endif // CUDART_VERSION >= 12000

template<typename GraphType>
GLOBAL
VOID
GraphCuAssignCoopKernel(
    _Inout_ GraphType *Graph
    )
{
    using AssignedType = typename GraphType::AssignedType;
    using Edge3Type = typename GraphType::Edge3Type;
    using EdgeType = typename GraphType::EdgeType;
    using OrderType = typename GraphType::OrderType;
    using VertexType = typename GraphType::VertexType;

    cg::grid_group Grid = cg::this_grid();
    const uint32_t Tid = GlobalThreadIndex();
    const size_t Stride = (size_t)gridDim.x * blockDim.x;
    const uint32_t NumberOfVertices = Graph->NumberOfVertices;
    const uint32_t EdgeMask = Graph->EdgeMask;

    auto *Assigned = (AssignedType *)Graph->Assigned;
    const auto *Edges3 = (const Edge3Type *)Graph->Edges3;
    const auto *Order = (const OrderType *)Graph->Order;
    const auto *Peeled = (const VertexType *)Graph->PeeledVertices;
    const uint32_t *Counters = (const uint32_t *)Graph->CuEdgeLocks;
    const uint32_t *LevelStarts = Counters + PH_CU_LEVEL_STARTS_OFFSET;
    const uint32_t RoundCount = Counters[PH_CU_COUNTER_ROUND_COUNT];
    const auto *Neighbors =
        (const uint32_t *)Graph->CuVertexLocks + NumberOfVertices;
    const bool UseCache = Counters[PH_CU_COUNTER_CACHE_VALID] != 0;
    bool PreviousSingle = false;
    size_t Vertex;
    int32_t Round;
    size_t Offset;

    for (Vertex = Tid; Vertex < NumberOfVertices; Vertex += Stride) {
        Assigned[Vertex] = (AssignedType)INITIAL_ASSIGNMENT_VALUE;
    }

    for (Round = (int32_t)RoundCount - 1; Round >= 0; --Round) {
        const uint32_t Start = LevelStarts[Round + 1];
        const uint32_t End = LevelStarts[Round];
        const bool Single = End - Start <= blockDim.x;

        //
        // Synchronize after zeroing and on both sides of a grid-wide
        // level. Block zero handles consecutive small levels by itself.
        //

        if (!Single || !PreviousSingle) {
            Grid.sync();
        }
        PreviousSingle = Single;
        if (Single && blockIdx.x != 0u) {
            continue;
        }
        for (Offset = (size_t)Start + Tid;
             Offset < End;
             Offset += Single ? blockDim.x : Stride) {
            const EdgeType Edge = (EdgeType)Order[Offset];
            const VertexType Leaf = Peeled[Offset];
            uint32_t Neighbor;
            uint32_t OtherValue;

            if (UseCache) {
                Neighbor = Neighbors[Offset];
            } else {
                const Edge3Type Pair = Edges3[Edge];

                Neighbor = Pair.Vertex1 ^ Pair.Vertex2 ^ Leaf;
            }
            OtherValue = Neighbor == UINT32_MAX ? 0u :
                         (uint32_t)Assigned[Neighbor];
            Assigned[Leaf] = (AssignedType)(((uint32_t)Edge - OtherValue) &
                                             EdgeMask);
        }
        if (Single) {
            __syncthreads();
        }
    }
}

template<typename GraphType>
GLOBAL
__launch_bounds__(PH_CU_SINGLE_BLOCK_THREADS)
VOID
GraphCuAssignSingleBlockKernel(
    _Inout_ GraphType *Graph
    )
{
    using AssignedType = typename GraphType::AssignedType;
    using Edge3Type = typename GraphType::Edge3Type;
    using EdgeType = typename GraphType::EdgeType;
    using OrderType = typename GraphType::OrderType;
    using VertexType = typename GraphType::VertexType;

    const uint32_t Tid = threadIdx.x;
    const uint32_t Stride = blockDim.x;
    const uint32_t NumberOfVertices = Graph->NumberOfVertices;
    const uint32_t EdgeMask = Graph->EdgeMask;

    auto *Assigned = (AssignedType *)Graph->Assigned;
    const auto *Edges3 = (const Edge3Type *)Graph->Edges3;
    const auto *Order = (const OrderType *)Graph->Order;
    const auto *Peeled = (const VertexType *)Graph->PeeledVertices;
    const uint32_t *Counters = (const uint32_t *)Graph->CuEdgeLocks;
    const uint32_t *LevelStarts = Counters + PH_CU_LEVEL_STARTS_OFFSET;
    const uint32_t RoundCount = Counters[PH_CU_COUNTER_ROUND_COUNT];
    uint32_t Vertex;
    int32_t Round;
    uint32_t OrderOffset;

    for (Vertex = Tid; Vertex < NumberOfVertices; Vertex += Stride) {
        Assigned[Vertex] = (AssignedType)INITIAL_ASSIGNMENT_VALUE;
    }
    __syncthreads();

    for (Round = (int32_t)RoundCount - 1; Round >= 0; --Round) {
        const uint32_t Start = LevelStarts[Round + 1];
        const uint32_t End = LevelStarts[Round];
        for (OrderOffset = Start + Tid; OrderOffset < End; OrderOffset += Stride) {
            const EdgeType Edge = (EdgeType)Order[OrderOffset];
            const VertexType Leaf = Peeled[OrderOffset];
            const Edge3Type Pair = Edges3[Edge];
            const VertexType Neighbor =
                (VertexType)(Pair.Vertex1 ^ Pair.Vertex2 ^ Leaf);
            const uint32_t Value =
                ((uint32_t)Edge - (uint32_t)Assigned[Neighbor]) & EdgeMask;
            Assigned[Leaf] = (AssignedType)Value;
        }
        __syncthreads();
    }
}

template<typename GraphType>
GLOBAL
VOID
GraphCuAssignLevelKernel(
    _Inout_ GraphType *Graph,
    _In_ uint32_t Start,
    _In_ uint32_t End
    )
{
    using AssignedType = typename GraphType::AssignedType;
    using Edge3Type = typename GraphType::Edge3Type;
    using EdgeType = typename GraphType::EdgeType;
    using OrderType = typename GraphType::OrderType;
    using VertexType = typename GraphType::VertexType;

    const uint32_t Tid = GlobalThreadIndex();
    const uint32_t Stride = gridDim.x * blockDim.x;
    const uint32_t EdgeMask = Graph->EdgeMask;

    auto *Assigned = (AssignedType *)Graph->Assigned;
    const auto *Edges3 = (const Edge3Type *)Graph->Edges3;
    const auto *Order = (const OrderType *)Graph->Order;
    const auto *Peeled = (const VertexType *)Graph->PeeledVertices;
    uint32_t OrderOffset;

    for (OrderOffset = Start + Tid; OrderOffset < End; OrderOffset += Stride) {
        const EdgeType Edge = (EdgeType)Order[OrderOffset];
        const VertexType Leaf = Peeled[OrderOffset];
        const Edge3Type Pair = Edges3[Edge];
        const VertexType Neighbor =
            (VertexType)(Pair.Vertex1 ^ Pair.Vertex2 ^ Leaf);
        const uint32_t Value =
            ((uint32_t)Edge - (uint32_t)Assigned[Neighbor]) & EdgeMask;
        Assigned[Leaf] = (AssignedType)Value;
    }
}

#if CUDART_VERSION >= 12000

template<typename GraphType>
GLOBAL
VOID
GraphCuAssignWaveDeviceKernel(
    _Inout_ GraphType *Graph,
    _In_ int32_t Round
    )
{
    const uint32_t *Counters;
    const uint32_t *LevelStarts;
    uint32_t RoundCount;
    uint32_t Start;
    uint32_t End;
    uint32_t AssignBlocks;

    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }

    Counters = (const uint32_t *)Graph->CuEdgeLocks;
    LevelStarts = Counters + PH_CU_LEVEL_STARTS_OFFSET;

    if (Round < 0) {
        RoundCount = Counters[PH_CU_COUNTER_ROUND_COUNT];
        if (RoundCount == 0u) {
            return;
        }
        Round = (int32_t)RoundCount - 1;
    }

    while (Round >= 0 && LevelStarts[Round] <= LevelStarts[Round + 1]) {
        --Round;
    }

    if (Round < 0) {
        return;
    }

    Start = LevelStarts[Round + 1];
    End = LevelStarts[Round];
    AssignBlocks = ((End - Start) + 255u) / 256u;
    if (AssignBlocks == 0u) {
        AssignBlocks = 1u;
    }
    if (AssignBlocks > 4096u) {
        AssignBlocks = 4096u;
    }

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 350)
    GraphCuAssignLevelKernel<GraphType>
        <<<AssignBlocks, 256u, 0, cudaStreamTailLaunch>>>(
            Graph,
            Start,
            End);
    if (Round > 0) {
        GraphCuAssignWaveDeviceKernel<GraphType>
            <<<1u, 1u, 0, cudaStreamTailLaunch>>>(
                Graph,
                Round - 1);
    }
#endif
}

#endif // CUDART_VERSION >= 12000

HOST
static
BOOLEAN
IsEnvFlagEnabled(
    _In_ const char *Name
    )
{
    const char *Value = std::getenv(Name);
    return (Value != nullptr && Value[0] != '\0' && Value[0] != '0')
               ? TRUE
               : FALSE;
}

template<typename GraphType>
HOST
static
HRESULT
GraphCuRunIsAcyclicMultiLaunch(
    _In_ PGRAPH HostGraph,
    _In_ GraphType *DeviceGraph,
    _In_ CUstream_st *Stream
    )
{
    const uint32_t NumberOfVertices = HostGraph->NumberOfVertices;
    const uint32_t NumberOfKeys = HostGraph->NumberOfKeys;
    const BOOLEAN ForceHostWaveLoop =
        IsEnvFlagEnabled("PH_FORCE_CUDA_HOST_WAVE_LOOP");
    const BOOLEAN ForceTailLaunch =
        IsEnvFlagEnabled("PH_FORCE_CUDA_TAIL_LAUNCH_PEEL");
    const ULONG Threads = 256u;
    uint32_t *FrontierA;
    uint32_t *FrontierB;
    uint32_t *Counters;
    uint32_t *LevelStarts;
    uint32_t *CurrFrontier;
    uint32_t *NextFrontier;
    ULONG Blocks;
    int32_t PrevOrder;
    int32_t NewOrder;
    uint32_t NextCount;
    uint32_t RoundCount;
    PGRAPH Staging = HostGraph->CuDeviceGraphStaging;

    (void)cudaGetLastError();

    if constexpr (std::is_same_v<GraphType, GRAPH32>) {
        if (GraphCuUseBitmaps(HostGraph)) {
            //
            // This path scans vertices instead of edges. Build the complete
            // incidence table before either frontier overwrites the bitmaps.
            // GraphCuReset clears a newly loaded graph and never skips
            // the clear after a peel with a CPU oracle. Only a sparse
            // retry without the oracle can retain stale incidences. Check
            // the global attempt as well in case ThreadAttempt wrapped.
            //

            if (GraphCuUseSparseReset(HostGraph) && !HostGraph->CpuGraph &&
                (HostGraph->ThreadAttempt != 1 ||
                 HostGraph->Attempt > UINT32_MAX)) {
                CUDA_CALL(cudaMemsetAsync(HostGraph->CuDeviceVertices3,
                                          0,
                                          sizeof(VERTEX3) * NumberOfVertices,
                                          Stream));
            }
            Blocks = (NumberOfKeys + Threads - 1u) / Threads;
            GraphCuAddHashedKeysKernel<GRAPH32>
                <<<Blocks, Threads, 0, Stream>>>(DeviceGraph);
            CUDA_CALL(cudaPeekAtLastError());
        }
    }

    if (!ForceHostWaveLoop &&
        !ForceTailLaunch &&
        NumberOfVertices <= PH_CU_SINGLE_BLOCK_MAX_VERTICES) {
        GraphCuIsAcyclicSingleBlockKernel<GraphType>
            <<<1u, PH_CU_SINGLE_BLOCK_THREADS, 0, Stream>>>(DeviceGraph);
        CUDA_CALL(cudaPeekAtLastError());
        return S_OK;
    }

#if CUDART_VERSION >= 12000
    if (!ForceHostWaveLoop) {
        Blocks = (ULONG)(((size_t)NumberOfVertices + Threads - 1u) / Threads);
        if (Blocks == 0u) {
            Blocks = 1u;
        }
        if (Blocks > 4096u) {
            Blocks = 4096u;
        }
        GraphCuPeelInitKernel<GraphType><<<1u, 1u, 0, Stream>>>(DeviceGraph);
        CUDA_CALL(cudaPeekAtLastError());
        GraphCuPeelScanAllKernel<GraphType>
            <<<Blocks, Threads, 0, Stream>>>(DeviceGraph);
        CUDA_CALL(cudaPeekAtLastError());
        GraphCuPeelAfterScanDeviceKernel<GraphType>
            <<<1u, 1u, 0, Stream>>>(DeviceGraph, 0u);
        CUDA_CALL(cudaPeekAtLastError());
        return S_OK;
    }
#endif

    FrontierA = (uint32_t *)HostGraph->CuVertexLocks;
    FrontierB = FrontierA + NumberOfVertices;
    Counters = (uint32_t *)HostGraph->CuEdgeLocks;
    LevelStarts = Counters + PH_CU_LEVEL_STARTS_OFFSET;

    Blocks = (ULONG)(((size_t)NumberOfVertices + Threads - 1u) / Threads);
    if (Blocks == 0u) {
        Blocks = 1u;
    }
    if (Blocks > 2048u) {
        Blocks = 2048u;
    }

    GraphCuPeelInitKernel<GraphType><<<1u, 1u, 0, Stream>>>(DeviceGraph);
    CUDA_CALL(cudaPeekAtLastError());
    GraphCuPeelScanAllKernel<GraphType><<<Blocks, Threads, 0, Stream>>>(
        DeviceGraph);
    CUDA_CALL(cudaPeekAtLastError());

    PrevOrder = (int32_t)NumberOfKeys;
    RoundCount = 0u;
    CurrFrontier = FrontierA;
    NextFrontier = FrontierB;

    for (;;) {
        uint32_t PeeledThisRound;
        uint32_t *SwapFrontier;
        ULONG ApplyBlocks;
        ULONG ScanBlocks;

        CUDA_CALL(cudaMemcpyAsync((PVOID)&Staging->OrderIndex,
                                  (const void *)&DeviceGraph->OrderIndex,
                                  sizeof(NewOrder),
                                  cudaMemcpyDeviceToHost,
                                  Stream));
        CUDA_CALL(cudaStreamSynchronize(Stream));

        NewOrder = Staging->OrderIndex;
        if (NewOrder >= PrevOrder) {
            break;
        }

        Staging->OrderIndex = NewOrder > 0 ? NewOrder : 0;
        CUDA_CALL(cudaMemcpyAsync(&LevelStarts[RoundCount + 1u],
                                  (const void *)&Staging->OrderIndex,
                                  sizeof(Staging->OrderIndex),
                                  cudaMemcpyHostToDevice,
                                  Stream));
        RoundCount++;

        if (NewOrder <= 0) {
            PrevOrder = 0;
            break;
        }

        CUDA_CALL(cudaMemsetAsync(&Counters[PH_CU_COUNTER_NEXT_FRONTIER],
                                  0,
                                  sizeof(uint32_t),
                                  Stream));

        PeeledThisRound = (uint32_t)(PrevOrder - NewOrder);
        ApplyBlocks = (PeeledThisRound + Threads - 1u) / Threads;
        if (ApplyBlocks == 0u) {
            ApplyBlocks = 1u;
        }
        if (ApplyBlocks > 2048u) {
            ApplyBlocks = 2048u;
        }

        GraphCuPeelApplyKernel<GraphType><<<ApplyBlocks, Threads, 0, Stream>>>(
            DeviceGraph,
            NewOrder,
            PrevOrder,
            NextFrontier);
        CUDA_CALL(cudaPeekAtLastError());

        CUDA_CALL(cudaMemcpyAsync(&Staging->CuIsAcyclicPhase1Attempts,
                                  &Counters[PH_CU_COUNTER_NEXT_FRONTIER],
                                  sizeof(NextCount),
                                  cudaMemcpyDeviceToHost,
                                  Stream));
        CUDA_CALL(cudaStreamSynchronize(Stream));

        NextCount = Staging->CuIsAcyclicPhase1Attempts;
        PrevOrder = NewOrder;
        if (NextCount == 0u) {
            break;
        }

        SwapFrontier = CurrFrontier;
        CurrFrontier = NextFrontier;
        NextFrontier = SwapFrontier;

        ScanBlocks = (NextCount + Threads - 1u) / Threads;
        if (ScanBlocks == 0u) {
            ScanBlocks = 1u;
        }
        if (ScanBlocks > 2048u) {
            ScanBlocks = 2048u;
        }
        GraphCuPeelScanFrontierKernel<GraphType>
            <<<ScanBlocks, Threads, 0, Stream>>>(
                DeviceGraph,
                CurrFrontier,
                NextCount);
        CUDA_CALL(cudaPeekAtLastError());
    }

    Staging->DeletedEdgeCount =
        NumberOfKeys - (uint32_t)(PrevOrder > 0 ? PrevOrder : 0);
    Staging->CuIsAcyclicPhase1Attempts = RoundCount;
    CUDA_CALL(cudaMemcpyAsync(&Counters[PH_CU_COUNTER_ROUND_COUNT],
                              &Staging->CuIsAcyclicPhase1Attempts,
                              sizeof(RoundCount),
                              cudaMemcpyHostToDevice,
                              Stream));
    CUDA_CALL(cudaMemcpyAsync((void *)&DeviceGraph->DeletedEdgeCount,
                              (const void *)&Staging->DeletedEdgeCount,
                              sizeof(Staging->DeletedEdgeCount),
                              cudaMemcpyHostToDevice,
                              Stream));
    CUDA_CALL(cudaMemcpyAsync((void *)&DeviceGraph->CuIsAcyclicPhase1Attempts,
                              &Staging->CuIsAcyclicPhase1Attempts,
                              sizeof(RoundCount),
                              cudaMemcpyHostToDevice,
                              Stream));
    CUDA_CALL(cudaStreamSynchronize(Stream));
    return S_OK;
}

template<typename GraphType>
HOST
static
HRESULT
GraphCuRunAssignMultiLaunch(
    _In_ PGRAPH HostGraph,
    _In_ GraphType *DeviceGraph,
    _In_ CUstream_st *Stream
    )
{
    const uint32_t NumberOfVertices = HostGraph->NumberOfVertices;
    const BOOLEAN ForceHostWaveLoop =
        IsEnvFlagEnabled("PH_FORCE_CUDA_HOST_WAVE_LOOP");
    const BOOLEAN ForceTailLaunch =
        IsEnvFlagEnabled("PH_FORCE_CUDA_TAIL_LAUNCH_PEEL");
    const ULONG Threads = 256u;
    const uint32_t *Counters;
    const uint32_t *DeviceLevelStarts;
    PGRAPH Staging = HostGraph->CuDeviceGraphStaging;
    uint32_t RoundCount;

    (void)cudaGetLastError();

    if (!ForceHostWaveLoop &&
        !ForceTailLaunch &&
        NumberOfVertices <= PH_CU_SINGLE_BLOCK_MAX_VERTICES) {
        GraphCuAssignSingleBlockKernel<GraphType>
            <<<1u, PH_CU_SINGLE_BLOCK_THREADS, 0, Stream>>>(DeviceGraph);
        CUDA_CALL(cudaPeekAtLastError());
        CUDA_CALL(cudaStreamSynchronize(Stream));
        return S_OK;
    }

#if CUDART_VERSION >= 12000
    if (!ForceHostWaveLoop) {
        CUDA_CALL(cudaMemsetAsync(HostGraph->CuDeviceAssigned,
                                  0,
                                  (size_t)HostGraph->Info->AssignedSizeInBytes,
                                  Stream));
        GraphCuAssignWaveDeviceKernel<GraphType>
            <<<1u, 1u, 0, Stream>>>(DeviceGraph, -1);
        CUDA_CALL(cudaPeekAtLastError());
        CUDA_CALL(cudaStreamSynchronize(Stream));
        return S_OK;
    }
#endif

    Counters = (const uint32_t *)HostGraph->CuEdgeLocks;
    DeviceLevelStarts = Counters + PH_CU_LEVEL_STARTS_OFFSET;

    CUDA_CALL(cudaMemsetAsync(HostGraph->CuDeviceAssigned,
                              0,
                              (size_t)HostGraph->Info->AssignedSizeInBytes,
                              Stream));
    CUDA_CALL(cudaMemcpyAsync(&Staging->CuIsAcyclicPhase1Attempts,
                              &Counters[PH_CU_COUNTER_ROUND_COUNT],
                              sizeof(RoundCount),
                              cudaMemcpyDeviceToHost,
                              Stream));
    CUDA_CALL(cudaStreamSynchronize(Stream));

    //
    // The forced host loop walks the levels backwards. Each chunk
    // includes both boundaries of every round. The descriptor upload
    // has completed and no later consumer needs its contents. Only
    // read back the bytes on the CPU after a successful stream wait.
    //

    RoundCount = Staging->CuIsAcyclicPhase1Attempts;
    while (RoundCount) {
        uint32_t HostLevels[257];
        const uint32_t Count = RoundCount > 256u ? 256u : RoundCount;
        const size_t Bytes = (Count + 1u) * sizeof(uint32_t);
        uint32_t Round;

        static_assert(sizeof(HostLevels) <= sizeof(*Staging));
        RoundCount -= Count;
        CUDA_CALL(cudaMemcpyAsync(Staging,
                                  DeviceLevelStarts + RoundCount,
                                  Bytes,
                                  cudaMemcpyDeviceToHost,
                                  Stream));
        CUDA_CALL(cudaStreamSynchronize(Stream));
        std::memcpy(HostLevels, Staging, Bytes);

        for (Round = Count; Round > 0; Round--) {
            const uint32_t Start = HostLevels[Round];
            const uint32_t End = HostLevels[Round - 1u];
            ULONG Blocks;
            if (End <= Start) {
                continue;
            }
            Blocks = ((End - Start) + Threads - 1u) / Threads;
            if (Blocks > 2048u) {
                Blocks = 2048u;
            }
            GraphCuAssignLevelKernel<GraphType><<<Blocks, Threads, 0, Stream>>>(
                DeviceGraph,
                Start,
                End);
            CUDA_CALL(cudaPeekAtLastError());
        }
    }

    CUDA_CALL(cudaStreamSynchronize(Stream));
    return S_OK;
}

template<typename GraphType, PERFECT_HASH_HASH_FUNCTION_ID HashId,
         PhCuGraphLayout Layout>
GLOBAL
VOID
GraphCuVerifyKernel(
    _In_ const __grid_constant__ PH_CU_HASH_SHAPE Shape,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) const typename GraphType::KeyType *Keys,
    _In_ const typename GraphType::AssignedType *Assigned,
    _In_ ULONG IndexMask,
    _Inout_ uint32_t *Failures,
    _In_ const __grid_constant__ GRAPH_SEEDS GraphSeeds
    )
{
    const size_t Stride = (size_t)gridDim.x * blockDim.x;
    size_t Index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    //
    // Avoid an unrolled remainder loop and its 64-bit trip count divide.
    //

#pragma unroll 1
    for (; Index < NumberOfKeys; Index += Stride) {
        const auto Hash = GraphCuHashKey<GraphType, HashId, Layout>(
            &Shape, Keys[Index], GraphSeeds);

        if ((Layout == PhCuGraphLayout::ClassicPow2 &&
             Hash.Vertex1 == Hash.Vertex2) ||
            (((uint32_t)Assigned[Hash.Vertex1] +
              (uint32_t)Assigned[Hash.Vertex2]) & IndexMask) != Index) {
            const auto Group = cg::coalesced_threads();

            if (Group.thread_rank() == 0u) {
                atomicAdd(Failures, (uint32_t)Group.size());
            }
        }
    }
}

//
// Only these synchronous rejections allow a retry on the fallback path.
// Clear the rejected launch before the caller submits more work.
//

HOST
static
HRESULT
GraphCuCheckCooperativeLaunch(
    _In_ cudaError_t LaunchErr
    )
{
    if (LaunchErr == cudaErrorCooperativeLaunchTooLarge ||
        LaunchErr == cudaErrorNotSupported) {
        (void)cudaGetLastError();
        return PH_E_NOT_IMPLEMENTED;
    }
    CUDA_CALL(LaunchErr);
    return S_OK;
}

template<typename GraphType>
static
HRESULT
GraphCuTryLaunchCoopGraphKernel(
    _In_ PVOID KernelFn,
    _In_ ULONG WorkItems,
    _In_ GraphType *DeviceGraph,
    _In_ CUstream_st *Stream,
    _In_ BOOLEAN SyncStream
    )
{
    ULONG CoopBlocks = 0;
    ULONG CoopThreads = 0;
    GraphType *Arg = DeviceGraph;
    void *CoopArgs[] = { &Arg };
    cudaError_t LaunchErr;
    HRESULT CoopResult = GetCoopKernelConfig(KernelFn,
                                             WorkItems,
                                             CoopBlocks,
                                             CoopThreads);
    if (FAILED(CoopResult)) {
        return CoopResult;
    }

    LaunchErr = cudaLaunchCooperativeKernel(KernelFn,
                                            dim3(CoopBlocks),
                                            dim3(CoopThreads),
                                            CoopArgs,
                                            0,
                                            Stream);
    CoopResult = GraphCuCheckCooperativeLaunch(LaunchErr);
    if (FAILED(CoopResult)) {
        return CoopResult;
    }
    if (SyncStream) {
        CUDA_CALL(cudaStreamSynchronize(Stream));
    }
    return S_OK;
}

//
// Link64 is the ordinary solver. A host oracle or batch validation
// compares peel order and partial counts, so retain peeling for those
// runs and explicit launch diagnostics. The incidence array becomes a
// forest of 64-bit words. Narrow graphs use the second frontier pair.
// Status occupies unused level boundaries after the control counters.
//

#define PH_CU_LINK64_STATUS_SLOT 16u
#define PH_CU_LINK64_KEYS_SLOT   32u

static_assert(PH_CU_LINK64_STATUS_SLOT * sizeof(ULONG) +
              sizeof(PH_CU_LINK64_STATUS) <=
              PH_CU_LINK64_KEYS_SLOT * sizeof(ULONG),
              "The status block precedes the hot key staging range.");

static_assert(sizeof(VERTEX3) == sizeof(ULONGLONG),
              "The forest reuses the incidence array word for word.");
static_assert(MAX_NUMBER_OF_SEEDS == PH_CU_LINK64_MAX_SEEDS,
              "A request carries every graph seed.");

HOST
static
BOOLEAN
GraphCuUseLink64(
    _In_ PGRAPH Graph
    )
{
    static const bool Enabled = !std::getenv("PH_CUDA_LINK64") ||
                                IsEnvFlagEnabled("PH_CUDA_LINK64");
    PPH_CU_RUNTIME_CONTEXT Runtime;

    if (!Enabled || Graph->CpuGraph ||
        IsEnvFlagEnabled("PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK") ||
        !Graph->Info || Graph->Info->CuEdgeLocksSizeInBytes <
        (PH_CU_LINK64_KEYS_SLOT + (ULONGLONG)Graph->NumberOfKeys) *
        sizeof(ULONG) ||
        (IsUsingAssigned16(Graph) && Graph->Info->CuVertexLocksSizeInBytes <
         4ull * Graph->NumberOfVertices * sizeof(ULONG)) ||
        !Graph->CuDeviceVertices3 || !Graph->CuEdgeLocks) {
        return FALSE;
    }

    //
    // Older V3 hosts zero this reserved bit. Check it before accessing
    // the new retry and domain fields in the device context.
    // A wide graph on an older host can pass all the size checks.
    //

    Runtime = Graph->Context ? Graph->Context->CuRuntimeContext : NULL;
    if (!Runtime || !Runtime->Flags.HasLink64Context ||
        Runtime->ValidateBatch) {
        return FALSE;
    }

    //
    // A single space keeps its parent in 31 bits.
    //

    if (!IsGraphFastRange(Graph) &&
        Graph->Bank1Vertices != (Graph->NumberOfVertices >> 1u) &&
        Graph->NumberOfVertices > PH_CU_LINK64_MAX_SIGNED_VERTICES) {
        return FALSE;
    }
    return TRUE;
}

HOST
static
VOID
GraphCuInitializeLink64(
    _In_ PGRAPH Graph,
    _Out_ PH_CU_LINK64_REQUEST &Request
    )
{
    PPH_CU_DEVICE_CONTEXT Device = Graph->CuSolveContext->DeviceContext;
    ULONG Index;

    Request = {};
    Request.SizeOfStruct = sizeof(Request);
    Request.HashFunctionId = Graph->HashFunctionId;
    if (IsGraphFastRange(Graph)) {
        Request.Layout = PH_CU_LINK64_LAYOUT_FAST_RANGE;
    } else if (Graph->Bank1Vertices == (Graph->NumberOfVertices >> 1u)) {
        Request.Layout = PH_CU_LINK64_LAYOUT_BIPARTITE_POW2;
    } else {
        Request.Layout = PH_CU_LINK64_LAYOUT_CLASSIC_POW2;
    }
    Request.NumberOfKeys = Graph->NumberOfKeys;
    Request.NumberOfVertices = Graph->NumberOfVertices;
    Request.Bank1Vertices = Graph->Bank1Vertices;
    Request.VertexMask = Graph->VertexMask;
    Request.AssignedMask = Graph->EdgeMask;
    Request.AssignedBytes = IsUsingAssigned16(Graph) ? sizeof(USHORT) :
                                                        sizeof(ULONG);
    for (Index = 0; Index < PH_CU_LINK64_MAX_SEEDS; Index++) {
        Request.Seeds[Index] = Graph->GraphSeeds.Seeds[Index];
    }
    Request.Keys = (const ULONG *)Graph->DeviceKeys;
    Request.Link = IsUsingAssigned16(Graph) ?
        (PULONGLONG)Graph->CuVertexLocks + Graph->NumberOfVertices :
        (PULONGLONG)Graph->CuDeviceVertices3;
    Request.Assigned = Graph->CuDeviceAssigned;
    Request.Status = (PPH_CU_LINK64_STATUS)(
        &((uint32_t *)Graph->CuEdgeLocks)[PH_CU_LINK64_STATUS_SLOT]
    );
    Request.Stream = Graph->CuSolveContext->Stream;
    if (Device->Domain.NumberOfPartitions) {
        Request.Partitions = &Device->Domain;
        Request.MultiprocessorCount =
            Request.Partitions->Partitions[0].MultiprocessorCount;
    }
}

//
// A Q32 scale can be represented exactly by a MultiplyShiftRX seed
// when the maximum key bounds the product. Select the largest odd one
// that cannot wrap. Reject a skewed monotone bank by its excess degree.
// The actual graph still has to pass the ordinary cycle check.
//

HOST
static
VOID
GraphCuTryMonotoneBank(
    _Inout_ PGRAPH Graph
    )
{
    const ULONG *Keys = Graph->HostKeys;
    const ULONG Count = Graph->NumberOfKeys;
    const ULONG Range = Graph->Bank1Vertices;
    const ULONG Maximum = Keys[Count - 1];
    ULONG Scale;
    ULONG Index;
    ULONG Previous = UINT32_MAX;
    ULONG Degree = 0;
    ULONGLONG Moment = 0;

    if (Graph->HashFunctionId != PerfectHashHashMultiplyShiftRXFunctionId ||
        !Maximum) {
        return;
    }
    Scale = UINT32_MAX / Maximum;
    Scale -= !(Scale & 1u);
    for (Index = 0; Index < Count; Index++) {
        ULONG Vertex;

        if (Keys[Index] > Maximum || (Index && Keys[Index] < Keys[Index - 1])) {
            return;
        }
        Vertex = (ULONG)(((ULONGLONG)(Keys[Index] * Scale) * Range) >> 32);
        if (Vertex != Previous) {
            Degree = 0;
            Previous = Vertex;
        }
        Moment += 2ull * Degree++;
        if (Moment >= Graph->NumberOfVertices - Range) {
            return;
        }
    }
    Graph->Seeds[0] = Scale;
    if (IsEnvFlagEnabled("PH_CUDA_LINK64_TRACE")) {
        fprintf(stderr, "PH_CHM02_MONOTONE_BANK scale=%u\n", (unsigned)Scale);
    }
}

//
// A worker prepares at most one bank at a time. Refresh after a bounded
// number of retries even if the skew screen missed a difficult bank.
// Never suppress the current draw on a declined preparation.
//

EXTERN_C
HOST
HRESULT
GraphCuPrepareLink64V1(
    _Inout_ PGRAPH Graph,
    _Inout_ PPH_CU_LINK64_RETRY Retry
    )
{
    PH_CU_LINK64_REQUEST Request;
    PH_CU_LINK64_STATUS Status;
    HRESULT Result;

    if (!GraphCuUseLink64(Graph) ||
        (!IsGraphFastRange(Graph) &&
         !Graph->Context->Table->State.UsingBipartite)) {
        return S_OK;
    }
    if (Graph->ThreadAttempt == 1 && Graph->Context->KeysSubset) {
        GraphCuTryMonotoneBank(Graph);
    }
    if (Graph->ThreadAttempt <= 2 || Graph->NumberOfKeys < 4000000u) {
        return S_OK;
    }

    if (Retry->Draws == 16) {
        ReleaseChm02Retry(Retry);
    }
    if (Retry->State) {
        const ULONG Fixed = Graph->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId ? 0xffu : 0xffffu;

        Graph->Seeds[0] = Retry->Seed1;
        Graph->Seeds[2] = (Graph->Seeds[2] & ~Fixed) | (Retry->Seed3 & Fixed);
        Graph->Seeds[3] = Retry->Seed4;
    }
    GraphCuInitializeLink64(Graph, Request);
    if (!Retry->State) {
        Result = PhCuLink64ContractPrepare(&Request, &Retry->State);
        if (Result == S_FALSE || Result == E_OUTOFMEMORY ||
            Result == PH_E_CUDA_OUT_OF_MEMORY) {
            return S_OK;
        }
        if (FAILED(Result)) {
            return Result;
        }
        Retry->Destroy = PhCuLink64ContractDestroy;
        Retry->Seed1 = Graph->Seeds[0];
        Retry->Seed3 = Graph->Seeds[2];
        Retry->Seed4 = Graph->Seeds[3];
    }
    Retry->Draws++;
    Result = PhCuLink64ContractBuild(Retry->State, &Request, &Status);
    if (IsEnvFlagEnabled("PH_CUDA_LINK64_TRACE")) {
        fprintf(stderr,
                "PH_CHM02_CONTRACT attempt=%llu draw=%u result=0x%08x\n",
                (unsigned long long)Graph->ThreadAttempt,
                (unsigned)Retry->Draws, (unsigned)Result);
    }
    if (Result == S_OK || Result == PH_E_GRAPH_CYCLIC_FAILURE) {
        Retry->Verdict = Result;
        return S_OK;
    }
    return Result;
}

HOST
static
HRESULT
GraphCuIsAcyclicLink64(
    _In_ PGRAPH Graph
    )
{
    PH_CU_LINK64_REQUEST Request;
    PH_CU_LINK64_STATUS Status;
    HRESULT Result;

    GraphCuInitializeLink64(Graph, Request);
    if (Graph->CuSolveContext->DeviceContext->Retry.LinkIsClear) {
        //
        // The hash-only pass left the wide incidence array untouched.
        // Narrow graphs keep the forest in a separate allocation.
        //
        Request.Flags |= PH_CU_LINK64_FLAG_LINK_IS_CLEAR;
        Graph->CuSolveContext->DeviceContext->Retry.LinkIsClear = FALSE;
    }
    Result = PhCuLink64SubmitBuild(&Request);
    if (SUCCEEDED(Result)) {
        Result = PhCuLink64Collect(&Request, &Status);
    }

    //
    // AddKeys rejects a key whose two vertices coincide before this
    // point.  Should one arrive anyway, it is a cycle of one edge.
    //

    if (Result == PH_E_GRAPH_VERTEX_COLLISION_FAILURE) {
        Result = PH_E_GRAPH_CYCLIC_FAILURE;
    }

    Graph->CuIsAcyclicPhase1Attempts = 1;
    if (Result == S_OK) {
        Graph->DeletedEdgeCount = Graph->NumberOfKeys;
        Graph->OrderIndex = 0;
        Graph->Flags.IsAcyclic = TRUE;
    } else if (Result == PH_E_GRAPH_CYCLIC_FAILURE) {

        //
        // No edge was peeled, so there is no partial count to report.
        //

        Graph->DeletedEdgeCount = 0;
        Graph->OrderIndex = (LONG)Graph->NumberOfKeys;
    }
    return Result;
}

//
// The two resolve launches compress every A vertex to its root. A B
// vertex points into A, so it needs at most one additional hop. In a
// single space the compressed word already carries the full sign.
//

DEVICE
FORCEINLINE
uint32_t
GraphCuRoot(
    _In_ const ULONGLONG *Link,
    _In_ uint32_t Bank,
    _In_ uint32_t Vertex,
    _Out_ bool &Negative
    )
{
    uint32_t Parent = (uint32_t)Link[Vertex];

    if (!Bank) {
        Negative = (Parent >> 31) != 0;
        Parent &= 0x7fffffffu;
    } else {
        Negative = Vertex >= Bank;
        if (Negative && Parent) {
            Vertex = Parent - 1;
            Parent = (uint32_t)Link[Vertex];
        }
    }
    return Parent ? Parent - 1 : Vertex;
}

//
// Chm01 implementation 3 scans vertices in ascending order and follows
// each newly exposed leaf immediately. The last vertex of each tree is
// therefore its greatest original leaf. To reproduce its assigned bytes,
// choose that same zero after solving the equations.
//

GLOBAL
VOID
GraphCuChooseLeaves(
    _In_ const ULONGLONG *Link,
    _In_ uint32_t Bank,
    _In_ uint32_t Vertices,
    _In_ const uint32_t *Seen,
    _In_ const uint32_t *Many,
    _Inout_ uint32_t *Pins
    )
{
    uint32_t Vertex = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t Word = Vertex >> 5;
    bool Negative;

    if (Vertex < Vertices &&
        ((Seen[Word] & ~Many[Word]) & (1u << (Vertex & 31u)))) {
        uint32_t Root = GraphCuRoot(Link, Bank, Vertex, Negative);

        atomicMax(Pins + Root, Vertex + 1);
    }
}

//
// A hot profile names key values. Choose the smallest profiled A vertex
// in each tree, independently of the order of the probes. Both endpoints
// retain their sum when the free root changes.
//

template<PERFECT_HASH_HASH_FUNCTION_ID Hash, PhCuGraphLayout Layout>
GLOBAL
VOID
GraphCuChooseHot(
    _In_ const ULONGLONG *Link,
    _In_ PH_CU_HASH_SHAPE Shape,
    _In_ GRAPH_SEEDS Seeds,
    _In_ uint32_t Count,
    _In_reads_(Count) const ULONG *Keys,
    _Inout_ uint32_t *Pins
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Count) {
        const auto Pair = GraphCuHashKey<GRAPH32, Hash, Layout>(
            &Shape, Keys[Index], Seeds);
        bool Negative;
        uint32_t Root = GraphCuRoot(Link, Shape.Bank1Vertices,
                                    Pair.Vertex1, Negative);

        atomicMax(Pins + Root, UINT32_MAX - Pair.Vertex1);
    }
}

template<typename Element>
GLOBAL
VOID
GraphCuRootOffsets(
    _In_ const ULONGLONG *Link,
    _In_ uint32_t Bank,
    _In_ uint32_t Vertices,
    _In_ bool Hot,
    _In_ const Element *Assigned,
    _Inout_ uint32_t *Pins
    )
{
    uint32_t Root = blockIdx.x * blockDim.x + threadIdx.x;

    if (Root < Vertices && Pins[Root]) {
        uint32_t Vertex = Hot ? UINT32_MAX - Pins[Root] : Pins[Root] - 1;
        uint32_t Value = Assigned[Vertex];
        bool Negative;

        GraphCuRoot(Link, Bank, Vertex, Negative);
        Pins[Root] = Negative ? Value : 0u - Value;
    }
}

template<typename Element>
GLOBAL
VOID
GraphCuApplyPins(
    _In_ const ULONGLONG *Link,
    _In_ uint32_t Bank,
    _In_ uint32_t Vertices,
    _In_ uint32_t Mask,
    _In_ const uint32_t *Pins,
    _Inout_ Element *Assigned
    )
{
    uint32_t Vertex = blockIdx.x * blockDim.x + threadIdx.x;

    if (Vertex < Vertices) {
        bool Negative;
        uint32_t Root = GraphCuRoot(Link, Bank, Vertex, Negative);
        uint32_t Offset = Pins[Root];

        Assigned[Vertex] = (Element)((Assigned[Vertex] +
                                     (Negative ? 0u - Offset : Offset)) & Mask);
    }
}

template<typename Element>
HOST
static
HRESULT
GraphCuPinRoots(
    _In_ PGRAPH Graph,
    _In_ const PH_CU_LINK64_REQUEST &Request
    )
{
    const auto Stream = (cudaStream_t)Request.Stream;
    const auto Link = Request.Link;
    const auto Assigned = (Element *)Request.Assigned;
    const auto Vertices = Request.NumberOfVertices;
    const auto Bank = Request.Layout == PH_CU_LINK64_LAYOUT_CLASSIC_POW2 ?
                      0u : Request.Bank1Vertices;
    const auto Blocks = 1u + (Vertices - 1u) / 256u;
    const auto Subset = Graph->Context->KeysSubset;
    const bool Hot = Bank && Subset && Subset->Values &&
                     Subset->NumberOfValues &&
                     (!Subset->ValueSizeInBytes ||
                      Subset->ValueSizeInBytes == sizeof(ULONG));
    auto *Pins = (uint32_t *)Graph->CuVertexLocks;

    if (!Hot && !GraphCuNeedsReferenceRoot(Graph)) {
        return S_OK;
    }
    CUDA_CALL(cudaMemsetAsync(Pins, 0, sizeof(*Pins) * Vertices, Stream));
    if (Hot) {
        PH_CU_HASH_SHAPE Shape = { Bank, { Graph->VertexMask } };
        auto *Keys = (PULONG)Graph->CuEdgeLocks + PH_CU_LINK64_KEYS_SLOT;
        ULONG Remaining = Subset->NumberOfValues;
        const ULONG *Source = Subset->Values;
        PVOID Kernel = GraphCuSelectHashLayoutKernel(Graph, [](auto Id, auto Kind) {
            constexpr auto Hash = decltype(Id)::value;
            constexpr auto Layout = decltype(Kind)::value;

            return (PVOID)GraphCuChooseHot<Hash, Layout>;
        });

        while (Remaining) {
            ULONG Count = min(Remaining, Graph->NumberOfKeys);
            PULONGLONG Words = Request.Link;
            PVOID Args[] = { &Words, &Shape, &Graph->GraphSeeds,
                             &Count, &Keys, &Pins };

            CUDA_CALL(cudaMemcpyAsync(Keys, Source, sizeof(ULONG) * Count,
                                      cudaMemcpyHostToDevice, Stream));
            CUDA_CALL(cudaLaunchKernel(Kernel, dim3(1 + (Count - 1) / 256),
                                       dim3(256), Args, 0, Stream));
            Source += Count;
            Remaining -= Count;
        }
        if (IsEnvFlagEnabled("PH_CUDA_LINK64_TRACE")) {
            fprintf(stderr, "PH_CHM02_HOT_PINS count=%u\n",
                    (unsigned)Subset->NumberOfValues);
        }
    } else {
        const auto *Seen = Pins + Vertices;
        const auto *Many = Seen + GraphCuBitmapWords(Graph);

        GraphCuChooseLeaves<<<Blocks, 256, 0, Stream>>>(
            Link, Bank, Vertices, Seen, Many, Pins);
        CUDA_CALL(cudaGetLastError());
    }
    GraphCuRootOffsets<<<Blocks, 256, 0, Stream>>>(
        Link, Bank, Vertices, Hot, Assigned, Pins);
    CUDA_CALL(cudaGetLastError());
    GraphCuApplyPins<<<Blocks, 256, 0, Stream>>>(
        Link, Bank, Vertices, Request.AssignedMask, Pins, Assigned);
    CUDA_CALL(cudaGetLastError());
    return S_OK;
}

HOST
static
HRESULT
GraphCuAssignLink64(
    _In_ PGRAPH Graph
    )
{
    PH_CU_LINK64_REQUEST Request;
    HRESULT Result;

    GraphCuInitializeLink64(Graph, Request);
    Result = PhCuLink64SubmitResolve(&Request);
    if (FAILED(Result)) {
        return Result;
    }
    Result = IsUsingAssigned16(Graph) ? GraphCuPinRoots<USHORT>(Graph, Request) :
                                        GraphCuPinRoots<ULONG>(Graph, Request);
    if (FAILED(Result)) {
        return Result;
    }
    CUDA_CALL(cudaStreamSynchronize((cudaStream_t)Request.Stream));

    if (IsEnvFlagEnabled("PH_CUDA_LINK64_TRACE")) {
        fprintf(stderr,
                "PH_CHM02_CUDA_LINK64_ASSIGN_OK keys=%u vertices=%u\n",
                (unsigned)Graph->NumberOfKeys,
                (unsigned)Graph->NumberOfVertices);
    }
    return S_OK;
}

EXTERN_C
HOST
HRESULT
GraphCuIsAcyclicV3(
    _In_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    BOOLEAN IsAcyclic = FALSE;
    PGRAPH Staging = Graph->CuDeviceGraphStaging;
    HRESULT CoopResult;
    HRESULT FallbackHr;

    PGRAPH DeviceGraph;
    CUstream_st* Stream;
    PPH_CU_SOLVE_CONTEXT SolveContext;

    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;

    if (GraphCuUseLink64(Graph)) {
        return GraphCuIsAcyclicLink64(Graph);
    }

    SolveContext = Graph->CuSolveContext;
    DeviceGraph = Graph->CuDeviceGraph;
    Stream = (CUstream_st *)SolveContext->Stream;

    if (IsUsingAssigned16(Graph)) {
        CoopResult = GraphCuTryLaunchCoopGraphKernel<GRAPH16>(
            (PVOID)GraphCuIsAcyclicCoopKernel<GRAPH16>,
            Graph->NumberOfKeys,
            (PGRAPH16)DeviceGraph,
            Stream,
            FALSE);
        if (FAILED(CoopResult)) {
            if (CoopResult != PH_E_NOT_IMPLEMENTED) {
                return CoopResult;
            }
            FallbackHr = GraphCuRunIsAcyclicMultiLaunch<GRAPH16>(
                Graph, (PGRAPH16)DeviceGraph, Stream);
            if (FAILED(FallbackHr)) {
                return FallbackHr;
            }
        }
    } else {
        CoopResult = GraphCuTryLaunchCoopGraphKernel<GRAPH32>(
            (PVOID)GraphCuIsAcyclicCoopKernel<GRAPH32>,
            Graph->NumberOfKeys,
            (PGRAPH32)DeviceGraph,
            Stream,
            FALSE);
        if (FAILED(CoopResult)) {
            if (CoopResult != PH_E_NOT_IMPLEMENTED) {
                return CoopResult;
            }
            FallbackHr = GraphCuRunIsAcyclicMultiLaunch<GRAPH32>(
                Graph, (PGRAPH32)DeviceGraph, Stream);
            if (FAILED(FallbackHr)) {
                return FallbackHr;
            }
        }
    }

    //
    // Reuse the full descriptor allocated for the upload. Reading it back
    // once avoids three separate pageable transfers for the order index,
    // deleted count and phase count. Only publish those three fields.
    //

    CUDA_CALL(cudaMemcpyAsync(Staging,
                              DeviceGraph,
                              Graph->SizeOfStruct,
                              cudaMemcpyDeviceToHost,
                              Stream));
    CUDA_CALL(cudaStreamSynchronize(Stream));

    Graph->CuIsAcyclicPhase1Attempts = Staging->CuIsAcyclicPhase1Attempts ?
        Staging->CuIsAcyclicPhase1Attempts : 1u;
    Graph->DeletedEdgeCount = Staging->DeletedEdgeCount;
    Graph->OrderIndex = Staging->OrderIndex;

    //
    // After synchronization, GraphCuReset can skip its bulk clear on the
    // next attempt at this size. Unused entries may still contain stale
    // values. LoadInfo restores the bulk clear on graph reuse and fallback
    // clears the entire array before rebuilding all incidences.
    //

    if (!IsUsingAssigned16(Graph) && !Graph->CpuGraph &&
        GraphCuUseSparseReset(Graph)) {
        Graph->Flags.Vertices3Dirty = FALSE;
    }

    if (Graph->OrderIndex <= 0) {
        IsAcyclic = TRUE;
    }

    if (IsAcyclic) {
        Graph->Flags.IsAcyclic = TRUE;
    }

    return (IsAcyclic ? S_OK : PH_E_GRAPH_CYCLIC_FAILURE);
}

EXTERN_C
HOST
HRESULT
GraphCuAssignV3(
    _In_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    HRESULT Result = S_OK;
    HRESULT CoopResult;
    PGRAPH DeviceGraph;
    CUstream_st *Stream;
    PPH_CU_SOLVE_CONTEXT SolveContext;

    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;

    if (GraphCuUseLink64(Graph)) {
        return GraphCuAssignLink64(Graph);
    }

    SolveContext = Graph->CuSolveContext;
    DeviceGraph = Graph->CuDeviceGraph;
    Stream = (CUstream_st *)SolveContext->Stream;

    if (IsUsingAssigned16(Graph)) {
        CoopResult = GraphCuTryLaunchCoopGraphKernel<GRAPH16>(
            (PVOID)GraphCuAssignCoopKernel<GRAPH16>,
            Graph->NumberOfVertices,
            (PGRAPH16)DeviceGraph,
            Stream,
            TRUE);
        if (FAILED(CoopResult)) {
            if (CoopResult != PH_E_NOT_IMPLEMENTED) {
                return CoopResult;
            }
            return GraphCuRunAssignMultiLaunch<GRAPH16>(
                Graph, (PGRAPH16)DeviceGraph, Stream);
        }
    } else {
        CoopResult = GraphCuTryLaunchCoopGraphKernel<GRAPH32>(
            (PVOID)GraphCuAssignCoopKernel<GRAPH32>,
            Graph->NumberOfVertices,
            (PGRAPH32)DeviceGraph,
            Stream,
            TRUE);
        if (FAILED(CoopResult)) {
            if (CoopResult != PH_E_NOT_IMPLEMENTED) {
                return CoopResult;
            }
            return GraphCuRunAssignMultiLaunch<GRAPH32>(
                Graph, (PGRAPH32)DeviceGraph, Stream);
        }
    }

    return Result;
}

EXTERN_C
HOST
HRESULT
GraphCuVerifyV3(
    _In_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    HRESULT Result;
    PGRAPH Staging = Graph->CuDeviceGraphStaging;
    uint32_t *DeviceFailures = nullptr;
    PH_CU_HASH_SHAPE Shape = {
        Graph->Bank1Vertices,
        { Graph->VertexMask }
    };
    PVOID Kernel;
    PVOID Args[] = {
        &Shape,
        &Graph->NumberOfKeys,
        &Graph->DeviceKeys,
        &Graph->CuDeviceAssigned,
        &Graph->EdgeMask,
        &DeviceFailures,
        &Graph->GraphSeeds
    };
    CUstream_st *Stream;
    PPH_CU_SOLVE_CONTEXT SolveContext;
    ULONG SharedMemory = SharedMemoryInBytes;

    SolveContext = Graph->CuSolveContext;
    Stream = (CUstream_st *)SolveContext->Stream;

    Kernel = GraphCuSelectHashLayoutKernel(Graph, [Graph](auto Id, auto Kind) {
        constexpr auto Hash = decltype(Id)::value;
        constexpr auto Layout = decltype(Kind)::value;

        return IsUsingAssigned16(Graph) ?
            (PVOID)GraphCuVerifyKernel<GRAPH16, Hash, Layout> :
            (PVOID)GraphCuVerifyKernel<GRAPH32, Hash, Layout>;
    });
    if (!Kernel) {
        return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
    }

    Result = GetKernelConfig(Graph,
                             Kernel,
                             BlocksPerGrid,
                             ThreadsPerBlock,
                             SharedMemory);
    if (FAILED(Result)) {
        return Result;
    }

    DeviceFailures =
        &((uint32_t *)Graph->CuEdgeLocks)[PH_CU_COUNTER_VERIFY_FAILS];

    CUDA_CALL(cudaMemsetAsync(DeviceFailures,
                              0,
                              sizeof(*DeviceFailures),
                              Stream));

    //
    // Verification runs on the caller's thread. Check this launch
    // directly without consuming an earlier CUDA runtime error.
    //

    CUDA_CALL(cudaLaunchKernel(Kernel,
                               dim3(BlocksPerGrid),
                               dim3(ThreadsPerBlock),
                               Args,
                               SharedMemory,
                               Stream));

    CUDA_CALL(cudaMemcpyAsync(&Staging->CuCyclicGraphFailures,
                              DeviceFailures,
                              sizeof(Staging->CuCyclicGraphFailures),
                              cudaMemcpyDeviceToHost,
                              Stream));
    CUDA_CALL(cudaStreamSynchronize(Stream));

    if (Staging->CuCyclicGraphFailures > 0) {
        return PH_E_TABLE_VERIFICATION_FAILED;
    }

    return S_OK;
}

//
// Generate the same seed words as GraphLoadNewSeeds for a Philox attempt.
// The host excludes user seeds and weighted masks from this path. The
// normalization schedule starts over at each new table size.
//

DEVICE
FORCEINLINE
BYTE
GraphCuNormalizeRotation(
    _In_ BYTE Value,
    _In_ ULONG Entropy
    )
{
    if (Value & 31u) {
        return Value;
    }
    return (BYTE)(1u + (((Value >> 5u) + Entropy) % 31u));
}

//
// Only the first block generates candidates. Share the Philox code across
// hash specializations instead of inlining it into every batch kernel.
//

static
DEVICE
__noinline__
VOID
GraphCuGenerateCandidate(
    _In_ const PH_CU_BATCH &Batch,
    _In_ ULONG Lane,
    _Out_ PPH_CU_CANDIDATE Candidate
    )
{
    const auto Id = Batch.HashFunctionId;
    const ULONG Step = Batch.Reserved ? Batch.Reserved : 1u;
    const ULONGLONG Attempt = Batch.Attempt + (ULONGLONG)Lane * Step;
    const ULONGLONG Subsequence = Batch.Subsequence +
                                  (ULONGLONG)Lane * Batch.Stride;
    const bool ShiftR = Id == PerfectHashHashMultiplyShiftRFunctionId;
    const bool ShiftRX = Id == PerfectHashHashMultiplyShiftRXFunctionId;
    const bool Normalize = Batch.Normalize &&
                           !(Attempt > 64 && (Attempt & 3u) == 0);
    curandStatePhilox4_32_10_t State;
    GRAPH_SEEDS Seeds = {};
    auto &Bytes = Seeds.Seed3Bytes;
    ULONG ZeroCount = 0;
    ULONG Index;

    *Candidate = {};
    curand_init(Batch.Seed, Subsequence, Batch.Offset, &State);
    for (Index = 0; Index < Batch.NumberOfSeeds; Index++) {
        //
        // The host retries zero draws without a limit. On the device,
        // reject the candidate after ten zeros across all its seeds.
        //

        for (;;) {
            Seeds.Seeds[Index] = curand(&State);
            if (Seeds.Seeds[Index]) {
                break;
            }
            if (++ZeroCount == 10) {
                Candidate->Deleted = UINT32_MAX;
                return;
            }
        }
    }

    if (!ShiftR) {
        Bytes.Byte1 = (BYTE)Batch.HashShift;
    }
    if (Normalize) {
        const ULONG Entropy = Bytes.Byte4;

        Seeds.Seed1 |= 1u;
        Seeds.Seed2 |= 1u;
        if (Batch.NumberOfSeeds == 5) {
            Seeds.Seed4 |= 1u;
            Seeds.Seed5 |= 1u;
        }
        if (ShiftR && !Batch.FastRange) {
            if (Batch.HashShift > 0 && Batch.HashShift < 32) {
                Bytes.Byte1 = (BYTE)(Bytes.Byte1 % (Batch.HashShift + 1u));
                Bytes.Byte2 = (BYTE)(Bytes.Byte2 % (Batch.HashShift + 1u));
            }
        } else if (ShiftR) {
            Bytes.Byte1 = GraphCuNormalizeRotation(Bytes.Byte1, Entropy);
            Bytes.Byte2 = GraphCuNormalizeRotation(Bytes.Byte2, Entropy * 7u);
        } else if (!ShiftRX) {
            Bytes.Byte2 = GraphCuNormalizeRotation(Bytes.Byte2, Entropy);
            Bytes.Byte3 = GraphCuNormalizeRotation(Bytes.Byte3, Entropy * 7u);
        }
    }

    for (Index = 0; Index < Batch.NumberOfSeeds; Index++) {
        const ULONG Mask = Batch.SeedMasks[Index];

        if (Mask) {
            Seeds.Seeds[Index] &= Mask;
        }
    }
    if (!ShiftR && !Batch.FastRange &&
        (Bytes.Byte1 < Batch.HashShift || Bytes.Byte1 >= 32)) {
        Bytes.Byte1 = (BYTE)Batch.HashShift;
    }

    //
    // In Classic mode, break the odd-multiplier fixed point on even
    // attempts when the two single-multiply legs use the same shift.
    //

    if (Normalize && !Batch.Bipartite && !Batch.FastRange &&
        !(Attempt & 1u) && (Seeds.Seed1 & Seeds.Seed2 & 1u) &&
        (ShiftRX ||
         (ShiftR && (Bytes.Byte1 & 31u) == (Bytes.Byte2 & 31u)) ||
         (Id == PerfectHashHashMulshrolate2RXFunctionId &&
          (Bytes.Byte2 & 31u) == (Bytes.Byte3 & 31u)))) {
        Seeds.Seed2 = (Seeds.Seed2 | 2u) & ~1u;
    }

    for (Index = 0; Index < Batch.NumberOfSeeds; Index++) {
        Candidate->Seeds[Index] = Seeds.Seeds[Index];
    }
}

//
// For screening we only need the number of deleted edges. Pack degree
// and the modular sum of neighbor IDs in one 64-bit word per vertex.
// A degree-one vertex therefore identifies its only neighbor directly.
// A successful claim consumes the leaf, then removes its incidence at
// the neighbor. If both endpoints claim each other, each subtraction
// observes zero and only the lower ID counts the edge. Follow new leaves
// immediately in case the original scan has already passed them.
// Mutual claims leave wrapped words, so this scratch cannot be read
// as a residual graph. The next round clears it before reuse.
//

DEVICE
FORCEINLINE
ULONG
GraphCuWalkLeaves(
    _Inout_ GRAPH32::AtomicVertex3CASType *Vertices,
    _In_ ULONG Vertex
    )
{
    using Word = GRAPH32::AtomicVertex3CASType;
    using Ref = cuda::atomic_ref<Word, cuda::thread_scope_device>;
    constexpr auto Relaxed = cuda::memory_order_relaxed;
    ULONG Count = 0;
    Word State = Ref(Vertices[Vertex]).load(Relaxed);

    while ((ULONG)State == 1u) {
        const ULONG Neighbor = (ULONG)(State >> 32u);
        const Word Incidence = GraphCuIncidence<GRAPH32>(Vertex);
        Ref Other(Vertices[Neighbor]);
        Word Old;

        if (!Ref(Vertices[Vertex]).compare_exchange_strong(State, 0, Relaxed)) {
            break;
        }

        //
        // Only the neighbor's own claim can already have removed this
        // edge. In that case both endpoints were leaves. Their zero
        // words wrap to degree UINT32_MAX, which cannot be claimed as
        // a leaf. No other incident edge remains. Count the pair once.
        //

        Old = Other.fetch_sub(Incidence, Relaxed);
        if (!Old) {
            return Count + (Vertex < Neighbor);
        }
        State = Old - Incidence;
        Count++;
        Vertex = Neighbor;
    }
    return Count;
}

//
// One block owns one draw. Each slot holds a line number and two sector
// presence bits. The first insertion counts a line and a sector. The first
// atomic update of the other bit counts only a sector. Linear probing must
// find a free slot since there are strictly more slots than endpoints.
// Storage depends on probe count alone, even for very sparse graphs.
//

DEVICE
FORCEINLINE
ULONG
GraphCuRecordSector(
    _Inout_updates_(Capacity) uint32_t *Slots,
    _In_ uint32_t Capacity,
    _In_ uint32_t Sector
    )
{
    const uint32_t Line = Sector >> 1;
    const uint32_t Bit = 1u << (Sector & 1u);
    const uint32_t Entry = (Line << 2) | Bit;
    uint32_t Slot = __umulhi(Line * 0x9e3779b9u, Capacity);

    for (;;) {
        uint32_t Old = atomicCAS(&Slots[Slot], UINT32_MAX, Entry);

        if (Old == UINT32_MAX) {
            return (1u << 16) + 1u;
        }
        if ((Old >> 2) == Line) {
            return (atomicOr(&Slots[Slot], Bit) & Bit) ? 0 : 1u << 16;
        }
        if (++Slot == Capacity) {
            Slot = 0;
        }
    }
}

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout>
GLOBAL
VOID
GraphCuScoreSubset(
    _In_ const __grid_constant__ PH_CU_BATCH Batch,
    _In_ ULONG ProbeCount,
    _In_ ULONG Capacity,
    _In_ ULONG SectorShift,
    _In_ BOOLEAN LinesOnly,
    _Out_ PULONGLONG Scores
    )
{
    using REDUCE = cub::BlockReduce<ULONG, PH_CU_COOP_THREADS>;
    extern __shared__ uint32_t Slots[];
    __shared__ typename REDUCE::TempStorage Temp;
    __shared__ PH_CU_CANDIDATE Candidate;
    const ULONG *Probes = (const ULONG *)(Scores + gridDim.x);
    GRAPH_SEEDS Seeds = {};
    ULONG Index;
    ULONG Count = 0;
    ULONG Total;

    if (!threadIdx.x) {
        GraphCuGenerateCandidate(Batch, blockIdx.x, &Candidate);
    }
    for (Index = threadIdx.x; Index < Capacity; Index += blockDim.x) {
        Slots[Index] = UINT32_MAX;
    }
    __syncthreads();

    if (Candidate.Deleted == UINT32_MAX) {
        if (!threadIdx.x) {
            Scores[blockIdx.x] = ~0ULL;
        }
        return;
    }

    Seeds.NumberOfSeeds = Batch.NumberOfSeeds;
    for (Index = 0; Index < ARRAYSIZE(Candidate.Seeds); Index++) {
        Seeds.Seeds[Index] = Candidate.Seeds[Index];
    }
    for (Index = threadIdx.x; Index < ProbeCount; Index += blockDim.x) {
        const auto Pair = GraphCuHashKey<GRAPH32, HashId, Layout>(
            &Batch, Probes[Index], Seeds
        );

        Count += GraphCuRecordSector(Slots, Capacity,
                                     Pair.Vertex1 >> SectorShift);
        Count += GraphCuRecordSector(Slots, Capacity,
                                     Pair.Vertex2 >> SectorShift);
    }
    Total = REDUCE(Temp).Sum(Count);
    if (!threadIdx.x) {
        if (LinesOnly) {
            Total &= 0xffffu;
        }
        Scores[blockIdx.x] = ((ULONGLONG)Total << 32) | (blockIdx.x + 1u);
    }
}

typedef struct _PH_CU_BATCH_ORDER {
    ULONG Attempts[PH_CU_MAX_CANDIDATES];
} PH_CU_BATCH_ORDER;

//
// Advertise support for probe uploads and the full 32-bit attempt field
// without changing the private V1 calling convention.
//

EXTERN_C
#ifdef PH_WINDOWS
__declspec(dllexport)
#endif
HOST
BOOLEAN
GraphCuSupportsGeneralSubset(
    VOID
    )
{
    return TRUE;
}

//
// Bound register usage in the shared generator so its short prologue does
// not limit occupancy for the entire screening loop. Older targets can
// have a limit of 1024 resident threads per SM. With device debugging,
// out-of-line callees can exceed the optimized kernel's register limit.
//

#if defined(__CUDACC_DEBUG__)
#define PH_CU_BATCH_MIN_BLOCKS 1
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define PH_CU_BATCH_MIN_BLOCKS 6
#else
#define PH_CU_BATCH_MIN_BLOCKS 4
#endif

//
// gridDim.y rows own independent scratch. Each row screens one candidate
// per round with gridDim.x blocks. Every block participates in each grid
// barrier, including rows with failed seeds, collisions or no final work.
//

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout>
GLOBAL
__launch_bounds__(PH_CU_COOP_THREADS, PH_CU_BATCH_MIN_BLOCKS)
VOID
GraphCuBatchKernel(
    _In_ const __grid_constant__ PH_CU_BATCH Batch,
    _In_ const __grid_constant__ PH_CU_BATCH_ORDER Order
    )
{
    using Word = GRAPH32::AtomicVertex3CASType;
    using Reduce = cub::BlockReduce<ULONG, PH_CU_COOP_THREADS>;
    __shared__ typename Reduce::TempStorage Temp;
    cg::grid_group Grid = cg::this_grid();
    const ULONG Start = blockIdx.x * blockDim.x + threadIdx.x;
    const ULONG Stride = gridDim.x * blockDim.x;
    auto *Vertices = (Word *)Batch.Vertices +
                     (SIZE_T)blockIdx.y * Batch.NumberOfVertices;
    ULONG Base;

    static_assert(PH_CU_MAX_WIDE_CANDIDATES <= PH_CU_COOP_THREADS);
    if (!blockIdx.x && !blockIdx.y && threadIdx.x < Batch.Width) {
        ULONG Lane = Order.Attempts[0] ? Order.Attempts[threadIdx.x] - 1u :
                                         threadIdx.x;

        GraphCuGenerateCandidate(Batch, Lane, &Batch.Results[threadIdx.x]);
    }

    for (Base = 0; Base < Batch.Width; Base += gridDim.y) {
        const ULONG Lane = Base + blockIdx.y;
        auto *Candidate = Lane < Batch.Width ? &Batch.Results[Lane] : nullptr;
        ULONG Index;
        bool Ready;

        for (Index = Start; Index < Batch.NumberOfVertices; Index += Stride) {
            Vertices[Index] = 0;
        }
        Grid.sync();

        Ready = Candidate && Candidate->Deleted != UINT32_MAX;
        if (Ready) {
            GRAPH_SEEDS Seeds = {};

            //
            // Generation zeroes unused words. Copy the fixed-size array
            // so the compiler can keep each hash's live words in registers.
            //

            Seeds.NumberOfSeeds = Batch.NumberOfSeeds;
            for (Index = 0; Index < ARRAYSIZE(Candidate->Seeds); Index++) {
                Seeds.Seeds[Index] = Candidate->Seeds[Index];
            }

            for (Index = Start; ; Index += Stride) {
                const bool Valid = Index < Batch.NumberOfKeys;
                const uint32_t Live = __ballot_sync(UINT32_MAX, Valid);

                if (!Live) {
                    break;
                }
                if (Valid) {
                    const auto Pair = GraphCuHashKey<GRAPH32, HashId, Layout>(
                        &Batch, Batch.Keys[Index], Seeds);
                    const uint32_t A = Pair.Vertex1;
                    const uint32_t B = Pair.Vertex2;

                    GraphCuCountCollisions<Layout>(
                        &Candidate->VertexCollision,
                        &Candidate->WarpCollision,
                        A,
                        B,
                        Live
                    );
                    atomicAdd(&Vertices[A], GraphCuIncidence<GRAPH32>(B));
                    atomicAdd(&Vertices[B], GraphCuIncidence<GRAPH32>(A));
                }
            }
        }
        Grid.sync();

        if (Ready && !Candidate->VertexCollision && !Candidate->WarpCollision) {
            ULONG Count = 0;
            ULONG Total;

            for (Index = Start; Index < Batch.NumberOfVertices;
                 Index += Stride) {
                Count += GraphCuWalkLeaves(Vertices, Index);
            }
            Total = Reduce(Temp).Sum(Count);
            if (!threadIdx.x) {
                atomicAdd((uint32_t *)&Candidate->Deleted, (uint32_t)Total);
            }
        }

        if (Base + gridDim.y < Batch.Width) {
            Grid.sync();
        }
    }
}

#undef PH_CU_BATCH_MIN_BLOCKS

//
// Optional private entry points. Decline unsupported configurations only
// before submission, including synchronous rejections. Once submitted,
// the caller must collect this stream and treat any failure as fatal.
//

HOST
static
HRESULT
GraphCuLaunchBatch(
    _In_ PPH_CU_BATCH Batch,
    _In_ CU_STREAM Stream,
    _In_ ULONG Limit,
    _In_ BOOLEAN Sharded,
    _In_ PH_CU_BATCH_ORDER Order = {}
    )
{
    PVOID Args[] = { Batch, &Order };
    PVOID Kernel;
    ULONG Blocks;
    ULONG Threads;
    ULONG Rows;
    ULONG Columns;
    ULONG Bank1Vertices;
    ULONG NumberOfSeeds;
    cudaError_t LaunchErr;
    HRESULT Result;

    if (!Batch || Batch->SizeOfStruct != sizeof(*Batch) ||
        Batch->Reserved != (Sharded ? Batch->Stride : 0u) ||
        !Stream || !Batch->Keys || !Batch->Vertices || !Batch->Results ||
        !Batch->Width || Batch->Width > Limit ||
        !Batch->Rows || Batch->Rows > Batch->Width ||
        !Batch->NumberOfVertices || !Batch->NumberOfKeys ||
        Batch->NumberOfKeys > INT32_MAX || !Batch->Stride ||
        !IsGoodPerfectHashHashFunctionId(Batch->HashFunctionId)) {
        return E_INVALIDARG;
    }

    if (Sharded) {
        ULONGLONG Span = (ULONGLONG)(Batch->Width - 1) * Batch->Stride;

        if (!Batch->Attempt || Batch->Attempt > Batch->Subsequence ||
            Batch->Subsequence > ~0ULL - Span) {
            return E_INVALIDARG;
        }
    }

    //
    // The maskless hashes index scratch directly with the shifted product.
    // Check the range and seed count before consuming this private packet.
    //

    Bank1Vertices = Batch->Bank1Vertices;
    NumberOfSeeds = (
        Batch->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId ||
        Batch->HashFunctionId ==
            PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId
    ) ? 5u : 3u;
    if (!Bank1Vertices || Batch->NumberOfSeeds != NumberOfSeeds) {
        return E_INVALIDARG;
    }
    if (Batch->FastRange) {
        if (!IsGraphFastRange(Batch) || Bank1Vertices < 16u ||
            Batch->Bank2Vertices < 16u) {
            return E_INVALIDARG;
        }
    } else if (Batch->HashShift == 0 || Batch->HashShift >= 32 ||
               Bank1Vertices != (1u << (32u - Batch->HashShift)) ||
               Bank1Vertices != (Batch->NumberOfVertices >>
                                 (Batch->Bipartite ? 1u : 0u)) ||
               Batch->VertexMask != Bank1Vertices - 1u) {
        return E_INVALIDARG;
    }

    //
    // Ranked packets can use a single large row. Bound the stride
    // separately below so each loop can advance past its last item.
    //

    if (Batch->NumberOfVertices > UINT32_MAX - (1u << 22) ||
        (!Order.Attempts[0] && Batch->NumberOfVertices > (1u << 22)) ||
        (Batch->Width > PH_CU_MAX_CANDIDATES &&
         (Batch->Rows > PH_CU_MAX_WIDE_ROWS ||
          Batch->NumberOfVertices > PH_CU_MAX_WIDE_VERTICES))) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Kernel = GraphCuSelectHashLayoutKernel(Batch, [](auto Id, auto Kind) {
        constexpr auto Hash = decltype(Id)::value;
        constexpr auto Layout = decltype(Kind)::value;

        return (PVOID)GraphCuBatchKernel<Hash, Layout>;
    });
    if (!Kernel) {
        return E_INVALIDARG;
    }

    Result = GetCoopKernelConfig(Kernel, UINT32_MAX, Blocks, Threads);
    if (FAILED(Result)) {
        return Result;
    }

    Rows = min(Blocks, Batch->Rows);
    Columns = min(Blocks / Rows, 1u + (Batch->NumberOfVertices - 1u) / Threads);
    Columns = min(Columns, (1u << 22) / Threads);
    LaunchErr = cudaLaunchCooperativeKernel(Kernel,
                                            dim3(Columns, Rows),
                                            dim3(Threads),
                                            Args,
                                            0,
                                            Stream);
    return GraphCuCheckCooperativeLaunch(LaunchErr);
}

EXTERN_C
#ifdef PH_WINDOWS
__declspec(dllexport)
#endif
HOST
HRESULT
GraphCuBatchV1(
    _In_ PPH_CU_BATCH Batch,
    _In_ CU_STREAM Stream
    )
{
    return GraphCuLaunchBatch(Batch, Stream, PH_CU_MAX_CANDIDATES, FALSE);
}

EXTERN_C
#ifdef PH_WINDOWS
__declspec(dllexport)
#endif
HOST
HRESULT
GraphCuBatchV2(
    _In_ PPH_CU_BATCH Batch,
    _In_ CU_STREAM Stream
    )
{
    return GraphCuLaunchBatch(Batch, Stream, PH_CU_MAX_WIDE_CANDIDATES, FALSE);
}

EXTERN_C
#ifdef PH_WINDOWS
__declspec(dllexport)
#endif
HOST
HRESULT
GraphCuBatchV3(
    _In_ PPH_CU_BATCH Batch,
    _In_ CU_STREAM Stream
    )
{
    return GraphCuLaunchBatch(Batch, Stream, PH_CU_MAX_WIDE_CANDIDATES, TRUE);
}

//
// Keep both ends of every DMA alive through device rundown, including
// when a failed submission or wait leaves work in flight. The worker
// record already owns a packet-sized staging area and a pending flag.
// Larger transfers use it in chunks on the allocation's own stream.
//

HOST
static
HRESULT
GraphCuTransferRankData(
    _Inout_ PPH_CU_DEVICE_CONTEXT Device,
    _Inout_ PVOID Scratch,
    _Inout_ PVOID Host,
    _In_ SIZE_T Bytes,
    _In_ cudaMemcpyKind Kind
    )
{
    PBYTE Buffer = (PBYTE)Device->BatchResults;
    cudaStream_t Stream = (cudaStream_t)Device->Stream;
    const bool Upload = Kind == cudaMemcpyHostToDevice;
    SIZE_T Offset = 0;

    while (Offset < Bytes) {
        SIZE_T Size = min(Bytes - Offset, sizeof(Device->BatchResults));
        PBYTE Address = (PBYTE)Scratch + Offset;

        if (Upload) {
            memcpy(Buffer, (PBYTE)Host + Offset, Size);
        }
        Device->PendingBatch = TRUE;
        CUDA_CALL(cudaMemcpyAsync(Upload ? Address : Buffer,
                                  Upload ? Buffer : Address,
                                  Size, Kind, Stream));
        CUDA_CALL(cudaStreamSynchronize(Stream));
        Device->PendingBatch = FALSE;
        if (!Upload) {
            memcpy((PBYTE)Host + Offset, Buffer, Size);
        }
        Offset += Size;
    }
    return S_OK;
}

//
// Rank before testing feasibility. The ordinary packet still generates
// each seed from its original Philox subsequence. Refill until every
// better candidate has failed, even if that takes the entire budget.
// Return S_FALSE for an ordered retry without consuming any attempts.
//

EXTERN_C
#ifdef PH_WINDOWS
__declspec(dllexport)
#endif
HOST
_Success_(return == S_OK)
HRESULT
GraphCuRankSubsetV1(
    _In_ struct _GRAPH *Graph,
    _In_ PPH_CU_BATCH Batch,
    _In_ CU_STREAM Stream,
    _In_ ULONG Budget,
    _Out_ PPH_CU_CANDIDATE Winner,
    _Out_ PULONG Attempt
    )
{
    HRESULT Result;
    PH_CU_BATCH Packet;
    PH_CU_BATCH_ORDER Order = {};
    PH_CU_CANDIDATE Results[PH_CU_MAX_CANDIDATES];
    std::unique_ptr<ULONGLONG[]> Scores;
    PKEYS_SUBSET Subset;
    PPH_CU_DEVICE_CONTEXT Device;
    PULONGLONG DeviceScores;
    PVOID Kernel;
    ULONG ProbeCount;
    ULONG SectorShift;
    ULONG Capacity;
    BOOLEAN LinesOnly;
    ULONG Base;
    ULONG Index;
    ULONG Width;

    if (!Batch || Batch->SizeOfStruct != sizeof(*Batch) ||
        !Graph || !Graph->Context || !Graph->Context->Table ||
        !Graph->CuSolveContext || !Graph->CuSolveContext->DeviceContext ||
        !Stream || !Winner || !Attempt || !Batch->Keys || !Batch->Results ||
        !Batch->Vertices || !Batch->Rows || !Batch->Width ||
        Batch->Width > PH_CU_MAX_CANDIDATES || Batch->Rows > Batch->Width ||
        Batch->NumberOfSeeds > ARRAYSIZE(Batch->SeedMasks) ||
        Batch->Reserved || Batch->Attempt != 1 || Batch->Stride != 2 ||
        !Budget || Budget > PH_CU_MAX_RANK_SUBSET_ATTEMPTS) {
        return E_INVALIDARG;
    }

    Subset = Graph->Context->KeysSubset;
    if (!Subset || !Subset->Values || !Subset->NumberOfValues ||
        Subset->NumberOfValues > PH_CU_MAX_RANK_SUBSET_KEYS) {
        return E_INVALIDARG;
    }
    ProbeCount = Subset->NumberOfValues;
    Device = Graph->CuSolveContext->DeviceContext;
    if ((cudaStream_t)Device->Stream != Stream ||
        Device->BatchBytes < PH_CU_BATCH_RESULT_BYTES +
                             PH_CU_RANK_SUBSET_BYTES(Budget, ProbeCount)) {
        return S_FALSE;
    }
    Capacity = 2 * ProbeCount + (ProbeCount + 1) / 2;
    SectorShift = GPU_SECTOR_SHIFT -
        ((IsUsingAssigned16(Graph) ||
          Graph->Context->Table->State.UsingAssigned16) ?
         ASSIGNED16_SHIFT : ASSIGNED_SHIFT);
    LinesOnly = Graph->Context->BestCoverageType ==
                BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId;

    Kernel = GraphCuSelectHashLayoutKernel(Batch, [](auto Id, auto Kind) {
        constexpr auto Hash = decltype(Id)::value;
        constexpr auto Layout = decltype(Kind)::value;

        return (PVOID)GraphCuScoreSubset<Hash, Layout>;
    });
    if (!Kernel) {
        return E_INVALIDARG;
    }
    Scores.reset(new (std::nothrow) ULONGLONG[Budget]);
    if (!Scores) {
        return S_FALSE;
    }

    //
    // Check each API result directly. The worker's last error may
    // belong to its caller. Peel packets reuse storage after readback.
    //

    DeviceScores = (PULONGLONG)Batch->Vertices;
    Result = GraphCuTransferRankData(Device, DeviceScores + Budget,
                                     Subset->Values, ProbeCount * sizeof(ULONG),
                                     cudaMemcpyHostToDevice);
    if (FAILED(Result)) {
        return Result;
    }
    {
        PVOID Args[] = { Batch, &ProbeCount, &Capacity, &SectorShift,
                         &LinesOnly, &DeviceScores };

        CUDA_CALL(cudaLaunchKernel(Kernel, dim3(Budget),
                                   dim3(PH_CU_COOP_THREADS), Args,
                                   Capacity * sizeof(uint32_t), Stream));
    }
    Result = GraphCuTransferRankData(Device, DeviceScores, Scores.get(),
                                     Budget * sizeof(ULONGLONG),
                                     cudaMemcpyDeviceToHost);
    if (FAILED(Result)) {
        return Result;
    }
    std::sort(Scores.get(), Scores.get() + Budget);

    //
    // A bounded device draw could not reproduce the host seed stream.
    //

    if (Scores[Budget - 1] == ~0ULL) {
        return S_FALSE;
    }

    Width = min(Batch->Width, max((ULONG)1, Budget / 100));
    Packet = *Batch;
    for (Base = 0; Base < Budget; Base += Width) {
        if (!Graph->Vtbl->ShouldWeContinueTryingToSolve(Graph)) {
            return PH_S_GRAPH_SOLVING_STOPPED;
        }
        Packet.Width = min(Width, Budget - Base);
        Packet.Rows = min(Packet.Width, Batch->Rows);
        for (Index = 0; Index < Packet.Width; Index++) {
            Order.Attempts[Index] = (ULONG)Scores[Base + Index];
        }
        Result = GraphCuLaunchBatch(&Packet,
                                    Stream,
                                    PH_CU_MAX_CANDIDATES,
                                    FALSE,
                                    Order);
        if (Result != S_OK) {
            return Result == PH_E_NOT_IMPLEMENTED ? S_FALSE : Result;
        }
        Result = GraphCuTransferRankData(Device, Packet.Results, Results,
                                         Packet.Width * sizeof(Results[0]),
                                         cudaMemcpyDeviceToHost);
        if (FAILED(Result)) {
            return Result;
        }
        for (Index = 0; Index < Packet.Width; Index++) {
            if (Results[Index].Deleted == Packet.NumberOfKeys) {
                *Winner = Results[Index];
                *Attempt = Order.Attempts[Index];
                return S_OK;
            }
        }
    }

    //
    // Replay an unsolved budget in order for the usual failure statistics.
    //

    return S_FALSE;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab filetype=cuda formatoptions=croql   :

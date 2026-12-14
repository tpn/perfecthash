/*++

Copyright (c) 2020-2024 Trent Nelson <trent@trent.me>

Module Name:

    Graph.cu

Abstract:

    CUDA graph implementation.

--*/

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <thread>
#include <fstream>
#include <vector>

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

#include "../PerfectHash/PerfectHashTableHashExCpp.hpp"

#include <stdio.h>

#include "CuDeviceAttributes.cuh"

namespace cg = cooperative_groups;

#define DEFAULT_BLOCK_SIZE 128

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

template<typename GraphType, typename HashFnType>
FORCEINLINE
DEVICE
typename GraphType::VertexPairType
GraphCuHashKey(
    _In_ const GraphType *Graph,
    _In_ HashFnType HashFunction,
    _In_ typename GraphType::KeyType Key,
    _In_ const GRAPH_SEEDS &GraphSeeds
    )
{
    using HashVertexType = typename GraphType::HashVertexType;
    using VertexType = typename GraphType::VertexType;
    using VertexPairType = typename GraphType::VertexPairType;

    VertexPairType Hash;

    if (Graph->VertexMask == Graph->VertexModulus) {
        uint32_t U1 = 0u;
        uint32_t U2 = 0u;
        const uint32_t Key32 = (uint32_t)Key;
        const uint32_t HalfVertices = (uint32_t)Graph->VertexModulus;

        switch ((ULONG)Graph->HashFunctionId) {
            case PerfectHashHashMultiplyShiftRFunctionId:
                U1 = RotateRight<uint32_t, uint32_t>(
                    Key32 * GraphSeeds.Seed1,
                    (uint32_t)(GraphSeeds.Seed3Bytes.Byte1 & 31u));
                U2 = RotateRight<uint32_t, uint32_t>(
                    Key32 * GraphSeeds.Seed2,
                    (uint32_t)(GraphSeeds.Seed3Bytes.Byte2 & 31u));
                break;

            case PerfectHashHashMultiplyShiftRXFunctionId:
                U1 = Key32 * GraphSeeds.Seed1;
                U2 = Key32 * GraphSeeds.Seed2;
                break;

            case PerfectHashHashMulshrolate2RXFunctionId:
                U1 = RotateRight<uint32_t, uint32_t>(
                    Key32 * GraphSeeds.Seed1,
                    (uint32_t)(GraphSeeds.Seed3Bytes.Byte2 & 31u));
                U2 = RotateRight<uint32_t, uint32_t>(
                    Key32 * GraphSeeds.Seed2,
                    (uint32_t)(GraphSeeds.Seed3Bytes.Byte3 & 31u));
                break;

            case PerfectHashHashMulshrolate4RXFunctionId:
                U1 = RotateRight<uint32_t, uint32_t>(
                    Key32 * GraphSeeds.Seed1,
                    (uint32_t)(GraphSeeds.Seed3Bytes.Byte2 & 31u)) *
                    GraphSeeds.Seed4;
                U2 = RotateRight<uint32_t, uint32_t>(
                    Key32 * GraphSeeds.Seed2,
                    (uint32_t)(GraphSeeds.Seed3Bytes.Byte3 & 31u)) *
                    GraphSeeds.Seed5;
                break;

            case PerfectHashHashXorShiftMultiplyRXFunctionId:
                U1 = (Key32 ^
                      (Key32 >> (uint32_t)(GraphSeeds.Seed3Bytes.Byte2 & 31u))) *
                     GraphSeeds.Seed1;
                U2 = (Key32 ^
                      (Key32 >> (uint32_t)(GraphSeeds.Seed3Bytes.Byte3 & 31u))) *
                     GraphSeeds.Seed2;
                break;

            case PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId:
                U1 = Key32 * GraphSeeds.Seed1;
                U1 = (U1 ^
                      (U1 >> (uint32_t)(GraphSeeds.Seed3Bytes.Byte2 & 31u))) *
                     GraphSeeds.Seed4;
                U2 = Key32 * GraphSeeds.Seed2;
                U2 = (U2 ^
                      (U2 >> (uint32_t)(GraphSeeds.Seed3Bytes.Byte3 & 31u))) *
                     GraphSeeds.Seed5;
                break;

            default:
                Hash.Vertex1 = (VertexType)0;
                Hash.Vertex2 = (VertexType)0;
                return Hash;
        }

        Hash.Vertex1 = (VertexType)__umulhi(U1, HalfVertices);
        Hash.Vertex2 = (VertexType)(HalfVertices + __umulhi(U2, HalfVertices));
        return Hash;
    }

    Hash = HashFunction(Key, (HashVertexType)Graph->VertexMask, GraphSeeds);
    if (Graph->VertexModulus == (Graph->NumberOfVertices >> 1u)) {
        Hash.Vertex2 = (VertexType)(
            (uint32_t)Hash.Vertex2 + (uint32_t)Graph->VertexModulus
        );
    }

    return Hash;
}

template<typename GraphType>
GLOBAL
VOID
GraphCuHashKeysKernel(
    GraphType* Graph,
    const GRAPH_SEEDS GraphSeeds
    )
{
    using KeyType = typename GraphType::KeyType;
    using VertexPairType = typename GraphType::VertexPairType;

    bool VertexCollision;
    bool WarpCollision;
    uint32_t Index;
    KeyType Key;
    KeyType *Keys;
    VertexPairType Hash;
    VertexPairType *VertexPairs;
    uint32_t NumberOfKeys = Graph->NumberOfKeys;
    const int32_t Stride = gridDim.x * blockDim.x;

    auto HashFunction = GraphGetHashFunction(Graph);

    VertexPairs = (VertexPairType *)Graph->VertexPairs;
    Keys = (KeyType *)Graph->DeviceKeys;

    Index = GlobalThreadIndex();

    while (Index < NumberOfKeys) {

        Key = Keys[Index];
        Hash = GraphCuHashKey<GraphType>(Graph, HashFunction, Key, GraphSeeds);

        //
        // For each active thread in the group, check if any thread has
        // the same vertex value as any other thread.  We consider this
        // to be a "warp" vertex collision.
        //

        VertexCollision = false;
        WarpCollision = false;
        auto Group = cg::coalesced_threads();
        auto Rank = Group.thread_rank();

        for (auto Inner = 0; Inner < Group.size(); Inner++) {

            if (Rank == Inner) {

                //
                // Check for an edge-level vertex collision.
                //

                VertexCollision = (Hash.Vertex1 == Hash.Vertex2);
                if (VertexCollision) {
                    AtomicAggIncCGV(&Graph->CuVertexCollisionFailures);
                }

            } else {

                auto Vertex1 = Group.shfl(Hash.Vertex1, Inner);
                auto Vertex2 = Group.shfl(Hash.Vertex2, Inner);

                WarpCollision = (
                    (Vertex1 == Hash.Vertex1 && Vertex2 == Hash.Vertex2) ||
                    (Vertex1 == Hash.Vertex2 && Vertex2 == Hash.Vertex1)
                );

                if (WarpCollision) {
                    AtomicAggIncCGV(&Graph->CuWarpVertexCollisionFailures);
                }
            }
        }

        VertexPairs[Index] = Hash;

        Index += Stride;
    }
}

//
// AddHashedKeys Logic.
//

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
            NextEdges ^= Edge;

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

template<typename GraphType,
         typename AtomicType = uint32_t>
FORCEINLINE
DEVICE
void GraphCuAddEdge(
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

    Vertex3Type *Vertex;
    Vertex3Type *Vertices3;

    Vertices3 = (decltype(Vertices3))Graph->Vertices3;
    Vertex = &Vertices3[VertexIndex];

    cg::coalesced_group Group = cg::coalesced_threads();
    auto LabeledGroup = cg::labeled_partition(Group, VertexIndex);

    //
    // XOR reduction across all threads in the labeled group.
    //

    auto CumulativeXOR =
        cg::reduce(LabeledGroup, Edge, cg::bit_xor<EdgeType>());

    auto GroupSize = LabeledGroup.num_threads();

    if (LabeledGroup.thread_rank() == 0) {

        //
        // Atomically perform the XOR and increment operations.
        //

        if constexpr (sizeof(VertexType) == sizeof(uint32_t) ||
                      sizeof(VertexType) == sizeof(uint16_t))
        {

#if 0
            //
            // For 32-bit VertexType, use separate atomic operations.
            //

            atomicXor((uint32_t *)&(Vertex->Edges), (uint32_t)Edge);
            atomicAdd((uint32_t *)&(Vertex->Degree), GroupSize);
#endif

            Vertex3Type PrevVertex3;
            EdgeType NextEdges;
            DegreeType NextDegree;
            Vertex3Type NextVertex3;
            AtomicCASType PrevAtomic;
            AtomicCASType NextAtomic;
            AtomicCASType *Address = reinterpret_cast<AtomicCASType*>(Vertex);

            do {
                PrevVertex3 = *Vertex;

                NextDegree = PrevVertex3.Degree;
                NextDegree += GroupSize;

                NextEdges = PrevVertex3.Edges;
                NextEdges ^= CumulativeXOR;

                NextVertex3.Degree = NextDegree;
                NextVertex3.Edges = NextEdges;

                PrevAtomic = PrevVertex3.Combined.AsLargestIntegral;
                NextAtomic = NextVertex3.Combined.AsLargestIntegral;

            } while (atomicCAS(Address, PrevAtomic, NextAtomic) != PrevAtomic);

        } else if constexpr (sizeof(VertexType) == sizeof(uint8_t)) {

            //
            // N.B. Above code is untested and almost certainly incorrect.
            //

            AtomicType PrevEdge;
            AtomicType PrevAtomic;
            AtomicType PrevDegree;
            AtomicType NextAtomic;
            AtomicType NextDegree;

            AtomicType *Address = reinterpret_cast<AtomicType*>(Vertex);

            //
            // Index to pick the appropriate byte permutation.
            //

            uint8_t Index = sizeof(Edge);
            constexpr AtomicType ValueMask = ~0;
            constexpr AtomicType Selection[] = {
                0x3214, 0x3240, 0x3410, 0x4210
            };
            AtomicType Selector = Selection[Index];

            const AtomicType Mask = ~0x3;
            const AtomicType Bucket = ((VertexIndex >> 2) & Mask);
            const uint8_t Index2 = static_cast<uint8_t>(VertexIndex & 0x3);
            const uint32_t Selector2 = Selection[Index];
            uintptr_t Base = reinterpret_cast<uintptr_t>(Graph->Vertices3);
            Base += VertexIndex * sizeof(Vertex3Type);
            Base &= ~0x3;
            AtomicType *Address2 = reinterpret_cast<AtomicType*>(Base);
            AtomicType PrevAtomic2 = *Address2;

            do {
                PrevAtomic = *Address;
                PrevEdge = (PrevAtomic >> (Index * 8)) & ValueMask;
                PrevEdge ^= CumulativeXOR;
                PrevDegree = PrevAtomic & ValueMask;
                NextDegree = PrevDegree + 1;

                AtomicType Combined = (NextDegree << 8) | PrevEdge;
                NextAtomic = __byte_perm(PrevAtomic, Combined, Selector);

            } while (atomicCAS(Address, PrevAtomic, NextAtomic) != PrevAtomic);

        }
    }

    LabeledGroup.sync();
    return;
}

template<typename GraphType>
GLOBAL
VOID
GraphCuAddHashedKeysKernel(
    GraphType* Graph
    )
{
    uint32_t Index;
    uint32_t NumberOfKeys;
    typename GraphType::EdgeType Edge;
    typename GraphType::VertexPairType VertexPair;
    typename GraphType::VertexPairType *VertexPairs;

    if (Graph->CuHashKeysCollisionFailures.QuadPart != 0) {
        return;
    }

    NumberOfKeys = Graph->NumberOfKeys;
    const int32_t Stride = gridDim.x * blockDim.x;

    VertexPairs = (typename GraphType::VertexPairType *)Graph->VertexPairs;

    Index = GlobalThreadIndex();

    while (Index < NumberOfKeys) {

        VertexPair = VertexPairs[Index];
        Edge = Index;

        GraphCuAddEdge(Graph,
                       Edge,
                       VertexPair.Vertex1);

        GraphCuAddEdge(Graph,
                       Edge,
                       VertexPair.Vertex2);

        Index += Stride;
    }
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
    if (Device < 0 || Device >= 32) {
        Device = 0;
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

    if (ThreadsPerBlock == 0) {
        ThreadsPerBlock = DEFAULT_BLOCK_SIZE;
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
    CoopThreads = 256;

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
    NeededBlocks = (WorkItems + CoopThreads - 1) / CoopThreads;
    if (NeededBlocks == 0) {
        NeededBlocks = 1;
    }

    CoopBlocks = (NeededBlocks < MaxResidentBlocks)
                     ? NeededBlocks
                     : MaxResidentBlocks;
    return S_OK;
}

EXTERN_C
HOST
HRESULT
GraphCuAddKeysV2(
    _In_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    HRESULT Result;
    PGRAPH DeviceGraph;
    CUstream_st* Stream;
    PPH_CU_SOLVE_CONTEXT SolveContext;
    ULONG HashBlocks = BlocksPerGrid;
    ULONG HashThreads = ThreadsPerBlock;
    ULONG HashShared = SharedMemoryInBytes;
    ULONG AddBlocks = BlocksPerGrid;
    ULONG AddThreads = ThreadsPerBlock;
    ULONG AddShared = SharedMemoryInBytes;
    ULONG CuVertexCollisionFailures;
    ULONG CuWarpVertexCollisionFailures;
    ULARGE_INTEGER CuHashKeysCollisionFailures;

    //
    // Verify the requested hash function is supported on GPU.
    //

    if (!GraphIsHashFunctionSupported(Graph) ||
        (Graph->VertexMask == Graph->VertexModulus &&
         !IsGoodPerfectHashHashFunctionId(Graph->HashFunctionId))) {
        return PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU;
    }

    //
    // Compute launch configs for both HashKeys and AddHashedKeys up front so
    // both kernels pipeline back-to-back on Stream with a single host sync.
    //

    if (IsUsingAssigned16(Graph)) {
        Result = GetKernelConfig(Graph,
                                 (PVOID)GraphCuHashKeysKernel<GRAPH16>,
                                 HashBlocks,
                                 HashThreads,
                                 HashShared);
        if (SUCCEEDED(Result)) {
            Result = GetKernelConfig(Graph,
                                     (PVOID)GraphCuAddHashedKeysKernel<GRAPH16>,
                                     AddBlocks,
                                     AddThreads,
                                     AddShared);
        }
    } else {
        Result = GetKernelConfig(Graph,
                                 (PVOID)GraphCuHashKeysKernel<GRAPH32>,
                                 HashBlocks,
                                 HashThreads,
                                 HashShared);
        if (SUCCEEDED(Result)) {
            Result = GetKernelConfig(Graph,
                                     (PVOID)GraphCuAddHashedKeysKernel<GRAPH32>,
                                     AddBlocks,
                                     AddThreads,
                                     AddShared);
        }
    }

    if (FAILED(Result)) {
        goto End;
    }

    //
    // Initialize aliases.
    //

    SolveContext = Graph->CuSolveContext;
    DeviceGraph = Graph->CuDeviceGraph;
    Stream = (CUstream_st *)SolveContext->Stream;

    //
    // Launch HashKeys followed immediately by AddHashedKeys on the same stream,
    // passing Graph->GraphSeeds by value so CUDA places per-launch seeds in
    // constant parameter memory without device-global symbol contention.
    // AddHashedKeys exits immediately in 1 check if HashKeys recorded any
    // vertex or warp collision, leaving Vertices3 untouched (clean).
    //

    if (IsUsingAssigned16(Graph)) {
        GraphCuHashKeysKernel<<<HashBlocks,
                                HashThreads,
                                HashShared,
                                Stream>>>((PGRAPH16)DeviceGraph,
                                          Graph->GraphSeeds);
        GraphCuAddHashedKeysKernel<GRAPH16><<<AddBlocks,
                                              AddThreads,
                                              AddShared,
                                              Stream>>>((PGRAPH16)DeviceGraph);
    } else {
        GraphCuHashKeysKernel<<<HashBlocks,
                                HashThreads,
                                HashShared,
                                Stream>>>((PGRAPH32)DeviceGraph,
                                          Graph->GraphSeeds);
        GraphCuAddHashedKeysKernel<GRAPH32><<<AddBlocks,
                                              AddThreads,
                                              AddShared,
                                              Stream>>>((PGRAPH32)DeviceGraph);
    }

    {
        cudaError_t CopyErr = cudaMemcpyAsync(
            (PVOID)&CuHashKeysCollisionFailures.QuadPart,
            (const void *)&DeviceGraph->CuHashKeysCollisionFailures.QuadPart,
            sizeof(CuHashKeysCollisionFailures.QuadPart),
            cudaMemcpyDeviceToHost,
            Stream);
        cudaError_t SyncErr = (CopyErr == cudaSuccess)
                                  ? cudaStreamSynchronize(Stream)
                                  : CopyErr;
        if (SyncErr != cudaSuccess) {
            printf("Error %s at %s:%d\n",
                   cudaGetErrorString(cudaGetLastError()),
                   __FILE__,
                   __LINE__ - 1);
            return PH_E_CUDA_ERROR;
        }
    }

    CuVertexCollisionFailures = CuHashKeysCollisionFailures.LowPart;
    CuWarpVertexCollisionFailures = CuHashKeysCollisionFailures.HighPart;

    if (CuWarpVertexCollisionFailures > 0) {
        Result = PH_E_GRAPH_GPU_WARP_VERTEX_COLLISION_FAILURE;
    } else if (CuVertexCollisionFailures > 0) {
        Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
    } else {
        Result = S_OK;
    }

    Graph->CuHashKeysResult = Result;

End:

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
            NextEdges ^= Edge;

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
//     [0 .. V - 1]         -> FrontierA (uint32_t)
//     [V .. 2*V - 1]       -> FrontierB (uint32_t)
//   Graph->CuEdgeLocks:
//     [0]                  -> NextFrontierCount (uint32_t)
//     [1]                  -> CurrFrontierCount (uint32_t)
//     [2]                  -> RoundCount        (uint32_t)
//     [3]                  -> PrevOrderIndex    (uint32_t)
//     [4]                  -> VerifyFailures    (uint32_t)
//     [16 .. 16 + N + 1]   -> LevelStarts       (uint32_t)
//

#define PH_CU_COUNTER_NEXT_FRONTIER 0u
#define PH_CU_COUNTER_CURR_FRONTIER 1u
#define PH_CU_COUNTER_ROUND_COUNT   2u
#define PH_CU_COUNTER_PREV_ORDER    3u
#define PH_CU_COUNTER_VERIFY_FAILS  4u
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
__forceinline__ __device__
void
GraphCuPeelNeighborVertex(
    _Inout_ typename GraphType::Vertex3Type *Vertices3,
    _In_ typename GraphType::VertexType NeighborIndex,
    _In_ typename GraphType::EdgeType Edge,
    _Out_ uint32_t *NextFrontier,
    _Inout_ uint32_t *NextFrontierCount
    )
{
    using EdgeType = typename GraphType::EdgeType;
    using DegreeType = typename GraphType::DegreeType;
    using VertexType = typename GraphType::VertexType;
    using Vertex3Type = typename GraphType::Vertex3Type;
    using AtomicCASType = typename GraphType::AtomicVertex3CASType;

    cg::coalesced_group Group = cg::coalesced_threads();
    auto LabeledGroup = cg::labeled_partition(Group, NeighborIndex);

    const EdgeType CumulativeXor =
        cg::reduce(LabeledGroup, Edge, cg::bit_xor<EdgeType>());
    const DegreeType GroupSize = (DegreeType)LabeledGroup.num_threads();

    bool PushNeighbor = false;
    if (LabeledGroup.thread_rank() == 0) {
        Vertex3Type *Vertex = &Vertices3[NeighborIndex];
        if constexpr (sizeof(VertexType) == sizeof(uint32_t)) {
            atomicXor((uint32_t *)&Vertex->Edges, (uint32_t)CumulativeXor);
            const uint32_t OldDeg =
                atomicSub((uint32_t *)&Vertex->Degree, (uint32_t)GroupSize);
            PushNeighbor = (OldDeg > (uint32_t)GroupSize) &&
                           ((OldDeg - (uint32_t)GroupSize) == 1u);
        } else {
            AtomicCASType *Address = reinterpret_cast<AtomicCASType *>(Vertex);
            AtomicCASType CurAtomic = *(const volatile AtomicCASType *)Address;
            DegreeType PrevDeg = 0;
            for (;;) {
                Vertex3Type PrevVtx;
                PrevVtx.Combined.AsLargestIntegral = CurAtomic;
                PrevDeg = PrevVtx.Degree;

                Vertex3Type NextVtx;
                NextVtx.Degree = (DegreeType)(PrevDeg - GroupSize);
                NextVtx.Edges = (EdgeType)(PrevVtx.Edges ^ CumulativeXor);

                const AtomicCASType NextAtomic =
                    NextVtx.Combined.AsLargestIntegral;
                const AtomicCASType OldAtomic =
                    atomicCAS(Address, CurAtomic, NextAtomic);
                if (OldAtomic == CurAtomic) {
                    break;
                }
                CurAtomic = OldAtomic;
            }
            PushNeighbor =
                (PrevDeg > GroupSize) &&
                ((DegreeType)(PrevDeg - GroupSize) == (DegreeType)1);
        }
    }

    LabeledGroup.sync();

    if (PushNeighbor) {
        const uint32_t Slot = GraphCuClaimFrontierSlot(NextFrontierCount);
        NextFrontier[Slot] = (uint32_t)NeighborIndex;
    }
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
    const uint32_t Stride = gridDim.x * blockDim.x;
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

    if (Tid == 0) {
        Graph->Flags.Shrinking = TRUE;
        Counters[PH_CU_COUNTER_NEXT_FRONTIER] = 0u;
        Counters[PH_CU_COUNTER_CURR_FRONTIER] = 0u;
        Counters[PH_CU_COUNTER_ROUND_COUNT] = 0u;
        Counters[PH_CU_COUNTER_PREV_ORDER] = NumberOfKeys;
        LevelStarts[0] = NumberOfKeys;
    }
    Grid.sync();

    //
    // Round 0: Parallel scan across all V vertices.
    //

    for (Vertex = Tid; Vertex < NumberOfVertices; Vertex += Stride) {
        GraphCuTryClaimLeafVertex<GraphType>(Vertices3,
                                             Edges3,
                                             OrderIndexAddr,
                                             Order,
                                             Peeled,
                                             Vertex);
    }
    Grid.sync();

    for (;;) {
        const int32_t PrevOrder = (int32_t)Counters[PH_CU_COUNTER_PREV_ORDER];
        const int32_t NewOrder = *(const volatile int32_t *)OrderIndexAddr;
        uint32_t NextCount;
        uint32_t *SwapFrontier;

        if (NewOrder >= PrevOrder) {
            break;
        }

        if (Tid == 0) {
            const uint32_t Round = Counters[PH_CU_COUNTER_ROUND_COUNT];
            LevelStarts[Round + 1u] = (uint32_t)(NewOrder > 0 ? NewOrder : 0);
            Counters[PH_CU_COUNTER_ROUND_COUNT] = Round + 1u;
            Counters[PH_CU_COUNTER_NEXT_FRONTIER] = 0u;
        }

        if (NewOrder <= 0) {
            Grid.sync();
            break;
        }

        Grid.sync();

        //
        // Peel edges claimed in this round and collect newly created degree-1
        // neighbors into NextFrontier in O(peeled_edges) work.
        //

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

        Grid.sync();

        NextCount = Counters[PH_CU_COUNTER_NEXT_FRONTIER];
        if (Tid == 0) {
            Counters[PH_CU_COUNTER_PREV_ORDER] = (uint32_t)NewOrder;
            Counters[PH_CU_COUNTER_CURR_FRONTIER] = NextCount;
        }

        if (NextCount == 0u) {
            Grid.sync();
            break;
        }

        SwapFrontier = CurrFrontier;
        CurrFrontier = NextFrontier;
        NextFrontier = SwapFrontier;

        Grid.sync();

        //
        // Subsequent rounds scan ONLY the active degree-1 candidate frontier.
        //

        for (Index = Tid; Index < NextCount; Index += Stride) {
            GraphCuTryClaimLeafVertex<GraphType>(Vertices3,
                                                 Edges3,
                                                 OrderIndexAddr,
                                                 Order,
                                                 Peeled,
                                                 CurrFrontier[Index]);
        }

        Grid.sync();
    }

    if (Tid == 0) {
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
    uint32_t Vertex;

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
    const uint32_t Stride = gridDim.x * blockDim.x;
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
    Grid.sync();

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
        Grid.sync();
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
    uint32_t RoundCount;
    uint32_t Deleted;

    if (!ForceHostWaveLoop &&
        !ForceTailLaunch &&
        NumberOfVertices <= PH_CU_SINGLE_BLOCK_MAX_VERTICES) {
        GraphCuIsAcyclicSingleBlockKernel<GraphType>
            <<<1u, PH_CU_SINGLE_BLOCK_THREADS, 0, Stream>>>(DeviceGraph);
        CUDA_CALL(cudaGetLastError());
        return S_OK;
    }

#if CUDART_VERSION >= 12000
    if (!ForceHostWaveLoop) {
        Blocks = (NumberOfVertices + Threads - 1u) / Threads;
        if (Blocks == 0u) {
            Blocks = 1u;
        }
        if (Blocks > 4096u) {
            Blocks = 4096u;
        }
        GraphCuPeelInitKernel<GraphType><<<1u, 1u, 0, Stream>>>(DeviceGraph);
        GraphCuPeelScanAllKernel<GraphType>
            <<<Blocks, Threads, 0, Stream>>>(DeviceGraph);
        GraphCuPeelAfterScanDeviceKernel<GraphType>
            <<<1u, 1u, 0, Stream>>>(DeviceGraph, 0u);
        CUDA_CALL(cudaGetLastError());
        return S_OK;
    }
#endif

    FrontierA = (uint32_t *)HostGraph->CuVertexLocks;
    FrontierB = FrontierA + NumberOfVertices;
    Counters = (uint32_t *)HostGraph->CuEdgeLocks;
    LevelStarts = Counters + PH_CU_LEVEL_STARTS_OFFSET;

    Blocks = (NumberOfVertices + Threads - 1u) / Threads;
    if (Blocks == 0u) {
        Blocks = 1u;
    }
    if (Blocks > 2048u) {
        Blocks = 2048u;
    }

    GraphCuPeelInitKernel<GraphType><<<1u, 1u, 0, Stream>>>(DeviceGraph);
    GraphCuPeelScanAllKernel<GraphType><<<Blocks, Threads, 0, Stream>>>(
        DeviceGraph);

    PrevOrder = (int32_t)NumberOfKeys;
    RoundCount = 0u;
    CurrFrontier = FrontierA;
    NextFrontier = FrontierB;

    for (;;) {
        int32_t NewOrder = 0;
        uint32_t ClampedOrder;
        uint32_t PeeledThisRound;
        uint32_t NextCount = 0u;
        uint32_t *SwapFrontier;
        ULONG ApplyBlocks;
        ULONG ScanBlocks;

        CUDA_CALL(cudaMemcpyAsync(&NewOrder,
                                  (const void *)&DeviceGraph->OrderIndex,
                                  sizeof(NewOrder),
                                  cudaMemcpyDeviceToHost,
                                  Stream));
        CUDA_CALL(cudaStreamSynchronize(Stream));

        if (NewOrder >= PrevOrder) {
            break;
        }

        ClampedOrder = (uint32_t)(NewOrder > 0 ? NewOrder : 0);
        CUDA_CALL(cudaMemcpyAsync(&LevelStarts[RoundCount + 1u],
                                  &ClampedOrder,
                                  sizeof(ClampedOrder),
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

        CUDA_CALL(cudaMemcpyAsync(&NextCount,
                                  &Counters[PH_CU_COUNTER_NEXT_FRONTIER],
                                  sizeof(NextCount),
                                  cudaMemcpyDeviceToHost,
                                  Stream));
        CUDA_CALL(cudaStreamSynchronize(Stream));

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
    }

    Deleted = NumberOfKeys - (uint32_t)(PrevOrder > 0 ? PrevOrder : 0);
    CUDA_CALL(cudaMemcpyAsync(&Counters[PH_CU_COUNTER_ROUND_COUNT],
                              &RoundCount,
                              sizeof(RoundCount),
                              cudaMemcpyHostToDevice,
                              Stream));
    CUDA_CALL(cudaMemcpyAsync((void *)&DeviceGraph->DeletedEdgeCount,
                              &Deleted,
                              sizeof(Deleted),
                              cudaMemcpyHostToDevice,
                              Stream));
    CUDA_CALL(cudaMemcpyAsync((void *)&DeviceGraph->CuIsAcyclicPhase1Attempts,
                              &RoundCount,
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
    uint32_t RoundCount = 0u;
    int32_t Round;

    if (!ForceHostWaveLoop &&
        !ForceTailLaunch &&
        NumberOfVertices <= PH_CU_SINGLE_BLOCK_MAX_VERTICES) {
        GraphCuAssignSingleBlockKernel<GraphType>
            <<<1u, PH_CU_SINGLE_BLOCK_THREADS, 0, Stream>>>(DeviceGraph);
        CUDA_CALL(cudaGetLastError());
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
        CUDA_CALL(cudaGetLastError());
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
    CUDA_CALL(cudaMemcpyAsync(&RoundCount,
                              &Counters[PH_CU_COUNTER_ROUND_COUNT],
                              sizeof(RoundCount),
                              cudaMemcpyDeviceToHost,
                              Stream));
    CUDA_CALL(cudaStreamSynchronize(Stream));

    if (RoundCount == 0u) {
        return S_OK;
    }

    {
        std::vector<uint32_t> HostLevels(RoundCount + 1u);
        CUDA_CALL(cudaMemcpyAsync(HostLevels.data(),
                                  DeviceLevelStarts,
                                  HostLevels.size() * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost,
                                  Stream));
        CUDA_CALL(cudaStreamSynchronize(Stream));

        for (Round = (int32_t)RoundCount - 1; Round >= 0; --Round) {
            const uint32_t Start = HostLevels[(size_t)Round + 1u];
            const uint32_t End = HostLevels[(size_t)Round];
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
        }
    }

    CUDA_CALL(cudaStreamSynchronize(Stream));
    return S_OK;
}

template<typename GraphType>
GLOBAL
VOID
GraphCuVerifyKernel(
    _In_ GraphType *Graph,
    _Inout_ uint32_t *Failures,
    const GRAPH_SEEDS GraphSeeds
    )
{
    using AssignedType = typename GraphType::AssignedType;
    using KeyType = typename GraphType::KeyType;
    using VertexPairType = typename GraphType::VertexPairType;

    uint32_t Index;
    uint32_t Result;
    KeyType Key;
    KeyType *Keys;
    VertexPairType Hash;
    const uint32_t NumberOfKeys = Graph->NumberOfKeys;
    const int32_t Stride = gridDim.x * blockDim.x;
    const uint32_t IndexMask = Graph->EdgeMask;
    auto HashFunction = GraphGetHashFunction(Graph);
    auto *Assigned = (AssignedType *)Graph->Assigned;

    Keys = (KeyType *)Graph->DeviceKeys;
    Index = GlobalThreadIndex();

    while (Index < NumberOfKeys) {
        Key = Keys[Index];
        Hash = GraphCuHashKey<GraphType>(Graph, HashFunction, Key, GraphSeeds);

        if (Hash.Vertex1 == Hash.Vertex2) {
            atomicAdd(Failures, 1u);
            Index += Stride;
            continue;
        }

        Result =
            ((uint32_t)Assigned[Hash.Vertex1] +
             (uint32_t)Assigned[Hash.Vertex2]) &
            IndexMask;

        if (Result != Index) {
            atomicAdd(Failures, 1u);
        }

        Index += Stride;
    }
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
    if (LaunchErr == cudaErrorCooperativeLaunchTooLarge ||
        LaunchErr == cudaErrorNotSupported) {
        (void)cudaGetLastError();
        return PH_E_NOT_IMPLEMENTED;
    }
    CUDA_CALL(LaunchErr);
    if (SyncStream) {
        CUDA_CALL(cudaStreamSynchronize(Stream));
    }
    return S_OK;
}

EXTERN_C
HOST
HRESULT
GraphCuIsAcyclicV2(
    _In_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    BOOLEAN IsAcyclic = FALSE;
    LONG DeviceOrderIndex = 0;
    ULONG DeviceDeletedEdges = 0;
    ULONG DeviceRoundCount = 0;
    HRESULT CoopResult;
    HRESULT FallbackHr;

    PGRAPH DeviceGraph;
    CUstream_st* Stream;
    PPH_CU_SOLVE_CONTEXT SolveContext;

    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;

    SolveContext = Graph->CuSolveContext;
    DeviceGraph = Graph->CuDeviceGraph;
    Stream = (CUstream_st *)SolveContext->Stream;

    if (IsUsingAssigned16(Graph)) {
        CoopResult = GraphCuTryLaunchCoopGraphKernel<GRAPH16>(
            (PVOID)GraphCuIsAcyclicCoopKernel<GRAPH16>,
            Graph->NumberOfVertices,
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
            Graph->NumberOfVertices,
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

    CUDA_CALL(cudaMemcpyAsync((PVOID)&DeviceOrderIndex,
                              (const void *)&DeviceGraph->OrderIndex,
                              sizeof(DeviceOrderIndex),
                              cudaMemcpyDeviceToHost,
                              Stream));

    CUDA_CALL(cudaMemcpyAsync((PVOID)&DeviceDeletedEdges,
                              (const void *)&DeviceGraph->DeletedEdgeCount,
                              sizeof(DeviceDeletedEdges),
                              cudaMemcpyDeviceToHost,
                              Stream));

    CUDA_CALL(cudaMemcpyAsync((PVOID)&DeviceRoundCount,
                              (const void *)&DeviceGraph->CuIsAcyclicPhase1Attempts,
                              sizeof(DeviceRoundCount),
                              cudaMemcpyDeviceToHost,
                              Stream));

    CUDA_CALL(cudaStreamSynchronize(Stream));

    Graph->CuIsAcyclicPhase1Attempts = (DeviceRoundCount > 0) ? DeviceRoundCount : 1u;
    Graph->DeletedEdgeCount = DeviceDeletedEdges;
    Graph->OrderIndex = DeviceOrderIndex;

    if (DeviceOrderIndex <= 0) {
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
GraphCuAssignV2(
    _In_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    HRESULT Result = S_OK;
    HRESULT CoopResult;
    ULONG CoopBlocks = 0;
    ULONG CoopThreads = 0;
    PGRAPH DeviceGraph;
    CUstream_st *Stream;
    PPH_CU_SOLVE_CONTEXT SolveContext;

    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;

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
GraphCuVerifyV2(
    _In_ PGRAPH Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    HRESULT Result = S_OK;
    CU_RESULT CuResult = cudaSuccess;
    uint32_t Failures = 0;
    uint32_t *DeviceFailures = nullptr;
    PGRAPH DeviceGraph;
    CUstream_st *Stream;
    PPH_CU_SOLVE_CONTEXT SolveContext;
    ULONG SharedMemory = SharedMemoryInBytes;

    SolveContext = Graph->CuSolveContext;
    DeviceGraph = Graph->CuDeviceGraph;
    Stream = (CUstream_st *)SolveContext->Stream;

    if (IsUsingAssigned16(Graph)) {
        Result = GetKernelConfig(Graph,
                                 (PVOID)GraphCuVerifyKernel<GRAPH16>,
                                 BlocksPerGrid,
                                 ThreadsPerBlock,
                                 SharedMemory);
    } else {
        Result = GetKernelConfig(Graph,
                                 (PVOID)GraphCuVerifyKernel<GRAPH32>,
                                 BlocksPerGrid,
                                 ThreadsPerBlock,
                                 SharedMemory);
    }

    if (FAILED(Result)) {
        goto End;
    }

    DeviceFailures =
        &((uint32_t *)Graph->CuEdgeLocks)[PH_CU_COUNTER_VERIFY_FAILS];

    CuResult = cudaMemsetAsync(DeviceFailures, 0, sizeof(*DeviceFailures), Stream);
    if (CuResult != cudaSuccess) {
        printf("Error %s at %s:%d\n",
               cudaGetErrorString(cudaGetLastError()),
               __FILE__,
               __LINE__-1);
        Result = PH_E_CUDA_ERROR;
        goto End;
    }

    if (IsUsingAssigned16(Graph)) {
        GraphCuVerifyKernel<GRAPH16><<<BlocksPerGrid,
                                       ThreadsPerBlock,
                                       SharedMemory,
                                       Stream>>>((PGRAPH16)DeviceGraph,
                                                 DeviceFailures,
                                                 Graph->GraphSeeds);
    } else {
        GraphCuVerifyKernel<GRAPH32><<<BlocksPerGrid,
                                       ThreadsPerBlock,
                                       SharedMemory,
                                       Stream>>>((PGRAPH32)DeviceGraph,
                                                 DeviceFailures,
                                                 Graph->GraphSeeds);
    }

    CuResult = cudaMemcpyAsync(&Failures,
                               DeviceFailures,
                               sizeof(Failures),
                               cudaMemcpyDeviceToHost,
                               Stream);
    if (CuResult != cudaSuccess) {
        printf("Error %s at %s:%d\n",
               cudaGetErrorString(cudaGetLastError()),
               __FILE__,
               __LINE__-1);
        Result = PH_E_CUDA_ERROR;
        goto End;
    }

    CuResult = cudaStreamSynchronize(Stream);
    if (CuResult != cudaSuccess) {
        printf("Error %s at %s:%d\n",
               cudaGetErrorString(cudaGetLastError()),
               __FILE__,
               __LINE__-1);
        Result = PH_E_CUDA_ERROR;
        goto End;
    }

    if (Failures > 0) {
        Result = PH_E_TABLE_VERIFICATION_FAILED;
    }

End:
    return Result;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab filetype=cuda formatoptions=croql   :

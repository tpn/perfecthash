/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashOnlineJitCudaRuntime.cuh

Abstract:

    CUDA C++17 lookup for detached online tables. Call Prepare in a CUDA
    translation unit built with nvcc or Clang CUDA. Call Launch from that
    unit or any host C++17 caller linked to the same CUDA runtime. No
    source generation or driver module management is required. Construct
    PLAN with Prepare() and rebuild CUDA and host C++ translation units
    together when updating this header.

--*/

#pragma once

#include "PerfectHashCudaDeviceView.cuh"

#if defined(__CUDACC__) || defined(__CUDA__) || \
    __has_include(<cuda_runtime_api.h>)
#if defined(__CUDACC__) || defined(__CUDA__)
#include <cuda_runtime.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__clang__) && \
    __has_include(<cuda_pipeline_primitives.h>)
#include <cuda_pipeline_primitives.h>
#define PH_ONLINE_USE_PIPELINE 1
#endif
#include <array>
#include <type_traits>
#else
#include <cuda_runtime_api.h>
#endif
#include <limits.h>

// Consecutive keys per thread for aligned, non-streaming batches.
#define PH_ONLINE_JIT_CUDA_VECTOR_ITEMS 4

namespace perfecthash::cuda {

using DESCRIPTOR = PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR;

namespace detail {

struct SCHEDULE {
    uint32_t ShiftA;
    uint32_t ShiftB;
    uint32_t ShiftC;
    bool Streaming;
    size_t FullCount;
};

} // namespace detail

struct PLAN {
    const void *Kernel;
    int Blocks;
    int Threads;
    size_t SharedBytes;
    size_t Count;
    DESCRIPTOR Descriptor;
    const void *MembershipKernel;
    detail::SCHEDULE Schedule;
    const void *VectorKernel;
    const void *VectorMembershipKernel;
};

//
// Launch asynchronously in the CUDA context where Prepare succeeded.
// Prepare a separate plan in each context, even on the same device. Treat
// the plan as immutable. Supply naturally aligned, non-overlapping device arrays
// for the packed table (4-byte aligned for PilotMphf), Count original-width
// keys and Count results. If supplied, OrderedBuildKeys must contain all
// original-width build keys in slot order. Misses then return UINT32_MAX.
//

inline cudaError_t
Launch(
    const PLAN &Plan,
    const void *TableData,
    const void *Keys,
    uint32_t *Indexes,
    const void *OrderedBuildKeys = nullptr,
    cudaStream_t Stream = nullptr
    )
{
    const void *Vector = OrderedBuildKeys ? Plan.VectorMembershipKernel :
                                           Plan.VectorKernel;
    const void *Kernel = OrderedBuildKeys ? Plan.MembershipKernel : Plan.Kernel;
    if (Vector && ((uintptr_t(Keys) | uintptr_t(Indexes)) & 15) == 0) {
        Kernel = Vector;
    }
    if (!Kernel || !TableData || !Keys || !Indexes ||
        (Plan.Descriptor.Flags == PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT &&
         uintptr_t(TableData) % alignof(uint32_t))) {
        return cudaErrorInvalidValue;
    }

    void *Arguments[] = {
        const_cast<DESCRIPTOR *>(&Plan.Descriptor),
        const_cast<detail::SCHEDULE *>(&Plan.Schedule), &TableData, &Keys,
        &Indexes, &OrderedBuildKeys, const_cast<size_t *>(&Plan.Count)
    };
    return cudaLaunchKernel(Kernel, dim3(Plan.Blocks), dim3(Plan.Threads),
                            Arguments, Plan.SharedBytes, Stream);
}

#if defined(__CUDACC__) || defined(__CUDA__)

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 11 || \
     (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7)) && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define PH_ONLINE_GRID_CONSTANT __grid_constant__
#else
#define PH_ONLINE_GRID_CONSTANT
#endif

namespace detail {

inline constexpr unsigned Items = PH_ONLINE_JIT_CUDA_VECTOR_ITEMS;

// Keep native 32-bit input, exact run counts and parallel prefix distinct
// from the public PH_ONLINE_JIT_CUDA_DOWNSIZE_* mode constants.
enum class EXTRACTION : unsigned {
    Runs0 = 0,
    Runs1 = 1,
    Runs2 = 2,
    Runs3 = 3,
    Runs4 = 4,
    Prefix = 5,
    Native = UINT_MAX
};

template<EXTRACTION Kind>
__device__ __forceinline__ uint32_t
Extract(const DESCRIPTOR &D, uint64_t Key)
{
    constexpr auto Runs = unsigned(Kind);
    if constexpr (Kind == EXTRACTION::Runs0) {
        return 0;
    } else if constexpr (Runs < unsigned(EXTRACTION::Prefix)) {
        uint32_t Result = 0;
#pragma unroll
        for (unsigned Run = 0; Run < Runs; ++Run) {
            Result |= uint32_t(Key >> D.RunShift[Run]) & D.RunMask[Run];
        }
        return Result;
    } else if constexpr (Kind == EXTRACTION::Prefix) {
        Key &= D.Info.DownsizeBitmap;
#pragma unroll
        for (unsigned Stage = 0; Stage < 6; ++Stage) {
            const uint64_t Move = Key & D.MoveMask[Stage];
            Key = (Key ^ Move) | (Move >> (1u << Stage));
        }
    }
    return uint32_t(Key);
}

// Preserve the mode-indexed helper used by standalone CUDA consumers.
template<unsigned Mode>
__device__ __forceinline__ uint32_t
Downsize(const DESCRIPTOR &D, uint64_t Key)
{
    static_assert(Mode == PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE ||
                  Mode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS ||
                  Mode == PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX,
                  "Expected a PH_ONLINE_JIT_CUDA_DOWNSIZE_* mode");
    if constexpr (Mode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS) {
        return Extract<EXTRACTION::Runs4>(D, Key);
    } else if constexpr (Mode == PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX) {
        return Extract<EXTRACTION::Prefix>(D, Key);
    }
    return uint32_t(Key);
}

template<unsigned Hash, bool FastRange, bool Bipartite>
__device__ __forceinline__ uint2
Vertices(const DESCRIPTOR &D, const SCHEDULE &Schedule, uint32_t Key)
{
    return ChmVertices<Hash, FastRange, Bipartite>(
        D, Schedule.ShiftA, Schedule.ShiftB, Schedule.ShiftC, Key);
}

template<unsigned Hash, bool FastRange>
__device__ __forceinline__ uint2
Vertices(const DESCRIPTOR &D, uint32_t Key)
{
    const SCHEDULE Schedule{
        D.Info.Seed3 & 31u,
        (D.Info.Seed3 >> 8) & 31u,
        (D.Info.Seed3 >> 16) & 31u,
        false,
        0
    };
    return Vertices<Hash, FastRange, true>(D, Schedule, Key);
}

template<bool Smem, class T>
__device__ __forceinline__ T
Load(const T *Address)
{
    if constexpr (Smem) {
        return *Address;
    }
    return __ldg(Address);
}

template<class Key>
__device__ __forceinline__ Key
LoadStreaming(const Key *Address)
{
#if defined(__clang__) && defined(__CUDA__)
    Key Value;
    if constexpr (sizeof(Key) == 4) {
        asm("ld.global.cs.u32 %0, [%1];"
            : "=r"(Value) : "l"(Address) : "memory");
    } else {
        asm("ld.global.cs.u64 %0, [%1];"
            : "=l"(Value) : "l"(Address) : "memory");
    }
    return Value;
#else
    return __ldcs(Address);
#endif
}

__device__ __forceinline__ void
StoreStreaming(uint32_t *Address, uint32_t Value)
{
#if defined(__clang__) && defined(__CUDA__)
    asm volatile("st.global.cs.u32 [%0], %1;"
                 : : "l"(Address), "r"(Value) : "memory");
#else
    __stcs(Address, Value);
#endif
}

__device__ __forceinline__ bool
Aligned16(
    const void *First,
    const void *Second
    )
{
    return ((uintptr_t(First) | uintptr_t(Second)) & 15) == 0;
}

__device__ __forceinline__ void
CopyPilotWord(
    uint8_t *Output,
    const uint8_t *Input
    )
{
#ifdef PH_ONLINE_USE_PIPELINE
    __pipeline_memcpy_async(Output, Input, 4);
#else
    *reinterpret_cast<uint32_t *>(Output) =
        __ldg(reinterpret_cast<const uint32_t *>(Input));
#endif
}

template<class T>
__device__ __forceinline__ void
LoadTableToSmem(
    T *Dest,
    const T *Source,
    unsigned Bytes
    )
{
    unsigned Index;
    const unsigned End = Bytes & ~15u;
    auto *Output = reinterpret_cast<uint8_t *>(Dest);
    const auto *Input = reinterpret_cast<const uint8_t *>(Source);

    if (Aligned16(Dest, Source)) {
        for (Index = threadIdx.x * 16; Index < End; Index += blockDim.x * 16) {
#ifdef PH_ONLINE_USE_PIPELINE
            __pipeline_memcpy_async(Output + Index, Input + Index, 16);
#else
            *reinterpret_cast<uint4 *>(Output + Index) =
                __ldg(reinterpret_cast<const uint4 *>(Input + Index));
#endif
        }
#ifdef PH_ONLINE_USE_PIPELINE
        __pipeline_commit();
#endif
        for (Index = End + threadIdx.x; Index < Bytes; Index += blockDim.x) {
            Output[Index] = Input[Index];
        }
#ifdef PH_ONLINE_USE_PIPELINE
        __pipeline_wait_prior(0);
#endif
    } else if constexpr (sizeof(T) == 1) {
        //
        // Packed pilot tables can start on any word boundary. Issue
        // independent word copies before the remaining words and bytes.
        //
        constexpr unsigned Group = 8;
        const unsigned Step = blockDim.x * 4;
        const unsigned WordsEnd = Bytes & ~3u;
        Index = threadIdx.x * 4;
        for (; Index + (Group - 1) * Step < WordsEnd; Index += Group * Step) {
#pragma unroll
            for (unsigned Item = 0; Item < Group; ++Item) {
                const unsigned Offset = Index + Item * Step;
                CopyPilotWord(Output + Offset, Input + Offset);
            }
        }
        for (; Index < WordsEnd; Index += Step) {
            CopyPilotWord(Output + Index, Input + Index);
        }
#ifdef PH_ONLINE_USE_PIPELINE
        __pipeline_commit();
#endif
        for (Index = WordsEnd + threadIdx.x; Index < Bytes; Index += blockDim.x) {
            Output[Index] = Input[Index];
        }
#ifdef PH_ONLINE_USE_PIPELINE
        __pipeline_wait_prior(0);
#endif
    } else {
        for (Index = threadIdx.x; Index < Bytes / sizeof(T);
             Index += blockDim.x) {
            Dest[Index] = __ldg(Source + Index);
        }
    }
    __syncthreads();
}

#undef PH_ONLINE_USE_PIPELINE

template<class K, bool SinglePart>
struct Pilot {
    using Key = K;
    using Element = uint8_t;

    template<bool Smem, unsigned Items>
    __device__ __forceinline__ static void
    Lookup(const DESCRIPTOR &D, const SCHEDULE &, const Element *Data,
           const Key (&Input)[Items], uint32_t (&Slots)[Items])
    {
        using Ref = static_mphf_ref<Key, Smem ? staging::table : staging::none,
                                    SinglePart>;
        Ref::decode(D, Data).lookup_tile(Input, Slots);
    }
};

//
// Use a separate specialization for streaming. Misaligned, non-streaming
// batches also use striped probes but benefit from a different schedule.
//
struct StreamingPilot64 : Pilot<uint64_t, true> {};

template<class T, EXTRACTION Kind, unsigned Hash, bool FastRange,
         bool Bipartite>
struct Chm {
    using Key =
        std::conditional_t<Kind == EXTRACTION::Native, uint32_t, uint64_t>;
    using Element = T;

    template<bool Smem, unsigned Items>
    __device__ __forceinline__ static void
    Lookup(const DESCRIPTOR &D, const SCHEDULE &Schedule, const Element *Data,
           const Key (&Input)[Items], uint32_t (&Slots)[Items])
    {
        uint2 Pair[Items];
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            const uint32_t Value = Extract<Kind>(D, Input[I]);
            Pair[I] = Vertices<Hash, FastRange, Bipartite>(D, Schedule, Value);
        }
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            const uint32_t Y = Load<Smem>(Data + Pair[I].y);
            const uint32_t X = Load<Smem>(Data + Pair[I].x);
            Slots[I] = (X + Y) & D.Info.IndexMask;
        }
    }
};

template<class Shape, bool Smem, bool CheckMembership, bool Vector,
         unsigned Items>
__device__ __forceinline__ void
ProbeTile(
    const DESCRIPTOR &D,
    const SCHEDULE &Schedule,
    const typename Shape::Element *Data,
    const typename Shape::Key *Keys,
    uint32_t *Indexes,
    const typename Shape::Key *OrderedBuildKeys
    )
{
    using Key = typename Shape::Key;
    Key Input[Items];
    uint32_t Slots[Items];
    unsigned Index;

    //
    // Vector tiles assign four consecutive keys to each thread. Scalar
    // tiles stripe the rows across threads to keep each row coalesced.
    //
    if constexpr (Vector && Items == 1) {
        Input[0] = __ldg(Keys);
    } else if constexpr (Vector) {
        if constexpr (sizeof(Key) == 4) {
            const uint4 Values = __ldg(reinterpret_cast<const uint4 *>(Keys));
            Input[0] = Values.x;
            Input[1] = Values.y;
            Input[2] = Values.z;
            Input[3] = Values.w;
        } else {
            const auto *Pairs = reinterpret_cast<const ulonglong2 *>(Keys);
            const ulonglong2 First = __ldg(Pairs);
            const ulonglong2 Second = __ldg(Pairs + 1);
            Input[0] = First.x;
            Input[1] = First.y;
            Input[2] = Second.x;
            Input[3] = Second.y;
        }
    } else if (Schedule.Streaming) {
#pragma unroll
        for (Index = 0; Index < Items; ++Index) {
            Input[Index] = LoadStreaming(Keys + Index * blockDim.x);
        }
    } else {
#pragma unroll
        for (Index = 0; Index < Items; ++Index) {
            Input[Index] = __ldg(Keys + Index * blockDim.x);
        }
    }

    Shape::template Lookup<Smem>(D, Schedule, Data, Input, Slots);

    if constexpr (CheckMembership) {
        // Clamp the read so all lanes can issue it together. Out-of-range
        // candidates are misses even if the last key compares equal.
        const uint32_t Last = uint32_t(D.Info.NumberOfKeys) - 1;
#pragma unroll
        for (Index = 0; Index < Items; ++Index) {
            const uint32_t Slot = Slots[Index];
            const uint32_t Safe = Slot < Last ? Slot : Last;
            const Key Member = __ldg(OrderedBuildKeys + Safe);
            //
            // Compare vector inputs unconditionally. Short-circuiting on
            // the slot can split a paired load for a constant projection.
            // Keep the original striped gather and comparison order.
            //
            const bool Match = Vector ?
                (Member == Input[Index] && Slot <= Last) :
                (Slot <= Last && Member == Input[Index]);
            Slots[Index] = Match ? Slot : UINT32_MAX;
        }
    }

    if constexpr (Vector && Items == 1) {
        *Indexes = Slots[0];
    } else if constexpr (Vector) {
        *reinterpret_cast<uint4 *>(Indexes) =
            make_uint4(Slots[0], Slots[1], Slots[2], Slots[3]);
    } else if (Schedule.Streaming) {
#pragma unroll
        for (Index = 0; Index < Items; ++Index) {
            StoreStreaming(Indexes + Index * blockDim.x, Slots[Index]);
        }
    } else {
#pragma unroll
        for (Index = 0; Index < Items; ++Index) {
            Indexes[Index * blockDim.x] = Slots[Index];
        }
    }
}

//
// Clang CUDA can allocate more than 64 registers per thread for staged
// Prefix membership checks. Preserve explicit 1024-thread launches.
//
template<class Shape, bool Smem, bool CheckMembership, bool Vector>
__global__ void
#if defined(__clang__)
__launch_bounds__(1024)
#endif
Probe(
    const PH_ONLINE_GRID_CONSTANT DESCRIPTOR D,
    const PH_ONLINE_GRID_CONSTANT SCHEDULE Schedule,
    const typename Shape::Element *Data,
    const typename Shape::Key *Keys,
    uint32_t *Indexes,
    const typename Shape::Key *OrderedBuildKeys,
    size_t Count
    )
{
    using Element = typename Shape::Element;
    const size_t Tile = size_t(blockDim.x) * Items;
    const size_t Stride = Tile * gridDim.x;
    const size_t First = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t Step = size_t(gridDim.x) * blockDim.x;
    const size_t End = Vector ? Count - Count % Items : Schedule.FullCount;
    size_t Base;
    size_t TailStep;

    if constexpr (Smem) {
        extern __shared__ __align__(16) uint8_t Shared[];
        auto *Local = reinterpret_cast<Element *>(Shared);
        unsigned Bytes;

        asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(Bytes));
        if (Bytes < D.TableDataSizeInBytes) {
            for (Base = First; Base < Count; Base += Step) {
                Indexes[Base] = UINT32_MAX;
            }
            return;
        }
        // A misaligned slice may not need the final vector block.
        if constexpr (!Vector) {
            const size_t Row = size_t(blockIdx.x) * blockDim.x;
            if (Row >= End / Items && Row >= Count - End) {
                return;
            }
        }
        LoadTableToSmem(Local, Data, unsigned(D.TableDataSizeInBytes));
        Data = Local;
    }

    //
    // A vector needs just four keys. Striped loads need a complete block
    // tile so that each row stays within the batch.
    //
    Base = Vector ? First * Items : blockIdx.x * Tile + threadIdx.x;
    for (; Base < End; Base += Stride) {
        ProbeTile<Shape, Smem, CheckMembership, Vector, Items>(
            D, Schedule, Data, Keys + Base, Indexes + Base, OrderedBuildKeys);
    }

    //
    // Direct striped grids retain the original partial block and row
    // stride. A staged grid can end before that block, so share its
    // tail across resident blocks just like the vector tail.
    //
    if constexpr (Vector || Smem) {
        Base = End + First;
    }

    //
    // Derive the striped pilot tail step from the tile stride here.
    // Carrying a separate grid step through the tile loop can delay two
    // of the four streaming loads until after the first shared lookup
    // on sm_70 and sm_90. Other shapes have different register limits.
    //
    if constexpr (std::is_same_v<Shape, StreamingPilot64>) {
        TailStep = Stride / Items;
    } else {
        TailStep = (Vector || Smem) ? Step : blockDim.x;
    }
    for (; Base < Count; Base += TailStep) {
        ProbeTile<Shape, Smem, CheckMembership, Vector, 1>(
            D, Schedule, Data, Keys + Base, Indexes + Base, OrderedBuildKeys);
    }
}

#undef PH_ONLINE_GRID_CONSTANT

// The alignment and membership check are known only at launch.
struct KERNELS {
    const void *Index;
    const void *Membership;
    const void *VectorIndex;
    const void *VectorMembership;
};

template<class Shape, bool Smem>
inline KERNELS
SelectKernels()
{
    return {
        reinterpret_cast<const void *>(Probe<Shape, Smem, false, false>),
        reinterpret_cast<const void *>(Probe<Shape, Smem, true, false>),
        reinterpret_cast<const void *>(Probe<Shape, Smem, false, true>),
        reinterpret_cast<const void *>(Probe<Shape, Smem, true, true>)
    };
}

template<class Shape>
inline KERNELS
SelectStaging(bool Smem)
{
    return Smem ? SelectKernels<Shape, true>() : SelectKernels<Shape, false>();
}

template<class Key>
inline KERNELS
SelectPilot(const DESCRIPTOR &D, bool Smem)
{
    if (!static_mphf_ref<Key>::valid(D)) {
        return {};
    }
    return D.NumParts == 1 ? SelectStaging<Pilot<Key, true>>(Smem)
                           : SelectStaging<Pilot<Key, false>>(Smem);
}

template<class Element, bool FastRange, bool Bipartite, EXTRACTION Kind>
inline KERNELS
SelectHash(uint32_t Hash, bool Smem)
{
    // All six hashes map an empty bitmap to the same vertex pair.
#define PH_SELECT_HASH(Name)                                                \
    case PhOnlineJitHash##Name:                                             \
        return SelectStaging<Chm<Element, Kind,                             \
                                 (Kind != EXTRACTION::Runs0)                \
                                     ? PhOnlineJitHash##Name : 0,           \
                                 FastRange, Bipartite>>(Smem)

    switch (Hash) {
        PH_SELECT_HASH(MultiplyShiftR);
        PH_SELECT_HASH(MultiplyShiftRX);
        PH_SELECT_HASH(Mulshrolate2RX);
        PH_SELECT_HASH(Mulshrolate4RX);
        PH_SELECT_HASH(XorShiftMultiplyRX);
        PH_SELECT_HASH(MultiplyXorShiftMultiplyRX);
    }
    return {};
#undef PH_SELECT_HASH
}

template<class Element, bool FastRange, bool Bipartite>
inline KERNELS
SelectChm(const DESCRIPTOR &D, bool Smem)
{
#define PH_SELECT_RUNS(Count)                                                \
    case Count:                                                              \
        return SelectHash<Element, FastRange, Bipartite,                     \
                          EXTRACTION::Runs##Count>(D.Info.HashFunctionId, Smem)

    switch (D.DownsizeMode) {
        case PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE:
            return SelectHash<Element, FastRange, Bipartite,
                              EXTRACTION::Native>(D.Info.HashFunctionId, Smem);
        case PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS:
            switch (D.RunCount) {
                PH_SELECT_RUNS(0);
                PH_SELECT_RUNS(1);
                PH_SELECT_RUNS(2);
                PH_SELECT_RUNS(3);
                PH_SELECT_RUNS(4);
            }
            return {};
        case PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX:
            return SelectHash<Element, FastRange, Bipartite,
                              EXTRACTION::Prefix>(D.Info.HashFunctionId, Smem);
    }
    return {};
#undef PH_SELECT_RUNS
}

template<class Element>
inline KERNELS
SelectGraph(const DESCRIPTOR &D, bool Smem)
{
    if (D.Flags & PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE) {
        return SelectChm<Element, true, true>(D, Smem);
    }
    if (D.SecondOffset) {
        return SelectChm<Element, false, true>(D, Smem);
    }
    return SelectChm<Element, false, false>(D, Smem);
}

inline bool
ZeroRuns(const DESCRIPTOR &D)
{
    for (unsigned I = 0; I < 4; ++I) {
        if (D.RunShift[I] || D.RunMask[I]) {
            return false;
        }
    }
    return true;
}

inline bool
ZeroMoves(const DESCRIPTOR &D)
{
    for (unsigned Stage = 0; Stage < 6; ++Stage) {
        if (D.MoveMask[Stage]) {
            return false;
        }
    }
    return true;
}

// Verify the exact extraction schedule before specializing on RunCount.
// Each skipped zero increases the right shift for all subsequent runs.
// Set bits fill consecutive positions in the 32-bit output.
inline bool
ValidRuns(const DESCRIPTOR &D)
{
    uint64_t Bits = D.Info.DownsizeBitmap;
    unsigned Shift = 0;
    unsigned Output = 0;
    if (!ZeroMoves(D) || D.RunCount > 4 ||
        (!D.RunCount && D.Info.NumberOfKeys != 1)) {
        return false;
    }
    for (unsigned I = 0; I < 4; ++I) {
        uint32_t Mask = 0;
        if (I < D.RunCount) {
            if (!Bits) {
                return false;
            }
            while (!(Bits & 1)) {
                Bits >>= 1;
                ++Shift;
            }
            if (D.RunShift[I] != Shift) {
                return false;
            }
            do {
                if (Output == 32) {
                    return false;
                }
                Mask |= 1u << Output++;
                Bits >>= 1;
            } while (Bits & 1);
        } else if (D.RunShift[I]) {
            return false;
        }
        if (D.RunShift[I] >= 64 || D.RunMask[I] != Mask) {
            return false;
        }
    }
    return !Bits;
}

inline bool
ValidPrefix(const DESCRIPTOR &D)
{
    uint64_t Bits = D.Info.DownsizeBitmap;
    unsigned Runs = 0;
    unsigned TotalBits = 0;
    if (!ZeroRuns(D)) {
        return false;
    }
    while (Bits) {
        while (!(Bits & 1)) {
            Bits >>= 1;
        }
        ++Runs;
        do {
            ++TotalBits;
            Bits >>= 1;
        } while (Bits & 1);
    }
    if (Runs <= 4 || D.RunCount != Runs || TotalBits > 32) {
        return false;
    }
    uint64_t Mask = D.Info.DownsizeBitmap;
    uint64_t Holes = (~Mask) << 1;
    for (unsigned Stage = 0; Stage < 6; ++Stage) {
        uint64_t Prefix = Holes;
        for (unsigned Step = 1; Step < 64; Step *= 2) {
            Prefix ^= Prefix << Step;
        }
        const uint64_t Move = Prefix & Mask;
        if (D.MoveMask[Stage] != Move) {
            return false;
        }
        Mask = (Mask ^ Move) | (Move >> (1u << Stage));
        Holes &= ~Prefix;
    }
    return true;
}

inline bool
ValidDownsize(const DESCRIPTOR &D)
{
    switch (D.DownsizeMode) {
        case PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE:
            return !D.Info.DownsizeBitmap && !D.RunCount &&
                   ZeroRuns(D) && ZeroMoves(D);
        case PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS:
            return ValidRuns(D);
        case PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX:
            return ValidPrefix(D);
    }
    return false;
}

inline KERNELS
Select(const DESCRIPTOR &D, bool Smem)
{
    const auto &Info = D.Info;
    const auto Width = Info.OriginalKeySizeInBytes;
    const auto Bytes = Info.AssignedElementSizeInBytes;
    if (D.SizeOfStruct != sizeof(D) ||
        D.HashAbiVersion != PH_ONLINE_JIT_HASH_ABI_VERSION ||
        !Info.NumberOfKeys ||
        Info.NumberOfKeys > UINT32_MAX || (Width != 4 && Width != 8) ||
        !Bytes || Info.NumberOfTableElements > SIZE_MAX / Bytes ||
        D.TableDataSizeInBytes != Info.NumberOfTableElements * Bytes) {
        return {};
    }

    if (D.Flags == PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) {
        return Width == 4 ? SelectPilot<uint32_t>(D, Smem)
                          : SelectPilot<uint64_t>(D, Smem);
    }

    constexpr auto Partition = PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE;
    constexpr auto Lemire = PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE;
    const bool FastRange = (D.Flags & Lemire) != 0;
    const bool Bipartite = (D.Flags & Partition) != 0;
    const uint64_t Range = uint64_t(Info.HashMask) + (FastRange ? 0u : 1u);
    if ((D.Flags & ~(Partition | Lemire)) || (FastRange && !Bipartite) ||
        Info.KeySizeInBytes != 4 || !Range ||
        Info.NumberOfTableElements > UINT32_MAX ||
        (Width == 4) != (D.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE) ||
        (FastRange ? !ValidFastRangeBanks(D) :
                     (Range + D.SecondOffset != Info.NumberOfTableElements ||
                      D.SecondOffset != (Bipartite ? Range : 0))) ||
        !ValidDownsize(D)) {
        return {};
    }
    if (Bytes == 2) {
        return SelectGraph<uint16_t>(D, Smem);
    }
    if (Bytes == 4) {
        return SelectGraph<uint32_t>(D, Smem);
    }
    return {};
}

//
// All variants must fit the same persistent grid. Consider widening when
// the narrower width needs a second tile on at least one SM. Prefer the
// wider block on occupancy ties to avoid staging extra copies.
//
inline cudaError_t
ChooseGrid(
    const std::array<const void *, 4> &Functions,
    size_t Count,
    size_t SharedBytes,
    int Sms,
    int MaxThreads,
    bool Automatic,
    int &Threads,
    int &BlockLimit
    )
{
    int64_t Best = 0;
    const int FirstWidth = Threads;
    int Width;

    for (Width = FirstWidth; Width <= MaxThreads; Width *= 2) {
        int Active = INT_MAX;
        int64_t Resident;

        if (Width > FirstWidth &&
            Count / Items <= uint64_t(Sms) * (Width / 2)) {
            break;
        }
        for (const void *Kernel : Functions) {
            int Blocks;
            if (!Kernel) {
                continue;
            }
            const auto Error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &Blocks, Kernel, Width, SharedBytes);
            if (Error != cudaSuccess) {
                return Error;
            }
            if (Blocks < Active) {
                Active = Blocks;
            }
        }
        if (Active < 1) {
            if (Width > FirstWidth) {
                continue;
            }
            return cudaErrorInvalidConfiguration;
        }
        Resident = int64_t(Width) * Active;
        if (Resident >= Best) {
            const int64_t Limit = int64_t(Sms) * Active;
            Best = Resident;
            Threads = Width;
            BlockLimit = Limit > INT_MAX ? INT_MAX : int(Limit);
        }
        if (!Automatic) {
            break;
        }
    }
    return cudaSuccess;
}

//
// Aligned, direct multi-part 64-bit pilot indexing. On SM 7 the vector
// kernel can run more blocks per SM, which helps above L2. On small-L2
// SM 8.6 devices vectors lost on very small tables and near L2 capacity.
// Later SM 10.x revisions and SM 12+ keep vectors across table sizes.
//
constexpr bool
UseVectorPilot64Index(
    int Major,
    int Minor,
    int CacheBytes,
    uint64_t TableBytes
    )
{
    if (Major == 7) {
        return TableBytes > size_t(CacheBytes);
    }
    if (Major == 8 && Minor == 6) {
        return CacheBytes > 0 && CacheBytes <= (2 << 20) &&
               TableBytes >= (256u << 10) &&
               TableBytes <= size_t(CacheBytes) / 2;
    }
    return (Major == 10 && Minor >= 7) || Major >= 12;
}

//
// Resolve all selectable kernels before timing launches. Request the
// device maximum opt-in size so concurrent prepares never lower it.
// Descriptor may be Plan.Descriptor. Replace Plan only on success.
//
inline cudaError_t
PreparePlan(
    PLAN &Plan,
    const DESCRIPTOR &Descriptor,
    size_t Count,
    bool Smem,
    bool Streaming,
    int Threads,
    bool Automatic
    )
{
    auto Kernels = Select(Descriptor, Smem);
    const auto &Info = Descriptor.Info;
    const bool Pilot64 =
        Descriptor.Flags == PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT &&
        Info.OriginalKeySizeInBytes == 8;
    const uint32_t Seed = Info.Seed3;
    size_t SharedBytes = 0;
    size_t Tile, Tiles;
    int Sms = 0;
    int BlockLimit = INT_MAX;
    int MaxThreads = 1024;
    int OptIn = 0;
    int Blocks;

    if (!Kernels.Index || !Count ||
        Count > SIZE_MAX / Info.OriginalKeySizeInBytes ||
        Threads <= 0 || Threads > 1024) {
        return cudaErrorInvalidValue;
    }

    if (Streaming) {
        Kernels.VectorIndex = Kernels.VectorMembership = nullptr;
        if (Smem && Pilot64 && Descriptor.NumParts == 1) {
            Kernels.Index = reinterpret_cast<const void *>(
                Probe<StreamingPilot64, true, false, false>);
        }
    } else if (!Smem && Pilot64 && Descriptor.NumParts > 1) {
        //
        // Each of the two 128-bit probe loads uses only half of each
        // 32-byte sector. Prefer coalesced stripes for the additional
        // membership gather even when both arrays fit in L2.
        //
        int Device, Major;
        int Minor = 0;
        int CacheBytes = 0;
        auto Error = cudaGetDevice(&Device);
        if (Error != cudaSuccess) {
            return Error;
        }
        Error = cudaDeviceGetAttribute(
            &Major, cudaDevAttrComputeCapabilityMajor, Device);
        if (Error != cudaSuccess) {
            return Error;
        }
        if (Major == 8 || Major == 10) {
            Error = cudaDeviceGetAttribute(
                &Minor, cudaDevAttrComputeCapabilityMinor, Device);
            if (Error != cudaSuccess) {
                return Error;
            }
        }
        if (Major == 7 || (Major == 8 && Minor == 6)) {
            Error = cudaDeviceGetAttribute(&CacheBytes, cudaDevAttrL2CacheSize,
                                           Device);
            if (Error != cudaSuccess) {
                return Error;
            }
        }
        Kernels.VectorMembership = nullptr;
        if (!UseVectorPilot64Index(Major, Minor, CacheBytes,
                                   Descriptor.TableDataSizeInBytes)) {
            Kernels.VectorIndex = nullptr;
        }
    }

    if (Smem) {
        int Device, Limit;
        cudaError_t Error = cudaGetDevice(&Device);
        if (Error != cudaSuccess) {
            return Error;
        }
        Error = cudaDeviceGetAttribute(&Sms, cudaDevAttrMultiProcessorCount,
                                       Device);
        if (Error != cudaSuccess) {
            return Error;
        }
        Error = cudaDeviceGetAttribute(
            &Limit, cudaDevAttrMaxSharedMemoryPerBlock, Device);
        if (Error != cudaSuccess) {
            return Error;
        }
        if (Descriptor.TableDataSizeInBytes > INT_MAX) {
            return cudaErrorInvalidConfiguration;
        }
        SharedBytes = (size_t(Descriptor.TableDataSizeInBytes) + 7) &
                      ~size_t(7);
        if (SharedBytes > size_t(Limit)) {
            Error = cudaDeviceGetAttribute(
                &Limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, Device);
            if (Error != cudaSuccess) {
                return Error;
            }
            if (SharedBytes > size_t(Limit)) {
                return cudaErrorInvalidConfiguration;
            }
            OptIn = Limit;
        }
    }

    // Resolve even lazily loaded kernels before the first launch.
    const std::array<const void *, 4> Functions = {
        Kernels.Index, Kernels.Membership,
        Kernels.VectorIndex, Kernels.VectorMembership
    };
    for (const void *Kernel : Functions) {
        cudaFuncAttributes Attributes;
        if (!Kernel) {
            continue;
        }
        if (OptIn) {
            const auto Error = cudaFuncSetAttribute(
                Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, OptIn);
            if (Error != cudaSuccess) {
                return Error;
            }
        }
        const auto Error = cudaFuncGetAttributes(&Attributes, Kernel);
        if (Error != cudaSuccess) {
            return Error;
        }
        if (Attributes.maxThreadsPerBlock < MaxThreads) {
            MaxThreads = Attributes.maxThreadsPerBlock;
        }
    }
    if (Threads > MaxThreads) {
        return cudaErrorInvalidConfiguration;
    }
    if (Smem) {
        const auto Error = ChooseGrid(Functions, Count, SharedBytes, Sms,
                                      MaxThreads, Automatic && !Streaming,
                                      Threads, BlockLimit);
        if (Error != cudaSuccess) {
            return Error;
        }
    }

    Tile = size_t(Threads) * Items;
    Tiles = 1 + (Count - 1) / Tile;
    if (Smem && Streaming) {
        //
        // Keep one scalar block per SM. Full tiles are striped, then
        // the grid drains the remainder in rows starting at block zero.
        // Skip a final copy if that block would receive no tail row.
        //
        const size_t FullTiles = Count / Tile;
        BlockLimit = Sms;
        if (FullTiles && Count % Tile <= FullTiles * Threads) {
            Tiles = FullTiles;
        }
    } else if (Smem) {
        //
        // Extra blocks must each reuse their copy for two full tiles.
        // For narrow blocks, also bound the bytes staged by the bytes
        // of input keys. Otherwise short batches copy more than they read.
        //
        const size_t Groups = Count / Items;
        const size_t Reusable = Count / Tile / 2;
        const size_t Copies = Count * Info.OriginalKeySizeInBytes / SharedBytes;
        const size_t Limit = Reusable < Copies ? Reusable : Copies;
        if (Limit < size_t(BlockLimit)) {
            BlockLimit = Limit > size_t(Sms) ? int(Limit) : Sms;
        }
        Tiles = Groups ? 1 + (Groups - 1) / Threads : 1;
    }
    Blocks = Tiles > size_t(BlockLimit) ? BlockLimit : int(Tiles);
    Plan = {Kernels.Index, Blocks, Threads, SharedBytes, Count, Descriptor,
            Kernels.Membership, {Seed & 31u, (Seed >> 8) & 31u,
                                 (Seed >> 16) & 31u, Streaming,
                                 Count - Count % Tile},
            Kernels.VectorIndex, Kernels.VectorMembership};
    return cudaSuccess;
}

} // namespace detail

//
// With staging, select a block width for the batch and resident warps.
// Direct and streaming lookups default to 256. Both overloads cap grids
// for staged lookups at the number of concurrently resident blocks.
//
inline cudaError_t
Prepare(
    PLAN &Plan,
    const DESCRIPTOR &Descriptor,
    size_t Count,
    bool Smem,
    bool Streaming = false
    )
{
    return detail::PreparePlan(Plan, Descriptor, Count, Smem, Streaming,
                               256, true);
}

inline cudaError_t
Prepare(
    PLAN &Plan,
    const DESCRIPTOR &Descriptor,
    size_t Count,
    bool Smem,
    bool Streaming,
    int Threads
    )
{
    return detail::PreparePlan(Plan, Descriptor, Count, Smem, Streaming,
                               Threads, false);
}

#endif // __CUDACC__ || __CUDA__

} // namespace perfecthash::cuda
#endif // CUDA Toolkit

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
#include <type_traits>
#else
#include <cuda_runtime_api.h>
#endif
#include <limits.h>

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
    const void *Kernel = OrderedBuildKeys ? Plan.MembershipKernel : Plan.Kernel;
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

inline constexpr unsigned Items = 4;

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
    const auto &Info = D.Info;
    const uint32_t Mask = Info.HashMask;
    uint32_t X = Key;
    uint32_t Y = Key;

    if constexpr (Hash == PhOnlineJitHashXorShiftMultiplyRX) {
        X ^= X >> Schedule.ShiftB;
        Y ^= Y >> Schedule.ShiftC;
    }
    X *= Info.Seed1;
    Y *= Info.Seed2;

    if constexpr (Hash == PhOnlineJitHashMultiplyShiftR) {
        if constexpr (FastRange) {
            X = __funnelshift_r(X, X, Schedule.ShiftA);
            Y = __funnelshift_r(Y, Y, Schedule.ShiftB);
        } else {
            X >>= Schedule.ShiftA;
            Y >>= Schedule.ShiftB;
        }
    } else {
        if constexpr (Hash == PhOnlineJitHashMulshrolate2RX ||
                      Hash == PhOnlineJitHashMulshrolate4RX) {
            X = __funnelshift_r(X, X, Schedule.ShiftB);
            Y = __funnelshift_r(Y, Y, Schedule.ShiftC);
        }
        if constexpr (Hash == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
            X ^= X >> Schedule.ShiftB;
            Y ^= Y >> Schedule.ShiftC;
        }
        if constexpr (Hash == PhOnlineJitHashMulshrolate4RX ||
                      Hash == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
            X *= Info.Seed4;
            Y *= Info.Seed5;
        }
        if constexpr (!FastRange) {
            X >>= Schedule.ShiftA;
            Y >>= Schedule.ShiftA;
        }
    }

    if constexpr (FastRange) {
        return make_uint2(__umulhi(X, Mask), Mask + __umulhi(Y, Mask));
    }
    const uint32_t Offset = Bipartite ? D.SecondOffset : 0;
    return make_uint2(X & Mask, Offset + (Y & Mask));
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

template<class T>
__device__ __forceinline__ void
LoadTableToSmem(T *Dest, const T *Source, unsigned Elements)
{
    // Issue independent reads in groups. The shared-memory capacity
    // check bounds Elements well below the 32-bit index limit.
    constexpr unsigned Group = 8;
    unsigned Index = threadIdx.x;
    for (; Index + (Group - 1) * blockDim.x < Elements;
         Index += Group * blockDim.x) {
#pragma unroll
        for (unsigned I = 0; I < Group; ++I) {
            const unsigned Offset = Index + I * blockDim.x;
            Dest[Offset] = __ldg(Source + Offset);
        }
    }
    for (; Index < Elements; Index += blockDim.x) {
        Dest[Index] = __ldg(Source + Index);
    }
    __syncthreads();
}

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
            const uint32_t X = Load<Smem>(Data + Pair[I].x);
            const uint32_t Y = Load<Smem>(Data + Pair[I].y);
            Slots[I] = (X + Y) & D.Info.IndexMask;
        }
    }
};

template<class Shape, bool Smem, bool CheckMembership, unsigned Items>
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

    // Branch once per tile for each I/O direction. This keeps the
    // streaming policy out of the Cartesian product of kernel shapes.
    if (Schedule.Streaming) {
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            Input[I] = LoadStreaming(Keys + I * blockDim.x);
        }
    } else {
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            Input[I] = __ldg(Keys + I * blockDim.x);
        }
    }

    Shape::template Lookup<Smem>(D, Schedule, Data, Input, Slots);

    if constexpr (CheckMembership) {
        // Clamp the read so all lanes can issue it together. Out-of-range
        // candidates are misses even if the last key compares equal.
        const uint32_t Last = uint32_t(D.Info.NumberOfKeys) - 1;
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            const uint32_t Slot = Slots[I];
            const uint32_t Safe = Slot < Last ? Slot : Last;
            const Key Member = __ldg(OrderedBuildKeys + Safe);
            Slots[I] = Slot <= Last && Member == Input[I] ? Slot : UINT32_MAX;
        }
    }

    if (Schedule.Streaming) {
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            StoreStreaming(Indexes + I * blockDim.x, Slots[I]);
        }
    } else {
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            Indexes[I * blockDim.x] = Slots[I];
        }
    }
}

template<class Shape, bool Smem, bool CheckMembership>
__global__ void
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
    using Key = typename Shape::Key;
    using Element = typename Shape::Element;
    const size_t Tile = size_t(blockDim.x) * Items;
    const size_t Stride = Tile * gridDim.x;
    const size_t Start = blockIdx.x * Tile + threadIdx.x;

    if constexpr (Smem) {
        extern __shared__ uint64_t Shared[];
        unsigned Bytes;
        asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(Bytes));
        auto *Local = reinterpret_cast<Element *>(Shared);
        bool Fits;
        if constexpr (sizeof(Element) == 1) {
            // The packed pilot image supports word copies and a byte tail.
            Fits = static_mphf_ref<Key>::decode(D, Data).load_to_smem(
                Local, Bytes);
        } else {
            Fits = Bytes >= D.TableDataSizeInBytes;
            if (Fits) {
                LoadTableToSmem(Local, Data,
                                unsigned(D.Info.NumberOfTableElements));
            }
        }
        if (!Fits) {
            const size_t First = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            for (size_t Index = First; Index < Count;
                 Index += size_t(gridDim.x) * blockDim.x) {
                Indexes[Index] = UINT32_MAX;
            }
            return;
        }
        Data = Local;
    }

    // Only one block can reach the final partial tile. Process its keys
    // one row at a time to keep bounds checks out of the full tiles.
    size_t Base = Start;
    for (; Base < Schedule.FullCount; Base += Stride) {
        ProbeTile<Shape, Smem, CheckMembership, Items>(
            D, Schedule, Data, Keys + Base, Indexes + Base, OrderedBuildKeys);
    }
    for (; Base < Count; Base += blockDim.x) {
        ProbeTile<Shape, Smem, CheckMembership, 1>(
            D, Schedule, Data, Keys + Base, Indexes + Base, OrderedBuildKeys);
    }
}

#undef PH_ONLINE_GRID_CONSTANT

// OrderedBuildKeys is a launch argument. Keep both functions in the plan
// so a single prepared table can serve checked and unchecked requests.
struct KERNELS {
    const void *Index;
    const void *Membership;
};

template<class Shape, bool Smem>
inline KERNELS
SelectKernels()
{
    return {
        reinterpret_cast<const void *>(Probe<Shape, Smem, false>),
        reinterpret_cast<const void *>(Probe<Shape, Smem, true>)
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
        Range + D.SecondOffset != Info.NumberOfTableElements ||
        D.SecondOffset != (Bipartite ? Range : 0) || !ValidDownsize(D)) {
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

} // namespace detail

//
// Resolve both precompiled kernels in the current context before timing
// launches. Smem caps the persistent grid at the SM count. Request the
// device maximum opt-in size so concurrent prepares never lower it.
// Descriptor may be Plan.Descriptor. Replace Plan only on success.
//

inline cudaError_t
Prepare(
    PLAN &Plan,
    const DESCRIPTOR &Descriptor,
    size_t Count,
    bool Smem,
    bool Streaming = false,
    int Threads = 256
    )
{
    const auto Kernels = detail::Select(Descriptor, Smem);
    if (!Kernels.Index || !Count ||
        Count > SIZE_MAX / Descriptor.Info.OriginalKeySizeInBytes ||
        Threads <= 0 || Threads > 1024) {
        return cudaErrorInvalidValue;
    }

    const size_t Tile = size_t(Threads) * detail::Items;
    const size_t Tiles = 1 + (Count - 1) / Tile;
    int Blocks = Tiles > INT_MAX ? INT_MAX : int(Tiles);
    size_t SharedBytes = 0;
    int OptIn = 0;
    if (Smem) {
        int Device, Limit, Sms;
        cudaError_t Error = cudaGetDevice(&Device);
        if (Error != cudaSuccess) {
            return Error;
        }
        Error = cudaDeviceGetAttribute(&Sms, cudaDevAttrMultiProcessorCount,
                                       Device);
        if (Error != cudaSuccess) {
            return Error;
        }
        if (Blocks > Sms) {
            Blocks = Sms;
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

    // Either kernel can be the first launch. Resolve both even with CUDA
    // lazy loading so setup never spills into a first membership lookup.
    const void *Functions[] = {Kernels.Index, Kernels.Membership};
    for (const void *Kernel : Functions) {
        cudaFuncAttributes Attributes;
        const auto Error = OptIn ?
            cudaFuncSetAttribute(Kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 OptIn) :
            cudaFuncGetAttributes(&Attributes, Kernel);
        if (Error != cudaSuccess) {
            return Error;
        }
    }
    const uint32_t Seed = Descriptor.Info.Seed3;
    const detail::SCHEDULE Schedule = {
        Seed & 31u, (Seed >> 8) & 31u, (Seed >> 16) & 31u,
        Streaming, Count - Count % Tile
    };
    Plan = {Kernels.Index, Blocks, Threads, SharedBytes, Count, Descriptor,
            Kernels.Membership, Schedule};
    return cudaSuccess;
}

#endif // __CUDACC__ || __CUDA__

} // namespace perfecthash::cuda
#endif // CUDA Toolkit

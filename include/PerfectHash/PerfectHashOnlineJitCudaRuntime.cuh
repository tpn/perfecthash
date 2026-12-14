/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashOnlineJitCudaRuntime.cuh

Abstract:

    CUDA C++17 lookup for detached online tables. Call Prepare in a CUDA
    translation unit built with nvcc or Clang CUDA. Call Launch from that
    unit or any host C++17 caller linked to the same CUDA runtime. No
    source generation or driver module management is required.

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

struct PLAN {
    const void *Kernel;
    int Blocks;
    int Threads;
    size_t SharedBytes;
    size_t Count;
    DESCRIPTOR Descriptor;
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
    if (!Plan.Kernel || !TableData || !Keys || !Indexes) {
        return cudaErrorInvalidValue;
    }

    void *Arguments[] = {
        const_cast<DESCRIPTOR *>(&Plan.Descriptor), &TableData, &Keys,
        &Indexes, &OrderedBuildKeys, const_cast<size_t *>(&Plan.Count)
    };
    return cudaLaunchKernel(Plan.Kernel, dim3(Plan.Blocks), dim3(Plan.Threads),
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

template<unsigned Mode>
__device__ __forceinline__ uint32_t
Downsize(const DESCRIPTOR &D, uint64_t Key)
{
    if constexpr (Mode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS) {
        uint32_t Result = 0;
#pragma unroll
        for (unsigned Run = 0; Run < 4; ++Run) {
            Result |= uint32_t(Key >> D.RunShift[Run]) & D.RunMask[Run];
        }
        return Result;
    } else if constexpr (Mode == PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX) {
        Key &= D.Info.DownsizeBitmap;
#pragma unroll
        for (unsigned Stage = 0; Stage < 6; ++Stage) {
            const uint64_t Move = Key & D.MoveMask[Stage];
            Key = (Key ^ Move) | (Move >> (1u << Stage));
        }
    }
    return uint32_t(Key);
}

template<unsigned Hash, bool FastRange>
__device__ __forceinline__ uint2
Vertices(const DESCRIPTOR &D, uint32_t Key)
{
    const auto &Info = D.Info;
    const uint32_t A = Info.Seed3 & 31u;
    const uint32_t B = (Info.Seed3 >> 8) & 31u;
    const uint32_t C = (Info.Seed3 >> 16) & 31u;
    const uint32_t Mask = Info.HashMask;
    uint32_t X = Key;
    uint32_t Y = Key;

    if constexpr (Hash == PhOnlineJitHashXorShiftMultiplyRX) {
        X ^= X >> B;
        Y ^= Y >> C;
    }
    X *= Info.Seed1;
    Y *= Info.Seed2;

    if constexpr (Hash == PhOnlineJitHashMultiplyShiftR) {
        if constexpr (FastRange) {
            X = __funnelshift_r(X, X, A);
            Y = __funnelshift_r(Y, Y, B);
        } else {
            X >>= A;
            Y >>= B;
        }
    } else {
        if constexpr (Hash == PhOnlineJitHashMulshrolate2RX ||
                      Hash == PhOnlineJitHashMulshrolate4RX) {
            X = __funnelshift_r(X, X, B);
            Y = __funnelshift_r(Y, Y, C);
        }
        if constexpr (Hash == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
            X ^= X >> B;
            Y ^= Y >> C;
        }
        if constexpr (Hash == PhOnlineJitHashMulshrolate4RX ||
                      Hash == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
            X *= Info.Seed4;
            Y *= Info.Seed5;
        }
        if constexpr (!FastRange) {
            X >>= A;
            Y >>= A;
        }
    }

    if constexpr (FastRange) {
        return make_uint2(__umulhi(X, Mask), Mask + __umulhi(Y, Mask));
    }
    return make_uint2(X & Mask, D.SecondOffset + (Y & Mask));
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
LoadTableToSmem(T *Dest, const T *Source, size_t Elements)
{
    for (size_t Index = threadIdx.x; Index < Elements; Index += blockDim.x) {
        Dest[Index] = __ldg(Source + Index);
    }
    __syncthreads();
}

template<class Key, class Element, unsigned Mode, unsigned Hash,
         bool FastRange, bool Smem, bool Streaming>
__global__ void
Probe(
    const PH_ONLINE_GRID_CONSTANT DESCRIPTOR D,
    const Element *Data,
    const Key *Keys,
    uint32_t *Indexes,
    const Key *OrderedBuildKeys,
    size_t Count
    )
{
    const size_t Tile = size_t(blockDim.x) * Items;
    const size_t Stride = Tile * gridDim.x;
    const size_t Start = blockIdx.x * Tile + threadIdx.x;

    if constexpr (Smem) {
        extern __shared__ uint64_t Shared[];
        unsigned Bytes;
        asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(Bytes));
        if (Bytes < D.TableDataSizeInBytes) {
            const size_t First = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            for (size_t Index = First; Index < Count;
                 Index += size_t(gridDim.x) * blockDim.x) {
                Indexes[Index] = UINT32_MAX;
            }
            return;
        }
        auto *Local = reinterpret_cast<Element *>(Shared);
        LoadTableToSmem(Local, Data, D.Info.NumberOfTableElements);
        Data = Local;
    }

    for (size_t Base = Start; Base < Count; Base += Stride) {
        Key Input[Items] = {};
        uint32_t Slots[Items];

        // Hoist all independent loads. Padding the last tile with key 0
        // keeps every table address valid, even for a partial warp.
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            const size_t Index = Base + I * blockDim.x;
            if (Index < Count) {
                Input[I] = Streaming ? LoadStreaming(Keys + Index)
                                     : __ldg(Keys + Index);
            }
        }

        if constexpr (sizeof(Element) == 1) {
            using Ref = static_mphf_ref<Key, Smem ? staging::table
                                                 : staging::none>;
            Ref::decode(D, Data).lookup_tile(Input, Slots);
        } else {
            uint2 Pair[Items];
#pragma unroll
            for (unsigned I = 0; I < Items; ++I) {
                const uint32_t Value = Downsize<Mode>(D, Input[I]);
                Pair[I] = Vertices<Hash, FastRange>(D, Value);
            }
#pragma unroll
            for (unsigned I = 0; I < Items; ++I) {
                const uint32_t X = Load<Smem>(Data + Pair[I].x);
                const uint32_t Y = Load<Smem>(Data + Pair[I].y);
                Slots[I] = (X + Y) & D.Info.IndexMask;
            }
        }

        if (OrderedBuildKeys) {
#pragma unroll
            for (unsigned I = 0; I < Items; ++I) {
                const uint32_t Slot = Slots[I];
                if (Slot >= D.Info.NumberOfKeys ||
                    __ldg(OrderedBuildKeys + Slot) != Input[I]) {
                    Slots[I] = UINT32_MAX;
                }
            }
        }
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            const size_t Index = Base + I * blockDim.x;
            if (Index < Count) {
                if constexpr (Streaming) {
                    StoreStreaming(Indexes + Index, Slots[I]);
                } else {
                    Indexes[Index] = Slots[I];
                }
            }
        }
    }
}

#undef PH_ONLINE_GRID_CONSTANT

template<class Key, class Element = uint8_t, unsigned Mode = 0,
         unsigned Hash = 0, bool FastRange = false>
inline const void *
SelectIo(bool Smem, bool Streaming)
{
    if (Smem) {
        return reinterpret_cast<const void *>(Streaming
            ? Probe<Key, Element, Mode, Hash, FastRange, true, true>
            : Probe<Key, Element, Mode, Hash, FastRange, true, false>);
    }
    return reinterpret_cast<const void *>(Streaming
        ? Probe<Key, Element, Mode, Hash, FastRange, false, true>
        : Probe<Key, Element, Mode, Hash, FastRange, false, false>);
}

template<class Element, bool FastRange, unsigned Mode>
inline const void *
SelectHash(uint32_t Hash, bool Smem, bool Streaming)
{
    using Key = std::conditional_t<Mode == PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE,
                                   uint32_t, uint64_t>;
#define PH_SELECT_HASH(Name) \
    case PhOnlineJitHash##Name: \
        return SelectIo<Key, Element, Mode, PhOnlineJitHash##Name, FastRange>( \
            Smem, Streaming)

    switch (Hash) {
        PH_SELECT_HASH(MultiplyShiftR);
        PH_SELECT_HASH(MultiplyShiftRX);
        PH_SELECT_HASH(Mulshrolate2RX);
        PH_SELECT_HASH(Mulshrolate4RX);
        PH_SELECT_HASH(XorShiftMultiplyRX);
        PH_SELECT_HASH(MultiplyXorShiftMultiplyRX);
    }
    return nullptr;
#undef PH_SELECT_HASH
}

template<class Element, bool FastRange>
inline const void *
SelectChm(const DESCRIPTOR &D, bool Smem, bool Streaming)
{
    const uint32_t Hash = D.Info.HashFunctionId;
    switch (D.DownsizeMode) {
        case PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE:
            return SelectHash<Element, FastRange,
                              PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE>(
                Hash, Smem, Streaming);
        case PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS:
            return SelectHash<Element, FastRange,
                              PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS>(
                Hash, Smem, Streaming);
        case PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX:
            return SelectHash<Element, FastRange,
                              PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX>(
                Hash, Smem, Streaming);
    }
    return nullptr;
}

inline const void *
Select(const DESCRIPTOR &D, bool Smem, bool Streaming)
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
        return nullptr;
    }

    if (D.Flags == PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) {
        if (Width == 4) {
            return static_mphf_ref<uint32_t>::valid(D) ?
                   SelectIo<uint32_t>(Smem, Streaming) : nullptr;
        }
        return static_mphf_ref<uint64_t>::valid(D) ?
               SelectIo<uint64_t>(Smem, Streaming) : nullptr;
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
        D.SecondOffset != (Bipartite ? Range : 0)) {
        return nullptr;
    }
    if (D.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS) {
        for (auto Shift : D.RunShift) {
            if (Shift >= 64) {
                return nullptr;
            }
        }
    }
    if (Bytes == 2) {
        return FastRange ? SelectChm<uint16_t, true>(D, Smem, Streaming)
                         : SelectChm<uint16_t, false>(D, Smem, Streaming);
    }
    if (Bytes == 4) {
        return FastRange ? SelectChm<uint32_t, true>(D, Smem, Streaming)
                         : SelectChm<uint32_t, false>(D, Smem, Streaming);
    }
    return nullptr;
}

} // namespace detail

//
// Select the precompiled specialization once, before timing repeated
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
    const void *Kernel = detail::Select(Descriptor, Smem, Streaming);
    if (!Kernel || !Count ||
        Count > SIZE_MAX / Descriptor.Info.OriginalKeySizeInBytes ||
        Threads <= 0 || Threads > 1024) {
        return cudaErrorInvalidValue;
    }

    const size_t Tile = size_t(Threads) * detail::Items;
    const size_t Tiles = 1 + (Count - 1) / Tile;
    int Blocks = Tiles > INT_MAX ? INT_MAX : int(Tiles);
    size_t SharedBytes = 0;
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
            Error = cudaFuncSetAttribute(
                Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Limit);
            if (Error != cudaSuccess) {
                return Error;
            }
        }
    }
    Plan = {Kernel, Blocks, Threads, SharedBytes, Count, Descriptor};
    return cudaSuccess;
}

#endif // __CUDACC__ || __CUDA__

} // namespace perfecthash::cuda
#endif // CUDA Toolkit

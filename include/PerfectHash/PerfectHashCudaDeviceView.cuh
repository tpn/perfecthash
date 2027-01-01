/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaDeviceView.cuh

Abstract:

    Non-owning CUDA C++17 references to CompactPilot and FastRange tables.
    Construct on the host with make(), then pass the reference by value
    to a kernel.
    Keep every backing allocation immutable and alive through the last use.
    Match the original unsigned key width and supply payloads in slot order.
    Rebuild CUDA and host C++ translation units together when updating this
    header.

--*/

#pragma once

#include "PerfectHashOnlineJit.h"
#ifdef __CUDACC_RTC__
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
#else
#include <type_traits>
#endif

#if defined(__CUDACC__) || defined(__CUDA__)
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(__has_include)
#if __has_include(<cuda_pipeline_primitives.h>)
#include <cuda_pipeline_primitives.h>
#define PH_VIEW_HAS_PIPELINE 1
#endif
#endif
#endif
#define PH_VIEW_HD __host__ __device__
#define PH_VIEW_DEVICE __device__ __forceinline__
#else
#define PH_VIEW_HD
#endif

namespace perfecthash::cuda {

#ifdef __CUDACC_RTC__
namespace traits = ::cuda::std;
#else
namespace traits = ::std;
#endif

namespace detail {

//
// Descriptors carry only the effective layout. Compare all four bytes
// to reject unrelated options and reserved bits in imported snapshots.
//

enum class Layout { Classic, Bipartite, FastRange, CompactPilot };

PH_VIEW_HD inline bool
MatchesLayout(
    PCPH_ONLINE_JIT_CREATE_FLAGS Flags,
    Layout Kind
    ) noexcept
{
    PH_ONLINE_JIT_CREATE_FLAGS Expected{};
    uint32_t ActualWord;
    uint32_t ExpectedWord;

    Expected.CompactPilot = Kind == Layout::CompactPilot;
    Expected.Bipartite = Kind == Layout::Bipartite || Kind == Layout::FastRange;
    Expected.FastRange = Kind == Layout::FastRange;
    memcpy(&ActualWord, Flags, sizeof(ActualWord));
    memcpy(&ExpectedWord, &Expected, sizeof(ExpectedWord));
    return ActualWord == ExpectedWord;
}

} // namespace detail

enum class staging { none, pilots, table };

//
// SinglePart removes the partition calculation for tables with NumParts == 1.
// make() checks that requirement. The default accepts any partition count.
//

template<class Key, staging Stage = staging::none, bool SinglePart = false>
struct static_mphf_ref {
    static_assert(traits::is_unsigned<Key>::value &&
                  (sizeof(Key) == 4 || sizeof(Key) == 8),
                  "Expected unsigned 32-bit or 64-bit keys");

    const uint32_t *Remap;
    const uint8_t *Pilots;
    uint64_t Seed;
    uint32_t Count;
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;

    //
    // The CUDA runtime calls decode after validating the descriptor.
    // Table must point to the full packed image in global memory for
    // staging::none or shared memory for staging::table. Use make_smem_view
    // to construct the split address spaces of staging::pilots.
    //

    PH_VIEW_HD static static_mphf_ref
    decode(
        const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &D,
        const void *Table
        ) noexcept
    {
        static_assert(Stage != staging::pilots);
        const auto &Info = D.Info;
        const size_t Bytes = size_t(D.RemapCount) * sizeof(uint32_t);
        return {static_cast<const uint32_t *>(Table),
                static_cast<const uint8_t *>(Table) + Bytes,
                (uint64_t(Info.Seed2) << 32) | Info.Seed1,
                uint32_t(Info.NumberOfKeys), D.NumParts,
                Info.HashMask, D.SlotsPerPart};
    }

    PH_VIEW_HD static bool
    valid(const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &D) noexcept
    {
        const auto &Info = D.Info;
        const uint64_t Buckets = uint64_t(D.NumParts) * Info.HashMask;
        const uint64_t Slots = uint64_t(D.NumParts) * D.SlotsPerPart;
        const uint64_t Bytes = uint64_t(D.RemapCount) * sizeof(uint32_t);
        return D.SizeOfStruct == sizeof(D) &&
            D.HashAbiVersion == PH_ONLINE_JIT_HASH_ABI_VERSION &&
            detail::MatchesLayout(&D.Flags, detail::Layout::CompactPilot) &&
            D.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE &&
            Info.AssignedElementSizeInBytes == 1 &&
            Info.OriginalKeySizeInBytes == sizeof(Key) &&
            Info.KeySizeInBytes == sizeof(Key) &&
            Info.NumberOfKeys && Info.NumberOfKeys <= UINT32_MAX &&
            (!SinglePart || D.NumParts == 1) &&
            Buckets && Slots == Info.NumberOfKeys + D.RemapCount &&
            D.TableDataSizeInBytes <= SIZE_MAX &&
            D.TableDataSizeInBytes == Info.NumberOfTableElements &&
            D.TableDataSizeInBytes >= Bytes &&
            D.TableDataSizeInBytes - Bytes == Buckets;
    }

    PH_VIEW_HD static bool
    make(
        static_mphf_ref &View,
        const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &D,
        const void *Table
        ) noexcept
    {
        static_assert(Stage == staging::none);
        if (!Table || uintptr_t(Table) % alignof(uint32_t) || !valid(D)) {
            return false;
        }
        View = decode(D, Table);
        return true;
    }

    PH_VIEW_HD static bool
    make(
        static_mphf_ref &View,
        const PH_ONLINE_JIT_CUDA_DEVICE_TABLE &Table
        ) noexcept
    {
        return Table.SizeOfStruct == sizeof(Table) && !Table.Reserved &&
               make(View, Table.Descriptor, Table.TableData);
    }

    template<staging Mode = staging::table>
    PH_VIEW_HD constexpr size_t shared_bytes() const noexcept
    {
        static_assert(Mode != staging::none);
        const size_t Bytes = size_t(NumParts) * BucketsPerPart;
        if constexpr (Mode == staging::table) {
            return Bytes + (uint64_t(NumParts) * SlotsPerPart - Count) *
                           sizeof(uint32_t);
        }
        return Bytes;
    }

#ifdef PH_VIEW_DEVICE
    //
    // Collective over the entire block. All threads must use the same
    // source view, staging mode, 4-byte aligned shared buffer and capacity
    // in bytes. On success call make_smem_view with that buffer and mode.
    // Keys and payloads stay in global memory. Finish the caller's async
    // copies first. With CUDA pipeline primitives on SM80+, this commits
    // and waits on the issuing threads' copy groups. Otherwise it uses
    // synchronous loads. Synchronize the block again after the last
    // lookup before reusing this storage.
    //

    template<staging Mode = staging::table>
    PH_VIEW_DEVICE bool
    load_to_smem(void *Buffer, size_t Capacity) const noexcept
    {
        static_assert(Mode != staging::none && Stage == staging::none);
        const size_t Bytes = shared_bytes<Mode>();
        if (!Buffer || uintptr_t(Buffer) % 4 || Capacity < Bytes) {
            return false;
        }
        const unsigned Rank = threadIdx.x + blockDim.x *
            (threadIdx.y + blockDim.y * threadIdx.z);
        const unsigned Threads = blockDim.x * blockDim.y * blockDim.z;
        const auto *Input = Mode == staging::table ?
            reinterpret_cast<const uint8_t *>(Remap) : Pilots;
        auto *Output = static_cast<uint8_t *>(Buffer);
        const size_t End = Bytes & ~size_t(3);
        for (size_t Index = size_t(Rank) * 4; Index < End;
             Index += size_t(Threads) * 4) {
#ifdef PH_VIEW_HAS_PIPELINE
            __pipeline_memcpy_async(Output + Index, Input + Index, 4);
#else
            memcpy(Output + Index, Input + Index, 4);
#endif
        }
#ifdef PH_VIEW_HAS_PIPELINE
        __pipeline_commit();
#endif
        for (size_t Index = End + Rank; Index < Bytes; Index += Threads) {
            Output[Index] = Input[Index];
        }
#ifdef PH_VIEW_HAS_PIPELINE
        __pipeline_wait_prior(0);
#endif
        __syncthreads();
        return true;
    }

    template<staging Mode = staging::table>
    PH_VIEW_DEVICE static_mphf_ref<Key, Mode, SinglePart>
    make_smem_view(const void *Buffer) const noexcept
    {
        static_assert(Mode != staging::none && Stage == staging::none);
        const size_t Prefix =
            shared_bytes<Mode>() - shared_bytes<staging::pilots>();
        return {Mode == staging::table ?
                    static_cast<const uint32_t *>(Buffer) : Remap,
                static_cast<const uint8_t *>(Buffer) + Prefix,
                Seed, Count, NumParts, BucketsPerPart, SlotsPerPart};
    }

    PH_VIEW_DEVICE uint64_t mix(Key Value) const noexcept
    {
        uint64_t X = Value ^ Seed;
        X = (X ^ (X >> 30)) * 0xBF58476D1CE4E5B9ULL;
        X = (X ^ (X >> 27)) * 0x94D049BB133111EBULL;
        X ^= X >> 31;
        return X;
    }

    //
    // Each lane supplies Items valid keys. Hoist independent pilot reads
    // ahead of slot computation. Only members have meaningful indices.
    //

    template<unsigned Items>
    PH_VIEW_DEVICE void
    lookup_tile(const Key (&Input)[Items],
                uint32_t (&Slots)[Items]) const noexcept
    {
        uint64_t Hashes[Items];
        [[maybe_unused]] uint32_t Parts[SinglePart ? 1 : Items]{};
        size_t Buckets[Items];
        uint8_t Bytes[Items];
#pragma unroll
        for (unsigned Index = 0; Index < Items; ++Index) {
            const uint64_t X = mix(Input[Index]);
            uint32_t Rem = uint32_t(X >> 32);
            if constexpr (!SinglePart) {
                const uint64_t Product = uint64_t(Rem) * NumParts;
                Parts[Index] = uint32_t(Product >> 32);
                Rem = uint32_t(Product);
            }
            const uint32_t Square = __umulhi(Rem, Rem);
            const uint32_t Skew = Square - (Square >> 2) + (Rem >> 2);
            Hashes[Index] = X;
            Buckets[Index] = __umulhi(Skew, BucketsPerPart);
            if constexpr (!SinglePart) {
                Buckets[Index] += size_t(Parts[Index]) * BucketsPerPart;
            }
        }

        //
        // Keep the address space explicit. CUDA 12.8 can turn a generic
        // staged load into LDG when global and shared views are used in
        // the same kernel with relocatable device code.
        //

#pragma unroll
        for (unsigned Index = 0; Index < Items; ++Index) {
            if constexpr (Stage == staging::none) {
                Bytes[Index] = __ldg(Pilots + Buckets[Index]);
            } else {
                const uint32_t Address = uint32_t(__cvta_generic_to_shared(
                    Pilots + Buckets[Index]));
                uint32_t Byte;
                asm("ld.shared.u8 %0, [%1];"
                    : "=r"(Byte) : "r"(Address) : "memory");
                Bytes[Index] = uint8_t(Byte);
            }
        }
#pragma unroll
        for (unsigned Index = 0; Index < Items; ++Index) {
            uint64_t C = (uint64_t(Bytes[Index]) + 1) * 0x9E3779B97F4A7C15ULL;
            C = ((C ^ (C >> 30)) * 0xBF58476D1CE4E5B9ULL) | 1ULL;
            const uint64_t Value = Hashes[Index] ^ C;
            const uint64_t Fold = (Value * C) ^ __umul64hi(Value, C);
            const uint32_t Mix = uint32_t(Fold >> 32) ^ uint32_t(Fold);
            uint64_t Slot = __umulhi(Mix, SlotsPerPart);
            if constexpr (!SinglePart) {
                Slot += uint64_t(Parts[Index]) * SlotsPerPart;
            }
            if (Slot < Count) {
                Slots[Index] = uint32_t(Slot);
            } else if constexpr (Stage == staging::table) {
                const uint32_t Address = uint32_t(__cvta_generic_to_shared(
                    Remap + (Slot - Count)));
                asm("ld.shared.u32 %0, [%1];" :
                    "=r"(Slots[Index]) : "r"(Address) : "memory");
            } else {
                Slots[Index] = __ldg(Remap + (Slot - Count));
            }
        }
    }

    PH_VIEW_DEVICE uint32_t lookup(Key Value) const noexcept
    {
        uint32_t Slot[1];
        const Key Input[1] = {Value};
        lookup_tile(Input, Slot);
        return Slot[0];
    }
#endif
};

#ifdef PH_VIEW_DEVICE
namespace detail {

template<class Key>
PH_VIEW_DEVICE Key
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

} // namespace detail

#if CUDART_VERSION >= 11000 && !defined(__CUDACC_RTC__)

enum class pilot_policy { normal, persist_keys };

//
// A zero fraction requests the maximum allowed window. The property
// fallback also bounds devices whose driver predates the domain count.
// An explicit fraction can reduce the window, never enlarge that cap.
//

inline size_t
PilotWindowBudget(
    const cudaDeviceProp &Device,
    size_t PilotBytes,
    double Fraction = 0,
    int LocalityDomains = 0
    ) noexcept
{
    const size_t Window = size_t(Device.accessPolicyMaxWindowSize);
    const size_t Limit = size_t(Device.persistingL2CacheMaxSize);
    const size_t Maximum = Limit < Window ? Limit : Window;
    size_t Capacity;
    size_t Budget;

    if (!(Fraction >= 0 && Fraction <= 1) || Device.l2CacheSize <= 0 ||
        Device.persistingL2CacheMaxSize <= 0 ||
        Device.accessPolicyMaxWindowSize <= 0) {
        return 0;
    }
    if (!Fraction) {
        Fraction = 1;
    }
    if ((LocalityDomains >= 2 || Device.major == 10) && Fraction > 0.5) {
        Fraction = 0.5;
    }
    Capacity = size_t(Fraction * Device.l2CacheSize);
    Budget = Capacity < Maximum ? Capacity : Maximum;
    return PilotBytes < Budget ? PilotBytes : Budget;
}

namespace detail {

//
// Keep the pilot and optional row gathers cacheable. Only the sequential
// query column uses streaming loads in the persisting variant.
//

template<bool StreamKeys, class Key, bool SinglePart>
__global__
void
ProbePilots(
    static_mphf_ref<Key, staging::none, SinglePart> View,
    const Key *Keys,
    uint32_t *Output,
    uint32_t Count,
    const uint32_t *SlotToRowId
    )
{
    constexpr uint32_t Items = 4;
    const uint32_t Base = blockIdx.x * blockDim.x * Items + threadIdx.x;
    Key Input[Items];
    uint32_t Slots[Items];
    uint32_t Item;

#pragma unroll
    for (Item = 0; Item < Items; Item++) {
        const uint32_t Index = Base + Item * blockDim.x;
        const Key *Address = Keys + (Index < Count ? Index : 0);

        Input[Item] = StreamKeys ? LoadStreaming(Address) : __ldg(Address);
    }
    View.template lookup_tile<Items>(Input, Slots);
#pragma unroll
    for (Item = 0; Item < Items; Item++) {
        const uint32_t Index = Base + Item * blockDim.x;
        const uint32_t Slot = Slots[Item];

        if (Index < Count) {
            Output[Index] = !SlotToRowId ? Slot :
                            Slot < View.Count ? __ldg(SlotToRowId + Slot) :
                            UINT32_MAX;
        }
    }
}

} // namespace detail

//
// Synchronous lookup of known members on a dedicated, non-capturing stream.
// Construct View with make(). Pass aligned, disjoint device arrays for
// Count queries, Count outputs and, optionally, View.Count row IDs in slot
// order. Without the row column this returns the slots themselves.
//
// Serialize persist_keys with other context cache users. The policy changes
// the context set-aside for this batch and restores it and the stream's
// previous window before returning. It never resets another stream's lines.
// A device without a usable window reports cudaErrorNotSupported. Call
// again with normal to use ordinary loads without changing cache policy.
//

template<class Key, bool SinglePart>
inline cudaError_t
LaunchPilot(
    static_mphf_ref<Key, staging::none, SinglePart> View,
    const Key *Keys,
    uint32_t *Output,
    uint32_t Count,
    cudaStream_t Stream,
    pilot_policy Policy,
    const uint32_t *SlotToRowId = nullptr,
    double Fraction = 0
    )
{
    constexpr auto Cache = cudaLimitPersistingL2CacheSize;
    constexpr auto Attribute = cudaStreamAttributeAccessPolicyWindow;
    constexpr uint32_t Threads = 256;
    constexpr uint32_t Tile = Threads * 4;
    const bool Persist = Policy == pilot_policy::persist_keys;
    const auto Kernel = Persist ? detail::ProbePilots<true, Key, SinglePart> :
                                  detail::ProbePilots<false, Key, SinglePart>;
    void *Arguments[] = {&View, &Keys, &Output, &Count, &SlotToRowId};
    cudaStreamCaptureStatus Capture;
    cudaStreamAttrValue Previous{};
    size_t Prior = 0;
    cudaError_t Status;

    if (!Stream || Stream == cudaStreamLegacy || Stream == cudaStreamPerThread ||
        !View.Remap || !View.Pilots || !View.Count || !View.NumParts ||
        !View.BucketsPerPart || !View.SlotsPerPart || !Keys || !Output ||
        !Count || uintptr_t(Keys) % alignof(Key) ||
        (uintptr_t(Output) | uintptr_t(SlotToRowId)) % alignof(uint32_t) ||
        (!Persist && Policy != pilot_policy::normal) ||
        !(Fraction >= 0 && Fraction <= 1)) {
        return cudaErrorInvalidValue;
    }
    Status = cudaStreamIsCapturing(Stream, &Capture);
    if (Status != cudaSuccess) {
        return Status;
    }
    if (Capture != cudaStreamCaptureStatusNone) {
        return cudaErrorStreamCaptureUnsupported;
    }
    if (Persist) {
        cudaDeviceProp Info{};
        cudaStreamAttrValue Value{};
        auto &Window = Value.accessPolicyWindow;
        const size_t Bytes = View.template shared_bytes<staging::pilots>();
        int Device;
        int Domains = 0;
        size_t Budget;
        size_t Reserved;
        const auto CacheStatus = [](cudaError_t Result) {
            if (Result == cudaErrorUnsupportedLimit ||
                Result == cudaErrorNotSupported) {
                //
                // Clear the optional feature error for an ordinary retry.
                // Preserve an unrelated error from the calling thread.
                //

                const auto Last = cudaGetLastError();

                if (Last != cudaSuccess && Last != Result) {
                    return Last;
                }
                return cudaErrorNotSupported;
            }
            return Result;
        };
#if CUDART_VERSION >= 13050
        int Driver;
#endif

        Status = cudaGetDevice(&Device);
        if (Status == cudaSuccess) {
            Status = cudaGetDeviceProperties(&Info, Device);
        }
#if CUDART_VERSION >= 13050
        if (Status == cudaSuccess) {
            Status = cudaDriverGetVersion(&Driver);
        }
        if (Status == cudaSuccess && Driver >= 13050) {
            const bool Clear = cudaPeekAtLastError() == cudaSuccess;

            Status = cudaDeviceGetAttribute(
                &Domains, cudaDevAttrLocalityDomainCount, Device);
            if (Status == cudaErrorInvalidValue ||
                Status == cudaErrorNotSupported) {
                //
                // Use the property fallback for an unavailable attribute.
                // Only clear the optional probe error on a clean thread.
                //

                if (Clear) {
                    (void)cudaGetLastError();
                }
                Domains = 0;
                Status = cudaSuccess;
            }
        }
#endif
        if (Status != cudaSuccess) {
            return Status;
        }
        Budget = PilotWindowBudget(Info, Bytes, Fraction, Domains);
        if (!Budget) {
            return cudaErrorNotSupported;
        }
        Status = cudaStreamGetAttribute(Stream, Attribute, &Previous);
        if (Status == cudaSuccess) {
            Status = cudaDeviceGetLimit(&Prior, Cache);
        }
        if (Status == cudaSuccess) {
            Status = cudaDeviceSetLimit(Cache, Budget);
        }
        if (Status != cudaSuccess) {
            return CacheStatus(Status);
        }
        Status = cudaDeviceGetLimit(&Reserved, Cache);
        if (Status == cudaSuccess && !Reserved) {
            Status = cudaErrorNotSupported;
        }
        if (Status == cudaSuccess) {
            Window.base_ptr = const_cast<uint8_t *>(View.Pilots);
            Window.num_bytes = Reserved < Budget ? Reserved : Budget;
            Window.hitRatio = 1.0f;
            Window.hitProp = cudaAccessPropertyPersisting;
            Window.missProp = cudaAccessPropertyStreaming;
            Status = cudaStreamSetAttribute(Stream, Attribute, &Value);
        }
        if (Status != cudaSuccess) {
            const auto Reset = cudaDeviceSetLimit(Cache, Prior);

            return Reset == cudaSuccess ? CacheStatus(Status) : Reset;
        }
    }

    Status = cudaLaunchKernel(reinterpret_cast<const void *>(Kernel),
                              1 + (Count - 1) / Tile, Threads,
                              Arguments, 0, Stream);
    if (Status == cudaSuccess) {
        Status = cudaStreamSynchronize(Stream);
    }
    if (Persist) {
        const auto Restore = cudaStreamSetAttribute(Stream, Attribute, &Previous);
        const auto Reset = cudaDeviceSetLimit(Cache, Prior);

        if (Status == cudaSuccess) {
            Status = Restore == cudaSuccess ? Reset : Restore;
        }
    }
    return Status;
}

#endif // CUDA 11 or newer

#endif // PH_VIEW_DEVICE

//
// lookup and lookup_tile are unchecked. For membership, find returns the
// matching slot or UINT32_MAX on a miss. Keep the original-width build
// keys in slot order for the lifetime of this view.
//

template<class Key, staging Mode = staging::none, bool SinglePart = false>
struct device_view {
    static_mphf_ref<Key, Mode, SinglePart> Index;
    const Key *OrderedKeys;

    PH_VIEW_HD static bool
    make(
        device_view &View,
        const PH_ONLINE_JIT_CUDA_DEVICE_TABLE &Table
        ) noexcept
    {
        static_assert(Mode == staging::none);
        if (!Table.OrderedKeys || uintptr_t(Table.OrderedKeys) % alignof(Key) ||
            !decltype(Index)::make(View.Index, Table)) {
            return false;
        }
        View.OrderedKeys = static_cast<const Key *>(Table.OrderedKeys);
        return true;
    }

    template<staging Stage = staging::table>
    PH_VIEW_HD constexpr size_t shared_bytes() const noexcept
    {
        return Index.template shared_bytes<Stage>();
    }

#ifdef PH_VIEW_DEVICE
    template<staging Stage = staging::table>
    PH_VIEW_DEVICE bool
    load_to_smem(void *Buffer, size_t Capacity) const noexcept
    {
        return Index.template load_to_smem<Stage>(Buffer, Capacity);
    }

    template<staging Stage = staging::table>
    PH_VIEW_DEVICE device_view<Key, Stage, SinglePart>
    make_smem_view(const void *Buffer) const noexcept
    {
        return {Index.template make_smem_view<Stage>(Buffer), OrderedKeys};
    }

    template<unsigned Items>
    PH_VIEW_DEVICE void
    lookup_tile(const Key (&Input)[Items],
                uint32_t (&Slots)[Items]) const noexcept
    {
        Index.lookup_tile(Input, Slots);
    }

    PH_VIEW_DEVICE uint32_t lookup(Key Value) const noexcept
    {
        return Index.lookup(Value);
    }

    PH_VIEW_DEVICE uint32_t find(Key Value) const noexcept
    {
        const uint32_t Slot = lookup(Value);
        return Slot < Index.Count && OrderedKeys[Slot] == Value ?
               Slot : UINT32_MAX;
    }
#endif
};

//
// Bulk probes group candidates by slot, or defer the pilot read to the
// second kernel and group by the high bits of the mixed key instead.
//

enum class bulk_order { slot, pilot };

PH_VIEW_HD constexpr unsigned
bulk_partitions(
    uint64_t DimensionBytes,
    uint32_t Keys,
    uint32_t Count,
    int L2Bytes
    ) noexcept
{
    const uint64_t Cache = L2Bytes > 0 ? uint64_t(L2Bytes) : 0;

    if (!Cache || !Keys || DimensionBytes <= Cache ||
        Count < 4ull * Keys || DimensionBytes > 32 * Cache) {
        return 1;
    }
    return DimensionBytes <= 8 * Cache ? 16 :
           DimensionBytes <= 16 * Cache ? 32 : 64;
}

namespace detail {

constexpr unsigned BulkTile = 2048;
constexpr unsigned BulkThreads = 256;

template<class Key>
struct alignas(16) BulkRecord {
    Key Value;
    uint32_t Slot;
    uint32_t Probe;
};

struct alignas(16) BulkHeader {
    uint32_t Next;
    uint32_t Pages;
    uint32_t Start[64];
    uint32_t Page[64];
    uint32_t Size[64];
};

//
// Each partition has at most one partial page. The page directory covers
// the worst case (all probes in any one partition), but the physical
// storage is shared. Even a single hot key needs no overflow pass.
//

PH_VIEW_HD constexpr uint64_t
BulkMetadata(uint32_t Tiles, unsigned Parts)
{
    const uint64_t Words = uint64_t(Tiles) * (1 + Parts * 2) +
                           uint64_t(Tiles / 32) * Parts;

    return sizeof(BulkHeader) + ((Words + 3) & ~3ull) * sizeof(uint32_t);
}

} // namespace detail

template<class Key>
PH_VIEW_HD constexpr size_t
bulk_workspace_bytes(uint32_t Count, unsigned Parts) noexcept
{
    const auto Tiles = Count ? 1 + (Count - 1) / detail::BulkTile : 0;
    const uint64_t Bytes = detail::BulkMetadata(Tiles, Parts) +
        (uint64_t(Tiles) + Parts - 1) * detail::BulkTile *
        sizeof(detail::BulkRecord<Key>);

    return Count && (Parts == 16 || Parts == 32 || Parts == 64) &&
           Bytes <= SIZE_MAX ? size_t(Bytes) : 0;
}

#if defined(PH_VIEW_DEVICE) && !defined(__CUDACC_RTC__)
namespace detail {

//
// All inter-block waits point to earlier tickets. A block takes a ticket
// only once resident, independently of its input block or cancellation ID.
// State 1 publishes immutable counts. State 2 also publishes the inclusive
// prefix. A reader may continue using counts after the transition.
//

PH_VIEW_DEVICE unsigned
BulkAcquire(unsigned *Address)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned Value;

    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                 : "=r"(Value) : "l"(Address) : "memory");
#else
    const auto Value = atomicAdd(Address, 0u);
    __threadfence();
#endif
    return Value;
}

PH_VIEW_DEVICE void
BulkPublish(unsigned *Address, unsigned Value)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                 :: "l"(Address), "r"(Value) : "memory");
#else
    __threadfence();
    atomicExch(Address, Value);
#endif
}

PH_VIEW_DEVICE unsigned
BulkScan(unsigned Value)
{
    for (unsigned Step = 1; Step < 32; Step *= 2) {
        const auto Other = __shfl_up_sync(0xffffffff, Value, Step);

        if ((threadIdx.x & 31) >= Step) {
            Value += Other;
        }
    }
    return Value;
}

//
// The ninth warp advances one lane per bucket while eight warps bin
// the next tile. Keep the exclusive prefix across persistent iterations.
// A late block can start at a published checkpoint instead of revisiting
// the entire input. Read the histogram of a contiguous ready run only
// after the acquiring lanes have synchronized with the bucket lanes.
//

PH_VIEW_DEVICE void
BulkLookahead(
    unsigned Cursor,
    unsigned Ticket,
    unsigned Parts,
    unsigned *Ready,
    const unsigned *Histogram,
    const unsigned *Prefix,
    unsigned *Offsets
    )
{
    const unsigned Lane = threadIdx.x & 31;
    unsigned Low = Cursor && Lane < Parts ? Offsets[Lane] : 0;
    unsigned High = Cursor && Parts == 64 ? Offsets[Lane + 32] : 0;

    if (Ticket - Cursor > 256) {
        unsigned End = Ticket / 32;

        while (End > Cursor / 32) {
            const unsigned Block = End - Lane;
            const bool Valid = Block <= End && Block > Cursor / 32;
            const auto Done = __ballot_sync(0xffffffff,
                Valid && BulkAcquire(Ready + Block * 32 - 1) == 2);

            if (Done) {
                Cursor = (End + 1 - __ffs(Done)) * 32;
                __syncwarp();
                const auto Index = (Cursor / 32 - 1) * Parts + Lane;

                if (Lane < Parts) {
                    Low = Prefix[Index];
                    if (Parts == 64) {
                        High = Prefix[Index + 32];
                    }
                }
                break;
            }
            End = End > 32 ? End - 32 : 0;
        }
    }
    while (Cursor < Ticket) {
        const auto Mask = __ballot_sync(0xffffffff,
            Cursor + Lane < Ticket && BulkAcquire(Ready + Cursor + Lane));
        const auto Run = __popc(Mask & ~(Mask + 1));

        __syncwarp();
        if (Lane < Parts) {
#pragma unroll 4
            for (int I = 0; I < Run; ++I) {
                const auto Index = (Cursor + I) * Parts + Lane;

                Low += Histogram[Index];
                if (Parts == 64) {
                    High += Histogram[Index + 32];
                }
            }
        }
        Cursor += Run;
    }
    if (Lane < Parts) {
        Offsets[Lane] = Low;
        if (Parts == 64) {
            Offsets[Lane + 32] = High;
        }
    }
}

#if defined(__CUDACC_VER_MAJOR__) && !defined(__clang__) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
#define PH_BULK_ASYNC 1
#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 12080 && \
    (__CUDACC_VER_MAJOR__ > 12 || \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define PH_BULK_CANCEL 1
#endif

PH_VIEW_DEVICE void
BulkWait(unsigned Barrier, unsigned Bytes)
{
    unsigned Done;

    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(Barrier), "r"(Bytes) : "memory");
    do {
        asm volatile("{ .reg .pred P; "
                     "mbarrier.try_wait.parity.shared::cta.b64 P, [%1], 0; "
                     "selp.u32 %0, 1, 0, P; }"
                     : "=r"(Done) : "r"(Barrier) : "memory");
    } while (!Done);
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];"
                 :: "r"(Barrier) : "memory");
}

PH_VIEW_DEVICE unsigned
BulkBarrier(uint64_t *Storage)
{
    const unsigned Barrier = uint32_t(__cvta_generic_to_shared(Storage));

    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                 "fence.proxy.async.shared::cta;"
                 :: "r"(Barrier) : "memory");
    return Barrier;
}
#endif

//
// The ninth warp runs lookahead independently of the eight workers.
// Use the unaligned barrier because only the workers participate.
//

__device__ __forceinline__ void
BulkWorkersSync()
{
    asm volatile("barrier.sync 1, 256;" ::: "memory");
}

template<class Key, bool SinglePart>
__global__ void __launch_bounds__(BulkThreads + 32)
PartitionBulk(
    static_mphf_ref<Key, staging::none, SinglePart> View,
    const Key *Keys,
    uint32_t Count,
    unsigned Parts,
    BulkHeader *Header,
    BulkRecord<Key> *Records,
    bulk_order Order
    )
{
    constexpr unsigned Items = BulkTile / BulkThreads;
    const unsigned Rank = threadIdx.x;
    const unsigned Lane = Rank & 31;
    const unsigned Tiles = 1 + (Count - 1) / BulkTile;
    auto *Ready = reinterpret_cast<unsigned *>(Header + 1);
    auto *Histogram = Ready + Tiles;
    auto *Prefix = Histogram + Tiles * Parts;
    auto *Directory = Prefix + (Tiles / 32) * Parts;
    unsigned Cursor = 0;
    __shared__ union {
        Key Input[BulkTile];
        BulkRecord<Key> Bins[BulkTile];
    } Tile;
    __shared__ unsigned Sizes[64], Start[64], Offsets[64];
    __shared__ unsigned First[64], Last[64];
    __shared__ unsigned Ticket, InputTile;
#ifdef PH_BULK_ASYNC
    __shared__ uint64_t Barrier;
#endif
#ifdef PH_BULK_CANCEL
    __shared__ uint4 Response;
    unsigned Next = blockIdx.x;
#endif

    for (;;) {
        if (Rank == 0) {
            Ticket = atomicAdd(&Header->Next, 1u);
#ifdef PH_BULK_CANCEL
            InputTile = gridDim.x == Tiles ? Next : Ticket;
#else
            InputTile = Ticket;
#endif
        }
        if (Rank < Parts) {
            Sizes[Rank] = 0;
        }
        __syncthreads();
        if (Ticket >= Tiles) {
            break;
        }
        const uint32_t Base = InputTile * BulkTile;
        const auto Length = Count - Base < BulkTile ? Count - Base : BulkTile;

        if (Rank >= BulkThreads) {
            BulkLookahead(Cursor, Ticket, Parts, Ready, Histogram, Prefix,
                          Offsets);
            Cursor = Ticket;
        } else {
            Key Input[Items]{};
            uint32_t Slots[Items]{}, Bucket[Items], Local[Items];

#ifdef PH_BULK_ASYNC
            if (Length == BulkTile && !(uintptr_t(Keys + Base) & 15)) {
                if (!Rank) {
                    const auto Bar = BulkBarrier(&Barrier);
                    const auto To = uint32_t(__cvta_generic_to_shared(Tile.Input));
                    constexpr unsigned Bytes = sizeof(Tile.Input);

                    asm volatile("cp.async.bulk.shared::cluster.global."
                                 "mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                                 :: "r"(To), "l"(Keys + Base), "r"(Bytes),
                                    "r"(Bar) : "memory");
                    BulkWait(Bar, Bytes);
                }
                BulkWorkersSync();
#pragma unroll
                for (unsigned I = 0; I < Items; ++I) {
                    Input[I] = Tile.Input[Rank + I * BulkThreads];
                }
            } else
#endif
            {
#pragma unroll
                for (unsigned I = 0; I < Items; ++I) {
                    const auto Index = Rank + I * BulkThreads;

                    if (Index < Length) {
                        Input[I] = Keys[Base + Index];
                    }
                }
            }
            if (Order == bulk_order::slot) {
                View.lookup_tile(Input, Slots);
            }
#pragma unroll
            for (unsigned I = 0; I < Items; ++I) {
                if (Order == bulk_order::pilot) {
                    Bucket[I] = __umulhi(uint32_t(View.mix(Input[I]) >> 32),
                                         Parts);
                } else {
                    Bucket[I] = Slots[I] < View.Count ?
                        unsigned(uint64_t(Slots[I]) * Parts / View.Count) : 0;
                }
                if (Rank + I * BulkThreads < Length) {
                    Local[I] = atomicAdd(Sizes + Bucket[I], 1u);
                }
            }
            BulkWorkersSync();
            if (Rank < 32) {
                unsigned Carry = 0;

                for (unsigned P = 0; P < Parts; P += 32) {
                    const unsigned Bin = Lane + P;
                    const unsigned Size = Bin < Parts ? Sizes[Bin] : 0;
                    const auto Sum = BulkScan(Size);

                    if (Bin < Parts) {
                        Start[Bin] = Carry + Sum - Size;
                        Histogram[Ticket * Parts + Bin] = Size;
                    }
                    Carry += __shfl_sync(0xffffffff, Sum, 31);
                }
                __syncwarp();
                if (!Lane) {
                    BulkPublish(Ready + Ticket, 1);
                }
            }
            BulkWorkersSync();
#pragma unroll
            for (unsigned I = 0; I < Items; ++I) {
                const auto Index = Rank + I * BulkThreads;

                if (Index < Length) {
                    Tile.Bins[Start[Bucket[I]] + Local[I]] =
                        {Input[I], Slots[I], Base + Index};
                }
            }
        }
        __syncthreads();

        //
        // Only the tile containing a page's first item allocates it.
        // Publish new pages before waiting on any previous page.
        //

        if (Rank < Parts) {
            const auto Begin = Offsets[Rank];
            const auto End = Begin + Sizes[Rank];
            const auto Page = Begin / BulkTile + (Begin % BulkTile != 0);

            if ((Ticket & 31) == 31) {
                Prefix[(Ticket / 32) * Parts + Rank] = End;
            }
            if (Page < (End / BulkTile + (End % BulkTile != 0))) {
                const auto Physical = 1 + atomicAdd(&Header->Pages, 1u);

                BulkPublish(Directory + Rank * Tiles + Page, Physical);
            }
        }
        __syncthreads();
        if (!Rank && (Ticket & 31) == 31) {
            BulkPublish(Ready + Ticket, 2);
        }
        if (Rank < Parts && Sizes[Rank]) {
            const auto Begin = Offsets[Rank];
            const auto End = Begin + Sizes[Rank] - 1;
            auto *List = Directory + Rank * Tiles;
            unsigned Id;

            do {
                Id = BulkAcquire(List + Begin / BulkTile);
            } while (!Id);
            First[Rank] = Id - 1;
            if (Begin / BulkTile != End / BulkTile) {
                Last[Rank] = BulkAcquire(List + End / BulkTile) - 1;
            }
        }
        if (Ticket + 1 == Tiles && Rank < 32) {
            unsigned Carry = 0, Pages = 0;

            for (unsigned P = 0; P < Parts; P += 32) {
                const auto Bin = P + Lane;
                const auto Total = Bin < Parts ? Offsets[Bin] + Sizes[Bin] : 0;
                const auto N = Total / BulkTile + (Total % BulkTile != 0);
                const auto Sum = BulkScan(Total);
                const auto CountPages = BulkScan(N);

                if (Bin < Parts) {
                    Header->Size[Bin] = Total;
                    Header->Start[Bin] = Carry + Sum - Total;
                    Header->Page[Bin] = Pages + CountPages - N;
                }
                Carry += __shfl_sync(0xffffffff, Sum, 31);
                Pages += __shfl_sync(0xffffffff, CountPages, 31);
            }
        }
        __syncthreads();
        if (Rank < BulkThreads) {
            for (unsigned Bin = Rank / 32; Bin < Parts; Bin += BulkThreads / 32) {
                for (unsigned I = Lane; I < Sizes[Bin]; I += 32) {
                    const auto J = Offsets[Bin] % BulkTile + I;
                    const auto Page = J < BulkTile ? First[Bin] : Last[Bin];

                    Records[size_t(Page) * BulkTile + J % BulkTile] =
                        Tile.Bins[Start[Bin] + I];
                }
            }
        }
        __syncthreads();
        if (gridDim.x == Tiles) {
#ifdef PH_BULK_CANCEL
            if (!Rank) {
                const auto Bar = BulkBarrier(&Barrier);
                const auto Addr = uint32_t(__cvta_generic_to_shared(&Response));

                asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta."
                             "mbarrier::complete_tx::bytes.b128 [%0], [%1];"
                             :: "r"(Addr), "r"(Bar) : "memory");
                BulkWait(Bar, 16);
                asm volatile(
                    "{ .reg .b128 R; .reg .pred OK;\n"
                    "ld.shared.b128 R, [%1];\n"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 OK, R;\n"
                    "mov.u32 %0, 0xffffffff;\n"
                    "@OK clusterlaunchcontrol.query_cancel.get_first_ctaid::x."
                    "b32.b128 %0, R; }"
                    : "=r"(InputTile) : "r"(Addr) : "memory");
            }
            __syncthreads();
            Next = InputTile;
            __syncthreads();
            if (Next == UINT32_MAX) {
                break;
            }
#else
            break;
#endif
        }
    }
#ifdef PH_BULK_ASYNC
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template<bool Direct, class Key, bool SinglePart, class Emit>
__global__ void __launch_bounds__(BulkThreads)
GatherBulk(
    static_mphf_ref<Key, staging::none, SinglePart> View,
    const Key *Keys,
    uint32_t Count,
    unsigned Parts,
    BulkHeader *Header,
    const BulkRecord<Key> *Records,
    bulk_order Order,
    Emit Consume
    )
{
    constexpr unsigned Items = 4;
    constexpr unsigned Step = Items * BulkThreads;
    const unsigned Tiles = 1 + (Count - 1) / BulkTile;
    uint32_t Length = Count;
    uint32_t Start = 0;
    uint32_t Base = blockIdx.x * Step;

    if constexpr (!Direct) {
        const auto *Directory = reinterpret_cast<unsigned *>(Header + 1) +
                                (1 + Parts) * Tiles + (Tiles / 32) * Parts;
        unsigned Bin = 0;

#ifdef PH_BULK_ASYNC
        cudaGridDependencySynchronize();
#endif
        if (blockIdx.x >= Header->Pages) {
            return;
        }
        for (unsigned StepBin = Parts / 2; StepBin; StepBin /= 2) {
            if (Header->Page[Bin + StepBin] <= blockIdx.x) {
                Bin += StepBin;
            }
        }
        const auto Page = blockIdx.x - Header->Page[Bin];
        const auto Physical = Directory[Bin * Tiles + Page] - 1;
        const auto Offset = Page * BulkTile;

        Records += size_t(Physical) * BulkTile;
        Start = Header->Start[Bin] + Offset;
        Length = Header->Size[Bin] - Offset;
        Length = Length > BulkTile ? BulkTile : Length;
        Base = 0;
    }
    do {
        Key Input[Items]{};
        uint32_t Slots[Items], Probe[Items];

#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            const auto Pos = Base + threadIdx.x + I * BulkThreads;

            if (Pos < Length) {
                if constexpr (Direct) {
                    Input[I] = Keys[Pos];
                    Probe[I] = Pos;
                } else {
                    const auto Record = Records[Pos];

                    Input[I] = Record.Value;
                    Probe[I] = Record.Probe;
                    Slots[I] = Record.Slot;
                }
            }
        }
        if (Direct || Order == bulk_order::pilot) {
            View.lookup_tile(Input, Slots);
        }
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            const auto Pos = Base + threadIdx.x + I * BulkThreads;

            if (Pos < Length) {
                Consume(Input[I], Slots[I], Probe[I], Start + Pos);
            }
        }
        Base += Step;
    } while (!Direct && Base < Length);
}

#undef PH_BULK_ASYNC
#undef PH_BULK_CANCEL
} // namespace detail

//
// Enqueue on Stream. Construct View with make(). Supply Count aligned
// keys and a disjoint, 16-byte aligned scratch allocation. Keep all
// storage alive until stream completion. Consume(Key, Slot, Probe,
// Position) runs once per probe. Probe restores input order. Position
// is dense in bucket order, with no order guarantee within a bucket.
// Slot is unchecked. Test the range and original key for membership.
//

template<class Key, bool SinglePart, class Emit>
inline cudaError_t
launch_bulk_lookup(
    static_mphf_ref<Key, staging::none, SinglePart> View,
    const Key *Keys,
    uint32_t Count,
    unsigned Parts,
    void *Workspace,
    size_t Bytes,
    Emit Consume,
    cudaStream_t Stream,
    bulk_order Order = bulk_order::slot
    )
{
    const unsigned Tiles = Count ? 1 + (Count - 1) / detail::BulkTile : 0;
    const auto Required = bulk_workspace_bytes<Key>(Count, Parts);
    auto *Header = static_cast<detail::BulkHeader *>(Workspace);
    detail::BulkRecord<Key> *Records = nullptr;
    const auto Gather = detail::GatherBulk<false, Key, SinglePart, Emit>;
    static_assert(traits::is_trivially_copyable_v<Emit>);
    // Pass the functor's actual address even if it overloads operator&.
    auto &Argument = reinterpret_cast<unsigned char &>(Consume);
    void *Arguments[] = {&View, &Keys, &Count, &Parts, &Header, &Records,
                         &Order, &Argument};
    cudaError_t Status;

    if ((Parts != 1 && Parts != 16 && Parts != 32 && Parts != 64) ||
        (Order != bulk_order::slot && Order != bulk_order::pilot)) {
        return cudaErrorInvalidValue;
    }
    if (!Count) {
        return cudaSuccess;
    }
    if (!View.Remap || !View.Pilots || !View.Count || !View.NumParts ||
        !View.BucketsPerPart || !View.SlotsPerPart ||
        !Keys || uintptr_t(Keys) % alignof(Key)) {
        return cudaErrorInvalidValue;
    }
    if (Parts == 1) {
        const auto Direct = detail::GatherBulk<true, Key, SinglePart, Emit>;

        return cudaLaunchKernel(reinterpret_cast<const void *>(Direct),
            1 + (Count - 1) / (4 * detail::BulkThreads),
            detail::BulkThreads, Arguments, 0, Stream);
    }
    if (!Workspace || uintptr_t(Workspace) % 16 || !Required ||
        Bytes < Required) {
        return cudaErrorInvalidValue;
    }
    const auto Partition = detail::PartitionBulk<Key, SinglePart>;
    const auto Metadata = detail::BulkMetadata(Tiles, Parts);
    cudaFuncAttributes Attr{};

    Status = cudaFuncGetAttributes(&Attr, Partition);
    if (Status != cudaSuccess) {
        return Status;
    }
    //
    // The driver can JIT older PTX on newer hardware. Check the virtual
    // target too, since it controls which instructions were compiled.
    //

    if (Attr.ptxVersion < 70) {
        return cudaErrorNotSupported;
    }
    const bool Cancel = Attr.binaryVersion >= 100 && Attr.ptxVersion >= 100;
#if CUDART_VERSION >= 12000 && !defined(__clang__)
    bool Dependent = Attr.binaryVersion >= 90 && Attr.ptxVersion >= 90;

    if (Dependent) {
        Status = cudaFuncGetAttributes(&Attr, Gather);
        if (Status != cudaSuccess) {
            return Status;
        }
        Dependent = Attr.binaryVersion >= 90 && Attr.ptxVersion >= 90;
    }
#endif
    Records = reinterpret_cast<detail::BulkRecord<Key> *>(
        static_cast<uint8_t *>(Workspace) + Metadata);
    Status = cudaMemsetAsync(Workspace, 0, Metadata, Stream);
    if (Status != cudaSuccess) {
        return Status;
    }
    const unsigned Grid = Cancel || Tiles < 256 ? Tiles : 256;

    Status = cudaLaunchKernel(reinterpret_cast<const void *>(Partition),
        Grid, detail::BulkThreads + 32, Arguments, 0, Stream);
    if (Status != cudaSuccess) {
        return Status;
    }
#if CUDART_VERSION >= 12000 && !defined(__clang__)
    if (Dependent) {
        cudaLaunchConfig_t Config{};
        cudaLaunchAttribute Attribute{};

        Attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        Attribute.val.programmaticStreamSerializationAllowed = 1;
        Config.attrs = &Attribute;
        Config.numAttrs = 1;
        Config.gridDim = Tiles + Parts - 1;
        Config.blockDim = detail::BulkThreads;
        Config.stream = Stream;
        return cudaLaunchKernelExC(&Config,
            reinterpret_cast<const void *>(Gather), Arguments);
    }
#endif
    return cudaLaunchKernel(reinterpret_cast<const void *>(Gather),
        Tiles + Parts - 1, detail::BulkThreads, Arguments, 0, Stream);
}
#endif

//
// Prepare the parallel extract stages once on the host. A contiguous
// limb reduces to a single shift and mask. Sparse limbs take six fixed
// stages, independent of the number of selected positions.
//

struct projection128 {
    struct limb {
        uint64_t Mask;
        uint64_t Move[6];
        unsigned Shift;

        PH_VIEW_HD unsigned prepare(uint64_t Bits) noexcept
        {
            unsigned Count = 0;
            Mask = Bits;
            Shift = 0;
            if (!Bits) {
                return 0;
            }
            while (!((Bits >> Shift) & 1)) {
                ++Shift;
            }
            for (uint64_t Remaining = Bits; Remaining; ++Count) {
                Remaining &= Remaining - 1;
            }
            const uint64_t Packed = Bits >> Shift;
            if (!(Packed & (Packed + 1))) {
                return Count;
            }
            Shift = 64;
            uint64_t Holes = ~Bits << 1;
            for (unsigned Stage = 0; Stage < 6; ++Stage) {
                uint64_t Prefix = Holes;
                for (unsigned Step = 1; Step < 64; Step *= 2) {
                    Prefix ^= Prefix << Step;
                }
                Move[Stage] = Prefix & Bits;
                Bits = (Bits ^ Move[Stage]) | (Move[Stage] >> (1u << Stage));
                Holes &= ~Prefix;
            }
            return Count;
        }

        PH_VIEW_HD uint64_t extract(uint64_t Value) const noexcept
        {
            Value &= Mask;
            if (Shift < 64) {
                return Value >> Shift;
            }
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (unsigned Stage = 0; Stage < 6; ++Stage) {
                const uint64_t Moved = Value & Move[Stage];
                Value = (Value ^ Moved) | (Moved >> (1u << Stage));
            }
            return Value;
        }
    };

    limb Low;
    limb High;
    PH_DOWNSIZE_PLAN128 Plan;

    PH_VIEW_HD bool prepare(const PH_DOWNSIZE_PLAN128 &Input) noexcept
    {
        Low = {};
        High = {};
        Plan = Input;
        const unsigned Width = Low.prepare(Plan.Mask.Low);
        const unsigned Total = Width + High.prepare(Plan.Mask.High);
        return (Plan.OutputBits == 32 || Plan.OutputBits == 64) &&
               Width == Plan.LowBits && Total <= Plan.OutputBits &&
               (!Plan.Seed || !Total ||
                (Width == 64 &&
                 Plan.Seed == PH_ONLINE_JIT_PILOT_FOLD_MULTIPLIER));
    }

    PH_VIEW_HD uint64_t project(PH_KEY128 Key) const noexcept
    {
        if (Plan.Mask.Low == UINT64_MAX) {
            return Plan.Seed ? Key.Low ^ (Key.High * Plan.Seed) : Key.Low;
        }
        if (Plan.Seed) {
            const auto Value = PhFoldKey128(Key, Plan.Seed);
            return Plan.OutputBits == 32 ? uint32_t(Value) : Value;
        }
        const auto Value = Low.extract(Key.Low);
        return Plan.Mask.High ?
               Value | (High.extract(Key.High) << Plan.LowBits) : Value;
    }
};

namespace detail {

PH_VIEW_HD inline bool
ValidFastRangeBanks(const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &D) noexcept
{
    const uint64_t Bank1 = D.SecondOffset;
    const uint64_t Bank2 = D.Info.HashMask;
    return Bank1 >= 16 && Bank2 >= 16 &&
           Bank1 + Bank2 == D.Info.NumberOfTableElements &&
           D.Info.NumberOfTableElements <= UINT32_MAX;
}

#ifdef PH_VIEW_DEVICE
template<unsigned Hash, bool FastRange, bool Bipartite>
PH_VIEW_DEVICE uint2
ChmVertices(
    const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &D,
    uint32_t ShiftA,
    uint32_t ShiftB,
    uint32_t ShiftC,
    uint32_t Key
    )
{
    const auto &Info = D.Info;
    const uint32_t Mask = Info.HashMask;
    uint32_t X = Key;
    uint32_t Y = Key;

    if constexpr (Hash == PhOnlineJitHashXorShiftMultiplyRX) {
        X ^= X >> ShiftB;
        Y ^= Y >> ShiftC;
    }
    X *= Info.Seed1;
    Y *= Info.Seed2;

    if constexpr (Hash == PhOnlineJitHashMultiplyShiftR) {
        if constexpr (FastRange) {
            X = __funnelshift_r(X, X, ShiftA);
            Y = __funnelshift_r(Y, Y, ShiftB);
        } else {
            X >>= ShiftA;
            Y >>= ShiftB;
        }
    } else {
        if constexpr (Hash == PhOnlineJitHashMulshrolate2RX ||
                      Hash == PhOnlineJitHashMulshrolate4RX) {
            X = __funnelshift_r(X, X, ShiftB);
            Y = __funnelshift_r(Y, Y, ShiftC);
        }
        if constexpr (Hash == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
            X ^= X >> ShiftB;
            Y ^= Y >> ShiftC;
        }
        if constexpr (Hash == PhOnlineJitHashMulshrolate4RX ||
                      Hash == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
            X *= Info.Seed4;
            Y *= Info.Seed5;
        }
        if constexpr (!FastRange) {
            X >>= ShiftA;
            Y >>= ShiftA;
        }
    }

    if constexpr (FastRange) {
        return make_uint2(__umulhi(X, D.SecondOffset),
                          D.SecondOffset + __umulhi(Y, Mask));
    }
    const uint32_t Offset = Bipartite ? D.SecondOffset : 0;
    return make_uint2(X & Mask, Offset + (Y & Mask));
}

#endif

} // namespace detail

//
// CHM FastRange tables use their own view so CompactPilot kernels keep
// their original layout. Supply the snapshot from GetCudaTableDescriptor
// and the matching device copy of GetCudaTableData. For a 128-bit CHM
// table the snapshot describes the inner 32-bit table. Use projection128
// before lookup and compare the full key for exact membership.
//

template<class Key, class Element, unsigned Hash>
struct fast_range_device_view {
    static_assert(traits::is_unsigned_v<Key> &&
                  (sizeof(Key) == 4 || sizeof(Key) == 8));
    static_assert(traits::is_same_v<Element, uint16_t> ||
                  traits::is_same_v<Element, uint32_t>);
    static_assert(Hash <= PhOnlineJitHashMultiplyXorShiftMultiplyRX);

    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor;
    const Element *Assigned;
    projection128::limb Downsize;

    PH_VIEW_HD static bool
    make(
        fast_range_device_view &View,
        const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &D,
        const void *Table
        ) noexcept
    {
        const auto &Info = D.Info;
        if (!Table || uintptr_t(Table) % alignof(Element) ||
            D.SizeOfStruct != sizeof(D) ||
            D.HashAbiVersion != PH_ONLINE_JIT_HASH_ABI_VERSION ||
            !detail::MatchesLayout(&D.Flags, detail::Layout::FastRange) ||
            !detail::ValidFastRangeBanks(D) ||
            Info.HashFunctionId != Hash || !Info.NumberOfKeys ||
            Info.NumberOfKeys > UINT32_MAX ||
            Info.KeySizeInBytes != 4 ||
            Info.OriginalKeySizeInBytes != sizeof(Key) ||
            Info.AssignedElementSizeInBytes != sizeof(Element) ||
            D.TableDataSizeInBytes > SIZE_MAX ||
            D.TableDataSizeInBytes !=
                Info.NumberOfTableElements * sizeof(Element)) {
            return false;
        }
        projection128::limb Projection{};
        if constexpr (sizeof(Key) == 8) {
            if ((D.DownsizeMode != PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS &&
                 D.DownsizeMode != PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX) ||
                Projection.prepare(Info.DownsizeBitmap) > 32) {
                return false;
            }
        } else if (D.DownsizeMode != PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE ||
                   Info.DownsizeBitmap) {
            return false;
        }
        View = {D, static_cast<const Element *>(Table), Projection};
        return true;
    }

#ifdef PH_VIEW_DEVICE
    PH_VIEW_DEVICE uint32_t lookup(Key Value) const noexcept
    {
        uint32_t Projected = uint32_t(Value);
        if constexpr (sizeof(Key) == 8) {
            Projected = uint32_t(Downsize.extract(Value));
        }
        const auto Seed = Descriptor.Info.Seed3;
        const auto Pair = detail::ChmVertices<Hash, true, true>(
            Descriptor, Seed & 31u, (Seed >> 8) & 31u, (Seed >> 16) & 31u,
            Projected);
        const uint32_t Y = __ldg(Assigned + Pair.y);
        const uint32_t X = __ldg(Assigned + Pair.x);
        return (X + Y) & Descriptor.Info.IndexMask;
    }
#endif
};

struct device_view128 {
    static_mphf_ref<uint64_t> Index;
    const PH_KEY128 *OrderedKeys;
    projection128 Projection;

    PH_VIEW_HD static bool
    make(
        device_view128 &View,
        const PH_ONLINE_JIT_CUDA_DEVICE_TABLE &Table
        ) noexcept
    {
        if (Table.SizeOfStruct != sizeof(Table) || Table.Reserved ||
            !Table.OrderedKeys ||
            uintptr_t(Table.OrderedKeys) % alignof(PH_KEY128)) {
            return false;
        }
        auto D = Table.Descriptor;
        if (D.Info.OriginalKeySizeInBytes != sizeof(PH_KEY128) ||
            D.DownsizeMode != PH_ONLINE_JIT_CUDA_DOWNSIZE_WIDE ||
            D.MoveMask[3] > 64 || D.MoveMask[4] > 64) {
            return false;
        }
        const PH_DOWNSIZE_PLAN128 Plan{
            {D.MoveMask[0], D.MoveMask[1]}, D.MoveMask[2],
            uint32_t(D.MoveMask[3]), uint32_t(D.MoveMask[4])};
        D.Info.OriginalKeySizeInBytes = sizeof(uint64_t);
        D.DownsizeMode = PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE;
        projection128 Prepared{};
        if (!Prepared.prepare(Plan) ||
            !static_mphf_ref<uint64_t>::make(View.Index, D, Table.TableData)) {
            return false;
        }
        View.Projection = Prepared;
        View.OrderedKeys = static_cast<const PH_KEY128 *>(Table.OrderedKeys);
        return true;
    }

#ifdef PH_VIEW_DEVICE
    PH_VIEW_DEVICE uint32_t find128(PH_KEY128 Key) const noexcept
    {
        const uint32_t Slot = Index.lookup(Projection.project(Key));
        if (Slot >= Index.Count) {
            return UINT32_MAX;
        }
        const auto Exact = OrderedKeys[Slot];
        return Exact.Low == Key.Low && Exact.High == Key.High ?
               Slot : UINT32_MAX;
    }
#endif
};

//
// A split map borrows OrderedKeys and a separate payload array. A packed
// map instead borrows an array of packed_entry objects containing both.
// try_get() leaves the output untouched on misses. By default it uses
// device assignment, element by element for arrays. For trivially copyable
// payloads with deleted or host-only assignment, try_get<payload_copy::bytes>
// copies the representation instead. Supply a complete nonvolatile output
// object with all bytes writable in that case (no shared tail padding).
// The output must be separate from the immutable table and payloads.
//

enum class payload_copy { assign, bytes };

#ifdef PH_VIEW_DEVICE
namespace detail {

template<payload_copy Copy, class Payload>
PH_VIEW_DEVICE void
copy_payload(Payload &Result, const Payload &Value) noexcept
{
    if constexpr (Copy == payload_copy::bytes) {
        static_assert(traits::is_trivially_copyable_v<Payload> &&
                      !traits::is_volatile_v<Payload>);
        // Take byte addresses to bypass any overloaded operator&.
        auto &Output = reinterpret_cast<unsigned char &>(Result);
        const auto &Input = reinterpret_cast<const unsigned char &>(Value);
        memcpy(&Output, &Input, sizeof(Result));
    } else if constexpr (traits::is_array_v<Payload>) {
        for (size_t Index = 0; Index < traits::extent_v<Payload>; ++Index) {
            detail::copy_payload<Copy>(Result[Index], Value[Index]);
        }
    } else {
        Result = Value;
    }
}

} // namespace detail
#endif

template<class Key, class Payload>
struct alignas(sizeof(Key) + sizeof(Payload) <= 8 ? 8 : 16) packed_entry {
    static_assert(traits::is_trivially_copyable_v<traits::remove_cv_t<Payload>> &&
                  sizeof(Payload) <= 8);
    Key First;
    Payload Second;
};

template<class Key, class Payload, staging Mode = staging::none,
         bool Packed = false>
struct static_perfect_map_ref {
    device_view<Key, Mode> View;
    const Payload *Payloads;

    PH_VIEW_HD static bool
    make(
        static_perfect_map_ref &Ref,
        const PH_ONLINE_JIT_CUDA_DEVICE_TABLE &Table,
        const Payload *Values
        ) noexcept
    {
        static_assert(Mode == staging::none);
        if (!Values || uintptr_t(Values) % alignof(Payload) ||
            !device_view<Key>::make(Ref.View, Table)) {
            return false;
        }
        Ref.Payloads = Values;
        return true;
    }

#ifdef PH_VIEW_DEVICE
    template<payload_copy Copy = payload_copy::assign>
    PH_VIEW_DEVICE bool try_get(Key Value, Payload &Result) const noexcept
    {
        const auto Slot = View.find(Value);
        if (Slot == UINT32_MAX) {
            return false;
        }
        detail::copy_payload<Copy>(Result, Payloads[Slot]);
        return true;
    }
#endif
};

template<class Key, class Payload, staging Mode>
struct static_perfect_map_ref<Key, Payload, Mode, true> {
    using Entry = packed_entry<Key, Payload>;
    static_mphf_ref<Key, Mode> Index;
    const Entry *Entries;

    PH_VIEW_HD static bool
    make(
        static_perfect_map_ref &Ref,
        const PH_ONLINE_JIT_CUDA_DEVICE_TABLE &Table,
        const Entry *Values
        ) noexcept
    {
        static_assert(Mode == staging::none);
        if (!Values || uintptr_t(Values) % alignof(Entry) ||
            !static_mphf_ref<Key, Mode>::make(Ref.Index, Table)) {
            return false;
        }
        Ref.Entries = Values;
        return true;
    }

#ifdef PH_VIEW_DEVICE
    template<payload_copy Copy = payload_copy::assign>
    PH_VIEW_DEVICE bool try_get(Key Value, Payload &Result) const noexcept
    {
        const uint32_t Slot = Index.lookup(Value);
        if (Slot >= Index.Count) {
            return false;
        }

        //
        // An aligned pair can still compile into two dependent loads.
        // Fetch equal-width scalars in one vector instruction. For class
        // payloads use the requested copy policy, even at equal widths.
        //

        if constexpr (sizeof(Key) == sizeof(Payload) &&
                      traits::is_scalar_v<Payload> &&
                      !traits::is_volatile_v<Payload>) {
            Key First;
            Key Bits;
            if constexpr (sizeof(Key) == 4) {
                asm("ld.global.v2.u32 {%0, %1}, [%2];"
                    : "=r"(First), "=r"(Bits) : "l"(Entries + Slot) : "memory");
            } else {
                asm("ld.global.v2.u64 {%0, %1}, [%2];"
                    : "=l"(First), "=l"(Bits) : "l"(Entries + Slot) : "memory");
            }
            if (First != Value) {
                return false;
            }
            auto &Output = reinterpret_cast<unsigned char &>(Result);
            memcpy(&Output, &Bits, sizeof(Result));
        } else {
            const Entry &Item = Entries[Slot];
            if (Item.First != Value) {
                return false;
            }
            detail::copy_payload<Copy>(Result, Item.Second);
        }
        return true;
    }
#endif
};

} // namespace perfecthash::cuda

#undef PH_VIEW_HAS_PIPELINE
#undef PH_VIEW_HD
#undef PH_VIEW_DEVICE

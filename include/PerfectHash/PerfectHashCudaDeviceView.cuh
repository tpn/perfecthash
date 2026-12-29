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
#include <type_traits>

#if defined(__CUDACC__) || defined(__CUDA__)
#include <cuda_runtime.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(__has_include)
#if __has_include(<cuda_pipeline_primitives.h>)
#include <cuda_pipeline_primitives.h>
#define PH_VIEW_HAS_PIPELINE 1
#endif
#endif
#define PH_VIEW_HD __host__ __device__
#define PH_VIEW_DEVICE __device__ __forceinline__
#else
#define PH_VIEW_HD
#endif

namespace perfecthash::cuda {

enum class staging { none, pilots, table };

//
// SinglePart removes the partition calculation for tables with NumParts == 1.
// make() checks that requirement. The default accepts any partition count.
//

template<class Key, staging Stage = staging::none, bool SinglePart = false>
struct static_mphf_ref {
    static_assert(std::is_unsigned<Key>::value &&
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

    static bool
    valid(const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &D) noexcept
    {
        const auto &Info = D.Info;
        const uint64_t Buckets = uint64_t(D.NumParts) * Info.HashMask;
        const uint64_t Slots = uint64_t(D.NumParts) * D.SlotsPerPart;
        const uint64_t Bytes = uint64_t(D.RemapCount) * sizeof(uint32_t);
        return D.SizeOfStruct == sizeof(D) &&
            D.HashAbiVersion == PH_ONLINE_JIT_HASH_ABI_VERSION &&
            D.Flags == PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT &&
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

    static bool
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

    static bool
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
            uint64_t X = Input[Index] ^ Seed;
            X = (X ^ (X >> 30)) * 0xBF58476D1CE4E5B9ULL;
            X = (X ^ (X >> 27)) * 0x94D049BB133111EBULL;
            X ^= X >> 31;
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

    static bool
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
// Prepare the parallel extract stages once on the host. A contiguous
// limb reduces to a single shift and mask. Sparse limbs take six fixed
// stages, independent of the number of selected positions.
//

struct projection128 {
    struct limb {
        uint64_t Mask;
        uint64_t Move[6];
        unsigned Shift;

        unsigned prepare(uint64_t Bits) noexcept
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

    bool prepare(const PH_DOWNSIZE_PLAN128 &Input) noexcept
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

inline bool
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
    static_assert(std::is_unsigned_v<Key> &&
                  (sizeof(Key) == 4 || sizeof(Key) == 8));
    static_assert(std::is_same_v<Element, uint16_t> ||
                  std::is_same_v<Element, uint32_t>);
    static_assert(Hash <= PhOnlineJitHashMultiplyXorShiftMultiplyRX);

    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor;
    const Element *Assigned;
    projection128::limb Downsize;

    static bool
    make(
        fast_range_device_view &View,
        const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &D,
        const void *Table
        ) noexcept
    {
        constexpr auto Flags = PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE |
                               PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE;
        const auto &Info = D.Info;
        if (!Table || uintptr_t(Table) % alignof(Element) ||
            D.SizeOfStruct != sizeof(D) ||
            D.HashAbiVersion != PH_ONLINE_JIT_HASH_ABI_VERSION ||
            D.Flags != Flags || !detail::ValidFastRangeBanks(D) ||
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

    static bool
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
        static_assert(std::is_trivially_copyable_v<Payload> &&
                      !std::is_volatile_v<Payload>);
        // Take byte addresses to bypass any overloaded operator&.
        auto &Output = reinterpret_cast<unsigned char &>(Result);
        const auto &Input = reinterpret_cast<const unsigned char &>(Value);
        memcpy(&Output, &Input, sizeof(Result));
    } else if constexpr (std::is_array_v<Payload>) {
        for (size_t Index = 0; Index < std::extent_v<Payload>; ++Index) {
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
    static_assert(std::is_trivially_copyable_v<std::remove_cv_t<Payload>> &&
                  sizeof(Payload) <= 8);
    Key First;
    Payload Second;
};

template<class Key, class Payload, staging Mode = staging::none,
         bool Packed = false>
struct static_perfect_map_ref {
    device_view<Key, Mode> View;
    const Payload *Payloads;

    static bool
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

    static bool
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
                      std::is_scalar_v<Payload> &&
                      !std::is_volatile_v<Payload>) {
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

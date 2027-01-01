/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashGf2Retrieval.cuh

Abstract:

    Opt-in CUDA C++17 static functions for distinct 32-bit keys. Build a
    TABLE<8> or TABLE<16> from device keys and uint16_t payloads in range.
    Payloads may repeat. Lookup returns the exact payload for a build key.
    Other keys evaluate the same binary linear form (zero for an empty
    table). A matching value does not establish membership. LookupGuarded
    requires a separate sorted copy of the build keys, costs another 32
    bits per key and returns UINT32_MAX on a miss.

    Build is synchronous. Reuse or destroy its WORKSPACE after it returns.
    Lookups enqueue on the default stream. Keep inputs, outputs and table
    alive and disjoint until completion. Use the same device throughout,
    finish lookups before rebuilding and check CUDA completion errors.
    Build and nonempty queries clear stale thread-local CUDA errors before
    launching work. Check earlier operations before calling this interface.
    Failed builds invalidate the table, including previously returned views.

--*/

#pragma once

#include <stdint.h>
#ifdef _MSC_VER
#include <sal.h>
#else
#include "no_sal2.h"
#endif

#if defined(__CUDACC__) || defined(__CUDA__)
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#endif

namespace PerfectHash::Gf2 {

//
// One bit per key in each surjective half (up to 64 keys). If both
// endpoints occur only once, that edge alone cannot cover both vertices.
// Survivors still require an exact orientation check.
//

#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
inline
bool
HasIsolatedEdge(
    _In_ uint64_t LeftSingletons,
    _In_ uint64_t RightSingletons
    )
{
    return (LeftSingletons & RightSingletons) != 0;
}

#if defined(__CUDACC__) || defined(__CUDA__)

constexpr uint32_t MaxKeys = 0x00ffffffu;

typedef struct _VIEW {
    const uint32_t *Stripes;
    const uint32_t *Offsets;
    uint32_t Bands;
    uint32_t Salt;
    uint32_t Reciprocal;
    uint32_t Count;
} VIEW;

namespace Detail {

__host__ __device__
inline
uint32_t
Mix(
    _In_ uint32_t Key
    )
{
    Key ^= Key >> 16;
    Key *= 0x7feb352du;
    Key ^= Key >> 15;
    Key *= 0x846ca68bu;
    return Key ^ (Key >> 16);
}

__host__ __device__
inline
uint32_t
Word(
    _In_ uint32_t Key,
    _In_ uint32_t Seed,
    _In_ uint32_t Index
    )
{
    return Mix(Key + Seed * 0x9e3779b9u + (Index + 1) * 0x85ebca6bu);
}

template<uint32_t Bits>
__global__
void
Group(
    _In_ VIEW View,
    _In_ const uint32_t *Keys,
    _In_ const uint16_t *Payloads,
    _Inout_ uint32_t *Counts,
    _Out_ uint32_t *Order,
    _Inout_ uint32_t *Failure
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < View.Count) {
        uint32_t Id = Mix(Keys[Index] ^ View.Salt) % View.Bands;
        uint32_t Slot = atomicAdd(Counts + Id, 1u);

        if (Slot < 128) {
            Order[Id * 128 + Slot] = Index;
        } else {
            atomicOr(Failure, 1u);
        }
        if (Bits == 8 && Payloads[Index] > 255) {
            atomicOr(Failure, 2u);
        }
    }
}

//
// Each warp owns one square binary system. Each lane holds four rows
// in registers. Owner records the pivot column or a sentinel (128 for
// available, 129 for padding). The same row operations solve every
// payload bit at once. Ignore columns to the right of the square.
//

static
__global__
void
Solve(
    _In_ const uint32_t *Keys,
    _In_ const uint16_t *Payloads,
    _In_ const uint32_t *Order,
    _In_ const uint32_t *Counts,
    _Inout_ uint32_t *Offsets,
    _Out_ uint16_t *Values,
    _Inout_ uint32_t *Failure,
    _In_ uint32_t Bands
    )
{
    uint32_t Lane = threadIdx.x & 31;
    uint32_t Id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    uint32_t Count, Seed, Index, Column, Panel, Base;
    uint32_t Key[4], Value[4], Owner[4], Row[4][4], Right[4];

    if (Id >= Bands) {
        return;
    }
    Count = Counts[Id];
    if (!Count || Count > 128) {
        return;
    }
    Base = Offsets[Id];
    __syncwarp();
    #pragma unroll
    for (Index = 0; Index < 4; Index++) {
        uint32_t Position = Index * 32 + Lane;
        uint32_t Slot = Position < Count ? Order[Id * 128 + Position] : 0;

        Key[Index] = Keys[Slot];
        Value[Index] = Payloads[Slot];
    }
    for (Seed = 0; Seed < 256; Seed++) {
        bool Good = true;

        #pragma unroll
        for (Index = 0; Index < 4; Index++) {
            Owner[Index] = Lane + Index * 32 < Count ? 128 : 129;
            Right[Index] = Value[Index];
            #pragma unroll
            for (Panel = 0; Panel < 4; Panel++) {
                Row[Index][Panel] = Word(Key[Index], Seed, Panel);
            }
        }

        #pragma unroll
        for (Panel = 0; Panel < 4; Panel++) {
            for (Column = Panel * 32;
                 Good && Column < Count && Column < Panel * 32 + 32;
                 Column++) {
                uint32_t Bit = 1u << (Column & 31);
                uint32_t Choice = 0;
                uint32_t Votes, Leader, Slot, Pivot, Part;
                uint32_t Selected[4] = {};
                uint32_t Entry = 0;

                #pragma unroll
                for (Index = 0; Index < 4; Index++) {
                    if (Owner[Index] == 128 && (Row[Index][Panel] & Bit)) {
                        Choice |= 1u << Index;
                    }
                }
                Votes = __ballot_sync(UINT32_MAX, Choice != 0);
                if (!Votes) {
                    Good = false;
                    break;
                }
                Leader = __ffs(Votes) - 1;
                Slot = __ffs(Choice) - 1;
                #pragma unroll
                for (Index = 0; Index < 4; Index++) {
                    if (Index == Slot) {
                        Entry = Right[Index];
                        #pragma unroll
                        for (Part = 0; Part < 4; Part++) {
                            Selected[Part] = Row[Index][Part];
                        }
                    }
                }
                Pivot = __shfl_sync(UINT32_MAX, Entry, Leader);
                #pragma unroll
                for (Part = 0; Part < 4; Part++) {
                    Selected[Part] = __shfl_sync(UINT32_MAX,
                                                 Selected[Part],
                                                 Leader);
                }
                #pragma unroll
                for (Index = 0; Index < 4; Index++) {
                    if (Lane == Leader && Slot == Index) {
                        Owner[Index] = Column;
                    } else if (Row[Index][Panel] & Bit) {
                        Right[Index] ^= Pivot;
                        #pragma unroll
                        for (Part = 0; Part < 4; Part++) {
                            Row[Index][Part] ^= Selected[Part];
                        }
                    }
                }
            }
        }
        if (Good) {
            #pragma unroll
            for (Index = 0; Index < 4; Index++) {
                if (Owner[Index] < Count) {
                    Values[Base + Owner[Index]] = uint16_t(Right[Index]);
                }
            }
            if (!Lane) {
                Offsets[Id] = Base | (Seed << 24);
            }
            return;
        }
    }
    if (!Lane) {
        atomicOr(Failure, 1u);
    }
}

//
// Transpose 32 answers into Bits words. Initialize all padding stripes
// so that the last group can always load four complete stripes.
//

template<uint32_t Bits>
__global__
void
Transpose(
    _In_ const uint16_t *Values,
    _In_ uint32_t Count,
    _Out_ uint32_t *Stripes
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t Value = Index < Count ? Values[Index] : 0;
    uint32_t Lane = Index & 31;
    uint32_t Stripe = Index / 32;
    uint32_t Bit, Result = 0;

    #pragma unroll
    for (Bit = 0; Bit < Bits; Bit++) {
        uint32_t Line = __ballot_sync(UINT32_MAX, (Value >> Bit) & 1);

        if (Lane == Bit) {
            Result = Line;
        }
    }
    if (Lane < Bits && Stripe < (Count + 31) / 32 + 4) {
        Stripes[Stripe * Bits + Lane] = Result;
    }
}

__device__
inline
uint32_t
LowMask(
    _In_ uint32_t Bits
    )
{
    uint32_t Shifted;

    // PTX clamps shifts of 32 or more to 32, yielding an all-ones mask.
    asm("shl.b32 %0, 1, %1;" : "=r"(Shifted) : "r"(Bits));
    return Shifted - 1;
}

__device__
inline
bool
Contains(
    _In_ const uint32_t *Sorted,
    _In_ uint32_t Count,
    _In_ uint32_t Key
    )
{
    uint32_t First = 0;
    uint32_t Last = Count;

    while (First < Last) {
        uint32_t Middle = (First + Last) / 2;

        if (Sorted[Middle] < Key) {
            First = Middle + 1;
        } else {
            Last = Middle;
        }
    }
    return First < Count && Sorted[First] == Key;
}

//
// Four lanes evaluate one equation. Starting partway through a stripe
// shifts some coefficients into the next lane and possibly a fifth
// stripe. Mask both ends before combining parities across the group.
//

template<uint32_t Bits, class Result>
__global__
void
Probe(
    _In_ VIEW View,
    _In_ const uint32_t *Keys,
    _Out_ Result *Results,
    _In_ uint32_t Count,
    _In_opt_ const uint32_t *Sorted
    )
{
    constexpr uint32_t Packs = Bits / 4;
    uint32_t Lane = threadIdx.x & 3;
    uint32_t Index = blockIdx.x * (blockDim.x / 4) + threadIdx.x / 4;
    uint32_t Active = __ballot_sync(UINT32_MAX, Index < Count);
    uint32_t Key, Hash, Id, Header, Start, Shift, End, Current, Previous;
    uint32_t Coefficients, Mask, Pack, Value = 0;
    const uint4 *Base, *Input;
    uint4 Fragments[Packs];

    if (Index >= Count) {
        return;
    }
    Key = Keys[Index];
    Hash = Mix(Key ^ View.Salt);

    // The reciprocal underestimates the quotient by at most one.
    Id = Hash - __umulhi(Hash, View.Reciprocal) * View.Bands;
    if (Id >= View.Bands) {
        Id -= View.Bands;
    }
    Header = View.Offsets[Id];
    Start = Header & MaxKeys;
    Shift = Start & 31;
    End = (View.Offsets[Id + 1] & MaxKeys) - (Start & ~31u);
    Current = Word(Key, Header >> 24, Lane);
    Previous = __shfl_up_sync(Active, Current, 1, 4);
    Coefficients = __funnelshift_l(Lane ? Previous : 0, Current, Shift);
    Mask = Coefficients & LowMask(End - min(End, 32 * Lane));
    Base = reinterpret_cast<const uint4 *>(View.Stripes) + (Start / 32) * Packs;
    Input = Base + Lane * Packs;

#if defined(__NVCC__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
    // Each stripe starts at a multiple of 32 bytes in a cudaMalloc buffer.
    #pragma unroll
    for (Pack = 0; Pack < Packs; Pack += 2) {
        uint64_t First, Second, Third, Fourth;

        asm("ld.global.v4.b64 {%0,%1,%2,%3}, [%4];"
            : "=l"(First), "=l"(Second), "=l"(Third), "=l"(Fourth)
            : "l"(Input + Pack) : "memory");
        Fragments[Pack] = make_uint4(uint32_t(First), uint32_t(First >> 32),
                                     uint32_t(Second), uint32_t(Second >> 32));
        Fragments[Pack + 1] = make_uint4(uint32_t(Third), uint32_t(Third >> 32),
                                         uint32_t(Fourth), uint32_t(Fourth >> 32));
    }
#else
    #pragma unroll
    for (Pack = 0; Pack < Packs; Pack++) {
        Fragments[Pack] = Input[Pack];
    }
#endif

    #pragma unroll
    for (Pack = 0; Pack < Packs; Pack++) {
        Fragments[Pack].x &= Mask;
        Fragments[Pack].y &= Mask;
        Fragments[Pack].z &= Mask;
        Fragments[Pack].w &= Mask;
    }
    if (Lane == 3 && End > 128) {
        uint32_t Tail = __funnelshift_l(Current, 0, Shift) & LowMask(End - 128);

        #pragma unroll
        for (Pack = 0; Pack < Packs; Pack++) {
            uint4 Stripe = Base[4 * Packs + Pack];

            Fragments[Pack].x ^= Stripe.x & Tail;
            Fragments[Pack].y ^= Stripe.y & Tail;
            Fragments[Pack].z ^= Stripe.z & Tail;
            Fragments[Pack].w ^= Stripe.w & Tail;
        }
    }
    #pragma unroll
    for (Pack = 0; Pack < Packs; Pack++) {
        Value |= (__popc(Fragments[Pack].x) & 1) << (Pack * 4);
        Value |= (__popc(Fragments[Pack].y) & 1) << (Pack * 4 + 1);
        Value |= (__popc(Fragments[Pack].z) & 1) << (Pack * 4 + 2);
        Value |= (__popc(Fragments[Pack].w) & 1) << (Pack * 4 + 3);
    }
    Value ^= __shfl_xor_sync(Active, Value, 1, 4);
    Value ^= __shfl_xor_sync(Active, Value, 2, 4);
    if (Lane == 0) {
        if constexpr (sizeof(Result) == 4) {
            if (!Contains(Sorted, View.Count, Key)) {
                Value = UINT32_MAX;
            }
        }
        Results[Index] = Result(Value);
    }
}

//
// Keep storage across builds of the same size. Separate the two retained
// arrays from temporary construction storage.
//

template<class Type>
struct BUFFER {
    Type *Data = nullptr;
    size_t Length = 0;

    BUFFER() = default;
    BUFFER(const BUFFER &) = delete;
    BUFFER &operator=(const BUFFER &) = delete;

    ~BUFFER()
    {
        if (Data) {
            cudaFree(Data);
        }
    }

    cudaError_t
    Resize(
        _In_ size_t Count
        )
    {
        cudaError_t Status;

        if (Count == Length) {
            return cudaSuccess;
        }
        if (Data) {
            Status = cudaFree(Data);
            Data = nullptr;
            Length = 0;
            if (Status != cudaSuccess) {
                return Status;
            }
        }
        if (Count) {
            Status = cudaMalloc(&Data, Count * sizeof(Type));
            if (Status != cudaSuccess) {
                return Status;
            }
            Length = Count;
        }
        return cudaSuccess;
    }
};

} // namespace Detail

struct WORKSPACE {
    Detail::BUFFER<uint32_t> Counts;
    Detail::BUFFER<uint32_t> Order;
    Detail::BUFFER<uint16_t> Values;
    Detail::BUFFER<uint8_t> Scan;
};

#define PH_GF2_TRY(Expression)                  \
    do {                                        \
        cudaError_t Status = (Expression);      \
        if (Status != cudaSuccess) {            \
            if (Submitted) {                    \
                (void)cudaStreamSynchronize(0); \
            }                                   \
            return Status;                      \
        }                                       \
    } while (0)

template<uint32_t Bits>
class TABLE {
    static_assert(Bits == 8 || Bits == 16, "Expected 8 or 16 payload bits");

    Detail::BUFFER<uint32_t> Stripes;
    Detail::BUFFER<uint32_t> Offsets;
    VIEW Current = {};

    template<class Result>
    cudaError_t
    Query(
        _In_reads_(Count) const uint32_t *Keys,
        _Out_writes_(Count) Result *Results,
        _In_ uint32_t Count,
        _In_opt_ const uint32_t *Sorted
        ) const
    {
        if (!Current.Salt || (Count && (!Keys || !Results))) {
            return cudaErrorInvalidValue;
        }
        if (!Count) {
            return cudaSuccess;
        }
        (void)cudaGetLastError();
        if (!Current.Count) {
            return cudaMemsetAsync(Results, sizeof(Result) == 4 ? 255 : 0,
                                   size_t(Count) * sizeof(Result));
        }
        Detail::Probe<Bits><<<1 + (Count - 1) / 32, 128>>>(
            Current, Keys, Results, Count, Sorted);
        return cudaGetLastError();
    }

public:
    //
    // Salt zero means no valid build. The returned pointers remain valid
    // until the next Build or destruction of this table.
    //

    VIEW
    View() const
    {
        return Current;
    }

    size_t
    SizeInBytes() const
    {
        return sizeof(VIEW) + sizeof(uint32_t) * (Offsets.Length +
                                                   Stripes.Length);
    }

    //
    // The exclusive scan provides a 24-bit start offset per band plus a
    // terminal offset. Each solved band adds its local retry in the high
    // byte. Overflow or rank exhaustion discards the whole attempt.
    // Invalid inputs (including duplicate keys) or failure to find a
    // full-rank partition in 64 salts return cudaErrorInvalidValue.
    //

    cudaError_t
    Build(
        _Inout_ WORKSPACE &Work,
        _In_reads_(Count) const uint32_t *Keys,
        _In_reads_(Count) const uint16_t *Payloads,
        _In_ uint32_t Count
        )
    {
        uint32_t Bands, Rows, ScanCount, Attempt, Failure;
        bool Submitted = false;
        uint32_t *Failed;
        size_t Bytes = 0;
        VIEW Next = {};

        Current = {};
        if (Count > MaxKeys || (Count && (!Keys || !Payloads))) {
            return cudaErrorInvalidValue;
        }
        (void)cudaGetLastError();
        Bands = (Count + 83) / 84;
        Rows = Count ? (Count + 31) / 32 + 4 : 0;

        //
        // Include the terminal offset and round to complete 16-byte stores.
        // This avoids a masked tail in the CUB bulk copy, whose writes
        // initcheck can miss. Zero padding repeats the terminal offset.
        //

        ScanCount = Count ? (Bands + 1 + 3) & ~3u : 0;
        PH_GF2_TRY(Stripes.Resize(Rows * Bits));
        PH_GF2_TRY(Offsets.Resize(ScanCount));
        if (!Count) {
            Current.Salt = 1;
            return cudaSuccess;
        }

        PH_GF2_TRY(Work.Counts.Resize(ScanCount + 1));
        PH_GF2_TRY(Work.Order.Resize(Bands * 128));
        PH_GF2_TRY(Work.Values.Resize(Count));
        Failed = Work.Counts.Data + ScanCount;
        PH_GF2_TRY(cub::DeviceScan::ExclusiveSum(
            nullptr, Bytes, Work.Counts.Data, Offsets.Data, ScanCount));
        PH_GF2_TRY(Work.Scan.Resize(Bytes));

        Next = {Stripes.Data, Offsets.Data, Bands, 1,
                UINT32_MAX / Bands, Count};
        //
        // Small consecutive XOR salts merely permute aligned key ranges.
        // Keep the first partition and mix retries across all key bits.
        // After submission, drain the stream on any CUDA error before
        // returning the original failure to the caller.
        //

        Submitted = true;
        for (Attempt = 1; Attempt <= 64; Attempt++) {
            Next.Salt = Attempt == 1 ? 1 : Detail::Mix(Attempt);
            PH_GF2_TRY(cudaMemset(Work.Counts.Data, 0,
                                  (ScanCount + 1) * sizeof(uint32_t)));
            Detail::Group<Bits><<<(Count + 255) / 256, 256>>>(
                Next, Keys, Payloads, Work.Counts.Data,
                Work.Order.Data, Failed);
            PH_GF2_TRY(cudaGetLastError());
            PH_GF2_TRY(cub::DeviceScan::ExclusiveSum(
                Work.Scan.Data, Bytes, Work.Counts.Data,
                Offsets.Data, ScanCount));
            Detail::Solve<<<(Bands + 3) / 4, 128>>>(
                Keys, Payloads, Work.Order.Data, Work.Counts.Data,
                Offsets.Data, Work.Values.Data, Failed, Bands);
            PH_GF2_TRY(cudaGetLastError());
            PH_GF2_TRY(cudaMemcpy(&Failure, Failed, sizeof(Failure),
                                  cudaMemcpyDeviceToHost));
            if (Failure & 2) {
                return cudaErrorInvalidValue;
            }
            if (!Failure) {
                Detail::Transpose<Bits><<<(Rows + 3) / 4, 128>>>(
                    Work.Values.Data, Count, Stripes.Data);
                PH_GF2_TRY(cudaGetLastError());
                PH_GF2_TRY(cudaStreamSynchronize(nullptr));
                Current = Next;
                return cudaSuccess;
            }
        }
        return cudaErrorInvalidValue;
    }

    cudaError_t
    Lookup(
        _In_reads_(Count) const uint32_t *Keys,
        _Out_writes_(Count) uint16_t *Results,
        _In_ uint32_t Count
        ) const
    {
        return Query(Keys, Results, Count, nullptr);
    }

    cudaError_t
    LookupGuarded(
        _In_reads_(Count) const uint32_t *Keys,
        _Out_writes_(Count) uint32_t *Results,
        _In_ uint32_t Count,
        _In_reads_(Current.Count) const uint32_t *SortedKeys
        ) const
    {
        if (Current.Count && !SortedKeys) {
            return cudaErrorInvalidValue;
        }
        return Query(Keys, Results, Count, SortedKeys);
    }
};

#undef PH_GF2_TRY
#endif

} // namespace PerfectHash::Gf2

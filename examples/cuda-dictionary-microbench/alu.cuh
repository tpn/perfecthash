/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Table-free arithmetic from static_mphf_ref::lookup_tile, Chm01 and projection128.

--*/

#pragma once

#include "common.cuh"
#include <stdexcept>

namespace bench::alu {

enum class Op { Pilot1, Pilot2, Pilot12, Msr, Msrx, Rotate, Contiguous, Sparse };

struct Parameters {
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
    perfecthash::cuda::projection128::limb Limb{};
};

__host__ __device__ inline uint32_t scale(uint32_t X, uint32_t Size)
{
#ifdef __CUDA_ARCH__
    return __umulhi(X, Size);
#else
    return uint32_t((uint64_t(X) * Size) >> 32);
#endif
}

__host__ __device__ inline uint64_t high(uint64_t A, uint64_t B)
{
#ifdef __CUDA_ARCH__
    return __umul64hi(A, B);
#else
    // Base 2^32 schoolbook product, including carries from the low half.
    const uint64_t X = uint32_t(A), Y = uint32_t(B);
    const uint64_t Mid = (A >> 32) * Y + ((X * Y) >> 32);
    return (A >> 32) * (B >> 32) + (Mid >> 32) +
           ((X * (B >> 32) + uint32_t(Mid)) >> 32);
#endif
}

template<Op Mode>
__host__ __device__ inline uint32_t step(uint64_t Key, const Parameters &P)
{
    if constexpr (Mode == Op::Contiguous || Mode == Op::Sparse) {
#ifdef __CUDA_ARCH__
        // Specialize the low limb's path. No bits selected in the upper limb.
        auto Limb = P.Limb;
        Limb.Shift = Mode == Op::Contiguous ? 17 : 64;
        return uint32_t(Limb.extract(Key));
#else
        if constexpr (Mode == Op::Contiguous) {
            return uint32_t(Key >> 17);
        }
        uint32_t Packed = 0;
        for (unsigned Bit = 0; Bit < 32; ++Bit) {
            Packed |= uint32_t((Key >> (2 * Bit + 1)) & 1) << Bit;
        }
        return Packed;
#endif
    } else if constexpr (Mode == Op::Msr || Mode == Op::Msrx || Mode == Op::Rotate) {
        // Already projected 32-bit inputs. Preserve both 16-bit vertices.
#ifdef __CUDA_ARCH__
        constexpr auto Hash = Mode == Op::Msr ? PhOnlineJitHashMultiplyShiftR :
            Mode == Op::Msrx ? PhOnlineJitHashMultiplyShiftRX :
                               PhOnlineJitHashMulshrolate2RX;
        const uint2 Pair = perfecthash::cuda::detail::ChmVertices<Hash, false, false>(
            P.D, 16, 11, 25, uint32_t(Key));
        return Pair.x | (Pair.y << 16);
#else
        uint32_t X = uint32_t(Key) * P.D.Info.Seed1;
        uint32_t Y = uint32_t(Key) * P.D.Info.Seed2;
        if constexpr (Mode == Op::Rotate) {
            X = (X >> 11) | (X << 21);
            Y = (Y >> 25) | (Y << 7);
        }
        return (X >> 16) | ((Y >> (Mode == Op::Msr ? 11 : 16)) << 16);
#endif
    } else {
        // Dimensions of the 1.5M option fixture. Arithmetic stops at the
        // pre-remap slot. Replace the pilot read with a register byte.
        constexpr uint32_t Slots = 101440, Buckets = 27473;
        uint64_t X = Key;
        uint32_t Part = 0;
        uint32_t Bucket = uint32_t(Key);
        if constexpr (Mode != Op::Pilot2) {
            X ^= 0x61961d34ec57a923ULL;
            X = (X ^ (X >> 30)) * 0xbf58476d1ce4e5b9ULL;
            X = (X ^ (X >> 27)) * 0x94d049bb133111ebULL;
            X ^= X >> 31;
            const uint64_t Product = (X >> 32) * 15;
            Part = uint32_t(Product >> 32);
            const uint32_t Rem = uint32_t(Product);
            const uint32_t Square = scale(Rem, Rem);
            const uint32_t Skew = Square - (Square >> 2) + (Rem >> 2);
            Bucket = Part * Buckets + scale(Skew, Buckets);
        }
        if constexpr (Mode == Op::Pilot1) {
            // Retain the low hash word too, as a real Stage 2 would.
            return Bucket ^ uint32_t(X);
        }
        uint64_t C = (uint64_t(uint8_t(Bucket)) + 1) * 0x9e3779b97f4a7c15ULL;
        C = ((C ^ (C >> 30)) * 0xbf58476d1ce4e5b9ULL) | 1;
        const uint64_t Value = X ^ C;
        const uint64_t Fold = (Value * C) ^ high(Value, C);
        return Part * Slots + scale(uint32_t(Fold ^ (Fold >> 32)), Slots);
    }
}

// Each chain and round has a salt. Feed the previous result back into
// both input words so that narrow results still exercise the high bits.
template<Op Mode>
__host__ __device__ inline uint32_t next(uint32_t State, uint32_t Salt,
                                         const Parameters &P)
{
    return step<Mode>((uint64_t(State) << 32) | (State ^ Salt), P);
}

constexpr unsigned Chains = 4, Threads = 256 * 256;
constexpr unsigned Rounds = 63, SerialRounds = 511;

__host__ __device__ inline uint32_t salt(unsigned Id, unsigned I)
{
    return (Id + 1) * 0x9e3779b9u ^ I * 0x85ebca6bu;
}

template<Op Mode>
__global__ void alu_rate(Parameters P, uint32_t *Out)
{
    const unsigned Id = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t State[Chains];
#pragma unroll
    for (unsigned J = 0; J < Chains; ++J) {
        State[J] = Id + Threads * J;
    }
#pragma unroll 1
    for (unsigned I = 0; I < Rounds; ++I) {
#pragma unroll
        for (unsigned J = 0; J < Chains; ++J) {
            State[J] = next<Mode>(State[J], salt(Id + Threads * J, I), P);
        }
    }
#pragma unroll
    for (unsigned J = 0; J < Chains; ++J) {
        Out[Id + Threads * J] = State[J];
    }
}

template<Op Mode>
__global__ void alu_latency(Parameters P, uint32_t *Out, uint64_t *Elapsed)
{
    uint32_t State = threadIdx.x;
    const auto Start = clock64();
#pragma unroll 1
    for (unsigned I = 0; I < SerialRounds; ++I) {
        State = next<Mode>(State, salt(threadIdx.x, I), P);
    }
    const auto Stop = clock64();
    Out[threadIdx.x] = State;
    if (!threadIdx.x) {
        *Elapsed = Stop - Start;
    }
}

template<Op Mode>
void run(const std::string &Filter, const std::string &Name, unsigned Repeats)
{
    if (Filter != "all" && Filter != "alu" && Filter != Name) {
        return;
    }
    Parameters P;
    P.D.Info.Seed1 = 0x9e3779b9u;
    P.D.Info.Seed2 = 0x85ebca6bu;
    P.D.Info.HashMask = 65535;
    P.Limb.prepare(Mode == Op::Sparse ? 0xaaaaaaaaaaaaaaaaULL :
                                        (uint64_t(UINT32_MAX) << 17));

    for (bool Serial : {false, true}) {
        const unsigned Count = Serial ? 32 : Threads * Chains;
        const unsigned Steps = Serial ? SerialRounds : Rounds;
        Buffer<uint32_t> Out(Count);
        Buffer<uint64_t> Elapsed(1);
        const double Ms = measure(Repeats, [&] {
            if (Serial) {
                alu_latency<Mode><<<1, 32>>>(P, Out.data(), Elapsed.data());
            } else {
                alu_rate<Mode><<<Threads / 256, 256>>>(P, Out.data());
            }
        });
        const auto Actual = Out.read();
        uint64_t Digest = 0;
        for (unsigned Id = 0; Id < Count; ++Id) {
            uint32_t Expected = Id;
            for (unsigned I = 0; I < Steps; ++I) {
                Expected = next<Mode>(Expected, salt(Id, I), P);
            }
            if (Actual[Id] != Expected) {
                throw std::runtime_error(Name + " chain mismatch at " +
                                         std::to_string(Id));
            }
            Digest = Digest * 31 + Actual[Id];
        }
        const double Cycles = Serial && !profile ?
            double(Elapsed.read()[0]) / Steps : 0;
        report(Name + (Serial ? "-latency" : "-rate"), Serial ? 1 : Chains,
               Count * Steps, Ms, Cycles, 0, Digest);
    }
}

} // namespace bench::alu

namespace bench {

inline void run_alu(const std::string &Filter, unsigned Repeats)
{
    using alu::Op;
    alu::run<Op::Pilot1>(Filter, "pilot1", Repeats);
    alu::run<Op::Pilot2>(Filter, "pilot2", Repeats);
    alu::run<Op::Pilot12>(Filter, "pilot12", Repeats);
    alu::run<Op::Msr>(Filter, "msr", Repeats);
    alu::run<Op::Msrx>(Filter, "msrx", Repeats);
    alu::run<Op::Rotate>(Filter, "mulshrolate2rx", Repeats);
    alu::run<Op::Contiguous>(Filter, "contiguous", Repeats);
    alu::run<Op::Sparse>(Filter, "sparse", Repeats);
}

} // namespace bench

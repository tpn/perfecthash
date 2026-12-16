/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

    Generate deterministic triples and check each vector in a gathered row.

--*/

#pragma once

#include "experiment.cuh"
#include <random>
#include <type_traits>

namespace llm {

// An odd multiplier permutes the 63-bit domain, so the first N rows
// cannot overlap with the next Q (the guaranteed nonmembers).
inline Key Context(Row I)
{
    constexpr Row Mask = (1u << 21) - 1;
    const Key K = I * 0x9e3779b97f4a7c15ULL + 317;
    return Triple(Row(K >> 42) & Mask, Row(K >> 21) & Mask, Row(K) & Mask);
}

inline std::vector<Key> Contexts(Row N)
{
    std::vector<Key> Keys(N);
    for (Row I = 0; I < N; ++I) {
        Keys[I] = Context(I);
    }
    return Keys;
}

struct Batch {
    std::vector<Key> Keys;
    std::vector<Row> Expected;
    Row Misses = 0;

    Batch(Row N, Row Q, Row Pct) : Keys(Q), Expected(Q)
    {
        std::mt19937 Random(317);
        const Row Hits = Row((uint64_t(Q) * Pct + 50) / 100);
        for (Row I = 0; I < Q; ++I) {
            Expected[I] = I < Hits ? Random() % N : Miss;
        }
        if (Hits) {
            Expected[0] = 0;
        }
        if (Hits > 1) {
            Expected[1] = N - 1;
        }
        std::shuffle(Expected.begin(), Expected.end(), Random);
        for (Row I = 0; I < Q; ++I) {
            Keys[I] = Context(Expected[I] == Miss ? N + I : Expected[I]);
        }
        Misses = Q - Hits;
    }
};

// Treat FP8 and BF16 rows as opaque bytes. Encode row and offset so that
// reading the wrong row or returning a partial vector fails validation.
__host__ __device__ inline uint4 Pattern(Row Id, Row Column)
{
    return {Id + 1, Column, ~Id, Id ^ Column};
}

__global__ void Fill(uint4 *Data, size_t First, size_t End, Row Width)
{
    for (size_t I = First + blockIdx.x * blockDim.x + threadIdx.x;
         I < End; I += gridDim.x * blockDim.x) {
        Data[I] = Pattern(Row(I / Width), Row(I % Width));
    }
}

struct Payload {
    uint4 *Data = nullptr;
    void *Host = nullptr;

    Payload(size_t Bytes, bool Mapped)
    {
        if (Mapped) {
            Check(cudaHostAlloc(&Host, Bytes, cudaHostAllocMapped));
            const auto Status = cudaHostGetDevicePointer(&Data, Host, 0);
            if (Status != cudaSuccess) {
                cudaFreeHost(Host);
                Check(Status);
            }
        } else {
            Check(cudaMalloc(&Data, Bytes));
        }
    }

    Payload(const Payload &) = delete;
    Payload &operator=(const Payload &) = delete;

    ~Payload()
    {
        if (Host) {
            cudaFreeHost(Host);
        } else {
            cudaFree(Data);
        }
    }
};

inline Row Validate(const std::vector<uint4> &Output, const Batch &B, Row N,
                    Row Width, bool Heads, const std::string &Name)
{
    Row False = 0;
    for (size_t I = 0; I < B.Keys.size(); ++I) {
        Row Id = B.Expected[I];
        if (!Heads && Id == Miss && Output[I * Width].x) {
            Id = Output[I * Width].x - 1;
            Require(Id < N && Name.substr(0, 3) == "tag", "unexpected hit");
            const Row Bits = std::stoul(Name.substr(3));
            Require(((Mix(B.Keys[I]) ^ Mix(Context(Id))) &
                     ((Key(1) << Bits) - 1)) == 0, "wrong fingerprint");
            ++False;
        }
        for (Row J = 0; J < Width; ++J) {
            if (Heads) {
                Id = Modular{N}(B.Keys[I], J / (Width / 4));
            }
            const auto Want = Id == Miss ? uint4{} : Pattern(Id, J);
            const auto Got = Output[I * Width + J];
            Require(Got.x == Want.x && Got.y == Want.y &&
                    Got.z == Want.z && Got.w == Want.w, "wrong row bytes");
        }
    }
    return False;
}

inline void Embedding(Row N, Row Dim, bool Bf16, bool Mapped,
                      size_t Budget, bool Smoke)
{
    const Row Q = Smoke ? 259 : 32768;
    const Row Width = Dim * (Bf16 ? 2 : 1) / sizeof(uint4);
    const size_t Bytes = size_t(N) * Width * sizeof(uint4);
    Require(Bytes <= Budget, "row storage exceeds specified byte budget");
    std::cerr << "embedding bytes " << Bytes << '\n';
    Payload Rows(Bytes, Mapped);
    // Large mapped writes can hit a kernel watchdog. Limit each launch
    // to 16 MiB and use global vector offsets across chunk boundaries.
    constexpr size_t Chunk = (16u << 20) / sizeof(uint4);
    const size_t Count = Bytes / sizeof(uint4);
    for (size_t First = 0; First < Count; First += Chunk) {
        const size_t End = (std::min)(First + Chunk, Count);
        Fill<<<Blocks(Row(End - First)), Threads>>>(Rows.Data, First,
                                                    End, Width);
        Check(cudaGetLastError());
    }
    Check(cudaDeviceSynchronize());
    Buffer<Key> Keys(Contexts(N));
    Buffer<uint4> Output(size_t(Q) * Width);
    auto Run = [&](auto Find, const Method &M) {
        constexpr bool Heads = std::is_same_v<decltype(Find), Modular>;
        for (Row Pct : {0, 5, 20, 50, 100}) {
            const Batch B(N, Q, Pct);
            const Buffer<Key> Probes(B.Keys);
            Output.Poison();
            const auto Pass = Time([&] {
                engram_lookup<Heads><<<Blocks(Q * 32), Threads>>>(
                    Find, Probes.Data, Q, Rows.Data, Width, Output.Data);
            }, Smoke ? 1 : 10);
            const Row False = Validate(Output.Read(), B, N, Width, Heads, M.Name);
            const Row Accepted = Heads ? Q : Q - B.Misses + False;
            Report("embedding", N, Q, Pct, Mapped ? "mapped" : "device",
                   Bf16 ? "bf16" : "fp8", Dim, M, Bytes, Pass, B.Misses,
                   False, size_t(Accepted) * Width * sizeof(uint4));
        }
    };
    ExactMethods(Keys, Run);
    Tags<uint8_t>(Keys, Run);
    Tags<uint16_t>(Keys, Run);
    Tags<uint32_t>(Keys, Run);
    Run(Modular{N}, {"modular4", 0, 0});
}

} // namespace llm

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

    Differential tests and reference indexes for candidate masking.

--*/

#pragma once

#include "experiment.cuh"
#include <thrust/execution_policy.h>
#include <thrust/transform_scan.h>
#include <limits>
#include <numeric>
#include <random>
#include <utility>

namespace llm {

__global__ void Extract(const Key *Keys, Row N, Row *Tokens)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < N) {
        Tokens[I] = Row(Keys[I]);
    }
}

__global__ void Mark(const Key *Keys, Row N, Row Words, Row *Bits)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < N) {
        const Key K = Keys[I];
        atomicOr(Bits + Row(K >> 32) * Words + Row(K) / 32,
                 1u << (Row(K) % 32));
    }
}

struct Popcount {
    __device__ Row operator()(Row X) const { return __popc(X); }
};

inline auto Dfa(Row Vocab, Row States, Row Degree, Row Candidates,
                bool Smoke, bool Warmup = false)
{
    const Row N = States * Degree;
    const Row Q = States * Candidates;
    std::vector<Key> Edges(N), Queries(Q);
    std::vector<Row> Next(N), Expected(Q), Tokens(Vocab);
    std::vector<float> Logits(Q);
    std::mt19937 Random(731), Sample(617);
    std::iota(Tokens.begin(), Tokens.end(), Row(0));
    Row Misses = 0;
    for (Row S = 0; S < States; ++S) {
        std::shuffle(Tokens.begin(), Tokens.end(), Random);
        std::sort(Tokens.begin(), Tokens.begin() + Degree);
        std::vector<Row> Oracle(Vocab, Miss);
        for (Row J = 0; J < Degree; ++J) {
            const Row Id = S * Degree + J;
            Edges[Id] = Edge(S, Tokens[J]);
            Next[Id] = Random() % States;
            Oracle[Tokens[J]] = Next[Id];
        }
        for (Row J = 0; J < Candidates; ++J) {
            const Row I = S * Candidates + J;
            const Row Token = Candidates == Vocab ? J : Sample() % Vocab;
            Queries[I] = Edge(S, Token);
            Expected[I] = Oracle[Token];
            Misses += Expected[I] == Miss;
            Logits[I] = float(int(I % 63) - 31);
        }
    }
    const Buffer<Key> Keys(Edges), Probes(Queries);
    const Buffer<Row> Values(Next);
    const Buffer<float> Inputs(Logits);
    Buffer<Transition> Output(Q);
    auto Run = [&](auto Find, const Method &M) {
        if (Warmup) {
            return;
        }
        Output.Poison();
        const auto Pass = Time([&] {
            dfa_transition_mask<<<Blocks(Q), Threads>>>(
                Find, Probes.Data, Q, Inputs.Data, Values.Data, Output.Data);
        }, Smoke ? 1 : 30);
        const auto Result = Output.Read();
        for (Row I = 0; I < Q; ++I) {
            const float Want = Expected[I] == Miss ?
                -std::numeric_limits<float>::infinity() : Logits[I];
            Require(Result[I].Next == Expected[I] && Result[I].Logit == Want,
                    "wrong masked logit or state");
        }
        Report("dfa", N, Q, Row(100.0 * (Q - Misses) / Q + 0.5),
               "device", "u32", Degree, M, N * sizeof(Row), Pass,
               Misses, 0, (Q - Misses) * sizeof(Row));
    };
    ExactMethods(Keys, Run);
    {
        const auto Start = BeginBuild();
        Buffer<Row> Compact(N);
        Extract<<<Blocks(N), Threads>>>(Keys.Data, N, Compact.Data);
        Run(Sorted{Compact.Data, Degree}, Ready("csr", Start, N * sizeof(Row)));
    }
    {
        const auto Start = BeginBuild();
        const Row Words = (Vocab + 31) / 32;
        const Row Count = States * Words;
        Buffer<Row> Bits(Count), Ranks(Count);
        Check(cudaMemset(Bits.Data, 0, Count * sizeof(Row)));
        Mark<<<Blocks(N), Threads>>>(Keys.Data, N, Words, Bits.Data);
        Check(cudaGetLastError());
        // The exclusive popcount identifies the first sorted transition
        // of each word, including when consecutive states have empty words.
        thrust::transform_exclusive_scan(
            thrust::device, Bits.Data, Bits.Data + Count, Ranks.Data,
            Popcount{}, Row(0), thrust::plus<Row>{});
        Run(Dense{Bits.Data, Ranks.Data, Words},
            Ready("dense", Start, Count * 2 * sizeof(Row)));
    }
    // Expose the generated transition table for the small smoke comparison.
    return std::make_pair(std::move(Edges), std::move(Next));
}

} // namespace llm

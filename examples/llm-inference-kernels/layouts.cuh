/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

    Device-side lookup layouts for fixed, distinct contexts and edges.

--*/

#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cstdint>

namespace llm {

using Key = uint64_t;
using Row = uint32_t;
using View = perfecthash::cuda::device_view<Key>;
using Index = perfecthash::cuda::static_mphf_ref<Key>;
constexpr Row Miss = UINT32_MAX;

constexpr Key Triple(Row A, Row B, Row C)
{
    return (Key(A) << 42) | (Key(B) << 21) | C;
}

constexpr Key Continuation(uint16_t A, uint16_t B, uint16_t C, uint16_t D)
{
    return (Key(A) << 48) | (Key(B) << 32) | (Key(C) << 16) | D;
}

__host__ __device__ inline Key Edge(Row State, Row Token)
{
    return (Key(State) << 32) | Token;
}

__host__ __device__ inline Key Mix(Key K)
{
    K = (K ^ (K >> 30)) * 0xbf58476d1ce4e5b9ULL;
    K = (K ^ (K >> 27)) * 0x94d049bb133111ebULL;
    return K ^ (K >> 31);
}

struct Exact {
    View Table;
    const Row *Rows;

    __device__ Row operator()(Key K) const
    {
        const Row Slot = Table.find(K);
        return Slot == Miss ? Miss : Rows[Slot];
    }
};

template<class Tag>
__global__ void MakeTags(Index Table, const Key *Keys, Tag *Tags)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < Table.Count) {
        // Only the known build keys may scatter without a range check.
        Tags[Table.lookup(Keys[I])] = Tag(Mix(Keys[I]));
    }
}

template<class Tag>
struct Approximate {
    Index Table;
    const Tag *Tags;
    const Row *Rows;

    __device__ Row operator()(Key K) const
    {
        const Row Slot = Table.lookup(K);
        return Slot < Table.Count && Tags[Slot] == Tag(Mix(K)) ?
               Rows[Slot] : Miss;
    }
};

struct Modular {
    Row Count;

    __host__ __device__ Row operator()(Key K, Row Head) const
    {
        return Row(Mix(K + Head + 1) % Count);
    }
};

// One whole warp per probe. Four modular heads each supply one quarter
// of the row. Every other policy looks up one row and can reject a probe.
template<bool MultiHead, class Find>
__global__ void engram_lookup(Find Lookup, const Key *Probes, Row Count,
                              const uint4 *Data, Row Width, uint4 *Out)
{
    const Row Q = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (Q >= Count) {
        return;
    }
    const Row Lane = threadIdx.x % 32;
    Row Id = Miss;
    if constexpr (MultiHead) {
        if (Lane < 4) {
            Id = Lookup(Probes[Q], Lane);
        }
    } else if (Lane == 0) {
        Id = Lookup(Probes[Q]);
    }
    for (Row J = Lane; J < Width; J += 32) {
        const Row Head = MultiHead ? J / (Width / 4) : 0;
        const Row R = __shfl_sync(0xffffffff, Id, Head);
        Out[size_t(Q) * Width + J] = R == Miss ?
            uint4{} : Data[size_t(R) * Width + J];
    }
}

struct Draft {
    Key Tokens;
    Row Present;
};

template<class Find>
__global__ void speculative_ngram_draft(Find Lookup, const Key *Probes,
                                        Row Count, const Key *Words, Draft *Out)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < Count) {
        const Row Id = Lookup(Probes[I]);
        Out[I] = {Id == Miss ? Key(0) : Words[Id], Id != Miss};
    }
}

struct Sorted {
    const Row *Tokens;
    Row Degree;

    __device__ Row operator()(Key K) const
    {
        Row Low = Row(K >> 32) * Degree;
        const Row End = Low + Degree;
        Row High = End;
        while (Low < High) {
            const Row Mid = Low + (High - Low) / 2;
            if (Tokens[Mid] < Row(K)) {
                Low = Mid + 1;
            } else {
                High = Mid;
            }
        }
        return Low < End && Tokens[Low] == Row(K) ? Low : Miss;
    }
};

struct Dense {
    const Row *Bits;
    const Row *Ranks;
    Row WordsPerState;

    __device__ Row operator()(Key K) const
    {
        const Row Word = Row(K >> 32) * WordsPerState + Row(K) / 32;
        const Row Mask = 1u << (Row(K) % 32);
        const Row BitsHere = Bits[Word];
        return (BitsHere & Mask) ?
               Ranks[Word] + __popc(BitsHere & (Mask - 1)) : Miss;
    }
};

struct Transition {
    float Logit;
    Row Next;
};

template<class Find>
__global__ void dfa_transition_mask(Find Lookup, const Key *Queries, Row Count,
                                    const float *Logits, const Row *Next,
                                    Transition *Out)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < Count) {
        const Row Id = Lookup(Queries[I]);
        Out[I] = Id == Miss ? Transition{-CUDART_INF_F, Miss} :
                             Transition{Logits[I], Next[Id]};
    }
}

} // namespace llm

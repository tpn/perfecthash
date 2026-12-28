/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphSolver.hpp

Abstract:

    Select the scalar Chm01 hash and layout once per graph operation.
    Use the same host/device arithmetic as Chm02 for the curated hashes.

--*/

#pragma once

#include <stdint.h>

//
// The shared template uses CUDA execution-space annotations.  Compile its
// host implementation here without requiring a CUDA toolkit or runtime.
//

#define HOST
#define DEVICE
#include "PerfectHashTableHashExCpp.hpp"
#undef DEVICE
#undef HOST

namespace {

template<typename PairType>
struct _GRAPH_PAIR_TRAITS {
    using KeyType = KEY;
    using VertexType = decltype(PairType::Vertex1);
    using VertexPairType = PairType;
};

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout>
struct _GRAPH_SCALAR_HASH {
    static constexpr bool DisjointBanks = Layout == PhCuGraphLayout::FastRange;

    ULONG Bank1Vertices;
    union {
        ULONG VertexMask;
        ULONG Bank2Vertices;
    };

    explicit _GRAPH_SCALAR_HASH(
        _In_ PPERFECT_HASH_TABLE Table
        )
        : Bank1Vertices(Table->Bank1Elements)
    {
        if constexpr (DisjointBanks) {
            Bank2Vertices = Table->Bank2Elements;
        } else {
            VertexMask = Table->HashMask;
        }
    }

    template<typename PairType>
    PairType
    Pair(
        _In_ KEY Key,
        _In_ const GRAPH_SEEDS &Seeds
        ) const
    {
        return GraphCuHashKey<_GRAPH_PAIR_TRAITS<PairType>, HashId, Layout>(
            this, Key, Seeds);
    }
};

typedef struct _GRAPH_LEGACY_HASH {
    static constexpr bool DisjointBanks = false;

    PPERFECT_HASH_TABLE Table;

    template<typename PairType>
    PairType
    Pair(
        _In_ KEY Key,
        _In_ GRAPH_SEEDS &Seeds
        ) const
    {
        PairType Result;

        if constexpr (sizeof(PairType) == sizeof(VERTEX16_PAIR)) {
            Result.AsULong = PhChm01HashPair16(Table,
                                               Key,
                                               Seeds.Seeds,
                                               (USHORT)Table->HashMask);
        } else {
            Result.AsULongLong = PhChm01HashPair32(Table,
                                                   Key,
                                                   Seeds.Seeds,
                                                   Table->HashMask);
        }
        return Result;
    }
} GRAPH_LEGACY_HASH;

template<PhCuGraphLayout Layout, typename Operation>
FORCEINLINE
auto
GraphDispatchHashId(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ const Operation &Run
    )
{
#define PH_DISPATCH_HASH(Name)                                         \
    case PerfectHashHash##Name##FunctionId:                            \
        return Run(_GRAPH_SCALAR_HASH<                                 \
                   PerfectHashHash##Name##FunctionId, Layout>{Table});

    switch ((ULONG)Table->HashFunctionId) {
        PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(PH_DISPATCH_HASH)
        default:
            return Run(GRAPH_LEGACY_HASH{ Table });
    }

#undef PH_DISPATCH_HASH
}

template<typename PairType, typename Operation>
FORCEINLINE
auto
GraphDispatchHash(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ const Operation &Run
    )
{
    if (Table->State.UsingFastRange != FALSE) {
        //
        // FastRange maps each endpoint into a separate half-open range.
        // Retain collision checks if the bank extents cannot be represented
        // by the selected vertex width.
        //

        constexpr ULONGLONG Capacity =
            1ULL << (8 * sizeof(PairType::Vertex1));

        if (!Table->Bank1Elements || !Table->Bank2Elements ||
            (ULONGLONG)Table->Bank1Elements + Table->Bank2Elements > Capacity) {
            return Run(GRAPH_LEGACY_HASH{ Table });
        }
        return GraphDispatchHashId<PhCuGraphLayout::FastRange>(Table, Run);
    }
    if (Table->State.UsingBipartite != FALSE) {
        return GraphDispatchHashId<PhCuGraphLayout::BipartitePow2>(Table, Run);
    }
    return GraphDispatchHashId<PhCuGraphLayout::ClassicPow2>(Table, Run);
}

}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

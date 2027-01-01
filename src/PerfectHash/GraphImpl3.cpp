/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    GraphImpl3.cpp

Abstract:

    This module is our third implementation of the graph module for the perfect
    hash library.  It is derived from improvements made to NetBSD's nbperf
    module in late 2020/early 2021, overhauled in 2026 with:

      - Packed 32-bit (Degree8 << 24) | XorEdge24 vertex representation for
        graphs with < 2^24 keys (halving Vertices3 footprint for L1/L2 cache
        residency).
      - Single-pass register-carried chain-following O(V + E) degree-1 peeling
        with branchless XOR neighbor resolution (eliminating multi-pass queue
        rescans and redundant endpoint loads).
      - Companion PeeledVertices recording during peeling for branchless,
        VisitedVerticesBitmap-free reverse assignment in GraphAssign3/16.
      - Dirty-tracking integration and O(k) early-collision touched-vertex
        cleanup to eliminate full-buffer GraphReset zeroing on failed attempts.

    [*]: https://github.com/tpn/nbperf/blob/master/v2/nbperf-chm.c

--*/

/*	$NetBSD: graph2.c,v 1.5 2021/01/07 16:03:08 joerg Exp $	*/
/*-
 * Copyright (c) 2009 The NetBSD Foundation, Inc.
 * All rights reserved.
 *
 * This code is derived from software contributed to The NetBSD Foundation
 * by Joerg Sonnenberger.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in
 *    the documentation and/or other materials provided with the
 *    distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 * FOR A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE
 * COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY OR CONSEQUENTIAL DAMAGES (INCLUDING,
 * BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
 * AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
 * OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 */

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4365 4505 4514 4996 5029 5220)
#if _MSC_VER >= 1950
#pragma warning(disable: 4865)
#endif
#endif

#ifndef EXTERN_C_BEGIN
#define EXTERN_C_BEGIN extern "C" {
#define EXTERN_C_END }
#endif

EXTERN_C_BEGIN
#include "stdafx.h"
#include "PerfectHashEventsPrivate.h"
EXTERN_C_END

#include "GraphImpl3.h"
#include "GraphSolver.hpp"

#ifdef _MSC_VER
#pragma warning(pop)
// The ETW manifest uses signed attempts and unsigned HRESULTs.
#pragma warning(disable: 4365 4710 4711 5045)
#endif

namespace {

#define PH_PACKED_DEGREE_ONE      0x01000000u
#define PH_PACKED_DEGREE_MAX_MASK 0xFF000000u
#define PH_PACKED_EDGE_MASK       0x00FFFFFFu

#if defined(__GNUC__) || defined(__clang__)
#define PH_UNLIKELY(Expr) __builtin_expect(!!(Expr), 0)
#else
#define PH_UNLIKELY(Expr) (Expr)
#endif

FORCEINLINE
VOID
GraphRecordHighestDeletedEdges(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfEdgesDeleted
    )
{
    ULONG Highest;
    ULONG Observed;
    volatile ULONG *Slot = &Graph->Info->Context->HighestDeletedEdgesCount;

#ifdef PH_WINDOWS
    Highest = (ULONG)InterlockedCompareExchange((volatile LONG *)Slot, 0, 0);
#else
    Highest = __atomic_load_n(Slot, __ATOMIC_RELAXED);
#endif
    while (NumberOfEdgesDeleted > Highest) {
        Observed = (ULONG)InterlockedCompareExchange((volatile LONG *)Slot,
                                                     (LONG)NumberOfEdgesDeleted,
                                                     (LONG)Highest);
        if (Observed == Highest) {
            break;
        }
        Highest = Observed;
    }
}

NOINLINE
VOID
GraphPromotePackedVertices3(
    _Inout_ PGRAPH Graph
    )
{
    LONGLONG Index;
    PULONG Packed = Graph->PackedVertices3;
    PVERTEX3 Unpacked = Graph->Vertices3;

    for (Index = (LONGLONG)Graph->NumberOfVertices - 1; Index >= 0; --Index) {
        ULONG Word = Packed[Index];
        Unpacked[Index].Degree = Word >> 24;
        Unpacked[Index].Edges = Word & PH_PACKED_EDGE_MASK;
    }
    Graph->Flags.AttemptPromotedVertices3 = TRUE;
}

template<typename Traits>
FORCEINLINE
bool
GraphUsesPackedVertices(
    _In_ PGRAPH Graph
    )
{
    return Traits::SupportsPacked &&
           Graph->Flags.UsingPackedVertices3 != FALSE &&
           Graph->Flags.AttemptPromotedVertices3 == FALSE;
}

template<typename Traits, bool UsePacked>
FORCEINLINE
auto
GraphVertexArray(
    _In_ PGRAPH Graph
    )
{
    if constexpr (UsePacked) {
        return Graph->PackedVertices3;
    } else {
        return Graph->*Traits::Vertices;
    }
}

template<typename Traits>
FORCEINLINE
VOID
GraphAddWideEdge(
    _Inout_ typename Traits::State *Vertices,
    _In_ typename Traits::Edge Edge,
    _In_ typename Traits::Vertex First,
    _In_ typename Traits::Vertex Second
    )
{
    Vertices[First].Edges ^= Edge;
    ++Vertices[First].Degree;
    Vertices[Second].Edges ^= Edge;
    ++Vertices[Second].Degree;
}

FORCEINLINE
bool
GraphTryAddPackedEdge(
    _Inout_ PULONG Vertices,
    _In_ EDGE Edge,
    _In_ VERTEX First,
    _In_ VERTEX Second
    )
{
    ULONG P1 = Vertices[First];
    ULONG P2 = Vertices[Second];

    if (PH_UNLIKELY(P1 >= PH_PACKED_DEGREE_MAX_MASK ||
                    P2 >= PH_PACKED_DEGREE_MAX_MASK)) {
        return false;
    }

    Vertices[First] = (P1 ^ Edge) + PH_PACKED_DEGREE_ONE;
    Vertices[Second] = (P2 ^ Edge) + PH_PACKED_DEGREE_ONE;
    return true;
}

template<typename Traits>
VOID
GraphAddEdgeImpl(
    _Inout_ PGRAPH Graph,
    _In_ typename Traits::Edge Edge,
    _In_ typename Traits::Vertex First,
    _In_ typename Traits::Vertex Second
    )
{
    if (GraphUsesPackedVertices<Traits>(Graph)) {
        if (GraphTryAddPackedEdge(Graph->PackedVertices3,
                                  Edge,
                                  First,
                                  Second)) {
            return;
        }
        GraphPromotePackedVertices3(Graph);
    }

    GraphAddWideEdge<Traits>(Graph->*Traits::Vertices, Edge, First, Second);
}

//
// Clear only touched vertices on early collisions.  After promotion the
// entire expanded buffer must be cleared before the next packed attempt.
//

template<typename Traits>
VOID
GraphFinishAddKeys(
    _Inout_ PGRAPH Graph,
    _In_ HRESULT Result,
    _In_ ULONG Edge
    )
{
    const auto *Pairs = Graph->*Traits::Pairs;
    ULONG Index;

    //
    // The wide 32-bit loop leaves the dirty flag alone for an empty input.
    // A collision on the first key never modifies the vertex array.
    //

    if (!Edge && (FAILED(Result) ||
                  (Traits::SupportsPacked &&
                   !Graph->Flags.UsingPackedVertices3 &&
                   !Graph->Flags.AttemptPromotedVertices3))) {
        return;
    }

    if (SUCCEEDED(Result) ||
        Edge > (Graph->NumberOfVertices >> 4) ||
        (Traits::SupportsPacked && Graph->Flags.AttemptPromotedVertices3)) {
        Graph->Flags.Vertices3Dirty = TRUE;
        return;
    }

    if (PH_UNLIKELY(!Pairs || !(Graph->*Traits::Vertices))) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    if (GraphUsesPackedVertices<Traits>(Graph)) {
        PULONG Vertices = Graph->PackedVertices3;

        for (Index = 0; Index < Edge; ++Index) {
            Vertices[Pairs[Index].Vertex1] = 0;
            Vertices[Pairs[Index].Vertex2] = 0;
        }
    } else {
        auto *Vertices = Graph->*Traits::Vertices;

        for (Index = 0; Index < Edge; ++Index) {
            Vertices[Pairs[Index].Vertex1] = {};
            Vertices[Pairs[Index].Vertex2] = {};
        }
    }
}

//
// The packed loop stops before adding a degree-256 edge.  Resume at that
// same edge in the wide loop, with no further promotion tests.
//

template<typename Traits, bool Add, bool UsePacked, typename HashType>
FORCEINLINE
HRESULT
GraphAddKeysScalarLoop(
    _Inout_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys,
    _In_ const HashType &Hash,
    _Inout_ ULONG &NextEdge
    )
{
    using PairType = typename Traits::Pair;
    auto *Pairs = Graph->*Traits::Pairs;
    auto *Vertices = Add ? GraphVertexArray<Traits, UsePacked>(Graph) : nullptr;
    GRAPH_SEEDS Seeds = Graph->GraphSeeds;
    ULONG Edge = NextEdge;

    for (; Edge < NumberOfKeys; ++Edge) {
        const auto Pair = Hash.template Pair<PairType>(Keys[Edge], Seeds);

        if constexpr (!HashType::DisjointBanks) {
            if (Pair.Vertex1 == Pair.Vertex2) {
                NextEdge = Edge;
                return PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
            }
        }

        if constexpr (UsePacked) {
            if (!GraphTryAddPackedEdge(Vertices,
                                       Edge,
                                       Pair.Vertex1,
                                       Pair.Vertex2)) {
                GraphPromotePackedVertices3(Graph);
                break;
            }
        } else if constexpr (Add) {
            GraphAddWideEdge<Traits>(Vertices,
                                     (typename Traits::Edge)Edge,
                                     Pair.Vertex1,
                                     Pair.Vertex2);
        }

        //
        // Store the fields separately so the compiler can vectorize the
        // FastRange hash-only loop without repacking a union.
        //

        Pairs[Edge].Vertex1 = Pair.Vertex1;
        Pairs[Edge].Vertex2 = Pair.Vertex2;
    }

    NextEdge = Edge;
    return S_OK;
}

template<typename Traits, bool Add>
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphHashKeysImpl(
    _Inout_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys
    )
{
    ULONG Edge = 0;
    HRESULT Result;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    START_GRAPH_COUNTER();

    auto Run = [&](auto Hash) {
        if constexpr (Add && Traits::SupportsPacked) {
            if (GraphUsesPackedVertices<Traits>(Graph)) {
                HRESULT Status = GraphAddKeysScalarLoop<Traits, true, true>(
                    Graph, NumberOfKeys, Keys, Hash, Edge);
                if (FAILED(Status) || Edge == NumberOfKeys) {
                    return Status;
                }
            }
        }
        return GraphAddKeysScalarLoop<Traits, Add, false>(
            Graph, NumberOfKeys, Keys, Hash, Edge);
    };
    Result = GraphDispatchHash<typename Traits::Pair>(Graph->Context->Table,
                                                       Run);

#ifdef PH_WINDOWS
    KEY Key = NumberOfKeys == 0 ? 0 : Keys[FAILED(Result) ? Edge : Edge - 1];
#endif

    if constexpr (Add) {
        GraphFinishAddKeys<Traits>(Graph, Result, Edge);
        STOP_GRAPH_COUNTER(AddKeys);
        EVENT_WRITE_GRAPH(AddKeys);
        return Result;
    } else {
        STOP_GRAPH_COUNTER(HashKeys);
        EVENT_WRITE_GRAPH(HashKeys);
        return GraphPostHashKeys(Result, Graph);
    }
}

template<typename Traits>
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
GraphHashKeysThenAddImpl(
    _Inout_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys
    )
{
    HRESULT Result;
    ULONG Edge = 0;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    Result = Graph->Vtbl->HashKeys(Graph, NumberOfKeys, Keys);
    if (FAILED(Result)) {
        return Result;
    }

    const auto *Pairs = Graph->*Traits::Pairs;
    Graph->Flags.Vertices3Dirty = TRUE;

    START_GRAPH_COUNTER();

    if (GraphUsesPackedVertices<Traits>(Graph)) {
        PULONG Vertices = Graph->PackedVertices3;

        for (; Edge < NumberOfKeys; ++Edge) {
            const auto Pair = Pairs[Edge];

            if (!GraphTryAddPackedEdge(Vertices,
                                       Edge,
                                       Pair.Vertex1,
                                       Pair.Vertex2)) {
                GraphPromotePackedVertices3(Graph);
                break;
            }
        }
    }

    if (Edge < NumberOfKeys) {
        auto *Vertices = Graph->*Traits::Vertices;

        for (; Edge < NumberOfKeys; ++Edge) {
            const auto Pair = Pairs[Edge];

            GraphAddWideEdge<Traits>(Vertices,
                                     (typename Traits::Edge)Edge,
                                     Pair.Vertex1,
                                     Pair.Vertex2);
        }
    }

    STOP_GRAPH_COUNTER(AddHashedKeys);
    EVENT_WRITE_GRAPH_ADD_HASHED_KEYS();

    return S_OK;
}

template<bool UsePacked, typename StateType>
FORCEINLINE
bool
GraphIsLeaf(
    _In_ StateType State
    )
{
    if constexpr (UsePacked) {
        return (State >> 24) == 1u;
    } else {
        return State.Degree == 1u;
    }
}

//
// Follow each degree-one chain without rescanning or reloading the
// neighbor's state.  The reverse order and the peeled vertex share a slot.
//

template<typename Traits, bool UsePacked, bool TrackParity>
ULONG
GraphPeel(
    _Inout_ PGRAPH Graph,
    _Inout_ ULONG &Parity,
    _In_reads_(Graph->NumberOfKeys) const typename Traits::Pair *Pairs
    )
{
    using Vertex = typename Traits::Vertex;
    using EdgeType = typename Traits::Edge;
    auto *Peeled = Graph->*Traits::Peeled;
    auto *Order = Graph->*Traits::Order;
    ULONG OrderIndex = Graph->NumberOfKeys;
    ULONG NumberOfVertices = Graph->NumberOfVertices;
    ULONG StartVertex;
    auto *Vertices = GraphVertexArray<Traits, UsePacked>(Graph);

    if (PH_UNLIKELY(!Vertices || !Order || !Pairs || (UsePacked && !Peeled))) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    for (StartVertex = 0; StartVertex < NumberOfVertices; ++StartVertex) {
        Vertex Current = (Vertex)StartVertex;
        auto State = Vertices[Current];

        for (;;) {
            EdgeType Edge;
            Vertex Neighbor;

            if (!GraphIsLeaf<UsePacked>(State)) {
                break;
            }
            if constexpr (UsePacked) {
                Edge = State & PH_PACKED_EDGE_MASK;
            } else {
                Edge = State.Edges;
            }

            Vertices[Current] = {};
            if constexpr (TrackParity) {
                Parity ^= Edge;
            }
            --OrderIndex;
            Order[OrderIndex] = (typename Traits::OrderType)Edge;
            if (UsePacked || Peeled != nullptr) {
                Peeled[OrderIndex] = Current;
            }

            const auto Pair = Pairs[Edge];
            Neighbor = (Vertex)(Pair.Vertex1 ^ Pair.Vertex2 ^ Current);
            State = Vertices[Neighbor];
            if constexpr (UsePacked) {
                State = (State ^ Edge) - PH_PACKED_DEGREE_ONE;
            } else {
                State.Edges ^= Edge;
                --State.Degree;
            }
            Vertices[Neighbor] = State;
            Current = Neighbor;
        }
    }

    return OrderIndex;
}

//
// Each residual vertex must belong to a simple degree-two cycle. Follow
// the other incident edge by XOR, saving vertices and affine offsets in
// the unused prefix of the two peel arrays. Temporarily clear only the
// degree so a failed walk can restore the entire residual.
//

template<bool UsePacked>
NOINLINE
bool
GraphSolveCycles(
    _Inout_ PGRAPH Graph,
    _In_ ULONG Remaining
    )
{
    auto *Vertices = GraphVertexArray<GRAPH_TRAITS_32, UsePacked>(Graph);
    const auto *Pairs = Graph->VertexPairs;
    const ULONG Mask = Graph->Context->Table->IndexMask;
    PVERTEX Cycle = Graph->PeeledVertices;
    PLONG Values = Graph->Order;
    ULONG Count = 0;
    ULONG Index;
    EDGE Start;

    auto Degree = [Vertices](_In_ VERTEX Vertex) {
        if constexpr (UsePacked) {
            return Vertices[Vertex] >> 24;
        } else {
            return Vertices[Vertex].Degree;
        }
    };

    for (Start = 0; Start < Graph->NumberOfKeys; ++Start) {
        VERTEX Root = Pairs[Start].Vertex1;
        VERTEX Current = Root;
        EDGE Edge = Start;
        ULONG Base = Count;
        ULONG Offset = 0;

        //
        // A peeled edge has at least one endpoint of degree zero.
        // Completed cycles also have zero degrees until cleanup.
        //

        if (!Degree(Root) || !Degree(Pairs[Start].Vertex2)) {
            continue;
        }

        do {
            EDGE Incident;
            VERTEX_PAIR Pair;

            if (Count == Remaining || Degree(Current) != 2) {
                goto Reject;
            }

            if constexpr (UsePacked) {
                Incident = Vertices[Current] & PH_PACKED_EDGE_MASK;
                Vertices[Current] = Incident;
            } else {
                Incident = Vertices[Current].Edges;
                Vertices[Current].Degree = 0;
            }

            Cycle[Count] = Current;
            Values[Count++] = (LONG)Offset;

            //
            // Start is the incoming edge at the root. The final step
            // must return along that same edge, including label zero.
            //

            Edge ^= Incident;
            if (!Incident || Edge >= Graph->NumberOfKeys) {
                goto Reject;
            }
            Pair = Pairs[Edge];
            if (Pair.Vertex1 == Pair.Vertex2 ||
                (Pair.Vertex1 != Current && Pair.Vertex2 != Current)) {
                goto Reject;
            }
            Offset = (Edge - Offset) & Mask;
            Current ^= Pair.Vertex1 ^ Pair.Vertex2;
        } while (Current != Root);

        if (Edge != Start) {
            goto Reject;
        }

        //
        // Each step sends X to Edge - X modulo Mask + 1. An even
        // cycle needs zero offset. An odd cycle needs 2X = Offset.
        // Use the smaller root and alternate its sign along the walk.
        //

        if ((Count - Base) & 1u) {
            ULONG X = Offset >> 1;

            if (Offset & 1u) {
                goto Reject;
            }
            for (Index = Base; Index < Count; ++Index) {
                Values[Index] = (LONG)(((ULONG)Values[Index] + X) & Mask);
                X = 0u - X;
            }
        } else if (Offset) {
            goto Reject;
        }

        if (Count == Remaining) {
            for (Index = 0; Index < Count; ++Index) {
                Vertices[Cycle[Index]] = {};
            }
            Graph->Flags.Vertices3Dirty = FALSE;
            return true;
        }
    }

Reject:

    for (Index = 0; Index < Count; ++Index) {
        if constexpr (UsePacked) {
            Vertices[Cycle[Index]] |= 2u << 24;
        } else {
            Vertices[Cycle[Index]].Degree = 2;
        }
    }
    return false;
}

template<typename Traits, bool Rescue = false>
HRESULT
GraphIsAcyclicImpl(
    _Inout_ PGRAPH Graph
    )
{
    ULONG OrderIndex;
    ULONG Parity = Graph->NumberOfKeys >> 1;
    bool Solved;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    ASSERT(Graph->Flags.Shrinking == FALSE);
    ASSERT(Graph->DeletedEdgeCount == 0);
    Graph->Flags.Shrinking = TRUE;

    START_GRAPH_COUNTER();

    if constexpr (Traits::SupportsPacked) {
        OrderIndex = GraphUsesPackedVertices<Traits>(Graph) ?
            GraphPeel<Traits, true, Rescue>(
                Graph, Parity, Graph->VertexPairs) :
            GraphPeel<Traits, false, Rescue>(
                Graph, Parity, Graph->VertexPairs);
    } else {
        OrderIndex = GraphPeel<Traits, false, false>(
            Graph, Parity, Graph->Vertex16Pairs);
    }

    Graph->*Traits::OrderIndex = (typename Traits::OrderType)OrderIndex;
    Graph->DeletedEdgeCount = Graph->NumberOfKeys - OrderIndex;

    Solved = (OrderIndex == 0);
    if (Solved) {
        Graph->Flags.IsAcyclic = TRUE;
        Graph->Flags.Vertices3Dirty = FALSE;
    } else if constexpr (Rescue) {

        //
        // Labels 0..N-1 contain N/2 odd numbers. Removing the peeled
        // labels leaves an even sum on a solvable degree-two core,
        // since every assigned value occurs twice. Two distinct
        // parallel edges cannot have the same sum modulo IndexMask+1.
        //

        if (OrderIndex >= 3 && !(Parity & 1u)) {
            Solved = GraphUsesPackedVertices<Traits>(Graph) ?
                GraphSolveCycles<true>(Graph, OrderIndex) :
                GraphSolveCycles<false>(Graph, OrderIndex);
        }
    }

    if (!Solved) {
        GraphRecordHighestDeletedEdges(Graph, Graph->DeletedEdgeCount);
    }

    STOP_GRAPH_COUNTER(IsAcyclic);
    EVENT_WRITE_GRAPH_IS_ACYCLIC();

    return Solved ? S_OK : PH_E_GRAPH_CYCLIC_FAILURE;
}

//
// The recorded degree-one leaf is unassigned when we visit its edge in
// reverse peeling order.  Older graphs without that record use the bitmap.
//

template<typename Traits, bool HasPeeledVertices, bool Rescue = false,
         bool WithOutputs = false>
VOID
GraphAssignLoop(
    _Inout_ PGRAPH Graph,
    _In_opt_ PPH_CHM_OUTPUTS32 Outputs = nullptr
    )
{
    using Vertex = typename Traits::Vertex;
    using EdgeType = typename Traits::Edge;
    const auto *Pairs = Graph->*Traits::Pairs;
    const auto *Peeled = Graph->*Traits::Peeled;
    const auto *Order = Graph->*Traits::Order;
    auto *Assigned = Graph->*Traits::Assigned;
    ULONG IndexMask = Graph->Context->Table->IndexMask;
    ULONG NumberOfKeys = Graph->NumberOfKeys;
    ULONG Index;

    if constexpr (WithOutputs) {
        if (PH_UNLIKELY(!Outputs)) {
            PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
        }
    }

    Index = 0;
    if constexpr (Rescue) {
        ULONG Remaining = (ULONG)Graph->OrderIndex;

        for (; Index < Remaining; ++Index) {
            Assigned[Peeled[Index]] = (ULONG)Order[Index];
        }
    }

    for (; Index < NumberOfKeys; ++Index) {
        EdgeType Edge = (EdgeType)Order[Index];
        const auto Pair = Pairs[Edge];
        Vertex Leaf;
        Vertex Neighbor;

        if constexpr (HasPeeledVertices) {
            Leaf = Peeled[Index];
            Neighbor = (Vertex)(Pair.Vertex1 ^ Pair.Vertex2 ^ Leaf);
        } else if (!TestGraphBit(VisitedVerticesBitmap, Pair.Vertex1)) {
            Leaf = Pair.Vertex1;
            Neighbor = Pair.Vertex2;
        } else {
            Leaf = Pair.Vertex2;
            Neighbor = Pair.Vertex1;
        }

        Assigned[Leaf] = (Vertex)(((ULONG)Edge - Assigned[Neighbor]) &
                                  IndexMask);

        if constexpr (WithOutputs) {
            Outputs->Labels[Leaf] = Outputs->Values[Edge] -
                                    Outputs->Labels[Neighbor];
        }

        if constexpr (!HasPeeledVertices) {
            SetGraphBit(VisitedVerticesBitmap, Leaf);
            SetGraphBit(VisitedVerticesBitmap, Neighbor);
        }
    }
}

template<typename Traits, bool Rescue = false>
HRESULT
GraphAssignImpl(
    _Inout_ PGRAPH Graph
    )
{
    auto *Assigned = Graph->*Traits::Assigned;
#ifdef PH_WINDOWS
    PRTL Rtl = Graph->Context->Rtl;
#endif

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    PPH_CHM_OUTPUTS32 Outputs = nullptr;

    ASSERT(Graph->Flags.IsAcyclic || (Rescue && Graph->OrderIndex > 0));
    if (!Assigned) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    ZeroMemory(Assigned, Graph->Info->AssignedSizeInBytes);

    EVENT_WRITE_GRAPH_ASSIGN_START();
    START_GRAPH_COUNTER();

    //
    // Choose the loop once per solved graph. Ordinary rank assignment
    // has no extra per-edge check or output traffic.
    //

    if (!Rescue && Graph->Context->Table->State.UsingFastRange) {
        Outputs = PhPrepareChmOutputs32(Graph->Context->Table,
                                         Graph->NumberOfVertices);
    }
    if constexpr (Rescue) {
        GraphAssignLoop<Traits, true, true>(Graph);
    } else if (PH_UNLIKELY(Outputs != nullptr)) {
        if (Graph->*Traits::Peeled != nullptr) {
            GraphAssignLoop<Traits, true, false, true>(Graph, Outputs);
        } else {
            GraphAssignLoop<Traits, false, false, true>(Graph, Outputs);
        }
    } else if (Graph->*Traits::Peeled != nullptr) {
        GraphAssignLoop<Traits, true>(Graph);
    } else {
        GraphAssignLoop<Traits, false>(Graph);
    }

    STOP_GRAPH_COUNTER(Assign);
    EVENT_WRITE_GRAPH_ASSIGN_STOP();
    EVENT_WRITE_GRAPH_ASSIGN_RESULT();

    return S_OK;
}

}

EXTERN_C_BEGIN

GRAPH_ADD_EDGE GraphAddEdge3;

_Use_decl_annotations_
VOID
NTAPI
GraphAddEdge3(
    PGRAPH Graph,
    EDGE Edge,
    VERTEX Vertex1Index,
    VERTEX Vertex2Index
    )
{
    GraphAddEdgeImpl<GRAPH_TRAITS_32>(Graph, Edge, Vertex1Index, Vertex2Index);
}

GRAPH_ADD_KEYS GraphAddKeys3;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphAddKeys3(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    return GraphHashKeysImpl<GRAPH_TRAITS_32, true>(Graph, NumberOfKeys, Keys);
}

GRAPH_ADD_KEYS GraphAddKeys16;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphAddKeys16(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    return GraphHashKeysImpl<GRAPH_TRAITS_16, true>(Graph, NumberOfKeys, Keys);
}

GRAPH_HASH_KEYS GraphHashKeys;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphHashKeys(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    ASSERT(!IsUsingAssigned16(Graph));
    return GraphHashKeysImpl<GRAPH_TRAITS_32, false>(Graph, NumberOfKeys, Keys);
}

GRAPH_HASH_KEYS GraphHashKeys16;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphHashKeys16(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    return GraphHashKeysImpl<GRAPH_TRAITS_16, false>(Graph, NumberOfKeys, Keys);
}

GRAPH_ADD_KEYS GraphHashKeysThenAdd3;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphHashKeysThenAdd3(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    return GraphHashKeysThenAddImpl<GRAPH_TRAITS_32>(Graph, NumberOfKeys, Keys);
}

GRAPH_ADD_KEYS GraphHashKeysThenAdd16;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphHashKeysThenAdd16(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    return GraphHashKeysThenAddImpl<GRAPH_TRAITS_16>(Graph, NumberOfKeys, Keys);
}

GRAPH_IS_ACYCLIC GraphIsAcyclic3;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphIsAcyclic3(
    PGRAPH Graph
    )
{
    return GraphIsAcyclicImpl<GRAPH_TRAITS_32>(Graph);
}

GRAPH_IS_ACYCLIC GraphPeelWithCycles3;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphPeelWithCycles3(
    PGRAPH Graph
    )
{
    return GraphIsAcyclicImpl<GRAPH_TRAITS_32, true>(Graph);
}

GRAPH_IS_ACYCLIC GraphIsAcyclic16;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphIsAcyclic16(
    PGRAPH Graph
    )
{
    return GraphIsAcyclicImpl<GRAPH_TRAITS_16>(Graph);
}

GRAPH_ASSIGN GraphAssign3;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphAssign3(
    PGRAPH Graph
    )
{
    return GraphAssignImpl<GRAPH_TRAITS_32>(Graph);
}

GRAPH_ASSIGN GraphAssignWithCycles3;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphAssignWithCycles3(
    PGRAPH Graph
    )
{
    return GraphAssignImpl<GRAPH_TRAITS_32, true>(Graph);
}

GRAPH_ASSIGN GraphAssign16;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
GraphAssign16(
    PGRAPH Graph
    )
{
    return GraphAssignImpl<GRAPH_TRAITS_16>(Graph);
}

EXTERN_C_END

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

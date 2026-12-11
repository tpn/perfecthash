/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    GraphImpl3.c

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

#include "stdafx.h"
#include "GraphImpl3.h"
#include "PerfectHashEventsPrivate.h"

#define PH_PACKED_DEGREE_ONE      0x01000000u
#define PH_PACKED_DEGREE_MAX_MASK 0xFF000000u
#define PH_PACKED_EDGE_MASK       0x00FFFFFFu

#if defined(__GNUC__) || defined(__clang__)
#define PH_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define PH_UNLIKELY(x) (x)
#endif

FORCEINLINE
VOID
GraphRecordHighestDeletedEdges(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfEdgesDeleted
    )
{
    ULONG HighestDeletedEdges;
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Info->Context;

    if (NumberOfEdgesDeleted > Context->HighestDeletedEdgesCount) {
        while (TRUE) {
            HighestDeletedEdges = Context->HighestDeletedEdgesCount;
            if (NumberOfEdgesDeleted <= HighestDeletedEdges) {
                break;
            }
            InterlockedCompareExchange(
                (PLONG)&Context->HighestDeletedEdgesCount,
                (LONG)NumberOfEdgesDeleted,
                (LONG)HighestDeletedEdges
            );
        }
    }
}

FORCEINLINE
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

GRAPH_ADD_EDGE GraphAddEdge3;

_Use_decl_annotations_
VOID
GraphAddEdge3(
    PGRAPH Graph,
    EDGE Edge,
    VERTEX Vertex1Index,
    VERTEX Vertex2Index
    )
{
    if (Graph->Flags.UsingPackedVertices3 != FALSE &&
        Graph->Flags.AttemptPromotedVertices3 == FALSE) {
        PULONG PackedVertices = Graph->PackedVertices3;
        ULONG P1 = PackedVertices[Vertex1Index];
        ULONG P2 = PackedVertices[Vertex2Index];
        if (PH_UNLIKELY(P1 >= PH_PACKED_DEGREE_MAX_MASK ||
                        P2 >= PH_PACKED_DEGREE_MAX_MASK)) {
            GraphPromotePackedVertices3(Graph);
        } else {
            PackedVertices[Vertex1Index] = (P1 ^ Edge) + PH_PACKED_DEGREE_ONE;
            PackedVertices[Vertex2Index] = (P2 ^ Edge) + PH_PACKED_DEGREE_ONE;
            return;
        }
    }

    {
        PVERTEX3 Vertex1 = &Graph->Vertices3[Vertex1Index];
        PVERTEX3 Vertex2 = &Graph->Vertices3[Vertex2Index];

        Vertex1->Edges ^= Edge;
        ++Vertex1->Degree;

        Vertex2->Edges ^= Edge;
        ++Vertex2->Degree;
    }
}

GRAPH_ADD_EDGE16 GraphAddEdge16;

_Use_decl_annotations_
VOID
GraphAddEdge16(
    PGRAPH Graph,
    EDGE16 Edge,
    VERTEX16 Vertex1Index,
    VERTEX16 Vertex2Index
    )
{
    PVERTEX163 Vertex1;
    PVERTEX163 Vertex2;

    Vertex1 = &Graph->Vertices163[Vertex1Index];
    Vertex1->Edges ^= Edge;
    ++Vertex1->Degree;

    Vertex2 = &Graph->Vertices163[Vertex2Index];
    Vertex2->Edges ^= Edge;
    ++Vertex2->Degree;
}

GRAPH_ADD_KEYS GraphAddKeys3;

_Use_decl_annotations_
HRESULT
GraphAddKeys3(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    KEY Key = 0;
    EDGE Edge;
    PEDGE Edges;
    ULONG Mask;
    HRESULT Result;
    ULARGE_INTEGER Hash;
    PULONGLONG VertexPairs;
    PPERFECT_HASH_TABLE Table;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    Table = Graph->Context->Table;
    Mask = Table->HashMask;
    Edges = (PEDGE)Keys;

    Result = S_OK;
    VertexPairs = (PULONGLONG)Graph->VertexPairs;

    START_GRAPH_COUNTER();

    Edge = 0;

    if (Graph->Flags.UsingPackedVertices3 != FALSE &&
        Graph->Flags.AttemptPromotedVertices3 == FALSE) {
        PULONG PackedVertices = Graph->PackedVertices3;

        for (; Edge < NumberOfKeys; Edge++) {
            ULONG P1;
            ULONG P2;

            Key = *Edges++;
            Hash.QuadPart = PhChm01HashPair32(Table,
                                              Key,
                                              &Graph->FirstSeed,
                                              Mask);

            if (Hash.HighPart == Hash.LowPart) {
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                break;
            }

            P1 = PackedVertices[Hash.LowPart];
            P2 = PackedVertices[Hash.HighPart];
            if (PH_UNLIKELY(P1 >= PH_PACKED_DEGREE_MAX_MASK ||
                            P2 >= PH_PACKED_DEGREE_MAX_MASK)) {
                PVERTEX3 Vertices3;
                PVERTEX3 V1;
                PVERTEX3 V2;

                GraphPromotePackedVertices3(Graph);
                Vertices3 = Graph->Vertices3;
                VertexPairs[Edge] = Hash.QuadPart;
                V1 = &Vertices3[Hash.LowPart];
                V1->Edges ^= Edge;
                ++V1->Degree;
                V2 = &Vertices3[Hash.HighPart];
                V2->Edges ^= Edge;
                ++V2->Degree;
                ++Edge;
                break;
            }

            VertexPairs[Edge] = Hash.QuadPart;
            PackedVertices[Hash.LowPart] = (P1 ^ Edge) + PH_PACKED_DEGREE_ONE;
            PackedVertices[Hash.HighPart] = (P2 ^ Edge) + PH_PACKED_DEGREE_ONE;
        }

        if (Graph->Flags.AttemptPromotedVertices3 == FALSE) {
            if (FAILED(Result)) {
                if (Edge == 0) {
                    // Vertices3 was never modified.
                } else if (Edge <= (Graph->NumberOfVertices >> 4)) {
                    ULONG CleanIndex;
                    PVERTEX_PAIR Pairs = Graph->VertexPairs;
                    for (CleanIndex = 0; CleanIndex < Edge; CleanIndex++) {
                        PackedVertices[Pairs[CleanIndex].Vertex1] = 0;
                        PackedVertices[Pairs[CleanIndex].Vertex2] = 0;
                    }
                } else {
                    Graph->Flags.Vertices3Dirty = TRUE;
                }
            } else {
                Graph->Flags.Vertices3Dirty = TRUE;
            }
        }
    }

    if (SUCCEEDED(Result) && Edge < NumberOfKeys) {
        PVERTEX3 Vertices3 = Graph->Vertices3;

        for (; Edge < NumberOfKeys; Edge++) {
            PVERTEX3 V1;
            PVERTEX3 V2;

            Key = *Edges++;
            Hash.QuadPart = PhChm01HashPair32(Table,
                                              Key,
                                              &Graph->FirstSeed,
                                              Mask);

            if (Hash.HighPart == Hash.LowPart) {
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                break;
            }

            VertexPairs[Edge] = Hash.QuadPart;

            V1 = &Vertices3[Hash.LowPart];
            V1->Edges ^= Edge;
            ++V1->Degree;

            V2 = &Vertices3[Hash.HighPart];
            V2->Edges ^= Edge;
            ++V2->Degree;
        }

        if (FAILED(Result)) {
            if (Edge == 0) {
                // Vertices3 was never modified.
            } else if (Graph->Flags.AttemptPromotedVertices3 == FALSE &&
                       Edge <= (Graph->NumberOfVertices >> 4)) {
                ULONG CleanIndex;
                PVERTEX_PAIR Pairs = Graph->VertexPairs;
                for (CleanIndex = 0; CleanIndex < Edge; CleanIndex++) {
                    Vertices3[Pairs[CleanIndex].Vertex1].Combined.AsULongLong = 0;
                    Vertices3[Pairs[CleanIndex].Vertex2].Combined.AsULongLong = 0;
                }
            } else {
                Graph->Flags.Vertices3Dirty = TRUE;
            }
        } else {
            Graph->Flags.Vertices3Dirty = TRUE;
        }
    } else if (Graph->Flags.AttemptPromotedVertices3 != FALSE) {
        Graph->Flags.Vertices3Dirty = TRUE;
    }

    STOP_GRAPH_COUNTER(AddKeys);

    EVENT_WRITE_GRAPH(AddKeys);

    return Result;
}

GRAPH_ADD_KEYS GraphAddKeys16;

_Use_decl_annotations_
HRESULT
GraphAddKeys16(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    KEY Key = 0;
    ULONG Edge;
    PEDGE Edges;
    USHORT Mask;
    HRESULT Result;
    ULONG_INTEGER Hash;
    PULONG VertexPairs;
    PVERTEX163 Vertices163;
    PPERFECT_HASH_TABLE Table;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    Table = Graph->Context->Table;
    Mask = (USHORT)Table->HashMask;
    Edges = (PEDGE)Keys;

    Result = S_OK;
    VertexPairs = (PULONG)Graph->Vertex16Pairs;
    Vertices163 = Graph->Vertices163;

    START_GRAPH_COUNTER();

    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        PVERTEX163 V1;
        PVERTEX163 V2;

        Key = *Edges++;
        Hash.LongPart = PhChm01HashPair16(Table,
                                          Key,
                                          &Graph->FirstSeed,
                                          Mask);

        if (Hash.HighPart == Hash.LowPart) {
            Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
            break;
        }

        VertexPairs[Edge] = Hash.LongPart;

        V1 = &Vertices163[Hash.LowPart];
        V1->Edges ^= (EDGE16)Edge;
        ++V1->Degree;

        V2 = &Vertices163[Hash.HighPart];
        V2->Edges ^= (EDGE16)Edge;
        ++V2->Degree;
    }

    if (FAILED(Result)) {
        if (Edge == 0) {
            // Vertices163 was never modified.
        } else if (Edge <= (Graph->NumberOfVertices >> 4)) {
            ULONG CleanIndex;
            PVERTEX16_PAIR Pairs = Graph->Vertex16Pairs;
            for (CleanIndex = 0; CleanIndex < Edge; CleanIndex++) {
                Vertices163[Pairs[CleanIndex].Vertex1].Combined.AsULong = 0;
                Vertices163[Pairs[CleanIndex].Vertex2].Combined.AsULong = 0;
            }
        } else {
            Graph->Flags.Vertices3Dirty = TRUE;
        }
    } else {
        Graph->Flags.Vertices3Dirty = TRUE;
    }

    STOP_GRAPH_COUNTER(AddKeys);

    EVENT_WRITE_GRAPH(AddKeys);

    return Result;
}

GRAPH_ADD_KEYS GraphHashKeysThenAdd3;

_Use_decl_annotations_
HRESULT
GraphHashKeysThenAdd3(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    EDGE Edge;
    HRESULT Result;
    VERTEX_PAIR VertexPair;
    const VERTEX_PAIR *VertexPairs;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    Result = Graph->Vtbl->HashKeys(Graph, NumberOfKeys, Keys);
    if (FAILED(Result)) {
        return Result;
    }

    VertexPairs = Graph->VertexPairs;
    Graph->Flags.Vertices3Dirty = TRUE;

    START_GRAPH_COUNTER();

    Edge = 0;

    if (Graph->Flags.UsingPackedVertices3 != FALSE &&
        Graph->Flags.AttemptPromotedVertices3 == FALSE) {
        PULONG PackedVertices = Graph->PackedVertices3;

        for (; Edge < NumberOfKeys; Edge++) {
            ULONG P1;
            ULONG P2;

            VertexPair = VertexPairs[Edge];
            P1 = PackedVertices[VertexPair.Vertex1];
            P2 = PackedVertices[VertexPair.Vertex2];
            if (PH_UNLIKELY(P1 >= PH_PACKED_DEGREE_MAX_MASK ||
                            P2 >= PH_PACKED_DEGREE_MAX_MASK)) {
                GraphPromotePackedVertices3(Graph);
                break;
            }
            PackedVertices[VertexPair.Vertex1] =
                (P1 ^ Edge) + PH_PACKED_DEGREE_ONE;
            PackedVertices[VertexPair.Vertex2] =
                (P2 ^ Edge) + PH_PACKED_DEGREE_ONE;
        }
    }

    if (Edge < NumberOfKeys) {
        PVERTEX3 Vertices3 = Graph->Vertices3;

        for (; Edge < NumberOfKeys; Edge++) {
            PVERTEX3 V1;
            PVERTEX3 V2;

            VertexPair = VertexPairs[Edge];
            V1 = &Vertices3[VertexPair.Vertex1];
            V1->Edges ^= Edge;
            ++V1->Degree;

            V2 = &Vertices3[VertexPair.Vertex2];
            V2->Edges ^= Edge;
            ++V2->Degree;
        }
    }

    STOP_GRAPH_COUNTER(AddHashedKeys);

    EVENT_WRITE_GRAPH_ADD_HASHED_KEYS();

    return S_OK;
}

GRAPH_HASH_KEYS GraphHashKeys16;

_Use_decl_annotations_
HRESULT
GraphHashKeys16(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    KEY Key = 0;
    EDGE Edge;
    USHORT Mask;
    PEDGE Edges;
    HRESULT Result;
    VERTEX16_PAIR Hash;
    PULONG VertexPairs;
    PPERFECT_HASH_TABLE Table;

    DECL_GRAPH_COUNTER_LOCAL_VARS();
    C_ASSERT(sizeof(*VertexPairs) == sizeof(*Graph->Vertex16Pairs));

    Result = S_OK;
    Table = Graph->Context->Table;
    Mask = (USHORT)Table->HashMask;
    Edges = (PEDGE)Keys;

    VertexPairs = (PULONG)Graph->Vertex16Pairs;

    START_GRAPH_COUNTER();

    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        Key = *Edges++;

        Hash.AsULong = PhChm01HashPair16(Table,
                                         Key,
                                         &Graph->FirstSeed,
                                         Mask);

        if (Hash.Vertex1 == Hash.Vertex2) {
            Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
            break;
        }

        *VertexPairs++ = Hash.AsULong;
    }

    STOP_GRAPH_COUNTER(HashKeys);

    EVENT_WRITE_GRAPH(HashKeys);

    Result = GraphPostHashKeys(Result, Graph);

    return Result;
}

GRAPH_ADD_KEYS GraphHashKeysThenAdd16;

_Use_decl_annotations_
HRESULT
GraphHashKeysThenAdd16(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    ULONG Edge;
    HRESULT Result;
    VERTEX16_PAIR VertexPair;
    const VERTEX16_PAIR *VertexPairs;
    PVERTEX163 Vertices163;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    Result = Graph->Vtbl->HashKeys(Graph, NumberOfKeys, Keys);
    if (FAILED(Result)) {
        return Result;
    }

    VertexPairs = Graph->Vertex16Pairs;
    Vertices163 = Graph->Vertices163;
    Graph->Flags.Vertices3Dirty = TRUE;

    START_GRAPH_COUNTER();

    for (Edge = 0; Edge < NumberOfKeys; Edge++) {
        PVERTEX163 V1;
        PVERTEX163 V2;

        VertexPair = VertexPairs[Edge];
        V1 = &Vertices163[VertexPair.Vertex1];
        V1->Edges ^= (EDGE16)Edge;
        ++V1->Degree;

        V2 = &Vertices163[VertexPair.Vertex2];
        V2->Edges ^= (EDGE16)Edge;
        ++V2->Degree;
    }

    STOP_GRAPH_COUNTER(AddHashedKeys);

    EVENT_WRITE_GRAPH_ADD_HASHED_KEYS();

    return S_OK;
}

GRAPH_IS_ACYCLIC GraphIsAcyclic3;

_Use_decl_annotations_
HRESULT
GraphIsAcyclic3(
    PGRAPH Graph
    )
/*++

Routine Description:

    Single-pass register-carried chain-following O(V + E) degree-1 peeling.
    Records both the peeled edge Order[OrderIndex] and the degree-1 leaf
    vertex PeeledVertices[OrderIndex] so GraphAssign3 runs branchlessly
    without VisitedVerticesBitmap.

--*/
{
    VERTEX StartVertex;
    ULONG NumberOfKeys;
    ULONG NumberOfVertices;
    ULONG DeletedEdgeCount;
    LONG OrderIndex;
    PLONG Order;
    PVERTEX PeeledVertices;
    const EDGE3 *Edges3;
    BOOLEAN IsAcyclic;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    NumberOfKeys = Graph->NumberOfKeys;
    NumberOfVertices = Graph->NumberOfVertices;
    DeletedEdgeCount = 0;
    OrderIndex = (LONG)NumberOfKeys;
    Order = Graph->Order;
    PeeledVertices = Graph->PeeledVertices;
    Edges3 = Graph->Edges3;

    ASSERT(Graph->Flags.Shrinking == FALSE);
    ASSERT(Graph->DeletedEdgeCount == 0);

    Graph->Flags.Shrinking = TRUE;

    START_GRAPH_COUNTER();

    if (Graph->Flags.UsingPackedVertices3 != FALSE &&
        Graph->Flags.AttemptPromotedVertices3 == FALSE) {
        PULONG PackedVertices = Graph->PackedVertices3;

        for (StartVertex = 0; StartVertex < NumberOfVertices; StartVertex++) {
            ULONG Packed = PackedVertices[StartVertex];
            VERTEX Current = StartVertex;

            while ((Packed >> 24) == 1u) {
                EDGE Edge = Packed & PH_PACKED_EDGE_MASK;
                EDGE3 EdgePair;
                VERTEX Neighbor;
                ULONG NeighborPacked;

                PackedVertices[Current] = 0;
                --OrderIndex;
                Order[OrderIndex] = (LONG)Edge;
                PeeledVertices[OrderIndex] = Current;
                ++DeletedEdgeCount;

                EdgePair = Edges3[Edge];
                Neighbor = EdgePair.Vertex1 ^ EdgePair.Vertex2 ^ Current;
                NeighborPacked =
                    (PackedVertices[Neighbor] ^ Edge) - PH_PACKED_DEGREE_ONE;
                PackedVertices[Neighbor] = NeighborPacked;

                Current = Neighbor;
                Packed = NeighborPacked;
            }
        }
    } else {
        PVERTEX3 Vertices3 = Graph->Vertices3;

        for (StartVertex = 0; StartVertex < NumberOfVertices; StartVertex++) {
            VERTEX Current = StartVertex;
            DEGREE CurrentDegree = Vertices3[Current].Degree;

            while (CurrentDegree == 1u) {
                EDGE Edge = Vertices3[Current].Edges;
                EDGE3 EdgePair;
                VERTEX Neighbor;
                PVERTEX3 NeighborPtr;

                Vertices3[Current].Combined.AsULongLong = 0;
                --OrderIndex;
                Order[OrderIndex] = (LONG)Edge;
                if (PeeledVertices != NULL) {
                    PeeledVertices[OrderIndex] = Current;
                }
                ++DeletedEdgeCount;

                EdgePair = Edges3[Edge];
                Neighbor = EdgePair.Vertex1 ^ EdgePair.Vertex2 ^ Current;
                NeighborPtr = &Vertices3[Neighbor];
                NeighborPtr->Edges ^= Edge;
                CurrentDegree = --NeighborPtr->Degree;
                Current = Neighbor;
            }
        }
    }

    Graph->DeletedEdgeCount = DeletedEdgeCount;
    Graph->OrderIndex = OrderIndex;

    IsAcyclic = (DeletedEdgeCount == NumberOfKeys);
    if (IsAcyclic) {
        ASSERT(OrderIndex == 0);
        Graph->Flags.IsAcyclic = TRUE;
        // Every single vertex in an acyclic graph had all of its incident edges
        // peeled back to Degree == 0 and Edges == 0!
        Graph->Flags.Vertices3Dirty = FALSE;
    } else {
        GraphRecordHighestDeletedEdges(Graph, DeletedEdgeCount);
    }

    STOP_GRAPH_COUNTER(IsAcyclic);

    EVENT_WRITE_GRAPH_IS_ACYCLIC();

    return (IsAcyclic ? S_OK : PH_E_GRAPH_CYCLIC_FAILURE);
}

GRAPH_IS_ACYCLIC GraphIsAcyclic16;

_Use_decl_annotations_
HRESULT
GraphIsAcyclic16(
    PGRAPH Graph
    )
{
    ULONG StartVertex;
    ULONG NumberOfKeys;
    ULONG NumberOfVertices;
    ULONG DeletedEdgeCount;
    LONG OrderIndex;
    PSHORT Order16;
    PVERTEX16 PeeledVertices16;
    PVERTEX163 Vertices163;
    const EDGE163 *Edges163;
    BOOLEAN IsAcyclic;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    NumberOfKeys = Graph->NumberOfKeys;
    NumberOfVertices = Graph->NumberOfVertices;
    DeletedEdgeCount = 0;
    OrderIndex = (LONG)NumberOfKeys;
    Order16 = Graph->Order16;
    PeeledVertices16 = Graph->PeeledVertices16;
    Vertices163 = Graph->Vertices163;
    Edges163 = Graph->Edges163;

    ASSERT(Graph->Flags.Shrinking == FALSE);
    ASSERT(Graph->DeletedEdgeCount == 0);

    Graph->Flags.Shrinking = TRUE;

    START_GRAPH_COUNTER();

    for (StartVertex = 0; StartVertex < NumberOfVertices; StartVertex++) {
        VERTEX16 Current = (VERTEX16)StartVertex;
        DEGREE16 CurrentDegree = Vertices163[Current].Degree;

        while (CurrentDegree == 1u) {
            EDGE16 Edge = Vertices163[Current].Edges;
            EDGE163 EdgePair;
            VERTEX16 Neighbor;
            PVERTEX163 NeighborPtr;

            Vertices163[Current].Combined.AsULong = 0;
            --OrderIndex;
            Order16[OrderIndex] = (SHORT)Edge;
            if (PeeledVertices16 != NULL) {
                PeeledVertices16[OrderIndex] = Current;
            }
            ++DeletedEdgeCount;

            EdgePair = Edges163[Edge];
            Neighbor = (VERTEX16)(EdgePair.Vertex1 ^ EdgePair.Vertex2 ^ Current);
            NeighborPtr = &Vertices163[Neighbor];
            NeighborPtr->Edges ^= Edge;
            CurrentDegree = --NeighborPtr->Degree;
            Current = Neighbor;
        }
    }

    Graph->DeletedEdgeCount = DeletedEdgeCount;
    Graph->Order16Index = (SHORT)OrderIndex;

    IsAcyclic = (DeletedEdgeCount == NumberOfKeys);
    if (IsAcyclic) {
        ASSERT(OrderIndex == 0);
        Graph->Flags.IsAcyclic = TRUE;
        Graph->Flags.Vertices3Dirty = FALSE;
    } else {
        GraphRecordHighestDeletedEdges(Graph, DeletedEdgeCount);
    }

    STOP_GRAPH_COUNTER(IsAcyclic);

    EVENT_WRITE_GRAPH_IS_ACYCLIC();

    return (IsAcyclic ? S_OK : PH_E_GRAPH_CYCLIC_FAILURE);
}

GRAPH_ASSIGN GraphAssign3;

_Use_decl_annotations_
HRESULT
GraphAssign3(
    PGRAPH Graph
    )
/*++

Routine Description:

    Branchless VisitedVerticesBitmap-free reverse peeling assignment.
    Each peeled record (Order[Index], PeeledVertices[Index]) specifies the
    exact degree-1 leaf vertex u whose Assigned[u] value has not yet been
    written and does not affect any previously assigned edge.

--*/
{
    PRTL Rtl;
    ULONG Index;
    ULONG Edge;
    ULONG AssignedValue;
    VERTEX LeafVertex;
    VERTEX NeighborVertex;
    EDGE3 EdgePair;
    ULONG NumberOfKeys;
    ULONG NumberOfEdges;
    PASSIGNED AssignedArray;
    const LONG *Order;
    const VERTEX *PeeledVertices;
    const EDGE3 *Edges3;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    Rtl = Graph->Context->Rtl;
    UNREFERENCED_PARAMETER(Rtl);
    NumberOfKeys = Graph->NumberOfKeys;
    NumberOfEdges = Graph->NumberOfEdges;
    AssignedArray = Graph->Assigned;
    Order = Graph->Order;
    PeeledVertices = Graph->PeeledVertices;
    Edges3 = Graph->Edges3;

    ASSERT(Graph->Flags.IsAcyclic);

    ZeroMemory(AssignedArray, Graph->Info->AssignedSizeInBytes);

    EVENT_WRITE_GRAPH_ASSIGN_START();

    START_GRAPH_COUNTER();

    if (!IsModulusMasking(Graph->Context->Table->MaskFunctionId)) {
        const ULONG IndexMask = Graph->Context->Table->IndexMask;
        if (PeeledVertices != NULL) {
            for (Index = 0; Index < NumberOfKeys; Index++) {
                Edge = (ULONG)Order[Index];
                LeafVertex = PeeledVertices[Index];
                EdgePair = Edges3[Edge];
                NeighborVertex =
                    EdgePair.Vertex1 ^ EdgePair.Vertex2 ^ LeafVertex;
                AssignedArray[LeafVertex] =
                    (Edge - AssignedArray[NeighborVertex]) & IndexMask;
            }
        } else {
            for (Index = 0; Index < NumberOfKeys; Index++) {
                Edge = (ULONG)Order[Index];
                EdgePair = Edges3[Edge];
                if (!IsVisitedVertex3(Graph, EdgePair.Vertex1)) {
                    LeafVertex = EdgePair.Vertex1;
                    NeighborVertex = EdgePair.Vertex2;
                } else {
                    LeafVertex = EdgePair.Vertex2;
                    NeighborVertex = EdgePair.Vertex1;
                }
                AssignedArray[LeafVertex] =
                    (Edge - AssignedArray[NeighborVertex]) & IndexMask;
                RegisterVertexVisit3(Graph, LeafVertex);
                RegisterVertexVisit3(Graph, NeighborVertex);
            }
        }
    } else if (PeeledVertices != NULL) {
        for (Index = 0; Index < NumberOfKeys; Index++) {
            Edge = (ULONG)Order[Index];
            LeafVertex = PeeledVertices[Index];
            EdgePair = Edges3[Edge];
            NeighborVertex = EdgePair.Vertex1 ^ EdgePair.Vertex2 ^ LeafVertex;

            AssignedValue = Edge - AssignedArray[NeighborVertex];
            if (AssignedValue >= NumberOfEdges) {
                AssignedValue += NumberOfEdges;
            }

            AssignedArray[LeafVertex] = AssignedValue;
        }
    } else {
        for (Index = 0; Index < NumberOfKeys; Index++) {
            Edge = (ULONG)Order[Index];
            EdgePair = Edges3[Edge];
            if (!IsVisitedVertex3(Graph, EdgePair.Vertex1)) {
                LeafVertex = EdgePair.Vertex1;
                NeighborVertex = EdgePair.Vertex2;
            } else {
                LeafVertex = EdgePair.Vertex2;
                NeighborVertex = EdgePair.Vertex1;
            }
            AssignedValue = Edge - AssignedArray[NeighborVertex];
            if (AssignedValue >= NumberOfEdges) {
                AssignedValue += NumberOfEdges;
            }
            AssignedArray[LeafVertex] = AssignedValue;
            RegisterVertexVisit3(Graph, LeafVertex);
            RegisterVertexVisit3(Graph, NeighborVertex);
        }
    }

    STOP_GRAPH_COUNTER(Assign);

    EVENT_WRITE_GRAPH_ASSIGN_STOP();

    EVENT_WRITE_GRAPH_ASSIGN_RESULT();

    return S_OK;
}

GRAPH_ASSIGN GraphAssign16;

_Use_decl_annotations_
HRESULT
GraphAssign16(
    PGRAPH Graph
    )
{
    PRTL Rtl;
    ULONG Index;
    USHORT Edge;
    USHORT AssignedValue;
    VERTEX16 LeafVertex;
    VERTEX16 NeighborVertex;
    EDGE163 EdgePair;
    ULONG NumberOfKeys;
    USHORT NumberOfEdges;
    PASSIGNED16 AssignedArray;
    const SHORT *Order16;
    const VERTEX16 *PeeledVertices16;
    const EDGE163 *Edges163;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    Rtl = Graph->Context->Rtl;
    UNREFERENCED_PARAMETER(Rtl);
    NumberOfKeys = Graph->NumberOfKeys;
    NumberOfEdges = (USHORT)Graph->NumberOfEdges;
    AssignedArray = Graph->Assigned16;
    Order16 = Graph->Order16;
    PeeledVertices16 = Graph->PeeledVertices16;
    Edges163 = Graph->Edges163;

    ASSERT(Graph->Flags.IsAcyclic);

    ZeroMemory(AssignedArray, Graph->Info->AssignedSizeInBytes);

    EVENT_WRITE_GRAPH_ASSIGN_START();

    START_GRAPH_COUNTER();

    if (!IsModulusMasking(Graph->Context->Table->MaskFunctionId)) {
        const USHORT IndexMask16 = (USHORT)Graph->Context->Table->IndexMask;
        if (PeeledVertices16 != NULL) {
            for (Index = 0; Index < NumberOfKeys; Index++) {
                Edge = (USHORT)Order16[Index];
                LeafVertex = PeeledVertices16[Index];
                EdgePair = Edges163[Edge];
                NeighborVertex =
                    (VERTEX16)(EdgePair.Vertex1 ^ EdgePair.Vertex2 ^ LeafVertex);
                AssignedArray[LeafVertex] =
                    (USHORT)((Edge - AssignedArray[NeighborVertex]) & IndexMask16);
            }
        } else {
            for (Index = 0; Index < NumberOfKeys; Index++) {
                Edge = (USHORT)Order16[Index];
                EdgePair = Edges163[Edge];
                if (!IsVisitedVertex16(Graph, EdgePair.Vertex1)) {
                    LeafVertex = EdgePair.Vertex1;
                    NeighborVertex = EdgePair.Vertex2;
                } else {
                    LeafVertex = EdgePair.Vertex2;
                    NeighborVertex = EdgePair.Vertex1;
                }
                AssignedArray[LeafVertex] =
                    (USHORT)((Edge - AssignedArray[NeighborVertex]) & IndexMask16);
                RegisterVertex16Visit(Graph, LeafVertex);
                RegisterVertex16Visit(Graph, NeighborVertex);
            }
        }
    } else if (PeeledVertices16 != NULL) {
        for (Index = 0; Index < NumberOfKeys; Index++) {
            Edge = (USHORT)Order16[Index];
            LeafVertex = PeeledVertices16[Index];
            EdgePair = Edges163[Edge];
            NeighborVertex =
                (VERTEX16)(EdgePair.Vertex1 ^ EdgePair.Vertex2 ^ LeafVertex);

            AssignedValue = (USHORT)(Edge - AssignedArray[NeighborVertex]);
            if (AssignedValue >= NumberOfEdges) {
                AssignedValue = (USHORT)(AssignedValue + NumberOfEdges);
            }

            AssignedArray[LeafVertex] = AssignedValue;
        }
    } else {
        for (Index = 0; Index < NumberOfKeys; Index++) {
            Edge = (USHORT)Order16[Index];
            EdgePair = Edges163[Edge];
            if (!IsVisitedVertex16(Graph, EdgePair.Vertex1)) {
                LeafVertex = EdgePair.Vertex1;
                NeighborVertex = EdgePair.Vertex2;
            } else {
                LeafVertex = EdgePair.Vertex2;
                NeighborVertex = EdgePair.Vertex1;
            }
            AssignedValue = (USHORT)(Edge - AssignedArray[NeighborVertex]);
            if (AssignedValue >= NumberOfEdges) {
                AssignedValue = (USHORT)(AssignedValue + NumberOfEdges);
            }
            AssignedArray[LeafVertex] = AssignedValue;
            RegisterVertex16Visit(Graph, LeafVertex);
            RegisterVertex16Visit(Graph, NeighborVertex);
        }
    }

    STOP_GRAPH_COUNTER(Assign);

    EVENT_WRITE_GRAPH_ASSIGN_STOP();

    EVENT_WRITE_GRAPH_ASSIGN_RESULT();

    return S_OK;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

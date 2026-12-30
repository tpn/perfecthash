/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphImpl3.h

Abstract:

    Private types and width-specific GRAPH members used by implementation 3.

--*/

#pragma once

namespace {

typedef struct _GRAPH_TRAITS_32 {
    using Vertex = VERTEX;
    using Edge = EDGE;
    using State = VERTEX3;
    using Pair = VERTEX_PAIR;
    using OrderType = LONG;

    static constexpr bool SupportsPacked = true;
    static constexpr auto Pairs = &GRAPH::VertexPairs;
    static constexpr auto Vertices = &GRAPH::Vertices3;
    static constexpr auto Order = &GRAPH::Order;
    static constexpr auto OrderIndex = &GRAPH::OrderIndex;
    static constexpr auto Peeled = &GRAPH::PeeledVertices;
    static constexpr auto Assigned = &GRAPH::Assigned;
} GRAPH_TRAITS_32;

typedef struct _GRAPH_TRAITS_16 {
    using Vertex = VERTEX16;
    using Edge = EDGE16;
    using State = VERTEX163;
    using Pair = VERTEX16_PAIR;
    using OrderType = SHORT;

    static constexpr bool SupportsPacked = false;
    static constexpr auto Pairs = &GRAPH::Vertex16Pairs;
    static constexpr auto Vertices = &GRAPH::Vertices163;
    static constexpr auto Order = &GRAPH::Order16;
    static constexpr auto OrderIndex = &GRAPH::Order16Index;
    static constexpr auto Peeled = &GRAPH::PeeledVertices16;
    static constexpr auto Assigned = &GRAPH::Assigned16;
} GRAPH_TRAITS_16;

}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

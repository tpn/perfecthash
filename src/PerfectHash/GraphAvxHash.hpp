/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphAvxHash.hpp

Abstract:

    Shared AVX hash loop.  Intentionally unguarded for inclusion once per
    ISA namespace in GraphAvx.cpp.

--*/

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, LayoutKind Layout,
         typename PairType>
PH_INLINE_KERNEL
ULONG
HashKeys(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys,
    _Out_writes_to_(NumberOfKeys, return) PairType *Pairs
    )
{
    constexpr bool Assigned16 = sizeof(PairType) == sizeof(VERTEX16_PAIR);
    constexpr bool ShiftR = HashId == PerfectHashHashMultiplyShiftRFunctionId;
    constexpr bool XorFirst =
        HashId == PerfectHashHashXorShiftMultiplyRXFunctionId;
    constexpr bool FastRange = Layout == LayoutKind::FastRange;
#if defined(_MSC_VER) && !defined(__clang__)
    constexpr bool WideXor =
        !Assigned16 && XorFirst && Ops::Lanes == AVX512_OPS::Lanes &&
        Layout == LayoutKind::ClassicPow2;
    constexpr bool NarrowMask =
        Assigned16 && ShiftR && Layout == LayoutKind::ClassicPow2;
#else
    constexpr bool WideXor = false;
    constexpr bool NarrowMask = false;
#endif
    constexpr bool Reorder = !Assigned16 && !FastRange && !WideXor;
    constexpr bool ExtraSeeds =
        HashId == PerfectHashHashMulshrolate4RXFunctionId ||
        HashId == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId;
    const _GRAPH_SCALAR_HASH<HashId, Layout> Hash{ Graph->Context->Table };
    GRAPH_SEEDS Seeds = Graph->GraphSeeds;
    const ULONG Shift1 = Seeds.Seed3Bytes.Byte1 & 31u;
    const ULONG Shift2 = Seeds.Seed3Bytes.Byte2 & 31u;
    const ULONG Shift3 = Seeds.Seed3Bytes.Byte3 & 31u;
    const ULONG Limit = NumberOfKeys & ~(Ops::Lanes - 1u);
    AVX512_OPS::Vector Low;
    AVX512_OPS::Vector High;
    Ops::Vector VertexMask;
    SIZE_T Edge = 0;

    //
    // MSVC otherwise rebuilds the mask inside the vector loop.  Truncate
    // it to the stored width so the collision test can compare dwords
    // and the store can pack the pair without masking a second time.
    //

    if constexpr (NarrowMask) {
        VertexMask = Ops::Broadcast((USHORT)Hash.VertexMask);
    }

    //
    // On MSVC the wide AVX-512 XorShiftMultiplyRX loop is faster with
    // a plain load and vector counts for all shifts.  Interleave after
    // hashing and hoist both index vectors to avoid reloading them for
    // each pair of stores.
    //

    if constexpr (WideXor) {
        Low = AVX512_OPS::PairIndices<0>();
        High = AVX512_OPS::PairIndices<8>();
    }

    if constexpr (ExtraSeeds) {
        if (Seeds.NumberOfSeeds < 4) {
            Seeds.Seed4 = 0;
        }
        if (Seeds.NumberOfSeeds < 5) {
            Seeds.Seed5 = 0;
        }
    }

    // Keep Clang from cloning the disjoint-bank vector loops eightfold.
#ifdef __clang__
#pragma clang loop unroll(disable)
#endif
    for (; Edge < Limit; Edge += Ops::Lanes) {
        //
        // For wide pairs, either reorder the input for lane-local
        // unpacks or interleave the vertices at the store.
        //

        auto First = Ops::Load<Reorder>(Keys + Edge);
        auto Second = First;

        if constexpr (XorFirst) {
            First = Ops::XorShift(First, Shift2);
            Second = Ops::XorShift(Second, Shift3);
        }
        First = Ops::Multiply(First, Seeds.Seed1);
        Second = Ops::Multiply(Second, Seeds.Seed2);

        if constexpr (ShiftR && FastRange) {
            First = Ops::Rotate(First, Shift1);
            Second = Ops::Rotate(Second, Shift2);
        } else if constexpr (HashId == PerfectHashHashMulshrolate2RXFunctionId ||
                             HashId == PerfectHashHashMulshrolate4RXFunctionId) {
            First = Ops::Rotate(First, Shift2);
            Second = Ops::Rotate(Second, Shift3);
        } else if constexpr (
            HashId == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId) {
            First = Ops::XorShift(First, Shift2);
            Second = Ops::XorShift(Second, Shift3);
        }
        if constexpr (ExtraSeeds) {
            First = Ops::Multiply(First, Seeds.Seed4);
            Second = Ops::Multiply(Second, Seeds.Seed5);
        }

        if constexpr (FastRange) {
            First = Ops::FastRange(First, Hash.Bank1Vertices);
            Second = Ops::FastRange(Second, Hash.Bank2Vertices);
        } else if constexpr (NarrowMask) {
            First = Ops::And(Ops::Shift(First, Shift1), VertexMask);
            Second = Ops::And(Ops::Shift(Second, Shift2), VertexMask);
        } else if constexpr (ShiftR) {
            First = Ops::Mask(Ops::Shift(First, Shift1), Hash.VertexMask);
            Second = Ops::Mask(Ops::Shift(Second, Shift2), Hash.VertexMask);
        } else {
            First = Ops::Shift<XorFirst && !WideXor>(First, Shift1);
            Second = Ops::Shift<XorFirst && !WideXor>(Second, Shift1);
        }

        if constexpr (Layout == LayoutKind::ClassicPow2) {
            if (Ops::Collision<Assigned16 && !NarrowMask>(First, Second)) {
                //
                // Replay from this vector before storing any of its lanes.
                // The scalar loop commits exactly the collision-free prefix.
                //
#if defined(_MSC_VER) && !defined(__clang__)
                //
                // This complete vector contains the first collision.  Give
                // replay its own bound so MSVC keeps the two loop exits
                // distinct and avoids VZEROUPPER and spills on both edges.
                //
                NumberOfKeys = (ULONG)Edge + Ops::Lanes;
#endif
                break;
            }
        } else {
            Second = Ops::Add(Second, Hash.Bank1Vertices);
        }
        if constexpr (Assigned16) {
            Ops::Store<NarrowMask>(Pairs + Edge, First, Second);
        } else if constexpr (WideXor) {
            AVX512_OPS::StoreWideRange(
                Pairs + Edge, First, Second, Low, High);
        } else if constexpr (FastRange) {
            Ops::StoreWideRange(Pairs + Edge, First, Second);
        } else {
            Ops::Store(Pairs + Edge, First, Second);
        }
    }

    //
    // The tail has fewer than Lanes keys, or stops in the first vector
    // on replay.  Do not let Clang clone it into another vector loop.
    //

#ifdef __clang__
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (; Edge < NumberOfKeys; ++Edge) {
        const auto Pair = Hash.template Pair<PairType>(Keys[Edge], Seeds);

        if constexpr (Layout == LayoutKind::ClassicPow2) {
            if (Pair.Vertex1 == Pair.Vertex2) {
                break;
            }
        }
        Pairs[Edge] = Pair;
    }
    return (ULONG)Edge;
}

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, typename PairType>
_Success_(return >= 0)
_Requires_exclusive_lock_held_(Graph->Lock)
PH_INLINE_KERNEL
HRESULT
Dispatch(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys,
    _Out_writes_(NumberOfKeys) PairType *Pairs
    )
{
    const auto *Table = Graph->Context->Table;
    ULONG Edge;
    HRESULT Result;

    DECL_GRAPH_COUNTER_LOCAL_VARS();
    START_GRAPH_COUNTER();

    if (Table->State.UsingFastRange) {
        Edge = HashKeys<HashId, LayoutKind::FastRange>(
            Graph, NumberOfKeys, Keys, Pairs);
    } else if (Table->State.UsingBipartite) {
        Edge = HashKeys<HashId, LayoutKind::BipartitePow2>(
            Graph, NumberOfKeys, Keys, Pairs);
    } else {
        Edge = HashKeys<HashId, LayoutKind::ClassicPow2>(
            Graph, NumberOfKeys, Keys, Pairs);
    }
    Result = Edge == NumberOfKeys ? S_OK : PH_E_GRAPH_VERTEX_COLLISION_FAILURE;

#ifdef PH_WINDOWS
    KEY Key = NumberOfKeys == 0 ? 0 : Keys[FAILED(Result) ? Edge : Edge - 1];
#endif

    STOP_GRAPH_COUNTER(HashKeys);
    EVENT_WRITE_GRAPH(HashKeys);
    return GraphPostHashKeys(Result, Graph);
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

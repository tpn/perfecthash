/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Link64.cuh

Abstract:

    Device implementation of the Link64 solver.

    A table is solved when every key's two vertices carry assigned values
    that sum to the key's index.  The classic approach peels degree-one
    vertices round by round to prove the graph acyclic, then assigns in
    reverse peel order.  This module does neither.  It treats every key as
    an equation between two unknowns and maintains those equations in a
    weighted union-find, where each vertex stores the difference between
    its value and that of its parent.

    Potentials.  With two banks, write P(a) = G[a] for a vertex in bank A
    and P(b) = -G[b] for a vertex in bank B.  The equation for key e with
    endpoints (a, b) becomes P(a) - P(b) = e, a pure difference.  Each word
    stores P(vertex) - P(parent), and differences compose along a path by
    addition.  A single space has no banks, so each word also carries a
    sign: G[vertex] = Delta +/- G[parent].  Such relations stay closed
    under composition.

    All arithmetic is modulo 2^32.  The assigned mask is always one less
    than a power of two, so reducing a finished value by the mask commutes
    with every addition above.

    Word.  A vertex owns one 64-bit word: the parent plus one in the low
    half and the delta in the high half.  Zero is a root, so one bulk clear
    initializes the forest.  The single-space variant keeps the sign in bit
    31 and therefore addresses fewer than 2^31 vertices.

    Linking.  A root is only ever linked beneath a root with a smaller
    vertex number, by a compare-and-swap from zero.  Three properties
    follow, for every interleaving:

      1. Parents have smaller numbers than their children, so the words
         always form a forest and every walk terminates.

      2. A word leaves zero exactly once and never returns to it.  The
         linking swap therefore has no ABA hazard.  A linked word is still
         rewritten, by path halving and by the resolve, but only ever to
         name another ancestor of the same vertex together with the
         matching delta.  So a vertex that has an ancestor keeps that
         ancestor forever, and every value a word ever held states a true
         relation.

      3. The cycle decision is exact.  Suppose a thread finds roots R1
         for one endpoint and R2 for the other, R1 < R2, and its swap on
         R2 succeeds.  R2 was still a root at that instant, so the second
         endpoint's tree is still R2's.  The first endpoint's root can
         only have moved to an ancestor of R1, which is smaller than R2
         and so cannot lie in R2's tree.  The two endpoints were therefore
         in different trees and the link creates no cycle.  Conversely,
         once both finds return the same root, both endpoints belong to
         that tree for good and the key closes a cycle.  A failed swap
         just repeats the finds.  The graph is acyclic if and only if no
         thread ever observes equal roots.

    Banks.  Bank A occupies the low vertex numbers.  Every key has one
    endpoint in each bank, and a find that starts in bank A can only climb
    to smaller numbers, so it ends in bank A.  One of the two roots in any
    link is thus in bank A, and it is the smaller.  Consequently a bank B
    vertex never acquires a child, and its parent, if any, is always in
    bank A.  Every interior edge of the forest lies inside bank A.

    That gives a two-pass resolve with no barrier inside either pass.
    The first pass walks each bank A vertex to its root.  The second reads,
    for each bank B vertex, one word and one finished bank A value.

    Memory model.  Threads of one launch share the forest, the abort word
    and the degree bitmaps.  Every access to those that another thread of
    the same launch may modify is a device-scope atomic operation, through
    the accessors below.  Plain accesses remain only where the stream has
    already ordered the last writer before the reader: a kernel reading
    what an earlier kernel of the same request finished, or a thread
    writing an element that it alone owns.

    Screen.  For graphs whose parents fit in a block's shared memory, one
    block tests one candidate seed set with 32-bit words and no deltas.
    The lowest acyclic candidate is then solved in global memory.

--*/

#pragma once

#include <cuda_runtime.h>
#include <type_traits>

typedef unsigned long long LINK64;
typedef LINK64 *PLINK64;

//
// The two reduction parameters, in the layout GraphCuHashKey expects.
//

typedef struct _LINK64_SHAPE {
    ULONG Bank1Vertices;
    union {
        ULONG VertexMask;
        ULONG Bank2Vertices;
    };
} LINK64_SHAPE;

//
// The subset of a graph type that GraphCuHashKey requires.
//

typedef struct _LINK64_VERTEX_PAIR {
    uint32_t Vertex1;
    uint32_t Vertex2;
} LINK64_VERTEX_PAIR;

//
// GraphCuHashKey names these three members, so they keep its spelling.
//

typedef struct _LINK64_HASH_TYPES {
    using KeyType = uint32_t;
    using VertexType = uint32_t;
    using VertexPairType = LINK64_VERTEX_PAIR;
} LINK64_HASH_TYPES;

#define LINK64_SIGN_BIT 0x80000000u
#define LINK64_PARENT_MASK 0x7fffffffu

//
// Publish a partial walk every this many hops during resolve, so that
// later walks through the same vertex inherit the shortcut.
//

#define LINK64_RESOLVE_PUBLISH_HOPS 8u

//
// Atomic accessors.  Two accesses to one object race unless both are
// atomic operations whose scope includes the other thread, and a volatile
// qualifier changes nothing about that.  The accessors below are relaxed
// device-scope atomics, which is all the algorithm needs: every value a
// word ever held states a true relation, so a stale read is still a
// correct one, and no decision depends on the order of accesses to two
// different words.  The stream orders one kernel after another.
//
// Forest words, bitmap words and the abort word are naturally aligned.
//
// A toolkit without the atomic builtins falls back to the classic CUDA
// device-scope atomic intrinsics (zero-to-zero atomicCAS for loads and
// atomicExch for stores) so every concurrent access stays race-free.
//

#if !defined(LINK64_DEVICE_ATOMIC_BUILTINS)
#if defined(__CUDACC_DEVICE_ATOMIC_BUILTINS__)
#define LINK64_DEVICE_ATOMIC_BUILTINS 1
#else
#define LINK64_DEVICE_ATOMIC_BUILTINS 0
#endif
#endif

DEVICE
FORCEINLINE
LINK64
Link64Load(
    _In_ const LINK64 *Link,
    _In_ uint32_t Vertex
    )
{
#if LINK64_DEVICE_ATOMIC_BUILTINS
    return __nv_atomic_load_n((PLINK64)&Link[Vertex],
                              __NV_ATOMIC_RELAXED,
                              __NV_THREAD_SCOPE_DEVICE);
#else
    return (LINK64)atomicCAS((unsigned long long *)&Link[Vertex], 0ULL, 0ULL);
#endif
}

DEVICE
FORCEINLINE
VOID
Link64Store(
    _Inout_ PLINK64 Link,
    _In_ uint32_t Vertex,
    _In_ LINK64 Word
    )
{
#if LINK64_DEVICE_ATOMIC_BUILTINS
    __nv_atomic_store_n(&Link[Vertex], Word,
                        __NV_ATOMIC_RELAXED,
                        __NV_THREAD_SCOPE_DEVICE);
#else
    (VOID)atomicExch((unsigned long long *)&Link[Vertex],
                     (unsigned long long)Word);
#endif
}

//
// Replace Expected with Word.  Returns TRUE when the swap took place.
//

DEVICE
FORCEINLINE
bool
Link64Swap(
    _Inout_ PLINK64 Link,
    _In_ uint32_t Vertex,
    _In_ LINK64 Expected,
    _In_ LINK64 Word
    )
{
#if LINK64_DEVICE_ATOMIC_BUILTINS
    return __nv_atomic_compare_exchange_n(&Link[Vertex], &Expected, Word,
                                          false,
                                          __NV_ATOMIC_RELAXED,
                                          __NV_ATOMIC_RELAXED,
                                          __NV_THREAD_SCOPE_DEVICE);
#else
    return atomicCAS(&Link[Vertex], Expected, Word) == Expected;
#endif
}

DEVICE
FORCEINLINE
uint32_t
Link64LoadBits(
    _In_ const uint32_t *Address
    )
{
#if LINK64_DEVICE_ATOMIC_BUILTINS
    return __nv_atomic_load_n((uint32_t *)Address,
                              __NV_ATOMIC_RELAXED,
                              __NV_THREAD_SCOPE_DEVICE);
#else
    return atomicCAS((uint32_t *)Address, 0u, 0u);
#endif
}

//
// Set Bits and return the previous word.
//

DEVICE
FORCEINLINE
uint32_t
Link64SetBits(
    _Inout_ uint32_t *Address,
    _In_ uint32_t Bits
    )
{
#if LINK64_DEVICE_ATOMIC_BUILTINS
    return __nv_atomic_fetch_or(Address, Bits,
                                __NV_ATOMIC_RELAXED,
                                __NV_THREAD_SCOPE_DEVICE);
#else
    return atomicOr(Address, Bits);
#endif
}

//
// The abort word.  The first reason recorded stands.
//

DEVICE
FORCEINLINE
bool
Link64IsAborted(
    _In_ const ULONG *Abort
    )
{
    return Link64LoadBits((const uint32_t *)Abort) !=
           PH_CU_LINK64_ABORT_NONE;
}

DEVICE
FORCEINLINE
VOID
Link64RaiseAbort(
    _Inout_ ULONG *Abort,
    _In_ uint32_t Reason
    )
{
#if LINK64_DEVICE_ATOMIC_BUILTINS
    uint32_t Expected = PH_CU_LINK64_ABORT_NONE;

    (void)__nv_atomic_compare_exchange_n((uint32_t *)Abort, &Expected,
                                         Reason, false,
                                         __NV_ATOMIC_RELAXED,
                                         __NV_ATOMIC_RELAXED,
                                         __NV_THREAD_SCOPE_DEVICE);
#else
    (void)atomicCAS((unsigned int *)Abort, PH_CU_LINK64_ABORT_NONE, Reason);
#endif
}

HOST
DEVICE
FORCEINLINE
LINK64
Link64Pack(
    _In_ uint32_t ParentPlusOne,
    _In_ uint32_t Delta
    )
{
    return ((LINK64)Delta << 32) | ParentPlusOne;
}

//
// In a power-of-two layout the RX hashes take their range from the final
// shift alone, which is the low five bits of the third seed.  Seeds whose
// shift could index past a bank do not fit the layout.  MultiplyShiftR
// masks instead and a FastRange layout reduces by multiplication, so
// neither depends on the seeds.
//
// A solve refuses seeds that do not fit, and the screen gives such a
// candidate a verdict of zero.  Both ask this one question, so the screen
// never selects seeds that a solve would then refuse.
//

HOST
DEVICE
FORCEINLINE
bool
Link64SeedsFitLayout(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout,
    _In_ ULONG NumberOfVertices,
    _In_ ULONG Bank1Vertices,
    _In_reads_(PH_CU_LINK64_MAX_SEEDS) const ULONG *Seeds
    )
{
    ULONG Bank;

    if (Layout == PH_CU_LINK64_LAYOUT_FAST_RANGE ||
        HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
        return true;
    }
    Bank = Layout == PH_CU_LINK64_LAYOUT_BIPARTITE_POW2 ? Bank1Vertices :
                                                          NumberOfVertices;
    return (0xffffffffu >> (Seeds[2] & 31u)) < Bank;
}

//
// Extract the parent plus one.  Zero means the word belongs to a root.
//

template<bool Signed>
HOST
DEVICE
FORCEINLINE
uint32_t
Link64Parent(
    _In_ LINK64 Word
    )
{
    if constexpr (Signed) {
        return (uint32_t)Word & LINK64_PARENT_MASK;
    } else {
        return (uint32_t)Word;
    }
}

//
// Fold one word into a running relation.  On entry the start vertex
// satisfies Value = Sum +/- Value(Current).  Word describes Current
// relative to its parent.  On return the relation is to that parent.
//

template<bool Signed>
HOST
DEVICE
FORCEINLINE
VOID
Link64Compose(
    _In_ LINK64 Word,
    _Inout_ uint32_t &Sum,
    _Inout_ uint32_t &Negate
    )
{
    const uint32_t Delta = (uint32_t)(Word >> 32);

    if constexpr (Signed) {
        Sum += Negate ? (0u - Delta) : Delta;
        Negate ^= (uint32_t)Word & LINK64_SIGN_BIT;
    } else {
        Sum += Delta;
    }
}

//
// Find the root of Vertex with path halving.  Accumulate the relation
// between the start vertex and the root in Sum and Negate, which the
// caller initializes.  A halving swap may lose to another thread.  Both
// the old and the new word state true relations, so the result is the
// same either way.
//

template<bool Signed>
DEVICE
FORCEINLINE
uint32_t
Link64Find(
    _Inout_ PLINK64 Link,
    _In_ uint32_t Vertex,
    _Inout_ uint32_t &Sum,
    _Inout_ uint32_t &Negate
    )
{
    for (;;) {
        const LINK64 Word = Link64Load(Link, Vertex);
        const uint32_t Parent = Link64Parent<Signed>(Word);
        LINK64 Above;
        LINK64 Halved;
        uint32_t Grand;
        uint32_t Delta;
        uint32_t Sign;

        if (Parent == 0) {
            return Vertex;
        }

        Above = Link64Load(Link, Parent - 1u);
        Grand = Link64Parent<Signed>(Above);
        if (Grand == 0) {
            Link64Compose<Signed>(Word, Sum, Negate);
            return Parent - 1u;
        }

        //
        // Point the vertex at its grandparent and continue from there.
        //

        Delta = 0;
        Sign = 0;
        Link64Compose<Signed>(Word, Delta, Sign);
        Link64Compose<Signed>(Above, Delta, Sign);
        Halved = Link64Pack(Grand | Sign, Delta);
        (void)Link64Swap(Link, Vertex, Word, Halved);

        Link64Compose<Signed>(Halved, Sum, Negate);
        Vertex = Grand - 1u;
    }
}

//
// Record the equation for one key.  Returns FALSE when the key closes a
// cycle, or when another thread has already stopped the build.
//
// With banks, First is in bank A and the relations are
//
//      P(First)  = SumFirst  + P(RootFirst)
//      P(Second) = SumSecond + P(RootSecond)
//      P(First) - P(Second) = Target
//
// so P(RootSecond) - P(RootFirst) = SumFirst - SumSecond - Target.
//
// In a single space the relations are
//
//      G[First]  = SumFirst  +/- G[RootFirst]
//      G[Second] = SumSecond +/- G[RootSecond]
//      G[First] + G[Second] = Target
//
// Solving for the larger root gives a delta of plus or minus
// Target - SumFirst - SumSecond, by that root's own sign, and a link
// sign that is negative exactly when the two signs agree.
//

template<bool Signed>
DEVICE
FORCEINLINE
bool
Link64Unite(
    _Inout_ PLINK64 Link,
    _In_ uint32_t First,
    _In_ uint32_t Second,
    _In_ uint32_t Target,
    _In_ const ULONG *Abort
    )
{
    uint32_t SumFirst = 0;
    uint32_t SumSecond = 0;
    uint32_t NegateFirst = 0;
    uint32_t NegateSecond = 0;

    for (;;) {
        uint32_t High;
        uint32_t Low;
        uint32_t Delta;
        uint32_t Sign = 0;

        First = Link64Find<Signed>(Link, First, SumFirst, NegateFirst);
        Second = Link64Find<Signed>(Link, Second, SumSecond, NegateSecond);
        if (First == Second) {
            return false;
        }

        if constexpr (Signed) {
            const uint32_t Constant = Target - SumFirst - SumSecond;
            const bool SecondIsHigh = Second > First;
            const uint32_t NegateHigh = SecondIsHigh ? NegateSecond :
                                                       NegateFirst;

            High = SecondIsHigh ? Second : First;
            Low = SecondIsHigh ? First : Second;
            Delta = NegateHigh ? (0u - Constant) : Constant;
            Sign = (NegateFirst ^ NegateSecond) ^ LINK64_SIGN_BIT;
        } else {
            const uint32_t Constant = SumFirst - SumSecond - Target;

            if (Second > First) {
                High = Second;
                Low = First;
                Delta = Constant;
            } else {
                High = First;
                Low = Second;
                Delta = 0u - Constant;
            }
        }

        if (Link64Swap(Link, High, 0ULL,
                       Link64Pack((Low + 1u) | Sign, Delta))) {
            return true;
        }

        //
        // The larger root gained a parent first.  Resume both finds from
        // the roots already reached, unless the build has been stopped.
        //

        if (Link64IsAborted(Abort)) {
            return false;
        }
    }
}

//
// Degree bitmaps for the optional pre-strip.  Seen records a first
// incidence and Many a second.  A vertex absent from Many has degree one
// at most, so its only key can never lie on a cycle.  The test of Many
// spares a read-modify-write for each further incidence of a vertex
// already known to have two.
//

DEVICE
FORCEINLINE
VOID
Link64MarkEndpoint(
    _Inout_ uint32_t *Seen,
    _Inout_ uint32_t *Many,
    _In_ uint32_t Vertex
    )
{
    const uint32_t Word = Vertex >> 5;
    const uint32_t Bit = 1u << (Vertex & 31u);

    if (Link64SetBits(&Seen[Word], Bit) & Bit) {
        if (!(Link64LoadBits(&Many[Word]) & Bit)) {
            (void)Link64SetBits(&Many[Word], Bit);
        }
    }
}

//
// Test a finished bitmap.  The mark kernel is the only writer and has
// completed before any kernel that asks.
//

DEVICE
FORCEINLINE
bool
Link64IsLeaf(
    _In_ const uint32_t *Many,
    _In_ uint32_t Vertex
    )
{
    return !((Many[Vertex >> 5] >> (Vertex & 31u)) & 1u);
}

//
// Grid-stride loops over keys keep a 32-bit index.  A request holds at
// most INT32_MAX keys and a launch at most 2^31 threads, so an index
// plus the stride stays below 2^32.  Loops over vertices have no such
// bound and keep a 64-bit index.
//

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout>
GLOBAL
VOID
Link64MarkKernel(
    _In_ const __grid_constant__ LINK64_SHAPE Shape,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) const ULONG *Keys,
    _Inout_ uint32_t *Seen,
    _Inout_ uint32_t *Many,
    _In_ const __grid_constant__ GRAPH_SEEDS GraphSeeds
    )
{
    const ULONG Stride = gridDim.x * blockDim.x;
    ULONG Index = blockIdx.x * blockDim.x + threadIdx.x;

#pragma unroll 1
    for (; Index < NumberOfKeys; Index += Stride) {
        const auto Pair = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            &Shape, Keys[Index], GraphSeeds);

        Link64MarkEndpoint(Seen, Many, Pair.Vertex1);
        Link64MarkEndpoint(Seen, Many, Pair.Vertex2);
    }
}

//
// Build the forest.  Threads take keys in strides, so the grid advances
// through the key array as one wave and a stopped build leaves the tail
// untouched.  Each thread tests the abort word once per key.
//
// With Prestrip, a key with a degree-one endpoint is skipped here and
// assigned by Link64FixupKernel after the resolve.
//

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout,
         bool Prestrip>
GLOBAL
VOID
Link64BuildKernel(
    _In_ const __grid_constant__ LINK64_SHAPE Shape,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) const ULONG *Keys,
    _Inout_ PLINK64 Link,
    _In_opt_ const uint32_t *Many,
    _Inout_ ULONG *Abort,
    _In_ const __grid_constant__ GRAPH_SEEDS GraphSeeds
    )
{
    constexpr bool Signed = Layout == PhCuGraphLayout::ClassicPow2;
    const ULONG Stride = gridDim.x * blockDim.x;
    ULONG Index = blockIdx.x * blockDim.x + threadIdx.x;

#pragma unroll 1
    for (; Index < NumberOfKeys; Index += Stride) {
        LINK64_VERTEX_PAIR Pair;

        if (Link64IsAborted(Abort)) {
            return;
        }

        Pair = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            &Shape, Keys[Index], GraphSeeds);

        if constexpr (Signed) {
            if (Pair.Vertex1 == Pair.Vertex2) {
                Link64RaiseAbort(Abort, PH_CU_LINK64_ABORT_SELF_LOOP);
                return;
            }
        }

        if constexpr (Prestrip) {
            if (Link64IsLeaf(Many, Pair.Vertex1) ||
                Link64IsLeaf(Many, Pair.Vertex2)) {
                continue;
            }
        }

        if (!Link64Unite<Signed>(Link, Pair.Vertex1, Pair.Vertex2, Index,
                                 Abort)) {

            //
            // Keep the first recorded reason.  A thread that merely saw
            // the abort word must not overwrite a self-loop.
            //

            Link64RaiseAbort(Abort, PH_CU_LINK64_ABORT_CYCLE);
            return;
        }
    }
}

//
// Resolve bank A.  Threads stride upward through the bank, and parents
// have smaller numbers than children, so most walks meet a vertex whose
// word an earlier iteration already pointed at its root.
//
// A walk publishes its progress into its own vertex's word every
// LINK64_RESOLVE_PUBLISH_HOPS hops and once more at the root.  That is a
// publication interval and no bound on the length of a walk.  Only the
// thread that owns a vertex stores to its word here, while any thread may
// read it, so both sides are atomic.
//
// The build has finished by the time any resolve kernel runs, so the
// abort word is stable and is read plainly.
//

template<typename AssignedType>
GLOBAL
VOID
Link64ResolveBankAKernel(
    _In_ ULONG Bank1Vertices,
    _Inout_ PLINK64 Link,
    _Out_writes_(Bank1Vertices) AssignedType *Assigned,
    _In_ ULONG AssignedMask,
    _In_ const ULONG *Abort
    )
{
    const ULONGLONG Stride = (ULONGLONG)gridDim.x * blockDim.x;
    ULONGLONG Next = (ULONGLONG)blockIdx.x * blockDim.x + threadIdx.x;

    if (*Abort != PH_CU_LINK64_ABORT_NONE) {
        return;
    }

#pragma unroll 1
    for (; Next < Bank1Vertices; Next += Stride) {
        const uint32_t Vertex = (uint32_t)Next;
        LINK64 Word = Link64Load(Link, Vertex);
        uint32_t Sum = 0;
        uint32_t Hops = 0;
        uint32_t Current = Vertex;

        while ((uint32_t)Word != 0) {
            Sum += (uint32_t)(Word >> 32);
            Current = (uint32_t)Word - 1u;
            Word = Link64Load(Link, Current);
            if (++Hops % LINK64_RESOLVE_PUBLISH_HOPS == 0) {
                Link64Store(Link, Vertex, Link64Pack(Current + 1u, Sum));
            }
        }
        if (Hops > 1) {
            Link64Store(Link, Vertex, Link64Pack(Current + 1u, Sum));
        }
        Assigned[Vertex] = (AssignedType)(Sum & AssignedMask);
    }
}

//
// Resolve bank B in one hop.  A linked bank B vertex has a bank A parent
// whose value the first pass has already written.  P(b) = Delta + P(a)
// and G[b] = -P(b).
//
// The first pass has completed on the same stream and this pass stores
// only to bank B values, each from one thread, so its reads are plain.
// The two banks together may hold almost 2^32 vertices, so the vertex
// number is carried in 64 bits and cannot wrap past the last one.
//

template<typename AssignedType>
GLOBAL
VOID
Link64ResolveBankBKernel(
    _In_ ULONG Bank1Vertices,
    _In_ ULONG NumberOfVertices,
    _In_ const LINK64 *Link,
    _Inout_ AssignedType *Assigned,
    _In_ ULONG AssignedMask,
    _In_ const ULONG *Abort
    )
{
    const ULONGLONG Stride = (ULONGLONG)gridDim.x * blockDim.x;
    ULONGLONG Next = (ULONGLONG)Bank1Vertices +
                     (ULONGLONG)blockIdx.x * blockDim.x + threadIdx.x;

    if (*Abort != PH_CU_LINK64_ABORT_NONE) {
        return;
    }

#pragma unroll 1
    for (; Next < NumberOfVertices; Next += Stride) {
        const uint32_t Vertex = (uint32_t)Next;
        const LINK64 Word = Link[Vertex];
        uint32_t Value = 0;

        if ((uint32_t)Word != 0) {
            Value = 0u - ((uint32_t)(Word >> 32) +
                          (uint32_t)Assigned[(uint32_t)Word - 1u]);
        }
        Assigned[Vertex] = (AssignedType)(Value & AssignedMask);
    }
}

//
// Resolve a single space.  Every root takes the value zero, so a vertex
// takes the constant term of its relation to its root.  Walks publish
// their progress as in bank A.
//

template<typename AssignedType>
GLOBAL
VOID
Link64ResolveSignedKernel(
    _In_ ULONG NumberOfVertices,
    _Inout_ PLINK64 Link,
    _Out_writes_(NumberOfVertices) AssignedType *Assigned,
    _In_ ULONG AssignedMask,
    _In_ const ULONG *Abort
    )
{
    const ULONGLONG Stride = (ULONGLONG)gridDim.x * blockDim.x;
    ULONGLONG Next = (ULONGLONG)blockIdx.x * blockDim.x + threadIdx.x;

    if (*Abort != PH_CU_LINK64_ABORT_NONE) {
        return;
    }

#pragma unroll 1
    for (; Next < NumberOfVertices; Next += Stride) {
        const uint32_t Vertex = (uint32_t)Next;
        LINK64 Word = Link64Load(Link, Vertex);
        uint32_t Sum = 0;
        uint32_t Negate = 0;
        uint32_t Hops = 0;
        uint32_t Current = Vertex;

        while (Link64Parent<true>(Word) != 0) {
            Link64Compose<true>(Word, Sum, Negate);
            Current = Link64Parent<true>(Word) - 1u;
            Word = Link64Load(Link, Current);
            if (++Hops % LINK64_RESOLVE_PUBLISH_HOPS == 0) {
                Link64Store(Link, Vertex,
                            Link64Pack((Current + 1u) | Negate, Sum));
            }
        }
        if (Hops > 1) {
            Link64Store(Link, Vertex,
                        Link64Pack((Current + 1u) | Negate, Sum));
        }
        Assigned[Vertex] = (AssignedType)(Sum & AssignedMask);
    }
}

//
// Assign the keys the pre-strip set aside.  A degree-one vertex belongs
// to exactly one key, so each is written once.  Its neighbor is either
// in the forest and already resolved, or is itself a degree-one vertex
// that keeps the initial value of zero.  Prefer the second endpoint so
// that an isolated key writes only one of its two vertices.
//
// The result is a bijection like any other, but its leaf values need not
// match those of a solve without the pre-strip, which places the same
// leaves by their position in the forest.
//

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout,
         typename AssignedType>
GLOBAL
VOID
Link64FixupKernel(
    _In_ const __grid_constant__ LINK64_SHAPE Shape,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) const ULONG *Keys,
    _In_ const uint32_t *Many,
    _Inout_ AssignedType *Assigned,
    _In_ ULONG AssignedMask,
    _In_ const ULONG *Abort,
    _In_ const __grid_constant__ GRAPH_SEEDS GraphSeeds
    )
{
    const ULONG Stride = gridDim.x * blockDim.x;
    ULONG Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (*Abort != PH_CU_LINK64_ABORT_NONE) {
        return;
    }

#pragma unroll 1
    for (; Index < NumberOfKeys; Index += Stride) {
        const auto Pair = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            &Shape, Keys[Index], GraphSeeds);
        uint32_t Leaf;
        uint32_t Other;

        if (Link64IsLeaf(Many, Pair.Vertex2)) {
            Leaf = Pair.Vertex2;
            Other = Pair.Vertex1;
        } else if (Link64IsLeaf(Many, Pair.Vertex1)) {
            Leaf = Pair.Vertex1;
            Other = Pair.Vertex2;
        } else {
            continue;
        }
        Assigned[Leaf] = (AssignedType)((Index - (uint32_t)Assigned[Other]) &
                                        AssignedMask);
    }
}

//
// Count keys whose two assigned values fail to sum to the key's index.
// Each key owns a distinct index, so zero failures proves a bijection
// onto [0, NumberOfKeys).
//

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout,
         typename AssignedType>
GLOBAL
VOID
Link64VerifyKernel(
    _In_ const __grid_constant__ LINK64_SHAPE Shape,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) const ULONG *Keys,
    _In_ const AssignedType *Assigned,
    _In_ ULONG AssignedMask,
    _Inout_ PPH_CU_LINK64_STATUS Status,
    _In_ const __grid_constant__ GRAPH_SEEDS GraphSeeds
    )
{
    const ULONG Stride = gridDim.x * blockDim.x;
    ULONG Index = blockIdx.x * blockDim.x + threadIdx.x;
    ULONG Failures = 0;

    if (Status->Abort != PH_CU_LINK64_ABORT_NONE) {
        return;
    }

#pragma unroll 1
    for (; Index < NumberOfKeys; Index += Stride) {
        const auto Pair = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            &Shape, Keys[Index], GraphSeeds);

        if (Pair.Vertex1 == Pair.Vertex2 ||
            (((uint32_t)Assigned[Pair.Vertex1] +
              (uint32_t)Assigned[Pair.Vertex2]) & AssignedMask) != Index) {
            Failures++;
        }
    }
    if (Failures) {
        atomicAdd((unsigned int *)&Status->VerifyFailures, Failures);
    }
}

//
// Shared-memory union-find for the screen.  The words hold a parent plus
// one and nothing else, as the screen only needs the cycle decision.
// Every access after the clear is an atomic, so no two threads ever make
// an unsynchronized access to the same word.
//

DEVICE
FORCEINLINE
uint32_t
Link64SharedLoad(
    _In_ uint32_t *Address
    )
{
    return atomicOr(Address, 0u);
}

DEVICE
FORCEINLINE
uint32_t
Link64SharedFind(
    _Inout_ uint32_t *Parents,
    _In_ uint32_t Vertex
    )
{
    for (;;) {
        const uint32_t Parent = Link64SharedLoad(&Parents[Vertex]);
        uint32_t Grand;

        if (Parent == 0) {
            return Vertex;
        }
        Grand = Link64SharedLoad(&Parents[Parent - 1u]);
        if (Grand == 0) {
            return Parent - 1u;
        }
        (void)atomicCAS(&Parents[Vertex], Parent, Grand);
        Vertex = Grand - 1u;
    }
}

//
// Test one candidate in the calling block.  The caller provides shared
// storage for NumberOfVertices parents and one stop word, and must
// synchronize the block before reading the stop word.  The caller also
// vouches that the seeds fit the layout, as nothing here checks a vertex
// against the storage.
//

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout,
         typename Shape>
DEVICE
FORCEINLINE
VOID
Link64ScreenBlock(
    _In_ const Shape *Graph,
    _In_ ULONG NumberOfKeys,
    _In_ ULONG NumberOfVertices,
    _In_reads_(NumberOfKeys) const ULONG *Keys,
    _In_ const GRAPH_SEEDS &GraphSeeds,
    _Inout_ uint32_t *Parents,
    _Inout_ uint32_t *Stop
    )
{
    ULONG Index;

    for (Index = threadIdx.x; Index < NumberOfVertices; Index += blockDim.x) {
        Parents[Index] = 0;
    }
    if (threadIdx.x == 0) {
        *Stop = 0;
    }
    __syncthreads();

#pragma unroll 1
    for (Index = threadIdx.x; Index < NumberOfKeys; Index += blockDim.x) {
        LINK64_VERTEX_PAIR Pair;
        uint32_t First;
        uint32_t Second;

        if (Link64SharedLoad(Stop) != 0) {
            break;
        }

        Pair = GraphCuHashKey<LINK64_HASH_TYPES, HashId, Layout>(
            Graph, Keys[Index], GraphSeeds);

        First = Pair.Vertex1;
        Second = Pair.Vertex2;
        for (;;) {
            uint32_t High;
            uint32_t Low;

            First = Link64SharedFind(Parents, First);
            Second = Link64SharedFind(Parents, Second);
            if (First == Second) {
                (void)atomicOr(Stop, 1u);
                break;
            }
            High = max(First, Second);
            Low = min(First, Second);
            if (atomicCAS(&Parents[High], 0u, Low + 1u) == 0u) {
                break;
            }
            if (Link64SharedLoad(Stop) != 0) {
                break;
            }
        }
    }
}

template<PERFECT_HASH_HASH_FUNCTION_ID HashId, PhCuGraphLayout Layout>
GLOBAL
VOID
Link64ScreenKernel(
    _In_ const __grid_constant__ LINK64_SHAPE Shape,
    _In_ ULONG NumberOfKeys,
    _In_ ULONG NumberOfVertices,
    _In_reads_(NumberOfKeys) const ULONG *Keys,
    _In_ const ULONG *SeedTable,
    _Out_ ULONG *Verdicts,
    _Inout_ PPH_CU_LINK64_STATUS Status
    )
{
    extern __shared__ uint32_t Link64ScreenParents[];
    __shared__ uint32_t Stop;
    constexpr ULONG LayoutId = (
        Layout == PhCuGraphLayout::FastRange ?
            PH_CU_LINK64_LAYOUT_FAST_RANGE :
        Layout == PhCuGraphLayout::BipartitePow2 ?
            PH_CU_LINK64_LAYOUT_BIPARTITE_POW2 :
            PH_CU_LINK64_LAYOUT_CLASSIC_POW2
    );
    const ULONG *Row = SeedTable +
                       (SIZE_T)blockIdx.x * PH_CU_LINK64_MAX_SEEDS;
    GRAPH_SEEDS GraphSeeds = {};
    bool SeedsFit;
    ULONG Index;

    for (Index = 0; Index < PH_CU_LINK64_MAX_SEEDS; Index++) {
        GraphSeeds.Seeds[Index] = Row[Index];
    }

    //
    // The seeds of a screen are only known here.  A candidate whose seeds
    // do not fit the layout could index past the block's storage, and a
    // solve would refuse it, so it loses without being tested.  Every
    // thread of the block reaches the same decision.
    //

    SeedsFit = Link64SeedsFitLayout(HashId, LayoutId, NumberOfVertices,
                                    Shape.Bank1Vertices, GraphSeeds.Seeds);
    if (SeedsFit) {
        Link64ScreenBlock<HashId, Layout, LINK64_SHAPE>(
            &Shape, NumberOfKeys, NumberOfVertices, Keys, GraphSeeds,
            Link64ScreenParents, &Stop);
        __syncthreads();
    }

    //
    // The status block starts cleared.  Keep the complement of the lowest
    // acyclic candidate, so zero still means that no candidate won.
    //

    if (threadIdx.x == 0) {
        const bool Acyclic = SeedsFit && Stop == 0;

        Verdicts[blockIdx.x] = Acyclic;
        if (Acyclic) {
            atomicMax((unsigned int *)&Status->Winner, ~blockIdx.x);
        }
    }
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab filetype=cuda formatoptions=croql   :

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    AlgebraicRot31.h

Abstract:

    Lock-free affine union-find for the Rot31 family.  The CPU solver, the
    CUDA solver and the concurrency checker all compile this one protocol.
    Define PH_ROT31_INLINE, the function qualifiers, before inclusion.

    Two primitives access the words:

        PH_ROT31_LOAD64(Address)                Read a 64-bit word.
        PH_ROT31_CAS64(Address, Old, New)       Strong compare and swap.
                                                Returns the value read.

    Threads that share the words must use atomic operations on the whole
    word for both.  This header supplies them as PH_ROT31_ATOMIC_LOAD64 and
    PH_ROT31_ATOMIC_CAS64 and uses them unless the includer defines its own
    pair first.  Relaxed ordering is enough.  A word carries its whole
    fact, no other storage is published through it, and a failed swap of
    an open root returns the word that replaced it.  A solver whose words
    are private to one thread may define plain versions.

    Each vertex owns one 64-bit word:

        Parent:28 | Shift:5 | Offset:31

    A link word states G[Vertex] = 2^Shift * G[Parent] + Offset (mod P)
    with Shift in [0, 30].  A root names itself as its parent.  An open
    root has a zero Shift and Offset.  A pinned root has Shift 31 and
    carries its fixed value in Offset.

    A root makes exactly one transition, with a single compare and swap:

        open root -> link      Its component joined another.
        open root -> pinned    A cycle fixed the value of the root.

    A link never becomes a root again and a pinned root never changes.
    Since both transitions swap the same word, a link and a pin can never
    both succeed.  No pin can be lost or need translating to another root.

    Two open roots link the larger index below the smaller.  An open root
    may link below a pinned root of any index.  Every parent chain thus
    descends by index, then takes at most one step up to a pinned root,
    which has no parent.  Parent chains cannot form a cycle.

    Every stored word states a fact implied by the edges inserted so far.
    Path splitting replaces a link with the composition of two such facts,
    so any interleaving of finds leaves every word valid.

    The root of an unpinned component is its smallest vertex.  Resolution
    assigns that root zero.  The final table therefore depends only on the
    edges and never on the schedule.

--*/

#ifndef PERFECT_HASH_ALGEBRAIC_ROT31_H
#define PERFECT_HASH_ALGEBRAIC_ROT31_H

#include <PerfectHash/PerfectHashAlgebraic.h>

#if !defined(PH_ROT31_INLINE)
#error Define PH_ROT31_INLINE before including AlgebraicRot31.h.
#endif

//
// Atomic word access.  CUDA device code uses the relaxed device-scope
// built-ins when the compiler has them and the atomic functions otherwise.
// Host code uses the compiler's atomic built-ins.
//

#if defined(__CUDACC__)

#if defined(__CUDACC_DEVICE_ATOMIC_BUILTINS__) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600 && \
    !defined(PH_ALGEBRAIC_NO_DEVICE_ATOMIC_BUILTINS)
#define PH_ALGEBRAIC_DEVICE_ATOMIC_BUILTINS 1
#define PH_ROT31_ATOMIC_LOAD64(Address)          \
    __nv_atomic_load_n((Address),                \
                       __NV_ATOMIC_RELAXED,      \
                       __NV_THREAD_SCOPE_DEVICE)
#else
#define PH_ALGEBRAIC_DEVICE_ATOMIC_BUILTINS 0
#define PH_ROT31_ATOMIC_LOAD64(Address)                          \
    ((uint64_t)atomicAdd((unsigned long long *)(Address), 0ull))
#endif

#define PH_ROT31_ATOMIC_CAS64(Address, Old, New)          \
    ((uint64_t)atomicCAS((unsigned long long *)(Address), \
                         (unsigned long long)(Old),       \
                         (unsigned long long)(New)))

#elif defined(__GNUC__) || defined(__clang__)

PH_ROT31_INLINE
uint64_t
PhRot31AtomicCompareAndSwap64(
    _Inout_ uint64_t *Address,
    _In_ uint64_t Expected,
    _In_ uint64_t Desired
    )
{
    (void)__atomic_compare_exchange_n(Address,
                                      &Expected,
                                      Desired,
                                      0,
                                      __ATOMIC_RELAXED,
                                      __ATOMIC_RELAXED);
    return Expected;
}

#define PH_ROT31_ATOMIC_LOAD64(Address)          \
    __atomic_load_n((Address), __ATOMIC_RELAXED)
#define PH_ROT31_ATOMIC_CAS64(Address, Old, New)           \
    PhRot31AtomicCompareAndSwap64((Address), (Old), (New))

#endif

#if !defined(PH_ROT31_LOAD64) && !defined(PH_ROT31_CAS64)
#if !defined(PH_ROT31_ATOMIC_LOAD64)
#error Define PH_ROT31_LOAD64 and PH_ROT31_CAS64 for this compiler.
#endif
#define PH_ROT31_LOAD64(Address) PH_ROT31_ATOMIC_LOAD64(Address)
#define PH_ROT31_CAS64(Address, Old, New)          \
    PH_ROT31_ATOMIC_CAS64((Address), (Old), (New))
#endif

#define PH_ROT31_PARENT_SHIFT 36
#define PH_ROT31_SHIFT_SHIFT 31
#define PH_ROT31_SHIFT_MASK 31u
#define PH_ROT31_PINNED 31u

//
// The outcome of inserting one edge.
//

typedef enum _PH_ROT31_EDGE_RESULT {
    PhRot31EdgeLinked = 0,
    PhRot31EdgeRedundant = 1,
    PhRot31EdgePinned = 2,
    PhRot31EdgeChecked = 3,
    PhRot31EdgeInconsistent = 4
} PH_ROT31_EDGE_RESULT;

//
// G[Vertex] = 2^Shift * G[Root] + Offset.  Pinned and PinnedValue describe
// the root word as last read.
//

typedef struct _PH_ROT31_PATH {
    uint32_t Root;
    uint32_t Shift;
    uint32_t Offset;
    uint32_t Pinned;
    uint32_t PinnedValue;
} PH_ROT31_PATH, *PPH_ROT31_PATH;

PH_ROT31_INLINE
uint64_t
PhRot31PackWord(
    _In_ uint32_t Parent,
    _In_ uint32_t Shift,
    _In_ uint32_t Offset
    )
{
    return ((uint64_t)Parent << PH_ROT31_PARENT_SHIFT) |
           ((uint64_t)Shift << PH_ROT31_SHIFT_SHIFT) |
           (uint64_t)Offset;
}

PH_ROT31_INLINE
uint32_t
PhRot31WordParent(
    _In_ uint64_t Word
    )
{
    return (uint32_t)(Word >> PH_ROT31_PARENT_SHIFT);
}

PH_ROT31_INLINE
uint32_t
PhRot31WordShift(
    _In_ uint64_t Word
    )
{
    return (uint32_t)(Word >> PH_ROT31_SHIFT_SHIFT) & PH_ROT31_SHIFT_MASK;
}

PH_ROT31_INLINE
uint32_t
PhRot31WordOffset(
    _In_ uint64_t Word
    )
{
    return (uint32_t)Word & PH_ALGEBRAIC_MERSENNE31;
}

//
// Exponent arithmetic modulo 31, the order of two modulo P.
//

PH_ROT31_INLINE
uint32_t
PhRot31AddShift(
    _In_ uint32_t Left,
    _In_ uint32_t Right
    )
{
    uint32_t Sum = Left + Right;

    return (Sum >= 31 ? Sum - 31 : Sum);
}

PH_ROT31_INLINE
uint32_t
PhRot31SubShift(
    _In_ uint32_t Left,
    _In_ uint32_t Right
    )
{
    return (Left >= Right ? Left - Right : Left + 31 - Right);
}

//
// The inverse of 2^Shift - 1 modulo P for Shift in [1, 30].  Entry zero is
// unused: a cycle with no net rotation has nothing to invert.
//

PH_ROT31_INLINE
uint32_t
PhRot31InverseOfPowerMinusOne(
    _In_ uint32_t Shift
    )
{
    static const uint32_t Inverses[31] = {
        0x00000000u, 0x00000001u, 0x55555555u, 0x6db6db6du,
        0x11111111u, 0x7bdef7bdu, 0x7df7df7du, 0x12244891u,
        0x01010101u, 0x08844221u, 0x7fdff7fdu, 0x556aad55u,
        0x29529529u, 0x25292949u, 0x5b6d6db5u, 0x7ffefffdu,
        0x00010001u, 0x24929249u, 0x5ad6d6b5u, 0x56ad6ad5u,
        0x2a9552a9u, 0x00200801u, 0x777bbdddu, 0x7efefefdu,
        0x6ddbb76du, 0x02082081u, 0x04210841u, 0x6eeeeeedu,
        0x12492491u, 0x2aaaaaa9u, 0x7ffffffdu
    };

    return Inverses[Shift];
}

//
// Walk to the root, composing the affine maps along the way.  Each step
// tries to repoint the vertex behind it at its grandparent.  A failed
// swap means another thread changed that word.  It needs no retry.
//

PH_ROT31_INLINE
PH_ROT31_PATH
PhRot31Find(
    _Inout_ uint64_t *Words,
    _In_ uint32_t Vertex
    )
{
    PH_ROT31_PATH Path;
    uint64_t Word;
    uint64_t ParentWord;
    uint64_t Compressed;
    uint32_t Current = Vertex;
    uint32_t Parent;
    uint32_t Grandparent;
    uint32_t Shift = 0;
    uint32_t Offset = 0;
    uint32_t LinkShift;
    uint32_t LinkOffset;

    Word = PH_ROT31_LOAD64(&Words[Current]);

    for (;;) {
        Parent = PhRot31WordParent(Word);
        if (Parent == Current) {
            break;
        }

        LinkShift = PhRot31WordShift(Word);
        LinkOffset = PhRot31WordOffset(Word);
        ParentWord = PH_ROT31_LOAD64(&Words[Parent]);
        Grandparent = PhRot31WordParent(ParentWord);

        if (Grandparent != Parent) {

            //
            // G[Current] = 2^LinkShift * G[Parent] + LinkOffset and the
            // parent word relates G[Parent] to G[Grandparent].
            //

            Compressed = PhRot31PackWord(
                Grandparent,
                PhRot31AddShift(LinkShift, PhRot31WordShift(ParentWord)),
                PhAlgebraicAddP(
                    PhAlgebraicRot31(PhRot31WordOffset(ParentWord),
                                     LinkShift),
                    LinkOffset
                )
            );
            (void)PH_ROT31_CAS64(&Words[Current], Word, Compressed);
        }

        //
        // G[Vertex] = 2^Shift * G[Current] + Offset.  Extend it to Parent.
        //

        Offset = PhAlgebraicAddP(PhAlgebraicRot31(LinkOffset, Shift), Offset);
        Shift = PhRot31AddShift(Shift, LinkShift);
        Current = Parent;
        Word = ParentWord;
    }

    Path.Root = Current;
    Path.Shift = Shift;
    Path.Offset = Offset;
    Path.Pinned = (PhRot31WordShift(Word) == PH_ROT31_PINNED);
    Path.PinnedValue = PhRot31WordOffset(Word);
    return Path;
}

//
// Insert the edge 2^Rotation * G[Vertex1] - G[Vertex2] = Target.  Loop
// until one swap succeeds or the words read already decide the edge.
// PhRot31EdgeInconsistent means the edges inserted so far have no solution.
//

PH_ROT31_INLINE
PH_ROT31_EDGE_RESULT
PhRot31AddEdge(
    _Inout_ uint64_t *Words,
    _In_ uint32_t Vertex1,
    _In_ uint32_t Vertex2,
    _In_ uint32_t Rotation,
    _In_ uint32_t Target
    )
{
    PH_ROT31_PATH Path1;
    PH_ROT31_PATH Path2;
    uint64_t OpenWord;
    uint64_t NewWord;
    uint64_t OldWord;
    uint32_t LeftShift;
    uint32_t LeftOffset;
    uint32_t Constant;
    uint32_t NetShift;
    uint32_t PinValue;
    uint32_t Root;
    uint32_t Left;
    uint32_t Child;
    uint32_t ChildIsFirst;

    for (;;) {
        Path1 = PhRot31Find(Words, Vertex1);
        Path2 = PhRot31Find(Words, Vertex2);

        //
        // Substitute both paths.  With R1 and R2 the root values,
        //
        //   2^LeftShift * R1 - 2^Path2.Shift * R2 = Constant.
        //

        LeftShift = PhRot31AddShift(Rotation, Path1.Shift);
        LeftOffset = PhAlgebraicRot31(Path1.Offset, Rotation);
        Constant = PhAlgebraicSubP(
            PhAlgebraicAddP(Target, Path2.Offset),
            LeftOffset
        );

        if (Path1.Root == Path2.Root) {

            //
            // The edge closes a cycle.
            //
            //   2^Path2.Shift * (2^NetShift - 1) * R = Constant.
            //
            // With no net rotation the root cancels.  The edge is then
            // redundant when Constant is zero and a contradiction
            // otherwise, so a single cycle can fail a seed.  Any other
            // cycle fixes the root at one value.
            //

            Root = Path1.Root;
            NetShift = PhRot31SubShift(LeftShift, Path2.Shift);
            if (NetShift == 0) {
                return (Constant == 0 ?
                        PhRot31EdgeRedundant : PhRot31EdgeInconsistent);
            }

            PinValue = PhAlgebraicRot31(
                PhAlgebraicMulP(Constant,
                                PhRot31InverseOfPowerMinusOne(NetShift)),
                PhRot31SubShift(0, Path2.Shift)
            );

            if (Path1.Pinned || Path2.Pinned) {
                Left = (Path1.Pinned ?
                        Path1.PinnedValue : Path2.PinnedValue);
                return (Left == PinValue ?
                        PhRot31EdgeChecked : PhRot31EdgeInconsistent);
            }

            OpenWord = PhRot31PackWord(Root, 0, 0);
            NewWord = PhRot31PackWord(Root, PH_ROT31_PINNED, PinValue);
            OldWord = PH_ROT31_CAS64(&Words[Root], OpenWord, NewWord);
            if (OldWord == OpenWord) {
                return PhRot31EdgePinned;
            }

            if (PhRot31WordParent(OldWord) == Root) {

                //
                // Another cycle pinned this root first.  The two agree
                // only when they fix the same value.
                //

                return (PhRot31WordOffset(OldWord) == PinValue ?
                        PhRot31EdgeChecked : PhRot31EdgeInconsistent);
            }

            //
            // The root joined another component.  Start again.
            //

            continue;
        }

        if (Path1.Pinned && Path2.Pinned) {

            //
            // Both components are fixed.  The edge either holds or not.
            //

            Left = PhAlgebraicSubP(
                PhAlgebraicRot31(Path1.PinnedValue, LeftShift),
                PhAlgebraicRot31(Path2.PinnedValue, Path2.Shift)
            );
            return (Left == Constant ?
                    PhRot31EdgeChecked : PhRot31EdgeInconsistent);
        }

        //
        // Pick the open root to link.  A pinned root must stay a root.
        //

        if (Path1.Pinned) {
            ChildIsFirst = 0;
        } else if (Path2.Pinned) {
            ChildIsFirst = 1;
        } else {
            ChildIsFirst = (Path1.Root > Path2.Root);
        }

        if (ChildIsFirst) {

            //
            // R1 = 2^(Path2.Shift - LeftShift) * R2
            //      + 2^-LeftShift * Constant.
            //

            Child = Path1.Root;
            NewWord = PhRot31PackWord(
                Path2.Root,
                PhRot31SubShift(Path2.Shift, LeftShift),
                PhAlgebraicRot31(Constant, PhRot31SubShift(0, LeftShift))
            );
        } else {

            //
            // R2 = 2^(LeftShift - Path2.Shift) * R1
            //      - 2^-Path2.Shift * Constant.
            //

            Child = Path2.Root;
            NewWord = PhRot31PackWord(
                Path1.Root,
                PhRot31SubShift(LeftShift, Path2.Shift),
                PhAlgebraicRot31(PhAlgebraicSubP(0, Constant),
                                 PhRot31SubShift(0, Path2.Shift))
            );
        }

        OpenWord = PhRot31PackWord(Child, 0, 0);
        OldWord = PH_ROT31_CAS64(&Words[Child], OpenWord, NewWord);
        if (OldWord == OpenWord) {
            return PhRot31EdgeLinked;
        }
    }
}

//
// The final value of a vertex.  Call only after every edge is inserted.
//

PH_ROT31_INLINE
uint32_t
PhRot31Resolve(
    _Inout_ uint64_t *Words,
    _In_ uint32_t Vertex
    )
{
    PH_ROT31_PATH Path;
    uint32_t RootValue;

    Path = PhRot31Find(Words, Vertex);
    RootValue = (Path.Pinned ? Path.PinnedValue : 0);
    return PhAlgebraicAddP(PhAlgebraicRot31(RootValue, Path.Shift),
                           Path.Offset);
}

#endif // PERFECT_HASH_ALGEBRAIC_ROT31_H

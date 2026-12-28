/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    AlgebraicTwoEq64.h

Abstract:

    Peeling state and bucket algebra shared by the CPU and CUDA TwoEq64
    solvers.  Define PH_TWOEQ64_INLINE before inclusion.

    Each bucket accumulates three power sums over its remaining edges.

        CountSum    Low word: the number of edges.  High word: the sum of
                    their ordinals modulo 2^32.
        SumSquares  The sum of their squared ordinals modulo 2^64.

    Adding or removing an edge is a pair of commutative 64-bit additions.
    A bucket of degree one yields its edge directly.  For degree two,
    Newton's identity 2 * (E1^2 + E2^2) - (E1 + E2)^2 = (E1 - E2)^2 yields
    both edges without an adjacency list.  Ordinals stay below 2^31, so the
    low sum cannot wrap at degree two and the discriminant is below 2^62.

    Peeling alternates between the two banks.  Every edge joins one bucket
    in each bank, so buckets peeled in the same half-wave share no edge and
    never modify each other.  Each half-wave only reads its own bank and
    only issues atomic additions to the other bank.

    A peeled bucket replaces its sums with a record.  The low word of
    CountSum holds PH_TWOEQ64_PEELED and the half-wave.  SumSquares holds
    both edge ordinals.  The count cannot reach bit 31.

    Assignment replays the half-waves in reverse.  A bucket of degree one
    takes B = 0.  A bucket of degree two solves a 2x2 system, which needs
    distinct slopes.  A bucket of degree two with equal slopes waits until
    a neighbor takes one of its edges.  If none does, the seed fails.  An
    empty 3-core is thus necessary for peeling and not sufficient.

--*/

#ifndef PERFECT_HASH_ALGEBRAIC_TWOEQ64_H
#define PERFECT_HASH_ALGEBRAIC_TWOEQ64_H

#include <PerfectHash/PerfectHashAlgebraic.h>

#if !defined(PH_TWOEQ64_INLINE)
#error Define PH_TWOEQ64_INLINE before including AlgebraicTwoEq64.h.
#endif

#define PH_TWOEQ64_PEELED 0x80000000u
#define PH_TWOEQ64_NO_EDGE 0xffffffffu

typedef struct _PH_TWOEQ64_STATE {
    uint64_t CountSum;
    uint64_t SumSquares;
} PH_TWOEQ64_STATE, *PPH_TWOEQ64_STATE;

//
// The two additions that insert an edge.  Negate both to remove it.
//

PH_TWOEQ64_INLINE
uint64_t
PhTwoEq64CountSumDelta(
    _In_ uint32_t Edge
    )
{
    return ((uint64_t)Edge << 32) + 1;
}

PH_TWOEQ64_INLINE
uint64_t
PhTwoEq64SumSquaresDelta(
    _In_ uint32_t Edge
    )
{
    return (uint64_t)Edge * Edge;
}

//
// Recover the smaller and larger ordinal of a bucket of degree two.  The
// floating point estimate is within one of the exact root.
//

PH_TWOEQ64_INLINE
void
PhTwoEq64DecodePair(
    _In_ uint32_t Sum,
    _In_ uint64_t SumSquares,
    _Out_ uint32_t *Edge1,
    _Out_ uint32_t *Edge2
    )
{
    uint64_t Discriminant;
    uint64_t Root;

    Discriminant = 2 * SumSquares - (uint64_t)Sum * Sum;
    Root = (uint64_t)sqrt((double)Discriminant);

    while (Root * Root > Discriminant) {
        Root--;
    }

    while ((Root + 1) * (Root + 1) <= Discriminant) {
        Root++;
    }

    *Edge1 = (uint32_t)((Sum - Root) >> 1);
    *Edge2 = (uint32_t)((Sum + Root) >> 1);
}

//
// What an edge requires of its owning bucket once the other bucket is
// final:  A + Slope * B = Target - Other.A - Slope * Other.B.
//

PH_TWOEQ64_INLINE
uint32_t
PhTwoEq64Residual(
    _In_ uint32_t Target,
    _In_ uint32_t Slope,
    _In_ PH_TWOEQ64_BUCKET Other
    )
{
    return PhAlgebraicSubP(
        PhAlgebraicSubP(Target, Other.A),
        PhAlgebraicMulP(Slope, Other.B)
    );
}

PH_TWOEQ64_INLINE
PH_TWOEQ64_BUCKET
PhTwoEq64SolveOne(
    _In_ uint32_t Residual
    )
{
    PH_TWOEQ64_BUCKET Bucket;

    Bucket.A = Residual;
    Bucket.B = 0;
    return Bucket;
}

//
// Solve A + Slope1 * B = Residual1 and A + Slope2 * B = Residual2.  The
// slopes differ.
//

PH_TWOEQ64_INLINE
PH_TWOEQ64_BUCKET
PhTwoEq64SolveTwo(
    _In_ uint32_t Residual1,
    _In_ uint32_t Slope1,
    _In_ uint32_t Residual2,
    _In_ uint32_t Slope2
    )
{
    PH_TWOEQ64_BUCKET Bucket;

    Bucket.B = PhAlgebraicMulP(
        PhAlgebraicSubP(Residual1, Residual2),
        PhAlgebraicInverseP(PhAlgebraicSubP(Slope1, Slope2))
    );
    Bucket.A = PhAlgebraicSubP(Residual1,
                               PhAlgebraicMulP(Slope1, Bucket.B));
    return Bucket;
}

#endif // PERFECT_HASH_ALGEBRAIC_TWOEQ64_H

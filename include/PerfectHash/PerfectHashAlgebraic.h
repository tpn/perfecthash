/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashAlgebraic.h

Abstract:

    Two order-preserving perfect hash families over the Mersenne prime
    P = 2^31 - 1.  Both read two independent table elements per lookup and
    return the input ordinal of a build key.  A key outside the build set
    returns an arbitrary value below P.  Neither family establishes
    membership.

    Rot31 stores one 32-bit residue per vertex of a bipartite graph.  A key
    selects a vertex in each bank and a rotation K in [1, 30].  A circular
    31-bit left rotation by K multiplies a residue by 2^K modulo P, so

        Index = Rot31(Table[Vertex1], K) - Table[Vertex2]    (mod P)

    Every path between two vertices composes to an affine map with a power
    of two multiplier.  A cycle whose net rotation is not a multiple of 31
    therefore fixes its component at one value instead of making the graph
    unsolvable.  Further cycles in that component must agree with the
    value.  A cycle with no net rotation is redundant when its residual is
    zero and a contradiction otherwise, so a single cycle can fail a seed.
    If net rotations were uniform, that would be about one cycle in 31.
    Two parallel edges draw the same rotation with probability 1/30.

    TwoEq64 stores a pair of residues (A, B) per bucket in one aligned
    64-bit word, with A in the low half.  A key selects a bucket in each
    bank and a slope S below 2^SlopeBits, so

        Index = (A1 + A2) + S * (B1 + B2)                    (mod P)

    A bucket holds two unknowns.  It can absorb two keys with distinct
    slopes.  Construction peels buckets of degree one and two.  The table
    needs 0.70 buckets (44.8 bits) per key at the default ratio or
    0.625 buckets (40 bits) at 1.25 cells per key. Both use 16-bit
    slopes by default.

    Lookups use one 64-bit multiply-mix, two multiply-high range reductions
    and no integer division. The inline lookups work in C, C++ and
    CUDA device code. The builders and batch routines run on the host.

    Limits.  Rot31 supports up to 2^28 - 1 vertices.  TwoEq64 supports up
    to 2^31 - 2 keys.  Keys must be distinct.

--*/

#ifndef PERFECT_HASH_ALGEBRAIC_H
#define PERFECT_HASH_ALGEBRAIC_H

#include <stddef.h>
#include <stdint.h>
#ifdef _WIN32
#include <sal.h>
#else
#include "no_sal2.h"
#endif

#if defined(__CUDACC__)
#define PH_ALGEBRAIC_INLINE __host__ __device__ __forceinline__
#elif defined(_MSC_VER)
#define PH_ALGEBRAIC_INLINE static __forceinline
#else
#define PH_ALGEBRAIC_INLINE static inline __attribute__((always_inline))
#endif

#ifdef __cplusplus
extern "C" {
#endif

//
// The modulus, the largest supported sizes and the default geometry.  A
// ratio counts 32-bit cells per key across both banks.
//

#define PH_ALGEBRAIC_MERSENNE31 0x7fffffffu
#define PH_ALGEBRAIC_ROT31_MAX_VERTICES 0x0fffffffu
#define PH_ALGEBRAIC_TWOEQ64_MAX_KEYS 0x7ffffffeu
#define PH_ALGEBRAIC_ROT31_DEFAULT_CELLS_PER_KEY 2.10
#define PH_ALGEBRAIC_TWOEQ64_DEFAULT_CELLS_PER_KEY 1.40
#define PH_ALGEBRAIC_TWOEQ64_COMPACT_CELLS_PER_KEY 1.25
#define PH_ALGEBRAIC_TWOEQ64_DEFAULT_SLOPE_BITS 16u
#define PH_ALGEBRAIC_TWOEQ64_MAX_SLOPE_BITS 16u
#define PH_ALGEBRAIC_DEFAULT_MAX_ATTEMPTS 64u
#define PH_ALGEBRAIC_MINIMUM_BANK_SIZE 4u

//
// The most bytes any solver allocates per vertex or bucket.
//

#define PH_ALGEBRAIC_MAX_ELEMENT_SIZE 16u

typedef enum _PH_ALGEBRAIC_FAMILY {
    PhAlgebraicFamilyInvalid = 0,
    PhAlgebraicFamilyRot31 = 1,
    PhAlgebraicFamilyTwoEq64 = 2
} PH_ALGEBRAIC_FAMILY;

typedef enum _PH_ALGEBRAIC_STATUS {
    PhAlgebraicSuccess = 0,
    PhAlgebraicInvalidArgument = 1,
    PhAlgebraicOutOfMemory = 2,
    PhAlgebraicDuplicateKeys = 3,
    PhAlgebraicNoSolution = 4,
    PhAlgebraicRuntimeError = 5,
    PhAlgebraicInvariantFailed = 6
} PH_ALGEBRAIC_STATUS;

//
// The two residues of a TwoEq64 bucket.  The table stores each bucket as
// one uint64_t with A in the low half, so a lookup reads a bucket with a
// single aligned 64-bit load on any byte order.
//

typedef struct _PH_TWOEQ64_BUCKET {
    uint32_t A;
    uint32_t B;
} PH_TWOEQ64_BUCKET, *PPH_TWOEQ64_BUCKET;

//
// Non-owning lookup views.  Pass them by value.  The second bank follows
// the first in the same allocation.
//

typedef struct _PH_ROT31_VIEW {
    const uint32_t *Table;
    uint64_t Seed;
    uint32_t Vertices1;
    uint32_t Vertices2;
} PH_ROT31_VIEW, *PPH_ROT31_VIEW;

typedef struct _PH_TWOEQ64_VIEW {
    const uint64_t *Table;
    uint64_t Seed;
    uint32_t Buckets1;
    uint32_t Buckets2;
    uint32_t SlopeShift;
    uint32_t Reserved;
} PH_TWOEQ64_VIEW, *PPH_TWOEQ64_VIEW;

//
// The hashed form of a key.  Vertex2 already includes the first bank.
// Third supplies the rotation or the slope.
//

typedef struct _PH_ALGEBRAIC_EDGE {
    uint32_t Vertex1;
    uint32_t Vertex2;
    uint32_t Third;
} PH_ALGEBRAIC_EDGE, *PPH_ALGEBRAIC_EDGE;

//
// Whether Count elements of ElementSize bytes fit in Limit bytes.  The
// geometry passes SIZE_MAX, so no later byte count can wrap a narrow
// size_t.
//

PH_ALGEBRAIC_INLINE
int
PhAlgebraicByteCountFits(
    _In_ uint64_t Count,
    _In_ uint64_t ElementSize,
    _In_ uint64_t Limit
    )
{
    return ElementSize != 0 && Count <= Limit / ElementSize;
}

//
// Arithmetic modulo P on residues in [0, P).  Both corrections are
// masks, not branches.  A lookup subtracts two table values whose order
// is random, and a host branch on it would mispredict half the time.
//

PH_ALGEBRAIC_INLINE
uint32_t
PhAlgebraicAddP(
    _In_ uint32_t Left,
    _In_ uint32_t Right
    )
{
    uint32_t Sum = Left + Right;
    uint32_t Reduced = Sum - PH_ALGEBRAIC_MERSENNE31;

    //
    // Reduced wraps, setting bit 31, exactly when Sum < P.
    //

    return Reduced + (PH_ALGEBRAIC_MERSENNE31 & (0u - (Reduced >> 31)));
}

PH_ALGEBRAIC_INLINE
uint32_t
PhAlgebraicSubP(
    _In_ uint32_t Left,
    _In_ uint32_t Right
    )
{
    uint32_t Difference = Left - Right;

    //
    // Difference wraps, setting bit 31, exactly when Left < Right.
    //

    return Difference +
           (PH_ALGEBRAIC_MERSENNE31 & (0u - (Difference >> 31)));
}

//
// Multiply by 2^Shift.  Shift is in [0, 30].  The masked right shift is
// defined for a zero rotation.
//

PH_ALGEBRAIC_INLINE
uint32_t
PhAlgebraicRot31(
    _In_ uint32_t Value,
    _In_ uint32_t Shift
    )
{
    return ((Value << Shift) | (Value >> (31 - Shift))) &
           PH_ALGEBRAIC_MERSENNE31;
}

//
// Reduce a value below 2^62 + 2^32.
//

PH_ALGEBRAIC_INLINE
uint32_t
PhAlgebraicReduceP(
    _In_ uint64_t Value
    )
{
    uint64_t Folded;
    uint32_t Result;

    Folded = (Value & PH_ALGEBRAIC_MERSENNE31) + (Value >> 31);
    Result = (uint32_t)(Folded & PH_ALGEBRAIC_MERSENNE31) +
             (uint32_t)(Folded >> 31);
    return (Result >= PH_ALGEBRAIC_MERSENNE31 ?
            Result - PH_ALGEBRAIC_MERSENNE31 : Result);
}

PH_ALGEBRAIC_INLINE
uint32_t
PhAlgebraicMulP(
    _In_ uint32_t Left,
    _In_ uint32_t Right
    )
{
    return PhAlgebraicReduceP((uint64_t)Left * Right);
}

//
// Invert a nonzero residue with Fermat's little theorem.  The exponent
// P - 2 is 2^31 - 3.
//

PH_ALGEBRAIC_INLINE
uint32_t
PhAlgebraicInverseP(
    _In_ uint32_t Value
    )
{
    uint32_t Result = 1;
    uint32_t Base = Value;
    uint32_t Exponent = PH_ALGEBRAIC_MERSENNE31 - 2;

    while (Exponent != 0) {
        if (Exponent & 1) {
            Result = PhAlgebraicMulP(Result, Base);
        }
        Base = PhAlgebraicMulP(Base, Base);
        Exponent >>= 1;
    }

    return Result;
}

//
// Hashing.  The mixer is the SplitMix64 finalizer.  The two halves of its
// output select the vertices.  A third multiply decorrelates the rotation
// or slope from both vertex selections.
//

PH_ALGEBRAIC_INLINE
uint64_t
PhAlgebraicMix64(
    _In_ uint64_t Key,
    _In_ uint64_t Seed
    )
{
    uint64_t Mixed = Key + Seed;

    Mixed = (Mixed ^ (Mixed >> 30)) * 0xbf58476d1ce4e5b9ull;
    Mixed = (Mixed ^ (Mixed >> 27)) * 0x94d049bb133111ebull;
    return Mixed ^ (Mixed >> 31);
}

PH_ALGEBRAIC_INLINE
PH_ALGEBRAIC_EDGE
PhAlgebraicHashKey(
    _In_ uint64_t Key,
    _In_ uint64_t Seed,
    _In_ uint32_t Size1,
    _In_ uint32_t Size2
    )
{
    PH_ALGEBRAIC_EDGE Edge;
    uint64_t Mixed = PhAlgebraicMix64(Key, Seed);

    Edge.Vertex1 = (uint32_t)(((Mixed >> 32) * Size1) >> 32);
    Edge.Vertex2 = Size1 +
                   (uint32_t)(((Mixed & 0xffffffffull) * Size2) >> 32);
    Edge.Third = (uint32_t)((Mixed * 0x9e3779b97f4a7c15ull) >> 32);
    return Edge;
}

//
// Map the third hash word onto a rotation in [1, 30].
//

PH_ALGEBRAIC_INLINE
uint32_t
PhRot31ShiftFromThird(
    _In_ uint32_t Third
    )
{
    return 1 + (uint32_t)(((uint64_t)Third * 30) >> 32);
}

PH_ALGEBRAIC_INLINE
uint64_t
PhAlgebraicSeedForAttempt(
    _In_ uint64_t BaseSeed,
    _In_ uint32_t Attempt
    )
{
    return PhAlgebraicMix64(BaseSeed + Attempt, 0x9e3779b97f4a7c15ull);
}

//
// Lookups.  The two table reads are independent of each other.
//

PH_ALGEBRAIC_INLINE
uint32_t
PhRot31Index(
    _In_ PH_ROT31_VIEW View,
    _In_ uint64_t Key
    )
{
    PH_ALGEBRAIC_EDGE Edge;
    uint32_t Value1;
    uint32_t Value2;

    Edge = PhAlgebraicHashKey(Key, View.Seed, View.Vertices1, View.Vertices2);
    Value1 = View.Table[Edge.Vertex1];
    Value2 = View.Table[Edge.Vertex2];
    return PhAlgebraicSubP(
        PhAlgebraicRot31(Value1, PhRot31ShiftFromThird(Edge.Third)),
        Value2
    );
}

PH_ALGEBRAIC_INLINE
uint64_t
PhTwoEq64PackBucket(
    _In_ PH_TWOEQ64_BUCKET Bucket
    )
{
    return (uint64_t)Bucket.A | ((uint64_t)Bucket.B << 32);
}

PH_ALGEBRAIC_INLINE
PH_TWOEQ64_BUCKET
PhTwoEq64UnpackBucket(
    _In_ uint64_t Word
    )
{
    PH_TWOEQ64_BUCKET Bucket;

    Bucket.A = (uint32_t)Word;
    Bucket.B = (uint32_t)(Word >> 32);
    return Bucket;
}

//
// Combine two loaded buckets.  Every residue is below 2^31, so one 64-bit
// addition sums both halves without a carry between them.  Each sum stays
// below 2^32, the product below 2^48 and a single fold leaves a value
// below 2P.
//

PH_ALGEBRAIC_INLINE
uint32_t
PhTwoEq64Combine(
    _In_ uint64_t Word1,
    _In_ uint64_t Word2,
    _In_ uint32_t Slope
    )
{
    uint64_t Sums = Word1 + Word2;
    uint64_t Wide;
    uint32_t Result;

    Wide = (Sums & 0xffffffffull) + (uint64_t)Slope * (Sums >> 32);
    Result = (uint32_t)(Wide & PH_ALGEBRAIC_MERSENNE31) +
             (uint32_t)(Wide >> 31);
    return (Result >= PH_ALGEBRAIC_MERSENNE31 ?
            Result - PH_ALGEBRAIC_MERSENNE31 : Result);
}

PH_ALGEBRAIC_INLINE
uint32_t
PhTwoEq64Index(
    _In_ PH_TWOEQ64_VIEW View,
    _In_ uint64_t Key
    )
{
    PH_ALGEBRAIC_EDGE Edge;
    uint64_t Word1;
    uint64_t Word2;

    Edge = PhAlgebraicHashKey(Key, View.Seed, View.Buckets1, View.Buckets2);
    Word1 = View.Table[Edge.Vertex1];
    Word2 = View.Table[Edge.Vertex2];
    return PhTwoEq64Combine(Word1, Word2, Edge.Third >> View.SlopeShift);
}

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// Build options shared by PhAlgebraicBuild and PhCudaAlgebraicBuild.
//

typedef union _PH_ALGEBRAIC_BUILD_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Check that every input key maps to its ordinal after solving.
        // A mismatch fails the build with PhAlgebraicInvariantFailed.
        //

        uint32_t Verify:1;

        //
        // Unused bits must be zero, including on a table size query.
        //

        uint32_t Unused:31;
    };
} PH_ALGEBRAIC_BUILD_FLAGS, *PPH_ALGEBRAIC_BUILD_FLAGS;
typedef const PH_ALGEBRAIC_BUILD_FLAGS *PCPH_ALGEBRAIC_BUILD_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_ALGEBRAIC_BUILD_FLAGS) == sizeof(uint32_t),
    "PH_ALGEBRAIC_BUILD_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_ALGEBRAIC_BUILD_FLAGS) == sizeof(uint32_t),
    "PH_ALGEBRAIC_BUILD_FLAGS size mismatch."
);
#endif

PH_ALGEBRAIC_INLINE
int
IsValidPhAlgebraicBuildFlags(
    _In_ PCPH_ALGEBRAIC_BUILD_FLAGS Flags
    )
{
    return Flags != NULL && Flags->Unused == 0;
}

//
// Synchronous construction.  Zero-initialize the descriptor.  Set
// SizeOfStruct, Family, Keys, NumberOfKeys and KeySizeInBytes (4 or 8).
// Call with Table == NULL to receive TableSizeInBytes, Size1 and Size2.
// Then supply a disjoint buffer of that size, aligned to eight bytes.
// Align each key to its width. The caller owns both buffers throughout.
//
// Zero selects the default for CellsPerKey, SlopeBits and MaxAttempts.
// Attempt I uses PhAlgebraicSeedForAttempt(BaseSeed, I).  On success the
// descriptor holds the winning Seed and Attempts counts every seed tried.
// CellsPerKey is in [0.25, 64] and TwoEq64 accepts 1 to 16 slope bits.
// A smaller ratio or fewer slope bits can exhaust the attempt limit.
// FailedAttempts and Waves describe the search.  Ignore the table on
// failure.
//
// PinnedCycles counts the Rot31 components whose one cycle fixed their
// values.  It is informational.  The table is the same whatever order
// the keys are inserted in, but the count can differ by solver in the
// rare case where a component's second cycle happens to agree with its
// first.
//
// The table is uint32_t[Size1 + Size2] for Rot31 and
// uint64_t[Size1 + Size2] for TwoEq64.
//

typedef struct _PH_ALGEBRAIC_BUILD {
    uint32_t SizeOfStruct;
    uint32_t Family;
    const void *Keys;
    uint64_t NumberOfKeys;
    uint32_t KeySizeInBytes;
    PH_ALGEBRAIC_BUILD_FLAGS Flags;
    uint64_t BaseSeed;
    double CellsPerKey;
    uint32_t SlopeBits;
    uint32_t MaxAttempts;
    void *Table;
    size_t TableSizeInBytes;
    uint64_t Seed;
    uint32_t Size1;
    uint32_t Size2;
    uint32_t Attempts;
    uint32_t FailedAttempts;
    uint32_t Waves;
    uint32_t PinnedCycles;
} PH_ALGEBRAIC_BUILD, *PPH_ALGEBRAIC_BUILD;
typedef const PH_ALGEBRAIC_BUILD *PCPH_ALGEBRAIC_BUILD;

typedef int32_t PH_ALGEBRAIC_BUILD_ROUTINE(
    _Inout_ PPH_ALGEBRAIC_BUILD Build
    );

extern PH_ALGEBRAIC_BUILD_ROUTINE PhAlgebraicBuild;

//
// Resolve the geometry and table size for a request without building.
//

int32_t
PhAlgebraicGetGeometry(
    _Inout_ PPH_ALGEBRAIC_BUILD Build
    );

//
// Check that every key maps to its own ordinal.  Returns PhAlgebraicSuccess
// or PhAlgebraicInvariantFailed for a complete build, or
// PhAlgebraicInvalidArgument for an invalid descriptor.
//

int32_t
PhAlgebraicVerify(
    _In_ PPH_ALGEBRAIC_BUILD Build
    );

//
// Report PhAlgebraicDuplicateKeys if any key repeats, PhAlgebraicSuccess
// if all are distinct, or PhAlgebraicOutOfMemory.  Sorts a copy that widens
// every key to eight bytes.  A count whose copy cannot be sized is a
// PhAlgebraicInvalidArgument.
//

int32_t
PhAlgebraicCheckDistinctKeys(
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t NumberOfKeys
    );

//
// Batched host lookups.  The prefetch forms issue both table reads for a
// window of keys before combining them.
//

void
PhRot31IndexBatch32(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

void
PhRot31IndexBatch64(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

void
PhRot31IndexBatchPrefetch32(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

void
PhRot31IndexBatchPrefetch64(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

void
PhTwoEq64IndexBatch32(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

void
PhTwoEq64IndexBatch64(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

void
PhTwoEq64IndexBatchPrefetch32(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

void
PhTwoEq64IndexBatchPrefetch64(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

//
// Build a view from a completed descriptor.
//

PH_ALGEBRAIC_INLINE
PH_ROT31_VIEW
PhRot31MakeView(
    _In_ PCPH_ALGEBRAIC_BUILD Build,
    _In_ const void *Table
    )
{
    PH_ROT31_VIEW View;

    View.Table = (const uint32_t *)Table;
    View.Seed = Build->Seed;
    View.Vertices1 = Build->Size1;
    View.Vertices2 = Build->Size2;
    return View;
}

PH_ALGEBRAIC_INLINE
PH_TWOEQ64_VIEW
PhTwoEq64MakeView(
    _In_ PCPH_ALGEBRAIC_BUILD Build,
    _In_ const void *Table
    )
{
    PH_TWOEQ64_VIEW View;

    View.Table = (const uint64_t *)Table;
    View.Seed = Build->Seed;
    View.Buckets1 = Build->Size1;
    View.Buckets2 = Build->Size2;
    View.SlopeShift = 32 - Build->SlopeBits;
    View.Reserved = 0;
    return View;
}

#ifdef __cplusplus
}
#endif

//
// PERFECT_HASH_ALGEBRAIC_H
//

#endif

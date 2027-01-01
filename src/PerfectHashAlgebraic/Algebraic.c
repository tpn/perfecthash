/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Algebraic.c

Abstract:

    Host construction, verification and batched lookup for the Rot31 and
    TwoEq64 families declared in PerfectHashAlgebraic.h.

    Both solvers are sequential and deterministic.  They run the same
    protocol as the CUDA solvers, so a given key set and seed produce the
    same table on either.  Rot31 inserts every edge into the affine
    union-find of AlgebraicRot31.h with plain memory operations.  TwoEq64
    peels alternating banks as described in AlgebraicTwoEq64.h, visiting
    only the buckets that the previous half-wave changed.

--*/

#include <PerfectHash/PerfectHashAlgebraic.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

//
// A single thread needs no atomic operations.
//

static inline
uint64_t
PlainCompareAndSwap64(
    _Inout_ uint64_t *Address,
    _In_ uint64_t Expected,
    _In_ uint64_t Desired
    )
{
    uint64_t Old = *Address;

    if (Old == Expected) {
        *Address = Desired;
    }

    return Old;
}

#define PH_ROT31_INLINE static inline
#define PH_ROT31_LOAD64(Address) (*(Address))
#define PH_ROT31_CAS64(Address, Old, New)          \
    PlainCompareAndSwap64((Address), (Old), (New))
#include "AlgebraicRot31.h"

#define PH_TWOEQ64_INLINE static inline
#include "AlgebraicTwoEq64.h"

#if defined(__GNUC__) || defined(__clang__)
#define PH_ALGEBRAIC_PREFETCH(Address) __builtin_prefetch((Address), 0, 3)
#elif defined(_MSC_VER) && defined(_M_X64)
#define PH_ALGEBRAIC_PREFETCH(Address)                 \
    _mm_prefetch((const char *)(Address), _MM_HINT_T0)
#elif defined(_MSC_VER) && defined(_M_ARM64)
#define PH_ALGEBRAIC_PREFETCH(Address) __prefetch(Address)
#else
#define PH_ALGEBRAIC_PREFETCH(Address) ((void)(Address))
#endif

#define PH_ALGEBRAIC_PREFETCH_WINDOW 32

static inline
uint64_t
ReadKey(
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t Index
    )
{
    if (KeySizeInBytes == 8) {
        return ((const uint64_t *)Keys)[Index];
    }

    return ((const uint32_t *)Keys)[Index];
}

int32_t
PhAlgebraicGetGeometry(
    _Inout_ PPH_ALGEBRAIC_BUILD Build
    )
/*++

Routine Description:

    Validate a request, apply defaults and compute the bank and table sizes.

Arguments:

    Build - Supplies the request.  Receives CellsPerKey, SlopeBits,
        MaxAttempts, Size1, Size2 and TableSizeInBytes.

Return Value:

    PhAlgebraicSuccess or PhAlgebraicInvalidArgument.

--*/
{
    double Cells;
    uint64_t Bank;
    uint64_t NumberOfKeys;
    uint64_t CellSize;

    if (Build == NULL ||
        Build->SizeOfStruct != sizeof(*Build) ||
        Build->Keys == NULL ||
        !IsValidPhAlgebraicBuildFlags(&Build->Flags) ||
        Build->NumberOfKeys == 0 ||
        (Build->KeySizeInBytes != 4 && Build->KeySizeInBytes != 8)) {
        return PhAlgebraicInvalidArgument;
    }

    if (((uintptr_t)Build->Keys & (Build->KeySizeInBytes - 1)) != 0 ||
        ((uintptr_t)Build->Table & 7) != 0) {
        return PhAlgebraicInvalidArgument;
    }

    if (Build->Family != PhAlgebraicFamilyRot31 &&
        Build->Family != PhAlgebraicFamilyTwoEq64) {
        return PhAlgebraicInvalidArgument;
    }

    NumberOfKeys = Build->NumberOfKeys;
    if (NumberOfKeys > PH_ALGEBRAIC_TWOEQ64_MAX_KEYS) {
        return PhAlgebraicInvalidArgument;
    }

    if (Build->CellsPerKey == 0.0) {
        Build->CellsPerKey = (
            Build->Family == PhAlgebraicFamilyRot31 ?
            PH_ALGEBRAIC_ROT31_DEFAULT_CELLS_PER_KEY :
            PH_ALGEBRAIC_TWOEQ64_DEFAULT_CELLS_PER_KEY
        );
    }

    //
    // The comparison also rejects a NaN.
    //

    if (!(Build->CellsPerKey >= 0.25 && Build->CellsPerKey <= 64.0)) {
        return PhAlgebraicInvalidArgument;
    }

    if (Build->MaxAttempts == 0) {
        Build->MaxAttempts = PH_ALGEBRAIC_DEFAULT_MAX_ATTEMPTS;
    }

    Cells = ceil(Build->CellsPerKey * (double)NumberOfKeys);

    if (Build->Family == PhAlgebraicFamilyRot31) {
        Bank = ((uint64_t)Cells + 1) / 2;
        if (Bank < PH_ALGEBRAIC_MINIMUM_BANK_SIZE) {
            Bank = PH_ALGEBRAIC_MINIMUM_BANK_SIZE;
        }

        if (Bank * 2 > PH_ALGEBRAIC_ROT31_MAX_VERTICES) {
            return PhAlgebraicInvalidArgument;
        }

        Build->SlopeBits = 0;
        CellSize = sizeof(uint32_t);
    } else {
        Bank = ((uint64_t)Cells + 3) / 4;
        if (Bank < PH_ALGEBRAIC_MINIMUM_BANK_SIZE) {
            Bank = PH_ALGEBRAIC_MINIMUM_BANK_SIZE;
        }

        if (Bank * 2 > 0xffffffffull) {
            return PhAlgebraicInvalidArgument;
        }

        if (Build->SlopeBits == 0) {
            Build->SlopeBits = PH_ALGEBRAIC_TWOEQ64_DEFAULT_SLOPE_BITS;
        }

        if (Build->SlopeBits > PH_ALGEBRAIC_TWOEQ64_MAX_SLOPE_BITS) {
            return PhAlgebraicInvalidArgument;
        }

        CellSize = sizeof(uint64_t);
    }

    //
    // The bank caps bound indices.  Bound the byte counts separately: the
    // solvers allocate at most PH_ALGEBRAIC_MAX_ELEMENT_SIZE bytes per
    // vertex or bucket and eight bytes per key.
    //

    if (!PhAlgebraicByteCountFits(Bank * 2,
                                  PH_ALGEBRAIC_MAX_ELEMENT_SIZE,
                                  SIZE_MAX) ||
        !PhAlgebraicByteCountFits(NumberOfKeys, sizeof(uint64_t), SIZE_MAX)) {
        return PhAlgebraicInvalidArgument;
    }

    Build->TableSizeInBytes = (size_t)(Bank * 2 * CellSize);
    Build->Size1 = (uint32_t)Bank;
    Build->Size2 = (uint32_t)Bank;
    return PhAlgebraicSuccess;
}

static
_Pre_satisfies_(Build->Size1 + Build->Size2 > 0)
int32_t
SolveRot31(
    _Inout_ PPH_ALGEBRAIC_BUILD Build,
    _In_ uint64_t Seed,
    _Out_writes_(Build->Size1 + Build->Size2) uint64_t *Words
    )
/*++

Routine Description:

    Try one seed.  Insert every key as an edge, then resolve each vertex.

Arguments:

    Build - Supplies the request and receives the table and PinnedCycles.

    Seed - Supplies the hash seed.

    Words - Supplies scratch for one union-find word per vertex.

Return Value:

    PhAlgebraicSuccess or PhAlgebraicNoSolution.

--*/
{
    PH_ALGEBRAIC_EDGE Edge;
    PH_ROT31_EDGE_RESULT Result;
    uint32_t *Table = (uint32_t *)Build->Table;
    uint64_t Index;
    uint32_t Vertex;
    uint32_t Vertices = Build->Size1 + Build->Size2;
    uint32_t PinnedCycles = 0;

    //
    // PhAlgebraicGetGeometry guarantees a nonempty bank on each side.
    //

    Vertex = 0;
    do {
        Words[Vertex] = PhRot31PackWord(Vertex, 0, 0);
    } while (++Vertex < Vertices);

    for (Index = 0; Index < Build->NumberOfKeys; Index++) {
        Edge = PhAlgebraicHashKey(
            ReadKey(Build->Keys, Build->KeySizeInBytes, Index),
            Seed,
            Build->Size1,
            Build->Size2
        );

        Result = PhRot31AddEdge(Words,
                                Edge.Vertex1,
                                Edge.Vertex2,
                                PhRot31ShiftFromThird(Edge.Third),
                                (uint32_t)Index);

        if (Result == PhRot31EdgeInconsistent) {
            return PhAlgebraicNoSolution;
        }

        if (Result == PhRot31EdgePinned) {
            PinnedCycles++;
        }
    }

    for (Vertex = 0; Vertex < Vertices; Vertex++) {
        Table[Vertex] = PhRot31Resolve(Words, Vertex);
    }

    Build->PinnedCycles = PinnedCycles;
    return PhAlgebraicSuccess;
}

//
// Scratch for one TwoEq64 build.  PeelOrder lists buckets in the order
// peeled.  Frontier and NextFrontier hold the buckets the previous and
// current half-wave changed.
//

typedef struct _TWOEQ64_SOLVER {
    PPH_ALGEBRAIC_BUILD Build;
    PPH_TWOEQ64_STATE States;
    uint32_t *PeelOrder;
    uint32_t *Frontier;
    uint32_t *NextFrontier;
    uint64_t Seed;
    uint64_t PeeledEdges;
    uint32_t PeelCount;
    uint32_t NextCount;
    uint32_t Wave;
    uint32_t SlopeShift;
} TWOEQ64_SOLVER, *PTWOEQ64_SOLVER;

static inline
PH_ALGEBRAIC_EDGE
TwoEq64HashEdge(
    _In_ PTWOEQ64_SOLVER Solver,
    _In_ uint32_t Ordinal
    )
{
    PPH_ALGEBRAIC_BUILD Build = Solver->Build;

    return PhAlgebraicHashKey(
        ReadKey(Build->Keys, Build->KeySizeInBytes, Ordinal),
        Solver->Seed,
        Build->Size1,
        Build->Size2
    );
}

static inline
void
TwoEq64RemoveEdge(
    _Inout_ PTWOEQ64_SOLVER Solver,
    _In_ uint32_t Bucket,
    _In_ uint32_t Ordinal
    )
{
    PPH_TWOEQ64_STATE State = &Solver->States[Bucket];
    uint32_t Count;

    State->CountSum -= PhTwoEq64CountSumDelta(Ordinal);
    State->SumSquares -= PhTwoEq64SumSquaresDelta(Ordinal);

    //
    // The first two half-waves scan a whole bank each and need no list.
    //

    Count = (uint32_t)State->CountSum;
    if (Solver->Wave >= 2 && Count >= 1 && Count <= 2) {
        Solver->NextFrontier[Solver->NextCount++] = Bucket;
    }
}

static
void
TwoEq64TryPeel(
    _Inout_ PTWOEQ64_SOLVER Solver,
    _In_ uint32_t Bucket
    )
/*++

Routine Description:

    Peel a bucket if it has one edge, or two edges with distinct slopes.

Arguments:

    Solver - Supplies the solver.

    Bucket - Supplies a bucket in the bank of the current half-wave.

Return Value:

    None.

--*/
{
    PH_ALGEBRAIC_EDGE Edge1;
    PH_ALGEBRAIC_EDGE Edge2;
    PPH_TWOEQ64_STATE State = &Solver->States[Bucket];
    uint32_t Count = (uint32_t)State->CountSum;
    uint32_t Sum = (uint32_t)(State->CountSum >> 32);
    uint32_t Ordinal1;
    uint32_t Ordinal2 = PH_TWOEQ64_NO_EDGE;
    uint32_t SecondBank = (Bucket >= Solver->Build->Size1);

    if ((Count & PH_TWOEQ64_PEELED) || Count == 0 || Count > 2) {
        return;
    }

    if (Count == 1) {
        Ordinal1 = Sum;
        Edge1 = TwoEq64HashEdge(Solver, Ordinal1);
    } else {
        PhTwoEq64DecodePair(Sum, State->SumSquares, &Ordinal1, &Ordinal2);
        Edge1 = TwoEq64HashEdge(Solver, Ordinal1);
        Edge2 = TwoEq64HashEdge(Solver, Ordinal2);
        if ((Edge1.Third >> Solver->SlopeShift) ==
            (Edge2.Third >> Solver->SlopeShift)) {
            return;
        }

        TwoEq64RemoveEdge(Solver,
                          SecondBank ? Edge2.Vertex1 : Edge2.Vertex2,
                          Ordinal2);
    }

    TwoEq64RemoveEdge(Solver,
                      SecondBank ? Edge1.Vertex1 : Edge1.Vertex2,
                      Ordinal1);

    State->CountSum = PH_TWOEQ64_PEELED | Solver->Wave;
    State->SumSquares = (uint64_t)Ordinal1 | ((uint64_t)Ordinal2 << 32);
    Solver->PeelOrder[Solver->PeelCount++] = Bucket;
    Solver->PeeledEdges += Count;
}

static
int32_t
SolveTwoEq64(
    _Inout_ PTWOEQ64_SOLVER Solver
    )
/*++

Routine Description:

    Try one seed.  Accumulate every edge, peel alternating banks until no
    edge remains, then assign buckets in reverse peel order.

Arguments:

    Solver - Supplies the solver with its Seed set.

Return Value:

    PhAlgebraicSuccess or PhAlgebraicNoSolution.

--*/
{
    PH_ALGEBRAIC_EDGE Edge1;
    PH_ALGEBRAIC_EDGE Edge2;
    PH_TWOEQ64_BUCKET Other;
    PPH_ALGEBRAIC_BUILD Build = Solver->Build;
    uint64_t *Table = (uint64_t *)Build->Table;
    PPH_TWOEQ64_STATE States = Solver->States;
    uint32_t *Swap;
    uint64_t Index;
    uint64_t PeeledBefore;
    uint32_t Buckets = Build->Size1 + Build->Size2;
    uint32_t Bucket;
    uint32_t Begin;
    uint32_t End;
    uint32_t FrontierCount = 0;
    uint32_t Idle = 0;
    uint32_t Ordinal1;
    uint32_t Ordinal2;
    uint32_t Slope1;
    uint32_t Slope2;
    uint32_t Residual1;
    uint32_t Residual2;
    uint32_t SecondBank;
    uint32_t Position;

    memset(States, 0, (size_t)Buckets * sizeof(*States));

    for (Index = 0; Index < Build->NumberOfKeys; Index++) {
        Edge1 = TwoEq64HashEdge(Solver, (uint32_t)Index);
        States[Edge1.Vertex1].CountSum +=
            PhTwoEq64CountSumDelta((uint32_t)Index);
        States[Edge1.Vertex1].SumSquares +=
            PhTwoEq64SumSquaresDelta((uint32_t)Index);
        States[Edge1.Vertex2].CountSum +=
            PhTwoEq64CountSumDelta((uint32_t)Index);
        States[Edge1.Vertex2].SumSquares +=
            PhTwoEq64SumSquaresDelta((uint32_t)Index);
    }

    Solver->PeeledEdges = 0;
    Solver->PeelCount = 0;
    Solver->Wave = 0;

    while (Solver->PeeledEdges < Build->NumberOfKeys) {
        Solver->Wave++;
        Solver->NextCount = 0;
        PeeledBefore = Solver->PeeledEdges;

        if (Solver->Wave <= 2) {
            Begin = (Solver->Wave == 1 ? 0 : Build->Size1);
            End = (Solver->Wave == 1 ? Build->Size1 : Buckets);
            for (Bucket = Begin; Bucket < End; Bucket++) {
                TwoEq64TryPeel(Solver, Bucket);
            }
        } else {
            for (Position = 0; Position < FrontierCount; Position++) {
                TwoEq64TryPeel(Solver, Solver->Frontier[Position]);
            }
        }

        Swap = Solver->Frontier;
        Solver->Frontier = Solver->NextFrontier;
        Solver->NextFrontier = Swap;
        FrontierCount = Solver->NextCount;

        //
        // Two idle half-waves in a row cover both banks.  Nothing else
        // can become peelable.
        //

        if (Solver->PeeledEdges == PeeledBefore) {
            if (++Idle == 2) {
                return PhAlgebraicNoSolution;
            }
        } else {
            Idle = 0;
        }
    }

    Build->Waves = Solver->Wave;

    //
    // Buckets that own no edge stay zero.
    //

    memset(Table, 0, (size_t)Buckets * sizeof(*Table));

    for (Position = Solver->PeelCount; Position > 0; Position--) {
        Bucket = Solver->PeelOrder[Position - 1];
        SecondBank = (Bucket >= Build->Size1);
        Ordinal1 = (uint32_t)States[Bucket].SumSquares;
        Ordinal2 = (uint32_t)(States[Bucket].SumSquares >> 32);

        Edge1 = TwoEq64HashEdge(Solver, Ordinal1);
        Slope1 = Edge1.Third >> Solver->SlopeShift;
        Other = PhTwoEq64UnpackBucket(
            Table[SecondBank ? Edge1.Vertex1 : Edge1.Vertex2]
        );
        Residual1 = PhTwoEq64Residual(Ordinal1, Slope1, Other);

        if (Ordinal2 == PH_TWOEQ64_NO_EDGE) {
            Table[Bucket] = PhTwoEq64PackBucket(
                PhTwoEq64SolveOne(Residual1)
            );
            continue;
        }

        Edge2 = TwoEq64HashEdge(Solver, Ordinal2);
        Slope2 = Edge2.Third >> Solver->SlopeShift;
        Other = PhTwoEq64UnpackBucket(
            Table[SecondBank ? Edge2.Vertex1 : Edge2.Vertex2]
        );
        Residual2 = PhTwoEq64Residual(Ordinal2, Slope2, Other);
        Table[Bucket] = PhTwoEq64PackBucket(
            PhTwoEq64SolveTwo(Residual1, Slope1, Residual2, Slope2)
        );
    }

    return PhAlgebraicSuccess;
}

static
int
CompareKeys(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    uint64_t First = *(const uint64_t *)Left;
    uint64_t Second = *(const uint64_t *)Right;

    return (First > Second) - (First < Second);
}

int32_t
PhAlgebraicCheckDistinctKeys(
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t NumberOfKeys
    )
/*++

Routine Description:

    Look for a repeated key.  Duplicate keys can never be separated, so a
    build that exhausts its seeds uses this to report the cause.

Arguments:

    Keys - Supplies the keys.

    KeySizeInBytes - Supplies 4 or 8.

    NumberOfKeys - Supplies the number of keys.

Return Value:

    PhAlgebraicSuccess, PhAlgebraicDuplicateKeys, PhAlgebraicOutOfMemory
    or PhAlgebraicInvalidArgument.

--*/
{
    uint64_t *Sorted;
    uint64_t Index;
    int32_t Status = PhAlgebraicSuccess;

    if (Keys == NULL || (KeySizeInBytes != 4 && KeySizeInBytes != 8) ||
        ((uintptr_t)Keys & (KeySizeInBytes - 1)) != 0 ||
        !PhAlgebraicByteCountFits(NumberOfKeys, sizeof(*Sorted), SIZE_MAX)) {
        return PhAlgebraicInvalidArgument;
    }

    Sorted = (uint64_t *)calloc((size_t)NumberOfKeys, sizeof(*Sorted));
    if (Sorted == NULL) {
        return PhAlgebraicOutOfMemory;
    }

    for (Index = 0; Index < NumberOfKeys; Index++) {
        Sorted[Index] = ReadKey(Keys, KeySizeInBytes, Index);
    }

    qsort(Sorted, (size_t)NumberOfKeys, sizeof(*Sorted), CompareKeys);

    for (Index = 1; Index < NumberOfKeys; Index++) {
        if (Sorted[Index] == Sorted[Index - 1]) {
            Status = PhAlgebraicDuplicateKeys;
            break;
        }
    }

    free(Sorted);
    return Status;
}

int32_t
PhAlgebraicVerify(
    _In_ PPH_ALGEBRAIC_BUILD Build
    )
/*++

Routine Description:

    Check that every key maps to its own ordinal.

Arguments:

    Build - Supplies a completed build with its table.

Return Value:

    PhAlgebraicSuccess, PhAlgebraicInvalidArgument or
    PhAlgebraicInvariantFailed.

--*/
{
    PH_ALGEBRAIC_BUILD Geometry;
    PH_ROT31_VIEW Rot31View;
    PH_TWOEQ64_VIEW TwoEq64View;
    uint64_t Index;
    uint64_t Key;
    uint32_t Result;

    if (Build == NULL || Build->SizeOfStruct != sizeof(*Build) ||
        Build->Table == NULL) {
        return PhAlgebraicInvalidArgument;
    }

    Geometry = *Build;
    if (PhAlgebraicGetGeometry(&Geometry) != PhAlgebraicSuccess ||
        Build->Size1 != Geometry.Size1 || Build->Size2 != Geometry.Size2 ||
        Build->SlopeBits != Geometry.SlopeBits ||
        Build->TableSizeInBytes < Geometry.TableSizeInBytes) {
        return PhAlgebraicInvalidArgument;
    }

    if (Build->Family == PhAlgebraicFamilyRot31) {
        Rot31View = PhRot31MakeView(Build, Build->Table);
        for (Index = 0; Index < Build->NumberOfKeys; Index++) {
            Key = ReadKey(Build->Keys, Build->KeySizeInBytes, Index);
            Result = PhRot31Index(Rot31View, Key);
            if (Result != (uint32_t)Index) {
                return PhAlgebraicInvariantFailed;
            }
        }
    } else if (Build->Family == PhAlgebraicFamilyTwoEq64) {
        TwoEq64View = PhTwoEq64MakeView(Build, Build->Table);
        for (Index = 0; Index < Build->NumberOfKeys; Index++) {
            Key = ReadKey(Build->Keys, Build->KeySizeInBytes, Index);
            Result = PhTwoEq64Index(TwoEq64View, Key);
            if (Result != (uint32_t)Index) {
                return PhAlgebraicInvariantFailed;
            }
        }
    } else {
        return PhAlgebraicInvalidArgument;
    }

    return PhAlgebraicSuccess;
}

int32_t
PhAlgebraicBuild(
    _Inout_ PPH_ALGEBRAIC_BUILD Build
    )
/*++

Routine Description:

    Build a table on the host, or report its size when Table is NULL.

Arguments:

    Build - Supplies the request described in PerfectHashAlgebraic.h and
        receives the result.

Return Value:

    A PH_ALGEBRAIC_STATUS value.

--*/
{
    TWOEQ64_SOLVER Solver;
    uint64_t *Words = NULL;
    size_t Capacity;
    size_t Buckets;
    uint32_t Attempt;
    int32_t Status;

    if (Build == NULL || Build->SizeOfStruct != sizeof(*Build)) {
        return PhAlgebraicInvalidArgument;
    }

    Capacity = Build->TableSizeInBytes;
    Status = PhAlgebraicGetGeometry(Build);
    if (Status != PhAlgebraicSuccess || Build->Table == NULL) {
        return Status;
    }

    if (Capacity < Build->TableSizeInBytes ||
        Build->NumberOfKeys > PH_ALGEBRAIC_TWOEQ64_MAX_KEYS) {
        Build->TableSizeInBytes = Capacity;
        return PhAlgebraicInvalidArgument;
    }

    memset(&Solver, 0, sizeof(Solver));
    Buckets = (size_t)Build->Size1 + Build->Size2;

    if (Build->Family == PhAlgebraicFamilyRot31) {
        Words = (uint64_t *)malloc(Buckets * sizeof(*Words));
        if (Words == NULL) {
            return PhAlgebraicOutOfMemory;
        }
    } else {
        Solver.Build = Build;
        Solver.SlopeShift = 32 - Build->SlopeBits;
        Solver.States = (PPH_TWOEQ64_STATE)malloc(Buckets *
                                                  sizeof(*Solver.States));
        Solver.PeelOrder = (uint32_t *)malloc(Buckets * sizeof(uint32_t));
        Solver.Frontier = (uint32_t *)malloc((size_t)Build->NumberOfKeys *
                                             sizeof(uint32_t));
        Solver.NextFrontier = (uint32_t *)malloc(
            (size_t)Build->NumberOfKeys * sizeof(uint32_t)
        );
        if (Solver.States == NULL || Solver.PeelOrder == NULL ||
            Solver.Frontier == NULL || Solver.NextFrontier == NULL) {
            Status = PhAlgebraicOutOfMemory;
            goto End;
        }
    }

    Build->Attempts = 0;
    Build->FailedAttempts = 0;
    Build->Waves = 0;
    Build->PinnedCycles = 0;
    Status = PhAlgebraicNoSolution;

    for (Attempt = 0; Attempt < Build->MaxAttempts; Attempt++) {
        Build->Seed = PhAlgebraicSeedForAttempt(Build->BaseSeed, Attempt);
        Build->Attempts++;

        if (Build->Family == PhAlgebraicFamilyRot31) {
            Status = SolveRot31(Build, Build->Seed, Words);
        } else {
            Solver.Seed = Build->Seed;
            Status = SolveTwoEq64(&Solver);
        }

        if (Status == PhAlgebraicSuccess) {
            break;
        }

        Build->FailedAttempts++;
    }

End:

    free(Words);
    free(Solver.States);
    free(Solver.PeelOrder);
    free(Solver.Frontier);
    free(Solver.NextFrontier);

    if (Status == PhAlgebraicNoSolution) {
        Status = PhAlgebraicCheckDistinctKeys(Build->Keys,
                                              Build->KeySizeInBytes,
                                              Build->NumberOfKeys);
        if (Status == PhAlgebraicSuccess) {
            Status = PhAlgebraicNoSolution;
        }
    } else if (Status == PhAlgebraicSuccess && Build->Flags.Verify) {
        Status = PhAlgebraicVerify(Build);
    }

    return Status;
}

//
// Batched lookups.  The key width is constant at every call site, so each
// wrapper specializes these bodies.
//

static inline
void
Rot31Batch(
    _In_ PH_ROT31_VIEW View,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    size_t Index;

    for (Index = 0; Index < Count; Index++) {
        Indexes[Index] = PhRot31Index(View,
                                      ReadKey(Keys, KeySizeInBytes, Index));
    }
}

static inline
void
Rot31BatchPrefetch(
    _In_ PH_ROT31_VIEW View,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    PH_ALGEBRAIC_EDGE Edges[PH_ALGEBRAIC_PREFETCH_WINDOW];
    size_t Offset;
    size_t Chunk;
    size_t Index;

    for (Offset = 0; Offset < Count; Offset += Chunk) {
        Chunk = Count - Offset;
        if (Chunk > PH_ALGEBRAIC_PREFETCH_WINDOW) {
            Chunk = PH_ALGEBRAIC_PREFETCH_WINDOW;
        }

        for (Index = 0; Index < Chunk; Index++) {
            Edges[Index] = PhAlgebraicHashKey(
                ReadKey(Keys, KeySizeInBytes, Offset + Index),
                View.Seed,
                View.Vertices1,
                View.Vertices2
            );
            PH_ALGEBRAIC_PREFETCH(&View.Table[Edges[Index].Vertex1]);
            PH_ALGEBRAIC_PREFETCH(&View.Table[Edges[Index].Vertex2]);
        }

        for (Index = 0; Index < Chunk; Index++) {
            Indexes[Offset + Index] = PhAlgebraicSubP(
                PhAlgebraicRot31(
                    View.Table[Edges[Index].Vertex1],
                    PhRot31ShiftFromThird(Edges[Index].Third)
                ),
                View.Table[Edges[Index].Vertex2]
            );
        }
    }
}

static inline
void
TwoEq64Batch(
    _In_ PH_TWOEQ64_VIEW View,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    size_t Index;

    for (Index = 0; Index < Count; Index++) {
        Indexes[Index] = PhTwoEq64Index(
            View,
            ReadKey(Keys, KeySizeInBytes, Index)
        );
    }
}

static inline
void
TwoEq64BatchPrefetch(
    _In_ PH_TWOEQ64_VIEW View,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    PH_ALGEBRAIC_EDGE Edges[PH_ALGEBRAIC_PREFETCH_WINDOW];
    size_t Offset;
    size_t Chunk;
    size_t Index;

    for (Offset = 0; Offset < Count; Offset += Chunk) {
        Chunk = Count - Offset;
        if (Chunk > PH_ALGEBRAIC_PREFETCH_WINDOW) {
            Chunk = PH_ALGEBRAIC_PREFETCH_WINDOW;
        }

        for (Index = 0; Index < Chunk; Index++) {
            Edges[Index] = PhAlgebraicHashKey(
                ReadKey(Keys, KeySizeInBytes, Offset + Index),
                View.Seed,
                View.Buckets1,
                View.Buckets2
            );
            PH_ALGEBRAIC_PREFETCH(&View.Table[Edges[Index].Vertex1]);
            PH_ALGEBRAIC_PREFETCH(&View.Table[Edges[Index].Vertex2]);
        }

        for (Index = 0; Index < Chunk; Index++) {
            Indexes[Offset + Index] = PhTwoEq64Combine(
                View.Table[Edges[Index].Vertex1],
                View.Table[Edges[Index].Vertex2],
                Edges[Index].Third >> View.SlopeShift
            );
        }
    }
}

void
PhRot31IndexBatch32(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    Rot31Batch(View, Keys, 4, Count, Indexes);
}

void
PhRot31IndexBatch64(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    Rot31Batch(View, Keys, 8, Count, Indexes);
}

void
PhRot31IndexBatchPrefetch32(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    Rot31BatchPrefetch(View, Keys, 4, Count, Indexes);
}

void
PhRot31IndexBatchPrefetch64(
    _In_ PH_ROT31_VIEW View,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    Rot31BatchPrefetch(View, Keys, 8, Count, Indexes);
}

void
PhTwoEq64IndexBatch32(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    TwoEq64Batch(View, Keys, 4, Count, Indexes);
}

void
PhTwoEq64IndexBatch64(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    TwoEq64Batch(View, Keys, 8, Count, Indexes);
}

void
PhTwoEq64IndexBatchPrefetch32(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    TwoEq64BatchPrefetch(View, Keys, 4, Count, Indexes);
}

void
PhTwoEq64IndexBatchPrefetch64(
    _In_ PH_TWOEQ64_VIEW View,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    TwoEq64BatchPrefetch(View, Keys, 8, Count, Indexes);
}

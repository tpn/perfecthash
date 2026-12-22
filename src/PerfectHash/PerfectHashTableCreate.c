/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    PerfectHashTableCreate.c

Abstract:

    This module primarily implements the Create() routine for the perfect hash
    table component.  Additionally, routines are provided for validating table
    create parameters, and predicting the number of attempts required to solve
    a graph based on a (posteriori) solutions-found ratio.

--*/

#include "stdafx.h"

//
// Define the threshold for how many attempts need to be made at finding a
// perfect hash solution before we double our number of vertices and try again.
//

#define GRAPH_SOLVING_ATTEMPTS_THRESHOLD ((ULONG)(~0))
#define BOUNDED_GRAPH_SOLVING_ATTEMPTS_THRESHOLD 4096

//
// Define a limit for how many times the table resizing will be attempted before
// giving up.  For large table sizes and large concurrency values, note that we
// may hit memory limits before we hit this resize limit.
//

#define GRAPH_SOLVING_RESIZE_TABLE_LIMIT 5
#define FASTRANGE_SOLVING_RESIZE_TABLE_LIMIT 16

//
// Define a default for the minimum number of keys that need to be present in
// order for --FindBestGraph to be honored.
//

#define DEFAULT_MIN_NUMBER_OF_KEYS_FOR_FIND_BEST_GRAPH 512
#define DEFAULT_TUNE_BEST_GRAPH_ATTEMPTS 256

//
// Forward decls.
//

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(STDAPICALLTYPE PERFECT_HASH_TABLE_VALIDATE_CREATE_PARAMETERS)(
    _In_ PPERFECT_HASH_TABLE Table
    );
typedef PERFECT_HASH_TABLE_VALIDATE_CREATE_PARAMETERS
      *PPERFECT_HASH_TABLE_VALIDATE_CREATE_PARAMETERS;

PERFECT_HASH_TABLE_VALIDATE_CREATE_PARAMETERS
    PerfectHashTableValidateCreateParameters;

//
// Begin method implementations.
//

//
// Preserve the legacy graph choice for verified binary files and
// online input. New projections and decoded file inputs can require
// disjoint banks for zero or for pinned seeds that force a cycle.
//

static
BOOLEAN
PhNeedsCycleCheck(
    _In_ PPERFECT_HASH_KEYS Keys
    )
{
    if (Keys->State.HasNewProjection &&
        !Keys->State.ProjectionHasLiteralZero) {
        return TRUE;
    }

    return (PhDecodedOrNativeFileKeys(Keys) ||
            (Keys->File && SkipKeysVerification(Keys)));
}

//
// Zero seed words and unused bytes leave the corresponding draw
// random. Only count overrides consumed by the selected hash.
//

static
BOOLEAN
PhHasSeedOverride(
    _In_ PPERFECT_HASH_TABLE Table
    )
{
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId = Table->HashFunctionId;
    PPERFECT_HASH_CONTEXT Context = Table->Context;
    PVALUE_ARRAY Seeds = Context->UserSeeds;
    ULONG Count;
    ULONG Index;
    ULONG Mask;

    //
    // FastRange replaces the common RX shift. MultiplyShiftR still
    // consumes both counts as rotations.
    //

    if (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
        Mask = 0xffffu;
    } else {
        Mask = (HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId ?
                0xffu : 0xffffffu);
        if (Table->State.UsingFastRange) {
            Mask &= ~0xffu;
        }
    }

    if (Table->TableCreateParameters->Flags.HasSeedMaskCounts &&
        (((Mask & 0xffu) && Context->Seed3Byte1MaskCounts) ||
         ((Mask & 0xff00u) && Context->Seed3Byte2MaskCounts))) {
        return TRUE;
    }

    if (!Seeds || !Seeds->Values || Seeds->ValueSizeInBytes != sizeof(ULONG)) {
        return FALSE;
    }

    Count = (ULONG)HashRoutineNumberOfSeeds[HashFunctionId];
    for (Index = 0; Index < Count && Index < Seeds->NumberOfValues; Index++) {
        if (Seeds->Values[Index] & (Index == 2 ? Mask : ~0u)) {
            return TRUE;
        }
    }
    return FALSE;
}

//
// For a common RX shift, equality at the lowest supported shift
// implies equality at every higher shift. For independent shifts
// and rotations only a single weighted choice is fixed. As with
// explicit seeds, 32 encodes a pinned zero.
//

static
BYTE
PhWeightedSeedByte(
    _In_opt_ PCSEED_MASK_COUNTS Weights,
    _In_ BYTE ByteNumber,
    _In_ BOOLEAN CommonShift,
    _Inout_ PULONG Choices
    )
{
    BYTE Index;
    ULONG Previous = 0;

    if (!Weights || !Weights->Total || Weights->SeedNumber != 3 ||
        Weights->ByteNumber != ByteNumber) {
        return 0;
    }
    for (Index = 0; Index < ARRAYSIZE(Weights->Cumulative); Index++) {
        if (Weights->Cumulative[Index] > Previous) {
            if (!Previous &&
                (CommonShift || Weights->Cumulative[Index] == Weights->Total)) {
                return Index ? Index : 32;
            }
            *Choices |= 1u << Index;
            Previous = Weights->Cumulative[Index];
        }
    }
    return 0;
}

//
// Multiplication preserves all zero bits below a key's lowest set
// bit. An odd multiplier also preserves that set bit. Move the mask
// down one bit for odd products so a single comparison with the
// lowest bit detects when all selected bits are fixed.
//

static
ULONGLONG
PhVariableProductBits(
    _In_ ULONG Mask,
    _In_ ULONG Shift,
    _In_ BOOLEAN Rotate,
    _In_ BOOLEAN Native,
    _In_ BOOLEAN Odd
    )
{
    ULONGLONG Bits;

    //
    // Trace the selected vertex bits back to the product, before
    // rotating it right or shifting it down to the vertex mask.
    //

    if (Rotate) {
        Bits = Shift ? RotateLeft32(Mask, Shift) : Mask;
    } else {
        Bits = (ULONGLONG)(Mask << Shift);
    }
    if (Native) {
        Bits <<= 32;
    }
    return Odd ? Bits >> 1 : Bits;
}

//
// A vertex interval spans at most half the word. If two products
// select the same vertex, their difference is the shorter signed
// step modulo 2^32. The sum of 32 such steps fits in a LONGLONG.
//

static
LONGLONG
PhProductStep(
    _In_ ULONG Change,
    _In_ ULONG Final
    )
{
    ULONG Step = Change * Final;

    return (Step & 0x80000000u) ? -(LONGLONG)(0u - Step) : (LONGLONG)Step;
}

//
// Classify keys by their lowest set bit. All higher product bits are
// free. The lowest bit is fixed for normalized (odd) multipliers.
// Find the range of the final product by switching on free bits from
// low to high. Every partial choice is itself a possible product.
//

static
ULONG
PhVariableKeyClasses(
    _In_ ULONG Final,
    _In_ ULONG Count,
    _In_ ULONG VertexShift,
    _In_ BOOLEAN XorShift,
    _In_ BOOLEAN NormalizedOnly
    )
{
    ULONG Bit;
    ULONG Classes = 0;

    if (!Final || (XorShift && !Count)) {
        return 0;
    }
    for (Bit = 1; Bit; Bit <<= 1) {
        ULONG Fixed = NormalizedOnly ? Bit : 0;
        ULONG Variable = 0u - Bit;
        LONGLONG Minimum;
        LONGLONG Maximum;

        if (NormalizedOnly) {
            Variable <<= 1;
        }
        if (XorShift) {
            Fixed ^= Fixed >> Count;
        } else {
            Fixed = RotateRight32(Fixed, Count);
            Variable = RotateRight32(Variable, Count);
        }

        Minimum = Fixed * Final;
        Maximum = Minimum;
        while (Variable) {
            ULONG Current = Variable & (0u - Variable);
            ULONG Copy = XorShift ? Current >> Count : 0;
            ULONG Change = (Fixed ^ Current ^ Copy) - Fixed;
            LONGLONG Step = PhProductStep(Change, Final);
            LONGLONG OnMin = Minimum + Step;
            LONGLONG OnMax = Maximum + Step;

            //
            // Rotated bits vary independently. With XOR, setting the
            // next bit Count places above Current also flips Current.
            // Track both ranges, with Current clear and set, until
            // the chain ends. Each free bit is visited exactly once.
            //

            Variable ^= Current;
            while (XorShift && (Current << Count) != 0) {
                ULONG Next = Current << Count;
                LONGLONG Add = PhProductStep(Next + Current, Final);
                LONGLONG Subtract = PhProductStep(Next - Current, Final);
                LONGLONG Low = min(Minimum + Add, OnMin + Subtract);
                LONGLONG High = max(Maximum + Add, OnMax + Subtract);

                Minimum = min(Minimum, OnMin);
                Maximum = max(Maximum, OnMax);
                OnMin = Low;
                OnMax = High;
                Current = Next;
                Variable ^= Current;
            }
            Minimum = min(Minimum, OnMin);
            Maximum = max(Maximum, OnMax);
            if (Minimum < 0 ||
                (Minimum >> VertexShift) != (Maximum >> VertexShift)) {
                Classes |= Bit;
                break;
            }
        }
    }
    return Classes;
}

//
// Keep a disjoint set for the vertices fixed by the seed overrides.
// A cycle in the largest reachable graph survives at smaller sizes
// as a cycle, parallel edges or a self-loop. Index only the endpoints
// touched by this trial. The shift pair identifies the trial, so a new
// pair does not require clearing the array.
//

#define MAX_PINNED_VERTEX_BYTES (64u * 1024u * 1024u)

typedef struct _PINNED_VERTEX {
    ULONG Trial;
    ULONG Vertex;
    ULONG Parent;
} PINNED_VERTEX, *PPINNED_VERTEX;

static
ULONG
PhPinnedVertexRoot(
    _Inout_updates_(Capacity) PPINNED_VERTEX Nodes,
    _In_ ULONG Capacity,
    _In_ ULONG Trial,
    _In_ ULONG Vertex,
    _Inout_opt_ PULONG Occupied
    )
{
    ULONG Slot;
    ULONG Parent;

    Slot = PhFastRange32(Vertex * 0x9e3779b9u, Capacity);
    while (Nodes[Slot].Trial == Trial) {
        if (Nodes[Slot].Vertex == Vertex) {
            while (Nodes[Slot].Parent != Slot) {
                Parent = Nodes[Slot].Parent;
                Slot = Nodes[Slot].Parent = Nodes[Parent].Parent;
            }
            return Slot;
        }
        if (++Slot == Capacity) {
            Slot = 0;
        }
    }

    if (Occupied) {
        (*Occupied)++;
    }
    Nodes[Slot].Trial = Trial;
    Nodes[Slot].Vertex = Vertex;
    Nodes[Slot].Parent = Slot;
    return Slot;
}

//
// On a complete class of N keys, multiplying all inputs by an odd
// value only reorders them. Fix one leg and try the N possible odd
// factors on the free leg to cover all relative pairings. Bound the
// quadratic scan at 64 keys. For larger classes use the linear bound
// on distinct vertices, which is independent of the pairing.
//

#define MAX_EXACT_CLASS_SIZE 64u

static
BOOLEAN
PhClassMayPeel(
    _Inout_updates_(Capacity) PPINNED_VERTEX Nodes,
    _In_ ULONG Capacity,
    _Inout_ PULONG Tag,
    _In_ ULONG Zeros,
    _In_ PPERFECT_HASH_TABLE_SEEDED_HASH_EX Hash,
    _Inout_updates_(5) PULONG Probe,
    _In_ ULONG FreeLeg,
    _Inout_ PULONGLONG Remaining,
    _In_ BOOLEAN Split
    )
{
    ULONG Size = 0x80000000u >> Zeros;
    ULONG Multiplier = Probe[FreeLeg];
    BOOLEAN Exact = Size <= MAX_EXACT_CLASS_SIZE;
    ULONG Choices = Exact ? Size : 1;
    ULONG Choice;

    for (Choice = 0; Choice < Choices; Choice++) {
        ULONG Occupied = 0;
        ULONG Index;

        if (*Remaining < Size) {
            *Remaining = 0;
            return TRUE;
        }
        *Remaining -= Size;
        *Tag += 32 * 32;
        Probe[FreeLeg] = Multiplier * (2u * Choice + 1u);
        for (Index = 0; Index < Size; Index++) {
            ULONG Key = ((2u * Index) + 1u) << Zeros;
            ULARGE_INTEGER Pair;
            ULONG A;
            ULONG B;

            Pair.QuadPart = Hash(Key, Probe, ~0u);
            if (Split) {
                Pair.HighPart |= 0x80000000u;
            }
            A = PhPinnedVertexRoot(Nodes, Capacity, *Tag, Pair.LowPart,
                                   &Occupied);
            B = PhPinnedVertexRoot(Nodes, Capacity, *Tag, Pair.HighPart,
                                   &Occupied);
            if (!Exact) {
                if (Occupied > Size) {
                    return TRUE;
                }
            } else if (A == B) {
                break;
            } else {
                Nodes[A].Parent = B;
            }
        }
        if (Exact && Index == Size) {
            return TRUE;
        }
    }
    return FALSE;
}

//
// An odd factor permutes the whole input class. A factor with S
// trailing zeros visits the same set as 2^S, including the zero
// product once S reaches the remaining word width. Test each set
// once. Two even factors always collapse a top-bit pair.
//
// Reserve trial numbers 1 through 1024 for the fixed-edge scans.
// Each class and multiplier choice uses a fresh tag above them.
//

static
BOOLEAN
PhClassForcesCycle(
    _Inout_updates_(Capacity) PPINNED_VERTEX Nodes,
    _In_ ULONG Capacity,
    _In_ ULONG Trial,
    _In_ ULONG Classes,
    _In_ PPERFECT_HASH_TABLE_SEEDED_HASH_EX Hash,
    _In_reads_(5) PULONG Seeds,
    _In_ ULONG FreeLeg,
    _In_ BOOLEAN FirstMayBeEven,
    _In_ BOOLEAN SecondMayBeEven,
    _Inout_ PULONGLONG Remaining,
    _In_ BOOLEAN Split
    )
{
    ULONG Tag = Trial;
    ULONG Probe[5] = { 0 };

    Probe[2] = Seeds[2];
    Probe[3] = Seeds[3];
    Probe[4] = Seeds[4];

    while (Classes) {
        ULONG Zeros = PhTrailingZeros32NonZero(Classes);
        ULONG Size = 0x80000000u >> Zeros;
        ULONG Width = 32 - Zeros;
        ULONG Choice;

        Classes &= Classes - 1;
        if (Size < 2 || Size > Capacity / 3) {
            continue;
        }

        //
        // Choice zero uses the pinned factors or odd representatives.
        // Each other choice makes exactly one free factor even.
        //

        for (Choice = 0; Choice <= 2 * Width; Choice++) {
            Probe[0] = Seeds[0];
            Probe[1] = Seeds[1];
            if (Choice > Width) {
                if (!SecondMayBeEven || !(Probe[0] & 1u)) {
                    continue;
                }
                Probe[1] = (ULONG)(1ULL << (Choice - Width));
            } else if (Choice) {
                if (!FirstMayBeEven || !(Probe[1] & 1u)) {
                    continue;
                }
                Probe[0] = (ULONG)(1ULL << Choice);
            }

            if (PhClassMayPeel(Nodes,
                               Capacity,
                               &Tag,
                               Zeros,
                               Hash,
                               Probe,
                               FreeLeg,
                               Remaining,
                               Split)) {
                break;
            }
        }

        //
        // The last complete trial can consume the entire budget.
        //

        if (Choice > 2 * Width) {
            return TRUE;
        }
        if (!*Remaining) {
            return FALSE;
        }
    }
    return FALSE;
}

//
// A dense map needs just a parent per vertex. Zero denotes a root.
// Store the parent plus one so vertex zero remains addressable.
//

static
ULONG
PhDenseVertexRoot(
    _Inout_ PULONG Parents,
    _In_ ULONG Vertex
    )
{
    ULONG Parent;

    while (Parents[Vertex]) {
        Parent = Parents[Vertex] - 1;
        if (!Parents[Parent]) {
            return Parent;
        }
        Parents[Vertex] = Parents[Parent];
        Vertex = Parents[Vertex] - 1;
    }
    return Vertex;
}

//
// A free final multiplier preserves zero. A normalized odd multiplier
// also preserves the high bit alone. Test the input to that multiplier
// after the pinned XOR shift or rotation. A missing count leaves only
// zero invariant across all counts.
//

static
BOOLEAN
PhFinalProductIsFixed(
    _In_ ULONG Product,
    _In_ BYTE Count,
    _In_ BOOLEAN XorShift,
    _In_ BOOLEAN NormalizedOnly
    )
{
    if (!Product) {
        return TRUE;
    }
    if (!Count) {
        return FALSE;
    }
    if (XorShift) {
        Product ^= Product >> (Count & 31u);
    } else {
        Product = RotateRight32(Product, Count & 31u);
    }
    return (!Product || (NormalizedOnly && Product == 0x80000000u));
}

//
// Return the lowest set bit before the common vertex shift. A free
// odd factor preserves it. Before a rotation or XOR shift by S, this
// argument requires at least S trailing zeros, so none of the free
// product bits can move below the shifted low bit. Zero contributes
// no evidence when the class varies or the product vanishes.
//

static
ULONG
PhProductClass(
    _In_ ULONG Key,
    _In_ ULONG Initial,
    _In_ ULONG Shift,
    _In_ ULONG Final,
    _In_ BOOLEAN XorShift
    )
{
    ULONG Word;

    if (Initial) {
        Word = Key * Initial;
    } else if (Key & ((1u << Shift) - 1u)) {
        return 0;
    } else {
        Word = Key;
    }
    if (XorShift) {
        Word ^= Word >> Shift;
    } else {
        Word = RotateRight32(Word, Shift);
    }
    if (Final) {
        Word *= Final;
    }
    return Word & (0u - Word);
}

//
// Count edges confined to a single class after both products. Both
// endpoints then draw from the same bounded set of vertices, even
// if repeated products map multiple keys to the same pair.
//

static
BOOLEAN
PhHasTransformedOrbit(
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_reads_(5) const ULONG *Seeds,
    _In_ BOOLEAN TwoMultiplies,
    _In_ BOOLEAN XorShift,
    _In_ BOOLEAN NormalizedOnly
    )
{
    ULONG Index;
    ULONG Counts[32] = { 0 };
    PULONG Words = (PULONG)Keys->KeyArrayBaseAddress;
    ULONG Initial1 = TwoMultiplies ? Seeds[0] : 1;
    ULONG Initial2 = TwoMultiplies ? Seeds[1] : 1;
    ULONG Shift1 = (Seeds[2] >> 8) & 31u;
    ULONG Shift2 = (Seeds[2] >> 16) & 31u;
    ULONG Final1 = TwoMultiplies ? Seeds[3] : Seeds[0];
    ULONG Final2 = TwoMultiplies ? Seeds[4] : Seeds[1];

    if (!NormalizedOnly && !(Initial1 && Initial2 && Final1 && Final2)) {
        return FALSE;
    }
    for (Index = 0; Index < Keys->NumberOfKeys.LowPart; Index++) {
        ULONG Key = Words[Index];
        ULONG Bit1 = PhProductClass(Key, Initial1, Shift1, Final1, XorShift);
        ULONG Bit2 = PhProductClass(Key, Initial2, Shift2, Final2, XorShift);

        if (Bit1 == Bit2 && PhSaturatesOrbit(Bit1, 31, Counts)) {
            return TRUE;
        }
    }
    return FALSE;
}

//
// The factors commute across a pinned zero rotation. Put a free
// factor first so that the same input-class analysis applies to
// either order. When both are pinned, put an even factor first to
// expose pairs collapsed by the product.
//

static
VOID
PhOrderZeroRotationFactors(
    _Inout_ PULONG Initial,
    _Inout_ PULONG Final
    )
{
    if (!*Final) {
        *Final = *Initial ? *Initial : 1;
        *Initial = 0;
    } else if ((*Initial & 1u) && !(*Final & 1u)) {
        ULONG Value = *Initial;

        *Initial = *Final;
        *Final = Value;
    }
}

//
// A complete trailing-zero class forces a cycle when both products
// cover the same set and the remaining transforms are identical.
// Leave the ordinary graph available when the seed search can break
// the cycle. Callers can also request a bipartite graph explicitly.
//

static
BOOLEAN
PhSeedsForceCycle(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ BOOLEAN Split,
    _Out_opt_ PBOOLEAN Incomplete
    )
{
    PPERFECT_HASH_KEYS Keys = Table->Keys;
    PPERFECT_HASH_CONTEXT Context = Table->Context;
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId = Table->HashFunctionId;
    ULONG Index;
    ULONG Count;
    ULONG Values[5] = { 0 };
    ULONG Mask = ~0u;
    ULONG_BYTES Counts;
    BYTE First = 0;
    BYTE Second = 0;
    PULONG Words;
    PULONGLONG WideWords;
    PPINNED_VERTEX Nodes = NULL;
    PULONG Parents = NULL;
    ULONG VertexCount = 0;
    ULONG Range = 0;
    ULONG Capacity = 0;
    ULONG MaxEdges = 0;
    BOOLEAN TrackEdges;
    PALLOCATOR Allocator = Table->Allocator;
    BOOLEAN Forced = TRUE;
    CHM01_NATIVE_HASH NativeHash;
    BOOLEAN Native = (Keys->KeySizeInBytes == sizeof(ULONGLONG));
    BOOLEAN HasCompleteOrbit = (Keys->State.ProjectionHasCompleteOrbit != 0);
    ULONGLONG Remaining;
    ULONGLONG PairedClasses = 0;
    ULONG PairedKeys = 0;
    ULONG EvenShift = 0;
    ULARGE_INTEGER Pair;
    ULONG Cap = Context->FixedAttempts ?
                Context->FixedAttempts : Context->MaxAttempts;
    ULONG Threshold = Context->ResizeTableThreshold;
    BOOLEAN NormalizedOnly;
    BOOLEAN BothOdd;
    BOOLEAN FirstFree = FALSE;
    BOOLEAN SecondFree = FALSE;
    BOOLEAN TestPinnedLeg = FALSE;
    BOOLEAN Rotate;
    BOOLEAN TwoMultiplies;
    BOOLEAN FirstErased = FALSE;
    BOOLEAN SecondErased = FALSE;
    BOOLEAN FirstPinned;
    BOOLEAN SecondPinned;
    BOOLEAN XorShift;
    ULONG Byte1Choices = 0;
    ULONG Byte2Choices = 0;
    ULONG FirstChoices = 1;
    ULONG SecondChoices = 1;
    ULONG Draws = ~0u;
    ULONG FirstCount;
    ULONG SecondCount;
    ULONG Offset = 0;
    PVALUE_ARRAY Seeds = Context->UserSeeds;
    PPERFECT_HASH_TABLE_SEEDED_HASH_EX Hash;

    //
    // The two banks cannot share a vertex. In a split graph only a
    // cycle among multiple fixed edges can rule out a shift pair.
    //

    if (Incomplete) {
        *Incomplete = FALSE;
    }
    Rotate = (HashFunctionId == PerfectHashHashMulshrolate2RXFunctionId);
    TrackEdges = (Keys->File && Keys->NumberOfKeys.LowPart > 1 &&
                  Table->MaskFunctionId == PerfectHashAndMaskFunctionId &&
                  PhHasSeedOverride(Table));
    if (Split && !TrackEdges) {
        return FALSE;
    }

    if (Seeds && Seeds->Values && Seeds->ValueSizeInBytes == sizeof(ULONG)) {
        Count = Seeds->NumberOfValues;
        if (Count > ARRAYSIZE(Values)) {
            Count = ARRAYSIZE(Values);
        }
        for (Index = 0; Index < Count; Index++) {
            Values[Index] = Seeds->Values[Index];
        }
    }

    //
    // GraphApplyUserSeeds overrides weighted choices byte by byte.
    //

    Counts.AsULong = Values[2];
    if (Table->TableCreateParameters->Flags.HasSeedMaskCounts) {
        if (!Counts.Byte1) {
            Counts.Byte1 = PhWeightedSeedByte(
                Context->Seed3Byte1MaskCounts,
                1,
                HashFunctionId != PerfectHashHashMultiplyShiftRFunctionId,
                &Byte1Choices
            );
        }
        if (!Counts.Byte2) {
            Counts.Byte2 = PhWeightedSeedByte(
                Context->Seed3Byte2MaskCounts,
                2,
                FALSE,
                &Byte2Choices
            );
        }
        Values[2] = Counts.AsULong;
    }

    //
    // GraphLoadNewSeeds admits the first raw draw at attempt 68.
    // GraphResetForAttempt stops late Chm01 workers on projected
    // keys. Chm02 bounds the reservation itself.
    //

    NormalizedOnly = (
        !IsDisableOddSeeds(Table) && !Table->CuAttemptStride &&
        ((Threshold && Threshold < 68) || (Cap && Cap < 68))
    );

    if (HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
        if (Counts.Byte2 && !(Counts.Byte2 & 31u)) {
            PhOrderZeroRotationFactors(&Values[0], &Values[3]);
        }
        if (Counts.Byte3 && !(Counts.Byte3 & 31u)) {
            PhOrderZeroRotationFactors(&Values[1], &Values[4]);
        }
    }

    //
    // A pinned x ^ (x >> 0) erases a leg regardless of its multipliers.
    // Otherwise the first multiplier must be known.
    //

    XorShift = (
        HashFunctionId == PerfectHashHashXorShiftMultiplyRXFunctionId ||
        HashFunctionId == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId
    );
    if (XorShift) {
        FirstErased = Counts.Byte2 && !(Counts.Byte2 & 31u);
        SecondErased = Counts.Byte3 && !(Counts.Byte3 & 31u);
    }

    TwoMultiplies = (
        HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId ||
        HashFunctionId == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId
    );
    FirstPinned = (FirstErased || !TwoMultiplies || Values[3]);
    SecondPinned = (SecondErased || !TwoMultiplies || Values[4]);

    //
    // A forest needs more vertices than edges. An even final factor
    // confines a leg to multiples of a power of two before the common
    // shift. The possible ranges are nested in a shared bank. Check
    // independent MultiplyShiftR shifts separately for each trial.
    //

    if (HashFunctionId != PerfectHashHashMultiplyShiftRFunctionId &&
        Table->MaskFunctionId == PerfectHashAndMaskFunctionId) {
        ULONG Shift = Counts.Byte1 & 31u;
        ULONGLONG Limit1 = 1ULL << (32 - Shift);
        ULONGLONG Limit2 = Limit1;
        ULONGLONG Vertices;

        if (TwoMultiplies || XorShift) {
            ULONG Final1 = TwoMultiplies ? Values[3] : Values[0];
            ULONG Final2 = TwoMultiplies ? Values[4] : Values[1];

            if (FirstErased) {
                Limit1 = 1;
            } else if (Final1) {
                Limit1 = min(Limit1,
                             1ULL << (32 - PhTrailingZeros32NonZero(Final1)));
            }
            if (SecondErased) {
                Limit2 = 1;
            } else if (Final2) {
                Limit2 = min(Limit2,
                             1ULL << (32 - PhTrailingZeros32NonZero(Final2)));
            }
        }
        Vertices = Split ? Limit1 + Limit2 : max(Limit1, Limit2);
        if (Keys->NumberOfKeys.QuadPart >= Vertices) {
            return TRUE;
        }
    }

    //
    // GraphApplyUserSeeds checks a byte before GraphApplySeedMasks
    // reduces it to five bits. A nonzero byte can pin a zero count.
    //

    if (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
        First = Counts.Byte1;
        Second = Counts.Byte2;
    } else if (HashFunctionId != PerfectHashHashMultiplyShiftRXFunctionId) {
        First = Counts.Byte2;
        Second = Counts.Byte3;
    }

    //
    // Free shifts and rotations can make an orbit scan unnecessary.
    // Keep checking a pinned final shift when normalized rotations
    // exclude zero. For example, rotating bit 31 by any nonzero count
    // moves it below the only bit retained by a final shift of 31.
    //

    if ((!Values[0] || !Values[1]) && !First && !Second && !Byte2Choices &&
        ((Rotate && (!NormalizedOnly || !Counts.Byte1)) ||
         (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId &&
          !Byte1Choices))) {
        goto Inconclusive;
    }

    //
    // Only odd multipliers permute the class. Two even multipliers
    // collapse a high-bit pair to the same edge on either graph.
    // Let the solver report that failure. The per-word test below
    // still catches a singleton mapped to zero.
    //
    // Free factors start odd. GraphLoadNewSeeds can alternate parity
    // on the second attempt for MultiplyShiftR, MultiplyShiftRX and
    // Mulshrolate2RX. Other factors stay odd until the first raw draw.
    //

    if (NormalizedOnly &&
        (XorShift || TwoMultiplies || Threshold == 1 || Cap == 1)) {
        BothOdd = ((!Values[0] || (Values[0] & 1u)) &&
                   (!Values[1] || (Values[1] & 1u)));
    } else {
        BothOdd = ((Values[0] & Values[1] & 1u) != 0);
    }

    //
    // The projection loader caches this property. Check decoded words
    // and native keys only when the seed constraints make it relevant.
    //

    if ((!Keys->State.HasNewProjection || HasCompleteOrbit) &&
        (!Values[0] || !Values[1]) &&
        (Rotate || (TwoMultiplies && FirstPinned && SecondPinned) ||
         (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId &&
          (Values[0] | Values[1]) && !((Values[0] | Values[1]) & 1u)))) {
        ULONG HighBit = Native ? 63 : 31;
        ULONG Pinned = Values[0] | Values[1];
        ULONGLONG Classes;

        Classes = PhCompleteOrbitMask(Keys->KeyArrayBaseAddress,
                                      Keys->NumberOfKeys.LowPart,
                                      Native);
        HasCompleteOrbit = (Classes != 0);
        if (Classes & ~(1ULL << HighBit)) {
            ULONG LowBit = PhTrailingZeros64NonZero(Classes);

            PairedKeys = 1u << (HighBit - LowBit);
            PairedClasses = Classes;

            //
            // A pinned even factor collapses a top-bit pair.
            // The other factor must retain odd parity on every
            // successful draw. Keep classes whose pinned product
            // is constant for the fixed-edge scan.
            //

            if (Pinned) {
                EvenShift = PhTrailingZeros32NonZero(Pinned);
            }
            if (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
                PairedClasses &= ~0ULL << (HighBit - EvenShift);
            }
        }
    } else if (!Split && !Keys->State.HasNewProjection &&
               HashFunctionId != PerfectHashHashXorShiftMultiplyRXFunctionId &&
               (BothOdd || (NormalizedOnly && TwoMultiplies))) {
        HasCompleteOrbit = (
            PhCompleteOrbitMask(Keys->KeyArrayBaseAddress,
                                Keys->NumberOfKeys.LowPart,
                                Native) != 0
        );
    }
    if (HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId) {
        if (!Split && BothOdd && HasCompleteOrbit) {
            return TRUE;
        }
    } else {
        if (!Split && First && Second && (TwoMultiplies || XorShift) &&
            PhHasTransformedOrbit(Keys,
                                  Values,
                                  TwoMultiplies,
                                  XorShift,
                                  NormalizedOnly || EvenShift != 0)) {
            return TRUE;
        }

        //
        // The original class also suffices when both legs apply
        // identical transforms after their first odd multipliers.
        //

        if (!Split && First && Second && BothOdd && HasCompleteOrbit &&
            ((First ^ Second) & 31u) == 0 &&
            HashFunctionId != PerfectHashHashXorShiftMultiplyRXFunctionId &&
            (!TwoMultiplies || (Values[3] && Values[3] == Values[4]))) {
            return TRUE;
        }
    }

    //
    // Substitute one for a free final factor only on words whose
    // product is invariant. XorShiftMultiplyRX has no initial factor.
    //

    if (HashFunctionId == PerfectHashHashXorShiftMultiplyRXFunctionId) {
        FirstPinned = (FirstErased || Values[0]);
        SecondPinned = (SecondErased || Values[1]);
        if (!FirstPinned) {
            Values[0] = 1;
        }
        if (!SecondPinned) {
            Values[1] = 1;
        }
    } else if (TwoMultiplies) {
        if (!FirstPinned) {
            Values[3] = 1;
        }
        if (!SecondPinned) {
            Values[4] = 1;
        }
    }

    //
    // Use an odd representative when the selected bits or the
    // complete set of edges cannot change on a successful draw.
    // Otherwise a free multiplier can still leave too few distinct
    // endpoints. We cannot conclude that a split graph would peel.
    //

    FirstFree = (!FirstErased && !Values[0]);
    SecondFree = (!SecondErased && !Values[1]);

    if (FirstFree || SecondFree) {
        if (TwoMultiplies) {
            //
            // With both factors free only the high bit alone can
            // survive every normalized draw unchanged. This singleton
            // cannot make a cycle in disjoint banks.
            //

            if ((FirstFree && !FirstPinned) ||
                (SecondFree && !SecondPinned)) {
                if (Split || !NormalizedOnly || !HasCompleteOrbit) {
                    goto Inconclusive;
                }
                TrackEdges = FALSE;
            }
        } else if (HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId) {
            //
            // When the caller cannot split, check whether the pinned
            // leg alone would let every edge peel. Leave the other
            // multiplier at zero so all of its endpoints coincide.
            //

            if (!Incomplete || Native || FirstFree == SecondFree) {
                goto Inconclusive;
            }
            TestPinnedLeg = TRUE;
        }
        if (FirstFree && !TestPinnedLeg) {
            Values[0] = 1;
        }
        if (SecondFree && !TestPinnedLeg) {
            Values[1] = 1;
        }
    }

    if ((!FirstPinned && !Byte2Choices && (Values[0] & 1u) &&
         (!NormalizedOnly || !First)) ||
        (!SecondPinned && (Values[1] & 1u) &&
         (!NormalizedOnly || !Second))) {
        goto Inconclusive;
    }

    //
    // Test at the largest reachable And graph. Equal vertices there
    // coincide at every smaller power of two as well.
    // Both CHM solvers start with at least eight
    // edges and twice as many vertices.
    // Use the resolved sidecar size unless initial resizes override
    // it. Those resizes already count towards the limit.
    //

    {
        ULONG Bits = 4;
        ULONG Shift;
        ULONG Initial = Context->InitialResizes;
        ULONG Limit = Context->ResizeLimit;
        ULONGLONG Size = Table->RequestedNumberOfTableElements.QuadPart;

        //
        // Chm02 reserves from a solve-wide budget before checking
        // for growth. Each resize must leave at least one attempt.
        // Zero disables the Chm02 resize threshold.
        //

        if (Table->AlgorithmId == PerfectHashChm02AlgorithmId) {
            if (!Threshold) {
                Limit = Initial;
            } else if (Cap && Limit > Initial) {
                ULONG Available = (Cap - 1) / Threshold;

                if (Available < Limit - Initial) {
                    Limit = Initial + Available;
                }
            }
        } else if (Cap && Cap < Threshold) {
            //
            // Chm01 checks growth first and resets the attempt count
            // after a resize. A smaller hard cap prevents growth.
            //

            Limit = Initial;
        }
        if (Size && !Initial) {
            Bits = 1;
            while (Bits < 31 && (1ULL << Bits) < Size) {
                Bits++;
            }
        } else {
            while (Bits < 31 &&
                   (1u << (Bits - 1)) < Keys->NumberOfKeys.LowPart) {
                Bits++;
            }
            if (Initial > Limit) {
                Limit = Initial;
            }
        }

        //
        // On normalized draws independent RX counts are nonzero.
        // MultiplyShiftR can draw at most the shift of the smallest
        // bank. Splitting halves each bank, admitting one more shift.
        // Weighted and explicit bytes override normalization.
        //

        if (Split && Bits <= 1) {
            return FALSE;
        }
        if (NormalizedOnly) {
            if (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
                ULONG Minimum = Initial < 31 - Bits ? Bits + Initial : 31;

                if (Split) {
                    Minimum--;
                }
                Draws >>= Minimum - 1;
            } else {
                Draws &= ~1u;
            }
        }

        Bits += (Limit < 31 - Bits ? Limit : 31 - Bits);
        VertexCount = 1u << Bits;
        if (Split) {
            Bits--;
        }
        Shift = 32 - Bits;
        if (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
            Mask = (1u << Bits) - 1u;
        } else {
            if ((Counts.Byte1 & 31u) < Shift) {
                Counts.Byte1 = (BYTE)Shift;
                Values[2] = Counts.AsULong;
            }
        }
    }

    //
    // A set bit marks an admissible count. A fixed byte is already
    // present in Counts and needs only the zero (no change) trial.
    //

    if (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
        if (!First) {
            FirstChoices = Byte1Choices ? Byte1Choices : Draws;
        }
        if (!Second) {
            SecondChoices = Byte2Choices ? Byte2Choices : Draws;
        }
    } else if (HashFunctionId != PerfectHashHashMultiplyShiftRXFunctionId) {
        Offset = 8;
        if (!First && (FirstPinned || Byte2Choices)) {
            FirstChoices = Byte2Choices ? Byte2Choices : Draws;
        }
        if (!Second && SecondPinned) {
            SecondChoices = Draws;
        }
    }

    //
    // Share the vertex map between the class counts and the edge scan.
    // Each class reuses the slots of the preceding class.
    //

    if (TrackEdges && PairedKeys && (Rotate || TwoMultiplies)) {
        ULONG Limit = MAX_PINNED_VERTEX_BYTES / (3 * sizeof(*Nodes));
        ULONG Size = min(PairedKeys, Limit);

        Capacity = 3 * Size;
        Nodes = Allocator->Vtbl->Calloc(Allocator, Capacity, sizeof(*Nodes));
        if (Nodes) {
            MaxEdges = Size;
        }
    }

    //
    // Different words can rule out different shift pairs. Stop at the
    // first pair without a forced cycle. Start each scan at the last
    // conflicting word so a persistent self-loop costs one hash per pair.
    //
    // Bound aggregate work across all shift pairs, products and map
    // retries. Allow a fixed budget for small classes plus linear work
    // for larger inputs. A partial proof leaves the choice to the solver.
    //

    Remaining = (1ULL << 20) + 16ULL * Keys->NumberOfKeys.LowPart;
    Index = 0;
    Words = (PULONG)Keys->KeyArrayBaseAddress;
    WideWords = (PULONGLONG)Keys->KeyArrayBaseAddress;
    Hash = SeededHashExRoutines[HashFunctionId];
    for (FirstCount = 0; FirstCount < 32; FirstCount++) {
        if (!(FirstChoices & (1u << FirstCount))) {
            continue;
        }
        for (SecondCount = 0; SecondCount < 32; SecondCount++) {
            BOOLEAN ClearParents;
            BOOLEAN Skipped;
            BYTE FirstShift = First;
            ULONG Fixed;
            ULONG FreeRange = 0;
            ULONG TrialMask = Mask;
            ULONG Trial = 1 + (FirstCount * 32) + SecondCount;
            ULONGLONG PermutedClasses = PairedClasses;
            ULONGLONG VariableBits = 0;
            ULONG VariableClasses = 0;
            BOOLEAN Alternate = FALSE;

            if (!(SecondChoices & (1u << SecondCount))) {
                continue;
            }

            //
            // A normalized free shift of S is possible only through
            // 32 - S vertex bits. Use the largest graph admitting
            // both draws. Pinned bytes and weights bypass the limit.
            //

            if (NormalizedOnly &&
                HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
                if (!First && !Byte1Choices) {
                    TrialMask &= ~0u >> FirstCount;
                }
                if (!Second && !Byte2Choices) {
                    TrialMask &= ~0u >> SecondCount;
                }
            }

            if (!First && Byte2Choices) {
                FirstShift = FirstCount ? (BYTE)FirstCount : 32;
            }
            Values[2] = Counts.AsULong |
                        ((FirstCount | (SecondCount << 8)) << Offset);

            if (Rotate ||
                HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
                ULONG Shift1 = (Values[2] >> Offset) & 31u;
                ULONG Shift2 = (Values[2] >> (Offset + 8)) & 31u;
                ULONG Selected = TrialMask;

                if (Rotate) {
                    Selected = ~0u << (Counts.Byte1 & 31u);
                } else {
                    ULONG Max1 = TrialMask & (~0u >> Shift1);
                    ULONG Max2 = TrialMask & (~0u >> Shift2);
                    ULONGLONG Vertices;

                    //
                    // The odd leg must retain the top bit to break
                    // the pair, and cover at least the complete class.
                    // A compensating shift puts the even endpoints
                    // among the odd ones in a shared bank.
                    //

                    if (PairedKeys) {
                        ULONG OddCount = FirstFree ? Shift1 : Shift2;
                        ULONG EvenCount = FirstFree ? Shift2 : Shift1;
                        ULONGLONG OddRange = 1ULL << (32 - OddCount);

                        if (OddRange > TrialMask + 1ULL ||
                            OddRange < PairedKeys ||
                            (!Split && PairedKeys >= (1u << EvenShift) &&
                             EvenCount == OddCount + EvenShift)) {
                            continue;
                        }
                    }

                    //
                    // A classic graph shares the larger vertex range.
                    // Disjoint banks contribute both ranges.
                    //

                    if (Split) {
                        Vertices = (ULONGLONG)Max1 + Max2 + 2;
                    } else {
                        Vertices = (Max1 > Max2 ? Max1 : Max2) + 1ULL;
                        if (FirstFree != SecondFree) {
                            ULONG Last = FirstFree ? Max1 : Max2;

                            if (Last < Keys->NumberOfKeys.LowPart) {
                                FreeRange = Last + 1;
                            }
                        }
                        if (BothOdd && HasCompleteOrbit && Shift1 == Shift2) {
                            continue;
                        }
                    }
                    if (Keys->NumberOfKeys.QuadPart >= Vertices) {
                        continue;
                    }
                }

                //
                // For equal shifts GraphLoadNewSeeds can make one
                // free leg even on alternate attempts. It chooses the
                // second leg when both are free.
                //

                Alternate = (!Split && !BothOdd && Shift1 == Shift2 &&
                             (Values[0] & Values[1] & 1u) != 0);
                if (FirstFree) {
                    VariableBits = PhVariableProductBits(
                        Selected,
                        Shift1,
                        Rotate,
                        Native,
                        NormalizedOnly && (!Alternate || SecondFree)
                    );
                }
                if (SecondFree) {
                    VariableBits |= PhVariableProductBits(
                        Selected,
                        Shift2,
                        Rotate,
                        Native,
                        NormalizedOnly && !Alternate
                    );
                }
            } else if (TwoMultiplies) {
                if (FirstFree) {
                    VariableClasses = PhVariableKeyClasses(
                        Values[3],
                        (Values[2] >> 8) & 31u,
                        FirstPinned ? (Values[2] & 31u) : 0,
                        XorShift,
                        NormalizedOnly
                    );
                }
                if (SecondFree) {
                    VariableClasses |= PhVariableKeyClasses(
                        Values[4],
                        (Values[2] >> 16) & 31u,
                        SecondPinned ? (Values[2] & 31u) : 0,
                        XorShift,
                        NormalizedOnly
                    );
                }
            }
            if (PairedClasses && (Rotate || TwoMultiplies)) {
                BOOLEAN FirstRaw;
                BOOLEAN SecondRaw;

                FirstRaw = FirstFree &&
                           (!NormalizedOnly || (Alternate && !SecondFree));
                SecondRaw = SecondFree && (!NormalizedOnly || Alternate);
                if (Nodes &&
                    PhClassForcesCycle(Nodes,
                                       Capacity,
                                       Trial,
                                       (ULONG)PairedClasses,
                                       Hash,
                                       Values,
                                       FirstFree ? 0 : 1,
                                       FirstRaw,
                                       SecondRaw,
                                       &Remaining,
                                       Split)) {
                    continue;
                }

                //
                // When one leg is constant over the complete class
                // and the other only permutes it, even the pairings
                // are fixed as a set. Include them in the edge scan.
                //

                if (FirstFree != SecondFree &&
                    (EvenShift || (!FirstRaw && !SecondRaw))) {
                    ULONG OffsetBits = FirstFree ? 16 : 8;
                    ULONG Shift = (Values[2] >> OffsetBits) & 31u;
                    ULONG Final = Rotate ? 1 : Values[FirstFree ? 4 : 3];
                    ULONG Variable;

                    Variable = PhVariableKeyClasses(Final,
                                                    Shift,
                                                    Values[2] & 31u,
                                                    XorShift,
                                                    TRUE);
                    PermutedClasses &= ~(ULONGLONG)(Variable >> EvenShift);
                } else {
                    PermutedClasses = 0;
                }
            }
            if (Native) {
                PhChm01PrepareHash64(Table, Values, &NativeHash);
                NativeHash.Mask = TrialMask;
            }

            //
            // The free leg cannot leave its vertex range. If N
            // fixed endpoints also land in that range of N vertices,
            // those N edges force a cycle, even on a partial class.
            //

            if (FreeRange) {
                ULONG Inside = 0;

                for (Count = 0; Count < Keys->NumberOfKeys.LowPart; Count++) {
                    ULONG Vertex;

                    if (!Remaining) {
                        goto Inconclusive;
                    }
                    Remaining--;
                    if (Native) {
                        Pair.QuadPart = PhChm01HashPair64(Table,
                                                          WideWords[Count],
                                                          &NativeHash);
                    } else {
                        Pair.QuadPart = Hash(Words[Count], Values, TrialMask);
                    }
                    Vertex = FirstFree ? Pair.HighPart : Pair.LowPart;
                    if (Vertex < FreeRange && ++Inside == FreeRange) {
                        break;
                    }
                }
                if (Inside == FreeRange) {
                    continue;
                }
            }

ScanEdges:

            ClearParents = TRUE;
            Skipped = FALSE;
            Fixed = 0;
            for (Count = 0; Count < Keys->NumberOfKeys.LowPart; Count++) {
                ULONGLONG Key = Native ? WideWords[Index] : Words[Index];
                ULONGLONG Lowest = Key & (~Key + 1ULL);
                ULONG Word = (ULONG)Key;

                if (!Remaining) {
                    goto Inconclusive;
                }
                Remaining--;

                //
                // Only 32-bit hashes can leave a final multiplier free.
                // Native R and RX always consume the entire Key.
                //

                if (((Lowest & PermutedClasses) ||
                     ((!Key || Lowest > VariableBits) &&
                      !(Lowest & VariableClasses))) &&
                    (FirstPinned ||
                     PhFinalProductIsFixed(Word * Values[0],
                                           FirstShift,
                                           XorShift,
                                           NormalizedOnly)) &&
                    (SecondPinned ||
                     PhFinalProductIsFixed(Word * Values[1],
                                           Second,
                                           XorShift,
                                           NormalizedOnly)) &&
                    (!TrackEdges || ++Fixed <= MaxEdges)) {
                    if (Native) {
                        Pair.QuadPart = PhChm01HashPair64(Table,
                                                          Key,
                                                          &NativeHash);
                    } else {
                        Pair.QuadPart = Hash(Word, Values, TrialMask);
                    }
                    if (!Split && Pair.LowPart == Pair.HighPart) {
                        break;
                    }
                    if (Parents && Pair.LowPart < Range &&
                        Pair.HighPart < Range) {
                        ULONG A;
                        ULONG B;

                        //
                        // A persistent self-loop can reject every trial
                        // without touching the dense array.
                        //

                        if (ClearParents) {
                            if (Remaining < Capacity) {
                                goto Inconclusive;
                            }
                            Remaining -= Capacity;
                            ZeroInline(Parents, Capacity * sizeof(*Parents));
                            ClearParents = FALSE;
                        }
                        if (Split) {
                            Pair.HighPart += Range;
                        }
                        A = PhDenseVertexRoot(Parents, Pair.LowPart);
                        B = PhDenseVertexRoot(Parents, Pair.HighPart);
                        if (A == B) {
                            break;
                        }
                        Parents[A] = B + 1;
                    } else if (Nodes) {
                        ULONG A;
                        ULONG B;

                        if (Split) {
                            Pair.HighPart |= 0x80000000u;
                        }
                        A = PhPinnedVertexRoot(Nodes,
                                               Capacity,
                                               Trial,
                                               Pair.LowPart,
                                               NULL);
                        B = PhPinnedVertexRoot(Nodes,
                                               Capacity,
                                               Trial,
                                               Pair.HighPart,
                                               NULL);
                        if (A == B) {
                            break;
                        }
                        Nodes[A].Parent = B;
                    } else if (!TrackEdges) {
                        Skipped = TRUE;
                    }
                } else {
                    //
                    // Variable endpoints can still coincide for every
                    // draw. Their absence cannot certify a split.
                    //

                    Skipped = TRUE;
                }
                if (++Index == Keys->NumberOfKeys.LowPart) {
                    Index = 0;
                }
            }
            if (Fixed > MaxEdges) {
                //
                // Reserve two endpoints per fixed edge plus probing
                // space. Reuse the map for subsequent shift pairs.
                // If the sparse map would exceed its budget, use a
                // dense parent array. For larger graphs, check the
                // subgraph that fits, with equal room in both banks.
                // A cycle found there is conclusive. Leave any other
                // cycles to the bounded solver. Always test self-loops.
                //

                if (Nodes) {
                    Allocator->Vtbl->FreePointer(Allocator, PPV(&Nodes));
                }
                if (Fixed <= MAX_PINNED_VERTEX_BYTES / (3 * sizeof(*Nodes))) {
                    Capacity = Fixed * 3;
                    Nodes = Allocator->Vtbl->Calloc(Allocator,
                                                    Capacity,
                                                    sizeof(*Nodes));
                } else {
                    Capacity = MAX_PINNED_VERTEX_BYTES / sizeof(*Parents);
                    if (VertexCount < Capacity) {
                        Capacity = VertexCount;
                    }
                    Range = Split ? Capacity >> 1 : Capacity;
                    Parents = Allocator->Vtbl->Malloc(
                        Allocator,
                        Capacity * sizeof(*Parents)
                    );
                }
                MaxEdges = Fixed;
                TrackEdges = (Nodes != NULL);
                goto ScanEdges;
            }
            if (Count == Keys->NumberOfKeys.LowPart) {
                if (Incomplete) {
                    *Incomplete = Skipped;
                }
                Forced = FALSE;
                goto End;
            }
        }
    }
    //
    // A cycle with an artificially collapsed leg says nothing about
    // whether the actual free multiplier can separate those edges.
    //

    if (!TestPinnedLeg) {
        goto End;
    }

Inconclusive:
    if (Incomplete) {
        *Incomplete = TRUE;
    }
    Forced = FALSE;

End:
    if (Parents) {
        Allocator->Vtbl->FreePointer(Allocator, PPV(&Parents));
    }
    if (Nodes) {
        Allocator->Vtbl->FreePointer(Allocator, PPV(&Nodes));
    }
    return Forced;
}

PERFECT_HASH_TABLE_CREATE PerfectHashTableCreate;

_Use_decl_annotations_
HRESULT
PerfectHashTableCreate(
    PPERFECT_HASH_TABLE Table,
    PPERFECT_HASH_CONTEXT Context,
    PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    PPERFECT_HASH_KEYS Keys,
    PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlagsPointer,
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    )
/*++

Routine Description:

    Creates a perfect hash table.

Arguments:

    Table - Supplies a perfect hash table instance for which the creation
        operation will be performed.

    Context - Supplies a pointer to an initialized PERFECT_HASH_CONTEXT
        structure that can be used by the underlying algorithm in order to
        search for perfect hash solutions in parallel.  The context must not
        be locked; this routine will acquire the context's lock exclusively
        for its duration.

    AlgorithmId - Supplies the algorithm to use.

    HashFunctionId - Supplies the hash function to use.

    MaskFunctionId - Supplies the type of masking to use.  The algorithm and
        hash function must both support the requested masking type.

    Keys - Supplies a pointer to a PERFECT_HASH_KEYS interface.

    TableCreateFlags - Optionally supplies a pointer to a context create
        table flags structure that can be used to customize table creation.

    TableCreateParameters - Optionally supplies a pointer to a table create
        parameters structure that can be used to further customize table
        creation behavior.

Return Value:

    S_OK - Table created successfully.

    The following error codes may also be returned.  Note that this list is not
    guaranteed to be exhaustive; that is, error codes other than the ones listed
    below may also be returned.

    E_POINTER - Table, Context or Keys parameters were NULL.

    E_UNEXPECTED - Internal error.

    E_OUTOFMEMORY - Out of memory.

    PH_E_INVALID_ALGORITHM_ID - Invalid algorithm ID.

    PH_E_INVALID_HASH_FUNCTION_ID - Invalid hash function ID.

    PH_E_INVALID_MASK_FUNCTION_ID - Invalid mask function ID.

    PH_E_INVALID_TABLE_CREATE_FLAGS - Invalid table creation flags.

    PH_E_TABLE_LOCKED - The table is locked.

    PH_E_CONTEXT_LOCKED - The context is locked.

    PH_E_KEYS_FILE_NAME_NOT_VALID_C_IDENTIFIER - The file name component of
        the keys path contained characters that prevented it from being
        considered a valid C identifier.  As this name is used to generate
        various C structures, it must be valid.

    PH_E_BASE_NAME_INVALID_C_IDENTIFIER - The table base name component was
        not a valid C identifier.

    PH_E_CONTEXT_BASE_OUTPUT_DIRECTORY_NOT_SET - The base output directory
        has not been set for the context.

    PH_E_NO_INDEX_IMPL_C_STRING_FOUND - No C representation of the Index()
        implementation routine was found for the given algorithm, hash function
        and masking type.

    PH_E_NUM_TABLE_CREATE_PARMS_IS_ZERO_BUT_PARAM_POINTER_NOT_NULL - The number
        of table create params is zero but the parameters pointer is not null.

    PH_E_INVALID_SEED_MASKS_STRUCTURE_SIZE - The size of the seed masks
        structure is too small (that is, the given graph indicates that it is
        using more seeds than can be currently captured by the SEED_MASKS
        structure).

--*/
{
    PRTL Rtl;
    PALLOCATOR Allocator;
    HRESULT Result = S_OK;
    HRESULT CloseResult;
    HRESULT CreateValuesResult;
    ULONG NumberOfSeeds;
    ULONG NumberOfMasks;
    PCSEED_MASKS SeedMasks;
    BOOLEAN CheckCycles;
    BOOLEAN CanSplit;
    BOOLEAN Incomplete = FALSE;
    BOOLEAN CustomBanks;
    ULONG ParameterIndex;
    PH_FAST_RANGE_OPTIONS Banks = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    PPERFECT_HASH_FILE TableSizeFile = NULL;
    PULARGE_INTEGER RequestedNumberOfTableElements;
    LARGE_INTEGER EmptyEndOfFile = { 0 };
    PLARGE_INTEGER EndOfFile;
#ifdef PH_WINDOWS
    BOOLEAN OwnLowMemoryEvent = FALSE;
#endif
    static const PERFECT_HASH_TABLE_CREATE_PARAMETERS EmptyParameters = {
        sizeof(PERFECT_HASH_TABLE_CREATE_PARAMETERS),
        0,
        NULL,
        NULL,
        { 0 },
        0
    };

    C_ASSERT(sizeof(*Table->Coverage16) > sizeof(*Table->Coverage));

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    } else {
        Rtl = Table->Rtl;
        Allocator = Table->Allocator;
    }

    if (!ARGUMENT_PRESENT(Context)) {
        return E_POINTER;
    }

    if (!ARGUMENT_PRESENT(Keys)) {
        return E_POINTER;
    }

    if (Keys->NumberOfKeys.QuadPart > PH_MAXIMUM_CHM_KEYS) {
        return PH_E_TOO_MANY_KEYS;
    }

    VALIDATE_FLAGS(TableCreate, TABLE_CREATE, ULongLong);

    //
    // Select the layout before binding the index routine or validating
    // solver options.  Direct Create callers can bypass argument parsing.
    //

    if (TableCreateParameters) {
        if ((TableCreateParameters->NumberOfElements == 0) !=
            (TableCreateParameters->Params == NULL)) {
            return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
        }
        for (ParameterIndex = 0;
             ParameterIndex < TableCreateParameters->NumberOfElements;
             ParameterIndex++) {
            PPERFECT_HASH_TABLE_CREATE_PARAMETER Param =
                &TableCreateParameters->Params[ParameterIndex];

            switch ((ULONG)Param->Id) {
                case TableCreateParameterFastRangeBank1RatioId:
                case TableCreateParameterFastRangeBank2RatioId:
                    if (!(Param->AsDouble > 0.0 &&
                          Param->AsDouble <= 4294967295.0)) {
                        return E_INVALIDARG;
                    }
                    if (Param->Id == TableCreateParameterFastRangeBank1RatioId) {
                        Banks.Ratio1 = Param->AsDouble;
                    } else {
                        Banks.Ratio2 = Param->AsDouble;
                    }
                    break;

                case TableCreateParameterFastRangeBank1ElementsId:
                case TableCreateParameterFastRangeBank2ElementsId:
                    if (!Param->AsULong) {
                        return E_INVALIDARG;
                    }
                    if (Param->Id ==
                        TableCreateParameterFastRangeBank1ElementsId) {
                        Banks.Elements1 = Param->AsULong;
                    } else {
                        Banks.Elements2 = Param->AsULong;
                    }
                    break;

                case TableCreateParameterFastRangeAsymmetryPresetId:
                    if (Param->AsULong > FastRangePresetL3) {
                        return E_INVALIDARG;
                    }
                    Banks.Preset = Param->AsULong;
                    break;

                default:
                    continue;
            }
        }
    }

    if ((Banks.Ratio1 && Banks.Elements1) ||
        (Banks.Ratio2 && Banks.Elements2) ||
        (Banks.Preset && (Banks.Ratio1 || Banks.Ratio2 ||
                          Banks.Elements1 || Banks.Elements2))) {
        return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
    }

    CustomBanks = (Banks.Preset || Banks.Ratio1 || Banks.Ratio2 ||
                   Banks.Elements1 || Banks.Elements2);
    if (CustomBanks) {
        TableCreateFlags.UseFastRange = TRUE;
        TableCreateFlags.UseCacheSkew = !TableCreateFlags.DisableCacheSkew;
    } else if (TableCreateFlags.UseCacheSkew && !TableCreateFlags.UseFastRange) {
        return PH_E_INVALID_TABLE_CREATE_FLAGS;
    }

#ifdef PH_ONLINE_ONLY
    if (TableCreateFlags.BinaryOnly) {
        return PH_E_INVALID_TABLE_CREATE_FLAGS;
    }
    TableCreateFlags.NoFileIo = TRUE;
#endif

    if (!IsValidPerfectHashAlgorithmId(AlgorithmId)) {
        return PH_E_INVALID_ALGORITHM_ID;
    }

    if (TableCreateFlags.TuneBestGraph) {
        if (AlgorithmId != PerfectHashChm01AlgorithmId) {
            return PH_E_NOT_IMPLEMENTED;
        }
        TableCreateFlags.FindBestGraph = TRUE;
    }

    if (!IsValidPerfectHashHashFunctionId(HashFunctionId)) {
        return PH_E_INVALID_HASH_FUNCTION_ID;
    }

    if (!IsSupportedPerfectHashMaskFunctionId(MaskFunctionId)) {
        return PH_E_INVALID_MASK_FUNCTION_ID;
    }

    //
    // Full-width keys require file-backed Chm01 and the native hash
    // pass. Never dispatch a 32-bit solver, JIT or CUDA kernel on them.
    //

    if ((AlgorithmId == PerfectHashChm01AlgorithmId ||
         AlgorithmId == PerfectHashChm02AlgorithmId) &&
        Keys->KeySizeInBytes != sizeof(ULONG)) {
        if (!Keys->File || Keys->KeySizeInBytes != sizeof(ULONGLONG) ||
            AlgorithmId != PerfectHashChm01AlgorithmId ||
            MaskFunctionId != PerfectHashAndMaskFunctionId ||
            (HashFunctionId != PerfectHashHashMultiplyShiftRFunctionId &&
             HashFunctionId != PerfectHashHashMultiplyShiftRXFunctionId) ||
            (TableCreateFlagsPointer && !TableCreateFlags.HashAllKeysFirst) ||
            TableCreateFlags.BinaryOnly ||
            TableCreateFlags.TryUseJitHashFunction ||
            TableCreateFlags.UseOriginalSeededHashRoutines) {
            return PH_E_NOT_IMPLEMENTED;
        }

        TableCreateFlags.HashAllKeysFirst = TRUE;
    }

    if (!TryAcquirePerfectHashContextLockExclusive(Context)) {
        return PH_E_CONTEXT_LOCKED;
    }

    //
    // Check the destination before opening a writable size cache or
    // submitting a solve. In-memory creation needs no output directory.
    //

    if (!TableCreateFlags.NoFileIo && Keys->File) {
        PPERFECT_HASH_DIRECTORY Directory = Context->BaseOutputDirectory;

        if (!Directory || !Directory->Path || !IsPathSet(Directory->Path) ||
            !IsValidMinimumDirectoryNullTerminatedUnicodeString(
                &Directory->Path->FullPath)) {
            ReleasePerfectHashContextLockExclusive(Context);
            return PH_E_CONTEXT_BASE_OUTPUT_DIRECTORY_NOT_SET;
        }
    }

    if (!TryAcquirePerfectHashTableLockExclusive(Table)) {
        ReleasePerfectHashContextLockExclusive(Context);
        return PH_E_TABLE_LOCKED;
    }

    if (Context->State.NeedsReset) {
        Result = PerfectHashContextReset(Context);
        if (FAILED(Result)) {
            PH_ERROR(PerfectHashContextReset, Result);
            goto Error;
        }
    }

    //
    // Invariant checks: no table should be associated with the context at this
    // point and vice versa, and no keys should be set.
    //

    if (Context->Table) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PerfectHashTableCreate, Result);
        goto Error;
    }

    if (Table->Context) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PerfectHashTableCreate, Result);
        goto Error;
    }

    if (Table->Keys) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        PH_ERROR(PerfectHashTableCreate, Result);
        goto Error;
    }

    //
    // Allocate sufficient space for the assigned memory coverage structure.
    //

    Table->Coverage16 = Allocator->Vtbl->Calloc(Allocator,
                                                1,
                                                sizeof(*Table->Coverage16));

    if (!Table->Coverage16) {
        Result = E_OUTOFMEMORY;
        goto Error;
    }

    //
    // Argument validation and invariant checks complete, continue with table
    // creation.  Take references to the relevant context and keys instances.
    //

    Context->Vtbl->AddRef(Context);
    Table->Context = Context;
    Context->Table = Table;

    Keys->Vtbl->AddRef(Keys);
    Table->Keys = Keys;

    //
    // Capture downsizing metadata, if applicable, for JIT/runtime use.
    //

    Table->State.DownsizeMetadataValid = FALSE;
    Table->DownsizeBitmap = 0;
    Table->DownsizeShiftedMask = 0;
    Table->DownsizeTrailingZeros = 0;
    Table->DownsizeContiguous = FALSE;

    if (KeysWereDownsized(Keys)) {
        Table->DownsizeBitmap = Keys->DownsizeBitmap;
        Table->DownsizeShiftedMask = Keys->Stats.KeysBitmap.ShiftedMask;
        Table->DownsizeTrailingZeros = Keys->Stats.KeysBitmap.TrailingZeros;
        Table->DownsizeContiguous = (
            Keys->Stats.KeysBitmap.Flags.Contiguous != FALSE
        );
        Table->State.DownsizeMetadataValid = TRUE;
    }

    //
    // Zero always hashes to the same vertex on both legs.
    //

    CheckCycles = (
        (AlgorithmId == PerfectHashChm01AlgorithmId ||
         AlgorithmId == PerfectHashChm02AlgorithmId) &&
        IsGoodPerfectHashHashFunctionId(HashFunctionId) &&
        PhNeedsCycleCheck(Keys)
    );
    if (CheckCycles && Keys->Stats.KeysBitmap.Flags.HasZero) {
        TableCreateFlags.UseBipartiteGraph = TRUE;
    }

    //
    // Copy create flags.
    //

    if (TableCreateFlags.UseFastRange != FALSE) {
        TableCreateFlags.UseBipartiteGraph = TRUE;
    }

    if (TableCreateFlags.UseBipartiteGraph != FALSE ||
        TableCreateFlags.UseFastRange != FALSE) {
        if ((AlgorithmId != PerfectHashChm01AlgorithmId &&
             AlgorithmId != PerfectHashChm02AlgorithmId) ||
            !IsGoodPerfectHashHashFunctionId(HashFunctionId) ||
            TableCreateFlags.UseOriginalSeededHashRoutines != FALSE) {
            Result = PH_E_NOT_IMPLEMENTED;
            goto Error;
        }
    }

    Table->TableCreateFlags.AsULongLong = TableCreateFlags.AsULongLong;
    Table->State.UsingFastRange = (TableCreateFlags.UseFastRange != FALSE);
    Table->State.UsingBipartite = (TableCreateFlags.UseBipartiteGraph != FALSE);

    //
    // Enable non-temporal AVX2 routines here if requested.  This is a bit
    // hacky, as we're fiddling with vtbl pointers in Rtl which we really
    // shouldn't have visibility into; but eh, it works and won't break
    // anything.
    //

#if (defined(_M_AMD64) || defined(_M_X64)) && !defined(PH_MAC) && \
    (defined(PH_HAS_PERFECTHASH_ASM) || !defined(PERFECT_HASH_CMAKE))
    if (UseNonTemporalAvx2Routines(Table) &&
        Rtl->CpuFeatures.AVX2 != FALSE) {

        Rtl->Vtbl->CopyPages = RtlCopyPagesNonTemporal_AVX2;
        Rtl->Vtbl->FillPages = RtlFillPagesNonTemporal_AVX2;
    }
#endif

    //
    // Our main enumeration IDs get replicated in both structures.
    //

    Table->AlgorithmId = Context->AlgorithmId = AlgorithmId;
    Table->MaskFunctionId = Context->MaskFunctionId = MaskFunctionId;
    Table->HashFunctionId = Context->HashFunctionId = HashFunctionId;

    //
    // If this routine uses seed masks, make the context aware.
    //

    SeedMasks = HashRoutineSeedMasks[HashFunctionId];

    if (IsValidSeedMasks(SeedMasks)) {

        //
        // Verify the size of the masks structure is appropriate for the number
        // of seeds required by this hash function.
        //

        NumberOfSeeds = HashRoutineNumberOfSeeds[HashFunctionId];
        NumberOfMasks = sizeof(*SeedMasks) / sizeof(SeedMasks->Mask1);
        if (NumberOfSeeds > NumberOfMasks) {
            Result = PH_E_INVALID_SEED_MASKS_STRUCTURE_SIZE;
            goto Error;
        }

        //
        // Validation complete; set the seed masks for this run.
        //

        Context->SeedMasks = SeedMasks;
    }

    //
    // Complete initialization of the table's now that the algo/hash/mask IDs
    // have been set.
    //

    CompletePerfectHashTableInitialization(Table);

    if (!Table->IndexImplString) {
        Result = PH_E_NO_INDEX_IMPL_C_STRING_FOUND;
        goto Error;
    }

    //
    // Validate the table create parameters.
    //

    Table->TableCreateParameters = (
        TableCreateParameters ?
        TableCreateParameters :
        (PPERFECT_HASH_TABLE_CREATE_PARAMETERS)&EmptyParameters
    );

    //
    // Direct Create() calls bypass the CLI and online RNG setup.
    // A previous call can leave a valid generator ID even on error.
    // Apply this request before the validator checks shard positions.
    //

    Result = PerfectHashContextInitializeRng(Context,
                                             &TableCreateFlags,
                                             Table->TableCreateParameters);
    if (FAILED(Result)) {
        goto Error;
    }

    Result = PerfectHashTableValidateCreateParameters(Table);
    if (FAILED(Result)) {
        PH_ERROR(ValidateTableCreateParameters, Result);
        goto Error;
    }

#ifdef PH_WINDOWS
    //
    // Only direct callers can lack the wait handle. Do not leave a
    // dummy event installed for a later monitored solve.
    //

    if (!Context->LowMemoryEvent) {
        Result = PerfectHashContextInitializeLowMemoryMonitor(Context, FALSE);
        if (FAILED(Result)) {
            goto Error;
        }
        OwnLowMemoryEvent = TRUE;
    }
#endif

    //
    // A single cached vertex count cannot describe two custom banks
    // or the skew policy. Leave the legacy cache alone in these modes.
    // Fixed-size shard workers may share a keys file. They never need
    // to read or write its table size, even with file output enabled.
    // NoFileIo only needs the sidecar if a previous size was requested.
    // In that case, pass NULL for the writable file to keep it read-only.
    //

    RequestedNumberOfTableElements = &Table->RequestedNumberOfTableElements;
    if (!CustomBanks && !TableCreateFlags.UseCacheSkew &&
        !Table->CuAttemptStride && Keys->File && Keys->File->Path &&
        (!TableCreateFlags.NoFileIo || TableCreateFlags.UsePreviousTableSize)) {

        ULONGLONG CachedVertices;

        Result = PerfectHashKeysLoadTableSize(
            Keys,
            AlgorithmId,
            HashFunctionId,
            MaskFunctionId,
            TableCreateFlags.NoFileIo ? NULL : &TableSizeFile,
            RequestedNumberOfTableElements
        );

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashKeysLoadTableSize, Result);
            goto Error;
        }

        //
        // A keys file can grow without invalidating its size stream.
        // Power-of-two graphs start at 16 vertices and have at most
        // half as many edges as vertices.  FastRange derives its edge
        // count directly from the current key count.
        //

        CachedVertices = RequestedNumberOfTableElements->QuadPart;
        if (!TableCreateFlags.UsePreviousTableSize ||
            CachedVertices < Keys->NumberOfKeys.QuadPart ||
            (!TableCreateFlags.UseFastRange &&
             (CachedVertices < 16 ||
              !IsPowerOfTwo(CachedVertices) ||
              (CachedVertices >> 1) < Keys->NumberOfKeys.QuadPart))) {
            RequestedNumberOfTableElements->QuadPart = 0;
        }
    } else {
        Table->RequestedNumberOfTableElements.QuadPart = 0;
    }

    //
    // Initial growth overrides a cached size for both CHM solvers.
    // Resolve it before projection checks and FastRange sizing.
    //

    if (WantsAutoResizeIfKeysToEdgesRatioExceedsLimit(Table) &&
        Keys->KeysToEdgesRatio > Table->AutoResizeWhenKeysToEdgesRatioExceeds) {
        Context->InitialResizes = 1;
    }

    //
    // Only now are the user seeds, resize policy and cached size known.
    // Check the two layouts independently. A split can admit extra
    // shifts or merge edges that were distinct on the larger mask.
    // Keep the original layout when neither graph can peel. A partial
    // scan can justify trying the split solver, but cannot establish
    // that the caller needs an unsupported layout. A zero Chm01
    // threshold admits no draws, so neither layout can be tried.
    //

    if (AlgorithmId == PerfectHashChm01AlgorithmId &&
        !Context->ResizeTableThreshold) {
        CheckCycles = FALSE;
    }

    CanSplit = (Table->GraphImpl == 3 &&
                MaskFunctionId == PerfectHashAndMaskFunctionId &&
                !TableCreateFlags.UseOriginalSeededHashRoutines);
    if (CheckCycles && !Table->State.UsingBipartite &&
        PhSeedsForceCycle(Table, FALSE, NULL) &&
        !PhSeedsForceCycle(Table, TRUE, CanSplit ? NULL : &Incomplete) &&
        (CanSplit || !Incomplete)) {
        if (!CanSplit) {
            Result = PH_E_NOT_IMPLEMENTED;
            goto CloseTableSizeFile;
        }
        Table->TableCreateFlags.UseBipartiteGraph = TRUE;
        Table->State.UsingBipartite = TRUE;
        CompletePerfectHashTableInitialization(Table);
        if (!Table->IndexImplString) {
            Result = PH_E_NO_INDEX_IMPL_C_STRING_FOUND;
            goto CloseTableSizeFile;
        }
    }

    //
    // Dispatch remaining creation work to the algorithm-specific routine.
    //

    Table->State.UsingCacheSkew = (TableCreateFlags.UseCacheSkew != FALSE);
    Table->State.UsingAsymmetricBipartite = FALSE;
    if (TableCreateFlags.UseFastRange) {
        Result = PhChm01InitializeFastRangeBanks(Table, &Banks);
        if (FAILED(Result)) {
            goto CloseTableSizeFile;
        }
    }

    Result = CreationRoutines[AlgorithmId](Table);

    if (Table->OutputDirectory) {
        PPERFECT_HASH_DIRECTORY Directory = Table->OutputDirectory;

        //
        // All file work has finished. Publish a binary pair only after
        // success, using the final path even if several resizes occurred.
        // A failed full build must also cancel any pending directory move.
        // Exhausting the resize budget is an informational result.
        //

        if (Result == S_OK && TableCreateFlags.BinaryOnly) {
            Result = Directory->Vtbl->ScheduleRename(Directory,
                                                      Table->OutputPath);
        }

        if (Result != S_OK) {
            AcquirePerfectHashDirectoryLockExclusive(Directory);
            RELEASE(Directory->RenamePath);
            ReleasePerfectHashDirectoryLockExclusive(Directory);
        }

        CloseResult = Directory->Vtbl->Close(Directory);
        if (FAILED(CloseResult)) {

            //
            // N.B. We don't 'goto Error' here at the end of this block like
            //      we normally do as we want the table size file close logic
            //      below to also run.
            //

            PH_ERROR(PerfectHashDirectoryClose, CloseResult);
            Result = CloseResult;
        }
    }

    RELEASE(Table->OutputPath);

CloseTableSizeFile:

    //
    // Use an empty (0) end of file if we're ignoring previous table size, or
    // the table creation was not successful.  This will result in the
    // underlying file being deleted by the Close() call below.  Otherwise,
    // write the size back to the file.
    //

    if (TableSizeFile) {
        if ((!TableCreateFlags.UsePreviousTableSize) || Result != S_OK) {

            EndOfFile = &EmptyEndOfFile;

        } else {

            EndOfFile = NULL;

            RequestedNumberOfTableElements =
                (PULARGE_INTEGER)TableSizeFile->BaseAddress;

            //
            // We can't use Table->TableInfoOnDisk->NumberOfTableElements.QuadPart
            // here, as that won't be valid if the table was created with the flag
            // 'CreateOnly'.  Use Table->HashSize instead, as that is always filled
            // out.  (As a side note, this highlights some of the less-than-ideal
            // quirks regarding our internal structure design and field naming.)
            //

            RequestedNumberOfTableElements->QuadPart = Table->HashSize;

            //
            // Only FastRange permits non-power-of-two vertex counts.
            // Every saved table must have at least one vertex.
            //

            if (RequestedNumberOfTableElements->QuadPart == 0) {
                Result = PH_E_INVARIANT_CHECK_FAILED;
                PH_ERROR(PerfectHashTableCreate_NumTableElemsIsZero, Result);
                goto Error;
            }

            if (Table->State.UsingFastRange == FALSE &&
                !IsPowerOfTwo(RequestedNumberOfTableElements->QuadPart)) {
                Result = PH_E_INVARIANT_CHECK_FAILED;
                PH_ERROR(PerfectHashTableCreate_NumTableElemsNotPow2, Result);
                goto Error;
            }

            TableSizeFile->NumberOfBytesWritten.QuadPart = sizeof(ULARGE_INTEGER);
        }

        CloseResult = TableSizeFile->Vtbl->Close(TableSizeFile, EndOfFile);
        if (FAILED(CloseResult)) {
            PH_ERROR(PerfectHashTableCreate_TableSizeFileClose, CloseResult);
            Result = CloseResult;
            goto Error;
        }

        if (Result != S_OK) {
            goto Error;
        }
    } else if (Result != S_OK) {
        goto Error;
    }

    //
    // Successfully created the table.  Create the values array if applicable,
    // then update flags and state.
    //

    if (!IsTableCreateOnly(Table)) {
        CreateValuesResult = PerfectHashTableCreateValuesArray(Table, 0);
        if (FAILED(CreateValuesResult)) {
            if (CreateValuesResult != E_OUTOFMEMORY) {
                PH_ERROR(PerfectHashTableCreateValuesArray, CreateValuesResult);
                Result = CreateValuesResult;
            } else {
                Result = PH_I_TABLE_CREATED_BUT_VALUES_ARRAY_ALLOC_FAILED;
            }
            goto Error;
        }
    }

    Table->Flags.Created = TRUE;
    Table->Flags.Loaded = FALSE;
    if (Table->State.UsingAssigned16) {
        Table->Flags.AssignedElementSizeInBits = 2; // 16 bits
    } else {
        Table->Flags.AssignedElementSizeInBits = 4; // 32 bits
    }
    Table->State.Valid = TRUE;

    goto End;

Error:

    if (!Table->Flags.Created && !Table->Flags.Loaded) {
        PerfectHashTableReleaseOwnedData(Table);
        PerfectHashTableReleaseFiles(Table);
        Table->TableInfoOnDisk = NULL;
        Table->TableDataBaseAddress = NULL;
    }

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

#ifdef PH_WINDOWS
    if (OwnLowMemoryEvent) {
        if (!CloseEvent(Context->LowMemoryEvent)) {
            SYS_ERROR(CloseHandle);
        }
        Context->LowMemoryEvent = NULL;
    }
#endif

    RELEASE(TableSizeFile);
    RELEASE(Table->Context);
    RELEASE(Table->Keys);

    Context->Table = NULL;
    Context->State.NeedsReset = TRUE;

    if (Result == E_OUTOFMEMORY) {

        //
        // Convert the out-of-memory error code into our equivalent info code.
        //

        Result = PH_I_OUT_OF_MEMORY;
    }

    ReleasePerfectHashContextLockExclusive(Context);
    ReleasePerfectHashTableLockExclusive(Table);

    return Result;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableValidateCreateParameters(
    PPERFECT_HASH_TABLE Table
    )
/*++

Routine Description:

    Validates the table creation parameters for a given table.

Arguments:

    Table - Supplies a pointer to the table.

Return Value:

    S_OK - Parameters validated successfully.

    Otherwise, an appropriate error code.

--*/
{
    ULONG Index;
    ULONG Count;
    ULONG GraphImpl;
    ULONG FixedAttempts;
    ULONG ValueSize;
    HRESULT Result = S_OK;
    BOOLEAN Invalid;
    BOOLEAN Constrained;
    BOOLEAN SawAutoResize = FALSE;
    BOOLEAN SawMinAttempts = FALSE;
    BOOLEAN SawMaxAttempts = FALSE;
    BOOLEAN SawFixedAttempts = FALSE;
    BOOLEAN SawTargetNumberOfSolutions = FALSE;
    BOOLEAN SawResizeLimit = FALSE;
    BOOLEAN SawInitialResizes = FALSE;
    BOOLEAN SawResizeThreshold = FALSE;
    BOOLEAN IncompatibleShard = FALSE;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER CuConcurrency = NULL;
    BOOLEAN IncompatibleCuRng = FALSE;
    PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID CoverageType;
    PPERFECT_HASH_CONTEXT Context;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Param;
    PPERFECT_HASH_TABLE_CREATE_PARAMETER Shard = NULL;
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParams;

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    Context = Table->Context;
    TableCreateParams = Table->TableCreateParameters;

    Count = TableCreateParams->NumberOfElements;
    Param = TableCreateParams->Params;

    GraphImpl = DEFAULT_GRAPH_IMPL_VERSION;
    FixedAttempts = 0;
    Table->ValueSizeInBytes = sizeof(ULONG);
    Table->ValueType = LongType;
    Table->CuAttemptRank = 0;
    Table->CuAttemptStride = 0;
    Context->BestGraphAttemptLimit = 0;
    Context->FixedAttempts = 0;
    Context->InitialResizes = 0;
    Context->SolveDeadlineMilliseconds = 0;
    Context->TuneBestGraphOrder = TuneBestGraphOrderAuto;
    Context->BestGraphShortlistCount = Table->TableCreateFlags.TuneBestGraph ?
        3 : 0;
    Context->TuneBestGraphDefaultCoverage =
        (Table->TableCreateFlags.TuneBestGraph != FALSE);
    Context->BestCoverageType = Context->TuneBestGraphDefaultCoverage ?
        BestCoverageTypeLowestWindowedEndpointCacheLinesId :
        BestCoverageTypeNullId;
    Context->BestCoverageAttempts = 0;
    Context->BestCoverageDtlbEntries = DEFAULT_BEST_COVERAGE_DTLB_ENTRIES;
    Context->BestCoverageTargetValue.AsULongLong = 0;
    Context->MaxNumberOfEqualBestGraphs = 0;
    Context->MinNumberOfKeysForFindBestGraph = 0;
    Context->KeysSubset = NULL;
    Context->State.HasBestCoverageTargetValue = FALSE;
    Context->State.BestCoverageTargetValueIsDouble = FALSE;
    Context->State.BestCoverageTargetValueFound = FALSE;
    Context->State.BestMemoryCoverageForKeysSubset = FALSE;
    Table->MaxSolveTimeInSeconds = 0;
    Table->RelativeMaxSolveTimeInFiletime.AsULongLong = 0;

    if (Count == 0) {
        if (Param != NULL) {
            return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
        }
    } else {
        if (Param == NULL) {
            return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
        }
    }

    //
    // Reject incompatible coverage, resize and weighted seed options
    // before updating the context, even when the shard is last.
    // An ordinary retry on this context must not inherit them.
    //

    for (Index = 0; Index < Count; Index++) {
        PPERFECT_HASH_TABLE_CREATE_PARAMETER Item = &Param[Index];
        PERFECT_HASH_TABLE_CREATE_PARAMETER_ID Id = Item->Id;

        if (Id == TableCreateParameterCuAttemptShardId) {
            if (Shard ||
                Item->AsCuAttemptShard[0] >= Item->AsCuAttemptShard[1]) {
                return E_INVALIDARG;
            }
            Shard = Item;
            continue;
        }
        if (IsSeedMaskCountParameter(Id) ||
            Id == TableCreateParameterBestCoverageTargetValueId ||
            Id == TableCreateParameterAutoResizeWhenKeysToEdgesRatioExceedsId ||
            ((Id == TableCreateParameterInitialNumberOfTableResizesId ||
              Id == TableCreateParameterMaxNumberOfTableResizesId) &&
             Item->AsULong)) {
            IncompatibleShard = TRUE;
        }
    }

#ifdef PH_LINUX
    if (Table->BulkBound &&
        (!Shard || Shard->AsCuAttemptShard[1] != Table->BulkBound->Width ||
         Context->RngSubsequence || Context->MaximumConcurrency != 1)) {
        return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
    }
#endif

    if (Shard) {
        if (IncompatibleShard || Table->TableCreateFlags.FindBestGraph ||
            TableCreateParams->Flags.HasSeedMaskCounts) {
            return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
        }
        Table->CuAttemptRank = Shard->AsCuAttemptShard[0];
        Table->CuAttemptStride = Shard->AsCuAttemptShard[1];
        Context->State.HasBestCoverageTargetValue = FALSE;
    }

    for (Index = 0; Index < Count; Index++, Param++) {

        switch (Param->Id) {

            case TableCreateParameterAttemptsBeforeTableResizeId:
                Context->ResizeTableThreshold = Param->AsULong;
                SawResizeThreshold = TRUE;
                break;

            case TableCreateParameterMaxNumberOfTableResizesId:
                Context->ResizeLimit = Param->AsULong;
                SawResizeLimit = TRUE;
                break;

            case TableCreateParameterInitialNumberOfTableResizesId:
                Context->InitialResizes = Param->AsULong;
                SawInitialResizes = TRUE;
                break;

            case TableCreateParameterMinAttemptsId:
                Context->MinAttempts = Param->AsULong;
                SawMinAttempts = TRUE;
                break;

            case TableCreateParameterMaxAttemptsId:
                Context->MaxAttempts = Param->AsULong;
                SawMaxAttempts = TRUE;
                break;

            case TableCreateParameterFixedAttemptsId:
                FixedAttempts = Param->AsULong;
                SawFixedAttempts = TRUE;
                break;

            case TableCreateParameterTargetNumberOfSolutionsId:
                Context->TargetNumberOfSolutions = Param->AsULong;
                SawTargetNumberOfSolutions = TRUE;
                break;

            case TableCreateParameterBestCoverageAttemptsId:
                Context->BestCoverageAttempts = Param->AsULongLong;
                break;

            case TableCreateParameterBestCoverageDtlbEntriesId:
                if (Param->AsULong < MIN_BEST_COVERAGE_DTLB_ENTRIES ||
                    Param->AsULong > MAX_BEST_COVERAGE_DTLB_ENTRIES) {
                    Result = E_INVALIDARG;
                    goto Error;
                }
                Context->BestCoverageDtlbEntries = Param->AsULong;
                break;

            case TableCreateParameterTuneBestGraphOrderId:
                if (!Table->TableCreateFlags.TuneBestGraph ||
                    Param->AsULong > TuneBestGraphOrderRandom) {
                    Result = E_INVALIDARG;
                    goto Error;
                }
                Context->TuneBestGraphOrder = Param->AsTuneBestGraphOrder;
                break;

            case TableCreateParameterBestGraphShortlistCountId:
                if (!Table->TableCreateFlags.TuneBestGraph ||
                    (Param->AsULong != 3 && Param->AsULong != 5)) {
                    Result = E_INVALIDARG;
                    goto Error;
                }
                Context->BestGraphShortlistCount = Param->AsULong;
                break;

            case TableCreateParameterBestCoverageTypeId:

                //
                // A target already decoded using the tuning default cannot
                // be reinterpreted under a different coverage type.
                //

                if (Table->TableCreateFlags.TuneBestGraph &&
                    IsLookingForBestCoverageTargetValue(Context)) {
                    Result =
                        PH_E_BEST_COVERAGE_TYPE_MUST_COME_BEFORE_BEST_COVERAGE_TARGET_VALUE;
                    goto Error;
                }
                Context->TuneBestGraphDefaultCoverage = FALSE;
                Context->BestCoverageType = Param->AsBestCoverageType;
                break;

            case TableCreateParameterKeysSubsetId:
                Context->KeysSubset = &Param->AsKeysSubset;
                break;

            case TableCreateParameterMainWorkThreadpoolPriorityId:
            case TableCreateParameterFileWorkThreadpoolPriorityId:

                //
                // These two parameters are handled earlier by the context
                // (see PerfectHashContextApplyThreadpoolPriorities()).
                //

                break;

            case TableCreateParameterGraphImplId:
                GraphImpl = Param->AsULong;
                break;

            case TableCreateParameterMaxNumberOfEqualBestGraphsId:
                Context->MaxNumberOfEqualBestGraphs = Param->AsULong;
                break;

            case TableCreateParameterMinNumberOfKeysForFindBestGraphId:
                Context->MinNumberOfKeysForFindBestGraph = Param->AsULong;
                break;

            case TableCreateParameterSeedsId:
                Context->UserSeeds = &Param->AsValueArray;
                break;

            case TableCreateParameterKeySizeInBytesId:

                //
                // We don't need to do anything for this parameter; it will have
                // been consumed much earlier in the pipeline.
                //

                break;

            case TableCreateParameterValueSizeInBytesId:
                ValueSize = Param->AsULong;
                if (ValueSize == sizeof(ULONG)) {
                    Table->ValueType = LongType;
                } else if (ValueSize == sizeof(ULONGLONG)) {
                    Table->ValueType = LongLongType;
                } else {
                    Result = PH_E_INVALID_VALUE_SIZE_IN_BYTES_PARAMETER;
                    goto Error;
                }
                Table->ValueSizeInBytes = (SIZE_T)ValueSize;
                break;

            case TableCreateParameterSeed3Byte1MaskCountsId:
                ASSERT(TableCreateParams->Flags.HasSeedMaskCounts != FALSE);
                Context->Seed3Byte1MaskCounts = &Param->AsSeedMaskCounts;
                break;

            case TableCreateParameterSeed3Byte2MaskCountsId:
                ASSERT(TableCreateParams->Flags.HasSeedMaskCounts != FALSE);
                Context->Seed3Byte2MaskCounts = &Param->AsSeedMaskCounts;
                break;

            case TableCreateParameterRngId:
            case TableCreateParameterRngSeedId:
            case TableCreateParameterRngSubsequenceId:
            case TableCreateParameterRngOffsetId:

                //
                // These are handled by PerfectHashContextInitializeRng().
                //

                break;

            case TableCreateParameterCuAttemptShardId:
                // Handled before applying the parameters.
                break;

            case TableCreateParameterCuConcurrencyId:
                CuConcurrency = Param;
                break;

            case TableCreateParameterCuRngSubsequenceId:
            case TableCreateParameterCuRngOffsetId:
                IncompatibleCuRng |= (Param->AsULongLong != 0);
                break;

            case TableCreateParameterCuRngSeedId:
                IncompatibleCuRng |= (Param->AsULongLong != Context->RngSeed);
                break;

            case TableCreateParameterCuNumberOfRandomHostSeedsId:
                IncompatibleCuRng = TRUE;
                break;

            case TableCreateParameterCuRngId:
            case TableCreateParameterCuDevicesId:
            case TableCreateParameterCuPtxPathId:
            case TableCreateParameterCuDevicesBlocksPerGridId:
            case TableCreateParameterCuCudaDevRuntimeLibPathId:
            case TableCreateParameterCuDevicesThreadsPerBlockId:
            case TableCreateParameterCuDevicesKernelRuntimeTargetInMillisecondsId:

                //
                // These are handled in the context.
                //

                break;

            case TableCreateParameterFunctionHookCallbackDllPathId:
            case TableCreateParameterFunctionHookCallbackFunctionNameId:
            case TableCreateParameterFunctionHookCallbackIgnoreRipId:

                //
                // Handled by the context.
                //

                break;

            case TableCreateParameterFastRangeBank1RatioId:
            case TableCreateParameterFastRangeBank2RatioId:
            case TableCreateParameterFastRangeBank1ElementsId:
            case TableCreateParameterFastRangeBank2ElementsId:
            case TableCreateParameterFastRangeAsymmetryPresetId:
                break;

            case TableCreateParameterSolutionsFoundRatioId:
                Table->PriorSolutionsFoundRatio = Param->AsDouble;
                Result = CalculatePredictedAttempts(
                    Param->AsDouble,
                    &Table->PriorPredictedAttempts
                );
                if (FAILED(Result)) {
                    goto Error;
                }
                break;

            case TableCreateParameterAutoResizeWhenKeysToEdgesRatioExceedsId:
                if (Param->AsDouble <= 0.0 || Param->AsDouble >= 1.0) {
                    Result =
                       PH_E_INVALID_AUTO_RESIZE_WHEN_KEYS_TO_EDGES_RATIO_EXCEEDS;
                    goto Error;
                }
                SawAutoResize = TRUE;
                Table->AutoResizeWhenKeysToEdgesRatioExceeds = Param->AsDouble;
                break;

            case TableCreateParameterRemarkId:
                Table->Remark = &Param->AsUnicodeString;
                break;

            case TableCreateParameterMaxSolveTimeInSecondsId:
                Table->MaxSolveTimeInSeconds = Param->AsULong;
                Table->RelativeMaxSolveTimeInFiletime.AsULongLong = (ULONGLONG)(
                    -1LL *
                    (LONGLONG)Table->MaxSolveTimeInSeconds *
                    10000000LL
                );
                break;

            case TableCreateParameterBestCoverageTargetValueId:

                CoverageType = Context->BestCoverageType;
                if (!IsValidPerfectHashBestCoverageTypeId(CoverageType)) {
                    Result = PH_E_INVALID_BEST_COVERAGE_TYPE_ID;
                    goto Error;
                }

                Context->State.HasBestCoverageTargetValue = TRUE;

                if (DoesBestCoverageTypeUseDouble(CoverageType)) {
                    Context->State.BestCoverageTargetValueIsDouble = TRUE;
                    Context->BestCoverageTargetValue.AsDouble = Param->AsDouble;
                } else if (
                    TableCreateParams->Flags.BestCoverageTargetValueIsULongLong !=
                        FALSE ||
                    (DoesBestCoverageTypeUseULongLong(CoverageType) &&
                     CoverageType != BestCoverageTypeLowestScoreId &&
                     CoverageType != BestCoverageTypeHighestScoreId)
                ) {
                    Context->State.BestCoverageTargetValueIsDouble = FALSE;
                    Context->BestCoverageTargetValue.AsULongLong =
                        Param->AsULongLong;
                } else {
                    Context->State.BestCoverageTargetValueIsDouble = FALSE;
                    Context->BestCoverageTargetValue.AsULongLong =
                        (ULONGLONG)Param->AsULong;
                }

                break;

            case TableCreateParameterNullId:
            case TableCreateParameterInvalidId:
            default:
                Result = PH_E_INVALID_TABLE_CREATE_PARAMETER_ID;
                goto Error;

        }
    }

    if (Context->MinNumberOfKeysForFindBestGraph == 0) {
        Context->MinNumberOfKeysForFindBestGraph =
            Table->TableCreateFlags.TuneBestGraph ?
            1 : DEFAULT_MIN_NUMBER_OF_KEYS_FOR_FIND_BEST_GRAPH;
    }

    //
    // If the Silent flag has been supplied, also set Quiet.
    //

    if (Table->TableCreateFlags.Silent != FALSE) {
        Table->TableCreateFlags.Quiet = TRUE;
    }

    //
    // Clear the FindBestGraph flag and best coverage target value state if
    // the minimum number of keys are not present.
    //

    if (Table->Keys->NumberOfKeys.QuadPart <
        (ULONGLONG)Context->MinNumberOfKeysForFindBestGraph) {

        Table->TableCreateFlags.FindBestGraph = FALSE;
        Table->TableCreateFlags.TuneBestGraph = FALSE;
        Context->BestGraphShortlistCount = 0;
        Context->TuneBestGraphDefaultCoverage = FALSE;
        Context->State.HasBestCoverageTargetValue = FALSE;
    }

    //
    // Use a bounded search when tuning without an explicit budget. An
    // explicit attempt or solution limit must still be able to stop the
    // search even if the primary metric never improves.
    //

    if (Table->TableCreateFlags.TuneBestGraph && SawMinAttempts) {
        Result = PH_E_MIN_ATTEMPTS_CONFLICTS_WITH_FIND_BEST_GRAPH;
        goto Error;
    }

    //
    // Only explicit fixed-attempt benchmarks can succeed with no table.
    // Use a maximum so implicit exhaustion reports the normal failure.
    //

    if (Table->TableCreateFlags.TuneBestGraph &&
        !SawFixedAttempts && !SawMaxAttempts && !SawTargetNumberOfSolutions &&
        !Context->BestCoverageAttempts &&
        !Context->MaxNumberOfEqualBestGraphs && !Table->MaxSolveTimeInSeconds &&
        !IsLookingForBestCoverageTargetValue(Context)) {
        Context->MaxAttempts = DEFAULT_TUNE_BEST_GRAPH_ATTEMPTS;
        SawMaxAttempts = TRUE;
    }

    //
    // If find best graph is indicated in the table create flags, make sure
    // we saw appropriate table create parameters.  Otherwise, set the default
    // "first graph wins" mode.
    //

    //
    // N.B. There's a bit of an impedance mismatch (or leaky abstraction
    //      depending on which way you look at it) at the moment with the
    //      notion of "find best graph" (which is a publicly exposed flag)
    //      and the corresponding "find best memory coverage" behavior,
    //      which is an internal implementation detail.
    //

    if (Table->TableCreateFlags.FindBestGraph) {

        Invalid = (
            !Context->BestCoverageType ||
            !IsValidPerfectHashBestCoverageTypeId(Context->BestCoverageType) ||
            (
                !Table->TableCreateFlags.TuneBestGraph &&
                (FixedAttempts == 0) &&
                (!Context->BestCoverageAttempts) &&
                (!IsLookingForBestCoverageTargetValue(Context))
            )
        );

        if (Invalid) {
            Result = PH_E_INVALID_TABLE_CREATE_PARAMETERS_FOR_FIND_BEST_GRAPH;
            goto Error;
        }

        SetFindBestMemoryCoverage(Context);

        if (DoesBestCoverageTypeRequireKeysSubset(Context->BestCoverageType)) {
            if (!Context->KeysSubset) {
                Result = PH_E_BEST_COVERAGE_TYPE_REQUIRES_KEYS_SUBSET;
                goto Error;
            }
            Context->State.BestMemoryCoverageForKeysSubset = TRUE;
        }

        if (Table->TableCreateFlags.TuneBestGraph ||
            DoesBestCoverageTypeRequireHostVertexPairs(
                Context->BestCoverageType)) {
            PKEYS_SUBSET Subset = Context->KeysSubset;

            //
            // Endpoint scoring uses the subset stream directly. Keep the
            // assigned-coverage path intact for materialized winners. Two
            // reads per probe must fit in a ULONG line hit count.
            //

            if ((Subset && (!Subset->Values || !Subset->NumberOfValues ||
                            Subset->NumberOfValues > 0x7fffffffu ||
                            (Subset->ValueSizeInBytes &&
                             Subset->ValueSizeInBytes != sizeof(ULONG)))) ||
                ((GraphImpl == 1 || GraphImpl == 2) &&
                 Table->TableCreateFlags.HashAllKeysFirst == FALSE)) {
                Result =
                    PH_E_INVALID_TABLE_CREATE_PARAMETERS_FOR_FIND_BEST_GRAPH;
                goto Error;
            }
        }

    } else {

        //
        // Set the default solving mode.
        //

        SetFirstSolvedGraphWins(Context);

    }

    //
    // If no resize threshold or resize limit has been set, use the defaults.
    //

    Constrained = (
        PhNeedsCycleCheck(Table->Keys) &&
        IsGoodPerfectHashHashFunctionId(Table->HashFunctionId) &&
        PhHasSeedOverride(Table)
    );
    if (!SawResizeThreshold) {

        //
        // A pinned search can repeat a cycle or duplicate edge until
        // the graph grows. Bound retries even in best-graph mode, where
        // coverage attempts start only after the first solution.
        //

        if ((Constrained ||
             (!Table->TableCreateFlags.FindBestGraph &&
              (Table->TableCreateFlags.UseBipartiteGraph ||
               Table->TableCreateFlags.UseFastRange))) &&
            !SawFixedAttempts &&
            !SawMinAttempts &&
            !SawMaxAttempts) {
            Context->ResizeTableThreshold =
                BOUNDED_GRAPH_SOLVING_ATTEMPTS_THRESHOLD;
        } else {
            Context->ResizeTableThreshold = GRAPH_SOLVING_ATTEMPTS_THRESHOLD;
        }
    }

    if (!SawResizeLimit) {
        if (Table->TableCreateFlags.UseFastRange != FALSE) {
            Context->ResizeLimit = FASTRANGE_SOLVING_RESIZE_TABLE_LIMIT;
        } else {
            Context->ResizeLimit = GRAPH_SOLVING_RESIZE_TABLE_LIMIT;
        }
    } else if (SawInitialResizes) {

        //
        // If we get here we saw the arguments --MaxNumberOfTableResizes=X and
        // --InitialNumberOfTableResizes=Y.  Make sure Y <= X.
        //

        if (Context->InitialResizes > Context->ResizeLimit) {
            Result = PH_E_INITIAL_RESIZES_EXCEEDS_MAX_RESIZES;
            goto Error;
        }
    }

    //
    // Validate min/max/fixed attempts.
    //

    if (SawFixedAttempts) {
        if (FixedAttempts == 0) {
            Result = PH_E_INVALID_FIXED_ATTEMPTS;
            goto Error;
        }

        //
        // --MinAttempts or --MaxAttempts with --FixedAttempts doesn't make
        // sense.
        //

        if (SawMinAttempts || SawMaxAttempts) {
            Result = PH_E_FIXED_ATTEMPTS_CONFLICTS_WITH_MINMAX_ATTEMPTS;
            goto Error;
        }

        Context->MinAttempts = 0;
        Context->MaxAttempts = 0;
        Context->FixedAttempts = FixedAttempts;
    }

    if (SawMinAttempts) {

        ASSERT(!SawFixedAttempts);

        if (Context->MinAttempts == 0) {
            Result = PH_E_INVALID_MIN_ATTEMPTS;
            goto Error;
        }

        if (Table->TableCreateFlags.FindBestGraph != FALSE) {
            Result = PH_E_MIN_ATTEMPTS_CONFLICTS_WITH_FIND_BEST_GRAPH;
            goto Error;
        };

        //
        // If we didn't see MaxAttempts, default it to MinAttempts.  (This
        // makes more sense than, say, reaching min attempts then switching
        // into FirstGraphWins mode.)
        //

        if (!SawMaxAttempts) {
            Context->MaxAttempts = Context->MinAttempts;
        } else {
            if (Context->MaxAttempts < Context->MinAttempts) {
                Result = PH_E_MIN_ATTEMPTS_EXCEEDS_MAX_ATTEMPTS;
                goto Error;
            }
        }
    }

    if (SawMaxAttempts) {

        ASSERT(!SawFixedAttempts);

        if (Context->MaxAttempts == 0) {
            Result = PH_E_INVALID_MAX_ATTEMPTS;
            goto Error;
        }
    }

    if (SawTargetNumberOfSolutions) {

        if (Context->TargetNumberOfSolutions == 0) {
            Result = PH_E_INVALID_TARGET_NUMBER_OF_SOLUTIONS;
            goto Error;
        }

        if (SawMinAttempts) {
            if (Context->MinAttempts > Context->TargetNumberOfSolutions) {
                Result = PH_E_TARGET_NUMBER_OF_SOLUTIONS_EXCEEDS_MIN_ATTEMPTS;
                goto Error;
            }
        }
    }

    if (Context->MinAttempts > 0 ||
        Context->MaxAttempts > 0 ||
        Context->FixedAttempts > 0 ||
        Context->TargetNumberOfSolutions > 0 ||
        (FindBestMemoryCoverage(Context) &&
         IsLookingForBestCoverageTargetValue(Context)))
    {
        //
        // We don't want to stop solving after the first solution is found, so
        // clear the applicable flag.
        //

        Context->State.FirstSolvedGraphWins = FALSE;
    }

    //
    // A zero Chm02 threshold disables growth. A pinned search might
    // never find a first solution, so it needs another stopping rule.
    //

    if (Table->AlgorithmId == PerfectHashChm02AlgorithmId &&
        Constrained && !Context->ResizeTableThreshold &&
        !Context->FixedAttempts && !Context->MaxAttempts &&
        !Table->MaxSolveTimeInSeconds) {
        Result = PH_E_INVALID_TABLE_CREATE_PARAMETERS;
        goto Error;
    }

    //
    // Only shard a fixed-size first-winner Philox search. The local
    // threshold and stride are both ULONG. Computing the last global
    // attempt is safe even for UINT32_MAX shards, but adding a base
    // to the Philox subsequence could wrap into a different shard.
    //

    if (Table->CuAttemptStride) {
        if (Table->AlgorithmId != PerfectHashChm02AlgorithmId ||
            !CuConcurrency ||
            CuConcurrency->AsULong != Context->MaximumConcurrency ||
            !FirstSolvedGraphWinsAndSkipMemoryCoverage(Context) ||
            Table->MaxSolveTimeInSeconds ||
            Context->RngId != PerfectHashRngPhilox43210Id ||
            Context->RngFlags.UseRandomStartSeed ||
            Context->RngOffset || IncompatibleCuRng || Context->UserSeeds ||
            Table->TableCreateFlags.UsePreviousTableSize ||
            SawAutoResize || Context->InitialResizes ||
            !SawResizeLimit || Context->ResizeLimit ||
            !SawResizeThreshold || !Context->ResizeTableThreshold ||
            Context->RngSubsequence >
                ~0ULL - GetSeedAttempt(Table, Context->ResizeTableThreshold)) {
            Result = PH_E_INVALID_TABLE_CREATE_PARAMETERS;
            goto Error;
        }
    }

    //
    // Validate GraphImpl.
    //

    if (GraphImpl != 1 && GraphImpl != 2 && GraphImpl != 3) {
        Result = PH_E_INVALID_GRAPH_IMPL;
        goto Error;
    }
    if (Table->Keys->KeySizeInBytes == sizeof(ULONGLONG) &&
        (GraphImpl != 3 || Context->KeysSubset)) {
        Result = PH_E_NOT_IMPLEMENTED;
        goto Error;
    }
    if ((Table->State.UsingBipartite != FALSE ||
         Table->State.UsingFastRange != FALSE) &&
        GraphImpl != 3) {
        Result = PH_E_NOT_IMPLEMENTED;
        goto Error;
    }
#ifdef PH_USE_CUDA
    if (Table->AlgorithmId == PerfectHashChm02AlgorithmId && !CuConcurrency) {
        Result = PH_E_CU_CONCURRENCY_MANDATORY_FOR_SELECTED_ALGORITHM;
        goto Error;
    }
#endif
    Table->GraphImpl = GraphImpl;

    //
    // Use our default global NT-style C type names array for now.
    //

    Table->CTypeNames = (PCSTRING)&NtTypeNames;

    //
    // Publish only the current request's resize policy. A failed create
    // can be retried on the same table.
    //

    Table->State.AutoResize = SawAutoResize;
    if (!SawAutoResize) {
        Table->AutoResizeWhenKeysToEdgesRatioExceeds = 0.0;
    }

    //
    // After the first solution the resize threshold no longer stops
    // new attempts. A pinned graph can repeat forever without a second
    // improvement or a match for a coverage target. Bound the winning
    // size separately, preserving resize and failure handling until
    // the first win, including Chm02's solve-wide attempt accounting.
    //

    if (Constrained && FindBestMemoryCoverage(Context) &&
        !Context->FixedAttempts && !Context->MaxAttempts &&
        !Context->MaxNumberOfEqualBestGraphs &&
        !Table->MaxSolveTimeInSeconds) {
        Context->BestGraphAttemptLimit =
            max(Context->ResizeTableThreshold,
                BOUNDED_GRAPH_SOLVING_ATTEMPTS_THRESHOLD);
    }

    //
    // Validation complete, finish up.
    //

    goto End;

Error:

    Context->TuneBestGraphOrder = TuneBestGraphOrderAuto;
    Context->BestGraphShortlistCount = 0;
    Context->TuneBestGraphDefaultCoverage = FALSE;
    Context->BestCoverageType = BestCoverageTypeNullId;
    Context->BestCoverageAttempts = 0;
    Context->BestCoverageDtlbEntries = DEFAULT_BEST_COVERAGE_DTLB_ENTRIES;
    Context->BestCoverageTargetValue.AsULongLong = 0;
    Context->MaxNumberOfEqualBestGraphs = 0;
    Context->MinNumberOfKeysForFindBestGraph = 0;
    Context->KeysSubset = NULL;
    Context->State.HasBestCoverageTargetValue = FALSE;
    Context->State.BestCoverageTargetValueIsDouble = FALSE;
    Context->State.BestCoverageTargetValueFound = FALSE;
    Context->State.BestMemoryCoverageForKeysSubset = FALSE;

    if (Result == S_OK) {
        Result = PH_E_TABLE_CREATE_PARAMETER_VALIDATION_FAILED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;

}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

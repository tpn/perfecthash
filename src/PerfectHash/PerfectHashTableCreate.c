/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashTableCreate.c

Abstract:

    This module primarily implements the Create() routine for the perfect hash
    table component.  Additionally, routines are provided for validating table
    create parameters, and predicting the number of attempts required to solve
    a graph based on a (posteriori) solutions-found ratio.

--*/

#include "stdafx.h"
#include <stdio.h>

#define UNBOUNDED_GRAPH_SOLVING_ATTEMPTS (~0U)
#define BOUNDED_GRAPH_SOLVING_ATTEMPTS_THRESHOLD 4096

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
// Bound pinned searches on decoded, native and unchecked file keys.
// Preserve the existing policy for projections of verified inputs.
//

static
BOOLEAN
PhUsesBoundedSeedSearch(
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
// A complete trailing-zero class forces a cycle when both products
// cover the same set and the remaining transforms are identical.
// Leave the ordinary graph available when the seed search can break
// the cycle. Callers can also request a bipartite graph explicitly.
//

static
BOOLEAN
PhProjectionForcesCycle(
    _In_ PPERFECT_HASH_TABLE Table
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
    ULARGE_INTEGER Pair;
    ULONG Cap = Context->FixedAttempts ?
                Context->FixedAttempts : Context->MaxAttempts;
    ULONG Threshold = Context->MaxSolveAttempts;
    BOOLEAN NormalizedOnly;
    BOOLEAN BothOdd;
    BOOLEAN TwoMultiplies;
    BOOLEAN FirstErased = FALSE;
    BOOLEAN SecondErased = FALSE;
    BOOLEAN FirstPinned = TRUE;
    BOOLEAN SecondPinned = TRUE;
    BOOLEAN HighBitOnly = FALSE;
    ULONG FirstMask = ~0u;
    ULONG SecondMask = ~0u;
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
    // A forest needs more vertices than edges. A common RX shift
    // can restrict the graph to too few vertices regardless of the
    // multipliers.
    //

    if (HashFunctionId != PerfectHashHashMultiplyShiftRFunctionId &&
        Keys->NumberOfKeys.QuadPart >= (1ULL << (32 - (Counts.Byte1 & 31u)))) {
        return TRUE;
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

    //
    // Multiplication commutes across a fixed zero rotation. If only
    // the last multiplier is pinned, put it first so that the zero
    // product test below also works for a free initial multiplier.
    //

    if (HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
        if (!Values[0] && Counts.Byte2 && !(Counts.Byte2 & 31u)) {
            Values[0] = Values[3];
            Values[3] = 0;
        }
        if (!Values[1] && Counts.Byte3 && !(Counts.Byte3 & 31u)) {
            Values[1] = Values[4];
            Values[4] = 0;
        }
    }

    //
    // A pinned x ^ (x >> 0) erases a leg regardless of its multipliers.
    // Otherwise the first multiplier must be known.
    //

    if (HashFunctionId == PerfectHashHashXorShiftMultiplyRXFunctionId ||
        HashFunctionId ==
            PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId) {
        FirstErased = Counts.Byte2 && !(Counts.Byte2 & 31u);
        SecondErased = Counts.Byte3 && !(Counts.Byte3 & 31u);
    }

    //
    // Only odd multipliers permute the class. Two even multipliers
    // collapse a high-bit pair to the same edge on either graph.
    // Let the solver report that failure. The per-word test below
    // still catches a singleton mapped to zero.
    //
    // Free factors start odd. Single-multiply hashes can alternate
    // parity only if the graph reaches a second attempt. With two
    // multiplies the factors stay odd until the first raw draw.
    //

    TwoMultiplies = (
        HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId ||
        HashFunctionId == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId
    );
    if (NormalizedOnly && (TwoMultiplies || Threshold == 1 || Cap == 1)) {
        BothOdd = ((!Values[0] || (Values[0] & 1u)) &&
                   (!Values[1] || (Values[1] & 1u)));
    } else {
        BothOdd = ((Values[0] & Values[1] & 1u) != 0);
    }
    if (HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId) {
        if (BothOdd && Keys->State.ProjectionHasCompleteOrbit) {
            return TRUE;
        }
    } else {
        //
        // GraphApplyUserSeeds checks a byte before GraphApplySeedMasks
        // reduces it to five bits. A nonzero byte can pin a zero count.
        //

        if (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
            First = Counts.Byte1;
            Second = Counts.Byte2;
        } else {
            First = Counts.Byte2;
            Second = Counts.Byte3;
        }
        FirstPinned = (FirstErased || !TwoMultiplies || Values[3]);
        SecondPinned = (SecondErased || !TwoMultiplies || Values[4]);

        if (First && Second && BothOdd &&
            Keys->State.ProjectionHasCompleteOrbit &&
            ((First ^ Second) & 31u) == 0 &&
            HashFunctionId != PerfectHashHashXorShiftMultiplyRXFunctionId) {
            //
            // With zero rotations each leg reduces to one product.
            // Different odd final factors still permute the class.
            //

            if (HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId &&
                !(First & 31u)) {
                if (((Values[3] & 1u) || (!Values[3] && NormalizedOnly)) &&
                    ((Values[4] & 1u) || (!Values[4] && NormalizedOnly))) {
                    return TRUE;
                }
            } else if (!TwoMultiplies ||
                       (Values[3] && Values[3] == Values[4])) {
                return TRUE;
            }
        }
    }

    //
    // A free final factor preserves zero. On normalized Mulshrolate4RX
    // draws it is odd, so it also preserves the high bit alone. For a
    // pinned right rotation R, bit (R - 1) mod 32 becomes that high bit.
    // Use one for the free factor only on words passing the mask below.
    //

    if (NormalizedOnly &&
        HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
        if (!FirstPinned && First) {
            FirstMask = ~(1u << ((First - 1u) & 31u));
            Values[3] = 1;
        }
        if (!SecondPinned && Second) {
            SecondMask = ~(1u << ((Second - 1u) & 31u));
            Values[4] = 1;
        }
    }

    //
    // A free initial factor usually leaves the product unknown. On
    // double-multiply hashes it stays odd through every normalized
    // draw. The high bit is the only nonzero word fixed by all odd
    // factors. It forms a complete trailing-zero class on its own.
    //

    if ((!FirstErased && !Values[0]) || (!SecondErased && !Values[1])) {
        if (!NormalizedOnly || !TwoMultiplies ||
            !Keys->State.ProjectionHasCompleteOrbit) {
            return FALSE;
        }
        HighBitOnly = TRUE;
        if (!Values[0]) {
            Values[0] = 1;
        }
        if (!Values[1]) {
            Values[1] = 1;
        }
    }

    if ((!FirstPinned && FirstMask == ~0u && (Values[0] & 1u)) ||
        (!SecondPinned && SecondMask == ~0u && (Values[1] & 1u))) {
        return FALSE;
    }

    //
    // Test pinned projections at the actual fixed graph width.
    //

    {
        ULONG Bits = 4;
        ULONG Shift;
        ULONGLONG Size = Table->RequestedNumberOfTableElements.QuadPart;

        if (Size) {
            Bits = 1;
            while (Bits < 31 && (1ULL << Bits) < Size) {
                Bits++;
            }
        } else {
            while (Bits < 31 &&
                   (1u << (Bits - 1)) < Keys->NumberOfKeys.LowPart) {
                Bits++;
            }
        }

        //
        // On normalized draws independent RX counts are nonzero.
        // MultiplyShiftR draws depend on the selected graph width.
        //

        if (NormalizedOnly) {
            if (HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
                Draws >>= Bits - 1;
            } else {
                Draws &= ~1u;
            }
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
        if (!First && FirstPinned) {
            FirstChoices = Byte2Choices ? Byte2Choices : Draws;
        }
        if (!Second && SecondPinned) {
            SecondChoices = Draws;
        }
    }

    //
    // Different words can rule out different count pairs. Stop at
    // the first pair without a forced self-loop. Start each scan at
    // the last conflicting word so a persistent loop costs one hash
    // per pair. A free multiplier must leave its input unchanged.
    //

    Index = 0;
    Words = (PULONG)Keys->KeyArrayBaseAddress;
    Hash = SeededHashExRoutines[HashFunctionId];
    for (FirstCount = 0; FirstCount < 32; FirstCount++) {
        if (!(FirstChoices & (1u << FirstCount))) {
            continue;
        }
        for (SecondCount = 0; SecondCount < 32; SecondCount++) {
            ULONG TrialMask = Mask;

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
            Values[2] = Counts.AsULong |
                        ((FirstCount | (SecondCount << 8)) << Offset);
            for (Count = 0; Count < Keys->NumberOfKeys.LowPart; Count++) {
                ULONG Word = Words[Index];

                if ((!HighBitOnly || Word == 0x80000000u) &&
                    (FirstPinned || !(Word * Values[0] & FirstMask)) &&
                    (SecondPinned || !(Word * Values[1] & SecondMask))) {
                    Pair.QuadPart = Hash(Word, Values, TrialMask);
                    if (Pair.LowPart == Pair.HighPart) {
                        break;
                    }
                }
                if (++Index == Keys->NumberOfKeys.LowPart) {
                    Index = 0;
                }
            }
            if (Count == Keys->NumberOfKeys.LowPart) {
                return FALSE;
            }
        }
    }
    return TRUE;
}

//
// Repeated differences imply equal pair sums. With tight tables these
// can produce 4-cycles across many seeds. Estimate the risk only after
// exhaustion, without recording any per-attempt graph statistics.
//

static
DECLSPEC_NOINLINE
VOID
PhPrintClusteredKeysHint(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ BOOLEAN CustomLayout
    )
{
    PPERFECT_HASH_KEYS Keys = Table->Keys;
    const ULONG *Words = (const ULONG *)Keys->KeyArrayBaseAddress;
    ULONGLONG Count = Keys->NumberOfKeys.QuadPart;
    ULONGLONG Span;
    ULONGLONG Pairs;
    ULONG MinKey;
    ULONG MaxKey;
    ULONG Index;
    ULONG GapLimit;
    ULONG SmallGaps = 0;
    PCSZ SizingHint;
#ifndef PH_WINDOWS
    struct sigaction Action;
#endif

    //
    // Only the single-table command reports this hint. BulkCreate owns
    // a compact progress row and online callers have separate guidance.
    //

    if (!IsContextTableCreate(Table->Context) ||
        !Table->Context->CommandLineW || !Table->Context->CommandLineW[0] ||
        Table->TableCreateFlags.Silent || Table->TableCreateFlags.Quiet ||
        !Words || Keys->KeySizeInBytes != sizeof(ULONG) || Count < 512) {
        return;
    }

    if (Table->HashFunctionId != PerfectHashHashMultiplyShiftRFunctionId &&
        Table->HashFunctionId != PerfectHashHashMultiplyShiftRXFunctionId &&
        Table->HashFunctionId != PerfectHashHashMulshrolate2RXFunctionId &&
        Table->HashFunctionId != PerfectHashHashMulshrolate4RXFunctionId) {
        return;
    }

#ifndef PH_WINDOWS
    //
    // The CLI ignores SIGPIPE. An embedding caller of TableCreateArgv
    // may not. Never risk terminating it on a closed diagnostic pipe.
    //

    if (sigaction(SIGPIPE, NULL, &Action) != 0 ||
        Action.sa_handler != SIG_IGN) {
        return;
    }
#endif

    //
    // Use the solver words after any downsizing. Callers can preserve
    // input order, so neither endpoint is necessarily an extremum. A
    // small gap must be at most 64 and no more than half the expected
    // spacing of uniform keys across the 32-bit domain.
    //

    MinKey = Words[0];
    MaxKey = Words[0];
    GapLimit = (ULONG)min(64ULL, (1ULL << 31) / Count);
    for (Index = 1; Index < Count; Index++) {
        ULONG Key = Words[Index];
        ULONG Previous = Words[Index - 1];
        ULONG Gap = Key >= Previous ? Key - Previous : Previous - Key;

        MinKey = min(MinKey, Key);
        MaxKey = max(MaxKey, Key);
        if (Gap <= GapLimit) {
            SmallGaps++;
        }
    }

    //
    // Look for small gaps between at least half the consecutive keys,
    // or at least eight pairs per possible difference. Above 262144 keys
    // even uniform 32-bit inputs meet the latter threshold, so require
    // twice the full-range density as well. PH_MAXIMUM_CHM_KEYS bounds
    // the pair count well within 64 bits.
    //

    Span = (ULONGLONG)MaxKey - MinKey;
    Pairs = Count * (Count - 1) / 2;
    if (2ULL * SmallGaps < Count - 1 &&
        (Span > (1ULL << 31) || Pairs < 8 * max(Span, 1ULL))) {
        return;
    }

    if (CustomLayout) {
        SizingHint = "Or enlarge the banks. To use --UseFastRange with "
                     "--TableElements, remove bank, preset and cache-skew "
                     "options.";
    } else if (Table->State.UsingFastRange) {
        SizingHint = "Or increase --TableElements. In one FastRange test "
                     "on HologramWorld, XOR folding took 1-4 attempts at "
                     "2.1x the key count and MultiplyShiftRX took 1813 at "
                     "4.25x.";
    } else {
        SizingHint = "Or increase --TableElements to a larger power of two.";
    }

    fprintf(stderr,
            "Clustered %skeys [0x%08X, 0x%08X] can form equal-sum 4-cycles "
            "(mod 2^32) with multiply/rotate hashes in tight tables.\n"
            "Try XorShiftMultiplyRX or MultiplyXorShiftMultiplyRX at this "
            "size before raising --MaxSolveAttempts.\n%s\n",
            KeysWereDownsized(Keys) ? "downsized " : "",
            (unsigned)MinKey,
            (unsigned)MaxKey,
            SizingHint);
}

//
// The assigned arrays have different histogram lengths. Read every metric
// using the layout copied from the winner, which can differ from the width
// of the emitted table.
//

static
VOID
CaptureWinningCoverage(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PPERFECT_HASH_TABLE_CREATE_RESULTS Results
    )
{
    BOOLEAN Use16 = (Table->State.CoverageUsesAssigned16 != 0);

#define COVERAGE_VALUE(Name)                                  \
    (Use16 ? Table->Coverage16->Name : Table->Coverage->Name)

    Results->Score = COVERAGE_VALUE(Score);
    Results->Rank = COVERAGE_VALUE(Rank);
    Results->Slope = COVERAGE_VALUE(Slope);
    Results->Intercept = COVERAGE_VALUE(Intercept);
    Results->CorrelationCoefficient = COVERAGE_VALUE(CorrelationCoefficient);
    Results->PredictedNumberOfFilledCacheLines =
        COVERAGE_VALUE(PredictedNumberOfFilledCacheLines);
    Results->TotalNumberOfPages = COVERAGE_VALUE(TotalNumberOfPages);
    Results->TotalNumberOfLargePages = COVERAGE_VALUE(TotalNumberOfLargePages);
    Results->TotalNumberOfCacheLines = COVERAGE_VALUE(TotalNumberOfCacheLines);
    Results->NumberOfUsedPages = COVERAGE_VALUE(NumberOfUsedPages);
    Results->NumberOfUsedLargePages = COVERAGE_VALUE(NumberOfUsedLargePages);
    Results->NumberOfUsedCacheLines = COVERAGE_VALUE(NumberOfUsedCacheLines);
    Results->NumberOfEmptyPages = COVERAGE_VALUE(NumberOfEmptyPages);
    Results->NumberOfEmptyLargePages = COVERAGE_VALUE(NumberOfEmptyLargePages);
    Results->NumberOfEmptyCacheLines = COVERAGE_VALUE(NumberOfEmptyCacheLines);
    Results->TotalNumberOfAssigned = COVERAGE_VALUE(TotalNumberOfAssigned);
    Results->WindowedEndpointCacheLines =
        COVERAGE_VALUE(WindowedEndpointCacheLines);
    Results->WindowedEndpointPages = COVERAGE_VALUE(WindowedEndpointPages);
    Results->EndpointReadConcentration =
        COVERAGE_VALUE(EndpointReadConcentration);
    Results->SimulatedDtlbMisses = COVERAGE_VALUE(SimulatedDtlbMisses);

    if (Results->Flags.FindBestGraph) {

#define CAPTURE_METRIC(Name, Comparison, Comparator)                           \
    case BestCoverageType##Comparison##Name##Id:                               \
        if (Results->Flags.BestCoverageValueIsDouble) {                        \
            Results->BestCoverageValueAsDouble = (DOUBLE)COVERAGE_VALUE(Name); \
        } else {                                                               \
            Results->BestCoverageValue = (ULONGLONG)COVERAGE_VALUE(Name);      \
        }                                                                      \
        break;

        switch (Results->BestCoverageTypeId) {
            BEST_COVERAGE_TYPE_TABLE_ENTRY(CAPTURE_METRIC)
            case BestCoverageTypeNullId:
            case BestCoverageTypeInvalidId:
                PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
                break;
        }

#undef CAPTURE_METRIC

    }

#undef COVERAGE_VALUE

}

//
// Capture the completed attempt before releasing the context for reuse.
// Only a successful create retains a table header and coverage allocation.
//

static
VOID
CaptureCreateResults(
    _Inout_ PPERFECT_HASH_TABLE Table,
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ HRESULT Result
    )
{
    PPERFECT_HASH_TABLE_CREATE_RESULTS Results = &Table->CreateResults;
    PPERFECT_HASH_TABLE_CREATE_RESULTS_FLAGS Flags = &Results->Flags;

    ZeroStructPointerInline(Results);
    Results->SizeOfStruct = sizeof(*Results);
    Results->TableCreateResult = Result;
    Results->AlgorithmId = Table->AlgorithmId;
    Results->HashFunctionId = Table->HashFunctionId;
    Results->MaskFunctionId = Table->MaskFunctionId;
    Results->MaximumConcurrency = Context->MaximumConcurrency;
    Results->KeySizeInBytes = Keys->KeySizeInBytes;
    Results->OriginalKeySizeInBytes = Keys->OriginalKeySizeInBytes;
    Results->NumberOfKeys = Keys->NumberOfKeys.QuadPart;
    Results->NumberOfEdges = Table->NumberOfEdges;
    Results->NumberOfVertices = Table->HashSize;
    if (Context->KeysSubset) {
        Results->NumberOfKeysInSubset = Context->KeysSubset->NumberOfValues;
    }

    Flags->SolutionFound = (Result == S_OK);
    Flags->FirstGraphWins = FirstSolvedGraphWins(Context);
    Flags->FindBestGraph = FindBestGraph(Context);
    Flags->FindBestMemoryCoverageForKeysSubset = ScoresKeysSubset(Context);
    Flags->UsedAssigned16 = Table->State.UsingAssigned16;
    Flags->KeysBitmapHasZero = Keys->Stats.KeysBitmap.Flags.HasZero;
    Flags->KeysBitmapContiguous = Keys->Stats.KeysBitmap.Flags.Contiguous;
    Flags->LowMemory = (Result == PH_I_LOW_MEMORY);
    Flags->OutOfMemory = (Result == PH_I_OUT_OF_MEMORY ||
                          Result == PH_I_CUDA_OUT_OF_MEMORY);
    Flags->OtherMemoryIssue = (
        Result == PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS ||
        Result == PH_I_TABLE_CREATED_BUT_VALUES_ARRAY_ALLOC_FAILED
    );
    if (Flags->FindBestGraph) {
        Results->BestCoverageTypeId = Context->BestCoverageType;
        Flags->BestCoverageValueIsDouble =
            DoesBestCoverageTypeUseDouble(Results->BestCoverageTypeId);
    }

    Results->RngId = Context->RngId;
    Results->RngFlags = Context->RngFlags;
    if (!IsSystemRng(Context)) {
        //
        // Random mode draws a fresh seed for each attempt. The context's
        // seed may belong to a previous request.
        //

        if (!Context->RngFlags.UseRandomStartSeed) {
            Results->RngStartSeed = Context->RngSeed;
        }
        Results->RngStartSubsequence = Context->RngSubsequence;
        Results->RngStartOffset = Context->RngOffset;
    }

    Results->NumberOfSeeds =
        (ULONG)HashRoutineNumberOfSeeds[Table->HashFunctionId];
    if (Context->UserSeeds && Context->UserSeeds->NumberOfValues) {
        Results->NumberOfUserSeeds = Context->UserSeeds->NumberOfValues;
        memcpy(Results->UserSeeds,
               Context->UserSeeds->Values,
               Results->NumberOfUserSeeds * sizeof(ULONG));
    }

    Results->FixedAttempts = Context->FixedAttempts;
    Results->MinAttempts = Context->MinAttempts;
    Results->MaxAttempts = Context->MaxAttempts;
    Results->Attempts = Context->Attempts;
    Results->FailedAttempts = Context->FailedAttempts;
    Results->NumberOfSolutionsFound = Context->FinishedCount;
    if (!IsUsingFixedSeed1Contraction(Table)) {
        Results->FirstAttemptSolved = Context->FirstAttemptSolved;
    }
    Results->NewBestGraphCount = Context->NewBestGraphCount;
    Results->EqualBestGraphCount = Context->EqualBestGraphCount;
    Results->BestCoverageAttempts = Context->BestCoverageAttempts;
    Results->VertexCollisionFailures = Context->VertexCollisionFailures;
    Results->WarpVertexCollisionFailures = Context->WarpVertexCollisionFailures;
    Results->CyclicGraphFailures = Context->CyclicGraphFailures;
    Results->HighestDeletedEdgesCount = Context->HighestDeletedEdgesCount;

    //
    // Each solve uses a single graph size. The resize count stays zero.
    //

    Results->NumberOfTableResizeEvents = 0;
    Results->GpuAddKeysSuccessButCpuAddKeysFailures =
        Context->GpuAddKeysSuccessButCpuAddKeysFailures;
    Results->GpuIsAcyclicButCpuIsCyclicFailures =
        Context->GpuIsAcyclicButCpuIsCyclicFailures;
    Results->GpuAndCpuAddKeysSuccess = Context->GpuAndCpuAddKeysSuccess;
    Results->GpuAndCpuIsAcyclicSuccess = Context->GpuAndCpuIsAcyclicSuccess;
    Results->SolveMicroseconds = Context->SolveElapsedMicroseconds.QuadPart;
    Results->VerifyMicroseconds = Context->VerifyElapsedMicroseconds.QuadPart;
    Results->SolveDurationInSeconds = (DOUBLE)Results->SolveMicroseconds / 1e6;

    if (Flags->SolutionFound) {
        Flags->UsedAvx2HashFunction = Table->Flags.UsedAvx2HashFunction;
        Flags->UsedAvx512HashFunction = Table->Flags.UsedAvx512HashFunction;
        Flags->UsedNeonHashFunction = Table->Flags.UsedNeonHashFunction;
        Flags->UsedJitHashFunction = Table->Flags.UsedJitHashFunction;
        Flags->UsedAvx2MemoryCoverageFunction =
            Table->Flags.UsedAvx2MemoryCoverageFunction;

        memcpy(Results->Seeds,
               &Table->TableInfoOnDisk->FirstSeed,
               Results->NumberOfSeeds * sizeof(ULONG));

        //
        // The GPU contraction search returns seeds and a count. Its
        // assignment pass has an unrelated ordinal and RNG position.
        //

        if (!IsUsingFixedSeed1Contraction(Table)) {
            if (!IsSystemRng(Context)) {
                Results->RngWinningSeed = Table->RngSeed;
                Results->RngWinningSubsequence = Table->RngSubsequence;
                Results->RngWinningOffset = Table->RngOffset;
                Results->RngWinningCurrentOffset = Table->RngCurrentOffset;
            }
            Results->AttemptThatFoundBestGraph = Table->WinningGraphAttempt;
            if (Flags->FirstGraphWins) {
                Results->FirstAttemptSolved = Table->WinningGraphAttempt;
            }
        }
        Results->PredictedAttempts = Table->PredictedAttempts;
        Results->SolutionsFoundRatio = Table->SolutionsFoundRatio;
        Results->NumberOfEmptyVertices = Table->NumberOfEmptyVertices;
        Results->NumberOfCollisionsDuringAssignment =
            Table->NumberOfCollisionsDuringAssignment;
        Results->MaximumGraphTraversalDepth = Table->MaximumGraphTraversalDepth;
        Results->AddKeysElapsedCycles = Table->AddKeysElapsedCycles.QuadPart;
        Results->HashKeysElapsedCycles = Table->HashKeysElapsedCycles.QuadPart;
        Results->AddHashedKeysElapsedCycles =
            Table->AddHashedKeysElapsedCycles.QuadPart;
        Results->AddKeysElapsedMicroseconds =
            Table->AddKeysElapsedMicroseconds.QuadPart;
        Results->HashKeysElapsedMicroseconds =
            Table->HashKeysElapsedMicroseconds.QuadPart;
        Results->AddHashedKeysElapsedMicroseconds =
            Table->AddHashedKeysElapsedMicroseconds.QuadPart;
        if (Table->AlgorithmId == PerfectHashChm02AlgorithmId) {
            Results->CuAddKeysMicroseconds =
                Table->CuAddKeysElapsedMicroseconds.QuadPart;
            Results->CuIsAcyclicMicroseconds =
                Table->CuIsAcyclicElapsedMicroseconds.QuadPart;
            Results->CuAssignMicroseconds =
                Table->CuAssignElapsedMicroseconds.QuadPart;
            Results->CuVerifyMicroseconds =
                Table->CuVerifyElapsedMicroseconds.QuadPart;
        }
        CaptureWinningCoverage(Table, Results);
    }

    Table->HasCreateResults = TRUE;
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
    BOOLEAN CheckFileKeys;
    BOOLEAN CustomBanks;
    ULONG ParameterIndex;
    PH_FAST_RANGE_OPTIONS Banks = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    ULONGLONG TableElements = 0;
    BOOLEAN SawPreset = FALSE;
    PCUNICODE_STRING JsonOutput = NULL;
    PPERFECT_HASH_TABLE_CREATE_RESULTS_CALLBACK_PARAM Callback = NULL;
    PERFECT_HASH_TABLE_CREATE_RESULTS ResultsSnapshot;
    BOOLEAN FireDirectCallback = FALSE;
#ifdef PH_WINDOWS
    HANDLE OwnedLowMemoryEvent = NULL;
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
                case TableCreateParameterJsonOutputId:
                    if (!Table->DeferResultsCallback ||
                        JsonOutput ||
                        !IsValidJsonOutputPath(&Param->AsUnicodeString)) {
                        return E_INVALIDARG;
                    }
                    JsonOutput = &Param->AsUnicodeString;
                    break;

                case TableCreateParameterResultsCallbackId:
                    if (Callback || !Param->AsResultsCallback.Callback) {
                        return E_INVALIDARG;
                    }
                    Callback = &Param->AsResultsCallback;
                    break;

                case TableCreateParameterTableElementsId:
                    TableElements = Param->AsULongLong;
                    if (!TableElements || TableElements > 0xffffffffULL) {
                        return E_INVALIDARG;
                    }
                    break;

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
                    SawPreset = TRUE;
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
    if (TableElements && (SawPreset || CustomBanks ||
                          TableCreateFlags.UseCacheSkew)) {
        return PH_E_INVALID_TABLE_CREATE_PARAMETERS;
    }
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

    if (TableCreateFlags.TuneBestGraphWithScore) {
        TableCreateFlags.TuneBestGraph = TRUE;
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
            TableCreateFlags.TuneBestGraph ||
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
    // Check the destination before submitting a solve. In-memory
    // creation needs no output directory.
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

    if (Table->Flags.Created) {
        ReleasePerfectHashTableLockExclusive(Table);
        ReleasePerfectHashContextLockExclusive(Context);
        return PH_E_TABLE_ALREADY_CREATED;
    }

    if (Table->Flags.Loaded) {
        ReleasePerfectHashTableLockExclusive(Table);
        ReleasePerfectHashContextLockExclusive(Context);
        return PH_E_TABLE_ALREADY_LOADED;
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

    Table->HasCreateResults = FALSE;
    Table->NumberOfEdges = 0;
    Table->HashSize = 0;
    Table->State.UsingAssigned16 = FALSE;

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

    CheckFileKeys = (
        (AlgorithmId == PerfectHashChm01AlgorithmId ||
         AlgorithmId == PerfectHashChm02AlgorithmId) &&
        IsGoodPerfectHashHashFunctionId(HashFunctionId) &&
        PhUsesBoundedSeedSearch(Keys)
    );
    if (CheckFileKeys && Keys->Stats.KeysBitmap.Flags.HasZero) {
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

    if (TableCreateFlags.UseFixedSeed1Contraction != FALSE) {
        if (AlgorithmId != PerfectHashChm02AlgorithmId ||
            HashFunctionId != PerfectHashHashMultiplyShiftRXFunctionId ||
            MaskFunctionId != PerfectHashAndMaskFunctionId ||
            TableCreateFlags.UseBipartiteGraph != FALSE ||
            TableCreateFlags.UseFastRange != FALSE ||
            TableCreateFlags.UseOriginalSeededHashRoutines != FALSE ||
            Keys->KeySizeInBytes != sizeof(ULONG) ||
            Keys->Stats.KeysBitmap.Flags.HasZero != FALSE) {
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
        OwnedLowMemoryEvent = Context->LowMemoryEvent;
    }
#endif

    Table->RequestedNumberOfTableElements.QuadPart = TableElements;
    if (TableElements && !TableCreateFlags.UseFastRange &&
        (!IsPowerOfTwo(TableElements) ||
         TableElements / 2 < max(Keys->NumberOfKeys.QuadPart, 8ULL))) {
        Result = PH_E_INVALID_TABLE_CREATE_PARAMETERS;
        goto Error;
    }

    //
    // Rebind index routines if the pinned legs require disjoint ranges.
    //

    if (CheckFileKeys &&
        Keys->State.HasNewProjection &&
        !Keys->State.ProjectionHasLiteralZero &&
        !Table->State.UsingBipartite &&
        PhProjectionForcesCycle(Table)) {
        if (Table->GraphImpl != 3 ||
            TableCreateFlags.UseOriginalSeededHashRoutines) {
            Result = PH_E_NOT_IMPLEMENTED;
            goto Error;
        }
        Table->TableCreateFlags.UseBipartiteGraph = TRUE;
        Table->State.UsingBipartite = TRUE;
        CompletePerfectHashTableInitialization(Table);
        if (!Table->IndexImplString) {
            Result = PH_E_NO_INDEX_IMPL_C_STRING_FOUND;
            goto Error;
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
            goto Error;
        }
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

    Result = CreationRoutines[AlgorithmId](Table);

    if (Table->OutputDirectory) {
        PPERFECT_HASH_DIRECTORY Directory = Table->OutputDirectory;

        //
        // All file work has finished. Publish a binary pair only after
        // success. Cancel any pending directory move on failure.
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
            PH_ERROR(PerfectHashDirectoryClose, CloseResult);
            Result = CloseResult;
        }
    }

    RELEASE(Table->OutputPath);

    if (Result != S_OK) {
        if (Result == PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED) {
            PhPrintClusteredKeysHint(Table,
                                     SawPreset || CustomBanks ||
                                     TableCreateFlags.UseCacheSkew);
        }
        goto Error;
    }

    //
    // Online CHM assignment handles its own label storage. Retrying a
    // failed allocation here would leave all the labels unassigned.
    //

    if (!IsTableCreateOnly(Table) && !Table->State.UsingOutputLabels32) {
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
    if (OwnedLowMemoryEvent) {
        if (!CloseEvent(OwnedLowMemoryEvent)) {
            SYS_ERROR(CloseHandle);
        }
        Context->LowMemoryEvent = NULL;
    }
#endif

    if (Result == E_OUTOFMEMORY) {

        //
        // Convert the out-of-memory error code into our equivalent info code.
        //

        Result = PH_I_OUT_OF_MEMORY;
    }

    if (SUCCEEDED(Result)) {
        CaptureCreateResults(Table, Context, Keys, Result);
        if (Callback && !Table->DeferResultsCallback && !CtrlCPressed) {
            ResultsSnapshot = Table->CreateResults;
            FireDirectCallback = TRUE;
        }
    }

    RELEASE(Table->Context);
    RELEASE(Table->Keys);

    Context->Table = NULL;
    Context->State.NeedsReset = TRUE;

    ReleasePerfectHashContextLockExclusive(Context);
    ReleasePerfectHashTableLockExclusive(Table);

    //
    // Direct callers can inspect the snapshot from the callback. Context
    // wrappers defer notification until the post-create work succeeds.
    //

    if (FireDirectCallback) {
        PCUNICODE_STRING KeysPath = (Keys->File && Keys->File->Path ?
                                     &Keys->File->Path->FullPath : NULL);

        Callback->Callback(Callback->CallbackContext,
                           KeysPath,
                           &ResultsSnapshot);
    }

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
    BOOLEAN SawMinAttempts = FALSE;
    BOOLEAN SawMaxAttempts = FALSE;
    BOOLEAN SawFixedAttempts = FALSE;
    BOOLEAN SawTargetNumberOfSolutions = FALSE;
    BOOLEAN SawMaxSolveAttempts = FALSE;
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
    Context->MinAttempts = 0;
    Context->MaxAttempts = 0;
    Context->TargetNumberOfSolutions = 0;
    Context->MaxSolveAttempts = UNBOUNDED_GRAPH_SOLVING_ATTEMPTS;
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
    Context->UserSeeds = NULL;
    Context->State.HasBestCoverageTargetValue = FALSE;
    Context->State.BestCoverageTargetValueIsDouble = FALSE;
    Context->State.BestCoverageTargetValueFound = FALSE;
    Context->State.BestMemoryCoverageForKeysSubset = FALSE;
    Table->Remark = NULL;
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
    // Reject incompatible coverage and weighted seed options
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
            Id == TableCreateParameterBestCoverageTargetValueId) {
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

            case TableCreateParameterMaxSolveAttemptsId:
                if (!Param->AsULong) {
                    Result = PH_E_INVALID_TABLE_CREATE_PARAMETERS;
                    goto Error;
                }
                Context->MaxSolveAttempts = Param->AsULong;
                SawMaxSolveAttempts = TRUE;
                break;

            case TableCreateParameterTableElementsId:
            case TableCreateParameterJsonOutputId:
            case TableCreateParameterResultsCallbackId:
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
                if (Param->AsValueArray.NumberOfValues > MAX_NUMBER_OF_SEEDS ||
                    (Param->AsValueArray.NumberOfValues &&
                     !Param->AsValueArray.Values)) {
                    Result = E_INVALIDARG;
                    goto Error;
                }
                if (Param->AsValueArray.NumberOfValues &&
                    Param->AsValueArray.ValueSizeInBytes != sizeof(ULONG)) {
                    Result = PH_E_INVALID_USER_SEEDS_ELEMENT_SIZE;
                    goto Error;
                }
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

            case TableCreateParameterRemarkId:
                if (!IsValidOrEmptyUnicodeString(&Param->AsUnicodeString) ||
                    Param->AsUnicodeString.Length % sizeof(WCHAR) != 0) {
                    Result = E_INVALIDARG;
                    goto Error;
                }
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
            case TableCreateParameterReserved1Id:
            case TableCreateParameterReserved2Id:
            case TableCreateParameterReserved3Id:
            case TableCreateParameterReserved27Id:
            case TableCreateParameterInvalidId:
            default:
                Result = PH_E_INVALID_TABLE_CREATE_PARAMETER_ID;
                goto Error;

        }
    }

    //
    // Keep the primary in the three slots even when a caller supplies
    // explicit coverage and shortlist options in either order.
    //

    if (Table->TableCreateFlags.TuneBestGraphWithScore &&
        (Context->BestGraphShortlistCount != 3 ||
         Context->BestCoverageType !=
             BestCoverageTypeLowestWindowedEndpointCacheLinesId)) {
        Result = E_INVALIDARG;
        goto Error;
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
        Table->TableCreateFlags.TuneBestGraphWithScore = FALSE;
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

    Constrained = (
        PhUsesBoundedSeedSearch(Table->Keys) &&
        IsGoodPerfectHashHashFunctionId(Table->HashFunctionId) &&
        PhHasSeedOverride(Table)
    );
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

    if (SawMaxSolveAttempts) {
        if (!FirstSolvedGraphWins(Context) ||
            SawMinAttempts || SawMaxAttempts || SawFixedAttempts) {
            Result = PH_E_INVALID_TABLE_CREATE_PARAMETERS;
            goto Error;
        }
    } else if (Constrained ||
               ((!FindBestMemoryCoverage(Context) ||
                 Context->TargetNumberOfSolutions) &&
                (Table->TableCreateFlags.UseBipartiteGraph ||
                 Table->TableCreateFlags.UseFastRange))) {
        //
        // A solution target or equal-best limit cannot stop a search
        // that never finds its first solution. Explicit statistical
        // budgets take precedence in PhGraphAttemptLimit().
        //

        Context->MaxSolveAttempts = BOUNDED_GRAPH_SOLVING_ATTEMPTS_THRESHOLD;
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
            !SawMaxSolveAttempts || !Context->MaxSolveAttempts ||
            Context->RngSubsequence >
                ~0ULL - GetSeedAttempt(Table, Context->MaxSolveAttempts)) {
            Result = PH_E_INVALID_TABLE_CREATE_PARAMETERS;
            goto Error;
        }
    }

    if (Table->TableCreateFlags.UseFixedSeed1Contraction != FALSE) {
        if (!FirstSolvedGraphWins(Context) ||
            Context->UserSeeds ||
            (Table->TableCreateParameters &&
             Table->TableCreateParameters->Flags.HasSeedMaskCounts) ||
            Table->CuAttemptStride ||
            Table->TableCreateFlags.DisableOddSeeds) {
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
    // A pinned search may repeat indefinitely without improving.
    // Keep this safeguard independent of the first-winner limit.
    //

    if (Constrained && FindBestMemoryCoverage(Context) &&
        !Context->FixedAttempts && !Context->MaxAttempts &&
        !Context->MaxNumberOfEqualBestGraphs &&
        !Table->MaxSolveTimeInSeconds) {
        Context->BestGraphAttemptLimit = BOUNDED_GRAPH_SOLVING_ATTEMPTS_THRESHOLD;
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
    Context->UserSeeds = NULL;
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

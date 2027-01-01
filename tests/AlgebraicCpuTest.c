/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    AlgebraicCpuTest.c

Abstract:

    Host tests for the Rot31 and TwoEq64 families.  Check the arithmetic,
    then build tables for 32-bit and 64-bit keys and confirm that every key
    maps to its own ordinal through the scalar, batched and prefetching
    lookups.  An independent bitmap confirms the results are a permutation
    of [0, N).

    Usage:

        AlgebraicCpuTest                    Run the default sizes.
        AlgebraicCpuTest --large            Also run ten million keys.
        AlgebraicCpuTest --stats Family Keys Trials [CellsPerKey [SlopeBits]]
                                            Report the single-seed success
                                            rate.  Family is rot31 or
                                            twoeq64.

--*/

#include <PerfectHash/PerfectHashAlgebraic.h>

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(Expression)                                             \
    do {                                                              \
        if (!(Expression)) {                                          \
            fprintf(stderr, "%s:%d: failed %s\n", __FILE__, __LINE__, \
                    #Expression);                                     \
            return 0;                                                 \
        }                                                             \
    } while (0)

typedef enum _KEY_PATTERN {
    KeyPatternRandom = 0,
    KeyPatternSequential = 1,
    KeyPatternStrided = 2
} KEY_PATTERN;

static
uint32_t
Mix32(
    _In_ uint32_t Value
    )
{
    Value ^= Value >> 16;
    Value *= 0x7feb352du;
    Value ^= Value >> 15;
    Value *= 0x846ca68bu;
    return Value ^ (Value >> 16);
}

static
void *
MakeKeys(
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ KEY_PATTERN Pattern,
    _In_ uint64_t Salt
    )
/*++

Routine Description:

    Allocate distinct keys.  Each pattern is a bijection of the ordinal.

Arguments:

    NumberOfKeys - Supplies the number of keys.

    KeySizeInBytes - Supplies 4 or 8.

    Pattern - Supplies the key pattern.

    Salt - Supplies a value that selects a different random set.

Return Value:

    The keys, or NULL.  Release them with free().

--*/
{
    uint32_t *Keys32;
    uint64_t *Keys64;
    uint64_t Index;
    uint64_t Value;

    if (!PhAlgebraicByteCountFits(NumberOfKeys, sizeof(*Keys64), SIZE_MAX)) {
        return NULL;
    }

    if (KeySizeInBytes == 4) {
        Keys32 = (uint32_t *)calloc((size_t)NumberOfKeys, sizeof(*Keys32));
        if (Keys32 == NULL) {
            return NULL;
        }

        for (Index = 0; Index < NumberOfKeys; Index++) {
            if (Pattern == KeyPatternRandom) {
                Keys32[Index] = Mix32((uint32_t)Index + (uint32_t)Salt);
            } else if (Pattern == KeyPatternSequential) {
                Keys32[Index] = (uint32_t)Index;
            } else {
                Keys32[Index] = (uint32_t)Index * 4096u;
            }
        }

        return Keys32;
    }

    Keys64 = (uint64_t *)calloc((size_t)NumberOfKeys, sizeof(*Keys64));
    if (Keys64 == NULL) {
        return NULL;
    }

    for (Index = 0; Index < NumberOfKeys; Index++) {
        if (Pattern == KeyPatternRandom) {
            Value = PhAlgebraicMix64(Index, Salt ^ 0x243f6a8885a308d3ull);
        } else if (Pattern == KeyPatternSequential) {
            Value = 0xffffffff00000000ull + Index;
        } else {
            Value = Index << 20;
        }

        Keys64[Index] = Value;
    }

    return Keys64;
}

static
int
CheckArithmetic(
    void
    )
{
    uint64_t State = 0x9e3779b97f4a7c15ull;
    uint32_t Index;
    uint32_t Shift;
    uint32_t Left;
    uint32_t Right;
    uint32_t Power;

    //
    // Rotation multiplies by a power of two and two has order 31.
    //

    for (Index = 0; Index < 100000; Index++) {
        State = PhAlgebraicMix64(State, Index);
        Left = (uint32_t)(State % PH_ALGEBRAIC_MERSENNE31);
        Right = (uint32_t)((State >> 31) % PH_ALGEBRAIC_MERSENNE31);
        Shift = (uint32_t)(State >> 59) % 31;
        Power = (uint32_t)((1ull << Shift) % PH_ALGEBRAIC_MERSENNE31);

        CHECK(PhAlgebraicRot31(Left, Shift) ==
              (uint32_t)(((uint64_t)Left * Power) %
                         PH_ALGEBRAIC_MERSENNE31));
        CHECK(PhAlgebraicAddP(Left, Right) ==
              (uint32_t)(((uint64_t)Left + Right) %
                         PH_ALGEBRAIC_MERSENNE31));
        CHECK(PhAlgebraicSubP(Left, Right) ==
              (uint32_t)(((uint64_t)Left + PH_ALGEBRAIC_MERSENNE31 -
                          Right) % PH_ALGEBRAIC_MERSENNE31));
        CHECK(PhAlgebraicMulP(Left, Right) ==
              (uint32_t)(((uint64_t)Left * Right) %
                         PH_ALGEBRAIC_MERSENNE31));
        if (Left != 0) {
            CHECK(PhAlgebraicMulP(Left, PhAlgebraicInverseP(Left)) == 1);
        }

        CHECK(PhRot31ShiftFromThird((uint32_t)State) >= 1);
        CHECK(PhRot31ShiftFromThird((uint32_t)State) <= 30);
    }

    CHECK(PhAlgebraicRot31(PH_ALGEBRAIC_MERSENNE31 - 1, 0) ==
          PH_ALGEBRAIC_MERSENNE31 - 1);
    CHECK(PhAlgebraicReduceP(0) == 0);
    CHECK(PhAlgebraicReduceP(PH_ALGEBRAIC_MERSENNE31) == 0);
    CHECK(PhAlgebraicReduceP((uint64_t)(PH_ALGEBRAIC_MERSENNE31 - 1) *
                             (PH_ALGEBRAIC_MERSENNE31 - 1)) == 1);
    CHECK(PhRot31ShiftFromThird(0) == 1);
    CHECK(PhRot31ShiftFromThird(0xffffffffu) == 30);
    return 1;
}

static
int
CheckTable(
    _In_ PPH_ALGEBRAIC_BUILD Build
    )
/*++

Routine Description:

    Confirm the order-preserving bijection through every host lookup.

Arguments:

    Build - Supplies a completed build with its keys and table.

Return Value:

    Nonzero on success.

--*/
{
    PH_ROT31_VIEW Rot31View;
    PH_TWOEQ64_VIEW TwoEq64View;
    const uint32_t *Keys32 = (const uint32_t *)Build->Keys;
    const uint64_t *Keys64 = (const uint64_t *)Build->Keys;
    uint32_t *Indexes;
    uint8_t *Seen;
    uint64_t Index;
    uint64_t Key;
    uint64_t NumberOfKeys = Build->NumberOfKeys;
    uint32_t Result;
    uint32_t Pass;
    int Wide = (Build->KeySizeInBytes == 8);
    int Rot31 = (Build->Family == PhAlgebraicFamilyRot31);

    CHECK(PhAlgebraicVerify(Build) == PhAlgebraicSuccess);

    Indexes = (uint32_t *)calloc((size_t)NumberOfKeys, sizeof(*Indexes));
    Seen = (uint8_t *)calloc((size_t)NumberOfKeys, 1);
    CHECK(Indexes != NULL && Seen != NULL);

    Rot31View = PhRot31MakeView(Build, Build->Table);
    TwoEq64View = PhTwoEq64MakeView(Build, Build->Table);

    for (Index = 0; Index < NumberOfKeys; Index++) {
        Key = (Wide ? Keys64[Index] : Keys32[Index]);
        Result = (Rot31 ?
                  PhRot31Index(Rot31View, Key) :
                  PhTwoEq64Index(TwoEq64View, Key));
        CHECK(Result < NumberOfKeys);
        CHECK(Seen[Result] == 0);
        Seen[Result] = 1;
        CHECK(Result == (uint32_t)Index);
    }

    for (Pass = 0; Pass < 2; Pass++) {
        memset(Indexes, 0xff, (size_t)NumberOfKeys * sizeof(*Indexes));

        if (Rot31 && Wide && Pass == 0) {
            PhRot31IndexBatch64(Rot31View, Keys64, NumberOfKeys, Indexes);
        } else if (Rot31 && Wide) {
            PhRot31IndexBatchPrefetch64(Rot31View,
                                        Keys64,
                                        NumberOfKeys,
                                        Indexes);
        } else if (Rot31 && Pass == 0) {
            PhRot31IndexBatch32(Rot31View, Keys32, NumberOfKeys, Indexes);
        } else if (Rot31) {
            PhRot31IndexBatchPrefetch32(Rot31View,
                                        Keys32,
                                        NumberOfKeys,
                                        Indexes);
        } else if (Wide && Pass == 0) {
            PhTwoEq64IndexBatch64(TwoEq64View,
                                  Keys64,
                                  NumberOfKeys,
                                  Indexes);
        } else if (Wide) {
            PhTwoEq64IndexBatchPrefetch64(TwoEq64View,
                                          Keys64,
                                          NumberOfKeys,
                                          Indexes);
        } else if (Pass == 0) {
            PhTwoEq64IndexBatch32(TwoEq64View,
                                  Keys32,
                                  NumberOfKeys,
                                  Indexes);
        } else {
            PhTwoEq64IndexBatchPrefetch32(TwoEq64View,
                                          Keys32,
                                          NumberOfKeys,
                                          Indexes);
        }

        for (Index = 0; Index < NumberOfKeys; Index++) {
            CHECK(Indexes[Index] == (uint32_t)Index);
        }
    }

    free(Seen);
    free(Indexes);
    return 1;
}

static
int
BuildAndCheck(
    _In_ PH_ALGEBRAIC_FAMILY Family,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ KEY_PATTERN Pattern,
    _In_ double CellsPerKey
    )
{
    PH_ALGEBRAIC_BUILD Build;
    void *Keys;
    int Result;

    Keys = MakeKeys(NumberOfKeys, KeySizeInBytes, Pattern, NumberOfKeys);
    CHECK(Keys != NULL);

    memset(&Build, 0, sizeof(Build));
    Build.SizeOfStruct = sizeof(Build);
    Build.Family = Family;
    Build.Keys = Keys;
    Build.NumberOfKeys = NumberOfKeys;
    Build.KeySizeInBytes = KeySizeInBytes;
    Build.BaseSeed = 0x5eed0000 + NumberOfKeys;
    Build.CellsPerKey = CellsPerKey;
    Build.Flags.Verify = 1;

    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicSuccess);
    CHECK(Build.TableSizeInBytes != 0);
    CHECK(Build.SlopeBits == (Family == PhAlgebraicFamilyRot31 ? 0 : 16));
    if (CellsPerKey == PH_ALGEBRAIC_TWOEQ64_COMPACT_CELLS_PER_KEY &&
        NumberOfKeys >= 16 && NumberOfKeys % 16 == 0) {
        CHECK(Build.TableSizeInBytes == 5 * NumberOfKeys);
    }

    Build.Table = malloc(Build.TableSizeInBytes);
    CHECK(Build.Table != NULL);
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicSuccess);

    Result = CheckTable(&Build);

    printf("%-8s keys=%-9llu width=%u pattern=%d attempts=%u waves=%u "
           "cycles=%u bits/key=%.2f %s\n",
           Family == PhAlgebraicFamilyRot31 ? "Rot31" : "TwoEq64",
           (unsigned long long)NumberOfKeys,
           KeySizeInBytes * 8,
           (int)Pattern,
           Build.Attempts,
           Build.Waves,
           Build.PinnedCycles,
           8.0 * (double)Build.TableSizeInBytes / (double)NumberOfKeys,
           Result ? "ok" : "FAILED");

    free(Build.Table);
    free(Keys);
    return Result;
}

static
int
CheckRejections(
    void
    )
{
    PH_ALGEBRAIC_BUILD Build;
    uint32_t Keys[64];
    uint64_t Table[512];
    uint32_t Index;

    for (Index = 0; Index < 64; Index++) {
        Keys[Index] = Index * 7 + 1;
    }

    memset(&Build, 0, sizeof(Build));
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhAlgebraicBuild(NULL) == PhAlgebraicInvalidArgument);
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicInvalidArgument);

    Build.SizeOfStruct = sizeof(Build);
    Build.Family = PhAlgebraicFamilyRot31;
    Build.Keys = Keys;
    Build.NumberOfKeys = 64;
    Build.KeySizeInBytes = 3;
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicInvalidArgument);

    Build.KeySizeInBytes = 4;
    Build.Family = 7;
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicInvalidArgument);

    Build.Family = PhAlgebraicFamilyTwoEq64;
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(!IsValidPhAlgebraicBuildFlags(NULL));
    CHECK(IsValidPhAlgebraicBuildFlags(&Build.Flags));
    Build.Flags.Verify = 1;
    CHECK(Build.Flags.AsULong == 1);
    CHECK(IsValidPhAlgebraicBuildFlags(&Build.Flags));
    Build.Flags.Unused = 1;
    CHECK(!IsValidPhAlgebraicBuildFlags(&Build.Flags));
    CHECK(PhAlgebraicGetGeometry(&Build) == PhAlgebraicInvalidArgument);
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicInvalidArgument);
    Build.Flags.AsULong = 0;
    Build.Keys = (uint8_t *)Keys + 1;
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicInvalidArgument);
    Build.Keys = Keys;
    Build.SlopeBits = 17;
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicInvalidArgument);

    Build.SlopeBits = 0;
    Build.CellsPerKey = 1000.0;
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicInvalidArgument);

    //
    // A buffer smaller than the reported size is rejected.
    //

    Build.CellsPerKey = 0.0;
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicSuccess);
    CHECK(Build.TableSizeInBytes <= sizeof(Table));
    Build.Table = Table;
    Build.TableSizeInBytes -= 1;
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicInvalidArgument);
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicInvalidArgument);
    Build.TableSizeInBytes = sizeof(Table);
    Build.Table = (uint8_t *)Table + 1;
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicInvalidArgument);
    Build.Table = Table;
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicSuccess);
    Build.Flags.Unused = 1;
    CHECK(PhAlgebraicVerify(&Build) == PhAlgebraicInvalidArgument);
    Build.Flags.Unused = 0;
    Build.Size2++;
    CHECK(PhAlgebraicVerify(&Build) == PhAlgebraicInvalidArgument);
    Build.Size2--;
    Build.SlopeBits = 0;
    CHECK(PhAlgebraicVerify(&Build) == PhAlgebraicInvalidArgument);
    Build.SlopeBits = 16;
    memset(Table, 0, sizeof(Table));
    CHECK(PhAlgebraicVerify(&Build) == PhAlgebraicInvariantFailed);

    //
    // A dense graph exhausts its seed budget even with distinct keys.
    //

    Build.CellsPerKey = 0.25;
    Build.MaxAttempts = 1;
    CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicNoSolution);
    CHECK(Build.Attempts == 1 && Build.FailedAttempts == 1);

    //
    // Duplicate keys have no solution under any seed.
    //

    Keys[63] = Keys[0];
    for (Index = PhAlgebraicFamilyRot31;
         Index <= PhAlgebraicFamilyTwoEq64;
         Index++) {
        memset(&Build, 0, sizeof(Build));
        Build.SizeOfStruct = sizeof(Build);
        Build.Family = Index;
        Build.Keys = Keys;
        Build.NumberOfKeys = 64;
        Build.KeySizeInBytes = 4;
        Build.Table = Table;
        Build.TableSizeInBytes = sizeof(Table);
        CHECK(PhAlgebraicBuild(&Build) == PhAlgebraicDuplicateKeys);
        CHECK(Build.Attempts == PH_ALGEBRAIC_DEFAULT_MAX_ATTEMPTS);
    }

    return 1;
}

static
int
CheckSizeBounds(
    void
    )
/*++

Routine Description:

    Check the byte-count bounds at their edges.  Nothing here allocates a
    table or reads a key.

Arguments:

    None.

Return Value:

    Nonzero on success.

--*/
{
    PH_ALGEBRAIC_BUILD Build;
    uint64_t Key = 1;
    int Wide = (SIZE_MAX > 0xffffffffu);

    //
    // A 32-bit size_t holds 2^28 - 1 sixteen-byte elements and no more.
    // 33,554,433 keys at 64 cells per key make 1,073,741,856 buckets, which
    // pass the bank cap and must not pass this one.
    //

    CHECK(PhAlgebraicByteCountFits(0x0fffffffull, 16, 0xffffffffull));
    CHECK(!PhAlgebraicByteCountFits(0x10000000ull, 16, 0xffffffffull));
    CHECK(!PhAlgebraicByteCountFits(0x40000020ull, 16, 0xffffffffull));
    CHECK(PhAlgebraicByteCountFits(UINT64_MAX / 8, 8, UINT64_MAX));
    CHECK(!PhAlgebraicByteCountFits(UINT64_MAX / 8 + 1, 8, UINT64_MAX));

    memset(&Build, 0, sizeof(Build));
    Build.SizeOfStruct = sizeof(Build);
    Build.Family = PhAlgebraicFamilyTwoEq64;
    Build.Keys = &Key;
    Build.KeySizeInBytes = 8;
    Build.NumberOfKeys = 33554433;
    Build.CellsPerKey = 64.0;
    if (Wide) {
        CHECK(PhAlgebraicGetGeometry(&Build) == PhAlgebraicSuccess);
        CHECK((uint64_t)Build.Size1 + Build.Size2 == 0x40000020ull);
        CHECK(Build.TableSizeInBytes / 8 == 0x40000020ull);
    } else {
        CHECK(PhAlgebraicGetGeometry(&Build) == PhAlgebraicInvalidArgument);
    }

    //
    // The largest key count at the default ratio, then one key more.
    //

    Build.CellsPerKey = 0.0;
    Build.NumberOfKeys = PH_ALGEBRAIC_TWOEQ64_MAX_KEYS;
    if (Wide) {
        CHECK(PhAlgebraicGetGeometry(&Build) == PhAlgebraicSuccess);
        CHECK(Build.Size1 == 751619277u && Build.Size2 == 751619277u);
        CHECK(Build.TableSizeInBytes / 16 == 751619277u);
    } else {
        CHECK(PhAlgebraicGetGeometry(&Build) == PhAlgebraicInvalidArgument);
    }

    Build.NumberOfKeys = (uint64_t)PH_ALGEBRAIC_TWOEQ64_MAX_KEYS + 1;
    CHECK(PhAlgebraicGetGeometry(&Build) == PhAlgebraicInvalidArgument);

    //
    // Rot31 stops at 2^28 - 1 vertices.
    //

    Build.Family = PhAlgebraicFamilyRot31;
    Build.CellsPerKey = 2.0;
    Build.NumberOfKeys = 134217727;
    CHECK(PhAlgebraicGetGeometry(&Build) == PhAlgebraicSuccess);
    CHECK(Build.Size1 + Build.Size2 == 268435454u);
    Build.NumberOfKeys = 134217728;
    CHECK(PhAlgebraicGetGeometry(&Build) == PhAlgebraicInvalidArgument);

    //
    // A key count whose widened copy has no size is rejected up front.
    //

    CHECK(PhAlgebraicCheckDistinctKeys(&Key, 8, (uint64_t)SIZE_MAX / 8 + 1) ==
          PhAlgebraicInvalidArgument);

    return 1;
}

static
_Success_(return != 0)
int
ParseCount(
    _In_z_ const char *Text,
    _In_ uint64_t Maximum,
    _Out_ uint64_t *Value
    )
/*++

Routine Description:

    Parse a positive decimal count with no sign and no trailing text.

Arguments:

    Text - Supplies the text.

    Maximum - Supplies the largest value accepted.

    Value - Receives the count.

Return Value:

    Nonzero on success.

--*/
{
    char *End = NULL;
    unsigned long long Parsed;

    if (Text[0] < '0' || Text[0] > '9') {
        return 0;
    }

    errno = 0;
    Parsed = strtoull(Text, &End, 10);
    if (errno != 0 || *End != '\0' || Parsed == 0 || Parsed > Maximum) {
        return 0;
    }

    *Value = Parsed;
    return 1;
}

static
int
RunStatistics(
    _In_ int NumberOfArguments,
    _In_ char **Arguments
    )
/*++

Routine Description:

    Try many independent seeds, one attempt each, and report how many
    succeed.

Arguments:

    NumberOfArguments - Supplies the argument count.

    Arguments - Supplies the family, key count, trial count and the
        optional ratio and slope width.

Return Value:

    A process exit code.

--*/
{
    PH_ALGEBRAIC_BUILD Build;
    PH_ALGEBRAIC_BUILD Template;
    void *Keys;
    uint64_t NumberOfKeys;
    uint64_t Waves = 0;
    uint64_t Cycles = 0;
    uint64_t Parsed = 0;
    uint32_t Trials;
    uint32_t Trial;
    uint32_t Successes = 0;
    uint32_t MaxWaves = 0;
    int32_t Status;
    char *End = NULL;

    memset(&Template, 0, sizeof(Template));
    Template.SizeOfStruct = sizeof(Template);

    if (NumberOfArguments < 5 || NumberOfArguments > 7 ||
        !ParseCount(Arguments[3], PH_ALGEBRAIC_TWOEQ64_MAX_KEYS,
                    &NumberOfKeys) ||
        !ParseCount(Arguments[4], 0xffffffffu, &Parsed)) {
        fprintf(stderr, "Expected: --stats Family Keys Trials "
                        "[CellsPerKey [SlopeBits]]\n");
        return 2;
    }

    Trials = (uint32_t)Parsed;

    if (strcmp(Arguments[2], "rot31") == 0) {
        Template.Family = PhAlgebraicFamilyRot31;
    } else if (strcmp(Arguments[2], "twoeq64") == 0) {
        Template.Family = PhAlgebraicFamilyTwoEq64;
    } else {
        fprintf(stderr, "Family must be rot31 or twoeq64\n");
        return 2;
    }

    if (NumberOfArguments > 5) {
        Template.CellsPerKey = strtod(Arguments[5], &End);
        if (End == Arguments[5] || *End != '\0') {
            fprintf(stderr, "Invalid CellsPerKey\n");
            return 2;
        }
    }

    if (NumberOfArguments > 6) {

        //
        // Zero selects the default width.
        //

        if (strcmp(Arguments[6], "0") == 0) {
            Parsed = 0;
        } else if (!ParseCount(Arguments[6],
                               PH_ALGEBRAIC_TWOEQ64_MAX_SLOPE_BITS,
                               &Parsed)) {
            fprintf(stderr, "Invalid SlopeBits\n");
            return 2;
        }

        Template.SlopeBits = (uint32_t)Parsed;
    }

    //
    // Size the table before generating any key.  The geometry rejects
    // counts and ratios that have no valid size and reads no key.
    //

    Template.Keys = &Parsed;
    Template.NumberOfKeys = NumberOfKeys;
    Template.KeySizeInBytes = 8;
    Template.MaxAttempts = 1;

    Build = Template;
    Status = PhAlgebraicGetGeometry(&Build);
    if (Status != PhAlgebraicSuccess) {
        fprintf(stderr, "Geometry failed: %d\n", Status);
        return 2;
    }

    Keys = MakeKeys(NumberOfKeys, 8, KeyPatternRandom, 12345);
    if (Keys == NULL) {
        return 1;
    }

    Template.Keys = Keys;
    Template.Table = malloc(Build.TableSizeInBytes);
    Template.TableSizeInBytes = Build.TableSizeInBytes;
    if (Template.Table == NULL) {
        return 1;
    }

    for (Trial = 0; Trial < Trials; Trial++) {
        Build = Template;
        Build.BaseSeed = 0x1000 + Trial;
        Status = PhAlgebraicBuild(&Build);
        if (Status == PhAlgebraicSuccess) {
            if (PhAlgebraicVerify(&Build) != PhAlgebraicSuccess) {
                fprintf(stderr, "Verification failed at trial %u\n", Trial);
                return 1;
            }

            Successes++;
            Waves += Build.Waves;
            Cycles += Build.PinnedCycles;
            if (Build.Waves > MaxWaves) {
                MaxWaves = Build.Waves;
            }
        } else if (Status != PhAlgebraicNoSolution) {
            fprintf(stderr, "Unexpected status %d\n", Status);
            return 1;
        }
    }

    printf("family=%s keys=%llu cells/key=%.3f slope-bits=%u "
           "bits/key=%.2f trials=%u successes=%u p=%.4f "
           "mean-half-waves=%.2f max-half-waves=%u mean-pinned-cycles=%.3f\n",
           Arguments[2],
           (unsigned long long)NumberOfKeys,
           Build.CellsPerKey,
           Build.SlopeBits,
           8.0 * (double)Build.TableSizeInBytes / (double)NumberOfKeys,
           Trials,
           Successes,
           (double)Successes / (double)Trials,
           Successes ? (double)Waves / (double)Successes : 0.0,
           MaxWaves,
           Successes ? (double)Cycles / (double)Successes : 0.0);

    free(Template.Table);
    free(Keys);
    return 0;
}

int
main(
    _In_ int NumberOfArguments,
    _In_reads_(NumberOfArguments) char **Arguments
    )
{
    static const uint64_t Sizes[] = {
        1, 2, 3, 10, 100, 1000, 4000, 31000, 100000, 1000000
    };
    PH_ALGEBRAIC_FAMILY Family;
    uint32_t SizeIndex;
    uint32_t KeySizeInBytes;
    int Large = 0;
    int Ok = 1;

    if (NumberOfArguments > 1 && strcmp(Arguments[1], "--stats") == 0) {
        return RunStatistics(NumberOfArguments, Arguments);
    }

    if (NumberOfArguments > 1 && strcmp(Arguments[1], "--large") == 0) {
        Large = 1;
    }

    Ok &= CheckArithmetic();
    Ok &= CheckRejections();
    Ok &= CheckSizeBounds();

    for (Family = PhAlgebraicFamilyRot31;
         Family <= PhAlgebraicFamilyTwoEq64;
         Family++) {
        for (KeySizeInBytes = 4; KeySizeInBytes <= 8; KeySizeInBytes += 4) {
            if (Family == PhAlgebraicFamilyTwoEq64) {
                Ok &= BuildAndCheck(
                    Family,
                    Large ? 10000000 : 1000000,
                    KeySizeInBytes,
                    KeyPatternRandom,
                    PH_ALGEBRAIC_TWOEQ64_COMPACT_CELLS_PER_KEY
                );
            }

            if (Large) {
                Ok &= BuildAndCheck(Family,
                                    10000000,
                                    KeySizeInBytes,
                                    KeyPatternRandom,
                                    0.0);
                continue;
            }

            for (SizeIndex = 0;
                 SizeIndex < sizeof(Sizes) / sizeof(Sizes[0]);
                 SizeIndex++) {
                Ok &= BuildAndCheck(Family,
                                    Sizes[SizeIndex],
                                    KeySizeInBytes,
                                    KeyPatternRandom,
                                    0.0);
            }

            Ok &= BuildAndCheck(Family,
                                100000,
                                KeySizeInBytes,
                                KeyPatternSequential,
                                0.0);
            Ok &= BuildAndCheck(Family,
                                100000,
                                KeySizeInBytes,
                                KeyPatternStrided,
                                0.0);
        }
    }

    printf("%s\n", Ok ? "PASSED" : "FAILED");
    return Ok ? 0 : 1;
}

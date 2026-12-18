/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    GraphNeonCollisionTest.c

Abstract:

    This module verifies ARM64 NEON GraphHashKeys parity, shift and rotate
    boundary values, non-multiple-of-16 key-count tails, RawDog virtual-arena
    rollover, and exact self-loop collision prefix behavior across all six
    curated hash functions, all three CHM graph layouts, and both 16-bit and
    32-bit vertex pairs.

--*/

#include "stdafx.h"
#include <stdio.h>
#include <string.h>

#ifdef PH_HAS_ARM64_NEON

#define MAX_TEST_KEYS 80u
#define SENTINEL_BYTE 0x9Du

static GRAPH TestGraph;
static PERFECT_HASH_CONTEXT TestContext;
static PERFECT_HASH_TABLE TestTable;

typedef struct _ROTATE_PAIR {
    BYTE Rot1;
    BYTE Rot2;
} ROTATE_PAIR;

static
VOID
BuildCollisionFreeKeys(
    _Out_writes_(MaxKeys) PKEY Keys,
    _In_ ULONG MaxKeys
    )
{
    ULONG Index;
    ULONG Candidate;

    Candidate = 1u;
    for (Index = 0; Index < MaxKeys; Index++) {
        ULONG Mixed;

        Mixed = Candidate * 0x9E3779B9u;
        Mixed ^= (Mixed >> 15);
        Mixed *= 0x85EBCA6Bu;
        Mixed ^= (Mixed >> 13);
        Keys[Index] = Mixed | 1u;
        Candidate++;
    }
}

static
HRESULT
RunScalarReference(
    _In_ PGRAPH Graph,
    _In_ ULONG Count,
    _In_reads_(Count) PKEY Keys,
    _Out_writes_bytes_(BufferBytes) PVOID ScalarBuffer,
    _In_ SIZE_T BufferBytes
    )
{
    memset(ScalarBuffer, SENTINEL_BYTE, BufferBytes);
    Graph->VertexPairs = (PVERTEX_PAIR)ScalarBuffer;
    return IsUsingAssigned16(Graph)
        ? GraphHashKeys16(Graph, Count, Keys)
        : GraphHashKeys(Graph, Count, Keys);
}

static
BOOLEAN
VerifyRunnerParity(
    _In_ PGRAPH_HASH_KEYS Runner,
    _In_ PCSZ RunnerName,
    _In_ PGRAPH Graph,
    _In_ ULONG Count,
    _In_reads_(Count) PKEY Keys,
    _In_ HRESULT ExpectedResult,
    _In_reads_bytes_(BufferBytes) const VOID *ExpectedBuffer,
    _Out_writes_bytes_(BufferBytes) PVOID ActualBuffer,
    _In_ SIZE_T BufferBytes
    )
{
    HRESULT ActualResult;
    BOOLEAN ExpectUsedNeon;

    memset(ActualBuffer, SENTINEL_BYTE, BufferBytes);
    Graph->VertexPairs = (PVERTEX_PAIR)ActualBuffer;
    Graph->Flags.UsedNeonHashFunction = FALSE;
    ActualResult = Runner(Graph, Count, Keys);
    ExpectUsedNeon = (Count >= 4u);

    if (ActualResult != ExpectedResult) {
        fprintf(stderr,
                "%s result mismatch (hash=%u layout=%u/%u bits=%u seed3=0x%08x "
                "count=%u): expected 0x%08x, got 0x%08x\n",
                RunnerName,
                (unsigned)Graph->Context->Table->HashFunctionId,
                (unsigned)Graph->Context->Table->State.UsingBipartite,
                (unsigned)Graph->Context->Table->State.UsingFastRange,
                IsUsingAssigned16(Graph) ? 16u : 32u,
                (unsigned)Graph->Seed3,
                (unsigned)Count,
                (unsigned)ExpectedResult,
                (unsigned)ActualResult);
        return FALSE;
    }

    if ((Graph->Flags.UsedNeonHashFunction != FALSE) != ExpectUsedNeon) {
        fprintf(stderr,
                "%s UsedNeonHashFunction mismatch for count=%u: got %u\n",
                RunnerName,
                (unsigned)Count,
                (unsigned)Graph->Flags.UsedNeonHashFunction);
        return FALSE;
    }

    if (memcmp(ExpectedBuffer, ActualBuffer, BufferBytes) != 0) {
        ULONG ByteIndex;
        const BYTE *ExpBytes;
        const BYTE *ActBytes;

        ExpBytes = (const BYTE *)ExpectedBuffer;
        ActBytes = (const BYTE *)ActualBuffer;
        for (ByteIndex = 0; ByteIndex < (ULONG)BufferBytes; ByteIndex++) {
            if (ExpBytes[ByteIndex] != ActBytes[ByteIndex]) {
                break;
            }
        }
        fprintf(stderr,
                "%s buffer mismatch at byte %u (hash=%u layout=%u/%u bits=%u "
                "seed3=0x%08x mask=0x%08x count=%u): exp=0x%02x act=0x%02x\n",
                RunnerName,
                (unsigned)ByteIndex,
                (unsigned)Graph->Context->Table->HashFunctionId,
                (unsigned)Graph->Context->Table->State.UsingBipartite,
                (unsigned)Graph->Context->Table->State.UsingFastRange,
                IsUsingAssigned16(Graph) ? 16u : 32u,
                (unsigned)Graph->Seed3,
                (unsigned)Graph->Context->Table->HashMask,
                (unsigned)Count,
                (unsigned)ExpBytes[ByteIndex],
                (unsigned)ActBytes[ByteIndex]);
        return FALSE;
    }

    return TRUE;
}

static
BOOLEAN
RunLegacyNineKeyRegression(
    VOID
    )
{
    static const PERFECT_HASH_HASH_FUNCTION_ID Hashes[] = {
        PerfectHashHashMultiplyShiftRFunctionId,
        PerfectHashHashMultiplyShiftRXFunctionId,
        PerfectHashHashMulshrolate2RXFunctionId,
        PerfectHashHashMulshrolate4RXFunctionId,
        PerfectHashHashXorShiftMultiplyRXFunctionId,
        PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
    };
    KEY Keys[] = { 1, 3, 5, 7, 0x80002003u, 11, 13, 15, 0xF0014001u };
    VERTEX_PAIR Scalar[ARRAYSIZE(Keys)];
    VERTEX_PAIR Output[ARRAYSIZE(Keys)];
    VERTEX_PAIR Expected[ARRAYSIZE(Keys)];
    ULONG Count;
    ULONG HashIndex;
    ULONG Bits;
    ULONG Edge;
    KEY Saved;
    SIZE_T PairSize;
    HRESULT Result;

    Count = ARRAYSIZE(Keys);
    TestTable.State.UsingBipartite = FALSE;
    TestTable.State.UsingFastRange = FALSE;
    TestTable.HashModulus = 0;

    TestGraph.Seed1 = 0xE7DD8DA3u;
    TestGraph.Seed2 = 0xA1BE901Bu;
    TestGraph.Seed4 = 0xD445A349u;
    TestGraph.Seed5 = 0x85BC199Du;

    for (HashIndex = 0; HashIndex < ARRAYSIZE(Hashes); HashIndex++) {
        TestTable.HashFunctionId = Hashes[HashIndex];
        TestGraph.NumberOfSeeds =
            HashRoutineNumberOfSeeds[TestTable.HashFunctionId];

        for (Bits = 16; Bits <= 32; Bits += 16) {
            TestGraph.Flags.UsingAssigned16 = (Bits == 16);
            TestTable.HashMask = (Bits == 16 ? 0xFFFFu : 0x1FFFFu);
            TestGraph.Seed3 = (Bits == 16 ? 0x000D1F10u : 0x000D1F0Fu);
            PairSize = (Bits == 16
                ? sizeof(VERTEX16_PAIR)
                : sizeof(VERTEX_PAIR));

            Result = RunScalarReference(&TestGraph,
                                        Count,
                                        Keys,
                                        Scalar,
                                        sizeof(Scalar));
            if (Result != S_OK) {
                fprintf(stderr,
                        "Legacy scalar fixture failed for hash %u, %u bits\n",
                        (unsigned)TestTable.HashFunctionId,
                        (unsigned)Bits);
                return FALSE;
            }

            if (!VerifyRunnerParity(GraphHashKeys_NEON,
                                    "GraphHashKeys_NEON(legacy)",
                                    &TestGraph,
                                    Count,
                                    Keys,
                                    S_OK,
                                    Scalar,
                                    Output,
                                    sizeof(Output))) {
                return FALSE;
            }

            for (Edge = 0; Edge < Count; Edge++) {
                Saved = Keys[Edge];
                Keys[Edge] = 0;
                memset(Expected, SENTINEL_BYTE, sizeof(Expected));
                memcpy(Expected, Scalar, Edge * PairSize);
                if (!VerifyRunnerParity(
                        GraphHashKeys_NEON,
                        "GraphHashKeys_NEON(legacy-collision)",
                        &TestGraph,
                        Count,
                        Keys,
                        PH_E_GRAPH_VERTEX_COLLISION_FAILURE,
                        Expected,
                        Output,
                        sizeof(Output))) {
                    Keys[Edge] = Saved;
                    return FALSE;
                }
                Keys[Edge] = Saved;
            }
        }
    }

    return TRUE;
}

static
BOOLEAN
RunFullMatrixAndCollisionLanes(
    VOID
    )
{
    static const PERFECT_HASH_HASH_FUNCTION_ID Hashes[] = {
        PerfectHashHashMultiplyShiftRFunctionId,
        PerfectHashHashMultiplyShiftRXFunctionId,
        PerfectHashHashMulshrolate2RXFunctionId,
        PerfectHashHashMulshrolate4RXFunctionId,
        PerfectHashHashXorShiftMultiplyRXFunctionId,
        PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
    };
    static const BYTE Shifts[] = { 0, 1, 9, 15, 16, 17, 31 };
    static const ROTATE_PAIR Rotates[] = {
        { 0, 0 },
        { 0, 13 },
        { 13, 0 },
        { 1, 31 },
        { 31, 1 },
        { 13, 13 },
        { 16, 16 },
        { 17, 28 },
    };
    static const ULONG Counts[] = {
        0, 1, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65
    };
    static const BYTE CollisionShifts[] = { 15, 16, 17, 24 };
    KEY BaseKeys[MAX_TEST_KEYS];
    VERTEX_PAIR Scalar[MAX_TEST_KEYS];
    VERTEX_PAIR Actual[MAX_TEST_KEYS];
    VERTEX_PAIR Expected[MAX_TEST_KEYS];
    ULONG HashIndex;
    ULONG LayoutIndex;
    ULONG Bits;
    ULONG ShiftIndex;
    ULONG RotIndex;
    ULONG CountIndex;

    BuildCollisionFreeKeys(BaseKeys, MAX_TEST_KEYS);

    TestGraph.Seed1 = 0xE7DD8DA3u;
    TestGraph.Seed2 = 0xA1BE901Bu;
    TestGraph.Seed4 = 0xD445A349u;
    TestGraph.Seed5 = 0x85BC199Du;

    for (HashIndex = 0; HashIndex < ARRAYSIZE(Hashes); HashIndex++) {
        PERFECT_HASH_HASH_FUNCTION_ID HashId;

        HashId = Hashes[HashIndex];
        TestTable.HashFunctionId = HashId;
        TestGraph.NumberOfSeeds = HashRoutineNumberOfSeeds[HashId];

        for (LayoutIndex = 0; LayoutIndex < 3; LayoutIndex++) {
            TestTable.State.UsingBipartite = (LayoutIndex >= 1);
            TestTable.State.UsingFastRange = (LayoutIndex == 2);

            for (Bits = 16; Bits <= 32; Bits += 16) {
                TestGraph.Flags.UsingAssigned16 = (Bits == 16);

                if (LayoutIndex == 2) {
                    TestTable.HashMask = (Bits == 16 ? 32576u : 105008u);
                    TestTable.HashModulus = TestTable.HashMask;
                } else if (LayoutIndex == 1) {
                    TestTable.HashMask = (Bits == 16 ? 0x7FFFu : 0x1FFFFu);
                    TestTable.HashModulus = (Bits == 16 ? 0x8000u : 0x20000u);
                } else {
                    TestTable.HashMask = (Bits == 16 ? 0xFFFFu : 0x3FFFFu);
                    TestTable.HashModulus = 0;
                }

                for (ShiftIndex = 0;
                     ShiftIndex < ARRAYSIZE(Shifts);
                     ShiftIndex++) {

                    for (RotIndex = 0;
                         RotIndex < ARRAYSIZE(Rotates);
                         RotIndex++) {
                        ULONG_BYTES Seed3;
                        HRESULT ScalarResult;

                        Seed3.AsULong = 0;
                        Seed3.Byte1 = Shifts[ShiftIndex];
                        if (HashId == PerfectHashHashMultiplyShiftRFunctionId) {
                            if (LayoutIndex == 2) {
                                Seed3.Byte1 = Rotates[RotIndex].Rot1;
                                Seed3.Byte2 = Rotates[RotIndex].Rot2;
                            } else {
                                Seed3.Byte2 = Rotates[RotIndex].Rot2;
                            }
                        } else {
                            Seed3.Byte2 = Rotates[RotIndex].Rot1;
                            Seed3.Byte3 = Rotates[RotIndex].Rot2;
                        }
                        TestGraph.Seed3 = Seed3.AsULong;

                        //
                        // Exercise sub-0xFFFF masks on MultiplyShiftR Classic16
                        // as well as full 0xFFFF masks.
                        //

                        if (LayoutIndex == 0 &&
                            Bits == 16 &&
                            HashId == PerfectHashHashMultiplyShiftRFunctionId) {
                            TestTable.HashMask = ((RotIndex & 1u) != 0u)
                                ? 0x7FFFu
                                : 0xFFFFu;
                        }

                        for (CountIndex = 0;
                             CountIndex < ARRAYSIZE(Counts);
                             CountIndex++) {
                            ULONG Count;

                            Count = Counts[CountIndex];
                            ScalarResult = RunScalarReference(&TestGraph,
                                                              Count,
                                                              BaseKeys,
                                                              Scalar,
                                                              sizeof(Scalar));

                            if (!VerifyRunnerParity(GraphHashKeysNeonAot,
                                                    "GraphHashKeysNeonAot",
                                                    &TestGraph,
                                                    Count,
                                                    BaseKeys,
                                                    ScalarResult,
                                                    Scalar,
                                                    Actual,
                                                    sizeof(Actual))) {
                                return FALSE;
                            }

                            if (!VerifyRunnerParity(GraphHashKeysNeonRawDog,
                                                    "GraphHashKeysNeonRawDog",
                                                    &TestGraph,
                                                    Count,
                                                    BaseKeys,
                                                    ScalarResult,
                                                    Scalar,
                                                    Actual,
                                                    sizeof(Actual))) {
                                return FALSE;
                            }

                            if (!VerifyRunnerParity(GraphHashKeys_NEON,
                                                    "GraphHashKeys_NEON#1",
                                                    &TestGraph,
                                                    Count,
                                                    BaseKeys,
                                                    ScalarResult,
                                                    Scalar,
                                                    Actual,
                                                    sizeof(Actual))) {
                                return FALSE;
                            }

                            if (!VerifyRunnerParity(GraphHashKeys_NEON,
                                                    "GraphHashKeys_NEON#2",
                                                    &TestGraph,
                                                    Count,
                                                    BaseKeys,
                                                    ScalarResult,
                                                    Scalar,
                                                    Actual,
                                                    sizeof(Actual))) {
                                return FALSE;
                            }
                        }
                    }
                }
            }
        }

        //
        // Forced self-loop collision tests across all 16 lanes of block 0
        // (0..15), all 16 lanes of block 1 (16..31), the 4-key NEON cleanup
        // block (32..35), and the scalar tail (36..38).
        //

        TestTable.State.UsingBipartite = FALSE;
        TestTable.State.UsingFastRange = FALSE;
        TestTable.HashModulus = 0;

        for (Bits = 16; Bits <= 32; Bits += 16) {
            SIZE_T PairSize;

            TestGraph.Flags.UsingAssigned16 = (Bits == 16);
            TestTable.HashMask = (Bits == 16 ? 0xFFFFu : 0x3FFFFu);
            PairSize = (Bits == 16
                ? sizeof(VERTEX16_PAIR)
                : sizeof(VERTEX_PAIR));

            for (ShiftIndex = 0;
                 ShiftIndex < ARRAYSIZE(CollisionShifts);
                 ShiftIndex++) {
                ULONG_BYTES Seed3;
                KEY WorkingKeys[39];
                ULONG FillIndex;
                ULONG Candidate;
                ULONG TargetLane;
                HRESULT ScalarResult;

                Seed3.AsULong = 0;
                Seed3.Byte1 = CollisionShifts[ShiftIndex];
                Seed3.Byte2 = (HashId ==
                               PerfectHashHashMultiplyShiftRFunctionId)
                    ? CollisionShifts[ShiftIndex]
                    : 13u;
                Seed3.Byte3 = 28u;
                TestGraph.Seed3 = Seed3.AsULong;

                //
                // Construct 39 guaranteed collision-free keys for this exact
                // (HashId, Bits, Seed3) configuration first.
                //

                Candidate = 1u;
                FillIndex = 0;
                while (FillIndex < ARRAYSIZE(WorkingKeys)) {
                    KEY TrialKey;
                    VERTEX_PAIR TrialOut;

                    TrialKey = ((Candidate * 0x9E3779B9u) ^
                                (Candidate * 0x7FEB352Du)) | 1u;
                    Candidate++;
                    TestGraph.VertexPairs = &TrialOut;
                    ScalarResult = (Bits == 16
                        ? GraphHashKeys16
                        : GraphHashKeys)(&TestGraph, 1u, &TrialKey);
                    if (ScalarResult == S_OK) {
                        WorkingKeys[FillIndex++] = TrialKey;
                    }
                }

                ScalarResult = RunScalarReference(&TestGraph,
                                                  ARRAYSIZE(WorkingKeys),
                                                  WorkingKeys,
                                                  Scalar,
                                                  sizeof(Scalar));
                if (ScalarResult != S_OK) {
                    fprintf(stderr,
                            "Unexpected collision in baseline 39-key set\n");
                    return FALSE;
                }

                for (TargetLane = 0;
                     TargetLane < ARRAYSIZE(WorkingKeys);
                     TargetLane++) {
                    KEY SavedKey;

                    SavedKey = WorkingKeys[TargetLane];
                    WorkingKeys[TargetLane] = 0u;

                    memset(Expected, SENTINEL_BYTE, sizeof(Expected));
                    memcpy(Expected, Scalar, TargetLane * PairSize);

                    if (!VerifyRunnerParity(
                            GraphHashKeysNeonAot,
                            "GraphHashKeysNeonAot(collision-lane)",
                            &TestGraph,
                            ARRAYSIZE(WorkingKeys),
                            WorkingKeys,
                            PH_E_GRAPH_VERTEX_COLLISION_FAILURE,
                            Expected,
                            Actual,
                            sizeof(Actual))) {
                        WorkingKeys[TargetLane] = SavedKey;
                        return FALSE;
                    }

                    if (!VerifyRunnerParity(
                            GraphHashKeysNeonRawDog,
                            "GraphHashKeysNeonRawDog(collision-lane)",
                            &TestGraph,
                            ARRAYSIZE(WorkingKeys),
                            WorkingKeys,
                            PH_E_GRAPH_VERTEX_COLLISION_FAILURE,
                            Expected,
                            Actual,
                            sizeof(Actual))) {
                        WorkingKeys[TargetLane] = SavedKey;
                        return FALSE;
                    }

                    if (!VerifyRunnerParity(
                            GraphHashKeys_NEON,
                            "GraphHashKeys_NEON(collision-lane)",
                            &TestGraph,
                            ARRAYSIZE(WorkingKeys),
                            WorkingKeys,
                            PH_E_GRAPH_VERTEX_COLLISION_FAILURE,
                            Expected,
                            Actual,
                            sizeof(Actual))) {
                        WorkingKeys[TargetLane] = SavedKey;
                        return FALSE;
                    }

                    WorkingKeys[TargetLane] = SavedKey;
                }
            }
        }
    }

    return TRUE;
}

#endif // PH_HAS_ARM64_NEON

int
main(
    void
    )
{
#ifdef PH_HAS_ARM64_NEON
    if (!GraphHasNeon()) {
        return 77;
    }

    TestGraph.Context = &TestContext;
    TestContext.Table = &TestTable;
    QueryPerformanceFrequency(&TestContext.Frequency);

    if (!RunLegacyNineKeyRegression()) {
        return 1;
    }

    if (!RunFullMatrixAndCollisionLanes()) {
        return 1;
    }

    return 0;
#else
    return 77;
#endif
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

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

#ifdef PH_HAS_RAWDOG_JIT
#ifndef PH_WINDOWS
#include <errno.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static BOOLEAN ExecuteDenied;

//
// Detect execution policy separately from the emitter.  Only a permission
// error allows the forced runner to fail.  Always verify AOT and Auto.
//

static
BOOLEAN
ProbeExecutePolicy(
    VOID
    )
{
    PVOID Page;

#ifdef PH_WINDOWS
    DWORD Previous;
    DWORD Error;

    Page = VirtualAlloc(NULL, PAGE_SIZE, MEM_RESERVE | MEM_COMMIT,
                        PAGE_READWRITE);
    if (!Page) {
        return FALSE;
    }
    if (!VirtualProtect(Page, PAGE_SIZE, PAGE_EXECUTE_READ, &Previous)) {
        Error = GetLastError();
        ExecuteDenied = (Error == ERROR_ACCESS_DENIED);
#ifdef ERROR_DYNAMIC_CODE_BLOCKED
        if (Error == ERROR_DYNAMIC_CODE_BLOCKED) {
            ExecuteDenied = TRUE;
        }
#endif
        if (!ExecuteDenied) {
            VirtualFree(Page, 0, MEM_RELEASE);
            return FALSE;
        }
    }
    return (VirtualFree(Page, 0, MEM_RELEASE) != 0);
#else
    long Bytes;

    Bytes = sysconf(_SC_PAGESIZE);
    if (Bytes <= 0) {
        return FALSE;
    }
    Page = mmap(NULL, (SIZE_T)Bytes, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (Page == MAP_FAILED) {
        return FALSE;
    }
    if (mprotect(Page, (SIZE_T)Bytes, PROT_READ | PROT_EXEC) != 0) {
        ExecuteDenied = (errno == EACCES || errno == EPERM);
        if (!ExecuteDenied) {
            munmap(Page, (SIZE_T)Bytes);
            return FALSE;
        }
    }
    return (munmap(Page, (SIZE_T)Bytes) == 0);
#endif
}
#endif

#ifdef PH_TEST_NEON_MPROTECT
static BOOLEAN FailNextAllocation;
static BOOLEAN DenyExecute;
static ULONG ExecuteRequests;
static ULONG ReleaseFailures;
static ULONG Releases;
static ULONG_PTR LastPage;
static SIZE_T PageBytes;

extern
PVOID
RealCalloc(
    _In_ SIZE_T Count,
    _In_ SIZE_T Size
    ) __asm__("__real_calloc");

PVOID
TestCalloc(
    _In_ SIZE_T Count,
    _In_ SIZE_T Size
    ) __asm__("__wrap_calloc");

PVOID
TestCalloc(
    _In_ SIZE_T Count,
    _In_ SIZE_T Size
    )
{
    if (FailNextAllocation) {
        FailNextAllocation = FALSE;
        errno = ENOMEM;
        return NULL;
    }
    return RealCalloc(Count, Size);
}

extern
int
RealProtect(
    _In_ PVOID Address,
    _In_ SIZE_T Length,
    _In_ int Protection
    ) __asm__("__real_mprotect");

extern
int
TestProtect(
    _In_ PVOID Address,
    _In_ SIZE_T Length,
    _In_ int Protection
    ) __asm__("__wrap_mprotect");

int
TestProtect(
    _In_ PVOID Address,
    _In_ SIZE_T Length,
    _In_ int Protection
    )
{
    if ((Protection & PROT_EXEC) != 0) {
        ExecuteRequests++;
        LastPage = (ULONG_PTR)Address;
        PageBytes = Length;
        if (DenyExecute) {
            errno = EACCES;
            return -1;
        }
    }
    return RealProtect(Address, Length, Protection);
}

extern
int
RealUnmap(
    _In_opt_ PVOID Address,
    _In_ SIZE_T Length
    ) __asm__("__real_munmap");

extern
int
TestUnmap(
    _In_opt_ PVOID Address,
    _In_ SIZE_T Length
    ) __asm__("__wrap_munmap");

int
TestUnmap(
    _In_opt_ PVOID Address,
    _In_ SIZE_T Length
    )
{
    int Result;

    if (ReleaseFailures != 0) {
        ReleaseFailures--;
        errno = ENOMEM;
        return -1;
    }
    Result = RealUnmap(Address, Length);
    if (Result == 0) {
        Releases++;
    }
    return Result;
}
#endif

#define MAX_TEST_KEYS 80u
#define SENTINEL_BYTE 0x9Du

static PH_NEON_STORE_MODE TestStoreMode;
static GRAPH TestGraph;
static PERFECT_HASH_CONTEXT TestContext;
static PERFECT_HASH_TABLE TestTable;

typedef struct _ROTATE_PAIR {
    BYTE Rot1;
    BYTE Rot2;
} ROTATE_PAIR;

static
VOID
BuildTestKeys(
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
    PPERFECT_HASH_TABLE Table;
    ULONG Shift;
    ULONG Edge;

    Table = Graph->Context->Table;
    Shift = Graph->Seed3Bytes.Byte1 & 31u;
    memset(ScalarBuffer, SENTINEL_BYTE, BufferBytes);
    Graph->VertexPairs = (PVERTEX_PAIR)ScalarBuffer;

    //
    // The solver clamps bipartite RX shifts to keep the halves disjoint.
    // For deliberately smaller shifts, test raw pair arithmetic including
    // wraparound.  The solver's self-loop check assumes valid seeds.
    //

    if (Table->State.UsingBipartite && !Table->State.UsingFastRange &&
        Table->HashFunctionId != PerfectHashHashMultiplyShiftRFunctionId &&
        (0xFFFFFFFFu >> Shift) > Table->HashMask) {
        for (Edge = 0; Edge < Count; Edge++) {
            if (IsUsingAssigned16(Graph)) {
                Graph->Vertex16Pairs[Edge].AsULong =
                    PhChm01HashPair16(Table, Keys[Edge], &Graph->FirstSeed,
                                      (USHORT)Table->HashMask);
            } else {
                Graph->VertexPairs[Edge].AsULongLong =
                    PhChm01HashPair32(Table, Keys[Edge], &Graph->FirstSeed,
                                      Table->HashMask);
            }
        }
        return S_OK;
    }

    return IsUsingAssigned16(Graph)
        ? GraphHashKeys16(Graph, Count, Keys)
        : GraphHashKeys(Graph, Count, Keys);
}

#ifdef PH_HAS_RAWDOG_JIT
static
BOOLEAN
VerifyDeniedEmission(
    _In_ PGRAPH Graph,
    _In_ HRESULT Result,
    _In_reads_bytes_(Bytes) const VOID *Buffer,
    _In_ SIZE_T Bytes
    )
{
    SIZE_T Index;

    if (Result != PH_E_SYSTEM_CALL_FAILED ||
        Graph->Flags.UsedNeonHashFunction ||
        Graph->Flags.UsedNeonRawDogKernel) {
        fprintf(stderr, "Incorrect forced emission status\n");
        return FALSE;
    }
    for (Index = 0; Index < Bytes; Index++) {
        if (((const BYTE *)Buffer)[Index] != SENTINEL_BYTE) {
            fprintf(stderr, "Failed emission wrote output\n");
            return FALSE;
        }
    }
    return TRUE;
}
#endif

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
    if (TestStoreMode == PhNeonStoreAuto) {
        ActualResult = Runner(Graph, Count, Keys);
    } else {
        PH_NEON_EXEC_MODE Mode;

        if (Runner == GraphHashKeysNeonRawDog) {
            Mode = PhNeonExecForceRawDog;
        } else if (Runner == GraphHashKeysNeonAot) {
            Mode = PhNeonExecForceAot;
        } else {
            Mode = PhNeonExecAuto;
        }
        ActualResult = GraphHashKeysNeonWithMode(Graph, Count, Keys,
                                                 Mode, TestStoreMode);
    }

#ifdef PH_HAS_RAWDOG_JIT
    if (ExecuteDenied && Runner == GraphHashKeysNeonRawDog && Count >= 16u) {
        return VerifyDeniedEmission(Graph, ActualResult,
                                    ActualBuffer, BufferBytes);
    }
#endif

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

    ExpectUsedNeon = (Count >= 4u);

    if ((Runner == GraphHashKeysNeonAot || Count < 16u) &&
        Graph->Flags.UsedNeonRawDogKernel) {
        fprintf(stderr, "Unexpected generated kernel dispatch\n");
        return FALSE;
    }

#ifdef PH_HAS_RAWDOG_JIT
    if (Runner == GraphHashKeysNeonRawDog && Count >= 16u) {
        if (!Graph->Flags.UsedNeonRawDogKernel) {
            fprintf(stderr, "Forced runner did not call a kernel\n");
            return FALSE;
        }
    }
#endif

    if ((Graph->Flags.UsedNeonHashFunction != FALSE) != ExpectUsedNeon) {
        fprintf(stderr,
                "%s UsedNeonHashFunction mismatch for count=%u: got %u\n",
                RunnerName,
                (unsigned)Count,
                (unsigned)Graph->Flags.UsedNeonHashFunction);
        return FALSE;
    }

    if (memcmp(ExpectedBuffer, ActualBuffer, BufferBytes) != 0) {
        SIZE_T ByteIndex;
        const BYTE *ExpBytes;
        const BYTE *ActBytes;

        ExpBytes = (const BYTE *)ExpectedBuffer;
        ActBytes = (const BYTE *)ActualBuffer;
        for (ByteIndex = 0; ByteIndex < BufferBytes; ByteIndex++) {
            if (ExpBytes[ByteIndex] != ActBytes[ByteIndex]) {
                break;
            }
        }
        if (ByteIndex == BufferBytes) {
            return FALSE;
        }
        fprintf(stderr,
                "%s buffer mismatch at byte %zu (hash=%u layout=%u/%u bits=%u "
                "seed3=0x%08x mask=0x%08x count=%u): exp=0x%02x act=0x%02x\n",
                RunnerName,
                ByteIndex,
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
            TestTable.Bank1Elements = TestTable.HashMask + 1u;
            TestGraph.Seed3 = (Bits == 16 ? 0x000D1F10u : 0x000D1F0Fu);
            if (TestTable.HashFunctionId ==
                PerfectHashHashMultiplyShiftRFunctionId) {
                TestGraph.Seed3Bytes.Byte2 = TestGraph.Seed3Bytes.Byte1;
            }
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

            if (Bits == 32 &&
                (Scalar[0].Vertex1 <= 0xFFFFu ||
                 Scalar[0].Vertex2 <= 0xFFFFu)) {
                fprintf(stderr, "Expected two 17-bit vertices at edge 0\n");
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

#ifdef PH_TEST_NEON_MPROTECT
static
VOID
InitializeArenaGraph(
    _Inout_ PGRAPH Graph,
    _In_ BOOLEAN Assigned16
    )
{
    Graph->Context = &TestContext;
    Graph->Flags.UsingAssigned16 = Assigned16;
    TestTable.State.UsingBipartite = TRUE;
    TestTable.State.UsingFastRange = TRUE;
    TestTable.Bank2Elements = Assigned16 ? 32576u : 137648u;
    TestTable.Bank1Elements = TestTable.Bank2Elements;
    TestTable.HashFunctionId = PerfectHashHashMulshrolate4RXFunctionId;
    Graph->NumberOfSeeds =
        HashRoutineNumberOfSeeds[TestTable.HashFunctionId];
    Graph->Seed1 = 0xE7DD8DA3u;
    Graph->Seed2 = 0xA1BE901Bu;
    Graph->Seed3 = 0;
    Graph->Seed4 = 0xD445A349u;
    Graph->Seed5 = 0x85BC199Du;
}

static
VOID
SetArenaRotations(
    _In_ ULONG Index
    )
{
    TestGraph.Seed3Bytes.Byte2 = (BYTE)(Index & 31u);
    TestGraph.Seed3Bytes.Byte3 = (BYTE)(Index >> 5);
}

//
// Check the adaptive path without priming it via the forced emitter.  Count
// actual executable-page requests to distinguish cache hits from fallback.
//

static
BOOLEAN
RunArenaTest(
    _In_ BOOLEAN FailRelease
    )
{
    static KEY LargeKeys[131072];
    static VERTEX_PAIR LargeScalar[ARRAYSIZE(LargeKeys)];
    static VERTEX_PAIR LargeActual[ARRAYSIZE(LargeKeys)];
    KEY Keys[32];
    VERTEX_PAIR Scalar[ARRAYSIZE(Keys)];
    VERTEX_PAIR Actual[ARRAYSIZE(Keys)];
    ULONG Index;
    ULONG Pass;
    ULONG_PTR FirstPage;

    BuildTestKeys(Keys, ARRAYSIZE(Keys));
    InitializeArenaGraph(&TestGraph, FALSE);

    //
    // Fail the first cache allocation.  Static hashing must still succeed
    // without requesting executable memory.  The next large-table call
    // must allocate a fresh cache and emit immediately.
    //

    BuildTestKeys(LargeKeys, ARRAYSIZE(LargeKeys));
    TestGraph.Seed3 = 0x001F0D10u;
    ExecuteRequests = 0;
    if (RunScalarReference(&TestGraph,
                           ARRAYSIZE(LargeKeys),
                           LargeKeys,
                           LargeScalar,
                           sizeof(LargeScalar)) != S_OK) {
        return FALSE;
    }
    for (Pass = 0; Pass < 2u; Pass++) {
        FailNextAllocation = (Pass == 0u);
        errno = EDOM;
        if (!VerifyRunnerParity(GraphHashKeys_NEON,
                                "GraphHashKeys_NEON(large)",
                                &TestGraph,
                                ARRAYSIZE(LargeKeys),
                                LargeKeys,
                                S_OK,
                                LargeScalar,
                                LargeActual,
                                sizeof(LargeActual)) ||
            FailNextAllocation ||
            (Pass == 0u && errno != EDOM) ||
            (TestGraph.NeonCache != NULL) != (Pass != 0u) ||
            ExecuteRequests != Pass ||
            TestGraph.Flags.UsedNeonRawDogKernel != (Pass != 0u)) {
            fprintf(stderr, "Large-table first-use failure at pass %u\n",
                    (unsigned)Pass);
            return FALSE;
        }
    }
    GraphReleaseNeonCache(&TestGraph);

    //
    // Populate all 64 slots, roll over once, then reject the next kernel.
    // Each new signature should use AOT, emit once and reuse the kernel
    // with different runtime seeds.  After denial, stay on AOT.
    //

    InitializeArenaGraph(&TestGraph, TRUE);
    ExecuteRequests = 0;
    FirstPage = 0;
    for (Index = 0; Index < 67u; Index++) {
        SetArenaRotations(Index);
        DenyExecute = (Index >= 65u);
        if (Index == 65u) {
            //
            // Optionally fail both the immediate discard and the first
            // rundown attempt.  The retry must release the same arena.
            //

            Releases = 0;
            ReleaseFailures = FailRelease ? 2u : 0u;
        }
        for (Pass = 0; Pass < 3u; Pass++) {
            ULONG ExpectedRequests;

            TestGraph.Seed1 += 2u;
            if (RunScalarReference(&TestGraph,
                                   ARRAYSIZE(Keys),
                                   Keys,
                                   Scalar,
                                   sizeof(Scalar)) != S_OK) {
                return FALSE;
            }
            if (Index == 65u && Pass == 1u) {
                errno = EDOM;
            }
            if (!VerifyRunnerParity(GraphHashKeys_NEON,
                                    "GraphHashKeys_NEON(arena)",
                                    &TestGraph,
                                    ARRAYSIZE(Keys),
                                    Keys,
                                    S_OK,
                                    Scalar,
                                    Actual,
                                    sizeof(Actual))) {
                return FALSE;
            }
            if (Index == 65u && Pass == 1u && errno != EDOM) {
                fprintf(stderr, "Failed emission changed errno\n");
                return FALSE;
            }
            if (TestGraph.Flags.UsedNeonRawDogKernel !=
                (Index < 65u && Pass != 0u)) {
                fprintf(stderr, "Unexpected dispatch at %u/%u\n",
                        (unsigned)Index, (unsigned)Pass);
                return FALSE;
            }
            ExpectedRequests = Index + (Pass != 0u);
            if (ExpectedRequests > 66u) {
                ExpectedRequests = 66u;
            }
            if (ExecuteRequests != ExpectedRequests) {
                fprintf(stderr, "Unexpected RX count at %u/%u: %u vs %u\n",
                        (unsigned)Index, (unsigned)Pass,
                        (unsigned)ExecuteRequests, (unsigned)ExpectedRequests);
                return FALSE;
            }
        }
        if (Index == 0u) {
            FirstPage = LastPage;
        } else if (Index < 64u && LastPage != FirstPage + Index * PageBytes) {
            fprintf(stderr, "Nonconsecutive NEON arena slot\n");
            return FALSE;
        } else if (Index == 64u && LastPage >= FirstPage &&
                   LastPage < FirstPage + 64u * PageBytes) {
            fprintf(stderr, "NEON arena reused on rollover\n");
            return FALSE;
        }
    }
    DenyExecute = FALSE;

    //
    // A successful discard must invalidate the cached slot.  With a
    // failed discard the old page is still mapped, so check a miss.
    //

    SetArenaRotations(FailRelease ? 66u : 64u);
    memset(Actual, SENTINEL_BYTE, sizeof(Actual));
    if (!VerifyDeniedEmission(
            &TestGraph,
            GraphHashKeysNeonRawDog(&TestGraph, ARRAYSIZE(Keys), Keys),
            Actual,
            sizeof(Actual)) ||
        ExecuteRequests != 66u ||
        Releases != (FailRelease ? 0u : 1u) ||
        ReleaseFailures != (FailRelease ? 1u : 0u)) {
        return FALSE;
    }
    GraphReleaseNeonCache(&TestGraph);
    return (TestGraph.NeonCache == NULL &&
            Releases == 1u &&
            ReleaseFailures == 0u);
}

//
// Start with two graphs on the same worker.  After releasing the second,
// force rollover of the first and fail retirement of one or both arenas.
// A cached hit must still work and rundown must release every mapping.
//

static
BOOLEAN
RunRetirementTest(
    _In_ ULONG Failures
    )
{
    static GRAPH Other = { .Lock = SRWLOCK_INIT };
    KEY Keys[32];
    VERTEX_PAIR Actual[ARRAYSIZE(Keys)];
    ULONG Index;
    HRESULT Result;
    BOOLEAN Success;

    BuildTestKeys(Keys, ARRAYSIZE(Keys));
    ExecuteRequests = 0;
    Releases = 0;
    Success = FALSE;
    InitializeArenaGraph(&TestGraph, TRUE);
    AcquireSRWLockExclusive(&Other.Lock);
    InitializeArenaGraph(&Other, TRUE);
    TestGraph.VertexPairs = Actual;
    Other.VertexPairs = Actual;
    if (GraphHashKeysNeonRawDog(&TestGraph, 32u, Keys) != S_OK ||
        GraphHashKeysNeonRawDog(&Other, 32u, Keys) != S_OK ||
        ExecuteRequests != 2u) {
        goto End;
    }
    GraphReleaseNeonCache(&Other);
    for (Index = 0; Index < 64u; Index++) {
        SetArenaRotations(Index);
        if (GraphHashKeysNeonRawDog(&TestGraph, 32u, Keys) != S_OK) {
            goto End;
        }
    }
    if (ExecuteRequests != 65u || Releases != 1u) {
        goto End;
    }

    ReleaseFailures = Failures;
    SetArenaRotations(64u);
    memset(Actual, SENTINEL_BYTE, sizeof(Actual));
    Result = GraphHashKeysNeonRawDog(&TestGraph, 32u, Keys);
    if (!VerifyDeniedEmission(&TestGraph, Result, Actual, sizeof(Actual)) ||
        ReleaseFailures != 0u) {
        goto End;
    }
    SetArenaRotations(0u);
    Success = (GraphHashKeysNeonRawDog(&TestGraph, 32u, Keys) == S_OK &&
               ExecuteRequests == 65u);

End:
    ReleaseFailures = 0;
    GraphReleaseNeonCache(&Other);
    ReleaseSRWLockExclusive(&Other.Lock);

    //
    // Exhaust both release attempts for each remaining arena.  Even
    // after the graph is gone, a subsequent rundown must recover them.
    //

    if (Success) {
        ReleaseFailures = Failures * 2u;
    }
    GraphReleaseNeonCache(&TestGraph);
    if (!Success || TestGraph.NeonCache != NULL ||
        ReleaseFailures != 0u || Releases != 3u - Failures) {
        return FALSE;
    }
    GraphReleaseNeonCache(&Other);
    return (Releases == 3u);
}
#endif

//
// With odd keys the unmasked products differ only in the high bit.  A
// reduced mask removes precisely that bit after either shift, producing a
// self-loop in lane zero.  Neither high-half packing shortcut is valid.
//

static
BOOLEAN
RunMaskedCollisions(
    VOID
    )
{
    KEY Keys[32];
    VERTEX_PAIR Scalar[ARRAYSIZE(Keys)];
    VERTEX_PAIR Actual[ARRAYSIZE(Keys)];
    BYTE Shift;
    HRESULT Result;

    BuildTestKeys(Keys, ARRAYSIZE(Keys));
    TestGraph.Flags.UsingAssigned16 = TRUE;
    TestTable.State.UsingBipartite = FALSE;
    TestTable.State.UsingFastRange = FALSE;
    TestTable.HashFunctionId = PerfectHashHashMultiplyShiftRFunctionId;
    TestGraph.NumberOfSeeds =
        HashRoutineNumberOfSeeds[TestTable.HashFunctionId];
    TestGraph.Seed1 = 0x80000001u;
    TestGraph.Seed2 = 1u;
    TestGraph.Seed3 = 0;

    for (Shift = 16u; Shift <= 17u; Shift++) {
        TestGraph.Seed3Bytes.Byte1 = Shift;
        TestGraph.Seed3Bytes.Byte2 = Shift;
        TestTable.HashMask = (Shift == 16u) ? 0x7FFFu : 0x3FFFu;
        TestTable.Bank1Elements = TestTable.HashMask + 1u;
        Result = RunScalarReference(&TestGraph, ARRAYSIZE(Keys), Keys,
                                    Scalar, sizeof(Scalar));
        if (Result != PH_E_GRAPH_VERTEX_COLLISION_FAILURE ||
            !VerifyRunnerParity(GraphHashKeysNeonAot, "Masked AOT",
                                &TestGraph, ARRAYSIZE(Keys), Keys, Result,
                                Scalar, Actual, sizeof(Actual)) ||
            !VerifyRunnerParity(GraphHashKeys_NEON, "Masked Auto",
                                &TestGraph, ARRAYSIZE(Keys), Keys, Result,
                                Scalar, Actual, sizeof(Actual))) {
            return FALSE;
        }
#ifdef PH_HAS_RAWDOG_JIT
        if (!VerifyRunnerParity(GraphHashKeysNeonRawDog, "Masked RawDog",
                                &TestGraph, ARRAYSIZE(Keys), Keys, Result,
                                Scalar, Actual, sizeof(Actual))) {
            return FALSE;
        }
#endif
    }
    return TRUE;
}

//
// Straddle the signed boundary and exercise both the centered multiply
// and its fallbacks.  Vary seed parity between calls on the same graph.
//

static
BOOLEAN
RunMsrxFastRangeBoundaries(
    VOID
    )
{
    KEY Keys[] = {
        0u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu,
        1u, 2u, 0x80000001u, 0xFFFFFFFEu,
        0x55555555u, 0xAAAAAAAAu, 0x40000000u, 0xC0000000u,
        3u, 4u, 5u, 6u, 7u, 8u, 9u
    };
    static const ULONG Ranges[] = { 2u, 79648u, 79649u, 0x7FFFFFFEu };
    VERTEX_PAIR Scalar[ARRAYSIZE(Keys)];
    VERTEX_PAIR Actual[ARRAYSIZE(Keys)];
    ULONG Index;
    ULONG Parity;
    HRESULT Result;

    TestGraph.Flags.UsingAssigned16 = FALSE;
    TestTable.State.UsingBipartite = TRUE;
    TestTable.State.UsingFastRange = TRUE;
    TestTable.HashFunctionId = PerfectHashHashMultiplyShiftRXFunctionId;
    TestGraph.NumberOfSeeds =
        HashRoutineNumberOfSeeds[TestTable.HashFunctionId];
    TestGraph.Seed3 = 0;

    for (Index = 0; Index < ARRAYSIZE(Ranges); Index++) {
        TestTable.Bank2Elements = Ranges[Index];
        TestTable.Bank1Elements = Ranges[Index];
        for (Parity = 0; Parity < 4; Parity++) {
            TestGraph.Seed1 = 1u + (Parity & 1u);
            TestGraph.Seed2 = 0xFFFFFFFFu - (Parity >> 1);
            Result = RunScalarReference(&TestGraph, ARRAYSIZE(Keys), Keys,
                                        Scalar, sizeof(Scalar));
            if (Result != S_OK ||
                !VerifyRunnerParity(GraphHashKeysNeonAot, "FastRange AOT",
                                    &TestGraph, ARRAYSIZE(Keys), Keys, Result,
                                    Scalar, Actual, sizeof(Actual)) ||
                !VerifyRunnerParity(GraphHashKeys_NEON, "FastRange Auto",
                                    &TestGraph, ARRAYSIZE(Keys), Keys, Result,
                                    Scalar, Actual, sizeof(Actual))) {
                return FALSE;
            }
        }
    }
    return TRUE;
}

static
BOOLEAN
RunFullMatrixAndCollisionLanes(
    _In_ PH_NEON_STORE_MODE StoreMode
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
    static const ROTATE_PAIR Rotates[] = {
        { 0, 0 },
        { 0, 13 },
        { 13, 0 },
        { 1, 31 },
        { 31, 1 },
        { 13, 13 },
        { 15, 17 },
        { 32, 255 },
        { 16, 16 },
        { 17, 28 },
    };
    static const ULONG Counts[] = {
        0, 1, 2, 3, 4, 7, 15, 16, 17, 18, 24, 26, 31, 32, 33, 63, 64, 65
    };
    static const BYTE CollisionShifts[] = { 15, 16, 17, 24 };
    KEY BaseKeys[MAX_TEST_KEYS];
    VERTEX_PAIR Scalar[MAX_TEST_KEYS];
    VERTEX_PAIR Actual[MAX_TEST_KEYS];
    VERTEX_PAIR Expected[MAX_TEST_KEYS];
    ULONG HashIndex;
    ULONG LayoutIndex;
    ULONG FirstWidth;
    ULONG Bits;
    ULONG ShiftIndex;
    ULONG RotIndex;
    ULONG CountIndex;

    TestStoreMode = StoreMode;
    FirstWidth = (StoreMode == PhNeonStoreAuto) ? 16u : 32u;
    BuildTestKeys(BaseKeys, MAX_TEST_KEYS);

    TestGraph.Seed1 = 0xE7DD8DA3u;
    TestGraph.Seed2 = 0xA1BE901Bu;
    TestGraph.Seed4 = 0xD445A349u;
    TestGraph.Seed5 = 0x85BC199Du;

    for (HashIndex = 0; HashIndex < ARRAYSIZE(Hashes); HashIndex++) {
        PERFECT_HASH_HASH_FUNCTION_ID HashId;

        HashId = Hashes[HashIndex];
        TestTable.HashFunctionId = HashId;
        TestGraph.NumberOfSeeds = HashRoutineNumberOfSeeds[HashId];

        for (LayoutIndex = 0; LayoutIndex < 4; LayoutIndex++) {
            TestTable.State.UsingBipartite = (LayoutIndex >= 1);
            TestTable.State.UsingFastRange = (LayoutIndex >= 2);

            for (Bits = FirstWidth; Bits <= 32; Bits += 16) {
                TestGraph.Flags.UsingAssigned16 = (Bits == 16);

                if (LayoutIndex >= 2) {
                    TestTable.Bank2Elements = (Bits == 16 ? 32576u : 105008u);
                    TestTable.Bank1Elements = LayoutIndex == 3 ?
                        (Bits == 16 ? 12320u : 46096u) :
                        TestTable.Bank2Elements;
                } else if (LayoutIndex == 1) {
                    TestTable.HashMask = (Bits == 16 ? 0x7FFFu : 0x1FFFFu);
                    TestTable.Bank1Elements = TestTable.HashMask + 1u;
                } else {
                    TestTable.HashMask = (Bits == 16 ? 0xFFFFu : 0x3FFFFu);
                    TestTable.Bank1Elements = TestTable.HashMask + 1u;
                }

                for (ShiftIndex = 0;
                     ShiftIndex < 32u;
                     ShiftIndex++) {

                    for (RotIndex = 0;
                         RotIndex < ARRAYSIZE(Rotates);
                         RotIndex++) {
                        ULONG_BYTES Seed3;
                        HRESULT ScalarResult;

                        Seed3.AsULong = 0;
                        Seed3.Byte1 = (BYTE)ShiftIndex;
                        if (HashId == PerfectHashHashMultiplyShiftRFunctionId) {
                            if (LayoutIndex >= 2) {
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
                            TestTable.Bank1Elements = TestTable.HashMask + 1u;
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

#ifdef PH_HAS_RAWDOG_JIT
                            //
                            // With these odd seeds and even range, FastRange
                            // stays static even with explicit ST2 stores.
                            //

                            if (StoreMode != PhNeonStoreAuto &&
                                HashId ==
                                    PerfectHashHashMultiplyShiftRXFunctionId &&
                                Count >= 16u && !ExecuteDenied &&
                                TestGraph.Flags.UsedNeonRawDogKernel !=
                                    (StoreMode == PhNeonStoreSt2 &&
                                     LayoutIndex < 2)) {
                                fprintf(stderr, "MSRX dispatch mismatch\n");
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
#endif
                        }
                    }
                }
            }
        }

        //
        // Force a self-loop in each lane of three blocks (0..47), the
        // four-key cleanup (48..51), and the scalar tail (52..54).  The
        // shift-16 narrow kernel checks a leading block and a pair of blocks.
        //

        TestTable.State.UsingBipartite = FALSE;
        TestTable.State.UsingFastRange = FALSE;

        for (Bits = FirstWidth; Bits <= 32; Bits += 16) {
            SIZE_T PairSize;

            TestGraph.Flags.UsingAssigned16 = (Bits == 16);
            TestTable.HashMask = (Bits == 16 ? 0xFFFFu : 0x3FFFFu);
            TestTable.Bank1Elements = TestTable.HashMask + 1u;
            PairSize = (Bits == 16
                ? sizeof(VERTEX16_PAIR)
                : sizeof(VERTEX_PAIR));

            for (ShiftIndex = 0;
                 ShiftIndex < ARRAYSIZE(CollisionShifts);
                 ShiftIndex++) {
                ULONG_BYTES Seed3;
                KEY WorkingKeys[55] = { 0 };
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
                // Construct 55 guaranteed collision-free keys for this exact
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
                    } else if (ScalarResult !=
                               PH_E_GRAPH_VERTEX_COLLISION_FAILURE ||
                               Candidate > 4096u) {
                        fprintf(stderr, "Cannot build scalar fixture\n");
                        return FALSE;
                    }
                }

                ScalarResult = RunScalarReference(&TestGraph,
                                                  ARRAYSIZE(WorkingKeys),
                                                  WorkingKeys,
                                                  Scalar,
                                                  sizeof(Scalar));
                if (ScalarResult != S_OK) {
                    fprintf(stderr,
                            "Unexpected collision in baseline 55-key set\n");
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

#ifdef PH_HAS_RAWDOG_JIT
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
#endif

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

    TestStoreMode = PhNeonStoreAuto;
    return TRUE;
}

#endif // PH_HAS_ARM64_NEON

int
main(
    void
    )
{
#ifdef PH_HAS_ARM64_NEON
    int Status;

    if (!GraphHasNeon()) {
        return 77;
    }

    InitializeSRWLock(&TestGraph.Lock);
    AcquireSRWLockExclusive(&TestGraph.Lock);
    TestGraph.Context = &TestContext;
    TestContext.Table = &TestTable;
    QueryPerformanceFrequency(&TestContext.Frequency);

    Status = 1;
    if (!RunLegacyNineKeyRegression()) {
        goto End;
    }
#ifdef PH_HAS_RAWDOG_JIT
    if (!ProbeExecutePolicy()) {
        fprintf(stderr, "Executable memory probe failed\n");
        goto End;
    }
    if (ExecuteDenied) {
        fprintf(stderr, "Executable memory denied, checking fallback\n");
    }
#endif
#ifdef PH_TEST_NEON_MPROTECT
    if (!ExecuteDenied &&
        (!RunArenaTest(FALSE) ||
         !RunArenaTest(TRUE) ||
         !RunRetirementTest(1u) ||
         !RunRetirementTest(2u))) {
        fprintf(stderr, "Arena lifetime failure\n");
        goto End;
    }
#endif
    if (!RunMaskedCollisions() ||
        !RunMsrxFastRangeBoundaries() ||
        !RunFullMatrixAndCollisionLanes(PhNeonStoreAuto) ||
        !RunFullMatrixAndCollisionLanes(PhNeonStoreZip) ||
        !RunFullMatrixAndCollisionLanes(PhNeonStoreSt2)) {
        goto End;
    }
#ifndef PH_HAS_RAWDOG_JIT
    if (TestGraph.NeonCache != NULL) {
        fprintf(stderr, "Unexpected NEON cache with RawDog disabled\n");
        goto End;
    }
#endif
    Status = 0;

End:
    GraphReleaseNeonCache(&TestGraph);
    ReleaseSRWLockExclusive(&TestGraph.Lock);
    return Status;
#else
    return 77;
#endif
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    PilotMphfConcurrencyTest.c

Abstract:

    Regression and multi-group concurrency test for PilotMphf worker scaling
    up to 64 threads, ALL_PROCESSOR_GROUPS core detection on Windows >64-core
    systems, and weighted round-robin processor group distribution.

    Also supports an optional `--bench-10m` mode to benchmark 10,000,000 keys
    (39 shards) across `threads=0`, `threads=32`, and `threads=64` (including
    pinning the calling thread to a secondary Windows processor group when
    `GetActiveProcessorGroupCount() > 1`).

--*/

#include "PilotMphf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PH_WINDOWS
#include <time.h>
#include <unistd.h>
#endif

static
double
PhPilotTestNowMilliseconds(
    VOID
    )
{
#ifdef PH_WINDOWS
    LARGE_INTEGER Counter;
    LARGE_INTEGER Frequency;

    QueryPerformanceFrequency(&Frequency);
    QueryPerformanceCounter(&Counter);
    return ((double)Counter.QuadPart * 1000.0) / (double)Frequency.QuadPart;
#else
    struct timespec Ts;

    clock_gettime(CLOCK_MONOTONIC, &Ts);
    return (double)Ts.tv_sec * 1000.0 + (double)Ts.tv_nsec / 1000000.0;
#endif
}

static
uint32_t
PhPilotTestPermute32(
    _In_ uint32_t Value
    )
{
    Value ^= Value >> 16;
    Value *= 0x7FEB352Du;
    Value ^= Value >> 15;
    Value *= 0x846CA68Bu;
    Value ^= Value >> 16;
    return Value;
}

static
int
PhPilotTestVerifyBijection32(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count
    )
{
    uint32_t *Indexes = NULL;
    uint8_t *Seen = NULL;
    size_t Index;
    int Failed = 0;

    Indexes = (uint32_t *)malloc(Count * sizeof(uint32_t));
    Seen = (uint8_t *)calloc(Count, sizeof(uint8_t));
    if (!Indexes || !Seen) {
        free(Seen);
        free(Indexes);
        return 1;
    }

    PhPilotMphfIndex32BatchPrefetch(Table, Keys, Count, Indexes);
    for (Index = 0; Index < Count; Index++) {
        const uint32_t Slot = Indexes[Index];
        if (Slot >= (uint32_t)Count || Seen[Slot] != 0u) {
            Failed = 1;
            break;
        }
        Seen[Slot] = 1u;
    }

    free(Seen);
    free(Indexes);
    return Failed;
}

static
int
PhPilotTestWeightedGroupSelection(
    VOID
    )
{
    uint32_t BoltWeights[2] = { 64u, 8u };
    int64_t Current2[2];
    uint32_t Counts2[2];
    uint32_t DualWeights[2] = { 36u, 36u };
    uint32_t QuadWeights[4] = { 0u, 64u, 64u, 32u };
    int64_t Current4[4];
    uint32_t Counts4[4];
    uint32_t Index;

    //
    // 1. 72-core Windows ARM64 `bolt` topology (Group 0 = 64, Group 1 = 8):
    //    Simulate caller scheduled in Group 1 (Task 0 inline) + 38 spawned
    //    workers (39 total threads for 10M keys).  Expect 35 in Group 0 and
    //    4 in Group 1 (1 inline + 3 spawned).
    //

    memset(Current2, 0, sizeof(Current2));
    memset(Counts2, 0, sizeof(Counts2));
    Current2[0] += 64;
    Current2[1] += 8;
    Current2[1] -= 72;
    Counts2[1] = 1u;

    for (Index = 1u; Index < 39u; Index++) {
        const uint32_t Selected = PhPilotSelectProcessorGroupWeighted(
            BoltWeights,
            2u,
            Current2,
            72
        );
        if (Selected >= 2u) {
            fprintf(stderr, "Invalid group %u selected for bolt 39T\n", Selected);
            return 1;
        }
        Counts2[Selected]++;
    }

    if (Counts2[0] != 35u || Counts2[1] != 4u) {
        fprintf(stderr,
                "Unexpected bolt 39T group split: G0=%u G1=%u (expected 35, 4)\n",
                Counts2[0],
                Counts2[1]);
        return 1;
    }

    //
    // 2. Same `bolt` {64, 8} topology across full 64-thread cap starting from
    //    caller in Group 0: expect 57 in Group 0 and 7 in Group 1.
    //

    memset(Current2, 0, sizeof(Current2));
    memset(Counts2, 0, sizeof(Counts2));
    Current2[0] += 64;
    Current2[1] += 8;
    Current2[0] -= 72;
    Counts2[0] = 1u;

    for (Index = 1u; Index < PH_PILOT_MAX_THREADS; Index++) {
        const uint32_t Selected = PhPilotSelectProcessorGroupWeighted(
            BoltWeights,
            2u,
            Current2,
            72
        );
        Counts2[Selected]++;
    }

    if (Counts2[0] != 57u || Counts2[1] != 7u) {
        fprintf(stderr,
                "Unexpected bolt 64T group split: G0=%u G1=%u (expected 57, 7)\n",
                Counts2[0],
                Counts2[1]);
        return 1;
    }

    //
    // 3. Symmetric 72-core dual-group {36, 36} topology across 64 threads:
    //    must alternate evenly (32 and 32).
    //

    memset(Current2, 0, sizeof(Current2));
    memset(Counts2, 0, sizeof(Counts2));
    for (Index = 0u; Index < PH_PILOT_MAX_THREADS; Index++) {
        const uint32_t Selected = PhPilotSelectProcessorGroupWeighted(
            DualWeights,
            2u,
            Current2,
            72
        );
        if (Selected != (Index & 1u)) {
            fprintf(stderr,
                    "Expected alternating group at step %u, got %u\n",
                    Index,
                    Selected);
            return 1;
        }
        Counts2[Selected]++;
    }
    if (Counts2[0] != 32u || Counts2[1] != 32u) {
        return 1;
    }

    //
    // 4. 4-group topology with an inactive group {0, 64, 64, 32} (total 160):
    //    Group 0 must receive 0 threads; Groups 1, 2, 3 must receive 26, 25, 13
    //    (or proportional within +/-1) summing to 64.
    //

    memset(Current4, 0, sizeof(Current4));
    memset(Counts4, 0, sizeof(Counts4));
    for (Index = 0u; Index < PH_PILOT_MAX_THREADS; Index++) {
        const uint32_t Selected = PhPilotSelectProcessorGroupWeighted(
            QuadWeights,
            4u,
            Current4,
            160
        );
        if (Selected == 0u || Selected >= 4u) {
            fprintf(stderr, "Inactive/out-of-range group %u selected\n", Selected);
            return 1;
        }
        Counts4[Selected]++;
    }
    if (Counts4[0] != 0u ||
        Counts4[1] < 25u || Counts4[1] > 26u ||
        Counts4[2] < 25u || Counts4[2] > 26u ||
        Counts4[3] < 12u || Counts4[3] > 13u ||
        (Counts4[1] + Counts4[2] + Counts4[3]) != PH_PILOT_MAX_THREADS) {
        fprintf(stderr,
                "Unexpected 4-group split: %u/%u/%u/%u\n",
                Counts4[0],
                Counts4[1],
                Counts4[2],
                Counts4[3]);
        return 1;
    }

    return 0;
}

static
int
PhPilotTestResolveConcurrencyRules(
    VOID
    )
{
    uint32_t ExpectedDefault;
    uint32_t ResolvedDefault;

#ifdef PH_WINDOWS
    _putenv_s("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "");
#else
    unsetenv("PERFECT_HASH_ONLINE_MAX_CONCURRENCY");
#endif

    if (PhPilotResolveConcurrency(0u, 1u) != 1u ||
        PhPilotResolveConcurrency(64u, 1u) != 1u) {
        fprintf(stderr, "Single-shard concurrency must clamp to 1\n");
        return 1;
    }

    if (PhPilotResolveConcurrency(39u, 39u) != 39u ||
        PhPilotResolveConcurrency(48u, 64u) != 48u ||
        PhPilotResolveConcurrency(64u, 64u) != 64u ||
        PhPilotResolveConcurrency(128u, 256u) != PH_PILOT_MAX_THREADS ||
        PhPilotResolveConcurrency(64u, 39u) != 39u) {
        fprintf(stderr, "Explicit concurrency >32 clamping failed\n");
        return 1;
    }

#ifdef PH_WINDOWS
    {
        DWORD ActiveAll = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        ExpectedDefault = (ActiveAll > 0u) ? (uint32_t)ActiveAll : 1u;
    }
#else
    {
        long Cores = sysconf(_SC_NPROCESSORS_ONLN);
        ExpectedDefault = (Cores > 0) ? (uint32_t)Cores : 1u;
    }
#endif
    if (ExpectedDefault > PH_PILOT_MAX_THREADS) {
        ExpectedDefault = PH_PILOT_MAX_THREADS;
    }

    ResolvedDefault = PhPilotResolveConcurrency(0u, 128u);
    if (ResolvedDefault != ExpectedDefault) {
        fprintf(stderr,
                "Default concurrency mismatch: got %u, expected %u\n",
                ResolvedDefault,
                ExpectedDefault);
        return 1;
    }

#ifdef PH_WINDOWS
    //
    // On multi-group Windows hosts (e.g., 72-core `bolt` with Group 0 = 64 and
    // Group 1 = 8), pin the calling thread to Group 1 and verify
    // PhPilotResolveConcurrency(0, 128) still resolves across ALL_PROCESSOR_GROUPS
    // rather than dropping to Group 1's core count.
    //

    if (GetActiveProcessorGroupCount() > 1u) {
        DWORD Group1Count = GetActiveProcessorCount(1u);
        if (Group1Count > 0u) {
            GROUP_AFFINITY SavedAffinity;
            GROUP_AFFINITY Group1Affinity;
            memset(&SavedAffinity, 0, sizeof(SavedAffinity));
            memset(&Group1Affinity, 0, sizeof(Group1Affinity));
            Group1Affinity.Group = 1u;
            Group1Affinity.Mask =
                (Group1Count >= (DWORD)(sizeof(KAFFINITY) * 8u))
                    ? ~(KAFFINITY)0
                    : (((KAFFINITY)1 << Group1Count) - (KAFFINITY)1);
            if (SetThreadGroupAffinity(GetCurrentThread(),
                                       &Group1Affinity,
                                       &SavedAffinity)) {
                const uint32_t FromGroup1 = PhPilotResolveConcurrency(0u, 128u);
                (VOID)SetThreadGroupAffinity(GetCurrentThread(),
                                             &SavedAffinity,
                                             NULL);
                if (FromGroup1 != ExpectedDefault) {
                    fprintf(stderr,
                            "Group 1 caller dropped concurrency to %u (expected %u)\n",
                            FromGroup1,
                            ExpectedDefault);
                    return 1;
                }
            }
        }
    }
#endif

#ifdef PH_WINDOWS
    _putenv_s("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "52");
#else
    setenv("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "52", 1);
#endif
    if (PhPilotResolveConcurrency(0u, 64u) != 52u) {
        fprintf(stderr, "Env override to 52 failed\n");
        return 1;
    }
#ifdef PH_WINDOWS
    _putenv_s("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "");
#else
    unsetenv("PERFECT_HASH_ONLINE_MAX_CONCURRENCY");
#endif

    return 0;
}

static
int
PhPilotTestParallelSolve64Workers(
    VOID
    )
{
    //
    // 16,800,000 keys -> ceil(16,800,000 / 262,144) = 65 shards (>= 64), so
    // MaximumConcurrency = 64 exercises the full 64-worker path (63 spawned
    // threads + 1 inline worker, testing Handles[63] / Tasks[64] and multi-
    // group thread affinity distribution) during standard CTest execution.
    //

    const size_t KeyCount = 16800000u;
    uint32_t *Keys = NULL;
    size_t Index;
    uint32_t ConcurrencyList[2] = { 0u, PH_PILOT_MAX_THREADS };
    size_t ModeIndex;

    Keys = (uint32_t *)malloc(KeyCount * sizeof(uint32_t));
    if (!Keys) {
        return 1;
    }

    for (Index = 0; Index < KeyCount; Index++) {
        Keys[Index] = PhPilotTestPermute32((uint32_t)Index ^ 0xA5A55A5Au);
    }

    for (ModeIndex = 0; ModeIndex < 2u; ModeIndex++) {
        PPH_PILOT_MPHF_TABLE Table = NULL;
        const HRESULT Hr = PhPilotMphfCreate32(Keys,
                                               (uint64_t)KeyCount,
                                               ConcurrencyList[ModeIndex],
                                               0x123456789ABCDEF0ULL,
                                               &Table);
        if (FAILED(Hr) || !Table) {
            fprintf(stderr,
                    "PhPilotMphfCreate32 failed (threads=%u): 0x%08x\n",
                    ConcurrencyList[ModeIndex],
                    (unsigned)Hr);
            free(Keys);
            return 1;
        }
        if (Table->NumParts < PH_PILOT_MAX_THREADS) {
            fprintf(stderr,
                    "Expected >= %u shards to exercise full 64-worker cap, got %u\n",
                    PH_PILOT_MAX_THREADS,
                    Table->NumParts);
            PhPilotMphfDestroy(Table);
            free(Keys);
            return 1;
        }
        if (PhPilotTestVerifyBijection32(Table, Keys, KeyCount) != 0) {
            fprintf(stderr,
                    "Bijection check failed (threads=%u)\n",
                    ConcurrencyList[ModeIndex]);
            PhPilotMphfDestroy(Table);
            free(Keys);
            return 1;
        }
        PhPilotMphfDestroy(Table);
    }

    free(Keys);
    return 0;
}

static
int
PhPilotRunBenchmark10M(
    VOID
    )
{
    const size_t KeyCount = 10000000u;
    const size_t Iterations = 3u;
    uint32_t *Keys = NULL;
    size_t Index;
    uint32_t Modes[3] = { 0u, 32u, 64u };
    size_t ModeIdx;

    Keys = (uint32_t *)malloc(KeyCount * sizeof(uint32_t));
    if (!Keys) {
        fprintf(stderr, "OOM allocating 10M keys\n");
        return 1;
    }

    for (Index = 0; Index < KeyCount; Index++) {
        Keys[Index] = PhPilotTestPermute32((uint32_t)Index ^ 0x9E3779B9u);
    }

    printf("PilotMphf 10M-key concurrency benchmark (39 shards, %zu iters)\n",
           Iterations);
#ifdef PH_WINDOWS
    printf("  Windows active groups: %u, total active processors: %lu\n",
           (unsigned)GetActiveProcessorGroupCount(),
           (unsigned long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
#else
    printf("  POSIX online processors: %ld\n", sysconf(_SC_NPROCESSORS_ONLN));
#endif

    for (ModeIdx = 0; ModeIdx < 3u; ModeIdx++) {
        const uint32_t ReqThreads = Modes[ModeIdx];
        double BestMs = 1e30;
        double SumMs = 0.0;
        uint32_t NumParts = 0u;
        size_t Iter;

        for (Iter = 0; Iter < Iterations; Iter++) {
            PPH_PILOT_MPHF_TABLE Table = NULL;
            const double T0 = PhPilotTestNowMilliseconds();
            const HRESULT Hr = PhPilotMphfCreate32(Keys,
                                                   (uint64_t)KeyCount,
                                                   ReqThreads,
                                                   0x70494C4F544D5048ULL,
                                                   &Table);
            const double ElapsedMs = PhPilotTestNowMilliseconds() - T0;
            if (FAILED(Hr) || !Table) {
                fprintf(stderr, "10M build failed for threads=%u\n", ReqThreads);
                free(Keys);
                return 1;
            }
            NumParts = Table->NumParts;
            if (Iter == 0u &&
                PhPilotTestVerifyBijection32(Table, Keys, KeyCount) != 0) {
                fprintf(stderr, "10M bijection failed for threads=%u\n", ReqThreads);
                PhPilotMphfDestroy(Table);
                free(Keys);
                return 1;
            }
            PhPilotMphfDestroy(Table);
            if (ElapsedMs < BestMs) {
                BestMs = ElapsedMs;
            }
            SumMs += ElapsedMs;
        }

        {
            const double AvgMs = SumMs / (double)Iterations;
            const double BestMkeys = ((double)KeyCount / 1e6) / (BestMs / 1000.0);
            const double AvgMkeys = ((double)KeyCount / 1e6) / (AvgMs / 1000.0);
            printf("  threads=%-2u (resolved=%-2u, shards=%u): best=%7.2f ms (%6.2f Mkeys/s), avg=%7.2f ms (%6.2f Mkeys/s)\n",
                   ReqThreads,
                   PhPilotResolveConcurrency(ReqThreads, NumParts),
                   NumParts,
                   BestMs,
                   BestMkeys,
                   AvgMs,
                   AvgMkeys);
        }
    }

#ifdef PH_WINDOWS
    if (GetActiveProcessorGroupCount() > 1u) {
        const DWORD Group1Count = GetActiveProcessorCount(1u);
        if (Group1Count > 0u) {
            GROUP_AFFINITY SavedAffinity;
            GROUP_AFFINITY Group1Affinity;
            memset(&SavedAffinity, 0, sizeof(SavedAffinity));
            memset(&Group1Affinity, 0, sizeof(Group1Affinity));
            Group1Affinity.Group = 1u;
            Group1Affinity.Mask =
                (Group1Count >= (DWORD)(sizeof(KAFFINITY) * 8u))
                    ? ~(KAFFINITY)0
                    : (((KAFFINITY)1 << Group1Count) - (KAFFINITY)1);
            if (SetThreadGroupAffinity(GetCurrentThread(),
                                       &Group1Affinity,
                                       &SavedAffinity)) {
                double BestMs = 1e30;
                size_t Iter;
                for (Iter = 0; Iter < Iterations; Iter++) {
                    PPH_PILOT_MPHF_TABLE Table = NULL;
                    const double T0 = PhPilotTestNowMilliseconds();
                    const HRESULT Hr = PhPilotMphfCreate32(Keys,
                                                           (uint64_t)KeyCount,
                                                           0u,
                                                           0x70494C4F544D5048ULL,
                                                           &Table);
                    const double ElapsedMs = PhPilotTestNowMilliseconds() - T0;
                    if (FAILED(Hr) || !Table) {
                        (VOID)SetThreadGroupAffinity(GetCurrentThread(),
                                                     &SavedAffinity,
                                                     NULL);
                        free(Keys);
                        return 1;
                    }
                    PhPilotMphfDestroy(Table);
                    if (ElapsedMs < BestMs) {
                        BestMs = ElapsedMs;
                    }
                }
                (VOID)SetThreadGroupAffinity(GetCurrentThread(),
                                             &SavedAffinity,
                                             NULL);
                printf("  threads=0  (caller pinned to Group 1 [%lu cores]): best=%7.2f ms (%6.2f Mkeys/s)\n",
                       (unsigned long)Group1Count,
                       BestMs,
                       ((double)KeyCount / 1e6) / (BestMs / 1000.0));
            }
        }
    }
#endif

    free(Keys);
    return 0;
}

int
main(
    int Argc,
    char **Argv
    )
{
    int ArgIndex;
    BOOLEAN Bench10M = FALSE;

    for (ArgIndex = 1; ArgIndex < Argc; ArgIndex++) {
        if (Argv[ArgIndex] && strcmp(Argv[ArgIndex], "--bench-10m") == 0) {
            Bench10M = TRUE;
        }
    }

    if (PhPilotTestWeightedGroupSelection() != 0) {
        return 1;
    }

    if (PhPilotTestResolveConcurrencyRules() != 0) {
        return 1;
    }

    if (PhPilotTestParallelSolve64Workers() != 0) {
        return 1;
    }

    if (Bench10M) {
        if (PhPilotRunBenchmark10M() != 0) {
            return 1;
        }
    }

    return 0;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotMphfConcurrencyTest.c

Abstract:

    Regression and multi-group concurrency test for PilotMphf worker scaling
    up to 64 threads, ALL_PROCESSOR_GROUPS core detection on Windows >64-core
    systems, weighted round-robin processor group distribution, and host CPU
    Set / process affinity policy preservation.

    Supports:
      - `--quick`: Fast unit checks + parallel smoke test and forced retry
        for `fast`-labeled CTest presets.
      - Default (no flags): Full fast checks + 16,800,000-key
        64-worker solve, actual multi-group worker placement verification, and
        Windows `SetProcessDefaultCpuSets` policy verification.
      - `--bench-10m`: 10,000,000-key benchmark across `threads=0`,
        `threads=32`, and `threads=64`, plus a disposable-thread secondary-group
        pinned-caller benchmark on multi-group Windows hosts.

--*/

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "PilotMphf.h"

#ifdef __linux__
#include <sched.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PH_WINDOWS
#include <time.h>
#include <unistd.h>
#endif

#ifdef PH_PILOT_TEST_WRAP_POSIX
#include <errno.h>
#include <pthread.h>

//
// Simulate running out of threads at startup or after one start.  Only the
// calling thread counts starts, including any unexpected starts on retry.
//

static _Thread_local uint32_t ThreadStarts;
static _Thread_local uint32_t SuccessfulStarts;
static _Thread_local uint32_t FailAtStart;

extern __typeof__(pthread_create) PhPilotRealThreadCreate
    __asm__("__real_pthread_create");
extern __typeof__(pthread_create) PhPilotTestThreadCreate
    __asm__("__wrap_pthread_create");

int
PhPilotTestThreadCreate(
    _Out_ pthread_t *Thread,
    _In_opt_ const pthread_attr_t *Attributes,
    _In_ void *(*Start)(void *),
    _In_opt_ void *Argument
    )
{
    int Status;

    if (++ThreadStarts == FailAtStart) {
        return EAGAIN;
    }
    Status = PhPilotRealThreadCreate(Thread, Attributes, Start, Argument);
    if (Status == 0) {
        SuccessfulStarts++;
    }
    return Status;
}

//
// The four-worker smoke test needs 1 KiB for histogram and cursor rows.
// Fail only the much larger solve arenas.  The caller sets this flag
// before starting the pool and clears it after joining the workers.
//

static BOOLEAN FailScratch;

extern __typeof__(posix_memalign) PhPilotRealAllocate
    __asm__("__real_posix_memalign");
extern __typeof__(posix_memalign) PhPilotTestAllocate
    __asm__("__wrap_posix_memalign");

int
PhPilotTestAllocate(
    _Out_ PVOID *Buffer,
    _In_ size_t Alignment,
    _In_ size_t Bytes
    )
{
    if (FailScratch && Bytes > 4096u) {
        return ENOMEM;
    }
    return PhPilotRealAllocate(Buffer, Alignment, Bytes);
}
#endif

#ifdef PH_WINDOWS
static
uint32_t
PhPilotTestPopcnt64(
    _In_ uint64_t Value
    )
{
    uint32_t Count = 0u;

    while (Value != 0ULL) {
        Value &= (Value - 1ULL);
        Count++;
    }
    return Count;
}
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
PhPilotTestVerifySpaceBudget(
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    const double BitsPerKey = (8.0 * (double)Table->TotalBuckets +
                               32.0 * (double)Table->RemapCount) /
                              (double)Table->NumberOfKeys;
    const int Is64 = Table->KeySizeInBytes == sizeof(uint64_t);

    if (BitsPerKey < (Is64 ? 2.55 : 2.50) ||
        BitsPerKey > (Is64 ? 2.68 : 2.70)) {
        fprintf(stderr, "Unexpected pilot size: %.6f bits/key\n", BitsPerKey);
        return 1;
    }
    return 0;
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

    if (Count > UINT32_MAX || Count > SIZE_MAX / sizeof(*Indexes) ||
        PhPilotTestVerifySpaceBudget(Table) != 0) {
        return 1;
    }

    Indexes = (uint32_t *)malloc(Count * sizeof(*Indexes));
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

#ifdef PH_WINDOWS
typedef struct _PH_PILOT_PINNED_RESOLVE_PROBE {
    GROUP_AFFINITY TargetAffinity;
    BOOL PinSucceeded;
    uint32_t ResolvedConcurrency;
} PH_PILOT_PINNED_RESOLVE_PROBE;

static
DWORD
WINAPI
PhPilotPinnedResolveProbeThreadProc(
    _In_ LPVOID Param
    )
{
    PH_PILOT_PINNED_RESOLVE_PROBE *Probe =
        (PH_PILOT_PINNED_RESOLVE_PROBE *)Param;

    Probe->PinSucceeded = SetThreadGroupAffinity(GetCurrentThread(),
                                                 &Probe->TargetAffinity,
                                                 NULL);
    if (Probe->PinSucceeded) {
        Probe->ResolvedConcurrency = PhPilotResolveConcurrency(0u, 128u);
    }
    return 0u;
}

typedef struct _PH_PILOT_PINNED_BENCH_PROBE {
    GROUP_AFFINITY TargetAffinity;
    const uint32_t *Keys;
    size_t KeyCount;
    size_t Iterations;
    BOOL PinSucceeded;
    int Failed;
    double BestMs;
} PH_PILOT_PINNED_BENCH_PROBE;

static
DWORD
WINAPI
PhPilotPinnedBenchThreadProc(
    _In_ LPVOID Param
    )
{
    PH_PILOT_PINNED_BENCH_PROBE *Probe =
        (PH_PILOT_PINNED_BENCH_PROBE *)Param;
    size_t Iter;

    Probe->BestMs = 1e30;
    Probe->Failed = 0;
    Probe->PinSucceeded = SetThreadGroupAffinity(GetCurrentThread(),
                                                 &Probe->TargetAffinity,
                                                 NULL);
    if (!Probe->PinSucceeded) {
        return 0u;
    }

    for (Iter = 0u; Iter < Probe->Iterations; Iter++) {
        PPH_PILOT_MPHF_TABLE Table = NULL;
        const double T0 = PhPilotTestNowMilliseconds();
        const HRESULT Hr = PhPilotMphfCreate32(Probe->Keys,
                                               (uint64_t)Probe->KeyCount,
                                               0u,
                                               0x70494C4F544D5048ULL,
                                               &Table);
        const double ElapsedMs = PhPilotTestNowMilliseconds() - T0;
        if (FAILED(Hr) || !Table) {
            Probe->Failed = 1;
            return 0u;
        }
        PhPilotMphfDestroy(Table);
        if (ElapsedMs < Probe->BestMs) {
            Probe->BestMs = ElapsedMs;
        }
    }

    return 0u;
}

static
BOOLEAN
PhPilotFindSecondaryActiveGroup(
    _Out_ WORD *OutGroup,
    _Out_ uint32_t *OutWeight,
    _Out_ KAFFINITY *OutMask
    )
{
    uint32_t GroupWeights[PH_PILOT_MAX_PROCESSOR_GROUPS];
    KAFFINITY GroupMasks[PH_PILOT_MAX_PROCESSOR_GROUPS];
    int64_t TotalWeight = 0;
    uint32_t ActiveGroupCount = 0u;
    uint32_t GroupCount;
    uint32_t GroupIndex;

    *OutGroup = 0u;
    *OutWeight = 0u;
    *OutMask = 0;

    GroupCount = PhPilotQueryProcessorGroups(GroupWeights,
                                             GroupMasks,
                                             &TotalWeight,
                                             &ActiveGroupCount);
    if (GroupCount <= 1u || ActiveGroupCount <= 1u || TotalWeight <= 0) {
        return FALSE;
    }

    for (GroupIndex = 1u; GroupIndex < GroupCount; GroupIndex++) {
        if (GroupWeights[GroupIndex] > 0u && GroupMasks[GroupIndex] != 0) {
            *OutGroup = (WORD)GroupIndex;
            *OutWeight = GroupWeights[GroupIndex];
            *OutMask = GroupMasks[GroupIndex];
            return TRUE;
        }
    }

    return FALSE;
}

typedef
BOOL
(WINAPI *PPH_TEST_GET_PROCESS_DEFAULT_CPU_SETS)(
    _In_ HANDLE Process,
    _Out_writes_opt_(CpuSetIdCount) PULONG CpuSetIds,
    _In_ ULONG CpuSetIdCount,
    _Out_ PULONG RequiredIdCount
    );

typedef
BOOL
(WINAPI *PPH_TEST_SET_PROCESS_DEFAULT_CPU_SETS)(
    _In_ HANDLE Process,
    _In_reads_opt_(CpuSetIdCount) const ULONG *CpuSetIds,
    _In_ ULONG CpuSetIdCount
    );

typedef
_Success_(return != 0)
BOOL
(WINAPI *PPH_TEST_GET_SYSTEM_CPU_SET_INFORMATION)(
    _Out_writes_bytes_to_opt_(BufferLength, *ReturnedLength)
        PSYSTEM_CPU_SET_INFORMATION Information,
    _In_ ULONG BufferLength,
    _Always_(_Out_) PULONG ReturnedLength,
    _In_opt_ HANDLE Process,
    _Reserved_ ULONG Flags
    );

static
BOOLEAN
PhPilotTestHostHasRestrictedPolicy(
    VOID
    )
{
    HMODULE KernelModule;
    PPH_TEST_GET_PROCESS_DEFAULT_CPU_SETS GetDefaultCpuSetsFn = NULL;
    DWORD_PTR ProcessMask = 0;
    DWORD_PTR SystemMask = 0;

    KernelModule = GetModuleHandleW(L"kernel32.dll");
    if (KernelModule != NULL) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
        GetDefaultCpuSetsFn = (PPH_TEST_GET_PROCESS_DEFAULT_CPU_SETS)(
            GetProcAddress(KernelModule, "GetProcessDefaultCpuSets")
        );
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    }
    if (GetDefaultCpuSetsFn != NULL) {
        ULONG RequiredIds = 0u;
        (VOID)GetDefaultCpuSetsFn(GetCurrentProcess(), NULL, 0u, &RequiredIds);
        if (RequiredIds > 0u) {
            return TRUE;
        }
    }

    if (GetProcessAffinityMask(GetCurrentProcess(),
                               &ProcessMask,
                               &SystemMask)) {
        if (ProcessMask != 0 && ProcessMask != SystemMask) {
            return TRUE;
        }
    }

    return FALSE;
}

static
uint64_t
PhPilotComputeGuaranteedMultiGroupMask(
    _In_ uint32_t ThreadCount
    )
{
    uint32_t GroupWeights[PH_PILOT_MAX_PROCESSOR_GROUPS];
    KAFFINITY GroupMasks[PH_PILOT_MAX_PROCESSOR_GROUPS];
    int64_t TotalWeight = 0;
    uint32_t ActiveGroupCount = 0u;
    uint32_t GroupCount;
    uint32_t StartGroup;
    uint64_t GuaranteedMask = ~0ULL;
    BOOLEAN AnyStartGroup = FALSE;

    if (ThreadCount <= 1u || PhPilotTestHostHasRestrictedPolicy()) {
        return 0ULL;
    }

    GroupCount = PhPilotQueryProcessorGroups(GroupWeights,
                                             GroupMasks,
                                             &TotalWeight,
                                             &ActiveGroupCount);
    if (GroupCount <= 1u || ActiveGroupCount <= 1u || TotalWeight <= 0) {
        return 0ULL;
    }

    for (StartGroup = 0u; StartGroup < GroupCount; StartGroup++) {
        int64_t CurrentWeights[PH_PILOT_MAX_PROCESSOR_GROUPS];
        uint32_t GroupIndex;
        uint32_t Step;
        uint64_t RunMask = 0ULL;

        if (GroupWeights[StartGroup] == 0u || GroupMasks[StartGroup] == 0) {
            continue;
        }

        memset(CurrentWeights, 0, sizeof(CurrentWeights));
        for (GroupIndex = 0u; GroupIndex < GroupCount; GroupIndex++) {
            CurrentWeights[GroupIndex] += (int64_t)GroupWeights[GroupIndex];
        }
        CurrentWeights[StartGroup] -= TotalWeight;
        if (StartGroup < 64u) {
            RunMask |= (1ULL << StartGroup);
        }

        for (Step = 1u; Step < ThreadCount; Step++) {
            const uint32_t Selected = PhPilotSelectProcessorGroupWeighted(
                GroupWeights,
                GroupCount,
                CurrentWeights,
                TotalWeight
            );
            if (Selected < 64u) {
                RunMask |= (1ULL << Selected);
            }
        }

        GuaranteedMask &= RunMask;
        AnyStartGroup = TRUE;
    }

    return AnyStartGroup ? GuaranteedMask : 0ULL;
}

typedef struct _PH_PILOT_CPU_SET_BUILD_CONTEXT {
    const uint32_t *Keys;
    uint64_t KeyCount;
    HRESULT Hr;
    uint32_t Reserved;
    PPH_PILOT_MPHF_TABLE Table;
} PH_PILOT_CPU_SET_BUILD_CONTEXT;

static
DWORD
WINAPI
PhPilotCpuSetBuildThreadProc(
    _In_ LPVOID Param
    )
{
    PH_PILOT_CPU_SET_BUILD_CONTEXT *Context =
        (PH_PILOT_CPU_SET_BUILD_CONTEXT *)Param;

    Context->Hr = PhPilotMphfCreate32(Context->Keys,
                                      Context->KeyCount,
                                      PH_PILOT_MAX_THREADS,
                                      0x123456789ABCDEF0ULL,
                                      &Context->Table);
    return 0u;
}

static
int
PhPilotTestCpuSetPolicyPreservation(
    VOID
    )
{
    HMODULE KernelModule;
    PPH_TEST_GET_PROCESS_DEFAULT_CPU_SETS GetDefaultCpuSetsFn = NULL;
    PPH_TEST_SET_PROCESS_DEFAULT_CPU_SETS SetDefaultCpuSetsFn = NULL;
    PPH_TEST_GET_SYSTEM_CPU_SET_INFORMATION GetCpuSetInfoFn = NULL;
    uint32_t GroupWeights[PH_PILOT_MAX_PROCESSOR_GROUPS];
    KAFFINITY GroupMasks[PH_PILOT_MAX_PROCESSOR_GROUPS];
    int64_t TotalWeight = 0;
    uint32_t ActiveGroupCount = 0u;
    uint32_t GroupCount;
    uint32_t TargetGroup = UINT32_MAX;
    uint32_t GroupIndex;
    ULONG BufferLength = 0u;
    BYTE *CpuSetBuffer = NULL;
    ULONG Offset = 0u;
    ULONG GroupCpuSetIds[256];
    ULONG GroupCpuSetCount = 0u;
    const size_t KeyCount = 1600000u;
    uint32_t *Keys = NULL;
    size_t Index;
    PH_PILOT_CPU_SET_BUILD_CONTEXT BuildContext;
    HANDLE BuildThread;
    PPH_PILOT_MPHF_TABLE Table = NULL;
    HRESULT Hr;
    int Failed = 0;

    if (PhPilotTestHostHasRestrictedPolicy()) {
        return 0;
    }

    GroupCount = PhPilotQueryProcessorGroups(GroupWeights,
                                             GroupMasks,
                                             &TotalWeight,
                                             &ActiveGroupCount);
    if (GroupCount <= 1u || ActiveGroupCount <= 1u || TotalWeight <= 0) {
        return 0;
    }

    for (GroupIndex = 0u; GroupIndex < GroupCount; GroupIndex++) {
        if (GroupWeights[GroupIndex] > 0u && GroupMasks[GroupIndex] != 0) {
            TargetGroup = GroupIndex;
            break;
        }
    }
    if (TargetGroup == UINT32_MAX || TargetGroup >= 64u) {
        return 0;
    }

    KernelModule = GetModuleHandleW(L"kernel32.dll");
    if (KernelModule == NULL) {
        return 0;
    }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
    GetDefaultCpuSetsFn = (PPH_TEST_GET_PROCESS_DEFAULT_CPU_SETS)(
        GetProcAddress(KernelModule, "GetProcessDefaultCpuSets")
    );
    SetDefaultCpuSetsFn = (PPH_TEST_SET_PROCESS_DEFAULT_CPU_SETS)(
        GetProcAddress(KernelModule, "SetProcessDefaultCpuSets")
    );
    GetCpuSetInfoFn = (PPH_TEST_GET_SYSTEM_CPU_SET_INFORMATION)(
        GetProcAddress(KernelModule, "GetSystemCpuSetInformation")
    );
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    if (!GetDefaultCpuSetsFn || !SetDefaultCpuSetsFn || !GetCpuSetInfoFn) {
        return 0;
    }

    (VOID)GetCpuSetInfoFn(NULL, 0u, &BufferLength, GetCurrentProcess(), 0u);
    if (BufferLength == 0u) {
        return 0;
    }

    CpuSetBuffer = (BYTE *)malloc((size_t)BufferLength);
    if (!CpuSetBuffer) {
        return 1;
    }

    if (!GetCpuSetInfoFn((PSYSTEM_CPU_SET_INFORMATION)CpuSetBuffer,
                         BufferLength,
                         &BufferLength,
                         GetCurrentProcess(),
                         0u)) {
        free(CpuSetBuffer);
        return 0;
    }

    while (Offset + sizeof(DWORD) <= BufferLength) {
        const SYSTEM_CPU_SET_INFORMATION *Entry =
            (const SYSTEM_CPU_SET_INFORMATION *)(CpuSetBuffer + Offset);
        if (Entry->Size == 0u || Offset + Entry->Size > BufferLength) {
            break;
        }
        if (Entry->Type == CpuSetInformation &&
            (uint32_t)Entry->CpuSet.Group == TargetGroup &&
            GroupCpuSetCount < (ULONG)(sizeof(GroupCpuSetIds) /
                                       sizeof(GroupCpuSetIds[0]))) {
            GroupCpuSetIds[GroupCpuSetCount++] = Entry->CpuSet.Id;
        }
        Offset += Entry->Size;
    }
    free(CpuSetBuffer);

    if (GroupCpuSetCount == 0u) {
        return 0;
    }

    Keys = (uint32_t *)malloc(KeyCount * sizeof(uint32_t));
    if (!Keys) {
        return 1;
    }
    for (Index = 0u; Index < KeyCount; Index++) {
        Keys[Index] = PhPilotTestPermute32((uint32_t)Index ^ 0x5A5AA5A5u);
    }

    if (!SetDefaultCpuSetsFn(GetCurrentProcess(),
                             GroupCpuSetIds,
                             GroupCpuSetCount)) {
        free(Keys);
        return 0;
    }

    memset(&BuildContext, 0, sizeof(BuildContext));
    BuildContext.Keys = Keys;
    BuildContext.KeyCount = (uint64_t)KeyCount;
    BuildContext.Hr = E_FAIL;

    BuildThread = CreateThread(NULL,
                               0,
                               PhPilotCpuSetBuildThreadProc,
                               &BuildContext,
                               0,
                               NULL);
    if (BuildThread != NULL) {
        WaitForSingleObject(BuildThread, INFINITE);
        CloseHandle(BuildThread);
        Hr = BuildContext.Hr;
        Table = BuildContext.Table;
    } else {
        SwitchToThread();
        Hr = PhPilotMphfCreate32(Keys,
                                 (uint64_t)KeyCount,
                                 PH_PILOT_MAX_THREADS,
                                 0x123456789ABCDEF0ULL,
                                 &Table);
    }
    (VOID)SetDefaultCpuSetsFn(GetCurrentProcess(), NULL, 0u);

    if (FAILED(Hr) || !Table) {
        fprintf(stderr,
                "PhPilotMphfCreate32 failed under CPU Set restriction: 0x%08x\n",
                (unsigned)Hr);
        free(Keys);
        return 1;
    }

    if ((Table->ObservedGroupMask & ~(1ULL << TargetGroup)) != 0ULL) {
        fprintf(stderr,
                "Workers escaped CPU Set group %u (ObservedGroupMask=0x%llx)\n",
                TargetGroup,
                (unsigned long long)Table->ObservedGroupMask);
        Failed = 1;
    }

    PhPilotMphfDestroy(Table);
    free(Keys);
    return Failed;
}
#endif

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
    //    workers (39 total threads).  Expect 35 in Group 0 and 4 in Group 1
    //    (1 inline + 3 spawned).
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
        if (ActiveAll == 0u) {
            SYSTEM_INFO SysInfo;
            GetSystemInfo(&SysInfo);
            ActiveAll = SysInfo.dwNumberOfProcessors;
        }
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
    // Group 1 = 8), pin a disposable probe thread to a secondary active group
    // using its reported ActiveProcessorMask (so the main thread's default
    // multi-group affinity is preserved) and verify PhPilotResolveConcurrency
    // still resolves across ALL_PROCESSOR_GROUPS.
    //

    {
        WORD SecondaryGroup = 0u;
        uint32_t SecondaryWeight = 0u;
        KAFFINITY SecondaryMask = 0;

        if (PhPilotFindSecondaryActiveGroup(&SecondaryGroup,
                                            &SecondaryWeight,
                                            &SecondaryMask)) {
            PH_PILOT_PINNED_RESOLVE_PROBE Probe;
            HANDLE ThreadHandle;

            memset(&Probe, 0, sizeof(Probe));
            Probe.TargetAffinity.Group = SecondaryGroup;
            Probe.TargetAffinity.Mask = SecondaryMask;

            ThreadHandle = CreateThread(NULL,
                                        0,
                                        PhPilotPinnedResolveProbeThreadProc,
                                        &Probe,
                                        0,
                                        NULL);
            if (ThreadHandle != NULL) {
                WaitForSingleObject(ThreadHandle, INFINITE);
                CloseHandle(ThreadHandle);
                if (Probe.PinSucceeded &&
                    Probe.ResolvedConcurrency != ExpectedDefault) {
                    fprintf(stderr,
                            "Group %u caller dropped concurrency to %u (expected %u)\n",
                            (unsigned)SecondaryGroup,
                            Probe.ResolvedConcurrency,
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
PhPilotTestQuickParallelSmoke(
    VOID
    )
{
    const size_t KeyCount = 600000u;
    uint32_t *Keys = NULL;
    size_t Index;
    PPH_PILOT_MPHF_TABLE Table = NULL;
    HRESULT Hr;

    Keys = (uint32_t *)malloc(KeyCount * sizeof(uint32_t));
    if (!Keys) {
        return 1;
    }

    for (Index = 0u; Index < KeyCount; Index++) {
        Keys[Index] = PhPilotTestPermute32((uint32_t)Index ^ 0x3C3CC3C3u);
    }

    Hr = PhPilotMphfCreate32(Keys,
                             (uint64_t)KeyCount,
                             0u,
                             0x123456789ABCDEF0ULL,
                             &Table);
    if (FAILED(Hr) || !Table) {
        fprintf(stderr,
                "Quick parallel PhPilotMphfCreate32 failed: 0x%08x\n",
                (unsigned)Hr);
        free(Keys);
        return 1;
    }

    if (Table->NumParts < 3u || Table->ObservedGroupMask == 0ULL) {
        fprintf(stderr,
                "Unexpected quick smoke state: NumParts=%u ObservedGroupMask=0x%llx\n",
                Table->NumParts,
                (unsigned long long)Table->ObservedGroupMask);
        PhPilotMphfDestroy(Table);
        free(Keys);
        return 1;
    }

    if (PhPilotTestVerifyBijection32(Table, Keys, KeyCount) != 0) {
        fprintf(stderr, "Quick parallel bijection check failed\n");
        PhPilotMphfDestroy(Table);
        free(Keys);
        return 1;
    }

    PhPilotMphfDestroy(Table);

#ifdef PH_PILOT_TEST_WRAP_POSIX
    FailScratch = TRUE;
    Table = NULL;
    Hr = PhPilotMphfCreate32(Keys, KeyCount, 4u, 1ULL, &Table);
    FailScratch = FALSE;
    if (Hr != E_OUTOFMEMORY || Table != NULL) {
        fprintf(stderr, "Expected scratch OOM, got 0x%08x\n", (unsigned)Hr);
        PhPilotMphfDestroy(Table);
        free(Keys);
        return 1;
    }
#endif

    //
    // Each key alone overflows a shard on every attempt.  Alternating
    // them forces duplicate diagnosis without an adjacent matching pair.
    // Inject the same failure again.  Histogram rejection must not need
    // a solve arena, so duplicate detection must still succeed.
    //

    for (Index = 0u; Index < KeyCount; Index++) {
        Keys[Index] = (uint32_t)(Index & 1u);
    }
    Table = NULL;
#ifdef PH_PILOT_TEST_WRAP_POSIX
    FailScratch = TRUE;
#endif
    Hr = PhPilotMphfCreate32(Keys, KeyCount, 4u, 1ULL, &Table);
#ifdef PH_PILOT_TEST_WRAP_POSIX
    FailScratch = FALSE;
#endif
    free(Keys);
    if (Hr != PH_E_DUPLICATE_KEYS_DETECTED || Table != NULL) {
        fprintf(stderr, "Expected duplicate keys, got 0x%08x\n", (unsigned)Hr);
        PhPilotMphfDestroy(Table);
        return 1;
    }
    return 0;
}

//
// Undo the SplitMix64 finalizer using the multiplicative inverses modulo 2^64.
//

static
uint64_t
PhPilotTestUnmix64(
    _In_ uint64_t Value
    )
{
    Value ^= (Value >> 31) ^ (Value >> 62);
    Value *= 0x319642B2D24D8EC3ULL;
    Value ^= (Value >> 27) ^ (Value >> 54);
    Value *= 0x96DE1B173F119089ULL;
    Value ^= (Value >> 30) ^ (Value >> 60);
    return Value;
}

//
// First seed selected by the solver with base seed 1.
//

static const uint64_t FirstSeed = 0x910A2DEC89025CC1ULL;

static
BOOLEAN
PhPilotTestSameTable(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ const PH_PILOT_MPHF_TABLE *Reference
    )
{
    return Table->GlobalSeed == Reference->GlobalSeed &&
           Table->TotalBuckets == Reference->TotalBuckets &&
           Table->RemapCount == Reference->RemapCount &&
           memcmp(Table->Pilots, Reference->Pilots,
                  (size_t)Table->TotalBuckets) == 0 &&
           memcmp(Table->Remap, Reference->Remap,
                  (size_t)Table->RemapCount * sizeof(*Table->Remap)) == 0;
}

static
int
PhPilotTestShardSlices(
    VOID
    )
{
    const uint32_t PartBits = 6u;
    const uint32_t NumParts = 1u << PartBits;
    const uint32_t KeysPerPart = 98305u;
    const uint32_t KeyCount = NumParts * KeysPerPart;
    const uint32_t Threads[] = { 2u, 3u, 7u, 16u, 32u };
    PPH_PILOT_MPHF_TABLE Reference = NULL;
    PPH_PILOT_MPHF_TABLE Table = NULL;
    uint64_t *Keys;
    uint32_t Index;
    HRESULT Hr;
    int Failed = 1;

    Keys = (uint64_t *)malloc(KeyCount * sizeof(*Keys));
    if (!Keys) {
        return 1;
    }

    //
    // Encode the shard in the top bits of each first-attempt hash.
    // Worker zero sends exactly 7, 8 and 9 hashes to the last three
    // shards for every parallel split. Spread some of its remaining
    // input over the next 60 shards. The first shard drops below half
    // capacity, so it stores owners in the sort tail. The others reuse
    // their scatter slices. Three and seven workers get uneven ranges.
    //

    for (Index = 0u; Index < KeyCount; Index++) {
        uint32_t Part = Index / KeysPerPart;
        uint32_t Top;
        uint64_t Hx;

        if (Index < 7u) {
            Part = NumParts - 3u;
        } else if (Index < 15u) {
            Part = NumParts - 2u;
        } else if (Index < 24u) {
            Part = NumParts - 1u;
        } else if (Index < 24u + 60u * 820u) {
            Part = 1u + Index % 60u;
        }
        Top = (Part << (32u - PartBits)) |
              (PhPilotTestPermute32(Index) >> PartBits);
        Hx = ((uint64_t)Top << 32) | Index;
        Keys[Index] = PhPilotTestUnmix64(Hx) ^ FirstSeed;
    }

#ifdef PH_PILOT_TEST_WRAP_POSIX
    SuccessfulStarts = 0u;
#endif
    Hr = PhPilotMphfCreate64(Keys, KeyCount, 1u, 1ULL, &Reference);
    if (Hr != S_OK || !Reference || Reference->NumParts != NumParts ||
        Reference->Attempts != 1ULL || Reference->GlobalSeed != FirstSeed) {
        fprintf(stderr, "Shard reference failed (0x%08x)\n", (unsigned)Hr);
        goto Cleanup;
    }
#ifdef PH_PILOT_TEST_WRAP_POSIX
    if (SuccessfulStarts != 0u) {
        fprintf(stderr, "Unexpected workers for the shard reference\n");
        goto Cleanup;
    }
#endif

    for (Index = 0u; Index < ARRAYSIZE(Threads); Index++) {
        const uint32_t Count = Threads[Index];

#ifdef PH_PILOT_TEST_WRAP_POSIX
        SuccessfulStarts = 0u;
#endif
        Hr = PhPilotMphfCreate64(Keys, KeyCount, Count, 1ULL, &Table);
        if (Hr != S_OK || !Table || Table->NumParts != NumParts ||
            Table->Attempts != 1ULL || Table->GlobalSeed != FirstSeed ||
            !PhPilotTestSameTable(Table, Reference)) {
            fprintf(stderr, "Shard parity failed at %u workers (0x%08x)\n",
                    Count, (unsigned)Hr);
            goto Cleanup;
        }
#ifdef PH_PILOT_TEST_WRAP_POSIX
        if (SuccessfulStarts != Count - 1u) {
            fprintf(stderr, "Expected %u workers, got %u\n",
                    Count, SuccessfulStarts + 1u);
            goto Cleanup;
        }
#endif
        PhPilotMphfDestroy(Table);
        Table = NULL;
    }
    Failed = 0;

Cleanup:
    PhPilotMphfDestroy(Table);
    PhPilotMphfDestroy(Reference);
    free(Keys);
    return Failed;
}

static
int
PhPilotTestParallelRetry64(
    _In_reads_(KeyCount) const uint64_t *Keys,
    _In_ size_t KeyCount,
    _In_ PPH_PILOT_MPHF_TABLE Fresh
    )
{
    PPH_PILOT_MPHF_TABLE Table = NULL;
    uint8_t *Seen;
    size_t Index;
    HRESULT Hr;
    int Failed = 1;
#ifdef __linux__
    cpu_set_t Saved;
    cpu_set_t Mask;
    size_t Cpu;
    BOOLEAN Restricted = FALSE;
#endif

    Seen = (uint8_t *)calloc(KeyCount, sizeof(*Seen));
    if (!Seen) {
        return 1;
    }

#ifdef __linux__
    //
    // New pthreads inherit the caller's affinity.  Oversubscribe one allowed
    // CPU when supported, then restore the original mask before other tests.
    //

    if (sched_getaffinity(0, sizeof(Saved), &Saved) == 0) {
        for (Cpu = 0u; Cpu < CPU_SETSIZE; Cpu++) {
            if (CPU_ISSET(Cpu, &Saved)) {
                CPU_ZERO(&Mask);
                CPU_SET(Cpu, &Mask);
                Restricted = (sched_setaffinity(0, sizeof(Mask), &Mask) == 0);
                break;
            }
        }
    }
#endif
#ifdef PH_PILOT_TEST_WRAP_POSIX
    ThreadStarts = 0u;
#endif
    Hr = PhPilotMphfCreate64(Keys, KeyCount, 4u, 1ULL, &Table);
#ifdef __linux__
    if (Restricted && sched_setaffinity(0, sizeof(Saved), &Saved) != 0) {
        perror("Unable to restore pilot test affinity");
        goto Cleanup;
    }
#endif
#ifdef PH_PILOT_TEST_WRAP_POSIX
    if (ThreadStarts != (FailAtStart ? FailAtStart : 3u)) {
        fprintf(stderr, "Unexpected pilot thread starts: %u\n", ThreadStarts);
        goto Cleanup;
    }
    FailAtStart = 0u;
#endif
    if (Hr != S_OK || !Table || Table->Attempts != 2ULL ||
        Table->NumParts < 2u) {
        fprintf(stderr,
                "Expected a parallel retry (hr=0x%08x, attempts=%llu)\n",
                (unsigned)Hr,
                (unsigned long long)(Table ? Table->Attempts : 0ULL));
        goto Cleanup;
    }

    if (!PhPilotTestSameTable(Table, Fresh)) {
        fprintf(stderr, "Pilot retry differed from a fresh serial solve\n");
        goto Cleanup;
    }

    if (PhPilotTestVerifySpaceBudget(Table) != 0) {
        goto Cleanup;
    }
    for (Index = 0u; Index < KeyCount; Index++) {
        const uint32_t Slot = PhPilotMphfIndex64(Table, Keys[Index]);
        if (Slot >= KeyCount || Seen[Slot]) {
            fprintf(stderr, "Pilot retry failed bijection at %zu\n", Index);
            goto Cleanup;
        }
        Seen[Slot] = 1u;
    }

    Failed = 0;

Cleanup:
    PhPilotMphfDestroy(Table);
    free(Seen);
    return Failed;
}

static
int
PhPilotTestForcedRetry64(
    VOID
    )
{
    const size_t KeyCount = 1u << 19;
    const uint64_t SeedStep = 0x9E3779B97F4A7C15ULL;
    uint64_t *Keys = NULL;
    PPH_PILOT_MPHF_TABLE Table = NULL;
    PPH_PILOT_MPHF_TABLE Fresh = NULL;
    size_t Index;
    HRESULT Hr;
    int Failed = 1;

    Keys = (uint64_t *)malloc(KeyCount * sizeof(*Keys));
    if (!Keys) {
        goto Cleanup;
    }

    //
    // FirstSeed = Mix64(1 + SeedStep).  Space the first attempt's hashes
    // evenly across all shards.  This passes the histogram check but leaves
    // almost no singleton buckets to displace at high load, driving the
    // eviction search to its bound.  Include both full-width endpoints.
    //

    for (Index = 0u; Index < KeyCount; Index++) {
        Keys[Index] = PhPilotTestUnmix64((uint64_t)Index << 45) ^ FirstSeed;
    }
    Keys[0] = 0ULL;
    Keys[1] = UINT64_MAX;

    //
    // Every retry must match a single serial build on the winning seed.
    //

    Hr = PhPilotMphfCreate64(Keys, KeyCount, 1u, 1ULL + SeedStep, &Fresh);
    if (Hr != S_OK || !Fresh || Fresh->Attempts != 1ULL) {
        fprintf(stderr, "Expected a first-attempt serial reference\n");
        goto Cleanup;
    }

    if (PhPilotTestParallelRetry64(Keys, KeyCount, Fresh) != 0) {
        goto Cleanup;
    }
#ifdef PH_PILOT_TEST_WRAP_POSIX
    FailAtStart = 1u;
    if (PhPilotTestParallelRetry64(Keys, KeyCount, Fresh) != 0) {
        goto Cleanup;
    }
    FailAtStart = 2u;
    if (PhPilotTestParallelRetry64(Keys, KeyCount, Fresh) != 0) {
        goto Cleanup;
    }
#endif

    //
    // A duplicate in one shard must take precedence over retryable failures.
    //

    Keys[KeyCount - 1u] = UINT64_MAX;
    Hr = PhPilotMphfCreate64(Keys, KeyCount, 4u, 1ULL, &Table);
    if (Hr != PH_E_DUPLICATE_KEYS_DETECTED || Table != NULL) {
        fprintf(stderr, "Expected duplicate keys, got 0x%08x\n", (unsigned)Hr);
        goto Cleanup;
    }
    Failed = 0;

Cleanup:
    PhPilotMphfDestroy(Fresh);
    PhPilotMphfDestroy(Table);
    free(Keys);
    return Failed;
}

static
int
PhPilotTestParallelSolve64Workers(
    VOID
    )
{
    //
    // 16,800,000 keys supply enough shards to saturate the worker cap.
    // MaximumConcurrency = 64 exercises the full 64-worker path (63 spawned
    // threads + 1 inline worker) and multi-group affinity distribution.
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
        uint32_t ResolvedThreads;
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
        if (Table->Attempts != 1ULL) {
            fprintf(stderr, "Unexpected retry on the fixed 64-worker input\n");
            PhPilotMphfDestroy(Table);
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
        if (Table->ObservedGroupMask == 0ULL) {
            fprintf(stderr,
                    "Expected non-zero ObservedGroupMask (threads=%u)\n",
                    ConcurrencyList[ModeIndex]);
            PhPilotMphfDestroy(Table);
            free(Keys);
            return 1;
        }
        ResolvedThreads = PhPilotResolveConcurrency(ConcurrencyList[ModeIndex],
                                                    Table->NumParts);
        (VOID)ResolvedThreads;
#ifdef PH_WINDOWS
        {
            const uint64_t GuaranteedGroups =
                PhPilotComputeGuaranteedMultiGroupMask(ResolvedThreads);
            if (PhPilotTestPopcnt64(GuaranteedGroups) >= 2u &&
                (Table->ObservedGroupMask & GuaranteedGroups) !=
                    GuaranteedGroups) {
                fprintf(stderr,
                        "Expected multi-group worker placement mask 0x%llx (threads=%u, resolved=%u), observed 0x%llx\n",
                        (unsigned long long)GuaranteedGroups,
                        ConcurrencyList[ModeIndex],
                        ResolvedThreads,
                        (unsigned long long)Table->ObservedGroupMask);
                PhPilotMphfDestroy(Table);
                free(Keys);
                return 1;
            }
        }
#endif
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

#ifdef PH_WINDOWS
    if (PhPilotTestCpuSetPolicyPreservation() != 0) {
        return 1;
    }
#endif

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

    printf("PilotMphf 10M-key concurrency benchmark (%u shards, %zu iters)\n",
           PhPilotComputeNumParts(KeyCount),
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
        uint64_t LastGroupMask = 0ULL;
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
            LastGroupMask = Table->ObservedGroupMask;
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
            printf("  threads=%-2u (resolved=%-2u, shards=%u, groups=0x%llx): best=%7.2f ms (%6.2f Mkeys/s), avg=%7.2f ms (%6.2f Mkeys/s)\n",
                   ReqThreads,
                   PhPilotResolveConcurrency(ReqThreads, NumParts),
                   NumParts,
                   (unsigned long long)LastGroupMask,
                   BestMs,
                   BestMkeys,
                   AvgMs,
                   AvgMkeys);
        }
    }

#ifdef PH_WINDOWS
    {
        WORD SecondaryGroup = 0u;
        uint32_t SecondaryWeight = 0u;
        KAFFINITY SecondaryMask = 0;

        if (PhPilotFindSecondaryActiveGroup(&SecondaryGroup,
                                            &SecondaryWeight,
                                            &SecondaryMask)) {
            PH_PILOT_PINNED_BENCH_PROBE Probe;
            HANDLE ThreadHandle;

            memset(&Probe, 0, sizeof(Probe));
            Probe.TargetAffinity.Group = SecondaryGroup;
            Probe.TargetAffinity.Mask = SecondaryMask;
            Probe.Keys = Keys;
            Probe.KeyCount = KeyCount;
            Probe.Iterations = Iterations;

            ThreadHandle = CreateThread(NULL,
                                        0,
                                        PhPilotPinnedBenchThreadProc,
                                        &Probe,
                                        0,
                                        NULL);
            if (ThreadHandle != NULL) {
                WaitForSingleObject(ThreadHandle, INFINITE);
                CloseHandle(ThreadHandle);
                if (Probe.Failed != 0) {
                    free(Keys);
                    return 1;
                }
                if (Probe.PinSucceeded) {
                    printf("  threads=0  (caller pinned to Group %u [%u cores]): best=%7.2f ms (%6.2f Mkeys/s)\n",
                           (unsigned)SecondaryGroup,
                           SecondaryWeight,
                           Probe.BestMs,
                           ((double)KeyCount / 1e6) / (Probe.BestMs / 1000.0));
                }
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
    BOOLEAN QuickOnly = FALSE;

    for (ArgIndex = 1; ArgIndex < Argc; ArgIndex++) {
        if (!Argv[ArgIndex]) {
            continue;
        }
        if (strcmp(Argv[ArgIndex], "--bench-10m") == 0) {
            Bench10M = TRUE;
        } else if (strcmp(Argv[ArgIndex], "--quick") == 0) {
            QuickOnly = TRUE;
        }
    }

    if (PhPilotTestWeightedGroupSelection() != 0) {
        return 1;
    }

    if (PhPilotTestResolveConcurrencyRules() != 0) {
        return 1;
    }

    if (PhPilotTestForcedRetry64() != 0) {
        return 1;
    }

    if (QuickOnly) {
        if (PhPilotTestQuickParallelSmoke() != 0) {
            return 1;
        }
    } else {
        if (PhPilotTestShardSlices() != 0 ||
            PhPilotTestParallelSolve64Workers() != 0) {
            return 1;
        }
    }

    if (Bench10M) {
        if (PhPilotRunBenchmark10M() != 0) {
            return 1;
        }
    }

    return 0;
}

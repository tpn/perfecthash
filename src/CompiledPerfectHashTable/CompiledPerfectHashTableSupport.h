

extern
void
CphQueryPerformanceCounter(
    _Out_ PLARGE_INTEGER Count
    );

// ARM64 PMU counters are per-core. Use a dedicated pinned worker so the
// caller's complete scheduling eligibility (including processor groups) stays
// unchanged. Thread setup is outside the timed region.
typedef ULONG (CPHCALLTYPE *CPH_CYCLE_BENCHMARK_ROUTINE)(ULONG Seconds);
#if defined(_WIN32) && defined(_M_ARM64)
#ifdef __cplusplus
extern "C" {
#endif
extern ULONG __stdcall GetCurrentProcessorNumber(void);
extern uintptr_t __stdcall SetThreadAffinityMask(PVOID Thread, uintptr_t Mask);
extern PVOID __stdcall GetModuleHandleA(const char *ModuleName);
extern PVOID __stdcall GetProcAddress(PVOID Module, const char *ProcName);
extern ULONG __stdcall GetEnvironmentVariableA(const char *Name,
                                               char *Buffer,
                                               ULONG Size);
extern PVOID __stdcall GetProcessHeap(void);
extern PVOID __stdcall HeapAlloc(PVOID Heap, ULONG Flags, uintptr_t Size);
extern BOOL __stdcall HeapFree(PVOID Heap, ULONG Flags, PVOID Memory);
extern PVOID __stdcall CreateThread(PVOID Attributes, uintptr_t StackSize,
    ULONG (__stdcall *Start)(PVOID), PVOID Parameter, ULONG Flags, PULONG Id);
extern ULONG __stdcall WaitForSingleObject(PVOID Handle, ULONG Milliseconds);
extern BOOL __stdcall GetExitCodeThread(PVOID Thread, PULONG Code);
extern BOOL __stdcall CloseHandle(PVOID Handle);
#ifdef __cplusplus
}
#endif
typedef struct _CPH_GROUP_AFFINITY {
    uintptr_t Mask;
    USHORT Group;
    USHORT Reserved[3];
} CPH_GROUP_AFFINITY;
typedef struct _CPH_THREAD_POWER_THROTTLING_STATE {
    ULONG Version;
    ULONG ControlMask;
    ULONG StateMask;
} CPH_THREAD_POWER_THROTTLING_STATE;
typedef struct _CPH_SYSTEM_CPU_SET_ENTRY {
    ULONG Size;
    ULONG Type;
    ULONG Id;
    USHORT Group;
    BYTE LogicalProcessorIndex;
    BYTE CoreIndex;
    BYTE LastLevelCacheIndex;
    BYTE NumaNodeIndex;
    BYTE EfficiencyClass;
    BYTE AllFlags;
    BYTE SchedulingClass;
    BYTE Reserved[3];
    ULONGLONG AllocationTag;
} CPH_SYSTEM_CPU_SET_ENTRY;
typedef BOOL (__stdcall *PCPH_GET_THREAD_INFORMATION)(
    PVOID Thread,
    int ThreadInformationClass,
    PVOID ThreadInformation,
    ULONG ThreadInformationSize
    );
typedef BOOL (__stdcall *PCPH_SET_THREAD_INFORMATION)(
    PVOID Thread,
    int ThreadInformationClass,
    PVOID ThreadInformation,
    ULONG ThreadInformationSize
    );
typedef BOOL (__stdcall *PCPH_GET_THREAD_GROUP_AFFINITY)(
    PVOID Thread,
    CPH_GROUP_AFFINITY *GroupAffinity
    );
typedef BOOL (__stdcall *PCPH_SET_THREAD_GROUP_AFFINITY)(
    PVOID Thread,
    const CPH_GROUP_AFFINITY *GroupAffinity,
    CPH_GROUP_AFFINITY *PreviousGroupAffinity
    );
typedef BOOL (__stdcall *PCPH_GET_PROCESS_DEFAULT_CPU_SETS)(
    PVOID Process,
    ULONG *CpuSetIds,
    ULONG CpuSetIdCount,
    ULONG *RequiredIdCount
    );
typedef BOOL (__stdcall *PCPH_GET_SYSTEM_CPU_SET_INFORMATION)(
    PVOID Information,
    ULONG BufferLength,
    ULONG *ReturnedLength,
    PVOID Process,
    ULONG Flags
    );
typedef struct _CPH_CYCLE_BENCHMARK_CONTEXT {
    CPH_CYCLE_BENCHMARK_ROUTINE Routine;
    ULONG Seconds;
} CPH_CYCLE_BENCHMARK_CONTEXT;
static BOOL CphConfigureWorkerQosAndPinBestCore(void)
{
    const PVOID CurrentProcess = (PVOID)(intptr_t)-1;
    const PVOID CurrentThread = (PVOID)(intptr_t)-2;
    char EnvBuffer[16] = { 0 };
    ULONG EnvLength;
    PVOID KernelModule;
    PVOID Heap;
    PCPH_GET_THREAD_INFORMATION GetThreadInfoFn = 0;
    PCPH_SET_THREAD_INFORMATION SetThreadInfoFn = 0;
    PCPH_GET_THREAD_GROUP_AFFINITY GetGroupAffinityFn = 0;
    PCPH_SET_THREAD_GROUP_AFFINITY SetGroupAffinityFn = 0;
    PCPH_GET_PROCESS_DEFAULT_CPU_SETS GetDefaultCpuSetsFn = 0;
    PCPH_GET_SYSTEM_CPU_SET_INFORMATION GetCpuSetsFn = 0;
    CPH_THREAD_POWER_THROTTLING_STATE ThrottlingState;
    CPH_GROUP_AFFINITY CurrentAffinity;
    CPH_GROUP_AFFINITY TargetAffinity;
    ULONG StackCpuSetIds[64];
    ULONG *AllowedCpuSetIds = 0;
    ULONG AllowedCpuSetCount = 0;
    ULONG RequiredCpuSetCount = 0;
    BOOLEAN CpuSetLookupFailed = 0;
    BYTE StackBuffer[2048];
    BYTE *CpuSetBuffer = StackBuffer;
    PVOID HeapCpuSetBuffer = 0;
    ULONG ReturnedLength = 0;
    ULONG Offset;
    ULONG SetIndex;
    BOOLEAN HasBest = 0;
    BYTE BestEfficiency = 0;
    BYTE BestScheduling = 0;
    BYTE BestLogicalIndex = 0;
    ULONG FallbackProcessor;

    Heap = GetProcessHeap();
    KernelModule = GetModuleHandleA("kernel32.dll");
    if (!KernelModule) {
        KernelModule = GetModuleHandleA("KernelBase.dll");
    }
    if (KernelModule) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
        GetThreadInfoFn = (PCPH_GET_THREAD_INFORMATION)(
            GetProcAddress(KernelModule, "GetThreadInformation")
        );
        SetThreadInfoFn = (PCPH_SET_THREAD_INFORMATION)(
            GetProcAddress(KernelModule, "SetThreadInformation")
        );
        GetGroupAffinityFn = (PCPH_GET_THREAD_GROUP_AFFINITY)(
            GetProcAddress(KernelModule, "GetThreadGroupAffinity")
        );
        SetGroupAffinityFn = (PCPH_SET_THREAD_GROUP_AFFINITY)(
            GetProcAddress(KernelModule, "SetThreadGroupAffinity")
        );
        GetDefaultCpuSetsFn = (PCPH_GET_PROCESS_DEFAULT_CPU_SETS)(
            GetProcAddress(KernelModule, "GetProcessDefaultCpuSets")
        );
        GetCpuSetsFn = (PCPH_GET_SYSTEM_CPU_SET_INFORMATION)(
            GetProcAddress(KernelModule, "GetSystemCpuSetInformation")
        );
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    }

    EnvLength = GetEnvironmentVariableA("PERFECT_HASH_KEEP_OS_QOS",
                                        EnvBuffer,
                                        (ULONG)sizeof(EnvBuffer));
    if (SetThreadInfoFn &&
        !(EnvLength > 0u && !(EnvLength == 1u && EnvBuffer[0] == '0'))) {
        ThrottlingState.Version = 1u;
        ThrottlingState.ControlMask = 0u;
        ThrottlingState.StateMask = 0u;
        if (!GetThreadInfoFn ||
            !GetThreadInfoFn(CurrentThread,
                             3,
                             &ThrottlingState,
                             (ULONG)sizeof(ThrottlingState)) ||
            !((ThrottlingState.ControlMask & 1u) != 0u &&
              (ThrottlingState.StateMask & 1u) != 0u)) {
            ThrottlingState.Version = 1u;
            ThrottlingState.ControlMask = 1u;
            ThrottlingState.StateMask = 0u;
            (void)SetThreadInfoFn(CurrentThread,
                                  3,
                                  &ThrottlingState,
                                  (ULONG)sizeof(ThrottlingState));
        }
    }

    if (GetGroupAffinityFn && SetGroupAffinityFn && GetCpuSetsFn &&
        GetGroupAffinityFn(CurrentThread, &CurrentAffinity) &&
        CurrentAffinity.Mask != 0) {
        if (GetDefaultCpuSetsFn) {
            (void)GetDefaultCpuSetsFn(CurrentProcess,
                                      StackCpuSetIds,
                                      64u,
                                      &RequiredCpuSetCount);
            if (RequiredCpuSetCount > 0u) {
                if (RequiredCpuSetCount <= 64u) {
                    AllowedCpuSetIds = StackCpuSetIds;
                    AllowedCpuSetCount = RequiredCpuSetCount;
                } else {
                    AllowedCpuSetIds = (ULONG *)HeapAlloc(
                        Heap,
                        0u,
                        (uintptr_t)RequiredCpuSetCount * sizeof(ULONG)
                    );
                    if (AllowedCpuSetIds &&
                        GetDefaultCpuSetsFn(CurrentProcess,
                                            AllowedCpuSetIds,
                                            RequiredCpuSetCount,
                                            &RequiredCpuSetCount) &&
                        RequiredCpuSetCount > 0u) {
                        AllowedCpuSetCount = RequiredCpuSetCount;
                    } else {
                        CpuSetLookupFailed = 1;
                    }
                }
            }
        }

        if (!CpuSetLookupFailed &&
            !GetCpuSetsFn(CpuSetBuffer,
                          (ULONG)sizeof(StackBuffer),
                          &ReturnedLength,
                          CurrentProcess,
                          0u) &&
            ReturnedLength > (ULONG)sizeof(StackBuffer)) {
            HeapCpuSetBuffer = HeapAlloc(Heap, 0u, (uintptr_t)ReturnedLength);
            if (HeapCpuSetBuffer) {
                CpuSetBuffer = (BYTE *)HeapCpuSetBuffer;
                if (!GetCpuSetsFn(CpuSetBuffer,
                                  ReturnedLength,
                                  &ReturnedLength,
                                  CurrentProcess,
                                  0u)) {
                    ReturnedLength = 0u;
                }
            } else {
                ReturnedLength = 0u;
            }
        }

        Offset = 0u;
        while (!CpuSetLookupFailed &&
               Offset + sizeof(CPH_SYSTEM_CPU_SET_ENTRY) <= ReturnedLength) {
            const CPH_SYSTEM_CPU_SET_ENTRY *Entry =
                (const CPH_SYSTEM_CPU_SET_ENTRY *)(CpuSetBuffer + Offset);
            if (Entry->Size == 0u || Offset + Entry->Size > ReturnedLength) {
                break;
            }
            if (Entry->Type == 0u &&
                Entry->Group == CurrentAffinity.Group &&
                Entry->LogicalProcessorIndex < 64u &&
                (CurrentAffinity.Mask &
                 ((uintptr_t)1 << Entry->LogicalProcessorIndex)) != 0 &&
                ((Entry->AllFlags & 0x2u) == 0u ||
                 (Entry->AllFlags & 0x4u) != 0u)) {
                BOOLEAN PermittedBySet = 1;
                if (AllowedCpuSetCount > 0u && AllowedCpuSetIds) {
                    PermittedBySet = 0;
                    for (SetIndex = 0u;
                         SetIndex < AllowedCpuSetCount;
                         SetIndex++) {
                        if (AllowedCpuSetIds[SetIndex] == Entry->Id) {
                            PermittedBySet = 1;
                            break;
                        }
                    }
                }
                if (PermittedBySet) {
                    if (!HasBest ||
                        Entry->EfficiencyClass > BestEfficiency ||
                        (Entry->EfficiencyClass == BestEfficiency &&
                         Entry->SchedulingClass > BestScheduling) ||
                        (Entry->EfficiencyClass == BestEfficiency &&
                         Entry->SchedulingClass == BestScheduling &&
                         Entry->LogicalProcessorIndex > BestLogicalIndex)) {
                        HasBest = 1;
                        BestEfficiency = Entry->EfficiencyClass;
                        BestScheduling = Entry->SchedulingClass;
                        BestLogicalIndex = Entry->LogicalProcessorIndex;
                    }
                }
            }
            Offset += Entry->Size;
        }

        if (HeapCpuSetBuffer) {
            HeapFree(Heap, 0u, HeapCpuSetBuffer);
        }
        if (AllowedCpuSetIds && AllowedCpuSetIds != StackCpuSetIds) {
            HeapFree(Heap, 0u, AllowedCpuSetIds);
        }

        if (HasBest) {
            TargetAffinity.Mask = (uintptr_t)1 << BestLogicalIndex;
            TargetAffinity.Group = CurrentAffinity.Group;
            TargetAffinity.Reserved[0] = 0u;
            TargetAffinity.Reserved[1] = 0u;
            TargetAffinity.Reserved[2] = 0u;
            if (SetGroupAffinityFn(CurrentThread, &TargetAffinity, 0)) {
                return TRUE;
            }
        }
    }

    FallbackProcessor = GetCurrentProcessorNumber();
    if (FallbackProcessor >= 64u) {
        return FALSE;
    }
    if (!SetThreadAffinityMask(CurrentThread,
                               (uintptr_t)1 << FallbackProcessor)) {
        return FALSE;
    }
    return TRUE;
}
static ULONG __stdcall CphCycleBenchmarkWorker(PVOID Parameter)
{
    CPH_CYCLE_BENCHMARK_CONTEXT Context =
        *(CPH_CYCLE_BENCHMARK_CONTEXT *)Parameter;
    HeapFree(GetProcessHeap(), 0, Parameter);
    if (!CphConfigureWorkerQosAndPinBestCore()) {
        return (ULONG)-1;
    }
    return Context.Routine(Context.Seconds);
}
static inline ULONG CphRunCycleBenchmark(CPH_CYCLE_BENCHMARK_ROUTINE Routine,
                                         ULONG Seconds)
{
    PVOID Thread;
    ULONG Cycles = (ULONG)-1;
    CPH_CYCLE_BENCHMARK_CONTEXT *Context =
        (CPH_CYCLE_BENCHMARK_CONTEXT *)HeapAlloc(GetProcessHeap(), 0,
                                               sizeof(*Context));
    if (!Context) {
        return Cycles;
    }
    Context->Routine = Routine;
    Context->Seconds = Seconds;
    Thread = CreateThread(0, 0, CphCycleBenchmarkWorker, Context, 0, 0);
    if (!Thread) {
        HeapFree(GetProcessHeap(), 0, Context);
        return Cycles;
    }
    // The worker owns Context, including when this wait fails.
    if (WaitForSingleObject(Thread, (ULONG)-1) == 0) {
        if (!GetExitCodeThread(Thread, &Cycles)) {
            Cycles = (ULONG)-1;
        }
    }
    CloseHandle(Thread);
    return Cycles;
}
#else
static inline ULONG CphRunCycleBenchmark(CPH_CYCLE_BENCHMARK_ROUTINE Routine,
                                         ULONG Seconds)
{
    return Routine(Seconds);
}
#endif

extern volatile ULONG CtrlCPressed;

#define FOR_EACH_KEY \
    for (Index = 0, Source = KEYS; Index < NUMBER_OF_KEYS; Index++)

#ifdef _WIN32

extern
BOOLEAN
QueryPerformanceCounter(
    _Out_ PLARGE_INTEGER Count
    );

#ifndef PH_UNITY

#define CPH_MAIN() \
VOID               \
__stdcall          \
mainCRTStartup(    \
    void           \
    )

extern void ExitProcess(ULONG);
#define CPH_EXIT(Code) ExitProcess(Code)

#else

#define CPH_MAIN() \
int                \
main(              \
    int argc,      \
    char **argv    \
    )

#define CPH_EXIT(Code)    \
    return Code

#endif

#elif defined(__linux__) || defined(__APPLE__)

#include <stdio.h>

#define CPH_MAIN() \
int                \
main(              \
    int argc,      \
    char **argv    \
    )

#define CPH_EXIT(Code)    \
    printf("%d\n", Code); \
    return Code

#endif


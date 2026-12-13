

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
extern ULONG __stdcall GetLastError(void);
extern uintptr_t __stdcall SetThreadAffinityMask(PVOID Thread, uintptr_t Mask);
extern PVOID __stdcall GetModuleHandleA(const char *ModuleName);
extern PVOID __stdcall GetProcAddress(PVOID Module, const char *ProcName);
_Success_(return != 0 && return < Size)
extern ULONG __stdcall GetEnvironmentVariableA(
    _In_opt_ const char *Name,
    _Out_writes_to_opt_(Size, return + 1) char *Buffer,
    _In_ ULONG Size
    );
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
typedef struct _CPH_PROCESSOR_NUMBER {
    USHORT Group;
    BYTE Number;
    BYTE Reserved;
} CPH_PROCESSOR_NUMBER;
typedef struct _CPH_POWER_THROTTLING_STATE {
    ULONG Version;
    ULONG ControlMask;
    ULONG StateMask;
} CPH_POWER_THROTTLING_STATE;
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
typedef BOOL (__stdcall *PCPH_GET_PROCESS_INFORMATION)(
    _In_ PVOID Process,
    _In_ int ProcessInformationClass,
    _Out_writes_bytes_(ProcessInformationSize) PVOID ProcessInformation,
    _In_ ULONG ProcessInformationSize
    );
typedef BOOL (__stdcall *PCPH_SET_THREAD_INFORMATION)(
    _In_ PVOID Thread,
    _In_ int ThreadInformationClass,
    _In_reads_bytes_(ThreadInformationSize) PVOID ThreadInformation,
    _In_ ULONG ThreadInformationSize
    );
typedef BOOL (__stdcall *PCPH_GET_PROCESS_AFFINITY_MASK)(
    _In_ PVOID Process,
    _Out_ uintptr_t *ProcessAffinityMask,
    _Out_ uintptr_t *SystemAffinityMask
    );
typedef BOOL (__stdcall *PCPH_GET_PROCESS_GROUP_AFFINITY)(
    _In_ PVOID Process,
    _Inout_ USHORT *GroupCount,
    _Out_writes_(*GroupCount) USHORT *GroupArray
    );
typedef void (__stdcall *PCPH_GET_CURRENT_PROCESSOR_NUMBER_EX)(
    _Out_ CPH_PROCESSOR_NUMBER *ProcNumber
    );
typedef BOOL (__stdcall *PCPH_GET_THREAD_GROUP_AFFINITY)(
    _In_ PVOID Thread,
    _Out_ CPH_GROUP_AFFINITY *GroupAffinity
    );
typedef BOOL (__stdcall *PCPH_SET_THREAD_GROUP_AFFINITY)(
    _In_ PVOID Thread,
    _In_ const CPH_GROUP_AFFINITY *GroupAffinity,
    _Out_opt_ CPH_GROUP_AFFINITY *PreviousGroupAffinity
    );
typedef BOOL (__stdcall *PCPH_GET_THREAD_SELECTED_CPU_SETS)(
    _In_ PVOID Thread,
    _Out_writes_to_opt_(CpuSetIdCount, *RequiredIdCount) ULONG *CpuSetIds,
    _In_ ULONG CpuSetIdCount,
    _Out_ ULONG *RequiredIdCount
    );
typedef BOOL (__stdcall *PCPH_GET_PROCESS_DEFAULT_CPU_SETS)(
    _In_ PVOID Process,
    _Out_writes_to_opt_(CpuSetIdCount, *RequiredIdCount) ULONG *CpuSetIds,
    _In_ ULONG CpuSetIdCount,
    _Out_ ULONG *RequiredIdCount
    );
typedef BOOL (__stdcall *PCPH_GET_THREAD_IDEAL_PROCESSOR_EX)(
    _In_ PVOID Thread,
    _Out_ CPH_PROCESSOR_NUMBER *IdealProcessor
    );
typedef BOOL (__stdcall *PCPH_SET_THREAD_IDEAL_PROCESSOR_EX)(
    _In_ PVOID Thread,
    _In_ const CPH_PROCESSOR_NUMBER *IdealProcessor,
    _Out_opt_ CPH_PROCESSOR_NUMBER *PreviousIdealProcessor
    );
typedef BOOL (__stdcall *PCPH_GET_SYSTEM_CPU_SET_INFORMATION)(
    _Out_writes_bytes_to_opt_(BufferLength, *ReturnedLength) PVOID Information,
    _In_ ULONG BufferLength,
    _Out_ ULONG *ReturnedLength,
    _In_opt_ PVOID Process,
    _In_ ULONG Flags
    );
typedef struct _CPH_CYCLE_BENCHMARK_CONTEXT {
    CPH_CYCLE_BENCHMARK_ROUTINE Routine;
    ULONG Seconds;
} CPH_CYCLE_BENCHMARK_CONTEXT;
static
BOOL
CphConfigureWorkerQosAndPinBestCore(
    void
    )
{
    const PVOID CurrentProcess = (PVOID)(intptr_t)-1;
    const PVOID CurrentThread = (PVOID)(intptr_t)-2;
    char EnvBuffer[16] = { 0 };
    ULONG EnvLength;
    PVOID KernelModule;
    PVOID Heap;
    PCPH_GET_PROCESS_INFORMATION GetProcessInfoFn = 0;
    PCPH_SET_THREAD_INFORMATION SetThreadInfoFn = 0;
    PCPH_GET_PROCESS_AFFINITY_MASK GetProcessAffinityFn = 0;
    PCPH_GET_PROCESS_GROUP_AFFINITY GetProcessGroupsFn = 0;
    PCPH_GET_CURRENT_PROCESSOR_NUMBER_EX GetCurrentProcExFn = 0;
    PCPH_GET_THREAD_GROUP_AFFINITY GetGroupAffinityFn = 0;
    PCPH_SET_THREAD_GROUP_AFFINITY SetGroupAffinityFn = 0;
    PCPH_GET_THREAD_SELECTED_CPU_SETS GetThreadCpuSetsFn = 0;
    PCPH_GET_PROCESS_DEFAULT_CPU_SETS GetDefaultCpuSetsFn = 0;
    PCPH_GET_THREAD_IDEAL_PROCESSOR_EX GetIdealProcFn = 0;
    PCPH_SET_THREAD_IDEAL_PROCESSOR_EX SetIdealProcFn = 0;
    PCPH_GET_SYSTEM_CPU_SET_INFORMATION GetCpuSetsFn = 0;
    CPH_POWER_THROTTLING_STATE ProcessThrottling;
    CPH_POWER_THROTTLING_STATE ThreadThrottling;
    CPH_GROUP_AFFINITY CurrentAffinity;
    CPH_GROUP_AFFINITY TargetAffinity;
    CPH_PROCESSOR_NUMBER CurrentProc;
    CPH_PROCESSOR_NUMBER ProbeProc;
    CPH_PROCESSOR_NUMBER OrigIdeal;
    uintptr_t ProcessMask = 0;
    uintptr_t SystemMask = 0;
    uintptr_t FullCurrentGroupMask = 0;
    BOOLEAN SingleGroupRestricted = 0;
    BOOLEAN WorkerGroupRestricted = 0;
    BOOLEAN HaveOtherGroupProbe = 0;
    BOOLEAN HasCurrentAffinity = 0;
    BOOLEAN HasCurrentProc = 0;
    BOOLEAN CurrentProcPermitted = 0;
    BYTE CurrentProcEfficiency = 0;
    BYTE CurrentProcScheduling = 0;
    USHORT StackGroups[64];
    USHORT *AllowedGroups = 0;
    USHORT AllowedGroupCount = 0;
    USHORT RequiredGroupCount = 64u;
    ULONG StackCpuSetIds[64];
    ULONG *AllowedCpuSetIds = 0;
    ULONG AllowedCpuSetCount = 0;
    ULONG RequiredCpuSetCount = 0;
    BOOLEAN CpuSetLookupFailed = 0;
    BOOLEAN CpuSetPolicyKnown = 0;
    CPH_SYSTEM_CPU_SET_ENTRY StackBuffer[64];
    BYTE *CpuSetBuffer = (BYTE *)StackBuffer;
    PVOID HeapCpuSetBuffer = 0;
    ULONG ReturnedLength = 0;
    ULONG Offset;
    ULONG SetIndex;
    USHORT GroupIndex;
    BOOLEAN HasBest = 0;
    USHORT BestGroup = 0;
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
        GetProcessInfoFn = (PCPH_GET_PROCESS_INFORMATION)(
            GetProcAddress(KernelModule, "GetProcessInformation")
        );
        SetThreadInfoFn = (PCPH_SET_THREAD_INFORMATION)(
            GetProcAddress(KernelModule, "SetThreadInformation")
        );
        GetProcessAffinityFn = (PCPH_GET_PROCESS_AFFINITY_MASK)(
            GetProcAddress(KernelModule, "GetProcessAffinityMask")
        );
        GetProcessGroupsFn = (PCPH_GET_PROCESS_GROUP_AFFINITY)(
            GetProcAddress(KernelModule, "GetProcessGroupAffinity")
        );
        GetCurrentProcExFn = (PCPH_GET_CURRENT_PROCESSOR_NUMBER_EX)(
            GetProcAddress(KernelModule, "GetCurrentProcessorNumberEx")
        );
        GetGroupAffinityFn = (PCPH_GET_THREAD_GROUP_AFFINITY)(
            GetProcAddress(KernelModule, "GetThreadGroupAffinity")
        );
        SetGroupAffinityFn = (PCPH_SET_THREAD_GROUP_AFFINITY)(
            GetProcAddress(KernelModule, "SetThreadGroupAffinity")
        );
        GetThreadCpuSetsFn = (PCPH_GET_THREAD_SELECTED_CPU_SETS)(
            GetProcAddress(KernelModule, "GetThreadSelectedCpuSets")
        );
        GetDefaultCpuSetsFn = (PCPH_GET_PROCESS_DEFAULT_CPU_SETS)(
            GetProcAddress(KernelModule, "GetProcessDefaultCpuSets")
        );
        GetIdealProcFn = (PCPH_GET_THREAD_IDEAL_PROCESSOR_EX)(
            GetProcAddress(KernelModule, "GetThreadIdealProcessorEx")
        );
        SetIdealProcFn = (PCPH_SET_THREAD_IDEAL_PROCESSOR_EX)(
            GetProcAddress(KernelModule, "SetThreadIdealProcessorEx")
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
    if (GetProcessInfoFn && SetThreadInfoFn &&
        !(EnvLength > 0u && !(EnvLength == 1u && EnvBuffer[0] == '0'))) {
        ProcessThrottling.Version = 1u;
        ProcessThrottling.ControlMask = 0u;
        ProcessThrottling.StateMask = 0u;
        if (GetProcessInfoFn(CurrentProcess,
                             4,
                             &ProcessThrottling,
                             (ULONG)sizeof(ProcessThrottling)) &&
            !((ProcessThrottling.ControlMask & 1u) != 0u &&
              (ProcessThrottling.StateMask & 1u) != 0u)) {
            ThreadThrottling.Version = 1u;
            ThreadThrottling.ControlMask = 1u;
            ThreadThrottling.StateMask = 0u;
            (void)SetThreadInfoFn(CurrentThread,
                                  3,
                                  &ThreadThrottling,
                                  (ULONG)sizeof(ThreadThrottling));
        }
    }

    if (GetGroupAffinityFn) {
        if (GetGroupAffinityFn(CurrentThread, &CurrentAffinity) &&
            CurrentAffinity.Mask != 0) {
            HasCurrentAffinity = 1;
        } else {
            CpuSetLookupFailed = 1;
        }
    }

    if (GetProcessAffinityFn &&
        GetProcessAffinityFn(CurrentProcess, &ProcessMask, &SystemMask) &&
        ProcessMask != 0 &&
        ProcessMask != SystemMask) {
        SingleGroupRestricted = 1;
    }

    if (GetCurrentProcExFn) {
        CurrentProc.Group = 0u;
        CurrentProc.Number = 0u;
        CurrentProc.Reserved = 0u;
        GetCurrentProcExFn(&CurrentProc);
        if (CurrentProc.Number < 64u) {
            HasCurrentProc = 1;
        }
    } else if (HasCurrentAffinity) {
        FallbackProcessor = GetCurrentProcessorNumber();
        if (FallbackProcessor < 64u) {
            CurrentProc.Group = CurrentAffinity.Group;
            CurrentProc.Number = (BYTE)FallbackProcessor;
            CurrentProc.Reserved = 0u;
            HasCurrentProc = 1;
        }
    }

    if (SetGroupAffinityFn && GetCpuSetsFn &&
        (!SingleGroupRestricted || HasCurrentAffinity)) {
        if (GetProcessGroupsFn) {
            if (GetProcessGroupsFn(CurrentProcess,
                                   &RequiredGroupCount,
                                   StackGroups)) {
                if (RequiredGroupCount > 0u && RequiredGroupCount <= 64u) {
                    AllowedGroups = StackGroups;
                    AllowedGroupCount = RequiredGroupCount;
                } else if (RequiredGroupCount > 64u) {
                    CpuSetLookupFailed = 1;
                }
            } else if (GetLastError() == 122u && RequiredGroupCount > 64u) {
                AllowedGroups = (USHORT *)HeapAlloc(
                    Heap,
                    0u,
                    (uintptr_t)RequiredGroupCount * sizeof(USHORT)
                );
                if (AllowedGroups &&
                    GetProcessGroupsFn(CurrentProcess,
                                       &RequiredGroupCount,
                                       AllowedGroups) &&
                    RequiredGroupCount > 0u) {
                    AllowedGroupCount = RequiredGroupCount;
                } else {
                    CpuSetLookupFailed = 1;
                }
            } else {
                CpuSetLookupFailed = 1;
            }
        }

        if (!CpuSetLookupFailed && GetThreadCpuSetsFn) {
            RequiredCpuSetCount = 0u;
            if (GetThreadCpuSetsFn(CurrentThread,
                                   StackCpuSetIds,
                                   64u,
                                   &RequiredCpuSetCount)) {
                if (RequiredCpuSetCount > 0u) {
                    if (RequiredCpuSetCount <= 64u) {
                        AllowedCpuSetIds = StackCpuSetIds;
                        AllowedCpuSetCount = RequiredCpuSetCount;
                    } else {
                        CpuSetLookupFailed = 1;
                    }
                }
            } else if (GetLastError() == 122u && RequiredCpuSetCount > 64u) {
                AllowedCpuSetIds = (ULONG *)HeapAlloc(
                    Heap,
                    0u,
                    (uintptr_t)RequiredCpuSetCount * sizeof(ULONG)
                );
                if (AllowedCpuSetIds &&
                    GetThreadCpuSetsFn(CurrentThread,
                                       AllowedCpuSetIds,
                                       RequiredCpuSetCount,
                                       &RequiredCpuSetCount) &&
                    RequiredCpuSetCount > 0u) {
                    AllowedCpuSetCount = RequiredCpuSetCount;
                } else {
                    CpuSetLookupFailed = 1;
                }
            } else {
                CpuSetLookupFailed = 1;
            }
        }

        if (!CpuSetLookupFailed &&
            AllowedCpuSetCount == 0u &&
            GetDefaultCpuSetsFn) {
            RequiredCpuSetCount = 0u;
            if (GetDefaultCpuSetsFn(CurrentProcess,
                                    StackCpuSetIds,
                                    64u,
                                    &RequiredCpuSetCount)) {
                if (RequiredCpuSetCount > 0u) {
                    if (RequiredCpuSetCount <= 64u) {
                        AllowedCpuSetIds = StackCpuSetIds;
                        AllowedCpuSetCount = RequiredCpuSetCount;
                    } else {
                        CpuSetLookupFailed = 1;
                    }
                }
            } else if (GetLastError() == 122u && RequiredCpuSetCount > 64u) {
                /* ERROR_INSUFFICIENT_BUFFER (122) */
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
            } else {
                CpuSetLookupFailed = 1;
            }
        }

        if (!CpuSetLookupFailed &&
            !GetCpuSetsFn(CpuSetBuffer,
                          (ULONG)sizeof(StackBuffer),
                          &ReturnedLength,
                          CurrentProcess,
                          0u)) {
            if (GetLastError() == 122u &&
                ReturnedLength > (ULONG)sizeof(StackBuffer)) {
                HeapCpuSetBuffer =
                    HeapAlloc(Heap, 0u, (uintptr_t)ReturnedLength);
                if (HeapCpuSetBuffer) {
                    CpuSetBuffer = (BYTE *)HeapCpuSetBuffer;
                    if (!GetCpuSetsFn(CpuSetBuffer,
                                      ReturnedLength,
                                      &ReturnedLength,
                                      CurrentProcess,
                                      0u)) {
                        ReturnedLength = 0u;
                        CpuSetLookupFailed = 1;
                    }
                } else {
                    ReturnedLength = 0u;
                    CpuSetLookupFailed = 1;
                }
            } else {
                ReturnedLength = 0u;
                CpuSetLookupFailed = 1;
            }
        }

        if (!CpuSetLookupFailed && HasCurrentAffinity) {
            Offset = 0u;
            while (Offset + sizeof(CPH_SYSTEM_CPU_SET_ENTRY) <=
                   ReturnedLength) {
                const CPH_SYSTEM_CPU_SET_ENTRY *Entry =
                    (const CPH_SYSTEM_CPU_SET_ENTRY *)(const void *)(
                        CpuSetBuffer + Offset
                    );
                if (Entry->Size == 0u ||
                    (Entry->Size & (ULONG)(sizeof(ULONGLONG) - 1u)) != 0u ||
                    Offset + Entry->Size > ReturnedLength) {
                    break;
                }
                if (Entry->Type == 0u && Entry->LogicalProcessorIndex < 64u) {
                    if (Entry->Group == CurrentAffinity.Group) {
                        FullCurrentGroupMask |=
                            ((uintptr_t)1 << Entry->LogicalProcessorIndex);
                    } else if (!HaveOtherGroupProbe &&
                               ((Entry->AllFlags & 0x2u) == 0u ||
                                (Entry->AllFlags & 0x4u) != 0u)) {
                        BOOLEAN OtherOk = 1;
                        if (AllowedGroupCount > 0u && AllowedGroups) {
                            OtherOk = 0;
                            for (GroupIndex = 0u;
                                 GroupIndex < AllowedGroupCount;
                                 GroupIndex++) {
                                if (AllowedGroups[GroupIndex] == Entry->Group) {
                                    OtherOk = 1;
                                    break;
                                }
                            }
                        }
                        if (OtherOk &&
                            AllowedCpuSetCount > 0u &&
                            AllowedCpuSetIds) {
                            OtherOk = 0;
                            for (SetIndex = 0u;
                                 SetIndex < AllowedCpuSetCount;
                                 SetIndex++) {
                                if (AllowedCpuSetIds[SetIndex] == Entry->Id) {
                                    OtherOk = 1;
                                    break;
                                }
                            }
                        }
                        if (OtherOk) {
                            ProbeProc.Group = Entry->Group;
                            ProbeProc.Number = Entry->LogicalProcessorIndex;
                            ProbeProc.Reserved = 0u;
                            HaveOtherGroupProbe = 1;
                        }
                    }
                }
                Offset += Entry->Size;
            }

            if (FullCurrentGroupMask != 0 &&
                (CurrentAffinity.Mask & FullCurrentGroupMask) !=
                    FullCurrentGroupMask) {
                WorkerGroupRestricted = 1;
            } else if (HaveOtherGroupProbe) {
                OrigIdeal.Group = 0u;
                OrigIdeal.Number = 0u;
                OrigIdeal.Reserved = 0u;
                if (!GetIdealProcFn || !SetIdealProcFn ||
                    !GetIdealProcFn(CurrentThread, &OrigIdeal)) {
                    WorkerGroupRestricted = 1;
                } else if (OrigIdeal.Group == CurrentAffinity.Group) {
                    if (SetIdealProcFn(CurrentThread, &ProbeProc, 0)) {
                        if (!SetIdealProcFn(CurrentThread, &OrigIdeal, 0)) {
                            CpuSetLookupFailed = 1;
                        }
                    } else {
                        WorkerGroupRestricted = 1;
                    }
                }
            }
        }

        if (!CpuSetLookupFailed) {
            CpuSetPolicyKnown = 1;
        }

        Offset = 0u;
        while (!CpuSetLookupFailed &&
               Offset + sizeof(CPH_SYSTEM_CPU_SET_ENTRY) <= ReturnedLength) {
            const CPH_SYSTEM_CPU_SET_ENTRY *Entry =
                (const CPH_SYSTEM_CPU_SET_ENTRY *)(const void *)(
                    CpuSetBuffer + Offset
                );
            if (Entry->Size == 0u ||
                (Entry->Size & (ULONG)(sizeof(ULONGLONG) - 1u)) != 0u ||
                Offset + Entry->Size > ReturnedLength) {
                break;
            }
            if (Entry->Type == 0u &&
                Entry->LogicalProcessorIndex < 64u &&
                ((Entry->AllFlags & 0x2u) == 0u ||
                 (Entry->AllFlags & 0x4u) != 0u)) {
                BOOLEAN Permitted = 1;
                if (SingleGroupRestricted) {
                    if (Entry->Group != CurrentAffinity.Group ||
                        (ProcessMask &
                         ((uintptr_t)1 << Entry->LogicalProcessorIndex)) == 0) {
                        Permitted = 0;
                    }
                }
                if (Permitted && WorkerGroupRestricted) {
                    if (Entry->Group != CurrentAffinity.Group ||
                        (CurrentAffinity.Mask &
                         ((uintptr_t)1 << Entry->LogicalProcessorIndex)) == 0) {
                        Permitted = 0;
                    }
                }
                if (Permitted && AllowedGroupCount > 0u && AllowedGroups) {
                    Permitted = 0;
                    for (GroupIndex = 0u;
                         GroupIndex < AllowedGroupCount;
                         GroupIndex++) {
                        if (AllowedGroups[GroupIndex] == Entry->Group) {
                            Permitted = 1;
                            break;
                        }
                    }
                }
                if (Permitted && AllowedCpuSetCount > 0u && AllowedCpuSetIds) {
                    Permitted = 0;
                    for (SetIndex = 0u;
                         SetIndex < AllowedCpuSetCount;
                         SetIndex++) {
                        if (AllowedCpuSetIds[SetIndex] == Entry->Id) {
                            Permitted = 1;
                            break;
                        }
                    }
                }
                if (Permitted) {
                    if (HasCurrentProc &&
                        Entry->Group == CurrentProc.Group &&
                        Entry->LogicalProcessorIndex == CurrentProc.Number) {
                        CurrentProcPermitted = 1;
                        CurrentProcEfficiency = Entry->EfficiencyClass;
                        CurrentProcScheduling = Entry->SchedulingClass;
                    }
                    if (!HasBest ||
                        Entry->EfficiencyClass > BestEfficiency ||
                        (Entry->EfficiencyClass == BestEfficiency &&
                         Entry->SchedulingClass > BestScheduling) ||
                        (Entry->EfficiencyClass == BestEfficiency &&
                         Entry->SchedulingClass == BestScheduling &&
                         (Entry->Group > BestGroup ||
                          (Entry->Group == BestGroup &&
                           Entry->LogicalProcessorIndex > BestLogicalIndex)))) {
                        HasBest = 1;
                        BestGroup = Entry->Group;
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
        if (AllowedGroups && AllowedGroups != StackGroups) {
            HeapFree(Heap, 0u, AllowedGroups);
        }
        if (AllowedCpuSetIds && AllowedCpuSetIds != StackCpuSetIds) {
            HeapFree(Heap, 0u, AllowedCpuSetIds);
        }

        if (HasBest) {
            if (CurrentProcPermitted &&
                CurrentProcEfficiency == BestEfficiency &&
                CurrentProcScheduling == BestScheduling) {
                TargetAffinity.Mask = (uintptr_t)1 << CurrentProc.Number;
                TargetAffinity.Group = CurrentProc.Group;
                TargetAffinity.Reserved[0] = 0u;
                TargetAffinity.Reserved[1] = 0u;
                TargetAffinity.Reserved[2] = 0u;
                if (SetGroupAffinityFn(CurrentThread, &TargetAffinity, 0)) {
                    return TRUE;
                }
            }
            if (!CurrentProcPermitted ||
                CurrentProc.Group != BestGroup ||
                CurrentProc.Number != BestLogicalIndex) {
                TargetAffinity.Mask = (uintptr_t)1 << BestLogicalIndex;
                TargetAffinity.Group = BestGroup;
                TargetAffinity.Reserved[0] = 0u;
                TargetAffinity.Reserved[1] = 0u;
                TargetAffinity.Reserved[2] = 0u;
                if (SetGroupAffinityFn(CurrentThread, &TargetAffinity, 0)) {
                    return TRUE;
                }
            }
            return FALSE;
        }

        if (CpuSetPolicyKnown) {
            return FALSE;
        }
    }

    if (CpuSetLookupFailed) {
        return FALSE;
    }

    if (HasCurrentProc && SetGroupAffinityFn) {
        TargetAffinity.Mask = (uintptr_t)1 << CurrentProc.Number;
        TargetAffinity.Group = CurrentProc.Group;
        TargetAffinity.Reserved[0] = 0u;
        TargetAffinity.Reserved[1] = 0u;
        TargetAffinity.Reserved[2] = 0u;
        if (SetGroupAffinityFn(CurrentThread, &TargetAffinity, 0)) {
            return TRUE;
        }
    }

    if (CpuSetPolicyKnown) {
        return FALSE;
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
static
ULONG
__stdcall
CphCycleBenchmarkWorker(
    _In_ PVOID Parameter
    )
{
    CPH_CYCLE_BENCHMARK_CONTEXT Context =
        *(CPH_CYCLE_BENCHMARK_CONTEXT *)Parameter;
    HeapFree(GetProcessHeap(), 0, Parameter);
    if (!CphConfigureWorkerQosAndPinBestCore()) {
        return (ULONG)-1;
    }
    return Context.Routine(Context.Seconds);
}

static inline
ULONG
CphRunCycleBenchmark(
    _In_ CPH_CYCLE_BENCHMARK_ROUTINE Routine,
    _In_ ULONG Seconds
    )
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
static inline
ULONG
CphRunCycleBenchmark(
    _In_ CPH_CYCLE_BENCHMARK_ROUTINE Routine,
    _In_ ULONG Seconds
    )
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


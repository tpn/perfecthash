/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCliQos.h

Abstract:

    Private Windows process power-throttling helper shared by the standalone
    PerfectHashCreate and PerfectHashBulkCreate CLI executables and
    perfecthash_benchmarks. Opts out of inherited headless SSH EcoQoS
    execution-speed clamping unless the caller set PERFECT_HASH_KEEP_OS_QOS or
    explicitly requested EcoQoS on the process.

--*/

#pragma once

#ifdef PH_WINDOWS

#ifdef __cplusplus
extern "C" {
#endif

#define PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS 4
#define PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION 1u
#define PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED 0x1u

typedef struct _PH_CLI_POWER_THROTTLING_STATE {
    ULONG Version;
    ULONG ControlMask;
    ULONG StateMask;
} PH_CLI_POWER_THROTTLING_STATE, *PPH_CLI_POWER_THROTTLING_STATE;

typedef BOOL (WINAPI *PPH_CLI_GET_PROCESS_INFORMATION)(
    _In_ HANDLE Process,
    _In_ INT ProcessInformationClass,
    _Out_writes_bytes_(ProcessInformationSize) PVOID ProcessInformation,
    _In_ DWORD ProcessInformationSize
    );

typedef BOOL (WINAPI *PPH_CLI_SET_PROCESS_INFORMATION)(
    _In_ HANDLE Process,
    _In_ INT ProcessInformationClass,
    _In_reads_bytes_(ProcessInformationSize) PVOID ProcessInformation,
    _In_ DWORD ProcessInformationSize
    );

static inline
VOID
PhEnableCliExecutionSpeedHighQos(
    VOID
    )
{
    WCHAR EnvBuffer[16] = { 0 };
    DWORD EnvLength;
    HMODULE KernelModule;
    PPH_CLI_GET_PROCESS_INFORMATION GetProcessInformationFn = NULL;
    PPH_CLI_SET_PROCESS_INFORMATION SetProcessInformationFn = NULL;
    PH_CLI_POWER_THROTTLING_STATE ThrottlingState;

    EnvLength = GetEnvironmentVariableW(L"PERFECT_HASH_KEEP_OS_QOS",
                                        EnvBuffer,
                                        ARRAYSIZE(EnvBuffer));
    if (EnvLength > 0 &&
        !(EnvLength == 1 && EnvBuffer[0] == L'0')) {
        return;
    }

    KernelModule = GetModuleHandleW(L"kernel32.dll");
    if (KernelModule == NULL) {
        KernelModule = GetModuleHandleW(L"KernelBase.dll");
    }
    if (KernelModule == NULL) {
        return;
    }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
    GetProcessInformationFn = (PPH_CLI_GET_PROCESS_INFORMATION)(
        GetProcAddress(KernelModule, "GetProcessInformation")
    );
    SetProcessInformationFn = (PPH_CLI_SET_PROCESS_INFORMATION)(
        GetProcAddress(KernelModule, "SetProcessInformation")
    );
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    if (GetProcessInformationFn == NULL || SetProcessInformationFn == NULL) {
        return;
    }

    ThrottlingState.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    ThrottlingState.ControlMask = 0u;
    ThrottlingState.StateMask = 0u;

    if (GetProcessInformationFn(GetCurrentProcess(),
                                PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                                &ThrottlingState,
                                (DWORD)sizeof(ThrottlingState)) == FALSE) {
        return;
    }

    if ((ThrottlingState.ControlMask &
         PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED) != 0u &&
        (ThrottlingState.StateMask &
         PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED) != 0u) {
        return;
    }

    ThrottlingState.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    ThrottlingState.ControlMask |=
        PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    ThrottlingState.StateMask &=
        ~PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    (VOID)SetProcessInformationFn(GetCurrentProcess(),
                                  PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                                  &ThrottlingState,
                                  (DWORD)sizeof(ThrottlingState));
}

#ifdef __cplusplus
}
#endif

#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

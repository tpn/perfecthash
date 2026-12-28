/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinInject.c

Abstract:

    Same-user Windows x64 capture controller. A dedicated remote worker owns
    the LoadLibrary reference and exits only after removing the hooks.

--*/

#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))

#include "WinHookShared.h"
#include <tlhelp32.h>
#include <bcrypt.h>
#include <stdio.h>

BOOL
PhWinCanAttach(
    _In_ HANDLE Process
    );

typedef struct _PH_WIN_HOOK_CAPTURE {
    HANDLE Process;
    HANDLE Mapping;
    HANDLE Request;
    HANDLE Reply;
    HANDLE Worker;
    PPH_WIN_CONTROL Control;
    ULONG Count;
    BOOL Stopping;
} PH_WIN_HOOK_CAPTURE;

static
VOID
PhReleaseCapture(
    _In_ PPH_WIN_HOOK_CAPTURE Capture
    )
{
    if (Capture->Worker) {
        CloseHandle(Capture->Worker);
    }
    if (Capture->Control) {
        UnmapViewOfFile(Capture->Control);
    }
    if (Capture->Mapping) {
        CloseHandle(Capture->Mapping);
    }
    if (Capture->Request) {
        CloseHandle(Capture->Request);
    }
    if (Capture->Reply) {
        CloseHandle(Capture->Reply);
    }
    if (Capture->Process) {
        CloseHandle(Capture->Process);
    }
    free(Capture);
}

static
PBYTE
PhRemoteModule(
    _In_ DWORD Pid,
    _In_z_ PCWSTR Path
    )
{
    MODULEENTRY32W Entry;
    HANDLE Snapshot;
    PBYTE Base;
    ULONG Attempt;

    Base = NULL;
    for (Attempt = 0; Attempt < 8; Attempt++) {
        Snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, Pid);
        if (Snapshot != INVALID_HANDLE_VALUE) {
            Entry.dwSize = sizeof(Entry);
            if (Module32FirstW(Snapshot, &Entry)) {
                do {
                    if (!_wcsicmp(Entry.szExePath, Path)) {
                        Base = Entry.modBaseAddr;
                        break;
                    }
                } while (Module32NextW(Snapshot, &Entry));
            }
            CloseHandle(Snapshot);
            break;
        }
        if (GetLastError() != ERROR_BAD_LENGTH) {
            break;
        }
    }
    return Base;
}

//
// Resolve the module containing the actual export to account for forwarded
// kernel32 exports and different process load addresses.
//

static
LPTHREAD_START_ROUTINE
PhRemoteProcedure(
    _In_ DWORD Pid,
    _In_ PCWSTR Procedure
    )
{
    WCHAR Path[MAX_PATH];
    HMODULE Module;
    PBYTE Base;
    DWORD Length;

    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            Procedure, &Module)) {
        return NULL;
    }
    Length = GetModuleFileNameW(Module, Path, MAX_PATH);
    if (!Length || Length >= MAX_PATH) {
        return NULL;
    }
    Base = PhRemoteModule(Pid, Path);
    if (!Base) {
        return NULL;
    }
    return (LPTHREAD_START_ROUTINE)(Base + ((PBYTE)Procedure - (PBYTE)Module));
}

static
BOOL
PhRunRemote(
    _In_ HANDLE Process,
    _In_ LPTHREAD_START_ROUTINE Procedure,
    _In_ PVOID Parameter
    )
{
    HANDLE Thread;
    DWORD Wait;

    Thread = CreateRemoteThread(Process, NULL, 0, Procedure, Parameter, 0, NULL);
    if (!Thread) {
        return FALSE;
    }
    Wait = WaitForSingleObject(Thread, INFINITE);
    CloseHandle(Thread);
    return Wait == WAIT_OBJECT_0;
}

static
int32_t
PhInjectAgent(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture,
    _In_z_ const char *AgentPath,
    _In_ PPH_WIN_HANDSHAKE Names
    )
{
    WCHAR Input[MAX_PATH];
    WCHAR Path[MAX_PATH];
    DWORD Length;
    DWORD Pid;
    LPTHREAD_START_ROUTINE Load;
    LPTHREAD_START_ROUTINE Unload;
    HANDLE Process;
    HANDLE Handles[2];
    HMODULE Local;
    FARPROC Attach;
    PBYTE Remote;
    PVOID Argument;
    int32_t Result;

    Process = Capture->Process;
    Pid = GetProcessId(Process);
    Result = PH_TELEMETRY_IO_ERROR;
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, AgentPath, -1,
                             Input, MAX_PATH)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    //
    // Use one spelling for the loader and Toolhelp. The latter reports
    // long drive paths without the extended-length prefix.
    //

    Length = GetFullPathNameW(Input, MAX_PATH, Path, NULL);
    if (!Length || Length >= MAX_PATH) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    if (!wcsncmp(Path, L"\\\\?\\", 4)) {
        if (Length < 7 || Path[5] != L':') {
            return PH_TELEMETRY_INVALID_ARGUMENT;
        }
        memmove(Path, Path + 4, (Length - 3) * sizeof(WCHAR));
    }
    Length = GetLongPathNameW(Path, Path, MAX_PATH);
    if (!Length || Length >= MAX_PATH || PhRemoteModule(Pid, Path)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }

    Load = PhRemoteProcedure(Pid, (PCWSTR)LoadLibraryW);
    Unload = PhRemoteProcedure(Pid, (PCWSTR)FreeLibrary);
    if (!Load || !Unload) {
        return Result;
    }
    Local = LoadLibraryExW(Path, NULL, DONT_RESOLVE_DLL_REFERENCES);
    if (!Local) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    Attach = GetProcAddress(Local, "PhWinHookAgentAttach");
    if (!Attach) {
        FreeLibrary(Local);
        return PH_TELEMETRY_INVALID_IMAGE;
    }

    //
    // The handshake and loader path occupy the same temporary allocation
    // in sequence. Recover the full module address from the module list,
    // since a remote thread exit code is only 32 bits.
    //

    Argument = VirtualAllocEx(Process, NULL, sizeof(*Names),
                              MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!Argument) {
        FreeLibrary(Local);
        return PH_TELEMETRY_NO_MEMORY;
    }
    if (!WriteProcessMemory(Process, Argument, Path,
                            (Length + 1) * sizeof(WCHAR), NULL) ||
        !PhRunRemote(Process, Load, Argument)) {
        goto End;
    }
    Remote = PhRemoteModule(Pid, Path);
    if (!Remote) {
        goto End;
    }
    if (WriteProcessMemory(Process, Argument, Names, sizeof(*Names), NULL)) {
        LPTHREAD_START_ROUTINE Start;

        Start = (LPTHREAD_START_ROUTINE)(Remote +
                                         ((PBYTE)Attach - (PBYTE)Local));
        Capture->Worker = CreateRemoteThread(Process, NULL, 0, Start,
                                             Argument, 0, NULL);
    }
    if (!Capture->Worker) {
        PhRunRemote(Process, Unload, Remote);
        goto End;
    }
    Handles[0] = Capture->Reply;
    Handles[1] = Capture->Worker;
    if (WaitForMultipleObjects(2, Handles, FALSE, INFINITE) == WAIT_OBJECT_0) {
        Result = Capture->Control->Result;
    }
    if (Result != PH_TELEMETRY_SUCCESS) {
        WaitForSingleObject(Capture->Worker, INFINITE);
    }

End:
    VirtualFreeEx(Process, Argument, 0, MEM_RELEASE);
    FreeLibrary(Local);
    return Result;
}

int32_t
PhTelemetryStartWinLiveHookCapture(
    _In_ uint32_t Pid,
    _In_z_ const char *AgentPath,
    _In_reads_(Count) const PH_WIN_HOOK_FUNCTION *Functions,
    _In_ uint32_t Count,
    _In_ uint32_t CounterMode,
    _In_ uint32_t Granularity,
    _Out_ PPH_WIN_HOOK_CAPTURE *Capture
    )
{
    PH_WIN_HANDSHAKE Names;
    PPH_WIN_HOOK_CAPTURE Instance;
    PPH_WIN_CONTROL Control;
    ULONGLONG Nonce;
    ULONG Index;
    PBYTE Seen;
    int32_t Result;

    if (!Capture || !AgentPath || !*AgentPath || !Functions ||
        !Count || Count > PH_WIN_MAX_FUNCTIONS || CounterMode > 2 ||
        Granularity > 1 || !Pid || Pid == GetCurrentProcessId()) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    *Capture = NULL;
    Seen = (PBYTE)calloc(Count, 1);
    if (!Seen) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    for (Index = 0; Index < Count; Index++) {
        if (!Functions[Index].EntryVa || Functions[Index].Ordinal >= Count ||
            Seen[Functions[Index].Ordinal]) {
            free(Seen);
            return PH_TELEMETRY_INVALID_ARGUMENT;
        }
        Seen[Functions[Index].Ordinal] = 1;
    }
    free(Seen);

    Instance = (PPH_WIN_HOOK_CAPTURE)calloc(1, sizeof(*Instance));
    if (!Instance) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    Instance->Count = Count;
    Instance->Process = OpenProcess(PH_WIN_PROCESS_ACCESS, FALSE, Pid);
    Result = PH_TELEMETRY_IO_ERROR;
    if (!Instance->Process || !PhWinCanAttach(Instance->Process) ||
        BCryptGenRandom(NULL, (PBYTE)&Nonce, sizeof(Nonce),
                        BCRYPT_USE_SYSTEM_PREFERRED_RNG) < 0) {
        goto Error;
    }
    ZeroMemory(&Names, sizeof(Names));
    swprintf(Names.Mapping, 128, L"Local\\PerfectHashWinHook_%lu_%lu_%llx",
             GetCurrentProcessId(), (DWORD)Pid, Nonce);
    swprintf(Names.Request, 136, L"%ls_req", Names.Mapping);
    swprintf(Names.Reply, 136, L"%ls_ack", Names.Mapping);
    Instance->Mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL,
                                           PAGE_READWRITE, 0,
                                           (DWORD)PH_WIN_MAPPING_SIZE(Count),
                                           Names.Mapping);
    if (!Instance->Mapping || GetLastError() == ERROR_ALREADY_EXISTS) {
        goto Error;
    }
    Instance->Request = CreateEventW(NULL, FALSE, FALSE, Names.Request);
    Instance->Reply = CreateEventW(NULL, FALSE, FALSE, Names.Reply);
    Control = (PPH_WIN_CONTROL)MapViewOfFile(Instance->Mapping,
                                             FILE_MAP_ALL_ACCESS, 0, 0, 0);
    Instance->Control = Control;
    if (!Instance->Request || !Instance->Reply || !Control) {
        goto Error;
    }
    Control->Version = PH_WIN_HOOK_VERSION;
    Control->ControllerPid = GetCurrentProcessId();
    Control->TargetPid = Pid;
    Control->Count = Count;
    Control->Config = PH_WIN_CONFIG(CounterMode, Granularity);
    memcpy(Control + 1, Functions, Count * sizeof(*Functions));
    Result = PhInjectAgent(Instance, AgentPath, &Names);
    if (Result == PH_TELEMETRY_SUCCESS) {
        *Capture = Instance;
        return Result;
    }

Error:
    PhReleaseCapture(Instance);
    return Result;
}

int32_t
PhTelemetrySetWinLiveHookConfig(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture,
    _In_ uint32_t CounterMode,
    _In_ uint32_t Granularity
    )
{
    if (!Capture || CounterMode > 2 || Granularity > 1) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    if (Granularity && Capture->Control->ShadowStackEnabled) {
        return PH_TELEMETRY_NOT_IMPLEMENTED;
    }
    if (Capture->Stopping ||
        WaitForSingleObject(Capture->Worker, 0) != WAIT_TIMEOUT) {
        return PH_TELEMETRY_IO_ERROR;
    }
    InterlockedExchange(&Capture->Control->Config,
                        PH_WIN_CONFIG(CounterMode, Granularity));
    return PH_TELEMETRY_SUCCESS;
}

static
int32_t
PhSendCommand(
    _In_ PPH_WIN_HOOK_CAPTURE Capture,
    _In_ PH_WIN_COMMAND Command
    )
{
    HANDLE Handles[2];

    Handles[0] = Capture->Reply;
    Handles[1] = Capture->Worker;
    Capture->Control->Command = Command;
    if (!SetEvent(Capture->Request) ||
        WaitForMultipleObjects(2, Handles, FALSE, INFINITE) != WAIT_OBJECT_0) {
        return PH_TELEMETRY_IO_ERROR;
    }
    return Capture->Control->Result;
}

static
PPH_WIN_FUNCTION_DURATION
PhDurations(
    _In_ PPH_WIN_HOOK_CAPTURE Capture
    )
{
    return (PPH_WIN_FUNCTION_DURATION)(
        (PPH_WIN_HOOK_FUNCTION)(Capture->Control + 1) + Capture->Count
    );
}

int32_t
PhTelemetryPollWinLiveHookCapture(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture,
    _Out_ PPH_WIN_HOOK_STATUS Status,
    _Out_writes_(Count) uint32_t *Counts,
    _In_ uint32_t Count
    )
{
    int32_t Result;
    PULONG Banks;

    if (!Capture || !Status || !Counts || Count != Capture->Count) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    if (Capture->Stopping) {
        return PH_TELEMETRY_IO_ERROR;
    }
    Result = PhSendCommand(Capture, PhWinPoll);
    if (Result != PH_TELEMETRY_SUCCESS) {
        return Result;
    }
    *Status = Capture->Control->Status;
    Banks = (PULONG)(PhDurations(Capture) + Count);
    memcpy(Counts, Banks + (Capture->Control->RetiredBank & 1) * Count,
           Count * sizeof(*Counts));
    return PH_TELEMETRY_SUCCESS;
}

int32_t
PhTelemetryReadWinLiveHookDurations(
    _In_ PPH_WIN_HOOK_CAPTURE Capture,
    _Out_writes_(Count) PPH_WIN_FUNCTION_DURATION Durations,
    _In_ uint32_t Count
    )
{
    if (!Capture || !Durations || Count != Capture->Count) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    memcpy(Durations, PhDurations(Capture), Count * sizeof(*Durations));
    return PH_TELEMETRY_SUCCESS;
}

int32_t
PhTelemetryStopWinLiveHookCapture(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture
    )
{
    int32_t Result;

    if (!Capture) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    Capture->Stopping = TRUE;
    Result = PhSendCommand(Capture, PhWinStop);
    if (Result != PH_TELEMETRY_SUCCESS &&
        WaitForSingleObject(Capture->Worker, 0) != WAIT_OBJECT_0) {
        return Result;
    }
    WaitForSingleObject(Capture->Worker, INFINITE);
    PhReleaseCapture(Capture);
    return PH_TELEMETRY_SUCCESS;
}

#else

#include <PerfectHash/PhTelemetry.h>

int32_t
PhTelemetryStartWinLiveHookCapture(
    _In_ uint32_t Pid,
    _In_z_ const char *AgentPath,
    _In_reads_(Count) const PH_WIN_HOOK_FUNCTION *Functions,
    _In_ uint32_t Count,
    _In_ uint32_t CounterMode,
    _In_ uint32_t Granularity,
    _Out_ PPH_WIN_HOOK_CAPTURE *Capture
    )
{
    (void)Pid;
    (void)AgentPath;
    (void)Functions;
    (void)Count;
    (void)CounterMode;
    (void)Granularity;
    (void)Capture;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
}

int32_t
PhTelemetrySetWinLiveHookConfig(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture,
    _In_ uint32_t CounterMode,
    _In_ uint32_t Granularity
    )
{
    (void)Capture;
    (void)CounterMode;
    (void)Granularity;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
}

int32_t
PhTelemetryPollWinLiveHookCapture(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture,
    _Out_ PPH_WIN_HOOK_STATUS Status,
    _Out_writes_(Count) uint32_t *Counts,
    _In_ uint32_t Count
    )
{
    (void)Capture;
    (void)Status;
    (void)Counts;
    (void)Count;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
}

int32_t
PhTelemetryReadWinLiveHookDurations(
    _In_ PPH_WIN_HOOK_CAPTURE Capture,
    _Out_writes_(Count) PPH_WIN_FUNCTION_DURATION Durations,
    _In_ uint32_t Count
    )
{
    (void)Capture;
    (void)Durations;
    (void)Count;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
}

int32_t
PhTelemetryStopWinLiveHookCapture(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture
    )
{
    (void)Capture;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
}

#endif

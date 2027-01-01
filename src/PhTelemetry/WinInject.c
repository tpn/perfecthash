/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinInject.c

Abstract:

    Same-user Windows capture controller. A dedicated remote worker owns
    the LoadLibrary reference and exits only after removing the hooks.

--*/

#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__) || \
                        defined(_M_ARM64) || defined(_M_ARM64EC) || \
                        defined(__aarch64__))

#include "WinHookShared.h"
#include <tlhelp32.h>
#include <bcrypt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

BOOL
PhWinCanAttach(
    _In_ HANDLE Process
    );

typedef const MODULEENTRY32W *PCMODULEENTRY32W;
typedef const IMAGE_EXPORT_DIRECTORY *PCIMAGE_EXPORT_DIRECTORY;

struct _PH_WIN_HOOK_CAPTURE {
    HANDLE Process;
    HANDLE Mapping;
    HANDLE Request;
    HANDLE Reply;
    HANDLE Worker;
    PPH_WIN_CONTROL Control;
    ULONG Count;
    BOOL Stopping;
};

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
_Success_(return != 0)
BOOL
PhRemoteModule(
    _In_ DWORD Pid,
    _In_z_ PCWSTR Path,
    _Out_ LPMODULEENTRY32W Entry
    )
{
    HANDLE Snapshot;
    ULONG Attempt;

    for (Attempt = 0; Attempt < 8; Attempt++) {
        Snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, Pid);
        if (Snapshot != INVALID_HANDLE_VALUE) {
            Entry->dwSize = sizeof(*Entry);
            if (Module32FirstW(Snapshot, Entry)) {
                do {
                    if (!_wcsicmp(Entry->szExePath, Path) ||
                        !_wcsicmp(Entry->szModule, Path)) {
                        CloseHandle(Snapshot);
                        return TRUE;
                    }
                } while (Module32NextW(Snapshot, Entry));
            }
            CloseHandle(Snapshot);
            break;
        }
        if (GetLastError() != ERROR_BAD_LENGTH) {
            break;
        }
    }
    return FALSE;
}

//
// The ARM64X loader selects different export RVAs for native ARM64 and
// ARM64EC. Read the target's mapped export table, bounding all reads by
// the module extent from Toolhelp. Widen table arithmetic before adding.
//

static
_Success_(return != 0)
BOOL
PhReadRemote(
    _In_ HANDLE Process,
    _In_ PCMODULEENTRY32W Module,
    _In_ ULONGLONG Rva,
    _Out_writes_bytes_(Length) PVOID Buffer,
    _In_ SIZE_T Length
    )
{
    SIZE_T Read;

    return Rva < Module->modBaseSize &&
           Length <= Module->modBaseSize - Rva &&
           ReadProcessMemory(Process, Module->modBaseAddr + Rva,
                             Buffer, Length, &Read) &&
           Read == Length;
}

static
_Success_(return != 0)
BOOL
PhRemoteExportIndex(
    _In_ HANDLE Process,
    _In_ PCMODULEENTRY32W Module,
    _In_ PCIMAGE_EXPORT_DIRECTORY Exports,
    _In_z_ PCSTR Procedure,
    _Out_ PULONG Index
    )
{
    ULONG Low = 0;
    ULONG High = Exports->NumberOfNames;
    SIZE_T Length = strlen(Procedure) + 1;
    CHAR Name[257];

    if (*Procedure == '#') {
        PSTR End;
        ULONG Ordinal;

        Ordinal = strtoul(Procedure + 1, &End, 10);
        if (End == Procedure + 1 || *End || Ordinal > 0xffff ||
            Ordinal < Exports->Base) {
            return FALSE;
        }
        *Index = Ordinal - Exports->Base;
        return TRUE;
    }
    if (!Exports->AddressOfNames || !Exports->AddressOfNameOrdinals ||
        Length >= sizeof(Name)) {
        return FALSE;
    }
    while (Low < High) {
        ULONG Mid = Low + (High - Low) / 2;
        ULONG Rva;
        USHORT Ordinal;
        SIZE_T Bytes;
        INT Order;

        if (!PhReadRemote(Process, Module, Exports->AddressOfNames + 4ull * Mid,
                          &Rva, sizeof(Rva)) ||
            !Rva || Rva >= Module->modBaseSize) {
            return FALSE;
        }
        //
        // A shorter name visited during the search may end at the
        // module boundary. Require a terminator in any partial read.
        //

        Bytes = min(Length, Module->modBaseSize - Rva);
        if (!PhReadRemote(Process, Module, Rva, Name, Bytes) ||
            (Bytes < Length && !memchr(Name, 0, Bytes))) {
            return FALSE;
        }
        Name[Bytes] = 0;
        Order = strncmp(Procedure, Name, Bytes);
        if (Order < 0) {
            High = Mid;
        } else if (Order > 0) {
            Low = Mid + 1;
        } else {
            if (!PhReadRemote(Process, Module,
                              Exports->AddressOfNameOrdinals + 2ull * Mid,
                              &Ordinal, sizeof(Ordinal))) {
                return FALSE;
            }
            *Index = Ordinal;
            return TRUE;
        }
    }
    return FALSE;
}

static
LPTHREAD_START_ROUTINE
PhRemoteProcedure(
    _In_ HANDLE Process,
    _In_ PCMODULEENTRY32W Module,
    _In_z_ PCSTR Procedure,
    _In_ ULONG Depth
    )
{
    IMAGE_DOS_HEADER Dos;
    IMAGE_NT_HEADERS64 Nt;
    PIMAGE_DATA_DIRECTORY Directory;
    IMAGE_EXPORT_DIRECTORY Exports;
    ULONG Index;
    ULONG Rva;
    CHAR Forwarder[257];
    PSTR Separator;
    WCHAR Library[MAX_PATH];
    MODULEENTRY32W Next;
    ULONG Length;

    if (Depth >= 8 ||
        !PhReadRemote(Process, Module, 0, &Dos, sizeof(Dos)) ||
        Dos.e_magic != IMAGE_DOS_SIGNATURE || Dos.e_lfanew < 0 ||
        !PhReadRemote(Process, Module, (ULONG)Dos.e_lfanew, &Nt, sizeof(Nt)) ||
        Nt.Signature != IMAGE_NT_SIGNATURE ||
        Nt.FileHeader.SizeOfOptionalHeader <
            offsetof(IMAGE_OPTIONAL_HEADER64, DataDirectory) +
            sizeof(IMAGE_DATA_DIRECTORY) ||
        Nt.OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        !Nt.OptionalHeader.NumberOfRvaAndSizes) {
        return NULL;
    }
    Directory = &Nt.OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
    if (!Directory->VirtualAddress || Directory->Size < sizeof(Exports) ||
        Directory->VirtualAddress >= Module->modBaseSize ||
        Directory->Size > Module->modBaseSize - Directory->VirtualAddress ||
        !PhReadRemote(Process, Module, Directory->VirtualAddress,
                      &Exports, sizeof(Exports)) ||
        !Exports.AddressOfFunctions ||
        !PhRemoteExportIndex(Process, Module, &Exports, Procedure, &Index) ||
        Index >= Exports.NumberOfFunctions ||
        !PhReadRemote(Process, Module,
                      Exports.AddressOfFunctions + 4ull * Index,
                      &Rva, sizeof(Rva)) ||
        !Rva || Rva >= Module->modBaseSize) {
        return NULL;
    }
    if (Rva < Directory->VirtualAddress ||
        Rva - Directory->VirtualAddress >= Directory->Size) {
        return (LPTHREAD_START_ROUTINE)(Module->modBaseAddr + Rva);
    }

    //
    // An RVA inside the export directory is a forwarder string. Resolve
    // only already-loaded DLLs and bound the recursion in case of a loop.
    //

    Length = Directory->Size - (Rva - Directory->VirtualAddress);
    if (Length >= sizeof(Forwarder)) {
        Length = sizeof(Forwarder) - 1;
    }
    if (!PhReadRemote(Process, Module, Rva, Forwarder, Length) ||
        !memchr(Forwarder, 0, Length)) {
        return NULL;
    }
    Forwarder[Length] = 0;
    Separator = strrchr(Forwarder, '.');
    if (!Separator || Separator == Forwarder || !Separator[1]) {
        return NULL;
    }
    *Separator++ = 0;
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, Forwarder, -1,
                              Library, MAX_PATH - 4)) {
        return NULL;
    }
    if (!wcschr(Library, L'.')) {
        memcpy(Library + wcslen(Library), L".dll", sizeof(L".dll"));
    }
    if (!PhRemoteModule(Module->th32ProcessID, Library, &Next)) {
        return NULL;
    }
    return PhRemoteProcedure(Process, &Next, Separator, Depth + 1);
}

static
LPTHREAD_START_ROUTINE
PhKernelProcedure(
    _In_ HANDLE Process,
    _In_z_ PCSTR Procedure
    )
{
    MODULEENTRY32W Module;
    DWORD Pid = GetProcessId(Process);
    LPTHREAD_START_ROUTINE Address = NULL;

    if (PhRemoteModule(Pid, L"kernel32.dll", &Module)) {
        Address = PhRemoteProcedure(Process, &Module, Procedure, 0);
    }
    if (!Address && PhRemoteModule(Pid, L"kernelbase.dll", &Module)) {
        Address = PhRemoteProcedure(Process, &Module, Procedure, 0);
    }
    return Address;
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

    Thread = CreateRemoteThread(Process, NULL, 0, Procedure,
                                Parameter, 0, NULL);
    if (!Thread) {
        return FALSE;
    }
    Wait = WaitForSingleObject(Thread, INFINITE);
    CloseHandle(Thread);
    return Wait == WAIT_OBJECT_0;
}

static
LONG
PhInjectAgent(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture,
    _In_z_ PCSTR AgentPath,
    _In_ PCPH_WIN_HANDSHAKE Names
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
    LPTHREAD_START_ROUTINE Start;
    MODULEENTRY32W Remote;
    PVOID Argument;
    LONG Result;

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
    if (!Length || Length >= MAX_PATH || PhRemoteModule(Pid, Path, &Remote)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }

    Load = PhKernelProcedure(Process, "LoadLibraryW");
    Unload = PhKernelProcedure(Process, "FreeLibrary");
    if (!Load || !Unload) {
        return Result;
    }

    //
    // Reject a wrong DLL before the target runs its initializer. This
    // local preflight provides no address to the remote worker.
    //

    Local = LoadLibraryExW(Path, NULL, DONT_RESOLVE_DLL_REFERENCES);
    if (!Local) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    if (!GetProcAddress(Local, "PhWinHookAgentAttach")) {
        FreeLibrary(Local);
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    FreeLibrary(Local);

    //
    // The handshake and loader path occupy the same temporary allocation
    // in sequence. Recover the full module address from the module list,
    // since a remote thread exit code is only 32 bits.
    //

    Argument = VirtualAllocEx(Process, NULL, sizeof(*Names),
                              MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!Argument) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    if (!WriteProcessMemory(Process, Argument, Path,
                            (Length + 1) * sizeof(WCHAR), NULL) ||
        !PhRunRemote(Process, Load, Argument)) {
        goto End;
    }
    if (!PhRemoteModule(Pid, Path, &Remote)) {
        goto End;
    }
    Start = PhRemoteProcedure(Process, &Remote, "PhWinHookAgentAttach", 0);
    if (!Start) {
        Result = PH_TELEMETRY_INVALID_IMAGE;
    } else if (WriteProcessMemory(Process, Argument, Names,
                                  sizeof(*Names), NULL)) {
        Capture->Worker = CreateRemoteThread(Process, NULL, 0, Start,
                                             Argument, 0, NULL);
    }
    if (!Capture->Worker) {
        PhRunRemote(Process, Unload, Remote.modBaseAddr);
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
    return Result;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryStartWinLiveHookCapture(
    _In_ uint32_t Pid,
    _In_z_ const char *AgentPath,
    _In_reads_(Count) PCPH_WIN_HOOK_FUNCTION Functions,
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
    LONG Result;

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
LONG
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
    _In_ PCPH_WIN_HOOK_CAPTURE Capture
    )
{
    return (PPH_WIN_FUNCTION_DURATION)(
        (PPH_WIN_HOOK_FUNCTION)(Capture->Control + 1) + Capture->Count
    );
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryPollWinLiveHookCapture(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture,
    _Out_ PPH_WIN_HOOK_STATUS Status,
    _Out_writes_(Count) uint32_t *Counts,
    _In_ uint32_t Count
    )
{
    LONG Result;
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

_Success_(return == PH_TELEMETRY_SUCCESS)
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
    LONG Result;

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

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryStartWinLiveHookCapture(
    _In_ uint32_t Pid,
    _In_z_ const char *AgentPath,
    _In_reads_(Count) PCPH_WIN_HOOK_FUNCTION Functions,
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

_Success_(return == PH_TELEMETRY_SUCCESS)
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

_Success_(return == PH_TELEMETRY_SUCCESS)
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

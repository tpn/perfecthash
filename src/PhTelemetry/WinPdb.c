/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinPdb.c

Abstract:

    Toolhelp process snapshots, file-backed PE32+ debug directories and
    serialized DbgHelp symbol resolution at a caller-supplied image base.

--*/

#ifdef _WIN32
#include "WinHookShared.h"
#include <tlhelp32.h>
#include <dbghelp.h>
#if defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__aarch64__)
#define PH_ARM64_CONTROLLER 1
#endif
#endif
#include <stdlib.h>
#include <string.h>
#include "PhTelemetryInternal.h"

static
void
PhFreeProcessStrings(
    _In_ PCPH_WIN_PROCESS_INFO Process
    )
{
    free(Process->ImageName);
    free(Process->ExecutablePath);
}

void
PhTelemetryFreeProcesses(
    _In_reads_opt_(Count) PPH_WIN_PROCESS_INFO Processes,
    _In_ uint32_t Count
    )
{
    uint32_t Index;

    if (Processes) {
        for (Index = 0; Index < Count; Index++) {
            PhFreeProcessStrings(&Processes[Index]);
        }
        free(Processes);
    }
}

static
void
PhFreeSymbolName(
    _In_ PCPH_WIN_RESOLVED_SYMBOL Symbol
    )
{
    free(Symbol->SymbolName);
}

void
PhTelemetryFreeModuleSymbolsWin(
    _Inout_ PPH_WIN_MODULE_SYMBOLS Result
    )
{
    uint32_t Index;

    for (Index = 0; Index < Result->NumberOfSymbols; Index++) {
        PhFreeSymbolName(&Result->Symbols[Index]);
    }
    free(Result->Symbols);
    free(Result->ResolvedPdbPath);
    memset(Result, 0, sizeof(*Result));
}

#ifdef _WIN32

#define PH_PATH_CHARS 32768

typedef const PROCESSENTRY32W *PCPROCESSENTRY32W;
typedef const IMAGE_SECTION_HEADER *PCIMAGE_SECTION_HEADER;

static
PSTR
PhUtf8(
    _In_z_ PCWSTR Text
    )
{
    INT Length;
    PSTR Buffer;

    Length = WideCharToMultiByte(CP_UTF8, 0, Text, -1, NULL, 0, NULL, NULL);
    if (Length <= 0) {
        return NULL;
    }
    Buffer = malloc((SIZE_T)Length);
    if (Buffer && !WideCharToMultiByte(CP_UTF8, 0, Text, -1, Buffer, Length,
                                       NULL, NULL)) {
        free(Buffer);
        return NULL;
    }
    return Buffer;
}

static
ULONG
PhTargetArch(
    _In_ USHORT Machine
    )
{
    switch (Machine) {
        case IMAGE_FILE_MACHINE_AMD64:
            return 1;
        case IMAGE_FILE_MACHINE_ARM64:
            return 2;
        case IMAGE_FILE_MACHINE_I386:
            return 3;
        default:
            return 0;
    }
}

static
_Success_(return == PH_TELEMETRY_SUCCESS)
LONG
PhProcessImagePath(
    _In_ HANDLE Process,
    _Out_ PSTR *Path
    )
{
    DWORD Length = PH_PATH_CHARS;
    PWSTR Image;
    LONG Status = PH_TELEMETRY_SUCCESS;

    *Path = NULL;
    Image = malloc(Length * sizeof(*Image));
    if (!Image) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    if (QueryFullProcessImageNameW(Process, 0, Image, &Length)) {
        *Path = PhUtf8(Image);
        if (!*Path) {
            Status = PH_TELEMETRY_NO_MEMORY;
        }
    }
    free(Image);
    return Status;
}

static
ULONG
PhImageArch(
    _In_z_ PCSTR Path
    );

typedef struct _PH_PROCESS_MACHINE_INFO {
    USHORT ProcessMachine;
    USHORT Reserved;
    ULONG MachineAttributes;
} PH_PROCESS_MACHINE_INFO, *PPH_PROCESS_MACHINE_INFO;
typedef const PH_PROCESS_MACHINE_INFO *PCPH_PROCESS_MACHINE_INFO;

typedef
BOOL
(WINAPI *PPH_QUERY_MACHINE)(
    _In_ HANDLE Process,
    _Out_ PUSHORT ProcessMachine,
    _Out_opt_ PUSHORT NativeMachine
    );

static
ULONG
PhProcessArch(
    _In_ HANDLE Process,
    _In_opt_z_ PCSTR Path,
    _Out_ PBOOL IsNative
    )
{
    HMODULE Kernel;
    FARPROC Address;
    PPH_QUERY_MACHINE QueryMachine;
    USHORT Guest;
    USHORT Native;

    *IsNative = FALSE;
    Kernel = GetModuleHandleW(L"kernel32.dll");
    if (!Kernel) {
        return 0;
    }
    Address = GetProcAddress(Kernel, "IsWow64Process2");
    memcpy(&QueryMachine, &Address, sizeof(QueryMachine));
    if (!QueryMachine || !QueryMachine(Process, &Guest, &Native)) {
        return 0;
    }

    //
    // On ARM64, both ARM64EC and emulated x64 may report no guest.
    // Query ProcessMachineTypeInfo (9) before inspecting ambiguous images.
    // Older SDKs lack this enum.
    //

    if (!Guest && Native == IMAGE_FILE_MACHINE_ARM64) {
        PH_PROCESS_MACHINE_INFO Info;

        if (!GetProcessInformation(Process, (PROCESS_INFORMATION_CLASS)9,
                                   &Info, sizeof(Info))) {
            return 0;
        }
        if (Info.ProcessMachine == IMAGE_FILE_MACHINE_ARM64) {
            *IsNative = TRUE;
            return 2;
        }
        if (Info.MachineAttributes & 1u) {
            ULONG Arch;
            PSTR Image = NULL;

            //
            // EC and emulated x64 can both report AMD64 with UserEnabled.
            // Reuse the path from enumeration. For a new capture inspect
            // the process handle independently. Failure means unknown.
            //

            if (!Path) {
                PhProcessImagePath(Process, &Image);
                Path = Image;
            }
            Arch = Path ? PhImageArch(Path) : 0;
            free(Image);
            *IsNative = Arch == 2;
            return Arch;
        }
        return PhTargetArch(Info.ProcessMachine);
    }
    *IsNative = Guest == IMAGE_FILE_MACHINE_UNKNOWN;
    return PhTargetArch(Guest ? Guest : Native);
}

#if defined(PH_ARM64_CONTROLLER) || defined(_M_X64) || defined(__x86_64__)

typedef struct _PH_TOKEN_USER {
    TOKEN_USER User;
    BYTE Space[SECURITY_MAX_SID_SIZE];
} PH_TOKEN_USER, *PPH_TOKEN_USER;
typedef const PH_TOKEN_USER *PCPH_TOKEN_USER;

static
_Success_(return != 0)
BOOL
PhQueryUser(
    _In_ HANDLE Process,
    _Out_ PPH_TOKEN_USER User
    )
{
    HANDLE Token;
    DWORD Length;
    BOOL Success;

    if (!OpenProcessToken(Process, TOKEN_QUERY, &Token)) {
        return FALSE;
    }
    Success = GetTokenInformation(Token, TokenUser, User, sizeof(*User),
                                  &Length);
    CloseHandle(Token);
    return Success;
}

typedef
BOOL
(WINAPI *PPH_QUERY_CRITICAL)(
    _In_ HANDLE Process,
    _Out_ PBOOL Critical
    );

//
// Both enumeration and capture check the actual process handle. The
// controller also needs access to the target's Local namespace.
//

static
BOOL
PhCanAttachNative(
    _In_ HANDLE Process,
    _In_ ULONG Arch
    )
{
    PH_TOKEN_USER Current;
    PH_TOKEN_USER Target;
    DWORD Pid;
    DWORD Session;
    DWORD TargetSession;
    HMODULE Kernel;
    FARPROC Address;
    PPH_QUERY_CRITICAL QueryCritical;
    BOOL Critical;

    Kernel = GetModuleHandleW(L"kernel32.dll");
    if (!Kernel) {
        return FALSE;
    }
    Pid = GetProcessId(Process);
    Address = GetProcAddress(Kernel, "IsProcessCritical");
    memcpy(&QueryCritical, &Address, sizeof(QueryCritical));
    return Pid && Pid != GetCurrentProcessId() &&
#ifdef PH_ARM64_CONTROLLER
           Arch == 2 &&
#else
           IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) &&
           Arch == 1 &&
#endif
           ProcessIdToSessionId(GetCurrentProcessId(), &Session) &&
           ProcessIdToSessionId(Pid, &TargetSession) &&
           Session == TargetSession &&
           QueryCritical && QueryCritical(Process, &Critical) && !Critical &&
           PhQueryUser(GetCurrentProcess(), &Current) &&
           PhQueryUser(Process, &Target) &&
           EqualSid(Current.User.User.Sid, Target.User.User.Sid);
}

BOOL
PhWinCanAttach(
    _In_ HANDLE Process
    )
{
    BOOL Native;
    ULONG Arch;

    Arch = PhProcessArch(Process, NULL, &Native);
    return Native && PhCanAttachNative(Process, Arch);
}

#endif

static
LONG
PhReadProcess(
    _In_ PCPROCESSENTRY32W Entry,
    _Out_ PPH_WIN_PROCESS_INFO Info
    )
{
    HANDLE Process;
    DWORD Session;
    BOOL Native;
    LONG Status;

    memset(Info, 0, sizeof(*Info));
    Info->Pid = Entry->th32ProcessID;
    Info->ParentPid = Entry->th32ParentProcessID;
    Info->ImageName = PhUtf8(Entry->szExeFile);
    if (!Info->ImageName) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    if (ProcessIdToSessionId(Info->Pid, &Session)) {
        Info->SessionId = Session;
    }
    Process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, Info->Pid);
    if (!Process) {
        return 0;
    }
    Status = PhProcessImagePath(Process, &Info->ExecutablePath);
    if (Status) {
        CloseHandle(Process);
        return Status;
    }
    Info->TargetArch = PhProcessArch(Process, Info->ExecutablePath, &Native);
#if defined(PH_ARM64_CONTROLLER) || defined(_M_X64) || defined(__x86_64__)
    if (Native && PhCanAttachNative(Process, Info->TargetArch)) {
        HANDLE Probe;

        Probe = OpenProcess(PH_WIN_PROCESS_ACCESS, FALSE, Info->Pid);
        if (Probe) {
            Info->IsAttachable = 1;
            CloseHandle(Probe);
        }
    }
#endif
    CloseHandle(Process);
    return 0;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryEnumProcesses(
    _Out_ PPH_WIN_PROCESS_INFO *Processes,
    _Out_ uint32_t *Count
    )
{
    PPH_WIN_PROCESS_INFO List = NULL;
    PPH_WIN_PROCESS_INFO Next;
    ULONG Capacity = 0;
    ULONG Used = 0;
    PROCESSENTRY32W Entry;
    HANDLE Snapshot;
    LONG Status = PH_TELEMETRY_IO_ERROR;

    if (!Processes || !Count) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    *Processes = NULL;
    *Count = 0;
    Snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (Snapshot == INVALID_HANDLE_VALUE) {
        return Status;
    }
    Entry.dwSize = sizeof(Entry);
    if (Process32FirstW(Snapshot, &Entry)) {
        do {
            if (Used == Capacity) {
                Capacity = Capacity ? Capacity * 2 : 256;
                Next = realloc(List, sizeof(*List) * Capacity);
                if (!Next) {
                    Status = PH_TELEMETRY_NO_MEMORY;
                    break;
                }
                List = Next;
            }
            Status = PhReadProcess(&Entry, &List[Used++]);
            if (Status) {
                break;
            }
        } while (Process32NextW(Snapshot, &Entry));
        if (!Status && GetLastError() != ERROR_NO_MORE_FILES) {
            Status = PH_TELEMETRY_IO_ERROR;
        }
    }
    CloseHandle(Snapshot);
    if (Status) {
        PhTelemetryFreeProcesses(List, Used);
        return Status;
    }
    *Processes = List;
    *Count = Used;
    return 0;
}

//
// File mappings use raw section offsets. Read fixed records with memcpy
// so truncated or unaligned input cannot cause an unaligned structure load.
//

typedef struct _PH_PE_IMAGE {
    PCBYTE Data;
    SIZE_T Size;
    IMAGE_NT_HEADERS64 Nt;
    IMAGE_SECTION_HEADER Sections[96];
    GUID Guid;
    PCBYTE CodeMap;
    ULONG CodeMapCount;
    PCBYTE Pdata;
    PPH_PE_DEBUG_INFO Info;
} PH_PE_IMAGE, *PPH_PE_IMAGE;
typedef const PH_PE_IMAGE *PCPH_PE_IMAGE;

static
PCBYTE
PhRaw(
    _In_ PCPH_PE_IMAGE Pe,
    _In_ ULONGLONG Offset,
    _In_ ULONGLONG Length
    )
{
    if (Offset > Pe->Size || Length > Pe->Size - Offset) {
        return NULL;
    }
    return Pe->Data + (SIZE_T)Offset;
}

static
_Success_(return != NULL)
PCBYTE
PhSectionData(
    _In_ PCPH_PE_IMAGE Pe,
    _In_ ULONG Rva,
    _In_ ULONGLONG Length,
    _In_ ULONG Flags,
    _Out_opt_ PULONG Remaining
    )
{
    USHORT Index;

    for (Index = 0; Index < Pe->Nt.FileHeader.NumberOfSections; Index++) {
        PCIMAGE_SECTION_HEADER Section;
        ULONG Size;
        ULONG Offset;

        Section = &Pe->Sections[Index];
        if (Rva < Section->VirtualAddress ||
            (Section->Characteristics & Flags) != Flags) {
            continue;
        }
        Size = Section->SizeOfRawData;
        if (Section->Misc.VirtualSize && Section->Misc.VirtualSize < Size) {
            Size = Section->Misc.VirtualSize;
        }
        Offset = Rva - Section->VirtualAddress;
        if (Offset >= Size || Length > Size - Offset) {
            continue;
        }
        if (Remaining) {
            *Remaining = Size - Offset;
        }
        return Pe->Data + Section->PointerToRawData + Offset;
    }
    return NULL;
}

typedef struct _PH_CHPE_CODE_RANGE {
    ULONG StartAndType;
    ULONG Length;
} PH_CHPE_CODE_RANGE, *PPH_CHPE_CODE_RANGE;
typedef const PH_CHPE_CODE_RANGE *PCPH_CHPE_CODE_RANGE;

//
// CHPEv2 entries are sorted by RVA. Check the entire extent, including
// functions whose first instruction is in one range and last in another.
// Unknown-length exports and PDB names still require a valid entry point.
//

static
BOOL
PhInCodeMap(
    _In_ PCPH_PE_IMAGE Pe,
    _In_ ULONG Rva,
    _In_ ULONG Size
    )
{
    ULONG Low = 0;
    ULONG High = Pe->CodeMapCount;

    while (Low < High) {
        ULONG Index = Low + (High - Low) / 2;
        PH_CHPE_CODE_RANGE Range;
        ULONG Start;
        ULONG Type;

        memcpy(&Range, Pe->CodeMap + Index * sizeof(Range), sizeof(Range));
        Start = Range.StartAndType & ~3u;
        Type = Range.StartAndType & 3u;
        if (Rva < Start) {
            High = Index;
        } else if (Rva - Start >= Range.Length) {
            Low = Index + 1;
        } else {
            return (Pe->Info->TargetArch == 2 ? Type <= 1 : Type == 2) &&
                   Size <= Range.Length - (Rva - Start);
        }
    }
    return FALSE;
}

//
// An ARM64EC PE32+ image has an AMD64 file header. Its load configuration
// contains a VA at byte 200. Read the fixed CHPEv2 prefix
// directly so the reader also builds with SDKs predating ARM64EC.
//

static
LONG
PhReadHybridMetadata(
    _Inout_ PPH_PE_IMAGE Pe
    )
{
    PIMAGE_OPTIONAL_HEADER64 Optional = &Pe->Nt.OptionalHeader;
    PIMAGE_DATA_DIRECTORY Config;
    PCBYTE Data;
    ULONGLONG Address;
    ULONG Words[18];
    ULONG Index;
    ULONG PreviousEnd = 0;
#if !defined(PH_ARM64_CONTROLLER) && (defined(_M_X64) || defined(__x86_64__))
    PCBYTE Redirects = NULL;
    ULONG Redirect = 0;
#endif

    if (Pe->Nt.FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 ||
        Optional->NumberOfRvaAndSizes <= IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG) {
        return 0;
    }
    Config = &Optional->DataDirectory[IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG];
    if (Config->Size < 208) {
        return 0;
    }
    Data = PhSectionData(Pe, Config->VirtualAddress, 208, 0, NULL);
    if (!Data) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    memcpy(&Address, Data + 200, sizeof(Address));
    if (!Address) {
        return 0;
    }
    if (Address < Optional->ImageBase ||
        Address - Optional->ImageBase >= Optional->SizeOfImage) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    Data = PhSectionData(Pe, (ULONG)(Address - Optional->ImageBase),
                         sizeof(Words), 0, NULL);
    if (!Data) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    memcpy(Words, Data, sizeof(Words));
    if (Words[0] != 2 || !Words[1] || !Words[2] || !Words[16] ||
        Words[17] < 8 || Words[17] % 8) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    Pe->CodeMapCount = Words[2];
    Pe->CodeMap = PhSectionData(Pe, Words[1], Words[2] * 8ull, 0, NULL);
    Data = PhSectionData(Pe, Words[16], Words[17], 0, NULL);
    if (!Pe->CodeMap || !Data) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    for (Index = 0; Index < Pe->CodeMapCount; Index++) {
        PH_CHPE_CODE_RANGE Range;
        ULONG Start;

        memcpy(&Range, Pe->CodeMap + Index * sizeof(Range), sizeof(Range));
        Start = Range.StartAndType & ~3u;
        if (Start < PreviousEnd || Start >= Optional->SizeOfImage ||
            Range.Length > Optional->SizeOfImage - Start) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        PreviousEnd = Start + Range.Length;
    }

#if !defined(PH_ARM64_CONTROLLER) && (defined(_M_X64) || defined(__x86_64__))
    //
    // Keep the x64 view for mixed images with actual x64 unwind ranges.
    // Fast-forward export thunks can have their own unwind records.
    // Walk the sorted {Source, Destination} redirects alongside .pdata.
    //

    if (Words[13]) {
        Redirects = PhSectionData(Pe, Words[4], Words[13] * 8ull, 0, NULL);
        if (!Redirects) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
    }
    for (Index = 0; Index < Pe->Info->PdataCount; Index++) {
        ULONG Bounds[2];
        ULONG Source = 0;

        memcpy(Bounds, Pe->Pdata + Index * 12ull, sizeof(Bounds));
        if (Bounds[1] <= Bounds[0] ||
            !PhInCodeMap(Pe, Bounds[0], Bounds[1] - Bounds[0])) {
            continue;
        }
        while (Redirect < Words[13]) {
            memcpy(&Source, Redirects + Redirect * 8ull, sizeof(Source));
            if (Source >= Bounds[0]) {
                break;
            }
            Redirect++;
        }
        if (Redirect == Words[13] || Source != Bounds[0]) {
            return 0;
        }
    }
#endif

    Pe->Info->TargetArch = 2;
    Pe->Info->PdataCount = Words[17] / 8;
    Pe->Pdata = Data;
    return 0;
}

static
LONG
PhReadCodeView(
    _Inout_ PPH_PE_IMAGE Pe,
    _In_reads_bytes_(Size) PCBYTE Data,
    _In_ ULONG Size
    )
{
    IMAGE_DEBUG_DIRECTORY Entry;
    PPH_PE_DEBUG_INFO Info = Pe->Info;
    PCBYTE Record;
    PCBYTE End;
    PCBYTE Path;
    LPGUID Guid = &Pe->Guid;
    SIZE_T Length;

    if (Size % sizeof(Entry)) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    for (; Size; Data += sizeof(Entry), Size -= sizeof(Entry)) {
        memcpy(&Entry, Data, sizeof(Entry));
        if (Entry.Type != IMAGE_DEBUG_TYPE_CODEVIEW) {
            continue;
        }
        if (Entry.PointerToRawData) {
            Record = PhRaw(Pe, Entry.PointerToRawData, Entry.SizeOfData);
        } else {
            Record = PhSectionData(Pe, Entry.AddressOfRawData,
                                   Entry.SizeOfData, 0, NULL);
        }
        if (!Record || Entry.SizeOfData < 4) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        if (memcmp(Record, "RSDS", 4)) {
            continue;
        }
        if (Entry.SizeOfData < 25) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        End = memchr(Record + 24, 0, Entry.SizeOfData - 24);
        if (!End) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        //
        // Some linkers use a local code page for the build directory.
        // Keep a usable UTF-8 basename for adjacent and configured searches.
        // An undecodable basename still permits PE-only and manual lookup.
        //

        Path = Record + 24;
        if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                 (PCSTR)Path, -1, NULL, 0)) {
            Path = End;
            while (Path > Record + 24 && Path[-1] != '\\' && Path[-1] != '/') {
                Path--;
            }
            if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                     (PCSTR)Path, -1, NULL, 0)) {
                Path = End;
            }
        }
        Length = (SIZE_T)(End - Path) + 1;
        if (Length > sizeof(Info->EmbeddedPdbPath)) {
            return PH_TELEMETRY_OVERFLOW;
        }
        memcpy(Info->EmbeddedPdbPath, Path, Length);
        memcpy(Guid, Record + 4, sizeof(*Guid));
        memcpy(&Info->CodeViewAge, Record + 20, 4);
        snprintf(Info->CodeViewGuid, sizeof(Info->CodeViewGuid),
                 "%08lX%04X%04X%02X%02X%02X%02X%02X%02X%02X%02X",
                 Guid->Data1, Guid->Data2, Guid->Data3, Guid->Data4[0],
                 Guid->Data4[1], Guid->Data4[2], Guid->Data4[3],
                 Guid->Data4[4], Guid->Data4[5], Guid->Data4[6],
                 Guid->Data4[7]);
        snprintf(Info->BuildId, sizeof(Info->BuildId), "%s%u",
                 Info->CodeViewGuid, Info->CodeViewAge);
        break;
    }
    return 0;
}

static
LONG
PhParsePe(
    _Inout_ PPH_PE_IMAGE Pe,
    _In_ BOOL ArchOnly
    )
{
    IMAGE_DOS_HEADER Dos;
    PIMAGE_FILE_HEADER Header = &Pe->Nt.FileHeader;
    PIMAGE_OPTIONAL_HEADER64 Optional = &Pe->Nt.OptionalHeader;
    PPH_PE_DEBUG_INFO Info = Pe->Info;
    PIMAGE_DATA_DIRECTORY Directory;
    IMAGE_EXPORT_DIRECTORY Exports;
    PCBYTE Bytes;
    SIZE_T Count;
    USHORT Index;
    ULONG EntrySize;

    if (Pe->Size < sizeof(Dos)) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    memcpy(&Dos, Pe->Data, sizeof(Dos));
    if (Dos.e_magic != IMAGE_DOS_SIGNATURE || Dos.e_lfanew < 0) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    Count = offsetof(IMAGE_NT_HEADERS64, OptionalHeader);
    Bytes = PhRaw(Pe, (ULONG)Dos.e_lfanew, Count);
    if (!Bytes) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    memcpy(&Pe->Nt, Bytes, Count);
    if (Pe->Nt.Signature != IMAGE_NT_SIGNATURE ||
        !Header->NumberOfSections ||
        Header->NumberOfSections > ARRAYSIZE(Pe->Sections)) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    Count = Header->SizeOfOptionalHeader;
    Bytes = PhRaw(Pe, (ULONGLONG)Dos.e_lfanew +
                  offsetof(IMAGE_NT_HEADERS64, OptionalHeader), Count);
    if (!Bytes || Count < offsetof(IMAGE_OPTIONAL_HEADER64, DataDirectory)) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    memset(Optional, 0, sizeof(*Optional));
    memcpy(Optional, Bytes,
           Count < sizeof(*Optional) ? Count : sizeof(*Optional));
    if (Optional->Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        !Optional->SizeOfImage ||
        Optional->NumberOfRvaAndSizes > IMAGE_NUMBEROF_DIRECTORY_ENTRIES ||
        Optional->NumberOfRvaAndSizes * sizeof(IMAGE_DATA_DIRECTORY) >
            Count - offsetof(IMAGE_OPTIONAL_HEADER64, DataDirectory)) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    Count = Header->NumberOfSections * sizeof(Pe->Sections[0]);
    Bytes = PhRaw(Pe, (ULONGLONG)Dos.e_lfanew +
                  offsetof(IMAGE_NT_HEADERS64, OptionalHeader) +
                  Header->SizeOfOptionalHeader, Count);
    if (!Bytes) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    memcpy(Pe->Sections, Bytes, Count);
    Info->TargetArch = PhTargetArch(Header->Machine);
    Info->SizeOfImage = Optional->SizeOfImage;
    Pe->CodeMap = NULL;
    Pe->CodeMapCount = 0;
    Pe->Pdata = NULL;
    for (Index = 0; Index < Header->NumberOfSections; Index++) {
        PCIMAGE_SECTION_HEADER Section = &Pe->Sections[Index];
        ULONG Length = Section->Misc.VirtualSize;

        if (!Length) {
            Length = Section->SizeOfRawData;
        }
        if (Section->VirtualAddress > Info->SizeOfImage ||
            Length > Info->SizeOfImage - Section->VirtualAddress ||
            !PhRaw(Pe, Section->PointerToRawData, Section->SizeOfRawData)) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
    }
    //
    // A process query on ARM64 needs the hybrid view even when the
    // controller runs under emulation. Leave the x64 unwind count zero
    // here. Only offline symbol resolution selects the x64 view from it.
    //

    if (ArchOnly) {
        return PhReadHybridMetadata(Pe);
    }
    for (Index = 0; Index < IMAGE_NUMBEROF_DIRECTORY_ENTRIES; Index++) {
        Directory = &Optional->DataDirectory[Index];
        if (Index >= Optional->NumberOfRvaAndSizes) {
            Directory->Size = 0;
        }
        if (!Directory->Size || (Index != IMAGE_DIRECTORY_ENTRY_EXCEPTION &&
                                 Index != IMAGE_DIRECTORY_ENTRY_EXPORT &&
                                 Index != IMAGE_DIRECTORY_ENTRY_DEBUG)) {
            continue;
        }
        Bytes = PhSectionData(Pe, Directory->VirtualAddress,
                              Directory->Size, 0, NULL);
        if (!Bytes) {
            return PH_TELEMETRY_INVALID_IMAGE;
        }
        if (Index == IMAGE_DIRECTORY_ENTRY_EXCEPTION) {
            EntrySize = Info->TargetArch == 2 ? 8 : 12;
            if (Directory->Size % EntrySize) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
            Pe->Pdata = Bytes;
            Info->PdataCount = Directory->Size / EntrySize;
        } else if (Index == IMAGE_DIRECTORY_ENTRY_EXPORT) {
            if (Directory->Size < sizeof(Exports)) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
            memcpy(&Exports, Bytes, sizeof(Exports));
            Info->ExportCount = Exports.NumberOfFunctions;
        } else {
            LONG Status = PhReadCodeView(Pe, Bytes, Directory->Size);

            if (Status) {
                return Status;
            }
        }
    }
    return PhReadHybridMetadata(Pe);
}

static
_Success_(return == PH_TELEMETRY_SUCCESS)
LONG
PhOpenPe(
    _In_z_ PCSTR Path,
    _In_ BOOL ArchOnly,
    _Out_ PPH_PE_IMAGE Pe,
    _Out_ PPH_PE_DEBUG_INFO Info
    )
{
    PCVOID Base;
    LONG Status;

    if (!Path || !*Path || !Info) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    memset(Pe, 0, sizeof(*Pe));
    memset(Info, 0, sizeof(*Info));
    Status = PhMapFile(Path, &Base, &Pe->Size);
    if (Status) {
        return Status;
    }
    Pe->Data = Base;
    Pe->Info = Info;
    Status = PhParsePe(Pe, ArchOnly);
    if (Status) {
        PhUnmapFile(Base, Pe->Size);
    }
    return Status;
}

static
ULONG
PhImageArch(
    _In_z_ PCSTR Path
    )
{
    PH_PE_IMAGE Pe;
    PPH_PE_DEBUG_INFO Info;
    ULONG Arch = 0;

    Info = malloc(sizeof(*Info));
    if (!Info) {
        return 0;
    }
    if (!PhOpenPe(Path, TRUE, &Pe, Info)) {
        Arch = Info->TargetArch;
        PhUnmapFile(Pe.Data, Pe.Size);
    }
    free(Info);
    return Arch;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryInspectPeDebugInfo(
    _In_z_ const char *Path,
    _Out_ PPH_PE_DEBUG_INFO Info
    )
{
    PH_PE_IMAGE Pe;
    LONG Status;

    Status = PhOpenPe(Path, FALSE, &Pe, Info);
    if (!Status) {
        PhUnmapFile(Pe.Data, Pe.Size);
    }
    return Status;
}

//
// Sort by entry RVA, then take the first size and first name. This keeps
// unwind bounds and prefers decorated link names over export aliases.
// Keep unclassified publics last so they can only annotate known RVAs.
//

typedef enum _PH_SYMBOL_SOURCE {
    PhUnwindRange,
    PhPdbLinkName,
    PhPdbFunctionName,
    PhExportName,
    PhPdbPublicAlias
} PH_SYMBOL_SOURCE;

typedef struct _PH_CANDIDATE {
    PH_WIN_RESOLVED_SYMBOL Symbol;
    PH_SYMBOL_SOURCE Source;
} PH_CANDIDATE, *PPH_CANDIDATE;
typedef const PH_CANDIDATE *PCPH_CANDIDATE;

typedef struct _PH_SYMBOL_TABLE {
    PPH_PE_IMAGE Pe;
    DWORD64 BaseVa;
    PPH_CANDIDATE Candidates;
    ULONG Count;
    ULONG Capacity;
    LONG Error;
} PH_SYMBOL_TABLE, *PPH_SYMBOL_TABLE;
typedef const PH_SYMBOL_TABLE *PCPH_SYMBOL_TABLE;

static
LONG
PhAddCandidate(
    _Inout_ PPH_SYMBOL_TABLE Table,
    _In_ ULONG Rva,
    _In_ ULONG Size,
    _In_ PH_SYMBOL_SOURCE Source,
    _In_opt_ PSTR Name
    )
{
    PPH_CANDIDATE Next;
    ULONG Capacity;

    if (!PhSectionData(Table->Pe, Rva, Size ? Size : 1,
                       IMAGE_SCN_MEM_EXECUTE, NULL) ||
        (Table->Pe->CodeMap && !PhInCodeMap(Table->Pe, Rva, Size))) {
        free(Name);
        return 0;
    }
    if (Table->Count == Table->Capacity) {
        Capacity = Table->Capacity ? Table->Capacity * 2 : 512;
        if (!Capacity ||
            sizeof(*Next) * Capacity / sizeof(*Next) != Capacity) {
            free(Name);
            return PH_TELEMETRY_OVERFLOW;
        }
        Next = realloc(Table->Candidates, sizeof(*Next) * Capacity);
        if (!Next) {
            free(Name);
            return PH_TELEMETRY_NO_MEMORY;
        }
        Table->Capacity = Capacity;
        Table->Candidates = Next;
    }
    Next = &Table->Candidates[Table->Count++];
    Next->Source = Source;
    Next->Symbol.Rva = Rva;
    Next->Symbol.ByteSize = Size;
    Next->Symbol.SymbolName = Name;
    return 0;
}

static
INT
PhCompareCandidates(
    _In_ PCVOID Left,
    _In_ PCVOID Right
    )
{
    PCPH_CANDIDATE First = Left;
    PCPH_CANDIDATE Second = Right;

    if (First->Symbol.Rva != Second->Symbol.Rva) {
        return First->Symbol.Rva < Second->Symbol.Rva ? -1 : 1;
    }
    if (First->Source != Second->Source) {
        return (INT)First->Source - (INT)Second->Source;
    }
    return strcmp(First->Symbol.SymbolName ? First->Symbol.SymbolName : "",
                  Second->Symbol.SymbolName ? Second->Symbol.SymbolName : "");
}

static
LONG
PhMergeSymbols(
    _Inout_ PPH_SYMBOL_TABLE Table,
    _Inout_ PPH_WIN_MODULE_SYMBOLS Result
    )
{
    ULONG Index;
    PPH_WIN_RESOLVED_SYMBOL Current = NULL;

    if (!Table->Count) {
        return 0;
    }
    Result->Symbols = calloc(Table->Count, sizeof(*Current));
    if (!Result->Symbols) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    qsort(Table->Candidates, Table->Count, sizeof(PH_CANDIDATE),
          PhCompareCandidates);
    for (Index = 0; Index < Table->Count; Index++) {
        PPH_CANDIDATE Candidate = &Table->Candidates[Index];
        PPH_WIN_RESOLVED_SYMBOL Item = &Candidate->Symbol;
        BOOL Alias = Candidate->Source == PhPdbPublicAlias;

        if (!Current || Current->Rva != Item->Rva) {
            if (Alias) {
                continue;
            }
            Current = &Result->Symbols[Result->NumberOfSymbols++];
            Current->Rva = Item->Rva;
        }
        if (!Current->ByteSize) {
            Current->ByteSize = Item->ByteSize;
        }
        if (!Current->SymbolName ||
            (Alias && Item->SymbolName[0] == '?' &&
             Current->SymbolName[0] != '?')) {
            free(Current->SymbolName);
            Current->SymbolName = Item->SymbolName;
            Item->SymbolName = NULL;
        }
    }
    return 0;
}

static
LONG
PhUnwindSymbols(
    _Inout_ PPH_SYMBOL_TABLE Table
    )
{
    PPH_PE_IMAGE Pe = Table->Pe;
    PCBYTE Data = Pe->Pdata;
    ULONG Index;
    BOOL Arm = Pe->Info->TargetArch == 2;

    for (Index = 0; Index < Pe->Info->PdataCount; Index++) {
        ULONG Rva;
        ULONG Word;
        ULONG Size;
        LONG Status;

        memcpy(&Rva, Data, 4);
        memcpy(&Word, Data + 4, 4);
        Data += Arm ? 8 : 12;
        if (!Arm) {
            Size = Word > Rva ? Word - Rva : 0;
        } else if (!(Word & 3)) {
            PCBYTE Unwind = PhSectionData(Pe, Word, 4, 0, NULL);

            if (!Unwind) {
                continue;
            }
            memcpy(&Word, Unwind, 4);
            Size = (Word & 0x3ffff) * 4;
        } else if ((Word & 3) != 3) {
            Size = ((Word >> 2) & 0x7ff) * 4;
        } else {
            continue;
        }
        if (Size) {
            Status = PhAddCandidate(Table, Rva, Size, PhUnwindRange, NULL);
            if (Status) {
                return Status;
            }
        }
    }
    return 0;
}

static
LONG
PhExportSymbols(
    _Inout_ PPH_SYMBOL_TABLE Table
    )
{
    PPH_PE_IMAGE Pe = Table->Pe;
    PIMAGE_DATA_DIRECTORY Directory;
    IMAGE_EXPORT_DIRECTORY Exports;
    PCBYTE Data;
    PCBYTE Functions;
    PCBYTE Ordinals;
    PCBYTE Names;
    ULONGLONG Index;

    Directory = &Pe->Nt.OptionalHeader.DataDirectory[
        IMAGE_DIRECTORY_ENTRY_EXPORT
    ];
    if (!Directory->Size) {
        return 0;
    }
    Data = PhSectionData(Pe, Directory->VirtualAddress,
                         Directory->Size, 0, NULL);
    if (!Data || Directory->Size < sizeof(Exports)) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }
    memcpy(&Exports, Data, sizeof(Exports));
    Functions = PhSectionData(Pe, Exports.AddressOfFunctions,
                              Exports.NumberOfFunctions * 4ull, 0, NULL);
    Names = PhSectionData(Pe, Exports.AddressOfNames,
                          Exports.NumberOfNames * 4ull, 0, NULL);
    Ordinals = PhSectionData(Pe, Exports.AddressOfNameOrdinals,
                             Exports.NumberOfNames * 2ull, 0, NULL);
    if ((Exports.NumberOfFunctions && !Functions) ||
        (Exports.NumberOfNames && (!Names || !Ordinals))) {
        return PH_TELEMETRY_INVALID_IMAGE;
    }

    //
    // Also enumerate ordinal-only exports. Duplicates coalesce by RVA.
    //

    for (Index = 0; Index < (ULONGLONG)Exports.NumberOfNames +
                            Exports.NumberOfFunctions; Index++) {
        ULONG Slot;
        ULONG Rva;
        PSTR Name = NULL;
        LONG Status;

        if (Index < Exports.NumberOfNames) {
            USHORT Ordinal;

            memcpy(&Ordinal, Ordinals + Index * 2, 2);
            Slot = Ordinal;
            if (Slot >= Exports.NumberOfFunctions) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
        } else {
            Slot = (ULONG)(Index - Exports.NumberOfNames);
        }
        memcpy(&Rva, Functions + Slot * 4, 4);
        if (!Rva || (Rva >= Directory->VirtualAddress &&
                     Rva - Directory->VirtualAddress < Directory->Size)) {
            continue;
        }
        if (Index < Exports.NumberOfNames) {
            ULONG NameRva;
            ULONG Remaining;
            PCSTR Text;

            memcpy(&NameRva, Names + Index * 4, 4);
            Text = (PCSTR)PhSectionData(Pe, NameRva, 1, 0, &Remaining);
            if (!Text || !memchr(Text, 0, Remaining)) {
                return PH_TELEMETRY_INVALID_IMAGE;
            }
            Name = _strdup(Text);
            if (!Name) {
                return PH_TELEMETRY_NO_MEMORY;
            }
        }
        Status = PhAddCandidate(Table, Rva, 0, PhExportName, Name);
        if (Status) {
            return Status;
        }
    }
    return 0;
}

static
BOOL
CALLBACK
PhCollectSymbol(
    _In_ PSYMBOL_INFOW Symbol,
    _In_ ULONG Size,
    _Inout_ PVOID Context
    )
{
    PPH_SYMBOL_TABLE Table = Context;
    PSTR Name;
    PH_SYMBOL_SOURCE Source;
    BOOL Function;

    //
    // SymTagFunction and SymTagPublicSymbol are 5 and 10 respectively.
    // Executable sections can contain public data and end labels. A
    // public CODE flag alone supplies neither function entry nor size.
    //

    Function = Symbol->Tag == 5 || (Symbol->Flags & SYMFLAG_FUNCTION);
    if (Symbol->Address < Table->BaseVa ||
        Symbol->Address - Table->BaseVa >= Table->Pe->Info->SizeOfImage ||
        !Symbol->NameLen || (!Function && Symbol->Tag != 10)) {
        return TRUE;
    }
    Name = PhUtf8(Symbol->Name);
    if (!Name) {
        Table->Error = PH_TELEMETRY_NO_MEMORY;
        return FALSE;
    }
    if (Function) {
        Source = Name[0] == '?' ? PhPdbLinkName : PhPdbFunctionName;
        Size = Symbol->Size ? Symbol->Size : Size;
    } else {
        Source = PhPdbPublicAlias;
        Size = 0;
    }
    Table->Error = PhAddCandidate(Table,
                                  (ULONG)(Symbol->Address - Table->BaseVa),
                                  Size, Source, Name);
    return Table->Error == 0;
}

//
// DbgHelp options are process-wide. Serialize the entire session, use a
// unique nonzero identifier, and restore the caller's options on exit.
//

static SRWLOCK PhDbgHelpLock = SRWLOCK_INIT;

typedef
BOOL
(WINAPI *PPH_SYM_INITIALIZE)(
    _In_ HANDLE Process,
    _In_opt_z_ PCWSTR SearchPath,
    _In_ BOOL InvadeProcess
    );

typedef
BOOL
(WINAPI *PPH_SYM_CLEANUP)(
    _In_ HANDLE Process
    );

typedef
DWORD
(WINAPI *PPH_SYM_GET_OPTIONS)(
    VOID
    );

typedef
DWORD
(WINAPI *PPH_SYM_SET_OPTIONS)(
    _In_ DWORD Options
    );

typedef
BOOL
(WINAPI *PPH_SYM_INDEX_INFO)(
    _In_z_ PCWSTR FileName,
    _Inout_ PSYMSRV_INDEX_INFOW Info,
    _In_ DWORD Flags
    );

typedef
BOOL
(WINAPI *PPH_SYM_FIND)(
    _In_ HANDLE Process,
    _In_opt_z_ PCWSTR SearchPath,
    _In_z_ PCWSTR FileName,
    _In_opt_ PVOID Id,
    _In_ DWORD Two,
    _In_ DWORD Three,
    _In_ DWORD Flags,
    _Out_writes_(MAX_PATH + 1) PWSTR FoundFile,
    _In_opt_ PFINDFILEINPATHCALLBACKW Callback,
    _In_opt_ PVOID Context
    );

typedef
DWORD64
(WINAPI *PPH_SYM_LOAD)(
    _In_ HANDLE Process,
    _In_opt_ HANDLE File,
    _In_opt_z_ PCWSTR ImageName,
    _In_opt_z_ PCWSTR ModuleName,
    _In_ DWORD64 Base,
    _In_ DWORD Size,
    _In_opt_ PMODLOAD_DATA Data,
    _In_ DWORD Flags
    );

typedef
BOOL
(WINAPI *PPH_SYM_ENUMERATE)(
    _In_ HANDLE Process,
    _In_ ULONG64 Base,
    _In_opt_z_ PCWSTR Mask,
    _In_ PSYM_ENUMERATESYMBOLS_CALLBACKW Callback,
    _In_opt_ PVOID Context
    );

typedef struct _PH_DBG_API {
    PPH_SYM_INITIALIZE Initialize;
    PPH_SYM_CLEANUP Cleanup;
    PPH_SYM_GET_OPTIONS GetOptions;
    PPH_SYM_SET_OPTIONS SetOptions;
    PPH_SYM_INDEX_INFO IndexInfo;
    PPH_SYM_FIND Find;
    PPH_SYM_LOAD Load;
    PPH_SYM_ENUMERATE Enumerate;
} PH_DBG_API, *PPH_DBG_API;
typedef const PH_DBG_API *PCPH_DBG_API;

static
_Success_(return != 0)
BOOL
PhBindDbgHelp(
    _In_ HMODULE Library,
    _Out_ PPH_DBG_API Api
    )
{
    FARPROC Address;

#define PH_BIND(Field, Function)                   \
    Address = GetProcAddress(Library, #Function);  \
    if (!Address) {                                \
        return FALSE;                              \
    }                                              \
    memcpy(&Api->Field, &Address, sizeof(Address))

    PH_BIND(Initialize, SymInitializeW);
    PH_BIND(Cleanup, SymCleanup);
    PH_BIND(GetOptions, SymGetOptions);
    PH_BIND(SetOptions, SymSetOptions);
    PH_BIND(IndexInfo, SymSrvGetFileIndexInfoW);
    PH_BIND(Find, SymFindFileInPathW);
    PH_BIND(Load, SymLoadModuleExW);
    PH_BIND(Enumerate, SymEnumSymbolsW);
#undef PH_BIND

    return TRUE;
}

typedef struct _PH_PDB_LOOKUP {
    PH_DBG_API Api;
    PPH_PE_IMAGE Pe;
    ULONG Status;
    WCHAR Path[PH_PATH_CHARS];
    WCHAR Candidate[PH_PATH_CHARS];
    WCHAR Buffer[PH_PATH_CHARS];
} PH_PDB_LOOKUP, *PPH_PDB_LOOKUP;
typedef const PH_PDB_LOOKUP *PCPH_PDB_LOOKUP;

static
BOOL
PhTryPdb(
    _Inout_ PPH_PDB_LOOKUP Lookup,
    _In_ BOOL Force
    )
{
    SYMSRV_INDEX_INFOW Index = { 0 };
    PPH_PE_IMAGE Pe = Lookup->Pe;

    if (GetFileAttributesW(Lookup->Path) == INVALID_FILE_ATTRIBUTES) {
        return FALSE;
    }
    Index.sizeofstruct = sizeof(Index);
    if (!Lookup->Api.IndexInfo(Lookup->Path, &Index, 0)) {
        Lookup->Status = PH_PDB_STATUS_MISMATCH;
        return FALSE;
    }
    if (Pe->Info->CodeViewGuid[0] && Index.age == Pe->Info->CodeViewAge &&
        !memcmp(&Index.guid, &Pe->Guid, sizeof(GUID))) {
        Lookup->Status = PH_PDB_STATUS_MATCHED;
        return TRUE;
    }
    Lookup->Status = Force ? PH_PDB_STATUS_FORCED : PH_PDB_STATUS_MISMATCH;
    return Force;
}

static
LONG
PhFindPdb(
    _Inout_ PPH_PDB_LOOKUP Lookup,
    _In_z_ PCSTR ModulePath,
    _In_opt_z_ PCSTR ExplicitPdbPath,
    _In_ BOOL Force
    )
{
    static PCWSTR const Variables[] = {
        L"PERFECTHASH_SYMBOL_PATH", L"_NT_SYMBOL_PATH"
    };
    PPH_PE_IMAGE Pe = Lookup->Pe;
    PCSTR Embedded = Pe->Info->EmbeddedPdbPath;
    PWSTR Base;
    PWSTR Leaf;
    SIZE_T Length;
    DWORD Size;
    ULONG Index;

    Lookup->Status = PH_PDB_STATUS_MISSING;
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                             ExplicitPdbPath ? ExplicitPdbPath : Embedded,
                             -1, Lookup->Candidate, PH_PATH_CHARS)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    if (!Lookup->Candidate[0]) {
        return 0;
    }
    Size = GetFullPathNameW(Lookup->Candidate, PH_PATH_CHARS,
                            Lookup->Path, NULL);
    if (Size && Size < PH_PATH_CHARS && PhTryPdb(Lookup, Force)) {
        return 0;
    }
    if (ExplicitPdbPath) {
        return 0;
    }

    //
    // Find the basename beside the image even when the original build
    // directory has disappeared. Then consult configured symbol paths,
    // including DbgHelp's symbol-server path syntax.
    //

    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, ModulePath,
                             -1, Lookup->Buffer, PH_PATH_CHARS)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    Size = GetFullPathNameW(Lookup->Buffer, PH_PATH_CHARS,
                            Lookup->Path, &Base);
    if (!Size || Size >= PH_PATH_CHARS || !Base) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    Leaf = Lookup->Candidate + wcslen(Lookup->Candidate);
    while (Leaf > Lookup->Candidate && Leaf[-1] != L'\\' && Leaf[-1] != L'/') {
        Leaf--;
    }
    Length = (SIZE_T)(Base - Lookup->Path);
    if (Length + wcslen(Leaf) >= PH_PATH_CHARS) {
        return PH_TELEMETRY_OVERFLOW;
    }
    memcpy(Base, Leaf, (wcslen(Leaf) + 1) * sizeof(WCHAR));
    if (PhTryPdb(Lookup, FALSE)) {
        return 0;
    }
    for (Index = 0; Index < ARRAYSIZE(Variables); Index++) {
        Size = GetEnvironmentVariableW(Variables[Index], Lookup->Buffer,
                                       PH_PATH_CHARS);
        if (Size && Size < PH_PATH_CHARS &&
            Lookup->Api.Find(Lookup, Lookup->Buffer, Leaf, &Pe->Guid,
                             Pe->Info->CodeViewAge, 0, SSRVOPT_GUIDPTR,
                             Lookup->Path, NULL, NULL) &&
            PhTryPdb(Lookup, FALSE)) {
            break;
        }
    }
    return 0;
}

static
LONG
PhReadPdb(
    _Inout_ PPH_SYMBOL_TABLE Table,
    _In_z_ PCSTR ModulePath,
    _In_opt_z_ PCSTR ExplicitPdbPath,
    _In_ BOOL Force,
    _Inout_ PPH_WIN_MODULE_SYMBOLS Result
    )
{
    HMODULE Library;
    DWORD Options;
    DWORD Previous;
    DWORD64 Base;
    PPH_PDB_LOOKUP Lookup;
    PPH_DBG_API Api;
    LONG Status = 0;

    if (!ExplicitPdbPath && !Table->Pe->Info->CodeViewGuid[0]) {
        return 0;
    }
    Result->PdbStatus = PH_PDB_STATUS_MISSING;
    Lookup = calloc(1, sizeof(*Lookup));
    if (!Lookup) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    Lookup->Pe = Table->Pe;
    Api = &Lookup->Api;
    AcquireSRWLockExclusive(&PhDbgHelpLock);
    Library = LoadLibraryExW(L"dbghelp.dll", NULL,
                             LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!Library || !PhBindDbgHelp(Library, Api)) {
        goto End;
    }
    Previous = Api->GetOptions();
    Options = SYMOPT_FAIL_CRITICAL_ERRORS | SYMOPT_NO_PROMPTS |
              (Force ? SYMOPT_LOAD_ANYTHING : SYMOPT_EXACT_SYMBOLS);
    Api->SetOptions(Options);
    if (!Api->Initialize(Lookup, L"", FALSE)) {
        Status = PH_TELEMETRY_IO_ERROR;
        goto Restore;
    }
    Status = PhFindPdb(Lookup, ModulePath, ExplicitPdbPath, Force);
    Result->PdbStatus = Lookup->Status;
    if (Status || (Lookup->Status != PH_PDB_STATUS_MATCHED &&
                   Lookup->Status != PH_PDB_STATUS_FORCED)) {
        goto Cleanup;
    }

    //
    // Load the selected PDB directly by full path. Loading the image
    // instead could silently reopen the embedded path after a rename.
    //

    Base = Api->Load(Lookup, NULL, Lookup->Path, NULL, Table->BaseVa,
                     Table->Pe->Info->SizeOfImage, NULL, 0);
    if (!Base || !Api->Enumerate(Lookup, Base, L"*", PhCollectSymbol, Table) ||
        Table->Error) {
        Status = Table->Error ? Table->Error : PH_TELEMETRY_IO_ERROR;
        goto Cleanup;
    }
    //
    // A private symbol may hide the decorated public name at the same
    // address. Enumerate publics explicitly with undecoration disabled
    // so /ORDER gets link names while private functions retain sizes.
    //

    Api->SetOptions(Options | SYMOPT_PUBLICS_ONLY);
    if (!Api->Enumerate(Lookup, Base, L"*", PhCollectSymbol, Table) ||
        Table->Error) {
        Status = Table->Error ? Table->Error : PH_TELEMETRY_IO_ERROR;
        goto Cleanup;
    }
    Result->ResolvedPdbPath = PhUtf8(Lookup->Path);
    if (!Result->ResolvedPdbPath) {
        Status = PH_TELEMETRY_NO_MEMORY;
    }

Cleanup:
    Api->Cleanup(Lookup);
Restore:
    Api->SetOptions(Previous);
End:
    if (Library) {
        FreeLibrary(Library);
    }
    ReleaseSRWLockExclusive(&PhDbgHelpLock);
    free(Lookup);
    return Status;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryResolveModuleSymbolsWin(
    _In_z_ const char *ModulePath,
    _In_ uint64_t BaseVa,
    _In_opt_z_ const char *ExplicitPdbPath,
    _In_ uint32_t ForceLoad,
    _Out_ PPH_WIN_MODULE_SYMBOLS Result
    )
{
    PH_PE_IMAGE Pe;
    PPH_PE_DEBUG_INFO Info;
    PH_SYMBOL_TABLE Table = { 0 };
    ULONG Index;
    LONG Status;

    if (!Result || ForceLoad > 1 || (ForceLoad && !ExplicitPdbPath) ||
        (ExplicitPdbPath && !*ExplicitPdbPath)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    memset(Result, 0, sizeof(*Result));
    Info = malloc(sizeof(*Info));
    if (!Info) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    Status = PhOpenPe(ModulePath, FALSE, &Pe, Info);
    if (Status) {
        free(Info);
        return Status;
    }
    Table.Pe = &Pe;
    Table.BaseVa = BaseVa ? BaseVa : Pe.Nt.OptionalHeader.ImageBase;
    if (!Table.BaseVa || Table.BaseVa > UINT64_MAX - Info->SizeOfImage) {
        Status = PH_TELEMETRY_INVALID_ARGUMENT;
    } else {
        Status = PhUnwindSymbols(&Table);
    }
    if (!Status) {
        Status = PhExportSymbols(&Table);
    }
    if (!Status) {
        Status = PhReadPdb(&Table, ModulePath, ExplicitPdbPath,
                           (BOOL)ForceLoad, Result);
    }
    if (!Status) {
        Status = PhMergeSymbols(&Table, Result);
    }
    PhUnmapFile(Pe.Data, Pe.Size);
    free(Info);
    for (Index = 0; Index < Table.Count; Index++) {
        PhFreeSymbolName(&Table.Candidates[Index].Symbol);
    }
    free(Table.Candidates);
    if (Status) {
        PhTelemetryFreeModuleSymbolsWin(Result);
    }
    return Status;
}

#else

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryEnumProcesses(
    _Out_ PPH_WIN_PROCESS_INFO *Processes,
    _Out_ uint32_t *Count
    )
{
    (void)Processes;
    (void)Count;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryInspectPeDebugInfo(
    _In_z_ const char *Path,
    _Out_ PPH_PE_DEBUG_INFO Info
    )
{
    (void)Path;
    (void)Info;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryResolveModuleSymbolsWin(
    _In_z_ const char *ModulePath,
    _In_ uint64_t BaseVa,
    _In_opt_z_ const char *ExplicitPdbPath,
    _In_ uint32_t ForceLoad,
    _Out_ PPH_WIN_MODULE_SYMBOLS Result
    )
{
    (void)ModulePath;
    (void)BaseVa;
    (void)ExplicitPdbPath;
    (void)ForceLoad;
    (void)Result;
    return PH_TELEMETRY_NOT_IMPLEMENTED;
}

#endif

/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Rtl.c

Abstract:

    This module implements functionality related to the Rtl component of
    the perfect hash table library.

--*/

#include "stdafx.h"


#ifdef PH_WINDOWS
BOOL
CloseEvent(
    _In_ _Post_ptr_invalid_ HANDLE Object
    )
{
    return CloseHandle(Object);
}

BOOL
CloseDirectory(
    _In_ _Post_ptr_invalid_ HANDLE Object
    )
{
    return CloseHandle(Object);
}

BOOL
CloseFile(
    _In_ _Post_ptr_invalid_ HANDLE Object
    )
{
    return CloseHandle(Object);
}

//
// The kernel's 64-bit conversion has no user-mode export.  Parse the
// counted input directly, without a CRT dependency or a trailing NUL.
// On overflow, clamp the result and point at the first overflowing digit.
//

static
NTSTATUS
RtlUnicodeStringToInt64(
    _In_ PCUNICODE_STRING String,
    _In_ ULONG Base,
    _Out_ PLONG64 Number,
    _Out_opt_ PWSTR *EndPointer
    )
{
    PWSTR Text;
    SIZE_T Count;
    SIZE_T Index;
    SIZE_T FirstDigit;
    BOOLEAN Negative;
    WCHAR Character;
    ULONG Digit;
    ULONGLONG Value;
    ULONGLONG Limit;
    ULONGLONG Cutoff;
    ULONG Remainder;
    NTSTATUS Status = 0;

    if (!String || !Number || (!String->Buffer && String->Length)) {
        return (NTSTATUS)STATUS_ACCESS_VIOLATION;
    }

    if (Base != 0 && Base != 2 && Base != 8 && Base != 10 && Base != 16) {
        return (NTSTATUS)STATUS_INVALID_PARAMETER;
    }

    Text = String->Buffer;
    Count = String->Length / sizeof(*Text);
    Index = 0;
    while (Index < Count &&
           (Text[Index] == L' ' ||
            (Text[Index] >= L'\t' && Text[Index] <= L'\r'))) {
        Index++;
    }

    Negative = Index < Count && Text[Index] == L'-';
    if (Negative || (Index < Count && Text[Index] == L'+')) {
        Index++;
    }

    if (Index + 1 < Count && Text[Index] == L'0') {
        Character = Text[Index + 1];
        if ((!Base || Base == 16) &&
            (Character == L'x' || Character == L'X')) {
            Base = 16;
            Index += 2;
        } else if (!Base && (Character == L'b' || Character == L'B')) {
            Base = 2;
            Index += 2;
        } else if (!Base && (Character == L'o' || Character == L'O')) {
            Base = 8;
            Index += 2;
        }
    }

    if (!Base) {
        Base = 10;
    }

    Limit = (ULONGLONG)MAXLONGLONG + Negative;
    Cutoff = Limit / Base;
    Remainder = (ULONG)(Limit % Base);
    FirstDigit = Index;
    Value = 0;
    for (; Index < Count; Index++) {
        Character = Text[Index];
        if (Character >= L'0' && Character <= L'9') {
            Digit = Character - L'0';
        } else if (Character >= L'a' && Character <= L'f') {
            Digit = Character - L'a' + 10;
        } else if (Character >= L'A' && Character <= L'F') {
            Digit = Character - L'A' + 10;
        } else {
            break;
        }

        if (Digit >= Base) {
            break;
        }
        if (Value > Cutoff || (Value == Cutoff && Digit > Remainder)) {
            Value = Limit;
            Status = (NTSTATUS)STATUS_INTEGER_OVERFLOW;
            break;
        }
        Value = Value * Base + Digit;
    }

    *Number = (LONG64)(Negative ? 0ULL - Value : Value);
    if (EndPointer) {
        *EndPointer = Index == FirstDigit ? Text : Text + Index;
    }
    return Status;
}
#endif

//
// Forward definitions.
//

#ifdef PH_WINDOWS
LOAD_SYMBOLS_FROM_MULTIPLE_MODULES LoadSymbolsFromMultipleModules;
SET_C_SPECIFIC_HANDLER SetCSpecificHandler;
#endif

#define EXPAND_AS_RTL_FUNCTION_NAME(Upper, Name) \
    #Name,

const PCSTR RtlFunctionNames[] = {
    RTL_FUNCTION_TABLE_ENTRY(EXPAND_AS_RTL_FUNCTION_NAME)
};
#define Names RtlFunctionNames

const PCZPCWSTR RtlModuleNames[] = {
    _RTL_MODULE_NAMES_HEAD
};
#define ModuleNames RtlModuleNames

C_ASSERT(ARRAYSIZE(ModuleNames) * sizeof(HMODULE) ==
         RTL_FIELD_SIZE(RTL, Modules));
C_ASSERT(ARRAYSIZE(Names) * sizeof(ULONG_PTR) ==
         FIELD_OFFSET(RTL_FUNCTIONS, RtlUnicodeStringToInt64));

#ifdef PH_WINDOWS

//
// Forward __try/__except handling to ntdll's __C_specific_handler
// without linking the CRT.
//

P__C_SPECIFIC_HANDLER __C_specific_handler_impl = NULL;

#pragma warning(push)
#pragma warning(disable: 4028 4273 28251)

EXCEPTION_DISPOSITION
__cdecl
__C_specific_handler(
    PEXCEPTION_RECORD ExceptionRecord,
    ULONG_PTR Frame,
    PCONTEXT Context,
    struct _DISPATCHER_CONTEXT *Dispatch
    )
{
    return __C_specific_handler_impl(ExceptionRecord,
                                     Frame,
                                     Context,
                                     Dispatch);
}

#pragma warning(pop)

INIT_ONCE InitOnceCSpecificHandler = INIT_ONCE_STATIC_INIT;

BOOL
CALLBACK
SetCSpecificHandlerCallback(
    PINIT_ONCE InitOnce,
    PVOID Parameter,
    PVOID *Context
    )
{
    UNREFERENCED_PARAMETER(InitOnce);
    UNREFERENCED_PARAMETER(Context);

    __C_specific_handler_impl = (P__C_SPECIFIC_HANDLER)Parameter;

    return TRUE;
}

VOID
SetCSpecificHandler(
    _In_ P__C_SPECIFIC_HANDLER Handler
    )
{
    BOOL Status;

    Status = InitOnceExecuteOnce(&InitOnceCSpecificHandler,
                                 SetCSpecificHandlerCallback,
                                 (PVOID)Handler,
                                 NULL);

    //
    // This should never return FALSE.
    //

    ASSERT(Status);
}

#endif // PH_WINDOWS


//
// Initialize and rundown functions.
//

RTL_INITIALIZE RtlInitialize;

_Use_decl_annotations_
HRESULT
RtlInitialize(
    PRTL Rtl
    )
{
    BOOL Success;
    ULONG Index;
    HRESULT Result = S_OK;
    HMODULE *Module;
    PWSTR *Name;
    ULONG NumberOfModules;
    ULONG NumberOfSymbols;
    ULONG NumberOfResolvedSymbols;

#ifdef PH_WINDOWS

    //
    // Define an appropriately sized bitmap we can passed to LoadSymbols().
    //

    ULONG BitmapBuffer[(ALIGN_UP(ARRAYSIZE(Names),
                        sizeof(ULONG) << 3) >> 5)+1] = { 0 };
    RTL_BITMAP FailedBitmap;

    FailedBitmap.SizeOfBitMap = ARRAYSIZE(Names) + 1;
    FailedBitmap.Buffer = (PULONG)&BitmapBuffer;

    if (!ARGUMENT_PRESENT(Rtl)) {
        return E_POINTER;
    }

    //
    // Attempt to initialize the error handling scaffolding such that SYS_ERROR
    // is available as early as possible.
    //

    Rtl->SysErrorOutputHandle = GetStdHandle(STD_ERROR_HANDLE);

    //
    // Create an error message buffer.
    //

    InitializeSRWLock(&Rtl->SysErrorMessageBufferLock);
    AcquireRtlSysErrorMessageBufferLock(Rtl);

    Rtl->SizeOfSysErrorMessageBufferInBytes = PAGE_SIZE;

    Rtl->SysErrorMessageBuffer = (PCHAR)(
        HeapAlloc(GetProcessHeap(),
                  HEAP_ZERO_MEMORY,
                  Rtl->SizeOfSysErrorMessageBufferInBytes)
    );

    if (!Rtl->SysErrorMessageBuffer) {
        ReleaseRtlSysErrorMessageBufferLock(Rtl);
        return E_OUTOFMEMORY;
    }

    ReleaseRtlSysErrorMessageBufferLock(Rtl);

    //
    // Load the modules.
    //

    Name = (PWSTR *)ModuleNames;
    Module = Rtl->Modules;
    NumberOfModules = GetNumberOfRtlModules(Rtl);

    for (Index = 0; Index < NumberOfModules; Index++, Module++, Name++) {
        *Module = LoadLibraryW(*Name);
        if (!*Module) {
            SYS_ERROR(LoadLibraryW);
            goto Error;
        }
        Rtl->NumberOfModules++;
    }
    ASSERT(Rtl->NumberOfModules == NumberOfModules);

    //
    // Resolve only the user-mode exports.
    //

    NumberOfSymbols = ARRAYSIZE(Names);
    Success = LoadSymbolsFromMultipleModules(Names,
                                             NumberOfSymbols,
                                             (PULONG_PTR)&Rtl->RtlFunctions,
                                             NumberOfSymbols,
                                             Rtl->Modules,
                                             (USHORT)Rtl->NumberOfModules,
                                             &FailedBitmap,
                                             &NumberOfResolvedSymbols);

    if (!Success || NumberOfResolvedSymbols != NumberOfSymbols) {
        Result = PH_E_RTL_LOAD_SYMBOLS_FROM_MULTIPLE_MODULES_FAILED;
        goto Error;
    }

    SetCSpecificHandler(Rtl->__C_specific_handler);

    Success = CryptAcquireContextW(&Rtl->CryptProv,
                                   NULL,
                                   NULL,
                                   PROV_RSA_FULL,
                                   CRYPT_VERIFYCONTEXT);

    if (!Success) {
        SYS_ERROR(CryptAcquireContextW);
        goto Error;
    }

    Result = RtlInitializeCpuFeatures(Rtl);
    if (FAILED(Result)) {
        PH_ERROR(RtlInitializeCpuFeatures, Result);
        goto Error;
    }

    Result = RtlInitializeLargePages(Rtl);
    if (FAILED(Result)) {
        PH_ERROR(RtlInitializeLargePages, Result);
        goto Error;
    }

#if (defined(_M_AMD64) || defined(_M_X64)) && !defined(PH_MAC) && \
    (defined(PH_HAS_PERFECTHASH_ASM) || !defined(PERFECT_HASH_CMAKE))
    if (Rtl->CpuFeatures.AVX2 != FALSE) {
        Rtl->Vtbl->CopyPages = RtlCopyPages_AVX2;
        Rtl->Vtbl->FillPages = RtlFillPages_AVX2;
    }
#endif
#else // PH_WINDOWS

    //
    // Compat initialization.
    //

    Result = RtlInitializeCpuFeatures(Rtl);
    if (FAILED(Result)) {
        PH_ERROR(RtlInitializeCpuFeatures, Result);
        goto Error;
    }

    Rtl->RtlCompareMemory = RtlCompareMemory;
    Rtl->RtlNumberOfSetBits = RtlNumberOfSetBits;
    Rtl->RtlEqualUnicodeString = RtlEqualUnicodeString;
    Rtl->RtlFindLongestRunClear = RtlFindLongestRunClear;
    Rtl->RtlUnicodeStringToInteger = RtlUnicodeStringToInteger;
    Rtl->RtlAppendUnicodeStringToString = RtlAppendUnicodeStringToString;

#if (defined(_M_AMD64) || defined(_M_X64)) && !defined(PH_MAC) && \
    (defined(PH_HAS_PERFECTHASH_ASM) || !defined(PERFECT_HASH_CMAKE))
    if (Rtl->CpuFeatures.AVX2 != FALSE) {
        Rtl->Vtbl->CopyPages = RtlCopyPages_AVX2;
        Rtl->Vtbl->FillPages = RtlFillPages_AVX2;
    }
#endif

#endif

    Rtl->RtlUnicodeStringToInt64 = RtlUnicodeStringToInt64;

    //
    // We're done, indicate success and finish up.
    //

    Result = S_OK;
    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

RTL_RUNDOWN RtlRundown;

_Use_decl_annotations_
VOID
RtlRundown(
    PRTL Rtl
    )
{
    ULONG Index;
    HMODULE *Module;
    PVOID Buffer;

    if (!ARGUMENT_PRESENT(Rtl)) {
        return;
    }

#ifdef PH_WINDOWS
    if (Rtl->CryptProv) {

        if (!CryptReleaseContext(Rtl->CryptProv, 0)) {
            SYS_ERROR(CryptReleaseContext);
        }
        Rtl->CryptProv = 0;
    }

    Buffer = Rtl->CpuFeatures.ProcInfoArray.ProcInfo;
    if (Buffer != NULL) {
        if (!VirtualFree(Buffer,
                         VFS(Rtl->ProcInfoBufferSizeInBytes),
                         MEM_RELEASE)) {
            SYS_ERROR(VirtualFree);
        }
        Rtl->CpuFeatures.ProcInfoArray.ProcInfo = NULL;
    }

    //
    // Free any loaded modules.
    //

    Module = Rtl->Modules;

    for (Index = 0; Index < Rtl->NumberOfModules; Index++) {
        if (!FreeLibrary(*Module)) {
            SYS_ERROR(FreeLibrary);
        }
        *Module++ = 0;
    }

    //
    // Free the sys error buffer.
    //

    if (Rtl->SysErrorMessageBuffer) {
        if (!HeapFree(GetProcessHeap(), 0, Rtl->SysErrorMessageBuffer)) {

            //
            // We can't reliably report this with SYS_ERROR() as the buffer is
            // in an unknown state.
            //

            NOTHING;
        }

        Rtl->SysErrorMessageBuffer = NULL;
    }
#endif

}

_Use_decl_annotations_
HRESULT
GetContainingType(
    PRTL Rtl,
    ULONG_PTR Value,
    PTYPE TypePointer
    )
/*++

Routine Description:

    Obtain the appropriate type for a given power-of-2 based value.

Arguments:

    Rtl - Supplies a pointer to an RTL instance.

    Value - Supplies a power-of-2 value for which the type is to be obtained.

    TypePointer - Receives the corresponding type on success.

Return Value:

    S_OK - Type was obtained successfully.

    E_INVALIDARG - Value was not a power-of-2 (more than 1 bit was set).

    E_UNEXPECTED - Internal error.

--*/
{
    TYPE Type;
    ULONG_PTR Bits;
    ULONG_PTR Trailing;

    //
    // If no bits are set in the incoming value, default to ByteType.
    //

    if (Value == 0) {
        *TypePointer = ByteType;
        return S_OK;
    }

    //
    // Count the number of bits in the value.  If more than one bit is present,
    // error out; the value isn't a power-of-2.
    //

    Bits = Rtl->PopulationCountPointer(Value);
    if (Bits > 1) {
        return E_INVALIDARG;
    }

    //
    // Count the number of trailing zeros.
    //

    Trailing = Rtl->TrailingZerosPointer(Value);

    switch (Trailing) {
        case 0:
        case 1:
        case 2:
        case 3:
        case 4:
        case 5:
        case 6:
        case 7:
            Type = ByteType;
            break;

        case 8:
        case 9:
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
        case 15:
        case 16:
            Type = ShortType;
            break;

        case 17:
        case 18:
        case 19:
        case 20:
        case 21:
        case 22:
        case 23:
        case 24:
        case 25:
        case 26:
        case 27:
        case 28:
        case 29:
        case 30:
        case 31:
            Type = LongType;
            break;

        default:
            Type = LongLongType;
            break;

    }

    //
    // Update the caller's pointer and return success.
    //

    *TypePointer = Type;
    return S_OK;
}


#if defined(PH_WINDOWS) || defined(PH_LINUX)
static
VOID
RtlRecordProcessorCache(
    _Inout_ PRTL_PROCESSOR_CACHE Processor,
    _In_ ULONG Level,
    _In_ ULONG Bytes
    )
{
    if (Level == 1) {
        Processor->L1Data = Bytes;
    } else if (Level == 2) {
        Processor->L2 = Bytes;
    } else if (Level == 3) {
        Processor->L3 = Bytes;
    }
}
#endif

#ifdef PH_LINUX
#include <errno.h>
#include <sys/syscall.h>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

static
BOOLEAN
RtlReadCacheAttribute(
    _In_ INT Directory,
    _In_z_ PCSTR Name,
    _Out_writes_(Capacity) PCHAR Buffer,
    _In_ SIZE_T Capacity
    )
{
    INT File;
    ssize_t Length;

    File = openat(Directory, Name, O_RDONLY | O_CLOEXEC);
    if (File < 0) {
        return FALSE;
    }
    Length = read(File, Buffer, Capacity - 1);
    close(File);
    if (Length <= 0) {
        return FALSE;
    }
    Buffer[Length] = '\0';
    return TRUE;
}

//
// sysfs repeats the same slice on each sharing CPU. Only its lowest
// numbered member contributes to the total. The alternative bitmap is
// printed as comma-separated 32-bit words, most significant first.
//

static
BOOLEAN
RtlIsFirstCacheProcessor(
    _In_ INT Directory,
    _In_ ULONG Number
    )
{
    CHAR Buffer[4096];
    PCHAR End;
    PCHAR Word;
    ULONG Base = 0;
    ULONG Bits;

    if (RtlReadCacheAttribute(Directory, "shared_cpu_list", Buffer,
                              sizeof(Buffer))) {
        ULONG First = (ULONG)strtoul(Buffer, &End, 10);
        return (BOOLEAN)(End != Buffer && First == Number);
    }
    if (!RtlReadCacheAttribute(Directory, "shared_cpu_map", Buffer,
                               sizeof(Buffer))) {
        return FALSE;
    }
    for (;;) {
        Word = strrchr(Buffer, ',');
        Bits = (ULONG)strtoul(Word ? Word + 1 : Buffer, NULL, 16);
        if (Bits) {
            return (BOOLEAN)(Base + (ULONG)__builtin_ctz(Bits) == Number);
        }
        if (!Word) {
            return FALSE;
        }
        *Word = '\0';
        Base += 32;
    }
}

static
VOID
RtlReadLinuxCache(
    _In_ INT Directory,
    _In_ ULONG Number,
    _Inout_ PRTL_CACHE_TOPOLOGY Topology,
    _Inout_opt_ PRTL_PROCESSOR_CACHE Processor
    )
{
    CHAR Buffer[32];
    PCHAR Unit;
    ULONG Level;
    ULONGLONG Size;

    if (!RtlReadCacheAttribute(Directory, "level", Buffer, sizeof(Buffer))) {
        return;
    }
    Level = (ULONG)strtoul(Buffer, NULL, 10);
    if (Level < 1 || Level > 3 ||
        !RtlReadCacheAttribute(Directory, "type", Buffer, sizeof(Buffer)) ||
        (strncmp(Buffer, "Data", 4) && strncmp(Buffer, "Unified", 7)) ||
        !RtlReadCacheAttribute(Directory, "size", Buffer, sizeof(Buffer))) {
        return;
    }

    Size = strtoull(Buffer, &Unit, 10);
    if (*Unit == 'K' || *Unit == 'k') {
        Size *= 1024;
    } else if (*Unit == 'M' || *Unit == 'm') {
        Size *= 1024 * 1024;
    } else if (*Unit != '\n' && *Unit != '\0') {
        return;
    }
    if (!Size || Size > UINT32_MAX) {
        return;
    }
    if (Processor) {
        RtlRecordProcessorCache(Processor, Level, (ULONG)Size);
    }
    if (Level != 3 || RtlIsFirstCacheProcessor(Directory, Number)) {
        RtlRecordCache(Topology, Level, (ULONG)Size);
    }
}
#endif

//
// Only the full library shares this private query with its benchmark.
// The optional processor array uses Linux CPU numbers or group * 64 + LP.
// Missing cache information must not prevent library initialization.
//

#if !defined(PerfectHash_EXPORTS)
static
#elif defined(PH_WINDOWS)
__declspec(dllexport)
#elif defined(__GNUC__)
__attribute__((visibility("default")))
#endif
VOID
PhRtlQueryCacheTopology(
    _Out_ PRTL_CACHE_TOPOLOGY Topology,
    _Out_writes_opt_(Count) PRTL_PROCESSOR_CACHE Processors,
    _In_ SIZE_T Count
    )
{
    const RTL_CACHE_TOPOLOGY EmptyTopology = { 0 };
    const RTL_PROCESSOR_CACHE EmptyProcessor = { 0 };
    SIZE_T Index;
#ifdef PH_WINDOWS
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX Info;
    PBYTE Buffer;
    DWORD Length = 0;
    DWORD Offset;
#elif defined(PH_LINUX)
    DIR *Cpus;
    struct dirent *Cpu;
#endif

    *Topology = EmptyTopology;
    if (!Processors) {
        Count = 0;
    }
    for (Index = 0; Index < Count; Index++) {
        Processors[Index] = EmptyProcessor;
    }

#ifdef PH_WINDOWS
    if (GetLogicalProcessorInformationEx(RelationAll, NULL, &Length) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER || !Length) {
        return;
    }

    Buffer = (PBYTE)HeapAlloc(GetProcessHeap(), 0, Length);
    if (!Buffer) {
        return;
    }
    Info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)Buffer;
    if (!GetLogicalProcessorInformationEx(RelationAll, Info, &Length)) {
        HeapFree(GetProcessHeap(), 0, Buffer);
        return;
    }

    Offset = 0;
    while (Length - Offset >= 2 * sizeof(DWORD)) {
        PCACHE_RELATIONSHIP Cache;
        PGROUP_AFFINITY Group;
        DWORD Remaining;

        Info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(Buffer + Offset);
        if (Info->Size < 2 * sizeof(DWORD) || Info->Size > Length - Offset) {
            break;
        }
        Offset += Info->Size;
        if (Info->Relationship != RelationCache ||
            Info->Size < FIELD_OFFSET(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                                      Cache.GroupMask) + sizeof(*Group)) {
            continue;
        }

        Cache = &Info->Cache;
        if (Cache->Type != CacheData && Cache->Type != CacheUnified) {
            continue;
        }
        RtlRecordCache(Topology, Cache->Level, Cache->CacheSize);
        if (!Count) {
            continue;
        }

        //
        // The variable-length record also works with older SDKs that
        // declare just the first GroupMask.
        //

        Group = &Cache->GroupMask;
        Remaining = (DWORD)((Buffer + Offset) - (PBYTE)Group);
        while (Remaining >= sizeof(*Group)) {
            KAFFINITY Mask = Group->Mask;

            Index = (SIZE_T)Group->Group * 64;
            while (Mask && Index < Count) {
                if (Mask & 1) {
                    RtlRecordProcessorCache(&Processors[Index],
                                            Cache->Level,
                                            Cache->CacheSize);
                }
                Mask >>= 1;
                Index++;
            }
            Remaining -= (DWORD)sizeof(*Group);
            Group++;
        }
    }
    HeapFree(GetProcessHeap(), 0, Buffer);
#elif defined(PH_LINUX)
    Cpus = opendir("/sys/devices/system/cpu");
    if (!Cpus) {
        return;
    }
    while ((Cpu = readdir(Cpus)) != NULL) {
        CHAR Path[64];
        DIR *Caches;
        ULONG Number;
        struct dirent *Entry;

        if (strncmp(Cpu->d_name, "cpu", 3) ||
            Cpu->d_name[3] < '0' || Cpu->d_name[3] > '9') {
            continue;
        }
        Number = (ULONG)strtoul(Cpu->d_name + 3, NULL, 10);
        snprintf(Path, sizeof(Path), "/sys/devices/system/cpu/cpu%u/cache",
                 (unsigned)Number);
        Caches = opendir(Path);
        if (!Caches) {
            continue;
        }
        while ((Entry = readdir(Caches)) != NULL) {
            INT Directory;

            if (strncmp(Entry->d_name, "index", 5)) {
                continue;
            }
            Directory = openat(dirfd(Caches), Entry->d_name,
                               O_DIRECTORY | O_RDONLY | O_CLOEXEC);
            if (Directory >= 0) {
                RtlReadLinuxCache(Directory,
                                  Number,
                                  Topology,
                                  Number < Count ? &Processors[Number] : NULL);
                close(Directory);
            }
        }
        closedir(Caches);
    }
    closedir(Cpus);
#endif
}

//
// Repeated online table creation must not rescan the system. Cache
// physical capacities only, never the caller's mutable CPU eligibility.
//

#if defined(PH_WINDOWS) || defined(PH_LINUX)
#define RTL_CACHED_PROCESSOR_LIMIT 1024u
static RTL_CACHE_TOPOLOGY SystemCacheTopology;
static RTL_PROCESSOR_CACHE SystemProcessorCaches[RTL_CACHED_PROCESSOR_LIMIT];
#endif

#ifdef PH_WINDOWS
static INIT_ONCE CacheOnce = INIT_ONCE_STATIC_INIT;

static
BOOL
CALLBACK
RtlInitializeSystemCacheTopology(
    _Inout_ PINIT_ONCE InitOnce,
    _Inout_opt_ PVOID Parameter,
    _Outptr_opt_result_maybenull_ PVOID *Context
    )
{
    UNREFERENCED_PARAMETER(InitOnce);
    UNREFERENCED_PARAMETER(Parameter);
    UNREFERENCED_PARAMETER(Context);

    PhRtlQueryCacheTopology(&SystemCacheTopology,
                            SystemProcessorCaches,
                            RTL_CACHED_PROCESSOR_LIMIT);
    return TRUE;
}
#elif defined(PH_LINUX)
static pthread_once_t CacheOnce = PTHREAD_ONCE_INIT;

static
VOID
RtlInitializeSystemCacheTopology(
    VOID
    )
{
    PhRtlQueryCacheTopology(&SystemCacheTopology,
                            SystemProcessorCaches,
                            RTL_CACHED_PROCESSOR_LIMIT);
}
#endif

static
VOID
RtlEnsureSystemCacheTopologyInitialized(
    VOID
    )
{
#ifdef PH_WINDOWS
    InitOnceExecuteOnce(&CacheOnce,
                        RtlInitializeSystemCacheTopology,
                        NULL,
                        NULL);
#elif defined(PH_LINUX)
    pthread_once(&CacheOnce, RtlInitializeSystemCacheTopology);
#endif
}

static
VOID
RtlInitializeCacheTopology(
    _Inout_ PRTL_CPU_FEATURES Features
    )
{
    RtlEnsureSystemCacheTopologyInitialized();
#if defined(PH_WINDOWS) || defined(PH_LINUX)
    Features->CacheTopology = SystemCacheTopology;
#else
    PhRtlQueryCacheTopology(&Features->CacheTopology, NULL, 0);
#endif
    Features->Flags.HasAsymmetricL3Cache =
        RtlHasAsymmetricL3Cache(&Features->CacheTopology);
}

#ifdef PH_WINDOWS
typedef struct _RTL_WIN_CPU_SET_ENTRY {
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
} RTL_WIN_CPU_SET_ENTRY;

typedef BOOL (WINAPI *PRTL_GET_PROCESS_GROUP_AFFINITY)(
    _In_ HANDLE Process,
    _Inout_ PUSHORT GroupCount,
    _Out_writes_(*GroupCount) PUSHORT GroupArray
    );

typedef BOOL (WINAPI *PRTL_GET_THREAD_GROUP_AFFINITY)(
    _In_ HANDLE Thread,
    _Out_ PGROUP_AFFINITY GroupAffinity
    );

typedef BOOL (WINAPI *PRTL_SET_THREAD_GROUP_AFFINITY)(
    _In_ HANDLE Thread,
    _In_ const GROUP_AFFINITY *GroupAffinity,
    _Out_opt_ PGROUP_AFFINITY PreviousGroupAffinity
    );

typedef BOOL (WINAPI *PRTL_GET_THREAD_SELECTED_CPU_SETS)(
    _In_ HANDLE Thread,
    _Out_writes_to_opt_(CpuSetIdCount, *RequiredIdCount) PULONG CpuSetIds,
    _In_ ULONG CpuSetIdCount,
    _Out_ PULONG RequiredIdCount
    );

typedef BOOL (WINAPI *PRTL_GET_PROCESS_DEFAULT_CPU_SETS)(
    _In_ HANDLE Process,
    _Out_writes_to_opt_(CpuSetIdCount, *RequiredIdCount) PULONG CpuSetIds,
    _In_ ULONG CpuSetIdCount,
    _Out_ PULONG RequiredIdCount
    );

typedef BOOL (WINAPI *PRTL_GET_SYSTEM_CPU_SET_INFORMATION)(
    _Out_writes_bytes_to_opt_(BufferLength, *ReturnedLength) PVOID Information,
    _In_ ULONG BufferLength,
    _Out_ PULONG ReturnedLength,
    _In_opt_ HANDLE Process,
    _In_ ULONG Flags
    );
#endif

#ifdef PH_LINUX
static
BOOLEAN
RtlReadLinuxSysfsTextFile(
    _In_z_ PCSTR Path,
    _Out_writes_(Capacity) PCHAR Buffer,
    _In_ SIZE_T Capacity
    )
{
    INT File;
    ssize_t Length;

    File = open(Path, O_RDONLY | O_CLOEXEC);
    if (File < 0) {
        return FALSE;
    }
    Length = read(File, Buffer, Capacity - 1);
    close(File);
    if (Length <= 0) {
        return FALSE;
    }
    Buffer[Length] = '\0';
    return TRUE;
}

static
BOOLEAN
RtlReadLinuxSysfsULongLong(
    _In_z_ PCSTR Path,
    _Out_ PULONGLONG Value
    )
{
    CHAR Buffer[64];
    PCHAR End = NULL;
    ULONGLONG Parsed;

    if (!RtlReadLinuxSysfsTextFile(Path, Buffer, sizeof(Buffer))) {
        return FALSE;
    }
    errno = 0;
    Parsed = strtoull(Buffer, &End, 10);
    if (errno != 0 || End == Buffer) {
        return FALSE;
    }
    *Value = Parsed;
    return TRUE;
}

static
BOOLEAN
RtlLinuxCpuListContains(
    _In_z_ PCSTR ListText,
    _In_ ULONG CpuNumber
    )
{
    PCSTR Cursor = ListText;
    PCHAR End;
    ULONG First;
    ULONG Last;

    while (*Cursor != '\0' && *Cursor != '\n') {
        while (*Cursor == ' ' || *Cursor == '\t' || *Cursor == ',') {
            Cursor++;
        }
        if (*Cursor < '0' || *Cursor > '9') {
            break;
        }
        First = (ULONG)strtoul(Cursor, &End, 10);
        if (End == Cursor) {
            break;
        }
        Last = First;
        Cursor = End;
        if (*Cursor == '-') {
            Cursor++;
            Last = (ULONG)strtoul(Cursor, &End, 10);
            if (End == Cursor) {
                break;
            }
            Cursor = End;
        }
        if (CpuNumber >= First && CpuNumber <= Last) {
            return TRUE;
        }
    }
    return FALSE;
}

#if defined(__x86_64__) || defined(__i386__)
static
VOID
RtlQueryX86HybridFlags(
    _Out_ PBOOLEAN IsAmd,
    _Out_ PBOOLEAN KnownHybrid
    )
{
    unsigned int Eax = 0;
    unsigned int Ebx = 0;
    unsigned int Ecx = 0;
    unsigned int Edx = 0;
    unsigned int Level;
    BOOLEAN Amd = FALSE;
    BOOLEAN Hybrid = FALSE;

    if (__get_cpuid(0, &Eax, &Ebx, &Ecx, &Edx)) {
        if (Ebx == signature_AMD_ebx &&
            Ecx == signature_AMD_ecx &&
            Edx == signature_AMD_edx) {
            Amd = TRUE;
        } else if (Eax >= 7u &&
                   __get_cpuid_count(7, 0, &Eax, &Ebx, &Ecx, &Edx) &&
                   (Edx & (1u << 15)) != 0u) {
            Hybrid = TRUE;
        }
    }
    if (Amd && __get_cpuid_max(0x80000000u, NULL) >= 0x80000026u) {
        for (Level = 0; Level < 4u; Level++) {
            __cpuid_count(0x80000026u, Level, Eax, Ebx, Ecx, Edx);
            if ((Ebx & 0xffffu) == 0u) {
                break;
            }
            if ((Eax & (1u << 30)) != 0u) {
                Hybrid = TRUE;
                break;
            }
        }
    }
    *IsAmd = Amd;
    *KnownHybrid = Hybrid;
}
#endif
#endif

static
VOID
RtlFinalizeRecommendedCpuAffinity(
    _In_ const RTL_CACHE_TOPOLOGY *Topology,
    _In_reads_(Count) const RTL_AFFINITY_CANDIDATE *Candidates,
    _In_ SIZE_T Count,
    _In_ ULONGLONG WorkingSetSizeInBytes,
    _Inout_ PRTL_RECOMMENDED_CPU_AFFINITY Affinity
    )
{
    SIZE_T Index;
    ULONG MinPermittedL3 = 0;
    ULONG MaxPermittedL3 = 0;
    ULONG MatchingCount = 0;
    ULONGLONG GroupMask = 0;
    const RTL_AFFINITY_CANDIDATE *Best;

    Affinity->PermittedCpuCount = (ULONG)Count;
    if (!Count) {
        return;
    }

    for (Index = 0; Index < Count; Index++) {
        ULONG L3 = Candidates[Index].L3SizeInBytes;

        if (!L3) {
            continue;
        }
        if (!MinPermittedL3 || L3 < MinPermittedL3) {
            MinPermittedL3 = L3;
        }
        if (L3 > MaxPermittedL3) {
            MaxPermittedL3 = L3;
        }
    }
    Affinity->PermittedAsymmetricL3 =
        (BOOLEAN)(MinPermittedL3 > 0 && MaxPermittedL3 > MinPermittedL3);

    Best = RtlSelectPreferredAffinityForWorkingSet(Topology,
                                                   Candidates,
                                                   Count,
                                                   WorkingSetSizeInBytes);
    if (!Best) {
        return;
    }

    for (Index = 0; Index < Count; Index++) {
        const RTL_AFFINITY_CANDIDATE *Cpu = &Candidates[Index];

        if (!Cpu->Permitted ||
            Cpu->EfficiencyClass != Best->EfficiencyClass ||
            Cpu->L3SizeInBytes != Best->L3SizeInBytes) {
            continue;
        }
        MatchingCount++;
#ifdef PH_WINDOWS
        if (Cpu->Group == Best->Group && Cpu->Number < 64u) {
            GroupMask |= (1ULL << Cpu->Number);
        }
#else
        if ((Cpu->Number / 64u) == (Best->Number / 64u)) {
            GroupMask |= (1ULL << (Cpu->Number % 64u));
        }
#endif
    }

    Affinity->HasRecommendation = TRUE;
    Affinity->RecommendedGroupMask = GroupMask;
    Affinity->RecommendedMatchingCpuCount = MatchingCount;
    Affinity->RecommendedL3SizeInBytes = Best->L3SizeInBytes;
#ifdef PH_WINDOWS
    Affinity->RecommendedProcessorGroup = (USHORT)Best->Group;
    Affinity->RecommendedGroupProcessorIndex = (BYTE)Best->Number;
    Affinity->RecommendedCpuId = Best->Group * 64u + Best->Number;
#else
    Affinity->RecommendedProcessorGroup = (USHORT)(Best->Number / 64u);
    Affinity->RecommendedGroupProcessorIndex = (BYTE)(Best->Number % 64u);
    Affinity->RecommendedCpuId = Best->Number;
#endif
}

VOID
PhRtlQueryRecommendedCpuAffinity(
    _In_ ULONGLONG WorkingSetSizeInBytes,
    _Out_ PRTL_RECOMMENDED_CPU_AFFINITY Affinity
    )
{
    const RTL_RECOMMENDED_CPU_AFFINITY EmptyAffinity = { 0 };

    *Affinity = EmptyAffinity;
    Affinity->WorkingSetSizeInBytes = WorkingSetSizeInBytes;
    Affinity->RecommendedCpuId = 0xffffffffu;

    RtlEnsureSystemCacheTopologyInitialized();
#if defined(PH_WINDOWS) || defined(PH_LINUX)
    Affinity->Topology = SystemCacheTopology;
#else
    PhRtlQueryCacheTopology(&Affinity->Topology, NULL, 0);
#endif
    Affinity->AsymmetricL3 = RtlHasAsymmetricL3Cache(&Affinity->Topology);
    Affinity->PreferLargeL3 = (BOOLEAN)(
        Affinity->AsymmetricL3 &&
        WorkingSetSizeInBytes > Affinity->Topology.L2MaxCoreSizeInBytes
    );

#ifdef PH_WINDOWS
    {
        HANDLE Heap = GetProcessHeap();
        HMODULE Kernel;
        PRTL_GET_PROCESS_GROUP_AFFINITY GetProcessGroupsFn = NULL;
        PRTL_GET_THREAD_GROUP_AFFINITY GetGroupAffinityFn = NULL;
        PRTL_GET_THREAD_SELECTED_CPU_SETS GetThreadCpuSetsFn = NULL;
        PRTL_GET_PROCESS_DEFAULT_CPU_SETS GetDefaultCpuSetsFn = NULL;
        PRTL_GET_SYSTEM_CPU_SET_INFORMATION GetCpuSetsFn = NULL;
        GROUP_AFFINITY CurrentAffinity = { 0 };
        DWORD_PTR ProcessMask = 0;
        DWORD_PTR SystemMask = 0;
        KAFFINITY FullCurrentGroupMask = 0;
        BOOLEAN HasCurrentAffinity = FALSE;
        BOOLEAN SingleGroupRestricted = FALSE;
        BOOLEAN ThreadGroupRestricted = FALSE;
        USHORT StackGroups[64];
        PUSHORT AllowedGroups = NULL;
        USHORT AllowedGroupCount = 0;
        USHORT RequiredGroups = 64u;
        ULONG StackSetIds[64];
        PULONG AllowedSetIds = NULL;
        ULONG AllowedSetCount = 0;
        ULONG RequiredSetIds = 0;
        RTL_WIN_CPU_SET_ENTRY StackCpuSets[64];
        PBYTE CpuSetBuffer = (PBYTE)StackCpuSets;
        PVOID HeapCpuSetBuffer = NULL;
        ULONG ReturnedLength = 0;
        BOOLEAN CpuSetsFailed = FALSE;
        RTL_AFFINITY_CANDIDATE StackCandidates[256];
        PRTL_AFFINITY_CANDIDATE Candidates = StackCandidates;
        SIZE_T CandidateCapacity = ARRAYSIZE(StackCandidates);
        SIZE_T CandidateCount = 0;
        PRTL_PROCESSOR_CACHE ExtraCaches = NULL;
        SIZE_T ExtraCacheCount = 0;
        ULONG Offset;
        USHORT GroupIndex;
        ULONG SetIndex;
        ULONG BitIndex;

        Kernel = GetModuleHandleW(L"kernel32.dll");
        if (!Kernel) {
            Kernel = GetModuleHandleW(L"KernelBase.dll");
        }
        if (Kernel) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
            GetProcessGroupsFn = (PRTL_GET_PROCESS_GROUP_AFFINITY)(
                GetProcAddress(Kernel, "GetProcessGroupAffinity")
            );
            GetGroupAffinityFn = (PRTL_GET_THREAD_GROUP_AFFINITY)(
                GetProcAddress(Kernel, "GetThreadGroupAffinity")
            );
            GetThreadCpuSetsFn = (PRTL_GET_THREAD_SELECTED_CPU_SETS)(
                GetProcAddress(Kernel, "GetThreadSelectedCpuSets")
            );
            GetDefaultCpuSetsFn = (PRTL_GET_PROCESS_DEFAULT_CPU_SETS)(
                GetProcAddress(Kernel, "GetProcessDefaultCpuSets")
            );
            GetCpuSetsFn = (PRTL_GET_SYSTEM_CPU_SET_INFORMATION)(
                GetProcAddress(Kernel, "GetSystemCpuSetInformation")
            );
#ifdef _MSC_VER
#pragma warning(pop)
#endif
        }

        if (GetGroupAffinityFn &&
            GetGroupAffinityFn(GetCurrentThread(), &CurrentAffinity) &&
            CurrentAffinity.Mask != 0) {
            HasCurrentAffinity = TRUE;
        }
        if (GetProcessAffinityMask(GetCurrentProcess(),
                                   &ProcessMask,
                                   &SystemMask) &&
            ProcessMask != 0 && ProcessMask != SystemMask) {
            SingleGroupRestricted = TRUE;
        }

        if (GetCpuSetsFn && (!SingleGroupRestricted || HasCurrentAffinity)) {
            if (GetProcessGroupsFn) {
                if (GetProcessGroupsFn(GetCurrentProcess(),
                                       &RequiredGroups,
                                       StackGroups)) {
                    if (RequiredGroups > 0u && RequiredGroups <= 64u) {
                        AllowedGroups = StackGroups;
                        AllowedGroupCount = RequiredGroups;
                    } else if (RequiredGroups > 64u) {
                        CpuSetsFailed = TRUE;
                    }
                } else if (GetLastError() == ERROR_INSUFFICIENT_BUFFER &&
                           RequiredGroups > 64u) {
                    AllowedGroups = (PUSHORT)HeapAlloc(
                        Heap,
                        0,
                        (SIZE_T)RequiredGroups * sizeof(USHORT)
                    );
                    if (AllowedGroups &&
                        GetProcessGroupsFn(GetCurrentProcess(),
                                           &RequiredGroups,
                                           AllowedGroups) &&
                        RequiredGroups > 0u) {
                        AllowedGroupCount = RequiredGroups;
                    } else {
                        CpuSetsFailed = TRUE;
                    }
                } else {
                    CpuSetsFailed = TRUE;
                }
            }

            if (!CpuSetsFailed && GetThreadCpuSetsFn) {
                RequiredSetIds = 0u;
                if (GetThreadCpuSetsFn(GetCurrentThread(),
                                       StackSetIds,
                                       64u,
                                       &RequiredSetIds)) {
                    if (RequiredSetIds > 0u && RequiredSetIds <= 64u) {
                        AllowedSetIds = StackSetIds;
                        AllowedSetCount = RequiredSetIds;
                    } else if (RequiredSetIds > 64u) {
                        CpuSetsFailed = TRUE;
                    }
                } else if (GetLastError() == ERROR_INSUFFICIENT_BUFFER &&
                           RequiredSetIds > 64u) {
                    AllowedSetIds = (PULONG)HeapAlloc(
                        Heap,
                        0,
                        (SIZE_T)RequiredSetIds * sizeof(ULONG)
                    );
                    if (AllowedSetIds &&
                        GetThreadCpuSetsFn(GetCurrentThread(),
                                           AllowedSetIds,
                                           RequiredSetIds,
                                           &RequiredSetIds) &&
                        RequiredSetIds > 0u) {
                        AllowedSetCount = RequiredSetIds;
                    } else {
                        CpuSetsFailed = TRUE;
                    }
                } else {
                    CpuSetsFailed = TRUE;
                }
            }

            if (!CpuSetsFailed && !AllowedSetCount && GetDefaultCpuSetsFn) {
                RequiredSetIds = 0u;
                if (GetDefaultCpuSetsFn(GetCurrentProcess(),
                                        StackSetIds,
                                        64u,
                                        &RequiredSetIds)) {
                    if (RequiredSetIds > 0u && RequiredSetIds <= 64u) {
                        AllowedSetIds = StackSetIds;
                        AllowedSetCount = RequiredSetIds;
                    } else if (RequiredSetIds > 64u) {
                        CpuSetsFailed = TRUE;
                    }
                } else if (GetLastError() == ERROR_INSUFFICIENT_BUFFER &&
                           RequiredSetIds > 64u) {
                    AllowedSetIds = (PULONG)HeapAlloc(
                        Heap,
                        0,
                        (SIZE_T)RequiredSetIds * sizeof(ULONG)
                    );
                    if (AllowedSetIds &&
                        GetDefaultCpuSetsFn(GetCurrentProcess(),
                                            AllowedSetIds,
                                            RequiredSetIds,
                                            &RequiredSetIds) &&
                        RequiredSetIds > 0u) {
                        AllowedSetCount = RequiredSetIds;
                    } else {
                        CpuSetsFailed = TRUE;
                    }
                } else {
                    CpuSetsFailed = TRUE;
                }
            }

            if (!CpuSetsFailed &&
                !GetCpuSetsFn(CpuSetBuffer,
                              (ULONG)sizeof(StackCpuSets),
                              &ReturnedLength,
                              GetCurrentProcess(),
                              0u)) {
                if (GetLastError() == ERROR_INSUFFICIENT_BUFFER &&
                    ReturnedLength > (ULONG)sizeof(StackCpuSets)) {
                    HeapCpuSetBuffer = HeapAlloc(Heap, 0, ReturnedLength);
                    if (HeapCpuSetBuffer &&
                        GetCpuSetsFn(HeapCpuSetBuffer,
                                     ReturnedLength,
                                     &ReturnedLength,
                                     GetCurrentProcess(),
                                     0u)) {
                        CpuSetBuffer = (PBYTE)HeapCpuSetBuffer;
                    } else {
                        CpuSetsFailed = TRUE;
                    }
                } else {
                    CpuSetsFailed = TRUE;
                }
            }

            if (!CpuSetsFailed) {
                USHORT MaxGroupSeen = 0;
                SIZE_T TotalEntries = 0;

                Offset = 0u;
                while (Offset + sizeof(RTL_WIN_CPU_SET_ENTRY) <=
                       ReturnedLength) {
                    const RTL_WIN_CPU_SET_ENTRY *Entry =
                        (const RTL_WIN_CPU_SET_ENTRY *)(const void *)(
                            CpuSetBuffer + Offset
                        );

                    if (!Entry->Size || (Entry->Size & 7u) != 0u ||
                        Offset + Entry->Size > ReturnedLength) {
                        break;
                    }
                    if (Entry->Type == 0u &&
                        Entry->LogicalProcessorIndex < 64u) {
                        TotalEntries++;
                        if (Entry->Group > MaxGroupSeen) {
                            MaxGroupSeen = Entry->Group;
                        }
                        if (HasCurrentAffinity &&
                            Entry->Group == CurrentAffinity.Group) {
                            FullCurrentGroupMask |=
                                ((KAFFINITY)1 << Entry->LogicalProcessorIndex);
                        }
                    }
                    Offset += Entry->Size;
                }

                if (HasCurrentAffinity &&
                    FullCurrentGroupMask != 0 &&
                    (CurrentAffinity.Mask & FullCurrentGroupMask) !=
                        FullCurrentGroupMask) {
                    ThreadGroupRestricted = TRUE;
                }

                if (TotalEntries > CandidateCapacity) {
                    PRTL_AFFINITY_CANDIDATE HeapCandidates =
                        (PRTL_AFFINITY_CANDIDATE)HeapAlloc(
                            Heap,
                            0,
                            TotalEntries * sizeof(*HeapCandidates)
                        );
                    if (HeapCandidates) {
                        Candidates = HeapCandidates;
                        CandidateCapacity = TotalEntries;
                    }
                }

                if (((SIZE_T)MaxGroupSeen + 1u) * 64u >
                    RTL_CACHED_PROCESSOR_LIMIT) {
                    RTL_CACHE_TOPOLOGY UnusedTopology;

                    ExtraCacheCount = ((SIZE_T)MaxGroupSeen + 1u) * 64u;
                    ExtraCaches = (PRTL_PROCESSOR_CACHE)HeapAlloc(
                        Heap,
                        0,
                        ExtraCacheCount * sizeof(*ExtraCaches)
                    );
                    if (ExtraCaches) {
                        PhRtlQueryCacheTopology(&UnusedTopology,
                                                ExtraCaches,
                                                ExtraCacheCount);
                    }
                }

                Offset = 0u;
                while (Offset + sizeof(RTL_WIN_CPU_SET_ENTRY) <=
                       ReturnedLength &&
                       CandidateCount < CandidateCapacity) {
                    const RTL_WIN_CPU_SET_ENTRY *Entry =
                        (const RTL_WIN_CPU_SET_ENTRY *)(const void *)(
                            CpuSetBuffer + Offset
                        );

                    if (!Entry->Size || (Entry->Size & 7u) != 0u ||
                        Offset + Entry->Size > ReturnedLength) {
                        break;
                    }
                    Offset += Entry->Size;
                    if (Entry->Type != 0u ||
                        Entry->LogicalProcessorIndex >= 64u ||
                        ((Entry->AllFlags & 0x2u) != 0u &&
                         (Entry->AllFlags & 0x4u) == 0u)) {
                        continue;
                    }
                    if (SingleGroupRestricted &&
                        (Entry->Group != CurrentAffinity.Group ||
                         (ProcessMask &
                          ((DWORD_PTR)1 << Entry->LogicalProcessorIndex)) ==
                             0)) {
                        continue;
                    }
                    if (ThreadGroupRestricted &&
                        (Entry->Group != CurrentAffinity.Group ||
                         (CurrentAffinity.Mask &
                          ((KAFFINITY)1 << Entry->LogicalProcessorIndex)) ==
                             0)) {
                        continue;
                    }
                    if (AllowedGroupCount > 0u && AllowedGroups) {
                        BOOLEAN InGroup = FALSE;

                        for (GroupIndex = 0u;
                             GroupIndex < AllowedGroupCount;
                             GroupIndex++) {
                            if (AllowedGroups[GroupIndex] == Entry->Group) {
                                InGroup = TRUE;
                                break;
                            }
                        }
                        if (!InGroup) {
                            continue;
                        }
                    }
                    if (AllowedSetCount > 0u && AllowedSetIds) {
                        BOOLEAN InSet = FALSE;

                        for (SetIndex = 0u;
                             SetIndex < AllowedSetCount;
                             SetIndex++) {
                            if (AllowedSetIds[SetIndex] == Entry->Id) {
                                InSet = TRUE;
                                break;
                            }
                        }
                        if (!InSet) {
                            continue;
                        }
                    }

                    {
                        SIZE_T Flat = (SIZE_T)Entry->Group * 64u +
                                      Entry->LogicalProcessorIndex;
                        ULONG L3 = 0;
                        RTL_AFFINITY_CANDIDATE Candidate;

                        if (Flat < RTL_CACHED_PROCESSOR_LIMIT) {
                            L3 = SystemProcessorCaches[Flat].L3;
                        } else if (ExtraCaches && Flat < ExtraCacheCount) {
                            L3 = ExtraCaches[Flat].L3;
                        }
                        Candidate.EfficiencyClass = Entry->EfficiencyClass;
                        Candidate.SchedulingClass = Entry->SchedulingClass;
                        Candidate.Group = Entry->Group;
                        Candidate.Number = Entry->LogicalProcessorIndex;
                        Candidate.L3SizeInBytes = L3;
                        Candidate.Permitted = TRUE;
                        Candidates[CandidateCount++] = Candidate;
                    }
                }
            }
        }

        if (!GetCpuSetsFn && !CandidateCount && ProcessMask != 0) {
            for (BitIndex = 0; BitIndex < (ULONG)(sizeof(DWORD_PTR) * 8u);
                 BitIndex++) {
                RTL_AFFINITY_CANDIDATE Candidate;

                if ((ProcessMask & ((DWORD_PTR)1 << BitIndex)) == 0) {
                    continue;
                }
                if (HasCurrentAffinity &&
                    CurrentAffinity.Group == 0 &&
                    (CurrentAffinity.Mask & ((KAFFINITY)1 << BitIndex)) == 0) {
                    continue;
                }
                Candidate.EfficiencyClass = 0;
                Candidate.SchedulingClass = 0;
                Candidate.Group = 0;
                Candidate.Number = BitIndex;
                Candidate.L3SizeInBytes =
                    BitIndex < RTL_CACHED_PROCESSOR_LIMIT ?
                    SystemProcessorCaches[BitIndex].L3 : 0;
                Candidate.Permitted = TRUE;
                if (CandidateCount < CandidateCapacity) {
                    Candidates[CandidateCount++] = Candidate;
                }
            }
        }

        RtlFinalizeRecommendedCpuAffinity(&Affinity->Topology,
                                          Candidates,
                                          CandidateCount,
                                          WorkingSetSizeInBytes,
                                          Affinity);

        if (ExtraCaches) {
            HeapFree(Heap, 0, ExtraCaches);
        }
        if (Candidates != StackCandidates) {
            HeapFree(Heap, 0, Candidates);
        }
        if (HeapCpuSetBuffer) {
            HeapFree(Heap, 0, HeapCpuSetBuffer);
        }
        if (AllowedSetIds && AllowedSetIds != StackSetIds) {
            HeapFree(Heap, 0, AllowedSetIds);
        }
        if (AllowedGroups && AllowedGroups != StackGroups) {
            HeapFree(Heap, 0, AllowedGroups);
        }
    }
#elif defined(PH_LINUX)
    {
        unsigned long StackMask[16];
        unsigned long *Mask = StackMask;
        SIZE_T MaskWords = ARRAYSIZE(StackMask);
        SIZE_T MaskBytes = sizeof(StackMask);
        long ReturnedBytes = -1;
        SIZE_T MaxCpuBits;
        SIZE_T WordIndex;
        ULONG BitIndex;
        ULONG PermittedCount = 0;
        ULONG MaxCpuSeen = 0;
        RTL_AFFINITY_CANDIDATE StackCandidates[256];
        PRTL_AFFINITY_CANDIDATE Candidates = StackCandidates;
        ULONGLONG StackCaps[256];
        PULONGLONG Caps = StackCaps;
        ULONGLONG StackFreqs[256];
        PULONGLONG Freqs = StackFreqs;
        ULONGLONG StackCppcs[256];
        PULONGLONG Cppcs = StackCppcs;
        PRTL_PROCESSOR_CACHE ExtraCaches = NULL;
        SIZE_T ExtraCacheCount = 0;
        SIZE_T CandidateCount = 0;
        CHAR CoreList[1024];
        CHAR AtomList[1024];
        CHAR LowPowerList[1024];
        BOOLEAN HaveCoreList;
        BOOLEAN HaveAtomList;
        BOOLEAN HaveLowPowerList;
        BOOLEAN HavePmuTiers;
        BOOLEAN AllCap = TRUE;
        BOOLEAN AllFreq = TRUE;
        BOOLEAN AllCppc = TRUE;
        ULONGLONG MinCap = ~0ULL;
        ULONGLONG MaxCap = 0;
        ULONGLONG MinFreq = ~0ULL;
        ULONGLONG MaxFreq = 0;
        ULONGLONG MinCppc = ~0ULL;
        ULONGLONG MaxCppc = 0;
        BOOLEAN DistinctCap;
        BOOLEAN DistinctFreq;
        BOOLEAN DistinctCppc;
        BOOLEAN IsAmd = FALSE;
        BOOLEAN KnownHybrid = FALSE;
        BOOLEAN UseOsTiers;
        SIZE_T Index;

        for (;;) {
            memset(Mask, 0, MaskBytes);
            ReturnedBytes = syscall(SYS_sched_getaffinity, 0, MaskBytes, Mask);
            if (ReturnedBytes > 0) {
                break;
            }
            if (errno != EINVAL || MaskWords >= 16384u) {
                if (Mask != StackMask) {
                    free(Mask);
                }
                return;
            }
            if (Mask != StackMask) {
                free(Mask);
            }
            MaskWords *= 2u;
            MaskBytes = MaskWords * sizeof(unsigned long);
            Mask = (unsigned long *)malloc(MaskBytes);
            if (!Mask) {
                return;
            }
        }

        MaxCpuBits = (SIZE_T)ReturnedBytes * 8u;
        for (WordIndex = 0;
             WordIndex < (SIZE_T)ReturnedBytes / sizeof(unsigned long);
             WordIndex++) {
            unsigned long Word = Mask[WordIndex];

            while (Word != 0UL) {
                ULONG Bit = (ULONG)__builtin_ctzl(Word);
                ULONG Cpu = (ULONG)(WordIndex * sizeof(unsigned long) * 8u +
                                    Bit);

                PermittedCount++;
                if (Cpu > MaxCpuSeen) {
                    MaxCpuSeen = Cpu;
                }
                Word &= (Word - 1UL);
            }
        }

        if (!PermittedCount) {
            if (Mask != StackMask) {
                free(Mask);
            }
            return;
        }

        if (PermittedCount > ARRAYSIZE(StackCandidates)) {
            Candidates = (PRTL_AFFINITY_CANDIDATE)malloc(
                (SIZE_T)PermittedCount * sizeof(*Candidates)
            );
            Caps = (PULONGLONG)malloc((SIZE_T)PermittedCount * sizeof(*Caps));
            Freqs = (PULONGLONG)malloc((SIZE_T)PermittedCount * sizeof(*Freqs));
            Cppcs = (PULONGLONG)malloc((SIZE_T)PermittedCount * sizeof(*Cppcs));
            if (!Candidates || !Caps || !Freqs || !Cppcs) {
                goto LinuxCleanup;
            }
        }

        if ((SIZE_T)MaxCpuSeen + 1u > RTL_CACHED_PROCESSOR_LIMIT) {
            RTL_CACHE_TOPOLOGY UnusedTopology;

            ExtraCacheCount = (SIZE_T)MaxCpuSeen + 1u;
            ExtraCaches = (PRTL_PROCESSOR_CACHE)malloc(
                ExtraCacheCount * sizeof(*ExtraCaches)
            );
            if (ExtraCaches) {
                PhRtlQueryCacheTopology(&UnusedTopology,
                                        ExtraCaches,
                                        ExtraCacheCount);
            }
        }

        HaveCoreList = RtlReadLinuxSysfsTextFile("/sys/devices/cpu_core/cpus",
                                                 CoreList,
                                                 sizeof(CoreList));
        HaveAtomList = RtlReadLinuxSysfsTextFile("/sys/devices/cpu_atom/cpus",
                                                 AtomList,
                                                 sizeof(AtomList));
        HaveLowPowerList = RtlReadLinuxSysfsTextFile(
            "/sys/devices/cpu_lowpower/cpus",
            LowPowerList,
            sizeof(LowPowerList)
        );
        HavePmuTiers = (BOOLEAN)(HaveCoreList || HaveAtomList ||
                                 HaveLowPowerList);

#if defined(__x86_64__) || defined(__i386__)
        RtlQueryX86HybridFlags(&IsAmd, &KnownHybrid);
#endif

        for (WordIndex = 0;
             WordIndex * sizeof(unsigned long) * 8u < MaxCpuBits;
             WordIndex++) {
            unsigned long Word = Mask[WordIndex];

            for (BitIndex = 0;
                 Word != 0UL && BitIndex < (ULONG)(sizeof(unsigned long) * 8u);
                 BitIndex++) {
                ULONG Cpu;
                ULONG Tier = 0;
                ULONG L3 = 0;
                ULONGLONG Cap = 0;
                ULONGLONG Freq = 0;
                ULONGLONG Cppc = 0;
                CHAR Path[96];

                if ((Word & (1UL << BitIndex)) == 0UL) {
                    continue;
                }
                Word &= ~(1UL << BitIndex);
                Cpu = (ULONG)(WordIndex * sizeof(unsigned long) * 8u +
                              BitIndex);

                if (HavePmuTiers) {
                    if (HaveCoreList && RtlLinuxCpuListContains(CoreList, Cpu)) {
                        Tier = 3u;
                    } else if (HaveAtomList &&
                               RtlLinuxCpuListContains(AtomList, Cpu)) {
                        Tier = 1u;
                    } else if (HaveLowPowerList &&
                               RtlLinuxCpuListContains(LowPowerList, Cpu)) {
                        Tier = 0u;
                    } else {
                        Tier = 2u;
                    }
                }

                snprintf(Path,
                         sizeof(Path),
                         "/sys/devices/system/cpu/cpu%u/cpu_capacity",
                         (unsigned)Cpu);
                if (RtlReadLinuxSysfsULongLong(Path, &Cap)) {
                    if (Cap < MinCap) {
                        MinCap = Cap;
                    }
                    if (Cap > MaxCap) {
                        MaxCap = Cap;
                    }
                } else {
                    AllCap = FALSE;
                }

                snprintf(Path,
                         sizeof(Path),
                         "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq",
                         (unsigned)Cpu);
                if (RtlReadLinuxSysfsULongLong(Path, &Freq)) {
                    if (Freq < MinFreq) {
                        MinFreq = Freq;
                    }
                    if (Freq > MaxFreq) {
                        MaxFreq = Freq;
                    }
                } else {
                    AllFreq = FALSE;
                }

                snprintf(Path,
                         sizeof(Path),
                         "/sys/devices/system/cpu/cpu%u/acpi_cppc/highest_perf",
                         (unsigned)Cpu);
                if (RtlReadLinuxSysfsULongLong(Path, &Cppc)) {
                    if (Cppc < MinCppc) {
                        MinCppc = Cppc;
                    }
                    if (Cppc > MaxCppc) {
                        MaxCppc = Cppc;
                    }
                } else {
                    AllCppc = FALSE;
                }

                if (Cpu < RTL_CACHED_PROCESSOR_LIMIT) {
                    L3 = SystemProcessorCaches[Cpu].L3;
                } else if (ExtraCaches && Cpu < ExtraCacheCount) {
                    L3 = ExtraCaches[Cpu].L3;
                }

                Caps[CandidateCount] = Cap;
                Freqs[CandidateCount] = Freq;
                Cppcs[CandidateCount] = Cppc;
                Candidates[CandidateCount].EfficiencyClass = Tier;
                Candidates[CandidateCount].SchedulingClass = 0;
                Candidates[CandidateCount].Group = 0;
                Candidates[CandidateCount].Number = Cpu;
                Candidates[CandidateCount].L3SizeInBytes = L3;
                Candidates[CandidateCount].Permitted = TRUE;
                CandidateCount++;
            }
        }

        DistinctCap = (BOOLEAN)(AllCap && MinCap != MaxCap);
        DistinctFreq = (BOOLEAN)(AllFreq && MinFreq != MaxFreq);
        DistinctCppc = (BOOLEAN)(AllCppc && MinCppc != MaxCppc);
        UseOsTiers = (BOOLEAN)(!HavePmuTiers && (!IsAmd || KnownHybrid));

        for (Index = 0; Index < CandidateCount; Index++) {
            if (Affinity->AsymmetricL3) {
                if (UseOsTiers) {
                    Candidates[Index].EfficiencyClass =
                        DistinctCap  ? Caps[Index] :
                        DistinctFreq ? Freqs[Index] :
                        DistinctCppc ? Cppcs[Index] : 0;
                }
                Candidates[Index].SchedulingClass =
                    AllCppc ? Cppcs[Index] : (AllFreq ? Freqs[Index] : 0);
            } else {
                if (!HavePmuTiers) {
                    Candidates[Index].EfficiencyClass =
                        DistinctCap ? Caps[Index] : 0;
                }
                Candidates[Index].SchedulingClass =
                    DistinctFreq ? Freqs[Index] :
                    (DistinctCppc ? Cppcs[Index] : 0);
            }
        }

        RtlFinalizeRecommendedCpuAffinity(&Affinity->Topology,
                                          Candidates,
                                          CandidateCount,
                                          WorkingSetSizeInBytes,
                                          Affinity);

LinuxCleanup:
        if (ExtraCaches) {
            free(ExtraCaches);
        }
        if (Candidates && Candidates != StackCandidates) {
            free(Candidates);
        }
        if (Caps && Caps != StackCaps) {
            free(Caps);
        }
        if (Freqs && Freqs != StackFreqs) {
            free(Freqs);
        }
        if (Cppcs && Cppcs != StackCppcs) {
            free(Cppcs);
        }
        if (Mask != StackMask) {
            free(Mask);
        }
    }
#endif
}

BOOLEAN
PhRtlPinCurrentThreadToRecommendedCpu(
    _In_ const RTL_RECOMMENDED_CPU_AFFINITY *Affinity
    )
{
    if (!Affinity || !Affinity->HasRecommendation) {
        return FALSE;
    }

#ifdef PH_WINDOWS
    {
        HMODULE Kernel;
        PRTL_SET_THREAD_GROUP_AFFINITY SetGroupAffinityFn = NULL;
        GROUP_AFFINITY Target = { 0 };

        if (Affinity->RecommendedGroupProcessorIndex >= 64u) {
            return FALSE;
        }
        Kernel = GetModuleHandleW(L"kernel32.dll");
        if (!Kernel) {
            Kernel = GetModuleHandleW(L"KernelBase.dll");
        }
        if (Kernel) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4191)
#endif
            SetGroupAffinityFn = (PRTL_SET_THREAD_GROUP_AFFINITY)(
                GetProcAddress(Kernel, "SetThreadGroupAffinity")
            );
#ifdef _MSC_VER
#pragma warning(pop)
#endif
        }
        Target.Group = Affinity->RecommendedProcessorGroup;
        Target.Mask = (KAFFINITY)1 << Affinity->RecommendedGroupProcessorIndex;
        if (SetGroupAffinityFn) {
            return (BOOLEAN)(SetGroupAffinityFn(GetCurrentThread(),
                                                &Target,
                                                NULL) != FALSE);
        }
        if (Affinity->RecommendedProcessorGroup == 0) {
            return (BOOLEAN)(SetThreadAffinityMask(GetCurrentThread(),
                                                   Target.Mask) != 0);
        }
        return FALSE;
    }
#elif defined(PH_LINUX)
    {
        SIZE_T WordBits = sizeof(unsigned long) * 8u;
        SIZE_T NeededWords = (SIZE_T)(Affinity->RecommendedCpuId / WordBits) +
                             1u;
        unsigned long StackMask[16];
        unsigned long *Mask = StackMask;
        SIZE_T MaskWords = NeededWords > ARRAYSIZE(StackMask) ?
                           NeededWords : ARRAYSIZE(StackMask);
        SIZE_T MaskBytes = MaskWords * sizeof(unsigned long);
        long PinResult;

        if (MaskWords > ARRAYSIZE(StackMask)) {
            Mask = (unsigned long *)calloc(MaskWords, sizeof(unsigned long));
            if (!Mask) {
                return FALSE;
            }
        } else {
            memset(StackMask, 0, sizeof(StackMask));
        }
        Mask[Affinity->RecommendedCpuId / WordBits] =
            1UL << (Affinity->RecommendedCpuId % WordBits);
        PinResult = syscall(SYS_sched_setaffinity, 0, MaskBytes, Mask);
        if (Mask != StackMask) {
            free(Mask);
        }
        return (BOOLEAN)(PinResult == 0);
    }
#else
    return FALSE;
#endif
}

#if defined(_M_AMD64) || defined(_M_X64) || defined(_M_IX86)
#ifdef PH_WINDOWS
HRESULT
RtlInitializeCpuFeaturesLogicalProcessors(
    _In_ PRTL Rtl
    )
/*++

Routine Description:

    This routine initializes the logical processor information of the CPU
    features structure in the provided Rtl instance.

Arguments:

    Rtl - Supplies a pointer to an RTL instance.

Return Value:

    S_OK - Success.

    PH_E_SYSTEM_CALL_FAILED - System call failed.

--*/
{
    SIZE_T Index;
    BOOL Success;
    HRESULT Result;
    DWORD LastError;
    PVOID ProcInfoBuffer;
    DWORD ProcInfoLength;
    ULONG ProcessorMaskBits;
    PCPU_CACHES Caches;
    PCPU_CACHE_LEVEL CacheLevel;
    PCACHE_DESCRIPTOR Cache;
    PCACHE_DESCRIPTOR CacheDesc;
    PRTL_CPU_FEATURES Features;
    PSYSTEM_LOGICAL_PROCESSOR_INFO_ARRAY ProcInfoArray;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION ProcInfo;

    Features = &Rtl->CpuFeatures;

    //
    // Obtain the processor info.
    //

    ProcInfoLength = 0;
    Success = GetLogicalProcessorInformation(NULL, &ProcInfoLength);
    if (Success) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    } else {
        LastError = GetLastError();
        if (LastError != ERROR_INSUFFICIENT_BUFFER) {
            SYS_ERROR(GetLogicalProcessorInformation);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto End;
        }
    }

    ProcInfoBuffer = VirtualAlloc(NULL,
                                  ProcInfoLength,
                                  MEM_COMMIT | MEM_RESERVE,
                                  PAGE_READWRITE);

    if (!ProcInfoBuffer) {
        Result = E_OUTOFMEMORY;
        goto End;
    }

    Rtl->ProcInfoBufferSizeInBytes = ProcInfoLength;

    Success = GetLogicalProcessorInformation(ProcInfoBuffer, &ProcInfoLength);
    if (!Success) {
        SYS_ERROR(GetLogicalProcessorInformation);
        Result = PH_E_SYSTEM_CALL_FAILED;
        goto End;
    }

    ProcInfoArray = &Features->ProcInfoArray;
    ProcInfoArray->Count = ProcInfoLength / sizeof(*ProcInfo);
    ProcInfoArray->SizeInBytes = ProcInfoLength;

    ProcInfoArray->ProcInfo = (
        (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION)ProcInfoBuffer
    );

    Caches = &Features->Caches;

    for (Index = 0; Index < ProcInfoArray->Count; Index++) {

        ProcInfo = &ProcInfoArray->ProcInfo[Index];

        switch (ProcInfo->Relationship) {
            case RelationNumaNode:
                Features->NumaNodeCount++;
                break;

            case RelationProcessorCore:
                Features->ProcessorCoreCount++;

                ProcessorMaskBits = (ULONG)(
                    Rtl->PopulationCountPointer(ProcInfo->ProcessorMask)
                );
                Features->LogicalProcessorCount += ProcessorMaskBits;
                break;

            case RelationProcessorPackage:
                Features->ProcessorPackageCount++;
                break;

            case RelationCache:
                CacheDesc = &ProcInfo->Cache;

                if (CacheDesc->Level > 4) {
                    break;
                }

                Caches->NumberOfLevels = max(Caches->NumberOfLevels,
                                             CacheDesc->Level);

                CacheLevel = &Caches->Level[CacheDesc->Level-1];
                Cache = &CacheLevel->AsArray[CacheDesc->Type];
                if (Cache->Level == 0) {
                    CopyMemoryInline(Cache, CacheDesc, sizeof(*Cache));
                } else {
                    Cache->Size += CacheDesc->Size;
                }
                break;

            case RelationAll:
                break;

            case RelationGroup:
                break;

            case RelationNumaNodeEx:
                break;

            case RelationProcessorDie:
                break;

            case RelationProcessorModule:
                break;

            default:
                break;
        }

    }

    Features->Flags.HasProcessorInformation = TRUE;
    Result = S_OK;

    //
    // Intentional follow-on.
    //

End:

    return Result;
}
#endif // PH_WINDOWS

_Use_decl_annotations_
HRESULT
RtlInitializeCpuFeatures(
    PRTL Rtl
    )
/*++

Routine Description:

    This routine calls the x86/x64 CPUID function and initializes the CPU
    features structure in the provided Rtl instance.

Arguments:

    Rtl - Supplies a pointer to an RTL instance.

Return Value:

    S_OK - Success.

    PH_E_SYSTEM_CALL_FAILED - System call failed.

--*/
{
    HRESULT Result;
    CPU_INFO CpuInfo;
    PRTL_CPU_FEATURES Features;
    const LONG BaseExtendedId = 0x80000000;
    LONG ExtendedId;
    LONG HighestId;
    LONG HighestExtendedId;
    PSTRING Brand;

    Features = &Rtl->CpuFeatures;
    ZeroStruct(CpuInfo);

#ifdef PH_WINDOWS
#define CPUID(Func) __cpuid((PINT)&CpuInfo.AsIntArray, Func)
#define CPUIDEX(Func, Sub) __cpuidex((PINT)&CpuInfo.AsIntArray, Func, Sub)
#else
#define CPUID(Func)                                                   \
    __cpuid(Func, CpuInfo.Eax, CpuInfo.Ebx, CpuInfo.Ecx, CpuInfo.Edx)
#define CPUIDEX(Func, Sub)                                            \
    __cpuid_count(Func, Sub,                                          \
                  CpuInfo.Eax, CpuInfo.Ebx, CpuInfo.Ecx, CpuInfo.Edx)
#endif

    CPUID(0);
    HighestId = CpuInfo.Eax;

    Features->Vendor.IsIntel = (
        CpuInfo.Ebx == (LONG)'uneG' &&
        CpuInfo.Ecx == (LONG)'letn' &&
        CpuInfo.Edx == (LONG)'Ieni'
    );

    if (!Features->Vendor.IsIntel) {
        Features->Vendor.IsAMD = (
            CpuInfo.Ebx == (LONG)'htuA' &&
            CpuInfo.Ecx == (LONG)'DMAc' &&
            CpuInfo.Edx == (LONG)'itne'
        );

        if (!Features->Vendor.IsAMD) {
            Features->Vendor.Unknown = TRUE;
        }
    }

    if (HighestId >= 1) {
        ZeroStruct(CpuInfo);
        CPUIDEX(1, 0);

        Features->F1Ecx.AsLong = CpuInfo.Ecx;
        Features->F1Edx.AsLong = CpuInfo.Edx;
    }

    if (HighestId >= 7) {
        ZeroStruct(CpuInfo);
        CPUIDEX(7, 0);

        Features->F7Ebx.AsLong = CpuInfo.Ebx;
        Features->F7Ecx.AsLong = CpuInfo.Ecx;
    }

    ZeroStruct(CpuInfo);
    CPUID(BaseExtendedId);
    HighestExtendedId = CpuInfo.Eax;

    ExtendedId = BaseExtendedId + 1;
    if (HighestExtendedId >= ExtendedId) {
        ZeroStruct(CpuInfo);
        CPUIDEX(ExtendedId, 0);

        Features->F81Ecx.AsLong = CpuInfo.Ecx;
        Features->F81Edx.AsLong = CpuInfo.Edx;
    }

    Features->HighestFeatureId = HighestId;
    Features->HighestExtendedFeatureId = HighestExtendedId;

    if (Features->Vendor.IsIntel) {
        Features->Intel.HLE = Features->HLE;
        Features->Intel.RTM = Features->RTM;
        Features->Intel.BMI1 = Features->BMI1;
        Features->Intel.BMI2 = Features->BMI2;
        Features->Intel.LZCNT = Features->LZCNT;
        Features->Intel.POPCNT = Features->POPCNT;
        Features->Intel.SYSCALL = Features->SYSCALLSYSRET;
        Features->Intel.RDTSCP = Features->RDTSCP_IA32_TSC_AUX;
    } else if (Features->Vendor.IsAMD) {
        LONG F81Ecx;
        LONG F81Edx;

        F81Ecx = Features->F81Ecx.AsLong;
        F81Edx = Features->F81Edx.AsLong;

        Features->AMD.ABM = BooleanFlagOn(F81Ecx, 1 << 5);
        Features->AMD.SSE4A = BooleanFlagOn(F81Ecx, 1 << 6);
        Features->AMD.XOP = BooleanFlagOn(F81Ecx, 1 << 11);
        Features->AMD.TBM = BooleanFlagOn(F81Ecx, 1 << 21);
        Features->AMD.SVM = BooleanFlagOn(F81Ecx, 1 << 2);
        Features->AMD.IBS = BooleanFlagOn(F81Ecx, 1 << 10);
        Features->AMD.LWP = BooleanFlagOn(F81Ecx, 1 << 15);
        Features->AMD.MMXEXT = BooleanFlagOn(F81Edx, 1 << 22);
        Features->AMD.THREEDNOW = BooleanFlagOn(F81Edx, 1u << 31);
        Features->AMD.THREEDNOWEXT = BooleanFlagOn(F81Edx, 1 << 30);
    }

    //
    // Capture the CPU brand string if available.
    //

    Brand = &Features->Brand;
    Brand->Length = 0;
    Brand->MaximumLength = sizeof(Features->BrandBuffer);
    Brand->Buffer = (PCHAR)&Features->BrandBuffer;

    if (HighestExtendedId >= (BaseExtendedId + 4)) {

        CPUID(BaseExtendedId + 2);
        CopyMemory(Brand->Buffer, CpuInfo.AsCharArray, 16);

        CPUID(BaseExtendedId + 3);
        CopyMemory(Brand->Buffer + 16, CpuInfo.AsCharArray, 16);

        CPUID(BaseExtendedId + 4);
        CopyMemory(Brand->Buffer + 32, CpuInfo.AsCharArray, 16);

        Brand->Buffer[48] = '\0';
        Brand->Length = (USHORT)strlen(Brand->Buffer);
        _Analysis_assume_(Brand->Length <= 48);
        ASSERT(Brand->Length < Brand->MaximumLength);

        //
        // Disable the following warning:
        //
        //  warning C6385: Reading invalid data from 'Brand->Buffer':
        //      the readable size is '_Old_13`16' bytes, but
        //      'Brand->Length' bytes may be read.
        //

#pragma warning(push)
#pragma warning(disable: 6385)
        ASSERT(Brand->Buffer[Brand->Length] == '\0');
#pragma warning(pop)

    }

    //
    // Initialize the bit manipulation features next, then the processor info
    // (which needs PopulationCount).
    //

    Result = RtlInitializeBitManipulationFunctionPointers(Rtl);
    if (FAILED(Result)) {
        PH_ERROR(RtlInitializeBitManipulationFunctionPointers, Result);
        goto End;
    }

#ifdef PH_WINDOWS
    Result = RtlInitializeCpuFeaturesLogicalProcessors(Rtl);
    if (FAILED(Result)) {
        PH_ERROR(RtlInitializeCpuFeaturesLogicalProcessors, Result);
        goto End;
    }
#endif
    RtlInitializeCacheTopology(Features);

    //
    // Intentional follow-on.
    //

End:

    return Result;
}

_Use_decl_annotations_
HRESULT
RtlInitializeBitManipulationFunctionPointers(
    PRTL Rtl
    )
/*++

Routine Description:

    This routine initializes the bit mainpulation function pointers in the
    provided Rtl instance based on the CPU features.

Arguments:

    Rtl - Supplies a pointer to an RTL instance.

Return Value:

    S_OK - Success.

--*/
{
    PRTL_CPU_FEATURES Features;
    PRTL_BIT_MANIPULATION_FUNCTIONS Functions;

    Features = &Rtl->CpuFeatures;
    Functions = &Rtl->RtlBitManipulationFunctions;

    if (Features->Vendor.IsIntel != FALSE) {

#define EXPAND_AS_INTEL_FUNCTION_ASSIGNMENT(Upper,        \
                                            Name,         \
                                            IntelFeature, \
                                            Unused4)      \
    if (Features->Intel.IntelFeature != FALSE) {          \
        Functions->Name = Name##_##IntelFeature;          \
    } else {                                              \
        Functions->Name = Name##_C;                       \
    }

    RTL_BIT_MANIPULATION_FUNCTION_TABLE_ENTRY(
        EXPAND_AS_INTEL_FUNCTION_ASSIGNMENT
    )

#undef EXPAND_AS_INTEL_FUNCTION_ASSIGNMENT

    } else if (Features->Vendor.IsAMD != FALSE) {

#define EXPAND_AS_AMD_FUNCTION_ASSIGNMENT(Upper,        \
                                          Name,         \
                                          IntelFeature, \
                                          AmdFeature)   \
    if (Features->AMD.AmdFeature != FALSE) {            \
        Functions->Name = Name##_##IntelFeature;        \
    } else {                                            \
        Functions->Name = Name##_C;                     \
    }

    RTL_BIT_MANIPULATION_FUNCTION_TABLE_ENTRY(EXPAND_AS_AMD_FUNCTION_ASSIGNMENT)

#undef EXPAND_AS_AMD_FUNCTION_ASSIGNMENT

    } else {

#define EXPAND_AS_C_FUNCTION_ASSIGNMENT(Upper, Name, Unused3, Unused4) \
    Functions->Name = Name##_C;

    RTL_BIT_MANIPULATION_FUNCTION_TABLE_ENTRY(EXPAND_AS_C_FUNCTION_ASSIGNMENT);

#undef EXPAND_AS_C_FUNCTION_ASSIGNMENT

    }

    return S_OK;

}
#else // non-x86

_Use_decl_annotations_
HRESULT
RtlInitializeCpuFeatures(
    PRTL Rtl
    )
{
    ZeroStruct(Rtl->CpuFeatures);
    RtlInitializeCacheTopology(&Rtl->CpuFeatures);
    return RtlInitializeBitManipulationFunctionPointers(Rtl);
}

_Use_decl_annotations_
HRESULT
RtlInitializeBitManipulationFunctionPointers(
    PRTL Rtl
    )
{
    PRTL_BIT_MANIPULATION_FUNCTIONS Functions;

    Functions = &Rtl->RtlBitManipulationFunctions;

#define EXPAND_AS_C_FUNCTION_ASSIGNMENT(Upper, Name, Unused3, Unused4) \
    Functions->Name = Name##_C;

    RTL_BIT_MANIPULATION_FUNCTION_TABLE_ENTRY(EXPAND_AS_C_FUNCTION_ASSIGNMENT);

#undef EXPAND_AS_C_FUNCTION_ASSIGNMENT

    return S_OK;
}

#endif // defined(_M_AMD64) || defined(_M_X64) || defined(_M_IX86)

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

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


#ifdef PH_WINDOWS

//
// As we don't link to the CRT, we don't get a __C_specific_handler entry,
// which the linker will complain about as soon as we use __try/__except.
// What we do is define a __C_specific_handler_impl pointer to the original
// function (that lives in ntoskrnl), then implement our own function by the
// same name that calls the underlying impl pointer.  In order to do this
// we have to disable some compiler/linker warnings regarding mismatched
// stuff.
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
    // Calculate the number of symbols in the function pointer array.
    //

    NumberOfSymbols = sizeof(RTL_FUNCTIONS) / sizeof(ULONG_PTR);
    ASSERT(NumberOfSymbols == ARRAYSIZE(Names));

    //
    // Load the symbols.
    //

    Success = LoadSymbolsFromMultipleModules(Names,
                                             NumberOfSymbols,
                                             (PULONG_PTR)&Rtl->RtlFunctions,
                                             NumberOfSymbols,
                                             Rtl->Modules,
                                             (USHORT)Rtl->NumberOfModules,
                                             &FailedBitmap,
                                             &NumberOfResolvedSymbols);

    if (!Success) {
        Result = PH_E_RTL_LOAD_SYMBOLS_FROM_MULTIPLE_MODULES_FAILED;
        goto Error;
    }

    ASSERT(NumberOfSymbols == NumberOfResolvedSymbols);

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
    Rtl->RtlUnicodeStringToInt64 = RtlUnicodeStringToInt64;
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
static RTL_CACHE_TOPOLOGY SystemCacheTopology;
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

    PhRtlQueryCacheTopology(&SystemCacheTopology, NULL, 0);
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
    PhRtlQueryCacheTopology(&SystemCacheTopology, NULL, 0);
}
#endif

static
VOID
RtlInitializeCacheTopology(
    _Inout_ PRTL_CPU_FEATURES Features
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
#if defined(PH_WINDOWS) || defined(PH_LINUX)
    Features->CacheTopology = SystemCacheTopology;
#else
    PhRtlQueryCacheTopology(&Features->CacheTopology, NULL, 0);
#endif
    Features->Flags.HasAsymmetricL3Cache =
        RtlHasAsymmetricL3Cache(&Features->CacheTopology);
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

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CuLocality.c

Abstract:

    This module implements the CUDA locality helpers declared in
    CuLocality.h: locality-domain partitions built on green contexts,
    large device allocations through the virtual memory management API,
    a persisting L2 access window, and host placement near the device.

    The module declares the handful of driver structures it needs and
    resolves every driver entry point by name when first used.  It does
    not include the driver header, so the same source builds against any
    CUDA 12 or 13 toolkit and runs against any driver.  An entry point the
    driver does not export simply leaves its facility unavailable.

--*/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../PerfectHash/CuLocality.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PH_WINDOWS
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>
#endif

//
// Host topology, thread affinity, memory policy and transparent huge
// pages use Linux interfaces.  Any other host still gets page-aligned
// staging memory, and reports the rest as unavailable.
//

#ifdef PH_LINUX
#include <sched.h>
#include <sys/syscall.h>
#endif

//
// Driver constants.  The names follow the driver header.
//

#define PH_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define PH_CU_DEVICE_ATTRIBUTE_PCI_BUS_ID 33
#define PH_CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID 34
#define PH_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE 38
#define PH_CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID 50
#define PH_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define PH_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define PH_CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED 86
#define PH_CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS 88
#define PH_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN 97
#define PH_CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES 100
#define PH_CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED 102
#define PH_CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE 108
#define PH_CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE 109
#define PH_CU_DEVICE_ATTRIBUTE_NUMA_CONFIG 130
#define PH_CU_DEVICE_ATTRIBUTE_NUMA_ID 131
#define PH_CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID 134
#define PH_CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT 149
#define PH_CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT 157

#define PH_CU_DEVICE_NUMA_CONFIG_NUMA_NODE 1

#define PH_CU_DEV_RESOURCE_TYPE_SM 1
#define PH_CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID 0x2
#define PH_CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING 0x1
#define PH_CU_GREEN_CTX_DEFAULT_STREAM 0x1
#define PH_CU_STREAM_NON_BLOCKING 0x1

#define PH_CU_MEM_LOCATION_TYPE_DEVICE 1
#define PH_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN 6
#define PH_CU_MEM_ALLOCATION_TYPE_PINNED 1
#define PH_CU_MEM_ACCESS_FLAGS_PROT_READWRITE 3
#define PH_CU_MEM_ALLOC_GRANULARITY_RECOMMENDED 1

#define PH_CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW 1
#define PH_CU_ACCESS_PROPERTY_STREAMING 1
#define PH_CU_ACCESS_PROPERTY_PERSISTING 2
#define PH_CU_LIMIT_PERSISTING_L2_CACHE_SIZE 6

//
// Driver structures.  The resource is 144 bytes in every release that
// has green contexts: later releases reuse the tail of the union for a
// link to the next resource.
//

typedef struct _PH_CU_DEV_SM_RESOURCE {
    unsigned int SmCount;
    unsigned int MinSmPartitionSize;
    unsigned int SmCoscheduledAlignment;
    unsigned int Flags;
    unsigned int LocalityDomainId;
} PH_CU_DEV_SM_RESOURCE;

typedef struct _PH_CU_DEV_RESOURCE {
    int Type;
    unsigned char InternalPadding[92];
    union {
        PH_CU_DEV_SM_RESOURCE Sm;
        unsigned char Oversize[40];
    };
    struct _PH_CU_DEV_RESOURCE *NextResource;
} PH_CU_DEV_RESOURCE, *PPH_CU_DEV_RESOURCE;

C_ASSERT(sizeof(PVOID) != 8 || sizeof(PH_CU_DEV_RESOURCE) == 144);

typedef struct _PH_CU_DEV_SM_RESOURCE_GROUP_PARAMS {
    unsigned int SmCount;
    unsigned int CoscheduledSmCount;
    unsigned int PreferredCoscheduledSmCount;
    unsigned int Flags;
    unsigned int LocalityDomainId;
    unsigned int Reserved[11];
} PH_CU_DEV_SM_RESOURCE_GROUP_PARAMS;

C_ASSERT(sizeof(PH_CU_DEV_SM_RESOURCE_GROUP_PARAMS) == 64);

typedef struct _PH_CU_MEM_LOCATION {
    int Type;
    union {
        int Id;
        struct {
            unsigned char DeviceId;
            unsigned char LocalityDomainId;
        } Localized;
    };
} PH_CU_MEM_LOCATION;

typedef struct _PH_CU_MEM_ALLOCATION_PROP {
    int Type;
    int RequestedHandleTypes;
    PH_CU_MEM_LOCATION Location;
    void *Win32HandleMetaData;
    struct {
        unsigned char CompressionType;
        unsigned char GpuDirectRdmaCapable;
        unsigned short Usage;
        unsigned char Reserved[4];
    } AllocFlags;
} PH_CU_MEM_ALLOCATION_PROP;

C_ASSERT(sizeof(PVOID) != 8 || sizeof(PH_CU_MEM_ALLOCATION_PROP) == 32);

typedef struct _PH_CU_MEM_ACCESS_DESC {
    PH_CU_MEM_LOCATION Location;
    int Flags;
} PH_CU_MEM_ACCESS_DESC;

//
// The stream attribute value is a 64-byte union in the driver.
//

typedef union _PH_CU_STREAM_ATTRIBUTE_VALUE {
    struct {
        void *Base;
        size_t Bytes;
        float HitRatio;
        int HitProperty;
        int MissProperty;
    } Window;
    char Padding[64];
} PH_CU_STREAM_ATTRIBUTE_VALUE;

//
// Driver entry points.  Each row names the member and the exported
// symbol.  Members after the required set may be NULL.
//

#define PH_CU_DRIVER_TABLE(Required, Optional)                             \
    Required(Init, "cuInit",                                               \
             int, (unsigned int))                                          \
    Required(DeviceGetCount, "cuDeviceGetCount",                           \
             int, (int *))                                                 \
    Required(DeviceGet, "cuDeviceGet",                                     \
             int, (int *, int))                                            \
    Required(DeviceGetAttribute, "cuDeviceGetAttribute",                   \
             int, (int *, int, int))                                       \
    Required(MemAlloc, "cuMemAlloc_v2",                                    \
             int, (unsigned long long *, size_t))                          \
    Required(MemFree, "cuMemFree_v2",                                      \
             int, (unsigned long long))                                    \
    Optional(CtxGetCurrent, "cuCtxGetCurrent",                             \
             int, (void **))                                               \
    Optional(CtxSynchronize, "cuCtxSynchronize",                           \
             int, (void))                                                  \
    Optional(StreamDestroy, "cuStreamDestroy_v2",                          \
             int, (void *))                                                \
    Optional(StreamSetAttribute, "cuStreamSetAttribute",                   \
             int, (void *, int, const PH_CU_STREAM_ATTRIBUTE_VALUE *))     \
    Optional(CtxSetLimit, "cuCtxSetLimit",                                 \
             int, (int, size_t))                                           \
    Optional(CtxGetLimit, "cuCtxGetLimit",                                 \
             int, (size_t *, int))                                         \
    Optional(CtxResetPersistingL2Cache, "cuCtxResetPersistingL2Cache",     \
             int, (void))                                                  \
    Optional(DeviceGetDevResource, "cuDeviceGetDevResource",               \
             int, (int, PPH_CU_DEV_RESOURCE, int))                         \
    Optional(DevSmResourceSplitByCount, "cuDevSmResourceSplitByCount",     \
             int, (PPH_CU_DEV_RESOURCE, unsigned int *,                    \
                   const PH_CU_DEV_RESOURCE *, PPH_CU_DEV_RESOURCE,        \
                   unsigned int, unsigned int))                            \
    Optional(DevSmResourceSplit, "cuDevSmResourceSplit",                   \
             int, (PPH_CU_DEV_RESOURCE, unsigned int,                      \
                   const PH_CU_DEV_RESOURCE *, PPH_CU_DEV_RESOURCE,        \
                   unsigned int, PH_CU_DEV_SM_RESOURCE_GROUP_PARAMS *))    \
    Optional(DevResourceGenerateDesc, "cuDevResourceGenerateDesc",         \
             int, (void **, PPH_CU_DEV_RESOURCE, unsigned int))            \
    Optional(GreenCtxCreate, "cuGreenCtxCreate",                           \
             int, (void **, void *, int, unsigned int))                    \
    Optional(GreenCtxDestroy, "cuGreenCtxDestroy",                         \
             int, (void *))                                                \
    Optional(GreenCtxStreamCreate, "cuGreenCtxStreamCreate",               \
             int, (void **, void *, unsigned int, int))                    \
    Optional(MemAddressReserve, "cuMemAddressReserve",                     \
             int, (unsigned long long *, size_t, size_t,                   \
                   unsigned long long, unsigned long long))                \
    Optional(MemAddressFree, "cuMemAddressFree",                           \
             int, (unsigned long long, size_t))                            \
    Optional(MemCreate, "cuMemCreate",                                     \
             int, (unsigned long long *, size_t,                           \
                   const PH_CU_MEM_ALLOCATION_PROP *, unsigned long long)) \
    Optional(MemRelease, "cuMemRelease",                                   \
             int, (unsigned long long))                                    \
    Optional(MemMap, "cuMemMap",                                           \
             int, (unsigned long long, size_t, size_t,                     \
                   unsigned long long, unsigned long long))                \
    Optional(MemUnmap, "cuMemUnmap",                                       \
             int, (unsigned long long, size_t))                            \
    Optional(MemSetAccess, "cuMemSetAccess",                               \
             int, (unsigned long long, size_t,                             \
                   const PH_CU_MEM_ACCESS_DESC *, size_t))                 \
    Optional(MemGetAllocationGranularity, "cuMemGetAllocationGranularity", \
             int, (size_t *, const PH_CU_MEM_ALLOCATION_PROP *, int))

#define EXPAND_AS_DRIVER_MEMBER(Name, Symbol, ReturnType, Parameters) \
    ReturnType (*Name) Parameters;

typedef struct _PH_CU_DRIVER {
    BOOLEAN Loaded;
    PH_CU_DRIVER_TABLE(EXPAND_AS_DRIVER_MEMBER, EXPAND_AS_DRIVER_MEMBER)
} PH_CU_DRIVER, *PPH_CU_DRIVER;

static PH_CU_DRIVER PhCuDriver;

#ifdef PH_WINDOWS

static INIT_ONCE PhCuDriverOnce = INIT_ONCE_STATIC_INIT;

static
PVOID
PhCuDriverOpen(
    VOID
    )
{
    return (PVOID)LoadLibraryA("nvcuda.dll");
}

static
PVOID
PhCuDriverSymbol(
    _In_ PVOID Module,
    _In_ PCSTR Name
    )
{
    return (PVOID)(ULONG_PTR)GetProcAddress((HMODULE)Module, Name);
}

#else

static pthread_once_t PhCuDriverOnce = PTHREAD_ONCE_INIT;

static
PVOID
PhCuDriverOpen(
    VOID
    )
{
    PVOID Module;

    Module = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!Module) {
        Module = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
    }
    return Module;
}

static
PVOID
PhCuDriverSymbol(
    _In_ PVOID Module,
    _In_ PCSTR Name
    )
{
    return dlsym(Module, Name);
}

#endif

static
VOID
PhCuDriverLoad(
    VOID
    )
{
    PVOID Module;
    BOOLEAN Complete = TRUE;

    Module = PhCuDriverOpen();
    if (!Module) {
        return;
    }

    //
    // Convert through an integer, as ISO C has no conversion between
    // object and function pointers.
    //

#define EXPAND_AS_REQUIRED_SYMBOL(Name, Symbol, ReturnType, Parameters) \
    PhCuDriver.Name = (ReturnType (*) Parameters)(ULONG_PTR)            \
        PhCuDriverSymbol(Module, Symbol);                               \
    if (!PhCuDriver.Name) {                                             \
        Complete = FALSE;                                               \
    }

#define EXPAND_AS_OPTIONAL_SYMBOL(Name, Symbol, ReturnType, Parameters) \
    PhCuDriver.Name = (ReturnType (*) Parameters)(ULONG_PTR)            \
        PhCuDriverSymbol(Module, Symbol);

    PH_CU_DRIVER_TABLE(EXPAND_AS_REQUIRED_SYMBOL, EXPAND_AS_OPTIONAL_SYMBOL)

#undef EXPAND_AS_REQUIRED_SYMBOL
#undef EXPAND_AS_OPTIONAL_SYMBOL

    //
    // Initializing an initialized driver is a no-op.
    //

    if (Complete && PhCuDriver.Init(0) == 0) {
        PhCuDriver.Loaded = TRUE;
    }
}

#ifdef PH_WINDOWS

static
BOOL
CALLBACK
PhCuDriverLoadOnce(
    _Inout_ PINIT_ONCE Once,
    _Inout_opt_ PVOID Parameter,
    _Out_opt_ PVOID *Context
    )
{
    UNREFERENCED_PARAMETER(Once);
    UNREFERENCED_PARAMETER(Parameter);
    if (Context) {
        *Context = NULL;
    }
    PhCuDriverLoad();
    return TRUE;
}

#endif

static
PPH_CU_DRIVER
PhCuGetDriver(
    VOID
    )
{
#ifdef PH_WINDOWS
    InitOnceExecuteOnce(&PhCuDriverOnce, PhCuDriverLoadOnce, NULL, NULL);
#else
    pthread_once(&PhCuDriverOnce, PhCuDriverLoad);
#endif
    return PhCuDriver.Loaded ? &PhCuDriver : NULL;
}

_Use_decl_annotations_
HRESULT
PhCuLocalityGetCurrentContext(
    PVOID *Context
    )
{
    PPH_CU_DRIVER Driver = PhCuGetDriver();

    *Context = NULL;
    if (!Driver || !Driver->CtxGetCurrent ||
        Driver->CtxGetCurrent(Context) != 0) {
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }
    return *Context ? S_OK : E_INVALIDARG;
}

static
BOOLEAN
PhCuDriverHasGreenContexts(
    _In_ PPH_CU_DRIVER Driver
    )
{
    return (BOOLEAN)(Driver->DeviceGetDevResource &&
                     Driver->DevSmResourceSplitByCount &&
                     Driver->DevResourceGenerateDesc &&
                     Driver->GreenCtxCreate &&
                     Driver->GreenCtxDestroy &&
                     Driver->GreenCtxStreamCreate &&
                     Driver->StreamDestroy);
}

static
BOOLEAN
PhCuDriverHasVirtualMemory(
    _In_ PPH_CU_DRIVER Driver
    )
{
    return (BOOLEAN)(Driver->CtxSynchronize &&
                     Driver->MemAddressReserve &&
                     Driver->MemAddressFree &&
                     Driver->MemCreate &&
                     Driver->MemRelease &&
                     Driver->MemMap &&
                     Driver->MemUnmap &&
                     Driver->MemSetAccess &&
                     Driver->MemGetAllocationGranularity);
}

//
// Resolve a device ordinal.  The range is checked here, so an ordinal
// the driver would refuse never reaches it.
//

static
BOOLEAN
PhCuGetDevice(
    _In_ PPH_CU_DRIVER Driver,
    _In_ LONG DeviceOrdinal,
    _Out_ int *Device
    )
{
    int Count = 0;

    *Device = 0;
    if (Driver->DeviceGetCount(&Count) != 0 || DeviceOrdinal < 0 ||
        DeviceOrdinal >= (LONG)Count) {
        return FALSE;
    }
    return (BOOLEAN)(Driver->DeviceGet(Device, (int)DeviceOrdinal) == 0);
}

//
// Read one device attribute.  An attribute the driver does not know
// leaves the default in place.
//

static
BOOLEAN
PhCuDeviceAttribute(
    _In_ PPH_CU_DRIVER Driver,
    _In_ int Device,
    _In_ int Attribute,
    _In_ int Default,
    _Out_ int *Value
    )
{
    int Local = Default;

    if (Driver->DeviceGetAttribute(&Local, Attribute, Device) != 0) {
        *Value = Default;
        return FALSE;
    }
    *Value = Local;
    return TRUE;
}

//
// Host topology.
//

static
ULONG
PhCuGetHostPageSize(
    VOID
    )
{
#ifdef PH_WINDOWS
    SYSTEM_INFO SystemInfo;

    GetSystemInfo(&SystemInfo);
    return SystemInfo.dwPageSize ? (ULONG)SystemInfo.dwPageSize : 4096;
#else
    long PageSize;

    PageSize = sysconf(_SC_PAGESIZE);
    return (ULONG)(PageSize > 0 ? PageSize : 4096);
#endif
}

#ifdef PH_LINUX

//
// Enough for 4096 logical CPUs.
//

#define PH_CU_CPU_SET_BYTES 512
#define PH_CU_CPU_SET_BITS (PH_CU_CPU_SET_BYTES * 8)

typedef struct _PH_CU_CPU_SET {
    ULONGLONG Bits[PH_CU_CPU_SET_BYTES / sizeof(ULONGLONG)];
} PH_CU_CPU_SET, *PPH_CU_CPU_SET;

#ifndef MPOL_PREFERRED
#define MPOL_PREFERRED 1
#endif

#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif

static
ULONG
PhCuCpuSetCount(
    _In_ const PH_CU_CPU_SET *Set
    )
{
    ULONG Index;
    ULONG Count = 0;

    for (Index = 0; Index < ARRAYSIZE(Set->Bits); Index++) {
        Count += (ULONG)__builtin_popcountll(Set->Bits[Index]);
    }
    return Count;
}

//
// Read a short text file from sysfs into Buffer.  Returns FALSE when the
// file is absent or empty.
//

static
BOOLEAN
PhCuReadTextFile(
    _In_ PCSTR Path,
    _Out_writes_(Size) PCHAR Buffer,
    _In_ SIZE_T Size
    )
{
    FILE *File;
    SIZE_T Length;

    Buffer[0] = '\0';
    File = fopen(Path, "r");
    if (!File) {
        return FALSE;
    }
    Length = fread(Buffer, 1, Size - 1, File);
    fclose(File);
    Buffer[Length] = '\0';
    return (BOOLEAN)(Length > 0);
}

//
// Parse a kernel CPU list such as "0-87,176-263".  Entries beyond the
// set's capacity are ignored.
//

static
VOID
PhCuParseCpuList(
    _In_ PCSTR Text,
    _Out_ PPH_CU_CPU_SET Set
    )
{
    PCSTR Cursor = Text;
    PCHAR End;
    unsigned long First;
    unsigned long Last;
    unsigned long Cpu;

    memset(Set, 0, sizeof(*Set));

    while (*Cursor) {
        if (*Cursor < '0' || *Cursor > '9') {
            Cursor++;
            continue;
        }
        First = strtoul(Cursor, &End, 10);
        Last = First;
        Cursor = End;
        if (*Cursor == '-') {
            Last = strtoul(Cursor + 1, &End, 10);
            Cursor = End;
        }
        for (Cpu = First; Cpu <= Last && Cpu < PH_CU_CPU_SET_BITS; Cpu++) {
            Set->Bits[Cpu >> 6] |= 1ull << (Cpu & 63);
        }
    }
}

static
BOOLEAN
PhCuGetAllowedCpus(
    _Out_ PPH_CU_CPU_SET Set
    )
{
    memset(Set, 0, sizeof(*Set));
    return (BOOLEAN)(sched_getaffinity(0, sizeof(*Set),
                                       (cpu_set_t *)Set) == 0);
}

static
BOOLEAN
PhCuGetNodeCpus(
    _In_ LONG Node,
    _Out_ PPH_CU_CPU_SET Set
    )
{
    CHAR Path[128];
    CHAR Text[4096];

    memset(Set, 0, sizeof(*Set));
    if (Node < 0) {
        return FALSE;
    }
    snprintf(Path, sizeof(Path), "/sys/devices/system/node/node%ld/cpulist",
             (long)Node);
    if (!PhCuReadTextFile(Path, Text, sizeof(Text))) {
        return FALSE;
    }
    PhCuParseCpuList(Text, Set);
    return TRUE;
}

//
// Find the CPUs nearest the device.  Prefer the PCI device's own list,
// and fall back to the CPUs of its NUMA node.
//

static
BOOLEAN
PhCuGetLocalCpus(
    _In_ PPH_CU_LOCALITY_INFO Info,
    _Out_ PPH_CU_CPU_SET Set
    )
{
    CHAR Path[128];
    CHAR Text[4096];

    snprintf(Path, sizeof(Path),
             "/sys/bus/pci/devices/%04x:%02x:%02x.0/local_cpulist",
             (unsigned)Info->PciDomain, (unsigned)Info->PciBus,
             (unsigned)Info->PciDevice);
    if (PhCuReadTextFile(Path, Text, sizeof(Text))) {
        PhCuParseCpuList(Text, Set);
        if (PhCuCpuSetCount(Set) > 0) {
            return TRUE;
        }
    }
    return PhCuGetNodeCpus(Info->HostNumaNode, Set);
}

static
BOOLEAN
PhCuGetBindableCpus(
    _In_ PPH_CU_LOCALITY_INFO Info,
    _Out_ PPH_CU_CPU_SET Set
    )
{
    PH_CU_CPU_SET Local;
    PH_CU_CPU_SET Allowed;
    ULONG Index;

    memset(Set, 0, sizeof(*Set));
    if (!PhCuGetLocalCpus(Info, &Local) || !PhCuGetAllowedCpus(&Allowed)) {
        return FALSE;
    }
    for (Index = 0; Index < ARRAYSIZE(Set->Bits); Index++) {
        Set->Bits[Index] = Local.Bits[Index] & Allowed.Bits[Index];
    }
    return (BOOLEAN)(PhCuCpuSetCount(Set) > 0);
}

static
VOID
PhCuQueryHostTopology(
    _Inout_ PPH_CU_LOCALITY_INFO Info
    )
{
    CHAR Path[128];
    CHAR Text[64];
    PH_CU_CPU_SET Set;

    //
    // The kernel's view of the PCI device takes precedence over the
    // driver's, as it is the one memory policy calls are checked against.
    //

    snprintf(Path, sizeof(Path),
             "/sys/bus/pci/devices/%04x:%02x:%02x.0/numa_node",
             (unsigned)Info->PciDomain, (unsigned)Info->PciBus,
             (unsigned)Info->PciDevice);
    if (PhCuReadTextFile(Path, Text, sizeof(Text))) {
        PCHAR End;
        long Node = strtol(Text, &End, 10);

        if (End != Text && Node >= 0 && Node < 1024) {
            Info->HostNumaNode = (LONG)Node;
        }
    }

    //
    // A node without CPUs only backs device memory.  Never bind host
    // staging memory or threads to one.
    //

    if (Info->HostNumaNode >= 0 &&
        (Info->HostNumaNode == Info->DeviceNumaNode ||
         !PhCuGetNodeCpus(Info->HostNumaNode, &Set) ||
         PhCuCpuSetCount(&Set) == 0)) {
        Info->HostNumaNode = -1;
    }

    if (PhCuGetLocalCpus(Info, &Set)) {
        Info->NumberOfLocalCpus = PhCuCpuSetCount(&Set);
    }
    if (PhCuGetAllowedCpus(&Set)) {
        Info->NumberOfAllowedCpus = PhCuCpuSetCount(&Set);
    }
    if (PhCuGetBindableCpus(Info, &Set)) {
        Info->NumberOfBindableCpus = PhCuCpuSetCount(&Set);
    }
}

#endif // PH_LINUX

_Use_decl_annotations_
HRESULT
PhCuLocalityQuery(
    LONG DeviceOrdinal,
    PPH_CU_LOCALITY_INFO Info
    )
{
    PPH_CU_DRIVER Driver;
    int Device = 0;
    int Value = 0;
    int NumaConfig = 0;

    if (!Info) {
        return E_POINTER;
    }
    memset(Info, 0, sizeof(*Info));
    Info->SizeOfStruct = sizeof(*Info);
    Info->DeviceOrdinal = DeviceOrdinal;
    Info->HostNumaNode = -1;
    Info->DeviceNumaNode = -1;
    Info->LocalityDomainCount = 1;

    Driver = PhCuGetDriver();
    if (!Driver) {
        return PH_E_NVCUDA_DLL_LOAD_LIBRARY_FAILED;
    }
    if (!PhCuGetDevice(Driver, DeviceOrdinal, &Device)) {
        return E_INVALIDARG;
    }

#define QUERY(Attribute, Field)                                         \
    PhCuDeviceAttribute(Driver, Device,                                 \
                        PH_CU_DEVICE_ATTRIBUTE_##Attribute, 0, &Value); \
    Info->Field = (ULONG)(Value > 0 ? Value : 0)

#define QUERY_BOOLEAN(Attribute, Field)                                 \
    PhCuDeviceAttribute(Driver, Device,                                 \
                        PH_CU_DEVICE_ATTRIBUTE_##Attribute, 0, &Value); \
    Info->Field = (BOOLEAN)(Value != 0)

    QUERY(COMPUTE_CAPABILITY_MAJOR, ComputeCapabilityMajor);
    QUERY(COMPUTE_CAPABILITY_MINOR, ComputeCapabilityMinor);
    QUERY(MULTIPROCESSOR_COUNT, MultiprocessorCount);
    QUERY(L2_CACHE_SIZE, L2CacheSizeInBytes);
    QUERY(MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, MaximumSharedMemoryPerBlock);
    QUERY(MAX_PERSISTING_L2_CACHE_SIZE, MaximumPersistingL2CacheSizeInBytes);
    QUERY(MAX_ACCESS_POLICY_WINDOW_SIZE, MaximumAccessPolicyWindowSizeInBytes);
    QUERY(PCI_DOMAIN_ID, PciDomain);
    QUERY(PCI_BUS_ID, PciBus);
    QUERY(PCI_DEVICE_ID, PciDevice);

    QUERY_BOOLEAN(HOST_NATIVE_ATOMIC_SUPPORTED, HostNativeAtomicSupported);
    QUERY_BOOLEAN(PAGEABLE_MEMORY_ACCESS, PageableMemoryAccess);
    QUERY_BOOLEAN(PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
                  PageableMemoryAccessUsesHostPageTables);
    QUERY_BOOLEAN(VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                  VirtualAddressManagementSupported);

#undef QUERY
#undef QUERY_BOOLEAN

    Info->VirtualAddressManagementSupported = (BOOLEAN)(
        Info->VirtualAddressManagementSupported &&
        PhCuDriverHasVirtualMemory(Driver)
    );
    Info->GreenContextsSupported = PhCuDriverHasGreenContexts(Driver);

    //
    // The device reads ordinary host memory in place only when it can
    // address pageable memory at all, does so through the host page
    // tables, and the link carries native atomics.  This is a statement
    // about what the device can address.  It says nothing about how far
    // the memory is from the device: that is the host node's business.
    //

    Info->IsCoherentHost = (BOOLEAN)(
        Info->HostNativeAtomicSupported &&
        Info->PageableMemoryAccess &&
        Info->PageableMemoryAccessUsesHostPageTables
    );

    //
    // Prefer the driver's count of locality domains.  A driver that
    // predates the attribute leaves the class of device as the only
    // evidence.
    //

    if (PhCuDeviceAttribute(Driver, Device,
                            PH_CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT,
                            0, &Value) && Value > 0) {
        Info->LocalityDomainsReported = TRUE;
        Info->LocalityDomainCount = (ULONG)Value;
        PhCuDeviceAttribute(
            Driver, Device,
            PH_CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT,
            0, &Value);
        Info->LocalityDomainMultiprocessorCount =
            (ULONG)(Value > 0 ? Value : 0);
    } else if (Info->ComputeCapabilityMajor == 10 &&
               Info->MultiprocessorCount >=
                   PH_CU_MULTI_DOMAIN_MULTIPROCESSOR_THRESHOLD) {
        Info->LocalityDomainCount = 2;
    }
    if (!Info->LocalityDomainMultiprocessorCount) {
        Info->LocalityDomainMultiprocessorCount =
            Info->MultiprocessorCount / Info->LocalityDomainCount;
    }
    Info->LocalityDomainSplitSupported = (BOOLEAN)(
        Info->GreenContextsSupported &&
        Info->LocalityDomainsReported &&
        Driver->DevSmResourceSplit != NULL
    );

    if (PhCuDeviceAttribute(Driver, Device,
                            PH_CU_DEVICE_ATTRIBUTE_NUMA_CONFIG,
                            0, &NumaConfig) &&
        NumaConfig == PH_CU_DEVICE_NUMA_CONFIG_NUMA_NODE &&
        PhCuDeviceAttribute(Driver, Device, PH_CU_DEVICE_ATTRIBUTE_NUMA_ID,
                            -1, &Value)) {
        Info->DeviceNumaNode = (LONG)Value;
    }
    if (PhCuDeviceAttribute(Driver, Device,
                            PH_CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
                            -1, &Value)) {
        Info->HostNumaNode = (LONG)Value;
    }

    Info->HostPageSize = PhCuGetHostPageSize();

#ifdef PH_LINUX
    PhCuQueryHostTopology(Info);
#endif

    return S_OK;
}

//
// Partitions.
//

_Use_decl_annotations_
VOID
PhCuPartitionDestroy(
    PPH_CU_PARTITION_SET Set
    )
{
    PPH_CU_DRIVER Driver;
    ULONG Index;

    if (!Set) {
        return;
    }
    Driver = PhCuGetDriver();
    for (Index = 0; Driver && Index < Set->NumberOfPartitions; Index++) {
        PPH_CU_PARTITION Partition = &Set->Partitions[Index];

        if (Partition->Stream && Driver->StreamDestroy) {
            Driver->StreamDestroy(Partition->Stream);
        }
        if (Partition->GreenContext && Driver->GreenCtxDestroy) {
            Driver->GreenCtxDestroy(Partition->GreenContext);
        }
    }
    memset(Set, 0, sizeof(*Set));
}

_Use_decl_annotations_
HRESULT
PhCuPartitionCreate(
    LONG DeviceOrdinal,
    ULONG RequestedPartitions,
    PCPH_CU_PARTITION_CREATE_FLAGS Flags,
    PPH_CU_PARTITION_SET Set
    )
{
    PPH_CU_DRIVER Driver;
    PH_CU_LOCALITY_INFO Info;
    PH_CU_DEV_RESOURCE Input;
    PH_CU_DEV_RESOURCE Groups[PH_CU_MAX_PARTITIONS];
    PH_CU_DEV_SM_RESOURCE_GROUP_PARAMS Params[PH_CU_MAX_PARTITIONS];
    unsigned int Count;
    unsigned int Alignment;
    unsigned int Share;
    ULONG Index;
    int Device = 0;
    BOOLEAN ByDomain;
    HRESULT Result;

    if (!Set) {
        return E_POINTER;
    }
    memset(Set, 0, sizeof(*Set));
    if (Flags && !IsValidPhCuPartitionCreateFlags(Flags)) {
        return E_INVALIDARG;
    }
    Set->DeviceOrdinal = DeviceOrdinal;

    Result = PhCuLocalityQuery(DeviceOrdinal, &Info);
    if (FAILED(Result)) {
        return Result;
    }
    Driver = PhCuGetDriver();
    if (!Driver || !Info.GreenContextsSupported) {
        return PH_E_NOT_IMPLEMENTED;
    }

    //
    // Only a device with more than one locality domain gains from being
    // divided.  A caller can still force a division by count.
    //

    if (RequestedPartitions == 0) {
        RequestedPartitions = Info.LocalityDomainCount > 1 ?
            Info.LocalityDomainCount : 2;
    }
    if (Info.LocalityDomainCount < 2 && (!Flags || !Flags->Force)) {
        return PH_E_NOT_IMPLEMENTED;
    }
    if (RequestedPartitions < 2 ||
        RequestedPartitions > PH_CU_MAX_PARTITIONS ||
        RequestedPartitions > Info.MultiprocessorCount / 2) {
        return E_INVALIDARG;
    }

    if (!PhCuGetDevice(Driver, DeviceOrdinal, &Device)) {
        return E_INVALIDARG;
    }
    memset(&Input, 0, sizeof(Input));
    if (Driver->DeviceGetDevResource(Device, &Input,
                                     PH_CU_DEV_RESOURCE_TYPE_SM) != 0) {
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    memset(Groups, 0, sizeof(Groups));
    Count = 0;
    ByDomain = (BOOLEAN)(Info.LocalityDomainSplitSupported &&
                         Info.VirtualAddressManagementSupported &&
                         RequestedPartitions == Info.LocalityDomainCount);

    if (ByDomain) {

        //
        // Ask for every multiprocessor of each domain in turn.  A count
        // of zero lets the driver discover the size of the group.
        //

        memset(Params, 0, sizeof(Params));
        for (Index = 0; Index < RequestedPartitions; Index++) {
            Params[Index].Flags =
                PH_CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID;
            Params[Index].LocalityDomainId = Index;
        }
        if (Driver->DevSmResourceSplit(Groups, RequestedPartitions, &Input,
                                       NULL, 0, Params) == 0) {
            Count = RequestedPartitions;
        } else {
            ByDomain = FALSE;
            memset(Groups, 0, sizeof(Groups));
        }
    }

    if (!ByDomain) {
        if (!Flags || !Flags->Force) {
            return PH_E_NOT_IMPLEMENTED;
        }

        //
        // Divide by count.  The driver rounds a group up to its
        // co-scheduling alignment, so round each share down first.  If
        // that still yields too few groups, give up co-scheduling in
        // exchange for an even division.
        //

        Alignment = Input.Sm.SmCoscheduledAlignment ?
                    Input.Sm.SmCoscheduledAlignment : 2;
        Share = Input.Sm.SmCount / RequestedPartitions;
        Share -= Share % Alignment;
        Count = RequestedPartitions;
        if (Share == 0 ||
            Driver->DevSmResourceSplitByCount(Groups, &Count, &Input, NULL,
                                              0, Share) != 0 ||
            Count < RequestedPartitions) {
            memset(Groups, 0, sizeof(Groups));
            Count = RequestedPartitions;
            Share = Input.Sm.SmCount / RequestedPartitions;
            Share -= Share % 2;
            if (Share == 0 ||
                Driver->DevSmResourceSplitByCount(
                    Groups, &Count, &Input, NULL,
                    PH_CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING,
                    Share) != 0 ||
                Count < RequestedPartitions) {
                return PH_E_NOT_IMPLEMENTED;
            }
        }
        Count = RequestedPartitions;
    }

    Set->SplitByLocalityDomain = ByDomain;
    for (Index = 0; Index < Count; Index++) {
        PPH_CU_PARTITION Partition = &Set->Partitions[Index];
        PVOID Descriptor = NULL;

        //
        // Count the partition before filling it in, so that a failure
        // part way through releases whatever it already holds.
        //

        Set->NumberOfPartitions = Index + 1;
        Partition->MultiprocessorCount = Groups[Index].Sm.SmCount;
        Partition->LocalityDomainId = ByDomain ?
            (LONG)Index : PH_CU_NO_LOCALITY_DOMAIN;

        if (Driver->DevResourceGenerateDesc(&Descriptor, &Groups[Index],
                                            1) != 0 ||
            Driver->GreenCtxCreate(&Partition->GreenContext, Descriptor,
                                   Device,
                                   PH_CU_GREEN_CTX_DEFAULT_STREAM) != 0 ||
            Driver->GreenCtxStreamCreate(&Partition->Stream,
                                         Partition->GreenContext,
                                         PH_CU_STREAM_NON_BLOCKING,
                                         0) != 0) {
            PhCuPartitionDestroy(Set);
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    }
    return S_OK;
}

//
// Large allocations.
//

_Use_decl_annotations_
HRESULT
PhCuLargeFree(
    PPH_CU_LARGE_ALLOCATION Allocation
    )
{
    PPH_CU_DRIVER Driver;
    size_t Size;

    if (!Allocation) {
        return E_POINTER;
    }
    if (!Allocation->Address) {
        return S_OK;
    }
    Driver = PhCuGetDriver();
    if (!Driver) {
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    //
    // A failed wait does not prove the last kernel has stopped using
    // this range. Leave ownership with the caller for a later drain.
    //

    if (!Allocation->Unmapped && Driver->CtxSynchronize &&
        Driver->CtxSynchronize() != 0) {
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }
    if (Allocation->UsesVirtualMemoryManagement) {
        Size = (size_t)Allocation->Size;
        if (!Allocation->Unmapped) {
            if (!Driver->CtxSynchronize ||
                Driver->MemUnmap(Allocation->Address, Size) != 0) {
                return PH_E_CUDA_DRIVER_API_CALL_FAILED;
            }
            Allocation->Unmapped = TRUE;
        }
        if (!Allocation->HandleReleased) {
            if (Driver->MemRelease(Allocation->Handle) != 0) {
                return PH_E_CUDA_DRIVER_API_CALL_FAILED;
            }
            Allocation->HandleReleased = TRUE;
        }
        if (Driver->MemAddressFree(Allocation->Address, Size) != 0) {
            return PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
    } else if (Driver->MemFree(Allocation->Address) != 0) {
        //
        // The driver can report a previous asynchronous error after
        // releasing the allocation. We have no allocation ID to prove
        // ownership if this address is reused. Never submit it again.
        //

        memset(Allocation, 0, sizeof(*Allocation));
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }
    memset(Allocation, 0, sizeof(*Allocation));
    return S_OK;
}

//
// Reserve, create, map and enable one range.  Returns FALSE with nothing
// held when any step fails.
//

static
_Success_(return != FALSE)
BOOLEAN
PhCuVirtualAllocate(
    _In_ PPH_CU_DRIVER Driver,
    _In_ LONG DeviceOrdinal,
    _In_ ULONGLONG Bytes,
    _In_ LONG LocalityDomainId,
    _Inout_ PPH_CU_LARGE_ALLOCATION Allocation
    )
{
    PH_CU_MEM_ALLOCATION_PROP Property;
    PH_CU_MEM_ACCESS_DESC Access;
    unsigned long long Address = 0;
    unsigned long long Handle = 0;
    size_t Granularity = 0;
    size_t Size;

    memset(&Property, 0, sizeof(Property));
    Property.Type = PH_CU_MEM_ALLOCATION_TYPE_PINNED;
    if (LocalityDomainId >= 0) {
        Property.Location.Type =
            PH_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
        Property.Location.Localized.DeviceId = (unsigned char)DeviceOrdinal;
        Property.Location.Localized.LocalityDomainId =
            (unsigned char)LocalityDomainId;
    } else {
        Property.Location.Type = PH_CU_MEM_LOCATION_TYPE_DEVICE;
        Property.Location.Id = (int)DeviceOrdinal;
    }

    if (Driver->MemGetAllocationGranularity(
            &Granularity, &Property,
            PH_CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != 0 ||
        Granularity == 0 || Bytes > SIZE_MAX - (Granularity - 1)) {
        return FALSE;
    }
    Size = (size_t)(((Bytes + Granularity - 1) / Granularity) * Granularity);

    if (Driver->MemAddressReserve(&Address, Size, Granularity, 0, 0) != 0) {
        return FALSE;
    }
    if (Driver->MemCreate(&Handle, Size, &Property, 0) != 0) {
        Driver->MemAddressFree(Address, Size);
        return FALSE;
    }
    if (Driver->MemMap(Address, Size, 0, Handle, 0) != 0) {
        Driver->MemRelease(Handle);
        Driver->MemAddressFree(Address, Size);
        return FALSE;
    }

    memset(&Access, 0, sizeof(Access));
    Access.Location.Type = PH_CU_MEM_LOCATION_TYPE_DEVICE;
    Access.Location.Id = (int)DeviceOrdinal;
    Access.Flags = PH_CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (Driver->MemSetAccess(Address, Size, &Access, 1) != 0) {
        Driver->MemUnmap(Address, Size);
        Driver->MemRelease(Handle);
        Driver->MemAddressFree(Address, Size);
        return FALSE;
    }

    Allocation->Address = Address;
    Allocation->Size = Size;
    Allocation->Handle = Handle;
    Allocation->Granularity = Granularity;
    Allocation->LocalityDomainId = LocalityDomainId;
    Allocation->UsesVirtualMemoryManagement = TRUE;
    return TRUE;
}

_Use_decl_annotations_
HRESULT
PhCuPartitionAllocate(
    PCPH_CU_PARTITION_SET Set,
    ULONG Index,
    ULONGLONG Bytes,
    PPH_CU_LARGE_ALLOCATION Allocation
    )
{
    PPH_CU_DRIVER Driver;
    LONG Domain;

    if (!Set || !Allocation) {
        return E_POINTER;
    }
    memset(Allocation, 0, sizeof(*Allocation));
    Allocation->LocalityDomainId = PH_CU_NO_LOCALITY_DOMAIN;
    if (!Bytes || Index >= Set->NumberOfPartitions ||
        Index >= PH_CU_MAX_PARTITIONS || Set->DeviceOrdinal < 0 ||
        Set->DeviceOrdinal > 255) {
        return E_INVALIDARG;
    }
    Domain = Set->Partitions[Index].LocalityDomainId;
    if (!Set->SplitByLocalityDomain || Domain < 0 || Domain > 255 ||
        !Set->Partitions[Index].Stream) {
        return PH_E_NOT_IMPLEMENTED;
    }
    Driver = PhCuGetDriver();
    if (!Driver || !PhCuDriverHasVirtualMemory(Driver)) {
        return PH_E_NOT_IMPLEMENTED;
    }
    if (!PhCuVirtualAllocate(Driver, Set->DeviceOrdinal, Bytes, Domain,
                             Allocation)) {
        return PH_E_CUDA_OUT_OF_MEMORY;
    }
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PhCuLargeAllocate(
    LONG DeviceOrdinal,
    ULONGLONG Bytes,
    LONG LocalityDomainId,
    PPH_CU_LARGE_ALLOCATION Allocation
    )
{
    PPH_CU_DRIVER Driver;
    PH_CU_LOCALITY_INFO Info;
    unsigned long long Address = 0;
    HRESULT Result;
    int CuResult;

    if (!Allocation) {
        return E_POINTER;
    }
    memset(Allocation, 0, sizeof(*Allocation));
    Allocation->LocalityDomainId = PH_CU_NO_LOCALITY_DOMAIN;
    if (!Bytes || Bytes > SIZE_MAX) {
        return E_INVALIDARG;
    }

    Result = PhCuLocalityQuery(DeviceOrdinal, &Info);
    if (FAILED(Result)) {
        return Result;
    }
    Driver = PhCuGetDriver();
    if (!Driver) {
        return PH_E_NVCUDA_DLL_LOAD_LIBRARY_FAILED;
    }

    //
    // Only name a locality domain the driver itself reported.
    //

    if (LocalityDomainId >= 0 &&
        (DeviceOrdinal > 255 || LocalityDomainId > 255 ||
         !Info.LocalityDomainsReported || Info.LocalityDomainCount < 2 ||
         (ULONG)LocalityDomainId >= Info.LocalityDomainCount)) {
        LocalityDomainId = PH_CU_NO_LOCALITY_DOMAIN;
    }

    if (Info.VirtualAddressManagementSupported &&
        (Bytes >= PH_CU_LARGE_ALLOCATION_THRESHOLD ||
         LocalityDomainId >= 0)) {
        if (PhCuVirtualAllocate(Driver, DeviceOrdinal, Bytes,
                                LocalityDomainId, Allocation)) {
            return S_OK;
        }

        //
        // The domain may be full while the device as a whole is not.
        //

        if (LocalityDomainId >= 0 &&
            PhCuVirtualAllocate(Driver, DeviceOrdinal, Bytes,
                                PH_CU_NO_LOCALITY_DOMAIN, Allocation)) {
            return S_OK;
        }
        memset(Allocation, 0, sizeof(*Allocation));
        Allocation->LocalityDomainId = PH_CU_NO_LOCALITY_DOMAIN;
    }

    CuResult = Driver->MemAlloc(&Address, (size_t)Bytes);
    if (CuResult != 0) {
        return PH_E_CUDA_OUT_OF_MEMORY;
    }
    Allocation->Address = Address;
    Allocation->Size = Bytes;
    return S_OK;
}

_Use_decl_annotations_
HRESULT
PhCuStreamSetPersistingWindow(
    PPH_CU_LOCALITY_INFO Info,
    PVOID Stream,
    PVOID Base,
    ULONGLONG Bytes,
    PULONGLONG SavedLimit
    )
{
    PPH_CU_DRIVER Driver;
    PH_CU_STREAM_ATTRIBUTE_VALUE Value;
    ULONGLONG Persisting;
    size_t Previous = 0;
    HRESULT Result = S_OK;

    if (!Info || !SavedLimit) {
        return E_POINTER;
    }
    Driver = PhCuGetDriver();
    if (!Driver || !Driver->StreamSetAttribute || !Driver->CtxSetLimit ||
        !Info->MaximumPersistingL2CacheSizeInBytes ||
        !Info->MaximumAccessPolicyWindowSizeInBytes) {
        return PH_E_NOT_IMPLEMENTED;
    }

    memset(&Value, 0, sizeof(Value));

    if (!Bytes) {

        //
        // Clear the window, put back the limit the caller found, and
        // drop the lines that still persist, which would otherwise stay
        // withheld from every kernel.  Attempt all three whatever any one
        // of them returns.
        //

        if (Driver->StreamSetAttribute(
                Stream, PH_CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                &Value) != 0) {
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
        if (Driver->CtxSetLimit(PH_CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                                (size_t)*SavedLimit) != 0) {
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
        if (Driver->CtxResetPersistingL2Cache &&
            Driver->CtxResetPersistingL2Cache() != 0) {
            Result = PH_E_CUDA_DRIVER_API_CALL_FAILED;
        }
        return Result;
    }

    if (!Base) {
        return E_INVALIDARG;
    }

    //
    // A full-device window spanning more than one local cache can evict
    // the same lines it is meant to retain. Bound both the address range
    // and the reserved space. Clearing the window above remains possible
    // even when the driver cannot report the cache size.
    //

    Bytes = min(Bytes, (ULONGLONG)Info->MaximumAccessPolicyWindowSizeInBytes);
    if (Info->LocalityDomainCount >= 2 ||
        Info->ComputeCapabilityMajor == 10) {
        Bytes = min(Bytes, (ULONGLONG)Info->L2CacheSizeInBytes / 2);
        if (!Bytes) {
            return PH_E_NOT_IMPLEMENTED;
        }
    }

    //
    // Remember the limit in force.  A driver that cannot report it has
    // the default of zero unless the caller changed it.
    //

    if (Driver->CtxGetLimit &&
        Driver->CtxGetLimit(&Previous,
                            PH_CU_LIMIT_PERSISTING_L2_CACHE_SIZE) != 0) {
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    Persisting = min(Bytes,
                     (ULONGLONG)Info->MaximumPersistingL2CacheSizeInBytes);
    if (Driver->CtxSetLimit(PH_CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                            (size_t)Persisting) != 0) {
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    //
    // Lines beyond the persisting share stream through the cache.
    //

    Value.Window.Base = Base;
    Value.Window.Bytes = (size_t)Bytes;
    Value.Window.HitRatio = (float)Persisting / (float)Value.Window.Bytes;
    if (Value.Window.HitRatio > 1.0f) {
        Value.Window.HitRatio = 1.0f;
    }
    Value.Window.HitProperty = PH_CU_ACCESS_PROPERTY_PERSISTING;
    Value.Window.MissProperty = PH_CU_ACCESS_PROPERTY_STREAMING;

    if (Driver->StreamSetAttribute(Stream,
                                   PH_CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                                   &Value) != 0) {

        //
        // No window was set, so leave the limit as it was found.
        //

        (void)Driver->CtxSetLimit(PH_CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                                  Previous);
        return PH_E_CUDA_DRIVER_API_CALL_FAILED;
    }

    *SavedLimit = Previous;
    return S_OK;
}

//
// Host placement.
//

#ifdef PH_LINUX

_Use_decl_annotations_
HRESULT
PhCuLocalityBindThread(
    PPH_CU_LOCALITY_INFO Info
    )
{
    PH_CU_CPU_SET Set;

    if (!Info) {
        return E_POINTER;
    }

    //
    // The set is already limited to CPUs this thread may use, so the
    // binding can only narrow an affinity a scheduler or cpuset imposed.
    //

    if (!PhCuGetBindableCpus(Info, &Set)) {
        return S_FALSE;
    }
    if (sched_setaffinity(0, sizeof(Set), (cpu_set_t *)&Set) != 0) {
        return S_FALSE;
    }
    return S_OK;
}

#else

_Use_decl_annotations_
HRESULT
PhCuLocalityBindThread(
    PPH_CU_LOCALITY_INFO Info
    )
{
    if (!Info) {
        return E_POINTER;
    }
    return S_FALSE;
}

#endif // PH_LINUX

//
// Bind a fresh mapping to the host node nearest the device.  Returns
// FALSE when the node is unknown, the kernel refuses it, or the platform
// has no such facility.  The default policy then stays in effect.
//

static
BOOLEAN
PhCuPreferHostNode(
    _In_ PPH_CU_LOCALITY_INFO Info,
    _In_ PVOID Base,
    _In_ ULONGLONG Size
    )
{
#ifdef PH_LINUX
    unsigned long Mask[1024 / (8 * sizeof(unsigned long))];
    PH_CU_CPU_SET Cpus;

    if (Info->HostNumaNode < 0 || Info->HostNumaNode >= 1024 ||
        Info->HostNumaNode == Info->DeviceNumaNode ||
        !PhCuGetNodeCpus(Info->HostNumaNode, &Cpus) ||
        !PhCuCpuSetCount(&Cpus)) {
        return FALSE;
    }

    //
    // Prefer the local node but allow spillover under memory pressure.
    // A strict policy can fail during prefault even after mbind succeeds.
    //

    memset(Mask, 0, sizeof(Mask));
    Mask[Info->HostNumaNode / (8 * sizeof(unsigned long))] |=
        1ul << (Info->HostNumaNode % (8 * sizeof(unsigned long)));
    return (BOOLEAN)(syscall(SYS_mbind, Base, (unsigned long)Size,
                             MPOL_PREFERRED, Mask,
                             (unsigned long)(8 * sizeof(Mask) + 1),
                             0u) == 0);
#else
    UNREFERENCED_PARAMETER(Info);
    UNREFERENCED_PARAMETER(Base);
    UNREFERENCED_PARAMETER(Size);
    return FALSE;
#endif
}

//
// Round a staging size up to a whole number of 2 MiB units, so that the
// range can be backed by huge pages wherever the host provides them.
//

#define PH_CU_HOST_ROUND_BYTES (2ull << 20)

static
ULONGLONG
PhCuRoundHostBytes(
    _In_ ULONGLONG Bytes
    )
{
    return (Bytes + PH_CU_HOST_ROUND_BYTES - 1) &
           ~(PH_CU_HOST_ROUND_BYTES - 1);
}

_Use_decl_annotations_
HRESULT
PhCuLocalityAllocateHost(
    PPH_CU_LOCALITY_INFO Info,
    ULONGLONG Bytes,
    PCPH_CU_HOST_ALLOC_FLAGS Flags,
    PVOID *Address
    )
{
    ULONGLONG Size;
    ULONGLONG Offset;
    ULONG PageSize;
    PBYTE Base;
    HRESULT Result = S_OK;

    if (!Info || !Address) {
        return E_POINTER;
    }
    *Address = NULL;
    if ((Flags && !IsValidPhCuHostAllocFlags(Flags)) ||
        !Bytes || Bytes > ~0ull - PH_CU_HOST_ROUND_BYTES) {
        return E_INVALIDARG;
    }

    Size = PhCuRoundHostBytes(Bytes);

#ifdef PH_WINDOWS
    Base = (PBYTE)VirtualAlloc(NULL, (SIZE_T)Size, MEM_RESERVE | MEM_COMMIT,
                               PAGE_READWRITE);
    if (!Base) {
        return E_OUTOFMEMORY;
    }
#else
    Base = (PBYTE)mmap(NULL, (size_t)Size, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (Base == (PBYTE)MAP_FAILED) {
        return E_OUTOFMEMORY;
    }
#endif

    //
    // The memory is usable either way. Report an unavailable policy
    // with a success code the caller can tell apart.
    //

    if (Flags && Flags->Bind && !PhCuPreferHostNode(Info, Base, Size)) {
        Result = S_FALSE;
    }

#ifdef PH_LINUX
    if (Flags && Flags->HugePages) {
        (void)madvise(Base, (size_t)Size, MADV_HUGEPAGE);
    }
#endif

    if (Flags && Flags->Prefault) {
        PageSize = Info->HostPageSize ? Info->HostPageSize :
                                        PhCuGetHostPageSize();
        for (Offset = 0; Offset < Size; Offset += PageSize) {
            ((volatile BYTE *)Base)[Offset] = 0;
        }
    }

    *Address = Base;
    return Result;
}

_Use_decl_annotations_
VOID
PhCuLocalityFreeHost(
    PVOID Address,
    ULONGLONG Bytes
    )
{
    if (!Address || !Bytes) {
        return;
    }
#ifdef PH_WINDOWS
    VirtualFree(Address, 0, MEM_RELEASE);
#else
    munmap(Address, (size_t)PhCuRoundHostBytes(Bytes));
#endif
}

static
BOOLEAN
PhCuLocalityPlaceHost(
    _In_ PPH_CU_LOCALITY_INFO Info,
    _Inout_updates_bytes_(Bytes) PVOID Address,
    _In_ ULONGLONG Bytes
    )
{
    ULONG PageSize;
    ULONGLONG Offset;

    if (!PhCuPreferHostNode(Info, Address, Bytes)) {
        return FALSE;
    }
    PageSize = PhCuGetHostPageSize();
    for (Offset = 0; Offset < Bytes; Offset += PageSize) {
        ((volatile BYTE *)Address)[Offset] = 0;
    }
    return TRUE;
}

_Use_decl_annotations_
PCPH_CU_LOCALITY_INTERFACE
PhCuLocalityGetInterfaceV2(
    ULONG SizeOfInterface
    )
{
    static const PH_CU_LOCALITY_INTERFACE Interface = {
        PhCuLocalityQuery,
        PhCuLocalityAllocateHost,
        PhCuLocalityFreeHost,
        PhCuLocalityPlaceHost,
        PhCuPartitionCreate,
        PhCuPartitionDestroy,
        PhCuPartitionAllocate,
        PhCuLargeFree
    };

    return SizeOfInterface == sizeof(Interface) ? &Interface : NULL;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

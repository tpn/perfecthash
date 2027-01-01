/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaLocality.h

Abstract:

    This is the interface to the CUDA locality helpers.  They describe
    where a device's compute and memory live and let a solver keep its work
    there:

      - Device locality domains.  A large datacenter device can consist
        of more than one die, each with its own multiprocessors, share of
        the L2 cache and memory.  A partition confines a stream to one
        domain, so two independent solves can each stay on their own die.

      - Large device allocations made through the virtual memory
        management API, optionally placed in one locality domain.

      - A persisting L2 access window for a stream.

      - The host NUMA node and CPUs nearest the device, a thread binding
        restricted to the CPUs this process may already use, and host
        prefaulted staging memory with a preference for that node.

      - Whether the device reads host page tables directly, in which case
        kernels can address host memory without a staging copy.

    Every driver entry point is resolved at run time, so one build works
    with any CUDA 12 or 13 driver.  A facility the driver lacks reports
    PH_E_NOT_IMPLEMENTED and the caller keeps its ordinary path.

--*/

#pragma once

#include <PerfectHash/PerfectHash.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PH_CU_MAX_PARTITIONS 8
#define PH_CU_COHERENT_MAXIMUM_KEYS (16u << 10)

//
// A device with at least this many multiprocessors and compute
// capability 10 is treated as having two locality domains when the
// driver predates the attribute that reports the count.
//

#define PH_CU_MULTI_DOMAIN_MULTIPROCESSOR_THRESHOLD 128

//
// Allocations at or above this size use the virtual memory management
// path when the device supports it.
//

#define PH_CU_LARGE_ALLOCATION_THRESHOLD (32u << 20)

#define PH_CU_NO_LOCALITY_DOMAIN (-1)

typedef struct _PH_CU_LOCALITY_INFO {
    ULONG SizeOfStruct;
    LONG DeviceOrdinal;

    ULONG ComputeCapabilityMajor;
    ULONG ComputeCapabilityMinor;
    ULONG MultiprocessorCount;
    ULONG L2CacheSizeInBytes;
    ULONG MaximumSharedMemoryPerBlock;
    ULONG MaximumPersistingL2CacheSizeInBytes;
    ULONG MaximumAccessPolicyWindowSizeInBytes;

    //
    // LocalityDomainCount is the driver's count when it reports one, and
    // otherwise an inference from the device class.
    //

    ULONG LocalityDomainCount;
    ULONG LocalityDomainMultiprocessorCount;
    BOOLEAN LocalityDomainsReported;
    BOOLEAN GreenContextsSupported;
    BOOLEAN LocalityDomainSplitSupported;
    BOOLEAN VirtualAddressManagementSupported;

    //
    // IsCoherentHost is TRUE when the device can address ordinary host
    // memory in place: it accesses pageable memory, through the host page
    // tables, over a link with native atomics.  It describes addressing
    // only.  Which host node the memory sits on, and how far that node is
    // from the device, is a separate matter that HostNumaNode reports.
    //

    BOOLEAN HostNativeAtomicSupported;
    BOOLEAN PageableMemoryAccess;
    BOOLEAN PageableMemoryAccessUsesHostPageTables;
    BOOLEAN IsCoherentHost;

    //
    // PCI address and host topology.  HostNumaNode is -1 when unknown.
    // DeviceNumaNode is the node that backs device memory on a system
    // that exposes it as one, and -1 otherwise.  The CPU counts are zero
    // when the platform offers no topology.
    //

    ULONG PciDomain;
    ULONG PciBus;
    ULONG PciDevice;
    LONG HostNumaNode;
    LONG DeviceNumaNode;
    ULONG NumberOfLocalCpus;
    ULONG NumberOfAllowedCpus;
    ULONG NumberOfBindableCpus;
    ULONG HostPageSize;
} PH_CU_LOCALITY_INFO, *PPH_CU_LOCALITY_INFO;
typedef const PH_CU_LOCALITY_INFO *PCPH_CU_LOCALITY_INFO;

//
// Coherent page tables let small jobs avoid staging. Above this crossover,
// a single copy costs less than repeated accesses across the host link.
//

FORCEINLINE
BOOLEAN
PhCuLocalityUseHost(
    _In_ PCPH_CU_LOCALITY_INFO Info,
    _In_ ULONGLONG NumberOfKeys
    )
{
    return (BOOLEAN)(Info->IsCoherentHost && NumberOfKeys &&
                     NumberOfKeys <= PH_CU_COHERENT_MAXIMUM_KEYS);
}

typedef struct _PH_CU_PARTITION {
    PVOID GreenContext;
    PVOID Stream;
    ULONG MultiprocessorCount;
    LONG LocalityDomainId;
} PH_CU_PARTITION, *PPH_CU_PARTITION;

//
// SplitByLocalityDomain is TRUE when each partition is one of the
// device's own locality domains.  It is FALSE when the multiprocessors
// were divided by count, as on a single-domain device.
//

typedef struct _PH_CU_PARTITION_SET {
    ULONG NumberOfPartitions;
    LONG DeviceOrdinal;
    BOOLEAN SplitByLocalityDomain;
    BOOLEAN Padding[7];
    PH_CU_PARTITION Partitions[PH_CU_MAX_PARTITIONS];
} PH_CU_PARTITION_SET, *PPH_CU_PARTITION_SET;
typedef const PH_CU_PARTITION_SET *PCPH_CU_PARTITION_SET;

typedef struct _PH_CU_LARGE_ALLOCATION {
    ULONGLONG Address;
    ULONGLONG Size;
    ULONGLONG Handle;
    ULONGLONG Granularity;
    LONG LocalityDomainId;
    BOOLEAN UsesVirtualMemoryManagement;
    BOOLEAN Unmapped;
    BOOLEAN HandleReleased;
    BOOLEAN Padding;
} PH_CU_LARGE_ALLOCATION, *PPH_CU_LARGE_ALLOCATION;

//
// Partition creation flags for PhCuPartitionCreate.
//

typedef union _PH_CU_PARTITION_CREATE_FLAGS {
#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // Allow a split by multiprocessor count if a locality-domain
        // split is unavailable. This also permits a single-domain device
        // to supply multiple partitions.
        //

        ULONG Force:1;

        //
        // Unused bits must be zero.
        //

        ULONG Unused:31;
    };

    LONG AsLong;
    ULONG AsULong;
} PH_CU_PARTITION_CREATE_FLAGS;
C_ASSERT(sizeof(PH_CU_PARTITION_CREATE_FLAGS) == sizeof(ULONG));
typedef PH_CU_PARTITION_CREATE_FLAGS *PPH_CU_PARTITION_CREATE_FLAGS;
typedef const PH_CU_PARTITION_CREATE_FLAGS *PCPH_CU_PARTITION_CREATE_FLAGS;

FORCEINLINE
BOOLEAN
IsValidPhCuPartitionCreateFlags(
    _In_ PCPH_CU_PARTITION_CREATE_FLAGS Flags
    )
{
    if (!ARGUMENT_PRESENT(Flags)) {
        return FALSE;
    }

    if (Flags->Unused != 0) {
        return FALSE;
    }

    return TRUE;
}

//
// Host allocation flags for PhCuLocalityAllocateHost.
//

typedef union _PH_CU_HOST_ALLOC_FLAGS {
#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct _Struct_size_bytes_(sizeof(ULONG)) {

        //
        // Advise Linux to back the mapping with transparent huge pages.
        // The kernel decides whether to use them.
        //

        ULONG HugePages:1;

        //
        // Touch each page after applying the placement policy so the
        // first use of the buffer does not have to populate the mapping.
        //

        ULONG Prefault:1;

        //
        // Prefer the CPU-bearing NUMA node nearest the device. Allow
        // other nodes to supply pages under memory pressure.
        //

        ULONG Bind:1;

        //
        // Unused bits must be zero.
        //

        ULONG Unused:29;
    };

    LONG AsLong;
    ULONG AsULong;
} PH_CU_HOST_ALLOC_FLAGS;
C_ASSERT(sizeof(PH_CU_HOST_ALLOC_FLAGS) == sizeof(ULONG));
typedef PH_CU_HOST_ALLOC_FLAGS *PPH_CU_HOST_ALLOC_FLAGS;
typedef const PH_CU_HOST_ALLOC_FLAGS *PCPH_CU_HOST_ALLOC_FLAGS;

FORCEINLINE
BOOLEAN
IsValidPhCuHostAllocFlags(
    _In_ PCPH_CU_HOST_ALLOC_FLAGS Flags
    )
{
    if (!ARGUMENT_PRESENT(Flags)) {
        return FALSE;
    }

    if (Flags->Unused != 0) {
        return FALSE;
    }

    return TRUE;
}

//
// Keep the source names, but bind direct callers to distinct exports.
// The original exports took integers in place of the flag pointers.
// A mixed-version client must fail symbol resolution before either
// side can interpret the other version's argument.
//

#define PhCuPartitionCreate PhCuPartitionCreateV2
#define PhCuLocalityAllocateHost PhCuLocalityAllocateHostV2

//
// Describe the device with the given ordinal.  A CUDA context need not
// be current.
//

HRESULT
PhCuLocalityQuery(
    _In_ LONG DeviceOrdinal,
    _Out_ PPH_CU_LOCALITY_INFO Info
    );

//
// Divide the device's multiprocessors into partitions, each with its own
// stream.  Zero requests one partition per locality domain, or two on
// a single-domain device with Force set.  Without Force, a device that
// cannot split by domain returns PH_E_NOT_IMPLEMENTED.  The primary
// context must be current and stays usable alongside the partitions.
//
// NULL selects zero flags.  Nonzero Unused bits return E_INVALIDARG.
//

HRESULT
PhCuPartitionCreate(
    _In_ LONG DeviceOrdinal,
    _In_ ULONG RequestedPartitions,
    _In_opt_ PCPH_CU_PARTITION_CREATE_FLAGS Flags,
    _Out_ PPH_CU_PARTITION_SET Set
    );

//
// A domain split requires a matching virtual mapping for each solver
// allocation. A failed placement leaves Allocation empty. Run on the
// ordinary stream if the driver cannot place the entire working set.
// Release a successful allocation with PhCuLargeFree.
//

HRESULT
PhCuPartitionAllocate(
    _In_ PCPH_CU_PARTITION_SET Set,
    _In_ ULONG Index,
    _In_ ULONGLONG Bytes,
    _Out_ PPH_CU_LARGE_ALLOCATION Allocation
    );

VOID
PhCuPartitionDestroy(
    _Inout_ PPH_CU_PARTITION_SET Set
    );

//
// Allocate device memory.  A large request on a capable device is
// reserved and mapped through the virtual memory management API at the
// recommended granularity, in the given locality domain when one is
// named.  Anything else uses the ordinary allocator.  The primary
// context of the device must be current.  Freeing waits for the work
// outstanding in that context, so no kernel is left addressing the range.
//
// A named domain is a preference.  When the driver reports no such
// domain, or the domain is full, the memory comes from the device as a
// whole.  Allocation->LocalityDomainId holds the placement that was
// obtained, PH_CU_NO_LOCALITY_DOMAIN when it is not confined to one, so
// compare it with the request before drawing a conclusion from it.
//

HRESULT
PhCuLargeAllocate(
    _In_ LONG DeviceOrdinal,
    _In_ ULONGLONG Bytes,
    _In_ LONG LocalityDomainId,
    _Out_ PPH_CU_LARGE_ALLOCATION Allocation
    );

//
// S_OK clears the record. After failure, retry in the owning context
// only if Address is still set. A failed wait leaves the mapping intact.
// Unmapped and HandleReleased track completed VMM steps. An ordinary
// free can consume the address even on error, so it clears the record.
// Never use a range after submitting it for release.
//

HRESULT
PhCuLargeFree(
    _Inout_ PPH_CU_LARGE_ALLOCATION Allocation
    );

//
// Ask the device to keep a range resident in L2 for work on a stream.
// Returns PH_E_NOT_IMPLEMENTED when the device has no persisting cache.
// On a device with multiple locality domains both the window and its
// set-aside are bounded by half the L2 cache.
//
// The persisting share of the cache is a limit on the context, and it is
// withheld from every other kernel while it is raised.  Setting a window
// raises the limit to cover the range and stores the limit it replaced
// in SavedLimit.  If the window cannot be set, the limit is put back
// before the call returns.
//
// A zero size clears the window, puts SavedLimit back and resets the
// lines that still persist, so a caller that pairs the two calls leaves
// the context as it found it.  The reset applies to the whole context:
// windows on its other streams lose their persisting lines too.  Clear
// one window before setting another in the same context.
//

HRESULT
PhCuStreamSetPersistingWindow(
    _In_ PPH_CU_LOCALITY_INFO Info,
    _In_opt_ PVOID Stream,
    _In_opt_ PVOID Base,
    _In_ ULONGLONG Bytes,
    _Inout_ PULONGLONG SavedLimit
    );

//
// Restrict the calling thread to the CPUs nearest the device, among
// those it is already allowed to use.  Returns S_FALSE and leaves the
// thread alone when that set is empty or unknown, or when the platform
// offers no topology.
//

HRESULT
PhCuLocalityBindThread(
    _In_ PPH_CU_LOCALITY_INFO Info
    );

//
// Allocate page-aligned host memory for staging.  The size is rounded
// up to 2 MiB regardless of the huge-page advice.  NULL selects zero
// flags.  A zero size or nonzero Unused bits return E_INVALIDARG.
//
// Returns S_FALSE with the memory allocated when Bind was requested
// but the node is unknown, the kernel refused the preference or the
// platform lacks the facility.  On either S_OK or S_FALSE, pass the
// address and original byte count to PhCuLocalityFreeHost.
//

HRESULT
PhCuLocalityAllocateHost(
    _In_ PPH_CU_LOCALITY_INFO Info,
    _In_ ULONGLONG Bytes,
    _In_opt_ PCPH_CU_HOST_ALLOC_FLAGS Flags,
    _Outptr_ PVOID *Address
    );

VOID
PhCuLocalityFreeHost(
    _In_opt_ PVOID Address,
    _In_ ULONGLONG Bytes
    );

#ifdef __cplusplus
}
#endif

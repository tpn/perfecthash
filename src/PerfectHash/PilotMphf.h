/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotMphf.h

Abstract:

    Compact static Minimal Perfect Hash Function (MPHF) using PtrHash-inspired
    sharded skewed bucketing, 8-bit per-bucket pilots with bounded cuckoo
    displacement search, and a compact overflow-slot hole remap table
    (~2.55 bits/key for large single shards, 2.65-2.68 sharded).

    Supports both 32-bit and full-width (non-downsized) 64-bit keys, including
    literal key 0, with multi-threaded construction and 2-stage software-
    prefetched streaming batch lookup.

--*/

#pragma once

#include <PerfectHash/PerfectHashOnlineJit.h>

#ifdef _PERFECT_HASH_INTERNAL_BUILD
#include "stdafx.h"
#else
#include <PerfectHash/PerfectHash.h>
#endif
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "PhAes.h"
#ifndef PH_WINDOWS
#include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define PH_PILOT_MAX_THREADS 64u
#define PH_PILOT_MAX_PROCESSOR_GROUPS 64u
#define PH_PILOT_MULTI_SHARD_MIN_KEYS 262144ULL
#define PH_PILOT_TARGET_KEYS_PER_SHARD 98304ULL

static inline
uint32_t
PhPilotComputeNumParts(
    _In_ uint64_t NumberOfKeys
    )
{
    uint32_t NumParts;

    if (NumberOfKeys < PH_PILOT_MULTI_SHARD_MIN_KEYS) {
        return 1u;
    }

    //
    // Expose more parallelism up to the worker cap.  Beyond that, use
    // whole waves of 64 shards, keeping the average shard between 96K
    // and 192K keys to limit load variance.  Keep the dimensions
    // independent of the host and requested concurrency.
    //

    NumParts = (uint32_t)(NumberOfKeys / PH_PILOT_TARGET_KEYS_PER_SHARD);
    if (NumParts >= PH_PILOT_MAX_THREADS) {
        const uint64_t WaveKeys =
            2ULL * PH_PILOT_TARGET_KEYS_PER_SHARD * PH_PILOT_MAX_THREADS;

        NumParts = (uint32_t)((NumberOfKeys + WaveKeys - 1ULL) / WaveKeys) *
                   PH_PILOT_MAX_THREADS;
    }
    return NumParts;
}

static inline
uint32_t
PhPilotResolveConcurrencyInline(
    _In_ uint32_t RequestedConcurrency,
    _In_ uint32_t NumParts
    )
{
    uint32_t Threads = RequestedConcurrency;

    if (NumParts <= 1u) {
        return 1u;
    }

    if (Threads == 0u) {
        const char *Env = getenv("PERFECT_HASH_ONLINE_MAX_CONCURRENCY");
        if (Env && *Env && *Env != '-') {
            char *End = NULL;
            unsigned long long Parsed = 0;
            errno = 0;
            Parsed = strtoull(Env, &End, 10);
            if (errno == 0 && End != Env && *End == '\0' && Parsed > 0 &&
                Parsed <= UINT32_MAX) {
                Threads = (uint32_t)Parsed;
            }
        }
    }

    if (Threads == 0u) {
#ifdef PH_WINDOWS
        DWORD ActiveCount;

        ActiveCount = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        if (ActiveCount == 0u) {
            SYSTEM_INFO SysInfo;
            GetSystemInfo(&SysInfo);
            ActiveCount = SysInfo.dwNumberOfProcessors;
        }
        Threads = (ActiveCount > 0u) ? (uint32_t)ActiveCount : 1u;
#else
        long Cores = sysconf(_SC_NPROCESSORS_ONLN);
        Threads = (Cores > 0) ? (uint32_t)Cores : 1u;
#endif
    }

    if (Threads > NumParts) {
        Threads = NumParts;
    }
    if (Threads > PH_PILOT_MAX_THREADS) {
        Threads = PH_PILOT_MAX_THREADS;
    }
    if (Threads == 0u) {
        Threads = 1u;
    }
    return Threads;
}

static inline
uint32_t
PhPilotResolveEffectiveWorkers(
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t RequestedConcurrency
    )
{
    return PhPilotResolveConcurrencyInline(RequestedConcurrency,
                                           PhPilotComputeNumParts(NumberOfKeys));
}

typedef enum _PH_PILOT_PAGE_POLICY {
    PhPilotPagesAuto,
    PhPilotPagesLarge,
    PhPilotPagesDisabled
} PH_PILOT_PAGE_POLICY;

typedef enum _PH_PILOT_DATA_ALLOCATION {
    PhPilotDataSeparate,
    PhPilotDataAligned,
    PhPilotDataVirtual
} PH_PILOT_DATA_ALLOCATION;

//
// Keep the original allocation word in the table prefix.  Older tables
// have only the allocation bits set and end at Remap.  Only AES tables
// have a usable AesKeys extension.
//

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

typedef union _PH_PILOT_MPHF_TABLE_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bits 0 through 7.  PH_PILOT_DATA_ALLOCATION determines how to
        // free the pilot and remap arrays.
        //

        uint32_t DataAllocation:8;

        //
        // Bits 8 through 15.  Use the AES mapping and extended key data.
        //

        uint32_t UseAes:8;

        //
        // Bits 16 through 23.  The AES mapping can use CPU instructions.
        // Otherwise use the software implementation.
        //

        uint32_t HardwareAes:8;

        //
        // Bits 24 through 31 are reserved and must be zero.
        //

        uint32_t Reserved:8;
    };
} PH_PILOT_MPHF_TABLE_FLAGS, *PPH_PILOT_MPHF_TABLE_FLAGS;
typedef const PH_PILOT_MPHF_TABLE_FLAGS *PCPH_PILOT_MPHF_TABLE_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_PILOT_MPHF_TABLE_FLAGS) == sizeof(uint32_t),
    "PH_PILOT_MPHF_TABLE_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_PILOT_MPHF_TABLE_FLAGS) == sizeof(uint32_t),
    "PH_PILOT_MPHF_TABLE_FLAGS size mismatch."
);
#endif

typedef struct _PH_PILOT_MPHF_TABLE {
    uint64_t NumberOfKeys;
    uint64_t GlobalSeed;
    uint32_t KeySizeInBytes;
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;
    uint64_t TotalBuckets;
    uint64_t TotalSlots;
    uint32_t RemapCount;
    PH_PILOT_MPHF_TABLE_FLAGS Flags;
    uint64_t Attempts;
    uint64_t ObservedGroupMask;
    uint8_t *Pilots;
    uint32_t *Remap;
    PH_AES_KEYS AesKeys;
} PH_PILOT_MPHF_TABLE, *PPH_PILOT_MPHF_TABLE;

C_ASSERT(offsetof(PH_PILOT_MPHF_TABLE, Flags) == 52);
C_ASSERT(offsetof(PH_PILOT_MPHF_TABLE, Attempts) == 56);

HRESULT
PhPilotMphfCreate32(
    _In_reads_(NumberOfKeys) const uint32_t *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t MaximumConcurrency,
    _In_ uint64_t BaseSeed,
    _Outptr_ PPH_PILOT_MPHF_TABLE *TablePointer
    );

HRESULT
PhPilotMphfCreate64(
    _In_reads_(NumberOfKeys) const uint64_t *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t MaximumConcurrency,
    _In_ uint64_t BaseSeed,
    _Outptr_ PPH_PILOT_MPHF_TABLE *TablePointer
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
HRESULT
PhPilotMphfCreateEx(
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) const VOID *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t MaximumConcurrency,
    _In_ uint64_t BaseSeed,
    _In_ PH_PILOT_PAGE_POLICY PagePolicy,
    _In_ BOOLEAN UseAes,
    _Outptr_ PPH_PILOT_MPHF_TABLE *TablePointer
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
HRESULT
PhPilotAllocateTableData(
    _Inout_ PPH_PILOT_MPHF_TABLE Table,
    _In_ PH_PILOT_PAGE_POLICY PagePolicy
    );

//
// An older copy in the same process may assume two heap allocations.
// Bind internal calls locally while retaining the original ELF symbol.
//

#if defined(__ELF__) && defined(_PERFECT_HASH_INTERNAL_BUILD)
__attribute__((visibility("protected")))
#endif
VOID
PhPilotMphfDestroy(
    _In_opt_ _Post_invalid_ PPH_PILOT_MPHF_TABLE Table
    );

#if defined(__ELF__) || defined(__APPLE__)
__attribute__((visibility("hidden")))
#endif
int32_t
PhPilotMphfLookup32(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint32_t Key,
    _Out_ uint32_t *Index
    );

#if defined(__ELF__) && defined(_PERFECT_HASH_INTERNAL_BUILD)
__attribute__((visibility("protected")))
#endif
uint32_t
PhPilotMphfIndex32(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint32_t Key
    );

#if defined(__ELF__) && defined(_PERFECT_HASH_INTERNAL_BUILD)
__attribute__((visibility("protected")))
#endif
uint32_t
PhPilotMphfIndex64(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint64_t Key
    );

#if defined(__ELF__) || defined(__APPLE__)
__attribute__((visibility("hidden")))
#endif
int32_t
PhPilotMphfLookup128(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint64_t Low,
    _In_ uint64_t High,
    _Out_ uint32_t *Index
    );

#if defined(__ELF__) || defined(__APPLE__)
__attribute__((visibility("hidden")))
#endif
VOID
PhPilotMphfIndex128Batch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const PH_KEY128 *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

#if defined(__ELF__) && defined(_PERFECT_HASH_INTERNAL_BUILD)
__attribute__((visibility("protected")))
#endif
VOID
PhPilotMphfIndex32BatchScalar(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

#if defined(__ELF__) && defined(_PERFECT_HASH_INTERNAL_BUILD)
__attribute__((visibility("protected")))
#endif
VOID
PhPilotMphfIndex64BatchScalar(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

typedef struct _PH_PILOT_RING_ENTRY {
    uint64_t Hx;
    uint64_t GlobalBucket;
    uint32_t Part;
    uint32_t Reserved;
} PH_PILOT_RING_ENTRY, *PPH_PILOT_RING_ENTRY;

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
VOID
PhPilotLocateBatch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ const VOID *Keys,
    _In_ SIZE_T Count,
    _Out_writes_(Count) PPH_PILOT_RING_ENTRY Ring
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
VOID
PhPilotResolveBatch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const PH_PILOT_RING_ENTRY *Ring,
    _In_ SIZE_T Count,
    _Out_writes_(Count) uint32_t *Slots
    );

#if defined(__ELF__) && defined(_PERFECT_HASH_INTERNAL_BUILD)
__attribute__((visibility("protected")))
#endif
VOID
PhPilotMphfIndex32BatchPrefetch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

#if defined(__ELF__) && defined(_PERFECT_HASH_INTERNAL_BUILD)
__attribute__((visibility("protected")))
#endif
VOID
PhPilotMphfIndex64BatchPrefetch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

uint32_t
PhPilotResolveConcurrency(
    _In_ uint32_t RequestedConcurrency,
    _In_ uint32_t NumParts
    );

uint32_t
PhPilotSelectProcessorGroupWeighted(
    _In_reads_(GroupCount) const uint32_t *GroupWeights,
    _In_ uint32_t GroupCount,
    _Inout_updates_(GroupCount) int64_t *CurrentWeights,
    _In_ int64_t TotalWeight
    );

#ifdef PH_WINDOWS
uint32_t
PhPilotQueryProcessorGroups(
    _Out_writes_(PH_PILOT_MAX_PROCESSOR_GROUPS) uint32_t *GroupWeights,
    _Out_writes_(PH_PILOT_MAX_PROCESSOR_GROUPS) KAFFINITY *GroupMasks,
    _Out_ int64_t *OutTotalWeight,
    _Out_ uint32_t *OutActiveGroupCount
    );
#endif

#ifdef __cplusplus
}
#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

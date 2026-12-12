/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    PilotMphf.h

Abstract:

    Compact static Minimal Perfect Hash Function (MPHF) using PtrHash-inspired
    sharded skewed bucketing, 8-bit per-bucket pilots with bounded cuckoo
    displacement search, and a compact overflow-slot hole remap table
    (~2.5-2.65 bits/key).

    Supports both 32-bit and full-width (non-downsized) 64-bit keys, including
    literal key 0, with multi-threaded construction and 2-stage software-
    prefetched streaming batch lookup.

--*/

#pragma once

#include "stdafx.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PH_PILOT_MAX_THREADS 64u
#define PH_PILOT_MAX_PROCESSOR_GROUPS 64u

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
    uint32_t Reserved;
    uint64_t Attempts;
    uint64_t ObservedGroupMask;
    uint8_t *Pilots;
    uint32_t *Remap;
} PH_PILOT_MPHF_TABLE, *PPH_PILOT_MPHF_TABLE;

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

VOID
PhPilotMphfDestroy(
    _In_opt_ _Post_invalid_ PPH_PILOT_MPHF_TABLE Table
    );

uint32_t
PhPilotMphfIndex32(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint32_t Key
    );

uint32_t
PhPilotMphfIndex64(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ uint64_t Key
    );

VOID
PhPilotMphfIndex32BatchScalar(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

VOID
PhPilotMphfIndex64BatchScalar(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

VOID
PhPilotMphfIndex32BatchPrefetch(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    );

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

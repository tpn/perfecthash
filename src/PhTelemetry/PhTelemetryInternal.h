/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhTelemetryInternal.h

Abstract:

    Private index, storage and reducer interfaces.

--*/

#pragma once

#include <PerfectHash/PhTelemetry.h>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <stdio.h>

typedef PH_ONLINE_JIT_CONTEXT *PPH_ONLINE_JIT_CONTEXT;
typedef PH_ONLINE_JIT_TABLE *PPH_ONLINE_JIT_TABLE;

typedef struct _PH_PAGE_RANGE {
    uint64_t Page;
    uint32_t First;
    uint32_t Limit;
} PH_PAGE_RANGE, *PPH_PAGE_RANGE;
typedef const PH_PAGE_RANGE *PCPH_PAGE_RANGE;

typedef struct _PH_PAGE4K_RANGE {
    uint64_t Page;
    uint32_t First;
    uint32_t Limit;
    uint32_t Carry;
    uint32_t BinCounts;
} PH_PAGE4K_RANGE, *PPH_PAGE4K_RANGE;
typedef const PH_PAGE4K_RANGE *PCPH_PAGE4K_RANGE;

struct _PH_TELEMETRY_INDEX {
    PPH_ONLINE_JIT_TABLE PageTable;
    uint32_t *PageSlotToIndex;
    PPH_PAGE4K_RANGE Pages4K;
    uint32_t NumberOfPages4K;
    int HasLargeSpans;
    PPH_ONLINE_JIT_TABLE Table;
    uint32_t *SlotToOrdinal;
    uint16_t *EntryOffsets;
    uint32_t *Enclosing;
    uint64_t *PrefixEnd;
    int Narrow;
    uint32_t NumberOfFunctions;
    uint32_t NumberOfModules;
    uint32_t NumberOfPages;
    uint32_t StringsSize;
    PPH_SCOPE_FUNCTION_RECORD Functions;
    PPH_SCOPE_MODULE_RECORD Modules;
    PPH_PAGE_RANGE Pages;
    char *Strings;
};

PPH_TELEMETRY_INDEX
PhTelemetrySessionIndex(
    _In_ PPH_TELEMETRY_SESSION Session
    );

uint64_t
PhTelemetrySessionPeriod(
    _In_ PPH_TELEMETRY_SESSION Session
    );

void
PhTelemetrySessionSetFlags(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ PCPH_SCOPE_FLAGS Flags
    );

#ifdef __linux__

#define PH_PERF_PAGES 64

struct perf_event_mmap_page;

typedef struct _PH_PERF_RING {
    int Fd;
    struct perf_event_mmap_page *Page;
} PH_PERF_RING, *PPH_PERF_RING;
typedef const PH_PERF_RING *PCPH_PERF_RING;

struct _PH_TELEMETRY_CAPTURE {
    PPH_TELEMETRY_SESSION Session;
    size_t PageSize;
    uint64_t SampleType;
    uint32_t Count;
    uint8_t Scratch[UINT16_MAX];
    PH_PERF_RING Rings[];
};

size_t
PhTelemetrySessionCountOrdinals(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_reads_(Count) const uint32_t *Ordinals,
    _In_ size_t Count
    );

#endif

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhComputeEpoch(
    _In_reads_(NumberOfFunctions) PCPH_SCOPE_FUNCTION_RECORD Functions,
    _In_ uint32_t NumberOfFunctions,
    _In_reads_(NumberOfFunctions) const uint32_t *Counts,
    _In_reads_opt_(NumberOfFunctions) const uint32_t *PreviousCounts,
    _Inout_updates_opt_(NumberOfFunctions) double *Ema,
    _Out_writes_opt_(NumberOfFunctions) double *Deltas,
    _Inout_ PPH_SCOPE_EPOCH_META Meta
    );

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhMapFile(
    _In_z_ const char *Path,
    _Out_ const void **Base,
    _Out_ size_t *Size
    );

void
PhUnmapFile(
    _In_ const void *Base,
    _In_ size_t Size
    );

_Success_(return != NULL)
FILE *
PhCreateTemporary(
    _In_z_ const char *Path,
    _Out_ char **Temporary
    );

int32_t
PhPublishFile(
    _In_ FILE *File,
    _In_ char *Temporary,
    _In_z_ const char *Path,
    _In_ int Success
    );

typedef struct _PH_RETIRED_EPOCH {
    PH_SCOPE_EPOCH_META Meta;
    uint32_t *Pairs;
    double *Deltas;
} PH_RETIRED_EPOCH, *PPH_RETIRED_EPOCH;
typedef const PH_RETIRED_EPOCH *PCPH_RETIRED_EPOCH;

int32_t
PhWriteRetired(
    _In_z_ const char *Path,
    _In_ PCPH_SCOPE_HEADER Header,
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_opt_ PCPH_RETIRED_EPOCH Epochs
    );

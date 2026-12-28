/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhTelemetry.h

Abstract:

    Function address indexing, epoch counters and branch telemetry.
    All routines returning status use zero for success. Paths are UTF-8.
    Finish concurrent calls before releasing a handle or its owner.
    On POSIX, new and replaced cache and trace files are owner-only.

--*/

#pragma once

#include <stdint.h>
#include <stddef.h>
#if defined(_MSC_VER)
#include <sal.h>
#elif !defined(_In_)
#include <PerfectHash/no_sal2.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(PH_TELEMETRY_EXPORTS)
#define PH_TELEMETRY_API __declspec(dllexport)
#elif defined(PH_TELEMETRY_EXPORTS)
#define PH_TELEMETRY_API __attribute__((visibility("default")))
#else
#define PH_TELEMETRY_API
#endif

#define PH_TELEMETRY_SUCCESS            0
#define PH_TELEMETRY_INVALID_ARGUMENT  -1
#define PH_TELEMETRY_INVALID_IMAGE     -2
#define PH_TELEMETRY_NO_MEMORY         -3
#define PH_TELEMETRY_IO_ERROR          -4
#define PH_TELEMETRY_BUILD_FAILED      -5
#define PH_TELEMETRY_NOT_IMPLEMENTED   -6
#define PH_TELEMETRY_OVERFLOW          -7
#define PH_TELEMETRY_NO_EPOCH          -8
#define PH_TELEMETRY_INVALID_ORDINAL UINT32_MAX

#define PH_SCOPE_FLAG_LBR_SAMPLED       1u
#define PH_SCOPE_FLAG_EXACT_HOOK        2u
#define PH_SCOPE_FLAG_PMU_IP_SAMPLED    4u
#define PH_SCOPE_FLAG_MULTI_MODULE_64   8u
#define PH_SCOPE_FLAG_SYNTHETIC        16u
#define PH_SCOPE_ENCODING_DENSE_U32             0u
#define PH_SCOPE_ENCODING_SPARSE_ORD_COUNT_U32  1u

typedef struct _PH_TELEMETRY_INDEX PH_TELEMETRY_INDEX, *PPH_TELEMETRY_INDEX;
typedef const PH_TELEMETRY_INDEX *PCPH_TELEMETRY_INDEX;
typedef struct _PH_TELEMETRY_SESSION PH_TELEMETRY_SESSION, *PPH_TELEMETRY_SESSION;
typedef struct _PH_TELEMETRY_CAPTURE PH_TELEMETRY_CAPTURE, *PPH_TELEMETRY_CAPTURE;

//
// PHSCOPE1. All fields are little-endian. Section offsets are absolute,
// except DataRelOffset (bytes from EpochsDataOffset) and string offsets
// (bytes from StringsOffset). Epoch stride is 72 bytes, <QQQIIIIffQIIff.
//

typedef struct _PH_SCOPE_HEADER {
    char Magic[8];
    uint32_t Version;
    uint32_t Flags;
    uint64_t EpochPeriodNs;
    uint32_t NumberOfFunctions;
    uint32_t NumberOfModules;
    uint32_t NumberOfEpochs;
    uint32_t EpochEncoding;
    uint64_t ModulesOffset;
    uint64_t FunctionsOffset;
    uint64_t EpochsMetaOffset;
    uint64_t EpochsDataOffset;
    uint64_t EpochsDataSize;
    uint64_t StringsOffset;
    uint32_t StringsSize;
    uint32_t TargetArch;
    uint8_t Reserved[32];
} PH_SCOPE_HEADER, *PPH_SCOPE_HEADER;

typedef struct _PH_SCOPE_MODULE_RECORD {
    uint64_t BaseVa;
    uint64_t ByteSize;
    uint32_t NameStringOffset;
    uint32_t BuildIdStringOffset;
    uint32_t FirstFuncOrdinal;
    uint32_t FunctionCount;
} PH_SCOPE_MODULE_RECORD, *PPH_SCOPE_MODULE_RECORD;

typedef struct _PH_SCOPE_FUNCTION_RECORD {
    uint64_t EntryVa;
    uint32_t ByteSize;
    uint32_t ModuleIndex;
    uint32_t SymbolStringOffset;
    uint32_t ClusterId;
} PH_SCOPE_FUNCTION_RECORD, *PPH_SCOPE_FUNCTION_RECORD;

typedef struct _PH_SCOPE_EPOCH_META {
    uint64_t StartNs;
    uint64_t DurationNs;
    uint64_t TotalEvents;
    uint32_t ActiveFunctions;
    uint32_t ActivePages4K;
    uint32_t IdealPackedPages4K;
    uint32_t PhaseId;
    float AdjacentCosine;
    float EntropyBits;
    uint64_t DataRelOffset;
    uint32_t RecordCount;
    uint32_t TopSpikeOrdinal;
    float TopSpikeDelta;
    float ReservedF;
} PH_SCOPE_EPOCH_META, *PPH_SCOPE_EPOCH_META;

typedef struct _PH_SCOPE_VIEW {
    const PH_SCOPE_HEADER *Header;
    const PH_SCOPE_MODULE_RECORD *Modules;
    const PH_SCOPE_FUNCTION_RECORD *Functions;
    const PH_SCOPE_EPOCH_META *Epochs;
    const uint32_t *Data;
    const char *Strings;
    size_t Size;
} PH_SCOPE_VIEW, *PPH_SCOPE_VIEW;

//
// Counts contains one dense array per epoch. Writer calculates offsets,
// record counts, magic and version. A view borrows the entire mapping.
// Keep the file unchanged until PhTelemetryCloseScopeFile.
//

PH_TELEMETRY_API
int32_t
PhTelemetryWriteScopeFile(
    _In_z_ const char *Path,
    _In_ const PH_SCOPE_HEADER *Header,
    _In_ const PH_SCOPE_MODULE_RECORD *Modules,
    _In_ const PH_SCOPE_FUNCTION_RECORD *Functions,
    _In_opt_ const PH_SCOPE_EPOCH_META *Epochs,
    _In_opt_ const uint32_t *const *Counts,
    _In_ const char *Strings
    );

PH_TELEMETRY_API
int32_t
PhTelemetryReadScopeFile(
    _In_z_ const char *Path,
    _Out_ PPH_SCOPE_VIEW View
    );

PH_TELEMETRY_API
void
PhTelemetryCloseScopeFile(
    _Inout_ PPH_SCOPE_VIEW View
    );

//
// Index creation copies the inputs. EntryVas must be strictly increasing.
// Module indices are nondecreasing, defaulting to module zero. Missing
// sizes default to 16 bytes. Cache publication is best effort. A missing
// or unwritable directory leaves the in-memory index usable with CacheHit
// set to zero.
//

typedef struct _PH_TELEMETRY_SYMBOLS {
    uint32_t NumberOfFunctions;
    uint32_t NumberOfModules;
    const uint32_t *ByteSizes;
    const uint32_t *ModuleIndices;
    const char *const *Symbols;
    const char *const *ModuleNames;
    const char *const *BuildIds;
} PH_TELEMETRY_SYMBOLS, *PPH_TELEMETRY_SYMBOLS;

PH_TELEMETRY_API
int32_t
PhTelemetryCreateIndex64(
    _In_ const uint64_t *EntryVas,
    _In_ const PH_TELEMETRY_SYMBOLS *Symbols,
    _Out_ PPH_TELEMETRY_INDEX *Index
    );

PH_TELEMETRY_API
int32_t
PhTelemetryCreateIndex32(
    _In_ const uint32_t *EntryVas,
    _In_ const PH_TELEMETRY_SYMBOLS *Symbols,
    _Out_ PPH_TELEMETRY_INDEX *Index
    );

PH_TELEMETRY_API
int32_t
PhTelemetryOpenOrCreateCachedIndex64(
    _In_ const uint64_t *EntryVas,
    _In_ const PH_TELEMETRY_SYMBOLS *Symbols,
    _In_z_ const char *BuildId,
    _In_z_ const char *CacheDir,
    _Out_ uint32_t *CacheHit,
    _Out_ PPH_TELEMETRY_INDEX *Index
    );

PH_TELEMETRY_API
void
PhTelemetryCloseIndex(
    _In_opt_ PPH_TELEMETRY_INDEX Index
    );

PH_TELEMETRY_API
int32_t
PhTelemetryLookupBatch64(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_reads_(Count) const uint64_t *Vas,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Ordinals
    );

PH_TELEMETRY_API
int32_t
PhTelemetryLookupBatch32(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_reads_(Count) const uint32_t *Vas,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Ordinals
    );

PH_TELEMETRY_API
uint32_t
PhTelemetryResolveContainingFunction64(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_ uint64_t Pc
    );

//
// Sessions borrow Index. Producer calls may run concurrently with epoch
// rotation. Each producing thread reserves a ring until session close.
// Reuse worker threads for long captures. A rotation drains each producer
// to its published cursor.
// Unknown addresses are ignored. Rotate before polling or saving. Poll
// copies a retired epoch by zero-based position, returning NO_EPOCH when
// unavailable. If a counter saturates, rotation publishes the epoch with
// that count clamped to UINT32_MAX, reports PH_TELEMETRY_OVERFLOW once,
// and advances to a fresh buffer. Stop captures before closing a session.
//

typedef struct _PH_TELEMETRY_SPIKE {
    uint32_t Ordinal;
    float Delta;
} PH_TELEMETRY_SPIKE, *PPH_TELEMETRY_SPIKE;

PH_TELEMETRY_API
int32_t
PhTelemetrySessionCreate(
    _In_ PPH_TELEMETRY_INDEX Index,
    _In_ uint32_t Buffers,
    _In_ uint64_t EpochPeriodNs,
    _In_ uint32_t Flags,
    _Out_ PPH_TELEMETRY_SESSION *Session
    );

PH_TELEMETRY_API
int32_t
PhTelemetrySessionPushVa64(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint64_t Va
    );

PH_TELEMETRY_API
int32_t
PhTelemetrySessionPushBatch64(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_reads_(Count) const uint64_t *Vas,
    _In_ size_t Count
    );

PH_TELEMETRY_API
int32_t
PhTelemetrySessionRotateEpoch(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint64_t StartNs,
    _In_ uint64_t DurationNs,
    _In_ uint32_t PhaseId
    );

PH_TELEMETRY_API
int32_t
PhTelemetrySessionPollEpoch(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint32_t Epoch,
    _Out_ PPH_SCOPE_EPOCH_META Meta,
    _Out_writes_(Capacity) uint32_t *Counts,
    _In_ size_t Capacity
    );

PH_TELEMETRY_API
int32_t
PhTelemetryGetEpochTopSpikes(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint32_t Epoch,
    _Out_writes_(Capacity) PPH_TELEMETRY_SPIKE Spikes,
    _In_ uint32_t Capacity,
    _Out_ uint32_t *Written
    );

PH_TELEMETRY_API
int32_t
PhTelemetrySessionWriteScopeFile(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_z_ const char *Path,
    _In_ uint32_t Encoding
    );

PH_TELEMETRY_API
void
PhTelemetrySessionClose(
    _In_opt_ PPH_TELEMETRY_SESSION Session
    );

typedef struct _PH_TELEMETRY_EDGE {
    uint32_t SrcFuncOrdinal;
    uint32_t SrcOffset;
    uint32_t DstFuncOrdinal;
    uint32_t DstOffset;
    uint64_t Count;
    uint64_t Mispredicts;
} PH_TELEMETRY_EDGE, *PPH_TELEMETRY_EDGE;

//
// Live captures borrow Session. Serialize poll and stop. Pid zero selects
// the calling thread, Inherit includes future child tasks. Flags reports
// LBR or IP sampling. Poll counts resolved events, not lost samples.
//
// Ingest requires a stable, seekable, uncompressed PERFILE2 image with a
// common sample layout and no PERF_SAMPLE_READ. Use 1..64 workers (0
// selects 1). NULL ModulePath uses process VAs. A local little-endian
// ELF64 path translates matching mappings to link-time addresses. A bare
// name without a local image uses file offsets. Module translation across
// multiple processes requires PERF_SAMPLE_TID.
// Reserve Session exclusively during ingestion. Timed samples
// and a nonzero session period retire nonempty windows automatically.
// Both sources set sampling flags. Release edges with PhTelemetryFreeEdges.
//

PH_TELEMETRY_API
int32_t
PhTelemetryStartLinuxPerfCapture(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ int32_t Pid,
    _In_ uint64_t SamplePeriod,
    _In_ uint32_t Inherit,
    _Out_ PPH_TELEMETRY_CAPTURE *Capture,
    _Out_ uint32_t *Flags
    );

PH_TELEMETRY_API
int32_t
PhTelemetryPollLinuxPerfCapture(
    _Inout_ PPH_TELEMETRY_CAPTURE Capture,
    _Out_ uint64_t *Events
    );

PH_TELEMETRY_API
void
PhTelemetryStopLinuxPerfCapture(
    _In_opt_ PPH_TELEMETRY_CAPTURE Capture
    );

PH_TELEMETRY_API
int32_t
PhTelemetryIngestPerfDataFile(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_z_ const char *Path,
    _In_opt_ const char *ModulePath,
    _In_ uint32_t Workers,
    _Out_ PPH_TELEMETRY_EDGE *Edges,
    _Out_ uint64_t *EdgeCount
    );

PH_TELEMETRY_API
void
PhTelemetryFreeEdges(
    _In_opt_ PPH_TELEMETRY_EDGE Edges
    );

#ifdef __linux__
//
// The following entry points are supplied by the individual Linux shims.
// Set PERFECTHASH_SCOPE_OUT before launch for instrumented function traces.
// For static compiler-rt, link IcallPgoAdapter.c into the executable with
// -Wl,--wrap=__llvm_profile_instrument_target -lPerfectHashIcallPgo.
// Join profiled threads before exit. For manual profile writes, first
// flush each participating thread. Recursive entries into the shims are
// ignored. Exclude signal handlers from instrumentation. Exact hook
// counts exceeding UINT32_MAX are clamped with a diagnostic on stderr.
//

void
PhHookRecordEntry(
    _In_ uint64_t Va
    );

void
PhIcallPgoFlush(
    void
    );

uint64_t
PhIcallPgoFoldCount(
    void
    );
#endif

#ifdef __cplusplus
}
#endif

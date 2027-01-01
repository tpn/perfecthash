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
#define PH_SCOPE_FLAG_PSS_SAMPLED       32u
#define PH_SCOPE_FLAG_DURATION_RDTSC    64u

#define PH_WIN_COUNTER_INTERLOCKED      0u
#define PH_WIN_COUNTER_TEB_STRIPED      1u
#define PH_WIN_COUNTER_RING_SIMD        2u

#define PH_WIN_GRANULARITY_ENTRY_ONLY   0u
#define PH_WIN_GRANULARITY_ENTRY_EXIT   1u

#define PH_PDB_STATUS_NONE              0u
#define PH_PDB_STATUS_MATCHED           1u
#define PH_PDB_STATUS_MISSING           2u
#define PH_PDB_STATUS_MISMATCH          3u
#define PH_PDB_STATUS_FORCED            4u

#define PH_HOOK_SKIP_NONE               0u
#define PH_HOOK_SKIP_TOO_SMALL          1u
#define PH_HOOK_SKIP_EARLY_RET_OR_TRAP  2u
#define PH_HOOK_SKIP_INTERIOR_BRANCH    3u
#define PH_HOOK_SKIP_RIP_OUT_OF_RANGE   4u
#define PH_HOOK_SKIP_UNSUPPORTED_INSN   5u
#define PH_HOOK_SKIP_ACTIVE_THREAD_RIP  6u
#define PH_HOOK_SKIP_NO_SLAB            7u

#define PH_SCOPE_ENCODING_DENSE_U32             0u
#define PH_SCOPE_ENCODING_SPARSE_ORD_COUNT_U32  1u

typedef struct _PH_TELEMETRY_INDEX PH_TELEMETRY_INDEX;
typedef PH_TELEMETRY_INDEX *PPH_TELEMETRY_INDEX;
typedef const PH_TELEMETRY_INDEX *PCPH_TELEMETRY_INDEX;

typedef struct _PH_TELEMETRY_SESSION PH_TELEMETRY_SESSION;
typedef PH_TELEMETRY_SESSION *PPH_TELEMETRY_SESSION;
typedef const PH_TELEMETRY_SESSION *PCPH_TELEMETRY_SESSION;

typedef struct _PH_TELEMETRY_CAPTURE PH_TELEMETRY_CAPTURE;
typedef PH_TELEMETRY_CAPTURE *PPH_TELEMETRY_CAPTURE;
typedef const PH_TELEMETRY_CAPTURE *PCPH_TELEMETRY_CAPTURE;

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
typedef const PH_SCOPE_HEADER *PCPH_SCOPE_HEADER;

typedef struct _PH_SCOPE_MODULE_RECORD {
    uint64_t BaseVa;
    uint64_t ByteSize;
    uint32_t NameStringOffset;
    uint32_t BuildIdStringOffset;
    uint32_t FirstFuncOrdinal;
    uint32_t FunctionCount;
} PH_SCOPE_MODULE_RECORD, *PPH_SCOPE_MODULE_RECORD;
typedef const PH_SCOPE_MODULE_RECORD *PCPH_SCOPE_MODULE_RECORD;

typedef struct _PH_SCOPE_FUNCTION_RECORD {
    uint64_t EntryVa;
    uint32_t ByteSize;
    uint32_t ModuleIndex;
    uint32_t SymbolStringOffset;
    uint32_t ClusterId;
} PH_SCOPE_FUNCTION_RECORD, *PPH_SCOPE_FUNCTION_RECORD;
typedef const PH_SCOPE_FUNCTION_RECORD *PCPH_SCOPE_FUNCTION_RECORD;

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
typedef const PH_SCOPE_EPOCH_META *PCPH_SCOPE_EPOCH_META;

typedef struct _PH_SCOPE_VIEW {
    PCPH_SCOPE_HEADER Header;
    PCPH_SCOPE_MODULE_RECORD Modules;
    PCPH_SCOPE_FUNCTION_RECORD Functions;
    PCPH_SCOPE_EPOCH_META Epochs;
    const uint32_t *Data;
    const char *Strings;
    size_t Size;
} PH_SCOPE_VIEW, *PPH_SCOPE_VIEW;
typedef const PH_SCOPE_VIEW *PCPH_SCOPE_VIEW;

//
// Counts contains one dense array per epoch. Writer calculates offsets,
// record counts, magic and version. A view borrows the entire mapping.
// Keep the file unchanged until PhTelemetryCloseScopeFile.
//

PH_TELEMETRY_API
int32_t
PhTelemetryWriteScopeFile(
    _In_z_ const char *Path,
    _In_ PCPH_SCOPE_HEADER Header,
    _In_ PCPH_SCOPE_MODULE_RECORD Modules,
    _In_ PCPH_SCOPE_FUNCTION_RECORD Functions,
    _In_opt_ PCPH_SCOPE_EPOCH_META Epochs,
    _In_opt_ const uint32_t *const *Counts,
    _In_ const char *Strings
    );

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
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
typedef const PH_TELEMETRY_SYMBOLS *PCPH_TELEMETRY_SYMBOLS;

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryCreateIndex64(
    _In_reads_(Symbols->NumberOfFunctions) const uint64_t *EntryVas,
    _In_ PCPH_TELEMETRY_SYMBOLS Symbols,
    _Out_ PPH_TELEMETRY_INDEX *Index
    );

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryCreateIndex32(
    _In_reads_(Symbols->NumberOfFunctions) const uint32_t *EntryVas,
    _In_ PCPH_TELEMETRY_SYMBOLS Symbols,
    _Out_ PPH_TELEMETRY_INDEX *Index
    );

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryOpenOrCreateCachedIndex64(
    _In_reads_(Symbols->NumberOfFunctions) const uint64_t *EntryVas,
    _In_ PCPH_TELEMETRY_SYMBOLS Symbols,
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
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryLookupBatch64(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_reads_(Count) const uint64_t *Vas,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Ordinals
    );

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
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
// Resolve each PC to the latest entry whose range contains it, or
// PH_TELEMETRY_INVALID_ORDINAL. Both arrays may be NULL for Count zero.
// Concurrent readers may share Index until PhTelemetryCloseIndex.
//

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryResolveContainingBatch64(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_reads_(Count) const uint64_t *Pcs,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Ordinals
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
typedef const PH_TELEMETRY_SPIKE *PCPH_TELEMETRY_SPIKE;

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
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
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetrySessionPollEpoch(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint32_t Epoch,
    _Out_ PPH_SCOPE_EPOCH_META Meta,
    _Out_writes_to_(Capacity, Meta->RecordCount) uint32_t *Counts,
    _In_ size_t Capacity
    );

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryGetEpochTopSpikes(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_ uint32_t Epoch,
    _Out_writes_to_(Capacity, *Written) PPH_TELEMETRY_SPIKE Spikes,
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
typedef const PH_TELEMETRY_EDGE *PCPH_TELEMETRY_EDGE;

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
// Live capture sets sampling flags at startup. File ingestion sets them
// when replaying samples. Release edges with PhTelemetryFreeEdges.
//

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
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
_Success_(return == PH_TELEMETRY_SUCCESS)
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
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryIngestPerfDataFile(
    _Inout_ PPH_TELEMETRY_SESSION Session,
    _In_z_ const char *Path,
    _In_opt_z_ const char *ModulePath,
    _In_ uint32_t Workers,
    _Out_ PPH_TELEMETRY_EDGE *Edges,
    _Out_ uint64_t *EdgeCount
    );

PH_TELEMETRY_API
void
PhTelemetryFreeEdges(
    _In_opt_ PPH_TELEMETRY_EDGE Edges
    );

//
// The planner is portable and never reads target memory. Supply the known
// function extent and optional contiguous bytes immediately before entry.
// A successful call may report a nonzero SkipReason. Only PH_HOOK_SKIP_NONE
// produces executable code. StolenBytes covers whole instructions. With a
// usable five-byte pre-pad only two entry bytes need patching. The relocated
// prefix still executes in full before the jump back.
//

typedef struct _PH_X64_PROLOGUE_PLAN {
    uint32_t StolenBytes;
    uint32_t RelocatedBytes;
    uint32_t UsesHotpatchPrePad;
    uint32_t SkipReason;
    uint8_t RelocatedCode[96];
} PH_X64_PROLOGUE_PLAN, *PPH_X64_PROLOGUE_PLAN;
typedef const PH_X64_PROLOGUE_PLAN *PCPH_X64_PROLOGUE_PLAN;

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryPlanX64PrologueHook(
    _In_reads_bytes_(AvailableBytes) const uint8_t *Code,
    _In_ size_t AvailableBytes,
    _In_ size_t PrePadBytes,
    _In_reads_bytes_opt_(PrePadBytes) const uint8_t *PrePad,
    _In_ uint64_t TargetVa,
    _In_ uint64_t TrampolineBodyVa,
    _Out_ PPH_X64_PROLOGUE_PLAN Plan
    );

//
// A64 instructions are little-endian. All three addresses must be aligned
// to four bytes. PatchOffset leaves a leading BTI landing pad intact.
// TrampolineSlotVa selects the branch width at the patch site. The relocated
// instructions and their jump back start at TrampolineBodyVa. Long jumps
// and some expanded literal loads use X16 as scratch. As on x64 this is a
// bounded preview. The agent checks the entire function before patching.
//

typedef struct _PH_ARM64_PROLOGUE_PLAN {
    uint32_t StolenBytes;
    uint32_t RelocatedBytes;
    uint32_t PatchOffset;
    uint32_t UsesNearBranch;
    uint32_t SkipReason;
    uint8_t RelocatedCode[96];
} PH_ARM64_PROLOGUE_PLAN, *PPH_ARM64_PROLOGUE_PLAN;
typedef const PH_ARM64_PROLOGUE_PLAN *PCPH_ARM64_PROLOGUE_PLAN;

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryPlanArm64PrologueHook(
    _In_reads_bytes_(AvailableBytes) const uint8_t *Code,
    _In_ size_t AvailableBytes,
    _In_ uint64_t TargetVa,
    _In_ uint64_t TrampolineSlotVa,
    _In_ uint64_t TrampolineBodyVa,
    _Out_ PPH_ARM64_PROLOGUE_PLAN Plan
    );

//
// TargetArch uses the scope encoding (1 = x64, 2 = ARM64, 3 = x86,
// 0 = unknown). Release the process list and module symbol result with
// their corresponding Free routines, including all nested UTF-8 strings.
// The PE debug record is self-contained. BuildId concatenates the 32
// uppercase GUID digits and decimal age. Empty fields indicate no RSDS.
//

typedef struct _PH_WIN_PROCESS_INFO {
    uint32_t Pid;
    uint32_t ParentPid;
    uint32_t SessionId;
    uint32_t TargetArch;
    uint32_t IsAttachable;
    char *ImageName;
    char *ExecutablePath;
} PH_WIN_PROCESS_INFO, *PPH_WIN_PROCESS_INFO;
typedef const PH_WIN_PROCESS_INFO *PCPH_WIN_PROCESS_INFO;

typedef struct _PH_PE_DEBUG_INFO {
    uint32_t TargetArch;
    uint32_t SizeOfImage;
    uint32_t PdataCount;
    uint32_t ExportCount;
    uint32_t CodeViewAge;
    char CodeViewGuid[33];
    char BuildId[43];
    char EmbeddedPdbPath[32768];
} PH_PE_DEBUG_INFO, *PPH_PE_DEBUG_INFO;
typedef const PH_PE_DEBUG_INFO *PCPH_PE_DEBUG_INFO;

typedef struct _PH_WIN_RESOLVED_SYMBOL {
    uint32_t Rva;
    uint32_t ByteSize;
    char *SymbolName;
} PH_WIN_RESOLVED_SYMBOL, *PPH_WIN_RESOLVED_SYMBOL;
typedef const PH_WIN_RESOLVED_SYMBOL *PCPH_WIN_RESOLVED_SYMBOL;

typedef struct _PH_WIN_MODULE_SYMBOLS {
    uint32_t PdbStatus;
    uint32_t NumberOfSymbols;
    char *ResolvedPdbPath;
    _Field_size_full_(NumberOfSymbols) PPH_WIN_RESOLVED_SYMBOL Symbols;
} PH_WIN_MODULE_SYMBOLS, *PPH_WIN_MODULE_SYMBOLS;
typedef const PH_WIN_MODULE_SYMBOLS *PCPH_WIN_MODULE_SYMBOLS;

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryEnumProcesses(
    _Out_ PPH_WIN_PROCESS_INFO *Processes,
    _Out_ uint32_t *Count
    );

PH_TELEMETRY_API
void
PhTelemetryFreeProcesses(
    _In_reads_opt_(Count) PPH_WIN_PROCESS_INFO Processes,
    _In_ uint32_t Count
    );

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryInspectPeDebugInfo(
    _In_z_ const char *Path,
    _Out_ PPH_PE_DEBUG_INFO Info
    );

//
// A missing or mismatched PDB still permits PE-only resolution. ForceLoad
// requires an explicit PDB path. BaseVa zero uses the preferred image base.
// Results are ordered by RVA. An unnamed .pdata range has a NULL name,
// and a zero ByteSize means that no reliable extent was found.
//

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryResolveModuleSymbolsWin(
    _In_z_ const char *ModulePath,
    _In_ uint64_t BaseVa,
    _In_opt_z_ const char *ExplicitPdbPath,
    _In_ uint32_t ForceLoad,
    _Out_ PPH_WIN_MODULE_SYMBOLS Result
    );

PH_TELEMETRY_API
void
PhTelemetryFreeModuleSymbolsWin(
    _Inout_ PPH_WIN_MODULE_SYMBOLS Result
    );

//
// Live capture requires another same-user Windows process. The x64 agent
// targets x64 code. The ARM64 controller targets A64 code in ARM64 and
// ARM64EC processes. Pass a full path to the matching agent DLL and live
// addresses in loaded PE images.
// Assign each ordinal in [0, Count) exactly once. Keep target modules loaded
// until stop. Use trusted executable function extents. System routines
// needed by the agent are unsuitable targets. Serialize calls on a capture.
// Calls are synchronous and require a responsive target and loader.
// A failed stop retains the handle exclusively for another stop attempt.
// Stop may need a pending exception continuation or a thread converted
// into a fiber mid-call to resume on the original stack before retrying.
// A successful stop releases it. A poll interrupted by a suspended writer
// returns IO_ERROR. Retry after resuming the writer to collect that epoch.
//
// Poll rotates the counter bank and returns one dense window by ordinal.
// TotalEvents, RingDrops, EventsDrained and durations are cumulative through
// the last poll. Dense counts clamp at UINT32_MAX. SaturatedFunctions
// counts such overflows while TotalEvents retains the full 64-bit sum.
// RegistrationDrops counts entries lost to a thread registration failure
// before joining any epoch. This cumulative diagnostic is sampled at poll.
// The x64 agent requires AVX2. With CET shadow stacks only entry counts are
// available and prefixes requiring a synthetic return are skipped. Fibers
// receive counts only. TscFrequency reports the duration clock frequency
// in Hz (TSC calibrated against QPC on x64, virtual counter on ARM64).
// First-chance exceptions cancel outstanding timing samples on that thread.
//

typedef struct _PH_WIN_HOOK_FUNCTION {
    uint64_t EntryVa;
    uint32_t ByteSize;
    uint32_t Ordinal;
} PH_WIN_HOOK_FUNCTION, *PPH_WIN_HOOK_FUNCTION;
typedef const PH_WIN_HOOK_FUNCTION *PCPH_WIN_HOOK_FUNCTION;

typedef struct _PH_WIN_HOOK_STATUS {
    uint32_t CounterMode;
    uint32_t Granularity;
    uint32_t CandidateFunctions;
    uint32_t HookedFunctions;
    uint32_t HotpatchedFunctions;
    uint32_t SkippedCounts[8];
    uint32_t ActiveThreadsRings;
    uint64_t TotalEvents;
    uint64_t RingDrops;
    uint64_t LastDrainDurationNs;
    uint64_t EventsDrained;
    uint64_t QpcFrequency;
    uint64_t TscFrequency;
    uint32_t SaturatedFunctions;
    uint64_t RegistrationDrops;
} PH_WIN_HOOK_STATUS, *PPH_WIN_HOOK_STATUS;
typedef const PH_WIN_HOOK_STATUS *PCPH_WIN_HOOK_STATUS;

typedef struct _PH_WIN_FUNCTION_DURATION {
    uint64_t CallCount;
    uint64_t TotalNs;
    uint64_t MaxNs;
} PH_WIN_FUNCTION_DURATION, *PPH_WIN_FUNCTION_DURATION;
typedef const PH_WIN_FUNCTION_DURATION *PCPH_WIN_FUNCTION_DURATION;

typedef struct _PH_WIN_HOOK_CAPTURE PH_WIN_HOOK_CAPTURE;
typedef PH_WIN_HOOK_CAPTURE *PPH_WIN_HOOK_CAPTURE;
typedef const PH_WIN_HOOK_CAPTURE *PCPH_WIN_HOOK_CAPTURE;

PH_TELEMETRY_API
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
    );

PH_TELEMETRY_API
int32_t
PhTelemetrySetWinLiveHookConfig(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture,
    _In_ uint32_t CounterMode,
    _In_ uint32_t Granularity
    );

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryPollWinLiveHookCapture(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture,
    _Out_ PPH_WIN_HOOK_STATUS Status,
    _Out_writes_(Count) uint32_t *Counts,
    _In_ uint32_t Count
    );

PH_TELEMETRY_API
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryReadWinLiveHookDurations(
    _In_ PPH_WIN_HOOK_CAPTURE Capture,
    _Out_writes_(Count) PPH_WIN_FUNCTION_DURATION Durations,
    _In_ uint32_t Count
    );

PH_TELEMETRY_API
int32_t
PhTelemetryStopWinLiveHookCapture(
    _Inout_ PPH_WIN_HOOK_CAPTURE Capture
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

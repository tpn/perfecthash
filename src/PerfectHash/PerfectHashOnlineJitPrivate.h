/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashOnlineJitPrivate.h

Abstract:

    The objects behind the opaque handles of PerfectHashOnlineJit.h. Tests
    include this to stand in for a context's Online interface.

--*/

#pragma once

struct PH_ONLINE_JIT_CONTEXT {
    PICLASSFACTORY ClassFactory;
    PPERFECT_HASH_ONLINE Online;
    uint32_t MaxConcurrency;
    uint32_t HasDeterministicRngSeed;
    uint64_t DeterministicRngSeed;
    uint32_t MaxSolveAttempts;
    uint32_t SeedCount;
    ULONG Seeds[8];
    ULONG CuDeviceOrdinal;
    ULONG CuConcurrency;
    ULONG CudaMaxSolveAttempts;
    ULONG Reserved;
};

struct _PH_PILOT_MPHF_TABLE;

//
// The mapping base accepts the legacy scratch contract (48 qwords on
// x64, NULL on ARM64). For one key the base entry never reads or writes
// scratch and accepts NULL on both architectures. D32 adds a second
// aligned entry for callers that supply all three blocks.
//
// Keep the routing mode in the original prefetch byte so a legacy
// recompile replaces it along with the code. FALSE and TRUE retain
// their original meanings. SHORT identifies the one-vector lead of
// ordinary SVE2 prefetch.
//

#define PH_PILOT_PREFETCH_D32 2u
#define PH_PILOT_PREFETCH_SHORT 3u
#define PH_PILOT_D32_ENTRY_OFFSET 16u
#define PH_PILOT_BATCH_SCRATCH_QWORDS (3u * 16u * 3u)

//
// x64 32-bit Pilot mappings may end with one by-value entry. A legacy
// mapping ends in a batch RET (0xc3). The new entry ends in at least
// one INT3 padding byte. Keep the tag with the code so recompilation
// by an older library cannot leave a stale pointer in the wrapper.
//

#define PH_PILOT_SCALAR32_SIZE 256u
#define PH_PILOT_SCALAR32_TAG 0xccu

typedef
int32_t
(*PH_PILOT_SCALAR32_FUNCTION)(
    _In_ const PH_ONLINE_JIT_TABLE *Table,
    _In_ uint32_t Key,
    _Out_ uint32_t *Index
    );

typedef
VOID
(*PH_PILOT_BATCH_FUNCTION)(
    _In_ const void *Keys,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_ size_t Count,
    _Out_opt_ uint64_t *Scratch
    );

typedef
VOID
(*PH_PILOT_D32_FUNCTION)(
    _In_ const void *Keys,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_ size_t Count,
    _Out_writes_opt_(PH_PILOT_BATCH_SCRATCH_QWORDS) uint64_t *Scratch
    );

struct PH_ONLINE_JIT_TABLE {
    PPERFECT_HASH_TABLE Table;
    struct _PH_PILOT_MPHF_TABLE *PilotTable;
    uint32_t CompiledVectorWidth;
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction;
    BOOLEAN UsePrefetchBatch;
    BYTE PilotHasPrefetch;
    BYTE Reserved[2];
    volatile LONG PilotCompileLock;
    PH_PILOT_BATCH_FUNCTION PilotBatch;
    SIZE_T PilotCodeSize;
    PH_DOWNSIZE_PLAN128 Plan128;
    PH_KEY128 *Ordered128;
    struct _RTL *ProjectionRtl;
    uint64_t Count128;
};

#ifdef _PERFECT_HASH_INTERNAL_BUILD
#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
PVOID
PhAllocateChm01TableData(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ SIZE_T Size,
    _Out_ PBOOLEAN LargePages
    );
#endif

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
_Success_(return == 0)
HRESULT
PhCreateOnlineJitTable(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) const VOID *Keys,
    _In_ ULONG KeySizeInBytes,
    _In_ uint64_t NumberOfKeys,
    _In_opt_ PCPH_ONLINE_JIT_CREATE_FLAGS Flags,
    _Outptr_ PH_ONLINE_JIT_TABLE **TablePointer
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
VOID
PhRunPilotBatch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_ const void *Keys,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_ size_t Count
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
_Success_(return == 0)
int32_t
PhIndex64BatchInternal(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_reads_opt_(NumberOfKeys) const uint64_t *Keys,
    _In_ size_t NumberOfKeys,
    _Out_writes_opt_(NumberOfKeys) uint32_t *Indexes
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
HRESULT
PhOnlineJitCheckProjectedSize(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ ULONG NumberOfKeys,
    _In_ PCPH_ONLINE_JIT_CREATE_FLAGS Flags
    );

//
// Keep the original ELF symbol, but validate new create flags locally.
//

#if defined(__ELF__) && defined(_PERFECT_HASH_INTERNAL_BUILD)
__attribute__((visibility("protected")))
#endif
HRESULT
PhValidateOnlineJitCreate(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_ PCPH_ONLINE_JIT_CREATE_FLAGS Flags,
    _Out_ PPERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    );

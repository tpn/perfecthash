/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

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
    uint32_t InitialResizes;
    uint32_t SeedCount;
    ULONG Seeds[8];
    ULONG CuDeviceOrdinal;
    ULONG CuConcurrency;
    ULONG AttemptsBeforeTableResize;
    ULONG Reserved;
};

struct _PH_PILOT_MPHF_TABLE;

#define PH_PILOT_BATCH_SCRATCH_QWORDS (3u * 16u * 3u)

typedef
VOID
(*PH_PILOT_BATCH_FUNCTION)(
    _In_ const void *Keys,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_ size_t Count,
    _Out_writes_(PH_PILOT_BATCH_SCRATCH_QWORDS) uint64_t *Scratch
    );

struct PH_ONLINE_JIT_TABLE {
    PPERFECT_HASH_TABLE Table;
    struct _PH_PILOT_MPHF_TABLE *PilotTable;
    uint32_t CompiledVectorWidth;
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction;
    BOOLEAN UsePrefetchBatch;
    BOOLEAN PilotHasPrefetch;
    BYTE Reserved[2];
    volatile LONG PilotCompileLock;
    PH_PILOT_BATCH_FUNCTION PilotBatch;
    SIZE_T PilotCodeSize;
    PH_DOWNSIZE_PLAN128 Plan128;
    PH_KEY128 *Ordered128;
    struct _RTL *ProjectionRtl;
    uint64_t Count128;
};

HRESULT
PhValidateOnlineJitCreate(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ PH_ONLINE_JIT_HASH_FUNCTION HashFunction,
    _In_ uint32_t Flags,
    _Out_ PPERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    );

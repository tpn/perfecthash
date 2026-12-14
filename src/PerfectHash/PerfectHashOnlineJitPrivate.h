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

struct PH_ONLINE_JIT_TABLE {
    PPERFECT_HASH_TABLE Table;
    struct _PH_PILOT_MPHF_TABLE *PilotTable;
    uint32_t CompiledVectorWidth;
    PH_ONLINE_JIT_HASH_FUNCTION HashFunction;
    BOOLEAN UsePrefetchBatch;
    BYTE Reserved[7];
};

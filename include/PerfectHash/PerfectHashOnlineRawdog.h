/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashOnlineRawdog.h

Abstract:

    This header exposes a minimal public API for runtime creation of
    32-bit perfect hash tables via online mode and RawDog JIT.

    Lookups on a stable table may run concurrently. Finish all lookups
    before compiling or releasing that table, since recompilation can
    replace its executable code.

--*/

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if (defined(_WIN32) || defined(_WIN64)) && !defined(PH_COMPAT)
#if defined(PERFECT_HASH_ONLINE_RAWDOG_BUILD)
#define PH_ONLINE_RAWDOG_API __declspec(dllexport)
#elif defined(PERFECT_HASH_ONLINE_RAWDOG_STATIC)
#define PH_ONLINE_RAWDOG_API
#else
#define PH_ONLINE_RAWDOG_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define PH_ONLINE_RAWDOG_API __attribute__((visibility("default")))
#else
#define PH_ONLINE_RAWDOG_API
#endif

typedef struct PH_ONLINE_RAWDOG_CONTEXT PH_ONLINE_RAWDOG_CONTEXT;
typedef struct PH_ONLINE_RAWDOG_TABLE PH_ONLINE_RAWDOG_TABLE;

typedef enum PH_ONLINE_RAWDOG_HASH_FUNCTION {
    PhOnlineRawdogHashMultiplyShiftR = 0,
    PhOnlineRawdogHashMultiplyShiftRX = 1,
    PhOnlineRawdogHashMulshrolate2RX = 2,
    PhOnlineRawdogHashMulshrolate4RX = 3,
    PhOnlineRawdogHashXorShiftMultiplyRX = 4,
    PhOnlineRawdogHashMultiplyXorShiftMultiplyRX = 5,
} PH_ONLINE_RAWDOG_HASH_FUNCTION;

typedef enum PH_ONLINE_RAWDOG_JIT_MAX_ISA {
    PhOnlineRawdogJitMaxIsaAuto = 0,
    PhOnlineRawdogJitMaxIsaAvx,
    PhOnlineRawdogJitMaxIsaAvx2,
    PhOnlineRawdogJitMaxIsaAvx512,
    PhOnlineRawdogJitMaxIsaNeon,
    PhOnlineRawdogJitMaxIsaSve,
    PhOnlineRawdogJitMaxIsaSve2,
} PH_ONLINE_RAWDOG_JIT_MAX_ISA;

#define PH_ONLINE_RAWDOG_CREATE_FLAG_SORT_KEYS          (1u << 0)
#define PH_ONLINE_RAWDOG_CREATE_FLAG_PRESERVE_KEY_ORDER (1u << 1)
#define PH_ONLINE_RAWDOG_CREATE_FLAG_KEYS_ARE_SORTED    (1u << 2)
#define PH_ONLINE_RAWDOG_CREATE_FLAG_NO_ASSIGNED16      (1u << 3)
#define PH_ONLINE_RAWDOG_CREATE_FLAG_BIPARTITE          (1u << 4)
#define PH_ONLINE_RAWDOG_CREATE_FLAG_FASTRANGE          (1u << 5)
#define PH_ONLINE_RAWDOG_CREATE_FLAG_DISABLE_ODD_SEEDS  (1u << 6)

#define PH_ONLINE_RAWDOG_HASH_ABI_VERSION               2u

PH_ONLINE_RAWDOG_API
uint32_t
PhOnlineRawdogGetHashAbiVersion(
    void
    );

PH_ONLINE_RAWDOG_API
int32_t
PhOnlineRawdogOpen(
    PH_ONLINE_RAWDOG_CONTEXT **ContextPointer
    );

PH_ONLINE_RAWDOG_API
void
PhOnlineRawdogClose(
    PH_ONLINE_RAWDOG_CONTEXT *Context
    );

PH_ONLINE_RAWDOG_API
int32_t
PhOnlineRawdogCreateTable32(
    PH_ONLINE_RAWDOG_CONTEXT *Context,
    PH_ONLINE_RAWDOG_HASH_FUNCTION HashFunction,
    const uint32_t *Keys,
    uint64_t NumberOfKeys,
    PH_ONLINE_RAWDOG_TABLE **TablePointer
    );

PH_ONLINE_RAWDOG_API
int32_t
PhOnlineRawdogCreateTable32Ex(
    PH_ONLINE_RAWDOG_CONTEXT *Context,
    PH_ONLINE_RAWDOG_HASH_FUNCTION HashFunction,
    const uint32_t *Keys,
    uint64_t NumberOfKeys,
    uint32_t Flags,
    PH_ONLINE_RAWDOG_TABLE **TablePointer
    );

PH_ONLINE_RAWDOG_API
int32_t
PhOnlineRawdogCompileTable(
    PH_ONLINE_RAWDOG_CONTEXT *Context,
    PH_ONLINE_RAWDOG_TABLE *Table,
    uint32_t VectorWidth,
    PH_ONLINE_RAWDOG_JIT_MAX_ISA JitMaxIsa
    );

PH_ONLINE_RAWDOG_API
int32_t
PhOnlineRawdogIndex32(
    PH_ONLINE_RAWDOG_TABLE *Table,
    uint32_t Key,
    uint32_t *Index
    );

PH_ONLINE_RAWDOG_API
int32_t
PhOnlineRawdogIndex32Batch(
    PH_ONLINE_RAWDOG_TABLE *Table,
    const uint32_t *Keys,
    size_t NumberOfKeys,
    uint32_t *Indexes
    );

PH_ONLINE_RAWDOG_API
void
PhOnlineRawdogReleaseTable(
    PH_ONLINE_RAWDOG_TABLE *Table
    );

#ifdef __cplusplus
}
#endif

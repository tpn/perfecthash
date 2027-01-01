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

#if defined(__cplusplus) && !defined(__CUDACC_RTC__)
#include <string.h>
#endif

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

#define PH_ONLINE_RAWDOG_HASH_ABI_VERSION 3u

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// Create flags for PhOnlineRawdogCreateTable32Ex. Set at most one of
// SortKeys, PreserveKeyOrder and KeysAreSorted.
//

typedef union _PH_ONLINE_RAWDOG_CREATE_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bit 0. Sort a private copy of the keys. Index(Key) returns the
        // ascending rank. This is the default when no order flag is set.
        //

        uint32_t SortKeys:1;

        //
        // Bit 1. Preserve the input order. Index(Key) returns the zero-based
        // position of the key in the input array.
        //

        uint32_t PreserveKeyOrder:1;

        //
        // Bit 2. The caller guarantees strictly ascending keys, so skip
        // the internal sort.
        //

        uint32_t KeysAreSorted:1;

        //
        // Bit 3. Force 32-bit assigned elements even when 16 bits suffice.
        //

        uint32_t NoAssigned16:1;

        //
        // Bit 4. Split the vertex space into two disjoint banks so key zero
        // can have distinct endpoints.
        //

        uint32_t Bipartite:1;

        //
        // Bit 5. Use Lemire FastRange32 for banks whose sizes need not be
        // powers of two. This implies Bipartite.
        //

        uint32_t FastRange:1;

        //
        // Bit 6. Disable the default normalization of multipliers to odd
        // values and of shift and rotate counts in the random seeds.
        //

        uint32_t DisableOddSeeds:1;

        //
        // Bits 7 through 31 are unused and must be zero.
        //

        uint32_t Unused:25;
    };
} PH_ONLINE_RAWDOG_CREATE_FLAGS, *PPH_ONLINE_RAWDOG_CREATE_FLAGS;
typedef const PH_ONLINE_RAWDOG_CREATE_FLAGS *PCPH_ONLINE_RAWDOG_CREATE_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_ONLINE_RAWDOG_CREATE_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_RAWDOG_CREATE_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_ONLINE_RAWDOG_CREATE_FLAGS) == sizeof(uint32_t),
    "PH_ONLINE_RAWDOG_CREATE_FLAGS size mismatch."
);
#endif

static inline
int
IsValidPhOnlineRawdogCreateFlags(
    PCPH_ONLINE_RAWDOG_CREATE_FLAGS Flags
    )
{
#ifdef __cplusplus
    PH_ONLINE_RAWDOG_CREATE_FLAGS Copy;
#endif

    if (Flags == NULL) {
        return 0;
    }

#ifdef __cplusplus
    //
    // Make the bit fields active even if the caller initialized an
    // integer member of the union.
    //

    Copy.SortKeys = 0;
    memcpy(&Copy, Flags, sizeof(Copy));
    Flags = &Copy;
#endif

    return Flags->Unused == 0 &&
           (Flags->SortKeys + Flags->PreserveKeyOrder +
            Flags->KeysAreSorted) <= 1;
}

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

//
// NULL selects the default flags. Nonzero unused bits or conflicting
// order flags return E_INVALIDARG.
//

PH_ONLINE_RAWDOG_API
int32_t
PhOnlineRawdogCreateTable32Ex(
    PH_ONLINE_RAWDOG_CONTEXT *Context,
    PH_ONLINE_RAWDOG_HASH_FUNCTION HashFunction,
    const uint32_t *Keys,
    uint64_t NumberOfKeys,
    PCPH_ONLINE_RAWDOG_CREATE_FLAGS Flags,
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

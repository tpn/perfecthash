/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhString.h

Abstract:

    Immutable exact string and prefix indexes over unpadded byte spans.

--*/

#pragma once

#include <stddef.h>
#include <stdint.h>
#if defined(_MSC_VER)
#include <sal.h>
#elif !defined(_In_)
#include <PerfectHash/no_sal2.h>
#endif

#if defined(__cplusplus) && !defined(__CUDACC_RTC__)
#include <string.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct _PH_STRING_TABLE PH_STRING_TABLE, *PPH_STRING_TABLE;
typedef const PH_STRING_TABLE *PCPH_STRING_TABLE;

typedef struct _PH_STRING_VIEW {
    const char *Data;
    size_t Length;
} PH_STRING_VIEW, *PPH_STRING_VIEW;
typedef const PH_STRING_VIEW *PCPH_STRING_VIEW;

#define PH_STRING_MISS UINT32_MAX

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4201 4214)
#endif

//
// Creation options for PhStringCreateEx.
//

typedef union _PH_STRING_CREATE_FLAGS {
    uint32_t AsULong;
    int32_t AsLong;

#if defined(__GNUC__) || defined(__clang__)
    __extension__
#endif
    struct {

        //
        // Bit 0. Project 16-byte windows with AES for keys of at least
        // 16 bytes. Fold intermediate blocks on sample collisions.
        // Shorter keys retain the default byte selection.
        //

        uint32_t Aes:1;

        //
        // Bits 1 through 31 are unused and must be zero.
        //

        uint32_t Unused:31;
    };
} PH_STRING_CREATE_FLAGS, *PPH_STRING_CREATE_FLAGS;
typedef const PH_STRING_CREATE_FLAGS *PCPH_STRING_CREATE_FLAGS;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#if defined(__cplusplus)
static_assert(
    sizeof(PH_STRING_CREATE_FLAGS) == sizeof(uint32_t),
    "PH_STRING_CREATE_FLAGS size mismatch."
);
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(
    sizeof(PH_STRING_CREATE_FLAGS) == sizeof(uint32_t),
    "PH_STRING_CREATE_FLAGS size mismatch."
);
#endif

static inline
int
IsValidPhStringCreateFlags(
    _In_ PCPH_STRING_CREATE_FLAGS Flags
    )
{
#ifdef __cplusplus
    PH_STRING_CREATE_FLAGS Copy;
#endif

    if (Flags == NULL) {
        return 0;
    }

#ifdef __cplusplus
    //
    // Activate the bit fields before copying the representation. The
    // caller may have initialized either integer member instead.
    //

    Copy.Aes = 0;
    memcpy(&Copy, Flags, sizeof(Copy));
    Flags = &Copy;
#endif

    return Flags->Unused == 0;
}

//
// Copies all keys. Empty keys and embedded zeros are valid. A null Data
// requires zero Length. Returns NULL for duplicates, invalid arguments,
// unsupported sizes, allocation failure or a solver error.
//

_Must_inspect_result_
_Ret_maybenull_
PPH_STRING_TABLE
PhStringCreate(
    _In_reads_opt_(Count) PCPH_STRING_VIEW Keys,
    _In_ size_t Count
    );

//
// Pass NULL or zero-initialized flags for the same defaults as
// PhStringCreate. Nonzero unused bits cause the call to return NULL.
//

_Must_inspect_result_
_Ret_maybenull_
PPH_STRING_TABLE
PhStringCreateEx(
    _In_reads_opt_(Count) PCPH_STRING_VIEW Keys,
    _In_ size_t Count,
    _In_opt_ PCPH_STRING_CREATE_FLAGS Flags
    );

void
PhStringDestroy(
    _In_opt_ PPH_STRING_TABLE Table
    );

//
// Concurrent queries return the zero-based input ID or PH_STRING_MISS.
// A null table returns a miss. Finish queries before destruction.
//

uint32_t
PhStringFind(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_ PH_STRING_VIEW Query
    );

uint32_t
PhPrefixLongest(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_ PH_STRING_VIEW Query
    );

uint32_t
PhPrefixShortest(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_ PH_STRING_VIEW Query
    );

//
// Batch queries produce the same IDs in input order. No allocations.
// Results must be disjoint from the queries and their data. A null
// Queries array gives Count misses. A null Results array is a no-op.
//

void
PhStringFindBatch(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_reads_opt_(Count) PCPH_STRING_VIEW Queries,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Results
    );

void
PhPrefixLongestBatch(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_reads_opt_(Count) PCPH_STRING_VIEW Queries,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Results
    );

void
PhPrefixShortestBatch(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_reads_opt_(Count) PCPH_STRING_VIEW Queries,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Results
    );

#ifdef __cplusplus
}
#endif

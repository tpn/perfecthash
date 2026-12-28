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
#define PH_STRING_CREATE_FLAG_AES 0x1u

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
// Flags may be zero or PH_STRING_CREATE_FLAG_AES. The latter projects
// 16-byte windows for keys of at least 16 bytes, folding intermediate
// blocks on sample collisions. Short keys retain the original selection.
// Unknown flags return NULL.
//

_Must_inspect_result_
_Ret_maybenull_
PPH_STRING_TABLE
PhStringCreateEx(
    _In_reads_opt_(Count) PCPH_STRING_VIEW Keys,
    _In_ size_t Count,
    _In_ uint32_t Flags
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

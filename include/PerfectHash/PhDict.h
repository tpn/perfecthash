/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhDict.h

Abstract:

    Immutable, relocatable CompactPilot dictionaries. Open checks the
    header and any version 3 exception index. Keep borrowed bytes and
    file contents stable until close.
    The header checksum does not authenticate or validate the payload.

--*/

#pragma once

#include <PerfectHash/PerfectHashOnlineJit.h>
#if defined(_MSC_VER)
#include <sal.h>
#elif !defined(_In_)
#include <PerfectHash/no_sal2.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct _PH_DICT PH_DICT, *PPH_DICT;
typedef const PH_DICT *PCPH_DICT;

#define PH_DICT_SUCCESS             0
#define PH_DICT_INVALID_ARGUMENT   -1
#define PH_DICT_INVALID_IMAGE      -2
#define PH_DICT_NO_MEMORY          -3
#define PH_DICT_IO_ERROR           -4
#define PH_DICT_BUILD_FAILED       -5
#define PH_DICT_JIT_UNAVAILABLE    -6
#define PH_DICT_MISS               UINT32_MAX

#define PH_DICT_LAYOUT_SPLIT          1u
#define PH_DICT_LAYOUT_PACKED         2u
#define PH_DICT_LAYOUT_COMPACT12      3u
#define PH_DICT_LAYOUT_QUOTIENT_TAG8  4u

//
// Version 3. One byte of each reversible key delta doubles as a tag.
// The remaining bytes share a record with the narrow unsigned row.
// A sparse set of large deltas may use a separate full-key table.
// Split views require PH_DICT_LAYOUT_SPLIT.
//
// Inspired by Ashton Six, "A Hash Table for Data-Intensive Work"
// (IkeaHT, Consurgent, December 2026), drawing on Cleary (1984),
// Ross (2004, selection vectors) and Zukowski et al. (2006, PFOR).
// https://consurgent.net/blog/2026-12-31-a-hash-table-for-data-intensive-work/
//

#define PH_DICT_LAYOUT_BYTEPACKED     5u

//
// Build copies nonempty distinct keys and optional rows. NULL Rows
// selects input ordinals. Reserve PH_DICT_MISS for misses. Compact12
// uses the natural eight-byte packed entry for 32-bit keys. All build
// and open routines return zero on success and clear the output handle
// on failure. Close releases the handle and its owned bytes or mapping.
//

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictBuild32(
    _In_reads_(Count) const uint32_t *Keys,
    _In_reads_opt_(Count) const uint32_t *Rows,
    _In_ size_t Count,
    _In_ uint32_t Layout,
    _Outptr_result_nullonfailure_ PPH_DICT *DictPointer
    );

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictBuild64(
    _In_reads_(Count) const uint64_t *Keys,
    _In_reads_opt_(Count) const uint32_t *Rows,
    _In_ size_t Count,
    _In_ uint32_t Layout,
    _Outptr_result_nullonfailure_ PPH_DICT *DictPointer
    );

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictOpenBuffer(
    _In_reads_bytes_(Size) const void *Bytes,
    _In_ size_t Size,
    _Outptr_result_nullonfailure_ PPH_DICT *DictPointer
    );

//
// Paths are UTF-8 on Windows. Write publishes by replacement. On POSIX
// the new file is owner-only, even when replacing a shared file. Never
// truncate or modify a mapped file in place, even in another process.
//

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictOpenFile(
    _In_z_ const char *Path,
    _Outptr_result_nullonfailure_ PPH_DICT *DictPointer
    );

//
// Use a trusted directory and keep the path stable during publication.
// On POSIX an existing destination must be a regular file. Symlinks
// and other non-regular files cause PH_DICT_IO_ERROR.
//

int32_t
PhDictWriteFile(
    _In_ PCPH_DICT Dict,
    _In_z_ const char *Path
    );

const void *
PhDictBytes(
    _In_ PCPH_DICT Dict,
    _Out_opt_ size_t *Size
    );

void
PhDictClose(
    _In_opt_ PPH_DICT Dict
    );

//
// Optional. Request a D32 RawDog batch probe without solving again.
// Copies only the pilot and remap data. Failure leaves portable queries
// available. Finish concurrent lookups before compiling or closing.
//

int32_t
PhDictCompile(
    _Inout_ PPH_DICT Dict
    );

//
// Scalar queries return PH_DICT_MISS on width mismatch. Batches return
// PH_DICT_INVALID_ARGUMENT for mismatched widths. Keys and Rows must
// not overlap in any layout. Both may be NULL for zero queries.
//

uint32_t
PhDictFind32(
    _In_ PCPH_DICT Dict,
    _In_ uint32_t Key
    );

uint32_t
PhDictFind64(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key
    );

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictFindBatch32(
    _In_ PCPH_DICT Dict,
    _In_reads_opt_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Rows
    );

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictFindBatch64(
    _In_ PCPH_DICT Dict,
    _In_reads_opt_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Rows
    );

//
// Borrow naturally aligned split sections. Pass device-accessible
// addresses to perfecthash::cuda::device_view. Only use trusted payloads
// on the device. The returned pointers expire with the dictionary.
//

typedef struct _PH_DICT_SPLIT_VIEW {
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor;
    const void *Table;
    const void *Keys;
    const uint32_t *Rows;
} PH_DICT_SPLIT_VIEW, *PPH_DICT_SPLIT_VIEW;

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictGetSplitView(
    _In_ PCPH_DICT Dict,
    _Out_ PPH_DICT_SPLIT_VIEW View
    );

#ifdef __cplusplus
}
#endif

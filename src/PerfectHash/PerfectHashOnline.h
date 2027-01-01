/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashOnline.h

Abstract:

    This is the private header file for the PERFECT_HASH_ONLINE component of
    the perfect hash table library.

--*/

#pragma once

#include "stdafx.h"
#include <stdint.h>

//
// The input belongs to the caller. Reverse assignment writes labels
// directly into the table's zero-initialized values array.
//

typedef struct _PH_CHM_OUTPUTS32 {
    const uint32_t *Values;
    uint32_t *Labels;
} PH_CHM_OUTPUTS32, *PPH_CHM_OUTPUTS32;

#if defined(__ELF__) || defined(__APPLE__)
__attribute__((visibility("hidden")))
#endif
PPH_CHM_OUTPUTS32
PhPrepareChmOutputs32(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG NumberOfVertices
    );

DEFINE_UNUSED_STATE(PERFECT_HASH_ONLINE);
DEFINE_UNUSED_FLAGS(PERFECT_HASH_ONLINE);

typedef struct _Struct_size_bytes_(SizeOfStruct) _PERFECT_HASH_ONLINE {

    COMMON_COMPONENT_HEADER(PERFECT_HASH_ONLINE);

    //
    // Backing interface.
    //

    PERFECT_HASH_ONLINE_VTBL Interface;

} PERFECT_HASH_ONLINE;
typedef PERFECT_HASH_ONLINE *PPERFECT_HASH_ONLINE;

typedef
_Must_inspect_result_
HRESULT
(NTAPI PERFECT_HASH_ONLINE_INITIALIZE)(
    _In_ PPERFECT_HASH_ONLINE Online
    );
typedef PERFECT_HASH_ONLINE_INITIALIZE *PPERFECT_HASH_ONLINE_INITIALIZE;

typedef
VOID
(NTAPI PERFECT_HASH_ONLINE_RUNDOWN)(
    _In_ _Post_invalid_ PPERFECT_HASH_ONLINE Online
    );
typedef PERFECT_HASH_ONLINE_RUNDOWN *PPERFECT_HASH_ONLINE_RUNDOWN;

#ifndef __INTELLISENSE__
extern PERFECT_HASH_ONLINE_INITIALIZE PerfectHashOnlineInitialize;
extern PERFECT_HASH_ONLINE_RUNDOWN PerfectHashOnlineRundown;
extern PERFECT_HASH_ONLINE_CREATE_TABLE_FROM_KEYS
    PerfectHashOnlineCreateTableFromKeys;
extern PERFECT_HASH_ONLINE_COMPILE_TABLE PerfectHashOnlineCompileTable;

#if defined(__ELF__) || defined(__APPLE__)
__attribute__((visibility("hidden")))
#endif
HRESULT
PhProjectOnlineJitKeysSubset(
    _In_ PPERFECT_HASH_KEYS Keys,
    _Inout_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS Base
    );

_Success_(return >= 0)
HRESULT
PerfectHashOnlineCreateTableFromKeysWithConcurrency(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ PERFECT_HASH_ALGORITHM_ID AlgorithmId,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId,
    _In_ ULONG KeySizeInBytes,
    _In_ ULONGLONG NumberOfKeys,
    _In_reads_bytes_(NumberOfKeys * KeySizeInBytes) PVOID KeysArray,
    _In_opt_ PPERFECT_HASH_KEYS_LOAD_FLAGS KeysLoadFlagsPointer,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlagsPointer,
    _In_opt_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters,
    _In_ ULONG RequestedMaximumConcurrency,
    _COM_Outptr_ PPERFECT_HASH_TABLE *TablePointer
    );
#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashTelemetryJson.h

Abstract:

    Per-invocation state for optional table creation telemetry.

--*/

#pragma once

#include "stdafx.h"

typedef struct _PERFECT_HASH_TELEMETRY_JSON {
    ULONGLONG CommittedBytes;
#ifdef PH_WINDOWS
    PWSTR Path;
    HANDLE File;
    BYTE Padding[4];
#else
    PSTR Path;
    INT File;
#endif
    BOOLEAN Stdout;
    BOOLEAN Opened;
    BOOLEAN Created;
    BOOLEAN Committed;
} PERFECT_HASH_TELEMETRY_JSON;
typedef PERFECT_HASH_TELEMETRY_JSON *PPERFECT_HASH_TELEMETRY_JSON;

HRESULT
OpenTelemetryJson(
    _Out_ PPERFECT_HASH_TELEMETRY_JSON Output,
    _In_opt_ PCUNICODE_STRING Path,
    _In_ PCUNICODE_STRING KeysPath,
    _In_opt_ PCWSTR KeysSubsetPathW,
    _In_opt_ PCUNICODE_STRING BulkDirectoryPath,
    _In_ BOOLEAN TextKeys
    );

HRESULT
VerifyTelemetryJsonNotInput(
    _In_ PPERFECT_HASH_TELEMETRY_JSON Output,
    _In_ PCUNICODE_STRING KeysPath
    );

HRESULT
WriteTelemetryJson(
    _Inout_ PPERFECT_HASH_TELEMETRY_JSON Output,
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PCUNICODE_STRING KeysPath,
    _In_opt_ PCUNICODE_STRING Remark,
    _In_ PCPERFECT_HASH_TABLE_CREATE_RESULTS Results,
    _In_ BOOLEAN BulkCreate
    );

HRESULT
CloseTelemetryJson(
    _Inout_ PPERFECT_HASH_TELEMETRY_JSON Output,
    _In_ BOOLEAN Aborted
    );

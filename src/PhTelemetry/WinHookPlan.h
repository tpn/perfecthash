/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookPlan.h

Abstract:

    Private live-patch validation and unwind offset translation.

--*/

#pragma once

#include <PerfectHash/PhTelemetry.h>

//
// Four initial bytes and a final 15-byte instruction are the longest
// possible stolen prefix. Only instruction ends have nonzero translations.
// Offsets are relative to the start of the original and relocated bodies.
//

typedef struct _PH_WIN_RELOCATION {
    uint32_t ShadowStackEnabled;
    uint8_t EndOffset[20];
} PH_WIN_RELOCATION, *PPH_WIN_RELOCATION;
typedef const PH_WIN_RELOCATION *PCPH_WIN_RELOCATION;

#if defined(PH_WIN_HOOK_AGENT)
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhWinPlanX64PrologueHook(
    _In_reads_bytes_(AvailableBytes) const uint8_t *Code,
    _In_ size_t AvailableBytes,
    _In_ size_t PrePadBytes,
    _In_reads_bytes_opt_(PrePadBytes) const uint8_t *PrePad,
    _In_ uint64_t TargetVa,
    _In_ uint64_t TrampolineBodyVa,
    _Out_ PPH_X64_PROLOGUE_PLAN Plan,
    _Inout_ PPH_WIN_RELOCATION Info
    );

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhWinPlanArm64PrologueHook(
    _In_reads_bytes_(AvailableBytes) const uint8_t *Code,
    _In_ size_t AvailableBytes,
    _In_ uint64_t TargetVa,
    _In_ uint64_t TrampolineSlotVa,
    _In_ uint64_t TrampolineBodyVa,
    _Out_ PPH_ARM64_PROLOGUE_PLAN Plan
    );
#endif

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookShared.h

Abstract:

    Controller and agent wire format. Each capture has one command writer
    and one worker. Only target-relative addresses cross the process boundary.

--*/

#pragma once

#include <windows.h>
#include <PerfectHash/PhTelemetry.h>

typedef const BYTE *PCBYTE;
typedef const void *PCVOID;

#define PH_WIN_PROCESS_ACCESS                                    \
    (PROCESS_QUERY_INFORMATION | PROCESS_CREATE_THREAD |         \
     PROCESS_VM_READ | PROCESS_VM_WRITE | PROCESS_VM_OPERATION | \
     SYNCHRONIZE)
#define PH_WIN_HOOK_VERSION 2u
#define PH_WIN_MAX_FUNCTIONS 1048576u
#define PH_WIN_MODE_MASK 0xff
#define PH_WIN_EXIT_BIT 0x100
#define PH_WIN_CONFIG(Mode, Granularity) ((LONG)((Mode) | ((Granularity) << 8)))
#define PH_WIN_MAPPING_SIZE(Count)                                      \
    (sizeof(PH_WIN_CONTROL) + (SIZE_T)(Count) *                         \
     (sizeof(PH_WIN_HOOK_FUNCTION) + sizeof(PH_WIN_FUNCTION_DURATION) + \
      2 * sizeof(ULONG)))

typedef enum _PH_WIN_COMMAND {
    PhWinPoll = 1,
    PhWinStop
} PH_WIN_COMMAND;

typedef struct _PH_WIN_CONTROL {
    ULONG Version;
    ULONG ControllerPid;
    ULONG TargetPid;
    ULONG Count;
    volatile LONG Config;
    volatile LONG Command;
    volatile LONG Result;
    ULONG ShadowStackEnabled;
    PH_WIN_HOOK_STATUS Status;

    //
    // Followed by Count functions, Count durations and two banks of
    // Count unsigned counters. Poll publishes RetiredBank after folding.
    //

    ULONG RetiredBank;
    ULONG Reserved;
} PH_WIN_CONTROL, *PPH_WIN_CONTROL;
typedef const PH_WIN_CONTROL *PCPH_WIN_CONTROL;

typedef struct _PH_WIN_HANDSHAKE {
    WCHAR Mapping[128];
    WCHAR Request[136];
    WCHAR Reply[136];
} PH_WIN_HANDSHAKE, *PPH_WIN_HANDSHAKE;
typedef const PH_WIN_HANDSHAKE *PCPH_WIN_HANDSHAKE;

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookAgent.h

Abstract:

    Private interfaces between the patcher, collector and reducer.

--*/

#pragma once

#include "WinHookShared.h"
#include <intrin.h>

#if defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__aarch64__)
#define PH_HOOK_ARM64 1
#if defined(_M_ARM64EC)
//
// The EC ABI supplies an x64 CONTEXT. Its floating-point area holds LR.
// Always request CONTEXT_FULL when reading or changing that register.
//
#define PH_CONTEXT_PC(Context) (((PARM64EC_NT_CONTEXT)(Context))->Pc)
#define PH_CONTEXT_SP(Context) (((PARM64EC_NT_CONTEXT)(Context))->Sp)
#define PH_CONTEXT_LR(Context) (((PARM64EC_NT_CONTEXT)(Context))->Lr)
#else
#define PH_CONTEXT_PC(Context) ((Context)->Pc)
#define PH_CONTEXT_SP(Context) ((Context)->Sp)
#define PH_CONTEXT_LR(Context) ((Context)->Lr)
#endif
#else
#define PH_HOOK_ARM64 0
#define PH_CONTEXT_PC(Context) ((Context)->Rip)
#define PH_CONTEXT_SP(Context) ((Context)->Rsp)
#endif

#define PH_STRIPES 64
#define PH_RING_SIZE 16384
#define PH_SHADOW_SIZE 256
#define PH_HISTOGRAM_BANKS 4

typedef struct _PH_SHADOW_FRAME {
#if PH_HOOK_ARM64
    ULONG64 CallerSp;
#else
    PULONG64 ReturnSlotPtr;
#endif
    ULONG64 OrigReturnAddr;
    ULONG64 EntryTsc;
    ULONG Ordinal;
} PH_SHADOW_FRAME, *PPH_SHADOW_FRAME;
typedef const PH_SHADOW_FRAME *PCPH_SHADOW_FRAME;

typedef struct _PH_WIN_THREAD {
    SLIST_ENTRY Link;
    HANDLE Handle;
    ULONG Stripe;
    BOOL Exclusive;
    volatile LONG Writing;
    volatile ULONG Depth;
    volatile ULONG InHook;
    volatile ULONG HasRing;
    ULONG64 Drops[2];
    PNT_TIB Tib;
    PVOID StackBase;
    PVOID InterruptedStack;
    PH_SHADOW_FRAME Frames[PH_SHADOW_SIZE];
    DECLSPEC_ALIGN(64) volatile ULONG Head;
    DECLSPEC_ALIGN(64) volatile ULONG Tail;
    DECLSPEC_ALIGN(64) ULONG Ring[PH_RING_SIZE];
} PH_WIN_THREAD, *PPH_WIN_THREAD;
typedef const PH_WIN_THREAD *PCPH_WIN_THREAD;

typedef struct _PH_WIN_TICKS {
    ULONG64 CallCount;
    ULONG64 TotalTsc;
    ULONG64 MaxTsc;
} PH_WIN_TICKS, *PPH_WIN_TICKS;
typedef const PH_WIN_TICKS *PCPH_WIN_TICKS;

typedef struct _PH_WIN_BANK {
    PULONG Counts;
    PULONG Stripes;
    PULONG Histogram;
    PULONG Reduced;
    PULONG Wraps;
    ULONG Pending;
    ULONG64 Drained;
    ULONG64 Drops;
    PPH_WIN_TICKS Ticks;
} PH_WIN_BANK, *PPH_WIN_BANK;
typedef const PH_WIN_BANK *PCPH_WIN_BANK;

extern HMODULE PhAgentModule;
extern volatile LONG PhHooksEnabled;

VOID
PhWinHookEntryThunk(
    VOID
    );

VOID
PhWinHookExitThunk(
    VOID
    );

BOOL
PhIsHookCode(
    _In_ ULONG64 Rip
    );

BOOL
PhHiddenContinuation(
    VOID
    );

BOOL
PhRestoreThreads(
    VOID
    );

LONG
PhInstallPatches(
    _Inout_ PPH_WIN_CONTROL Control
    );

BOOL
PhRemovePatches(
    VOID
    );

VOID
PhFreePatches(
    VOID
    );

VOID
PhMergeBatch(
    _Inout_ PPH_WIN_BANK Bank,
    _In_ ULONG Stride
    );

VOID
PhFoldCounters(
    _Inout_ PPH_WIN_BANK Bank,
    _In_ ULONG Count,
    _In_ ULONG Stride,
    _Inout_ PPH_WIN_HOOK_STATUS Status
    );

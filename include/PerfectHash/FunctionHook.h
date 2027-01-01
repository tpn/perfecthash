/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    FunctionHook.h

Abstract:

    Windows x64 function instrumentation and compiled counter callbacks.

--*/

#pragma once

#include <PerfectHash/PerfectHash.h>

#ifdef PH_WINDOWS

#ifdef __cplusplus
extern "C" {
#endif

//
// Entry and exit independently filter five-byte direct call sites.  ReturnRip
// is the zero-extended, module-relative address of the call instruction.
// Serialize changes outside of callbacks and the loader lock. Setting
// all pointers to NULL and both integers to zero disables dispatch. Clear also
// waits for outstanding callbacks of that kind before returning. Callbacks
// must return normally. Clear before releasing callback data or code.
//

typedef FUNCTION_ENTRY_CALLBACK FUNCTION_EXIT_CALLBACK;
typedef FUNCTION_EXIT_CALLBACK *PFUNCTION_EXIT_CALLBACK;
typedef SET_FUNCTION_ENTRY_CALLBACK SET_FUNCTION_EXIT_CALLBACK;
typedef GET_FUNCTION_ENTRY_CALLBACK GET_FUNCTION_EXIT_CALLBACK;
typedef CLEAR_FUNCTION_ENTRY_CALLBACK CLEAR_FUNCTION_EXIT_CALLBACK;
typedef IS_FUNCTION_ENTRY_CALLBACK_ENABLED IS_FUNCTION_EXIT_CALLBACK_ENABLED;
typedef SET_FUNCTION_EXIT_CALLBACK *PSET_FUNCTION_EXIT_CALLBACK;
typedef GET_FUNCTION_EXIT_CALLBACK *PGET_FUNCTION_EXIT_CALLBACK;
typedef CLEAR_FUNCTION_EXIT_CALLBACK *PCLEAR_FUNCTION_EXIT_CALLBACK;
typedef IS_FUNCTION_EXIT_CALLBACK_ENABLED *PIS_FUNCTION_EXIT_CALLBACK_ENABLED;

SET_FUNCTION_ENTRY_CALLBACK SetFunctionEntryCallback;
GET_FUNCTION_ENTRY_CALLBACK GetFunctionEntryCallback;
CLEAR_FUNCTION_ENTRY_CALLBACK ClearFunctionEntryCallback;
IS_FUNCTION_ENTRY_CALLBACK_ENABLED IsFunctionEntryCallbackEnabled;

SET_FUNCTION_EXIT_CALLBACK SetFunctionExitCallback;
GET_FUNCTION_EXIT_CALLBACK GetFunctionExitCallback;
CLEAR_FUNCTION_EXIT_CALLBACK ClearFunctionExitCallback;
IS_FUNCTION_EXIT_CALLBACK_ENABLED IsFunctionExitCallbackEnabled;

typedef _PENTER _PEXIT;
typedef _PEXIT *P_PEXIT;

_PENTER _penter;
_PENTER _penter_fast;
_PENTER _penter_gpr;
_PEXIT _pexit;
_PEXIT _pexit_fast;

//
// The default requires integer-only callbacks.  Enable legacy SSE saves
// before installing a callback that writes XMM0..5.  In either mode callbacks
// and their callees must preserve all upper lanes (including no vzeroupper).
// The explicit _penter_gpr entry always bypasses the SSE saves.
//
// To opt into GPR dispatch in the CLI, export FunctionHookGprCounters as
// an alias of InterlockedIncrement. This promises that every Increment*
// and InterlockedIncrement* callback uses integer registers only. Leave
// this alias out of custom DLLs that need the legacy SSE saves.
//

typedef
VOID
(NTAPI SET_FUNCTION_HOOK_SAVE_XMM)(
    _In_ BOOLEAN SaveXmm
    );
typedef SET_FUNCTION_HOOK_SAVE_XMM *PSET_FUNCTION_HOOK_SAVE_XMM;

SET_FUNCTION_HOOK_SAVE_XMM SetFunctionHookSaveXmm;

typedef enum _FUNCTION_HOOK_MODE {
    FunctionHookPerfectHash,
    FunctionHookBsearch,
    FunctionHookBsearchBranchless,
    FunctionHookLinearScan,
    FunctionHookModeCount
} FUNCTION_HOOK_MODE;

//
// InterlockedIncrement* uses shared TableValues.  For concurrent Increment*
// callbacks, configure a zeroed, cache-line-aligned row per worker before
// dispatch. Each row has a reserved header followed by the same layout as
// TableValues. After quiescence detach with (NULL, 0, 0) and sum the rows
// into TableValues, which also holds any atomic overflow counts.
// The CLI owns entry dispatch and the configured rows until rundown.
// Do not install exit callbacks that use the same rows during that time.
//

#define FUNCTION_HOOK_COUNTER_HEADER_SIZE 64

typedef
BOOLEAN
(NTAPI FUNCTION_HOOK_CONFIGURE_THREAD_COUNTERS)(
    _In_opt_ PVOID Buffer,
    _In_ ULONG StrideInBytes,
    _In_ ULONG Count
    );
typedef FUNCTION_HOOK_CONFIGURE_THREAD_COUNTERS
      *PFUNCTION_HOOK_CONFIGURE_THREAD_COUNTERS;

#ifdef __cplusplus
}
#endif

#endif // PH_WINDOWS

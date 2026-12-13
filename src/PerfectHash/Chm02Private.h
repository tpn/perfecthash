/*++

Copyright (c) 2020-2023 Trent Nelson <trent@trent.me>

Module Name:

    Chm02Private.h

Abstract:

    Private header file for the Chm02 components.

--*/

#include "stdafx.h"
#include "Chm01Private.h"

//
// Spin count for the device context best graph critical section.
//

#define BEST_CU_GRAPH_CS_SPINCOUNT 4000

#define CU_RNG_DEFAULT PerfectHashCuRngPhilox43210Id

PREPARE_GRAPH_INFO PrepareGraphInfoChm02;
PERFECT_HASH_MAIN_WORK_CALLBACK ProcessGraphCallbackChm02;

//
// Internal methods private to Chm02.c and Chm02Compat.c.
//

HRESULT
InitializeCudaAndGraphsChm02(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    );

HRESULT
WaitForChm02WinnerStream(
    _In_ PGRAPH Graph
    );

HRESULT
CopyKeysToDevices(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_KEYS Keys
    );

HRESULT
CopyGraphInfoToDevices(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PGRAPH_INFO GraphInfo
    );

VOID
RecordChm02WorkerFailure(
    _In_ PGRAPH Graph,
    _In_ HRESULT Result
    );

VOID
ResetChm02GraphRolesAndSolveState(
    _Inout_ PPERFECT_HASH_CONTEXT Context,
    _In_ BOOLEAN IsResize
    );

VOID
ClearChm02GraphStackInfoPointers(
    _Inout_ PPERFECT_HASH_CONTEXT Context
    );

VOID
ReleaseChm02Graphs(
    _Inout_ PPERFECT_HASH_CONTEXT Context
    );

//
// Called only by the last solver callback, after the interlocked decrement
// of RemainingSolverLoops. Resize only when every reserved attempt failed.
// A worker error, timeout or explicit stop takes precedence.
//

FORCEINLINE
PHANDLE
GetChm02CompletionEvent(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    if (FAILED(Context->Chm02WorkerError)) {
        return &Context->FailedEvent;
    }
    if (Context->FinishedCount > 0) {
        return &Context->SucceededEvent;
    }
    if (!StopSolving(Context) &&
        FirstSolvedGraphWinsAndSkipMemoryCoverage(Context) &&
        Context->CuConcurrency == Context->MaximumConcurrency &&
        Context->ResizeTableThreshold > 0 &&
        Context->FailedAttempts == Context->ResizeTableThreshold) {
        return &Context->TryLargerTableSizeEvent;
    }
    return &Context->FailedEvent;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

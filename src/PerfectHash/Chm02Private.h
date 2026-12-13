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
// Internal methods shared by Chm02 and its graph workers.
//

HRESULT
InitializeCudaAndGraphsChm02(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    );

HRESULT
SynchronizeChm02Stream(
    _In_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _In_ CU_STREAM Stream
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

_Must_inspect_result_
_Success_(return == S_OK)
_Requires_exclusive_lock_held_(Graph->Lock)
HRESULT
ReserveChm02Attempt(
    _Inout_ PGRAPH Graph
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
FinishChm02Solve(
    _Inout_ PPERFECT_HASH_CONTEXT Context,
    _In_ HRESULT Result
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
    _Inout_ PPERFECT_HASH_CONTEXT Context
    )
{
    ULONGLONG Total;

    if (FAILED(READ_CHM02_WORKER_ERROR(Context))) {
        return &Context->FailedEvent;
    }

    if (!StopSolving(Context)) {
        Total = Context->TotalNumberOfAttemptsWithSmallerTableSizes +
                (ULONGLONG)Context->Attempts;
        if (Context->FixedAttempts && Total >= Context->FixedAttempts) {
            Context->State.FixedAttemptsReached = TRUE;
            CONTEXT_END_TIMERS(Solve);
        } else if (Context->MaxAttempts && Total >= Context->MaxAttempts) {
            Context->State.MaxAttemptsReached = TRUE;
            CONTEXT_END_TIMERS(Solve);
        } else if (Context->FinishedCount == 0 &&
                   Context->ResizeTableThreshold > 0 &&
                   Context->FailedAttempts == Context->ResizeTableThreshold) {
            return &Context->TryLargerTableSizeEvent;
        }
    }

    return (Context->FinishedCount > 0 ? &Context->SucceededEvent :
                                        &Context->FailedEvent);
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

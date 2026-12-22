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
// File creation truncates existing contents even if Close subsequently
// restores the original size. Let the project files finish preparation
// before the shared headers, and open the table and stream last.
// The shared Chm01 callbacks prepare ordinary rebuilds in place. The
// stream depends on its open parent, so a metadata open failure can
// still leave that parent truncated. These passes protect the binary
// pair from earlier failures, including CUDA teardown errors.
//

typedef enum _CHM02_PREPARE_PASS {
    Chm02PrepareProject,
    Chm02PrepareHeaders,
    Chm02PrepareTable,
    Chm02PrepareComplete
} CHM02_PREPARE_PASS;

FORCEINLINE
CHM02_PREPARE_PASS
GetChm02PreparePass(
    _In_ FILE_ID FileId
    )
{
    if (FileId == FileTableFileId || FileId == FileTableInfoStreamId) {
        return Chm02PrepareTable;
    }

    return (IsValidContextFileId((CONTEXT_FILE_ID)FileId) ?
            Chm02PrepareHeaders : Chm02PrepareProject);
}

#define EXPAND_AS_SUBMIT_CHM02_PREPARE(                             \
    Verb, VUpper, Name, Upper,                                      \
    EofType, EofValue,                                              \
    Suffix, Extension, Stream, Base                                 \
)                                                                   \
    if (GetChm02PreparePass(File##Name##Id) == PreparePass) {       \
        EXPAND_AS_SUBMIT_FILE_WORK(Verb, VUpper, Name, Upper,       \
                                   EofType, EofValue, Suffix,       \
                                   Extension, Stream, Base)         \
    }

//
// Internal methods shared by Chm02 and its graph workers.
//

//
// The caller has made this device current and drained its stream. A
// completed wave lives entirely on the host. Reclaim its optional scratch
// before growing key storage or loading a spare or resized graph.
//

FORCEINLINE
CU_RESULT
ReleaseChm02BatchScratch(
    _Inout_ PPH_CU_DEVICE_CONTEXT Device
    )
{
    CU_RESULT Result;

    if (!Device->BatchScratch) {
        return CUDA_SUCCESS;
    }

    Result = FreeChm02Buffer(Device, Device->BatchScratch);
    Device->BatchScratch = 0;
    Device->BatchBytes = 0;
    Device->TriedWideBatch = FALSE;
    Device->WideBatch = FALSE;

    return Result;
}

//
// A failed load can release an oracle before the next resize. Its
// absence must not make a comparison eligible for batching.
//

FORCEINLINE
BOOLEAN
Chm02NeedsCpuGraph(
    _In_ PGRAPH Graph,
    _In_ PERFECT_HASH_TABLE_CREATE_FLAGS Flags
    )
{
    return (IsCudaDebugGraph(Graph) ||
            Flags.CompareGpuAndCpuGraphs ||
            Flags.Paranoid);
}

//
// File writers, diagnostic comparisons and subset preparation require a
// host graph buffer.  RegisterSolved may emit per-page ETW events even if
// tracing was disabled at graph creation.  A first-winner solve bypasses
// RegisterSolved.  Keep a staging buffer for a 32-to-16-bit conversion.
//

FORCEINLINE
BOOLEAN
Chm02NeedsHostAssigned(
    _In_ PGRAPH Graph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PPERFECT_HASH_TABLE Table = Context->Table;

#ifdef PH_WINDOWS
    if (!FirstSolvedGraphWins(Context)) {
        return TRUE;
    }
#endif

    return (!NoFileIo(Table) ||
            Graph->CpuGraph != NULL ||
            BestMemoryCoverageForKeysSubset(Context) ||
            (!IsTableCreateOnly(Table) &&
             Table->State.UsingAssigned16 && !IsUsingAssigned16(Graph)));
}

HRESULT
InitializeCudaAndGraphsChm02(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_TABLE_CREATE_PARAMETERS TableCreateParameters
    );

HRESULT
ReleaseChm02Batch(
    _Inout_ PPH_CU_RUNTIME_CONTEXT Runtime
    );

VOID
SolveChm02Graph(
    _Inout_ PGRAPH Graph
    );

HRESULT
SynchronizeChm02Stream(
    _In_ PPH_CU_DEVICE_CONTEXT DeviceContext,
    _In_ CU_STREAM Stream
    );

HRESULT
MaterializeChm02Winner(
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
ResetChm02GraphRolesAndSolveState(
    _Inout_ PPERFECT_HASH_CONTEXT Context,
    _In_ BOOLEAN IsResize
    );

VOID
ReleaseChm02GraphDeviceArrays(
    _Inout_ PGRAPH Graph
    );

typedef struct _CHM02_OUTPUT_SIZE {
    ULONGLONG Elements;
    ULONGLONG Resizes;
} CHM02_OUTPUT_SIZE, *PCHM02_OUTPUT_SIZE;

VOID
SelectChm02InitialOutputSize(
    _Inout_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Attempt,
    _Out_ PCHM02_OUTPUT_SIZE FinalSize
    );

VOID
RestoreChm02OutputSize(
    _Inout_ PPERFECT_HASH_TABLE Table,
    _Inout_ PCHM02_OUTPUT_SIZE FinalSize
    );

_Must_inspect_result_
HRESULT
PrepareChm02WinnerForFiles(
    _Inout_ PPERFECT_HASH_CONTEXT Context,
    _Inout_ PGRAPH Graph,
    _Outptr_result_maybenull_ PGRAPH *RetainedGraph
    );

_Must_inspect_result_
HRESULT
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
        } else if (Context->FinishedCount && Context->BestGraphAttemptLimit &&
                   Context->Attempts >= Context->BestGraphAttemptLimit) {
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

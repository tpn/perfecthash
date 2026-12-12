/*++

Copyright (c) 2020-2026 Trent Nelson <trent@trent.me>

Module Name:

    Chm02.c

Abstract:

    This module is a copy of the Chm01.c, modified to explore the viability of
    CUDA support.  It is an experimental work-in-progress.

--*/

#include "stdafx.h"
#include "Chm01.h"
#include "Chm02Private.h"

//
// Main table creation implementation routine for Chm02.
//

_Use_decl_annotations_
HRESULT
CreatePerfectHashTableImplChm02(
    PPERFECT_HASH_TABLE Table
    )
/*++

Routine Description:

    Attempts to create a perfect hash table using the CHM algorithm and a
    2-part random hypergraph.

Arguments:

    Table - Supplies a pointer to a partially-initialized PERFECT_HASH_TABLE
        structure.

Return Value:

    S_OK - Table created successfully.

    The following informational codes will be returned when no internal error
    has occurred, but the table was otherwise unable to be created.  These are
    kept separate to error codes in order to easily discern the difference
    between "this table create failed, but I can proceed with creating a new
    one for a different set of keys" (informational), versus "this table create
    failed due to an internal error and the program should terminate now" (error
    codes).

    PH_I_LOW_MEMORY - The system is indicating a low-memory state (which we
        may have caused).

    PH_I_OUT_OF_MEMORY - The system is out of memory.

    PH_I_CREATE_TABLE_ROUTINE_RECEIVED_SHUTDOWN_EVENT - The shutdown event
        explicitly set.

    PH_I_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE - The requested number
        of table elements exceeded limits.  If a table resize event occurrs,
        the number of requested table elements is doubled.  If this number
        exceeds MAX_ULONG, this error will be returned.

    PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS - Every worker thread was
        unable to allocate sufficient memory to attempt graph solving.  This
        is usually triggered by extremely large key sets and poorly performing
        hash functions that result in numerous table resize events (and thus,
        significant memory consumption).  Overall system memory pressure will
        influence this situation, too.

    PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION - No solution was found
        that met a given criteria.  Not currently used.

    N.B. Result should explicitly be tested against S_OK to verify that a table
         was created successfully.  i.e. `if (SUCCEEDED(Result)) {` won't work
         because the informational codes above are not classed as errors.

    The following error codes may also be returned.  Note that this list is not
    guaranteed to be exhaustive; that is, error codes other than the ones listed
    below may also be returned.

    E_POINTER - Table was NULL.

    E_UNEXPECTED - Catastrophic internal error.

    PH_E_SYSTEM_CALL_FAILED - A system call failed.

    PH_E_TABLE_VERIFICATION_FAILED - The winning perfect hash table solution
        failed internal verification.  The primary cause of this is typically
        when collisions are detected during verification.

    PH_E_INVALID_NUMBER_OF_SEEDS - The number of seeds required for the given
        hash function exceeds the number of seeds available in the on-disk
        table info structure.

--*/
{
    PCU Cu;
    PRTL Rtl;
    USHORT Index;
    PULONG Keys;
    PGRAPH *Graphs;
    PGRAPH Graph;
    DOUBLE Limit;
    DOUBLE Current;
    BOOLEAN Silent;
    BOOLEAN Success;
    BOOLEAN TryLargerTableSize;
    BYTE NumberOfEvents;
    HRESULT Result = S_OK;
    HRESULT CloseResult = S_OK;
    CU_RESULT CuResult;
    ULONG Attempt = 0;
    // Referenced implicitly by MAYBE_PLUS() macro on table resize.
    ULONG BytesWritten = 0;
    ULONG WaitResult;
    ULONGLONG Closest;
    ULONGLONG LastClosest;
    ULONGLONG NumberOfKeys;
    ULONGLONG ResizeAttempts;
    ULONGLONG SolveDeadline = 0;
    GRAPH_INFO Info;
    GRAPH_INFO PrevInfo;
    PALLOCATOR Allocator;
    HANDLE OutputHandle = NULL;
    PHANDLE Event;
    ULONG Concurrency;
    ULONG CuConcurrency;
    ULONG NumberOfSolveContexts;
    PLIST_ENTRY ListEntry;
    ULONG CloseFileErrorCount = 0;
    ULONG NumberOfSeedsRequired;
    ULONG NumberOfSeedsAvailable;
    GRAPH_INFO_ON_DISK GraphInfo;
    PGRAPH_INFO_ON_DISK GraphInfoOnDisk;
    PTABLE_INFO_ON_DISK TableInfoOnDisk;
    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId;
    PPERFECT_HASH_CONTEXT Context;
    BOOL WaitForAllEvents = TRUE;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    BOOLEAN DebugCuda;
    PPH_CU_DEVICE_CONTEXT DeviceContext;
    PPH_CU_DEVICE_CONTEXTS DeviceContexts;
    PPH_CU_SOLVE_CONTEXTS SolveContexts;
    LARGE_INTEGER EmptyEndOfFile = { 0 };
    PLARGE_INTEGER EndOfFile;

    HANDLE SaveEvents[NUMBER_OF_SAVE_FILE_EVENTS];
    HANDLE PrepareEvents[NUMBER_OF_PREPARE_FILE_EVENTS];
    PHANDLE SaveEvent = SaveEvents;
    PHANDLE PrepareEvent = PrepareEvents;

#define EXPAND_AS_STACK_VAR(        \
    Verb, VUpper, Name, Upper,      \
    EofType, EofValue,              \
    Suffix, Extension, Stream, Base \
)                                   \
    FILE_WORK_ITEM Verb##Name;

    PREPARE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_STACK_VAR)
    SAVE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_STACK_VAR)
    CLOSE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_STACK_VAR)

#define SUCCEEDED_EVENT             WAIT_OBJECT_0+0
#define COMPLETED_EVENT             WAIT_OBJECT_0+1
#define SHUTDOWN_EVENT              WAIT_OBJECT_0+2
#define FAILED_EVENT                WAIT_OBJECT_0+3
#define TRY_LARGER_TABLE_SIZE_EVENT WAIT_OBJECT_0+4
#define LOW_MEMORY_EVENT            WAIT_OBJECT_0+5
#define LAST_EVENT                  LOW_MEMORY_EVENT
#define NUMBER_OF_EVENTS            LAST_EVENT + 1

    HANDLE Events[NUMBER_OF_EVENTS];

#define EXPAND_AS_ZERO_STACK_VAR(   \
    Verb, VUpper, Name, Upper,      \
    EofType, EofValue,              \
    Suffix, Extension, Stream, Base \
)                                   \
    ZeroStructInline(Verb##Name);

    PREPARE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_ZERO_STACK_VAR);
    SAVE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_ZERO_STACK_VAR);
    CLOSE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_ZERO_STACK_VAR);

    //
    // Validate arguments.
    //

    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    TableCreateFlags.AsULongLong = Table->TableCreateFlags.AsULongLong;
    Silent = (TableCreateFlags.Silent != FALSE);
    DebugCuda = IsPerfectHashCudaDebugEnabled();

    //
    // Initialize variables used if we jump to Error early-on.
    //

    Context = Table->Context;
    Allocator = Table->Allocator;

    //
    // Initialize aliases.
    //

    Rtl = Table->Rtl;
    Keys = (PULONG)Table->Keys->KeyArrayBaseAddress;
    MaskFunctionId = Table->MaskFunctionId;
    GraphInfoOnDisk = Context->GraphInfoOnDisk = &GraphInfo;
    TableInfoOnDisk = Table->TableInfoOnDisk = &GraphInfo.TableInfoOnDisk;

    ASSERT(
        Context->FinishedWorkList->Vtbl->IsEmpty(Context->FinishedWorkList)
    );

    //
    // Initialize output handle if we're in context table/bulk create mode.
    // We print a dash every time a table resize event occurs to the output
    // handle.
    //

    if (IsContextBulkCreate(Context) || IsContextTableCreate(Context)) {
        OutputHandle = Context->OutputHandle;
        ASSERT(IsValidHandle(OutputHandle));
    }

    //
    // Verify we have sufficient seeds available in our on-disk structure
    // for the given hash function.
    //

    NumberOfSeedsRequired = HashRoutineNumberOfSeeds[Table->HashFunctionId];
    NumberOfSeedsAvailable = ((
        FIELD_OFFSET(GRAPH, LastSeed) -
        FIELD_OFFSET(GRAPH, FirstSeed)
    ) / sizeof(ULONG)) + 1;

    if (NumberOfSeedsAvailable < NumberOfSeedsRequired) {
        return PH_E_INVALID_NUMBER_OF_SEEDS;
    }

    if (WantsAutoResizeIfKeysToEdgesRatioExceedsLimit(Table)) {
        Limit = Table->AutoResizeWhenKeysToEdgesRatioExceeds;
        Current = Table->Keys->KeysToEdgesRatio;
        if (Current > Limit) {
            Context->InitialResizes = 1;
        }
    }

    if (Context->InitialResizes > 0) {
        ULONG InitialResizes;
        ULARGE_INTEGER NumberOfEdges;
        ULARGE_INTEGER NumberOfVertices;

        if (Table->TableCreateFlags.UseFastRange != FALSE) {
            Table->RequestedNumberOfTableElements.QuadPart =
                PhChm01ComputeInitialFastRangeVertices(
                    Table->Keys->NumberOfKeys.LowPart
                );

            for (InitialResizes = Context->InitialResizes;
                 InitialResizes > 0;
                 InitialResizes--) {

                Table->RequestedNumberOfTableElements.QuadPart =
                    PhChm01GrowFastRangeVertices(
                        Table->RequestedNumberOfTableElements.QuadPart
                    );

                if (Table->RequestedNumberOfTableElements.HighPart) {
                    Result = PH_I_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE;
                    return Result;
                }
            }
        } else {
            NumberOfEdges.QuadPart = Table->Keys->NumberOfKeys.QuadPart;
            ASSERT(NumberOfEdges.HighPart == 0);

            NumberOfEdges.QuadPart = (
                Rtl->RoundUpPowerOfTwo32(NumberOfEdges.LowPart)
            );

            if (NumberOfEdges.QuadPart < 8) {
                NumberOfEdges.QuadPart = 8;
            }

            if (NumberOfEdges.HighPart) {
                return PH_E_TOO_MANY_EDGES;
            }

            NumberOfVertices.QuadPart = (
                Rtl->RoundUpNextPowerOfTwo32(NumberOfEdges.LowPart)
            );

            Table->RequestedNumberOfTableElements.QuadPart = (
                NumberOfVertices.QuadPart
            );

            for (InitialResizes = Context->InitialResizes;
                 InitialResizes > 0;
                 InitialResizes--) {

                Table->RequestedNumberOfTableElements.QuadPart <<= 1ULL;

                if (Table->RequestedNumberOfTableElements.HighPart) {
                    Result = PH_I_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE;
                    return Result;
                }
            }
        }

        Context->NumberOfTableResizeEvents = Context->InitialResizes;
    }

    //
    // Prepare the graph info structure.
    //

    Result = PrepareGraphInfoChm02(Table, &Info, NULL);
    if (FAILED(Result)) {
        PH_ERROR(CreatePerfectHashTableImplChm02_PrepareFirstGraphInfo, Result);
        return Result;
    }

    //
    // Perform the CUDA and graph initialization.
    //

    Result = InitializeCudaAndGraphsChm02(Context,
                                          Table->TableCreateParameters);
    if (FAILED(Result)) {
        PH_ERROR(InitializeCudaAndGraphsChm02, Result);
        return Result;
    }

    Cu = Context->Cu;
    ASSERT(Cu != NULL);

    Concurrency = Context->MaximumConcurrency;
    CuConcurrency = Context->CuConcurrency;
    ASSERT(CuConcurrency <= Concurrency);
    ASSERT(CuConcurrency > 0);

    SolveContexts = Context->CuSolveContexts;
    NumberOfSolveContexts = SolveContexts->NumberOfSolveContexts;

    //
    // Copy the keys to all devices.
    //

    Result = CopyKeysToDevices(Context, Table->Keys);
    if (FAILED(Result)) {
        PH_ERROR(CopyKeysToDevices, Result);
        goto Error;
    }

    //
    // Copy the graph info to all devices.
    //

    Result = CopyGraphInfoToDevices(Context, &Info);
    if (FAILED(Result)) {
        PH_ERROR(CopyGraphInfoToDevices, Result);
        goto Error;
    }

    //
    // Initialize event arrays.
    //

    Events[SUCCEEDED_EVENT] = Context->SucceededEvent;
    Events[COMPLETED_EVENT] = Context->CompletedEvent;
    Events[SHUTDOWN_EVENT] = Context->ShutdownEvent;
    Events[FAILED_EVENT] = Context->FailedEvent;
    Events[TRY_LARGER_TABLE_SIZE_EVENT] = Context->TryLargerTableSizeEvent;
    Events[LOW_MEMORY_EVENT] = Context->LowMemoryEvent;

#define EXPAND_AS_ASSIGN_EVENT(                     \
    Verb, VUpper, Name, Upper,                      \
    EofType, EofValue,                              \
    Suffix, Extension, Stream, Base                 \
)                                                   \
    *Verb##Event++ = Context->Verb##d##Name##Event;

    PREPARE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_ASSIGN_EVENT);
    SAVE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_ASSIGN_EVENT);

    if (Table->MaxSolveTimeInSeconds > 0) {
        SolveDeadline = (
            GetTickCount64() +
            ((ULONGLONG)Table->MaxSolveTimeInSeconds * 1000ULL)
        );
    }

RetryWithLargerTableSize:

    if (SolveDeadline != 0 && GetTickCount64() >= SolveDeadline) {
        Result = PH_I_SOLVE_TIMEOUT_EXPIRED;
        goto Error;
    }

    Event = (PHANDLE)&Context->FirstEvent;
    NumberOfEvents = GetNumberOfContextEvents(Context);

    for (Index = 0; Index < NumberOfEvents; Index++, Event++) {
        if (!ResetEvent(*Event)) {
            SYS_ERROR(ResetEvent);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }
    }

    //
    // Clear the counter of low-memory events observed.  (An interlocked
    // increment is performed against this counter in various locations
    // each time a wait is satisfied against the low-memory event.)
    //

    Context->LowMemoryObserved = 0;

    if (++Attempt > 1) {
        ASSERT(Context->ResizeLimit > 0);
        Result = PrepareGraphInfoChm02(Table, &Info, &PrevInfo);
        if (FAILED(Result)) {
            PH_ERROR(CreatePerfectHashTableImplChm02_PrepareGraphInfo, Result);
            goto Error;
        }

        Result = CopyGraphInfoToDevices(Context, &Info);
        if (FAILED(Result)) {
            PH_ERROR(CopyGraphInfoToDevices, Result);
            goto Error;
        }
    }

    ResetChm02GraphRolesAndSolveState(Context, (BOOLEAN)(Attempt > 1));

    //
    // Set the context's main work callback to our worker routine, and the algo
    // context to our graph info structure.
    //

    Context->MainWorkCallback = ProcessGraphCallbackChm02;
    Context->ConsoleWorkCallback = ProcessConsoleCallbackChm01;
    Context->AlgorithmContext = &Info;

    //
    // Set the context's file work callback to our worker routine.
    //

    Context->FileWorkCallback = FileWorkCallbackChm01;

    //
    // Prepare the table output directory if applicable.
    //

    if (!NoFileIo(Table) &&
        (Attempt == 1 || TableResizeRequiresRename(Table))) {
        Result = PrepareTableOutputDirectory(Table);
        if (FAILED(Result)) {
            PH_ERROR(PrepareTableOutputDirectory, Result);
            goto Error;
        }
    }

    //
    // Submit all of the file preparation work items.
    //

#define EXPAND_AS_SUBMIT_FILE_WORK(                     \
    Verb, VUpper, Name, Upper,                          \
    EofType, EofValue,                                  \
    Suffix, Extension, Stream, Base                     \
)                                                       \
    ASSERT(!NoFileIo(Table));                           \
    ZeroStructInline(Verb##Name);                       \
    Verb##Name.FileWorkId = FileWork##Verb##Name##Id;   \
    InsertTailFileWork(Context, &Verb##Name.ListEntry); \
    SubmitThreadpoolWork(Context->FileWork);

#define SUBMIT_PREPARE_FILE_WORK() \
    PREPARE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_SUBMIT_FILE_WORK)

#define SUBMIT_SAVE_FILE_WORK() \
    SAVE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_SUBMIT_FILE_WORK)

    ASSERT(Context->FileWorkList->Vtbl->IsEmpty(Context->FileWorkList));

    if (!NoFileIo(Table)) {
        SUBMIT_PREPARE_FILE_WORK();
    }

    //
    // Capture initial cycles as reported by __rdtsc() and the performance
    // counter.  The former is used to report a raw cycle count, the latter
    // is used to convert to microseconds reliably (i.e. unaffected by turbo
    // boosting).
    //

    QueryPerformanceFrequency(&Context->Frequency);

    CONTEXT_START_TIMERS(Solve);

    //
    // Capture the number of milliseconds since boot; this is used to derive
    // elapsed millisecond representations of when best graphs were found when
    // in FindBestGraph mode.
    //

    Context->StartMilliseconds = GetTickCount64();

    //
    // Initialize the graph memory failures counter.  If a graph encounters
    // a memory failure, it performs an interlocked decrement on this counter.
    // If the counter hits zero, FailedEvent is signaled and the context state
    // flag AllGraphsFailedMemoryAllocation is set.
    //

    Context->GraphMemoryFailures = Concurrency;

    //
    // Initialize the number of remaining solver loops and clear the active
    // graph solving loops counter and stop-solving flag.
    //

    Context->RemainingSolverLoops = Concurrency;
    Context->ActiveSolvingLoops = 0;
    ClearStopSolving(Context);

    //
    // Submit the console thread work.
    //

    SubmitThreadpoolWork(Context->ConsoleWork);

    //
    // Synchronize on each GPU device's stream that was used for the async
    // memcpy of the keys array before submitting any threadpool work.
    //

    DeviceContexts = Context->CuRuntimeContext->CuDeviceContexts;
    for (Index = 0; Index < DeviceContexts->NumberOfDeviceContexts; Index++) {
        DeviceContext = &DeviceContexts->DeviceContexts[Index];
        CuResult = Cu->CtxPushCurrent(DeviceContext->Context);
        CU_CHECK(CuResult, Chm02_CtxPushCurrent);
        CuResult = Cu->StreamSynchronize(DeviceContext->Stream);
        CU_CHECK(CuResult, StreamSynchronize);
        CuResult = Cu->CtxPopCurrent(NULL);
        CU_CHECK(CuResult, Chm02_CtxPopCurrent);
    }

    //
    // Set the graph info for every worker, spare and CPU oracle before any
    // worker can load its spare graph or exchange a winner.
    //

    ASSERT(Context->MainWorkList->Vtbl->IsEmpty(Context->MainWorkList));
    ASSERT(Context->FinishedWorkList->Vtbl->IsEmpty(Context->FinishedWorkList));

    //
    // The array of all graphs is based at GpuGraphs.  (The CpuGraphs are offset
    // from this array; i.e. a single allocation is performed for the total
    // graph count and then individual graphs are sliced up accordingly.)
    //

    Graphs = Context->GpuGraphs;

    for (Index = 0; Index < Context->TotalNumberOfGraphs; Index++) {

        Graph = Graphs[Index];

        ResetSRWLock(&Graph->Lock);

        AcquireGraphLockExclusive(Graph);
        Result = Graph->Vtbl->SetInfo(Graph, &Info);
        ReleaseGraphLockExclusive(Graph);

        if (FAILED(Result)) {
            PH_ERROR(GraphSetInfo, Result);
            goto Error;
        }

        Graph->Flags.IsInfoLoaded = FALSE;
        Graph->Context = Context;

        if (Graph->CpuGraph) {
            ResetSRWLock(&Graph->CpuGraph->Lock);
            AcquireGraphLockExclusive(Graph->CpuGraph);
            Result = Graph->CpuGraph->Vtbl->SetInfo(Graph->CpuGraph, &Info);
            ReleaseGraphLockExclusive(Graph->CpuGraph);
            if (FAILED(Result)) {
                PH_ERROR(GraphSetInfo_CpuGraph, Result);
                goto Error;
            }
            Graph->CpuGraph->Flags.IsInfoLoaded = FALSE;
            Graph->CpuGraph->Context = Context;
        }

    }

    // Only the designated primary graphs enter the pool as workers.
    for (Index = 0; Index < Concurrency; Index++) {
        if (Index < NumberOfSolveContexts) {
            Graph = SolveContexts->SolveContexts[Index].HostGraph;
        } else {
            Graph = Context->CpuGraphs[Index - NumberOfSolveContexts];
        }
        InitializeListHead(&Graph->ListEntry);
        InsertTailMainWork(Context, &Graph->ListEntry);
    }

    if (Table->MaxSolveTimeInSeconds > 0) {
        ULONGLONG Now = GetTickCount64();
        FILETIME64 DueTime;

        if (Now >= SolveDeadline) {
            SetStopSolving(Context);
            Result = PH_I_SOLVE_TIMEOUT_EXPIRED;
            goto Error;
        }
        DueTime.AsULongLong = (ULONGLONG)(
            -(LONGLONG)((SolveDeadline - Now) * 10000ULL)
        );
        SetThreadpoolTimer(Context->SolveTimeout, &DueTime.AsFileTime, 0, 0);
    }

    Context->SolveDeadlineMilliseconds = SolveDeadline;

    for (Index = 0; Index < Concurrency; Index++) {
        SubmitThreadpoolWork(Context->MainWork);
    }

    //
    // Wait on the context's events.
    //

    WaitResult = WaitForMultipleObjects(ARRAYSIZE(Events),
                                        Events,
                                        FALSE,
                                        INFINITE);

    //
    // Regardless of the specific event that was signalled, we want to stop
    // solving across all graphs.
    //

    SetStopSolving(Context);

    if (CtrlCPressed) {
        Result = PH_E_CTRL_C_PRESSED;
        goto Error;
    }

    //
    // Handle the low-memory state first.
    //

    if (WaitResult == LOW_MEMORY_EVENT) {
        InterlockedIncrement(&Context->LowMemoryObserved);
        Result = PH_I_LOW_MEMORY;
        if (!NoFileIo(Table)) {
            WaitForThreadpoolWorkCallbacks(Context->FileWork, TRUE);
            CHECK_ALL_PREPARE_ERRORS();
        }
        goto Error;
    }

    TryLargerTableSize = (
        WaitResult == TRY_LARGER_TABLE_SIZE_EVENT || (
            WaitForSingleObject(Context->TryLargerTableSizeEvent, 0) ==
            WAIT_OBJECT_0
        )
    );

    if (TryLargerTableSize) {

        WaitForThreadpoolWorkCallbacks(Context->MainWork, TRUE);
        WaitForThreadpoolWorkCallbacks(Context->ConsoleWork, TRUE);
        SetThreadpoolTimer(Context->SolveTimeout, NULL, 0, 0);
        WaitForThreadpoolTimerCallbacks(Context->SolveTimeout, TRUE);
        WaitForThreadpoolWorkCallbacks(Context->FinishedWork, FALSE);

        if (!NoFileIo(Table)) {
            WaitResult = WaitForMultipleObjects(ARRAYSIZE(PrepareEvents),
                                                PrepareEvents,
                                                WaitForAllEvents,
                                                INFINITE);

            if (WaitResult != WAIT_OBJECT_0) {
                SYS_ERROR(WaitForSingleObject);
                Result = PH_E_SYSTEM_CALL_FAILED;
                goto Error;
            }

            CHECK_ALL_PREPARE_ERRORS();
        }

        if (Context->State.UserRequestedResize != FALSE) {
            Context->State.UserRequestedResize = FALSE;
        } else if (Context->FinishedCount > 0) {
            goto FinishedSolution;
        }

        if (WaitForSingleObject(Context->SolveTimeoutExpiredEvent, 0) ==
            WAIT_OBJECT_0 ||
            (SolveDeadline != 0 && GetTickCount64() >= SolveDeadline)) {
            Result = PH_I_SOLVE_TIMEOUT_EXPIRED;
            goto Error;
        }

        if (Context->NumberOfTableResizeEvents >= Context->ResizeLimit) {
            Result = PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED;
            goto Error;
        }

        Context->NumberOfTableResizeEvents++;
        ResizeAttempts = (ULONGLONG)Context->Attempts;
        if (Context->ResizeTableThreshold > 0 &&
            ResizeAttempts > Context->ResizeTableThreshold) {
            ResizeAttempts = Context->ResizeTableThreshold;
        }
        Context->TotalNumberOfAttemptsWithSmallerTableSizes += ResizeAttempts;

        NumberOfKeys = Table->Keys->NumberOfKeys.QuadPart;
        Closest = (
            (NumberOfKeys > Context->HighestDeletedEdgesCount)
                ? (NumberOfKeys - Context->HighestDeletedEdgesCount)
                : 0
        );
        LastClosest = (
            Context->ClosestWeCameToSolvingGraphWithSmallerTableSizes
        );

        if (!LastClosest || Closest < LastClosest) {
            Context->ClosestWeCameToSolvingGraphWithSmallerTableSizes = (
                Closest
            );
        }

        if (!Context->InitialTableSize) {
            Context->InitialTableSize = Info.Dimensions.NumberOfVertices;
        }

        Context->Attempts = 0;
        Context->FailedAttempts = 0;
        Context->HighestDeletedEdgesCount = 0;

        if (Table->TableCreateFlags.UseFastRange != FALSE) {
            Table->RequestedNumberOfTableElements.QuadPart =
                PhChm01GrowFastRangeVertices(Info.Dimensions.NumberOfVertices);
        } else {
            Table->RequestedNumberOfTableElements.QuadPart = (
                Info.Dimensions.NumberOfVertices
            );

            Table->RequestedNumberOfTableElements.QuadPart <<= 1ULL;
        }

        if (Table->RequestedNumberOfTableElements.HighPart) {
            Result = PH_I_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE;
            goto Error;
        }

        ResetMainWorkList(Context);
        ResetFinishedWorkList(Context);
        if (!NoFileIo(Table)) {
            ResetFileWorkList(Context);
        }

        MAYBE_PLUS();

        goto RetryWithLargerTableSize;
    }

    //
    // Ignore the remaining results for now; determine if the graph solving was
    // successful by the finished count of the context.  We'll corroborate that
    // with whatever events have been signaled shortly.
    //

    WaitForThreadpoolWorkCallbacks(Context->MainWork, TRUE);
    WaitForThreadpoolWorkCallbacks(Context->ConsoleWork, TRUE);
    SetThreadpoolTimer(Context->SolveTimeout, NULL, 0, 0);
    WaitForThreadpoolTimerCallbacks(Context->SolveTimeout, TRUE);
    WaitForThreadpoolWorkCallbacks(Context->FinishedWork, FALSE);

    if (DebugCuda) {
        fprintf(stderr,
                "[Chm02] Threadpool callbacks drained. FinishedCount=%lld "
                "FirstSolvedWins=%u\n",
                (long long)Context->FinishedCount,
                (unsigned)FirstSolvedGraphWins(Context));
    }

    Success = (Context->FinishedCount > 0);

    if (!Success && !CtrlCPressed) {

        BOOL CancelPending = TRUE;
        BOOLEAN FailedEventSet;
        BOOLEAN ShutdownEventSet;
        BOOLEAN LowMemoryEventSet = FALSE;

        //
        // Obtain the wait results for the failed and shutdown events.
        //

        WaitResult = WaitForSingleObject(Context->FailedEvent, 0);
        FailedEventSet = (WaitResult == WAIT_OBJECT_0);

        WaitResult = WaitForSingleObject(Context->ShutdownEvent, 0);
        ShutdownEventSet = (WaitResult == WAIT_OBJECT_0);

        //
        // If neither the failed or the shutdown event was set, assume the
        // low-memory event was signaled.  We don't explicitly test for this
        // (via WaitForSingleObject()) as its a transient state that may not
        // exist anymore.
        //

        if ((!FailedEventSet && !ShutdownEventSet) ||
            Context->LowMemoryObserved > 0) {
            LowMemoryEventSet = TRUE;
        }

        //
        // Set an appropriate error code based on which event was set.
        //

        if (LowMemoryEventSet) {

            Result = PH_I_LOW_MEMORY;

        } else if (FailedEventSet) {

            if (Context->State.AllGraphsFailedMemoryAllocation == TRUE) {
                Result = PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS;
            } else if (WaitForSingleObject(Context->SolveTimeoutExpiredEvent,
                                           0) == WAIT_OBJECT_0 ||
                       (SolveDeadline != 0 &&
                        GetTickCount64() >= SolveDeadline)) {
                Result = PH_I_SOLVE_TIMEOUT_EXPIRED;
            } else {
                Result = PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION;
            }

        } else if (ShutdownEventSet) {

            Result = PH_I_CREATE_TABLE_ROUTINE_RECEIVED_SHUTDOWN_EVENT;
        }

        ASSERT(StopSolving(Context));

        //
        // Wait for the main thread work group members.  This will block until
        // all the worker threads have returned.
        //

        WaitForThreadpoolWorkCallbacks(Context->MainWork, CancelPending);
        WaitForThreadpoolWorkCallbacks(Context->ConsoleWork, TRUE);
        SetThreadpoolTimer(Context->SolveTimeout, NULL, 0, 0);
        WaitForThreadpoolTimerCallbacks(Context->SolveTimeout, TRUE);
        WaitForThreadpoolWorkCallbacks(Context->FinishedWork, FALSE);
        ResetMainWorkList(Context);

        //
        // Perform the same operation for the file work threadpool.  Note that
        // the only work item type we've dispatched to this pool at this point
        // is file preparation work.
        //

        if (!NoFileIo(Table)) {
            WaitForThreadpoolWorkCallbacks(Context->FileWork, FALSE);
            CHECK_ALL_PREPARE_ERRORS();
        }

        //
        // Sanity check we're not indicating successful table creation.
        //

        ASSERT(Result != S_OK);

        //
        // N.B. Although we're in an erroneous state, we don't jump to Error
        //      here as that sets the shutdown event and waits for the callbacks
        //      to complete; we've just done that, so jump to the End to finish
        //      up processing.
        //

        goto End;
    }

FinishedSolution:

    WaitForThreadpoolWorkCallbacks(Context->MainWork, TRUE);
    WaitForThreadpoolWorkCallbacks(Context->ConsoleWork, TRUE);
    SetThreadpoolTimer(Context->SolveTimeout, NULL, 0, 0);
    WaitForThreadpoolTimerCallbacks(Context->SolveTimeout, TRUE);
    WaitForThreadpoolWorkCallbacks(Context->FinishedWork, FALSE);

    if (CtrlCPressed) {
        Result = PH_E_CTRL_C_PRESSED;
        goto Error;
    }

    ASSERT(Context->FinishedCount > 0);

    if (FirstSolvedGraphWins(Context)) {

        //
        // Pop the winning graph off the finished list head.
        //

        ListEntry = NULL;

        if (!RemoveHeadFinishedWork(Context, &ListEntry)) {
            Result = PH_E_GUARDED_LIST_EMPTY;
            PH_ERROR(PerfectHashCreateChm01Callback_RemoveFinishedWork, Result);
            goto Error;
        }

        ASSERT(ListEntry);
        Graph = CONTAINING_RECORD(ListEntry, GRAPH, ListEntry);

        if (DebugCuda) {
            fprintf(stderr,
                    "[Chm02] Pulled winning graph from finished list: %p "
                    "IsCuGraph=%u\n",
                    Graph,
                    (unsigned)IsCuGraph(Graph));
        }

    } else {

        EnterCriticalSection(&Context->BestGraphCriticalSection);
        Graph = Context->BestGraph;
        Context->BestGraph = NULL;
        LeaveCriticalSection(&Context->BestGraphCriticalSection);

        if (!Graph) {
            goto Error;
        }

        if (DebugCuda) {
            fprintf(stderr,
                    "[Chm02] Selected best graph from context: %p "
                    "IsCuGraph=%u\n",
                    Graph,
                    (unsigned)IsCuGraph(Graph));
        }
    }

    Result = WaitForChm02WinnerStream(Graph);
    if (FAILED(Result)) {
        goto Error;
    }

    if (!FirstSolvedGraphWins(Context)) {
        if (IsUsingAssigned16(Graph)) {
            Table->State.CoverageUsesAssigned16 = TRUE;
            CopyCoverage16(Table->Coverage16,
                           &Graph->Assigned16MemoryCoverage);
        } else {
            Table->State.CoverageUsesAssigned16 = FALSE;
            CopyCoverage(Table->Coverage,
                         &Graph->AssignedMemoryCoverage);
        }
    }

    //
    // Capture the maximum traversal depth, number of empty vertices, and graph
    // collisions during assignment.  (These are used in the .csv output, hence
    // the duplication between the table and graph structs.)
    //

    Table->MaximumGraphTraversalDepth = Graph->MaximumTraversalDepth;
    Table->NumberOfEmptyVertices = Graph->NumberOfEmptyVertices;
    Table->NumberOfCollisionsDuringAssignment = Graph->Collisions;

    //
    // Capture whether large pages were used for the vertex pairs array.
    //

    Table->Flags.VertexPairsArrayUsesLargePages = (
        Graph->Flags.VertexPairsArrayUsesLargePages
    );
    Table->Flags.UsedNeonHashFunction = Graph->Flags.UsedNeonHashFunction;
    Table->Flags.UsedJitHashFunction = Graph->Flags.UsedJitHashFunction;

    //
    // Copy the cycle counters and elapsed microseconds from the winning graph.
    //

    COPY_GRAPH_COUNTERS_FROM_GRAPH_TO_TABLE();

#ifdef PH_USE_CUDA
    Table->CuAddKeysElapsedMicroseconds.QuadPart =
        Graph->CuAddKeysElapsedMicroseconds.QuadPart;
    Table->CuIsAcyclicElapsedMicroseconds.QuadPart =
        Graph->CuIsAcyclicElapsedMicroseconds.QuadPart;
    Table->CuAssignElapsedMicroseconds.QuadPart =
        Graph->CuAssignElapsedMicroseconds.QuadPart;
#endif

    //
    // Note this graph as the one solved to the context.  This is used by the
    // save file work callback we dispatch below.
    //

    Context->SolvedContext = Graph;

    if (DebugCuda) {
        fprintf(stderr,
                "[Chm02] Context->SolvedContext set. MaxDepth=%u "
                "EmptyVertices=%u Collisions=%u\n",
                (unsigned)Graph->MaximumTraversalDepth,
                (unsigned)Graph->NumberOfEmptyVertices,
                (unsigned)Graph->Collisions);
    }

    //
    // CPU winners can be saved while verification runs. For CUDA winners,
    // defer save file work until after GPU verification completes and sets
    // VerifiedTableEvent.
    //

    if (!NoFileIo(Table)) {
        WaitForThreadpoolWorkCallbacks(Context->FileWork, FALSE);
        CHECK_ALL_PREPARE_ERRORS();
        if (!IsCuGraph(Graph)) {
            SUBMIT_SAVE_FILE_WORK();
        }

    } else {

        PGRAPH_INFO_ON_DISK NewGraphInfoOnDisk;

        if (DebugCuda) {
            fprintf(stderr,
                    "[Chm02] NoFileIo path entered. IsCuGraph=%u "
                    "AssignedElementSize=%u NumberOfTableElements=%llu\n",
                    (unsigned)IsCuGraph(Graph),
                    (unsigned)TableInfoOnDisk->AssignedElementSizeInBytes,
                    (unsigned long long)TableInfoOnDisk->NumberOfTableElements.QuadPart);
        }

        //
        // Normally, when we're performing file I/O, the save file work callback
        // for the info stream (SaveTableInfoStreamChm01()) is responsible for
        // writing the contents of Table->TableInfoOnDisk (which is currently
        // pointing to our local stack-allocated GraphInfoOnDisk structure) to
        // the info stream's base address, then allocating a new heap-backed
        // structure and copying everything over.  As we're not doing any file
        // I/O, we need to do this manually ourselves at this point.
        //
        // N.B. It might just be easier to allocate the structure from the heap
        //      up-front; something to investigate later perhaps.
        //

        NewGraphInfoOnDisk = (
            Allocator->Vtbl->Calloc(
                Allocator,
                1,
                sizeof(*NewGraphInfoOnDisk)
            )
        );

        if (!NewGraphInfoOnDisk) {
            Result = E_OUTOFMEMORY;
            goto Error;
        }

        CopyMemory(NewGraphInfoOnDisk,
                   GraphInfoOnDisk,
                   sizeof(*NewGraphInfoOnDisk));

        NewGraphInfoOnDisk->TableInfoOnDisk.NumberOfAttempts =
            Context->Attempts;
        NewGraphInfoOnDisk->TableInfoOnDisk.NumberOfFailedAttempts =
            Context->FailedAttempts;
        NewGraphInfoOnDisk->TableInfoOnDisk.NumberOfSolutionsFound =
            Context->FinishedCount;
        NewGraphInfoOnDisk->TableInfoOnDisk.NumberOfTableResizeEvents =
            Context->NumberOfTableResizeEvents;
        NewGraphInfoOnDisk->TableInfoOnDisk.TotalNumberOfAttemptsWithSmallerTableSizes =
            Context->TotalNumberOfAttemptsWithSmallerTableSizes;
        NewGraphInfoOnDisk->TableInfoOnDisk.InitialTableSize =
            Context->InitialTableSize;
        NewGraphInfoOnDisk->TableInfoOnDisk.ClosestWeCameToSolvingGraphWithSmallerTableSizes =
            Context->ClosestWeCameToSolvingGraphWithSmallerTableSizes;

        if (DebugCuda) {
            fprintf(stderr, "[Chm02] Copied GraphInfoOnDisk.\n");
        }

        //
        // Sanity check the first seed is not 0.
        //

        if (Graph->FirstSeed == 0) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(CreatePerfectHashTableImplChm02_GraphFirstSeedIs0, Result);
            PH_RAISE(Result);
        }

        //
        // Copy the seed data from the winning graph.
        //

        CopyMemory(&NewGraphInfoOnDisk->TableInfoOnDisk.FirstSeed,
                   &Graph->FirstSeed,
                   Graph->NumberOfSeeds * sizeof(Graph->FirstSeed));

        if (DebugCuda) {
            fprintf(stderr,
                    "[Chm02] Copied seeds. FirstSeed=%u NumberOfSeeds=%u\n",
                    (unsigned)Graph->FirstSeed,
                    (unsigned)Graph->NumberOfSeeds);
        }

        //
        // Switch the pointers.
        //

        Table->TableInfoOnDisk = &NewGraphInfoOnDisk->TableInfoOnDisk;

        //
        // Update state indicating table info has been heap-allocated.
        //

        Table->State.TableInfoOnDiskWasHeapAllocated = TRUE;

        if (!IsTableCreateOnly(Table)) {

            //
            // Perform the same logic for the table data.  Note that this is
            // a copy-and-paste directly from Chm01FileWorkTableFile.c; the
            // common logic should be abstracted out somewhere.
            //

            PVOID BaseAddress;
            LONGLONG SizeInBytes;
            BOOLEAN LargePagesForTableData;
            PRTL_TRY_LARGE_PAGE_VIRTUAL_ALLOC TryLargePageVirtualAlloc;

            //
            // Allocate and copy the table data to an in-memory copy so that the
            // table can be used after Create() completes successfully.  See the
            // comment in the SaveTableInfoStreamChm01() routine for more
            // information about why this is necessary.
            //

            LargePagesForTableData = (
                Table->TableCreateFlags.TryLargePagesForTableData == TRUE
            );

            SizeInBytes = (
                TableInfoOnDisk->NumberOfTableElements.QuadPart *
                TableInfoOnDisk->AssignedElementSizeInBytes
            );

            TryLargePageVirtualAlloc = Rtl->Vtbl->TryLargePageVirtualAlloc;
            BaseAddress = TryLargePageVirtualAlloc(Rtl,
                                                   NULL,
                                                   SizeInBytes,
                                                   MEM_RESERVE | MEM_COMMIT,
                                                   PAGE_READWRITE,
                                                   &LargePagesForTableData);

            Table->TableDataBaseAddress = BaseAddress;
            Table->TableDataSizeInBytes = SizeInBytes;

            if (DebugCuda) {
                fprintf(stderr,
                        "[Chm02] Allocated table data SizeInBytes=%lld "
                        "BaseAddress=%p\n",
                        (long long)SizeInBytes,
                        BaseAddress);
            }

            if (!BaseAddress) {
                Result = E_OUTOFMEMORY;
                goto Error;
            }

            //
            // Update state indicating table data has been heap-allocated.
            //

            Table->State.TableDataWasHeapAllocated = TRUE;

            //
            // Update flags with large page result for values array.
            //

            Table->Flags.TableDataUsesLargePages = LargePagesForTableData;

            //
            // Copy the table data over to the newly allocated buffer.
            //

            if (Table->State.UsingAssigned16 != FALSE &&
                !IsUsingAssigned16(Graph)) {
                ULONGLONG ElementIndex;
                const ULONGLONG ElementCount =
                    TableInfoOnDisk->NumberOfTableElements.QuadPart;
                PUSHORT Dest16 = (PUSHORT)Table->TableDataBaseAddress;
                for (ElementIndex = 0;
                     ElementIndex < ElementCount;
                     ElementIndex++) {
                    Dest16[ElementIndex] = (USHORT)Graph->Assigned[ElementIndex];
                }
            } else {
                CopyMemory(Table->TableDataBaseAddress,
                           Graph->Assigned,
                           SizeInBytes);
            }

            if (DebugCuda) {
                fprintf(stderr, "[Chm02] Copied table data from Graph->Assigned.\n");
            }

        }

    }

    //
    // Capture another round of cycles and performance counter values, then
    // continue with verification of the graph.
    //

    CONTEXT_START_TIMERS(Verify);

    if (DebugCuda) {
        fprintf(stderr, "[Chm02] About to call Graph->Verify().\n");
    }

    Result = Graph->Vtbl->Verify(Graph);
    if (Result == PH_S_GRAPH_VERIFICATION_SKIPPED) {
        Result = S_OK;
    }

    CONTEXT_END_TIMERS(Verify);
#ifdef PH_USE_CUDA
    Table->CuVerifyElapsedMicroseconds.QuadPart =
        Graph->CuVerifyElapsedMicroseconds.QuadPart;
#endif

    if (DebugCuda) {
        fprintf(stderr, "[Chm02] Verify result=0x%08x\n", (unsigned)Result);
    }

    //
    // Set the verified table event (regardless of whether or not we succeeded
    // in verification).  The save file work will be waiting upon it in order to
    // write the final timing details to the on-disk header.
    //

    if (!SetEvent(Context->VerifiedTableEvent)) {
        SYS_ERROR(SetEvent);
        Result = PH_E_SYSTEM_CALL_FAILED;
        goto Error;
    }

    if (DebugCuda) {
        fprintf(stderr, "[Chm02] VerifiedTableEvent signaled.\n");
    }

    if (FAILED(Result)) {
        Result = PH_E_TABLE_VERIFICATION_FAILED;
        goto Error;
    }

    if (NoFileIo(Table)) {
        if (DebugCuda) {
            fprintf(stderr, "[Chm02] NoFileIo exit after verify.\n");
        }
        goto End;
    }

    if (IsCuGraph(Graph)) {
        SUBMIT_SAVE_FILE_WORK();
    }

    //
    // Wait on the saved file events before returning.
    //

    WaitResult = WaitForMultipleObjects(ARRAYSIZE(SaveEvents),
                                        SaveEvents,
                                        WaitForAllEvents,
                                        INFINITE);

    if (WaitResult != WAIT_OBJECT_0) {
        SYS_ERROR(WaitForSingleObject);
        Result = PH_E_SYSTEM_CALL_FAILED;
        goto Error;
    }

    if (CtrlCPressed) {
        Result = PH_E_CTRL_C_PRESSED;
        goto Error;
    }

    //
    // Check all of the save file work error indicators.
    //

    CHECK_ALL_SAVE_ERRORS();

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    SetEvent(Context->ShutdownEvent);
    WaitForThreadpoolWorkCallbacks(Context->MainWork, TRUE);
    WaitForThreadpoolWorkCallbacks(Context->ConsoleWork, TRUE);
    SetThreadpoolTimer(Context->SolveTimeout, NULL, 0, 0);
    WaitForThreadpoolTimerCallbacks(Context->SolveTimeout, TRUE);
    WaitForThreadpoolWorkCallbacks(Context->FinishedWork, FALSE);
    ResetMainWorkList(Context);
    if (!NoFileIo(Table)) {
        // Drop canceled items after active callbacks finish, so rollback
        // callbacks consume only the newly submitted closes.
        WaitForThreadpoolWorkCallbacks(Context->FileWork, TRUE);
        ResetFileWorkList(Context);
    }

    //
    // Intentional follow-on to End.
    //

End:

    if (NoFileIo(Table)) {
        goto ReleaseGraphs;
    }

    //
    // Close all files.  If we weren't successful in finding a solution, pass
    // an end-of-file value of 0 to each Close() call, which will delete the
    // file.
    //

    if (Result != S_OK) {
        EndOfFile = &EmptyEndOfFile;
    } else {
        EndOfFile = NULL;
    }

#define EXPAND_AS_SUBMIT_CLOSE_FILE_WORK(               \
    Verb, VUpper, Name, Upper,                          \
    EofType, EofValue,                                  \
    Suffix, Extension, Stream, Base                     \
)                                                       \
    ASSERT(!NoFileIo(Table));                           \
    ZeroStructInline(Verb##Name);                       \
    Verb##Name.FileWorkId = FileWork##Verb##Name##Id;   \
    Verb##Name.EndOfFile = EndOfFile;                   \
    if (Result == S_OK ||                               \
        (Prepare##Name.FilePointer &&                   \
         *Prepare##Name.FilePointer)) {                 \
        InsertTailFileWork(Context, &Verb##Name.ListEntry); \
        SubmitThreadpoolWork(Context->FileWork);        \
    }

#define SUBMIT_CLOSE_FILE_WORK() \
    CLOSE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_SUBMIT_CLOSE_FILE_WORK)

    SUBMIT_CLOSE_FILE_WORK();

    WaitForThreadpoolWorkCallbacks(Context->FileWork, FALSE);

#define EXPAND_AS_CHECK_CLOSE_ERRORS(                                \
    Verb, VUpper, Name, Upper,                                       \
    EofType, EofValue,                                               \
    Suffix, Extension, Stream, Base                                  \
)                                                                    \
    if (Verb##Name.NumberOfErrors > 0) {                             \
        CloseResult = Verb##Name.LastResult;                         \
        if (CloseResult == S_OK || CloseResult == E_UNEXPECTED) {    \
            CloseResult = PH_E_ERROR_DURING_##VUpper##_##Upper;      \
        }                                                            \
        PH_ERROR(                                                    \
            CreatePerfectHashTableImplChm02_ErrorDuring##Verb##Name, \
            CloseResult                                              \
        );                                                           \
        CloseFileErrorCount++;                                       \
    }

#define CHECK_ALL_CLOSE_ERRORS() \
    CLOSE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_CHECK_CLOSE_ERRORS)

    CHECK_ALL_CLOSE_ERRORS();

    //
    // A close failure takes precedence over an informational solve result.
    //

    if (CloseFileErrorCount > 0 && SUCCEEDED(Result)) {
        Result = CloseResult;
    }

ReleaseGraphs:

    //
    // Convert the out-of-memory error codes into our equivalent info codes.
    //

    if (Result == E_OUTOFMEMORY) {
        Result = PH_I_OUT_OF_MEMORY;
    } else if (Result == PH_E_CUDA_OUT_OF_MEMORY) {
        Result = PH_I_CUDA_OUT_OF_MEMORY;
    }

    //
    // Clear stack-local GRAPH_INFO pointers on context-owned Chm02 graphs.
    // The graph instances themselves are cached on Context for reuse and
    // released during PerfectHashContextRundown while CUDA contexts remain live.
    //

    ClearChm02GraphStackInfoPointers(Context);

    //
    // Explicitly reset all events before returning.
    //

    Event = (PHANDLE)&Context->FirstEvent;
    NumberOfEvents = GetNumberOfContextEvents(Context);

    for (Index = 0; Index < NumberOfEvents; Index++, Event++) {

        if (!ResetEvent(*Event)) {
            SYS_ERROR(ResetEvent);
            if (Result == S_OK) {
                Result = PH_E_SYSTEM_CALL_FAILED;
            }
        }
    }

    //
    // Release the table's output path if applicable, and ensure no stack
    // pointers escape on failure.
    //

    Context->GraphInfoOnDisk = NULL;
    if (Table->TableInfoOnDisk == &GraphInfo.TableInfoOnDisk) {
        Table->TableInfoOnDisk = NULL;
    }

    RELEASE(Table->OutputPath);

    return Result;
}


//
// The entry point into the actual per-thread solving attempts is the following
// routine.
//

_Use_decl_annotations_
VOID
ProcessGraphCallbackChm02(
    PTP_CALLBACK_INSTANCE Instance,
    PPERFECT_HASH_CONTEXT Context,
    PLIST_ENTRY ListEntry
    )
/*++

Routine Description:

    This routine is the callback entry point for graph solving threads.  It
    will enter an infinite loop attempting to solve the graph; terminating
    only when the graph is solved or we detect another thread has solved it.

Arguments:

    Instance - Supplies a pointer to the callback instance for this invocation.

    Context - Supplies a pointer to the active context for the graph solving.

    ListEntry - Supplies a pointer to the list entry that was removed from the
        context's main work list head.  The list entry will be the address of
        Graph->ListEntry, and thus, the Graph address can be obtained via the
        following CONTAINING_RECORD() construct:

            Graph = CONTAINING_RECORD(ListEntry, GRAPH, ListEntry);


Return Value:

    None.

--*/
{
    PGRAPH Graph;
    HRESULT Result;
    PHANDLE Event;

    UNREFERENCED_PARAMETER(Instance);

    InterlockedIncrement(&Context->ActiveSolvingLoops);

    //
    // Resolve the graph from the list entry then enter the solving loop.
    //

    Graph = CONTAINING_RECORD(ListEntry, GRAPH, ListEntry);

    Result = Graph->Vtbl->EnterSolvingLoop(Graph);

    if (FAILED(Result)) {

        BOOLEAN PermissibleErrorCode;

        //
        // There are only a few permissible errors at this point.  If a
        // different error is encountered, raise a runtime exception.
        // (We can't return an error code as we're running in a threadpool
        // callback with a void return signature.)
        //

        PermissibleErrorCode = (
            Result == E_OUTOFMEMORY       ||
            Result == PH_E_NO_MORE_SEEDS  ||
            Result == PH_E_CTRL_C_PRESSED
        );

        if (!PermissibleErrorCode) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(ProcessGraphCallbackChm02_InvalidErrorCode, Result);
            PH_RAISE(Result);
        }
    }

    InterlockedDecrement(&Context->ActiveSolvingLoops);

    if (InterlockedDecrement(&Context->RemainingSolverLoops) == 0) {

        //
        // We're the last graph; if the finished count indicates no solutions
        // were found, signal FailedEvent.  Otherwise, signal SucceededEvent.
        // This ensures we always unwait our parent thread's solving loop.
        //
        // N.B. There are numerous scenarios where this is a superfluous call,
        //      as a terminating event (i.e. shutdown, low-memory etc) may have
        //      already been set.  The effort required to distinguish this
        //      situation and avoid setting the event is not warranted
        //      (especially considering setting the event superfluously is
        //      harmless).
        //

        if (Context->FinishedCount == 0) {
            Event = &Context->FailedEvent;
        } else {
            Event = &Context->SucceededEvent;
        }

        if (!SetEvent(*Event)) {
            SYS_ERROR(SetEvent);
        }

        SetStopSolving(Context);
    }
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

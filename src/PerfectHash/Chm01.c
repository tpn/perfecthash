/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Chm01.c

Abstract:

    This module implements the CHM perfect hash table algorithm.

--*/

#include "stdafx.h"
#include "Chm01.h"
#include "Chm01Private.h"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include "PerfectHashOnlineJitPrivate.h"

#ifdef PH_COMPAT
#error This file is Windows only.
#endif


_Use_decl_annotations_
HRESULT
CreatePerfectHashTableImplChm01(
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

    PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED - All first-winner attempts failed.

    PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS - No worker could
        allocate a graph.

    PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION - No solution was found.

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
    PRTL Rtl;
    PRNG Rng;
    USHORT Index;
    PULONG Keys;
    PGRAPH *Graphs = NULL;
    PGRAPH Graph;
    BOOLEAN Success;
    BOOLEAN LimitConcurrency;
    BOOLEAN FileWorkStarted = FALSE;
    ULONGLONG SolveDeadline = 0;
    ULONG ReferenceCount;
    ULONG NumberOfEvents;
    HRESULT Result = S_OK;
    HRESULT CloseResult = S_OK;
    ULONG WaitResult;
    GRAPH_INFO Info;
    PALLOCATOR Allocator;
    PHANDLE Event;
    ULONG Concurrency;
    ULONG NumberOfGraphs;
    PLIST_ENTRY ListEntry;
    ULONG CloseFileErrorCount = 0;
    ULONG NumberOfSeedsRequired;
    ULONG NumberOfSeedsAvailable;
    GRAPH_INFO_ON_DISK GraphInfo;
    PGRAPH_INFO_ON_DISK GraphInfoOnDisk;
    PTABLE_INFO_ON_DISK TableInfoOnDisk;
    PPERFECT_HASH_CONTEXT Context;
    BOOL WaitForAllEvents = TRUE;
    PPERFECT_HASH_TLS_CONTEXT TlsContext;
    PERFECT_HASH_TLS_CONTEXT LocalTlsContext;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    LARGE_INTEGER EmptyEndOfFile = { 0 };
    PLARGE_INTEGER EndOfFile;

    HANDLE Events[5];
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

    Context = Table->Context;
    Concurrency = PhChm01Concurrency(Context, Table->Keys);

    //
    // If a non-zero value is supplied for predicted attempts, and the value is
    // less than the maximum concurrency, and we've been asked to limit max
    // concurrency, toggle the LimitConcurrency boolean.  This limits the number
    // of concurrent graph launches such that it won't exceed the predicted
    // number of attempts.
    //

    LimitConcurrency = (
        Table->PriorPredictedAttempts > 0 &&
        TableCreateFlags.TryUsePredictedAttemptsToLimitMaxConcurrency != FALSE
    );

    if (LimitConcurrency) {
        Concurrency = min(Concurrency, Table->PriorPredictedAttempts);
    }

    if (FirstSolvedGraphWins(Context)) {
        NumberOfGraphs = Concurrency;
    } else {

        //
        // We add 1 to the maximum concurrency in order to account for a spare
        // graph that doesn't actively participate in solving, but can be used
        // by a worker thread when it discovers a graph that is classed as the
        // "best" by the RegisterSolvedGraph() routine.
        //

        NumberOfGraphs = Concurrency + 1;
        if (NumberOfGraphs == 0) {
            return E_INVALIDARG;
        }
    }

    //
    // The prepare and save events are last in the context.  A solve with
    // no file work can skip them in both reset loops.  Set the count here
    // as early failures can reach cleanup before the first reset.
    //

    NumberOfEvents = GetNumberOfContextEvents(Context);
    if (NoFileIo(Table)) {
        NumberOfEvents -= TOTAL_NUMBER_OF_FILE_EVENTS;
    }

    //
    // Initialize event arrays.
    //

    Events[0] = Context->SucceededEvent;
    Events[1] = Context->CompletedEvent;
    Events[2] = Context->ShutdownEvent;
    Events[3] = Context->FailedEvent;
    Events[4] = Context->LowMemoryEvent;

#define EXPAND_AS_ASSIGN_EVENT(                     \
    Verb, VUpper, Name, Upper,                      \
    EofType, EofValue,                              \
    Suffix, Extension, Stream, Base                 \
)                                                   \
    *Verb##Event++ = Context->Verb##d##Name##Event;

    PREPARE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_ASSIGN_EVENT);
    SAVE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_ASSIGN_EVENT);

    //
    // Initialize aliases.
    //

    Rtl = Table->Rtl;
    Keys = (PULONG)Table->Keys->KeyArrayBaseAddress;
    Allocator = Table->Allocator;
    GraphInfoOnDisk = Context->GraphInfoOnDisk = &GraphInfo;
    TableInfoOnDisk = Table->TableInfoOnDisk = &GraphInfo.TableInfoOnDisk;

    ASSERT(
        Context->FinishedWorkList->Vtbl->IsEmpty(Context->FinishedWorkList)
    );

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

    Result = PrepareGraphInfoChm01(Table, &Info);
    if (FAILED(Result)) {
        PH_ERROR(CreatePerfectHashTableImplChm01_PrepareFirstGraphInfo, Result);
        goto Error;
    }

    //
    // Allocate space for an array of pointers to graph instances.
    //

    Graphs = (PGRAPH *)(
        Allocator->Vtbl->Calloc(
            Allocator,
            NumberOfGraphs,
            sizeof(Graph)
        )
    );

    if (!Graphs) {
        Result = PH_I_OUT_OF_MEMORY;
        goto Error;
    }

    //
    // We want each graph instance to have its own isolated Allocator instance
    // rather than a reference to the global (singleton) instance that is shared
    // amongst all components by default.
    //
    // There are three reasons for this.  First, it allows us to request memory
    // with the flag HEAP_NO_SERIALIZE, which avoids a small synchronization
    // penalty.  Second, it improves the usability of heap debugging tools (like
    // gflags).  Third, it allows us to release all allocations by destroying
    // the underlying heap handle (versus having to free each one individually).
    //
    // We communicate this desire to the COM component creation scaffolding by
    // way of the TLS context, which allows us to toggle a flag that disables
    // the global component override functionality for the Allocator interface,
    // as well as specify custom flags and a minimum size to HeapCreate().
    //
    // So, we now obtain the active TLS context, using our local stack-allocated
    // one if need be, toggle the disable global allocator component flag, and
    // fill out the heap create flags and minimum size (based off the total
    // allocation size calculated by the PrepareGraphInfoChm01() routine above).
    //

    TlsContext = PerfectHashTlsGetOrSetContext(&LocalTlsContext);

    ASSERT(!TlsContext->Flags.DisableGlobalAllocatorComponent);
    ASSERT(!TlsContext->Flags.CustomAllocatorDetailsPresent);
    ASSERT(!TlsContext->HeapCreateFlags);
    ASSERT(!TlsContext->HeapMinimumSize);

    TlsContextDisableGlobalAllocator(TlsContext);
    TlsContext->Flags.CustomAllocatorDetailsPresent = TRUE;
    TlsContext->HeapCreateFlags = HEAP_NO_SERIALIZE;
    TlsContext->HeapMinimumSize = (ULONG_PTR)Info.AllocSize;

    //
    // Make sure we haven't overflowed MAX_ULONG.  This should be caught
    // earlier when preparing the graph info.
    //

    if ((ULONGLONG)TlsContext->HeapMinimumSize != Info.AllocSize) {
        PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
    }

    //
    // Copy the table create flags into the TLS context as well; they are now
    // used by GraphInitialize() to tweak vtbl construction.
    //

    TlsContext->TableCreateFlags.AsULongLong = TableCreateFlags.AsULongLong;

    //
    // ....and, many years later, we find ourselves in the position of wanting
    // to access the table's hash function from within GraphInitialize() as
    // well, so, we just stash the table pointer in the TLS context now too.
    // This is a bit sloppy; we don't need TableCreateFlags if we're storing
    // a pointer to the table directly.  Future refactoring opportunity.
    //

    TlsContext->Table = Table;

    //
    // Create graph instances and capture the resulting pointer in the array
    // we just allocated above.
    //

    for (Index = 0; Index < NumberOfGraphs; Index++) {

        Result = Table->Vtbl->CreateInstance(Table,
                                             NULL,
                                             &IID_PERFECT_HASH_GRAPH,
                                             (PVOID *)&Graph);

        if (FAILED(Result)) {

            //
            // Suppress logging for out-of-memory errors (as we communicate
            // memory issues back to the caller via informational return codes).
            //

            if (Result != E_OUTOFMEMORY) {
                PH_ERROR(CreatePerfectHashTableImplChm01_CreateGraph, Result);
            }

            //
            // N.B. We 'break' instead of 'goto Error' here like we normally
            //      do in order for the TLS context cleanup logic following
            //      this routine to run.
            //

            break;
        }

        //
        // Verify the uniqueness of our graph allocator and underlying handle.
        //

#ifdef PH_WINDOWS
        ASSERT(Graph->Allocator != Table->Allocator);

        //
        // Only the built-in Calloc above requires a private HeapHandle.
        // A caller-provided allocator exposes only the public vtable.
        //

        if (Table->Allocator->Vtbl->Calloc == AllocatorCalloc) {
            ASSERT(Graph->Allocator->HeapHandle != Table->Allocator->HeapHandle);
        }
#endif

        //
        // Verify the Rtl instance was global.
        //

        ASSERT(Graph->Rtl == Table->Rtl);

        //
        // Copy relevant flags over, then save the graph instance in the array.
        //

        Graph->Flags.SkipVerification = (
            TableCreateFlags.SkipGraphVerification != FALSE
        );

        Graph->Flags.WantsWriteCombiningForVertexPairsArray = (
            TableCreateFlags.EnableWriteCombineForVertexPairs != FALSE
        );

        Graph->Flags.RemoveWriteCombineAfterSuccessfulHashKeys = (
            TableCreateFlags.RemoveWriteCombineAfterSuccessfulHashKeys != FALSE
        );

        Graph->Index = Index;
        Graphs[Index] = Graph;
    }

    //
    // Restore all the values we mutated, then potentially clear the TLS context
    // if our local stack-allocated version was used.  Then, check the result
    // and jump to our error handling block if it indicates failure.
    //

    TlsContextEnableGlobalAllocator(TlsContext);
    TlsContext->Flags.CustomAllocatorDetailsPresent = FALSE;
    TlsContext->HeapCreateFlags = 0;
    TlsContext->HeapMinimumSize = 0;
    TlsContext->Table = NULL;

    PerfectHashTlsClearContextIfActive(&LocalTlsContext);

    if (FAILED(Result)) {
        goto Error;
    }

    Event = (PHANDLE)&Context->FirstEvent;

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

    //
    // Set the context's main work and console callbacks to our worker routines,
    // and the algo context to our graph info structure.
    //

    Context->MainWorkCallback = ProcessGraphCallbackChm01;
    Context->ConsoleWorkCallback = ProcessConsoleCallbackChm01;
    Context->AlgorithmContext = &Info;

    //
    // Set the context's file work callback to our worker routine.
    //

    Context->FileWorkCallback = FileWorkCallbackChm01;

    if (!NoFileIo(Table)) {

        Result = PrepareTableOutputDirectory(Table);
        if (FAILED(Result)) {
            PH_ERROR(PrepareTableOutputDirectory, Result);
            goto Error;
        }
    }

    // Keep one deadline for the entire solve.
    if (Table->MaxSolveTimeInSeconds > 0) {
        SolveDeadline = GetTickCount64() +
            (ULONGLONG)Table->MaxSolveTimeInSeconds * 1000;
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

#define SUBMIT_PREPARE_FILE_WORK()                            \
    PREPARE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_SUBMIT_FILE_WORK)

#define SUBMIT_SAVE_FILE_WORK()                            \
    SAVE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_SUBMIT_FILE_WORK)

    ASSERT(Context->FileWorkList->Vtbl->IsEmpty(Context->FileWorkList));

    if (!NoFileIo(Table)) {
        FileWorkStarted = TRUE;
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
    // Only CLI contexts have a console buffer. They can still report
    // progress when stdin is redirected.
    //

    if (Context->ConsoleBuffer) {
        SubmitThreadpoolWork(Context->ConsoleWork);
    }

    //
    // For each graph instance, set the graph info, and, if we haven't reached
    // the concurrency limit, append the graph to the context work list and
    // submit threadpool work for it (to begin graph solving).
    //

    ASSERT(Context->MainWorkList->Vtbl->IsEmpty(Context->MainWorkList));
    ASSERT(Context->FinishedWorkList->Vtbl->IsEmpty(Context->FinishedWorkList));

    if (FirstSolvedGraphWins(Context)) {
        ASSERT(NumberOfGraphs == Concurrency);
    } else {
        ASSERT(NumberOfGraphs - 1 == Concurrency);
    }

    for (Index = 0; Index < NumberOfGraphs; Index++) {

        Graph = Graphs[Index];

        AcquireGraphLockExclusive(Graph);
        Result = Graph->Vtbl->SetInfo(Graph, &Info);
        ReleaseGraphLockExclusive(Graph);

        if (FAILED(Result)) {
            PH_ERROR(GraphSetInfo, Result);
            goto Error;
        }

        Graph->Flags.IsInfoLoaded = FALSE;

        if (!FirstSolvedGraphWins(Context) && Index == 0) {

            //
            // This is our first graph, which is marked as the "spare" graph.
            // If a worker thread finds the best graph, it will swap its graph
            // for this spare one, such that it can continue looking for new
            // solutions.
            //

            Graph->Flags.IsSpare = TRUE;

            //
            // Context->SpareGraph is _Guarded_by_(BestGraphCriticalSection).
            // We know that no worker threads will be running at this point;
            // inform SAL accordingly by suppressing the concurrency warnings.
            //

            _Benign_race_begin_
            Context->SpareGraph = Graph;
            _Benign_race_end_

        } else {
            Graph->Flags.IsSpare = FALSE;
            InitializeListHead(&Graph->ListEntry);
            InsertTailMainWork(Context, &Graph->ListEntry);
        }

    }

    // Finish all graph and timing initialization before arming the deadline.
    // No solver callbacks have been submitted yet, so an expired startup
    // budget cannot discard a solution. Never clear StopSolving afterward.
    if (Table->MaxSolveTimeInSeconds > 0) {
        ULONGLONG Now = GetTickCount64();
        FILETIME64 DueTime;

        if (Now >= SolveDeadline) {
            SetStopSolving(Context);
            Result = PH_I_SOLVE_TIMEOUT_EXPIRED;
            goto CheckPreparation;
        }
        DueTime.AsULongLong = (ULONGLONG)(
            -(LONGLONG)((SolveDeadline - Now) * 10000)
        );
        SetThreadpoolTimer(Context->SolveTimeout, &DueTime.AsFileTime, 0, 0);
    }

    Context->SolveDeadlineMilliseconds = SolveDeadline;

    // Release solver work only after startup is ready and the timer is armed.
    // If the deadline expires during submission, workers observe StopSolving
    // and the normal completion path preserves any solution already found.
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

    if (WaitResult == WAIT_OBJECT_0+4) {
        InterlockedIncrement(&Context->LowMemoryObserved);

        //
        // Cancel queued graph allocations before waiting on file I/O.
        //

        WaitForThreadpoolWorkCallbacks(Context->MainWork, TRUE);
        Result = PH_I_LOW_MEMORY;
        goto CheckPreparation;
    }

    //
    // Another worker's solution can wake us while a system
    // RNG call is still in flight. Drain the callbacks before reading the
    // worker result, as in Chm02.
    //

    WaitForThreadpoolWorkCallbacks(Context->MainWork, TRUE);
    WaitForThreadpoolWorkCallbacks(Context->ConsoleWork, TRUE);
    SetThreadpoolTimer(Context->SolveTimeout, NULL, 0, 0);
    WaitForThreadpoolTimerCallbacks(Context->SolveTimeout, TRUE);
    WaitForThreadpoolWorkCallbacks(Context->FinishedWork, FALSE);

    Result = READ_CHM02_WORKER_ERROR(Context);
    if (FAILED(Result)) {
        goto Error;
    }

    Success = (Context->FinishedCount > 0);

    if (!Success && !CtrlCPressed) {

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

            if (Chm01SolveTimedOut(Context)) {
                Result = PH_I_SOLVE_TIMEOUT_EXPIRED;
            } else if (Context->State.AllGraphsFailedMemoryAllocation) {
                Result = PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS;
            } else if (FirstSolvedGraphWins(Context) &&
                       Context->FailedAttempts >= Context->MaxSolveAttempts) {
                Result = PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED;
            } else {
                Result = PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION;
            }

        } else if (ShutdownEventSet) {

            Result = PH_I_CREATE_TABLE_ROUTINE_RECEIVED_SHUTDOWN_EVENT;
        }

        ASSERT(StopSolving(Context));

        //
        // File preparation may still be in progress.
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

    if (CtrlCPressed) {
        Result = PH_E_CTRL_C_PRESSED;
        goto Error;
    }

    ASSERT(Context->FinishedCount > 0);

    //
    // Workers have drained. Publish the same winner to the final console
    // report and the verification and save callbacks.
    //

    if (Context->BestGraphShortlistCount) {
        EnterCriticalSection(&Context->BestGraphCriticalSection);
        Result = GraphTuneBestGraph(&Context->BestGraph, NumberOfGraphs, Graphs);
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
        if (FAILED(Result)) {
            PH_ERROR(GraphTuneBestGraph, Result);
            goto Error;
        }
    }

    if (!TableCreateFlags.Quiet) {
        Result = PrintCurrentContextStatsChm01(Context);
        if (FAILED(Result)) {
            PH_ERROR(PrintCurrentContextStatsChm01, Result);
            goto Error;
        }
    }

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

    } else {

        EnterCriticalSection(&Context->BestGraphCriticalSection);
        Graph = Context->BestGraph;
        Context->BestGraph = NULL;
        LeaveCriticalSection(&Context->BestGraphCriticalSection);

        ASSERT(Graph != NULL);
        GraphCompleteEndpointPageCoverage(Graph);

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
    // collisions during assignment before releasing the winning graph.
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

    //
    // Capture whether optimized AVX versions of various functions were used.
    //

    Table->Flags.UsedAvx2HashFunction = Graph->Flags.UsedAvx2HashFunction;
    Table->Flags.UsedAvx512HashFunction = Graph->Flags.UsedAvx512HashFunction;
    Table->Flags.UsedNeonHashFunction = Graph->Flags.UsedNeonHashFunction;
    Table->Flags.UsedJitHashFunction = Graph->Flags.UsedJitHashFunction;
    Table->Flags.UsedAvx2MemoryCoverageFunction =
        Graph->Flags.UsedAvx2MemoryCoverageFunction;

    //
    // Copy the cycle counters and elapsed microseconds from the winning graph.
    //

    COPY_GRAPH_COUNTERS_FROM_GRAPH_TO_TABLE();

    //
    // Capture RNG details from the winning graph if the RNG used was not the
    // System one.
    //

    if (Context->RngId != PerfectHashRngSystemId) {
        Table->RngSeed = Graph->Rng->Seed;
        Table->RngSubsequence = Graph->Rng->Subsequence;
        Table->RngOffset = Graph->Rng->Offset;

        Rng = Graph->Rng;
        Result = Rng->Vtbl->GetCurrentOffset(Rng, &Table->RngCurrentOffset);
        if (FAILED(Result)) {
            PH_ERROR(CreatePerfectHashTableImplChm01_RngGetCurrentOffset,
                     Result);
            goto Error;
        }
    }

    //
    // Calculate the solve duration, solutions found ratio, and predicted
    // attempts.
    //

    Table->SolveDurationInSeconds = (DOUBLE)(
        ((DOUBLE)Context->SolveElapsedMicroseconds.QuadPart) /
        ((DOUBLE)1e6)
    );

    Table->SolutionsFoundRatio = (DOUBLE)(
        ((DOUBLE)Context->FinishedCount) /
        ((DOUBLE)Context->Attempts)
    );

    Result = CalculatePredictedAttempts(Table->SolutionsFoundRatio,
                                        &Table->PredictedAttempts);
    if (FAILED(Result)) {
        PH_ERROR(CreatePerfectHashTableImplChm01_CalculatePredictedAttempts,
                 Result);
        goto Error;
    }

    //
    // Note this graph as the one solved to the context.  This is used by the
    // save file work callback we dispatch below.
    //

    Context->SolvedContext = Graph;

    //
    // Graphs always pass verification in normal circumstances.  The only time
    // they don't is if there's an internal bug in our code.  So, knowing that
    // the graph is probably correct, we can dispatch the file work required to
    // save it to disk to the file work threadpool whilst we verify it has been
    // solved correctly.
    //

    if (!NoFileIo(Table)) {

        //
        // A failed preparation can leave a file without a mapping.
        // Check every preparation before granting writers access.
        //

        WaitForThreadpoolWorkCallbacks(Context->FileWork, FALSE);
        CHECK_ALL_PREPARE_ERRORS();
        SUBMIT_SAVE_FILE_WORK();

    } else {

        PGRAPH_INFO_ON_DISK NewGraphInfoOnDisk;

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

        //
        // Sanity check the first seed is not 0.
        //

        if (Graph->FirstSeed == 0) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(CreatePerfectHashTableImplChm01_GraphFirstSeedIs0, Result);
            PH_RAISE(Result);
        }

        //
        // Copy the seed data from the winning graph.
        //

        CopyMemory(&NewGraphInfoOnDisk->TableInfoOnDisk.FirstSeed,
                   &Graph->FirstSeed,
                   Graph->NumberOfSeeds * sizeof(Graph->FirstSeed));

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

            //
            // Retain the winning graph's table for lookup after Create.
            //

            SizeInBytes = (
                TableInfoOnDisk->NumberOfTableElements.QuadPart *
                TableInfoOnDisk->AssignedElementSizeInBytes
            );

            BaseAddress = PhAllocateChm01TableData(Table,
                                                   SizeInBytes,
                                                   &LargePagesForTableData);

            Table->TableDataBaseAddress = BaseAddress;
            Table->TableDataSizeInBytes = SizeInBytes;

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

        }

    }

    //
    // Capture another round of cycles and performance counter values, then
    // continue with verification of the graph.
    //

    CONTEXT_START_TIMERS(Verify);

    Result = Graph->Vtbl->Verify(Graph);
    if (Result == PH_S_GRAPH_VERIFICATION_SKIPPED) {
        Result = S_OK;
    }

    CONTEXT_END_TIMERS(Verify);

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

    if (FAILED(Result)) {
        Result = PH_E_TABLE_VERIFICATION_FAILED;
        goto Error;
    }

    if (NoFileIo(Table)) {
        goto End;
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

CheckPreparation:

    //
    // A timeout during startup or a low-memory notification can stop
    // the solve while files are being prepared. Report a preparation
    // failure before returning an informational status.
    //

    if (!NoFileIo(Table)) {
        WaitForThreadpoolWorkCallbacks(Context->FileWork, FALSE);
        CHECK_ALL_PREPARE_ERRORS();
    }

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    SetEvent(Context->ShutdownEvent);
    WaitForThreadpoolWorkCallbacks(Context->MainWork, TRUE);
    ResetMainWorkList(Context);
    WaitForThreadpoolWorkCallbacks(Context->ConsoleWork, TRUE);
    SetThreadpoolTimer(Context->SolveTimeout, NULL, 0, 0);
    WaitForThreadpoolTimerCallbacks(Context->SolveTimeout, TRUE);
    WaitForThreadpoolWorkCallbacks(Context->FinishedWork, FALSE);
    if (!NoFileIo(Table)) {
        WaitForThreadpoolWorkCallbacks(Context->FileWork, FALSE);
    }

    //
    // Intentional follow-on to End.
    //

End:

    if (Result == E_OUTOFMEMORY) {

        //
        // Convert the out-of-memory error code into our equivalent info code.
        //

        Result = PH_I_OUT_OF_MEMORY;
    }

    if (!FileWorkStarted) {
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
    InsertTailFileWork(Context, &Verb##Name.ListEntry); \
    SubmitThreadpoolWork(Context->FileWork);

#define SUBMIT_CLOSE_FILE_WORK()                                  \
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
            CreatePerfectHashTableImplChm01_ErrorDuring##Verb##Name, \
            CloseResult                                              \
        );                                                           \
        CloseFileErrorCount++;                                       \
    }

#define CHECK_ALL_CLOSE_ERRORS()                              \
    CLOSE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_CHECK_CLOSE_ERRORS)

    CHECK_ALL_CLOSE_ERRORS();

    //
    // Just use whatever the last close file error was for our return value if
    // we encountered any errors.
    //

    if (CloseFileErrorCount > 0) {
        Result = CloseResult;
    }

ReleaseGraphs:

    if (Graphs) {

        //
        // Walk the array of graph instances and release each one (assuming it
        // is not NULL), then free the array buffer.
        //

        for (Index = 0; Index < NumberOfGraphs; Index++) {

            Graph = Graphs[Index];

            if (Graph) {

                ReferenceCount = Graph->Vtbl->Release(Graph);

                //
                // Invariant check: reference count should always be 0 here.
                //

                if (ReferenceCount != 0) {
                    Result = PH_E_INVARIANT_CHECK_FAILED;
                    PH_ERROR(GraphReferenceCountNotZero, Result);
                    PH_RAISE(Result);
                }

                Graphs[Index] = NULL;
            }
        }

        Allocator->Vtbl->FreePointer(Allocator, (PVOID *)&Graphs);
    }

    //
    // Reset the same set of events on success and failure.
    //

    Event = (PHANDLE)&Context->FirstEvent;

    for (Index = 0; Index < NumberOfEvents; Index++, Event++) {

        if (!ResetEvent(*Event)) {
            SYS_ERROR(ResetEvent);
            if (Result == S_OK) {
                Result = PH_E_SYSTEM_CALL_FAILED;
            }
        }
    }

    //
    // Ensure no stack pointers escape on failure.
    //

    Context->GraphInfoOnDisk = NULL;
    if (Table->TableInfoOnDisk == &GraphInfo.TableInfoOnDisk) {
        Table->TableInfoOnDisk = NULL;
    }

    return Result;
}


//
// The entry point into the actual per-thread solving attempts is the following
// routine.
//

_Use_decl_annotations_
VOID
ProcessGraphCallbackChm01(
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

    // A relative timer may be armed late if its submitting thread is paused.
    // Keep the original monotonic deadline authoritative before LoadInfo can
    // allocate memory, and do not let already-published timeouts allocate.
    if (Chm01SolveTimedOut(Context)) {
        SetEvent(Context->SolveTimeoutExpiredEvent);
        SetStopSolving(Context);
    }

    if (CtrlCPressed) {
        SetStopSolving(Context);
    }

    //
    // A peer can also stop the solve while this worker is queued.
    //

    if (StopSolving(Context)) {
        goto SolverFinished;
    }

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
            Result == E_OUTOFMEMORY      ||
            Result == PH_E_NO_MORE_SEEDS
        );

        if (Result == PH_E_FAILED_TO_GENERATE_RANDOM_BYTES) {
            InterlockedCompareExchange(&Context->Chm02WorkerError, Result, S_OK);
            SetStopSolving(Context);
        } else if (!PermissibleErrorCode) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(ProcessGraphCallbackChm01_InvalidErrorCode, Result);
            PH_RAISE(Result);
        }
    }

SolverFinished:

    InterlockedDecrement(&Context->ActiveSolvingLoops);

    if (InterlockedDecrement(&Context->RemainingSolverLoops) == 0) {
        PhFinishChm01Attempts(Context);
        Event = (Context->FinishedCount ?
                 &Context->SucceededEvent : &Context->FailedEvent);
        SetStopSolving(Context);
        if (!SetEvent(*Event)) {
            SYS_ERROR(SetEvent);
        }
    }

}

//
// Local file times can move backwards. The solver can also publish a
// newer winner between sampling the clock and taking the graph snapshot.
//

static
ULONGLONG
ElapsedFileTimeChm01(
    _In_ ULONGLONG Start,
    _In_ ULONGLONG End
    )
{
    return (End > Start ? End - Start : 0);
}

static
VOID
PrintCallbackModeChm01(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    static const STRING Names[FunctionHookModeCount] = {
        RTL_CONSTANT_STRING("PerfectHash"),
        RTL_CONSTANT_STRING("Bsearch"),
        RTL_CONSTANT_STRING("BsearchBranchless"),
        RTL_CONSTANT_STRING("LinearScan")
    };
    PCHAR Output;
    DWORD BytesWritten;

    if (!Context->State.HasFunctionHooking ||
        !Context->ConsoleBuffer || !IsValidHandle(Context->OutputHandle)) {
        return;
    }

    Output = Context->ConsoleBuffer;
    OUTPUT_RAW("[m] Cycle callback mode (");
    if (!Context->IsFunctionEntryCallbackEnabled()) {
        OUTPUT_RAW("off");
    } else if (Context->CallbackMode < FunctionHookModeCount) {
        OUTPUT_STRING(&Names[Context->CallbackMode]);
    } else {
        OUTPUT_RAW("custom");
    }
    OUTPUT_RAW(")\n");

    if (!WriteFile(Context->OutputHandle,
                   Context->ConsoleBuffer,
                   (DWORD)(Output - Context->ConsoleBuffer),
                   &BytesWritten,
                   NULL)) {
        SYS_ERROR(WriteFile);
    }
}

_Must_inspect_result_
_Success_(return >= 0)
HRESULT
PrintCurrentContextStatsChm01(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
/*++

Routine Description:

    This routine constructs a textual representation of the current context's
    solving status and then prints it to stdout.

Arguments:

    Context - Supplies a pointer to the active context.

Return Value:

    S_OK on success, an appropriate error code otherwise.

--*/
{
    LONG Chars;
    BOOL Success;
    PCHAR Output;
    PGRAPH Graph;
    GRAPH Snapshot;
    PCHAR Buffer;
    HRESULT Result;
    HANDLE OutputHandle;
    FILETIME64 FileTime;
    SYSTEMTIME LocalTime;
    ULONG PredictedAttempts;
    ULARGE_INTEGER Duration;
    LONGLONG CurrentAttempts;
    DOUBLE AttemptsPerSecond;
    DOUBLE DurationInSeconds;
    ULONGLONG GraphSizeInBytes = 0;
    DOUBLE CurrentAttemptsPerSecond;
    DOUBLE CurrentDurationInSeconds;
    PFILETIME64 TableFileTime;
    DOUBLE SolutionsFoundRatio;
    ULONGLONG BufferSizeInBytes;
    ULARGE_INTEGER BytesWritten;
    DOUBLE SecondsUntilNextSolve;
    UNICODE_STRING DurationString;
    WCHAR DurationBuffer[80] = { 0, };
    PASSIGNED_MEMORY_COVERAGE Coverage;
    PASSIGNED16_MEMORY_COVERAGE Coverage16;
    UNICODE_STRING SolvedDurationString;
    ULARGE_INTEGER DurationSinceLastBest;
    WCHAR SolvedDurationBuffer[80] = { 0, };
    LARGE_INTEGER PredictedAttemptsRemaining;
    UNICODE_STRING DurationSinceLastBestString;
    WCHAR DurationSinceLastBestBuffer[80] = { 0, };
    DOUBLE VertexCollisionToCyclicGraphFailureRatio;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    CONST WCHAR FormatString[] = L"h' hours, 'm' mins, 's 'secs'";

#define CONTEXT_STATS_TABLE(ENTRY)                             \
    ENTRY(                                                     \
        "Hash Function Name:                                ", \
        HashFunctionNames[Context->HashFunctionId],            \
        OUTPUT_UNICODE_STRING_FAST                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Keys File Name:                                    ", \
        &Context->Table->Keys->File->Path->FileName,           \
        OUTPUT_UNICODE_STRING_FAST                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Number of Keys:                                    ", \
        Context->Table->Keys->NumberOfKeys.QuadPart,           \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Keys to Edges Ratio:                               ", \
        Context->Table->KeysToEdgesRatio,                      \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Duration:                                          ", \
        &DurationString,                                       \
        OUTPUT_UNICODE_STRING_FAST                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Duration Since Last Best Graph:                    ", \
        &DurationSinceLastBestString,                          \
        OUTPUT_UNICODE_STRING_FAST                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Attempts:                                          ", \
        Context->Attempts,                                     \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Attempts Per Second:                               ", \
        AttemptsPerSecond,                                     \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Current Attempts:                                  ", \
        CurrentAttempts,                                       \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Current Attempts Per Second:                       ", \
        CurrentAttemptsPerSecond,                              \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Successful Attempts:                               ", \
        Context->FinishedCount,                                \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Failed Attempts:                                   ", \
        Context->FailedAttempts,                               \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "First Attempt Solved:                              ", \
        Context->FirstAttemptSolved,                           \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Most Recent Attempt Solved:                        ", \
        Context->MostRecentSolvedAttempt,                      \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Predicted Attempts to Solve:                       ", \
        PredictedAttempts,                                     \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Predicted Attempts Remaining until next Solve:     ", \
        PredictedAttemptsRemaining.QuadPart,                   \
        OUTPUT_SIGNED_INT                                      \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Estimated Seconds until next Solve:                ", \
        SecondsUntilNextSolve,                                 \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "New Best Graph Count:                              ", \
        Context->NewBestGraphCount,                            \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Equal Best Graph Count:                            ", \
        Context->EqualBestGraphCount,                          \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Solutions Found Ratio:                             ", \
        SolutionsFoundRatio,                                   \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Vertex Collision Failures:                         ", \
        Context->VertexCollisionFailures,                      \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Warp Vertex Collision Failures:                    ", \
        Context->WarpVertexCollisionFailures,                  \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Cyclic Graph Failures:                             ", \
        Context->CyclicGraphFailures,                          \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Vertex Collision to Cyclic Graph Failure Ratio:    ", \
        VertexCollisionToCyclicGraphFailureRatio,              \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "GPU<->CPU AddKeys Mismatches                       ", \
        Context->GpuAddKeysSuccessButCpuAddKeysFailures,       \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "GPU<->CPU IsAcyclic Mismatches                     ", \
        Context->GpuIsAcyclicButCpuIsCyclicFailures,           \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "GPU<->CPU AddKeys Successes                        ", \
        Context->GpuAndCpuAddKeysSuccess,                      \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "GPU<->CPU IsAcyclic Successes                      ", \
        Context->GpuAndCpuIsAcyclicSuccess,                    \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "Highest Deleted Edges Count:                       ", \
        Context->HighestDeletedEdgesCount,                     \
        OUTPUT_INT                                             \
    )                                                          \


#define CONTEXT_STATS_BEST_GRAPH_TABLE(ENTRY)                  \
    ENTRY(                                                     \
        "    Best Coverage Predicate:                       ", \
        &BestCoverageTypeNamesA[Context->BestCoverageType],    \
        OUTPUT_STRING                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Attempt:                                       ", \
        Graph->Attempt,                                        \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Solution Number:                               ", \
        Graph->SolutionNumber,                                 \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Best Graph Number:                             ", \
        Coverage->BestGraphNumber,                             \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Solved After:                                  ", \
        &SolvedDurationString,                                 \
        OUTPUT_UNICODE_STRING_FAST                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Number of Collisions During Assignment:        ", \
        Graph->Collisions,                                     \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Max Graph Traversal Depth:                     ", \
        Graph->MaximumTraversalDepth,                          \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Graph Size In Bytes:                           ", \
        GraphSizeInBytes,                                      \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Total Graph Traversals:              ", \
        Coverage->TotalGraphTraversals,                        \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Score:                               ", \
        Coverage->Score,                                       \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Rank:                                ", \
        Coverage->Rank,                                        \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Slope:                               ", \
        Coverage->Slope,                                       \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Intercept:                           ", \
        Coverage->Intercept,                                   \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Correlation Coefficient:             ", \
        Coverage->CorrelationCoefficient,                      \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Number of Empty Cache Lines          ", \
        Coverage->NumberOfEmptyCacheLines,                     \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: First Cache Line Used:               ", \
        Coverage->FirstCacheLineUsed,                          \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Last Cache Line Used:                ", \
        Coverage->LastCacheLineUsed,                           \
        OUTPUT_INT                                             \
    )                                                          \

#define CONTEXT_STATS_BEST_GRAPH16_TABLE(ENTRY)                \
    ENTRY(                                                     \
        "    Best Coverage Predicate:                       ", \
        &BestCoverageTypeNamesA[Context->BestCoverageType],    \
        OUTPUT_STRING                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Attempt:                                       ", \
        Graph->Attempt,                                        \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Solution Number:                               ", \
        Graph->SolutionNumber,                                 \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Best Graph Number:                             ", \
        Coverage16->BestGraphNumber,                           \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Solved After:                                  ", \
        &SolvedDurationString,                                 \
        OUTPUT_UNICODE_STRING_FAST                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Number of Collisions During Assignment:        ", \
        Graph->Collisions,                                     \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Max Graph Traversal Depth:                     ", \
        Graph->MaximumTraversalDepth,                          \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Graph Size In Bytes:                           ", \
        GraphSizeInBytes,                                      \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Total Graph Traversals:              ", \
        Coverage16->TotalGraphTraversals,                      \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Score:                               ", \
        Coverage16->Score,                                     \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Rank:                                ", \
        Coverage16->Rank,                                      \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Slope:                               ", \
        Coverage16->Slope,                                     \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Intercept:                           ", \
        Coverage16->Intercept,                                 \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Correlation Coefficient:             ", \
        Coverage16->CorrelationCoefficient,                    \
        OUTPUT_DOUBLE                                          \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Number of Empty Cache Lines          ", \
        Coverage16->NumberOfEmptyCacheLines,                   \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: First Cache Line Used:               ", \
        Coverage16->FirstCacheLineUsed,                        \
        OUTPUT_INT                                             \
    )                                                          \
                                                               \
    ENTRY(                                                     \
        "    Coverage: Last Cache Line Used:                ", \
        Coverage16->LastCacheLineUsed,                         \
        OUTPUT_INT                                             \
    )



#define EXPAND_STATS_ROW(Name, Value, OutputMacro) \
    OUTPUT_RAW(Name);                              \
    OutputMacro(Value);                            \
    OUTPUT_CHR('\n');

    //
    // The statistics include the keys file name. An in-memory solve has
    // no keys file, even if the caller requests statistics and has stdout.
    //

    if (!Context->ConsoleBuffer || !Context->Table->Keys->File ||
        !IsValidHandle(Context->OutputHandle)) {
        return S_OK;
    }

    TableCreateFlags.AsULongLong = Context->Table->TableCreateFlags.AsULongLong;

    //
    // Initialize aliases.
    //

    OutputHandle = Context->OutputHandle;
    Buffer = Context->ConsoleBuffer;
    BufferSizeInBytes = Context->ConsoleBufferSizeInBytes;

    //
    // Dummy write to suppress SAL warning re uninitialized memory being used.
    //

    Output = Buffer;
    *Output = '\0';
    OUTPUT_CHR('\n');

    //
    // Capture the local system time, then convert into a friendly h/m/s
    // duration format.
    //

    GetLocalTime(&LocalTime);
    if (!SystemTimeToFileTime(&LocalTime, &FileTime.AsFileTime)) {
        SYS_ERROR(SystemTimeToFileTime);
        Result = PH_E_SYSTEM_CALL_FAILED;
        goto End;
    }

    TableFileTime = &Context->Table->FileTime;
    Duration.QuadPart = ElapsedFileTimeChm01(TableFileTime->AsULongLong,
                                             FileTime.AsULongLong);

    Chars = GetDurationFormatEx(NULL,
                                0,
                                NULL,
                                Duration.QuadPart,
                                FormatString,
                                &DurationBuffer[0],
                                ARRAYSIZE(DurationBuffer));

    if (Chars == 0) {
        SYS_ERROR(GetDurationFormatEx_TableSolving);
        Result = PH_E_SYSTEM_CALL_FAILED;
        goto End;
    }

    DurationString.Buffer = &DurationBuffer[0];
    DurationString.Length = (USHORT)(Chars * sizeof(WCHAR));
    DurationString.MaximumLength = (USHORT)(Chars * sizeof(WCHAR));

    //
    // Calculate total attempts per second.
    //

    DurationInSeconds = (DOUBLE)(
        ((DOUBLE)Duration.QuadPart) /
        ((DOUBLE)1e7)
    );

    AttemptsPerSecond = (
        DurationInSeconds > 0.0 ?
        (DOUBLE)Context->Attempts / DurationInSeconds : 0.0
    );

    //
    // Calculate "current" values.
    //

    CurrentAttempts = Context->Attempts - Context->BaselineAttempts;
    if (Context->BaselineFileTime.AsULongLong > 0) {
        Duration.QuadPart = ElapsedFileTimeChm01(
            Context->BaselineFileTime.AsULongLong,
            FileTime.AsULongLong
        );

        CurrentDurationInSeconds = (DOUBLE)(
            ((DOUBLE)Duration.QuadPart) /
            ((DOUBLE)1e7)
        );
    } else {
        CurrentDurationInSeconds = DurationInSeconds;
    }

    //
    // A refresh may arrive in the same clock tick as a mode change.
    //

    CurrentAttemptsPerSecond = (
        CurrentDurationInSeconds > 0.0 ?
        (DOUBLE)CurrentAttempts / CurrentDurationInSeconds : 0.0
    );

    //
    // If we've found at least one solution, calculate solutions found ratio
    // and perform some predictions based on the current solving rate.
    //

    if (Context->FinishedCount > 0 && Context->Attempts > 0) {
        SolutionsFoundRatio = (DOUBLE)(
            ((DOUBLE)Context->FinishedCount) /
            ((DOUBLE)Context->Attempts)
        );
        Result = CalculatePredictedAttempts(SolutionsFoundRatio,
                                            &PredictedAttempts);
        if (FAILED(Result)) {
            PH_ERROR(PrintCurrentContextStatsChm01_CalculatePredictedAttempts,
                     Result);
            goto End;
        }
        ASSERT(Context->MostRecentSolvedAttempt != 0);
        PredictedAttemptsRemaining.QuadPart = (LONGLONG)(
            ((LONGLONG)PredictedAttempts) - (
                ((LONGLONG)Context->Attempts) -
                ((LONGLONG)Context->MostRecentSolvedAttempt)
            )
        );
        SecondsUntilNextSolve = (
            AttemptsPerSecond > 0.0 ?
            (DOUBLE)PredictedAttemptsRemaining.QuadPart / AttemptsPerSecond :
            0.0
        );

    } else {
        PredictedAttempts = 0;
        SolutionsFoundRatio = 0.0;
        SecondsUntilNextSolve = 0.0;
        PredictedAttemptsRemaining.QuadPart = 0;
    }

    if ((Context->VertexCollisionFailures > 0) &&
        (Context->CyclicGraphFailures > 0)) {

        VertexCollisionToCyclicGraphFailureRatio = (DOUBLE)(
            ((DOUBLE)Context->VertexCollisionFailures) /
            ((DOUBLE)Context->CyclicGraphFailures)
        );
    } else {
        VertexCollisionToCyclicGraphFailureRatio = 0.0;
    }

    //
    // A displaced winner returns to the worker pool immediately. Copy
    // only the displayed statistics and seeds. A worker may still hold
    // or release the component's SRW lock after publishing the graph.
    //

    EnterCriticalSection(&Context->BestGraphCriticalSection);
    Graph = Context->BestGraph;
    if (Graph) {
        GraphSizeInBytes = sizeof(GRAPH) + Graph->Info->AllocSize;
        Snapshot.Attempt = Graph->Attempt;
        Snapshot.SolutionNumber = Graph->SolutionNumber;
        Snapshot.SolvedTime = Graph->SolvedTime;
        Snapshot.Collisions = Graph->Collisions;
        Snapshot.MaximumTraversalDepth = Graph->MaximumTraversalDepth;
        Snapshot.GraphSeeds = Graph->GraphSeeds;
        Snapshot.Flags = Graph->Flags;
        if (IsUsingAssigned16(Graph)) {
            Snapshot.Assigned16MemoryCoverage = Graph->Assigned16MemoryCoverage;
        } else {
            Snapshot.AssignedMemoryCoverage = Graph->AssignedMemoryCoverage;
        }
        Graph = &Snapshot;
    }
    LeaveCriticalSection(&Context->BestGraphCriticalSection);

    if (Graph != NULL) {
        Duration.QuadPart = ElapsedFileTimeChm01(
            TableFileTime->AsULongLong,
            Graph->SolvedTime.AsULongLong
        );

        Chars = GetDurationFormatEx(NULL,
                                    0,
                                    NULL,
                                    Duration.QuadPart,
                                    FormatString,
                                    &SolvedDurationBuffer[0],
                                    ARRAYSIZE(SolvedDurationBuffer));

        if (Chars == 0) {
            SYS_ERROR(GetDurationFormatEx_GraphSolvedDuration);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto End;
        }

        SolvedDurationString.Buffer = &SolvedDurationBuffer[0];
        SolvedDurationString.Length = (USHORT)(Chars * sizeof(WCHAR));
        SolvedDurationString.MaximumLength = (USHORT)(Chars * sizeof(WCHAR));

        //
        // Calculate the duration since we last found a best graph.
        //

        DurationSinceLastBest.QuadPart = ElapsedFileTimeChm01(
            Graph->SolvedTime.AsULongLong,
            FileTime.AsULongLong
        );

        Chars = GetDurationFormatEx(NULL,
                                    0,
                                    NULL,
                                    DurationSinceLastBest.QuadPart,
                                    FormatString,
                                    &DurationSinceLastBestBuffer[0],
                                    ARRAYSIZE(DurationSinceLastBestBuffer));

        if (Chars == 0) {
            SYS_ERROR(GetDurationFormatEx_GraphDurationSinceLastBest);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto End;
        }

        DurationSinceLastBestString.Buffer = &DurationSinceLastBestBuffer[0];
        DurationSinceLastBestString.Length = (USHORT)(Chars * sizeof(WCHAR));
        DurationSinceLastBestString.MaximumLength = (USHORT)(
            Chars * sizeof(WCHAR)
        );
    } else {
        DurationSinceLastBestString.Buffer = NULL;
        DurationSinceLastBestString.Length = 0;
        DurationSinceLastBestString.MaximumLength = 0;
    }

    //
    // If this traps, expand the number of pages being used for the buffer.
    // (Grep for 'NumberOfPagesForConsoleBuffer'.)
    //

    _No_competing_thread_begin_
    CONTEXT_STATS_TABLE(EXPAND_STATS_ROW);
    if (Graph != NULL) {
        CHAR Char;
        ULONG Index;

        if (IsUsingAssigned16(Graph)) {
            Coverage16 = &Graph->Assigned16MemoryCoverage;
            OUTPUT_RAW("Best Graph:\n");
            CONTEXT_STATS_BEST_GRAPH16_TABLE(EXPAND_STATS_ROW);
        } else {
            Coverage = &Graph->AssignedMemoryCoverage;
            OUTPUT_RAW("Best Graph:\n");
            CONTEXT_STATS_BEST_GRAPH_TABLE(EXPAND_STATS_ROW);
        }

        for (Index = 0, Char = '1';
             Index < Graph->NumberOfSeeds;
             Index++, Char++) {

            OUTPUT_RAW("    Seed ");
            OUTPUT_CHR(Char);
            OUTPUT_RAW(":                                        0x");
            OUTPUT_HEX_RAW(Graph->Seeds[Index]);
            OUTPUT_CHR('\n');
        }
    }
    _No_competing_thread_end_

    BytesWritten.QuadPart = RtlPointerToOffset(Buffer, Output);

    ASSERT(BytesWritten.HighPart == 0);
    ASSERT(BytesWritten.LowPart <= BufferSizeInBytes);

    Success = WriteFile(OutputHandle,
                        Buffer,
                        BytesWritten.LowPart,
                        NULL,
                        NULL);

    if (!Success) {
        SYS_ERROR(WriteFile);
        Result = PH_E_SYSTEM_CALL_FAILED;
    } else {
        Result = S_OK;
    }

    PerfectHashPrintMessage(PH_MSG_PERFECT_HASH_CONSOLE_KEYS_HELP);
    PrintCallbackModeChm01(Context);

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

_Use_decl_annotations_
VOID
ProcessConsoleCallbackChm01(
    PPERFECT_HASH_CONTEXT Context
    )
/*++

Routine Description:

    This routine is the callback for console interaction during graph solving.

Arguments:

    Context - Supplies a pointer to the active context.

Return Value:

    None.

--*/
{
    COORD Coord;
    BOOL Success;
    BOOL IsFinish;
    BOOL IsRefresh;
    BOOL IsVerbose;
    BOOL IsMoreHelp;
    BOOL Silent;
    BOOL IsToggleCallback;
    BOOL IsCycleCallbackMode;
    BOOL HasConsoleInput;
    BOOL DoFlushOnExit;
    BOOL IsInputEvent;
    BOOL IsBestGraphEvent;
    LONG InputEvent;
    LONG BestGraphEvent = -1;
    HRESULT Result;
    ULONG WaitResult;
    DWORD LastError;
    DWORD ConsoleMode;
    HANDLE InputHandle;
    INPUT_RECORD Input;
    FILETIME64 FileTime;
    SYSTEMTIME LocalTime;
    LONG NumberOfEvents;
    DWORD NumberOfEventsRead;
    HANDLE Events[8] = { 0, };
    KEY_EVENT_RECORD *KeyEvent;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;

    //
    // Initialize aliases.
    //

    InputHandle = Context->InputHandle;
    TableCreateFlags.AsULongLong = Context->Table->TableCreateFlags.AsULongLong;
    Silent = (TableCreateFlags.Silent || Context->State.TelemetryStdout);
    HasConsoleInput = FALSE;
    ConsoleMode = 0;

    if (InputHandle && InputHandle != INVALID_HANDLE_VALUE) {
        HasConsoleInput = GetConsoleMode(InputHandle, &ConsoleMode);
    }

    //
    // Initialize the event handles upon which we will wait.
    //

    NumberOfEvents = 0;
    Events[NumberOfEvents++] = Context->SucceededEvent;
    Events[NumberOfEvents++] = Context->CompletedEvent;
    Events[NumberOfEvents++] = Context->ShutdownEvent;
    Events[NumberOfEvents++] = Context->FailedEvent;
    Events[NumberOfEvents++] = Context->LowMemoryEvent;
    Events[NumberOfEvents++] = Context->SolveTimeoutExpiredEvent;
    InputEvent = -1;
    if (HasConsoleInput) {
        InputEvent = NumberOfEvents;
        Events[NumberOfEvents++] = InputHandle;
    }

    //
    // Keep the best graph event last so the 'v' key can toggle it without
    // removing any of the solver or console handles from the wait.
    //

    BestGraphEvent = NumberOfEvents;
    Events[BestGraphEvent] = Context->NewBestGraphFoundEvent;
    if (!TableCreateFlags.Quiet) {
        NumberOfEvents++;
    }

    //
    // Enter our console loop.
    //

    DoFlushOnExit = TRUE;

    while (TRUE) {

        WaitResult = WaitForMultipleObjects(NumberOfEvents,
                                            Events,
                                            FALSE,
                                            INFINITE);

        IsInputEvent = FALSE;
        if (InputEvent != -1) {
            IsInputEvent = (
                WaitResult == (WAIT_OBJECT_0 + (DWORD)InputEvent)
            );
        }
        if (BestGraphEvent != -1) {
            IsBestGraphEvent = (WaitResult == WAIT_OBJECT_0 + (DWORD)BestGraphEvent);
        }
        else {
            IsBestGraphEvent = FALSE;
        }

        if (WaitResult == WAIT_FAILED) {
            LastError = GetLastError();
            if (LastError == ERROR_INVALID_HANDLE) {
                SetLastError(ERROR_SUCCESS);
                goto End;
            }
            SetLastError(LastError);
            SYS_ERROR(WaitForMultipleObjects);
            goto End;
        }

        if (StopSolving(Context)) {
            goto End;
        }

        //
        // Invariant check: one of these should be set by this point.
        //

        if (!IsInputEvent && !IsBestGraphEvent) {
            if (InputEvent == -1) {
                continue;
            }
            SYS_ERROR(WaitForMultipleObjects);
            goto End;
        }

        if (IsBestGraphEvent) {

            //
            // A new best graph has been found.
            //

            IsRefresh = TRUE;
            IsFinish = FALSE;
            IsVerbose = FALSE;
            IsMoreHelp = FALSE;
            IsToggleCallback = FALSE;
            IsCycleCallbackMode = FALSE;

            //
            // As all the context's events are created as manual reset, we need
            // to explicitly reset the new best graph event here.
            //

            if (!ResetEvent(Context->NewBestGraphFoundEvent)) {
                SYS_ERROR(ResetEvent);
                goto End;
            }

        } else {

            ASSERT(IsInputEvent);

            //
            // The console input handle is signaled, proceed with reading.
            //

            Success = ReadConsoleInput(InputHandle,
                                       &Input,
                                       1,
                                       &NumberOfEventsRead);

            if (!Success) {
                LastError = GetLastError();

                //
                // ERROR_INVALID_FUNCTION will be returned if the console has
                // been redirected or isn't otherwise available; this is not
                // considered fatal.  Otherwise, log the error.  In all cases,
                // disable the final console flush and exit the routine.
                //

                if (LastError != ERROR_INVALID_FUNCTION) {
                    SYS_ERROR(ReadConsoleInput);
                }

                DoFlushOnExit = FALSE;
                goto End;
            }

            ASSERT(NumberOfEventsRead == 1);

            if (Input.EventType == WINDOW_BUFFER_SIZE_EVENT) {

                //
                // This will typically be the first event.  Capture the
                // coordinates and continue.  Note that we don't actually do
                // anything with the coords currently.
                //

                Coord.X = Input.Event.WindowBufferSizeEvent.dwSize.X;
                Coord.Y = Input.Event.WindowBufferSizeEvent.dwSize.Y;
                continue;
            }

            if (Input.EventType != KEY_EVENT) {

                //
                // We're not interested in anything other than key events
                // herein.
                //

                continue;
            }

            KeyEvent = &Input.Event.KeyEvent;

            if (KeyEvent->bKeyDown) {

                //
                // We don't care about key-down events, only key-up.
                //

                continue;
            }

            IsRefresh = (
                (KeyEvent->uChar.AsciiChar == 'r') ||
                (KeyEvent->uChar.AsciiChar == 'R') ||
                (KeyEvent->wVirtualKeyCode == 0x0052)
            );

            IsFinish = (
                (KeyEvent->uChar.AsciiChar == 'f') ||
                (KeyEvent->uChar.AsciiChar == 'F') ||
                (KeyEvent->wVirtualKeyCode == 0x0046)
            );

            IsVerbose = (
                (KeyEvent->uChar.AsciiChar == 'v') ||
                (KeyEvent->uChar.AsciiChar == 'V') ||
                (KeyEvent->wVirtualKeyCode == 0x0056)
            );

            IsMoreHelp = (
                (KeyEvent->uChar.AsciiChar == '?') ||
                (KeyEvent->wVirtualKeyCode == VK_OEM_2)
            );

            IsToggleCallback = (
                (KeyEvent->uChar.AsciiChar == 'c') ||
                (KeyEvent->uChar.AsciiChar == 'C') ||
                (KeyEvent->wVirtualKeyCode == 0x0043)
            );

            IsCycleCallbackMode = (
                (KeyEvent->uChar.AsciiChar == 'm') ||
                (KeyEvent->uChar.AsciiChar == 'M') ||
                (KeyEvent->wVirtualKeyCode == 0x004D)
            );
        }

        if (IsFinish) {

            SetStopSolving(Context);
            if (!SetEvent(Context->ShutdownEvent)) {
                SYS_ERROR(SetEvent);
            }
            break;

        } else if (Silent && !IsToggleCallback && !IsCycleCallbackMode) {
            //
            // Keep instrumentation controls active without printing to stdout.
            //

            continue;

        } else if (IsRefresh) {

            Result = PrintCurrentContextStatsChm01(Context);
            if (FAILED(Result)) {
                PH_ERROR(PrintCurrentContextStatsChm01, Result);

                //
                // We don't break here; it's easier during development (which
                // is the only time this code path should be hit, i.e. because
                // we've broken PrintCurrentContextStatsChm01()) to continue
                // and process more key presses.
                //
            }

        } else if (IsVerbose) {

            //
            // Toggle quiet mode on or off.
            //

            if (NumberOfEvents == BestGraphEvent + 1) {
                NumberOfEvents = BestGraphEvent;
                Context->Table->TableCreateFlags.Quiet = TRUE;
            } else {
                ASSERT(NumberOfEvents == BestGraphEvent);
                NumberOfEvents = BestGraphEvent + 1;
                Context->Table->TableCreateFlags.Quiet = FALSE;
                ASSERT(
                    Events[BestGraphEvent] == Context->NewBestGraphFoundEvent
                );
            }

        } else if (IsToggleCallback || IsCycleCallbackMode) {

            if (!Context->State.HasFunctionHooking) {
                continue;
            }

            if (IsCycleCallbackMode) {
                ULONG Index;
                ULONG Mode;

                //
                // Older callback DLLs may export only some of the modes.
                // A custom callback starts at the first available mode.
                //

                Mode = Context->CallbackMode;
                for (Index = 0; Index < FunctionHookModeCount; Index++) {
                    Mode = (Mode >= FunctionHookModeCount - 1 ? 0 : Mode + 1);
                    if (Context->CallbackModes[Mode]) {
                        break;
                    }
                }

                if (Index == FunctionHookModeCount) {
                    continue;
                }

                Context->CallbackMode = Mode;
                Context->CallbackFunction = Context->CallbackModes[Mode];
            }

            if (IsToggleCallback && Context->IsFunctionEntryCallbackEnabled()) {
                Context->ClearFunctionEntryCallback(NULL, NULL, NULL, NULL,
                                                    NULL);
            } else {
                Context->SetFunctionEntryCallback(
                    Context->CallbackFunction,
                    Context->CallbackContext,
                    Context->CallbackModuleBaseAddress,
                    Context->CallbackModuleSizeInBytes,
                    Context->CallbackModuleIgnoreRip
                );
            }

            //
            // Update the baseline attempts and file time.
            //

            GetLocalTime(&LocalTime);
            if (!SystemTimeToFileTime(&LocalTime, &FileTime.AsFileTime)) {
                SYS_ERROR(SystemTimeToFileTime);
                continue;
            }

            Context->BaselineAttempts = Context->Attempts;
            Context->BaselineFileTime.AsULongLong = FileTime.AsULongLong;
            if (!Silent) {
                PrintCallbackModeChm01(Context);
            }

            continue;

        } else if (IsMoreHelp) {

            PerfectHashPrintMessage(PH_MSG_PERFECT_HASH_CONSOLE_KEYS_MORE_HELP);
            PrintCallbackModeChm01(Context);
            continue;

        } else {

            //
            // If we don't recognize the key, just ignore it and continue the
            // loop.
            //

            NOTHING;
        };
    }

    //
    // Intentional follow-on to End.
    //

End:

    if (DoFlushOnExit && HasConsoleInput) {
        if (!FlushConsoleInputBuffer(InputHandle)) {
            LastError = GetLastError();
            if (LastError != ERROR_INVALID_HANDLE) {
                SetLastError(LastError);
                SYS_ERROR(FlushConsoleInputBuffer);
            } else {
                SetLastError(ERROR_SUCCESS);
            }
        }
    }
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

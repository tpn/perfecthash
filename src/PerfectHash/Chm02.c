/*++

Copyright (c) 2020-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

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
    ULONG Index;
    LONG DeviceIndex;
    PULONG Keys;
    PGRAPH *Graphs;
    PGRAPH Graph;
    PGRAPH RetainedGraph = NULL;
    BOOLEAN Success;
    BYTE NumberOfEvents;
    HRESULT Result = S_OK;
    HRESULT CloseResult = S_OK;
    CHM02_PREPARE_PASS PreparePass;
    ULONG WaitResult;
    ULONGLONG SolveDeadline = 0;
    GRAPH_INFO Info;
    PALLOCATOR Allocator;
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
    PPERFECT_HASH_CONTEXT Context;
    BOOL WaitForAllEvents = TRUE;
    PERFECT_HASH_TABLE_CREATE_FLAGS TableCreateFlags;
    BOOLEAN DebugCuda;
    PPH_CU_DEVICE_CONTEXT DeviceContext;
    PPH_CU_DEVICE_CONTEXTS DeviceContexts;
    PPH_CU_SOLVE_CONTEXTS SolveContexts;
    LARGE_INTEGER EmptyEndOfFile = { 0 };
    PLARGE_INTEGER EndOfFile;
    VALUE_ARRAY ContractionSeedsArray;
    ULONG ContractionSeedValues[3] = { 0 };
    ULONGLONG ContractionAttempts = 0;
    PVALUE_ARRAY SavedUserSeeds = NULL;
    BOOLEAN UsedContractionSeeds = FALSE;

    HANDLE SaveEvents[NUMBER_OF_SAVE_FILE_EVENTS];
    PHANDLE SaveEvent = SaveEvents;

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
#define LOW_MEMORY_EVENT            WAIT_OBJECT_0+4
#define LAST_EVENT                  LOW_MEMORY_EVENT
#define NUMBER_OF_EVENTS            LAST_EVENT + 1

    HANDLE Events[NUMBER_OF_EVENTS];

    //
    // A pool of 32,768 workers with spares already has 65,536 graphs.
    //

    C_ASSERT(sizeof(Index) >= sizeof(Context->TotalNumberOfGraphs));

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
        Result = PH_E_INVALID_NUMBER_OF_SEEDS;
        goto Cleanup;
    }

    //
    // Prepare the graph info structure.
    //

    Result = PrepareGraphInfoChm02(Table, &Info);
    if (FAILED(Result)) {
        PH_ERROR(CreatePerfectHashTableImplChm02_PrepareFirstGraphInfo, Result);
        goto Cleanup;
    }

    //
    // Perform the CUDA and graph initialization.
    //

    Result = InitializeCudaAndGraphsChm02(Context,
                                          Table->TableCreateParameters);
    if (FAILED(Result)) {
        PH_ERROR(InitializeCudaAndGraphsChm02, Result);
        goto Cleanup;
    }

    ASSERT(Context->Cu != NULL);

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
    Events[LOW_MEMORY_EVENT] = Context->LowMemoryEvent;

#define EXPAND_AS_ASSIGN_EVENT(                     \
    Verb, VUpper, Name, Upper,                      \
    EofType, EofValue,                              \
    Suffix, Extension, Stream, Base                 \
)                                                   \
    *Verb##Event++ = Context->Verb##d##Name##Event;

    SAVE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_ASSIGN_EVENT);

    if (Table->MaxSolveTimeInSeconds > 0) {
        SolveDeadline = (
            GetTickCount64() +
            ((ULONGLONG)Table->MaxSolveTimeInSeconds * 1000ULL)
        );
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

    //
    // Complete all uploads before a timeout can return the pool for reuse.
    //

    DeviceContexts = Context->CuRuntimeContext->CuDeviceContexts;
    for (DeviceIndex = 0;
         DeviceIndex < DeviceContexts->NumberOfDeviceContexts;
         DeviceIndex++) {
        DeviceContext = &DeviceContexts->DeviceContexts[DeviceIndex];
        Result = SynchronizeChm02Stream(DeviceContext, DeviceContext->Stream);
        if (FAILED(Result)) {
            goto Error;
        }
    }

    if (SolveDeadline != 0 && GetTickCount64() >= SolveDeadline) {
        Result = PH_I_SOLVE_TIMEOUT_EXPIRED;
        goto Error;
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

    if (IsUsingFixedSeed1Contraction(Table)) {
        Result = TryChm02FixedSeed1Contraction(
            Context,
            &Info,
            SolveDeadline,
            &ContractionSeedsArray,
            ContractionSeedValues,
            &ContractionAttempts
        );
        if (Result != S_OK) {
            CONTEXT_END_TIMERS(Solve);
            goto Error;
        }
        SavedUserSeeds = Context->UserSeeds;
        Context->UserSeeds = &ContractionSeedsArray;
        UsedContractionSeeds = TRUE;
    }

    ResetChm02GraphRolesAndSolveState(Context);

    //
    // One coordinator consumes ordered attempts across all CUDA devices.
    // A contraction winner also needs only a single worker to assign and
    // verify the pinned seed triple.
    //

    Concurrency = ((UsedContractionSeeds || Context->CuRuntimeContext->Ordered) ?
                   1 : Context->MaximumConcurrency);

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
    // Stack items start zeroed. Repeated shared header preparation
    // returns early, so retain the pointer recorded by the first
    // callback for rollback if preparing the final size fails.
    //

#define EXPAND_AS_SUBMIT_FILE_WORK(                     \
    Verb, VUpper, Name, Upper,                          \
    EofType, EofValue,                                  \
    Suffix, Extension, Stream, Base                     \
)                                                       \
    ASSERT(!NoFileIo(Table));                           \
    if (!IsContextFileWorkItem(&Verb##Name)) {          \
        ZeroStructInline(Verb##Name);                   \
    }                                                   \
    Verb##Name.FileWorkId = FileWork##Verb##Name##Id;   \
    InsertTailFileWork(Context, &Verb##Name.ListEntry); \
    SubmitThreadpoolWork(Context->FileWork);

#define SUBMIT_PREPARE_FILE_WORK()                                \
    PREPARE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_SUBMIT_CHM02_PREPARE)

#define SUBMIT_SAVE_FILE_WORK()                            \
    SAVE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_SUBMIT_FILE_WORK)

    ASSERT(Context->FileWorkList->Vtbl->IsEmpty(Context->FileWorkList));

    //
    // The ordered worker can try every configured graph before the
    // first attempt. Count eligible primaries separately from callbacks.
    //

    Context->GraphMemoryFailures = Context->MaximumConcurrency;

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
        goto Error;
    }

    //
    // Drain workers before publishing a winner.
    // FinishedCount can be positive even if assignment failed.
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

            if (WaitForSingleObject(Context->SolveTimeoutExpiredEvent,
                                    0) == WAIT_OBJECT_0 ||
                (SolveDeadline != 0 &&
                 GetTickCount64() >= SolveDeadline)) {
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

    if (UsedContractionSeeds) {
        Context->UserSeeds = SavedUserSeeds;
        UsedContractionSeeds = FALSE;
        if (ContractionAttempts > 1) {
            Context->Attempts += (LONGLONG)(ContractionAttempts - 1);
            Context->FailedAttempts += (LONGLONG)(ContractionAttempts - 1);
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

    Result = MaterializeChm02Winner(Graph);
    if (FAILED(Result)) {
        goto Error;
    }

    //
    // The local attempt counter alone cannot identify a shard winner.
    // Record the global Philox subsequence as in the POSIX path.
    //

    if (!IsSystemRng(Context)) {
        PRNG Rng = Graph->Rng;

        Table->RngSeed = Rng->Seed;
        Table->RngSubsequence = Rng->Subsequence;
        Table->RngOffset = Rng->Offset;
        Result = Rng->Vtbl->GetCurrentOffset(Rng, &Table->RngCurrentOffset);
        if (FAILED(Result)) {
            goto Error;
        }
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
    Table->Flags.UsedAvx2HashFunction = Graph->Flags.UsedAvx2HashFunction;
    Table->Flags.UsedAvx512HashFunction = Graph->Flags.UsedAvx512HashFunction;
    Table->Flags.UsedAvx2MemoryCoverageFunction =
        Graph->Flags.UsedAvx2MemoryCoverageFunction;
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
    // As on POSIX, registering only the ranked winner gives no estimate
    // of the probability of solving a random attempt.
    //

    if (!Context->CuRuntimeContext->RankedSubset && Context->Attempts > 0) {
        Table->SolutionsFoundRatio =
            (DOUBLE)Context->FinishedCount / (DOUBLE)Context->Attempts;
        Result = CalculatePredictedAttempts(Table->SolutionsFoundRatio,
                                            &Table->PredictedAttempts);
        if (FAILED(Result)) {
            goto Error;
        }
    } else {
        Table->SolutionsFoundRatio = 0.0;
        Table->PredictedAttempts = 0;
    }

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

    if (NoFileIo(Table)) {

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

    Result = PrepareChm02WinnerForFiles(Context, Graph, &RetainedGraph);
    if (FAILED(Result)) {
        goto Error;
    }

    //
    // All solver workers have drained. Finish any directory and file
    // renames with the verified size before starting the save callbacks.
    //

    Result = PrepareTableOutputDirectory(Table);
    if (FAILED(Result)) {
        PH_ERROR(PrepareTableOutputDirectory, Result);
        goto Error;
    }

    for (PreparePass = Chm02PrepareProject;
         PreparePass < Chm02PrepareComplete;
         PreparePass++) {
        SUBMIT_PREPARE_FILE_WORK();
        WaitForThreadpoolWorkCallbacks(Context->FileWork, FALSE);
        CHECK_ALL_PREPARE_ERRORS();
    }

    SUBMIT_SAVE_FILE_WORK();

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

    WaitForThreadpoolWorkCallbacks(Context->FileWork, FALSE);
    CHECK_ALL_SAVE_ERRORS();

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // The console loop needs the stop flag when shutdown wakes it,
    // even if the key upload failed before any solver worker started.
    //

    SetStopSolving(Context);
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

    //
    // Only close callbacks remain. A retained winner has already had
    // its pool released and no longer needs its host arrays.
    //

    if (RetainedGraph) {
        Context->SolvedContext = NULL;
        RELEASE(RetainedGraph);
    } else {
        Result = FinishChm02Solve(Context, Result);
    }

    if (NoFileIo(Table)) {
        goto NormalizeResult;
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

#define EXPAND_AS_SUBMIT_CLOSE_FILE_WORK(                   \
    Verb, VUpper, Name, Upper,                              \
    EofType, EofValue,                                      \
    Suffix, Extension, Stream, Base                         \
)                                                           \
    ASSERT(!NoFileIo(Table));                               \
    ZeroStructInline(Verb##Name);                           \
    Verb##Name.FileWorkId = FileWork##Verb##Name##Id;       \
    Verb##Name.EndOfFile = EndOfFile;                       \
    if (Result == S_OK ||                                   \
        (Prepare##Name.FilePointer &&                       \
         *Prepare##Name.FilePointer)) {                     \
        InsertTailFileWork(Context, &Verb##Name.ListEntry); \
        SubmitThreadpoolWork(Context->FileWork);            \
    }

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
            CreatePerfectHashTableImplChm02_ErrorDuring##Verb##Name, \
            CloseResult                                              \
        );                                                           \
        CloseFileErrorCount++;                                       \
    }

#define CHECK_ALL_CLOSE_ERRORS()                              \
    CLOSE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_CHECK_CLOSE_ERRORS)

    CHECK_ALL_CLOSE_ERRORS();

    //
    // A close failure takes precedence over an informational solve result.
    //

    if (CloseFileErrorCount > 0 && SUCCEEDED(Result)) {
        Result = CloseResult;
        if (Context->CuRuntimeContext) {
            Result = FinishChm02Solve(Context, Result);
        }
    }

NormalizeResult:

    //
    // Convert the out-of-memory error codes into our equivalent info codes.
    //

    if (Result == E_OUTOFMEMORY) {
        Result = PH_I_OUT_OF_MEMORY;
    } else if (Result == PH_E_CUDA_OUT_OF_MEMORY) {
        Result = PH_I_CUDA_OUT_OF_MEMORY;
    }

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

Cleanup:

    if (UsedContractionSeeds) {
        Context->UserSeeds = SavedUserSeeds;
        UsedContractionSeeds = FALSE;
    }

    //
    // Early exits also borrow the on-disk metadata.  Preserve any
    // heap-backed replacement published by a successful solve.
    //

    if (Context->AlgorithmContext == &Info) {
        Context->AlgorithmContext = NULL;
    }
    if (Context->GraphInfoOnDisk == &GraphInfo) {
        Context->GraphInfoOnDisk = NULL;
    }
    if (Table->TableInfoOnDisk == &GraphInfo.TableInfoOnDisk) {
        Table->TableInfoOnDisk = NULL;
    }

    return Result;
}


//
// A worker whose CUDA stack could not be restored can be scheduled
// again by the private Windows pool. Leave that stack untouched. Only
// in this case use a fresh thread for the lifetime of this callback.
//

static
DWORD
WINAPI
SolveChm02OnFreshThread(
    _In_ PVOID Parameter
    )
{
    SolveChm02Graph((PGRAPH)Parameter);
    return 0;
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
    PHANDLE Event;
    PCU_CONTEXT Current = NULL;

    UNREFERENCED_PARAMETER(Instance);

    InterlockedIncrement(&Context->ActiveSolvingLoops);

    //
    // Resolve the graph from the list entry then enter the solving loop.
    //

    Graph = CONTAINING_RECORD(ListEntry, GRAPH, ListEntry);

    //
    // Keep the callback active until the graph is no longer in use,
    // including when the coordinator is cancelling.
    //

    if (IsCuGraph(Graph) &&
        CU_FAILED(Context->Cu->CtxGetCurrent(&Current))) {
        InterlockedCompareExchange(&Context->Chm02WorkerError,
                                   PH_E_CUDA_DRIVER_API_CALL_FAILED,
                                   S_OK);
    } else if (Current) {
        HANDLE Thread;

        Thread = CreateThread(NULL, 0, SolveChm02OnFreshThread, Graph, 0, NULL);
        if (!Thread) {
            SYS_ERROR(CreateThread);
            InterlockedCompareExchange(&Context->Chm02WorkerError,
                                       PH_E_SYSTEM_CALL_FAILED,
                                       S_OK);
        } else {
            if (WaitForSingleObject(Thread, INFINITE) != WAIT_OBJECT_0) {
                SYS_ERROR(WaitForSingleObject);
                PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
            }
            if (!CloseHandle(Thread)) {
                SYS_ERROR(CloseHandle);
                InterlockedCompareExchange(&Context->Chm02WorkerError,
                                           PH_E_SYSTEM_CALL_FAILED,
                                           S_OK);
            }
        }
    } else {
        SolveChm02Graph(Graph);
    }

    InterlockedDecrement(&Context->ActiveSolvingLoops);

    if (InterlockedDecrement(&Context->RemainingSolverLoops) == 0) {
        Event = GetChm02CompletionEvent(Context);
        SetStopSolving(Context);
        if (!SetEvent(*Event)) {
            SYS_ERROR(SetEvent);
        }
    }
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

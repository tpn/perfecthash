/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    FindBestGraphPerfTest.c

Abstract:

    Compare FindBestGraph against an eager, single-worker reference on
    identical Philox streams. Exercise graph recycling, ties and resizes.

--*/

#include "stdafx.h"
#include "PerfectHashEventsPrivate.h"
#include <stdio.h>
#include <string.h>
#ifndef PH_WINDOWS
#include <unistd.h>
#endif

extern GRAPH_VTBL GraphInterface;
extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

typedef PERFECT_HASH_TABLE_BEST_COVERAGE_TYPE_ID COVERAGE_TYPE;

typedef struct _TEST_GEOMETRY {
    ULONG NumberOfKeys;
    BOOLEAN FastRange;
    BOOLEAN Emit16;
    BOOLEAN CrossWidth;
    BOOLEAN Fallback;
} TEST_GEOMETRY, *PTEST_GEOMETRY;

typedef struct _SEARCH_RESULT {
    union {
        ASSIGNED_MEMORY_COVERAGE Coverage;
        ASSIGNED16_MEMORY_COVERAGE Coverage16;
    };
    ULONGLONG Digest;
    LONGLONG Solutions;
    LONG NewBest;
    LONG EqualBest;
    ULONG CurrentEqual;
    ULONG NumberOfSeeds;
    ULONG Seeds[MAX_NUMBER_OF_SEEDS];
} SEARCH_RESULT, *PSEARCH_RESULT;

typedef enum _SEARCH_MODE {
    FixedBudget,
    EqualLimit,
    RankLimit,
    Optimum,
    TieLimit,
    SolutionLimit,
    DeadlineAfterWinner,
    DeadlineAfterFailure,
    DeadlineBeforeHash,
    DeadlineAtPublication,
    DeadlineAtResize,
    ResizeAfterWinner
} SEARCH_MODE;

#define FIXED_ATTEMPTS 512u

//
// Read either width without narrowing. The integer fields used by these
// tests are exactly representable as doubles for the chosen table sizes.
//

#define FIELD_VALUE(Graph, Name)                         \
    (IsUsingAssigned16(Graph) ?                          \
     (DOUBLE)(Graph)->Assigned16MemoryCoverage.Name :   \
     (DOUBLE)(Graph)->AssignedMemoryCoverage.Name)

static
LONG
CompareCoverage(
    _In_ COVERAGE_TYPE Type,
    _In_ PGRAPH Candidate,
    _In_ PGRAPH Best
    )
{
    DOUBLE Left;
    DOUBLE Right;

#define COMPARE_FIELD(Name, Comparator)                 \
    Left = FIELD_VALUE(Candidate, Name);                \
    Right = FIELD_VALUE(Best, Name);                    \
    if (Left != Right) {                               \
        return (Left Comparator Right) ? 1 : -1;       \
    }

    if (Type == BestCoverageTypeLowestSlopeId) {
        COMPARE_FIELD(Slope, <);
        COMPARE_FIELD(Intercept, <);
        COMPARE_FIELD(CorrelationCoefficient, >);
        return 0;
    }

#define COMPARE_PREDICATE(Name, Direction, Comparator)    \
    case BestCoverageType##Direction##Name##Id:          \
        COMPARE_FIELD(Name, Comparator);                 \
        return 0;

    switch ((ULONG)Type) {
        BEST_COVERAGE_TYPE_TABLE_ENTRY(COMPARE_PREDICATE)
        default:
            PH_RAISE(PH_E_INVALID_BEST_COVERAGE_TYPE_ID);
            return 0;
    }

#undef COMPARE_PREDICATE
#undef COMPARE_FIELD
#undef FIELD_VALUE
}

static
BOOLEAN
VerifyWindowMean(
    _In_ PGRAPH Graph
    )
{
    static BYTE Seen[32768];
    ULONG Lines;
    ULONG Slots;
    ULONG Start;
    ULONG End;
    ULONG Size;
    ULONG EdgeIndex;
    ULONG First;
    ULONG Second;
    ULONG Windows;
    ULONGLONG Sum;
    DOUBLE Actual;

    //
    // The eager replay has one worker. Recount each window from
    // scratch without epochs or cached line indices. The emitted
    // element width can differ from the vertex-pair width.
    //

    Slots = (Graph->Context->Table->State.UsingAssigned16 ?
             (ULONG)(CACHE_LINE_SIZE / sizeof(USHORT)) :
             (ULONG)(CACHE_LINE_SIZE / sizeof(ULONG)));
    Lines = (Graph->NumberOfVertices + Slots - 1) / Slots;
    if (Lines > ARRAYSIZE(Seen)) {
        return FALSE;
    }
    Size = min(Graph->NumberOfKeys, 256u);
    Sum = 0;
    Windows = 0;
    Start = 0;
    for (;;) {
        memset(Seen, 0, Lines);
        Windows++;
        End = Start + Size;
        for (EdgeIndex = Start; EdgeIndex < End; EdgeIndex++) {
            if (IsUsingAssigned16(Graph)) {
                First = Graph->Vertex16Pairs[EdgeIndex].Vertex1 / Slots;
                Second = Graph->Vertex16Pairs[EdgeIndex].Vertex2 / Slots;
            } else {
                First = Graph->VertexPairs[EdgeIndex].Vertex1 / Slots;
                Second = Graph->VertexPairs[EdgeIndex].Vertex2 / Slots;
            }
            if (First >= Lines || Second >= Lines) {
                return FALSE;
            }
            if (!Seen[First]) {
                Seen[First] = TRUE;
                Sum++;
            }
            if (!Seen[Second]) {
                Seen[Second] = TRUE;
                Sum++;
            }
        }
        if (End == Graph->NumberOfKeys) {
            break;
        }
        Start = min(Start + 128u, Graph->NumberOfKeys - Size);
    }
    Actual = IsUsingAssigned16(Graph) ?
             Graph->Assigned16MemoryCoverage.WindowedEndpointCacheLines :
             Graph->AssignedMemoryCoverage.WindowedEndpointCacheLines;
    return (Actual == (DOUBLE)Sum / (DOUBLE)Windows);
}

//
// Let the normal loader, seed generator, reset and fixed-attempt loop
// drive an independent registration path. Always assign and evaluate the
// whole graph, using scalar coverage even on vector-capable hosts.
//

static
HRESULT
STDAPICALLTYPE
SolveEager(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    LONG Comparison;
    HRESULT Result;
    PGRAPH Best;
    PPERFECT_HASH_CONTEXT Context;
    PPERFECT_HASH_KEYS Keys;

    Context = Graph->Context;
    Keys = Context->Table->Keys;
    Result = Graph->Vtbl->AddKeys(Graph,
                                   Graph->NumberOfKeys,
                                   (PKEY)Keys->KeyArrayBaseAddress);
    if (SUCCEEDED(Result)) {
        Result = Graph->Vtbl->IsAcyclic(Graph);
    }
    if (FAILED(Result)) {
        if (Result != PH_E_GRAPH_VERTEX_COLLISION_FAILURE &&
            Result != PH_E_GRAPH_CYCLIC_FAILURE) {
            return Result;
        }
        InterlockedIncrement64(&Context->FailedAttempts);
        return PH_S_CONTINUE_GRAPH_SOLVING;
    }

    Graph->SolutionNumber = (ULONGLONG)InterlockedIncrement64(
        &Context->FinishedCount
    );
    Result = Graph->Vtbl->Assign(Graph);
    if (FAILED(Result)) {
        return Result;
    }

#define RECORD_TRAVERSALS(Coverage)                         \
    (Coverage).MaxGraphTraversalDepth = Graph->MaximumTraversalDepth; \
    (Coverage).TotalGraphTraversals = Graph->TotalTraversals;        \
    (Coverage).NumberOfEmptyVertices = Graph->NumberOfEmptyVertices;  \
    (Coverage).NumberOfCollisionsDuringAssignment = Graph->Collisions

    Graph->Flags.CoverageDirty = TRUE;
    if (IsUsingAssigned16(Graph)) {
        GraphCalculateAssigned16MemoryCoverage(Graph);
        RECORD_TRAVERSALS(Graph->Assigned16MemoryCoverage);
    } else {
        GraphCalculateAssignedMemoryCoverage(Graph);
        RECORD_TRAVERSALS(Graph->AssignedMemoryCoverage);
    }
#undef RECORD_TRAVERSALS

    if (DoesBestCoverageTypeRequireHostVertexPairs(Context->BestCoverageType) &&
        !VerifyWindowMean(Graph)) {
        fprintf(stderr, "Window mean differs from a full recount\n");
        return E_UNEXPECTED;
    }

    Result = PH_S_CONTINUE_GRAPH_SOLVING;
    EnterCriticalSection(&Context->BestGraphCriticalSection);
    Best = Context->BestGraph;
    Comparison = Best ? CompareCoverage(Context->BestCoverageType,
                                         Graph,
                                         Best) : 1;
    if (Comparison > 0) {
        *NewGraph = GraphGetReplacementForNewBest(Graph, Best);
        Context->BestGraph = Graph;
        Context->NewBestGraphCount++;
        Context->CurrentBestGraphEqualCount = 0;
        if (IsUsingAssigned16(Graph)) {
            Graph->Assigned16MemoryCoverage.BestGraphNumber =
                (ULONG)Context->NewBestGraphCount;
        } else {
            Graph->AssignedMemoryCoverage.BestGraphNumber =
                (ULONG)Context->NewBestGraphCount;
        }
        Result = PH_S_USE_NEW_GRAPH_FOR_SOLVING;
    } else if (Comparison == 0) {
        Context->EqualBestGraphCount++;
        Context->CurrentBestGraphEqualCount++;
    }
    LeaveCriticalSection(&Context->BestGraphCriticalSection);
    return Result;
}

//
// The following counters and function pointers are only used with one
// worker. Each graph gets a private vtable populated from GraphInterface.
//

static PGRAPH_ASSIGN OriginalAssign;
static PGRAPH_REGISTER_SOLVED OriginalRegister;
static PGRAPH_CALCULATE_ASSIGNED_MEMORY_COVERAGE OriginalCoverage;
static BOOLEAN FirstWinnerUses16;
static BOOLEAN ResizeFlagsCleared;
static BOOLEAN UnexpectedAdmission;
static SEARCH_MODE DeadlineMode;
static ULONG Attempts;
static LONG Assignments;
static LONG Registrations;
static LONG FullScans;
static LONG Timestamps;
static ULONGLONG FirstAssignmentElapsed;

static
HRESULT
STDAPICALLTYPE
CountAssignment(
    _In_ PGRAPH Graph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;

    //
    // Simulate peer admission while the limiting solution is being
    // materialized, before registration can request a global stop.
    //

    if (GraphHasSolutionLimit(Context) &&
        Graph->SolutionNumber == Context->TargetNumberOfSolutions &&
        PhReserveProjectedAttempt(Context) != 0) {
        UnexpectedAdmission = TRUE;
    }

    Assignments++;
    if (Assignments == 1 && Context->MaxNumberOfEqualBestGraphs) {
        HRESULT Result;

        //
        // Make the first promotion span a timer tick.  The winner's
        // elapsed time must include its deferred assignment.
        //

#ifdef PH_WINDOWS
        Sleep(25);
#else
        usleep(25000);
#endif
        Result = OriginalAssign(Graph);
        FirstAssignmentElapsed = GetTickCount64() - Context->StartMilliseconds;
        return Result;
    }
    return OriginalAssign(Graph);
}

static
HRESULT
STDAPICALLTYPE
CountRegistration(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    Registrations++;
    return OriginalRegister(Graph, NewGraph);
}

static
VOID
STDAPICALLTYPE
CountCoverage(
    _In_ PGRAPH Graph
    )
{
    FullScans++;
    OriginalCoverage(Graph);
}

static
HRESULT
STDAPICALLTYPE
ObserveSolve(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    HRESULT Result;
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;
    Attempts++;
    if (Graph->ThreadAttempt == 1 &&
        Graph->Info->EndpointLocalityScratchSizeInBytes > 0) {
        SIZE_T Bytes;
        PULONG LastEpoch;
        PUSHORT Stamps;
        ULONG TotalLines;
        ULONG Index;

        //
        // Simulate stale stamps from epoch 1. The first window advances
        // to 0xffff and the next window has to clear the old stamps.
        //

        Bytes = (SIZE_T)Graph->Info->EndpointLocalityScratchSizeInBytes;
        if (Graph->EndpointLocalityScratchSizeInBytes <
            Bytes + sizeof(YMMWORD)) {
            return E_UNEXPECTED;
        }
        LastEpoch = (PULONG)((PBYTE)Graph->EndpointLocalityScratch + Bytes);
        if (*LastEpoch != 0) {
            return E_UNEXPECTED;
        }
        TotalLines = (ULONG)BYTES_TO_CACHE_LINES(
            (ULONGLONG)Graph->NumberOfVertices *
            (Context->Table->State.UsingAssigned16 ? sizeof(USHORT) :
                                                     sizeof(ULONG))
        );
        Stamps = (PUSHORT)((PULONG)Graph->EndpointLocalityScratch +
                           PH_ENDPOINT_L2_NUM_SETS + TotalLines);
        for (Index = 0; Index < TotalLines; Index++) {
            Stamps[Index] = 1;
        }
        *LastEpoch = 0xfffeu;
    }
    if (Context->MaxNumberOfEqualBestGraphs) {
        //
        // Force exact ties by repeating every seed of the first solution.
        //

        EnterCriticalSection(&Context->BestGraphCriticalSection);
        if (Context->BestGraph) {
            memcpy(Graph->Seeds,
                   Context->BestGraph->Seeds,
                   sizeof(Graph->Seeds));
        }
        LeaveCriticalSection(&Context->BestGraphCriticalSection);
    }

    OriginalAssign = Graph->Vtbl->Assign;
    OriginalRegister = Graph->Vtbl->RegisterSolved;
    OriginalCoverage = Graph->Vtbl->CalculateAssignedMemoryCoverage;
    Graph->Vtbl->Assign = CountAssignment;
    Graph->Vtbl->RegisterSolved = CountRegistration;
    Graph->Vtbl->CalculateAssignedMemoryCoverage = CountCoverage;
    Result = GraphSolve(Graph, NewGraph);
    Graph->Vtbl->Assign = OriginalAssign;
    Graph->Vtbl->RegisterSolved = OriginalRegister;
    Graph->Vtbl->CalculateAssignedMemoryCoverage = OriginalCoverage;
    if (Graph->SolvedTime.AsULongLong != 0) {
        Timestamps++;
    }
    return Result;
}

static
HRESULT
STDAPICALLTYPE
UnexpectedAddKeys(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys
    )
{
    UNREFERENCED_PARAMETER(Graph);
    UNREFERENCED_PARAMETER(NumberOfKeys);
    UNREFERENCED_PARAMETER(Keys);

    UnexpectedAdmission = TRUE;
    return PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
}

static GRAPH_IS_ACYCLIC DeadlinePeel;
static PGRAPH_IS_ACYCLIC OriginalDeadlinePeel;

static
HRESULT
STDAPICALLTYPE
FailAtDeadline(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    HRESULT Result;

    //
    // Expire just after seed loading, during the peel, or after
    // the failed draw but before the next iteration of the loop.
    //

    if (DeadlineMode == DeadlineBeforeHash) {
        PGRAPH_ADD_KEYS AddKeys;

        AddKeys = Graph->Vtbl->AddKeys;
        Graph->Vtbl->AddKeys = UnexpectedAddKeys;
        Graph->Context->SolveDeadlineMilliseconds = GetTickCount64();
        Result = GraphSolve(Graph, NewGraph);
        Graph->Vtbl->AddKeys = AddKeys;
        return Result;
    }

    Graph->Context->SolveDeadlineMilliseconds = GetTickCount64() + 60000ULL;
    OriginalDeadlinePeel = Graph->Vtbl->IsAcyclic;
    Graph->Vtbl->IsAcyclic = DeadlinePeel;
    Result = GraphSolve(Graph, NewGraph);
    Graph->Vtbl->IsAcyclic = OriginalDeadlinePeel;
    if (DeadlineMode == DeadlineAtPublication) {
        return Result;
    }
    Graph->Context->SolveDeadlineMilliseconds = GetTickCount64();
    if (DeadlineMode == DeadlineAtResize) {
        return Result;
    }
    if (PerfectHashContextExpireSolve(Graph->Context) ||
        WaitForSingleObject(Graph->Context->SolveTimeoutExpiredEvent, 0) !=
            WAIT_TIMEOUT) {
        fprintf(stderr, "Late timer replaced the completed draw\n");
        UnexpectedAdmission = TRUE;
    }
    return Result;
}

static
HRESULT
STDAPICALLTYPE
ExpireDuringAssignment(
    _In_ PGRAPH Graph
    )
{
    Graph->Context->SolveDeadlineMilliseconds = GetTickCount64();
    return OriginalAssign(Graph);
}

static GRAPH_LOAD_INFO UnexpectedLoadInfo;

static
HRESULT
STDAPICALLTYPE
ExpireAfterWinner(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    HRESULT Result;

    //
    // The draw is accepted before the deadline. Expiry while
    // assigning it must preserve that winner but deny another draw.
    //

    Graph->Context->SolveDeadlineMilliseconds = GetTickCount64() + 60000ULL;
    OriginalAssign = Graph->Vtbl->Assign;
    Graph->Vtbl->Assign = ExpireDuringAssignment;
    Result = GraphSolve(Graph, NewGraph);
    Graph->Vtbl->Assign = OriginalAssign;
    if (Result == PH_S_USE_NEW_GRAPH_FOR_SOLVING) {

        PPERFECT_HASH_CONTEXT Context = Graph->Context;
        ULONG FixedAttempts = Context->FixedAttempts;

        Context->FixedAttempts = (ULONG)Context->Attempts;
        if (GraphReserveAttempt(Context) || StopSolving(Context) ||
            WaitForSingleObject(Context->SolveTimeoutExpiredEvent, 0) !=
                WAIT_TIMEOUT) {
            fprintf(stderr, "Completed budget misreported as timeout\n");
            return E_UNEXPECTED;
        }

        Context->FixedAttempts = FixedAttempts;
        if (!*NewGraph) {
            return E_UNEXPECTED;
        }
        (*NewGraph)->Vtbl->LoadInfo = UnexpectedLoadInfo;

        //
        // Let the ranked loop observe expiry with no stop pending.
        // Exercise an already published timeout in the fallback loop.
        //

        if (FindBestMemoryCoverage(Context)) {
            return Result;
        }
        if (GraphReserveAttempt(Context) ||
            !StopSolving(Context) ||
            WaitForSingleObject(Context->SolveTimeoutExpiredEvent, 0) !=
                WAIT_OBJECT_0) {
            fprintf(stderr, "Expired attempt admitted or not signaled\n");
            return E_UNEXPECTED;
        }
    }
    return Result;
}

static
HRESULT
STDAPICALLTYPE
RequestResizeAfterWinner(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    LARGE_INTEGER EndCounter;
    LONGLONG Previous;
    HRESULT Result;
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Context;
    if (Context->NumberOfTableResizeEvents != 0) {
        if (Graph->Attempt == 1) {
            ResizeFlagsCleared = (
                !Context->State.UserRequestedResize &&
                !Context->State.FixedAttemptsReached &&
                !Context->State.MaxAttemptsReached &&
                !Context->State.BestCoverageTargetValueFound &&
                !Context->BaselineAttempts &&
                !Context->BaselineFileTime.AsULongLong &&
                !Context->SolveEndCounter.QuadPart &&
                !Context->SolveEndCycles.QuadPart &&
                !Context->SolveElapsedCycles.QuadPart &&
                !Context->SolveElapsedMicroseconds.QuadPart &&
                !Context->MostRecentSolvedAttempt
            );
        }
        return ObserveSolve(Graph, NewGraph);
    }

    //
    // Request the same retry as the console immediately after the first
    // promotion. The previous winner becomes an active worker again.
    //

    Result = GraphSolve(Graph, NewGraph);
    if (Result != PH_S_USE_NEW_GRAPH_FOR_SOLVING) {
        return Result;
    }
    FirstWinnerUses16 = IsUsingAssigned16(Graph);

    //
    // Set a console baseline and simulate a manual resize overlapping
    // publication of a stop reason. Both belong to this generation.
    //

    Context->BaselineAttempts = Context->Attempts;
    Context->BaselineFileTime = Graph->SolvedTime;
    Context->State.FixedAttemptsReached = TRUE;
    Context->State.MaxAttemptsReached = TRUE;
    Context->State.BestCoverageTargetValueFound = TRUE;
    Context->State.UserRequestedResize = TRUE;

    //
    // Pause two peers after reservation but before publication. The
    // console must include both draws even if the first resumes late.
    //

    Previous = Context->Attempts;
    if (PhCompareExchangeAttempt(&Context->AttemptCursor,
                                 Previous + 1,
                                 Previous) != Previous ||
        PhCompareExchangeAttempt(&Context->AttemptCursor,
                                 Previous + 2,
                                 Previous + 1) != Previous + 1) {
        return E_UNEXPECTED;
    }
    PerfectHashContextEndSolveTimers(Context);
    EndCounter = Context->SolveEndCounter;
    PhPublishAttempt(Context, Previous + 1);
    if (StopSolving(Context) || PhReserveProjectedAttempt(Context) ||
        Context->Attempts != Previous + 2 ||
        Context->SolveEndCounter.QuadPart != EndCounter.QuadPart) {
        return E_UNEXPECTED;
    }

    //
    // Simulate a preempted console.  A winner signals success while
    // the manual resize event is still clear.  The shared stop path
    // must signal the pending resize before inspecting that event.
    //

    if (WaitForSingleObject(Context->TryLargerTableSizeEvent, 0) !=
            WAIT_TIMEOUT ||
        !SetEvent(Context->SucceededEvent)) {
        return E_UNEXPECTED;
    }
    SetStopSolving(Context);
    if (WaitForSingleObject(Context->TryLargerTableSizeEvent, 0) !=
            WAIT_OBJECT_0 ||
        PhReserveProjectedAttempt(Context) ||
        Context->Attempts != Previous + 2 ||
        Context->SolveEndCounter.QuadPart != EndCounter.QuadPart ||
        !Context->SolveEndCounter.QuadPart ||
        !Context->SolveElapsedMicroseconds.QuadPart) {
        return E_UNEXPECTED;
    }
    *NewGraph = NULL;
    return PH_S_GRAPH_SOLVING_STOPPED;
}

//
// Hold two successful peels until both workers arrive. Delay the
// second until the first claims the last solution, promotion or tie.
// For ties, repeat the first winner's seeds on draws two and three.
// Bound all waits so a missing worker fails the test.
//

typedef enum _PEER_WAIT {
    PeerEntered,
    PeerPublishing,
    PeerHoldingAdmission,
    PeerAtPeel,
    PeerWinnerSeeds,
    PeerAtResize,
    PeerExited,
    PeerAtThreshold,
    PeerSolved
} PEER_WAIT;

static volatile LONG Entries;
static volatile LONG Peels;
static volatile LONG ResizeWriters;
static volatile LONG ResizeFailures;
static volatile LONG Timeouts;
static PGRAPH_IS_ACYCLIC OriginalPeel[3];

static
VOID
WaitForPeer(
    _In_ PGRAPH Graph,
    _In_ PEER_WAIT Condition
    )
{
    BOOLEAN Ready;
    ULONGLONG Start = GetTickCount64();
    PPERFECT_HASH_CONTEXT Context = Graph->Context;

    for (;;) {
        if (Condition == PeerEntered) {
            Ready = (InterlockedCompareExchange(&Entries, 0, 0) == 2);
        } else if (Condition == PeerPublishing) {
            Ready = (InterlockedCompareExchange(&Peels, 0, 0) == 1);
        } else if (Condition == PeerHoldingAdmission) {
            Ready = (InterlockedCompareExchange(&Peels, 0, 0) == 2);
        } else if (Condition == PeerAtResize) {
            Ready = (InterlockedCompareExchange(&ResizeWriters, 0, 0) >= 2);
        } else if (Condition == PeerAtThreshold) {
            EnterCriticalSection(&Context->BestGraphCriticalSection);
            Ready = (Context->WaitingBestGraphWorkers == 1);
            LeaveCriticalSection(&Context->BestGraphCriticalSection);
        } else if (Condition == PeerSolved) {
            Ready = (PhLoadSolverCounter(&Graph->Context->FinishedCount) >= 2);
        } else if (Condition == PeerExited) {
            Ready = (InterlockedCompareExchange(
                &Context->RemainingSolverLoops, 0, 0
            ) == 1);
        } else if (Condition == PeerWinnerSeeds) {
            EnterCriticalSection(&Context->BestGraphCriticalSection);
            Ready = (Context->BestGraph != NULL);
            if (Ready) {
                memcpy(Graph->Seeds, Context->BestGraph->Seeds,
                       sizeof(Graph->Seeds));
            }
            LeaveCriticalSection(&Context->BestGraphCriticalSection);
        } else if (Graph->Attempt == (Context->MaxNumberOfEqualBestGraphs ?
                                      2u : 1u)) {
            Ready = (InterlockedCompareExchange(&Peels, 0, 0) == 2);
        } else if (!GraphHasSolutionLimit(Context)) {
            Ready = StopSolving(Context);
        } else {
            Ready = (PhLoadSolverCounter(&Graph->Context->FinishedCount) > 0);
        }
        if (Ready) {
            return;
        }
        if (GetTickCount64() - Start >= 5000) {
            InterlockedIncrement(&Timeouts);
            return;
        }
#ifdef PH_WINDOWS
        Sleep(1);
#else
        usleep(1000);
#endif
    }
}

static
HRESULT
STDAPICALLTYPE
DeadlinePeel(
    _In_ PGRAPH Graph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    HRESULT Result = PH_E_GRAPH_CYCLIC_FAILURE;

    if (DeadlineMode == DeadlineAtPublication) {
        if (Context->MaximumConcurrency == 1) {
            Context->SolveDeadlineMilliseconds = GetTickCount64();
        } else {
            //
            // Exercise both failure accounting and an actual acyclic
            // draw. The peer holds admission across the deadline.
            //

            if (!FindBestMemoryCoverage(Context)) {
                Result = OriginalDeadlinePeel(Graph);
                if (FAILED(Result)) {
                    InterlockedIncrement(&Timeouts);
                }
            }
            InterlockedIncrement(&Peels);
            WaitForPeer(Graph, PeerHoldingAdmission);
        }
    }
    return Result;
}

static
HRESULT
STDAPICALLTYPE
UnexpectedLoadInfo(
    _In_ PGRAPH Graph
    )
{
    fprintf(stderr, "Loading a graph after the last reservation\n");
    InterlockedIncrement(&Timeouts);
    return GraphLoadInfo(Graph);
}

static
HRESULT
STDAPICALLTYPE
CheckDeadlineExit(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PPERFECT_HASH_CONTEXT Context;

    Context = Graph->Info->Context;
    Result = GraphEnterSolvingLoop(Graph);

    //
    // The outer callback can wake the console as soon as we return.
    // A completed budget must already have published the stop, while
    // a winner that ran out of time must also signal the timeout.
    //

    if (!StopSolving(Context) ||
        (DeadlineMode == DeadlineAfterWinner &&
         WaitForSingleObject(Context->SolveTimeoutExpiredEvent, 0) !=
             WAIT_OBJECT_0)) {
        InterlockedIncrement(&Timeouts);
    }
    return Result;
}

static
HRESULT
STDAPICALLTYPE
DelaySecondWorker(
    _In_ PGRAPH Graph
    )
{
    //
    // Either hold admission while the first worker returns from
    // peeling, or delay the second worker until the first retires.
    //

    Graph->Context = Graph->Info->Context;
    if (InterlockedIncrement(&Entries) == 1) {
        WaitForPeer(Graph, PeerEntered);
        return GraphEnterSolvingLoop(Graph);
    }
    if (DeadlineMode == DeadlineAtPublication) {
        PPERFECT_HASH_CONTEXT Context = Graph->Context;

        WaitForPeer(Graph, PeerPublishing);
        if (InterlockedCompareExchange(&Timeouts, 0, 0)) {
            return S_OK;
        }
        EnterCriticalSection(&Context->SolveLimitCriticalSection);
        Context->SolveDeadlineMilliseconds = GetTickCount64() + 100;
        InterlockedIncrement(&Peels);
        while (GetTickCount64() < Context->SolveDeadlineMilliseconds) {
#ifdef PH_WINDOWS
            Sleep(1);
#else
            usleep(1000);
#endif
        }
        LeaveCriticalSection(&Context->SolveLimitCriticalSection);
        return S_OK;
    }
    WaitForPeer(Graph, PeerExited);
    if (!FindBestMemoryCoverage(Graph->Context)) {
        //
        // Also exercise entry with no context attached, as on
        // Windows. A closed budget needs no graph buffers.
        //

        Graph->Context = NULL;
        Graph->Vtbl->LoadInfo = UnexpectedLoadInfo;
        return GraphEnterSolvingLoop(Graph);
    }
    if (Graph->Context->Table->State.UsingAssigned16) {
        //
        // Replay Windows entry before the last callback decrements
        // RemainingSolverLoops. Both coordinators stop again after
        // the decrement and before the main thread joins this worker.
        //

        if (!SetEvent(Graph->Context->SolveTimeoutExpiredEvent)) {
            InterlockedIncrement(&Timeouts);
        }
        SetStopSolving(Graph->Context);
        if (Graph->Context->SolveEndCounter.QuadPart) {
            InterlockedIncrement(&Timeouts);
        }
    } else if (GraphShouldWeContinueTryingToSolve(Graph)) {
        InterlockedIncrement(&Timeouts);
    }
    return S_OK;
}

static
HRESULT
STDAPICALLTYPE
SolveAfterResize(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    PPERFECT_HASH_CONTEXT Context = Graph->Context;

    //
    // Force the first generation to exhaust its resize threshold, then
    // let all eight workers race on the newly allocated graph buffers.
    //

    if (!Context->NumberOfTableResizeEvents) {
        //
        // Simulate the console and the target winner publishing
        // their flags concurrently.  The last writer checks both
        // before the coordinator drains the old generation.  For
        // every other predicate, leave both flags clear so that
        // only automatic exhaustion can request a resize.
        //

        if (Context->BestCoverageType == BestCoverageTypeHighestRankId &&
            Graph->Attempt <= 2) {
            InterlockedIncrement(&ResizeWriters);
            WaitForPeer(Graph, PeerAtResize);
            if (Graph->Attempt == 1) {
                Context->State.UserRequestedResize = TRUE;
            } else {
                EnterCriticalSection(&Context->BestGraphCriticalSection);
                Context->State.BestCoverageTargetValueFound = TRUE;
                LeaveCriticalSection(&Context->BestGraphCriticalSection);
            }
            if (InterlockedIncrement(&ResizeWriters) == 4 &&
                (!Context->State.UserRequestedResize ||
                 !Context->State.BestCoverageTargetValueFound)) {
                return E_UNEXPECTED;
            }
        }
        InterlockedIncrement64(&Context->FailedAttempts);
        InterlockedIncrement(&ResizeFailures);
        return PH_S_CONTINUE_GRAPH_SOLVING;
    }
    return GraphSolve(Graph, NewGraph);
}

static
HRESULT
STDAPICALLTYPE
SolveAfterPeerExit(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    //
    // Let the peer exhaust the one-attempt budget and retire before
    // AddKeys. The admitted draw must survive the subsequent stop check.
    //

    WaitForPeer(Graph, PeerExited);
    return GraphSolve(Graph, NewGraph);
}

static
HRESULT
STDAPICALLTYPE
SolveAtThreshold(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    HRESULT Result;

    //
    // Hold attempt one until the other worker reaches the resize limit.
    // Keep this worker here until the peer solves the second attempt.
    // A single worker cannot satisfy both waits.
    //

    if (Graph->Attempt != 1) {
        return GraphSolve(Graph, NewGraph);
    }
    WaitForPeer(Graph, PeerAtThreshold);
    Result = GraphSolve(Graph, NewGraph);
    WaitForPeer(Graph, PeerSolved);
    return Result;
}

static
HRESULT
STDAPICALLTYPE
WaitAfterPeel(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;

    Result = OriginalPeel[Graph->Attempt - 1](Graph);
    if (SUCCEEDED(Result)) {
        InterlockedIncrement(&Peels);
        WaitForPeer(Graph, PeerAtPeel);
    }
    return Result;
}

static
HRESULT
STDAPICALLTYPE
SolveAtBarrier(
    _In_ PGRAPH Graph,
    _Inout_ PGRAPH *NewGraph
    )
{
    HRESULT Result;
    ULONG Index;

    if (!Graph->Attempt || Graph->Attempt > ARRAYSIZE(OriginalPeel)) {
        return GraphSolve(Graph, NewGraph);
    }
    if (Graph->Context->MaxNumberOfEqualBestGraphs) {
        if (Graph->Attempt == 1) {
            return GraphSolve(Graph, NewGraph);
        }
        WaitForPeer(Graph, PeerWinnerSeeds);
    }
    Index = (ULONG)Graph->Attempt - 1;
    OriginalPeel[Index] = Graph->Vtbl->IsAcyclic;
    Graph->Vtbl->IsAcyclic = WaitAfterPeel;
    Result = GraphSolve(Graph, NewGraph);
    Graph->Vtbl->IsAcyclic = OriginalPeel[Index];
    return Result;
}

static
ULONGLONG
DigestAssigned(
    _In_ PPERFECT_HASH_TABLE Table
    )
{
    PBYTE Bytes;
    SIZE_T Index;
    ULONGLONG Digest;

    Bytes = (PBYTE)Table->TableDataBaseAddress;
    Digest = 14695981039346656037ULL;
    for (Index = 0; Index < Table->TableDataSizeInBytes; Index++) {
        Digest = (Digest ^ Bytes[Index]) * 1099511628211ULL;
    }
    return Digest;
}

static
HRESULT
Search(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ PTEST_GEOMETRY Geometry,
    _In_ COVERAGE_TYPE Type,
    _In_ PGRAPH_SOLVE Solve,
    _In_ SEARCH_MODE Mode,
    _Out_ PSEARCH_RESULT Snapshot
    )
{
    HRESULT Result;
    BOOLEAN Resize;
    BOOLEAN StopOnTies;
    BOOLEAN ReplayTimeout;
    BOOLEAN StopOnSolutions;
    BOOLEAN StopOnRanking;
    BOOLEAN AttemptLimitFirst;
    BOOLEAN Solver16;
    BOOLEAN Tracing = FALSE;
    ULONG Index;
    ULONG Actual;
    ULONG Budget;
    DOUBLE Ratio;
    LONG ExpectedAssignments;
    PGRAPH_SOLVE OriginalSolve;
    PGRAPH_ENTER_SOLVING_LOOP OriginalEnter;
    PTABLE_INFO_ON_DISK Info;
    PPERFECT_HASH_TABLE Table = NULL;
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[10] = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };

    Resize = (Solve == SolveAfterResize || Mode == ResizeAfterWinner);
    StopOnTies = (Mode == EqualLimit);
    StopOnRanking = (Mode == RankLimit || Mode == TieLimit ||
                     Mode == Optimum);
    StopOnSolutions = (Mode == SolutionLimit && Solve != SolveEager);
    AttemptLimitFirst = (StopOnSolutions && Solve == SolveAfterPeerExit);

    //
    // Philox solves attempts 1 and 2 for the small fixtures, 1 and 5
    // for the mixed-width case. Replay exactly this prefix eagerly.
    //

    Budget = Resize ? 128 : FIXED_ATTEMPTS;
    if (Solve == SolveAfterPeerExit || Solve == FailAtDeadline ||
        Mode == Optimum) {
        Budget = 1;
    } else if (Mode == SolutionLimit) {
        Budget = (Geometry->NumberOfKeys == 35000) ? 5 : 2;
    } else if (StopOnRanking) {
        Budget = (Mode == RankLimit ? 2 : 3);
    } else if (Solve == SolveAtThreshold) {
        //
        // Projected searches cap concurrency at budget minus one.
        //

        Budget = Keys->State.HasNewProjection ? 3 : 2;
    }
    Solver16 = (Geometry->Emit16 &&
                Geometry->NumberOfKeys <= 32767 &&
                !Geometry->CrossWidth);
    Flags.NoFileIo = TRUE;
    Flags.Quiet = TRUE;
    Flags.HashAllKeysFirst = TRUE;
    Flags.FindBestGraph = TRUE;
    if (StopOnTies && Solver16) {
        //
        // The spare serves both ties. Its second draw must restore
        // writable vertex pairs after hashing made them read-only.
        //

        Flags.EnableWriteCombineForVertexPairs = TRUE;
        Flags.RemoveWriteCombineAfterSuccessfulHashKeys = TRUE;
    }
    Flags.UseBipartiteGraph = (Geometry->FastRange != FALSE);
    Flags.UseFastRange = (Geometry->FastRange != FALSE);
    Flags.DoNotTryUseHash16Impl = !Geometry->Emit16;

    Params[0].Id = TableCreateParameterGraphImplId;
    Params[0].AsULong = 3;
    Params[1].Id = TableCreateParameterRngId;
    Params[1].AsRngId = PerfectHashRngPhilox43210Id;
    Params[2].Id = TableCreateParameterRngSeedId;
    Params[2].AsULongLong = 0x2021050819811025ULL;
    Params[3].Id = TableCreateParameterMinNumberOfKeysForFindBestGraphId;
    Params[3].AsULong = Geometry->Fallback ? 1000 : 1;
    Params[4].Id = TableCreateParameterBestCoverageTypeId;
    Params[4].AsBestCoverageType = Type;
    Params[5].Id = (StopOnTies || StopOnSolutions || StopOnRanking) ?
                   TableCreateParameterMaxAttemptsId :
                   TableCreateParameterFixedAttemptsId;
    Params[5].AsULong = (StopOnSolutions && !AttemptLimitFirst) ?
                         FIXED_ATTEMPTS : Budget;
    Params[6].Id = TableCreateParameterAttemptsBeforeTableResizeId;
    Params[6].AsULong = (Solve == SolveAtThreshold) ? 1 :
                        (Resize ? 64 : FIXED_ATTEMPTS);
    Params[7].Id = TableCreateParameterBestCoverageAttemptsId;
    Params[7].AsULongLong = (Mode == RankLimit ? 1 : FIXED_ATTEMPTS);
    Params[8].Id = TableCreateParameterMaxNumberOfEqualBestGraphsId;
    Params[8].AsULong = StopOnTies ? 2 : (Mode == TieLimit ? 1 : 0);
    if (StopOnSolutions) {
        //
        // Neither target is attainable. MaxAttempts bounds regressions.
        //

        Params[7].Id = TableCreateParameterBestCoverageTargetValueId;
        Params[7].AsDouble = (Type == BestCoverageTypeHighestRankId) ?
                             2.0 : 0.0;
        Params[8].Id = TableCreateParameterTargetNumberOfSolutionsId;
        Params[8].AsULong = (Solve == SolveAtBarrier) ? 1 : 2;
        if (Geometry->Fallback && Solve == SolveAtBarrier) {
            //
            // Below the ranking threshold, the solution cap still
            // applies when a fixed draw budget is specified.
            //

            Params[5].Id = TableCreateParameterFixedAttemptsId;
        }
    } else if (Solve == SolveAtThreshold && !Geometry->Fallback) {
        //
        // Ranked fixed budgets ignore a solution cap.
        //

        Params[8].Id = TableCreateParameterTargetNumberOfSolutionsId;
        Params[8].AsULong = 1;
    } else if (Mode == FixedBudget && Solve == ObserveSolve &&
               (Type == BestCoverageTypeHighestRankId ||
                Type == BestCoverageTypeLowestWindowedEndpointCacheLinesId)) {
        //
        // A ranked fixed budget takes precedence over a solution limit.
        //

        Params[8].Id = TableCreateParameterTargetNumberOfSolutionsId;
        Params[8].AsULong = 2;
    } else if (Mode == DeadlineAtResize) {
        Params[6].AsULong = 1;
        Params[8].Id = TableCreateParameterMaxNumberOfTableResizesId;
        Params[8].AsULong = 0;
    } else if (Mode == ResizeAfterWinner && Solve == SolveEager) {
        Params[8].Id = TableCreateParameterInitialNumberOfTableResizesId;
        Params[8].AsULong = 1;
    }
    Create.SizeOfStruct = sizeof(Create);
    Create.NumberOfElements = ARRAYSIZE(Params) - 1;
    Create.Params = Params;
    ReplayTimeout = (Mode == Optimum ||
                     (StopOnSolutions && Solve == ObserveSolve &&
                      Type == BestCoverageTypeHighestRankId));
    if (ReplayTimeout) {
        //
        // The optimum or solution target lands on the final draw.
        // A late timeout must not change the stop reason.
        //

        if (Mode == Optimum) {
            Params[7].AsULongLong = 2;
        }
        Params[5].AsULong = Budget;
        Params[9].Id = TableCreateParameterMaxSolveTimeInSecondsId;
        Params[9].AsULong = 120;
        Create.NumberOfElements++;
    }

    Result = PerfectHashContextInitializeRng(Context, &Flags, &Create);
    if (FAILED(Result)) {
        return Result;
    }
    Result = Context->Vtbl->CreateInstance(Context,
                                            NULL,
                                            &IID_PERFECT_HASH_TABLE,
                                            PPV(&Table));
    if (FAILED(Result)) {
        return Result;
    }

    FirstWinnerUses16 = FALSE;
    ResizeFlagsCleared = FALSE;
    UnexpectedAdmission = FALSE;
    Attempts = 0;
    Peels = 0;
    ResizeWriters = 0;
    ResizeFailures = 0;
    Timeouts = 0;
    Assignments = 0;
    Registrations = 0;
    FullScans = 0;
    Timestamps = 0;
    FirstAssignmentElapsed = 0;
    DeadlineMode = Mode;
    Entries = 0;
    OriginalEnter = GraphInterface.EnterSolvingLoop;
    if (Solve == FailAtDeadline && Context->MaximumConcurrency == 2) {
        GraphInterface.EnterSolvingLoop = DelaySecondWorker;
    } else if (Mode == DeadlineAfterWinner ||
               (Mode == DeadlineAfterFailure &&
                !Keys->State.HasNewProjection)) {
        GraphInterface.EnterSolvingLoop = CheckDeadlineExit;
    }
    OriginalSolve = GraphInterface.Solve;
    GraphInterface.Solve = (Mode == ResizeAfterWinner &&
                            Solve == ObserveSolve) ?
                           RequestResizeAfterWinner : Solve;
    Result = Table->Vtbl->Create(Table,
                                 Context,
                                 PerfectHashChm01AlgorithmId,
                                 PerfectHashHashXorShiftMultiplyRXFunctionId,
                                 PerfectHashAndMaskFunctionId,
                                 Keys,
                                 &Flags,
                                 &Create);
    GraphInterface.Solve = OriginalSolve;
    GraphInterface.EnterSolvingLoop = OriginalEnter;
    if (Mode == DeadlineAtPublication || Mode == DeadlineBeforeHash ||
        Mode == DeadlineAtResize) {
        LONGLONG Failures = (Mode == DeadlineAtResize ? 1 : 0);

        if (UnexpectedAdmission || Timeouts ||
            Result != PH_I_SOLVE_TIMEOUT_EXPIRED ||
            (Context->MaximumConcurrency == 2 && Peels != 2) ||
            Context->State.FixedAttemptsReached || Context->Attempts != 1 ||
            Context->FailedAttempts != Failures ||
            Context->CyclicGraphFailures != Failures ||
            Context->VertexCollisionFailures || Context->FinishedCount) {
            fprintf(stderr, "Expired draw affected the result counts\n");
            Result = E_UNEXPECTED;
        } else {
            Result = S_OK;
        }
        goto End;
    }
    if (Mode == DeadlineAfterFailure) {
        if (UnexpectedAdmission || Timeouts ||
            (Context->MaximumConcurrency == 2 && Entries != 2) ||
            !Context->SolveEndCounter.QuadPart ||
            Result != PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION ||
            !Context->State.FixedAttemptsReached ||
            Context->Attempts != 1 || Context->FailedAttempts != 1 ||
            Context->FinishedCount != 0) {
            fprintf(stderr, "Final failure returned %#x, fixed %d\n",
                    (unsigned)Result, (INT)Context->State.FixedAttemptsReached);
            Result = E_UNEXPECTED;
        } else {
            Result = S_OK;
        }
        goto End;
    }
    if (Result != S_OK) {
        goto End;
    }

    Result = E_UNEXPECTED;
    Info = Table->TableInfoOnDisk;
    if (UnexpectedAdmission || FirstSolvedGraphWins(Context) ||
        FindBestMemoryCoverage(Context) == Geometry->Fallback ||
        Table->State.CoverageUsesAssigned16 != Solver16 ||
        Table->State.UsingAssigned16 != Geometry->Emit16 ||
        Table->State.UsingFastRange != Geometry->FastRange ||
        !Context->FinishedCount || !Context->NewBestGraphCount ||
        !Info->NumberOfSeeds || Info->NumberOfSeeds > MAX_NUMBER_OF_SEEDS ||
        (Context->NumberOfTableResizeEvents != 0) != Resize ||
        (Mode == DeadlineAfterWinner &&
         (Timeouts || Context->Attempts != 1 ||
          Context->State.FixedAttemptsReached ||
          Context->SolveElapsedMicroseconds.QuadPart <= 0 ||
          Table->SolveDurationInSeconds <= 0.0)) ||
        (!StopOnTies && !StopOnSolutions && Mode != DeadlineAfterWinner &&
         !StopOnRanking && !Context->State.FixedAttemptsReached)) {
        goto End;
    }

    if (Mode == DeadlineAfterWinner) {
        LARGE_INTEGER EndCounter = Context->SolveEndCounter;
        ULARGE_INTEGER EndCycles = Context->SolveEndCycles;
        ULARGE_INTEGER Elapsed = Context->SolveElapsedMicroseconds;
        ULARGE_INTEGER Cycles = Context->SolveElapsedCycles;

        //
        // Simulate a late timer arriving after worker completion.
        //

#ifdef PH_WINDOWS
        Sleep(1);
#else
        usleep(1000);
#endif
        SetStopSolving(Context);
        PerfectHashContextEndSolveTimers(Context);
        if (EndCounter.QuadPart != Context->SolveEndCounter.QuadPart ||
            EndCycles.QuadPart != Context->SolveEndCycles.QuadPart ||
            Elapsed.QuadPart != Context->SolveElapsedMicroseconds.QuadPart ||
            Cycles.QuadPart != Context->SolveElapsedCycles.QuadPart) {
            goto End;
        }

        //
        // Replay the accepted winner with a one-solution cap and
        // attempts to spare. Neither a late timer nor a queued worker
        // can stop the clock during assignment. A console finish can
        // then cancel a callback, leaving the coordinator to stop it.
        //

        Context->FixedAttempts = 0;
        Context->MaxAttempts = Budget;
        Context->TargetNumberOfSolutions = 1;
        ClearStopSolving(Context);
        Context->RemainingSolverLoops = 1;
        if (!ResetEvent(Context->ShutdownEvent) ||
            !ResetEvent(Context->SolveTimeoutExpiredEvent) ||
            PerfectHashContextExpireSolve(Context) ||
            !SetEvent(Context->SolveTimeoutExpiredEvent)) {
            goto End;
        }
        SetStopSolving(Context);
        if (Context->SolveEndCounter.QuadPart ||
            !SetEvent(Context->ShutdownEvent)) {
            goto End;
        }
        SetStopSolving(Context);
        Context->RemainingSolverLoops = 0;
        Context->TargetNumberOfSolutions = 0;
        Context->MaxAttempts = 0;
        Context->FixedAttempts = Budget;
        if (!Context->SolveEndCounter.QuadPart ||
            !ResetEvent(Context->ShutdownEvent) ||
            !ResetEvent(Context->SolveTimeoutExpiredEvent)) {
            goto End;
        }
    }

    ZeroStructPointerInline(Snapshot);
    Snapshot->Solutions = Context->FinishedCount;
    Snapshot->NewBest = Context->NewBestGraphCount;
    Snapshot->EqualBest = Context->EqualBestGraphCount;
    Snapshot->CurrentEqual = Context->CurrentBestGraphEqualCount;
    Snapshot->NumberOfSeeds = Info->NumberOfSeeds;
    memcpy(Snapshot->Seeds,
           &Info->FirstSeed,
           Info->NumberOfSeeds * sizeof(ULONG));
    Snapshot->Digest = DigestAssigned(Table);
    if (Solver16) {
        CopyCoverage16(&Snapshot->Coverage16, Table->Coverage16);
    } else {
        CopyCoverage(&Snapshot->Coverage, Table->Coverage);
    }

    if (Mode == SolutionLimit || Mode == Optimum) {
        ULONG ExpectedSolutions;

        //
        // Replay the final callback after a late Windows worker
        // signaled timeout over a completed search.
        //

        if (ReplayTimeout) {
            if (Context->State.MaxAttemptsReached ||
                !SetEvent(Context->SolveTimeoutExpiredEvent)) {
                goto End;
            }
            SetStopSolving(Context);
            if (WaitForSingleObject(Context->SolveTimeoutExpiredEvent, 0) !=
                    WAIT_TIMEOUT) {
                goto End;
            }
        }
        ExpectedSolutions = (Solve == SolveAtBarrier || AttemptLimitFirst ||
                             Mode == Optimum) ? 1 : 2;
        if (Snapshot->Solutions != ExpectedSolutions ||
            Context->State.BestCoverageTargetValueFound ||
            Context->State.MaxAttemptsReached != AttemptLimitFirst ||
            (AttemptLimitFirst && Context->State.FixedAttemptsReached)) {
            goto End;
        }
    }
    if (Solve == SolveAtThreshold &&
        (Timeouts || Context->Attempts != Budget ||
         Snapshot->Solutions < 2 || Snapshot->Solutions > Budget ||
         Context->State.MaxAttemptsReached ||
         Context->State.BestCoverageTargetValueFound)) {
        goto End;
    }
    if ((Solve == SolveAtBarrier || Solve == SolveAfterPeerExit) &&
        ((Solve == SolveAtBarrier && Peels != 2) || Timeouts ||
         Context->Attempts != Budget ||
         Snapshot->Solutions != (StopOnRanking ? Budget : 1) ||
         Context->FirstAttemptSolved != 1 || Snapshot->NewBest != 1 ||
         Snapshot->EqualBest != (Mode == TieLimit) ||
         Snapshot->CurrentEqual != (Mode == TieLimit ? 1u : 0u) ||
         (Solver16 ? Snapshot->Coverage16.Attempt :
                     Snapshot->Coverage.Attempt) != 1 ||
         (Solver16 ? Snapshot->Coverage16.SolutionNumber :
                     Snapshot->Coverage.SolutionNumber) != 1)) {
        goto End;
    }
    if (Mode == ResizeAfterWinner &&
        (Context->NumberOfTableResizeEvents != 1 ||
         (Solve == ObserveSolve &&
          (!ResizeFlagsCleared ||
           !Context->TotalNumberOfAttemptsWithSmallerTableSizes ||
           (Geometry->CrossWidth && !FirstWinnerUses16) ||
           Info->NumberOfTableElements.QuadPart <=
               Context->InitialTableSize)))) {
        goto End;
    }
    if (StopOnTies &&
        (!FirstAssignmentElapsed ||
         Context->BestGraphInfo[0].ElapsedMilliseconds <
             FirstAssignmentElapsed)) {
        fprintf(stderr, "Winner timestamp precedes assignment\n");
        goto End;
    }
    if (StopOnTies && (Snapshot->Solutions != 3 ||
                       Snapshot->NewBest != 1 ||
                       Snapshot->EqualBest != 2 ||
                       Snapshot->CurrentEqual != 2 ||
                       (ULONGLONG)Context->Attempts !=
                           Context->FirstAttemptSolved + 2)) {
        goto End;
    }

#ifdef PH_WINDOWS
    Tracing = (EventEnabledGraphFoundEvent() ||
               EventEnabledGraphFoundEqualBestEvent() ||
               EventEnabledGraphMemoryCoverageCacheLineCountsEvent());
#endif
    if (Solve == ObserveSolve && !StopOnTies && Attempts != Budget) {
        goto End;
    }
    if (Solve == ObserveSolve && !Tracing) {
        if (Mode == FixedBudget && Type == BestCoverageTypeHighestRankId &&
            (Registrations != Snapshot->NewBest + Snapshot->EqualBest ||
             Registrations >= Snapshot->Solutions)) {
            fprintf(stderr, "Unexpected rank registrations %d\n",
                    (INT)Registrations);
            goto End;
        }
        ExpectedAssignments = DoesBestCoverageTypeRequireHostVertexPairs(Type)
                                  ? Snapshot->NewBest
                                  : (LONG)Snapshot->Solutions;
        if (Assignments != ExpectedAssignments ||
            FullScans != ExpectedAssignments ||
            Timestamps != Snapshot->NewBest) {
            fprintf(stderr,
                    "Assignments %d, scans %d (expected %d each), "
                    "timestamps %d (expected %d)\n",
                    (INT)Assignments,
                    (INT)FullScans,
                    (INT)ExpectedAssignments,
                    (INT)Timestamps,
                    (INT)Snapshot->NewBest);
            goto End;
        }
    }

    if (Solve != SolveEager) {
        if ((Solve == ObserveSolve && Context->Attempts != Attempts) ||
            (Solve == SolveAfterResize &&
             (Timeouts || ResizeFailures != 64 ||
              ResizeWriters != (Type == BestCoverageTypeHighestRankId ? 4 : 0) ||
              Context->State.UserRequestedResize ||
              Context->State.BestCoverageTargetValueFound ||
              Context->NumberOfTableResizeEvents != 1 ||
              Context->TotalNumberOfAttemptsWithSmallerTableSizes != 64 ||
              Context->Attempts != Budget))) {
            goto End;
        }
        Ratio = (DOUBLE)Snapshot->Solutions / (DOUBLE)Context->Attempts;
        if (Context->RunningSolutionsFoundRatio != Ratio ||
            Table->SolutionsFoundRatio != Ratio) {
            goto End;
        }
    }
    if (!Geometry->Fallback && Solve != SolveEager &&
        Snapshot->NewBest <= MAX_BEST_GRAPH_INFO) {
        PBEST_GRAPH_INFO Winner;
        LONGLONG Attempt;
        INT Difference;

        Winner = &Context->BestGraphInfo[Snapshot->NewBest - 1];
        if (Solver16) {
            Attempt = Snapshot->Coverage16.Attempt;
            Difference = memcmp(&Winner->Coverage16,
                                &Snapshot->Coverage16,
                                sizeof(Snapshot->Coverage16));
        } else {
            Attempt = Snapshot->Coverage.Attempt;
            Difference = memcmp(&Winner->Coverage,
                                &Snapshot->Coverage,
                                sizeof(Snapshot->Coverage));
        }
        if (!Attempt || Winner->Attempt != Attempt || Difference ||
            Winner->EqualCount != Snapshot->CurrentEqual ||
            memcmp(Winner->Seeds, Snapshot->Seeds,
                   Snapshot->NumberOfSeeds * sizeof(ULONG)) != 0) {
            goto End;
        }
    }

    if (Resize) {
        for (Index = 0; Index < Geometry->NumberOfKeys; Index++) {
            ULONG Key;

            Key = ((PULONG)Keys->KeyArrayBaseAddress)[Index];
            if (Table->Vtbl->Index(Table, Key, &Actual) != S_OK ||
                Actual != Index) {
                goto End;
            }
        }
    }
    Result = S_OK;

End:

    Table->Vtbl->Release(Table);
    return Result;
}

static
HRESULT
CheckReplay(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ PTEST_GEOMETRY Geometry,
    _In_ COVERAGE_TYPE Type,
    _In_ SEARCH_MODE Mode
    )
{
    HRESULT Result;
    SEARCH_RESULT Expected;
    SEARCH_RESULT Actual;

    Result = Search(Context, Keys, Geometry, Type, SolveEager, Mode, &Expected);
    if (Result != S_OK) {
        return Result;
    }
    Result = Search(Context, Keys, Geometry, Type, ObserveSolve, Mode, &Actual);
    if (Result != S_OK) {
        return Result;
    }
    if (memcmp(&Expected, &Actual, sizeof(Actual)) != 0) {
        fprintf(stderr, "Eager and production winners differ, mode %d\n",
                (INT)Mode);
        return E_UNEXPECTED;
    }
    return S_OK;
}

static
HRESULT
CheckLimits(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _Inout_ PPERFECT_HASH_KEYS Keys,
    _In_ PTEST_GEOMETRY Geometry
    )
{
    ULONG WasProjected = Keys->State.HasNewProjection;
    SEARCH_RESULT Actual;
    HRESULT Result;

    Result = Context->Vtbl->SetMaximumConcurrency(Context, 1);
    if (FAILED(Result)) {
        return Result;
    }
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    FailAtDeadline, DeadlineBeforeHash, &Actual);
    if (Result != S_OK) {
        return Result;
    }
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    FailAtDeadline, DeadlineAtResize, &Actual);
    if (Result != S_OK) {
        return Result;
    }
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    FailAtDeadline, DeadlineAtPublication, &Actual);
    if (Result != S_OK) {
        return Result;
    }
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    FailAtDeadline, DeadlineAfterFailure, &Actual);
    if (Result != S_OK) {
        return Result;
    }

    //
    // A stop for resize ends one generation. Its timestamp must not
    // mask a timer that fires while draining at the resize limit.
    //

    if (!SetEvent(Context->TryLargerTableSizeEvent) ||
        !PerfectHashContextExpireSolve(Context) ||
        WaitForSingleObject(Context->SolveTimeoutExpiredEvent, 0) !=
            WAIT_OBJECT_0 ||
        !ResetEvent(Context->SolveTimeoutExpiredEvent) ||
        !ResetEvent(Context->TryLargerTableSizeEvent)) {
        fprintf(stderr, "Timeout lost during resize\n");
        return E_UNEXPECTED;
    }

    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    ExpireAfterWinner, DeadlineAfterWinner, &Actual);
    if (Result != S_OK) {
        return Result;
    }

    Result = Context->Vtbl->SetMaximumConcurrency(Context, 2);
    if (FAILED(Result)) {
        return Result;
    }
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    FailAtDeadline, DeadlineAtPublication, &Actual);
    if (Result != S_OK) {
        return Result;
    }
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    FailAtDeadline, DeadlineAfterFailure, &Actual);
    if (Result != S_OK) {
        return Result;
    }
    if (!Geometry->Fallback) {
        Result = Search(Context, Keys, Geometry,
                        BestCoverageTypeHighestRankId,
                        SolveAtBarrier, RankLimit, &Actual);
        if (Result != S_OK) {
            return Result;
        }
        Result = Search(Context, Keys, Geometry,
                        BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                        SolveAtBarrier, TieLimit, &Actual);
        if (Result != S_OK) {
            return Result;
        }
    }
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    SolveAtBarrier, SolutionLimit, &Actual);
    if (Result != S_OK) {
        return Result;
    }
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    SolveAfterPeerExit, FixedBudget, &Actual);
    if (Result != S_OK) {
        return Result;
    }
    //
    // Only one attempt is available for a two-solution search.
    // The admitted worker must still publish the winning graph.
    //

    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    SolveAfterPeerExit, SolutionLimit, &Actual);
    if (Result != S_OK) {
        return Result;
    }
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    SolveAtThreshold, FixedBudget, &Actual);
    if (Result != S_OK) {
        return Result;
    }
    Keys->State.HasNewProjection = TRUE;
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    SolveAtThreshold, FixedBudget, &Actual);
    Keys->State.HasNewProjection = WasProjected;
    return Result;
}

static
HRESULT
TestGeometry(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PTEST_GEOMETRY Geometry
    )
{
    static const COVERAGE_TYPE Types[] = {
        BestCoverageTypeLowestNumberOfEndpointUsedCacheLinesId,
        BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId,
        BestCoverageTypeHighestNumberOfEndpointEmptyCacheLinesId,
        BestCoverageTypeLowestNumberOfEndpointEmptyCacheLinesId,
        BestCoverageTypeHighestNumberOfKeysWithVerticesMappingToSameCacheLineId,
        BestCoverageTypeLowestNumberOfKeysWithVerticesMappingToSameCacheLineId,
        BestCoverageTypeLowestWindowedEndpointCacheLinesId,
        BestCoverageTypeHighestWindowedEndpointCacheLinesId,
        BestCoverageTypeHighestHardwareLocalityScoreId,
        BestCoverageTypeLowestHardwareLocalityScoreId,
        BestCoverageTypeHighestScoreId,
        BestCoverageTypeHighestRankId,
        BestCoverageTypeHighestMaxGraphTraversalDepthId,
        BestCoverageTypeLowestSlopeId
    };
    static ULONG Values[35000];
    HRESULT Result;
    ULONG Index;
    ULONG Predicate = 0;
    PPERFECT_HASH_KEYS Keys;
    PERFECT_HASH_KEYS_LOAD_FLAGS Flags = { 0 };
    SEARCH_RESULT Actual;

    Result = Context->Vtbl->CreateInstance(Context,
                                            NULL,
                                            &IID_PERFECT_HASH_KEYS,
                                            PPV(&Keys));
    if (FAILED(Result)) {
        return Result;
    }
    for (Index = 0; Index < Geometry->NumberOfKeys; Index++) {
        Values[Index] = (Index + 1) * 100003u;
    }
    Flags.KeysAreSorted = TRUE;
    Result = PerfectHashKeysLoadFromArray(Keys,
                                          &Flags,
                                          sizeof(ULONG),
                                          Geometry->NumberOfKeys,
                                          Values);
    if (FAILED(Result)) {
        goto End;
    }
    Result = Context->Vtbl->SetMaximumConcurrency(Context, 1);
    if (FAILED(Result)) {
        goto End;
    }
    Predicate = BestCoverageTypeLowestWindowedEndpointCacheLinesId;
    if (Geometry->NumberOfKeys == 5) {
        //
        // All vertices fit in one cache line. No winner can improve.
        //

        Result = Search(Context, Keys, Geometry,
                        BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                        ObserveSolve, Optimum, &Actual);
        goto End;
    }
    Result = CheckReplay(Context, Keys, Geometry,
                         BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                         ResizeAfterWinner);
    if (Result != S_OK || Geometry->CrossWidth) {
        goto End;
    }
    for (Index = 0; Index < ARRAYSIZE(Types); Index++) {
        Predicate = Types[Index];
        Result = CheckReplay(Context, Keys, Geometry, Types[Index],
                             FixedBudget);
        if (Result != S_OK) {
            goto End;
        }

        //
        // The second solution loses strictly for ClassicPow2 Rank and
        // 32-bit W256, wins for 32-bit FastRange, and ties for 16-bit
        // W256. The limiting candidate must still compete in all cases.
        //

        if (Predicate == BestCoverageTypeHighestRankId ||
            Predicate == BestCoverageTypeLowestWindowedEndpointCacheLinesId) {
            Result = CheckReplay(Context, Keys, Geometry, Types[Index],
                                 SolutionLimit);
            if (Result != S_OK) {
                goto End;
            }
        }
    }

    Predicate = BestCoverageTypeLowestWindowedEndpointCacheLinesId;
    Result = Search(Context, Keys, Geometry,
                    BestCoverageTypeLowestWindowedEndpointCacheLinesId,
                    ObserveSolve, EqualLimit, &Actual);
    if (Result != S_OK) {
        goto End;
    }
    if (Geometry->NumberOfKeys == 777) {
        TEST_GEOMETRY Small = *Geometry;

        Result = CheckLimits(Context, Keys, &Small);
        if (Result != S_OK) {
            goto End;
        }
        Small.Fallback = TRUE;
        Result = CheckLimits(Context, Keys, &Small);
        if (Result != S_OK) {
            goto End;
        }
    }
    Result = Context->Vtbl->SetMaximumConcurrency(Context, 8);
    if (FAILED(Result)) {
        goto End;
    }
    for (Index = 0; Index < ARRAYSIZE(Types); Index++) {
        Predicate = Types[Index];
        Result = Search(Context, Keys, Geometry, Types[Index],
                        SolveAfterResize, FixedBudget, &Actual);
        if (Result != S_OK) {
            goto End;
        }
    }

End:

    if (Result != S_OK) {
        fprintf(stderr,
                "Predicate %u, keys %u, fast range %d, emit16 %d, workers %u, "
                "result %#x\n",
                (unsigned)Predicate,
                (unsigned)Geometry->NumberOfKeys,
                Geometry->FastRange,
                Geometry->Emit16,
                (unsigned)Context->MaximumConcurrency,
                (unsigned)Result);
    }
    Keys->Vtbl->Release(Keys);
    return Result;
}

INT
main(
    VOID
    )
{
    static TEST_GEOMETRY Geometries[] = {
        { 777, FALSE, FALSE, FALSE, 0 },
        { 777, FALSE, TRUE, FALSE, 0 },
        { 777, TRUE, FALSE, FALSE, 0 },
        { 777, TRUE, TRUE, FALSE, 0 },
        { 35000, TRUE, TRUE, FALSE, 0 },

        //
        // Resize only. The second generation uses 32-bit vertex pairs
        // with the same 16-bit emitted table element size as the first.
        //

        { 27000, TRUE, TRUE, TRUE, 0 },
        { 5, FALSE, FALSE, FALSE, 0 },
        { 5, FALSE, TRUE, FALSE, 0 }
    };
    ULONG Index;
    HRESULT Result;
    PICLASSFACTORY Factory;
    PPERFECT_HASH_CONTEXT Context;

    if (PhElapsedMicroseconds(21600123456789ULL, 1000000000ULL) !=
            21600123456ULL ||
        PhElapsedMicroseconds(10, 3) != 3333333ULL) {
        fprintf(stderr, "Incorrect counter conversion\n");
        return 1;
    }

    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          PPV(&Factory));
    if (FAILED(Result)) {
        return 1;
    }
    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_CONTEXT,
                                           PPV(&Context));
    Factory->Vtbl->Release(Factory);
    if (FAILED(Result)) {
        return 1;
    }
    Result = PerfectHashContextInitializeLowMemoryMonitor(Context, FALSE);
    if (SUCCEEDED(Result)) {
        for (Index = 0; Index < ARRAYSIZE(Geometries); Index++) {
            Result = TestGeometry(Context, &Geometries[Index]);
            if (Result != S_OK) {
                break;
            }
        }
    }
    Context->Vtbl->Release(Context);
    return (Result == S_OK) ? 0 : 1;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    Threadpool.c

Abstract:

    Dispatch a batch of online CHM graph solves on POSIX. The context
    initializes both pools before applying the caller's concurrency cap.
    Defer thread creation until the solver submits its actual work.

--*/

#include <PerfectHash/stdafx.h>
#include <pthread.h>
#include <stdlib.h>

#if !defined(PH_ONLINE_ONLY) || !defined(PH_COMPAT) || defined(PH_USE_CUDA)
#error This adapter requires the online-only POSIX CPU build.
#endif

//
// Chm01Compat.c has one producer and submits only graph callbacks in this
// profile. NoFileIo leaves the file pool idle. Restore the callback's
// original signature before calling it through the generic pool interface.
//

typedef
VOID
(*PSOLVE_GRAPH)(
    _Inout_ PGRAPH Graph
    );

typedef struct _SOLVER_TASK {
    pthread_t Thread;
    PSOLVE_GRAPH Solve;
    PGRAPH Graph;
} SOLVER_TASK, *PSOLVER_TASK;

struct _THREADPOOL {
    SIZE_T Count;
    SIZE_T Capacity;
    SOLVER_TASK Tasks[];
};

static
PVOID
RunSolver(
    _In_ PVOID Argument
    )
{
    PSOLVER_TASK Task;

    Task = Argument;
    Task->Solve(Task->Graph);
    return NULL;
}

PTHREADPOOL
ThreadpoolInit(
    _In_ INT NumberOfThreads
    )
{
    PTHREADPOOL Pool;
    SIZE_T Capacity;

    Capacity = (SIZE_T)NumberOfThreads;
    if (NumberOfThreads <= 0 ||
        Capacity > (SIZE_MAX - sizeof(*Pool)) / sizeof(SOLVER_TASK)) {
        return NULL;
    }

    Pool = calloc(1, sizeof(*Pool) + Capacity * sizeof(SOLVER_TASK));
    if (Pool) {
        Pool->Capacity = Capacity;
    }
    return Pool;
}

VOID
ThreadpoolAddWork(
    _Inout_ PTHREADPOOL Pool,
    _In_ PTHREADPOOL_CALLBACK Function,
    _In_ PVOID Argument
    )
{
    PSOLVER_TASK Task;

    if (Pool->Count == Pool->Capacity) {
        ThreadpoolWait(Pool);
    }
    Task = &Pool->Tasks[Pool->Count++];
    Task->Solve = (PSOLVE_GRAPH)Function;
    Task->Graph = Argument;
}

VOID
ThreadpoolWait(
    _Inout_ PTHREADPOOL Pool
    )
{
    SIZE_T Index;
    SIZE_T Next;
    PSOLVER_TASK Task;
    pthread_attr_t Attributes;

    if (!Pool->Count) {
        return;
    }

    //
    // Reserve task zero for the caller. Each graph owns its RNG and its
    // allocator. The setup thread has restored the TLS overrides and
    // released the graph locks before dispatch. Solvers can finish without
    // waiting for their peers, even if no pthread can start.
    //

    //
    // The embedding process may default to detached threads. Require
    // joinable workers or fall back to solving on the caller.
    //

    Next = 1;
    if (Pool->Count > 1 && pthread_attr_init(&Attributes) == 0) {
        if (pthread_attr_setdetachstate(&Attributes,
                                        PTHREAD_CREATE_JOINABLE) == 0) {
            for (; Next < Pool->Count; Next++) {
                Task = &Pool->Tasks[Next];
                if (pthread_create(&Task->Thread,
                                   &Attributes,
                                   RunSolver,
                                   Task) != 0) {
                    break;
                }
            }
        }
        pthread_attr_destroy(&Attributes);
    }

    //
    // Every callback decrements RemainingSolverLoops exactly once, even
    // after a peer wins. Execute all unstarted tasks before returning.
    //

    RunSolver(&Pool->Tasks[0]);
    for (Index = Next; Index < Pool->Count; Index++) {
        RunSolver(&Pool->Tasks[Index]);
    }

    //
    // The caller owns the graphs and may release them immediately after
    // this wait. A failed join would violate the ownership invariant.
    //

    for (Index = 1; Index < Next; Index++) {
        if (pthread_join(Pool->Tasks[Index].Thread, NULL) != 0) {
            abort();
        }
    }
    Pool->Count = 0;
}

VOID
ThreadpoolDestroy(
    _In_ PTHREADPOOL Pool
    )
{
    ThreadpoolWait(Pool);
    free(Pool);
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    Threadpool.c

Abstract:

    Defer the single online CHM graph solve until the producer releases
    the graph lock and waits. CompactPilot uses a separate worker pool.

--*/

#include <PerfectHash/stdafx.h>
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

struct _THREADPOOL {
    PSOLVE_GRAPH Solve;
    PGRAPH Graph;
};

PTHREADPOOL
ThreadpoolInit(
    _In_ INT NumberOfThreads
    )
{
    if (NumberOfThreads <= 0) {
        return NULL;
    }
    return calloc(1, sizeof(struct _THREADPOOL));
}

VOID
ThreadpoolAddWork(
    _Inout_ PTHREADPOOL Pool,
    _In_ PTHREADPOOL_CALLBACK Function,
    _In_ PVOID Argument
    )
{
    ThreadpoolWait(Pool);
    Pool->Solve = (PSOLVE_GRAPH)Function;
    Pool->Graph = Argument;
}

VOID
ThreadpoolWait(
    _Inout_ PTHREADPOOL Pool
    )
{
    PSOLVE_GRAPH Solve;
    PGRAPH Graph;

    if (Pool->Solve) {
        Solve = Pool->Solve;
        Graph = Pool->Graph;
        Pool->Solve = NULL;
        Pool->Graph = NULL;
        Solve(Graph);
    }
}

VOID
ThreadpoolDestroy(
    _In_ PTHREADPOOL Pool
    )
{
    ThreadpoolWait(Pool);
    free(Pool);
}

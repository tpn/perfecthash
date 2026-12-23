/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    Threadpool.c

Abstract:

    Provide the pool interface for the single-worker Unix archive.
    Online CHM runs synchronous solves inline. CompactPilot uses a
    separate worker pool.

--*/

#include <PerfectHash/stdafx.h>
#include <stdlib.h>

#if !defined(PH_ONLINE_ONLY) || !defined(PH_COMPAT) || defined(PH_USE_CUDA)
#error This adapter requires the online-only POSIX CPU build.
#endif

struct _THREADPOOL {
    PTHREADPOOL_CALLBACK Solve;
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
    Pool->Solve = Function;
    Pool->Graph = Argument;
}

int
ThreadpoolTryAddWork(
    _In_ PTHREADPOOL Pool,
    _In_ PTHREADPOOL_CALLBACK Function,
    _In_opt_ PVOID Argument
    )
{
    ThreadpoolAddWork(Pool, Function, Argument);
    return 1;
}

VOID
ThreadpoolWait(
    _Inout_ PTHREADPOOL Pool
    )
{
    PTHREADPOOL_CALLBACK Solve;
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

/*++

Copyright (c) 2023 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

#pragma once

#ifndef _In_
#include <PerfectHash/no_sal2.h>
#endif

#ifndef EXTERN_C
#define EXTERN_C extern "C"
#endif

#ifdef __cplusplus
EXTERN_C {
#endif

typedef struct _THREADPOOL THREADPOOL;
typedef struct _THREADPOOL *PTHREADPOOL;

typedef void (*PTHREADPOOL_CALLBACK)(void*);

PTHREADPOOL
ThreadpoolInit (
    int NumberOfThreads
    );

void
ThreadpoolAddWork(
    PTHREADPOOL Threadpool,
    PTHREADPOOL_CALLBACK Function,
    void* Argument
    );

//
// Return 1 if the task was queued, 0 if submission failed.
//

int
ThreadpoolTryAddWork(
    _In_ PTHREADPOOL Threadpool,
    _In_ PTHREADPOOL_CALLBACK Function,
    _In_opt_ void *Argument
    );

void
ThreadpoolWait(
    PTHREADPOOL Threadpool
    );

void
ThreadpoolDestroy(
    PTHREADPOOL Threadpool
    );

#ifdef __cplusplus
}
#endif


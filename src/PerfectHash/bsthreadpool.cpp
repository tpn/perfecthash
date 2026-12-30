/*++

Copyright (c) 2023 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

#include "bsthreadpool.h"
#include "BS_thread_pool_light.hpp"

EXTERN_C
PTHREADPOOL
ThreadpoolInit (
    int NumberOfThreads
    )
{
    try {
        return (PTHREADPOOL) new BS::thread_pool_light(NumberOfThreads);
    } catch (...) {
        // Let the C caller unwind the context and clear its TLS slot.
        return nullptr;
    }
}

EXTERN_C
void
ThreadpoolAddWork(
    PTHREADPOOL Threadpool,
    PTHREADPOOL_CALLBACK Function,
    void* Argument
    )
{
    ((BS::thread_pool_light*)Threadpool)->push_task(Function, Argument);
}

EXTERN_C
int
ThreadpoolTryAddWork(
    _In_ PTHREADPOOL Threadpool,
    _In_ PTHREADPOOL_CALLBACK Function,
    _In_opt_ void *Argument
    )
{
    if (!Threadpool || !Function) {
        return 0;
    }
    try {
        ((BS::thread_pool_light*)Threadpool)->push_task(Function, Argument);
        return 1;
    } catch (...) {
        // The C caller must drain previously submitted tasks on failure.
        return 0;
    }
}

EXTERN_C
void
ThreadpoolWait(
    PTHREADPOOL Threadpool
    )
{
    ((BS::thread_pool_light*)Threadpool)->wait_for_tasks();
}

EXTERN_C
void
ThreadpoolDestroy(
    PTHREADPOOL Threadpool
    )
{
    delete (BS::thread_pool_light*)Threadpool;
}


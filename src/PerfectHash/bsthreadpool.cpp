#include "bsthreadpool.h"
#include "BS_thread_pool_light.hpp"
#if defined(__GLIBC__) && defined(_GNU_SOURCE)
#include <pthread.h>
#endif

EXTERN_C
PTHREADPOOL
ThreadpoolInit (
    int NumberOfThreads
    )
{
#if defined(__GLIBC__) && defined(_GNU_SOURCE)
#if __GLIBC_PREREQ(2, 18)
    // std::thread expects to join every worker. Reject detached host
    // defaults before creating a pool whose destructor could terminate.
    pthread_attr_t Attributes;
    int State;
    int Status;

    if (pthread_getattr_default_np(&Attributes) != 0) {
        return nullptr;
    }
    Status = pthread_attr_getdetachstate(&Attributes, &State);
    pthread_attr_destroy(&Attributes);
    if (Status != 0 || State != PTHREAD_CREATE_JOINABLE) {
        return nullptr;
    }
#endif
#endif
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


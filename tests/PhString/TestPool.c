/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    TestPool.c

Abstract:

    Exercise pool shutdown after a failed join. Inject partial startup
    and submission failures before reusing the same online JIT context.

--*/

#include "stdafx.h"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>

//
// Only the coordinator calls the wrapped functions. Count completed
// operations so a failed create, join or submission cannot pass as one.
//

static BOOLEAN FailStartup;
static BOOLEAN FailJoin;
static ULONG Started;
static ULONG Joined;
static ULONG Submitted;
static ULONG Denied;

static pthread_mutex_t Gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_t Worker;
static void *(*WorkerStart)(void *);

extern __typeof__(pthread_create) RealCreate __asm__("__real_pthread_create");
extern __typeof__(pthread_create) TestCreate __asm__("__wrap_pthread_create");
extern __typeof__(pthread_join) RealJoin __asm__("__real_pthread_join");
extern __typeof__(pthread_join) TestJoin __asm__("__wrap_pthread_join");
extern __typeof__(ThreadpoolTryAddWork) RealSubmit
    __asm__("__real_ThreadpoolTryAddWork");
extern __typeof__(ThreadpoolTryAddWork) TestSubmit
    __asm__("__wrap_ThreadpoolTryAddWork");

static
void *
DelayedWorker(
    _In_ void *Argument
    )
{
    void *Result = NULL;

    pthread_mutex_lock(&Gate);
    if (WorkerStart) {
        Result = WorkerStart(Argument);
        WorkerStart = NULL;
    }
    pthread_mutex_unlock(&Gate);
    return Result;
}

int
TestCreate(
    _Out_ pthread_t *Thread,
    _In_opt_ const pthread_attr_t *Attributes,
    _In_ void *(*Start)(void *),
    _In_opt_ void *Argument
    )
{
    int State;
    int Status;

    if (!Attributes || pthread_attr_getdetachstate(Attributes, &State) ||
        State != PTHREAD_CREATE_JOINABLE) {
        return EINVAL;
    }
    if (FailStartup && Started == 1) {
        Denied++;
        return EAGAIN;
    }
    if (FailJoin) {
        WorkerStart = Start;
        Start = DelayedWorker;
    }
    Status = RealCreate(Thread, Attributes, Start, Argument);
    if (Status == 0) {
        if (FailJoin) {
            Worker = *Thread;
        }
        Started++;
    }
    return Status;
}

int
TestJoin(
    _In_ pthread_t Thread,
    _Out_opt_ void **Value
    )
{
    int Status;

    if (FailJoin) {
        if (++Denied == 1) {
            pthread_mutex_unlock(&Gate);
        }
        return EINVAL;
    }
    Status = RealJoin(Thread, Value);
    if (Status == 0) {
        Joined++;
    }
    return Status;
}

int
TestSubmit(
    _In_ PTHREADPOOL Pool,
    _In_ PTHREADPOOL_CALLBACK Function,
    _In_opt_ void *Argument
    )
{
    int Success;

    if (!FailStartup && Submitted == 1) {
        Denied++;
        return 0;
    }
    Success = RealSubmit(Pool, Function, Argument);
    if (Success) {
        Submitted++;
    }
    return Success;
}

static
int
CheckJoinFailure(
    void
    )
{
    PTHREADPOOL Pool;
    BOOLEAN Late;

    //
    // Hold the sole worker outside the pool until TestJoin fails. Shutdown
    // must wait for its final use of the pool even without a successful join.
    //

    FailJoin = TRUE;
    pthread_mutex_lock(&Gate);
    Pool = ThreadpoolInit(1);
    if (!Pool) {
        pthread_mutex_unlock(&Gate);
        return 1;
    }
    ThreadpoolDestroy(Pool);
    FailJoin = FALSE;

    //
    // A worker still waiting to enter would touch freed storage. Cancel
    // that late entry. Reap the thread only after checking the gate.
    //

    if (Denied) {
        pthread_mutex_lock(&Gate);
    }
    Late = WorkerStart != NULL;
    WorkerStart = NULL;
    pthread_mutex_unlock(&Gate);
    return Started != 1 || RealJoin(Worker, NULL) || Denied != 1 || Late;
}

static
int
CheckFailure(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ BOOLEAN Startup
    )
{
    PH_ONLINE_JIT_TABLE *Table = NULL;
    uint32_t Keys[] = { 1, 3, 5, 7, 11, 13, 17, 19 };
    uint32_t Index;
    uint32_t Slot;
    int32_t Status;

    FailStartup = Startup;
    Started = Joined = Submitted = Denied = 0;
    if (PhOnlineJitSetMaxConcurrency(Context, 2) != 0) {
        return 1;
    }
    Status = PhOnlineJitCreateTable32(Context,
                                      PhOnlineJitHashXorShiftMultiplyRX,
                                      Keys,
                                      ARRAYSIZE(Keys),
                                      &Table);
    if (Status >= 0 || Table || PerfectHashTlsGetContext() ||
        Denied != 1 || Started != (Startup ? 1u : 2u) ||
        Joined != Started || Submitted != (Startup ? 0u : 1u)) {
        fprintf(stderr,
                "%s failure: status=0x%08x started=%u joined=%u "
                "submitted=%u denied=%u\n",
                Startup ? "startup" : "submission",
                (unsigned)Status, Started, Joined, Submitted, Denied);
        PhOnlineJitReleaseTable(Table);
        return 1;
    }

    //
    // The same thread and context must still support a synchronous solve.
    //

    Started = Joined = Submitted = Denied = 0;
    if (PhOnlineJitSetMaxConcurrency(Context, 1) != 0) {
        return 1;
    }
    Status = PhOnlineJitCreateTable32(Context,
                                      PhOnlineJitHashXorShiftMultiplyRX,
                                      Keys,
                                      ARRAYSIZE(Keys),
                                      &Table);
    if (Status != 0 || !Table) {
        PhOnlineJitReleaseTable(Table);
        return 1;
    }
    for (Index = 0; Index < ARRAYSIZE(Keys); Index++) {
        if (PhOnlineJitIndex32(Table, Keys[Index], &Slot) || Slot != Index) {
            PhOnlineJitReleaseTable(Table);
            return 1;
        }
    }
    PhOnlineJitReleaseTable(Table);
    return Started || Joined || Submitted || Denied ||
           PerfectHashTlsGetContext() != NULL;
}

int
main(
    void
    )
{
    PH_ONLINE_JIT_CONTEXT *Context = NULL;
    int Failed;

    if (GetMaximumProcessorCount(ALL_PROCESSOR_GROUPS) < 2) {
        return 77;
    }
    if (CheckJoinFailure()) {
        fprintf(stderr, "Pool shutdown failed after a denied join.\n");
        return 1;
    }
    if (PhOnlineJitOpen(&Context) != 0 || !Context) {
        return 1;
    }
    Failed = CheckFailure(Context, TRUE) || CheckFailure(Context, FALSE);
    PhOnlineJitClose(Context);
    return Failed || PerfectHashTlsGetContext() != NULL;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Threadpool.c

Abstract:

    Simulate a four-CPU Linux process with a limited thread budget.
    Linker wrapping affects only this executable.

--*/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <PerfectHash/no_sal2.h>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>

//
// A host can provide its own implementation of this C library symbol.
// A second strong definition inside the CHM archive would fail to link.
//

double
scalbn(
    _In_ double Value,
    _In_ int Exponent
    )
{
    return ldexp(Value, Exponent);
}

static unsigned Budget;
static unsigned Started;
static unsigned Joined;
static unsigned Denied;

//
// No constructor should require a pthread key before main. Simulate
// exhaustion for all calls from the bundled static library.
//

int
__wrap_pthread_key_create(
    _Out_ pthread_key_t *Key,
    _In_opt_ void (*Destructor)(void *)
    )
{
    (void)Key;
    (void)Destructor;
    return EAGAIN;
}

int
__wrap_get_nprocs(
    void
    )
{
    return 4;
}

int
__real_pthread_create(
    _Out_ pthread_t *Thread,
    _In_opt_ const pthread_attr_t *Attributes,
    _In_ void *(*Start)(void *),
    _In_opt_ void *Argument
    );

int
__wrap_pthread_create(
    _Out_ pthread_t *Thread,
    _In_opt_ const pthread_attr_t *Attributes,
    _In_ void *(*Start)(void *),
    _In_opt_ void *Argument
    )
{
    int Result;

    if (Started == Budget) {
        Denied++;
        return EAGAIN;
    }

    Result = __real_pthread_create(Thread, Attributes, Start, Argument);
    if (!Result) {
        Started++;
    }
    return Result;
}

int
__real_pthread_join(
    _In_ pthread_t Thread,
    _Out_opt_ void **Value
    );

int
__wrap_pthread_join(
    _In_ pthread_t Thread,
    _Out_opt_ void **Value
    )
{
    int Result;

    Result = __real_pthread_join(Thread, Value);
    if (Result) {
        fprintf(stderr, "Cannot join worker: %d\n", Result);
        abort();
    }
    Joined++;
    return 0;
}

static
int
CheckSolve(
    _In_ PH_ONLINE_JIT_CONTEXT *Context,
    _In_ unsigned Concurrency,
    _In_ unsigned Available
    )
{
    PH_ONLINE_JIT_TABLE *Table = NULL;
    PH_ONLINE_JIT_CREATE_FLAGS Flags = { 0 };
    uint32_t Keys[257];
    uint32_t Index;
    uint32_t Slot;
    int32_t Result;

    for (Index = 0; Index < 257; Index++) {
        Keys[Index] = Index;
    }

    Started = Joined = Denied = 0;
    Budget = Available;
    Flags.Bipartite = 1;
    Result = PhOnlineJitSetMaxConcurrency(Context, Concurrency);
    if (!Result) {
        Result = PhOnlineJitCreateTable32Ex(
            Context,
            PhOnlineJitHashMultiplyShiftRX,
            Keys,
            257,
            &Flags,
            &Table
        );
    }
    for (Index = 0; !Result && Index < 257; Index++) {
        Result = PhOnlineJitIndex32(Table, Keys[Index], &Slot);
        if (!Result && Slot != Index) {
            Result = -1;
        }
    }
    PhOnlineJitReleaseTable(Table);

    if (Result || Started || Joined || Denied) {
        fprintf(stderr, "cap=%u budget=%u started=%u denied=%u status=%08x\n",
                Concurrency, Available, Started, Denied, (unsigned)Result);
        return 1;
    }
    return 0;
}

static
int
CheckPilot(
    _In_ PH_ONLINE_JIT_CONTEXT *Context
    )
{
    PH_ONLINE_JIT_TABLE *Table = NULL;
    PH_ONLINE_JIT_CREATE_FLAGS Flags = { 0 };
    static uint32_t Keys[262144];
    uint32_t Index;
    int32_t Result;

    //
    // Two shards run on the caller and one joinable worker.
    //

    for (Index = 0; Index < 262144; Index++) {
        Keys[Index] = Index;
    }
    Started = Joined = Denied = 0;
    Budget = 1;
    Flags.CompactPilot = 1;
    Result = PhOnlineJitSetMaxConcurrency(Context, 2);
    if (!Result) {
        Result = PhOnlineJitCreateTable32Ex(
            Context,
            PhOnlineJitHashMultiplyShiftRX,
            Keys,
            262144,
            &Flags,
            &Table
        );
    }
    PhOnlineJitReleaseTable(Table);
    if (Result || Started != 1 || Joined != 1 || Denied) {
        fprintf(stderr, "pilot started=%u joined=%u denied=%u status=%08x\n",
                Started, Joined, Denied, (unsigned)Result);
        return 1;
    }
    return 0;
}

int
main(
    void
    )
{
    PH_ONLINE_JIT_CONTEXT *Context;
    int Failed;
    struct sigaction Initial;
    struct sigaction Final;
#ifdef __GLIBC__
    pthread_attr_t Attributes;
#endif

    //
    // CTest starts a fresh executable. Any application-owned SIGINT
    // handler would have been reset by exec, but SIG_IGN is inherited.
    //

    if (sigaction(SIGINT, NULL, &Initial) ||
        (Initial.sa_handler != SIG_DFL && Initial.sa_handler != SIG_IGN)) {
        fprintf(stderr, "SIGINT handler installed before main\n");
        return 1;
    }

#ifdef __GLIBC__
    //
    // Simulate a host that detaches threads created with NULL attributes.
    // The solver must still own and join every worker before returning.
    //

    if (pthread_attr_init(&Attributes) != 0 ||
        pthread_attr_setdetachstate(&Attributes, PTHREAD_CREATE_DETACHED) != 0 ||
        pthread_setattr_default_np(&Attributes) != 0 ||
        pthread_attr_destroy(&Attributes) != 0) {
        fprintf(stderr, "Cannot set detached thread defaults\n");
        return 1;
    }
#endif

    if (setenv("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "4", 1) ||
        PhOnlineJitOpen(&Context)) {
        return 1;
    }
    Failed = CheckSolve(Context, 0, 3) ||
             CheckSolve(Context, 1, 0) ||
             CheckSolve(Context, 4, 0) ||
             CheckSolve(Context, 4, 1) ||
             CheckSolve(Context, 4, 3) ||
             CheckPilot(Context);
    PhOnlineJitClose(Context);
    if (sigaction(SIGINT, NULL, &Final) ||
        Final.sa_handler != Initial.sa_handler) {
        fprintf(stderr, "SIGINT disposition changed during solve\n");
        return 1;
    }
    return Failed;
}

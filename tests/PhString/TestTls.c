/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    TestTls.c

Abstract:

    Verify OnlineCore initialization preserves host process state and
    failed PhString construction leaves no stack address in TLS.

--*/

#ifdef PH_STRING_CHECK_TLS
#include "stdafx.h"
#endif
#include <PerfectHash/PhString.h>

#ifdef PH_STRING_CHECK_POOLS
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>

extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

static int PoolRequested;
static int DenyKeys;
static int KeyRequested;
static int NameRequested;

static
void
HostHandler(
    _In_ int Signal
    )
{
    (void)Signal;
}

//
// Let runtime preinitialization (including ASan's own TLS setup) finish.
// Arm key denial before the static library's default-priority constructors.
//

__attribute__((constructor(101)))
static
void
InstallHandler(
    void
    )
{
    signal(SIGINT, HostHandler);
    DenyKeys = 1;
}

extern __typeof__(pthread_key_create) RealKey
    __asm__("__real_pthread_key_create");
extern __typeof__(pthread_key_create) DenyKey
    __asm__("__wrap_pthread_key_create");
extern __typeof__(GetComputerNameA) DenyName
    __asm__("__wrap_GetComputerNameA");

int
DenyKey(
    _Out_ pthread_key_t *Key,
    _In_opt_ void (*Destructor)(void *)
    )
{
    if (!DenyKeys) {
        return RealKey(Key, Destructor);
    }
    KeyRequested = 1;
    return EAGAIN;
}

BOOL
DenyName(
    _Out_ LPSTR Buffer,
    _Inout_ LPDWORD Size
    )
{
    (void)Buffer;
    (void)Size;
    NameRequested = 1;
    return FALSE;
}

PTHREADPOOL
DenyPool(
    _In_ int Threads
    ) __asm__("__wrap_ThreadpoolInit");

PTHREADPOOL
DenyPool(
    _In_ int Threads
    )
{
    (void)Threads;
    PoolRequested = 1;
    return NULL;
}
#endif

int
main(
    _In_ int Argc,
    _In_reads_(Argc) char **Argv
    )
{
    PH_STRING_VIEW Keys[] = { { "red", 3 }, { "blue", 4 } };
    PPH_STRING_TABLE Table;

    (void)Argc;
    (void)Argv;
#ifdef PH_STRING_CHECK_POOLS
    if (Argc == 2) {
        int Correct;
        int ExpectedRandom;
        struct sigaction Action;
        pthread_key_t Probe;
        PICLASSFACTORY Factory;
        PPERFECT_HASH_CONTEXT Context;
        HRESULT Result;

        //
        // An OnlineCore client can request a context directly without
        // entering the online table factory. Neither path needs a pool.
        //

        Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                              &IID_PERFECT_HASH_ICLASSFACTORY,
                                              PPV(&Factory));
        if (FAILED(Result)) {
            return 4;
        }
        Result = Factory->Vtbl->CreateInstance(Factory,
                                               NULL,
                                               &IID_PERFECT_HASH_CONTEXT,
                                               PPV(&Context));
        if (SUCCEEDED(Result)) {
            ULONG Before;
            ULONG After;
            HRESULT Zero;
            HRESULT Spare;
            HRESULT Wrap;
            HRESULT Overflow;

            Before = UINT16_MAX - 1u;
            Result = Context->Vtbl->SetMaximumConcurrency(Context, Before);
            Spare = Context->Vtbl->SetMaximumConcurrency(Context, UINT16_MAX);
            Wrap = Context->Vtbl->SetMaximumConcurrency(Context,
                                                        UINT16_MAX + 1u);
            Zero = Context->Vtbl->SetMaximumConcurrency(Context, 0);
            Overflow = Context->Vtbl->SetMaximumConcurrency(Context, UINT32_MAX);
            if (FAILED(Result) || Zero != E_INVALIDARG ||
                Spare != E_INVALIDARG || Wrap != E_INVALIDARG ||
                Overflow != E_INVALIDARG ||
                FAILED(Context->Vtbl->GetMaximumConcurrency(Context, &After)) ||
                Before != After) {
                Result = E_FAIL;
            }
            Context->Vtbl->Release(Context);
        }
        Factory->Vtbl->Release(Factory);
        if (FAILED(Result) || PoolRequested || PerfectHashTlsGetContext()) {
            return 5;
        }

        srand(42);
        ExpectedRandom = rand();
        srand(42);
        Table = PhStringCreate(Keys, ARRAYSIZE(Keys));
        if (!Table) {
            return 3;
        }
        Correct = (PhStringFind(Table, Keys[1]) == 1);
        PhStringDestroy(Table);
        if (!Correct || PoolRequested || KeyRequested || NameRequested ||
            PerfectHashTlsGetContext() != NULL || rand() != ExpectedRandom ||
            sigaction(SIGINT, NULL, &Action) ||
            Action.sa_handler != HostHandler) {
            return 1;
        }

        // A missing wrap or inactive guard must not yield a false pass.
        return pthread_key_create(&Probe, NULL) != EAGAIN || !KeyRequested;
    }
#endif

    //
    // The invalid concurrency override fails after CHM installs its TLS
    // context. Closing the solver can appear to succeed with stale TLS.
    //

    Table = PhStringCreate(Keys, sizeof(Keys) / sizeof(Keys[0]));
    if (Table) {
        PhStringDestroy(Table);
        return 1;
    }

#ifdef PH_STRING_CHECK_TLS
    if (PerfectHashTlsGetContext() != NULL) {
        return 2;
    }
#endif

    return 0;
}

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    IcallPgo.c

Abstract:

    Accumulate indirect-call counts until thread exit, then apply one
    compiler-rt update per (data, site, target). Join workers before
    process exit. For manual profile writing call PhIcallPgoFlush on
    each recording thread before calling __llvm_profile_write_file.

--*/

#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <string.h>

#include "HookStripe.h"

#define PH_EXPORT __attribute__((visibility("default")))

typedef
void
(*PPH_ICALL_WRITER)(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex,
    _In_ uint64_t CountValue
    );

typedef
int
(*PPH_ICALL_REGISTER)(
    void
    );

static pthread_once_t Once = PTHREAD_ONCE_INIT;
static pthread_key_t ThreadKey;
static pthread_mutex_t FlushLock = PTHREAD_MUTEX_INITIALIZER;
static PPH_ICALL_WRITER RuntimeWriter;
static int Ready;
static _Atomic uint64_t FoldCount;
static __thread PH_HOOK_STRIPE Stripe;
static __thread PPH_ICALL_WRITER LocalWriter;
static __thread int Exiting;
static __thread PPH_ICALL_REGISTER RegisterWriter;
static __thread volatile sig_atomic_t Busy;

PH_EXPORT
uint64_t
PhIcallPgoFoldCount(
    void
    )
{
    return atomic_load_explicit(&FoldCount, memory_order_relaxed);
}

static
void
PhIcallFold(
    void
    )
{
    size_t Index;
    PPH_HOOK_SLOT Slot;

    if (!Stripe.Used) {
        return;
    }
    pthread_mutex_lock(&FlushLock);
    for (Index = 0; Index < Stripe.Capacity; Index++) {
        Slot = &Stripe.Slots[Index];
        if (Slot->Count) {
            LocalWriter(Slot->Target, Slot->Data, Slot->Site, Slot->Count);
            Slot->Count = 0;
        }
    }
    pthread_mutex_unlock(&FlushLock);
    atomic_fetch_add_explicit(&FoldCount, Stripe.Used, memory_order_relaxed);
    Stripe.Used = 0;
}

PH_EXPORT
void
PhIcallPgoFlush(
    void
    )
{
    if (!Busy) {
        Busy = 1;
        PhIcallFold();
        Busy = 0;
    }
}

static
void
PhIcallExit(
    void
    )
{
    Busy = 1;
    Exiting = 1;
    PhIcallFold();
    free(Stripe.Slots);
    memset(&Stripe, 0, sizeof(Stripe));
    LocalWriter = NULL;
    Busy = 0;
}

static
void
PhIcallThreadExit(
    _In_ void *Value
    )
{
    (void)Value;
    PhIcallExit();
}

static
void
PhIcallInitialize(
    void
    )
{
    //
    // An instrumented constructor may run before compiler-rt startup.
    // Register its idempotent writer before registering our flush.
    // Atexit runs callbacks in reverse registration order.
    //

    RuntimeWriter = (PPH_ICALL_WRITER)dlsym(
        RTLD_NEXT,
        "__llvm_profile_instrument_target_value"
    );
    if (!RegisterWriter) {
        RegisterWriter = (PPH_ICALL_REGISTER)dlsym(
            RTLD_NEXT,
            "__llvm_profile_register_write_file_atexit"
        );
    }
    if (RegisterWriter && RegisterWriter()) {
        return;
    }
    if (pthread_key_create(&ThreadKey, PhIcallThreadExit) == 0 &&
        atexit(PhIcallExit) == 0) {
        Ready = 1;
    }
}

static
inline
void
PhIcallCount(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex,
    _In_ uint64_t CountValue,
    _In_opt_ PPH_ICALL_WRITER Writer,
    _In_opt_ PPH_ICALL_REGISTER Register
    )
{
    //
    // Instrumented allocators can call back while a stripe is growing.
    // Suppress recursive instrumentation on this thread only.
    //
    if (!CountValue || Busy) {
        return;
    }
    Busy = 1;
    if (!LocalWriter) {
        RegisterWriter = Register;
        pthread_once(&Once, PhIcallInitialize);
        Writer = Writer ? Writer : RuntimeWriter;
        if (!Writer) {
            Busy = 0;
            return;
        }

        //
        // Later destructors can still make indirect calls after our flush.
        //

        if (Exiting || !Ready || pthread_setspecific(ThreadKey, &Stripe)) {
            Writer(TargetValue, Data, ValueIndex, CountValue);
            Busy = 0;
            return;
        }
        LocalWriter = Writer;
    } else if (Writer && Writer != LocalWriter) {
        PhIcallFold();
        LocalWriter = Writer;
    }
    if (!PhCountSlot(&Stripe, TargetValue, Data, ValueIndex, CountValue)) {
        LocalWriter(TargetValue, Data, ValueIndex, CountValue);
    }
    Busy = 0;
}

PH_EXPORT
void
PhIcallPgoRecord(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex,
    _In_ PPH_ICALL_WRITER Writer,
    _In_ PPH_ICALL_REGISTER Register
    )
{
    PhIcallCount(TargetValue, Data, ValueIndex, 1, Writer, Register);
}

PH_EXPORT
void
__llvm_profile_instrument_target(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex
    )
{
    PhIcallCount(TargetValue, Data, ValueIndex, 1, NULL, NULL);
}

PH_EXPORT
void
__llvm_profile_instrument_target_value(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex,
    _In_ uint64_t CountValue
    )
{
    PhIcallCount(TargetValue, Data, ValueIndex, CountValue, NULL, NULL);
}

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
#include <stdatomic.h>
#include <string.h>

#include "HookStripe.h"

#define PH_EXPORT __attribute__((visibility("default")))

typedef void (*PH_ICALL_WRITER)(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex,
    _In_ uint64_t CountValue
    );

static pthread_once_t Once = PTHREAD_ONCE_INIT;
static pthread_key_t ThreadKey;
static pthread_mutex_t FlushLock = PTHREAD_MUTEX_INITIALIZER;
static PH_ICALL_WRITER RuntimeWriter;
static int Ready;
static _Atomic uint64_t FoldCount;
static __thread PH_HOOK_STRIPE Stripe;
static __thread PH_ICALL_WRITER LocalWriter;
static __thread int Flushing;

PH_EXPORT
uint64_t
PhIcallPgoFoldCount(
    void
    )
{
    return atomic_load_explicit(&FoldCount, memory_order_relaxed);
}

PH_EXPORT
void
PhIcallPgoFlush(
    void
    )
{
    size_t Index;
    PPH_HOOK_SLOT Slot;

    if (Flushing || !Stripe.Used) {
        return;
    }
    Flushing = 1;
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
    Flushing = 0;
}

static
void
PhIcallExit(
    void
    )
{
    PhIcallPgoFlush();
    free(Stripe.Slots);
    memset(&Stripe, 0, sizeof(Stripe));
    LocalWriter = NULL;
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
    // Register lazily, after compiler-rt registers its profile writer.
    // Atexit runs callbacks in reverse registration order.
    //

    RuntimeWriter = (PH_ICALL_WRITER)dlsym(
        RTLD_NEXT,
        "__llvm_profile_instrument_target_value"
    );
    if (pthread_key_create(&ThreadKey, PhIcallThreadExit) == 0 &&
        atexit(PhIcallExit) == 0) {
        Ready = 1;
    }
}

static inline
void
PhIcallCount(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex,
    _In_ uint64_t CountValue,
    _In_opt_ PH_ICALL_WRITER Writer
    )
{
    if (!CountValue || Flushing) {
        return;
    }
    if (!LocalWriter) {
        pthread_once(&Once, PhIcallInitialize);
        Writer = Writer ? Writer : RuntimeWriter;
        if (!Writer) {
            return;
        }
        if (!Ready || pthread_setspecific(ThreadKey, &Stripe) != 0) {
            Writer(TargetValue, Data, ValueIndex, CountValue);
            return;
        }
        LocalWriter = Writer;
    } else if (Writer && Writer != LocalWriter) {
        PhIcallPgoFlush();
        LocalWriter = Writer;
    }
    if (!PhCountSlot(&Stripe, TargetValue, Data, ValueIndex, CountValue)) {
        LocalWriter(TargetValue, Data, ValueIndex, CountValue);
    }
}

PH_EXPORT
void
PhIcallPgoRecord(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex,
    _In_ PH_ICALL_WRITER Writer
    )
{
    PhIcallCount(TargetValue, Data, ValueIndex, 1, Writer);
}

PH_EXPORT
void
__llvm_profile_instrument_target(
    _In_ uint64_t TargetValue,
    _In_ void *Data,
    _In_ uint32_t ValueIndex
    )
{
    PhIcallCount(TargetValue, Data, ValueIndex, 1, NULL);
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
    PhIcallCount(TargetValue, Data, ValueIndex, CountValue, NULL);
}

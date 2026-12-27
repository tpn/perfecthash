/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    HookTests.c

Abstract:

    Exercise automatic instrumentation and direct entry recording. The
    captured static function has no dynamic name and spans several rings.

--*/

#include <pthread.h>
#include <stdint.h>
#include <PerfectHash/no_sal2.h>

extern
void
PhHookRecordEntry(
    _In_ uint64_t Va
    );

__attribute__((noinline))
static
void
HookTarget(
    void
    )
{
    PhHookRecordEntry(42);
}

static
void *
HookWorker(
    _In_opt_ void *Argument
    )
{
    unsigned Index;

    (void)Argument;
    for (Index = 0; Index < 5000; Index++) {
        HookTarget();
    }
    return NULL;
}

int
main(
    void
    )
{
    pthread_t Workers[8];
    unsigned Index;

    for (Index = 0; Index < 8; Index++) {
        if (pthread_create(&Workers[Index], NULL, HookWorker, NULL)) {
            return 1;
        }
    }
    for (Index = 0; Index < 8; Index++) {
        if (pthread_join(Workers[Index], NULL)) {
            return 1;
        }
    }
    HookTarget();
    return 0;
}

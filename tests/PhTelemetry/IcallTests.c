/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    IcallTests.c

Abstract:

    Check both compiler-rt's exact weighted profile and the number of
    runtime calls made by the shim, including thread and process teardown.

--*/

#include <pthread.h>
#include <stdint.h>
#include <PerfectHash/no_sal2.h>

extern
uint64_t
PhIcallPgoFoldCount(
    void
    );

extern
void
PhIcallPgoFlush(
    void
    );

int
Increment(
    _In_ int Value
    )
{
    return Value + 1;
}

int
Decrement(
    _In_ int Value
    )
{
    return Value - 1;
}

__attribute__((noinline))
static
void *
IcallWorker(
    _In_opt_ void *Argument
    )
{
    int (*volatile Target)(int) = Increment;
    int Value = 0;
    int Index;

    (void)Argument;
    for (Index = 0; Index < 8000; Index++) {
        if (Index == 6000) {
            Target = Decrement;
        }
        Value = Target(Value);
    }
    return (void *)(uintptr_t)(Value != 4000);
}

//
// Exercise the path before compiler-rt's default-priority constructor.
// The last batch in main depends on the resulting atexit order.
//

__attribute__((constructor(200)))
static
void
IcallStartup(
    void
    )
{
    (void)IcallWorker(NULL);
}

int
main(
    void
    )
{
    pthread_t Workers[8];
    unsigned Index;
    void *Result;

    for (Index = 0; Index < 8; Index++) {
        if (pthread_create(&Workers[Index], NULL, IcallWorker, NULL)) {
            return 1;
        }
    }
    for (Index = 0; Index < 8; Index++) {
        if (pthread_join(Workers[Index], &Result) || Result) {
            return 1;
        }
    }
    if (PhIcallPgoFoldCount() != 16) {
        return 1;
    }
    PhIcallPgoFlush();
    PhIcallPgoFlush();
    if (PhIcallPgoFoldCount() != 18 || IcallWorker(NULL)) {
        return 1;
    }
    return 0;
}

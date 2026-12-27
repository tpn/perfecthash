/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    IcallPreload.c

Abstract:

    Exercise both interposed symbols against a dynamically linked sink.
    Distinguish sites, targets and data pointers across stripe growth.

--*/

#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <PerfectHash/no_sal2.h>

void
__llvm_profile_instrument_target(
    _In_ uint64_t Target,
    _In_ void *Data,
    _In_ uint32_t Site
    );

void
__llvm_profile_instrument_target_value(
    _In_ uint64_t Target,
    _In_ void *Data,
    _In_ uint32_t Site,
    _In_ uint64_t Count
    );

unsigned
Folded(
    void
    );

#ifdef PH_ICALL_SINK

static unsigned Calls;

unsigned
Folded(
    void
    )
{
    return Calls;
}

void
__llvm_profile_instrument_target(
    _In_ uint64_t Target,
    _In_ void *Data,
    _In_ uint32_t Site
    )
{
    (void)Target;
    (void)Data;
    (void)Site;
    abort();
}

void
__llvm_profile_instrument_target_value(
    _In_ uint64_t Target,
    _In_ void *Data,
    _In_ uint32_t Site,
    _In_ uint64_t Count
    )
{
    if (Count != 1000 + Target + (uintptr_t)Data + Site) {
        abort();
    }
    Calls++;
}

#else

int
main(
    void
    )
{
    unsigned Index;
    uint64_t Target;
    uint32_t Site;
    void *Data;
    void (*Flush)(void);

    Flush = (void (*)(void))dlsym(RTLD_DEFAULT, "PhIcallPgoFlush");
    if (!Flush) {
        return 1;
    }
    for (Index = 0; Index < 1024; Index++) {
        Target = Index & 1;
        Site = Index >> 2;
        Data = (void *)(uintptr_t)(1 + (Index & 2));
        __llvm_profile_instrument_target(Target, Data, Site);
        __llvm_profile_instrument_target_value(
            Target,
            Data,
            Site,
            999 + Target + (uintptr_t)Data + Site
        );
    }
    Flush();
    return Folded() != 1024;
}

#endif

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    TestTls.c

Abstract:

    Verify failed PhString construction leaves no stack address in TLS.

--*/

#ifdef PH_STRING_CHECK_TLS
#include "stdafx.h"
#endif
#include <PerfectHash/PhString.h>

#ifdef PH_STRING_CHECK_POOLS
static int PoolRequested;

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

        Table = PhStringCreate(Keys, ARRAYSIZE(Keys));
        if (!Table) {
            return 3;
        }
        Correct = (PhStringFind(Table, Keys[1]) == 1);
        PhStringDestroy(Table);
        return PoolRequested || !Correct || PerfectHashTlsGetContext() != NULL;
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

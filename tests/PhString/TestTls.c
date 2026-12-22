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

int
main(
    void
    )
{
    PH_STRING_VIEW Keys[] = { { "red", 3 }, { "blue", 4 } };
    PPH_STRING_TABLE Table;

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

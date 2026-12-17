/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    ContextTest.c

Abstract:

    Expose context state to the table creation tests.

--*/

#include "stdafx.h"

ULONG
TestResizeTableThreshold(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    return Context->ResizeTableThreshold;
}

#ifdef PH_WINDOWS
HANDLE
TestLowMemoryEvent(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    return Context->LowMemoryEvent;
}
#endif

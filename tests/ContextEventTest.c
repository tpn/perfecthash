/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    ContextEventTest.c

Abstract:

    Expose the internal low-memory handle to the Windows retry test.

--*/

#include "stdafx.h"

HANDLE
TestLowMemoryEvent(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    return Context->LowMemoryEvent;
}

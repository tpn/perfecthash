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
TestMaxSolveAttempts(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    return Context->MaxSolveAttempts;
}

BOOLEAN
TestTableUsesDefaultValues(
    _In_ PPERFECT_HASH_TABLE Table
    )
{
    return (Table->ValueSizeInBytes == sizeof(ULONG) &&
            Table->ValueType == LongType &&
            Table->ValueTypeName == &Table->CTypeNames[LongType]);
}

ULONGLONG
TestReserveProjectedAttempt(
    _Inout_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG Threshold,
    _In_ ULONG Fixed,
    _In_ ULONG Maximum,
    _In_ ULONG Finished
    )
{
    Context->State.FirstSolvedGraphWins = (!Fixed && !Maximum);
    Context->MaxSolveAttempts = Threshold;
    Context->FixedAttempts = Fixed;
    Context->MaxAttempts = Maximum;
    Context->FinishedCount = Finished;
    return PhReserveProjectedAttempt(Context);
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

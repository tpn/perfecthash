/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    RtlListTest.c

Abstract:

    Exercise circular list operations used by the guarded lists.

--*/

#include "stdafx.h"

INT
main(
    VOID
    )
{
    LIST_ENTRY Head;
    LIST_ENTRY First;
    LIST_ENTRY Middle;
    LIST_ENTRY Last;

    InitializeListHead(&Head);
    if (!IsListEmpty(&Head) ||
        RemoveHeadList(&Head) != &Head ||
        RemoveTailList(&Head) != &Head) {
        return 1;
    }

    InsertHeadList(&Head, &Middle);
    InsertTailList(&Head, &Last);
    InsertHeadList(&Head, &First);
    if (IsListEmpty(&Head) ||
        First.Flink != &Middle || Last.Blink != &Middle ||
        RemoveEntryList(&Middle) ||
        First.Flink != &Last || Last.Blink != &First ||
        RemoveHeadList(&Head) != &First ||
        !RemoveEntryList(&Last) || !IsListEmpty(&Head)) {
        return 2;
    }

    //
    // Splice a one-entry ring into the empty list and a two-entry ring
    // into the resulting list.  Check traversal in both directions.
    //

    InitializeListHead(&First);
    AppendTailList(&Head, &First);
    InitializeListHead(&Middle);
    InsertTailList(&Middle, &Last);
    AppendTailList(&Head, &Middle);
    if (Head.Flink != &First || First.Blink != &Head ||
        First.Flink != &Middle || Middle.Blink != &First ||
        Middle.Flink != &Last || Last.Blink != &Middle ||
        Last.Flink != &Head || Head.Blink != &Last ||
        RemoveTailList(&Head) != &Last ||
        RemoveTailList(&Head) != &Middle ||
        RemoveHeadList(&Head) != &First ||
        Head.Blink != &Head || !IsListEmpty(&Head)) {
        return 3;
    }

    return 0;
}

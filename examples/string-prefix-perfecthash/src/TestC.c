/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    TestC.c

Abstract:

    Test the public C interface and key ownership.

--*/

#include <PerfectHash/PhString.h>

int
TestC(
    void
    )
/*++

Routine Description:

    Check ownership and byte counts through the standalone C API.

Arguments:

    None.

Return Value:

    Zero on success, nonzero on failure.

--*/
{
    char Buffer[] = { 'a', 0, 'b' };
    PH_STRING_VIEW Keys[] = { { Buffer, 3 }, { NULL, 0 }, { "a", 1 } };
    PH_STRING_VIEW Bad = { NULL, 1 };
    PH_STRING_VIEW Original = { "a\0b", 3 };
    PH_STRING_VIEW Query = { "a\0bc", 4 };
    PPH_STRING_TABLE Table;
    int Result;

    if (PhStringFind(NULL, Original) != PH_STRING_MISS ||
        PhPrefixLongest(NULL, Query) != PH_STRING_MISS ||
        PhPrefixShortest(NULL, Query) != PH_STRING_MISS) {
        return 1;
    }
    Table = PhStringCreate(Keys, 3);
    if (!Table) {
        return 1;
    }
    Buffer[0] = 'z';
    Result = (PhStringFind(Table, Original) != 0 ||
              PhStringFind(Table, Query) != PH_STRING_MISS ||
              PhPrefixLongest(Table, Query) != 0 ||
              PhPrefixShortest(Table, Query) != 1 ||
              PhStringFind(Table, Keys[1]) != 1 ||
              PhStringFind(Table, Bad) != PH_STRING_MISS);
    PhStringDestroy(Table);
    Keys[0] = Keys[1];
    if (PhStringCreate(Keys, 3) || PhStringCreate(&Bad, 1)) {
        return 1;
    }
    return Result;
}

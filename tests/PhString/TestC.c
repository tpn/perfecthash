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
    PH_STRING_VIEW Queries[] = { Original, Query, Keys[1], Bad, Keys[2] };
    PH_STRING_VIEW Prefix = { "abcdefghijklmnop", 16 };
    PH_STRING_VIEW Input = { "abcdefghijklmnopq", 17 };
    PH_STRING_VIEW LongKeys[] = { Prefix, Input };
    PH_STRING_VIEW Batch[10];
    PH_STRING_CREATE_FLAGS Flags = {0};
    uint32_t Slots[10];
    uint32_t Exact[5];
    uint32_t Longest[5];
    uint32_t Shortest[5];
    size_t Index;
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
    PhStringFindBatch(Table, Queries, 5, Exact);
    PhPrefixLongestBatch(Table, Queries, 5, Longest);
    PhPrefixShortestBatch(Table, Queries, 5, Shortest);
    for (Index = 0; Index < 5; ++Index) {
        if (Exact[Index] != PhStringFind(Table, Queries[Index]) ||
            Longest[Index] != PhPrefixLongest(Table, Queries[Index]) ||
            Shortest[Index] != PhPrefixShortest(Table, Queries[Index])) {
            Result = 1;
        }
    }

    PhStringFindBatch(NULL, Queries, 5, Exact);
    PhPrefixLongestBatch(Table, NULL, 5, Longest);
    PhPrefixShortestBatch(Table, Queries, 5, NULL);
    PhPrefixShortestBatch(Table, NULL, 0, Shortest);
    for (Index = 0; Index < 5; ++Index) {
        if (Exact[Index] != PH_STRING_MISS ||
            Longest[Index] != PH_STRING_MISS ||
            Shortest[Index] != PhPrefixShortest(Table, Queries[Index])) {
            Result = 1;
        }
    }

    PhStringDestroy(Table);
    Keys[0] = Keys[1];
    if (PhStringCreate(Keys, 3) || PhStringCreate(&Bad, 1)) {
        return 1;
    }
    Table = PhStringCreateEx(LongKeys, 2, NULL);
    if (!Table || PhStringFind(Table, Input) != 1) {
        Result = 1;
    }
    PhStringDestroy(Table);

    Flags.Unused = 1;
    if (IsValidPhStringCreateFlags(&Flags) ||
        PhStringCreateEx(LongKeys, 2, &Flags)) {
        return 1;
    }
    Flags.Unused = 0;
    Flags.Aes = 1;
    if (Flags.AsULong != 1 || !IsValidPhStringCreateFlags(&Flags) ||
        PhStringCreateEx(Keys, 3, &Flags)) {
        return 1;
    }
    Table = PhStringCreateEx(LongKeys, 2, &Flags);
    if (!Table) {
        return 1;
    }
    for (Index = 0; Index < 10; ++Index) {
        Batch[Index] = Index == 8 ? Bad : Input;
    }
    PhStringFindBatch(Table, Batch, 10, Slots);
    if (Slots[0] != 1 || Slots[8] != PH_STRING_MISS || Slots[9] != 1 ||
        PhPrefixLongest(Table, Input) != 1 ||
        PhPrefixShortest(Table, Input) != 0) {
        Result = 1;
    }
    PhStringDestroy(Table);
    return Result;
}

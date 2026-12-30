/*++

Copyright (c) 2018 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashTableLookup.c

Abstract:

    This module implements the Lookup() routine for the PerfectHashTable
    component.

--*/

#include "stdafx.h"

_Use_decl_annotations_
HRESULT
PerfectHashTableLookup(
    PPERFECT_HASH_TABLE Table,
    ULONG Key,
    PULONG Value
    )
/*++

Routine Description:

    Looks up given key in a perfect hash table and returns the value set by
    the Insert() routine.  If no insertion has taken place for this key, this
    routine guarantees to return 0 as the value.

    Key must be a member of the original set. A non-member can still
    alias another key even when its slot is within bounds.

Arguments:

    Table - Supplies a pointer to the table for which the key lookup is to be
        performed.

    Key - Supplies the key to look up.

    Value - Receives the value for the given key.

Return Value:

    S_OK on success. An invalid slot or failed Index returns an error.
    Value is cleared on failure.

--*/
{
    ULONG Index;
    HRESULT Result;

    //
    // Obtain the index for this key.
    //

    Result = PerfectHashTableGetValueIndex(Table, Key, &Index);

    if (FAILED(Result)) {

        //
        // Clear the caller's pointers and return the error code.
        //

        *Value = 0;
        return Result;
    }

    *Value = Table->Values[Index];

    return S_OK;
}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

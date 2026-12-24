/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphCycleSolveTest.c

Abstract:

    Replay single-worker Classic solves on both sides of the cycle gate.
    Check the original lookup images and every key's exact position.

--*/

#include "stdafx.h"
#include <stdio.h>
#include <string.h>

extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

typedef struct _CYCLE_CASE {
    ULONG Seed;
    ULONG Budget;
    ULONG Winner;
    BOOLEAN Use16;
    BOOLEAN SkipVerification;
} CYCLE_CASE, *PCYCLE_CASE;

//
// The first seven seeds win on draws one through seven respectively.
// Seed 33 must skip a solvable triangle on draw two. Zero denotes
// exhaustion of the budget without a table.
//

static const CYCLE_CASE Cases[] = {
    { 4,  1, 1, FALSE, FALSE },
    { 8,  2, 2, FALSE, FALSE },
    { 2,  3, 3, FALSE, FALSE },
    { 6,  4, 4, FALSE, FALSE },
    { 42, 5, 5, FALSE, FALSE },
    { 19, 6, 6, FALSE, FALSE },
    { 33, 7, 7, FALSE, FALSE },
    { 33, 6, 0, FALSE, FALSE },

    //
    // Reject draw eight and reuse the same graph for a winning tree.
    //

    { 377,   9, 9, FALSE, FALSE },  // Odd residual sum.
    { 12867, 9, 9, FALSE, FALSE },  // Even sum, inconsistent square.
    { 6546,  9, 9, FALSE, FALSE },  // Three parallel edges.
    { 78527, 9, 9, FALSE, FALSE },  // Valid triangle and inconsistent pair.

    //
    // Draw eight leaves a triangle (edges 3, 4, 5) or a square
    // (2, 3, 7, 6). Only the 32-bit solver can rescue them.
    //

    { 732,  8, 0, TRUE, FALSE },
    { 2876, 8, 0, TRUE, FALSE },
    { 732,  8, 0, FALSE, TRUE  },
    { 732,  8, 8, FALSE, FALSE },
    { 2876, 8, 8, FALSE, FALSE },
    { 4653, 8, 8, FALSE, FALSE },  // Triangle containing edge zero.

    //
    // Reject an inconsistent square on draw eight, rescue draw nine.
    //

    { 187964, 9, 9, FALSE, FALSE }
};

static const ULONG TreeImages[][16] = {
    { 0, 0, 0, 7, 5, 1, 6, 0, 6, 0, 0, 3, 0, 4, 0, 7 },
    { 0, 1, 7, 0, 0, 0, 5, 2, 4, 0, 4, 2, 0, 0, 0, 0 },
    { 7, 2, 4, 3, 0, 0, 0, 0, 0, 0, 0, 5, 6, 0, 0, 3 },
    { 7, 1, 7, 6, 2, 0, 0, 0, 0, 4, 0, 0, 3, 0, 0, 0 },
    { 0, 5, 6, 0, 3, 0, 0, 0, 7, 1, 0, 7, 4, 0, 0, 0 },
    { 2, 5, 0, 4, 0, 0, 7, 0, 0, 2, 1, 0, 0, 0, 0, 0 },
    { 2, 0, 4, 5, 1, 6, 0, 0, 0, 3, 2, 5, 0, 0, 0, 0 }
};

static
BOOLEAN
CheckSolve(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ const CYCLE_CASE *Test
    )
{
    ULONG Keys[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    ULONG Index;
    ULONG Actual;
    HRESULT Result;
    BOOLEAN Passed;
    PTABLE_INFO_ON_DISK Info;
    PPERFECT_HASH_TABLE Table = NULL;
    PERFECT_HASH_KEYS_LOAD_FLAGS Load = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[4] = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };

    Load.KeysAreSorted = TRUE;
    Flags.Quiet = TRUE;
    Flags.HashAllKeysFirst = TRUE;
    Flags.SkipGraphVerification = Test->SkipVerification;
    Flags.DoNotTryUseHash16Impl = !Test->Use16;

    Params[0].Id = TableCreateParameterGraphImplId;
    Params[0].AsULong = 3;
    Params[1].Id = TableCreateParameterRngId;
    Params[1].AsRngId = PerfectHashRngPhilox43210Id;
    Params[2].Id = TableCreateParameterRngSeedId;
    Params[2].AsULongLong = Test->Seed;
    Params[3].Id = TableCreateParameterMaxSolveAttemptsId;
    Params[3].AsULong = Test->Budget;
    Create.SizeOfStruct = sizeof(Create);
    Create.NumberOfElements = ARRAYSIZE(Params);
    Create.Params = Params;

    Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
        Online,
        PerfectHashChm01AlgorithmId,
        PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
        PerfectHashAndMaskFunctionId,
        sizeof(ULONG),
        ARRAYSIZE(Keys),
        Keys,
        &Load,
        &Flags,
        &Create,
        1,
        &Table
    );

    Info = Table ? Table->TableInfoOnDisk : NULL;
    if (!Test->Winner) {
        Passed = (!Table &&
                  Result == PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED);
    } else {
        Passed = (Result == S_OK && Info &&
                  Info->NumberOfAttempts == Test->Winner &&
                  !Table->State.UsingAssigned16 &&
                  Table->TableDataSizeInBytes == sizeof(TreeImages[0]));
        if (Passed && Test->Winner <= ARRAYSIZE(TreeImages)) {
            Passed = !memcmp(Table->TableDataBaseAddress,
                             TreeImages[Test->Winner - 1],
                             sizeof(TreeImages[0]));
        }
        for (Index = 0; Passed && Index < ARRAYSIZE(Keys); Index++) {
            Passed = (Table->Vtbl->Index(Table, Keys[Index], &Actual) == S_OK &&
                      Actual == Index);
        }
    }

    if (!Passed) {
        fprintf(stderr,
                "Seed %u, budget %u, width %u, expected draw %u, "
                "actual %u, result %#x\n",
                (unsigned)Test->Seed, (unsigned)Test->Budget,
                Test->Use16 ? 16u : 32u, (unsigned)Test->Winner,
                Info ? (unsigned)Info->NumberOfAttempts : 0u,
                (unsigned)Result);
    }
    RELEASE(Table);
    return Passed;
}

INT
main(
    VOID
    )
{
    ULONG Index;
    HRESULT Result;
    PICLASSFACTORY Factory;
    PPERFECT_HASH_ONLINE Online;

    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          PPV(&Factory));
    if (FAILED(Result)) {
        return 1;
    }
    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_ONLINE,
                                           PPV(&Online));
    Factory->Vtbl->Release(Factory);
    if (FAILED(Result)) {
        return 1;
    }
    for (Index = 0; Index < ARRAYSIZE(Cases); Index++) {
        if (!CheckSolve(Online, &Cases[Index])) {
            break;
        }
    }
    Online->Vtbl->Release(Online);
    return (Index == ARRAYSIZE(Cases) ? 0 : 1);
}

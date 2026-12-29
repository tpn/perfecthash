/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaLink64ContextTest.c

Abstract:

    Verify the V3 host opt-in using the first-draw seed selection.
    This runs on the host before any GPU work is submitted.

--*/

#include "stdafx.h"

extern PH_CU_PREPARE_LINK64 GraphCuPrepareLink64V1;

INT
main(
    VOID
    )
{
    static PERFECT_HASH_CONTEXT Context;
    static PH_CU_RUNTIME_CONTEXT Runtime;
    static PH_CU_LINK64_RETRY Retry;
    static GRAPH_INFO Info;
    static GRAPH Graph;
    static KEYS_SUBSET Subset;
    static LONG Locks[34];
    static ULONG Keys[] = { 0, 1 };

    //
    // A V3 wide graph has enough scratch to pass the size checks.
    // Its runtime flags have all reserved bits clear. Leave the new
    // device fields entirely unavailable to this call.
    //

    Context.CuRuntimeContext = &Runtime;
    Context.KeysSubset = &Subset;
    Info.CuEdgeLocksSizeInBytes = sizeof(Locks);
    Graph.Context = &Context;
    Graph.Info = &Info;
    Graph.CuEdgeLocks = Locks;
    Graph.CuDeviceVertices3 = Locks;
    Graph.HashFunctionId = PerfectHashHashMultiplyShiftRXFunctionId;
    Graph.HostKeys = Keys;
    Graph.NumberOfKeys = 2;
    Graph.NumberOfVertices = 4;
    Graph.Bank1Vertices = 2;
    Graph.Bank2Vertices = 2;
    Graph.ThreadAttempt = 1;
    Graph.Seeds[0] = 1;

    if (GraphCuPrepareLink64V1(&Graph, &Retry) != S_OK ||
        Graph.Seeds[0] != 1) {
        return 1;
    }

    //
    // With the new device layout the same graph admits a monotone bank.
    //

    Runtime.Flags.HasLink64Context = TRUE;
    if (GraphCuPrepareLink64V1(&Graph, &Retry) != S_OK ||
        Graph.Seeds[0] != UINT32_MAX) {
        return 2;
    }

    return 0;
}

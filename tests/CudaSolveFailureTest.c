/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaSolveFailureTest.c

Abstract:

    Inject an assignment failure after Chm02 has claimed the winning graph.
    The online API must return the worker's HRESULT and allow another solve.

--*/

#include "stdafx.h"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include "PerfectHashOnlineJitPrivate.h"
#include <cuda_runtime_api.h>
#include <stdio.h>

extern GRAPH_CU_VTBL GraphCuInterface;

static volatile LONG AssignmentCalls;

static
HRESULT
STDAPICALLTYPE
FailAssignment(
    _In_ PGRAPH Graph
    )
{
    UNREFERENCED_PARAMETER(Graph);
    InterlockedIncrement(&AssignmentCalls);
    return PH_E_CUDA_DRIVER_API_CALL_FAILED;
}

int
main(
    void
    )
{
    const uint32_t Keys[] = {
        1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53
    };
    int Devices = 0;
    int ExitCode = 1;
    HRESULT Result;
    cudaError_t Status;
    PGRAPH_ASSIGN Assign;
    PH_ONLINE_JIT_CONTEXT *Online = NULL;
    PH_ONLINE_JIT_TABLE *Table = NULL;

    Status = cudaGetDeviceCount(&Devices);
    if (Status == cudaErrorNoDevice || Status == cudaErrorInsufficientDriver ||
        (Status == cudaSuccess && Devices == 0)) {
        fprintf(stderr, "No CUDA device available.\n");
        return 77;
    }
    if (Status != cudaSuccess) {
        fprintf(stderr, "CUDA probe failed: %s\n", cudaGetErrorString(Status));
        return 1;
    }

    Result = PhOnlineJitOpen(&Online);
    if (Result != S_OK) {
        fprintf(stderr, "Online open failed: 0x%08x\n", (unsigned)Result);
        return 1;
    }
    Result = PhOnlineJitSetCudaSolveOptions(Online, 0, 2, 32);
    if (Result != S_OK) {
        fprintf(stderr, "CUDA options failed: 0x%08x\n", (unsigned)Result);
        goto End;
    }

    //
    // This executable owns a private static copy of the graph vtable.
    // Keep the real solver and worker pools, replacing only assignment.
    //

    Assign = GraphCuInterface.Assign;
    GraphCuInterface.Assign = FailAssignment;
    Result = PhOnlineJitCreateTable32Ex(Online,
                                        PhOnlineJitHashMulshrolate3RX,
                                        Keys,
                                        ARRAYSIZE(Keys),
                                        PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE,
                                        &Table);
    GraphCuInterface.Assign = Assign;

    if (AssignmentCalls != 1 || Result != PH_E_CUDA_DRIVER_API_CALL_FAILED ||
        Table != NULL) {
        fprintf(stderr,
                "Assignment failure: calls=%ld result=0x%08x table=%p\n",
                (long)AssignmentCalls,
                (unsigned)Result,
                (void *)Table);
        goto End;
    }

    Result = PhOnlineJitCreateTable32Ex(Online,
                                        PhOnlineJitHashMulshrolate3RX,
                                        Keys,
                                        ARRAYSIZE(Keys),
                                        PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE,
                                        &Table);
    if (Result != S_OK || !Table || !Table->Table) {
        fprintf(stderr, "CUDA retry failed: 0x%08x\n", (unsigned)Result);
        goto End;
    }

    if (Table->Table->Context != NULL) {
        fprintf(stderr, "The online table retained its solving context.\n");
        goto End;
    }
    ExitCode = 0;

End:

    if (Table) {
        PhOnlineJitReleaseTable(Table);
    }
    PhOnlineJitClose(Online);
    return ExitCode;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

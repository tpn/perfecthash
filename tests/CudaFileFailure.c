/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaFileFailure.c

Abstract:

    Inject a primary release error after verifying a file-backed winner.

--*/

#define _GNU_SOURCE
#define _PERFECT_HASH_INTERNAL_BUILD
#include "PerfectHash/stdafx.h"
#include <dlfcn.h>

static PPH_CU_PRIMARY_RELEASE OriginalRelease;

static
CU_RESULT
STDAPICALLTYPE
FailPrimaryRelease(
    _In_ CU_DEVICE Device
    )
{
    CU_RESULT Result = OriginalRelease(Device);

    if (CU_FAILED(Result)) {
        return Result;
    }

    fputs("PH_TEST_RELEASE_AFTER_VERIFY\n", stderr);
    return CUDA_ERROR_INVALID_VALUE;
}

HRESULT
STDAPICALLTYPE
GraphCuVerify(
    _In_ PGRAPH Graph
    )
{
    HRESULT Result;
    PGRAPH_VERIFY Verify = dlsym(RTLD_NEXT, "GraphCuVerify");
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PPERFECT_HASH_TABLE Table = Context->Table;
    PPH_CU_RUNTIME_CONTEXT Runtime = Context->CuRuntimeContext;

    if (!Verify) {
        return E_UNEXPECTED;
    }

    Result = Verify(Graph);
    if (Result == S_OK && Context->SolvedContext == Graph &&
        !Table->TableFile && !Table->TableInfoStream) {
        OriginalRelease = Runtime->PrimaryRelease;
        Runtime->PrimaryRelease = FailPrimaryRelease;
    }

    return Result;
}

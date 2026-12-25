/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaNvcompStub.cpp

Abstract:

    Model an incompatible runtime for the Linux loader test. This shared
    object lives outside the normal library path and has no codec exports.

--*/

#include <cuda_runtime.h>
#include <nvcomp.h>

static unsigned int Queries;

extern "C"
NVCOMP_EXPORT
nvcompStatus_t
nvcompGetProperties(
    nvcompProperties_t *Properties
    )
{
    Queries++;
    Properties->version = MAKE_SEMANTIC_VERSION(5, 1, 0);
    Properties->cudart_version = CUDART_VERSION;
    return nvcompSuccess;
}

extern "C"
NVCOMP_EXPORT
unsigned int
NvcompTestQueries(
    void
    )
{
    return Queries;
}

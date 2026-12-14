/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    aot.cu

Abstract:

    Instantiate the lookup kernels in nvcc. The benchmark and its event
    timing loop remain ordinary host C++.

--*/

#include <PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh>

cudaError_t
PrepareAot(
    perfecthash::cuda::PLAN &Plan,
    const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &Descriptor,
    size_t Count,
    bool Smem,
    bool Streaming,
    int Threads
    )
{
    return perfecthash::cuda::Prepare(Plan, Descriptor, Count, Smem,
                                      Streaming, Threads);
}

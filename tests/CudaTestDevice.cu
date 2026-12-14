/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaTestDevice.cu

Abstract:

    Probe the image built for the CUDA tests before selecting a GPU.
    The probe uses the same architecture list as the solver and lookup.

--*/

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

//
// Check image compatibility independently of every kernel under test.
// If a lookup specialization is missing, VerifyAot must fail on launch.
//

static
__global__
void
ImageProbe()
{
}

bool
HasAotImage()
{
    cudaFuncAttributes Attributes{};
    auto Result = cudaFuncGetAttributes(&Attributes, ImageProbe);

    if (Result == cudaErrorNoKernelImageForDevice ||
        Result == cudaErrorInvalidDeviceFunction) {
        (void)cudaGetLastError();
        return false;
    }
    if (Result != cudaSuccess) {
        std::fprintf(stderr, "AOT image query failed: %s\n",
                     cudaGetErrorString(Result));
        std::exit(1);
    }
    return true;
}

//
// Solver test processes check the installed image before opening any
// tables. Unexpected driver errors and failures of the solver itself
// must still fail the test.
//

extern "C"
int
SelectChm02TestDevice(
    int *Ordinal
    )
{
    int Count = 0;
    auto Result = cudaGetDeviceCount(&Count);

    if (Result == cudaErrorInsufficientDriver ||
#if CUDART_VERSION >= 11010
        Result == cudaErrorStubLibrary ||
#endif
        Result == cudaErrorNoDevice) {
        return 77;
    }
    for (int Index = 0; Result == cudaSuccess && Index < Count; ++Index) {
        int Major = 0;
        int Mode = 0;

        Result = cudaDeviceGetAttribute(&Major, cudaDevAttrComputeCapabilityMajor,
                                        Index);
        if (Result != cudaSuccess || Major < 7) {
            continue;
        }
        Result = cudaDeviceGetAttribute(&Mode, cudaDevAttrComputeMode, Index);
        if (Result != cudaSuccess || Mode == cudaComputeModeProhibited) {
            continue;
        }
        Result = cudaSetDevice(Index);
        if (Result != cudaSuccess) {
            break;
        }
        const bool Compatible = HasAotImage();

        //
        // On an exclusive device our probe would otherwise keep the
        // primary context alive and block the private solver context.
        //

        if (Mode == cudaComputeModeExclusiveProcess) {
            Result = cudaDeviceReset();
            if (Result != cudaSuccess) {
                break;
            }
        }
        if (Compatible) {
            *Ordinal = Index;
            return 0;
        }
    }
    if (Result != cudaSuccess) {
        std::fprintf(stderr, "CUDA device probe failed: %s\n",
                     cudaGetErrorString(Result));
        return 1;
    }
    return 77;
}

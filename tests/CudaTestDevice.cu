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

int
ProbeAotImage(
    bool *Compatible
    )
{
    cudaFuncAttributes Attributes{};
    auto Result = cudaFuncGetAttributes(&Attributes, ImageProbe);

    *Compatible = (Result == cudaSuccess);
    if (Result == cudaErrorDevicesUnavailable ||
        Result == cudaErrorDeviceAlreadyInUse) {
        (void)cudaGetLastError();
        return 77;
    }
    if (Result == cudaErrorNoKernelImageForDevice ||
        Result == cudaErrorInvalidDeviceFunction) {
        (void)cudaGetLastError();
        return 0;
    }
    if (Result != cudaSuccess) {
        std::fprintf(stderr, "AOT image query failed: %s\n",
                     cudaGetErrorString(Result));
        return 1;
    }
    return 0;
}

//
// The image probe holds a primary context alongside the solver's private
// contexts. The budget test also runs two solver workers on the same GPU.
// Only probe devices that allow multiple contexts.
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
        int Status;
        bool Compatible;

        Result = cudaDeviceGetAttribute(&Major, cudaDevAttrComputeCapabilityMajor,
                                        Index);
        if (Result != cudaSuccess || Major < 7) {
            continue;
        }
        Result = cudaDeviceGetAttribute(&Mode, cudaDevAttrComputeMode, Index);
        if (Result != cudaSuccess || Mode != cudaComputeModeDefault) {
            continue;
        }
        Result = cudaSetDevice(Index);
        if (Result == cudaErrorDevicesUnavailable ||
            Result == cudaErrorDeviceAlreadyInUse) {
            (void)cudaGetLastError();
            Result = cudaSuccess;
            continue;
        }
        if (Result != cudaSuccess) {
            break;
        }
        Status = ProbeAotImage(&Compatible);
        if (Status == 77) {
            continue;
        }
        if (Status != 0) {
            return Status;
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

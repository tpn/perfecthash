// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <cstdlib>

// Export a single entry point from the test client. The real libraries
// supply the remaining functions. Reject the mix before any call.
#if defined(GAME_OVERRIDE_PhOnlineJitGetHashAbiVersion)
extern "C" uint32_t PhOnlineJitGetHashAbiVersion(void)
{
    std::abort();
}
#elif defined(GAME_OVERRIDE_PhOnlineJitReleaseTable)
extern "C" void PhOnlineJitReleaseTable(PH_ONLINE_JIT_TABLE *)
{
    std::abort();
}
#elif defined(GAME_OVERRIDE_PhOnlineJitIndex64Batch)
extern "C" int32_t PhOnlineJitIndex64Batch(PH_ONLINE_JIT_TABLE *,
                                           const uint64_t *, size_t, uint32_t *)
{
    std::abort();
}
#elif defined(GAME_OVERRIDE_PhOnlineJitCompileTableEx)
extern "C" int32_t PhOnlineJitCompileTableEx(
    PH_ONLINE_JIT_CONTEXT *, PH_ONLINE_JIT_TABLE *, PH_ONLINE_JIT_BACKEND,
    uint32_t, PH_ONLINE_JIT_MAX_ISA, PCPH_ONLINE_JIT_COMPILE_FLAGS,
    PH_ONLINE_JIT_BACKEND *, uint32_t *)
{
    std::abort();
}
#elif defined(GAME_OVERRIDE_PhOnlineJitClose)
extern "C" void PhOnlineJitClose(PH_ONLINE_JIT_CONTEXT *)
{
    std::abort();
}
#elif defined(GAME_OVERRIDE_PerfectHashDllGetClassObject)
// The standalone online header omits the COM declarations. Match the
// Linux factory ABI without importing the full set of platform macros.
struct _GUID;
extern "C" int32_t PerfectHashDllGetClassObject(
    const _GUID *, const _GUID *, void **)
{
    std::abort();
}
#else
#include <cuda_runtime_api.h>
#if defined(GAME_OVERRIDE_cudaRuntimeGetVersion)
extern "C" cudaError_t cudaRuntimeGetVersion(int *)
#elif defined(GAME_OVERRIDE_cudaMallocAsync)
extern "C" cudaError_t cudaMallocAsync(void **, size_t, cudaStream_t)
#elif defined(GAME_OVERRIDE_cudaFreeAsync)
extern "C" cudaError_t cudaFreeAsync(void *, cudaStream_t)
#elif defined(GAME_OVERRIDE_cudaStreamGetDevice)
extern "C" cudaError_t cudaStreamGetDevice(cudaStream_t, int *)
#else
#error Select one SDK or CUDA symbol to override.
#endif
{
    std::abort();
}
#endif

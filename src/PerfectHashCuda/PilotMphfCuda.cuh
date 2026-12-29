/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotMphfCuda.cuh

Abstract:

    In a CUDA build, set PERFECT_HASH_PILOT_CUDA=1 to select this builder
    for host CompactPilot creation. Any other value leaves the CPU builder
    selected. A requested GPU build reports errors directly, including
    a missing CUDA library, an unavailable device or exhausted retries.

    On Windows, place PerfectHashCuda.dll beside the DLL or executable
    containing the host builder. If the toolkit uses a separate CUDA
    runtime DLL, deploy it beside the plugin or register its trusted
    directory with AddDllDirectory. The loader does not search PATH.

    Internal synchronous CompactPilot construction ABI. The caller owns
    the descriptor and all input and output buffers. The descriptor always
    resides on the host. DevicePointers selects the address space for Keys,
    Packed and SlotToInput. Stream is an optional cudaStream_t on the
    current device. Enqueue input writes on that stream before use.
    The caller must supply valid buffers on that device or on the host
    as indicated. Stream capture is unsupported. This call synchronizes
    the stream and allocates temporary device storage. Construction
    clears the calling thread's prior CUDA error before issuing GPU
    work. The size query does not call the CUDA runtime.

    Zero-initialize the descriptor. Set NumberOfKeys and KeySizeInBytes
    and call with Packed == NULL to query PackedSize and the dimensions.
    The limit is UINT32_MAX keys (INT32_MAX with CUB before 1.17).
    Then supply non-overlapping buffers and the capacity in PackedSize.
    Align device keys to their width and both outputs to four bytes.
    Host keys are copied as bytes and may be unaligned. The Linux plugin
    can bind a private staging copy to the nearest CPU-bearing NUMA node.
    Small coherent builds may read that copy directly on the GPU.
    The packed result is uint32_t Remap[TotalSlots - N]
    followed immediately by uint8_t Pilots[TotalBuckets]. The optional
    uint32_t SlotToInput[N] maps an MPHF result to the input ordinal.
    Ignore all outputs on failure.

--*/

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum _PH_PILOT_CUDA_STATUS {
    PhPilotCudaSuccess,
    PhPilotCudaInvalidArgument,
    PhPilotCudaOutOfMemory,
    PhPilotCudaDuplicateKeys,
    PhPilotCudaNoSolution,
    PhPilotCudaRuntimeError,
    PhPilotCudaInvariantFailed
} PH_PILOT_CUDA_STATUS;

typedef struct _PH_PILOT_CUDA_BUILD {
    const void *Keys;
    uint64_t NumberOfKeys;
    uint64_t BaseSeed;
    uint32_t KeySizeInBytes;
    uint32_t DevicePointers;
    void *Stream;
    uint32_t *SlotToInput;
    uint8_t *Packed;
    size_t PackedSize;
    uint64_t GlobalSeed;
    uint32_t NumParts;
    uint32_t BucketsPerPart;
    uint32_t SlotsPerPart;
    uint32_t Attempts;
} PH_PILOT_CUDA_BUILD, *PPH_PILOT_CUDA_BUILD;

typedef int32_t PH_CUDA_BUILD_PILOT_MPHF(
    PPH_PILOT_CUDA_BUILD Build
    );

extern PH_CUDA_BUILD_PILOT_MPHF PhCudaBuildPilotMphf;

#ifdef __cplusplus
}
#endif

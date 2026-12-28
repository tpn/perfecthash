/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashAlgebraicCuda.h

Abstract:

    CUDA construction and batched lookup for the Rot31 and TwoEq64 families
    of PerfectHashAlgebraic.h.  For a given key set and seed the result is
    identical to the host builder's, bit for bit.

    Construction is synchronous.  Zero-initialize the request, fill Build as
    for PhAlgebraicBuild and call with Build.Table == NULL to size the
    table. DevicePointers is one for device keys and table, zero for
    host buffers. Align keys to their width and the table to eight bytes.
    Small coherent host buffers can be accessed in place. Otherwise the
    builder stages host transfers through local memory where available.
    Stream is an optional cudaStream_t on the current device. The call
    synchronizes that stream. Stream capture is unsupported.

    LocalityDomainPlusOne defaults to zero for the full device. To select
    domain D, set it to D + 1, use host buffers and leave Stream null.
    The builder creates its own stream and places device memory in the
    same domain. It fails if the driver cannot provide both.

    A workspace keeps the solver's device scratch between builds.  Without
    one, each build allocates and frees its own.  A workspace belongs to
    one device and locality selection from its first build. Use it for
    one build at a time and destroy it on the same device.

    Lookups enqueue work on the stream and return. Keys, Indexes and the
    table are device pointers that must stay valid until it completes.
    Align each pointer to the natural alignment of its elements.

    Inside your own kernel, call PhRot31Index or PhTwoEq64Index directly
    with a view whose Table is a device pointer.

--*/

#ifndef PERFECT_HASH_ALGEBRAIC_CUDA_H
#define PERFECT_HASH_ALGEBRAIC_CUDA_H

#include "PerfectHashAlgebraic.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// Optional stage times in milliseconds.  Requesting them adds a stream
// synchronization after each stage.  Times accumulate over all attempts.
//

typedef struct _PH_ALGEBRAIC_CUDA_STAGES {
    double InitializeMs;
    double InsertMs;
    double PeelMs;
    double AssignMs;
    double VerifyMs;
    double TransferMs;
} PH_ALGEBRAIC_CUDA_STAGES, *PPH_ALGEBRAIC_CUDA_STAGES;

typedef struct _PH_ALGEBRAIC_CUDA_BUILD {
    PH_ALGEBRAIC_BUILD Build;
    uint32_t DevicePointers;
    uint32_t LocalityDomainPlusOne;
    void *Stream;
    void *Workspace;
    PPH_ALGEBRAIC_CUDA_STAGES Stages;
} PH_ALGEBRAIC_CUDA_BUILD, *PPH_ALGEBRAIC_CUDA_BUILD;

typedef int32_t PH_ALGEBRAIC_CUDA_BUILD_ROUTINE(
    _Inout_ PPH_ALGEBRAIC_CUDA_BUILD Request
    );

extern PH_ALGEBRAIC_CUDA_BUILD_ROUTINE PhCudaAlgebraicBuild;

int32_t
PhCudaAlgebraicCreateWorkspace(
    _Out_ void **Workspace
    );

void
PhCudaAlgebraicDestroyWorkspace(
    _In_opt_ void *Workspace
    );

int32_t
PhCudaRot31Lookup(
    _In_ PH_ROT31_VIEW View,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t Count,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_opt_ void *Stream
    );

int32_t
PhCudaTwoEq64Lookup(
    _In_ PH_TWOEQ64_VIEW View,
    _In_ const void *Keys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t Count,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_opt_ void *Stream
    );

#ifdef __cplusplus
}
#endif

#endif // PERFECT_HASH_ALGEBRAIC_CUDA_H

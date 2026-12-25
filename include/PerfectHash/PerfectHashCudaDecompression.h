/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaDecompression.h

Abstract:

    Optional, reusable decompression of trusted PerfectHash sections in
    device memory. Link to PerfectHashCuda. The host library, raw loaders
    and on-disk formats are unchanged.

    Supply only complete, validated blocks with exact decoded lengths.
    A declared length does not bound a hardware write. A malformed stream
    can corrupt memory or invalidate the CUDA context before the returned
    lengths can be checked. Never pass unverified file or network input.

--*/

#pragma once

#include <stddef.h>
#include <stdint.h>
#if defined(_MSC_VER)
#include <sal.h>
#elif !defined(_In_)
#include <PerfectHash/no_sal2.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(_PERFECT_HASH_CUDA_INTERNAL_BUILD)
#define PH_CUDA_DECOMPRESSION_API __declspec(dllexport)
#else
#define PH_CUDA_DECOMPRESSION_API __declspec(dllimport)
#endif
#else
#define PH_CUDA_DECOMPRESSION_API __attribute__((visibility("default")))
#endif

typedef struct _PH_CUDA_DECOMPRESSION_PLAN PH_CUDA_DECOMPRESSION_PLAN;
typedef PH_CUDA_DECOMPRESSION_PLAN *PPH_CUDA_DECOMPRESSION_PLAN;

typedef struct _PH_CUDA_DECOMPRESSION_CHUNK {
    size_t Offset;
    size_t CompressedBytes;
    size_t DecodedBytes;
    unsigned char SnappyPrefix[4];
} PH_CUDA_DECOMPRESSION_CHUNK, *PPH_CUDA_DECOMPRESSION_CHUNK;

typedef enum _PH_CUDA_DECOMPRESSION_STATUS {
    PhCudaDecompressionSuccess,
    PhCudaDecompressionInvalidArgument,
    PhCudaDecompressionUnsupported,
    PhCudaDecompressionFailed,
    PhCudaDecompressionExecutionError
} PH_CUDA_DECOMPRESSION_STATUS;

typedef enum _PH_CUDA_DECOMPRESSION_CODEC {
    //
    // Independent RFC 1951, Snappy and LZ4 blocks for PhCudaHardware.
    //

    PhCudaDeflate = 1,
    PhCudaSnappy = 2,
    PhCudaLz4 = 4,

    //
    // nvCOMP low-level encoded blocks for PhCudaNvcomp on Linux.
    //

    PhCudaAns = 8,
    PhCudaBitcomp = 16,
    PhCudaCascaded = 32
} PH_CUDA_DECOMPRESSION_CODEC;

typedef enum _PH_CUDA_DECOMPRESSION_BACKEND {
    PhCudaHardware = 1,
    PhCudaNvcomp = 2
} PH_CUDA_DECOMPRESSION_BACKEND;

//
// Create on the current CUDA device outside capture. Stream is a dedicated
// non-default cudaStream_t. Keep the same context, stream and two distinct
// cudaMalloc buffers alive through destroy. Each chunk starts on a 256-byte
// boundary in both buffers. Offset is relative to DeviceSource. Chunks
// appear in increasing order. Decoded chunks concatenate without gaps
// and exactly fill DestinationBytes. The last chunk may be short.
//
// For Snappy copy up to the first four bytes of the validated block into
// SnappyPrefix, including the canonical uncompressed length varint. Count
// the prefix in CompressedBytes. Zero this field for other codecs. Chunks
// is not retained. Reuse only with the same verified bytes and layout.
// Unsupported permits selecting a raw path before any decode is submitted.
//

PH_CUDA_DECOMPRESSION_API
PH_CUDA_DECOMPRESSION_STATUS
PhCudaCreateDecompressionPlan(
    _In_ PH_CUDA_DECOMPRESSION_BACKEND Backend,
    _In_ PH_CUDA_DECOMPRESSION_CODEC Codec,
    _In_reads_(Count) const PH_CUDA_DECOMPRESSION_CHUNK *Chunks,
    _In_ size_t Count,
    _In_ const void *DeviceSource,
    _In_ size_t SourceBytes,
    _In_ void *DeviceDestination,
    _In_ size_t DestinationBytes,
    _In_ void *Stream,
    _Outptr_result_maybenull_ PPH_CUDA_DECOMPRESSION_PLAN *PlanPointer
    );

//
// Enqueue input writes on Stream before submitting. Keep any pinned
// upload source alive and unchanged until the copy has completed.
// Finish synchronizes Stream and checks every result. Only use the output
// or reuse the plan after success. Serialize calls on one plan.
// On a decode failure discard the result and destroy the plan. Destroy
// drains pending work and clears the handle. NULL is permitted.
// ExecutionError signals a CUDA execution or stream error. Treat the
// context as potentially lost. Never resubmit. If destroy leaves the
// handle non-NULL, completion is uncertain. Keep the stream and buffers
// alive. Only another destroy attempt is permitted on that handle.
//

PH_CUDA_DECOMPRESSION_API
PH_CUDA_DECOMPRESSION_STATUS
PhCudaSubmitDecompression(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan
    );

PH_CUDA_DECOMPRESSION_API
PH_CUDA_DECOMPRESSION_STATUS
PhCudaFinishDecompression(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan
    );

PH_CUDA_DECOMPRESSION_API
PH_CUDA_DECOMPRESSION_STATUS
PhCudaDestroyDecompressionPlan(
    _Inout_opt_ PPH_CUDA_DECOMPRESSION_PLAN *PlanPointer
    );

#ifdef __cplusplus
}
#endif

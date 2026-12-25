/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    DecompressionPrivate.cuh

Abstract:

    Private plan layout and capability query handling shared with tests.

--*/

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <PerfectHash/PerfectHashCudaDecompression.h>

#define PH_MAX_DE_CHUNK (4u << 20)
#define PH_MAX_SM_CHUNK (64u << 10)

#if CUDA_VERSION >= 12080 && defined(CU_MEM_CREATE_USAGE_HW_DECOMPRESS)
#include <cudaTypedefs.h>
#define PH_HAS_DE 1
#endif

struct _PH_CUDA_DECOMPRESSION_PLAN {
    PH_CUDA_DECOMPRESSION_CODEC Codec;
    PH_CUDA_DECOMPRESSION_BACKEND Backend;
    cudaStream_t Stream;
    int Device;
    size_t Count;
    size_t *Expected;
    void *BackendState;
    void *DeviceResults;
    void *HostResults;
    size_t ResultBytes;
    bool NeedsDrain;
    bool Pending;
    bool Failed;
#ifdef PH_HAS_DE
    PFN_cuMemBatchDecompressAsync_v12060 Batch;
#endif
};

//
// Snappy blocks include a varint length. Compare it to the canonical
// encoding of the expected size. Only the DE receives the tag stream.
//

static inline
size_t
SnappyPrefix(
    _In_reads_(4) const unsigned char *Source,
    _In_ size_t Size,
    _In_ size_t Expected
    )
/*++

Routine Description:

    Return the canonical length prefix size or zero on invalid metadata. At
    least one tag byte must follow the prefix.

Arguments:

    Source - First four bytes of verified prefix metadata.

    Size - Encoded block length including the prefix.

    Expected - Exact decoded size in bytes.

Return Value:

    Number of bytes to skip, or zero on malformed metadata.

--*/
{
    unsigned char Byte;
    size_t Index = 0;

    do {
        Byte = (unsigned char)(Expected & 127);
        Expected >>= 7;
        if (Expected) {
            Byte |= 128;
        }
        if (Index >= 4 || Index + 1 >= Size || Source[Index++] != Byte) {
            return 0;
        }
    } while (Expected);
    return Index;
}

//
// Discovery may report earlier asynchronous errors. Only expected
// capability misses allow a caller to fall back to a different path.
//

static inline
PH_CUDA_DECOMPRESSION_STATUS
DecompressionSymbolStatus(
    _In_ cudaError_t Error,
    _In_opt_ const void *Address
    )
/*++

Routine Description:

    Distinguish a missing entry point from a runtime execution error.

Arguments:

    Error - Result of the runtime entry point query.

    Address - Driver entry point returned by the runtime, if any.

Return Value:

    Success, Unsupported or ExecutionError.

--*/
{
    if (Error == cudaErrorNotSupported || Error == cudaErrorSymbolNotFound ||
        Error == cudaErrorCallRequiresNewerDriver ||
        (Error == cudaSuccess && !Address)) {
        return PhCudaDecompressionUnsupported;
    }
    return Error == cudaSuccess ? PhCudaDecompressionSuccess :
                                  PhCudaDecompressionExecutionError;
}

static inline
PH_CUDA_DECOMPRESSION_STATUS
DecompressionAttributeStatus(
    _In_ CUresult Result
    )
/*++

Routine Description:

    Treat unsupported attribute IDs as a capability miss. Other errors can
    indicate prior asynchronous failures.

Arguments:

    Result - Driver attribute query result.

Return Value:

    Success, Unsupported or ExecutionError.

--*/
{
    if (Result == CUDA_ERROR_INVALID_VALUE ||
        Result == CUDA_ERROR_NOT_SUPPORTED) {
        return PhCudaDecompressionUnsupported;
    }
    return Result == CUDA_SUCCESS ? PhCudaDecompressionSuccess :
                                    PhCudaDecompressionExecutionError;
}

static inline
PH_CUDA_DECOMPRESSION_STATUS
DecompressionStreamFailure(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan,
    _In_ PH_CUDA_DECOMPRESSION_STATUS Status
    )
/*++

Routine Description:

    A stream check can report failure after the caller queued an upload
    but before the first decoder operation. Drain that upload at teardown.

Arguments:

    Plan - The current device plan and its dedicated stream.

    Status - Failure reported by the stream check.

Return Value:

    Original stream check status.

--*/
{
    if (Status == PhCudaDecompressionExecutionError) {
        Plan->Failed = true;
        Plan->NeedsDrain = true;
    }
    return Status;
}

template<class WAIT, class QUERY>
static inline
PH_CUDA_DECOMPRESSION_STATUS
DrainDecompressionStream(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN *PlanPointer,
    _In_ WAIT Wait,
    _In_ QUERY Query
    )
/*++

Routine Description:

    Confirm completion with a wait or a query. Retry the wait once on failure
    and preserve the original execution error. Clear the handle only when
    it is safe for the caller to release the plan.

Arguments:

    PlanPointer - Cleared only when outstanding work has completed.

    Wait - Wait for the stream to complete.

    Query - Poll for completion after a failed wait.

Return Value:

    ExecutionError on any failed wait, even after a successful retry.

--*/
{
    PPH_CUDA_DECOMPRESSION_PLAN Plan = *PlanPointer;

    if (!Plan->NeedsDrain || Wait(Plan->Stream) == cudaSuccess) {
        *PlanPointer = NULL;
        return PhCudaDecompressionSuccess;
    }
    Plan->Failed = true;
    if (Query(Plan->Stream) == cudaSuccess ||
        Wait(Plan->Stream) == cudaSuccess ||
        Query(Plan->Stream) == cudaSuccess) {
        *PlanPointer = NULL;
    }
    return PhCudaDecompressionExecutionError;
}

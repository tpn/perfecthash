/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Decompression.cu

Abstract:

    Prepare a reusable batch for the decompression engine or an explicitly
    requested SM decoder. Never switch backends after a launch.

--*/

#include <stdlib.h>
#include "DecompressionPrivate.cuh"

static
PH_CUDA_DECOMPRESSION_STATUS
AllocateDecompressionBuffer(
    _Out_ void **Buffer,
    _In_ size_t Bytes
    )
/*++

Routine Description:

    Allocate plan storage and distinguish memory exhaustion from a potential
    CUDA execution failure.

Arguments:

    Buffer - Receives the device allocation.

    Bytes - Number of bytes to allocate.

Return Value:

    Success, allocation failure or a CUDA execution error.

--*/
{
    cudaError_t Error;

    Error = cudaMalloc(Buffer, Bytes);
    if (Error == cudaErrorMemoryAllocation) {
        return PhCudaDecompressionFailed;
    }
    return Error == cudaSuccess ? PhCudaDecompressionSuccess :
                                  PhCudaDecompressionExecutionError;
}

#ifdef PERFECTHASH_USE_NVCOMP
#include "NvcompDecompression.cuh"
#endif

#ifdef PH_HAS_DE

template<class FUNCTION>
static
PH_CUDA_DECOMPRESSION_STATUS
ResolveDecompressionFunction(
    _In_z_ const char *Symbol,
    _Out_ FUNCTION *Function
    )
/*++

Routine Description:

    Resolve a driver function without introducing a driver link dependency.
    Missing symbols permit fallback.

Arguments:

    Symbol - Unversioned CUDA driver function name.

    Function - Receives the compatible driver entry point on success.

Return Value:

    Unsupported for unavailable symbols. ExecutionError on CUDA failure.

--*/
{
    void *Address = NULL;
    cudaError_t Error;
    PH_CUDA_DECOMPRESSION_STATUS Status;

    //
    // Request our minimum supported toolkit version. This selects
    // the v12060 batch signature exposed in CUDA 12.8 cudaTypedefs.h.
    //

    Error = cudaGetDriverEntryPointByVersion(Symbol, &Address, 12080,
                                             cudaEnableDefault);
    Status = DecompressionSymbolStatus(Error, Address);
    if (Status == PhCudaDecompressionSuccess) {
        *Function = reinterpret_cast<FUNCTION>(Address);
    }
    return Status;
}

static
PH_CUDA_DECOMPRESSION_STATUS
PrepareHardware(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan,
    _In_reads_(Plan->Count) const PH_CUDA_DECOMPRESSION_CHUNK *Chunks,
    _In_ const unsigned char *Source,
    _In_ unsigned char *Destination
    )
/*++

Routine Description:

    Check the selected algorithm, maximum length and all three allocations
    before constructing the batch. Retain descriptors until destruction.

Arguments:

    Plan - The current device plan and its dedicated stream.

    Chunks - Validated host block metadata in output order.

    Source - Base of the encoded device buffer.

    Destination - Base of the contiguous output device buffer.

Return Value:

    Success when the batch is ready. Unsupported permits raw fallback.

--*/
{
    decltype(&cuDeviceGetAttribute) Attribute;
    decltype(&cuPointerGetAttribute) Pointer;
    CUmemDecompressParams *Entries;
    PH_CUDA_DECOMPRESSION_STATUS Status;
    CUresult Result;
    const void *Buffers[] = { Source, Destination, NULL };
    size_t Index;
    size_t Skip;
    unsigned int Capable;
    int Mask;
    int Maximum;
    int DriverVersion;

    //
    // Resolve through the CUDA runtime already used by PerfectHashCuda.
    // A request for a newer version than the driver supports would
    // return cudaErrorInvalidValue even on a valid runtime installation.
    // A driver can expose the symbol and a nonzero limit with a zero mask.
    //

    if (cudaDriverGetVersion(&DriverVersion) != cudaSuccess) {
        return PhCudaDecompressionExecutionError;
    }
    if (DriverVersion < 12080) {
        return PhCudaDecompressionUnsupported;
    }
    Status = ResolveDecompressionFunction("cuMemBatchDecompressAsync",
                                          &Plan->Batch);
    if (Status != PhCudaDecompressionSuccess) {
        return Status;
    }
    Status = ResolveDecompressionFunction("cuDeviceGetAttribute", &Attribute);
    if (Status != PhCudaDecompressionSuccess) {
        return Status;
    }
    Status = ResolveDecompressionFunction("cuPointerGetAttribute", &Pointer);
    if (Status != PhCudaDecompressionSuccess) {
        return Status;
    }
    Result = Attribute(&Mask,
                       CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK,
                       Plan->Device);
    Status = DecompressionAttributeStatus(Result);
    if (Status != PhCudaDecompressionSuccess) {
        return Status;
    }
    if (!(Mask & Plan->Codec)) {
        return PhCudaDecompressionUnsupported;
    }
    Result = Attribute(&Maximum,
                       CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH,
                       Plan->Device);
    Status = DecompressionAttributeStatus(Result);
    if (Status != PhCudaDecompressionSuccess) {
        return Status;
    }
    if (Maximum <= 0) {
        return PhCudaDecompressionUnsupported;
    }
    for (Index = 0; Index < Plan->Count; Index++) {
        if (Chunks[Index].CompressedBytes > (size_t)Maximum ||
            Chunks[Index].DecodedBytes > (size_t)Maximum) {
            return PhCudaDecompressionUnsupported;
        }
    }

    //
    // Avoid consuming device memory until both caller buffers qualify.
    // The driver's length records require eligible memory as well.
    //

    for (Index = 0; Index < 3; Index++) {
        if (Index == 2) {
            Status = AllocateDecompressionBuffer(&Plan->DeviceResults,
                                                 Plan->ResultBytes);
            if (Status != PhCudaDecompressionSuccess) {
                return Status;
            }
            Buffers[Index] = Plan->DeviceResults;
        }
        Capable = 0;
        Result = Pointer(&Capable,
                         CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE,
                         (CUdeviceptr)Buffers[Index]);
        Status = DecompressionAttributeStatus(Result);
        if (Status != PhCudaDecompressionSuccess) {
            return Status;
        }
        if (!Capable) {
            return PhCudaDecompressionUnsupported;
        }
    }

    Entries = (CUmemDecompressParams *)calloc(Plan->Count, sizeof(*Entries));
    if (!Entries) {
        return PhCudaDecompressionFailed;
    }
    Plan->BackendState = Entries;
    for (Index = 0; Index < Plan->Count; Index++) {
        const PH_CUDA_DECOMPRESSION_CHUNK *Chunk = &Chunks[Index];
        CUmemDecompressParams *Entry = &Entries[Index];

        Skip = 0;
        if (Plan->Codec == PhCudaSnappy) {
            Skip = SnappyPrefix(Chunk->SnappyPrefix,
                                Chunk->CompressedBytes,
                                Chunk->DecodedBytes);
        }
        Entry->src = Source + Chunk->Offset + Skip;
        Entry->srcNumBytes = Chunk->CompressedBytes - Skip;
        Entry->dst = Destination;
        Entry->dstNumBytes = Chunk->DecodedBytes;
        Entry->dstActBytes = (cuuint32_t *)Plan->DeviceResults + Index;
        Entry->algo = (CUmemDecompressAlgorithm)Plan->Codec;
        Destination += Chunk->DecodedBytes;
    }
    return PhCudaDecompressionSuccess;
}

#endif

static
PH_CUDA_DECOMPRESSION_STATUS
CheckStream(
    _In_ PPH_CUDA_DECOMPRESSION_PLAN Plan
    )
/*++

Routine Description:

    Check the current device and reject stream capture before changing the
    state of a plan.

Arguments:

    Plan - The current device plan and its dedicated stream.

Return Value:

    Success for a matching device and a stream outside capture.

--*/
{
    cudaStreamCaptureStatus Capture;
    int Device;

#if CUDART_VERSION >= 12080
    if (cudaStreamGetDevice(Plan->Stream, &Device) != cudaSuccess) {
        return PhCudaDecompressionExecutionError;
    }
    if (Device != Plan->Device) {
        return PhCudaDecompressionInvalidArgument;
    }
#endif
    if (cudaGetDevice(&Device) != cudaSuccess ||
        cudaStreamIsCapturing(Plan->Stream, &Capture) != cudaSuccess) {
        return PhCudaDecompressionExecutionError;
    }
    if (Device != Plan->Device || Capture != cudaStreamCaptureStatusNone) {
        return PhCudaDecompressionInvalidArgument;
    }
    return PhCudaDecompressionSuccess;
}

static
PH_CUDA_DECOMPRESSION_STATUS
CheckDeviceBuffer(
    _In_ const void *Address,
    _In_ int Device
    )
/*++

Routine Description:

    Require device memory on the selected device. Propagate asynchronous
    errors separately from invalid arguments.

Arguments:

    Address - Address of the device allocation to check.

    Device - Current CUDA device ordinal.

Return Value:

    Success for a device allocation on the selected device.

--*/
{
    cudaPointerAttributes Attributes;
    cudaError_t Error;

    Error = cudaPointerGetAttributes(&Attributes, Address);
    if (Error != cudaSuccess && Error != cudaErrorInvalidValue) {
        return PhCudaDecompressionExecutionError;
    }
    if (Error != cudaSuccess || Attributes.type != cudaMemoryTypeDevice ||
        Attributes.device != Device) {
        return PhCudaDecompressionInvalidArgument;
    }
    return PhCudaDecompressionSuccess;
}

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
    )
/*++

Routine Description:

    Validate the layout of trusted, independently encoded blocks. Prepare a
    reusable plan on the current CUDA device without enqueueing work.

Arguments:

    Backend - Requested hardware or SM decoder.

    Codec - Block encoding used throughout the section.

    Chunks - Validated host block metadata in output order.

    Count - Number of independent blocks.

    DeviceSource - Base of the caller-owned encoded device buffer.

    SourceBytes - Size of that buffer including any padding.

    DeviceDestination - Base of the caller-owned output device buffer.

    DestinationBytes - Exact decoded section length in bytes.

    Stream - Dedicated, non-default stream on the current device.

    PlanPointer - Receives the new plan on success and NULL on failure.

Return Value:

    Success with a new plan, or an error with no plan. Only Unsupported
        authorizes fallback to a raw upload.

--*/
{
    PPH_CUDA_DECOMPRESSION_PLAN Plan;
    PH_CUDA_DECOMPRESSION_STATUS Status = PhCudaDecompressionUnsupported;
    const unsigned char *Source = (const unsigned char *)DeviceSource;
    unsigned char *Destination = (unsigned char *)DeviceDestination;
    uintptr_t Start = (uintptr_t)Source;
    uintptr_t Target = (uintptr_t)Destination;
    size_t Index;
    size_t End = 0;
    size_t Total = 0;
    size_t ResultSize = sizeof(uint32_t);

    if (!PlanPointer) {
        return PhCudaDecompressionInvalidArgument;
    }
    *PlanPointer = NULL;
    if (!Count || Count > UINT32_MAX || Count > SIZE_MAX / 64 ||
        !Chunks || !Source || !Destination || !Stream ||
        Stream == cudaStreamLegacy || Stream == cudaStreamPerThread ||
        (Start & 255) || (Target & 255) ||
        SourceBytes > UINTPTR_MAX - Start ||
        DestinationBytes > UINTPTR_MAX - Target ||
        (Start < Target + DestinationBytes && Target < Start + SourceBytes) ||
        (Backend != PhCudaHardware && Backend != PhCudaNvcomp) ||
        (Codec != PhCudaDeflate && Codec != PhCudaSnappy &&
         Codec != PhCudaLz4 && Codec != PhCudaAns &&
         Codec != PhCudaBitcomp && Codec != PhCudaCascaded)) {
        return PhCudaDecompressionInvalidArgument;
    }

    for (Index = 0; Index < Count; Index++) {
        const PH_CUDA_DECOMPRESSION_CHUNK *Chunk = &Chunks[Index];

        if (Chunk->Offset < End || Chunk->Offset > SourceBytes ||
            (Chunk->Offset & 255) || (Total & 255) ||
            !Chunk->CompressedBytes || !Chunk->DecodedBytes ||
            Chunk->CompressedBytes > SourceBytes - Chunk->Offset ||
            Chunk->DecodedBytes > DestinationBytes - Total) {
            return PhCudaDecompressionInvalidArgument;
        }
        if (Chunk->CompressedBytes > PH_MAX_DE_CHUNK ||
            Chunk->DecodedBytes > PH_MAX_DE_CHUNK ||
            (Backend == PhCudaNvcomp &&
             Chunk->DecodedBytes > PH_MAX_SM_CHUNK)) {
            return PhCudaDecompressionUnsupported;
        }
        if (Codec == PhCudaSnappy &&
            !SnappyPrefix(Chunk->SnappyPrefix,
                          Chunk->CompressedBytes,
                          Chunk->DecodedBytes)) {
            return PhCudaDecompressionInvalidArgument;
        }
        End = Chunk->Offset + Chunk->CompressedBytes;
        Total += Chunk->DecodedBytes;
    }
    if (Total != DestinationBytes) {
        return PhCudaDecompressionInvalidArgument;
    }

    if (Backend == PhCudaHardware) {
#ifdef PH_HAS_DE
        if (Codec != PhCudaDeflate && Codec != PhCudaLz4 &&
            Codec != PhCudaSnappy) {
            return PhCudaDecompressionUnsupported;
        }
#else
        return PhCudaDecompressionUnsupported;
#endif
    } else {
#ifdef PERFECTHASH_USE_NVCOMP
        if (Codec != PhCudaAns && Codec != PhCudaBitcomp &&
            Codec != PhCudaCascaded) {
            return PhCudaDecompressionUnsupported;
        }
        if (!NvcompLibrary()) {
            return PhCudaDecompressionUnsupported;
        }
        ResultSize = sizeof(size_t) + sizeof(nvcompStatus_t);
#else
        return PhCudaDecompressionUnsupported;
#endif
    }

    Plan = (PPH_CUDA_DECOMPRESSION_PLAN)calloc(1, sizeof(*Plan));
    if (!Plan) {
        return PhCudaDecompressionFailed;
    }
    Plan->Backend = Backend;
    Plan->Codec = Codec;
    Plan->Count = Count;
    Plan->Stream = (cudaStream_t)Stream;
    Plan->ResultBytes = Count * ResultSize;
    if (cudaGetDevice(&Plan->Device) != cudaSuccess) {
        free(Plan);
        return PhCudaDecompressionExecutionError;
    }
    Status = CheckStream(Plan);
    if (Status == PhCudaDecompressionSuccess) {
        Status = CheckDeviceBuffer(Source, Plan->Device);
    }
    if (Status == PhCudaDecompressionSuccess) {
        Status = CheckDeviceBuffer(Destination, Plan->Device);
    }
    if (Status != PhCudaDecompressionSuccess) {
        free(Plan);
        return Status;
    }

#ifdef PH_HAS_DE
    if (Backend == PhCudaHardware) {
        Status = PrepareHardware(Plan, Chunks, Source, Destination);
    }
#endif
#ifdef PERFECTHASH_USE_NVCOMP
    if (Backend == PhCudaNvcomp) {
        Status = PrepareNvcomp(Plan, Chunks, Source, Destination);
    }
#endif
    if (Status == PhCudaDecompressionSuccess) {
        Plan->Expected = (size_t *)calloc(Count, sizeof(size_t));
        Plan->HostResults = malloc(Plan->ResultBytes);
        if (!Plan->Expected || !Plan->HostResults) {
            Status = PhCudaDecompressionFailed;
        }
    }
    if (Status != PhCudaDecompressionSuccess) {
        if (PhCudaDestroyDecompressionPlan(&Plan) !=
            PhCudaDecompressionSuccess) {
            return PhCudaDecompressionExecutionError;
        }
        return Status;
    }

    for (Index = 0; Index < Count; Index++) {
        Plan->Expected[Index] = Chunks[Index].DecodedBytes;
    }
    *PlanPointer = Plan;
    return PhCudaDecompressionSuccess;
}

PH_CUDA_DECOMPRESSION_STATUS
PhCudaSubmitDecompression(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan
    )
/*++

Routine Description:

    Queue a decode and mark it pending. Once submission begins, any error
    prevents further use except destruction.

Arguments:

    Plan - The current device plan and its dedicated stream.

Return Value:

    Success after enqueueing the batch. Call Finish before reading the output.

--*/
{
    bool Submitted = false;
    PH_CUDA_DECOMPRESSION_STATUS Status;

    if (!Plan || Plan->Pending || Plan->Failed) {
        return PhCudaDecompressionInvalidArgument;
    }
    Status = CheckStream(Plan);
    if (Status != PhCudaDecompressionSuccess) {
        return DecompressionStreamFailure(Plan, Status);
    }

    //
    // Clear previous lengths so an unwritten result cannot pass on reuse.
    // After enqueueing any work, failure requires destruction and drain.
    //

    Plan->Failed = true;
    Plan->NeedsDrain = true;
    if (cudaMemsetAsync(Plan->DeviceResults, 0xff, Plan->ResultBytes,
                        Plan->Stream) != cudaSuccess) {
        return PhCudaDecompressionExecutionError;
    }

#ifdef PH_HAS_DE
    if (Plan->Backend == PhCudaHardware) {
        CUmemDecompressParams *Entries;

        Entries = (CUmemDecompressParams *)Plan->BackendState;
        Submitted = Plan->Batch(Entries, Plan->Count, 0, NULL,
                                Plan->Stream) == CUDA_SUCCESS;
    }
#endif
#ifdef PERFECTHASH_USE_NVCOMP
    if (Plan->Backend == PhCudaNvcomp) {
        Submitted = SubmitNvcomp(Plan) == PhCudaDecompressionSuccess;
    }
#endif
    if (!Submitted) {
        return PhCudaDecompressionExecutionError;
    }
    Plan->Pending = true;
    Plan->Failed = false;
    return PhCudaDecompressionSuccess;
}

PH_CUDA_DECOMPRESSION_STATUS
PhCudaFinishDecompression(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan
    )
/*++

Routine Description:

    Wait for pending output and check each result record. Only a successful
    completion permits reuse.

Arguments:

    Plan - The current device plan and its dedicated stream.

Return Value:

    Success only after completion and validation of every block.

--*/
{
    size_t Index;
    PH_CUDA_DECOMPRESSION_STATUS Status;

    if (!Plan || !Plan->Pending || Plan->Failed) {
        return PhCudaDecompressionInvalidArgument;
    }
    Status = CheckStream(Plan);
    if (Status != PhCudaDecompressionSuccess) {
        return DecompressionStreamFailure(Plan, Status);
    }
    Plan->Pending = false;
    Plan->Failed = true;
    if (cudaMemcpyAsync(Plan->HostResults, Plan->DeviceResults,
                        Plan->ResultBytes, cudaMemcpyDeviceToHost,
                        Plan->Stream) != cudaSuccess ||
        cudaStreamSynchronize(Plan->Stream) != cudaSuccess) {
        return PhCudaDecompressionExecutionError;
    }
    Plan->NeedsDrain = false;
    if (Plan->Backend == PhCudaHardware) {
        const uint32_t *Actual = (const uint32_t *)Plan->HostResults;

        for (Index = 0; Index < Plan->Count; Index++) {
            if (Actual[Index] != Plan->Expected[Index]) {
                return PhCudaDecompressionFailed;
            }
        }
    }
#ifdef PERFECTHASH_USE_NVCOMP
    else if (!ValidateNvcomp(Plan)) {
        return PhCudaDecompressionFailed;
    }
#endif

    Plan->Failed = false;
    return PhCudaDecompressionSuccess;
}

PH_CUDA_DECOMPRESSION_STATUS
PhCudaDestroyDecompressionPlan(
    _Inout_opt_ PPH_CUDA_DECOMPRESSION_PLAN *PlanPointer
    )
/*++

Routine Description:

    Release the plan and clear the handle after confirming completion.
    Preserve the handle if the stream may still reference plan storage.

Arguments:

    PlanPointer - Address of the caller's plan handle.

Return Value:

    Success on release. On error a non-NULL handle requires a later destroy
        attempt.

--*/
{
    PPH_CUDA_DECOMPRESSION_PLAN Plan;
    PH_CUDA_DECOMPRESSION_STATUS Status;

    if (!PlanPointer || !*PlanPointer) {
        return PhCudaDecompressionSuccess;
    }
    Plan = *PlanPointer;
    Status = DrainDecompressionStream(PlanPointer,
                                      cudaStreamSynchronize,
                                      cudaStreamQuery);
    if (*PlanPointer) {
        return Status;
    }

#ifdef PERFECTHASH_USE_NVCOMP
    if (Plan->Backend == PhCudaNvcomp &&
        ReleaseNvcomp(Plan) != PhCudaDecompressionSuccess) {
        Status = PhCudaDecompressionExecutionError;
    }
#endif
    if (Plan->Backend == PhCudaHardware) {
        free(Plan->BackendState);
    }
    free(Plan->HostResults);
    if (Plan->DeviceResults && cudaFree(Plan->DeviceResults) != cudaSuccess) {
        Status = PhCudaDecompressionExecutionError;
    }
    free(Plan->Expected);
    free(Plan);
    return Status;
}

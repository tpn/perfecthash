/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    NvcompDecompression.cuh

Abstract:

    Linux nvCOMP 5.3 low-level adapter for trusted device blocks. Resolve
    just the selected codec and force execution on CUDA cores.

--*/

#pragma once

#if defined(__linux__)

#include <dlfcn.h>
#include <new>
#include <nvcomp.h>
#include <nvcomp/version.h>
#include <nvcomp/ans.h>
#include <nvcomp/bitcomp.h>
#include <nvcomp/cascaded.h>
#if NVCOMP_VER_MAJOR != 5 || NVCOMP_VER_MINOR < 3
#error PERFECTHASH_USE_NVCOMP requires nvCOMP 5.3 or later 5.x headers
#endif

static
void *
OpenNvcompLibrary(
    void
    )
/*++

Routine Description:

    Load a compatible nvCOMP runtime on Linux. Return NULL when the runtime is
    absent or has an incompatible ABI.

Arguments:

    None.

Return Value:

    A library handle or NULL if no compatible runtime was found.

--*/
{
    void *Library;
    decltype(&nvcompGetProperties) GetProperties;
    nvcompProperties_t Properties = {};

    Library = dlopen("libnvcomp.so.5", RTLD_NOW | RTLD_LOCAL);
    if (!Library) {
        return NULL;
    }

    //
    // The SONAME identifies only the major version. Check the library
    // against the header ABI before passing any codec option structures.
    //

    GetProperties = reinterpret_cast<decltype(GetProperties)>(
        dlsym(Library, "nvcompGetProperties"));
    if (!GetProperties || GetProperties(&Properties) != nvcompSuccess ||
        Properties.version != NVCOMP_VER ||
        Properties.cudart_version / 1000 != CUDART_VERSION / 1000) {
        dlclose(Library);
        return NULL;
    }
    return Library;
}

static
void *
NvcompLibrary(
    void
    )
/*++

Routine Description:

    Return the cached result of the first attempt to open nvCOMP.

Arguments:

    None.

Return Value:

    The process-wide library handle or NULL.

--*/
{
    //
    // C++ guarantees thread-safe initialization on first use. Hold one
    // reference until process exit so destroying a decoder never tears
    // down CUDA registrations. A failed lookup is cached as well.
    //

    static void *const Library = OpenNvcompLibrary();

    return Library;
}

typedef struct _PH_NVCOMP_STATE {
    void *Decoder;
    void *Workspace;
    size_t WorkspaceBytes;
    void **Host;
    void *Device;
    size_t UploadBytes;
} PH_NVCOMP_STATE, *PPH_NVCOMP_STATE;

static
PH_CUDA_DECOMPRESSION_STATUS
ReleaseNvcomp(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan
    )
/*++

Routine Description:

    Free only per-plan storage once the caller has drained the stream.

Arguments:

    Plan - The current device plan and its dedicated stream.

Return Value:

    Success unless CUDA reported a failure during release.

--*/
{
    auto State = static_cast<PPH_NVCOMP_STATE>(Plan->BackendState);
    PH_CUDA_DECOMPRESSION_STATUS Status = PhCudaDecompressionSuccess;

    if (!State) {
        return Status;
    }
    if (State->Device && cudaFree(State->Device) != cudaSuccess) {
        Status = PhCudaDecompressionExecutionError;
    }
    free(State->Host);
    if (State->Workspace && cudaFree(State->Workspace) != cudaSuccess) {
        Status = PhCudaDecompressionExecutionError;
    }
    delete State;
    Plan->BackendState = nullptr;
    return Status;
}

//
// The three APIs use different option types. Preserve their declared signatures
// without linking against the library. A nonzero maximum requests setup.
//

template<class QUERY, class DECODE, class OPTIONS>
static
PH_CUDA_DECOMPRESSION_STATUS
InvokeNvcomp(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan,
    _In_ size_t Maximum,
    _In_ size_t Total,
    _In_ OPTIONS Options,
    _In_z_ const char *QueryName,
    _In_z_ const char *DecoderName
    )
/*++

Routine Description:

    Query scratch requirements during setup or launch the selected decoder
    with its native options and CUDA backend.

Arguments:

    Plan - The current device plan and its dedicated stream.

    Maximum - Largest decoded block in bytes, or zero to submit.

    Total - Total decoded bytes during setup, zero during submission.

    Options - Codec defaults, with the backend selected here.

    QueryName - Name of the workspace query in the runtime library.

    DecoderName - Name of the batched decompression entry point.

Return Value:

    Status of the workspace query or decoder launch.

--*/
{
    auto State = static_cast<PPH_NVCOMP_STATE>(Plan->BackendState);
    size_t Count = Plan->Count;
    nvcompStatus_t Status;

    Options.backend = NVCOMP_DECOMPRESS_BACKEND_CUDA;
    if (Maximum) {
        auto Query = reinterpret_cast<QUERY>(dlsym(NvcompLibrary(), QueryName));

        State->Decoder = dlsym(NvcompLibrary(), DecoderName);
        if (!Query || !State->Decoder) {
            return PhCudaDecompressionUnsupported;
        }
        Status = Query(Count, Maximum, Options, &State->WorkspaceBytes, Total);
        if (Status == nvcompErrorNotSupported) {
            return PhCudaDecompressionUnsupported;
        }
    } else {
        auto Decode = reinterpret_cast<DECODE>(State->Decoder);
        auto Sources = static_cast<void **>(State->Device);
        auto Destinations = Sources + Count;
        auto Sizes = reinterpret_cast<size_t *>(Destinations + Count);
        auto Actual = static_cast<size_t *>(Plan->DeviceResults);
        auto Statuses = reinterpret_cast<nvcompStatus_t *>(Actual + Count);

        Status = Decode(Sources, Sizes, Sizes + Count, Actual, Count,
                        State->Workspace, State->WorkspaceBytes,
                        Destinations, Options, Statuses, Plan->Stream);
    }
    return Status == nvcompSuccess ? PhCudaDecompressionSuccess :
                                     PhCudaDecompressionFailed;
}

static
PH_CUDA_DECOMPRESSION_STATUS
DispatchNvcomp(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan,
    _In_ size_t Maximum,
    _In_ size_t Total
    )
/*++

Routine Description:

    Select the low-level nvCOMP entry points for the requested codec.

Arguments:

    Plan - The current device plan and its dedicated stream.

    Maximum - Largest decoded block in bytes, or zero to submit.

    Total - Total decoded bytes during setup, zero during submission.

Return Value:

    The selected operation status or Unsupported for other codecs.

--*/
{
#define PH_NVCOMP_CASE(Codec, Prefix)                                         \
    case Codec:                                                              \
        return InvokeNvcomp<decltype(&Prefix##GetTempSizeAsync),              \
                            decltype(&Prefix##Async)>(                        \
            Plan, Maximum, Total, Prefix##DefaultOpts,                        \
            #Prefix "GetTempSizeAsync", #Prefix "Async")

    switch (Plan->Codec) {
        PH_NVCOMP_CASE(PhCudaAns, nvcompBatchedANSDecompress);
        PH_NVCOMP_CASE(PhCudaBitcomp, nvcompBatchedBitcompDecompress);
        PH_NVCOMP_CASE(PhCudaCascaded, nvcompBatchedCascadedDecompress);
        default:
            return PhCudaDecompressionUnsupported;
    }
#undef PH_NVCOMP_CASE
}

static
PH_CUDA_DECOMPRESSION_STATUS
PrepareNvcomp(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan,
    _In_reads_(Plan->Count) const PH_CUDA_DECOMPRESSION_CHUNK *Chunks,
    _In_ const unsigned char *Source,
    _In_ unsigned char *Destination
    )
/*++

Routine Description:

    Prepare the device workspace and host pointer and length tables without
    enqueueing any transfers.

Arguments:

    Plan - The current device plan and its dedicated stream.

    Chunks - Validated host block metadata in output order.

    Source - Base of the encoded device buffer.

    Destination - Base of the contiguous output device buffer.

Return Value:

    Success when all per-plan storage and descriptors are ready.

--*/
{
    constexpr size_t Stride = 2 * (sizeof(void *) + sizeof(size_t));
    size_t Count = Plan->Count;
    size_t Maximum = 0;
    size_t Total = 0;
    size_t Index;
    size_t *Sizes;
    PPH_NVCOMP_STATE State;
    PH_CUDA_DECOMPRESSION_STATUS Status;

    if (!Count || Count > SIZE_MAX / Stride) {
        return PhCudaDecompressionInvalidArgument;
    }
    State = new (std::nothrow) PH_NVCOMP_STATE{};
    if (!State) {
        return PhCudaDecompressionFailed;
    }
    Plan->BackendState = State;
    for (Index = 0; Index < Count; ++Index) {
        if (Maximum < Chunks[Index].DecodedBytes) {
            Maximum = Chunks[Index].DecodedBytes;
        }
        Total += Chunks[Index].DecodedBytes;
    }
    Status = DispatchNvcomp(Plan, Maximum, Total);
    if (Status != PhCudaDecompressionSuccess) {
        return Status;
    }

    //
    // Keep the four host metadata arrays until the stream has drained.
    // The two size arrays follow the two pointer arrays in the same order.
    //

    Status = AllocateDecompressionBuffer(&Plan->DeviceResults,
                                          Plan->ResultBytes);
    if (Status != PhCudaDecompressionSuccess) {
        return Status;
    }
    State->Host = (void **)calloc(Count, Stride);
    if (!State->Host) {
        return PhCudaDecompressionFailed;
    }
    if (State->WorkspaceBytes) {
        Status = AllocateDecompressionBuffer(&State->Workspace,
                                              State->WorkspaceBytes);
        if (Status != PhCudaDecompressionSuccess) {
            return Status;
        }
    }
    Status = AllocateDecompressionBuffer(&State->Device,
                                          Count * Stride);
    if (Status != PhCudaDecompressionSuccess) {
        return Status;
    }
    Sizes = reinterpret_cast<size_t *>(State->Host + 2 * Count);
    for (Index = 0; Index < Count; ++Index) {
        State->Host[Index] = const_cast<unsigned char *>(Source) +
                             Chunks[Index].Offset;
        State->Host[Count + Index] = Destination;
        Sizes[Index] = Chunks[Index].CompressedBytes;
        Sizes[Count + Index] = Chunks[Index].DecodedBytes;
        Destination += Chunks[Index].DecodedBytes;
    }
    State->UploadBytes = Count * Stride;
    return PhCudaDecompressionSuccess;
}

static
PH_CUDA_DECOMPRESSION_STATUS
SubmitNvcomp(
    _Inout_ PPH_CUDA_DECOMPRESSION_PLAN Plan
    )
/*++

Routine Description:

    Upload the immutable descriptor arrays on first use and enqueue SM
    decompression on the plan stream.

Arguments:

    Plan - The current device plan and its dedicated stream.

Return Value:

    Status of the descriptor upload and decoder launch.

--*/
{
    auto State = static_cast<PPH_NVCOMP_STATE>(Plan->BackendState);

    //
    // Upload descriptors once, after ownership passes to the caller.
    // Creation failure can then unwind without any queued transfers.
    //

    if (State->UploadBytes) {
        if (cudaMemcpyAsync(State->Device, State->Host, State->UploadBytes,
                            cudaMemcpyHostToDevice,
                            Plan->Stream) != cudaSuccess) {
            return PhCudaDecompressionExecutionError;
        }
        State->UploadBytes = 0;
    }
    return DispatchNvcomp(Plan, 0, 0);
}

static
bool
ValidateNvcomp(
    _In_ PPH_CUDA_DECOMPRESSION_PLAN Plan
    )
/*++

Routine Description:

    Require a matching decoded length and success status for every block.

Arguments:

    Plan - The current device plan and its dedicated stream.

Return Value:

    True if all blocks completed with their expected sizes.

--*/
{
    auto Actual = static_cast<const size_t *>(Plan->HostResults);
    auto Statuses = reinterpret_cast<const nvcompStatus_t *>(
        Actual + Plan->Count);
    size_t Index;

    for (Index = 0; Index < Plan->Count; ++Index) {
        if (Actual[Index] != Plan->Expected[Index] ||
            Statuses[Index] != nvcompSuccess) {
            return false;
        }
    }
    return true;
}

#endif

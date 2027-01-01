/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaDecompressionTest.cpp

Abstract:

    Exercise the public plan API with independently encoded blocks.
    Run with auto, sm or absent and an optional CUDA device ordinal,
    or with incompatible and the path to the test library.

--*/

#include "../src/PerfectHashCuda/DecompressionPrivate.cuh"
#ifdef PERFECTHASH_USE_NVCOMP
#include <dlfcn.h>
#include <nvcomp/shared_types.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "NvcompFixtures.hpp"

#define CHECK(Condition) do {                                              \
    if (!(Condition)) {                                                    \
        std::fprintf(stderr, "line %d failed %s\n", __LINE__, #Condition); \
        std::exit(1);                                                      \
    }                                                                      \
} while (0)

constexpr auto Invalid = PhCudaDecompressionInvalidArgument;
constexpr auto Unsupported = PhCudaDecompressionUnsupported;
constexpr auto Success = PhCudaDecompressionSuccess;
constexpr auto ExecutionError = PhCudaDecompressionExecutionError;
constexpr size_t OverLimit = (4u << 20) + 1;

//
// zlib (raw RFC 1951, level 6), LZ4 and Snappy block encodings of
// "PerfectHash-IO-2" repeated 16 times and one 16-byte final block.
//

static const unsigned char Deflate[] = {
    11,72,45,74,75,77,46,241,72,44,206,208,245,244,215,53,10,24,97,124,0
};
static const unsigned char DeflateTail[] = {
    11,240,208,117,113,213,13,73,45,46,113,202,201,79,206,54,2,0
};
static const unsigned char Lz4[] = {
    255,1,80,101,114,102,101,99,116,72,97,115,104,45,73,79,45,50,
    16,0,216,80,45,73,79,45,50
};
static const unsigned char Lz4Tail[] = {
    240,1,80,72,45,68,69,45,84,101,115,116,66,108,111,99,107,50
};
static const unsigned char Snappy[] = {
    128,2,60,80,101,114,102,101,99,116,72,97,115,104,45,73,79,45,50,
    254,16,0,254,16,0,254,16,0,190,16,0
};
static const unsigned char SnappyTail[] = {
    16,60,80,72,45,68,69,45,84,101,115,116,66,108,111,99,107,50
};

typedef struct _TEST_CONTEXT {
    unsigned char *Input;
    unsigned char *Output;
    unsigned char *Results;
    cudaStream_t Stream;
    PH_CUDA_DECOMPRESSION_BACKEND Backend;
    int Required;
} TEST_CONTEXT;

static
void
TestDrain(
    void
    )
{
    PH_CUDA_DECOMPRESSION_PLAN Plan = {};
    PPH_CUDA_DECOMPRESSION_PLAN Handle = &Plan;
    int Waits = 0;
    auto Fail = [&Waits](cudaStream_t) {
        Waits++;
        return cudaErrorLaunchFailure;
    };
    auto Busy = [](cudaStream_t) { return cudaErrorNotReady; };
    auto Done = [](cudaStream_t) { return cudaSuccess; };

    CHECK(DecompressionStreamFailure(Handle, Invalid) == Invalid);
    CHECK(!Plan.NeedsDrain && !Plan.Failed);
    CHECK(DecompressionStreamFailure(Handle, ExecutionError) == ExecutionError);
    CHECK(Plan.NeedsDrain && Plan.Failed && !Plan.Pending);
    CHECK(DrainDecompressionStream(&Handle, Fail, Busy) == ExecutionError);
    CHECK(Handle == &Plan && Waits == 2);
    CHECK(PhCudaSubmitDecompression(Handle) == Invalid);
    CHECK(DrainDecompressionStream(&Handle, Fail, Done) == ExecutionError);
    CHECK(!Handle && Waits == 3);
}

static
void
TestArguments(
    _In_ const TEST_CONTEXT &Test
    )
{
    PPH_CUDA_DECOMPRESSION_PLAN Plan = nullptr;
    PH_CUDA_DECOMPRESSION_CHUNK Blocks[] = {
        {0, 4, 256, {}}, {256, 4, 16, {}}
    };
    unsigned char Overlong[] = {128, 130, 0, 60};
    unsigned char Wrong[] = {129, 2, 60, 0};
    unsigned char Prefix3[] = {128, 128, 4, 0};
    unsigned char Prefix4[] = {128, 128, 128, 2};
    auto Input = Test.Input;
    auto Output = Test.Output;
    auto Stream = Test.Stream;

    CHECK(SnappyPrefix(Prefix3, 4, 65536) == 3);
    CHECK(SnappyPrefix(Prefix3, 3, 65536) == 0);
    CHECK(SnappyPrefix(Prefix4, 5, 4194304) == 4);
    CHECK(SnappyPrefix(Prefix4, 4, 4194304) == 0);
    CHECK(SnappyPrefix(Prefix4, 5, 4194303) == 0);
    CHECK(DecompressionSymbolStatus(cudaSuccess, Input) == Success);
    CHECK(DecompressionSymbolStatus(cudaSuccess, nullptr) == Unsupported);
    CHECK(DecompressionSymbolStatus(cudaErrorNotSupported, nullptr) ==
          Unsupported);
    CHECK(DecompressionSymbolStatus(cudaErrorSymbolNotFound, nullptr) ==
          Unsupported);
    CHECK(DecompressionSymbolStatus(cudaErrorCallRequiresNewerDriver,
                                    nullptr) == Unsupported);
    CHECK(DecompressionSymbolStatus(cudaErrorLaunchFailure, nullptr) ==
          ExecutionError);
    CHECK(DecompressionAttributeStatus(CUDA_SUCCESS) == Success);
    CHECK(DecompressionAttributeStatus(CUDA_ERROR_INVALID_VALUE) ==
          Unsupported);
    CHECK(DecompressionAttributeStatus(CUDA_ERROR_NOT_SUPPORTED) ==
          Unsupported);
    CHECK(DecompressionAttributeStatus(CUDA_ERROR_ILLEGAL_ADDRESS) ==
          ExecutionError);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCudaSubmitDecompression(nullptr) == Invalid);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCudaFinishDecompression(nullptr) == Invalid);
    CHECK(PhCudaDestroyDecompressionPlan(nullptr) == Success);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PhCudaCreateDecompressionPlan(PhCudaHardware, PhCudaLz4, Blocks,
          1, Input, 4, Output, 256, Stream, nullptr) == Invalid);

#define REJECT(Codec, Count, Src, Bytes, Dst, Size, Queue)             \
    CHECK(PhCudaCreateDecompressionPlan(PhCudaHardware, Codec, Blocks, \
          Count, Src, Bytes, Dst, Size, Queue, &Plan) == Invalid &&    \
          !Plan)

    REJECT(PhCudaLz4, 0, Input, 4, Output, 256, Stream);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    REJECT(PhCudaLz4, 1, nullptr, 4, Output, 256, Stream);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    REJECT(PhCudaLz4, 1, Input, 4, nullptr, 256, Stream);
    REJECT(PhCudaLz4, 1, Input, 4, Input, 256, Stream);
    REJECT(PhCudaLz4, 1, Input + 1, 4, Output, 256, Stream);
    REJECT(PhCudaLz4, 1, Input, 3, Output, 256, Stream);
    REJECT(PhCudaLz4, 1, Input, 4, Output, 255, Stream);
    REJECT(PhCudaLz4, 1, Input, 4, Output, 257, Stream);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    REJECT(PhCudaLz4, 1, Input, 4, Output, 256, nullptr);
    REJECT(PhCudaLz4, 1, Input, 4, Output, 256, cudaStreamLegacy);
    REJECT(PhCudaLz4, 1, Input, 4, Output, 256, cudaStreamPerThread);
    REJECT(PhCudaSnappy, 1, Input, 4, Output, 256, Stream);
    std::memcpy(Blocks[0].SnappyPrefix, Wrong, 4);
    REJECT(PhCudaSnappy, 1, Input, 4, Output, 256, Stream);
    std::memcpy(Blocks[0].SnappyPrefix, Overlong, 4);
    REJECT(PhCudaSnappy, 1, Input, 4, Output, 256, Stream);
    std::memcpy(Blocks[0].SnappyPrefix, Snappy, 4);
    Blocks[0].CompressedBytes = 1;
    REJECT(PhCudaSnappy, 1, Input, 1, Output, 256, Stream);
    Blocks[0].CompressedBytes = 2;
    REJECT(PhCudaSnappy, 1, Input, 2, Output, 256, Stream);
    Blocks[1].Offset = 0;
    REJECT(PhCudaLz4, 2, Input, 260, Output, 272, Stream);
    Blocks[1].Offset = 255;
    REJECT(PhCudaLz4, 2, Input, 260, Output, 272, Stream);
#undef REJECT

    //
    // Check the supported codec boundary during setup only. No submission.
    //

    if (Test.Backend == PhCudaNvcomp && (Test.Required & PhCudaAns)) {
        Blocks[0] = {0, 4, 65536, {}};
        CHECK(PhCudaCreateDecompressionPlan(PhCudaNvcomp, PhCudaAns, Blocks,
              1, Input, 4, Output, 65536, Stream, &Plan) == Success);
        CHECK(PhCudaDestroyDecompressionPlan(&Plan) == Success && !Plan);
    }
    Blocks[0] = {0, 4, 65537, {}};
    CHECK(PhCudaCreateDecompressionPlan(PhCudaNvcomp, PhCudaAns, Blocks,
          1, Input, 4, Output, 65537, Stream, &Plan) == Unsupported);
    Blocks[0] = {0, 4, OverLimit, {}};
    CHECK(PhCudaCreateDecompressionPlan(PhCudaHardware, PhCudaLz4, Blocks,
          1, Input, 4, Output, OverLimit, Stream, &Plan) ==
          Unsupported);
    Blocks[0] = {0, OverLimit, 256, {}};
    CHECK(PhCudaCreateDecompressionPlan(PhCudaHardware, PhCudaLz4, Blocks,
          1, Input, OverLimit, Output, 256, Stream, &Plan) ==
          Unsupported);
    CHECK(!Plan);
}

template<size_t FirstSize, size_t LastSize>
static
void
TestBlocks(
    _In_ const TEST_CONTEXT &Test,
    _In_ PH_CUDA_DECOMPRESSION_CODEC Codec,
    _In_ const unsigned char (&First)[FirstSize],
    _In_ const unsigned char (&Last)[LastSize]
    )
{
    bool Standard = Codec <= PhCudaLz4;
    size_t Tail = Standard ? 16 : 256;
    PH_CUDA_DECOMPRESSION_CHUNK Blocks[] = {
        {0, FirstSize, 256, {}}, {256, LastSize, Tail, {}}
    };
    PPH_CUDA_DECOMPRESSION_PLAN Plan = nullptr;
    PH_CUDA_DECOMPRESSION_STATUS Status;
    cudaStream_t Stream = Test.Stream;
    cudaGraph_t Graph;
    unsigned char Input[512] = {};
    unsigned char Expected[512];
    unsigned char Result[512];
    size_t Index;
    int Pass;
    size_t LengthSize = Standard ? sizeof(uint32_t) : sizeof(size_t);
#ifdef PERFECTHASH_USE_NVCOMP
    nvcompStatus_t Failure = nvcompErrorCannotDecompress;
#endif

    static_assert(FirstSize <= 256 && LastSize <= 256);
    if (Codec == PhCudaSnappy) {
        static_assert(FirstSize >= 4 && LastSize >= 4);
        std::memcpy(Blocks[0].SnappyPrefix, First, 4);
        std::memcpy(Blocks[1].SnappyPrefix, Last, 4);
    }
    std::memcpy(Input, First, FirstSize);
    std::memcpy(Input + 256, Last, LastSize);
    Status = PhCudaCreateDecompressionPlan(Test.Backend, Codec, Blocks, 2,
             Test.Input, 256 + LastSize, Test.Output, 256 + Tail,
             Stream, &Plan);
    std::printf("backend=%d codec=%d status=%d\n", Test.Backend, Codec, Status);
    if (!(Test.Required & Codec)) {
        CHECK(Status == Unsupported && !Plan);
        return;
    }
    CHECK(Status == Success && Plan);
    CHECK(PhCudaFinishDecompression(Plan) == Invalid);
    CHECK(cudaStreamBeginCapture(Stream, cudaStreamCaptureModeThreadLocal) ==
          cudaSuccess);
    CHECK(PhCudaSubmitDecompression(Plan) == Invalid);
    CHECK(cudaStreamEndCapture(Stream, &Graph) == cudaSuccess);
    CHECK(cudaGraphDestroy(Graph) == cudaSuccess);

    std::memset(Expected, 0xff, sizeof(Expected));
    if (Standard) {
        for (Index = 0; Index < 256; Index += 16) {
            std::memcpy(Expected + Index, "PerfectHash-IO-2", 16);
        }
        std::memcpy(Expected + 256, "PH-DE-TestBlock2", 16);
    } else {
        for (Index = 0; Index < sizeof(Expected); Index += 4) {
            uint32_t Value = (Index % 256) / 64;

            std::memcpy(Expected + Index, &Value, sizeof(Value));
        }
    }

    for (Pass = 0; Pass < 2; ++Pass) {
        CHECK(cudaMemcpyAsync(Test.Input, Input, sizeof(Input),
                              cudaMemcpyHostToDevice, Stream) == cudaSuccess);
        CHECK(cudaMemsetAsync(Test.Output, 0xff, sizeof(Result), Stream) ==
              cudaSuccess);
        CHECK(PhCudaSubmitDecompression(Plan) == Success);
        CHECK(PhCudaSubmitDecompression(Plan) == Invalid);
        CHECK(PhCudaFinishDecompression(Plan) == Success);
        CHECK(PhCudaFinishDecompression(Plan) == Invalid);
        CHECK(cudaMemcpy(Result, Test.Output, sizeof(Result),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(!std::memcmp(Result, Expected, sizeof(Result)));
    }
    CHECK(PhCudaSubmitDecompression(Plan) == Success);
    CHECK(PhCudaDestroyDecompressionPlan(&Plan) == Success && !Plan);
    CHECK(cudaStreamQuery(Stream) == cudaSuccess);

    //
    // Damage only the second completion record after a valid decode.
    // Exercise the length and status checks independently. A failed
    // completion must permanently prevent reuse of the plan.
    //

    for (Pass = 0; Pass < (Standard ? 1 : 2); Pass++) {
        unsigned char *Results;

        CHECK(PhCudaCreateDecompressionPlan(Test.Backend, Codec, Blocks, 2,
              Test.Input, 256 + LastSize, Test.Output, 256 + Tail,
              Stream, &Plan) == Success);
        CHECK(PhCudaSubmitDecompression(Plan) == Success);
        Results = static_cast<unsigned char *>(Plan->DeviceResults);
        if (Pass == 0) {
            CHECK(cudaMemsetAsync(Results + LengthSize, 0, LengthSize,
                                  Stream) == cudaSuccess);
        }
#ifdef PERFECTHASH_USE_NVCOMP
        else {
            auto Second = Results + 2 * LengthSize + sizeof(Failure);

            CHECK(cudaMemcpyAsync(Second, &Failure, sizeof(Failure),
                                  cudaMemcpyHostToDevice, Stream) ==
                  cudaSuccess);
        }
#endif
        CHECK(PhCudaFinishDecompression(Plan) == PhCudaDecompressionFailed);
        CHECK(PhCudaSubmitDecompression(Plan) == Invalid);
        CHECK(PhCudaFinishDecompression(Plan) == Invalid);
        CHECK(PhCudaDestroyDecompressionPlan(&Plan) == Success && !Plan);
    }
}

#ifdef PH_HAS_DE
static
void *
FindEntry(
    _In_z_ const char *Name
    )
{
    void *Address = nullptr;
    cudaError_t Error;
    PH_CUDA_DECOMPRESSION_STATUS Status;

    Error = cudaGetDriverEntryPointByVersion(Name, &Address, 12080,
                                             cudaEnableDefault);
    Status = DecompressionSymbolStatus(Error, Address);
    CHECK(Status != ExecutionError);
    return Status == Success ? Address : nullptr;
}

static
int
AvailableAlgorithms(
    _In_ const TEST_CONTEXT &Test,
    _In_ int Device
    )
{
    decltype(&cuDeviceGetAttribute) Query;
    decltype(&cuPointerGetAttribute) Pointer;
    int DriverVersion;
    int Mask = 0;
    int Limit = 0;
    unsigned int Capable;
    unsigned char *Buffers[] = { Test.Input, Test.Output, Test.Results };
    unsigned char *Buffer;
    size_t Index;
    PH_CUDA_DECOMPRESSION_STATUS Status;

    CHECK(cudaDriverGetVersion(&DriverVersion) == cudaSuccess);
    if (DriverVersion < 12080) {
        return 0;
    }
    Query = reinterpret_cast<decltype(Query)>(FindEntry("cuDeviceGetAttribute"));
    Pointer = reinterpret_cast<decltype(Pointer)>(
        FindEntry("cuPointerGetAttribute"));
    if (!Query || !Pointer || !FindEntry("cuMemBatchDecompressAsync")) {
        return 0;
    }
    Status = DecompressionAttributeStatus(Query(
        &Mask, CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK, Device));
    CHECK(Status != ExecutionError);
    if (Status != Success || !(Mask & 7)) {
        return 0;
    }
    Status = DecompressionAttributeStatus(Query(
        &Limit, CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH, Device));
    CHECK(Status != ExecutionError);
    if (Status != Success || Limit < 256) {
        return 0;
    }
    for (Index = 0; Index < 3; ++Index) {
        Buffer = Buffers[Index];
        Capable = 0;
        Status = DecompressionAttributeStatus(Pointer(
            &Capable, CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE,
            reinterpret_cast<CUdeviceptr>(Buffer)));
        CHECK(Status != ExecutionError);
        if (Status != Success || !Capable) {
            return 0;
        }
    }
    return Mask & 7;
}
#endif

int
main(
    _In_ int Argc,
    _In_reads_(Argc) char **Argv
    )
{
    TEST_CONTEXT Test = {};
    const char *Mode = Argc > 1 ? Argv[1] : "auto";
    bool Incompatible = !std::strcmp(Mode, "incompatible");
    int Device = !Incompatible && Argc > 2 ? std::atoi(Argv[2]) : 0;
#ifdef PERFECTHASH_USE_NVCOMP
    void *Stub = nullptr;
#endif
    int Count = 0;
    cudaError_t Error = cudaGetDeviceCount(&Count);

    if (Error == cudaErrorNoDevice || Error == cudaErrorInsufficientDriver ||
        (Error == cudaSuccess && !Count)) {
        return 77;
    }
    CHECK(Error == cudaSuccess && Device >= 0 && Device < Count);
    CHECK(cudaSetDevice(Device) == cudaSuccess);
    if (!std::strcmp(Mode, "auto")) {
        Test.Backend = PhCudaHardware;
    } else {
#ifdef PERFECTHASH_USE_NVCOMP
        if (Incompatible) {
            CHECK(Argc == 3);
            Stub = dlopen(Argv[2], RTLD_NOW | RTLD_LOCAL);
            CHECK(Stub);
        } else
#endif
        {
            CHECK(!std::strcmp(Mode, "sm") || !std::strcmp(Mode, "absent"));
        }
        Test.Backend = PhCudaNvcomp;
        Test.Required = !std::strcmp(Mode, "sm") ?
                        PhCudaAns | PhCudaBitcomp | PhCudaCascaded : 0;
    }
    CHECK(cudaStreamCreateWithFlags(&Test.Stream, cudaStreamNonBlocking) ==
          cudaSuccess);
    CHECK(cudaMalloc(&Test.Input, OverLimit) == cudaSuccess);
    CHECK(cudaMalloc(&Test.Output, OverLimit) == cudaSuccess);
#ifdef PH_HAS_DE
    if (Test.Backend == PhCudaHardware) {
        CHECK(cudaMalloc(&Test.Results, 2 * sizeof(uint32_t)) == cudaSuccess);
        Test.Required = AvailableAlgorithms(Test, Device);
        CHECK(cudaFree(Test.Results) == cudaSuccess);
    }
#endif
    std::printf("device=%d mode=%s required=%d\n", Device, Mode, Test.Required);
    TestDrain();
    TestArguments(Test);
    TestBlocks(Test, PhCudaDeflate, Deflate, DeflateTail);
    TestBlocks(Test, PhCudaSnappy, Snappy, SnappyTail);
    TestBlocks(Test, PhCudaLz4, Lz4, Lz4Tail);
    TestBlocks(Test, PhCudaAns, AnsBlock, AnsBlock);
    TestBlocks(Test, PhCudaBitcomp, BitcompBlock, BitcompBlock);
    TestBlocks(Test, PhCudaCascaded, CascadedBlock, CascadedBlock);
#ifdef PERFECTHASH_USE_NVCOMP
    if (Stub) {
        auto Queries = reinterpret_cast<unsigned int (*)(void)>(
            dlsym(Stub, "NvcompTestQueries"));

        //
        // All three supported SM codecs returned Unsupported and NULL.
        // The first version failure must be shared by subsequent requests.
        //

        CHECK(Queries && Queries() == 1);
        CHECK(dlclose(Stub) == 0);
    }
#endif
    CHECK(cudaFree(Test.Output) == cudaSuccess);
    CHECK(cudaFree(Test.Input) == cudaSuccess);
    CHECK(cudaStreamDestroy(Test.Stream) == cudaSuccess);
    return 0;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaPilotPersistence.cu

Abstract:

    Check direct CompactPilot slots, ordinal gathers and cache restoration.
    With --size 100000000 --pairs 4, time both policies on the same
    64-bit table, alternating AB and BA alongside an AA control.

--*/

#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#include <sal.h>
#else
#include <PerfectHash/no_sal2.h>
#endif

namespace {

namespace Ph = perfecthash::cuda;
using POLICY = Ph::pilot_policy;

constexpr uint32_t Threads = 256;
constexpr auto Cache = cudaLimitPersistingL2CacheSize;
constexpr auto Attribute = cudaStreamAttributeAccessPolicyWindow;

#define REQUIRE(Condition)                        \
    do {                                          \
        if (!(Condition)) {                       \
            throw std::runtime_error(#Condition); \
        }                                         \
    } while (0)

void
Check(
    _In_ cudaError_t Status
    )
{
    if (Status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(Status));
    }
}

void
CheckBounds()
{
    cudaDeviceProp Info{};

    Info.major = 10;
    Info.l2CacheSize = 128;
    Info.persistingL2CacheMaxSize = 96;
    Info.accessPolicyMaxWindowSize = 112;
    REQUIRE(Ph::PilotWindowBudget(Info, 128) == 64);
    REQUIRE(Ph::PilotWindowBudget(Info, 128, 1) == 64);
    REQUIRE(Ph::PilotWindowBudget(Info, 32) == 32);
    Info.major = 12;
    REQUIRE(Ph::PilotWindowBudget(Info, 128, 1, 2) == 64);
    REQUIRE(Ph::PilotWindowBudget(Info, 128, 1, 3) == 64);
    REQUIRE(Ph::PilotWindowBudget(Info, 128, 0.25, 2) == 32);
    REQUIRE(Ph::PilotWindowBudget(Info, 128, 1, 1) == 96);
    Info.accessPolicyMaxWindowSize = 80;
    REQUIRE(Ph::PilotWindowBudget(Info, 128) == 80);
    REQUIRE(Ph::PilotWindowBudget(Info, 128, 2) == 0);
    Info.l2CacheSize = 0;
    REQUIRE(Ph::PilotWindowBudget(Info, 128) == 0);
}

//
// The prime multiplier exceeds every supported count, so the shuffled
// probes visit every build row once.
//

__device__
uint32_t
Row(
    _In_ uint32_t Index,
    _In_ uint32_t Count
    )
{
    return uint32_t((Index * 2147483647ULL + 17) % Count);
}

template<class Key>
__global__
void
Generate(
    _Out_ Key *Keys,
    _In_ uint32_t Count,
    _In_ bool Shuffle
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Count) {
        uint32_t Ordinal = Shuffle ? Row(Index, Count) : Index;

        Keys[Index] = Key((Ordinal + 1) * 0x9e3779b97f4a7c15ULL);
    }
}

__global__
void
Verify(
    _In_ const uint32_t *Output,
    _In_opt_ const uint32_t *Rows,
    _In_ uint32_t Count,
    _In_ uint32_t Probes,
    _Out_ uint32_t *Failed
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Probes) {
        uint32_t Value = Output[Index];

        if (Value >= Count ||
            (Rows ? Rows[Value] : Value) != Row(Index, Count)) {
            atomicExch(Failed, 1u);
        }
    }
}

template<class Key>
struct RUN {
    using VIEW = Ph::static_mphf_ref<Key>;

    PH_ONLINE_JIT_CUDA_TABLE *Owner{};
    cudaStream_t Stream{};
    cudaEvent_t Begin{};
    cudaEvent_t End{};
    Key *Keys{};
    uint32_t *Output{};
    const uint32_t *Rows{};
    uint32_t Count{};
    uint32_t Blocks{};
    VIEW View{};

    ~RUN()
    {
        if (Stream) {
            cudaStreamSynchronize(Stream);
            if (Owner) {
                PhOnlineJitReleaseCudaTable(Owner, Stream);
            }
            cudaFree(Keys);
            cudaFree(Output);
            if (Begin) {
                cudaEventDestroy(Begin);
            }
            if (End) {
                cudaEventDestroy(End);
            }
            cudaStreamDestroy(Stream);
        }
    }

    void
    Build(
        _In_ uint32_t Size
        )
    {
        PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
        PH_ONLINE_JIT_CUDA_DEVICE_TABLE Table{};
        int32_t Status;

        Count = Size;
        Blocks = (Count + Threads - 1) / Threads;
        Check(cudaStreamCreateWithFlags(&Stream, cudaStreamNonBlocking));
        Check(cudaEventCreate(&Begin));
        Check(cudaEventCreate(&End));
        Check(cudaMalloc(&Keys, Count * sizeof(*Keys)));
        Check(cudaMalloc(&Output, (Count + 1) * sizeof(*Output)));
        Generate<<<Blocks, Threads, 0, Stream>>>(Keys, Count, false);
        Check(cudaGetLastError());
        Options.SizeOfStruct = sizeof(Options);
        Options.Stream = Stream;
        Options.Flags = PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID;
        if constexpr (sizeof(Key) == 4) {
            Status = PhOnlineJitCreateTableFromDeviceKeys32Ex(
                Keys, Count, &Options, &Owner);
        } else {
            Status = PhOnlineJitCreateTableFromDeviceKeys64Ex(
                Keys, Count, &Options, &Owner);
        }
        REQUIRE(!Status && Owner);
        Table.SizeOfStruct = sizeof(Table);
        REQUIRE(!PhOnlineJitGetCudaDeviceTable(Owner, &Table));
        REQUIRE(VIEW::make(View, Table) && View.Count == Count);
        Rows = Table.SlotToRowId;
        REQUIRE(Rows);
        Generate<<<Blocks, Threads, 0, Stream>>>(Keys, Count, true);
        Check(cudaGetLastError());
        Check(cudaStreamSynchronize(Stream));
    }

    void
    Validate(
        _In_ uint32_t Probes,
        _In_ bool Slots
        )
    {
        uint32_t Failed;

        Check(cudaMemsetAsync(Output + Count, 0, sizeof(Failed), Stream));
        Verify<<<Blocks, Threads, 0, Stream>>>(Output, Slots ? Rows : nullptr,
                                              Count, Probes, Output + Count);
        Check(cudaGetLastError());
        Check(cudaMemcpyAsync(&Failed, Output + Count, sizeof(Failed),
                              cudaMemcpyDeviceToHost, Stream));
        Check(cudaStreamSynchronize(Stream));
        REQUIRE(!Failed);
    }

    bool
    CheckRestore()
    {
        cudaStreamAttrValue Saved{};
        cudaStreamAttrValue After{};
        auto &Window = Saved.accessPolicyWindow;
        size_t Prior;
        size_t Changed;
        size_t Restored;
        cudaError_t Status;

        REQUIRE(Ph::LaunchPilot(View, Keys, Output, Count, nullptr,
                                POLICY::persist_keys) == cudaErrorInvalidValue);
        REQUIRE(Ph::LaunchPilot(View, Keys, Output, Count, Stream,
                                POLICY::persist_keys, Rows, 2) ==
                cudaErrorInvalidValue);
        Status = cudaDeviceGetLimit(&Prior, Cache);
        if (Status == cudaSuccess) {
            Status = cudaDeviceSetLimit(Cache, 4096);
        }
        if (Status == cudaErrorUnsupportedLimit ||
            Status == cudaErrorNotSupported) {
            return false;
        }
        Check(Status);
        Check(cudaDeviceGetLimit(&Changed, Cache));
        Window.base_ptr = Keys;
        Window.num_bytes = 1024;
        Window.hitRatio = 0.5f;
        Window.hitProp = cudaAccessPropertyPersisting;
        Window.missProp = cudaAccessPropertyStreaming;
        Check(cudaStreamSetAttribute(Stream, Attribute, &Saved));
        Check(cudaStreamGetAttribute(Stream, Attribute, &Saved));
        REQUIRE(Window.num_bytes);
        Check(Ph::LaunchPilot(View, Keys, Output, Count - 1, Stream,
                              POLICY::persist_keys));
        Check(cudaStreamGetAttribute(Stream, Attribute, &After));
        Check(cudaDeviceGetLimit(&Restored, Cache));
        REQUIRE(Restored == Changed);
        REQUIRE(After.accessPolicyWindow.base_ptr == Window.base_ptr);
        REQUIRE(After.accessPolicyWindow.num_bytes == Window.num_bytes);
        REQUIRE(After.accessPolicyWindow.hitRatio == Window.hitRatio);
        REQUIRE(After.accessPolicyWindow.hitProp == Window.hitProp);
        REQUIRE(After.accessPolicyWindow.missProp == Window.missProp);
        Saved = {};
        Check(cudaStreamSetAttribute(Stream, Attribute, &Saved));
        Check(cudaDeviceSetLimit(Cache, Prior));
        Check(cudaCtxResetPersistingL2Cache());
        Validate(Count - 1, true);
        return true;
    }

    double
    Measure(
        _In_ POLICY Policy
        )
    {
        float Milliseconds;

        Check(Ph::LaunchPilot(View, Keys, Output, Count, Stream, Policy, Rows));
        Check(cudaMemsetAsync(Output, 0xff, Count * sizeof(*Output), Stream));
        Check(cudaEventRecord(Begin, Stream));
        Check(Ph::LaunchPilot(View, Keys, Output, Count, Stream, Policy, Rows));
        Check(cudaEventRecord(End, Stream));
        Validate(Count, false);
        Check(cudaEventElapsedTime(&Milliseconds, Begin, End));
        REQUIRE(Milliseconds > 0);
        if (Policy == POLICY::persist_keys) {
            Check(cudaCtxResetPersistingL2Cache());
        }
        return double(Count) / (Milliseconds * 1.e6);
    }

    void
    Compare(
        _In_ unsigned Pair,
        _In_ POLICY Policy
        )
    {
        const bool Control = Policy == POLICY::normal;
        const bool Reverse = !Control && (Pair & 1);
        double First = Measure(Reverse ? Policy : POLICY::normal);
        double Second = Measure(Reverse ? POLICY::normal : Policy);
        double A = Reverse ? Second : First;
        double B = Reverse ? First : Second;

        printf("pilot n=%u width=%zu pair=%u mode=%s order=%s "
               "a_gps=%.6f b_gps=%.6f ratio=%.6f\n",
               Count, sizeof(Key), Pair, Control ? "control" : "persist_keys",
               Control ? "AA" : (Reverse ? "BA" : "AB"), A, B, B / A);
    }
};

} // namespace

int
main(
    int Argc,
    char **Argv
    )
try
{
    cudaDeviceProp Info{};
    int Devices = 0;
    int Pools;
    int Index;
    unsigned Pair;
    unsigned Pairs = 1;
    unsigned Size = 262147;
    cudaError_t Status;
    RUN<uint64_t> Test;

    CheckBounds();
    for (Index = 1; Index < Argc; Index += 2) {
        char *End;
        unsigned long Value;

        REQUIRE(Index + 1 < Argc);
        Value = strtoul(Argv[Index + 1], &End, 10);
        REQUIRE(!*End && Value && Value < INT32_MAX);
        if (!strcmp(Argv[Index], "--size")) {
            REQUIRE(Value >= 1024);
            Size = unsigned(Value);
        } else {
            REQUIRE(!strcmp(Argv[Index], "--pairs"));
            Pairs = unsigned(Value);
        }
    }
    Status = cudaGetDeviceCount(&Devices);
    if (Status == cudaErrorNoDevice || Status == cudaErrorInsufficientDriver ||
        (Status == cudaSuccess && !Devices)) {
        return 77;
    }
    Check(Status);
    Check(cudaGetDeviceProperties(&Info, 0));
    Check(cudaDeviceGetAttribute(&Pools, cudaDevAttrMemoryPoolsSupported, 0));
    if (!Pools || !Ph::PilotWindowBudget(Info, SIZE_MAX)) {
        return 77;
    }
    if (Argc == 1) {
        RUN<uint32_t> Narrow;

        Narrow.Build(32771);
        if (!Narrow.CheckRestore()) {
            return 77;
        }
        Narrow.Compare(0, POLICY::persist_keys);
    }
    Test.Build(Size);
    if (!Test.CheckRestore()) {
        return 77;
    }
    for (Pair = 0; Pair < Pairs; Pair++) {
        Test.Compare(Pair, POLICY::normal);
        Test.Compare(Pair, POLICY::persist_keys);
    }
    return 0;
}
catch (const std::exception &Error)
{
    fprintf(stderr, "Pilot persistence failed: %s\n", Error.what());
    return 1;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

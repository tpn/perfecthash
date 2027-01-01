// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "gpu.hpp"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int Block = 256;
constexpr int Limit = 32;
using Clock = std::chrono::steady_clock;

void Check(cudaError_t Status)
{
    if (Status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(Status));
    }
}

// Probe this translation unit's image independently of the analysis kernels.
// A missing specialization in an otherwise runnable build must fail the test.
__global__ void ImageProbe() {}

bool Usable(cudaError_t Status)
{
    if (Status == cudaErrorDevicesUnavailable ||
        Status == cudaErrorDeviceAlreadyInUse ||
        Status == cudaErrorNoKernelImageForDevice ||
        Status == cudaErrorInvalidDeviceFunction) {
        (void)cudaGetLastError();
        return false;
    }
    Check(Status);
    return true;
}

void CheckPh(int32_t Status)
{
    if (Status) {
        throw std::runtime_error("Chm02 subset update failed, status " +
                                 std::to_string(Status));
    }
}

struct Moments {
    double Current, Previous, Product;

    __device__ Moments operator+(const Moments &Other) const
    {
        return {Current + Other.Current, Previous + Other.Previous,
                Product + Other.Product};
    }
};

struct Output {
    double Cosine;
    double Delta[Limit];
    uint32_t Top[Limit];
};

using Reduction = cub::BlockReduce<Moments, Block>;

__global__ void Update(uint32_t Count, const uint32_t *Counts,
                       uint32_t *Previous, double *Mean, uint32_t *Ordinals,
                       double *Delta, Moments *Partial)
{
    __shared__ Reduction::TempStorage Storage;
    const uint32_t Index = blockIdx.x * Block + threadIdx.x;
    Moments Value{};
    if (Index < Count) {
        const double Current = Counts[Index];
        const double Prior = Previous[Index];
        const double Difference = Current - Mean[Index];
        Mean[Index] = __fma_rn(2.0 / 61.0, Difference, Mean[Index]);
        Previous[Index] = Counts[Index];
        Delta[Index] = Difference;
        Ordinals[Index] = Index;
        Value = {Current * Current, Prior * Prior, Current * Prior};
    }
    const auto Total = Reduction(Storage).Sum(Value);
    if (threadIdx.x == 0) {
        Partial[blockIdx.x] = Total;
    }
}

__global__ void Summarize(uint32_t Count, const double *Delta,
                          const uint32_t *Ordinals, const Moments *Partial,
                          uint32_t Blocks, Output *Result)
{
    __shared__ Reduction::TempStorage Storage;
    const uint32_t Lane = threadIdx.x;
    if (Lane < Limit) {
        const bool Positive = Lane < Count && Delta[Lane] > 0;
        Result->Delta[Lane] = Positive ? Delta[Lane] : 0.0;
        Result->Top[Lane] = Positive ? Ordinals[Lane] : UINT32_MAX;
    }
    Moments Value{};
    for (uint32_t Index = Lane; Index < Blocks; Index += Block) {
        Value = Value + Partial[Index];
    }
    const auto Total = Reduction(Storage).Sum(Value);
    if (Lane == 0) {
        const double Norm = sqrt(Total.Current * Total.Previous);
        Result->Cosine = Norm > 0 ? Total.Product / Norm : 0.0;
    }
}

template<class T, bool Pinned = false>
struct Buffer {
    T *Ptr = nullptr;

    explicit Buffer(size_t Count)
    {
        const size_t Bytes = Count * sizeof(T);
        Check(Pinned ? cudaMallocHost(&Ptr, Bytes) : cudaMalloc(&Ptr, Bytes));
    }

    Buffer(const Buffer &) = delete;
    ~Buffer() { Pinned ? cudaFreeHost(Ptr) : cudaFree(Ptr); }
};

struct Stream {
    cudaStream_t Handle;
    Stream() { Check(cudaStreamCreateWithFlags(&Handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(Handle); }
};

struct Event {
    cudaEvent_t Handle;
    Event() { Check(cudaEventCreate(&Handle)); }
    ~Event() { cudaEventDestroy(Handle); }

    double Since(const Event &Start) const
    {
        float Milliseconds;
        Check(cudaEventElapsedTime(&Milliseconds, Start.Handle, Handle));
        return Milliseconds * 1000.0;
    }
};

struct Bank {
    explicit Bank(uint32_t Count) : Input(Count) {}
    Buffer<uint32_t, true> Input;
    Buffer<Output, true> Result{1};
    Event Start, Copied, Analyzed, Ready;
};

// The updater owns a private solver context. The collector swaps in only
// fully verified tables. RawDog permits unchecked indices, so compare the
// full ordinal at the returned slot before counting a recurring spike.
struct Subset {
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    PH_ONLINE_JIT_INDEX32_FN Lookup = nullptr;
    std::vector<uint32_t> Keys;
    double ElapsedUs = 0;

    ~Subset()
    {
        if (Table) {
            PhOnlineJitReleaseTable(Table);
        }
        if (Context) {
            PhOnlineJitClose(Context);
        }
    }

    bool Contains(uint32_t Key) const
    {
        const uint32_t Slot = Lookup(Key);
        return Slot < Keys.size() && Keys[Slot] == Key;
    }

    static std::unique_ptr<Subset> Build(int Device, FrameAnalysis Analysis)
    {
        const auto Start = Clock::now();
        auto Next = std::make_unique<Subset>();
        auto &Keys = Next->Keys;
        for (uint32_t Key : Analysis.Top) {
            if (Key != UINT32_MAX) {
                Keys.push_back(Key);
            }
        }
        std::vector<uint32_t> Probes(Keys.begin(),
                                    Keys.begin() + std::min<size_t>(8, Keys.size()));
        std::sort(Probes.begin(), Probes.end());
        std::sort(Keys.begin(), Keys.end());

        if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
            throw std::runtime_error("OnlineJit ABI mismatch");
        }
        CheckPh(PhOnlineJitOpen(&Next->Context));
        auto *Context = Next->Context;
        CheckPh(PhOnlineJitSetCudaSolveOptions(Context, Device, 1, 128));
        CheckPh(PhOnlineJitSetDeterministicRngSeed(Context, 23, 1));
        PH_ONLINE_JIT_BEST_GRAPH_FLAGS Best{};
        Best.FixedAttempts = 1;
        CheckPh(PhOnlineJitSetBestGraphOptions32(
            Context, PhOnlineJitBestCoverageLowestGpuSectorsForKeysSubset,
            32, &Best, Probes.data(), Probes.size()));
        PH_ONLINE_JIT_CREATE_FLAGS Flags{};
        Flags.CudaSolve = 1;
        Flags.Bipartite = 1;
        Flags.KeysAreSorted = 1;
        CheckPh(PhOnlineJitCreateTable32Ex(
            Context, PhOnlineJitHashMultiplyXorShiftMultiplyRX, Keys.data(),
            Keys.size(), &Flags, &Next->Table));
        CheckPh(PhOnlineJitCompileTable(Context, Next->Table,
                                        PhOnlineJitBackendRawDogJit, 1,
                                        PhOnlineJitMaxIsaAuto));
        CheckPh(PhOnlineJitGetScalarIndex32Function(Next->Table, &Next->Lookup));
        for (uint32_t Key : Keys) {
            if (!Next->Contains(Key)) {
                throw std::runtime_error("invalid Chm02 spike ordinal");
            }
        }
        Next->ElapsedUs = std::chrono::duration<double, std::micro>(
            Clock::now() - Start).count();
        return Next;
    }
};

} // namespace

struct Gpu::State {
    const uint32_t Count, Blocks;
    const bool Chm02;
    int Device;
    Stream Queue;
    Buffer<uint32_t> Input, Previous, Ordinals, Ranked;
    Buffer<double> Mean, Delta, Sorted;
    Buffer<Moments> Partial;
    Buffer<Output> Result{1};
    size_t Bytes = 0;
    std::unique_ptr<Buffer<char>> Scratch;
    std::vector<std::unique_ptr<Bank>> Banks;
    uint64_t Submitted = 0, Collected = 0, NextUpdate = 0;
    std::future<std::unique_ptr<Subset>> Pending;
    std::unique_ptr<Subset> Current;

    State(uint32_t Size, uint32_t Depth, bool Enable)
        : Count(Size), Blocks((Size + Block - 1) / Block), Chm02(Enable),
          Input(Size), Previous(Size), Ordinals(Size), Ranked(Size),
          Mean(Size), Delta(Size), Sorted(Size), Partial(Blocks)
    {
        Check(cudaGetDevice(&Device));
        for (uint32_t Index = 0; Index < Depth; ++Index) {
            Banks.push_back(std::make_unique<Bank>(Count));
        }
        Sort(nullptr);
        Scratch = std::make_unique<Buffer<char>>(Bytes);
        Check(cudaMemsetAsync(Previous.Ptr, 0, sizeof(uint32_t) * Count,
                              Queue.Handle));
        Check(cudaMemsetAsync(Mean.Ptr, 0, sizeof(double) * Count, Queue.Handle));
    }

    ~State()
    {
        // On exceptions a submitted bank may still be in either DMA phase.
        cudaStreamSynchronize(Queue.Handle);
    }

    void Sort(void *Temp)
    {
        // Stable ties retain the ascending ordinal order generated by Update.
        Check(cub::DeviceRadixSort::SortPairsDescending(
            Temp, Bytes, Delta.Ptr, Sorted.Ptr, Ordinals.Ptr, Ranked.Ptr,
            static_cast<int>(Count), 0, 64, Queue.Handle));
    }

    void Publish(FrameAnalysis &Analysis)
    {
        Current = Pending.get();
        Analysis.SubsetUs = Current->ElapsedUs;
        Analysis.SubsetSize = static_cast<uint32_t>(Current->Keys.size());
    }
};

bool Gpu::Available()
{
    int Devices = 0;
    const auto Status = cudaGetDeviceCount(&Devices);
    if (Status == cudaErrorNoDevice ||
#if CUDART_VERSION >= 11010
        Status == cudaErrorStubLibrary ||
#endif
        Status == cudaErrorInitializationError ||
        Status == cudaErrorSystemDriverMismatch ||
        Status == cudaErrorCompatNotSupportedOnDevice ||
        Status == cudaErrorInsufficientDriver) {
        (void)cudaGetLastError();
        return false;
    }
    if (!Usable(Status) || !Devices) {
        return false;
    }

    // Prefer the caller's device. Leave the selected device current for
    // stream creation and for the ordinal passed to the Chm02 worker.
    int Preferred = 0;
    if (!Usable(cudaGetDevice(&Preferred))) {
        Preferred = 0;
    }
    for (int Offset = 0; Offset < Devices; ++Offset) {
        const int Device = (Preferred + Offset) % Devices;
        int Mode = 0;
        if (!Usable(cudaDeviceGetAttribute(&Mode, cudaDevAttrComputeMode,
                                           Device)) ||
            (Mode != cudaComputeModeDefault &&
             Mode != cudaComputeModeExclusiveProcess) ||
            !Usable(cudaSetDevice(Device))) {
            continue;
        }
        cudaFuncAttributes Attributes{};
        if (Usable(cudaFuncGetAttributes(&Attributes, ImageProbe))) {
            return true;
        }
        // This startup probe runs before any tables or streams exist.
        // Release a rejected exclusive device before trying another GPU.
        if (Mode == cudaComputeModeExclusiveProcess) {
            Check(cudaDeviceReset());
        }
    }
    return false;
}

Gpu::Gpu(uint32_t KeyCount, uint32_t Banks, bool Chm02)
{
    if (!KeyCount || KeyCount > INT_MAX || (Banks != 2 && Banks != 4)) {
        throw std::invalid_argument("invalid GPU frame dimensions");
    }
    Data = std::make_unique<State>(KeyCount, Banks, Chm02);
}

Gpu::~Gpu() = default;

void Gpu::Submit(uint64_t Frame, const uint32_t *Counts)
{
    auto &S = *Data;
    if (!Counts || Frame != S.Submitted || Frame - S.Collected >= S.Banks.size()) {
        throw std::logic_error("GPU frame out of order or bank still in use");
    }
    // One ordered stream preserves EMA history across all banks. Each bank
    // keeps its own pinned snapshots alive until its readback event fires.
    auto &B = *S.Banks[Frame % S.Banks.size()];
    const auto Stream = S.Queue.Handle;
    const size_t Bytes = S.Count * sizeof(uint32_t);
    std::memcpy(B.Input.Ptr, Counts, Bytes);
    Check(cudaEventRecord(B.Start.Handle, Stream));
    Check(cudaMemcpyAsync(S.Input.Ptr, B.Input.Ptr, Bytes,
                          cudaMemcpyHostToDevice, Stream));
    Check(cudaEventRecord(B.Copied.Handle, Stream));
    Update<<<S.Blocks, Block, 0, Stream>>>(
        S.Count, S.Input.Ptr, S.Previous.Ptr, S.Mean.Ptr, S.Ordinals.Ptr,
        S.Delta.Ptr, S.Partial.Ptr);
    Check(cudaGetLastError());
    S.Sort(S.Scratch->Ptr);
    Summarize<<<1, Block, 0, Stream>>>(S.Count, S.Sorted.Ptr, S.Ranked.Ptr,
                                       S.Partial.Ptr, S.Blocks, S.Result.Ptr);
    Check(cudaGetLastError());
    Check(cudaEventRecord(B.Analyzed.Handle, Stream));
    Check(cudaMemcpyAsync(B.Result.Ptr, S.Result.Ptr, sizeof(Output),
                          cudaMemcpyDeviceToHost, Stream));
    Check(cudaEventRecord(B.Ready.Handle, Stream));
    ++S.Submitted;
}

FrameAnalysis Gpu::Collect(uint64_t Frame)
{
    auto &S = *Data;
    if (Frame != S.Collected || Frame == S.Submitted) {
        throw std::logic_error("GPU frame collection out of order");
    }
    auto &B = *S.Banks[Frame % S.Banks.size()];
    Check(cudaEventSynchronize(B.Ready.Handle));
    FrameAnalysis Analysis;
    Analysis.CopyUs = B.Copied.Since(B.Start);
    Analysis.AnalyzeUs = B.Analyzed.Since(B.Copied);
    Analysis.Cosine = B.Result.Ptr->Cosine;
    std::copy_n(B.Result.Ptr->Top, Limit, Analysis.Top.begin());
    std::copy_n(B.Result.Ptr->Delta, Limit, Analysis.Delta.begin());
    if (S.Pending.valid() && S.Pending.wait_for(std::chrono::seconds(0)) ==
                             std::future_status::ready) {
        S.Publish(Analysis);
    }
    if (S.Current) {
        for (uint32_t Key : Analysis.Top) {
            if (Key != UINT32_MAX && S.Current->Contains(Key)) {
                ++Analysis.Hits;
            }
        }
    }
    if (S.Chm02 && !S.Pending.valid() && Frame >= S.NextUpdate &&
        Analysis.Top.front() != UINT32_MAX) {
        S.Pending = std::async(std::launch::async, Subset::Build, S.Device,
                               Analysis);
        S.NextUpdate = Frame + 60;
    }
    ++S.Collected;
    return Analysis;
}

FrameAnalysis Gpu::Finish()
{
    auto &S = *Data;
    if (S.Collected != S.Submitted) {
        throw std::logic_error("uncollected GPU frames");
    }
    FrameAnalysis Analysis;
    if (S.Pending.valid()) {
        S.Publish(Analysis);
    }
    return Analysis;
}

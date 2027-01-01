/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    benchmark.cuh

Abstract:

    A single stream and allocation pool for every implementation. Measure
    host time through readiness, then device time per complete probe pass.

--*/

#pragma once

#include "workload.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <functional>
#include <iostream>

namespace join {

inline void Check(cudaError_t Error, const char *Operation)
{
    if (Error != cudaSuccess) {
        throw std::runtime_error(std::string(Operation) + " failed with " +
                                 cudaGetErrorString(Error));
    }
}

#define CHECK_CUDA(Call) ::join::Check((Call), #Call)

struct Session {
    cudaStream_t Stream{};
    cudaEvent_t Begin{}, End{};
    cudaMemPool_t Pool{};
    uint64_t PreviousThreshold{};
    bool ThresholdSet = false;
    cudaDeviceProp Device{};

    Session() = default;
    Session(const Session &) = delete;

    void Open(int Ordinal)
    {
        CHECK_CUDA(cudaGetDeviceProperties(&Device, Ordinal));
        CHECK_CUDA(cudaStreamCreateWithFlags(&Stream, cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreate(&Begin));
        CHECK_CUDA(cudaEventCreate(&End));
        CHECK_CUDA(cudaDeviceGetMemPool(&Pool, Ordinal));
        CHECK_CUDA(cudaMemPoolGetAttribute(Pool, cudaMemPoolAttrReleaseThreshold,
                                            &PreviousThreshold));
        uint64_t Keep = UINT64_MAX;
        CHECK_CUDA(cudaMemPoolSetAttribute(Pool, cudaMemPoolAttrReleaseThreshold, &Keep));
        ThresholdSet = true;
    }

    ~Session()
    {
        if (Stream) {
            cudaStreamSynchronize(Stream);
            cudaStreamDestroy(Stream);
        }
        if (ThresholdSet) {
            cudaMemPoolSetAttribute(Pool, cudaMemPoolAttrReleaseThreshold,
                                    &PreviousThreshold);
        }
        if (Begin) {
            cudaEventDestroy(Begin);
        }
        if (End) {
            cudaEventDestroy(End);
        }
    }
};

template<class T>
struct Buffer {
    T *Data = nullptr;
    cudaStream_t Stream;

    Buffer(cudaStream_t S, size_t Count) : Stream(S)
    {
        if (Count) {
            CHECK_CUDA(cudaMallocAsync(&Data, Count * sizeof(T), S));
        }
    }

    Buffer(const Buffer &) = delete;

    ~Buffer()
    {
        if (Data) {
            cudaFreeAsync(Data, Stream);
        }
    }

    void Upload(const std::vector<T> &Values)
    {
        CHECK_CUDA(cudaMemcpyAsync(Data, Values.data(), Values.size() * sizeof(T),
                                   cudaMemcpyHostToDevice, Stream));
    }
};

// A join emits the original input row in the low half and its payload in
// the high half. The dictionary emits only the row. Both reserve all ones.
template<class Value>
__device__ Value Encode(Row Id, const Row *Payloads)
{
    if constexpr (sizeof(Value) == 8) {
        return Id == Miss ? UINT64_MAX : (uint64_t(Payloads[Id]) << 32) | Id;
    } else {
        return Id;
    }
}

constexpr int Threads = 256;

inline unsigned Blocks(size_t Count)
{
    return unsigned((Count + Threads - 1) / Threads);
}

struct Columns {
    const Key *Build;
    const Row *Payloads;
    const Key *Probes;
    Row Count;
    Row ProbeCount;
};

struct CacheWindow {
    cudaStream_t Stream;
    size_t Prior = 0;
    bool Changed = false;

    static bool Supported(cudaError_t Status)
    {
        if (Status != cudaErrorNotSupported && Status != cudaErrorUnsupportedLimit) {
            Check(Status, "Configure persisting L2 cache");
            return true;
        }
        // Clear the expected optional-feature error before the next launch.
        const auto Last = cudaGetLastError();
        if (Last != Status) {
            CHECK_CUDA(Last);
        }
        return false;
    }

    bool Enable(const cudaDeviceProp &Gpu, const void *Data, size_t Bytes)
    {
        const auto Limit = std::min({size_t(Gpu.accessPolicyMaxWindowSize),
                                     size_t(Gpu.persistingL2CacheMaxSize),
                                     size_t(Gpu.l2CacheSize) * 3 / 4});
        if (Bytes > Limit) {
            return false;
        }
        constexpr auto Cache = cudaLimitPersistingL2CacheSize;
        if (!Supported(cudaDeviceGetLimit(&Prior, Cache)) ||
            !Supported(cudaDeviceSetLimit(Cache, Bytes))) {
            return false;
        }
        Changed = true;
        size_t Actual = 0;
        cudaStreamAttrValue Attr{};
        Attr.accessPolicyWindow.base_ptr = const_cast<void *>(Data);
        Attr.accessPolicyWindow.num_bytes = Bytes;
        Attr.accessPolicyWindow.hitRatio = 1.0f;
        Attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        Attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        if (!Supported(cudaDeviceGetLimit(&Actual, Cache)) || Actual < Bytes ||
            !Supported(cudaStreamSetAttribute(Stream, cudaStreamAttributeAccessPolicyWindow,
                                               &Attr))) {
            // No window was installed. Undo just the device limit.
            CHECK_CUDA(cudaDeviceSetLimit(Cache, Prior));
            Changed = false;
            return false;
        }
        return true;
    }

    void Restore()
    {
        if (Changed) {
            cudaStreamAttrValue Empty{};
            CHECK_CUDA(cudaStreamSetAttribute(Stream, cudaStreamAttributeAccessPolicyWindow,
                                              &Empty));
            CHECK_CUDA(cudaCtxResetPersistingL2Cache());
            CHECK_CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, Prior));
            Changed = false;
        }
    }

    ~CacheWindow()
    {
        if (Changed) {
            cudaStreamAttrValue Empty{};
            cudaStreamSetAttribute(Stream, cudaStreamAttributeAccessPolicyWindow, &Empty);
            cudaCtxResetPersistingL2Cache();
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, Prior);
        }
    }
};

using Clock = std::chrono::steady_clock;

struct Stats {
    std::string Method;
    const char *Storage;
    size_t Bytes;
    size_t Capacity;
    uint64_t Seed = 0;
    size_t TableBytes = 0;
    uint64_t BuildPeak = 0;
};

template<class Value>
struct Benchmark {
    Session &Gpu;
    const Options &Opt;
    const Input &Host;
    const Columns Device;
    Value *Output;
    uint32_t *Pressure;
    size_t PressureBytes;
    cudaStream_t Stream;
    std::vector<Value> Results;
    std::vector<std::function<void()>> Cases;
    bool Priming = true;
    Clock::time_point Start;
    uint64_t CommonBytes{};

    Benchmark(Session &G, const Options &O, const Input &H, Columns D,
              Value *Out, uint32_t *Scratch, size_t Bytes)
        : Gpu(G), Opt(O), Host(H), Device(D), Output(Out), Pressure(Scratch),
          PressureBytes(Bytes), Stream(G.Stream), Results(D.ProbeCount)
    {
    }

    void Add(const char *Method, std::function<void()> Run)
    {
        if (Opt.Method == "all" || Opt.Method == Method) {
            Cases.push_back(std::move(Run));
        }
    }

    uint64_t Usage(cudaMemPoolAttr Attribute)
    {
        uint64_t Bytes = 0;
        CHECK_CUDA(cudaMemPoolGetAttribute(Gpu.Pool, Attribute, &Bytes));
        return Bytes;
    }

    void Run()
    {
        if (Cases.empty()) {
            throw std::invalid_argument("No applicable method for this build and input");
        }
        CHECK_CUDA(cudaStreamSynchronize(Stream));
        CommonBytes = Usage(cudaMemPoolAttrUsedMemCurrent);
        std::mt19937_64 Random(Opt.OrderSeed);
        for (bool Prime : {true, false}) {
            Priming = Prime;
            std::shuffle(Cases.begin(), Cases.end(), Random);
            for (auto &Invoke : Cases) {
                uint64_t Zero = 0;
                CHECK_CUDA(cudaMemPoolSetAttribute(Gpu.Pool, cudaMemPoolAttrUsedMemHigh,
                                                   &Zero));
                // Limit reuse of the previous method's cached inputs.
                SweepCache();
                CHECK_CUDA(cudaStreamSynchronize(Stream));
                Start = Clock::now();
                Invoke();
                CHECK_CUDA(cudaStreamSynchronize(Stream));
                if (Usage(cudaMemPoolAttrUsedMemCurrent) != CommonBytes) {
                    throw std::runtime_error("Unexpected live allocations after teardown");
                }
            }
        }
    }

    void Verify(const std::string &Method, const std::function<void()> &Validate)
    {
        CHECK_CUDA(cudaMemcpyAsync(Results.data(), Output, Results.size() * sizeof(Value),
                                   cudaMemcpyDeviceToHost, Stream));
        CHECK_CUDA(cudaStreamSynchronize(Stream));
        if (Validate) {
            Validate();
            return;
        }
        for (size_t I = 0; I < Results.size(); ++I) {
            // Decode the result independently of the device encoder.
            const auto Id = Host.Oracle[I];
            const auto Word = Results[I];
            bool Correct;
            if (Id == Miss) {
                Correct = Word == Value(-1);
            } else if constexpr (sizeof(Value) == 8) {
                Correct = Row(Word) == Id && Row(Word >> 32) == Host.Payloads[Id];
            } else {
                Correct = Word == Id;
            }
            if (!Correct) {
                throw std::runtime_error(Method + " disagrees at probe " + std::to_string(I));
            }
        }
    }

    template<class Kernel>
    void Measure(const Stats &Info, Kernel Launch,
                 const std::function<void()> &Validate = {})
    {
        CHECK_CUDA(cudaStreamSynchronize(Stream));
        const auto Setup = std::chrono::duration<double, std::milli>(Clock::now() - Start);
        if (Priming) {
            Launch();
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaStreamSynchronize(Stream));
            return;
        }
        const auto Peak = std::max(Info.BuildPeak, Usage(cudaMemPoolAttrUsedMemHigh))
                          - CommonBytes;
        const auto Live = Usage(cudaMemPoolAttrUsedMemCurrent) - CommonBytes;
        // No valid row has the high bit set, except for the all-ones
        // miss. A skipped write must not reuse another method's answer.
        CHECK_CUDA(cudaMemsetAsync(Output, 0xab, Results.size() * sizeof(Value), Stream));
        Launch();
        CHECK_CUDA(cudaGetLastError());
        Verify(Info.Method, Validate);
        for (bool Sweep : {false, true}) {
            std::vector<float> Samples;
            for (unsigned I = 0; I < Opt.Repeats + 5; ++I) {
                if (Sweep) {
                    SweepCache();
                }
                CHECK_CUDA(cudaEventRecord(Gpu.Begin, Stream));
                Launch();
                CHECK_CUDA(cudaEventRecord(Gpu.End, Stream));
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUDA(cudaEventSynchronize(Gpu.End));
                if (I >= 5) {
                    float Ms;
                    CHECK_CUDA(cudaEventElapsedTime(&Ms, Gpu.Begin, Gpu.End));
                    Samples.push_back(Ms);
                }
            }
            Verify(Info.Method, Validate);
            std::cout << (sizeof(Value) == 8 ? "join" : "remap") << ','
                      << Info.Method << ',' << Info.Storage << ','
                      << Device.Count << ',' << Device.ProbeCount << ',' << Host.Hits << ','
                      << Opt.Seed << ',' << Opt.BuildSeed << ',' << Opt.OrderSeed << ','
                      << Host.Signature << ',' << Opt.HashSeed << ','
                      << Info.Seed << ',' << Info.Capacity << ',' << Info.TableBytes << ','
                      << Info.Bytes << ',' << Live << ',' << Peak << ','
                      << (Sweep ? PressureBytes : 0) << ',' << Setup.count();
            for (float Time : Samples) {
                std::cout << ',' << Time;
            }
            std::cout << '\n';
        }
    }

    // The stream policy is available to any contiguous index. Include
    // window setup in build time and undo it before the next method.
    template<class Kernel>
    void Reference(Stats Info, const void *Table, Kernel Launch)
    {
        CacheWindow Window{Stream};
        if ((Opt.Stage == "auto" || Opt.Stage == "persist") &&
            Window.Enable(Gpu.Device, Table, Info.Bytes)) {
            Info.Storage = "persist";
        }
        Measure(Info, Launch);
        Window.Restore();
    }

    void SweepCache();
};

// Write distinct values so that the sweep is not a compressible memset.
// This models intervening traffic. It cannot guarantee full eviction.
__global__ void PressureKernel(uint32_t *Scratch, size_t Count)
{
    const auto I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < Count) {
        Scratch[I] = I * 2654435761u;
    }
}

template<class Value>
void Benchmark<Value>::SweepCache()
{
    const size_t Count = PressureBytes / sizeof(*Pressure);
    PressureKernel<<<Blocks(Count), Threads, 0, Stream>>>(Pressure, Count);
    CHECK_CUDA(cudaGetLastError());
}

} // namespace join

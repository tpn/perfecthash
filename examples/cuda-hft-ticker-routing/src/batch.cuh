// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "pilot.cuh"

namespace hft {

// All routers, including cuco, read the same four strided keys per lane
// and write final IDs directly. No intermediate slots or host find calls.
template<bool IsPilot, Stage Mode, class View>
__global__ void Probe(View Router, const Key *Input, Book *Output,
                      unsigned Count, size_t Shared)
{
    extern __shared__ uint32_t Storage[];
    ph::static_mphf_ref<Key, Mode> Local{};
    if constexpr (IsPilot) {
        if constexpr (Mode == Stage::none) {
            Local = Router.Index;
        } else {
            if (!Router.Index.template load_to_smem<Mode>(Storage, Shared)) {
                return;
            }
            Local = Router.Index.template make_smem_view<Mode>(Storage);
        }
    }
    const auto Stride = gridDim.x * blockDim.x * 4;
    for (unsigned Base = blockIdx.x * blockDim.x * 4 + threadIdx.x;
         Base < Count; Base += Stride) {
        Key Values[4]{};
        Book Ids[4];
#pragma unroll
        for (unsigned I = 0; I < 4; ++I) {
            const auto Pos = Base + I * blockDim.x;
            if (Pos < Count) {
                Values[I] = Input[Pos];
            }
        }
        if constexpr (IsPilot) {
            Router.Tile(Local, Values, Ids);
        } else {
#pragma unroll
            for (unsigned I = 0; I < 4; ++I) {
                if (Base + I * blockDim.x < Count) {
                    Ids[I] = Router(Values[I]);
                }
            }
        }
#pragma unroll
        for (unsigned I = 0; I < 4; ++I) {
            const auto Pos = Base + I * blockDim.x;
            if (Pos < Count) {
                Output[Pos] = Ids[I];
            }
        }
    }
}

__global__ void Sweep(uint32_t *Words, size_t Count)
{
    const auto I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < Count) {
        Words[I] = I * 2654435761u;
    }
}

struct Session {
    cudaDeviceProp Device;
    cudaStream_t Stream{};
    cudaEvent_t Begin{}, End{};
    size_t Prior = 0;
    size_t Limit = 0;
    bool LimitChanged = false;
    bool WindowActive = false;
    size_t PressureCount;
    Buffer<uint32_t> Pressure;

    Session(cudaDeviceProp D, bool Benchmark)
        : Device(D), PressureCount((size_t(std::max(D.l2CacheSize, 1)) + 1) / 2),
          Pressure(Benchmark ? PressureCount : 0)
    {
        CHECK_CUDA(cudaStreamCreate(&Stream));
        CHECK_CUDA(cudaEventCreate(&Begin));
        CHECK_CUDA(cudaEventCreate(&End));
        if (D.persistingL2CacheMaxSize && D.accessPolicyMaxWindowSize &&
            Optional(cudaDeviceGetLimit(&Prior, cudaLimitPersistingL2CacheSize))) {
            Limit = std::min(D.persistingL2CacheMaxSize, D.accessPolicyMaxWindowSize);
        }
    }

    static bool Optional(cudaError_t Status)
    {
        if (Status == cudaErrorNotSupported || Status == cudaErrorUnsupportedLimit) {
            const auto Last = cudaGetLastError();
            if (Last != Status) {
                CHECK_CUDA(Last);
            }
            return false;
        }
        CHECK_CUDA(Status);
        return true;
    }

    size_t Persist(const void *Base, size_t Bytes)
    {
        constexpr auto Cache = cudaLimitPersistingL2CacheSize;
        size_t Size = std::min(Limit, Bytes);
        if (!Size || !Optional(cudaDeviceSetLimit(Cache, Size))) {
            return 0;
        }
        LimitChanged = true;
        size_t Actual;
        if (!Optional(cudaDeviceGetLimit(&Actual, Cache)) || !Actual) {
            return 0;
        }
        cudaStreamAttrValue Attribute{};
        auto &Window = Attribute.accessPolicyWindow;
        Window.base_ptr = const_cast<void *>(Base);
        Window.num_bytes = std::min(Actual, Size);
        Window.hitRatio = 1.0f;
        Window.hitProp = cudaAccessPropertyPersisting;
        Window.missProp = cudaAccessPropertyNormal;
        WindowActive = Optional(cudaStreamSetAttribute(
            Stream, cudaStreamAttributeAccessPolicyWindow, &Attribute));
        return WindowActive ? Window.num_bytes : 0;
    }

    void Restore()
    {
        if (WindowActive) {
            cudaStreamAttrValue Empty{};
            CHECK_CUDA(cudaStreamSetAttribute(Stream, cudaStreamAttributeAccessPolicyWindow,
                                              &Empty));
            CHECK_CUDA(cudaCtxResetPersistingL2Cache());
            WindowActive = false;
        }
        if (LimitChanged) {
            CHECK_CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, Prior));
            LimitChanged = false;
        }
    }

    ~Session()
    {
        cudaEventDestroy(End);
        cudaEventDestroy(Begin);
        cudaStreamDestroy(Stream);
    }
};

struct Method {
    const char *Name;
    const void *Base;
    size_t Bytes;
    size_t Capacity;
    unsigned AssignedBits = 0;
    bool Direct = false;
};

using Clock = std::chrono::steady_clock;

inline double Median(std::vector<double> &Times)
{
    std::sort(Times.begin(), Times.end());
    return (Times[(Times.size() - 1) / 2] + Times[Times.size() / 2]) / 2;
}

struct Batch {
    Session &Gpu;
    const Trace &Input;
    unsigned Count;
    Buffer<Key> Queries;
    Buffer<Book> Output;
    std::vector<Book> Results;
    std::string StageChoice;
    unsigned Repeats;
    std::string Prefix;
    unsigned Skipped8 = 0, Skipped16 = 0;

    Batch(Session &S, const Trace &T, std::string Choice, unsigned Trials,
          std::string Labels, const Pilot &A)
        : Gpu(S), Input(T), Count(unsigned(T.Queries.size())), Queries(Count),
          Output(Count), Results(Count), StageChoice(Choice), Repeats(Trials),
          Prefix(Labels)
    {
        Queries.Upload(T.Queries.data(), Count);
        for (unsigned I = 0; I < Count; ++I) {
            const auto Value = T.Queries[I];
            Require(Value != UINT64_MAX, "reserved cuco sentinel");
            if (T.Expected[I] == Miss) {
                const auto Stored = A.Entries[A.Solve.Slot(Value)].First;
                const auto Diff = Fingerprint(Stored) ^ Fingerprint(Value);
                Skipped8 += (Diff >> 8) != 0;
                Skipped16 += Diff != 0;
            }
        }
    }

    void Verify(const char *Name)
    {
        if (Results != Input.Expected) {
            const auto It = std::mismatch(Results.begin(), Results.end(), Input.Expected.begin());
            throw std::runtime_error(std::string(Name) + " mismatch at probe " +
                                     std::to_string(It.first - Results.begin()));
        }
    }

    void Report(Method M, const char *Storage, size_t Window, size_t Smem,
                size_t Pressure, double Ns = -1, double Wall = 0)
    {
        if (!Repeats) {
            return;
        }
        const std::string Name = M.Name;
        const auto Skipped = Name == "pilot-tag8" ? Skipped8 :
                             Name == "pilot-tag16" ? Skipped16 : 0;
        std::cout << Prefix << ',' << Name << ','
                  << (M.Direct || M.AssignedBits ? "grid-specific-bit-mask" : "full-key")
                  << ',' << (M.AssignedBits == 16 ? "16" : "N/A")
                  << ',' << (M.AssignedBits == 32 ? "32" : "N/A")
                  << ',' << Storage << ',' << M.Bytes << ',' << M.Capacity
                  << ',' << Window << ',' << Smem << ',' << Pressure << ',' << Skipped;
        if (Ns < 0) {
            std::cout << ",N/A,0,N/A,N/A,N/A,N/A\n";
            return;
        }
        std::cout << ",ok," << Repeats << ',' << Ns << ',' << Ns / Count << ',';
        if (Ns == 0) {
            std::cout << "N/A"; // Below timer resolution.
        } else {
            std::cout << 1e3 * Count / Ns;
        }
        std::cout << ',' << Wall << '\n';
    }

    void Cpu(const Pilot &A)
    {
        std::vector<double> Times;
        for (unsigned Trial = 0; Trial <= Repeats; ++Trial) {
            const auto Begin = Clock::now();
            for (unsigned I = 0; I < Count; ++I) {
                Results[I] = A.Host(Input.Queries[I]);
            }
            const auto Elapsed = Clock::now() - Begin;
            Verify("cpu-inline-packed");
            Times.push_back(std::chrono::duration<double, std::nano>(Elapsed).count());
        }
        if (Repeats) {
            Times.erase(Times.begin());
            const double Ns = Median(Times);
            Report({"cpu-inline-packed", nullptr, A.Packed.Bytes, A.Entries.size()},
                   "host", 0, 0, 0, Ns, Ns);
        }
    }

    template<bool IsPilot, Stage Mode, class View>
    void Measure(Method M, View Router, const std::string &Storage)
    {
        const auto Stream = Gpu.Stream;
        const auto &D = Gpu.Device;
        const auto Kernel = Probe<IsPilot, Mode, View>;
        constexpr unsigned Threads = 256;
        unsigned Blocks = (Count + 4 * Threads - 1) / (4 * Threads);
        size_t Smem = 0, Window = 0;
        if constexpr (Mode != Stage::none) {
            Smem = Router.Index.template shared_bytes<Mode>();
            cudaFuncAttributes Attr{};
            CHECK_CUDA(cudaFuncGetAttributes(&Attr, Kernel));
            if (Smem + Attr.sharedSizeBytes > D.sharedMemPerBlockOptin) {
                Report(M, Storage.c_str(), 0, Smem, 0);
                return;
            }
            if (Smem + Attr.sharedSizeBytes > D.sharedMemPerBlock) {
                CHECK_CUDA(cudaFuncSetAttribute(Kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, int(Smem)));
            }
            int Active;
            CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &Active, Kernel, Threads, Smem));
            Blocks = std::min(Blocks, unsigned(Active * D.multiProcessorCount));
            if (!Blocks) {
                Report(M, Storage.c_str(), 0, Smem, 0);
                return;
            }
        } else if (Storage == "persist") {
            if (!(M.Direct && M.Bytes == (128u << 20))) {
                Window = Gpu.Persist(M.Base, M.Bytes);
            }
            if (!Window) {
                Gpu.Restore();
                Report(M, Storage.c_str(), 0, 0, 0);
                return;
            }
        }
        auto Launch = [&] {
            Probe<IsPilot, Mode><<<Blocks, Threads, Smem, Stream>>>(
                Router, Queries.Data, Output.Data, Count, Smem);
            CHECK_CUDA(cudaGetLastError());
        };
        auto Check = [&] {
            CHECK_CUDA(cudaMemcpyAsync(Results.data(), Output.Data, Count * sizeof(Book),
                                       cudaMemcpyDeviceToHost, Stream));
            CHECK_CUDA(cudaStreamSynchronize(Stream));
            Verify(M.Name);
        };
        CHECK_CUDA(cudaMemsetAsync(Output.Data, 0xab, Count * sizeof(Book), Stream));
        Launch();
        Check();
        if (Repeats) {
            for (bool Evict : {false, true}) {
                std::vector<double> Times, Wall;
                for (unsigned Trial = 0; Trial < Repeats + 2; ++Trial) {
                    if (Evict) {
                        Sweep<<<(Gpu.PressureCount + 255) / 256, 256, 0, Stream>>>(
                            Gpu.Pressure.Data, Gpu.PressureCount);
                        CHECK_CUDA(cudaGetLastError());
                        CHECK_CUDA(cudaStreamSynchronize(Stream));
                    }
                    const auto Start = Clock::now();
                    CHECK_CUDA(cudaEventRecord(Gpu.Begin, Stream));
                    Launch();
                    CHECK_CUDA(cudaEventRecord(Gpu.End, Stream));
                    CHECK_CUDA(cudaEventSynchronize(Gpu.End));
                    const auto Elapsed = Clock::now() - Start;
                    if (Trial >= 2) {
                        float Ms;
                        CHECK_CUDA(cudaEventElapsedTime(&Ms, Gpu.Begin, Gpu.End));
                        Times.push_back(Ms * 1e6);
                        Wall.push_back(std::chrono::duration<double, std::nano>(Elapsed).count());
                    }
                }
                Check();
                Report(M, Storage.c_str(), Window, Smem, Evict ? Gpu.PressureCount * 4 : 0,
                       Median(Times), Median(Wall));
            }
        }
        Gpu.Restore();
    }

    template<bool IsPilot = false, class View>
    void Run(Method M, View Router)
    {
        for (const std::string Storage : {"global", "persist", "pilots", "shared"}) {
            if (StageChoice != "all" && StageChoice != Storage) {
                continue;
            }
            if (Storage == "global" || Storage == "persist") {
                Measure<IsPilot, Stage::none>(M, Router, Storage);
            } else if constexpr (IsPilot) {
                if (Storage == "pilots") {
                    Measure<true, Stage::pilots>(M, Router, Storage);
                } else {
                    Measure<true, Stage::table>(M, Router, Storage);
                }
            } else {
                Report(M, Storage.c_str(), 0, 0, 0);
            }
        }
    }
};

} // namespace hft

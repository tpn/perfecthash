// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

// Reduce a sparse epoch stream without materializing an epochs x keys matrix.
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Wide = unsigned long long;

struct Entry {
    uint32_t Key, Count;
};
static_assert(sizeof(Entry) == 8);
using Epoch = std::vector<Entry>;

struct Trace {
    uint32_t Keys, PeriodMs;
    std::vector<Epoch> Rows;
};

Trace Load(const std::string &Directory)
{
    Trace Data{};
    std::ifstream Input(Directory + "/epochs.bin", std::ios::binary);
    Input.exceptions(std::ios::failbit | std::ios::badbit);
    auto Read = [&](auto &Value) {
        Input.read(reinterpret_cast<char *>(&Value), sizeof(Value));
    };
    char Magic[8];
    Read(Magic);
    Read(Data.Keys);
    Read(Data.PeriodMs);
    if (std::memcmp(Magic, "PHEPOCH1", 8) || !Data.Keys || !Data.PeriodMs) {
        throw std::runtime_error("invalid epoch header");
    }
    while (Input.peek() != EOF) {
        uint64_t Elapsed;
        uint32_t Size;
        Read(Elapsed);
        Read(Size);
        if (Size > Data.Keys || Data.Rows.size() == UINT32_MAX) {
            throw std::runtime_error("invalid epoch dimensions");
        }
        Epoch &Row = Data.Rows.emplace_back(Size);
        Wide Count = 0;
        uint32_t Next = 0;
        for (auto &Item : Row) {
            Read(Item);
            Count += Item.Count;
            // Bound the sum of squares and the dot product to 64 bits.
            if (Item.Key < Next || Item.Key >= Data.Keys || !Item.Count ||
                Count > UINT32_MAX) {
                throw std::runtime_error("invalid or oversized histogram");
            }
            Next = Item.Key + 1;
        }
    }
    if (Data.Rows.empty()) {
        throw std::runtime_error("missing epochs");
    }
    return Data;
}

struct History {
    uint32_t Stamp, Count;
};

struct Moments {
    Wide Squared, Dot;
};

struct Result {
    std::vector<Wide> Totals;
    std::vector<Moments> Stats;
    explicit Result(const Trace &Data)
        : Totals(Data.Keys), Stats(Data.Rows.size()) {}
};

double Milliseconds(Clock::time_point Start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - Start).count();
}

double Cpu(const Trace &Data, Result &Out)
{
    std::vector<History> Last(Data.Keys);
    auto Start = Clock::now();
    for (uint32_t T = 0; T < Data.Rows.size(); ++T) {
        for (const auto &Item : Data.Rows[T]) {
            History &Previous = Last[Item.Key];
            Wide Count = Item.Count;
            Out.Totals[Item.Key] += Count;
            Out.Stats[T].Squared += Count * Count;
            if (Previous.Stamp == T) {
                Out.Stats[T].Dot += Count * Previous.Count;
            }
            Previous = {T + 1, Item.Count};
        }
    }
    return Milliseconds(Start);
}

__global__ void Reduce(const Entry *Row, uint32_t Size, uint32_t T,
                       History *Last, Wide *Totals, Moments *Stats)
{
    const uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;
    Wide Squared = 0, Dot = 0;
    if (Index < Size) {
        const auto Item = Row[Index];
        const auto Previous = Last[Item.Key];
        const Wide Count = Item.Count;
        Squared = Count * Count;
        Dot = Previous.Stamp == T ? Count * Previous.Count : 0;
        // Each ordinal occurs once at most. Kernels run in epoch order.
        Totals[Item.Key] += Count;
        Last[Item.Key] = {T + 1, Item.Count};
    }
    for (int Step = 16; Step; Step /= 2) {
        Squared += __shfl_down_sync(0xffffffff, Squared, Step);
        Dot += __shfl_down_sync(0xffffffff, Dot, Step);
    }
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&Stats[T].Squared, Squared);
        atomicAdd(&Stats[T].Dot, Dot);
    }
}

void Check(cudaError_t Status)
{
    if (Status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(Status));
    }
}

struct Slot {
    Entry *Host, *Device;
    cudaStream_t Stream;
    cudaEvent_t Done;
};

double Gpu(const Trace &Data, Result &Out)
{
    Slot Slots[2]{};
    History *Last;
    Wide *Totals;
    Moments *Stats;
    size_t TotalBytes = Data.Keys * sizeof(Wide);
    size_t StatsBytes = Data.Rows.size() * sizeof(Moments);
    Check(cudaMalloc(&Last, Data.Keys * sizeof(History)));
    Check(cudaMalloc(&Totals, TotalBytes));
    Check(cudaMalloc(&Stats, StatsBytes));
    for (auto &Buffer : Slots) {
        Check(cudaMallocHost(&Buffer.Host, Data.Keys * sizeof(Entry)));
        Check(cudaMalloc(&Buffer.Device, Data.Keys * sizeof(Entry)));
        Check(cudaStreamCreate(&Buffer.Stream));
        Check(cudaEventCreateWithFlags(&Buffer.Done, cudaEventDisableTiming));
    }
    Check(cudaMemset(Last, 0, Data.Keys * sizeof(History)));
    Check(cudaMemset(Totals, 0, TotalBytes));
    Check(cudaMemset(Stats, 0, StatsBytes));
    Reduce<<<1, 256>>>(nullptr, 0, 0, Last, Totals, Stats);
    Check(cudaGetLastError());
    Check(cudaDeviceSynchronize());

    auto Start = Clock::now();
    for (uint32_t T = 0; T < Data.Rows.size(); ++T) {
        auto &Buffer = Slots[T % 2];
        const auto &Row = Data.Rows[T];
        const size_t Bytes = Row.size() * sizeof(Entry);
        Check(cudaStreamSynchronize(Buffer.Stream));
        if (Bytes) {
            std::memcpy(Buffer.Host, Row.data(), Bytes);
            Check(cudaMemcpyAsync(Buffer.Device, Buffer.Host, Bytes,
                                  cudaMemcpyHostToDevice, Buffer.Stream));
        }
        // Allow the copy to overlap the prior reduction. Chain even empty
        // epochs so the following reduction cannot race an earlier writer.
        if (T) {
            Check(cudaStreamWaitEvent(Buffer.Stream, Slots[(T - 1) % 2].Done));
        }
        if (Bytes) {
            const unsigned Blocks = (Row.size() + 255) / 256;
            Reduce<<<Blocks, 256, 0, Buffer.Stream>>>(
                Buffer.Device, uint32_t(Row.size()), T, Last, Totals, Stats);
            Check(cudaGetLastError());
        }
        Check(cudaEventRecord(Buffer.Done, Buffer.Stream));
    }
    Check(cudaDeviceSynchronize());
    Check(cudaMemcpy(Out.Totals.data(), Totals, TotalBytes, cudaMemcpyDeviceToHost));
    Check(cudaMemcpy(Out.Stats.data(), Stats, StatsBytes, cudaMemcpyDeviceToHost));
    double Time = Milliseconds(Start);

    for (auto &Buffer : Slots) {
        Check(cudaEventDestroy(Buffer.Done));
        Check(cudaStreamDestroy(Buffer.Stream));
        Check(cudaFree(Buffer.Device));
        Check(cudaFreeHost(Buffer.Host));
    }
    Check(cudaFree(Stats));
    Check(cudaFree(Totals));
    Check(cudaFree(Last));
    return Time;
}

} // namespace

int main(int Argc, char **Argv) try
{
    if (Argc != 2) {
        throw std::runtime_error("usage: phase_reduce DIR");
    }
    const Trace Data = Load(Argv[1]);
    Result Reference(Data), Device(Data);
    double CpuMs = Cpu(Data, Reference);
    double GpuMs = Gpu(Data, Device);
    if (Reference.Totals != Device.Totals) {
        throw std::runtime_error("per-key totals differ");
    }
    Wide Calls = 0, Previous = 0;
    uint32_t Pairs = 0;
    double Cosine = 0;
    for (auto Count : Device.Totals) {
        Calls += Count;
    }
    for (size_t T = 0; T < Data.Rows.size(); ++T) {
        const auto Stats = Device.Stats[T];
        const auto Expected = Reference.Stats[T];
        if (Stats.Dot != Expected.Dot || Stats.Squared != Expected.Squared) {
            throw std::runtime_error("epoch reductions differ");
        }
        if (Stats.Squared && Previous) {
            Cosine += Stats.Dot / std::sqrt(double(Stats.Squared) * Previous);
            ++Pairs;
        }
        Previous = Stats.Squared;
    }
    std::cout << "keys,period_ms,epochs,calls,cpu_ms,gpu_ms,"
                 "nonempty_pairs,mean_adjacent_cosine\n"
              << Data.Keys << ',' << Data.PeriodMs << ',' << Data.Rows.size()
              << ',' << Calls << ',' << CpuMs << ',' << GpuMs << ',' << Pairs
              << ',';
    if (Pairs) {
        std::cout << Cosine / Pairs;
    }
    std::cout << '\n';
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

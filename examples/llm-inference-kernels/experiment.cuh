/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

    Common storage, setup and timing for the three CUDA examples.

--*/

#pragma once

#include "layouts.cuh"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef LLM_WITH_CUCO
#include <cuco/static_map.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#endif

namespace llm {

constexpr Row Threads = 256;
inline Row Blocks(Row N) { return (N + Threads - 1) / Threads; }

inline void Check(cudaError_t Status)
{
    if (Status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(Status));
    }
}

inline void Require(bool Ok, const char *Message)
{
    if (!Ok) {
        throw std::runtime_error(Message);
    }
}

template<class T>
struct Buffer {
    T *Data;
    size_t Size;

    explicit Buffer(size_t N) : Size(N)
    {
        Check(cudaMalloc(&Data, N * sizeof(T)));
    }

    explicit Buffer(const std::vector<T> &Input) : Buffer(Input.size())
    {
        Check(cudaMemcpy(Data, Input.data(), Size * sizeof(T),
                         cudaMemcpyHostToDevice));
    }

    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { cudaFree(Data); }

    // 0x7f7f7f7f is outside both the row range and its complement.
    // As a float it exceeds every generated logit. Repeating 0x7f
    // cannot form a draft since tokens 0 and 2 differ, except at
    // the two endpoints where we deliberately store zero and all ones.
    void Poison()
    {
        Check(cudaMemset(Data, 0x7f, Size * sizeof(T)));
    }

    std::vector<T> Read() const
    {
        std::vector<T> Output(Size);
        Check(cudaMemcpy(Output.data(), Data, Size * sizeof(T),
                         cudaMemcpyDeviceToHost));
        return Output;
    }
};

struct Event {
    cudaEvent_t Handle;

    Event() { Check(cudaEventCreate(&Handle)); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    ~Event() { cudaEventDestroy(Handle); }
};

template<class Launch>
int64_t Time(Launch Run, int Repeats)
{
    Event A, B;
    Run();
    Check(cudaGetLastError());
    Check(cudaDeviceSynchronize());
    Check(cudaEventRecord(A.Handle));
    for (int I = 0; I < Repeats; ++I) {
        Run();
    }
    Check(cudaGetLastError());
    Check(cudaEventRecord(B.Handle));
    Check(cudaEventSynchronize(B.Handle));
    float Ms;
    Check(cudaEventElapsedTime(&Ms, A.Handle, B.Handle));
    return int64_t(double(Ms) * 1e6 / Repeats + 0.5);
}

using Clock = std::chrono::steady_clock;

inline Clock::time_point BeginBuild()
{
    // Drain asynchronous cleanup from the previous method.
    Check(cudaDeviceSynchronize());
    return Clock::now();
}

struct Method {
    std::string Name;
    int64_t Build;
    size_t Bytes;
};

inline Method Ready(std::string Name, Clock::time_point Start, size_t Bytes)
{
    Check(cudaGetLastError());
    Check(cudaDeviceSynchronize());
    const auto Elapsed = Clock::now() - Start;
    return {Name, std::chrono::duration_cast<std::chrono::nanoseconds>(
                      Elapsed).count(), Bytes};
}

inline void Report(const char *Op, Row N, Row Q, Row HitPct, const char *Place,
                   const char *Format, Row Dim, const Method &M, size_t Payload,
                   int64_t Pass, Row Misses, Row False, size_t Reads)
{
    std::cout << Op << ',' << N << ',' << Q << ',' << HitPct << ','
              << Place << ',' << Format << ',' << Dim << ',' << M.Name
              << ',' << M.Build << ',' << Pass << ',' << M.Bytes << ','
              << Payload << ',' << M.Bytes + Payload << ',' << Misses << ','
              << False << ',' << Reads << std::endl;
    Require(bool(std::cout), "CSV row write failed");
}

struct Pilot {
    PH_ONLINE_JIT_CUDA_TABLE *Owner = nullptr;
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Table{};
    Index Slots{};

    Pilot() = default;
    Pilot(const Pilot &) = delete;
    Pilot &operator=(const Pilot &) = delete;

    void Build(const Buffer<Key> &Keys, bool Ordered)
    {
        PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
        Options.SizeOfStruct = sizeof(Options);
        Options.Flags = PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID;
        if (Ordered) {
            Options.Flags |= PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS;
        }
        const int Status = PhOnlineJitCreateTableFromDeviceKeys64Ex(
            Keys.Data, Keys.Size, &Options, &Owner);
        if (Status) {
            throw std::runtime_error("Pilot build " + std::to_string(Status));
        }
        Table.SizeOfStruct = sizeof(Table);
        Require(!PhOnlineJitGetCudaDeviceTable(Owner, &Table) &&
                Index::make(Slots, Table) && Table.SlotToRowId, "invalid table");
    }

    size_t Bytes() const
    {
        return Table.Descriptor.TableDataSizeInBytes + Slots.Count *
               (sizeof(Row) + (Table.OrderedKeys ? sizeof(Key) : 0));
    }

    void Release()
    {
        const int Status = PhOnlineJitReleaseCudaTable(Owner, nullptr);
        if (!Status || Status == PH_ONLINE_JIT_CUDA_E_RELEASE) {
            Owner = nullptr;
        }
        Require(!Status, "Pilot release failed");
    }

    ~Pilot()
    {
        if (Owner) {
            PhOnlineJitReleaseCudaTable(Owner, nullptr);
        }
    }
};

#ifdef LLM_WITH_CUCO
struct PairAt {
    const Key *Keys;
    __device__ cuco::pair<Key, Row> operator()(Row I) const
    {
        return {Keys[I], I};
    }
};

template<class Ref>
struct MapFind {
    Ref Map;
    __device__ Row operator()(Key K) const
    {
        const auto It = Map.find(K);
        return It == Map.end() ? Miss : It->second;
    }
};
#endif

// Start with distinct keys already on device. Both maps return the same
// input ordinal, so all the payloads can stay in their original order.
template<class Test>
void ExactMethods(const Buffer<Key> &Keys, Test Run)
{
    {
        const auto Start = BeginBuild();
        Pilot P;
        P.Build(Keys, true);
        View V{};
        Require(View::make(V, P.Table), "invalid ordered keys");
        Run(Exact{V, P.Table.SlotToRowId}, Ready("exact", Start, P.Bytes()));
        P.Release();
    }
#ifdef LLM_WITH_CUCO
    using Pair = cuco::pair<Key, Row>;
    using Hash = cuco::default_hash_function<Key>;
    const auto Start = BeginBuild();
    auto Map = cuco::static_map{
        Keys.Size, 0.5, cuco::empty_key{UINT64_MAX}, cuco::empty_value{Miss},
        cuda::std::equal_to<Key>{}, cuco::linear_probing<1, Hash>{Hash{0}},
        cuco::cuda_thread_scope<cuda::thread_scope_device>{}, cuco::storage<1>{},
        cuco::cuda_allocator<Pair>{}, cuda::stream_ref{cudaStream_t{}}};
    const auto First = thrust::make_transform_iterator(
        thrust::make_counting_iterator(Row(0)), PairAt{Keys.Data});
    Map.insert_async(First, First + Keys.Size);
    const auto Ref = Map.ref(cuco::find);
    Run(MapFind<decltype(Map.ref(cuco::find))>{Ref},
        Ready("map", Start, Map.capacity() * sizeof(Pair)));
#endif
}

template<class Tag, class Test>
void Tags(const Buffer<Key> &Keys, Test Run)
{
    const auto Start = BeginBuild();
    Pilot P;
    P.Build(Keys, false);
    Buffer<Tag> Codes(Keys.Size);
    MakeTags<<<Blocks(P.Slots.Count), Threads>>>(P.Slots, Keys.Data, Codes.Data);
    Run(Approximate<Tag>{P.Slots, Codes.Data, P.Table.SlotToRowId},
        Ready("tag" + std::to_string(sizeof(Tag) * 8), Start,
              P.Bytes() + Keys.Size * sizeof(Tag)));
    P.Release();
}

} // namespace llm

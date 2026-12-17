// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "benchmark.hpp"
#include "device.cuh"
#include <cuco/static_map.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

using namespace persistent;

struct InputPair {
    const Key *Keys;

    __device__ cuco::pair<Key, Row> operator()(Row Id) const
    {
        return {Keys[Id], Id};
    }
};

template<class Ref>
struct CucoIndex {
    Ref Map;

    __device__ Row Find(Key Input) const
    {
        const auto It = Map.find(Input);
        return It == Map.end() ? Miss : It->second;
    }
};

static size_t BuildCount(const Mapping &File)
{
    const size_t Count = File.Size / sizeof(Key);
    Require(Count && Count <= UINT32_MAX && File.Size % sizeof(Key) == 0,
            "Invalid build size");
    return Count;
}

int main(int Argc, char **Argv)
try {
    Require(Argc == 5, "bench-gpu dma|cuco5 index.ph|keys.u64 probes.u64 oracle.u32");
    Trial T(Argv);
    // cuco reserves the maximum key. Exclude input checks from timing.
    if (T.Method != "dma") {
        const Mapping File(Argv[2]);
        const size_t Count = BuildCount(File);
        for (size_t I = 0; I < Count; ++I) {
            Require(Read<Key>(File.Data + I * sizeof(Key)) != UINT64_MAX,
                    "Reserved key");
        }
        Require(std::find(T.Probes.begin(), T.Probes.end(), UINT64_MAX) ==
                T.Probes.end(), "Reserved key");
    }
    Stream Queue;
    const auto S = Queue.Handle;
    Buffer<Key> Probes(T.Probes.size());
    Buffer<Row> Output(T.Output.size());
    Check(cudaMemcpyAsync(Probes.Data, T.Probes.data(),
                          T.Probes.size() * sizeof(Key), cudaMemcpyHostToDevice, S));
    Check(cudaStreamSynchronize(S));
    auto Measure = [&](auto Start, auto Index, size_t N, size_t Bytes) {
        Check(cudaStreamSynchronize(S));
        T.Measure(Start, Clock::now(), N, Bytes, [&] {
            Launch(Index, Probes.Data, Output.Data, T.Probes.size(), S);
            Check(cudaStreamSynchronize(S));
        }, [&] {
            Check(cudaMemcpyAsync(T.Output.data(), Output.Data,
                                  T.Output.size() * sizeof(Row),
                                  cudaMemcpyDeviceToHost, S));
            Check(cudaStreamSynchronize(S));
        });
    };
    auto Execute = [&] {
        if (T.Method == "dma") {
            const auto Start = Clock::now();
            const Mapping File(Argv[2]);
            const View Host(File.Data, File.Size);
            Buffer<uint8_t> Image(File.Size);
            Check(cudaMemcpyAsync(Image.Data, File.Data, File.Size,
                                  cudaMemcpyHostToDevice, S));
            Measure(Start, DeviceIndex(Host, Image.Data), Host.H.Count, File.Size);
        } else {
            Require(T.Method.size() == 5 && T.Method.substr(0, 4) == "cuco" &&
                    T.Method[4] >= '4' && T.Method[4] <= '9', "Unknown method");
            const double LoadFactor = (T.Method[4] - '0') / 10.0;
            using Pair = cuco::pair<Key, Row>;
            using Hash = cuco::default_hash_function<Key>;
            const auto Start = Clock::now();
            const Mapping File(Argv[2]);
            const size_t Count = BuildCount(File);
            Buffer<Key> Keys(Count);
            Check(cudaMemcpyAsync(Keys.Data, File.Data, File.Size,
                                  cudaMemcpyHostToDevice, S));
            auto Map = cuco::static_map{
                Count, LoadFactor, cuco::empty_key{Key(-1)}, cuco::empty_value{Miss},
                cuda::std::equal_to<Key>{}, cuco::linear_probing<1, Hash>{Hash{42}},
                cuco::cuda_thread_scope<cuda::thread_scope_device>{}, cuco::storage<1>{},
                cuco::cuda_allocator<Pair>{}, cuda::stream_ref{S}};
            const auto Begin = thrust::make_transform_iterator(
                thrust::make_counting_iterator(Row(0)), InputPair{Keys.Data});
            Map.insert_async(Begin, Begin + Count, S);
            if (T.Warmup) {
                Require(Map.size(cuda::stream_ref{S}) == Count, "Duplicate key");
            }
            auto Ref = Map.ref(cuco::find);
            Measure(Start, CucoIndex<decltype(Ref)>{Ref}, Count,
                    Map.capacity() * sizeof(Pair));
        }
    };
    Execute();
    T.Warmup = false;
    Execute();
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

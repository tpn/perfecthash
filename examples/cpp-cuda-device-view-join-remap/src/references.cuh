/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    references.cuh

Abstract:

    Optional cuCollections references for a primitive map and the
    hash-plus-row representation used by distinct joins.

--*/

#pragma once

#include "benchmark.cuh"
#include <cuco/static_map.cuh>
#include <cuco/static_set.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace join {

using Hash = cuco::default_hash_function<Key>;

template<class Value>
struct MapInput {
    Columns D;

    __device__ cuco::pair<Key, Value> operator()(Row Id) const
    {
        return {D.Build[Id], Encode<Value>(Id, D.Payloads)};
    }
};

template<class Value, class Ref>
__global__ void ProbeMap(Ref Map, Columns D, Value *Out)
{
    const Row Base = blockIdx.x * blockDim.x * 2 + threadIdx.x;
#pragma unroll
    for (unsigned J = 0; J < 2; ++J) {
        const Row I = Base + J * blockDim.x;
        if (I < D.ProbeCount) {
            const auto It = Map.find(D.Probes[I]);
            Out[I] = It == Map.end() ? Value(-1) : It->second;
        }
    }
}

template<class Value>
void RunMap(Benchmark<Value> &B, unsigned Load)
{
    using Pair = cuco::pair<Key, Value>;
    const Row Seed = B.Opt.HashSeed;
    auto Map = cuco::static_map{
        size_t(B.Device.Count), Load / 10.0, cuco::empty_key{Key(-1)},
        cuco::empty_value{Value(-1)}, cuda::std::equal_to<Key>{},
        cuco::linear_probing<1, Hash>{Hash{Seed}},
        cuco::cuda_thread_scope<cuda::thread_scope_device>{}, cuco::storage<1>{},
        cuco::cuda_allocator<Pair>{}, cuda::stream_ref{B.Stream}};
    const auto First = thrust::make_transform_iterator(
        thrust::make_counting_iterator(Row(0)), MapInput<Value>{B.Device});
    Map.insert_async(First, First + B.Device.Count, B.Stream);
    const auto Ref = Map.ref(cuco::find);
    const size_t Capacity = Map.capacity();
    B.Reference({"map" + std::to_string(Load), "global",
               Capacity * sizeof(Pair), Capacity, Seed}, Map.data(), [&] {
        ProbeMap<<<Blocks((B.Device.ProbeCount + 1) / 2), Threads, 0, B.Stream>>>(
            Ref, B.Device, B.Output);
    });
}

// The dimension is distinct. Store a fingerprint and a build row in eight
// bytes. A fingerprint match alone never establishes key equality.
using HashRow = cuco::pair<Row, Row>;

struct SetInput {
    const Key *Keys;
    Hash Hasher;

    __device__ HashRow operator()(Row Id) const
    {
        return {Hasher(Keys[Id]), Id};
    }
};

struct Fingerprint {
    __device__ Row operator()(HashRow Item) const { return Item.first; }
};

struct Distinct {
    __device__ bool operator()(HashRow, HashRow) const { return false; }
};

struct SameKey {
    Columns D;

    __device__ bool operator()(HashRow Probe, HashRow Slot) const
    {
        return Slot.second != Miss && Probe.first == Slot.first &&
               D.Probes[Probe.second] == D.Build[Slot.second];
    }
};

template<class Value, class Ref>
__global__ void ProbeSet(Ref Set, SetInput Queries, Columns D, Value *Out)
{
    const Row Base = blockIdx.x * blockDim.x * 2 + threadIdx.x;
#pragma unroll
    for (unsigned J = 0; J < 2; ++J) {
        const Row I = Base + J * blockDim.x;
        if (I < D.ProbeCount) {
            const auto It = Set.find(Queries(I));
            const Row Id = It == Set.end() ? Miss : It->second;
            Out[I] = Encode<Value>(Id, D.Payloads);
        }
    }
}

template<class Value>
void RunSet(Benchmark<Value> &B)
{
    const Row Seed = B.Opt.HashSeed;
    auto Set = cuco::static_set{
        size_t(B.Device.Count), 0.5, cuco::empty_key{HashRow{Miss, Miss}},
        Distinct{}, cuco::linear_probing<1, Fingerprint>{},
        cuco::cuda_thread_scope<cuda::thread_scope_device>{}, cuco::storage<1>{},
        cuco::cuda_allocator<HashRow>{}, cuda::stream_ref{B.Stream}};
    const auto First = thrust::make_transform_iterator(
        thrust::make_counting_iterator(Row(0)), SetInput{B.Device.Build, Hash{Seed}});
    Set.insert_async(First, First + B.Device.Count, B.Stream);
    const auto Ref = Set.ref(cuco::find).rebind_key_eq(SameKey{B.Device});
    const size_t Capacity = Set.capacity();
    B.Reference({"set5", "global", Capacity * sizeof(HashRow), Capacity, Seed}, Set.data(), [&] {
        ProbeSet<<<Blocks((B.Device.ProbeCount + 1) / 2), Threads, 0, B.Stream>>>(
            Ref, SetInput{B.Device.Probes, Hash{Seed}}, B.Device, B.Output);
    });
}

} // namespace join

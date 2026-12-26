// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "batch.cuh"
#include <cuco/static_map.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace hft {

struct MapInput {
    const Key *Build;

    __device__ cuco::pair<Key, Book> operator()(Book Id) const
    {
        return {Build[Id], Id};
    }
};

template<class Ref>
struct MapView {
    Ref Map;

    __device__ Book operator()(Key Value) const
    {
        const auto It = Map.find(Value);
        return It == Map.end() ? Miss : It->second;
    }
};

inline void CompareMaps(Batch &B, const Keys &Build)
{
    using Pair = cuco::pair<Key, Book>;
    using Hash = cuco::default_hash_function<Key>;
    const auto Stream = B.Gpu.Stream;
    Buffer<Key> Input(Build.size());
    Input.Upload(Build.data(), Build.size());
    for (unsigned Load : {5, 8}) {
        auto Map = cuco::static_map{
            Build.size(), Load / 10.0, cuco::empty_key{UINT64_MAX},
            cuco::empty_value{Miss}, cuda::std::equal_to<Key>{},
            cuco::linear_probing<1, Hash>{Hash{123}},
            cuco::cuda_thread_scope<cuda::thread_scope_device>{}, cuco::storage<1>{},
            cuco::cuda_allocator<Pair>{}, cuda::stream_ref{Stream}};
        const auto First = thrust::make_transform_iterator(
            thrust::make_counting_iterator(Book(0)), MapInput{Input.Data});
        Map.insert_async(First, First + Build.size(), Stream);
        auto Ref = Map.ref(cuco::find);
        B.Run({Load == 5 ? "cuco-map5" : "cuco-map8", Map.data(),
               Map.capacity() * sizeof(Pair), Map.capacity()}, MapView<decltype(Ref)>{Ref});
        CHECK_CUDA(cudaStreamSynchronize(Stream));
    }
}

} // namespace hft

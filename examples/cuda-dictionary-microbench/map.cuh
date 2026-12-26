// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "lookup.cuh"
#include <cuco/static_map.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace bench {

struct Input {
    const Key* keys;
    __device__ cuco::pair<Key, Book> operator()(Book i) const {
        return {keys[i], i};
    }
};

template<class Ref>
__global__ void probe_map(Ref map, const Key* probes, Book n, Book* out) {
    const Book i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const auto it = map.find(probes[i]);
        out[i] = it == map.end() ? miss : it->second;
    }
}

inline void run_map(Workload& work, unsigned load) {
    const std::string name = load == 5 ? "map50" : "map80";
    if (!work.want(name, "probes") || work.opt.items > 1) {
        return;
    }
    using Pair = cuco::pair<Key, Book>;
    using Hash = cuco::default_hash_function<Key>;
    work.reset();
    const auto stream = work.stream;
    Buffer<Key> keys(work.f.keys, stream);
    auto map = cuco::static_map{
        work.f.keys.size(), load / 10.0, cuco::empty_key{UINT64_MAX},
        cuco::empty_value{miss}, cuda::std::equal_to<Key>{},
        cuco::linear_probing<1, Hash>{Hash{42}},
        cuco::cuda_thread_scope<cuda::thread_scope_device>{}, cuco::storage<1>{},
        cuco::cuda_allocator<Pair>{}, cuda::stream_ref{stream}};
    const auto first = thrust::make_transform_iterator(
        thrust::make_counting_iterator(Book{0}), Input{keys.data()});
    map.insert_async(first, first + work.opt.n, stream);
    const auto ref = map.ref(cuco::find);
    const Book count = Book(work.f.probes.size());
    CUDA_CHECK(cudaMemsetAsync(work.results.data(), 0xaa, count * sizeof(Book), stream));
    const double ms = measure(work.opt.repeats, [&] {
        probe_map<<<(count + threads - 1) / threads, threads, 0, stream>>>(
            ref, work.probes.data(), count, work.results.data());
    }, stream);
    work.reset();
    report(name, 1, count, ms, 0, map.capacity() * sizeof(Pair),
           verify(work.results.read(), work.f));
}

} // namespace bench

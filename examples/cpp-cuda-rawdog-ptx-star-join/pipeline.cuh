/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    pipeline.cuh

Abstract:

    Unfused star join. Each pass materializes the matched row and running
    payload at the original fact position. A fourth kernel aggregates them.

--*/

#pragma once

#include <climits>

#ifdef STAR_WITH_CUCO
#include <cuco/static_map.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

struct Maps {
    using Map = cuco::static_map<unsigned, unsigned, cuco::extent<size_t>,
        cuda::thread_scope_device, cuda::std::equal_to<unsigned>,
        cuco::linear_probing<1, cuco::default_hash_function<unsigned>>>;
    Map maps[3];
    const uint2* payloads[3];

    struct Entry {
        const unsigned* keys;

        __device__ cuco::pair<unsigned, unsigned> operator()(unsigned row) const
        {
            return {keys[row], row};
        }
    };

    static Map build(unsigned size, const unsigned* keys)
    {
        Map map(size, 0.5, cuco::empty_key{UINT_MAX},
                cuco::empty_value{UINT_MAX});
        auto first = thrust::make_transform_iterator(
            thrust::make_counting_iterator(0u), Entry{keys});
        map.insert_async(first, first + size);
        return map;
    }

    Maps(unsigned size, const unsigned* const* keys, const uint2* const* payload)
        : maps{build(size, keys[0]), build(size, keys[1]), build(size, keys[2])},
          payloads{payload[0], payload[1], payload[2]} {}
};

template<class Ref>
struct MapView {
    Ref map;

    __device__ unsigned find(unsigned key) const
    {
        const auto it = map.find(key);
        return it == map.end() ? UINT_MAX : it->second;
    }
};
#endif

template<class Lookup>
__device__ void probe(Query q, unsigned dim, Lookup view, const uint2* payload,
                      uint2* rows)
{
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < q.count;
         i += blockDim.x * gridDim.x) {
        const uint2 prev = dim ? rows[i] : uint2{0, 0};
        if (prev.x == UINT_MAX) {
            continue;
        }
        const unsigned slot = view.find(q.keys[dim][i]);
        uint2 next{UINT_MAX, 0};
        if (slot != UINT_MAX) {
            const uint2 value = __ldg(payload + slot);
            if (dim || value.x < q.threshold) {
                next = {slot, prev.y + value.y};
            }
        }
        rows[i] = next;
    }
}

template<class Lookup>
__global__ void joinGlobal(Query q, unsigned dim, Lookup view,
                           const uint2* payload, uint2* rows)
{
    probe(q, dim, view, payload, rows);
}

__global__ void joinShared(Query q, unsigned dim, Dimension d, uint2* rows)
{
    extern __shared__ unsigned staged[];
    d.view.load_to_smem(staged, d.view.shared_bytes());
    probe(q, dim, d.view.make_smem_view(staged), d.payload, rows);
}

__device__ ulonglong2 warpSum(ulonglong2 v)
{
    for (int offset = 16; offset; offset /= 2) {
        v.x += __shfl_down_sync(0xffffffff, v.x, offset);
        v.y += __shfl_down_sync(0xffffffff, v.y, offset);
    }
    return v;
}

__device__ void reduceRows(Query q, const uint2* rows)
{
    __shared__ ulonglong2 partial[threads / 32];
    ulonglong2 total{};
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < q.count;
         i += blockDim.x * gridDim.x) {
        const uint2 row = rows[i];
        total.x += row.x != UINT_MAX;
        total.y += row.y;
    }
    total = warpSum(total);
    if (threadIdx.x % 32 == 0) {
        partial[threadIdx.x / 32] = total;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        total = warpSum(threadIdx.x < threads / 32 ? partial[threadIdx.x]
                                                   : ulonglong2{});
        if (threadIdx.x == 0) {
            atomicAdd(q.result, total.x);
            atomicAdd(q.result + 1, total.y);
        }
    }
}

__global__ void aggregate(Query q, const uint2* rows)
{
    reduceRows(q, rows);
}

#include "packed.cuh"

struct Pipeline {
    Buffer<uint2> rows;
    explicit Pipeline(unsigned count) : rows(count) {}

    void run(Query q, const Dimension* dims, bool stage)
    {
        for (unsigned i = 0; i < 3; ++i) {
            const auto& d = dims[i];
            if (stage) {
                joinShared<<<blocks, threads, d.view.shared_bytes()>>>(
                    q, i, d, rows.data);
            } else {
                joinGlobal<<<blocks, threads>>>(
                    q, i, d.view, d.payload, rows.data);
            }
            check(cudaGetLastError());
        }
        aggregate<<<blocks, threads>>>(q, rows.data);
        check(cudaGetLastError());
    }

#ifdef STAR_WITH_CUCO
    void run(Query q, Maps& dims)
    {
        for (unsigned i = 0; i < 3; ++i) {
            auto ref = dims.maps[i].ref(cuco::find);
            joinGlobal<<<blocks, threads>>>(q, i, MapView<decltype(ref)>{ref},
                                            dims.payloads[i], rows.data);
            check(cudaGetLastError());
        }
        aggregate<<<blocks, threads>>>(q, rows.data);
        check(cudaGetLastError());
    }
#endif
};

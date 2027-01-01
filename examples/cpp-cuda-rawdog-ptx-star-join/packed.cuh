/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    packed.cuh

Abstract:

    Materialize only the first join's survivors. Each pair carries the
    original fact index and running amount through the remaining passes.

--*/

#pragma once

#if defined(__NVCC__) && !defined(__clang__) && CUDART_VERSION >= 12000
#define STAR_PDL
#endif

__device__ void waitForRows()
{
#if defined(STAR_PDL) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

__device__ void allowStaging()
{
#if defined(STAR_PDL) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

constexpr unsigned items = 4;
constexpr unsigned tileSize = threads * items;

template<class Lookup>
__device__ void gather(Lookup view, const uint2* payload,
                       const unsigned (&keys)[items], uint2 (&values)[items])
{
    unsigned slots[items], ordered[items];
    view.template lookup_tile<4>(keys, slots);
    // A lookup is unchecked. Bound both gathers and compare the full key
    // before accepting even a speculative payload.
#pragma unroll
    for (unsigned j = 0; j < items; ++j) {
        const unsigned slot = slots[j] < view.Index.Count ? slots[j] : 0;
        ordered[j] = __ldg(view.OrderedKeys + slot);
        values[j] = __ldg(payload + slot);
    }
#pragma unroll
    for (unsigned j = 0; j < items; ++j) {
        if (slots[j] >= view.Index.Count || ordered[j] != keys[j]) {
            values[j] = {UINT_MAX, 0};
        }
    }
}

template<class Lookup>
__device__ void selectTile(Query q, Lookup view, const uint2* payload,
                           const unsigned* input, unsigned base,
                           uint2* rows, unsigned* count)
{
    unsigned keys[items], masks[items];
    uint2 values[items];
    const unsigned lane = threadIdx.x % 32;
#pragma unroll
    for (unsigned j = 0; j < items; ++j) {
        const unsigned i = threadIdx.x + j * threads;
        keys[j] = base + i < q.count ? input[i] : 0;
    }
    gather(view, payload, keys, values);

    // Reserve one dense span per warp, including all four ballots.
    unsigned size = 0;
#pragma unroll
    for (unsigned j = 0; j < items; ++j) {
        const unsigned i = base + threadIdx.x + j * threads;
        masks[j] = __ballot_sync(0xffffffff,
            i < q.count && values[j].x < q.threshold);
        size += __popc(masks[j]);
    }
    unsigned out = lane == 0 && size ? atomicAdd(count, size) : 0;
    out = __shfl_sync(0xffffffff, out, 0);
#pragma unroll
    for (unsigned j = 0; j < items; ++j) {
        if (masks[j] & (1u << lane)) {
            const unsigned rank = __popc(masks[j] & ((1u << lane) - 1));
            rows[out + rank] = {base + threadIdx.x + j * threads, values[j].y};
        }
        out += __popc(masks[j]);
    }
}

template<class Lookup>
__device__ void joinPacked(Query q, unsigned dim, Lookup view,
                           const uint2* payload, uint2* rows, unsigned* count)
{
    if (dim) {
        waitForRows();
    }
    allowStaging();
    const unsigned n = dim ? *count : q.count;
    for (unsigned base = blockIdx.x * tileSize; base < n;
         base += gridDim.x * tileSize) {
        if (!dim) {
            selectTile(q, view, payload, q.keys[0] + base, base, rows, count);
            continue;
        }
        unsigned keys[items];
        uint2 prev[items], values[items];
#pragma unroll
        for (unsigned j = 0; j < items; ++j) {
            const unsigned i = base + threadIdx.x + j * threads;
            prev[j] = i < n ? rows[i] : uint2{UINT_MAX, 0};
            keys[j] = prev[j].x != UINT_MAX ? q.keys[dim][prev[j].x] : 0;
        }
        gather(view, payload, keys, values);
#pragma unroll
        for (unsigned j = 0; j < items; ++j) {
            const unsigned i = base + threadIdx.x + j * threads;
            if (i < n) {
                rows[i] = prev[j].x != UINT_MAX && values[j].x != UINT_MAX ?
                    uint2{prev[j].x, prev[j].y + values[j].y} : uint2{UINT_MAX, 0};
            }
        }
    }
}

__global__ void packedJoin(Query q, unsigned dim, Dimension d,
                           uint2* rows, unsigned* count)
{
    extern __shared__ unsigned staged[];
    if (d.view.Index.Count == small_size) {
        // The immutable index is independent of the preceding join.
        d.view.load_to_smem(staged, d.view.shared_bytes());
        joinPacked(q, dim, d.view.make_smem_view(staged), d.payload, rows, count);
    } else {
        joinPacked(q, dim, d.view, d.payload, rows, count);
    }
}

__global__ void packedAggregate(Query q, uint2* rows, unsigned* count)
{
    waitForRows();
    q.count = *count;
    reduceRows(q, rows);
}

#include "stream.cuh"

template<class Kernel, class... Args>
void dependentLaunch(bool pdl, unsigned grid, size_t bytes, Kernel kernel,
                     Args... args)
{
#ifdef STAR_PDL
    if (pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = threads;
        config.dynamicSmemBytes = bytes;
        config.attrs = &attr;
        config.numAttrs = 1;
        check(cudaLaunchKernelEx(&config, kernel, args...));
        return;
    }
#endif
    kernel<<<grid, threads, bytes>>>(args...);
    check(cudaGetLastError());
}

struct Packed {
    uint2* rows;
    uint2* counters;
    bool pdl = false;
    bool steal = false;

    Packed(uint2* storage, unsigned n, const cudaDeviceProp& props)
        : rows(storage), counters(storage + n)
    {
#ifdef STAR_PDL
        // A newer GPU can JIT an older virtual target that lacks the
        // device-side wait. Only enable early launches for a matching image.
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, packedJoin));
        pdl = props.major >= 9 && attr.ptxVersion >= 90;
#if CUDART_VERSION >= 12080
        steal = props.major == 10 && attr.ptxVersion >= 100;
#endif
#endif
    }

    void run(Query q, const Dimension* dims, bool stage, bool stream)
    {
        const unsigned tiles = (q.count + tileSize - 1) / tileSize;
        const unsigned grid = std::min(tiles, blocks);
        check(cudaMemsetAsync(counters, 0, sizeof(uint2)));
        for (unsigned i = 0; i < 3; ++i) {
            const auto& d = dims[i];
            const size_t bytes = stage ? d.view.shared_bytes() : 0;
            if (stream && !i) {
                streamJoin<<<steal ? tiles : grid, threads + 32, bytes>>>(
                    q, d, rows, counters, steal);
                check(cudaGetLastError());
            } else {
                dependentLaunch(pdl && i, grid, bytes, packedJoin,
                                q, i, d, rows, &counters->x);
            }
        }
        dependentLaunch(pdl, grid, 0, packedAggregate, q, rows, &counters->x);
    }
};

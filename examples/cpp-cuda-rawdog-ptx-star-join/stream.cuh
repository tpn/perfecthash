/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    stream.cuh

Abstract:

    Double-buffer the first fact column. A producer warp fills one tile
    while eight consumer warps probe and compact the other.

--*/

#pragma once

#if defined(STAR_PDL) && __CUDA_ARCH__ >= 900

// One thread owns all arrivals and waits. Publish the completed copy
// to the other warps at the block barrier.
__device__ void awaitBytes(unsigned barrier, unsigned bytes)
{
    asm volatile(
        "{ .reg .b64 state; .reg .pred ready;\n"
        "  mbarrier.arrive.expect_tx.shared::cta.b64 state, [%0], %1;\n"
        "wait_bytes:\n"
        "  mbarrier.try_wait.shared::cta.b64 ready, [%0], state;\n"
        "  @!ready bra wait_bytes; }"
        :: "r"(barrier), "r"(bytes) : "memory");
}

__device__ void loadTile(Query q, unsigned tile, unsigned* dst, unsigned barrier)
{
    const unsigned base = tile * tileSize;
    if (base + tileSize <= q.count) {
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
            " [%0], [%1], %2, [%3];"
            :: "r"(unsigned(__cvta_generic_to_shared(dst))),
               "l"(q.keys[0] + base), "r"(unsigned(tileSize * sizeof(unsigned))),
               "r"(barrier) : "memory");
        awaitBytes(barrier, tileSize * sizeof(unsigned));
    }
}

#if CUDART_VERSION >= 12080 && __CUDA_ARCH__ >= 1000
// PTX 8.6. A failed request ends this CTA's loop. Never decode the
// index on failure or submit another cancellation after observing it.
__device__ unsigned stealTile(unsigned response, unsigned barrier)
{
    unsigned tile;
    asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta."
                 "mbarrier::complete_tx::bytes.b128 [%0], [%1];"
                 :: "r"(response), "r"(barrier) : "memory");
    awaitBytes(barrier, 16);
    asm volatile(
        "{ .reg .b128 reply; .reg .pred ok;\n"
        "  ld.shared.b128 reply, [%1];\n"
        "  clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 ok, reply;\n"
        "  mov.u32 %0, 0xffffffff;\n"
        "  @ok clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128"
        " %0, reply; }" : "=r"(tile) : "r"(response) : "memory");
    return tile;
}
#endif
#endif

__global__ __launch_bounds__(threads + 32)
void streamJoin(Query q, Dimension d, uint2* rows, uint2* counters, bool steal)
{
#if defined(STAR_PDL) && __CUDA_ARCH__ >= 900
    extern __shared__ unsigned staged[];
    __shared__ __align__(16) unsigned keys[2][tileSize];
    __shared__ unsigned ids[2];
    __shared__ unsigned long long state;
    const unsigned barrier = unsigned(__cvta_generic_to_shared(&state));
    const unsigned tiles = (q.count + tileSize - 1) / tileSize;
    const bool stage = d.view.Index.Count == small_size;
    if (stage) {
        d.view.load_to_smem(staged, d.view.shared_bytes());
    }
    allowStaging();
    if (threadIdx.x == threads) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "fence.proxy.async.shared::cta;"
                     :: "r"(barrier) : "memory");
        ids[0] = blockIdx.x;
        loadTile(q, blockIdx.x, keys[0], barrier);
    }
    __syncthreads();
    for (unsigned phase = 0; ids[phase] < tiles; phase ^= 1) {
        if (threadIdx.x == threads) {
            unsigned next;
#if CUDART_VERSION >= 12080 && __CUDA_ARCH__ >= 1000
            if (steal) {
                __shared__ uint4 reply;
                next = stealTile(unsigned(__cvta_generic_to_shared(&reply)), barrier);
            } else
#endif
            {
                next = gridDim.x + atomicAdd(&counters->y, 1u);
            }
            ids[phase ^ 1] = next;
            if (next < tiles) {
                loadTile(q, next, keys[phase ^ 1], barrier);
            }
        } else if (threadIdx.x < threads) {
            const unsigned base = ids[phase] * tileSize;
            // Only complete, aligned tiles go through the bulk engine.
            const unsigned* input = base + tileSize <= q.count ?
                keys[phase] : q.keys[0] + base;
            if (stage) {
                selectTile(q, d.view.make_smem_view(staged), d.payload,
                           input, base, rows, &counters->x);
            } else {
                selectTile(q, d.view, d.payload, input, base, rows, &counters->x);
            }
        }
        // Order generic reads before the producer reuses either buffer
        // (including the cancellation response) through the async proxy.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    }
#endif
}

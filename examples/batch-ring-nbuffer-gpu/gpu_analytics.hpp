// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "gpu_ptx.hpp"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <cmath>

namespace nbuf {

constexpr int top_k = 16;
constexpr int threads = 256;

struct Stats {
    uint64_t total, l1;
    double norm2, past2, dot, entropy;

    __host__ __device__ Stats operator+(const Stats& other) const {
        return {total + other.total, l1 + other.l1, norm2 + other.norm2,
                past2 + other.past2, dot + other.dot, entropy + other.entropy};
    }
};

struct Add {
    __device__ Stats operator()(Stats a, Stats b) const { return a + b; }
};

struct Metrics {
    uint64_t total, l1;
    double cosine, entropy;
};

__host__ __device__ inline uint64_t rank_key(uint32_t count, uint32_t rva) {
    // For equal counts prefer the smaller RVA.
    return (uint64_t(count) << 32) | uint64_t(UINT32_MAX - rva);
}

using Reduce = cub::BlockReduce<Stats, threads>;

// One grid row per lag. The live bank can be reused immediately after its
// snapshot and clear complete, even when only two host banks are available.
__global__ void stripes(const uint32_t* counts, const uint32_t* keys,
                        int n, int events, uint32_t* history, int banks,
                        int current, Stats* parts, uint64_t* ranks) {
    __shared__ typename Reduce::TempStorage storage;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lag = blockIdx.y + 1;
    Stats value{};
    if (i < n) {
        const int previous = (current + banks - lag) % banks;
        const uint32_t a = counts[i], b = history[previous * n + i];
        const double p = double(a) / events;
        value = {a, a > b ? a - b : b - a, double(a) * a, double(b) * b,
                 double(a) * b, a ? -p * log2(p) : 0.0};
        if (lag == 1) {
            ranks[i] = rank_key(a, keys[i]);
            history[current * n + i] = a;
        }
    }
    const Stats stripe = Reduce(storage).Reduce(value, Add{});
    if (!threadIdx.x) {
        parts[blockIdx.y * gridDim.x + blockIdx.x] = stripe;
    }
}

__global__ void summarize(const Stats* parts, int blocks, Metrics* metrics) {
    __shared__ typename Reduce::TempStorage storage;
    Stats partial{};
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
        partial = partial + parts[blockIdx.x * blocks + i];
    }
    const Stats sum = Reduce(storage).Reduce(partial, Add{});
    if (!threadIdx.x) {
        const double norm = sqrt(sum.norm2 * sum.past2);
        metrics[blockIdx.x] = {sum.total, sum.l1, norm ? sum.dot / norm : 0.0,
                               sum.entropy};
    }
}

// Allocate scratch once. All epochs use the same ordered analysis stream,
// so even a lag reaching the oldest history row never races a replacement.
class Analytics {
public:
    Analytics(const std::vector<uint32_t>& keys, int banks)
        : n_(int(keys.size())), banks_(banks), blocks_((n_ + threads - 1) / threads),
          keys_(device<uint32_t>(n_)), history_(device<uint32_t>(banks * n_)),
          parts_(device<Stats>((banks - 1) * blocks_)),
          metrics_(device<Metrics>(banks - 1)),
          ranks_(device<uint64_t>(n_)), sorted_(device<uint64_t>(n_)) {
        check(cudaMemcpy(keys_.get(), keys.data(), n_ * sizeof(uint32_t),
                         cudaMemcpyHostToDevice));
        check(cudaMemset(history_.get(), 0, banks * n_ * sizeof(uint32_t)));
        sort(nullptr);
        scratch_ = device<unsigned char>(bytes_);
        check(cudaStreamSynchronize(nullptr));
    }

    void submit(const uint32_t* counts, int events, int current,
                Metrics* results, uint64_t* top, cudaStream_t stream) {
        stripes<<<dim3(blocks_, banks_ - 1), threads, 0, stream>>>(
            counts, keys_.get(), n_, events, history_.get(), banks_,
            current, parts_.get(), ranks_.get());
        check(cudaGetLastError());
        summarize<<<banks_ - 1, threads, 0, stream>>>(
            parts_.get(), blocks_, metrics_.get());
        check(cudaGetLastError());
        sort(stream);
        check(cudaMemcpyAsync(results, metrics_.get(), (banks_ - 1) * sizeof(Metrics),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(top, sorted_.get(), top_k * sizeof(uint64_t),
                              cudaMemcpyDeviceToHost, stream));
    }

private:
    void sort(cudaStream_t stream) {
        check(cub::DeviceRadixSort::SortKeysDescending(
            scratch_.get(), bytes_, ranks_.get(), sorted_.get(), n_, 0, 64, stream));
    }

    const int n_, banks_, blocks_;
    std::unique_ptr<uint32_t[], decltype(&cudaFree)> keys_, history_;
    std::unique_ptr<Stats[], decltype(&cudaFree)> parts_;
    std::unique_ptr<Metrics[], decltype(&cudaFree)> metrics_;
    std::unique_ptr<uint64_t[], decltype(&cudaFree)> ranks_, sorted_;
    size_t bytes_{};
    std::unique_ptr<unsigned char[], decltype(&cudaFree)> scratch_{nullptr, cudaFree};
};

}  // namespace nbuf

// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace bench {

inline void check_cuda(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}
#define CUDA_CHECK(Call) ::bench::check_cuda((Call), #Call)

template<class T>
class Buffer {
    T* ptr = nullptr;
    size_t count;
public:
    explicit Buffer(size_t n) : count(n) {
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    }
    // Source vectors outlive the workload's stream synchronization.
    Buffer(const std::vector<T>& v, cudaStream_t stream) : Buffer(v.size()) {
        CUDA_CHECK(cudaMemcpyAsync(ptr, v.data(), count * sizeof(T),
                                   cudaMemcpyHostToDevice, stream));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
    T* data() const { return ptr; }
    std::vector<T> read() const {
        std::vector<T> v(count);
        CUDA_CHECK(cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

inline unsigned profile = 0;

template<class F>
double measure(unsigned repeats, F launch, cudaStream_t stream = nullptr) {
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (profile) {
        CUDA_CHECK(cudaProfilerStart());
        for (unsigned i = 0; i < profile; ++i) {
            launch();
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaProfilerStop());
        return 0;
    }
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (unsigned i = 0; i < repeats; ++i) {
        launch();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / repeats;
}

void report(const std::string& method, unsigned items, size_t operations,
            double ms, double cycles, size_t bytes, uint64_t digest);

} // namespace bench

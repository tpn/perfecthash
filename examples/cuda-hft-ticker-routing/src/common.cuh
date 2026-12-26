// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "workload.hpp"
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>

namespace hft {

namespace ph = perfecthash::cuda;

inline void CheckCuda(cudaError_t Status, const char *Operation)
{
    if (Status != cudaSuccess) {
        throw std::runtime_error(std::string(Operation) + " failed with " +
                                 cudaGetErrorString(Status));
    }
}

#define CHECK_CUDA(Call) ::hft::CheckCuda((Call), #Call)

inline void CheckPh(int32_t Status, const char *Operation)
{
    if (Status < 0) {
        throw std::runtime_error(std::string(Operation) + " failed with " +
                                 std::to_string(Status));
    }
}

template<class T>
struct Buffer {
    T *Data = nullptr;

    explicit Buffer(size_t Count)
    {
        if (Count) {
            CHECK_CUDA(cudaMalloc(&Data, Count * sizeof(T)));
        }
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() { cudaFree(Data); }

    void Upload(const T *Source, size_t Count)
    {
        CHECK_CUDA(cudaMemcpy(Data, Source, Count * sizeof(T), cudaMemcpyHostToDevice));
    }
};

} // namespace hft

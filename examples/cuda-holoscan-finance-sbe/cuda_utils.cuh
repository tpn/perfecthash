// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <stdexcept>

namespace sbe {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

inline bool available() {
    int count = 0;
    const auto rc = cudaGetDeviceCount(&count);
    if (rc == cudaErrorNoDevice || rc == cudaErrorInsufficientDriver) {
        return false;
    }
    check(rc);
    if (!count) {
        return false;
    }
    int device, pools;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, device));
    return pools != 0;
}

template<class T>
class DeviceBuffer {
    T* data = nullptr;

public:
    explicit DeviceBuffer(size_t count) {
        check(cudaMalloc(&data, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return data; }
};

} // namespace sbe

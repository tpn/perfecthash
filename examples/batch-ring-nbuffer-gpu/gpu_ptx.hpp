// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "table.hpp"

namespace nbuf {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

inline void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(message ? message : "CUDA driver error");
    }
}

template<class T>
auto device(size_t count) {
    T* ptr = nullptr;
    if (count) {
        check(cudaMalloc(&ptr, count * sizeof(T)));
    }
    return std::unique_ptr<T[], decltype(&cudaFree)>(ptr, cudaFree);
}

template<class T>
auto pinned(size_t count) {
    T* ptr = nullptr;
    if (count) {
        check(cudaHostAlloc(&ptr, count * sizeof(T), cudaHostAllocMapped));
    }
    return std::unique_ptr<T[], decltype(&cudaFreeHost)>(ptr, cudaFreeHost);
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() {
        cudaStreamSynchronize(handle);
        cudaStreamDestroy(handle);
    }
};

struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle)); }
    Event(const Event&) = delete;
    ~Event() { cudaEventDestroy(handle); }

    void record(cudaStream_t stream) { check(cudaEventRecord(handle, stream)); }
    float elapsed(const Event& start) const {
        float ms;
        check(cudaEventElapsedTime(&ms, start.handle, handle));
        return ms;
    }
};

// Direct mode. Append a single entry to the SDK's unchecked lookup function.
// The ballot handles partial warps. match.any and red.global.add are the PTX
// counterparts of __match_any_sync and atomicAdd with an unused return value.
class Direct {
public:
    explicit Direct(const Table& table) {
        PH_ONLINE_JIT_CUDA_PTX_OPTIONS options{};
        options.SizeOfStruct = sizeof(options);
        options.Flags = PH_ONLINE_JIT_CUDA_PTX_FLAG_OMIT_KERNELS;
        char* fragment = nullptr;
        if (PhOnlineJitGetCudaPtxEx(table.handle(), &options, &fragment, nullptr)) {
            throw std::runtime_error("could not emit RawDog PTX");
        }
        std::unique_ptr<char, decltype(&PhOnlineJitFreeCudaPtx)>
            text(fragment, PhOnlineJitFreeCudaPtx);
        std::string code = ".version 7.0\n.target sm_80\n.address_size 64\n";
        code += fragment;
        code += R"ptx(
.visible .entry histogram(.param .u64 rvas, .param .u32 count,
                          .param .u64 data, .param .u64 counters)
{
    .reg .u32 i, n, live, key, slot, mask, lower, votes;
    .reg .u64 base, address;
    .reg .pred valid, leader;

    mov.u32 i, %ctaid.x;
    mov.u32 n, %tid.x;
    mad.lo.u32 i, i, 256, n;
    ld.param.u32 n, [count];
    setp.lt.u32 valid, i, n;
    vote.sync.ballot.b32 live, valid, 0xffffffff;
    @!valid ret;

    ld.param.u64 base, [rvas];
    mad.wide.u32 address, i, 4, base;
    ld.global.u32 key, [address];
    ld.param.u64 base, [data];
    {
        .param .b32 input, result;
        .param .b64 table;
        st.param.b32 [input], key;
        st.param.b64 [table], base;
        call (result), ph_lookup, (input, table);
        ld.param.b32 slot, [result];
    }

    match.any.sync.b32 mask, slot, live;
    mov.u32 lower, %lanemask_lt;
    and.b32 lower, lower, mask;
    setp.eq.u32 leader, lower, 0;
    popc.b32 votes, mask;
    ld.param.u64 base, [counters];
    mad.wide.u32 address, slot, 4, base;
    @leader red.global.add.u32 [address], votes;
    ret;
}
)ptx";
        CUmodule module = nullptr;
        check(cuModuleLoadData(&module, code.c_str()));
        module_.reset(module);
        check(cuModuleGetFunction(&kernel_, module, "histogram"));

        void* data = nullptr;
        size_t bytes, count;
        uint32_t width;
        if (PhOnlineJitGetCudaTableData(table.handle(), &data, &bytes,
                                        &width, &count)) {
            throw std::runtime_error("could not export CHM payload");
        }
        std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
            image(data, PhOnlineJitFreeCudaTableData);
        assigned_ = device<unsigned char>(bytes);
        check(cudaMemcpy(assigned_.get(), data, bytes, cudaMemcpyHostToDevice));
        check(cudaStreamSynchronize(nullptr));
    }

    void launch(uint32_t* rvas, uint32_t count, uint32_t* counters,
                cudaStream_t stream) const {
        auto data = assigned_.get();
        void* args[] = {&rvas, &count, &data, &counters};
        check(cuLaunchKernel(kernel_, (count + 255) / 256, 1, 1,
                             256, 1, 1, 0, stream, args, nullptr));
    }

private:
    std::unique_ptr<unsigned char[], decltype(&cudaFree)> assigned_{nullptr, cudaFree};
    std::unique_ptr<std::remove_pointer_t<CUmodule>, decltype(&cuModuleUnload)>
        module_{nullptr, cuModuleUnload};
    CUfunction kernel_{};
};

}  // namespace nbuf

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    nvrtc.hpp

Abstract:

    Compile a fused CUDA C++ query over three generated CompactPilot indexes.

--*/

#pragma once

#include <nvrtc.h>
#include <cstdint>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

inline std::string nvrtc_ptx(const Table* tables, bool stage, int target)
{
    constexpr auto flags = PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_TABLE_DATA |
                           PH_ONLINE_JIT_CUDA_SOURCE_FLAG_OMIT_KERNELS;
    std::ostringstream source, setup, probes;
    for (unsigned i = 0; i < 3; ++i) {
        char* text = nullptr;
        ph(PhOnlineJitGetCudaSourceEx(tables[i].handle, flags, &text, nullptr));
        std::unique_ptr<char, decltype(&PhOnlineJitFreeCudaSource)> fragment(
            text, PhOnlineJitFreeCudaSource);
        source << "#define online_jit_table dim" << i << "\n"
               << fragment.get() << "\n#undef online_jit_table\n";

        const auto& dim = tables[i].dim;
        setup << "const auto* global" << i << " = (const unsigned char*)"
              << reinterpret_cast<std::uintptr_t>(tables[i].index.data) << "ULL;\n";
        if (stage) {
            setup << "__shared__ __align__(4) unsigned char local" << i
                  << "[dim" << i << "::table_data_bytes];\n"
                  << "dim" << i << "::load_table_to_smem(local" << i
                  << ", global" << i << ");\n";
        }
        probes << "{\nconst unsigned key = __ldg(" << "abc"[i] << " + row);\n"
               << "const unsigned slot = dim" << i << "::index_from_key_"
               << (stage ? "smem(key, local" : "global(key, global") << i << ");\n"
               << "const auto* keys = (const unsigned*)"
               << reinterpret_cast<std::uintptr_t>(dim.view.OrderedKeys) << "ULL;\n"
               << "if (slot >= dim" << i << "::number_of_keys || "
                  "__ldg(keys + slot) != key) continue;\n"
               << "const auto* payload = (const uint2*)"
               << reinterpret_cast<std::uintptr_t>(dim.payload) << "ULL;\n"
               << "const uint2 value = __ldg(payload + slot);\n";
        if (i == 0) {
            probes << "if (value.x >= threshold) continue;\n";
        }
        probes << "amount += value.y;\n}\n";
    }

    source << R"(
using Wide = unsigned long long;
__device__ Wide warp_sum(Wide value) {
    for (int d = 16; d; d >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, d);
    }
    return value;
}

extern "C" __global__ void NvrtcStar(const unsigned* a, const unsigned* b,
                                    const unsigned* c, unsigned count,
                                    unsigned threshold, Wide* result) {
    using namespace perfecthash::generated;
    )" << setup.str() << R"(
    Wide hits = 0, sum = 0;
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
         row < count; row += gridDim.x * blockDim.x) {
        unsigned amount = 0;
        )" << probes.str() << R"(
        ++hits;
        sum += amount;
    }

    __shared__ ulonglong2 partial[32];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    hits = warp_sum(hits);
    sum = warp_sum(sum);
    if (!lane) {
        partial[warp] = make_ulonglong2(hits, sum);
    }
    __syncthreads();
    if (!warp) {
        hits = warp_sum(lane < blockDim.x / 32 ? partial[lane].x : 0);
        sum = warp_sum(lane < blockDim.x / 32 ? partial[lane].y : 0);
        if (!lane) {
            atomicAdd(result, hits);
            atomicAdd(result + 1, sum);
        }
    }
}
)";

    struct Program {
        nvrtcProgram handle{};
        ~Program() { if (handle) { nvrtcDestroyProgram(&handle); } }
    } program;
    auto rtc = [](nvrtcResult status) {
        if (status != NVRTC_SUCCESS) {
            throw std::runtime_error(nvrtcGetErrorString(status));
        }
    };
    rtc(nvrtcCreateProgram(&program.handle, source.str().c_str(), "star.cu",
                           0, nullptr, nullptr));
    const auto arch = "--gpu-architecture=compute_" + std::to_string(target);
    const char* options[] = {"--std=c++17", arch.c_str()};
    const auto status = nvrtcCompileProgram(program.handle, 2, options);
    size_t bytes;
    if (status != NVRTC_SUCCESS) {
        rtc(nvrtcGetProgramLogSize(program.handle, &bytes));
        std::string log(bytes, '\0');
        rtc(nvrtcGetProgramLog(program.handle, log.data()));
        throw std::runtime_error(std::string(nvrtcGetErrorString(status)) +
                                 "\n" + log);
    }
    rtc(nvrtcGetPTXSize(program.handle, &bytes));
    std::string ptx(bytes, '\0');
    rtc(nvrtcGetPTX(program.handle, ptx.data()));
    ptx.pop_back(); // nvrtcGetPTXSize includes the terminating NUL.
    return ptx;
}

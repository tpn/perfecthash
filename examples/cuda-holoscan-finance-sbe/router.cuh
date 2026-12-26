// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cuda_utils.cuh"
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef PH_WITH_CUCO
#include <cuco/static_map.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#endif

namespace sbe {

using PackedMap = perfecthash::cuda::static_perfect_map_ref<
    uint64_t, uint32_t, perfecthash::cuda::staging::none, true>;
static_assert(sizeof(PackedMap::Entry) == 16);

struct PilotView {
    PackedMap map;

    __device__ uint32_t find(uint64_t key) const {
        uint32_t book = UINT32_MAX;
        map.try_get(key, book);  // Compares the full key, leaves misses untouched.
        return book;
    }
};

// Unchecked lookup is safe only for this exact set of distinct build keys.
// The directory ordinal, independent of the solver's slot, survives rebuilds.
static __global__ void pack_directory(
    perfecthash::cuda::static_mphf_ref<uint64_t> index,
    const uint64_t* keys, PackedMap::Entry* entries) {
    const uint32_t book = blockIdx.x * blockDim.x + threadIdx.x;
    if (book < index.Count) {
        const uint64_t key = keys[book];
        entries[index.lookup(key)] = {key, book};
    }
}

#ifdef PH_WITH_CUCO
using CucoMap = cuco::static_map<
    uint64_t, uint32_t, cuco::extent<size_t>, cuda::thread_scope_device,
    cuda::std::equal_to<uint64_t>,
    cuco::linear_probing<1, cuco::default_hash_function<uint64_t>>>;

struct DirectoryPair {
    const uint64_t* keys;

    __device__ cuco::pair<uint64_t, uint32_t> operator()(uint32_t book) const {
        return {keys[book], book};
    }
};

template<class Ref>
struct CucoView {
    Ref map;

    __device__ uint32_t find(uint64_t key) const {
        if (key == UINT64_MAX) {
            return UINT32_MAX;
        }
        const auto it = map.find(key);
        return it == map.end() ? UINT32_MAX : it->second;
    }
};
#endif

class Router {
    struct Release {
        cudaStream_t stream;

        void operator()(PH_ONLINE_JIT_CUDA_TABLE* table) const noexcept {
            PhOnlineJitReleaseCudaTable(table, stream);
        }
    };

    std::unique_ptr<PH_ONLINE_JIT_CUDA_TABLE, Release> owner;
    DeviceBuffer<PackedMap::Entry> entries;
    PackedMap map{};
#ifdef PH_WITH_CUCO
    CucoMap baseline;
#endif

public:
    Router(const std::vector<uint64_t>& keys, cudaStream_t stream)
        : owner(nullptr, Release{stream}), entries(keys.size())
#ifdef PH_WITH_CUCO
        , baseline(keys.size(), 0.5, ::cuco::empty_key{uint64_t(UINT64_MAX)},
                   ::cuco::empty_value{uint32_t(UINT32_MAX)}, {}, {}, {}, {},
                   {}, cuda::stream_ref{stream})
#endif
    {
        if (std::find(keys.begin(), keys.end(), UINT64_MAX) != keys.end()) {
            throw std::invalid_argument("Null InstrumentKey in directory");
        }
        DeviceBuffer<uint64_t> input(keys.size());
        check(cudaMemcpyAsync(input.get(), keys.data(), keys.size() * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, stream));

        PH_ONLINE_JIT_CUDA_BUILD_OPTIONS options{};
        options.SizeOfStruct = sizeof(options);
        options.Stream = stream;
        PH_ONLINE_JIT_CUDA_TABLE* table = nullptr;
        const auto status = PhOnlineJitCreateTableFromDeviceKeys64Ex(
            input.get(), keys.size(), &options, &table);
        if (status == PH_ONLINE_JIT_CUDA_E_DUPLICATE_KEYS) {
            throw std::invalid_argument("Duplicate InstrumentKey in directory");
        }
        if (status != 0) {
            throw std::runtime_error("CompactPilot build status " + std::to_string(status));
        }
        owner.reset(table);
        PH_ONLINE_JIT_CUDA_DEVICE_TABLE view{};
        view.SizeOfStruct = sizeof(view);
        if (PhOnlineJitGetCudaDeviceTable(table, &view) != 0 ||
            !PackedMap::make(map, view, entries.get())) {
            throw std::runtime_error("Invalid CompactPilot device view");
        }
        pack_directory<<<(keys.size() + 255) / 256, 256, 0, stream>>>(
            map.Index, input.get(), entries.get());
        check(cudaGetLastError());
#ifdef PH_WITH_CUCO
        const auto first = thrust::make_transform_iterator(
            thrust::make_counting_iterator(uint32_t{0}), DirectoryPair{input.get()});
        if (baseline.insert(first, first + keys.size(), stream) != keys.size()) {
            throw std::runtime_error("Incomplete cuCollections directory");
        }
#endif
        check(cudaStreamSynchronize(stream));
    }

    PilotView pilot() const { return {map}; }

#ifdef PH_WITH_CUCO
    auto cuco() const {
        auto ref = baseline.ref(::cuco::find);
        return CucoView<decltype(ref)>{ref};
    }
#endif
};

} // namespace sbe

// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "workload.hpp"
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cuda_runtime.h>
#include <cuco/static_set.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <memory>

namespace bench {
using View = perfecthash::cuda::device_view128;
using Pair = cuco::pair<uint32_t, uint32_t>;

void gpu(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template<typename T>
struct Buffer {
    T *ptr = nullptr;
    explicit Buffer(size_t n) { gpu(cudaMalloc(&ptr, n * sizeof(T))); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { cudaFree(ptr); }
};

struct PairInput {
    const Key *keys;
    __device__ Pair operator()(uint32_t i) const {
        return {uint32_t(cuco::default_hash_function<Key>{}(keys[i])), i};
    }
};

struct Fingerprint {
    __device__ uint32_t operator()(Pair p) const { return p.first; }
};

struct Distinct {
    __device__ bool operator()(Pair, Pair) const { return false; }
};

struct Equal {
    const Key *keys;
    const Key *probes;
    __device__ bool operator()(Pair probe, Pair slot) const {
        return slot.second != UINT32_MAX && probe.first == slot.first &&
               keys[slot.second].Low == probes[probe.second].Low &&
               keys[slot.second].High == probes[probe.second].High;
    }
};

template<typename Ref>
__global__ void probe_set(Ref set, PairInput probes, uint32_t n, uint32_t *out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const auto it = set.find(probes(i));
        out[i] = it == set.end() ? UINT32_MAX : it->second;
    }
}

__global__ void probe_view(View view, const Key *probes, const uint32_t *rows,
                           uint32_t n, uint32_t *out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const auto slot = view.find128(probes[i]);
        out[i] = slot == UINT32_MAX ? UINT32_MAX : rows[slot];
    }
}

template<typename Run>
uint64_t measure(Run run) {
    cudaEvent_t begin, end;
    gpu(cudaEventCreate(&begin));
    gpu(cudaEventCreate(&end));
    run();
    std::vector<uint64_t> samples;
    for (int i = 0; i < 11; ++i) {
        gpu(cudaEventRecord(begin));
        for (int j = 0; j < 100; ++j) {
            run();
        }
        gpu(cudaGetLastError());
        gpu(cudaEventRecord(end));
        gpu(cudaEventSynchronize(end));
        float ms;
        gpu(cudaEventElapsedTime(&ms, begin, end));
        samples.push_back(uint64_t(ms * 10000.0));
    }
    gpu(cudaEventDestroy(begin));
    gpu(cudaEventDestroy(end));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void compare(PH_ONLINE_JIT_CONTEXT *context, const Input &input) {
    const auto count = input.keys.size();
    const auto n = uint32_t(input.queries.size());
    const auto blocks = 1 + (n - 1) / 256;
    Buffer<Key> keys(count), probes(n);
    Buffer<uint32_t> output(n);
    std::vector<uint32_t> actual(n);
    gpu(cudaMemcpy(keys.ptr, input.keys.data(), count * sizeof(Key),
                   cudaMemcpyHostToDevice));
    gpu(cudaMemcpy(probes.ptr, input.queries.data(), n * sizeof(Key),
                   cudaMemcpyHostToDevice));
    gpu(cudaDeviceSynchronize());
    auto download = [&] {
        gpu(cudaMemcpy(actual.data(), output.ptr, n * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost));
    };
    auto pilot = [&] {
        PH_DOWNSIZE_PLAN128 plan{};
        PH_ONLINE_JIT_CUDA_TABLE *owner = nullptr;
        PH_ONLINE_JIT_CUDA_BUILD_OPTIONS options{};
        options.SizeOfStruct = sizeof(options);
        options.Flags.SlotToRowId = 1;
        PH_ONLINE_JIT_CUDA_DEVICE_TABLE snapshot{};
        snapshot.SizeOfStruct = sizeof(snapshot);
        View view{};
        const auto start = Clock::now();
        const auto status = PhDownsizeKeys128(context, input.keys.data(),
                                              count, 64, &plan, nullptr);
        if (status == PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED) {
            std::cerr << input.family << ": CudaPilot128 projection exhausted,"
                      << " skipping this index\n";
            return;
        }
        check(status);
        const auto plan_ns = elapsed(start);
        check(PhOnlineJitCreateTableFromDeviceKeys128Ex(
            keys.ptr, count, &plan, &options, &owner));
        auto release = [](auto *handle) { PhOnlineJitReleaseCudaTable(handle, nullptr); };
        std::unique_ptr<PH_ONLINE_JIT_CUDA_TABLE, decltype(release)>
            table(owner, release);
        check(PhOnlineJitGetCudaDeviceTable(owner, &snapshot));
        if (!View::make(view, snapshot)) {
            throw std::runtime_error("invalid device view");
        }
        gpu(cudaDeviceSynchronize());
        const auto build_ns = elapsed(start);
        gpu(cudaMemset(output.ptr, 0xfe, n * sizeof(uint32_t)));
        const auto pass_ns = measure([&] {
            probe_view<<<blocks, 256>>>(view, probes.ptr, snapshot.SlotToRowId,
                                         n, output.ptr);
        });
        download();
        report(input, "CudaPilot128", plan, plan_ns, build_ns, pass_ns,
               snapshot.Descriptor.TableDataSizeInBytes + 20 * count, actual);
        check(PhOnlineJitReleaseCudaTable(table.release(), nullptr));
        gpu(cudaDeviceSynchronize());
    };
    pilot();
    {
        // A distinct-key set stores a fingerprint and row ordinal.
        // Full keys remain resident for exact equality on probes.
        const auto start = Clock::now();
        auto set = cuco::static_set{
            count, 0.5, cuco::empty_key{Pair{UINT32_MAX, UINT32_MAX}},
            Distinct{}, cuco::linear_probing<1, Fingerprint>{},
            cuco::cuda_thread_scope<cuda::thread_scope_device>{},
            cuco::storage<1>{}, cuco::cuda_allocator<Pair>{},
            cuda::stream_ref{cudaStream_t{}}};
        const auto first = thrust::make_transform_iterator(
            thrust::make_counting_iterator(uint32_t{0}), PairInput{keys.ptr});
        set.insert_async(first, first + count);
        const auto ref = set.ref(cuco::find).rebind_key_eq(
            Equal{keys.ptr, probes.ptr});
        gpu(cudaDeviceSynchronize());
        const auto build_ns = elapsed(start);
        gpu(cudaMemset(output.ptr, 0xfe, n * sizeof(uint32_t)));
        const auto pass_ns = measure([&] {
            probe_set<<<blocks, 256>>>(ref, PairInput{probes.ptr}, n, output.ptr);
        });
        download();
        report(input, "cuco", {}, 0, build_ns, pass_ns,
               set.capacity() * sizeof(Pair) + 16 * count, actual);
    }
}
} // namespace bench

int main(int argc, char **argv) try {
    using namespace bench;
    PH_ONLINE_JIT_CONTEXT *context = nullptr;
    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
        throw std::runtime_error("OnlineJit ABI mismatch");
    }
    check(PhOnlineJitOpen(&context));
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        owner(context, PhOnlineJitClose);
    auto warm = make_input("prefix", 4096);
    warm.family = "warmup";
    compare(context, warm);
    header();
    for (const auto &family : {"prefix", "ipv6", "uuid4", "uuid7",
                               "runs2", "runs4", "runs8", "runs15", "symbols"}) {
        const bool symbols = std::string(family) == "symbols";
        if (!symbols || argc >= 2) {
            compare(context, make_input(family, 32768, symbols ? argv[1] : nullptr));
        }
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}

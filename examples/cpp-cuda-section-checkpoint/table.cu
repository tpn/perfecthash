// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "table.hpp"
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace checkpoint {
namespace {

using Byte = unsigned char;
using View = perfecthash::cuda::device_view<uint64_t>;
constexpr std::size_t Page = 4096;

void check(cudaError_t status)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

void checkTable(int32_t status)
{
    if (status) {
        throw std::runtime_error("CompactPilot status " + std::to_string(status));
    }
}

struct Solver {
    PH_ONLINE_JIT_CUDA_TABLE *handle = nullptr;
    ~Solver() { PhOnlineJitReleaseCudaTable(handle, nullptr); }
};

using Buffer = std::unique_ptr<Byte, decltype(&cudaFree)>;

Buffer allocate(std::size_t bytes)
{
    Byte *data = nullptr;
    check(cudaMalloc(&data, bytes));
    return Buffer(data, cudaFree);
}

// The odd stride and SplitMix64 finalizer preserve uniqueness.
__global__ void generate(uint64_t *keys, std::size_t count, bool random)
{
    const std::size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < count) {
        uint64_t key = 0x1234000000000000ULL + 17 * row;
        if (random) {
            key = 0x9e3779b97f4a7c15ULL * (row + 1);
            key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
            key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
            key ^= key >> 31;
        }
        keys[row] = key;
    }
}

__global__ void verify(View view, const uint64_t *keys,
                       const uint32_t *rows, unsigned *error)
{
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < view.Index.Count) {
        const auto slot = view.find(keys[row]);
        if (slot >= view.Index.Count || rows[slot] != row) {
            atomicExch(error, 1u);
        }
    }
}

} // namespace

struct Table::Impl {
    std::vector<Buffer> buffers;
    std::vector<Section> sections;

    Byte *copy(const char *name, const void *src, std::size_t bytes,
               std::size_t width, cudaMemcpyKind kind = cudaMemcpyDeviceToDevice)
    {
        const auto padded = (bytes + Page - 1) & ~(Page - 1);
        buffers.push_back(allocate(padded + Page - 1));
        Byte *base = buffers.back().get();
        Byte *data = base + ((-uintptr_t(base)) & (Page - 1));
        check(cudaMemcpy(data, src, bytes, kind));
        if (bytes < padded) {
            check(cudaMemset(data + bytes, 0, padded - bytes));
        }
        sections.push_back({name, data, bytes, width});
        return data;
    }
};

Table::Table(std::size_t count, bool random) : impl(std::make_unique<Impl>())
{
    if (count < 524288 || count > 4194304) {
        throw std::invalid_argument("Expected 524288 to 4194304 keys");
    }
    const unsigned blocks = unsigned((count + 255) / 256);
    auto input = allocate(count * sizeof(uint64_t));
    auto *keys = reinterpret_cast<uint64_t *>(input.get());
    generate<<<blocks, 256>>>(keys, count, random);
    check(cudaGetLastError());

    Solver solver;
    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS options{};
    options.SizeOfStruct = sizeof(options);
    options.BaseSeed = 2026;
    options.Flags = PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS |
                    PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID;
    checkTable(PhOnlineJitCreateTableFromDeviceKeys64Ex(
        keys, count, &options, &solver.handle));

    PH_ONLINE_JIT_CUDA_DEVICE_TABLE table{};
    table.SizeOfStruct = sizeof(table);
    checkTable(PhOnlineJitGetCudaDeviceTable(solver.handle, &table));
    View view{};
    if (!View::make(view, table) || !table.OrderedKeys ||
        !table.SlotToRowId || view.Index.Count != count) {
        throw std::runtime_error("Invalid CompactPilot view");
    }

    // Give the two parts of the packed table separate compression decisions.
    const auto &desc = table.Descriptor;
    const auto remapBytes = std::size_t(desc.RemapCount) * sizeof(uint32_t);
    impl->copy("desc", &desc, sizeof(desc), 1, cudaMemcpyHostToDevice);
    if (remapBytes) {
        auto *remap = impl->copy("remap", view.Index.Remap, remapBytes, 4);
        view.Index.Remap = reinterpret_cast<const uint32_t *>(remap);
    }
    view.Index.Pilots = impl->copy("pilots", view.Index.Pilots,
                                    desc.TableDataSizeInBytes - remapBytes, 1);
    auto *rows = impl->copy("rows", table.SlotToRowId, count * sizeof(uint32_t), 4);
    auto *ordered = impl->copy("ordered", table.OrderedKeys, count * sizeof(uint64_t), 8);
    view.OrderedKeys = reinterpret_cast<const uint64_t *>(ordered);

    // Look up every key in the exported arrays and recover its input row.
    unsigned mismatch = 0;
    auto error = allocate(sizeof(mismatch));
    check(cudaMemset(error.get(), 0, sizeof(mismatch)));
    verify<<<blocks, 256>>>(view, keys, reinterpret_cast<const uint32_t *>(rows),
                            reinterpret_cast<unsigned *>(error.get()));
    check(cudaGetLastError());
    check(cudaMemcpy(&mismatch, error.get(), sizeof(mismatch), cudaMemcpyDeviceToHost));
    if (mismatch) {
        throw std::runtime_error("CompactPilot lookup failed");
    }
}

Table::~Table() = default;

const std::vector<Section> &Table::sections() const
{
    return impl->sections;
}

} // namespace checkpoint

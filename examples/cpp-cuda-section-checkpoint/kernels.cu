// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "kernels.cuh"

namespace checkpoint {
namespace {

__global__ void compact(const unsigned char *slots, size_t stride,
                        const size_t *lengths, const size_t *offsets,
                        unsigned char *packed)
{
    // Include the last sector's padding, never the encoder's unused bytes.
    unsigned index = blockIdx.x;
    const auto *src = slots + index * stride;
    auto *dst = packed + offsets[index];
    size_t bytes = lengths[index];
    size_t end = offsets[index + 1] - offsets[index];
    size_t words = bytes / sizeof(uint4);
    for (size_t i = threadIdx.x; i < words; i += blockDim.x) {
        reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
    }
    for (size_t i = words * sizeof(uint4) + threadIdx.x; i < end; i += blockDim.x) {
        dst[i] = i < bytes ? src[i] : 0;
    }
}

__global__ void checkBytes(const unsigned char *a, const unsigned char *b,
                           size_t bytes, unsigned *mismatch)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < bytes && a[i] != b[i]) {
        atomicExch(mismatch, 1u);
    }
}

} // namespace

void pack(const unsigned char *slots, size_t stride, const size_t *lengths,
          const size_t *offsets, unsigned count, unsigned char *packed,
          cudaStream_t stream)
{
    compact<<<count, 256, 0, stream>>>(slots, stride, lengths, offsets, packed);
}

void compare(const unsigned char *reference, const unsigned char *restored,
             size_t bytes, unsigned *mismatch, cudaStream_t stream)
{
    checkBytes<<<(bytes + 255) / 256, 256, 0, stream>>>(
        reference, restored, bytes, mismatch);
}

} // namespace checkpoint

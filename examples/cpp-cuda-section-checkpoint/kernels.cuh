// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

namespace checkpoint {

void pack(const unsigned char *slots, size_t stride, const size_t *lengths,
          const size_t *offsets, unsigned count, unsigned char *packed,
          cudaStream_t stream);

void compare(const unsigned char *reference, const unsigned char *restored,
             size_t bytes, unsigned *mismatch, cudaStream_t stream);

} // namespace checkpoint

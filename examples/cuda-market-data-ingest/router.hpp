// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "wire.hpp"
#include <memory>
#include <vector>

namespace ingest {

bool gpu_available();

class Router {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    explicit Router(const std::vector<uint64_t>& directory);
    ~Router();

    // Contiguous slots in GPU address space. Pass ready descriptors with
    // offsets, lengths and host timestamps. Returns all books in host memory.
    void route(const Slot* device, const Descriptor* desc, Result* out,
               unsigned count);

    // Stage a host ring once. Time just the repeated kernel launches.
    double ceiling_ns(const Slot* host, const Descriptor* desc, Result* out,
                      unsigned count, unsigned repeats);
};

} // namespace ingest

// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "piece.hpp"
#include <array>

namespace bpe {

bool cuda_available();

struct Batch {
    const char *text;
    const Id *offsets;
    Id size;
    Id *output;
    Id *counts;
    Id *queue;
    Id *queued;
};

struct GpuResult {
    std::vector<Id> output, counts;
    double upload_ms, resident_ms, download_ms;
    size_t scratch;
};

struct Device {
    size_t storage = 0;
    size_t shared = 0;
    virtual GpuResult run(const char *, const Id *, Id, Id) = 0;
    virtual ~Device() = default;
};

std::unique_ptr<Device> upload(
    const std::string &mode, const Index &words, const Index &pairs,
    const std::vector<Piece> &pieces, const std::vector<char> &pool,
    const std::array<Id, 256> &bytes, const std::vector<Key> &rules);

} // namespace bpe

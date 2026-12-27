// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <PerfectHash/PerfectHashOnlineJit.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace adaptive {

using Keys = std::vector<uint32_t>;
enum class Mode { First, Global, Subset };

struct Seeds {
    std::array<uint32_t, 3> words;
    uint32_t secondOffset;
    uint64_t elements;
};

// The borrowed entry and its assigned array expire together. Transfer
// ownership by moving the unique_ptr, and retire only after a grace period.
struct Table {
    Table() = default;
    Table(const Table &) = delete;
    Table &operator=(const Table &) = delete;
    ~Table();

    PH_ONLINE_JIT_CONTEXT *context = nullptr;
    PH_ONLINE_JIT_TABLE *handle = nullptr;
    PH_ONLINE_JIT_INDEX32_FN fn = nullptr;
    Seeds seeds{};
    uint64_t attempts = 0;
};

std::unique_ptr<Table> build(const Keys &keys, Mode mode, const Keys &subset,
                             unsigned attempts, const Seeds *cached = nullptr);

} // namespace adaptive

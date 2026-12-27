// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace study {

// A graph always covers the full input. A subset affects the objective
// function only. Call index() and scatter() exclusively on known members.
class Table {
public:
    Table(const std::vector<uint32_t>& keys, const std::string& method,
          const std::vector<uint32_t>& subset = {}, unsigned attempts = 32,
          bool gpu = false);
    uint32_t index(uint32_t key) const;
    void scatter(const uint32_t* keys, size_t n, uint32_t* counts) const;
    uint32_t width() const { return lanes; }
    std::vector<uint32_t> permutation(const std::vector<uint32_t>& keys) const;

    PH_ONLINE_JIT_INDEX32_FN scalar = nullptr;
    PH_ONLINE_JIT_TABLE_METRICS metrics{};
    PH_ONLINE_JIT_TABLE_INFO info{};
    double solveMs = 0;

private:
    struct Entry {
        uint32_t key = 0, ordinal = UINT32_MAX;
    };
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        context{nullptr, PhOnlineJitClose};
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table{nullptr, PhOnlineJitReleaseTable};
    uint32_t count, lanes = 1, shift = 32;
    std::vector<uint32_t> sorted;
    std::vector<Entry> tree, slots;

    void fill(size_t i, uint32_t& pos, const std::vector<uint32_t>& keys);
    size_t bucket(uint32_t key) const { return (key * 2654435769u) >> shift; }
};

} // namespace study

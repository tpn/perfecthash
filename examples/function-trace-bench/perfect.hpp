// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <PerfectHash/PerfectHashOnlineJit.h>

#include <array>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

class Perfect {
public:
    Perfect(const std::vector<uint32_t>& sortedKeys,
            const std::vector<uint32_t>& hotKeys,
            const std::string& solvesDir = {});

    // 0 First, 1 Global, 2 Subset, 3 Preserve, 4 AOT on the First graph.
    bool available(unsigned variant) const noexcept;
    // Only for known member RVAs. Preserve returns a hot-order slot.
    uint32_t lookup(unsigned variant, uint32_t rva) const noexcept;
    void emit(std::ostream& out) const;
    void describe(std::ostream& out, const std::vector<uint32_t>& hotKeys) const;

private:
    struct Table {
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
            handle{nullptr, PhOnlineJitReleaseTable};
        PH_ONLINE_JIT_TABLE_INFO info{};
        std::array<uint32_t, 2> vertices(uint32_t key) const noexcept;
    };

    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        context{nullptr, PhOnlineJitClose};
    std::array<Table, 4> tables;
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
        assigned{nullptr, PhOnlineJitFreeCudaTableData};
};

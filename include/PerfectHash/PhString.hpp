/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhString.hpp

Abstract:

    C++17 owner for a shared PhString and PhPrefix index.

--*/

#pragma once

#include <PerfectHash/PhString.h>
#include <memory>
#include <string_view>
#include <vector>

namespace perfect_hash {

class PhString {
public:
    using View = std::string_view;
    static constexpr uint32_t Miss = PH_STRING_MISS;

    explicit PhString(const std::vector<View> &Keys);
    PhString(const std::vector<View> &Keys, PCPH_STRING_CREATE_FLAGS Flags);
    ~PhString();

    // All results refer to the order of Keys. Query needs no padding.
    uint32_t Find(View Query) const noexcept;
    uint32_t Longest(View Query) const noexcept;
    uint32_t Shortest(View Query) const noexcept;
    uint32_t LongestScalar(View Query) const noexcept;

    // Same batch contract as the C API, with std::string_view inputs.
    void FindBatch(const View *Queries, size_t Count,
                   uint32_t *Results) const noexcept;
    void LongestBatch(const View *Queries, size_t Count,
                      uint32_t *Results) const noexcept;
    void ShortestBatch(const View *Queries, size_t Count,
                       uint32_t *Results) const noexcept;

    size_t ResidentBytes() const noexcept;
    std::vector<size_t> Offsets(size_t Length) const;
    bool UsesChm() const noexcept;

private:
    std::unique_ptr<PH_STRING_TABLE> Table;
};

using PhPrefix = PhString;

} // namespace perfect_hash

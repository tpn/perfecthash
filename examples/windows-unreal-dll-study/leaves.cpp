// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <utility>

namespace {
template<size_t Index>
__declspec(noinline) unsigned Work()
{
    return unsigned(Index + 1);
}

template<size_t... Index>
constexpr auto Table(std::index_sequence<Index...>)
{
    return std::array{&Work<Index>...};
}
}

// Keep the dispatch itself out of the instrumented translation unit.
extern "C" const auto Leaves = Table(std::make_index_sequence<1024>{});

// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

// The loader registers the compiler's exception directory for each copy.
// Export the addresses to retain the functions and base relocations. The
// benchmark only reads their instructions and unwind records.
#include <cstddef>
#include <utility>

extern "C" __declspec(dllexport) __declspec(noinline)
unsigned UnwindTarget(unsigned value)
{
    return value * 33u;
}

template<std::size_t I>
__declspec(noinline) unsigned caller(unsigned value)
{
    return UnwindTarget(value) + static_cast<unsigned>(I + 1);
}

struct Callers {
    unsigned (*entries[128])(unsigned);
};

template<std::size_t... I>
constexpr Callers functions(std::index_sequence<I...>)
{
    return {{&caller<I>...}};
}

extern "C" {
__declspec(dllexport) Callers UnwindCallers = functions(std::make_index_sequence<128>{});
}

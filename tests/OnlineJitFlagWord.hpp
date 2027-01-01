/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

#pragma once

#include <cstdint>
#include <cstring>

//
// Read a flag word for diagnostics or ABI comparisons without assuming
// which member of the union is active in C++.
//

template<typename T>
inline std::uint32_t
FlagWord(const T &Flags) noexcept
{
    std::uint32_t Word;

    static_assert(sizeof(Flags) == sizeof(Word));
    std::memcpy(&Word, &Flags, sizeof(Word));
    return Word;
}

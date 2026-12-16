// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace bpe {

// Only used for workers that had no current context on entry. Report the
// first driver error even after successful recovery. A failed pop can leave
// its frame bound, or remove it without returning a reliable output value.
template<class Handle, class Pop, class Get, class Clear>
bool restore(Handle owner, Pop pop, Get get, Clear clear) noexcept
{
    Handle popped{};
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (pop(&popped) == 0) {
            return attempt == 0 && popped == owner;
        }
        Handle current{};
        if (get(&current) != 0 || current != owner) {
            return false;
        }
    }
    // Both pops failed and our frame is still current. Best effort only.
    clear(nullptr);
    return false;
}

} // namespace bpe

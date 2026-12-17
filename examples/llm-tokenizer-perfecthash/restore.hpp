// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace bpe {

template<class Handle, class Get>
bool is_current(Handle owner, Get get) noexcept
{
    // A query may itself surface an earlier asynchronous error.
    Handle current{};
    return (get(&current) == 0 || get(&current) == 0) && current == owner;
}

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
        if (!is_current(owner, get)) {
            return false;
        }
    }
    // Both pops failed and our frame is still current. Best effort only.
    clear(nullptr);
    return false;
}

// A failed push may still install its frame. The caller has already
// checked that the worker had no context when the push was attempted.
template<class Handle, class Push, class Pop, class Get, class Clear>
bool borrow(Handle owner, Push push, Pop pop, Get get, Clear clear) noexcept
{
    if (push(owner) == 0) {
        return true;
    }
    if (is_current(owner, get)) {
        restore(owner, pop, get, clear);
    }
    return false;
}

} // namespace bpe

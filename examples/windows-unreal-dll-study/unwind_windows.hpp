// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef _WIN32
#include "unwind.hpp"

#include <memory>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace unwind {

// Own the registered tables until all readers and their histories are gone.
class Native {
    friend class NativeCursor;
    struct State;
    std::unique_ptr<State> state;

public:
    Native(Images& images, bool slabs);
    ~Native();
    uint64_t unmapped() const;
};

class NativeCursor {
    const Native::State& state;
    bool history;
    UNWIND_HISTORY_TABLE cache{};

public:
    NativeCursor(const Native& tables, bool use_history);
    uint32_t operator()(uint64_t pc);
};

} // namespace unwind
#endif

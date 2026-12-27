// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <memory>
#include <vector>

namespace nbuf {

// RawDog emits the function at the start of an executable page. Clang's
// indirect-call type check reads its own metadata at entry - 8, which is
// unmapped here. Exclude only this call to the generated function.
#ifdef __clang__
__attribute__((no_sanitize("function")))
#endif
inline uint32_t invoke_rawdog(PH_ONLINE_JIT_INDEX32_FN fn, uint32_t rva) {
    return fn(rva);
}

// Keep this object alive for every reader of its borrowed entry points.
class Table {
public:
    explicit Table(const std::vector<uint32_t>& keys,
                   const std::vector<uint32_t>& subset = {});

    PH_ONLINE_JIT_TABLE* handle() const { return table_.get(); }
    PH_ONLINE_JIT_INDEX32_FN scalar() const { return scalar_; }
    double compile_us() const { return compile_us_; }
    void batch(const uint32_t* rvas, size_t count, uint32_t* indices) const;

private:
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        context_{nullptr, PhOnlineJitClose};
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table_{nullptr, PhOnlineJitReleaseTable};
    PH_ONLINE_JIT_INDEX32_FN scalar_{};
    double compile_us_{};
};

}  // namespace nbuf

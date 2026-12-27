// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nbuf {

enum class Method { Scalar, Gather, Conflict, Banks, Radix, Sort };

constexpr Method methods[] = {Method::Scalar, Method::Gather, Method::Conflict,
                              Method::Banks, Method::Radix, Method::Sort};
const char *name(Method method);
Method parse_method(const std::string& value);
const char *isa();
bool supported(Method method);

// Single writer. Supply canonical ordinals in [0, keys), with at most
// chunk ordinals per update. Sort may overwrite the input. Keep counters
// fixed until finish() drains pending writes and resets the scratch space.
class Scatter {
public:
    Scatter(Method method, size_t keys, size_t chunk);
    void update(uint32_t *counters, uint32_t *indices, size_t count);
    void finish(uint32_t *counters);

private:
    Method method_;
    size_t keys_, chunk_;
    std::vector<uint32_t> scratch_;
    std::vector<size_t> used_;
};

} // namespace nbuf

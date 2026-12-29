// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

namespace unwind {

struct Range {
    uint32_t begin, end;
};

struct Image {
    uint64_t base = 0;
    std::vector<Range> ranges;
    std::vector<uint32_t> returns;
};

using Images = std::vector<Image>;

int benchmark(int argc, char** argv);

} // namespace unwind

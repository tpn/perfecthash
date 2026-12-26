// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "SampleGraph.hpp"

int main()
{
    // Match the deterministic --self-test keys used to emit the header.
    for (unsigned i = 0; i < 1031; ++i) {
        if (fixedIndex(0x80000000u + i * 37) != i) {
            return 1;
        }
    }
    return 0;
}

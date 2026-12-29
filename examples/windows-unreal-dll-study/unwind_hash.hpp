// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <PerfectHash/PerfectHashOnlineJit.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace unwind {

using Hash = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>;
Hash pilot(const std::vector<uint64_t>& keys);
Hash fast_range(const std::vector<uint32_t>& keys);

} // namespace unwind

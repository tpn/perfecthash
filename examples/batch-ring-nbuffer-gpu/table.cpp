// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "table.hpp"

#include <algorithm>
#include <chrono>
#include <sstream>
#include <stdexcept>

namespace nbuf {

static void check(int32_t status, const char* operation) {
    if (status) {
        std::ostringstream message;
        message << operation << " failed (0x" << std::hex
                << static_cast<uint32_t>(status) << ')';
        throw std::runtime_error(message.str());
    }
}

Table::Table(const std::vector<uint32_t>& keys,
             const std::vector<uint32_t>& subset) {
    if (keys.empty() || keys.size() > UINT32_MAX ||
        !std::is_sorted(keys.begin(), keys.end()) ||
        std::adjacent_find(keys.begin(), keys.end()) != keys.end()) {
        throw std::invalid_argument("expected strictly increasing keys");
    }
    PH_ONLINE_JIT_CONTEXT* ctx = nullptr;
    check(PhOnlineJitOpen(&ctx), "open");
    context_.reset(ctx);
    check(PhOnlineJitSetMaxConcurrency(ctx, 1), "concurrency");
    check(PhOnlineJitSetDeterministicRngSeed(ctx, 50903, 1), "seed");

    auto flags = PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE |
                 PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED;
    if (!subset.empty()) {
        flags |= PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE;
        check(PhOnlineJitSetBestGraphOptions32(
                  ctx, PhOnlineJitBestCoverageLowestCacheLinesForKeysSubset,
                  128, PH_ONLINE_JIT_BEST_GRAPH_FLAG_FIXED_ATTEMPTS,
                  subset.data(), subset.size()), "hot subset");
    }
    PH_ONLINE_JIT_TABLE* raw = nullptr;
    check(PhOnlineJitCreateTable32Ex(ctx, PhOnlineJitHashXorShiftMultiplyRX,
                                     keys.data(), keys.size(), flags, &raw),
          "create FastRange table");
    table_.reset(raw);
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    check(PhOnlineJitCompileTableEx(
              ctx, raw, PhOnlineJitBackendRawDogJit, 16, PhOnlineJitMaxIsaAuto,
              PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH, nullptr, nullptr),
          "compile RawDog x16 (requires AVX2 or AVX-512F on x86-64)");
    compile_us_ = std::chrono::duration<double, std::micro>(
                      Clock::now() - start).count();
    check(PhOnlineJitGetScalarIndex32Function(raw, &scalar_), "scalar entry");

    // A valid index is insufficient. Every build must preserve every ordinal.
    std::vector<uint32_t> indices(keys.size());
    batch(keys.data(), keys.size(), indices.data());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (indices[i] != i || invoke_rawdog(scalar_, keys[i]) != i) {
            throw std::runtime_error("RawDog ordinal mismatch");
        }
    }
}

void Table::batch(const uint32_t* rvas, size_t count, uint32_t* indices) const {
    check(PhOnlineJitIndex32Batch(handle(), rvas, count, indices), "batch");
}

}  // namespace nbuf

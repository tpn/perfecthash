// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "lookup.hpp"
#include <algorithm>
#include <chrono>
#include <sstream>
#include <stdexcept>

namespace study {

static void check(int32_t status, const char* operation) {
    if (status != 0) {
        std::ostringstream out;
        out << operation << " failed with 0x" << std::hex
            << static_cast<uint32_t>(status);
        throw std::runtime_error(out.str());
    }
}

void Table::fill(size_t i, uint32_t& pos, const std::vector<uint32_t>& keys) {
    if (i <= count) {
        fill(i * 2, pos, keys);
        tree[i] = {keys[pos], pos};
        ++pos;
        fill(i * 2 + 1, pos, keys);
    }
}

Table::Table(const std::vector<uint32_t>& keys, const std::string& method,
             const std::vector<uint32_t>& subset, unsigned attempts, bool gpu)
    : count(static_cast<uint32_t>(keys.size())) {
    const bool preserve = method == "ph-preserve-order";
    const bool weighted = method == "ph-phase-switched" || method == "ph-whole-subset";
    const bool automatic = method == "ph-ring-batch";
    const bool batch = automatic || method == "ph-ring-batch-x16";
    if (keys.empty() || keys.size() > UINT32_MAX / 2 ||
        (!preserve && (!std::is_sorted(keys.begin(), keys.end()) ||
         std::adjacent_find(keys.begin(), keys.end()) != keys.end()))) {
        throw std::invalid_argument("Invalid key domain");
    }
    if (weighted == subset.empty() || !std::is_sorted(subset.begin(), subset.end()) ||
        (weighted && !std::includes(keys.begin(), keys.end(), subset.begin(), subset.end()))) {
        throw std::invalid_argument("Expected a sorted, nonempty subset for subset searches only");
    }

    if (method == "bsearch-branchless" || method == "bsearch-inline") {
        sorted = keys;
        return;
    }
    if (method == "bsearch-eytzinger") {
        tree.resize(keys.size() + 1);
        uint32_t pos = 0;
        fill(1, pos, keys);
        return;
    }
    if (method == "hash-open-addr") {
        size_t size = 1;
        while (size < keys.size() * 2) {
            size *= 2;
            --shift;
        }
        slots.resize(size);
        for (uint32_t i = 0; i < count; ++i) {
            size_t pos = bucket(keys[i]);
            while (slots[pos].ordinal != UINT32_MAX) {
                pos = (pos + 1) & (size - 1);
            }
            slots[pos] = {keys[i], i};
        }
        return;
    }
    const bool global = method == "ph-global-best";
    const bool l1 = method == "ph-fastrange-l1";
    const bool l2 = method == "ph-fastrange-l2";
    const bool large = method == "ph-large-pages";
    if (!preserve && !weighted && !batch && !global && !l1 && !l2 && !large &&
        method != "ph-first") {
        throw std::invalid_argument("Unknown method " + method);
    }

    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
        throw std::runtime_error("PerfectHash OnlineJit ABI mismatch");
    }
    PH_ONLINE_JIT_CONTEXT* ctx = nullptr;
    check(PhOnlineJitOpen(&ctx), "Open");
    context.reset(ctx);
    check(PhOnlineJitSetMaxConcurrency(ctx, 1), "Concurrency");
    check(PhOnlineJitSetDeterministicRngSeed(ctx, 50903, 1), "Seed");
    PH_ONLINE_JIT_CREATE_FLAGS flags{};
    flags.PreserveKeyOrder = preserve;
    flags.KeysAreSorted = !preserve;
    if (gpu) {
        flags.CudaSolve = 1;
        check(PhOnlineJitSetCudaSolveOptions(ctx, 0, 1, attempts), "CUDA options");
    } else {
        // Isolate explicit page advice from the automatic 2 MiB policy.
        flags.LargePages = large;
        flags.DisableLargePages = !large;
    }
    if (l1 || l2) {
        check(PhOnlineJitSetFastRangeOptions(ctx, 0, 0, l1 ?
              PhOnlineJitFastRangePresetL1 : PhOnlineJitFastRangePresetL2),
              "FastRange preset");
    } else {
        flags.Bipartite = 1;
    }
    if (weighted || global) {
        PH_ONLINE_JIT_BEST_GRAPH_FLAGS best{};
        best.FixedAttempts = 1;
        check(PhOnlineJitSetBestGraphOptions32(
                  ctx, weighted ? PhOnlineJitBestCoverageLowestCacheLinesForKeysSubset
                                : PhOnlineJitBestCoverageLowestEndpointUsedCacheLines,
                  attempts, &best, subset.data(), subset.size()), "Best graph");
    }

    using Clock = std::chrono::steady_clock;
    PH_ONLINE_JIT_TABLE* raw = nullptr;
    auto start = Clock::now();
    check(PhOnlineJitCreateTable32Ex(ctx, PhOnlineJitHashXorShiftMultiplyRX,
          keys.data(), keys.size(), &flags, &raw), "Create table");
    solveMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    table.reset(raw);
    check(PhOnlineJitGetTableInfo(raw, &info), "Table info");
    check(PhOnlineJitGetTableMetrics(raw, &metrics), "Metrics");
    if (metrics.AlgorithmId != (gpu ? 2u : 1u) || metrics.NumberOfKeys != count) {
        throw std::runtime_error("Unexpected solver or domain");
    }

    // Logical x16 can span multiple vectors (NEON or AVX2). Only
    // automatic mode tries a smaller batch. Never retry at width one.
    PH_ONLINE_JIT_COMPILE_FLAGS compile{};
    compile.StrictVectorWidth = 1;
    lanes = batch ? 16 : 1;
    for (;;) {
        uint32_t width = 0;
        auto status = PhOnlineJitCompileTableEx(ctx, raw, PhOnlineJitBackendRawDogJit,
            lanes, PhOnlineJitMaxIsaAuto, &compile, nullptr, &width);
        constexpr uint32_t unimplemented = 0xE0040230u;
        if (automatic && static_cast<uint32_t>(status) == unimplemented && lanes > 4) {
            lanes /= 2;
            continue;
        }
        check(status, "RawDog compile");
        if (width != lanes) {
            throw std::runtime_error("Unexpected RawDog width");
        }
        break;
    }
    check(PhOnlineJitGetScalarIndex32Function(raw, &scalar), "RawDog scalar");
}

// RawDog emits machine code without Clang's function type prefix.
#if defined(__clang__)
__attribute__((no_sanitize("function")))
#endif
uint32_t Table::index(uint32_t key) const {
    if (scalar) {
        return scalar(key);
    }
    if (!sorted.empty()) {
        uint32_t base = 0;
        for (uint32_t n = count; n > 1; n -= n / 2) {
            const uint32_t mid = base + n / 2;
#if defined(__x86_64__) && !defined(_MSC_VER)
            // Clang may turn the conditional expression into a branch.
            __asm__("cmp{l %1, %2| %2, %1}\n\t"
                    "cmovae{l %3, %0| %0, %3}"
                    : "+r"(base) : "r"(sorted[mid]), "r"(key), "r"(mid) : "cc");
#else
            base = sorted[mid] <= key ? mid : base;
#endif
        }
        return sorted[base] == key ? base : UINT32_MAX;
    }
    if (!tree.empty()) {
        size_t i = 1;
        while (i <= count) {
            i = i * 2 + (tree[i].key < key);
        }
        // The last left turn leads to the lower bound.
        while (i & 1) {
            i >>= 1;
        }
        const auto& entry = tree[i >> 1];
        return entry.key == key ? entry.ordinal : UINT32_MAX;
    }
    size_t pos = bucket(key);
    while (slots[pos].ordinal != UINT32_MAX && slots[pos].key != key) {
        pos = (pos + 1) & (slots.size() - 1);
    }
    return slots[pos].ordinal;
}

std::vector<uint32_t> Table::permutation(const std::vector<uint32_t>& keys) const {
    if (keys.size() != count) {
        throw std::invalid_argument("Wrong permutation length");
    }
    std::vector<uint32_t> result(count);
    std::vector<bool> used(count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t slot = index(keys[i]);
        if (slot >= count || used[slot]) {
            throw std::runtime_error("Invalid scalar permutation");
        }
        result[i] = slot;
        used[slot] = true;
    }
    if (lanes > 1) {
        std::vector<uint32_t> batch(count);
        check(PhOnlineJitIndex32Batch(table.get(), keys.data(), count, batch.data()),
              "Verify batch");
        if (result != batch) {
            throw std::runtime_error("Scalar and SIMD permutations differ");
        }
    }
    return result;
}

void Table::scatter(const uint32_t* keys, size_t n, uint32_t* counts) const {
    // Coalesce duplicate indices in a small, half-full hash table. Only
    // the consumer writes counts, so each distinct key costs one plain RMW.
    while (n) {
        alignas(64) uint32_t indices[64];
        const size_t size = std::min<size_t>(64, n);
        check(PhOnlineJitIndex32Batch(table.get(), keys, size, indices), "Batch");
        uint32_t tags[128];
        uint8_t sums[128]{}, used[64];
        size_t distinct = 0;
        for (size_t i = 0; i < size; ++i) {
            const uint32_t slot = indices[i];
            if (slot >= count) {
                throw std::runtime_error("batch index outside counter array");
            }
            uint32_t h = (slot * 2654435769u) >> 25;
            while (sums[h] && tags[h] != slot) {
                h = (h + 1) & 127;
            }
            if (!sums[h]++) {
                tags[h] = slot;
                used[distinct++] = static_cast<uint8_t>(h);
            }
        }
        for (size_t i = 0; i < distinct; ++i) {
            counts[tags[used[i]]] += sums[used[i]];
        }
        keys += size;
        n -= size;
    }
}

} // namespace study

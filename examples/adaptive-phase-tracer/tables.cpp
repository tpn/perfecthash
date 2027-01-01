// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "tables.hpp"

#include <algorithm>
#include <functional>
#include <sstream>
#include <stdexcept>

namespace adaptive {

Table::~Table()
{
    PhOnlineJitReleaseTable(handle);
    PhOnlineJitClose(context);
}

static void check(int32_t status, const char *operation)
{
    if (status != 0) {
        std::ostringstream message;
        message << operation << " failed with 0x" << std::hex << uint32_t(status);
        throw std::runtime_error(message.str());
    }
}

std::unique_ptr<Table> build(const Keys &keys, Mode mode, const Keys &subset,
                             unsigned attempts, const Seeds *cached)
{
    auto sortedUnique = [](const Keys &list) {
        return std::adjacent_find(list.begin(), list.end(),
                                  std::greater_equal<uint32_t>()) == list.end();
    };
    if (keys.empty() || !attempts || !sortedUnique(keys) ||
        (mode == Mode::Subset) != !subset.empty() || !sortedUnique(subset) ||
        !std::includes(keys.begin(), keys.end(), subset.begin(), subset.end())) {
        throw std::runtime_error("invalid key domain, subset or search budget");
    }

    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
        throw std::runtime_error("PerfectHash OnlineJit ABI mismatch");
    }
    auto table = std::make_unique<Table>();
    check(PhOnlineJitOpen(&table->context), "open");
    auto *ctx = table->context;
    check(PhOnlineJitSetMaxConcurrency(ctx, 1), "worker count");
    check(PhOnlineJitSetDeterministicRngSeed(ctx, 50903, 1), "RNG seed");
    if (mode == Mode::Subset) {
        check(PhOnlineJitSetFastRangeOptions(ctx, 0, 0,
              PhOnlineJitFastRangePresetL1), "L1 preset");
    }
    if (cached) {
        // Multipliers override whole words. Seed3 overrides individual
        // bytes. Zero leaves a draw intact, so set bit 5 of each byte
        // before the XorShiftMultiplyRX mask strips it back to five bits.
        auto pinned = cached->words;
        if (!pinned[0] || !pinned[1]) {
            throw std::runtime_error("cannot pin a zero multiplier");
        }
        pinned[2] |= 0x20202020u;
        check(PhOnlineJitSetCreateSeeds(ctx, pinned.data(), 3), "pin seeds");
        check(PhOnlineJitSetMaxSolveAttempts(ctx, 1), "one reconstruction");
    } else if (mode == Mode::First) {
        check(PhOnlineJitSetMaxSolveAttempts(ctx, attempts), "attempt limit");
    } else {
        auto score = mode == Mode::Subset
            ? PhOnlineJitBestCoverageLowestEndpointUsedCacheLines
            : PhOnlineJitBestCoverageHighestHardwareLocalityScore;
        PH_ONLINE_JIT_BEST_GRAPH_FLAGS best{};
        best.FixedAttempts = 1;
        check(PhOnlineJitSetBestGraphOptions32(ctx, score, attempts, &best,
              subset.empty() ? nullptr : subset.data(), subset.size()),
              "best graph options");
    }

    PH_ONLINE_JIT_CREATE_FLAGS flags{};
    flags.SortKeys = 1;
    flags.FastRange = 1;
    check(PhOnlineJitCreateTable32Ex(ctx, PhOnlineJitHashXorShiftMultiplyRX,
          keys.data(), keys.size(), &flags, &table->handle), "create");

    // The public descriptor exposes both bank sizes, also on CPU-only builds.
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR layout{};
    layout.SizeOfStruct = sizeof(layout);
    check(PhOnlineJitGetCudaTableDescriptor(table->handle, &layout), "layout");
    const auto &info = layout.Info;
    table->seeds = {{info.Seed1, info.Seed2, info.Seed3}, layout.SecondOffset,
                    info.NumberOfTableElements};
    PH_ONLINE_JIT_TABLE_METRICS metrics{};
    check(PhOnlineJitGetTableMetrics(table->handle, &metrics), "metrics");
    table->attempts = metrics.NumberOfAttempts;
    if (cached && (table->attempts != 1 ||
                   cached->words != table->seeds.words ||
                   cached->secondOffset != table->seeds.secondOffset ||
                   cached->elements != table->seeds.elements)) {
        throw std::runtime_error("cached graph differs on reconstruction");
    }

    check(PhOnlineJitCompileTable(ctx, table->handle, PhOnlineJitBackendRawDogJit,
          1, PhOnlineJitMaxIsaAuto), "compile RawDog");
    check(PhOnlineJitGetScalarIndex32Function(table->handle, &table->fn),
          "get scalar entry");
    for (size_t i = 0; i < keys.size(); ++i) {
        if (table->fn(keys[i]) != i) {
            throw std::runtime_error("RawDog changed a key ordinal");
        }
    }
    return table;
}

} // namespace adaptive

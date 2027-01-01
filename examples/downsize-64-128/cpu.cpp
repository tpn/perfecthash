// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "workload.hpp"
#include <memory>
#ifdef PH_BENCH_ABSL
#include <absl/container/flat_hash_map.h>
#define XXH_INLINE_ALL
#include <xxhash.h>
#endif

namespace bench {
using Owner = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                              decltype(&PhOnlineJitReleaseTable)>;
constexpr auto hash = PhOnlineJitHashMultiplyShiftRX;

uint64_t index_bytes(PH_ONLINE_JIT_TABLE *table) {
    PH_ONLINE_JIT_TABLE_METRICS metrics{};
    metrics.SizeOfStruct = sizeof(metrics);
    check(PhOnlineJitGetTableMetrics(table, &metrics));
    return metrics.TableDataSizeInBytes;
}

constexpr uint32_t too_many_elements = 0xE0040083u;
constexpr uint32_t too_many_keys = 0xE0040202u;
constexpr uint32_t too_many_edges = 0xE0040314u;
constexpr uint32_t too_many_vertices = 0xE0040315u;

struct Trial {
    const char *method;
    PH_DOWNSIZE_PLAN128 plan;
    uint64_t build_ns, pass_ns, bytes;
};

Trial wide(PH_ONLINE_JIT_CONTEXT *context, const Input &input, bool pilot) {
    const auto &keys = input.keys;
    const auto &queries = input.queries;
    std::vector<uint32_t> result(queries.size());
    PH_DOWNSIZE_PLAN128 plan{};
    PH_ONLINE_JIT_TABLE *table = nullptr;
    PH_ONLINE_JIT_CREATE_FLAGS flags{};
    flags.CompactPilot = pilot;
    const auto method = pilot ? "Pilot128" : "CHM128";
    auto start = Clock::now();
    const auto status = PhOnlineJitCreateTable128Ex(
        context, hash, keys.data(), keys.size(), &flags, &table);
    Owner owner(table, PhOnlineJitReleaseTable);
    if (uint32_t(status) == too_many_elements ||
        uint32_t(status) == too_many_keys ||
        uint32_t(status) == too_many_edges ||
        uint32_t(status) == too_many_vertices) {
        std::cerr << input.family << ": " << method
                  << " capacity exceeded, skipping this index\n";
        return {};
    }
    if (status == PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED) {
        std::cerr << input.family << ": " << method
                  << " projection exhausted, skipping this index\n";
        return {};
    }
    check(status);
    check(PhOnlineJitCompileTable(context, table, PhOnlineJitBackendRawDogJit,
                                  1, PhOnlineJitMaxIsaAuto));
    std::vector<uint32_t> rows(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        uint32_t slot;
        check(PhOnlineJitFind128(table, keys[i], &slot));
        rows.at(slot) = uint32_t(i);
    }
    const auto build_ns = elapsed(start);
    const auto pass_ns = median_pass([&] {
        check(PhOnlineJitFind128Batch(table, queries.data(), queries.size(),
                                       result.data()));
        for (auto &slot : result) {
            if (slot != UINT32_MAX) {
                slot = rows[slot];
            }
        }
    });
    verify(input, method, result);
    check(PhOnlineJitGetDownsizePlan128(table, &plan));
    return {method, plan, build_ns, pass_ns,
            index_bytes(table) + 20 * keys.size()};
}

// Tables and payloads have been released. The optional standalone sample
// cannot warm the input for another method or change the measured plan.
void report_wide(PH_ONLINE_JIT_CONTEXT *context, const Input &input,
                 const Trial &trial) {
    if (!trial.method) {
        return;
    }
    PH_DOWNSIZE_PLAN128 plan{};
    const auto start = Clock::now();
    const auto status = PhDownsizeKeys128(context, input.keys.data(),
                                          input.keys.size(),
                                          trial.plan.OutputBits, &plan, nullptr);
    const auto plan_ns = elapsed(start);
    if (status != 0) {
        std::cerr << input.family << ": " << trial.method
                  << " standalone planning unavailable (" << status << ")\n";
    }
    write_row(input, trial.method, trial.plan, status == 0 ? plan_ns : 0,
              trial.build_ns, trial.pass_ns, trial.bytes);
}

void narrow(PH_ONLINE_JIT_CONTEXT *context, const Input &input, bool pilot) {
    std::vector<uint64_t> keys, probes;
    for (const auto &key : input.keys) {
        keys.push_back(key.Low);
    }
    for (const auto &key : input.queries) {
        probes.push_back(key.Low);
    }
    std::vector<uint32_t> result(probes.size());
    PH_ONLINE_JIT_TABLE *table = nullptr;
    PH_ONLINE_JIT_CREATE_FLAGS flags{};
    flags.CompactPilot = pilot;
    auto start = Clock::now();
    check(PhOnlineJitCreateTable64Ex(context, hash, keys.data(), keys.size(),
                                      &flags, &table));
    Owner owner(table, PhOnlineJitReleaseTable);
    check(PhOnlineJitCompileTable(context, table, PhOnlineJitBackendRawDogJit,
                                  1, PhOnlineJitMaxIsaAuto));
    std::vector<uint32_t> rows(keys.size());
    std::vector<uint64_t> ordered(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        uint32_t slot;
        check(PhOnlineJitIndex64(table, keys[i], &slot));
        rows.at(slot) = uint32_t(i);
        ordered.at(slot) = keys[i];
    }
    const auto build_ns = elapsed(start);
    const auto pass_ns = median_pass([&] {
        check(PhOnlineJitIndex64Batch(table, probes.data(), probes.size(),
                                       result.data()));
        for (size_t i = 0; i < result.size(); ++i) {
            auto slot = result[i];
            result[i] = slot < ordered.size() && ordered[slot] == probes[i] ?
                        rows[slot] : UINT32_MAX;
        }
    });
    PH_ONLINE_JIT_TABLE_INFO info{};
    check(PhOnlineJitGetTableInfo(table, &info));
    PH_DOWNSIZE_PLAN128 plan{};
    plan.Mask.Low = pilot ? UINT64_MAX : info.DownsizeBitmap;
    report(input, pilot ? "Pilot64" : "CHM64", plan, 0, build_ns, pass_ns,
           index_bytes(table) + 12 * keys.size(), result);
}

#ifdef PH_BENCH_ABSL
struct Hash {
    size_t operator()(const Key &key) const {
        return XXH3_64bits(&key, sizeof(key));
    }
};
struct Equal {
    bool operator()(const Key &a, const Key &b) const {
        return a.Low == b.Low && a.High == b.High;
    }
};

void abseil(const Input &input) {
    std::vector<uint32_t> result(input.queries.size());
    auto start = Clock::now();
    absl::flat_hash_map<Key, uint32_t, Hash, Equal> map;
    map.reserve(input.keys.size());
    for (size_t i = 0; i < input.keys.size(); ++i) {
        map.emplace(input.keys[i], uint32_t(i));
    }
    const auto build_ns = elapsed(start);
    const auto pass_ns = median_pass([&] {
        for (size_t i = 0; i < input.queries.size(); ++i) {
            auto it = map.find(input.queries[i]);
            result[i] = it == map.end() ? UINT32_MAX : it->second;
        }
    });
    const auto bytes = map.capacity() * (sizeof(decltype(map)::value_type) + 1);
    report(input, "AbseilXXH3", {}, 0, build_ns, pass_ns, bytes, result);
}
#endif
} // namespace bench

int main(int argc, char **argv) try {
    using namespace bench;
    PH_ONLINE_JIT_CONTEXT *context = nullptr;
    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
        throw std::runtime_error("OnlineJit ABI mismatch");
    }
    check(PhOnlineJitOpen(&context));
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        owner(context, PhOnlineJitClose);
    check(PhOnlineJitSetMaxConcurrency(context, 1));
    check(PhOnlineJitSetDeterministicRngSeed(context, 123, 1));
    auto warm = make_input("prefix", 4096);
    warm.family = "warmup";
    narrow(context, warm, true);
    narrow(context, warm, false);
    if (!wide(context, warm, false).method || !wide(context, warm, true).method) {
        throw std::runtime_error("wide warmup failed");
    }
#ifdef PH_BENCH_ABSL
    abseil(warm);
#endif
    header();
    for (const auto &family : {"prefix", "ipv6", "uuid4", "uuid7",
                               "runs2", "runs4", "runs8", "runs15", "symbols"}) {
        const bool symbols = std::string(family) == "symbols";
        if (symbols && argc < 2) {
            continue;
        }
        auto input = make_input(family, 32768, symbols ? argv[1] : nullptr);
        if (input.family == "prefix") {
            narrow(context, input, true);
            narrow(context, input, false);
        }
        const auto chm = wide(context, input, false);
        const auto pilot = wide(context, input, true);
#ifdef PH_BENCH_ABSL
        abseil(input);
#endif
        report_wide(context, input, chm);
        report_wide(context, input, pilot);
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}

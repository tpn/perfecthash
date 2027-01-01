// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "perfect.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace {

void check(int32_t status, const char* operation) {
    if (status != 0) {
        std::ostringstream message;
        message << operation << " failed (0x" << std::hex
                << static_cast<uint32_t>(status) << ')';
        throw std::runtime_error(message.str());
    }
}

struct Graph {
    uint64_t vertices;
    uint32_t seeds[3];
};

void readGraphs(const std::string& dir, const std::vector<uint32_t>& hotKeys,
                Graph& global, Graph& subset) {
    std::ifstream input(dir + "/graphs.txt");
    for (auto graph : {&global, &subset}) {
        if (!(input >> graph->vertices >> graph->seeds[0] >> graph->seeds[1]
                    >> graph->seeds[2])) {
            throw std::runtime_error("Missing or invalid graphs.txt");
        }
    }
    for (auto key : hotKeys) {
        uint32_t expected;
        if (!(input >> expected) || key != expected) {
            throw std::runtime_error("Training RVA set or frequency order changed");
        }
    }
    if (!(input >> std::ws).eof()) {
        throw std::runtime_error("Unexpected extra data in graphs.txt");
    }
}

}  // namespace

Perfect::Perfect(const std::vector<uint32_t>& sortedKeys,
                 const std::vector<uint32_t>& hotKeys,
                 const std::string& solvesDir) {
    Graph global{}, subset{};
    if (!solvesDir.empty()) {
        readGraphs(solvesDir, hotKeys, global, subset);
    }

    PH_ONLINE_JIT_CONTEXT* ctx = nullptr;
    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
        throw std::runtime_error("OnlineJit ABI mismatch");
    }
    check(PhOnlineJitOpen(&ctx), "Open");
    context.reset(ctx);
    check(PhOnlineJitSetMaxConcurrency(ctx, 1), "Concurrency");
    check(PhOnlineJitSetDeterministicRngSeed(ctx, 50903, 1), "RNG seed");

    // Build the two sorted tables before switching the context to L1.
    for (unsigned i = 0; i < tables.size(); ++i) {
        if (solvesDir.empty() && (i == 1 || i == 2)) {
            continue;
        }
        const bool preserve = i == 3;
        const auto& keys = preserve ? hotKeys : sortedKeys;
        PH_ONLINE_JIT_CREATE_FLAGS flags{};
        flags.FastRange = 1;
        flags.PreserveKeyOrder = preserve;
        flags.KeysAreSorted = !preserve;
        if (i >= 2) {
            check(PhOnlineJitSetFastRangeOptions(
                      ctx, 0, 0, PhOnlineJitFastRangePresetL1), "L1 banks");
            flags.CacheSkew = 1;
        }
        const auto& graph = i == 1 ? global : subset;
        const bool pinned = i != 0 && !solvesDir.empty();
        if (pinned) {
            check(PhOnlineJitSetMaxSolveAttempts(ctx, 1), "Attempt limit");
            check(PhOnlineJitSetCreateSeeds(ctx, graph.seeds, 3), "Create seeds");
        }

        auto& table = tables[i];
        PH_ONLINE_JIT_TABLE* raw = nullptr;
        check(PhOnlineJitCreateTable32Ex(ctx, PhOnlineJitHashXorShiftMultiplyRX,
                                         keys.data(), keys.size(), &flags, &raw),
              "Create FastRange table");
        table.handle.reset(raw);
        check(PhOnlineJitGetTableInfo(raw, &table.info), "Table info");
        const auto& info = table.info;
        // Only the two middle bytes of Seed3 supply shifts to this hash.
        if (pinned && (info.NumberOfTableElements != graph.vertices ||
                       info.Seed1 != graph.seeds[0] ||
                       info.Seed2 != graph.seeds[1] ||
                       ((info.Seed3 ^ graph.seeds[2]) & 0x00ffff00u))) {
            throw std::runtime_error("Online solve changed the offline graph");
        }
        check(PhOnlineJitCompileTable(ctx, raw, PhOnlineJitBackendRawDogJit,
                                      1, PhOnlineJitMaxIsaAuto), "RawDog scalar");
    }

    // This API copies the host Assigned array and requires no GPU runtime.
    void* data = nullptr;
    check(PhOnlineJitGetCudaTableData(tables[0].handle.get(), &data, nullptr,
                                      nullptr, nullptr), "Copy Assigned");
    assigned.reset(data);
}

bool Perfect::available(unsigned variant) const noexcept {
    return variant == 4 || (variant < tables.size() && tables[variant].handle);
}

std::array<uint32_t, 2> Perfect::Table::vertices(uint32_t key) const noexcept {
    const auto x = (key ^ (key >> ((info.Seed3 >> 8) & 31))) * info.Seed1;
    const auto y = (key ^ (key >> ((info.Seed3 >> 16) & 31))) * info.Seed2;
    // For FastRange the hash mask holds the second bank's element count.
    const uint64_t second = info.HashMask;
    const uint64_t first = info.NumberOfTableElements - second;
    return {static_cast<uint32_t>((x * first) >> 32),
            static_cast<uint32_t>(first + ((y * second) >> 32))};
}

uint32_t Perfect::lookup(unsigned variant, uint32_t rva) const noexcept {
    if (variant == 4) {
        // Ahead-of-time C++ implementation of the same two-probe scalar.
        const auto& first = tables[0];
        const auto v = first.vertices(rva);
        uint32_t sum;
        if (first.info.AssignedElementSizeInBytes == 2) {
            const auto data = static_cast<const uint16_t*>(assigned.get());
            sum = data[v[0]] + data[v[1]];
        } else {
            const auto data = static_cast<const uint32_t*>(assigned.get());
            sum = data[v[0]] + data[v[1]];
        }
        return sum & first.info.IndexMask;
    }

    uint32_t slot;
    return PhOnlineJitIndex32(tables[variant].handle.get(), rva, &slot) == 0
        ? slot : UINT32_MAX;
}

void Perfect::describe(std::ostream& out,
                       const std::vector<uint32_t>& hotKeys) const {
    for (unsigned i = 0; i < tables.size(); ++i) {
        if (!available(i)) {
            continue;
        }
        const auto& table = tables[i];
        const auto& info = table.info;
        const auto bytes = info.AssignedElementSizeInBytes;
        const auto first = info.NumberOfTableElements - info.HashMask;
        auto lines = [&](size_t count) {
            std::unordered_set<uint64_t> used;
            for (size_t j = 0; j < count; ++j) {
                for (auto vertex : table.vertices(hotKeys[j])) {
                    used.insert(uint64_t(vertex) * bytes / 64);
                }
            }
            return used.size();
        };
        out << "RawDog[" << i << "] banks=" << first << '+' << info.HashMask
            << " width=" << bytes << " offset_mod_4096=" << first * bytes % 4096
            << " assigned_lines_top16=" << lines(std::min<size_t>(16, hotKeys.size()));
        for (auto percent : {1u, 5u, 10u}) {
            out << " top" << percent << "%="
                << lines((hotKeys.size() * percent + 99) / 100);
        }
        out << '\n';
    }
}

// A second build can bake this particular graph into the executable.
void Perfect::emit(std::ostream& out) const {
    const auto& info = tables[0].info;
    const bool small = info.AssignedElementSizeInBytes == 2;
    const auto second = info.HashMask;
    const auto first = info.NumberOfTableElements - second;
    out << "// Copyright (c) 2026 PerfectHash contributors\n"
           "// SPDX-License-Identifier: Apache-2.0\n"
           "#pragma once\n#include <cstdint>\n"
           "inline uint32_t fixedIndex(uint32_t key) {\n"
           "    alignas(64) static constexpr "
        << (small ? "uint16_t" : "uint32_t") << " data[] = {";
    for (size_t i = 0; i < info.NumberOfTableElements; ++i) {
        if (i % 8 == 0) {
            out << "\n        ";
        }
        out << (small ? static_cast<const uint16_t*>(assigned.get())[i]
                      : static_cast<const uint32_t*>(assigned.get())[i]) << "u,";
    }
    out << "\n    };\n";
    auto probe = [&](char id, uint32_t shift, uint32_t seed, uint64_t size) {
        out << "    uint32_t " << id << " = (key ^ (key >> " << (shift & 31u)
            << ")) * " << seed << "u;\n"
            << "    " << id << " = uint32_t((" << id << " * " << size
            << "ull) >> 32);\n";
    };
    probe('x', info.Seed3 >> 8, info.Seed1, first);
    probe('y', info.Seed3 >> 16, info.Seed2, second);
    out << "    return (data[x] + data[" << first << "u + y]) & "
        << info.IndexMask << "u;\n}\n";
}

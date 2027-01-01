// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "router.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>

using namespace hft;

// Export one solution, its full original keys in slot order, and independent
// scalar C results. The simulation has no dependency on the solver library.
static PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR
emit(std::ostream& out, const Keys& keys, const Keys& queries,
     PH_ONLINE_JIT_HASH_FUNCTION hash, bool wide, double first, double second) {
    PH_ONLINE_JIT_CONTEXT* ctx = nullptr;
    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
        throw std::runtime_error("OnlineJit ABI mismatch");
    }
    check(PhOnlineJitOpen(&ctx), "open");
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        context(ctx, PhOnlineJitClose);
    check(PhOnlineJitSetMaxConcurrency(ctx, 1), "concurrency");
    check(PhOnlineJitSetDeterministicRngSeed(ctx, wide ? 903 : 123, 1), "seed");
    check(PhOnlineJitSetFastRangeOptions(ctx, first, second, 0), "banks");
    const bool fast = first != 0;
    PH_ONLINE_JIT_CREATE_FLAGS flags{};
    flags.Bipartite = 1;
    flags.NoAssigned16 = wide;
    PH_ONLINE_JIT_TABLE* t = nullptr;
    check(PhOnlineJitCreateTable64Ex(ctx, hash, keys.data(), keys.size(),
                                    &flags, &t), "solve");
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(t, PhOnlineJitReleaseTable);

    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d{};
    d.SizeOfStruct = sizeof(d);
    check(PhOnlineJitGetCudaTableDescriptor(t, &d), "descriptor");
    const auto& info = d.Info;
    const auto m1 = d.SecondOffset;
    const auto m2 = info.HashMask + (fast ? 0u : 1u);
    PH_ONLINE_JIT_CREATE_FLAGS expected{};
    expected.Bipartite = 1;
    expected.FastRange = fast;
    if (d.HashAbiVersion != PH_ONLINE_JIT_HASH_ABI_VERSION ||
        std::memcmp(&d.Flags, &expected, sizeof(expected)) != 0 ||
        info.HashFunctionId != hash || info.NumberOfKeys != keys.size() ||
        info.OriginalKeySizeInBytes != 8 || !info.DownsizeBitmap ||
        std::uint64_t(m1) + m2 != info.NumberOfTableElements ||
        fast != (m1 != m2) || m1 > 16384 || m2 > 32768 || keys.size() > 16384) {
        throw std::runtime_error("unsupported reload descriptor");
    }
    void* data = nullptr;
    std::size_t bytes = 0, count = 0;
    std::uint32_t width = 0;
    check(PhOnlineJitGetCudaTableData(t, &data, &bytes, &width, &count), "export");
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
        owner(data, PhOnlineJitFreeCudaTableData);
    if (width != (wide ? 4u : 2u) || count != info.NumberOfTableElements ||
        bytes != count * width || bytes != d.TableDataSizeInBytes) {
        throw std::runtime_error("invalid assigned data");
    }
    const auto mode = info.HashFunctionId | (fast ? 8u : 0u) | (wide ? 0u : 16u);
    out << std::hex << mode << ' ' << keys.size() << ' ' << info.IndexMask
        << ' ' << info.Seed1 << ' ' << info.Seed2 << ' ' << info.Seed3
        << ' ' << info.Seed4 << ' ' << info.Seed5 << ' ' << m1 << ' ' << m2
        << ' ' << info.DownsizeBitmap << ' ' << queries.size() << '\n';
    for (std::size_t i = 0; i < count; ++i) {
        const auto value = wide ? static_cast<std::uint32_t*>(data)[i]
                                : static_cast<std::uint16_t*>(data)[i];
        out << (value & info.IndexMask) << '\n';
    }
    auto index = [&](Key key) {
        Book slot;
        check(PhOnlineJitIndex64(t, key, &slot), "C index");
        return slot;
    };
    Keys tags(keys.size());
    std::vector<bool> used(keys.size());
    for (Key key : keys) {
        const auto slot = index(key);
        if (slot >= keys.size() || used[slot]) throw std::runtime_error("bad slot");
        tags[slot] = key;
        used[slot] = true;
    }
    for (Key tag : tags) out << tag << '\n';
    auto sorted = keys;
    std::sort(sorted.begin(), sorted.end());
    for (Key key : queries) {
        const auto slot = index(key);
        const bool hit = std::binary_search(sorted.begin(), sorted.end(), key);
        if (hit != (slot < tags.size() && tags[slot] == key)) {
            throw std::runtime_error("C membership mismatch");
        }
        out << key << ' ' << slot << ' ' << hit << '\n';
    }
    std::cout << "mode=" << mode << " N=" << keys.size() << " banks=" << m1
              << ',' << m2 << " seed1=" << info.Seed1 << " bitmap=" << std::hex
              << info.DownsizeBitmap << std::dec << '\n';
    return d;
}

static Keys probes(const Keys& keys, const Keys& other) {
    Keys queries = keys;
    for (Key key : keys) queries.push_back(key ^ (Key{1} << 63));
    queries.push_back(0);
    queries.push_back(UINT64_MAX);
    queries.push_back(Key{1} << 63);
    for (unsigned i = 0; queries.size() < 25000; ++i) {
        queries.push_back(i % 2 ? other[i] : i * UINT64_C(0x9e3779b97f4a7c15));
    }
    return queries;
}

int main() try {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open("reload.txt");
    const auto a = directory(false);
    auto b = a;
    for (unsigned i = 1; i < b.size(); i += 2) b[i] ^= Key{'A' ^ ' '} << 32;
    const auto hash = PhOnlineJitHashMultiplyXorShiftMultiplyRX;
    const auto x = emit(out, a, probes(a, b), hash, false, 0.60, 2.0);
    const auto y = emit(out, b, probes(b, a), hash, true, 0.44, 2.50);
    if (x.SecondOffset == y.SecondOffset || x.Info.HashMask == y.Info.HashMask ||
        x.Info.Seed1 == y.Info.Seed1 || x.Info.Seed2 == y.Info.Seed2 ||
        ((x.Info.Seed3 ^ y.Info.Seed3) & 0x1f00u) == 0 ||
        ((x.Info.Seed3 ^ y.Info.Seed3) & 0x1f0000u) == 0 ||
        x.Info.Seed4 == y.Info.Seed4 || x.Info.Seed5 == y.Info.Seed5 ||
        x.Info.DownsizeBitmap == y.Info.DownsizeBitmap) {
        throw std::runtime_error("ineffective reload fixture");
    }

    // Smaller images exercise every hash and both reductions. Include key
    // zero and vary both ends of the bitmap, including bit 63.
    Keys small, queries;
    for (unsigned i = 0; i < 1039; ++i) {
        const auto key = (Key(i & 1) << 63) | (i >> 1);
        small.push_back(key);
        queries.push_back(key);
        queries.push_back(key ^ (Key{1} << 40));
        queries.push_back(i * UINT64_C(0x9e3779b97f4a7c15));
    }
    for (unsigned h = 0; h < 6; ++h) {
        const auto id = static_cast<PH_ONLINE_JIT_HASH_FUNCTION>(h);
        emit(out, small, queries, id, h % 2, 0, 0);
        emit(out, small, queries, id, !(h % 2), 0.75, 2.0);
    }
    out.close();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "router.hpp"
#include <cstring>
#include <fstream>
#include <iostream>

using namespace hft;

static std::ofstream output(const char* path) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    return out;
}

static unsigned bits(std::uint32_t mask) {
    if (!mask || (mask & (mask + 1))) throw std::runtime_error("expected AND mask");
    unsigned n = 0;
    while (mask) {
        ++n;
        mask >>= 1;
    }
    return n;
}

static void emit(const Router& route) {
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d{};
    d.SizeOfStruct = sizeof(d);
    check(PhOnlineJitGetCudaTableDescriptor(route.handle(), &d), "descriptor");
    const auto& info = d.Info;
    const auto bank = d.SecondOffset;
    const auto width = bits(info.IndexMask);
    const auto addr = bits(info.HashMask);
    const auto a = info.Seed3 & 31;
    const auto b = (info.Seed3 >> 8) & 31;
    const auto& tags = route.verification();
    PH_ONLINE_JIT_CREATE_FLAGS expected{};
    expected.Bipartite = 1;
    if (d.HashAbiVersion != PH_ONLINE_JIT_HASH_ABI_VERSION ||
        std::memcmp(&d.Flags, &expected, sizeof(expected)) != 0 ||
        info.HashFunctionId != PhOnlineJitHashMultiplyShiftR ||
        info.OriginalKeySizeInBytes != 8 || !info.DownsizeBitmap ||
        bank != info.HashMask + 1 || info.NumberOfTableElements != 2ULL * bank ||
        width > 16 || a + addr > 32 || b + addr > 32 ||
        info.NumberOfKeys != tags.size() || tags.size() > info.IndexMask + 1ULL) {
        throw std::runtime_error("unsupported equity descriptor");
    }

    void* data = nullptr;
    std::size_t bytes = 0, count = 0;
    std::uint32_t element = 0;
    check(PhOnlineJitGetCudaTableData(route.handle(), &data, &bytes,
                                     &element, &count), "export");
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
        owner(data, PhOnlineJitFreeCudaTableData);
    if (count != info.NumberOfTableElements || bytes != count * element ||
        (element != 2 && element != 4)) {
        throw std::runtime_error("invalid assigned data");
    }
    auto left = output("left.hex");
    auto right = output("right.hex");
    for (std::size_t i = 0; i < count; ++i) {
        const auto value = element == 2 ? static_cast<std::uint16_t*>(data)[i] :
                                          static_cast<std::uint32_t*>(data)[i];
        (i < bank ? left : right) << std::hex << (value & info.IndexMask) << '\n';
    }
    left.close();
    right.close();
    auto tag = output("tags.hex");
    for (std::size_t i = 0; i <= info.IndexMask; ++i) {
        tag << std::hex << (i < tags.size() ? tags[i] : 0) << '\n';
    }
    tag.close();

    // Include inside the module. Wire the SDK's bit extraction in ascending order.
    auto sv = output("snapshot.svh");
    sv << "localparam integer W = " << width << ", A = " << addr
       << ", N = " << tags.size() << ";\n"
       << "localparam integer S1 = " << a << ", S2 = " << b << ";\n"
       << "localparam logic [31:0] M1 = 32'd" << info.Seed1
       << ", M2 = 32'd" << info.Seed2 << ";\n"
       << "wire [31:0] selected;\n";
    unsigned dst = 0;
    for (unsigned i = 0; i < 64; ++i) {
        if ((info.DownsizeBitmap >> i) & 1) {
            sv << "assign selected[" << dst++ << "] = key_in[" << i << "];\n";
        }
    }
    if (dst > 32) throw std::runtime_error("projection overflow");
    if (dst < 32) sv << "assign selected[31:" << dst << "] = '0;\n";
    sv.close();
    std::cout << bank << " entries per bank, " << width << " index bits, "
              << tags.size() << " live tags\n";
}

int main() try {
    const auto keys = directory(false);
    Router route(keys, false, false);
    emit(route);
    auto vectors = output("vectors.txt");
    auto record = [&](Key key, bool hit) {
        if ((route(key) != miss) != hit) throw std::runtime_error("invalid oracle");
        vectors << std::hex << key << ' ' << route.index(key) << ' ' << hit << '\n';
    };
    for (Key key : keys) record(key, true);
    for (Key key : keys) {
        record(key ^ (Key{1} << 63), false); // same projected key
        const Key extended = key ^ (Key{'A' ^ ' '} << 32);
        record((extended & ~Key{0xff}) | 'Z', false);
        record((extended & ~(Key{0xff} << 24)) | (Key{'Z'} << 24), false);
    }
    vectors.close();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

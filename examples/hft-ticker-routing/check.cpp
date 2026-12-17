// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "pilot.hpp"
#include <iostream>

using namespace hft;

static void require(bool condition) {
    if (!condition) throw std::runtime_error("unexpected routing result");
}

template<class Parser>
static void reject(Parser parse, std::string_view field) {
    try {
        parse(field);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted malformed symbol");
}

static void check_inline(const Router& original, const Keys& keys) {
    InlinePilot<PackedSlots> packed(keys);
    InlinePilot<SplitSlots> split(keys);
    // Compare raw slots too. Full-key checks can hide a wrong index on a miss.
    const auto compare = [&](Key key) {
        const Book expected = original(key);
        require(packed.index(key) == original.index(key));
        require(split(key) == expected && packed(key) == expected);
    };
    for (auto key : keys) {
        compare(key);
        compare(key + 1);
        compare(key + 500);
    }
    for (Key key : {Key{0}, Key{1} << 63, ~Key{0}}) compare(key);

    std::array<Key, packet_size> input{};
    std::array<Book, packet_size + 1> output{};
    for (std::size_t n = 0; n <= packet_size; ++n) {
        output.fill(1234);
        for (std::size_t i = 0; i < n; ++i) input[i] = keys[i] + i % 2;
        packed.packet(input.data(), output.data(), n);
        for (std::size_t i = 0; i < n; ++i) require(output[i] == original(input[i]));
        require(output[n] == 1234);
    }
    try {
        packed.packet(nullptr, nullptr, packet_size + 1);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted oversized packet");
}

int main() try {
    require(equity("ABCD    ") == 0x2020202044434241ULL);
    require(equity("ABCDEFGH") == 0x4847464544434241ULL);
    require(option("A     000101C00000000") == (Key{1} << 44));
    require(option("A     000229P99999999") ==
            ((Key{1} << 44) | (Key{59} << 28) | (Key{1} << 27) | 99999999));
    require(option("ABCD  270115C00050000") != option("ABC   270115C00050000"));
    for (auto field : {"        ", "A B     ", "X", "abc     "}) {
        reject(equity, field);
    }
    for (auto field : {"", "ABCDE 270115C00050000", "A B   270115C00050000",
                       "ABC   270229C00050000", "ABC   270000C00050000",
                       "ABC   271301P00050000", "ABC   270115X00050000",
                       "ABC   270115C0005000X", "ABC   270115C0005000"}) {
        reject(option, field);
    }
    for (bool options : {false, true}) {
        const auto keys = directory(options);
        require(keys.size() == (options ? 1500000 : 10000));
        for (bool pilot : {false, true}) {
            Router route(keys, options, pilot);
            for (bool compiled : {false, true}) {
                if (compiled) route.compile();
                bool outside = false;
                for (std::size_t i = 0; i < keys.size(); ++i) {
                    require(route(keys[i]) == i);
                    require(route(keys[i] ^ (options ? 1 : Key{1} << 63)) == miss);
                    const auto other = options ? keys[i] + 500 :
                        ((keys[i] ^ (Key{'A' ^ ' '} << 32)) & ~Key{255}) | 'Z';
                    require(route(other) == miss);
                    outside |= route.index(other) >= keys.size();
                }
                if (!pilot) require(outside);
                if (options && pilot && compiled) check_inline(route, keys);
            }
        }
    }
    std::cout << "Checked C and RawDog hits and misses in both directories\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

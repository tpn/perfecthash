// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace hft {

using Key = std::uint64_t;
using Book = std::uint32_t;
using Keys = std::vector<Key>;
constexpr Book miss = UINT32_MAX;

// Synthetic, separate directories. Only accept canonical, right-padded fields.
inline unsigned symbol_length(std::string_view field, unsigned limit) {
    unsigned length = 0;
    bool padding = false;
    for (char c : field) {
        if (c == ' ') {
            padding = true;
        } else if (padding || c < 'A' || c > 'Z') {
            throw std::invalid_argument("invalid symbol");
        } else {
            if (++length > limit) throw std::invalid_argument("unsupported root");
        }
    }
    if (!length) throw std::invalid_argument("empty symbol");
    return length;
}

inline Key equity(std::string_view field) {
    if (field.size() != 8) throw std::invalid_argument("equity width");
    symbol_length(field, 8);
    Key key = 0;
    for (unsigned i = 0; i < 8; ++i) key |= Key(field[i]) << (8 * i);
    return key;
}

inline unsigned decimal(std::string_view field) {
    unsigned n = 0;
    for (char c : field) {
        if (c < '0' || c > '9') throw std::invalid_argument("invalid digit");
        n = n * 10 + (c - '0');
    }
    return n;
}

inline Key option(std::string_view field) {
    if (field.size() != 21) throw std::invalid_argument("option width");
    const auto length = symbol_length(field.substr(0, 6), 4);
    unsigned id = 0;
    for (char c : field.substr(0, length)) id = id * 27 + (c - 'A' + 1);
    const auto year = decimal(field.substr(6, 2)); // 2000 through 2099
    const auto month = decimal(field.substr(8, 2));
    const auto day = decimal(field.substr(10, 2));
    constexpr unsigned starts[]{0,31,59,90,120,151,181,212,243,273,304,334,365};
    const bool leap = year % 4 == 0;
    if (!month || month > 12 || !day ||
        day > starts[month] - starts[month-1] + (month == 2 && leap)) {
        throw std::invalid_argument("invalid expiry");
    }
    const unsigned days = year * 365 + (year + 3) / 4 + starts[month-1] +
                          (month > 2 && leap) + day - 1;
    if (field[12] != 'C' && field[12] != 'P') {
        throw std::invalid_argument("invalid side");
    }
    return (Key(id) << 44) | (Key(days) << 28) | (Key(field[12] == 'P') << 27) |
           decimal(field.substr(13));
}

inline std::string letters(unsigned n, unsigned count) {
    std::string s;
    while (count--) {
        s += char('A' + n % 26);
        n /= 26;
    }
    return s;
}

inline Keys directory(bool options) {
    Keys keys;
    if (!options) {
        keys.reserve(10000);
        for (unsigned i = 0; i < 10000; ++i) {
            keys.push_back(equity(letters(i * 7919 % 456976, 4) + "    "));
        }
    } else {
        keys.reserve(1500000);
        for (unsigned i = 0; i < 1500; ++i) {
            const auto name = letters(i, 3) + "   ";
            for (auto expiry : {"270115", "270122", "270129", "270205",
                                "270212", "270219", "270226", "270305",
                                "270312", "270319"}) {
                for (unsigned strike = 50; strike < 100; ++strike) {
                    for (char side : {'C', 'P'}) {
                        keys.push_back(option(name + expiry + side + "000" +
                                              std::to_string(strike) + "000"));
                    }
                }
            }
        }
    }
    return keys;
}

// Fixture-specific injective masks. Never infer membership from this projection.
constexpr Key option_mask = (Key{0xfff} << 44) | (Key{15} << 28) |
                            (Key{1} << 27) | 0x1f8;
constexpr Key equity_mask = 0x1f1f1f;

} // namespace hft

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhonePrefix.cpp

Abstract:

    Look up a synthetic routing label from a normalized +1 number.

--*/

#include <PerfectHash/PhString.hpp>
#include <exception>
#include <iostream>
#include <string_view>
#include <vector>

using perfect_hash::PhPrefix;

int main(int Argc, char **Argv)
try {
    struct Route {
        std::string_view Prefix;
        std::string_view Label;
    };
    constexpr Route Routes[] = {
        {"1200555", "East"},
        {"1200",    "Regional"},
        {"120055",  "East"},
        {"1200550", "West"},
    };

    // The result ID indexes the original rows, even with repeated labels.
    std::vector<std::string_view> Keys;
    for (const auto &Row : Routes) {
        Keys.push_back(Row.Prefix);
    }
    const PhPrefix Index(Keys);
    auto Lookup = [&](std::string_view Digits) {
        const auto Id = Index.Longest(Digits);
        std::cout << '+' << Digits << " -> ";
        if (Id == PhPrefix::Miss) {
            std::cout << "no route\n";
        } else {
            std::cout << Routes[Id].Prefix << " (" << Routes[Id].Label << ")\n";
        }
        return Id;
    };

    if (Argc > 1) {
        const std::string_view Digits = Argv[1];
        if (Argc != 2 || Digits.size() != 11 || Digits.front() != '1' ||
            Digits.find_first_not_of("0123456789") != std::string_view::npos) {
            std::cerr << "Expected 11 digits starting with 1 (12005550100)\n";
            return 2;
        }
        Lookup(Digits);
        return 0;
    }

    struct Test {
        std::string_view Digits;
        uint32_t Expected;
    };
    constexpr Test Cases[] = {
        {"12005550100", 0},
        {"12005500000", 3},
        {"12005510000", 2},  // Fall back to six digits.
        {"12005600000", 1},  // Fall back to four digits.
        {"13005550100", PhPrefix::Miss},
    };
    for (const auto &Case : Cases) {
        if (Lookup(Case.Digits) != Case.Expected) {
            std::cerr << "Unexpected route for +" << Case.Digits << '\n';
            return 1;
        }
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "replay.hpp"
#include <charconv>
#include <iostream>
#include <string_view>

namespace sbe {
void validate(const Keys&);
void benchmark(const Keys&, unsigned repeats);
}

int main(int argc, char** argv) try {
    unsigned roots = 0, repeats = 10;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--test" || arg == "--benchmark") {
            bench = arg == "--benchmark";
        } else if ((arg == "--options-roots" || arg == "--repeats") && i+1 < argc) {
            unsigned& v = arg == "--repeats" ? repeats : roots;
            const std::string_view input = argv[++i];
            const auto end = input.data() + input.size();
            const auto r = std::from_chars(input.data(), end, v);
            if (r.ec != std::errc{} || r.ptr != end || !v || v > 1500) {
                throw std::invalid_argument("Expected a count from 1 to 1500");
            }
        } else {
            throw std::invalid_argument("finance_sbe [--test|--benchmark] "
                                        "[--options-roots R] [--repeats N]");
        }
    }
    if (!sbe::available()) {
        std::cerr << "A CUDA device with memory pool support is required\n";
        return 77;
    }
    const auto keys = sbe::directory(roots);
    if (bench) {
        sbe::benchmark(keys, repeats);
    } else {
        sbe::validate(keys);
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

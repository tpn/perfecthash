// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace bench {
using Clock = std::chrono::steady_clock;
using Key = PH_KEY128;
using Keys = std::vector<Key>;

inline uint64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - start).count();
}

inline void check(int32_t status) {
    if (status != 0) {
        throw std::runtime_error("SDK error " + std::to_string(status));
    }
}

struct Input {
    std::string family;
    Keys keys;
    Keys queries;
    std::vector<uint32_t> expected;
};

inline Input make_input(const std::string &family, uint32_t count,
                        const char *symbols = nullptr) {
    Input input{family};
    std::mt19937_64 random(123);
    if (symbols) {
        std::ifstream file(symbols, std::ios::binary);
        Key key;
        while (file.read(reinterpret_cast<char *>(&key), sizeof(key))) {
            input.keys.push_back(key);
        }
        if (file.bad() || !file.eof() || file.gcount() || input.keys.empty() ||
            input.keys.size() >= UINT32_MAX) {
            throw std::runtime_error("invalid 16-byte key file");
        }
        count = uint32_t(input.keys.size());
    } else {
        for (uint64_t i = 0; i < count; ++i) {
            const auto a = random();
            const auto b = random();
            if (family == "prefix") {
                input.keys.push_back({0xffffffff00000000ULL | i, 0});
            } else if (family.rfind("runs", 0) == 0) {
                const unsigned runs = unsigned(std::stoul(family.substr(4)));
                uint64_t value = 0;
                for (unsigned bit = 0; bit < 15; ++bit) {
                    value |= ((i >> bit) & 1) << (bit + bit * runs / 15);
                }
                input.keys.push_back({value, 0x20010db800000000ULL});
            } else if (family == "ipv6") {
                input.keys.push_back({a, 0x20010db800000000ULL});
            } else if (family == "uuid4") {
                input.keys.push_back({(a >> 2) | (2ULL << 62),
                                      (b & ~0xf000ULL) | 0x4000ULL});
            } else if (family == "uuid7") {
                input.keys.push_back({(a >> 2) | (2ULL << 62),
                                      (i << 16) | 0x7000ULL | (b & 4095)});
            } else {
                throw std::runtime_error("unknown family");
            }
        }
    }
    if (symbols) {
        for (const auto &key : input.keys) {
            if (key.High >> 63) {
                throw std::runtime_error("symbol file must leave bit 127 clear");
            }
        }
    }
    std::shuffle(input.keys.begin(), input.keys.end(), random);
    for (uint32_t i = 0; i < std::max(count, 65536u); ++i) {
        const uint32_t row = uint32_t(random() % count);
        auto key = input.keys[row];
        const bool miss = i % 4 == 0;
        if (miss) {
            if (family == "prefix") {
                key.Low ^= 1ULL << 63;
            } else {
                // IPv6 prefix, UUID version or high ASCII padding bit.
                key.High ^= family == "uuid4" || family == "uuid7" ?
                            1ULL << 12 : 1ULL << 63;
            }
        }
        input.queries.push_back(key);
        input.expected.push_back(miss ? UINT32_MAX : row);
    }
    return input;
}

inline void header() {
    std::cout << "family,method,keys,probes,misses,mask_low,mask_high,seed,"
                 "plan_ns,build_ns,pass_ns,bytes\n";
}

inline void verify(const Input &input, const char *method,
                   const std::vector<uint32_t> &actual) {
    if (input.expected != actual) {
        throw std::runtime_error(std::string(method) + " failed verification");
    }
}

inline void write_row(const Input &input, const char *method,
                      PH_DOWNSIZE_PLAN128 plan, uint64_t plan_ns,
                      uint64_t build_ns, uint64_t pass_ns, uint64_t bytes) {
    if (input.family == "warmup") {
        return;
    }
    auto misses = std::count(input.expected.begin(), input.expected.end(),
                             UINT32_MAX);
    std::cout << input.family << ',' << method << ',' << input.keys.size()
              << ',' << input.expected.size() << ',' << misses
              << ',' << plan.Mask.Low << ',' << plan.Mask.High
              << ',' << plan.Seed << ',' << plan_ns
              << ',' << build_ns << ',' << pass_ns << ',' << bytes << std::endl;
}

inline void report(const Input &input, const char *method,
                   PH_DOWNSIZE_PLAN128 plan, uint64_t plan_ns,
                   uint64_t build_ns, uint64_t pass_ns, uint64_t bytes,
                   const std::vector<uint32_t> &actual) {
    verify(input, method, actual);
    write_row(input, method, plan, plan_ns, build_ns, pass_ns, bytes);
}

template<typename Run>
uint64_t median_pass(Run run) {
    run();
    std::vector<uint64_t> samples;
    for (int i = 0; i < 11; ++i) {
        auto start = Clock::now();
        run();
        samples.push_back(elapsed(start));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
} // namespace bench

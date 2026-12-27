// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "router.hpp"
#include "runtime.hpp"
#include <string>

namespace adaptive {

constexpr unsigned windowCalls = stride * 8;
constexpr unsigned samplesPerWindow = windowCalls / stride;

inline unsigned bucket(uint32_t key) { return (key * 2654435761u) >> 26; }

struct Trace {
    Keys events;
    Counts hits;
    uint64_t fingerprint;
};

Keys readKeys(const std::string &path);
Trace readTrace(const std::string &path, const Keys &keys);
Keys hottest(const Keys &keys, const Counts &hits);

struct Profile {
    std::vector<Keys> subsets;
    std::vector<unsigned> labels;
    uint64_t fingerprint;
    Router router;
    double buildNs = 0;
    std::vector<std::unique_ptr<Table>> tables;

    void train(const Keys &keys, const Trace &trace, unsigned k, unsigned attempts);
    void save(const std::string &path, const Keys &keys, unsigned attempts) const;
    void load(const std::string &path, const Keys &keys, unsigned k, unsigned attempts);
};

} // namespace adaptive

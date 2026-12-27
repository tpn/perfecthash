// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "lookups.hpp"
#include <chrono>
#include <istream>

using Clock = std::chrono::steady_clock;
using VAs = std::vector<uint64_t>;

struct Options {
    std::string workspace, samples, consumer, only, training, pipeline = "all";
    unsigned threads = 4, banks = 4, frames = 12, events = 16384, hz = 0;
    unsigned preset = 1, subset = 0, expect = 0, repeat = 3;
    bool packed = false, large = false, hooks = false, downsize = false;
    bool gpu = false, chm02 = false, fallback = false;
};

struct Domain {
    std::vector<Module> modules;
    VAs flat, ends;
    // For /Gh only, entry ordinal -> library and leaf index.
    std::vector<unsigned> leaves;
    uint32_t resolve(uint64_t pc) const;
};

struct Frame {
    std::vector<VAs> sites;
    std::vector<uint32_t> oracle;
    unsigned count = 0;

    Frame(const Domain& domain, const Options& options);
    void add(const Domain& domain, unsigned thread, uint32_t ordinal);
};

void discover_hooks(Domain& domain);
Frame simulate(const Domain& domain, const Options& options, unsigned frame);
void run_frames(const Domain& domain, const Options& options, const Lookup& lookup,
                std::istream* samples);

struct Sample {
    unsigned frame, tid;
    uint64_t pc;
};

Sample parse_sample(const std::string& line);

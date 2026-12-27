// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <memory>

struct FrameAnalysis {
    // Only strictly positive spikes, descending with lower ordinals first.
    // Unused entries have ordinal UINT32_MAX and delta zero.
    std::array<uint32_t, 32> Top{};
    std::array<double, 32> Delta{};
    double Cosine{};
    double CopyUs{};
    double AnalyzeUs{};
    double SubsetUs{};
    uint32_t SubsetSize{};
    uint32_t Hits{};
};

// A single host thread submits consecutive frames starting at zero and
// collects them in order before reusing a bank. Submit snapshots the counts.
class Gpu {
public:
    static bool Available();
    Gpu(uint32_t KeyCount, uint32_t Banks, bool Chm02 = false);
    ~Gpu();
    void Submit(uint64_t Frame, const uint32_t *Counts);
    FrameAnalysis Collect(uint64_t Frame);

    // Join the last pending subset update after draining all the banks.
    FrameAnalysis Finish();

private:
    struct State;
    std::unique_ptr<State> Data;
};

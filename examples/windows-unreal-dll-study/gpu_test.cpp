// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

#include "gpu.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Require(bool Pass)
{
    if (!Pass) {
        throw std::runtime_error("incorrect GPU frame analysis");
    }
}

template<class F>
void Reject(F Operation)
{
    try {
        Operation();
    } catch (const std::logic_error &) {
        return;
    }
    throw std::runtime_error("invalid GPU operation accepted");
}

void CheckFrames(uint32_t Size, uint32_t Depth, bool Chm02)
{
    Gpu Device(Size, Depth, Chm02);
    std::vector<uint32_t> Counts(Size), Prior(Size);
    std::vector<double> Mean(Size);
    std::vector<FrameAnalysis> Expected(Depth);
    uint32_t Updates = 0;
    auto CheckUpdate = [&](const FrameAnalysis &Result) {
        if (Result.SubsetSize) {
            Require(Chm02 && Result.SubsetSize == std::min(32u, Size) &&
                    Result.SubsetUs > 0);
            ++Updates;
        }
    };
    auto Collect = [&](uint32_t Frame) {
        const auto Actual = Device.Collect(Frame);
        const auto &Reference = Expected[Frame % Depth];
        Require(Actual.Top == Reference.Top && Actual.Delta == Reference.Delta);
        Require(std::abs(Actual.Cosine - Reference.Cosine) < 1e-12);
        CheckUpdate(Actual);
        if (Chm02 && Frame == Depth) {
            Require(Actual.Hits == std::min(32u, Size));
        }
        if (Chm02 && Frame == Depth + 1) {
            Require(Actual.Hits == 0);
        }
    };

    Reject([&] { Device.Collect(0); });
    Reject([&] { Device.Submit(1, Counts.data()); });
    const uint32_t Frames = Chm02 ? 66 : 13;
    uint32_t Oldest = 0;
    for (uint32_t Frame = 0; Frame < Frames; ++Frame) {
        if (Frame == Depth) {
            Reject([&] { Device.Submit(Frame, Counts.data()); });
            Reject([&] { Device.Collect(1); });
            Reject([&] { Device.Finish(); });
            while (Oldest < Frame) {
                Collect(Oldest++);
            }
            CheckUpdate(Device.Finish());
            Require(Updates == (Chm02 ? 1u : 0u));
        }
        if (Frame - Oldest == Depth) {
            Collect(Oldest++);
        }
        std::fill(Counts.begin(), Counts.end(), 0);
        if (Frame == 0 || Frame == Depth || Frame == Depth + 1) {
            // Equal spikes span the cutoff. The second group has no overlap.
            const uint32_t Start = Frame == Depth + 1 ? 64 : 0;
            for (uint32_t Key = Start; Key < Size && Key < Start + 64; ++Key) {
                Counts[Key] = 100;
            }
        } else if (Frame > Depth + 1) {
            Counts[Size - 1] = UINT32_MAX;
            for (uint32_t Key = Frame; Key < Size; Key += 37) {
                Counts[Key] = (Key * Frame) % 103;
            }
        }
        Device.Submit(Frame, Counts.data());

        double Current = 0, Previous = 0, Product = 0;
        std::vector<std::pair<double, uint32_t>> Spikes;
        for (uint32_t Key = 0; Key < Size; ++Key) {
            const double Value = Counts[Key];
            const double Old = Prior[Key];
            Current += Value * Value;
            Previous += Old * Old;
            Product += Value * Old;
            const double Delta = Value - Mean[Key];
            if (Delta > 0) {
                Spikes.emplace_back(-Delta, Key);
            }
            Mean[Key] = std::fma(2.0 / 61.0, Delta, Mean[Key]);
        }
        Prior = Counts;
        std::sort(Spikes.begin(), Spikes.end());
        auto &Reference = Expected[Frame % Depth];
        Reference = {};
        Reference.Top.fill(UINT32_MAX);
        for (size_t Index = 0;
             Index < Reference.Top.size() && Index < Spikes.size(); ++Index) {
            Reference.Top[Index] = Spikes[Index].second;
            Reference.Delta[Index] = -Spikes[Index].first;
        }
        if (Current && Previous) {
            Reference.Cosine = Product / std::sqrt(Current * Previous);
        }
    }
    while (Oldest < Frames) {
        Collect(Oldest++);
    }
    CheckUpdate(Device.Finish());
    Require(Updates == (Chm02 ? 2u : 0u));
}

} // namespace

int main(int Argc, char **Argv)
try {
    if (!Gpu::Available()) {
        return 77;
    }
    Reject([] { Gpu Invalid(0, 2); });
    Reject([] { Gpu Invalid(32, 3); });
    const bool Chm02 = Argc == 2 && std::string(Argv[1]) == "--chm02";
    CheckFrames(1, 2, Chm02);
    CheckFrames(17, 4, false);
    CheckFrames(131073, 2, false);
    CheckFrames(4097, 4, Chm02);
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

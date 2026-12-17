// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "files.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <string_view>

namespace persistent {

using Clock = std::chrono::steady_clock;

inline int64_t Ns(Clock::time_point Start, Clock::time_point End)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(End - Start).count();
}

struct Trial {
    bool Warmup = true;
    std::string_view Method;
    std::vector<Key> Probes;
    std::vector<Row> Oracle, Output;

    explicit Trial(char **Args)
        : Method(Args[1]), Probes(Load<Key>(Args[3])),
          Oracle(Load<Row>(Args[4])), Output(Probes.size())
    {
        Require(Probes.size() == Oracle.size(), "Wrong oracle length");
    }

    template<class Pass, class Download>
    void Measure(Clock::time_point Start, Clock::time_point Ready,
                 size_t N, size_t Bytes, Pass Run, Download Copy)
    {
        // Time the first pass immediately after setup. Exclude validation.
        Run();
        const auto First = Clock::now();
        Copy();
        Require(Output == Oracle, "First pass differs from oracle");
        std::vector<int64_t> Samples;
        for (int I = 0; !Warmup && I < 11; ++I) {
            const auto Begin = Clock::now();
            Run();
            const auto End = Clock::now();
            Copy();
            Require(Output == Oracle, "Resident pass differs from oracle");
            Samples.push_back(Ns(Begin, End));
        }
        if (Warmup) {
            return;
        }
        const auto Misses = std::count(Oracle.begin(), Oracle.end(), Miss);
        std::cout << "method,keys,probes,misses,resident_bytes,setup_ns,first_ns";
        for (size_t I = 0; I < Samples.size(); ++I) {
            std::cout << ",resident_" << I << "_ns";
        }
        std::cout << '\n' << Method << ',' << N << ',' << Probes.size() << ','
                  << Misses << ',' << Bytes << ',' << Ns(Start, Ready)
                  << ',' << Ns(Ready, First);
        for (auto Value : Samples) {
            std::cout << ',' << Value;
        }
        std::cout << '\n';
        Require(std::cout.flush().good(), "Failed to write benchmark CSV");
    }
};

} // namespace persistent

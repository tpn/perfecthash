// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "workload.hpp"
#include <chrono>
#include <iostream>
#include <PerfectHash/PerfectHashOnlineJit.h>

namespace hpc {

struct Timer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point Start = Clock::now();

    uint64_t Ns() const
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - Start).count();
    }
};

inline void Check(int32_t Status)
{
    if (Status) {
        throw std::runtime_error("PerfectHash status " + std::to_string(Status));
    }
}

struct Table {
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    PH_ONLINE_JIT_TABLE *Handle = nullptr;

    Table() = default;
    Table(const Table &) = delete;
    ~Table()
    {
        if (Handle) {
            PhOnlineJitReleaseTable(Handle);
        }
        if (Context) {
            PhOnlineJitClose(Context);
        }
    }

    void Build(const Workload &W, Row Threads, bool Chm)
    {
        if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
            throw std::runtime_error("OnlineJit ABI mismatch");
        }
        Check(PhOnlineJitOpen(&Context));
        Check(PhOnlineJitSetMaxConcurrency(Context, Threads));
        Check(PhOnlineJitSetDeterministicRngSeed(Context, 23, 1));
        PH_ONLINE_JIT_CREATE_FLAGS Flags{};
        Flags.CudaSolve = Chm;
        Flags.Bipartite = Chm;
        Flags.NoAssigned16 = Chm;
        Flags.KeysAreSorted = Chm;
        Flags.CompactPilot = !Chm;
        Check(PhOnlineJitCreateTable64Ex(Context,
            PhOnlineJitHashMultiplyXorShiftMultiplyRX, W.Keys.data(),
            W.Keys.size(), &Flags, &Handle));
    }
};

struct Sample {
    std::string Method;
    std::string Mode;
    size_t IndexBytes = 0;
    size_t Verification = 0;
    size_t Payload = 0;
    uint64_t Setup = 0;
    uint64_t Build = 0;
};

struct Run {
    const Workload &W;
    Row Threads, Repeats;
    uint64_t Fingerprint = W.Fingerprint();

    template<class Pass, class Verify>
    void Measure(Sample S, Pass Execute, Verify Validate) const
    {
        std::vector<uint64_t> Times;
        Execute();
        Validate();
        for (Row I = 0; I < Repeats; ++I) {
            Timer T;
            Execute();
            Times.push_back(T.Ns());
        }
        Validate();
        std::sort(Times.begin(), Times.end());
        const auto Median = (Times[Repeats/2] + Times[(Repeats-1)/2]) / 2;
        std::cout << S.Method << ',' << S.Mode << ',' << W.Keys.size() << ','
                  << W.Probes.size() << ',' << W.Misses << ',' << Threads
                  << ',' << S.IndexBytes << ',' << S.Verification << ','
                  << S.Payload << ',' << S.Setup << ',' << Median << ','
                  << S.Build << ',' << Fingerprint << std::endl;
    }
};

} // namespace hpc

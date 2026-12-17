// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "workload.hpp"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <charconv>
#include <stdexcept>
#include <string>

namespace game {

// Call the SDK directly. Taking a deleter's address can give a non-PIE
// executable a canonical PLT entry that hides the actual SDK provider.
struct CloseContext {
    void operator()(PH_ONLINE_JIT_CONTEXT *Context) const noexcept
    {
        PhOnlineJitClose(Context);
    }
};

inline uint32_t Number(const std::string &Arg, uint32_t Min, uint32_t Max)
{
    uint32_t Value;
    const auto End = Arg.data() + Arg.size();
    const auto Parsed = std::from_chars(Arg.data(), End, Value);
    if (Parsed.ec != std::errc{} || Parsed.ptr != End ||
        Value < Min || Value > Max) {
        throw std::invalid_argument("out of range: " + Arg);
    }
    return Value;
}

// Three ten-way keyword groups per limb. Each group also enables a
// feature flag for its upper five choices. Across both limbs 66 bits
// vary, but the flags never distinguish two otherwise equal variants.
inline uint64_t ShaderLimb(uint64_t Choices)
{
    uint64_t Limb = Choices << 34;
    for (unsigned I = 0; I < 3; ++I) {
        if ((Choices >> (10 * I)) & 0x3e0) {
            Limb |= uint64_t(1) << I;
        }
    }
    return Limb;
}

inline PH_KEY128 WideMask(Key Mask)
{
    return {ShaderLimb(Mask & 0x3fffffff), ShaderLimb(Mask >> 30)};
}

struct WideShaders {
    std::vector<PH_KEY128> Keys, Probes;
    const std::vector<Value> &Payloads, &Expected;
    uint32_t Misses;

    explicit WideShaders(const Workload &Base)
        : Payloads(Base.Payloads), Expected(Base.Expected), Misses(Base.Misses)
    {
        Keys.reserve(Base.Keys.size());
        Probes.reserve(Base.Probes.size());
        for (Key Mask : Base.Keys) {
            Keys.push_back(WideMask(Mask));
        }
        for (Key Mask : Base.Probes) {
            Probes.push_back(WideMask(Mask));
        }
    }
};

// Changing an omitted bit in either limb preserves the projection.
// Neither resulting key is a valid shader permutation.
inline std::vector<PH_KEY128> Aliases(PH_KEY128 Key,
                                      const PH_DOWNSIZE_PLAN128 &Plan)
{
    const auto Low = Plan.Mask.Low;
    const auto High = Plan.Mask.High;
    if (Plan.OutputBits != 64 || Plan.Seed || !Low || !High ||
        Low == UINT64_MAX || High == UINT64_MAX) {
        throw std::runtime_error("expected a two-limb shader projection");
    }
    return {{Key.Low ^ (~Low & (Low + 1)), Key.High},
            {Key.Low, Key.High ^ (~High & (High + 1))}};
}

} // namespace game

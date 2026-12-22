// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <cstddef>
#include <random>
#include <vector>

namespace game {

using Key = uint64_t;
using Value = uint64_t;
constexpr Value MissingValue = UINT64_MAX;
enum class Domain { Shader, Asset, Edge, Updated };

struct Entry {
    Key Input;
    Value Output;
};

// Enumerate one keyword per group. The multiplier permutes one million
// combinations, so an unseen combination makes a guaranteed miss.
inline Key ShaderMask(uint32_t Row)
{
    uint32_t Code = (uint64_t(Row) * 618033 + 7) % 1000000;
    Key Mask = 0;
    for (unsigned Group = 0; Group < 6; ++Group) {
        Mask |= Key(1) << (Group * 10 + Code % 10);
        Code /= 10;
    }
    return Mask;
}

// Multiplication by an odd constant permutes the low word. Keep the
// multiplication 32-bit even when mt19937::result_type is wider.
inline uint32_t ComponentId(uint32_t Bit)
{
    return Bit * 0xb5297a4du;
}

inline Entry MakeEntry(Domain Kind, uint32_t Row)
{
    if (Kind == Domain::Shader) {
        return {ShaderMask(Row), Row};
    }
    if (Kind == Domain::Asset) {
        // Bijective 64-bit IDs and page-aligned archive offsets.
        return {Row * 0x9e3779b97f4a7c15ULL, (Key(Row) + 1) << 16};
    }
    const uint32_t Source = Row / 16;
    const uint32_t Bit = Row % 16;
    const uint32_t Component = ComponentId(Bit);
    // The source bit determines whether the transition adds or removes.
    return {(Key(Source) << 32) | Component, Source ^ (1u << Bit)};
}

// Replay runs of adjacent ranks from the sorted Morton keys. Use a
// separate input buffer so no method can reuse a verification pointer.
inline std::vector<Key> ClusteredHits(const std::vector<Key> &Keys, size_t Count)
{
    if (Keys.empty()) {
        throw std::invalid_argument("missing Morton keys");
    }
    std::vector<Key> Input(Count);
    std::mt19937 Random(123);
    for (size_t I = 0; I < Count; I += 256) {
        const size_t Start = Random() % Keys.size();
        const size_t Length = std::min(size_t(256), Count - I);
        for (size_t J = 0; J < Length; ++J) {
            Input[I + J] = Keys[(Start + J) % Keys.size()];
        }
    }
    return Input;
}

struct Workload {
    std::vector<Key> Keys, Probes;
    std::vector<Value> Payloads, Expected;
    uint32_t Misses = 0;
    uint32_t Sources = 0;

    Workload(Domain Kind, uint32_t Count, uint32_t Queries, uint32_t MissPercent)
    {
        for (uint32_t Row = 0; Row < Count; ++Row) {
            auto Item = MakeEntry(Kind, Row);
            Keys.push_back(Item.Input);
            Payloads.push_back(Item.Output);
        }
        Sources = (Count + 15) / 16;
        if (Kind == Domain::Updated) {
            // Register component 16 for every sampled source.
            for (uint32_t Id = 0; Id < Sources; ++Id) {
                Keys.push_back((Key(Id) << 32) | ComponentId(16));
                Payloads.push_back(Id | (1u << 16));
            }
        }
        std::mt19937 Random(42);
        for (uint32_t I = 0; I < Queries; ++I) {
            const auto Row = uint32_t(Random() % Keys.size());
            const bool Absent = Random() % 100 < MissPercent;
            Entry Item{Keys[Row], Payloads[Row]};
            if (Absent) {
                ++Misses;
                if (Kind == Domain::Edge || Kind == Domain::Updated) {
                    const auto Component = ComponentId(17u + Random() % 64u);
                    Item.Input = (Item.Input & 0xffffffff00000000ULL) | Component;
                } else {
                    Item.Input = MakeEntry(Kind, Row + Count).Input;
                }
            }
            Probes.push_back(Item.Input);
            Expected.push_back(Absent ? MissingValue : Item.Output);
        }
    }
};

} // namespace game

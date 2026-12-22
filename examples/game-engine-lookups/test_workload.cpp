// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "shader.hpp"
#include <bitset>
#include <unordered_map>

int main()
{
    using namespace game;
    // Two full 256-key runs and a partial one. The first three draws
    // from mt19937(123) start at ranks 2, 4 and 2 modulo five.
    const std::vector<Key> Morton{3, 11, 34, 79, 101};
    const size_t Starts[] = {2, 4, 2};
    const auto Hits = ClusteredHits(Morton, 576);
    if (Hits.size() != 576) {
        return 1;
    }
    for (size_t I = 0; I < Hits.size(); ++I) {
        const size_t Rank = (Starts[I / 256] + I % 256) % Morton.size();
        if (Hits[I] != Morton[Rank]) {
            return 1;
        }
    }
    // Change one of six choices from four to five. Only that group's
    // low flag should turn on, in the same limb as the keyword.
    Key Fours = 0;
    for (unsigned I = 0; I < 6; ++I) {
        Fours |= Key(16) << (10 * I);
    }
    for (unsigned I = 0; I < 6; ++I) {
        const auto Wide = WideMask(Fours + (Key(16) << (10 * I)));
        const Key Flag = Key(1) << (I % 3);
        if ((Wide.Low & 7) != (I < 3 ? Flag : 0) ||
            (Wide.High & 7) != (I >= 3 ? Flag : 0)) {
            return 1;
        }
    }
    // More than 64 varying bits require discriminating among features.
    // Check the encoding independently, including the top bit of each limb.
    PH_KEY128 Any{}, All{UINT64_MAX, UINT64_MAX};
    for (uint32_t I = 0; I < 10000; ++I) {
        const Key Mask = ShaderMask(I);
        const auto Wide = WideMask(Mask);
        if (((Wide.Low >> 34) | ((Wide.High >> 34) << 30)) != Mask) {
            return 1;
        }
        Any.Low |= Wide.Low;
        Any.High |= Wide.High;
        All.Low &= Wide.Low;
        All.High &= Wide.High;
    }
    if (std::bitset<64>(Any.Low ^ All.Low).count() != 33 ||
        std::bitset<64>(Any.High ^ All.High).count() != 33) {
        return 1;
    }
    // Leave the last source with only one outgoing edge.
    constexpr uint32_t Count = 10001;
    constexpr uint32_t Sources = 626;
    Workload Before(Domain::Edge, Count, 20003, 100);
    Workload After(Domain::Updated, Count, 20003, 100);
    if (Before.Keys.size() != Count || After.Keys.size() != Count + Sources ||
        After.Payloads.size() != After.Keys.size() ||
        Before.Payloads.size() != Before.Keys.size()) {
        return 1;
    }
    std::unordered_map<Key, Value> Original, Expanded;
    for (size_t I = 0; I < Count; ++I) {
        Original.emplace(Before.Keys[I], Before.Payloads[I]);
    }
    for (size_t I = 0; I < After.Keys.size(); ++I) {
        Expanded.emplace(After.Keys[I], After.Payloads[I]);
    }
    if (Original.size() != Count || Expanded.size() != Count + Sources) {
        return 1;
    }
    for (const auto &Item : Original) {
        if (Expanded.at(Item.first) != Item.second) {
            return 1;
        }
    }
    for (uint32_t Id = 0; Id < Sources; ++Id) {
        const Key Input = (Key(Id) << 32) | ComponentId(16);
        if (Original.count(Input) || Expanded.at(Input) != (Id + 65536)) {
            return 1;
        }
    }
    for (const auto *Graph : {&Before, &After}) {
        const auto &Edges = Graph == &Before ? Original : Expanded;
        if (Graph->Probes.size() != 20003 || Graph->Misses != 20003) {
            return 1;
        }
        std::mt19937 Random(42);
        for (const Key Probe : Graph->Probes) {
            const Key Sample = Graph->Keys[Random() % Graph->Keys.size()];
            Random.discard(2); // Miss choice and absent component.
            if ((Sample >> 32) != (Probe >> 32) || Edges.count(Probe)) {
                return 1;
            }
        }
    }
    return 0;
}

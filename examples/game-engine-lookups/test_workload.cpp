// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "workload.hpp"
#include <unordered_map>

int main()
{
    using namespace game;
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

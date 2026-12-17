// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "section.hpp"
#include <algorithm>
#include <random>

namespace symbols {

struct Query {
    std::string Name;
    uint64_t Expected;
};

using Scope = std::vector<const Section *>;
using Queries = std::vector<Query>;

// An index is never zero for a hit. Include the winning DSO in the oracle.
inline uint64_t Result(size_t Position, uint32_t Id)
{
    return (uint64_t(Position) << 32) | Id;
}

struct Workload {
    struct Export {
        uint64_t First;
        bool Shared;
    };

    std::unordered_map<std::string, Export> Names;
    Queries Late, Mixed, Shared;

    explicit Workload(const Scope &Objects)
    {
        Require(!Objects.empty() && Objects.size() <= 150, "Invalid scope");
        for (size_t I = 0; I < Objects.size(); ++I) {
            for (const auto &[Name, Id] : Objects[I]->File().Exports()) {
                const auto Value = Result(I, Id);
                auto [It, Inserted] =
                    Names.emplace(Name, Export{Value, false});
                if (!Inserted) {
                    It->second.Shared = true;
                }
            }
        }
        for (const auto &[Name, Entry] : Names) {
            if (Name.size() <= 2 || Name.compare(0, 2, "_Z") != 0) {
                continue;
            }
            Mixed.push_back({Name, Entry.First});
            if ((Entry.First >> 32) == Objects.size() - 1) {
                Late.push_back({Name, Entry.First});
            }
            if (Entry.Shared) {
                Shared.push_back({Name, Entry.First});
            }
        }
        // Make sampling independent of unordered_map traversal order.
        for (auto *Pool : {&Late, &Mixed, &Shared}) {
            std::sort(Pool->begin(), Pool->end(),
                      [](const Query &A, const Query &B) {
                          return A.Name < B.Name;
                      });
        }
    }

    // Change one byte without changing the length or _Z prefix.
    // Check every negative against all eligible names in the scope.
    void MakeAbsent(Query &Q, size_t Offset) const
    {
        const size_t Tail = Q.Name.size() - 2;
        for (size_t I = 0; I < Tail; ++I) {
            auto &Byte = Q.Name[2 + (I + Offset) % Tail];
            const char Saved = Byte;
            // Prefer lowercase edits, then visit every other non-NUL byte.
            for (unsigned Step = 0; Step < 255; ++Step) {
                Byte = static_cast<char>(1 + ('a' - 1 + Step) % 255);
                if (!Names.count(Q.Name)) {
                    Q.Expected = 0;
                    return;
                }
            }
            Byte = Saved;
        }
        throw std::runtime_error("Cannot produce a same-length miss");
    }

    Queries Sample(const Queries &Pool, size_t Count, unsigned MissPercent,
                   uint64_t Seed) const
    {
        Require(!Pool.empty() && Count && Count <= 1000000 &&
                MissPercent <= 100, "Invalid workload");
        std::mt19937_64 Random(Seed);
        Queries Batch;
        Batch.reserve(Count);
        for (size_t I = 0; I < Count; ++I) {
            Batch.push_back(Pool[Random() % Pool.size()]);
            if (I < Count * MissPercent / 100) {
                // Alternate trailing edits with edits distributed over
                // the remaining name. Keep the hit and miss pools aligned.
                const auto Tail = Batch.back().Name.size() - 2;
                MakeAbsent(Batch.back(), I % 2 ? I / 2 : Tail - 1);
            }
        }
        std::shuffle(Batch.begin(), Batch.end(), Random);
        return Batch;
    }
};

struct Composition {
    size_t Bytes = 0, Misses = 0, Probes = 0, Rejections = 0;
    explicit Composition(const Queries &Batch, size_t Objects)
    {
        for (const auto &Q : Batch) {
            Bytes += Q.Name.size();
            Misses += !Q.Expected;
            Probes += Q.Expected ? 1 + (Q.Expected >> 32) : Objects;
        }
        Rejections = Probes - (Batch.size() - Misses);
    }
};

} // namespace symbols

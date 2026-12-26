/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    workload.hpp

Abstract:

    Pack the synthetic ticker grids from hft-ticker-routing in directory
    order. The oracle uses the original ordinal independently of any map.

--*/

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace hft {

using Key = uint64_t;
using Book = uint32_t;
using Keys = std::vector<Key>;
constexpr Book Miss = UINT32_MAX;

template<class Text>
inline void Require(bool Condition, const Text &Message)
{
    if (!Condition) {
        throw std::runtime_error(Message);
    }
}

// A word-wise signature for matching inputs across builds.
inline uint64_t Signature(const Keys &Values)
{
    uint64_t Result = 0;
    for (Key Value : Values) {
        Result = (Result ^ Value) * 1099511628211ULL;
    }
    return Result;
}

inline Key Equity(unsigned Ordinal)
{
    unsigned Code = Ordinal * 7919 % 456976;
    Key Symbol = 0x2020202000000000ULL;
    for (unsigned Byte = 0; Byte < 4; ++Byte) {
        Symbol |= Key('A' + Code % 26) << (8 * Byte);
        Code /= 26;
    }
    return Symbol;
}

inline Keys Directory(bool Options, unsigned Roots)
{
    Keys Result;
    if (!Options) {
        Result.reserve(10000);
        for (unsigned Id = 0; Id < 10000; ++Id) {
            Result.push_back(Equity(Id));
        }
        return Result;
    }

    Require(Roots && Roots <= 1500, "Expected 1..1500 option roots");
    Result.reserve(Roots * 1000);
    // 2027-01-15 in days since 2000-01-01, including seven leap days.
    constexpr unsigned First = 27 * 365 + 7 + 14;
    for (unsigned Root = 0; Root < Roots; ++Root) {
        // Spell letters least significant first, then encode in base 27.
        Key Id = 0;
        unsigned Code = Root;
        for (unsigned Byte = 0; Byte < 3; ++Byte) {
            Id = Id * 27 + Code % 26 + 1;
            Code /= 26;
        }
        for (unsigned Week = 0; Week < 10; ++Week) {
            const Key Prefix = (Id << 44) | (Key(First + Week * 7) << 28);
            for (unsigned Strike = 50; Strike < 100; ++Strike) {
                const Key Call = Prefix | (Strike * 1000);
                Result.push_back(Call);
                Result.push_back(Call | (Key{1} << 27));
            }
        }
    }
    return Result;
}

inline Keys Reload(const Keys &Old, bool Options)
{
    // Reuse only retired IDs. Replace both sides of strike 50 with 100,
    // or the same fraction of equities with unused four-letter symbols.
    Require(Old.size() % 100 == 0, "Expected whole blocks of 100 books");
    Keys Next = Old;
    unsigned NewSymbol = 10000;
    for (size_t Base = 0; Base < Old.size(); Base += 100) {
        for (size_t Id = Base; Id < Base + 2; ++Id) {
            Next[Id] = Options ? Old[Id] + 50000 : Equity(NewSymbol++);
        }
    }
    return Next;
}

struct Trace {
    Keys Queries;
    std::vector<Book> Expected;
};

inline Trace Generate(const Keys &Members, bool Options, size_t Count,
                      bool Zipf, unsigned MissPct, unsigned Seed)
{
    Require(!Members.empty() && MissPct <= 100, "Invalid trace input");
    // Fix the draw and shuffle algorithms across standard libraries.
    std::mt19937_64 Random(Seed);
    auto Draw = [&](uint64_t Bound) {
        const auto Limit = UINT64_MAX - UINT64_MAX % Bound;
        uint64_t Value;
        do {
            Value = Random();
        } while (Value >= Limit);
        return Value % Bound;
    };

    std::vector<Book> Rank;
    std::vector<uint64_t> Cdf;
    if (Zipf) {
        Rank.resize(Members.size());
        std::iota(Rank.begin(), Rank.end(), 0u);
        for (size_t I = Rank.size(); I > 1; --I) {
            std::swap(Rank[I - 1], Rank[Draw(I)]);
        }
        // Fixed-point 1/rank weights. H(1,500,000) < 16.
        uint64_t Sum = 0;
        Cdf.reserve(Rank.size());
        for (size_t I = 1; I <= Rank.size(); ++I) {
            Sum += (uint64_t{1} << 56) / I;
            Cdf.push_back(Sum);
        }
    }

    Trace Result;
    Result.Queries.reserve(Count);
    Result.Expected.reserve(Count);
    while (Result.Queries.size() < Count) {
        Book Id;
        if (Zipf) {
            const auto Drawn = Draw(Cdf.back());
            const auto It = std::upper_bound(Cdf.begin(), Cdf.end(), Drawn);
            Id = Rank[It - Cdf.begin()];
        } else {
            Id = Book(Draw(Members.size()));
        }
        const auto Burst = Zipf ? 1 + Draw(4) : 1;
        for (unsigned I = 0; I < Burst && Result.Queries.size() < Count; ++I) {
            Key Query = Members[Id];
            const bool Absent = Draw(100) < MissPct;
            const auto Kind = Draw(3); // Keep the member sequence across rates.
            if (Absent) {
                if (Kind == 0) {
                    Query ^= Key{1} << 63;
                } else if (Options) {
                    Query += Kind == 1 ? 1 : 500;
                } else {
                    Query ^= Key{'A' ^ ' '} << 32;
                    if (Kind == 2) {
                        Query = (Query & ~Key{255}) | 'Z';
                    }
                }
            }
            Result.Queries.push_back(Query);
            Result.Expected.push_back(Absent ? Miss : Id);
        }
    }
    return Result;
}

} // namespace hft

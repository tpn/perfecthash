/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    route_bench.hpp

Abstract:

    Offline lookup workloads for the indexes defined in route_check.cpp.

--*/

#pragma once

#include <charconv>
#include <chrono>
#include <cmath>
#include <numeric>
#include <sstream>

namespace routing {

struct Workload {
    const char *Name;
    std::vector<Address> Queries;
    std::vector<Id> Expected;
    size_t Misses = 0;
    uint64_t Checksum = 14695981039346656037ULL;

    Workload(const char *Label, size_t Count) : Name(Label)
    {
        Queries.reserve(Count);
        Expected.reserve(Count);
    }

    void Add(const Address &Key, Id Value)
    {
        Queries.push_back(Key);
        Expected.push_back(Value);
        Misses += Value == 0;
        Checksum = (Checksum ^ Value) * 1099511628211ULL;
    }
};

using Streams = std::vector<Workload>;

Streams MakeStreams(const std::vector<Route> &Routes, unsigned Width,
                    size_t Count)
{
    const Radix Oracle(Routes);
    const Id Default = Oracle.DefaultRoute();
    Streams Tests;
    Tests.reserve(3);
    Tests.emplace_back("uniform", Count);
    Tests.emplace_back("zipf", Count);
    Tests.emplace_back(Default ? "default-only" : "miss", Count);

    std::mt19937_64 Random(12345);
    const auto AddressDraw = [&] {
        Address Key{};
        for (unsigned I = 0; I < Width; ++I) {
            Key[I] = static_cast<uint8_t>(Random());
        }
        return Key;
    };
    const auto Within = [&](const Route &Entry) {
        auto Key = AddressDraw();
        const auto Prefix = Mask(Key, Entry.Length);
        for (size_t J = 0; J < Width; ++J) {
            Key[J] = Entry.Network[J] | (Key[J] ^ Prefix[J]);
        }
        return Key;
    };

    // Retain the usual rejection stream on sparse snapshots. If it
    // stalls, sample directly from the disjoint gaps, weighted by their
    // share of the address space. Only a full covering has no gaps.
    std::vector<Route> Gaps;
    std::discrete_distribution<size_t> ChooseGap;
    const auto Negative = [&]() -> std::optional<Address> {
        if (Gaps.empty()) {
            for (unsigned I = 0; I < 4096; ++I) {
                const auto Key = AddressDraw();
                if (Oracle.Find(Key) == Default) {
                    return Key;
                }
            }
            Gaps = Oracle.Gaps();
            if (Gaps.empty()) {
                return std::nullopt;
            }
            std::vector<double> Weights;
            Weights.reserve(Gaps.size());
            for (const auto &Gap : Gaps) {
                Weights.push_back(std::ldexp(1.0, -int(Gap.Length)));
            }
            ChooseGap = std::discrete_distribution<size_t>(Weights.begin(),
                                                          Weights.end());
        }
        return Within(Gaps[ChooseGap(Random)]);
    };

    // Zipf(1) over a seeded permutation avoids correlating popularity
    // with the file's prefix-length order. Randomize the host bits. A
    // subprefix can win, so look up the final address in the oracle.
    std::vector<size_t> Order(Routes.size());
    std::iota(Order.begin(), Order.end(), size_t{0});
    std::vector<double> Cdf(Routes.size());
    double Total = 0;
    for (size_t I = 0; I < Order.size(); ++I) {
        std::swap(Order[I], Order[Random() % (I + 1)]);
        Total += 1.0 / static_cast<double>(I + 1);
        Cdf[I] = Total;
    }
    for (size_t I = 0; I < Count; ++I) {
        const auto Uniform = AddressDraw();
        Tests[0].Add(Uniform, Oracle.Find(Uniform));

        const double Draw = static_cast<double>(Random() >> 11) * 0x1p-53;
        const auto Rank = std::lower_bound(Cdf.begin(), Cdf.end(), Draw * Total);
        const auto &Entry = Routes[Order[Rank - Cdf.begin()]];
        const auto Key = Within(Entry);
        Tests[1].Add(Key, Oracle.Find(Key));

        if (Tests.size() == 3) {
            if (const auto Sample = Negative()) {
                Tests.back().Add(*Sample, Default);
            } else {
                std::cerr << "omitting " << Tests.back().Name
                          << " workload: all addresses have a more specific route\n";
                Tests.pop_back();
            }
        }
    }
    return Tests;
}

using Clock = std::chrono::steady_clock;

int64_t Elapsed(Clock::time_point Start)
{
    using namespace std::chrono;
    return duration_cast<nanoseconds>(Clock::now() - Start).count();
}

// Build once per index, then reuse each workload without measuring
// generation, warmup, validation, allocation, checksum or CSV formatting.
struct Run {
    std::ostream &Csv;
    const std::string &Platform;
    const char *Family;
    const std::vector<Route> &Routes;
    const Streams &Tests;
    size_t Repetitions;

    template<class Lookup>
    void Measure(const char *Name, int64_t Setup, size_t Bytes, Lookup Find)
    {
        for (const auto &Test : Tests) {
            std::vector<Id> Output(Test.Queries.size());
            std::vector<int64_t> Times(Repetitions);
            auto Pass = [&] {
                std::transform(Test.Queries.begin(), Test.Queries.end(),
                               Output.begin(), Find);
            };
            auto Verify = [&] {
                if (Output != Test.Expected) {
                    throw std::logic_error(std::string(Name) + " differs on " +
                                           Test.Name);
                }
            };
            Pass();
            Verify();
            for (auto &Time : Times) {
                const auto Start = Clock::now();
                Pass();
                Time = Elapsed(Start);
                Verify();
            }
            std::sort(Times.begin(), Times.end());
            const auto Lower = Times[(Repetitions - 1) / 2];
            const auto Median = Lower + (Times[Repetitions / 2] - Lower) / 2;
            Csv << Platform << ',' << Family << ',' << Test.Name << ','
                << Name << ',' << Routes.size() << ',' << Test.Queries.size()
                << ',' << Test.Misses << ',' << Setup << ',' << Median << ','
                << Bytes << ',' << Test.Checksum << '\n';
        }
    }

    template<class Index>
    void Compare(const char *Name)
    {
        const auto Start = Clock::now();
        const Index Table(Routes);
        const auto Setup = Elapsed(Start);
        Measure(Name, Setup, Table.Bytes(),
                [&](const Address &Key) { return Table.Find(Key); });
    }
};

template<class Char>
std::string Argument(const Char *Text)
{
    std::string Result;
    for (; *Text; ++Text) {
        if (*Text < 32 || *Text > 126 || *Text == ',' || *Text == '"') {
            throw std::invalid_argument("expected a printable ASCII CSV field");
        }
        Result.push_back(static_cast<char>(*Text));
    }
    if (Result.empty()) {
        throw std::invalid_argument("empty benchmark argument");
    }
    return Result;
}

size_t Positive(const std::string &Text)
{
    size_t Value = 0;
    const auto End = Text.data() + Text.size();
    const auto Parsed = std::from_chars(Text.data(), End, Value);
    if (Parsed.ec != std::errc{} || Parsed.ptr != End || !Value) {
        throw std::invalid_argument("expected a positive integer");
    }
    return Value;
}

template<class Char>
void Benchmark(Char **Args, unsigned Width)
{
    if (Argument(Args[3]) != "--bench") {
        throw std::invalid_argument("expected --bench");
    }
    const auto Platform = Argument(Args[4]);
    const auto Queries = Positive(Argument(Args[5]));
    const auto Repetitions = Positive(Argument(Args[6]));
    const auto Routes = Read(Args[2], Width);
    const auto Tests = MakeStreams(Routes, Width, Queries);
    std::ostringstream Csv;
    Csv.exceptions(std::ios::badbit | std::ios::failbit);
    Csv << "platform,family,workload,method,keys,queries,misses,build_ns,"
           "pass_ns,bytes,checksum\n";
    Run Trial{Csv, Platform, Width == 4 ? "ipv4" : "ipv6", Routes, Tests,
              Repetitions};
    Trial.Compare<Radix>("radix");
    Trial.Compare<Multibit>("multibit");
    Trial.Compare<Tiers>("tiered");
    if (Width == 4) {
        Trial.Compare<Dir248>("dir24-8");
    }
#ifdef NETWORKING_TEST_PHPREFIX
    const auto Start = Clock::now();
    const PrefixRoutes Table(Routes, false);
    const auto Setup = Elapsed(Start);
    if (Table.UsesChm()) {
        Trial.Measure("PhPrefix", Setup, Table.Bytes(),
                      [&](const Address &Key) { return Table.Find(Key); });
        Trial.Measure("PhPrefixScalar", Setup, Table.Bytes(),
                      [&](const Address &Key) { return Table.FindScalar(Key); });
    } else {
        std::cerr << "PhPrefix search exhausted, measuring sorted fallback\n";
        Trial.Measure("PhPrefixSorted", Setup, Table.Bytes(),
                      [&](const Address &Key) { return Table.Find(Key); });
    }
#endif
    if (!(std::cout << Csv.str() << std::flush)) {
        throw std::runtime_error("failed to write benchmark CSV");
    }
}

} // namespace routing

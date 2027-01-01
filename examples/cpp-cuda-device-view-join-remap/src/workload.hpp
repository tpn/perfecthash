/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    workload.hpp

Abstract:

    Generate disjoint 64-bit domains or read a sorted dimension, probe
    column and independently computed original-row oracle.

--*/

#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace join {

using Key = uint64_t;
using Row = uint32_t;
constexpr Row Miss = UINT32_MAX;

struct Options {
    Row Keys = 4096;
    Row Probes = 1000000;
    unsigned HitRate = 50;
    unsigned Repeats = 10;
    uint64_t Seed = 17;
    uint64_t BuildSeed = 23;
    uint64_t OrderSeed = 29;
    Row HashSeed = 31;
    bool Dense = false;
    bool Zipf = false;
    unsigned Parts = 0;
    Row Window = INT32_MAX;
    std::string Stage = "auto";
    std::string Method = "all";
    std::string Op = "both";
    const char *BuildFile = nullptr;
    const char *ProbeFile = nullptr;
    const char *OracleFile = nullptr;
};

inline Options Parse(int Argc, char **Argv)
{
    Options Opt;
    bool Generated = false;
    for (int I = 1; I < Argc; ++I) {
        const std::string Arg = Argv[I];
        auto Next = [&] {
            if (++I == Argc) {
                throw std::invalid_argument("Missing value for " + Arg);
            }
            return Argv[I];
        };
        auto Number = [&](uint64_t Min, uint64_t Max) {
            uint64_t Value = 0;
            const std::string Text = Next();
            const auto End = Text.data() + Text.size();
            const auto Result = std::from_chars(Text.data(), End, Value);
            if (Result.ec != std::errc{} || Result.ptr != End ||
                Value < Min || Value > Max) {
                throw std::invalid_argument("Invalid value for " + Arg);
            }
            return Value;
        };
        if (Arg == "--files") {
            Opt.BuildFile = Next();
            Opt.ProbeFile = Next();
            Opt.OracleFile = Next();
        } else if (Arg == "--keys") {
            Generated = true;
            Opt.Keys = Row(Number(1, INT32_MAX));
        } else if (Arg == "--probes") {
            Generated = true;
            Opt.Probes = Row(Number(1, INT32_MAX));
        } else if (Arg == "--hit-rate") {
            Generated = true;
            Opt.HitRate = unsigned(Number(0, 100));
        } else if (Arg == "--dense") {
            Generated = true;
            Opt.Dense = true;
        } else if (Arg == "--zipf") {
            Generated = true;
            Opt.Zipf = true;
        } else if (Arg == "--window") {
            Opt.Window = Row(Number(1, INT32_MAX));
        } else if (Arg == "--partitions") {
            if (I + 1 < Argc && std::string(Argv[I + 1]) == "auto") {
                ++I;
                Opt.Parts = 0;
            } else {
                Opt.Parts = unsigned(Number(1, 64));
                if (Opt.Parts != 1 && Opt.Parts != 16 &&
                    Opt.Parts != 32 && Opt.Parts != 64) {
                    throw std::invalid_argument("Expected auto, 1, 16, 32 or 64 partitions");
                }
            }
        } else if (Arg == "--seed") {
            Opt.Seed = Number(1, UINT64_MAX);
        } else if (Arg == "--build-seed") {
            Opt.BuildSeed = Number(1, UINT64_MAX);
        } else if (Arg == "--hash-seed") {
            Opt.HashSeed = Row(Number(1, UINT32_MAX));
        } else if (Arg == "--order-seed") {
            Opt.OrderSeed = Number(1, UINT64_MAX);
        } else if (Arg == "--repeats") {
            Opt.Repeats = unsigned(Number(1, 10000));
        } else if (Arg == "--stage") {
            Opt.Stage = Next();
            if (Opt.Stage != "auto" && Opt.Stage != "global" &&
                Opt.Stage != "shared" && Opt.Stage != "pilots" &&
                Opt.Stage != "persist") {
                throw std::invalid_argument("Unknown staging mode");
            }
        } else if (Arg == "--method") {
            Opt.Method = Next();
        } else if (Arg == "--op") {
            Opt.Op = Next();
            if (Opt.Op != "join" && Opt.Op != "remap" && Opt.Op != "both") {
                throw std::invalid_argument("Expected join, remap or both");
            }
        } else {
            throw std::invalid_argument("Unknown option " + Arg);
        }
    }
    if (Generated && Opt.BuildFile) {
        throw std::invalid_argument("Choose either files or generated keys");
    }
    return Opt;
}

template<class T>
std::vector<T> Read(const char *Path)
{
    std::ifstream File(Path, std::ios::ate | std::ios::binary);
    const std::streamoff Size = File.tellg();
    if (Size <= 0 || Size % sizeof(T) || Size / sizeof(T) > INT32_MAX) {
        throw std::runtime_error(std::string("Invalid column ") + Path);
    }
    std::vector<T> Values(size_t(Size) / sizeof(T));
    File.seekg(0);
    if (!File.read(reinterpret_cast<char *>(Values.data()), Size)) {
        throw std::runtime_error(std::string("Short read from ") + Path);
    }
    return Values;
}

struct Input {
    std::vector<Key> Keys, Probes;
    std::vector<Row> Payloads, Oracle;
    Key Min, Max;
    Row Hits;
    uint64_t Signature = 0;

    explicit Input(const Options &Opt)
    {
        if (Opt.BuildFile) {
            Keys = Read<Key>(Opt.BuildFile);
            Probes = Read<Key>(Opt.ProbeFile);
            Oracle = Read<Row>(Opt.OracleFile);
            if (Oracle.size() != Probes.size() ||
                std::adjacent_find(Keys.begin(), Keys.end(),
                                   std::greater_equal<Key>()) != Keys.end()) {
                throw std::runtime_error("Expected sorted unique keys and one oracle row per probe");
            }
            for (size_t I = 0; I < Probes.size(); ++I) {
                const auto It = std::lower_bound(Keys.begin(), Keys.end(), Probes[I]);
                const Row Expected = It != Keys.end() && *It == Probes[I] ?
                                     Row(It - Keys.begin()) : Miss;
                if (Oracle[I] != Expected) {
                    throw std::runtime_error("Incorrect row oracle at " + std::to_string(I));
                }
            }
        } else {
            Generate(Opt);
        }
        const auto Bounds = std::minmax_element(Keys.begin(), Keys.end());
        Min = *Bounds.first;
        Max = *Bounds.second;
        if (Max == UINT64_MAX ||
            std::find(Probes.begin(), Probes.end(), UINT64_MAX) != Probes.end()) {
            throw std::invalid_argument("UINT64_MAX is reserved for the empty map key");
        }
        // An untimed sequence fingerprint detects changes in the generated
        // probe order across standard library implementations.
        for (Key Value : Keys) {
            Signature = (Signature ^ Value) * 1099511628211ULL;
        }
        for (Key Value : Probes) {
            Signature = (Signature ^ Value) * 1099511628211ULL;
        }
        if (Opt.Op != "remap") {
            Payloads.reserve(Keys.size());
            for (Row I = 0; I < Keys.size(); ++I) {
                Payloads.push_back((I + 317u) * 2654435761u);
            }
        }
        Hits = Row(Oracle.size() - std::count(Oracle.begin(), Oracle.end(), Miss));
    }

    void Generate(const Options &Opt)
    {
        std::mt19937_64 Random(Opt.Seed);
        const Key Multiplier = Random() | 1;
        auto MakeKey = [&](Key I) {
            if (Opt.Dense) {
                return (Key(1) << 40) + I;
            }
            // Each step is bijective. Nonzero inputs exclude the sentinel.
            Key X = (I + 1) * Multiplier;
            X = (X ^ (X >> 30)) * 0xbf58476d1ce4e5b9ULL;
            X = (X ^ (X >> 27)) * 0x94d049bb133111ebULL;
            return ~(X ^ (X >> 31));
        };
        Keys.reserve(Opt.Keys);
        for (Row I = 0; I < Opt.Keys; ++I) {
            Keys.push_back(MakeKey(I));
        }
        std::uniform_int_distribution<Row> Pick(0, Opt.Keys - 1);
        // Select a power-of-two interval uniformly, then a rank within
        // it. Acceptance with probability interval_start/rank gives 1/rank.
        unsigned Levels = 0;
        for (Row N = Opt.Keys; N; N >>= 1) {
            ++Levels;
        }
        std::uniform_int_distribution<unsigned> Level(0, Levels - 1);
        auto Draw = [&] {
            if (!Opt.Zipf) {
                return Pick(Random);
            }
            for (;;) {
                const Row Start = 1u << Level(Random);
                const Row Rank = Start + (Row(Random()) & (Start - 1));
                if (Rank <= Opt.Keys &&
                    std::uniform_int_distribution<Row>(1, Rank)(Random) <= Start) {
                    return Rank - 1;
                }
            }
        };
        Oracle.resize(Opt.Probes, Miss);
        const auto HitCount = uint64_t(Opt.Probes) * Opt.HitRate / 100;
        for (size_t I = 0; I < HitCount; ++I) {
            Oracle[I] = Draw();
        }
        std::shuffle(Oracle.begin(), Oracle.end(), Random);
        Probes.reserve(Opt.Probes);
        for (Row Id : Oracle) {
            Probes.push_back(Id == Miss ? MakeKey(Key(Opt.Keys) + Draw()) :
                                         Keys[Id]);
        }
    }
};

} // namespace join

// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "workload.hpp"
#include "maps.hpp"
#include <algorithm>
#include <type_traits>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#ifdef GAME_CORE_PATH
#include <dlfcn.h>
#include <filesystem>
#endif

namespace game {

using Clock = std::chrono::steady_clock;

int64_t Elapsed(Clock::time_point Start)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - Start).count();
}

void Check(int32_t Status)
{
    if (Status < 0) {
        throw std::runtime_error("PerfectHash status " + std::to_string(Status));
    }
}

struct Pilot {
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Table{nullptr, PhOnlineJitReleaseTable};
    std::vector<Entry> Slots;
    uint64_t Bytes = 0;
    int64_t Compile = 0;

    Pilot(PH_ONLINE_JIT_CONTEXT *Context, const Workload &Data, bool Native)
    {
        PH_ONLINE_JIT_TABLE *Handle = nullptr;
        Check(PhOnlineJitCreateTable64Ex(
            Context, PhOnlineJitHashXorShiftMultiplyRX, Data.Keys.data(),
            Data.Keys.size(), PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT, &Handle));
        Table.reset(Handle);
        if (Native) {
            const auto Start = Clock::now();
            Check(PhOnlineJitCompileTable(Context, Handle,
                PhOnlineJitBackendRawDogJit, 1, PhOnlineJitMaxIsaAuto));
            Compile = Elapsed(Start);
        }
        PH_ONLINE_JIT_TABLE_METRICS Metrics{};
        Metrics.SizeOfStruct = sizeof(Metrics);
        Check(PhOnlineJitGetTableMetrics(Handle, &Metrics));
        Slots.resize(Data.Keys.size(), {0, Miss});
        for (size_t I = 0; I < Slots.size(); ++I) {
            const auto Id = Index(Data.Keys[I]);
            if (Id >= Slots.size() || Slots[Id].Output != Miss) {
                throw std::runtime_error("invalid permutation");
            }
            Slots[Id] = {Data.Keys[I], Data.Payloads[I]};
        }
        Bytes = Metrics.TableDataSizeInBytes + Slots.capacity() * sizeof(Entry);
    }

    uint32_t Index(Key Input) const
    {
        uint32_t Slot;
        Check(PhOnlineJitIndex64(Table.get(), Input, &Slot));
        return Slot;
    }

    Value Find(Key Input) const
    {
        const auto Id = Index(Input);
        return Id < Slots.size() && Slots[Id].Input == Input
            ? Slots[Id].Output : Miss;
    }
};

// Each archetype has at most 17 outgoing edges. Empty entries terminate
// unsuccessful probes, including when the requested component is UINT32_MAX.
struct EdgeMap {
    struct Edge {
        uint32_t Component;
        uint32_t Target = UINT32_MAX;
    };
    static constexpr uint32_t Width = 32;
    std::vector<Edge> Edges;
    size_t Bytes;

    static uint32_t Home(uint32_t Component)
    {
        return (Component * 2654435761u) >> 27;
    }

    explicit EdgeMap(const Workload &Data)
    {
        Edges.resize(Data.Sources * Width);
        for (size_t I = 0; I < Data.Keys.size(); ++I) {
            const auto Input = Data.Keys[I];
            const auto Component = uint32_t(Input);
            auto *Base = Edges.data() + (Input >> 32) * Width;
            auto Id = Home(Component);
            while (Base[Id].Target != UINT32_MAX) {
                Id = (Id + 1) % Width;
            }
            Base[Id] = {Component, uint32_t(Data.Payloads[I])};
        }
        Bytes = Edges.capacity() * sizeof(Edge);
    }

    Value Find(Key Input) const
    {
        if ((Input >> 32) >= Edges.size() / Width) {
            return Miss;
        }
        const auto *Base = Edges.data() + (Input >> 32) * Width;
        const auto Component = uint32_t(Input);
        auto Id = Home(Component);
        while (Base[Id].Target != UINT32_MAX) {
            if (Base[Id].Component == Component) {
                return Base[Id].Target;
            }
            Id = (Id + 1) % Width;
        }
        return Miss;
    }
};

struct Trial {
    const char *Name;
    const Workload &Data;
    unsigned Repeats;

    template<class Build>
    void Run(const char *Method, Build Construct) const
    {
        std::vector<Value> Result(Data.Probes.size());
        const auto Start = Clock::now();
        const auto Index = Construct();
        const int64_t Setup = Elapsed(Start);
        int64_t Compile = 0;
        if constexpr (std::is_same_v<decltype(Index), const Pilot>) {
            Compile = Index.Compile;
        }
        for (size_t I = 0; I < Data.Keys.size(); ++I) {
            if (Index.Find(Data.Keys[I]) != Data.Payloads[I]) {
                throw std::runtime_error("wrong build result");
            }
        }
        if constexpr (std::is_same_v<decltype(Index), const EdgeMap>) {
            if (Index.Find(Key(Data.Sources) << 32) != Miss) {
                throw std::runtime_error("unexpected edge for unknown archetype");
            }
        }
        // Encode each query using the preceding correct result. Every
        // implementation must follow the same chain, including on misses.
        std::vector<Key> Encoded = Data.Probes;
        for (size_t I = 1; I < Encoded.size(); ++I) {
            Encoded[I] ^= Data.Expected[I - 1];
        }
        std::vector<int64_t> Samples, Chains;
        for (unsigned Pass = 0; Pass <= Repeats; ++Pass) {
            const auto Begin = Clock::now();
            for (size_t I = 0; I < Data.Probes.size(); ++I) {
                Result[I] = Index.Find(Data.Probes[I]);
            }
            const auto Time = Elapsed(Begin);
            if (Result != Data.Expected) {
                throw std::runtime_error(std::string("wrong result in ") + Method);
            }
            Value Last = 0;
            const auto ChainStart = Clock::now();
            for (size_t I = 0; I < Encoded.size(); ++I) {
                Last = Index.Find(Encoded[I] ^ Last);
                Result[I] = Last;
            }
            const auto Chain = Elapsed(ChainStart);
            if (Result != Data.Expected) {
                throw std::runtime_error("dependent lookup failed");
            }
            if (Pass) {
                Samples.push_back(Time);
                Chains.push_back(Chain);
            }
        }
        std::sort(Samples.begin(), Samples.end());
        std::sort(Chains.begin(), Chains.end());
        std::cout << Name << ',' << Data.Keys.size() << ',' << Result.size()
                  << ',' << Data.Misses << ',' << Method << ",1," << Setup
                  << ',' << Samples[Samples.size() / 2] << ',' << Index.Bytes
                  << ',' << Compile << ',' << Chains[Chains.size() / 2] << '\n';
    }
};

void Compare(const Trial &Test, PH_ONLINE_JIT_CONTEXT *Context,
             bool Edges, bool Native)
{
    const auto &Data = Test.Data;
    Test.Run("unordered", [&] { return Dictionary<Standard>(Data); });
#ifdef GAME_ABSL
    Test.Run("flat", [&] { return Dictionary<Flat>(Data); });
#endif
    if (Edges) {
        Test.Run("per-archetype", [&] { return EdgeMap(Data); });
    }
    Test.Run("pilot", [&] { return Pilot(Context, Data, false); });
    if (Native) {
        Test.Run("rawdog-jit", [&] { return Pilot(Context, Data, true); });
    }
}

uint32_t Number(const std::string &Arg, uint32_t Min, uint32_t Max)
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

} // namespace game

int main(int Argc, char **Argv)
try {
    using namespace game;
    if (Argc != 5 && !(Argc == 6 && std::string(Argv[5]) == "--rawdog-jit")) {
        throw std::invalid_argument(
            "game-cpu keys queries miss-percent repeats [--rawdog-jit]");
    }
    const char *Cuda = std::getenv("PERFECT_HASH_PILOT_CUDA");
    if (Cuda && std::string(Cuda) == "1") {
        throw std::invalid_argument("unset PERFECT_HASH_PILOT_CUDA for CPU builds");
    }
    const auto Count = Number(Argv[1], 10000, 250000);
    const auto Queries = Number(Argv[2], 1, 10000000);
    const auto Rate = Number(Argv[3], 0, 100);
    const auto Repeats = Number(Argv[4], 1, 101);
#ifdef GAME_CORE_PATH
    // A loader override can choose an earlier runtime whose Pilot compile
    // call succeeds without installing native code.
    if (Argc == 6) {
        Dl_info Info{};
        const auto Compile = dlsym(RTLD_DEFAULT, "PhOnlineJitCompileTable");
        if (!Compile || !dladdr(Compile, &Info) || !Info.dli_fname ||
            !std::filesystem::equivalent(Info.dli_fname, GAME_CORE_PATH)) {
            throw std::runtime_error("RawDog requires the configured SDK runtime");
        }
    }
#endif
    PH_ONLINE_JIT_CONTEXT *Raw = nullptr;
    Check(PhOnlineJitOpen(&Raw));
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Context(Raw, PhOnlineJitClose);
    std::cout << "workload,keys,queries,misses,method,exact,setup_ns,pass_ns,"
                 "bytes,compile_ns,chain_ns\n";
    for (auto Kind : {Domain::Shader, Domain::Asset, Domain::Edge,
                      Domain::Updated}) {
        const char *Name = Kind == Domain::Shader ? "shader64" :
                           Kind == Domain::Asset ? "asset64" :
                           Kind == Domain::Edge ? "ecs" : "ecs-rebuild";
        const Workload Data(Kind, Count, Queries, Rate);
        Compare({Name, Data, Repeats}, Raw,
                Kind == Domain::Edge || Kind == Domain::Updated, Argc == 6);
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "workload.hpp"
#include <charconv>
#include <chrono>
#include <iostream>
#include <memory>
#include <sys/resource.h>

namespace {
using namespace symbols;
using Clock = std::chrono::steady_clock;

template<bool Stored>
struct Search {
    const Scope &Objects;

    size_t Bytes() const
    {
        size_t Total = 0;
        for (const auto *Part : Objects) {
            Total += Stored ? Part->File().PackedSize() : Part->File().Bytes();
        }
        return Total;
    }

    void Discard() const
    {
        for (const auto *Part : Objects) {
            Part->File().DropPages();
        }
    }

    // Only the C string reaches the search. Charge one length scan or
    // one GNU hash per scope, independent of how many objects it visits.
    [[gnu::noinline]] uint64_t Lookup(const char *Name) const
    {
        if constexpr (Stored) {
            const auto Length = std::strlen(Name);
            const Filter Test(Name, Length);
            for (size_t I = 0; I < Objects.size(); ++I) {
                if (const auto Id = Objects[I]->Find(Name, Length, Test)) {
                    return Result(I, Id);
                }
            }
        } else {
            const auto Code = Hash(Name);
            for (size_t I = 0; I < Objects.size(); ++I) {
                if (const auto Id = Objects[I]->File().Find(Name, Code)) {
                    return Result(I, Id);
                }
            }
        }
        return 0;
    }
};

struct Usage {
    rusage Stats{};
    Usage()
    {
        Require(getrusage(RUSAGE_THREAD, &Stats) == 0, "getrusage failed");
    }
};

// Keep costs of constructing the workload and checking the results separate.
// Give lookup only a pointer to a terminated name. The search must compute
// any needed length or hash itself.
template<bool Stored>
void Run(const Search<Stored> &Table, const Queries &Batch, const char *Placement,
         size_t Objects, unsigned Pct, uint64_t Seed)
{
    const auto Stats = Composition(Batch, Objects);
    const auto Bytes = Table.Bytes();
    std::vector<uint64_t> Results(Batch.size());
    uint64_t Signature = 14695981039346656037ull;
    for (const auto &Q : Batch) {
        for (const unsigned char C : Q.Name) {
            Signature = (Signature ^ C) * 1099511628211ull;
        }
        Signature *= 1099511628211ull;
    }
    auto Record = [&](const char *Kind, int Pass, size_t First, size_t Count) {
        if (Pass == 0) {
            Table.Discard();
        }
        const Usage Before;
        const auto Start = Clock::now();
        for (size_t I = 0; I < Count; ++I) {
            Results[I] = Table.Lookup(Batch[First + I].Name.c_str());
        }
        const auto End = Clock::now();
        const Usage After;
        for (size_t I = 0; I < Count; ++I) {
            Require(Results[I] == Batch[First + I].Expected,
                    "Wrong symbol or winning object");
        }
        const auto Ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            End - Start).count();
        const auto &Sample = Batch[First];
        const size_t Probes = Count > 1 ? Stats.Probes :
            Sample.Expected ? 1 + (Sample.Expected >> 32) : Objects;
        const size_t Misses = Count > 1 ? Stats.Misses : !Sample.Expected;
        std::cout << (Stored ? "ph" : "gnu") << ',' << Seed << ',' << Objects << ',' << Placement << ',' << Pct
                  << ',' << Signature << ',' << Bytes << ',' << Kind << ','
                  << Pass << ',' << First << ',' << Count << ','
                  << (Count > 1 ? Stats.Bytes : Sample.Name.size()) << ','
                  << Misses << ',' << Probes << ','
                  << Probes - (Count - Misses) << ',' << Ns << ','
                  << After.Stats.ru_minflt - Before.Stats.ru_minflt << ','
                  << After.Stats.ru_majflt - Before.Stats.ru_majflt << '\n';
    };
    // Each cold observation starts from new private page faults. The file
    // cache, heap allocations and parsed object headers remain available.
    for (const bool Miss : {false, true}) {
        const auto It = std::find_if(Batch.begin(), Batch.end(),
            [=](const Query &Q) { return !Q.Expected == Miss; });
        if (It != Batch.end()) {
            Record(Miss ? "single_miss" : "single_hit", 0,
                   size_t(It - Batch.begin()), 1);
        }
    }
    for (int Pass = 0; Pass <= 5; ++Pass) {
        Record("batch", Pass, 0, Batch.size());
    }
}

void Compare(const Scope &Objects, const Queries &Batch, const char *Label,
             unsigned Pct, uint64_t Seed, bool Reverse)
{
    const auto N = Objects.size();
    if (Reverse) {
        Run(Search<true>{Objects}, Batch, Label, N, Pct, Seed);
        Run(Search<false>{Objects}, Batch, Label, N, Pct, Seed);
    } else {
        Run(Search<false>{Objects}, Batch, Label, N, Pct, Seed);
        Run(Search<true>{Objects}, Batch, Label, N, Pct, Seed);
    }
}

void Visit(const Scope &Objects, uint64_t Seed, bool Reverse)
{
    const auto N = Objects.size();
    const Workload Set(Objects);
    Require(!Set.Late.empty(), "Owner needs unique mangled names");
    for (auto *Pool : {&Set.Late, &Set.Mixed, &Set.Shared}) {
        if (Pool->empty()) {
            continue;
        }
        const auto Label = Pool == &Set.Late ? "late" :
                           Pool == &Set.Mixed ? "mixed" : "shared";
        for (unsigned Pct : {0, 50, 100}) {
            auto Batch = Set.Sample(*Pool, 10000, Pct, Seed);
            Compare(Objects, Batch, Label, Pct, Seed, Reverse);
            if (Pool == &Set.Late && N > 1) {
                Scope Early(Objects);
                std::rotate(Early.begin(), Early.end() - 1, Early.end());
                for (auto &Q : Batch) {
                    Q.Expected = static_cast<uint32_t>(Q.Expected);
                }
                Compare(Early, Batch, "early", Pct, Seed, Reverse);
            }
        }
    }
}
} // namespace

int main(int Argc, char **Argv)
try {
    if (Argc == 4 && std::string_view(Argv[1]) == "build") {
        const Object File(Argv[2]);
        Require(!File.PackedData(), "Object already contains .ph.hash");
        const auto Data = BuildSection(File);
        persistent::Save(Argv[3], Data);
        return 0;
    }
    const bool Reverse = Argc >= 2 && std::string_view(Argv[1]) == "bench-reverse";
    Require(Argc >= 4 && Argc <= 153 &&
            (Reverse || std::string_view(Argv[1]) == "bench"),
            "elf-index build input.so output.ph.hash | "
            "bench[-reverse] seed owner.so [peers]");
    uint64_t Seed = 0;
    const auto *End = Argv[2] + std::strlen(Argv[2]);
    const auto Parse = std::from_chars(Argv[2], End, Seed);
    Require(Parse.ec == std::errc{} && Parse.ptr == End, "Invalid seed");
    std::vector<std::unique_ptr<Object>> Files;
    std::vector<Section> Sections;
    for (int I = 3; I < Argc; ++I) {
        Files.push_back(std::make_unique<Object>(Argv[I]));
        Sections.emplace_back(*Files.back());
        Sections.back().Verify();
    }
    std::cout << "method,seed,objects,placement,batch_miss_pct,signature,section_bytes,"
                 "kind,pass,first,queries,name_bytes,misses,probes,rejections,"
                 "ns,minor_faults,major_faults\n";
    for (size_t N = 1; N <= Files.size(); ++N) {
        if (N != 1 && N != 2 && N != 5 && N != 10 && N != 20 &&
            N != 50 && N != 100 && N != Files.size()) {
            continue;
        }
        Scope Objects;
        for (size_t I = 1; I < N; ++I) {
            Objects.push_back(&Sections[I]);
        }
        Objects.push_back(&Sections.front());
        Visit(Objects, Seed, Reverse);
    }
    Require(std::cout.flush().good(), "Failed to write benchmark CSV");
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

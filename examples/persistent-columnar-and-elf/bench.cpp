// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "benchmark.hpp"
#include "build.hpp"
#include <absl/container/flat_hash_map.h>
#include <absl/container/internal/hashtable_debug.h>
#include <cstdlib>
#include <string>

using namespace persistent;

// Charge construction, compilation and slot scatter to this control.
// A mapped dictionary has no live PH_ONLINE_JIT_TABLE to compile.
static void RunSdk(Trial &T, const char *Path)
{
    const auto Start = Clock::now();
    auto Keys = Load<Key>(Path, UINT32_MAX);
    const LiveTable Live(Keys);
    auto *Table = Live.Handle.get();
    PH_ONLINE_JIT_BACKEND Backend{};
    uint32_t Width = 0;
    PH_ONLINE_JIT_COMPILE_FLAGS Flags{};
    Flags.DeepPrefetchBatch = 1;
    Require(!PhOnlineJitCompileTableEx(Live.Context.get(), Table,
                PhOnlineJitBackendRawDogJit, 16, PhOnlineJitMaxIsaAuto,
                &Flags, &Backend, &Width) &&
            Backend == PhOnlineJitBackendRawDogJit && Width == 16,
            "sdk-d32 requires RawDog with D32 support");

    std::vector<PH_ONLINE_JIT_ENTRY64> Entries(Keys.size());
    {
        std::vector<Row> Slots(Keys.size());
        Require(!PhOnlineJitIndex64Batch(Table, Keys.data(), Keys.size(),
                                         Slots.data()), "Cannot index keys");
        for (size_t I = 0; I < Keys.size(); ++I) {
            Require(Slots[I] < Keys.size(), "Invalid slot");
            Entries[Slots[I]] = {Keys[I], Row(I), 0};
        }
    }
    std::vector<Key>().swap(Keys);
    PH_ONLINE_JIT_TABLE_METRICS Metrics{};
    Metrics.SizeOfStruct = sizeof(Metrics);
    Require(!PhOnlineJitGetTableMetrics(Table, &Metrics), "Cannot size table");
    const auto Bytes = Metrics.TableDataSizeInBytes +
                       sizeof(PH_ONLINE_JIT_ENTRY64) * Entries.size();
    PH_ONLINE_JIT_VERIFY Verify{};
    Verify.SizeOfStruct = sizeof(Verify);
    Verify.NumberOfSlots = Entries.size();
    Verify.Entries = Entries.data();
    T.Measure(Start, Clock::now(), Entries.size(), Bytes, [&] {
        Require(!PhOnlineJitLookupExact64(Table, T.Probes.data(),
                    T.Probes.size(), &Verify, T.Output.data()),
                "SDK exact lookup failed");
    }, [] {});
}

int main(int Argc, char **Argv)
try {
    Require(Argc == 5, "bench mmap|mmap-batch|sdk-d32|absl|absl-prefetch "
                       "index.ph|keys.u64 probes.u64 oracle.u32");
    Trial T(Argv);
    if (T.Method == "sdk-d32") {
        const auto *Cuda = std::getenv("PERFECT_HASH_PILOT_CUDA");
        Require(!Cuda || std::string(Cuda) != "1",
                "set PERFECT_HASH_PILOT_CUDA=0 for CPU measurements");
    }
    auto Execute = [&] {
        if (T.Method == "sdk-d32") {
            RunSdk(T, Argv[2]);
        } else if (T.Method == "mmap" || T.Method == "mmap-batch") {
            const auto Start = Clock::now();
            const Mapping File(Argv[2]);
            const View Index(File.Data, File.Size);
            T.Measure(Start, Clock::now(), Index.H.Count, File.Size, [&] {
                if (T.Method == "mmap-batch") {
                    Index.FindBatch(T.Probes.data(), T.Probes.size(),
                                    T.Output.data());
                } else {
                    for (size_t I = 0; I < T.Probes.size(); ++I) {
                        T.Output[I] = Index.Find(T.Probes[I]);
                    }
                }
            }, [] {});
        } else if (T.Method == "absl" || T.Method == "absl-prefetch") {
            const auto Start = Clock::now();
            absl::flat_hash_map<Key, Row> Map;
            {
                const Mapping File(Argv[2]);
                const size_t Count = File.Size / sizeof(Key);
                Require(Count <= UINT32_MAX && File.Size % sizeof(Key) == 0,
                        "Invalid key count");
                Map.reserve(Count);
                for (size_t I = 0; I < Count; ++I) {
                    const auto Input = Read<Key>(File.Data + sizeof(Key) * I);
                    Map.emplace(Input, Row(I));
                }
                Require(Map.size() == Count, "Duplicate keys");
            }
            const auto Bytes = absl::container_internal::AllocatedByteSize(Map);
            const auto Lookup = [&](size_t I) {
                const auto It = Map.find(T.Probes[I]);
                T.Output[I] = It == Map.end() ? Miss : It->second;
            };
            T.Measure(Start, Clock::now(), Map.size(), Bytes + sizeof(Map), [&] {
                if (T.Method == "absl-prefetch") {
                    for (size_t I = 0; I < T.Probes.size(); ++I) {
                        if (I + 32 < T.Probes.size()) {
                            Map.prefetch(T.Probes[I + 32]);
                        }
                        Lookup(I);
                    }
                } else {
                    for (size_t I = 0; I < T.Probes.size(); ++I) {
                        Lookup(I);
                    }
                }
            }, [] {});
        } else {
            throw std::runtime_error("Unknown method");
        }
    };
    Execute();
    T.Warmup = false;
    Execute();
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

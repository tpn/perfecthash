// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "benchmark.hpp"
#include <absl/container/flat_hash_map.h>
#include <absl/container/internal/hashtable_debug.h>

using namespace persistent;

int main(int Argc, char **Argv)
try {
    Require(Argc == 5, "bench mmap|absl index.ph|keys.u64 probes.u64 oracle.u32");
    Trial T(Argv);
    auto Execute = [&] {
        if (T.Method == "mmap") {
            const auto Start = Clock::now();
            const Mapping File(Argv[2]);
            const View Index(File.Data, File.Size);
            T.Measure(Start, Clock::now(), Index.H.Count, File.Size, [&] {
                for (size_t I = 0; I < T.Probes.size(); ++I) {
                    T.Output[I] = Index.Find(T.Probes[I]);
                }
            }, [] {});
        } else if (T.Method == "absl") {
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
            T.Measure(Start, Clock::now(), Map.size(), Bytes + sizeof(Map), [&] {
                for (size_t I = 0; I < T.Probes.size(); ++I) {
                    const auto It = Map.find(T.Probes[I]);
                    T.Output[I] = It == Map.end() ? Miss : It->second;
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

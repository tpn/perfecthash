// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "bench.hpp"
#include "pthash.hpp"

namespace hpc {

void Pt(const Run &B)
{
    using Hash = pthash::dense_partitioned_phf<pthash::xxhash_128,
        pthash::opt_bucketer, pthash::R_int, true>;
    const auto &W = B.W;
    const auto N = W.Keys.size();
    const auto Q = W.Probes.size();
    Require(N >= 65536, "dense PTHash baseline needs at least 65536 keys");
    pthash::build_configuration Config;
    Config.seed = 23;
    Config.lambda = 5;
    Config.alpha = 0.97;
    Config.num_threads = B.Threads;
    Config.verbose = false;
    Config.dense_partitioning = true;
    std::vector<Row> Out(Q);
    Timer Start;
    Hash H;
    H.build_in_internal_memory(W.Keys.begin(), N, Config);
    const auto Build = Start.Ns();
    const size_t Bytes = (H.num_bits()+7)/8;
    std::vector<bool> Seen(N);
    for (Key K : W.Keys) {
        const auto Slot = H(K);
        Require(Slot < N && !Seen[Slot], "invalid PTHash permutation");
        Seen[Slot] = true;
    }
    if (!W.Misses) {
        B.Measure({"pthash", "index", Bytes, 0, 0, Build, Build}, [&] {
#pragma omp parallel for schedule(static)
            for (int64_t I = 0; I < int64_t(Q); ++I) {
                Out[I] = H(W.Probes[I]);
            }
        }, [&] {
            for (size_t I = 0; I < Q; ++I) {
                Require(Out[I] == H(W.Keys[W.Expected[I]]), "invalid PTHash index");
            }
        });
    }
    Timer Layout;
    std::vector<Key> Ordered(N);
    std::vector<Row> Rows(N);
#pragma omp parallel for schedule(static)
    for (int64_t I = 0; I < int64_t(N); ++I) {
        const auto Slot = H(W.Keys[I]);
        Ordered[Slot] = W.Keys[I];
        Rows[Slot] = I;
    }
    B.Measure({"pthash", "checked", Bytes, 8*N, 4*N, Build+Layout.Ns(), Build}, [&] {
#pragma omp parallel for schedule(static)
        for (int64_t I = 0; I < int64_t(Q); ++I) {
            const auto Slot = H(W.Probes[I]);
            Out[I] = Slot < N && Ordered[Slot] == W.Probes[I] ? Rows[Slot] : Miss;
        }
    }, [&] { Require(Out == W.Expected, "PTHash mismatch"); });
}

} // namespace hpc

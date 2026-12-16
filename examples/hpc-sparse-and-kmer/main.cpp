// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "bench.hpp"
#include <atomic>
#include <charconv>
#include <omp.h>

namespace hpc {

Row Parse(const std::string &Text, Row Min, Row Max)
{
    Row N{};
    const auto End = Text.data() + Text.size();
    const auto Result = std::from_chars(Text.data(), End, N);
    Require(Result.ec == std::errc{} && Result.ptr == End &&
            N >= Min && N <= Max, "number out of range");
    return N;
}

Row Search(const Workload &W, Key K)
{
    const Row R = K >> 32;
    const auto Begin = W.Columns.begin();
    const auto End = Begin + W.Starts[R+1];
    const auto It = std::lower_bound(Begin + W.Starts[R], End, Row(K));
    return It != End && *It == Row(K) ? Row(It - Begin) : Miss;
}

void Cpu(const Run &B)
{
    const auto &W = B.W;
    const auto N = W.Keys.size();
    const auto Q = W.Probes.size();
    std::vector<Row> Out(W.Expected.size());
    const auto Validate = [&] {
        Require(Out == W.Expected, "incorrect output");
    };

    const auto Assembly = [&](Sample S, auto Resolve) {
        B.Measure(S, [&] {
            std::fill(Out.begin(), Out.end(), 0);
#pragma omp parallel for schedule(static)
            for (int64_t I = 0; I < int64_t(Q); ++I) {
                const Row Id = Resolve(I);
                if (Id < N) {
#pragma omp atomic update
                    ++Out[Id];
                }
            }
        }, Validate);
    };
    if (W.Assembly) {
        Assembly({"csr", "assembly", 4*(W.Starts.size()+N), 0, 4*N},
                 [&](size_t I) { return Search(W, W.Probes[I]); });
        Timer T;
        std::vector<Row> Scatter(Q);
#pragma omp parallel for schedule(static)
        for (int64_t I = 0; I < int64_t(Q); ++I) {
            Scatter[I] = Search(W, W.Probes[I]);
        }
        const auto Setup = T.Ns();
        Assembly({"scatter", "assembly", 4*Q, 0, 4*N, Setup, Setup},
                 [&](size_t I) { return Scatter[I]; });
    }

    Timer Start;
    Table T;
    T.Build(W, B.Threads, false);
    const auto Build = Start.Ns();
    PH_ONLINE_JIT_TABLE_METRICS Metrics{};
    Metrics.SizeOfStruct = sizeof(Metrics);
    Check(PhOnlineJitGetTableMetrics(T.Handle, &Metrics));
#if defined(__aarch64__) || defined(_M_ARM64)
    const auto Isa = PhOnlineJitMaxIsaSve2;
#else
    const auto Isa = PhOnlineJitMaxIsaAvx512;
#endif
    Check(PhOnlineJitCompileTable(T.Context, T.Handle, PhOnlineJitBackendRawDogJit,
                                  0, Isa));
    Sample S{"pilot-cpu", "index", size_t(Metrics.TableDataSizeInBytes),
             0, 0, Start.Ns(), Build};
    constexpr size_t Chunk = 4096;
    const auto Batch = [&](const std::vector<Key> &In, auto Consume) {
        std::atomic<bool> Failed{false};
#pragma omp parallel for schedule(static)
        for (int64_t Begin = 0; Begin < int64_t(In.size()); Begin += Chunk) {
            Row Ids[Chunk];
            const auto Count = std::min(Chunk, In.size() - Begin);
            if (PhOnlineJitIndex64Batch(T.Handle, In.data()+Begin, Count, Ids)) {
                Failed.store(true);
                continue;
            }
            for (size_t J = 0; J < Count; ++J) {
                Consume(Begin+J, Ids[J]);
            }
        }
        Require(!Failed.load(), "batch lookup failed");
    };

    // Capture a permutation oracle outside timed queries. A repeated
    // destination would otherwise make parallel dictionary writes unsafe.
    std::vector<Row> Slots(N);
    Batch(W.Keys, [&](size_t I, Row Slot) { Slots[I] = Slot; });
    std::vector<bool> Seen(N);
    for (Row Slot : Slots) {
        Require(Slot < N && !Seen[Slot], "invalid permutation");
        Seen[Slot] = true;
    }
    if (!W.Assembly && !W.Misses) {
        B.Measure(S, [&] {
            Batch(W.Probes, [&](size_t I, Row Slot) { Out[I] = Slot; });
        }, [&] {
            for (size_t I = 0; I < Q; ++I) {
                Require(Out[I] == Slots[W.Expected[I]], "invalid index");
            }
        });
    }

    Timer Layout;
    std::vector<Key> Ordered(W.Assembly ? 0 : N);
    std::vector<Row> Rows(N);
    Batch(W.Keys, [&](size_t I, Row Slot) {
        Rows[Slot] = Row(I);
        if (!W.Assembly) {
            Ordered[Slot] = W.Keys[I];
        }
    });
    S.Setup += Layout.Ns();
    S.Mode = W.Assembly ? "assembly" : "checked";
    S.Payload = 4*N;
    S.Verification = 8*Ordered.size();
    if (W.Assembly) {
        S.IndexBytes += 4*N;
    }
    B.Measure(S, [&] {
        if (W.Assembly) {
            std::fill(Out.begin(), Out.end(), 0);
        }
        Batch(W.Probes, [&](size_t I, Row Slot) {
            if (W.Assembly) {
                if (Slot < N) {
#pragma omp atomic update
                    ++Out[Rows[Slot]];
                }
            } else {
                Out[I] = Slot < N && Ordered[Slot] == W.Probes[I] ? Rows[Slot] : Miss;
            }
        });
    }, Validate);
}

} // namespace hpc

int main(int argc, char **argv) try
{
    using namespace hpc;
    Require(argc == 3 || argc == 5,
            "usage: sparse-bench hex|tet SIDE, matrix FILE, or keys N Q MISS_PERCENT");
    const std::string Kind = argv[1];
    Workload W;
    if (Kind == "keys" && argc == 5) {
        W.Dictionary(Parse(argv[2], 1024, 600000000),
                     Parse(argv[3], 1, 600000000), Parse(argv[4], 0, 100));
    } else {
        Require(argc == 3, "unexpected arguments");
        if (Kind == "matrix") {
            W.Matrix(argv[2]);
        } else {
            Require(Kind == "hex" || Kind == "tet", "unknown workload");
            W.Mesh(Parse(argv[2], 1, 160), Kind == "tet");
        }
        W.Assemble();
    }
    omp_set_dynamic(0);
    std::cout << "method,mode,keys,probes,misses,threads,index_bytes,"
                 "verification_bytes,payload_bytes,setup_ns,pass_ns,build_ns\n";
    Cpu({W, Row(omp_get_max_threads()), 7});
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

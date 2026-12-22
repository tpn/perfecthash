// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "bench.hpp"
#if !defined(WITH_CUDA) && !defined(WITH_PTHASH)
#include "pipeline.hpp"
#endif
#include <atomic>
#include <cstdlib>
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

template<class T>
void Save(const std::string &Path, const std::vector<T> &Values)
{
    std::ofstream File;
    File.exceptions(std::ios::failbit | std::ios::badbit);
    File.open(Path, std::ios::binary);
    File.write(reinterpret_cast<const char *>(Values.data()), Values.size()*sizeof(T));
    File.close();
}

void Pt(const Run &B);
void Gpu(const Run &B);

#if !defined(WITH_CUDA) && !defined(WITH_PTHASH)
int Cpu(const Run &B, bool Pipeline)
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
#pragma omp atomic
                    ++Out[Id];
                }
            }
        }, Validate);
    };
    if (!W.Starts.empty() && !W.Assembly) {
        B.Measure({"csr", "checked", 4*(W.Starts.size()+N)}, [&] {
#pragma omp parallel for schedule(static)
            for (int64_t I = 0; I < int64_t(Q); ++I) {
                Out[I] = Search(W, W.Probes[I]);
            }
        }, Validate);
    }
    if (W.Assembly) {
        Assembly({"csr", "assembly", 4*(W.Starts.size()+N), 0, 4*N},
                 [&](size_t I) { return Search(W, W.Probes[I]); });
        Timer Pad;
        if (const Padding Ell(W); !Ell.Padded.empty()) {
            const auto Cost = Pad.Ns();
            Assembly({"ell", "assembly", 4*(W.Starts.size()+Ell.Padded.size()),
                      0, 4*N, Cost, Cost}, [&](size_t I) {
                const Row R = W.Probes[I] >> 32;
                const auto Begin = Ell.Padded.data() + size_t(R)*Ell.Width;
                const auto End = Begin + Ell.Width;
                const auto It = std::find(Begin, End, Row(W.Probes[I]));
                return It == End ? Miss : W.Starts[R] + Row(It-Begin);
            });
        }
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
    const Row Flags = Pipeline ? PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH : 0;
    PH_ONLINE_JIT_BACKEND Backend{};
    Row Width = 0;
    const auto Status = PhOnlineJitCompileTableEx(
        T.Context, T.Handle, PhOnlineJitBackendRawDogJit,
        0, Isa, Flags, &Backend, &Width);
    // The standalone online header does not define PH_E_NOT_IMPLEMENTED.
    constexpr uint32_t NotImplemented = 0xE0040230u;
    if (Pipeline && uint32_t(Status) == NotImplemented) {
        std::cerr << "D32 unavailable for this CPU or SDK\n";
        return 77;
    }
    Check(Status);
    if (Pipeline) {
        Require(Backend == PhOnlineJitBackendRawDogJit && Width == 16,
                "expected D32 RawDog batch producer");
    }
    Sample S{"pilot-cpu", "index", size_t(Metrics.TableDataSizeInBytes),
             0, 0, Start.Ns(), Build};
    constexpr size_t Chunk = 4096;
    const auto Batch = [&](const std::vector<Key> &In, auto Consume) {
        std::atomic<bool> Failed{false};
#pragma omp parallel
        {
            Row Ids[Chunk];
            const size_t Worker = omp_get_thread_num();
            const size_t Workers = omp_get_num_threads();
            const size_t Start = In.size()*Worker / Workers;
            const size_t End = In.size()*(Worker+1) / Workers;
            for (size_t Begin = Start; Begin < End; Begin += Chunk) {
                const auto Count = std::min(Chunk, End-Begin);
                if (PhOnlineJitIndex64Batch(T.Handle, In.data()+Begin,
                                            Count, Ids)) {
                    Failed.store(true);
                    break;
                }
                for (size_t J = 0; J < Count; ++J) {
                    Consume(Begin+J, Ids[J]);
                }
            }
        }
        Require(!Failed.load(), "batch lookup failed");
    };

    // Capture a permutation oracle outside timed queries. A repeated
    // destination would otherwise make parallel dictionary writes unsafe.
    Timer Mapping;
    std::vector<Row> Slots(N);
    Batch(W.Keys, [&](size_t I, Row Slot) { Slots[I] = Slot; });
    const auto MappingCost = Mapping.Ns();
    std::vector<bool> Seen(N);
    for (Row Slot : Slots) {
        Require(Slot < N && !Seen[Slot], "invalid permutation");
        Seen[Slot] = true;
    }
    if (!Pipeline && !W.Assembly && !W.Misses) {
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
#pragma omp parallel for schedule(static)
    for (int64_t I = 0; I < int64_t(N); ++I) {
        Rows[Slots[I]] = Row(I);
        if (!W.Assembly) {
            Ordered[Slots[I]] = W.Keys[I];
        }
    }
    const auto SplitCost = Layout.Ns();
    S.Setup += MappingCost + SplitCost;
    S.Mode = W.Assembly ? "assembly" : "checked";
    S.Payload = 4*N;
    S.Verification = 8*Ordered.size();
    if (W.Assembly) {
        S.IndexBytes += 4*N;
    }
    if (Pipeline) {
        PH_ONLINE_JIT_VERIFY Verify{};
        Verify.SizeOfStruct = sizeof(Verify);
        Verify.NumberOfSlots = N;
        Verify.Keys = Ordered.data();
        Verify.Rows = Rows.data();
        Sweep<false>(B, T.Handle, S, Verify, Out);

        std::vector<Key>().swap(Ordered);
        std::vector<Row>().swap(Rows);
        Timer Pack;
        std::vector<PH_ONLINE_JIT_ENTRY64> Entries(N);
        static_assert(sizeof(PH_ONLINE_JIT_ENTRY64) == 16);
#pragma omp parallel for schedule(static)
        for (int64_t I = 0; I < int64_t(N); ++I) {
            Entries[Slots[I]] = {W.Keys[I], Row(I), 0};
        }
        S.Setup = S.Setup - SplitCost + Pack.Ns();
        S.IndexBytes += 4*N;
        Verify.Keys = nullptr;
        Verify.Rows = nullptr;
        Verify.Entries = Entries.data();
        Sweep<true>(B, T.Handle, S, Verify, Out);
        return 0;
    }
    B.Measure(S, [&] {
        if (W.Assembly) {
            std::fill(Out.begin(), Out.end(), 0);
        }
        Batch(W.Probes, [&](size_t I, Row Slot) {
            if (W.Assembly) {
                if (Slot < N) {
#pragma omp atomic
                    ++Out[Rows[Slot]];
                }
            } else {
                Out[I] = Slot < N && Ordered[Slot] == W.Probes[I] ? Rows[Slot] : Miss;
            }
        });
    }, Validate);
    return 0;
}
#endif

} // namespace hpc

int main(int argc, char **argv) try
{
    using namespace hpc;
    const std::string Kind = argc > 1 ? argv[1] : "";
#if !defined(WITH_CUDA) && !defined(WITH_PTHASH)
    const bool Pipeline = Kind == "pipeline";
#else
    constexpr bool Pipeline = false;
#endif
    const bool Export = Kind == "export" && argc == 6;
#ifdef WITH_PTHASH
    Require(Export || (Kind == "keys" && argc == 5),
            "usage: sparse-pthash keys N Q MISS_PERCENT (N >= 65536) "
            "or export N Q MISS_PERCENT PREFIX");
#else
    Require(Export || argc == 3 || argc == 5,
            "usage: hex|tet SIDE, matrix FILE, keys|tensor|graph N Q MISS_PERCENT "
#ifndef WITH_CUDA
            "or pipeline N Q MISS_PERCENT "
#endif
            "or export N Q MISS_PERCENT PREFIX");
#endif
#if !defined(WITH_CUDA) && !defined(WITH_PTHASH)
    if (!Export) {
        const auto *Cuda = std::getenv("PERFECT_HASH_PILOT_CUDA");
        // Match the SDK's IsCudaPilotMphfEnabled(). Empty means CPU.
        Require(!Cuda || std::string(Cuda) != "1",
                "set PERFECT_HASH_PILOT_CUDA=0 for CPU measurements");
    }
#endif
    Workload W;
    if (Export) {
        W.Dictionary(Parse(argv[2], 1024, 600000000),
                     Parse(argv[3], 1, 600000000), Parse(argv[4], 0, 100));
        const std::string Prefix = argv[5];
        const Row One = 1;
        Require(*reinterpret_cast<const unsigned char *>(&One) == 1,
                "export requires little endian");
        Save(Prefix+".keys", W.Keys);
        Save(Prefix+".probes", W.Probes);
        Save(Prefix+".expected", W.Expected);
        return 0;
    } else if ((Kind == "graph" || Kind == "tensor") && argc == 5) {
        W.Sparse(Kind == "graph", Parse(argv[2], 64, 262144),
                 Parse(argv[3], 1, 600000000), Parse(argv[4], 0, 100));
    } else if ((Kind == "keys" || Pipeline) && argc == 5) {
        const Row N = Parse(argv[2], 1, 600000000);
#ifdef WITH_PTHASH
        Require(N >= 65536, "dense PTHash baseline needs at least 65536 keys");
#else
        Require(N >= 1024, "number out of range");
#endif
        W.Dictionary(N, Parse(argv[3], 1, 600000000), Parse(argv[4], 0, 100));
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
    Row Threads = 0;
#ifndef WITH_CUDA
#pragma omp parallel
    {
#pragma omp single
        Threads = Row(omp_get_num_threads());
    }
#endif
    std::cout << "method,mode,keys,probes,misses,threads,index_bytes,"
                 "verification_bytes,payload_bytes,setup_ns,pass_ns,build_ns,fingerprint\n";
#ifdef WITH_CUDA
    Gpu({W, Threads, 7});
#elif defined(WITH_PTHASH)
    Pt({W, Threads, 7});
#else
    const auto Status = Cpu({W, Threads, 7}, Pipeline);
    if (Status) {
        return Status;
    }
    if (Pipeline) {
        std::cout.flush();
        Require(std::cout.good(), "cannot write pipeline CSV");
    }
#endif
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

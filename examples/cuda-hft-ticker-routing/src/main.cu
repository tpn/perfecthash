// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "batch.cuh"
#include "packets.cuh"
#include "projected.cuh"
#ifdef HFT_WITH_CUCO
#include "maps.cuh"
#endif
#include <charconv>
#include <cstdlib>
#include <string_view>

namespace hft {

struct Options {
    std::string Mode = "--check";
    std::string StageChoice = "all";
    std::string Distribution = "both";
    unsigned Roots = 1500, Probes = 0, Repeats = 7;
    unsigned MissPct = 10, Seed = 7, PacketCount = 0;
};

Options Parse(int Argc, char **Argv)
{
    Options Opt;
    for (int I = 1; I < Argc; ++I) {
        const std::string Arg = Argv[I];
        if (Arg == "--batch" || Arg == "--packets" || Arg == "--check") {
            Opt.Mode = Arg;
            continue;
        }
        Require(++I < Argc, "expected value for " + Arg);
        const std::string Value = Argv[I];
        if (Arg == "--stage") {
            Require(Value == "all" || Value == "global" || Value == "persist" ||
                    Value == "pilots" || Value == "shared", "bad stage");
            Opt.StageChoice = Value;
        } else if (Arg == "--distribution") {
            Require(Value == "both" || Value == "uniform" || Value == "zipf",
                    "bad distribution");
            Opt.Distribution = Value;
        } else {
            unsigned N;
            auto End = Value.data() + Value.size();
            auto Result = std::from_chars(Value.data(), End, N);
            Require(Result.ec == std::errc{} && Result.ptr == End, "bad " + Arg);
            if (Arg == "--miss-pct" && N <= 100) {
                Opt.MissPct = N;
            } else if (Arg == "--options-roots" && N && N <= 1500) {
                Opt.Roots = N;
            } else if (Arg == "--probes" && N && N <= (1u << 24)) {
                Opt.Probes = N;
            } else if (Arg == "--packet-count" && N >= 4 && N <= 1000000) {
                Opt.PacketCount = N;
            } else if (Arg == "--repeats" && N && N <= 1000) {
                Opt.Repeats = N;
            } else if (Arg == "--seed") {
                Opt.Seed = N;
            } else {
                throw std::invalid_argument("unknown option or invalid range for " + Arg);
            }
        }
    }
    if (!Opt.PacketCount) {
        Opt.PacketCount = Opt.Mode == "--check" ? 136 : 20000;
    }
    return Opt;
}

// Every member, explicit aliases, mixed negative probes and genuine
// fingerprint collisions against the candidate selected by this solve.
Trace Validation(const Keys &Build, const Pilot &A, bool Options)
{
    Trace T;
    auto Add = [&](Key Value, Book Id = Miss) {
        T.Queries.push_back(Value);
        T.Expected.push_back(Id);
    };
    for (Book I = 0; I < Build.size(); ++I) {
        const auto Value = Build[I];
        Add(Value, I);
        Add(Value ^ (Key{1} << 63));
        if (Options) {
            Add(Value + 1);
            Add(Value + 500);
        } else {
            Add(Value ^ (Key{'A' ^ ' '} << 32));
            Add(Value ^ (Key{1} << 1) ^ (Key{'B' ^ ' '} << 32));
        }
    }
    bool Found8 = false, Found16 = false;
    for (Key I = 0; I < 4000000 && !(Found8 && Found16); ++I) {
        const Key Value = (Key{1} << 63) | I;
        const Key Stored = A.Entries[A.Solve.Slot(Value)].First;
        const auto Diff = Fingerprint(Value) ^ Fingerprint(Stored);
        if (!Found8 && Diff && Diff < 256) {
            Found8 = true;
            Add(Value);
        }
        if (!Found16 && !Diff) {
            Found16 = true;
            Add(Value);
        }
    }
    Require(Found8 && Found16, "directed fingerprint collision missing");
    return T;
}

PilotView<Layout::Packed> Packed(const Pilot &A)
{
    return {A.Map.Index, A.Map.Entries, nullptr, nullptr};
}

// Record state by the returned ID in A. Resolve every key again in B,
// including the outgoing series. Prevent retired state leaking into B.
void CheckEpoch(Session &Gpu, const Keys &Old, const Keys &Next,
                const Pilot &A, const Pilot &B)
{
    Keys State(Old.size());
    size_t Surviving = 0;
    for (bool New : {false, true}) {
        const auto &Router = New ? B : A;
        Trace T{New ? Next : Old, std::vector<Book>(Old.size())};
        std::iota(T.Expected.begin(), T.Expected.end(), 0u);
        for (Book Id = 0; Id < Old.size(); ++Id) {
            if (Old[Id] != Next[Id]) {
                T.Queries.push_back(New ? Old[Id] : Next[Id]);
                T.Expected.push_back(Miss);
            }
        }
        T.Queries.push_back(0);
        T.Expected.push_back(Miss);
        Batch Test(Gpu, T, "global", 0, "", Router);
        Test.Run<true>({"epoch", Router.Packed.Storage.Data, Router.Packed.Bytes, Old.size()},
                       Packed(Router));
        for (Book I = 0; I < Old.size(); ++I) {
            const auto Id = Test.Results[I];
            if (!New) {
                State[Id] = Old[I];
            } else if (Next[I] == Old[I]) {
                Require(State[Id] == Next[I], "survivor lost book state");
                ++Surviving;
            } else {
                State[Id] = Next[I];
            }
        }
    }
    Require(Surviving * 100 == Old.size() * 98 && State == Next, "epoch mismatch");
    std::cerr << "Verified " << Surviving << " surviving books and "
              << Old.size() - Surviving << " replacements\n";
}

std::string PacketLabels;

void ReportPackets(const char *Method, const char *Mode, unsigned Width,
                   std::vector<uint64_t> Times, size_t Peak, size_t Blocked)
{
    std::sort(Times.begin(), Times.end());
    std::cout << PacketLabels << ',' << Method << ',' << Mode << ',' << Width
              << ',' << Times.size() << ',' << Peak << ',' << Blocked << ',' << Times.front();
    for (size_t P : {500, 990, 999}) {
        std::cout << ',' << Times[(Times.size() * P + 999) / 1000 - 1];
    }
    std::cout << ',' << Times.back() << '\n';
}

void Run(Session &Gpu, const Options &Opt, bool IsOption)
{
    const Keys Build = Directory(IsOption, Opt.Roots);
    // Independently generated with the CPU example's symbols.hpp.
    if (!IsOption || Opt.Roots == 1500) {
        Require(Signature(Build) == (IsOption ? 0x59f6547ac2311680ULL :
                                               0x37cc49b398284a5cULL),
                "directory differs from the original CPU fixture");
    }
    const Pilot A(Build);
    const std::string Labels = std::string(IsOption ? "options" : "equity") + "," +
        std::to_string(Build.size()) + "," + std::to_string(Opt.Seed) + "," +
        std::to_string(Opt.MissPct) + ",";
    const bool Check = Opt.Mode == "--check";
    auto EachTrace = [&](auto Use) {
        for (bool Zipf : {false, true}) {
            const std::string Name = Zipf ? "zipf" : "uniform";
            if (Opt.Distribution == "both" || Opt.Distribution == Name) {
                Use(Zipf, Labels + Name);
            }
        }
    };
    std::cerr << "keys=" << Build.size() << " index_bytes="
              << A.Solve.Descriptor.TableDataSizeInBytes << '\n';
    if (Opt.Mode != "--packets") {
        SplitImage<Layout::Split> Split(A);
        SplitImage<Layout::Tag8> Short(A);
        SplitImage<Layout::Tag16> Long(A);
        Direct Lut(Build, IsOption);
        Chm Chm01(Build, IsOption);
        auto Compare = [&](const Trace &T, std::string Prefix, bool ZeroTest = false) {
            Batch B(Gpu, T, Check ? "all" : Opt.StageChoice,
                    Check ? 0 : Opt.Repeats, Prefix, A);
            B.Cpu(A);
            B.Run<true>({"pilot-packed16", A.Packed.Storage.Data, A.Packed.Bytes, Build.size()},
                        Packed(A));
            auto RunSplit = [&](const char *Name, const auto &Image) {
                B.Run<true>({Name, Image.Storage.Data, Image.Bytes, Build.size()}, Image.View);
            };
            RunSplit("pilot-split12", Split);
            RunSplit("pilot-tag8", Short);
            RunSplit("pilot-tag16", Long);
            B.Run({"chm01-proj23", Chm01.Base, Chm01.Bytes, Build.size(), Chm01.Width},
                  Chm01.View);
            B.Run({"direct23", Lut.Base, Lut.Bytes, Lut.Bytes / 16, 0, true}, Lut.View);
#ifdef HFT_WITH_CUCO
            if (!ZeroTest) {
                CompareMaps(B, Build);
            }
#endif
        };
        if (Check) {
            Compare(Validation(Build, A, IsOption), "");
            // Probe zero separately on the exact routers, outside cuco.
            Compare(Trace{{0}, {Miss}}, "", true);
        } else {
            std::vector<unsigned> Counts{32, 256, 4096, 65536, 4194304};
            if (Opt.Probes) {
                Counts = {Opt.Probes};
            }
            EachTrace([&](bool Zipf, std::string Label) {
                for (auto Count : Counts) {
                    const auto T = Generate(Build, IsOption, Count, Zipf, Opt.MissPct, Opt.Seed);
                    const auto Misses = std::count(T.Expected.begin(), T.Expected.end(), Miss);
                    Compare(T, Label + "," + std::to_string(Count) + "," +
                            std::to_string(Misses) + "," + std::to_string(Signature(T.Queries)));
                }
            });
        }
    }
    if (Opt.Mode != "--batch") {
        const auto Next = Reload(Build, IsOption);
        const Pilot B(Next);
        CheckEpoch(Gpu, Build, Next, A, B);
        EachTrace([&](bool Zipf, std::string Label) {
            const auto T = Generate(Build, IsOption, 30 * Opt.PacketCount, Zipf,
                                    Opt.MissPct, Opt.Seed);
            PacketLabels = Label + "," + std::to_string(Signature(T.Queries));
            for (unsigned Width : {8, 30}) {
                Packets(Gpu.Device, T, Width, Opt.PacketCount, A, B, Build, Next, Check);
            }
        });
    }
}

int Main(const Options &Opt)
{
    int Count = 0;
    const auto Status = cudaGetDeviceCount(&Count);
    if (Status == cudaErrorNoDevice || Status == cudaErrorInsufficientDriver ||
        Status == cudaErrorInitializationError || Status == cudaErrorSystemDriverMismatch ||
        Status == cudaErrorCompatNotSupportedOnDevice || (Status == cudaSuccess && !Count)) {
        return 77;
    }
    CHECK_CUDA(Status);
    cudaDeviceProp D{};
    CHECK_CUDA(cudaGetDeviceProperties(&D, 0));
    int Pools;
    CHECK_CUDA(cudaDeviceGetAttribute(&Pools, cudaDevAttrMemoryPoolsSupported, 0));
    if (!Pools || !D.canMapHostMemory || !D.unifiedAddressing || D.major < 7) {
        return 77;
    }
    const char *Blocking = std::getenv("CUDA_LAUNCH_BLOCKING");
    Require(!Blocking || !*Blocking || std::string_view(Blocking) == "0",
            "unset CUDA_LAUNCH_BLOCKING for asynchronous packet and batch launches");
    CHECK_CUDA(cudaSetDevice(0));
    cudaFuncAttributes Attributes{};
    const auto Image = cudaFuncGetAttributes(&Attributes, packets::Consume);
    if (Image == cudaErrorNoKernelImageForDevice || Image == cudaErrorInvalidDeviceFunction) {
        return 77;
    }
    CHECK_CUDA(Image);
    std::cerr << D.name << " L2=" << D.l2CacheSize << " persist=" << D.persistingL2CacheMaxSize
              << " max_window=" << D.accessPolicyMaxWindowSize
              << " smem=" << D.sharedMemPerBlockOptin << '\n';
    Session Gpu(D, Opt.Mode == "--batch");
    std::cout.precision(10);
    if (Opt.Mode == "--batch") {
        std::cout << "directory,keys,seed,miss_pct,distribution,probes,misses,input_hash,method,projection,"
                     "assigned16,assigned32,stage,bytes,capacity,window_bytes,shared_bytes,"
                     "pressure_bytes,filtered_misses,status,repeats,ns_launch,ns_key,"
                     "mprobes_s,host_ns\n";
    } else if (Opt.Mode == "--packets") {
        std::cout << "directory,keys,seed,miss_pct,distribution,trace_hash,method,mode,width,packets,"
                     "peak_outstanding,backpressured,min_ns,p50_ns,p99_ns,p999_ns,max_ns\n";
    }
    Run(Gpu, Opt, false);
    Run(Gpu, Opt, true);
    CHECK_CUDA(cudaDeviceSynchronize());
    Require(bool(std::cout.flush()), "output failed");
    return 0;
}

} // namespace hft

int main(int Argc, char **Argv) try
{
    if (Argc == 2 && std::string_view(Argv[1]) == "--help") {
        std::cout << "cuda-hft-check [--check|--batch|--packets] [--options-roots 1..1500]\n"
                     "  [--distribution both|uniform|zipf] [--miss-pct 0..100] [--seed N]\n"
                     "Batch only  [--stage all|global|persist|pilots|shared]\n"
                     "            [--repeats 1..1000] [--probes 1..16777216]\n"
                     "Packets and check  [--packet-count 4..1000000]\n";
        return 0;
    }
    return hft::Main(hft::Parse(Argc, Argv));
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

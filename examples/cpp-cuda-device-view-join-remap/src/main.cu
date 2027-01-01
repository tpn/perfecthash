/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    main.cu

Abstract:

    Compare exact dimension lookup and dictionary remapping over the
    same device columns using a common full-output oracle.

--*/

#include "partition.cuh"
#ifdef JOIN_WITH_CUCO
#include "references.cuh"
#endif

namespace join {

template<class Value>
__global__ void ScatterDense(Columns D, Key Min, Value *Values)
{
    const Row Id = blockIdx.x * blockDim.x + threadIdx.x;
    if (Id < D.Count) {
        Values[D.Build[Id] - Min] = Encode<Value>(Id, D.Payloads);
    }
}

template<class Value>
__global__ void ProbeDense(Columns D, Key Min, size_t Span,
                           const Value *Values, Value *Out)
{
    const Row Pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (Pos < D.ProbeCount) {
        const Key Offset = D.Probes[Pos] - Min;
        Out[Pos] = Offset < Span ? Values[Offset] : Value(-1);
    }
}

template<class Value>
void RunDense(Benchmark<Value> &B)
{
    const Key Min = B.Host.Min;
    const size_t Span = B.Host.Max - Min + 1;
    Buffer<Value> Values(B.Stream, Span);
    CHECK_CUDA(cudaMemsetAsync(Values.Data, 0xff, Span * sizeof(Value), B.Stream));
    ScatterDense<<<Blocks(B.Device.Count), Threads, 0, B.Stream>>>(
        B.Device, Min, Values.Data);
    CHECK_CUDA(cudaGetLastError());
    B.Reference({"direct", "global", Span * sizeof(Value), Span}, Values.Data, [&] {
        ProbeDense<<<Blocks(B.Device.ProbeCount), Threads, 0, B.Stream>>>(
            B.Device, Min, Span, Values.Data, B.Output);
    });
}

template<class Value>
void Compare(Session &Gpu, const Options &Opt, const Input &Host, Columns D,
             Buffer<uint32_t> &Pressure, size_t Bytes, Row *Control)
{
    Buffer<Value> Results(Gpu.Stream, D.ProbeCount);
    Benchmark<Value> B(Gpu, Opt, Host, D, Results.Data, Pressure.Data, Bytes);
    B.Add("packed", [&] { RunPilot<Layout::Packed>(B, Control); });
    B.Add("tagged", [&] { RunPilot<Layout::Tagged>(B, Control); });
    B.Add("split", [&] { RunPilot<Layout::Split>(B, Control); });
    if (Host.Max - Host.Min < 16000000) {
        B.Add("direct", [&] { RunDense(B); });
    }
#ifdef JOIN_WITH_CUCO
    for (unsigned Load : {4, 5, 7, 8, 9}) {
        B.Add("map", [&, Load] { RunMap(B, Load); });
    }
    B.Add("set", [&] { RunSet(B); });
#endif
    if (Opt.Method == "ordered" || Opt.Method == "bag" ||
        Opt.Method == "wide" || Opt.Method == "widebag" ||
        Opt.Method == "bulk" || Opt.Method == "sweep") {
        B.Add(Opt.Method.c_str(), [&] { RunPartitioned(B, Control); });
    }
    B.Run();
}

struct ControlWord {
    Row *Data = nullptr;
    ~ControlWord()
    {
        if (Data) {
            cudaFreeHost(Data);
        }
    }
};

int Run(const Options &Opt)
{
    int Devices = 0;
    const auto Status = cudaGetDeviceCount(&Devices);
    if (Status == cudaErrorNoDevice || Status == cudaErrorInsufficientDriver ||
        (Status == cudaSuccess && Devices == 0)) {
        return 77;
    }
    CHECK_CUDA(Status);
    int Pools = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&Pools, cudaDevAttrMemoryPoolsSupported, 0));
    if (!Pools) {
        return 77;
    }

    CHECK_CUDA(cudaSetDevice(0));
    Session Gpu;
    Gpu.Open(0);
#if CUDART_VERSION >= 13040 && (defined(__CUDACC_DEBUG__) || defined(_DEBUG))
    // With -G, the table builder's CUB scan can overflow the default
    // device stack before the first probe. Keep any larger existing limit.
    if (Gpu.Device.major >= 10) {
        constexpr size_t DebugStack = 16u << 10;
        size_t Stack = 0;
        CHECK_CUDA(cudaDeviceGetLimit(&Stack, cudaLimitStackSize));
        if (Stack < DebugStack) {
            CHECK_CUDA(cudaDeviceSetLimit(cudaLimitStackSize, DebugStack));
        }
    }
#endif
    const Input Host(Opt);
    if (Opt.Method == "bulk" &&
        (Opt.Op != "remap" || Host.Hits != Host.Probes.size())) {
        throw std::invalid_argument("bulk requires --op remap with only members");
    }
    if ((Opt.Method == "wide" || Opt.Method == "widebag" ||
         Opt.Method == "sweep") && Opt.Op != "join") {
        throw std::invalid_argument("wide, widebag and sweep require --op join");
    }
    Buffer<Key> Build(Gpu.Stream, Host.Keys.size());
    Buffer<Row> Payloads(Gpu.Stream, Host.Payloads.size());
    Buffer<Key> Queries(Gpu.Stream, Host.Probes.size());
    const size_t Bytes = std::max(size_t(128) << 20, size_t(Gpu.Device.l2CacheSize) * 2);
    Buffer<uint32_t> Scratch(Gpu.Stream, Bytes / sizeof(uint32_t));
    ControlWord Control;
    CHECK_CUDA(cudaHostAlloc(&Control.Data, sizeof(Row), cudaHostAllocMapped));
    Build.Upload(Host.Keys);
    if (!Host.Payloads.empty()) {
        Payloads.Upload(Host.Payloads);
    }
    Queries.Upload(Host.Probes);
    const Columns D{Build.Data, Payloads.Data, Queries.Data,
                    Row(Host.Keys.size()), Row(Host.Probes.size())};
    std::cout.precision(10);
    std::cout << "op,method,storage,keys,probes,hits,seed,build_seed,order_seed,"
                 "input_hash,hash_seed,effective_seed,capacity,table_bytes,logical_bytes,live_bytes,"
                 "peak_bytes,pressure_bytes,setup_ms";
    for (unsigned I = 0; I < Opt.Repeats; ++I) {
        std::cout << ",pass_" << I << "_ms";
    }
    std::cout << '\n';
    if (Opt.Op != "remap") {
        Compare<uint64_t>(Gpu, Opt, Host, D, Scratch, Bytes, Control.Data);
    }
    if (Opt.Op != "join") {
        Compare<Row>(Gpu, Opt, Host, D, Scratch, Bytes, Control.Data);
    }
    if (!std::cout.flush()) {
        throw std::runtime_error("Failed to write benchmark CSV");
    }
    return 0;
}

} // namespace join

int main(int Argc, char **Argv)
{
    if (Argc == 2 && std::string(Argv[1]) == "--help") {
        std::cout <<
            "cpp-cuda-device-view-join-remap [options]\n"
            "  --keys N --probes N --hit-rate 0..100 [--dense] [--zipf]\n"
            "  --files BUILD_U64 PROBE_U64 ORDINAL_U32 (instead of generated data)\n"
            "  --seed N --build-seed N --order-seed N --hash-seed N\n"
            "  --repeats N --op join|remap|both\n"
            "  --stage auto|global|persist|shared|pilots\n"
            "  --partitions auto|1|16|32|64 --window N\n"
            "  --method all|packed|tagged|split|direct|ordered|bag|wide|widebag|bulk|sweep"
#ifdef JOIN_WITH_CUCO
            "|map|set"
#endif
            "\n";
        return 0;
    }
    try {
        return join::Run(join::Parse(Argc, Argv));
    } catch (const std::exception &Error) {
        std::cerr << Error.what() << '\n';
        return 1;
    }
}

// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "spatial.cuh"
#include "workload.hpp"
#ifdef GAME_CUDA_PATH
#include "runtime.hpp"
#endif
#include <charconv>
#include <cstdlib>
#include <memory>
#include <system_error>
#ifdef GAME_CUCO
#include <cuco/static_map.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#endif

namespace game {

template<class Lookup>
__global__ void Validate(Lookup Map, const Key *Keys, Row Count, const Row *Mask,
                         Row *Errors)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < Count) {
        const Key K = Keys[I];
        const Row Cell = Row(K >> 9);
        if (!(Mask[Cell >> 5] & (1u << (Cell & 31))) ||
            Map.Find(K) != Payload(I)) {
            atomicAdd(Errors, 1u);
        }
    }
}

template<class Lookup, bool Filter, class Probe>
__global__ void March(Lookup Map, const Row *Mask, const Probe *Queries,
                      Row Count, Row *Output)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= Count) {
        return;
    }
    Ray R{};
    if constexpr (std::is_same_v<Probe, Ray>) {
        R = Queries[I];
    }
#pragma unroll 1
    for (Row Step = 0; Step < Steps; ++Step) {
        Key K;
        if constexpr (std::is_same_v<Probe, Ray>) {
            K = R.Sample(Step);
        } else {
            K = Queries[Step * Count + I];
        }
        const Row Cell = Row(K >> 9);
        const bool Keep = !Filter || (Mask[Cell >> 5] & (1u << (Cell & 31)));
        Output[Step * Count + I] = Keep ? Map.Find(K) : Miss;
    }
}

struct Benchmark {
    const Scene &S;
    Row Count, Rays, Repeats;
    Trace<Ray> Camera, Bounce;
    Trace<Key> Hits;
    Buffer<Key> Keys;
    Buffer<Row> Output;
    std::vector<Row> Results;
    Event Begin, End;
    std::unique_ptr<Buffer<Row>> Mask;
    int64_t MaskTime;

    Benchmark(const Scene &Input, Row N, Row Runs)
        : S(Input), Count(Row(S.Keys.size())), Rays(N), Repeats(Runs),
          Camera(S, S.Rays(N, false), "camera"),
          Bounce(S, S.Rays(N, true), "diffuse"),
          Hits(S, ClusteredHits(S.Keys, N * Steps), "hits"),
          Keys(S.Keys), Output(N * Steps), Results(N * Steps)
    {
        Check(cudaDeviceSynchronize());
        const auto Start = Clock::now();
        std::vector<Row> Cells(size_t(S.Dim) * S.Dim * S.Dim / (512 * 32));
        for (const Key K : S.Keys) {
            const Row Cell = Row(K >> 9);
            Cells[Cell >> 5] |= 1u << (Cell & 31);
        }
        Mask = std::make_unique<Buffer<Row>>(Cells);
        MaskTime = Ready(Start);
    }

    template<bool Filter, class Lookup, class Probe>
    void Time(Lookup Map, const std::string &Method, uint64_t Setup,
              size_t Bytes, bool Exact, const Trace<Probe> &T)
    {
        std::vector<int64_t> Samples;
        for (Row Pass = 0; Pass <= Repeats; ++Pass) {
            Check(cudaEventRecord(Begin.Handle));
            March<Lookup, Filter><<<Blocks(Rays), Threads>>>(
                Map, Mask->Data, T.Queries.Data, Rays, Output.Data);
            Check(cudaGetLastError());
            Check(cudaEventRecord(End.Handle));
            Check(cudaEventSynchronize(End.Handle));
            float Ms;
            Check(cudaEventElapsedTime(&Ms, Begin.Handle, End.Handle));
            if (Pass) {
                Samples.push_back(std::llround(double(Ms) * 1e6));
            }
        }
        Check(cudaMemcpy(Results.data(), Output.Data, Output.Bytes,
                         cudaMemcpyDeviceToHost));
        Row Errors = 0, FalseHits = 0;
        for (size_t I = 0; I < Results.size(); ++I) {
            if (Results[I] != T.Expected[I]) {
                ++Errors;
                FalseHits += T.Expected[I] == Miss;
            }
        }
        if (Exact && Errors) {
            throw std::runtime_error("incorrect ray result in " + Method);
        }
        std::sort(Samples.begin(), Samples.end());
        std::cout << T.Name << ',' << Count << ',' << Results.size() << ','
                  << T.Misses << ',' << Method << (Filter ? "-mask" : "")
                  << ',' << Exact << ',' << Setup + (Filter ? MaskTime : 0)
                  << ',' << Samples[Samples.size() / 2] << ','
                  << Bytes + (Filter ? Mask->Bytes : 0) << ',' << Rays
                  << ',' << Errors << ',' << FalseHits << std::endl;
    }

    template<class Lookup>
    void Run(Lookup Map, const std::string &Name, uint64_t Setup, size_t Bytes,
             bool Exact = true)
    {
        if (Exact) {
            Row Errors;
            Check(cudaMemset(Output.Data, 0, sizeof(Errors)));
            Validate<<<Blocks(Count), Threads>>>(
                Map, Keys.Data, Count, Mask->Data, Output.Data);
            Check(cudaGetLastError());
            Check(cudaMemcpy(&Errors, Output.Data, sizeof(Errors),
                             cudaMemcpyDeviceToHost));
            if (Errors) {
                throw std::runtime_error("wrong build result in " + Name);
            }
        }
        for (const auto *T : {&Camera, &Bounce}) {
            Time<false>(Map, Name, Setup, Bytes, Exact, *T);
            Time<true>(Map, Name, Setup, Bytes, Exact, *T);
        }
        Time<false>(Map, Name, Setup, Bytes, Exact, Hits);
        Time<true>(Map, Name, Setup, Bytes, Exact, Hits);
    }
};

std::vector<Row> Values(Row Count)
{
    std::vector<Row> V(Count);
    for (Row I = 0; I < Count; ++I) {
        V[I] = Payload(I);
    }
    return V;
}

void RunGraph(Benchmark &B, const std::string &Mode, bool Skew)
{
    Graph G(B.S, Mode + ".bin");
    const auto Start = Clock::now();
    if (Skew) {
        G.Skew();
    }
    Buffer<Shard> Directory(G.Shards);
    Buffer<Row> Assigned(G.Assigned), Data(Values(B.Count));
    Chm Map{Directory.Data, Assigned.Data, B.Keys.Data, Data.Data};
    B.Run(Map, "chm-" + Mode + (Skew ? "-skew33" : ""), G.CookNs + Ready(Start),
          Directory.Bytes + Assigned.Bytes + B.Keys.Bytes + Data.Bytes);
}

void RunTree(Benchmark &B)
{
    const auto Start = Clock::now();
    TreeBuilder T(B.S.Keys);
    Buffer<Row> Nodes(T.Nodes), Data(Values(B.Count));
    Buffer<Leaf> Leaves(T.Leaves);
    B.Run(Tree{Nodes.Data, Leaves.Data, Data.Data}, "tree", Ready(Start),
          Nodes.Bytes + Leaves.Bytes + Data.Bytes);
}

void RunGrid(Benchmark &B)
{
    const auto Start = Clock::now();
    Row Size = 1;
    while (Size < 2 * B.Count) {
        Size *= 2;
    }
    std::vector<Row> Values(Size, Miss);
    for (Row I = 0; I < B.Count; ++I) {
        Values[Grid::Hash(B.S.Keys[I]) & (Size - 1)] = Payload(I);
    }
    Buffer<Row> Data(Values);
    B.Run(Grid{Data.Data, Size - 1}, "xor-grid", Ready(Start), Data.Bytes, false);
}

void RunPilot(Benchmark &B, bool Tagged)
{
    const auto Start = Clock::now();
    Owner Table;
    auto Slots = Table.Build(B.Keys.Data, B.Count);
    Buffer<Key> Entries(B.Count);
    std::unique_ptr<Buffer<uint16_t>> Tags;
    if (Tagged) {
        Tags = std::make_unique<Buffer<uint16_t>>(B.Count);
    }
    Pilot Map{Slots, Entries.Data, Tags ? Tags->Data : nullptr};
    Pack<<<Blocks(B.Count), Threads>>>(Slots, B.Keys.Data, Entries.Data,
                                      Tags ? Tags->Data : nullptr);
    Check(cudaGetLastError());
    B.Run(Map, Tagged ? "tagged" : "packed", Ready(Start),
          Slots.shared_bytes() + Entries.Bytes + (Tags ? Tags->Bytes : 0));
    Table.Release();
    Check(cudaDeviceSynchronize());
}

void RunSplit(Benchmark &B)
{
    const auto Start = Clock::now();
    Owner Solver;
    Solver.Build(B.Keys.Data, B.Count, true);
    perfecthash::cuda::device_view<Key> View{};
    if (!decltype(View)::make(View, Solver.Table) || !Solver.Table.SlotToRowId) {
        throw std::runtime_error("missing ordered mapping");
    }
    Buffer<Row> Data(Values(B.Count));
    B.Run(Split{View, Solver.Table.SlotToRowId, Data.Data}, "split", Ready(Start),
          View.shared_bytes() + B.Count * (sizeof(Key) + sizeof(Row)) + Data.Bytes);
    Solver.Release();
    Check(cudaDeviceSynchronize());
}

#ifdef GAME_CUCO
template<class Ref>
struct StaticMap {
    Ref Map;

    __device__ Row Find(Key K) const
    {
        auto It = Map.find(K);
        return It == Map.end() ? Miss : It->second;
    }
};

struct Pairs {
    const Key *Keys;
    __device__ cuco::pair<Key, Row> operator()(Row Id) const
    {
        return {Keys[Id], Payload(Id)};
    }
};

void RunCuco(Benchmark &B, unsigned Load)
{
    const auto Start = Clock::now();
    using Hash = cuco::default_hash_function<Key>;
    using Pair = cuco::pair<Key, Row>;
    cudaStream_t Stream = nullptr;
    auto Map = cuco::static_map{
        size_t(B.Count), Load / 10., cuco::empty_key{Key(-1)},
        cuco::empty_value{Miss}, cuda::std::equal_to<Key>{},
        cuco::linear_probing<1, Hash>{Hash{11}},
        cuco::cuda_thread_scope<cuda::thread_scope_device>{}, cuco::storage<1>{},
        cuco::cuda_allocator<Pair>{}, cuda::stream_ref{Stream}};
    const auto First = thrust::make_transform_iterator(
        thrust::make_counting_iterator(Row(0)), Pairs{B.Keys.Data});
    Map.insert_async(First, First + B.Count, Stream);
    auto Ref = Map.ref(cuco::find);
    B.Run(StaticMap<decltype(Ref)>{Ref}, "cuco" + std::to_string(Load),
          Ready(Start), Map.capacity() * sizeof(Pair));
}
#endif

Row Parse(const std::string &Arg, Row Max)
{
    Row N;
    const auto End = Arg.data() + Arg.size();
    const auto Result = std::from_chars(Arg.data(), End, N);
    if (Result.ec != std::errc{} || Result.ptr != End || !N || N > Max) {
        throw std::invalid_argument("out of range: " + Arg);
    }
    return N;
}

} // namespace game

#ifdef _WIN32
int wmain(int Argc, wchar_t **Argv)
#else
int main(int Argc, char **Argv)
#endif
try {
    using namespace game;
    if (Argc != 4) {
        throw std::invalid_argument("game-spatial scene-directory rays repeats");
    }
    const char *Blocking = std::getenv("CUDA_LAUNCH_BLOCKING");
    if (Blocking && *Blocking && std::string(Blocking) != "0") {
        throw std::invalid_argument("unset CUDA_LAUNCH_BLOCKING before timing");
    }
#ifdef GAME_CUDA_PATH
    RequireCudaRuntime();
    for (const auto Name : {"PhOnlineJitCreateTableFromDeviceKeys64Ex",
                            "PhOnlineJitGetCudaDeviceTable",
                            "PhOnlineJitReleaseCudaTable"}) {
        RequireRuntime(Name, GAME_CUDA_PATH, "CompactPilot");
    }
#endif
    const Scene S(Argv[1]);
    Benchmark B(S, Parse(Path(Argv[2]).string(), 262144),
                Parse(Path(Argv[3]).string(), 101));
    std::cout << "workload,keys,queries,misses,method,exact,setup_ns,pass_ns,"
                 "bytes,rays,errors,false_hits\n";
    for (const auto *Mode : {"first", "sector", "cpu-first", "endpoint"}) {
        RunGraph(B, Mode, false);
        RunGraph(B, Mode, true);
    }
    RunGraph(B, "cpu-first-sized33", false);
    RunGraph(B, "endpoint-sized33", false);
    RunPilot(B, false);
    RunPilot(B, true);
    RunSplit(B);
    RunTree(B);
    RunGrid(B);
#ifdef GAME_CUCO
    RunCuco(B, 5);
    RunCuco(B, 8);
#endif
    if (!std::cout.flush()) {
        throw std::runtime_error("failed to write CSV output");
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

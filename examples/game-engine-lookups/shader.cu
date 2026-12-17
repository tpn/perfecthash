// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "shader.hpp"
#include "spatial.cuh"
#include <cstdlib>
#include <memory>
#include <type_traits>
#ifdef GAME_CUDA_PATH
#include "runtime.hpp"
#endif

namespace game {

// A slot is not a PSO ID. Both views check the original mask before
// following the permutation back to the input row.
template<class View, class K>
__global__ void Lookup(View Index, const Row *Slots, const K *Probes,
                       Row Count, Row *Results)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < Count) {
        Row Slot;
        if constexpr (std::is_same_v<K, PH_KEY128>) {
            Slot = Index.find128(Probes[I]);
        } else {
            Slot = Index.find(Probes[I]);
        }
        Results[I] = Slot == Miss ? Miss : Slots[Slot];
    }
}

template<class View, class K>
void RunShaders(PH_ONLINE_JIT_CONTEXT *Context, const char *Name,
                const std::vector<K> &Keys, const std::vector<K> &Probes,
                const Workload &Base, unsigned Repeats)
{
    const Row N = static_cast<Row>(Keys.size());
    const Row Q = static_cast<Row>(Probes.size());
    Buffer<K> Input(Keys), Queries(Probes);
    Buffer<Row> Output(std::max(N, Q));
    std::vector<Row> Actual(std::max(N, Q));
    Event Begin, End;
    Check(cudaDeviceSynchronize());

    const auto Start = Clock::now();
    Owner Solver;
    [[maybe_unused]] PH_DOWNSIZE_PLAN128 Plan{};
    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
    Options.SizeOfStruct = sizeof(Options);
    Options.BaseSeed = 11;
    Options.Flags = PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID |
                    PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS;
    if constexpr (std::is_same_v<K, PH_KEY128>) {
        Owner::Verify(PhDownsizeKeys128(Context, Keys.data(), N, 64,
                                        &Plan, nullptr));
        Owner::Verify(PhOnlineJitCreateTableFromDeviceKeys128Ex(
            Input.Data, N, &Plan, &Options, &Solver.Handle));
    } else {
        Owner::Verify(PhOnlineJitCreateTableFromDeviceKeys64Ex(
            Input.Data, N, &Options, &Solver.Handle));
    }
    auto &Table = Solver.Table;
    Table.SizeOfStruct = sizeof(Table);
    Owner::Verify(PhOnlineJitGetCudaDeviceTable(Solver.Handle, &Table));
    View Index{};
    if (!Table.SlotToRowId || !View::make(Index, Table)) {
        throw std::runtime_error("invalid shader device view");
    }
    const auto Setup = Ready(Start);
    const auto Bytes = Table.Descriptor.TableDataSizeInBytes +
                       N * (sizeof(K) + sizeof(Row));
    auto Launch = [&](const K *Masks, Row Count) {
        Lookup<<<Blocks(Count), Threads>>>(Index, Table.SlotToRowId,
                                           Masks, Count, Output.Data);
        Check(cudaGetLastError());
    };
    auto ReadBack = [&](Row Count) {
        Check(cudaMemcpy(Actual.data(), Output.Data, Count * sizeof(Row),
                         cudaMemcpyDeviceToHost));
    };
    Launch(Input.Data, N);
    ReadBack(N);
    for (Row I = 0; I < N; ++I) {
        if (Actual[I] != I) {
            throw std::runtime_error("wrong PSO for build key");
        }
    }
    if constexpr (std::is_same_v<K, PH_KEY128>) {
        Buffer<K> Absent(Aliases(Keys.front(), Plan));
        Launch(Absent.Data, 2);
        ReadBack(2);
        if (Actual[0] != Miss || Actual[1] != Miss) {
            throw std::runtime_error("device accepted shader projection alias");
        }
    }

    std::vector<int64_t> Samples;
    Launch(Queries.Data, Q);
    for (unsigned I = 0; I < Repeats; ++I) {
        Check(cudaEventRecord(Begin.Handle));
        Launch(Queries.Data, Q);
        Check(cudaEventRecord(End.Handle));
        Check(cudaEventSynchronize(End.Handle));
        float Ms;
        Check(cudaEventElapsedTime(&Ms, Begin.Handle, End.Handle));
        Samples.push_back(std::llround(double(Ms) * 1e6));
    }
    ReadBack(Q);
    for (Row I = 0; I < Q; ++I) {
        if (Actual[I] != static_cast<Row>(Base.Expected[I])) {
            throw std::runtime_error("wrong device shader result");
        }
    }
    Solver.Release();
    Check(cudaDeviceSynchronize());
    std::sort(Samples.begin(), Samples.end());
    std::cout << Name << ',' << N << ',' << Q << ',' << Base.Misses
              << ",cuda-pilot,1," << Setup << ',' << Samples[Repeats / 2]
              << ',' << Bytes << '\n';
}

} // namespace game

int main(int Argc, char **Argv)
try {
    using namespace game;
    if (Argc != 5) {
        throw std::invalid_argument(
            "game-shader-cuda keys queries miss-percent repeats");
    }
    const auto Count = Number(Argv[1], 10000, 250000);
    const auto Queries = Number(Argv[2], 1, 10000000);
    const auto Rate = Number(Argv[3], 0, 100);
    const auto Repeats = Number(Argv[4], 1, 101);
    const char *Blocking = std::getenv("CUDA_LAUNCH_BLOCKING");
    if (Blocking && *Blocking && std::string(Blocking) != "0") {
        throw std::invalid_argument("unset CUDA_LAUNCH_BLOCKING before timing");
    }
#ifdef GAME_CUDA_PATH
    RequireCudaRuntime();
    for (const auto Name : {"PhOnlineJitOpen", "PhOnlineJitClose",
                            "PerfectHashDllGetClassObject",
                            "PhDownsizeKeys128"}) {
        RequireRuntime(Name, GAME_CORE_PATH, "Shader");
    }
    for (const auto Name : {"PhOnlineJitCreateTableFromDeviceKeys64Ex",
                            "PhOnlineJitCreateTableFromDeviceKeys128Ex",
                            "PhOnlineJitGetCudaDeviceTable",
                            "PhOnlineJitReleaseCudaTable"}) {
        RequireRuntime(Name, GAME_CUDA_PATH, "Shader");
    }
#endif
    PH_ONLINE_JIT_CONTEXT *Raw = nullptr;
    Owner::Verify(PhOnlineJitOpen(&Raw));
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, CloseContext> Context(Raw);
    const Workload Base(Domain::Shader, Count, Queries, Rate);
    const WideShaders Wide(Base);
    std::cout << "workload,keys,queries,misses,method,exact,setup_ns,pass_ns,bytes\n";
    RunShaders<perfecthash::cuda::device_view<Key>>(
        Raw, "shader64", Base.Keys, Base.Probes, Base, Repeats);
    RunShaders<perfecthash::cuda::device_view128>(
        Raw, "shader128", Wide.Keys, Wide.Probes, Base, Repeats);
    if (!std::cout.flush()) {
        throw std::runtime_error("failed to write CSV output");
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

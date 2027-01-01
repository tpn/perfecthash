/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaAlgebraicBench.cu

Abstract:

    Compare four order-preserving CUDA builders on the same 32-bit keys.
    Alternate the family order and the host/device build order by round.
    Check every key's ordinal outside the timer, then time a warmed pass
    over a fixed sample of members. Optionally measure a second pass
    under a persisting L2 policy on the same data.

--*/

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define PH_CU
#include <PerfectHash/PerfectHashCudaLocality.h>
#include "PerfectHashCuda/PilotMphfCuda.cuh"
#include <PerfectHash/PerfectHashAlgebraicCuda.h>
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>

namespace {

using PILOT_VIEW = perfecthash::cuda::static_mphf_ref<uint32_t>;

enum FAMILY {
    CompactPilotRows,
    Rot31,
    TwoEq64,
    TwoEq64Compact,
    FamilyCount
};

const uint64_t Seed = 0x2026122700000001ull;

#define REQUIRE(Expression)                                           \
    do {                                                              \
        if (!(Expression)) {                                          \
            fprintf(stderr, "%s:%d: failed %s\n", __FILE__, __LINE__, \
                    #Expression);                                     \
            exit(1);                                                  \
        }                                                             \
    } while (0)

uint32_t
ParseCount(
    _In_z_ const char *Text,
    _In_ uint32_t Maximum
    )
{
    char *End;
    unsigned long long Value = strtoull(Text, &End, 10);

    REQUIRE(Text[0] >= '0' && Text[0] <= '9' && !*End);
    REQUIRE(Value != 0 && Value <= Maximum);
    return uint32_t(Value);
}

double
Milliseconds(
    _In_ std::chrono::steady_clock::time_point Start
    )
{
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - Start
    ).count();
}

//
// This permutation keeps even short inputs distinct.
//

uint32_t
MakeKey(
    _In_ uint32_t Ordinal
    )
{
    uint32_t Value = Ordinal + uint32_t(Seed);

    Value ^= Value >> 16;
    Value *= 0x7feb352du;
    Value ^= Value >> 15;
    Value *= 0x846ca68bu;
    return Value ^ (Value >> 16);
}

__global__
void
MakeProbes(
    _In_reads_(Count) const uint32_t *Keys,
    _In_ uint32_t Count,
    _Out_writes_(Probes) uint32_t *Queries,
    _In_ uint32_t Probes,
    _In_ uint64_t Salt
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Probes) {
        Queries[Index] = Keys[__umul64hi(PhAlgebraicMix64(Index, Salt), Count)];
    }
}

//
// The pilot table supplies a slot. Include the dependent row read to
// compare the same input-ordinal contract as the algebraic families.
//

__global__
void
PilotRows(
    _In_ PILOT_VIEW View,
    _In_reads_(View.Count) const uint32_t *Rows,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ uint32_t Count,
    _Out_writes_(Count) uint32_t *Indexes
    )
{
    uint32_t First = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    uint32_t Input[4];
    uint32_t Slots[4];
    uint32_t Item;

    if (First + 4 <= Count) {
        for (Item = 0; Item < 4; Item++) {
            Input[Item] = Keys[First + Item];
        }
        View.lookup_tile(Input, Slots);
        for (Item = 0; Item < 4; Item++) {
            Indexes[First + Item] = Rows[Slots[Item]];
        }
    } else {
        for (Item = First; Item < Count; Item++) {
            Indexes[Item] = Rows[View.lookup(Keys[Item])];
        }
    }
}

void
Lookup(
    _In_ FAMILY Family,
    _In_ const PH_ALGEBRAIC_BUILD &Build,
    _In_ const PH_PILOT_CUDA_BUILD &Pilot,
    _In_reads_(Count) const uint32_t *Keys,
    _In_ uint32_t Count,
    _Out_writes_(Count) uint32_t *Indexes,
    _In_ cudaStream_t Stream
    )
{
    if (Family == CompactPilotRows) {
        size_t Bytes = size_t(Pilot.NumParts) * Pilot.BucketsPerPart;
        PILOT_VIEW View = {
            (const uint32_t *)Pilot.Packed,
            Pilot.Packed + Pilot.PackedSize - Bytes,
            Pilot.GlobalSeed,
            uint32_t(Pilot.NumberOfKeys),
            Pilot.NumParts,
            Pilot.BucketsPerPart,
            Pilot.SlotsPerPart
        };
        PilotRows<<<(Count + 1023) / 1024, 256, 0, Stream>>>(
            View, Pilot.SlotToInput, Keys, Count, Indexes
        );
        REQUIRE(cudaGetLastError() == cudaSuccess);
    } else if (Family == Rot31) {
        REQUIRE(PhCudaRot31Lookup(PhRot31MakeView(&Build, Build.Table),
                                   Keys, 4, Count, Indexes, Stream) == 0);
    } else {
        REQUIRE(PhCudaTwoEq64Lookup(PhTwoEq64MakeView(&Build, Build.Table),
                                     Keys, 4, Count, Indexes, Stream) == 0);
    }
}

void
Run(
    _In_ uint32_t Count,
    _In_ uint32_t Rounds,
    _In_ uint32_t Probes,
    _In_ bool Persist
    )
{
    const char *Names[] = {
        "CompactPilot+Row", "Rot31", "TwoEq64", "TwoEq64-1.25"
    };
    PH_CU_LOCALITY_INFO Info = {};
    std::vector<uint32_t> Keys(Count);
    std::vector<uint32_t> Rows(Count);
    std::vector<uint32_t> Result(Count);
    std::vector<uint8_t> HostTable;
    std::vector<uint8_t> Copy;
    uint32_t *DeviceKeys;
    uint32_t *DeviceRows;
    uint32_t *Queries;
    uint32_t *Indexes;
    uint8_t *DeviceTable = nullptr;
    size_t Capacity = 0;
    size_t KeysBytes = size_t(Count) * sizeof(uint32_t);
    void *Workspace;
    cudaStream_t Stream;
    uint32_t Index;
    uint32_t Round;
    uint32_t Position;
    int Device;

    REQUIRE(cudaGetDevice(&Device) == cudaSuccess);
    if (Persist) {
        REQUIRE(PhCuLocalityQuery(Device, &Info) == S_OK);
    }
    for (Index = 0; Index < Count; Index++) {
        Keys[Index] = MakeKey(Index);
    }

    REQUIRE(PhCudaAlgebraicCreateWorkspace(&Workspace) == 0);
    REQUIRE(cudaStreamCreate(&Stream) == cudaSuccess);
    REQUIRE(cudaMalloc(&DeviceKeys, KeysBytes) == cudaSuccess);
    REQUIRE(cudaMalloc(&DeviceRows, KeysBytes) == cudaSuccess);
    REQUIRE(cudaMalloc(&Queries, size_t(Probes) * sizeof(uint32_t)) ==
            cudaSuccess);
    REQUIRE(cudaMalloc(&Indexes, (Probes > Count ? Probes : Count) *
                                 sizeof(uint32_t)) == cudaSuccess);
    REQUIRE(cudaMemcpy(DeviceKeys, Keys.data(), KeysBytes,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    MakeProbes<<<(Probes + 255) / 256, 256, 0, Stream>>>(
        DeviceKeys, Count, Queries, Probes, Seed ^ Count
    );
    REQUIRE(cudaGetLastError() == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(Stream) == cudaSuccess);

    printf("round,family,keys,probes,bits_per_key,attempts,device_ms,"
           "host_ms,gprobes_per_s,persist_gprobes_per_s\n");

    //
    // Round zero warms every image and sizes the reusable workspace.
    //

    for (Round = 0; Round <= Rounds; Round++) {
        for (Position = 0; Position < FamilyCount; Position++) {
            FAMILY Family = FAMILY((Round & 1) ? Position :
                                   FamilyCount - 1 - Position);
            PH_ALGEBRAIC_CUDA_BUILD Request = {};
            PH_ALGEBRAIC_BUILD &Build = Request.Build;
            PH_PILOT_CUDA_BUILD Pilot = {};
            const bool UsePilot = Family == CompactPilotRows;
            double Times[2];
            double Rates[2] = {};
            size_t Bytes;
            size_t TableBytes;
            uint32_t Pass;
            uint32_t Attempts;
            uint64_t Seeds[2];
            auto Probe = [&](const uint32_t *Input, uint32_t Size) {
                Lookup(Family, Build, Pilot, Input, Size, Indexes, Stream);
                REQUIRE(cudaStreamSynchronize(Stream) == cudaSuccess);
            };

            if (UsePilot) {
                Pilot.NumberOfKeys = Count;
                Pilot.KeySizeInBytes = sizeof(uint32_t);
                Pilot.Stream = Stream;
                Pilot.BaseSeed = Seed + 131 * (Round + 1);
                REQUIRE(PhCudaBuildPilotMphf(&Pilot) == PhPilotCudaSuccess);
                Bytes = Pilot.PackedSize;
            } else {
                Request.Stream = Stream;
                Request.Workspace = Workspace;
                Build.SizeOfStruct = sizeof(Build);
                Build.Family = (Family == Rot31 ? PhAlgebraicFamilyRot31 :
                                PhAlgebraicFamilyTwoEq64);
                Build.NumberOfKeys = Count;
                Build.KeySizeInBytes = sizeof(uint32_t);
                Build.BaseSeed = Seed + 0x9000000ull + 0x1000ull * Round;
                Build.Keys = Keys.data();

                //
                // Disable verification in the timed builds. The lookup pass
                // below checks every input ordinal.
                //

                Build.Flags.Verify = 0;
                if (Family == TwoEq64Compact) {
                    Build.CellsPerKey =
                        PH_ALGEBRAIC_TWOEQ64_COMPACT_CELLS_PER_KEY;
                }
                REQUIRE(PhCudaAlgebraicBuild(&Request) == 0);
                Bytes = Build.TableSizeInBytes;
            }
            if (Capacity < Bytes) {
                if (Capacity) {
                    REQUIRE(cudaFree(DeviceTable) == cudaSuccess);
                }
                REQUIRE(cudaMalloc(&DeviceTable, Bytes) == cudaSuccess);
                HostTable.resize(Bytes);
                Copy.resize(Bytes);
                Capacity = Bytes;
            }

            for (Pass = 0; Pass < 2; Pass++) {
                bool OnDevice = (Pass ^ (Round & 1)) != 0;
                const void *Input = OnDevice ? DeviceKeys : Keys.data();
                uint8_t *Table = OnDevice ? DeviceTable : HostTable.data();
                std::chrono::steady_clock::time_point Start;

                if (UsePilot) {
                    Pilot.Keys = Input;
                    Pilot.Packed = Table;
                    Pilot.SlotToInput = OnDevice ? DeviceRows : Rows.data();
                    Pilot.DevicePointers = OnDevice;
                    Start = std::chrono::steady_clock::now();
                    REQUIRE(PhCudaBuildPilotMphf(&Pilot) == PhPilotCudaSuccess);
                } else {
                    Build.Keys = Input;
                    Build.Table = Table;
                    Request.DevicePointers = OnDevice;
                    Start = std::chrono::steady_clock::now();
                    REQUIRE(PhCudaAlgebraicBuild(&Request) == 0);
                }
                Times[OnDevice] = Milliseconds(Start);
                Seeds[OnDevice] = UsePilot ? Pilot.GlobalSeed : Build.Seed;
            }

            //
            // The table and seed are deterministic for the same keys.
            // Prove the bytes, then check every device lookup.
            //

            REQUIRE(Seeds[0] == Seeds[1]);
            REQUIRE(cudaMemcpy(Copy.data(), DeviceTable, Bytes,
                               cudaMemcpyDeviceToHost) == cudaSuccess);
            REQUIRE(memcmp(Copy.data(), HostTable.data(), Bytes) == 0);
            if (UsePilot) {
                REQUIRE(cudaMemcpy(Result.data(), DeviceRows, KeysBytes,
                                   cudaMemcpyDeviceToHost) == cudaSuccess);
                REQUIRE(Result == Rows);
            }

            Build.Table = DeviceTable;
            Pilot.Packed = DeviceTable;
            Pilot.SlotToInput = DeviceRows;

            Probe(DeviceKeys, Count);
            REQUIRE(cudaMemcpy(Result.data(), Indexes, KeysBytes,
                               cudaMemcpyDeviceToHost) == cudaSuccess);
            for (Index = 0; Index < Count; Index++) {
                REQUIRE(Result[Index] == Index);
            }

            for (Pass = 0; Pass < (Persist ? 2u : 1u); Pass++) {
                bool Window = Persist && (Pass ^ (Round & 1)) != 0;
                ULONGLONG Saved = 0;
                std::chrono::steady_clock::time_point Start;

                if (Window) {
                    REQUIRE(PhCuStreamSetPersistingWindow(
                        &Info, Stream, DeviceTable, Bytes, &Saved) == S_OK);
                }
                Probe(Queries, Probes);
                Start = std::chrono::steady_clock::now();
                Probe(Queries, Probes);
                Rates[Window] = double(Probes) / Milliseconds(Start) / 1e6;
                if (Window) {
                    REQUIRE(PhCuStreamSetPersistingWindow(
                        &Info, Stream, nullptr, 0, &Saved) == S_OK);
                }
            }

            TableBytes = Bytes + (UsePilot ? KeysBytes : 0);
            Attempts = UsePilot ? Pilot.Attempts : Build.Attempts;
            if (Round) {
                printf("%u,%s,%u,%u,%.3f,%u,%.4f,%.4f,%.4f,%.4f\n",
                       Round, Names[Family], Count, Probes,
                       8.0 * TableBytes / Count, Attempts, Times[1],
                       Times[0], Rates[0], Rates[1]);
            }
        }
    }

    REQUIRE(cudaFree(DeviceTable) == cudaSuccess);
    REQUIRE(cudaFree(Indexes) == cudaSuccess);
    REQUIRE(cudaFree(Queries) == cudaSuccess);
    REQUIRE(cudaFree(DeviceRows) == cudaSuccess);
    REQUIRE(cudaFree(DeviceKeys) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(Stream) == cudaSuccess);
    PhCudaAlgebraicDestroyWorkspace(Workspace);
}

} // namespace

int
main(
    _In_ int NumberOfArguments,
    _In_reads_(NumberOfArguments) char **Arguments
    )
{
    int Devices;
    cudaError_t Status;
    bool Persist = NumberOfArguments > 1 &&
                   !strcmp(Arguments[NumberOfArguments - 1], "--persist-l2");
    int Count = NumberOfArguments - Persist;

    if (Count > 4) {
        fprintf(stderr, "Usage: %s [keys [rounds [probes]]] [--persist-l2]\n",
                Arguments[0]);
        return 2;
    }
    Status = cudaGetDeviceCount(&Devices);
    if (Status == cudaErrorNoDevice || Status == cudaErrorInsufficientDriver ||
        (Status == cudaSuccess && Devices == 0)) {
        return 77;
    }
    if (Status != cudaSuccess) {
        fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(Status));
        return 1;
    }

    Run(Count > 1 ? ParseCount(Arguments[1], 100000000) : 10000000,
        Count > 2 ? ParseCount(Arguments[2], 10000) : 6,
        Count > 3 ? ParseCount(Arguments[3], 1u << 30) : 1u << 26,
        Persist);
    return 0;
}

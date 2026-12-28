/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    R11CudaTest.cu

Abstract:

    Validate the private CUDA R11 builder against scalar evaluation
    and the inverse permutation produced by the GPU.

--*/

#include <cstdio>
#include <vector>
#include "R11Cuda.cuh"

namespace {

#define REQUIRE(Condition)                                               \
    do {                                                                 \
        if (!(Condition)) {                                              \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #Condition); \
            return false;                                                \
        }                                                                \
    } while (false)

uint64_t
Mix(
    _In_ uint64_t Value
    )
{
    Value = (Value ^ (Value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    Value = (Value ^ (Value >> 27)) * 0x94D049BB133111EBULL;
    return Value ^ (Value >> 31);
}

bool
CheckGeometry()
{
    PH_PILOT_CUDA_BUILD Build = {};

    REQUIRE(PhCudaBuildR11PilotMphf(nullptr) == PhPilotCudaInvalidArgument);
    Build.KeySizeInBytes = sizeof(uint32_t);
    REQUIRE(PhCudaBuildR11PilotMphf(&Build) == PhPilotCudaInvalidArgument);
    Build.NumberOfKeys = R11_MAX_KEYS + 1;
    REQUIRE(PhCudaBuildR11PilotMphf(&Build) == PhPilotCudaInvalidArgument);
    Build.KeySizeInBytes = sizeof(uint64_t);
    Build.NumberOfKeys = R11_CUDA_RAW_KEYS;
    REQUIRE(PhCudaBuildR11PilotMphf(&Build) == PhPilotCudaInvalidArgument);
    Build.DevicePointers = 1;
    Build.NumberOfKeys--;
    REQUIRE(PhCudaBuildR11PilotMphf(&Build) == PhPilotCudaInvalidArgument);
    Build.NumberOfKeys = R11_CUDA_RAW_KEYS + 1;
    REQUIRE(PhCudaBuildR11PilotMphf(&Build) == PhPilotCudaInvalidArgument);
    return true;
}

bool
CheckExport(
    _In_ uint32_t Count
    )
{
    PH_PILOT_CUDA_BUILD Build = {};
    uint32_t Buckets = Count < 64 ? Count : (Count * 10 + 35) / 36;
    uint32_t Prefix = R11_SLOTS - Count;
    std::vector<uint32_t> Keys(Count);
    std::vector<uint32_t> Packed(Prefix + (Buckets + 3) / 4);
    std::vector<uint32_t> Order(Count);
    const uint8_t *Pilots;
    uint32_t Index;

    Build.KeySizeInBytes = sizeof(uint32_t);
    Build.NumberOfKeys = Count;
    REQUIRE(PhCudaBuildR11PilotMphf(&Build) == PhPilotCudaSuccess);
    REQUIRE(Build.SlotsPerPart == R11_SLOTS && Build.NumParts == 1);
    REQUIRE(Build.BucketsPerPart == Buckets);
    REQUIRE(Build.PackedSize == Prefix * sizeof(uint32_t) + Buckets);
    Build.Keys = Keys.data();
    Build.Packed = reinterpret_cast<uint8_t *>(Packed.data());
    Build.SlotToInput = Order.data();
    if (Count > 1) {
        REQUIRE(PhCudaBuildR11PilotMphf(&Build) == PhPilotCudaDuplicateKeys);
    }
    for (Index = 0; Index < Count; Index++) {
        Keys[Index] = Index * 0x9E3779B1u;
    }
    REQUIRE(PhCudaBuildR11PilotMphf(&Build) == PhPilotCudaSuccess);
    REQUIRE(Build.Attempts > 0);
    Pilots = Build.Packed + Prefix * sizeof(uint32_t);
    for (Index = 0; Index < Count; Index++) {
        uint64_t Hash = Mix(Keys[Index] ^ Build.GlobalSeed);
        uint32_t High = (uint32_t)(Hash >> 32);
        uint32_t Square = (uint32_t)(((uint64_t)High * High) >> 32);
        uint32_t Skew = Square - (Square >> 2) + (High >> 2);
        uint32_t Bucket = (uint32_t)(((uint64_t)Skew * Buckets) >> 32);
        uint32_t Slot = R11Slot(Hash, Pilots[Bucket], R11_SLOTS);

        if (Slot >= Count) {
            Slot = Packed[Slot - Count];
        }
        REQUIRE(Slot < Count && Order[Slot] == Index);
    }
    return true;
}

__global__
void
Lookup(
    _In_ R11_CUDA_RAW_VIEW View,
    _In_reads_(R11_CUDA_RAW_KEYS) const uint64_t *Keys,
    _Out_writes_(R11_CUDA_RAW_KEYS) uint32_t *Outputs
    )
{
    uint64_t Input[4];
    uint32_t Slots[4];
    uint32_t Base = blockIdx.x * blockDim.x * 4 + threadIdx.x;
    uint32_t Index;

#pragma unroll
    for (Index = 0; Index < 4; Index++) {
        Input[Index] = Keys[Base + Index * blockDim.x];
    }
    View.Lookup(Input, Slots);
#pragma unroll
    for (Index = 0; Index < 4; Index++) {
        Outputs[Base + Index * blockDim.x] = Slots[Index];
    }
}

bool
CheckRaw()
{
    constexpr uint32_t Count = R11_CUDA_RAW_KEYS;
    constexpr size_t KeyBytes = Count * sizeof(uint64_t);
    constexpr size_t IndexBytes = Count * sizeof(uint32_t);
    PH_PILOT_CUDA_BUILD Build = {};
    R11_CUDA_RAW_VIEW View;
    std::vector<uint64_t> Keys(Count);
    std::vector<uint32_t> Order(Count);
    std::vector<uint32_t> Slots(Count);
    uint64_t *DeviceKeys;
    uint32_t *DeviceSlots;
    uint32_t Index;

    Build.KeySizeInBytes = sizeof(uint64_t);
    Build.NumberOfKeys = Count;
    Build.DevicePointers = 1;
    REQUIRE(PhCudaBuildR11PilotMphf(&Build) == PhPilotCudaSuccess);
    REQUIRE(Build.PackedSize == 10934 && Build.NumParts == 1);
    REQUIRE(View.Build(Build) == PhPilotCudaInvalidArgument);
    REQUIRE(!View.IsValid());
    for (Index = 0; Index < Count; Index++) {
        Keys[Index] = Mix(Index);
    }
    REQUIRE(cudaMalloc(&DeviceKeys, KeyBytes) == cudaSuccess);
    REQUIRE(cudaMalloc(&DeviceSlots, IndexBytes) == cudaSuccess);
    REQUIRE(cudaMalloc(&Build.SlotToInput, IndexBytes) == cudaSuccess);
    REQUIRE(cudaMalloc(&Build.Packed, Build.PackedSize + 1) == cudaSuccess);
    REQUIRE(cudaMemcpy(DeviceKeys, Keys.data(), KeyBytes,
                       cudaMemcpyHostToDevice) == cudaSuccess);
    Build.Keys = DeviceKeys;
    Build.Packed++;
    REQUIRE(View.Build(Build) == PhPilotCudaInvalidArgument);
    REQUIRE(!View.IsValid());
    Build.Packed--;
    REQUIRE(View.Build(Build) == PhPilotCudaSuccess);
    REQUIRE(View.IsValid());
    Lookup<<<Count / (4 * 256), 256>>>(View, DeviceKeys, DeviceSlots);
    REQUIRE(cudaGetLastError() == cudaSuccess);
    REQUIRE(cudaMemcpy(Slots.data(), DeviceSlots, IndexBytes,
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(Order.data(), Build.SlotToInput, IndexBytes,
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (Index = 0; Index < Count; Index++) {
        REQUIRE(Slots[Index] < Count && Order[Slots[Index]] == Index);
    }
    Build.DevicePointers = 0;
    REQUIRE(View.Build(Build) == PhPilotCudaInvalidArgument);
    REQUIRE(!View.IsValid());
    REQUIRE(cudaFree(Build.Packed) == cudaSuccess);
    REQUIRE(cudaFree(Build.SlotToInput) == cudaSuccess);
    REQUIRE(cudaFree(DeviceSlots) == cudaSuccess);
    REQUIRE(cudaFree(DeviceKeys) == cudaSuccess);
    return true;
}

} // namespace

int
main(
    void
    )
{
    int Count = 0;
    cudaError_t Status;

    if (!CheckGeometry()) {
        return 1;
    }
    Status = cudaGetDeviceCount(&Count);
    if (Status == cudaErrorNoDevice || Status == cudaErrorInsufficientDriver ||
        (Status == cudaSuccess && Count == 0)) {
        return 77;
    }
    if (Status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(Status));
        return 1;
    }
    if (!CheckExport(1) || !CheckExport(63) || !CheckExport(64) ||
        !CheckExport(R11_MAX_KEYS) || !CheckRaw()) {
        return 1;
    }
    return 0;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotMphfCudaTests.cpp

Abstract:

    Compare direct CUDA builds with the opt-in CUDA path through the
    online API. Check packed bytes and verify the inverse slot mapping
    with the existing CPU lookup on that GPU-built table.

--*/

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PerfectHashErrors.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <PerfectHash/PerfectHashCompat.h>
#endif
#include "PilotMphfCuda.cuh"

#include <cuda_runtime_api.h>
#include <cub/version.cuh>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr uint64_t Seed = 0x2021050819811025ULL;

#define REQUIRE(Condition)                                          \
    do {                                                            \
        if (!(Condition)) {                                         \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                         #Condition);                               \
            return false;                                           \
        }                                                           \
    } while (false)

bool
CheckInvalidArguments()
{
    PH_PILOT_CUDA_BUILD Build{};
    REQUIRE(PhCudaBuildPilotMphf(nullptr) == PhPilotCudaInvalidArgument);
    Build.KeySizeInBytes = 4;
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaInvalidArgument);
    Build.NumberOfKeys = 1;
    Build.KeySizeInBytes = 2;
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaInvalidArgument);
    Build.KeySizeInBytes = 4;
    Build.NumberOfKeys = INT32_MAX;
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaSuccess);
    ++Build.NumberOfKeys;
#if CUB_VERSION < 101700
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaInvalidArgument);
#else
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaSuccess);
#endif
    Build.NumberOfKeys = uint64_t{UINT32_MAX} + 1;
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaInvalidArgument);

    Build.NumberOfKeys = 1;
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaSuccess);
    REQUIRE(Build.PackedSize > 0);
    std::vector<uint8_t> Packed(Build.PackedSize);
    Build.Packed = Packed.data();
    auto Invalid = Build;
    REQUIRE(PhCudaBuildPilotMphf(&Invalid) == PhPilotCudaInvalidArgument);
    uint32_t Key = 0;
    Build.Keys = &Key;
    Invalid = Build;
    Invalid.DevicePointers = 2;
    REQUIRE(PhCudaBuildPilotMphf(&Invalid) == PhPilotCudaInvalidArgument);
    Invalid = Build;
    ++Invalid.Packed;
    REQUIRE(PhCudaBuildPilotMphf(&Invalid) == PhPilotCudaInvalidArgument);
    --Build.PackedSize;
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaInvalidArgument);
    return true;
}

template<class Key>
int32_t
CreateOnline(
    PH_ONLINE_JIT_CONTEXT *Context,
    const std::vector<Key> &Keys,
    PH_ONLINE_JIT_TABLE **Table
    )
{
    constexpr auto Hash = PhOnlineJitHashMulshrolate2RX;
    PH_ONLINE_JIT_CREATE_FLAGS Flags{};
    Flags.CompactPilot = 1;
    if constexpr (sizeof(Key) == 4) {
        return PhOnlineJitCreateTable32Ex(Context, Hash, Keys.data(),
                                          Keys.size(), &Flags, Table);
    } else {
        return PhOnlineJitCreateTable64Ex(Context, Hash, Keys.data(),
                                          Keys.size(), &Flags, Table);
    }
}

template<class Key>
bool
CheckDuplicates(PH_ONLINE_JIT_CONTEXT *Context)
{
    for (size_t Count : {3u, 70u, 256u, 257u, 65536u}) {
        std::vector<Key> Keys(Count, Key{42});
        if (Count == 3) {
            Keys[1] = 17;
        }
        PH_PILOT_CUDA_BUILD Build{};
        Build.KeySizeInBytes = sizeof(Key);
        Build.NumberOfKeys = Count;
        REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaSuccess);
        std::vector<uint8_t> Packed(Build.PackedSize);
        Build.Keys = Keys.data();
        Build.Packed = Packed.data();
        REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaDuplicateKeys);

        PH_ONLINE_JIT_TABLE *Table = nullptr;
        REQUIRE(CreateOnline(Context, Keys, &Table) ==
                PH_E_DUPLICATE_KEYS_DETECTED);
        REQUIRE(Table == nullptr);
    }
    return true;
}

bool
CheckRetry(size_t Count)
{
    //
    // Invert the first attempt's SplitMix64 so all distinct keys
    // have the same high hash word. This forces an oversized bucket.
    //

    std::vector<uint64_t> Keys(Count);
    for (size_t Index = 0; Index < Keys.size(); ++Index) {
        uint64_t Hash = (uint64_t{0x88776655} << 32) | Index;
        Hash ^= (Hash >> 31) ^ (Hash >> 62);
        Hash *= 0x319642b2d24d8ec3ULL;
        Hash ^= (Hash >> 27) ^ (Hash >> 54);
        Hash *= 0x96de1b173f119089ULL;
        Hash ^= (Hash >> 30) ^ (Hash >> 60);
        Keys[Index] = Hash ^ 0xb5ce2a60943122a1ULL;
    }

    PH_PILOT_CUDA_BUILD Build{};
    Build.Keys = Keys.data();
    Build.KeySizeInBytes = sizeof(uint64_t);
    Build.NumberOfKeys = Keys.size();
    Build.BaseSeed = Seed;
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaSuccess);
    std::vector<uint8_t> Packed(Build.PackedSize);
    Build.Packed = Packed.data();
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaSuccess);
    REQUIRE(Build.Attempts > 1);
    // Straddle two blocks of sorted hashes in the larger case.
    size_t Right = Count > 256 ? 256 : 1;
    Keys[Right] = Keys[Right - 1];
    REQUIRE(PhCudaBuildPilotMphf(&Build) == PhPilotCudaDuplicateKeys);
    return true;
}

bool
CheckDeviceBuild(const PH_PILOT_CUDA_BUILD &Host, cudaStream_t Stream)
{
    const size_t KeyBytes = Host.NumberOfKeys * Host.KeySizeInBytes;
    const size_t MapBytes = Host.NumberOfKeys * sizeof(uint32_t);
    void *Raw = nullptr;
    REQUIRE(cudaMalloc(&Raw, KeyBytes + 4 + MapBytes + Host.PackedSize)
            == cudaSuccess);
    std::unique_ptr<void, decltype(&cudaFree)> Buffer(Raw, cudaFree);
    auto Device = Host;
    Device.DevicePointers = 1;
    Device.GlobalSeed = 0;
    Device.Attempts = 0;
    Device.Keys = Raw;
    auto Map = static_cast<uint8_t *>(Raw) + KeyBytes + 4;
    Device.SlotToInput = reinterpret_cast<uint32_t *>(Map);
    Device.Packed = Map + MapBytes;
    REQUIRE(cudaMemcpyAsync(Raw, Host.Keys, KeyBytes, cudaMemcpyHostToDevice,
                            Stream) == cudaSuccess);
    if (Host.NumberOfKeys == 33) {
        // Keep all buffers on the device and only misalign the keys.
        auto Unaligned = Device;
        Unaligned.Keys = static_cast<uint8_t *>(Raw) + 1;
        REQUIRE(PhCudaBuildPilotMphf(&Unaligned) == PhPilotCudaInvalidArgument);

        // Pageable host memory can also be device accessible on some GPUs.
        cudaPointerAttributes Attributes{};
        REQUIRE(cudaPointerGetAttributes(&Attributes, Host.Keys) == cudaSuccess);
        if (Attributes.devicePointer != Host.Keys) {
            auto Inaccessible = Device;
            Inaccessible.Keys = Host.Keys;
            REQUIRE(PhCudaBuildPilotMphf(&Inaccessible) ==
                    PhPilotCudaInvalidArgument);
        }
    }
    REQUIRE(PhCudaBuildPilotMphf(&Device) == PhPilotCudaSuccess);
    REQUIRE(cudaStreamQuery(Stream) == cudaSuccess);
    REQUIRE(Device.GlobalSeed == Host.GlobalSeed);
    REQUIRE(Device.Attempts == Host.Attempts);
    REQUIRE(Device.PackedSize == Host.PackedSize);

    std::vector<uint8_t> Copy(MapBytes + Host.PackedSize);
    REQUIRE(cudaMemcpy(Copy.data(), Map, Copy.size(), cudaMemcpyDeviceToHost)
            == cudaSuccess);
    REQUIRE(std::memcmp(Copy.data(), Host.SlotToInput, MapBytes) == 0);
    REQUIRE(std::memcmp(Copy.data() + MapBytes, Host.Packed,
                        Host.PackedSize) == 0);
    return true;
}

template<class Key>
bool
CheckTable(
    PH_ONLINE_JIT_CONTEXT *Context,
    cudaStream_t Stream,
    size_t Count
    )
{
    std::vector<Key> Keys(Count);
    for (size_t Index = 0; Index < Count; ++Index) {
        if constexpr (sizeof(Key) == 4) {
            Keys[Index] = static_cast<uint32_t>(Index * 2);
        } else {
            // Adjacent pairs differ in the upper half only.
            Keys[Index] = (uint64_t{Index} << 32) | (Index / 2);
        }
    }
    if (Count > 1) {
        Keys[1] = static_cast<Key>(-1);
    }

    PH_PILOT_CUDA_BUILD Host{};
    Host.NumberOfKeys = Count;
    Host.KeySizeInBytes = sizeof(Key);
    Host.BaseSeed = Seed;
    Host.Stream = Stream;
    REQUIRE(PhCudaBuildPilotMphf(&Host) == PhPilotCudaSuccess);
    const size_t Slots = size_t{Host.NumParts} * Host.SlotsPerPart;
    const size_t Buckets = size_t{Host.NumParts} * Host.BucketsPerPart;
    REQUIRE(Slots >= Count && Buckets > 0);
    REQUIRE(Count < 262144 || Host.NumParts >= 2);
    REQUIRE(Host.PackedSize == 4 * (Slots - Count) + Buckets);
    if (Count >= 4096) {
        const double Bits = 8.0 * Host.PackedSize / Count;
        REQUIRE(Bits >= 2.55 && Bits <= 2.68);
    }
    std::vector<uint8_t> Packed(Host.PackedSize, 0xA5);
    std::vector<uint32_t> Order(Count, UINT32_MAX);
    Host.Keys = Keys.data();
    Host.Packed = Packed.data();
    Host.SlotToInput = Order.data();
    REQUIRE(PhCudaBuildPilotMphf(&Host) == PhPilotCudaSuccess);
    REQUIRE(Host.Attempts > 0 && Host.PackedSize == Packed.size());
    REQUIRE(CheckDeviceBuild(Host, Stream));

    if (Count == 33) {
        std::vector<uint8_t> Bytes(Count * sizeof(Key) + 1);
        std::memcpy(Bytes.data() + 1, Keys.data(), Count * sizeof(Key));
        std::vector<uint8_t> Copy(Packed.size());
        auto Unaligned = Host;
        Unaligned.Keys = Bytes.data() + 1;
        Unaligned.Packed = Copy.data();
        Unaligned.SlotToInput = nullptr;
        REQUIRE(PhCudaBuildPilotMphf(&Unaligned) == PhPilotCudaSuccess);
        REQUIRE(Copy == Packed);
    }

    PH_ONLINE_JIT_TABLE *Raw = nullptr;
    REQUIRE(CreateOnline(Context, Keys, &Raw) >= 0 && Raw);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Table(Raw, PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_TABLE_INFO Info{};
    REQUIRE(PhOnlineJitGetTableInfo(Raw, &Info) >= 0);
    REQUIRE(Info.KeySizeInBytes == sizeof(Key));
    REQUIRE(Info.HashMask == Host.BucketsPerPart);
    REQUIRE(((uint64_t{Info.Seed2} << 32) | Info.Seed1) == Host.GlobalSeed);

    void *Data = nullptr;
    size_t Bytes = 0;
    uint32_t ElementSize = 0;
    REQUIRE(PhOnlineJitGetCudaTableData(Raw, &Data, &Bytes, &ElementSize,
                                         nullptr) >= 0);
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
        Export(Data, PhOnlineJitFreeCudaTableData);
    REQUIRE(Data && Bytes == Packed.size() && ElementSize == 1);
    REQUIRE(std::memcmp(Packed.data(), Data, Bytes) == 0);

    // The inverse check proves that every CPU result is unique and in range.
    std::vector<uint32_t> Results(Count, UINT32_MAX);
    if constexpr (sizeof(Key) == 4) {
        REQUIRE(PhOnlineJitIndex32Batch(Raw, Keys.data(), Count,
                                        Results.data()) >= 0);
    } else {
        REQUIRE(PhOnlineJitIndex64Batch(Raw, Keys.data(), Count,
                                        Results.data()) >= 0);
    }
    for (size_t Index = 0; Index < Count; ++Index) {
        REQUIRE(Results[Index] < Count && Order[Results[Index]] == Index);
    }
    return true;
}

bool
Run(bool Batch)
{
#ifdef _WIN32
    REQUIRE(_putenv_s("PERFECT_HASH_PILOT_CUDA", "1") == 0);
#else
    REQUIRE(setenv("PERFECT_HASH_PILOT_CUDA", "1", 1) == 0);
#endif
    PH_ONLINE_JIT_CONTEXT *Raw = nullptr;
    REQUIRE(PhOnlineJitOpen(&Raw) >= 0);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Context(Raw, PhOnlineJitClose);
    REQUIRE(PhOnlineJitSetDeterministicRngSeed(Raw, Seed, 1) >= 0);
    REQUIRE(CheckRetry(65));
    REQUIRE(CheckRetry(513));
    REQUIRE(CheckDuplicates<uint32_t>(Raw));
    REQUIRE(CheckDuplicates<uint64_t>(Raw));

    cudaStream_t Stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&Stream, cudaStreamNonBlocking)
            == cudaSuccess);
    std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)>
        Guard(Stream, cudaStreamDestroy);
    if (Batch) {
        // Cross the cohort boundary with a partial last batch of parts.
        return CheckTable<uint32_t>(Raw, Stream, (1u << 24) + 17);
    }
    for (size_t Count : {1u, 2u, 31u, 32u, 33u, 63u, 64u, 65u,
                         2047u, 2048u, 2049u, 4096u, 31016u,
                         65535u, 65536u, 65537u, 100000u, 262143u, 262144u,
                         786432u, 786433u, 1000000u, 1572865u}) {
        std::printf("CompactPilot %zu keys\n", Count);
        REQUIRE(CheckTable<uint32_t>(Raw, Stream, Count));
        REQUIRE(CheckTable<uint64_t>(Raw, Stream, Count));
    }
    return true;
}

} // namespace

int
main(int Argc, char **Argv)
{
    int Count = 0;
    if (!CheckInvalidArguments()) {
        return 1;
    }
    const auto Result = cudaGetDeviceCount(&Count);
    if (Result == cudaErrorNoDevice || Result == cudaErrorInsufficientDriver ||
        (Result == cudaSuccess && Count == 0)) {
        std::puts("No CUDA device or compatible driver");
        return 77;
    }
    if (Result != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceCount: %s\n",
                     cudaGetErrorString(Result));
        return 1;
    }
    if (Argc == 2 && std::strcmp(Argv[1], "--error-recovery") == 0) {
        // Leave a recoverable CUDA error on this thread before building.
        if (cudaSetDevice(-1) != cudaErrorInvalidDevice ||
            cudaPeekAtLastError() != cudaErrorInvalidDevice) {
            return 1;
        }
        return CheckRetry(65) ? 0 : 1;
    }
    bool Batch = Argc == 2 && std::strcmp(Argv[1], "--batch") == 0;
    if (Batch) {
        size_t Free = 0;
        size_t Total = 0;
        if (cudaMemGetInfo(&Free, &Total) != cudaSuccess) {
            return 1;
        }
        if (Free < (size_t{2} << 30)) {
            std::puts("Insufficient free memory for multi-batch test");
            return 77;
        }
    }
    return Run(Batch) ? 0 : 1;
}

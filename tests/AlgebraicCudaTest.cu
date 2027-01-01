/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    AlgebraicCudaTest.cu

Abstract:

    CUDA tests for the Rot31 and TwoEq64 families.  For each family, key
    width and size:

      - build on the device from host keys and from device keys,
      - build on the host with the same seed and require identical tables,
      - confirm on the host that the keys map to a permutation of [0, N)
        with every key at its own ordinal,
      - run the batched device lookup and require the same,
      - call the lookup from a kernel in this file through a device view.

    Also check duplicate keys, tiny sets, workspace reuse and stage times.
    Exit with 77 when no device is available.

    Usage:

        AlgebraicCudaTest [--max-keys N | --large | --error-recovery]

--*/

#include <PerfectHash/PerfectHashAlgebraicCuda.h>

#include <cuda_runtime.h>
#include <PerfectHash/PerfectHashCudaLocality.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CHECK(Expression)                                             \
    do {                                                              \
        if (!(Expression)) {                                          \
            fprintf(stderr, "%s:%d: failed %s\n", __FILE__, __LINE__, \
                    #Expression);                                     \
            return false;                                             \
        }                                                             \
    } while (0)

#define CUDA_CHECK(Expression)                                             \
    do {                                                                   \
        cudaError_t Error_ = (Expression);                                 \
        if (Error_ != cudaSuccess) {                                       \
            fprintf(stderr, "%s:%d: failed %s (%s)\n", __FILE__, __LINE__, \
                    #Expression, cudaGetErrorString(Error_));              \
            return false;                                                  \
        }                                                                  \
    } while (0)

//
// A caller's own kernel using the public lookups through a device view.
//

template<typename KEY>
__global__
void
CountMismatchesKernel(
    _In_ PH_ROT31_VIEW Rot31View,
    _In_ PH_TWOEQ64_VIEW TwoEq64View,
    _In_ uint32_t UseRot31,
    _In_reads_(Count) const KEY *Keys,
    _In_ uint32_t Count,
    _Inout_ uint32_t *Mismatches
    )
{
    uint32_t Index = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t Result;

    if (Index < Count) {
        Result = (UseRot31 ?
                  PhRot31Index(Rot31View, Keys[Index]) :
                  PhTwoEq64Index(TwoEq64View, Keys[Index]));
        if (Result != Index) {
            atomicAdd(Mismatches, 1u);
        }
    }
}

uint32_t
Mix32(
    _In_ uint32_t Value
    )
{
    Value ^= Value >> 16;
    Value *= 0x7feb352du;
    Value ^= Value >> 15;
    Value *= 0x846ca68bu;
    return Value ^ (Value >> 16);
}

std::vector<uint8_t>
MakeKeys(
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ uint64_t Salt
    )
{
    std::vector<uint8_t> Bytes(NumberOfKeys * KeySizeInBytes);

    uint64_t Index;

    for (Index = 0; Index < NumberOfKeys; Index++) {
        if (KeySizeInBytes == 4) {
            uint32_t Key = Mix32((uint32_t)Index + (uint32_t)Salt);

            memcpy(&Bytes[Index * 4], &Key, 4);
        } else {
            uint64_t Key = PhAlgebraicMix64(Index,
                                            Salt ^ 0x243f6a8885a308d3ull);

            memcpy(&Bytes[Index * 8], &Key, 8);
        }
    }

    return Bytes;
}

PH_ALGEBRAIC_BUILD
MakeRequest(
    _In_ PH_ALGEBRAIC_FAMILY Family,
    _In_ const void *Keys,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes
    )
{
    PH_ALGEBRAIC_BUILD Build;

    memset(&Build, 0, sizeof(Build));
    Build.SizeOfStruct = sizeof(Build);
    Build.Family = Family;
    Build.Keys = Keys;
    Build.NumberOfKeys = NumberOfKeys;
    Build.KeySizeInBytes = KeySizeInBytes;
    Build.BaseSeed = 0x5eed0000 + NumberOfKeys;
    Build.Flags.Verify = 1;
    return Build;
}

bool
CheckPermutation(
    _In_ const std::vector<uint32_t> &Indexes
    )
{
    std::vector<uint8_t> Seen(Indexes.size(), 0);

    size_t Index;

    for (Index = 0; Index < Indexes.size(); Index++) {
        CHECK(Indexes[Index] < Indexes.size());
        CHECK(Seen[Indexes[Index]] == 0);
        Seen[Indexes[Index]] = 1;
        CHECK(Indexes[Index] == (uint32_t)Index);
    }

    return true;
}

//
// Require a domain-specific host build to match the CPU table when
// both placement operations are available. Even a single-domain device
// can check that a workspace cannot change its placement after a build.
//

bool
CheckLocality(
    _In_ PH_ALGEBRAIC_CUDA_BUILD Request,
    _In_ const std::vector<uint8_t> &Reference
    )
{
    PH_CU_PARTITION_SET Partitions;
    PH_CU_LARGE_ALLOCATION Allocation;
    std::vector<uint8_t> Table(Reference.size(), 0xa5);
    int32_t Expected = PhAlgebraicRuntimeError;
    int32_t Status;
    int32_t Retry = PhAlgebraicSuccess;
    HRESULT Result;
    int Device;

    Request.Build.Table = Table.data();
    Request.Stages = nullptr;
    Request.LocalityDomainPlusOne = 1;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicInvalidArgument);

    CUDA_CHECK(cudaGetDevice(&Device));
    Result = PhCuPartitionCreate(Device, 0, nullptr, &Partitions);
    if (SUCCEEDED(Result)) {
        Result = PhCuPartitionAllocate(&Partitions, 0, 4096, &Allocation);
        if (SUCCEEDED(Result)) {
            PhCuLargeFree(&Allocation);
            Expected = PhAlgebraicSuccess;
        } else if (Result == PH_E_CUDA_OUT_OF_MEMORY) {
            Expected = PhAlgebraicOutOfMemory;
        }
        PhCuPartitionDestroy(&Partitions);
    }

    CHECK(PhCudaAlgebraicCreateWorkspace(&Request.Workspace) ==
          PhAlgebraicSuccess);
    Status = PhCudaAlgebraicBuild(&Request);
    if (Status == PhAlgebraicSuccess) {
        Request.LocalityDomainPlusOne = 2;
        Retry = PhCudaAlgebraicBuild(&Request);
    }
    PhCudaAlgebraicDestroyWorkspace(Request.Workspace);

    CHECK(Status == Expected);
    if (Status == PhAlgebraicSuccess) {
        CHECK(Table == Reference);
        CHECK(Retry == PhAlgebraicInvalidArgument);
    }
    return true;
}

bool
RunCase(
    _In_ PH_ALGEBRAIC_FAMILY Family,
    _In_ uint64_t NumberOfKeys,
    _In_ uint32_t KeySizeInBytes,
    _In_ double CellsPerKey,
    _In_ uint32_t SlopeBits,
    _In_ bool ErrorRecovery,
    _In_ void *Workspace
    )
/*++

Routine Description:

    Build one table every supported way and check every lookup path.

Arguments:

    Family - Supplies the family.

    NumberOfKeys - Supplies the number of keys.

    KeySizeInBytes - Supplies 4 or 8.

    CellsPerKey - Supplies a geometry override or zero for the default.

    SlopeBits - Supplies the TwoEq64 slope width or zero for the default.

    ErrorRecovery - Inject a recoverable CUDA error before lookup.

    Workspace - Supplies a workspace shared by all cases.

Return Value:

    True on success.

--*/
{
    const bool Rot31 = (Family == PhAlgebraicFamilyRot31);
    const std::vector<uint8_t> Keys = MakeKeys(NumberOfKeys,
                                               KeySizeInBytes,
                                               NumberOfKeys);
    PH_ALGEBRAIC_CUDA_STAGES Stages;
    PH_ALGEBRAIC_CUDA_BUILD Request;
    PH_ALGEBRAIC_CUDA_BUILD DeviceRequest;
    PH_ALGEBRAIC_BUILD Host;
    PH_ROT31_VIEW Rot31View;
    PH_TWOEQ64_VIEW TwoEq64View;
    std::vector<uint8_t> DeviceBuiltTable;
    std::vector<uint8_t> HostTable;
    std::vector<uint8_t> Table;
    std::vector<uint32_t> Indexes(NumberOfKeys);
    void *DeviceKeys = nullptr;
    void *DeviceTable = nullptr;
    uint32_t *DeviceIndexes = nullptr;
    uint32_t *DeviceMismatches = nullptr;
    uint32_t Mismatches = 0;
    const uint32_t Blocks = (uint32_t)((NumberOfKeys + 255) / 256);

    //
    // Device build from host buffers.
    //

    memset(&Request, 0, sizeof(Request));
    memset(&Stages, 0, sizeof(Stages));
    Request.Build = MakeRequest(Family,
                                Keys.data(),
                                NumberOfKeys,
                                KeySizeInBytes);
    Request.Build.CellsPerKey = CellsPerKey;
    Request.Build.SlopeBits = SlopeBits;
    Request.Workspace = Workspace;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicSuccess);
    CHECK(Request.Build.TableSizeInBytes != 0);
    CHECK(Request.Build.SlopeBits ==
          (SlopeBits ? SlopeBits : (Rot31 ? 0 : 16)));
    if (NumberOfKeys >= 16 && NumberOfKeys % 16 == 0 &&
        CellsPerKey == PH_ALGEBRAIC_TWOEQ64_COMPACT_CELLS_PER_KEY) {
        CHECK(Request.Build.TableSizeInBytes == NumberOfKeys * 5);
    }

    Table.resize(Request.Build.TableSizeInBytes);
    Request.Build.Table = Table.data();
    Request.Stages = &Stages;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicSuccess);

    //
    // The host builder reaches the same seed and the same table.
    //

    Host = MakeRequest(Family, Keys.data(), NumberOfKeys, KeySizeInBytes);
    Host.CellsPerKey = CellsPerKey;
    Host.SlopeBits = SlopeBits;
    CHECK(PhAlgebraicBuild(&Host) == PhAlgebraicSuccess);
    HostTable.resize(Host.TableSizeInBytes);
    Host.Table = HostTable.data();
    CHECK(PhAlgebraicBuild(&Host) == PhAlgebraicSuccess);

    CHECK(Host.TableSizeInBytes == Request.Build.TableSizeInBytes);
    CHECK(Host.Seed == Request.Build.Seed);
    CHECK(Host.Attempts == Request.Build.Attempts);
    CHECK(Host.Size1 == Request.Build.Size1);
    CHECK(Host.Size2 == Request.Build.Size2);
    CHECK(Host.Waves == Request.Build.Waves);
    CHECK(HostTable == Table);
    if (NumberOfKeys == 10 && Rot31 && KeySizeInBytes == 4 && !ErrorRecovery) {
        CHECK(CheckLocality(Request, HostTable));
    }

    //
    // Host lookups over the device-built table.
    //

    CHECK(PhAlgebraicVerify(&Request.Build) == PhAlgebraicSuccess);
    Rot31View = PhRot31MakeView(&Request.Build, Table.data());
    TwoEq64View = PhTwoEq64MakeView(&Request.Build, Table.data());

    if (Rot31 && KeySizeInBytes == 4) {
        PhRot31IndexBatchPrefetch32(Rot31View,
                                    (const uint32_t *)Keys.data(),
                                    NumberOfKeys,
                                    Indexes.data());
    } else if (Rot31) {
        PhRot31IndexBatchPrefetch64(Rot31View,
                                    (const uint64_t *)Keys.data(),
                                    NumberOfKeys,
                                    Indexes.data());
    } else if (KeySizeInBytes == 4) {
        PhTwoEq64IndexBatchPrefetch32(TwoEq64View,
                                      (const uint32_t *)Keys.data(),
                                      NumberOfKeys,
                                      Indexes.data());
    } else {
        PhTwoEq64IndexBatchPrefetch64(TwoEq64View,
                                      (const uint64_t *)Keys.data(),
                                      NumberOfKeys,
                                      Indexes.data());
    }

    CHECK(CheckPermutation(Indexes));

    //
    // Device build from device buffers.
    //

    CUDA_CHECK(cudaMalloc(&DeviceKeys, Keys.size()));
    CUDA_CHECK(cudaMalloc(&DeviceTable, Table.size()));
    CUDA_CHECK(cudaMalloc(&DeviceIndexes, NumberOfKeys * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&DeviceMismatches, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(DeviceKeys,
                          Keys.data(),
                          Keys.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(DeviceTable, 0xa5, Table.size()));

    memset(&DeviceRequest, 0, sizeof(DeviceRequest));
    DeviceRequest.Build = MakeRequest(Family,
                                      DeviceKeys,
                                      NumberOfKeys,
                                      KeySizeInBytes);
    DeviceRequest.Build.CellsPerKey = CellsPerKey;
    DeviceRequest.Build.SlopeBits = SlopeBits;
    DeviceRequest.Build.Table = DeviceTable;
    DeviceRequest.Build.TableSizeInBytes = Table.size();
    DeviceRequest.Workspace = Workspace;
    DeviceRequest.DevicePointers = 0;
    CHECK(PhCudaAlgebraicBuild(&DeviceRequest) == PhAlgebraicInvalidArgument);
    DeviceRequest.DevicePointers = 1;
    CHECK(PhCudaAlgebraicBuild(&DeviceRequest) == PhAlgebraicSuccess);
    CHECK(DeviceRequest.Build.Seed == Request.Build.Seed);

    DeviceBuiltTable.resize(Table.size());
    CUDA_CHECK(cudaMemcpy(DeviceBuiltTable.data(),
                          DeviceTable,
                          Table.size(),
                          cudaMemcpyDeviceToHost));
    CHECK(DeviceBuiltTable == Table);

    //
    // Batched device lookup.
    //

    Rot31View = PhRot31MakeView(&DeviceRequest.Build, DeviceTable);
    TwoEq64View = PhTwoEq64MakeView(&DeviceRequest.Build, DeviceTable);
    CUDA_CHECK(cudaMemset(DeviceIndexes,
                          0xff,
                          NumberOfKeys * sizeof(uint32_t)));

    //
    // Run deliberate API errors separately from the sanitizer cases.
    //

    if (ErrorRecovery) {
        CHECK(cudaSetDevice(-1) == cudaErrorInvalidDevice);
        CHECK(cudaPeekAtLastError() == cudaErrorInvalidDevice);
    }
    if (Rot31) {
        CHECK(PhCudaRot31Lookup(Rot31View,
                                DeviceKeys,
                                KeySizeInBytes,
                                NumberOfKeys,
                                DeviceIndexes,
                                nullptr) == PhAlgebraicSuccess);
    } else {
        CHECK(PhCudaTwoEq64Lookup(TwoEq64View,
                                  DeviceKeys,
                                  KeySizeInBytes,
                                  NumberOfKeys,
                                  DeviceIndexes,
                                  nullptr) == PhAlgebraicSuccess);
    }
#if defined(PH_TEST_STATIC_CUDART) && PH_TEST_STATIC_CUDART
    if (ErrorRecovery) {
        CHECK(cudaGetLastError() == cudaErrorInvalidDevice);
    }
#endif

    CUDA_CHECK(cudaMemcpy(Indexes.data(),
                          DeviceIndexes,
                          NumberOfKeys * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
    CHECK(CheckPermutation(Indexes));

    //
    // One word into each buffer, the batch cannot use vector loads.
    // Leave a sentinel before the output and check the original ordinals.
    //

    if (NumberOfKeys == 10 && KeySizeInBytes == 4 && !ErrorRecovery) {
        const uint32_t *First = (const uint32_t *)DeviceKeys + 1;
        uint32_t *Output = DeviceIndexes + 1;
        const uint64_t Count = NumberOfKeys - 1;

        CUDA_CHECK(cudaMemset(DeviceIndexes,
                              0xff,
                              NumberOfKeys * sizeof(uint32_t)));
        if (Rot31) {
            CHECK(PhCudaRot31Lookup(Rot31View, First, 4, Count,
                                    Output, nullptr) == PhAlgebraicSuccess);
        } else {
            CHECK(PhCudaTwoEq64Lookup(TwoEq64View, First, 4, Count,
                                      Output, nullptr) == PhAlgebraicSuccess);
        }
        CUDA_CHECK(cudaMemcpy(Indexes.data(),
                              DeviceIndexes,
                              NumberOfKeys * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        CHECK(Indexes[0] == UINT32_MAX);
        Indexes[0] = 0;
        CHECK(CheckPermutation(Indexes));
    }

    //
    // The same lookups from a kernel in this file.
    //

    CUDA_CHECK(cudaMemset(DeviceMismatches, 0, sizeof(uint32_t)));
    if (KeySizeInBytes == 4) {
        CountMismatchesKernel<uint32_t><<<Blocks, 256>>>(
            Rot31View,
            TwoEq64View,
            Rot31,
            (const uint32_t *)DeviceKeys,
            (uint32_t)NumberOfKeys,
            DeviceMismatches
        );
    } else {
        CountMismatchesKernel<uint64_t><<<Blocks, 256>>>(
            Rot31View,
            TwoEq64View,
            Rot31,
            (const uint64_t *)DeviceKeys,
            (uint32_t)NumberOfKeys,
            DeviceMismatches
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&Mismatches,
                          DeviceMismatches,
                          sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
    CHECK(Mismatches == 0);

    printf("%-8s keys=%-9llu width=%u attempts=%u waves=%u cycles=%u "
           "bits/key=%.2f stages(ms): init=%.3f insert=%.3f peel=%.3f "
           "assign=%.3f verify=%.3f ok\n",
           Rot31 ? "Rot31" : "TwoEq64",
           (unsigned long long)NumberOfKeys,
           KeySizeInBytes * 8,
           Request.Build.Attempts,
           Request.Build.Waves,
           Request.Build.PinnedCycles,
           8.0 * (double)Table.size() / (double)NumberOfKeys,
           Stages.InitializeMs,
           Stages.InsertMs,
           Stages.PeelMs,
           Stages.AssignMs,
           Stages.VerifyMs);

    //
    // Reuse the host build's timings for a device-only build that
    // performs neither verification nor host transfers.
    //

    if (NumberOfKeys == 10) {
        Stages.VerifyMs = 1.0;
        Stages.TransferMs = 1.0;
        DeviceRequest.Stages = &Stages;
        DeviceRequest.Build.Flags.Verify = 0;
        CHECK(PhCudaAlgebraicBuild(&DeviceRequest) == PhAlgebraicSuccess);
        CHECK(Stages.VerifyMs == 0.0 && Stages.TransferMs == 0.0);
    }

    CUDA_CHECK(cudaFree(DeviceMismatches));
    CUDA_CHECK(cudaFree(DeviceIndexes));
    CUDA_CHECK(cudaFree(DeviceTable));
    CUDA_CHECK(cudaFree(DeviceKeys));
    return true;
}

bool
CheckRejections(
    _In_ void *Workspace
    )
{
    PH_ALGEBRAIC_CUDA_BUILD Request;
    uint32_t Keys[64];
    uint64_t Table[256];
    void *DeviceKeys;
    void *DeviceTable;
    uint32_t Index;
    uint32_t Family;

    for (Index = 0; Index < 64; Index++) {
        Keys[Index] = Index * 7 + 1;
    }

    CHECK(PhCudaAlgebraicBuild(nullptr) == PhAlgebraicInvalidArgument);

    memset(&Request, 0, sizeof(Request));
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicInvalidArgument);

    //
    // A buffer smaller than the reported size is rejected.
    //

    Request.Build = MakeRequest(PhAlgebraicFamilyTwoEq64, Keys, 64, 4);
    Request.DevicePointers = 2;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicInvalidArgument);
    Request.DevicePointers = 1;
    Request.LocalityDomainPlusOne = 1;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicInvalidArgument);
    Request.DevicePointers = 0;
    Request.LocalityDomainPlusOne = UINT32_MAX;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicInvalidArgument);
    Request.LocalityDomainPlusOne = 0;
    Request.Build.Flags.Unused = 1;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicInvalidArgument);
    Request.Build.Flags.Unused = 0;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicSuccess);
    CHECK(Request.Build.TableSizeInBytes <= sizeof(Table));
    Request.Build.Table = Table;
    Request.Build.TableSizeInBytes -= 1;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicInvalidArgument);
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicInvalidArgument);

    //
    // At this ratio eight buckets can peel at most sixteen keys.
    //

    Request.Build.TableSizeInBytes = sizeof(Table);
    Request.Build.CellsPerKey = 0.25;
    Request.Build.MaxAttempts = 1;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicNoSolution);
    CHECK(Request.Build.Attempts == 1 && Request.Build.FailedAttempts == 1);

    //
    // Exhaustion with device buffers downloads the keys to distinguish
    // a dense graph from duplicate input. Reuse the same workspace.
    //

    CUDA_CHECK(cudaMalloc(&DeviceKeys, sizeof(Keys)));
    CUDA_CHECK(cudaMalloc(&DeviceTable, sizeof(Table)));
    CUDA_CHECK(cudaMemcpy(DeviceKeys, Keys, sizeof(Keys),
                          cudaMemcpyHostToDevice));
    Request.DevicePointers = 1;
    Request.Workspace = Workspace;
    Request.Build.Keys = DeviceKeys;
    Request.Build.Table = DeviceTable;
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicNoSolution);
    CHECK(Request.Build.Attempts == 1 && Request.Build.FailedAttempts == 1);

    //
    // Duplicate keys exhaust every seed and are reported as such.
    //

    Keys[63] = Keys[0];
    CUDA_CHECK(cudaMemcpy(DeviceKeys, Keys, sizeof(Keys),
                          cudaMemcpyHostToDevice));
    for (Family = PhAlgebraicFamilyRot31;
         Family <= PhAlgebraicFamilyTwoEq64;
         Family++) {
        memset(&Request, 0, sizeof(Request));
        Request.Build = MakeRequest((PH_ALGEBRAIC_FAMILY)Family, Keys, 64, 4);
        Request.Build.Table = Table;
        Request.Build.TableSizeInBytes = sizeof(Table);
        CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicDuplicateKeys);
        CHECK(Request.Build.Attempts == PH_ALGEBRAIC_DEFAULT_MAX_ATTEMPTS);

        Request.DevicePointers = 1;
        Request.Workspace = Workspace;
        Request.Build.Keys = DeviceKeys;
        Request.Build.Table = DeviceTable;
        CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicDuplicateKeys);
        CHECK(Request.Build.Attempts == PH_ALGEBRAIC_DEFAULT_MAX_ATTEMPTS);
    }

    Keys[63] = Keys[62] + 7;
    CUDA_CHECK(cudaMemcpy(DeviceKeys, Keys, sizeof(Keys),
                          cudaMemcpyHostToDevice));
    CHECK(PhCudaAlgebraicBuild(&Request) == PhAlgebraicSuccess);
    CUDA_CHECK(cudaFree(DeviceTable));
    CUDA_CHECK(cudaFree(DeviceKeys));

    //
    // Lookups reject missing buffers and accept an empty batch.
    //

    {
        PH_ROT31_VIEW View;
        PH_TWOEQ64_VIEW Other = {Table, 0, 4, 4, 32, 0};

        memset(&View, 0, sizeof(View));
        CHECK(PhCudaRot31Lookup(View, Keys, 4, 1, Keys, nullptr) ==
              PhAlgebraicInvalidArgument);
        View.Table = Keys;
        CHECK(PhCudaRot31Lookup(View, Keys, 3, 1, Keys, nullptr) ==
              PhAlgebraicInvalidArgument);
        CHECK(PhCudaRot31Lookup(View, Keys, 4, 1, Keys, nullptr) ==
              PhAlgebraicInvalidArgument);
        CHECK(PhCudaTwoEq64Lookup(Other, Keys, 4, 1, Keys, nullptr) ==
              PhAlgebraicInvalidArgument);
        CHECK(PhCudaRot31Lookup(View, Keys, 4, 0, Keys, nullptr) ==
              PhAlgebraicSuccess);
    }

    return true;
}

} // namespace

int
main(
    _In_ int NumberOfArguments,
    _In_reads_(NumberOfArguments) char **Arguments
    )
{
    static const uint64_t Sizes[] = {
        1, 2, 3, 10, 100, 1000, 4000, 31000, 100000, 1000000, 10000000
    };
    uint64_t MaxKeys = 1000000;
    uint64_t MinKeys = 0;
    void *Workspace = nullptr;
    int DeviceCount = 0;
    cudaError_t Status;
    bool ErrorRecovery = false;
    bool Ok = true;
    uint32_t KeySizeInBytes;
    uint32_t Family;
    size_t Position;
    int Index;

    for (Index = 1; Index < NumberOfArguments; Index++) {
        if (NumberOfArguments == 2 &&
            strcmp(Arguments[Index], "--error-recovery") == 0) {
            MinKeys = 10;
            MaxKeys = 10;
            ErrorRecovery = true;
        } else if (strcmp(Arguments[Index], "--large") == 0) {
            MinKeys = 10000000;
            MaxKeys = 10000000;
        } else if (strcmp(Arguments[Index], "--max-keys") == 0 &&
                   Index + 1 < NumberOfArguments) {
            MaxKeys = strtoull(Arguments[++Index], nullptr, 10);
        } else {
            fprintf(stderr,
                    "Usage: %s [--max-keys N | --large | --error-recovery]\n",
                    Arguments[0]);
            return 2;
        }
    }

    Status = cudaGetDeviceCount(&DeviceCount);
    if (Status == cudaErrorNoDevice || Status == cudaErrorInsufficientDriver ||
        (Status == cudaSuccess && DeviceCount == 0)) {
        fprintf(stderr, "No CUDA device.  Skipping.\n");
        return 77;
    }

    if (Status != cudaSuccess) {
        fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(Status));
        return 1;
    }

    if (PhCudaAlgebraicCreateWorkspace(&Workspace) != PhAlgebraicSuccess) {
        return 1;
    }

    if (MinKeys == 0) {
        Ok = CheckRejections(Workspace) && Ok;
        if (MaxKeys >= 100) {
            Ok = RunCase(PhAlgebraicFamilyTwoEq64, 100, 4, 2.0, 8,
                         false, Workspace) && Ok;
        }
    }

    for (Family = PhAlgebraicFamilyRot31;
         Family <= PhAlgebraicFamilyTwoEq64;
         Family++) {
        for (KeySizeInBytes = 4;
             KeySizeInBytes <= 8;
             KeySizeInBytes += 4) {
            for (Position = 0;
                 Position < sizeof(Sizes) / sizeof(Sizes[0]);
                 Position++) {
                uint64_t NumberOfKeys = Sizes[Position];

                if (NumberOfKeys < MinKeys || NumberOfKeys > MaxKeys) {
                    continue;
                }

                Ok = RunCase((PH_ALGEBRAIC_FAMILY)Family,
                             NumberOfKeys,
                             KeySizeInBytes,
                             0.0,
                             0,
                             ErrorRecovery,
                             Workspace) && Ok;
                if (Family == PhAlgebraicFamilyTwoEq64) {
                    Ok = RunCase(
                        PhAlgebraicFamilyTwoEq64,
                        NumberOfKeys,
                        KeySizeInBytes,
                        PH_ALGEBRAIC_TWOEQ64_COMPACT_CELLS_PER_KEY,
                        0,
                        ErrorRecovery,
                        Workspace
                    ) && Ok;
                }
            }
        }
    }

    PhCudaAlgebraicDestroyWorkspace(Workspace);

    if (cudaDeviceSynchronize() != cudaSuccess) {
        Ok = false;
    }

    printf("%s\n", Ok ? "PASSED" : "FAILED");
    return Ok ? 0 : 1;
}

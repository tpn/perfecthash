/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashOnlineJitCudaAot.cu

Abstract:

    Run precompiled lookup against the same device buffers and CPU oracle
    used by the NVRTC runtime tests.

--*/

#include <PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh>

#include <cstdio>
#include <cstdlib>
#include <vector>

//
// The solver build normally targets SM 7.0 or newer. An older device
// may still run NVRTC code and separately targeted lookup kernels.
//

bool
HasAotImage()
{
    cudaFuncAttributes Attributes{};
    auto Kernel = perfecthash::cuda::detail::SelectIo<uint32_t>(false, false);
    auto Result = cudaFuncGetAttributes(&Attributes, Kernel);

    if (Result == cudaErrorNoKernelImageForDevice ||
        Result == cudaErrorInvalidDeviceFunction) {
        (void)cudaGetLastError();
        return false;
    }
    if (Result != cudaSuccess) {
        std::fprintf(stderr, "AOT image query failed: %s\n",
                     cudaGetErrorString(Result));
        std::exit(1);
    }
    return true;
}

void
VerifyAot(
    const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR &Descriptor,
    const void *Table,
    const void *Keys,
    const void *OrderedKeys,
    uint32_t *Out,
    const std::vector<uint32_t> &Expected,
    bool FitsShared,
    const char *Label
    )
{
    namespace Ph = perfecthash::cuda;
    const size_t Count = Expected.size();
    const size_t Bytes = Count * sizeof(uint32_t);
    std::vector<uint32_t> Actual(Count);
    auto Check = [Label](cudaError_t Result, const char *Operation) {
        if (Result != cudaSuccess) {
            std::fprintf(stderr, "[%s] AOT %s: %s\n", Label, Operation,
                         cudaGetErrorString(Result));
            std::exit(1);
        }
    };

    Ph::PLAN Invalid{};
    auto Corrupt = Descriptor;
    Corrupt.HashAbiVersion = 0;
    if (Ph::Prepare(Invalid, Corrupt, Count, false) != cudaErrorInvalidValue) {
        std::fprintf(stderr, "[%s] accepted incompatible hash ABI\n", Label);
        std::exit(1);
    }
    Corrupt = Descriptor;
    Corrupt.TableDataSizeInBytes++;
    if (Ph::Prepare(Invalid, Corrupt, Count, false) != cudaErrorInvalidValue ||
        Ph::Prepare(Invalid, Descriptor, SIZE_MAX, false) != cudaErrorInvalidValue ||
        Ph::Prepare(Invalid, Descriptor, Count, false, false, 0) !=
            cudaErrorInvalidValue ||
        Ph::Launch(Invalid, Table, Keys, Out) != cudaErrorInvalidValue) {
        std::fprintf(stderr, "[%s] accepted invalid launch arguments\n", Label);
        std::exit(1);
    }

    for (bool Smem : {false, true}) {
        for (bool Streaming : {false, true}) {
            Ph::PLAN Plan{};
            auto Result = Ph::Prepare(Plan, Descriptor, Count, Smem,
                                      Streaming, 128);
            if (Smem && !FitsShared) {
                if (Result != cudaErrorInvalidConfiguration) {
                    std::fprintf(stderr, "[%s] unexpected oversized smem result\n", Label);
                    std::exit(1);
                }
                continue;
            }
            Check(Result, "prepare");
            Check(Ph::Prepare(Plan, Plan.Descriptor, Count, Smem, Streaming, 128),
                  "prepare with saved descriptor");
            if (Ph::Prepare(Plan, Corrupt, Count, Smem) != cudaErrorInvalidValue) {
                std::fprintf(stderr, "[%s] accepted corrupt replacement\n", Label);
                std::exit(1);
            }
            // A failed replacement must leave the original plan usable.
            auto Run = [&](bool UnderAllocated) {
                Check(cudaMemset(Out, 0xA5, Bytes), "memset");
                Check(Ph::Launch(Plan, Table, Keys, Out, OrderedKeys), "launch");
                Check(cudaMemcpy(Actual.data(), Out, Bytes,
                                 cudaMemcpyDeviceToHost), "readback");
                for (size_t Index = 0; Index < Count; ++Index) {
                    const auto Want = UnderAllocated ? UINT32_MAX : Expected[Index];
                    if (Actual[Index] != Want) {
                        std::fprintf(stderr,
                                     "[%s] AOT smem=%d streaming=%d guard=%d "
                                     "at %zu: got %u expected %u\n",
                                     Label, Smem, Streaming, UnderAllocated,
                                     Index, Actual[Index], Want);
                        std::exit(1);
                    }
                }
            };
            Run(false);
            if (Smem && !Streaming) {
                Plan.SharedBytes = 0;
                Run(true);
            }
        }
    }
}

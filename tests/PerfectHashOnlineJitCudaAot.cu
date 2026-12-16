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

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace Ph = perfecthash::cuda;

template<class Key>
__global__ void
ProbeSinglePart(
    Ph::device_view<Key, Ph::staging::none, true> View,
    const Key *Keys,
    uint32_t *Out,
    size_t Count,
    size_t Capacity
    )
{
    extern __shared__ uint32_t Storage[];
    const size_t Index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (View.template load_to_smem<Ph::staging::pilots>(Storage, Capacity) &&
        Index < Count) {
        const Ph::device_view<Key, Ph::staging::pilots, true> Staged =
            View.template make_smem_view<Ph::staging::pilots>(Storage);
        const auto Slot = View.find(Keys[Index]);
        if (Slot == Staged.find(Keys[Index])) {
            Out[Index] = Slot;
        }
    }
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
    const size_t Count = Expected.size();
    const size_t Bytes = Count * sizeof(uint32_t);
    const bool AllMembers =
        std::find(Expected.begin(), Expected.end(), UINT32_MAX) == Expected.end();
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
    if (Descriptor.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS) {
        auto Reject = [&](const char *Reason) {
            if (Ph::Prepare(Invalid, Corrupt, Count, false) !=
                cudaErrorInvalidValue) {
                std::fprintf(stderr, "[%s] accepted %s\n", Label, Reason);
                std::exit(1);
            }
            Corrupt = Descriptor;
        };
        for (unsigned Runs = 0; Runs <= 5; ++Runs) {
            if (Runs != Descriptor.RunCount) {
                Corrupt.RunCount = Runs;
                Reject("wrong run count");
            }
        }
        if (Descriptor.RunCount == 2) {
            Corrupt.RunCount = 1;
            Corrupt.RunMask[1] = 0;
            Corrupt.RunShift[1] = 0;
            Reject("run missing from the bitmap extraction schedule");
        }
        for (unsigned I = 0; I < 4; ++I) {
            if (I < Descriptor.RunCount) {
                Corrupt.RunMask[I] &= Corrupt.RunMask[I] - 1;
                Reject("truncated run mask");
                Corrupt.RunShift[I] ^= 1u;
                Reject("wrong run shift");
            } else {
                Corrupt.RunMask[I] = 1u;
                Reject("trailing run mask");
            }
        }
    }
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

    if (OrderedKeys &&
        Descriptor.Flags == PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) {
        const PH_ONLINE_JIT_CUDA_DEVICE_TABLE DeviceTable{
            sizeof(PH_ONLINE_JIT_CUDA_DEVICE_TABLE), 0, Descriptor, Table,
            OrderedKeys, nullptr};
        auto CheckView = [&](auto Value) {
            using Key = decltype(Value);
            using Ref = Ph::static_mphf_ref<Key, Ph::staging::none, true>;
            using View = Ph::device_view<Key, Ph::staging::none, true>;
            Ref Index{};
            View Checked{};
            const bool Single = Descriptor.NumParts == 1;
            if (Ref::make(Index, DeviceTable) != Single ||
                View::make(Checked, DeviceTable) != Single) {
                std::fprintf(stderr, "[%s] wrong single-part validation\n", Label);
                std::exit(1);
            }
            if (Single && FitsShared) {
                const auto Size =
                    Checked.template shared_bytes<Ph::staging::pilots>();
                Check(cudaMemset(Out, 0xA5, Bytes), "clear view results");
                ProbeSinglePart<Key><<<(Count + 127) / 128, 128, Size>>>(
                    Checked, static_cast<const Key *>(Keys), Out, Count, Size);
                Check(cudaGetLastError(), "launch view");
                Check(cudaMemcpy(Actual.data(), Out, Bytes,
                                 cudaMemcpyDeviceToHost), "read view");
                if (Actual != Expected) {
                    std::fprintf(stderr, "[%s] single-part view mismatch\n", Label);
                    std::exit(1);
                }
            }
        };
        if (Descriptor.Info.OriginalKeySizeInBytes == 4) {
            CheckView(uint32_t{});
        } else {
            CheckView(uint64_t{});
        }
    }

    for (bool Smem : {false, true}) {
        for (bool Streaming : {false, true}) {
            Ph::PLAN Plan{};
            // For 513 keys, exercise a single-key tail and a tail spanning
            // more than one block row.
            const int Threads = Streaming ? 96 : 128;
            auto Result = Ph::Prepare(Plan, Descriptor, Count, Smem,
                                      Streaming, Threads);
            if (Smem && !FitsShared) {
                if (Result != cudaErrorInvalidConfiguration) {
                    std::fprintf(stderr, "[%s] unexpected oversized smem result\n", Label);
                    std::exit(1);
                }
                continue;
            }
            Check(Result, "prepare");
            Check(Ph::Prepare(Plan, Plan.Descriptor, Count, Smem, Streaming,
                              Threads),
                  "prepare with saved descriptor");
            if (Ph::Prepare(Plan, Corrupt, Count, Smem) != cudaErrorInvalidValue) {
                std::fprintf(stderr, "[%s] accepted corrupt replacement\n", Label);
                std::exit(1);
            }
            if (Descriptor.Flags == PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT &&
                Ph::Launch(Plan, static_cast<const uint8_t *>(Table) + 1,
                           Keys, Out, OrderedKeys) != cudaErrorInvalidValue) {
                std::fprintf(stderr, "[%s] accepted misaligned pilot image\n",
                             Label);
                std::exit(1);
            }
            // A failed replacement must leave the original plan usable.
            auto Run = [&](const void *Ordered, bool UnderAllocated) {
                Check(cudaMemset(Out, 0xA5, Bytes), "memset");
                Check(Ph::Launch(Plan, Table, Keys, Out, Ordered), "launch");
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
            // The same plan must handle both indexing and membership checks.
            if (OrderedKeys && AllMembers) {
                Run(nullptr, false);
            }
            Run(OrderedKeys, false);
            if (Smem && !Streaming) {
                Plan.SharedBytes = 0;
                Run(OrderedKeys, true);
            }
        }
    }
}

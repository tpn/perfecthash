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

template<class Key, class Element, unsigned Mode, unsigned Hash, bool FastRange>
__global__ void
ProbeLegacyHelpers(
    const Ph::DESCRIPTOR D,
    const Ph::fast_range_device_view<Key, Element, Hash> View,
    const Element *Assigned,
    const Key *Keys,
    const Key *OrderedKeys,
    uint32_t *Out,
    size_t Count
    )
{
    const size_t Index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (Index >= Count) {
        return;
    }
    const Key Input = Keys[Index];
    const uint32_t Projected = Ph::detail::Downsize<Mode>(D, Input);
    const uint2 Pair = Ph::detail::Vertices<Hash, FastRange>(D, Projected);
    const uint32_t Slot =
        (uint32_t(Assigned[Pair.x]) + uint32_t(Assigned[Pair.y])) &
        D.Info.IndexMask;
    if constexpr (FastRange) {
        if (View.lookup(Input) != Slot) {
            // Leave the sentinel in place so readback catches a mismatch,
            // including for nonmembers which would otherwise compare equal.
            return;
        }
    }
    if (OrderedKeys &&
        (Slot >= D.Info.NumberOfKeys || OrderedKeys[Slot] != Input)) {
        Out[Index] = UINT32_MAX;
        return;
    }
    Out[Index] = Slot;
}

template<class Key, class Element, unsigned Mode, bool FastRange>
void
LaunchLegacyHelpers(
    const Ph::DESCRIPTOR &D,
    const void *Table,
    const void *Keys,
    const void *OrderedKeys,
    uint32_t *Out,
    size_t Count
    )
{
    const auto *Assigned = static_cast<const Element *>(Table);
    const auto *Input = static_cast<const Key *>(Keys);
    const auto *Ordered = static_cast<const Key *>(OrderedKeys);
    const unsigned Blocks = unsigned((Count + 127) / 128);
    auto Launch = [&](auto HashTag) {
        constexpr auto Hash = decltype(HashTag)::value;
        using Ref = Ph::fast_range_device_view<Key, Element, Hash>;
        Ref View{};
        if constexpr (FastRange) {
            auto Invalid = D;
            ++Invalid.SecondOffset;
            if (Ref::make(View, Invalid, Table) || !Ref::make(View, D, Table)) {
                std::fprintf(stderr, "Invalid FastRange view validation\n");
                std::exit(1);
            }
        }
        ProbeLegacyHelpers<Key, Element, Mode, Hash, FastRange>
            <<<Blocks, 128>>>(D, View, Assigned, Input, Ordered, Out, Count);
    };
#define PH_LAUNCH_LEGACY(Name)                                              \
    case PhOnlineJitHash##Name:                                             \
        Launch(std::integral_constant<unsigned, PhOnlineJitHash##Name>{});  \
        return

    switch (D.Info.HashFunctionId) {
        PH_LAUNCH_LEGACY(MultiplyShiftR);
        PH_LAUNCH_LEGACY(MultiplyShiftRX);
        PH_LAUNCH_LEGACY(Mulshrolate2RX);
        PH_LAUNCH_LEGACY(Mulshrolate4RX);
        PH_LAUNCH_LEGACY(XorShiftMultiplyRX);
        PH_LAUNCH_LEGACY(MultiplyXorShiftMultiplyRX);
    }
#undef PH_LAUNCH_LEGACY
}

//
// Check PreparePlan's direct index policy independently of the test GPU.
//
namespace {

using Ph::detail::UseVectorPilot64Index;
constexpr int MiB = 1 << 20;

static_assert(!UseVectorPilot64Index(7, 0, 6 * MiB, 6 * MiB));
static_assert(UseVectorPilot64Index(7, 0, 6 * MiB, 6 * MiB + 1));
static_assert(!UseVectorPilot64Index(8, 0, 2 * MiB, MiB));
static_assert(!UseVectorPilot64Index(8, 6, 0, MiB));
static_assert(!UseVectorPilot64Index(8, 6, -1, MiB));
static_assert(!UseVectorPilot64Index(8, 6, 2 * MiB, MiB / 4 - 1));
static_assert(UseVectorPilot64Index(8, 6, 2 * MiB, MiB / 4));
static_assert(UseVectorPilot64Index(8, 6, MiB, MiB / 2));
static_assert(!UseVectorPilot64Index(8, 6, MiB, MiB / 2 + 1));
static_assert(UseVectorPilot64Index(8, 6, 2 * MiB, MiB));
static_assert(!UseVectorPilot64Index(8, 6, 2 * MiB, MiB + 1));
static_assert(!UseVectorPilot64Index(8, 6, 2 * MiB, 2 * MiB));
static_assert(!UseVectorPilot64Index(8, 6, 2 * MiB, 2 * MiB + 1));
static_assert(!UseVectorPilot64Index(8, 6, 2 * MiB + 1, MiB));
static_assert(!UseVectorPilot64Index(8, 6, 6 * MiB, MiB));
static_assert(!UseVectorPilot64Index(8, 7, 2 * MiB, MiB));
static_assert(!UseVectorPilot64Index(9, 0, 50 * MiB, MiB));
static_assert(!UseVectorPilot64Index(10, 0, 0, MiB));
static_assert(!UseVectorPilot64Index(10, 3, 0, MiB));
static_assert(!UseVectorPilot64Index(10, 6, 0, MiB));
static_assert(UseVectorPilot64Index(10, 7, 0, MiB));
static_assert(UseVectorPilot64Index(10, 8, 0, 80 * MiB));
static_assert(!UseVectorPilot64Index(11, 0, 0, MiB));
static_assert(UseVectorPilot64Index(12, 0, 0, MiB));

} // namespace

//
// Use the CPU permutation in slot order as an independent index oracle.
// Repeat it to exercise grid strides even with small, highly resident tables.
//

template<class Key, class Checker>
static void
VerifyBatches(
    const Ph::DESCRIPTOR &Descriptor,
    const void *Table,
    const Key *Ordered,
    bool FitsShared,
    const char *Label,
    Checker Check
    )
{
    constexpr size_t Large = 1048579;
    constexpr uint32_t Guard = 0xA5A5A5A5u;
    const size_t Members = Descriptor.Info.NumberOfKeys;
    const size_t Bytes = Descriptor.TableDataSizeInBytes;
    std::vector<Key> Column(Members);
    std::vector<Key> Input(Large);
    std::vector<uint32_t> Output(Large + 8);
    Key *Keys = nullptr;
    uint32_t *Indexes = nullptr;
    uint8_t *Shifted = nullptr;
    Key Miss;
    int Device, Sms, CacheBytes, Major, Minor;
    size_t Index, Offset;
    bool Membership = false;

    auto ExpectVectorIndex = [&](size_t TableBytes) {
        if (Major == 8 && Minor == 6 && CacheBytes > 0 &&
            CacheBytes <= 2 * MiB) {
            return TableBytes >= MiB / 4 &&
                   TableBytes <= size_t(CacheBytes / 2);
        }
        return Major >= 12 || (Major == 10 && Minor >= 7) ||
               (Major == 7 && TableBytes > size_t(CacheBytes));
    };

    auto Run = [&](size_t Count, bool Smem, bool Streaming, int Threads,
                   size_t KeyOffset, size_t OutOffset, const void *Data) {
        Ph::PLAN Plan{};
        const size_t Start = 4 + OutOffset;
        const size_t Size = (Start + Count + 1) * sizeof(uint32_t);
        const bool DirectPilot64 = !Smem && sizeof(Key) == 8 &&
            Descriptor.NumParts > 1;
        const bool VectorIndex = !Streaming &&
            (!DirectPilot64 || ExpectVectorIndex(Bytes));
        const bool VectorCheck = !Streaming && !DirectPilot64;
        size_t Position;

        auto Active = [&](int Width) {
            int Common = INT_MAX;
            for (const void *Kernel : {
                     Plan.Kernel, Plan.MembershipKernel,
                     Plan.VectorKernel, Plan.VectorMembershipKernel}) {
                cudaFuncAttributes Attributes;
                int Resident;
                if (!Kernel) {
                    continue;
                }
                Check(cudaFuncGetAttributes(&Attributes, Kernel),
                      "batch attributes");
                if (Width > Attributes.maxThreadsPerBlock) {
                    return 0;
                }
                Check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                          &Resident, Kernel, Width, Plan.SharedBytes),
                      "batch occupancy");
                Common = (std::min)(Common, Resident);
            }
            return Common;
        };

        //
        // Check wide requests against the same kernels prepared at the
        // default width. Only an independently verified resource limit
        // can prevent a launch from exercising the buffers below.
        //
        if (Threads > 256) {
            Check(Ph::Prepare(Plan, Descriptor, Count, Smem, Streaming, 256),
                  "prepare reference width");
            if (!Active(Threads)) {
                if (Ph::Prepare(Plan, Descriptor, Count, Smem, Streaming,
                                Threads) != cudaErrorInvalidConfiguration ||
                    Plan.Threads != 256) {
                    std::fprintf(stderr, "[%s] bad width rejection\n", Label);
                    std::exit(1);
                }
                return;
            }
        }
        Check(Threads ? Ph::Prepare(Plan, Descriptor, Count, Smem, Streaming,
                                    Threads) :
                        Ph::Prepare(Plan, Descriptor, Count, Smem, Streaming),
              "prepare batch");
        if (!Plan.Kernel || !Plan.MembershipKernel ||
            bool(Plan.VectorKernel) != VectorIndex ||
            bool(Plan.VectorMembershipKernel) != VectorCheck) {
            std::fprintf(stderr, "[%s] wrong batch kernels\n", Label);
            std::exit(1);
        }
        if ((Threads && Plan.Threads != Threads) ||
            (!Threads && (!Smem || Streaming || Count <= 67) &&
             Plan.Threads != 256)) {
            std::fprintf(stderr, "[%s] wrong block width\n", Label);
            std::exit(1);
        }
        if (Smem && (Count == 1027 || (Streaming && Count == 1028)) &&
            Plan.Blocks != 1) {
            std::fprintf(stderr, "[%s] extra block for scalar tail\n", Label);
            std::exit(1);
        }
        if (Smem && Streaming && Count == 1281 && Sms > 1 &&
            Plan.Blocks != 2) {
            std::fprintf(stderr, "[%s] missing block for second row\n", Label);
            std::exit(1);
        }
        if (Smem) {
            const size_t Tile = size_t(Plan.Threads) * 4;
            const size_t Groups = Count / 4;
            const size_t Blocks = size_t(Plan.Blocks);

            if (Blocks > size_t(Sms) && Count / Tile < 2 * Blocks) {
                std::fprintf(stderr, "[%s] staged without reuse\n", Label);
                std::exit(1);
            }
            if (Count >= 339968) {
                const int Resident = Active(Plan.Threads);
                const size_t Limit = size_t(Sms) * Resident;
                const size_t Copies = Count * sizeof(Key) / Plan.SharedBytes;
                const size_t Reuse = Streaming ? size_t(Sms) :
                    (std::max)(size_t(Sms), (std::min)(Count / Tile / 2, Copies));
                const size_t Tiles = Streaming ? Count / Tile :
                                     1 + (Groups - 1) / Plan.Threads;
                int BestWidth = Threads ? Threads : 256;

                if (!Threads && !Streaming) {
                    int Best = 256 * Active(256);
                    for (int Width : {512, 1024}) {
                        const size_t Narrow = size_t(Width / 2);
                        const int Score = Width * Active(Width);
                        if ((Groups - 1) / Narrow >= size_t(Sms) &&
                            Score >= Best) {
                            BestWidth = Width;
                            Best = Score;
                        }
                    }
                }
                if (!Resident || Blocks != (std::min)({Tiles, Limit, Reuse}) ||
                    Plan.Threads != BestWidth) {
                    std::fprintf(stderr, "[%s] wrong staged grid %d x %d\n",
                                 Label, Plan.Blocks, Plan.Threads);
                    std::exit(1);
                }
            }
        }
        //
        // Force the aligned launch to use the vector entry point.
        // Shifted slices must require the missing striped entry point.
        //
        if (Threads == 256 && Count == 4099 &&
            (Membership ? Plan.VectorMembershipKernel : Plan.VectorKernel)) {
            auto VectorOnly = Plan;
            VectorOnly.Kernel = VectorOnly.MembershipKernel = nullptr;
            if (KeyOffset || OutOffset) {
                if (Ph::Launch(VectorOnly, Data, Keys + KeyOffset,
                               Indexes + Start, Membership ? Ordered : nullptr)
                    != cudaErrorInvalidValue) {
                    std::fprintf(stderr, "[%s] vectorized shifted slice\n",
                                 Label);
                    std::exit(1);
                }
            } else {
                Plan = VectorOnly;
            }
        }
        Check(cudaMemset(Indexes, 0xA5, Size), "clear batch");
        Check(Ph::Launch(Plan, Data, Keys + KeyOffset, Indexes + Start,
                         Membership ? Ordered : nullptr),
              "launch batch");
        Check(cudaMemcpy(Output.data(), Indexes, Size, cudaMemcpyDeviceToHost),
              "read batch");
        for (Position = 0; Position < Start + Count + 1; ++Position) {
            uint32_t Want = Guard;
            if (Position >= Start && Position < Start + Count) {
                const size_t Probe = Position - Start + KeyOffset;
                Want = Membership && (Probe & 1) ? UINT32_MAX :
                       uint32_t(Probe % Members);
            }
            if (Output[Position] != Want) {
                std::fprintf(stderr,
                             "[%s] batch n=%zu smem=%d stream=%d checked=%d "
                             "threads=%d offsets=%zu/%zu at %zu: %u != %u\n",
                             Label, Count, Smem, Streaming, Membership,
                             Plan.Threads, KeyOffset, OutOffset, Position,
                             Output[Position], Want);
                std::exit(1);
            }
        }
    };

    Check(cudaGetDevice(&Device), "get device");
    Check(cudaDeviceGetAttribute(&Sms, cudaDevAttrMultiProcessorCount, Device),
          "get SM count");
    Check(cudaDeviceGetAttribute(&CacheBytes, cudaDevAttrL2CacheSize, Device),
          "get L2 size");
    Check(cudaDeviceGetAttribute(&Major, cudaDevAttrComputeCapabilityMajor,
                                 Device), "get compute capability");
    Check(cudaDeviceGetAttribute(&Minor, cudaDevAttrComputeCapabilityMinor,
                                 Device), "get compute capability minor");
    //
    // Prepare two equal parts around 256 KiB, half L2 and full L2.
    // No table storage is needed until launch.
    //
    if (sizeof(Key) == 8 && Descriptor.NumParts > 1 && CacheBytes >= 4) {
        const uint32_t MinPart = 128u << 10;
        const uint32_t Half = uint32_t(CacheBytes) / 2;
        auto Pilot = Descriptor;
        Pilot.NumParts = 2;
        Pilot.SlotsPerPart = 64;
        Pilot.Info.NumberOfKeys = 128;
        Pilot.RemapCount = 0;
        for (uint32_t PartSize : {MinPart - 1, MinPart, Half / 2,
                                  Half / 2 + 1, Half, Half + 1}) {
            Ph::PLAN Plan{};

            Pilot.Info.HashMask = PartSize;
            Pilot.Info.NumberOfTableElements = 2ull * Pilot.Info.HashMask;
            Pilot.TableDataSizeInBytes = Pilot.Info.NumberOfTableElements;
            Check(Ph::Prepare(Plan, Pilot, Large, false), "prepare L2 pilot");
            if (!Plan.Kernel || !Plan.MembershipKernel ||
                bool(Plan.VectorKernel) !=
                    ExpectVectorIndex(Pilot.TableDataSizeInBytes) ||
                Plan.VectorMembershipKernel) {
                std::fprintf(stderr, "[%s] wrong L2 dispatch\n", Label);
                std::exit(1);
            }
        }
    }
    if (FitsShared && sizeof(Key) == 8 && Descriptor.NumParts == 1 &&
        Descriptor.Flags == PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) {
        Ph::PLAN Normal{}, Stream{};

        Check(Ph::Prepare(Normal, Descriptor, Large, true, false),
              "prepare staged pilot");
        Check(Ph::Prepare(Stream, Descriptor, Large, true, true),
              "prepare streaming pilot");
        if (Stream.Kernel == Normal.Kernel ||
            Stream.MembershipKernel != Normal.MembershipKernel) {
            std::fprintf(stderr, "[%s] wrong streaming pilot kernel\n", Label);
            std::exit(1);
        }
    }
    Check(cudaMemcpy(Column.data(), Ordered, Members * sizeof(Key),
                     cudaMemcpyDeviceToHost), "read ordered keys");
    Miss = Column[0] ^ (Key{1} << (8 * sizeof(Key) - 1));
    while (std::find(Column.begin(), Column.end(), Miss) != Column.end()) {
        ++Miss;
    }
    Check(cudaMalloc(&Keys, Large * sizeof(Key)), "alloc batch keys");
    Check(cudaMalloc(&Indexes, Output.size() * sizeof(uint32_t)),
          "alloc batch indexes");
    Check(cudaMalloc(&Shifted, Bytes + 4), "alloc shifted table");
    Check(cudaMemcpy(Shifted + 4, Table, Bytes, cudaMemcpyDeviceToDevice),
          "shift table");
    for (bool Checked : {false, true}) {
        Membership = Checked;
        for (Index = 0; Index < Large; ++Index) {
            Input[Index] = Checked && (Index & 1) ? Miss :
                           Column[Index % Members];
        }
        Check(cudaMemcpy(Keys, Input.data(), Large * sizeof(Key),
                         cudaMemcpyHostToDevice), "upload batch keys");
        //
        // Independently shift each array by every naturally aligned
        // offset within a vector. A full tile and a tail must fit even
        // at the widest explicit launch.
        //
        for (bool Smem : {false, true}) {
            if (Smem && !FitsShared) {
                continue;
            }
            for (int Threads : {96, 128, 256, 512, 1024}) {
                Run(Threads == 128 ? Large : 4099, Smem, false, Threads,
                    0, 0, Table);
                for (Offset = 1; Offset < 16 / sizeof(Key); ++Offset) {
                    Run(4099, Smem, false, Threads, Offset, 0, Table);
                }
                for (Offset = 1; Offset < 4; ++Offset) {
                    Run(4099, Smem, false, Threads, 0, Offset, Table);
                }
            }
            Run(1028, Smem, true, 0, 0, 0, Table);
            Run(1281, Smem, true, 0, 0, 0, Table);
            Run(1028, Smem, false, 256, 0, 1, Table);
        }
        Run(Large, FitsShared, false, 0, 0, 0, Table);
        Run(Large, FitsShared, true, 0, 0, 0, Table);
        if (FitsShared && sizeof(Key) == 8) {
            for (size_t Count : {339968u, 344064u}) {
                Run(Count, true, false, 0, 0, 0, Table);
                Run(Count, true, false, 256, 0, 0, Table);
                Run(Count, true, true, 512, 0, 0, Table);
            }
        }
        for (bool Streaming : {false, true}) {
            for (Index = 1; Index <= 67; ++Index) {
                Run(Index, FitsShared, Streaming, 0, 0, 0, Table);
            }
            Run(7, FitsShared, Streaming, 1, 0, 0, Table);
            Run(513, false, Streaming, 0, 0, 0, Table);
            Run(1027, FitsShared, Streaming, 256, 0, 0, Table);
            Run(4097, FitsShared, Streaming, 0, 0, 0, Shifted + 4);
        }
        for (Offset = 1; Offset < 16 / sizeof(Key); ++Offset) {
            Run(4097, FitsShared, true, 96, Offset, 0, Table);
        }
        for (Offset = 1; Offset < 4; ++Offset) {
            Run(4097, FitsShared, true, 128, 0, Offset, Table);
        }
    }
    Check(cudaFree(Shifted), "free shifted table");
    Check(cudaFree(Indexes), "free batch indexes");
    Check(cudaFree(Keys), "free batch keys");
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
        std::find(Expected.begin(), Expected.end(), UINT32_MAX) ==
        Expected.end();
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
    auto Reject = [&](const char *Reason) {
        if (Ph::Prepare(Invalid, Corrupt, Count, false) !=
            cudaErrorInvalidValue) {
            std::fprintf(stderr, "[%s] accepted %s\n", Label, Reason);
            std::exit(1);
        }
        Corrupt = Descriptor;
    };
    if (Descriptor.Flags & PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE) {
        const auto Total = uint32_t(Descriptor.Info.NumberOfTableElements);
        Corrupt.Flags &= ~PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE;
        Reject("FastRange without bipartite flag");
        ++Corrupt.SecondOffset;
        Reject("FastRange bank sum does not match table");
        Corrupt.SecondOffset = 15;
        Corrupt.Info.HashMask = Total - 15;
        Reject("FastRange Bank 1 below minimum");
        Corrupt.SecondOffset = Total - 15;
        Corrupt.Info.HashMask = 15;
        Reject("FastRange Bank 2 below minimum");
        Corrupt.SecondOffset = UINT32_MAX;
        Corrupt.Info.HashMask = Total + 1;
        Reject("FastRange bank sum wrapping at 32 bits");
    } else if (Descriptor.Flags & PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE) {
        --Corrupt.SecondOffset;
        ++Corrupt.Info.HashMask;
        Reject("unequal power-of-two banks");
    }
    if (Descriptor.Flags != PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT &&
        Descriptor.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE) {
        Corrupt.DownsizeMode = PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS;
        Reject("downsized mode on 32-bit CHM table");
        Corrupt.Info.DownsizeBitmap = 1;
        Reject("downsize bitmap on 32-bit CHM table");
        Corrupt.RunCount = 1;
        Reject("run count on 32-bit CHM table");
        Corrupt.RunMask[0] = 1;
        Reject("run mask on 32-bit CHM table");
        Corrupt.RunShift[0] = 1;
        Reject("run shift on 32-bit CHM table");
        Corrupt.MoveMask[0] = 1;
        Reject("move mask on 32-bit CHM table");
    }
    if (Descriptor.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS) {
        Corrupt.DownsizeMode = PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX;
        Reject("runs descriptor switched to prefix mode");
        Corrupt.MoveMask[0] = 1;
        Reject("move mask on runs descriptor");
        Corrupt.Info.DownsizeBitmap = 0x1FFFFFFFFULL;
        Corrupt.RunCount = 1;
        for (unsigned I = 0; I < 4; ++I) {
            Corrupt.RunShift[I] = 0;
            Corrupt.RunMask[I] = I == 0 ? UINT32_MAX : 0;
        }
        Reject("runs descriptor exceeding 32 extracted bits");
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
                Corrupt.RunShift[I] = 1u;
                Reject("trailing run shift");
            }
        }
    }
    if (Descriptor.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX) {
        Corrupt.DownsizeMode = PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS;
        Reject("prefix descriptor switched to runs mode");
        Corrupt.RunCount = 4;
        Reject("prefix descriptor with four runs");
        Corrupt.RunCount = Descriptor.RunCount + 1;
        Reject("wrong prefix run count");
        Corrupt.RunMask[0] = 1;
        Reject("run mask on prefix descriptor");
        Corrupt.RunShift[0] = 1;
        Reject("run shift on prefix descriptor");
        for (unsigned Stage = 0; Stage < 6; ++Stage) {
            Corrupt.MoveMask[Stage] ^= 1ULL;
            Reject("corrupted prefix move mask");
        }
        uint64_t WideMask = 0x5555555555555557ULL;
        Corrupt.Info.DownsizeBitmap = WideMask;
        Corrupt.RunCount = 31;
        uint64_t Holes = (~WideMask) << 1;
        for (unsigned Stage = 0; Stage < 6; ++Stage) {
            uint64_t Prefix = Holes;
            for (unsigned Step = 1; Step < 64; Step *= 2) {
                Prefix ^= Prefix << Step;
            }
            const uint64_t Move = Prefix & WideMask;
            Corrupt.MoveMask[Stage] = Move;
            WideMask = (WideMask ^ Move) | (Move >> (1u << Stage));
            Holes &= ~Prefix;
        }
        Reject("prefix descriptor exceeding 32 extracted bits");
    }
    Corrupt.HashAbiVersion = 0;
    if (Ph::Prepare(Invalid, Corrupt, Count, false) != cudaErrorInvalidValue) {
        std::fprintf(stderr, "[%s] accepted incompatible hash ABI\n", Label);
        std::exit(1);
    }
    Corrupt = Descriptor;
    Corrupt.TableDataSizeInBytes++;
    if (Ph::Prepare(Invalid, Corrupt, Count, false) != cudaErrorInvalidValue ||
        Ph::Prepare(Invalid, Descriptor, 0, true) != cudaErrorInvalidValue ||
        Ph::Prepare(Invalid, Descriptor, Count, true, false, -1) !=
            cudaErrorInvalidValue ||
        Ph::Prepare(Invalid, Descriptor, Count, true, false, 1025) !=
            cudaErrorInvalidValue ||
        Ph::Prepare(Invalid, Descriptor, SIZE_MAX, false) !=
            cudaErrorInvalidValue ||
        Ph::Prepare(Invalid, Descriptor, Count, false, false, 0) !=
            cudaErrorInvalidValue ||
        Ph::Launch(Invalid, Table, Keys, Out) != cudaErrorInvalidValue) {
        std::fprintf(stderr, "[%s] accepted invalid launch arguments\n", Label);
        std::exit(1);
    }

    if (Descriptor.Flags != PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT &&
        (OrderedKeys || AllMembers)) {
        const bool Fast =
            (Descriptor.Flags & PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE) != 0;
        const bool Wide = Descriptor.Info.AssignedElementSizeInBytes == 4;
        Check(cudaMemset(Out, 0xA5, Bytes), "clear legacy helper results");
        auto DispatchLegacy = [&](auto KeyTag, auto ElemTag) {
            using Key = decltype(KeyTag);
            using Elem = decltype(ElemTag);
            if constexpr (sizeof(Key) == 4) {
                if (Fast) {
                    LaunchLegacyHelpers<Key, Elem,
                                        PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE, true>(
                        Descriptor, Table, Keys, OrderedKeys, Out, Count);
                } else {
                    LaunchLegacyHelpers<Key, Elem,
                                        PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE,
                                        false>(
                        Descriptor, Table, Keys, OrderedKeys, Out, Count);
                }
            } else if (Descriptor.DownsizeMode ==
                       PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS) {
                if (Fast) {
                    LaunchLegacyHelpers<Key, Elem,
                                        PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS, true>(
                        Descriptor, Table, Keys, OrderedKeys, Out, Count);
                } else {
                    LaunchLegacyHelpers<Key, Elem,
                                        PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS,
                                        false>(
                        Descriptor, Table, Keys, OrderedKeys, Out, Count);
                }
            } else {
                if (Fast) {
                    LaunchLegacyHelpers<Key, Elem,
                                        PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX,
                                        true>(
                        Descriptor, Table, Keys, OrderedKeys, Out, Count);
                } else {
                    LaunchLegacyHelpers<Key, Elem,
                                        PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX,
                                        false>(
                        Descriptor, Table, Keys, OrderedKeys, Out, Count);
                }
            }
        };
        if (Descriptor.Info.OriginalKeySizeInBytes == 4) {
            if (Wide) {
                DispatchLegacy(uint32_t{}, uint32_t{});
            } else {
                DispatchLegacy(uint32_t{}, uint16_t{});
            }
        } else if (Wide) {
            DispatchLegacy(uint64_t{}, uint32_t{});
        } else {
            DispatchLegacy(uint64_t{}, uint16_t{});
        }
        Check(cudaGetLastError(), "launch legacy helpers");
        Check(cudaMemcpy(Actual.data(), Out, Bytes, cudaMemcpyDeviceToHost),
              "read legacy helpers");
        if (Actual != Expected) {
            std::fprintf(stderr, "[%s] legacy helper mismatch\n", Label);
            std::exit(1);
        }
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
                std::fprintf(stderr, "[%s] wrong single-part validation\n",
                             Label);
                std::exit(1);
            }
            if (Single && FitsShared) {
                const auto Size =
                    Checked.template shared_bytes<Ph::staging::pilots>();
                int Device = 0;
                int DefaultShared = 0;
                int OptInShared = 0;
                Check(cudaGetDevice(&Device), "get device");
                Check(cudaDeviceGetAttribute(
                          &DefaultShared, cudaDevAttrMaxSharedMemoryPerBlock,
                          Device),
                      "query default shared memory");
                Check(cudaDeviceGetAttribute(
                          &OptInShared,
                          cudaDevAttrMaxSharedMemoryPerBlockOptin, Device),
                      "query opt-in shared memory");
                if (Size > size_t(DefaultShared) &&
                    Size <= size_t(OptInShared)) {
                    Check(cudaFuncSetAttribute(
                              ProbeSinglePart<Key>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              OptInShared),
                          "opt in view shared memory");
                }
                Check(cudaMemset(Out, 0xA5, Bytes), "clear view results");
                ProbeSinglePart<Key><<<(Count + 127) / 128, 128, Size>>>(
                    Checked, static_cast<const Key *>(Keys), Out, Count, Size);
                Check(cudaGetLastError(), "launch view");
                Check(cudaMemcpy(Actual.data(), Out, Bytes,
                                 cudaMemcpyDeviceToHost), "read view");
                if (Actual != Expected) {
                    std::fprintf(stderr, "[%s] single-part view mismatch\n",
                                 Label);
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

    //
    // Repeat the batch matrix for one hash across the native, Runs0..4,
    // Prefix and pilot fixtures. Include every multi-part pilot.
    //

    if (OrderedKeys && AllMembers &&
        (Descriptor.Info.HashFunctionId == PhOnlineJitHashMulshrolate4RX ||
         Descriptor.NumParts > 1)) {
        if (Descriptor.Info.OriginalKeySizeInBytes == 4) {
            VerifyBatches(Descriptor, Table,
                          static_cast<const uint32_t *>(OrderedKeys),
                          FitsShared, Label, Check);
        } else {
            VerifyBatches(Descriptor, Table,
                          static_cast<const uint64_t *>(OrderedKeys),
                          FitsShared, Label, Check);
        }
    }

    if (OrderedKeys && AllMembers &&
        Descriptor.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS &&
        Descriptor.RunCount == 0) {
        constexpr size_t BatchCount = 1029;
        std::vector<uint64_t> Mixed(BatchCount);
        std::vector<uint32_t> Want(BatchCount);
        std::vector<uint32_t> Got(BatchCount);
        for (size_t Index = 0; Index < BatchCount; ++Index) {
            if (Index % 2 == 0) {
                Mixed[Index] = 0;
                Want[Index] = Expected[0];
            } else {
                Mixed[Index] = (Index % 4 == 1)
                                   ? uint64_t(Index)
                                   : (uint64_t(Index) << 32);
                Want[Index] = UINT32_MAX;
            }
        }
        uint64_t *DeviceMixed = nullptr;
        uint32_t *DeviceOut = nullptr;
        Check(cudaMalloc(&DeviceMixed, BatchCount * sizeof(uint64_t)),
              "alloc zero-run mixed probes");
        Check(cudaMalloc(&DeviceOut, BatchCount * sizeof(uint32_t)),
              "alloc zero-run mixed outputs");
        Check(cudaMemcpy(DeviceMixed, Mixed.data(),
                         BatchCount * sizeof(uint64_t), cudaMemcpyHostToDevice),
              "upload zero-run mixed probes");
        for (bool Smem : {false, true}) {
            if (Smem && !FitsShared) {
                continue;
            }
            Ph::PLAN BatchPlan{};
            Check(Ph::Prepare(BatchPlan, Descriptor, BatchCount, Smem, false,
                              128),
                  "prepare zero-run mixed batch");
            Check(cudaMemset(DeviceOut, 0xA5, BatchCount * sizeof(uint32_t)),
                  "clear zero-run mixed outputs");
            Check(Ph::Launch(BatchPlan, Table, DeviceMixed, DeviceOut,
                             OrderedKeys),
                  "launch zero-run mixed batch");
            Check(cudaMemcpy(Got.data(), DeviceOut,
                             BatchCount * sizeof(uint32_t),
                             cudaMemcpyDeviceToHost),
                  "read zero-run mixed outputs");
            if (Got != Want) {
                std::fprintf(stderr, "[%s] zero-run mixed batch mismatch\n",
                             Label);
                std::exit(1);
            }
        }
        Check(cudaFree(DeviceOut), "free zero-run mixed outputs");
        Check(cudaFree(DeviceMixed), "free zero-run mixed probes");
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

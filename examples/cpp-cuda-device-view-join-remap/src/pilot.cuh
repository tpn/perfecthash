/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    pilot.cuh

Abstract:

    Construct directly from device keys and probe a borrowed CompactPilot
    mapping inside the kernel that produces final rows or joined values.

--*/

#pragma once

#include "benchmark.cuh"
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>

namespace join {

namespace ph = perfecthash::cuda;
using Index = ph::static_mphf_ref<Key>;
using Entry = ulonglong2;
using Stage = ph::staging;
enum class Layout { Packed, Tagged, Split, RowsOnly };
static_assert(sizeof(Entry) == 16 && alignof(Entry) == 16);

inline void CheckPilot(int32_t Status)
{
    if (Status != 0) {
        throw std::runtime_error("Device table status " + std::to_string(Status));
    }
}

struct Table {
    cudaStream_t Stream;
    PH_ONLINE_JIT_CUDA_TABLE *Handle = nullptr;
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE View{};

    explicit Table(cudaStream_t S) : Stream(S) {}
    Table(const Table &) = delete;

    void Build(Columns D, Layout Format, uint64_t Seed, Row *HostControl)
    {
        PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
        Options.SizeOfStruct = sizeof(Options);
        Options.BaseSeed = Seed;
        Options.Stream = Stream;
        Options.HostControl = HostControl;
        // The default resource uses the same stream-ordered pool as cuco.
        if (Format == Layout::Split) {
            Options.Flags = PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS |
                            PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID;
        } else if (Format == Layout::RowsOnly) {
            Options.Flags = PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID;
        }
        CheckPilot(PhOnlineJitCreateTableFromDeviceKeys64Ex(
            D.Build, D.Count, &Options, &Handle));
        View.SizeOfStruct = sizeof(View);
        CheckPilot(PhOnlineJitGetCudaDeviceTable(Handle, &View));
    }

    void Release()
    {
        const auto Status = PhOnlineJitReleaseCudaTable(Handle, Stream);
        if (!Status || Status == PH_ONLINE_JIT_CUDA_E_RELEASE) {
            Handle = nullptr;
        }
        CheckPilot(Status);
    }

    ~Table()
    {
        if (Handle) {
            PhOnlineJitReleaseCudaTable(Handle, Stream);
        }
    }
};

// A small side column can rule out many random entry reads on misses.
// A matching tag still requires comparison with the full original key.
__device__ inline uint16_t Tag(Key Input)
{
    const Key Hash = (Input ^ (Input >> 32)) * 0x9e3779b97f4a7c15ULL;
    return uint16_t(Hash >> 48);
}

// Only build keys may use unchecked lookup. The successful constructor
// guarantees one unique, in-range destination for each of these rows.
template<class Value, Layout Format>
__global__ void Pack(Index Slots, Columns D, Entry *Entries, uint16_t *Tags)
{
    const Row Id = blockIdx.x * blockDim.x + threadIdx.x;
    if (Id < D.Count) {
        const Key Input = D.Build[Id];
        const Row Slot = Slots.lookup(Input);
        Entries[Slot] = {Input, Encode<Value>(Id, D.Payloads)};
        if constexpr (Format == Layout::Tagged) {
            Tags[Slot] = Tag(Input);
        }
    }
}

template<class Value, Layout Format, Stage Mode>
__global__ void ProbePilot(Index Slots, const Entry *Entries, const uint16_t *Tags,
                          const Key *Ordered, const Row *Rows, Columns D,
                          Value *Out, size_t Bytes)
{
    extern __shared__ uint32_t Storage[];
    ph::static_mphf_ref<Key, Mode> Local;
    if constexpr (Mode == Stage::none) {
        Local = Slots;
    } else {
        // All threads participate before any partial block can exit.
        if (!Slots.load_to_smem<Mode>(Storage, Bytes)) {
            return;
        }
        Local = Slots.make_smem_view<Mode>(Storage);
    }
    constexpr unsigned Items = 4;
    const Row First = blockIdx.x * Items * blockDim.x + threadIdx.x;
    const Row Stride = gridDim.x * Items * blockDim.x;
    for (Row Base = First; Base < D.ProbeCount; Base += Stride) {
        Key Input[Items]{};
        Value Results[Items];
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            const Row Pos = Base + I * blockDim.x;
            if (Pos < D.ProbeCount) {
                Input[I] = D.Probes[Pos];
            }
        }
        if constexpr (Format != Layout::Split) {
            // Hoist four independent pilot reads. lookup_tile gives a
            // candidate, so guard the slot and compare the original key
            // before accepting the value. Each entry is one vector load.
            Row Locations[Items];
            Local.lookup_tile(Input, Locations);
#pragma unroll
            for (unsigned I = 0; I < Items; ++I) {
                const Row Slot = Locations[I];
                Entry Item{0, UINT64_MAX};
                if (Slot < Local.Count &&
                    (Format != Layout::Tagged || __ldg(Tags + Slot) == Tag(Input[I]))) {
                    Item = __ldg(Entries + Slot);
                }
                Results[I] = Item.x == Input[I] ? Value(Item.y) : Value(-1);
            }
        } else {
            const ph::device_view<Key, Mode> View{Local, Ordered};
#pragma unroll
            for (unsigned I = 0; I < Items; ++I) {
                const Row Slot = View.find(Input[I]);
                const Row Id = Slot == Miss ? Miss : Rows[Slot];
                Results[I] = Encode<Value>(Id, D.Payloads);
            }
        }
#pragma unroll
        for (unsigned I = 0; I < Items; ++I) {
            const Row Pos = Base + I * blockDim.x;
            if (Pos < D.ProbeCount) {
                Out[Pos] = Results[I];
            }
        }
    }
}

template<Stage Mode, Layout Format, class Value>
bool TryStage(Benchmark<Value> &B, Index Slots, const Entry *Entries,
              const uint16_t *Tags, const PH_ONLINE_JIT_CUDA_DEVICE_TABLE &View,
              Stats Info)
{
    const auto &Gpu = B.Gpu.Device;
    const auto Bytes = Slots.shared_bytes<Mode>();
    // Require a minimum amount of work per SM and limit aggregate
    // copies to the input size. A four-item tile can span up to 4096
    // probes, so a short batch can still use less than one full wave.
    const size_t Count = B.Device.ProbeCount;
    const bool Auto = B.Opt.Stage == "auto";
    const size_t Copies = Count * sizeof(Key) / Bytes;
    constexpr size_t MinProbesPerSm = 1024;
    const size_t Sms = Gpu.multiProcessorCount;
    if (Auto && (Copies < Sms || Count < Sms * MinProbesPerSm)) {
        return false;
    }
    cudaFuncAttributes Attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&Attr, ProbePilot<Value, Format, Mode>));
    if (Bytes + Attr.sharedSizeBytes > Gpu.sharedMemPerBlockOptin) {
        return false;
    }
    if (Bytes + Attr.sharedSizeBytes > Gpu.sharedMemPerBlock) {
        CHECK_CUDA(cudaFuncSetAttribute(ProbePilot<Value, Format, Mode>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, int(Bytes)));
    }
    const int Width = std::min(1024, Attr.maxThreadsPerBlock);
    int Active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &Active, ProbePilot<Value, Format, Mode>, Width, Bytes));
    if (Active == 0) {
        return false;
    }
    const size_t Wave = Active * Gpu.multiProcessorCount;
    const size_t Needed = (Count + Width * 4 - 1) / (Width * 4);
    const auto Grid = unsigned(std::min({Needed, Wave, Auto ? Copies : Wave}));
    Info.Storage = Mode == Stage::table ? "shared" : "pilots";
    B.Measure(Info, [&] {
        ProbePilot<Value, Format, Mode><<<Grid, Width, Bytes, B.Stream>>>(
            Slots, Entries, Tags, static_cast<const Key *>(View.OrderedKeys),
            View.SlotToRowId, B.Device, B.Output, Bytes);
    });
    return true;
}

template<Layout Format, class Value>
void RunPilot(Benchmark<Value> &B, Row *HostControl)
{
    constexpr bool Packed = Format != Layout::Split;
    constexpr bool Tagged = Format == Layout::Tagged;
    Table Owner(B.Stream);
    Owner.Build(B.Device, Format, B.Opt.BuildSeed, HostControl);
    const auto &View = Owner.View;
    Index Slots;
    if (!Index::make(Slots, View)) {
        throw std::runtime_error("Invalid CompactPilot descriptor");
    }
    Buffer<Entry> Entries(B.Stream, Packed ? Slots.Count : 0);
    Buffer<uint16_t> Tags(B.Stream, Tagged ? Slots.Count : 0);
    if constexpr (Packed) {
        Pack<Value, Format><<<Blocks(Slots.Count), Threads, 0, B.Stream>>>(
            Slots, B.Device, Entries.Data, Tags.Data);
        CHECK_CUDA(cudaGetLastError());
    } else {
        ph::device_view<Key> Checked;
        if (!ph::device_view<Key>::make(Checked, View) || !View.SlotToRowId) {
            throw std::runtime_error("Missing ordered keys or row permutation");
        }
    }
    const auto Bytes = Slots.shared_bytes();
    const size_t PerKey = Packed ? sizeof(Entry) : sizeof(Key) + sizeof(Row);
    const size_t Total = Bytes + Slots.Count * (PerKey + (Tagged ? 2 : 0));
    const char *Name = Tagged ? "tagged" : Packed ? "packed" : "split";
    Stats Info{Name, "global", Total, Slots.Count, Slots.Seed, Bytes};
    const auto &Choice = B.Opt.Stage;
    const bool Staged =
        ((Choice == "auto" || Choice == "shared") &&
         TryStage<Stage::table, Format>(B, Slots, Entries.Data,
                                        Tags.Data, View, Info)) ||
        (Choice == "pilots" &&
         TryStage<Stage::pilots, Format>(B, Slots, Entries.Data,
                                        Tags.Data, View, Info));
    if (!Staged) {
        if (Choice == "shared" || Choice == "pilots") {
            throw std::runtime_error("Requested table exceeds shared memory");
        }
        CacheWindow Window{B.Stream};
        if (Choice == "auto" || Choice == "persist") {
            if (Window.Enable(B.Gpu.Device, View.TableData, Bytes)) {
                Info.Storage = "persist";
            } else if (Choice == "persist") {
                throw std::runtime_error("Cannot persist this table in L2");
            }
        }
        const auto Grid = Blocks((B.Device.ProbeCount + 3) / 4);
        B.Measure(Info, [&] {
            ProbePilot<Value, Format, Stage::none><<<Grid, Threads, 0, B.Stream>>>(
                Slots, Entries.Data, Tags.Data,
                static_cast<const Key *>(View.OrderedKeys), View.SlotToRowId,
                B.Device, B.Output, 0);
        });
        Window.Restore();
    }
    Owner.Release();
}

} // namespace join

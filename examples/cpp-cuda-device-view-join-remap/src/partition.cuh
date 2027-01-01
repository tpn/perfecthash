/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    partition.cuh

Abstract:

    Compare probe-order output, bag output and known-member indices.
    Both passes and workspace initialization are inside the event pair.

--*/

#pragma once

#include "pilot.cuh"

namespace join {

enum class OutputOrder { Ordered, Bag, Wide, WideBag, Bulk };

__global__ void MakeColumns(const Row *Rows, Row Count, Key *Values)
{
    const Row Slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (Slot < Count) {
        const Key Id = Rows[Slot];
        for (unsigned I = 0; I < 4; ++I) {
            Values[size_t(I) * Count + Slot] =
                (Id + 317 + 31 * I) * 0x9e3779b97f4a7c15ULL;
        }
    }
}

template<class Value>
struct JoinOutput {
    OutputOrder Mode;
    Row Count;
    const Key *Ordered;
    const Row *Rows;
    const Row *Payloads;
    const Key *Values;
    Value *Out;

    __device__ void operator()(Key Input, Row Slot, Row Probe, Row Position) const
    {
        if (Mode == OutputOrder::Bulk) {
            Out[Position] = Slot;
            return;
        }
        Value Result = Value(-1);
        if (Slot < Count && Ordered[Slot] == Input) {
            const Row Id = Rows[Slot];
            if (Mode == OutputOrder::Wide || Mode == OutputOrder::WideBag) {
                Key Sum = 0;
#pragma unroll
                for (unsigned I = 0; I < 4; ++I) {
                    Sum += Values[size_t(I) * Count + Slot];
                }
                Result = Value((Sum & 0xffffffff00000000ULL) | Id);
            } else {
                Result = Encode<Value>(Id, Payloads);
            }
        }
        const bool Bag = Mode == OutputOrder::Bag || Mode == OutputOrder::WideBag;
        Out[Bag ? Position : Probe] = Result;
    }
};

// Check every tuple and its multiplicity. A checksum alone would miss a
// duplicated probe replacing a different member in the same partition.
template<class Value>
void VerifyOutput(const Benchmark<Value> &B, OutputOrder Mode,
                  const std::vector<Row> &Rows)
{
    const bool Bag = Mode == OutputOrder::Bag || Mode == OutputOrder::WideBag ||
                     Mode == OutputOrder::Bulk;
    std::vector<Row> Remaining;
    if (Bag) {
        Remaining.resize(B.Device.Count + 1);
        for (Row Id : B.Host.Oracle) {
            ++Remaining[Id == Miss ? B.Device.Count : Id];
        }
    }
    for (size_t I = 0; I < B.Results.size(); ++I) {
        const Value Word = B.Results[I];
        Row Id = Row(Word);
        if (Mode == OutputOrder::Bulk) {
            if (Id >= Rows.size()) {
                throw std::runtime_error("Invalid bulk slot");
            }
            Id = Rows[Id];
        }
        if ((Id != Miss && Id >= B.Device.Count) ||
            (Bag ? !Remaining[Id == Miss ? B.Device.Count : Id]-- :
                   Id != B.Host.Oracle[I])) {
            throw std::runtime_error("Row mismatch at output " + std::to_string(I));
        }
        if constexpr (sizeof(Value) == 8) {
            Row Expected = Miss;
            if (Id != Miss) {
                if (Mode == OutputOrder::Wide || Mode == OutputOrder::WideBag) {
                    const Key Sum = (4 * (Key(Id) + 317) + 6 * 31) *
                                    0x9e3779b97f4a7c15ULL;
                    Expected = Row(Sum >> 32);
                } else {
                    Expected = B.Host.Payloads[Id];
                }
            }
            if (Row(Word >> 32) != Expected) {
                throw std::runtime_error("Payload mismatch at output " + std::to_string(I));
            }
        }
    }
}

template<class Value>
void RunPartitioned(Benchmark<Value> &B, Row *Control)
{
    const auto &Opt = B.Opt;
    const auto D = B.Device;
    const Row Window = std::min(Opt.Window, D.ProbeCount);
    const bool Bulk = Opt.Method == "bulk";
    const bool Sweep = Opt.Method == "sweep";
    Table Owner(B.Stream);
    Owner.Build(D, Bulk ? Layout::RowsOnly : Layout::Split, Opt.BuildSeed, Control);
    const auto &View = Owner.View;
    ph::device_view<Key> Checked{};
    const bool Valid = Bulk ? Index::make(Checked.Index, View) :
                              ph::device_view<Key>::make(Checked, View);
    if (!Valid || !View.SlotToRowId) {
        throw std::runtime_error("Invalid device view or row permutation");
    }
    const auto Slots = Checked.Index;
    std::vector<Row> Rows;
    const auto VerifyStart = Clock::now();
    if (Bulk && !B.Priming) {
        Rows.resize(D.Count);
        CHECK_CUDA(cudaMemcpyAsync(Rows.data(), View.SlotToRowId,
            D.Count * sizeof(Row), cudaMemcpyDeviceToHost, B.Stream));
        CHECK_CUDA(cudaStreamSynchronize(B.Stream));
    }
    B.Start += Clock::now() - VerifyStart;
    CacheWindow Cache{B.Stream};
    const auto Pilots = Slots.template shared_bytes<Stage::pilots>();
    const auto Budget = ph::PilotWindowBudget(B.Gpu.Device, Pilots);
    const bool Persist = Opt.Stage != "global" && Budget &&
                         Cache.Enable(B.Gpu.Device, Slots.Pilots, Budget);
    if (Opt.Stage == "shared" || Opt.Stage == "pilots" ||
        (Opt.Stage == "persist" && !Persist)) {
        throw std::invalid_argument("Unsupported staging for partitioned probes");
    }
    // Each CSV row includes the common setup and its own columns and
    // workspace. Exclude all prior verification and timing passes.
    CHECK_CUDA(cudaStreamSynchronize(B.Stream));
    const auto Common = Clock::now() - B.Start;
    const auto Peak = B.Usage(cudaMemPoolAttrUsedMemHigh);
    auto Compare = [&](const char *Name, OutputOrder Mode) {
        const auto Begin = Clock::now();
        const bool Wide = Mode == OutputOrder::Wide || Mode == OutputOrder::WideBag;
        const bool Bag = Mode == OutputOrder::Bag || Mode == OutputOrder::WideBag;
        const size_t Extra = Wide ? 4 * size_t(D.Count) : 0;
        Buffer<Key> Values(B.Stream, Extra);
        if (Wide) {
            MakeColumns<<<Blocks(D.Count), Threads, 0, B.Stream>>>(
                View.SlotToRowId, D.Count, Values.Data);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaStreamSynchronize(B.Stream));
        const auto Setup = Common + (Clock::now() - Begin);
        const size_t Total = Slots.shared_bytes() + D.Count * sizeof(Row) +
            (Bulk ? 0 : D.Count * sizeof(Key)) + Extra * sizeof(Key);
        const auto Suggested = ph::bulk_partitions(
            Total, D.Count, Window, B.Gpu.Device.l2CacheSize);
        const unsigned Selected = Opt.Parts ? Opt.Parts :
            (Bag && !Opt.Zipf ? Suggested : 1u);
        for (unsigned Parts : {1u, Selected}) {
            uint64_t Zero = 0;
            CHECK_CUDA(cudaMemPoolSetAttribute(B.Gpu.Pool, cudaMemPoolAttrUsedMemHigh,
                                               &Zero));
            B.Start = Clock::now() - Setup;
            const auto Bytes = ph::bulk_workspace_bytes<Key>(Window, Parts);
            Buffer<uint8_t> Workspace(B.Stream, Bytes);
            Stats Info{std::string(Name) + std::to_string(Parts),
                       Persist ? "persist" : "global", Total, D.Count,
                       Slots.Seed, Slots.shared_bytes(), Peak};
            B.Measure(Info, [&] {
                for (Row Base = 0; Base < D.ProbeCount; Base += Window) {
                    const auto Length = std::min(Window, D.ProbeCount - Base);
                    if (Parts == 1 && !Bulk && !Wide) {
                        Columns Chunk = D;
                        Chunk.Probes += Base;
                        Chunk.ProbeCount = Length;
                        ProbePilot<Value, Layout::Split, Stage::none>
                            <<<Blocks((Length + 3) / 4), Threads, 0, B.Stream>>>(
                                Slots, nullptr, nullptr, Checked.OrderedKeys,
                                View.SlotToRowId, Chunk, B.Output + Base, 0);
                        CHECK_CUDA(cudaGetLastError());
                        continue;
                    }
                    JoinOutput<Value> Emit{Mode, D.Count, Checked.OrderedKeys,
                        View.SlotToRowId, D.Payloads, Values.Data, B.Output + Base};
                    CHECK_CUDA(ph::launch_bulk_lookup(
                        Slots, D.Probes + Base, Length, Parts, Workspace.Data,
                        Bytes, Emit, B.Stream,
                        Bulk ? ph::bulk_order::pilot : ph::bulk_order::slot));
                }
            }, [&] { VerifyOutput(B, Mode, Rows); });
            if (Selected == 1) {
                break;
            }
        }
    };
    if (Sweep || Opt.Method == "ordered") {
        Compare("ordered", OutputOrder::Ordered);
    }
    if (Sweep || Opt.Method == "bag") {
        Compare("bag", OutputOrder::Bag);
    }
    if (Sweep || Opt.Method == "wide") {
        Compare("wide", OutputOrder::Wide);
    }
    if (Opt.Method == "widebag") {
        Compare("widebag", OutputOrder::WideBag);
    }
    if (Bulk) {
        Compare("bulk", OutputOrder::Bulk);
    }
    Cache.Restore();
    Owner.Release();
}

} // namespace join

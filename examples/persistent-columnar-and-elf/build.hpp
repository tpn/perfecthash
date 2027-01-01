// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "index.hpp"
#include <memory>
#include <vector>

namespace persistent {

struct LiveTable {
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Context{nullptr, PhOnlineJitClose};
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Handle{nullptr, PhOnlineJitReleaseTable};

    explicit LiveTable(const std::vector<Key> &Keys)
    {
        CheckHost();
        Require(!Keys.empty() && Keys.size() <= UINT32_MAX, "Invalid key count");
        Require(PhOnlineJitGetHashAbiVersion() == PH_ONLINE_JIT_HASH_ABI_VERSION,
                "Mismatched SDK");
        PH_ONLINE_JIT_CONTEXT *Raw = nullptr;
        Require(!PhOnlineJitOpen(&Raw), "Cannot open PerfectHash");
        Context.reset(Raw);
        PH_ONLINE_JIT_TABLE *Table = nullptr;
        PH_ONLINE_JIT_CREATE_FLAGS Flags{};
        Flags.CompactPilot = 1;
        Require(!PhOnlineJitCreateTable64Ex(Raw, PhOnlineJitHashMultiplyShiftR,
                    Keys.data(), Keys.size(), &Flags, &Table),
                "Cannot build index. Check for duplicate keys.");
        Handle.reset(Table);
    }
};

inline std::vector<uint8_t> Build(const std::vector<Key> &Keys)
{
    const LiveTable Live(Keys);
    auto *Table = Live.Handle.get();
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
    D.SizeOfStruct = sizeof(D);
    Require(!PhOnlineJitGetCudaTableDescriptor(Table, &D) &&
            perfecthash::cuda::static_mphf_ref<Key>::valid(D) &&
            D.Info.NumberOfKeys == Keys.size(), "Unexpected SDK descriptor");
    Header H{};
    H.Count = Row(Keys.size());
    H.Parts = D.NumParts;
    H.Buckets = D.Info.HashMask;
    H.Slots = D.SlotsPerPart;
    H.Remaps = D.RemapCount;
    H.Seed = (uint64_t(D.Info.Seed2) << 32) | D.Info.Seed1;
    const Layout L(H);
    H.Bytes = L.Total;
    H.Checksum = Checksum(H);
    void *Packed = nullptr;
    size_t Size = 0;
    Require(!PhOnlineJitGetCudaTableData(Table, &Packed, &Size, nullptr,
                                         nullptr), "Cannot export table");
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
        Data(Packed, PhOnlineJitFreeCudaTableData);
    Require(Size == L.Packed, "Unexpected packed table size");
    std::vector<uint8_t> Bytes(L.Total);
    std::memcpy(Bytes.data(), &H, sizeof(H));
    std::memcpy(Bytes.data() + sizeof(H), Packed, Size);
    std::vector<Row> Slots(H.Count);
    Require(!PhOnlineJitIndex64Batch(Table, Keys.data(), H.Count, Slots.data()),
            "Cannot compute row permutation");
    for (size_t I = 0; I < Keys.size(); ++I) {
        const Row Slot = Slots[I];
        const Row Id = Row(I);
        Require(Slot < H.Count, "Invalid build slot");
        std::memcpy(Bytes.data() + L.Keys + 8ull * Slot, &Keys[I], 8);
        std::memcpy(Bytes.data() + L.Rows + 4ull * Slot, &Id, 4);
    }
    const View Index(Bytes.data(), Bytes.size());
    for (size_t I = 0; I < Keys.size(); ++I) {
        Require(Index.Find(Keys[I]) == I, "Export failed verification");
    }
    return Bytes;
}

} // namespace persistent

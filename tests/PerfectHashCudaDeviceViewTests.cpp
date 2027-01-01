/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaDeviceViewTests.cpp

Abstract:

    Exercise CUDA view construction in a plain C++17 translation unit.

--*/

#include <PerfectHash/PerfectHashCudaDeviceView.cuh>

#include <gtest/gtest.h>

namespace {

namespace Ph = perfecthash::cuda;

using Key = uint64_t;
using Ref = Ph::static_mphf_ref<Key>;
using Checked = Ph::device_view<Key>;
using Split = Ph::static_perfect_map_ref<Key, uint32_t>;
using Packed = Ph::static_perfect_map_ref<Key, Key, Ph::staging::none, true>;

static_assert(std::is_trivially_copyable_v<Ref>);
static_assert(std::is_trivially_copyable_v<Checked>);
static_assert(std::is_trivially_copyable_v<Split>);
static_assert(std::is_trivially_copyable_v<Packed>);
static_assert(sizeof(Packed::Entry) == 16 && alignof(Packed::Entry) == 16);

TEST(CudaDeviceView, BulkPlan)
{
    constexpr int Cache = 64 << 20;
    constexpr uint32_t Keys = 1000000;

    EXPECT_EQ(Ph::bulk_partitions(Cache, Keys, 10 * Keys, Cache), 1u);
    EXPECT_EQ(Ph::bulk_partitions(Cache, Keys, 10 * Keys, 0), 1u);
    EXPECT_EQ(Ph::bulk_partitions(Cache + 1, Keys, 4 * Keys - 1, Cache), 1u);
    EXPECT_EQ(Ph::bulk_partitions(Cache + 1, Keys, 4 * Keys, Cache), 16u);
    EXPECT_EQ(Ph::bulk_partitions(8 * Cache, Keys, 10 * Keys, Cache), 16u);
    EXPECT_EQ(Ph::bulk_partitions(8 * Cache + 1, Keys, 10 * Keys, Cache), 32u);
    EXPECT_EQ(Ph::bulk_partitions(16 * Cache, Keys, 10 * Keys, Cache), 32u);
    EXPECT_EQ(Ph::bulk_partitions(16 * Cache + 1, Keys, 10 * Keys, Cache), 64u);
    EXPECT_EQ(Ph::bulk_partitions(32ull * Cache, Keys, 10 * Keys, Cache), 64u);
    EXPECT_EQ(Ph::bulk_partitions(32ull * Cache + 1, Keys, 10 * Keys, Cache), 1u);
    EXPECT_EQ(Ph::bulk_workspace_bytes<Key>(UINT32_MAX, 1), 0u);
    EXPECT_EQ(Ph::bulk_workspace_bytes<Key>(0, 32), 0u);
    EXPECT_EQ(Ph::bulk_workspace_bytes<Key>(1, 3), 0u);
    for (unsigned Parts : {16u, 32u, 64u}) {
        EXPECT_GT(Ph::bulk_workspace_bytes<uint32_t>(1, Parts), 0u);
        if constexpr (sizeof(size_t) == 8) {
            EXPECT_GT(Ph::bulk_workspace_bytes<Key>(UINT32_MAX, Parts),
                      UINT32_MAX);
        }
    }
}

TEST(CudaDeviceView, WidePilotProjections)
{
    constexpr uint64_t Factor = PH_ONLINE_JIT_PILOT_FOLD_MULTIPLIER;
    PH_KEY128 Key128{123, 456};
    Ph::projection128 Projection{};

    ASSERT_TRUE(Projection.prepare({{UINT64_MAX, 0}, 0, 64, 64}));
    EXPECT_EQ(Projection.project(Key128), Key128.Low);
    ASSERT_TRUE(Projection.prepare({{UINT64_MAX, 0}, Factor, 64, 64}));
    EXPECT_EQ(Projection.project(Key128), Key128.Low ^ (Key128.High * Factor));
    ASSERT_TRUE(Projection.prepare({{0, 0}, Factor, 0, 64}));
    EXPECT_EQ(Projection.project(Key128), PhFoldKey128(Key128, Factor));

    EXPECT_FALSE(Projection.prepare({{UINT64_MAX, 0}, 42, 64, 64}));
    EXPECT_FALSE(Projection.prepare({{1, 0}, Factor, 1, 64}));
    EXPECT_FALSE(Projection.prepare({{0, UINT64_MAX}, Factor, 0, 64}));
    EXPECT_FALSE(Projection.prepare({{UINT64_MAX, 0}, Factor, 64, 32}));
}

TEST(CudaDeviceView, ValidateBorrowedBuffers)
{
    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Table{};
    auto &D = Table.Descriptor;
    uint32_t Bytes[2]{};
    Key Keys[1]{};
    uint32_t Values[1]{};
    Packed::Entry Entries[1]{};
    Ref Index{};
    Checked View{};
    Split Map{};
    Packed Pairs{};

    Table.SizeOfStruct = sizeof(Table);
    Table.TableData = Bytes;
    D.SizeOfStruct = sizeof(D);
    D.HashAbiVersion = PH_ONLINE_JIT_HASH_ABI_VERSION;
    D.Flags.CompactPilot = 1;
    D.Info.KeySizeInBytes = D.Info.OriginalKeySizeInBytes = sizeof(Key);
    D.Info.AssignedElementSizeInBytes = 1;
    D.Info.NumberOfKeys = D.Info.HashMask = D.NumParts = 1;
    D.SlotsPerPart = 2;
    D.RemapCount = 1;
    D.Info.NumberOfTableElements = D.TableDataSizeInBytes = 5;

    ASSERT_TRUE(Ref::make(Index, Table));
    EXPECT_EQ(Index.shared_bytes<Ph::staging::table>(), 5u);
    EXPECT_EQ(Index.shared_bytes<Ph::staging::pilots>(), 1u);
    EXPECT_FALSE(Checked::make(View, Table));
    EXPECT_FALSE(Split::make(Map, Table, Values));
    EXPECT_TRUE(Packed::make(Pairs, Table, Entries));
    EXPECT_FALSE(Packed::make(Pairs, Table, nullptr));
    Table.OrderedKeys = Keys;
    EXPECT_TRUE(Checked::make(View, Table));
    EXPECT_TRUE(Split::make(Map, Table, Values));
    EXPECT_FALSE(Split::make(Map, Table, nullptr));
    Table.OrderedKeys = reinterpret_cast<const uint8_t *>(Keys) + 1;
    EXPECT_FALSE(Checked::make(View, Table));

    auto Reject = [&](auto Change) {
        auto Invalid = Table;
        Change(Invalid);
        EXPECT_FALSE(Ref::make(Index, Invalid));
    };
    Reject([](auto &T) { T.TableData = nullptr; });
    Reject([](auto &T) { T.SizeOfStruct = 0; });
    Reject([](auto &T) { T.Reserved = 1; });
    Reject([](auto &T) { T.Descriptor.SizeOfStruct = 0; });
    Reject([](auto &T) { T.Descriptor.HashAbiVersion = 0; });
    Reject([](auto &T) { T.Descriptor.Flags = {}; });
    Reject([](auto &T) { T.Descriptor.Flags.Reserved = 1; });
    Reject([](auto &T) { T.Descriptor.Flags.Unused = 1; });
    Reject([](auto &T) { T.Descriptor.RemapCount = UINT32_MAX; });
    Reject([](auto &T) { T.Descriptor.TableDataSizeInBytes++; });
    Reject([](auto &T) { T.Descriptor.Info.KeySizeInBytes = 4; });
    Reject([](auto &T) { T.Descriptor.Info.NumberOfKeys = 0; });
    Table.TableData = reinterpret_cast<const uint8_t *>(Bytes) + 1;
    EXPECT_FALSE(Ref::make(Index, Table));
}

} // namespace

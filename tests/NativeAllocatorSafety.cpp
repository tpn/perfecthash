/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    NativeAllocatorSafety.cpp

Abstract:

    Check heap and aligned allocator size arithmetic and payload preservation.

--*/

#include <gtest/gtest.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>

#include <PerfectHash/PerfectHash.h>

namespace {

#ifndef PH_WINDOWS
TEST(NativeHeapSafety, RejectsHeaderWrapAndPreservesLinkedBlocks)
{
    // Next, Prev, Heap and Size.  Adding the header would wrap to one byte.
    constexpr SIZE_T HeaderSize = 3 * sizeof(void *) + sizeof(SIZE_T);
    constexpr SIZE_T Wrapped = SIZE_MAX - HeaderSize + 2;
    HANDLE Heap = HeapCreate(0, 0, 0);

    ASSERT_NE(Heap, nullptr);
    EXPECT_EQ(nullptr, HeapAlloc(Heap, 0, Wrapped));
    EXPECT_EQ(ENOMEM, GetLastError());
    EXPECT_EQ(nullptr, HeapReAlloc(Heap, 0, nullptr, Wrapped));

    // Exercise a middle node so both neighbors must remain linked.
    auto First = HeapAlloc(Heap, 0, 16);
    auto Block = static_cast<PBYTE>(HeapAlloc(Heap, 0, 64));
    auto Last = HeapAlloc(Heap, 0, 16);
    ASSERT_NE(First, nullptr);
    ASSERT_NE(Block, nullptr);
    ASSERT_NE(Last, nullptr);
    std::memset(Block, 0x55, 64);
    ASSERT_EQ(nullptr, HeapReAlloc(Heap, HEAP_ZERO_MEMORY, Block, Wrapped));
    EXPECT_EQ(ENOMEM, GetLastError());

    auto New = static_cast<PBYTE>(HeapReAlloc(Heap, HEAP_ZERO_MEMORY,
                                              Block, 8193));
    ASSERT_NE(New, nullptr);
    EXPECT_TRUE(std::all_of(New, New + 64, [](BYTE B) { return B == 0x55; }));
    EXPECT_TRUE(std::all_of(New + 64, New + 8193, [](BYTE B) { return !B; }));
    EXPECT_TRUE(HeapFree(Heap, 0, First));
    EXPECT_TRUE(HeapFree(Heap, 0, Last));
    EXPECT_TRUE(HeapDestroy(Heap));
}
#endif

class NativeAllocatorSafety : public ::testing::Test {
protected:
    void SetUp() override
    {
        PPERFECT_HASH_PRINT_ERROR PrintError;
        PPERFECT_HASH_PRINT_MESSAGE PrintMessage;

        ASSERT_EQ(S_OK, PerfectHashBootstrap(&Factory, &PrintError,
                                             &PrintMessage, &Module));
#ifdef PH_WINDOWS
        const auto &Id = IID_PERFECT_HASH_ALLOCATOR;
#else
        const auto Id = &IID_PERFECT_HASH_ALLOCATOR;
#endif
        ASSERT_EQ(S_OK, Factory->Vtbl->CreateInstance(
            Factory, nullptr, Id, reinterpret_cast<void **>(&Allocator)));
        Vtbl = Allocator->Vtbl;
    }

    void TearDown() override
    {
        if (Allocator) {
            Vtbl->Release(Allocator);
        }
        if (Factory) {
            Factory->Vtbl->Release(Factory);
        }
#ifdef PH_WINDOWS
        if (Module) {
            FreeLibrary(Module);
        }
#endif
    }

    HMODULE Module = nullptr;
    PICLASSFACTORY Factory = nullptr;
    PALLOCATOR Allocator = nullptr;
    PALLOCATOR_VTBL Vtbl = nullptr;
};

TEST_F(NativeAllocatorSafety, RejectsOverflowAndInvalidAlignment)
{
    constexpr SIZE_T Count = SIZE_MAX / 8 + 2;
    const SIZE_T Invalid[] = { 0, sizeof(void *) / 2, 24, SIZE_MAX };
    PBYTE Plain;
    PBYTE Data;

    Plain = static_cast<PBYTE>(Vtbl->Calloc(Allocator, 8, 8));
    if (!Plain) {
        FAIL() << "Calloc failed";
    }
    Data = static_cast<PBYTE>(Vtbl->AlignedMalloc(Allocator, 64, 32));
    if (!Data) {
        Vtbl->Free(Allocator, Plain);
        FAIL() << "AlignedMalloc failed";
    }
    Plain[63] = 1;
    Data[63] = 2;
    EXPECT_EQ(nullptr, Vtbl->Calloc(Allocator, Count, 8));
    ASSERT_EQ(nullptr, Vtbl->ReCalloc(Allocator, Plain, Count, 8));
    EXPECT_EQ(nullptr, Vtbl->AlignedCalloc(Allocator, Count, 8, 32));
    ASSERT_EQ(nullptr, Vtbl->AlignedReCalloc(Allocator, Data, Count, 8, 32));
    EXPECT_EQ(nullptr, Vtbl->AlignedOffsetCalloc(Allocator, Count, 8, 32, 3));
    ASSERT_EQ(nullptr, Vtbl->AlignedOffsetReCalloc(Allocator, Data, Count, 8,
                                                  32, 3));
    EXPECT_EQ(nullptr, Vtbl->AlignedMalloc(Allocator, SIZE_MAX - 31, 32));
    ASSERT_EQ(nullptr, Vtbl->AlignedReAlloc(Allocator, Data, SIZE_MAX, 32));
    for (auto Alignment : Invalid) {
        EXPECT_EQ(nullptr, Vtbl->AlignedMalloc(Allocator, 64, Alignment));
        ASSERT_EQ(nullptr, Vtbl->AlignedReAlloc(Allocator, Data, 32, Alignment));
    }
    EXPECT_EQ(1, Plain[63]);
    EXPECT_EQ(2, Data[63]);
    Vtbl->Free(Allocator, Plain);
    Vtbl->AlignedFree(Allocator, Data);
}

TEST_F(NativeAllocatorSafety, NullAndGrowingAlignedResize)
{
    for (bool Zero : {false, true}) {
        auto Resize = [&](PVOID Old, SIZE_T Size) {
            return static_cast<PBYTE>(
                Zero ? Vtbl->AlignedReCalloc(Allocator, Old, Size, 1, 256)
                     : Vtbl->AlignedReAlloc(Allocator, Old, Size, 256));
        };
        auto Data = Resize(nullptr, 128);
        ASSERT_NE(Data, nullptr);
        EXPECT_EQ(0u, reinterpret_cast<uintptr_t>(Data) % 256);
        for (int Index = 0; Index < 128; ++Index) {
            if (Zero) {
                EXPECT_EQ(0, Data[Index]);
            }
            Data[Index] = static_cast<BYTE>(Index + 1);
        }

        auto Other = Vtbl->Malloc(Allocator, 2048);
        ASSERT_NE(Other, nullptr);
        auto Grown = Resize(Data, 8193);
        ASSERT_NE(Grown, nullptr);
        EXPECT_EQ(0u, reinterpret_cast<uintptr_t>(Grown) % 256);
        for (int Index = 0; Index < 128; ++Index) {
            EXPECT_EQ(Index + 1, Grown[Index]);
        }
        if (Zero) {
            EXPECT_TRUE(std::all_of(Grown + 128, Grown + 8193,
                                    [](BYTE B) { return !B; }));
        }
        Grown[8192] = 1;
        Vtbl->Free(Allocator, Other);
        Vtbl->AlignedFree(Allocator, Grown);
    }
}

TEST_F(NativeAllocatorSafety, ChangesOffsetAndAlignmentOnShrinkAndGrowth)
{
    PVOID Data;
    PVOID Smaller;
    PBYTE Larger;

    //
    // Changing the low bits of the offset guarantees a payload shift
    // regardless of whether the underlying realloc moves the block.
    //

    Data = Vtbl->AlignedOffsetReAlloc(Allocator, nullptr, 512, 256, 1);
    if (!Data) {
        FAIL() << "Initial offset allocation failed";
    }
    EXPECT_EQ(0u, (reinterpret_cast<uintptr_t>(Data) + 1) % 256);
    std::memset(Data, 0x5a, 512);

    Smaller = Vtbl->AlignedOffsetReAlloc(Allocator, Data, 127,
                                         sizeof(void *), 3);
    if (!Smaller) {
        Vtbl->AlignedFree(Allocator, Data);
        FAIL() << "Offset resize failed";
    }
    EXPECT_EQ(0u, (reinterpret_cast<uintptr_t>(Smaller) + 3) % sizeof(void *));
    Larger = static_cast<PBYTE>(
        Vtbl->AlignedOffsetReCalloc(Allocator, Smaller, 128, 2, 64, 2));
    if (!Larger) {
        Vtbl->AlignedFree(Allocator, Smaller);
        FAIL() << "Zeroed offset resize failed";
    }
    EXPECT_EQ(0u, (reinterpret_cast<uintptr_t>(Larger) + 2) % 64);
    EXPECT_TRUE(std::all_of(Larger, Larger + 127,
                            [](BYTE B) { return B == 0x5a; }));
    EXPECT_TRUE(std::all_of(Larger + 127, Larger + 256,
                            [](BYTE B) { return !B; }));
    Vtbl->AlignedFree(Allocator, Larger);
}

}

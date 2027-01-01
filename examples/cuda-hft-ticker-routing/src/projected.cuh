/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    projected.cuh

Abstract:

    Grid-specific bit-mask projections for Direct23 and Chm01. Both
    return an original book ID only after an exact full-key comparison.

--*/

#pragma once

#include "common.cuh"
#include <cstring>

namespace hft {

// Extract the contiguous runs of option_mask or equity_mask in increasing
// bit order. The equity fixture uses just the first three five-bit letters.
__host__ __device__ inline Book Project(Key Value, bool Options)
{
    if (Options) {
        return Book(((Value >> 3) & 63) | (((Value >> 27) & 31) << 6) |
                    (((Value >> 44) & 4095) << 11));
    }
    return Book((Value & 31) | (((Value >> 8) & 31) << 5) |
                (((Value >> 16) & 31) << 10));
}

struct Direct {
    struct Ref {
        const ulonglong2 *Entries;
        bool Options;

        __device__ Book operator()(Key Value) const
        {
            const auto Item = __ldg(Entries + Project(Value, Options));
            return Item.x == Value ? Book(Item.y) : Miss;
        }
    };

    Buffer<ulonglong2> Storage;
    const void *Base;
    size_t Bytes;
    Ref View;

    Direct(const Keys &Build, bool Options)
        : Storage(1u << (Options ? 23 : 15)), Base(Storage.Data),
          Bytes(sizeof(ulonglong2) << (Options ? 23 : 15)),
          View{Storage.Data, Options}
    {
        std::vector<ulonglong2> Entries(Bytes / sizeof(ulonglong2),
                                      make_ulonglong2(0, Miss));
        for (Book Id = 0; Id < Build.size(); ++Id) {
            auto &Item = Entries[Project(Build[Id], Options)];
            Require(Item.y == Miss, "Direct projection collision");
            Item = make_ulonglong2(Build[Id], Id);
        }
        Storage.Upload(Entries.data(), Entries.size());
    }
};

// Recode the 23 projected bits so both Chm01 banks can see the series
// within a root. Undo the grid strides modulo 16 and 64 respectively:
// 7*7 = 1 mod 16 and (1000/8)*21 = 1 mod 64. The 1,000 live series
// fit in ten bits. Preserve week and overflow above the bank windows
// so even off-grid projections are distinguishable by the constructor.
__host__ __device__ inline Book ChmKey(Key Value, bool Options)
{
    const Book P = Project(Value, Options);
    if (!Options) {
        return P;
    }
    constexpr Book FirstDay = 27 * 365 + 7 + 14;
    const Book Week = (((P >> 7) - FirstDay) * 7) & 15;
    const Book Strike = ((P - 50 * 125) * 21) & 63;
    const Book Series = Week * 100 + Strike * 2 + ((P >> 6) & 1);
    const Book Root = ((P >> 11) * 21) & 4095;
    return ((Root & 63) << 1) | ((Series & 1023) << 7) |
           ((Root >> 6) << 17) | ((Series >> 10) << 23) | (Week << 24);
}

struct Chm {
    struct Ref {
        const void *Assigned;
        const Key *Tags;
        const Book *Books;
        PH_ONLINE_JIT_TABLE_INFO Info;
        bool Options;

        __device__ Book operator()(Key Value) const
        {
            const Book P = ChmKey(Value, Options);
            const Book X = ((P * Info.Seed1) >> (Info.Seed3 & 31)) & Info.HashMask;
            const Book Y = ((P * Info.Seed2) >> ((Info.Seed3 >> 8) & 31)) &
                           Info.HashMask;
            const Book Z = Y + Info.HashMask + 1;
            const auto *Small = static_cast<const uint16_t *>(Assigned);
            const auto *Large = static_cast<const uint32_t *>(Assigned);
            const Book Sum = Info.AssignedElementSizeInBytes == 2 ?
                             Small[X] + Small[Z] : Large[X] + Large[Z];
            const Book Slot = Sum & Info.IndexMask;
            return Slot < Info.NumberOfKeys && Tags[Slot] == Value ?
                   Books[Slot] : Miss;
        }
    };

    std::unique_ptr<Buffer<uint8_t>> Storage;
    const void *Base;
    size_t Bytes;
    unsigned Width;
    Ref View;

    Chm(const Keys &Build, bool Options)
    {
        std::vector<Book> Input;
        Input.reserve(Build.size());
        for (Key Value : Build) {
            Input.push_back(ChmKey(Value, Options));
        }

        Require(PhOnlineJitGetHashAbiVersion() == PH_ONLINE_JIT_HASH_ABI_VERSION,
                "PerfectHash OnlineJit ABI mismatch");
        PH_ONLINE_JIT_CONTEXT *Ctx = nullptr;
        CheckPh(PhOnlineJitOpen(&Ctx), "Chm01 open");
        std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
            Context(Ctx, PhOnlineJitClose);
        CheckPh(PhOnlineJitSetMaxConcurrency(Ctx, 1), "Chm01 concurrency");
        CheckPh(PhOnlineJitSetDeterministicRngSeed(Ctx, 123, 1), "Chm01 RNG");
        CheckPh(PhOnlineJitSetMaxSolveAttempts(Ctx, 128), "Chm01 attempts");
        if (Options && Input.size() > 32768) {
            // For 16..21 address bits, take overlapping windows of the
            // 22-bit grid code. Multiplication by 21 permutes the roots
            // so these two bank selections yield an acyclic graph here.
            unsigned Shift = 7;
            for (size_t Bank = 65536; Bank < Input.size(); Bank *= 2) {
                --Shift;
            }
            const uint32_t Seeds[] = {1, 1, 1u | (Shift << 8)};
            CheckPh(PhOnlineJitSetCreateSeeds(Ctx, Seeds, 3), "Chm01 seeds");
        }

        PH_ONLINE_JIT_TABLE *Raw = nullptr;
        PH_ONLINE_JIT_CREATE_FLAGS Flags{};
        Flags.Bipartite = 1;
        constexpr auto Hash = PhOnlineJitHashMultiplyShiftR;
        CheckPh(PhOnlineJitCreateTable32Ex(Ctx, Hash, Input.data(), Input.size(),
                                           &Flags, &Raw), "Chm01 solve");
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
            Table(Raw, PhOnlineJitReleaseTable);
        PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
        D.SizeOfStruct = sizeof(D);
        CheckPh(PhOnlineJitGetCudaTableDescriptor(Raw, &D), "Chm01 descriptor");
        size_t Size, Count;
        uint32_t Element;
        void *Data = nullptr;
        CheckPh(PhOnlineJitGetCudaTableData(Raw, &Data, &Size, &Element, &Count),
                "Chm01 Assigned");
        std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
            Owner(Data, PhOnlineJitFreeCudaTableData);
        Require(std::memcmp(&D.Flags, &Flags, sizeof(Flags)) == 0 &&
                D.Info.HashFunctionId == Hash &&
                D.Info.NumberOfKeys == Build.size() && Size == Count * Element &&
                D.SecondOffset == D.Info.HashMask + 1 && Count == 2 * D.SecondOffset &&
                D.Info.AssignedElementSizeInBytes == Element &&
                (Element == 4 || (Element == 2 && Count <= 65536)),
                "Invalid Chm01 bank layout");
        Width = Element * 8;

        Keys Tags(Build.size());
        std::vector<Book> Books(Build.size(), Miss);
        for (Book Id = 0; Id < Input.size(); ++Id) {
            Book Slot;
            CheckPh(PhOnlineJitIndex32(Raw, Input[Id], &Slot), "Chm01 index");
            Require(Slot < Books.size() && Books[Slot] == Miss, "Chm01 collision");
            Tags[Slot] = Build[Id];
            Books[Slot] = Id;
        }

        // Keep the entire directory in one access policy window.
        Bytes = Size + Build.size() * (sizeof(Key) + sizeof(Book));
        Storage = std::make_unique<Buffer<uint8_t>>(Bytes);
        Base = Storage->Data;
        auto *KeysAt = reinterpret_cast<Key *>(Storage->Data + Size);
        auto *IdsAt = reinterpret_cast<Book *>(KeysAt + Build.size());
        Storage->Upload(static_cast<const uint8_t *>(Data), Size);
        CHECK_CUDA(cudaMemcpy(KeysAt, Tags.data(), Tags.size() * sizeof(Key),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(IdsAt, Books.data(), Books.size() * sizeof(Book),
                              cudaMemcpyHostToDevice));
        View = {Base, KeysAt, IdsAt, D.Info, Options};
    }
};

} // namespace hft

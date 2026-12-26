// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common.cuh"
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace hft {

using Stage = ph::staging;
using PackedMap = ph::static_perfect_map_ref<Key, Book, Stage::none, true>;
using Entry = PackedMap::Entry;
static_assert(sizeof(Entry) == 16 && alignof(Entry) == 16);

__host__ __device__ inline uint16_t Fingerprint(Key Value)
{
    return uint16_t(((Value ^ (Value >> 31)) * 0xa0761d6478bd642fULL) >> 48);
}

// Export the device solve once. The CPU control and every GPU layout below
// use identical seeds, pilot bytes, remaps and slot-to-book permutations.
struct Snapshot {
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor{};
    std::vector<uint32_t> Image;
    ph::static_mphf_ref<Key> Index{};

    explicit Snapshot(const Keys &Build)
    {
        Buffer<Key> Input(Build.size());
        Input.Upload(Build.data(), Build.size());
        PH_ONLINE_JIT_CUDA_TABLE *Handle = nullptr;
        CheckPh(PhOnlineJitCreateTableFromDeviceKeys64Ex(
            Input.Data, Build.size(), nullptr, &Handle), "solve CompactPilot");
        auto Release = [](auto *Table) { PhOnlineJitReleaseCudaTable(Table, nullptr); };
        std::unique_ptr<PH_ONLINE_JIT_CUDA_TABLE, decltype(Release)> Owner(Handle, Release);
        PH_ONLINE_JIT_CUDA_DEVICE_TABLE Table{};
        Table.SizeOfStruct = sizeof(Table);
        CheckPh(PhOnlineJitGetCudaDeviceTable(Handle, &Table), "export device table");
        Descriptor = Table.Descriptor;
        const size_t Bytes = Descriptor.TableDataSizeInBytes;
        Image.resize((Bytes + 3) / 4);
        CHECK_CUDA(cudaMemcpy(Image.data(), Table.TableData, Bytes, cudaMemcpyDeviceToHost));
        Require(decltype(Index)::make(Index, Descriptor, Image.data()) &&
                Index.Count == Build.size(), "invalid CompactPilot image");
        for (unsigned I = 0; I < Descriptor.RemapCount; ++I) {
            Require(Image[I] < Index.Count, "invalid remap");
        }
        CheckPh(PhOnlineJitReleaseCudaTable(Owner.release(), nullptr), "free solve");
    }

    // Scalar InlinePacked calculation from the CPU ticker example.
    static Book Scale(Book X, Book N) { return Book((Key(X) * N) >> 32); }

    static Key Fold(Key X, Key Y)
    {
#if defined(_MSC_VER) && defined(_M_X64)
        Key High;
        Key Low = _umul128(X, Y, &High);
        return Low ^ High;
#elif defined(_MSC_VER) && defined(_M_ARM64)
        return (X * Y) ^ __umulh(X, Y);
#else
        const auto Product = static_cast<unsigned __int128>(X) * Y;
        return Key(Product) ^ Key(Product >> 64);
#endif
    }

    Book Slot(Key Value) const
    {
        Key X = Value ^ Index.Seed;
        X = (X ^ (X >> 30)) * 0xbf58476d1ce4e5b9ULL;
        X = (X ^ (X >> 27)) * 0x94d049bb133111ebULL;
        X ^= X >> 31;
        const Key Product = (X >> 32) * Index.NumParts;
        const Book Part = Book(Product >> 32);
        const Book R = Book(Product);
        const Book Square = Scale(R, R);
        const Book Skew = Square - (Square >> 2) + (R >> 2);
        const auto Bucket = size_t(Part) * Index.BucketsPerPart +
                            Scale(Skew, Index.BucketsPerPart);
        Key C = (Key(Index.Pilots[Bucket]) + 1) * 0x9e3779b97f4a7c15ULL;
        C = ((C ^ (C >> 30)) * 0xbf58476d1ce4e5b9ULL) | 1;
        const Key V = Fold(X ^ C, C);
        const Key Id = Key(Part) * Index.SlotsPerPart +
                       Scale(Book(V) ^ Book(V >> 32), Index.SlotsPerPart);
        return Id < Index.Count ? Book(Id) : Index.Remap[Id - Index.Count];
    }
};

// One contiguous allocation per layout so the L2 window can cover the
// entire directory. Keep the aligned columns first and the byte image last.
struct DirectoryImage {
    size_t Bytes;
    Buffer<uint8_t> Storage;
    ph::static_mphf_ref<Key> Index{};

    DirectoryImage(const Snapshot &Solve, size_t Payload)
        : Bytes(Payload + Solve.Descriptor.TableDataSizeInBytes), Storage(Bytes)
    {
        auto *Data = Storage.Data + Payload;
        CHECK_CUDA(cudaMemcpy(Data, Solve.Image.data(),
                              Solve.Descriptor.TableDataSizeInBytes, cudaMemcpyHostToDevice));
        Require(decltype(Index)::make(Index, Solve.Descriptor, Data), "bad device index");
    }
};

struct Pilot {
    Snapshot Solve;
    std::vector<Entry> Entries;
    DirectoryImage Packed;
    PackedMap Map;

    explicit Pilot(const Keys &Build)
        : Solve(Build), Entries(Build.size(), Entry{0, Miss}),
          Packed(Solve, Build.size() * sizeof(Entry)),
          Map{Packed.Index, reinterpret_cast<const Entry *>(Packed.Storage.Data)}
    {
        for (Book Id = 0; Id < Build.size(); ++Id) {
            auto &Item = Entries[Solve.Slot(Build[Id])];
            Require(Item.Second == Miss && Build[Id] && Build[Id] != UINT64_MAX,
                    "duplicate slot or reserved key");
            Item = {Build[Id], Id};
        }
        Packed.Storage.Upload(reinterpret_cast<const uint8_t *>(Entries.data()),
                              Entries.size() * sizeof(Entry));
    }

    Book Host(Key Value) const
    {
        const Entry &Item = Entries[Solve.Slot(Value)];
        return Item.First == Value ? Item.Second : Miss;
    }
};

enum class Layout { Packed, Split, Tag8, Tag16 };

template<Layout Kind>
struct PilotView {
    ph::static_mphf_ref<Key> Index;
    const void *Records;
    const Book *Books;
    const void *Tags;

    template<Stage Mode>
    __device__ void Tile(ph::static_mphf_ref<Key, Mode> Local,
                         const Key (&Input)[4], Book (&Output)[4]) const
    {
        Book Slots[4];
        Local.template lookup_tile<4>(Input, Slots);
#pragma unroll
        for (unsigned I = 0; I < 4; ++I) {
            const auto Pos = Slots[I];
            const auto Value = Input[I];
            Output[I] = Miss;
            if (Pos >= Local.Count) {
                continue;
            }
            if constexpr (Kind == Layout::Packed) {
                // The SDK's scalar try_get can split unequal field widths.
                // Load the aligned key, ID and padding in one instruction.
                const ph::static_perfect_map_ref<Key, Book, Mode, true> Map{
                    Local, static_cast<const Entry *>(Records)};
                Key Stored, Payload;
                asm("ld.global.v2.u64 {%0, %1}, [%2];"
                    : "=l"(Stored), "=l"(Payload) : "l"(Map.Entries + Pos) : "memory");
                Output[I] = Stored == Value ? Book(Payload) : Miss;
            } else {
                if constexpr (Kind == Layout::Tag8) {
                    if (static_cast<const uint8_t *>(Tags)[Pos] != (Fingerprint(Value) >> 8)) {
                        continue;
                    }
                } else if constexpr (Kind == Layout::Tag16) {
                    if (static_cast<const uint16_t *>(Tags)[Pos] != Fingerprint(Value)) {
                        continue;
                    }
                }
                const ph::device_view<Key, Mode> View{Local, static_cast<const Key *>(Records)};
                if (View.OrderedKeys[Pos] == Value) {
                    Output[I] = Books[Pos];
                }
            }
        }
    }
};

template<Layout Kind>
struct SplitImage : DirectoryImage {
    static constexpr size_t TagBytes = Kind == Layout::Tag8 ? 1 : Kind == Layout::Tag16 ? 2 : 0;
    PilotView<Kind> View{};

    explicit SplitImage(const Pilot &A)
        : DirectoryImage(A.Solve, A.Entries.size() * (12 + TagBytes))
    {
        const auto Count = A.Entries.size();
        auto *Ordered = reinterpret_cast<Key *>(Storage.Data);
        auto *Books = reinterpret_cast<Book *>(Ordered + Count);
        auto *Tags = Books + Count;
        View = {Index, Ordered, Books, Tags};
        Keys Values(Count);
        std::vector<Book> Ids(Count);
        using Tag = std::conditional_t<TagBytes == 1, uint8_t, uint16_t>;
        std::vector<Tag> Filter(TagBytes ? Count : 0);
        for (Book I = 0; I < Count; ++I) {
            Values[I] = A.Entries[I].First;
            Ids[I] = A.Entries[I].Second;
            if constexpr (TagBytes != 0) {
                Filter[I] = Tag(Fingerprint(Values[I]) >> (16 - 8 * TagBytes));
            }
        }
        CHECK_CUDA(cudaMemcpy(Ordered, Values.data(), Count * 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(Books, Ids.data(), Count * 4, cudaMemcpyHostToDevice));
        if constexpr (TagBytes != 0) {
            CHECK_CUDA(cudaMemcpy(Tags, Filter.data(), Count * TagBytes, cudaMemcpyHostToDevice));
        }
    }
};

void ReportPackets(const char *Method, const char *Mode, unsigned Width,
                   std::vector<uint64_t> LatenciesNs, size_t PeakOutstanding = 1,
                   size_t BackpressuredPackets = 0);

} // namespace hft

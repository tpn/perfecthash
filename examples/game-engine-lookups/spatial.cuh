// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "scene.cuh"
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>

namespace game {

struct Shard {
    Row Base, Count, Offset, Second, Half;
    Row Seeds[5];
};

struct Chm {
    const Shard *Directory;
    const Row *Assigned;
    const Key *Keys;
    const Row *Values;

    // FastRange bipartite MultiplyXorShiftMultiplyRX, 32-bit assignments.
    __device__ Row Find(Key K) const
    {
        const Shard S = Directory[K >> 32];
        if (!S.Count) {
            return Miss;
        }
        const auto *Seed = S.Seeds;
        Row A = Row(K) * Seed[0];
        Row B = Row(K) * Seed[1];
        A = (A ^ (A >> ((Seed[2] >> 8) & 31))) * Seed[3];
        B = (B ^ (B >> ((Seed[2] >> 16) & 31))) * Seed[4];
        const Row X = S.Offset + __umulhi(A, S.Half);
        const Row Y = S.Second + __umulhi(B, S.Half);
        const Row Slot = Assigned[X] + Assigned[Y];
        return Slot < S.Count && Keys[S.Base + Slot] == K
            ? Values[S.Base + Slot] : Miss;
    }
};

struct Graph {
    std::vector<Shard> Shards{16};
    std::vector<Row> Assigned;
    uint64_t CookNs;

    Graph(const Scene &S, const std::string &File)
    {
        std::ifstream Source(S.Root / File, std::ios::binary);
        Row Dim, Count;
        Read(Source, &Dim, 1);
        Read(Source, &Count, 1);
        Read(Source, &CookNs, 1);
        if (Dim != S.Dim || Count != S.Keys.size() || !CookNs) {
            throw std::runtime_error("invalid graph header");
        }
        Row Base = 0;
        for (Row I = 0; I < Shards.size(); ++I) {
            auto &Part = Shards[I];
            Row Size;
            Read(Source, &Part.Count, 1);
            Read(Source, &Size, 1);
            Read(Source, Part.Seeds, 5);
            if (Part.Count > Count - Base || Size % 32 ||
                Size > 3 * Part.Count + 128 || bool(Part.Count) != bool(Size) ||
                (Part.Count && (S.Keys[Base] >> 32 != I ||
                 S.Keys[Base + Part.Count - 1] >> 32 != I))) {
                throw std::runtime_error("invalid graph shard");
            }
            Part.Base = Base;
            Part.Half = Size / 2;
            Part.Offset = Row(Assigned.size());
            Part.Second = Part.Offset + Part.Half;
            if (Size) {
                Assigned.resize(Assigned.size() + Size);
                Read(Source, Assigned.data() + Part.Offset, Size);
            }
            Base += Part.Count;
        }
        if (Base != Count) {
            throw std::runtime_error("missing graph shard");
        }
    }

    // Keep the solved endpoints unchanged. Move Bank 2 to the +33 line
    // residue from #192 by padding instead of changing the hash range.
    void Skew()
    {
        constexpr Row Page = 4096 / sizeof(Row);
        constexpr Row Residue = 33 * 64 / sizeof(Row);
        std::vector<Row> Padded;
        Padded.reserve(Assigned.size() + Shards.size() * Page);
        for (auto &Part : Shards) {
            if (!Part.Count) {
                continue;
            }
            const auto First = Assigned.begin() + Part.Offset;
            const auto Second = First + Part.Half;
            Part.Offset = Row(Padded.size());
            Padded.insert(Padded.end(), First, Second);
            if (Part.Half > 4096) {
                const Row Gap = (Residue + Page - Part.Half % Page) % Page;
                Padded.resize(Padded.size() + Gap);
            }
            Part.Second = Row(Padded.size());
            Padded.insert(Padded.end(), Second, Second + Part.Half);
        }
        Assigned.swap(Padded);
    }
};

// Three sparse radix levels over Morton codes. Group four octree levels
// per access. Each leaf mask has a base rank in the dense payload array.
struct Leaf {
    Row Mask, Base;
};

struct Tree {
    const Row *Nodes;
    const Leaf *Leaves;
    const Row *Values;

    __device__ Row Find(Key K) const
    {
        const Row Node = Nodes[K >> 24];
        if (!Node) {
            return Miss;
        }
        const Row Page = Nodes[Node + ((K >> 12) & 4095)];
        if (!Page) {
            return Miss;
        }
        const Leaf Word = Leaves[Page + ((K >> 5) & 127)];
        const Row Bit = 1u << (K & 31);
        return Word.Mask & Bit ?
            Values[Word.Base + __popc(Word.Mask & (Bit - 1))] : Miss;
    }
};

struct TreeBuilder {
    std::vector<Row> Nodes = std::vector<Row>(4096);
    std::vector<Leaf> Leaves = std::vector<Leaf>(1);

    explicit TreeBuilder(const std::vector<Key> &Keys)
    {
        for (Row I = 0; I < Keys.size(); ++I) {
            const Key K = Keys[I];
            const Row Root = Row(K >> 24);
            if (!Nodes[Root]) {
                Nodes[Root] = Row(Nodes.size());
                Nodes.resize(Nodes.size() + 4096);
            }
            auto &Page = Nodes[Nodes[Root] + ((K >> 12) & 4095)];
            if (!Page) {
                Page = Row(Leaves.size());
                Leaves.resize(Leaves.size() + 128);
            }
            auto &Word = Leaves[Page + ((K >> 5) & 127)];
            if (!Word.Mask) {
                Word.Base = I;
            }
            Word.Mask |= 1u << (K & 31);
        }
    }
};

__host__ __device__ inline Row Compact(Key K)
{
    Key X = K & 0x1249249249249249ULL;
    X = (X ^ (X >> 2)) & 0x10c30c30c30c30c3ULL;
    X = (X ^ (X >> 4)) & 0x100f00f00f00f00fULL;
    X = (X ^ (X >> 8)) & 0x1f0000ff0000ffULL;
    return Row((X ^ (X >> 16)) & 4095);
}

// Single-resolution prime-XOR grid. Collisions overwrite older values.
struct Grid {
    const Row *Values;
    Row Mask;

    __host__ __device__ static Row Hash(Key K)
    {
        return Compact(K) ^ Compact(K >> 1) * 2654435761u ^
               Compact(K >> 2) * 805459861u;
    }

    __device__ Row Find(Key K) const { return Values[Hash(K) & Mask]; }
};

using Index = perfecthash::cuda::static_mphf_ref<Key>;

__device__ inline uint16_t Tag(Key K)
{
    return uint16_t((K * 0x9e3779b97f4a7c15ULL) >> 48);
}

__global__ void Pack(Index Slots, const Key *Keys, Key *Entries,
                     uint16_t *Tags)
{
    const Row I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I < Slots.Count) {
        const Key K = Keys[I];
        const Row Slot = Slots.lookup(K);
        Entries[Slot] = K | (Key(Payload(I)) << 36);
        if (Tags) {
            Tags[Slot] = Tag(K);
        }
    }
}

struct Pilot {
    Index Slots;
    const Key *Entries;
    const uint16_t *Tags;

    __device__ Row Find(Key K) const
    {
        const Row Slot = Slots.lookup(K);
        if (Slot >= Slots.Count || (Tags && Tags[Slot] != Tag(K))) {
            return Miss;
        }
        const Key Entry = Entries[Slot];
        return (Entry & KeyMask) == K ? Row(Entry >> 36) : Miss;
    }
};

struct Split {
    perfecthash::cuda::device_view<Key> View;
    const Row *Rows;
    const Row *Values;

    __device__ Row Find(Key K) const
    {
        const Row Slot = View.find(K);
        return Slot == Miss ? Miss : Values[Rows[Slot]];
    }
};

struct Owner {
    PH_ONLINE_JIT_CUDA_TABLE *Handle = nullptr;

    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Table{};

    Owner() = default;
    Owner(const Owner &) = delete;
    Owner &operator=(const Owner &) = delete;

    static void Verify(int32_t Status)
    {
        if (Status) {
            throw std::runtime_error("device table status " + std::to_string(Status));
        }
    }

    Index Build(const Key *Keys, Row Count, bool Ordered = false)
    {
        PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Options{};
        Options.SizeOfStruct = sizeof(Options);
        Options.BaseSeed = 11;
        if (Ordered) {
            Options.Flags = PH_ONLINE_JIT_CUDA_BUILD_ORDERED_KEYS |
                            PH_ONLINE_JIT_CUDA_BUILD_SLOT_TO_ROW_ID;
        }
        Verify(PhOnlineJitCreateTableFromDeviceKeys64Ex(
            Keys, Count, &Options, &Handle));
        Table.SizeOfStruct = sizeof(Table);
        Verify(PhOnlineJitGetCudaDeviceTable(Handle, &Table));
        Index Slots{};
        if (!Index::make(Slots, Table)) {
            throw std::runtime_error("invalid device table");
        }
        return Slots;
    }

    void Release()
    {
        const auto Status = PhOnlineJitReleaseCudaTable(Handle, nullptr);
        if (!Status || Status == PH_ONLINE_JIT_CUDA_E_RELEASE) {
            Handle = nullptr;
        }
        Verify(Status);
    }

    ~Owner() { PhOnlineJitReleaseCudaTable(Handle, nullptr); }
};

} // namespace game

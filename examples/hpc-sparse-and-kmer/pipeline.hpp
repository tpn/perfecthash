// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "bench.hpp"
#include <memory>
#include <type_traits>
#include <omp.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace hpc {

inline void Prefetch(const void *Address)
{
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(Address, 0, 3);
#elif defined(_MSC_VER) && defined(_M_X64)
    _mm_prefetch(static_cast<const char *>(Address), _MM_HINT_T0);
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __prefetch(Address);
#else
    (void)Address;
#endif
}

inline Key FoldProduct(Key A, Key B)
{
#if defined(__SIZEOF_INT128__)
    const auto Product = static_cast<unsigned __int128>(A) * B;
    return Key(Product) ^ Key(Product >> 64);
#elif defined(_MSC_VER) && defined(_M_X64)
    Key High;
    const Key Low = _umul128(A, B, &High);
    return Low ^ High;
#elif defined(_MSC_VER) && defined(_M_ARM64)
    return (A * B) ^ __umulh(A, B);
#else
    const Key X = (A >> 32) * Row(B);
    const Key Y = Key(Row(A)) * (B >> 32);
    const Key Carry = ((Key(Row(A)) * Row(B) >> 32) + Row(X) + Row(Y)) >> 32;
    return (A * B) ^ ((A >> 32) * (B >> 32) + (X >> 32) + (Y >> 32) + Carry);
#endif
}

// Same SplitMix, quadratic skew and multiply-fold as PilotMphf.c.
// The public snapshot API returns an owned host copy even in a CPU-only SDK.
class PilotIndex {
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
        Data{nullptr, PhOnlineJitFreeCudaTableData};
    const uint8_t *Pilots;
    Key Seed;
    Row Count, Parts, Buckets, Slots;

    Row Remap(Row I) const
    {
        // The export stores little-endian words, followed by pilot bytes.
        const auto *P = static_cast<const uint8_t *>(Data.get()) + size_t(I)*4;
        return Row(P[0]) | Row(P[1]) << 8 | Row(P[2]) << 16 | Row(P[3]) << 24;
    }

public:
    explicit PilotIndex(PH_ONLINE_JIT_TABLE *Table, size_t N)
    {
        PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
        D.SizeOfStruct = sizeof(D);
        Check(PhOnlineJitGetCudaTableDescriptor(Table, &D));
        const auto &Info = D.Info;
        const Key TotalBuckets = Key(D.NumParts) * Info.HashMask;
        const Key TotalSlots = Key(D.NumParts) * D.SlotsPerPart;
        Require(D.Flags == PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT &&
                D.HashAbiVersion == PH_ONLINE_JIT_HASH_ABI_VERSION &&
                Info.OriginalKeySizeInBytes == sizeof(Key) &&
                N && N == Info.NumberOfKeys && TotalSlots <= UINT32_MAX &&
                TotalSlots == Key(N) + D.RemapCount &&
                TotalBuckets && TotalBuckets <= UINT32_MAX,
                "unsupported CompactPilot shape");
        size_t Bytes = 0;
        void *Copy = nullptr;
        Check(PhOnlineJitGetCudaTableData(Table, &Copy, &Bytes, nullptr, nullptr));
        Data.reset(Copy);
        Require(Copy && Bytes == D.TableDataSizeInBytes &&
                Bytes == TotalBuckets + Key(D.RemapCount)*4,
                "invalid CompactPilot snapshot");
        Count = Row(N);
        Parts = D.NumParts;
        Buckets = Info.HashMask;
        Slots = D.SlotsPerPart;
        Seed = Key(Info.Seed2) << 32 | Info.Seed1;
        Pilots = static_cast<const uint8_t *>(Copy) + size_t(D.RemapCount)*4;
        // Misses can reach unused overflow slots. Check every target once
        // before even forming a prefetch address in the timed loop.
        for (Row I = 0; I < D.RemapCount; ++I) {
            Require(Remap(I) < Count, "invalid CompactPilot remap");
        }
    }

    struct Pending {
        Key Hash;
        Row Bucket, Base;
    };

    Pending Locate(Key Value) const
    {
        Key X = Value ^ Seed;
        X = (X ^ (X >> 30)) * 0xbf58476d1ce4e5b9ULL;
        X = (X ^ (X >> 27)) * 0x94d049bb133111ebULL;
        X ^= X >> 31;
        const Key Product = (X >> 32) * Parts;
        const Row Part = Row(Product >> 32);
        const Row Rem = Row(Product);
        const Row Square = Row((Key(Rem) * Rem) >> 32);
        const Row Skew = Square - (Square >> 2) + (Rem >> 2);
        const Row Bucket = Part * Buckets + Row((Key(Skew) * Buckets) >> 32);
        return {X, Bucket, Part * Slots};
    }

    Row Resolve(Pending P) const
    {
        Key C = (Key(Pilots[P.Bucket]) + 1) * 0x9e3779b97f4a7c15ULL;
        C = ((C ^ (C >> 30)) * 0xbf58476d1ce4e5b9ULL) | 1;
        const Key Fold = FoldProduct(P.Hash ^ C, C);
        const Row Mix = Row(Fold >> 32) ^ Row(Fold);
        const Row Slot = P.Base + Row((Key(Mix) * Slots) >> 32);
        return Slot < Count ? Slot : Remap(Slot - Count);
    }

    template<size_t D, class Layout>
    void Probe(const Key *Input, size_t N, Row *Output, Layout Entries) const
    {
        if constexpr (D == 0) {
            for (size_t I = 0; I < N; ++I) {
                Output[I] = Entries.Find(Resolve(Locate(Input[I])), Input[I]);
            }
        } else {
            static_assert((D & (D-1)) == 0);
            Pending First[D];
            Row Second[D];
            // At step I, retire I-2D and resolve I-D before reusing
            // their ring cells. Each worker fills and drains its own slice.
            for (size_t I = 0; I < N + 2*D; ++I) {
                const size_t J = I & (D-1);
                if (I >= 2*D) {
                    Output[I-2*D] = Entries.Find(Second[J], Input[I-2*D]);
                }
                if (I >= D && I < N + D) {
                    Second[J] = Resolve(First[J]);
                    Entries.Warm(Second[J]);
                }
                if (I < N) {
                    First[J] = Locate(Input[I]);
                    Prefetch(Pilots + First[J].Bucket);
                }
            }
        }
    }
};

struct Split {
    const Key *Keys;
    const Row *Rows;

    void Warm(Row S) const { Prefetch(Keys + S); Prefetch(Rows + S); }
    Row Find(Row S, Key K) const { return Keys[S] == K ? Rows[S] : Miss; }
};

struct alignas(16) Entry {
    Key Value;
    Row Ordinal;
};
static_assert(sizeof(Entry) == 16);

struct Packed {
    const Entry *Entries;

    void Warm(Row S) const { Prefetch(Entries + S); }
    Row Find(Row S, Key K) const
    {
        return Entries[S].Value == K ? Entries[S].Ordinal : Miss;
    }
};

// The product can exceed 32 bits even if every slice fits in size_t.
// Count is at most 600M and Workers is a positive OpenMP team size.
constexpr size_t SliceBoundary(size_t Count, size_t Worker, size_t Workers)
{
    return size_t(uint64_t(Count) * Worker / Workers);
}
static_assert(SliceBoundary(70000000, 62, 64) == 67812500);

template<class Layout>
void Sweep(const Run &B, const PilotIndex &Index, Sample S, Layout Entries,
           std::vector<Row> &Out)
{
    const auto &W = B.W;
    const auto Measure = [&](auto Distance) {
        constexpr size_t D = decltype(Distance)::value;
        Sample Case = S;
        Case.Method += "-" + std::to_string(D);
        // The previous method leaves correct results in Out. Poison every
        // element, including expected misses, before validating a new path.
        for (size_t I = 0; I < Out.size(); ++I) {
            Out[I] = ~W.Expected[I];
        }
        B.Measure(Case, [&] {
#pragma omp parallel
            {
                const size_t Worker = omp_get_thread_num();
                const size_t Workers = omp_get_num_threads();
                const auto First = SliceBoundary(Out.size(), Worker, Workers);
                const auto Last = SliceBoundary(Out.size(), Worker+1, Workers);
                Index.Probe<D>(W.Probes.data()+First, Last-First,
                               Out.data()+First, Entries);
            }
        }, [&] { Require(Out == W.Expected, "pipeline output mismatch"); });
    };
    Measure(std::integral_constant<size_t, 0>{});
    Measure(std::integral_constant<size_t, 8>{});
    Measure(std::integral_constant<size_t, 16>{});
    Measure(std::integral_constant<size_t, 32>{});
    Measure(std::integral_constant<size_t, 64>{});
}

} // namespace hpc

// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace persistent {

using Key = uint64_t;
using Row = uint32_t;
constexpr Row Miss = UINT32_MAX;

inline void Require(bool Ok, const char *Message)
{
    if (!Ok) {
        throw std::runtime_error(Message);
    }
}

template<class T>
inline T Read(const uint8_t *Bytes)
{
    T Value;
    std::memcpy(&Value, Bytes, sizeof(Value));
    return Value;
}

// The fixed-width fields have no gaps. Never serialize SDK structs or pointers.
struct Header {
    char Magic[8] = {'P','H','D','I','C','T','6','4'};
    uint32_t Version = 1;
    uint32_t Endian = 0x01020304;
    uint32_t HashAbi = 2;
    uint32_t Count, Parts, Buckets, Slots, Remaps;
    uint64_t Seed, Bytes, Checksum = 0;
};
static_assert(sizeof(Header) == 64 && sizeof(size_t) == 8);
static_assert(PH_ONLINE_JIT_HASH_ABI_VERSION == 2);

// Detect accidental header damage without faulting in the arrays. The
// columnar binding separately covers the entire file with SHA-256.
inline uint64_t Checksum(const Header &H)
{
    uint64_t Sum = 14695981039346656037ULL;
    const auto *Bytes = reinterpret_cast<const unsigned char *>(&H);
    for (size_t I = 0; I < offsetof(Header, Checksum); ++I) {
        Sum = (Sum ^ Bytes[I]) * 1099511628211ULL;
    }
    return Sum;
}

inline void CheckHost()
{
    const uint32_t One = 1;
    Require(*reinterpret_cast<const unsigned char *>(&One) == 1,
            "Expected a little-endian host");
}

inline size_t Align(size_t Bytes, size_t Alignment)
{
    return (Bytes + Alignment - 1) & ~(Alignment - 1);
}

struct Layout {
    size_t Packed, Keys, Rows, Total;

    explicit Layout(const Header &H)
    {
        const uint64_t Pilots = uint64_t(H.Parts) * H.Buckets;
        Require(H.Count && Pilots && Pilots <= UINT32_MAX &&
                uint64_t(H.Parts) * H.Slots == uint64_t(H.Count) + H.Remaps,
                "Invalid CompactPilot geometry");
        // Each term below is bounded by a uint32 count times at most 8.
        Packed = 4ull * H.Remaps + Pilots;
        Keys = Align(sizeof(H) + Packed, 64);
        Rows = Align(Keys + 8ull * H.Count, 64);
        Total = Align(Rows + 4ull * H.Count, 4096);
    }
};

inline Header Parse(const uint8_t *Data, size_t Size, bool SlotsOnly = false)
{
    CheckHost();
    Require(Data && Size >= sizeof(Header), "Short header");
    const Header H = Read<Header>(Data);
    const char *Magic = SlotsOnly ? "PHSLOT64" : "PHDICT64";
    Require(!std::memcmp(H.Magic, Magic, 8) && H.Version == 1 &&
            H.Endian == 0x01020304 && H.HashAbi == 2 && H.Checksum == Checksum(H),
            "Unsupported dictionary format");
    const Layout L(H);
    const size_t Expected = SlotsOnly ? sizeof(H) + L.Packed : L.Total;
    Require(H.Bytes == Size && Expected == Size, "Invalid file size");
    return H;
}

// Borrow a validated, immutable image. All CPU reads tolerate unaligned data.
struct PilotView {
    const uint8_t *Base;
    Header H;

    PilotView(const uint8_t *Data, size_t Size, bool SlotsOnly)
        : Base(Data), H(Parse(Data, Size, SlotsOnly)) {}

    // Same arithmetic as static_mphf_ref::lookup_tile, including the high
    // half of the product. The candidate is meaningful only for known keys.
    Row Candidate(Key Input) const
    {
        uint64_t X = Input ^ H.Seed;
        X = (X ^ (X >> 30)) * 0xbf58476d1ce4e5b9ULL;
        X = (X ^ (X >> 27)) * 0x94d049bb133111ebULL;
        X ^= X >> 31;
        const uint64_t Product = (X >> 32) * H.Parts;
        const uint32_t Part = Product >> 32;
        const uint32_t Rem = uint32_t(Product);
        const uint32_t Square = (uint64_t(Rem) * Rem) >> 32;
        const uint32_t Skew = Square - (Square >> 2) + (Rem >> 2);
        const size_t Bucket = size_t(Part) * H.Buckets +
                              ((uint64_t(Skew) * H.Buckets) >> 32);
        const auto *Table = Base + sizeof(Header);
        const auto Pilot = Table[4ull * H.Remaps + Bucket];
        uint64_t C = (uint64_t(Pilot) + 1) * 0x9e3779b97f4a7c15ULL;
        C = ((C ^ (C >> 30)) * 0xbf58476d1ce4e5b9ULL) | 1;
#if defined(_MSC_VER) && defined(_M_X64)
        uint64_t High;
        const auto Low = _umul128(X ^ C, C, &High);
        const uint64_t Fold = Low ^ High;
#elif defined(_MSC_VER) && defined(_M_ARM64)
        const uint64_t Fold = ((X ^ C) * C) ^ __umulh(X ^ C, C);
#else
        const auto Wide = __uint128_t(X ^ C) * C;
        const uint64_t Fold = uint64_t(Wide) ^ uint64_t(Wide >> 64);
#endif
        const uint32_t Mix = uint32_t(Fold) ^ uint32_t(Fold >> 32);
        const uint64_t Slot = uint64_t(Part) * H.Slots +
                              ((uint64_t(Mix) * H.Slots) >> 32);
        return Slot < H.Count ? Row(Slot) :
               Read<Row>(Table + 4 * (Slot - H.Count));
    }
};

struct View : PilotView {
    Layout L;

    View(const uint8_t *Data, size_t Size)
        : PilotView(Data, Size, false), L(H) {}

    Row Find(Key Input) const
    {
        const Row Slot = Candidate(Input);
        if (Slot >= H.Count ||
            Read<Key>(Base + L.Keys + 8ull * Slot) != Input) {
            return Miss;
        }
        const Row Id = Read<Row>(Base + L.Rows + 4ull * Slot);
        return Id < H.Count ? Id : Miss;
    }
};

} // namespace persistent

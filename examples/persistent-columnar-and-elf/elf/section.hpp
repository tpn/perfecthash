// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "build.hpp"
#include "gnu.hpp"
#include <PerfectHash/PhString.hpp>
#include <algorithm>
#include <map>
#include <optional>

namespace symbols {

using persistent::Key;
using persistent::Row;

struct SectionHeader {
    char Magic[8] = {'P','H','S','Y','M','6','4','\0'};
    Row Version = 1;
    Row Names, Lengths, Groups;
    uint64_t IndexBytes;
};
static_assert(sizeof(SectionHeader) == 32);

// PhString selects up to eight positions among the first and last 128
// bytes. A high bit selects distance from the right end of this length.
struct Selection {
    Row Length;
    uint8_t Count, Offset[8], Reserved[3];

    Key Project(const char *Name) const
    {
        Key Tag = 0;
        for (unsigned I = 0; I < Count; ++I) {
            const unsigned Code = Offset[I];
            const size_t Pos = Code < 128 ? Code : Length - 1 - (Code & 127);
            Tag = (Tag << 8) | static_cast<unsigned char>(Name[Pos]);
        }
        return Tag ^ (Key(Length) * 0x9e3779b97f4a7c15ULL);
    }
};
static_assert(sizeof(Selection) == 16);

// A scope-wide sample keeps most unsuccessful probes out of the
// per-object length directory. Both bits use the same 64-bit word.
struct Filter {
    uint32_t Word;
    Key Bits;

    Filter(const char *Name, size_t N)
    {
        const auto *Bytes = reinterpret_cast<const uint8_t *>(Name);
        Key X = 0;
        if (N < 8) {
            std::memcpy(&X, Bytes, N);
        } else {
            X = Read<Key>(Bytes) * 0xbf58476d1ce4e5b9ULL;
            X ^= Read<Key>(Bytes + (N - 8) / 2) * 0x94d049bb133111ebULL;
            X ^= Read<Key>(Bytes + N - 8);
        }
        X ^= N * 0x9e3779b97f4a7c15ULL;
        X = (X ^ (X >> 30)) * 0xbf58476d1ce4e5b9ULL;
        X = (X ^ (X >> 27)) * 0x94d049bb133111ebULL;
        X ^= X >> 31;
        Word = uint32_t(X >> 32);
        Bits = (1ull << (X & 63)) | (1ull << ((X >> 6) & 63));
    }

    size_t Bucket(size_t Words) const { return (Words * Word) >> 32; }
};

struct Geometry {
    size_t Words, Lengths, Starts, Ids, Index;

    explicit Geometry(const SectionHeader &H)
        : Words((size_t(H.Names) + 3) / 4),
          Lengths(sizeof(H) + Words * sizeof(Key)),
          Starts(Lengths + size_t(H.Lengths) * sizeof(Selection)),
          Ids(Starts + (size_t(H.Groups) + 1) * sizeof(Row)),
          Index(persistent::Align(Ids + size_t(H.Names) * sizeof(Row), 64)) {}
};

// All offsets are relative to the section. Use memcpy loads even when the
// ELF writer gives a non-allocated section only one-byte file alignment.
class Section {
    const Object &Dso;
    const uint8_t *Base;
    SectionHeader H;
    Geometry Layout;
    std::optional<persistent::PilotView> Index;

    Selection At(size_t I) const
    {
        return Read<Selection>(Base + Layout.Lengths + sizeof(Selection) * I);
    }

    Row Start(size_t I) const
    {
        return Read<Row>(Base + Layout.Starts + sizeof(Row) * I);
    }

public:
    Section(const Object &File, const uint8_t *Data, size_t Size)
        : Dso(File), Base(Data), H{}, Layout(H)
    {
        Require(Base && Size >= sizeof(H), "Missing or short .ph.hash");
        H = Read<SectionHeader>(Base);
        Layout = Geometry(H);
        Require(!std::memcmp(H.Magic, "PHSYM64", 8) && H.Version == 1 &&
                Layout.Index <= Size && H.IndexBytes == Size - Layout.Index &&
                H.Lengths <= H.Names && H.Groups <= H.Names &&
                bool(H.Lengths) == bool(H.Names) &&
                bool(H.Groups) == bool(H.Names) &&
                bool(H.IndexBytes) == bool(H.Groups), "Invalid .ph.hash header");
        if (H.Groups) {
            Index.emplace(Base + Layout.Index, H.IndexBytes, true);
            Require(Index->H.Count == H.Groups, "Wrong projection count");
        }
        for (size_t I = 0; I < H.Lengths; ++I) {
            const auto S = At(I);
            Require(S.Count <= 8 && S.Count <= S.Length &&
                    (!I || At(I - 1).Length < S.Length), "Invalid selection");
            for (unsigned J = 0; J < S.Count; ++J) {
                Require((S.Offset[J] & 127u) < S.Length, "Invalid byte offset");
            }
        }
        Require(!Start(0) && Start(H.Groups) == H.Names, "Bad group limits");
        for (size_t I = 0; I < H.Groups; ++I) {
            Require(Start(I) < Start(I + 1), "Invalid group range");
        }
    }

    explicit Section(const Object &File)
        : Section(File, File.PackedData(), File.PackedSize()) {}

    Row Count() const { return H.Names; }
    Row Groups() const { return H.Groups; }
    const Object &File() const { return Dso; }

    Row Find(const char *Name, size_t Length) const
    {
        return Find(Name, Length, Filter(Name, Length));
    }

    Row Find(const char *Name, size_t Length, const Filter &Test) const
    {
        if (!Layout.Words) {
            return 0;
        }
        const auto Word = Read<Key>(Base + sizeof(H) +
                                    sizeof(Key) * Test.Bucket(Layout.Words));
        if ((Word & Test.Bits) != Test.Bits) {
            return 0;
        }
        size_t Low = 0, High = H.Lengths;
        while (Low < High) {
            const size_t Mid = Low + (High - Low) / 2;
            const auto S = At(Mid);
            if (Length < S.Length) {
                High = Mid;
            } else if (Length > S.Length) {
                Low = Mid + 1;
            } else {
                const Row Id = Index->Candidate(S.Project(Name));
                if (Id >= H.Groups) {
                    return 0;
                }
                // Group members retain their lexicographic input order.
                // Bound the cost of names differing only in unsampled bytes.
                size_t Begin = Start(Id), End = Start(size_t(Id) + 1);
                while (Begin < End) {
                    const size_t Pos = Begin + (End - Begin) / 2;
                    const Row Symbol = Read<Row>(Base + Layout.Ids + 4 * Pos);
                    const int Order = Dso.Compare(Symbol, Name);
                    if (Order < 0) {
                        Begin = Pos + 1;
                    } else if (Order > 0) {
                        End = Pos;
                    } else {
                        return Symbol;
                    }
                }
                return 0;
            }
        }
        return 0;
    }

    // Bind the embedded index to this immutable object's full dynamic
    // symbol scan once, separately from the repeated lookup measurements.
    void Verify() const
    {
        const auto Exports = Dso.Exports();
        Require(Count() == Exports.size(), "Wrong export count");
        for (const auto &[Name, Id] : Exports) {
            const char *Key = Name.c_str();
            Require(Dso.Find(Key, Hash(Key)) == Id &&
                    Find(Key, Name.size()) == Id, "Wrong dynamic symbol");
        }
    }
};

inline std::vector<uint8_t> BuildSection(const Object &Dso)
{
    const auto Exports = Dso.Exports();
    std::vector<std::string_view> Names;
    for (const auto &Entry : Exports) {
        Names.emplace_back(Entry.first);
    }
    std::sort(Names.begin(), Names.end());
    const perfect_hash::PhString Owner(Names);
    std::map<size_t, Selection> Lengths;
    std::map<Key, std::vector<Row>> Groups;
    for (size_t I = 0; I < Names.size(); ++I) {
        const auto Name = Names[I];
        Require(Owner.Find(Name) == I, "PhString failed verification");
        const size_t N = Name.size();
        auto [It, Added] = Lengths.try_emplace(N, Selection{});
        auto &S = It->second;
        if (Added) {
            S.Length = Row(N);
            const auto Positions = Owner.Offsets(N);
            Require(Positions.size() <= 8, "Too many PhString offsets");
            for (auto Pos : Positions) {
                Require(Pos < N && (Pos < 128 || N - 1 - Pos < 128),
                        "Cannot encode PhString position");
                S.Offset[S.Count++] = uint8_t(Pos < 128 ? Pos : 128 + N - 1 - Pos);
            }
        }
        Groups[S.Project(Name.data())].push_back(Exports.at(std::string(Name)));
    }
    // The dynamic string table already supplies exact verification.
    // Put each group in pilot slot order and retain just the pilot image.
    std::vector<Key> Codes;
    for (const auto &Entry : Groups) {
        Codes.push_back(Entry.first);
    }
    std::vector<Row> Starts{0}, Ids;
    std::vector<uint8_t> Index;
    if (!Codes.empty()) {
        Index = persistent::Build(Codes);
        const persistent::View Full(Index.data(), Index.size());
        for (size_t Slot = 0; Slot < Codes.size(); ++Slot) {
            const auto Code = Read<Key>(Full.Base + Full.L.Keys + 8 * Slot);
            const auto &Members = Groups.at(Code);
            Ids.insert(Ids.end(), Members.begin(), Members.end());
            Starts.push_back(Row(Ids.size()));
        }
        auto Header = Full.H;
        std::memcpy(Header.Magic, "PHSLOT64", 8);
        Header.Bytes = sizeof(Header) + Full.L.Packed;
        Header.Checksum = persistent::Checksum(Header);
        Index.resize(Header.Bytes);
        std::memcpy(Index.data(), &Header, sizeof(Header));
    }
    SectionHeader H{};
    H.Names = Row(Names.size());
    H.Lengths = Row(Lengths.size());
    H.Groups = Row(Codes.size());
    H.IndexBytes = Index.size();
    const Geometry Layout(H);
    std::vector<uint8_t> Data(Layout.Index + Index.size());
    std::memcpy(Data.data(), &H, sizeof(H));
    std::vector<Key> Words(Layout.Words);
    for (const auto Name : Names) {
        const Filter Test(Name.data(), Name.size());
        Words[Test.Bucket(Layout.Words)] |= Test.Bits;
    }
    if (!Words.empty()) {
        std::memcpy(Data.data() + sizeof(H), Words.data(), Words.size() * 8);
    }
    size_t At = Layout.Lengths;
    for (const auto &Entry : Lengths) {
        std::memcpy(Data.data() + At, &Entry.second, sizeof(Selection));
        At += sizeof(Selection);
    }
    std::memcpy(Data.data() + Layout.Starts, Starts.data(), Starts.size() * 4);
    if (!Ids.empty()) {
        std::memcpy(Data.data() + Layout.Ids, Ids.data(), Ids.size() * 4);
        std::memcpy(Data.data() + Layout.Index, Index.data(), Index.size());
    }
    Section(Dso, Data.data(), Data.size()).Verify();
    return Data;
}

} // namespace symbols

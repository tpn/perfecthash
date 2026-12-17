// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "files.hpp"
#include <elf.h>
#include <string>
#include <unordered_map>

namespace symbols {

using persistent::Mapping;
using persistent::Read;
using persistent::Require;

// Two bytes per recurrence. Charge once for the entire search scope.
inline uint32_t Hash(const char *Name)
{
    const auto *P = reinterpret_cast<const unsigned char *>(Name);
    uint32_t H = 5381;
    while (P[0]) {
        if (!P[1]) {
            return H * 33 + P[0];
        }
        H = H * 1089 + (P[0] * 33 + P[1]);
        P += 2;
    }
    return H;
}

class Object {
    Mapping Image;
    Elf64_Ehdr Header;
    uint32_t Sections;
    const uint8_t *Bloom, *Buckets, *Chains, *Symbols;
    const uint8_t *Versions = nullptr;
    const char *Names;
    uint32_t Start, Count, NumBuckets, BloomMask, Shift;
    size_t ChainCount, HashBytes;
    const uint8_t *Packed = nullptr;
    size_t PackedBytes = 0;

    const uint8_t *At(size_t Offset, size_t Size) const
    {
        Require(Offset <= Image.Size && Size <= Image.Size - Offset,
                "Truncated ELF data");
        return Image.Data + Offset;
    }

    Elf64_Shdr Section(uint32_t I) const
    {
        Require(I < Sections, "Invalid section number");
        const auto *Table = At(Header.e_shoff,
                               size_t(Sections) * sizeof(Elf64_Shdr));
        return Read<Elf64_Shdr>(Table + sizeof(Elf64_Shdr) * I);
    }

    Elf64_Sym Symbol(uint32_t I) const
    {
        return Read<Elf64_Sym>(Symbols + sizeof(Elf64_Sym) * I);
    }

    bool Eligible(uint32_t I, const Elf64_Sym &S) const
    {
        const auto Binding = ELF64_ST_BIND(S.st_info);
        const auto Type = ELF64_ST_TYPE(S.st_info);
        const auto Visibility = ELF64_ST_VISIBILITY(S.st_other);
        return S.st_shndx != SHN_UNDEF &&
               (S.st_value || S.st_shndx == SHN_ABS || Type == STT_TLS) &&
               (Binding == STB_GLOBAL || Binding == STB_WEAK ||
                Binding == STB_GNU_UNIQUE) &&
               (Type == STT_NOTYPE || Type == STT_OBJECT || Type == STT_FUNC ||
                Type == STT_TLS || Type == STT_COMMON || Type == STT_GNU_IFUNC) &&
               (Visibility == STV_DEFAULT || Visibility == STV_PROTECTED) &&
               (!Versions || !(Read<uint16_t>(Versions + 2ull * I) & 0x8000));
    }

public:
    explicit Object(const char *Path)
        : Image(Path), Header(Read<Elf64_Ehdr>(At(0, sizeof(Elf64_Ehdr))))
    {
        // The mapping survives close. A large scope needs only one open
        // input at a time, even when it spans 150 shared objects.
        Image.CloseDescriptor();
        persistent::CheckHost();
        Require(!std::memcmp(Header.e_ident, ELFMAG, SELFMAG) &&
                Header.e_ident[EI_CLASS] == ELFCLASS64 &&
                Header.e_ident[EI_DATA] == ELFDATA2LSB &&
                Header.e_type == ET_DYN &&
                Header.e_shentsize == sizeof(Elf64_Shdr),
                "Expected ELF64 LE shared object with section headers");
        // ELF uses section zero to escape 16-bit table counts and indexes.
        Require(Header.e_shoff, "Expected section headers");
        const auto Zero = Read<Elf64_Shdr>(
            At(Header.e_shoff, sizeof(Elf64_Shdr)));
        const auto N = Header.e_shnum ? Header.e_shnum : Zero.sh_size;
        Require(N && N <= UINT32_MAX, "Invalid section count");
        Sections = uint32_t(N);
        const auto Sh = Section(Header.e_shstrndx == SHN_XINDEX ?
                                Zero.sh_link : Header.e_shstrndx);
        Require(Sh.sh_type == SHT_STRTAB && Sh.sh_size, "Missing section names");
        const auto *Strings = reinterpret_cast<const char *>(
            At(Sh.sh_offset, Sh.sh_size));
        Require(!Strings[Sh.sh_size - 1], "Unterminated section names");
        Elf64_Shdr Table{};
        for (uint32_t I = 0; I < Sections; ++I) {
            const auto S = Section(I);
            Require(S.sh_name < Sh.sh_size, "Invalid section name");
            if (!std::strcmp(Strings + S.sh_name, ".ph.hash")) {
                Require(!Packed && S.sh_type == SHT_PROGBITS &&
                        !(S.sh_flags & SHF_COMPRESSED), "Invalid .ph.hash");
                PackedBytes = S.sh_size;
                Packed = At(S.sh_offset, PackedBytes);
            }
            if (S.sh_type == SHT_GNU_HASH) {
                Require(!Table.sh_type, "Multiple GNU hash sections");
                Table = S;
            }
        }
        Require(Table.sh_size >= 16, "Missing GNU hash table");
        const auto Sym = Section(Table.sh_link);
        const auto Str = Section(Sym.sh_link);
        Require(Sym.sh_type == SHT_DYNSYM && Sym.sh_entsize == sizeof(Elf64_Sym) &&
                Sym.sh_size % sizeof(Elf64_Sym) == 0 &&
                Sym.sh_size / sizeof(Elf64_Sym) <= UINT32_MAX &&
                Str.sh_type == SHT_STRTAB && Str.sh_size, "Invalid symbol tables");
        Count = Sym.sh_size / sizeof(Elf64_Sym);
        Symbols = At(Sym.sh_offset, Sym.sh_size);
        Names = reinterpret_cast<const char *>(At(Str.sh_offset, Str.sh_size));
        Require(!Names[Str.sh_size - 1], "Unterminated dynamic string table");
        for (uint32_t I = 0; I < Sections; ++I) {
            const auto S = Section(I);
            if (S.sh_type == SHT_GNU_versym && S.sh_link == Table.sh_link) {
                Require(!Versions && S.sh_size >= 2ull * Count,
                        "Invalid version array");
                Versions = At(S.sh_offset, S.sh_size);
            }
        }
        HashBytes = Table.sh_size;
        const auto *Data = At(Table.sh_offset, HashBytes);
        NumBuckets = Read<uint32_t>(Data);
        Start = Read<uint32_t>(Data + 4);
        const auto Words = Read<uint32_t>(Data + 8);
        Shift = Read<uint32_t>(Data + 12);
        BloomMask = Words - 1;
        const size_t Prefix = 16 + 8ull * Words + 4ull * NumBuckets;
        Require(Start && Start <= Count && Words && !(Words & BloomMask) &&
                NumBuckets && Shift < 32 && Prefix <= HashBytes,
                "Invalid GNU hash geometry");
        Bloom = Data + 16;
        Buckets = Bloom + 8ull * Words;
        Chains = Data + Prefix;
        ChainCount = (HashBytes - Prefix) / 4;
        for (uint32_t I = 1; I < Count; ++I) {
            const auto S = Symbol(I);
            Require(S.st_name < Str.sh_size, "Invalid symbol name");
            Require(I >= Start || !Eligible(I, S),
                    "Eligible dynamic symbol precedes GNU hash range");
        }
    }

    size_t Bytes() const { return HashBytes; }
    const uint8_t *PackedData() const { return Packed; }
    size_t PackedSize() const { return PackedBytes; }

    int Compare(uint32_t Id, const char *Name) const
    {
        Require(Id && Id < Count, "Invalid dynamic symbol index");
        const auto S = Symbol(Id);
        Require(Eligible(Id, S), "Ineligible .ph.hash symbol");
        return std::strcmp(Names + S.st_name, Name);
    }

    bool Matches(uint32_t Id, const char *Name) const
    {
        Require(Id && Id < Count, "Invalid dynamic symbol index");
        const auto S = Symbol(Id);
        return Eligible(Id, S) && !std::strcmp(Names + S.st_name, Name);
    }

    void DropPages() const
    {
        Require(!madvise(const_cast<uint8_t *>(Image.Data), Image.Size,
                         MADV_DONTNEED), "Cannot drop private mappings");
    }

    // A name-only unversioned lookup simulation. Treat hidden versions
    // as ineligible and return the first eligible dynamic symbol index.
    uint32_t Find(const char *Name, uint32_t H) const
    {
        const auto Word = Read<uint64_t>(Bloom + 8ull * ((H >> 6) & BloomMask));
        const auto Mask = (1ull << (H & 63)) | (1ull << ((H >> Shift) & 63));
        if ((Word & Mask) != Mask) {
            return 0;
        }
        uint32_t I = Read<uint32_t>(Buckets + 4ull * (H % NumBuckets));
        if (!I) {
            return 0;
        }
        for (;;) {
            Require(I >= Start && I < Count && I - Start < ChainCount,
                    "Invalid GNU chain");
            const auto Entry = Read<uint32_t>(Chains + 4ull * (I - Start));
            if (!((Entry ^ H) >> 1)) {
                if (Matches(I, Name)) {
                    return I;
                }
            }
            if (Entry & 1) {
                return 0;
            }
            ++I;
        }
    }

    // Scan .dynsym independently of bloom, bucket and chain traversal.
    std::unordered_map<std::string, uint32_t> Exports() const
    {
        std::unordered_map<std::string, uint32_t> Result;
        for (uint32_t I = 1; I < Count; ++I) {
            const auto S = Symbol(I);
            if (Eligible(I, S)) {
                Result.emplace(Names + S.st_name, I);
            }
        }
        return Result;
    }
};

} // namespace symbols

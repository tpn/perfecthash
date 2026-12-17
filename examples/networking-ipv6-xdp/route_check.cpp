/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    route_check.cpp

Abstract:

    Compare longest-prefix lookup strategies on offline routing fixtures.

--*/

#include <algorithm>
#include <array>
#include <cstdint>
#ifdef _WIN32
#include <filesystem>
#endif
#include <fstream>
#include <iostream>
#include <map>
#include <memory_resource>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef NETWORKING_TEST_PHPREFIX
#include <PerfectHash/PhString.hpp>
#endif

namespace routing {

using Address = std::array<uint8_t, 16>;
using Id = uint32_t; // One-based input ordinal, zero for a miss.

struct Route {
    Address Network;
    unsigned Length;
};

Address Mask(Address Key, unsigned Length)
{
    auto Start = Key.begin() + Length / 8;
    if (Length % 8) {
        *Start++ &= static_cast<uint8_t>(0xffu << (8 - Length % 8));
    }
    std::fill(Start, Key.end(), 0);
    return Key;
}

unsigned Bit(const Address &Key, unsigned Position)
{
    return (Key[Position / 8] >> (7 - Position % 8)) & 1;
}

constexpr Id BranchFlag = Id{1} << 31;

// Insertion in ascending prefix length lets each expansion overwrite only
// shorter matches. A new subtable inherits the parent's default rule.
template<unsigned First, unsigned Next>
class Expanded {
    static constexpr size_t Fanout = size_t{1} << Next;
    using Node = std::array<Id, Fanout>;
    std::vector<Id> Root = std::vector<Id>(size_t{1} << First);
    std::vector<Node> Children;

    static unsigned FirstIndex(const Address &Key)
    {
        if constexpr (First == 24) {
            return (unsigned(Key[0]) << 16) | (unsigned(Key[1]) << 8) | Key[2];
        } else {
            static_assert(First == 8);
            return Key[0];
        }
    }

    static unsigned NextIndex(const Address &Key, unsigned Position)
    {
        static_assert(Next == 4 || Next == 8);
        return (Key[Position / 8] >> (8 - Next - Position % 8)) & (Fanout - 1);
    }

public:
    explicit Expanded(const std::vector<Route> &Routes)
    {
        if (Routes.size() >= BranchFlag) {
            throw std::length_error("payload exceeds 31 bits");
        }
        unsigned Previous = 0;
        Id Value = 0;
        for (const auto &Entry : Routes) {
            if (Entry.Length < Previous ||
                Entry.Length > (First == 24 ? 32 : 128) ||
                Mask(Entry.Network, Entry.Length) != Entry.Network) {
                throw std::invalid_argument(
                    "expected canonical routes ordered by length");
            }
            Previous = Entry.Length;
            const unsigned Index = FirstIndex(Entry.Network);
            ++Value;
            if (Entry.Length <= First) {
                std::fill_n(Root.begin() + Index, 1u << (First - Entry.Length), Value);
                continue;
            }

            Id *Slot = &Root[Index];
            for (unsigned Pos = First; Pos < Entry.Length; Pos += Next) {
                if (!(*Slot & BranchFlag)) {
                    if (Children.size() >= BranchFlag) {
                        throw std::length_error("too many subtables");
                    }
                    Node Child;
                    Child.fill(*Slot);
                    *Slot = BranchFlag | static_cast<Id>(Children.size());
                    Children.push_back(Child);
                    // Slot may be invalid after push_back.
                    Slot = &Children.back()[NextIndex(Entry.Network, Pos)];
                } else {
                    const Id Child = *Slot ^ BranchFlag;
                    Slot = &Children[Child][NextIndex(Entry.Network, Pos)];
                }
                if (Entry.Length <= Pos + Next) {
                    std::fill_n(Slot, 1u << (Pos + Next - Entry.Length), Value);
                    break;
                }
            }
        }
        Children.shrink_to_fit();
    }

    Id Find(const Address &Key) const
    {
        Id Value = Root[FirstIndex(Key)];
        unsigned Pos = First;
        while (Value & BranchFlag) {
            Value = Children[Value ^ BranchFlag][NextIndex(Key, Pos)];
            Pos += Next;
        }
        return Value;
    }

    size_t Bytes() const
    {
        return sizeof(*this) + Root.capacity() * sizeof(Id) +
               Children.capacity() * sizeof(Node);
    }
};

using Dir248 = Expanded<24, 8>;
using Multibit = Expanded<8, 4>;

class Radix {
    struct Node {
        Id Child[2]{};
        Id Value{};
    };
    std::vector<Node> Nodes{Node{}};

public:
    explicit Radix(const std::vector<Route> &Routes)
    {
        Id Value = 0;
        for (const auto &Entry : Routes) {
            Insert(Entry, ++Value);
        }
    }

    size_t Bytes() const
    {
        return sizeof(*this) + Nodes.capacity() * sizeof(Node);
    }

    Id DefaultRoute() const { return Nodes.front().Value; }

    // A missing child above the first non-default rule represents a
    // whole disjoint prefix for which only /0 (if present) can win.
    std::vector<Route> Gaps() const
    {
        std::vector<Route> Result;
        CollectGaps(0, {}, Result);
        return Result;
    }

private:
    void CollectGaps(Id Current, Route Path, std::vector<Route> &Result) const
    {
        const auto &Node = Nodes[Current];
        if (Path.Length && Node.Value) {
            return;
        }
        // All leaves contain rules. The next bit is within the family.
        const unsigned Position = Path.Length++;
        for (unsigned Side = 0; Side < 2; ++Side) {
            if (Side) {
                Path.Network[Position / 8] |= 0x80u >> (Position % 8);
            }
            if (Node.Child[Side]) {
                CollectGaps(Node.Child[Side], Path, Result);
            } else {
                Result.push_back(Path);
            }
        }
    }

    void Insert(const Route &Entry, Id Value)
    {
        Id Current = 0;
        for (unsigned I = 0; I < Entry.Length; ++I) {
            const unsigned Side = Bit(Entry.Network, I);
            if (!Nodes[Current].Child[Side]) {
                if (Nodes.size() >= UINT32_MAX) {
                    throw std::length_error("radix too large");
                }
                Nodes[Current].Child[Side] = static_cast<Id>(Nodes.size());
                Nodes.emplace_back();
            }
            Current = Nodes[Current].Child[Side];
        }
        if (Nodes[Current].Value) {
            throw std::invalid_argument("duplicate route");
        }
        Nodes[Current].Value = Value;
    }

public:
    Id Find(const Address &Key) const
    {
        Id Current = 0;
        Id Best = DefaultRoute();
        for (unsigned I = 0; I < 128; ++I) {
            Current = Nodes[Current].Child[Bit(Key, I)];
            if (!Current) {
                break;
            }
            if (Nodes[Current].Value) {
                Best = Nodes[Current].Value;
            }
        }
        return Best;
    }
};

// Map node sizes vary by standard library. Track the live allocations of
// both levels, excluding the upstream allocator's bookkeeping.
class MapStorage : public std::pmr::memory_resource {
    void *do_allocate(size_t Size, size_t Alignment) override
    {
        auto *Data = std::pmr::new_delete_resource()->allocate(Size, Alignment);
        Bytes += Size;
        return Data;
    }

    void do_deallocate(void *Data, size_t Size, size_t Alignment) override
    {
        Bytes -= Size;
        std::pmr::new_delete_resource()->deallocate(Data, Size, Alignment);
    }

    bool do_is_equal(const memory_resource &Other) const noexcept override
    {
        return this == &Other;
    }

public:
    MapStorage() = default;
    MapStorage(const MapStorage &) = delete;
    MapStorage &operator=(const MapStorage &) = delete;
    size_t Bytes = 0;
};

// Model the length split without assuming any SIMD layout or hash function.
// Each set of lengths has an independent, exact lookup.
class Tiers {
    using Group = std::pmr::map<Address, Id>;
    using Tier = std::pmr::map<unsigned, Group, std::greater<unsigned>>;
    MapStorage Storage;
    Tier Common{&Storage}, Other{&Storage};

public:
    size_t Bytes() const
    {
        return sizeof(*this) + Storage.Bytes;
    }

    explicit Tiers(const std::vector<Route> &Routes)
    {
        std::array<size_t, 129> Counts{};
        for (const auto &Entry : Routes) {
            ++Counts.at(Entry.Length);
        }
        std::vector<unsigned> Ranked;
        for (unsigned I = 0; I <= 64; ++I) {
            if (Counts[I]) {
                Ranked.push_back(I);
            }
        }
        std::stable_sort(Ranked.begin(), Ranked.end(), [&](auto A, auto B) {
            return Counts[A] > Counts[B];
        });
        Ranked.resize(std::min<size_t>(16, Ranked.size()));
        for (auto Length : Ranked) {
            Common.try_emplace(Length);
        }
        Id Value = 0;
        for (const auto &Entry : Routes) {
            auto &Target = Common.count(Entry.Length) ? Common : Other;
            Target[Entry.Length].emplace(Entry.Network, ++Value);
        }
    }

    Id Find(const Address &Key) const
    {
        Id Best = 0;
        unsigned Length = 0;
        for (const auto *Tier : {&Common, &Other}) {
            for (const auto &[Bits, Group] : *Tier) {
                if (Best && Bits <= Length) {
                    break;
                }
                auto It = Group.find(Mask(Key, Bits));
                if (It != Group.end()) {
                    Best = It->second;
                    Length = Bits;
                    break;
                }
            }
        }
        return Best;
    }
};

#ifdef NETWORKING_TEST_PHPREFIX
// A byte-string prefix must end on a byte boundary. Emit the high bits
// of an octet at each populated length within it, then the full octet.
// All earlier octets are therefore present even across a gap in lengths.
class PrefixRoutes {
    using Index = perfect_hash::PhPrefix;
    struct Step {
        uint8_t Octet;
        uint8_t Mask;
    };
    std::array<Step, 128> Steps{};
    size_t Count = 0;
    std::optional<Index> Table;

    void Encode(const Address &Key, char *Output, size_t Size) const
    {
        for (size_t I = 0; I < Size; ++I) {
            const auto &Part = Steps[I];
            Output[I] = static_cast<char>(Key[Part.Octet] & Part.Mask);
        }
    }

public:
    explicit PrefixRoutes(const std::vector<Route> &Routes, bool Verify = true)
    {
        unsigned Longest = 0;
        std::array<bool, 129> Present{};
        std::array<size_t, 129> Sizes{};
        for (const auto &Entry : Routes) {
            Present.at(Entry.Length) = true;
            Longest = std::max(Longest, Entry.Length);
        }
        for (unsigned Bits = 1; Bits <= Longest; ++Bits) {
            if (Present[Bits] || Bits % 8 == 0) {
                const auto Byte = static_cast<uint8_t>((Bits - 1) / 8);
                const auto Shift = 7 - (Bits - 1) % 8;
                const auto Mask = static_cast<uint8_t>(0xffu << Shift);
                Steps[Count++] = {Byte, Mask};
            }
            Sizes[Bits] = Count;
        }

        size_t Bytes = 0;
        for (const auto &Entry : Routes) {
            const auto Size = Sizes[Entry.Length];
            if (Size > UINT32_MAX - Bytes) {
                throw std::length_error("PhPrefix key arena exceeds 32 bits");
            }
            Bytes += Size;
        }
        // PhString copies the keys. Keep the views stable through emplace.
        std::string Arena(Bytes, '\0');
        std::vector<Index::View> Keys;
        Keys.reserve(Routes.size());
        size_t Offset = 0;
        for (const auto &Entry : Routes) {
            const auto Size = Sizes[Entry.Length];
            Encode(Entry.Network, Arena.data() + Offset, Size);
            Keys.emplace_back(Arena.data() + Offset, Size);
            Offset += Size;
        }
        Table.emplace(Keys);
        if (Verify) {
            for (size_t I = 0; I < Keys.size(); ++I) {
                if (Table->Find(Keys[I]) != I) {
                    throw std::logic_error("PhString route ordinal differs");
                }
            }
        }
    }

private:
    template<bool Scalar>
    Id Lookup(const Address &Key) const
    {
        std::array<char, 128> Buffer;
        Encode(Key, Buffer.data(), Count);
        const Index::View Query(Buffer.data(), Count);
        const Id Ordinal = Scalar ? Table->LongestScalar(Query) :
                                    Table->Longest(Query);
        return Ordinal == Index::Miss ? 0 : Ordinal + 1;
    }

public:
    Id Find(const Address &Key) const { return Lookup<false>(Key); }
    Id FindScalar(const Address &Key) const { return Lookup<true>(Key); }
    bool UsesChm() const { return Table->UsesChm(); }

    void Check(const Address &Key, Id Expected) const
    {
        if (Find(Key) != Expected || FindScalar(Key) != Expected) {
            throw std::logic_error("PhPrefix longest match differs");
        }
    }

    size_t Bytes() const
    {
        // ResidentBytes includes the PhString object stored in Table.
        return Table->ResidentBytes() + sizeof(*this) - sizeof(Index);
    }

    void Describe() const
    {
        std::cout << " PhPrefix bytes=" << Bytes()
                  << " index=" << (UsesChm() ? "CHM" : "sorted");
    }
};
#endif

#ifdef _WIN32
using FilePath = std::filesystem::path;
#else
using FilePath = const char *;
#endif

std::vector<Route> Read(FilePath Path, unsigned Width)
{
    std::ifstream Input(Path, std::ios::binary);
    std::vector<Route> Routes;
    for (int Length; (Length = Input.get()) != EOF;) {
        Route Entry{{}, static_cast<unsigned>(Length)};
        if (Entry.Length > Width * 8 ||
            !Input.read(reinterpret_cast<char *>(Entry.Network.data()), Width) ||
            Mask(Entry.Network, Entry.Length) != Entry.Network) {
            throw std::invalid_argument("invalid network record");
        }
        Routes.push_back(Entry);
    }
    if (Input.bad() || !Input.eof() || Routes.empty() ||
        Routes.size() > UINT32_MAX) {
        throw std::runtime_error("invalid or unreadable routing fixture");
    }
    return Routes;
}

void Check(const std::vector<Route> &Routes, unsigned Width)
{
    Radix Oracle(Routes);
    Tiers Split(Routes);
    Multibit Nibbles(Routes);
    std::optional<Dir248> Direct;
    if (Width == 4) {
        Direct.emplace(Routes);
    }
    std::cout << "Multibit bytes=" << Nibbles.Bytes();
    if (Direct) {
        std::cout << " DIR-24-8 bytes=" << Direct->Bytes();
    }
#ifdef NETWORKING_TEST_PHPREFIX
    PrefixRoutes Prefix(Routes);
    Prefix.Describe();
#endif
    std::cout << '\n';
    auto Compare = [&](const Address &Key) {
        const auto Expected = Oracle.Find(Key);
#ifdef NETWORKING_TEST_PHPREFIX
        Prefix.Check(Key, Expected);
#endif
        if (Split.Find(Key) != Expected || Nibbles.Find(Key) != Expected ||
            (Direct && Direct->Find(Key) != Expected)) {
            throw std::logic_error("longest match differs");
        }
    };
    for (const auto &Entry : Routes) {
        Compare(Entry.Network);
        Address Last = Entry.Network;
        for (unsigned I = Entry.Length; I < Width * 8; ++I) {
            Last[I / 8] |= 0x80u >> (I % 8);
        }
        Compare(Last);
    }
    std::mt19937 Random(12345);
    for (unsigned I = 0; I < 4096; ++I) {
        Address Key{};
        for (unsigned J = 0; J < Width; ++J) {
            Key[J] = static_cast<uint8_t>(Random());
        }
        Compare(Key);
    }
    std::cout << "checked " << Routes.size() << " networks and "
              << 2 * Routes.size() + 4096 << " addresses\n";
    if (!std::cout.flush()) {
        throw std::runtime_error("failed to write verification report");
    }
}

void Test()
{
    // One of each length puts /16 through /64 in the second tier as well.
    std::vector<Route> Routes;
    for (unsigned Length = 0; Length <= 128; ++Length) {
        Routes.push_back({{}, Length});
    }
    Check(Routes, 16);
    Tiers Split(Routes);
    for (unsigned Length = 0; Length < 128; ++Length) {
        Address Query{};
        Query[Length / 8] = 0x80u >> (Length % 8);
        if (Split.Find(Query) != Length + 1) {
            throw std::logic_error("prefix boundary");
        }
    }
    Routes.erase(Routes.begin());
    Radix Oracle(Routes);
    if (Oracle.Find(Address{0x80}) || Tiers(Routes).Find(Address{0x80}) ||
        Multibit(Routes).Find(Address{0x80}) || Split.Find({}) != 129) {
        throw std::logic_error("miss or host route");
    }
#ifdef NETWORKING_TEST_PHPREFIX
    // Exercise full groups of lengths without a default route.
    Check(Routes, 16);
    // The two /65s differ only in an octet with no route boundary.
    Address Host{0xa5, 0x38, 0, 0, 0, 0, 0, 0, 0x80};
    Host.back() = 0xfe;
    Address Other = Mask(Host, 65);
    Other[5] = 1;
    Check({{Mask(Host, 1), 1}, {Mask(Host, 13), 13},
           {Mask(Host, 65), 65}, {Other, 65}, {Host, 127}, {Host, 128}}, 16);
    Check({{{}, 0}}, 16);
#endif
    Check({{{}, 0}, {{192, 0}, 13}, {{192, 0, 2}, 24},
           {{192, 0, 2, 128}, 25}, {{192, 0, 2, 240}, 28},
           {{192, 0, 2, 255}, 32}}, 4);
    const std::vector<Route> Half = {{{192, 0, 2, 128}, 25}};
    Dir248 Direct(Half);
    if (Direct.Find({192, 0, 3}) || Direct.Find({192, 0, 2, 127}) ||
        Direct.Find({192, 0, 2, 128}) != 1) {
        throw std::logic_error("DIR-24-8 without a default route");
    }
}

} // namespace routing

#include "route_bench.hpp"

#ifdef _WIN32
int wmain(int argc, wchar_t **argv)
#else
int main(int argc, char **argv)
#endif
try {
    if (argc == 1) {
        routing::Test();
    } else if ((argc == 3 || argc == 7) &&
               (argv[1][0] == '4' || argv[1][0] == '6') &&
               !argv[1][1]) {
        const unsigned Width = argv[1][0] == '4' ? 4 : 16;
        if (argc == 7) {
            routing::Benchmark(argv, Width);
        } else {
            routing::Check(routing::Read(argv[2], Width), Width);
        }
    } else {
        throw std::invalid_argument(
            "usage: route-check [4|6 networks.bin "
            "[--bench platform queries repetitions]]");
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

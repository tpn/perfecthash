/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhString.cpp

Abstract:

    Select bytes or AES windows by length, solve a CHM graph, and check
    candidates against the original strings. Prefix lanes share the graph.

--*/

#include <PerfectHash/PhString.hpp>
#include <PerfectHash/PerfectHashOnlineJit.h>

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#if __has_include(<PerfectHash/PhAes.h>)
#include <PerfectHash/PhAes.h>
#else
// Standalone examples compile this file through a forwarding include.
#include "../PerfectHash/PhAes.h"
#endif

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#elif (defined(_MSC_VER) && defined(_M_ARM64)) || \
      (defined(__aarch64__) && defined(__ARM_NEON))
#define PH_STRING_NEON 1
#include <arm_neon.h>
#endif

#if defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#endif

namespace ph_string_detail {

using View = std::string_view;
using Id = uint32_t;
constexpr Id Miss = PH_STRING_MISS;

// Prefix lengths below three are terminals in their own right. Keep the
// original IDs so a failed long lookup never erases a shorter match.
struct PrefixRoots {
    struct First {
        Id One = Miss;
        Id Begin = 0;
    };
    using Pair = std::pair<Id, Id>;
    using Column = std::array<uint64_t, 256>;

    Id Empty = Miss;
    Id Start = 0;
    // A query through 255 bytes can fit at most 253 long lengths.
    std::array<uint8_t, 256> Eligible{};
    std::vector<First> Short;
    std::vector<Pair> Pairs;
    std::vector<Column> Columns;

    static unsigned Byte(View S, size_t Offset)
    {
        return static_cast<unsigned char>(S[Offset]);
    }

    static unsigned Bucket(View S, size_t ColumnIndex)
    {
        // First three bytes, then pairs at offsets 3, 7, 11, ... 27.
        // Collisions add candidates. No hash match is accepted as a hit.
        const auto End = ColumnIndex ? 4 * ColumnIndex : 2;
        Id Code = (Byte(S, End - 1) << 8) | Byte(S, End);
        if (!ColumnIndex) {
            Code |= Byte(S, 0) << 16;
        }
        return (Code * 0x9e3779b9u) >> 24;
    }

    static size_t Count(size_t Length)
    {
        return Length < 3 ? 0 : std::min<size_t>(8, 1 + (Length - 1) / 4);
    }

    void Build(const std::vector<View> &Keys,
               const std::map<Id, std::vector<Id>> &Groups)
    {
        if (Groups.empty()) {
            return;
        }
        // Spend one more 2 KiB column per four groups, up to 16 KiB.
        Columns.resize(std::min(Count(Groups.rbegin()->first),
                                1 + Groups.size() / 4));
        size_t Ordinal = 0;
        for (const auto &[Length, Ids] : Groups) {
            if (Length < 3) {
                ++Start;
                if (Length == 0) {
                    Empty = Ids.front();
                    continue;
                }
                Short.resize(257);
                for (const auto I : Ids) {
                    const unsigned A = Byte(Keys[I], 0);
                    if (Length == 1) {
                        Short[A].One = I;
                    } else {
                        ++Short[A + 1].Begin;
                        Pairs.emplace_back((A << 8) | Byte(Keys[I], 1), I);
                    }
                }
                continue;
            }
            if (Length < Eligible.size()) {
                Eligible[Length] = 1;
            }
            // Higher ordinals can share bits with the first 64 lengths.
            const auto Bit = uint64_t{1} << (Ordinal++ % 64);
            const auto Used = std::min(Count(Length), Columns.size());
            for (const auto I : Ids) {
                for (size_t J = 0; J < Used; ++J) {
                    Columns[J][Bucket(Keys[I], J)] |= Bit;
                }
            }
            // A sample beyond a key cannot exclude its length.
            for (size_t J = Used; J < Columns.size(); ++J) {
                for (auto &Mask : Columns[J]) {
                    Mask |= Bit;
                }
            }
        }
        for (size_t I = 1; I < Eligible.size(); ++I) {
            Eligible[I] += Eligible[I - 1];
        }
        std::sort(Pairs.begin(), Pairs.end());
        for (size_t I = 1; I < Short.size(); ++I) {
            Short[I].Begin += Short[I - 1].Begin;
        }
    }

    Id Terminal(View Q, bool Longest) const
    {
        if (Short.empty() || Q.empty() || (!Longest && Empty != Miss)) {
            return Empty;
        }
        const unsigned A = Byte(Q, 0);
        const Id One = Short[A].One;
        if (Q.size() >= 2 && (Longest || One == Miss) &&
            Short[A].Begin != Short[A + 1].Begin) {
            const Id Code = (A << 8) | Byte(Q, 1);
            const auto End = Pairs.begin() + Short[A + 1].Begin;
            const auto It = std::lower_bound(Pairs.begin() + Short[A].Begin,
                                             End, Pair{Code, 0});
            if (It != End && It->first == Code) {
                return It->second;
            }
        }
        return One == Miss ? Empty : One;
    }

    uint64_t Candidates(View Q) const
    {
        const auto N = std::min(Count(Q.size()), Columns.size());
        uint64_t Bits = Columns[0][Bucket(Q, 0)];
        for (size_t J = 1; J < N && Bits; ++J) {
            Bits &= Columns[J][Bucket(Q, J)];
        }
        return Bits;
    }

    size_t Storage() const
    {
        return Short.capacity() * sizeof(First) + Pairs.capacity() * sizeof(Pair)
             + Columns.capacity() * sizeof(Column);
    }
};

struct Selection {
    Id Length;
    Id Count = 0;
    Id Offset[8] = {};
    Id Base = Miss;
    std::array<unsigned char, 16> Shuffle{};
    enum class Mode { Bytes, Single, Dual, Fold };
    Mode Projection = Mode::Bytes;
};

// Every load, including the tail of a prefix, uses the stored length.
// Query can extend far beyond it. Different round keys keep identical
// windows from cancelling. This projection only selects candidates.
static Id ProjectWindows(const Selection &S, const unsigned char *Bytes)
{
    struct Parameters {
        PH_AES_KEYS First, Last;
#ifdef PH_STRING_TEST_SOFTWARE
        uint64_t Hardware = 0;
#else
        uint64_t Hardware = PhAesAvailable() != 0;
#endif

        Parameters()
        {
            PhAesDeriveKeys(0x7068737472696e67ULL, &First);
            PhAesDeriveKeys(0x7068707265666978ULL, &Last);
        }
    };
    static const Parameters Params;
    using Block = std::array<uint64_t, 2>;
    const auto Load = [Bytes](Id Pos) {
        Block Words;
        std::memcpy(Words.data(), Bytes + Pos, 16);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        Words[0] = __builtin_bswap64(Words[0]);
        Words[1] = __builtin_bswap64(Words[1]);
#endif
        return Words;
    };
    const auto Digest = [](Block Words, const PH_AES_KEYS &Keys) {
        return Params.Hardware ?
            PhAesHashHardware(&Keys, Words[0], Words[1]) :
            PhAesHashSoftware(&Keys, Words[0], Words[1]);
    };
    const Id Tail = S.Length - 16;
    auto First = Load(S.Base);
    if (S.Projection == Selection::Mode::Fold) {
        // Rotate before folding. Plain XOR loses changes at the same
        // byte position in repeated fields, such as directory names.
        for (Id Pos = S.Base + 16; Pos < Tail; Pos += 16) {
            const auto Other = Load(Pos);
            for (size_t I = 0; I < 2; ++I) {
                First[I] = ((First[I] << 13) | (First[I] >> 51)) ^ Other[I];
            }
        }
    }
    auto Hash = Digest(First, Params.First);
    if (S.Projection != Selection::Mode::Single) {
        Hash ^= Digest(Load(Tail), Params.Last);
    }
    return Id(Hash) ^ Id(Hash >> 32) ^ S.Length;
}

// Locate the first and last varying bytes of a sample. A difference
// outside the sample only adds verification work.
static Selection SelectWindows(Id Length, const std::vector<Id> &Ids,
                               const std::vector<View> &Keys)
{
    Selection S{Length};
    const auto Key = Keys[Ids.front()];
    const size_t Count = std::min<size_t>(Ids.size(), 64);
    Id First = Length, End = 0;
    for (size_t I = 1; I < Count; ++I) {
        const auto Other = Keys[Ids[uint64_t(I) * Ids.size() / Count]];
        Id Pos = 0;
        while (Pos < First && Key[Pos] == Other[Pos]) {
            ++Pos;
        }
        First = Pos;
        Pos = Length;
        while (Pos > End && Key[Pos - 1] == Other[Pos - 1]) {
            --Pos;
        }
        End = Pos;
    }
    S.Base = std::min(First, Length - 16);
    using Mode = Selection::Mode;
    S.Projection = End > S.Base + 16 ? Mode::Dual : Mode::Single;
    // Try the tail window first. Include the intervening blocks if
    // a larger sample reveals that these two windows leave aliases.
    if (S.Projection == Mode::Dual && S.Base + 16 < Length - 16) {
        std::array<Id, 512> Sample;
        const auto N = std::min(Sample.size(), Ids.size());
        for (size_t I = 0; I < N; ++I) {
            const auto Q = Keys[Ids[uint64_t(I) * Ids.size() / N]];
            Sample[I] = ProjectWindows(S,
                reinterpret_cast<const unsigned char *>(Q.data()));
        }
        const auto Stop = Sample.data() + N;
        std::sort(Sample.data(), Stop);
        if (std::adjacent_find(Sample.data(), Stop) != Stop) {
            S.Projection = Mode::Fold;
        }
    }
    return S;
}

// Minimize pairs left indistinguishable within each remaining group.
// Limit work per length on large inputs. Sampling affects bucket size
// only. Construction groups every key again using its actual projection.
static Selection Select(Id Length, const std::vector<Id> &Ids,
                        const std::vector<View> &Keys)
{
    Selection S{Length};
    if (!Length) {
        return S;
    }
    const size_t N = std::min<size_t>(Ids.size(), 512);
    std::vector<Id> Order(N);
    for (size_t I = 0; I < N; ++I) {
        Order[I] = Ids[uint64_t(I) * Ids.size() / N];
    }
    std::vector<size_t> Ends{N};
    const auto Byte = [&](Id I, Id Pos) {
        return static_cast<unsigned char>(Keys[I][Pos]);
    };
    while (S.Count < 8 && S.Count < Length) {
        size_t Best = SIZE_MAX;
        Id Chosen = 0;
        // Alternate ends. Resolve tail offsets against the stored prefix
        // length here, never against the eventual query length.
        for (Id J = 0; J < std::min(Length, 256u); ++J) {
            const Id Pos = (J % 2) != 0 ? (Length - 1 - (J / 2)) : (J / 2);
            if (std::find(S.Offset, S.Offset + S.Count, Pos) !=
                S.Offset + S.Count) {
                continue;
            }
            size_t Pairs = 0, Begin = 0;
            unsigned Hist[256] = {};
            for (size_t End : Ends) {
                if (End - Begin > 1) {
                    for (size_t I = Begin; I < End; ++I) {
                        Pairs += Hist[Byte(Order[I], Pos)]++;
                    }
                    for (size_t I = Begin; I < End; ++I) {
                        Hist[Byte(Order[I], Pos)] = 0;
                    }
                }
                Begin = End;
            }
            if (Pairs < Best) {
                Best = Pairs;
                Chosen = Pos;
                if (!Best) {
                    break;
                }
            }
        }
        S.Offset[S.Count++] = Chosen;
        if (!Best) {
            if (N == Ids.size()) {
                break;
            }
            // A separated sample can still alias outside the sample.
            // Prefer diverse columns. Keep end-biased ties, even if
            // constant here. These can reject mutations of a shared
            // prefix at the cost of a wider extraction window.
            Ends.assign(1, N);
            continue;
        }
        size_t Begin = 0;
        std::vector<size_t> Next;
        for (size_t End : Ends) {
            std::sort(Order.begin() + Begin, Order.begin() + End,
                      [&](Id A, Id B) {
                          return Byte(A, Chosen) < Byte(B, Chosen);
                      });
            for (size_t I = Begin + 1; I < End; ++I) {
                if (Byte(Order[I - 1], Chosen) != Byte(Order[I], Chosen)) {
                    Next.push_back(I);
                }
            }
            Next.push_back(End);
            Begin = End;
        }
        Ends.swap(Next);
    }
    // Build a single-window shuffle only if every load fits the key.
    // Being on the same page would not guarantee a valid object read.
    if (Length >= 16 && S.Count >= 3) {
        const auto Range = std::minmax_element(S.Offset, S.Offset + S.Count);
        const auto Base = std::min(*Range.first, Length - 16);
        if (*Range.second - Base < 16) {
            S.Base = Base;
            S.Shuffle.fill(0x80);
            for (Id I = 0; I < S.Count; ++I) {
                S.Shuffle[I] = static_cast<unsigned char>(S.Offset[I] - Base);
            }
        }
    }
    return S;
}

static Id Mix(Id X)
{
    X ^= X >> 16;
    X *= 0x7feb352du;
    X ^= X >> 15;
    X *= 0x846ca68bu;
    return X ^ (X >> 16);
}

#if defined(_MSC_VER)
__forceinline
#endif
static Id Project(const Selection &S, View Query)
{
    uint64_t Tag = 0;
    const auto *Bytes = reinterpret_cast<const unsigned char *>(Query.data());
    if (S.Base != Miss && S.Projection != Selection::Mode::Bytes) {
        return ProjectWindows(S, Bytes);
    }
#if defined(__AVX2__) || defined(__AVX512F__)
    if (S.Base != Miss) {
        const auto Pack = _mm_loadu_si128(
            reinterpret_cast<const __m128i *>(S.Shuffle.data()));
        const auto Data = _mm_loadu_si128(
            reinterpret_cast<const __m128i *>(Bytes + S.Base));
        _mm_storel_epi64(reinterpret_cast<__m128i *>(&Tag),
                         _mm_shuffle_epi8(Data, Pack));
    } else
#elif defined(PH_STRING_NEON) && (defined(__AARCH64EL__) || defined(_M_ARM64))
    if (S.Base != Miss) {
        const auto Data = vld1q_u8(Bytes + S.Base);
        const auto Pack = vld1_u8(S.Shuffle.data());
        Tag = vget_lane_u64(vreinterpret_u64_u8(vqtbl1_u8(Data, Pack)), 0);
    } else
#endif
    {
        for (Id I = 0; I < S.Count; ++I) {
            Tag |= uint64_t(Bytes[S.Offset[I]]) << (8 * I);
        }
    }
    return Mix(Id(Tag) ^ Mix(Id(Tag >> 32) + S.Length * 0x9e3779b9u));
}

static void Check(int32_t Result)
{
    if (Result < 0) {
        throw std::runtime_error("PerfectHash online operation failed");
    }
}

struct Graph {
    std::vector<Id> Assigned;
    Id PreA = 0, PreB = 0, A = 0, B = 0;
    Id Shift = 0, Mask = 0, Second = 0, IndexMask = 0;

    void Build(const std::vector<Id> &Codes)
    {
        if (Codes.empty()) {
            return;
        }
        PH_ONLINE_JIT_CONTEXT *Raw = nullptr;
        if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
            throw std::runtime_error("OnlineJit ABI mismatch");
        }
        Check(PhOnlineJitOpen(&Raw));
        std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
            Context(Raw, PhOnlineJitClose);
        Check(PhOnlineJitSetMaxConcurrency(Raw, 1));
        PH_ONLINE_JIT_TABLE *Table = nullptr;
        PH_ONLINE_JIT_CREATE_FLAGS Expected{};
        Expected.Bipartite = 1;
#ifdef PH_STRING_TEST_EXHAUSTION
        const auto Result = PH_ONLINE_JIT_E_MAXIMUM_SOLVE_ATTEMPTS_REACHED;
#else
        auto Flags = Expected;
        Flags.KeysAreSorted = 1;
        Flags.NoAssigned16 = 1;
        const auto Result = PhOnlineJitCreateTable32Ex(
            Raw, PhOnlineJitHashXorShiftMultiplyRX, Codes.data(), Codes.size(),
            &Flags, &Table);
#endif
        if (Result == PH_ONLINE_JIT_E_MAXIMUM_SOLVE_ATTEMPTS_REACHED) {
            // Fixed-size search exhausted. Retain sorted code lookup.
            return;
        }
        Check(Result);
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
            Owner(Table, PhOnlineJitReleaseTable);
        PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
        D.SizeOfStruct = sizeof(D);
        Check(PhOnlineJitGetCudaTableDescriptor(Table, &D));
        void *Data = nullptr;
        size_t Size = 0, Count = 0;
        Id Width = 0;
        Check(PhOnlineJitGetCudaTableData(Table, &Data, &Size, &Width, &Count));
        std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
            Buffer(Data, PhOnlineJitFreeCudaTableData);
        const auto &Info = D.Info;
        if (D.HashAbiVersion != PH_ONLINE_JIT_HASH_ABI_VERSION ||
            std::memcmp(&D.Flags, &Expected, sizeof(Expected)) != 0 ||
            Info.HashFunctionId != PhOnlineJitHashXorShiftMultiplyRX ||
            Width != sizeof(Id) || Count > INT32_MAX ||
            uint64_t(D.SecondOffset) + Info.HashMask >= Count ||
            Info.IndexMask > INT32_MAX || !Data ||
            Size != Count * sizeof(Id)) {
            throw std::runtime_error("Unsupported CHM descriptor");
        }
        A = Info.Seed1;
        B = Info.Seed2;
        PreA = (Info.Seed3 >> 8) & 31;
        PreB = (Info.Seed3 >> 16) & 31;
        Shift = Info.Seed3 & 31;
        Mask = Info.HashMask;
        Second = D.SecondOffset;
        IndexMask = Info.IndexMask;
        Assigned.resize(Count);
        std::memcpy(Assigned.data(), Data, Size);
        for (size_t I = 0; I < Codes.size(); ++I) {
            if (Slot(Codes[I]) != I) {
                throw std::runtime_error("CHM order mismatch");
            }
        }
    }

    Id Slot(Id Code) const
    {
        const Id X = (((Code ^ (Code >> PreA)) * A) >> Shift) & Mask;
        const Id Y = (((Code ^ (Code >> PreB)) * B) >> Shift) & Mask;
        return (Assigned[X] + Assigned[Second + Y]) & IndexMask;
    }
};

struct Row {
    Id Offset;
    Id Length;
    Id Original;
};

} // namespace ph_string_detail

using namespace ph_string_detail;

struct _PH_STRING_TABLE {
    PrefixRoots Roots;
    Graph Index;
    std::vector<char> Arena;
    std::vector<Row> Rows;
    std::vector<Id> Codes, Starts;
    std::vector<Selection> Lengths;
    std::array<Id, 256> ByLength{};

    _PH_STRING_TABLE(const std::vector<View> &Keys,
                     PCPH_STRING_CREATE_FLAGS Flags)
    {
        PH_STRING_CREATE_FLAGS Options = {};
        Options.Aes = 0;
        if (Flags) {
            if (!IsValidPhStringCreateFlags(Flags)) {
                throw std::invalid_argument("Invalid string table flags");
            }
            std::memcpy(&Options, Flags, sizeof(Options));
        }
        if (Keys.size() > INT32_MAX) {
            throw std::length_error("Too many keys");
        }
        std::map<Id, std::vector<Id>> Groups;
        size_t Bytes = 0;
        for (Id I = 0; I < Keys.size(); ++I) {
            if (Keys[I].size() > UINT32_MAX - Bytes) {
                throw std::length_error("Key arena exceeds 32-bit offsets");
            }
            Groups[Id(Keys[I].size())].push_back(I);
            Bytes += Keys[I].size();
        }
        ByLength.fill(Miss);
        std::vector<Id> Tags(Keys.size()), Order(Keys.size());
        for (const auto &[Length, Ids] : Groups) {
            if (Length < ByLength.size()) {
                ByLength[Length] = Id(Lengths.size());
            }
            const bool UseAes = Options.Aes && Length >= 16;
            Lengths.push_back(UseAes ? SelectWindows(Length, Ids, Keys) :
                                     Select(Length, Ids, Keys));
            for (Id I : Ids) {
                Tags[I] = Project(Lengths.back(), Keys[I]);
            }
        }
        std::iota(Order.begin(), Order.end(), 0u);
        std::sort(Order.begin(), Order.end(), [&](Id A, Id B) {
            return Tags[A] == Tags[B] ? Keys[A] < Keys[B] : Tags[A] < Tags[B];
        });
        Rows.reserve(Keys.size());
        Arena.reserve(Bytes);
        for (Id I : Order) {
            if (Codes.empty() || Codes.back() != Tags[I]) {
                Codes.push_back(Tags[I]);
                Starts.push_back(Id(Rows.size()));
            } else if (Keys[Rows.back().Original] == Keys[I]) {
                throw std::invalid_argument("Duplicate key");
            }
            Rows.push_back({Id(Arena.size()), Id(Keys[I].size()), I});
            if (!Keys[I].empty()) {
                Arena.insert(Arena.end(), Keys[I].begin(), Keys[I].end());
            }
        }
        Starts.push_back(Id(Rows.size()));
        Roots.Build(Keys, Groups);
        Index.Build(Codes);
        if (!Index.Assigned.empty()) {
            // Nonmembers can land outside the dense range. Padding keeps
            // tag gathers in bounds. Verify still checks the real count.
            Codes.resize(size_t(Index.IndexMask) + 1);
        }
    }

    const Selection *ForLength(size_t Length) const
    {
        if (Length < ByLength.size()) {
            const Id I = ByLength[Length];
            return I == Miss ? nullptr : &Lengths[I];
        }
        const auto It = std::lower_bound(Lengths.begin(), Lengths.end(), Length,
            [](const Selection &S, size_t L) { return S.Length < L; });
        return It != Lengths.end() && It->Length == Length ? &*It : nullptr;
    }

    View Key(const Row &R) const
    {
        return R.Length ? View(Arena.data() + R.Offset, R.Length) : View{};
    }

    Id Verify(Id Slot, View Query) const
    {
        if (Slot >= Starts.size() - 1) {
            return Miss;
        }
        const auto Begin = Rows.begin() + Starts[Slot];
        const auto End = Rows.begin() + Starts[Slot + 1];
        const auto It = End - Begin == 1 ? Begin :
            std::lower_bound(Begin, End, Query,
                [&](const Row &R, View Q) { return Key(R) < Q; });
        return It != End && Key(*It) == Query ? It->Original : Miss;
    }

    Id Probe(const Selection &S, View Query) const
    {
        const Id Code = Project(S, Query);
        const size_t Slot = Index.Assigned.empty() ?
            size_t(std::lower_bound(Codes.begin(), Codes.end(), Code) -
                   Codes.begin()) : Index.Slot(Code);
        return Slot < Codes.size() && Codes[Slot] == Code ?
            Verify(Id(Slot), Query.substr(0, S.Length)) : Miss;
    }

    bool HasWindows() const
    {
        return !Lengths.empty() &&
               Lengths.back().Projection != Selection::Mode::Bytes;
    }

    Id Find(View Query) const
    {
        const auto *S = ForLength(Query.size());
        return S ? Probe(*S, Query) : Miss;
    }

    Id Prefix(View Query, bool Longest, bool Parallel) const;
};

namespace {

// Full blocks only. Short queries and partial blocks use scalar probes.
// Every gather addresses a real vertex or a padded tag slot.
#if defined(__AVX512F__)
constexpr size_t Lanes = 16;
#elif defined(__AVX2__) || defined(__ARM_FEATURE_SVE2) || \
      defined(PH_STRING_NEON)
constexpr size_t Lanes = 8;
#else
constexpr size_t Lanes = 1;
#endif

unsigned CandidateMask(const Graph &G, const Id *TableCodes,
                       const Id *QueryCodes, Id *Slots)
{
    const auto *Data = G.Assigned.data();
#if defined(__AVX512F__)
    const auto K = _mm512_loadu_si512(QueryCodes);
    const auto Vertex = [&](Id Pre, Id Seed, Id Base) {
        auto V = _mm512_srlv_epi32(K, _mm512_set1_epi32(Pre));
        V = _mm512_xor_si512(V, K);
        V = _mm512_mullo_epi32(V, _mm512_set1_epi32(Seed));
        V = _mm512_srlv_epi32(V, _mm512_set1_epi32(G.Shift));
        V = _mm512_and_si512(V, _mm512_set1_epi32(G.Mask));
        V = _mm512_add_epi32(V, _mm512_set1_epi32(Base));
        return _mm512_i32gather_epi32(V, Data, 4);
    };
    const auto Sum = _mm512_add_epi32(Vertex(G.PreA, G.A, 0),
                                      Vertex(G.PreB, G.B, G.Second));
    const auto S = _mm512_and_si512(Sum, _mm512_set1_epi32(G.IndexMask));
    _mm512_storeu_si512(Slots, S);
    return _mm512_cmpeq_epi32_mask(K, _mm512_i32gather_epi32(S, TableCodes, 4));
#elif defined(__AVX2__)
    const auto K = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(QueryCodes));
    const auto Vertex = [&](Id Pre, Id Seed, Id Base) {
        auto V = _mm256_srlv_epi32(K, _mm256_set1_epi32(Pre));
        V = _mm256_xor_si256(V, K);
        V = _mm256_mullo_epi32(V, _mm256_set1_epi32(Seed));
        V = _mm256_srlv_epi32(V, _mm256_set1_epi32(G.Shift));
        V = _mm256_and_si256(V, _mm256_set1_epi32(G.Mask));
        V = _mm256_add_epi32(V, _mm256_set1_epi32(Base));
        return _mm256_i32gather_epi32(reinterpret_cast<const int *>(Data), V, 4);
    };
    const auto Sum = _mm256_add_epi32(Vertex(G.PreA, G.A, 0),
                                      Vertex(G.PreB, G.B, G.Second));
    const auto S = _mm256_and_si256(Sum, _mm256_set1_epi32(G.IndexMask));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(Slots), S);
    const auto T = _mm256_i32gather_epi32(
        reinterpret_cast<const int *>(TableCodes), S, 4);
    return unsigned(_mm256_movemask_ps(
        _mm256_castsi256_ps(_mm256_cmpeq_epi32(K, T))));
#else
#if defined(__ARM_FEATURE_SVE2)
    for (size_t I = 0; I < Lanes; I += svcntw()) {
        const auto P = svwhilelt_b32(uint64_t(I), uint64_t(Lanes));
        const auto K = svld1_u32(P, QueryCodes + I);
        const auto L = sveor_u32_x(P, K, svlsr_n_u32_x(P, K, G.PreA));
        const auto R = sveor_u32_x(P, K, svlsr_n_u32_x(P, K, G.PreB));
        const auto X = svlsr_n_u32_x(P, svmul_n_u32_x(P, L, G.A), G.Shift);
        const auto Y = svlsr_n_u32_x(P, svmul_n_u32_x(P, R, G.B), G.Shift);
        const auto A = svld1_gather_u32index_u32(
            P, Data, svand_n_u32_x(P, X, G.Mask));
        const auto B = svld1_gather_u32index_u32(
            P, Data + G.Second, svand_n_u32_x(P, Y, G.Mask));
        svst1_u32(P, Slots + I,
                  svand_n_u32_x(P, svadd_u32_x(P, A, B), G.IndexMask));
    }
#elif defined(PH_STRING_NEON)
    // AdvSIMD has no gather. Compute two groups of four vertex pairs.
    const auto Shift = vdupq_n_s32(-int(G.Shift));
    Id X[Lanes], Y[Lanes];
    for (size_t I = 0; I < Lanes; I += 4) {
        const auto K = vld1q_u32(QueryCodes + I);
        const auto L = veorq_u32(K, vshlq_u32(K, vdupq_n_s32(-int(G.PreA))));
        const auto R = veorq_u32(K, vshlq_u32(K, vdupq_n_s32(-int(G.PreB))));
        vst1q_u32(X + I, vshlq_u32(vmulq_n_u32(L, G.A), Shift));
        vst1q_u32(Y + I, vshlq_u32(vmulq_n_u32(R, G.B), Shift));
    }
    for (size_t I = 0; I < Lanes; ++I) {
        Slots[I] = (Data[X[I] & G.Mask] +
                    Data[G.Second + (Y[I] & G.Mask)]) & G.IndexMask;
    }
#else
    (void)Data;
    Slots[0] = G.Slot(QueryCodes[0]);
#endif
    unsigned Mask = 0;
    for (size_t I = 0; I < Lanes; ++I) {
        Mask |= unsigned(TableCodes[Slots[I]] == QueryCodes[I]) << I;
    }
    return Mask;
#endif
}

void Prefetch(PH_STRING_VIEW Query)
{
    if (Query.Data && Query.Length >= 16 && Query.Length <= UINT32_MAX) {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(Query.Data);
        __builtin_prefetch(Query.Data + (Query.Length - 16));
#elif defined(_M_X64)
        _mm_prefetch(Query.Data, _MM_HINT_T0);
        _mm_prefetch(Query.Data + (Query.Length - 16), _MM_HINT_T0);
#endif
    }
}

void Prefetch(View Query)
{
    Prefetch(PH_STRING_VIEW{Query.data(), Query.size()});
}

template<class Query, class Lookup>
void Batch(const Query *Queries, size_t Count, Id *Results, Lookup Probe,
           bool PrefetchWindows = false)
{
    if (!Results) {
        return;
    }
    size_t Index = 0;
    if (PrefetchWindows && Queries && Count > 8) {
        for (; Index < Count - 8; ++Index) {
            Prefetch(Queries[Index + 8]);
            Results[Index] = Probe(Queries[Index]);
        }
    }
    for (; Index < Count; ++Index) {
        Results[Index] = Queries ? Probe(Queries[Index]) : Miss;
    }
}

} // namespace

Id _PH_STRING_TABLE::Prefix(View Query, bool Longest, bool Parallel) const
{
    const Id Fallback = Roots.Terminal(Query, Longest);
    const size_t Begin = Roots.Start;
    if ((!Longest && Fallback != Miss) || Begin == Lengths.size()) {
        return Fallback;
    }
    size_t Low = Begin, High = Lengths.size();
    if (Query.size() < Roots.Eligible.size()) {
        High = Begin + Roots.Eligible[Query.size()];
        if (Low == High) {
            return Fallback;
        }
    } else if (Query.size() < Lengths[Begin].Length) {
        return Fallback;
    }
    auto Bits = Roots.Candidates(Query);
    if (!Bits) {
        return Fallback;
    }
    if (Query.size() >= Roots.Eligible.size() &&
        Query.size() < Lengths.back().Length) {
        const auto End = std::upper_bound(Lengths.begin() + Begin,
            Lengths.end(), Query.size(), [](size_t L, const Selection &S) {
                return L < S.Length;
            });
        High = size_t(End - Lengths.begin());
    }
    const auto Count = High - Begin;
    if (Count <= 64) {
        // Even when higher ordinals share these bits, the first 64
        // lengths have distinct bits. Discard lengths past the query.
        const uint64_t Eligible = UINT64_MAX >> (64 - Count);
        Bits &= Eligible;
        if (Count < Lanes || Bits != Eligible) {
            // Sparse candidates only. Dense masks can use SIMD below.
            while (Bits) {
#if defined(__GNUC__) || defined(__clang__)
                const auto I = Longest ? 63 - __builtin_clzll(Bits) :
                                          __builtin_ctzll(Bits);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
                unsigned long I;
                if (Longest) {
                    _BitScanReverse64(&I, Bits);
                } else {
                    _BitScanForward64(&I, Bits);
                }
#else
                size_t I = (Longest ? High - 1 : Low) - Begin;
                while (!(Bits & (uint64_t{1} << I))) {
                    I = Longest ? I - 1 : I + 1;
                }
                if (Longest) {
                    High = Begin + I;
                } else {
                    Low = Begin + I + 1;
                }
#endif
                const Id Hit = Probe(Lengths[Begin + I], Query);
                if (Hit != Miss) {
                    return Hit;
                }
                Bits &= ~(uint64_t{1} << I);
            }
            return Fallback;
        }
    }
    if constexpr (Lanes == 1) {
        Parallel = false;
    }
    if (Parallel && !Index.Assigned.empty()) {
        while (High - Low >= Lanes) {
            const size_t Start = Longest ? High - Lanes : Low;
            Id QueryCodes[Lanes], Slots[Lanes];
            for (size_t I = 0; I < Lanes; ++I) {
                QueryCodes[I] = Project(Lengths[Start + I], Query);
            }
            unsigned Mask = CandidateMask(
                Index, Codes.data(), QueryCodes, Slots);
            while (Mask) {
#if defined(__GNUC__) || defined(__clang__)
                const unsigned I = Longest ? 31u - __builtin_clz(Mask) :
                                             __builtin_ctz(Mask);
#else
                unsigned I = Longest ? unsigned(Lanes - 1) : 0u;
                while (!(Mask & (1u << I))) {
                    I = Longest ? I - 1 : I + 1;
                }
#endif
                const auto Length = Lengths[Start + I].Length;
                const Id Hit = Verify(Slots[I], Query.substr(0, Length));
                if (Hit != Miss) {
                    return Hit;
                }
                Mask &= ~(1u << I);
            }
            if (Longest) {
                High -= Lanes;
            } else {
                Low += Lanes;
            }
        }
    }
    while (Low < High) {
        const Id Hit = Probe(Lengths[Longest ? --High : Low++], Query);
        if (Hit != Miss) {
            return Hit;
        }
    }
    return Fallback;
}

namespace perfect_hash {

PhString::PhString(const std::vector<View> &Keys)
    : PhString(Keys, nullptr)
{
}

PhString::PhString(const std::vector<View> &Keys,
                   PCPH_STRING_CREATE_FLAGS Flags)
    : Table(std::make_unique<PH_STRING_TABLE>(Keys, Flags))
{
}

PhString::~PhString() = default;

uint32_t PhString::Find(View Query) const noexcept
{
    return Table->Find(Query);
}

uint32_t PhString::Longest(View Query) const noexcept
{
    return Table->Prefix(Query, true, true);
}

uint32_t PhString::Shortest(View Query) const noexcept
{
    return Table->Prefix(Query, false, true);
}

uint32_t PhString::LongestScalar(View Query) const noexcept
{
    return Table->Prefix(Query, true, false);
}

void PhString::FindBatch(const View *Queries, size_t Count,
                         uint32_t *Results) const noexcept
{
    Batch(Queries, Count, Results, [this](View Query) {
        return Find(Query);
    }, Table->HasWindows());
}

void PhString::LongestBatch(const View *Queries, size_t Count,
                            uint32_t *Results) const noexcept
{
    Batch(Queries, Count, Results, [this](View Query) {
        return Longest(Query);
    });
}

void PhString::ShortestBatch(const View *Queries, size_t Count,
                             uint32_t *Results) const noexcept
{
    Batch(Queries, Count, Results, [this](View Query) {
        return Shortest(Query);
    });
}

bool PhString::UsesChm() const noexcept
{
    return !Table->Index.Assigned.empty();
}

size_t PhString::ResidentBytes() const noexcept
{
    const auto &T = *Table;
    return sizeof(*this) + sizeof(T) + T.Roots.Storage() + T.Arena.capacity() +
           T.Rows.capacity() * sizeof(Row) +
           T.Lengths.capacity() * sizeof(Selection) +
           (T.Index.Assigned.capacity() + T.Codes.capacity() +
            T.Starts.capacity()) * sizeof(Id);
}

std::vector<size_t> PhString::Offsets(size_t Length) const
{
    const auto *S = Table->ForLength(Length);
    if (!S) {
        return {};
    }
    if (S->Projection != Selection::Mode::Bytes) {
        std::vector<size_t> Result(16);
        std::iota(Result.begin(), Result.end(), S->Base);
        if (S->Projection != Selection::Mode::Single) {
            const auto Start = S->Projection == Selection::Mode::Fold ?
                S->Base + 16 : std::max(S->Base + 16, S->Length - 16);
            for (Id I = Start; I < S->Length; ++I) {
                Result.push_back(I);
            }
        }
        return Result;
    }
    return {S->Offset, S->Offset + S->Count};
}

} // namespace perfect_hash

static View Bytes(PH_STRING_VIEW Span)
{
    return Span.Length ? View(Span.Data, Span.Length) : View{};
}

_Must_inspect_result_
_Ret_maybenull_
PPH_STRING_TABLE
PhStringCreate(
    _In_reads_opt_(Count) PCPH_STRING_VIEW Keys,
    _In_ size_t Count
    )
{
    return PhStringCreateEx(Keys, Count, nullptr);
}

_Must_inspect_result_
_Ret_maybenull_
PPH_STRING_TABLE
PhStringCreateEx(
    _In_reads_opt_(Count) PCPH_STRING_VIEW Keys,
    _In_ size_t Count,
    _In_opt_ PCPH_STRING_CREATE_FLAGS Flags
    )
{
    if ((!Keys && Count) || Count > INT32_MAX) {
        return nullptr;
    }
    try {
        std::vector<View> Views;
        Views.reserve(Count);
        for (size_t I = 0; I < Count; ++I) {
            if ((!Keys[I].Data && Keys[I].Length) || Keys[I].Length > UINT32_MAX) {
                return nullptr;
            }
            Views.push_back(Bytes(Keys[I]));
        }
        return new PH_STRING_TABLE(Views, Flags);
    } catch (...) {
        return nullptr;
    }
}

void
PhStringDestroy(
    _In_opt_ PPH_STRING_TABLE Table
    )
{
    delete Table;
}

uint32_t
PhStringFind(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_ PH_STRING_VIEW Query
    )
{
    return Table && (Query.Data || !Query.Length) ?
        Table->Find(Bytes(Query)) : Miss;
}

uint32_t
PhPrefixLongest(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_ PH_STRING_VIEW Query
    )
{
    return Table && (Query.Data || !Query.Length) ?
        Table->Prefix(Bytes(Query), true, true) : Miss;
}

uint32_t
PhPrefixShortest(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_ PH_STRING_VIEW Query
    )
{
    return Table && (Query.Data || !Query.Length) ?
        Table->Prefix(Bytes(Query), false, true) : Miss;
}

void
PhStringFindBatch(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_reads_opt_(Count) PCPH_STRING_VIEW Queries,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Results
    )
{
    Batch(Queries, Count, Results, [Table](PH_STRING_VIEW Query) {
        return PhStringFind(Table, Query);
    }, Table && Table->HasWindows());
}

void
PhPrefixLongestBatch(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_reads_opt_(Count) PCPH_STRING_VIEW Queries,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Results
    )
{
    Batch(Queries, Count, Results, [Table](PH_STRING_VIEW Query) {
        return PhPrefixLongest(Table, Query);
    });
}

void
PhPrefixShortestBatch(
    _In_opt_ PCPH_STRING_TABLE Table,
    _In_reads_opt_(Count) PCPH_STRING_VIEW Queries,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Results
    )
{
    Batch(Queries, Count, Results, [Table](PH_STRING_VIEW Query) {
        return PhPrefixShortest(Table, Query);
    });
}

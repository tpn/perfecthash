/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Benchmark.cpp

Abstract:

    Compare checked string lookups using the same input and output IDs.

--*/

#include <PerfectHash/PhString.hpp>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <sys/stat.h>
#ifdef _WIN32
#include <filesystem>
#include <io.h>
#endif
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#ifdef PH_USE_ABSL
#include <absl/container/flat_hash_map.h>
#include <absl/container/internal/hashtable_debug.h>
#endif

#ifdef PH_USE_NTFS
#include <frozen/unordered_map.h>
#include <frozen/string.h>
#include "Ntfs.hpp"
#endif

namespace {

using perfect_hash::PhString;
using View = std::string_view;
using Clock = std::chrono::steady_clock;
using Id = uint32_t;
constexpr Id Miss = PhString::Miss;

struct Counter {
    struct Sample {
        uint64_t Cycles = 0, Enabled = 0, Running = 0;
    };
#ifdef __linux__
    int Fd;
    Counter()
    {
        perf_event_attr Attr{};
        Attr.type = PERF_TYPE_HARDWARE;
        Attr.size = sizeof(Attr);
        Attr.config = PERF_COUNT_HW_CPU_CYCLES;
        Attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED |
                           PERF_FORMAT_TOTAL_TIME_RUNNING;
        Attr.exclude_kernel = 1;
        Attr.exclude_hv = 1;
        Fd = int(syscall(SYS_perf_event_open, &Attr, 0, -1, -1,
                         PERF_FLAG_FD_CLOEXEC));
    }
    ~Counter()
    {
        if (Fd >= 0) {
            close(Fd);
        }
    }
#endif
    Sample Read() const
    {
#ifdef __linux__
        Sample S;
        if (Fd >= 0 && read(Fd, &S, sizeof(S)) == sizeof(S)) {
            return S;
        }
#endif
        return {};
    }
};

auto Elapsed(Clock::time_point Start)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - Start).count();
}

struct Input {
    std::string Storage;
    std::vector<View> Lines;
    std::vector<Id> Expected;

#ifdef _WIN32
    Input(const std::filesystem::path &Path, bool Queries)
#else
    Input(const char *Path, bool Queries)
#endif
    {
        // Use the same handle for size and data. In particular, do not
        // treat an I/O failure just after a full TSV row as a clean EOF.
        const auto Close = [](std::FILE *Handle) { std::fclose(Handle); };
#if defined(_MSC_VER)
        std::FILE *Raw = nullptr;
        _wfopen_s(&Raw, Path.c_str(), L"rb");
#elif defined(_WIN32)
        auto *Raw = _wfopen(Path.c_str(), L"rb");
#else
        auto *Raw = std::fopen(Path, "rb");
#endif
        std::unique_ptr<std::FILE, decltype(Close)> Stream(Raw, Close);
        if (!Stream) {
            throw std::runtime_error("Cannot open input");
        }
#ifdef _WIN32
        struct _stat64 Info{};
        if (_fstat64(_fileno(Raw), &Info) != 0) {
            throw std::runtime_error("Cannot stat input");
        }
        const bool Regular = (Info.st_mode & _S_IFMT) == _S_IFREG;
#else
        struct stat Info{};
        if (fstat(fileno(Raw), &Info) != 0) {
            throw std::runtime_error("Cannot stat input");
        }
        const bool Regular = S_ISREG(Info.st_mode);
#endif
        if (Regular) {
            if (Info.st_size < 0 || uint64_t(Info.st_size) > Storage.max_size()) {
                throw std::length_error("Input too large");
            }
            Storage.reserve(size_t(Info.st_size));
        }
        char Buffer[65536];
        for (;;) {
            const auto Read = std::fread(Buffer, 1, sizeof(Buffer), Raw);
            if (std::ferror(Raw)) {
                throw std::runtime_error("Cannot read input");
            }
            Storage.append(Buffer, Read);
            if (Read != sizeof(Buffer)) {
                if (!std::feof(Raw)) {
                    throw std::runtime_error("Short input read");
                }
                break;
            }
        }
        if (Regular && uint64_t(Info.st_size) != Storage.size()) {
            throw std::runtime_error("Input size changed during read");
        }
        View Text(Storage);
        while (!Text.empty()) {
            const auto Newline = Text.find('\n');
            auto Line = Text.substr(0, Newline);
            Text.remove_prefix(Newline == View::npos ? Text.size() : Newline + 1);
            if (Newline != View::npos && !Line.empty() && Line.back() == '\r') {
                Line.remove_suffix(1);
            }
            if (Queries) {
                Id Value;
                const auto Tab = Line.find('\t');
                if (Tab == View::npos) {
                    throw std::runtime_error("Missing tab");
                }
                const auto End = Line.data() + Tab;
                const auto R = std::from_chars(Line.data(), End, Value);
                if (R.ec != std::errc{} || R.ptr != End) {
                    throw std::runtime_error("Invalid ID");
                }
                Expected.push_back(Value);
                Line.remove_prefix(Tab + 1);
            }
            if ((!Queries && Line.empty()) ||
                !std::all_of(Line.begin(), Line.end(), [](unsigned char C) {
                    return C >= 32 && C <= 126;
                })) {
                throw std::runtime_error("Expected printable ASCII input");
            }
            Lines.push_back(Line);
        }
        if (Lines.empty()) {
            throw std::runtime_error("Empty input");
        }
    }

    template<class Lookup>
    void Measure(const char *Name, int64_t Setup, size_t Bytes, Lookup Probe) const
    {
        std::vector<Id> Out(Lines.size());
        Counter Count;
        for (int Pass = -2; Pass < 7; ++Pass) {
            const auto Before = Count.Read();
            const auto Start = Clock::now();
            for (size_t I = 0; I < Lines.size(); ++I) {
                Out[I] = Probe(Lines[I]);
            }
            const auto Time = Elapsed(Start);
            const auto After = Count.Read();
            const auto Diff = std::mismatch(Out.begin(), Out.end(),
                                            Expected.begin());
            if (Diff.first != Out.end()) {
                throw std::runtime_error(
                    std::string(Name) + " result mismatch at query " +
                    std::to_string(Diff.first - Out.begin()) + ", expected " +
                    std::to_string(*Diff.second) + ", got " +
                    std::to_string(*Diff.first));
            }
            if (Pass >= 0) {
                std::cout << Name << ',' << Setup << ',' << Bytes << ','
                          << Pass << ',' << Time << ',';
                if (After.Running > Before.Running && Before.Enabled &&
                    After.Enabled - Before.Enabled ==
                    After.Running - Before.Running) {
                    std::cout << After.Cycles - Before.Cycles;
                }
                std::cout << ',' << std::accumulate(Out.begin(), Out.end(),
                                                    uint64_t(0)) << '\n';
            }
        }
    }
};

// Compressed radix tree with edge labels stored in a shared byte arena.
// The sorted range at a node has one contiguous group per next byte.
class Radix {
    struct Node {
        size_t Offset, Length;
        Id Value = Miss;
        std::vector<Id> Children;
    };
    std::vector<Node> Nodes;
    std::vector<char> Arena;

    using Entry = std::pair<View, Id>;
    using Iter = std::vector<Entry>::const_iterator;

    struct Range {
        Iter Begin, End;
        size_t Depth;
        Id Parent;
    };

    void Expand(Range Work, std::vector<Range> &Pending)
    {
        auto [Begin, End, Depth, Parent] = Work;
        const auto First = Begin->first, Last = (End - 1)->first;
        size_t Shared = Depth;
        while (Shared < std::min(First.size(), Last.size()) &&
               First[Shared] == Last[Shared]) {
            ++Shared;
        }
        if (Nodes.size() >= Miss) {
            throw std::length_error("Too many nodes");
        }
        const auto Root = Id(Nodes.size());
        if (Parent != Miss) {
            Nodes[Parent].Children.push_back(Root);
        }
        Nodes.push_back({Arena.size(), Shared - Depth, Miss, {}});
        Arena.insert(Arena.end(), First.begin() + Depth, First.begin() + Shared);
        if (Shared == First.size()) {
            Nodes[Root].Value = Begin->second;
            ++Begin;
        }
        // Push right to left so sibling IDs are appended in lexical
        // order without recursing down long chains of nested prefixes.
        while (Begin != End) {
            auto Start = End - 1;
            const char Byte = Start->first[Shared];
            // Skip singleton children and single-child chains.
            if (Start != Begin && (Start - 1)->first[Shared] == Byte) {
                Start = Begin->first[Shared] == Byte ? Begin :
                    std::lower_bound(Begin, Start - 1, Byte,
                        [Shared](const Entry &Item, char Target) {
                            return std::char_traits<char>::lt(
                                Item.first[Shared], Target);
                        });
            }
            Pending.push_back({Start, End, Shared, Root});
            End = Start;
        }
    }

public:
    explicit Radix(const std::vector<View> &Keys)
    {
        std::vector<Entry> Sorted;
        for (Id I = 0; I < Keys.size(); ++I) {
            Sorted.emplace_back(Keys[I], I);
        }
        std::sort(Sorted.begin(), Sorted.end());
        std::vector<Range> Pending{{Sorted.begin(), Sorted.end(), 0, Miss}};
        while (!Pending.empty()) {
            const auto Work = Pending.back();
            Pending.pop_back();
            Expand(Work, Pending);
        }
    }

    Id Longest(View Q) const
    {
        Id Current = 0, Best = Miss;
        for (;;) {
            const auto &N = Nodes[Current];
            if (N.Length && Q.substr(0, N.Length) !=
                View(Arena.data() + N.Offset, N.Length)) {
                break;
            }
            Q.remove_prefix(N.Length);
            if (N.Value != Miss) {
                Best = N.Value;
            }
            if (Q.empty()) {
                break;
            }
            const auto &C = N.Children;
            const auto Pos = std::lower_bound(C.begin(), C.end(), Q.front(),
                [&](Id I, char Byte) {
                    return std::char_traits<char>::lt(Arena[Nodes[I].Offset], Byte);
                });
            if (Pos == C.end() || Arena[Nodes[*Pos].Offset] != Q.front()) {
                break;
            }
            Current = *Pos;
        }
        return Best;
    }

    size_t Bytes() const
    {
        size_t Total = sizeof(*this) + Arena.capacity() +
                       Nodes.capacity() * sizeof(Node);
        for (const auto &N : Nodes) {
            Total += N.Children.capacity() * sizeof(Id);
        }
        return Total;
    }
};

#ifdef PH_USE_NTFS
void StaticControls(const Input &Keys, const Input &Q)
{
    static constexpr frozen::unordered_map<frozen::string, Id, 16> Fixed = {
        {"$AttrDef", 0}, {"$BadClus", 1}, {"$Bitmap", 2}, {"$Boot", 3},
        {"$Cairo", 4}, {"$DATA", 5}, {"$Extend", 6}, {"$INDEX_ALLOCATION", 7},
        {"$LogFile", 8}, {"$Mft", 9}, {"$MftMirr", 10}, {"$Secure", 11},
        {"$UpCase", 12}, {"$Volume", 13}, {".", 14}, {"????", 15}
    };
    auto Frozen = [](View V) {
        const auto It = Fixed.find(frozen::string{V.data(), V.size()});
        return It == Fixed.end() ? Miss : It->second;
    };
    auto Gperf = [](View V) {
        const auto *R = Perfect_Hash::in_word_set(V.data(), V.size());
        return R ? R->Id : Miss;
    };
    if (Keys.Lines.size() != Fixed.size()) {
        return;
    }
    size_t Literals = 0;
    for (size_t I = 0; I < Keys.Lines.size(); ++I) {
        const auto V = Keys.Lines[I];
        if (Frozen(V) != I || Gperf(V) != I) {
            return;
        }
        Literals += V.size() + 1;
    }
    // gperf 3.1 emits one byte per association and per length here.
    const size_t Bytes = 256 + (MAX_HASH_VALUE + 1) * (1 + sizeof(Record));
    Q.Measure("gperf", 0, Literals + Bytes, Gperf);
    Q.Measure("frozen", 0, Literals + sizeof(Fixed), Frozen);
}
#endif

// Release the graph, key arena and projection metadata before any
// comparison index starts allocating memory.
void MeasureIndex(const Input &Keys, const Input &Q, bool Longest)
{
    const auto Start = Clock::now();
    const PhString Index(Keys.Lines);
    const auto Setup = Elapsed(Start);
    if (!Index.UsesChm()) {
        throw std::runtime_error("No CHM table. Do not report as a CHM run.");
    }
    std::map<size_t, size_t> Counts;
    for (auto Key : Keys.Lines) {
        ++Counts[Key.size()];
    }
    for (auto [Length, Count] : Counts) {
        for (auto Offset : Index.Offsets(Length)) {
            std::cerr << Length << ',' << Count << ',' << Offset << '\n';
        }
    }
    if (Longest) {
        Q.Measure("PhPrefix", Setup, Index.ResidentBytes(),
                  [&](View V) { return Index.Longest(V); });
        Q.Measure("scalar", Setup, Index.ResidentBytes(),
                  [&](View V) { return Index.LongestScalar(V); });
    } else {
        Q.Measure("PhString", Setup, Index.ResidentBytes(),
                  [&](View V) { return Index.Find(V); });
    }
}

} // namespace

#ifdef _WIN32
int wmain(int Argc, wchar_t **Argv)
#else
int main(int Argc, char **Argv)
#endif
try {
#ifdef _WIN32
    using Mode = std::wstring_view;
    if (Argc != 4 ||
        (Mode(Argv[3]) != L"exact" && Mode(Argv[3]) != L"longest")) {
#else
    if (Argc != 4 || (View(Argv[3]) != "exact" && View(Argv[3]) != "longest")) {
#endif
        throw std::invalid_argument("Usage: string-bench KEYS QUERY exact|longest");
    }
    const Input Keys(Argv[1], false), Q(Argv[2], true);
#ifdef _WIN32
    const bool Longest = Mode(Argv[3]) == L"longest";
#else
    const bool Longest = View(Argv[3]) == "longest";
#endif
    for (size_t I = 0; I < Q.Expected.size(); ++I) {
        const auto Expected = Q.Expected[I];
        if (Expected != Miss && Expected >= Keys.Lines.size()) {
            throw std::runtime_error("Invalid ID at query " + std::to_string(I));
        }
    }
    MeasureIndex(Keys, Q, Longest);
    if (Longest) {
        const auto Start = Clock::now();
        const Radix Tree(Keys.Lines);
        const auto Build = Elapsed(Start);
        Q.Measure("radix", Build, Tree.Bytes(),
                  [&](View V) { return Tree.Longest(V); });
    } else {
#ifdef PH_USE_NTFS
        StaticControls(Keys, Q);
#endif
#ifdef PH_USE_ABSL
        const auto Start = Clock::now();
        absl::flat_hash_map<View, Id> Map;
        Map.reserve(Keys.Lines.size());
        for (Id I = 0; I < Keys.Lines.size(); ++I) {
            Map.emplace(Keys.Lines[I], I);
        }
        const auto Build = Elapsed(Start);
        const size_t Bytes = sizeof(Map) + sizeof(Keys.Storage) + Keys.Storage.capacity() + 1 +
            absl::container_internal::AllocatedByteSize(Map);
        Q.Measure("absl", Build, Bytes, [&](View V) {
            const auto It = Map.find(V);
            return It == Map.end() ? Miss : It->second;
        });
#endif
    }
    if (!std::cout.flush() || !std::cerr.flush()) {
        throw std::runtime_error("Cannot write benchmark output");
    }
    return 0;
} catch (const std::exception &Error) {
    std::cerr << Error.what() << '\n';
    return 1;
}

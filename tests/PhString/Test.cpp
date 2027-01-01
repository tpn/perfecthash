/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Test.cpp

Abstract:

    Differential and guard-page tests for exact and prefix queries.

--*/

#include <PerfectHash/PhString.hpp>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#if defined(PH_STRING_TEST_DETACHED) && defined(__GLIBC__) && defined(_GNU_SOURCE)
#if __GLIBC_PREREQ(2, 18)
#include <pthread.h>
#define PH_STRING_CHANGE_THREAD_DEFAULTS
#endif
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

extern "C" int TestC(void);

using perfect_hash::PhString;
using View = std::string_view;

static void Check(bool Ok)
{
    if (!Ok) {
        throw std::runtime_error("String lookup test failed");
    }
}

static void Test(const std::vector<std::string> &Strings,
                 PCPH_STRING_CREATE_FLAGS Flags = nullptr)
{
    std::vector<View> Keys(Strings.begin(), Strings.end());
    PhString Index(Keys, Flags);
#ifdef PH_STRING_TEST_EXHAUSTION
    Check(!Index.UsesChm());
#else
    Check(Keys.empty() || Index.UsesChm());
#endif
    auto Compare = [&](View Q) {
        auto Exact = PhString::Miss, Short = Exact, Long = Exact;
        for (size_t I = 0; I < Keys.size(); ++I) {
            if (Q == Keys[I]) {
                Exact = uint32_t(I);
            }
            if (Q.substr(0, Keys[I].size()) == Keys[I]) {
                if (Short == PhString::Miss ||
                    Keys[I].size() < Keys[Short].size()) {
                    Short = uint32_t(I);
                }
                if (Long == PhString::Miss || Keys[I].size() > Keys[Long].size()) {
                    Long = uint32_t(I);
                }
            }
        }
        Check(Index.Find(Q) == Exact && Index.Shortest(Q) == Short &&
              Index.Longest(Q) == Long && Index.LongestScalar(Q) == Long);
    };
    std::vector<View> Queries(Keys);
    Queries.emplace_back();
    Queries.emplace_back("missing");
    Queries.emplace_back("a\0bc", 4);
    const auto Count = Queries.size();
    std::vector<uint32_t> Exact(Count), Long(Count), Short(Count);
    Index.FindBatch(Queries.data(), Count, Exact.data());
    Index.LongestBatch(Queries.data(), Count, Long.data());
    Index.ShortestBatch(Queries.data(), Count, Short.data());
    for (size_t I = 0; I < Count; ++I) {
        Check(Exact[I] == Index.Find(Queries[I]));
        Check(Long[I] == Index.Longest(Queries[I]));
        Check(Short[I] == Index.Shortest(Queries[I]));
    }

    Compare({});
    for (auto S : Strings) {
        const auto Offsets = Index.Offsets(S.size());
        if (Flags && Flags->Aes && S.size() >= 16) {
            Check(Offsets.size() >= 16 && Offsets.back() < S.size());
        } else {
            Check(Offsets.size() <= 8);
        }
        Compare(S);
        Compare(S + "suffix");
        if (S.size() >= 3) {
            Compare(View(S).substr(0, 1));
            Compare(View(S).substr(0, 2));
            auto Other = S;
            Other[2] ^= 1;
            Compare(Other);
        }
        if (!S.empty()) {
            S.back() ^= 1;
            Compare(S);
        }
    }
#if defined(__unix__) || defined(__APPLE__)
    const auto Page = sysconf(_SC_PAGESIZE);
    Check(Page >= 512);
    auto *Base = static_cast<char *>(mmap(nullptr, 2 * Page,
        PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    Check(Base != MAP_FAILED);
    Check(mprotect(Base + Page, Page, PROT_NONE) == 0);
    std::memset(Base, 'x', Page);
    for (size_t N = 0; N <= 320; ++N) {
        Compare(View(Base + Page - N, N));
    }
    Check(munmap(Base, 2 * Page) == 0);
#endif
}

// Exercise short selection, single and overlapping windows, a gap, and
// a gap whose two endpoints alone would alias. All buffers have exactly
// Length bytes so ASan catches a load past the last candidate prefix.
static void TestWindows()
{
    PH_STRING_CREATE_FLAGS Flags = {0};
    std::vector<std::unique_ptr<char[]>> Arena;
    std::vector<View> Keys;
    for (size_t Length = 15; Length <= 256; ++Length) {
        auto Data = std::make_unique<char[]>(Length);
        std::memset(Data.get(), 'x', Length);
        Keys.emplace_back(Data.get(), Length);
        Arena.push_back(std::move(Data));
    }
    Check(IsValidPhStringCreateFlags(&Flags));
    Check(PhString(Keys, &Flags).Offsets(16) ==
          PhString(Keys, nullptr).Offsets(16));
    Flags.Unused = 1;
    try {
        PhString Invalid(Keys, &Flags);
        Check(false);
    } catch (const std::invalid_argument &) {
    }

    Flags.Unused = 0;
    Flags.Aes = 1;
    PhString Index(Keys, &Flags);
    for (size_t I = 0; I < Keys.size(); ++I) {
        Check(Index.Find(Keys[I]) == I && Index.Longest(Keys[I]) == I);
        Check(Index.Shortest(Keys[I]) == 0);
        const auto Longer = std::string(Keys[I]) + "/suffix";
        Check(Index.Longest(Longer) == I && Index.Shortest(Longer) == 0);
    }
    Check(Index.Offsets(15) == PhString(Keys).Offsets(15));
    Check(Index.Offsets(16).size() == 16 && Index.Offsets(257).empty());

    std::vector<std::string> Windows;
    for (auto Length : {16u, 17u, 31u, 32u, 33u, 65u, 256u}) {
        for (unsigned Bits = 0; Bits < 8; ++Bits) {
            std::string Key(Length, 'x');
            Key[0] = char(Bits & 1);
            Key[Length / 2] = char(Bits & 2);
            Key.back() = char(Bits & 4);
            Windows.push_back(Key);
        }
    }
    Test(Windows, &Flags);

    // The evenly spaced sample sees only zero at offset 56. Every
    // 16 keys alias in a single window, requiring full-key comparison.
    std::vector<std::string> Aliases;
    for (size_t I = 0; I < 1024; ++I) {
        Aliases.emplace_back(64, 'x');
        Aliases.back()[16] = char(I >> 4);
        Aliases.back()[56] = char(I & 15);
    }
    std::vector<View> Views(Aliases.begin(), Aliases.end());
    PhString Buckets(Views, &Flags);
    Check(Buckets.Offsets(64).size() == 16);
    for (size_t I = 0; I < Views.size(); ++I) {
        Check(Buckets.Find(Views[I]) == I);
        auto Extended = Aliases[I] + "xyz";
        Check(Buckets.Longest(Extended) == I && Buckets.Shortest(Extended) == I);
        Extended[56] = 'z';
        Check(Buckets.Longest(Extended) == PhString::Miss);
    }
}

int main() try
{
    Check(!TestC());
    TestWindows();
    Test({});
    Test({"x"});
    Test({"", "ab", "abcd", "b", "abc", "a", std::string("a\0", 2)});
    Test({"x", "xy", "xyz", "a", "azzz", "bc", "bcd"});
    Test({"", "x", "xy", "xyz", "xyzw", "xyzabcdefghijklmnop"});
    std::vector<std::string> Pairs = {"\xff", "\xff\xff!", std::string(1, 0)};
    for (size_t I = 0; I < 256; ++I) {
        Pairs.emplace_back(std::string{"\xff"} + char(I));
    }
    Test(Pairs);
    // Exercise the high bit, the folded mask, and samples past a short
    // prefix. The last two keys share a bit with a shorter length.
    std::vector<std::string> Roots = {"a", "ab"};
    for (size_t I = 0; I < 66; ++I) {
        Roots.emplace_back(I + 3, char(I));
        if (I >= 62) {
            Test(Roots);
        }
    }
    // Long, identical roots survive a three-byte query. Only the first
    // length fits, even when the folded bit is also set by length 67.
    std::vector<std::string> Dense;
    for (size_t N = 3; N <= 67; ++N) {
        Dense.emplace_back(N, 'x');
    }
    Dense.emplace_back("xxxy");
    Dense[63][2] = 'y';
    Test(Dense);
    std::vector<std::string> Chain, Aliases, Mixed;
    std::mt19937 Rng(17);
    for (size_t I = 1; I <= 300; ++I) {
        Chain.emplace_back(I, 'x');
        Aliases.emplace_back(300, 'x');
        Aliases.back()[I - 1] = 0;
        for (size_t J = 0; J < 3; ++J) {
            Mixed.emplace_back(I + 1, 'x');
            Mixed.back()[0] = char(J);
            Mixed.back()[I] = char(Rng());
        }
    }
    std::shuffle(Chain.begin(), Chain.end(), Rng);
    Test(Chain);
    Test(Aliases);
    Test(Mixed);
    // Three independently varying bytes in a single shuffle window.
    std::vector<std::string> Window;
    for (size_t I = 0; I < 64; ++I) {
        Window.emplace_back(32, 'x');
        for (size_t J = 0; J < 3; ++J) {
            Window.back()[18 + 6 * J] += char((I >> (2 * J)) & 3);
        }
    }
    Test(Window);
    Window.clear();
    for (size_t I = 0; I < 1024; ++I) {
        Window.emplace_back(32, 'x');
        Window.back()[28] = char(I >> 8);
        Window.back()[30] = char(I);
    }
    Test(Window);
#ifdef PH_STRING_CHANGE_THREAD_DEFAULTS
    // Run last. Only this test process changes the pthread defaults.
    pthread_attr_t Attributes;
    Check(!pthread_attr_init(&Attributes));
    Check(!pthread_attr_setdetachstate(&Attributes, PTHREAD_CREATE_DETACHED));
    Check(!pthread_setattr_default_np(&Attributes));
    Check(!pthread_attr_destroy(&Attributes));
    PhString Detached({"alpha", "alphabet"});
    Check(Detached.UsesChm());
    Check(Detached.Find("alpha") == 0 && Detached.Find("beta") == PhString::Miss);
    Check(Detached.Shortest("alphabet") == 0 && Detached.Longest("alphabet") == 1);
#endif
    return 0;
} catch (const std::exception &Error) {
    std::fprintf(stderr, "%s\n", Error.what());
    return 1;
}

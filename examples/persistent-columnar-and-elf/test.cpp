// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "build.hpp"
#include "files.hpp"
#include <algorithm>
#include <random>
#include <unordered_map>

using namespace persistent;

static_assert(WriteSize(17) == 17);
static_assert(WriteSize(size_t{1} << 30) == (1u << 30));
static_assert(WriteSize(size_t{1} << 31) == (1u << 30));
static_assert(WriteSize((size_t{1} << 32) + 1) == (1u << 30));

template<class F>
static void Reject(F Attempt)
{
    try {
        Attempt();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::logic_error("Invalid input accepted");
}

static void TestShortWrites()
{
    const uint8_t Data[] = {3, 1, 4, 1, 5};
    std::vector<uint8_t> Output;
    int Calls = 0;
    auto Sink = [&](const uint8_t *Next, uint32_t Chunk) -> int {
        ++Calls;
#ifndef _WIN32
        if (Calls == 2) {
            errno = EINTR;
            return -1;
        }
#endif
        const auto Count = std::min<uint32_t>(2, Chunk);
        Output.insert(Output.end(), Next, Next + Count);
        return int(Count);
    };
    Require(WriteAll(Data, sizeof(Data), Sink) &&
            Output.size() == sizeof(Data) &&
            !std::memcmp(Output.data(), Data, sizeof(Data)), "Short write");
    Require(!WriteAll(Data, sizeof(Data),
                      [](const uint8_t *, uint32_t) { return 0; }),
            "Zero-length write accepted");
}

static void TestBatches(const View &Index, const std::vector<Key> &Keys)
{
    std::vector<Key> Inputs(1027);
    for (size_t I = 0; I < Inputs.size(); ++I) {
        Inputs[I] = I % 3 ? Keys[I % Keys.size()] : Key(I + 1);
    }
    Index.FindBatch(nullptr, 0, nullptr);
    Index.Probe(nullptr, 0, nullptr);
    for (size_t N : {1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 1027}) {
        std::vector<Row> Out(N + 2, 17);
        Index.FindBatch(Inputs.data(), N, Out.data() + 1);
        std::vector<Row> Selected(N + 2, 17);
        Index.Probe(Inputs.data(), N, Selected.data() + 1);
        Require(Selected == Out, "Probe mismatch");
        Require(Out.front() == 17 && Out.back() == 17, "Batch overrun");
        for (size_t I = 0; I < N; ++I) {
            Require(Out[I + 1] == Index.Find(Inputs[I]), "Batch mismatch");
        }
    }
}

int main()
{
    TestShortWrites();
    Reject([] { Build({}); });
    Reject([] { Build({1, 2, 1}); });

    std::mt19937_64 Random(172);
    for (size_t N : {1, 2, 17, 63, 64, 65, 4010, 16384, 16385, 300276}) {
        std::vector<Key> Keys(N);
        for (size_t I = 0; I < N; ++I) {
            Keys[I] = Key(I) << 32;
        }
        if (N > 1) {
            Keys.back() = UINT64_MAX;
        }
        std::shuffle(Keys.begin(), Keys.end(), Random);
        std::unordered_map<Key, Row> Oracle;
        for (size_t I = 0; I < N; ++I) {
            Oracle.emplace(Keys[I], Row(I));
        }
        auto Bytes = Build(Keys);
        auto Copy = Bytes;
        const View Index(Copy.data(), Copy.size());
        TestBatches(Index, Keys);
        auto Unaligned = Bytes;
        Unaligned.insert(Unaligned.begin(), 0);
        TestBatches(View(Unaligned.data() + 1, Bytes.size()), Keys);
        std::vector<Row> All(N, Miss);
        Index.FindBatch(Keys.data(), N, All.data());
        for (size_t I = 0; I < N; ++I) {
            Require(All[I] == I, "Wrong batch ordinal");
        }
        for (const auto &Pair : Oracle) {
            Require(Index.Find(Pair.first) == Pair.second, "Wrong ordinal");
        }
        for (size_t I = 0; I < 10000; ++I) {
            const auto Probe = Random();
            const auto It = Oracle.find(Probe);
            Require(Index.Find(Probe) == (It == Oracle.end() ? Miss : It->second),
                    "False match");
        }
        for (const auto Size : {size_t(0), sizeof(Header) - 1,
                                Bytes.size() - 1}) {
            Reject([&] { View(Bytes.data(), Size); });
        }
        Bytes.push_back(0);
        Reject([&] { View(Bytes.data(), Bytes.size()); });
        Bytes.pop_back();
        for (size_t I = 0; I < sizeof(Header); ++I) {
            Bytes[I] ^= 1;
            Reject([&] { View(Bytes.data(), Bytes.size()); });
            Bytes[I] ^= 1;
        }
        auto Corrupt = Bytes;
        std::fill(Corrupt.begin() + sizeof(Header),
                  Corrupt.begin() + Index.L.Keys, 0xff);
        const View Broken(Corrupt.data(), Corrupt.size());
        TestBatches(Broken, Keys);
        for (auto K : Keys) {
            const Row Result = Broken.Find(K);
            Require(Result == Miss || Keys.at(Result) == K, "Bad remap");
        }
        // Keep the pilots and keys intact. UINT32_MAX would already be
        // indistinguishable from a miss even without the bounds check.
        auto BadRows = Bytes;
        const Row Invalid = Row(N);
        for (size_t I = 0; I < N; ++I) {
            std::memcpy(BadRows.data() + Index.L.Rows + I * sizeof(Row),
                        &Invalid, sizeof(Invalid));
        }
        const View BadIndex(BadRows.data(), BadRows.size());
        TestBatches(BadIndex, Keys);
        for (auto K : Keys) {
            Require(BadIndex.Find(K) == Miss, "Invalid row id");
        }
        // Test geometry independently of accidental checksum damage.
        auto BadHeader = Index.H;
        BadHeader.Parts = UINT32_MAX;
        BadHeader.Buckets = UINT32_MAX;
        BadHeader.Checksum = Checksum(BadHeader);
        std::memcpy(Bytes.data(), &BadHeader, sizeof(BadHeader));
        Reject([&] { View(Bytes.data(), Bytes.size()); });
    }
}

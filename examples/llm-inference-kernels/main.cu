/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

    Synthetic lookup microbenchmarks for inference workloads.

--*/

#include "embedding.cuh"
#include "transitions.cuh"
#include <charconv>

namespace llm {

static_assert(sizeof(size_t) >= 8);
static_assert(Triple(0x1fffff, 0x1fffff, 0x1fffff) == (UINT64_MAX >> 1));
static_assert(Continuation(1, 2, 3, 4) == 0x0001000200030004ULL);

// Check the fields where an all-ones sentinel would hide a missing store.
void CheckPoison()
{
    Buffer<Transition> Rejected(1);
    Buffer<Draft> Last(1);
    Buffer<uint4> First(1);
    Rejected.Poison();
    Last.Poison();
    First.Poison();
    Require(Rejected.Read()[0].Next != Miss &&
            Last.Read()[0].Tokens != UINT64_MAX &&
            First.Read()[0].z != Pattern(0, 0).z, "ambiguous output poison");
}

// With one slot, the nonmember Context(121) must alias Context(0).
// Both have low byte 222 after Mix. No builder seed affects this test.
void CheckCollision()
{
    constexpr Row Width = 32;
    Batch B(1, 1, 0);
    B.Keys[0] = Context(121);
    Require(uint8_t(Mix(Context(0))) == 222 &&
            uint8_t(Mix(B.Keys[0])) == 222, "bad collision fixture");
    const Buffer<uint8_t> PilotByte(std::vector<uint8_t>{0});
    const Buffer<uint8_t> Tag(std::vector<uint8_t>{222});
    const Buffer<Row> Id(std::vector<Row>{0});
    const Buffer<Key> Probe(B.Keys);
    const Index Single{nullptr, PilotByte.Data, 0, 1, 1, 1, 1};
    const Approximate<uint8_t> Find{Single, Tag.Data, Id.Data};
    Buffer<uint4> RowData(Width), Out(Width);
    Fill<<<1, Width>>>(RowData.Data, 0, Width, Width);
    Check(cudaGetLastError());
    Out.Poison();
    engram_lookup<false><<<1, Width>>>(Find, Probe.Data, 1, RowData.Data,
                                      Width, Out.Data);
    Check(cudaGetLastError());
    Require(Validate(Out.Read(), B, 1, Width, false, "tag8") == 1,
            "expected one false accept");
}

void Drafts(Row N, bool Smoke)
{
    Buffer<Key> Keys(Contexts(N));
    std::vector<Key> Words(N);
    for (Row I = 0; I < N; ++I) {
        Words[I] = Continuation(uint16_t(I), uint16_t(I >> 16),
                                uint16_t(I + 2), uint16_t(I + 3));
    }
    Words.front() = 0;
    Words.back() = UINT64_MAX;
    const Buffer<Key> Values(Words);
    ExactMethods(Keys, [&](auto Find, const Method &M) {
        for (Row Q : {1, 2, 4, 8, 16, 32, 64, 128, 256, 511, 512}) {
            for (Row Pct : {0, 50, 100}) {
                const Batch B(N, Q, Pct);
                const Buffer<Key> Queries(B.Keys);
                Buffer<Draft> Out(Q);
                Out.Poison();
                const auto Pass = Time([&] {
                    speculative_ngram_draft<<<Blocks(Q), Threads>>>(
                        Find, Queries.Data, Q, Values.Data, Out.Data);
                }, Smoke ? 1 : 100);
                const auto Result = Out.Read();
                for (Row I = 0; I < Q; ++I) {
                    const Row Id = B.Expected[I];
                    const Key Want = Id == Miss ? 0 : Words[Id];
                    Require(Result[I].Present == (Id != Miss) &&
                            Result[I].Tokens == Want, "wrong draft");
                }
                Report("draft", N, Q, Pct, "device", "u16", 4, M,
                       N * sizeof(Key), Pass, B.Misses, 0,
                       (Q - B.Misses) * sizeof(Key));
            }
        }
    });
}

size_t Number(const std::string &Text, size_t Max)
{
    size_t Value = 0;
    const auto End = Text.data() + Text.size();
    const auto Parsed = std::from_chars(Text.data(), End, Value);
    Require(Parsed.ec == std::errc{} && Parsed.ptr == End &&
            Value > 0 && Value <= Max, "number out of range");
    return Value;
}

int Run(int Argc, char **Argv)
{
    const std::string Op = Argc > 1 ? Argv[1] : "";
    const bool Rows = Op == "embedding";
    Require((Argc == 2 && (Op == "smoke" || Op == "dfa")) ||
            (Argc == 3 && Op == "draft") || (Argc == 7 && Rows),
            "use smoke, dfa, draft N or embedding N DIM fp8|bf16 "
            "device|mapped PAYLOAD_BYTE_LIMIT");
    const Row N = Argc > 2 ? Row(Number(Argv[2], 250000000)) : 4096;
    Require(N >= 2, "need at least two contexts");
    Row Dim = 512;
    bool Mapped = false;
    bool Bf16 = false;
    size_t Budget = 16 << 20;
    if (Rows) {
        Dim = Row(Number(Argv[3], 2048));
        Require(Dim == 512 || Dim == 1024 || Dim == 2048,
                "dimension must be 512, 1024 or 2048");
        Bf16 = std::string(Argv[4]) == "bf16";
        Require(Bf16 || std::string(Argv[4]) == "fp8", "bad format");
        Mapped = std::string(Argv[5]) == "mapped";
        Require(Mapped || std::string(Argv[5]) == "device", "bad placement");
        Budget = Number(Argv[6], SIZE_MAX);
        Require(size_t(N) * Dim * (Bf16 ? 2 : 1) <= Budget,
                "row storage exceeds specified byte budget");
    }

    int Count = 0;
    const auto Status = cudaGetDeviceCount(&Count);
    if (Status == cudaErrorNoDevice || Status == cudaErrorInsufficientDriver ||
        (Status == cudaSuccess && !Count)) {
        return 77;
    }
    Check(Status);
    int Pools = 0;
    Check(cudaDeviceGetAttribute(&Pools, cudaDevAttrMemoryPoolsSupported, 0));
    if (!Pools) {
        return 77;
    }

    std::cout << "op,keys,queries,hit_pct,placement,format,dimension,method,"
                 "build_ns,probe_ns,index_bytes,payload_bytes,total_bytes,"
                 "misses,false_accepts,read_bytes" << std::endl;
    Require(bool(std::cout), "CSV header write failed");
    // Pay first-use CUDA module costs before collecting setup times.
    if (Op == "dfa" || Op == "smoke") {
        Dfa(257, 9, 11, 257, true, true);
    }
    if (Op != "dfa") {
        const Buffer<Key> Sample(Contexts(4096));
        const auto Ignore = [](auto, const Method &) {};
        ExactMethods(Sample, Ignore);
        if (Op != "draft") {
            Tags<uint8_t>(Sample, Ignore);
            Tags<uint16_t>(Sample, Ignore);
            Tags<uint32_t>(Sample, Ignore);
        }
    }
    Check(cudaDeviceSynchronize());
    if (Rows) {
        Embedding(N, Dim, Bf16, Mapped, Budget, false);
    } else if (Op == "draft") {
        Drafts(N, false);
    } else if (Op == "dfa") {
        for (Row Degree : {26, 262, 2621, 26214}) {
            for (Row Candidates : {32, 4096, 262144}) {
                Dfa(262144, 32, Degree, Candidates, false);
            }
        }
    } else {
        CheckPoison();
        CheckCollision();
        Embedding(N, 512, false, false, Budget, true);
        Embedding(N, 2048, true, true, Budget, true);
        Drafts(N, true);
        const auto Full = Dfa(257, 9, 11, 257, true);
        const auto Sampled = Dfa(257, 9, 11, 31, true);
        Require(Full == Sampled, "candidate count changed DFA");
    }
    Check(cudaDeviceSynchronize());
    return 0;
}

} // namespace llm

int main(int Argc, char **Argv)
{
    try {
        return llm::Run(Argc, Argv);
    } catch (const std::exception &Error) {
        std::cerr << Error.what() << '\n';
        return 1;
    }
}

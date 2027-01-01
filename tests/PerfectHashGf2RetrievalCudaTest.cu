/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashGf2RetrievalCudaTest.cu

Abstract:

    Exercise static retrieval, exact membership and isolated edge rejection.
    Check linear forms and graph orientation independently on the host.

--*/

#include <PerfectHash/PerfectHashGf2Retrieval.cuh>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace PerfectHash::Gf2;

#define CHECK(Expression)                                                  \
    do {                                                                   \
        if (!(Expression)) {                                               \
            fprintf(stderr, "Line %d failed %s\n", __LINE__, #Expression); \
            return false;                                                  \
        }                                                                  \
    } while (0)

#define CUDA_CHECK(Expression)                                    \
    do {                                                          \
        cudaError_t Error = (Expression);                         \
        if (Error != cudaSuccess) {                               \
            fprintf(stderr, "Line %d failed %s (%s)\n", __LINE__, \
                    #Expression, cudaGetErrorString(Error));      \
            return false;                                         \
        }                                                         \
    } while (0)

typedef struct _HALF_MAP {
    int Vertex[64];
    uint64_t Singletons;
} HALF_MAP;

typedef struct _PAIR_CASE {
    uint64_t Left;
    uint64_t Right;
    unsigned int Result;
} PAIR_CASE;

static
__global__
void
FilterPairs(
    _Inout_updates_(Count) PAIR_CASE *Pairs,
    _In_ unsigned int Count
    )
{
    unsigned int Index = blockIdx.x * blockDim.x + threadIdx.x;

    if (Index < Count) {
        PAIR_CASE &Pair = Pairs[Index];

        Pair.Result = HasIsolatedEdge(Pair.Left, Pair.Right);
    }
}

static
bool
Augment(
    _In_ const int (*Endpoints)[2],
    _In_ int Edge,
    _Inout_ int *Owner,
    _Inout_ bool *Seen
    )
{
    int Side;

    for (Side = 0; Side < 2; Side++) {
        int Vertex = Endpoints[Edge][Side];

        if (!Seen[Vertex]) {
            Seen[Vertex] = true;
            if (Owner[Vertex] < 0 ||
                Augment(Endpoints, Owner[Vertex], Owner, Seen)) {
                Owner[Vertex] = Edge;
                return true;
            }
        }
    }
    return false;
}

static
int
FindRoot(
    _In_ const int *Parent,
    _In_ int Vertex
    )
{
    while (Parent[Vertex] != Vertex) {
        Vertex = Parent[Vertex];
    }
    return Vertex;
}

static
bool
CheckPair(
    _In_ const HALF_MAP &Left,
    _In_ const HALF_MAP &Right,
    _In_ int Count
    )
{
    int Endpoints[64][2];
    int Degree[64] = {};
    int Balance[64] = {};
    int Parent[64], Owner[64], Index;
    bool Isolated = false, Matched = true, Balanced = true;
    bool Rejected = HasIsolatedEdge(Left.Singletons, Right.Singletons);

    for (Index = 0; Index < Count; Index++) {
        int First = Left.Vertex[Index];
        int Second = Right.Vertex[Index] + Count / 2;

        Endpoints[Index][0] = First;
        Endpoints[Index][1] = Second;
        Degree[First]++;
        Degree[Second]++;
        Parent[Index] = Index;
        Owner[Index] = -1;
    }

    //
    // Match every graph independently, including early rejects.
    // Union-find requires one edge per vertex in each component.
    //

    for (Index = 0; Index < Count; Index++) {
        int First = Endpoints[Index][0];
        int Second = Endpoints[Index][1];
        bool Seen[64] = {};

        Isolated |= Degree[First] == 1 && Degree[Second] == 1;
        Matched = Matched && Augment(Endpoints, Index, Owner, Seen);
        Parent[FindRoot(Parent, First)] = FindRoot(Parent, Second);
    }
    for (Index = 0; Index < Count; Index++) {
        Balance[FindRoot(Parent, Endpoints[Index][0])]++;
        Balance[FindRoot(Parent, Index)]--;
    }
    for (Index = 0; Index < Count; Index++) {
        Balanced &= Balance[Index] == 0;
    }
    CHECK(Rejected == Isolated);
    CHECK(Balanced == Matched);
    CHECK((!Rejected && Balanced) == Matched);
    return true;
}

static
bool
TestPairs()
{
    std::vector<PAIR_CASE> Pairs;
    PAIR_CASE *DevicePairs = nullptr;
    size_t Bytes;
    unsigned int NumberOfPairs, PairIndex;
    const int Sizes[] = {4, 6, 64};
    int SizeIndex;

    for (SizeIndex = 0; SizeIndex < 3; SizeIndex++) {
        int Count = Sizes[SizeIndex];
        size_t First, Second;
        std::vector<HALF_MAP> Maps;
        int Limit = Count == 4 ? 16 : Count == 6 ? 729 : 3;
        int Code;

        //
        // Enumerate all onto maps for four and six edges. At 64 edges
        // include no singletons and singletons at bits 62 and 63.
        //

        for (Code = 0; Code < Limit; Code++) {
            HALF_MAP Map = {};
            int Digits = Code, Index, Width = Count / 2;
            bool Onto = true;

            for (Index = 0; Index < Count; Index++) {
                Map.Vertex[Index] = (Count == 64 ? Index : Digits) % Width;
                Digits /= Width;
            }
            if (Count == 64 && Code) {
                Map.Vertex[32 - Code] = 0;
            }
            for (Index = 0; Index < Width; Index++) {
                Onto &= std::count(Map.Vertex, Map.Vertex + Count, Index) > 0;
            }
            if (!Onto) {
                continue;
            }
            for (Index = 0; Index < Count; Index++) {
                if (std::count(Map.Vertex, Map.Vertex + Count,
                               Map.Vertex[Index]) == 1) {
                    Map.Singletons |= uint64_t{1} << Index;
                }
            }
            Maps.push_back(Map);
        }
        CHECK(Maps.size() == (Count == 4 ? 14u : Count == 6 ? 540u : 3u));
        for (First = 0; First < Maps.size(); First++) {
            for (Second = 0; Second < Maps.size(); Second++) {
                const HALF_MAP &Left = Maps[First];
                const HALF_MAP &Right = Maps[Second];

                CHECK(CheckPair(Left, Right, Count));
                Pairs.push_back({Left.Singletons, Right.Singletons, 2});
            }
        }
    }
    Bytes = Pairs.size() * sizeof(PAIR_CASE);
    NumberOfPairs = static_cast<unsigned int>(Pairs.size());
    CUDA_CHECK(cudaMalloc(&DevicePairs, Bytes));
    CUDA_CHECK(cudaMemcpy(DevicePairs, Pairs.data(), Bytes,
                          cudaMemcpyHostToDevice));
    FilterPairs<<<(NumberOfPairs + 127) / 128, 128>>>(DevicePairs,
                                                      NumberOfPairs);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(Pairs.data(), DevicePairs, Bytes,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(DevicePairs));
    for (PairIndex = 0; PairIndex < NumberOfPairs; PairIndex++) {
        const PAIR_CASE &Pair = Pairs[PairIndex];

        CHECK(Pair.Result == (unsigned int)HasIsolatedEdge(Pair.Left,
                                                           Pair.Right));
    }
    return true;
}

//
// Scalar evaluation uses absolute positions in the transposed table,
// without funnel shifts, padding reads or cooperative reduction.
//

template<uint32_t Bits>
uint32_t
Evaluate(
    _In_ uint32_t Key,
    _In_ VIEW View,
    _In_ const std::vector<uint32_t> &Offsets,
    _In_ const std::vector<uint32_t> &Stripes
    )
{
    uint32_t Band, Start, End, Seed, Position, Value = 0;

    if (!View.Count) {
        return 0;
    }
    Band = Detail::Mix(Key ^ View.Salt) % View.Bands;
    Start = Offsets[Band] & MaxKeys;
    End = Offsets[Band + 1] & MaxKeys;
    Seed = Offsets[Band] >> 24;
    for (Position = Start; Position < End; Position++) {
        uint32_t Row = Position - Start;
        uint32_t Word = Detail::Word(Key, Seed, Row / 32);
        uint32_t Bit;

        if ((Word >> (Row & 31)) & 1) {
            for (Bit = 0; Bit < Bits; Bit++) {
                uint32_t Plane = Stripes[(Position / 32) * Bits + Bit];

                Value ^= ((Plane >> (Position & 31)) & 1) << Bit;
            }
        }
    }
    return Value;
}

template<uint32_t Bits>
bool
TestSize(
    _Inout_ TABLE<Bits> &Table,
    _Inout_ WORKSPACE &Work,
    _In_ uint32_t Count
    )
{
    constexpr uint32_t Misses = 8191;
    uint32_t Queries = Count + Misses;
    std::vector<uint32_t> Keys(Count), Probes(Queries), Sorted;
    std::vector<uint16_t> Payloads(Count), Results(Queries);
    std::vector<uint32_t> Guarded(Queries), Offsets, Stripes;
    Detail::BUFFER<uint32_t> Input, Output;
    Detail::BUFFER<uint16_t> Values;
    VIEW View;
    uint32_t Index, Candidate = 0;

    //
    // For 129 keys force every key into band zero on the first salt.
    // For 159, place a full 128-row band after 31 rows. Its last 31
    // coefficients spill into the fifth stripe. For 100, leave the last
    // band empty and exercise probes beyond the last nonempty band.
    //

    for (Index = 0; Index < Count; Index++) {
        if (Count == 129 || Count == 159 || Count == 100) {
            uint32_t Band = Count == 159 && Index >= 31;

            while ((Detail::Mix(Candidate ^ 1) & 1) != Band) {
                Candidate++;
            }
        }
        //
        // Construct 129 aligned runs of 128 keys, each containing a key
        // in band zero. XOR salts below 128 preserve every run, hence
        // every band count. A full-width retry must break this symmetry.
        //

        if (Count == 16512 && Index % 128 == 0) {
            while (Detail::Mix(Candidate) % 197 != 0) {
                Candidate += 128;
            }
        }
        Keys[Index] = Count == 8193 ? 2 * Index + 1 : Candidate++;
        Payloads[Index] = uint16_t((Index * 131u + 7) & ((1u << Bits) - 1));
        Probes[Count - 1 - Index] = Keys[Index];
    }
    if (Count) {
        Payloads[0] = uint16_t((1u << Bits) - 1);
        Payloads[Count / 2] = Payloads[0];
    }
    for (Index = Count; Index < Queries; Index++) {
        uint32_t Offset = Index - Count;

        // Include misses below the minimum and between consecutive keys.
        Probes[Index] = Count == 8193 ? 2 * Offset : UINT32_MAX - Offset;
    }

    CUDA_CHECK(Input.Resize(Queries));
    CUDA_CHECK(Output.Resize(Queries));
    CUDA_CHECK(Values.Resize(Queries));
    if (Count) {
        CUDA_CHECK(cudaMemcpy(Input.Data, Keys.data(), Count * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(Values.Data, Payloads.data(),
                              Count * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(Table.Build(Work, Count ? Input.Data : nullptr,
                           Count ? Values.Data : nullptr, Count));
    View = Table.View();
    CHECK(View.Count == Count && View.Bands == (Count + 83) / 84);
    CHECK(View.Salt != 0);
    if (Count == 129 || Count == 16512) {
        CHECK(View.Salt == Detail::Mix(2));
    } else if (Count <= 159) {
        CHECK(View.Salt == 1);
    }
    if (Count) {
        Offsets.resize(((View.Bands + 1 + 3) / 4) * 4);
        Stripes.resize(((Count + 31) / 32 + 4) * Bits);
        CUDA_CHECK(cudaMemcpy(Offsets.data(), View.Offsets,
                              Offsets.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(Stripes.data(), View.Stripes,
                              Stripes.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        CHECK((Offsets[0] & MaxKeys) == 0);
        for (Index = View.Bands; Index < Offsets.size(); Index++) {
            CHECK(Offsets[Index] == Count);
        }
        for (Index = 0; Index < View.Bands; Index++) {
            uint32_t Start = Offsets[Index] & MaxKeys;
            uint32_t End = Offsets[Index + 1] & MaxKeys;

            CHECK(End >= Start && End - Start <= 128);
        }
        if (Count == 159) {
            CHECK((Offsets[1] & MaxKeys) == 31);
        }
        if (Count == 100) {
            CHECK((Offsets[1] & MaxKeys) == Count);
        }
        if (Count == 262144) {
            CHECK(Table.SizeInBytes() * 8 <= Count * (Bits + 0.5));
            CHECK(std::any_of(Offsets.begin(), Offsets.end(),
                              [](uint32_t Entry) { return Entry > MaxKeys; }));
        }
    }
    CHECK(Table.SizeInBytes() == sizeof(VIEW) +
          (Offsets.size() + Stripes.size()) * sizeof(uint32_t));

    //
    // Build inputs are no longer needed. Overwrite them with the sorted
    // sidecar and query results, then probe both hits and misses.
    //

    Sorted = Keys;
    std::sort(Sorted.begin(), Sorted.end());
    if (Count) {
        CUDA_CHECK(cudaMemcpy(Input.Data, Sorted.data(), Count * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(Output.Data, Probes.data(), Queries * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(Table.Lookup(nullptr, nullptr, 0));
    CUDA_CHECK(Table.Lookup(Output.Data, Values.Data, Queries));
    CUDA_CHECK(cudaMemcpy(Results.data(), Values.Data, Queries * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost));
    {
        Detail::BUFFER<uint32_t> Checked;

        CUDA_CHECK(Checked.Resize(Queries));
        CUDA_CHECK(Table.LookupGuarded(Output.Data, Checked.Data, Queries,
                                       Count ? Input.Data : nullptr));
        CUDA_CHECK(cudaMemcpy(Guarded.data(), Checked.Data,
                              Queries * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    for (Index = 0; Index < Count; Index++) {
        CHECK(Results[Index] == Payloads[Count - 1 - Index]);
        CHECK(Guarded[Index] == Results[Index]);
    }
    for (Index = Count; Index < Queries; Index++) {
        CHECK(Guarded[Index] == UINT32_MAX);
        CHECK(Results[Index] == Evaluate<Bits>(Probes[Index], View,
                                               Offsets, Stripes));
    }
    return true;
}

template<uint32_t Bits>
bool
TestRetrieval()
{
    const uint32_t Sizes[] = {0, 1, 31, 32, 33, 100, 129, 159,
                              8193, 16512, 262144, 0};
    WORKSPACE Work;
    TABLE<Bits> Table;
    Detail::BUFFER<uint32_t> Keys;
    Detail::BUFFER<uint16_t> Values;
    size_t Index;

    CHECK(Table.Lookup(nullptr, nullptr, 0) == cudaErrorInvalidValue);
    for (Index = 0; Index < sizeof(Sizes) / sizeof(Sizes[0]); Index++) {
        CHECK(TestSize(Table, Work, Sizes[Index]));
    }
    CUDA_CHECK(Keys.Resize(2));
    CUDA_CHECK(Values.Resize(2));
    CUDA_CHECK(cudaMemset(Keys.Data, 0, 2 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(Values.Data, 0, 2 * sizeof(uint16_t)));
    CHECK(Table.Build(Work, Keys.Data, Values.Data, MaxKeys + 1) ==
          cudaErrorInvalidValue);
    CHECK(Table.Build(Work, nullptr, Values.Data, 1) == cudaErrorInvalidValue);
    CHECK(Table.Build(Work, Keys.Data, nullptr, 1) == cudaErrorInvalidValue);
    CUDA_CHECK(Table.Build(Work, Keys.Data, Values.Data, 1));
    CHECK(Table.Lookup(nullptr, Values.Data, 1) == cudaErrorInvalidValue);
    CHECK(Table.Lookup(Keys.Data, nullptr, 1) == cudaErrorInvalidValue);
    CHECK(Table.LookupGuarded(Keys.Data, Keys.Data + 1, 1, nullptr) ==
          cudaErrorInvalidValue);

    // Duplicate rows force local rank exhaustion on every salt.
    CHECK(Table.Build(Work, Keys.Data, Values.Data, 2) == cudaErrorInvalidValue);
    CHECK(Table.View().Salt == 0);
    CHECK(Table.Lookup(Keys.Data, Values.Data, 1) == cudaErrorInvalidValue);
    if (Bits == 8) {
        CUDA_CHECK(cudaMemset(Values.Data, 255, sizeof(uint16_t)));
        CHECK(Table.Build(Work, Keys.Data, Values.Data, 1) ==
              cudaErrorInvalidValue);
    }
    return TestSize(Table, Work, 33);
}

//
// Keep intentional runtime errors separate from the sanitizer test.
//

static
bool
TestErrorRecovery()
{
    WORKSPACE Work;
    TABLE<8> Table;
    Detail::BUFFER<uint32_t> Keys;
    Detail::BUFFER<uint16_t> Values;
    uint16_t Payload = 42;

    CUDA_CHECK(Keys.Resize(1));
    CUDA_CHECK(Values.Resize(1));
    CUDA_CHECK(cudaMemset(Keys.Data, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(Values.Data, &Payload, sizeof(Payload),
                          cudaMemcpyHostToDevice));
    CHECK(cudaSetDevice(-1) == cudaErrorInvalidDevice);
    CHECK(cudaPeekAtLastError() == cudaErrorInvalidDevice);
    CUDA_CHECK(Table.Build(Work, Keys.Data, Values.Data, 1));
    CUDA_CHECK(cudaMemset(Values.Data, 0, sizeof(Payload)));
    CHECK(cudaSetDevice(-1) == cudaErrorInvalidDevice);
    CHECK(cudaPeekAtLastError() == cudaErrorInvalidDevice);
    CUDA_CHECK(Table.Lookup(Keys.Data, Values.Data, 1));
    CUDA_CHECK(cudaMemcpy(&Payload, Values.Data, sizeof(Payload),
                          cudaMemcpyDeviceToHost));
    CHECK(Payload == 42);
    return true;
}

} // namespace

int
main(
    _In_ int Argc,
    _In_reads_(Argc) char **Argv
    )
{
    int Devices = 0;
    cudaError_t Status = cudaGetDeviceCount(&Devices);

    if (Status == cudaErrorNoDevice || Status == cudaErrorInsufficientDriver ||
        (Status == cudaSuccess && Devices == 0)) {
        return 77;
    }
    if (Status != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(Status));
        return 1;
    }
    if (Argc == 2 && std::strcmp(Argv[1], "--error-recovery") == 0) {
        return TestErrorRecovery() ? 0 : 1;
    }
    return TestPairs() && TestRetrieval<8>() && TestRetrieval<16>() ? 0 : 1;
}

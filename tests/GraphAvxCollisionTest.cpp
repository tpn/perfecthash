/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphAvxCollisionTest.cpp

Abstract:

    Compare each x64 SIMD HashKeys entry point with the C hash routines.
    Check every output byte, including the untouched suffix after a
    self-loop collision.

--*/

#ifndef EXTERN_C_BEGIN
#define EXTERN_C_BEGIN extern "C" {
#define EXTERN_C_END }
#endif

EXTERN_C_BEGIN
#include "stdafx.h"

#define DECLARE_AVX_HASH(Name)                           \
    extern GRAPH_HASH_KEYS GraphHashKeys##Name##_AVX2;   \
    extern GRAPH_HASH_KEYS GraphHashKeys16##Name##_AVX2; \
    extern GRAPH_HASH_KEYS GraphHashKeys##Name##_AVX512; \
    extern GRAPH_HASH_KEYS GraphHashKeys16##Name##_AVX512;

PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(DECLARE_AVX_HASH)
#undef DECLARE_AVX_HASH
EXTERN_C_END

#include <stdio.h>
#include <string.h>

namespace {

static GRAPH Graph;
static PERFECT_HASH_CONTEXT Context;
static PERFECT_HASH_TABLE Table;

typedef struct _HASH_RUNNERS {
    PGRAPH_HASH_KEYS Narrow;
    PGRAPH_HASH_KEYS Wide;
    PERFECT_HASH_HASH_FUNCTION_ID HashId;
} HASH_RUNNERS;

#define AVX2_RUNNERS(Name)                                            \
    { GraphHashKeys16##Name##_AVX2, GraphHashKeys##Name##_AVX2,       \
      PerfectHashHash##Name##FunctionId },
#define AVX512_RUNNERS(Name)                                          \
    { GraphHashKeys16##Name##_AVX512, GraphHashKeys##Name##_AVX512,   \
      PerfectHashHash##Name##FunctionId },

constexpr HASH_RUNNERS Avx2[] = {
    PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(AVX2_RUNNERS)
};
constexpr HASH_RUNNERS Avx512[] = {
    PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(AVX512_RUNNERS)
};
#undef AVX2_RUNNERS
#undef AVX512_RUNNERS

enum class LayoutKind {
    Classic,
    Bipartite,
    Symmetric,
    Asymmetric
};

#if defined(_MSC_VER) && defined(__clang__)
__attribute__((target("xsave")))
#endif
static
bool
HostSupports(
    _In_ bool UseAvx512
    )
{
#ifdef _MSC_VER
    int Registers[4];
    ULONG Required = 1u << 5;
    ULONGLONG State = UseAvx512 ? 0xE6u : 0x6u;

    __cpuid(Registers, 0);
    if (Registers[0] < 7) {
        return false;
    }
    __cpuid(Registers, 1);
    if ((Registers[2] & (3 << 27)) != (3 << 27) ||
        (_xgetbv(0) & State) != State) {
        return false;
    }
    if (UseAvx512) {
        // AVX-512F, DQ, CD, BW and VL.
        Required |= (1u << 16) | (1u << 17) | (1u << 28) |
                    (1u << 30) | (1u << 31);
    }
    __cpuidex(Registers, 7, 0);
    return ((ULONG)Registers[1] & Required) == Required;
#else
    return __builtin_cpu_supports("avx2") &&
           (!UseAvx512 || (__builtin_cpu_supports("avx512f") &&
                           __builtin_cpu_supports("avx512dq") &&
                           __builtin_cpu_supports("avx512cd") &&
                           __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("avx512vl")));
#endif
}

template<typename PairType>
PairType
ReferencePair(
    _In_ KEY Key
    )
{
    PairType Pair;
    const ULONG Mask = Table.State.UsingFastRange ? 0u : Table.HashMask;

    if constexpr (sizeof(PairType) == sizeof(VERTEX16_PAIR)) {
        Pair.AsULong = PhChm01HashPair16(&Table, Key, Graph.Seeds,
                                         (USHORT)Mask);
    } else {
        Pair.AsULongLong = PhChm01HashPair32(&Table, Key, Graph.Seeds,
                                             Mask);
    }
    return Pair;
}

template<typename PairType>
bool
CheckLayout(
    _In_ LayoutKind Layout,
    _In_ PGRAPH_HASH_KEYS Runner,
    _In_ bool SmallMask = false
    )
{
    constexpr bool Narrow = sizeof(PairType) == sizeof(VERTEX16_PAIR);
    constexpr ULONG MaxKeys = 64 + 31;
    const bool Bipartite = Layout != LayoutKind::Classic;
    const ULONG Shift = (Narrow ? 16u : 14u) + (Bipartite ? 1u : 0u);
    KEY CollisionKey = 0;
    KEY Keys[MaxKeys];
    PairType Reference[MaxKeys];
    PairType Expected[MaxKeys + 2];
    PairType Actual[MaxKeys + 2];
    ULONG Index = 0;
    ULONG Candidate;
    ULONG Count;
    ULONG Lane;

    Table.State.UsingAssigned16 = Narrow;
    Graph.Flags.UsingAssigned16 = Narrow;
    if constexpr (Narrow) {
        Graph.Vertex16Pairs = Actual + 1;
    } else {
        Graph.VertexPairs = Actual + 1;
    }

    Table.State.UsingBipartite = Bipartite;
    Table.State.UsingFastRange = Layout >= LayoutKind::Symmetric;
    if (Table.State.UsingFastRange) {
        Table.Bank2Elements = Narrow ? 32576u : 105008u;
        Table.Bank1Elements = Layout == LayoutKind::Asymmetric ?
            (Narrow ? 12320u : 46096u) : Table.Bank2Elements;
    } else {
        Table.HashMask = 0xFFFFFFFFu >> Shift;
        Table.Bank1Elements = Table.HashMask + 1u;
    }
    Graph.Seed3Bytes.Byte1 = (BYTE)Shift;

    if (SmallMask) {
        //
        // With shifts 9 and 13, key 594 gives 0x952 and 0x26152.
        // These differ even in the low words but both map to 0x152
        // under the 11-bit vertex mask.
        //

        Graph.Seed3Bytes.Byte1 = 9;
        Graph.Seed3Bytes.Byte2 = 13;
        Table.HashMask = 0x7FFu;
        Table.Bank1Elements = Table.HashMask + 1u;
        CollisionKey = 594;
    }

    //
    // Build a collision-free sequence for this specific layout and width.
    //

    for (Candidate = 1; Index < MaxKeys && Candidate < 4096; ++Candidate) {
        const KEY Key = Candidate * 0x9E3779B9u;
        const auto Pair = ReferencePair<PairType>(Key);

        if (Pair.Vertex1 != Pair.Vertex2) {
            Keys[Index] = Key;
            Reference[Index++] = Pair;
        }
    }
    if (Index != MaxKeys) {
        fprintf(stderr, "Could not construct noncolliding AVX fixture\n");
        return false;
    }

    //
    // Include short inputs and up to four full AVX-512 vectors followed
    // by 0..31 keys. Zero hashes to (0, 0) in the classic graph and
    // (0, Bank1Elements) in each disjoint layout. Lane == Count checks
    // the original sequence. Guard both ends of the unaligned output.
    //

    for (Count = 0; Count <= MaxKeys; ++Count) {
        Graph.NumberOfKeys = Count;
        for (Lane = 0; Lane <= Count; ++Lane) {
            const bool Inject = Lane < Count;
            const bool Collision = Inject && !Bipartite;
            const HRESULT Status = Collision ?
                PH_E_GRAPH_VERTEX_COLLISION_FAILURE : S_OK;
            const KEY Saved = Inject ? Keys[Lane] : 0u;
            HRESULT Result;

            memset(Expected, 0x9D, sizeof(Expected));
            memset(Actual, 0x9D, sizeof(Actual));
            memcpy(Expected + 1, Reference,
                   (Collision ? Lane : Count) * sizeof(PairType));

            if (Inject) {
                Keys[Lane] = CollisionKey;
                if (Bipartite) {
                    Expected[Lane + 1].Vertex1 = 0;
                    Expected[Lane + 1].Vertex2 =
                        (decltype(PairType::Vertex2))Table.Bank1Elements;
                }
            }
            Result = Runner(&Graph, Count, Keys);
            if (Inject) {
                Keys[Lane] = Saved;
            }
            if (Result != Status ||
                memcmp(Actual, Expected, sizeof(Actual)) != 0) {
                fprintf(stderr,
                        "AVX mismatch hash=%u bits=%u layout=%u count=%u "
                        "lane=%u expected=0x%08x actual=0x%08x\n",
                        (unsigned)Table.HashFunctionId, Narrow ? 16u : 32u,
                        (unsigned)Layout, (unsigned)Count, (unsigned)Lane,
                        (unsigned)Status, (unsigned)Result);
                for (Index = 0; Index < ARRAYSIZE(Actual); ++Index) {
                    if (memcmp(&Actual[Index], &Expected[Index],
                               sizeof(PairType)) != 0) {
                        fprintf(stderr, "Pair %d expected=(%u,%u) "
                                "actual=(%u,%u)\n",
                                (int)Index - 1,
                                (unsigned)Expected[Index].Vertex1,
                                (unsigned)Expected[Index].Vertex2,
                                (unsigned)Actual[Index].Vertex1,
                                (unsigned)Actual[Index].Vertex2);
                        break;
                    }
                }
                return false;
            }
        }
    }
    return true;
}

static
bool
CheckMatrix(
    _In_ bool UseAvx512
    )
{
    constexpr BYTE Rotates[][2] = { { 13, 29 }, { 0, 31 }, { 31, 0 } };
    constexpr LayoutKind Layouts[] = {
        LayoutKind::Classic, LayoutKind::Bipartite,
        LayoutKind::Symmetric, LayoutKind::Asymmetric
    };

    Graph.Context = &Context;
    Graph.KeysFileName = L"<avx>";
    Context.Table = &Table;
    Table.Context = &Context;
    QueryPerformanceFrequency(&Context.Frequency);
    Graph.Seed1 = 0xE7DD8DA3u;
    Graph.Seed2 = 0xA1BE901Bu;
    Graph.Seed3 = 0;
    Graph.Seed4 = 0xD445A349u;
    Graph.Seed5 = 0x85BC199Du;

    for (const auto &Runners : (UseAvx512 ? Avx512 : Avx2)) {
        Table.HashFunctionId = Runners.HashId;
        Graph.NumberOfSeeds = HashRoutineNumberOfSeeds[Runners.HashId];

        if (Runners.HashId == PerfectHashHashMultiplyShiftRFunctionId &&
            !CheckLayout<VERTEX16_PAIR>(LayoutKind::Classic,
                                        Runners.Narrow,
                                        true)) {
            return false;
        }

        for (const auto &Counts : Rotates) {
            Graph.Seed3Bytes.Byte2 = Counts[0];
            Graph.Seed3Bytes.Byte3 = Counts[1];
            for (const auto Layout : Layouts) {
                if (!CheckLayout<VERTEX16_PAIR>(Layout, Runners.Narrow) ||
                    !CheckLayout<VERTEX_PAIR>(Layout, Runners.Wide)) {
                    return false;
                }
            }
        }
    }
    return true;
}

}

int
main(
    int ArgumentCount,
    char **Arguments
    )
{
    bool UseAvx512;
    bool Passed;

    if (ArgumentCount != 2 ||
        (strcmp(Arguments[1], "AVX2") && strcmp(Arguments[1], "AVX512"))) {
        return 1;
    }
    UseAvx512 = strcmp(Arguments[1], "AVX512") == 0;
    if (!HostSupports(UseAvx512)) {
        return 77;
    }

    InitializeSRWLock(&Graph.Lock);
    AcquireSRWLockExclusive(&Graph.Lock);
    Passed = CheckMatrix(UseAvx512);
    ReleaseSRWLockExclusive(&Graph.Lock);
    return Passed ? 0 : 1;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

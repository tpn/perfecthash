/*++

Copyright (c) 2022-2026 Trent Nelson <trent@trent.me>

Module Name:

    GraphAvx.c

Abstract:

    This module implements AVX2 and AVX-512 vectorized GraphHashKeys and
    GraphHashKeys16 routines across all six curated PerfectHash hash functions:
    MultiplyShiftR, MultiplyShiftRX, Mulshrolate2RX, Mulshrolate4RX,
    XorShiftMultiplyRX, and MultiplyXorShiftMultiplyRX, supporting standard
    power-of-two CHM, bipartite power-of-two CHM, and Lemire FastRange32
    bipartite CHM.

    All functions carry explicit per-function target attributes so portable
    builds (-DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF) compile cleanly while runtime
    CPUID + OSXSAVE dispatch selects the optimal ISA at execution time.

--*/

#include "stdafx.h"
#include "PerfectHashEventsPrivate.h"

#if defined(_M_AMD64) || defined(_M_X64) || defined(__x86_64__)

#if defined(__GNUC__) || defined(__clang__)
#define PH_TARGET_AVX2 __attribute__((target("avx2")))
#define PH_TARGET_AVX512 \
    __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512cd")))
#define PH_INLINE_AVX2 static inline __attribute__((always_inline, target("avx2")))
#define PH_INLINE_AVX512 \
    static inline __attribute__((always_inline, target("avx512f,avx512bw,avx512vl,avx512dq,avx512cd")))
#else
#define PH_TARGET_AVX2
#define PH_TARGET_AVX512
#define PH_INLINE_AVX2 FORCEINLINE
#define PH_INLINE_AVX512 FORCEINLINE
#endif

static const ULONG PhAvx512InterleaveLowIdx[16] = {
    0, 16, 1, 17, 2, 18, 3, 19,
    4, 20, 5, 21, 6, 22, 7, 23
};

static const ULONG PhAvx512InterleaveHighIdx[16] = {
    8,  24, 9,  25, 10, 26, 11, 27,
    12, 28, 13, 29, 14, 30, 15, 31
};

PH_INLINE_AVX2
__m256i
PhAvx2RotateRight32(
    __m256i Value,
    __m128i RightShiftCount,
    __m128i LeftShiftCount
    )
{
    return _mm256_or_si256(_mm256_srl_epi32(Value, RightShiftCount),
                           _mm256_sll_epi32(Value, LeftShiftCount));
}

PH_INLINE_AVX2
__m256i
PhAvx2FastRange32(
    __m256i Value,
    __m256i Range
    )
{
    __m256i Even = _mm256_srli_epi64(_mm256_mul_epu32(Value, Range), 32);
    __m256i Odd = _mm256_mul_epu32(_mm256_srli_epi64(Value, 32), Range);
    return _mm256_blend_epi32(Even, Odd, 0xAA);
}

PH_INLINE_AVX512
__m512i
PhAvx512FastRange32(
    __m512i Value,
    __m512i Range
    )
{
    __m512i Even = _mm512_srli_epi64(_mm512_mul_epu32(Value, Range), 32);
    __m512i Odd = _mm512_mul_epu32(_mm512_srli_epi64(Value, 32), Range);
    return _mm512_mask_blend_epi32((__mmask16)0xAAAAu, Even, Odd);
}

// ---------------------------------------------------------------------------
// AVX2 32-bit Vertex-Pair HashKeys Generator
// ---------------------------------------------------------------------------

#define DEFINE_GRAPH_HASH_KEYS_AVX2(Name, AVX2_VEC_BODY, AVX2_FR_BODY, SCALAR_BODY) \
_Must_inspect_result_                                                          \
_Success_(return >= 0)                                                         \
_Requires_exclusive_lock_held_(Graph->Lock)                                    \
PH_TARGET_AVX2                                                                 \
HRESULT                                                                        \
GraphHashKeys##Name##_AVX2(                                                    \
    _In_ PGRAPH Graph,                                                         \
    _In_ ULONG NumberOfKeys,                                                   \
    _In_reads_(NumberOfKeys) PKEY Keys                                         \
    )                                                                          \
{                                                                              \
    KEY Key = 0;                                                               \
    EDGE Edge;                                                                 \
    ULONG Mask;                                                                \
    ULONG NumberOfYmmWords;                                                    \
    ULONG TrailingKeys;                                                        \
    PULONG Seeds;                                                              \
    PEDGE Edges;                                                               \
    HRESULT Result = S_OK;                                                     \
    PULONGLONG VertexPairs;                                                    \
    PPERFECT_HASH_TABLE Table;                                                 \
    ULONG Vertex1;                                                             \
    ULONG Vertex2;                                                             \
    ULONG Seed1;                                                               \
    ULONG Seed2;                                                               \
    ULONG Seed4;                                                               \
    ULONG Seed5;                                                               \
    ULONG_BYTES Seed3;                                                         \
    ULONG Rot1;                                                                \
    ULONG Rot2;                                                                \
    ULONG MsrRot1;                                                             \
    ULONG MsrRot2;                                                             \
    BOOLEAN UsingFastRange;                                                    \
    BOOLEAN UsingBipartite;                                                    \
    ULARGE_INTEGER Pair;                                                       \
    __m256i *VertexPairsYmm;                                                   \
    __m256i Seed1Ymm;                                                          \
    __m256i Seed2Ymm;                                                          \
    __m256i Seed4Ymm;                                                          \
    __m256i Seed5Ymm;                                                          \
    __m256i HashMaskYmm;                                                       \
    __m256i BipartiteOffsetYmm;                                                \
    __m128i Shift1Xmm;                                                         \
    __m128i Shift2Xmm;                                                         \
    __m128i Rot1RightXmm;                                                      \
    __m128i Rot1LeftXmm;                                                       \
    __m128i Rot2RightXmm;                                                      \
    __m128i Rot2LeftXmm;                                                       \
    __m128i MsrRot1RightXmm;                                                   \
    __m128i MsrRot1LeftXmm;                                                    \
    __m128i MsrRot2RightXmm;                                                   \
    __m128i MsrRot2LeftXmm;                                                    \
                                                                               \
    DECL_GRAPH_COUNTER_LOCAL_VARS();                                           \
                                                                               \
    Table = Graph->Context->Table;                                             \
    Mask = Table->HashMask;                                                    \
    UsingFastRange = (Table->State.UsingFastRange != FALSE);                   \
    UsingBipartite = (Table->State.UsingBipartite != FALSE);                   \
    Edges = (PEDGE)Keys;                                                       \
    VertexPairs = (PULONGLONG)Graph->VertexPairs;                              \
    VertexPairsYmm = (__m256i *)VertexPairs;                                   \
    NumberOfYmmWords = NumberOfKeys >> 3;                                      \
    TrailingKeys = NumberOfKeys & 7u;                                          \
                                                                               \
    Seeds = &Graph->FirstSeed;                                                 \
    Seed1 = Seeds[0];                                                          \
    Seed2 = Seeds[1];                                                          \
    Seed3.AsULong = Seeds[2];                                                  \
    Seed4 = (Graph->NumberOfSeeds >= 4) ? Seeds[3] : 0;                        \
    Seed5 = (Graph->NumberOfSeeds >= 5) ? Seeds[4] : 0;                        \
    Rot1 = (ULONG)Seed3.Byte2 & 31u;                                           \
    Rot2 = (ULONG)Seed3.Byte3 & 31u;                                           \
    MsrRot1 = (ULONG)Seed3.Byte1 & 31u;                                        \
    MsrRot2 = (ULONG)Seed3.Byte2 & 31u;                                        \
                                                                               \
    Seed1Ymm = _mm256_set1_epi32((int)Seed1);                                  \
    Seed2Ymm = _mm256_set1_epi32((int)Seed2);                                  \
    Seed4Ymm = _mm256_set1_epi32((int)Seed4);                                  \
    Seed5Ymm = _mm256_set1_epi32((int)Seed5);                                  \
    HashMaskYmm = _mm256_set1_epi32((int)Mask);                                \
    BipartiteOffsetYmm = _mm256_set1_epi32((int)Table->HashModulus);           \
    Shift1Xmm = _mm_cvtsi32_si128((int)(Seed3.Byte1 & 31u));                   \
    Shift2Xmm = _mm_cvtsi32_si128((int)(Seed3.Byte2 & 31u));                   \
    Rot1RightXmm = _mm_cvtsi32_si128((int)Rot1);                               \
    Rot1LeftXmm = _mm_cvtsi32_si128((int)((32u - Rot1) & 31u));                \
    Rot2RightXmm = _mm_cvtsi32_si128((int)Rot2);                               \
    Rot2LeftXmm = _mm_cvtsi32_si128((int)((32u - Rot2) & 31u));                \
    MsrRot1RightXmm = _mm_cvtsi32_si128((int)MsrRot1);                         \
    MsrRot1LeftXmm = _mm_cvtsi32_si128((int)((32u - MsrRot1) & 31u));          \
    MsrRot2RightXmm = _mm_cvtsi32_si128((int)MsrRot2);                         \
    MsrRot2LeftXmm = _mm_cvtsi32_si128((int)((32u - MsrRot2) & 31u));          \
    (void)Seed4Ymm;                                                            \
    (void)Seed5Ymm;                                                            \
    (void)HashMaskYmm;                                                         \
    (void)BipartiteOffsetYmm;                                                  \
    (void)Shift1Xmm;                                                           \
    (void)Shift2Xmm;                                                           \
    (void)Rot1RightXmm;                                                        \
    (void)Rot1LeftXmm;                                                         \
    (void)Rot2RightXmm;                                                        \
    (void)Rot2LeftXmm;                                                         \
    (void)MsrRot1RightXmm;                                                     \
    (void)MsrRot1LeftXmm;                                                      \
    (void)MsrRot2RightXmm;                                                     \
    (void)MsrRot2LeftXmm;                                                      \
                                                                               \
    START_GRAPH_COUNTER();                                                     \
                                                                               \
    if (UsingFastRange) {                                                      \
        for (Edge = 0; Edge < NumberOfYmmWords; Edge++, Edges += 8) {          \
            __m256i KeysYmm = _mm256_loadu_si256((const __m256i *)Edges);      \
            __m256i U1Ymm;                                                     \
            __m256i U2Ymm;                                                     \
            __m256i Vertex1Ymm;                                                \
            __m256i Vertex2Ymm;                                                \
            __m256i UnpackLo;                                                  \
            __m256i UnpackHi;                                                  \
                                                                               \
            AVX2_FR_BODY                                                       \
            Vertex1Ymm = PhAvx2FastRange32(U1Ymm, HashMaskYmm);                \
            Vertex2Ymm = _mm256_add_epi32(                                     \
                PhAvx2FastRange32(U2Ymm, HashMaskYmm),                         \
                HashMaskYmm);                                                  \
                                                                               \
            UnpackLo = _mm256_unpacklo_epi32(Vertex1Ymm, Vertex2Ymm);          \
            UnpackHi = _mm256_unpackhi_epi32(Vertex1Ymm, Vertex2Ymm);          \
            _mm256_storeu_si256(                                               \
                VertexPairsYmm,                                                \
                _mm256_permute2x128_si256(UnpackLo, UnpackHi, 0x20));          \
            _mm256_storeu_si256(                                               \
                VertexPairsYmm + 1,                                            \
                _mm256_permute2x128_si256(UnpackLo, UnpackHi, 0x31));          \
            VertexPairsYmm += 2;                                               \
        }                                                                      \
    } else if (UsingBipartite) {                                               \
        for (Edge = 0; Edge < NumberOfYmmWords; Edge++, Edges += 8) {          \
            __m256i KeysYmm = _mm256_loadu_si256((const __m256i *)Edges);      \
            __m256i Vertex1Ymm;                                                \
            __m256i Vertex2Ymm;                                                \
            __m256i UnpackLo;                                                  \
            __m256i UnpackHi;                                                  \
                                                                               \
            AVX2_VEC_BODY                                                      \
            Vertex2Ymm = _mm256_add_epi32(Vertex2Ymm, BipartiteOffsetYmm);     \
                                                                               \
            UnpackLo = _mm256_unpacklo_epi32(Vertex1Ymm, Vertex2Ymm);          \
            UnpackHi = _mm256_unpackhi_epi32(Vertex1Ymm, Vertex2Ymm);          \
            _mm256_storeu_si256(                                               \
                VertexPairsYmm,                                                \
                _mm256_permute2x128_si256(UnpackLo, UnpackHi, 0x20));          \
            _mm256_storeu_si256(                                               \
                VertexPairsYmm + 1,                                            \
                _mm256_permute2x128_si256(UnpackLo, UnpackHi, 0x31));          \
            VertexPairsYmm += 2;                                               \
        }                                                                      \
    } else {                                                                   \
        for (Edge = 0; Edge < NumberOfYmmWords; Edge++, Edges += 8) {          \
            __m256i KeysYmm = _mm256_loadu_si256((const __m256i *)Edges);      \
            __m256i Vertex1Ymm;                                                \
            __m256i Vertex2Ymm;                                                \
            __m256i UnpackLo;                                                  \
            __m256i UnpackHi;                                                  \
                                                                               \
            AVX2_VEC_BODY                                                      \
                                                                               \
            if (_mm256_movemask_epi8(                                          \
                    _mm256_cmpeq_epi32(Vertex1Ymm, Vertex2Ymm)) != 0) {        \
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;                  \
                goto End;                                                      \
            }                                                                  \
                                                                               \
            UnpackLo = _mm256_unpacklo_epi32(Vertex1Ymm, Vertex2Ymm);          \
            UnpackHi = _mm256_unpackhi_epi32(Vertex1Ymm, Vertex2Ymm);          \
            _mm256_storeu_si256(                                               \
                VertexPairsYmm,                                                \
                _mm256_permute2x128_si256(UnpackLo, UnpackHi, 0x20));          \
            _mm256_storeu_si256(                                               \
                VertexPairsYmm + 1,                                            \
                _mm256_permute2x128_si256(UnpackLo, UnpackHi, 0x31));          \
            VertexPairsYmm += 2;                                               \
        }                                                                      \
    }                                                                          \
                                                                               \
    if (TrailingKeys > 0) {                                                    \
        VertexPairs = (PULONGLONG)VertexPairsYmm;                              \
        if (UsingFastRange || UsingBipartite) {                                \
            for (Edge = 0; Edge < TrailingKeys; Edge++) {                      \
                Key = *Edges++;                                                \
                Pair.QuadPart = PhChm01HashPair32(Table, Key, Seeds, Mask);    \
                *VertexPairs++ = Pair.QuadPart;                                \
            }                                                                  \
        } else {                                                               \
            for (Edge = 0; Edge < TrailingKeys; Edge++) {                      \
                Key = *Edges++;                                                \
                SCALAR_BODY                                                    \
                if (Vertex1 == Vertex2) {                                      \
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;              \
                    goto End;                                                  \
                }                                                              \
                Pair.LowPart = Vertex1;                                        \
                Pair.HighPart = Vertex2;                                       \
                *VertexPairs++ = Pair.QuadPart;                                \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
End:                                                                           \
    STOP_GRAPH_COUNTER(HashKeys);                                              \
    EVENT_WRITE_GRAPH(HashKeys);                                               \
    Result = GraphPostHashKeys(Result, Graph);                                 \
    return Result;                                                             \
}

// ---------------------------------------------------------------------------
// AVX2 16-bit Vertex-Pair (Assigned16) HashKeys Generator
// ---------------------------------------------------------------------------

#define DEFINE_GRAPH_HASH_KEYS16_AVX2(Name, AVX2_VEC_BODY, AVX2_FR_BODY, SCALAR_BODY) \
_Must_inspect_result_                                                          \
_Success_(return >= 0)                                                         \
_Requires_exclusive_lock_held_(Graph->Lock)                                    \
PH_TARGET_AVX2                                                                 \
HRESULT                                                                        \
GraphHashKeys16##Name##_AVX2(                                                  \
    _In_ PGRAPH Graph,                                                         \
    _In_ ULONG NumberOfKeys,                                                   \
    _In_reads_(NumberOfKeys) PKEY Keys                                         \
    )                                                                          \
{                                                                              \
    KEY Key = 0;                                                               \
    EDGE Edge;                                                                 \
    ULONG Mask;                                                                \
    ULONG NumberOfYmmWords;                                                    \
    ULONG TrailingKeys;                                                        \
    PULONG Seeds;                                                              \
    PEDGE Edges;                                                               \
    HRESULT Result = S_OK;                                                     \
    PULONG VertexPairs;                                                        \
    PPERFECT_HASH_TABLE Table;                                                 \
    ULONG Vertex1;                                                             \
    ULONG Vertex2;                                                             \
    ULONG Seed1;                                                               \
    ULONG Seed2;                                                               \
    ULONG Seed4;                                                               \
    ULONG Seed5;                                                               \
    ULONG_BYTES Seed3;                                                         \
    ULONG Rot1;                                                                \
    ULONG Rot2;                                                                \
    ULONG MsrRot1;                                                             \
    ULONG MsrRot2;                                                             \
    BOOLEAN UsingFastRange;                                                    \
    BOOLEAN UsingBipartite;                                                    \
    ULONG_INTEGER Pair;                                                        \
    __m256i *VertexPairsYmm;                                                   \
    __m256i Seed1Ymm;                                                          \
    __m256i Seed2Ymm;                                                          \
    __m256i Seed4Ymm;                                                          \
    __m256i Seed5Ymm;                                                          \
    __m256i HashMaskYmm;                                                       \
    __m256i BipartiteOffsetYmm;                                                \
    __m256i Mask16Ymm;                                                         \
    __m128i Shift1Xmm;                                                         \
    __m128i Shift2Xmm;                                                         \
    __m128i Rot1RightXmm;                                                      \
    __m128i Rot1LeftXmm;                                                       \
    __m128i Rot2RightXmm;                                                      \
    __m128i Rot2LeftXmm;                                                       \
    __m128i MsrRot1RightXmm;                                                   \
    __m128i MsrRot1LeftXmm;                                                    \
    __m128i MsrRot2RightXmm;                                                   \
    __m128i MsrRot2LeftXmm;                                                    \
                                                                               \
    DECL_GRAPH_COUNTER_LOCAL_VARS();                                           \
                                                                               \
    Table = Graph->Context->Table;                                             \
    UsingFastRange = (Table->State.UsingFastRange != FALSE);                   \
    UsingBipartite = (Table->State.UsingBipartite != FALSE);                   \
    Mask = (UsingFastRange || UsingBipartite)                                  \
        ? Table->HashMask                                                      \
        : (ULONG)(USHORT)Table->HashMask;                                      \
    Edges = (PEDGE)Keys;                                                       \
    VertexPairs = (PULONG)Graph->Vertex16Pairs;                                \
    VertexPairsYmm = (__m256i *)VertexPairs;                                   \
    NumberOfYmmWords = NumberOfKeys >> 3;                                      \
    TrailingKeys = NumberOfKeys & 7u;                                          \
                                                                               \
    Seeds = &Graph->FirstSeed;                                                 \
    Seed1 = Seeds[0];                                                          \
    Seed2 = Seeds[1];                                                          \
    Seed3.AsULong = Seeds[2];                                                  \
    Seed4 = (Graph->NumberOfSeeds >= 4) ? Seeds[3] : 0;                        \
    Seed5 = (Graph->NumberOfSeeds >= 5) ? Seeds[4] : 0;                        \
    Rot1 = (ULONG)Seed3.Byte2 & 31u;                                           \
    Rot2 = (ULONG)Seed3.Byte3 & 31u;                                           \
    MsrRot1 = (ULONG)Seed3.Byte1 & 31u;                                        \
    MsrRot2 = (ULONG)Seed3.Byte2 & 31u;                                        \
                                                                               \
    Seed1Ymm = _mm256_set1_epi32((int)Seed1);                                  \
    Seed2Ymm = _mm256_set1_epi32((int)Seed2);                                  \
    Seed4Ymm = _mm256_set1_epi32((int)Seed4);                                  \
    Seed5Ymm = _mm256_set1_epi32((int)Seed5);                                  \
    HashMaskYmm = _mm256_set1_epi32((int)Mask);                                \
    BipartiteOffsetYmm = _mm256_set1_epi32((int)Table->HashModulus);           \
    Mask16Ymm = _mm256_set1_epi32(0x0000FFFF);                                 \
    Shift1Xmm = _mm_cvtsi32_si128((int)(Seed3.Byte1 & 31u));                   \
    Shift2Xmm = _mm_cvtsi32_si128((int)(Seed3.Byte2 & 31u));                   \
    Rot1RightXmm = _mm_cvtsi32_si128((int)Rot1);                               \
    Rot1LeftXmm = _mm_cvtsi32_si128((int)((32u - Rot1) & 31u));                \
    Rot2RightXmm = _mm_cvtsi32_si128((int)Rot2);                               \
    Rot2LeftXmm = _mm_cvtsi32_si128((int)((32u - Rot2) & 31u));                \
    MsrRot1RightXmm = _mm_cvtsi32_si128((int)MsrRot1);                         \
    MsrRot1LeftXmm = _mm_cvtsi32_si128((int)((32u - MsrRot1) & 31u));          \
    MsrRot2RightXmm = _mm_cvtsi32_si128((int)MsrRot2);                         \
    MsrRot2LeftXmm = _mm_cvtsi32_si128((int)((32u - MsrRot2) & 31u));          \
    (void)Seed4Ymm;                                                            \
    (void)Seed5Ymm;                                                            \
    (void)HashMaskYmm;                                                         \
    (void)BipartiteOffsetYmm;                                                  \
    (void)Shift1Xmm;                                                           \
    (void)Shift2Xmm;                                                           \
    (void)Rot1RightXmm;                                                        \
    (void)Rot1LeftXmm;                                                         \
    (void)Rot2RightXmm;                                                        \
    (void)Rot2LeftXmm;                                                         \
    (void)MsrRot1RightXmm;                                                     \
    (void)MsrRot1LeftXmm;                                                      \
    (void)MsrRot2RightXmm;                                                     \
    (void)MsrRot2LeftXmm;                                                      \
                                                                               \
    START_GRAPH_COUNTER();                                                     \
                                                                               \
    if (UsingFastRange) {                                                      \
        for (Edge = 0; Edge < NumberOfYmmWords; Edge++, Edges += 8) {          \
            __m256i KeysYmm = _mm256_loadu_si256((const __m256i *)Edges);      \
            __m256i U1Ymm;                                                     \
            __m256i U2Ymm;                                                     \
            __m256i Vertex1Ymm;                                                \
            __m256i Vertex2Ymm;                                                \
            __m256i PackedYmm;                                                 \
                                                                               \
            AVX2_FR_BODY                                                       \
            Vertex1Ymm = _mm256_and_si256(                                     \
                PhAvx2FastRange32(U1Ymm, HashMaskYmm),                         \
                Mask16Ymm);                                                    \
            Vertex2Ymm = _mm256_and_si256(                                     \
                _mm256_add_epi32(PhAvx2FastRange32(U2Ymm, HashMaskYmm),        \
                                 HashMaskYmm),                                 \
                Mask16Ymm);                                                    \
                                                                               \
            PackedYmm = _mm256_or_si256(Vertex1Ymm,                            \
                                        _mm256_slli_epi32(Vertex2Ymm, 16));    \
            _mm256_storeu_si256(VertexPairsYmm++, PackedYmm);                  \
        }                                                                      \
    } else if (UsingBipartite) {                                               \
        for (Edge = 0; Edge < NumberOfYmmWords; Edge++, Edges += 8) {          \
            __m256i KeysYmm = _mm256_loadu_si256((const __m256i *)Edges);      \
            __m256i Vertex1Ymm;                                                \
            __m256i Vertex2Ymm;                                                \
            __m256i PackedYmm;                                                 \
                                                                               \
            AVX2_VEC_BODY                                                      \
            Vertex1Ymm = _mm256_and_si256(Vertex1Ymm, Mask16Ymm);              \
            Vertex2Ymm = _mm256_and_si256(                                     \
                _mm256_add_epi32(Vertex2Ymm, BipartiteOffsetYmm),              \
                Mask16Ymm);                                                    \
                                                                               \
            PackedYmm = _mm256_or_si256(Vertex1Ymm,                            \
                                        _mm256_slli_epi32(Vertex2Ymm, 16));    \
            _mm256_storeu_si256(VertexPairsYmm++, PackedYmm);                  \
        }                                                                      \
    } else {                                                                   \
        for (Edge = 0; Edge < NumberOfYmmWords; Edge++, Edges += 8) {          \
            __m256i KeysYmm = _mm256_loadu_si256((const __m256i *)Edges);      \
            __m256i Vertex1Ymm;                                                \
            __m256i Vertex2Ymm;                                                \
            __m256i PackedYmm;                                                 \
                                                                               \
            AVX2_VEC_BODY                                                      \
            Vertex1Ymm = _mm256_and_si256(Vertex1Ymm, Mask16Ymm);              \
            Vertex2Ymm = _mm256_and_si256(Vertex2Ymm, Mask16Ymm);              \
                                                                               \
            if (_mm256_movemask_epi8(                                          \
                    _mm256_cmpeq_epi32(Vertex1Ymm, Vertex2Ymm)) != 0) {        \
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;                  \
                goto End;                                                      \
            }                                                                  \
                                                                               \
            PackedYmm = _mm256_or_si256(Vertex1Ymm,                            \
                                        _mm256_slli_epi32(Vertex2Ymm, 16));    \
            _mm256_storeu_si256(VertexPairsYmm++, PackedYmm);                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    if (TrailingKeys > 0) {                                                    \
        VertexPairs = (PULONG)VertexPairsYmm;                                  \
        if (UsingFastRange || UsingBipartite) {                                \
            for (Edge = 0; Edge < TrailingKeys; Edge++) {                      \
                Key = *Edges++;                                                \
                *VertexPairs++ = PhChm01HashPair16(Table,                      \
                                                   Key,                        \
                                                   Seeds,                      \
                                                   (USHORT)Mask);              \
            }                                                                  \
        } else {                                                               \
            for (Edge = 0; Edge < TrailingKeys; Edge++) {                      \
                Key = *Edges++;                                                \
                SCALAR_BODY                                                    \
                Pair.LowPart = (USHORT)Vertex1;                                \
                Pair.HighPart = (USHORT)Vertex2;                               \
                if (Pair.LowPart == Pair.HighPart) {                           \
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;              \
                    goto End;                                                  \
                }                                                              \
                *VertexPairs++ = Pair.LongPart;                                \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
End:                                                                           \
    STOP_GRAPH_COUNTER(HashKeys);                                              \
    EVENT_WRITE_GRAPH(HashKeys);                                               \
    Result = GraphPostHashKeys(Result, Graph);                                 \
    return Result;                                                             \
}

// ---------------------------------------------------------------------------
// AVX-512 32-bit Vertex-Pair HashKeys Generator
// ---------------------------------------------------------------------------

#define DEFINE_GRAPH_HASH_KEYS_AVX512(Name, AVX512_VEC_BODY, AVX512_FR_BODY, SCALAR_BODY) \
_Must_inspect_result_                                                          \
_Success_(return >= 0)                                                         \
_Requires_exclusive_lock_held_(Graph->Lock)                                    \
PH_TARGET_AVX512                                                               \
HRESULT                                                                        \
GraphHashKeys##Name##_AVX512(                                                  \
    _In_ PGRAPH Graph,                                                         \
    _In_ ULONG NumberOfKeys,                                                   \
    _In_reads_(NumberOfKeys) PKEY Keys                                         \
    )                                                                          \
{                                                                              \
    KEY Key = 0;                                                               \
    EDGE Edge;                                                                 \
    ULONG Mask;                                                                \
    ULONG NumberOfZmmWords;                                                    \
    ULONG TrailingKeys;                                                        \
    PULONG Seeds;                                                              \
    PEDGE Edges;                                                               \
    HRESULT Result = S_OK;                                                     \
    PULONGLONG VertexPairs;                                                    \
    PPERFECT_HASH_TABLE Table;                                                 \
    ULONG Vertex1;                                                             \
    ULONG Vertex2;                                                             \
    ULONG Seed1;                                                               \
    ULONG Seed2;                                                               \
    ULONG Seed4;                                                               \
    ULONG Seed5;                                                               \
    ULONG_BYTES Seed3;                                                         \
    BOOLEAN UsingFastRange;                                                    \
    BOOLEAN UsingBipartite;                                                    \
    ULARGE_INTEGER Pair;                                                       \
    __m512i *VertexPairsZmm;                                                   \
    __m512i Seed1Zmm;                                                          \
    __m512i Seed2Zmm;                                                          \
    __m512i Seed4Zmm;                                                          \
    __m512i Seed5Zmm;                                                          \
    __m512i HashMaskZmm;                                                       \
    __m512i BipartiteOffsetZmm;                                                \
    __m512i Rot1Zmm;                                                           \
    __m512i Rot2Zmm;                                                           \
    __m512i MsrRot1Zmm;                                                        \
    __m512i MsrRot2Zmm;                                                        \
    __m512i Index1Zmm;                                                         \
    __m512i Index2Zmm;                                                         \
    __m128i Shift1Xmm;                                                         \
    __m128i Shift2Xmm;                                                         \
                                                                               \
    DECL_GRAPH_COUNTER_LOCAL_VARS();                                           \
                                                                               \
    Table = Graph->Context->Table;                                             \
    Mask = Table->HashMask;                                                    \
    UsingFastRange = (Table->State.UsingFastRange != FALSE);                   \
    UsingBipartite = (Table->State.UsingBipartite != FALSE);                   \
    Edges = (PEDGE)Keys;                                                       \
    VertexPairs = (PULONGLONG)Graph->VertexPairs;                              \
    VertexPairsZmm = (__m512i *)VertexPairs;                                   \
    NumberOfZmmWords = NumberOfKeys >> 4;                                      \
    TrailingKeys = NumberOfKeys & 15u;                                         \
                                                                               \
    Seeds = &Graph->FirstSeed;                                                 \
    Seed1 = Seeds[0];                                                          \
    Seed2 = Seeds[1];                                                          \
    Seed3.AsULong = Seeds[2];                                                  \
    Seed4 = (Graph->NumberOfSeeds >= 4) ? Seeds[3] : 0;                        \
    Seed5 = (Graph->NumberOfSeeds >= 5) ? Seeds[4] : 0;                        \
                                                                               \
    Seed1Zmm = _mm512_set1_epi32((int)Seed1);                                  \
    Seed2Zmm = _mm512_set1_epi32((int)Seed2);                                  \
    Seed4Zmm = _mm512_set1_epi32((int)Seed4);                                  \
    Seed5Zmm = _mm512_set1_epi32((int)Seed5);                                  \
    HashMaskZmm = _mm512_set1_epi32((int)Mask);                                \
    BipartiteOffsetZmm = _mm512_set1_epi32((int)Table->HashModulus);           \
    Rot1Zmm = _mm512_set1_epi32((int)(Seed3.Byte2 & 31u));                     \
    Rot2Zmm = _mm512_set1_epi32((int)(Seed3.Byte3 & 31u));                     \
    MsrRot1Zmm = _mm512_set1_epi32((int)(Seed3.Byte1 & 31u));                  \
    MsrRot2Zmm = _mm512_set1_epi32((int)(Seed3.Byte2 & 31u));                  \
    Shift1Xmm = _mm_cvtsi32_si128((int)(Seed3.Byte1 & 31u));                   \
    Shift2Xmm = _mm_cvtsi32_si128((int)(Seed3.Byte2 & 31u));                   \
    Index1Zmm = _mm512_loadu_si512((const __m512i *)&PhAvx512InterleaveLowIdx[0]); \
    Index2Zmm = _mm512_loadu_si512((const __m512i *)&PhAvx512InterleaveHighIdx[0]); \
    (void)Seed4Zmm;                                                            \
    (void)Seed5Zmm;                                                            \
    (void)HashMaskZmm;                                                         \
    (void)BipartiteOffsetZmm;                                                  \
    (void)Rot1Zmm;                                                             \
    (void)Rot2Zmm;                                                             \
    (void)MsrRot1Zmm;                                                          \
    (void)MsrRot2Zmm;                                                          \
    (void)Shift1Xmm;                                                           \
    (void)Shift2Xmm;                                                           \
                                                                               \
    START_GRAPH_COUNTER();                                                     \
                                                                               \
    if (UsingFastRange) {                                                      \
        for (Edge = 0; Edge < NumberOfZmmWords; Edge++, Edges += 16) {         \
            __m512i KeysZmm = _mm512_loadu_si512((const __m512i *)Edges);      \
            __m512i U1Zmm;                                                     \
            __m512i U2Zmm;                                                     \
            __m512i Vertex1Zmm;                                                \
            __m512i Vertex2Zmm;                                                \
                                                                               \
            AVX512_FR_BODY                                                     \
            Vertex1Zmm = PhAvx512FastRange32(U1Zmm, HashMaskZmm);              \
            Vertex2Zmm = _mm512_add_epi32(                                     \
                PhAvx512FastRange32(U2Zmm, HashMaskZmm),                       \
                HashMaskZmm);                                                  \
                                                                               \
            _mm512_storeu_si512(                                               \
                VertexPairsZmm,                                                \
                _mm512_permutex2var_epi32(Vertex1Zmm, Index1Zmm, Vertex2Zmm)); \
            _mm512_storeu_si512(                                               \
                VertexPairsZmm + 1,                                            \
                _mm512_permutex2var_epi32(Vertex1Zmm, Index2Zmm, Vertex2Zmm)); \
            VertexPairsZmm += 2;                                               \
        }                                                                      \
    } else if (UsingBipartite) {                                               \
        for (Edge = 0; Edge < NumberOfZmmWords; Edge++, Edges += 16) {         \
            __m512i KeysZmm = _mm512_loadu_si512((const __m512i *)Edges);      \
            __m512i Vertex1Zmm;                                                \
            __m512i Vertex2Zmm;                                                \
                                                                               \
            AVX512_VEC_BODY                                                    \
            Vertex2Zmm = _mm512_add_epi32(Vertex2Zmm, BipartiteOffsetZmm);     \
                                                                               \
            _mm512_storeu_si512(                                               \
                VertexPairsZmm,                                                \
                _mm512_permutex2var_epi32(Vertex1Zmm, Index1Zmm, Vertex2Zmm)); \
            _mm512_storeu_si512(                                               \
                VertexPairsZmm + 1,                                            \
                _mm512_permutex2var_epi32(Vertex1Zmm, Index2Zmm, Vertex2Zmm)); \
            VertexPairsZmm += 2;                                               \
        }                                                                      \
    } else {                                                                   \
        for (Edge = 0; Edge < NumberOfZmmWords; Edge++, Edges += 16) {         \
            __m512i KeysZmm = _mm512_loadu_si512((const __m512i *)Edges);      \
            __m512i Vertex1Zmm;                                                \
            __m512i Vertex2Zmm;                                                \
                                                                               \
            AVX512_VEC_BODY                                                    \
                                                                               \
            if (_mm512_cmpeq_epi32_mask(Vertex1Zmm, Vertex2Zmm) != 0) {        \
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;                  \
                goto End;                                                      \
            }                                                                  \
                                                                               \
            _mm512_storeu_si512(                                               \
                VertexPairsZmm,                                                \
                _mm512_permutex2var_epi32(Vertex1Zmm, Index1Zmm, Vertex2Zmm)); \
            _mm512_storeu_si512(                                               \
                VertexPairsZmm + 1,                                            \
                _mm512_permutex2var_epi32(Vertex1Zmm, Index2Zmm, Vertex2Zmm)); \
            VertexPairsZmm += 2;                                               \
        }                                                                      \
    }                                                                          \
                                                                               \
    if (TrailingKeys > 0) {                                                    \
        VertexPairs = (PULONGLONG)VertexPairsZmm;                              \
        if (UsingFastRange || UsingBipartite) {                                \
            for (Edge = 0; Edge < TrailingKeys; Edge++) {                      \
                Key = *Edges++;                                                \
                Pair.QuadPart = PhChm01HashPair32(Table, Key, Seeds, Mask);    \
                *VertexPairs++ = Pair.QuadPart;                                \
            }                                                                  \
        } else {                                                               \
            for (Edge = 0; Edge < TrailingKeys; Edge++) {                      \
                Key = *Edges++;                                                \
                SCALAR_BODY                                                    \
                if (Vertex1 == Vertex2) {                                      \
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;              \
                    goto End;                                                  \
                }                                                              \
                Pair.LowPart = Vertex1;                                        \
                Pair.HighPart = Vertex2;                                       \
                *VertexPairs++ = Pair.QuadPart;                                \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
End:                                                                           \
    STOP_GRAPH_COUNTER(HashKeys);                                              \
    EVENT_WRITE_GRAPH(HashKeys);                                               \
    Result = GraphPostHashKeys(Result, Graph);                                 \
    return Result;                                                             \
}

// ---------------------------------------------------------------------------
// AVX-512 16-bit Vertex-Pair (Assigned16) HashKeys Generator
// ---------------------------------------------------------------------------

#define DEFINE_GRAPH_HASH_KEYS16_AVX512(Name, AVX512_VEC_BODY, AVX512_FR_BODY, SCALAR_BODY) \
_Must_inspect_result_                                                          \
_Success_(return >= 0)                                                         \
_Requires_exclusive_lock_held_(Graph->Lock)                                    \
PH_TARGET_AVX512                                                               \
HRESULT                                                                        \
GraphHashKeys16##Name##_AVX512(                                                \
    _In_ PGRAPH Graph,                                                         \
    _In_ ULONG NumberOfKeys,                                                   \
    _In_reads_(NumberOfKeys) PKEY Keys                                         \
    )                                                                          \
{                                                                              \
    KEY Key = 0;                                                               \
    EDGE Edge;                                                                 \
    ULONG Mask;                                                                \
    ULONG NumberOfZmmWords;                                                    \
    ULONG TrailingKeys;                                                        \
    PULONG Seeds;                                                              \
    PEDGE Edges;                                                               \
    HRESULT Result = S_OK;                                                     \
    PULONG VertexPairs;                                                        \
    PPERFECT_HASH_TABLE Table;                                                 \
    ULONG Vertex1;                                                             \
    ULONG Vertex2;                                                             \
    ULONG Seed1;                                                               \
    ULONG Seed2;                                                               \
    ULONG Seed4;                                                               \
    ULONG Seed5;                                                               \
    ULONG_BYTES Seed3;                                                         \
    BOOLEAN UsingFastRange;                                                    \
    BOOLEAN UsingBipartite;                                                    \
    ULONG_INTEGER Pair;                                                        \
    __m512i *VertexPairsZmm;                                                   \
    __m512i Seed1Zmm;                                                          \
    __m512i Seed2Zmm;                                                          \
    __m512i Seed4Zmm;                                                          \
    __m512i Seed5Zmm;                                                          \
    __m512i HashMaskZmm;                                                       \
    __m512i BipartiteOffsetZmm;                                                \
    __m512i Mask16Zmm;                                                         \
    __m512i Rot1Zmm;                                                           \
    __m512i Rot2Zmm;                                                           \
    __m512i MsrRot1Zmm;                                                        \
    __m512i MsrRot2Zmm;                                                        \
    __m128i Shift1Xmm;                                                         \
    __m128i Shift2Xmm;                                                         \
                                                                               \
    DECL_GRAPH_COUNTER_LOCAL_VARS();                                           \
                                                                               \
    Table = Graph->Context->Table;                                             \
    UsingFastRange = (Table->State.UsingFastRange != FALSE);                   \
    UsingBipartite = (Table->State.UsingBipartite != FALSE);                   \
    Mask = (UsingFastRange || UsingBipartite)                                  \
        ? Table->HashMask                                                      \
        : (ULONG)(USHORT)Table->HashMask;                                      \
    Edges = (PEDGE)Keys;                                                       \
    VertexPairs = (PULONG)Graph->Vertex16Pairs;                                \
    VertexPairsZmm = (__m512i *)VertexPairs;                                   \
    NumberOfZmmWords = NumberOfKeys >> 4;                                      \
    TrailingKeys = NumberOfKeys & 15u;                                         \
                                                                               \
    Seeds = &Graph->FirstSeed;                                                 \
    Seed1 = Seeds[0];                                                          \
    Seed2 = Seeds[1];                                                          \
    Seed3.AsULong = Seeds[2];                                                  \
    Seed4 = (Graph->NumberOfSeeds >= 4) ? Seeds[3] : 0;                        \
    Seed5 = (Graph->NumberOfSeeds >= 5) ? Seeds[4] : 0;                        \
                                                                               \
    Seed1Zmm = _mm512_set1_epi32((int)Seed1);                                  \
    Seed2Zmm = _mm512_set1_epi32((int)Seed2);                                  \
    Seed4Zmm = _mm512_set1_epi32((int)Seed4);                                  \
    Seed5Zmm = _mm512_set1_epi32((int)Seed5);                                  \
    HashMaskZmm = _mm512_set1_epi32((int)Mask);                                \
    BipartiteOffsetZmm = _mm512_set1_epi32((int)Table->HashModulus);           \
    Mask16Zmm = _mm512_set1_epi32(0x0000FFFF);                                 \
    Rot1Zmm = _mm512_set1_epi32((int)(Seed3.Byte2 & 31u));                     \
    Rot2Zmm = _mm512_set1_epi32((int)(Seed3.Byte3 & 31u));                     \
    MsrRot1Zmm = _mm512_set1_epi32((int)(Seed3.Byte1 & 31u));                  \
    MsrRot2Zmm = _mm512_set1_epi32((int)(Seed3.Byte2 & 31u));                  \
    Shift1Xmm = _mm_cvtsi32_si128((int)(Seed3.Byte1 & 31u));                   \
    Shift2Xmm = _mm_cvtsi32_si128((int)(Seed3.Byte2 & 31u));                   \
    (void)Seed4Zmm;                                                            \
    (void)Seed5Zmm;                                                            \
    (void)HashMaskZmm;                                                         \
    (void)BipartiteOffsetZmm;                                                  \
    (void)Rot1Zmm;                                                             \
    (void)Rot2Zmm;                                                             \
    (void)MsrRot1Zmm;                                                          \
    (void)MsrRot2Zmm;                                                          \
    (void)Shift1Xmm;                                                           \
    (void)Shift2Xmm;                                                           \
                                                                               \
    START_GRAPH_COUNTER();                                                     \
                                                                               \
    if (UsingFastRange) {                                                      \
        for (Edge = 0; Edge < NumberOfZmmWords; Edge++, Edges += 16) {         \
            __m512i KeysZmm = _mm512_loadu_si512((const __m512i *)Edges);      \
            __m512i U1Zmm;                                                     \
            __m512i U2Zmm;                                                     \
            __m512i Vertex1Zmm;                                                \
            __m512i Vertex2Zmm;                                                \
            __m512i PackedZmm;                                                 \
                                                                               \
            AVX512_FR_BODY                                                     \
            Vertex1Zmm = _mm512_and_si512(                                     \
                PhAvx512FastRange32(U1Zmm, HashMaskZmm),                       \
                Mask16Zmm);                                                    \
            Vertex2Zmm = _mm512_and_si512(                                     \
                _mm512_add_epi32(PhAvx512FastRange32(U2Zmm, HashMaskZmm),      \
                                 HashMaskZmm),                                 \
                Mask16Zmm);                                                    \
                                                                               \
            PackedZmm = _mm512_or_si512(Vertex1Zmm,                            \
                                        _mm512_slli_epi32(Vertex2Zmm, 16));    \
            _mm512_storeu_si512(VertexPairsZmm++, PackedZmm);                  \
        }                                                                      \
    } else if (UsingBipartite) {                                               \
        for (Edge = 0; Edge < NumberOfZmmWords; Edge++, Edges += 16) {         \
            __m512i KeysZmm = _mm512_loadu_si512((const __m512i *)Edges);      \
            __m512i Vertex1Zmm;                                                \
            __m512i Vertex2Zmm;                                                \
            __m512i PackedZmm;                                                 \
                                                                               \
            AVX512_VEC_BODY                                                    \
            Vertex1Zmm = _mm512_and_si512(Vertex1Zmm, Mask16Zmm);              \
            Vertex2Zmm = _mm512_and_si512(                                     \
                _mm512_add_epi32(Vertex2Zmm, BipartiteOffsetZmm),              \
                Mask16Zmm);                                                    \
                                                                               \
            PackedZmm = _mm512_or_si512(Vertex1Zmm,                            \
                                        _mm512_slli_epi32(Vertex2Zmm, 16));    \
            _mm512_storeu_si512(VertexPairsZmm++, PackedZmm);                  \
        }                                                                      \
    } else {                                                                   \
        for (Edge = 0; Edge < NumberOfZmmWords; Edge++, Edges += 16) {         \
            __m512i KeysZmm = _mm512_loadu_si512((const __m512i *)Edges);      \
            __m512i Vertex1Zmm;                                                \
            __m512i Vertex2Zmm;                                                \
            __m512i PackedZmm;                                                 \
                                                                               \
            AVX512_VEC_BODY                                                    \
            Vertex1Zmm = _mm512_and_si512(Vertex1Zmm, Mask16Zmm);              \
            Vertex2Zmm = _mm512_and_si512(Vertex2Zmm, Mask16Zmm);              \
                                                                               \
            if (_mm512_cmpeq_epi32_mask(Vertex1Zmm, Vertex2Zmm) != 0) {        \
                Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;                  \
                goto End;                                                      \
            }                                                                  \
                                                                               \
            PackedZmm = _mm512_or_si512(Vertex1Zmm,                            \
                                        _mm512_slli_epi32(Vertex2Zmm, 16));    \
            _mm512_storeu_si512(VertexPairsZmm++, PackedZmm);                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    if (TrailingKeys > 0) {                                                    \
        VertexPairs = (PULONG)VertexPairsZmm;                                  \
        if (UsingFastRange || UsingBipartite) {                                \
            for (Edge = 0; Edge < TrailingKeys; Edge++) {                      \
                Key = *Edges++;                                                \
                *VertexPairs++ = PhChm01HashPair16(Table,                      \
                                                   Key,                        \
                                                   Seeds,                      \
                                                   (USHORT)Mask);              \
            }                                                                  \
        } else {                                                               \
            for (Edge = 0; Edge < TrailingKeys; Edge++) {                      \
                Key = *Edges++;                                                \
                SCALAR_BODY                                                    \
                Pair.LowPart = (USHORT)Vertex1;                                \
                Pair.HighPart = (USHORT)Vertex2;                               \
                if (Pair.LowPart == Pair.HighPart) {                           \
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;              \
                    goto End;                                                  \
                }                                                              \
                *VertexPairs++ = Pair.LongPart;                                \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
End:                                                                           \
    STOP_GRAPH_COUNTER(HashKeys);                                              \
    EVENT_WRITE_GRAPH(HashKeys);                                               \
    Result = GraphPostHashKeys(Result, Graph);                                 \
    return Result;                                                             \
}

// ---------------------------------------------------------------------------
// Per-Hash-Function Bodies (Bit-for-Bit Identical to PhChm01HashPair32/16)
// ---------------------------------------------------------------------------

// 1. MultiplyShiftR
#define AVX2_BODY_MSR                                                       \
    Vertex1Ymm = _mm256_and_si256(                                          \
        _mm256_srl_epi32(_mm256_mullo_epi32(KeysYmm, Seed1Ymm), Shift1Xmm), \
        HashMaskYmm);                                                       \
    Vertex2Ymm = _mm256_and_si256(                                          \
        _mm256_srl_epi32(_mm256_mullo_epi32(KeysYmm, Seed2Ymm), Shift2Xmm), \
        HashMaskYmm);

#define AVX2_FR_MSR                                            \
    U1Ymm = PhAvx2RotateRight32(                               \
        _mm256_mullo_epi32(KeysYmm, Seed1Ymm),                 \
        MsrRot1RightXmm,                                       \
        MsrRot1LeftXmm);                                       \
    U2Ymm = PhAvx2RotateRight32(                               \
        _mm256_mullo_epi32(KeysYmm, Seed2Ymm),                 \
        MsrRot2RightXmm,                                       \
        MsrRot2LeftXmm);

#define AVX512_BODY_MSR                                                     \
    Vertex1Zmm = _mm512_and_si512(                                          \
        _mm512_srl_epi32(_mm512_mullo_epi32(KeysZmm, Seed1Zmm), Shift1Xmm), \
        HashMaskZmm);                                                       \
    Vertex2Zmm = _mm512_and_si512(                                          \
        _mm512_srl_epi32(_mm512_mullo_epi32(KeysZmm, Seed2Zmm), Shift2Xmm), \
        HashMaskZmm);

#define AVX512_FR_MSR                                          \
    U1Zmm = _mm512_rorv_epi32(                                 \
        _mm512_mullo_epi32(KeysZmm, Seed1Zmm), MsrRot1Zmm);    \
    U2Zmm = _mm512_rorv_epi32(                                 \
        _mm512_mullo_epi32(KeysZmm, Seed2Zmm), MsrRot2Zmm);

#define SCALAR_BODY_MSR                                      \
    Vertex1 = ((Key * Seed1) >> (Seed3.Byte1 & 31u)) & Mask; \
    Vertex2 = ((Key * Seed2) >> (Seed3.Byte2 & 31u)) & Mask;

// 2. MultiplyShiftRX
#define AVX2_BODY_MSRX                                                      \
    Vertex1Ymm = _mm256_srl_epi32(_mm256_mullo_epi32(KeysYmm, Seed1Ymm),    \
                                  Shift1Xmm);                               \
    Vertex2Ymm = _mm256_srl_epi32(_mm256_mullo_epi32(KeysYmm, Seed2Ymm),    \
                                  Shift1Xmm);

#define AVX2_FR_MSRX                                  \
    U1Ymm = _mm256_mullo_epi32(KeysYmm, Seed1Ymm);    \
    U2Ymm = _mm256_mullo_epi32(KeysYmm, Seed2Ymm);

#define AVX512_BODY_MSRX                                                    \
    Vertex1Zmm = _mm512_srl_epi32(_mm512_mullo_epi32(KeysZmm, Seed1Zmm),    \
                                  Shift1Xmm);                               \
    Vertex2Zmm = _mm512_srl_epi32(_mm512_mullo_epi32(KeysZmm, Seed2Zmm),    \
                                  Shift1Xmm);

#define AVX512_FR_MSRX                                \
    U1Zmm = _mm512_mullo_epi32(KeysZmm, Seed1Zmm);    \
    U2Zmm = _mm512_mullo_epi32(KeysZmm, Seed2Zmm);

#define SCALAR_BODY_MSRX                            \
    Vertex1 = (Key * Seed1) >> (Seed3.Byte1 & 31u); \
    Vertex2 = (Key * Seed2) >> (Seed3.Byte1 & 31u);

// 3. Mulshrolate2RX
#define AVX2_BODY_MS2RX                                                     \
    Vertex1Ymm = _mm256_srl_epi32(                                          \
        PhAvx2RotateRight32(_mm256_mullo_epi32(KeysYmm, Seed1Ymm),          \
                            Rot1RightXmm,                                   \
                            Rot1LeftXmm),                                   \
        Shift1Xmm);                                                         \
    Vertex2Ymm = _mm256_srl_epi32(                                          \
        PhAvx2RotateRight32(_mm256_mullo_epi32(KeysYmm, Seed2Ymm),          \
                            Rot2RightXmm,                                   \
                            Rot2LeftXmm),                                   \
        Shift1Xmm);

#define AVX2_FR_MS2RX                                                  \
    U1Ymm = PhAvx2RotateRight32(_mm256_mullo_epi32(KeysYmm, Seed1Ymm), \
                                Rot1RightXmm,                          \
                                Rot1LeftXmm);                          \
    U2Ymm = PhAvx2RotateRight32(_mm256_mullo_epi32(KeysYmm, Seed2Ymm), \
                                Rot2RightXmm,                          \
                                Rot2LeftXmm);

#define AVX512_BODY_MS2RX                                                   \
    Vertex1Zmm = _mm512_srl_epi32(                                          \
        _mm512_rorv_epi32(_mm512_mullo_epi32(KeysZmm, Seed1Zmm), Rot1Zmm),  \
        Shift1Xmm);                                                         \
    Vertex2Zmm = _mm512_srl_epi32(                                          \
        _mm512_rorv_epi32(_mm512_mullo_epi32(KeysZmm, Seed2Zmm), Rot2Zmm),  \
        Shift1Xmm);

#define AVX512_FR_MS2RX                                                     \
    U1Zmm = _mm512_rorv_epi32(_mm512_mullo_epi32(KeysZmm, Seed1Zmm), Rot1Zmm); \
    U2Zmm = _mm512_rorv_epi32(_mm512_mullo_epi32(KeysZmm, Seed2Zmm), Rot2Zmm);

#define SCALAR_BODY_MS2RX                                                     \
    Vertex1 = RotateRight32(Key * Seed1, Seed3.Byte2 & 31u) >>                \
              (Seed3.Byte1 & 31u);                                            \
    Vertex2 = RotateRight32(Key * Seed2, Seed3.Byte3 & 31u) >>                \
              (Seed3.Byte1 & 31u);

// 4. Mulshrolate4RX
#define AVX2_BODY_MS4RX                                                     \
    Vertex1Ymm = _mm256_srl_epi32(                                          \
        _mm256_mullo_epi32(                                                 \
            PhAvx2RotateRight32(_mm256_mullo_epi32(KeysYmm, Seed1Ymm),      \
                                Rot1RightXmm,                               \
                                Rot1LeftXmm),                               \
            Seed4Ymm),                                                      \
        Shift1Xmm);                                                         \
    Vertex2Ymm = _mm256_srl_epi32(                                          \
        _mm256_mullo_epi32(                                                 \
            PhAvx2RotateRight32(_mm256_mullo_epi32(KeysYmm, Seed2Ymm),      \
                                Rot2RightXmm,                               \
                                Rot2LeftXmm),                               \
            Seed5Ymm),                                                      \
        Shift1Xmm);

#define AVX2_FR_MS4RX                                                       \
    U1Ymm = _mm256_mullo_epi32(                                             \
        PhAvx2RotateRight32(_mm256_mullo_epi32(KeysYmm, Seed1Ymm),          \
                            Rot1RightXmm,                                   \
                            Rot1LeftXmm),                                   \
        Seed4Ymm);                                                          \
    U2Ymm = _mm256_mullo_epi32(                                             \
        PhAvx2RotateRight32(_mm256_mullo_epi32(KeysYmm, Seed2Ymm),          \
                            Rot2RightXmm,                                   \
                            Rot2LeftXmm),                                   \
        Seed5Ymm);

#define AVX512_BODY_MS4RX                                                   \
    Vertex1Zmm = _mm512_srl_epi32(                                          \
        _mm512_mullo_epi32(                                                 \
            _mm512_rorv_epi32(_mm512_mullo_epi32(KeysZmm, Seed1Zmm),        \
                              Rot1Zmm),                                     \
            Seed4Zmm),                                                      \
        Shift1Xmm);                                                         \
    Vertex2Zmm = _mm512_srl_epi32(                                          \
        _mm512_mullo_epi32(                                                 \
            _mm512_rorv_epi32(_mm512_mullo_epi32(KeysZmm, Seed2Zmm),        \
                              Rot2Zmm),                                     \
            Seed5Zmm),                                                      \
        Shift1Xmm);

#define AVX512_FR_MS4RX                                                     \
    U1Zmm = _mm512_mullo_epi32(                                             \
        _mm512_rorv_epi32(_mm512_mullo_epi32(KeysZmm, Seed1Zmm), Rot1Zmm),  \
        Seed4Zmm);                                                          \
    U2Zmm = _mm512_mullo_epi32(                                             \
        _mm512_rorv_epi32(_mm512_mullo_epi32(KeysZmm, Seed2Zmm), Rot2Zmm),  \
        Seed5Zmm);

#define SCALAR_BODY_MS4RX                                                     \
    Vertex1 = (RotateRight32(Key * Seed1, Seed3.Byte2 & 31u) * Seed4) >>      \
              (Seed3.Byte1 & 31u);                                            \
    Vertex2 = (RotateRight32(Key * Seed2, Seed3.Byte3 & 31u) * Seed5) >>      \
              (Seed3.Byte1 & 31u);

// 5. XorShiftMultiplyRX
#define AVX2_BODY_XSMRX                                                     \
    Vertex1Ymm = _mm256_srl_epi32(                                          \
        _mm256_mullo_epi32(                                                 \
            _mm256_xor_si256(KeysYmm,                                       \
                             _mm256_srl_epi32(KeysYmm, Rot1RightXmm)),      \
            Seed1Ymm),                                                      \
        Shift1Xmm);                                                         \
    Vertex2Ymm = _mm256_srl_epi32(                                          \
        _mm256_mullo_epi32(                                                 \
            _mm256_xor_si256(KeysYmm,                                       \
                             _mm256_srl_epi32(KeysYmm, Rot2RightXmm)),      \
            Seed2Ymm),                                                      \
        Shift1Xmm);

#define AVX2_FR_XSMRX                                                       \
    U1Ymm = _mm256_mullo_epi32(                                             \
        _mm256_xor_si256(KeysYmm,                                           \
                         _mm256_srl_epi32(KeysYmm, Rot1RightXmm)),          \
        Seed1Ymm);                                                          \
    U2Ymm = _mm256_mullo_epi32(                                             \
        _mm256_xor_si256(KeysYmm,                                           \
                         _mm256_srl_epi32(KeysYmm, Rot2RightXmm)),          \
        Seed2Ymm);

#define AVX512_BODY_XSMRX                                                   \
    Vertex1Zmm = _mm512_srl_epi32(                                          \
        _mm512_mullo_epi32(                                                 \
            _mm512_xor_si512(KeysZmm,                                       \
                             _mm512_srlv_epi32(KeysZmm, Rot1Zmm)),          \
            Seed1Zmm),                                                      \
        Shift1Xmm);                                                         \
    Vertex2Zmm = _mm512_srl_epi32(                                          \
        _mm512_mullo_epi32(                                                 \
            _mm512_xor_si512(KeysZmm,                                       \
                             _mm512_srlv_epi32(KeysZmm, Rot2Zmm)),          \
            Seed2Zmm),                                                      \
        Shift1Xmm);

#define AVX512_FR_XSMRX                                                     \
    U1Zmm = _mm512_mullo_epi32(                                             \
        _mm512_xor_si512(KeysZmm, _mm512_srlv_epi32(KeysZmm, Rot1Zmm)),     \
        Seed1Zmm);                                                          \
    U2Zmm = _mm512_mullo_epi32(                                             \
        _mm512_xor_si512(KeysZmm, _mm512_srlv_epi32(KeysZmm, Rot2Zmm)),     \
        Seed2Zmm);

#define SCALAR_BODY_XSMRX                                                     \
    Vertex1 = ((Key ^ (Key >> (Seed3.Byte2 & 31u))) * Seed1) >>               \
              (Seed3.Byte1 & 31u);                                            \
    Vertex2 = ((Key ^ (Key >> (Seed3.Byte3 & 31u))) * Seed2) >>               \
              (Seed3.Byte1 & 31u);

// 6. MultiplyXorShiftMultiplyRX
#define AVX2_BODY_MXSMRX                                                    \
    Vertex1Ymm = _mm256_mullo_epi32(KeysYmm, Seed1Ymm);                     \
    Vertex1Ymm = _mm256_srl_epi32(                                          \
        _mm256_mullo_epi32(                                                 \
            _mm256_xor_si256(Vertex1Ymm,                                    \
                             _mm256_srl_epi32(Vertex1Ymm, Rot1RightXmm)),   \
            Seed4Ymm),                                                      \
        Shift1Xmm);                                                         \
    Vertex2Ymm = _mm256_mullo_epi32(KeysYmm, Seed2Ymm);                     \
    Vertex2Ymm = _mm256_srl_epi32(                                          \
        _mm256_mullo_epi32(                                                 \
            _mm256_xor_si256(Vertex2Ymm,                                    \
                             _mm256_srl_epi32(Vertex2Ymm, Rot2RightXmm)),   \
            Seed5Ymm),                                                      \
        Shift1Xmm);

#define AVX2_FR_MXSMRX                                                      \
    U1Ymm = _mm256_mullo_epi32(KeysYmm, Seed1Ymm);                          \
    U1Ymm = _mm256_mullo_epi32(                                             \
        _mm256_xor_si256(U1Ymm, _mm256_srl_epi32(U1Ymm, Rot1RightXmm)),     \
        Seed4Ymm);                                                          \
    U2Ymm = _mm256_mullo_epi32(KeysYmm, Seed2Ymm);                          \
    U2Ymm = _mm256_mullo_epi32(                                             \
        _mm256_xor_si256(U2Ymm, _mm256_srl_epi32(U2Ymm, Rot2RightXmm)),     \
        Seed5Ymm);

#define AVX512_BODY_MXSMRX                                                  \
    Vertex1Zmm = _mm512_mullo_epi32(KeysZmm, Seed1Zmm);                     \
    Vertex1Zmm = _mm512_srl_epi32(                                          \
        _mm512_mullo_epi32(                                                 \
            _mm512_xor_si512(Vertex1Zmm,                                    \
                             _mm512_srlv_epi32(Vertex1Zmm, Rot1Zmm)),       \
            Seed4Zmm),                                                      \
        Shift1Xmm);                                                         \
    Vertex2Zmm = _mm512_mullo_epi32(KeysZmm, Seed2Zmm);                     \
    Vertex2Zmm = _mm512_srl_epi32(                                          \
        _mm512_mullo_epi32(                                                 \
            _mm512_xor_si512(Vertex2Zmm,                                    \
                             _mm512_srlv_epi32(Vertex2Zmm, Rot2Zmm)),       \
            Seed5Zmm),                                                      \
        Shift1Xmm);

#define AVX512_FR_MXSMRX                                                    \
    U1Zmm = _mm512_mullo_epi32(KeysZmm, Seed1Zmm);                          \
    U1Zmm = _mm512_mullo_epi32(                                             \
        _mm512_xor_si512(U1Zmm, _mm512_srlv_epi32(U1Zmm, Rot1Zmm)),         \
        Seed4Zmm);                                                          \
    U2Zmm = _mm512_mullo_epi32(KeysZmm, Seed2Zmm);                          \
    U2Zmm = _mm512_mullo_epi32(                                             \
        _mm512_xor_si512(U2Zmm, _mm512_srlv_epi32(U2Zmm, Rot2Zmm)),         \
        Seed5Zmm);

#define SCALAR_BODY_MXSMRX                                                     \
    Vertex1 = Key * Seed1;                                                     \
    Vertex1 = ((Vertex1 ^ (Vertex1 >> (Seed3.Byte2 & 31u))) * Seed4) >>        \
              (Seed3.Byte1 & 31u);                                             \
    Vertex2 = Key * Seed2;                                                     \
    Vertex2 = ((Vertex2 ^ (Vertex2 >> (Seed3.Byte3 & 31u))) * Seed5) >>        \
              (Seed3.Byte1 & 31u);

// Instantiate all 24 routines (6 curated hashes x {32, 16} x {AVX2, AVX512})
DEFINE_GRAPH_HASH_KEYS_AVX2(MultiplyShiftR, AVX2_BODY_MSR, AVX2_FR_MSR, SCALAR_BODY_MSR)
DEFINE_GRAPH_HASH_KEYS_AVX2(MultiplyShiftRX, AVX2_BODY_MSRX, AVX2_FR_MSRX, SCALAR_BODY_MSRX)
DEFINE_GRAPH_HASH_KEYS_AVX2(Mulshrolate2RX, AVX2_BODY_MS2RX, AVX2_FR_MS2RX, SCALAR_BODY_MS2RX)
DEFINE_GRAPH_HASH_KEYS_AVX2(Mulshrolate4RX, AVX2_BODY_MS4RX, AVX2_FR_MS4RX, SCALAR_BODY_MS4RX)
DEFINE_GRAPH_HASH_KEYS_AVX2(XorShiftMultiplyRX, AVX2_BODY_XSMRX, AVX2_FR_XSMRX, SCALAR_BODY_XSMRX)
DEFINE_GRAPH_HASH_KEYS_AVX2(MultiplyXorShiftMultiplyRX, AVX2_BODY_MXSMRX, AVX2_FR_MXSMRX, SCALAR_BODY_MXSMRX)

DEFINE_GRAPH_HASH_KEYS16_AVX2(MultiplyShiftR, AVX2_BODY_MSR, AVX2_FR_MSR, SCALAR_BODY_MSR)
DEFINE_GRAPH_HASH_KEYS16_AVX2(MultiplyShiftRX, AVX2_BODY_MSRX, AVX2_FR_MSRX, SCALAR_BODY_MSRX)
DEFINE_GRAPH_HASH_KEYS16_AVX2(Mulshrolate2RX, AVX2_BODY_MS2RX, AVX2_FR_MS2RX, SCALAR_BODY_MS2RX)
DEFINE_GRAPH_HASH_KEYS16_AVX2(Mulshrolate4RX, AVX2_BODY_MS4RX, AVX2_FR_MS4RX, SCALAR_BODY_MS4RX)
DEFINE_GRAPH_HASH_KEYS16_AVX2(XorShiftMultiplyRX, AVX2_BODY_XSMRX, AVX2_FR_XSMRX, SCALAR_BODY_XSMRX)
DEFINE_GRAPH_HASH_KEYS16_AVX2(MultiplyXorShiftMultiplyRX, AVX2_BODY_MXSMRX, AVX2_FR_MXSMRX, SCALAR_BODY_MXSMRX)

DEFINE_GRAPH_HASH_KEYS_AVX512(MultiplyShiftR, AVX512_BODY_MSR, AVX512_FR_MSR, SCALAR_BODY_MSR)
DEFINE_GRAPH_HASH_KEYS_AVX512(MultiplyShiftRX, AVX512_BODY_MSRX, AVX512_FR_MSRX, SCALAR_BODY_MSRX)
DEFINE_GRAPH_HASH_KEYS_AVX512(Mulshrolate2RX, AVX512_BODY_MS2RX, AVX512_FR_MS2RX, SCALAR_BODY_MS2RX)
DEFINE_GRAPH_HASH_KEYS_AVX512(Mulshrolate4RX, AVX512_BODY_MS4RX, AVX512_FR_MS4RX, SCALAR_BODY_MS4RX)
DEFINE_GRAPH_HASH_KEYS_AVX512(XorShiftMultiplyRX, AVX512_BODY_XSMRX, AVX512_FR_XSMRX, SCALAR_BODY_XSMRX)
DEFINE_GRAPH_HASH_KEYS_AVX512(MultiplyXorShiftMultiplyRX, AVX512_BODY_MXSMRX, AVX512_FR_MXSMRX, SCALAR_BODY_MXSMRX)

DEFINE_GRAPH_HASH_KEYS16_AVX512(MultiplyShiftR, AVX512_BODY_MSR, AVX512_FR_MSR, SCALAR_BODY_MSR)
DEFINE_GRAPH_HASH_KEYS16_AVX512(MultiplyShiftRX, AVX512_BODY_MSRX, AVX512_FR_MSRX, SCALAR_BODY_MSRX)
DEFINE_GRAPH_HASH_KEYS16_AVX512(Mulshrolate2RX, AVX512_BODY_MS2RX, AVX512_FR_MS2RX, SCALAR_BODY_MS2RX)
DEFINE_GRAPH_HASH_KEYS16_AVX512(Mulshrolate4RX, AVX512_BODY_MS4RX, AVX512_FR_MS4RX, SCALAR_BODY_MS4RX)
DEFINE_GRAPH_HASH_KEYS16_AVX512(XorShiftMultiplyRX, AVX512_BODY_XSMRX, AVX512_FR_XSMRX, SCALAR_BODY_XSMRX)
DEFINE_GRAPH_HASH_KEYS16_AVX512(MultiplyXorShiftMultiplyRX, AVX512_BODY_MXSMRX, AVX512_FR_MXSMRX, SCALAR_BODY_MXSMRX)

#else

typedef int PhGraphAvxTranslationUnitNonEmpty;

#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

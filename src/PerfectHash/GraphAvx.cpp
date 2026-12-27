/*++

Copyright (c) 2022-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    GraphAvx.cpp

Abstract:

    Vectorized GraphHashKeys for the curated Chm01 hashes.  Graph.c selects
    the ISA after checking CPU and OS support.  Each entry point selects the
    layout once, before hashing either complete vectors or the scalar tail.

--*/

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4365 4505 4514 4996 5029 5220)
#if _MSC_VER >= 1950
#pragma warning(disable: 4865)
#endif
#endif

#ifndef EXTERN_C_BEGIN
#define EXTERN_C_BEGIN extern "C" {
#define EXTERN_C_END }
#endif

EXTERN_C_BEGIN
#include "stdafx.h"
#include "PerfectHashEventsPrivate.h"
EXTERN_C_END

#include "GraphSolver.hpp"

#ifdef _MSC_VER
#pragma warning(pop)
#pragma warning(disable: 4365 4710 4711 5045)
#endif

#if defined(_M_AMD64) || defined(_M_X64) || defined(__x86_64__)

#if defined(__GNUC__) || defined(__clang__)
#define PH_TARGET_AVX2 __attribute__((target("avx2")))
#define PH_TARGET_AVX512 \
    __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512cd")))
#define PH_INLINE_AVX2 PH_TARGET_AVX2 static inline __attribute__((always_inline))
#define PH_INLINE_AVX512 PH_TARGET_AVX512 static inline __attribute__((always_inline))
#else
#define PH_TARGET_AVX2
#define PH_TARGET_AVX512
#define PH_INLINE_AVX2 static __forceinline
#define PH_INLINE_AVX512 static __forceinline
#endif

namespace {

using LayoutKind = PhCuGraphLayout;

typedef struct _AVX2_OPS {
    using Vector = __m256i;
    static constexpr ULONG Lanes = 8;

    template<bool Reorder>
    PH_INLINE_AVX2
    Vector
    Load(
        _In_reads_(Lanes) const KEY *Keys
        )
    {
        const auto Input = _mm256_loadu_si256((const Vector *)Keys);

        if constexpr (!Reorder) {
            return Input;
        }
        return _mm256_permute4x64_epi64(Input, 0xD8);
    }

    PH_INLINE_AVX2
    Vector
    Multiply(
        _In_ Vector Value,
        _In_ ULONG Seed
        )
    {
        return _mm256_mullo_epi32(Value, _mm256_set1_epi32((int)Seed));
    }

    PH_INLINE_AVX2
    Vector
    Add(
        _In_ Vector Value,
        _In_ ULONG Offset
        )
    {
        return _mm256_add_epi32(Value, _mm256_set1_epi32((int)Offset));
    }

    PH_INLINE_AVX2
    Vector
    Broadcast(
        _In_ ULONG Bits
        )
    {
        return _mm256_set1_epi32((int)Bits);
    }

    PH_INLINE_AVX2
    Vector
    And(
        _In_ Vector Value,
        _In_ Vector Bits
        )
    {
        return _mm256_and_si256(Value, Bits);
    }

    PH_INLINE_AVX2
    Vector
    Mask(
        _In_ Vector Value,
        _In_ ULONG Bits
        )
    {
        return And(Value, Broadcast(Bits));
    }

    //
    // GCC defines __tune_haswell__ for both Haswell and Broadwell.  On
    // these cores a single XMM count is cheaper than per-lane shifts.
    // Keep the latter on Zen 4, including both halves of a rotate.
    //

    template<bool AfterXorMultiply = false>
    PH_INLINE_AVX2
    Vector
    Shift(
        _In_ Vector Value,
        _In_ ULONG Count
        )
    {
#ifdef __tune_haswell__
        return _mm256_srl_epi32(Value, _mm_cvtsi32_si128((int)Count));
#else
        return _mm256_srlv_epi32(Value, _mm256_set1_epi32((int)Count));
#endif
    }

    PH_INLINE_AVX2
    Vector
    XorShift(
        _In_ Vector Value,
        _In_ ULONG Count
        )
    {
        return _mm256_xor_si256(Value, Shift(Value, Count));
    }

    PH_INLINE_AVX2
    Vector
    Rotate(
        _In_ Vector Value,
        _In_ ULONG Count
        )
    {
#ifdef __tune_haswell__
        const auto Left = _mm_cvtsi32_si128((int)(32u - Count));

        return _mm256_or_si256(Shift(Value, Count),
                               _mm256_sll_epi32(Value, Left));
#else
        const auto Left = _mm256_set1_epi32((int)(32u - Count));

        return _mm256_or_si256(Shift(Value, Count),
                               _mm256_sllv_epi32(Value, Left));
#endif
    }

    PH_INLINE_AVX2
    Vector
    FastRange(
        _In_ Vector Value,
        _In_ ULONG Elements
        )
    {
        const auto Range = _mm256_set1_epi32((int)Elements);
        const auto Even = _mm256_mul_epu32(Value, Range);
        const auto Odd = _mm256_mul_epu32(_mm256_srli_epi64(Value, 32), Range);

        return _mm256_blend_epi32(_mm256_srli_epi64(Even, 32), Odd, 0xAA);
    }

    template<bool Assigned16>
    PH_INLINE_AVX2
    bool
    Collision(
        _In_ Vector First,
        _In_ Vector Second
        )
    {
        if constexpr (Assigned16) {
            // Test only the two low bytes of each dword.
            const auto Equal = _mm256_cmpeq_epi16(First, Second);
            return (_mm256_movemask_epi8(Equal) & 0x33333333) != 0;
        }
        return _mm256_movemask_epi8(_mm256_cmpeq_epi32(First, Second)) != 0;
    }

    template<bool LowWordOnly>
    PH_INLINE_AVX2
    VOID
    Store(
        _Out_writes_(Lanes) PVERTEX16_PAIR Pairs,
        _In_ Vector First,
        _In_ Vector Second
        )
    {
        const auto High = _mm256_slli_epi32(Second, 16);
        const auto Packed = LowWordOnly ?
                            _mm256_or_si256(First, High) :
                            _mm256_blend_epi16(First, High, 0xAA);

        _mm256_storeu_si256((Vector *)Pairs, Packed);
    }

    PH_INLINE_AVX2
    VOID
    Store(
        _Out_writes_(Lanes) PVERTEX_PAIR Pairs,
        _In_ Vector First,
        _In_ Vector Second
        )
    {
        auto *Output = (Vector *)Pairs;

        _mm256_storeu_si256(Output, _mm256_unpacklo_epi32(First, Second));
        _mm256_storeu_si256(Output + 1,
                            _mm256_unpackhi_epi32(First, Second));
    }

    PH_INLINE_AVX2
    VOID
    StoreWideRange(
        _Out_writes_(Lanes) PVERTEX_PAIR Pairs,
        _In_ Vector First,
        _In_ Vector Second
        )
    {
        const auto Low = _mm256_unpacklo_epi32(First, Second);
        const auto High = _mm256_unpackhi_epi32(First, Second);
        auto *Output = (Vector *)Pairs;

        _mm256_storeu_si256(Output, _mm256_permute2x128_si256(Low, High, 0x20));
        _mm256_storeu_si256(Output + 1,
                            _mm256_permute2x128_si256(Low, High, 0x31));
    }
} AVX2_OPS;

typedef struct _AVX512_OPS {
    using Vector = __m512i;
    static constexpr ULONG Lanes = 16;

    template<bool Reorder>
    PH_INLINE_AVX512
    Vector
    Load(
        _In_reads_(Lanes) const KEY *Keys
        )
    {
        const auto Input = _mm512_loadu_si512(Keys);

        if constexpr (!Reorder) {
            return Input;
        }
        return _mm512_permutexvar_epi64(
            _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7), Input);
    }

    PH_INLINE_AVX512
    Vector
    Multiply(
        _In_ Vector Value,
        _In_ ULONG Seed
        )
    {
        return _mm512_mullo_epi32(Value, _mm512_set1_epi32((int)Seed));
    }

    PH_INLINE_AVX512
    Vector
    Add(
        _In_ Vector Value,
        _In_ ULONG Offset
        )
    {
        return _mm512_add_epi32(Value, _mm512_set1_epi32((int)Offset));
    }

    PH_INLINE_AVX512
    Vector
    Broadcast(
        _In_ ULONG Bits
        )
    {
        return _mm512_set1_epi32((int)Bits);
    }

    PH_INLINE_AVX512
    Vector
    And(
        _In_ Vector Value,
        _In_ Vector Bits
        )
    {
        return _mm512_and_si512(Value, Bits);
    }

    PH_INLINE_AVX512
    Vector
    Mask(
        _In_ Vector Value,
        _In_ ULONG Bits
        )
    {
        return And(Value, Broadcast(Bits));
    }

    template<bool UseXmmCount = false>
    PH_INLINE_AVX512
    Vector
    Shift(
        _In_ Vector Value,
        _In_ ULONG Count
        )
    {
        if constexpr (UseXmmCount) {
            return _mm512_srl_epi32(Value, _mm_cvtsi32_si128((int)Count));
        }
        return _mm512_srlv_epi32(Value, _mm512_set1_epi32((int)Count));
    }

    PH_INLINE_AVX512
    Vector
    XorShift(
        _In_ Vector Value,
        _In_ ULONG Count
        )
    {
        return _mm512_xor_si512(Value, Shift(Value, Count));
    }

    PH_INLINE_AVX512
    Vector
    Rotate(
        _In_ Vector Value,
        _In_ ULONG Count
        )
    {
        return _mm512_rorv_epi32(Value, _mm512_set1_epi32((int)Count));
    }

    PH_INLINE_AVX512
    Vector
    FastRange(
        _In_ Vector Value,
        _In_ ULONG Elements
        )
    {
        const auto Range = _mm512_set1_epi32((int)Elements);
        const auto Even = _mm512_mul_epu32(Value, Range);
        const auto Odd = _mm512_mul_epu32(_mm512_srli_epi64(Value, 32), Range);

        return _mm512_mask_blend_epi32(0xAAAAu, _mm512_srli_epi64(Even, 32),
                                       Odd);
    }

    template<bool Assigned16>
    PH_INLINE_AVX512
    bool
    Collision(
        _In_ Vector First,
        _In_ Vector Second
        )
    {
        if constexpr (Assigned16) {
#if defined(_MSC_VER) && !defined(__clang__)
            //
            // Compare the low words as dwords so MSVC can reuse the
            // masked first vertex when packing the pair for the store.
            //
            return _mm512_cmpeq_epi32_mask(Mask(First, 0xFFFFu),
                                            Mask(Second, 0xFFFFu)) != 0;
#else
            return _mm512_mask_cmpeq_epi16_mask(0x55555555u, First, Second)
                   != 0;
#endif
        }
        return _mm512_cmpeq_epi32_mask(First, Second) != 0;
    }

    template<bool LowWordOnly>
    PH_INLINE_AVX512
    VOID
    Store(
        _Out_writes_(Lanes) PVERTEX16_PAIR Pairs,
        _In_ Vector First,
        _In_ Vector Second
        )
    {
        const auto High = _mm512_slli_epi32(Second, 16);
        const auto Low = LowWordOnly ? First : Mask(First, 0xFFFFu);
        const auto Packed = _mm512_or_si512(Low, High);

        _mm512_storeu_si512(Pairs, Packed);
    }

    PH_INLINE_AVX512
    VOID
    Store(
        _Out_writes_(Lanes) PVERTEX_PAIR Pairs,
        _In_ Vector First,
        _In_ Vector Second
        )
    {
        auto *Output = (Vector *)Pairs;

        _mm512_storeu_si512(Output, _mm512_unpacklo_epi32(First, Second));
        _mm512_storeu_si512(Output + 1,
                            _mm512_unpackhi_epi32(First, Second));
    }

    //
    // Select eight consecutive pairs from two vectors of 16 vertices.
    //

    template<int Start>
    PH_INLINE_AVX512
    Vector
    PairIndices()
    {
        return _mm512_setr_epi32(
            Start, Start + 16, Start + 1, Start + 17,
            Start + 2, Start + 18, Start + 3, Start + 19,
            Start + 4, Start + 20, Start + 5, Start + 21,
            Start + 6, Start + 22, Start + 7, Start + 23);
    }

    PH_INLINE_AVX512
    VOID
    StoreWideRange(
        _Out_writes_(Lanes) PVERTEX_PAIR Pairs,
        _In_ Vector First,
        _In_ Vector Second,
        _In_ Vector Low = PairIndices<0>(),
        _In_ Vector High = PairIndices<8>()
        )
    {
        _mm512_storeu_si512(Pairs,
                            _mm512_permutex2var_epi32(First, Low, Second));
        _mm512_storeu_si512(Pairs + 8,
                            _mm512_permutex2var_epi32(First, High, Second));
    }
} AVX512_OPS;

//
// The target attribute must be a literal on the template definition.
// Compile the same loop in two target contexts so even portable builds
// can inline the matching operations without crossing an ISA boundary.
//

namespace Avx2 {
using Ops = AVX2_OPS;
#define PH_INLINE_KERNEL PH_INLINE_AVX2
#include "GraphAvxHash.hpp"
#undef PH_INLINE_KERNEL
}

namespace Avx512 {
using Ops = AVX512_OPS;
#define PH_INLINE_KERNEL PH_INLINE_AVX512
#include "GraphAvxHash.hpp"
#undef PH_INLINE_KERNEL
}

}

EXTERN_C_BEGIN

#define PH_AVX_ENTRY(Name, Width, Isa, Target, Kernel, Pairs)             \
_Must_inspect_result_                                                    \
_Success_(return >= 0)                                                   \
_Requires_exclusive_lock_held_(Graph->Lock)                              \
Target                                                                   \
HRESULT                                                                  \
GraphHashKeys##Width##Name##_##Isa(                                      \
    _In_ PGRAPH Graph,                                                   \
    _In_ ULONG NumberOfKeys,                                             \
    _In_reads_(NumberOfKeys) PKEY Keys                                   \
    )                                                                    \
{                                                                        \
    return Kernel::Dispatch<PerfectHashHash##Name##FunctionId>(           \
        Graph, NumberOfKeys, Keys, Graph->Pairs);                        \
}

#define PH_AVX_ENTRIES(Name)                                                 \
    PH_AVX_ENTRY(Name,   , AVX2, PH_TARGET_AVX2, Avx2, VertexPairs)          \
    PH_AVX_ENTRY(Name, 16, AVX2, PH_TARGET_AVX2, Avx2, Vertex16Pairs)        \
    PH_AVX_ENTRY(Name,   , AVX512, PH_TARGET_AVX512, Avx512, VertexPairs)    \
    PH_AVX_ENTRY(Name, 16, AVX512, PH_TARGET_AVX512, Avx512, Vertex16Pairs)

PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(PH_AVX_ENTRIES)

#undef PH_AVX_ENTRIES
#undef PH_AVX_ENTRY

EXTERN_C_END

#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Downsize64Sve2.c

Abstract:

    ARMv9 SVE2 BitPerm (FEAT_SVE_BitPerm / BEXT) scalable vector 64-bit to
    32-bit key downsizing kernels for NVIDIA Grace, Vera, and other
    SVE2-BitPerm capable AArch64 processors.  Runtime feature detection lives
    in Downsize64.c so non-SVE hosts never enter this translation unit.

--*/

#include "stdafx.h"
#include "Downsize64.h"

#if defined(PH_HAS_ARM64_SVE2_BITPERM) && \
    (defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))

#ifdef PH_GCC_SVE2_TARGET
#pragma GCC push_options
#pragma GCC target ("+sve2-bitperm")
#endif

#include <arm_sve.h>

DECLSPEC_NOINLINE
uint64_t
PhExtractBits64Sve2BitPerm(
    _In_ uint64_t Value,
    _In_ uint64_t Mask
    )
{
    svuint64_t Vec;
    svuint64_t Extracted;

    Vec = svdup_n_u64(Value);
    Extracted = svbext_n_u64(Vec, Mask);
    return svlastb_u64(svptrue_pat_b64(SV_VL1), Extracted);
}

DECLSPEC_NOINLINE
VOID
PhDownsizeChunk64Sve2BitPerm(
    _In_reads_bytes_(Count * sizeof(uint64_t)) const void *Keys,
    _In_ size_t Count,
    _In_ uint64_t Mask,
    _Out_writes_bytes_(Count * sizeof(uint32_t)) void *Out32
    )
{
    const uint64_t *Keys64;
    uint32_t *Dest32;
    size_t Index;
    size_t Lanes64;
    size_t Lanes32;
    svbool_t PgAll64;
    svbool_t PgAll32;
    svuint64_t MaskVec;

    if (Count == 0) {
        return;
    }

    Keys64 = (const uint64_t *)Keys;
    Dest32 = (uint32_t *)Out32;
    Index = 0;
    Lanes64 = (size_t)svcntd();
    Lanes32 = (size_t)svcntw();
    PgAll64 = svptrue_b64();
    PgAll32 = svptrue_b32();
    MaskVec = svdup_n_u64(Mask);

    //
    // Four-vector unrolled main loop (8 keys per iteration at 128-bit SVE VL)
    // to saturate all four SVE2 execution pipes on Grace and Vera.
    //

    while (Index + (Lanes64 * 4) <= Count) {
        svuint64_t Vec0;
        svuint64_t Vec1;
        svuint64_t Vec2;
        svuint64_t Vec3;
        svuint64_t Ext0;
        svuint64_t Ext1;
        svuint64_t Ext2;
        svuint64_t Ext3;
        svuint32_t Pack01;
        svuint32_t Pack23;

        Vec0 = svld1_u64(PgAll64, Keys64 + Index);
        Vec1 = svld1_u64(PgAll64, Keys64 + Index + Lanes64);
        Vec2 = svld1_u64(PgAll64, Keys64 + Index + (Lanes64 * 2));
        Vec3 = svld1_u64(PgAll64, Keys64 + Index + (Lanes64 * 3));

        Ext0 = svbext_u64(Vec0, MaskVec);
        Ext1 = svbext_u64(Vec1, MaskVec);
        Ext2 = svbext_u64(Vec2, MaskVec);
        Ext3 = svbext_u64(Vec3, MaskVec);

        Pack01 = svuzp1_u32(svreinterpret_u32_u64(Ext0),
                            svreinterpret_u32_u64(Ext1));
        Pack23 = svuzp1_u32(svreinterpret_u32_u64(Ext2),
                            svreinterpret_u32_u64(Ext3));

        svst1_u32(PgAll32, Dest32 + Index, Pack01);
        svst1_u32(PgAll32, Dest32 + Index + Lanes32, Pack23);

        Index += (Lanes64 * 4);
    }

    //
    // Two-vector full-pack step before predicated tail.
    //

    if (Index + (Lanes64 * 2) <= Count) {
        svuint64_t Vec0;
        svuint64_t Vec1;
        svuint64_t Ext0;
        svuint64_t Ext1;
        svuint32_t Pack01;

        Vec0 = svld1_u64(PgAll64, Keys64 + Index);
        Vec1 = svld1_u64(PgAll64, Keys64 + Index + Lanes64);

        Ext0 = svbext_u64(Vec0, MaskVec);
        Ext1 = svbext_u64(Vec1, MaskVec);

        Pack01 = svuzp1_u32(svreinterpret_u32_u64(Ext0),
                            svreinterpret_u32_u64(Ext1));
        svst1_u32(PgAll32, Dest32 + Index, Pack01);

        Index += (Lanes64 * 2);
    }

    //
    // Predicated tail loop using svwhilelt_b64 + truncating 32-bit SVE store.
    //

    while (Index < Count) {
        svbool_t PgTail;
        svuint64_t VecTail;
        svuint64_t ExtTail;

        PgTail = svwhilelt_b64_u64((uint64_t)Index, (uint64_t)Count);
        VecTail = svld1_u64(PgTail, Keys64 + Index);
        ExtTail = svbext_u64(VecTail, MaskVec);
        svst1w_u64(PgTail, Dest32 + Index, ExtTail);
        Index += Lanes64;
    }
}

#ifdef PH_GCC_SVE2_TARGET
#pragma GCC pop_options
#endif

#else

DECLSPEC_NOINLINE
uint64_t
PhExtractBits64Sve2BitPerm(
    _In_ uint64_t Value,
    _In_ uint64_t Mask
    )
{
    return (uint64_t)ExtractBits64_C((ULONGLONG)Value, (ULONGLONG)Mask);
}

DECLSPEC_NOINLINE
VOID
PhDownsizeChunk64Sve2BitPerm(
    _In_reads_bytes_(Count * sizeof(uint64_t)) const void *Keys,
    _In_ size_t Count,
    _In_ uint64_t Mask,
    _Out_writes_bytes_(Count * sizeof(uint32_t)) void *Out32
    )
{
    PhDownsizeChunk64Scalar(Keys, Count, Mask, Out32);
}

#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

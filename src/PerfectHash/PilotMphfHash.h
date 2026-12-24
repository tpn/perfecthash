/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotMphfHash.h

Abstract:

    CompactPilot hash arithmetic shared by the solver and mapped reader.

--*/

#pragma once

#if defined(_MSC_VER)
#define PH_PILOT_INLINE static __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define PH_PILOT_INLINE static inline __attribute__((always_inline))
#else
#define PH_PILOT_INLINE static inline
#endif

//
// Bijective 64-bit SplitMix64 mixer.  Because every step is invertible modulo
// 2^64, PhPilotMix64(K1 ^ Seed) == PhPilotMix64(K2 ^ Seed) iff K1 == K2.
//

PH_PILOT_INLINE
uint64_t
PhPilotMix64(
    _In_ uint64_t Value
    )
{
    Value ^= Value >> 30;
    Value *= 0xBF58476D1CE4E5B9ULL;
    Value ^= Value >> 27;
    Value *= 0x94D049BB133111EBULL;
    Value ^= Value >> 31;
    return Value;
}

#ifdef PH_R11_EXPORT
#include "../PerfectHashR11/R11.h"

//
// The standalone exporter builds a private copy of the solver. Its
// coefficient is the matrix row number, also used as the additive bias.
// Keep the family fixed through placement, eviction and lookup.
//

static constexpr
uint64_t
PhPilotCoeff64(
    _In_ uint8_t Pilot
    )
{
    return Pilot;
}

PH_PILOT_INLINE
uint32_t
PhPilotHashSlotWithCoeff(
    _In_ uint64_t Hx,
    _In_ uint64_t Row,
    _In_ uint32_t SlotsPerPart
    )
{
    return R11Slot(Hx, (uint32_t)Row, SlotsPerPart);
}
#else
#ifdef __cplusplus
static constexpr
#else
PH_PILOT_INLINE
#endif
uint64_t
PhPilotCoeff64(
    _In_ uint8_t Pilot
    )
{
    uint64_t X = ((uint64_t)Pilot + 1ULL) * 0x9E3779B97F4A7C15ULL;
    X = (X ^ (X >> 30)) * 0xBF58476D1CE4E5B9ULL;
    return X | 1ULL;
}

PH_PILOT_INLINE
uint32_t
PhPilotHashSlotWithCoeff(
    _In_ uint64_t Hx,
    _In_ uint64_t Coeff,
    _In_ uint32_t SlotsPerPart
    )
{
    uint64_t Lo;
    uint64_t Hi;
    uint64_t Fold;
    uint32_t Mix32;
#if defined(_MSC_VER) && defined(_M_X64)
    Lo = _umul128(Hx ^ Coeff, Coeff, &Hi);
#elif defined(_MSC_VER) && defined(_M_ARM64)
    Lo = (Hx ^ Coeff) * Coeff;
    Hi = __umulh(Hx ^ Coeff, Coeff);
#elif defined(__SIZEOF_INT128__)
    {
        __uint128_t Prod =
            (__uint128_t)(Hx ^ Coeff) * (__uint128_t)Coeff;
        Lo = (uint64_t)Prod;
        Hi = (uint64_t)(Prod >> 64);
    }
#else
    {
        uint64_t A = Hx ^ Coeff;
        uint64_t A0 = (uint32_t)A;
        uint64_t A1 = A >> 32;
        uint64_t B0 = (uint32_t)Coeff;
        uint64_t B1 = Coeff >> 32;
        uint64_t P00 = A0 * B0;
        uint64_t P01 = A0 * B1;
        uint64_t P10 = A1 * B0;
        uint64_t P11 = A1 * B1;
        uint64_t Mid = (P00 >> 32) + (uint32_t)P01 + (uint32_t)P10;
        Lo = (P00 & 0xFFFFFFFFULL) | (Mid << 32);
        Hi = P11 + (P01 >> 32) + (P10 >> 32) + (Mid >> 32);
    }
#endif
    Fold = Lo ^ Hi;
    Mix32 = (uint32_t)(Fold >> 32) ^ (uint32_t)Fold;
    return (uint32_t)(((uint64_t)Mix32 * (uint64_t)SlotsPerPart) >> 32);
}

#endif // PH_R11_EXPORT

//
// The high half selects the shard. Apply the quadratic skew to the low
// half to concentrate keys in early buckets, placed while slots are free.
//

PH_PILOT_INLINE
uint32_t
PhPilotBucketFromProduct(
    _In_ uint64_t Product,
    _In_ uint32_t BucketsPerPart,
    _Out_ uint32_t *Part
    )
{
    const uint32_t Rem = (uint32_t)Product;
    const uint32_t Sq = (uint32_t)(((uint64_t)Rem * Rem) >> 32);
    const uint32_t Skew = Sq - (Sq >> 2) + (Rem >> 2);

    *Part = (uint32_t)(Product >> 32);
    return (uint32_t)(((uint64_t)Skew * BucketsPerPart) >> 32);
}

#undef PH_PILOT_INLINE

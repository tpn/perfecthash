/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    R11.h

Abstract:

    Two groups of four unsigned byte products, separated by eleven bits.
    The reference solver, CUDA builder and exported ROM share one matrix.

--*/

#pragma once

#include <stdint.h>
#ifdef _WIN32
#include <sal.h>
#else
#include <PerfectHash/no_sal2.h>
#endif

#define R11_SLOTS 32768u
#define R11_MAX_KEYS 32440u

static constexpr
uint64_t
R11Weight(
    _In_ uint32_t Pilot
    )
{
    uint64_t Value = (4ULL * Pilot + 1) * 0x9E3779B97F4A7C15ULL;
    uint32_t Shift = 0;

    Value = (Value ^ (Value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    Value = (Value ^ (Value >> 27)) * 0x94D049BB133111EBULL;
    Value ^= Value >> 31;
    for (; Shift < 64; Shift += 8) {
        if (((Value >> Shift) & 255) == 0) {
            Value |= 1ULL << Shift;
        }
    }
    return Value;
}

typedef struct _R11_MATRIX {
    uint64_t Values[256];
} R11_MATRIX;

static constexpr
R11_MATRIX
R11MakeMatrix(
    void
    )
{
    R11_MATRIX Matrix = {};
    uint32_t Pilot = 0;

    for (; Pilot < 256; Pilot++) {
        Matrix.Values[Pilot] = R11Weight(Pilot);
    }
    return Matrix;
}

static constexpr R11_MATRIX R11Matrix = R11MakeMatrix();

static inline
uint32_t
R11Slot(
    _In_ uint64_t Hash,
    _In_ uint32_t Pilot,
    _In_ uint32_t Slots
    )
{
    const uint64_t Weight = R11Matrix.Values[Pilot];
    uint32_t Dot = Pilot;
    uint32_t Shift;

    Hash ^= Hash << 32;
    for (Shift = 0; Shift < 64; Shift += 8) {
        uint32_t Byte = (uint8_t)(Hash >> Shift);
        uint32_t Factor = (uint8_t)(Weight >> Shift);

        Dot += (Byte * Factor) << (Shift < 32 ? 0 : 11);
    }
    return (uint32_t)(((uint64_t)(Dot * 0x9E3779B1u) * Slots) >> 32);
}

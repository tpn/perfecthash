/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhAes.h

Abstract:

    Two AES rounds for non-cryptographic, CPU-only hashing. Each input is
    one little-endian block. The software path also serves as an oracle.

--*/

#pragma once

#include <stdint.h>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <wmmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#elif defined(_WIN32)
#include <windows.h>
#endif
#endif

#ifdef _MSC_VER
// Each translation unit uses a different subset of the inline helpers.
#pragma warning(push)
#pragma warning(disable: 4514)
#endif

#ifndef _In_
#define PH_AES_UNDEF_IN
#define _In_
#endif
#ifndef _Out_
#define PH_AES_UNDEF_OUT
#define _Out_
#endif

typedef struct _PH_AES_KEYS {
    uint64_t Round[3][2];
} PH_AES_KEYS, *PPH_AES_KEYS;

//
// Draw six different words from consecutive SplitMix64 states. At most
// one word can be zero, so every 128-bit round key is nonzero and unique.
//

static inline
void
PhAesDeriveKeys(
    _In_ uint64_t Seed,
    _Out_ PH_AES_KEYS *Keys
    )
{
    unsigned Index;
    uint64_t Value;

    for (Index = 0; Index < 6; Index++) {
        Seed += 0x9E3779B97F4A7C15ULL;
        Value = (Seed ^ (Seed >> 30)) * 0xBF58476D1CE4E5B9ULL;
        Value = (Value ^ (Value >> 27)) * 0x94D049BB133111EBULL;
        Keys->Round[Index / 2][Index % 2] = Value ^ (Value >> 31);
    }
}

static inline
int
PhAesAvailable(
    void
    )
{
#if defined(_MSC_VER) && defined(_M_X64)
    int Registers[4];

    __cpuid(Registers, 1);
    return (Registers[2] & (1 << 25)) != 0;
#elif defined(__x86_64__)
    unsigned A, B, C, D;

    return __get_cpuid(1, &A, &B, &C, &D) && (C & (1u << 25));
#elif defined(_MSC_VER) && defined(_M_ARM64)
    return IsProcessorFeaturePresent(PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE);
#elif defined(__aarch64__) && defined(__linux__) && !defined(__AARCH64EB__)
    return (getauxval(AT_HWCAP) & HWCAP_AES) != 0;
#elif defined(__aarch64__) && defined(__APPLE__)
    return 1;
#else
    return 0;
#endif
}

//
// The caller must separately check OS support for the selected vector
// width. RawDogPilotIsa checks XCR0 before allowing YMM or ZMM state.
//

static inline
int
PhAesVaesAvailable(
    void
    )
{
#if defined(_MSC_VER) && defined(_M_X64)
    int Registers[4];

    __cpuid(Registers, 0);
    if (Registers[0] < 7) {
        return 0;
    }
    __cpuidex(Registers, 7, 0);
    return (Registers[2] & (1 << 9)) != 0;
#elif defined(__x86_64__)
    unsigned A, B, C, D;

    return __get_cpuid_count(7, 0, &A, &B, &C, &D) && (C & (1u << 9));
#else
    return 0;
#endif
}

static inline
uint8_t
PhAesDouble(
    _In_ uint8_t Value
    )
{
    return (uint8_t)((Value << 1) ^ ((Value >> 7) * 0x1B));
}

static inline
uint64_t
PhAesHashSoftware(
    _In_ const PH_AES_KEYS *Keys,
    _In_ uint64_t Low,
    _In_ uint64_t High
    )
{
    static const uint8_t Sub[256] = {
        0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B,
        0xFE, 0xD7, 0xAB, 0x76, 0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0,
        0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0, 0xB7, 0xFD, 0x93, 0x26,
        0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
        0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2,
        0xEB, 0x27, 0xB2, 0x75, 0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0,
        0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84, 0x53, 0xD1, 0x00, 0xED,
        0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
        0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F,
        0x50, 0x3C, 0x9F, 0xA8, 0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5,
        0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2, 0xCD, 0x0C, 0x13, 0xEC,
        0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
        0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14,
        0xDE, 0x5E, 0x0B, 0xDB, 0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C,
        0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79, 0xE7, 0xC8, 0x37, 0x6D,
        0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
        0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F,
        0x4B, 0xBD, 0x8B, 0x8A, 0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E,
        0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E, 0xE1, 0xF8, 0x98, 0x11,
        0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
        0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F,
        0xB0, 0x54, 0xBB, 0x16
    };
    uint64_t Words[2];
    uint8_t State[16];
    unsigned Round;
    unsigned Index;

    Words[0] = Low ^ Keys->Round[0][0];
    Words[1] = High ^ Keys->Round[0][1];
    for (Round = 1; Round <= 2; Round++) {
        for (Index = 0; Index < 16; Index++) {
            unsigned Pos = (Index * 5) & 15;
            uint8_t Byte = (uint8_t)(Words[Pos / 8] >> (8 * (Pos % 8)));

            State[Index] = Sub[Byte];
        }
        Words[0] = Keys->Round[Round][0];
        Words[1] = Keys->Round[Round][1];
        for (Index = 0; Index < 16; Index += 4) {
            const uint8_t *Column = &State[Index];
            uint8_t Sum = (uint8_t)(Column[0] ^ Column[1] ^
                                    Column[2] ^ Column[3]);
            unsigned Row;

            for (Row = 0; Row < 4; Row++) {
                uint8_t Pair = (uint8_t)(Column[Row] ^ Column[(Row + 1) & 3]);
                uint8_t Byte = (uint8_t)(Column[Row] ^ Sum ^ PhAesDouble(Pair));

                Words[Index / 8] ^= (uint64_t)Byte << (8 * ((Index + Row) % 8));
            }
        }
    }
    return Words[0] ^ Words[1];
}

//
// x86 adds the round key after MixColumns. Arm adds it before SubBytes.
// Dispatch once per table. Do not require AES in the rest of the binary.
//

#if defined(__x86_64__) && (defined(__clang__) || !defined(_MSC_VER))
__attribute__((target("aes")))
#elif defined(__aarch64__) && (defined(__clang__) || !defined(_MSC_VER))
#if defined(__clang__)
__attribute__((target("aes")))
#else
__attribute__((target("+crypto")))
#endif
#endif
static inline
uint64_t
PhAesHashHardware(
    _In_ const PH_AES_KEYS *Keys,
    _In_ uint64_t Low,
    _In_ uint64_t High
    )
{
#if defined(__x86_64__) || defined(_M_X64)
    __m128i State = _mm_set_epi64x((int64_t)High, (int64_t)Low);

    State = _mm_xor_si128(State, _mm_loadu_si128(
        (const __m128i *)Keys->Round[0]));
    State = _mm_aesenc_si128(State, _mm_loadu_si128(
        (const __m128i *)Keys->Round[1]));
    State = _mm_aesenc_si128(State, _mm_loadu_si128(
        (const __m128i *)Keys->Round[2]));
    State = _mm_xor_si128(State, _mm_srli_si128(State, 8));
    return (uint64_t)_mm_cvtsi128_si64(State);
#elif defined(__aarch64__) || defined(_M_ARM64)
    uint64x2_t Pair = vsetq_lane_u64(High, vdupq_n_u64(Low), 1);
    uint8x16_t State = vreinterpretq_u8_u64(Pair);

    State = vaesmcq_u8(vaeseq_u8(State, vld1q_u8(
        (const uint8_t *)Keys->Round[0])));
    State = vaesmcq_u8(vaeseq_u8(State, vld1q_u8(
        (const uint8_t *)Keys->Round[1])));
    State = veorq_u8(State, vld1q_u8((const uint8_t *)Keys->Round[2]));
    Pair = vreinterpretq_u64_u8(State);
    return vgetq_lane_u64(Pair, 0) ^ vgetq_lane_u64(Pair, 1);
#else
    return PhAesHashSoftware(Keys, Low, High);
#endif
}

#ifdef PH_AES_UNDEF_IN
#undef _In_
#undef PH_AES_UNDEF_IN
#endif
#ifdef PH_AES_UNDEF_OUT
#undef _Out_
#undef PH_AES_UNDEF_OUT
#endif

#ifdef _MSC_VER
#pragma warning(pop)
#endif

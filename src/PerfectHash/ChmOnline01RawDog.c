/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    ChmOnline01RawDog.c

Abstract:

    This module implements the RawDog JIT backend for CHM01 online tables.

--*/

#include "stdafx.h"
#include "ChmOnline01RawDogEmit.h"

#if defined(PH_HAS_RAWDOG_JIT)

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "ChmOnline01.h"

#if defined(PH_RAWDOG_X64)
#include <immintrin.h>
#endif

#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
#if defined(PH_RAWDOG_X64)
#include "PerfectHashJitRawDogMultiplyShiftR_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftR16_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRIndex32x4_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftR16Index32x4_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRIndex32x4Avx2_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftR16Index32x4Avx2_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRIndex32x8_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftR16Index32x8_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRIndex32x16_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftR16Index32x16_x64.h"
#if defined(PH_LINUX)
#include "PerfectHashJitRawDogMultiplyShiftRIndex32x16Avx512_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftR16Index32x16Avx512_x64.h"
#endif
#include "PerfectHashJitRawDogMultiplyShiftRX_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRX16_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRXIndex32x4_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRX16Index32x4_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRXIndex32x4Avx2_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRX16Index32x4Avx2_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRXIndex32x8_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRX16Index32x8_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRXIndex32x16_x64.h"
#include "PerfectHashJitRawDogMultiplyShiftRX16Index32x16_x64.h"
#include "PerfectHashJitRawDogMulshrolate1RX_x64.h"
#include "PerfectHashJitRawDogMulshrolate1RX16_x64.h"
#include "PerfectHashJitRawDogMulshrolate1RXIndex32x4_x64.h"
#include "PerfectHashJitRawDogMulshrolate1RX16Index32x4_x64.h"
#include "PerfectHashJitRawDogMulshrolate1RXIndex32x4Avx2_x64.h"
#include "PerfectHashJitRawDogMulshrolate1RX16Index32x4Avx2_x64.h"
#include "PerfectHashJitRawDogMulshrolate1RXIndex32x8_x64.h"
#include "PerfectHashJitRawDogMulshrolate1RX16Index32x8_x64.h"
#include "PerfectHashJitRawDogMulshrolate1RXIndex32x16_x64.h"
#include "PerfectHashJitRawDogMulshrolate1RX16Index32x16_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RXIndex32x4_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Index32x4_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RXIndex32x4Avx2_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Index32x4Avx2_x64.h"
#if defined(PH_LINUX)
#include "PerfectHashJitRawDogMulshrolate2RXIndex32x8_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Index32x8_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RXIndex32x16_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Index32x16_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RXIndex32x8_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16Index32x8_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RXIndex32x16_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16Index32x16_x64.h"
#endif
#include "PerfectHashJitRawDogMulshrolate2RXAvx2_v1_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RXAvx2_v2_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RXAvx2_v3_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RXAvx512_v1_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RXAvx512_v2_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Avx2_v1_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Avx2_v2_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Avx2_v3_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Avx512_v1_x64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Avx512_v2_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RX_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RXAvx2_v1_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RXAvx2_v2_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RXAvx2_v3_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RXAvx512_v1_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RXAvx512_v2_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16Avx2_v1_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16Avx2_v2_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16Avx2_v3_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16Avx512_v1_x64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16Avx512_v2_x64.h"
#include "PerfectHashJitRawDogMulshrolate4RX_x64.h"
#include "PerfectHashJitRawDogMulshrolate4RX16_x64.h"
#include "PerfectHashJitRawDogMulshrolate4RXIndex32x4_x64.h"
#include "PerfectHashJitRawDogMulshrolate4RX16Index32x4_x64.h"
#include "PerfectHashJitRawDogMulshrolate4RXIndex32x8_x64.h"
#include "PerfectHashJitRawDogMulshrolate4RX16Index32x8_x64.h"
#include "PerfectHashJitRawDogMulshrolate4RXIndex32x16_x64.h"
#include "PerfectHashJitRawDogMulshrolate4RX16Index32x16_x64.h"
#elif defined(PH_RAWDOG_ARM64)
#include "PerfectHashJitRawDogMultiplyShiftR_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftR16_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRX_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRX16_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRIndex32x4_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftR16Index32x4_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRXIndex32x4_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRX16Index32x4_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRIndex32x8_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRIndex32x16_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftR16Index32x8_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftR16Index32x16_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRXIndex32x8_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRXIndex32x16_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRX16Index32x8_arm64.h"
#include "PerfectHashJitRawDogMultiplyShiftRX16Index32x16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate1RX_arm64.h"
#include "PerfectHashJitRawDogMulshrolate1RX16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate1RXIndex32x4_arm64.h"
#include "PerfectHashJitRawDogMulshrolate1RX16Index32x4_arm64.h"
#include "PerfectHashJitRawDogMulshrolate1RXIndex32x8_arm64.h"
#include "PerfectHashJitRawDogMulshrolate1RX16Index32x8_arm64.h"
#include "PerfectHashJitRawDogMulshrolate1RXIndex32x16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate1RX16Index32x16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate2RX_arm64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate3RX_arm64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate2RXIndex32x4_arm64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Index32x4_arm64.h"
#include "PerfectHashJitRawDogMulshrolate3RXIndex32x4_arm64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16Index32x4_arm64.h"
#include "PerfectHashJitRawDogMulshrolate2RXIndex32x8_arm64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Index32x8_arm64.h"
#include "PerfectHashJitRawDogMulshrolate2RXIndex32x16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate2RX16Index32x16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate3RXIndex32x8_arm64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16Index32x8_arm64.h"
#include "PerfectHashJitRawDogMulshrolate3RXIndex32x16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate3RX16Index32x16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate4RX_arm64.h"
#include "PerfectHashJitRawDogMulshrolate4RX16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate4RXIndex32x4_arm64.h"
#include "PerfectHashJitRawDogMulshrolate4RX16Index32x4_arm64.h"
#include "PerfectHashJitRawDogMulshrolate4RXIndex32x8_arm64.h"
#include "PerfectHashJitRawDogMulshrolate4RX16Index32x8_arm64.h"
#include "PerfectHashJitRawDogMulshrolate4RXIndex32x8Neon_arm64.h"
#include "PerfectHashJitRawDogMulshrolate4RX16Index32x8Neon_arm64.h"
#include "PerfectHashJitRawDogMulshrolate4RXIndex32x16_arm64.h"
#include "PerfectHashJitRawDogMulshrolate4RX16Index32x16_arm64.h"
#endif

#define RAWDOG_SENTINEL_ASSIGNED    0xA1A1A1A1A1A1A1A1ULL
#define RAWDOG_SENTINEL_SEED1       0xB1B1B1B1B1B1B1B1ULL
#define RAWDOG_SENTINEL_SEED2       0xC1C1C1C1C1C1C1C1ULL
#define RAWDOG_SENTINEL_SEED3_BYTE1 0xD1D1D1D1D1D1D1D1ULL
#define RAWDOG_SENTINEL_SEED3_BYTE2 0xE1E1E1E1E1E1E1E1ULL
#define RAWDOG_SENTINEL_SEED3_BYTE3 0xD2D2D2D2D2D2D2D2ULL
#define RAWDOG_SENTINEL_SEED4       0xB2B2B2B2B2B2B2B2ULL
#define RAWDOG_SENTINEL_SEED5       0xB3B3B3B3B3B3B3B3ULL
#define RAWDOG_SENTINEL_HASH_MASK   0xF1F1F1F1F1F1F1F1ULL
#define RAWDOG_SENTINEL_INDEX_MASK  0x2121212121212121ULL
#define RAWDOG_SENTINEL_IMM32_SEED1       0xB1C2D3E4ULL
#define RAWDOG_SENTINEL_IMM32_SEED2       0xC2D3E4F5ULL
#define RAWDOG_SENTINEL_IMM32_SEED3_BYTE1 0xD31BEF20ULL
#define RAWDOG_SENTINEL_IMM32_SEED3_BYTE2 0xE4F50617ULL
#define RAWDOG_SENTINEL_IMM32_HASH_MASK   0xF5061728ULL
#define RAWDOG_SENTINEL_IMM32_INDEX_MASK  0x06172839ULL
#define RAWDOG_IMM8_TABLE_MAGIC           0x8C4B2A1D9F573E61ULL
#endif // PH_HAS_RAWDOG_JIT_BLOBS

#if defined(PH_RAWDOG_X64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("xsave")))
#endif
static
ULONGLONG
RawDogGetXcr0(
    _In_opt_ PRTL Rtl
    )
{
    if (!ARGUMENT_PRESENT(Rtl) || Rtl->CpuFeatures.OSXSAVE == FALSE) {
        return 0;
    }

    return _xgetbv(0);
}

static
BOOLEAN
RawDogHostHasAvx(
    _In_opt_ PRTL Rtl
    )
{
    if (!ARGUMENT_PRESENT(Rtl) ||
        Rtl->CpuFeatures.AVX == FALSE ||
        (RawDogGetXcr0(Rtl) & 0x6) != 0x6) {
        return FALSE;
    }

    return TRUE;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
DECLSPEC_NOINLINE
static
VOID
RawDogProbeAvx2(
    VOID
    )
{
    int data[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    __m256i indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i values = _mm256_i32gather_epi32(data, indices, 4);
    volatile __m256i sink = values;
    (void)sink;
}

static
BOOLEAN
RawDogHostHasAvx2(
    _In_opt_ PRTL Rtl
    )
{
    if (!ARGUMENT_PRESENT(Rtl) ||
        Rtl->CpuFeatures.AVX2 == FALSE ||
        !RawDogHostHasAvx(Rtl)) {
        return FALSE;
    }

    TRY_AVX2 {
        RawDogProbeAvx2();
    } CATCH_EXCEPTION_ILLEGAL_INSTRUCTION {
        return FALSE;
    }

    return TRUE;
}

#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
static
BOOLEAN
RawDogHostSupportsAvx512Kernel(
    _In_opt_ PRTL Rtl,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId
    )
{
    if (!ARGUMENT_PRESENT(Rtl) ||
        Rtl->CpuFeatures.AVX512F == FALSE ||
        (RawDogGetXcr0(Rtl) & 0xE6) != 0xE6) {
        return FALSE;
    }

    // Both Mulshrolate4RX x16 kernels use only AVX-512F instructions.
    return (HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId ||
            (Rtl->CpuFeatures.AVX512DQ &&
             Rtl->CpuFeatures.AVX512BW &&
             Rtl->CpuFeatures.AVX512VL));
}
#endif

static
BOOLEAN
RawDogHostHasAvx512F(
    _In_opt_ PRTL Rtl
    )
{
    if (!ARGUMENT_PRESENT(Rtl) ||
        Rtl->CpuFeatures.AVX512F == FALSE ||
        (RawDogGetXcr0(Rtl) & 0xE6) != 0xE6) {
        return FALSE;
    }

    return TRUE;
}
#endif

#if defined(PH_RAWDOG_X64)
static const CHAR RawDogTargetCpu[] = "rawdog-x64";
#elif defined(PH_RAWDOG_ARM64)
static const CHAR RawDogTargetCpu[] = "rawdog-arm64";
#else
static const CHAR RawDogTargetCpu[] = "";
#endif

#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
typedef struct _RAW_DOG_PATCH_ENTRY {
    ULONGLONG Sentinel;
    ULONGLONG Value;
    PCSZ Name;
    ULONG SizeInBytes;
    ULONG Reserved;
} RAW_DOG_PATCH_ENTRY;

typedef struct _RAW_DOG_BLOB {
    PBYTE Code;
    SIZE_T Size;
} RAW_DOG_BLOB;

#if defined(PH_RAWDOG_ARM64)
#define RAWDOG_BLOB_NAME(Name) PerfectHashJitRawDog##Name##_arm64
#else
#define RAWDOG_BLOB_NAME(Name) PerfectHashJitRawDog##Name##_x64
#endif
#define RAWDOG_BLOB(Name) { (PBYTE)RAWDOG_BLOB_NAME(Name), sizeof(RAWDOG_BLOB_NAME(Name)) }

// Each pair contains the 32-bit and 16-bit assigned-table variants, respectively.
static const RAW_DOG_BLOB RawDogMulshrolate4RXIndex32[] = {
    RAWDOG_BLOB(Mulshrolate4RX),
    RAWDOG_BLOB(Mulshrolate4RX16)
};
static const RAW_DOG_BLOB RawDogMulshrolate4RXIndex32x4[] = {
    RAWDOG_BLOB(Mulshrolate4RXIndex32x4),
    RAWDOG_BLOB(Mulshrolate4RX16Index32x4)
};
static const RAW_DOG_BLOB RawDogMulshrolate4RXIndex32x8[] = {
    RAWDOG_BLOB(Mulshrolate4RXIndex32x8),
    RAWDOG_BLOB(Mulshrolate4RX16Index32x8)
};
#if defined(PH_RAWDOG_ARM64)
static const RAW_DOG_BLOB RawDogMulshrolate4RXIndex32x8Neon[] = {
    RAWDOG_BLOB(Mulshrolate4RXIndex32x8Neon),
    RAWDOG_BLOB(Mulshrolate4RX16Index32x8Neon)
};
#endif
static const RAW_DOG_BLOB RawDogMulshrolate4RXIndex32x16[] = {
    RAWDOG_BLOB(Mulshrolate4RXIndex32x16),
    RAWDOG_BLOB(Mulshrolate4RX16Index32x16)
};

#undef RAWDOG_BLOB
#undef RAWDOG_BLOB_NAME

#if defined(PH_RAWDOG_ARM64)

//
// Copy the template before specializing its shift immediates.  The last three
// words are byte offsets emitted by the assembler in NeonShiftOffsets.
//

static
HRESULT
SpecializeRawDogNeonX8Shifts(
    _Out_writes_bytes_(Template->Size) PULONG Words,
    _In_ const RAW_DOG_BLOB *Template,
    _In_ ULONG_BYTES Seed3
    )
{
    const ULONG Shifts[] = { Seed3.Byte2, Seed3.Byte3, Seed3.Byte1 };
    const SIZE_T WordCount = Template->Size / sizeof(*Words);
    const ULONG *Offsets;
    ULONG Group;
    ULONG Index;

    if (Template->Size % sizeof(*Words) != 0 ||
        WordCount < ARRAYSIZE(Shifts) + 4) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    memcpy(Words, Template->Code, Template->Size);
    Offsets = Words + WordCount - ARRAYSIZE(Shifts);

    for (Group = 0; Group < ARRAYSIZE(Shifts); Group++) {
        ULONG Offset = Offsets[Group];
        ULONG Shift = Shifts[Group] & 31;
        PULONG Instructions;

        if (Offset % sizeof(*Words) != 0 ||
            Offset / sizeof(*Words) > WordCount - ARRAYSIZE(Shifts) - 4) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }

        Instructions = Words + Offset / sizeof(*Words);
        for (Index = 0; Index < 4; Index++) {
            const ULONG Shl = 0x4f205400u;
            const ULONG Sri = 0x6f204400u;
            const ULONG Ushr = 0x6f200400u;
            ULONG Opcode = Group == 2 ? Ushr : (Index < 2 ? Shl : Sri);

            //
            // Rotations use SHL #0 twice, then SRI #32 twice.  The final
            // group uses four in-place USHR #32 instructions.  Bits 0..9
            // identify the registers and bits 16..20 encode the shift.
            //

            if ((Instructions[Index] & ~0x3ffu) != Opcode) {
                return PH_E_INVARIANT_CHECK_FAILED;
            }
            if (Group == 2 && Shift == 0) {
                //
                // NOP: USHR has no #0 encoding.
                //

                Instructions[Index] = 0xd503201fu;
            } else {
                Instructions[Index] |= ((0u - Shift) & 31u) << 16;
            }
        }
    }

    return S_OK;
}
#endif

static
ULONG
GetRawDogSeed3Byte2ForImm8Patch(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Seed3Byte1,
    _In_ ULONG Seed3Byte2
    )
{
    if (HashFunctionId == PerfectHashHashMultiplyShiftRXFunctionId) {
        return Seed3Byte1;
    }

    return Seed3Byte2;
}

static
ULONG
GetRawDogVectorVersion(VOID)
{
    const char *Value = NULL;

#if defined(PH_WINDOWS)
    char Buffer[16] = { 0 };
    size_t Length = 0;

    if (getenv_s(&Length,
                 Buffer,
                 sizeof(Buffer),
                 "PH_RAWDOG_VECTOR_VERSION") == 0 &&
        Length > 0) {
        Buffer[sizeof(Buffer) - 1] = '\0';
        Value = Buffer;
    }
#else
    Value = getenv("PH_RAWDOG_VECTOR_VERSION");
#endif
    if (!Value || *Value == '\0') {
        // TODO: Consider per-ISA defaults once AVX-512 v3 is available.
        return 3;
    }

    if (*Value == '3') {
        return 3;
    }

    if (*Value == '2') {
        return 2;
    }

    if (*Value == '4') {
        return 4;
    }

    return 3;
}

#if defined(PH_RAWDOG_X64)
static
BOOLEAN
RawDogTraceCpuFeaturesEnabled(VOID)
{
    const char *Value = NULL;

#if defined(PH_WINDOWS)
    char Buffer[16] = { 0 };
    size_t Length = 0;

    if (getenv_s(&Length,
                 Buffer,
                 sizeof(Buffer),
                 "PH_RAWDOG_TRACE_CPU") == 0 &&
        Length > 0) {
        Buffer[sizeof(Buffer) - 1] = '\0';
        Value = Buffer;
    }
#else
    Value = getenv("PH_RAWDOG_TRACE_CPU");
#endif

    if (!Value || *Value == '\0') {
        return FALSE;
    }

    if (*Value == '1' || *Value == 'y' || *Value == 'Y' ||
        *Value == 't' || *Value == 'T') {
        return TRUE;
    }

    return FALSE;
}

static
VOID
RawDogTraceCpuFeatures(
    _In_opt_ PRTL Rtl,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID RequestedIsa,
    _In_ ULONG VectorVersion,
    _In_ BOOLEAN HostHasAvx2,
    _In_ BOOLEAN HostHasAvx512,
    _In_ BOOLEAN AllowAvx2,
    _In_ BOOLEAN AllowAvx512
    )
{
    unsigned long long Xcr0 = 0;
    ULONG Avx = 0;
    ULONG Avx2 = 0;
    ULONG Avx512 = 0;
    ULONG Osxsave = 0;

    if (!RawDogTraceCpuFeaturesEnabled()) {
        return;
    }

    if (ARGUMENT_PRESENT(Rtl)) {
        Avx = (ULONG)Rtl->CpuFeatures.AVX;
        Avx2 = (ULONG)Rtl->CpuFeatures.AVX2;
        Avx512 = (ULONG)Rtl->CpuFeatures.AVX512F;
        Osxsave = (ULONG)Rtl->CpuFeatures.OSXSAVE;
        Xcr0 = RawDogGetXcr0(Rtl);
    }

    fprintf(stderr,
            "RawDogCpuFeatures: AVX=%lu AVX2=%lu AVX512F=%lu OSXSAVE=%lu "
            "XCR0=0x%llx HostHasAvx2=%lu HostHasAvx512=%lu AllowAvx2=%lu "
            "AllowAvx512=%lu JitMaxIsa=%lu VectorVersion=%lu\n",
            (unsigned long)Avx,
            (unsigned long)Avx2,
            (unsigned long)Avx512,
            (unsigned long)Osxsave,
            Xcr0,
            (unsigned long)HostHasAvx2,
            (unsigned long)HostHasAvx512,
            (unsigned long)AllowAvx2,
            (unsigned long)AllowAvx512,
            (unsigned long)RequestedIsa,
            (unsigned long)VectorVersion);
    fflush(stderr);
}
#endif
#endif // PH_HAS_RAWDOG_JIT_BLOBS

static
VOID
CopyRawDogString(
    _Out_writes_(BufferSize) PCHAR Dest,
    _In_ SIZE_T BufferSize,
    _In_opt_ const char *Source
    )
{
    if (!Dest || BufferSize == 0) {
        return;
    }

    if (!Source || *Source == '\0') {
        Dest[0] = '\0';
        return;
    }

#if defined(PH_WINDOWS)
    strncpy_s(Dest, BufferSize, Source, _TRUNCATE);
#else
    strncpy(Dest, Source, BufferSize - 1);
    Dest[BufferSize - 1] = '\0';
#endif
}

static
HRESULT
EnsureRawDogAssigned16Padding(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PPERFECT_HASH_TABLE_JIT Jit,
    _Out_ PULONGLONG Assigned
    )
{
    PTABLE_INFO_ON_DISK TableInfo;
    ULONGLONG SizeInBytes;
    ULONGLONG AllocSizeInBytes;
    PVOID Buffer;
    PALLOCATOR Allocator;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Jit) ||
        !ARGUMENT_PRESENT(Assigned)) {
        return E_POINTER;
    }

    if (ARGUMENT_PRESENT(Jit->Assigned16Padded)) {
        *Assigned = (ULONGLONG)(ULONG_PTR)Jit->Assigned16Padded;
        return S_OK;
    }

    if (!ARGUMENT_PRESENT(Table->Assigned16)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    TableInfo = Table->TableInfoOnDisk;
    if (!ARGUMENT_PRESENT(TableInfo)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    SizeInBytes = (
        TableInfo->NumberOfTableElements.QuadPart * sizeof(USHORT)
    );
    AllocSizeInBytes = SizeInBytes + sizeof(ULONG);

    Allocator = Table->Allocator;
    Buffer = Allocator->Vtbl->Calloc(Allocator, 1, AllocSizeInBytes);
    if (!Buffer) {
        return E_OUTOFMEMORY;
    }

    memcpy(Buffer, Table->Assigned16, SizeInBytes);

    Jit->Assigned16Padded = Buffer;
    Jit->Assigned16PaddedSize = AllocSizeInBytes;
    *Assigned = (ULONGLONG)(ULONG_PTR)Buffer;

    return S_OK;
}

_Use_decl_annotations_
VOID
PerfectHashTableJitRundownRawDog(
    PPERFECT_HASH_TABLE Table
    );

static
VOID
FreeRawDogCode(
    _Inout_ PVOID *CodePointer
    )
{
    if (ARGUMENT_PRESENT(CodePointer) && *CodePointer) {
        VirtualFree(*CodePointer, 0, MEM_RELEASE);
        *CodePointer = NULL;
    }
}

#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
static
HRESULT
PatchRawDogSentinel(
    _Inout_ PBYTE Code,
    _In_ SIZE_T CodeSize,
    _In_ ULONGLONG Sentinel,
    _In_ ULONGLONG Value,
    _In_ ULONG SizeInBytes,
    _In_ PCSZ Name
    )
{
    SIZE_T Offset;
    ULONG Matches = 0;
    ULONG Size = SizeInBytes ? SizeInBytes : sizeof(ULONGLONG);

    if (Size != 1 && Size != 2 && Size != 4 && Size != 8) {
        UNREFERENCED_PARAMETER(Name);
        return E_INVALIDARG;
    }

    for (Offset = 0; Offset + Size <= CodeSize; Offset++) {
        if (memcmp(Code + Offset, &Sentinel, Size) == 0) {
            memcpy(Code + Offset, &Value, Size);
            Matches++;
        }
    }

    if (Matches != 1) {
        UNREFERENCED_PARAMETER(Name);
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    return S_OK;
}

static
HRESULT
PatchRawDogImm8Table(
    _Inout_ PBYTE Code,
    _In_ SIZE_T CodeSize,
    _In_ ULONG Seed3Byte1,
    _In_ ULONG Seed3Byte2
    )
{
    SIZE_T Offset;
    SIZE_T MatchOffset = 0;
    ULONG Matches = 0;
    ULONGLONG Magic = RAWDOG_IMM8_TABLE_MAGIC;
    ULONG Count = 0;
    ULONG EntryOffset = 0;
    ULONG PatchOffset = 0;
    ULONG RequiredCount = 2;

    if (!ARGUMENT_PRESENT(Code) || CodeSize < sizeof(Magic)) {
        return S_OK;
    }

    for (Offset = 0; Offset + sizeof(Magic) <= CodeSize; Offset++) {
        if (memcmp(Code + Offset, &Magic, sizeof(Magic)) == 0) {
            MatchOffset = Offset;
            Matches++;
            if (Matches > 1) {
                return PH_E_INVARIANT_CHECK_FAILED;
            }
        }
    }

    if (Matches == 0) {
        return S_OK;
    }

    if (MatchOffset + sizeof(Magic) + sizeof(ULONG) * 2 > CodeSize) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    memcpy(&Count, Code + MatchOffset + sizeof(Magic), sizeof(Count));
    if (Count < RequiredCount || (Count & 1)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    if (MatchOffset + sizeof(Magic) + sizeof(ULONG) * 2 +
        (sizeof(ULONG) * Count) > CodeSize) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    EntryOffset = (ULONG)(MatchOffset + sizeof(Magic) + sizeof(ULONG) * 2);
    for (ULONG EntryIndex = 0; EntryIndex < Count; EntryIndex++) {
        const ULONG Seed3Byte = (EntryIndex & 1) ? Seed3Byte2 : Seed3Byte1;

        memcpy(&PatchOffset,
               Code + EntryOffset + (sizeof(ULONG) * EntryIndex),
               sizeof(PatchOffset));
        if (PatchOffset >= CodeSize) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        Code[PatchOffset] = (BYTE)(Seed3Byte & 0xffu);
    }

    return S_OK;
}

static
HRESULT
CreateRawDogCode(
    _In_ PBYTE SourceCode,
    _In_ SIZE_T CodeSize,
    _In_reads_(EntryCount) RAW_DOG_PATCH_ENTRY *Entries,
    _In_ ULONG EntryCount,
    _In_ ULONG Seed3Byte1,
    _In_ ULONG Seed3Byte2,
    _Out_ PBYTE *CodeOut
    )
{
    BOOL Success;
    DWORD OldProtect = 0;
    SIZE_T AllocSize;
    PBYTE Code;
    ULONG EntryIndex;
    HRESULT Result;

    if (!ARGUMENT_PRESENT(SourceCode) ||
        CodeSize == 0 ||
        !ARGUMENT_PRESENT(Entries) ||
        EntryCount == 0 ||
        !ARGUMENT_PRESENT(CodeOut)) {
        return E_INVALIDARG;
    }

    *CodeOut = NULL;
    AllocSize = ALIGN_UP(CodeSize, PAGE_SIZE);

    Code = (PBYTE)VirtualAlloc(NULL,
                               AllocSize,
                               MEM_RESERVE | MEM_COMMIT,
                               PAGE_READWRITE);
    if (!Code) {
        SYS_ERROR(VirtualAlloc);
        return E_OUTOFMEMORY;
    }

    memcpy(Code, SourceCode, CodeSize);

    for (EntryIndex = 0; EntryIndex < EntryCount; EntryIndex++) {
        Result = PatchRawDogSentinel(Code,
                                     CodeSize,
                                     Entries[EntryIndex].Sentinel,
                                     Entries[EntryIndex].Value,
                                     Entries[EntryIndex].SizeInBytes,
                                     Entries[EntryIndex].Name);
        if (FAILED(Result)) {
            VirtualFree(Code, 0, MEM_RELEASE);
            return Result;
        }
    }

    Result = PatchRawDogImm8Table(Code,
                                  CodeSize,
                                  Seed3Byte1,
                                  Seed3Byte2);
    if (FAILED(Result)) {
        VirtualFree(Code, 0, MEM_RELEASE);
        return Result;
    }

    Success = VirtualProtect(Code,
                             AllocSize,
                             PAGE_EXECUTE_READ,
                             &OldProtect);
    if (!Success) {
        SYS_ERROR(VirtualProtect);
        VirtualFree(Code, 0, MEM_RELEASE);
        return PH_E_SYSTEM_CALL_FAILED;
    }

#if defined(PH_WINDOWS)
    if (!FlushInstructionCache(GetCurrentProcess(), Code, CodeSize)) {
        SYS_ERROR(FlushInstructionCache);
        VirtualFree(Code, 0, MEM_RELEASE);
        return PH_E_SYSTEM_CALL_FAILED;
    }
#elif defined(__GNUC__)
    __builtin___clear_cache((char *)Code, (char *)Code + CodeSize);
#endif

    *CodeOut = Code;
    return S_OK;
}

#if defined(PH_WINDOWS) && defined(PH_RAWDOG_ARM64)
static
HRESULT
RegisterRawDogBatchUnwind(
    PBYTE Code,
    SIZE_T CodeSize,
    ULONG FrameBytes,
    PRUNTIME_FUNCTION Entry
    )
{
    const ULONG *Words = (const ULONG *)Code;
    SIZE_T Count = CodeSize / sizeof(*Words);
    ULONG SaveFpLr, RestoreFpLr;
    SIZE_T End;

    // The packed Windows ARM64 unwind format describes the canonical pair:
    // stp fp,lr,[sp,#-FrameBytes]!; mov fp,sp ... ldp fp,lr,[sp],#FrameBytes; ret.
    // Check the frame instructions before registering them. The literal pool
    // after RET is data and must be outside the unwind range.
    SaveFpLr = 0xa9807bfdu | (((0u - FrameBytes / 8) & 0x7f) << 15);
    RestoreFpLr = 0xa8c07bfdu | ((FrameBytes / 8) << 15);
    if (Count < 4 || Words[0] != SaveFpLr || Words[1] != 0x910003fdu) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    for (End = 3; End < Count; End++) {
        if (Words[End] == 0xd65f03c0u) {
            break;
        }
    }
    if (End == Count || End + 1 > 0x7ff || Words[End-1] != RestoreFpLr) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    Entry->Flag = 1;
    Entry->CR = 3;
    Entry->FrameSize = FrameBytes / 16;
    Entry->FunctionLength = (ULONG)(End + 1);
    if (!RtlAddFunctionTable(Entry, 1, (ULONG_PTR)Code)) {
        Entry->UnwindData = 0;
        return PH_E_SYSTEM_CALL_FAILED;
    }
    return S_OK;
}
#endif
#endif // PH_HAS_RAWDOG_JIT_BLOBS

static
HRESULT
CompileChm01IndexJitRawDog(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PPERFECT_HASH_TABLE_JIT Jit,
    _In_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags
    )
{
    PTABLE_INFO_ON_DISK TableInfo;
    ULONGLONG Assigned;
    PBYTE Code;
    BOOLEAN UseAssigned16;
    HRESULT Result;
#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
    ULONG_BYTES Seed3Bytes;
    SIZE_T CodeSize;
    PBYTE SourceCode;
    RAW_DOG_PATCH_ENTRY Entries[10];
    ULONG EntryCount = 0;
#endif

    if (!IsGoodPerfectHashHashFunctionId(Table->HashFunctionId) ||
        Table->MaskFunctionId != PerfectHashAndMaskFunctionId) {
        return PH_E_NOT_IMPLEMENTED;
    }

    UseAssigned16 = (Table->State.UsingAssigned16 != FALSE);
    if (UseAssigned16) {
        if (!ARGUMENT_PRESENT(Table->Assigned16)) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
    } else if (!ARGUMENT_PRESENT(Table->TableData)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    TableInfo = Table->TableInfoOnDisk;
    if (!ARGUMENT_PRESENT(TableInfo)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    if (UseAssigned16) {
        Result = EnsureRawDogAssigned16Padding(Table, Jit, &Assigned);
        if (FAILED(Result)) {
            return Result;
        }
    } else {
        Assigned = (ULONGLONG)(ULONG_PTR)(PVOID)Table->TableData;
    }

#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
    if (Table->State.UsingBipartite != FALSE ||
        Table->State.UsingFastRange != FALSE)
#endif
    {
        RAWDOG_EMIT_SPEC Spec;

        Result = RawDogBuildEmitSpecFromTable(Table, Assigned, &Spec);
        if (FAILED(Result)) {
            return Result;
        }
        Code = NULL;
        Result = RawDogEmitScalarIndex32(&Spec, &Code);
        if (FAILED(Result)) {
            return Result;
        }
        Jit->ExecutionEngine = Code;
        Jit->Index32Function = Code;
        Jit->Flags.Index32Compiled = TRUE;
        Jit->Flags.BackendRawDog = TRUE;
        Jit->JitMaxIsa = CompileFlags->JitMaxIsa;
        CopyRawDogString(Jit->TargetCpu,
                         sizeof(Jit->TargetCpu),
                         RawDogTargetCpu);
        return S_OK;
    }

#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
    Seed3Bytes.AsULong = TableInfo->Seed3;
    SourceCode = NULL;
    CodeSize = 0;

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable:4061)
#endif
    switch (Table->HashFunctionId) {
        case PerfectHashHashMultiplyShiftRFunctionId:
#if defined(PH_RAWDOG_ARM64)
            if (UseAssigned16) {
                SourceCode = (PBYTE)PerfectHashJitRawDogMultiplyShiftR16_arm64;
                CodeSize = sizeof(PerfectHashJitRawDogMultiplyShiftR16_arm64);
            } else {
                SourceCode = (PBYTE)PerfectHashJitRawDogMultiplyShiftR_arm64;
                CodeSize = sizeof(PerfectHashJitRawDogMultiplyShiftR_arm64);
            }
#else
            if (UseAssigned16) {
                SourceCode = (PBYTE)PerfectHashJitRawDogMultiplyShiftR16_x64;
                CodeSize = sizeof(PerfectHashJitRawDogMultiplyShiftR16_x64);
            } else {
                SourceCode = (PBYTE)PerfectHashJitRawDogMultiplyShiftR_x64;
                CodeSize = sizeof(PerfectHashJitRawDogMultiplyShiftR_x64);
            }
#endif
#if defined(PH_RAWDOG_X64)
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_ASSIGNED,
                Assigned,
                "Assigned",
                sizeof(ULONGLONG)
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_SEED1,
                (ULONGLONG)TableInfo->Seed1,
                "Seed1Imm",
                sizeof(ULONG)
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_SEED2,
                (ULONGLONG)TableInfo->Seed2,
                "Seed2Imm",
                sizeof(ULONG)
            };
#if defined(PH_RAWDOG_MSR_ONLY)
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_SEED3_BYTE1,
                (ULONGLONG)Seed3Bytes.Byte1,
                "Seed3Byte1Imm",
                sizeof(ULONG)
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_SEED3_BYTE2,
                (ULONGLONG)Seed3Bytes.Byte2,
                "Seed3Byte2Imm",
                sizeof(ULONG)
            };
#endif
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_HASH_MASK,
                (ULONGLONG)Table->HashMask,
                "HashMaskImm",
                sizeof(ULONG)
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_INDEX_MASK,
                (ULONGLONG)Table->IndexMask,
                "IndexMaskImm",
                sizeof(ULONG)
            };
#else
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_ASSIGNED,
                Assigned,
                "Assigned"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED1,
                (ULONGLONG)TableInfo->Seed1,
                "Seed1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED2,
                (ULONGLONG)TableInfo->Seed2,
                "Seed2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE1,
                (ULONGLONG)Seed3Bytes.Byte1,
                "Seed3Byte1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE2,
                (ULONGLONG)Seed3Bytes.Byte2,
                "Seed3Byte2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_HASH_MASK,
                (ULONGLONG)Table->HashMask,
                "HashMask"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_INDEX_MASK,
                (ULONGLONG)Table->IndexMask,
                "IndexMask"
            };
#endif
            break;

        case PerfectHashHashMultiplyShiftRXFunctionId:
#if defined(PH_RAWDOG_ARM64)
            if (UseAssigned16) {
                SourceCode = (PBYTE)PerfectHashJitRawDogMultiplyShiftRX16_arm64;
                CodeSize = sizeof(PerfectHashJitRawDogMultiplyShiftRX16_arm64);
            } else {
                SourceCode = (PBYTE)PerfectHashJitRawDogMultiplyShiftRX_arm64;
                CodeSize = sizeof(PerfectHashJitRawDogMultiplyShiftRX_arm64);
            }
#elif defined(PH_RAWDOG_X64)
            if (UseAssigned16) {
                SourceCode = (PBYTE)PerfectHashJitRawDogMultiplyShiftRX16_x64;
                CodeSize = sizeof(PerfectHashJitRawDogMultiplyShiftRX16_x64);
            } else {
                SourceCode = (PBYTE)PerfectHashJitRawDogMultiplyShiftRX_x64;
                CodeSize = sizeof(PerfectHashJitRawDogMultiplyShiftRX_x64);
            }
#else
            return PH_E_NOT_IMPLEMENTED;
#endif
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_ASSIGNED,
                Assigned,
                "Assigned"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED1,
                (ULONGLONG)TableInfo->Seed1,
                "Seed1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED2,
                (ULONGLONG)TableInfo->Seed2,
                "Seed2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE1,
                (ULONGLONG)Seed3Bytes.Byte1,
                "Seed3Byte1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_INDEX_MASK,
                (ULONGLONG)Table->IndexMask,
                "IndexMask"
            };
            break;

        case PerfectHashHashMulshrolate1RXFunctionId:
#if defined(PH_RAWDOG_ARM64)
            if (UseAssigned16) {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate1RX16_arm64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate1RX16_arm64);
            } else {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate1RX_arm64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate1RX_arm64);
            }
#elif defined(PH_RAWDOG_X64)
            if (UseAssigned16) {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate1RX16_x64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate1RX16_x64);
            } else {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate1RX_x64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate1RX_x64);
            }
#endif
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_ASSIGNED,
                Assigned,
                "Assigned"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED1,
                (ULONGLONG)TableInfo->Seed1,
                "Seed1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED2,
                (ULONGLONG)TableInfo->Seed2,
                "Seed2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE1,
                (ULONGLONG)Seed3Bytes.Byte1,
                "Seed3Byte1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE2,
                (ULONGLONG)Seed3Bytes.Byte2,
                "Seed3Byte2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_INDEX_MASK,
                (ULONGLONG)Table->IndexMask,
                "IndexMask"
            };
            break;

        case PerfectHashHashMulshrolate2RXFunctionId:
#if defined(PH_RAWDOG_ARM64)
            if (UseAssigned16) {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate2RX16_arm64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate2RX16_arm64);
            } else {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate2RX_arm64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate2RX_arm64);
            }
#elif defined(PH_RAWDOG_X64)
            if (UseAssigned16) {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate2RX16_x64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate2RX16_x64);
            } else {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate2RX_x64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate2RX_x64);
            }
#endif
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_ASSIGNED,
                Assigned,
                "Assigned"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED1,
                (ULONGLONG)TableInfo->Seed1,
                "Seed1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED2,
                (ULONGLONG)TableInfo->Seed2,
                "Seed2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE1,
                (ULONGLONG)Seed3Bytes.Byte1,
                "Seed3Byte1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE2,
                (ULONGLONG)Seed3Bytes.Byte2,
                "Seed3Byte2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE3,
                (ULONGLONG)Seed3Bytes.Byte3,
                "Seed3Byte3"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_INDEX_MASK,
                (ULONGLONG)Table->IndexMask,
                "IndexMask"
            };
            break;

#if defined(PH_RAWDOG_ARM64)
        case PerfectHashHashMulshrolate3RXFunctionId:
            if (UseAssigned16) {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate3RX16_arm64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate3RX16_arm64);
            } else {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate3RX_arm64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate3RX_arm64);
            }
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_ASSIGNED,
                Assigned,
                "Assigned"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED1,
                (ULONGLONG)TableInfo->Seed1,
                "Seed1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED2,
                (ULONGLONG)TableInfo->Seed2,
                "Seed2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE1,
                (ULONGLONG)Seed3Bytes.Byte1,
                "Seed3Byte1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE2,
                (ULONGLONG)Seed3Bytes.Byte2,
                "Seed3Byte2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE3,
                (ULONGLONG)Seed3Bytes.Byte3,
                "Seed3Byte3"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED4,
                (ULONGLONG)TableInfo->Seed4,
                "Seed4"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_INDEX_MASK,
                (ULONGLONG)Table->IndexMask,
                "IndexMask"
            };
            break;

#endif

#if defined(PH_RAWDOG_X64)
        case PerfectHashHashMulshrolate3RXFunctionId:
            if (UseAssigned16) {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate3RX16_x64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate3RX16_x64);
            } else {
                SourceCode = (PBYTE)PerfectHashJitRawDogMulshrolate3RX_x64;
                CodeSize = sizeof(PerfectHashJitRawDogMulshrolate3RX_x64);
            }
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_ASSIGNED,
                Assigned,
                "Assigned"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED1,
                (ULONGLONG)TableInfo->Seed1,
                "Seed1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED2,
                (ULONGLONG)TableInfo->Seed2,
                "Seed2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE1,
                (ULONGLONG)Seed3Bytes.Byte1,
                "Seed3Byte1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE2,
                (ULONGLONG)Seed3Bytes.Byte2,
                "Seed3Byte2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE3,
                (ULONGLONG)Seed3Bytes.Byte3,
                "Seed3Byte3"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED4,
                (ULONGLONG)TableInfo->Seed4,
                "Seed4"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_INDEX_MASK,
                (ULONGLONG)Table->IndexMask,
                "IndexMask"
            };
            break;
#endif

        case PerfectHashHashMulshrolate4RXFunctionId:
            SourceCode = RawDogMulshrolate4RXIndex32[UseAssigned16].Code;
            CodeSize = RawDogMulshrolate4RXIndex32[UseAssigned16].Size;
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_ASSIGNED,
                Assigned,
                "Assigned"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED1,
                (ULONGLONG)TableInfo->Seed1,
                "Seed1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED2,
                (ULONGLONG)TableInfo->Seed2,
                "Seed2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE1,
                (ULONGLONG)Seed3Bytes.Byte1,
                "Seed3Byte1"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE2,
                (ULONGLONG)Seed3Bytes.Byte2,
                "Seed3Byte2"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED3_BYTE3,
                (ULONGLONG)Seed3Bytes.Byte3,
                "Seed3Byte3"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED4,
                (ULONGLONG)TableInfo->Seed4,
                "Seed4"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED5,
                (ULONGLONG)TableInfo->Seed5,
                "Seed5"
            };
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_INDEX_MASK,
                (ULONGLONG)Table->IndexMask,
                "IndexMask"
            };
            break;

        default:
            return PH_E_NOT_IMPLEMENTED;
    }
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

    if (!SourceCode || CodeSize == 0) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    Result = CreateRawDogCode(SourceCode,
                              CodeSize,
                              Entries,
                              EntryCount,
                              Seed3Bytes.Byte1,
                              GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                              &Code);
    if (FAILED(Result)) {
        return Result;
    }

    Jit->ExecutionEngine = Code;
    Jit->Index32Function = Code;
    Jit->Flags.Index32Compiled = TRUE;
    Jit->Flags.BackendRawDog = TRUE;
    Jit->JitMaxIsa = CompileFlags->JitMaxIsa;

    CopyRawDogString(Jit->TargetCpu,
                     sizeof(Jit->TargetCpu),
                     RawDogTargetCpu);

    return S_OK;
#endif // PH_HAS_RAWDOG_JIT_BLOBS
}

#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
static
HRESULT
CompileChm01IndexVectorJitRawDog(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PPERFECT_HASH_TABLE_JIT Jit,
    _In_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags,
    _In_ BOOLEAN CompileIndex32x4,
    _In_ BOOLEAN CompileIndex32x8,
    _In_ BOOLEAN CompileIndex32x16,
    _Out_opt_ PERFECT_HASH_JIT_MAX_ISA_ID *UsedIsa
    )
{
#if defined(PH_RAWDOG_MSR_ONLY)
#if !defined(PH_RAWDOG_X64)
    UNREFERENCED_PARAMETER(Table);
    UNREFERENCED_PARAMETER(Jit);
    UNREFERENCED_PARAMETER(CompileFlags);
    UNREFERENCED_PARAMETER(CompileIndex32x4);
    UNREFERENCED_PARAMETER(CompileIndex32x8);
    UNREFERENCED_PARAMETER(CompileIndex32x16);

    if (ARGUMENT_PRESENT(UsedIsa)) {
        *UsedIsa = PerfectHashJitMaxIsaAuto;
    }

    return PH_E_NOT_IMPLEMENTED;
#else
    PTABLE_INFO_ON_DISK TableInfo;
    PRTL Rtl;
    ULONG_BYTES Seed3Bytes;
    ULONGLONG Assigned;
    RAW_DOG_PATCH_ENTRY Entries[10];
    ULONG EntryCount = 0;
    BOOLEAN UseAssigned16;
    BOOLEAN HostHasAvx;
    BOOLEAN HostHasAvx2;
    BOOLEAN HostHasAvx512;
    BOOLEAN AllowAvx;
    BOOLEAN AllowAvx2;
    BOOLEAN AllowAvx512;
    PERFECT_HASH_JIT_MAX_ISA_ID RequestedIsa;
    PERFECT_HASH_JIT_MAX_ISA_ID MaxIsa = PerfectHashJitMaxIsaAuto;
    ULONG VectorVersion = 0;
    PBYTE SourceCode = NULL;
    SIZE_T CodeSize = 0;
    PBYTE Code;
    HRESULT Result;

    if (!CompileIndex32x4 && !CompileIndex32x8 && !CompileIndex32x16) {
        if (ARGUMENT_PRESENT(UsedIsa)) {
            *UsedIsa = MaxIsa;
        }
        return S_OK;
    }

    if (!IsGoodPerfectHashHashFunctionId(Table->HashFunctionId) ||
        Table->MaskFunctionId != PerfectHashAndMaskFunctionId) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (Table->HashFunctionId == PerfectHashHashMulshrolate2RXFunctionId ||
        Table->HashFunctionId == PerfectHashHashMulshrolate3RXFunctionId) {
        if (CompileIndex32x4 && !CompileIndex32x8 && !CompileIndex32x16) {
            return PH_E_NOT_IMPLEMENTED;
        }
        CompileIndex32x4 = FALSE;
    }

    UseAssigned16 = (Table->State.UsingAssigned16 != FALSE);
    if (UseAssigned16) {
        if (!ARGUMENT_PRESENT(Table->Assigned16)) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
    } else if (!ARGUMENT_PRESENT(Table->TableData)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    TableInfo = Table->TableInfoOnDisk;
    if (!ARGUMENT_PRESENT(TableInfo)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    Rtl = Table->Rtl;
    HostHasAvx = RawDogHostHasAvx(Rtl);
    HostHasAvx2 = RawDogHostHasAvx2(Rtl);
    HostHasAvx512 = RawDogHostSupportsAvx512Kernel(Rtl, Table->HashFunctionId);
    RequestedIsa = (PERFECT_HASH_JIT_MAX_ISA_ID)CompileFlags->JitMaxIsa;
    AllowAvx512 = (RequestedIsa == PerfectHashJitMaxIsaAuto ||
                   RequestedIsa == PerfectHashJitMaxIsaAvx512);
    AllowAvx = (RequestedIsa == PerfectHashJitMaxIsaAuto ||
                RequestedIsa == PerfectHashJitMaxIsaAvx ||
                RequestedIsa == PerfectHashJitMaxIsaAvx2 ||
                RequestedIsa == PerfectHashJitMaxIsaAvx512);
    AllowAvx2 = (RequestedIsa == PerfectHashJitMaxIsaAuto ||
                 RequestedIsa == PerfectHashJitMaxIsaAvx2 ||
                 RequestedIsa == PerfectHashJitMaxIsaAvx512);
    VectorVersion = GetRawDogVectorVersion();
#if defined(PH_RAWDOG_X64)
    RawDogTraceCpuFeatures(Rtl,
                           RequestedIsa,
                           VectorVersion,
                           HostHasAvx2,
                           HostHasAvx512,
                           AllowAvx2,
                           AllowAvx512);
#endif

    Seed3Bytes.AsULong = TableInfo->Seed3;
    if (UseAssigned16) {
        Result = EnsureRawDogAssigned16Padding(Table, Jit, &Assigned);
        if (FAILED(Result)) {
            return Result;
        }
    } else {
        Assigned = (ULONGLONG)(ULONG_PTR)(PVOID)Table->TableData;
    }

    Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
        RAWDOG_SENTINEL_ASSIGNED,
        Assigned,
        "Assigned"
    };
    Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
        RAWDOG_SENTINEL_SEED1,
        (ULONGLONG)TableInfo->Seed1,
        "Seed1"
    };
    Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
        RAWDOG_SENTINEL_SEED2,
        (ULONGLONG)TableInfo->Seed2,
        "Seed2"
    };
    if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_HASH_MASK,
            (ULONGLONG)Table->HashMask,
            "HashMask"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else if (Table->HashFunctionId ==
               PerfectHashHashMulshrolate1RXFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else if (Table->HashFunctionId ==
               PerfectHashHashMulshrolate2RXFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE3,
            (ULONGLONG)Seed3Bytes.Byte3,
            "Seed3Byte3"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else if (Table->HashFunctionId == PerfectHashHashMulshrolate3RXFunctionId ||
               Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE3,
            (ULONGLONG)Seed3Bytes.Byte3,
            "Seed3Byte3"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED4,
            (ULONGLONG)TableInfo->Seed4,
            "Seed4"
        };
        if (Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED5,
                (ULONGLONG)TableInfo->Seed5,
                "Seed5"
            };
        }
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    }

    if (CompileIndex32x16) {
        if (!AllowAvx512 || !HostHasAvx512) {
            return PH_E_NOT_IMPLEMENTED;
        }

        if (Table->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId) {
            if (UseAssigned16) {
#if defined(PH_LINUX)
                if (VectorVersion >= 2) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMultiplyShiftR16Index32x16Avx512_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMultiplyShiftR16Index32x16Avx512_x64
                    );
                } else {
#endif
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMultiplyShiftR16Index32x16_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMultiplyShiftR16Index32x16_x64
                    );
#if defined(PH_LINUX)
                }
#endif
            } else {
#if defined(PH_LINUX)
                if (VectorVersion >= 2) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMultiplyShiftRIndex32x16Avx512_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMultiplyShiftRIndex32x16Avx512_x64
                    );
                } else {
#endif
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMultiplyShiftRIndex32x16_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMultiplyShiftRIndex32x16_x64
                    );
#if defined(PH_LINUX)
                }
#endif
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate1RXFunctionId) {
            if (!AllowAvx512 || !HostHasAvx512) {
                return PH_E_NOT_IMPLEMENTED;
            }

            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate1RX16Index32x16_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate1RX16Index32x16_x64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate1RXIndex32x16_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate1RXIndex32x16_x64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate2RXFunctionId) {
            if (UseAssigned16) {
#if defined(PH_LINUX)
                if (VectorVersion >= 4) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RX16Index32x16_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Index32x16_x64
                    );
                } else
#endif
                if (VectorVersion >= 2) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RX16Avx512_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Avx512_v2_x64
                    );
                } else {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RX16Avx512_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Avx512_v1_x64
                    );
                }
            } else {
#if defined(PH_LINUX)
                if (VectorVersion >= 4) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RXIndex32x16_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXIndex32x16_x64
                    );
                } else
#endif
                if (VectorVersion >= 2) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RXAvx512_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXAvx512_v2_x64
                    );
                } else {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RXAvx512_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXAvx512_v1_x64
                    );
                }
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate3RXFunctionId) {
            if (UseAssigned16) {
                #if defined(PH_LINUX)
                if (VectorVersion >= 4) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RX16Index32x16_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RX16Index32x16_x64
                    );
                } else
                #endif
                if (VectorVersion >= 2) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RX16Avx512_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RX16Avx512_v2_x64
                    );
                } else {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RX16Avx512_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RX16Avx512_v1_x64
                    );
                }
            } else {
                #if defined(PH_LINUX)
                if (VectorVersion >= 4) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RXIndex32x16_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RXIndex32x16_x64
                    );
                } else
                #endif
                if (VectorVersion >= 2) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RXAvx512_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RXAvx512_v2_x64
                    );
                } else {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RXAvx512_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RXAvx512_v1_x64
                    );
                }
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate4RXFunctionId) {
            SourceCode = RawDogMulshrolate4RXIndex32x16[UseAssigned16].Code;
            CodeSize = RawDogMulshrolate4RXIndex32x16[UseAssigned16].Size;
        } else {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x16_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x16_x64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x16_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x16_x64
                );
            }
        }

        Result = CreateRawDogCode(SourceCode,
                                  CodeSize,
                                  Entries,
                                  EntryCount,
                                  Seed3Bytes.Byte1,
                                  GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                  &Code);
        if (FAILED(Result)) {
            return Result;
        }

        Jit->Index32x16Function = Code;
        Jit->Flags.Index32x16Compiled = TRUE;
        Jit->Flags.Index32x16Vector = TRUE;
        MaxIsa = PerfectHashJitMaxIsaAvx512;
    }

    if (CompileIndex32x8) {
        if (!AllowAvx2 || !HostHasAvx2) {
            return PH_E_NOT_IMPLEMENTED;
        }

        if (Table->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftR16Index32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftR16Index32x8_x64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRIndex32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRIndex32x8_x64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate1RXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate1RX16Index32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate1RX16Index32x8_x64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate1RXIndex32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate1RXIndex32x8_x64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate2RXFunctionId) {
            if (UseAssigned16) {
#if defined(PH_LINUX)
                if (VectorVersion >= 4) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RX16Index32x8_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Index32x8_x64
                    );
                } else
#endif
                if (VectorVersion == 3) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RX16Avx2_v3_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Avx2_v3_x64
                    );
                } else if (VectorVersion == 2) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RX16Avx2_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Avx2_v2_x64
                    );
                } else {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RX16Avx2_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Avx2_v1_x64
                    );
                }
            } else {
#if defined(PH_LINUX)
                if (VectorVersion >= 4) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RXIndex32x8_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXIndex32x8_x64
                    );
                } else
#endif
                if (VectorVersion == 3) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RXAvx2_v3_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXAvx2_v3_x64
                    );
                } else if (VectorVersion == 2) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RXAvx2_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXAvx2_v2_x64
                    );
                } else {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate2RXAvx2_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXAvx2_v1_x64
                    );
                }
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate3RXFunctionId) {
            if (UseAssigned16) {
                #if defined(PH_LINUX)
                if (VectorVersion >= 4) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RX16Index32x8_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RX16Index32x8_x64
                    );
                } else
                #endif
                if (VectorVersion == 3) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RX16Avx2_v3_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RX16Avx2_v3_x64
                    );
                } else if (VectorVersion == 2) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RX16Avx2_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RX16Avx2_v2_x64
                    );
                } else {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RX16Avx2_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RX16Avx2_v1_x64
                    );
                }
            } else {
                #if defined(PH_LINUX)
                if (VectorVersion >= 4) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RXIndex32x8_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RXIndex32x8_x64
                    );
                } else
                #endif
                if (VectorVersion == 3) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RXAvx2_v3_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RXAvx2_v3_x64
                    );
                } else if (VectorVersion == 2) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RXAvx2_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RXAvx2_v2_x64
                    );
                } else {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMulshrolate3RXAvx2_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate3RXAvx2_v1_x64
                    );
                }
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate4RXFunctionId) {
            SourceCode = RawDogMulshrolate4RXIndex32x8[UseAssigned16].Code;
            CodeSize = RawDogMulshrolate4RXIndex32x8[UseAssigned16].Size;
        } else {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x8_x64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x8_x64
                );
            }
        }

        Result = CreateRawDogCode(SourceCode,
                                  CodeSize,
                                  Entries,
                                  EntryCount,
                                  Seed3Bytes.Byte1,
                                  GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                  &Code);
        if (FAILED(Result)) {
            return Result;
        }

        Jit->Index32x8Function = Code;
        Jit->Flags.Index32x8Compiled = TRUE;
        Jit->Flags.Index32x8Vector = TRUE;
        if (MaxIsa == PerfectHashJitMaxIsaAuto) {
            MaxIsa = PerfectHashJitMaxIsaAvx2;
        }
    }

    if (CompileIndex32x4) {
        BOOLEAN UseAvx2;
        RAW_DOG_PATCH_ENTRY *EntriesForX4 = Entries;
        ULONG EntryCountForX4 = EntryCount;
#if defined(PH_RAWDOG_X64)
        RAW_DOG_PATCH_ENTRY ImmediateEntries[8];
        ULONG ImmediateEntryCount = 0;
#endif

        if (!AllowAvx || !HostHasAvx) {
            return PH_E_NOT_IMPLEMENTED;
        }

        // The Mulshrolate4RX x4 kernel uses AVX at every supported ISA cap.
        if (Table->HashFunctionId != PerfectHashHashMulshrolate4RXFunctionId &&
            (RequestedIsa == PerfectHashJitMaxIsaAvx2 ||
             RequestedIsa == PerfectHashJitMaxIsaAvx512) &&
            !HostHasAvx2) {
            return PH_E_NOT_IMPLEMENTED;
        }

        UseAvx2 = (AllowAvx2 && HostHasAvx2 &&
                   RequestedIsa != PerfectHashJitMaxIsaAvx);

        if (Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
            UseAvx2 = FALSE;
            SourceCode = RawDogMulshrolate4RXIndex32x4[UseAssigned16].Code;
            CodeSize = RawDogMulshrolate4RXIndex32x4[UseAssigned16].Size;
        } else if (UseAssigned16) {
            if (Table->HashFunctionId ==
                PerfectHashHashMultiplyShiftRXFunctionId) {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x4Avx2_x64 :
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(PerfectHashJitRawDogMultiplyShiftRX16Index32x4Avx2_x64) :
                    sizeof(PerfectHashJitRawDogMultiplyShiftRX16Index32x4_x64);
            } else if (Table->HashFunctionId ==
                       PerfectHashHashMulshrolate1RXFunctionId) {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMulshrolate1RX16Index32x4Avx2_x64 :
                    PerfectHashJitRawDogMulshrolate1RX16Index32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(PerfectHashJitRawDogMulshrolate1RX16Index32x4Avx2_x64) :
                    sizeof(PerfectHashJitRawDogMulshrolate1RX16Index32x4_x64);
            } else {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMultiplyShiftR16Index32x4Avx2_x64 :
                    PerfectHashJitRawDogMultiplyShiftR16Index32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(PerfectHashJitRawDogMultiplyShiftR16Index32x4Avx2_x64) :
                    sizeof(PerfectHashJitRawDogMultiplyShiftR16Index32x4_x64);
            }
        } else {
            if (Table->HashFunctionId ==
                PerfectHashHashMultiplyShiftRXFunctionId) {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x4Avx2_x64 :
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(PerfectHashJitRawDogMultiplyShiftRXIndex32x4Avx2_x64) :
                    sizeof(PerfectHashJitRawDogMultiplyShiftRXIndex32x4_x64);
            } else if (Table->HashFunctionId ==
                       PerfectHashHashMulshrolate1RXFunctionId) {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMulshrolate1RXIndex32x4Avx2_x64 :
                    PerfectHashJitRawDogMulshrolate1RXIndex32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(PerfectHashJitRawDogMulshrolate1RXIndex32x4Avx2_x64) :
                    sizeof(PerfectHashJitRawDogMulshrolate1RXIndex32x4_x64);
            } else {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMultiplyShiftRIndex32x4Avx2_x64 :
                    PerfectHashJitRawDogMultiplyShiftRIndex32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(PerfectHashJitRawDogMultiplyShiftRIndex32x4Avx2_x64) :
                    sizeof(PerfectHashJitRawDogMultiplyShiftRIndex32x4_x64);
            }
        }

#if defined(PH_RAWDOG_X64)
        if (Table->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId &&
            UseAvx2) {
            ImmediateEntryCount = 0;
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_ASSIGNED,
                Assigned,
                "Assigned",
                sizeof(ULONGLONG)
            };
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_SEED1,
                (ULONGLONG)TableInfo->Seed1,
                "Seed1Imm",
                sizeof(ULONG)
            };
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_SEED2,
                (ULONGLONG)TableInfo->Seed2,
                "Seed2Imm",
                sizeof(ULONG)
            };
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_SEED3_BYTE1,
                (ULONGLONG)Seed3Bytes.Byte1,
                "Seed3Byte1Imm",
                sizeof(ULONG)
            };
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_SEED3_BYTE2,
                (ULONGLONG)Seed3Bytes.Byte2,
                "Seed3Byte2Imm",
                sizeof(ULONG)
            };
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_HASH_MASK,
                (ULONGLONG)Table->HashMask,
                "HashMaskImm",
                sizeof(ULONG)
            };
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_INDEX_MASK,
                (ULONGLONG)Table->IndexMask,
                "IndexMaskImm",
                sizeof(ULONG)
            };

            EntriesForX4 = ImmediateEntries;
            EntryCountForX4 = ImmediateEntryCount;
        }
#endif

        Result = CreateRawDogCode(SourceCode,
                                  CodeSize,
                                  EntriesForX4,
                                  EntryCountForX4,
                                  Seed3Bytes.Byte1,
                                  GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                  &Code);
        if (FAILED(Result)) {
            return Result;
        }

        Jit->Index32x4Function = Code;
        Jit->Flags.Index32x4Compiled = TRUE;
        Jit->Flags.Index32x4Vector = TRUE;
        if (MaxIsa == PerfectHashJitMaxIsaAuto) {
            MaxIsa = UseAvx2 ? PerfectHashJitMaxIsaAvx2 :
                               PerfectHashJitMaxIsaAvx;
        }
    }

    if (ARGUMENT_PRESENT(UsedIsa)) {
        *UsedIsa = MaxIsa;
    }

    return S_OK;
#endif
#else
#if defined(PH_RAWDOG_ARM64)
    PTABLE_INFO_ON_DISK TableInfo;
    ULONG_BYTES Seed3Bytes;
    ULONGLONG Assigned;
    RAW_DOG_PATCH_ENTRY Entries[10];
    ULONG EntryCount = 0;
    BOOLEAN UseAssigned16;
    BOOLEAN UseNeonX8 = FALSE;
    PBYTE SourceCode = NULL;
    SIZE_T CodeSize = 0;
    PBYTE Code;
    HRESULT Result;

    if (!CompileIndex32x4 && !CompileIndex32x8 && !CompileIndex32x16) {
        if (ARGUMENT_PRESENT(UsedIsa)) {
            *UsedIsa = PerfectHashJitMaxIsaAuto;
        }
        return S_OK;
    }

#if defined(PH_HAS_ARM64_NEON)
    UseNeonX8 = (CompileIndex32x8 &&
                 Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId &&
                 (CompileFlags->JitMaxIsa == PerfectHashJitMaxIsaAuto ||
                  CompileFlags->JitMaxIsa == PerfectHashJitMaxIsaNeon ||
                  CompileFlags->JitMaxIsa == PerfectHashJitMaxIsaSve ||
                  CompileFlags->JitMaxIsa == PerfectHashJitMaxIsaSve2) &&
                 GraphHasNeon());
#endif
    if (CompileFlags->JitVectorIndex32x4 ||
        (CompileFlags->JitVectorIndex32x8 && !UseNeonX8)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (!IsGoodPerfectHashHashFunctionId(Table->HashFunctionId) ||
        Table->MaskFunctionId != PerfectHashAndMaskFunctionId) {
        return PH_E_NOT_IMPLEMENTED;
    }

    UseAssigned16 = (Table->State.UsingAssigned16 != FALSE);
    if (UseAssigned16) {
        if (!ARGUMENT_PRESENT(Table->Assigned16)) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
    } else if (!ARGUMENT_PRESENT(Table->TableData)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    TableInfo = Table->TableInfoOnDisk;
    if (!ARGUMENT_PRESENT(TableInfo)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    Seed3Bytes.AsULong = TableInfo->Seed3;
    if (UseAssigned16) {
        Result = EnsureRawDogAssigned16Padding(Table, Jit, &Assigned);
        if (FAILED(Result)) {
            return Result;
        }
    } else {
        Assigned = (ULONGLONG)(ULONG_PTR)(PVOID)Table->TableData;
    }

    Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
        RAWDOG_SENTINEL_ASSIGNED,
        Assigned,
        "Assigned"
    };
    Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
        RAWDOG_SENTINEL_SEED1,
        (ULONGLONG)TableInfo->Seed1,
        "Seed1"
    };
    Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
        RAWDOG_SENTINEL_SEED2,
        (ULONGLONG)TableInfo->Seed2,
        "Seed2"
    };

    if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_HASH_MASK,
            (ULONGLONG)Table->HashMask,
            "HashMask"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else if (Table->HashFunctionId ==
               PerfectHashHashMulshrolate1RXFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else if (Table->HashFunctionId ==
               PerfectHashHashMulshrolate2RXFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE3,
            (ULONGLONG)Seed3Bytes.Byte3,
            "Seed3Byte3"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else if (Table->HashFunctionId == PerfectHashHashMulshrolate3RXFunctionId ||
               Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE3,
            (ULONGLONG)Seed3Bytes.Byte3,
            "Seed3Byte3"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED4,
            (ULONGLONG)TableInfo->Seed4,
            "Seed4"
        };
        if (Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED5,
                (ULONGLONG)TableInfo->Seed5,
                "Seed5"
            };
        }
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    }

    if (CompileIndex32x4) {
        if (Table->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftR16Index32x4_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftR16Index32x4_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRIndex32x4_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRIndex32x4_arm64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMultiplyShiftRXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x4_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x4_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x4_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x4_arm64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate4RXFunctionId) {
            SourceCode = RawDogMulshrolate4RXIndex32x4[UseAssigned16].Code;
            CodeSize = RawDogMulshrolate4RXIndex32x4[UseAssigned16].Size;
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate3RXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate3RX16Index32x4_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate3RX16Index32x4_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate3RXIndex32x4_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate3RXIndex32x4_arm64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate2RXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate2RX16Index32x4_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate2RX16Index32x4_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate2RXIndex32x4_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate2RXIndex32x4_arm64
                );
            }
        } else if (UseAssigned16) {
            SourceCode = (PBYTE)
                PerfectHashJitRawDogMulshrolate1RX16Index32x4_arm64;
            CodeSize = sizeof(
                PerfectHashJitRawDogMulshrolate1RX16Index32x4_arm64
            );
        } else {
            SourceCode = (PBYTE)
                PerfectHashJitRawDogMulshrolate1RXIndex32x4_arm64;
            CodeSize = sizeof(
                PerfectHashJitRawDogMulshrolate1RXIndex32x4_arm64
            );
        }

        Result = CreateRawDogCode(SourceCode,
                                  CodeSize,
                                  Entries,
                                  EntryCount,
                                  Seed3Bytes.Byte1,
                                  GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                  &Code);
        if (FAILED(Result)) {
            return Result;
        }

        Jit->Index32x4Function = Code;
#if defined(PH_WINDOWS)
        Result = RegisterRawDogBatchUnwind(Code, CodeSize, 64,
                                           &Jit->RawDogBatchUnwind[0]);
        if (FAILED(Result)) {
            return Result;
        }
#endif
        Jit->Flags.Index32x4Compiled = TRUE;
    }

    if (CompileIndex32x16) {
        if (Table->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftR16Index32x16_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftR16Index32x16_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRIndex32x16_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRIndex32x16_arm64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMultiplyShiftRXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x16_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x16_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x16_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x16_arm64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate4RXFunctionId) {
            SourceCode = RawDogMulshrolate4RXIndex32x16[UseAssigned16].Code;
            CodeSize = RawDogMulshrolate4RXIndex32x16[UseAssigned16].Size;
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate3RXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate3RX16Index32x16_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate3RX16Index32x16_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate3RXIndex32x16_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate3RXIndex32x16_arm64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate2RXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate2RX16Index32x16_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate2RX16Index32x16_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate2RXIndex32x16_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate2RXIndex32x16_arm64
                );
            }
        } else if (UseAssigned16) {
            SourceCode = (PBYTE)
                PerfectHashJitRawDogMulshrolate1RX16Index32x16_arm64;
            CodeSize = sizeof(
                PerfectHashJitRawDogMulshrolate1RX16Index32x16_arm64
            );
        } else {
            SourceCode = (PBYTE)
                PerfectHashJitRawDogMulshrolate1RXIndex32x16_arm64;
            CodeSize = sizeof(
                PerfectHashJitRawDogMulshrolate1RXIndex32x16_arm64
            );
        }

        Result = CreateRawDogCode(SourceCode,
                                  CodeSize,
                                  Entries,
                                  EntryCount,
                                  Seed3Bytes.Byte1,
                                  GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                  &Code);
        if (FAILED(Result)) {
            return Result;
        }

        Jit->Index32x16Function = Code;
#if defined(PH_WINDOWS)
        Result = RegisterRawDogBatchUnwind(Code, CodeSize, 80,
                                           &Jit->RawDogBatchUnwind[2]);
        if (FAILED(Result)) {
            return Result;
        }
#endif
        Jit->Flags.Index32x16Compiled = TRUE;
    }

    if (CompileIndex32x8) {
        ULONG NeonWords[max(sizeof(PerfectHashJitRawDogMulshrolate4RXIndex32x8Neon_arm64),
                            sizeof(PerfectHashJitRawDogMulshrolate4RX16Index32x8Neon_arm64))
                        / sizeof(ULONG)];
        if (Table->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftR16Index32x8_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftR16Index32x8_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRIndex32x8_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRIndex32x8_arm64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMultiplyShiftRXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x8_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x8_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x8_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x8_arm64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate4RXFunctionId) {
            if (UseNeonX8) {
                const RAW_DOG_BLOB *Neon =
                    &RawDogMulshrolate4RXIndex32x8Neon[UseAssigned16];

                Result = SpecializeRawDogNeonX8Shifts(NeonWords,
                                                      Neon,
                                                      Seed3Bytes);
                if (FAILED(Result)) {
                    return Result;
                }
                SourceCode = (PBYTE)NeonWords;
                CodeSize = Neon->Size;
            } else {
                SourceCode = RawDogMulshrolate4RXIndex32x8[UseAssigned16].Code;
                CodeSize = RawDogMulshrolate4RXIndex32x8[UseAssigned16].Size;
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate3RXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate3RX16Index32x8_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate3RX16Index32x8_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate3RXIndex32x8_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate3RXIndex32x8_arm64
                );
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate2RXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate2RX16Index32x8_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate2RX16Index32x8_arm64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate2RXIndex32x8_arm64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate2RXIndex32x8_arm64
                );
            }
        } else if (UseAssigned16) {
            SourceCode = (PBYTE)
                PerfectHashJitRawDogMulshrolate1RX16Index32x8_arm64;
            CodeSize = sizeof(
                PerfectHashJitRawDogMulshrolate1RX16Index32x8_arm64
            );
        } else {
            SourceCode = (PBYTE)
                PerfectHashJitRawDogMulshrolate1RXIndex32x8_arm64;
            CodeSize = sizeof(
                PerfectHashJitRawDogMulshrolate1RXIndex32x8_arm64
            );
        }

        Result = CreateRawDogCode(SourceCode,
                                  CodeSize,
                                  Entries,
                                  EntryCount,
                                  Seed3Bytes.Byte1,
                                  GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                  &Code);
        if (FAILED(Result)) {
            return Result;
        }

        Jit->Index32x8Function = Code;
#if defined(PH_WINDOWS)
        //
        // The NEON x8 kernel is a leaf that leaves SP, LR and nonvolatile
        // registers untouched.  Only the scalar x8 kernel needs unwind data.
        //

        if (!UseNeonX8) {
            Result = RegisterRawDogBatchUnwind(Code,
                                               CodeSize,
                                               48,
                                               &Jit->RawDogBatchUnwind[1]);
            if (FAILED(Result)) {
                return Result;
            }
        }
#endif
        Jit->Flags.Index32x8Compiled = TRUE;
        Jit->Flags.Index32x8Vector = UseNeonX8;
    }

    if (ARGUMENT_PRESENT(UsedIsa)) {
        *UsedIsa =
            UseNeonX8 ? PerfectHashJitMaxIsaNeon : PerfectHashJitMaxIsaAuto;
    }

    return S_OK;
#else

    PRTL Rtl;
    PTABLE_INFO_ON_DISK TableInfo;
    ULONG_BYTES Seed3Bytes;
    ULONGLONG Assigned;
    RAW_DOG_PATCH_ENTRY Entries[10];
    ULONG EntryCount = 0;
    BOOLEAN UseAssigned16;
    BOOLEAN HostHasAvx;
    BOOLEAN HostHasAvx2;
    BOOLEAN HostHasAvx512;
    BOOLEAN AllowAvx;
    BOOLEAN AllowAvx2;
    BOOLEAN AllowAvx512;
    ULONG VectorVersion;
    PERFECT_HASH_JIT_MAX_ISA_ID RequestedIsa;
    PERFECT_HASH_JIT_MAX_ISA_ID MaxIsa = PerfectHashJitMaxIsaAuto;
    PBYTE SourceCode = NULL;
    SIZE_T CodeSize = 0;
    PBYTE Code;
    HRESULT Result;

    if (!CompileIndex32x4 && !CompileIndex32x8 && !CompileIndex32x16) {
        if (ARGUMENT_PRESENT(UsedIsa)) {
            *UsedIsa = MaxIsa;
        }
        return S_OK;
    }

    if (!IsGoodPerfectHashHashFunctionId(Table->HashFunctionId) ||
        Table->MaskFunctionId != PerfectHashAndMaskFunctionId) {
        return PH_E_NOT_IMPLEMENTED;
    }

    // x64 has x8 and x16 kernels for Mulshrolate3RX, but no x4 kernel.
    if (CompileIndex32x4 &&
        Table->HashFunctionId == PerfectHashHashMulshrolate3RXFunctionId) {
        if (!CompileIndex32x8 && !CompileIndex32x16) {
            return PH_E_NOT_IMPLEMENTED;
        }
        CompileIndex32x4 = FALSE;
    }

    UseAssigned16 = (Table->State.UsingAssigned16 != FALSE);
    if (UseAssigned16) {
        if (!ARGUMENT_PRESENT(Table->Assigned16)) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
    } else if (!ARGUMENT_PRESENT(Table->TableData)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    TableInfo = Table->TableInfoOnDisk;
    if (!ARGUMENT_PRESENT(TableInfo)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    Seed3Bytes.AsULong = TableInfo->Seed3;
    if (UseAssigned16) {
        Result = EnsureRawDogAssigned16Padding(Table, Jit, &Assigned);
        if (FAILED(Result)) {
            return Result;
        }
    } else {
        Assigned = (ULONGLONG)(ULONG_PTR)(PVOID)Table->TableData;
    }

    Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
        RAWDOG_SENTINEL_ASSIGNED,
        Assigned,
        "Assigned"
    };
    Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
        RAWDOG_SENTINEL_SEED1,
        (ULONGLONG)TableInfo->Seed1,
        "Seed1"
    };
    Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
        RAWDOG_SENTINEL_SEED2,
        (ULONGLONG)TableInfo->Seed2,
        "Seed2"
    };
    if (Table->HashFunctionId == PerfectHashHashMultiplyShiftRFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_HASH_MASK,
            (ULONGLONG)Table->HashMask,
            "HashMask"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else if (Table->HashFunctionId ==
               PerfectHashHashMulshrolate1RXFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else if (Table->HashFunctionId ==
               PerfectHashHashMulshrolate2RXFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE3,
            (ULONGLONG)Seed3Bytes.Byte3,
            "Seed3Byte3"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else if (Table->HashFunctionId == PerfectHashHashMulshrolate3RXFunctionId ||
               Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE2,
            (ULONGLONG)Seed3Bytes.Byte2,
            "Seed3Byte2"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE3,
            (ULONGLONG)Seed3Bytes.Byte3,
            "Seed3Byte3"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED4,
            (ULONGLONG)TableInfo->Seed4,
            "Seed4"
        };
        if (Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
            Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_SEED5,
                (ULONGLONG)TableInfo->Seed5,
                "Seed5"
            };
        }
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    } else {
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_SEED3_BYTE1,
            (ULONGLONG)Seed3Bytes.Byte1,
            "Seed3Byte1"
        };
        Entries[EntryCount++] = (RAW_DOG_PATCH_ENTRY){
            RAWDOG_SENTINEL_INDEX_MASK,
            (ULONGLONG)Table->IndexMask,
            "IndexMask"
        };
    }

    Rtl = Table->Rtl;
    HostHasAvx = RawDogHostHasAvx(Rtl);
    HostHasAvx2 = (HostHasAvx && Rtl->CpuFeatures.AVX2 != FALSE);
    HostHasAvx512 = RawDogHostSupportsAvx512Kernel(Rtl, Table->HashFunctionId);

    RequestedIsa = (PERFECT_HASH_JIT_MAX_ISA_ID)CompileFlags->JitMaxIsa;
    AllowAvx512 = (RequestedIsa == PerfectHashJitMaxIsaAuto ||
                   RequestedIsa == PerfectHashJitMaxIsaAvx512);
    AllowAvx = (RequestedIsa == PerfectHashJitMaxIsaAuto ||
                RequestedIsa == PerfectHashJitMaxIsaAvx ||
                RequestedIsa == PerfectHashJitMaxIsaAvx2 ||
                RequestedIsa == PerfectHashJitMaxIsaAvx512);
    AllowAvx2 = (RequestedIsa == PerfectHashJitMaxIsaAuto ||
                 RequestedIsa == PerfectHashJitMaxIsaAvx2 ||
                 RequestedIsa == PerfectHashJitMaxIsaAvx512);

    VectorVersion = GetRawDogVectorVersion();
#if defined(PH_RAWDOG_X64)
    RawDogTraceCpuFeatures(Rtl,
                           RequestedIsa,
                           VectorVersion,
                           HostHasAvx2,
                           HostHasAvx512,
                           AllowAvx2,
                           AllowAvx512);
#endif

    if (CompileIndex32x16) {
        if (Table->HashFunctionId != PerfectHashHashMulshrolate4RXFunctionId &&
            (!AllowAvx2 || !HostHasAvx2)) {
            return PH_E_NOT_IMPLEMENTED;
        }

        if (Table->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId) {
            if (UseAssigned16) {
#if defined(PH_LINUX)
                if (VectorVersion >= 2 && AllowAvx512 && HostHasAvx512) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMultiplyShiftR16Index32x16Avx512_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMultiplyShiftR16Index32x16Avx512_x64
                    );
                } else {
#endif
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMultiplyShiftR16Index32x16_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMultiplyShiftR16Index32x16_x64
                    );
#if defined(PH_LINUX)
                }
#endif
            } else {
#if defined(PH_LINUX)
                if (VectorVersion >= 2 && AllowAvx512 && HostHasAvx512) {
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMultiplyShiftRIndex32x16Avx512_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMultiplyShiftRIndex32x16Avx512_x64
                    );
                } else {
#endif
                    SourceCode = (PBYTE)
                        PerfectHashJitRawDogMultiplyShiftRIndex32x16_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMultiplyShiftRIndex32x16_x64
                    );
#if defined(PH_LINUX)
                }
#endif
            }

            Result = CreateRawDogCode(SourceCode,
                                      CodeSize,
                                      Entries,
                                      EntryCount,
                                      Seed3Bytes.Byte1,
                                      GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                      &Code);
            if (FAILED(Result)) {
                return Result;
            }

            Jit->Index32x16Function = Code;
            Jit->Flags.Index32x16Compiled = TRUE;
            Jit->Flags.Index32x16Vector = TRUE;
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate1RXFunctionId) {
            if (!AllowAvx512 || !HostHasAvx512) {
                return PH_E_NOT_IMPLEMENTED;
            }

            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate1RX16Index32x16_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate1RX16Index32x16_x64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate1RXIndex32x16_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate1RXIndex32x16_x64
                );
            }

            Result = CreateRawDogCode(SourceCode,
                                      CodeSize,
                                      Entries,
                                      EntryCount,
                                      Seed3Bytes.Byte1,
                                      GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                      &Code);
            if (FAILED(Result)) {
                return Result;
            }

            Jit->Index32x16Function = Code;
            Jit->Flags.Index32x16Compiled = TRUE;
            Jit->Flags.Index32x16Vector = TRUE;
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate4RXFunctionId) {
            if (!AllowAvx512 || !HostHasAvx512) {
                return PH_E_NOT_IMPLEMENTED;
            }
            SourceCode = RawDogMulshrolate4RXIndex32x16[UseAssigned16].Code;
            CodeSize = RawDogMulshrolate4RXIndex32x16[UseAssigned16].Size;

            Result = CreateRawDogCode(SourceCode,
                                      CodeSize,
                                      Entries,
                                      EntryCount,
                                      Seed3Bytes.Byte1,
                                      GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                      &Code);
            if (FAILED(Result)) {
                return Result;
            }

            Jit->Index32x16Function = Code;
            Jit->Flags.Index32x16Compiled = TRUE;
            Jit->Flags.Index32x16Vector = TRUE;
            MaxIsa = PerfectHashJitMaxIsaAvx512;
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMultiplyShiftRXFunctionId) {
            if (!AllowAvx512 || !HostHasAvx512) {
                return PH_E_NOT_IMPLEMENTED;
            }

            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x16_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x16_x64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x16_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x16_x64
                );
            }

            Result = CreateRawDogCode(SourceCode,
                                      CodeSize,
                                      Entries,
                                      EntryCount,
                                      Seed3Bytes.Byte1,
                                      GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                      &Code);
            if (FAILED(Result)) {
                return Result;
            }

            Jit->Index32x16Function = Code;
            Jit->Flags.Index32x16Compiled = TRUE;
            Jit->Flags.Index32x16Vector = TRUE;
            MaxIsa = PerfectHashJitMaxIsaAvx512;
        } else {
            if (!AllowAvx512 || !HostHasAvx512) {
                return PH_E_NOT_IMPLEMENTED;
            }

            if (Table->HashFunctionId ==
                PerfectHashHashMulshrolate3RXFunctionId) {
                if (UseAssigned16) {
                    if (VectorVersion >= 2) {
                        SourceCode =
                            (PBYTE)
                            PerfectHashJitRawDogMulshrolate3RX16Avx512_v2_x64;
                        CodeSize = sizeof(
                            PerfectHashJitRawDogMulshrolate3RX16Avx512_v2_x64
                        );
                    } else {
                        SourceCode =
                            (PBYTE)
                            PerfectHashJitRawDogMulshrolate3RX16Avx512_v1_x64;
                        CodeSize = sizeof(
                            PerfectHashJitRawDogMulshrolate3RX16Avx512_v1_x64
                        );
                    }
                } else {
                    if (VectorVersion >= 2) {
                        SourceCode =
                            (PBYTE)
                            PerfectHashJitRawDogMulshrolate3RXAvx512_v2_x64;
                        CodeSize = sizeof(
                            PerfectHashJitRawDogMulshrolate3RXAvx512_v2_x64
                        );
                    } else {
                        SourceCode =
                            (PBYTE)
                            PerfectHashJitRawDogMulshrolate3RXAvx512_v1_x64;
                        CodeSize = sizeof(
                            PerfectHashJitRawDogMulshrolate3RXAvx512_v1_x64
                        );
                    }
                }
            } else if (UseAssigned16) {
                if (VectorVersion >= 2) {
                    SourceCode =
                        (PBYTE)PerfectHashJitRawDogMulshrolate2RX16Avx512_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Avx512_v2_x64
                    );
                } else {
                    SourceCode =
                        (PBYTE)PerfectHashJitRawDogMulshrolate2RX16Avx512_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Avx512_v1_x64
                    );
                }
            } else {
                if (VectorVersion >= 2) {
                    SourceCode =
                        (PBYTE)PerfectHashJitRawDogMulshrolate2RXAvx512_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXAvx512_v2_x64
                    );
                } else {
                    SourceCode =
                        (PBYTE)PerfectHashJitRawDogMulshrolate2RXAvx512_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXAvx512_v1_x64
                    );
                }
            }

            Result = CreateRawDogCode(SourceCode,
                                      CodeSize,
                                      Entries,
                                      EntryCount,
                                      Seed3Bytes.Byte1,
                                      GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                      &Code);
            if (FAILED(Result)) {
                return Result;
            }

            Jit->Index32x16Function = Code;
            Jit->Flags.Index32x16Compiled = TRUE;
            Jit->Flags.Index32x16Vector = TRUE;
            MaxIsa = PerfectHashJitMaxIsaAvx512;
        }
    }

    if (CompileIndex32x8) {
        if (Table->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftR16Index32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftR16Index32x8_x64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRIndex32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRIndex32x8_x64
                );
            }

            Result = CreateRawDogCode(SourceCode,
                                      CodeSize,
                                      Entries,
                                      EntryCount,
                                      Seed3Bytes.Byte1,
                                      GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                      &Code);
            if (FAILED(Result)) {
                return Result;
            }

            Jit->Index32x8Function = Code;
            Jit->Flags.Index32x8Compiled = TRUE;
            Jit->Flags.Index32x8Vector = TRUE;
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate1RXFunctionId) {
            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate1RX16Index32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate1RX16Index32x8_x64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMulshrolate1RXIndex32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMulshrolate1RXIndex32x8_x64
                );
            }

            Result = CreateRawDogCode(SourceCode,
                                      CodeSize,
                                      Entries,
                                      EntryCount,
                                      Seed3Bytes.Byte1,
                                      GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                      &Code);
            if (FAILED(Result)) {
                return Result;
            }

            Jit->Index32x8Function = Code;
            Jit->Flags.Index32x8Compiled = TRUE;
            Jit->Flags.Index32x8Vector = TRUE;
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMulshrolate4RXFunctionId) {
            if (!AllowAvx2 || !HostHasAvx2) {
                return PH_E_NOT_IMPLEMENTED;
            }
            SourceCode = RawDogMulshrolate4RXIndex32x8[UseAssigned16].Code;
            CodeSize = RawDogMulshrolate4RXIndex32x8[UseAssigned16].Size;

            Result = CreateRawDogCode(SourceCode,
                                      CodeSize,
                                      Entries,
                                      EntryCount,
                                      Seed3Bytes.Byte1,
                                      GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                      &Code);
            if (FAILED(Result)) {
                return Result;
            }

            Jit->Index32x8Function = Code;
            Jit->Flags.Index32x8Compiled = TRUE;
            Jit->Flags.Index32x8Vector = TRUE;
            if (MaxIsa == PerfectHashJitMaxIsaAuto) {
                MaxIsa = PerfectHashJitMaxIsaAvx2;
            }
        } else if (Table->HashFunctionId ==
                   PerfectHashHashMultiplyShiftRXFunctionId) {
            if (!AllowAvx2 || !HostHasAvx2) {
                return PH_E_NOT_IMPLEMENTED;
            }

            if (UseAssigned16) {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x8_x64
                );
            } else {
                SourceCode = (PBYTE)
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x8_x64;
                CodeSize = sizeof(
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x8_x64
                );
            }

            Result = CreateRawDogCode(SourceCode,
                                      CodeSize,
                                      Entries,
                                      EntryCount,
                                      Seed3Bytes.Byte1,
                                      GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                      &Code);
            if (FAILED(Result)) {
                return Result;
            }

            Jit->Index32x8Function = Code;
            Jit->Flags.Index32x8Compiled = TRUE;
            Jit->Flags.Index32x8Vector = TRUE;
            if (MaxIsa == PerfectHashJitMaxIsaAuto) {
                MaxIsa = PerfectHashJitMaxIsaAvx2;
            }
        } else {
            if (!AllowAvx2 || !HostHasAvx2) {
                return PH_E_NOT_IMPLEMENTED;
            }

            if (Table->HashFunctionId ==
                PerfectHashHashMulshrolate3RXFunctionId) {
                if (UseAssigned16) {
                    if (VectorVersion == 3) {
                        SourceCode =
                            (PBYTE)
                            PerfectHashJitRawDogMulshrolate3RX16Avx2_v3_x64;
                        CodeSize = sizeof(
                            PerfectHashJitRawDogMulshrolate3RX16Avx2_v3_x64
                        );
                    } else if (VectorVersion == 2) {
                        SourceCode =
                            (PBYTE)
                            PerfectHashJitRawDogMulshrolate3RX16Avx2_v2_x64;
                        CodeSize = sizeof(
                            PerfectHashJitRawDogMulshrolate3RX16Avx2_v2_x64
                        );
                    } else {
                        SourceCode =
                            (PBYTE)
                            PerfectHashJitRawDogMulshrolate3RX16Avx2_v1_x64;
                        CodeSize = sizeof(
                            PerfectHashJitRawDogMulshrolate3RX16Avx2_v1_x64
                        );
                    }
                } else {
                    if (VectorVersion == 3) {
                        SourceCode =
                            (PBYTE)
                            PerfectHashJitRawDogMulshrolate3RXAvx2_v3_x64;
                        CodeSize = sizeof(
                            PerfectHashJitRawDogMulshrolate3RXAvx2_v3_x64
                        );
                    } else if (VectorVersion == 2) {
                        SourceCode =
                            (PBYTE)
                            PerfectHashJitRawDogMulshrolate3RXAvx2_v2_x64;
                        CodeSize = sizeof(
                            PerfectHashJitRawDogMulshrolate3RXAvx2_v2_x64
                        );
                    } else {
                        SourceCode =
                            (PBYTE)
                            PerfectHashJitRawDogMulshrolate3RXAvx2_v1_x64;
                        CodeSize = sizeof(
                            PerfectHashJitRawDogMulshrolate3RXAvx2_v1_x64
                        );
                    }
                }
            } else if (UseAssigned16) {
                if (VectorVersion == 3) {
                    SourceCode =
                        (PBYTE)PerfectHashJitRawDogMulshrolate2RX16Avx2_v3_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Avx2_v3_x64
                    );
                } else if (VectorVersion == 2) {
                    SourceCode =
                        (PBYTE)PerfectHashJitRawDogMulshrolate2RX16Avx2_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Avx2_v2_x64
                    );
                } else {
                    SourceCode =
                        (PBYTE)PerfectHashJitRawDogMulshrolate2RX16Avx2_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Avx2_v1_x64
                    );
                }
            } else {
                if (VectorVersion == 3) {
                    SourceCode =
                        (PBYTE)PerfectHashJitRawDogMulshrolate2RXAvx2_v3_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXAvx2_v3_x64
                    );
                } else if (VectorVersion == 2) {
                    SourceCode =
                        (PBYTE)PerfectHashJitRawDogMulshrolate2RXAvx2_v2_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXAvx2_v2_x64
                    );
                } else {
                    SourceCode =
                        (PBYTE)PerfectHashJitRawDogMulshrolate2RXAvx2_v1_x64;
                    CodeSize = sizeof(
                        PerfectHashJitRawDogMulshrolate2RXAvx2_v1_x64
                    );
                }
            }

            Result = CreateRawDogCode(SourceCode,
                                      CodeSize,
                                      Entries,
                                      EntryCount,
                                      Seed3Bytes.Byte1,
                                      GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                      &Code);
            if (FAILED(Result)) {
                return Result;
            }

            Jit->Index32x8Function = Code;
            Jit->Flags.Index32x8Compiled = TRUE;
            Jit->Flags.Index32x8Vector = TRUE;
            if (MaxIsa == PerfectHashJitMaxIsaAuto) {
                MaxIsa = PerfectHashJitMaxIsaAvx2;
            }
        }
    }

    if (CompileIndex32x4) {
        BOOLEAN UseAvx2;
        RAW_DOG_PATCH_ENTRY *EntriesForX4 = Entries;
        ULONG EntryCountForX4 = EntryCount;
#if defined(PH_RAWDOG_X64)
        RAW_DOG_PATCH_ENTRY ImmediateEntries[8];
        ULONG ImmediateEntryCount = 0;
#endif

        if (!AllowAvx || !HostHasAvx) {
            return PH_E_NOT_IMPLEMENTED;
        }

        // The Mulshrolate4RX x4 kernel uses AVX at every supported ISA cap.
        if (Table->HashFunctionId != PerfectHashHashMulshrolate4RXFunctionId &&
            (RequestedIsa == PerfectHashJitMaxIsaAvx2 ||
             RequestedIsa == PerfectHashJitMaxIsaAvx512) &&
            !HostHasAvx2) {
            return PH_E_NOT_IMPLEMENTED;
        }

        UseAvx2 = (AllowAvx2 && HostHasAvx2 &&
                   RequestedIsa != PerfectHashJitMaxIsaAvx);

        if (Table->HashFunctionId == PerfectHashHashMulshrolate4RXFunctionId) {
            UseAvx2 = FALSE;
            SourceCode = RawDogMulshrolate4RXIndex32x4[UseAssigned16].Code;
            CodeSize = RawDogMulshrolate4RXIndex32x4[UseAssigned16].Size;
        } else if (UseAssigned16) {
            if (Table->HashFunctionId ==
                PerfectHashHashMultiplyShiftRXFunctionId) {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x4Avx2_x64 :
                    PerfectHashJitRawDogMultiplyShiftRX16Index32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(
                        PerfectHashJitRawDogMultiplyShiftRX16Index32x4Avx2_x64
                    ) :
                    sizeof(
                        PerfectHashJitRawDogMultiplyShiftRX16Index32x4_x64
                    );
            } else if (Table->HashFunctionId ==
                       PerfectHashHashMulshrolate1RXFunctionId) {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMulshrolate1RX16Index32x4Avx2_x64 :
                    PerfectHashJitRawDogMulshrolate1RX16Index32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(
                        PerfectHashJitRawDogMulshrolate1RX16Index32x4Avx2_x64
                    ) :
                    sizeof(
                        PerfectHashJitRawDogMulshrolate1RX16Index32x4_x64
                    );
            } else if (Table->HashFunctionId ==
                       PerfectHashHashMulshrolate2RXFunctionId) {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMulshrolate2RX16Index32x4Avx2_x64 :
                    PerfectHashJitRawDogMulshrolate2RX16Index32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Index32x4Avx2_x64
                    ) :
                    sizeof(
                        PerfectHashJitRawDogMulshrolate2RX16Index32x4_x64
                    );
            } else {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMultiplyShiftR16Index32x4Avx2_x64 :
                    PerfectHashJitRawDogMultiplyShiftR16Index32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(
                        PerfectHashJitRawDogMultiplyShiftR16Index32x4Avx2_x64
                    ) :
                    sizeof(
                        PerfectHashJitRawDogMultiplyShiftR16Index32x4_x64
                    );
            }
        } else {
            if (Table->HashFunctionId ==
                PerfectHashHashMultiplyShiftRXFunctionId) {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x4Avx2_x64 :
                    PerfectHashJitRawDogMultiplyShiftRXIndex32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(
                        PerfectHashJitRawDogMultiplyShiftRXIndex32x4Avx2_x64
                    ) :
                    sizeof(
                        PerfectHashJitRawDogMultiplyShiftRXIndex32x4_x64
                    );
            } else if (Table->HashFunctionId ==
                       PerfectHashHashMulshrolate1RXFunctionId) {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMulshrolate1RXIndex32x4Avx2_x64 :
                    PerfectHashJitRawDogMulshrolate1RXIndex32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(
                        PerfectHashJitRawDogMulshrolate1RXIndex32x4Avx2_x64
                    ) :
                    sizeof(
                        PerfectHashJitRawDogMulshrolate1RXIndex32x4_x64
                    );
            } else if (Table->HashFunctionId ==
                       PerfectHashHashMulshrolate2RXFunctionId) {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMulshrolate2RXIndex32x4Avx2_x64 :
                    PerfectHashJitRawDogMulshrolate2RXIndex32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(
                        PerfectHashJitRawDogMulshrolate2RXIndex32x4Avx2_x64
                    ) :
                    sizeof(
                        PerfectHashJitRawDogMulshrolate2RXIndex32x4_x64
                    );
            } else {
                SourceCode = (PBYTE)(
                    UseAvx2 ?
                    PerfectHashJitRawDogMultiplyShiftRIndex32x4Avx2_x64 :
                    PerfectHashJitRawDogMultiplyShiftRIndex32x4_x64
                );
                CodeSize = UseAvx2 ?
                    sizeof(
                        PerfectHashJitRawDogMultiplyShiftRIndex32x4Avx2_x64
                    ) :
                    sizeof(
                        PerfectHashJitRawDogMultiplyShiftRIndex32x4_x64
                    );
            }
        }

#if defined(PH_RAWDOG_X64)
        if (Table->HashFunctionId ==
            PerfectHashHashMultiplyShiftRFunctionId &&
            UseAvx2) {
            ImmediateEntryCount = 0;
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_ASSIGNED,
                Assigned,
                "Assigned",
                sizeof(ULONGLONG)
            };
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_SEED1,
                (ULONGLONG)TableInfo->Seed1,
                "Seed1Imm",
                sizeof(ULONG)
            };
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_SEED2,
                (ULONGLONG)TableInfo->Seed2,
                "Seed2Imm",
                sizeof(ULONG)
            };
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_HASH_MASK,
                (ULONGLONG)Table->HashMask,
                "HashMaskImm",
                sizeof(ULONG)
            };
            ImmediateEntries[ImmediateEntryCount++] = (RAW_DOG_PATCH_ENTRY){
                RAWDOG_SENTINEL_IMM32_INDEX_MASK,
                (ULONGLONG)Table->IndexMask,
                "IndexMaskImm",
                sizeof(ULONG)
            };

            EntriesForX4 = ImmediateEntries;
            EntryCountForX4 = ImmediateEntryCount;
        }
#endif

        Result = CreateRawDogCode(SourceCode,
                                  CodeSize,
                                  EntriesForX4,
                                  EntryCountForX4,
                                  Seed3Bytes.Byte1,
                                  GetRawDogSeed3Byte2ForImm8Patch(Table->HashFunctionId, Seed3Bytes.Byte1, Seed3Bytes.Byte2),
                                  &Code);
        if (FAILED(Result)) {
            return Result;
        }

        Jit->Index32x4Function = Code;
        Jit->Flags.Index32x4Compiled = TRUE;
        Jit->Flags.Index32x4Vector = TRUE;
        if (MaxIsa == PerfectHashJitMaxIsaAuto) {
            MaxIsa = UseAvx2 ? PerfectHashJitMaxIsaAvx2 :
                               PerfectHashJitMaxIsaAvx;
        }
    }

    if (ARGUMENT_PRESENT(UsedIsa)) {
        *UsedIsa = MaxIsa;
    }

    return S_OK;
#endif
#endif
}
#endif // PH_HAS_RAWDOG_JIT_BLOBS

static
HRESULT
RawDogTableQueryInterfaceJit(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ REFIID InterfaceId,
    _Out_ PVOID *Interface
    )
{
    BOOLEAN Match;
    PPERFECT_HASH_TABLE_JIT Jit;
    PPERFECT_HASH_TABLE_HASH_JIT HashJit;

    if (!ARGUMENT_PRESENT(Interface)) {
        return E_POINTER;
    }

    *Interface = NULL;

    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

#ifdef __cplusplus
    Match = InlineIsEqualGUID(InterfaceId,
                              IID_PERFECT_HASH_TABLE_JIT_INTERFACE);
#else
    Match = InlineIsEqualGUID(InterfaceId,
                              &IID_PERFECT_HASH_TABLE_JIT_INTERFACE);
#endif

    if (Match) {
        Jit = Table->Jit;
        if (!ARGUMENT_PRESENT(Jit) || !Jit->Flags.Valid) {
            return E_NOINTERFACE;
        }

        *Interface = &Table->JitInterface;
        Table->Vtbl->AddRef(Table);
        return S_OK;
    }

    //
    // Hash JIT interface.
    //

#ifdef __cplusplus
    Match = InlineIsEqualGUID(InterfaceId,
                              IID_PERFECT_HASH_TABLE_HASH_JIT_INTERFACE);
#else
    Match = InlineIsEqualGUID(InterfaceId,
                              &IID_PERFECT_HASH_TABLE_HASH_JIT_INTERFACE);
#endif

    if (Match) {
        HashJit = Table->HashJit;
        if (!ARGUMENT_PRESENT(HashJit) || !HashJit->Flags.Valid) {
            return E_NOINTERFACE;
        }

        *Interface = &Table->HashJitInterface;
        Table->Vtbl->AddRef(Table);
        return S_OK;
    }

    HashJit = Table->HashJit;
    if (ARGUMENT_PRESENT(HashJit) &&
        ARGUMENT_PRESENT(HashJit->OriginalQueryInterface)) {
        return HashJit->OriginalQueryInterface(Table, InterfaceId, Interface);
    }

    Jit = Table->Jit;
    if (ARGUMENT_PRESENT(Jit) &&
        ARGUMENT_PRESENT(Jit->OriginalQueryInterface)) {
        return Jit->OriginalQueryInterface(Table, InterfaceId, Interface);
    }

    return E_NOINTERFACE;
}

static
HRESULT
RawDogTableIndexJit(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONG Key,
    _Out_ PULONG Index
    )
{
    PPERFECT_HASH_TABLE_JIT Jit;
    ULONG (*IndexFunction)(_In_ ULONG Key);

    if (!ARGUMENT_PRESENT(Table) || !ARGUMENT_PRESENT(Index)) {
        return E_POINTER;
    }

    Jit = Table->Jit;
    if (!ARGUMENT_PRESENT(Jit) ||
        !Jit->Flags.Valid ||
        !Jit->Flags.Index32Compiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    IndexFunction = (ULONG (*)(_In_ ULONG Key))Jit->Index32Function;
    if (!ARGUMENT_PRESENT(IndexFunction)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    *Index = IndexFunction(Key);
    return S_OK;
}

static
HRESULT
RawDogResolveAssignedBase(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PPERFECT_HASH_TABLE_JIT Jit,
    _Out_ PULONGLONG AssignedBase
    )
{
    if (Table->State.UsingAssigned16 != FALSE) {
        return EnsureRawDogAssigned16Padding(Table, Jit, AssignedBase);
    }

    if (!ARGUMENT_PRESENT(Table->TableData)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    *AssignedBase = (ULONGLONG)(ULONG_PTR)Table->TableData;
    return S_OK;
}

static
HRESULT
CompileChm01VectorFallbackEmitRawDog(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PPERFECT_HASH_TABLE_JIT Jit,
    _In_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags,
    _In_ BOOLEAN WantsIndex32x4,
    _In_ BOOLEAN WantsIndex32x8,
    _In_ BOOLEAN WantsIndex32x16,
    _Out_ PPERFECT_HASH_JIT_MAX_ISA_ID UsedIsa
    )
{
#if defined(PH_RAWDOG_X64)
    HRESULT Result;
    ULONGLONG AssignedBase = 0;
    RAWDOG_EMIT_SPEC Spec;
    PBYTE Code = NULL;
    PRTL Rtl = Table->Rtl;
    PERFECT_HASH_JIT_MAX_ISA_ID MaxIsa =
        (PERFECT_HASH_JIT_MAX_ISA_ID)CompileFlags->JitMaxIsa;
    PERFECT_HASH_JIT_MAX_ISA_ID ChosenIsa = PerfectHashJitMaxIsaAuto;
    BOOLEAN HasAvx = RawDogHostHasAvx(Rtl);
    BOOLEAN HasAvx2 = RawDogHostHasAvx2(Rtl);
    BOOLEAN HasAvx512F = RawDogHostHasAvx512F(Rtl);

    if (MaxIsa != PerfectHashJitMaxIsaAuto &&
        MaxIsa != PerfectHashJitMaxIsaAvx &&
        MaxIsa != PerfectHashJitMaxIsaAvx2 &&
        MaxIsa != PerfectHashJitMaxIsaAvx512) {
        return PH_E_NOT_IMPLEMENTED;
    }

    // Preserve the explicit AVX1-only skip for Mulshrolate1RX..3RX x4 expected
    // by --compare-isa on legacy non-bipartite CHM tables, while enabling the
    // full emitter matrix for Bipartite and FastRange tables.
    if (Table->State.UsingBipartite == FALSE &&
        Table->State.UsingFastRange == FALSE &&
        MaxIsa == PerfectHashJitMaxIsaAvx &&
        WantsIndex32x4 &&
        !WantsIndex32x8 &&
        !WantsIndex32x16 &&
        (Table->HashFunctionId == PerfectHashHashMulshrolate1RXFunctionId ||
         Table->HashFunctionId == PerfectHashHashMulshrolate2RXFunctionId ||
         Table->HashFunctionId == PerfectHashHashMulshrolate3RXFunctionId)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    Result = RawDogResolveAssignedBase(Table, Jit, &AssignedBase);
    if (FAILED(Result)) {
        return Result;
    }

    Result = RawDogBuildEmitSpecFromTable(Table, AssignedBase, &Spec);
    if (FAILED(Result)) {
        return Result;
    }

    if (WantsIndex32x16) {
        PERFECT_HASH_JIT_MAX_ISA_ID Isa16 = PerfectHashJitMaxIsaAuto;
        if ((MaxIsa == PerfectHashJitMaxIsaAuto ||
             MaxIsa == PerfectHashJitMaxIsaAvx512) &&
            HasAvx512F) {
            Isa16 = PerfectHashJitMaxIsaAvx512;
        } else if (
#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
                   (Table->State.UsingBipartite != FALSE ||
                    Table->State.UsingFastRange != FALSE) &&
#endif
                   (MaxIsa == PerfectHashJitMaxIsaAuto ||
                    MaxIsa == PerfectHashJitMaxIsaAvx2) &&
                   HasAvx2) {
            Isa16 = PerfectHashJitMaxIsaAvx2;
        } else {
            return PH_E_NOT_IMPLEMENTED;
        }

        Code = NULL;
        Result = RawDogEmitVectorFixedPtr(&Spec, 16u, Isa16, &Code);
        if (FAILED(Result)) {
            return Result;
        }
        Jit->Index32x16PtrFunction = Code;
        Jit->Flags.Index32x16PtrCompiled = TRUE;
        Jit->Flags.Index32x16Compiled = TRUE;
        Jit->Flags.Index32x16Vector = TRUE;
        ChosenIsa = Isa16;
    }

    if (WantsIndex32x8) {
        if (MaxIsa == PerfectHashJitMaxIsaAvx || !HasAvx2) {
            if (CompileFlags->JitRequireRequestedWidth) {
                return PH_E_NOT_IMPLEMENTED;
            }
        } else {
            Code = NULL;
            Result = RawDogEmitVectorFixedPtr(&Spec,
                                              8u,
                                              PerfectHashJitMaxIsaAvx2,
                                              &Code);
            if (FAILED(Result)) {
                return Result;
            }
            Jit->Index32x8PtrFunction = Code;
            Jit->Flags.Index32x8PtrCompiled = TRUE;
            Jit->Flags.Index32x8Compiled = TRUE;
            Jit->Flags.Index32x8Vector = TRUE;
            if (ChosenIsa == PerfectHashJitMaxIsaAuto) {
                ChosenIsa = PerfectHashJitMaxIsaAvx2;
            }
        }
    }

    if (WantsIndex32x4) {
        PERFECT_HASH_JIT_MAX_ISA_ID Isa4 = PerfectHashJitMaxIsaAuto;
        if (MaxIsa != PerfectHashJitMaxIsaAvx && HasAvx2) {
            Isa4 = PerfectHashJitMaxIsaAvx2;
        } else if (HasAvx) {
            Isa4 = PerfectHashJitMaxIsaAvx;
        } else if (CompileFlags->JitRequireRequestedWidth) {
            return PH_E_NOT_IMPLEMENTED;
        }

        if (Isa4 != PerfectHashJitMaxIsaAuto) {
            Code = NULL;
            Result = RawDogEmitVectorFixedPtr(&Spec, 4u, Isa4, &Code);
            if (FAILED(Result)) {
                return Result;
            }
            Jit->Index32x4PtrFunction = Code;
            Jit->Flags.Index32x4PtrCompiled = TRUE;
            Jit->Flags.Index32x4Compiled = TRUE;
            Jit->Flags.Index32x4Vector = TRUE;
            if (ChosenIsa == PerfectHashJitMaxIsaAuto) {
                ChosenIsa = Isa4;
            }
        }
    }

    if (!Jit->Flags.Index32x4Compiled &&
        !Jit->Flags.Index32x8Compiled &&
        !Jit->Flags.Index32x16Compiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (ARGUMENT_PRESENT(UsedIsa)) {
        *UsedIsa = ChosenIsa;
    }
    return S_OK;
#elif defined(PH_RAWDOG_ARM64)
    HRESULT Result;
    ULONGLONG AssignedBase = 0;
    RAWDOG_EMIT_SPEC Spec;
    PBYTE Code = NULL;
    PERFECT_HASH_JIT_MAX_ISA_ID MaxIsa =
        (PERFECT_HASH_JIT_MAX_ISA_ID)CompileFlags->JitMaxIsa;
    PERFECT_HASH_JIT_MAX_ISA_ID EmitIsa;
    BOOLEAN AllowNeon;
    BOOLEAN IsVector;
#if defined(PH_HAS_ARM64_NEON)
    BOOLEAN HasNeon = (GraphHasNeon() != FALSE);
#else
    BOOLEAN HasNeon = FALSE;
#endif

    AllowNeon = (
        HasNeon &&
        (MaxIsa == PerfectHashJitMaxIsaAuto ||
         MaxIsa == PerfectHashJitMaxIsaNeon ||
         MaxIsa == PerfectHashJitMaxIsaSve ||
         MaxIsa == PerfectHashJitMaxIsaSve2)
    );
#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
    if (!AllowNeon) {
        return PH_E_NOT_IMPLEMENTED;
    }
#else
    if (!AllowNeon &&
        (CompileFlags->JitVectorIndex32x4 ||
         CompileFlags->JitVectorIndex32x8)) {
        return PH_E_NOT_IMPLEMENTED;
    }
#endif

    EmitIsa = AllowNeon ? PerfectHashJitMaxIsaNeon : PerfectHashJitMaxIsaAuto;
    IsVector = AllowNeon;

    Result = RawDogResolveAssignedBase(Table, Jit, &AssignedBase);
    if (FAILED(Result)) {
        return Result;
    }

    Result = RawDogBuildEmitSpecFromTable(Table, AssignedBase, &Spec);
    if (FAILED(Result)) {
        return Result;
    }

    if (WantsIndex32x16) {
        Code = NULL;
        Result = RawDogEmitVectorFixedPtr(&Spec, 16u, EmitIsa, &Code);
        if (FAILED(Result)) {
            return Result;
        }
        Jit->Index32x16PtrFunction = Code;
        Jit->Flags.Index32x16PtrCompiled = TRUE;
        Jit->Flags.Index32x16Compiled = TRUE;
        Jit->Flags.Index32x16Vector = IsVector;
    }

    if (WantsIndex32x8) {
        Code = NULL;
        Result = RawDogEmitVectorFixedPtr(&Spec, 8u, EmitIsa, &Code);
        if (FAILED(Result)) {
            return Result;
        }
        Jit->Index32x8PtrFunction = Code;
        Jit->Flags.Index32x8PtrCompiled = TRUE;
        Jit->Flags.Index32x8Compiled = TRUE;
        Jit->Flags.Index32x8Vector = IsVector;
    }

    if (WantsIndex32x4) {
        Code = NULL;
        Result = RawDogEmitVectorFixedPtr(&Spec, 4u, EmitIsa, &Code);
        if (FAILED(Result)) {
            return Result;
        }
        Jit->Index32x4PtrFunction = Code;
        Jit->Flags.Index32x4PtrCompiled = TRUE;
        Jit->Flags.Index32x4Compiled = TRUE;
        Jit->Flags.Index32x4Vector = IsVector;
    }

    if (!Jit->Flags.Index32x4Compiled &&
        !Jit->Flags.Index32x8Compiled &&
        !Jit->Flags.Index32x16Compiled) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (ARGUMENT_PRESENT(UsedIsa)) {
        *UsedIsa = EmitIsa;
    }
    return S_OK;
#else
    UNREFERENCED_PARAMETER(Table);
    UNREFERENCED_PARAMETER(Jit);
    UNREFERENCED_PARAMETER(CompileFlags);
    UNREFERENCED_PARAMETER(WantsIndex32x4);
    UNREFERENCED_PARAMETER(WantsIndex32x8);
    UNREFERENCED_PARAMETER(WantsIndex32x16);
    UNREFERENCED_PARAMETER(UsedIsa);
    return PH_E_NOT_IMPLEMENTED;
#endif
}

static
HRESULT
CompileChm01PointerBatchJitRawDog(
    _In_ PPERFECT_HASH_TABLE Table,
    _Inout_ PPERFECT_HASH_TABLE_JIT Jit,
    _In_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID UsedIsa
    )
{
    HRESULT Result;
    ULONGLONG AssignedBase = 0;
    RAWDOG_EMIT_SPEC Spec;
    PBYTE Code = NULL;
    ULONG BatchWidth = 1u;
    PERFECT_HASH_JIT_MAX_ISA_ID BatchIsa = PerfectHashJitMaxIsaAuto;

    Result = RawDogResolveAssignedBase(Table, Jit, &AssignedBase);
    if (FAILED(Result)) {
        return (Result == PH_E_NOT_IMPLEMENTED) ? S_OK : Result;
    }

    Result = RawDogBuildEmitSpecFromTable(Table, AssignedBase, &Spec);
    if (FAILED(Result)) {
        return (Result == PH_E_NOT_IMPLEMENTED) ? S_OK : Result;
    }

#if defined(PH_RAWDOG_ARM64)
    {
#if defined(PH_HAS_ARM64_NEON)
        BOOLEAN HasNeon = (GraphHasNeon() != FALSE);
#else
        BOOLEAN HasNeon = FALSE;
#endif
        UNREFERENCED_PARAMETER(CompileFlags);
        if (HasNeon && UsedIsa == PerfectHashJitMaxIsaNeon) {
            if (Jit->Flags.Index32x16Compiled && !Jit->Flags.Index32x16PtrCompiled) {
                Code = NULL;
                if (SUCCEEDED(RawDogEmitVectorFixedPtr(&Spec, 16u, UsedIsa, &Code))) {
                    Jit->Index32x16PtrFunction = Code;
                    Jit->Flags.Index32x16PtrCompiled = TRUE;
                }
            }
            if (Jit->Flags.Index32x8Compiled && !Jit->Flags.Index32x8PtrCompiled) {
                Code = NULL;
                if (SUCCEEDED(RawDogEmitVectorFixedPtr(&Spec, 8u, UsedIsa, &Code))) {
                    Jit->Index32x8PtrFunction = Code;
                    Jit->Flags.Index32x8PtrCompiled = TRUE;
                }
            }
            if (Jit->Flags.Index32x4Compiled && !Jit->Flags.Index32x4PtrCompiled) {
                Code = NULL;
                if (SUCCEEDED(RawDogEmitVectorFixedPtr(&Spec, 4u, UsedIsa, &Code))) {
                    Jit->Index32x4PtrFunction = Code;
                    Jit->Flags.Index32x4PtrCompiled = TRUE;
                }
            }
            if (Jit->Flags.Index32x16Compiled) {
                BatchWidth = 16u;
                BatchIsa = UsedIsa;
            } else if (Jit->Flags.Index32x8Compiled) {
                BatchWidth = 8u;
                BatchIsa = UsedIsa;
            } else if (Jit->Flags.Index32x4Compiled) {
                BatchWidth = 4u;
                BatchIsa = UsedIsa;
            }
        }
    }
#elif defined(PH_RAWDOG_X64)
    {
        PRTL Rtl = Table->Rtl;
        PERFECT_HASH_JIT_MAX_ISA_ID MaxIsa =
            (PERFECT_HASH_JIT_MAX_ISA_ID)CompileFlags->JitMaxIsa;
        BOOLEAN HasAvx = RawDogHostHasAvx(Rtl);
        BOOLEAN HasAvx2 = RawDogHostHasAvx2(Rtl);
        BOOLEAN HasAvx512F = RawDogHostHasAvx512F(Rtl);
        BOOLEAN AllowAvx512 =
            HasAvx512F &&
            (MaxIsa == PerfectHashJitMaxIsaAuto ||
             MaxIsa == PerfectHashJitMaxIsaAvx512) &&
            (UsedIsa == PerfectHashJitMaxIsaAvx512);
        BOOLEAN AllowAvx2 =
            HasAvx2 &&
            (MaxIsa != PerfectHashJitMaxIsaAvx) &&
            (UsedIsa == PerfectHashJitMaxIsaAvx2 ||
             UsedIsa == PerfectHashJitMaxIsaAvx512);
        BOOLEAN AllowAvx =
            HasAvx &&
            (UsedIsa == PerfectHashJitMaxIsaAvx ||
             UsedIsa == PerfectHashJitMaxIsaAvx2 ||
             UsedIsa == PerfectHashJitMaxIsaAvx512);

        if (Jit->Flags.Index32x16Compiled && !Jit->Flags.Index32x16PtrCompiled) {
            PERFECT_HASH_JIT_MAX_ISA_ID Isa16 =
                AllowAvx512
                    ? PerfectHashJitMaxIsaAvx512
                    : (AllowAvx2 ? PerfectHashJitMaxIsaAvx2 : PerfectHashJitMaxIsaAuto);
            if (Isa16 != PerfectHashJitMaxIsaAuto) {
                Code = NULL;
                if (SUCCEEDED(RawDogEmitVectorFixedPtr(&Spec, 16u, Isa16, &Code))) {
                    Jit->Index32x16PtrFunction = Code;
                    Jit->Flags.Index32x16PtrCompiled = TRUE;
                }
            }
        }
        if (Jit->Flags.Index32x8Compiled && !Jit->Flags.Index32x8PtrCompiled && AllowAvx2) {
            Code = NULL;
            if (SUCCEEDED(RawDogEmitVectorFixedPtr(&Spec,
                                                   8u,
                                                   PerfectHashJitMaxIsaAvx2,
                                                   &Code))) {
                Jit->Index32x8PtrFunction = Code;
                Jit->Flags.Index32x8PtrCompiled = TRUE;
            }
        }
        if (Jit->Flags.Index32x4Compiled && !Jit->Flags.Index32x4PtrCompiled && AllowAvx) {
            PERFECT_HASH_JIT_MAX_ISA_ID Isa4 =
                AllowAvx2
                    ? PerfectHashJitMaxIsaAvx2
                    : PerfectHashJitMaxIsaAvx;
            Code = NULL;
            if (SUCCEEDED(RawDogEmitVectorFixedPtr(&Spec, 4u, Isa4, &Code))) {
                Jit->Index32x4PtrFunction = Code;
                Jit->Flags.Index32x4PtrCompiled = TRUE;
            }
        }

        if (Jit->Flags.Index32x16Compiled) {
            if (AllowAvx512) {
                BatchWidth = 16u;
                BatchIsa = PerfectHashJitMaxIsaAvx512;
            } else if (AllowAvx2) {
                BatchWidth = 16u;
                BatchIsa = PerfectHashJitMaxIsaAvx2;
            }
        } else if (Jit->Flags.Index32x8Compiled && AllowAvx2) {
            BatchWidth = 8u;
            BatchIsa = PerfectHashJitMaxIsaAvx2;
        } else if (Jit->Flags.Index32x4Compiled && AllowAvx) {
            BatchWidth = 4u;
            BatchIsa = AllowAvx2
                ? PerfectHashJitMaxIsaAvx2
                : PerfectHashJitMaxIsaAvx;
        }
    }
#endif

    Code = NULL;
    Result = RawDogEmitIndex32Batch(&Spec, BatchWidth, BatchIsa, &Code);
    if (SUCCEEDED(Result) && ARGUMENT_PRESENT(Code)) {
        Jit->Index32BatchFunction = Code;
        Jit->Flags.Index32BatchCompiled = TRUE;
    }

    return S_OK;
}

_Use_decl_annotations_
HRESULT
PerfectHashTableCompileJitRawDog(
    PPERFECT_HASH_TABLE Table,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlagsPointer
    )
{
    HRESULT Result;
    PALLOCATOR Allocator;
    PPERFECT_HASH_TABLE_JIT Jit;
    PERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags;
    BOOLEAN WantsIndex32x2;
    BOOLEAN WantsIndex32x4;
    BOOLEAN WantsIndex32x8;
    BOOLEAN WantsIndex32x16;
    BOOLEAN WantsVector;
    PERFECT_HASH_JIT_MAX_ISA_ID UsedIsa = PerfectHashJitMaxIsaAuto;

    if (!ARGUMENT_PRESENT(Table)) {
        return E_POINTER;
    }

    if (!Table->Flags.Created) {
        return PH_E_TABLE_NOT_CREATED;
    }

    if (!ARGUMENT_PRESENT(Table->TableInfoOnDisk)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    if (Table->State.UsingAssigned16) {
        if (!ARGUMENT_PRESENT(Table->Assigned16)) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
    } else if (!ARGUMENT_PRESENT(Table->TableData)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    if (Table->AlgorithmId != PerfectHashChm01AlgorithmId &&
        Table->AlgorithmId != PerfectHashChm02AlgorithmId) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (Table->TableInfoOnDisk->KeySizeInBytes != sizeof(ULONG)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (Table->MaskFunctionId != PerfectHashAndMaskFunctionId) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (!IsGoodPerfectHashHashFunctionId(Table->HashFunctionId)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (ARGUMENT_PRESENT(CompileFlagsPointer)) {
        Result = IsValidTableCompileFlags(CompileFlagsPointer);
        if (FAILED(Result)) {
            return PH_E_INVALID_TABLE_COMPILE_FLAGS;
        }
        CompileFlags.AsULong = CompileFlagsPointer->AsULong;
    } else {
        CompileFlags.AsULong = 0;
    }

    CompileFlags.Jit = TRUE;
    WantsIndex32x2 = (CompileFlags.JitIndex32x2 != FALSE ||
                      CompileFlags.JitVectorIndex32x2 != FALSE);
    WantsIndex32x4 = (CompileFlags.JitIndex32x4 != FALSE ||
                      CompileFlags.JitVectorIndex32x4 != FALSE);
    WantsIndex32x8 = (CompileFlags.JitIndex32x8 != FALSE ||
                      CompileFlags.JitVectorIndex32x8 != FALSE);
    WantsIndex32x16 = (CompileFlags.JitIndex32x16 != FALSE);
    WantsVector = (WantsIndex32x4 || WantsIndex32x8 || WantsIndex32x16);

    if (CompileFlags.JitIndex64 ||
        WantsIndex32x2) {
        return PH_E_NOT_IMPLEMENTED;
    }

    if (Table->Jit) {
        PerfectHashTableJitRundown(Table);
    }

    Allocator = Table->Allocator;
    Jit = (PPERFECT_HASH_TABLE_JIT)(
        Allocator->Vtbl->Calloc(
            Allocator,
            1,
            sizeof(*Jit)
        )
    );

    if (!Jit) {
        return E_OUTOFMEMORY;
    }

    Table->Jit = Jit;
    Jit->SizeOfStruct = sizeof(*Jit);
    Jit->AlgorithmId = Table->AlgorithmId;
    Jit->HashFunctionId = Table->HashFunctionId;
    Jit->MaskFunctionId = Table->MaskFunctionId;
    Jit->OriginalIndex = Table->Vtbl->Index;
    Jit->OriginalQueryInterface = Table->Vtbl->QueryInterface;
    Jit->Flags.BackendRawDog = TRUE;
    Table->Vtbl->QueryInterface = RawDogTableQueryInterfaceJit;

    Result = CompileChm01IndexJitRawDog(Table, Jit, &CompileFlags);
    if (FAILED(Result)) {
        PerfectHashTableJitRundownRawDog(Table);
        return Result;
    }

    if (WantsVector) {
#if !defined(PH_HAS_RAWDOG_JIT_BLOBS)
        Result = CompileChm01VectorFallbackEmitRawDog(Table,
                                                      Jit,
                                                      &CompileFlags,
                                                      WantsIndex32x4,
                                                      WantsIndex32x8,
                                                      WantsIndex32x16,
                                                      &UsedIsa);
#else
        if (Table->State.UsingBipartite != FALSE ||
            Table->State.UsingFastRange != FALSE) {
            Result = CompileChm01VectorFallbackEmitRawDog(Table,
                                                          Jit,
                                                          &CompileFlags,
                                                          WantsIndex32x4,
                                                          WantsIndex32x8,
                                                          WantsIndex32x16,
                                                          &UsedIsa);
        } else {
            Result = CompileChm01IndexVectorJitRawDog(Table,
                                                      Jit,
                                                      &CompileFlags,
                                                      WantsIndex32x4,
                                                      WantsIndex32x8,
                                                      WantsIndex32x16,
                                                      &UsedIsa);
            if (Result == PH_E_NOT_IMPLEMENTED) {
                Result = CompileChm01VectorFallbackEmitRawDog(Table,
                                                              Jit,
                                                              &CompileFlags,
                                                              WantsIndex32x4,
                                                              WantsIndex32x8,
                                                              WantsIndex32x16,
                                                              &UsedIsa);
            }
        }
#endif
        if (FAILED(Result)) {
            PerfectHashTableJitRundownRawDog(Table);
            return Result;
        }

        if (UsedIsa == PerfectHashJitMaxIsaNeon) {
            CopyRawDogString(Jit->TargetFeatures,
                             sizeof(Jit->TargetFeatures),
                             "neon");
            Jit->JitMaxIsa = UsedIsa;
        } else if (UsedIsa == PerfectHashJitMaxIsaAvx) {
            CopyRawDogString(Jit->TargetFeatures,
                             sizeof(Jit->TargetFeatures),
                             "avx");
            Jit->JitMaxIsa = UsedIsa;
        } else if (UsedIsa == PerfectHashJitMaxIsaAvx2) {
            CopyRawDogString(Jit->TargetFeatures,
                             sizeof(Jit->TargetFeatures),
                             "avx2");
            Jit->JitMaxIsa = UsedIsa;
        } else if (UsedIsa == PerfectHashJitMaxIsaAvx512) {
            CopyRawDogString(Jit->TargetFeatures,
                             sizeof(Jit->TargetFeatures),
                             "avx512f");
            Jit->JitMaxIsa = UsedIsa;
        }
    }

    Result = CompileChm01PointerBatchJitRawDog(Table,
                                               Jit,
                                               &CompileFlags,
                                               UsedIsa);
    if (FAILED(Result)) {
        PerfectHashTableJitRundownRawDog(Table);
        return Result;
    }

    Jit->Flags.Valid = TRUE;
    Table->Flags.JitEnabled = TRUE;
    if (Jit->Flags.Index32Compiled) {
        Table->Vtbl->Index = RawDogTableIndexJit;
    }

    return S_OK;
}

_Use_decl_annotations_
VOID
PerfectHashTableJitRundownRawDog(
    PPERFECT_HASH_TABLE Table
    )
{
    PALLOCATOR Allocator;
    PPERFECT_HASH_TABLE_JIT Jit;
#if defined(PH_WINDOWS) && defined(PH_RAWDOG_ARM64)
    ULONG Slot;
#endif

    if (!ARGUMENT_PRESENT(Table)) {
        return;
    }

    Jit = Table->Jit;
    if (!ARGUMENT_PRESENT(Jit)) {
        return;
    }

    if (Jit->OriginalIndex) {
        Table->Vtbl->Index = Jit->OriginalIndex;
    }

    if (Jit->OriginalQueryInterface) {
        Table->Vtbl->QueryInterface = Jit->OriginalQueryInterface;
    }

    Table->Flags.JitEnabled = FALSE;

#if defined(PH_WINDOWS) && defined(PH_RAWDOG_ARM64)
    for (Slot = 0; Slot < ARRAYSIZE(Jit->RawDogBatchUnwind); Slot++) {
        PRUNTIME_FUNCTION Entry = &Jit->RawDogBatchUnwind[Slot];
        if (Entry->UnwindData) {
            RtlDeleteFunctionTable(Entry);
        }
    }
#endif
    FreeRawDogCode(&Jit->Index32Function);
    FreeRawDogCode(&Jit->Index32x4Function);
    FreeRawDogCode(&Jit->Index32x8Function);
    FreeRawDogCode(&Jit->Index32x16Function);
    FreeRawDogCode(&Jit->Index32BatchFunction);
    FreeRawDogCode(&Jit->Index32x4PtrFunction);
    FreeRawDogCode(&Jit->Index32x8PtrFunction);
    FreeRawDogCode(&Jit->Index32x16PtrFunction);
    Jit->ExecutionEngine = NULL;

    Allocator = Table->Allocator;
    if (Jit->Assigned16Padded) {
        Allocator->Vtbl->FreePointer(Allocator, &Jit->Assigned16Padded);
        Jit->Assigned16PaddedSize = 0;
    }
    Allocator->Vtbl->FreePointer(Allocator, (PVOID *)&Table->Jit);
}

#endif // PH_HAS_RAWDOG_JIT

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

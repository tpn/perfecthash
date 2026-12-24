/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    GraphNeon.c

Abstract:

    This module implements ARM64 NEON vectorized GraphHashKeys and
    GraphHashKeys16 routines across all six curated symmetric PerfectHash hash
    functions: MultiplyShiftR, MultiplyShiftRX, Mulshrolate2RX, Mulshrolate4RX,
    XorShiftMultiplyRX, and MultiplyXorShiftMultiplyRX.  Standard power-of-two
    CHM, bipartite power-of-two CHM, and Lemire FastRange32 bipartite CHM graph
    layouts are supported across both 16-bit and 32-bit vertex pairs.

    Two cooperating execution engines are provided.  First, a hoisted
    4x-unrolled (16-key) static AOT NEON engine specializes MultiplyShiftRX
    across all 32 compile-time immediate shift counts, fuses ClassicPow2 16-bit
    final shifts (Shift == 16..31) with pair interleaving via odd-halfword
    transpose (TRN2.8H), packs general 16-bit pairs via TRN1.8H without 0xFFFF
    mask vectors, and batches self-loop collision checks once per 16 keys prior
    to storing output pairs.  For 32-bit FastRange pairs, a four-key
    MultiplyShiftRX loop uses signed doubling multiply-high when the range
    is even and both seeds are odd.  Second, a graph-local RawDog NEON loop
    emitter specializes 16-key kernels for arbitrary
    (Shift1, Shift2, Rot1, Rot2) immediates inside a fresh-VA 64-slot virtual
    arena, falling back seamlessly to static AOT when dynamic code pages are
    unavailable.

--*/

#if defined(PH_LINUX) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "stdafx.h"

#ifdef PH_HAS_ARM64_NEON

#include <arm_neon.h>
#include <string.h>
#include "PerfectHashEventsPrivate.h"

#if !defined(PH_WINDOWS)
#include <errno.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef PH_LINUX
#include <asm/hwcap.h>
#include <sched.h>
#include <sys/auxv.h>
#include <sys/resource.h>
#endif

#define PH_NEON_RAWDOG_CACHE_SLOTS 64u
#define PH_NEON_RAWDOG_MAX_WORDS 224u
#define PH_NEON_RAWDOG_IMMEDIATE_THRESHOLD 131072u

typedef enum _PH_NEON_HASH_VARIANT {
    PhNeonMultiplyShiftR = 0,
    PhNeonMultiplyShiftRX = 1,
    PhNeonMulshrolate2RX = 2,
    PhNeonMulshrolate4RX = 3,
    PhNeonXorShiftMultiplyRX = 4,
    PhNeonMultiplyXorShiftMultiplyRX = 5,
} PH_NEON_HASH_VARIANT;

typedef enum _PH_NEON_LAYOUT_KIND {
    PhNeonLayoutClassicPow2 = 0,
    PhNeonLayoutBipartite = 1,
    PhNeonLayoutFastRange = 2,
} PH_NEON_LAYOUT_KIND;

typedef enum _PH_NEON_PACK_MODE {
    PhNeonPackAssigned32 = 0,
    PhNeonPackTrn1General16 = 1,
    PhNeonPackTrn2Eq16 = 2,
    PhNeonPackTrn2Gt16 = 3,
} PH_NEON_PACK_MODE;

typedef struct _PH_NEON_KERNEL_PARAMS {
    ULONG Seed1;
    ULONG Seed2;
    ULONG Seed4;
    ULONG Seed5;
    ULONG Mask;
    ULONG BipartiteOffset;
} PH_NEON_KERNEL_PARAMS;
typedef PH_NEON_KERNEL_PARAMS *PPH_NEON_KERNEL_PARAMS;
typedef const PH_NEON_KERNEL_PARAMS *PCPH_NEON_KERNEL_PARAMS;

typedef struct _PH_NEON_EMIT_SPEC {
    PH_NEON_HASH_VARIANT Variant;
    PH_NEON_LAYOUT_KIND Layout;
    PH_NEON_PACK_MODE PackMode;
    BOOLEAN Assigned16;
    BOOLEAN MaskLeg1;
    BOOLEAN MaskLeg2;
    BOOLEAN UseSt2;
    ULONG Shift1;
    ULONG Shift2;
    ULONG Rot1;
    ULONG Rot2;
    ULONG SpecKey;
} PH_NEON_EMIT_SPEC;
typedef PH_NEON_EMIT_SPEC *PPH_NEON_EMIT_SPEC;
typedef const PH_NEON_EMIT_SPEC *PCPH_NEON_EMIT_SPEC;

typedef
ULONG
(*PPH_NEON_RAWDOG_KERNEL)(
    _In_reads_(Blocks16 * 16) const uint32_t *Keys,
    _Out_ PVOID Output,
    _In_ ULONG Blocks16,
    _In_ PCPH_NEON_KERNEL_PARAMS Params
    );

typedef struct _PH_NEON_EMIT_BUFFER {
    PULONG Words;
    ULONG Count;
    ULONG Capacity;
    BOOLEAN Overflow;
    BYTE Reserved[7];
} PH_NEON_EMIT_BUFFER;
typedef PH_NEON_EMIT_BUFFER *PPH_NEON_EMIT_BUFFER;

typedef struct _PH_NEON_RAWDOG_SLOT {
    ULONG SpecKey;
    ULONG Reserved;
    PPH_NEON_RAWDOG_KERNEL Kernel;
} PH_NEON_RAWDOG_SLOT;
typedef PH_NEON_RAWDOG_SLOT *PPH_NEON_RAWDOG_SLOT;

typedef struct _PH_NEON_ARENA {
    PBYTE Base;
    SIZE_T Bytes;
} PH_NEON_ARENA, *PPH_NEON_ARENA;

typedef struct _PH_NEON_RAWDOG_CACHE {
    ULONG LastCandidateKey;
    ULONG UsedSlots;
    SIZE_T PageBytes;
    PH_NEON_ARENA Arena;
    PH_NEON_ARENA Pending;
    struct _PH_NEON_RAWDOG_CACHE *Next;
    BOOLEAN Disabled;
    BYTE Reserved[7];
    PH_NEON_RAWDOG_SLOT Slots[PH_NEON_RAWDOG_CACHE_SLOTS];
} PH_NEON_RAWDOG_CACHE;
typedef PH_NEON_RAWDOG_CACHE *PPH_NEON_RAWDOG_CACHE;

BOOL
GraphHasNeon(
    VOID
    )
{
#if defined(PH_WINDOWS)
    return IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE);
#elif defined(PH_LINUX)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#else
    //
    // Advanced SIMD is mandatory in the Apple arm64 ABI.
    //

    return TRUE;
#endif
}

//
// Detect narrow 2-SIMD-pipe ARM Cortex-A cores for 32-bit vertex-pair stores.
// Wide out-of-order cores (Apple M-series, ARM Cortex-X925, ARM Neoverse-V2)
// crack ST2 structure stores into slower multi-uop sequences, whereas explicit
// ZIP1.4S + ZIP2.4S interleaves execute on idle permute pipes and feed fused
// 32-byte STP Q, Q stores (7%-21% higher throughput).  Conversely, narrow
// 2-pipe Cortex-A cores (such as Cortex-A725) are total-ASIMD-issue-width
// bound at two vector instructions per cycle, making zero-copy consecutive
// register post-indexed ST2 {v4.4s, v5.4s}, [x1], #32 ~29% faster than
// ZIP1 + ZIP2 + STP.
//
// On Linux, user-space reads of MIDR_EL1 trap to the kernel for emulation when
// HWCAP_CPUID is advertised.  Cache the policy until the worker migrates
// to another CPU, avoiding a kernel trap on every seed attempt.
//

static
BOOLEAN
PhNeonPreferSt2ForAssigned32(
    VOID
    )
{
#if defined(PH_LINUX) && defined(HWCAP_CPUID) && defined(RUSAGE_THREAD) && \
    (defined(__GNUC__) || defined(__clang__))
    static __thread int CachedCpu = -1;
    static __thread BOOLEAN CachedPreferSt2;
    int Cpu;
    int SavedErrno;
    ULONG_PTR HwCap;
    ULONGLONG Midr;
    ULONG Implementer;
    ULONG PartNumber;
    BOOLEAN PreferSt2;
    struct rusage Before;
    struct rusage After;

    SavedErrno = errno;
    Cpu = sched_getcpu();
    if (Cpu < 0 || Cpu == CachedCpu) {
        errno = SavedErrno;
        return (Cpu < 0) ? FALSE : CachedPreferSt2;
    }

    //
    // Equal CPU samples can hide a round trip to a different core while
    // reading MIDR.  Only cache a probe if this thread ran continuously
    // through the register read and the confirming CPU sample.  If
    // switch counts are unavailable, use the default ZIP policy.
    //

    if (getrusage(RUSAGE_THREAD, &Before) != 0) {
        CachedCpu = Cpu;
        CachedPreferSt2 = FALSE;
        errno = SavedErrno;
        return FALSE;
    }
    PreferSt2 = FALSE;
    HwCap = getauxval(AT_HWCAP);
    if ((HwCap & HWCAP_CPUID) != 0) {
        Midr = 0;
        __asm__ volatile("mrs %0, midr_el1" : "=r"(Midr));
        Implementer = (ULONG)((Midr >> 24) & 0xFFu);
        PartNumber = (ULONG)((Midr >> 4) & 0xFFFu);
        if (Implementer == 0x41u) {
            //
            // Cortex-A parts that favor ST2, in part number order.
            //
            // A53, A35, A55, A57, A72, A73, A75, A76, A77, A78,
            // A510, A710, A715, A520, A720 and A725.
            //

            switch (PartNumber) {
                case 0xD03u:
                case 0xD04u:
                case 0xD05u:
                case 0xD07u:
                case 0xD08u:
                case 0xD09u:
                case 0xD0Au:
                case 0xD0Bu:
                case 0xD0Du:
                case 0xD41u:
                case 0xD46u:
                case 0xD47u:
                case 0xD4Du:
                case 0xD80u:
                case 0xD81u:
                case 0xD87u:
                    PreferSt2 = TRUE;
                    break;
                default:
                    break;
            }
        }
    }
    if (Cpu == sched_getcpu() &&
        getrusage(RUSAGE_THREAD, &After) == 0 &&
        Before.ru_nvcsw == After.ru_nvcsw &&
        Before.ru_nivcsw == After.ru_nivcsw) {
        CachedCpu = Cpu;
        CachedPreferSt2 = PreferSt2;
    } else {
        PreferSt2 = FALSE;
    }
    errno = SavedErrno;
    return PreferSt2;
#else
    return FALSE;
#endif
}

FORCEINLINE
uint32x4_t
PhNeonFastRange32(
    _In_ uint32x4_t Value,
    _In_ uint32x4_t Range
    )
{
    uint64x2_t Lo;
    uint64x2_t Hi;

    Lo = vmull_u32(vget_low_u32(Value), vget_low_u32(Range));
    Hi = vmull_high_u32(Value, Range);
    return vuzp2q_u32(vreinterpretq_u32_u64(Lo), vreinterpretq_u32_u64(Hi));
}

//
// Pack low 16-bit {Vertex1, Vertex2} halfwords via TRN1.8H rather than AND
// 0xFFFF + SLI.4S #16.  TRN1.8H ignores the upper 16 bits of each 32-bit lane
// (eliminating Mask16Vector ANDs) and dispatches to ASIMD permute pipes
// instead of contending with hash shifts and rotates on shift pipes.
//

FORCEINLINE
uint32x4_t
PhNeonPackLow16Pairs(
    _In_ uint32x4_t Vertex1,
    _In_ uint32x4_t Vertex2
    )
{
    return vreinterpretq_u32_u16(
        vtrn1q_u16(vreinterpretq_u16_u32(Vertex1),
                   vreinterpretq_u16_u32(Vertex2)));
}

//
// For ClassicPow2 Assigned16 tables at Shift == 16 (65,536 vertices), the
// shifted values (Raw1 >> 16) and (Raw2 >> 16) already reside in the odd
// 16-bit halfwords H[1, 3, 5, 7] of Raw1 and Raw2.  TRN2.8H extracts those odd
// halfwords and interleaves {Vertex1, Vertex2} in a single permute instruction
// with zero per-vector right shifts and zero mask instructions.
//

FORCEINLINE
uint32x4_t
PhNeonPackHigh16Pairs(
    _In_ uint32x4_t Raw1,
    _In_ uint32x4_t Raw2
    )
{
    return vreinterpretq_u32_u16(
        vtrn2q_u16(vreinterpretq_u16_u32(Raw1),
                   vreinterpretq_u16_u32(Raw2)));
}

FORCEINLINE
uint32x4_t
PhNeonComparePacked16SelfLoop(
    _In_ uint32x4_t PackedPairs
    )
{
    uint32x4_t SwappedPairs;

    SwappedPairs = vreinterpretq_u32_u16(
        vrev32q_u16(vreinterpretq_u16_u32(PackedPairs)));
    return vceqq_u32(PackedPairs, SwappedPairs);
}

FORCEINLINE
uint32x4_t
PhNeonCompareHigh16SelfLoop(
    _In_ uint32x4_t Raw1,
    _In_ uint32x4_t Raw2
    )
{
    return vreinterpretq_u32_u16(
        vceqq_u16(vreinterpretq_u16_u32(Raw1),
                  vreinterpretq_u16_u32(Raw2)));
}

FORCEINLINE
BOOLEAN
PhNeonAnyLaneNonZero32(
    _In_ uint32x4_t Mask
    )
{
    uint16x4_t Narrowed;

    Narrowed = vmovn_u32(Mask);
    return (vget_lane_u64(vreinterpret_u64_u16(Narrowed), 0) != 0ULL);
}

FORCEINLINE
BOOLEAN
PhNeonAnyHigh16NonZero(
    _In_ uint32x4_t Mask
    )
{
    uint16x4_t Narrowed;

    Narrowed = vshrn_n_u32(Mask, 16);
    return (vget_lane_u64(vreinterpret_u64_u16(Narrowed), 0) != 0ULL);
}

FORCEINLINE
VOID
PhNeonStorePairs32(
    _Out_writes_(8) uint32_t *Destination,
    _In_ uint32x4_t Vertex1,
    _In_ uint32x4_t Vertex2,
    _In_ BOOLEAN UseSt2
    )
{
    uint32x4x2_t Interleaved;

    if (UseSt2 != FALSE) {
        Interleaved.val[0] = Vertex1;
        Interleaved.val[1] = Vertex2;
        vst2q_u32(Destination, Interleaved);
    } else {
        vst1q_u32(Destination, vzip1q_u32(Vertex1, Vertex2));
        vst1q_u32(Destination + 4, vzip2q_u32(Vertex1, Vertex2));
    }
}

//
// Build the canonical emission specification and runtime seed/mask parameter
// block for a GraphHashKeys_NEON invocation.  Every immediate or structural
// choice consumed by PhNeonEmitKernel is bijectively packed into Spec->SpecKey
// while runtime-only constants (Seed1, Seed2, Seed4, Seed5, Mask, and
// BipartiteOffset) are passed via Params so kernels remain reusable across
// seed attempts that share the same (Shift1, Shift2, Rot1, Rot2) signature.
//

static
VOID
PhNeonBuildSpecAndParams(
    _In_ PGRAPH Graph,
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PH_NEON_HASH_VARIANT Variant,
    _In_ BOOLEAN UseSt2,
    _Out_ PPH_NEON_EMIT_SPEC Spec,
    _Out_ PPH_NEON_KERNEL_PARAMS Params
    )
{
    BOOLEAN Assigned16;
    BOOLEAN UsingFastRange;
    BOOLEAN UsingBipartite;
    ULONG_BYTES Seed3;
    ULONG Shift1;
    ULONG Shift2;
    ULONG Rot1;
    ULONG Rot2;
    ULONG EffectiveMask;
    PH_NEON_LAYOUT_KIND Layout;
    PH_NEON_PACK_MODE PackMode;
    BOOLEAN MaskLeg1;
    BOOLEAN MaskLeg2;
    ULONG KeyBits;

    Assigned16 = (IsUsingAssigned16(Graph) != FALSE);
    UsingFastRange = (Table->State.UsingFastRange != FALSE);
    UsingBipartite = (Table->State.UsingBipartite != FALSE);

    if (UsingFastRange != FALSE) {
        Layout = PhNeonLayoutFastRange;
    } else if (UsingBipartite != FALSE) {
        Layout = PhNeonLayoutBipartite;
    } else {
        Layout = PhNeonLayoutClassicPow2;
    }

    Params->Seed1 = Graph->Seed1;
    Params->Seed2 = Graph->Seed2;
    Params->Seed4 = (Graph->NumberOfSeeds >= 4) ? Graph->Seed4 : 0u;
    Params->Seed5 = (Graph->NumberOfSeeds >= 5) ? Graph->Seed5 : 0u;
    Params->Mask = Table->HashMask;
    Params->BipartiteOffset = Table->Bank1Elements;

    Seed3.AsULong = Graph->Seed3;
    Shift1 = 0u;
    Shift2 = 0u;
    Rot1 = 0u;
    Rot2 = 0u;
    MaskLeg1 = FALSE;
    MaskLeg2 = FALSE;

    if (Layout == PhNeonLayoutFastRange) {
        if (Variant == PhNeonMultiplyShiftR) {
            Rot1 = (ULONG)Seed3.Byte1 & 31u;
            Rot2 = (ULONG)Seed3.Byte2 & 31u;
        } else if (Variant != PhNeonMultiplyShiftRX) {
            Rot1 = (ULONG)Seed3.Byte2 & 31u;
            Rot2 = (ULONG)Seed3.Byte3 & 31u;
        }
        PackMode = Assigned16 ? PhNeonPackTrn1General16 : PhNeonPackAssigned32;
    } else {
        Shift1 = (ULONG)Seed3.Byte1 & 31u;
        if (Variant == PhNeonMultiplyShiftR) {
            Shift2 = (ULONG)Seed3.Byte2 & 31u;
        } else {
            Shift2 = Shift1;
            if (Variant != PhNeonMultiplyShiftRX) {
                Rot1 = (ULONG)Seed3.Byte2 & 31u;
                Rot2 = (ULONG)Seed3.Byte3 & 31u;
            }
        }

        if (Layout == PhNeonLayoutBipartite) {
            EffectiveMask = Table->HashMask;
            if (Variant == PhNeonMultiplyShiftR) {
                MaskLeg1 = (((0xFFFFFFFFu >> Shift1) & ~EffectiveMask) != 0u);
                MaskLeg2 = (((0xFFFFFFFFu >> Shift2) & ~EffectiveMask) != 0u);
            }
            PackMode = Assigned16
                ? PhNeonPackTrn1General16
                : PhNeonPackAssigned32;
        } else {
            if (Assigned16 != FALSE) {
                EffectiveMask = (Variant == PhNeonMultiplyShiftR)
                    ? (ULONG)(USHORT)Table->HashMask
                    : 0xFFFFu;
                if (Shift1 == 16u &&
                    Shift2 == 16u &&
                    EffectiveMask == 0xFFFFu) {
                    PackMode = PhNeonPackTrn2Eq16;
                } else if (Shift1 > 16u &&
                           Shift1 == Shift2 &&
                           (((0xFFFFu >> (Shift1 - 16u)) &
                             ~EffectiveMask) == 0u)) {
                    PackMode = PhNeonPackTrn2Gt16;
                } else {
                    PackMode = PhNeonPackTrn1General16;
                    if (Variant == PhNeonMultiplyShiftR) {
                        ULONG MaxLeg1;
                        ULONG MaxLeg2;

                        MaxLeg1 = (0xFFFFFFFFu >> Shift1) & 0xFFFFu;
                        MaxLeg2 = (0xFFFFFFFFu >> Shift2) & 0xFFFFu;
                        if (((MaxLeg1 & ~EffectiveMask) != 0u) ||
                            ((MaxLeg2 & ~EffectiveMask) != 0u)) {
                            MaskLeg2 = TRUE;
                            Params->Mask =
                                (EffectiveMask << 16) | EffectiveMask;
                        }
                    }
                }
            } else {
                EffectiveMask = (Variant == PhNeonMultiplyShiftR)
                    ? Table->HashMask
                    : 0xFFFFFFFFu;
                PackMode = PhNeonPackAssigned32;
                if (Variant == PhNeonMultiplyShiftR) {
                    MaskLeg1 =
                        (((0xFFFFFFFFu >> Shift1) & ~EffectiveMask) != 0u);
                    MaskLeg2 =
                        (((0xFFFFFFFFu >> Shift2) & ~EffectiveMask) != 0u);
                }
            }
        }
    }

    Spec->Variant = Variant;
    Spec->Layout = Layout;
    Spec->PackMode = PackMode;
    Spec->Assigned16 = Assigned16;
    Spec->MaskLeg1 = MaskLeg1;
    Spec->MaskLeg2 = MaskLeg2;
    Spec->UseSt2 = (Assigned16 == FALSE && UseSt2 != FALSE);
    Spec->Shift1 = Shift1;
    Spec->Shift2 = Shift2;
    Spec->Rot1 = Rot1;
    Spec->Rot2 = Rot2;

    KeyBits = 0x80000000u;
    KeyBits |= ((ULONG)Variant & 7u);
    KeyBits |= (((ULONG)Layout & 3u) << 3);
    KeyBits |= (((ULONG)(Assigned16 != FALSE) & 1u) << 5);
    KeyBits |= (((ULONG)PackMode & 3u) << 6);
    KeyBits |= (((ULONG)(MaskLeg1 != FALSE) & 1u) << 8);
    KeyBits |= (((ULONG)(MaskLeg2 != FALSE) & 1u) << 9);
    KeyBits |= (((ULONG)(Spec->UseSt2 != FALSE) & 1u) << 10);
    KeyBits |= ((Shift1 & 31u) << 11);
    KeyBits |= ((Shift2 & 31u) << 16);
    KeyBits |= ((Rot1 & 31u) << 21);
    KeyBits |= ((Rot2 & 31u) << 26);
    Spec->SpecKey = KeyBits;
}

#ifdef PH_HAS_RAWDOG_JIT

//
// Zero-dependency ARM64 RawDog NEON 16-key loop emitter.  Emits specialized
// 4x-unrolled A64/ASIMD loops with inline immediate shift and rotate counts so
// variable-shift vector registers (USHL.4S) and redundant domain masks are
// completely eliminated.
//

FORCEINLINE
VOID
PhNeonEmitWord(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Word
    )
{
    if (Buffer->Count >= Buffer->Capacity) {
        Buffer->Overflow = TRUE;
        return;
    }
    Buffer->Words[Buffer->Count++] = Word;
}

FORCEINLINE
VOID
PhNeonPatchCondBranch19(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG BranchIndex,
    _In_ ULONG TargetIndex
    )
{
    LONG DeltaWords;

    if (Buffer->Overflow != FALSE || BranchIndex >= Buffer->Count) {
        Buffer->Overflow = TRUE;
        return;
    }
    DeltaWords = (LONG)TargetIndex - (LONG)BranchIndex;
    Buffer->Words[BranchIndex] |= (((ULONG)DeltaWords & 0x7FFFFu) << 5);
}

FORCEINLINE
VOID
PhNeonEmitLdrWImm(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Rt,
    _In_ ULONG Rn,
    _In_ ULONG ByteOffset
    )
{
    PhNeonEmitWord(Buffer,
                   0xB9400000u |
                       (((ByteOffset >> 2) & 0xFFFu) << 10) |
                       ((Rn & 31u) << 5) |
                       (Rt & 31u));
}

FORCEINLINE
VOID
PhNeonEmitDup4SFromW(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Rn
    )
{
    PhNeonEmitWord(Buffer,
                   0x4E040C00u | ((Rn & 31u) << 5) | (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitLdpQ(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vt1,
    _In_ ULONG Vt2,
    _In_ ULONG Rn,
    _In_ ULONG Imm16Units
    )
{
    PhNeonEmitWord(Buffer,
                   0xAD400000u |
                       ((Imm16Units & 0x7Fu) << 15) |
                       ((Vt2 & 31u) << 10) |
                       ((Rn & 31u) << 5) |
                       (Vt1 & 31u));
}

FORCEINLINE
VOID
PhNeonEmitStpQ(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vt1,
    _In_ ULONG Vt2,
    _In_ ULONG Rn,
    _In_ ULONG Imm16Units
    )
{
    PhNeonEmitWord(Buffer,
                   0xAD000000u |
                       ((Imm16Units & 0x7Fu) << 15) |
                       ((Vt2 & 31u) << 10) |
                       ((Rn & 31u) << 5) |
                       (Vt1 & 31u));
}

FORCEINLINE
VOID
PhNeonEmitSt2Post4S(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG VtFirst,
    _In_ ULONG Rn
    )
{
    PhNeonEmitWord(Buffer,
                   0x4C9F8800u | ((Rn & 31u) << 5) | (VtFirst & 31u));
}

FORCEINLINE
VOID
PhNeonEmitMul4S(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x4EA09C00u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitUshr4S(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Shift
    )
{
    Shift &= 31u;
    if (Shift == 0u) {
        if (Vd != Vn) {
            PhNeonEmitWord(Buffer,
                           0x4EA01C00u |
                               ((Vn & 31u) << 16) |
                               ((Vn & 31u) << 5) |
                               (Vd & 31u));
        }
        return;
    }
    PhNeonEmitWord(Buffer,
                   0x6F000400u |
                       (((64u - Shift) & 0x3Fu) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitUshr8H(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Shift
    )
{
    Shift &= 15u;
    if (Shift == 0u) {
        return;
    }
    PhNeonEmitWord(Buffer,
                   0x6F000400u |
                       (((32u - Shift) & 0x1Fu) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitShl4S(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Shift
    )
{
    Shift &= 31u;
    if (Shift == 0u) {
        return;
    }
    PhNeonEmitWord(Buffer,
                   0x4F005400u |
                       (((32u + Shift) & 0x3Fu) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitSli4S(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Shift
    )
{
    Shift &= 31u;
    PhNeonEmitWord(Buffer,
                   0x6F005400u |
                       (((32u + Shift) & 0x3Fu) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitEor16B(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x6E201C00u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitOrr16B(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x4EA01C00u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitAnd16B(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x4E201C00u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitAdd4S(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x4EA08400u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitCmeq4S(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x6EA08C00u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitCmeq8H(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x6E608C00u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitTrn18H(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x4E402800u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitTrn28H(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x4E406800u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitRev328H(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn
    )
{
    PhNeonEmitWord(Buffer,
                   0x6E600800u | ((Vn & 31u) << 5) | (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitZip14S(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x4E803800u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitZip24S(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    PhNeonEmitWord(Buffer,
                   0x4E807800u |
                       ((Vm & 31u) << 16) |
                       ((Vn & 31u) << 5) |
                       (Vd & 31u));
}

FORCEINLINE
VOID
PhNeonEmitFastRangePair4S(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ ULONG VLeg1,
    _In_ ULONG VLeg2,
    _In_ ULONG VBank1,
    _In_ ULONG VBank2
    )
{
    //
    // Interleave both legs' widened 32x32->64 multiplies ahead of UZP2 so
    // narrow 2-pipe cores (Cortex-A725) hide UMULL2 latency:
    //   umull  v20.2d, VLeg1.2s, VBank1.2s
    //   umull2 v21.2d, VLeg1.4s, VBank1.4s
    //   umull  v22.2d, VLeg2.2s, VBank2.2s
    //   umull2 v23.2d, VLeg2.4s, VBank2.4s
    //   uzp2   VLeg1.4s, v20.4s, v21.4s
    //   uzp2   VLeg2.4s, v22.4s, v23.4s
    //   add    VLeg2.4s, VLeg2.4s, VBank1.4s
    //

    PhNeonEmitWord(Buffer,
                   0x2EA0C000u | ((VBank1 & 31u) << 16) |
                       ((VLeg1 & 31u) << 5) | 20u);
    PhNeonEmitWord(Buffer,
                   0x6EA0C000u | ((VBank1 & 31u) << 16) |
                       ((VLeg1 & 31u) << 5) | 21u);
    PhNeonEmitWord(Buffer,
                   0x2EA0C000u | ((VBank2 & 31u) << 16) |
                       ((VLeg2 & 31u) << 5) | 22u);
    PhNeonEmitWord(Buffer,
                   0x6EA0C000u | ((VBank2 & 31u) << 16) |
                       ((VLeg2 & 31u) << 5) | 23u);
    PhNeonEmitWord(Buffer,
                   0x4E805800u | (21u << 16) | (20u << 5) | (VLeg1 & 31u));
    PhNeonEmitWord(Buffer,
                   0x4E805800u | (23u << 16) | (22u << 5) | (VLeg2 & 31u));
    PhNeonEmitAdd4S(Buffer, VLeg2, VLeg2, VBank1);
}

//
// Emit a 4x-unrolled 32-bit multiply followed by a 2-instruction immediate
// right-rotate (USHR.4S #Rot + SLI.4S #(32 - Rot)), replacing the 3-op
// variable-register rotate sequence (USHL + USHL + ORR).  When Rot == 0, the
// rotate collapses to a zero-op pass-through directly from MUL.4S.
//

static
VOID
PhNeonEmitMulRotate4x(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_reads_(4) const ULONG *KeyRegs,
    _In_ ULONG SeedReg,
    _In_reads_(4) const ULONG *OutRegs,
    _In_reads_(4) const ULONG *ScratchRegs,
    _In_ ULONG Rot
    )
{
    ULONG Block;

    Rot &= 31u;
    if (Rot == 0u) {
        for (Block = 0; Block < 4; Block++) {
            PhNeonEmitMul4S(Buffer, OutRegs[Block], KeyRegs[Block], SeedReg);
        }
        return;
    }

    for (Block = 0; Block < 4; Block++) {
        PhNeonEmitMul4S(Buffer, ScratchRegs[Block], KeyRegs[Block], SeedReg);
    }
    for (Block = 0; Block < 4; Block++) {
        PhNeonEmitUshr4S(Buffer, OutRegs[Block], ScratchRegs[Block], Rot);
    }
    for (Block = 0; Block < 4; Block++) {
        PhNeonEmitSli4S(Buffer, OutRegs[Block], ScratchRegs[Block], 32u - Rot);
    }
}

static
VOID
PhNeonEmitMulshrolate2Leg4x(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_reads_(4) const ULONG *KeyRegs,
    _In_ ULONG SeedReg,
    _In_reads_(4) const ULONG *OutRegs,
    _In_reads_(4) const ULONG *ScratchRegs,
    _In_ ULONG Rot,
    _In_ ULONG Shift,
    _In_ BOOLEAN DeferHigh16Shift
    )
{
    ULONG Block;

    Rot &= 31u;
    Shift &= 31u;

    if (DeferHigh16Shift != FALSE) {
        //
        // TRN2.8H (plus optional USHR.8H #(Shift - 16)) only consumes bits
        // [31 : Shift] of OutRegs.  When Rot + Shift >= 32, (P >> Rot) <
        // 2^Shift contributes all zeros to bits [31 : Shift], collapsing the
        // 3-op rotate-and-shift sequence into a single SHL.4S #(32 - Rot).
        //

        if (Rot == 0u) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitMul4S(Buffer,
                                OutRegs[Block],
                                KeyRegs[Block],
                                SeedReg);
            }
        } else if ((Rot + Shift) >= 32u) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitMul4S(Buffer,
                                OutRegs[Block],
                                KeyRegs[Block],
                                SeedReg);
            }
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitShl4S(Buffer,
                                OutRegs[Block],
                                OutRegs[Block],
                                32u - Rot);
            }
        } else {
            PhNeonEmitMulRotate4x(Buffer,
                                  KeyRegs,
                                  SeedReg,
                                  OutRegs,
                                  ScratchRegs,
                                  Rot);
        }
        return;
    }

    if (Rot == 0u) {
        for (Block = 0; Block < 4; Block++) {
            PhNeonEmitMul4S(Buffer, OutRegs[Block], KeyRegs[Block], SeedReg);
        }
        if (Shift != 0u) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitUshr4S(Buffer,
                                 OutRegs[Block],
                                 OutRegs[Block],
                                 Shift);
            }
        }
    } else if (Shift != 0u && (Rot + Shift) >= 32u) {
        for (Block = 0; Block < 4; Block++) {
            PhNeonEmitMul4S(Buffer, OutRegs[Block], KeyRegs[Block], SeedReg);
        }
        for (Block = 0; Block < 4; Block++) {
            PhNeonEmitShl4S(Buffer, OutRegs[Block], OutRegs[Block], 32u - Rot);
        }
        for (Block = 0; Block < 4; Block++) {
            PhNeonEmitUshr4S(Buffer, OutRegs[Block], OutRegs[Block], Shift);
        }
    } else {
        PhNeonEmitMulRotate4x(Buffer,
                              KeyRegs,
                              SeedReg,
                              OutRegs,
                              ScratchRegs,
                              Rot);
        if (Shift != 0u) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitUshr4S(Buffer,
                                 OutRegs[Block],
                                 OutRegs[Block],
                                 Shift);
            }
        }
    }
}

static
VOID
PhNeonEmitKernel(
    _Inout_ PPH_NEON_EMIT_BUFFER Buffer,
    _In_ PCPH_NEON_EMIT_SPEC Spec
    )
{
    static const ULONG KeyRegs[4] = { 0u, 1u, 2u, 3u };
    static const ULONG Leg1Regs[4] = { 4u, 6u, 16u, 18u };
    static const ULONG Leg2Regs[4] = { 5u, 7u, 17u, 19u };
    static const ULONG ScratchRegs[4] = { 20u, 21u, 22u, 23u };
    ULONG CbzZeroPatch;
    ULONG LoopTopIndex;
    ULONG CollisionPatch;
    ULONG BackBranchIndex;
    ULONG DoneZeroIndex;
    ULONG CollisionExitIndex;
    ULONG Block;
    BOOLEAN DeferFinalShift;
    BOOLEAN HasSeed4;
    BOOLEAN HasSeed5;
    BOOLEAN HasMaskParam;
    BOOLEAN HasBipartiteParam;

    CollisionPatch = 0xFFFFFFFFu;
    DeferFinalShift = (
        Spec->Layout != PhNeonLayoutFastRange &&
        (Spec->PackMode == PhNeonPackTrn2Eq16 ||
         Spec->PackMode == PhNeonPackTrn2Gt16)
    );
    HasSeed4 = (
        Spec->Variant == PhNeonMulshrolate4RX ||
        Spec->Variant == PhNeonMultiplyXorShiftMultiplyRX
    );
    HasSeed5 = HasSeed4;
    HasMaskParam = (
        Spec->Layout == PhNeonLayoutFastRange ||
        Spec->MaskLeg1 != FALSE ||
        Spec->MaskLeg2 != FALSE
    );
    HasBipartiteParam = (Spec->Layout != PhNeonLayoutClassicPow2);

    //
    // cbz w2, DoneZero
    //

    CbzZeroPatch = Buffer->Count;
    PhNeonEmitWord(Buffer, 0x34000002u);

    //
    // Broadcast runtime seeds and masks from Params (x3) into v26..v31.
    //

    PhNeonEmitLdrWImm(Buffer, 4u, 3u, 0u);
    PhNeonEmitDup4SFromW(Buffer, 26u, 4u);
    PhNeonEmitLdrWImm(Buffer, 4u, 3u, 4u);
    PhNeonEmitDup4SFromW(Buffer, 27u, 4u);
    if (HasSeed4 != FALSE) {
        PhNeonEmitLdrWImm(Buffer, 4u, 3u, 8u);
        PhNeonEmitDup4SFromW(Buffer, 28u, 4u);
    }
    if (HasSeed5 != FALSE) {
        PhNeonEmitLdrWImm(Buffer, 4u, 3u, 12u);
        PhNeonEmitDup4SFromW(Buffer, 29u, 4u);
    }
    if (HasMaskParam != FALSE) {
        PhNeonEmitLdrWImm(Buffer, 4u, 3u, 16u);
        PhNeonEmitDup4SFromW(Buffer, 30u, 4u);
    }
    if (HasBipartiteParam != FALSE) {
        PhNeonEmitLdrWImm(Buffer, 4u, 3u, 20u);
        PhNeonEmitDup4SFromW(Buffer, 31u, 4u);
    }

    //
    // Initialize the completed-block counter (mov w10, #0) and pad LoopTop to
    // a 64-byte cacheline boundary so the hot 16-key loop starts cleanly on an
    // I-cache / decoded-MOP fetch boundary.
    //

    PhNeonEmitWord(Buffer, 0x5280000Au);
    while (!Buffer->Overflow && (Buffer->Count & 15u) != 0u) {
        PhNeonEmitWord(Buffer, 0xD503201Fu);
    }

    LoopTopIndex = Buffer->Count;

    //
    // Load 16 keys (64 bytes):
    //   ldp q0, q1, [x0, #0]
    //   ldp q2, q3, [x0, #32]
    //   add x0, x0, #64
    //

    PhNeonEmitLdpQ(Buffer, 0u, 1u, 0u, 0u);
    PhNeonEmitLdpQ(Buffer, 2u, 3u, 0u, 2u);
    PhNeonEmitWord(Buffer, 0x91010000u);

    //
    // Hash 16 keys across Leg1Regs (v4, v6, v16, v18) and Leg2Regs
    // (v5, v7, v17, v19).
    //

    if (Spec->Variant == PhNeonXorShiftMultiplyRX) {
        if (Spec->Rot1 == Spec->Rot2 && Spec->Rot1 != 0u) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitUshr4S(Buffer,
                                 ScratchRegs[Block],
                                 KeyRegs[Block],
                                 Spec->Rot1);
            }
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitEor16B(Buffer,
                                 ScratchRegs[Block],
                                 KeyRegs[Block],
                                 ScratchRegs[Block]);
            }
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitMul4S(Buffer,
                                Leg1Regs[Block],
                                ScratchRegs[Block],
                                26u);
                PhNeonEmitMul4S(Buffer,
                                Leg2Regs[Block],
                                ScratchRegs[Block],
                                27u);
            }
        } else {
            if (Spec->Rot1 == 0u) {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitEor16B(Buffer,
                                     Leg1Regs[Block],
                                     Leg1Regs[Block],
                                     Leg1Regs[Block]);
                }
            } else {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitUshr4S(Buffer,
                                     ScratchRegs[Block],
                                     KeyRegs[Block],
                                     Spec->Rot1);
                }
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitEor16B(Buffer,
                                     Leg1Regs[Block],
                                     KeyRegs[Block],
                                     ScratchRegs[Block]);
                }
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitMul4S(Buffer,
                                    Leg1Regs[Block],
                                    Leg1Regs[Block],
                                    26u);
                }
            }

            if (Spec->Rot2 == 0u) {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitEor16B(Buffer,
                                     Leg2Regs[Block],
                                     Leg2Regs[Block],
                                     Leg2Regs[Block]);
                }
            } else {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitUshr4S(Buffer,
                                     ScratchRegs[Block],
                                     KeyRegs[Block],
                                     Spec->Rot2);
                }
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitEor16B(Buffer,
                                     Leg2Regs[Block],
                                     KeyRegs[Block],
                                     ScratchRegs[Block]);
                }
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitMul4S(Buffer,
                                    Leg2Regs[Block],
                                    Leg2Regs[Block],
                                    27u);
                }
            }
        }

        if (Spec->Layout != PhNeonLayoutFastRange &&
            DeferFinalShift == FALSE &&
            Spec->Shift1 != 0u) {
            if (Spec->Rot1 != 0u) {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitUshr4S(Buffer,
                                     Leg1Regs[Block],
                                     Leg1Regs[Block],
                                     Spec->Shift1);
                }
            }
            if (Spec->Rot2 != 0u) {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitUshr4S(Buffer,
                                     Leg2Regs[Block],
                                     Leg2Regs[Block],
                                     Spec->Shift2);
                }
            }
        }
    } else if (Spec->Variant == PhNeonMulshrolate2RX &&
               Spec->Layout != PhNeonLayoutFastRange) {
        PhNeonEmitMulshrolate2Leg4x(Buffer,
                                    KeyRegs,
                                    26u,
                                    Leg1Regs,
                                    ScratchRegs,
                                    Spec->Rot1,
                                    Spec->Shift1,
                                    DeferFinalShift);
        PhNeonEmitMulshrolate2Leg4x(Buffer,
                                    KeyRegs,
                                    27u,
                                    Leg2Regs,
                                    ScratchRegs,
                                    Spec->Rot2,
                                    Spec->Shift2,
                                    DeferFinalShift);
    } else if (Spec->Variant == PhNeonMulshrolate4RX ||
               Spec->Variant == PhNeonMulshrolate2RX ||
               (Spec->Variant == PhNeonMultiplyShiftR &&
                Spec->Layout == PhNeonLayoutFastRange)) {
        PhNeonEmitMulRotate4x(Buffer,
                              KeyRegs,
                              26u,
                              Leg1Regs,
                              ScratchRegs,
                              Spec->Rot1);
        PhNeonEmitMulRotate4x(Buffer,
                              KeyRegs,
                              27u,
                              Leg2Regs,
                              ScratchRegs,
                              Spec->Rot2);
        if (Spec->Variant == PhNeonMulshrolate4RX) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitMul4S(Buffer, Leg1Regs[Block], Leg1Regs[Block], 28u);
                PhNeonEmitMul4S(Buffer, Leg2Regs[Block], Leg2Regs[Block], 29u);
            }
            if (Spec->Layout != PhNeonLayoutFastRange &&
                DeferFinalShift == FALSE &&
                Spec->Shift1 != 0u) {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitUshr4S(Buffer,
                                     Leg1Regs[Block],
                                     Leg1Regs[Block],
                                     Spec->Shift1);
                    PhNeonEmitUshr4S(Buffer,
                                     Leg2Regs[Block],
                                     Leg2Regs[Block],
                                     Spec->Shift2);
                }
            }
        }
    } else if (Spec->Variant == PhNeonMultiplyXorShiftMultiplyRX) {
        if (Spec->Rot1 == 0u) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitEor16B(Buffer,
                                 Leg1Regs[Block],
                                 Leg1Regs[Block],
                                 Leg1Regs[Block]);
            }
        } else {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitMul4S(Buffer, Leg1Regs[Block], KeyRegs[Block], 26u);
            }
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitUshr4S(Buffer,
                                 ScratchRegs[Block],
                                 Leg1Regs[Block],
                                 Spec->Rot1);
            }
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitEor16B(Buffer,
                                 Leg1Regs[Block],
                                 Leg1Regs[Block],
                                 ScratchRegs[Block]);
            }
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitMul4S(Buffer, Leg1Regs[Block], Leg1Regs[Block], 28u);
            }
            if (Spec->Layout != PhNeonLayoutFastRange &&
                DeferFinalShift == FALSE &&
                Spec->Shift1 != 0u) {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitUshr4S(Buffer,
                                     Leg1Regs[Block],
                                     Leg1Regs[Block],
                                     Spec->Shift1);
                }
            }
        }

        if (Spec->Rot2 == 0u) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitEor16B(Buffer,
                                 Leg2Regs[Block],
                                 Leg2Regs[Block],
                                 Leg2Regs[Block]);
            }
        } else {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitMul4S(Buffer, Leg2Regs[Block], KeyRegs[Block], 27u);
            }
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitUshr4S(Buffer,
                                 ScratchRegs[Block],
                                 Leg2Regs[Block],
                                 Spec->Rot2);
            }
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitEor16B(Buffer,
                                 Leg2Regs[Block],
                                 Leg2Regs[Block],
                                 ScratchRegs[Block]);
            }
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitMul4S(Buffer, Leg2Regs[Block], Leg2Regs[Block], 29u);
            }
            if (Spec->Layout != PhNeonLayoutFastRange &&
                DeferFinalShift == FALSE &&
                Spec->Shift2 != 0u) {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitUshr4S(Buffer,
                                     Leg2Regs[Block],
                                     Leg2Regs[Block],
                                     Spec->Shift2);
                }
            }
        }
    } else {
        //
        // MultiplyShiftR (non-FastRange) and MultiplyShiftRX.
        //

        for (Block = 0; Block < 4; Block++) {
            PhNeonEmitMul4S(Buffer, Leg1Regs[Block], KeyRegs[Block], 26u);
            PhNeonEmitMul4S(Buffer, Leg2Regs[Block], KeyRegs[Block], 27u);
        }
        if (Spec->Layout != PhNeonLayoutFastRange &&
            DeferFinalShift == FALSE) {
            if (Spec->Shift1 != 0u) {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitUshr4S(Buffer,
                                     Leg1Regs[Block],
                                     Leg1Regs[Block],
                                     Spec->Shift1);
                }
            }
            if (Spec->Shift2 != 0u) {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitUshr4S(Buffer,
                                     Leg2Regs[Block],
                                     Leg2Regs[Block],
                                     Spec->Shift2);
                }
            }
        }
    }

    //
    // Apply domain reduction, batched 16-key self-loop collision detection,
    // and pair packing/stores.  On ClassicPow2 graphs, equality masks across
    // all four vectors (16 keys) are OR-accumulated and reduced once via
    // SHRN.4H / XTN.4H + FMOV strictly prior to storing output pairs (cutting
    // per-vector UMAXV + FMOV horizontal stalls by 4x).  Exiting before the
    // stores leaves output memory untouched past the start of the colliding
    // 16-key block so the caller's scalar tail replays from that block
    // boundary and reproduces exact first-collision prefix pairs.
    //

    if (Spec->Layout == PhNeonLayoutFastRange) {
        for (Block = 0; Block < 4; Block++) {
            PhNeonEmitFastRangePair4S(Buffer,
                                      Leg1Regs[Block],
                                      Leg2Regs[Block],
                                      31u,
                                      30u);
        }
        if (Spec->Assigned16 != FALSE) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitTrn18H(Buffer,
                                 Leg1Regs[Block],
                                 Leg1Regs[Block],
                                 Leg2Regs[Block]);
            }
            PhNeonEmitStpQ(Buffer, Leg1Regs[0], Leg1Regs[1], 1u, 0u);
            PhNeonEmitStpQ(Buffer, Leg1Regs[2], Leg1Regs[3], 1u, 2u);
            PhNeonEmitWord(Buffer, 0x91010021u);
        }
    } else if (Spec->Layout == PhNeonLayoutBipartite) {
        if (Spec->MaskLeg1 != FALSE) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitAnd16B(Buffer, Leg1Regs[Block], Leg1Regs[Block], 30u);
            }
        }
        if (Spec->MaskLeg2 != FALSE) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitAnd16B(Buffer, Leg2Regs[Block], Leg2Regs[Block], 30u);
            }
        }
        for (Block = 0; Block < 4; Block++) {
            PhNeonEmitAdd4S(Buffer, Leg2Regs[Block], Leg2Regs[Block], 31u);
        }
        if (Spec->Assigned16 != FALSE) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitTrn18H(Buffer,
                                 Leg1Regs[Block],
                                 Leg1Regs[Block],
                                 Leg2Regs[Block]);
            }
            PhNeonEmitStpQ(Buffer, Leg1Regs[0], Leg1Regs[1], 1u, 0u);
            PhNeonEmitStpQ(Buffer, Leg1Regs[2], Leg1Regs[3], 1u, 2u);
            PhNeonEmitWord(Buffer, 0x91010021u);
        }
    } else if (Spec->Assigned16 != FALSE) {
        if (Spec->PackMode == PhNeonPackTrn2Eq16) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitCmeq8H(Buffer,
                                 ScratchRegs[Block],
                                 Leg1Regs[Block],
                                 Leg2Regs[Block]);
            }
            PhNeonEmitOrr16B(Buffer, 20u, 20u, 21u);
            PhNeonEmitOrr16B(Buffer, 22u, 22u, 23u);
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitTrn28H(Buffer,
                                 Leg1Regs[Block],
                                 Leg1Regs[Block],
                                 Leg2Regs[Block]);
            }
            PhNeonEmitOrr16B(Buffer, 20u, 20u, 22u);

            //
            // shrn v24.4h, v20.4s, #16
            // fmov x4, d24
            // cbnz x4, CollisionExit
            //

            PhNeonEmitWord(Buffer, 0x0F108400u | (20u << 5) | 24u);
            PhNeonEmitWord(Buffer, 0x9E660000u | (24u << 5) | 4u);
            CollisionPatch = Buffer->Count;
            PhNeonEmitWord(Buffer, 0xB5000004u);
        } else {
            if (Spec->PackMode == PhNeonPackTrn2Gt16) {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitTrn28H(Buffer,
                                     Leg1Regs[Block],
                                     Leg1Regs[Block],
                                     Leg2Regs[Block]);
                }
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitUshr8H(Buffer,
                                     Leg1Regs[Block],
                                     Leg1Regs[Block],
                                     Spec->Shift1 - 16u);
                }
            } else {
                for (Block = 0; Block < 4; Block++) {
                    PhNeonEmitTrn18H(Buffer,
                                     Leg1Regs[Block],
                                     Leg1Regs[Block],
                                     Leg2Regs[Block]);
                }
                if (Spec->MaskLeg2 != FALSE) {
                    for (Block = 0; Block < 4; Block++) {
                        PhNeonEmitAnd16B(Buffer,
                                         Leg1Regs[Block],
                                         Leg1Regs[Block],
                                         30u);
                    }
                }
            }

            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitRev328H(Buffer, ScratchRegs[Block], Leg1Regs[Block]);
            }
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitCmeq4S(Buffer,
                                 ScratchRegs[Block],
                                 Leg1Regs[Block],
                                 ScratchRegs[Block]);
            }
            PhNeonEmitOrr16B(Buffer, 20u, 20u, 21u);
            PhNeonEmitOrr16B(Buffer, 22u, 22u, 23u);
            PhNeonEmitOrr16B(Buffer, 20u, 20u, 22u);

            //
            // xtn v24.4h, v20.4s
            // fmov x4, d24
            // cbnz x4, CollisionExit
            //

            PhNeonEmitWord(Buffer, 0x0E612800u | (20u << 5) | 24u);
            PhNeonEmitWord(Buffer, 0x9E660000u | (24u << 5) | 4u);
            CollisionPatch = Buffer->Count;
            PhNeonEmitWord(Buffer, 0xB5000004u);
        }

        PhNeonEmitStpQ(Buffer, Leg1Regs[0], Leg1Regs[1], 1u, 0u);
        PhNeonEmitStpQ(Buffer, Leg1Regs[2], Leg1Regs[3], 1u, 2u);
        PhNeonEmitWord(Buffer, 0x91010021u);
    } else {
        //
        // ClassicPow2 Assigned32.
        //

        if (Spec->MaskLeg1 != FALSE) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitAnd16B(Buffer, Leg1Regs[Block], Leg1Regs[Block], 30u);
            }
        }
        if (Spec->MaskLeg2 != FALSE) {
            for (Block = 0; Block < 4; Block++) {
                PhNeonEmitAnd16B(Buffer, Leg2Regs[Block], Leg2Regs[Block], 30u);
            }
        }
        for (Block = 0; Block < 4; Block++) {
            PhNeonEmitCmeq4S(Buffer,
                             ScratchRegs[Block],
                             Leg1Regs[Block],
                             Leg2Regs[Block]);
        }
        PhNeonEmitOrr16B(Buffer, 20u, 20u, 21u);
        PhNeonEmitOrr16B(Buffer, 22u, 22u, 23u);
        PhNeonEmitOrr16B(Buffer, 20u, 20u, 22u);
        PhNeonEmitWord(Buffer, 0x0E612800u | (20u << 5) | 24u);
        PhNeonEmitWord(Buffer, 0x9E660000u | (24u << 5) | 4u);
        CollisionPatch = Buffer->Count;
        PhNeonEmitWord(Buffer, 0xB5000004u);
    }

    if (Spec->Assigned16 == FALSE) {
        if (Spec->UseSt2 != FALSE) {
            PhNeonEmitSt2Post4S(Buffer, Leg1Regs[0], 1u);
            PhNeonEmitSt2Post4S(Buffer, Leg1Regs[1], 1u);
            PhNeonEmitSt2Post4S(Buffer, Leg1Regs[2], 1u);
            PhNeonEmitSt2Post4S(Buffer, Leg1Regs[3], 1u);
        } else {
            PhNeonEmitZip14S(Buffer, 20u, Leg1Regs[0], Leg2Regs[0]);
            PhNeonEmitZip24S(Buffer, 21u, Leg1Regs[0], Leg2Regs[0]);
            PhNeonEmitZip14S(Buffer, 22u, Leg1Regs[1], Leg2Regs[1]);
            PhNeonEmitZip24S(Buffer, 23u, Leg1Regs[1], Leg2Regs[1]);
            PhNeonEmitStpQ(Buffer, 20u, 21u, 1u, 0u);
            PhNeonEmitStpQ(Buffer, 22u, 23u, 1u, 2u);
            PhNeonEmitZip14S(Buffer, 20u, Leg1Regs[2], Leg2Regs[2]);
            PhNeonEmitZip24S(Buffer, 21u, Leg1Regs[2], Leg2Regs[2]);
            PhNeonEmitZip14S(Buffer, 22u, Leg1Regs[3], Leg2Regs[3]);
            PhNeonEmitZip24S(Buffer, 23u, Leg1Regs[3], Leg2Regs[3]);
            PhNeonEmitStpQ(Buffer, 20u, 21u, 1u, 4u);
            PhNeonEmitStpQ(Buffer, 22u, 23u, 1u, 6u);
            PhNeonEmitWord(Buffer, 0x91020021u);
        }
    }

    //
    // add w10, w10, #1
    // cmp w10, w2
    // b.lo LoopTop
    //

    PhNeonEmitWord(Buffer, 0x1100054Au);
    PhNeonEmitWord(Buffer, 0x6B02015Fu);
    BackBranchIndex = Buffer->Count;
    PhNeonEmitWord(Buffer, 0x54000003u);
    PhNeonPatchCondBranch19(Buffer, BackBranchIndex, LoopTopIndex);

    //
    // CollisionExit / NormalDone:
    //   mov w0, w10
    //   ret
    //

    CollisionExitIndex = Buffer->Count;
    if (CollisionPatch != 0xFFFFFFFFu) {
        PhNeonPatchCondBranch19(Buffer, CollisionPatch, CollisionExitIndex);
    }
    PhNeonEmitWord(Buffer, 0x2A0A03E0u);
    PhNeonEmitWord(Buffer, 0xD65F03C0u);

    //
    // DoneZero:
    //   mov w0, #0
    //   ret
    //

    DoneZeroIndex = Buffer->Count;
    PhNeonPatchCondBranch19(Buffer, CbzZeroPatch, DoneZeroIndex);
    PhNeonEmitWord(Buffer, 0x52800000u);
    PhNeonEmitWord(Buffer, 0xD65F03C0u);
}

//
// Retry at most one older cache per graph rundown.  Append failures at
// the tail so one persistent error cannot starve other retired caches.
// At module unload take the entire list without waiting for the lock.
//

static SRWLOCK PhNeonRetiredLock = SRWLOCK_INIT;
static PPH_NEON_RAWDOG_CACHE PhNeonRetiredHead;
static PPH_NEON_RAWDOG_CACHE PhNeonRetiredTail;

static
PPH_NEON_RAWDOG_CACHE
PhNeonTakeRetiredCaches(
    _In_ BOOLEAN DrainAll
    )
{
    PPH_NEON_RAWDOG_CACHE Head;

    if (!TryAcquireSRWLockExclusive(&PhNeonRetiredLock)) {
        return NULL;
    }
    Head = PhNeonRetiredHead;
    if (DrainAll || Head == PhNeonRetiredTail) {
        PhNeonRetiredHead = NULL;
        PhNeonRetiredTail = NULL;
    } else {
        PhNeonRetiredHead = Head->Next;
        Head->Next = NULL;
    }
    ReleaseSRWLockExclusive(&PhNeonRetiredLock);
    return Head;
}

//
// A nonzero size denotes an owned mapping, even at address zero.  Retain
// ownership on failure so graph rundown can retry both sides of a rollover.
//

static
BOOLEAN
PhNeonReleaseArena(
    _Inout_ PPH_NEON_ARENA Arena
    )
{
    if (Arena->Bytes == 0) {
        return TRUE;
    }

#if defined(PH_WINDOWS)
    if (!VirtualFree(Arena->Base, 0, MEM_RELEASE)) {
        return FALSE;
    }
#else
    if (munmap(Arena->Base, Arena->Bytes) != 0) {
        return FALSE;
    }
#endif

    Arena->Base = NULL;
    Arena->Bytes = 0;
    return TRUE;
}

static
BOOLEAN
PhNeonRundownArena(
    _Inout_ PPH_NEON_ARENA Arena,
    _In_ BOOLEAN ReportFailure
    )
{
    ULONG Attempt;

    for (Attempt = 0; Attempt < 2; Attempt++) {
        if (PhNeonReleaseArena(Arena)) {
            return TRUE;
        }
    }
    if (ReportFailure) {
#if defined(PH_WINDOWS)
        SYS_ERROR(VirtualFree);
#else
        PH_ERROR(munmap, errno);
#endif
    }
    return FALSE;
}

static
VOID
PhNeonFreeCache(
    _In_ PPH_NEON_RAWDOG_CACHE Cache
    )
{
#if defined(PH_WINDOWS)
    HeapFree(GetProcessHeap(), 0, Cache);
#else
    free(Cache);
#endif
}

//
// Make one last nonblocking pass at module unload.  Under the Windows
// loader lock, avoid diagnostics and leave process exit to the OS.
//

#if defined(PH_WINDOWS)
_Use_decl_annotations_
#else
static
__attribute__((destructor))
#endif
VOID
GraphDrainNeonCaches(
    VOID
    )
{
    PPH_NEON_RAWDOG_CACHE Cache;
    PPH_NEON_RAWDOG_CACHE Next;

    for (Cache = PhNeonTakeRetiredCaches(TRUE); Cache; Cache = Next) {
        Next = Cache->Next;
        PhNeonRundownArena(&Cache->Pending, FALSE);
        PhNeonRundownArena(&Cache->Arena, FALSE);
        PhNeonFreeCache(Cache);
    }
}

#endif // PH_HAS_RAWDOG_JIT

_Use_decl_annotations_
VOID
GraphReleaseNeonCache(
    PGRAPH Graph
    )
{
#ifdef PH_HAS_RAWDOG_JIT
    PPH_NEON_RAWDOG_CACHE Cache;
    PPH_NEON_RAWDOG_CACHE Next;
    BOOLEAN ReportFailure;
    BOOLEAN Released;

    Next = PhNeonTakeRetiredCaches(FALSE);
    Cache = Graph->NeonCache;
    ReportFailure = (Cache != NULL);
    if (Cache != NULL) {
        Graph->NeonCache = NULL;
        Cache->Next = Next;
        Next = Cache;
    }

    while (Next != NULL) {
        Cache = Next;
        Next = Cache->Next;
        Released = PhNeonRundownArena(&Cache->Pending, ReportFailure);
        if (PhNeonRundownArena(&Cache->Arena, ReportFailure) && Released) {
            PhNeonFreeCache(Cache);
        } else {
            Cache->Next = NULL;
            AcquireSRWLockExclusive(&PhNeonRetiredLock);
            if (PhNeonRetiredTail != NULL) {
                PhNeonRetiredTail->Next = Cache;
            } else {
                PhNeonRetiredHead = Cache;
            }
            PhNeonRetiredTail = Cache;
            ReleaseSRWLockExclusive(&PhNeonRetiredLock);
        }
        ReportFailure = FALSE;
    }
#else
    (VOID)Graph;
#endif
}

#ifdef PH_HAS_RAWDOG_JIT

//
// Reserve a 64-page PROT_NONE / PAGE_NOACCESS arena per graph and commit
// fresh pages monotonically across slots 0..63.
//
// Microarchitectural hazard on ARM Cortex-X925: evicting an executed PROT_EXEC
// page via munmap from a small slot cache and immediately recycling that same
// virtual address for newly emitted machine code via mmap(RW) -> mprotect(RX)
// triggers a 3.2x-5.7x MOP-cache / I-cache penalty on the recycled virtual
// address (~0.23 ns/key degrading to ~1.34 ns/key, whereas fresh virtual
// addresses sustain ~10.9 Gkeys/s / ~0.092 ns/key).  To guarantee that newly
// emitted loops never alias a just-executed virtual address on arena rollover,
// we reserve the new 64-page virtual range (NewArena) BEFORE unmapping the
// previous arena (OldArena).
//

static
BOOLEAN
PhNeonEnsureArenaSlot(
    _Inout_ PPH_NEON_RAWDOG_CACHE Cache
    )
{
    SIZE_T PageBytes;
    SIZE_T ArenaBytes;
    PBYTE NewArena;

    if (Cache->Arena.Base != NULL &&
        Cache->UsedSlots < PH_NEON_RAWDOG_CACHE_SLOTS) {
        return TRUE;
    }

    PageBytes = Cache->PageBytes;
    if (PageBytes == 0) {
#if defined(PH_WINDOWS)
        SYSTEM_INFO SystemInfo;

        GetSystemInfo(&SystemInfo);
        PageBytes = (SystemInfo.dwPageSize >= PAGE_SIZE)
            ? (SIZE_T)SystemInfo.dwPageSize
            : (SIZE_T)PAGE_SIZE;
#else
        long SysPage;

        SysPage = sysconf(_SC_PAGESIZE);
        PageBytes = (SysPage > 0) ? (SIZE_T)SysPage : (SIZE_T)PAGE_SIZE;
#endif
        Cache->PageBytes = PageBytes;
    }

    ArenaBytes = PageBytes * (SIZE_T)PH_NEON_RAWDOG_CACHE_SLOTS;

#if defined(PH_WINDOWS)
    NewArena = (PBYTE)VirtualAlloc(NULL,
                                   ArenaBytes,
                                   MEM_RESERVE,
                                   PAGE_NOACCESS);
    if (NewArena == NULL) {
        return FALSE;
    }
#else
    NewArena = (PBYTE)mmap(NULL,
                           ArenaBytes,
                           PROT_NONE,
                           MAP_PRIVATE | MAP_ANONYMOUS,
                           -1,
                           0);
    if (NewArena == MAP_FAILED) {
        return FALSE;
    }
#endif

    //
    // A successful POSIX mapping at zero cannot serve as a C buffer.
    // If retiring the old arena fails, preserve its kernels and discard
    // the replacement.  The caller disables further emission on failure.
    //

    Cache->Pending.Base = NewArena;
    Cache->Pending.Bytes = ArenaBytes;
    if (NewArena == NULL || !PhNeonReleaseArena(&Cache->Arena)) {
        PhNeonReleaseArena(&Cache->Pending);
        return FALSE;
    }
    Cache->Arena = Cache->Pending;
    Cache->Pending.Base = NULL;
    Cache->Pending.Bytes = 0;
    Cache->UsedSlots = 0;
    return TRUE;
}

static
PPH_NEON_RAWDOG_KERNEL
PhNeonMaterializeArenaKernel(
    _Inout_ PPH_NEON_RAWDOG_CACHE Cache,
    _In_ const PH_NEON_EMIT_BUFFER *Buffer
    )
{
    SIZE_T CodeBytes;
    SIZE_T PageBytes;
    PBYTE Slice;
    PBYTE Entry;

    if (Buffer->Overflow != FALSE || Buffer->Count == 0u) {
        return NULL;
    }
    if (!PhNeonEnsureArenaSlot(Cache)) {
        return NULL;
    }

    PageBytes = Cache->PageBytes;
    CodeBytes = (SIZE_T)Buffer->Count * sizeof(ULONG);

    //
    // Clang's indirect call sanitizer reads the two words preceding a
    // function.  Leave a zeroed prefix even on the first page and preserve
    // 64-byte alignment for the loop.
    //

    if (PageBytes < 64u || CodeBytes > PageBytes - 64u) {
        return NULL;
    }

    Slice = Cache->Arena.Base + ((SIZE_T)Cache->UsedSlots * PageBytes);
    Entry = Slice + 64u;

#if defined(PH_WINDOWS)
    {
        DWORD OldProtect;

        if (VirtualAlloc(Slice,
                         PageBytes,
                         MEM_COMMIT,
                         PAGE_READWRITE) == NULL) {
            return NULL;
        }
        memcpy(Entry, Buffer->Words, CodeBytes);
        OldProtect = 0;
        if (!VirtualProtect(Slice,
                            PageBytes,
                            PAGE_EXECUTE_READ,
                            &OldProtect)) {
            goto Discard;
        }
        if (!FlushInstructionCache(GetCurrentProcess(), Entry, CodeBytes)) {
            goto Discard;
        }
    }
#else
    if (mprotect(Slice, PageBytes, PROT_READ | PROT_WRITE) != 0) {
        return NULL;
    }
    memcpy(Entry, Buffer->Words, CodeBytes);
    if (mprotect(Slice, PageBytes, PROT_READ | PROT_EXEC) != 0) {
        goto Discard;
    }
    __builtin___clear_cache((char *)Entry, (char *)Entry + CodeBytes);
#endif

    return (PPH_NEON_RAWDOG_KERNEL)(ULONG_PTR)Entry;

Discard:
    //
    // Never publish a partially initialized page or reuse its address.
    // Keep ownership for rundown if the OS rejects the release.
    //

    if (PhNeonReleaseArena(&Cache->Arena)) {
        Cache->UsedSlots = 0;
    }
    return NULL;
}

static
PPH_NEON_RAWDOG_KERNEL
PhNeonLookupOrEmitRawDogKernel(
    _Inout_ PGRAPH Graph,
    _In_ PCPH_NEON_EMIT_SPEC Spec,
    _In_ ULONG NumberOfKeys,
    _In_ BOOLEAN ForceEmit
    )
{
    PPH_NEON_RAWDOG_CACHE Cache;
    ULONG Index;
    ULONG SlotIndex;
    ULONG Words[PH_NEON_RAWDOG_MAX_WORDS];
    PH_NEON_EMIT_BUFFER Buffer;
    PPH_NEON_RAWDOG_KERNEL Kernel;
#if !defined(PH_WINDOWS)
    //
    // Clang can elide an ordinary errno save and restore around its
    // calloc builtin.  Keep the snapshot observable on the cold path.
    //

    volatile int SavedErrno;
#endif

    Cache = Graph->NeonCache;
    if (Cache == NULL) {
#if defined(PH_WINDOWS)
        Cache = (PPH_NEON_RAWDOG_CACHE)HeapAlloc(GetProcessHeap(),
                                                 HEAP_ZERO_MEMORY,
                                                 sizeof(*Cache));
#else
        SavedErrno = errno;
        Cache = (PPH_NEON_RAWDOG_CACHE)calloc(1, sizeof(*Cache));
        errno = SavedErrno;
#endif
        if (Cache == NULL) {
            return NULL;
        }
        Graph->NeonCache = Cache;
    }

    for (Index = 0; Index < Cache->UsedSlots; Index++) {
        if (Cache->Slots[Index].SpecKey == Spec->SpecKey &&
            Cache->Slots[Index].Kernel != NULL) {
            return Cache->Slots[Index].Kernel;
        }
    }

    if (Cache->Disabled != FALSE) {
        return NULL;
    }

    if (ForceEmit == FALSE &&
        NumberOfKeys < PH_NEON_RAWDOG_IMMEDIATE_THRESHOLD &&
        Cache->LastCandidateKey != Spec->SpecKey) {

        //
        // Avoid page-permission and I-cache invalidation syscalls on one-shot
        // random-seed CHM solving attempts for small tables.  Remember the
        // most recent uncached signature and emit on a consecutive match.
        // Cache hits leave the candidate alone.  Larger tables amortize
        // emission on the first call.
        //

        Cache->LastCandidateKey = Spec->SpecKey;
        return NULL;
    }

    Buffer.Words = Words;
    Buffer.Count = 0;
    Buffer.Capacity = PH_NEON_RAWDOG_MAX_WORDS;
    Buffer.Overflow = FALSE;
    PhNeonEmitKernel(&Buffer, Spec);

    //
    // Preserve errno across the entire speculative mapping attempt,
    // including cleanup if either protection or rollover fails.
    //

#if !defined(PH_WINDOWS)
    SavedErrno = errno;
#endif
    Kernel = PhNeonMaterializeArenaKernel(Cache, &Buffer);
#if !defined(PH_WINDOWS)
    errno = SavedErrno;
#endif
    if (Kernel == NULL) {
        Cache->Disabled = TRUE;
        return NULL;
    }

    SlotIndex = Cache->UsedSlots++;
    Cache->Slots[SlotIndex].SpecKey = Spec->SpecKey;
    Cache->Slots[SlotIndex].Kernel = Kernel;
    return Kernel;
}

#endif // PH_HAS_RAWDOG_JIT

//
// Static AOT 4x-unrolled immediate-shift specialization for MultiplyShiftRX
// across all 32 compile-time shift counts (0..31).
//

#define PH_NEON_SHR_ZERO(Vec, Shift) (Vec)
#define PH_NEON_SHR_IMM(Vec, Shift) vshrq_n_u32((Vec), (Shift))

#define PH_NEON_MSRX_CLASSIC16_LOW_CASE(Shift, ShrMacro)                      \
    case (Shift):                                                             \
        for (; Edge < VectorEnd16; Edge += 16) {                              \
            uint32x4_t K0;                                                    \
            uint32x4_t K1;                                                    \
            uint32x4_t K2;                                                    \
            uint32x4_t K3;                                                    \
            uint32x4_t P0;                                                    \
            uint32x4_t P1;                                                    \
            uint32x4_t P2;                                                    \
            uint32x4_t P3;                                                    \
            uint32x4_t Eq;                                                    \
                                                                              \
            K0 = vld1q_u32((const uint32_t *)&Keys[Edge]);                    \
            K1 = vld1q_u32((const uint32_t *)&Keys[Edge + 4]);                \
            K2 = vld1q_u32((const uint32_t *)&Keys[Edge + 8]);                \
            K3 = vld1q_u32((const uint32_t *)&Keys[Edge + 12]);               \
            P0 = PhNeonPackLow16Pairs(                                        \
                ShrMacro(vmulq_u32(K0, Seed1Vec), (Shift)),                   \
                ShrMacro(vmulq_u32(K0, Seed2Vec), (Shift)));                  \
            P1 = PhNeonPackLow16Pairs(                                        \
                ShrMacro(vmulq_u32(K1, Seed1Vec), (Shift)),                   \
                ShrMacro(vmulq_u32(K1, Seed2Vec), (Shift)));                  \
            P2 = PhNeonPackLow16Pairs(                                        \
                ShrMacro(vmulq_u32(K2, Seed1Vec), (Shift)),                   \
                ShrMacro(vmulq_u32(K2, Seed2Vec), (Shift)));                  \
            P3 = PhNeonPackLow16Pairs(                                        \
                ShrMacro(vmulq_u32(K3, Seed1Vec), (Shift)),                   \
                ShrMacro(vmulq_u32(K3, Seed2Vec), (Shift)));                  \
            Eq = vorrq_u32(                                                   \
                vorrq_u32(PhNeonComparePacked16SelfLoop(P0),                  \
                          PhNeonComparePacked16SelfLoop(P1)),                 \
                vorrq_u32(PhNeonComparePacked16SelfLoop(P2),                  \
                          PhNeonComparePacked16SelfLoop(P3)));                \
            if (PhNeonAnyLaneNonZero32(Eq) != FALSE) {                        \
                *Collided = TRUE;                                             \
                return Edge;                                                  \
            }                                                                 \
            vst1q_u32((uint32_t *)&Out16[Edge], P0);                          \
            vst1q_u32((uint32_t *)&Out16[Edge + 4], P1);                      \
            vst1q_u32((uint32_t *)&Out16[Edge + 8], P2);                      \
            vst1q_u32((uint32_t *)&Out16[Edge + 12], P3);                     \
        }                                                                     \
        break

#define PH_NEON_MSRX_CLASSIC16_HIGH_CASE(Shift)                               \
    case (Shift):                                                             \
        for (; Edge < VectorEnd16; Edge += 16) {                              \
            uint32x4_t K0;                                                    \
            uint32x4_t K1;                                                    \
            uint32x4_t K2;                                                    \
            uint32x4_t K3;                                                    \
            uint32x4_t P0;                                                    \
            uint32x4_t P1;                                                    \
            uint32x4_t P2;                                                    \
            uint32x4_t P3;                                                    \
            uint32x4_t Eq;                                                    \
                                                                              \
            K0 = vld1q_u32((const uint32_t *)&Keys[Edge]);                    \
            K1 = vld1q_u32((const uint32_t *)&Keys[Edge + 4]);                \
            K2 = vld1q_u32((const uint32_t *)&Keys[Edge + 8]);                \
            K3 = vld1q_u32((const uint32_t *)&Keys[Edge + 12]);               \
            P0 = vreinterpretq_u32_u16(vshrq_n_u16(                           \
                vreinterpretq_u16_u32(PhNeonPackHigh16Pairs(                  \
                    vmulq_u32(K0, Seed1Vec), vmulq_u32(K0, Seed2Vec))),       \
                (Shift) - 16));                                               \
            P1 = vreinterpretq_u32_u16(vshrq_n_u16(                           \
                vreinterpretq_u16_u32(PhNeonPackHigh16Pairs(                  \
                    vmulq_u32(K1, Seed1Vec), vmulq_u32(K1, Seed2Vec))),       \
                (Shift) - 16));                                               \
            P2 = vreinterpretq_u32_u16(vshrq_n_u16(                           \
                vreinterpretq_u16_u32(PhNeonPackHigh16Pairs(                  \
                    vmulq_u32(K2, Seed1Vec), vmulq_u32(K2, Seed2Vec))),       \
                (Shift) - 16));                                               \
            P3 = vreinterpretq_u32_u16(vshrq_n_u16(                           \
                vreinterpretq_u16_u32(PhNeonPackHigh16Pairs(                  \
                    vmulq_u32(K3, Seed1Vec), vmulq_u32(K3, Seed2Vec))),       \
                (Shift) - 16));                                               \
            Eq = vorrq_u32(                                                   \
                vorrq_u32(PhNeonComparePacked16SelfLoop(P0),                  \
                          PhNeonComparePacked16SelfLoop(P1)),                 \
                vorrq_u32(PhNeonComparePacked16SelfLoop(P2),                  \
                          PhNeonComparePacked16SelfLoop(P3)));                \
            if (PhNeonAnyLaneNonZero32(Eq) != FALSE) {                        \
                *Collided = TRUE;                                             \
                return Edge;                                                  \
            }                                                                 \
            vst1q_u32((uint32_t *)&Out16[Edge], P0);                          \
            vst1q_u32((uint32_t *)&Out16[Edge + 4], P1);                      \
            vst1q_u32((uint32_t *)&Out16[Edge + 8], P2);                      \
            vst1q_u32((uint32_t *)&Out16[Edge + 12], P3);                     \
        }                                                                     \
        break

static
EDGE
PhNeonAotMsrxClassic16(
    _In_reads_(VectorEnd16) PKEY Keys,
    _Out_writes_(VectorEnd16) PVERTEX16_PAIR Out16,
    _In_ ULONG VectorEnd16,
    _In_ ULONG Seed1,
    _In_ ULONG Seed2,
    _In_ ULONG Shift1,
    _Out_ PBOOLEAN Collided
    )
{
    EDGE Edge;
    uint32x4_t Seed1Vec;
    uint32x4_t Seed2Vec;

    Edge = 0;
    *Collided = FALSE;
    Seed1Vec = vdupq_n_u32(Seed1);
    Seed2Vec = vdupq_n_u32(Seed2);

    switch (Shift1 & 31u) {
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(0, PH_NEON_SHR_ZERO);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(1, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(2, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(3, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(4, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(5, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(6, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(7, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(8, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(9, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(10, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(11, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(12, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(13, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(14, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC16_LOW_CASE(15, PH_NEON_SHR_IMM);
        case 16:
            for (; Edge < VectorEnd16; Edge += 16) {
                uint32x4_t K0;
                uint32x4_t K1;
                uint32x4_t K2;
                uint32x4_t K3;
                uint32x4_t A0;
                uint32x4_t B0;
                uint32x4_t A1;
                uint32x4_t B1;
                uint32x4_t A2;
                uint32x4_t B2;
                uint32x4_t A3;
                uint32x4_t B3;
                uint32x4_t Eq;

                K0 = vld1q_u32((const uint32_t *)&Keys[0]);
                K1 = vld1q_u32((const uint32_t *)&Keys[4]);
                K2 = vld1q_u32((const uint32_t *)&Keys[8]);
                K3 = vld1q_u32((const uint32_t *)&Keys[12]);
                A0 = vmulq_u32(K0, Seed1Vec);
                B0 = vmulq_u32(K0, Seed2Vec);
                A1 = vmulq_u32(K1, Seed1Vec);
                B1 = vmulq_u32(K1, Seed2Vec);
                A2 = vmulq_u32(K2, Seed1Vec);
                B2 = vmulq_u32(K2, Seed2Vec);
                A3 = vmulq_u32(K3, Seed1Vec);
                B3 = vmulq_u32(K3, Seed2Vec);
                Eq = vorrq_u32(
                    vorrq_u32(PhNeonCompareHigh16SelfLoop(A0, B0),
                              PhNeonCompareHigh16SelfLoop(A1, B1)),
                    vorrq_u32(PhNeonCompareHigh16SelfLoop(A2, B2),
                              PhNeonCompareHigh16SelfLoop(A3, B3)));
                if (PhNeonAnyHigh16NonZero(Eq) != FALSE) {
                    *Collided = TRUE;
                    return Edge;
                }
                vst1q_u32((uint32_t *)&Out16[0],
                          PhNeonPackHigh16Pairs(A0, B0));
                vst1q_u32((uint32_t *)&Out16[4],
                          PhNeonPackHigh16Pairs(A1, B1));
                vst1q_u32((uint32_t *)&Out16[8],
                          PhNeonPackHigh16Pairs(A2, B2));
                vst1q_u32((uint32_t *)&Out16[12],
                          PhNeonPackHigh16Pairs(A3, B3));
                Keys += 16;
                Out16 += 16;
            }
            break;
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(17);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(18);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(19);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(20);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(21);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(22);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(23);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(24);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(25);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(26);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(27);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(28);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(29);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(30);
        PH_NEON_MSRX_CLASSIC16_HIGH_CASE(31);
    }

    return Edge;
}

#define PH_NEON_MSRX_CLASSIC32_CASE(Shift, ShrMacro)                          \
    case (Shift):                                                             \
        for (; Edge < VectorEnd16; Edge += 16) {                              \
            uint32x4_t K0;                                                    \
            uint32x4_t K1;                                                    \
            uint32x4_t K2;                                                    \
            uint32x4_t K3;                                                    \
            uint32x4_t A0;                                                    \
            uint32x4_t B0;                                                    \
            uint32x4_t A1;                                                    \
            uint32x4_t B1;                                                    \
            uint32x4_t A2;                                                    \
            uint32x4_t B2;                                                    \
            uint32x4_t A3;                                                    \
            uint32x4_t B3;                                                    \
            uint32x4_t Eq;                                                    \
            uint32_t *Dst;                                                    \
                                                                              \
            K0 = vld1q_u32((const uint32_t *)&Keys[Edge]);                    \
            K1 = vld1q_u32((const uint32_t *)&Keys[Edge + 4]);                \
            K2 = vld1q_u32((const uint32_t *)&Keys[Edge + 8]);                \
            K3 = vld1q_u32((const uint32_t *)&Keys[Edge + 12]);               \
            A0 = ShrMacro(vmulq_u32(K0, Seed1Vec), (Shift));                  \
            B0 = ShrMacro(vmulq_u32(K0, Seed2Vec), (Shift));                  \
            A1 = ShrMacro(vmulq_u32(K1, Seed1Vec), (Shift));                  \
            B1 = ShrMacro(vmulq_u32(K1, Seed2Vec), (Shift));                  \
            A2 = ShrMacro(vmulq_u32(K2, Seed1Vec), (Shift));                  \
            B2 = ShrMacro(vmulq_u32(K2, Seed2Vec), (Shift));                  \
            A3 = ShrMacro(vmulq_u32(K3, Seed1Vec), (Shift));                  \
            B3 = ShrMacro(vmulq_u32(K3, Seed2Vec), (Shift));                  \
            Eq = vorrq_u32(                                                   \
                vorrq_u32(vceqq_u32(A0, B0), vceqq_u32(A1, B1)),              \
                vorrq_u32(vceqq_u32(A2, B2), vceqq_u32(A3, B3)));             \
            if (PhNeonAnyLaneNonZero32(Eq) != FALSE) {                        \
                *Collided = TRUE;                                             \
                return Edge;                                                  \
            }                                                                 \
            Dst = (uint32_t *)&Out32[Edge];                                   \
            PhNeonStorePairs32(Dst, A0, B0, FALSE);                           \
            PhNeonStorePairs32(Dst + 8, A1, B1, FALSE);                       \
            PhNeonStorePairs32(Dst + 16, A2, B2, FALSE);                      \
            PhNeonStorePairs32(Dst + 24, A3, B3, FALSE);                      \
        }                                                                     \
        break

static
EDGE
PhNeonAotMsrxClassic32(
    _In_reads_(VectorEnd16) PKEY Keys,
    _Out_writes_(VectorEnd16) PVERTEX_PAIR Out32,
    _In_ ULONG VectorEnd16,
    _In_ ULONG Seed1,
    _In_ ULONG Seed2,
    _In_ ULONG Shift1,
    _Out_ PBOOLEAN Collided
    )
{
    EDGE Edge;
    uint32x4_t Seed1Vec;
    uint32x4_t Seed2Vec;

    Edge = 0;
    *Collided = FALSE;
    Seed1Vec = vdupq_n_u32(Seed1);
    Seed2Vec = vdupq_n_u32(Seed2);

    switch (Shift1 & 31u) {
        PH_NEON_MSRX_CLASSIC32_CASE(0, PH_NEON_SHR_ZERO);
        PH_NEON_MSRX_CLASSIC32_CASE(1, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(2, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(3, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(4, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(5, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(6, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(7, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(8, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(9, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(10, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(11, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(12, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(13, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(14, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(15, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(16, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(17, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(18, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(19, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(20, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(21, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(22, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(23, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(24, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(25, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(26, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(27, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(28, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(29, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(30, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_CLASSIC32_CASE(31, PH_NEON_SHR_IMM);
    }

    return Edge;
}

#define PH_NEON_MSRX_BIPARTITE_CASE(Shift, ShrMacro)                          \
    case (Shift):                                                             \
        if (Assigned16 != FALSE) {                                            \
            for (; Edge < VectorEnd16; Edge += 16) {                          \
                uint32x4_t K0;                                                \
                uint32x4_t K1;                                                \
                uint32x4_t K2;                                                \
                uint32x4_t K3;                                                \
                uint32x4_t A0;                                                \
                uint32x4_t B0;                                                \
                uint32x4_t A1;                                                \
                uint32x4_t B1;                                                \
                uint32x4_t A2;                                                \
                uint32x4_t B2;                                                \
                uint32x4_t A3;                                                \
                uint32x4_t B3;                                                \
                                                                              \
                K0 = vld1q_u32((const uint32_t *)&Keys[Edge]);                \
                K1 = vld1q_u32((const uint32_t *)&Keys[Edge + 4]);            \
                K2 = vld1q_u32((const uint32_t *)&Keys[Edge + 8]);            \
                K3 = vld1q_u32((const uint32_t *)&Keys[Edge + 12]);           \
                A0 = ShrMacro(vmulq_u32(K0, Seed1Vec), (Shift));              \
                B0 = vaddq_u32(ShrMacro(vmulq_u32(K0, Seed2Vec), (Shift)),    \
                               OffsetVec);                                    \
                A1 = ShrMacro(vmulq_u32(K1, Seed1Vec), (Shift));              \
                B1 = vaddq_u32(ShrMacro(vmulq_u32(K1, Seed2Vec), (Shift)),    \
                               OffsetVec);                                    \
                A2 = ShrMacro(vmulq_u32(K2, Seed1Vec), (Shift));              \
                B2 = vaddq_u32(ShrMacro(vmulq_u32(K2, Seed2Vec), (Shift)),    \
                               OffsetVec);                                    \
                A3 = ShrMacro(vmulq_u32(K3, Seed1Vec), (Shift));              \
                B3 = vaddq_u32(ShrMacro(vmulq_u32(K3, Seed2Vec), (Shift)),    \
                               OffsetVec);                                    \
                vst1q_u32((uint32_t *)&Out16[Edge],                           \
                          PhNeonPackLow16Pairs(A0, B0));                      \
                vst1q_u32((uint32_t *)&Out16[Edge + 4],                       \
                          PhNeonPackLow16Pairs(A1, B1));                      \
                vst1q_u32((uint32_t *)&Out16[Edge + 8],                       \
                          PhNeonPackLow16Pairs(A2, B2));                      \
                vst1q_u32((uint32_t *)&Out16[Edge + 12],                      \
                          PhNeonPackLow16Pairs(A3, B3));                      \
            }                                                                 \
        } else {                                                              \
            for (; Edge < VectorEnd16; Edge += 16) {                          \
                uint32x4_t K0;                                                \
                uint32x4_t K1;                                                \
                uint32x4_t K2;                                                \
                uint32x4_t K3;                                                \
                uint32x4_t A0;                                                \
                uint32x4_t B0;                                                \
                uint32x4_t A1;                                                \
                uint32x4_t B1;                                                \
                uint32x4_t A2;                                                \
                uint32x4_t B2;                                                \
                uint32x4_t A3;                                                \
                uint32x4_t B3;                                                \
                uint32_t *Dst;                                                \
                                                                              \
                K0 = vld1q_u32((const uint32_t *)&Keys[Edge]);                \
                K1 = vld1q_u32((const uint32_t *)&Keys[Edge + 4]);            \
                K2 = vld1q_u32((const uint32_t *)&Keys[Edge + 8]);            \
                K3 = vld1q_u32((const uint32_t *)&Keys[Edge + 12]);           \
                A0 = ShrMacro(vmulq_u32(K0, Seed1Vec), (Shift));              \
                B0 = vaddq_u32(ShrMacro(vmulq_u32(K0, Seed2Vec), (Shift)),    \
                               OffsetVec);                                    \
                A1 = ShrMacro(vmulq_u32(K1, Seed1Vec), (Shift));              \
                B1 = vaddq_u32(ShrMacro(vmulq_u32(K1, Seed2Vec), (Shift)),    \
                               OffsetVec);                                    \
                A2 = ShrMacro(vmulq_u32(K2, Seed1Vec), (Shift));              \
                B2 = vaddq_u32(ShrMacro(vmulq_u32(K2, Seed2Vec), (Shift)),    \
                               OffsetVec);                                    \
                A3 = ShrMacro(vmulq_u32(K3, Seed1Vec), (Shift));              \
                B3 = vaddq_u32(ShrMacro(vmulq_u32(K3, Seed2Vec), (Shift)),    \
                               OffsetVec);                                    \
                Dst = (uint32_t *)&Out32[Edge];                               \
                PhNeonStorePairs32(Dst, A0, B0, FALSE);                       \
                PhNeonStorePairs32(Dst + 8, A1, B1, FALSE);                   \
                PhNeonStorePairs32(Dst + 16, A2, B2, FALSE);                  \
                PhNeonStorePairs32(Dst + 24, A3, B3, FALSE);                  \
            }                                                                 \
        }                                                                     \
        break

static
EDGE
PhNeonAotMsrxBipartite(
    _In_reads_(VectorEnd16) PKEY Keys,
    _Out_ PVOID Output,
    _In_ ULONG VectorEnd16,
    _In_ ULONG Seed1,
    _In_ ULONG Seed2,
    _In_ ULONG Shift1,
    _In_ ULONG BipartiteOffset,
    _In_ BOOLEAN Assigned16
    )
{
    EDGE Edge;
    uint32x4_t Seed1Vec;
    uint32x4_t Seed2Vec;
    uint32x4_t OffsetVec;
    PVERTEX16_PAIR Out16;
    PVERTEX_PAIR Out32;

    Edge = 0;
    Seed1Vec = vdupq_n_u32(Seed1);
    Seed2Vec = vdupq_n_u32(Seed2);
    OffsetVec = vdupq_n_u32(BipartiteOffset);
    Out16 = (PVERTEX16_PAIR)Output;
    Out32 = (PVERTEX_PAIR)Output;

    switch (Shift1 & 31u) {
        PH_NEON_MSRX_BIPARTITE_CASE(0, PH_NEON_SHR_ZERO);
        PH_NEON_MSRX_BIPARTITE_CASE(1, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(2, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(3, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(4, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(5, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(6, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(7, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(8, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(9, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(10, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(11, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(12, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(13, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(14, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(15, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(16, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(17, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(18, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(19, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(20, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(21, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(22, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(23, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(24, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(25, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(26, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(27, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(28, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(29, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(30, PH_NEON_SHR_IMM);
        PH_NEON_MSRX_BIPARTITE_CASE(31, PH_NEON_SHR_IMM);
    }

    return Edge;
}

//
// Let X be the low 32 bits of Key * Seed and R the leg's even bank
// size.  For odd seeds, 2^31 * Seed == 2^31 modulo 2^32.  Toggling
// the key's top bit once thus toggles the top bit of both products.
// Interpreted as signed, each product is now X - 2^31.  SQDMULH
// with D = R / 2 gives exactly floor(X * R / 2^32) - D.
// D is nonnegative, so the saturating case is impossible.  Fold the
// second partition's offset into the bias that restores each result.
//
// Process four keys per iteration.  ST2 writes both vectors directly
// in edge order without materializing zipped pairs.
//

static
EDGE
PhNeonAotMsrxEvenRange32(
    _In_reads_(VectorEnd4) PKEY Keys,
    _Out_writes_(VectorEnd4) PVERTEX_PAIR Output,
    _In_ ULONG VectorEnd4,
    _In_ PCPH_NEON_KERNEL_PARAMS Params
    )
{
    EDGE Edge;
    uint32x4_t Seed1;
    uint32x4_t Seed2;
    uint32x4_t Sign;
    uint32x4_t Bias1;
    uint32x4_t Bias2;
    int32x4_t Scale1;
    int32x4_t Scale2;

    Seed1 = vdupq_n_u32(Params->Seed1);
    Seed2 = vdupq_n_u32(Params->Seed2);
    Sign = vdupq_n_u32(0x80000000u);
    Bias1 = vdupq_n_u32(Params->BipartiteOffset >> 1);
    Bias2 = vdupq_n_u32(Params->Mask >> 1);
    Scale1 = vreinterpretq_s32_u32(Bias1);
    Scale2 = vreinterpretq_s32_u32(Bias2);
    Bias2 = vaddq_u32(Bias2, vdupq_n_u32(Params->BipartiteOffset));

    for (Edge = 0; Edge < VectorEnd4; Edge += 4) {
        uint32x4_t Input;
        int32x4_t A;
        int32x4_t B;
        uint32x4_t Vertex1;
        uint32x4_t Vertex2;

        Input = vld1q_u32((const uint32_t *)Keys);
        Input = veorq_u32(Input, Sign);
        A = vreinterpretq_s32_u32(vmulq_u32(Input, Seed1));
        B = vreinterpretq_s32_u32(vmulq_u32(Input, Seed2));
        A = vqdmulhq_s32(A, Scale1);
        B = vqdmulhq_s32(B, Scale2);
        Vertex1 = vaddq_u32(Bias1, vreinterpretq_u32_s32(A));
        Vertex2 = vaddq_u32(Bias2, vreinterpretq_u32_s32(B));
        PhNeonStorePairs32((uint32_t *)Output, Vertex1, Vertex2, TRUE);
        Keys += 4;
        Output += 4;
    }

    return Edge;
}

static
EDGE
PhNeonAotMsrxFastRange(
    _In_reads_(VectorEnd16) PKEY Keys,
    _Out_ PVOID Output,
    _In_ ULONG VectorEnd16,
    _In_ ULONG Seed1,
    _In_ ULONG Seed2,
    _In_ ULONG Bank1Vertices,
    _In_ ULONG Bank2Vertices,
    _In_ BOOLEAN Assigned16
    )
{
    EDGE Edge;
    uint32x4_t Seed1Vec;
    uint32x4_t Seed2Vec;
    uint32x4_t Bank1Vec;
    uint32x4_t Bank2Vec;
    PVERTEX16_PAIR Out16;
    PVERTEX_PAIR Out32;

    Seed1Vec = vdupq_n_u32(Seed1);
    Seed2Vec = vdupq_n_u32(Seed2);
    Bank1Vec = vdupq_n_u32(Bank1Vertices);
    Bank2Vec = vdupq_n_u32(Bank2Vertices);
    Out16 = (PVERTEX16_PAIR)Output;
    Out32 = (PVERTEX_PAIR)Output;

    if (Assigned16 != FALSE) {
        for (Edge = 0; Edge < VectorEnd16; Edge += 16) {
            uint32x4_t K0;
            uint32x4_t K1;
            uint32x4_t K2;
            uint32x4_t K3;
            uint32x4_t A0;
            uint32x4_t B0;
            uint32x4_t A1;
            uint32x4_t B1;
            uint32x4_t A2;
            uint32x4_t B2;
            uint32x4_t A3;
            uint32x4_t B3;

            K0 = vld1q_u32((const uint32_t *)&Keys[Edge]);
            K1 = vld1q_u32((const uint32_t *)&Keys[Edge + 4]);
            K2 = vld1q_u32((const uint32_t *)&Keys[Edge + 8]);
            K3 = vld1q_u32((const uint32_t *)&Keys[Edge + 12]);
            A0 = PhNeonFastRange32(vmulq_u32(K0, Seed1Vec), Bank1Vec);
            B0 = vaddq_u32(PhNeonFastRange32(vmulq_u32(K0, Seed2Vec), Bank2Vec),
                           Bank1Vec);
            A1 = PhNeonFastRange32(vmulq_u32(K1, Seed1Vec), Bank1Vec);
            B1 = vaddq_u32(PhNeonFastRange32(vmulq_u32(K1, Seed2Vec), Bank2Vec),
                           Bank1Vec);
            A2 = PhNeonFastRange32(vmulq_u32(K2, Seed1Vec), Bank1Vec);
            B2 = vaddq_u32(PhNeonFastRange32(vmulq_u32(K2, Seed2Vec), Bank2Vec),
                           Bank1Vec);
            A3 = PhNeonFastRange32(vmulq_u32(K3, Seed1Vec), Bank1Vec);
            B3 = vaddq_u32(PhNeonFastRange32(vmulq_u32(K3, Seed2Vec), Bank2Vec),
                           Bank1Vec);
            vst1q_u32((uint32_t *)&Out16[Edge], PhNeonPackLow16Pairs(A0, B0));
            vst1q_u32((uint32_t *)&Out16[Edge + 4],
                      PhNeonPackLow16Pairs(A1, B1));
            vst1q_u32((uint32_t *)&Out16[Edge + 8],
                      PhNeonPackLow16Pairs(A2, B2));
            vst1q_u32((uint32_t *)&Out16[Edge + 12],
                      PhNeonPackLow16Pairs(A3, B3));
        }
    } else {
        for (Edge = 0; Edge < VectorEnd16; Edge += 16) {
            uint32x4_t K0;
            uint32x4_t K1;
            uint32x4_t K2;
            uint32x4_t K3;
            uint32x4_t A0;
            uint32x4_t B0;
            uint32x4_t A1;
            uint32x4_t B1;
            uint32x4_t A2;
            uint32x4_t B2;
            uint32x4_t A3;
            uint32x4_t B3;
            uint32_t *Dst;

            K0 = vld1q_u32((const uint32_t *)&Keys[Edge]);
            K1 = vld1q_u32((const uint32_t *)&Keys[Edge + 4]);
            K2 = vld1q_u32((const uint32_t *)&Keys[Edge + 8]);
            K3 = vld1q_u32((const uint32_t *)&Keys[Edge + 12]);
            A0 = PhNeonFastRange32(vmulq_u32(K0, Seed1Vec), Bank1Vec);
            B0 = vaddq_u32(PhNeonFastRange32(vmulq_u32(K0, Seed2Vec), Bank2Vec),
                           Bank1Vec);
            A1 = PhNeonFastRange32(vmulq_u32(K1, Seed1Vec), Bank1Vec);
            B1 = vaddq_u32(PhNeonFastRange32(vmulq_u32(K1, Seed2Vec), Bank2Vec),
                           Bank1Vec);
            A2 = PhNeonFastRange32(vmulq_u32(K2, Seed1Vec), Bank1Vec);
            B2 = vaddq_u32(PhNeonFastRange32(vmulq_u32(K2, Seed2Vec), Bank2Vec),
                           Bank1Vec);
            A3 = PhNeonFastRange32(vmulq_u32(K3, Seed1Vec), Bank1Vec);
            B3 = vaddq_u32(PhNeonFastRange32(vmulq_u32(K3, Seed2Vec), Bank2Vec),
                           Bank1Vec);
            Dst = (uint32_t *)&Out32[Edge];
            PhNeonStorePairs32(Dst, A0, B0, FALSE);
            PhNeonStorePairs32(Dst + 8, A1, B1, FALSE);
            PhNeonStorePairs32(Dst + 16, A2, B2, FALSE);
            PhNeonStorePairs32(Dst + 24, A3, B3, FALSE);
        }
    }

    return Edge;
}

//
// Hoisted 4x-unrolled static AOT vector hash step used for the 4-key cleanup
// tail (0..3 remaining vectors) and as the full-coverage fallback when RawDog
// dynamic code emission is disabled or bypassed on a first-hit small table.
//

FORCEINLINE
VOID
PhNeonHashRawVectorAot(
    _In_ uint32x4_t Input,
    _In_ PH_NEON_HASH_VARIANT Variant,
    _In_ PH_NEON_LAYOUT_KIND Layout,
    _In_ uint32x4_t Seed1Vec,
    _In_ uint32x4_t Seed2Vec,
    _In_ uint32x4_t Seed4Vec,
    _In_ uint32x4_t Seed5Vec,
    _In_ int32x4_t RotRight1,
    _In_ int32x4_t RotLeft1,
    _In_ int32x4_t RotRight2,
    _In_ int32x4_t RotLeft2,
    _Out_ uint32x4_t *OutRaw1,
    _Out_ uint32x4_t *OutRaw2
    )
{
    uint32x4_t Raw1;
    uint32x4_t Raw2;

    if (Variant == PhNeonXorShiftMultiplyRX) {
        Raw1 = vmulq_u32(veorq_u32(Input, vshlq_u32(Input, RotRight1)),
                         Seed1Vec);
        Raw2 = vmulq_u32(veorq_u32(Input, vshlq_u32(Input, RotRight2)),
                         Seed2Vec);
    } else {
        Raw1 = vmulq_u32(Input, Seed1Vec);
        Raw2 = vmulq_u32(Input, Seed2Vec);

        if ((Variant == PhNeonMultiplyShiftR &&
             Layout == PhNeonLayoutFastRange) ||
            Variant == PhNeonMulshrolate2RX ||
            Variant == PhNeonMulshrolate4RX) {
            Raw1 = vorrq_u32(vshlq_u32(Raw1, RotRight1),
                             vshlq_u32(Raw1, RotLeft1));
            Raw2 = vorrq_u32(vshlq_u32(Raw2, RotRight2),
                             vshlq_u32(Raw2, RotLeft2));
            if (Variant == PhNeonMulshrolate4RX) {
                Raw1 = vmulq_u32(Raw1, Seed4Vec);
                Raw2 = vmulq_u32(Raw2, Seed5Vec);
            }
        } else if (Variant == PhNeonMultiplyXorShiftMultiplyRX) {
            Raw1 = vmulq_u32(veorq_u32(Raw1, vshlq_u32(Raw1, RotRight1)),
                             Seed4Vec);
            Raw2 = vmulq_u32(veorq_u32(Raw2, vshlq_u32(Raw2, RotRight2)),
                             Seed5Vec);
        }
    }

    *OutRaw1 = Raw1;
    *OutRaw2 = Raw2;
}

FORCEINLINE
EDGE
PhNeonRunAotGeneral16(
    _In_reads_(VectorEnd16) PKEY Keys,
    _Out_ PVOID Output,
    _In_ ULONG VectorEnd16,
    _In_ PCPH_NEON_EMIT_SPEC Spec,
    _In_ PCPH_NEON_KERNEL_PARAMS Params,
    _In_ PH_NEON_HASH_VARIANT Variant,
    _Out_ PBOOLEAN Collided
    )
{
    EDGE Edge;
    uint32x4_t Seed1Vec;
    uint32x4_t Seed2Vec;
    uint32x4_t Seed4Vec;
    uint32x4_t Seed5Vec;
    uint32x4_t MaskVec;
    uint32x4_t OffsetVec;
    int32x4_t ShiftVec1;
    int32x4_t ShiftVec2;
    int32x4_t RotRight1;
    int32x4_t RotLeft1;
    int32x4_t RotRight2;
    int32x4_t RotLeft2;
    PVERTEX16_PAIR Out16;
    PVERTEX_PAIR Out32;

    *Collided = FALSE;
    Seed1Vec = vdupq_n_u32(Params->Seed1);
    Seed2Vec = vdupq_n_u32(Params->Seed2);
    Seed4Vec = vdupq_n_u32(Params->Seed4);
    Seed5Vec = vdupq_n_u32(Params->Seed5);
    MaskVec = vdupq_n_u32(Params->Mask);
    OffsetVec = vdupq_n_u32(Params->BipartiteOffset);
    ShiftVec1 = vdupq_n_s32(-(int32_t)Spec->Shift1);
    ShiftVec2 = vdupq_n_s32(-(int32_t)Spec->Shift2);
    RotRight1 = vdupq_n_s32(-(int32_t)Spec->Rot1);
    RotLeft1 = vdupq_n_s32(32 - (int32_t)Spec->Rot1);
    RotRight2 = vdupq_n_s32(-(int32_t)Spec->Rot2);
    RotLeft2 = vdupq_n_s32(32 - (int32_t)Spec->Rot2);
    Out16 = (PVERTEX16_PAIR)Output;
    Out32 = (PVERTEX_PAIR)Output;

    if (Spec->Layout == PhNeonLayoutFastRange) {
        for (Edge = 0; Edge < VectorEnd16; Edge += 16) {
            uint32x4_t A0;
            uint32x4_t B0;
            uint32x4_t A1;
            uint32x4_t B1;
            uint32x4_t A2;
            uint32x4_t B2;
            uint32x4_t A3;
            uint32x4_t B3;

            PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge]),
                                   Variant, PhNeonLayoutFastRange,
                                   Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                                   RotRight1, RotLeft1, RotRight2, RotLeft2,
                                   &A0, &B0);
            PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge + 4]),
                                   Variant, PhNeonLayoutFastRange,
                                   Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                                   RotRight1, RotLeft1, RotRight2, RotLeft2,
                                   &A1, &B1);
            PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge + 8]),
                                   Variant, PhNeonLayoutFastRange,
                                   Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                                   RotRight1, RotLeft1, RotRight2, RotLeft2,
                                   &A2, &B2);
            PhNeonHashRawVectorAot(
                vld1q_u32((const uint32_t *)&Keys[Edge + 12]),
                Variant, PhNeonLayoutFastRange,
                Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                RotRight1, RotLeft1, RotRight2, RotLeft2,
                &A3, &B3);

            A0 = PhNeonFastRange32(A0, OffsetVec);
            B0 = vaddq_u32(PhNeonFastRange32(B0, MaskVec), OffsetVec);
            A1 = PhNeonFastRange32(A1, OffsetVec);
            B1 = vaddq_u32(PhNeonFastRange32(B1, MaskVec), OffsetVec);
            A2 = PhNeonFastRange32(A2, OffsetVec);
            B2 = vaddq_u32(PhNeonFastRange32(B2, MaskVec), OffsetVec);
            A3 = PhNeonFastRange32(A3, OffsetVec);
            B3 = vaddq_u32(PhNeonFastRange32(B3, MaskVec), OffsetVec);

            if (Spec->Assigned16 != FALSE) {
                vst1q_u32((uint32_t *)&Out16[Edge],
                          PhNeonPackLow16Pairs(A0, B0));
                vst1q_u32((uint32_t *)&Out16[Edge + 4],
                          PhNeonPackLow16Pairs(A1, B1));
                vst1q_u32((uint32_t *)&Out16[Edge + 8],
                          PhNeonPackLow16Pairs(A2, B2));
                vst1q_u32((uint32_t *)&Out16[Edge + 12],
                          PhNeonPackLow16Pairs(A3, B3));
            } else {
                uint32_t *Dst;

                Dst = (uint32_t *)&Out32[Edge];
                PhNeonStorePairs32(Dst, A0, B0, Spec->UseSt2);
                PhNeonStorePairs32(Dst + 8, A1, B1, Spec->UseSt2);
                PhNeonStorePairs32(Dst + 16, A2, B2, Spec->UseSt2);
                PhNeonStorePairs32(Dst + 24, A3, B3, Spec->UseSt2);
            }
        }
        return Edge;
    }

    if (Spec->Layout == PhNeonLayoutBipartite) {
        for (Edge = 0; Edge < VectorEnd16; Edge += 16) {
            uint32x4_t A0;
            uint32x4_t B0;
            uint32x4_t A1;
            uint32x4_t B1;
            uint32x4_t A2;
            uint32x4_t B2;
            uint32x4_t A3;
            uint32x4_t B3;

            PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge]),
                                   Variant, PhNeonLayoutBipartite,
                                   Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                                   RotRight1, RotLeft1, RotRight2, RotLeft2,
                                   &A0, &B0);
            PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge + 4]),
                                   Variant, PhNeonLayoutBipartite,
                                   Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                                   RotRight1, RotLeft1, RotRight2, RotLeft2,
                                   &A1, &B1);
            PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge + 8]),
                                   Variant, PhNeonLayoutBipartite,
                                   Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                                   RotRight1, RotLeft1, RotRight2, RotLeft2,
                                   &A2, &B2);
            PhNeonHashRawVectorAot(
                vld1q_u32((const uint32_t *)&Keys[Edge + 12]),
                Variant, PhNeonLayoutBipartite,
                Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                RotRight1, RotLeft1, RotRight2, RotLeft2,
                &A3, &B3);

            A0 = vshlq_u32(A0, ShiftVec1);
            B0 = vshlq_u32(B0, ShiftVec2);
            A1 = vshlq_u32(A1, ShiftVec1);
            B1 = vshlq_u32(B1, ShiftVec2);
            A2 = vshlq_u32(A2, ShiftVec1);
            B2 = vshlq_u32(B2, ShiftVec2);
            A3 = vshlq_u32(A3, ShiftVec1);
            B3 = vshlq_u32(B3, ShiftVec2);

            if (Spec->MaskLeg1 != FALSE) {
                A0 = vandq_u32(A0, MaskVec);
                A1 = vandq_u32(A1, MaskVec);
                A2 = vandq_u32(A2, MaskVec);
                A3 = vandq_u32(A3, MaskVec);
            }
            if (Spec->MaskLeg2 != FALSE) {
                B0 = vandq_u32(B0, MaskVec);
                B1 = vandq_u32(B1, MaskVec);
                B2 = vandq_u32(B2, MaskVec);
                B3 = vandq_u32(B3, MaskVec);
            }

            B0 = vaddq_u32(B0, OffsetVec);
            B1 = vaddq_u32(B1, OffsetVec);
            B2 = vaddq_u32(B2, OffsetVec);
            B3 = vaddq_u32(B3, OffsetVec);

            if (Spec->Assigned16 != FALSE) {
                vst1q_u32((uint32_t *)&Out16[Edge],
                          PhNeonPackLow16Pairs(A0, B0));
                vst1q_u32((uint32_t *)&Out16[Edge + 4],
                          PhNeonPackLow16Pairs(A1, B1));
                vst1q_u32((uint32_t *)&Out16[Edge + 8],
                          PhNeonPackLow16Pairs(A2, B2));
                vst1q_u32((uint32_t *)&Out16[Edge + 12],
                          PhNeonPackLow16Pairs(A3, B3));
            } else {
                uint32_t *Dst;

                Dst = (uint32_t *)&Out32[Edge];
                PhNeonStorePairs32(Dst, A0, B0, Spec->UseSt2);
                PhNeonStorePairs32(Dst + 8, A1, B1, Spec->UseSt2);
                PhNeonStorePairs32(Dst + 16, A2, B2, Spec->UseSt2);
                PhNeonStorePairs32(Dst + 24, A3, B3, Spec->UseSt2);
            }
        }
        return Edge;
    }

    if (Spec->Assigned16 != FALSE) {
        if (Spec->PackMode == PhNeonPackTrn2Eq16) {
            for (Edge = 0; Edge < VectorEnd16; Edge += 16) {
                uint32x4_t A0;
                uint32x4_t B0;
                uint32x4_t A1;
                uint32x4_t B1;
                uint32x4_t A2;
                uint32x4_t B2;
                uint32x4_t A3;
                uint32x4_t B3;
                uint32x4_t Eq;

                PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge]),
                                       Variant, PhNeonLayoutClassicPow2,
                                       Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                                       RotRight1, RotLeft1, RotRight2, RotLeft2,
                                       &A0, &B0);
                PhNeonHashRawVectorAot(
                    vld1q_u32((const uint32_t *)&Keys[Edge + 4]),
                    Variant, PhNeonLayoutClassicPow2,
                    Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                    RotRight1, RotLeft1, RotRight2, RotLeft2,
                    &A1, &B1);
                PhNeonHashRawVectorAot(
                    vld1q_u32((const uint32_t *)&Keys[Edge + 8]),
                    Variant, PhNeonLayoutClassicPow2,
                    Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                    RotRight1, RotLeft1, RotRight2, RotLeft2,
                    &A2, &B2);
                PhNeonHashRawVectorAot(
                    vld1q_u32((const uint32_t *)&Keys[Edge + 12]),
                    Variant, PhNeonLayoutClassicPow2,
                    Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                    RotRight1, RotLeft1, RotRight2, RotLeft2,
                    &A3, &B3);

                Eq = vorrq_u32(
                    vorrq_u32(PhNeonCompareHigh16SelfLoop(A0, B0),
                              PhNeonCompareHigh16SelfLoop(A1, B1)),
                    vorrq_u32(PhNeonCompareHigh16SelfLoop(A2, B2),
                              PhNeonCompareHigh16SelfLoop(A3, B3)));
                if (PhNeonAnyHigh16NonZero(Eq) != FALSE) {
                    *Collided = TRUE;
                    return Edge;
                }
                vst1q_u32((uint32_t *)&Out16[Edge],
                          PhNeonPackHigh16Pairs(A0, B0));
                vst1q_u32((uint32_t *)&Out16[Edge + 4],
                          PhNeonPackHigh16Pairs(A1, B1));
                vst1q_u32((uint32_t *)&Out16[Edge + 8],
                          PhNeonPackHigh16Pairs(A2, B2));
                vst1q_u32((uint32_t *)&Out16[Edge + 12],
                          PhNeonPackHigh16Pairs(A3, B3));
            }
            return Edge;
        }

        for (Edge = 0; Edge < VectorEnd16; Edge += 16) {
            uint32x4_t A0;
            uint32x4_t B0;
            uint32x4_t A1;
            uint32x4_t B1;
            uint32x4_t A2;
            uint32x4_t B2;
            uint32x4_t A3;
            uint32x4_t B3;
            uint32x4_t P0;
            uint32x4_t P1;
            uint32x4_t P2;
            uint32x4_t P3;
            uint32x4_t Eq;

            PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge]),
                                   Variant, PhNeonLayoutClassicPow2,
                                   Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                                   RotRight1, RotLeft1, RotRight2, RotLeft2,
                                   &A0, &B0);
            PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge + 4]),
                                   Variant, PhNeonLayoutClassicPow2,
                                   Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                                   RotRight1, RotLeft1, RotRight2, RotLeft2,
                                   &A1, &B1);
            PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge + 8]),
                                   Variant, PhNeonLayoutClassicPow2,
                                   Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                                   RotRight1, RotLeft1, RotRight2, RotLeft2,
                                   &A2, &B2);
            PhNeonHashRawVectorAot(
                vld1q_u32((const uint32_t *)&Keys[Edge + 12]),
                Variant, PhNeonLayoutClassicPow2,
                Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                RotRight1, RotLeft1, RotRight2, RotLeft2,
                &A3, &B3);

            P0 = PhNeonPackLow16Pairs(vshlq_u32(A0, ShiftVec1),
                                      vshlq_u32(B0, ShiftVec2));
            P1 = PhNeonPackLow16Pairs(vshlq_u32(A1, ShiftVec1),
                                      vshlq_u32(B1, ShiftVec2));
            P2 = PhNeonPackLow16Pairs(vshlq_u32(A2, ShiftVec1),
                                      vshlq_u32(B2, ShiftVec2));
            P3 = PhNeonPackLow16Pairs(vshlq_u32(A3, ShiftVec1),
                                      vshlq_u32(B3, ShiftVec2));

            if (Spec->MaskLeg2 != FALSE) {
                P0 = vandq_u32(P0, MaskVec);
                P1 = vandq_u32(P1, MaskVec);
                P2 = vandq_u32(P2, MaskVec);
                P3 = vandq_u32(P3, MaskVec);
            }

            Eq = vorrq_u32(
                vorrq_u32(PhNeonComparePacked16SelfLoop(P0),
                          PhNeonComparePacked16SelfLoop(P1)),
                vorrq_u32(PhNeonComparePacked16SelfLoop(P2),
                          PhNeonComparePacked16SelfLoop(P3)));
            if (PhNeonAnyLaneNonZero32(Eq) != FALSE) {
                *Collided = TRUE;
                return Edge;
            }
            vst1q_u32((uint32_t *)&Out16[Edge], P0);
            vst1q_u32((uint32_t *)&Out16[Edge + 4], P1);
            vst1q_u32((uint32_t *)&Out16[Edge + 8], P2);
            vst1q_u32((uint32_t *)&Out16[Edge + 12], P3);
        }
        return Edge;
    }

    for (Edge = 0; Edge < VectorEnd16; Edge += 16) {
        uint32x4_t A0;
        uint32x4_t B0;
        uint32x4_t A1;
        uint32x4_t B1;
        uint32x4_t A2;
        uint32x4_t B2;
        uint32x4_t A3;
        uint32x4_t B3;
        uint32x4_t Eq;
        uint32_t *Dst;

        PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge]),
                               Variant, PhNeonLayoutClassicPow2,
                               Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                               RotRight1, RotLeft1, RotRight2, RotLeft2,
                               &A0, &B0);
        PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge + 4]),
                               Variant, PhNeonLayoutClassicPow2,
                               Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                               RotRight1, RotLeft1, RotRight2, RotLeft2,
                               &A1, &B1);
        PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge + 8]),
                               Variant, PhNeonLayoutClassicPow2,
                               Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                               RotRight1, RotLeft1, RotRight2, RotLeft2,
                               &A2, &B2);
        PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge + 12]),
                               Variant, PhNeonLayoutClassicPow2,
                               Seed1Vec, Seed2Vec, Seed4Vec, Seed5Vec,
                               RotRight1, RotLeft1, RotRight2, RotLeft2,
                               &A3, &B3);

        A0 = vshlq_u32(A0, ShiftVec1);
        B0 = vshlq_u32(B0, ShiftVec2);
        A1 = vshlq_u32(A1, ShiftVec1);
        B1 = vshlq_u32(B1, ShiftVec2);
        A2 = vshlq_u32(A2, ShiftVec1);
        B2 = vshlq_u32(B2, ShiftVec2);
        A3 = vshlq_u32(A3, ShiftVec1);
        B3 = vshlq_u32(B3, ShiftVec2);

        if (Spec->MaskLeg1 != FALSE) {
            A0 = vandq_u32(A0, MaskVec);
            A1 = vandq_u32(A1, MaskVec);
            A2 = vandq_u32(A2, MaskVec);
            A3 = vandq_u32(A3, MaskVec);
        }
        if (Spec->MaskLeg2 != FALSE) {
            B0 = vandq_u32(B0, MaskVec);
            B1 = vandq_u32(B1, MaskVec);
            B2 = vandq_u32(B2, MaskVec);
            B3 = vandq_u32(B3, MaskVec);
        }

        Eq = vorrq_u32(
            vorrq_u32(vceqq_u32(A0, B0), vceqq_u32(A1, B1)),
            vorrq_u32(vceqq_u32(A2, B2), vceqq_u32(A3, B3)));
        if (PhNeonAnyLaneNonZero32(Eq) != FALSE) {
            *Collided = TRUE;
            return Edge;
        }

        Dst = (uint32_t *)&Out32[Edge];
        PhNeonStorePairs32(Dst, A0, B0, Spec->UseSt2);
        PhNeonStorePairs32(Dst + 8, A1, B1, Spec->UseSt2);
        PhNeonStorePairs32(Dst + 16, A2, B2, Spec->UseSt2);
        PhNeonStorePairs32(Dst + 24, A3, B3, Spec->UseSt2);
    }

    return Edge;
}

static
EDGE
PhNeonRunCleanup4(
    _In_reads_(VectorEnd4) PKEY Keys,
    _Out_ PVOID Output,
    _In_ EDGE StartEdge,
    _In_ ULONG VectorEnd4,
    _In_ PCPH_NEON_EMIT_SPEC Spec,
    _In_ PCPH_NEON_KERNEL_PARAMS Params
    )
{
    EDGE Edge;
    uint32x4_t Seed1Vec;
    uint32x4_t Seed2Vec;
    uint32x4_t Seed4Vec;
    uint32x4_t Seed5Vec;
    uint32x4_t MaskVec;
    uint32x4_t OffsetVec;
    int32x4_t ShiftVec1;
    int32x4_t ShiftVec2;
    int32x4_t RotRight1;
    int32x4_t RotLeft1;
    int32x4_t RotRight2;
    int32x4_t RotLeft2;
    PVERTEX16_PAIR Out16;
    PVERTEX_PAIR Out32;

    Seed1Vec = vdupq_n_u32(Params->Seed1);
    Seed2Vec = vdupq_n_u32(Params->Seed2);
    Seed4Vec = vdupq_n_u32(Params->Seed4);
    Seed5Vec = vdupq_n_u32(Params->Seed5);
    MaskVec = vdupq_n_u32(Params->Mask);
    OffsetVec = vdupq_n_u32(Params->BipartiteOffset);
    ShiftVec1 = vdupq_n_s32(-(int32_t)Spec->Shift1);
    ShiftVec2 = vdupq_n_s32(-(int32_t)Spec->Shift2);
    RotRight1 = vdupq_n_s32(-(int32_t)Spec->Rot1);
    RotLeft1 = vdupq_n_s32(32 - (int32_t)Spec->Rot1);
    RotRight2 = vdupq_n_s32(-(int32_t)Spec->Rot2);
    RotLeft2 = vdupq_n_s32(32 - (int32_t)Spec->Rot2);
    Out16 = (PVERTEX16_PAIR)Output;
    Out32 = (PVERTEX_PAIR)Output;

    for (Edge = StartEdge; Edge < VectorEnd4; Edge += 4) {
        uint32x4_t Vertex1;
        uint32x4_t Vertex2;

        PhNeonHashRawVectorAot(vld1q_u32((const uint32_t *)&Keys[Edge]),
                               Spec->Variant,
                               Spec->Layout,
                               Seed1Vec,
                               Seed2Vec,
                               Seed4Vec,
                               Seed5Vec,
                               RotRight1,
                               RotLeft1,
                               RotRight2,
                               RotLeft2,
                               &Vertex1,
                               &Vertex2);

        if (Spec->Layout == PhNeonLayoutFastRange) {
            Vertex1 = PhNeonFastRange32(Vertex1, OffsetVec);
            Vertex2 = vaddq_u32(PhNeonFastRange32(Vertex2, MaskVec), OffsetVec);
            if (Spec->Assigned16 != FALSE) {
                vst1q_u32((uint32_t *)&Out16[Edge],
                          PhNeonPackLow16Pairs(Vertex1, Vertex2));
            } else {
                PhNeonStorePairs32((uint32_t *)&Out32[Edge],
                                   Vertex1,
                                   Vertex2,
                                   Spec->UseSt2);
            }
        } else if (Spec->Layout == PhNeonLayoutBipartite) {
            Vertex1 = vshlq_u32(Vertex1, ShiftVec1);
            Vertex2 = vshlq_u32(Vertex2, ShiftVec2);
            if (Spec->MaskLeg1 != FALSE) {
                Vertex1 = vandq_u32(Vertex1, MaskVec);
            }
            if (Spec->MaskLeg2 != FALSE) {
                Vertex2 = vandq_u32(Vertex2, MaskVec);
            }
            Vertex2 = vaddq_u32(Vertex2, OffsetVec);
            if (Spec->Assigned16 != FALSE) {
                vst1q_u32((uint32_t *)&Out16[Edge],
                          PhNeonPackLow16Pairs(Vertex1, Vertex2));
            } else {
                PhNeonStorePairs32((uint32_t *)&Out32[Edge],
                                   Vertex1,
                                   Vertex2,
                                   Spec->UseSt2);
            }
        } else if (Spec->Assigned16 != FALSE) {
            uint32x4_t Packed;

            Packed = PhNeonPackLow16Pairs(vshlq_u32(Vertex1, ShiftVec1),
                                          vshlq_u32(Vertex2, ShiftVec2));
            if (Spec->MaskLeg2 != FALSE) {
                Packed = vandq_u32(Packed, MaskVec);
            }
            if (PhNeonAnyLaneNonZero32(
                    PhNeonComparePacked16SelfLoop(Packed)) != FALSE) {
                break;
            }
            vst1q_u32((uint32_t *)&Out16[Edge], Packed);
        } else {
            Vertex1 = vshlq_u32(Vertex1, ShiftVec1);
            Vertex2 = vshlq_u32(Vertex2, ShiftVec2);
            if (Spec->MaskLeg1 != FALSE) {
                Vertex1 = vandq_u32(Vertex1, MaskVec);
            }
            if (Spec->MaskLeg2 != FALSE) {
                Vertex2 = vandq_u32(Vertex2, MaskVec);
            }
            if (PhNeonAnyLaneNonZero32(vceqq_u32(Vertex1, Vertex2)) != FALSE) {
                break;
            }
            PhNeonStorePairs32((uint32_t *)&Out32[Edge],
                               Vertex1,
                               Vertex2,
                               Spec->UseSt2);
        }
    }

    return Edge;
}

FORCEINLINE
HRESULT
HashKeysNeonDispatch(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys,
    _In_ PH_NEON_HASH_VARIANT Variant,
    _In_ PH_NEON_EXEC_MODE ExecMode,
    _In_ PH_NEON_STORE_MODE StoreMode
    )
{
    PPERFECT_HASH_TABLE Table;
    PH_NEON_EMIT_SPEC Spec;
    PH_NEON_KERNEL_PARAMS Params;
    PVOID Output;
    ULONG VectorEnd16;
    ULONG VectorEnd4;
    ULONG Blocks16;
    EDGE Edge;
    KEY Key;
    BOOLEAN Collided;
    BOOLEAN RanVector16;
    HRESULT Result;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    Table = Graph->Context->Table;
    PhNeonBuildSpecAndParams(Graph,
                             Table,
                             Variant,
                             (StoreMode == PhNeonStoreSt2),
                             &Spec,
                             &Params);

    Output = Spec.Assigned16
        ? (PVOID)Graph->Vertex16Pairs
        : (PVOID)Graph->VertexPairs;
    VectorEnd16 = NumberOfKeys & ~15u;
    VectorEnd4 = NumberOfKeys & ~3u;
    Blocks16 = VectorEnd16 >> 4;
    Edge = 0;
    Key = NumberOfKeys ? Keys[NumberOfKeys - 1] : 0;
    Collided = FALSE;
    RanVector16 = FALSE;
    Result = S_OK;

    Graph->Flags.UsedNeonHashFunction = (VectorEnd4 != 0u);
    Graph->Flags.UsedNeonRawDogKernel = FALSE;
    START_GRAPH_COUNTER();

    //
    // Prefer ST2 for this short loop on both narrow and wide cores.
    // Honor explicit ZIP and generated-code requests from parity tests.
    //

    if (Variant == PhNeonMultiplyShiftRX &&
        Spec.Layout == PhNeonLayoutFastRange &&
        Spec.Assigned16 == FALSE &&
        ((Params.Mask | Params.BipartiteOffset) & 1u) == 0u &&
        (Params.Seed1 & Params.Seed2 & 1u) != 0u &&
        StoreMode != PhNeonStoreZip &&
        ExecMode != PhNeonExecForceRawDog) {
        Edge = PhNeonAotMsrxEvenRange32(Keys,
                                        Graph->VertexPairs,
                                        VectorEnd4,
                                        &Params);
    } else if (Blocks16 > 0u) {
        if (ExecMode != PhNeonExecForceRawDog &&
            Spec.UseSt2 == FALSE &&
            (Variant == PhNeonMultiplyShiftRX ||
             (Variant == PhNeonMultiplyShiftR &&
              Spec.Layout == PhNeonLayoutClassicPow2 &&
              Spec.PackMode == PhNeonPackTrn2Eq16))) {

            //
            // Pure static AOT already provides 100% compile-time immediate
            // shift specialization with zero JIT overhead.
            //

            if (Spec.Layout == PhNeonLayoutFastRange) {
                Edge = PhNeonAotMsrxFastRange(Keys,
                                              Output,
                                              VectorEnd16,
                                              Params.Seed1,
                                              Params.Seed2,
                                              Params.BipartiteOffset,
                                              Params.Mask,
                                              Spec.Assigned16);
            } else if (Spec.Layout == PhNeonLayoutBipartite) {
                Edge = PhNeonAotMsrxBipartite(Keys,
                                              Output,
                                              VectorEnd16,
                                              Params.Seed1,
                                              Params.Seed2,
                                              Spec.Shift1,
                                              Params.BipartiteOffset,
                                              Spec.Assigned16);
            } else if (Spec.Assigned16 != FALSE) {
                Edge = PhNeonAotMsrxClassic16(Keys,
                                              Graph->Vertex16Pairs,
                                              VectorEnd16,
                                              Params.Seed1,
                                              Params.Seed2,
                                              Spec.Shift1,
                                              &Collided);
            } else {
                Edge = PhNeonAotMsrxClassic32(Keys,
                                              Graph->VertexPairs,
                                              VectorEnd16,
                                              Params.Seed1,
                                              Params.Seed2,
                                              Spec.Shift1,
                                              &Collided);
            }
            RanVector16 = TRUE;
        }
#ifdef PH_HAS_RAWDOG_JIT
        else if (ExecMode != PhNeonExecForceAot) {
            PPH_NEON_RAWDOG_KERNEL Kernel;

            Kernel = PhNeonLookupOrEmitRawDogKernel(
                Graph,
                &Spec,
                NumberOfKeys,
                (ExecMode == PhNeonExecForceRawDog));
            if (Kernel != NULL) {
                ULONG BlocksCompleted;

                BlocksCompleted = Kernel((const uint32_t *)Keys,
                                         Output,
                                         Blocks16,
                                         &Params);
                Graph->Flags.UsedNeonRawDogKernel = TRUE;
                Edge = BlocksCompleted << 4;
                Collided = (BlocksCompleted < Blocks16);
                RanVector16 = TRUE;
            }
        }
#endif

        if (RanVector16 == FALSE) {
            //
            // The forced runner must exercise generated code for every
            // complete block.  Only automatic dispatch may fall back.
            //

            if (ExecMode == PhNeonExecForceRawDog) {
                Graph->Flags.UsedNeonHashFunction = FALSE;
                Result = PH_E_SYSTEM_CALL_FAILED;
                goto Finished;
            }
            Edge = PhNeonRunAotGeneral16(Keys,
                                         Output,
                                         VectorEnd16,
                                         &Spec,
                                         &Params,
                                         Variant,
                                         &Collided);
        }
    }

    if (Collided == FALSE && Edge < VectorEnd4) {
        Edge = PhNeonRunCleanup4(Keys,
                                 Output,
                                 Edge,
                                 VectorEnd4,
                                 &Spec,
                                 &Params);
    }

    for (; Edge < NumberOfKeys; Edge++) {
        Key = Keys[Edge];
        if (Spec.Assigned16 != FALSE) {
            VERTEX16_PAIR Pair;

            if (Spec.Layout != PhNeonLayoutClassicPow2) {
                Pair.AsULong = PhChm01HashPair16(Table,
                                                 Key,
                                                 &Graph->FirstSeed,
                                                 (USHORT)Table->HashMask);
            } else {
                Pair.AsULong = SeededHash16ExRoutines[Table->HashFunctionId](
                    Key,
                    &Graph->FirstSeed,
                    (USHORT)Table->HashMask);
                if (Pair.Vertex1 == Pair.Vertex2) {
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                    break;
                }
            }
            Graph->Vertex16Pairs[Edge] = Pair;
        } else {
            VERTEX_PAIR Pair;

            if (Spec.Layout != PhNeonLayoutClassicPow2) {
                Pair.AsULongLong = PhChm01HashPair32(Table,
                                                     Key,
                                                     &Graph->FirstSeed,
                                                     Table->HashMask);
            } else {
                Pair.AsULongLong = SeededHashExRoutines[Table->HashFunctionId](
                    Key,
                    &Graph->FirstSeed,
                    Table->HashMask);
                if (Pair.Vertex1 == Pair.Vertex2) {
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                    break;
                }
            }
            Graph->VertexPairs[Edge] = Pair;
        }
    }

Finished:
    STOP_GRAPH_COUNTER(HashKeys);
    EVENT_WRITE_GRAPH(HashKeys);
    return GraphPostHashKeys(Result, Graph);
}

//
// The public solver always selects the native store policy.  The private
// parity runner can also exercise both policies on the same ARM64 core.
//

_Use_decl_annotations_
HRESULT
GraphHashKeysNeonWithMode(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys,
    PH_NEON_EXEC_MODE ExecMode,
    PH_NEON_STORE_MODE StoreMode
    )
{
    if (StoreMode == PhNeonStoreAuto && NumberOfKeys >= 4u &&
        !IsUsingAssigned16(Graph) && PhNeonPreferSt2ForAssigned32()) {
        StoreMode = PhNeonStoreSt2;
    }

    switch ((ULONG)Graph->Context->Table->HashFunctionId) {
        case PerfectHashHashMultiplyShiftRFunctionId:
            return HashKeysNeonDispatch(Graph,
                                        NumberOfKeys,
                                        Keys,
                                        PhNeonMultiplyShiftR,
                                        ExecMode,
                                        StoreMode);
        case PerfectHashHashMultiplyShiftRXFunctionId:
            return HashKeysNeonDispatch(Graph,
                                        NumberOfKeys,
                                        Keys,
                                        PhNeonMultiplyShiftRX,
                                        ExecMode,
                                        StoreMode);
        case PerfectHashHashMulshrolate2RXFunctionId:
            return HashKeysNeonDispatch(Graph,
                                        NumberOfKeys,
                                        Keys,
                                        PhNeonMulshrolate2RX,
                                        ExecMode,
                                        StoreMode);
        case PerfectHashHashMulshrolate4RXFunctionId:
            return HashKeysNeonDispatch(Graph,
                                        NumberOfKeys,
                                        Keys,
                                        PhNeonMulshrolate4RX,
                                        ExecMode,
                                        StoreMode);
        case PerfectHashHashXorShiftMultiplyRXFunctionId:
            return HashKeysNeonDispatch(Graph,
                                        NumberOfKeys,
                                        Keys,
                                        PhNeonXorShiftMultiplyRX,
                                        ExecMode,
                                        StoreMode);
        case PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId:
            return HashKeysNeonDispatch(Graph,
                                        NumberOfKeys,
                                        Keys,
                                        PhNeonMultiplyXorShiftMultiplyRX,
                                        ExecMode,
                                        StoreMode);
        default:
            return IsUsingAssigned16(Graph)
                ? GraphHashKeys16(Graph, NumberOfKeys, Keys)
                : GraphHashKeys(Graph, NumberOfKeys, Keys);
    }
}

_Use_decl_annotations_
HRESULT
GraphHashKeys_NEON(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    return GraphHashKeysNeonWithMode(Graph,
                                     NumberOfKeys,
                                     Keys,
                                     PhNeonExecAuto,
                                     PhNeonStoreAuto);
}

_Use_decl_annotations_
HRESULT
GraphHashKeysNeonAot(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    return GraphHashKeysNeonWithMode(Graph,
                                     NumberOfKeys,
                                     Keys,
                                     PhNeonExecForceAot,
                                     PhNeonStoreAuto);
}

_Use_decl_annotations_
HRESULT
GraphHashKeysNeonRawDog(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    return GraphHashKeysNeonWithMode(Graph,
                                     NumberOfKeys,
                                     Keys,
                                     PhNeonExecForceRawDog,
                                     PhNeonStoreAuto);
}

#endif

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    GraphNeon.c

Abstract:

    Four-lane ARM64 key hashing for the curated symmetric PerfectHash solvers:
    MultiplyShiftR, MultiplyShiftRX, Mulshrolate2RX, Mulshrolate4RX,
    XorShiftMultiplyRX, and MultiplyXorShiftMultiplyRX.

--*/

#include "stdafx.h"

#ifdef PH_HAS_ARM64_NEON

#include <arm_neon.h>
#include "PerfectHashEventsPrivate.h"

#ifdef PH_LINUX
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

typedef enum _PH_NEON_HASH_VARIANT {
    PhNeonMultiplyShift = 0,
    PhNeonMulshrolate2RX,
    PhNeonMulshrolate4RX,
    PhNeonXorShiftMultiplyRX,
    PhNeonMultiplyXorShiftMultiplyRX,
} PH_NEON_HASH_VARIANT;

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
    // Advanced SIMD is part of the Apple arm64 ABI.
    return TRUE;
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

FORCEINLINE
HRESULT
HashKeysNeon(
    _In_ PGRAPH Graph,
    _In_ ULONG NumberOfKeys,
    _In_reads_(NumberOfKeys) PKEY Keys,
    _In_ PH_NEON_HASH_VARIANT Variant
    )
{
    PPERFECT_HASH_TABLE Table;
    BOOL Assigned16;
    BOOLEAN UsingFastRange;
    BOOLEAN UsingBipartite;
    ULONG Mask;
    ULONG Seed1;
    ULONG Seed2;
    ULONG Seed4;
    ULONG Seed5;
    ULONG_BYTES Seed3;
    ULONG Shift1;
    ULONG Shift2;
    uint32x4_t MaskVector;
    uint32x4_t Mask16Vector;
    uint32x4_t BipartiteOffsetVector;
    int32x4_t ShiftVector1;
    int32x4_t ShiftVector2;
    int32x4_t RotateRight1;
    int32x4_t RotateLeft1;
    int32x4_t RotateRight2;
    int32x4_t RotateLeft2;
    int32x4_t FrRotateRight1;
    int32x4_t FrRotateLeft1;
    ULONG VectorEnd;
    EDGE Edge;
    KEY Key;
    HRESULT Result;

    DECL_GRAPH_COUNTER_LOCAL_VARS();

    Table = Graph->Context->Table;
    Assigned16 = IsUsingAssigned16(Graph);
    UsingFastRange = (Table->State.UsingFastRange != FALSE);
    UsingBipartite = (Table->State.UsingBipartite != FALSE);
    Mask = Table->HashMask;
    Seed1 = Graph->Seed1;
    Seed2 = Graph->Seed2;
    Seed4 = (Graph->NumberOfSeeds >= 4) ? Graph->Seed4 : 0;
    Seed5 = (Graph->NumberOfSeeds >= 5) ? Graph->Seed5 : 0;
    VectorEnd = NumberOfKeys & ~3u;
    Key = NumberOfKeys ? Keys[NumberOfKeys - 1] : 0;
    Result = S_OK;

    Seed3.AsULong = Graph->Seed3;
    Shift1 = Seed3.Byte1 & 31;
    Shift2 = Seed3.Byte2 & 31;
    if (!UsingFastRange &&
        Table->HashFunctionId != PerfectHashHashMultiplyShiftRFunctionId) {

        //
        // RX variants use Seed3.Byte1 as the final shift on both legs and omit
        // an explicit AND mask.
        //

        Shift2 = Shift1;
        Mask = Assigned16 ? 0xffffu : 0xffffffffu;
    }
    MaskVector = vdupq_n_u32(Mask);
    Mask16Vector = vdupq_n_u32(0xffffu);
    BipartiteOffsetVector = vdupq_n_u32(Table->HashModulus);
    ShiftVector1 = vdupq_n_s32(-(int32_t)Shift1);
    ShiftVector2 = vdupq_n_s32(-(int32_t)Shift2);
    RotateRight1 = vdupq_n_s32(-(int32_t)(Seed3.Byte2 & 31));
    RotateRight2 = vdupq_n_s32(-(int32_t)(Seed3.Byte3 & 31));
    RotateLeft1 = vaddq_s32(RotateRight1, vdupq_n_s32(32));
    RotateLeft2 = vaddq_s32(RotateRight2, vdupq_n_s32(32));
    FrRotateRight1 = vdupq_n_s32(-(int32_t)(Seed3.Byte1 & 31));
    FrRotateLeft1 = vaddq_s32(FrRotateRight1, vdupq_n_s32(32));

    Graph->Flags.UsedNeonHashFunction = (VectorEnd != 0);
    START_GRAPH_COUNTER();

    for (Edge = 0; Edge < VectorEnd; Edge += 4) {
        uint32x4_t Input;
        uint32x4_t Vertex1;
        uint32x4_t Vertex2;

        Input = vld1q_u32((const uint32_t *)&Keys[Edge]);

        if (Variant == PhNeonXorShiftMultiplyRX) {
            Vertex1 = vmulq_n_u32(
                veorq_u32(Input, vshlq_u32(Input, RotateRight1)),
                Seed1);
            Vertex2 = vmulq_n_u32(
                veorq_u32(Input, vshlq_u32(Input, RotateRight2)),
                Seed2);
        } else {
            Vertex1 = vmulq_n_u32(Input, Seed1);
            Vertex2 = vmulq_n_u32(Input, Seed2);

            if (UsingFastRange &&
                Table->HashFunctionId ==
                    PerfectHashHashMultiplyShiftRFunctionId) {
                Vertex1 = vorrq_u32(vshlq_u32(Vertex1, FrRotateRight1),
                                    vshlq_u32(Vertex1, FrRotateLeft1));
                Vertex2 = vorrq_u32(vshlq_u32(Vertex2, RotateRight1),
                                    vshlq_u32(Vertex2, RotateLeft1));
            } else if (Variant == PhNeonMulshrolate2RX ||
                       Variant == PhNeonMulshrolate4RX) {
                Vertex1 = vorrq_u32(vshlq_u32(Vertex1, RotateRight1),
                                    vshlq_u32(Vertex1, RotateLeft1));
                Vertex2 = vorrq_u32(vshlq_u32(Vertex2, RotateRight2),
                                    vshlq_u32(Vertex2, RotateLeft2));
                if (Variant == PhNeonMulshrolate4RX) {
                    Vertex1 = vmulq_n_u32(Vertex1, Seed4);
                    Vertex2 = vmulq_n_u32(Vertex2, Seed5);
                }
            } else if (Variant == PhNeonMultiplyXorShiftMultiplyRX) {
                Vertex1 = vmulq_n_u32(
                    veorq_u32(Vertex1, vshlq_u32(Vertex1, RotateRight1)),
                    Seed4);
                Vertex2 = vmulq_n_u32(
                    veorq_u32(Vertex2, vshlq_u32(Vertex2, RotateRight2)),
                    Seed5);
            }
        }

        if (UsingFastRange) {
            Vertex1 = PhNeonFastRange32(Vertex1, MaskVector);
            Vertex2 = vaddq_u32(PhNeonFastRange32(Vertex2, MaskVector),
                                MaskVector);
            if (Assigned16) {
                Vertex1 = vandq_u32(Vertex1, Mask16Vector);
                Vertex2 = vandq_u32(Vertex2, Mask16Vector);
            }
        } else {
            Vertex1 = vandq_u32(MaskVector, vshlq_u32(Vertex1, ShiftVector1));
            Vertex2 = vandq_u32(MaskVector, vshlq_u32(Vertex2, ShiftVector2));

            if (UsingBipartite) {
                Vertex2 = vaddq_u32(Vertex2, BipartiteOffsetVector);
                if (Assigned16) {
                    Vertex1 = vandq_u32(Vertex1, Mask16Vector);
                    Vertex2 = vandq_u32(Vertex2, Mask16Vector);
                }
            } else if (vmaxvq_u32(vceqq_u32(Vertex1, Vertex2))) {
                // Replay this group below to report the first colliding key.
                break;
            }
        }

        if (Assigned16) {
            vst1q_u32((uint32_t *)&Graph->Vertex16Pairs[Edge],
                      vsliq_n_u32(Vertex1, Vertex2, 16));
        } else {
            uint32x4x2_t Pairs;
            Pairs.val[0] = Vertex1;
            Pairs.val[1] = Vertex2;
            vst2q_u32((uint32_t *)&Graph->VertexPairs[Edge], Pairs);
        }
    }

    for (; Edge < NumberOfKeys; Edge++) {
        Key = Keys[Edge];
        if (Assigned16) {
            VERTEX16_PAIR Pair;
            if (UsingFastRange || UsingBipartite) {
                Pair.AsULong = PhChm01HashPair16(Table,
                                                 Key,
                                                 &Graph->FirstSeed,
                                                 (USHORT)Table->HashMask);
            } else {
                Pair.AsULong = SeededHash16ExRoutines[Table->HashFunctionId](
                    Key, &Graph->FirstSeed, (USHORT)Table->HashMask);
                if (Pair.Vertex1 == Pair.Vertex2) {
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                    break;
                }
            }
            Graph->Vertex16Pairs[Edge] = Pair;
        } else {
            VERTEX_PAIR Pair;
            if (UsingFastRange || UsingBipartite) {
                Pair.AsULongLong = PhChm01HashPair32(Table,
                                                     Key,
                                                     &Graph->FirstSeed,
                                                     Table->HashMask);
            } else {
                Pair.AsULongLong = SeededHashExRoutines[Table->HashFunctionId](
                    Key, &Graph->FirstSeed, Table->HashMask);
                if (Pair.Vertex1 == Pair.Vertex2) {
                    Result = PH_E_GRAPH_VERTEX_COLLISION_FAILURE;
                    break;
                }
            }
            Graph->VertexPairs[Edge] = Pair;
        }
    }

    STOP_GRAPH_COUNTER(HashKeys);
    EVENT_WRITE_GRAPH(HashKeys);
    return GraphPostHashKeys(Result, Graph);
}

_Use_decl_annotations_
HRESULT
GraphHashKeys_NEON(
    PGRAPH Graph,
    ULONG NumberOfKeys,
    PKEY Keys
    )
{
    switch ((ULONG)Graph->Context->Table->HashFunctionId) {
        case PerfectHashHashMultiplyShiftRFunctionId:
        case PerfectHashHashMultiplyShiftRXFunctionId:
            return HashKeysNeon(Graph, NumberOfKeys, Keys, PhNeonMultiplyShift);
        case PerfectHashHashMulshrolate2RXFunctionId:
            return HashKeysNeon(Graph,
                                NumberOfKeys,
                                Keys,
                                PhNeonMulshrolate2RX);
        case PerfectHashHashMulshrolate4RXFunctionId:
            return HashKeysNeon(Graph,
                                NumberOfKeys,
                                Keys,
                                PhNeonMulshrolate4RX);
        case PerfectHashHashXorShiftMultiplyRXFunctionId:
            return HashKeysNeon(Graph,
                                NumberOfKeys,
                                Keys,
                                PhNeonXorShiftMultiplyRX);
        case PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId:
            return HashKeysNeon(Graph,
                                NumberOfKeys,
                                Keys,
                                PhNeonMultiplyXorShiftMultiplyRX);
        default:
            return IsUsingAssigned16(Graph)
                ? GraphHashKeys16(Graph, NumberOfKeys, Keys)
                : GraphHashKeys(Graph, NumberOfKeys, Keys);
    }
}

#endif

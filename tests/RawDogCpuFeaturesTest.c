/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    RawDogCpuFeaturesTest.c

Abstract:

    CPU feature masking and compiled RawDog machine-code inspection helpers
    for Online JIT unit tests across x86-64 and ARM64.

--*/

#include "stdafx.h"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include "PerfectHashOnlineJitPrivate.h"
#include "RawDogCpuFeaturesTest.h"

#if defined(PH_LINUX) && (defined(__aarch64__) || defined(_M_ARM64))
BOOL
PhTestPilotHasNeon(
    VOID
    );
#endif

#if defined(__x86_64__) || defined(_M_X64)

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("xsave")))
#endif
int
CanExecuteAvx512F(
    PH_ONLINE_JIT_TABLE *Table
    )
{
    PRTL_CPU_FEATURES Features = &Table->Table->Rtl->CpuFeatures;
    return (Features->AVX512F &&
            Features->OSXSAVE &&
            (_xgetbv(0) & 0xe6) == 0xe6);
}

//
// Mask the optional extensions beyond the x4 or x16 kernel's requirements.
// The test owns the table and compiles it synchronously.
//

int32_t
CompileRawDogWithMinimumFeatures(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_TABLE *Table,
    uint32_t Width,
    PH_ONLINE_JIT_MAX_ISA MaxIsa
    )
{
    PRTL_CPU_FEATURES Features = &Table->Table->Rtl->CpuFeatures;
    RTL_CPU_FEATURES_F7_EBX Saved = Features->F7Ebx;
    PH_ONLINE_JIT_COMPILE_FLAGS Flags = { 0 };
    int32_t Result;

    if (Width == 4) {
        Features->AVX512F = FALSE;
    } else if (Width == 16) {
        Features->AVX512DQ = FALSE;
        Features->AVX512BW = FALSE;
        Features->AVX512VL = FALSE;
    } else {
        return E_INVALIDARG;
    }
    Features->AVX2 = FALSE;
    Flags.StrictVectorWidth = 1;
    Result = PhOnlineJitCompileTableEx(
        Context,
        Table,
        PhOnlineJitBackendRawDogJit,
        Width,
        MaxIsa,
        &Flags,
        NULL,
        NULL
    );
    Features->F7Ebx = Saved;
    return Result;
}

#endif

//
// The test owns this freshly compiled table. Swap the entry point and
// advertised size together to exercise native and legacy dispatch.
//

void *
ExchangeRawDogOutputBatch(
    PH_ONLINE_JIT_TABLE *Table,
    void *Function,
    int Legacy
    )
{
    PPERFECT_HASH_TABLE_JIT Jit = Table->Table->Jit;
    PVOID Saved = Jit->Output32BatchFunction;

    Jit->Output32BatchFunction = Function;
    Jit->SizeOfStruct = sizeof(*Jit);
    if (Legacy) {
#if defined(PH_WINDOWS) && defined(_M_X64)
        Jit->SizeOfStruct = FIELD_OFFSET(PERFECT_HASH_TABLE_JIT,
                                          RawDogX64Unwind[4]);
#else
        Jit->SizeOfStruct = FIELD_OFFSET(PERFECT_HASH_TABLE_JIT,
                                          Output32BatchFunction);
#endif
    }
    return Saved;
}

int
InspectRawDogBatch(
    PH_ONLINE_JIT_TABLE *Table,
    uint32_t ExpectedWidth,
    int InspectOutputs,
    RAWDOG_TEST_KERNEL_INFO *Out
    )
{
    PPERFECT_HASH_TABLE Inner;
    PPERFECT_HASH_TABLE_JIT Jit;
    const BYTE *Code;
    ULONG Offset;
    BOOLEAN SeenEntryBound = FALSE;
    BOOLEAN SeenKeyLoad = FALSE;
    ULONG FirstKeyLoadOffset = 0u;

    if (!Table || !Out) {
        return 0;
    }

    memset(Out, 0, sizeof(*Out));
    Inner = Table->Table;
    if (!Inner || !Inner->Jit) {
        return 0;
    }

    Out->UsingFastRange = Inner->State.UsingFastRange;
    Out->UsingAsymmetricBipartite = Inner->State.UsingAsymmetricBipartite;
    Jit = Inner->Jit;
    Out->Index32Function = Jit->Index32Function;
    Out->Index32BatchFunction = Jit->Index32BatchFunction;
    Out->Index32x4Function = Jit->Index32x4Function;
    Out->Index32x8Function = Jit->Index32x8Function;
    Out->Index32x16Function = Jit->Index32x16Function;
    Out->Index32x4PtrFunction = Jit->Index32x4PtrFunction;
    Out->Index32x8PtrFunction = Jit->Index32x8PtrFunction;
    Out->Index32x16PtrFunction = Jit->Index32x16PtrFunction;

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(PH_WINDOWS)
    Out->HostHasNeon =
        IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE) ? 1u : 0u;
#elif defined(PH_LINUX)
    Out->HostHasNeon = (PhTestPilotHasNeon() != FALSE) ? 1u : 0u;
#elif defined(__ARM_NEON)
    Out->HostHasNeon = 1u;
#else
    Out->HostHasNeon = 0u;
#endif
#elif !(defined(__x86_64__) || defined(_M_X64))
    UNREFERENCED_PARAMETER(SeenEntryBound);
    UNREFERENCED_PARAMETER(SeenKeyLoad);
    UNREFERENCED_PARAMETER(FirstKeyLoadOffset);
#endif

    Code = InspectOutputs ? (const BYTE *)Jit->Output32BatchFunction :
                            (const BYTE *)Jit->Index32BatchFunction;
    Out->BatchCode = Code;
    if (!Code || !Jit->Flags.Index32BatchCompiled) {
        return 1;
    }

#if defined(__aarch64__) || defined(_M_ARM64)
    for (Offset = 0u; Offset + 8u <= 4096u; Offset += 4u) {
        ULONG Word = 0u;
        ULONG NextWord = 0u;
        ULONG CmpImmWord;

        memcpy(&Word, Code + Offset, sizeof(Word));
        memcpy(&NextWord, Code + Offset + 4u, sizeof(NextWord));
        if (Word == 0u) {
            break;
        }
        CmpImmWord = 0xF100005Fu | ((ExpectedWidth & 0xFFFu) << 10);
        if (!SeenEntryBound &&
            ExpectedWidth > 1u &&
            Word == CmpImmWord &&
            (NextWord & 0xFF80001Fu) == 0x54000003u) {
            SeenEntryBound = TRUE;
            Out->BatchHasBoundCheck = 1u;
        } else if (SeenEntryBound &&
                   !SeenKeyLoad &&
                   (Offset & 63u) == 0u &&
                   Word == 0x3DC00000u) {
            SeenKeyLoad = TRUE;
            FirstKeyLoadOffset = Offset;
        } else if (SeenKeyLoad && (Word & 0xFFE0FC00u) == 0x2EA0C000u) {
            // umull Vd.2d, Vn.2s, Vm.2s
            ULONG Src = (Word >> 5) & 31u;
            ULONG RangeVec = (Word >> 16) & 31u;

            if (Src == 1u) {
                Out->BatchBank1RangeVec = RangeVec;
            } else if (Src == 2u) {
                Out->BatchBank2RangeVec = RangeVec;
            }
        } else if ((Word & 0xFFE0FC00u) == 0x4EA09C00u) {
            Out->BatchSimdLanes = 4u;
            Out->BatchVecMulCount++;
        } else if (SeenEntryBound &&
                   SeenKeyLoad &&
                   Out->BatchVecMulCount > 0u &&
                   ExpectedWidth > 1u &&
                   Word == CmpImmWord &&
                   (NextWord & 0xFF80001Fu) == 0x54800002u) {
            int32_t Imm19 = (int32_t)((NextWord >> 5) & 0x7FFFFu) - 0x80000;
            int32_t Target = (int32_t)(Offset + 4u) + (Imm19 * 4);
            if (Target == (int32_t)FirstKeyLoadOffset) {
                Out->BatchHasBackEdge = 1u;
                break;
            }
        } else if (ExpectedWidth == 1u && Word == 0xD65F03C0u) {
            break;
        }
    }
#elif defined(__x86_64__) || defined(_M_X64)
    for (Offset = 0u; Offset + 10u <= 4096u; Offset++) {
        const BYTE *Op = Code + Offset;
        int32_t Rel32 = 0;

        if (Op[0] == 0u && Op[1] == 0u && Op[2] == 0u && Op[3] == 0u &&
            Op[4] == 0u && Op[5] == 0u && Op[6] == 0u && Op[7] == 0u) {
            break;
        }
        if (!SeenEntryBound &&
            ExpectedWidth > 1u &&
            Op[0] == 0x49u && Op[1] == 0x83u &&
            Op[2] == 0xFBu && Op[3] == (BYTE)ExpectedWidth &&
            Op[4] == 0x0Fu && Op[5] == 0x82u) {
            memcpy(&Rel32, Op + 6u, sizeof(Rel32));
            if (Rel32 > 0) {
                SeenEntryBound = TRUE;
                Out->BatchHasBoundCheck = 1u;
            }
        } else if (SeenEntryBound &&
                   !SeenKeyLoad &&
                   (Offset & 31u) == 0u &&
                   ((Op[0] == 0xC4u &&
                     Op[1] == 0xC1u &&
                     (Op[2] == 0x7Au || Op[2] == 0x7Eu) &&
                     Op[3] == 0x6Fu &&
                     Op[4] == 0x00u) ||
                    (Op[0] == 0x62u &&
                     Op[1] == 0xD1u &&
                     Op[2] == 0x7Eu &&
                     Op[3] == 0x48u &&
                     Op[4] == 0x6Fu &&
                     Op[5] == 0x00u))) {
            SeenKeyLoad = TRUE;
            FirstKeyLoadOffset = Offset;
        } else if (SeenKeyLoad &&
                   ((Op[0] == 0xC4u && (Op[1] & 0xDFu) == 0xC1u &&
                     Op[3] == 0xF4u) ||
                    (Op[0] == 0x62u && (Op[1] & 0xDFu) == 0xD1u &&
                     Op[4] == 0xF4u))) {
            //
            // VPMULUDQ even lanes use vec1/vec2 as destinations. The
            // inverted B bit extends the ModRM range register to vec8+.
            //

            ULONG ModRm = Op[(Op[0] == 0xC4u) ? 4u : 5u];
            ULONG Dst = (ModRm >> 3) & 7u;
            ULONG RangeVec = (ModRm & 7u) | ((Op[1] & 0x20u) ? 0u : 8u);

            if (Dst == 1u) {
                Out->BatchBank1RangeVec = RangeVec;
            } else if (Dst == 2u) {
                Out->BatchBank2RangeVec = RangeVec;
            }
        } else if ((Op[0] == 0xC4u &&
                    (Op[1] & 0x5Fu) == 0x42u &&
                    (Op[2] & 0xFBu) == 0x79u &&
                    Op[3] == 0x58u &&
                    (Op[4] & 0xC0u) == 0xC0u) ||
                   (Op[0] == 0xC4u &&
                    (Op[1] & 0x5Fu) == 0x43u &&
                    (Op[2] & 0x83u) == 0x01u &&
                    Op[3] == 0x02u &&
                    (Op[4] & 0xC0u) == 0xC0u &&
                    (Op[5] == 0x0Au || Op[5] == 0xAAu))) {
            Out->BatchHasAvx2Ops = 1u;
        } else if (Op[0] == 0xC4u &&
                   (Op[1] & 0x5Fu) == 0x42u &&
                   (Op[2] & 0x83u) == 0x01u &&
                   Op[3] == 0x40u &&
                   (Op[4] & 0xC0u) == 0xC0u) {
            Out->BatchSimdLanes = (Op[2] & 4u) ? 8u : 4u;
            Out->BatchVecMulCount++;
        } else if (Op[0] == 0x62u &&
                   (Op[1] & 0x5Fu) == 0x52u &&
                   (Op[2] & 0x87u) == 0x05u &&
                   Op[3] == 0x48u &&
                   Op[4] == 0x40u &&
                   (Op[5] & 0xC0u) == 0xC0u) {
            Out->BatchSimdLanes = 16u;
            Out->BatchVecMulCount++;
        } else if (SeenEntryBound &&
                   SeenKeyLoad &&
                   Out->BatchVecMulCount > 0u &&
                   ExpectedWidth > 1u &&
                   Op[0] == 0x49u && Op[1] == 0x83u &&
                   Op[2] == 0xFBu && Op[3] == (BYTE)ExpectedWidth &&
                   Op[4] == 0x0Fu && Op[5] == 0x83u) {
            memcpy(&Rel32, Op + 6u, sizeof(Rel32));
            if (Rel32 < 0) {
                int32_t Target = (int32_t)(Offset + 10u) + Rel32;
                if (Target == (int32_t)FirstKeyLoadOffset) {
                    Out->BatchHasBackEdge = 1u;
                    break;
                }
            }
        }
    }
#else
    UNREFERENCED_PARAMETER(ExpectedWidth);
#endif

    return 1;
}

int
InspectRawDogCompiledKernels(
    PH_ONLINE_JIT_TABLE *Table,
    uint32_t ExpectedWidth,
    RAWDOG_TEST_KERNEL_INFO *Out
    )
{
    return InspectRawDogBatch(Table, ExpectedWidth, 0, Out);
}

#define TEST_MIB (1024u * 1024u)

int
TestSymmetricCacheSlices(
    VOID
    )
{
    RTL_CACHE_TOPOLOGY Topology = { 0 };
    RTL_AFFINITY_CANDIDATE Cpus[4];
    ULONG Index;

    RtlRecordCache(&Topology, 1, 32768);
    RtlRecordCache(&Topology, 2, TEST_MIB);
    for (Index = 0; Index < 4; Index++) {
        RTL_AFFINITY_CANDIDATE Cpu = {
            1, 0, 0, Index * 8, 32 * TEST_MIB, TRUE
        };
        Cpus[Index] = Cpu;
        RtlRecordCache(&Topology, 3, Cpu.L3SizeInBytes);
    }
    RtlRecordCache(&Topology, 3, 0);
    if (RtlHasAsymmetricL3Cache(&Topology) ||
        Topology.L1DataCacheSizeInBytes != 32768 ||
        Topology.L2MaxCoreSizeInBytes != TEST_MIB ||
        Topology.L3MinSliceSizeInBytes != 32 * TEST_MIB ||
        Topology.L3MaxSliceSizeInBytes != 32 * TEST_MIB ||
        Topology.L3TotalSizeInBytes != 128 * TEST_MIB ||
        RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 4, 0) !=
        &Cpus[3]) {
        return __LINE__;
    }
    return 0;
}

int
TestAsymmetricCacheSlices(
    int Reversed
    )
{
    static const ULONG Bytes[] = {
        0, TEST_MIB, TEST_MIB + 1, 2 * TEST_MIB, 48 * TEST_MIB, 80 * TEST_MIB
    };
    RTL_CACHE_TOPOLOGY Topology = { 0 };
    RTL_AFFINITY_CANDIDATE Cpus[2] = {
        { 1, 0, 0, 0, 0, TRUE },
        { 1, 1, 0, 16, 0, TRUE }
    };
    ULONG Index;
    ULONG Large = Reversed ? 1 : 0;
    ULONG Small = 1 - Large;

    Cpus[Large].L3SizeInBytes = 96 * TEST_MIB;
    Cpus[Small].L3SizeInBytes = 32 * TEST_MIB;
    RtlRecordCache(&Topology, 2, TEST_MIB);
    RtlRecordCache(&Topology, 2, TEST_MIB / 2);
    RtlRecordCache(&Topology, 3, Cpus[0].L3SizeInBytes);
    RtlRecordCache(&Topology, 3, Cpus[1].L3SizeInBytes);
    if (!RtlHasAsymmetricL3Cache(&Topology) ||
        Topology.L3TotalSizeInBytes != 128 * TEST_MIB) {
        return __LINE__;
    }
    for (Index = 0; Index < ARRAYSIZE(Bytes); Index++) {
        ULONG Expected = Bytes[Index] > TEST_MIB ? Large : Small;

        if (RtlSelectPreferredAffinityForWorkingSet(&Topology,
                                                    Cpus,
                                                    2,
                                                    Bytes[Index]) !=
            &Cpus[Expected]) {
            return __LINE__;
        }
    }

    Cpus[Small].Permitted = FALSE;
    if (RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 2, 0) !=
        &Cpus[Large]) {
        return __LINE__;
    }
    Cpus[Small].Permitted = TRUE;
    Cpus[Large].Permitted = FALSE;
    if (RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 2,
                                                48 * TEST_MIB) !=
        &Cpus[Small]) {
        return __LINE__;
    }
    Cpus[Small].Permitted = FALSE;
    if (RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 2, 0)) {
        return __LINE__;
    }
    return 0;
}

int
TestHybridCacheAffinity(
    VOID
    )
{
    RTL_CACHE_TOPOLOGY Topology = { 0 };
    RTL_AFFINITY_CANDIDATE Cpus[] = {
        { 0, 255, 0, 0,  8 * TEST_MIB, TRUE },
        { 1, 0,   1, 0, 32 * TEST_MIB, TRUE },
        { 1, 1,   1, 4, 32 * TEST_MIB, TRUE },
        { 1, 1,   0, 8, 32 * TEST_MIB, TRUE },
        { 0, 255, 0, 9, 64 * TEST_MIB, TRUE }
    };
    ULONG Index;

    RtlRecordCache(&Topology, 2, TEST_MIB);
    RtlRecordCache(&Topology, 3, 8 * TEST_MIB);
    RtlRecordCache(&Topology, 3, 32 * TEST_MIB);
    RtlRecordCache(&Topology, 3, 64 * TEST_MIB);
    for (Index = 0; Index < 2; Index++) {
        ULONG Bytes = Index * 2 * TEST_MIB;

        if (RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 5,
                                                    Bytes) != &Cpus[3]) {
            return __LINE__;
        }
    }
    Cpus[3].Permitted = FALSE;
    if (RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 5, 0) !=
        &Cpus[2]) {
        return __LINE__;
    }
    Cpus[1].SchedulingClass = 1;
    if (RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 5, 0) !=
        &Cpus[1]) {
        return __LINE__;
    }

    //
    // E-cores own both global extremes. The permitted P-cores still have
    // a choice between 16 and 32 MiB. Give each disfavored slice a higher
    // scheduling class to ensure it cannot override the size preference.
    //

    Cpus[1].L3SizeInBytes = 16 * TEST_MIB;
    Cpus[2].SchedulingClass = 2;
    if (RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 5,
                                                TEST_MIB) != &Cpus[1]) {
        return __LINE__;
    }
    Cpus[1].SchedulingClass = 3;
    if (RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 5,
                                                TEST_MIB + 1) != &Cpus[2]) {
        return __LINE__;
    }
    Cpus[0].Permitted = FALSE;
    Cpus[4].Permitted = FALSE;
    Cpus[3].Permitted = TRUE;
    Cpus[3].L3SizeInBytes = 0;
    Cpus[3].SchedulingClass = 255;
    if (RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 5, 0) !=
        &Cpus[1] ||
        RtlSelectPreferredAffinityForWorkingSet(&Topology, Cpus, 5,
                                                80 * TEST_MIB) != &Cpus[2]) {
        return __LINE__;
    }
    return 0;
}

#undef TEST_MIB

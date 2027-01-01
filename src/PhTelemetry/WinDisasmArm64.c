/*++

Copyright (c) 2026 PerfectHash contributors
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinDisasmArm64.c

Abstract:

    Plan a Windows A64 entry detour using only the supplied instruction
    bytes. Instruction addresses wrap modulo 2^64. Encodings and inline
    literals are little-endian regardless of the host architecture.

--*/

#include "WinHookPlan.h"
#include <string.h>

#define PH_A64_NOP 0xd503201fu

typedef enum _PH_A64_KIND {
    PhA64Copy,
    PhA64Jump,
    PhA64Call,
    PhA64Condition,
    PhA64Compare,
    PhA64Test,
    PhA64Address,
    PhA64Literal
} PH_A64_KIND;

typedef struct _PH_A64_INSTRUCTION {
    PH_A64_KIND Kind;
    uint32_t Word;
    uint32_t Bits;
    uint64_t Target;
} PH_A64_INSTRUCTION, *PPH_A64_INSTRUCTION;
typedef const PH_A64_INSTRUCTION *PCPH_A64_INSTRUCTION;

static
uint32_t
PhReadWord(
    _In_reads_bytes_(4) const uint8_t *Code
    )
{
    return (uint32_t)Code[0] | ((uint32_t)Code[1] << 8) |
           ((uint32_t)Code[2] << 16) | ((uint32_t)Code[3] << 24);
}

static
void
PhWriteWord(
    _Out_writes_bytes_(4) uint8_t *Code,
    _In_ uint32_t Word
    )
{
    Code[0] = (uint8_t)Word;
    Code[1] = (uint8_t)(Word >> 8);
    Code[2] = (uint8_t)(Word >> 16);
    Code[3] = (uint8_t)(Word >> 24);
}

static
int
PhIsLandingPad(
    _In_ uint32_t Word
    )
{
    return (Word & 0xffffff3fu) == 0xd503241fu && (Word & 0xc0u);
}

static
int
PhFitsImmediate(
    _In_ uint64_t Delta,
    _In_ uint32_t Bits
    )
{
    uint64_t Limit = UINT64_C(1) << (Bits + 1);

    //
    // All instruction displacements are multiples of four bytes. Bias
    // [-Limit, Limit) into a single unsigned interval.
    //
    return Delta + Limit < 2 * Limit;
}

static
uint64_t
PhSignExtend(
    _In_ uint32_t Value,
    _In_ uint32_t Bits
    )
{
    uint64_t Sign = UINT64_C(1) << (Bits - 1);

    return (Value ^ Sign) - Sign;
}

static
PH_A64_INSTRUCTION
PhDecodeArm64(
    _In_ uint32_t Word,
    _In_ uint64_t Pc
    )
{
    PH_A64_INSTRUCTION Insn = { PhA64Copy, Word, 19, 0 };
    uint32_t Immediate;
    uint64_t Delta;

    if ((Word & 0x7c000000u) == 0x14000000u) {
        Insn.Kind = Word >> 31 ? PhA64Call : PhA64Jump;
        Insn.Bits = 26;
    } else if ((Word & 0xff000000u) == 0x54000000u) {
        Insn.Kind = PhA64Condition;
    } else if ((Word & 0x7e000000u) == 0x34000000u) {
        Insn.Kind = PhA64Compare;
    } else if ((Word & 0x7e000000u) == 0x36000000u) {
        Insn.Kind = PhA64Test;
        Insn.Bits = 14;
    } else if ((Word & 0x3b000000u) == 0x18000000u) {
        Insn.Kind = PhA64Literal;
    } else if ((Word & 0x1f000000u) == 0x10000000u) {
        Insn.Kind = PhA64Address;
        Immediate = ((Word >> 3) & 0x1ffffcu) | ((Word >> 29) & 3);
        Delta = PhSignExtend(Immediate, 21);
        if (Word >> 31) {
            Pc &= ~UINT64_C(0xfff);
            Delta <<= 12;
        }
        Insn.Target = Pc + Delta;
        return Insn;
    } else {
        return Insn;
    }

    Immediate = Insn.Bits == 26 ? Word : Word >> 5;
    Immediate &= (1u << Insn.Bits) - 1;
    Insn.Target = Pc + (PhSignExtend(Immediate, Insn.Bits) << 2);
    return Insn;
}

static
uint32_t
PhCheckPrefix(
    _In_ uint32_t Word,
    _In_ size_t Offset
    )
{
    //
    // Register branches (including authenticated forms), exception
    // generation and permanently undefined encodings.
    //
    if ((Word & 0xfe000000u) == 0xd6000000u ||
        (Word & 0xff000000u) == 0xd4000000u ||
        (Word & 0xffff0000u) == 0) {
        return PH_HOOK_SKIP_EARLY_RET_OR_TRAP;
    }

    //
    // Leave pointer authentication, exclusive monitors and secondary
    // landing pads alone. Preserve ordinary hints from NOP through SEVL.
    //
    if (((Word & 0xfffffc1fu) == PH_A64_NOP && Word > 0xd50320bfu) ||
        (Word & 0xffff8000u) == 0xdac10000u ||
        (Word & 0xffe0fc00u) == 0x9ac03000u ||
        (Word & 0xff200400u) == 0xf8200400u ||
        (Word & 0x3f000000u) == 0x08000000u ||
        (Offset && PhIsLandingPad(Word)) ||
        (Word & 0xff000000u) == 0xdc000000u) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }
    return PH_HOOK_SKIP_NONE;
}

static
uint32_t
PhScanArm64(
    _In_reads_bytes_(Size) const uint8_t *Code,
    _In_ size_t Size,
    _In_ uint64_t Entry,
    _In_ uint32_t Start,
    _In_ uint32_t Width,
    _In_ int Live
    )
{
    PH_A64_INSTRUCTION Insn;
    uint64_t Patch = Entry + Start;
    size_t Offset;
    uint32_t Word;
    uint32_t Access;
    uint32_t Reason;

    for (Offset = Start; Offset < Start + Width; Offset += 4) {
        Word = PhReadWord(Code + Offset);
        Reason = PhCheckPrefix(Word, Offset);
        if (Reason) {
            return Reason;
        }
        if (Live && (Word & 0xfc000000u) == 0x94000000u &&
            Offset + 4 != Start + Width) {
            return PH_HOOK_SKIP_UNSUPPORTED_INSN;
        }
    }

    //
    // A live patch also affects later basic blocks, including code past
    // returns. The portable preview stops at the end of the first block
    // or 64 bytes. Calls, including BLR, can fall through on return.
    //
    if (!Live && Size > 64) {
        Size = 64;
    }
    for (Offset = 0; Offset < Size; Offset += 4) {
        Word = PhReadWord(Code + Offset);
        Insn = PhDecodeArm64(Word, Entry + Offset);
        if (Insn.Kind == PhA64Literal) {
            if (Live && (Word >> 30) != 3) {
                //
                // Integer opc=2 loads and sign extends a 32-bit word.
                // SIMD opc=2 loads the full 128-bit register.
                //
                Access = 4u << (Word >> 30);
                if (Access == 16 && !(Word & 0x04000000u)) {
                    Access = 4;
                }
                if (Insn.Target - Patch < Width ||
                    Patch - Insn.Target < Access) {
                    return PH_HOOK_SKIP_UNSUPPORTED_INSN;
                }
            }
        } else if (Insn.Kind != PhA64Copy && Insn.Kind != PhA64Address &&
                   Insn.Target != Entry && Insn.Target - Patch < Width) {
            return PH_HOOK_SKIP_INTERIOR_BRANCH;
        }
        if (!Live && (Insn.Kind == PhA64Jump ||
                      ((Word & 0xfe000000u) == 0xd6000000u &&
                       (Word & 0x00e00000u) != 0x00200000u))) {
            break;
        }
    }
    return PH_HOOK_SKIP_NONE;
}

static
void
PhLoadAddress(
    _Out_writes_bytes_(16) uint8_t *Out,
    _In_ uint32_t Register,
    _In_ uint64_t Address
    )
{
    uint32_t Index;
    uint32_t Op;
    uint32_t Half;

    for (Index = 0; Index < 4; Index++) {
        Op = Index ? 0xf2800000u : 0xd2800000u;
        Half = (uint32_t)(Address >> (16 * Index)) & 0xffffu;
        PhWriteWord(Out + 4 * Index,
                    Op | (Index << 21) | (Half << 5) | Register);
    }
}

static
uint32_t
PhFarJumpArm64(
    _Out_writes_bytes_(16) uint8_t *Out,
    _In_ uint64_t Target
    )
{
    //
    // LDR X16, #8 loads the target from the literal following BR X16.
    //

    PhWriteWord(Out, 0x58000050u);
    PhWriteWord(Out + 4, 0xd61f0200u);
    PhWriteWord(Out + 8, (uint32_t)Target);
    PhWriteWord(Out + 12, (uint32_t)(Target >> 32));
    return 16;
}

static
uint32_t
PhJumpArm64(
    _Out_writes_bytes_(16) uint8_t *Out,
    _In_ uint64_t Pc,
    _In_ uint64_t Target
    )
{
    uint64_t Delta = Target - Pc;

    if (PhFitsImmediate(Delta, 26)) {
        PhWriteWord(Out, 0x14000000u | ((uint32_t)(Delta >> 2) & 0x3ffffffu));
        return 4;
    }
    return PhFarJumpArm64(Out, Target);
}

static
uint32_t
PhExpandLiteral(
    _Out_writes_bytes_(20) uint8_t *Out,
    _In_ uint32_t Word,
    _In_ uint64_t Target
    )
{
    static const uint32_t Integer[] = { 0xb9400000u, 0xf9400000u, 0xb9800000u };
    static const uint32_t Vector[] = { 0xbd400000u, 0xfd400000u, 0x3dc00000u };
    uint32_t Opc = Word >> 30;
    uint32_t VectorLoad = Word & 0x04000000u;
    uint32_t Rt = Word & 31;
    uint32_t Base = VectorLoad || Rt == 31 ? 16 : Rt;
    uint32_t Op;

    if (Opc == 3) {
        //
        // Replace the PRFM hint with a NOP.
        //

        PhWriteWord(Out, PH_A64_NOP);
        return 4;
    }
    Op = VectorLoad ? Vector[Opc] : Integer[Opc];
    PhLoadAddress(Out, Base, Target);
    PhWriteWord(Out + 16, Op | (Base << 5) | Rt);
    return 20;
}

static
uint32_t
PhRelocateArm64(
    _In_ PH_A64_INSTRUCTION Insn,
    _In_ uint64_t Pc,
    _In_ uint64_t Resume,
    _In_ int Live,
    _Out_writes_bytes_(32) uint8_t *Out
    )
{
    uint32_t Word = Insn.Word;
    uint64_t Delta = Insn.Target - Pc;
    uint32_t Size;
    uint32_t Mask;

    switch (Insn.Kind) {
        case PhA64Copy:
            PhWriteWord(Out, Word);
            return 4;

        case PhA64Address:
            if ((Word & 31) == 31) {
                PhWriteWord(Out, PH_A64_NOP);
                return 4;
            }
            PhLoadAddress(Out, Word & 31, Insn.Target);
            return 16;

        case PhA64Jump:
            return PhJumpArm64(Out, Pc, Insn.Target);

        case PhA64Call:
            //
            // A suspended callee must never retain a return address into
            // a removable slab. Live calls always finish the stolen bytes.
            //
            if (Live) {
                PhLoadAddress(Out, 30, Resume);
                return 16 + PhJumpArm64(Out + 16, Pc + 16, Insn.Target);
            }
            if (PhFitsImmediate(Delta, 26)) {
                PhWriteWord(Out, 0x94000000u |
                            ((uint32_t)(Delta >> 2) & 0x3ffffffu));
                return 4;
            }
            //
            // ADR X30, #20 sets the return address past all three
            // instructions and the eight-byte literal.
            //

            PhWriteWord(Out, 0x100000beu);
            return 4 + PhFarJumpArm64(Out + 4, Insn.Target);

        default:
            break;
    }

    Mask = ((1u << Insn.Bits) - 1) << 5;
    Word &= ~Mask;
    if (PhFitsImmediate(Delta, Insn.Bits)) {
        PhWriteWord(Out, Word | ((uint32_t)(Delta << 3) & Mask));
        return 4;
    }
    if (Insn.Kind == PhA64Literal) {
        return PhExpandLiteral(Out, Word, Insn.Target);
    }

    //
    // Invert the test and skip the entire veneer including its literal.
    // Both AL and NV are unconditional in A64, so neither is invertible.
    //
    if (Insn.Kind == PhA64Condition && (Word & 14) == 14) {
        return PhJumpArm64(Out, Pc, Insn.Target);
    }
    Word ^= Insn.Kind == PhA64Condition ? 1u : 0x01000000u;
    Size = 4 + PhJumpArm64(Out + 4, Pc + 4, Insn.Target);
    PhWriteWord(Out, Word | (Size << 3));
    return Size;
}

static
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhPlanArm64(
    _In_reads_bytes_(AvailableBytes) const uint8_t *Code,
    _In_ size_t AvailableBytes,
    _In_ uint64_t TargetVa,
    _In_ uint64_t TrampolineSlotVa,
    _In_ uint64_t TrampolineBodyVa,
    _Out_ PPH_ARM64_PROLOGUE_PLAN Plan,
    _In_ int Live
    )
{
    PH_A64_INSTRUCTION Insn;
    uint32_t Start;
    uint32_t Width;
    uint32_t Offset;
    uint32_t Written = 0;
    uint64_t Resume;

    if (!Plan || (!Code && AvailableBytes) ||
        ((TargetVa | TrampolineSlotVa | TrampolineBodyVa) & 3)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    memset(Plan, 0, sizeof(*Plan));
    AvailableBytes &= ~(size_t)3;
    Start = AvailableBytes && PhIsLandingPad(PhReadWord(Code)) ? 4 : 0;
    Plan->PatchOffset = Start;
    Plan->UsesNearBranch =
        PhFitsImmediate(TrampolineSlotVa - (TargetVa + Start), 26);
    Width = Plan->UsesNearBranch ? 4 : 16;
    if (AvailableBytes < Start + Width) {
        Plan->SkipReason = PH_HOOK_SKIP_TOO_SMALL;
        return PH_TELEMETRY_SUCCESS;
    }
    Plan->SkipReason = PhScanArm64(Code, AvailableBytes, TargetVa, Start,
                                   Width, Live);
    if (Plan->SkipReason) {
        return PH_TELEMETRY_SUCCESS;
    }

    //
    // At most four 20-byte expansions plus a 16-byte jump fit exactly.
    // Only a final live BL can grow to 32 bytes. Its return jumps directly
    // to Resume, so no tail is needed when it consumes the remaining space.
    //
    Resume = TargetVa + Start + Width;
    for (Offset = Start; Offset < Start + Width; Offset += 4) {
        Insn = PhDecodeArm64(PhReadWord(Code + Offset), TargetVa + Offset);
        Written += PhRelocateArm64(
            Insn,
            TrampolineBodyVa + Written,
            Resume,
            Live,
            Plan->RelocatedCode + Written
        );
    }
    if (Written + 16 <= sizeof(Plan->RelocatedCode)) {
        Written += PhJumpArm64(Plan->RelocatedCode + Written,
                               TrampolineBodyVa + Written, Resume);
    }
    Plan->StolenBytes = Width;
    Plan->RelocatedBytes = Written;
    return PH_TELEMETRY_SUCCESS;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryPlanArm64PrologueHook(
    _In_reads_bytes_(AvailableBytes) const uint8_t *Code,
    _In_ size_t AvailableBytes,
    _In_ uint64_t TargetVa,
    _In_ uint64_t TrampolineSlotVa,
    _In_ uint64_t TrampolineBodyVa,
    _Out_ PPH_ARM64_PROLOGUE_PLAN Plan
    )
{
    return PhPlanArm64(Code, AvailableBytes, TargetVa, TrampolineSlotVa,
                       TrampolineBodyVa, Plan, 0);
}

#if defined(PH_WIN_HOOK_AGENT)
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhWinPlanArm64PrologueHook(
    _In_reads_bytes_(AvailableBytes) const uint8_t *Code,
    _In_ size_t AvailableBytes,
    _In_ uint64_t TargetVa,
    _In_ uint64_t TrampolineSlotVa,
    _In_ uint64_t TrampolineBodyVa,
    _Out_ PPH_ARM64_PROLOGUE_PLAN Plan
    )
{
    return PhPlanArm64(Code, AvailableBytes, TargetVa, TrampolineSlotVa,
                       TrampolineBodyVa, Plan, 1);
}
#endif

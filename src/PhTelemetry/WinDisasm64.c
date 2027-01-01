/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinDisasm64.c

Abstract:

    Plan a long-mode entry detour without accessing the represented addresses.
    Decode a bounded compiler instruction subset. All arithmetic on instruction
    pointers is modulo 2^64, and all instruction bytes are little-endian.

--*/

#include "WinHookPlan.h"
#include <string.h>

typedef enum _PH_X64_KIND {
    PhCopy,
    PhRipMemory,
    PhRipLea64,
    PhJump,
    PhJumpConditional,
    PhCall,
    PhStop
} PH_X64_KIND;

typedef struct _PH_X64_INSTRUCTION {
    PH_X64_KIND Kind;
    uint32_t Length;
    uint32_t DisplacementOffset;
    uint64_t Target;
    uint8_t Address32;
    uint8_t AccessSize;
    uint8_t UnknownAccess;
    uint8_t IndirectCall;
    uint8_t Register;
    uint8_t Condition;
} PH_X64_INSTRUCTION, *PPH_X64_INSTRUCTION;
typedef const PH_X64_INSTRUCTION *PCPH_X64_INSTRUCTION;

static
uint64_t
PhReadRelative(
    _In_reads_bytes_(Size) const uint8_t *Bytes,
    _In_ uint32_t Size
    )
{
    uint64_t Value = 0;
    uint32_t Index;

    for (Index = 0; Index < Size; Index++) {
        Value |= (uint64_t)Bytes[Index] << (8 * Index);
    }
    if (Bytes[Size - 1] & 0x80) {
        Value |= UINT64_MAX << (8 * Size);
    }
    return Value;
}

static
void
PhWriteLittleEndian(
    _Out_writes_bytes_(Size) uint8_t *Bytes,
    _In_ uint32_t Size,
    _In_ uint64_t Value
    )
{
    uint32_t Index;

    for (Index = 0; Index < Size; Index++) {
        Bytes[Index] = (uint8_t)(Value >> (8 * Index));
    }
}

static
int
PhFitsRel32(
    _In_ uint64_t Delta
    )
{
    return Delta <= INT32_MAX || Delta >= UINT64_MAX - INT32_MAX;
}

//
// Recognized vector formats always have ModRM, except EMMS/VZEROUPPER.
// In particular do not assume every escaped opcode has a ModRM or imm8.
//

typedef enum _PH_X64_FORMAT {
    PhUnknown,
    PhNoOperand,
    PhModRm,
    PhModRmImm8
} PH_X64_FORMAT;

static
PH_X64_FORMAT
PhVectorFormat(
    _In_ uint8_t Map,
    _In_ uint8_t Op,
    _In_ int Vex
    )
{
    if (Map == 1) {
        if (Op == 0x77) {
            return PhNoOperand;
        }
        if ((Op >= 0x70 && Op <= 0x73) || Op == 0xc2 ||
            (Op >= 0xc4 && Op <= 0xc6)) {
            return PhModRmImm8;
        }
        if ((Op >= 0x10 && Op <= 0x17) ||
            (Op >= 0x28 && Op <= 0x2f) ||
            (Op >= 0x50 && Op <= 0x6f) ||
            (Op >= 0x74 && Op <= 0x76) ||
            (Op >= 0x7c && Op <= 0x7f) ||
            (Op >= 0xd0 && Op <= 0xfe)) {
            return PhModRm;
        }
    } else if (Map == 2) {
        if (Op <= 0x0b || Op == 0x10 || Op == 0x14 || Op == 0x15 ||
            Op == 0x17 || (Op >= 0x1c && Op <= 0x1e) ||
            (Op >= 0x20 && Op <= 0x25) || (Op >= 0x28 && Op <= 0x2b) ||
            (Op >= 0x30 && Op <= 0x35) || (Op >= 0x37 && Op <= 0x41) ||
            (Op >= 0xdb && Op <= 0xdf) || Op == 0xf6 ||
            (!Vex && (Op == 0xf0 || Op == 0xf1))) {
            return PhModRm;
        }
        if (Vex && ((Op >= 0x0c && Op <= 0x0f) || Op == 0x13 ||
                    Op == 0x16 || (Op >= 0x18 && Op <= 0x1b) ||
                    (Op >= 0x2c && Op <= 0x2f) || Op == 0x36 ||
                    (Op >= 0x45 && Op <= 0x47) ||
                    (Op >= 0x58 && Op <= 0x5a) ||
                    Op == 0x78 || Op == 0x79 ||
                    (Op >= 0x96 && Op <= 0xbf && (Op & 15) >= 6) ||
                    Op == 0xf2 || Op == 0xf3 || Op == 0xf5 || Op == 0xf7)) {
            return PhModRm;
        }
    } else if (Map == 3) {
        if ((Op >= 0x08 && Op <= 0x0f) || (Op >= 0x14 && Op <= 0x17) ||
            (Op >= 0x20 && Op <= 0x22) || (Op >= 0x40 && Op <= 0x42) ||
            Op == 0x44 || (Op >= 0x60 && Op <= 0x63) || Op == 0xdf) {
            return PhModRmImm8;
        }
        if (Vex && ((Op >= 0x04 && Op <= 0x06) || Op == 0x18 ||
                    Op == 0x19 || Op == 0x1d || Op == 0x38 || Op == 0x39 ||
                    Op == 0x46 || (Op >= 0x4a && Op <= 0x4c) || Op == 0xf0)) {
            return PhModRmImm8;
        }
    }
    return PhUnknown;
}

static
_Success_(return == PH_HOOK_SKIP_NONE)
uint32_t
PhDecodeX64(
    _In_reads_bytes_(Available) const uint8_t *Code,
    _In_ size_t Available,
    _In_ uint64_t Va,
    _Out_ PPH_X64_INSTRUCTION Instruction
    )
{
    uint32_t Offset = 0;
    uint32_t Limit = Available < 15 ? (uint32_t)Available : 15;
    uint32_t Short = Available < 15 ? PH_HOOK_SKIP_TOO_SMALL :
                                      PH_HOOK_SKIP_UNSUPPORTED_INSN;
    uint32_t Immediate = 0;
    uint32_t OperandSize;
    uint32_t Relative = 0;
    uint8_t Rex = 0;
    uint8_t Map = 0;
    uint8_t Op;
    uint8_t ModRm;
    uint8_t Group;
    uint8_t Mod;
    uint8_t Rm;
    int Vex = 0;
    int Operand16 = 0;
    int Group1 = 0;
    PH_X64_FORMAT Format = PhUnknown;

    memset(Instruction, 0, sizeof(*Instruction));
    for (;;) {
        if (Offset >= Limit) {
            return Short;
        }
        Op = Code[Offset++];
        if (Op >= 0x40 && Op <= 0x4f) {
            Rex = Op;
            continue;
        }
        if (Op == 0x66) {
            Operand16 = 1;
        } else if (Op == 0x67) {
            Instruction->Address32 = 1;
        } else if (Op == 0xf0 || Op == 0xf2 || Op == 0xf3) {
            Group1 = Op;
        } else if (Op == 0x64 || Op == 0x65) {
            Instruction->UnknownAccess = 1;
        } else if (Op != 0x2e && Op != 0x36 && Op != 0x3e && Op != 0x26) {
            break;
        }
        Rex = 0;
    }

    if (Op == 0xc4 || Op == 0xc5) {
        if (Rex || Operand16 || Group1) {
            return PH_HOOK_SKIP_UNSUPPORTED_INSN;
        }
        Vex = 1;
        if (Offset + (Op == 0xc4 ? 3 : 2) > Limit) {
            return Short;
        }
        Map = Op == 0xc4 ? (Code[Offset++] & 31) : 1;
        if (!Map || Map > 3) {
            return PH_HOOK_SKIP_UNSUPPORTED_INSN;
        }
        Offset++;
        Op = Code[Offset++];
    } else if (Op == 0x0f) {
        if (Offset >= Limit) {
            return Short;
        }
        Map = 1;
        Op = Code[Offset++];
        if (Op == 0x38 || Op == 0x3a) {
            if (Offset >= Limit) {
                return Short;
            }
            Map = Op == 0x38 ? 2 : 3;
            Op = Code[Offset++];
        }
    }

    OperandSize = Operand16 && !(Rex & 8) ? 2 : 4;
    if (!Map) {
        if ((Op >= 0x70 && Op <= 0x7f) || Op == 0xeb ||
            Op == 0xe9 || Op == 0xe8) {
            Relative = (Op == 0xe8 || Op == 0xe9) ? 4 : 1;
            Instruction->Kind = Op == 0xe8 ? PhCall :
                                Op < 0x80 ? PhJumpConditional : PhJump;
        } else if (Op == 0xc3 || Op == 0xc2 || Op == 0xcc) {
            Instruction->Kind = PhStop;
            Format = PhNoOperand;
            Immediate = Op == 0xc2 ? 2 : 0;
        } else if ((Op < 0x40 && (Op & 7) <= 3) || Op == 0x63 ||
                   (Op >= 0x84 && Op <= 0x8f) ||
                   (Op >= 0xd0 && Op <= 0xd3) ||
                   Op == 0xf6 || Op == 0xf7 || Op == 0xfe || Op == 0xff) {
            Format = PhModRm;
        } else if (Op == 0x80 || Op == 0x83 || Op == 0x6b || Op == 0xc0 ||
                   Op == 0xc1 || Op == 0xc6) {
            Format = PhModRmImm8;
        } else if (Op == 0x69 || Op == 0x81 || Op == 0xc7) {
            Format = PhModRm;
            Immediate = OperandSize;
        } else if ((Op < 0x40 && (Op & 7) == 4) || Op == 0x6a ||
                   Op == 0xa8 || (Op >= 0xb0 && Op <= 0xb7)) {
            Format = PhNoOperand;
            Immediate = 1;
        } else if ((Op < 0x40 && (Op & 7) == 5) || Op == 0x68 ||
                   Op == 0xa9 || (Op >= 0xb8 && Op <= 0xbf)) {
            Format = PhNoOperand;
            Immediate = (Op >= 0xb8 && (Rex & 8)) ? 8 : OperandSize;
        } else if (Op >= 0xa0 && Op <= 0xa3) {
            Format = PhNoOperand;
            Immediate = Instruction->Address32 ? 4 : 8;
        } else if ((Op >= 0x50 && Op <= 0x5f) ||
                   (Op >= 0x90 && Op <= 0x99) ||
                   (Op >= 0x9c && Op <= 0x9f) || (Op >= 0xa4 && Op <= 0xaf) ||
                   Op == 0xc9 || Op == 0xf5 || (Op >= 0xf8 && Op <= 0xfd)) {
            Format = PhNoOperand;
        }
    } else if (Map == 1 && !Vex && Op >= 0x80 && Op <= 0x8f) {
        Relative = 4;
        Instruction->Kind = PhJumpConditional;
    } else if (Map == 1 && !Vex && Op == 0x0b) {
        Instruction->Kind = PhStop;
        Format = PhNoOperand;
    } else if (Map == 1 && !Vex && (Op == 0x31 || Op == 0xa2 ||
                                    (Op >= 0xc8 && Op <= 0xcf))) {
        Format = PhNoOperand;
    } else if (Map == 1 && !Vex && (Op == 0xa4 || Op == 0xac ||
                                    Op == 0xba)) {
        Format = PhModRmImm8;
    } else if (Map == 1 && !Vex &&
               (Op == 0x18 || Op == 0x1e || Op == 0x1f ||
                (Op >= 0x40 && Op <= 0x4f) || (Op >= 0x90 && Op <= 0x9f) ||
                Op == 0xa3 || Op == 0xa5 || Op == 0xab ||
                (Op >= 0xad && Op <= 0xc1) || Op == 0xc3 || Op == 0xc7)) {
        Format = PhModRm;
    } else {
        Format = PhVectorFormat(Map, Op, Vex);
    }

    if (Relative) {
        if (Operand16 || Group1) {
            return PH_HOOK_SKIP_UNSUPPORTED_INSN;
        }
        if (Offset + Relative > Limit) {
            return Short;
        }
        Instruction->Condition = Op & 15;
        Instruction->Target = Va + Offset + Relative +
                              PhReadRelative(Code + Offset, Relative);
        Offset += Relative;
    } else if (Format == PhUnknown) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    } else if (Format != PhNoOperand) {
        if (Offset >= Limit) {
            return Short;
        }
        ModRm = Code[Offset++];
        Group = (ModRm >> 3) & 7;
        Mod = ModRm >> 6;
        Rm = ModRm & 7;
        if (Format == PhModRmImm8) {
            Immediate = 1;
        }
        if (!Map) {
            //
            // In particular C7 F8 is XBEGIN rel16/32, not MOV imm.
            //
            if (((Op == 0xc6 || Op == 0xc7 || Op == 0x8f) && Group) ||
                (Op == 0x8d && Mod == 3) || (Op == 0xfe && Group > 1) ||
                (Op == 0xff && (Group == 3 || Group == 5 || Group == 7))) {
                return PH_HOOK_SKIP_UNSUPPORTED_INSN;
            }
            if ((Op == 0xf6 || Op == 0xf7) && Group <= 1) {
                Immediate = Op == 0xf6 ? 1 : OperandSize;
            }
            Instruction->IndirectCall = Op == 0xff && Group == 2;
            if (Op == 0xff && Group == 4) {
                Instruction->Kind = PhStop;
            }
        }

        if (Mod != 3 && Rm == 4) {
            if (Offset >= Limit) {
                return Short;
            }
            if ((Code[Offset++] & 7) == 5 && !Mod) {
                Offset += 4;
            }
        } else if (!Mod && Rm == 5) {
            Instruction->DisplacementOffset = Offset;
            if (Instruction->Kind != PhStop) {
                Instruction->Kind = PhRipMemory;
            }

            //
            // Conservative access bounds for live patch overlap checks.
            // LEA and multi-byte NOP do not dereference the address.
            // State saves and register-indexed bit strings have no fixed
            // bound here. Treat them like an unknown segment base.
            //
            if (!Map && Op == 0x8d) {
                if (Rex & 8) {
                    Instruction->Kind = PhRipLea64;
                    Instruction->Register = Group | ((Rex & 4) << 1);
                }
            } else if (Map != 1 || Op != 0x1f) {
                Instruction->AccessSize = Vex ? 32 : (Map ? 16 : 8);
                if (Map == 1 && (Op == 0xae || Op == 0xa3 || Op == 0xab ||
                                 Op == 0xb3 || Op == 0xbb || Op == 0xc7)) {
                    Instruction->UnknownAccess = 1;
                }
            }
            Offset += 4;
        }
        Offset += Mod == 1 ? 1 : (Mod == 2 ? 4 : 0);
    }

    Offset += Immediate;
    if (Offset > Limit) {
        return Short;
    }
    Instruction->Length = Offset;
    if (Instruction->DisplacementOffset) {
        Instruction->Target = Va + Offset +
            PhReadRelative(Code + Instruction->DisplacementOffset, 4);
    }
    return PH_HOOK_SKIP_NONE;
}

static
uint32_t
PhEmitBranch(
    _Out_writes_bytes_(16) uint8_t *Out,
    _In_ uint64_t Va,
    _In_ PH_X64_KIND Kind,
    _In_ uint8_t Condition,
    _In_ uint64_t Target
    )
{
    uint32_t Size = Kind == PhJumpConditional ? 6 : 5;
    uint64_t Delta = Target - (Va + Size);
    uint32_t Offset = 0;

    if (PhFitsRel32(Delta)) {
        if (Kind == PhJumpConditional) {
            Out[Offset++] = 0x0f;
            Out[Offset++] = 0x80 | Condition;
        } else {
            Out[Offset++] = Kind == PhCall ? 0xe8 : 0xe9;
        }
        PhWriteLittleEndian(Out + Offset, 4, Delta);
        return Size;
    }

    //
    // Indirect through an inline pointer. Skip the entire jump for a false
    // condition and the pointer itself after returning from an indirect call.
    //
    if (Kind == PhJumpConditional) {
        Out[Offset++] = 0x70 | (Condition ^ 1);
        Out[Offset++] = 14;
    }
    Out[Offset++] = 0xff;
    Out[Offset++] = Kind == PhCall ? 0x15 : 0x25;
    PhWriteLittleEndian(Out + Offset, 4, Kind == PhCall ? 2 : 0);
    Offset += 4;
    if (Kind == PhCall) {
        Out[Offset++] = 0xeb;
        Out[Offset++] = 8;
    }
    PhWriteLittleEndian(Out + Offset, 8, Target);
    return Offset + 8;
}

static
_Success_(return != 0)
uint32_t
PhRelocateX64(
    _In_ PCPH_X64_INSTRUCTION Instruction,
    _In_reads_bytes_(Instruction->Length) const uint8_t *Code,
    _In_ uint64_t Va,
    _Out_writes_bytes_(16) uint8_t *Out
    )
{
    uint32_t Length = Instruction->Length;
    uint64_t Delta;
    uint8_t Register;

    if (Instruction->Kind == PhCall || Instruction->Kind == PhJump ||
        Instruction->Kind == PhJumpConditional) {
        return PhEmitBranch(Out, Va, Instruction->Kind,
                            Instruction->Condition, Instruction->Target);
    }
    if (!Instruction->DisplacementOffset) {
        memcpy(Out, Code, Length);
        return Length;
    }

    //
    // With address override the processor wraps EIP + disp32 to 32 bits.
    // Every displacement is then representable by retaining the low 32 bits.
    //
    Delta = Instruction->Target - (Va + Length);
    if (Instruction->Address32 || PhFitsRel32(Delta)) {
        memcpy(Out, Code, Length);
        PhWriteLittleEndian(Out + Instruction->DisplacementOffset, 4, Delta);
        return Length;
    }
    if (Instruction->Kind == PhRipLea64) {
        Register = Instruction->Register;
        Out[0] = 0x48 | (Register >> 3);
        Out[1] = 0xb8 | (Register & 7);
        PhWriteLittleEndian(Out + 2, 8, Instruction->Target);
        return 10;
    }
    return 0;
}

static
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhPlanX64(
    _In_reads_bytes_(AvailableBytes) const uint8_t *Code,
    _In_ size_t AvailableBytes,
    _In_ size_t PrePadBytes,
    _In_reads_bytes_opt_(PrePadBytes) const uint8_t *PrePad,
    _In_ uint64_t TargetVa,
    _In_ uint64_t TrampolineBodyVa,
    _Out_ PPH_X64_PROLOGUE_PLAN Plan,
    _Inout_opt_ PPH_WIN_RELOCATION Info
    )
{
    PH_X64_INSTRUCTION Prefix[5];
    PH_X64_INSTRUCTION Next;
    PPH_X64_INSTRUCTION Instruction;
    uint32_t Minimum = 5;
    uint32_t Count = 0;
    uint32_t Stolen = 0;
    size_t Offset = 0;
    size_t NextOffset = 0;
    uint32_t Written = 0;
    uint32_t Index;
    uint32_t Size;
    uint32_t Reason;
    uint64_t Destination;
    uint64_t Patch;
    uint32_t Pad;
    int Tail = 0;

    if (!Plan || (!Code && AvailableBytes) || (!PrePad && PrePadBytes)) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    memset(Plan, 0, sizeof(*Plan));
    if (Info) {
        memset(Info->EndOffset, 0, sizeof(Info->EndOffset));
    }
    if (PrePadBytes >= 5 && TargetVa >= 5) {
        for (Index = 1; Index <= 5; Index++) {
            if (PrePad[PrePadBytes - Index] != 0xcc &&
                PrePad[PrePadBytes - Index] != 0x90) {
                break;
            }
        }
        if (Index == 6) {
            Minimum = 2;
        }
    }
    if (AvailableBytes < Minimum) {
        Plan->SkipReason = PH_HOOK_SKIP_TOO_SMALL;
        return PH_TELEMETRY_SUCCESS;
    }

    //
    // At most five instructions provide five bytes. A hotpatch replaces just
    // the first two bytes, but its trampoline must replay whole instructions.
    //
    while (Stolen < Minimum) {
        Instruction = &Prefix[Count++];
        Reason = PhDecodeX64(Code + Stolen, AvailableBytes - Stolen,
                             TargetVa + Stolen, Instruction);
        if (Reason || Instruction->Kind == PhStop) {
            Plan->SkipReason = Reason ? Reason : PH_HOOK_SKIP_EARLY_RET_OR_TRAP;
            return PH_TELEMETRY_SUCCESS;
        }
        if (Info &&
            (Instruction->IndirectCall ||
             (Info->ShadowStackEnabled && Instruction->Kind == PhCall))) {
            Plan->SkipReason = PH_HOOK_SKIP_UNSUPPORTED_INSN;
            return PH_TELEMETRY_SUCCESS;
        }
        Stolen += Instruction->Length;
    }

    //
    // The public planner checks decoded instructions through the first
    // return, unconditional jump or 64-byte boundary. For a live patch,
    // continue through all supplied blocks. After that boundary also try
    // intervening byte offsets, since the next reachable block may start
    // inside padding. A false positive only skips this candidate.
    //
    Pad = Minimum == 2 ? 5 : 0;
    Patch = TargetVa - Pad;
    for (Index = 0; Offset < AvailableBytes; Index++) {
        if (Index < Count && !Tail) {
            Instruction = &Prefix[Index];
        } else {
            Instruction = &Next;
            Reason = PhDecodeX64(Code + Offset, AvailableBytes - Offset,
                                 TargetVa + Offset, Instruction);
            if (Reason) {
                if (Offset < NextOffset) {
                    Offset++;
                    continue;
                }
                Plan->SkipReason = Reason;
                return PH_TELEMETRY_SUCCESS;
            }
        }
        if (Instruction->Kind == PhJump || Instruction->Kind == PhCall ||
            Instruction->Kind == PhJumpConditional) {
            Destination = Instruction->Target;
            if (Destination != TargetVa &&
                (Destination - TargetVa < Stolen ||
                 (Info && Destination - Patch < Pad))) {
                Plan->SkipReason = PH_HOOK_SKIP_INTERIOR_BRANCH;
                return PH_TELEMETRY_SUCCESS;
            }
        }
        if (Info && Instruction->AccessSize) {
            Destination = Instruction->Target;
            if (Instruction->Address32) {
                Destination = (uint32_t)Destination;
            }
            if (Instruction->UnknownAccess ||
                Destination - Patch < Pad + Minimum ||
                Patch - Destination < Instruction->AccessSize) {
                Plan->SkipReason = PH_HOOK_SKIP_UNSUPPORTED_INSN;
                return PH_TELEMETRY_SUCCESS;
            }
        }
        if (Offset == NextOffset) {
            NextOffset += Instruction->Length;
        }
        Offset = Tail ? Offset + 1 : NextOffset;
        if (Offset >= 64 || Instruction->Kind == PhStop ||
            Instruction->Kind == PhJump) {
            if (!Info) {
                break;
            }
            Tail = 1;
        }
    }

    //
    // Before the last instruction there are at most four input bytes.
    // The largest expansion of these is two short Jccs (32 bytes).
    // The final instruction adds at most 28, then the tail at most 14.
    //
    Offset = 0;
    for (Index = 0; Index < Count; Index++) {
        //
        // The agent may detach while a callee is blocked. Never leave a
        // return address pointing into the slab. E8 always finishes the
        // stolen prefix, so push its original continuation and jump. This
        // path was excluded above for hardware shadow stacks.
        //
        if (Info && Prefix[Index].Kind == PhCall) {
            uint8_t *Out = Plan->RelocatedCode + Written;

            Out[0] = 0xff;
            Out[1] = 0x35;
            PhWriteLittleEndian(Out + 2, 4, 6);
            Out[6] = 0xff;
            Out[7] = 0x25;
            PhWriteLittleEndian(Out + 8, 4, 8);
            PhWriteLittleEndian(Out + 12, 8, TargetVa + Stolen);
            PhWriteLittleEndian(Out + 20, 8, Prefix[Index].Target);
            Size = 28;
        } else {
            Size = PhRelocateX64(&Prefix[Index], Code + Offset,
                                 TrampolineBodyVa + Written,
                                 Plan->RelocatedCode + Written);
            if (!Size) {
                Plan->SkipReason = PH_HOOK_SKIP_RIP_OUT_OF_RANGE;
                return PH_TELEMETRY_SUCCESS;
            }
        }
        Offset += Prefix[Index].Length;
        Written += Size;
        if (Info) {
            Info->EndOffset[Offset] = (uint8_t)Written;
        }
    }
    Written += PhEmitBranch(Plan->RelocatedCode + Written,
                            TrampolineBodyVa + Written,
                            PhJump, 0, TargetVa + Stolen);
    Plan->UsesHotpatchPrePad = Minimum == 2;
    Plan->StolenBytes = Stolen;
    Plan->RelocatedBytes = Written;
    return PH_TELEMETRY_SUCCESS;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryPlanX64PrologueHook(
    _In_reads_bytes_(AvailableBytes) const uint8_t *Code,
    _In_ size_t AvailableBytes,
    _In_ size_t PrePadBytes,
    _In_reads_bytes_opt_(PrePadBytes) const uint8_t *PrePad,
    _In_ uint64_t TargetVa,
    _In_ uint64_t TrampolineBodyVa,
    _Out_ PPH_X64_PROLOGUE_PLAN Plan
    )
{
    return PhPlanX64(Code, AvailableBytes, PrePadBytes, PrePad,
                     TargetVa, TrampolineBodyVa, Plan, NULL);
}

#if defined(PH_WIN_HOOK_AGENT)
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhWinPlanX64PrologueHook(
    _In_reads_bytes_(AvailableBytes) const uint8_t *Code,
    _In_ size_t AvailableBytes,
    _In_ size_t PrePadBytes,
    _In_reads_bytes_opt_(PrePadBytes) const uint8_t *PrePad,
    _In_ uint64_t TargetVa,
    _In_ uint64_t TrampolineBodyVa,
    _Out_ PPH_X64_PROLOGUE_PLAN Plan,
    _Inout_ PPH_WIN_RELOCATION Info
    )
{
    if (!Info) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    return PhPlanX64(Code, AvailableBytes, PrePadBytes, PrePad,
                     TargetVa, TrampolineBodyVa, Plan, Info);
}
#endif

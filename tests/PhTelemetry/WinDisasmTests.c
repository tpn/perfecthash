/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinDisasmTests.c

Abstract:

    Check x64 relocation on any architecture by resolving the generated
    instruction operands as little-endian bytes.

--*/

#include <PerfectHash/PhTelemetry.h>
#if defined(PH_WIN_HOOK_AGENT)
#include "../../src/PhTelemetry/WinHookPlan.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(Expression)                           \
    do {                                            \
        if (!(Expression)) {                        \
            fprintf(stderr, "Line %d failed: %s\n", \
                    __LINE__, #Expression);         \
            return 1;                               \
        }                                           \
    } while (0)

#define TARGET_VA UINT64_C(0x140001000)
#define NEAR_VA   UINT64_C(0x140201000)
#define FAR_VA    UINT64_C(0x7ff800000000)

#define PLAN(Code, Size, Body, Result)                                \
    PhTelemetryPlanX64PrologueHook((Code), (Size), 0,                 \
                                   NULL, TARGET_VA, (Body), (Result))

static
uint64_t
ReadValue(
    _In_reads_bytes_(Size) const uint8_t *Bytes,
    _In_ uint32_t Size
    )
{
    uint64_t Value = 0;

    while (Size) {
        Value = (Value << 8) | Bytes[--Size];
    }
    return Value;
}

static
uint64_t
ResolveRelative(
    _In_reads_bytes_(4) const uint8_t *Displacement,
    _In_ uint64_t Next
    )
{
    return Next + ReadValue(Displacement, 4) -
           ((Displacement[3] & 0x80) ? UINT64_C(0x100000000) : 0);
}

static
int
CheckJump(
    _In_reads_bytes_(Size) const uint8_t *Bytes,
    _In_ uint32_t Size,
    _In_ uint64_t Start,
    _In_ uint64_t Target
    )
{
    if (Size == 5) {
        CHECK(Bytes[0] == 0xe9);
        CHECK(ResolveRelative(Bytes + 1, Start + 5) == Target);
    } else {
        CHECK(Size == 14);
        CHECK(!memcmp(Bytes, "\xff\x25\0\0\0\0", 6));
        CHECK(ReadValue(Bytes + 6, 8) == Target);
    }
    return 0;
}

typedef struct _PH_INSTRUCTION_CASE {
    uint8_t Length;
    uint8_t RipOffset;
    uint8_t Bytes[16];
} PH_INSTRUCTION_CASE, *PPH_INSTRUCTION_CASE;
typedef const PH_INSTRUCTION_CASE *PCPH_INSTRUCTION_CASE;

static
int
TestInstructions(
    void
    )
{
    static const PH_INSTRUCTION_CASE Cases[] = {
        { 5, 0, { 0x53, 0x48, 0x83, 0xec, 0x28 } },
        { 6, 0, { 0x41, 0x57, 0x41, 0x56, 0x41, 0x55 } },
        { 5, 0, { 0x48, 0x89, 0x5c, 0x24, 0x08 } },
        { 8, 0, { 0x48, 0x8b, 0x84, 0x24, 0x10, 0x01, 0, 0 } },
        { 5, 0, { 0x0f, 0x29, 0x44, 0x24, 0x20 } },
        { 6, 0, { 0x0f, 0x10, 0xc0, 0x48, 0x31, 0xc0 } },
        { 5, 0, { 0xf3, 0x0f, 0x1e, 0xfa, 0x55 } },
        { 8, 0, { 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0 } },
        { 7, 0, { 0x66, 0x81, 0x7c, 0x24, 0x10, 0x34, 0x12 } },
        { 9, 0, { 0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0, 0, 0 } },
        { 5, 0, { 0xb8, 0xeb, 0xfe, 0x75, 0xfc } },
        { 10, 0, { 0x49, 0xba, 1, 2, 3, 4, 5, 6, 7, 8 } },
        { 5, 0, { 0xc5, 0xf8, 0x77, 0x31, 0xc0 } },
        { 6, 0, { 0xc5, 0xfc, 0x11, 0x44, 0x24, 0x20 } },
        { 6, 2, { 0x8b, 0x05, 0xfc, 0xff, 0xff, 0xff } },
        { 7, 3, { 0x4c, 0x8d, 0x0d, 0x10, 0, 0, 0 } },
        { 7, 3, { 0x48, 0x3b, 0x05, 0x10, 0, 0, 0 } },
        { 7, 2, { 0x83, 0x3d, 0x40, 0, 0, 0, 0xff } },
        { 10, 2, { 0xf7, 0x05, 0x40, 0, 0, 0, 0xff, 0, 0, 0 } },
        { 7, 3, { 0x48, 0x03, 0x05, 0x40, 0, 0, 0 } },
        { 7, 3, { 0x4c, 0x2b, 0x05, 0x40, 0, 0, 0 } },
        { 7, 3, { 0xf0, 0xff, 0x05, 0x40, 0, 0, 0 } },
        { 8, 4, { 0xc5, 0xfc, 0x10, 0x05, 0x40, 0, 0, 0 } },
        { 9, 5, { 0xc4, 0xe1, 0x7c, 0x10, 0x05, 0x40, 0, 0, 0 } },
        { 9, 5, { 0x66, 0x0f, 0x38, 0, 0x05, 0x40, 0, 0, 0 } },
        { 10, 5, { 0x66, 0x0f, 0x3a, 0x0f, 0x05, 0x40, 0, 0, 0, 0x10 } },
        { 10, 5, { 0xc4, 0xe3, 0x79, 0x0f, 0x05, 0x40, 0, 0, 0, 0x10 } },
        { 8, 4, { 0x2e, 0x3e, 0x8b, 0x05, 0x40, 0, 0, 0 } },
        { 9, 5, { 0xf2, 0x0f, 0x38, 0xf1, 0x05, 0x40, 0, 0, 0 } },
    };
    PH_X64_PROLOGUE_PLAN Plan;
    PCPH_INSTRUCTION_CASE Case;
    const uint8_t *Out = Plan.RelocatedCode;
    size_t Index;
    uint32_t Offset;
    uint32_t Length;

    for (Index = 0; Index < sizeof(Cases) / sizeof(Cases[0]); Index++) {
        Case = &Cases[Index];
        Offset = Case->RipOffset;
        Length = Case->Length;
        CHECK(!PLAN(Case->Bytes, Length, NEAR_VA, &Plan));
        CHECK(!Plan.SkipReason && Plan.StolenBytes == Length);
        CHECK(Plan.RelocatedBytes == Length + 5 && !Plan.UsesHotpatchPrePad);
        if (Offset) {
            CHECK(!memcmp(Out, Case->Bytes, Offset));
            CHECK(ResolveRelative(Out + Offset, NEAR_VA + Length) ==
                  ResolveRelative(Case->Bytes + Offset, TARGET_VA + Length));
            Offset += 4;
        }
        CHECK(!memcmp(Out + Offset, Case->Bytes + Offset, Length - Offset));
        CHECK(!CheckJump(Out + Length, 5, NEAR_VA + Length,
                         TARGET_VA + Length));
        CHECK(!PLAN(Case->Bytes, Length - 1, NEAR_VA, &Plan));
        CHECK(Plan.SkipReason == PH_HOOK_SKIP_TOO_SMALL);
    }
    return 0;
}

static
int
TestRange(
    void
    )
{
    uint8_t Memory[] = { 0x48, 0x8b, 0x05, 0, 0, 0, 0 };
    uint8_t Lea[] = { 0x48, 0x8d, 0x05, 0xf0, 0xff, 0xff, 0xff };
    uint8_t Address32[] = { 0x67, 0x8b, 0x05, 0xfc, 0xff, 0xff, 0xff };
    PH_X64_PROLOGUE_PLAN Plan;
    const uint8_t *Out = Plan.RelocatedCode;
    uint32_t Register;
    uint64_t Distance = UINT64_C(1) << 31;

    CHECK(!PLAN(Memory, sizeof(Memory), TARGET_VA + Distance, &Plan));
    CHECK(!Plan.SkipReason && ReadValue(Out + 3, 4) == Distance);
    CHECK(!PLAN(Memory, sizeof(Memory), TARGET_VA + Distance + 1, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_RIP_OUT_OF_RANGE);
    CHECK(!PLAN(Memory, sizeof(Memory), TARGET_VA - Distance + 1, &Plan));
    CHECK(!Plan.SkipReason && ReadValue(Out + 3, 4) == INT32_MAX);
    CHECK(!PLAN(Memory, sizeof(Memory), TARGET_VA - Distance, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_RIP_OUT_OF_RANGE);
    CHECK(!PLAN(Address32, sizeof(Address32), FAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Out[0] == 0x67);
    CHECK((uint32_t)ResolveRelative(Out + 3, FAR_VA + 7) ==
          (uint32_t)(TARGET_VA + 3));

    for (Register = 0; Register < 16; Register++) {
        Lea[0] = Register >= 8 ? 0x4c : 0x48;
        Lea[2] = (uint8_t)(0x05 | ((Register & 7) << 3));
        CHECK(!PLAN(Lea, sizeof(Lea), FAR_VA, &Plan));
        CHECK(!Plan.SkipReason && Plan.RelocatedBytes == 24);
        CHECK(Out[0] == (Register >= 8 ? 0x49 : 0x48));
        CHECK(Out[1] == 0xb8 + (Register & 7));
        CHECK(ReadValue(Out + 2, 8) == TARGET_VA + 7 - 16);
        CHECK(!CheckJump(Out + 10, 14, FAR_VA + 10, TARGET_VA + 7));
    }
    Lea[0] = 0x44;
    CHECK(!PLAN(Lea, sizeof(Lea), FAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_RIP_OUT_OF_RANGE);
    return 0;
}

#if defined(PH_WIN_HOOK_AGENT)
#define BRANCH_PLAN(Code, Size, Body, Result)                    \
    PhWinPlanX64PrologueHook((Code), (Size), 0, NULL, TARGET_VA, \
                             (Body), (Result), &Info)
#else
#define BRANCH_PLAN PLAN
#endif

static
int
TestBranches(
    void
    )
{
    uint8_t Short[] = { 0xeb, 0xe0, 0x90, 0x90, 0x90 };
    uint8_t Long[] = { 0xe9, 0x40, 0, 0, 0 };
    uint8_t Near[] = { 0x0f, 0x80, 0xf0, 0xff, 0xff, 0xff };
    uint8_t Indirect[] = { 0xff, 0x15, 0x40, 0, 0, 0 };
    uint8_t Expanded[] = { 0x74, 0x10, 0x75, 0x20, 0xe8, 0x40, 0, 0, 0 };
    uint8_t Mixed[] = { 0x74, 0x20, 0x48, 0x8b, 0x05, 0x40, 0, 0, 0 };
    PH_X64_PROLOGUE_PLAN Plan;
#if defined(PH_WIN_HOOK_AGENT)
    PH_WIN_RELOCATION Info = {0};
#endif
    const uint8_t *Out = Plan.RelocatedCode;
    uint32_t Far;
    uint64_t Body;
    uint32_t Size;
    uint32_t Condition;
    uint32_t Width;
    uint32_t Suffix;
    uint64_t Target;

    for (Far = 0; Far < 2; Far++) {
        Body = Far ? FAR_VA : NEAR_VA;
        Size = Far ? 14 : 5;
        Short[0] = 0xeb;
        Long[0] = 0xe9;
        CHECK(!BRANCH_PLAN(Short, sizeof(Short), Body, &Plan));
        CHECK(!Plan.SkipReason && Plan.RelocatedBytes == 2 * Size + 3);
        CHECK(!CheckJump(Out, Size, Body, TARGET_VA + 2 - 32));
        CHECK(!memcmp(Out + Size, Short + 2, 3));
        CHECK(!CheckJump(Out + Size + 3, Size, Body + Size + 3, TARGET_VA + 5));
        CHECK(!BRANCH_PLAN(Long, sizeof(Long), Body, &Plan));
        CHECK(!Plan.SkipReason && Plan.RelocatedBytes == 2 * Size);
        CHECK(!CheckJump(Out, Size, Body, TARGET_VA + 5 + 64));
        Long[0] = 0xe8;
        CHECK(!BRANCH_PLAN(Long, sizeof(Long), Body, &Plan));
#if defined(PH_WIN_HOOK_AGENT)
        CHECK(!Plan.SkipReason && Plan.RelocatedBytes == 28 + Size);
        CHECK(!memcmp(Out, "\xff\x35\6\0\0\0\xff\x25\x08\0\0\0", 12));
        CHECK(ReadValue(Out + 12, 8) == TARGET_VA + 5);
        CHECK(ReadValue(Out + 20, 8) == TARGET_VA + 5 + 64);
#else
        CHECK(!Plan.SkipReason && Plan.RelocatedBytes == (Far ? 30u : 10u));
        if (Far) {
            CHECK(!memcmp(Out, "\xff\x15\2\0\0\0\xeb\x08", 8));
            CHECK(ReadValue(Out + 8, 8) == TARGET_VA + 5 + 64);
        } else {
            CHECK(Out[0] == 0xe8);
            CHECK(ResolveRelative(Out + 1, Body + 5) == TARGET_VA + 5 + 64);
        }

#endif
        for (Condition = 0; Condition < 16; Condition++) {
            Short[0] = (uint8_t)(0x70 | Condition);
            Near[1] = (uint8_t)(0x80 | Condition);
            for (Width = 1; Width <= 4; Width += 3) {
                if (Width == 1) {
                    CHECK(!BRANCH_PLAN(Short, sizeof(Short), Body, &Plan));
                    Target = TARGET_VA + 2 - 32;
                    Suffix = 3;
                } else {
                    CHECK(!BRANCH_PLAN(Near, sizeof(Near), Body, &Plan));
                    Target = TARGET_VA + 6 - 16;
                    Suffix = 0;
                }
                CHECK(!Plan.SkipReason);
                if (Far) {
                    CHECK(Out[0] == (Short[0] ^ 1) && Out[1] == 14);
                    CHECK(!CheckJump(Out + 2, 14, Body + 2, Target));
                } else {
                    CHECK(Out[0] == 0x0f && Out[1] == Near[1]);
                    CHECK(ResolveRelative(Out + 2, Body + 6) == Target);
                }
                Suffix += Far ? 16 : 6;
                CHECK(Plan.RelocatedBytes == Suffix + Size);
                CHECK(!CheckJump(Out + Suffix, Size, Body + Suffix,
                                 TARGET_VA + Plan.StolenBytes));
            }
        }
    }
    CHECK(!BRANCH_PLAN(Indirect, sizeof(Indirect), NEAR_VA, &Plan));
#if defined(PH_WIN_HOOK_AGENT)
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
#else
    CHECK(!Plan.SkipReason && Plan.StolenBytes == sizeof(Indirect));
    CHECK(ResolveRelative(Out + 2, NEAR_VA + 6) == TARGET_VA + 6 + 64);
#endif
    CHECK(!BRANCH_PLAN(Expanded, sizeof(Expanded), FAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Plan.StolenBytes == sizeof(Expanded));
#if defined(PH_WIN_HOOK_AGENT)
    CHECK(Plan.RelocatedBytes == 74);
    CHECK(ReadValue(Out + 44, 8) == TARGET_VA + 9);
    CHECK(ReadValue(Out + 52, 8) == TARGET_VA + 9 + 64);
#else
    CHECK(Plan.RelocatedBytes == 62);
    CHECK(ReadValue(Out + 40, 8) == TARGET_VA + 9 + 64);
#endif
    Size = Plan.RelocatedBytes - 14;
    CHECK(!CheckJump(Out + Size, 14, FAR_VA + Size, TARGET_VA + 9));
    CHECK(!BRANCH_PLAN(Mixed, sizeof(Mixed), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Plan.StolenBytes == 9);
    CHECK(ResolveRelative(Out + 9, NEAR_VA + 13) == TARGET_VA + 9 + 64);
    return 0;
}

static
int
TestPrePad(
    void
    )
{
    uint8_t Pad[] = { 0x55, 0xcc, 0x90, 0xcc, 0x90, 0xcc };
    uint8_t Code[] = { 0x66, 0x90, 0xc3 };
    uint8_t Mov[] = { 0x48, 0x8b, 0xc1, 0xc3 };
    uint8_t Interior[] = { 0x90, 0x90, 0xeb, 0xfd };
    PH_X64_PROLOGUE_PLAN Plan;
    uint32_t Length;

    for (Length = 2; Length <= sizeof(Code); Length++) {
        CHECK(!PhTelemetryPlanX64PrologueHook(
            Code, Length, sizeof(Pad), Pad, TARGET_VA, NEAR_VA, &Plan
        ));
        CHECK(!Plan.SkipReason && Plan.UsesHotpatchPrePad);
        CHECK(Plan.StolenBytes == 2 && Plan.RelocatedBytes == 7);
        CHECK(!memcmp(Plan.RelocatedCode, Code, 2));
        CHECK(!CheckJump(Plan.RelocatedCode + 2, 5, NEAR_VA + 2,
                         TARGET_VA + 2));
    }
    CHECK(!PhTelemetryPlanX64PrologueHook(
        Mov, sizeof(Mov), sizeof(Pad), Pad, TARGET_VA, NEAR_VA, &Plan
    ));
    CHECK(!Plan.SkipReason && Plan.UsesHotpatchPrePad && Plan.StolenBytes == 3);
    CHECK(!PhTelemetryPlanX64PrologueHook(
        Interior, sizeof(Interior), sizeof(Pad), Pad, TARGET_VA, NEAR_VA, &Plan
    ));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);
    CHECK(!PhTelemetryPlanX64PrologueHook(
        Code, sizeof(Code), 5, Pad, TARGET_VA, NEAR_VA, &Plan
    ));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_TOO_SMALL);
    CHECK(!PhTelemetryPlanX64PrologueHook(
        Code, sizeof(Code), 4, Pad + 1, TARGET_VA, NEAR_VA, &Plan
    ));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_TOO_SMALL);
    return 0;
}

static
int
TestRejects(
    void
    )
{
    static const uint8_t Traps[][8] = {
        { 0xc3 }, { 0xc2, 0x08, 0 }, { 0xcc }, { 0x0f, 0x0b },
        { 0xff, 0xe0 }, { 0xff, 0x25, 0, 0, 0, 0 },
        { 0x48, 0x83, 0xec, 0x20, 0xc3 }
    };
    static const uint8_t Interior[][12] = {
        { 0xeb, 0xff, 0x90, 0x90, 0x90, 0xc3 },
        { 0x75, 0x02, 0x48, 0x83, 0xec, 0x20, 0xc3 },
        { 0xe8, 0xfc, 0xff, 0xff, 0xff, 0xc3 },
        { 0xe9, 0xfc, 0xff, 0xff, 0xff, 0xc3 },
        { 0x48, 0x8b, 0x05, 0, 0, 0, 0, 0x74, 0xfd },
        { 0x48, 0x83, 0xec, 0x28, 0x53, 0x0f, 0x84, 0xf6, 0xff, 0xff, 0xff },
    };
    static const uint8_t Unknown[][16] = {
        { 0x62 }, { 0xe2, 0x10 }, { 0x0f, 0x04 }, { 0x0f, 0x38, 0xff },
        { 0x0f, 0x3a, 0xff }, { 0xc4, 0xff, 0, 0x10 },
        { 0xc7, 0xf8, 0, 0, 0, 0 },
        { 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
          0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x90 }
    };
    uint8_t Tiny[] = { 0x31, 0xc0, 0xc3 };
    uint8_t Scan[66];
    PH_X64_PROLOGUE_PLAN Plan;
    size_t Index;

#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PLAN(NULL, 1, NEAR_VA, &Plan) == PH_TELEMETRY_INVALID_ARGUMENT);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PLAN(Tiny, 3, NEAR_VA, NULL) == PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(PhTelemetryPlanX64PrologueHook(
        Tiny, 3, 5, NULL, TARGET_VA, NEAR_VA, &Plan
    ) == PH_TELEMETRY_INVALID_ARGUMENT);
    CHECK(!PLAN(Tiny, 3, NEAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_TOO_SMALL);
    for (Index = 0; Index < sizeof(Traps) / sizeof(Traps[0]); Index++) {
        CHECK(!PLAN(Traps[Index], sizeof(Traps[0]), NEAR_VA, &Plan));
        CHECK(Plan.SkipReason == PH_HOOK_SKIP_EARLY_RET_OR_TRAP);
    }
    for (Index = 0; Index < sizeof(Interior) / sizeof(Interior[0]); Index++) {
        CHECK(!PLAN(Interior[Index], sizeof(Interior[0]), NEAR_VA, &Plan));
        CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);
    }
    for (Index = 0; Index < sizeof(Unknown) / sizeof(Unknown[0]); Index++) {
        CHECK(!PLAN(Unknown[Index], sizeof(Unknown[0]), NEAR_VA, &Plan));
        CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
    }
    memset(Scan, 0x90, sizeof(Scan));
    Scan[64] = 0xeb;
    Scan[65] = 0xbf;
    CHECK(!PLAN(Scan, sizeof(Scan), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason);
    Scan[62] = 0x75;
    Scan[63] = 0xc1;
    CHECK(!PLAN(Scan, sizeof(Scan), NEAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);
    Scan[5] = 0xc3;
    CHECK(!PLAN(Scan, sizeof(Scan), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason);
    return 0;
}

#if defined(PH_WIN_HOOK_AGENT)
static
int
TestLivePlan(
    void
    )
{
    uint8_t Scan[70];
    uint8_t Pad[] = { 0xcc, 0xcc, 0xcc, 0xcc, 0xcc };
    uint8_t Block[] = { 0x75, 4, 0x90, 0x90, 0x90, 0xc3, 0xeb, 0xf9 };
    uint8_t ToPad[] = { 0x66, 0x90, 0x75, 0xf8, 0xc3 };
    uint8_t Load[] = { 0x8b, 5, 0xfc, 0xff, 0xff, 0xff };
    uint8_t Back[] = { 0x48, 0x8b, 5, 0xf7, 0xff, 0xff, 0xff };
    uint8_t Vector[] = { 0xc5, 0xfc, 0x10, 5, 0xe8, 0xff, 0xff, 0xff };
    uint8_t Push[] = { 0x75, 3, 0x53, 0x41, 0x57, 0xc3 };
    uint8_t Call[] = { 0xe8, 0x40, 0, 0, 0 };
    uint8_t Max[19];
    PH_X64_PROLOGUE_PLAN Plan;
    PH_WIN_RELOCATION Info = {0};

    //
    // Offset 64 and the block reached past a return are outside the
    // portable scan. The installer must detect both back edges.
    //

    memset(Scan, 0x90, sizeof(Scan));
    Scan[64] = 0xeb;
    Scan[65] = 0xbf;
    CHECK(!PLAN(Scan, sizeof(Scan), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason);
    CHECK(!BRANCH_PLAN(Scan, sizeof(Scan), NEAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);
    CHECK(!PLAN(Block, sizeof(Block), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason);
    CHECK(!BRANCH_PLAN(Block, sizeof(Block), NEAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);
    Block[7] = 0xf8;
    CHECK(!BRANCH_PLAN(Block, sizeof(Block), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason);
    CHECK(!PhWinPlanX64PrologueHook(
        ToPad, sizeof(ToPad), 5, Pad, TARGET_VA, NEAR_VA, &Plan, &Info
    ));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);

    //
    // The relocated load still addresses +2. A live five-byte patch would
    // change its value. A two-byte patch ends exactly before the load.
    //

    CHECK(!PLAN(Load, sizeof(Load), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason);
    CHECK(ResolveRelative(Plan.RelocatedCode + 2, NEAR_VA + 6) ==
          TARGET_VA + 2);
    CHECK(!BRANCH_PLAN(Load, sizeof(Load), NEAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
    CHECK(!PhWinPlanX64PrologueHook(
        Load, sizeof(Load), 5, Pad, TARGET_VA, NEAR_VA, &Plan, &Info
    ));
    CHECK(!Plan.SkipReason && Plan.UsesHotpatchPrePad);
    Load[2] = 0xf5;
    CHECK(!PhWinPlanX64PrologueHook(
        Load, sizeof(Load), 5, Pad, TARGET_VA, NEAR_VA, &Plan, &Info
    ));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
    CHECK(!BRANCH_PLAN(Back, sizeof(Back), NEAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
    CHECK(!BRANCH_PLAN(Vector, sizeof(Vector), NEAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
    Back[1] = 0x8d;
    CHECK(!BRANCH_PLAN(Back, sizeof(Back), FAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Info.EndOffset[7] == 10);
    memset(Scan, 0x90, sizeof(Scan));
    memcpy(Scan + 64, Load, sizeof(Load));
    Scan[66] = 0xbc;
    CHECK(!BRANCH_PLAN(Scan, sizeof(Scan), NEAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);

    //
    // Remap unwind operations at instruction ends. Widening a short Jcc
    // before PUSH moves the first stack change from offset 3 to 7 or 17.
    //

    CHECK(!BRANCH_PLAN(Push, sizeof(Push), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Info.EndOffset[2] == 6);
    CHECK(Info.EndOffset[3] == 7 && Info.EndOffset[5] == 9);
    CHECK(!Info.EndOffset[4] && !Info.EndOffset[7]);
    CHECK(!BRANCH_PLAN(Push, sizeof(Push), FAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Info.EndOffset[2] == 16);
    CHECK(Info.EndOffset[3] == 17 && Info.EndOffset[5] == 19);
    memset(Max, 0x66, sizeof(Max));
    memset(Max, 0x90, 4);
    Max[18] = 0x90;
    CHECK(!BRANCH_PLAN(Max, sizeof(Max), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Info.EndOffset[19] == 19);
    CHECK(!BRANCH_PLAN(Call, sizeof(Call), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Info.EndOffset[5] == 28);
    Info.ShadowStackEnabled = 1;
    CHECK(!BRANCH_PLAN(Call, sizeof(Call), NEAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
    CHECK(!Info.EndOffset[5] && Info.ShadowStackEnabled);
    CHECK(!BRANCH_PLAN(Push, sizeof(Push), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Info.EndOffset[3] == 7);
    CHECK(!PLAN(Call, sizeof(Call), NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Plan.RelocatedCode[0] == 0xe8);
    return 0;
}
#endif

//
// Exercise bounded reads under sanitizers, including inputs with no slack
// after a truncated prefix or displacement. No machine code is executed.
//

static
int
TestBounds(
    void
    )
{
    uint8_t Pad[5] = { 0xcc, 0xcc, 0xcc, 0xcc, 0xcc };
    uint8_t *Code;
    PH_X64_PROLOGUE_PLAN Plan;
#if defined(PH_WIN_HOOK_AGENT)
    PH_WIN_RELOCATION Info = {0};
#endif
    uint32_t Seed = 0x2048;
    uint32_t Size;
    uint32_t Index;
    uint32_t Iteration;

    for (Size = 1; Size <= 80; Size++) {
        Code = malloc(Size);
        CHECK(Code);
        for (Iteration = 0; Iteration < 256; Iteration++) {
            for (Index = 0; Index < Size; Index++) {
                Seed = Seed * 1664525u + 1013904223u;
                Code[Index] = (uint8_t)(Seed >> 24);
            }
#if defined(PH_WIN_HOOK_AGENT)
            Info.ShadowStackEnabled = Iteration & 4;
            CHECK(!PhWinPlanX64PrologueHook(
                Code, Size, Iteration & 1 ? 5 : 0, Pad, TARGET_VA,
                Iteration & 2 ? NEAR_VA : FAR_VA, &Plan, &Info
            ));
#else
            CHECK(!PhTelemetryPlanX64PrologueHook(
                Code, Size, Iteration & 1 ? 5 : 0, Pad, TARGET_VA,
                Iteration & 2 ? NEAR_VA : FAR_VA, &Plan
            ));
#endif
            if (Plan.SkipReason) {
                CHECK(!Plan.RelocatedBytes);
            } else {
                CHECK(Plan.StolenBytes <= Size);
                CHECK(Plan.StolenBytes >= (Plan.UsesHotpatchPrePad ? 2u : 5u));
                CHECK(Plan.RelocatedBytes <= sizeof(Plan.RelocatedCode));
            }
        }
        free(Code);
    }
    return 0;
}

int
main(
    void
    )
{
    CHECK(!TestInstructions());
    CHECK(!TestRange());
    CHECK(!TestBranches());
    CHECK(!TestPrePad());
    CHECK(!TestRejects());
#if defined(PH_WIN_HOOK_AGENT)
    CHECK(!TestLivePlan());
#endif
    CHECK(!TestBounds());
    return 0;
}

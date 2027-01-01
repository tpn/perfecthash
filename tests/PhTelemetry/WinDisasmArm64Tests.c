/*++

Copyright (c) 2026 PerfectHash contributors
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinDisasmArm64Tests.c

Abstract:

    Check the public and live A64 relocation plans on any architecture.
    Never execute the supplied or generated instructions.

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

#define ENTRY_VA UINT64_C(0x140001000)
#define NEAR_VA  (ENTRY_VA + 4096)
#define FAR_VA   UINT64_C(0x7ff800000000)
#define REACH    (UINT64_C(1) << 27)
#define NOP      0xd503201fu
#define BTI_C    0xd503245fu

#if defined(PH_WIN_HOOK_AGENT)
#define PLAN PhWinPlanArm64PrologueHook
#else
#define PLAN PhTelemetryPlanArm64PrologueHook
#endif

static
void
Put(
    _Out_writes_bytes_(4) uint8_t *Bytes,
    _In_ uint32_t Word
    )
{
    uint32_t Index;

    for (Index = 0; Index < 4; Index++) {
        Bytes[Index] = (uint8_t)(Word >> (8 * Index));
    }
}

static
uint32_t
Get(
    _In_reads_bytes_(4) const uint8_t *Bytes
    )
{
    uint32_t Index;
    uint32_t Word = 0;

    for (Index = 4; Index; Index--) {
        Word = (Word << 8) | Bytes[Index - 1];
    }
    return Word;
}

static
int
CheckLongJump(
    _In_reads_bytes_(16) const uint8_t *Bytes,
    _In_ uint64_t Target
    )
{
    CHECK(Get(Bytes) == 0x58000050u);
    CHECK(Get(Bytes + 4) == 0xd61f0200u);
    CHECK(Get(Bytes + 8) == (uint32_t)Target);
    CHECK(Get(Bytes + 12) == (uint32_t)(Target >> 32));
    return 0;
}

static
int
CheckAddress(
    _In_reads_bytes_(16) const uint8_t *Bytes,
    _In_ uint32_t Register,
    _In_ uint64_t Expected
    )
{
    static const uint32_t Ops[] = {
        0xd2800000u, 0xf2a00000u, 0xf2c00000u, 0xf2e00000u
    };
    uint32_t Index;
    uint32_t Word;

    for (Index = 0; Index < 4; Index++) {
        Word = Get(Bytes + Index * 4);
        CHECK((Word & 0xffe0001fu) == (Ops[Index] | Register));
        CHECK(((Word >> 5) & 0xffff) == (Expected & 0xffff));
        Expected >>= 16;
    }
    return 0;
}

static
int
TestPatch(
    void
    )
{
    PH_ARM64_PROLOGUE_PLAN Plan;
    uint8_t Code[20];
    uint32_t Offset;
    uint32_t Pad;
    uint64_t Patch;
    size_t Size;

#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PLAN(NULL, 1, ENTRY_VA, NEAR_VA, FAR_VA, &Plan) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
    CHECK(PLAN(NULL, 0, ENTRY_VA, NEAR_VA, FAR_VA, NULL) ==
          PH_TELEMETRY_INVALID_ARGUMENT);
    for (Offset = 0; Offset < sizeof(Code); Offset += 4) {
        Put(Code + Offset, NOP);
    }
    for (Pad = 0; Pad <= 3; Pad++) {
        Offset = Pad ? 4 : 0;
        Patch = ENTRY_VA + Offset;
        if (Pad) {
            Put(Code, 0xd503241fu | (Pad << 6));
        }
        for (Size = 0; Size < Offset + 16; Size++) {
            CHECK(!PLAN(Code, Size, ENTRY_VA, Patch + REACH, FAR_VA, &Plan));
            CHECK(Plan.SkipReason == PH_HOOK_SKIP_TOO_SMALL);
            CHECK(!Plan.RelocatedBytes);
        }
        CHECK(!PLAN(Code, 20, ENTRY_VA, Patch + REACH, FAR_VA, &Plan));
        CHECK(!Plan.SkipReason && !Plan.UsesNearBranch);
        CHECK(Plan.PatchOffset == Offset && Plan.StolenBytes == 16);
        CHECK(Plan.RelocatedBytes == 32);
        CHECK(!memcmp(Plan.RelocatedCode, Code + Offset, 16));
        CHECK(!CheckLongJump(Plan.RelocatedCode + 16, Patch + 16));
        CHECK(!PLAN(Code, 20, ENTRY_VA, Patch - REACH - 4, FAR_VA, &Plan));
        CHECK(!Plan.SkipReason && !Plan.UsesNearBranch);
        CHECK(!PLAN(Code, 20, ENTRY_VA, Patch - REACH, NEAR_VA, &Plan));
        CHECK(!Plan.SkipReason && Plan.UsesNearBranch);
        CHECK(!PLAN(Code, Offset + 4, ENTRY_VA, Patch + REACH - 4,
                    NEAR_VA, &Plan));
        CHECK(!Plan.SkipReason && Plan.UsesNearBranch);
        CHECK(Plan.PatchOffset == Offset && Plan.StolenBytes == 4);
        CHECK(Plan.RelocatedBytes == 8 && Get(Plan.RelocatedCode) == NOP);
        CHECK(Get(Plan.RelocatedCode + 4) == 0x17fffc00u + Offset / 4);
    }
    return 0;
}

static
int
TestRejects(
    void
    )
{
    static const uint32_t Stops[] = {
        0xd65f03c0u, 0xd65f0bffu, 0xd65f0fffu, 0xd61f0200u, 0xd63f0200u,
        0xd71f0801u, 0xd73f0801u, 0xd69f03e0u, 0xd6bf03e0u, 0xd4000001u,
        0xd4000002u, 0xd4000003u, 0xd4200000u, 0xd4400000u, 0x0000ffffu, 0
    };
    static const uint32_t Rejected[] = {
        0xd503233fu, 0xd503237fu, 0xd50323bfu, 0xd50323ffu, 0xd50320ffu,
        0xdac10000u, 0xdac143e3u, 0x9ac23064u, 0xf8200400u, 0xc85f7c20u,
        0xc8027c20u, 0x885ffc20u, 0x887f0440u, 0xdc000000u
    };
    static const uint32_t BackEdges[] = {
        0x17fffffeu, 0x97fffffeu, 0x54ffffc0u, 0x54ffffd1u,
        0xb4ffffc5u, 0x35ffffc5u, 0x36ffffc7u, 0xb7ffffc7u
    };
    PH_ARM64_PROLOGUE_PLAN Plan;
    uint8_t Code[68];
    size_t Index;

    for (Index = 0; Index < sizeof(Stops) / sizeof(Stops[0]); Index++) {
        Put(Code, Stops[Index]);
        CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
        CHECK(Plan.SkipReason == PH_HOOK_SKIP_EARLY_RET_OR_TRAP);
    }
    for (Index = 0; Index < sizeof(Rejected) / sizeof(Rejected[0]); Index++) {
        Put(Code, Rejected[Index]);
        CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
        CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
    }
    for (Index = 0; Index < sizeof(Code); Index += 4) {
        Put(Code + Index, NOP);
    }
    Put(Code + 4, BTI_C);
    CHECK(!PLAN(Code, 16, ENTRY_VA, FAR_VA, FAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
    Put(Code + 4, NOP);
    for (Index = 0; Index < sizeof(BackEdges) / sizeof(BackEdges[0]); Index++) {
        Put(Code + 12, BackEdges[Index]);
        Put(Code, NOP);
        CHECK(!PLAN(Code, 16, ENTRY_VA, FAR_VA, NEAR_VA, &Plan));
        CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);
        Put(Code, BTI_C);
        CHECK(!PLAN(Code, 16, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
        CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);
    }

    //
    // Branch back to the BTI instruction outside the patch.
    //

    Put(Code + 12, 0x17fffffdu);
    CHECK(!PLAN(Code, 16, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
    CHECK(!Plan.SkipReason);
    Put(Code + 12, NOP);
    Put(Code + 64, 0x17fffff1u);
    CHECK(!PLAN(Code, 68, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
#if defined(PH_WIN_HOOK_AGENT)
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);
#else
    CHECK(!Plan.SkipReason);
#endif
    Put(Code + 60, 0x17fffff2u);
    CHECK(!PLAN(Code, 64, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);
    Put(Code + 8, 0xd65f03c0u);
    CHECK(!PLAN(Code, 64, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
#if defined(PH_WIN_HOOK_AGENT)
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_INTERIOR_BRANCH);
#else
    CHECK(!Plan.SkipReason);
#endif
    return 0;
}

static
int
TestBranches(
    void
    )
{
    static const uint32_t Tests[] = {
        0x54000000u, 0x54000011u, 0xb4000005u, 0x3500000au,
        0x36f80007u, 0xb7f80002u
    };
    PH_ARM64_PROLOGUE_PLAN Plan;
    const uint8_t *Out = Plan.RelocatedCode;
    uint8_t Code[16];
    uint32_t Inverted;
    uint32_t Mask;
    size_t Index;

    for (Index = 0; Index < sizeof(Tests) / sizeof(Tests[0]); Index++) {
        //
        // Branch ahead 64 bytes.
        //

        Put(Code, Tests[Index] | 0x200);
        Mask = Index < 4 ? 0xffffe0u : 0x7ffe0u;
        Inverted = Tests[Index] ^ (Index < 2 ? 1u : 0x01000000u);
        CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, NEAR_VA, &Plan));
        CHECK(!Plan.SkipReason && Plan.RelocatedBytes == 8);
        CHECK(Get(Out) == (Tests[Index] | (0xff8200u & Mask)));
        CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, ENTRY_VA + 0x200000, &Plan));
        CHECK(!Plan.SkipReason && Plan.RelocatedBytes == 12);
        CHECK(Get(Out) == (Inverted | 0x40));
        CHECK(Get(Out + 4) == 0x17f8000fu);
        CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
        CHECK(!Plan.SkipReason && Plan.RelocatedBytes == 36);
        CHECK(Get(Out) == (Inverted | 0xa0));
        CHECK(!CheckLongJump(Out + 4, ENTRY_VA + 64));
        CHECK(!CheckLongJump(Out + 20, ENTRY_VA + 4));
    }
    Put(Code, 0x17ffffffu);
    CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Get(Out) == 0x17fffbffu);
    CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
    CHECK(!Plan.SkipReason && !CheckLongJump(Out, ENTRY_VA - 4));
    Put(Code, 0x94000010u);
    CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason);
#if defined(PH_WIN_HOOK_AGENT)
    CHECK(!CheckAddress(Out, 30, ENTRY_VA + 4));
    CHECK(Get(Out + 16) == 0x17fffc0cu && Plan.RelocatedBytes == 24);
#else
    CHECK(Get(Out) == 0x97fffc10u && Plan.RelocatedBytes == 8);
#endif
    CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
    CHECK(!Plan.SkipReason);
#if defined(PH_WIN_HOOK_AGENT)
    CHECK(!CheckAddress(Out, 30, ENTRY_VA + 4));
    CHECK(!CheckLongJump(Out + 16, ENTRY_VA + 64));
    CHECK(Plan.RelocatedBytes == 48);
    for (Index = 4; Index < 16; Index += 4) {
        Put(Code + Index, NOP);
    }
    CHECK(!PLAN(Code, 16, ENTRY_VA, FAR_VA, FAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
#else
    CHECK(Get(Out) == 0x100000beu && Plan.RelocatedBytes == 36);
    CHECK(!CheckLongJump(Out + 4, ENTRY_VA + 64));
    CHECK(!CheckLongJump(Out + 20, ENTRY_VA + 4));
#endif
    return 0;
}

static
int
TestData(
    void
    )
{
    static const uint32_t Loads[] = {
        0x18000005u, 0x58000002u, 0x9800001fu, 0x1c000000u,
        0x5c00001fu, 0x9c000004u, 0xd8000000u
    };
    static const uint32_t Expanded[] = {
        0xb94000a5u, 0xf9400042u, 0xb980021fu, 0xbd400200u,
        0xfd40021fu, 0x3dc00204u, NOP
    };
    PH_ARM64_PROLOGUE_PLAN Plan;
    const uint8_t *Out = Plan.RelocatedCode;
    uint8_t Code[16];
    size_t Index;
    uint32_t Base;

    //
    // ADR X9, #-1 points one byte before the instruction.
    //

    Put(Code, 0x70ffffe9u);
    CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
    CHECK(!Plan.SkipReason && !CheckAddress(Out, 9, ENTRY_VA - 1));

    //
    // ADRP X3, #-4096 points to the start of the preceding page.
    //

    Put(Code, 0xf0ffffe3u);
    CHECK(!PLAN(Code, 4, ENTRY_VA + 16, NEAR_VA, NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason && !CheckAddress(Out, 3, ENTRY_VA - 4096));
    Put(Code, 0x1000001fu);
    CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, NEAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Get(Out) == NOP);
    for (Index = 0; Index < sizeof(Loads) / sizeof(Loads[0]); Index++) {
        //
        // Load from PC + 64.
        //

        Put(Code, Loads[Index] | 0x200);
        CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, NEAR_VA, &Plan));
        CHECK(!Plan.SkipReason && Plan.RelocatedBytes == 8);
        CHECK(Get(Out) == (Loads[Index] | 0xff8200u));
        CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
        CHECK(!Plan.SkipReason);
        if (Expanded[Index] == NOP) {
            CHECK(Get(Out) == NOP && Plan.RelocatedBytes == 20);
        } else {
            Base = Index < 2 ? Loads[Index] & 31 : 16;
            CHECK(!CheckAddress(Out, Base, ENTRY_VA + 64));
            CHECK(Get(Out + 16) == Expanded[Index]);
            CHECK(Plan.RelocatedBytes == 36);
        }
    }
    for (Index = 0; Index < sizeof(Code); Index += 4) {
        Put(Code + Index, 0x9c000204u);
    }
    CHECK(!PLAN(Code, 16, ENTRY_VA, FAR_VA, FAR_VA, &Plan));
    CHECK(!Plan.SkipReason &&
          Plan.RelocatedBytes == sizeof(Plan.RelocatedCode));
    CHECK(!CheckLongJump(Out + 80, ENTRY_VA + 16));
#if defined(PH_WIN_HOOK_AGENT)
    Put(Code + 12, 0x94000010u);
    CHECK(!PLAN(Code, 16, ENTRY_VA, FAR_VA, FAR_VA, &Plan));
    CHECK(!Plan.SkipReason && Plan.RelocatedBytes == 92);
    CHECK(!CheckAddress(Out + 60, 30, ENTRY_VA + 16));
    CHECK(!CheckLongJump(Out + 76, ENTRY_VA + 76));
    Put(Code, NOP);

    //
    // The load at PC - 16 overlaps the patch by four bytes.
    //

    Put(Code + 4, 0x9cffff80u);
    CHECK(!PLAN(Code, 8, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);

    //
    // The load at PC - 20 ends just before the patch.
    //

    Put(Code + 4, 0x9cffff60u);
    CHECK(!PLAN(Code, 8, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
    CHECK(!Plan.SkipReason);
    Put(Code, 0x58000000u);
    CHECK(!PLAN(Code, 4, ENTRY_VA, NEAR_VA, FAR_VA, &Plan));
    CHECK(Plan.SkipReason == PH_HOOK_SKIP_UNSUPPORTED_INSN);
#endif
    return 0;
}

static
int
TestBounds(
    void
    )
{
    PH_ARM64_PROLOGUE_PLAN Plan;
    uint8_t *Code;
    uint32_t Size;
    uint32_t Index;
    uint32_t Seed = 41;
    uint32_t Iteration;

    for (Size = 1; Size < 80; Size++) {
        Code = malloc(Size);
        CHECK(Code);
        for (Iteration = 0; Iteration < 256; Iteration++) {
            for (Index = 0; Index < Size; Index++) {
                Seed = Seed * 1664525u + 1013904223u;
                Code[Index] = (uint8_t)(Seed >> 24);
            }
            CHECK(!PLAN(Code, Size, ENTRY_VA, Iteration & 1 ? NEAR_VA : FAR_VA,
                        Iteration & 2 ? NEAR_VA : FAR_VA, &Plan));
            if (Plan.SkipReason) {
                CHECK(!Plan.RelocatedBytes);
            } else {
                CHECK(Plan.StolenBytes == (Plan.UsesNearBranch ? 4u : 16u));
                CHECK(Plan.PatchOffset + Plan.StolenBytes <= Size);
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
    CHECK(!TestPatch());
    CHECK(!TestRejects());
    CHECK(!TestBranches());
    CHECK(!TestData());
    CHECK(!TestBounds());
    return 0;
}

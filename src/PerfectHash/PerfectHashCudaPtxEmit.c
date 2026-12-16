/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashCudaPtxEmit.c

Abstract:

    Emit PTX directly from online table metadata. Specialize the probe
    once per address space and replicate it across a thread's tile.
    No CUDA calls, table scans or compiler dependencies are required.

--*/

#include "stdafx.h"
#include "PerfectHashCudaPtxEmit.h"
#include "PerfectHashCudaSourceEmit.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct _PTX_EMITTER {
    PCHAR Text;
    SIZE_T Length;
    SIZE_T Capacity;
    BOOLEAN Overflow;
    BOOLEAN Wide;
    BOOLEAN Baked;
    BOOLEAN Check;
    BOOLEAN Streaming;
    BOOLEAN Async;
    BOOLEAN Parameterized;
    BYTE Items;
    const CHAR *Prefix;
    const PH_ONLINE_JIT_CUDA_PTX_OPTIONS *Options;
    const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *Table;
} PTX_EMITTER, *PPTX_EMITTER;

FORCEINLINE
VOID
PtxAppend(
    _Inout_ PPTX_EMITTER Emit,
    _In_reads_(Length) const CHAR *Text,
    _In_ SIZE_T Length
    )
{
    if (Length > Emit->Capacity - Emit->Length) {
        Emit->Overflow = TRUE;
        return;
    }

    memcpy(Emit->Text + Emit->Length, Text, Length);
    Emit->Length += Length;
}

FORCEINLINE
VOID
PtxWrite(
    _Inout_ PPTX_EMITTER Emit,
    _In_ const CHAR *Text
    )
{
    PtxAppend(Emit, Text, strlen(Text));
}

//
// PTX accepts base-16 integer constants for all operand widths. Format
// only the values that vary between tables, without a printf parser.
//

static
VOID
PtxNumber(
    _Inout_ PPTX_EMITTER Emit,
    _In_ ULONGLONG Value
    )
{
    CHAR Buffer[18];
    PCHAR End;
    PCHAR Cursor;

    End = Buffer + sizeof(Buffer);
    Cursor = End;
    do {
        *--Cursor = "0123456789abcdef"[Value & 15];
        Value >>= 4;
    } while (Value);
    *--Cursor = 'x';
    *--Cursor = '0';
    PtxAppend(Emit, Cursor, (SIZE_T)(End - Cursor));
}

static
VOID
PtxImmediate(
    _Inout_ PPTX_EMITTER Emit,
    _In_ const CHAR *Instruction,
    _In_ ULONGLONG Value
    )
{
    PtxWrite(Emit, Instruction);
    PtxNumber(Emit, Value);
    PtxWrite(Emit, ";\n");
}

//
// The reusable kernel takes the public descriptor by value. Derive every
// offset from its C declaration. Keep the original immediate forms for
// specialized kernels and device functions.
//

#define PTX_OFFSET(Field) offsetof(PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR, Field)

static
VOID
PtxLoadField(
    _Inout_ PPTX_EMITTER Emit,
    _In_ const CHAR *Instruction,
    _In_ SIZE_T Offset
    )
{
    PtxWrite(Emit, Instruction);
    PtxWrite(Emit, ", [Descriptor+");
    PtxNumber(Emit, Offset);
    PtxWrite(Emit, "];\n");
}

static
VOID
PtxOperand(
    _Inout_ PPTX_EMITTER Emit,
    _In_ ULONGLONG Value,
    _In_ const CHAR *Register
    )
{
    if (Emit->Parameterized) {
        PtxWrite(Emit, Register);
    } else {
        PtxNumber(Emit, Value);
    }
}

static
VOID
PtxValue(
    _Inout_ PPTX_EMITTER Emit,
    _In_ const CHAR *Instruction,
    _In_ ULONGLONG Value,
    _In_ const CHAR *Register
    )
{
    PtxWrite(Emit, Instruction);
    PtxOperand(Emit, Value, Register);
    PtxWrite(Emit, ";\n");
}

static
VOID
PtxDownsize(
    _Inout_ PPTX_EMITTER Emit
    )
{
    ULONG Index;
    ULONG Count;
    ULONGLONG Bitmap;
    const PERFECT_HASH_CUDA_DOWNSIZE_BIT_RUN *Run;
    PERFECT_HASH_CUDA_DOWNSIZE_BIT_RUN Runs[
        PERFECT_HASH_MAX_CUDA_DOWNSIZE_BIT_RUNS
    ];

    if (!Emit->Wide) {
        PtxWrite(Emit, "mov.u32 %d, %key;\n");
        return;
    }

    Bitmap = Emit->Table->Info.DownsizeBitmap;
    Count = Emit->Parameterized ? Emit->Table->RunCount :
                                  PhGetCudaDownsizeRuns(Bitmap, Runs);
    if (!Count) {
        PtxWrite(Emit, "cvt.u32.u64 %d, %key;\n");
        return;
    }

    //
    // The shared descriptor stores up to four shifted output masks.
    // Longer patterns use its fixed six-stage compression plan.
    //

    if (Emit->Parameterized &&
        Emit->Table->DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS) {
        PtxWrite(Emit, ".reg .u32 %runShift, %runMask;\n");
        for (Index = 0; Index < Count; Index++) {
            PtxLoadField(Emit, "ld.param.u32 %runShift",
                         PTX_OFFSET(RunShift) + Index * sizeof(ULONG));
            PtxLoadField(Emit, "ld.param.u32 %runMask",
                         PTX_OFFSET(RunMask) + Index * sizeof(ULONG));
            PtxWrite(Emit, "shr.u64 %bits, %key, %runShift;\n"
                           "cvt.u32.u64 %t, %bits;\n");
            if (!Index) {
                PtxWrite(Emit, "and.b32 %d, %t, %runMask;\n");
            } else {
                PtxWrite(Emit, "and.b32 %t, %t, %runMask;\n"
                               "or.b32 %d, %d, %t;\n");
            }
        }
        return;
    }

    if (!Emit->Parameterized &&
        Count <= PERFECT_HASH_MAX_CUDA_DOWNSIZE_INLINE_RUNS) {
        for (Index = 0; Index < Count; Index++) {
            Run = &Runs[Index];
            PtxWrite(Emit, "bfe.u64 %bits, %key, ");
            PtxNumber(Emit, Run->StartBit);
            PtxImmediate(Emit, ", ", Run->RunLength);
            if (!Index) {
                PtxWrite(Emit, "cvt.u32.u64 %d, %bits;\n");
            } else {
                PtxWrite(Emit, "cvt.u32.u64 %t, %bits;\n"
                               "bfi.b32 %d, %t, %d, ");
                PtxNumber(Emit, Run->OutOffset);
                PtxImmediate(Emit, ", ", Run->RunLength);
            }
        }
        return;
    }

    //
    // The descriptor already holds the six move masks for this bitmap.
    //

    if (Emit->Parameterized) {
        PtxWrite(Emit, ".reg .b64 %mask;\n");
        PtxLoadField(Emit, "ld.param.u64 %mask",
                     PTX_OFFSET(Info.DownsizeBitmap));
    }
    PtxValue(Emit, "and.b64 %bits, %key, ", Bitmap, "%mask");
    for (Index = 0; Index < 6; Index++) {
        ULONGLONG Mask;

        Mask = Emit->Table->MoveMask[Index];
        if (Emit->Parameterized) {
            PtxLoadField(Emit, "ld.param.u64 %mask",
                         PTX_OFFSET(MoveMask) + Index * sizeof(ULONGLONG));
        }
        if (Mask || Emit->Parameterized) {
            PtxValue(Emit, "and.b64 %move, %bits, ", Mask, "%mask");
            PtxWrite(Emit, "xor.b64 %bits, %bits, %move;\n");
            PtxImmediate(Emit, "shr.u64 %move, %move, ", 1u << Index);
            PtxWrite(Emit, "or.b64 %bits, %bits, %move;\n");
        }
    }
    PtxWrite(Emit, "cvt.u32.u64 %d, %bits;\n");
}

static
VOID
PtxChm(
    _Inout_ PPTX_EMITTER Emit,
    _In_ BOOLEAN Shared
    )
{
    const PH_ONLINE_JIT_TABLE_INFO *Info;
    ULONG Hash;
    ULONG Shift;
    ULONG Rotate;
    ULONG Vertex;
    ULONG Offset;
    BOOLEAN FastRange;
    BOOLEAN Narrow;
    const CHAR *Rotation;

    Info = &Emit->Table->Info;
    Hash = Info->HashFunctionId;
    FastRange = !!(Emit->Table->Flags & PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE);
    Narrow = (Info->AssignedElementSizeInBytes == sizeof(USHORT));
    Offset = FastRange ? Info->HashMask : Emit->Table->SecondOffset;

    PtxWrite(Emit, ".reg .b32 %d, %t, %v;\n"
                   ".reg .b64 %bits, %move;\n");
    PtxWrite(Emit, Narrow ? ".reg .u16 %a, %b;\n" : ".reg .u32 %a, %b;\n");
    PtxDownsize(Emit);

    for (Vertex = 0; Vertex < 2; Vertex++) {
        Shift = Info->Seed3 & 31;
        Rotate = (Info->Seed3 >> (Vertex ? 16 : 8)) & 31;
        if (Hash == PhOnlineJitHashMultiplyShiftR) {
            Shift = (Info->Seed3 >> (Vertex ? 8 : 0)) & 31;
            Rotate = Shift;
        }

        Rotation = Vertex ? "%rotate2" : "%rotate1";
        if (Hash == PhOnlineJitHashXorShiftMultiplyRX) {
            PtxValue(Emit, "shr.u32 %t, %d, ", Rotate, Rotation);
            PtxWrite(Emit, "xor.b32 %v, %d, %t;\n"
                           "mul.lo.u32 %v, %v, ");
        } else {
            PtxWrite(Emit, "mul.lo.u32 %v, %d, ");
        }
        PtxValue(Emit, "", Vertex ? Info->Seed2 : Info->Seed1,
                 Vertex ? "%seed2" : "%seed1");

        if (Hash == PhOnlineJitHashMulshrolate2RX ||
            Hash == PhOnlineJitHashMulshrolate4RX ||
            (FastRange && Hash == PhOnlineJitHashMultiplyShiftR)) {
            PtxValue(Emit, "shf.r.wrap.b32 %v, %v, %v, ", Rotate, Rotation);
        } else if (Hash == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
            PtxValue(Emit, "shr.u32 %t, %v, ", Rotate, Rotation);
            PtxWrite(Emit, "xor.b32 %v, %v, %t;\n");
        }

        if (Hash == PhOnlineJitHashMulshrolate4RX ||
            Hash == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
            PtxValue(Emit, "mul.lo.u32 %v, %v, ",
                     Vertex ? Info->Seed5 : Info->Seed4,
                     Vertex ? "%seed5" : "%seed4");
        }

        if (FastRange) {
            PtxValue(Emit, "mul.hi.u32 %v, %v, ", Info->HashMask, "%range");
        } else {
            PtxValue(Emit, "shr.u32 %v, %v, ", Shift,
                     Hash == PhOnlineJitHashMultiplyShiftR ?
                     Rotation : "%shift");
            if (Emit->Parameterized ||
                (0xffffffffu >> Shift) > Info->HashMask) {
                PtxValue(Emit, "and.b32 %v, %v, ", Info->HashMask, "%range");
            }
        }
        if (Vertex && (Offset || Emit->Parameterized)) {
            PtxValue(Emit, "add.u32 %v, %v, ", Offset,
                     FastRange ? "%range" : "%second");
        }
        PtxWrite(Emit, Narrow ? "mad.wide.u32 %addr, %v, 2, %table;\n" :
                                "mad.wide.u32 %addr, %v, 4, %table;\n");
        PtxWrite(Emit, Shared ? "ld.shared" : "ld.global.nc");
        PtxWrite(Emit, Narrow ? ".u16 " : ".u32 ");
        PtxWrite(Emit, Vertex ? "%b, [%addr];\n" : "%a, [%addr];\n");
    }

    //
    // FastRange omits the index mask. Wrap at the assigned width before
    // widening, since a 16-bit sum can overflow even for a build key.
    //

    if (Narrow) {
        PtxWrite(Emit, "add.u16 %a, %a, %b;\n"
                       "cvt.u32.u16 %slot, %a;\n");
    } else {
        PtxWrite(Emit, "add.u32 %slot, %a, %b;\n");
    }
    if (!FastRange) {
        PtxValue(Emit, "and.b32 %slot, %slot, ",
                 Info->IndexMask, "%indexMask");
    }
}

static
VOID
PtxPilot(
    _Inout_ PPTX_EMITTER Emit,
    _In_ BOOLEAN Shared
    )
{
    const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *Table;
    const PH_ONLINE_JIT_TABLE_INFO *Info;
    ULONGLONG Seed;
    BOOLEAN Multiple;

    Table = Emit->Table;
    Info = &Table->Info;
    Seed = ((ULONGLONG)Info->Seed2 << 32) | Info->Seed1;
    Multiple = (Table->NumParts > 1);

    PtxWrite(Emit, ".reg .b64 %h, %t, %c, %lo, %hi;\n"
                   ".reg .b32 %r, %s, %u;\n"
                   ".reg .pred %overflow;\n");
    if (Multiple) {
        PtxWrite(Emit, ".reg .u32 %part;\n");
    }
    PtxWrite(Emit, Emit->Wide ? "mov.u64 %h, %key;\n" :
                                "cvt.u64.u32 %h, %key;\n");
    PtxValue(Emit, "xor.b64 %h, %h, ", Seed, "%seed");
    PtxWrite(Emit,
        "shr.u64 %t, %h, 30;\n"
        "xor.b64 %h, %h, %t;\n"
        "mul.lo.u64 %h, %h, 0xbf58476d1ce4e5b9;\n"
        "shr.u64 %t, %h, 27;\n"
        "xor.b64 %h, %h, %t;\n"
        "mul.lo.u64 %h, %h, 0x94d049bb133111eb;\n"
        "shr.u64 %t, %h, 31;\n"
        "xor.b64 %h, %h, %t;\n"
        "shr.u64 %t, %h, 32;\n"
        "cvt.u32.u64 %r, %t;\n");

    if (Multiple) {
        PtxValue(Emit, "mul.hi.u32 %part, %r, ",
                 Table->NumParts, "%parts");
        PtxValue(Emit, "mul.lo.u32 %r, %r, ", Table->NumParts, "%parts");
    }

    //
    // Quadratic skew in fixed point. The remap precedes the pilot bytes.
    //

    PtxWrite(Emit, "mul.hi.u32 %s, %r, %r;\n"
                   "shr.u32 %u, %s, 2;\n"
                   "sub.u32 %s, %s, %u;\n"
                   "shr.u32 %r, %r, 2;\n"
                   "add.u32 %s, %s, %r;\n");
    PtxValue(Emit, "mul.hi.u32 %s, %s, ", Info->HashMask, "%range");
    PtxWrite(Emit, "cvt.u64.u32 %addr, %s;\n");
    if (Multiple) {
        PtxWrite(Emit, "mad.wide.u32 %addr, %part, ");
        PtxOperand(Emit, Info->HashMask, "%range");
        PtxWrite(Emit, ", %addr;\n");
    }
    if (Table->RemapCount || Emit->Parameterized) {
        PtxValue(Emit, "add.u64 %addr, %addr, ",
                 Table->RemapCount * 4ULL, "%pilotOffset");
    }
    PtxWrite(Emit, "add.u64 %addr, %addr, %table;\n");
    PtxWrite(Emit, Shared ? "ld.shared.u8 %r, [%addr];\n" :
                            "ld.global.nc.u8 %r, [%addr];\n");

    //
    // Generate the odd coefficient and fold both halves of the product.
    //

    PtxWrite(Emit,
        "add.u32 %r, %r, 1;\n"
        "cvt.u64.u32 %c, %r;\n"
        "mul.lo.u64 %c, %c, 0x9e3779b97f4a7c15;\n"
        "shr.u64 %t, %c, 30;\n"
        "xor.b64 %c, %c, %t;\n"
        "mul.lo.u64 %c, %c, 0xbf58476d1ce4e5b9;\n"
        "or.b64 %c, %c, 1;\n"
        "xor.b64 %t, %h, %c;\n"
        "mul.lo.u64 %lo, %t, %c;\n"
        "mul.hi.u64 %hi, %t, %c;\n"
        "xor.b64 %lo, %lo, %hi;\n"
        "mov.b64 {%r, %s}, %lo;\n"
        "xor.b32 %r, %r, %s;\n");
    PtxValue(Emit, "mul.hi.u32 %slot, %r, ",
                 Table->SlotsPerPart, "%slots");
    if (Multiple) {
        PtxWrite(Emit, "cvt.u64.u32 %t, %slot;\n"
                       "mad.wide.u32 %t, %part, ");
        PtxOperand(Emit, Table->SlotsPerPart, "%slots");
        PtxWrite(Emit, ", %t;\n"
                       "cvt.u32.u64 %slot, %t;\n");
    }
    if (Table->RemapCount || Emit->Parameterized) {
        if (!Multiple) {
            PtxWrite(Emit, "cvt.u64.u32 %t, %slot;\n");
        }
        PtxValue(Emit, "setp.ge.u64 %overflow, %t, ",
                 Info->NumberOfKeys, "%keyCount");
        PtxValue(Emit, "sub.u64 %t, %t, ",
                 Info->NumberOfKeys, "%keyCount");
        PtxWrite(Emit, "shl.b64 %t, %t, 2;\n"
                       "add.u64 %addr, %table, %t;\n"
                       "@%overflow ");
        PtxWrite(Emit, Shared ? "ld.shared.u32 %slot, [%addr];\n" :
                                "ld.global.nc.u32 %slot, [%addr];\n");
    }
}

static
VOID
PtxProbe(
    _Inout_ PPTX_EMITTER Emit,
    _In_ BOOLEAN Shared
    )
{
    PtxWrite(Emit, "{\n");
    if (Emit->Table->Flags & PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) {
        PtxPilot(Emit, Shared);
    } else {
        PtxChm(Emit, Shared);
    }

    if (Emit->Check) {
        //
        // A miss may hash beyond the dense ordered-key array. Predicate
        // both the access and the comparison on a valid slot.
        //

        PtxValue(Emit, "setp.lt.u32 %hit, %slot, ",
                 Emit->Table->Info.NumberOfKeys, "%limit");
        if (Emit->Wide) {
            PtxWrite(Emit, "mad.wide.u32 %addr, %slot, 8, %ordered;\n"
                           "@%hit ld.global.nc.u64 %found, [%addr];\n"
                           "@%hit setp.eq.u64 %hit, %found, %key;\n");
        } else {
            PtxWrite(Emit, "mad.wide.u32 %addr, %slot, 4, %ordered;\n"
                           "@%hit ld.global.nc.u32 %found, [%addr];\n"
                           "@%hit setp.eq.u32 %hit, %found, %key;\n");
        }
        PtxWrite(Emit, "@!%hit mov.u32 %slot, 0xffffffff;\n");
    }
    PtxWrite(Emit, "}\n");
}

static
VOID
PtxParameters(
    _Inout_ PPTX_EMITTER Emit
    )
{
    if (!Emit->Baked) {
        PtxWrite(Emit, ", .param .b64 TableData");
        if (Emit->Check) {
            PtxWrite(Emit, ", .param .b64 OrderedKeys");
        }
    }
    if (Emit->Parameterized) {
        PtxWrite(Emit, ", .param .align 8 .b8 Descriptor[");
        PtxNumber(Emit, sizeof(PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR));
        PtxWrite(Emit, "]");
    }
    PtxWrite(Emit, ")\n{\n"
                   ".reg .b64 %table, %addr, %ordered;\n"
                   ".reg .b32 %slot;\n"
                   ".reg .pred %hit;\n");
    PtxWrite(Emit, Emit->Wide ? ".reg .b64 %key, %found;\n" :
                                ".reg .b32 %key, %found;\n");

    if (Emit->Baked) {
        PtxImmediate(Emit, "mov.u64 %table, ",
                     Emit->Options->TableDataDeviceVa);
        if (Emit->Check) {
            PtxImmediate(Emit, "mov.u64 %ordered, ",
                         Emit->Options->OrderedKeysDeviceVa);
        }
    } else {
        PtxWrite(Emit, "ld.param.u64 %table, [TableData];\n");
        if (Emit->Check) {
            PtxWrite(Emit, "ld.param.u64 %ordered, [OrderedKeys];\n");
        }
    }
}

static
VOID
PtxFunction(
    _Inout_ PPTX_EMITTER Emit
    )
{
    PtxWrite(Emit, ".func (.param .b32 Result) ");
    PtxWrite(Emit, Emit->Prefix);
    PtxWrite(Emit, Emit->Wide ? "_lookup(.param .b64 Key" :
                                "_lookup(.param .b32 Key");
    PtxParameters(Emit);
    PtxWrite(Emit, Emit->Wide ? "ld.param.b64 %key, [Key];\n" :
                                "ld.param.b32 %key, [Key];\n");
    PtxProbe(Emit, FALSE);
    PtxWrite(Emit, "st.param.b32 [Result], %slot;\nret;\n}\n");
}

static
VOID
PtxStageTable(
    _Inout_ PPTX_EMITTER Emit
    )
{
    ULONGLONG Bytes;
    ULONGLONG Aligned;

    Bytes = Emit->Table->TableDataSizeInBytes;
    Aligned = Bytes & ~3ULL;

    //
    // Check in 64 bits so even a payload larger than UINT32_MAX always
    // takes the failure path. The entire block follows the same branch.
    //

    PtxWrite(Emit, "{\n"
                   ".reg .b64 %shared, %off, %step, %src, %dst;\n"
                   ".reg .b32 %word;\n"
                   "mov.u32 %word, %dynamic_smem_size;\n"
                   "cvt.u64.u32 %off, %word;\n");
    PtxValue(Emit, "setp.lt.u64 %done, %off, ", Bytes, "%bytes");
    PtxWrite(Emit, "@%done bra.uni TooSmall;\n"
                   "mov.u64 %shared, ");
    PtxWrite(Emit, Emit->Prefix);
    PtxWrite(Emit, "_shared;\n"
                   "mul.wide.u32 %off, %tid32, 4;\n"
                   "mul.wide.u32 %step, %threads, 4;\n"
                   "Copy:\n");
    PtxValue(Emit, "setp.ge.u64 %done, %off, ", Aligned, "%aligned");
    PtxWrite(Emit, "@%done bra Copied;\n"
                   "add.u64 %src, %table, %off;\n"
                   "add.u64 %dst, %shared, %off;\n");
    if (Emit->Async) {
        PtxWrite(Emit, "cp.async.ca.shared.global [%dst], [%src], 4;\n");
    } else {
        PtxWrite(Emit, "ld.global.nc.u32 %word, [%src];\n"
                       "st.shared.u32 [%dst], %word;\n");
    }
    PtxWrite(Emit, "add.u64 %off, %off, %step;\n"
                   "bra Copy;\n"
                   "Copied:\n");
    if (Emit->Async) {
        PtxWrite(Emit, "cp.async.wait_all;\n");
    }
    if (Bytes != Aligned || Emit->Parameterized) {
        //
        // The exported payload has no padding. Copy the remaining one
        // to three bytes without reading beyond the allocation.
        //

        PtxValue(Emit, "add.u64 %off, %tid64, ", Aligned, "%aligned");
        PtxWrite(Emit, "Tail:\n");
        PtxValue(Emit, "setp.ge.u64 %done, %off, ", Bytes, "%bytes");
        PtxWrite(Emit, "@%done bra Ready;\n"
                       "add.u64 %src, %table, %off;\n"
                       "add.u64 %dst, %shared, %off;\n"
                       "ld.global.nc.u8 %word, [%src];\n"
                       "st.shared.u8 [%dst], %word;\n"
                       "add.u64 %off, %off, %step64;\n"
                       "bra Tail;\n"
                       "Ready:\n");
    }
    PtxWrite(Emit, "bar.sync 0;\n"
                   "mov.u64 %table, %shared;\n}\n");
}

//
// Load invariant operands once before entering the grid-stride loop.
// Seed1 and Seed2 are consecutive words, not necessarily 8-byte aligned.
//

static
VOID
PtxLoadDescriptor(
    _Inout_ PPTX_EMITTER Emit,
    _In_ BOOLEAN Shared
    )
{
    ULONG Hash;
    BOOLEAN Pilot;

    Hash = Emit->Table->Info.HashFunctionId;
    Pilot = !!(Emit->Table->Flags & PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT);

    PtxWrite(Emit, ".reg .u32 %seed1, %seed2, %range;\n");
    PtxLoadField(Emit, "ld.param.u32 %seed1", PTX_OFFSET(Info.Seed1));
    PtxLoadField(Emit, "ld.param.u32 %seed2", PTX_OFFSET(Info.Seed2));
    PtxLoadField(Emit, "ld.param.u32 %range", PTX_OFFSET(Info.HashMask));
    if (Shared) {
        PtxWrite(Emit, ".reg .u64 %bytes, %aligned;\n");
        PtxLoadField(Emit, "ld.param.u64 %bytes",
                     PTX_OFFSET(TableDataSizeInBytes));
        PtxWrite(Emit, "and.b64 %aligned, %bytes, 0xfffffffffffffffc;\n");
    }
    if (Pilot || Emit->Check) {
        PtxWrite(Emit, ".reg .u64 %keyCount;\n");
        PtxLoadField(Emit, "ld.param.u64 %keyCount",
                     PTX_OFFSET(Info.NumberOfKeys));
        if (Emit->Check) {
            PtxWrite(Emit, ".reg .u32 %limit;\n"
                           "cvt.u32.u64 %limit, %keyCount;\n");
        }
    }
    if (Pilot) {
        PtxWrite(Emit, ".reg .u64 %seed, %pilotOffset;\n"
                       ".reg .u32 %slots, %remap;\n"
                       "mov.b64 %seed, {%seed1, %seed2};\n");
        PtxLoadField(Emit, "ld.param.u32 %slots", PTX_OFFSET(SlotsPerPart));
        PtxLoadField(Emit, "ld.param.u32 %remap", PTX_OFFSET(RemapCount));
        PtxWrite(Emit, "mul.wide.u32 %pilotOffset, %remap, 4;\n");
        if (Emit->Table->NumParts > 1) {
            PtxWrite(Emit, ".reg .u32 %parts;\n");
            PtxLoadField(Emit, "ld.param.u32 %parts", PTX_OFFSET(NumParts));
        }
        return;
    }

    PtxWrite(Emit, ".reg .u32 %seed3, %rotate1, %rotate2, %shift;\n");
    PtxLoadField(Emit, "ld.param.u32 %seed3", PTX_OFFSET(Info.Seed3));
    if (Hash == PhOnlineJitHashMultiplyShiftR) {
        PtxWrite(Emit, "and.b32 %rotate1, %seed3, 31;\n"
                       "bfe.u32 %rotate2, %seed3, 8, 5;\n");
    } else {
        PtxWrite(Emit, "and.b32 %shift, %seed3, 31;\n"
                       "bfe.u32 %rotate1, %seed3, 8, 5;\n"
                       "bfe.u32 %rotate2, %seed3, 16, 5;\n");
    }
    if (Hash == PhOnlineJitHashMulshrolate4RX ||
        Hash == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
        PtxWrite(Emit, ".reg .u32 %seed4, %seed5;\n");
        PtxLoadField(Emit, "ld.param.u32 %seed4", PTX_OFFSET(Info.Seed4));
        PtxLoadField(Emit, "ld.param.u32 %seed5", PTX_OFFSET(Info.Seed5));
    }
    if (!(Emit->Table->Flags & PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE)) {
        PtxWrite(Emit, ".reg .u32 %indexMask, %second;\n");
        PtxLoadField(Emit, "ld.param.u32 %indexMask",
                     PTX_OFFSET(Info.IndexMask));
        PtxLoadField(Emit, "ld.param.u32 %second", PTX_OFFSET(SecondOffset));
    }
}

static
VOID
PtxKernel(
    _Inout_ PPTX_EMITTER Emit,
    _In_ BOOLEAN Shared
    )
{
    SIZE_T Start;
    SIZE_T Length;
    ULONG Item;

    PtxWrite(Emit, ".visible .entry ");
    PtxWrite(Emit, Emit->Prefix);
    PtxWrite(Emit, Shared ? "_index_smem_kernel(" : "_index_kernel(");
    PtxWrite(Emit, ".param .b64 Keys, .param .b64 Indices, .param .b64 Count");
    PtxParameters(Emit);
    PtxWrite(Emit,
        ".reg .b64 %keys, %out, %count, %base, %stride, %pos;\n"
        ".reg .b64 %tid64, %step64;\n"
        ".reg .b32 %threads, %block, %grid, %tile, %tid32;\n"
        ".reg .pred %done, %valid;\n"
        "ld.param.u64 %keys, [Keys];\n"
        "ld.param.u64 %out, [Indices];\n"
        "ld.param.u64 %count, [Count];\n"
        "mov.u32 %threads, %ntid.x;\n"
        "mov.u32 %tid32, %tid.x;\n"
        "mov.u32 %block, %ctaid.x;\n"
        "mov.u32 %grid, %nctaid.x;\n"
        "cvt.u64.u32 %tid64, %tid32;\n"
        "cvt.u64.u32 %step64, %threads;\n");
    if (Emit->Parameterized) {
        PtxLoadDescriptor(Emit, Shared);
    }
    if (Shared) {
        PtxStageTable(Emit);
    }
    PtxImmediate(Emit, "mul.lo.u32 %tile, %threads, ", Emit->Items);
    PtxWrite(Emit, "mad.wide.u32 %base, %block, %tile, %tid64;\n"
                   "mul.wide.u32 %stride, %grid, %tile;\n"
                   "Probe:\n"
                   "setp.ge.u64 %done, %base, %count;\n"
                   "@%done ret;\n"
                   "mov.u64 %pos, %base;\n");

    //
    // Each item uses the same virtual registers. PTX scopes isolate
    // temporary declarations and allow independent probes to overlap.
    // Pad a partial tile with key zero and suppress its output stores.
    //

    Start = Emit->Length;
    if (Emit->Items > 1) {
        PtxWrite(Emit, "setp.lt.u64 %valid, %pos, %count;\n");
        PtxWrite(Emit, Emit->Wide ? "mov.u64 %key, 0;\n" :
                                    "mov.u32 %key, 0;\n");
    }
    PtxWrite(Emit, Emit->Wide ? "shl.b64 %addr, %pos, 3;\n" :
                                "shl.b64 %addr, %pos, 2;\n");
    PtxWrite(Emit, "add.u64 %addr, %keys, %addr;\n");
    if (Emit->Items > 1) {
        PtxWrite(Emit, "@%valid ");
    }
    PtxWrite(Emit, Emit->Streaming ? "ld.global.cs" : "ld.global.nc");
    PtxWrite(Emit, Emit->Wide ? ".u64 %key, [%addr];\n" :
                                ".u32 %key, [%addr];\n");
    PtxProbe(Emit, Shared);
    PtxWrite(Emit, "shl.b64 %addr, %pos, 2;\n"
                   "add.u64 %addr, %out, %addr;\n");
    if (Emit->Items > 1) {
        PtxWrite(Emit, "@%valid ");
    }
    PtxWrite(Emit, Emit->Streaming ? "st.global.cs.u32 [%addr], %slot;\n" :
                                     "st.global.u32 [%addr], %slot;\n");
    Length = Emit->Length - Start;
    for (Item = 1; Item < Emit->Items; Item++) {
        PtxWrite(Emit, "add.u64 %pos, %pos, %step64;\n");
        PtxAppend(Emit, Emit->Text + Start, Length);
    }
    PtxWrite(Emit, "add.u64 %base, %base, %stride;\n"
                   "bra Probe;\n");
    if (Shared) {
        PtxWrite(Emit,
            "TooSmall:\n"
            "mad.wide.u32 %pos, %block, %threads, %tid64;\n"
            "mul.wide.u32 %stride, %grid, %threads;\n"
            "Fill:\n"
            "setp.ge.u64 %done, %pos, %count;\n"
            "@%done ret;\n"
            "shl.b64 %addr, %pos, 2;\n"
            "add.u64 %addr, %out, %addr;\n"
            "st.global.u32 [%addr], 0xffffffff;\n"
            "add.u64 %pos, %pos, %stride;\n"
            "bra Fill;\n");
    }
    PtxWrite(Emit, "}\n");
}

//
// Use baseline .target names so the module remains JIT-compatible with
// later architectures. The PTX ISA .target directive lists the first ISA
// version supporting each SM. Use PTX 7.x where possible.
//

static
const CHAR *
PtxTarget(
    _In_ ULONG Major,
    _In_ ULONG Minor
    )
{
    if (Major > 99 || Minor > 9) {
        return NULL;
    }
    switch (Major * 10 + Minor) {
        case 50: return ".version 7.0\n.target sm_50";
        case 52: return ".version 7.0\n.target sm_52";
        case 53: return ".version 7.0\n.target sm_53";
        case 60: return ".version 7.0\n.target sm_60";
        case 61: return ".version 7.0\n.target sm_61";
        case 62: return ".version 7.0\n.target sm_62";
        case 70: return ".version 7.0\n.target sm_70";
        case 72: return ".version 7.0\n.target sm_72";
        case 75: return ".version 7.0\n.target sm_75";
        case 0:
        case 80: return ".version 7.0\n.target sm_80";
        case 86: return ".version 7.1\n.target sm_86";
        case 87: return ".version 7.4\n.target sm_87";
        case 88: return ".version 9.0\n.target sm_88";
        case 89: return ".version 7.8\n.target sm_89";
        case 90: return ".version 7.8\n.target sm_90";
        case 100: return ".version 8.6\n.target sm_100";
        case 101: return ".version 8.6\n.target sm_101";
        case 103: return ".version 8.8\n.target sm_103";
        case 107: return ".version 9.4\n.target sm_107";
        case 110: return ".version 9.0\n.target sm_110";
        case 120: return ".version 8.7\n.target sm_120";
        case 121: return ".version 8.8\n.target sm_121";
        default: return NULL;
    }
}

static
BOOLEAN
PtxValidPrefix(
    _In_ const CHAR *Prefix
    )
{
    ULONG Index;
    CHAR Value;

    for (Index = 0; Index <= 128; Index++) {
        Value = Prefix[Index];
        if (!Value) {
            return Index != 0;
        }
        if (Value != '_' &&
            !(Value >= 'A' && Value <= 'Z') &&
            !(Value >= 'a' && Value <= 'z') &&
            !(Index && Value >= '0' && Value <= '9')) {
            return FALSE;
        }
    }
    return FALSE;
}

_Use_decl_annotations_
HRESULT
PhEmitCudaPtx(
    const PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *Descriptor,
    const PH_ONLINE_JIT_CUDA_PTX_OPTIONS *Options,
    PCHAR *PtxText,
    PSIZE_T PtxSize
    )
{
    const PH_ONLINE_JIT_CUDA_PTX_OPTIONS Defaults = {0};
    const CHAR *Target;
    PTX_EMITTER Emit = {0};
    ULONG Flags;
    ULONG Items;
    BOOLEAN DirectOnly;

    if (!Options) {
        Options = &Defaults;
    } else if (Options->SizeOfStruct < sizeof(*Options)) {
        return E_INVALIDARG;
    }

    Flags = Options->Flags;
    if (Flags & ~(PH_ONLINE_JIT_CUDA_PTX_FLAG_OMIT_KERNELS |
                  PH_ONLINE_JIT_CUDA_PTX_FLAG_BAKE_DEVICE_POINTERS |
                  PH_ONLINE_JIT_CUDA_PTX_FLAG_STREAM_IO |
                  PH_ONLINE_JIT_CUDA_PTX_FLAG_CHECK_MEMBERSHIP |
                  PH_ONLINE_JIT_CUDA_PTX_FLAG_PARAMETERIZED |
                  PH_ONLINE_JIT_CUDA_PTX_FLAG_DIRECT_ONLY)) {
        return E_INVALIDARG;
    }

    Target = PtxTarget(Options->TargetSmMajor, Options->TargetSmMinor);
    Emit.Options = Options;
    Emit.Table = Descriptor;
    Emit.Prefix = Options->SymbolPrefix ? Options->SymbolPrefix : "ph";
    Items = Options->ItemsPerThread ? Options->ItemsPerThread : 1;
    Emit.Wide = (Descriptor->Info.OriginalKeySizeInBytes == sizeof(ULONGLONG));
    Emit.Async = (!Options->TargetSmMajor || Options->TargetSmMajor >= 8);
    Emit.Baked = !!(Flags & PH_ONLINE_JIT_CUDA_PTX_FLAG_BAKE_DEVICE_POINTERS);
    Emit.Check = !!(Flags & PH_ONLINE_JIT_CUDA_PTX_FLAG_CHECK_MEMBERSHIP);
    Emit.Streaming = !!(Flags & PH_ONLINE_JIT_CUDA_PTX_FLAG_STREAM_IO);

    DirectOnly = !!(Flags & PH_ONLINE_JIT_CUDA_PTX_FLAG_DIRECT_ONLY);
    Emit.Parameterized = !!(Flags & PH_ONLINE_JIT_CUDA_PTX_FLAG_PARAMETERIZED);
    if ((Emit.Parameterized && Emit.Baked) ||
        ((DirectOnly || Emit.Parameterized) &&
         (Flags & PH_ONLINE_JIT_CUDA_PTX_FLAG_OMIT_KERNELS)) ||
        !Target || !PtxValidPrefix(Emit.Prefix) ||
        Items > 8 || (Items & (Items - 1))) {
        return E_INVALIDARG;
    }
    Emit.Items = (BYTE)Items;
    if (Emit.Baked) {
        if (!Options->TableDataDeviceVa || (Options->TableDataDeviceVa & 3)) {
            return E_INVALIDARG;
        }
        if (Emit.Check &&
            (!Options->OrderedKeysDeviceVa ||
             (Options->OrderedKeysDeviceVa & (Emit.Wide ? 7 : 3)))) {
            return E_INVALIDARG;
        }
    }

    //
    // Reserve 4 KiB per unrolled probe plus 8 KiB for kernel scaffolding.
    // All writes are checked, including copies of the repeated probe.
    //

    Emit.Capacity = (Flags & PH_ONLINE_JIT_CUDA_PTX_FLAG_OMIT_KERNELS) ?
                    4096 : 8192 + 2 * Items * 4096;
    Emit.Text = (PCHAR)malloc(Emit.Capacity + 1);
    if (!Emit.Text) {
        return E_OUTOFMEMORY;
    }

    if (Flags & PH_ONLINE_JIT_CUDA_PTX_FLAG_OMIT_KERNELS) {
        PtxFunction(&Emit);
    } else {
        PtxWrite(&Emit, Target);
        PtxWrite(&Emit, "\n.address_size 64\n");
        if (!DirectOnly) {
            PtxWrite(&Emit, ".extern .shared .align 8 .b8 ");
            PtxWrite(&Emit, Emit.Prefix);
            PtxWrite(&Emit, "_shared[];\n");
        }
        PtxKernel(&Emit, FALSE);
        if (!DirectOnly) {
            PtxKernel(&Emit, TRUE);
        }
    }
    if (Emit.Overflow) {
        free(Emit.Text);
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    Emit.Text[Emit.Length] = '\0';
    *PtxText = Emit.Text;
    if (PtxSize) {
        *PtxSize = Emit.Length;
    }
    return S_OK;
}

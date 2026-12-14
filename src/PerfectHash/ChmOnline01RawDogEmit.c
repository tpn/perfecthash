/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    ChmOnline01RawDogEmit.c

Abstract:

    Programmatic x86-64 (Scalar, AVX, AVX2, AVX-512 EVEX vprord) and ARM64
    (A64 + AdvSIMD NEON) machine-code emitter for RawDog JIT scalar, fixed-width
    pointer vector, and loop-in-JIT batch lookup kernels with inline immediates.

--*/

#include "stdafx.h"

#if defined(PH_HAS_RAWDOG_JIT)

#include <stdint.h>
#include <string.h>

#include "ChmOnline01RawDogEmit.h"

typedef struct _RAWDOG_EMIT_BUFFER {
    PBYTE Data;
    SIZE_T Length;
    SIZE_T Capacity;
    BOOLEAN Overflow;
    BYTE Reserved[7];
} RAWDOG_EMIT_BUFFER;
typedef RAWDOG_EMIT_BUFFER *PRAWDOG_EMIT_BUFFER;

FORCEINLINE
VOID
RawDogBufInit(
    _Out_ PRAWDOG_EMIT_BUFFER Buf,
    _Out_writes_(Capacity) PBYTE Storage,
    _In_ SIZE_T Capacity
    )
{
    Buf->Data = Storage;
    Buf->Length = 0;
    Buf->Capacity = Capacity;
    Buf->Overflow = FALSE;
}

FORCEINLINE
VOID
RawDogEmitBytes(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_reads_(Count) const BYTE *Bytes,
    _In_ SIZE_T Count
    )
{
    if (Buf->Length + Count > Buf->Capacity) {
        Buf->Overflow = TRUE;
        return;
    }
    memcpy(Buf->Data + Buf->Length, Bytes, Count);
    Buf->Length += Count;
}

FORCEINLINE
VOID
RawDogEmitU32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ uint32_t Value
    )
{
    RawDogEmitBytes(Buf, (const BYTE *)&Value, sizeof(Value));
}

static
HRESULT
RawDogFinalizeExecutableCode(
    _In_ const RAWDOG_EMIT_BUFFER *Buf,
    _Out_ PBYTE *CodeOut
    )
{
    SYSTEM_INFO SystemInfo;
    SIZE_T RuntimePageSize;
    SIZE_T AllocSize;
    PBYTE Code;
    DWORD OldProtect = 0;
    BOOL Success;

    if (!ARGUMENT_PRESENT(Buf) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    *CodeOut = NULL;

    if (Buf->Overflow || Buf->Length == 0) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    GetSystemInfo(&SystemInfo);
    RuntimePageSize = (SystemInfo.dwPageSize >= PAGE_SIZE)
        ? (SIZE_T)SystemInfo.dwPageSize
        : (SIZE_T)PAGE_SIZE;
    AllocSize = ALIGN_UP(Buf->Length, RuntimePageSize);

    Code = (PBYTE)VirtualAlloc(NULL,
                               AllocSize,
                               MEM_RESERVE | MEM_COMMIT,
                               PAGE_READWRITE);
    if (!Code) {
        SYS_ERROR(VirtualAlloc);
        return E_OUTOFMEMORY;
    }

    memcpy(Code, Buf->Data, Buf->Length);

    Success = VirtualProtect(Code,
                             AllocSize,
                             PAGE_EXECUTE_READ,
                             &OldProtect);
    if (!Success) {
        SYS_ERROR(VirtualProtect);
        VirtualFree(Code, 0, MEM_RELEASE);
        return PH_E_SYSTEM_CALL_FAILED;
    }

#ifdef PH_WINDOWS
    FlushInstructionCache(GetCurrentProcess(), Code, Buf->Length);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin___clear_cache((char *)Code, (char *)Code + Buf->Length);
#endif

    *CodeOut = Code;
    return S_OK;
}

_Use_decl_annotations_
HRESULT
RawDogBuildEmitSpecFromTable(
    PPERFECT_HASH_TABLE Table,
    ULONGLONG AssignedBase,
    PRAWDOG_EMIT_SPEC Spec
    )
{
    PTABLE_INFO_ON_DISK TableInfo;
    ULONG_BYTES Seed3Bytes;

    if (!ARGUMENT_PRESENT(Table) ||
        !ARGUMENT_PRESENT(Table->TableInfoOnDisk) ||
        !ARGUMENT_PRESENT(Spec)) {
        return E_POINTER;
    }

    if (Table->MaskFunctionId != PerfectHashAndMaskFunctionId) {
        return PH_E_NOT_IMPLEMENTED;
    }

    memset(Spec, 0, sizeof(*Spec));

    TableInfo = Table->TableInfoOnDisk;
    Seed3Bytes.AsULong = TableInfo->Seed3;

    Spec->HashFunctionId = Table->HashFunctionId;
    Spec->MaskFunctionId = Table->MaskFunctionId;
    Spec->AssignedBase = AssignedBase;
    Spec->Assigned2Base = AssignedBase;
    Spec->Seed1 = TableInfo->Seed1;
    Spec->Seed2 = TableInfo->Seed2;
    Spec->Seed4 = TableInfo->Seed4;
    Spec->Seed5 = TableInfo->Seed5;
    Spec->Shift1 = (ULONG)Seed3Bytes.Byte1 & 31u;
    Spec->Shift2 = (ULONG)Seed3Bytes.Byte1 & 31u;
    Spec->Rot1 = (ULONG)Seed3Bytes.Byte2 & 31u;
    Spec->Rot2 = (ULONG)Seed3Bytes.Byte3 & 31u;
    Spec->HashMask = Table->HashMask;
    Spec->IndexMask = Table->IndexMask;
    Spec->UseAssigned16 = (Table->State.UsingAssigned16 != FALSE);
    Spec->UseFastRange = (Table->State.UsingFastRange != FALSE);
    Spec->UseBipartite = (
        Table->State.UsingBipartite != FALSE ||
        Spec->UseFastRange
    );

    if (Spec->UseBipartite) {
        const ULONG HalfVertices = Spec->UseFastRange
            ? Table->HashMask
            : Table->HashModulus;
        const uint64_t ElemBytes = Spec->UseAssigned16
            ? sizeof(uint16_t)
            : sizeof(uint32_t);
        Spec->HalfVertices = HalfVertices;
        Spec->Assigned2Base = AssignedBase + (uint64_t)HalfVertices * ElemBytes;
    }

    if (Spec->UseFastRange) {
        Spec->OmitIndexMask = TRUE;
        Spec->Shift1 = 0;
        Spec->Shift2 = 0;
    }

    switch ((ULONG)Table->HashFunctionId) {
        case PerfectHashHashMultiplyShiftRFunctionId:
            if (Spec->UseFastRange) {
                Spec->Rot1 = (ULONG)Seed3Bytes.Byte1 & 31u;
                Spec->Rot2 = (ULONG)Seed3Bytes.Byte2 & 31u;
                Spec->HasRot1 = (Spec->Rot1 != 0);
                Spec->HasRot2 = (Spec->Rot2 != 0);
                Spec->HasHashMask = FALSE;
            } else {
                Spec->Shift2 = (ULONG)Seed3Bytes.Byte2 & 31u;
                Spec->HasHashMask = TRUE;
            }
            break;

        case PerfectHashHashMultiplyShiftRXFunctionId:
            break;

        case PerfectHashHashMulshrolate2RXFunctionId:
            Spec->HasRot1 = TRUE;
            Spec->HasRot2 = TRUE;
            break;

        case PerfectHashHashMulshrolate4RXFunctionId:
            Spec->HasRot1 = TRUE;
            Spec->HasRot2 = TRUE;
            Spec->HasSeed4 = TRUE;
            Spec->HasSeed5 = TRUE;
            break;

        case PerfectHashHashXorShiftMultiplyRXFunctionId:
            Spec->HasPreXorShift = TRUE;
            break;

        case PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId:
            Spec->HasPostXorShift = TRUE;
            Spec->HasSeed4 = TRUE;
            Spec->HasSeed5 = TRUE;
            break;

        default:
            return PH_E_NOT_IMPLEMENTED;
    }

    return S_OK;
}

#if defined(PH_RAWDOG_X64)

FORCEINLINE
VOID
RawDogEmitU8(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ BYTE Value
    )
{
    if (Buf->Length + 1 > Buf->Capacity) {
        Buf->Overflow = TRUE;
        return;
    }
    Buf->Data[Buf->Length++] = Value;
}

FORCEINLINE
VOID
RawDogEmitU64(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ uint64_t Value
    )
{
    RawDogEmitBytes(Buf, (const BYTE *)&Value, sizeof(Value));
}

//
// x86-64 architectural GPR indices.
//
#define X64_RAX 0u
#define X64_RCX 1u
#define X64_RDX 2u
#define X64_RSP 4u
#define X64_RSI 6u
#define X64_RDI 7u
#define X64_R8  8u
#define X64_R9  9u
#define X64_R10 10u
#define X64_R11 11u

FORCEINLINE
VOID
X64EmitMovReg64(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Dst,
    _In_ ULONG Src
    )
{
    BYTE Rex = (BYTE)(0x48u | (((Src >> 3) & 1u) << 2) | ((Dst >> 3) & 1u));
    RawDogEmitU8(Buf, Rex);
    RawDogEmitU8(Buf, 0x89u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((Src & 7u) << 3) | (Dst & 7u)));
}

FORCEINLINE
VOID
X64EmitMovReg32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Dst,
    _In_ ULONG Src
    )
{
    BYTE Rex = (BYTE)((((Src >> 3) & 1u) << 2) | ((Dst >> 3) & 1u));
    if (Rex != 0) {
        RawDogEmitU8(Buf, (BYTE)(0x40u | Rex));
    }
    RawDogEmitU8(Buf, 0x89u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((Src & 7u) << 3) | (Dst & 7u)));
}

FORCEINLINE
VOID
X64EmitXorReg32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Dst,
    _In_ ULONG Src
    )
{
    BYTE Rex = (BYTE)((((Src >> 3) & 1u) << 2) | ((Dst >> 3) & 1u));
    if (Rex != 0) {
        RawDogEmitU8(Buf, (BYTE)(0x40u | Rex));
    }
    RawDogEmitU8(Buf, 0x31u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((Src & 7u) << 3) | (Dst & 7u)));
}

FORCEINLINE
VOID
X64EmitMovImm64(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Dst,
    _In_ uint64_t Value
    )
{
    BYTE Rex = (BYTE)(0x48u | ((Dst >> 3) & 1u));
    RawDogEmitU8(Buf, Rex);
    RawDogEmitU8(Buf, (BYTE)(0xB8u + (Dst & 7u)));
    RawDogEmitU64(Buf, Value);
}

FORCEINLINE
VOID
X64EmitMovEaxImm32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ uint32_t Value
    )
{
    RawDogEmitU8(Buf, 0xB8u);
    RawDogEmitU32(Buf, Value);
}

FORCEINLINE
VOID
X64EmitImulReg32Imm32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Dst,
    _In_ ULONG Src,
    _In_ uint32_t Imm32
    )
{
    BYTE Rex = (BYTE)((((Dst >> 3) & 1u) << 2) | ((Src >> 3) & 1u));
    if (Rex != 0) {
        RawDogEmitU8(Buf, (BYTE)(0x40u | Rex));
    }
    RawDogEmitU8(Buf, 0x69u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((Dst & 7u) << 3) | (Src & 7u)));
    RawDogEmitU32(Buf, Imm32);
}

FORCEINLINE
VOID
X64EmitRorReg32Imm8(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Reg,
    _In_ ULONG Count
    )
{
    Count &= 31u;
    if (Count == 0) {
        return;
    }
    if (Reg >= 8u) {
        RawDogEmitU8(Buf, 0x41u);
    }
    RawDogEmitU8(Buf, 0xC1u);
    RawDogEmitU8(Buf, (BYTE)(0xC8u | (Reg & 7u)));
    RawDogEmitU8(Buf, (BYTE)Count);
}

FORCEINLINE
VOID
X64EmitShrReg32Imm8(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Reg,
    _In_ ULONG Count
    )
{
    Count &= 31u;
    if (Count == 0) {
        return;
    }
    if (Reg >= 8u) {
        RawDogEmitU8(Buf, 0x41u);
    }
    RawDogEmitU8(Buf, 0xC1u);
    RawDogEmitU8(Buf, (BYTE)(0xE8u | (Reg & 7u)));
    RawDogEmitU8(Buf, (BYTE)Count);
}

FORCEINLINE
VOID
X64EmitAndReg32Imm32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Reg,
    _In_ uint32_t Mask
    )
{
    if (Reg == X64_RAX) {
        RawDogEmitU8(Buf, 0x25u);
        RawDogEmitU32(Buf, Mask);
        return;
    }
    if (Reg >= 8u) {
        RawDogEmitU8(Buf, 0x41u);
    }
    RawDogEmitU8(Buf, 0x81u);
    RawDogEmitU8(Buf, (BYTE)(0xE0u | (Reg & 7u)));
    RawDogEmitU32(Buf, Mask);
}

FORCEINLINE
SIZE_T
X64EmitJccRel32Placeholder(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ BYTE CondOpcode
    )
{
    SIZE_T PatchOffset;
    RawDogEmitU8(Buf, 0x0Fu);
    RawDogEmitU8(Buf, CondOpcode);
    PatchOffset = Buf->Length;
    RawDogEmitU32(Buf, 0);
    return PatchOffset;
}

FORCEINLINE
VOID
X64PatchRel32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ SIZE_T PatchOffset,
    _In_ SIZE_T TargetOffset
    )
{
    int32_t Rel32;
    if (Buf->Overflow || PatchOffset + sizeof(int32_t) > Buf->Length) {
        Buf->Overflow = TRUE;
        return;
    }
    Rel32 = (int32_t)((int64_t)TargetOffset - (int64_t)(PatchOffset + 4));
    memcpy(Buf->Data + PatchOffset, &Rel32, sizeof(Rel32));
}

FORCEINLINE
VOID
X64EmitJccRel32To(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ BYTE CondOpcode,
    _In_ SIZE_T TargetOffset
    )
{
    SIZE_T Patch = X64EmitJccRel32Placeholder(Buf, CondOpcode);
    X64PatchRel32(Buf, Patch, TargetOffset);
}

//
// Emits table lookup + combine into EAX given:
//   R10 = AssignedBase
//   (optional Rcx/disp32 if UseBipartite)
//   RAX = zero-extended Vertex1
//   RDX = zero-extended Vertex2
//
static
VOID
X64EmitLookupAndCombineFromRaxRdx(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec
    )
{
    const int64_t Assigned2Delta =
        (int64_t)Spec->Assigned2Base - (int64_t)Spec->AssignedBase;
    const BOOLEAN UseDisp32ForV2 =
        (Spec->UseBipartite != FALSE) &&
        (Assigned2Delta != 0) &&
        (Assigned2Delta >= INT32_MIN) &&
        (Assigned2Delta <= INT32_MAX);

    if (!Spec->UseAssigned16) {
        // mov eax, dword [r10 + rax*4] -> 41 8B 04 82
        RawDogEmitU8(Buf, 0x41u);
        RawDogEmitU8(Buf, 0x8Bu);
        RawDogEmitU8(Buf, 0x04u);
        RawDogEmitU8(Buf, 0x82u);

        if (!Spec->UseBipartite || Assigned2Delta == 0) {
            // add eax, dword [r10 + rdx*4] -> 41 03 04 92
            RawDogEmitU8(Buf, 0x41u);
            RawDogEmitU8(Buf, 0x03u);
            RawDogEmitU8(Buf, 0x04u);
            RawDogEmitU8(Buf, 0x92u);
        } else if (UseDisp32ForV2) {
            // add eax, dword [r10 + rdx*4 + disp32] -> 41 03 84 92 <disp32>
            RawDogEmitU8(Buf, 0x41u);
            RawDogEmitU8(Buf, 0x03u);
            RawDogEmitU8(Buf, 0x84u);
            RawDogEmitU8(Buf, 0x92u);
            RawDogEmitU32(Buf, (uint32_t)(int32_t)Assigned2Delta);
        } else {
            X64EmitMovImm64(Buf, X64_RCX, Spec->Assigned2Base);
            // add eax, dword [rcx + rdx*4] -> 03 04 91
            RawDogEmitU8(Buf, 0x03u);
            RawDogEmitU8(Buf, 0x04u);
            RawDogEmitU8(Buf, 0x91u);
        }
    } else {
        // movzx eax, word [r10 + rax*2] -> 41 0F B7 04 42
        RawDogEmitU8(Buf, 0x41u);
        RawDogEmitU8(Buf, 0x0Fu);
        RawDogEmitU8(Buf, 0xB7u);
        RawDogEmitU8(Buf, 0x04u);
        RawDogEmitU8(Buf, 0x42u);

        if (!Spec->UseBipartite || Assigned2Delta == 0) {
            // movzx edx, word [r10 + rdx*2] -> 41 0F B7 14 52
            RawDogEmitU8(Buf, 0x41u);
            RawDogEmitU8(Buf, 0x0Fu);
            RawDogEmitU8(Buf, 0xB7u);
            RawDogEmitU8(Buf, 0x14u);
            RawDogEmitU8(Buf, 0x52u);
        } else if (UseDisp32ForV2) {
            // movzx edx, word [r10 + rdx*2 + disp32] -> 41 0F B7 94 52 <disp32>
            RawDogEmitU8(Buf, 0x41u);
            RawDogEmitU8(Buf, 0x0Fu);
            RawDogEmitU8(Buf, 0xB7u);
            RawDogEmitU8(Buf, 0x94u);
            RawDogEmitU8(Buf, 0x52u);
            RawDogEmitU32(Buf, (uint32_t)(int32_t)Assigned2Delta);
        } else {
            X64EmitMovImm64(Buf, X64_RCX, Spec->Assigned2Base);
            // movzx edx, word [rcx + rdx*2] -> 0F B7 14 51
            RawDogEmitU8(Buf, 0x0Fu);
            RawDogEmitU8(Buf, 0xB7u);
            RawDogEmitU8(Buf, 0x14u);
            RawDogEmitU8(Buf, 0x51u);
        }

        // add eax, edx -> 01 D0
        RawDogEmitU8(Buf, 0x01u);
        RawDogEmitU8(Buf, 0xD0u);
    }

    if (!Spec->OmitIndexMask) {
        X64EmitAndReg32Imm32(Buf, X64_RAX, Spec->IndexMask);
    } else if (Spec->UseAssigned16) {
        // movzx eax, ax -> 0F B7 C0 (uint16_t modular wraparound)
        RawDogEmitU8(Buf, 0x0Fu);
        RawDogEmitU8(Buf, 0xB7u);
        RawDogEmitU8(Buf, 0xC0u);
    }
}

//
// Emits scalar hash computation of Key (in KeyReg, may equal RAX or RDI/RCX)
// producing Vertex1 in EAX and Vertex2 in EDX.
// Note: computes EDX (Vertex2) from KeyReg FIRST when KeyReg == RAX so KeyReg
// is not overwritten before Vertex2 is computed.
//
static
VOID
X64EmitScalarVerticesFromKeyReg(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG KeyReg
    )
{
    const ULONG ScratchReg = (KeyReg == X64_RCX) ? X64_R8 : X64_RCX;

    // Vertex 2 -> EDX
    if (Spec->HasPreXorShift) {
        X64EmitMovReg32(Buf, X64_RDX, KeyReg);
        X64EmitMovReg32(Buf, ScratchReg, X64_RDX);
        X64EmitShrReg32Imm8(Buf, ScratchReg, Spec->Rot2);
        X64EmitXorReg32(Buf, X64_RDX, ScratchReg);
        X64EmitImulReg32Imm32(Buf, X64_RDX, X64_RDX, Spec->Seed2);
    } else {
        X64EmitImulReg32Imm32(Buf, X64_RDX, KeyReg, Spec->Seed2);
        if (Spec->HasRot2) {
            X64EmitRorReg32Imm8(Buf, X64_RDX, Spec->Rot2);
        } else if (Spec->HasPostXorShift) {
            X64EmitMovReg32(Buf, ScratchReg, X64_RDX);
            X64EmitShrReg32Imm8(Buf, ScratchReg, Spec->Rot2);
            X64EmitXorReg32(Buf, X64_RDX, ScratchReg);
        }
        if (Spec->HasSeed5) {
            X64EmitImulReg32Imm32(Buf, X64_RDX, X64_RDX, Spec->Seed5);
        }
    }
    X64EmitShrReg32Imm8(Buf, X64_RDX, Spec->Shift2);
    if (Spec->HasHashMask) {
        X64EmitAndReg32Imm32(Buf, X64_RDX, Spec->HashMask);
    }

    // Vertex 1 -> EAX
    if (Spec->HasPreXorShift) {
        X64EmitMovReg32(Buf, X64_RAX, KeyReg);
        X64EmitMovReg32(Buf, ScratchReg, X64_RAX);
        X64EmitShrReg32Imm8(Buf, ScratchReg, Spec->Rot1);
        X64EmitXorReg32(Buf, X64_RAX, ScratchReg);
        X64EmitImulReg32Imm32(Buf, X64_RAX, X64_RAX, Spec->Seed1);
    } else {
        X64EmitImulReg32Imm32(Buf, X64_RAX, KeyReg, Spec->Seed1);
        if (Spec->HasRot1) {
            X64EmitRorReg32Imm8(Buf, X64_RAX, Spec->Rot1);
        } else if (Spec->HasPostXorShift) {
            X64EmitMovReg32(Buf, ScratchReg, X64_RAX);
            X64EmitShrReg32Imm8(Buf, ScratchReg, Spec->Rot1);
            X64EmitXorReg32(Buf, X64_RAX, ScratchReg);
        }
        if (Spec->HasSeed4) {
            X64EmitImulReg32Imm32(Buf, X64_RAX, X64_RAX, Spec->Seed4);
        }
    }
    X64EmitShrReg32Imm8(Buf, X64_RAX, Spec->Shift1);
    if (Spec->HasHashMask) {
        X64EmitAndReg32Imm32(Buf, X64_RAX, Spec->HashMask);
    }

    if (Spec->UseFastRange) {
        // mov ecx, HalfVertices -> B9 <imm32>
        RawDogEmitU8(Buf, 0xB9u);
        RawDogEmitU32(Buf, Spec->HalfVertices);
        // imul rdx, rcx -> 48 0F AF D1; shr rdx, 32 -> 48 C1 EA 20
        RawDogEmitU8(Buf, 0x48u);
        RawDogEmitU8(Buf, 0x0Fu);
        RawDogEmitU8(Buf, 0xAFu);
        RawDogEmitU8(Buf, 0xD1u);
        RawDogEmitU8(Buf, 0x48u);
        RawDogEmitU8(Buf, 0xC1u);
        RawDogEmitU8(Buf, 0xEAu);
        RawDogEmitU8(Buf, 0x20u);
        // imul rax, rcx -> 48 0F AF C1; shr rax, 32 -> 48 C1 E8 20
        RawDogEmitU8(Buf, 0x48u);
        RawDogEmitU8(Buf, 0x0Fu);
        RawDogEmitU8(Buf, 0xAFu);
        RawDogEmitU8(Buf, 0xC1u);
        RawDogEmitU8(Buf, 0x48u);
        RawDogEmitU8(Buf, 0xC1u);
        RawDogEmitU8(Buf, 0xE8u);
        RawDogEmitU8(Buf, 0x20u);
    }
}

// ---------------------------------------------------------------------------
// VEX (AVX / AVX2) and EVEX (AVX-512) Vector Helpers (vec0..vec6)
// ---------------------------------------------------------------------------

FORCEINLINE
VOID
X64EmitVex3(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG MapSelect,
    _In_ ULONG WBit,
    _In_ ULONG Vvvv,
    _In_ ULONG LBit,
    _In_ ULONG Pp,
    _In_ ULONG RegField,
    _In_ ULONG RmField
    )
{
    BYTE RInv = (BYTE)(~((RegField >> 3) & 1u) & 1u);
    BYTE XInv = 1u;
    BYTE BInv = (BYTE)(~((RmField >> 3) & 1u) & 1u);
    RawDogEmitU8(Buf, 0xC4u);
    RawDogEmitU8(Buf, (BYTE)((RInv << 7) | (XInv << 6) | (BInv << 5) | (MapSelect & 0x1Fu)));
    RawDogEmitU8(Buf, (BYTE)(((WBit & 1u) << 7) | (((~Vvvv) & 0xFu) << 3) |
                             ((LBit & 1u) << 2) | (Pp & 3u)));
}

FORCEINLINE
VOID
X64EmitEvex512(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG MapSelect,
    _In_ ULONG WBit,
    _In_ ULONG Vvvv,
    _In_ ULONG Pp,
    _In_ ULONG RegField,
    _In_ ULONG RmField
    )
{
    BYTE RInv = (BYTE)(~((RegField >> 3) & 1u) & 1u);
    BYTE XInv = 1u;
    BYTE BInv = (BYTE)(~((RmField >> 3) & 1u) & 1u);
    RawDogEmitU8(Buf, 0x62u);
    RawDogEmitU8(Buf, (BYTE)((RInv << 7) | (XInv << 6) | (BInv << 5) | 0x10u | (MapSelect & 3u)));
    RawDogEmitU8(Buf, (BYTE)(((WBit & 1u) << 7) | (((~Vvvv) & 0xFu) << 3) | 0x04u | (Pp & 3u)));
    RawDogEmitU8(Buf, 0x48u); // L'L = 10 (512-bit), V' = 1, k0 unmasked
}

static
VOID
X64EmitBroadcastImm32ToVec(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG VecReg,
    _In_ uint32_t Value,
    _In_ ULONG VectorWidth,
    _In_ BOOLEAN UseAvx2ForX4
    )
{
    X64EmitMovEaxImm32(Buf, Value);

    if (VectorWidth == 16) {
        // vpbroadcastd zmm_dst, eax (EVEX.512.66.0F38.W0 7C /r)
        X64EmitEvex512(Buf, 2u, 0u, 0u, 1u, VecReg, X64_RAX);
        RawDogEmitU8(Buf, 0x7Cu);
        RawDogEmitU8(Buf, (BYTE)(0xC0u | ((VecReg & 7u) << 3) | X64_RAX));
        return;
    }

    // vmovd xmm_dst, eax (VEX.128.66.0F.W0 6E /r)
    X64EmitVex3(Buf, 1u, 0u, 0u, 0u, 1u, VecReg, X64_RAX);
    RawDogEmitU8(Buf, 0x6Eu);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((VecReg & 7u) << 3) | X64_RAX));

    if (VectorWidth == 8 || UseAvx2ForX4) {
        // vpbroadcastd ymm/xmm_dst, xmm_dst (VEX.L.66.0F38.W0 58 /r)
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 2u, 0u, 0u, LBit, 1u, VecReg, VecReg);
        RawDogEmitU8(Buf, 0x58u);
        RawDogEmitU8(Buf, (BYTE)(0xC0u | ((VecReg & 7u) << 3) | (VecReg & 7u)));
    } else {
        // Pure AVX1 broadcast: vpshufd xmm_dst, xmm_dst, 0x00 (VEX.128.66.0F 70 /r ib)
        X64EmitVex3(Buf, 1u, 0u, 0u, 0u, 1u, VecReg, VecReg);
        RawDogEmitU8(Buf, 0x70u);
        RawDogEmitU8(Buf, (BYTE)(0xC0u | ((VecReg & 7u) << 3) | (VecReg & 7u)));
        RawDogEmitU8(Buf, 0x00u);
    }
}

static
VOID
X64EmitVecLoadKeysFromR8(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ uint32_t DispBytes,
    _In_ ULONG VectorWidth
    )
{
    if (VectorWidth == 16) {
        // vmovdqu32 zmm_dst, [r8 + disp]
        X64EmitEvex512(Buf, 1u, 0u, 0u, 2u, DstVec, X64_R8);
        RawDogEmitU8(Buf, 0x6Fu);
        if (DispBytes == 0) {
            RawDogEmitU8(Buf, (BYTE)(((DstVec & 7u) << 3) | (X64_R8 & 7u)));
        } else {
            RawDogEmitU8(Buf, (BYTE)(0x80u | ((DstVec & 7u) << 3) | (X64_R8 & 7u)));
            RawDogEmitU32(Buf, DispBytes);
        }
    } else {
        // vmovdqu ymm/xmm_dst, [r8 + disp]
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, 0u, LBit, 2u, DstVec, X64_R8);
        RawDogEmitU8(Buf, 0x6Fu);
        if (DispBytes == 0) {
            RawDogEmitU8(Buf, (BYTE)(((DstVec & 7u) << 3) | (X64_R8 & 7u)));
        } else if (DispBytes <= 127u) {
            RawDogEmitU8(Buf, (BYTE)(0x40u | ((DstVec & 7u) << 3) | (X64_R8 & 7u)));
            RawDogEmitU8(Buf, (BYTE)DispBytes);
        } else {
            RawDogEmitU8(Buf, (BYTE)(0x80u | ((DstVec & 7u) << 3) | (X64_R8 & 7u)));
            RawDogEmitU32(Buf, DispBytes);
        }
    }
}

static
VOID
X64EmitVecStoreToRspOffset(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG SrcVec,
    _In_ uint32_t DispBytes,
    _In_ ULONG VectorWidth
    )
{
    if (VectorWidth == 16) {
        X64EmitEvex512(Buf, 1u, 0u, 0u, 2u, SrcVec, X64_RSP);
        RawDogEmitU8(Buf, 0x7Fu);
        if (DispBytes == 0) {
            RawDogEmitU8(Buf, (BYTE)(0x04u | ((SrcVec & 7u) << 3)));
            RawDogEmitU8(Buf, 0x24u);
        } else {
            // Use disp32 (ModRM = 10_reg_100) to avoid EVEX disp8*64 scaling.
            RawDogEmitU8(Buf, (BYTE)(0x84u | ((SrcVec & 7u) << 3)));
            RawDogEmitU8(Buf, 0x24u);
            RawDogEmitU32(Buf, DispBytes);
        }
    } else {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, 0u, LBit, 2u, SrcVec, X64_RSP);
        RawDogEmitU8(Buf, 0x7Fu);
        if (DispBytes == 0) {
            RawDogEmitU8(Buf, (BYTE)(0x04u | ((SrcVec & 7u) << 3)));
            RawDogEmitU8(Buf, 0x24u);
        } else {
            RawDogEmitU8(Buf, (BYTE)(0x84u | ((SrcVec & 7u) << 3)));
            RawDogEmitU8(Buf, 0x24u);
            RawDogEmitU32(Buf, DispBytes);
        }
    }
}

static
VOID
X64EmitVecMul32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG Src1Vec,
    _In_ ULONG Src2Vec,
    _In_ ULONG VectorWidth
    )
{
    if (VectorWidth == 16) {
        X64EmitEvex512(Buf, 2u, 0u, Src1Vec, 1u, DstVec, Src2Vec);
    } else {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 2u, 0u, Src1Vec, LBit, 1u, DstVec, Src2Vec);
    }
    RawDogEmitU8(Buf, 0x40u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstVec & 7u) << 3) | (Src2Vec & 7u)));
}

static
VOID
X64EmitVecSrli32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG SrcVec,
    _In_ ULONG Shift,
    _In_ ULONG VectorWidth
    )
{
    Shift &= 31u;
    if (Shift == 0) {
        return;
    }
    if (VectorWidth == 16) {
        X64EmitEvex512(Buf, 1u, 0u, DstVec, 1u, 2u, SrcVec);
    } else {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, DstVec, LBit, 1u, 2u, SrcVec);
    }
    RawDogEmitU8(Buf, 0x72u);
    RawDogEmitU8(Buf, (BYTE)(0xD0u | (SrcVec & 7u))); // ModRM /2
    RawDogEmitU8(Buf, (BYTE)Shift);
}

static
VOID
X64EmitVecSlli32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG SrcVec,
    _In_ ULONG Shift,
    _In_ ULONG VectorWidth
    )
{
    Shift &= 31u;
    if (Shift == 0) {
        return;
    }
    {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, DstVec, LBit, 1u, 6u, SrcVec);
        RawDogEmitU8(Buf, 0x72u);
        RawDogEmitU8(Buf, (BYTE)(0xF0u | (SrcVec & 7u))); // ModRM /6
        RawDogEmitU8(Buf, (BYTE)Shift);
    }
}

static
VOID
X64EmitVecOr(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG Src1Vec,
    _In_ ULONG Src2Vec,
    _In_ ULONG VectorWidth
    )
{
    if (VectorWidth == 16) {
        X64EmitEvex512(Buf, 1u, 0u, Src1Vec, 1u, DstVec, Src2Vec);
    } else {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, Src1Vec, LBit, 1u, DstVec, Src2Vec);
    }
    RawDogEmitU8(Buf, 0xEBu);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstVec & 7u) << 3) | (Src2Vec & 7u)));
}

static
VOID
X64EmitVecXor(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG Src1Vec,
    _In_ ULONG Src2Vec,
    _In_ ULONG VectorWidth
    )
{
    if (VectorWidth == 16) {
        X64EmitEvex512(Buf, 1u, 0u, Src1Vec, 1u, DstVec, Src2Vec);
    } else {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, Src1Vec, LBit, 1u, DstVec, Src2Vec);
    }
    RawDogEmitU8(Buf, 0xEFu);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstVec & 7u) << 3) | (Src2Vec & 7u)));
}

static
VOID
X64EmitVecXorShiftRight32Imm8(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG VecReg,
    _In_ ULONG ScratchVec,
    _In_ ULONG Shift,
    _In_ ULONG VectorWidth
    )
{
    Shift &= 31u;
    if (Shift == 0) {
        X64EmitVecXor(Buf, VecReg, VecReg, VecReg, VectorWidth);
        return;
    }
    X64EmitVecSrli32(Buf, ScratchVec, VecReg, Shift, VectorWidth);
    X64EmitVecXor(Buf, VecReg, VecReg, ScratchVec, VectorWidth);
}

static
VOID
X64EmitVecMulUdq(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG Src1Vec,
    _In_ ULONG Src2Vec,
    _In_ ULONG VectorWidth
    )
{
    if (VectorWidth == 16) {
        X64EmitEvex512(Buf, 1u, 1u, Src1Vec, 1u, DstVec, Src2Vec);
    } else {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, Src1Vec, LBit, 1u, DstVec, Src2Vec);
    }
    RawDogEmitU8(Buf, 0xF4u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstVec & 7u) << 3) | (Src2Vec & 7u)));
}

static
VOID
X64EmitVecSrli64(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG SrcVec,
    _In_ ULONG Shift,
    _In_ ULONG VectorWidth
    )
{
    if (VectorWidth == 16) {
        X64EmitEvex512(Buf, 1u, 1u, DstVec, 1u, 2u, SrcVec);
    } else {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, DstVec, LBit, 1u, 2u, SrcVec);
    }
    RawDogEmitU8(Buf, 0x73u);
    RawDogEmitU8(Buf, (BYTE)(0xD0u | (SrcVec & 7u))); // ModRM /2
    RawDogEmitU8(Buf, (BYTE)Shift);
}

static
VOID
X64EmitVecSlli64(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG SrcVec,
    _In_ ULONG Shift,
    _In_ ULONG VectorWidth
    )
{
    if (VectorWidth == 16) {
        X64EmitEvex512(Buf, 1u, 1u, DstVec, 1u, 6u, SrcVec);
    } else {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, DstVec, LBit, 1u, 6u, SrcVec);
    }
    RawDogEmitU8(Buf, 0x73u);
    RawDogEmitU8(Buf, (BYTE)(0xF0u | (SrcVec & 7u))); // ModRM /6
    RawDogEmitU8(Buf, (BYTE)Shift);
}

//
// Computes VecReg = ((uint64_t)VecReg * (uint64_t)RangeVec) >> 32 across all
// 4, 8, or 16 lanes using ScratchVec (works on AVX1, AVX2, and AVX-512F).
//
static
VOID
X64EmitVecFastRange32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG VecReg,
    _In_ ULONG RangeVec,
    _In_ ULONG ScratchVec,
    _In_ ULONG VectorWidth
    )
{
    // ScratchVec = ((VecReg >>q 32) *udq RangeVec), isolate odd high dwords.
    X64EmitVecSrli64(Buf, ScratchVec, VecReg, 32u, VectorWidth);
    X64EmitVecMulUdq(Buf, ScratchVec, ScratchVec, RangeVec, VectorWidth);
    X64EmitVecSrli64(Buf, ScratchVec, ScratchVec, 32u, VectorWidth);
    X64EmitVecSlli64(Buf, ScratchVec, ScratchVec, 32u, VectorWidth);

    // VecReg = (VecReg *udq RangeVec) >>q 32 (even high dwords in even slots).
    X64EmitVecMulUdq(Buf, VecReg, VecReg, RangeVec, VectorWidth);
    X64EmitVecSrli64(Buf, VecReg, VecReg, 32u, VectorWidth);

    // Merge even + odd 32-bit lanes.
    X64EmitVecOr(Buf, VecReg, VecReg, ScratchVec, VectorWidth);
}

static
VOID
X64EmitVecAnd32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG Src1Vec,
    _In_ ULONG Src2Vec,
    _In_ ULONG VectorWidth
    )
{
    if (VectorWidth == 16) {
        X64EmitEvex512(Buf, 1u, 0u, Src1Vec, 1u, DstVec, Src2Vec);
    } else {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, Src1Vec, LBit, 1u, DstVec, Src2Vec);
    }
    RawDogEmitU8(Buf, 0xDBu);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstVec & 7u) << 3) | (Src2Vec & 7u)));
}

static
VOID
X64EmitVecRor32Imm8(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG VecReg,
    _In_ ULONG ScratchVec,
    _In_ ULONG Rot,
    _In_ ULONG VectorWidth
    )
{
    Rot &= 31u;
    if (Rot == 0) {
        return;
    }

    if (VectorWidth == 16) {
        // AVX-512 native immediate rotate right: vprord zmm, zmm, imm8 (EVEX.512.66.0F.W0 72 /0 ib)
        X64EmitEvex512(Buf, 1u, 0u, VecReg, 1u, 0u, VecReg);
        RawDogEmitU8(Buf, 0x72u);
        RawDogEmitU8(Buf, (BYTE)(0xC0u | (VecReg & 7u))); // ModRM /0
        RawDogEmitU8(Buf, (BYTE)Rot);
        return;
    }

    // AVX / AVX2 immediate shifts + OR using ScratchVec
    X64EmitVecSrli32(Buf, ScratchVec, VecReg, Rot, VectorWidth);
    X64EmitVecSlli32(Buf, VecReg, VecReg, 32u - Rot, VectorWidth);
    X64EmitVecOr(Buf, VecReg, ScratchVec, VecReg, VectorWidth);
}

static
VOID
X64EmitStoreEaxToR9Disp(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ uint32_t DispBytes
    )
{
    RawDogEmitU8(Buf, 0x41u);
    RawDogEmitU8(Buf, 0x89u);
    if (DispBytes == 0) {
        RawDogEmitU8(Buf, 0x01u); // mov [r9], eax
    } else if (DispBytes <= 127u) {
        RawDogEmitU8(Buf, 0x41u); // mov [r9 + disp8], eax
        RawDogEmitU8(Buf, (BYTE)DispBytes);
    } else {
        RawDogEmitU8(Buf, 0x81u); // mov [r9 + disp32], eax
        RawDogEmitU32(Buf, DispBytes);
    }
}

static
VOID
X64EmitLoadRspDispToReg32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstReg, // RAX (0) or RDX (2)
    _In_ uint32_t DispBytes
    )
{
    RawDogEmitU8(Buf, 0x8Bu);
    if (DispBytes == 0) {
        RawDogEmitU8(Buf, (BYTE)(0x04u | ((DstReg & 7u) << 3)));
        RawDogEmitU8(Buf, 0x24u);
    } else if (DispBytes <= 127u) {
        RawDogEmitU8(Buf, (BYTE)(0x44u | ((DstReg & 7u) << 3)));
        RawDogEmitU8(Buf, 0x24u);
        RawDogEmitU8(Buf, (BYTE)DispBytes);
    } else {
        RawDogEmitU8(Buf, (BYTE)(0x84u | ((DstReg & 7u) << 3)));
        RawDogEmitU8(Buf, 0x24u);
        RawDogEmitU32(Buf, DispBytes);
    }
}

//
// Emits one SIMD sub-chunk of SimdWidth (4, 8, or 16) at BaseDispBytes from R8/R9,
// assuming:
//   R8 = Keys, R9 = Outputs, R10 = AssignedBase
//   vec3 = Seed1, vec4 = Seed2, vec5 = HashMask or Seed4, vec6 = Seed5
//   [rsp + 0..63] and [rsp + 64..127] available for wide spill.
//
static
VOID
X64EmitVectorSubChunkBody(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG SimdWidth,
    _In_ uint32_t BaseDispBytes
    )
{
    ULONG Lane;

    X64EmitVecLoadKeysFromR8(Buf, 0u, BaseDispBytes, SimdWidth);

    if (Spec->HasPreXorShift) {
        if ((Spec->Rot1 & 31u) == 0u) {
            X64EmitVecXor(Buf, 1u, 1u, 1u, SimdWidth);
        } else {
            X64EmitVecSrli32(Buf, 1u, 0u, Spec->Rot1, SimdWidth);
            X64EmitVecXor(Buf, 1u, 0u, 1u, SimdWidth);
        }
        X64EmitVecMul32(Buf, 1u, 1u, 3u, SimdWidth);
        X64EmitVecSrli32(Buf, 1u, 1u, Spec->Shift1, SimdWidth);

        if ((Spec->Rot2 & 31u) == 0u) {
            X64EmitVecXor(Buf, 2u, 2u, 2u, SimdWidth);
        } else {
            X64EmitVecSrli32(Buf, 2u, 0u, Spec->Rot2, SimdWidth);
            X64EmitVecXor(Buf, 2u, 0u, 2u, SimdWidth);
        }
        X64EmitVecMul32(Buf, 2u, 2u, 4u, SimdWidth);
        X64EmitVecSrli32(Buf, 2u, 2u, Spec->Shift2, SimdWidth);
    } else {
        X64EmitVecMul32(Buf, 1u, 0u, 3u, SimdWidth);
        X64EmitVecMul32(Buf, 2u, 0u, 4u, SimdWidth);

        if (Spec->HasRot1) {
            X64EmitVecRor32Imm8(Buf, 1u, 0u, Spec->Rot1, SimdWidth);
        } else if (Spec->HasPostXorShift) {
            X64EmitVecXorShiftRight32Imm8(Buf, 1u, 0u, Spec->Rot1, SimdWidth);
        }
        if (Spec->HasSeed4) {
            X64EmitVecMul32(Buf, 1u, 1u, 5u, SimdWidth);
        }
        X64EmitVecSrli32(Buf, 1u, 1u, Spec->Shift1, SimdWidth);

        if (Spec->HasRot2) {
            X64EmitVecRor32Imm8(Buf, 2u, 0u, Spec->Rot2, SimdWidth);
        } else if (Spec->HasPostXorShift) {
            X64EmitVecXorShiftRight32Imm8(Buf, 2u, 0u, Spec->Rot2, SimdWidth);
        }
        if (Spec->HasSeed5) {
            X64EmitVecMul32(Buf, 2u, 2u, 6u, SimdWidth);
        }
        X64EmitVecSrli32(Buf, 2u, 2u, Spec->Shift2, SimdWidth);
    }

    if (Spec->HasHashMask) {
        X64EmitVecAnd32(Buf, 1u, 1u, 5u, SimdWidth);
        X64EmitVecAnd32(Buf, 2u, 2u, 5u, SimdWidth);
    }

    if (Spec->UseFastRange) {
        X64EmitVecFastRange32(Buf, 1u, 7u, 0u, SimdWidth);
        X64EmitVecFastRange32(Buf, 2u, 7u, 0u, SimdWidth);
    }

    X64EmitVecStoreToRspOffset(Buf, 1u, 0u, SimdWidth);
    X64EmitVecStoreToRspOffset(Buf, 2u, 64u, SimdWidth);

    for (Lane = 0; Lane < SimdWidth; Lane++) {
        X64EmitLoadRspDispToReg32(Buf, X64_RAX, Lane * 4u);
        X64EmitLoadRspDispToReg32(Buf, X64_RDX, 64u + Lane * 4u);
        X64EmitLookupAndCombineFromRaxRdx(Buf, Spec);
        X64EmitStoreEaxToR9Disp(Buf, BaseDispBytes + Lane * 4u);
    }
}

static
VOID
X64EmitVectorChunkBody(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG VectorWidth,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID Isa
    )
{
    if (VectorWidth == 16u && Isa != PerfectHashJitMaxIsaAvx512) {
        X64EmitVectorSubChunkBody(Buf, Spec, 8u, 0u);
        X64EmitVectorSubChunkBody(Buf, Spec, 8u, 32u);
    } else {
        X64EmitVectorSubChunkBody(Buf, Spec, VectorWidth, 0u);
    }
}

static
VOID
X64EmitVectorSeedBroadcasts(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG VectorWidth,
    _In_ BOOLEAN UseAvx2ForX4
    )
{
    X64EmitBroadcastImm32ToVec(Buf, 3u, Spec->Seed1, VectorWidth, UseAvx2ForX4);
    X64EmitBroadcastImm32ToVec(Buf, 4u, Spec->Seed2, VectorWidth, UseAvx2ForX4);
    if (Spec->HasHashMask) {
        X64EmitBroadcastImm32ToVec(Buf, 5u, Spec->HashMask, VectorWidth, UseAvx2ForX4);
    } else if (Spec->HasSeed4) {
        X64EmitBroadcastImm32ToVec(Buf, 5u, Spec->Seed4, VectorWidth, UseAvx2ForX4);
    }
    if (Spec->HasSeed5) {
        X64EmitBroadcastImm32ToVec(Buf, 6u, Spec->Seed5, VectorWidth, UseAvx2ForX4);
    }
    if (Spec->UseFastRange) {
        X64EmitBroadcastImm32ToVec(Buf, 7u, Spec->HalfVertices, VectorWidth, UseAvx2ForX4);
    }
}

_Use_decl_annotations_
HRESULT
RawDogEmitScalarIndex32(
    PCRAWDOG_EMIT_SPEC Spec,
    PBYTE *CodeOut
    )
{
    BYTE Storage[512];
    RAWDOG_EMIT_BUFFER Buf;
#ifdef PH_WINDOWS
    const ULONG KeyReg = X64_RCX;
#else
    const ULONG KeyReg = X64_RDI;
#endif

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    RawDogBufInit(&Buf, Storage, sizeof(Storage));

    X64EmitMovImm64(&Buf, X64_R10, Spec->AssignedBase);
    X64EmitScalarVerticesFromKeyReg(&Buf, Spec, KeyReg);
    X64EmitLookupAndCombineFromRaxRdx(&Buf, Spec);
    RawDogEmitU8(&Buf, 0xC3u); // ret

    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
}

_Use_decl_annotations_
HRESULT
RawDogEmitVectorFixedPtr(
    PCRAWDOG_EMIT_SPEC Spec,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    PBYTE *CodeOut
    )
{
    BYTE Storage[2048];
    RAWDOG_EMIT_BUFFER Buf;
    BOOLEAN UseAvx2ForX4;
#ifdef PH_WINDOWS
    BOOLEAN SaveXmm6;
    BOOLEAN SaveXmm7;
#endif

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    if (VectorWidth != 4 && VectorWidth != 8 && VectorWidth != 16) {
        return PH_E_NOT_IMPLEMENTED;
    }

    UseAvx2ForX4 = (Isa != PerfectHashJitMaxIsaAvx);
#ifdef PH_WINDOWS
    SaveXmm6 = (Spec->HasSeed5 != FALSE);
    SaveXmm7 = (Spec->UseFastRange != FALSE);
#endif
    RawDogBufInit(&Buf, Storage, sizeof(Storage));

#ifdef PH_WINDOWS
    X64EmitMovReg64(&Buf, X64_R8, X64_RCX);
    X64EmitMovReg64(&Buf, X64_R9, X64_RDX);
#else
    X64EmitMovReg64(&Buf, X64_R8, X64_RDI);
    X64EmitMovReg64(&Buf, X64_R9, X64_RSI);
#endif

    // sub rsp, 0xA8 -> 48 81 EC A8 00 00 00
    RawDogEmitU8(&Buf, 0x48u);
    RawDogEmitU8(&Buf, 0x81u);
    RawDogEmitU8(&Buf, 0xECu);
    RawDogEmitU32(&Buf, 0xA8u);

#ifdef PH_WINDOWS
    if (SaveXmm6) {
        X64EmitVecStoreToRspOffset(&Buf, 6u, 0x80u, 4u);
    }
    if (SaveXmm7) {
        X64EmitVecStoreToRspOffset(&Buf, 7u, 0x90u, 4u);
    }
#endif

    {
        const ULONG SimdWidth =
            (VectorWidth == 16u && Isa != PerfectHashJitMaxIsaAvx512)
                ? 8u
                : VectorWidth;
        X64EmitMovImm64(&Buf, X64_R10, Spec->AssignedBase);
        X64EmitVectorSeedBroadcasts(&Buf, Spec, SimdWidth, UseAvx2ForX4);
        X64EmitVectorChunkBody(&Buf, Spec, VectorWidth, Isa);
    }

#ifdef PH_WINDOWS
    if (SaveXmm6) {
        // vmovdqu xmm6, [rsp + 0x80]
        X64EmitVex3(&Buf, 1u, 0u, 0u, 0u, 2u, 6u, X64_RSP);
        RawDogEmitU8(&Buf, 0x6Fu);
        RawDogEmitU8(&Buf, 0xB4u);
        RawDogEmitU8(&Buf, 0x24u);
        RawDogEmitU32(&Buf, 0x80u);
    }
    if (SaveXmm7) {
        // vmovdqu xmm7, [rsp + 0x90]
        X64EmitVex3(&Buf, 1u, 0u, 0u, 0u, 2u, 7u, X64_RSP);
        RawDogEmitU8(&Buf, 0x6Fu);
        RawDogEmitU8(&Buf, 0xBCu);
        RawDogEmitU8(&Buf, 0x24u);
        RawDogEmitU32(&Buf, 0x90u);
    }
#endif

    if (VectorWidth >= 8) {
        // vzeroupper -> C5 F8 77
        RawDogEmitU8(&Buf, 0xC5u);
        RawDogEmitU8(&Buf, 0xF8u);
        RawDogEmitU8(&Buf, 0x77u);
    }

    // add rsp, 0xA8 -> 48 81 C4 A8 00 00 00
    RawDogEmitU8(&Buf, 0x48u);
    RawDogEmitU8(&Buf, 0x81u);
    RawDogEmitU8(&Buf, 0xC4u);
    RawDogEmitU32(&Buf, 0xA8u);
    RawDogEmitU8(&Buf, 0xC3u); // ret

    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
}

_Use_decl_annotations_
HRESULT
RawDogEmitIndex32Batch(
    PCRAWDOG_EMIT_SPEC Spec,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    PBYTE *CodeOut
    )
{
    BYTE Storage[4096];
    RAWDOG_EMIT_BUFFER Buf;
    SIZE_T EarlyZeroPatch;
    SIZE_T SkipVecPatch = 0;
    SIZE_T SkipTailPatch = 0;
    SIZE_T VecLoopTop;
    SIZE_T TailLoopTop;
    BOOLEAN HasVecLoop;
    BOOLEAN UseAvx2ForX4;
#ifdef PH_WINDOWS
    BOOLEAN SaveXmm6;
    BOOLEAN SaveXmm7;
#endif

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    if (VectorWidth != 1 && VectorWidth != 4 &&
        VectorWidth != 8 && VectorWidth != 16) {
        return PH_E_NOT_IMPLEMENTED;
    }

    HasVecLoop = (VectorWidth >= 4);
    UseAvx2ForX4 = (Isa != PerfectHashJitMaxIsaAvx);
#ifdef PH_WINDOWS
    SaveXmm6 = (HasVecLoop && Spec->HasSeed5 != FALSE);
    SaveXmm7 = (HasVecLoop && Spec->UseFastRange != FALSE);
#endif

    RawDogBufInit(&Buf, Storage, sizeof(Storage));

    // Normalize (Keys, Outputs, Count) -> (R8, R9, R11).
#ifdef PH_WINDOWS
    X64EmitMovReg64(&Buf, X64_R11, X64_R8);
    X64EmitMovReg64(&Buf, X64_R8, X64_RCX);
    X64EmitMovReg64(&Buf, X64_R9, X64_RDX);
#else
    X64EmitMovReg64(&Buf, X64_R8, X64_RDI);
    X64EmitMovReg64(&Buf, X64_R9, X64_RSI);
    X64EmitMovReg64(&Buf, X64_R11, X64_RDX);
#endif

    // test r11, r11 -> 4D 85 DB; jz .early_ret
    RawDogEmitU8(&Buf, 0x4Du);
    RawDogEmitU8(&Buf, 0x85u);
    RawDogEmitU8(&Buf, 0xDBu);
    EarlyZeroPatch = X64EmitJccRel32Placeholder(&Buf, 0x84u);

    X64EmitMovImm64(&Buf, X64_R10, Spec->AssignedBase);

    if (HasVecLoop) {
        // sub rsp, 0xA8 -> 48 81 EC A8 00 00 00
        RawDogEmitU8(&Buf, 0x48u);
        RawDogEmitU8(&Buf, 0x81u);
        RawDogEmitU8(&Buf, 0xECu);
        RawDogEmitU32(&Buf, 0xA8u);

        // cmp r11, VectorWidth -> 49 83 FB <imm8>; jb .tail_check
        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xFBu);
        RawDogEmitU8(&Buf, (BYTE)VectorWidth);
        SkipVecPatch = X64EmitJccRel32Placeholder(&Buf, 0x82u); // JB

#ifdef PH_WINDOWS
        if (SaveXmm6) {
            X64EmitVecStoreToRspOffset(&Buf, 6u, 0x80u, 4u);
        }
        if (SaveXmm7) {
            X64EmitVecStoreToRspOffset(&Buf, 7u, 0x90u, 4u);
        }
#endif

        {
            const ULONG SimdWidth =
                (VectorWidth == 16u && Isa != PerfectHashJitMaxIsaAvx512)
                    ? 8u
                    : VectorWidth;
            X64EmitVectorSeedBroadcasts(&Buf, Spec, SimdWidth, UseAvx2ForX4);
        }

        VecLoopTop = Buf.Length;
        X64EmitVectorChunkBody(&Buf, Spec, VectorWidth, Isa);

        // add r8, VectorWidth * 4 -> 49 83 C0 <imm8>
        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xC0u);
        RawDogEmitU8(&Buf, (BYTE)(VectorWidth * 4u));

        // add r9, VectorWidth * 4 -> 49 83 C1 <imm8>
        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xC1u);
        RawDogEmitU8(&Buf, (BYTE)(VectorWidth * 4u));

        // sub r11, VectorWidth -> 49 83 EB <imm8>
        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xEBu);
        RawDogEmitU8(&Buf, (BYTE)VectorWidth);

        // cmp r11, VectorWidth -> 49 83 FB <imm8>; jae VecLoopTop
        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xFBu);
        RawDogEmitU8(&Buf, (BYTE)VectorWidth);
        X64EmitJccRel32To(&Buf, 0x83u, VecLoopTop); // JAE

#ifdef PH_WINDOWS
        if (SaveXmm6) {
            X64EmitVex3(&Buf, 1u, 0u, 0u, 0u, 2u, 6u, X64_RSP);
            RawDogEmitU8(&Buf, 0x6Fu);
            RawDogEmitU8(&Buf, 0xB4u);
            RawDogEmitU8(&Buf, 0x24u);
            RawDogEmitU32(&Buf, 0x80u);
        }
        if (SaveXmm7) {
            X64EmitVex3(&Buf, 1u, 0u, 0u, 0u, 2u, 7u, X64_RSP);
            RawDogEmitU8(&Buf, 0x6Fu);
            RawDogEmitU8(&Buf, 0xBCu);
            RawDogEmitU8(&Buf, 0x24u);
            RawDogEmitU32(&Buf, 0x90u);
        }
#endif

        if (VectorWidth >= 8) {
            // vzeroupper -> C5 F8 77
            RawDogEmitU8(&Buf, 0xC5u);
            RawDogEmitU8(&Buf, 0xF8u);
            RawDogEmitU8(&Buf, 0x77u);
        }

        X64PatchRel32(&Buf, SkipVecPatch, Buf.Length);

        // test r11, r11 -> 4D 85 DB; jz .epilogue
        RawDogEmitU8(&Buf, 0x4Du);
        RawDogEmitU8(&Buf, 0x85u);
        RawDogEmitU8(&Buf, 0xDBu);
        SkipTailPatch = X64EmitJccRel32Placeholder(&Buf, 0x84u);
    }

    // Inline-immediate scalar tail loop for remaining (0..VectorWidth-1) keys.
    TailLoopTop = Buf.Length;
    // mov eax, dword [r8] -> 41 8B 00
    RawDogEmitU8(&Buf, 0x41u);
    RawDogEmitU8(&Buf, 0x8Bu);
    RawDogEmitU8(&Buf, 0x00u);

    X64EmitScalarVerticesFromKeyReg(&Buf, Spec, X64_RAX);
    X64EmitLookupAndCombineFromRaxRdx(&Buf, Spec);
    X64EmitStoreEaxToR9Disp(&Buf, 0u);

    // add r8, 4; add r9, 4; sub r11, 1; jnz TailLoopTop
    RawDogEmitU8(&Buf, 0x49u);
    RawDogEmitU8(&Buf, 0x83u);
    RawDogEmitU8(&Buf, 0xC0u);
    RawDogEmitU8(&Buf, 4u);

    RawDogEmitU8(&Buf, 0x49u);
    RawDogEmitU8(&Buf, 0x83u);
    RawDogEmitU8(&Buf, 0xC1u);
    RawDogEmitU8(&Buf, 4u);

    RawDogEmitU8(&Buf, 0x49u);
    RawDogEmitU8(&Buf, 0x83u);
    RawDogEmitU8(&Buf, 0xEBu);
    RawDogEmitU8(&Buf, 1u);

    X64EmitJccRel32To(&Buf, 0x85u, TailLoopTop); // JNZ

    if (HasVecLoop) {
        X64PatchRel32(&Buf, SkipTailPatch, Buf.Length);
        // add rsp, 0xA8 -> 48 81 C4 A8 00 00 00
        RawDogEmitU8(&Buf, 0x48u);
        RawDogEmitU8(&Buf, 0x81u);
        RawDogEmitU8(&Buf, 0xC4u);
        RawDogEmitU32(&Buf, 0xA8u);
    }

    X64PatchRel32(&Buf, EarlyZeroPatch, Buf.Length);
    RawDogEmitU8(&Buf, 0xC3u); // ret

    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
}

#elif defined(PH_RAWDOG_ARM64)

// ---------------------------------------------------------------------------
// ARM64 (A64 + AdvSIMD NEON) Machine-Code Emitter
// ---------------------------------------------------------------------------

FORCEINLINE
VOID
A64EmitMovImm32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Rd,
    _In_ uint32_t Value
    )
{
    RawDogEmitU32(Buf, 0x52800000u | ((Value & 0xFFFFu) << 5) | (Rd & 31u));
    if ((Value >> 16) != 0) {
        RawDogEmitU32(Buf, 0x72A00000u | (((Value >> 16) & 0xFFFFu) << 5) | (Rd & 31u));
    }
}

FORCEINLINE
VOID
A64EmitMovImm64(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Rd,
    _In_ uint64_t Value
    )
{
    ULONG Halfword;
    uint32_t Part;

    RawDogEmitU32(Buf, 0xD2800000u | ((uint32_t)(Value & 0xFFFFu) << 5) | (Rd & 31u));
    for (Halfword = 1; Halfword < 4; Halfword++) {
        Part = (uint32_t)((Value >> (Halfword * 16u)) & 0xFFFFu);
        if (Part != 0) {
            RawDogEmitU32(Buf, 0xF2800000u | (Halfword << 21) | (Part << 5) | (Rd & 31u));
        }
    }
}

FORCEINLINE
VOID
A64EmitMul32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Rd,
    _In_ ULONG Rn,
    _In_ ULONG Rm
    )
{
    RawDogEmitU32(Buf, 0x1B007C00u | ((Rm & 31u) << 16) | ((Rn & 31u) << 5) | (Rd & 31u));
}

FORCEINLINE
VOID
A64EmitRorImm32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Rd,
    _In_ ULONG Rn,
    _In_ ULONG Rot
    )
{
    Rot &= 31u;
    if (Rot == 0) {
        return;
    }
    RawDogEmitU32(Buf, 0x13800000u | ((Rn & 31u) << 16) | (Rot << 10) |
                       ((Rn & 31u) << 5) | (Rd & 31u));
}

FORCEINLINE
VOID
A64EmitLsrImm32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Rd,
    _In_ ULONG Rn,
    _In_ ULONG Shift
    )
{
    Shift &= 31u;
    if (Shift == 0) {
        return;
    }
    RawDogEmitU32(Buf, 0x53007C00u | (Shift << 16) | ((Rn & 31u) << 5) | (Rd & 31u));
}

FORCEINLINE
VOID
A64EmitEorLsrImm32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Rd,
    _In_ ULONG Rn,
    _In_ ULONG Shift
    )
{
    Shift &= 31u;
    RawDogEmitU32(Buf,
                  0x4A400000u |
                  ((Rn & 31u) << 16) |
                  (Shift << 10) |
                  ((Rn & 31u) << 5) |
                  (Rd & 31u));
}

FORCEINLINE
VOID
A64EmitAnd32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Rd,
    _In_ ULONG Rn,
    _In_ ULONG Rm
    )
{
    RawDogEmitU32(Buf, 0x0A000000u | ((Rm & 31u) << 16) | ((Rn & 31u) << 5) | (Rd & 31u));
}

FORCEINLINE
VOID
A64EmitAdd32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Rd,
    _In_ ULONG Rn,
    _In_ ULONG Rm
    )
{
    RawDogEmitU32(Buf, 0x0B000000u | ((Rm & 31u) << 16) | ((Rn & 31u) << 5) | (Rd & 31u));
}

//
// Loads constant seeds/masks into volatile GPRs:
//   x9  = AssignedBase
//   x10 = Assigned2Base (equals AssignedBase when !UseBipartite)
//   w11 = Seed1
//   w12 = Seed2
//   w13 = Seed4
//   w14 = Seed5
//   w15 = HashMask
//   w16 = IndexMask
//
static
VOID
A64EmitLoadConstants(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec
    )
{
    A64EmitMovImm64(Buf, 9u, Spec->AssignedBase);
    if (Spec->UseBipartite && Spec->Assigned2Base != Spec->AssignedBase) {
        A64EmitMovImm64(Buf, 10u, Spec->Assigned2Base);
    }
    A64EmitMovImm32(Buf, 11u, Spec->Seed1);
    A64EmitMovImm32(Buf, 12u, Spec->Seed2);
    if (Spec->HasSeed4) {
        A64EmitMovImm32(Buf, 13u, Spec->Seed4);
    }
    if (Spec->HasSeed5) {
        A64EmitMovImm32(Buf, 14u, Spec->Seed5);
    }
    if (Spec->UseFastRange) {
        A64EmitMovImm32(Buf, 15u, Spec->HalfVertices);
    } else if (Spec->HasHashMask) {
        A64EmitMovImm32(Buf, 15u, Spec->HashMask);
    }
    if (!Spec->OmitIndexMask) {
        A64EmitMovImm32(Buf, 16u, Spec->IndexMask);
    }
}

//
// Given Vertex1 in w3 and Vertex2 in w4, loads Assigned[w3] + Assigned2[w4]
// and masks into w3.
//
static
VOID
A64EmitLookupAndCombineW3W4(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec
    )
{
    const ULONG Base2Reg =
        (Spec->UseBipartite && Spec->Assigned2Base != Spec->AssignedBase) ? 10u : 9u;

    if (!Spec->UseAssigned16) {
        // ldr w3, [x9, w3, uxtw #2]; ldr w4, [xBase2, w4, uxtw #2]
        RawDogEmitU32(Buf, 0xB8605800u | (3u << 16) | (9u << 5) | 3u);
        RawDogEmitU32(Buf, 0xB8605800u | (4u << 16) | (Base2Reg << 5) | 4u);
    } else {
        // ldrh w3, [x9, w3, uxtw #1]; ldrh w4, [xBase2, w4, uxtw #1]
        RawDogEmitU32(Buf, 0x78605800u | (3u << 16) | (9u << 5) | 3u);
        RawDogEmitU32(Buf, 0x78605800u | (4u << 16) | (Base2Reg << 5) | 4u);
    }

    A64EmitAdd32(Buf, 3u, 3u, 4u);

    if (!Spec->OmitIndexMask) {
        A64EmitAnd32(Buf, 3u, 3u, 16u);
    } else if (Spec->UseAssigned16) {
        // and w3, w3, #0xffff -> ubfm w3, w3, #0, #15 (uxth w3, w3 = 0x53003C63)
        RawDogEmitU32(Buf, 0x53003C63u);
    }
}

static
VOID
A64EmitScalarFromKeyRegToW3(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG KeyReg
    )
{
    if (Spec->HasPreXorShift) {
        A64EmitEorLsrImm32(Buf, 4u, KeyReg, Spec->Rot2);
        A64EmitMul32(Buf, 4u, 4u, 12u);
    } else {
        A64EmitMul32(Buf, 4u, KeyReg, 12u);
        if (Spec->HasRot2) {
            A64EmitRorImm32(Buf, 4u, 4u, Spec->Rot2);
        } else if (Spec->HasPostXorShift) {
            A64EmitEorLsrImm32(Buf, 4u, 4u, Spec->Rot2);
        }
        if (Spec->HasSeed5) {
            A64EmitMul32(Buf, 4u, 4u, 14u);
        }
    }
    A64EmitLsrImm32(Buf, 4u, 4u, Spec->Shift2);
    if (Spec->HasHashMask) {
        A64EmitAnd32(Buf, 4u, 4u, 15u);
    }

    if (Spec->HasPreXorShift) {
        A64EmitEorLsrImm32(Buf, 3u, KeyReg, Spec->Rot1);
        A64EmitMul32(Buf, 3u, 3u, 11u);
    } else {
        A64EmitMul32(Buf, 3u, KeyReg, 11u);
        if (Spec->HasRot1) {
            A64EmitRorImm32(Buf, 3u, 3u, Spec->Rot1);
        } else if (Spec->HasPostXorShift) {
            A64EmitEorLsrImm32(Buf, 3u, 3u, Spec->Rot1);
        }
        if (Spec->HasSeed4) {
            A64EmitMul32(Buf, 3u, 3u, 13u);
        }
    }
    A64EmitLsrImm32(Buf, 3u, 3u, Spec->Shift1);
    if (Spec->HasHashMask) {
        A64EmitAnd32(Buf, 3u, 3u, 15u);
    }

    if (Spec->UseFastRange) {
        // umull x4, w4, w15; lsr x4, x4, #32
        RawDogEmitU32(Buf, 0x9BA07C00u | (15u << 16) | (4u << 5) | 4u);
        RawDogEmitU32(Buf, 0xD360FC00u | (4u << 5) | 4u);
        // umull x3, w3, w15; lsr x3, x3, #32
        RawDogEmitU32(Buf, 0x9BA07C00u | (15u << 16) | (3u << 5) | 3u);
        RawDogEmitU32(Buf, 0xD360FC00u | (3u << 5) | 3u);
    }

    A64EmitLookupAndCombineW3W4(Buf, Spec);
}

// NEON 4S helpers (v0..v7 are volatile on all ARM64 ABIs)
FORCEINLINE
VOID
A64NeonDup4SFromW(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Vd,
    _In_ ULONG Rn
    )
{
    RawDogEmitU32(Buf, 0x4E040C00u | ((Rn & 31u) << 5) | (Vd & 31u));
}

FORCEINLINE
VOID
A64NeonMul4S(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    RawDogEmitU32(Buf, 0x4EA09C00u | ((Vm & 31u) << 16) | ((Vn & 31u) << 5) | (Vd & 31u));
}

FORCEINLINE
VOID
A64NeonUshr4S(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Shift
    )
{
    Shift &= 31u;
    if (Shift == 0) {
        return;
    }
    RawDogEmitU32(Buf, 0x6F000400u | (((64u - Shift) & 0x3Fu) << 16) |
                       ((Vn & 31u) << 5) | (Vd & 31u));
}

FORCEINLINE
VOID
A64NeonShl4S(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Shift
    )
{
    Shift &= 31u;
    if (Shift == 0) {
        return;
    }
    RawDogEmitU32(Buf, 0x4F005400u | (((32u + Shift) & 0x3Fu) << 16) |
                       ((Vn & 31u) << 5) | (Vd & 31u));
}

FORCEINLINE
VOID
A64NeonOrr16B(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    RawDogEmitU32(Buf, 0x4EA01C00u | ((Vm & 31u) << 16) | ((Vn & 31u) << 5) | (Vd & 31u));
}

FORCEINLINE
VOID
A64NeonAnd16B(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    RawDogEmitU32(Buf, 0x4E201C00u | ((Vm & 31u) << 16) | ((Vn & 31u) << 5) | (Vd & 31u));
}

FORCEINLINE
VOID
A64NeonEor16B(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Vd,
    _In_ ULONG Vn,
    _In_ ULONG Vm
    )
{
    RawDogEmitU32(Buf, 0x6E201C00u | ((Vm & 31u) << 16) | ((Vn & 31u) << 5) | (Vd & 31u));
}

FORCEINLINE
VOID
A64NeonRor4S(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG VReg,
    _In_ ULONG VScratch,
    _In_ ULONG Rot
    )
{
    Rot &= 31u;
    if (Rot == 0) {
        return;
    }
    A64NeonUshr4S(Buf, VScratch, VReg, Rot);
    A64NeonShl4S(Buf, VReg, VReg, 32u - Rot);
    A64NeonOrr16B(Buf, VReg, VScratch, VReg);
}

static
VOID
A64EmitNeonBroadcasts(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec
    )
{
    A64NeonDup4SFromW(Buf, 3u, 11u); // Seed1
    A64NeonDup4SFromW(Buf, 4u, 12u); // Seed2
    if (Spec->HasHashMask) {
        A64NeonDup4SFromW(Buf, 5u, 15u); // HashMask
    } else if (Spec->HasSeed4) {
        A64NeonDup4SFromW(Buf, 5u, 13u); // Seed4
    }
    if (Spec->HasSeed5) {
        A64NeonDup4SFromW(Buf, 6u, 14u); // Seed5
    }
    if (Spec->UseFastRange) {
        A64NeonDup4SFromW(Buf, 7u, 15u); // HalfVertices
    }
}

FORCEINLINE
VOID
A64NeonFastRange4S(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG VReg,
    _In_ ULONG VRange
    )
{
    // umull v0.2d, VReg.2s, VRange.2s
    RawDogEmitU32(Buf, 0x2EA0C000u | ((VRange & 31u) << 16) | ((VReg & 31u) << 5) | 0u);
    // umull2 v16.2d, VReg.4s, VRange.4s
    RawDogEmitU32(Buf, 0x6EA0C000u | ((VRange & 31u) << 16) | ((VReg & 31u) << 5) | 16u);
    // uzp2 VReg.4s, v0.4s, v16.4s
    RawDogEmitU32(Buf, 0x4E805800u | (16u << 16) | (0u << 5) | (VReg & 31u));
}

//
// Emits one 4-lane NEON block at byte offset BlockIdx * 16 from x0 (Keys)
// and stores 4 uint32 outputs to x1 (Outputs) + BlockIdx * 16.
//
static
VOID
A64EmitNeonBlock4(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG BlockIdx
    )
{
    ULONG Lane;
    // ldr q0, [x0, #(BlockIdx * 16)]
    RawDogEmitU32(Buf, 0x3DC00000u | ((BlockIdx & 0xFFFu) << 10) | (0u << 5) | 0u);

    if (Spec->HasPreXorShift) {
        if ((Spec->Rot1 & 31u) == 0u) {
            A64NeonEor16B(Buf, 1u, 1u, 1u);
        } else {
            A64NeonUshr4S(Buf, 1u, 0u, Spec->Rot1);
            A64NeonEor16B(Buf, 1u, 0u, 1u);
        }
        A64NeonMul4S(Buf, 1u, 1u, 3u);
        A64NeonUshr4S(Buf, 1u, 1u, Spec->Shift1);

        if ((Spec->Rot2 & 31u) == 0u) {
            A64NeonEor16B(Buf, 2u, 2u, 2u);
        } else {
            A64NeonUshr4S(Buf, 2u, 0u, Spec->Rot2);
            A64NeonEor16B(Buf, 2u, 0u, 2u);
        }
        A64NeonMul4S(Buf, 2u, 2u, 4u);
        A64NeonUshr4S(Buf, 2u, 2u, Spec->Shift2);
    } else {
        A64NeonMul4S(Buf, 1u, 0u, 3u);
        A64NeonMul4S(Buf, 2u, 0u, 4u);

        if (Spec->HasRot1) {
            A64NeonRor4S(Buf, 1u, 0u, Spec->Rot1);
        } else if (Spec->HasPostXorShift) {
            if ((Spec->Rot1 & 31u) == 0u) {
                A64NeonEor16B(Buf, 1u, 1u, 1u);
            } else {
                A64NeonUshr4S(Buf, 0u, 1u, Spec->Rot1);
                A64NeonEor16B(Buf, 1u, 1u, 0u);
            }
        }
        if (Spec->HasSeed4) {
            A64NeonMul4S(Buf, 1u, 1u, 5u);
        }
        A64NeonUshr4S(Buf, 1u, 1u, Spec->Shift1);

        if (Spec->HasRot2) {
            A64NeonRor4S(Buf, 2u, 0u, Spec->Rot2);
        } else if (Spec->HasPostXorShift) {
            if ((Spec->Rot2 & 31u) == 0u) {
                A64NeonEor16B(Buf, 2u, 2u, 2u);
            } else {
                A64NeonUshr4S(Buf, 0u, 2u, Spec->Rot2);
                A64NeonEor16B(Buf, 2u, 2u, 0u);
            }
        }
        if (Spec->HasSeed5) {
            A64NeonMul4S(Buf, 2u, 2u, 6u);
        }
        A64NeonUshr4S(Buf, 2u, 2u, Spec->Shift2);
    }

    if (Spec->HasHashMask) {
        A64NeonAnd16B(Buf, 1u, 1u, 5u);
        A64NeonAnd16B(Buf, 2u, 2u, 5u);
    }

    if (Spec->UseFastRange) {
        A64NeonFastRange4S(Buf, 1u, 7u);
        A64NeonFastRange4S(Buf, 2u, 7u);
    }

    for (Lane = 0; Lane < 4; Lane++) {
        ULONG WordIdx = BlockIdx * 4u + Lane;
        // umov w3, v1.s[Lane]; umov w4, v2.s[Lane]
        RawDogEmitU32(Buf, 0x0E003C00u | (((Lane << 3) | 4u) << 16) | (1u << 5) | 3u);
        RawDogEmitU32(Buf, 0x0E003C00u | (((Lane << 3) | 4u) << 16) | (2u << 5) | 4u);
        A64EmitLookupAndCombineW3W4(Buf, Spec);
        // str w3, [x1, #(WordIdx * 4)]
        RawDogEmitU32(Buf, 0xB9000000u | ((WordIdx & 0xFFFu) << 10) | (1u << 5) | 3u);
    }
}

FORCEINLINE
VOID
A64PatchImm19(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ SIZE_T BranchOffset,
    _In_ SIZE_T TargetOffset
    )
{
    uint32_t Insn;
    int32_t Imm19;
    if (Buf->Overflow || BranchOffset + 4 > Buf->Length) {
        Buf->Overflow = TRUE;
        return;
    }
    memcpy(&Insn, Buf->Data + BranchOffset, sizeof(Insn));
    Imm19 = (int32_t)(((int64_t)TargetOffset - (int64_t)BranchOffset) >> 2);
    Insn |= (((uint32_t)Imm19 & 0x7FFFFu) << 5);
    memcpy(Buf->Data + BranchOffset, &Insn, sizeof(Insn));
}

_Use_decl_annotations_
HRESULT
RawDogEmitScalarIndex32(
    PCRAWDOG_EMIT_SPEC Spec,
    PBYTE *CodeOut
    )
{
    BYTE Storage[512];
    RAWDOG_EMIT_BUFFER Buf;

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    RawDogBufInit(&Buf, Storage, sizeof(Storage));
    A64EmitLoadConstants(&Buf, Spec);
    A64EmitScalarFromKeyRegToW3(&Buf, Spec, 0u);
    // mov w0, w3 (orr w0, wzr, w3 = 0x2A0303E0)
    RawDogEmitU32(&Buf, 0x2A0303E0u);
    RawDogEmitU32(&Buf, 0xD65F03C0u); // ret

    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
}

_Use_decl_annotations_
HRESULT
RawDogEmitVectorFixedPtr(
    PCRAWDOG_EMIT_SPEC Spec,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    PBYTE *CodeOut
    )
{
    BYTE Storage[2048];
    RAWDOG_EMIT_BUFFER Buf;
    ULONG Blocks;
    ULONG BlockIdx;
    ULONG Lane;

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    if (VectorWidth != 4 && VectorWidth != 8 && VectorWidth != 16) {
        return PH_E_NOT_IMPLEMENTED;
    }

    RawDogBufInit(&Buf, Storage, sizeof(Storage));
    A64EmitLoadConstants(&Buf, Spec);

    if (Isa == PerfectHashJitMaxIsaAuto) {
        for (Lane = 0; Lane < VectorWidth; Lane++) {
            // ldr w5, [x0, #(Lane * 4)]
            RawDogEmitU32(&Buf,
                          0xB9400000u | ((Lane & 0xFFFu) << 10) | (0u << 5) | 5u);
            A64EmitScalarFromKeyRegToW3(&Buf, Spec, 5u);
            // str w3, [x1, #(Lane * 4)]
            RawDogEmitU32(&Buf,
                          0xB9000000u | ((Lane & 0xFFFu) << 10) | (1u << 5) | 3u);
        }
        RawDogEmitU32(&Buf, 0xD65F03C0u); // ret
        return RawDogFinalizeExecutableCode(&Buf, CodeOut);
    }

    Blocks = VectorWidth >> 2;
    A64EmitNeonBroadcasts(&Buf, Spec);
    for (BlockIdx = 0; BlockIdx < Blocks; BlockIdx++) {
        A64EmitNeonBlock4(&Buf, Spec, BlockIdx);
    }
    RawDogEmitU32(&Buf, 0xD65F03C0u); // ret

    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
}

_Use_decl_annotations_
HRESULT
RawDogEmitIndex32Batch(
    PCRAWDOG_EMIT_SPEC Spec,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    PBYTE *CodeOut
    )
{
    BYTE Storage[4096];
    RAWDOG_EMIT_BUFFER Buf;
    SIZE_T CbzPatch;
    SIZE_T SkipVecPatch = 0;
    SIZE_T SkipTailPatch = 0;
    SIZE_T VecLoopTop;
    SIZE_T TailLoopTop;
    BOOLEAN HasVecLoop;
    ULONG Blocks;
    ULONG BlockIdx;

    UNREFERENCED_PARAMETER(Isa);

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    if (VectorWidth != 1 && VectorWidth != 4 &&
        VectorWidth != 8 && VectorWidth != 16) {
        return PH_E_NOT_IMPLEMENTED;
    }

    HasVecLoop = (VectorWidth >= 4);
    Blocks = VectorWidth >> 2;
    RawDogBufInit(&Buf, Storage, sizeof(Storage));

    // cbz x2, .done
    CbzPatch = Buf.Length;
    RawDogEmitU32(&Buf, 0xB4000002u);

    A64EmitLoadConstants(&Buf, Spec);

    if (HasVecLoop) {
        // cmp x2, #VectorWidth; b.lo .tail_check
        RawDogEmitU32(&Buf, 0xF100005Fu | ((VectorWidth & 0xFFFu) << 10));
        SkipVecPatch = Buf.Length;
        RawDogEmitU32(&Buf, 0x54000003u);

        A64EmitNeonBroadcasts(&Buf, Spec);

        VecLoopTop = Buf.Length;
        for (BlockIdx = 0; BlockIdx < Blocks; BlockIdx++) {
            A64EmitNeonBlock4(&Buf, Spec, BlockIdx);
        }

        // add x0, x0, #(VectorWidth*4); add x1, x1, #(VectorWidth*4); sub x2, x2, #VectorWidth
        RawDogEmitU32(&Buf, 0x91000000u | (((VectorWidth * 4u) & 0xFFFu) << 10));
        RawDogEmitU32(&Buf, 0x91000021u | (((VectorWidth * 4u) & 0xFFFu) << 10));
        RawDogEmitU32(&Buf, 0xD1000042u | ((VectorWidth & 0xFFFu) << 10));

        // cmp x2, #VectorWidth; b.hs VecLoopTop
        RawDogEmitU32(&Buf, 0xF100005Fu | ((VectorWidth & 0xFFFu) << 10));
        {
            SIZE_T BackBranch = Buf.Length;
            RawDogEmitU32(&Buf, 0x54000002u);
            A64PatchImm19(&Buf, BackBranch, VecLoopTop);
        }

        A64PatchImm19(&Buf, SkipVecPatch, Buf.Length);
        SkipTailPatch = Buf.Length;
        RawDogEmitU32(&Buf, 0xB4000002u); // cbz x2, .done
    }

    TailLoopTop = Buf.Length;
    // ldr w5, [x0]
    RawDogEmitU32(&Buf, 0xB9400005u);
    A64EmitScalarFromKeyRegToW3(&Buf, Spec, 5u);
    // str w3, [x1]
    RawDogEmitU32(&Buf, 0xB9000023u);
    // add x0, x0, #4; add x1, x1, #4; subs x2, x2, #1; b.ne TailLoopTop
    RawDogEmitU32(&Buf, 0x91001000u);
    RawDogEmitU32(&Buf, 0x91001021u);
    RawDogEmitU32(&Buf, 0xF1000442u);
    {
        SIZE_T TailBackBranch = Buf.Length;
        RawDogEmitU32(&Buf, 0x54000001u);
        A64PatchImm19(&Buf, TailBackBranch, TailLoopTop);
    }

    if (HasVecLoop) {
        A64PatchImm19(&Buf, SkipTailPatch, Buf.Length);
    }
    A64PatchImm19(&Buf, CbzPatch, Buf.Length);
    RawDogEmitU32(&Buf, 0xD65F03C0u); // ret

    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
}

#endif // PH_RAWDOG_X64 / PH_RAWDOG_ARM64

#else

typedef int PhRawDogEmitTranslationUnitNonEmpty;

#endif // PH_HAS_RAWDOG_JIT

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

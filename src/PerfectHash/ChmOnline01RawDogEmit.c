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
#if !defined(PH_WINDOWS)
#include <errno.h>
#include <sys/mman.h>
#endif

#include "ChmOnline01RawDogEmit.h"
#include "PilotMphf.h"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include "PerfectHashOnlineJitPrivate.h"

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
RawDogFinalizeExecutableCodeEx(
    _In_ const RAWDOG_EMIT_BUFFER *Buf,
    _In_ BOOLEAN ReportErrors,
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
        if (ReportErrors) {
            SYS_ERROR(VirtualAlloc);
        }
        return E_OUTOFMEMORY;
    }

    memcpy(Code, Buf->Data, Buf->Length);

    Success = VirtualProtect(Code,
                             AllocSize,
                             PAGE_EXECUTE_READ,
                             &OldProtect);
    if (!Success) {
        DWORD Error = GetLastError();

        if (ReportErrors) {
            SYS_ERROR(VirtualProtect);
        }
        VirtualFree(Code, 0, MEM_RELEASE);
        SetLastError(Error);
        return PH_E_SYSTEM_CALL_FAILED;
    }

#ifdef PH_WINDOWS
    if (!FlushInstructionCache(GetCurrentProcess(), Code, Buf->Length)) {
        DWORD Error = GetLastError();

        if (ReportErrors) {
            SYS_ERROR(FlushInstructionCache);
        }
        VirtualFree(Code, 0, MEM_RELEASE);
        SetLastError(Error);
        return PH_E_SYSTEM_CALL_FAILED;
    }
#elif defined(__GNUC__) || defined(__clang__)
    __builtin___clear_cache((char *)Code, (char *)Code + Buf->Length);
#endif

    *CodeOut = Code;
    return S_OK;
}

static
HRESULT
RawDogFinalizeExecutableCode(
    _In_ const RAWDOG_EMIT_BUFFER *Buf,
    _Out_ PBYTE *CodeOut
    )
{
    return RawDogFinalizeExecutableCodeEx(Buf, TRUE, CodeOut);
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

//
// Pilot owns the mapping length. On POSIX map the code directly so that a
// first compile need not query CPU topology or initialize the compatibility
// layer's process-wide address-to-length index. Both mmap and munmap round
// the same byte count to the system page size. Publish only after the
// writable mapping has become read-only and executable.
//

static
HRESULT
RawDogFinalizePilotCode(
    _In_ const RAWDOG_EMIT_BUFFER *Buffer,
    _In_ BOOLEAN HasPrefetch,
    _Out_ PRAWDOG_PILOT_CODE Out
    )
{
#if defined(PH_WINDOWS)
    HRESULT Result;

    Result = RawDogFinalizeExecutableCodeEx(Buffer, FALSE, &Out->Address);
    if (FAILED(Result)) {
        return Result;
    }
#else
    PBYTE Code;
    SIZE_T Size;

    Size = Buffer->Length;
    if (Buffer->Overflow || !Size) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    Code = (PBYTE)mmap(NULL,
                       Size,
                       PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS,
                       -1,
                       0);
    if (Code == MAP_FAILED) {
        return E_OUTOFMEMORY;
    }
    if (!Code) {
        munmap(Code, Size);
        errno = ENOMEM;
        return E_OUTOFMEMORY;
    }

    memcpy(Code, Buffer->Data, Size);
    if (mprotect(Code, Size, PROT_READ | PROT_EXEC) != 0) {
        int Error = errno;

        munmap(Code, Size);
        errno = Error;
        return PH_E_SYSTEM_CALL_FAILED;
    }
    __builtin___clear_cache((char *)Code, (char *)Code + Size);
    Out->Address = Code;
#endif
    Out->Size = Buffer->Length;
    Out->HasPrefetch = HasPrefetch;
    return S_OK;
}

//
// The full and online shared libraries can coexist in one process.
// Keep the original five-argument symbol callable when the ELF loader
// binds an older library's call to this copy of the emitter.
//

_Use_decl_annotations_
HRESULT
RawDogEmitPilotBatch(
    const PH_PILOT_MPHF_TABLE *Table,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    BOOLEAN Prefetch,
    PRAWDOG_PILOT_CODE Code
    )
{
    return RawDogEmitPilotBatchEx(Table,
                                  VectorWidth,
                                  Isa,
                                  Prefetch,
                                  FALSE,
                                  Code);
}

_Use_decl_annotations_
VOID
RawDogFreePilotCode(
    PVOID Code,
    SIZE_T Size
    )
{
#if defined(PH_WINDOWS)
    UNREFERENCED_PARAMETER(Size);
    VirtualFree(Code, 0, MEM_RELEASE);
#else
    munmap(Code, Size);
#endif
}

//
// Keep the read-only coefficients outside JIT mappings. Data reads from
// executable pages can be particularly expensive on Arm. The 256 pilot
// bytes map to the same odd factors as PhPilotCoeff64() in PilotMphf.c.
//

#define RAWDOG_PILOT_PRODUCT(Index) (((Index) + 1ULL) * 0x9E3779B97F4A7C15ULL)
#define RAWDOG_PILOT_COEFF(Index)                                   \
    (((RAWDOG_PILOT_PRODUCT(Index) ^                                \
       (RAWDOG_PILOT_PRODUCT(Index) >> 30)) *                       \
      0xBF58476D1CE4E5B9ULL) | 1ULL)

#define RAWDOG_PILOT_QUARTET(Index)                                 \
    RAWDOG_PILOT_COEFF(Index), RAWDOG_PILOT_COEFF((Index) + 1),     \
    RAWDOG_PILOT_COEFF((Index) + 2), RAWDOG_PILOT_COEFF((Index) + 3)

#define RAWDOG_PILOT_ROW(Index)                                     \
    RAWDOG_PILOT_QUARTET(Index), RAWDOG_PILOT_QUARTET((Index) + 4), \
    RAWDOG_PILOT_QUARTET((Index) + 8), RAWDOG_PILOT_QUARTET((Index) + 12)

static const ULONGLONG RawDogPilotLut[] = {
    RAWDOG_PILOT_ROW(0),   RAWDOG_PILOT_ROW(16),
    RAWDOG_PILOT_ROW(32),  RAWDOG_PILOT_ROW(48),
    RAWDOG_PILOT_ROW(64),  RAWDOG_PILOT_ROW(80),
    RAWDOG_PILOT_ROW(96),  RAWDOG_PILOT_ROW(112),
    RAWDOG_PILOT_ROW(128), RAWDOG_PILOT_ROW(144),
    RAWDOG_PILOT_ROW(160), RAWDOG_PILOT_ROW(176),
    RAWDOG_PILOT_ROW(192), RAWDOG_PILOT_ROW(208),
    RAWDOG_PILOT_ROW(224), RAWDOG_PILOT_ROW(240),
};

#undef RAWDOG_PILOT_ROW
#undef RAWDOG_PILOT_QUARTET
#undef RAWDOG_PILOT_COEFF
#undef RAWDOG_PILOT_PRODUCT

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
//   RCX = Assigned2Base (when RcxHasAssigned2Base != FALSE)
//   RAX = zero-extended Vertex1 (hot / primary bank)
//   RDX = zero-extended Vertex2 (cold / secondary bank)
//
// Issues the Bank 2 (RDX) load FIRST and the Bank 1 (RAX) load as an
// independent MOV on the second AGU so cold Bank 2 misses enter a Miss Address
// Buffer (MAB/MSHR) ahead of L1/L2-hot Bank 1 hits without a load-op-add
// dependency chain.
//
static
VOID
X64EmitLookupAndCombineFromRaxRdxEx(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ BOOLEAN RcxHasAssigned2Base
    )
{
    const int64_t Assigned2Delta =
        (int64_t)Spec->Assigned2Base - (int64_t)Spec->AssignedBase;
    const BOOLEAN DistinctBank2 =
        (Spec->UseBipartite != FALSE) && (Assigned2Delta != 0);
    const BOOLEAN UseDisp32ForV2 =
        DistinctBank2 &&
        (Assigned2Delta >= INT32_MIN) &&
        (Assigned2Delta <= INT32_MAX);

    if (!Spec->UseAssigned16) {
        if (!DistinctBank2) {
            // mov edx, dword [r10 + rdx*4] -> 41 8B 14 92
            RawDogEmitU8(Buf, 0x41u);
            RawDogEmitU8(Buf, 0x8Bu);
            RawDogEmitU8(Buf, 0x14u);
            RawDogEmitU8(Buf, 0x92u);
        } else if (RcxHasAssigned2Base) {
            // mov edx, dword [rcx + rdx*4] -> 8B 14 91
            RawDogEmitU8(Buf, 0x8Bu);
            RawDogEmitU8(Buf, 0x14u);
            RawDogEmitU8(Buf, 0x91u);
        } else if (UseDisp32ForV2) {
            // mov edx, dword [r10 + rdx*4 + disp32] -> 41 8B 94 92 <disp32>
            RawDogEmitU8(Buf, 0x41u);
            RawDogEmitU8(Buf, 0x8Bu);
            RawDogEmitU8(Buf, 0x94u);
            RawDogEmitU8(Buf, 0x92u);
            RawDogEmitU32(Buf, (uint32_t)(int32_t)Assigned2Delta);
        } else {
            X64EmitMovImm64(Buf, X64_RCX, Spec->Assigned2Base);
            // mov edx, dword [rcx + rdx*4] -> 8B 14 91
            RawDogEmitU8(Buf, 0x8Bu);
            RawDogEmitU8(Buf, 0x14u);
            RawDogEmitU8(Buf, 0x91u);
        }

        // mov eax, dword [r10 + rax*4] -> 41 8B 04 82
        RawDogEmitU8(Buf, 0x41u);
        RawDogEmitU8(Buf, 0x8Bu);
        RawDogEmitU8(Buf, 0x04u);
        RawDogEmitU8(Buf, 0x82u);

        // add eax, edx -> 01 D0
        RawDogEmitU8(Buf, 0x01u);
        RawDogEmitU8(Buf, 0xD0u);
    } else {
        if (!DistinctBank2) {
            // movzx edx, word [r10 + rdx*2] -> 41 0F B7 14 52
            RawDogEmitU8(Buf, 0x41u);
            RawDogEmitU8(Buf, 0x0Fu);
            RawDogEmitU8(Buf, 0xB7u);
            RawDogEmitU8(Buf, 0x14u);
            RawDogEmitU8(Buf, 0x52u);
        } else if (RcxHasAssigned2Base) {
            // movzx edx, word [rcx + rdx*2] -> 0F B7 14 51
            RawDogEmitU8(Buf, 0x0Fu);
            RawDogEmitU8(Buf, 0xB7u);
            RawDogEmitU8(Buf, 0x14u);
            RawDogEmitU8(Buf, 0x51u);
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

        // movzx eax, word [r10 + rax*2] -> 41 0F B7 04 42
        RawDogEmitU8(Buf, 0x41u);
        RawDogEmitU8(Buf, 0x0Fu);
        RawDogEmitU8(Buf, 0xB7u);
        RawDogEmitU8(Buf, 0x04u);
        RawDogEmitU8(Buf, 0x42u);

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

static
VOID
X64EmitLookupAndCombineFromRaxRdx(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec
    )
{
    X64EmitLookupAndCombineFromRaxRdxEx(Buf, Spec, FALSE);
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
// Emits one SIMD sub-chunk of SimdWidth (4, 8, or 16) at BaseDispBytes from
// R8/R9, assuming:
//   R8 = Keys, R9 = Outputs, R10 = AssignedBase
//   RCX = Assigned2Base when Spec->UseBipartite &&
//         Spec->Assigned2Base != Spec->AssignedBase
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
        X64EmitLoadRspDispToReg32(Buf, X64_RDX, 64u + Lane * 4u);
        X64EmitLoadRspDispToReg32(Buf, X64_RAX, Lane * 4u);
        X64EmitLookupAndCombineFromRaxRdxEx(
            Buf,
            Spec,
            (BOOLEAN)(Spec->UseBipartite &&
                      Spec->Assigned2Base != Spec->AssignedBase)
        );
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
        if (Spec->UseBipartite && Spec->Assigned2Base != Spec->AssignedBase) {
            X64EmitMovImm64(&Buf, X64_RCX, Spec->Assigned2Base);
        }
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
        if (Spec->UseBipartite && Spec->Assigned2Base != Spec->AssignedBase) {
            X64EmitMovImm64(&Buf, X64_RCX, Spec->Assigned2Base);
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

//
// CompactPilot is a separate entry point with no CHM assigned array or
// downsizing.  Use only volatile GPRs and vector registers 0 through 5 on
// both ABIs.  The generated leaf function never adjusts the stack pointer.
//
// R8 = keys, R9 = output, R10 = byte pilots, R11 = remaining count.
// RCX = current scratch block during the vector phase, hash for scalar probes.
//

#define X64_PILOT_BYTES(...)                            \
    do {                                                \
        const BYTE Instruction[] = { __VA_ARGS__ };     \
        RawDogEmitBytes(Buf,                            \
                        Instruction,                    \
                        sizeof(Instruction));           \
    } while (0)

static
VOID
X64EmitPilotBroadcast(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Reg,
    _In_ ULONGLONG Value,
    _In_ ULONG Width
    )
{
    X64EmitMovImm64(Buf, X64_RAX, Value);
    if (Width == 16) {
        // vpbroadcastq zmm, rax
        X64EmitEvex512(Buf, 2, 1, 0, 1, Reg, X64_RAX);
        X64_PILOT_BYTES(0x7C, (BYTE)(0xC0 | (Reg << 3)));
    } else {
        //
        // vmovq xmm, rax
        // vpbroadcastq ymm, xmm
        //
        X64EmitVex3(Buf, 1, 1, 0, 0, 1, Reg, X64_RAX);
        X64_PILOT_BYTES(0x6E, (BYTE)(0xC0 | (Reg << 3)));
        X64EmitVex3(Buf, 2, 0, 0, 1, 1, Reg, Reg);
        X64_PILOT_BYTES(0x59, (BYTE)(0xC0 | (Reg << 3) | Reg));
    }
}

static
VOID
X64EmitPilotAddSub(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Dest,
    _In_ ULONG Left,
    _In_ ULONG Right,
    _In_ BOOLEAN Subtract,
    _In_ ULONG Width
    )
{
    if (Width == 16) {
        X64EmitEvex512(Buf, 1, 1, Left, 1, Dest, Right);
    } else {
        X64EmitVex3(Buf, 1, 0, Left, 1, 1, Dest, Right);
    }
    RawDogEmitU8(Buf, (BYTE)(Subtract ? 0xFB : 0xD4)); // vpsubq / vpaddq
    RawDogEmitU8(Buf, (BYTE)(0xC0 | (Dest << 3) | Right));
}

static
VOID
X64EmitPilotMultiply(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONGLONG Factor,
    _In_ ULONG Width
    )
{
    //
    // Multiply register 0 (hash) modulo 2^64.
    // The AVX2 path reconstructs just the low 64 bits using the two
    // cross products.  Registers 2, 3 and 4 are scratch.
    //

    X64EmitPilotBroadcast(Buf, 2, Factor, Width);
    if (Width == 16) {
        X64EmitEvex512(Buf, 2, 1, 0, 1, 0, 2);
        X64_PILOT_BYTES(0x40, 0xC2); // vpmullq
    } else {
        X64EmitVecMulUdq(Buf, 3, 0, 2, Width);
        X64EmitVecSrli64(Buf, 4, 0, 32, Width);
        X64EmitVecMulUdq(Buf, 4, 4, 2, Width);
        X64EmitVecSrli64(Buf, 2, 2, 32, Width);
        X64EmitVecMulUdq(Buf, 0, 0, 2, Width);
        X64EmitPilotAddSub(Buf, 4, 4, 0, FALSE, Width);
        X64EmitVecSlli64(Buf, 4, 4, 32, Width);
        X64EmitPilotAddSub(Buf, 0, 4, 3, FALSE, Width);
    }
}

//
// Each scratch block has three rows of 16 qwords holding hashes, global
// buckets and part numbers. Unaligned stores keep the normal C alignment
// sufficient on both x64 ABIs.
//

#define X64_PILOT_HASH_OFFSET(Index)   ((Index) * 8)
#define X64_PILOT_BUCKET_OFFSET(Index) (128 + (Index) * 8)
#define X64_PILOT_PART_OFFSET(Index)   (256 + (Index) * 8)

static
VOID
X64EmitPilotScratchStore(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Reg,
    _In_ ULONG Offset,
    _In_ ULONG Width
    )
{
    if (Width == 16) {
        X64_PILOT_BYTES(0x62, 0xF1, 0xFE, 0x48, 0x7F); // vmovdqu64
    } else {
        X64_PILOT_BYTES(0xC5, 0xFE, 0x7F);             // vmovdqu
    }
    RawDogEmitU8(Buf, (BYTE)(0x81 | (Reg << 3)));
    RawDogEmitU32(Buf, Offset);
}

static
VOID
X64EmitPilotVector(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ ULONG Width,
    _In_ ULONG Index
    )
{
    //
    // Width is measured in dwords by the existing vector helpers.
    // Each 64-bit lane handles one zero-extended or full-width key.
    //

    if (Width == 16) {
        if (Table->KeySizeInBytes == 4) {
            X64_PILOT_BYTES(0x62, 0xD2, 0x7D, 0x48, 0x35, 0); // vpmovzxdq
        } else {
            X64_PILOT_BYTES(0x62, 0xD1, 0xFE, 0x48, 0x6F, 0); // vmovdqu64
        }
    } else if (Table->KeySizeInBytes == 4) {
        X64_PILOT_BYTES(0xC4, 0xC2, 0x7D, 0x35, 0); // vpmovzxdq ymm0, [r8]
    } else {
        X64_PILOT_BYTES(0xC4, 0xC1, 0x7E, 0x6F, 0); // vmovdqu ymm0, [r8]
    }

    //
    // Compute the 64-bit hash in register 0.
    //

    X64EmitPilotBroadcast(Buf, 1, Table->GlobalSeed, Width);
    X64EmitVecXor(Buf, 0, 0, 1, Width);
    X64EmitVecSrli64(Buf, 1, 0, 30, Width);
    X64EmitVecXor(Buf, 0, 0, 1, Width);
    X64EmitPilotMultiply(Buf, 0xBF58476D1CE4E5B9ULL, Width);
    X64EmitVecSrli64(Buf, 1, 0, 27, Width);
    X64EmitVecXor(Buf, 0, 0, 1, Width);
    X64EmitPilotMultiply(Buf, 0x94D049BB133111EBULL, Width);
    X64EmitVecSrli64(Buf, 1, 0, 31, Width);
    X64EmitVecXor(Buf, 0, 0, 1, Width);

    //
    // Part and remainder from high32(Hash) * NumParts, then skew the
    // remainder to obtain the bucket.  Register 5 retains the part.
    //

    X64EmitVecSrli64(Buf, 1, 0, 32, Width);
    if (Table->NumParts > 1) {
        X64EmitPilotBroadcast(Buf, 2, Table->NumParts, Width);
        X64EmitVecMulUdq(Buf, 1, 1, 2, Width);
        X64EmitVecSrli64(Buf, 5, 1, 32, Width);
    }
    X64EmitVecMulUdq(Buf, 2, 1, 1, Width);
    X64EmitVecSrli64(Buf, 2, 2, 32, Width);
    X64EmitVecSrli32(Buf, 1, 1, 2, Width);
    X64EmitVecSrli64(Buf, 3, 2, 2, Width);
    X64EmitPilotAddSub(Buf, 2, 2, 3, TRUE, Width);
    X64EmitPilotAddSub(Buf, 1, 1, 2, FALSE, Width);
    X64EmitPilotBroadcast(Buf, 2, Table->BucketsPerPart, Width);
    X64EmitVecMulUdq(Buf, 1, 1, 2, Width);
    X64EmitVecSrli64(Buf, 1, 1, 32, Width);
    if (Table->NumParts > 1) {
        X64EmitVecMulUdq(Buf, 2, 5, 2, Width);
        X64EmitPilotAddSub(Buf, 1, 1, 2, FALSE, Width);
    }

    X64EmitPilotScratchStore(Buf, 0, X64_PILOT_HASH_OFFSET(Index), Width);
    X64EmitPilotScratchStore(Buf, 1, X64_PILOT_BUCKET_OFFSET(Index), Width);
    if (Table->NumParts > 1) {
        X64EmitPilotScratchStore(Buf, 5, X64_PILOT_PART_OFFSET(Index), Width);
    }
}

static
VOID
X64EmitPilotScalarBucket(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    //
    // Mix the entire key in RCX.  MOV EAX zero-extends 32-bit keys.
    //

    X64_PILOT_BYTES((BYTE)(Table->KeySizeInBytes == 4 ? 0x41 : 0x49),
                    0x8B, 0x00);                     // mov eax/rax, [r8]
    X64EmitMovImm64(Buf, X64_RCX, Table->GlobalSeed);
    X64_PILOT_BYTES(0x48, 0x31, 0xC1);               // xor rcx, rax
    X64EmitMovReg64(Buf, X64_RAX, X64_RCX);
    X64_PILOT_BYTES(0x48, 0xC1, 0xE8, 30);           // shr rax, 30
    X64_PILOT_BYTES(0x48, 0x31, 0xC1);               // xor rcx, rax
    X64EmitMovImm64(Buf, X64_RAX, 0xBF58476D1CE4E5B9ULL);
    X64_PILOT_BYTES(0x48, 0x0F, 0xAF, 0xC8);         // imul rcx, rax
    X64EmitMovReg64(Buf, X64_RAX, X64_RCX);
    X64_PILOT_BYTES(0x48, 0xC1, 0xE8, 27);           // shr rax, 27
    X64_PILOT_BYTES(0x48, 0x31, 0xC1);               // xor rcx, rax
    X64EmitMovImm64(Buf, X64_RAX, 0x94D049BB133111EBULL);
    X64_PILOT_BYTES(0x48, 0x0F, 0xAF, 0xC8);         // imul rcx, rax
    X64EmitMovReg64(Buf, X64_RAX, X64_RCX);
    X64_PILOT_BYTES(0x48, 0xC1, 0xE8, 31);           // shr rax, 31
    X64_PILOT_BYTES(0x48, 0x31, 0xC1);               // xor rcx, rax
    X64EmitMovReg64(Buf, X64_RAX, X64_RCX);
    X64_PILOT_BYTES(0x48, 0xC1, 0xE8, 32);           // shr rax, 32

    //
    // Preserve the part in volatile XMM0 while deriving the bucket.
    //

    if (Table->NumParts > 1) {
        X64_PILOT_BYTES(0xBA);                             // mov edx, NumParts
        RawDogEmitU32(Buf, Table->NumParts);
        X64_PILOT_BYTES(0x48, 0x0F, 0xAF, 0xC2);           // imul rax, rdx
        X64EmitMovReg64(Buf, X64_RDX, X64_RAX);
        X64_PILOT_BYTES(0x48, 0xC1, 0xEA, 32);             // shr rdx, 32
        X64_PILOT_BYTES(0x66, 0x48, 0x0F, 0x6E, 0xC2);     // movq xmm0, rdx
        X64EmitMovReg32(Buf, X64_RAX, X64_RAX);
    }
    X64EmitMovReg32(Buf, X64_RDX, X64_RAX);
    X64EmitShrReg32Imm8(Buf, X64_RDX, 2);
    X64_PILOT_BYTES(0x48, 0x0F, 0xAF, 0xC0);         // imul rax, rax
    X64_PILOT_BYTES(0x48, 0xC1, 0xE8, 32);           // shr rax, 32
    X64_PILOT_BYTES(0x01, 0xC2);                     // add edx, eax
    X64EmitShrReg32Imm8(Buf, X64_RAX, 2);
    X64_PILOT_BYTES(0x29, 0xC2);                     // sub edx, eax
    X64EmitMovEaxImm32(Buf, Table->BucketsPerPart);
    X64_PILOT_BYTES(0x48, 0x0F, 0xAF, 0xC2);         // imul rax, rdx
    X64_PILOT_BYTES(0x48, 0xC1, 0xE8, 32);           // shr rax, 32
    if (Table->NumParts > 1) {
        X64_PILOT_BYTES(0x66, 0x48, 0x0F, 0x7E, 0xC2);     // movq rdx, xmm0
        X64EmitImulReg32Imm32(Buf, X64_RDX, X64_RDX, Table->BucketsPerPart);
        X64_PILOT_BYTES(0x48, 0x01, 0xD0);                 // add rax, rdx
    }
}

static
VOID
X64EmitPilotSlot(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ BOOLEAN Vector,
    _In_ ULONG Index
    )
{
    SIZE_T Direct;

    if (Vector) {
        X64_PILOT_BYTES(0x8B, 0x81); // mov eax, [rcx+BucketOffset]
        RawDogEmitU32(Buf, X64_PILOT_BUCKET_OFFSET(Index));
    } else {
        X64EmitPilotScalarBucket(Buf, Table);
    }

    //
    // Load an unsigned byte, then the corresponding odd coefficient
    // from the constant pool.  MUL produces both halves without BMI2.
    //

    X64_PILOT_BYTES(0x41, 0x0F, 0xB6, 0x04, 0x02);   // movzx eax, [r10+rax]
    X64EmitMovImm64(Buf, X64_RDX, (ULONG_PTR)RawDogPilotLut);
    X64_PILOT_BYTES(0x48, 0x8B, 0x04, 0xC2);         // mov rax, [rdx+rax*8]
    if (Vector) {
        X64_PILOT_BYTES(0x48, 0x8B, 0x91); // mov rdx, [rcx+HashOffset]
        RawDogEmitU32(Buf, X64_PILOT_HASH_OFFSET(Index));
        X64_PILOT_BYTES(0x48, 0x31, 0xC2); // xor rdx, rax
        X64_PILOT_BYTES(0x48, 0xF7, 0xE2); // mul rdx
    } else {
        X64_PILOT_BYTES(0x48, 0x31, 0xC1); // xor rcx, rax
        X64_PILOT_BYTES(0x48, 0xF7, 0xE1); // mul rcx
    }
    X64_PILOT_BYTES(0x48, 0x31, 0xD0);               // xor rax, rdx
    X64EmitMovReg64(Buf, X64_RDX, X64_RAX);
    X64_PILOT_BYTES(0x48, 0xC1, 0xEA, 32);           // shr rdx, 32
    X64EmitXorReg32(Buf, X64_RAX, X64_RDX);
    X64_PILOT_BYTES(0xBA);                           // mov edx, SlotsPerPart
    RawDogEmitU32(Buf, Table->SlotsPerPart);
    X64_PILOT_BYTES(0x48, 0x0F, 0xAF, 0xC2);         // imul rax, rdx
    X64_PILOT_BYTES(0x48, 0xC1, 0xE8, 32);           // shr rax, 32
    if (Table->NumParts > 1) {
        if (Vector) {
            // imul rdx, [rcx+PartOffset]
            X64_PILOT_BYTES(0x48, 0x0F, 0xAF, 0x91);
            RawDogEmitU32(Buf, X64_PILOT_PART_OFFSET(Index));
        } else {
            X64_PILOT_BYTES(0x66, 0x48, 0x0F, 0x7E, 0xC1); // movq rcx, xmm0
            X64_PILOT_BYTES(0x48, 0x0F, 0xAF, 0xD1);       // imul rdx, rcx
        }
        X64_PILOT_BYTES(0x48, 0x01, 0xD0); // add rax, rdx
    }

    //
    // Keep the global slot at full width through remapping.  The sum
    // of all slots can exceed UINT32_MAX even for a 32-bit key count.
    //

    X64_PILOT_BYTES(0xBA);                           // mov edx, NumberOfKeys
    RawDogEmitU32(Buf, (ULONG)Table->NumberOfKeys);
    X64_PILOT_BYTES(0x48, 0x39, 0xD0);               // cmp rax, rdx
    Direct = X64EmitJccRel32Placeholder(Buf, 0x82);  // jb direct
    X64_PILOT_BYTES(0x48, 0x29, 0xD0);               // sub rax, rdx
    X64EmitMovImm64(Buf, X64_RDX, (ULONG_PTR)Table->Remap);
    X64_PILOT_BYTES(0x8B, 0x04, 0x82);               // mov eax, [rdx+rax*4]
    X64PatchRel32(Buf, Direct, Buf->Length);
    // mov [r9 + 4 * Index], eax
    X64_PILOT_BYTES(0x41, 0x89, 0x41, (BYTE)(4 * Index));
}

static
VOID
X64EmitPilotBuckets(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ ULONG VectorWidth,
    _In_ ULONG Lanes,
    _In_ BOOLEAN Prefetch
    )
{
    ULONG Index;
    ULONG Lane;

    for (Index = 0; Index < VectorWidth; Index += Lanes) {
        X64EmitPilotVector(Buf, Table, Lanes * 2, Index);
        X64_PILOT_BYTES(0x49, 0x83, 0xC0,
                        (BYTE)(Lanes * Table->KeySizeInBytes));
        if (Prefetch) {
            for (Lane = Index; Lane < Index + Lanes; Lane++) {
                //
                // mov eax, [rcx+BucketOffset]
                // prefetcht0 [r10+rax]
                //
                X64_PILOT_BYTES(0x8B, 0x81);
                RawDogEmitU32(Buf, X64_PILOT_BUCKET_OFFSET(Lane));
                X64_PILOT_BYTES(0x41, 0x0F, 0x18, 0x0C, 0x02);
            }
        }
    }
}

_Use_decl_annotations_
HRESULT
RawDogEmitPilotBatchEx(
    const PH_PILOT_MPHF_TABLE *Table,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    BOOLEAN Prefetch,
    BOOLEAN DeepPrefetch,
    PRAWDOG_PILOT_CODE Code
    )
{
    BYTE Storage[8192];
    RAWDOG_EMIT_BUFFER Buffer;
    PRAWDOG_EMIT_BUFFER Buf = &Buffer;
    ULONG Lanes = 1;
    ULONG Index;
    SIZE_T LegacyTail = 0;
    SIZE_T Start;
    SIZE_T Tail;
    SIZE_T End;

    if (!ARGUMENT_PRESENT(Table) || !ARGUMENT_PRESENT(Code)) {
        return E_POINTER;
    }
    ZeroStructPointerInline(Code);
    if (VectorWidth == 0 || VectorWidth > 16 ||
        (VectorWidth & (VectorWidth - 1)) ||
        (Table->KeySizeInBytes != 4 && Table->KeySizeInBytes != 8) ||
        Table->NumberOfKeys > UINT32_MAX || Table->TotalBuckets > UINT32_MAX) {
        return E_INVALIDARG;
    }

    //
    // A requested batch may consist of multiple native chunks.  The
    // scalar path covers AVX1 and all short tails.  The vector path
    // retains scalar byte loads for exact bounds, even for one pilot.
    //

    if (VectorWidth >= 8 && Isa == PerfectHashJitMaxIsaAvx512) {
        Lanes = 8;
    } else if (VectorWidth >= 4 &&
               (Isa == PerfectHashJitMaxIsaAvx2 ||
                Isa == PerfectHashJitMaxIsaAvx512)) {
        Lanes = 4;
    }
    if (DeepPrefetch && (Lanes == 1 || VectorWidth != 16)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    RawDogBufInit(Buf, Storage, sizeof(Storage));
    if (DeepPrefetch) {
        //
        // Older callers provide only one block. Discard their scratch
        // pointer and use the scalar tail. New callers enter at +16.
        //

        X64_PILOT_BYTES(0xF3, 0x0F, 0x1E, 0xFA);     // endbr64
#ifdef PH_WINDOWS
        X64_PILOT_BYTES(0x45, 0x31, 0xC9);           // xor r9d, r9d
#else
        X64_PILOT_BYTES(0x31, 0xC9);                 // xor ecx, ecx
#endif
        for (Index = (ULONG)Buf->Length;
             Index < PH_PILOT_D32_ENTRY_OFFSET;
             Index++) {
            RawDogEmitU8(Buf, 0x90);                // nop
        }
    }
    X64_PILOT_BYTES(0xF3, 0x0F, 0x1E, 0xFA);         // endbr64
#ifdef PH_WINDOWS
    X64EmitMovReg64(Buf, X64_R11, X64_R8);
    X64EmitMovReg64(Buf, X64_R8, X64_RCX);
    X64EmitMovReg64(Buf, X64_RCX, X64_R9);
    X64EmitMovReg64(Buf, X64_R9, X64_RDX);
#else
    X64EmitMovReg64(Buf, X64_R8, X64_RDI);
    X64EmitMovReg64(Buf, X64_R9, X64_RSI);
    X64EmitMovReg64(Buf, X64_R11, X64_RDX);
#endif
    X64EmitMovImm64(Buf, X64_R10, (ULONG_PTR)Table->Pilots);
    if (VectorWidth > 1) {
        //
        // Produce all buckets before starting the dependent byte loads.
        // This overlaps independent hashes without SIMD emulation of the
        // 128-bit product or a multi-byte read at the end of Pilots.
        //

        X64_PILOT_BYTES(0x49, 0x83, 0xFB, (BYTE)VectorWidth);  // cmp r11, width
        Tail = X64EmitJccRel32Placeholder(Buf, 0x82);
        if (DeepPrefetch) {
            SIZE_T Prime;
            SIZE_T Single;
            SIZE_T Drain;
            ULONG Stride = X64_PILOT_PART_OFFSET(16);

            //
            // Prime blocks A and B, unless only one full block remains.
            // Each trip fills block I+32, then retires I. R11 includes
            // pending keys, so skip the fill with fewer than 48 left.
            // RDX points to block C and is saved in XMM0 across the MULs.
            //

            X64_PILOT_BYTES(0x48, 0x85, 0xC9); // test rcx, rcx
            LegacyTail = X64EmitJccRel32Placeholder(Buf, 0x84);
            X64_PILOT_BYTES(0x48, 0x8D, 0x91); // lea rdx, [rcx+768]
            RawDogEmitU32(Buf, Stride * 2);
            Prime = Buf->Length;
            X64EmitPilotBuckets(Buf, Table, VectorWidth, Lanes, TRUE);
            X64_PILOT_BYTES(0x49, 0x83, 0xFB, 32); // cmp r11, 32
            Single = X64EmitJccRel32Placeholder(Buf, 0x82);
            X64_PILOT_BYTES(0x48, 0x81, 0xC1); // add rcx, 384
            RawDogEmitU32(Buf, Stride);
            X64_PILOT_BYTES(0x48, 0x39, 0xD1); // cmp rcx, rdx
            X64EmitJccRel32To(Buf, 0x85, Prime);
            Start = Buf->Length;
            X64_PILOT_BYTES(0x49, 0x83, 0xFB, 48); // cmp r11, 48
            Drain = X64EmitJccRel32Placeholder(Buf, 0x82);
            X64EmitPilotBuckets(Buf, Table, VectorWidth, Lanes, TRUE);
            X64PatchRel32(Buf, Drain, Buf->Length);
            X64_PILOT_BYTES(0x48, 0x8D, 0x82); // lea rax, [rdx-768]
            RawDogEmitU32(Buf, 0u - Stride * 2);
            X64_PILOT_BYTES(0x48, 0x81, 0xC1); // add rcx, 384
            RawDogEmitU32(Buf, Stride);
            X64_PILOT_BYTES(0x48, 0x39, 0xD1); // cmp rcx, rdx
            X64_PILOT_BYTES(0x48, 0x0F, 0x47, 0xC8); // cmova rcx, rax
            X64PatchRel32(Buf, Single, Buf->Length);
            X64_PILOT_BYTES(0xC4, 0xE1, 0xF9, 0x6E, 0xC2); // vmovq xmm0, rdx
        } else {
            Start = Buf->Length;
            if (Lanes > 1) {
                X64EmitPilotBuckets(Buf, Table, VectorWidth, Lanes, Prefetch);
            }
        }
        for (Index = 0; Index < VectorWidth; Index++) {
            X64EmitPilotSlot(Buf, Table, Lanes > 1, Index);
            if (Lanes == 1) {
                X64_PILOT_BYTES(0x49, 0x83, 0xC0, (BYTE)Table->KeySizeInBytes);
            }
        }
        if (DeepPrefetch) {
            X64_PILOT_BYTES(0xC4, 0xE1, 0xF9, 0x7E, 0xC2); // vmovq rdx, xmm0
        }
        X64_PILOT_BYTES(0x49, 0x83, 0xC1, (BYTE)(VectorWidth * 4));
        X64_PILOT_BYTES(0x49, 0x83, 0xEB, (BYTE)VectorWidth); // sub r11, width
        X64_PILOT_BYTES(0x49, 0x83, 0xFB, (BYTE)VectorWidth);  // cmp r11, width
        X64EmitJccRel32To(Buf, 0x83, Start);
        if (Lanes > 1) {
            X64_PILOT_BYTES(0xC5, 0xF8, 0x77);              // vzeroupper
        }
        X64PatchRel32(Buf, Tail, Buf->Length);
        if (DeepPrefetch) {
            X64PatchRel32(Buf, LegacyTail, Buf->Length);
        }
    }

    //
    // Handle zero and all remaining keys without a speculative read.
    //

    X64_PILOT_BYTES(0x4D, 0x85, 0xDB);               // test r11, r11
    End = X64EmitJccRel32Placeholder(Buf, 0x84);
    Start = Buf->Length;
    X64EmitPilotSlot(Buf, Table, FALSE, 0);
    X64_PILOT_BYTES(0x49, 0x83, 0xC0, (BYTE)Table->KeySizeInBytes);
    X64_PILOT_BYTES(0x49, 0x83, 0xC1, 4);
    X64_PILOT_BYTES(0x49, 0x83, 0xEB, 1);
    X64EmitJccRel32To(Buf, 0x85, Start);
    X64PatchRel32(Buf, End, Buf->Length);
    X64_PILOT_BYTES(0xC3);                           // ret

    return RawDogFinalizePilotCode(Buf, Prefetch && Lanes > 1, Code);
}

#undef X64_PILOT_PART_OFFSET
#undef X64_PILOT_BUCKET_OFFSET
#undef X64_PILOT_HASH_OFFSET
#undef X64_PILOT_BYTES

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
        //
        // Issue cold/wide Bank 2 load first:
        //   ldr w4, [xBase2, w4, uxtw #2]
        //   ldr w3, [x9, w3, uxtw #2]
        //
        RawDogEmitU32(Buf, 0xB8605800u | (4u << 16) | (Base2Reg << 5) | 4u);
        RawDogEmitU32(Buf, 0xB8605800u | (3u << 16) | (9u << 5) | 3u);
    } else {
        //
        // Issue cold/wide Bank 2 load first:
        //   ldrh w4, [xBase2, w4, uxtw #1]
        //   ldrh w3, [x9, w3, uxtw #1]
        //
        RawDogEmitU32(Buf, 0x78605800u | (4u << 16) | (Base2Reg << 5) | 4u);
        RawDogEmitU32(Buf, 0x78605800u | (3u << 16) | (9u << 5) | 3u);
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

//
// Use only caller-saved registers. Keep x0..x2 as the input, output and
// remaining count. x3..x12 hold the table constants for the entire batch.
// x13 = hash, x14 = part, x15 = product and x16 = absolute pilot offset.
//

static
VOID
A64EmitPilotBucket(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ BOOLEAN Wide
    )
{
    // Load one original-width key and advance the input.
    RawDogEmitU32(Buf, Wide ? 0xF840840Du : 0xB840440Du);
    RawDogEmitU32(Buf, 0xCA0301ADu);  // eor x13, x13, x3
    RawDogEmitU32(Buf, 0xCA4D79ADu);  // eor x13, x13, x13, lsr #30
    RawDogEmitU32(Buf, 0x9B047DADu);  // mul x13, x13, x4
    RawDogEmitU32(Buf, 0xCA4D6DADu);  // eor x13, x13, x13, lsr #27
    RawDogEmitU32(Buf, 0x9B057DADu);  // mul x13, x13, x5
    RawDogEmitU32(Buf, 0xCA4D7DADu);  // eor x13, x13, x13, lsr #31
    RawDogEmitU32(Buf, 0xD360FDAEu);  // lsr x14, x13, #32
    RawDogEmitU32(Buf, 0x9BA67DCFu);  // umull x15, w14, w6
    RawDogEmitU32(Buf, 0xD360FDEEu);  // lsr x14, x15, #32
    RawDogEmitU32(Buf, 0x9BAF7DF0u);  // umull x16, w15, w15
    RawDogEmitU32(Buf, 0xD360FE10u);  // lsr x16, x16, #32
    RawDogEmitU32(Buf, 0x4B500A10u);  // sub w16, w16, w16, lsr #2
    RawDogEmitU32(Buf, 0x0B4F0A10u);  // add w16, w16, w15, lsr #2
    RawDogEmitU32(Buf, 0x9BA77E10u);  // umull x16, w16, w7
    RawDogEmitU32(Buf, 0xD360FE10u);  // lsr x16, x16, #32
    RawDogEmitU32(Buf, 0x9BA741D0u);  // umaddl x16, w14, w7, x16
}

static
VOID
A64EmitPilotSlot(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf
    )
{
    RawDogEmitU32(Buf, 0x3870694Fu);  // ldrb w15, [x10, x16]
    RawDogEmitU32(Buf, 0xF86F798Fu);  // ldr x15, [x12, x15, lsl #3]
    RawDogEmitU32(Buf, 0xCA0F01ADu);  // eor x13, x13, x15
    RawDogEmitU32(Buf, 0x9BCF7DB0u);  // umulh x16, x13, x15
    RawDogEmitU32(Buf, 0x9B0F7DADu);  // mul x13, x13, x15
    RawDogEmitU32(Buf, 0xCA1001ADu);  // eor x13, x13, x16
    RawDogEmitU32(Buf, 0xCA4D81ADu);  // eor x13, x13, x13, lsr #32
    RawDogEmitU32(Buf, 0x9BA87DADu);  // umull x13, w13, w8
    RawDogEmitU32(Buf, 0xD360FDADu);  // lsr x13, x13, #32
    RawDogEmitU32(Buf, 0x9BA835CDu);  // umaddl x13, w14, w8, x13
    RawDogEmitU32(Buf, 0xEB0901AEu);  // subs x14, x13, x9
    RawDogEmitU32(Buf, 0x54000043u);  // b.lo .+8
    RawDogEmitU32(Buf, 0xB86E796Du);  // ldr w13, [x11, x14, lsl #2]
    RawDogEmitU32(Buf, 0xB800442Du);  // str w13, [x1], #0x4
}

//
// The SVE2 path uses a true vector high multiply and predicated byte
// gathers. Bound each predicate by both the batch width and the remaining
// count. CNTD checks the current thread's vector length on every call.
// The gather consumes addresses immediately. Leave lookahead prefetch
// to the portable pipeline for batches that request it.
//

static
VOID
A64EmitPilotSve2(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ BOOLEAN Wide,
    _In_ ULONG Width
    )
{
    SIZE_T Top;
    SIZE_T Branch;

    RawDogEmitU32(Buf, 0xD280000Du);  // mov x13, #0x0
    RawDogEmitU32(Buf, 0x05E03870u);  // mov z16.d, x3
    RawDogEmitU32(Buf, 0x05E03891u);  // mov z17.d, x4
    RawDogEmitU32(Buf, 0x05E038B2u);  // mov z18.d, x5
    RawDogEmitU32(Buf, 0x05E038D3u);  // mov z19.d, x6
    RawDogEmitU32(Buf, 0x05E038F4u);  // mov z20.d, x7
    RawDogEmitU32(Buf, 0x05E03915u);  // mov z21.d, x8
    RawDogEmitU32(Buf, 0x05E03936u);  // mov z22.d, x9

    A64EmitMovImm32(Buf, 15, Width);
    RawDogEmitU32(Buf, 0x04E0E3EEu);  // cntd x14
    RawDogEmitU32(Buf, 0xEB0E01FFu);  // cmp x15, x14
    RawDogEmitU32(Buf, 0x9A8E31EEu);  // csel x14, x15, x14, lo
    RawDogEmitU32(Buf, 0x25EF1FE2u);  // whilelo p2.d, xzr, x15

    Top = Buf->Length;
    RawDogEmitU32(Buf, 0x25E21DA0u);  // whilelo p0.d, x13, x2
    RawDogEmitU32(Buf, 0x25024000u);  // and p0.b, p0/z, p0.b, p2.b
    // LD1D or zero-extended LD1W, indexed by x13 in elements.
    RawDogEmitU32(Buf, Wide ? 0xA5ED4000u : 0xA56D4000u);
    RawDogEmitU32(Buf, 0x04B03000u);  // eor z0.d, z0.d, z16.d
    RawDogEmitU32(Buf, 0x04E29401u);  // lsr z1.d, z0.d, #0x1e
    RawDogEmitU32(Buf, 0x04A13000u);  // eor z0.d, z0.d, z1.d
    RawDogEmitU32(Buf, 0x04D00220u);  // mul z0.d, p0/m, z0.d, z17.d
    RawDogEmitU32(Buf, 0x04E59401u);  // lsr z1.d, z0.d, #0x1b
    RawDogEmitU32(Buf, 0x04A13000u);  // eor z0.d, z0.d, z1.d
    RawDogEmitU32(Buf, 0x04D00240u);  // mul z0.d, p0/m, z0.d, z18.d
    RawDogEmitU32(Buf, 0x04E19401u);  // lsr z1.d, z0.d, #0x1f
    RawDogEmitU32(Buf, 0x04A13000u);  // eor z0.d, z0.d, z1.d
    RawDogEmitU32(Buf, 0x04E09401u);  // lsr z1.d, z0.d, #0x20
    RawDogEmitU32(Buf, 0x04D00261u);  // mul z1.d, p0/m, z1.d, z19.d
    RawDogEmitU32(Buf, 0x04E09422u);  // lsr z2.d, z1.d, #0x20
    RawDogEmitU32(Buf, 0x058203E1u);  // and z1.d, z1.d, #0xffffffff
    RawDogEmitU32(Buf, 0x04E16023u);  // mul z3.d, z1.d, z1.d
    RawDogEmitU32(Buf, 0x04E09463u);  // lsr z3.d, z3.d, #0x20
    RawDogEmitU32(Buf, 0x04FE9464u);  // lsr z4.d, z3.d, #0x2
    RawDogEmitU32(Buf, 0x04E40463u);  // sub z3.d, z3.d, z4.d
    RawDogEmitU32(Buf, 0x04FE9421u);  // lsr z1.d, z1.d, #0x2
    RawDogEmitU32(Buf, 0x04E10063u);  // add z3.d, z3.d, z1.d
    RawDogEmitU32(Buf, 0x04D00283u);  // mul z3.d, p0/m, z3.d, z20.d
    RawDogEmitU32(Buf, 0x04E09463u);  // lsr z3.d, z3.d, #0x20
    RawDogEmitU32(Buf, 0x04D44043u);  // mla z3.d, p0/m, z2.d, z20.d
    RawDogEmitU32(Buf, 0xC443C143u);  // ld1b { z3.d }, p0/z, [x10, z3.d]
    RawDogEmitU32(Buf, 0xC5E3C183u);  // ld1d { z3.d }, p0/z, [x12, z3.d, lsl #3]
    RawDogEmitU32(Buf, 0x04A33000u);  // eor z0.d, z0.d, z3.d
    RawDogEmitU32(Buf, 0x04603001u);  // mov z1.d, z0.d
    RawDogEmitU32(Buf, 0x04D30060u);  // umulh z0.d, p0/m, z0.d, z3.d
    RawDogEmitU32(Buf, 0x04D00061u);  // mul z1.d, p0/m, z1.d, z3.d
    RawDogEmitU32(Buf, 0x04A13000u);  // eor z0.d, z0.d, z1.d
    RawDogEmitU32(Buf, 0x04E09401u);  // lsr z1.d, z0.d, #0x20
    RawDogEmitU32(Buf, 0x04A13000u);  // eor z0.d, z0.d, z1.d
    RawDogEmitU32(Buf, 0x058203E0u);  // and z0.d, z0.d, #0xffffffff
    RawDogEmitU32(Buf, 0x04D002A0u);  // mul z0.d, p0/m, z0.d, z21.d
    RawDogEmitU32(Buf, 0x04E09400u);  // lsr z0.d, z0.d, #0x20
    RawDogEmitU32(Buf, 0x04D54040u);  // mla z0.d, p0/m, z2.d, z21.d
    RawDogEmitU32(Buf, 0x24D60001u);  // cmphs p1.d, p0/z, z0.d, z22.d
    RawDogEmitU32(Buf, 0x04F60401u);  // sub z1.d, z0.d, z22.d
    RawDogEmitU32(Buf, 0xC561C561u);  // ld1w { z1.d }, p1/z, [x11, z1.d, lsl #2]
    RawDogEmitU32(Buf, 0x05E0C420u);  // mov z0.d, p1/m, z1.d
    RawDogEmitU32(Buf, 0xE56D4020u);  // st1w { z0.d }, p0, [x1, x13, lsl #2]
    RawDogEmitU32(Buf, 0x8B0E01ADu);  // add x13, x13, x14
    RawDogEmitU32(Buf, 0xEB0201BFu);  // cmp x13, x2
    Branch = Buf->Length;
    RawDogEmitU32(Buf, 0x54000003u);  // b.lo Top
    A64PatchImm19(Buf, Branch, Top);
}

//
// Save a block of 16 (hash, bucket) pairs to caller-local scratch.
// Each STP scales its immediate by eight, two units per pair.
//

static
VOID
A64EmitPilotPrefetchBlock(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ BOOLEAN Wide
    )
{
    ULONG Index;

    for (Index = 0; Index < 16; Index++) {
        A64EmitPilotBucket(Buf, Wide);
        RawDogEmitU32(Buf, 0xF8B06940u); // prfm pldl1keep, [x10,x16]
        RawDogEmitU32(Buf, 0xA900422Du | (Index << 16)); // stp x13,x16,[x17,#n]
    }
}

//
// Normally hold up to 16 outstanding (hash, bucket) pairs in volatile
// NEON registers v0..v7 and v16..v23. Deep prefetch alternates between
// three scratch blocks. Without ASIMD, finish each slot in general-purpose
// registers before starting the next bucket. All paths share a scalar tail.
//

static
VOID
A64EmitPilotBatch(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ BOOLEAN Wide,
    _In_ ULONG Width,
    _In_ BOOLEAN UseNeon,
    _In_ BOOLEAN Prefetch,
    _In_ BOOLEAN DeepPrefetch
    )
{
    SIZE_T Top;
    SIZE_T Branch;
    SIZE_T Tail;
    SIZE_T LegacyTail = 0;
    ULONG Index;
    ULONG Reg;

    if (Width > 1) {
        RawDogEmitU32(Buf, 0xF100005Fu | (Width << 10)); // cmp x2, #width
        Tail = Buf->Length;
        RawDogEmitU32(Buf, 0x54000003u); // b.lo Tail
        if (DeepPrefetch) {
            SIZE_T Prime;
            SIZE_T Single;
            SIZE_T Drain;

            //
            // Match the x64 schedule. D0 points to block C. X17 advances
            // one block after issuing prefetches, wrapping from C to A.
            //

            LegacyTail = Buf->Length;
            RawDogEmitU32(Buf, 0xB4000011u); // cbz x17, Tail
            RawDogEmitU32(Buf, 0x9108022Du); // add x13, x17, #512
            RawDogEmitU32(Buf, 0x9E6701A0u); // fmov d0, x13
            Prime = Buf->Length;
            A64EmitPilotPrefetchBlock(Buf, Wide);
            RawDogEmitU32(Buf, 0xF100805Fu); // cmp x2, #32
            Single = Buf->Length;
            RawDogEmitU32(Buf, 0x54000003u); // b.lo Single
            RawDogEmitU32(Buf, 0x91040231u); // add x17, x17, #256
            RawDogEmitU32(Buf, 0x9E66000Du); // fmov x13, d0
            RawDogEmitU32(Buf, 0xEB0D023Fu); // cmp x17, x13
            Branch = Buf->Length;
            RawDogEmitU32(Buf, 0x54000001u); // b.ne Prime
            A64PatchImm19(Buf, Branch, Prime);
            Top = Buf->Length;
            RawDogEmitU32(Buf, 0xF100C05Fu); // cmp x2, #48
            Drain = Buf->Length;
            RawDogEmitU32(Buf, 0x54000003u); // b.lo Drain
            A64EmitPilotPrefetchBlock(Buf, Wide);
            A64PatchImm19(Buf, Drain, Buf->Length);
            RawDogEmitU32(Buf, 0x9E66000Du); // fmov x13, d0
            RawDogEmitU32(Buf, 0xD10801AEu); // sub x14, x13, #512
            RawDogEmitU32(Buf, 0x91040231u); // add x17, x17, #256
            RawDogEmitU32(Buf, 0xEB0D023Fu); // cmp x17, x13
            RawDogEmitU32(Buf, 0x9A9181D1u); // csel x17, x14, x17, hi
            A64PatchImm19(Buf, Single, Buf->Length);
        } else {
            Top = Buf->Length;
            for (Index = 0; Index < Width; Index++) {
                A64EmitPilotBucket(Buf, Wide);
                if (!UseNeon) {
                    A64EmitPilotSlot(Buf);
                    continue;
                }
                Reg = Index < 8 ? Index : Index + 8;
                if (Prefetch) {
                    RawDogEmitU32(Buf, 0xF8B06940u); // prfm pldl1keep,[x10,x16]
                }
                RawDogEmitU32(Buf, 0x9E6701A0u | Reg); // fmov dN, x13
                RawDogEmitU32(Buf, 0x4E181E00u | Reg); // mov vN.d[1], x16
            }
        }
        for (Index = 0; UseNeon && Index < Width; Index++) {
            if (DeepPrefetch) {
                // ldp x13, x16, [x17, #n]
                RawDogEmitU32(Buf, 0xA940422Du | (Index << 16));
            } else {
                Reg = (Index < 8 ? Index : Index + 8) << 5;
                RawDogEmitU32(Buf, 0x9E66000Du | Reg); // fmov x13, dN
                RawDogEmitU32(Buf, 0x4E183C10u | Reg); // mov x16, vN.d[1]
            }
            RawDogEmitU32(Buf, 0xD360FDAEu);  // lsr x14, x13, #32
            RawDogEmitU32(Buf, 0x9BA67DCFu);  // umull x15, w14, w6
            RawDogEmitU32(Buf, 0xD360FDEEu);  // lsr x14, x15, #32
            A64EmitPilotSlot(Buf);
        }
        RawDogEmitU32(Buf, 0xD1000042u | (Width << 10)); // sub x2, x2, #width
        RawDogEmitU32(Buf, 0xF100005Fu | (Width << 10)); // cmp x2, #width
        Branch = Buf->Length;
        RawDogEmitU32(Buf, 0x54000002u); // b.hs Top
        A64PatchImm19(Buf, Branch, Top);
        A64PatchImm19(Buf, Tail, Buf->Length);
        if (DeepPrefetch) {
            A64PatchImm19(Buf, LegacyTail, Buf->Length);
        }
    }

    Tail = Buf->Length;
    RawDogEmitU32(Buf, 0xB4000002u); // cbz x2, Done
    Top = Buf->Length;
    A64EmitPilotBucket(Buf, Wide);
    A64EmitPilotSlot(Buf);
    RawDogEmitU32(Buf, 0xF1000442u); // subs x2, x2, #1
    Branch = Buf->Length;
    RawDogEmitU32(Buf, 0x54000001u); // b.ne Top
    A64PatchImm19(Buf, Branch, Top);
    A64PatchImm19(Buf, Tail, Buf->Length);
}

_Use_decl_annotations_
HRESULT
RawDogEmitPilotBatchEx(
    const PH_PILOT_MPHF_TABLE *Table,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    BOOLEAN Prefetch,
    BOOLEAN DeepPrefetch,
    PRAWDOG_PILOT_CODE Code
    )
{
    RAWDOG_EMIT_BUFFER Buffer;
    BYTE Storage[8192];
    SIZE_T Position;
    BOOLEAN Wide;
    BOOLEAN UseNeon = FALSE;

    if (!ARGUMENT_PRESENT(Table) || !ARGUMENT_PRESENT(Code)) {
        return E_POINTER;
    }
    ZeroStructPointerInline(Code);
    if (VectorWidth == 0 || VectorWidth > 16 ||
        (VectorWidth & (VectorWidth - 1)) ||
        (Table->KeySizeInBytes != 4 && Table->KeySizeInBytes != 8) ||
        Table->NumberOfKeys > UINT32_MAX) {
        return E_INVALIDARG;
    }

    RawDogBufInit(&Buffer, Storage, sizeof(Storage));
    if (DeepPrefetch) {
        //
        // Match the x64 entry layout. Only the second entry accepts
        // three scratch blocks. The mapping base takes the scalar tail.
        //

        RawDogEmitU32(&Buffer, 0xD503245Fu); // bti c
        RawDogEmitU32(&Buffer, 0xAA1F03E3u); // mov x3, xzr
        for (Position = Buffer.Length;
             Position < PH_PILOT_D32_ENTRY_OFFSET;
             Position += sizeof(ULONG)) {
            RawDogEmitU32(&Buffer, 0xD503201Fu); // nop
        }
    }
    RawDogEmitU32(&Buffer, 0xD503245Fu); // bti c
    if (DeepPrefetch) {
        RawDogEmitU32(&Buffer, 0xAA0303F1u); // mov x17, x3 (scratch)
    }
    A64EmitMovImm64(&Buffer, 3, Table->GlobalSeed);
    A64EmitMovImm64(&Buffer, 4, 0xBF58476D1CE4E5B9ULL);
    A64EmitMovImm64(&Buffer, 5, 0x94D049BB133111EBULL);
    A64EmitMovImm32(&Buffer, 6, Table->NumParts);
    A64EmitMovImm32(&Buffer, 7, Table->BucketsPerPart);
    A64EmitMovImm32(&Buffer, 8, Table->SlotsPerPart);
    A64EmitMovImm64(&Buffer, 9, Table->NumberOfKeys);
    A64EmitMovImm64(&Buffer, 10, (ULONG_PTR)Table->Pilots);
    A64EmitMovImm64(&Buffer, 11, (ULONG_PTR)Table->Remap);

    A64EmitMovImm64(&Buffer, 12, (ULONG_PTR)RawDogPilotLut);

    //
    // Keep the loop at a stable offset when a newly compiled table reuses
    // a code address. The number of MOVKs varies with the seed, sizes and
    // pointers. Moving these branches can make repeated probes much slower.
    // Allow 36 words after the optional compatibility entry.
    //

    for (Position = Buffer.Length;
         Position < 36 * sizeof(ULONG) +
                    (DeepPrefetch ? PH_PILOT_D32_ENTRY_OFFSET : 0);
         Position += sizeof(ULONG)) {
        RawDogEmitU32(&Buffer, 0xD503201Fu); // nop
    }

    Wide = (Table->KeySizeInBytes == sizeof(ULONGLONG));
#if defined(PH_HAS_ARM64_NEON)
    UseNeon = (Isa == PerfectHashJitMaxIsaNeon &&
               VectorWidth > 1 && GraphHasNeon());
#endif
    if (DeepPrefetch && (!UseNeon || VectorWidth != 16)) {
        return PH_E_NOT_IMPLEMENTED;
    }
    if (Isa == PerfectHashJitMaxIsaSve2) {
        A64EmitPilotSve2(&Buffer, Wide, VectorWidth);
        Prefetch = FALSE;
    } else {
        Prefetch = Prefetch && UseNeon;
        A64EmitPilotBatch(&Buffer,
                          Wide,
                          VectorWidth,
                          UseNeon,
                          Prefetch,
                          DeepPrefetch);
    }
    RawDogEmitU32(&Buffer, 0xD65F03C0u); // ret
    return RawDogFinalizePilotCode(&Buffer, Prefetch, Code);
}


#endif // PH_RAWDOG_X64 / PH_RAWDOG_ARM64

#else

typedef int PhRawDogEmitTranslationUnitNonEmpty;

#endif // PH_HAS_RAWDOG_JIT

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

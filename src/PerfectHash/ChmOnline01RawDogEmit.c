/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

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
#include <unistd.h>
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

#if !defined(PH_WINDOWS)
static SIZE_T RawDogRuntimePageSize = 0;
static ULONG_PTR RawDogExecHintState = 0;
static ULONG RawDogExecHintSlot = 0;
#endif

static
SIZE_T
RawDogQueryRuntimePageSize(
    VOID
    )
{
    SIZE_T PageSize;
#if defined(PH_WINDOWS)
    SYSTEM_INFO SystemInfo;

    GetSystemInfo(&SystemInfo);
    PageSize = (SystemInfo.dwPageSize >= PAGE_SIZE)
        ? (SIZE_T)SystemInfo.dwPageSize
        : (SIZE_T)PAGE_SIZE;
#else
    long SysPage;
    int SavedErrno;

    PageSize = __atomic_load_n(&RawDogRuntimePageSize, __ATOMIC_RELAXED);
    if (PageSize != 0u) {
        return PageSize;
    }

    SavedErrno = errno;
    SysPage = sysconf(_SC_PAGESIZE);
    errno = SavedErrno;
    PageSize = (SysPage >= (long)PAGE_SIZE)
        ? (SIZE_T)SysPage
        : (SIZE_T)PAGE_SIZE;
#endif

    if ((PageSize & (PageSize - 1u)) != 0u) {
        PageSize = (SIZE_T)PAGE_SIZE;
    }

#if !defined(PH_WINDOWS)
    __atomic_store_n(&RawDogRuntimePageSize, PageSize, __ATOMIC_RELAXED);
#endif
    return PageSize;
}

#if !defined(PH_WINDOWS)
static
ULONG_PTR
RawDogProbeExecHintState(
    _In_ SIZE_T RuntimePageSize,
    _In_ SIZE_T Stride
    )
{
    SIZE_T WindowBytes;
    SIZE_T GuardBytes;
    SIZE_T ProbeBytes;
    PVOID Probe;
    ULONG_PTR CompactFlag = 0u;
    ULONG_PTR NewState = 0u;
    int SavedErrno;

    //
    // Probe the kernel VMA allocator for a contiguous unmapped region covering
    // 2049 * Stride bytes plus a 64 MiB guard buffer, immediately unmap the
    // temporary PROT_NONE reservation, and anchor the rotating hint window at
    // Probe + WindowBytes so unhinted allocations near the upper end of the
    // probed range do not immediately overlap the ring.  Under tight RLIMIT_AS
    // caps where the full 2049-slot probe fails, fall back to a 64-slot ring
    // and pack the compact-ring flag into bit 0 of the page-aligned anchor.
    //

    SavedErrno = errno;
    WindowBytes = (SIZE_T)2049u * Stride;
    GuardBytes = (SIZE_T)0x04000000ULL;
    ProbeBytes = WindowBytes + GuardBytes;
    Probe = mmap(NULL,
                 ProbeBytes,
                 PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS,
                 -1,
                 0);
    if (Probe == MAP_FAILED) {
        CompactFlag = 1u;
        WindowBytes = (SIZE_T)65u * Stride;
        GuardBytes = (SIZE_T)0x00400000ULL;
        ProbeBytes = WindowBytes + GuardBytes;
        Probe = mmap(NULL,
                     ProbeBytes,
                     PROT_NONE,
                     MAP_PRIVATE | MAP_ANONYMOUS,
                     -1,
                     0);
    }
    if (Probe != MAP_FAILED) {
        munmap(Probe, ProbeBytes);
        NewState = (((ULONG_PTR)Probe + WindowBytes) &
                    ~(ULONG_PTR)(RuntimePageSize - 1u)) |
                   CompactFlag;
    }
    errno = SavedErrno;
    return NewState;
}

static
PVOID
RawDogAcquireExecHint(
    _In_ SIZE_T RuntimePageSize,
    _In_ SIZE_T AllocSize,
    _Out_ PULONG_PTR ObservedStateOut
    )
{
    SIZE_T Stride;
    SIZE_T Offset;
    ULONG_PTR HintState;
    ULONG_PTR NewState;
    ULONG_PTR Expected;
    ULONG_PTR Anchor;
    ULONG SlotMask;
    ULONG Slot;

    //
    // Rotate non-fixed mmap address hints for kernels smaller than Stride
    // (1..16 pages) across a 2048-slot (or compact 64-slot) ring using a
    // co-prime 17-page stride, cycling PC[15:12] across all 16 page colors
    // of a 16-page L1I/VIPT/BTB index window (64 KiB on 4 KiB pages,
    // 256 KiB on 16 KiB pages, 1 MiB on 64 KiB pages) without overlapping
    // adjacent slots.  Blobs >= 17 pages or offsets that would underflow
    // Anchor - AllocSize omit the hint, and any hint colliding with an
    // existing mapping is safely relocated by the OS (MAP_FIXED is never
    // passed) and triggers an atomic window reprobe.
    //

    *ObservedStateOut = 0u;
    Stride = (SIZE_T)17u * RuntimePageSize;
    if (AllocSize >= Stride) {
        return NULL;
    }

    HintState = __atomic_load_n(&RawDogExecHintState, __ATOMIC_RELAXED);
    if (HintState == 0u) {
        NewState = RawDogProbeExecHintState(RuntimePageSize, Stride);
        if (NewState != 0u) {
            Expected = 0u;
            if (__atomic_compare_exchange_n(&RawDogExecHintState,
                                            &Expected,
                                            NewState,
                                            FALSE,
                                            __ATOMIC_RELAXED,
                                            __ATOMIC_RELAXED)) {
                HintState = NewState;
            } else {
                HintState = Expected;
            }
        }
    }

    *ObservedStateOut = HintState;
    Anchor = HintState & ~(ULONG_PTR)1u;
    if (Anchor == 0u) {
        return NULL;
    }

    SlotMask = ((HintState & 1u) != 0u) ? 63u : 2047u;
    Slot = (__atomic_fetch_add(&RawDogExecHintSlot,
                               1u,
                               __ATOMIC_RELAXED) &
            SlotMask) + 1u;
    Offset = (SIZE_T)Slot * Stride;
    if (Anchor <= Offset + AllocSize) {
        return NULL;
    }

    return (PVOID)(Anchor - Offset);
}

static
VOID
RawDogReprobeExecHintOnMismatch(
    _In_ SIZE_T RuntimePageSize,
    _In_opt_ PVOID HintAddress,
    _In_ ULONG_PTR ObservedState,
    _In_opt_ PVOID ActualAddress
    )
{
    SIZE_T Stride;
    ULONG_PTR NewState;
    ULONG_PTR Expected;

    if (HintAddress == NULL ||
        ActualAddress == NULL ||
        ActualAddress == HintAddress) {
        return;
    }

    Stride = (SIZE_T)17u * RuntimePageSize;
    NewState = RawDogProbeExecHintState(RuntimePageSize, Stride);
    if (NewState != 0u) {
        Expected = ObservedState;
        if (__atomic_compare_exchange_n(&RawDogExecHintState,
                                        &Expected,
                                        NewState,
                                        FALSE,
                                        __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED)) {
            __atomic_store_n(&RawDogExecHintSlot, 0u, __ATOMIC_RELAXED);
        }
    }
}
#endif

//
// The VA hint and the protection and release calls cover the entire
// mapping. Only the entry and the emitted length escape to callers.
//

static
SIZE_T
RawDogMappingSize(
    _In_ SIZE_T Length,
    _In_ SIZE_T RuntimePageSize,
    _In_ SIZE_T Prefix
    )
{
    if (Length > SIZE_MAX - Prefix - (RuntimePageSize - 1u)) {
        return 0;
    }
    return ALIGN_UP(Prefix + Length, RuntimePageSize);
}

_Use_decl_annotations_
VOID
RawDogFreeExecutableBytes(
    PBYTE Entry
    )
{
    PBYTE Base = Entry - RAWDOG_CODE_PREFIX_SIZE(RawDogQueryRuntimePageSize());

    VirtualFree(Base, 0, MEM_RELEASE);
}

_Use_decl_annotations_
HRESULT
RawDogFinalizeExecutableBytes(
    const BYTE *Bytes,
    SIZE_T Length,
    BOOLEAN ReportErrors,
    PBYTE *CodeOut
    )
{
    SIZE_T RuntimePageSize;
    SIZE_T Prefix;
    SIZE_T AllocSize;
    PVOID HintAddress = NULL;
    PBYTE Code;
    PBYTE Entry;
    DWORD OldProtect = 0;
    BOOL Success;
#if !defined(PH_WINDOWS)
    ULONG_PTR ObservedState = 0u;
    int SavedErrno = errno;
    DWORD SavedLastError = GetLastError();
#endif

    if (!ARGUMENT_PRESENT(Bytes) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    *CodeOut = NULL;

    if (Length == 0u) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    RuntimePageSize = RawDogQueryRuntimePageSize();
    Prefix = RAWDOG_CODE_PREFIX_SIZE(RuntimePageSize);
    AllocSize = RawDogMappingSize(Length, RuntimePageSize, Prefix);
    if (!AllocSize) {
        return E_OUTOFMEMORY;
    }

#if !defined(PH_WINDOWS)
    HintAddress = RawDogAcquireExecHint(RuntimePageSize,
                                        AllocSize,
                                        &ObservedState);
#endif

    Code = (PBYTE)VirtualAlloc(HintAddress,
                               AllocSize,
                               MEM_RESERVE | MEM_COMMIT,
                               PAGE_READWRITE);
#if !defined(PH_WINDOWS)
    if (!Code && HintAddress != NULL) {
        Code = (PBYTE)VirtualAlloc(NULL,
                                   AllocSize,
                                   MEM_RESERVE | MEM_COMMIT,
                                   PAGE_READWRITE);
        if (Code != NULL) {
            errno = SavedErrno;
            SetLastError(SavedLastError);
        }
    }
    RawDogReprobeExecHintOnMismatch(RuntimePageSize,
                                    HintAddress,
                                    ObservedState,
                                    Code);
#endif
    if (!Code) {
        if (ReportErrors) {
            SYS_ERROR(VirtualAlloc);
        }
        return E_OUTOFMEMORY;
    }

    Entry = Code + Prefix;
    memcpy(Entry, Bytes, Length);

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
    if (!FlushInstructionCache(GetCurrentProcess(), Entry, Length)) {
        DWORD Error = GetLastError();

        if (ReportErrors) {
            SYS_ERROR(FlushInstructionCache);
        }
        VirtualFree(Code, 0, MEM_RELEASE);
        SetLastError(Error);
        return PH_E_SYSTEM_CALL_FAILED;
    }
#elif defined(__GNUC__) || defined(__clang__)
    __builtin___clear_cache((char *)Entry, (char *)Entry + Length);
#endif

    *CodeOut = Entry;
    return S_OK;
}

static
HRESULT
RawDogFinalizeExecutableCodeEx(
    _In_ const RAWDOG_EMIT_BUFFER *Buf,
    _In_ BOOLEAN ReportErrors,
    _Out_ PBYTE *CodeOut
    )
{
    if (!ARGUMENT_PRESENT(Buf) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    *CodeOut = NULL;

    if (Buf->Overflow || Buf->Length == 0u) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    return RawDogFinalizeExecutableBytes(Buf->Data,
                                         Buf->Length,
                                         ReportErrors,
                                         CodeOut);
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
    Spec->IndexMask = Table->IndexMask;
    Spec->UseAssigned16 = (Table->State.UsingAssigned16 != FALSE);
    Spec->UseFastRange = (Table->State.UsingFastRange != FALSE);
    Spec->UseBipartite = (
        Table->State.UsingBipartite != FALSE ||
        Spec->UseFastRange
    );

    if (Spec->UseBipartite) {
        const uint64_t ElemBytes = Spec->UseAssigned16
            ? sizeof(uint16_t)
            : sizeof(uint32_t);

        Spec->Bank1Vertices = Table->Bank1Elements;
        Spec->Assigned2Base = AssignedBase + Spec->Bank1Vertices * ElemBytes;
    }

    if (Spec->UseFastRange) {
        Spec->Bank2Vertices = Table->Bank2Elements;
        Spec->OmitIndexMask = TRUE;
        Spec->Shift1 = 0;
        Spec->Shift2 = 0;
    } else {
        Spec->HashMask = Table->HashMask;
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

    if ((Spec->HasHashMask && Spec->HasSeed4) ||
        (Spec->UseFastRange && Spec->HasHashMask)) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    return S_OK;
}

//
// A table may be recompiled or released by a different library. Record
// prefix ownership in the code, never by reading before an unknown entry.
// Prefixed Pilot kernels start with two consecutive landing instructions.
// Legacy kernels have only one. Both instructions are no-ops on entry and
// the D32 compatibility stub still fits before the fixed +16 entry.
//

#if defined(PH_RAWDOG_X64)
#define RAWDOG_PILOT_LANDING_PAD 0xFA1E0FF3u // endbr64
#else
#define RAWDOG_PILOT_LANDING_PAD 0xD503245Fu // bti c
#endif

static
VOID
RawDogInitPilotBuffer(
    _Out_ PRAWDOG_EMIT_BUFFER Buffer,
    _Out_writes_(Capacity) PBYTE Storage,
    _In_ SIZE_T Capacity
    )
{
    SIZE_T Prefix = RAWDOG_CODE_PREFIX_SIZE(1u);

    RawDogBufInit(Buffer, Storage, Capacity);
    if (Prefix) {
        RawDogEmitU32(Buffer, RAWDOG_PILOT_LANDING_PAD);
    }
}

//
// Pilot owns the mapping length. On POSIX map the code directly via the
// shared 17-page rotating VA hint ring so that rapid table rebuilds avoid
// recycled-VA BTB/VIPT aliasing without querying CPU topology, initializing
// the compatibility layer's per-library address-to-length index, or writing
// diagnostics when embedding clients probe execute permission. Both mmap and
// munmap align the same byte count to the runtime OS page size. Publish only
// after the writable mapping has become read-only and executable.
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

    if (!ARGUMENT_PRESENT(Buffer) || !ARGUMENT_PRESENT(Out)) {
        return E_POINTER;
    }

    Result = RawDogFinalizeExecutableCodeEx(Buffer, FALSE, &Out->Address);
    if (FAILED(Result)) {
        return Result;
    }
#else
    PBYTE Code;
    PBYTE Entry;
    PVOID HintAddress;
    SIZE_T Size;
    SIZE_T RuntimePageSize;
    SIZE_T Prefix;
    SIZE_T AllocSize;
    ULONG_PTR ObservedState;
    int SavedErrno;
    int Error;

    if (!ARGUMENT_PRESENT(Buffer) || !ARGUMENT_PRESENT(Out)) {
        return E_POINTER;
    }

    Size = Buffer->Length;
    if (Buffer->Overflow || !Size) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }

    RuntimePageSize = RawDogQueryRuntimePageSize();
    Prefix = RAWDOG_CODE_PREFIX_SIZE(RuntimePageSize);
    AllocSize = RawDogMappingSize(Size, RuntimePageSize, Prefix);
    if (!AllocSize) {
        errno = ENOMEM;
        return E_OUTOFMEMORY;
    }
    HintAddress = RawDogAcquireExecHint(RuntimePageSize,
                                        AllocSize,
                                        &ObservedState);

    SavedErrno = errno;
    Code = (PBYTE)mmap(HintAddress,
                       AllocSize,
                       PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS,
                       -1,
                       0);
    if (Code == MAP_FAILED && HintAddress != NULL) {
        Code = (PBYTE)mmap(NULL,
                           AllocSize,
                           PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS,
                           -1,
                           0);
        if (Code != MAP_FAILED) {
            errno = SavedErrno;
        }
    }
    if (Code == MAP_FAILED) {
        return E_OUTOFMEMORY;
    }
    if (!Code) {
        munmap(Code, AllocSize);
        errno = ENOMEM;
        return E_OUTOFMEMORY;
    }

    RawDogReprobeExecHintOnMismatch(RuntimePageSize,
                                    HintAddress,
                                    ObservedState,
                                    Code);

    Entry = Code + Prefix;
    memcpy(Entry, Buffer->Data, Size);
    if (mprotect(Code, AllocSize, PROT_READ | PROT_EXEC) != 0) {
        Error = errno;

        munmap(Code, AllocSize);
        errno = Error;
        return PH_E_SYSTEM_CALL_FAILED;
    }
#if defined(__GNUC__) || defined(__clang__)
    __builtin___clear_cache((char *)Entry, (char *)Entry + Size);
#endif
    Out->Address = Entry;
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
RawDogEmitVectorFixedPtr(
    PCRAWDOG_EMIT_SPEC Spec,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    PBYTE *CodeOut
    )
{
    return RawDogEmitVectorFixedPtrEx(Spec, VectorWidth, Isa, NULL, CodeOut);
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
    return RawDogEmitIndex32BatchEx(Spec, VectorWidth, Isa, NULL, CodeOut);
}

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
    static const ULONG Tag[] = {
        RAWDOG_PILOT_LANDING_PAD,
        RAWDOG_PILOT_LANDING_PAD
    };
    SIZE_T RuntimePageSize;
    SIZE_T Prefix;
    PBYTE Base;
#if !defined(PH_WINDOWS)
    SIZE_T FreeSize;
#endif

    if (Code == NULL || Size == 0u) {
        return;
    }

    RuntimePageSize = RawDogQueryRuntimePageSize();
    Prefix = (Size >= sizeof(Tag) && !memcmp(Code, Tag, sizeof(Tag))) ?
             RuntimePageSize : 0;
    Base = (PBYTE)Code - Prefix;
#if defined(PH_WINDOWS)
    VirtualFree(Base, 0, MEM_RELEASE);
#else
    FreeSize = RawDogMappingSize(Size, RuntimePageSize, Prefix);
    if (FreeSize) {
        munmap(Base, FreeSize);
    }
#endif
}

//
// Keep the read-only coefficients outside JIT mappings. Data reads from
// executable pages can be particularly expensive on Arm. The 256 pilot
// bytes map to the same odd factors as PhPilotCoeff64() in PilotMphfHash.h.
//

#define RAWDOG_PILOT_PRODUCT(Index) (((Index) + 1ULL) * 0x9E3779B97F4A7C15ULL)
#define RAWDOG_PILOT_COEFF(Index)             \
    (((RAWDOG_PILOT_PRODUCT(Index) ^          \
       (RAWDOG_PILOT_PRODUCT(Index) >> 30)) * \
      0xBF58476D1CE4E5B9ULL) | 1ULL)

#define RAWDOG_PILOT_QUARTET(Index)                                  \
    RAWDOG_PILOT_COEFF(Index), RAWDOG_PILOT_COEFF((Index) + 1),      \
    RAWDOG_PILOT_COEFF((Index) + 2), RAWDOG_PILOT_COEFF((Index) + 3)

#define RAWDOG_PILOT_ROW(Index)                                           \
    RAWDOG_PILOT_QUARTET(Index), RAWDOG_PILOT_QUARTET((Index) + 4),       \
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

static
BOOLEAN
RawDogPilotTableless(
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    return Table->Flags.UseAes != 0;
}

#define RAWDOG_PILOT_MULTIPLIER 0x9E3779B97F4A7C15ULL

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

FORCEINLINE
VOID
X64EmitEndbr64(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf
    )
{
    RawDogEmitU8(Buf, 0xF3u);
    RawDogEmitU8(Buf, 0x0Fu);
    RawDogEmitU8(Buf, 0x1Eu);
    RawDogEmitU8(Buf, 0xFAu);
}

static
VOID
X64EmitAlign(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ SIZE_T Alignment
    )
{
    static const BYTE Nop1[] = { 0x90u };
    static const BYTE Nop2[] = { 0x66u, 0x90u };
    static const BYTE Nop3[] = { 0x0Fu, 0x1Fu, 0x00u };
    static const BYTE Nop4[] = { 0x0Fu, 0x1Fu, 0x40u, 0x00u };
    static const BYTE Nop5[] = { 0x0Fu, 0x1Fu, 0x44u, 0x00u, 0x00u };
    static const BYTE Nop6[] = { 0x66u, 0x0Fu, 0x1Fu, 0x44u, 0x00u, 0x00u };
    static const BYTE Nop7[] = {
        0x0Fu, 0x1Fu, 0x80u, 0x00u, 0x00u, 0x00u, 0x00u
    };
    static const BYTE Nop8[] = {
        0x0Fu, 0x1Fu, 0x84u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u
    };
    static const BYTE Nop9[] = {
        0x66u, 0x0Fu, 0x1Fu, 0x84u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u
    };
    SIZE_T Remainder;
    SIZE_T Pad;

    if (Alignment <= 1u || Buf->Overflow) {
        return;
    }

    Remainder = Buf->Length & (Alignment - 1u);
    if (Remainder == 0u) {
        return;
    }

    Pad = Alignment - Remainder;
    while (Pad >= 9u) {
        RawDogEmitBytes(Buf, Nop9, sizeof(Nop9));
        Pad -= 9u;
    }
    switch (Pad) {
        case 8u:
            RawDogEmitBytes(Buf, Nop8, sizeof(Nop8));
            break;
        case 7u:
            RawDogEmitBytes(Buf, Nop7, sizeof(Nop7));
            break;
        case 6u:
            RawDogEmitBytes(Buf, Nop6, sizeof(Nop6));
            break;
        case 5u:
            RawDogEmitBytes(Buf, Nop5, sizeof(Nop5));
            break;
        case 4u:
            RawDogEmitBytes(Buf, Nop4, sizeof(Nop4));
            break;
        case 3u:
            RawDogEmitBytes(Buf, Nop3, sizeof(Nop3));
            break;
        case 2u:
            RawDogEmitBytes(Buf, Nop2, sizeof(Nop2));
            break;
        case 1u:
            RawDogEmitBytes(Buf, Nop1, sizeof(Nop1));
            break;
        default:
            break;
    }
}

FORCEINLINE
VOID
X64ResolveBase2Addressing(
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ BOOLEAN PreferDedicatedBase2,
    _Out_ PBOOLEAN NeedsDedicatedBase2,
    _Out_ PBOOLEAN UseDisp32ForV2,
    _Out_ PULONG Disp32Out
    )
{
    LONGLONG Delta;

    Delta = (LONGLONG)Spec->Assigned2Base - (LONGLONG)Spec->AssignedBase;
    if (!Spec->UseBipartite || Delta == 0) {
        *NeedsDedicatedBase2 = FALSE;
        *UseDisp32ForV2 = FALSE;
        *Disp32Out = 0u;
    } else if (!PreferDedicatedBase2 &&
               Delta >= INT32_MIN &&
               Delta <= INT32_MAX) {
        *NeedsDedicatedBase2 = FALSE;
        *UseDisp32ForV2 = TRUE;
        *Disp32Out = (ULONG)(LONG)Delta;
    } else {
        *NeedsDedicatedBase2 = TRUE;
        *UseDisp32ForV2 = FALSE;
        *Disp32Out = 0u;
    }
}

FORCEINLINE
VOID
X64EmitLoadTableElem32ToReg(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstReg,
    _In_ ULONG BaseReg,
    _In_ ULONG IndexReg,
    _In_ BOOLEAN HasDisp32,
    _In_ ULONG Disp32,
    _In_ BOOLEAN UseAssigned16
    )
{
    BYTE Rex;
    BYTE Mod;

    Rex = (BYTE)((((DstReg >> 3) & 1u) << 2) |
                 (((IndexReg >> 3) & 1u) << 1) |
                 ((BaseReg >> 3) & 1u));
    Mod = HasDisp32 ? 0x80u : 0x00u;

    if (Rex != 0u) {
        RawDogEmitU8(Buf, (BYTE)(0x40u | Rex));
    }
    if (UseAssigned16) {
        RawDogEmitU8(Buf, 0x0Fu);
        RawDogEmitU8(Buf, 0xB7u);
    } else {
        RawDogEmitU8(Buf, 0x8Bu);
    }
    RawDogEmitU8(Buf, (BYTE)(Mod | ((DstReg & 7u) << 3) | 0x04u));
    RawDogEmitU8(Buf,
                 (BYTE)(((UseAssigned16 ? 1u : 2u) << 6) |
                        ((IndexReg & 7u) << 3) |
                        (BaseReg & 7u)));
    if (HasDisp32) {
        RawDogEmitU32(Buf, Disp32);
    }
}

FORCEINLINE
VOID
X64EmitAddReg32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Dst,
    _In_ ULONG Src
    )
{
    BYTE Rex;

    Rex = (BYTE)((((Src >> 3) & 1u) << 2) | ((Dst >> 3) & 1u));
    if (Rex != 0u) {
        RawDogEmitU8(Buf, (BYTE)(0x40u | Rex));
    }
    RawDogEmitU8(Buf, 0x01u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((Src & 7u) << 3) | (Dst & 7u)));
}

FORCEINLINE
VOID
X64EmitMovzxReg32Low16(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Reg
    )
{
    BYTE Rex;

    Rex = (BYTE)((((Reg >> 3) & 1u) << 2) | ((Reg >> 3) & 1u));
    if (Rex != 0u) {
        RawDogEmitU8(Buf, (BYTE)(0x40u | Rex));
    }
    RawDogEmitU8(Buf, 0x0Fu);
    RawDogEmitU8(Buf, 0xB7u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((Reg & 7u) << 3) | (Reg & 7u)));
}

static
VOID
X64EmitFinalizeCombinedReg(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG Reg
    )
{
    if (!Spec->OmitIndexMask) {
        if (Spec->IndexMask != 0xFFFFFFFFu) {
            X64EmitAndReg32Imm32(Buf, Reg, Spec->IndexMask);
        }
    } else if (Spec->UseAssigned16) {
        X64EmitMovzxReg32Low16(Buf, Reg);
    }
}

static
VOID
X64EmitLookupAndCombineRegs(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG V1Reg,
    _In_ ULONG V2Reg,
    _In_ ULONG Base2Reg,
    _In_ BOOLEAN UseDisp32ForV2,
    _In_ ULONG Disp32
    )
{
    //
    // Issue the cold/secondary Bank 2 (V2Reg) load first and the primary Bank 1
    // (V1Reg) load as an independent MOV on the second AGU so Bank 2 misses
    // enter a Miss Address Buffer (MAB/MSHR) ahead of L1/L2-hot Bank 1 hits
    // without a load-op-add dependency chain.
    //

    X64EmitLoadTableElem32ToReg(Buf,
                                V2Reg,
                                Base2Reg,
                                V2Reg,
                                UseDisp32ForV2,
                                Disp32,
                                Spec->UseAssigned16);
    X64EmitLoadTableElem32ToReg(Buf,
                                V1Reg,
                                X64_R10,
                                V1Reg,
                                FALSE,
                                0u,
                                Spec->UseAssigned16);
    X64EmitAddReg32(Buf, V1Reg, V2Reg);
    X64EmitFinalizeCombinedReg(Buf, Spec, V1Reg);
}

FORCEINLINE
VOID
X64EmitImulReg64Imm32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Dst,
    _In_ ULONG Src,
    _In_ ULONG Imm32
    )
{
    BYTE Rex;

    Rex = (BYTE)(0x48u | (((Dst >> 3) & 1u) << 2) | ((Src >> 3) & 1u));
    RawDogEmitU8(Buf, Rex);
    RawDogEmitU8(Buf, 0x69u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((Dst & 7u) << 3) | (Src & 7u)));
    RawDogEmitU32(Buf, Imm32);
}

FORCEINLINE
VOID
X64EmitImulReg64Reg64(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Dst,
    _In_ ULONG Src
    )
{
    BYTE Rex;

    Rex = (BYTE)(0x48u | (((Dst >> 3) & 1u) << 2) | ((Src >> 3) & 1u));
    RawDogEmitU8(Buf, Rex);
    RawDogEmitU8(Buf, 0x0Fu);
    RawDogEmitU8(Buf, 0xAFu);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((Dst & 7u) << 3) | (Src & 7u)));
}

FORCEINLINE
VOID
X64EmitShrReg64Imm8(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Reg,
    _In_ ULONG Count
    )
{
    BYTE Rex;

    Rex = (BYTE)(0x48u | ((Reg >> 3) & 1u));
    RawDogEmitU8(Buf, Rex);
    RawDogEmitU8(Buf, 0xC1u);
    RawDogEmitU8(Buf, (BYTE)(0xE8u | (Reg & 7u)));
    RawDogEmitU8(Buf, (BYTE)Count);
}

//
// IMUL sign-extends its immediate.  Materialize larger unsigned ranges in a
// zero-extended scratch register, independently for each bank.
//

FORCEINLINE
VOID
X64EmitMultiplyByRange(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Reg,
    _In_ ULONG Range,
    _In_ ULONG ScratchReg
    )
{
    if (Range <= 0x7FFFFFFFu) {
        X64EmitImulReg64Imm32(Buf, Reg, Reg, Range);
    } else {
        if (ScratchReg >= 8u) {
            RawDogEmitU8(Buf, 0x41u);
        }
        RawDogEmitU8(Buf, (BYTE)(0xB8u + (ScratchReg & 7u)));
        RawDogEmitU32(Buf, Range);
        X64EmitImulReg64Reg64(Buf, Reg, ScratchReg);
    }
}

//
// Emits scalar hash computation of Key (in KeyReg, may equal V1Reg) producing
// Vertex1 in V1Reg and Vertex2 in V2Reg. Computes V2Reg first so
// KeyReg == V1Reg is never overwritten before V2Reg reads it.
//
static
VOID
X64EmitScalarVerticesToRegs(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG KeyReg,
    _In_ ULONG V1Reg,
    _In_ ULONG V2Reg,
    _In_ ULONG ScratchReg
    )
{
    if (Spec->HasPreXorShift) {
        X64EmitMovReg32(Buf, V2Reg, KeyReg);
        X64EmitMovReg32(Buf, ScratchReg, V2Reg);
        X64EmitShrReg32Imm8(Buf, ScratchReg, Spec->Rot2);
        X64EmitXorReg32(Buf, V2Reg, ScratchReg);
        X64EmitImulReg32Imm32(Buf, V2Reg, V2Reg, Spec->Seed2);

        X64EmitMovReg32(Buf, V1Reg, KeyReg);
        X64EmitMovReg32(Buf, ScratchReg, V1Reg);
        X64EmitShrReg32Imm8(Buf, ScratchReg, Spec->Rot1);
        X64EmitXorReg32(Buf, V1Reg, ScratchReg);
        X64EmitImulReg32Imm32(Buf, V1Reg, V1Reg, Spec->Seed1);
    } else {
        X64EmitImulReg32Imm32(Buf, V2Reg, KeyReg, Spec->Seed2);
        X64EmitImulReg32Imm32(Buf, V1Reg, KeyReg, Spec->Seed1);

        if (Spec->HasRot2) {
            X64EmitRorReg32Imm8(Buf, V2Reg, Spec->Rot2);
        } else if (Spec->HasPostXorShift) {
            X64EmitMovReg32(Buf, ScratchReg, V2Reg);
            X64EmitShrReg32Imm8(Buf, ScratchReg, Spec->Rot2);
            X64EmitXorReg32(Buf, V2Reg, ScratchReg);
        }
        if (Spec->HasRot1) {
            X64EmitRorReg32Imm8(Buf, V1Reg, Spec->Rot1);
        } else if (Spec->HasPostXorShift) {
            X64EmitMovReg32(Buf, ScratchReg, V1Reg);
            X64EmitShrReg32Imm8(Buf, ScratchReg, Spec->Rot1);
            X64EmitXorReg32(Buf, V1Reg, ScratchReg);
        }

        if (Spec->HasSeed5) {
            X64EmitImulReg32Imm32(Buf, V2Reg, V2Reg, Spec->Seed5);
        }
        if (Spec->HasSeed4) {
            X64EmitImulReg32Imm32(Buf, V1Reg, V1Reg, Spec->Seed4);
        }
    }

    X64EmitShrReg32Imm8(Buf, V2Reg, Spec->Shift2);
    X64EmitShrReg32Imm8(Buf, V1Reg, Spec->Shift1);
    if (Spec->HasHashMask) {
        X64EmitAndReg32Imm32(Buf, V2Reg, Spec->HashMask);
        X64EmitAndReg32Imm32(Buf, V1Reg, Spec->HashMask);
    }

    if (Spec->UseFastRange) {
        X64EmitMultiplyByRange(Buf, V2Reg, Spec->Bank2Vertices, ScratchReg);
        X64EmitMultiplyByRange(Buf, V1Reg, Spec->Bank1Vertices, ScratchReg);
        X64EmitShrReg64Imm8(Buf, V2Reg, 32u);
        X64EmitShrReg64Imm8(Buf, V1Reg, 32u);
    }
}

// ---------------------------------------------------------------------------
// VEX (AVX / AVX2) and EVEX (AVX-512) Vector Helpers (vec0..vec10)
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

#ifdef PH_WINDOWS
static
VOID
X64EmitVecStoreToRspOffset(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG SrcVec,
    _In_ ULONG DispBytes
    )
{
    X64EmitVex3(Buf, 1u, 0u, 0u, 0u, 2u, SrcVec, X64_RSP);
    RawDogEmitU8(Buf, 0x7Fu);
    if (DispBytes == 0u) {
        RawDogEmitU8(Buf, (BYTE)(0x04u | ((SrcVec & 7u) << 3)));
        RawDogEmitU8(Buf, 0x24u);
    } else {
        RawDogEmitU8(Buf, (BYTE)(0x84u | ((SrcVec & 7u) << 3)));
        RawDogEmitU8(Buf, 0x24u);
        RawDogEmitU32(Buf, DispBytes);
    }
}

static
VOID
X64EmitVecLoadFromRspOffset(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG DispBytes
    )
{
    X64EmitVex3(Buf, 1u, 0u, 0u, 0u, 2u, DstVec, X64_RSP);
    RawDogEmitU8(Buf, 0x6Fu);
    if (DispBytes == 0u) {
        RawDogEmitU8(Buf, (BYTE)(0x04u | ((DstVec & 7u) << 3)));
        RawDogEmitU8(Buf, 0x24u);
    } else {
        RawDogEmitU8(Buf, (BYTE)(0x84u | ((DstVec & 7u) << 3)));
        RawDogEmitU8(Buf, 0x24u);
        RawDogEmitU32(Buf, DispBytes);
    }
}
#endif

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
        if (DstVec != SrcVec) {
            X64EmitVecOr(Buf, DstVec, SrcVec, SrcVec, VectorWidth);
        }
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
        if (DstVec != SrcVec) {
            X64EmitVecOr(Buf, DstVec, SrcVec, SrcVec, VectorWidth);
        }
        return;
    }
    if (VectorWidth == 16) {
        X64EmitEvex512(Buf, 1u, 0u, DstVec, 1u, 6u, SrcVec);
    } else {
        ULONG LBit = (VectorWidth == 8) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, DstVec, LBit, 1u, 6u, SrcVec);
    }
    RawDogEmitU8(Buf, 0x72u);
    RawDogEmitU8(Buf, (BYTE)(0xF0u | (SrcVec & 7u))); // ModRM /6
    RawDogEmitU8(Buf, (BYTE)Shift);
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
// 4, 8, or 16 lanes using ScratchVec and single-instruction lane blend
// (vpblendw on AVX1, vpblendd on AVX2, vpblendmd{k1} on AVX-512F).
//
static
VOID
X64EmitVecFastRange32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG VecReg,
    _In_ ULONG RangeVec,
    _In_ ULONG ScratchVec,
    _In_ ULONG VectorWidth,
    _In_ BOOLEAN UseAvx2ForX4
    )
{
    BYTE RInv;
    BYTE XInv;
    BYTE BInv;
    ULONG LBit;

    // Odd lanes -> ScratchVec[63:32]; Even lanes -> VecReg[31:0].
    X64EmitVecSrli64(Buf, ScratchVec, VecReg, 32u, VectorWidth);
    X64EmitVecMulUdq(Buf, VecReg, VecReg, RangeVec, VectorWidth);
    X64EmitVecMulUdq(Buf, ScratchVec, ScratchVec, RangeVec, VectorWidth);
    X64EmitVecSrli64(Buf, VecReg, VecReg, 32u, VectorWidth);

    if (VectorWidth == 16u) {
        // vpblendmd zmm_VecReg {k1}, zmm_VecReg, zmm_ScratchVec
        RInv = (BYTE)(~((VecReg >> 3) & 1u) & 1u);
        XInv = 1u;
        BInv = (BYTE)(~((ScratchVec >> 3) & 1u) & 1u);
        RawDogEmitU8(Buf, 0x62u);
        RawDogEmitU8(
            Buf,
            (BYTE)((RInv << 7) | (XInv << 6) | (BInv << 5) | 0x12u)
        );
        RawDogEmitU8(Buf, (BYTE)((((~VecReg) & 0xFu) << 3) | 0x05u));
        RawDogEmitU8(Buf, 0x49u); // L'L = 10 (512-bit), V' = 1, k1 mask
        RawDogEmitU8(Buf, 0x64u);
        RawDogEmitU8(
            Buf,
            (BYTE)(0xC0u | ((VecReg & 7u) << 3) | (ScratchVec & 7u))
        );
    } else if (VectorWidth == 8u || UseAvx2ForX4) {
        // vpblendd VecReg, VecReg, ScratchVec, 0xAA/0x0A
        LBit = (VectorWidth == 8u) ? 1u : 0u;
        X64EmitVex3(Buf, 3u, 0u, VecReg, LBit, 1u, VecReg, ScratchVec);
        RawDogEmitU8(Buf, 0x02u);
        RawDogEmitU8(
            Buf,
            (BYTE)(0xC0u | ((VecReg & 7u) << 3) | (ScratchVec & 7u))
        );
        RawDogEmitU8(Buf, (BYTE)((VectorWidth == 8u) ? 0xAAu : 0x0Au));
    } else {
        // Pure AVX1: vpblendw xmm_VecReg, xmm_VecReg, xmm_ScratchVec, 0xCC
        X64EmitVex3(Buf, 3u, 0u, VecReg, 0u, 1u, VecReg, ScratchVec);
        RawDogEmitU8(Buf, 0x0Eu);
        RawDogEmitU8(
            Buf,
            (BYTE)(0xC0u | ((VecReg & 7u) << 3) | (ScratchVec & 7u))
        );
        RawDogEmitU8(Buf, 0xCCu);
    }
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
    ULONG LBit;

    if (VectorWidth == 16u) {
        X64EmitEvex512(Buf, 1u, 0u, Src1Vec, 1u, DstVec, Src2Vec);
    } else {
        LBit = (VectorWidth == 8u) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, Src1Vec, LBit, 1u, DstVec, Src2Vec);
    }
    RawDogEmitU8(Buf, 0xDBu);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstVec & 7u) << 3) | (Src2Vec & 7u)));
}

static
VOID
X64EmitVecAdd32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG Src1Vec,
    _In_ ULONG Src2Vec,
    _In_ ULONG VectorWidth
    )
{
    ULONG LBit;

    if (VectorWidth == 16u) {
        X64EmitEvex512(Buf, 1u, 0u, Src1Vec, 1u, DstVec, Src2Vec);
    } else {
        LBit = (VectorWidth == 8u) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, Src1Vec, LBit, 1u, DstVec, Src2Vec);
    }
    RawDogEmitU8(Buf, 0xFEu);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstVec & 7u) << 3) | (Src2Vec & 7u)));
}

FORCEINLINE
VOID
X64EmitVecAdd16Xmm(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstXmm,
    _In_ ULONG Src1Xmm,
    _In_ ULONG Src2Xmm
    )
{
    X64EmitVex3(Buf, 1u, 0u, Src1Xmm, 0u, 1u, DstXmm, Src2Xmm);
    RawDogEmitU8(Buf, 0xFDu);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstXmm & 7u) << 3) | (Src2Xmm & 7u)));
}

static
VOID
X64EmitVecPmovzxwd(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstVec,
    _In_ ULONG SrcVec,
    _In_ ULONG VectorWidth
    )
{
    ULONG LBit;

    if (VectorWidth == 16u) {
        X64EmitEvex512(Buf, 2u, 0u, 0u, 1u, DstVec, SrcVec);
    } else {
        LBit = (VectorWidth == 8u) ? 1u : 0u;
        X64EmitVex3(Buf, 2u, 0u, 0u, LBit, 1u, DstVec, SrcVec);
    }
    RawDogEmitU8(Buf, 0x33u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstVec & 7u) << 3) | (SrcVec & 7u)));
}

FORCEINLINE
VOID
X64EmitExtractF128Hi(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstXmm,
    _In_ ULONG SrcYmm
    )
{
    X64EmitVex3(Buf, 3u, 0u, 0u, 1u, 1u, SrcYmm, DstXmm);
    RawDogEmitU8(Buf, 0x19u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((SrcYmm & 7u) << 3) | (DstXmm & 7u)));
    RawDogEmitU8(Buf, 0x01u);
}

FORCEINLINE
VOID
X64EmitInsertF128Hi(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstYmm,
    _In_ ULONG Src1Ymm,
    _In_ ULONG Src2Xmm
    )
{
    X64EmitVex3(Buf, 3u, 0u, Src1Ymm, 1u, 1u, DstYmm, Src2Xmm);
    RawDogEmitU8(Buf, 0x18u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstYmm & 7u) << 3) | (Src2Xmm & 7u)));
    RawDogEmitU8(Buf, 0x01u);
}

FORCEINLINE
VOID
X64EmitExtractI32x4(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstXmm,
    _In_ ULONG SrcZmm,
    _In_ ULONG Imm8
    )
{
    X64EmitEvex512(Buf, 3u, 0u, 0u, 1u, SrcZmm, DstXmm);
    RawDogEmitU8(Buf, 0x39u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((SrcZmm & 7u) << 3) | (DstXmm & 7u)));
    RawDogEmitU8(Buf, (BYTE)Imm8);
}

FORCEINLINE
VOID
X64EmitInsertI32x4(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstZmm,
    _In_ ULONG Src1Zmm,
    _In_ ULONG Src2Xmm,
    _In_ ULONG Imm8
    )
{
    X64EmitEvex512(Buf, 3u, 0u, Src1Zmm, 1u, DstZmm, Src2Xmm);
    RawDogEmitU8(Buf, 0x38u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstZmm & 7u) << 3) | (Src2Xmm & 7u)));
    RawDogEmitU8(Buf, (BYTE)Imm8);
}

static
VOID
X64EmitVecStoreToR9Disp(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG SrcVec,
    _In_ ULONG DispBytes,
    _In_ ULONG VectorWidth
    )
{
    ULONG LBit;

    if (VectorWidth == 16u) {
        X64EmitEvex512(Buf, 1u, 0u, 0u, 2u, SrcVec, X64_R9);
        RawDogEmitU8(Buf, 0x7Fu);
        if (DispBytes == 0u) {
            RawDogEmitU8(Buf, (BYTE)(((SrcVec & 7u) << 3) | (X64_R9 & 7u)));
        } else {
            RawDogEmitU8(
                Buf,
                (BYTE)(0x80u | ((SrcVec & 7u) << 3) | (X64_R9 & 7u))
            );
            RawDogEmitU32(Buf, DispBytes);
        }
    } else {
        LBit = (VectorWidth == 8u) ? 1u : 0u;
        X64EmitVex3(Buf, 1u, 0u, 0u, LBit, 2u, SrcVec, X64_R9);
        RawDogEmitU8(Buf, 0x7Fu);
        if (DispBytes == 0u) {
            RawDogEmitU8(Buf, (BYTE)(((SrcVec & 7u) << 3) | (X64_R9 & 7u)));
        } else if (DispBytes <= 127u) {
            RawDogEmitU8(
                Buf,
                (BYTE)(0x40u | ((SrcVec & 7u) << 3) | (X64_R9 & 7u))
            );
            RawDogEmitU8(Buf, (BYTE)DispBytes);
        } else {
            RawDogEmitU8(
                Buf,
                (BYTE)(0x80u | ((SrcVec & 7u) << 3) | (X64_R9 & 7u))
            );
            RawDogEmitU32(Buf, DispBytes);
        }
    }
}

//
// Extracts 4 uint32 indices from SrcXmm (consumed in place) into 64-bit
// zero-extended GPRs:
//   RCX = lane 0, RAX = lane 1, RSI = lane 2, RDX = lane 3.
// Uses only 1 vector shuffle uop (vpshufd 0x4E) + 2 vmovq transfers.
//
static
VOID
X64EmitExtract4LanesToGprs(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG SrcXmm
    )
{
    // vmovq rax, SrcXmm
    X64EmitVex3(Buf, 1u, 1u, 0u, 0u, 1u, SrcXmm, X64_RAX);
    RawDogEmitU8(Buf, 0x7Eu);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((SrcXmm & 7u) << 3) | X64_RAX));

    // vpshufd SrcXmm, SrcXmm, 0x4E
    X64EmitVex3(Buf, 1u, 0u, 0u, 0u, 1u, SrcXmm, SrcXmm);
    RawDogEmitU8(Buf, 0x70u);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((SrcXmm & 7u) << 3) | (SrcXmm & 7u)));
    RawDogEmitU8(Buf, 0x4Eu);

    // mov ecx, eax; shr rax, 32
    RawDogEmitU8(Buf, 0x89u);
    RawDogEmitU8(Buf, 0xC1u);
    X64EmitShrReg64Imm8(Buf, X64_RAX, 32u);

    // vmovq rdx, SrcXmm
    X64EmitVex3(Buf, 1u, 1u, 0u, 0u, 1u, SrcXmm, X64_RDX);
    RawDogEmitU8(Buf, 0x7Eu);
    RawDogEmitU8(Buf, (BYTE)(0xC0u | ((SrcXmm & 7u) << 3) | X64_RDX));

    // mov esi, edx; shr rdx, 32
    RawDogEmitU8(Buf, 0x89u);
    RawDogEmitU8(Buf, 0xD6u);
    X64EmitShrReg64Imm8(Buf, X64_RDX, 32u);
}

FORCEINLINE
VOID
X64EmitVpinsrwMem(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstXmm,
    _In_ ULONG BaseReg,
    _In_ ULONG IndexReg,
    _In_ BOOLEAN HasDisp32,
    _In_ ULONG Disp32,
    _In_ ULONG WordLane
    )
{
    BYTE Mod;

    Mod = HasDisp32 ? 0x80u : 0x00u;
    X64EmitVex3(Buf, 1u, 0u, DstXmm, 0u, 1u, DstXmm, BaseReg);
    RawDogEmitU8(Buf, 0xC4u);
    RawDogEmitU8(Buf, (BYTE)(Mod | ((DstXmm & 7u) << 3) | 0x04u));
    RawDogEmitU8(
        Buf,
        (BYTE)((1u << 6) | ((IndexReg & 7u) << 3) | (BaseReg & 7u))
    );
    if (HasDisp32) {
        RawDogEmitU32(Buf, Disp32);
    }
    RawDogEmitU8(Buf, (BYTE)WordLane);
}

static
VOID
X64EmitGather4WordsToXmm(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstXmm,
    _In_ ULONG IdxXmm,
    _In_ ULONG BaseReg,
    _In_ BOOLEAN HasDisp32,
    _In_ ULONG Disp32,
    _In_ ULONG BaseWordLane
    )
{
    X64EmitExtract4LanesToGprs(Buf, IdxXmm);

    if (BaseWordLane == 0u) {
        X64EmitLoadTableElem32ToReg(Buf,
                                    X64_RCX,
                                    BaseReg,
                                    X64_RCX,
                                    HasDisp32,
                                    Disp32,
                                    TRUE);
        X64EmitVex3(Buf, 1u, 0u, 0u, 0u, 1u, DstXmm, X64_RCX);
        RawDogEmitU8(Buf, 0x6Eu);
        RawDogEmitU8(Buf, (BYTE)(0xC0u | ((DstXmm & 7u) << 3) | X64_RCX));
    } else {
        X64EmitVpinsrwMem(Buf,
                          DstXmm,
                          BaseReg,
                          X64_RCX,
                          HasDisp32,
                          Disp32,
                          BaseWordLane);
    }

    X64EmitVpinsrwMem(Buf,
                      DstXmm,
                      BaseReg,
                      X64_RAX,
                      HasDisp32,
                      Disp32,
                      BaseWordLane + 1u);
    X64EmitVpinsrwMem(Buf,
                      DstXmm,
                      BaseReg,
                      X64_RSI,
                      HasDisp32,
                      Disp32,
                      BaseWordLane + 2u);
    X64EmitVpinsrwMem(Buf,
                      DstXmm,
                      BaseReg,
                      X64_RDX,
                      HasDisp32,
                      Disp32,
                      BaseWordLane + 3u);
}

static
VOID
X64EmitGather4DwordsToXmm(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG DstXmm,
    _In_ ULONG IdxXmm,
    _In_ ULONG BaseReg,
    _In_ BOOLEAN HasDisp32,
    _In_ ULONG Disp32
    )
{
    static const ULONG Gprs[3] = { X64_RAX, X64_RSI, X64_RDX };
    BYTE Mod;
    ULONG Step;

    Mod = HasDisp32 ? 0x80u : 0x00u;
    X64EmitExtract4LanesToGprs(Buf, IdxXmm);

    // vmovd DstXmm, dword ptr [BaseReg + rcx*4 (+ disp32)]
    X64EmitVex3(Buf, 1u, 0u, 0u, 0u, 1u, DstXmm, BaseReg);
    RawDogEmitU8(Buf, 0x6Eu);
    RawDogEmitU8(Buf, (BYTE)(Mod | ((DstXmm & 7u) << 3) | 0x04u));
    RawDogEmitU8(Buf, (BYTE)((2u << 6) | (X64_RCX << 3) | (BaseReg & 7u)));
    if (HasDisp32) {
        RawDogEmitU32(Buf, Disp32);
    }

    for (Step = 0u; Step < 3u; Step++) {
        X64EmitVex3(Buf, 3u, 0u, DstXmm, 0u, 1u, DstXmm, BaseReg);
        RawDogEmitU8(Buf, 0x22u);
        RawDogEmitU8(Buf, (BYTE)(Mod | ((DstXmm & 7u) << 3) | 0x04u));
        RawDogEmitU8(Buf,
                     (BYTE)((2u << 6) |
                            ((Gprs[Step] & 7u) << 3) |
                            (BaseReg & 7u)));
        if (HasDisp32) {
            RawDogEmitU32(Buf, Disp32);
        }
        RawDogEmitU8(Buf, (BYTE)(Step + 1u));
    }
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
    if (Rot == 0u) {
        return;
    }

    if (VectorWidth == 16u) {
        // AVX-512 native immediate rotate right: vprord zmm, zmm, imm8
        X64EmitEvex512(Buf, 1u, 0u, VecReg, 1u, 0u, VecReg);
        RawDogEmitU8(Buf, 0x72u);
        RawDogEmitU8(Buf, (BYTE)(0xC0u | (VecReg & 7u)));
        RawDogEmitU8(Buf, (BYTE)Rot);
        return;
    }

    X64EmitVecSrli32(Buf, ScratchVec, VecReg, Rot, VectorWidth);
    X64EmitVecSlli32(Buf, VecReg, VecReg, 32u - Rot, VectorWidth);
    X64EmitVecOr(Buf, VecReg, ScratchVec, VecReg, VectorWidth);
}

static
VOID
X64EmitStoreReg32ToR9Disp(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG SrcReg,
    _In_ ULONG DispBytes
    )
{
    BYTE Rex;

    Rex = (BYTE)(0x41u | (((SrcReg >> 3) & 1u) << 2));
    RawDogEmitU8(Buf, Rex);
    RawDogEmitU8(Buf, 0x89u);
    if (DispBytes == 0u) {
        RawDogEmitU8(Buf, (BYTE)(((SrcReg & 7u) << 3) | 0x01u));
    } else if (DispBytes <= 127u) {
        RawDogEmitU8(Buf, (BYTE)(0x41u | ((SrcReg & 7u) << 3)));
        RawDogEmitU8(Buf, (BYTE)DispBytes);
    } else {
        RawDogEmitU8(Buf, (BYTE)(0x81u | ((SrcReg & 7u) << 3)));
        RawDogEmitU32(Buf, DispBytes);
    }
}

//
// Reuse vec7 for equal banks.  FastRange never needs a hash mask, leaving
// vec5 free unless Seed4 occupies it.  AVX-512 gathers use vec8 and vec9.
//

FORCEINLINE
ULONG
X64Bank2RangeVec(
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG SimdWidth
    )
{
    if (Spec->Bank2Vertices == Spec->Bank1Vertices) {
        return 7u;
    }
    if (!Spec->HasSeed4) {
        return 5u;
    }
    return (SimdWidth == 16u) ? 10u : 8u;
}

//
// Emits one in-register SIMD sub-chunk of SimdWidth (4, 8, or 16) at
// BaseDispBytes from R8/R9 without touching RSP, issuing cold/secondary Bank 2
// loads ahead of primary Bank 1 loads:
//   R8 = Keys, R9 = Outputs, R10 = AssignedBase, RDI = Assigned2Base
//   vec3 = Seed1, vec4 = Seed2, vec5 = HashMask or Seed4, vec6 = Seed5
//   vec7 = Bank1Vertices (if UseFastRange) or IndexMask (if !OmitIndexMask)
//
static
VOID
X64EmitVectorSubChunkBody(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG SimdWidth,
    _In_ ULONG BaseDispBytes,
    _In_ BOOLEAN UseAvx2ForX4,
    _In_ ULONG Base2Reg,
    _In_ BOOLEAN UseDisp32ForV2,
    _In_ ULONG Disp32
    )
{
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
        ULONG Range2 = X64Bank2RangeVec(Spec, SimdWidth);

        X64EmitVecFastRange32(Buf, 1u, 7u, 0u, SimdWidth, UseAvx2ForX4);
        X64EmitVecFastRange32(Buf, 2u, Range2, 0u, SimdWidth, UseAvx2ForX4);
    }

    if (SimdWidth == 4u) {
        if (Spec->UseAssigned16) {
            X64EmitGather4WordsToXmm(Buf,
                                     0u,
                                     2u,
                                     Base2Reg,
                                     UseDisp32ForV2,
                                     Disp32,
                                     0u);
            X64EmitGather4WordsToXmm(Buf, 1u, 1u, X64_R10, FALSE, 0u, 0u);
            if (Spec->OmitIndexMask) {
                X64EmitVecAdd16Xmm(Buf, 0u, 0u, 1u);
                X64EmitVecPmovzxwd(Buf, 0u, 0u, 4u);
            } else {
                X64EmitVecPmovzxwd(Buf, 0u, 0u, 4u);
                X64EmitVecPmovzxwd(Buf, 1u, 1u, 4u);
                X64EmitVecAdd32(Buf, 0u, 0u, 1u, 4u);
                if (Spec->IndexMask != 0xFFFFFFFFu) {
                    X64EmitVecAnd32(Buf, 0u, 0u, 7u, 4u);
                }
            }
        } else {
            X64EmitGather4DwordsToXmm(Buf,
                                      0u,
                                      2u,
                                      Base2Reg,
                                      UseDisp32ForV2,
                                      Disp32);
            X64EmitGather4DwordsToXmm(Buf, 1u, 1u, X64_R10, FALSE, 0u);
            X64EmitVecAdd32(Buf, 0u, 0u, 1u, 4u);
            if (!Spec->OmitIndexMask && Spec->IndexMask != 0xFFFFFFFFu) {
                X64EmitVecAnd32(Buf, 0u, 0u, 7u, 4u);
            }
        }
        X64EmitVecStoreToR9Disp(Buf, 0u, BaseDispBytes, 4u);
        return;
    }

    if (SimdWidth == 8u) {
        if (Spec->UseAssigned16) {
            X64EmitExtractF128Hi(Buf, 0u, 2u);
            X64EmitGather4WordsToXmm(Buf,
                                     2u,
                                     2u,
                                     Base2Reg,
                                     UseDisp32ForV2,
                                     Disp32,
                                     0u);
            X64EmitGather4WordsToXmm(Buf,
                                     2u,
                                     0u,
                                     Base2Reg,
                                     UseDisp32ForV2,
                                     Disp32,
                                     4u);

            X64EmitExtractF128Hi(Buf, 0u, 1u);
            X64EmitGather4WordsToXmm(Buf, 1u, 1u, X64_R10, FALSE, 0u, 0u);
            X64EmitGather4WordsToXmm(Buf, 1u, 0u, X64_R10, FALSE, 0u, 4u);

            if (Spec->OmitIndexMask) {
                X64EmitVecAdd16Xmm(Buf, 1u, 1u, 2u);
                X64EmitVecPmovzxwd(Buf, 0u, 1u, 8u);
            } else {
                X64EmitVecPmovzxwd(Buf, 0u, 1u, 8u);
                X64EmitVecPmovzxwd(Buf, 1u, 2u, 8u);
                X64EmitVecAdd32(Buf, 0u, 0u, 1u, 8u);
                if (Spec->IndexMask != 0xFFFFFFFFu) {
                    X64EmitVecAnd32(Buf, 0u, 0u, 7u, 8u);
                }
            }
        } else {
            X64EmitExtractF128Hi(Buf, 0u, 2u);
            X64EmitGather4DwordsToXmm(Buf,
                                      2u,
                                      2u,
                                      Base2Reg,
                                      UseDisp32ForV2,
                                      Disp32);
            X64EmitGather4DwordsToXmm(Buf,
                                      0u,
                                      0u,
                                      Base2Reg,
                                      UseDisp32ForV2,
                                      Disp32);
            X64EmitInsertF128Hi(Buf, 2u, 2u, 0u);

            X64EmitExtractF128Hi(Buf, 0u, 1u);
            X64EmitGather4DwordsToXmm(Buf, 1u, 1u, X64_R10, FALSE, 0u);
            X64EmitGather4DwordsToXmm(Buf, 0u, 0u, X64_R10, FALSE, 0u);
            X64EmitInsertF128Hi(Buf, 1u, 1u, 0u);

            X64EmitVecAdd32(Buf, 0u, 1u, 2u, 8u);
            if (!Spec->OmitIndexMask && Spec->IndexMask != 0xFFFFFFFFu) {
                X64EmitVecAnd32(Buf, 0u, 0u, 7u, 8u);
            }
        }
        X64EmitVecStoreToR9Disp(Buf, 0u, BaseDispBytes, 8u);
        return;
    }

    // SimdWidth == 16 (AVX-512F)
    if (Spec->UseAssigned16) {
        X64EmitExtractI32x4(Buf, 0u, 2u, 1u);
        X64EmitExtractI32x4(Buf, 8u, 2u, 2u);
        X64EmitExtractI32x4(Buf, 9u, 2u, 3u);
        X64EmitGather4WordsToXmm(Buf,
                                 2u,
                                 2u,
                                 Base2Reg,
                                 UseDisp32ForV2,
                                 Disp32,
                                 0u);
        X64EmitGather4WordsToXmm(Buf,
                                 2u,
                                 0u,
                                 Base2Reg,
                                 UseDisp32ForV2,
                                 Disp32,
                                 4u);
        X64EmitGather4WordsToXmm(Buf,
                                 8u,
                                 8u,
                                 Base2Reg,
                                 UseDisp32ForV2,
                                 Disp32,
                                 0u);
        X64EmitGather4WordsToXmm(Buf,
                                 8u,
                                 9u,
                                 Base2Reg,
                                 UseDisp32ForV2,
                                 Disp32,
                                 4u);
        X64EmitInsertF128Hi(Buf, 8u, 2u, 8u);

        X64EmitExtractI32x4(Buf, 0u, 1u, 1u);
        X64EmitExtractI32x4(Buf, 2u, 1u, 2u);
        X64EmitExtractI32x4(Buf, 9u, 1u, 3u);
        X64EmitGather4WordsToXmm(Buf, 1u, 1u, X64_R10, FALSE, 0u, 0u);
        X64EmitGather4WordsToXmm(Buf, 1u, 0u, X64_R10, FALSE, 0u, 4u);
        X64EmitGather4WordsToXmm(Buf, 2u, 2u, X64_R10, FALSE, 0u, 0u);
        X64EmitGather4WordsToXmm(Buf, 2u, 9u, X64_R10, FALSE, 0u, 4u);

        if (Spec->OmitIndexMask) {
            X64EmitExtractF128Hi(Buf, 0u, 8u);
            X64EmitVecAdd16Xmm(Buf, 1u, 8u, 1u);
            X64EmitVecAdd16Xmm(Buf, 2u, 0u, 2u);
            X64EmitInsertF128Hi(Buf, 1u, 1u, 2u);
            X64EmitVecPmovzxwd(Buf, 0u, 1u, 16u);
        } else {
            X64EmitInsertF128Hi(Buf, 1u, 1u, 2u);
            X64EmitVecPmovzxwd(Buf, 0u, 8u, 16u);
            X64EmitVecPmovzxwd(Buf, 1u, 1u, 16u);
            X64EmitVecAdd32(Buf, 0u, 0u, 1u, 16u);
            if (Spec->IndexMask != 0xFFFFFFFFu) {
                X64EmitVecAnd32(Buf, 0u, 0u, 7u, 16u);
            }
        }
    } else {
        X64EmitExtractI32x4(Buf, 0u, 2u, 1u);
        X64EmitExtractI32x4(Buf, 8u, 2u, 2u);
        X64EmitExtractI32x4(Buf, 9u, 2u, 3u);
        X64EmitGather4DwordsToXmm(Buf,
                                  2u,
                                  2u,
                                  Base2Reg,
                                  UseDisp32ForV2,
                                  Disp32);
        X64EmitGather4DwordsToXmm(Buf,
                                  0u,
                                  0u,
                                  Base2Reg,
                                  UseDisp32ForV2,
                                  Disp32);
        X64EmitInsertI32x4(Buf, 2u, 2u, 0u, 1u);
        X64EmitGather4DwordsToXmm(Buf,
                                  0u,
                                  8u,
                                  Base2Reg,
                                  UseDisp32ForV2,
                                  Disp32);
        X64EmitInsertI32x4(Buf, 2u, 2u, 0u, 2u);
        X64EmitGather4DwordsToXmm(Buf,
                                  0u,
                                  9u,
                                  Base2Reg,
                                  UseDisp32ForV2,
                                  Disp32);
        X64EmitInsertI32x4(Buf, 2u, 2u, 0u, 3u);

        X64EmitExtractI32x4(Buf, 0u, 1u, 1u);
        X64EmitExtractI32x4(Buf, 8u, 1u, 2u);
        X64EmitExtractI32x4(Buf, 9u, 1u, 3u);
        X64EmitGather4DwordsToXmm(Buf, 1u, 1u, X64_R10, FALSE, 0u);
        X64EmitGather4DwordsToXmm(Buf, 0u, 0u, X64_R10, FALSE, 0u);
        X64EmitInsertI32x4(Buf, 1u, 1u, 0u, 1u);
        X64EmitGather4DwordsToXmm(Buf, 0u, 8u, X64_R10, FALSE, 0u);
        X64EmitInsertI32x4(Buf, 1u, 1u, 0u, 2u);
        X64EmitGather4DwordsToXmm(Buf, 0u, 9u, X64_R10, FALSE, 0u);
        X64EmitInsertI32x4(Buf, 1u, 1u, 0u, 3u);

        X64EmitVecAdd32(Buf, 0u, 1u, 2u, 16u);
        if (!Spec->OmitIndexMask && Spec->IndexMask != 0xFFFFFFFFu) {
            X64EmitVecAnd32(Buf, 0u, 0u, 7u, 16u);
        }
    }

    X64EmitVecStoreToR9Disp(Buf, 0u, BaseDispBytes, 16u);
}

static
VOID
X64EmitVectorChunkBody(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG VectorWidth,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    _In_ BOOLEAN UseAvx2ForX4,
    _In_ ULONG Base2Reg,
    _In_ BOOLEAN UseDisp32ForV2,
    _In_ ULONG Disp32
    )
{
    if (VectorWidth == 16u && Isa != PerfectHashJitMaxIsaAvx512) {
        X64EmitVectorSubChunkBody(Buf,
                                  Spec,
                                  8u,
                                  0u,
                                  UseAvx2ForX4,
                                  Base2Reg,
                                  UseDisp32ForV2,
                                  Disp32);
        X64EmitVectorSubChunkBody(Buf,
                                  Spec,
                                  8u,
                                  32u,
                                  UseAvx2ForX4,
                                  Base2Reg,
                                  UseDisp32ForV2,
                                  Disp32);
    } else {
        X64EmitVectorSubChunkBody(Buf,
                                  Spec,
                                  VectorWidth,
                                  0u,
                                  UseAvx2ForX4,
                                  Base2Reg,
                                  UseDisp32ForV2,
                                  Disp32);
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
        X64EmitBroadcastImm32ToVec(Buf,
                                   5u,
                                   Spec->HashMask,
                                   VectorWidth,
                                   UseAvx2ForX4);
    } else if (Spec->HasSeed4) {
        X64EmitBroadcastImm32ToVec(Buf,
                                   5u,
                                   Spec->Seed4,
                                   VectorWidth,
                                   UseAvx2ForX4);
    }
    if (Spec->HasSeed5) {
        X64EmitBroadcastImm32ToVec(Buf,
                                   6u,
                                   Spec->Seed5,
                                   VectorWidth,
                                   UseAvx2ForX4);
    }
    if (Spec->UseFastRange) {
        X64EmitBroadcastImm32ToVec(Buf,
                                   7u,
                                   Spec->Bank1Vertices,
                                   VectorWidth,
                                   UseAvx2ForX4);
        if (Spec->Bank2Vertices != Spec->Bank1Vertices) {
            X64EmitBroadcastImm32ToVec(Buf,
                                       X64Bank2RangeVec(Spec, VectorWidth),
                                       Spec->Bank2Vertices,
                                       VectorWidth,
                                       UseAvx2ForX4);
        }
        if (VectorWidth == 16u) {
            // mov eax, 0xAAAA; kmovw k1, eax (C5 F8 92 C8)
            X64EmitMovEaxImm32(Buf, 0xAAAAu);
            RawDogEmitU8(Buf, 0xC5u);
            RawDogEmitU8(Buf, 0xF8u);
            RawDogEmitU8(Buf, 0x92u);
            RawDogEmitU8(Buf, 0xC8u);
        }
    } else if (!Spec->OmitIndexMask && Spec->IndexMask != 0xFFFFFFFFu) {
        X64EmitBroadcastImm32ToVec(Buf,
                                   7u,
                                   Spec->IndexMask,
                                   VectorWidth,
                                   UseAvx2ForX4);
    }
}

#ifdef PH_WINDOWS
typedef struct _RAWDOG_X64_WIN_UNWIND {
    BOOLEAN SaveGprs;
    BOOLEAN SaveXmm6;
    BOOLEAN SaveXmm7;
    BOOLEAN SaveXmm8;
    BOOLEAN SaveXmm9;
    BOOLEAN SaveXmm10;
    BOOLEAN HasXmmFrame;
    BYTE PushRsiEnd;
    BYTE PushRdiEnd;
    BYTE SubRspEnd;
    BYTE SaveXmm6End;
    BYTE SaveXmm7End;
    BYTE SaveXmm8End;
    BYTE SaveXmm9End;
    BYTE SaveXmm10End;
    BYTE PrologEnd;
    BYTE FrameSize;
} RAWDOG_X64_WIN_UNWIND;
typedef RAWDOG_X64_WIN_UNWIND *PRAWDOG_X64_WIN_UNWIND;
typedef const RAWDOG_X64_WIN_UNWIND *PCRAWDOG_X64_WIN_UNWIND;

static
VOID
X64InitWinVectorUnwind(
    _Inout_ PRAWDOG_X64_WIN_UNWIND Unw,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG SimdWidth
    )
{
    ULONG Range2 = Spec->UseFastRange ? X64Bank2RangeVec(Spec, SimdWidth) : 0u;

    Unw->SaveXmm6 = (Spec->HasSeed5 != FALSE);
    Unw->SaveXmm7 = (Spec->UseFastRange != FALSE ||
                     (!Spec->OmitIndexMask && Spec->IndexMask != 0xFFFFFFFFu));
    Unw->SaveXmm8 = (SimdWidth == 16u || Range2 == 8u);
    Unw->SaveXmm9 = (SimdWidth == 16u);
    Unw->SaveXmm10 = (Range2 == 10u);
    Unw->HasXmmFrame = (Unw->SaveXmm6 || Unw->SaveXmm7 ||
                        Unw->SaveXmm8 || Unw->SaveXmm9 || Unw->SaveXmm10);

    //
    // After two pushes, add eight bytes to keep RSP 16-byte aligned.
    //

    Unw->FrameSize = Unw->SaveXmm10 ? 0x58u : 0x48u;
}

static
VOID
X64EmitWinProlog(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _Inout_ PRAWDOG_X64_WIN_UNWIND Unw
    )
{
    if (!Unw->SaveGprs) {
        Unw->PrologEnd = 0u;
        return;
    }

    RawDogEmitU8(Buf, 0x56u); // push rsi
    Unw->PushRsiEnd = (BYTE)Buf->Length;
    RawDogEmitU8(Buf, 0x57u); // push rdi
    Unw->PushRdiEnd = (BYTE)Buf->Length;

    if (Unw->HasXmmFrame) {
        // sub rsp, FrameSize
        RawDogEmitU8(Buf, 0x48u);
        RawDogEmitU8(Buf, 0x83u);
        RawDogEmitU8(Buf, 0xECu);
        RawDogEmitU8(Buf, Unw->FrameSize);
        Unw->SubRspEnd = (BYTE)Buf->Length;

        if (Unw->SaveXmm6) {
            X64EmitVecStoreToRspOffset(Buf, 6u, 0x00u);
            Unw->SaveXmm6End = (BYTE)Buf->Length;
        }
        if (Unw->SaveXmm7) {
            X64EmitVecStoreToRspOffset(Buf, 7u, 0x10u);
            Unw->SaveXmm7End = (BYTE)Buf->Length;
        }
        if (Unw->SaveXmm8) {
            X64EmitVecStoreToRspOffset(Buf, 8u, 0x20u);
            Unw->SaveXmm8End = (BYTE)Buf->Length;
        }
        if (Unw->SaveXmm9) {
            X64EmitVecStoreToRspOffset(Buf, 9u, 0x30u);
            Unw->SaveXmm9End = (BYTE)Buf->Length;
        }
        if (Unw->SaveXmm10) {
            X64EmitVecStoreToRspOffset(Buf, 10u, 0x40u);
            Unw->SaveXmm10End = (BYTE)Buf->Length;
        }
    }

    Unw->PrologEnd = (BYTE)Buf->Length;
}

static
VOID
X64EmitWinEpilog(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_X64_WIN_UNWIND Unw
    )
{
    if (!Unw->SaveGprs) {
        return;
    }

    if (Unw->HasXmmFrame) {
        if (Unw->SaveXmm6) {
            X64EmitVecLoadFromRspOffset(Buf, 6u, 0x00u);
        }
        if (Unw->SaveXmm7) {
            X64EmitVecLoadFromRspOffset(Buf, 7u, 0x10u);
        }
        if (Unw->SaveXmm8) {
            X64EmitVecLoadFromRspOffset(Buf, 8u, 0x20u);
        }
        if (Unw->SaveXmm9) {
            X64EmitVecLoadFromRspOffset(Buf, 9u, 0x30u);
        }
        if (Unw->SaveXmm10) {
            X64EmitVecLoadFromRspOffset(Buf, 10u, 0x40u);
        }
        // Canonical Windows x64 epilog begins here with add rsp, FrameSize.
        RawDogEmitU8(Buf, 0x48u);
        RawDogEmitU8(Buf, 0x83u);
        RawDogEmitU8(Buf, 0xC4u);
        RawDogEmitU8(Buf, Unw->FrameSize);
    }

    RawDogEmitU8(Buf, 0x5Fu); // pop rdi
    RawDogEmitU8(Buf, 0x5Eu); // pop rsi
}

static
HRESULT
X64FinalizeWinExecutableCode(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_X64_WIN_UNWIND Unw,
    _In_ ULONG CodeEndOffset,
    _Inout_opt_ PVOID UnwindEntry,
    _Out_ PBYTE *CodeOut
    )
{
    HRESULT Result;
    PBYTE Code = NULL;
    ULONG UnwindOffset = 0u;
    ULONG CodeSlots = 0u;
    PRUNTIME_FUNCTION RuntimeFn;

    if (!Unw->SaveGprs) {
        return RawDogFinalizeExecutableCode(Buf, CodeOut);
    }

    if (!ARGUMENT_PRESENT(UnwindEntry)) {
        return E_POINTER;
    }

    while ((Buf->Length & 3u) != 0u) {
        RawDogEmitU8(Buf, 0u);
    }
    UnwindOffset = (ULONG)Buf->Length;

    CodeSlots = 2u +
                (Unw->HasXmmFrame ? 1u : 0u) +
                (Unw->SaveXmm6 ? 2u : 0u) +
                (Unw->SaveXmm7 ? 2u : 0u) +
                (Unw->SaveXmm8 ? 2u : 0u) +
                (Unw->SaveXmm9 ? 2u : 0u) +
                (Unw->SaveXmm10 ? 2u : 0u);

    //
    // Emit Windows x64 UNWIND_INFO (Version=1, Flags=0, no frame pointer)
    // with UNWIND_CODE records ordered by descending CodeOffset.
    //

    RawDogEmitU8(Buf, 0x01u);
    RawDogEmitU8(Buf, Unw->PrologEnd);
    RawDogEmitU8(Buf, (BYTE)CodeSlots);
    RawDogEmitU8(Buf, 0x00u);

    if (Unw->SaveXmm10) {
        RawDogEmitU8(Buf, Unw->SaveXmm10End);
        RawDogEmitU8(Buf, (BYTE)((10u << 4) | 8u)); // UWOP_SAVE_XMM128
        RawDogEmitU8(Buf, 4u);
        RawDogEmitU8(Buf, 0u);
    }
    if (Unw->SaveXmm9) {
        RawDogEmitU8(Buf, Unw->SaveXmm9End);
        RawDogEmitU8(Buf, (BYTE)((9u << 4) | 8u)); // UWOP_SAVE_XMM128
        RawDogEmitU8(Buf, 3u);
        RawDogEmitU8(Buf, 0u);
    }
    if (Unw->SaveXmm8) {
        RawDogEmitU8(Buf, Unw->SaveXmm8End);
        RawDogEmitU8(Buf, (BYTE)((8u << 4) | 8u));
        RawDogEmitU8(Buf, 2u);
        RawDogEmitU8(Buf, 0u);
    }
    if (Unw->SaveXmm7) {
        RawDogEmitU8(Buf, Unw->SaveXmm7End);
        RawDogEmitU8(Buf, (BYTE)((7u << 4) | 8u));
        RawDogEmitU8(Buf, 1u);
        RawDogEmitU8(Buf, 0u);
    }
    if (Unw->SaveXmm6) {
        RawDogEmitU8(Buf, Unw->SaveXmm6End);
        RawDogEmitU8(Buf, (BYTE)((6u << 4) | 8u));
        RawDogEmitU8(Buf, 0u);
        RawDogEmitU8(Buf, 0u);
    }
    if (Unw->HasXmmFrame) {
        RawDogEmitU8(Buf, Unw->SubRspEnd);
        // UWOP_ALLOC_SMALL encodes (allocation in bytes / 8) - 1.
        RawDogEmitU8(Buf, (BYTE)(((Unw->FrameSize / 8u - 1u) << 4) | 2u));
    }
    RawDogEmitU8(Buf, Unw->PushRdiEnd);
    RawDogEmitU8(Buf, (BYTE)((X64_RDI << 4) | 0u)); // UWOP_PUSH_NONVOL RDI
    RawDogEmitU8(Buf, Unw->PushRsiEnd);
    RawDogEmitU8(Buf, (BYTE)((X64_RSI << 4) | 0u)); // UWOP_PUSH_NONVOL RSI

    if ((CodeSlots & 1u) != 0u) {
        RawDogEmitU8(Buf, 0u);
        RawDogEmitU8(Buf, 0u);
    }

    Result = RawDogFinalizeExecutableCode(Buf, &Code);
    if (FAILED(Result)) {
        return Result;
    }

    RuntimeFn = (PRUNTIME_FUNCTION)UnwindEntry;
    if (RuntimeFn->EndAddress != 0u) {
        RawDogFreeExecutableBytes(Code);
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    RuntimeFn->BeginAddress = 0u;
    RuntimeFn->EndAddress = CodeEndOffset;
    RuntimeFn->UnwindData = UnwindOffset;
    if (!RtlAddFunctionTable(RuntimeFn, 1u, (ULONG_PTR)Code)) {
        RuntimeFn->BeginAddress = 0u;
        RuntimeFn->EndAddress = 0u;
        RuntimeFn->UnwindData = 0u;
        RawDogFreeExecutableBytes(Code);
        return PH_E_SYSTEM_CALL_FAILED;
    }

    *CodeOut = Code;
    return S_OK;
}
#endif

_Use_decl_annotations_
HRESULT
RawDogEmitScalarIndex32(
    PCRAWDOG_EMIT_SPEC Spec,
    PBYTE *CodeOut
    )
{
    BYTE Storage[512];
    RAWDOG_EMIT_BUFFER Buf;
    BOOLEAN NeedsDedicatedBase2;
    BOOLEAN UseDisp32ForV2;
    ULONG Disp32;
    ULONG Base2Reg;
    ULONG ScratchReg;
#ifdef PH_WINDOWS
    const ULONG KeyReg = X64_RCX;
#else
    const ULONG KeyReg = X64_RDI;
#endif

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    RawDogBufInit(&Buf, Storage, sizeof(Storage));
    X64ResolveBase2Addressing(Spec,
                              TRUE,
                              &NeedsDedicatedBase2,
                              &UseDisp32ForV2,
                              &Disp32);

    X64EmitEndbr64(&Buf);
    X64EmitMovImm64(&Buf, X64_R10, Spec->AssignedBase);
    ScratchReg = (KeyReg == X64_RCX) ? X64_R8 : X64_RCX;
    X64EmitScalarVerticesToRegs(&Buf,
                                Spec,
                                KeyReg,
                                X64_RAX,
                                X64_RDX,
                                ScratchReg);
    if (NeedsDedicatedBase2) {
        Base2Reg = X64_RCX;
        X64EmitMovImm64(&Buf, Base2Reg, Spec->Assigned2Base);
    } else {
        Base2Reg = X64_R10;
    }
    X64EmitLookupAndCombineRegs(&Buf,
                                Spec,
                                X64_RAX,
                                X64_RDX,
                                Base2Reg,
                                UseDisp32ForV2,
                                Disp32);
    RawDogEmitU8(&Buf, 0xC3u); // ret

    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
}

_Use_decl_annotations_
HRESULT
RawDogEmitVectorFixedPtrEx(
    PCRAWDOG_EMIT_SPEC Spec,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    PVOID UnwindEntry,
    PBYTE *CodeOut
    )
{
    BYTE Storage[2048];
    RAWDOG_EMIT_BUFFER Buf;
    BOOLEAN UseAvx2ForX4;
    BOOLEAN NeedsDedicatedBase2;
    BOOLEAN UseDisp32ForV2;
    ULONG Disp32;
    ULONG Base2Reg;
    ULONG SimdWidth;
#ifdef PH_WINDOWS
    RAWDOG_X64_WIN_UNWIND Unw;
    ULONG CodeEndOffset;
#endif

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    if (VectorWidth != 4u && VectorWidth != 8u && VectorWidth != 16u) {
        return PH_E_NOT_IMPLEMENTED;
    }

    UseAvx2ForX4 = (Isa != PerfectHashJitMaxIsaAvx);
    SimdWidth = (VectorWidth == 16u && Isa != PerfectHashJitMaxIsaAvx512)
        ? 8u
        : VectorWidth;
    X64ResolveBase2Addressing(Spec,
                              TRUE,
                              &NeedsDedicatedBase2,
                              &UseDisp32ForV2,
                              &Disp32);
    Base2Reg = NeedsDedicatedBase2 ? X64_RDI : X64_R10;

    RawDogBufInit(&Buf, Storage, sizeof(Storage));
    X64EmitEndbr64(&Buf);

#ifdef PH_WINDOWS
    ZeroStructInline(Unw);
    Unw.SaveGprs = TRUE;
    X64InitWinVectorUnwind(&Unw, Spec, SimdWidth);
    X64EmitWinProlog(&Buf, &Unw);
    X64EmitMovReg64(&Buf, X64_R8, X64_RCX);
    X64EmitMovReg64(&Buf, X64_R9, X64_RDX);
#else
    UNREFERENCED_PARAMETER(UnwindEntry);
    X64EmitMovReg64(&Buf, X64_R8, X64_RDI);
    X64EmitMovReg64(&Buf, X64_R9, X64_RSI);
#endif

    X64EmitMovImm64(&Buf, X64_R10, Spec->AssignedBase);
    if (NeedsDedicatedBase2) {
        X64EmitMovImm64(&Buf, X64_RDI, Spec->Assigned2Base);
    }
    X64EmitVectorSeedBroadcasts(&Buf, Spec, SimdWidth, UseAvx2ForX4);
    X64EmitVectorChunkBody(&Buf,
                           Spec,
                           VectorWidth,
                           Isa,
                           UseAvx2ForX4,
                           Base2Reg,
                           UseDisp32ForV2,
                           Disp32);

    if (VectorWidth >= 8u) {
        // vzeroupper -> C5 F8 77 (emitted before Win64 stack teardown).
        RawDogEmitU8(&Buf, 0xC5u);
        RawDogEmitU8(&Buf, 0xF8u);
        RawDogEmitU8(&Buf, 0x77u);
    }

#ifdef PH_WINDOWS
    X64EmitWinEpilog(&Buf, &Unw);
    RawDogEmitU8(&Buf, 0xC3u); // ret
    CodeEndOffset = (ULONG)Buf.Length;
    return X64FinalizeWinExecutableCode(&Buf,
                                        &Unw,
                                        CodeEndOffset,
                                        UnwindEntry,
                                        CodeOut);
#else
    RawDogEmitU8(&Buf, 0xC3u); // ret
    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
#endif
}

_Use_decl_annotations_
HRESULT
RawDogEmitIndex32BatchEx(
    PCRAWDOG_EMIT_SPEC Spec,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    PVOID UnwindEntry,
    PBYTE *CodeOut
    )
{
    BYTE Storage[4096];
    RAWDOG_EMIT_BUFFER Buf;
    SIZE_T EarlyZeroPatch;
    SIZE_T SkipVecPatch = 0;
    SIZE_T SkipScalar2xPatch = 0;
    SIZE_T SkipTailPatch = 0;
    SIZE_T VecLoopTop;
    SIZE_T Scalar2xLoopTop;
    SIZE_T TailLoopTop;
    BOOLEAN HasVecLoop;
    BOOLEAN HasScalar2xLoop;
    BOOLEAN UseAvx2ForX4;
    BOOLEAN PreferDedicatedBase2;
    BOOLEAN NeedsDedicatedBase2;
    BOOLEAN UseDisp32ForV2;
    ULONG Disp32;
    ULONG Base2Reg;
    ULONG SimdWidth;
#ifdef PH_WINDOWS
    RAWDOG_X64_WIN_UNWIND Unw;
    ULONG CodeEndOffset;
#endif

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    if (VectorWidth != 1u && VectorWidth != 4u &&
        VectorWidth != 8u && VectorWidth != 16u) {
        return PH_E_NOT_IMPLEMENTED;
    }

    HasVecLoop = (VectorWidth >= 4u);
    UseAvx2ForX4 = (Isa != PerfectHashJitMaxIsaAvx);
    SimdWidth = (VectorWidth == 16u && Isa != PerfectHashJitMaxIsaAvx512)
        ? 8u
        : VectorWidth;
#ifdef PH_WINDOWS
    PreferDedicatedBase2 = HasVecLoop;
#else
    PreferDedicatedBase2 = TRUE;
#endif
    X64ResolveBase2Addressing(Spec,
                              PreferDedicatedBase2,
                              &NeedsDedicatedBase2,
                              &UseDisp32ForV2,
                              &Disp32);
    Base2Reg = NeedsDedicatedBase2 ? X64_RDI : X64_R10;
    HasScalar2xLoop = !HasVecLoop;

    RawDogBufInit(&Buf, Storage, sizeof(Storage));
    X64EmitEndbr64(&Buf);

#ifdef PH_WINDOWS
    ZeroStructInline(Unw);
    Unw.SaveGprs = (HasVecLoop || NeedsDedicatedBase2);
    if (HasVecLoop) {
        X64InitWinVectorUnwind(&Unw, Spec, SimdWidth);
    }
    X64EmitWinProlog(&Buf, &Unw);
    X64EmitMovReg64(&Buf, X64_R11, X64_R8);
    X64EmitMovReg64(&Buf, X64_R8, X64_RCX);
    X64EmitMovReg64(&Buf, X64_R9, X64_RDX);
#else
    UNREFERENCED_PARAMETER(UnwindEntry);
    X64EmitMovReg64(&Buf, X64_R8, X64_RDI);
    X64EmitMovReg64(&Buf, X64_R9, X64_RSI);
    X64EmitMovReg64(&Buf, X64_R11, X64_RDX);
#endif

    // test r11, r11 -> 4D 85 DB; jz .epilogue
    RawDogEmitU8(&Buf, 0x4Du);
    RawDogEmitU8(&Buf, 0x85u);
    RawDogEmitU8(&Buf, 0xDBu);
    EarlyZeroPatch = X64EmitJccRel32Placeholder(&Buf, 0x84u);

    X64EmitMovImm64(&Buf, X64_R10, Spec->AssignedBase);
    if (NeedsDedicatedBase2) {
        X64EmitMovImm64(&Buf, X64_RDI, Spec->Assigned2Base);
    }

    if (HasVecLoop) {
        // cmp r11, VectorWidth -> 49 83 FB <imm8>; jb .tail_check
        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xFBu);
        RawDogEmitU8(&Buf, (BYTE)VectorWidth);
        SkipVecPatch = X64EmitJccRel32Placeholder(&Buf, 0x82u); // JB

        X64EmitVectorSeedBroadcasts(&Buf, Spec, SimdWidth, UseAvx2ForX4);
        X64EmitAlign(&Buf, 32u);

        VecLoopTop = Buf.Length;
        X64EmitVectorChunkBody(&Buf,
                               Spec,
                               VectorWidth,
                               Isa,
                               UseAvx2ForX4,
                               Base2Reg,
                               UseDisp32ForV2,
                               Disp32);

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

        if (VectorWidth >= 8u) {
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
    } else if (HasScalar2xLoop) {
        // cmp r11, 2 -> 49 83 FB 02; jb .tail1
        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xFBu);
        RawDogEmitU8(&Buf, 2u);
        SkipScalar2xPatch = X64EmitJccRel32Placeholder(&Buf, 0x82u); // JB

        X64EmitAlign(&Buf, 32u);
        Scalar2xLoopTop = Buf.Length;

        //
        // Issue Key 0's table loads and store before starting Key 1 so Key 0's
        // L1/L2 requests launch immediately.  Reusing volatile RAX/RDX/RCX for
        // Key 1 keeps normal scalar batches frameless on Windows x64 while the
        // core's register renamer overlaps Key 1's hash with Key 0's loads.
        //

        RawDogEmitU8(&Buf, 0x41u);
        RawDogEmitU8(&Buf, 0x8Bu);
        RawDogEmitU8(&Buf, 0x00u);
        X64EmitScalarVerticesToRegs(&Buf,
                                    Spec,
                                    X64_RAX,
                                    X64_RAX,
                                    X64_RDX,
                                    X64_RCX);
        X64EmitLookupAndCombineRegs(&Buf,
                                    Spec,
                                    X64_RAX,
                                    X64_RDX,
                                    Base2Reg,
                                    UseDisp32ForV2,
                                    Disp32);
        X64EmitStoreReg32ToR9Disp(&Buf, X64_RAX, 0u);

        // mov eax, dword [r8 + 4] -> 41 8B 40 04
        RawDogEmitU8(&Buf, 0x41u);
        RawDogEmitU8(&Buf, 0x8Bu);
        RawDogEmitU8(&Buf, 0x40u);
        RawDogEmitU8(&Buf, 0x04u);
        X64EmitScalarVerticesToRegs(&Buf,
                                    Spec,
                                    X64_RAX,
                                    X64_RAX,
                                    X64_RDX,
                                    X64_RCX);
        X64EmitLookupAndCombineRegs(&Buf,
                                    Spec,
                                    X64_RAX,
                                    X64_RDX,
                                    Base2Reg,
                                    UseDisp32ForV2,
                                    Disp32);
        X64EmitStoreReg32ToR9Disp(&Buf, X64_RAX, 4u);

        // add r8, 8; add r9, 8; sub r11, 2; cmp r11, 2; jae Scalar2xLoopTop
        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xC0u);
        RawDogEmitU8(&Buf, 8u);

        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xC1u);
        RawDogEmitU8(&Buf, 8u);

        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xEBu);
        RawDogEmitU8(&Buf, 2u);

        RawDogEmitU8(&Buf, 0x49u);
        RawDogEmitU8(&Buf, 0x83u);
        RawDogEmitU8(&Buf, 0xFBu);
        RawDogEmitU8(&Buf, 2u);
        X64EmitJccRel32To(&Buf, 0x83u, Scalar2xLoopTop); // JAE

        X64PatchRel32(&Buf, SkipScalar2xPatch, Buf.Length);
        RawDogEmitU8(&Buf, 0x4Du);
        RawDogEmitU8(&Buf, 0x85u);
        RawDogEmitU8(&Buf, 0xDBu);
        SkipTailPatch = X64EmitJccRel32Placeholder(&Buf, 0x84u);
    }

    // Inline-immediate scalar tail loop for remaining keys.
    X64EmitAlign(&Buf, 16u);
    TailLoopTop = Buf.Length;
    // mov eax, dword [r8] -> 41 8B 00
    RawDogEmitU8(&Buf, 0x41u);
    RawDogEmitU8(&Buf, 0x8Bu);
    RawDogEmitU8(&Buf, 0x00u);

    X64EmitScalarVerticesToRegs(&Buf,
                                Spec,
                                X64_RAX,
                                X64_RAX,
                                X64_RDX,
                                X64_RCX);
    X64EmitLookupAndCombineRegs(&Buf,
                                Spec,
                                X64_RAX,
                                X64_RDX,
                                Base2Reg,
                                UseDisp32ForV2,
                                Disp32);
    X64EmitStoreReg32ToR9Disp(&Buf, X64_RAX, 0u);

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

    X64PatchRel32(&Buf, SkipTailPatch, Buf.Length);
    X64PatchRel32(&Buf, EarlyZeroPatch, Buf.Length);

#ifdef PH_WINDOWS
    X64EmitWinEpilog(&Buf, &Unw);
    RawDogEmitU8(&Buf, 0xC3u); // ret
    CodeEndOffset = (ULONG)Buf.Length;
    return X64FinalizeWinExecutableCode(&Buf,
                                        &Unw,
                                        CodeEndOffset,
                                        UnwindEntry,
                                        CodeOut);
#else
    RawDogEmitU8(&Buf, 0xC3u); // ret
    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
#endif
}

//
// CompactPilot is a separate entry point with no CHM assigned array or
// downsizing.  Use only volatile GPRs and vector registers 0 through 5 on
// both ABIs.  The generated leaf function never adjusts the stack pointer.
//
// R8 = keys, R9 = output, R10 = byte pilots, R11 = remaining count.
// RCX = current scratch block during the vector phase, hash for scalar probes.
//

#define X64_PILOT_BYTES(...)                        \
    do {                                            \
        const BYTE Instruction[] = { __VA_ARGS__ }; \
        RawDogEmitBytes(Buf,                        \
                        Instruction,                \
                        sizeof(Instruction));       \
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
        // vpunpcklqdq xmm, xmm, xmm or vpbroadcastq ymm, xmm
        //
        X64EmitVex3(Buf, 1, 1, 0, 0, 1, Reg, X64_RAX);
        X64_PILOT_BYTES(0x6E, (BYTE)(0xC0 | (Reg << 3)));
        if (Width == 4) {
            X64EmitVex3(Buf, 1, 0, Reg, 0, 1, Reg, Reg);
            X64_PILOT_BYTES(0x6C, (BYTE)(0xC0 | (Reg << 3) | Reg));
        } else {
            X64EmitVex3(Buf, 2, 0, 0, 1, 1, Reg, Reg);
            X64_PILOT_BYTES(0x59, (BYTE)(0xC0 | (Reg << 3) | Reg));
        }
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
        X64EmitVex3(Buf, 1, 0, Left, Width == 8, 1, Dest, Right);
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
        // vmovdqu xmm or ymm
        X64_PILOT_BYTES(0xC5, (BYTE)(Width == 4 ? 0xFA : 0xFE), 0x7F);
    }
    RawDogEmitU8(Buf, (BYTE)(0x81 | (Reg << 3)));
    RawDogEmitU32(Buf, Offset);
}

static
VOID
X64EmitPilotLoad(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG KeyBytes,
    _In_ ULONG Width
    )
{
    if (Width == 16) {
        if (KeyBytes == 4) {
            X64_PILOT_BYTES(0x62, 0xD2, 0x7D, 0x48, 0x35, 0); // vpmovzxdq
        } else {
            X64_PILOT_BYTES(0x62, 0xD1, 0xFE, 0x48, 0x6F, 0); // vmovdqu64
        }
    } else if (KeyBytes == 4) {
        X64_PILOT_BYTES(0xC4, 0xC2, 0x7D, 0x35, 0); // vpmovzxdq ymm0, [r8]
    } else {
        X64_PILOT_BYTES(0xC4, 0xC1, 0x7E, 0x6F, 0); // vmovdqu ymm0, [r8]
    }
}

//
// Each AES state contains one key. Unpack both halves from pairs of
// independent states, then fold them into one hash per qword.
//

static
VOID
X64EmitPilotUnpack(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Width,
    _In_ ULONG Dest,
    _In_ ULONG Left,
    _In_ ULONG Right,
    _In_ BOOLEAN High
    )
{
    if (Width == 16) {
        X64EmitEvex512(Buf, 1, 1, Left, 1, Dest, Right);
    } else {
        X64EmitVex3(Buf, 1, 0, Left, Width == 8, 1, Dest, Right);
    }
    RawDogEmitU8(Buf, (BYTE)(High ? 0x6D : 0x6C)); // vpunpckhqdq/lqdq
    RawDogEmitU8(Buf, (BYTE)(0xC0 | (Dest << 3) | Right));
}

static
VOID
X64EmitPilotAesVector(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ ULONG Width,
    _In_ BOOLEAN Vaes
    )
{
    const ULONG Bytes = Table->KeySizeInBytes;
    const ULONG AesWidth = Vaes ? Width : 4;
    const ULONG States = Vaes ? 2 : Width / 2;
    ULONG Reg;
    ULONG Round;
    ULONG Left = 0;

    X64EmitMovImm64(Buf, X64_RAX, (ULONG_PTR)&Table->AesKeys);
    if (!Vaes) {
        //
        // AES-NI and AVX support VEX.128 VAESENC. Handle two states
        // for AVX, or four in XMM0..3 for the AVX2 bucket math.
        //

        for (Reg = 0; Reg < States; Reg++) {
            // vmovd / vmovq / vmovdqu xmm, [r8+offset]
            X64EmitVex3(Buf, 1, 0, 0, 0, Bytes == 4 ? 1 : 2, Reg, X64_R8);
            X64_PILOT_BYTES((BYTE)(Bytes == 4 ? 0x6E :
                                   Bytes == 8 ? 0x7E : 0x6F),
                            (BYTE)(0x40 | (Reg << 3)),
                            (BYTE)(Reg * Bytes));
            if (Bytes < 16) {
                // vpshufd xmm, xmm, 14h builds {Key, rotr64(Key,32)}.
                X64_PILOT_BYTES(0xC5, 0xF9, 0x70,
                                (BYTE)(0xC0 | (Reg << 3) | Reg), 0x14);
            }
        }
    } else {
        X64EmitPilotLoad(Buf, Bytes, Width);
        if (Bytes < 16) {
            // Swap dwords per qword, then pair each key with its rotation.
            if (Width == 16) {
                X64_PILOT_BYTES(0x62, 0xF1, 0x7D, 0x48, 0x70, 0xD0, 0xB1);
            } else {
                X64_PILOT_BYTES(0xC5, 0xFD, 0x70, 0xD0, 0xB1);
            }
            X64EmitPilotUnpack(Buf, Width, 1, 0, 2, TRUE);
            X64EmitPilotUnpack(Buf, Width, 0, 0, 2, FALSE);
        } else if (Width == 16) {
            // vmovdqu64 zmm1, [r8+64]
            X64_PILOT_BYTES(0x62, 0xD1, 0xFE, 0x48, 0x6F, 0x48, 1);
        } else {
            // vmovdqu ymm1, [r8+32]
            X64_PILOT_BYTES(0xC4, 0xC1, 0x7E, 0x6F, 0x48, 32);
        }
    }

    for (Round = 0; Round < 3; Round++) {
        if (AesWidth == 16) {
            // vbroadcasti32x4 zmm4, [rax+16*Round] (scaled disp8)
            X64_PILOT_BYTES(0x62, 0xF2, 0x7D, 0x48, 0x5A, 0x60, (BYTE)Round);
        } else if (AesWidth == 8) {
            // vbroadcasti128 ymm4, [rax+16*Round]
            X64_PILOT_BYTES(0xC4, 0xE2, 0x7D, 0x5A, 0x60, (BYTE)(16 * Round));
        } else {
            // vmovdqu xmm4, [rax+16*Round]
            X64_PILOT_BYTES(0xC5, 0xFA, 0x6F, 0x60, (BYTE)(16 * Round));
        }
        for (Reg = 0; Reg < States; Reg++) {
            if (Round == 0) {
                X64EmitVecXor(Buf, Reg, Reg, 4, AesWidth);
                continue;
            }
            if (AesWidth == 16) {
                X64EmitEvex512(Buf, 2, 0, Reg, 1, Reg, 4);
            } else {
                X64EmitVex3(Buf, 2, 0, Reg, AesWidth == 8, 1, Reg, 4);
            }
            X64_PILOT_BYTES(0xDC, (BYTE)(0xC4 | (Reg << 3))); // vaesenc
        }
    }

    if (Bytes == 16 && AesWidth == 16) {
        // vshufi64x2 puts even states in zmm2 and odd states in zmm1.
        X64_PILOT_BYTES(0x62, 0xF3, 0xFD, 0x48, 0x43, 0xD1, 0x88);
        X64_PILOT_BYTES(0x62, 0xF3, 0xFD, 0x48, 0x43, 0xC9, 0xDD);
        Left = 2;
    }
    for (Reg = 0; Reg < States; Reg += 2) {
        X64EmitPilotUnpack(Buf, AesWidth, 4, Left + Reg, Reg + 1, TRUE);
        X64EmitPilotUnpack(Buf, AesWidth, Reg, Left + Reg, Reg + 1, FALSE);
        X64EmitVecXor(Buf, Reg, Reg, 4, AesWidth);
    }
    if (States == 4) {
        // vinserti128 ymm0, ymm0, xmm2, 1
        X64_PILOT_BYTES(0xC4, 0xE3, 0x7D, 0x38, 0xC2, 1);
    } else if (Bytes == 16 && Width == 8) {
        // vpermq ymm0, ymm0, 0xd8 restores key order 0,1,2,3.
        X64_PILOT_BYTES(0xC4, 0xE3, 0xFD, 0x00, 0xC0, 0xD8);
    }
}

//
// Four AES-NI states feed one AVX2 vector. Compute each shard's slot
// base while producing the prefetch block, so the dependent byte load
// and slot resolution need no scalar shard multiply. The producer and
// consumer must agree on what occupies the part field in scratch.
//

static
BOOLEAN
X64PilotStoresSlotBase(
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ ULONG Lanes,
    _In_ BOOLEAN Vaes
    )
{
    return (Table->KeySizeInBytes == 16 && Lanes == 4 && !Vaes);
}

static
VOID
X64EmitPilotVector(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ ULONG Width,
    _In_ ULONG Index,
    _In_ BOOLEAN Vaes
    )
{
    //
    // Width is measured in dwords by the existing vector helpers.
    // Each 64-bit lane handles one zero-extended or full-width key.
    //

    if (Table->Flags.UseAes) {
        X64EmitPilotAesVector(Buf, Table, Width, Vaes);
    } else {
        X64EmitPilotLoad(Buf, Table->KeySizeInBytes, Width);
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
    }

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
        if (X64PilotStoresSlotBase(Table, Width / 2, Vaes)) {
            X64EmitPilotBroadcast(Buf, 2, Table->SlotsPerPart, Width);
            X64EmitVecMulUdq(Buf, 5, 5, 2, Width);
        }
        X64EmitPilotScratchStore(Buf, 5, X64_PILOT_PART_OFFSET(Index), Width);
    }
}

static
VOID
X64EmitPilotScalarBucket(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ BOOLEAN Scalar32
    )
{
    if (Table->Flags.UseAes) {
        //
        // Use legacy AES-NI here so that even hosts without OS AVX
        // state can run the scalar kernel. Round keys can be unaligned.
        //

        X64EmitMovImm64(Buf, X64_RAX, (ULONG_PTR)&Table->AesKeys);
        if (Table->KeySizeInBytes == 4) {
            X64_PILOT_BYTES(0x66, 0x41, 0x0F, 0x6E, 0); // movd xmm0,[r8]
        } else if (Table->KeySizeInBytes == 8) {
            X64_PILOT_BYTES(0xF3, 0x41, 0x0F, 0x7E, 0); // movq xmm0,[r8]
        } else {
            // Match the two scalar stores of a by-value key on x64.
            X64_PILOT_BYTES(0xF3, 0x41, 0x0F, 0x7E, 0); // movq xmm0,[r8]
            X64_PILOT_BYTES(0x41, 0x0F, 0x16, 0x40, 8); // movhps xmm0,[r8+8]
        }
        if (Table->KeySizeInBytes < 16) {
            X64_PILOT_BYTES(0x66, 0x0F, 0x70, 0xC0, 0x14); // pshufd
        }
        X64_PILOT_BYTES(0xF3, 0x0F, 0x6F, 0x08);     // movdqu xmm1, [rax]
        X64_PILOT_BYTES(0x66, 0x0F, 0xEF, 0xC1);     // pxor xmm0, xmm1
        X64_PILOT_BYTES(0xF3, 0x0F, 0x6F, 0x48, 16); // movdqu xmm1, [rax+16]
        X64_PILOT_BYTES(0x66, 0x0F, 0x38, 0xDC, 0xC1); // aesenc xmm0, xmm1
        X64_PILOT_BYTES(0xF3, 0x0F, 0x6F, 0x48, 32); // movdqu xmm1, [rax+32]
        X64_PILOT_BYTES(0x66, 0x0F, 0x38, 0xDC, 0xC1); // aesenc xmm0, xmm1
        X64_PILOT_BYTES(0x66, 0x0F, 0x70, 0xC8, 0x4E); // swap qwords
        X64_PILOT_BYTES(0x66, 0x0F, 0xEF, 0xC1);       // pxor xmm0, xmm1
        X64_PILOT_BYTES(0x66, 0x48, 0x0F, 0x7E, 0xC1); // movq rcx, xmm0
    } else {
        // The by-value entry has already zero-extended the key in EAX.
        if (!Scalar32) {
            X64_PILOT_BYTES((BYTE)(Table->KeySizeInBytes == 4 ? 0x41 : 0x49),
                            0x8B, 0x00);                 // mov eax/rax, [r8]
        }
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
    }
    X64EmitMovReg64(Buf, X64_RAX, X64_RCX);
    X64_PILOT_BYTES(0x48, 0xC1, 0xE8, 32);           // shr rax, 32

    //
    // The scalar entry needs no batch cursor or loop counter.
    // Fold the bucket base into R10 and keep the slot base in R8.
    // TotalBuckets is bounded by UINT32_MAX, but TotalSlots is not.
    //

    if (Scalar32 && Table->NumParts > 1) {
        if ((Table->NumParts & (Table->NumParts - 1u)) == 0u) {
            ULONG Bits;
            ULONG Parts;

            //
            // Scaling the upper hash word by 2^Bits selects its top
            // Bits for the part and shifts the remainder into EAX.
            // The two shifts are independent. Bits is in [1, 31].
            //

            Bits = 0;
            for (Parts = Table->NumParts; Parts > 1u; Parts >>= 1) {
                Bits++;
            }
            X64EmitMovReg32(Buf, X64_RDX, X64_RAX);
            X64EmitShrReg32Imm8(Buf, X64_RDX, (BYTE)(32u - Bits));
            X64_PILOT_BYTES(0xC1, 0xE0, (BYTE)Bits);   // shl eax, Bits
        } else {
            X64_PILOT_BYTES(0xBA);                     // mov edx, NumParts
            RawDogEmitU32(Buf, Table->NumParts);
            X64_PILOT_BYTES(0xF7, 0xE2);               // mul edx
        }
        X64EmitImulReg32Imm32(Buf, X64_R11, X64_RDX, Table->BucketsPerPart);
        X64_PILOT_BYTES(0x4D, 0x01, 0xDA);             // add r10, r11
        if (Table->SlotsPerPart <= 0x7FFFFFFFu) {
            X64EmitImulReg64Imm32(Buf, X64_R8, X64_RDX, Table->SlotsPerPart);
        } else {
            X64_PILOT_BYTES(0x41, 0xB8);                // mov r8d, SlotsPerPart
            RawDogEmitU32(Buf, Table->SlotsPerPart);
            X64EmitImulReg64Reg64(Buf, X64_R8, X64_RDX);
        }
    } else if (Table->NumParts > 1) {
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
    if (Scalar32 && Table->BucketsPerPart <= 0x7FFFFFFFu) {
        X64EmitImulReg64Imm32(Buf, X64_RAX, X64_RDX, Table->BucketsPerPart);
    } else {
        X64EmitMovEaxImm32(Buf, Table->BucketsPerPart);
        X64EmitImulReg64Reg64(Buf, X64_RAX, X64_RDX);
    }
    X64_PILOT_BYTES(0x48, 0xC1, 0xE8, 32);           // shr rax, 32
    if (!Scalar32 && Table->NumParts > 1) {
        X64_PILOT_BYTES(0x66, 0x48, 0x0F, 0x7E, 0xC2);     // movq rdx, xmm0
        X64EmitImulReg32Imm32(Buf, X64_RDX, X64_RDX, Table->BucketsPerPart);
        X64_PILOT_BYTES(0x48, 0x01, 0xD0);                 // add rax, rdx
    }
}

static
VOID
X64EmitPilotRelativeSlot(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ BOOLEAN HasSlotBase,
    _In_ BOOLEAN Vector,
    _In_ ULONG Index
    )
{
    //
    // Read exactly one pilot byte. MUL produces both halves without BMI2.
    //

    X64_PILOT_BYTES(0x41, 0x0F, 0xB6, 0x04, 0x02);   // movzx eax, [r10+rax]
    if (RawDogPilotTableless(Table)) {
        X64EmitMovImm64(Buf, X64_RDX, RAWDOG_PILOT_MULTIPLIER);
        X64_PILOT_BYTES(0xFF, 0xC0);                 // inc eax
        X64EmitImulReg64Reg64(Buf, X64_RAX, X64_RDX);
        X64_PILOT_BYTES(0x48, 0x83, 0xC8, 1);        // or rax, 1
    } else {
        X64EmitMovImm64(Buf, X64_RDX, (ULONG_PTR)RawDogPilotLut);
        X64_PILOT_BYTES(0x48, 0x8B, 0x04, 0xC2);     // mov rax, [rdx+rax*8]
    }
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
    if (HasSlotBase && Table->SlotsPerPart <= 0x7FFFFFFFu) {
        X64EmitImulReg64Imm32(Buf, X64_RAX, X64_RAX, Table->SlotsPerPart);
    } else {
        X64_PILOT_BYTES(0xBA);                       // mov edx, SlotsPerPart
        RawDogEmitU32(Buf, Table->SlotsPerPart);
        X64EmitImulReg64Reg64(Buf, X64_RAX, X64_RDX);
    }
    X64_PILOT_BYTES(0x48, 0xC1, 0xE8, 32);           // shr rax, 32
}

static
VOID
X64EmitPilotSlot(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ BOOLEAN Vector,
    _In_ BOOLEAN HasSlotBase,
    _In_ ULONG Index
    )
{
    SIZE_T Direct;
    const BOOLEAN ShortRemap = HasSlotBase && Table->NumberOfKeys <= INT32_MAX;

    if (Vector) {
        X64_PILOT_BYTES(0x8B, 0x81); // mov eax, [rcx+BucketOffset]
        RawDogEmitU32(Buf, X64_PILOT_BUCKET_OFFSET(Index));
    } else {
        X64EmitPilotScalarBucket(Buf, Table, FALSE);
    }

    X64EmitPilotRelativeSlot(Buf, Table, HasSlotBase, Vector, Index);
    if (Table->NumParts > 1 && HasSlotBase) {
        X64_PILOT_BYTES(0x48, 0x03, 0x81); // add rax, [rcx+PartOffset]
        RawDogEmitU32(Buf, X64_PILOT_PART_OFFSET(Index));
    } else if (Table->NumParts > 1) {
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

    if (ShortRemap) {
        X64_PILOT_BYTES(0x48, 0x3D);                 // cmp rax, imm32
        RawDogEmitU32(Buf, (ULONG)Table->NumberOfKeys);
        X64_PILOT_BYTES(0x72, 0);                    // jb direct
        Direct = Buf->Length;
        X64_PILOT_BYTES(0x48, 0x2D);                 // sub rax, imm32
        RawDogEmitU32(Buf, (ULONG)Table->NumberOfKeys);
    } else {
        X64_PILOT_BYTES(0xBA);                       // mov edx, NumberOfKeys
        RawDogEmitU32(Buf, (ULONG)Table->NumberOfKeys);
        X64_PILOT_BYTES(0x48, 0x39, 0xD0);           // cmp rax, rdx
        Direct = X64EmitJccRel32Placeholder(Buf, 0x82);
        X64_PILOT_BYTES(0x48, 0x29, 0xD0);           // sub rax, rdx
    }
    X64EmitMovImm64(Buf, X64_RDX, (ULONG_PTR)Table->Remap);
    X64_PILOT_BYTES(0x8B, 0x04, 0x82);               // mov eax, [rdx+rax*4]
    if (ShortRemap) {
        if (!Buf->Overflow && Buf->Length - Direct <= INT8_MAX) {
            Buf->Data[Direct - 1] = (BYTE)(Buf->Length - Direct);
        } else {
            Buf->Overflow = TRUE;
        }
    } else {
        X64PatchRel32(Buf, Direct, Buf->Length);
    }
    // mov [r9 + 4 * Index], eax
    X64_PILOT_BYTES(0x41, 0x89, 0x41, (BYTE)(4 * Index));
}

//
// int32_t Scalar(const PH_ONLINE_JIT_TABLE *Table, uint32_t Key,
//               uint32_t *Index). The table constants are embedded.
// Use only volatile registers. The batch and D32 entries stay in place.
//

static
VOID
X64EmitPilotScalar32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    SIZE_T Remap;

    X64_PILOT_BYTES(0xF3, 0x0F, 0x1E, 0xFA);         // endbr64
#ifdef PH_WINDOWS
    X64EmitMovReg32(Buf, X64_RAX, X64_RDX);
    X64EmitMovReg64(Buf, X64_R9, X64_R8);
#else
    X64EmitMovReg32(Buf, X64_RAX, X64_RSI);
    X64EmitMovReg64(Buf, X64_R9, X64_RDX);
#endif
    X64EmitMovImm64(Buf, X64_R10, (ULONG_PTR)Table->Pilots);
    X64EmitPilotScalarBucket(Buf, Table, TRUE);
    X64EmitPilotRelativeSlot(Buf, Table, TRUE, FALSE, 0);

    if (Table->NumParts > 1) {
        X64_PILOT_BYTES(0x4C, 0x01, 0xC0);           // add rax, r8
    }

    //
    // Keep the full 64-bit sum until remapping. The usual direct
    // return falls through, and only the cold exit touches Remap.
    //

    if (Table->NumParts == 1) {
        X64_PILOT_BYTES(0x3D);                       // cmp eax, NumberOfKeys
        RawDogEmitU32(Buf, (ULONG)Table->NumberOfKeys);
    } else if (Table->NumberOfKeys <= 0x7FFFFFFFu) {
        X64_PILOT_BYTES(0x48, 0x3D);                 // cmp rax, NumberOfKeys
        RawDogEmitU32(Buf, (ULONG)Table->NumberOfKeys);
    } else {
        X64_PILOT_BYTES(0xBA);                       // mov edx, NumberOfKeys
        RawDogEmitU32(Buf, (ULONG)Table->NumberOfKeys);
        X64_PILOT_BYTES(0x48, 0x39, 0xD0);           // cmp rax, rdx
    }
    Remap = X64EmitJccRel32Placeholder(Buf, 0x83);   // jae remap
    X64_PILOT_BYTES(0x41, 0x89, 0x01);               // mov [r9], eax
    X64_PILOT_BYTES(0x31, 0xC0, 0xC3);               // xor eax,eax; ret
    X64PatchRel32(Buf, Remap, Buf->Length);
    if (Table->NumParts == 1) {
        X64_PILOT_BYTES(0x2D);                       // sub eax, NumberOfKeys
        RawDogEmitU32(Buf, (ULONG)Table->NumberOfKeys);
    } else if (Table->NumberOfKeys <= 0x7FFFFFFFu) {
        X64_PILOT_BYTES(0x48, 0x2D);                 // sub rax, NumberOfKeys
        RawDogEmitU32(Buf, (ULONG)Table->NumberOfKeys);
    } else {
        X64_PILOT_BYTES(0x48, 0x29, 0xD0);           // sub rax, rdx
    }
    X64EmitMovImm64(Buf, X64_RDX, (ULONG_PTR)Table->Remap);
    X64_PILOT_BYTES(0x8B, 0x04, 0x82);               // mov eax, [rdx+rax*4]
    X64_PILOT_BYTES(0x41, 0x89, 0x01);               // mov [r9], eax
    X64_PILOT_BYTES(0x31, 0xC0, 0xC3);               // xor eax,eax; ret
}

static
VOID
X64EmitPilotBuckets(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ ULONG VectorWidth,
    _In_ ULONG Lanes,
    _In_ BOOLEAN Vaes,
    _In_ BOOLEAN Prefetch
    )
{
    ULONG Index;
    ULONG Lane;
    const ULONG Advance = Lanes * Table->KeySizeInBytes;

    for (Index = 0; Index < VectorWidth; Index += Lanes) {
        X64EmitPilotVector(Buf, Table, Lanes * 2, Index, Vaes);
        if (Advance > 127) {
            X64_PILOT_BYTES(0x49, 0x81, 0xC0); // add r8, imm32
            RawDogEmitU32(Buf, Advance);
        } else {
            X64_PILOT_BYTES(0x49, 0x83, 0xC0, (BYTE)Advance);
        }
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

//
// The legacy emitter accepts a direct ISA cap. Check OS support even
// when the caller did not use RawDogPilotIsa's XCR0-gated selection.
// Query CPUID directly on POSIX so static consumers on Intel macOS
// need no compiler runtime CPU model symbol.
//

#if !defined(PH_WINDOWS)
__attribute__((target("xsave")))
#endif
static
PERFECT_HASH_JIT_MAX_ISA_ID
X64PilotAesIsa(
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID Isa
    )
{
#ifdef PH_WINDOWS
    const BOOL Avx = IsProcessorFeaturePresent(PF_AVX_INSTRUCTIONS_AVAILABLE);
    const BOOL Avx2 = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE);
    const BOOL Avx512 =
        IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE);
#else
    unsigned Eax, Ebx, Ecx, Edx;
    ULONGLONG Xcr0;
    BOOLEAN Avx;
    BOOLEAN Avx2;
    BOOLEAN Avx512;

    if (!__get_cpuid(1, &Eax, &Ebx, &Ecx, &Edx) ||
        !(Ecx & bit_OSXSAVE) || !(Ecx & bit_AVX)) {
        return PerfectHashJitMaxIsaAuto;
    }
    Xcr0 = _xgetbv(0);
    Avx = (Xcr0 & 0x6) == 0x6;
    Avx2 = __get_cpuid_count(7, 0, &Eax, &Ebx, &Ecx, &Edx) &&
           (Ebx & bit_AVX2);
    Avx512 = Avx2 && (Xcr0 & 0xE6) == 0xE6 && (Ebx & bit_AVX512F);
#endif

    if (!Avx || Isa < PerfectHashJitMaxIsaAvx ||
        Isa > PerfectHashJitMaxIsaAvx512) {
        return PerfectHashJitMaxIsaAuto;
    }
    if (!Avx2 || Isa == PerfectHashJitMaxIsaAvx) {
        return PerfectHashJitMaxIsaAvx;
    }
    return Avx512 ? Isa : PerfectHashJitMaxIsaAvx2;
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
    BOOLEAN Vaes;
    BOOLEAN HasSlotBase;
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
        (Table->KeySizeInBytes != 4 && Table->KeySizeInBytes != 8 &&
         !(Table->Flags.UseAes && Table->KeySizeInBytes == 16)) ||
        Table->NumberOfKeys > UINT32_MAX || Table->TotalBuckets > UINT32_MAX) {
        return E_INVALIDARG;
    }

    //
    // A requested batch may consist of multiple native chunks.  The
    // scalar path covers short tails and AES-NI without AVX. The
    // vector path retains exact byte loads, even for one pilot.
    //

    if (Table->Flags.UseAes) {
        if (!Table->Flags.HardwareAes) {
            return PH_E_NOT_IMPLEMENTED;
        }
        Isa = X64PilotAesIsa(Isa);
    }
    Vaes = Table->Flags.UseAes && Isa >= PerfectHashJitMaxIsaAvx2 &&
           PhAesVaesAvailable();
    if (VectorWidth >= 8 && Isa == PerfectHashJitMaxIsaAvx512 &&
        (!Table->Flags.UseAes || Vaes)) {
        Lanes = 8;
    } else if (VectorWidth >= 4 &&
               (Isa == PerfectHashJitMaxIsaAvx2 ||
                Isa == PerfectHashJitMaxIsaAvx512)) {
        Lanes = 4;
    } else if (Table->Flags.UseAes && VectorWidth >= 2 &&
               Isa == PerfectHashJitMaxIsaAvx) {
        Lanes = 2;
    }
    HasSlotBase = X64PilotStoresSlotBase(Table, Lanes, Vaes);
    if (DeepPrefetch && (Lanes < 4 || VectorWidth != 16)) {
        return PH_E_NOT_IMPLEMENTED;
    }

    RawDogInitPilotBuffer(Buf, Storage, sizeof(Storage));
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
            X64EmitPilotBuckets(Buf, Table, VectorWidth, Lanes, Vaes, TRUE);
            X64_PILOT_BYTES(0x49, 0x83, 0xFB, 32); // cmp r11, 32
            Single = X64EmitJccRel32Placeholder(Buf, 0x82);
            X64_PILOT_BYTES(0x48, 0x81, 0xC1); // add rcx, 384
            RawDogEmitU32(Buf, Stride);
            X64_PILOT_BYTES(0x48, 0x39, 0xD1); // cmp rcx, rdx
            X64EmitJccRel32To(Buf, 0x85, Prime);
            Start = Buf->Length;
            X64_PILOT_BYTES(0x49, 0x83, 0xFB, 48); // cmp r11, 48
            Drain = X64EmitJccRel32Placeholder(Buf, 0x82);
            X64EmitPilotBuckets(Buf, Table, VectorWidth, Lanes, Vaes, TRUE);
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
                X64EmitPilotBuckets(Buf, Table, VectorWidth, Lanes,
                                    Vaes, Prefetch);
            }
        }
        for (Index = 0; Index < VectorWidth; Index++) {
            X64EmitPilotSlot(Buf, Table, Lanes > 1, HasSlotBase, Index);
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
    X64EmitPilotSlot(Buf, Table, FALSE, FALSE, 0);
    X64_PILOT_BYTES(0x49, 0x83, 0xC0, (BYTE)Table->KeySizeInBytes);
    X64_PILOT_BYTES(0x49, 0x83, 0xC1, 4);
    X64_PILOT_BYTES(0x49, 0x83, 0xEB, 1);
    X64EmitJccRel32To(Buf, 0x85, Start);
    X64PatchRel32(Buf, End, Buf->Length);
    X64_PILOT_BYTES(0xC3);                           // ret

    // AES tails read their key through R8. Keep their batch RET trailer.
    if (!Table->Flags.UseAes && Table->KeySizeInBytes == sizeof(uint32_t)) {
        SIZE_T Offset;
        SIZE_T Limit;

        //
        // Append a cache-line aligned leaf after the batch RET. Keep
        // the last byte for the format tag, even on the longest path.
        //

        Offset = ALIGN_UP(Buf->Length, 64u);
        Limit = Offset + PH_PILOT_SCALAR32_SIZE;
        if (Buf->Overflow || Limit > Buf->Capacity) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        memset(Buf->Data + Buf->Length, 0xCC, Offset - Buf->Length);
        Buf->Length = Offset;
        X64EmitPilotScalar32(Buf, Table);
        if (Buf->Overflow || Buf->Length >= Limit) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        memset(Buf->Data + Buf->Length,
               PH_PILOT_SCALAR32_TAG,
               Limit - Buf->Length);
        Buf->Length = Limit;
    }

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

FORCEINLINE
ULONG
A64ContiguousMaskWidth(
    _In_ ULONG Mask
    )
{
    ULONG Width;
    ULONG Temp;

    if (Mask == 0u || Mask == 0xFFFFFFFFu || (Mask & (Mask + 1u)) != 0u) {
        return 0u;
    }

    Width = 0u;
    Temp = Mask;
    while (Temp != 0u) {
        Width++;
        Temp >>= 1u;
    }
    return Width;
}

FORCEINLINE
VOID
A64EmitUbfx32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG Rd,
    _In_ ULONG Rn,
    _In_ ULONG Lsb,
    _In_ ULONG Width
    )
{
    ULONG Imms;

    Lsb &= 31u;
    if (Lsb + Width >= 32u) {
        A64EmitLsrImm32(Buf, Rd, Rn, Lsb);
        return;
    }
    Imms = Lsb + Width - 1u;
    RawDogEmitU32(Buf,
                  0x53000000u |
                  (Lsb << 16) |
                  ((Imms & 31u) << 10) |
                  ((Rn & 31u) << 5) |
                  (Rd & 31u));
}

FORCEINLINE
VOID
A64EmitPadToOffsetOrAlign(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ SIZE_T MinOffsetBytes,
    _In_ SIZE_T AlignBytes
    )
{
    while (Buf->Length < MinOffsetBytes && !Buf->Overflow) {
        RawDogEmitU32(Buf, 0xD503201Fu); // nop
    }
    if (AlignBytes > 4u) {
        while ((Buf->Length & (AlignBytes - 1u)) != 0u && !Buf->Overflow) {
            RawDogEmitU32(Buf, 0xD503201Fu); // nop
        }
    }
}

//
// Loads constant seeds/masks into volatile GPRs:
//   x9  = AssignedBase
//   x10 = Assigned2Base (loaded only when UseBipartite && Base2 != Base1)
//   w11 = Seed1
//   w12 = Seed2
//   w13 = Seed4
//   w14 = Seed5
//   w15 = Bank1Vertices (FastRange) or HashMask (NEON or non-contiguous)
//   w16 = IndexMask (only when non-contiguous and not omitted)
//   w17 = Bank2Vertices (asymmetric FastRange only)
//
static
VOID
A64EmitLoadConstants(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ BOOLEAN NeedNeonMasks
    )
{
    ULONG HashMaskWidth;
    ULONG IndexMaskWidth;

    HashMaskWidth = A64ContiguousMaskWidth(Spec->HashMask);
    IndexMaskWidth = A64ContiguousMaskWidth(Spec->IndexMask);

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
        A64EmitMovImm32(Buf, 15u, Spec->Bank1Vertices);
        if (Spec->Bank2Vertices != Spec->Bank1Vertices) {
            A64EmitMovImm32(Buf, 17u, Spec->Bank2Vertices);
        }
    } else if (Spec->HasHashMask &&
               (NeedNeonMasks ||
                (Spec->HashMask != 0xFFFFFFFFu && HashMaskWidth == 0u))) {
        A64EmitMovImm32(Buf, 15u, Spec->HashMask);
    }
    if (!Spec->OmitIndexMask &&
        Spec->IndexMask != 0xFFFFFFFFu &&
        IndexMaskWidth == 0u) {
        A64EmitMovImm32(Buf, 16u, Spec->IndexMask);
    }
}

static
VOID
A64EmitFinalizeCombinedReg(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG Reg
    )
{
    ULONG IndexMaskWidth;

    if (!Spec->OmitIndexMask) {
        if (Spec->IndexMask == 0xFFFFFFFFu) {
            return;
        }
        IndexMaskWidth = A64ContiguousMaskWidth(Spec->IndexMask);
        if (IndexMaskWidth != 0u) {
            A64EmitUbfx32(Buf, Reg, Reg, 0u, IndexMaskWidth);
        } else {
            A64EmitAnd32(Buf, Reg, Reg, 16u);
        }
    } else if (Spec->UseAssigned16) {
        A64EmitUbfx32(Buf, Reg, Reg, 0u, 16u);
    }
}

static
VOID
A64EmitLookupAndCombineRegs(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG DstReg,
    _In_ ULONG V1Reg,
    _In_ ULONG V2Reg
    )
{
    ULONG Base2Reg;

    Base2Reg = (Spec->UseBipartite && Spec->Assigned2Base != Spec->AssignedBase)
        ? 10u
        : 9u;

    //
    // Issue cold/wide Bank 2 load first ahead of hot Bank 1 load.
    //

    if (!Spec->UseAssigned16) {
        RawDogEmitU32(Buf,
                      0xB8605800u |
                      ((V2Reg & 31u) << 16) |
                      (Base2Reg << 5) |
                      (V2Reg & 31u));
        RawDogEmitU32(Buf,
                      0xB8605800u |
                      ((V1Reg & 31u) << 16) |
                      (9u << 5) |
                      (DstReg & 31u));
    } else {
        RawDogEmitU32(Buf,
                      0x78605800u |
                      ((V2Reg & 31u) << 16) |
                      (Base2Reg << 5) |
                      (V2Reg & 31u));
        RawDogEmitU32(Buf,
                      0x78605800u |
                      ((V1Reg & 31u) << 16) |
                      (9u << 5) |
                      (DstReg & 31u));
    }

    A64EmitAdd32(Buf, DstReg, DstReg, V2Reg);
    A64EmitFinalizeCombinedReg(Buf, Spec, DstReg);
}

static
VOID
A64EmitScalarVerticesToRegs(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG KeyReg,
    _In_ ULONG V1Reg,
    _In_ ULONG V2Reg
    )
{
    ULONG HashMaskWidth;

    HashMaskWidth = Spec->HasHashMask
        ? A64ContiguousMaskWidth(Spec->HashMask)
        : 0u;

    if (Spec->HasPreXorShift) {
        A64EmitEorLsrImm32(Buf, V2Reg, KeyReg, Spec->Rot2);
        A64EmitEorLsrImm32(Buf, V1Reg, KeyReg, Spec->Rot1);
        A64EmitMul32(Buf, V2Reg, V2Reg, 12u);
        A64EmitMul32(Buf, V1Reg, V1Reg, 11u);
    } else {
        A64EmitMul32(Buf, V2Reg, KeyReg, 12u);
        A64EmitMul32(Buf, V1Reg, KeyReg, 11u);
        if (Spec->HasRot2) {
            A64EmitRorImm32(Buf, V2Reg, V2Reg, Spec->Rot2);
        } else if (Spec->HasPostXorShift) {
            A64EmitEorLsrImm32(Buf, V2Reg, V2Reg, Spec->Rot2);
        }
        if (Spec->HasRot1) {
            A64EmitRorImm32(Buf, V1Reg, V1Reg, Spec->Rot1);
        } else if (Spec->HasPostXorShift) {
            A64EmitEorLsrImm32(Buf, V1Reg, V1Reg, Spec->Rot1);
        }
        if (Spec->HasSeed5) {
            A64EmitMul32(Buf, V2Reg, V2Reg, 14u);
        }
        if (Spec->HasSeed4) {
            A64EmitMul32(Buf, V1Reg, V1Reg, 13u);
        }
    }

    if (Spec->HasHashMask && HashMaskWidth != 0u) {
        A64EmitUbfx32(Buf, V2Reg, V2Reg, Spec->Shift2, HashMaskWidth);
        A64EmitUbfx32(Buf, V1Reg, V1Reg, Spec->Shift1, HashMaskWidth);
    } else {
        A64EmitLsrImm32(Buf, V2Reg, V2Reg, Spec->Shift2);
        A64EmitLsrImm32(Buf, V1Reg, V1Reg, Spec->Shift1);
        if (Spec->HasHashMask && Spec->HashMask != 0xFFFFFFFFu) {
            A64EmitAnd32(Buf, V2Reg, V2Reg, 15u);
            A64EmitAnd32(Buf, V1Reg, V1Reg, 15u);
        }
    }

    if (Spec->UseFastRange) {
        ULONG Range2 = (Spec->Bank2Vertices == Spec->Bank1Vertices) ? 15u : 17u;

        RawDogEmitU32(Buf,
                      0x9BA07C00u |
                      (Range2 << 16) |
                      ((V2Reg & 31u) << 5) |
                      (V2Reg & 31u));
        RawDogEmitU32(Buf,
                      0x9BA07C00u |
                      (15u << 16) |
                      ((V1Reg & 31u) << 5) |
                      (V1Reg & 31u));
        RawDogEmitU32(Buf,
                      0xD360FC00u |
                      ((V2Reg & 31u) << 5) |
                      (V2Reg & 31u));
        RawDogEmitU32(Buf,
                      0xD360FC00u |
                      ((V1Reg & 31u) << 5) |
                      (V1Reg & 31u));
    }
}

static
VOID
A64EmitScalarFromKeyRegToDst(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG KeyReg,
    _In_ ULONG DstReg,
    _In_ ULONG V2ScratchReg
    )
{
    A64EmitScalarVerticesToRegs(Buf, Spec, KeyReg, DstReg, V2ScratchReg);
    A64EmitLookupAndCombineRegs(Buf, Spec, DstReg, DstReg, V2ScratchReg);
}

// NEON 4S helpers (v0..v7 and v16..v31 are volatile on all ARM64 ABIs)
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
    if (Shift == 0u) {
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
    if (Shift == 0u) {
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
    if (Rot == 0u) {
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
        A64NeonDup4SFromW(Buf, 7u, 15u); // Bank1Vertices
        if (Spec->Bank2Vertices != Spec->Bank1Vertices) {
            A64NeonDup4SFromW(Buf, 16u, 17u); // Bank2Vertices
        }
    }
}

FORCEINLINE
VOID
A64NeonFastRange4S(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ ULONG VReg,
    _In_ ULONG VRange,
    _In_ ULONG VScratchLo,
    _In_ ULONG VScratchHi
    )
{
    // umull VScratchLo.2d, VReg.2s, VRange.2s
    RawDogEmitU32(Buf,
                  0x2EA0C000u |
                  ((VRange & 31u) << 16) |
                  ((VReg & 31u) << 5) |
                  (VScratchLo & 31u));
    // umull2 VScratchHi.2d, VReg.4s, VRange.4s
    RawDogEmitU32(Buf,
                  0x6EA0C000u |
                  ((VRange & 31u) << 16) |
                  ((VReg & 31u) << 5) |
                  (VScratchHi & 31u));
    // uzp2 VReg.4s, VScratchLo.4s, VScratchHi.4s
    RawDogEmitU32(Buf,
                  0x4E805800u |
                  ((VScratchHi & 31u) << 16) |
                  ((VScratchLo & 31u) << 5) |
                  (VReg & 31u));
}

//
// Emits one 4-lane NEON block at byte offset BlockIdx * 16 from x0 (Keys)
// using fmov/lsr/umov lane extraction, 8 GPR table loads (ldrh/ldr), integer
// add + UBFX/AND masking, and two paired 64-bit stp stores to x1 (Outputs).
//
static
VOID
A64EmitNeonBlock4(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG BlockIdx
    )
{
    ULONG Base2Reg;
    ULONG ScratchVec;
    ULONG LaneReg;
    BOOLEAN Asymmetric;

    //
    // Keep v16 live across blocks and w17 live into the scalar tail.
    // Asymmetric FastRange omits the index mask, freeing w16 for lane 1.
    //

    Asymmetric = (Spec->UseFastRange &&
                  Spec->Bank2Vertices != Spec->Bank1Vertices);
    ScratchVec = Asymmetric ? 19u : 16u;
    LaneReg = Asymmetric ? 16u : 17u;
    Base2Reg = (Spec->UseBipartite &&
                Spec->Assigned2Base != Spec->AssignedBase)
        ? 10u
        : 9u;

    // ldr q0, [x0, #(BlockIdx * 16)]
    RawDogEmitU32(Buf,
                  0x3DC00000u | ((BlockIdx & 0xFFFu) << 10) | (0u << 5) | 0u);

    if (Spec->HasPreXorShift) {
        if ((Spec->Rot1 & 31u) == 0u) {
            A64NeonEor16B(Buf, 1u, 1u, 1u);
        } else {
            A64NeonUshr4S(Buf, 1u, 0u, Spec->Rot1);
            A64NeonEor16B(Buf, 1u, 0u, 1u);
        }
        if ((Spec->Rot2 & 31u) == 0u) {
            A64NeonEor16B(Buf, 2u, 2u, 2u);
        } else {
            A64NeonUshr4S(Buf, 2u, 0u, Spec->Rot2);
            A64NeonEor16B(Buf, 2u, 0u, 2u);
        }
        A64NeonMul4S(Buf, 1u, 1u, 3u);
        A64NeonMul4S(Buf, 2u, 2u, 4u);
        A64NeonUshr4S(Buf, 1u, 1u, Spec->Shift1);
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
            A64NeonRor4S(Buf, 2u, ScratchVec, Spec->Rot2);
        } else if (Spec->HasPostXorShift) {
            if ((Spec->Rot2 & 31u) == 0u) {
                A64NeonEor16B(Buf, 2u, 2u, 2u);
            } else {
                A64NeonUshr4S(Buf, ScratchVec, 2u, Spec->Rot2);
                A64NeonEor16B(Buf, 2u, 2u, ScratchVec);
            }
        }
        if (Spec->HasSeed5) {
            A64NeonMul4S(Buf, 2u, 2u, 6u);
        }
        A64NeonUshr4S(Buf, 2u, 2u, Spec->Shift2);
    }

    if (Spec->HasHashMask && Spec->HashMask != 0xFFFFFFFFu) {
        A64NeonAnd16B(Buf, 1u, 1u, 5u);
        A64NeonAnd16B(Buf, 2u, 2u, 5u);
    }

    if (Spec->UseFastRange) {
        A64NeonFastRange4S(Buf, 1u, 7u, 0u, ScratchVec);
        A64NeonFastRange4S(Buf, 2u, Asymmetric ? 16u : 7u, 17u, 18u);
    }

    //
    // Extract all 8 vertex indices via 2 fmov + 2 lsr + 4 umov (6 SIMD->GPR
    // transfers total, zero SIMD ins shuffles), issue 8 parallel GPR loads,
    // combine + UBFX mask on the integer ALUs while NEON pipes hash the next
    // block, and emit two paired 64-bit STP stores.
    //
    RawDogEmitU32(Buf, 0x9E660023u); // fmov x3, d1  (w3=v1[0], x3>>32=v1[1])
    RawDogEmitU32(Buf, 0x9E660047u); // fmov x7, d2  (w7=v2[0], x7>>32=v2[1])
    RawDogEmitU32(Buf, 0xD360FC64u); // lsr  x4, x3, #32
    RawDogEmitU32(Buf, 0xD360FCE0u | LaneReg); // lsr LaneReg, x7, #32
    RawDogEmitU32(Buf, 0x0E143C25u); // umov w5, v1.s[2]
    RawDogEmitU32(Buf, 0x0E143C48u); // umov w8, v2.s[2]

    if (Spec->UseAssigned16) {
        // Issue cold/wide Bank 2 loads ahead of hot Bank 1 loads on each lane.
        RawDogEmitU32(Buf, 0x78605800u | (7u << 16) | (Base2Reg << 5) | 7u);
        RawDogEmitU32(Buf, 0x78605800u | (3u << 16) | (9u << 5) | 3u);
        RawDogEmitU32(Buf,
                      0x78605800u |
                      (LaneReg << 16) |
                      (Base2Reg << 5) |
                      LaneReg);
        RawDogEmitU32(Buf, 0x78605800u | (4u << 16) | (9u << 5) | 4u);
        RawDogEmitU32(Buf, 0x0E1C3C26u); // umov w6, v1.s[3]
        A64EmitAdd32(Buf, 3u, 3u, 7u);
        RawDogEmitU32(Buf, 0x0E1C3C47u); // umov w7, v2.s[3]
        RawDogEmitU32(Buf, 0x78605800u | (8u << 16) | (Base2Reg << 5) | 8u);
        RawDogEmitU32(Buf, 0x78605800u | (5u << 16) | (9u << 5) | 5u);
        RawDogEmitU32(Buf, 0x78605800u | (7u << 16) | (Base2Reg << 5) | 7u);
        RawDogEmitU32(Buf, 0x78605800u | (6u << 16) | (9u << 5) | 6u);
        A64EmitAdd32(Buf, 4u, 4u, LaneReg);
        A64EmitAdd32(Buf, 5u, 5u, 8u);
        A64EmitAdd32(Buf, 6u, 6u, 7u);
    } else {
        // Issue cold/wide Bank 2 loads ahead of hot Bank 1 loads on each lane.
        RawDogEmitU32(Buf, 0xB8605800u | (7u << 16) | (Base2Reg << 5) | 7u);
        RawDogEmitU32(Buf, 0xB8605800u | (3u << 16) | (9u << 5) | 3u);
        RawDogEmitU32(Buf,
                      0xB8605800u |
                      (LaneReg << 16) |
                      (Base2Reg << 5) |
                      LaneReg);
        RawDogEmitU32(Buf, 0xB8605800u | (4u << 16) | (9u << 5) | 4u);
        RawDogEmitU32(Buf, 0x0E1C3C26u); // umov w6, v1.s[3]
        A64EmitAdd32(Buf, 3u, 3u, 7u);
        RawDogEmitU32(Buf, 0x0E1C3C47u); // umov w7, v2.s[3]
        RawDogEmitU32(Buf, 0xB8605800u | (8u << 16) | (Base2Reg << 5) | 8u);
        RawDogEmitU32(Buf, 0xB8605800u | (5u << 16) | (9u << 5) | 5u);
        RawDogEmitU32(Buf, 0xB8605800u | (7u << 16) | (Base2Reg << 5) | 7u);
        RawDogEmitU32(Buf, 0xB8605800u | (6u << 16) | (9u << 5) | 6u);
        A64EmitAdd32(Buf, 4u, 4u, LaneReg);
        A64EmitAdd32(Buf, 5u, 5u, 8u);
        A64EmitAdd32(Buf, 6u, 6u, 7u);
    }

    A64EmitFinalizeCombinedReg(Buf, Spec, 3u);
    A64EmitFinalizeCombinedReg(Buf, Spec, 4u);
    A64EmitFinalizeCombinedReg(Buf, Spec, 5u);
    A64EmitFinalizeCombinedReg(Buf, Spec, 6u);

    // Paired 64-bit stores: stp w3, w4 and stp w5, w6 to [x1 + BlockIdx * 16].
    RawDogEmitU32(Buf,
                  0x29000000u |
                  (((BlockIdx * 4u) & 0x7Fu) << 15) |
                  (4u << 10) |
                  (1u << 5) |
                  3u);
    RawDogEmitU32(Buf,
                  0x29000000u |
                  (((BlockIdx * 4u + 2u) & 0x7Fu) << 15) |
                  (6u << 10) |
                  (1u << 5) |
                  5u);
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
    if (Buf->Overflow || BranchOffset + 4u > Buf->Length) {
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
    RawDogEmitU32(&Buf, 0xD503245Fu); // bti c
    A64EmitLoadConstants(&Buf, Spec, FALSE);
    A64EmitScalarFromKeyRegToDst(&Buf, Spec, 0u, 0u, 4u);
    RawDogEmitU32(&Buf, 0xD65F03C0u); // ret

    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
}

_Use_decl_annotations_
HRESULT
RawDogEmitVectorFixedPtrEx(
    PCRAWDOG_EMIT_SPEC Spec,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    PVOID UnwindEntry,
    PBYTE *CodeOut
    )
{
    BYTE Storage[2048];
    RAWDOG_EMIT_BUFFER Buf;
    ULONG Blocks;
    ULONG BlockIdx;
    ULONG Lane;
    BOOLEAN UseNeon;

    UNREFERENCED_PARAMETER(UnwindEntry);

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    if (VectorWidth != 4u && VectorWidth != 8u && VectorWidth != 16u) {
        return PH_E_NOT_IMPLEMENTED;
    }

    UseNeon = (Isa != PerfectHashJitMaxIsaAuto);
    RawDogBufInit(&Buf, Storage, sizeof(Storage));
    RawDogEmitU32(&Buf, 0xD503245Fu); // bti c
    A64EmitLoadConstants(&Buf, Spec, UseNeon);

    if (!UseNeon) {
        for (Lane = 0u; Lane < VectorWidth; Lane++) {
            // ldr w5, [x0, #(Lane * 4)]
            RawDogEmitU32(
                &Buf,
                0xB9400000u | ((Lane & 0xFFFu) << 10) | (0u << 5) | 5u
            );
            A64EmitScalarFromKeyRegToDst(&Buf, Spec, 5u, 3u, 4u);
            // str w3, [x1, #(Lane * 4)]
            RawDogEmitU32(
                &Buf,
                0xB9000000u | ((Lane & 0xFFFu) << 10) | (1u << 5) | 3u
            );
        }
        RawDogEmitU32(&Buf, 0xD65F03C0u); // ret
        return RawDogFinalizeExecutableCode(&Buf, CodeOut);
    }

    Blocks = VectorWidth >> 2;
    A64EmitNeonBroadcasts(&Buf, Spec);
    for (BlockIdx = 0u; BlockIdx < Blocks; BlockIdx++) {
        A64EmitNeonBlock4(&Buf, Spec, BlockIdx);
    }
    RawDogEmitU32(&Buf, 0xD65F03C0u); // ret

    return RawDogFinalizeExecutableCode(&Buf, CodeOut);
}

_Use_decl_annotations_
HRESULT
RawDogEmitIndex32BatchEx(
    PCRAWDOG_EMIT_SPEC Spec,
    ULONG VectorWidth,
    PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    PVOID UnwindEntry,
    PBYTE *CodeOut
    )
{
    BYTE Storage[4096];
    RAWDOG_EMIT_BUFFER Buf;
    SIZE_T CbzPatch;
    SIZE_T SkipVecPatch = 0;
    SIZE_T SkipScalar2xPatch = 0;
    SIZE_T SkipTailPatch = 0;
    SIZE_T VecLoopTop;
    SIZE_T Scalar2xLoopTop;
    SIZE_T TailLoopTop;
    SIZE_T BackBranch;
    SIZE_T TailBackBranch;
    BOOLEAN HasVecLoop;
    ULONG Blocks;
    ULONG BlockIdx;
    ULONG Base2Reg;

    UNREFERENCED_PARAMETER(UnwindEntry);

    if (!ARGUMENT_PRESENT(Spec) || !ARGUMENT_PRESENT(CodeOut)) {
        return E_POINTER;
    }

    if (VectorWidth != 1u && VectorWidth != 4u &&
        VectorWidth != 8u && VectorWidth != 16u) {
        return PH_E_NOT_IMPLEMENTED;
    }

    HasVecLoop = (VectorWidth >= 4u && Isa != PerfectHashJitMaxIsaAuto);
    Blocks = VectorWidth >> 2;
    Base2Reg = (Spec->UseBipartite &&
                Spec->Assigned2Base != Spec->AssignedBase)
        ? 10u
        : 9u;

    RawDogBufInit(&Buf, Storage, sizeof(Storage));
    RawDogEmitU32(&Buf, 0xD503245Fu); // bti c

    // cbz x2, .done
    CbzPatch = Buf.Length;
    RawDogEmitU32(&Buf, 0xB4000002u);

    A64EmitLoadConstants(&Buf, Spec, HasVecLoop);

    if (HasVecLoop) {
        // cmp x2, #VectorWidth; b.lo .tail_check
        RawDogEmitU32(&Buf, 0xF100005Fu | ((VectorWidth & 0xFFFu) << 10));
        SkipVecPatch = Buf.Length;
        RawDogEmitU32(&Buf, 0x54000003u);

        A64EmitNeonBroadcasts(&Buf, Spec);

        //
        // Keep VecLoopTop at a fixed 128-byte (32-instruction) cache-aligned
        // offset so variable-length MOVK prologues never shift hot branch PCs
        // when virtual pages are recycled across compilations.
        //
        A64EmitPadToOffsetOrAlign(&Buf, 128u, 64u);

        VecLoopTop = Buf.Length;
        for (BlockIdx = 0u; BlockIdx < Blocks; BlockIdx++) {
            A64EmitNeonBlock4(&Buf, Spec, BlockIdx);
        }

        // Advance x0/x1 by VectorWidth * 4 and decrement x2 by VectorWidth.
        RawDogEmitU32(&Buf,
                      0x91000000u | (((VectorWidth * 4u) & 0xFFFu) << 10));
        RawDogEmitU32(&Buf,
                      0x91000021u | (((VectorWidth * 4u) & 0xFFFu) << 10));
        RawDogEmitU32(&Buf, 0xD1000042u | ((VectorWidth & 0xFFFu) << 10));

        // cmp x2, #VectorWidth; b.hs VecLoopTop
        RawDogEmitU32(&Buf, 0xF100005Fu | ((VectorWidth & 0xFFFu) << 10));
        BackBranch = Buf.Length;
        RawDogEmitU32(&Buf, 0x54000002u);
        A64PatchImm19(&Buf, BackBranch, VecLoopTop);

        A64PatchImm19(&Buf, SkipVecPatch, Buf.Length);
        SkipTailPatch = Buf.Length;
        RawDogEmitU32(&Buf, 0xB4000002u); // cbz x2, .done
        A64EmitPadToOffsetOrAlign(&Buf, 0u, 32u);
    } else {
        // cmp x2, #2; b.lo .tail1
        RawDogEmitU32(&Buf, 0xF100085Fu);
        SkipScalar2xPatch = Buf.Length;
        RawDogEmitU32(&Buf, 0x54000003u);

        A64EmitPadToOffsetOrAlign(&Buf, 128u, 64u);
        Scalar2xLoopTop = Buf.Length;

        // ldp w5, w6, [x0], #8
        RawDogEmitU32(&Buf, 0x28C11805u);
        A64EmitScalarVerticesToRegs(&Buf, Spec, 5u, 3u, 4u);
        A64EmitScalarVerticesToRegs(&Buf, Spec, 6u, 7u, 8u);

        if (!Spec->UseAssigned16) {
            RawDogEmitU32(&Buf,
                          0xB8605800u | (4u << 16) | (Base2Reg << 5) | 4u);
            RawDogEmitU32(&Buf, 0xB8605800u | (3u << 16) | (9u << 5) | 3u);
            RawDogEmitU32(&Buf,
                          0xB8605800u | (8u << 16) | (Base2Reg << 5) | 8u);
            RawDogEmitU32(&Buf, 0xB8605800u | (7u << 16) | (9u << 5) | 7u);
        } else {
            RawDogEmitU32(&Buf,
                          0x78605800u | (4u << 16) | (Base2Reg << 5) | 4u);
            RawDogEmitU32(&Buf, 0x78605800u | (3u << 16) | (9u << 5) | 3u);
            RawDogEmitU32(&Buf,
                          0x78605800u | (8u << 16) | (Base2Reg << 5) | 8u);
            RawDogEmitU32(&Buf, 0x78605800u | (7u << 16) | (9u << 5) | 7u);
        }

        A64EmitAdd32(&Buf, 3u, 3u, 4u);
        A64EmitAdd32(&Buf, 7u, 7u, 8u);
        A64EmitFinalizeCombinedReg(&Buf, Spec, 3u);
        A64EmitFinalizeCombinedReg(&Buf, Spec, 7u);

        // stp w3, w7, [x1], #8; sub x2, #2; cmp x2, #2; b.hs Scalar2xLoopTop
        RawDogEmitU32(&Buf, 0x28811C23u);
        RawDogEmitU32(&Buf, 0xD1000842u);
        RawDogEmitU32(&Buf, 0xF100085Fu);
        BackBranch = Buf.Length;
        RawDogEmitU32(&Buf, 0x54000002u);
        A64PatchImm19(&Buf, BackBranch, Scalar2xLoopTop);

        A64PatchImm19(&Buf, SkipScalar2xPatch, Buf.Length);
        SkipTailPatch = Buf.Length;
        RawDogEmitU32(&Buf, 0xB4000002u); // cbz x2, .done
        A64EmitPadToOffsetOrAlign(&Buf, 0u, 32u);
    }

    TailLoopTop = Buf.Length;
    // ldr w5, [x0]
    RawDogEmitU32(&Buf, 0xB9400005u);
    A64EmitScalarFromKeyRegToDst(&Buf, Spec, 5u, 3u, 4u);
    // str w3, [x1]
    RawDogEmitU32(&Buf, 0xB9000023u);
    // add x0, x0, #4; add x1, x1, #4; subs x2, x2, #1; b.ne TailLoopTop
    RawDogEmitU32(&Buf, 0x91001000u);
    RawDogEmitU32(&Buf, 0x91001021u);
    RawDogEmitU32(&Buf, 0xF1000442u);
    TailBackBranch = Buf.Length;
    RawDogEmitU32(&Buf, 0x54000001u);
    A64PatchImm19(&Buf, TailBackBranch, TailLoopTop);

    A64PatchImm19(&Buf, SkipTailPatch, Buf.Length);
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
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    if (Table->Flags.UseAes) {
        //
        // v24..v28 do not overlap the saved pairs or D32's d0.
        // AESE takes the whitening key before substitution. Fold
        // both halves, then apply the folded final key from v26.
        //

        if (Table->KeySizeInBytes == 16) {
            RawDogEmitU32(Buf, 0x3CC1041Bu); // ldr q27, [x0], #16
        } else if (Table->KeySizeInBytes == 8) {
            RawDogEmitU32(Buf, 0xFC40841Bu); // ldr d27, [x0], #8
        } else {
            RawDogEmitU32(Buf, 0xBC40441Bu); // ldr s27, [x0], #4
        }
        if (Table->KeySizeInBytes < 16) {
            RawDogEmitU32(Buf, 0x4EA00B7Cu); // rev64 v28.4s, v27.4s
            RawDogEmitU32(Buf, 0x4EDC3B7Bu); // zip1 v27.2d, v27.2d, v28.2d
        }
        RawDogEmitU32(Buf, 0x4E284B1Bu); // aese v27.16b, v24.16b
        RawDogEmitU32(Buf, 0x4E286B7Bu); // aesmc v27.16b, v27.16b
        RawDogEmitU32(Buf, 0x4E284B3Bu); // aese v27.16b, v25.16b
        RawDogEmitU32(Buf, 0x4E286B7Bu); // aesmc v27.16b, v27.16b
        RawDogEmitU32(Buf, 0x6E1B437Cu); // ext v28.16b, v27.16b, v27.16b, #8
        RawDogEmitU32(Buf, 0x6E3C1F7Bu); // eor v27.16b, v27.16b, v28.16b
        RawDogEmitU32(Buf, 0x6E3A1F7Bu); // eor v27.16b, v27.16b, v26.16b
        RawDogEmitU32(Buf, 0x9E66036Du); // fmov x13, d27
    } else {
        // Load one original-width key and advance the input.
        RawDogEmitU32(Buf, Table->KeySizeInBytes == 8 ?
                           0xF840840Du : 0xB840440Du);
        RawDogEmitU32(Buf, 0xCA0301ADu);  // eor x13, x13, x3
        RawDogEmitU32(Buf, 0xCA4D79ADu);  // eor x13, x13, x13, lsr #30
        RawDogEmitU32(Buf, 0x9B047DADu);  // mul x13, x13, x4
        RawDogEmitU32(Buf, 0xCA4D6DADu);  // eor x13, x13, x13, lsr #27
        RawDogEmitU32(Buf, 0x9B057DADu);  // mul x13, x13, x5
        RawDogEmitU32(Buf, 0xCA4D7DADu);  // eor x13, x13, x13, lsr #31
    }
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
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    RawDogEmitU32(Buf, 0x3870694Fu);  // ldrb w15, [x10, x16]
    if (RawDogPilotTableless(Table)) {
        RawDogEmitU32(Buf, 0x910005EFu);  // add x15, x15, #1
        RawDogEmitU32(Buf, 0x9B0C7DEFu);  // mul x15, x15, x12
        RawDogEmitU32(Buf, 0xB24001EFu);  // orr x15, x15, #1
    } else {
        RawDogEmitU32(Buf, 0xF86F798Fu);  // ldr x15, [x12, x15, lsl #3]
    }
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
// Locate the vector starting at x13. Leave its hash, part and absolute
// bucket in z0, z2 and z3. Only p0 lanes may issue memory operations.
// p2 caps the vector at the requested width, even on wider machines.
//

static
VOID
A64EmitPilotSve2Locate(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ BOOLEAN Prefetch
    )
{
    RawDogEmitU32(Buf, 0x25E21DA0u);  // whilelo p0.d, x13, x2
    RawDogEmitU32(Buf, 0x25024000u);  // and p0.b, p0/z, p0.b, p2.b
    if (Table->Flags.UseAes) {
        //
        // p2 allows at most two keys. A predicated structure load
        // deinterleaves full pairs, even at the one-key tail. Shorter
        // keys supply rotated high halves in v28. Pack the two folded
        // hashes into the active low 128 bits of z0.
        //

        if (Table->KeySizeInBytes == 16) {
            RawDogEmitU32(Buf, 0x8B0D1005u); // add x5, x0, x13, lsl #4
            RawDogEmitU32(Buf, 0xA5A0E0BBu); // ld2d {z27.d,z28.d}, p0/z, [x5]
        } else {
            // ld1d/ld1w z27.d, p0/z, [x0, x13, lsl #3/#2]
            RawDogEmitU32(Buf, Table->KeySizeInBytes == 8 ?
                               0xA5ED401Bu : 0xA56D401Bu);
            RawDogEmitU32(Buf, 0x4EA00B7Cu); // rev64 v28.4s, v27.4s
        }
        RawDogEmitU32(Buf, 0x4EDC3B60u); // zip1 v0.2d, v27.2d, v28.2d
        RawDogEmitU32(Buf, 0x4EDC7B61u); // zip2 v1.2d, v27.2d, v28.2d
        RawDogEmitU32(Buf, 0x4E284B00u); // aese v0.16b, v24.16b
        RawDogEmitU32(Buf, 0x4E286800u); // aesmc v0.16b, v0.16b
        RawDogEmitU32(Buf, 0x4E284B01u); // aese v1.16b, v24.16b
        RawDogEmitU32(Buf, 0x4E286821u); // aesmc v1.16b, v1.16b
        RawDogEmitU32(Buf, 0x4E284B20u); // aese v0.16b, v25.16b
        RawDogEmitU32(Buf, 0x4E286800u); // aesmc v0.16b, v0.16b
        RawDogEmitU32(Buf, 0x4E284B21u); // aese v1.16b, v25.16b
        RawDogEmitU32(Buf, 0x4E286821u); // aesmc v1.16b, v1.16b
        RawDogEmitU32(Buf, 0x4EC1181Bu); // uzp1 v27.2d, v0.2d, v1.2d
        RawDogEmitU32(Buf, 0x4EC15800u); // uzp2 v0.2d, v0.2d, v1.2d
        RawDogEmitU32(Buf, 0x6E3B1C00u); // eor v0.16b, v0.16b, v27.16b
        RawDogEmitU32(Buf, 0x6E3A1C00u); // eor v0.16b, v0.16b, v26.16b
    } else {
        // LD1D or zero-extended LD1W, indexed by x13 in elements.
        RawDogEmitU32(Buf, Table->KeySizeInBytes == 8 ?
                           0xA5ED4000u : 0xA56D4000u);
        RawDogEmitU32(Buf, 0x04B03000u);  // eor z0.d, z0.d, z16.d
        RawDogEmitU32(Buf, 0x04E29401u);  // lsr z1.d, z0.d, #0x1e
        RawDogEmitU32(Buf, 0x04A13000u);  // eor z0.d, z0.d, z1.d
        RawDogEmitU32(Buf, 0x04D00220u);  // mul z0.d, p0/m, z0.d, z17.d
        RawDogEmitU32(Buf, 0x04E59401u);  // lsr z1.d, z0.d, #0x1b
        RawDogEmitU32(Buf, 0x04A13000u);  // eor z0.d, z0.d, z1.d
        RawDogEmitU32(Buf, 0x04D00240u);  // mul z0.d, p0/m, z0.d, z18.d
        RawDogEmitU32(Buf, 0x04E19401u);  // lsr z1.d, z0.d, #0x1f
        RawDogEmitU32(Buf, 0x04A13000u);  // eor z0.d, z0.d, z1.d
    }

    //
    // Multiply the top word of each hash by NumParts. The top word
    // of the product is the part. The bottom word is the remainder.
    // UMULLB ignores the top words when squaring and scaling the skew.
    //

    RawDogEmitU32(Buf, 0x45D37C01u);  // umullt z1.d, z0.s, z19.s
    RawDogEmitU32(Buf, 0x04E09422u);  // lsr z2.d, z1.d, #32
    RawDogEmitU32(Buf, 0x45C17823u);  // umullb z3.d, z1.s, z1.s
    RawDogEmitU32(Buf, 0x04E09463u);  // lsr z3.d, z3.d, #0x20
    RawDogEmitU32(Buf, 0x04FE9464u);  // lsr z4.d, z3.d, #0x2
    RawDogEmitU32(Buf, 0x04E40463u);  // sub z3.d, z3.d, z4.d
    RawDogEmitU32(Buf, 0x047E9421u);  // lsr z1.s, z1.s, #2
    RawDogEmitU32(Buf, 0x04A10063u);  // add z3.s, z3.s, z1.s
    RawDogEmitU32(Buf, 0x45D47863u);  // umullb z3.d, z3.s, z20.s
    RawDogEmitU32(Buf, 0x04E09463u);  // lsr z3.d, z3.d, #0x20
    RawDogEmitU32(Buf, 0x04D44043u);  // mla z3.d, p0/m, z2.d, z20.d
    if (Prefetch) {
        RawDogEmitU32(Buf, 0xC4638140u); // prfb pldl1keep, p0, [x10, z3.d]
    }
}

static
VOID
A64EmitPilotSve2Gather(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    RawDogEmitU32(Buf, 0xC447CD47u);  // ld1b {z7.d}, p3/z, [x10, z7.d]
    if (RawDogPilotTableless(Table)) {
        RawDogEmitU32(Buf, 0x25E0C027u); // add z7.d, z7.d, #1
        RawDogEmitU32(Buf, 0x04D00EE7u); // mul z7.d, p3/m, z7.d, z23.d
        RawDogEmitU32(Buf, 0x05020007u); // orr z7.d, z7.d, #1
    } else {
        RawDogEmitU32(Buf, 0xC5E7CD87u); // ld1d z7.d, p3/z, [x12,z7.d,lsl #3]
    }
}

//
// Resolve the older vector at x16 under its own predicate p3. EORBT
// folds each pair of 32-bit words into the bottom word for UMULLB.
// Keep the next vector in z0, z2, z3 and p0 live across the fold.
//

static
VOID
A64EmitPilotSve2Resolve(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf
    )
{
    RawDogEmitU32(Buf, 0x04A730A5u);  // eor z5.d, z5.d, z7.d
    RawDogEmitU32(Buf, 0x04E760A1u);  // mul z1.d, z5.d, z7.d
    RawDogEmitU32(Buf, 0x04D30CE5u);  // umulh z5.d, p3/m, z5.d, z7.d
    RawDogEmitU32(Buf, 0x04A130A5u);  // eor z5.d, z5.d, z1.d
    RawDogEmitU32(Buf, 0x458590A5u);  // eorbt z5.s, z5.s, z5.s
    RawDogEmitU32(Buf, 0x45D578A5u);  // umullb z5.d, z5.s, z21.s
    RawDogEmitU32(Buf, 0x04E094A5u);  // lsr z5.d, z5.d, #32
    RawDogEmitU32(Buf, 0x04D54CC5u);  // mla z5.d, p3/m, z6.d, z21.d
    RawDogEmitU32(Buf, 0x24D60CA1u);  // cmphs p1.d, p3/z, z5.d, z22.d
    RawDogEmitU32(Buf, 0x04F604A1u);  // sub z1.d, z5.d, z22.d
    RawDogEmitU32(Buf, 0xC561C561u);  // ld1w {z1.d}, p1/z, [x11, z1.d, lsl #2]
    RawDogEmitU32(Buf, 0x05E5C425u);  // mov z5.d, p1/m, z1.d
    RawDogEmitU32(Buf, 0xE5704C25u);  // st1w {z5.d}, p3, [x1, x16, lsl #2]
}

//
// D32 uses three arrays of 32 qwords in caller scratch. x15 indexes the
// same lanes for input and output, exactly 32 keys apart. Load the old
// lanes before replacing them with the next hash, part and bucket.
//

static
VOID
A64EmitPilotSve2Load(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    // Start the pilot gather while the new vector is located.
    RawDogEmitU32(Buf, 0xA5EF4C67u);  // ld1d {z7.d}, p3/z, [x3, x15, lsl #3]
    A64EmitPilotSve2Gather(Buf, Table);
    RawDogEmitU32(Buf, 0xA5EF4E25u);  // ld1d {z5.d}, p3/z, [x17, x15, lsl #3]
    RawDogEmitU32(Buf, 0xA5EF4C86u);  // ld1d {z6.d}, p3/z, [x4, x15, lsl #3]
}

static
VOID
A64EmitPilotSve2Fill(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    A64EmitPilotSve2Locate(Buf, Table, TRUE);
    RawDogEmitU32(Buf, 0xE5EF4220u);  // st1d {z0.d}, p0, [x17, x15, lsl #3]
    RawDogEmitU32(Buf, 0xE5EF4082u);  // st1d {z2.d}, p0, [x4, x15, lsl #3]
    RawDogEmitU32(Buf, 0xE5EF4063u);  // st1d {z3.d}, p0, [x3, x15, lsl #3]
    RawDogEmitU32(Buf, 0x8B0E01ADu);  // add x13, x13, x14
}

static
VOID
A64EmitPilotSve2D32(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    SIZE_T NoScratch;
    SIZE_T Short;
    SIZE_T Top;
    SIZE_T Branch;

    C_ASSERT(PH_PILOT_BATCH_SCRATCH_QWORDS >= 3 * 32);

    NoScratch = Buf->Length;
    RawDogEmitU32(Buf, 0xB4000011u);  // cbz x17, NoScratch
    RawDogEmitU32(Buf, 0xF100805Fu);  // cmp x2, #32
    Short = Buf->Length;
    RawDogEmitU32(Buf, 0x54000009u);  // b.ls NoScratch

    RawDogEmitU32(Buf, 0x91040223u);  // add x3, x17, #256
    RawDogEmitU32(Buf, 0x91080224u);  // add x4, x17, #512
    RawDogEmitU32(Buf, 0xD2800010u);  // mov x16, #0
    RawDogEmitU32(Buf, 0x25824843u);  // mov p3.b, p2.b

    // Prime exactly 32 keys before the first pilot gather.
    Top = Buf->Length;
    RawDogEmitU32(Buf, 0x924011AFu);  // and x15, x13, #31
    A64EmitPilotSve2Fill(Buf, Table);
    RawDogEmitU32(Buf, 0xF10081BFu);  // cmp x13, #32
    Branch = Buf->Length;
    RawDogEmitU32(Buf, 0x54000003u);  // b.lo Top
    A64PatchImm19(Buf, Branch, Top);

    //
    // The outgoing vector is always full during refill. The last incoming
    // vector can be partial, so its stores use p0, independently of p3.
    //

    Top = Buf->Length;
    RawDogEmitU32(Buf, 0x924011AFu);  // and x15, x13, #31
    A64EmitPilotSve2Load(Buf, Table);
    A64EmitPilotSve2Fill(Buf, Table);
    A64EmitPilotSve2Resolve(Buf);
    RawDogEmitU32(Buf, 0x8B0E0210u);  // add x16, x16, x14
    RawDogEmitU32(Buf, 0xEB0201BFu);  // cmp x13, x2
    Branch = Buf->Length;
    RawDogEmitU32(Buf, 0x54000003u);  // b.lo Top
    A64PatchImm19(Buf, Branch, Top);

    // Drain the remaining full vectors and any partial last vector.
    Top = Buf->Length;
    RawDogEmitU32(Buf, 0x9240120Fu);  // and x15, x16, #31
    RawDogEmitU32(Buf, 0x25E21E03u);  // whilelo p3.d, x16, x2
    RawDogEmitU32(Buf, 0x25024C63u);  // and p3.b, p3/z, p3.b, p2.b
    A64EmitPilotSve2Load(Buf, Table);
    A64EmitPilotSve2Resolve(Buf);
    RawDogEmitU32(Buf, 0x8B0E0210u);  // add x16, x16, x14
    RawDogEmitU32(Buf, 0xEB02021Fu);  // cmp x16, x2
    Branch = Buf->Length;
    RawDogEmitU32(Buf, 0x54000003u);  // b.lo Top
    A64PatchImm19(Buf, Branch, Top);
    RawDogEmitU32(Buf, 0xD65F03C0u);  // ret

    A64PatchImm19(Buf, NoScratch, Buf->Length);
    A64PatchImm19(Buf, Short, Buf->Length);
}

static
VOID
A64EmitPilotSve2(
    _Inout_ PRAWDOG_EMIT_BUFFER Buf,
    _In_ const PH_PILOT_MPHF_TABLE *Table,
    _In_ ULONG Width,
    _In_ BOOLEAN Prefetch,
    _In_ BOOLEAN DeepPrefetch
    )
{
    SIZE_T Top;
    SIZE_T Branch;

    RawDogEmitU32(Buf, 0xD280000Du);  // mov x13, #0x0
    if (Table->Flags.UseAes) {
        //
        // AdvSIMD writes clear the upper bits of the corresponding
        // SVE registers. Limit both the predicates and the loop step
        // to the two hashes produced by the 128-bit AES instructions.
        //

        if (Width > 2) {
            Width = 2;
        }
    } else {
        RawDogEmitU32(Buf, 0x05E03870u);  // mov z16.d, x3
        RawDogEmitU32(Buf, 0x05E03891u);  // mov z17.d, x4
        RawDogEmitU32(Buf, 0x05E038B2u);  // mov z18.d, x5
    }
    if (RawDogPilotTableless(Table)) {
        RawDogEmitU32(Buf, 0x05E03997u); // mov z23.d, x12
    }
    RawDogEmitU32(Buf, 0x05A038D3u);  // mov z19.s, w6
    RawDogEmitU32(Buf, 0x05E038F4u);  // mov z20.d, x7
    RawDogEmitU32(Buf, 0x05E03915u);  // mov z21.d, x8
    RawDogEmitU32(Buf, 0x05E03936u);  // mov z22.d, x9

    A64EmitMovImm32(Buf, 15, Width);

    //
    // CNTD POW2 rounds the lane count down to a power of two. After
    // capping at Width, the D32 stride divides 32 even at VL = 384.
    // This prevents a single scratch access from crossing a ring wrap.
    //

    if (DeepPrefetch) {
        RawDogEmitU32(Buf, 0x04E0E00Eu);  // cntd x14, pow2
    } else {
        RawDogEmitU32(Buf, 0x04E0E3EEu);  // cntd x14
    }
    RawDogEmitU32(Buf, 0xEB0E01FFu);  // cmp x15, x14
    RawDogEmitU32(Buf, 0x9A8E31EEu);  // csel x14, x15, x14, lo
    RawDogEmitU32(Buf, 0x25EE1FE2u);  // whilelo p2.d, xzr, x14
    if (DeepPrefetch) {
        A64EmitPilotSve2D32(Buf, Table);
    }

    //
    // The scratch-free path also serves short D32 calls and the legacy
    // entry. With prefetch, locate one vector ahead of the pilot gather.
    // The last vector has no successor and goes straight to resolution.
    //

    Top = Buf->Length;
    A64EmitPilotSve2Locate(Buf, Table, Prefetch);
    if (Prefetch) {
        Top = Buf->Length;
    }
    RawDogEmitU32(Buf, 0x04603005u);  // mov z5.d, z0.d
    RawDogEmitU32(Buf, 0x04623046u);  // mov z6.d, z2.d
    RawDogEmitU32(Buf, 0x04633067u);  // mov z7.d, z3.d
    RawDogEmitU32(Buf, 0x25804003u);  // mov p3.b, p0.b
    RawDogEmitU32(Buf, 0xAA0D03F0u);  // mov x16, x13
    RawDogEmitU32(Buf, 0x8B0E01ADu);  // add x13, x13, x14
    if (Prefetch) {
        RawDogEmitU32(Buf, 0xEB0201BFu);  // cmp x13, x2
        Branch = Buf->Length;
        RawDogEmitU32(Buf, 0x54000002u);  // b.hs Last
        A64EmitPilotSve2Locate(Buf, Table, TRUE);
        A64PatchImm19(Buf, Branch, Buf->Length);
    }
    A64EmitPilotSve2Gather(Buf, Table);
    A64EmitPilotSve2Resolve(Buf);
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
    _In_ const PH_PILOT_MPHF_TABLE *Table
    )
{
    ULONG Index;

    for (Index = 0; Index < 16; Index++) {
        A64EmitPilotBucket(Buf, Table);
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
    _In_ const PH_PILOT_MPHF_TABLE *Table,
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
            A64EmitPilotPrefetchBlock(Buf, Table);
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
            A64EmitPilotPrefetchBlock(Buf, Table);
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
                A64EmitPilotBucket(Buf, Table);
                if (!UseNeon) {
                    A64EmitPilotSlot(Buf, Table);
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
            A64EmitPilotSlot(Buf, Table);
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
    A64EmitPilotBucket(Buf, Table);
    A64EmitPilotSlot(Buf, Table);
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
    BOOLEAN UseNeon = FALSE;

    if (!ARGUMENT_PRESENT(Table) || !ARGUMENT_PRESENT(Code)) {
        return E_POINTER;
    }
    ZeroStructPointerInline(Code);
    if (VectorWidth == 0 || VectorWidth > 16 ||
        (VectorWidth & (VectorWidth - 1)) ||
        (Table->KeySizeInBytes != 4 && Table->KeySizeInBytes != 8 &&
         !(Table->Flags.UseAes && Table->KeySizeInBytes == 16)) ||
        Table->NumberOfKeys > UINT32_MAX) {
        return E_INVALIDARG;
    }

    RawDogInitPilotBuffer(&Buffer, Storage, sizeof(Storage));
    if (DeepPrefetch) {
        //
        // Match the x64 entry layout. Only the second entry accepts
        // D32 scratch. The mapping base uses a scratch-free loop.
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
    if (Table->Flags.UseAes) {
        if (!Table->Flags.HardwareAes) {
            return PH_E_NOT_IMPLEMENTED;
        }
        A64EmitMovImm64(&Buffer, 3, (ULONG_PTR)&Table->AesKeys);
        RawDogEmitU32(&Buffer, 0xAD406478u); // ldp q24, q25, [x3]
        A64EmitMovImm64(&Buffer, 5, Table->AesKeys.Round[2][0] ^
                                   Table->AesKeys.Round[2][1]);
        RawDogEmitU32(&Buffer, 0x4E080CBAu); // dup v26.2d, x5
    } else {
        A64EmitMovImm64(&Buffer, 3, Table->GlobalSeed);
        A64EmitMovImm64(&Buffer, 4, 0xBF58476D1CE4E5B9ULL);
        A64EmitMovImm64(&Buffer, 5, 0x94D049BB133111EBULL);
    }
    A64EmitMovImm32(&Buffer, 6, Table->NumParts);
    A64EmitMovImm32(&Buffer, 7, Table->BucketsPerPart);
    A64EmitMovImm32(&Buffer, 8, Table->SlotsPerPart);
    A64EmitMovImm64(&Buffer, 9, Table->NumberOfKeys);
    A64EmitMovImm64(&Buffer, 10, (ULONG_PTR)Table->Pilots);
    A64EmitMovImm64(&Buffer, 11, (ULONG_PTR)Table->Remap);

    A64EmitMovImm64(&Buffer, 12, RawDogPilotTableless(Table) ?
                                 RAWDOG_PILOT_MULTIPLIER :
                                 (ULONG_PTR)RawDogPilotLut);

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

#if defined(PH_HAS_ARM64_NEON)
    UseNeon = (Isa == PerfectHashJitMaxIsaNeon &&
               VectorWidth > 1 && GraphHasNeon());
#endif
    if (DeepPrefetch &&
        (VectorWidth != 16 || (!UseNeon && Isa != PerfectHashJitMaxIsaSve2))) {
        return PH_E_NOT_IMPLEMENTED;
    }
    if (Isa == PerfectHashJitMaxIsaSve2) {
        //
        // A single key needs no predicates, gathers or prefetch
        // pipeline. Both D32 entries share this check.
        //

        if (Table->Flags.UseAes) {
            RawDogEmitU32(&Buffer, 0xF100045Fu); // cmp x2, #1
            Position = Buffer.Length;
            RawDogEmitU32(&Buffer, 0x54000001u); // b.ne Vector
            A64EmitPilotBucket(&Buffer, Table);
            A64EmitPilotSlot(&Buffer, Table);
            RawDogEmitU32(&Buffer, 0xD65F03C0u); // ret
            A64PatchImm19(&Buffer, Position, Buffer.Length);
        }
        Prefetch = Prefetch || DeepPrefetch;
        A64EmitPilotSve2(&Buffer, Table, VectorWidth, Prefetch, DeepPrefetch);
    } else {
        Prefetch = Prefetch && UseNeon;
        A64EmitPilotBatch(&Buffer,
                          Table,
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

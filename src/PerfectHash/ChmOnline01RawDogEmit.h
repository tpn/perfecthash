/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    ChmOnline01RawDogEmit.h

Abstract:

    Programmatic x86-64 (Scalar, AVX, AVX2, AVX-512 EVEX vprord) and ARM64
    (A64 + AdvSIMD NEON) machine-code emitter for RawDog JIT scalar, fixed-width
    pointer vector, and loop-in-JIT batch lookup kernels with inline immediates.

--*/

#pragma once

#include "stdafx.h"

//
// Clang's indirect-call check reads a signature eight bytes before the
// target. A zero-filled prefix marks generated code as uninstrumented.
// Use a full page to preserve entry alignment and code-page rotation.
// Keep published code lengths and all offsets relative to the entry.
//

#if defined(__clang__)
#if __has_feature(undefined_behavior_sanitizer)
#define RAWDOG_CODE_PREFIX_SIZE(PageSize) (PageSize)
#endif
#endif
//
// Keep legacy allocation and release symbols local to a sanitized ELF
// image. A second library in the same process may use no prefix.
//

#if defined(RAWDOG_CODE_PREFIX_SIZE) && defined(__ELF__)
#define RAWDOG_MAPPING_API __attribute__((visibility("hidden")))
#else
#define RAWDOG_MAPPING_API
#endif

#ifndef RAWDOG_CODE_PREFIX_SIZE
#if defined(__ELF__)
//
// A C++ caller can have Clang's function check even when the C compiler
// does not. A weak reference detects a linked UBSan runtime without
// adding a runtime dependency to ordinary builds.
//

extern VOID RawDogUbsanOnReport(VOID)
    __asm__("__ubsan_on_report") __attribute__((weak));

#define RAWDOG_CODE_PREFIX_SIZE(PageSize)          \
    (RawDogUbsanOnReport ? (PageSize) : (SIZE_T)0)
#else
#define RAWDOG_CODE_PREFIX_SIZE(PageSize) ((SIZE_T)0)
#endif
#endif

#if defined(PH_HAS_RAWDOG_JIT)

typedef
ULONG
(PH_JIT_INDEX32_SCALAR_FUNCTION)(
    _In_ ULONG Key
    );
typedef PH_JIT_INDEX32_SCALAR_FUNCTION *PPH_JIT_INDEX32_SCALAR_FUNCTION;

typedef
VOID
(PH_JIT_INDEX32_FIXED_PTR_FUNCTION)(
    _In_reads_(4) const ULONG *Keys,
    _Out_writes_(4) PULONG Outputs
    );
typedef PH_JIT_INDEX32_FIXED_PTR_FUNCTION *PPH_JIT_INDEX32_FIXED_PTR_FUNCTION;

typedef
VOID
(PH_JIT_INDEX32_BATCH_FUNCTION)(
    _In_reads_(Count) const ULONG *Keys,
    _Out_writes_(Count) PULONG Outputs,
    _In_ SIZE_T Count
    );
typedef PH_JIT_INDEX32_BATCH_FUNCTION *PPH_JIT_INDEX32_BATCH_FUNCTION;

typedef struct _RAWDOG_EMIT_SPEC {
    PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId;
    PERFECT_HASH_MASK_FUNCTION_ID MaskFunctionId;
    ULONGLONG AssignedBase;
    ULONGLONG Assigned2Base;
    ULONG Seed1;
    ULONG Seed2;
    ULONG Seed4;
    ULONG Seed5;
    ULONG Shift1;
    ULONG Shift2;
    ULONG Rot1;
    ULONG Rot2;
    union {
        ULONG HashMask;
        ULONG Bank2Vertices;
    };
    ULONG IndexMask;
    ULONG Bank1Vertices;
    BOOLEAN UseAssigned16;
    BOOLEAN UseBipartite;
    BOOLEAN UseFastRange;
    BOOLEAN OmitIndexMask;
    BOOLEAN HasRot1;
    BOOLEAN HasRot2;
    BOOLEAN HasPreXorShift;
    BOOLEAN HasPostXorShift;
    BOOLEAN HasSeed4;
    BOOLEAN HasSeed5;
    BOOLEAN HasHashMask;
    BYTE Reserved[1];
} RAWDOG_EMIT_SPEC;
typedef RAWDOG_EMIT_SPEC *PRAWDOG_EMIT_SPEC;
typedef const RAWDOG_EMIT_SPEC *PCRAWDOG_EMIT_SPEC;

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
_Must_inspect_result_
HRESULT
RawDogFinalizeExecutableBytes(
    _In_reads_bytes_(Length) const BYTE *Bytes,
    _In_ SIZE_T Length,
    _In_ BOOLEAN ReportErrors,
    _Out_ PBYTE *CodeOut
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
VOID
RawDogFreeExecutableBytes(
    _In_ PBYTE Entry
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
_Must_inspect_result_
HRESULT
RawDogBuildEmitSpecFromTable(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ ULONGLONG AssignedBase,
    _Out_ PRAWDOG_EMIT_SPEC Spec
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
_Must_inspect_result_
HRESULT
RawDogEmitScalarIndex32(
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _Out_ PBYTE *CodeOut
    );

RAWDOG_MAPPING_API
_Must_inspect_result_
HRESULT
RawDogEmitVectorFixedPtr(
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG VectorWidth,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    _Out_ PBYTE *CodeOut
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
_Must_inspect_result_
HRESULT
RawDogEmitVectorFixedPtrEx(
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG VectorWidth,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    _Inout_opt_ PVOID UnwindEntry,
    _Out_ PBYTE *CodeOut
    );

RAWDOG_MAPPING_API
_Must_inspect_result_
HRESULT
RawDogEmitIndex32Batch(
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG VectorWidth,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    _Out_ PBYTE *CodeOut
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
_Must_inspect_result_
HRESULT
RawDogEmitIndex32BatchEx(
    _In_ PCRAWDOG_EMIT_SPEC Spec,
    _In_ ULONG VectorWidth,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    _Inout_opt_ PVOID UnwindEntry,
    _Out_ PBYTE *CodeOut
    );

struct _PH_PILOT_MPHF_TABLE;

typedef struct _RAWDOG_PILOT_CODE {
    PBYTE Address;
    SIZE_T Size;
    BOOLEAN HasPrefetch;
    BYTE Reserved[sizeof(SIZE_T) - sizeof(BOOLEAN)];
} RAWDOG_PILOT_CODE, *PRAWDOG_PILOT_CODE;

PERFECT_HASH_JIT_MAX_ISA_ID
RawDogPilotIsa(
    _In_ PRTL Rtl,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID MaxIsa
    );

RAWDOG_MAPPING_API
_Must_inspect_result_
HRESULT
RawDogEmitPilotBatch(
    _In_ const struct _PH_PILOT_MPHF_TABLE *Table,
    _In_ ULONG VectorWidth,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    _In_ BOOLEAN Prefetch,
    _Out_ PRAWDOG_PILOT_CODE Code
    );

#if defined(__ELF__)
__attribute__((visibility("hidden")))
#endif
_Must_inspect_result_
HRESULT
RawDogEmitPilotBatchEx(
    _In_ const struct _PH_PILOT_MPHF_TABLE *Table,
    _In_ ULONG VectorWidth,
    _In_ PERFECT_HASH_JIT_MAX_ISA_ID Isa,
    _In_ BOOLEAN Prefetch,
    _In_ BOOLEAN DeepPrefetch,
    _Out_ PRAWDOG_PILOT_CODE Code
    );

RAWDOG_MAPPING_API
VOID
RawDogFreePilotCode(
    _In_ PVOID Code,
    _In_ SIZE_T Size
    );

#endif // PH_HAS_RAWDOG_JIT

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

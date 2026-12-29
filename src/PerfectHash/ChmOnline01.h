/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    ChmOnline01.h

Abstract:

    This is the private header file for the CHM online (CPU) JIT routines.

--*/

#pragma once

#include "stdafx.h"

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PERFECT_HASH_TABLE_COMPILE_JIT)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_opt_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags
    );
typedef PERFECT_HASH_TABLE_COMPILE_JIT *PPERFECT_HASH_TABLE_COMPILE_JIT;

typedef
VOID
(NTAPI PERFECT_HASH_TABLE_JIT_RUNDOWN)(
    _Inout_ PPERFECT_HASH_TABLE Table
    );
typedef PERFECT_HASH_TABLE_JIT_RUNDOWN *PPERFECT_HASH_TABLE_JIT_RUNDOWN;

typedef
VOID
(NTAPI PERFECT_HASH_TABLE_HASH_JIT_RUNDOWN)(
    _Inout_ PPERFECT_HASH_TABLE Table
    );
typedef PERFECT_HASH_TABLE_HASH_JIT_RUNDOWN
      *PPERFECT_HASH_TABLE_HASH_JIT_RUNDOWN;

typedef
_Must_inspect_result_
_Success_(return >= 0)
HRESULT
(NTAPI PERFECT_HASH_TABLE_COMPILE_HASH_JIT)(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_opt_ PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags
    );
typedef PERFECT_HASH_TABLE_COMPILE_HASH_JIT
      *PPERFECT_HASH_TABLE_COMPILE_HASH_JIT;

#ifdef PH_USE_LLVMLIB
typedef struct _PERFECT_HASH_LLVM_FUNCTIONS {
    PPERFECT_HASH_TABLE_COMPILE_JIT TableCompileJit;
    PPERFECT_HASH_TABLE_JIT_RUNDOWN TableJitRundown;
    PPERFECT_HASH_TABLE_COMPILE_HASH_JIT TableCompileHashJit;
    PPERFECT_HASH_TABLE_HASH_JIT_RUNDOWN TableHashJitRundown;
} PERFECT_HASH_LLVM_FUNCTIONS;

const PERFECT_HASH_LLVM_FUNCTIONS *GetPerfectHashLLVMFunctions(VOID);
#endif

#ifndef __INTELLISENSE__
extern PERFECT_HASH_TABLE_COMPILE_JIT PerfectHashTableCompileJit;
extern PERFECT_HASH_TABLE_COMPILE_JIT PerfectHashTableCompileJitLocked;
extern PERFECT_HASH_TABLE_JIT_RUNDOWN PerfectHashTableJitRundown;
extern PERFECT_HASH_TABLE_COMPILE_HASH_JIT PerfectHashTableCompileHashJit;
extern PERFECT_HASH_TABLE_HASH_JIT_RUNDOWN PerfectHashTableHashJitRundown;
#if defined(PH_HAS_RAWDOG_JIT)
extern PERFECT_HASH_TABLE_COMPILE_JIT PerfectHashTableCompileJitRawDog;
extern PERFECT_HASH_TABLE_JIT_RUNDOWN PerfectHashTableJitRundownRawDog;
#endif
#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

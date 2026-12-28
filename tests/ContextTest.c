/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    ContextTest.c

Abstract:

    Support the context and table creation tests.

--*/

#include "stdafx.h"

//
// Dispatch wide argv callbacks in C, where wchar_t is an integer typedef.
// C++ has a distinct wchar_t type, so its function-type sanitizer expects
// a different signature for an indirect call through the same header.
//

HRESULT
TestCreateArgvW(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ BOOL Bulk,
    _In_ ULONG Count,
    _In_reads_(Count) LPWSTR *Argv,
    _In_ LPWSTR CommandLine
    )
{
    if (Bulk) {
        return Context->Vtbl->BulkCreateArgvW(
            Context, Count, Argv, CommandLine
        );
    }
    return Context->Vtbl->TableCreateArgvW(
        Context, Count, Argv, CommandLine
    );
}

PERFECT_HASH_CONTEXT_EXTRACT_TABLE_CREATE_ARGS_FROM_ARGVW
    TestExtractTableCreateArgsFromArgvW;

_Use_decl_annotations_
HRESULT
STDAPICALLTYPE
TestExtractTableCreateArgsFromArgvW(
    PPERFECT_HASH_CONTEXT Context,
    ULONG Count,
    LPWSTR *Argv,
    LPWSTR CommandLine,
    PUNICODE_STRING KeysPath,
    PUNICODE_STRING OutputDirectory,
    PPERFECT_HASH_ALGORITHM_ID Algorithm,
    PPERFECT_HASH_HASH_FUNCTION_ID Hash,
    PPERFECT_HASH_MASK_FUNCTION_ID Mask,
    PULONG Concurrency,
    PPERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS ContextFlags,
    PPERFECT_HASH_KEYS_LOAD_FLAGS KeysFlags,
    PPERFECT_HASH_TABLE_CREATE_FLAGS CreateFlags,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags,
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS Parameters
    )
{
    return Context->Vtbl->ExtractTableCreateArgsFromArgvW(
        Context, Count, Argv, CommandLine, KeysPath, OutputDirectory,
        Algorithm, Hash, Mask, Concurrency, ContextFlags, KeysFlags,
        CreateFlags, CompileFlags, Parameters
    );
}

ULONG
TestMaxSolveAttempts(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    return Context->MaxSolveAttempts;
}

BOOLEAN
TestTableUsesDefaultValues(
    _In_ PPERFECT_HASH_TABLE Table
    )
{
    return (Table->ValueSizeInBytes == sizeof(ULONG) &&
            Table->ValueType == LongType &&
            Table->ValueTypeName == &Table->CTypeNames[LongType]);
}

ULONGLONG
TestReserveProjectedAttempt(
    _Inout_ PPERFECT_HASH_CONTEXT Context,
    _In_ ULONG Threshold,
    _In_ ULONG Fixed,
    _In_ ULONG Maximum,
    _In_ ULONG Finished
    )
{
    Context->State.FirstSolvedGraphWins = (!Fixed && !Maximum);
    Context->MaxSolveAttempts = Threshold;
    Context->FixedAttempts = Fixed;
    Context->MaxAttempts = Maximum;
    Context->FinishedCount = Finished;
    return PhReserveProjectedAttempt(Context);
}

#ifdef PH_WINDOWS
HANDLE
TestLowMemoryEvent(
    _In_ PPERFECT_HASH_CONTEXT Context
    )
{
    return Context->LowMemoryEvent;
}
#endif

#if defined(PH_HAS_RAWDOG_JIT)
#include "ChmOnline01RawDogEmit.h"

//
// The emitter is compiled as C. C++ callers can have different sanitizer
// flags, so determine whether the prefix is present in a C translation unit.
//

BOOLEAN
TestRawDogHasCodePrefix(
    VOID
    )
{
    return RAWDOG_CODE_PREFIX_SIZE(1u) != 0;
}
#endif

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    online.c

Abstract:

    Single-threaded benchmark adapter for CLI and online FastRange tables.
    Replay the saved seeds through the SDK and require identical assignments
    before varying memory placement and prefetch policy. The public JIT
    requires a table created online.

--*/

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "stdafx.h"
#include <dlfcn.h>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include "PerfectHashOnlineJitPrivate.h"

typedef struct _BENCH_TABLE {
    PH_ONLINE_JIT_CONTEXT *Context;
    PH_ONLINE_JIT_TABLE *Online;
    PVOID Original;
    BOOLEAN Compiled;
} BENCH_TABLE, *PBENCH_TABLE;

const char *
BenchLibrary(
    VOID
    )
{
    Dl_info Info;

    if (!dladdr((const VOID *)PhOnlineJitIndex32Batch, &Info)) {
        return NULL;
    }
    return Info.dli_fname;
}

VOID
BenchClose(
    _In_opt_ PBENCH_TABLE Handle
    )
{
    if (Handle) {
        if (Handle->Online) {
            Handle->Online->Table->TableDataBaseAddress = Handle->Original;
            PhOnlineJitReleaseTable(Handle->Online);
        }
        PhOnlineJitClose(Handle->Context);
        free(Handle);
    }
}

PBENCH_TABLE
BenchLoad(
    _In_ const char *Path,
    _Out_writes_(6) PULONG Info,
    _In_reads_(Count) const ULONG *Keys,
    _In_ SIZE_T Count,
    _In_ DOUBLE Ratio1,
    _In_ DOUBLE Ratio2,
    _In_ ULONG Preset
    )
{
    HRESULT Result;
    PBENCH_TABLE Handle;
    PICLASSFACTORY Factory;
    PPERFECT_HASH_TABLE Disk = NULL;
    PPERFECT_HASH_TABLE Live;
    PTABLE_INFO_ON_DISK Saved;
    PTABLE_INFO_ON_DISK Actual;
    PH_ONLINE_JIT_HASH_FUNCTION Hash;
    ULONG Flags;
    ULONG Seeds[8];
    WCHAR Buffer[4096];
    UNICODE_STRING Name;
    SIZE_T Length;

    Length = mbstowcs(Buffer, Path, ARRAYSIZE(Buffer));
    if (Length >= ARRAYSIZE(Buffer)) {
        return NULL;
    }
    Name.Buffer = Buffer;
    Name.Length = (USHORT)(Length * sizeof(WCHAR));
    Name.MaximumLength = (USHORT)sizeof(Buffer);

    Handle = calloc(1, sizeof(*Handle));
    if (!Handle) {
        return NULL;
    }
    Result = PhOnlineJitOpen(&Handle->Context);
    if (FAILED(Result)) {
        goto Error;
    }
    Factory = Handle->Context->ClassFactory;
    Result = Factory->Vtbl->CreateInstance(Factory,
                                            NULL,
                                            &IID_PERFECT_HASH_TABLE,
                                            (PVOID *)&Disk);
    if (FAILED(Result)) {
        goto Error;
    }
    Result = Disk->Vtbl->Load(Disk, NULL, &Name, NULL);
    if (FAILED(Result)) {
        goto Error;
    }
    Saved = Disk->TableInfoOnDisk;
    Result = E_INVALIDARG;
    if (!Disk->State.UsingFastRange ||
        Disk->AlgorithmId != PerfectHashChm01AlgorithmId ||
        Saved->NumberOfKeys.QuadPart != Count ||
        Saved->NumberOfSeeds > ARRAYSIZE(Seeds)) {
        goto Error;
    }

#define MAP_HASH(Name)                                \
    case PerfectHashHash##Name##FunctionId:           \
        Hash = PhOnlineJitHash##Name;                 \
        break;

    switch (Disk->HashFunctionId) {
        PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(MAP_HASH)
        default:
            goto Error;
    }
#undef MAP_HASH

    Result = PhOnlineJitSetMaxConcurrency(Handle->Context, 1);
    if (FAILED(Result)) {
        goto Error;
    }
    Result = PhOnlineJitSetFastRangeOptions(Handle->Context,
                                             Ratio1,
                                             Ratio2,
                                             Preset);
    if (FAILED(Result)) {
        goto Error;
    }
    memcpy(Seeds, &Saved->Seed1, Saved->NumberOfSeeds * sizeof(ULONG));
    Result = PhOnlineJitSetCreateSeeds(Handle->Context,
                                        (ULONG)Saved->NumberOfTableResizeEvents,
                                        Seeds,
                                        Saved->NumberOfSeeds);
    if (FAILED(Result)) {
        goto Error;
    }

    Flags = PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE |
            PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED;
    if (!Disk->State.UsingAssigned16) {
        Flags |= PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16;
    }
    Flags |= Disk->State.UsingCacheSkew ?
             PH_ONLINE_JIT_CREATE_FLAG_CACHE_SKEW :
             PH_ONLINE_JIT_CREATE_FLAG_DISABLE_CACHE_SKEW;
    Result = PhOnlineJitCreateTable32Ex(Handle->Context,
                                        Hash,
                                        Keys,
                                        Count,
                                        Flags,
                                        &Handle->Online);
    if (Result != S_OK) {
        goto Error;
    }
    Live = Handle->Online->Table;
    Handle->Original = Live->TableDataBaseAddress;
    Actual = Live->TableInfoOnDisk;
    if (!Live->State.UsingFastRange ||
        Live->HashFunctionId != Disk->HashFunctionId ||
        Live->Bank1Elements != Disk->Bank1Elements ||
        Live->Bank2Elements != Disk->Bank2Elements ||
        Live->State.UsingCacheSkew != Disk->State.UsingCacheSkew ||
        Live->State.UsingAsymmetricBipartite !=
            Disk->State.UsingAsymmetricBipartite ||
        Live->TableDataSizeInBytes != Disk->TableDataSizeInBytes ||
        Actual->AssignedElementSizeInBytes !=
            Saved->AssignedElementSizeInBytes ||
        Actual->NumberOfSeeds != Saved->NumberOfSeeds ||
        memcmp(&Actual->Seed1, Seeds, Saved->NumberOfSeeds * sizeof(ULONG)) ||
        memcmp(Handle->Original, Disk->TableDataBaseAddress,
               (SIZE_T)Disk->TableDataSizeInBytes)) {
        Result = PH_E_INVARIANT_CHECK_FAILED;
        goto Error;
    }

    Info[0] = Live->Bank1Elements;
    Info[1] = Live->Bank2Elements;
    Info[2] = Actual->AssignedElementSizeInBytes;
    Info[3] = (ULONG)Count;
    Info[4] = Live->State.UsingCacheSkew;
    Info[5] = Live->State.UsingAsymmetricBipartite;
    Disk->Vtbl->Release(Disk);
    return Handle;

Error:
    fprintf(stderr, "BenchLoad(%s): 0x%08x\n", Path, (unsigned)Result);
    if (Disk) {
        Disk->Vtbl->Release(Disk);
    }
    BenchClose(Handle);
    return NULL;
}

HRESULT
BenchPlace(
    _Inout_ PBENCH_TABLE Handle,
    _Out_writes_bytes_(Capacity) PVOID Address,
    _In_ SIZE_T Capacity
    )
{
    PPERFECT_HASH_TABLE Table;
    SIZE_T Bytes;

    Table = Handle->Online->Table;
    Bytes = (SIZE_T)Table->TableDataSizeInBytes;
    if (!Address || Capacity < Bytes) {
        return E_INVALIDARG;
    }
    memcpy(Address, Handle->Original, Bytes);
    Table->TableDataBaseAddress = Address;
    Handle->Compiled = FALSE;
    return S_OK;
}

HRESULT
BenchCompile(
    _Inout_ PBENCH_TABLE Handle,
    _In_ ULONG Width
    )
{
    HRESULT Result;
    PH_ONLINE_JIT_BACKEND Backend;
    ULONG Effective;
    PPERFECT_HASH_TABLE_JIT Jit;

    Handle->Compiled = FALSE;
    Result = PhOnlineJitCompileTableEx(
        Handle->Context,
        Handle->Online,
        PhOnlineJitBackendRawDogJit,
        Width,
        PhOnlineJitMaxIsaAuto,
        PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH,
        &Backend,
        &Effective
    );
    if (Result != S_OK) {
        return Result;
    }

    //
    // The variable-length batch entry takes precedence over fixed-width
    // calls. Reject fallback and expose this exact entry for disassembly.
    //

    Jit = Handle->Online->Table->Jit;
    if (Backend != PhOnlineJitBackendRawDogJit ||
        Effective != Width || Handle->Online->UsePrefetchBatch ||
        !Jit || !Jit->Flags.Valid || !Jit->Flags.BackendRawDog ||
        !Jit->Flags.Index32BatchCompiled || !Jit->Index32BatchFunction ||
        !((Width == 1 && Jit->Flags.Index32Compiled) ||
          (Width == 4 && Jit->Flags.Index32x4Vector) ||
          (Width == 8 && Jit->Flags.Index32x8Vector) ||
          (Width == 16 && Jit->Flags.Index32x16Vector))) {
        return PH_E_INVARIANT_CHECK_FAILED;
    }
    Handle->Compiled = TRUE;
    return S_OK;
}

const VOID *
BenchCode(
    _In_ PBENCH_TABLE Handle,
    _Out_ PSIZE_T Length
    )
{
    // RawDog allocates at least one page. Return the first 4 KiB.
    *Length = Handle->Compiled ? 4096 : 0;
    return Handle->Compiled ?
        Handle->Online->Table->Jit->Index32BatchFunction : NULL;
}

const VOID *
BenchAssigned(
    _In_ PBENCH_TABLE Handle
    )
{
    PPERFECT_HASH_TABLE Table;

    Table = Handle->Online->Table;
    if (Handle->Compiled && Table->State.UsingAssigned16) {
        return Table->Jit->Assigned16Padded;
    }
    return Table->TableDataBaseAddress;
}

HRESULT
BenchBatch(
    _Inout_ PBENCH_TABLE Handle,
    _In_ ULONG Mode,
    _In_reads_(Count) const ULONG *Keys,
    _In_ SIZE_T Count,
    _Out_writes_(Count) PULONG Indexes
    )
{
    HRESULT Result;
    PPERFECT_HASH_TABLE Table;
    BOOLEAN Asymmetric;

    if (Mode == 0 && Handle->Compiled) {
        return PhOnlineJitIndex32Batch(Handle->Online, Keys, Count, Indexes);
    }
    if (Mode != 1 && Mode != 2) {
        return E_INVALIDARG;
    }

    //
    // The portable prefetch selector tests this bit. Clearing it selects
    // the both-bank control without changing either reduction or pointer.
    //

    Table = Handle->Online->Table;
    Asymmetric = Table->State.UsingAsymmetricBipartite;
    if (Mode == 2) {
        Table->State.UsingAsymmetricBipartite = FALSE;
    }
    Result = PhOnlineJitIndex32BatchPrefetch(Handle->Online,
                                             Keys,
                                             Count,
                                             Indexes);
    Table->State.UsingAsymmetricBipartite = Asymmetric;
    return Result;
}

//
// Pass the same created table to the separately compiled no-hint control.
//

PH_ONLINE_JIT_TABLE *
BenchOnline(
    _In_ PBENCH_TABLE Handle
    )
{
    return Handle->Online;
}

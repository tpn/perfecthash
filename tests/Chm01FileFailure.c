/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Chm01FileFailure.c

Abstract:

    Inject failures into the file-backed CHM01 CLI on Linux. Only this
    executable overrides the shared library's callbacks.

--*/

#define _GNU_SOURCE
#define _PERFECT_HASH_INTERNAL_BUILD
#include "PerfectHash/stdafx.h"
#include <dlfcn.h>
#include <semaphore.h>
#include <stdatomic.h>

static _Atomic(HANDLE) Verified;
static sem_t Saving;

extern
VOID
GraphCallbackChm01Compat(
    _Inout_ PVOID Argument
    );

static
BOOL
FailAt(
    _In_ const char *Stage
    )
{
    const char *Fault = getenv("PH_TEST_FILE_FAILURE");

    return Fault && strcmp(Fault, Stage) == 0;
}

DWORD
WINAPI
WaitForSingleObject(
    _In_ HANDLE Handle,
    _In_ DWORD Milliseconds
    )
{
    __typeof__(WaitForSingleObject) *Wait =
        dlsym(RTLD_NEXT, "WaitForSingleObject");

    if (Handle && Handle == Verified) {
        sem_post(&Saving);
    }
    return Wait ? Wait(Handle, Milliseconds) : WAIT_FAILED;
}

//
// Report the full result even when embedded error strings are disabled.
//

HRESULT
NTAPI
CreatePerfectHashTableImplChm01(
    _Inout_ PPERFECT_HASH_TABLE Table
    )
{
    PCREATE_PERFECT_HASH_TABLE_IMPL Create =
        dlsym(RTLD_NEXT, "CreatePerfectHashTableImplChm01");
    HRESULT Result = Create ? Create(Table) : E_UNEXPECTED;

    fprintf(stderr, "PH_TEST_SOLVE 0x%x\n", (unsigned)Result);
    return Result;
}

//
// The sole solver requests a resize. Simulate expiry as its callback
// drains, before the coordinator can act on the exhausted resize limit.
//

static
VOID
ExpireOnResize(
    _Inout_ PVOID Argument
    )
{
    PPERFECT_HASH_CONTEXT Context = ((PGRAPH)Argument)->Context;

    GraphCallbackChm01Compat(Argument);
    if (WaitForSingleObject(Context->TryLargerTableSizeEvent, 0) ==
        WAIT_OBJECT_0) {
        if (FailAt("deadline")) {
            Context->SolveDeadlineMilliseconds = GetTickCount64();
        } else {
            SetEvent(Context->SolveTimeoutExpiredEvent);
        }
    }
}

static
HRESULT
STDAPICALLTYPE
FailGraphAllocation(
    _In_ PGRAPH Graph
    )
{
    // Let GraphEnterSolvingLoop signal the last failed allocation.
    if (FailAt("allocation_timeout")) {
        Graph->Context->SolveDeadlineMilliseconds = GetTickCount64();
    }
    return E_OUTOFMEMORY;
}

//
// FastRange needs one, two, then two large-page counters. Skip the middle
// load and observe the allocation directly, before Reset clears the array.
//

static _Thread_local PASSIGNED_LARGE_PAGE_COUNT Counters;

PVOID
STDAPICALLTYPE
AllocatorAlignedReAlloc(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Address,
    _In_ SIZE_T Size,
    _In_ SIZE_T Alignment
    )
{
    PALLOCATOR_ALIGNED_REALLOC Resize =
        dlsym(RTLD_NEXT, "AllocatorAlignedReAlloc");

    if (Counters && Address == Counters) {
        Counters = NULL;
        if (Size == 2 * sizeof(*Counters)) {
            fputs("PH_TEST_COUNTERS_RESIZED\n", stderr);
        }
    }
    return Resize ? Resize(Allocator, Address, Size, Alignment) : NULL;
}

static
VOID
SkipResize(
    _Inout_ PVOID Argument
    )
{
    HRESULT Result = S_OK;
    PGRAPH Graph = Argument;
    PPERFECT_HASH_CONTEXT Context = Graph->Context;
    PASSIGNED_MEMORY_COVERAGE Coverage = &Graph->AssignedMemoryCoverage;

    if (Context->NumberOfTableResizeEvents != 1) {
        if (Coverage->TotalNumberOfLargePages == 1 && Graph->Info->PrevInfo &&
            Graph->Info->PrevInfo->AssignedArrayNumberOfLargePages == 2) {
            Counters = Coverage->NumberOfAssignedPerLargePage;
        }
        AcquireGraphLockExclusive(Graph);
        Result = Graph->Vtbl->LoadInfo(Graph);
        ReleaseGraphLockExclusive(Graph);
        Counters = NULL;
    }
    if (SUCCEEDED(Result)) {
        SetEvent(Context->TryLargerTableSizeEvent);
    }
    SetStopSolving(Context);
    GraphCallbackChm01Compat(Argument);
}

int
ThreadpoolTryAddWork(
    _In_ PTHREADPOOL Pool,
    _In_ PTHREADPOOL_CALLBACK Function,
    _In_opt_ void *Argument
    )
{
    PFILE_WORK_ITEM Item = Argument;
    __typeof__(ThreadpoolTryAddWork) *Submit =
        dlsym(RTLD_NEXT, "ThreadpoolTryAddWork");

    if (Function == GraphCallbackChm01Compat) {
        if (FailAt("timeout") || FailAt("deadline")) {
            Function = ExpireOnResize;
        } else if (FailAt("coverage")) {
            Function = SkipResize;
        } else if (FailAt("allocation") || FailAt("allocation_timeout")) {
            ((PGRAPH)Argument)->Vtbl->LoadInfo = FailGraphAllocation;
        }
    } else if (Item) {
        if ((Item->FileWorkId == FileWorkPrepareTableInfoStreamId &&
             FailAt("prepare")) ||
            (Item->FileWorkId == FileWorkCloseTableFileId && FailAt("close"))) {
            fputs("PH_TEST_REJECTED\n", stderr);
            return 0;
        }

        //
        // Reject the next save only after the info stream reaches its
        // verification wait. The coordinator must unblock it on rollback.
        //

        if (FailAt("save")) {
            if (Item->FileWorkId == FileWorkSaveTableInfoStreamId) {
                if (sem_init(&Saving, 0, 0)) {
                    return 0;
                }
                Verified = Item->Context->VerifiedTableEvent;
            } else if (Item->FileWorkId == FileWorkSaveCHeaderFileId) {
                if (!sem_wait(&Saving)) {
                    fputs("PH_TEST_REJECTED\n", stderr);
                }
                return 0;
            }
        }
    }
    return Submit && Submit(Pool, Function, Argument);
}

HRESULT
NTAPI
PrepareCHeaderFileChm01(
    _In_ PPERFECT_HASH_CONTEXT Context,
    _In_ PFILE_WORK_ITEM Item
    )
{
    PFILE_WORK_CALLBACK_IMPL Prepare =
        dlsym(RTLD_NEXT, "PrepareCHeaderFileChm01");

    if (FailAt("unsolved")) {
        fputs("PH_TEST_PREPARE_FAILED\n", stderr);
        return PH_E_SYSTEM_CALL_FAILED;
    }
    return Prepare ? Prepare(Context, Item) : E_UNEXPECTED;
}

HRESULT
STDAPICALLTYPE
PerfectHashFileMap(
    _In_ PPERFECT_HASH_FILE File
    )
{
    PPERFECT_HASH_FILE_MAP Map = dlsym(RTLD_NEXT, "PerfectHashFileMap");

    if (File->FileId == FileTableFileId && IsFileBeingExtended(File) &&
        FailAt("remap")) {
        fputs("PH_TEST_REMAP\n", stderr);
        return PH_E_SYSTEM_CALL_FAILED;
    }
    return Map ? Map(File) : E_UNEXPECTED;
}

HRESULT
STDAPICALLTYPE
PerfectHashFileClose(
    _In_ PPERFECT_HASH_FILE File,
    _In_opt_ PLARGE_INTEGER EndOfFile
    )
{
    PPERFECT_HASH_FILE_CLOSE Close = dlsym(RTLD_NEXT, "PerfectHashFileClose");
    HRESULT Result = Close ? Close(File, EndOfFile) : E_UNEXPECTED;

    // Release the real file before reporting an error to its close callback.
    if (Result == S_OK && File->FileId == FileTableFileId &&
        FailAt("close_error")) {
        return PH_E_FILE_LOCKED;
    }
    return Result;
}

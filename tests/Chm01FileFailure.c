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

    if (Item && Function != GraphCallbackChm01Compat) {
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

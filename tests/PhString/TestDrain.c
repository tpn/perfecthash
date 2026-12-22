/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    TestDrain.c

Abstract:

    Exercise Windows CHM01 cancellation on a late seed failure,
    low memory during file preparation and Ctrl-C before worker entry.
    Only this executable overrides the static library's threadpool imports.

--*/

#include "stdafx.h"
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <stdio.h>
#include <string.h>

typedef VOID (WINAPI *PSUBMIT_WORK)(PTP_WORK);
typedef VOID (WINAPI *PWAIT_WORK)(PTP_WORK, BOOL);

static PSUBMIT_WORK SubmitWork;
static PWAIT_WORK WaitWork;
static HANDLE Draining;
static DWORD Coordinator;
static PTP_WORK Pending;
static BOOLEAN Inject;
static BOOLEAN Interrupt;
static BOOL Released;
static PTP_WORK Preparation;
static PPERFECT_HASH_CONTEXT LowMemory;
static BOOL Cancelled;
static BOOL Prepared;

static
VOID
CALLBACK
HoldPreparation(
    _Inout_ PTP_CALLBACK_INSTANCE Instance,
    _In_opt_ PVOID Argument,
    _Inout_ PTP_WORK Work
    )
{
    (void)Instance;
    (void)Argument;
    (void)Work;
    Prepared = WaitForSingleObject(Draining, 10000) == WAIT_OBJECT_0;
}

static
HRESULT
STDAPICALLTYPE
FailLoadNewSeeds(
    _In_ PGRAPH Graph
    )
{
    //
    // Simulate a competing worker requesting a resize while the seed
    // request is outstanding. A missing drain must fail the test too.
    //

    if (!SetEvent(Graph->Context->TryLargerTableSizeEvent) ||
        WaitForSingleObject(Draining, 10000) != WAIT_OBJECT_0) {
        return PH_E_NO_MORE_SEEDS;
    }
    return PH_E_FAILED_TO_GENERATE_RANDOM_BYTES;
}

static
VOID
WINAPI
TestSubmit(
    _In_ PTP_WORK Work
    )
{
    PPERFECT_HASH_TLS_CONTEXT Tls;
    PPERFECT_HASH_CONTEXT Context;
    PGRAPH Graph;
    PLIST_ENTRY Entry;

    if (GetCurrentThreadId() == Coordinator && Inject) {
        Tls = PerfectHashTlsGetContext();
        Context = Tls ? Tls->Context : NULL;
        if (Context && Work == Context->MainWork &&
            Context->MainWorkList->NumberOfEntries == 1) {

            Inject = FALSE;
            if (Preparation) {

                //
                // Online solves use a regular event for low memory. Leave
                // the graph queued and stand in for an outstanding file
                // preparation only during the coordinator's wait.
                //

                if (!Context->FileWork && NoFileIo(Context->Table) &&
                    SetEvent(Context->LowMemoryEvent)) {
                    Pending = Work;
                    LowMemory = Context;
                    Context->FileWork = Preparation;
                    Context->Table->TableCreateFlags.NoFileIo = FALSE;
                    SubmitWork(Preparation);
                    return;
                }
                SubmitWork(Work);
                return;
            }

            Entry = Context->MainWorkList->ListHead.Flink;
            Graph = CONTAINING_RECORD(Entry, GRAPH, ListEntry);
            if (Interrupt) {
                // Only the worker can publish the stop before this wait.
                CtrlCPressed = TRUE;
                SubmitWork(Work);
                WaitWork(Work, FALSE);
                Cancelled = StopSolving(Context) &&
                            Context->RemainingSolverLoops == 0 &&
                            !Graph->Flags.IsInfoLoaded;
                return;
            }

            //
            // The sole graph is queued but has not been submitted yet.
            // Its vtable is private to this graph. Force the resize limit
            // so a retry cannot hide a premature read of the worker error.
            //

            Pending = Work;
            Context->NumberOfTableResizeEvents = Context->ResizeLimit;
            Graph->Vtbl->LoadNewSeeds = FailLoadNewSeeds;
        }
    }
    SubmitWork(Work);
}

static
VOID
WINAPI
TestWait(
    _In_ PTP_WORK Work,
    _In_ BOOL CancelPending
    )
{
    if (GetCurrentThreadId() == Coordinator) {
        if (Work == Pending) {
            Pending = NULL;
            if (LowMemory) {
                PLIST_ENTRY Entry = LowMemory->MainWorkList->ListHead.Flink;
                PGRAPH Graph = CONTAINING_RECORD(Entry, GRAPH, ListEntry);

                //
                // Let the queued worker start just as the coordinator
                // requests cancellation. It must retire without loading
                // graph storage, even when the OS cannot cancel it.
                //

                SubmitWork(Work);
                WaitWork(Work, FALSE);
                Cancelled = CancelPending && LowMemory->LowMemoryObserved &&
                            StopSolving(LowMemory) &&
                            LowMemory->RemainingSolverLoops == 0 &&
                            !Graph->Flags.IsInfoLoaded;
            } else {
                Released = SetEvent(Draining);
            }
        } else if (LowMemory && Work == Preparation) {

            //
            // Restore online state before error cleanup. Release the file
            // callback even if the coordinator waited in the wrong order.
            //

            Released = Cancelled && !CancelPending &&
                       WaitForSingleObject(LowMemory->ShutdownEvent, 0) ==
                       WAIT_TIMEOUT;
            LowMemory->Table->TableCreateFlags.NoFileIo = TRUE;
            LowMemory->FileWork = NULL;
            LowMemory = NULL;
            Pending = NULL;
            SetEvent(Draining);
        }
    }
    WaitWork(Work, CancelPending);
}

PSUBMIT_WORK __imp_SubmitThreadpoolWork = TestSubmit;
PWAIT_WORK __imp_WaitForThreadpoolWorkCallbacks = TestWait;

static
int
CheckDrain(
    _Inout_ PH_ONLINE_JIT_CONTEXT *Context
    )
{
    PH_ONLINE_JIT_TABLE *Table = NULL;
    uint32_t Keys[] = { 1, 3, 5, 7, 11, 13, 17, 19 };
    uint32_t Index;
    uint32_t Slot;
    ULONG SavedCtrlC;
    int32_t Status;

    if (PhOnlineJitSetMaxConcurrency(Context, 1) != S_OK) {
        return 1;
    }
    Inject = TRUE;
    Status = PhOnlineJitCreateTable32(Context,
                                      PhOnlineJitHashXorShiftMultiplyRX,
                                      Keys,
                                      ARRAYSIZE(Keys),
                                      &Table);
    if (!Released || Status != PH_E_FAILED_TO_GENERATE_RANDOM_BYTES || Table) {
        fprintf(stderr, "Drain status 0x%08x, released %d\n",
                (unsigned)Status, Released);
        PhOnlineJitReleaseTable(Table);
        return 2;
    }

    Preparation = CreateThreadpoolWork(HoldPreparation, NULL, NULL);
    if (!Preparation) {
        return 7;
    }
    Inject = TRUE;
    Released = FALSE;
    Status = PhOnlineJitCreateTable32(Context,
                                      PhOnlineJitHashXorShiftMultiplyRX,
                                      Keys,
                                      ARRAYSIZE(Keys),
                                      &Table);
    WaitWork(Preparation, FALSE);
    CloseThreadpoolWork(Preparation);
    Preparation = NULL;
    if (!Cancelled || !Released || !Prepared ||
        Status != PH_E_ONLINE_LOW_MEMORY || Table) {
        fprintf(stderr, "Low-memory status 0x%08x, cancelled %d, released %d\n",
                (unsigned)Status, Cancelled, Released);
        PhOnlineJitReleaseTable(Table);
        return 8;
    }

    SavedCtrlC = CtrlCPressed;
    Inject = TRUE;
    Interrupt = TRUE;
    Cancelled = FALSE;
    Status = PhOnlineJitCreateTable32(Context,
                                      PhOnlineJitHashXorShiftMultiplyRX,
                                      Keys,
                                      ARRAYSIZE(Keys),
                                      &Table);
    CtrlCPressed = SavedCtrlC;
    Interrupt = FALSE;
    if (!Cancelled || Status != PH_E_CTRL_C_PRESSED || Table) {
        PhOnlineJitReleaseTable(Table);
        return 9;
    }

    //
    // A failed solve must leave the same caller usable for a fresh solve.
    //

    Status = PhOnlineJitCreateTable32(Context,
                                      PhOnlineJitHashXorShiftMultiplyRX,
                                      Keys,
                                      ARRAYSIZE(Keys),
                                      &Table);
    if (Status != S_OK || !Table) {
        PhOnlineJitReleaseTable(Table);
        return 3;
    }
    for (Index = 0; Index < ARRAYSIZE(Keys); Index++) {
        if (PhOnlineJitIndex32(Table, Keys[Index], &Slot) || Slot != Index) {
            PhOnlineJitReleaseTable(Table);
            return 4;
        }
    }
    PhOnlineJitReleaseTable(Table);
    return 0;
}

int
main(
    void
    )
{
    HMODULE Kernel;
    FARPROC Address;
    PH_ONLINE_JIT_CONTEXT *Context;
    int Result;

    Coordinator = GetCurrentThreadId();
    Kernel = GetModuleHandleW(L"kernel32.dll");
    if (!Kernel) {
        return 5;
    }
    Address = GetProcAddress(Kernel, "SubmitThreadpoolWork");
    memcpy(&SubmitWork, &Address, sizeof(SubmitWork));
    Address = GetProcAddress(Kernel, "WaitForThreadpoolWorkCallbacks");
    memcpy(&WaitWork, &Address, sizeof(WaitWork));
    if (!SubmitWork || !WaitWork || PhOnlineJitOpen(&Context) != S_OK) {
        return 5;
    }

    Draining = CreateEventW(NULL, FALSE, FALSE, NULL);
    if (!Draining) {
        PhOnlineJitClose(Context);
        return 6;
    }
    Result = CheckDrain(Context);
    CloseHandle(Draining);
    PhOnlineJitClose(Context);
    return Result;
}

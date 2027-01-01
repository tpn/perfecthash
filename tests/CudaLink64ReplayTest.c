/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CudaLink64ReplayTest.c

Abstract:

    Solve the same keys three times in one process with PH_CUDA_LINK64
    set, turning batch validation on for the second solve only.

    Batch validation replays rejected candidates and compares peel
    counts, which the Link64 solver does not produce, so the solver must
    step aside for exactly the solves that validate.  Whether a solve
    validates is decided when it starts.  A decision remembered from an
    earlier solve would leave Link64 answering the replay, and the solve
    would fail its invariant check on the first cyclic candidate.

    Every solve scores a fixed number of attempts, so each one meets
    cyclic candidates as well as solutions.

--*/

#include "stdafx.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef PH_WINDOWS
#include <io.h>
#define DUPLICATE_DESCRIPTOR _dup
#define REPLACE_DESCRIPTOR _dup2
#define CLOSE_DESCRIPTOR _close
#define DESCRIPTOR_OF _fileno
#else
#include <unistd.h>
#define DUPLICATE_DESCRIPTOR dup
#define REPLACE_DESCRIPTOR dup2
#define CLOSE_DESCRIPTOR close
#define DESCRIPTOR_OF fileno
#endif

extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

extern
INT
SelectChm02TestDevice(
    _In_ INT Workers,
    _Out_ PINT Ordinal
    );

#define KEY_COUNT 4096u
#define FIXED_ATTEMPTS 48u
#define SOLVE_COUNT 3u
#define TRACE "PH_CHM02_CUDA_LINK64_ASSIGN_OK"

static ULONG Keys[KEY_COUNT];

static
VOID
SetEnvironmentFlag(
    _In_ const char *Name,
    _In_ BOOLEAN Enabled
    )
{
#ifdef PH_WINDOWS
    SetEnvironmentVariableA(Name, Enabled ? "1" : NULL);
    _putenv_s(Name, Enabled ? "1" : "");
#else
    if (Enabled) {
        setenv(Name, "1", 1);
    } else {
        unsetenv(Name);
    }
#endif
}

//
// The device library reports each Link64 assignment on stderr.  Send
// stderr to a scratch file for the length of one solve and count them.
//

static FILE *Capture;
static int SavedDescriptor = -1;

static
BOOLEAN
BeginCapture(
    VOID
    )
{
    fflush(stderr);
    Capture = tmpfile();
    if (!Capture) {
        return FALSE;
    }
    SavedDescriptor = DUPLICATE_DESCRIPTOR(DESCRIPTOR_OF(stderr));
    if (SavedDescriptor < 0 ||
        REPLACE_DESCRIPTOR(DESCRIPTOR_OF(Capture), DESCRIPTOR_OF(stderr)) < 0) {
        if (SavedDescriptor >= 0) {
            CLOSE_DESCRIPTOR(SavedDescriptor);
            SavedDescriptor = -1;
        }
        fclose(Capture);
        Capture = NULL;
        return FALSE;
    }
    return TRUE;
}

static
BOOLEAN
EndCapture(
    _Out_ PULONG Traces
    )
{
    static char Line[4096];
    int Restored;

    *Traces = 0;
    fflush(stderr);
    Restored = REPLACE_DESCRIPTOR(SavedDescriptor, DESCRIPTOR_OF(stderr));
    CLOSE_DESCRIPTOR(SavedDescriptor);
    SavedDescriptor = -1;
    if (Restored < 0) {
        fclose(Capture);
        Capture = NULL;
        return FALSE;
    }

    rewind(Capture);
    while (fgets(Line, sizeof(Line), Capture)) {
        if (strstr(Line, TRACE)) {
            (*Traces)++;
        } else {
            fputs(Line, stderr);
        }
    }
    fclose(Capture);
    Capture = NULL;
    return TRUE;
}

static
HRESULT
Solve(
    _In_ PPERFECT_HASH_ONLINE Online,
    _In_ ULONG Device,
    _Out_ PPERFECT_HASH_TABLE *Table,
    _Out_ PULONG Traces
    )
{
    PERFECT_HASH_KEYS_LOAD_FLAGS Load = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[10] = { 0 };
    ULONG Count = 0;
    HRESULT Result;

    Load.KeysAreSorted = TRUE;
    Flags.Quiet = TRUE;
    Flags.FindBestGraph = TRUE;
    Flags.UseBipartiteGraph = TRUE;
    Flags.UseFastRange = TRUE;
    Flags.DoNotTryUseHash16Impl = TRUE;

    Params[Count].Id = TableCreateParameterGraphImplId;
    Params[Count++].AsULong = 3;
    Params[Count].Id = TableCreateParameterCuConcurrencyId;
    Params[Count++].AsULong = 1;
    Params[Count].Id = TableCreateParameterCuDevicesId;
    Params[Count].AsValueArray.Values = &Device;
    Params[Count].AsValueArray.NumberOfValues = 1;
    Params[Count++].AsValueArray.ValueSizeInBytes = sizeof(Device);
    Params[Count].Id = TableCreateParameterRngId;
    Params[Count++].AsRngId = PerfectHashRngPhilox43210Id;
    Params[Count].Id = TableCreateParameterRngSeedId;
    Params[Count++].AsULongLong = 20261227;
    Params[Count].Id = TableCreateParameterMinNumberOfKeysForFindBestGraphId;
    Params[Count++].AsULong = 1;
    Params[Count].Id = TableCreateParameterBestCoverageTypeId;
    Params[Count++].AsBestCoverageType = BestCoverageTypeHighestScoreId;
    Params[Count].Id = TableCreateParameterFixedAttemptsId;
    Params[Count++].AsULong = FIXED_ATTEMPTS;
    Create.SizeOfStruct = sizeof(Create);
    Create.Params = Params;
    Create.NumberOfElements = Count;

    *Table = NULL;
    *Traces = 0;
    if (!BeginCapture()) {
        return E_UNEXPECTED;
    }
    Result = PerfectHashOnlineCreateTableFromKeysWithConcurrency(
        Online,
        PerfectHashChm02AlgorithmId,
        PerfectHashHashMulshrolate4RXFunctionId,
        PerfectHashAndMaskFunctionId,
        sizeof(ULONG),
        KEY_COUNT,
        Keys,
        &Load,
        &Flags,
        &Create,
        1,
        Table
    );
    if (!EndCapture(Traces) && SUCCEEDED(Result)) {
        return E_UNEXPECTED;
    }
    return Result;
}

INT
main(
    VOID
    )
{
    static const BOOLEAN Validate[SOLVE_COUNT] = { FALSE, TRUE, FALSE };
    PPERFECT_HASH_TABLE Tables[SOLVE_COUNT] = { NULL, NULL, NULL };
    PTABLE_INFO_ON_DISK First;
    PTABLE_INFO_ON_DISK Info;
    PICLASSFACTORY Factory;
    PPERFECT_HASH_ONLINE Online;
    ULONG Traces[SOLVE_COUNT] = { 0, 0, 0 };
    ULONG Index;
    ULONG State = 1;
    INT Ordinal;
    INT Status;
    HRESULT Result;

    Status = SelectChm02TestDevice(1, &Ordinal);
    if (Status) {
        return Status;
    }
    if (IsPerfectHashCudaDebugEnabled()) {
        return 77;
    }

    //
    // The solver reads this switch once, so set it before the first solve.
    //

    SetEnvironmentFlag("PH_CUDA_LINK64", TRUE);
    SetEnvironmentFlag("PH_CUDA_LINK64_TRACE", TRUE);

    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          PPV(&Factory));
    if (FAILED(Result)) {
        return 1;
    }
    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_ONLINE,
                                           PPV(&Online));
    Factory->Vtbl->Release(Factory);
    if (FAILED(Result)) {
        return 1;
    }

    for (Index = 0; Index < KEY_COUNT; Index++) {
        State = State * 1664525u + 1013904223u;
        Keys[Index] = (Index << 16) | (State >> 16);
    }

    Status = 1;
    for (Index = 0; Index < SOLVE_COUNT; Index++) {
        SetEnvironmentFlag("PH_VERIFY_CUDA_BATCH", Validate[Index]);
        Result = Solve(Online, (ULONG)Ordinal, &Tables[Index],
                       &Traces[Index]);
        if (FAILED(Result) || !Tables[Index] ||
            !Tables[Index]->TableInfoOnDisk) {
            fprintf(stderr, "solve %u (validation %u) failed: %#x\n",
                    (unsigned)Index, (unsigned)Validate[Index],
                    (unsigned)Result);
            goto End;
        }
        Info = Tables[Index]->TableInfoOnDisk;
        printf("solve %u: validation %u, %llu attempts, %llu solutions, "
               "%u Link64 assignments\n",
               (unsigned)Index, (unsigned)Validate[Index],
               (unsigned long long)Info->NumberOfAttempts,
               (unsigned long long)Info->NumberOfSolutionsFound,
               (unsigned)Traces[Index]);

        //
        // The attempt history never depends on the solver.  It must hold
        // cyclic candidates as well as solutions, or the replay under
        // validation would have had nothing to compare.
        //

        First = Tables[0]->TableInfoOnDisk;
        if (Info->NumberOfAttempts != First->NumberOfAttempts ||
            Info->NumberOfSolutionsFound != First->NumberOfSolutionsFound ||
            Info->NumberOfSolutionsFound == 0 ||
            Info->NumberOfSolutionsFound >= Info->NumberOfAttempts) {
            fprintf(stderr, "solve %u: unexpected attempt history\n",
                    (unsigned)Index);
            goto End;
        }

        //
        // Link64 assigns every solution of a solve that does not
        // validate, and none of a solve that does.
        //

        if (Traces[Index] !=
            (Validate[Index] ? 0 : Info->NumberOfSolutionsFound)) {
            fprintf(stderr, "solve %u: %u Link64 assignments\n",
                    (unsigned)Index, (unsigned)Traces[Index]);
            goto End;
        }
    }

    //
    // The first and last solves ran the same solver on the same random
    // stream, so they agree to the last byte.
    //

    if (!Tables[0] || !Tables[2]) {
        goto End;
    }
    First = Tables[0]->TableInfoOnDisk;
    Info = Tables[2]->TableInfoOnDisk;
    if (!First->NumberOfSeeds ||
        First->NumberOfSeeds != Info->NumberOfSeeds ||
        memcmp(&First->FirstSeed, &Info->FirstSeed,
               First->NumberOfSeeds * sizeof(ULONG)) != 0 ||
        !Tables[0]->Assigned || !Tables[2]->Assigned ||
        !Tables[0]->TableDataSizeInBytes ||
        Tables[0]->TableDataSizeInBytes != Tables[2]->TableDataSizeInBytes ||
        memcmp(Tables[0]->Assigned, Tables[2]->Assigned,
               (SIZE_T)Tables[0]->TableDataSizeInBytes) != 0) {
        fprintf(stderr, "the first and last solves differ\n");
        goto End;
    }
    Status = 0;

End:
    SetEnvironmentFlag("PH_VERIFY_CUDA_BATCH", FALSE);
    for (Index = 0; Index < SOLVE_COUNT; Index++) {
        RELEASE(Tables[Index]);
    }
    Online->Vtbl->Release(Online);
    return Status;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

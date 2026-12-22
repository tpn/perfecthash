/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    Entropy.c

Abstract:

    Check the Unix random byte provider and exercise a CHM solve that
    encounters an entropy failure after graph initialization.

--*/

#include <PerfectHash/stdafx.h>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <errno.h>
#include <string.h>
#include <sys/random.h>

static ULONG Calls;
static BOOL Fail;
static BOOL Solving;
static ULONG SeedCalls;

extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

int
__real_getentropy(
    _Out_writes_bytes_(Count) PVOID Buffer,
    _In_ SIZE_T Count
    );

int
__wrap_getentropy(
    _Out_writes_bytes_(Count) PVOID Buffer,
    _In_ SIZE_T Count
    )
{
    if (Solving) {

        //
        // Graph initialization requests a GUID. Only fail the three-word
        // MultiplyShiftRX seed request inside the graph callback.
        //

        if (Count == 3 * sizeof(ULONG)) {
            SeedCalls++;
            if (Fail) {
                errno = EIO;
                return -1;
            }
        }
        return __real_getentropy(Buffer, Count);
    }

    Calls++;
    if (Fail || !Count || Count > 256) {
        errno = EIO;
        return -1;
    }
    if (Calls == 1) {
        errno = EINTR;
        return -1;
    }
    memset(Buffer, 0x5A, Count);
    return 0;
}

static
int
CheckSystemRngSolve(
    VOID
    )
{
    PICLASSFACTORY Factory = NULL;
    PPERFECT_HASH_ONLINE Online = NULL;
    PERFECT_HASH_KEYS_LOAD_FLAGS Load = { 0 };
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETER Param = { 0 };
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Params = { 0 };
    ULONG Keys[] = { 1, 2, 3, 4 };
    PPERFECT_HASH_TABLE Table;
    PVOID RawTable;
    HRESULT Result;
    ULONG Attempt;
    BOOL Passed;
    int Status = 1;

    Solving = TRUE;
    Fail = FALSE;
    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          (PVOID *)&Factory);
    if (FAILED(Result)) {
        return 1;
    }
    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_ONLINE,
                                           (PVOID *)&Online);
    Factory->Vtbl->Release(Factory);
    if (FAILED(Result)) {
        return 1;
    }

    Flags.NoFileIo = TRUE;
    Flags.Quiet = TRUE;
    Param.Id = TableCreateParameterRngId;
    Param.AsRngId = PerfectHashRngSystemId;
    Params.SizeOfStruct = sizeof(Params);
    Params.NumberOfElements = 1;
    Params.Params = &Param;

    //
    // Retry on the same interface after a failed solve.
    //

    for (Attempt = 0; Attempt < 2; Attempt++) {
        Fail = (Attempt == 0);
        SeedCalls = 0;
        RawTable = NULL;
        Result = PhOnlineCreateRawTableWithConcurrency(
            Online,
            PerfectHashChm01AlgorithmId,
            PerfectHashHashMultiplyShiftRXFunctionId,
            PerfectHashAndMaskFunctionId,
            sizeof(ULONG),
            ARRAYSIZE(Keys),
            Keys,
            &Load,
            &Flags,
            &Params,
            1,
            &RawTable
        );
        Table = (PPERFECT_HASH_TABLE)RawTable;
        if (Fail) {
            Passed = (Result == PH_E_FAILED_TO_GENERATE_RANDOM_BYTES &&
                      Table == NULL);
        } else {
            Passed = (Result == S_OK && Table != NULL);
        }
        if (Table) {
            Table->Vtbl->Release(Table);
        }
        if (!SeedCalls || !Passed) {
            goto End;
        }
    }
    Status = 0;

End:
    Solving = FALSE;
    Online->Vtbl->Release(Online);
    return Status;
}

int
main(
    void
    )
{
    RTL Rtl = { 0 };
    BYTE Bytes[516];
    ULONG Size;
    ULONG Index;

    if (RtlGenerateRandomBytes(NULL, 1, Bytes) != E_POINTER ||
        RtlGenerateRandomBytes(&Rtl, 1, NULL) != E_POINTER ||
        RtlGenerateRandomBytes(&Rtl, 0, Bytes) != E_INVALIDARG ||
        Calls != 0) {
        return 1;
    }

    for (Size = 1; Size <= 514; Size++) {
        Calls = 0;
        memset(Bytes, 0xCC, sizeof(Bytes));
        if (RtlGenerateRandomBytes(&Rtl, Size, Bytes + 1) != S_OK ||
            Calls != 1 + (Size + 255) / 256 ||
            Bytes[0] != 0xCC || Bytes[Size + 1] != 0xCC) {
            return 1;
        }
        for (Index = 1; Index <= Size; Index++) {
            if (Bytes[Index] != 0x5A) {
                return 1;
            }
        }
    }

    Calls = 0;
    Fail = TRUE;
    SetLastError(0);
    if (RtlGenerateRandomBytes(&Rtl, 513, Bytes) !=
        PH_E_FAILED_TO_GENERATE_RANDOM_BYTES || Calls != 1 ||
        GetLastError() != EIO) {
        return 1;
    }
    return CheckSystemRngSolve();
}

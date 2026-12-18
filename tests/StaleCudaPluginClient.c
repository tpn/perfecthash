/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    StaleCudaPluginClient.c

Abstract:

    Verifies that CuInitialize rejects a stale PerfectHashCuda shared library
    that exports V2 entry points instead of V3 entry points.

--*/

#include "stdafx.h"
#include <stdio.h>

extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

INT
main(
    VOID
    )
{
    HRESULT Result;
    PICLASSFACTORY Factory = NULL;
    PCU Cu = NULL;

    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          PPV(&Factory));
    if (FAILED(Result) || Factory == NULL) {
        fprintf(stderr,
                "PerfectHashDllGetClassObject failed: 0x%08x\n",
                (unsigned)Result);
        return 1;
    }

    Result = Factory->Vtbl->CreateInstance(Factory,
                                           NULL,
                                           &IID_PERFECT_HASH_CU,
                                           PPV(&Cu));
    Factory->Vtbl->Release(Factory);

    if (Result == PH_E_NVCUDA_DLL_LOAD_LIBRARY_FAILED ||
        Result == PH_E_NVCUDA_DLL_LOAD_SYMBOLS_FAILED ||
        Result == PH_E_NVCUDA_DLL_LOAD_SYMBOLS_FAILED_TO_LOAD_ALL_SYMBOLS ||
        Result == PH_E_CUDA_DRIVER_API_CALL_FAILED) {
        return 77;
    }

    if (Cu != NULL) {
        Cu->Vtbl->Release(Cu);
    }

    if (Result != PH_E_PERFECT_HASH_CUDA_DLL_LOAD_SYMBOLS_FAILED &&
        Result !=
            PH_E_PERFECT_HASH_CUDA_DLL_LOAD_SYMBOLS_FAILED_TO_LOAD_ALL_SYMBOLS)
    {
        fprintf(stderr,
                "Expected stale V2 PerfectHashCuda rejection, got: 0x%08x\n",
                (unsigned)Result);
        return 1;
    }

    return 0;
}

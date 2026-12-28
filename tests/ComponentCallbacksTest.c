/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    ComponentCallbacksTest.c

Abstract:

    Exercise shared component callbacks through the public C interfaces.
    Verify pointer identity, reference counts and lifecycle dispatch.

--*/

#include <PerfectHash/PerfectHash.h>
#include <stdio.h>
#include <string.h>

#ifdef PH_WINDOWS
extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;
#endif

extern
HRESULT
PerfectHashDllCanUnloadNow(
    VOID
    );

#define CHECK(Expression)                                                   \
    do {                                                                    \
        if (!(Expression)) {                                                \
            fprintf(stderr, "Line %d failed: %s\n", __LINE__, #Expression); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

INT
main(
    VOID
    )
{
    PICLASSFACTORY Factory;
    PICLASSFACTORY View;
    PIUNKNOWN Unknown;
    PIUNKNOWN Identity;
    PPERFECT_HASH_KEYS Keys;
    PPERFECT_HASH_KEYS Same;
    PPERFECT_HASH_ONLINE Online;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_TABLE RoundTrip;
    PPERFECT_HASH_TABLE_VTBL Vtbl;
    PVOID Output;

    CHECK(PerfectHashDllCanUnloadNow() == S_OK);
    CHECK(PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                       &IID_PERFECT_HASH_ICLASSFACTORY,
                                       PPV(&Factory)) == S_OK);
    CHECK(PerfectHashDllCanUnloadNow() == S_FALSE);
    CHECK(Factory->Vtbl->CreateInstance(Factory, NULL, &IID_PERFECT_HASH_KEYS,
                                        PPV(&Keys)) == S_OK);
    CHECK(Keys->Vtbl->QueryInterface(Keys, &IID_PERFECT_HASH_KEYS,
                                     PPV(&Same)) == S_OK);
    CHECK(Same == Keys);
    CHECK(Same->Vtbl->Release(Same) == 1);

    //
    // Both base interfaces retain the original address. The factory
    // reference alone keeps the keys object alive.
    //

    CHECK(Keys->Vtbl->QueryInterface(Keys, &IID_PERFECT_HASH_IUNKNOWN,
                                     PPV(&Unknown)) == S_OK);
    CHECK(Unknown->Vtbl->QueryInterface(Unknown,
                                        &IID_PERFECT_HASH_ICLASSFACTORY,
                                        PPV(&View)) == S_OK);
    CHECK(View->Vtbl->QueryInterface(View, &IID_PERFECT_HASH_IUNKNOWN,
                                     PPV(&Identity)) == S_OK);
    CHECK(Identity == Unknown);
    CHECK((PVOID)Keys == (PVOID)Unknown);
    CHECK((PVOID)Keys == (PVOID)View);
    CHECK(Keys->Vtbl->Release(Keys) == 3);
    CHECK(Identity->Vtbl->Release(Identity) == 2);
    CHECK(Unknown->Vtbl->Release(Unknown) == 1);
    CHECK(View->Vtbl->QueryInterface(View, &IID_PERFECT_HASH_KEYS,
                                     PPV(&Same)) == S_OK);
    CHECK(Same == Keys);
    CHECK(Same->Vtbl->AddRef(Same) == 3);
    CHECK(Same->Vtbl->Release(Same) == 2);

    Output = Same;
    CHECK(Same->Vtbl->QueryInterface(Same, &CLSID_PERFECT_HASH, &Output) ==
          E_NOINTERFACE);
    CHECK(Output == NULL);
    CHECK(View->Vtbl->CreateInstance(View, NULL, &IID_PERFECT_HASH_ONLINE,
                                     PPV(&Online)) == S_OK);
    CHECK(Same->Vtbl->Release(Same) == 1);
    CHECK(View->Vtbl->Release(View) == 0);
    CHECK(Factory->Vtbl->Release(Factory) == 0);

#ifdef PH_USE_CUDA
    Output = Online;
    CHECK(Online->Vtbl->QueryInterface(Online, &IID_PERFECT_HASH_GRAPH_CU,
                                       &Output) == E_UNEXPECTED);
    CHECK(Output == NULL);
#endif

    //
    // Request a different concrete interface outside the factory call.
    // The public table is opaque, with its vtable pointer at offset zero.
    //

    CHECK(Online->Vtbl->QueryInterface(Online, &IID_PERFECT_HASH_TABLE,
                                       PPV(&Table)) == S_OK);
    CHECK(Online->Vtbl->Release(Online) == 0);
    memcpy(&Vtbl, Table, sizeof(Vtbl));
    CHECK(Vtbl->QueryInterface(Table, &IID_PERFECT_HASH_IUNKNOWN,
                               PPV(&Unknown)) == S_OK);
    CHECK(Vtbl->Release(Table) == 1);
    CHECK(Unknown->Vtbl->QueryInterface(Unknown, &IID_PERFECT_HASH_TABLE,
                                        PPV(&RoundTrip)) == S_OK);
    CHECK(RoundTrip == Table);
    CHECK(Unknown->Vtbl->Release(Unknown) == 1);

    //
    // A server lock must survive final release of the object.
    //

    CHECK(Vtbl->LockServer(RoundTrip, TRUE) == S_OK);
    CHECK(Vtbl->Release(RoundTrip) == 0);
    CHECK(PerfectHashDllCanUnloadNow() == S_FALSE);
    CHECK(PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                       &IID_PERFECT_HASH_ICLASSFACTORY,
                                       PPV(&Factory)) == S_OK);
    CHECK(Factory->Vtbl->LockServer(Factory, FALSE) == S_OK);
    CHECK(Factory->Vtbl->Release(Factory) == 0);
    CHECK(PerfectHashDllCanUnloadNow() == S_OK);
    return 0;
}

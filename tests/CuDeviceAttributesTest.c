/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    CuDeviceAttributesTest.c

Abstract:

    Exercise both discovery paths with a simulated driver that overwrites
    the value even when rejecting an attribute. Requires no CUDA SDK or GPU.

--*/

#include "stdafx.h"

static ULONG Calls[138];
static ULONG Reject;

static
CU_RESULT
Query(
    _Out_ PLONG Value,
    _In_ CU_DEVICE_ATTRIBUTE Attribute,
    _In_ CU_DEVICE Device
    )
{
    ULONG Id = (ULONG)Attribute;

    if (Device != 7 || Id == 0 || Id >= ARRAYSIZE(Calls)) {
        abort();
    }
    Calls[Id]++;
    if (Id == 13 || Id == 92 ||
        (Id == 136 && (Reject & 1)) || (Id == 137 && (Reject & 2))) {
        *Value = -1;
        return CUDA_ERROR_INVALID_VALUE;
    }
    *Value = (Id == 136 ? 7 : Id == 137 ? 4194304 : (LONG)Id);
    return CUDA_SUCCESS;
}

static
CU_RESULT
Count(
    _Out_ PLONG Number
    )
{
    *Number = 1;
    return CUDA_SUCCESS;
}

static
CU_RESULT
DeviceGet(
    _Out_ PCU_DEVICE Handle,
    _In_ LONG Ordinal
    )
{
    *Handle = Ordinal + 7;
    return CUDA_SUCCESS;
}

static
CU_RESULT
DeviceName(
    _Out_writes_z_(Length) PCHAR Name,
    _In_ LONG Length,
    _In_ CU_DEVICE Device
    )
{
    UNREFERENCED_PARAMETER(Device);
    UNREFERENCED_PARAMETER(Length);
    Name[0] = '\0';
    return CUDA_SUCCESS;
}

static
PVOID
STDAPICALLTYPE
Allocate(
    _In_ PALLOCATOR Allocator,
    _In_ SIZE_T Number,
    _In_ SIZE_T Size
    )
{
    UNREFERENCED_PARAMETER(Allocator);
    return calloc(Number, Size);
}

static
int
Validate(
    _In_ PCU_DEVICE_ATTRIBUTES Attributes,
    _In_ BOOLEAN Full
    )
{
    ULONG Id;
    ULONG Values[124];

    C_ASSERT(sizeof(Values) == sizeof(CU_DEVICE_ATTRIBUTES_OLD));
    memcpy(Values, Attributes, sizeof(Values));
    for (Id = 1; Id < ARRAYSIZE(Calls); Id++) {
        BOOLEAN Required = (Id == 16 || Id == 95);
        BOOLEAN Read = (Required || (Full && (Id <= 124 || Id >= 136)));

        if (Calls[Id] != Read) {
            return 1;
        }
        if (Id <= 124 &&
            Values[Id - 1] != ((Read && Id != 13 && Id != 92) ? Id : 0)) {
            return 2;
        }
    }
    if (Attributes->MultiprocessorCount != 16 ||
        Attributes->CooperativeLaunch != 95 ||
        Attributes->MemDecompressAlgorithmMask !=
            ((!Full || (Reject & 1)) ? 0 : 7) ||
        Attributes->MemDecompressMaximumLength !=
            ((!Full || (Reject & 2)) ? 0 : 4194304)) {
        return 3;
    }
    return 0;
}

int
main(
    VOID
    )
{
    CU Cu = { 0 };
    CU_DEVICE_ATTRIBUTES Attributes;
    PH_CU_DEVICES Devices = { 0 };
    ALLOCATOR_VTBL Vtbl = { 0 };
    ALLOCATOR Allocator = { 0 };
    int Status;

    Cu.DeviceGetAttribute = Query;
    Cu.DeviceGetCount = Count;
    Cu.DeviceGet = DeviceGet;
    Cu.DeviceGetName = DeviceName;
    Vtbl.Calloc = Allocate;
    Allocator.Vtbl = &Vtbl;
    for (Reject = 0; Reject < 4; Reject++) {
        memset(Calls, 0, sizeof(Calls));
        memset(&Attributes, 0xA5, sizeof(Attributes));
        if (LoadCuDeviceAttributes(&Cu, &Attributes, 7) != CUDA_SUCCESS) {
            return 10;
        }
        Status = Validate(&Attributes, TRUE);
        if (Status) {
            return 10 + Status;
        }
        memset(Calls, 0, sizeof(Calls));
        if (CreatePerfectHashCuDevices(&Cu, &Allocator, &Devices) != S_OK) {
            return 20;
        }
        Status = Validate(&Devices.Devices->Attributes, FALSE);
        free(Devices.Devices);
        if (Status) {
            return 20 + Status;
        }
    }
    return 0;
}

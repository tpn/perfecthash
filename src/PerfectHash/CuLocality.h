/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    CuLocality.h

Abstract:

    Private dispatch for the Chm02 host and the CUDA driver shim.

--*/

#pragma once

#include <PerfectHash/PerfectHashCudaLocality.h>

#ifdef __cplusplus
extern "C" {
#endif

HRESULT
PhCuLocalityGetCurrentContext(
    _Out_ PVOID *Context
    );

//
// Chm02 loads this group of optional services as a unit. No driver or
// solver library is required when the caller uses CPU algorithms.
// PlaceHost requests local pages and prefaults a fresh output mapping
// without changing its ownership or the size passed to VirtualFree.
//

typedef struct _PH_CU_LOCALITY_INTERFACE {
    HRESULT (*Query)(LONG, PPH_CU_LOCALITY_INFO);
    HRESULT (*AllocateHost)(PPH_CU_LOCALITY_INFO, ULONGLONG, ULONG, PVOID *);
    VOID (*FreeHost)(PVOID, ULONGLONG);
    BOOLEAN (*PlaceHost)(PPH_CU_LOCALITY_INFO, PVOID, ULONGLONG);
    HRESULT (*PartitionCreate)(LONG, ULONG, ULONG, PPH_CU_PARTITION_SET);
    VOID (*PartitionDestroy)(PPH_CU_PARTITION_SET);
    HRESULT (*PartitionAllocate)(const PH_CU_PARTITION_SET *,
                                 ULONG,
                                 ULONGLONG,
                                 PPH_CU_LARGE_ALLOCATION);
    HRESULT (*LargeFree)(PPH_CU_LARGE_ALLOCATION);
} PH_CU_LOCALITY_INTERFACE;
typedef const PH_CU_LOCALITY_INTERFACE *PCPH_CU_LOCALITY_INTERFACE;

typedef
PCPH_CU_LOCALITY_INTERFACE
(PH_CU_LOCALITY_GET_INTERFACE)(
    _In_ ULONG SizeOfInterface
    );
typedef PH_CU_LOCALITY_GET_INTERFACE *PPH_CU_LOCALITY_GET_INTERFACE;
extern PH_CU_LOCALITY_GET_INTERFACE PhCuLocalityGetInterfaceV1;

#ifdef __cplusplus
}
#endif

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

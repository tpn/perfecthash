/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    StaleCudaPlugin.c

Abstract:

    Models a stale PerfectHashCuda helper module exporting V2 entry points
    without V3 entry points so mixed-version ABI rejection can be verified.

--*/

#include <stdint.h>

#ifdef _MSC_VER
#include <sal.h>
#define PH_PLUGIN_EXPORT __declspec(dllexport)
#else
#ifndef _In_
#define _In_
#endif
#ifndef _Inout_
#define _Inout_
#endif
#define PH_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

typedef int32_t HRESULT;
typedef int32_t INT;
typedef uint32_t ULONG;
typedef void *PVOID;

#define PH_STALE_CUDA_E_FAIL ((HRESULT)0x80004005L)

PH_PLUGIN_EXPORT
HRESULT
GraphCuIsAcyclicV2(
    _In_ PVOID Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );

PH_PLUGIN_EXPORT
HRESULT
GraphCuAddKeysV2(
    _In_ PVOID Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );

PH_PLUGIN_EXPORT
HRESULT
GraphCuAssignV2(
    _In_ PVOID Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );

PH_PLUGIN_EXPORT
HRESULT
GraphCuVerifyV2(
    _In_ PVOID Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    );

PH_PLUGIN_EXPORT
HRESULT
GraphCuAssignedCoverageV2(
    _Inout_ PVOID Graph,
    _In_ INT Operation
    );

PH_PLUGIN_EXPORT
HRESULT
GraphCuIsAcyclicV2(
    _In_ PVOID Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    (void)Graph;
    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;
    return PH_STALE_CUDA_E_FAIL;
}

PH_PLUGIN_EXPORT
HRESULT
GraphCuAddKeysV2(
    _In_ PVOID Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    (void)Graph;
    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;
    return PH_STALE_CUDA_E_FAIL;
}

PH_PLUGIN_EXPORT
HRESULT
GraphCuAssignV2(
    _In_ PVOID Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    (void)Graph;
    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;
    return PH_STALE_CUDA_E_FAIL;
}

PH_PLUGIN_EXPORT
HRESULT
GraphCuVerifyV2(
    _In_ PVOID Graph,
    _In_ ULONG BlocksPerGrid,
    _In_ ULONG ThreadsPerBlock,
    _In_ ULONG SharedMemoryInBytes
    )
{
    (void)Graph;
    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;
    return PH_STALE_CUDA_E_FAIL;
}

PH_PLUGIN_EXPORT
HRESULT
GraphCuAssignedCoverageV2(
    _Inout_ PVOID Graph,
    _In_ INT Operation
    )
{
    (void)Graph;
    (void)Operation;
    return PH_STALE_CUDA_E_FAIL;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    StaleCudaPlugin.c

Abstract:

    Models a stale PerfectHashCuda helper module exporting V2 entry points
    without V3 entry points so mixed-version ABI rejection can be verified.

--*/

#ifdef _WIN32
#define PH_PLUGIN_EXPORT __declspec(dllexport)
#else
#define PH_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

PH_PLUGIN_EXPORT
int
GraphCuIsAcyclicV2(
    void *Graph,
    unsigned int BlocksPerGrid,
    unsigned int ThreadsPerBlock,
    unsigned int SharedMemoryInBytes
    )
{
    (void)Graph;
    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;
    return -1;
}

PH_PLUGIN_EXPORT
int
GraphCuAddKeysV2(
    void *Graph,
    unsigned int BlocksPerGrid,
    unsigned int ThreadsPerBlock,
    unsigned int SharedMemoryInBytes
    )
{
    (void)Graph;
    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;
    return -1;
}

PH_PLUGIN_EXPORT
int
GraphCuAssignV2(
    void *Graph,
    unsigned int BlocksPerGrid,
    unsigned int ThreadsPerBlock,
    unsigned int SharedMemoryInBytes
    )
{
    (void)Graph;
    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;
    return -1;
}

PH_PLUGIN_EXPORT
int
GraphCuVerifyV2(
    void *Graph,
    unsigned int BlocksPerGrid,
    unsigned int ThreadsPerBlock,
    unsigned int SharedMemoryInBytes
    )
{
    (void)Graph;
    (void)BlocksPerGrid;
    (void)ThreadsPerBlock;
    (void)SharedMemoryInBytes;
    return -1;
}

PH_PLUGIN_EXPORT
int
GraphCuAssignedCoverageV2(
    void *Graph,
    int Operation
    )
{
    (void)Graph;
    (void)Operation;
    return -1;
}

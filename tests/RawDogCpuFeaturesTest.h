/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>

Module Name:

    RawDogCpuFeaturesTest.h

Abstract:

    Shared compiled RawDog kernel inspection layout and declaration for
    Online JIT unit tests across x86-64 and ARM64.

--*/

#pragma once

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct _RAWDOG_TEST_KERNEL_INFO {
    const void *Index32Function;
    const void *Index32BatchFunction;
    const void *Index32x4PtrFunction;
    const void *Index32x8PtrFunction;
    const void *Index32x16PtrFunction;
    uint32_t HostHasNeon;
    uint32_t BatchHasBoundCheck;
    uint32_t BatchHasBackEdge;
    uint32_t BatchSimdLanes;
    uint32_t BatchVecMulCount;
    uint32_t BatchHasAvx2Ops;
    uint32_t UsingFastRange;
    uint32_t UsingAsymmetricBipartite;
    uint32_t BatchBank1RangeVec;
    uint32_t BatchBank2RangeVec;
} RAWDOG_TEST_KERNEL_INFO;

int
InspectRawDogCompiledKernels(
    PH_ONLINE_JIT_TABLE *Table,
    uint32_t ExpectedWidth,
    RAWDOG_TEST_KERNEL_INFO *Out
    );

#ifdef __cplusplus
}
#endif

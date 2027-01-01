/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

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
    const void *BatchCode;
    const void *Index32Function;
    const void *Index32BatchFunction;
    const void *Index32x4Function;
    const void *Index32x8Function;
    const void *Index32x16Function;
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

void *
ExchangeRawDogOutputBatch(
    PH_ONLINE_JIT_TABLE *Table,
    void *Function,
    int Legacy
    );

int
InspectRawDogBatch(
    PH_ONLINE_JIT_TABLE *Table,
    uint32_t ExpectedWidth,
    int InspectOutputs,
    RAWDOG_TEST_KERNEL_INFO *Out
    );

int
InspectRawDogCompiledKernels(
    PH_ONLINE_JIT_TABLE *Table,
    uint32_t ExpectedWidth,
    RAWDOG_TEST_KERNEL_INFO *Out
    );

int
TestSymmetricCacheSlices(
    void
    );

int
TestAsymmetricCacheSlices(
    int Reversed
    );

int
TestHybridCacheAffinity(
    void
    );

#ifdef __cplusplus
}

#if !defined(RAWDOG_SKIP_INLINE_CPU_TESTS)
#include <gtest/gtest.h>

TEST(RawDogCpuFeaturesTest, SymmetricZenSlices)
{
    EXPECT_EQ(0, TestSymmetricCacheSlices());
}

TEST(RawDogCpuFeaturesTest, VCacheFirstAndRestrictedAffinity)
{
    EXPECT_EQ(0, TestAsymmetricCacheSlices(0));
}

TEST(RawDogCpuFeaturesTest, FrequencyFirstAndRestrictedAffinity)
{
    EXPECT_EQ(0, TestAsymmetricCacheSlices(1));
}

TEST(RawDogCpuFeaturesTest, HybridEfficiencyAndProcessorGroups)
{
    EXPECT_EQ(0, TestHybridCacheAffinity());
}
#endif
#endif

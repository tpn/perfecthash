/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotJitBindingTest.cpp

Abstract:

    Simulate an older shared library in global scope. Its public entry
    points assume SplitMix64 and cannot interpret a CPU AES mapping.

--*/

#include <gtest/gtest.h>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PerfectHash.h>
#include <memory>

extern "C" __attribute__((visibility("default"))) HRESULT
PhValidateOnlineJitCreate(PH_ONLINE_JIT_CONTEXT *, PH_ONLINE_JIT_HASH_FUNCTION,
                          PCPH_ONLINE_JIT_CREATE_FLAGS, PPERFECT_HASH_HASH_FUNCTION_ID)
{
    return E_INVALIDARG;
}

extern "C" int32_t
PhOnlineJitCompileTableEx(PH_ONLINE_JIT_CONTEXT *, PH_ONLINE_JIT_TABLE *,
                          PH_ONLINE_JIT_BACKEND, uint32_t, PH_ONLINE_JIT_MAX_ISA,
                          PCPH_ONLINE_JIT_COMPILE_FLAGS,
                          PH_ONLINE_JIT_BACKEND *, uint32_t *)
{
    return E_FAIL;
}

extern "C" int32_t
PhOnlineJitGetCudaSourceEx(PH_ONLINE_JIT_TABLE *, PCPH_ONLINE_JIT_CUDA_SOURCE_FLAGS,
                           char **, size_t *)
{
    return E_FAIL;
}

extern "C" int32_t
PhOnlineJitGetCudaTableDescriptor(PH_ONLINE_JIT_TABLE *,
                                  PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *)
{
    return E_FAIL;
}

extern "C" int32_t
PhOnlineJitIndex64Batch(PH_ONLINE_JIT_TABLE *, const uint64_t *, size_t,
                        uint32_t *)
{
    return E_FAIL;
}

TEST(PilotJitBinding, UsesLocalMapping)
{
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    PH_ONLINE_JIT_ENTRY64 Entries[3];
    constexpr uint64_t Keys[] = {42, 43, 44};
    PH_ONLINE_JIT_CREATE_FLAGS Flags{};
    char *Text = nullptr;

    Flags.CompactPilot = 1;
    Flags.PilotAes = 1;
    ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Client(Context, PhOnlineJitClose);
    ASSERT_EQ(PhOnlineJitCreateTable64Ex(Context, PhOnlineJitHashMultiplyShiftRX,
                                        Keys, 3, &Flags, &Table), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Owner(Table, PhOnlineJitReleaseTable);
    EXPECT_EQ(PhOnlineJitPrepareExactEntries(Table, Keys, 3, 8, Entries), S_OK);
    EXPECT_EQ(PhOnlineJitCompileTable(Context, Table, PhOnlineJitBackendAuto,
                                     0, PhOnlineJitMaxIsaAuto), S_OK);
    EXPECT_EQ(PhOnlineJitGetCudaSource(Table, &Text, nullptr),
              PH_E_NOT_IMPLEMENTED);
    EXPECT_EQ(PhOnlineJitGetCudaPtxEx(Table, nullptr, &Text, nullptr),
              PH_E_NOT_IMPLEMENTED);

    constexpr PH_KEY128 Pairs[] = {{42, 1}, {42, 2}, {43, 1}};
    PH_ONLINE_JIT_TABLE *Wide = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable128Ex(Context, PhOnlineJitHashMultiplyShiftRX,
                                         Pairs, 3, &Flags, &Wide), S_OK);
    PhOnlineJitReleaseTable(Wide);
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotJitProtectionTest.cpp

Abstract:

    Deny executable memory in a static RawDog client. Only this executable
    wraps mprotect, and only the calling thread rejects JIT mappings.

--*/

#include <gtest/gtest.h>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PerfectHash.h>
#include <PerfectHash/PerfectHashOnlineJitPrivate.h>
#include <array>
#include <cerrno>
#include <memory>
#include <sys/mman.h>

static thread_local bool DenyExecute;

extern int RealProtect(void *, size_t, int) __asm__("__real_mprotect");
extern int TestProtect(void *, size_t, int) __asm__("__wrap_mprotect");

int
TestProtect(
    void *Address,
    size_t Length,
    int Protection
    )
{
    if (DenyExecute && (Protection & PROT_EXEC)) {
        DenyExecute = false;
        errno = EACCES;
        return -1;
    }
    return RealProtect(Address, Length, Protection);
}

TEST(PerfectHashOnlineJitTests, PilotExecuteDenied)
{
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    const std::array<uint32_t, 5> Keys{0, 1, 17, 52, UINT32_MAX};
    std::array<uint32_t, Keys.size()> Expected{}, Actual{};
    PH_ONLINE_JIT_BACKEND Backend = PhOnlineJitBackendLlvmJit;
    uint32_t Width = 0;
    auto Compile = [&](PH_ONLINE_JIT_BACKEND Target, uint32_t Flags = 0,
                       bool Deny = true) {
        DenyExecute = Deny;
        const auto Status = PhOnlineJitCompileTableEx(
            Context, Table, Target, 16, PhOnlineJitMaxIsaAuto, Flags,
            &Backend, &Width);
        EXPECT_FALSE(DenyExecute) << "Missing execute permission request";
        DenyExecute = false;
        return Status;
    };
    auto Probe = [&](auto &Output) {
        return PhOnlineJitIndex32Batch(Table, Keys.data(), Keys.size(),
                                        Output.data());
    };

    ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Client(Context, PhOnlineJitClose);
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(
        Context, PhOnlineJitHashMultiplyShiftR, Keys.data(), Keys.size(),
        PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT, &Table), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Owner(Table, PhOnlineJitReleaseTable);
    ASSERT_EQ(Probe(Expected), S_OK);

    ASSERT_EQ(Compile(PhOnlineJitBackendAuto), S_OK);
    EXPECT_EQ(Backend, PhOnlineJitBackendAuto);
    EXPECT_EQ(Width, 1u);
    EXPECT_EQ(Table->PilotBatch, nullptr);
    ASSERT_EQ(Probe(Actual), S_OK);
    EXPECT_EQ(Actual, Expected);
    EXPECT_EQ(Compile(PhOnlineJitBackendRawDogJit), PH_E_SYSTEM_CALL_FAILED);
    EXPECT_EQ(Compile(PhOnlineJitBackendAuto,
                      PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH),
              PH_E_NOT_IMPLEMENTED);

    ASSERT_EQ(Compile(PhOnlineJitBackendAuto, 0, false), S_OK);
    ASSERT_EQ(Backend, PhOnlineJitBackendRawDogJit);
    const auto Installed = Table->PilotBatch;
    ASSERT_NE(Installed, nullptr);

    EXPECT_EQ(Compile(PhOnlineJitBackendAuto,
                      PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH),
              PH_E_SYSTEM_CALL_FAILED);
    EXPECT_FALSE(Table->UsePrefetchBatch);
    ASSERT_EQ(Table->PilotBatch, Installed);
    Actual.fill(UINT32_MAX);
    ASSERT_EQ(Probe(Actual), S_OK);
    EXPECT_EQ(Actual, Expected);
}

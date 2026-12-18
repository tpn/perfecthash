/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotJitProtectionTest.cpp

Abstract:

    Exercise denied executable memory and unavailable ARM64 NEON in
    an isolated static RawDog client.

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

#if defined(__aarch64__)
static thread_local bool DisableNeon;
extern "C" BOOL PhTestPilotHasNeon();
extern BOOL TestHasNeon() __asm__("__wrap_GraphHasNeon");

BOOL
TestHasNeon()
{
    return DisableNeon ? FALSE : PhTestPilotHasNeon();
}
#endif

//
// Give the public dispatcher two valid leaf entries with different effects.
// The base returns slot zero. The entry at +16 returns slot one.
//

static_assert(PH_PILOT_D32_ENTRY_OFFSET == 16);
extern "C" void PilotDispatchProbe(const void *, uint32_t *, size_t, uint64_t *);
__asm__(".pushsection .text\n"
        ".balign 16\n"
        ".globl PilotDispatchProbe\n"
        "PilotDispatchProbe:\n"
#if defined(__x86_64__)
        "endbr64\nmovl $0, (%rsi)\nret\n"
        ".balign 16\n"
        "endbr64\nmovl $1, (%rsi)\nret\n"
#elif defined(__aarch64__)
        "hint #34\nstr wzr, [x1]\nret\n"     // bti c
        ".balign 16\n"
        "hint #34\nmov w9, #1\nstr w9, [x1]\nret\n"
#endif
        ".popsection\n");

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

template <typename Key, typename Entry, typename Create, typename Batch,
          typename Lookup>
static void
CheckPilotDispatch(
    PH_ONLINE_JIT_CONTEXT *Context,
    Create NewTable,
    Batch IndexBatch,
    Lookup Exact
    )
{
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    const std::array<Key, 2> Keys{17, Key(-1)};
    std::array<uint32_t, 2> Slots{};
    std::array<Entry, 2> Entries{};
    PH_ONLINE_JIT_VERIFY Verify{};

    ASSERT_EQ(NewTable(Context, PhOnlineJitHashMultiplyShiftR, Keys.data(),
                       Keys.size(), PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT,
                       &Table), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Owner(Table, PhOnlineJitReleaseTable);
    ASSERT_EQ(IndexBatch(Table, Keys.data(), Keys.size(), Slots.data()), S_OK);
    for (size_t Index = 0; Index < Keys.size(); ++Index) {
        ASSERT_LT(Slots[Index], Entries.size());
        Entries[Slots[Index]].Key = Keys[Index];
        Entries[Slots[Index]].Row = 100 + Slots[Index];
    }
    Verify.SizeOfStruct = sizeof(Verify);
    Verify.NumberOfSlots = Entries.size();
    Verify.Entries = Entries.data();

    auto Recording = *Table;
    Recording.PilotBatch = PilotDispatchProbe;
    for (uint32_t Slot : {0u, 1u}) {
        uint32_t Output = UINT32_MAX;

        Recording.PilotHasPrefetch = Slot ? PH_PILOT_PREFETCH_D32 : TRUE;
        ASSERT_EQ(IndexBatch(&Recording, Keys.data(), 1, &Output), S_OK);
        EXPECT_EQ(Output, Slot);
        for (const auto &EntryValue : Entries) {
            Output = 0;
            ASSERT_EQ(Exact(&Recording, &EntryValue.Key, 1, &Verify, &Output),
                      S_OK);
            EXPECT_EQ(Output, EntryValue.Key == Entries[Slot].Key ?
                              EntryValue.Row : UINT32_MAX);
        }
    }
}

TEST(PerfectHashOnlineJitTests, PilotD32EntryDispatch)
{
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;

    ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Client(Context, PhOnlineJitClose);
    CheckPilotDispatch<uint32_t, PH_ONLINE_JIT_ENTRY32>(
        Context, PhOnlineJitCreateTable32Ex, PhOnlineJitIndex32Batch,
        PhOnlineJitLookupExact32);
    CheckPilotDispatch<uint64_t, PH_ONLINE_JIT_ENTRY64>(
        Context, PhOnlineJitCreateTable64Ex, PhOnlineJitIndex64Batch,
        PhOnlineJitLookupExact64);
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
                       bool Deny = true, uint32_t Requested = 16) {
        DenyExecute = Deny;
        const auto Status = PhOnlineJitCompileTableEx(
            Context, Table, Target, Requested, PhOnlineJitMaxIsaAuto, Flags,
            &Backend, &Width);
        if (Status == PH_E_SYSTEM_CALL_FAILED) {
            EXPECT_EQ(errno, EACCES);
        }
        if (Status != PH_E_NOT_IMPLEMENTED ||
            !(Flags & PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH)) {
            EXPECT_FALSE(DenyExecute) << "Missing execute permission request";
        }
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

    constexpr auto Deep = PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH;
    const auto Denied = Compile(PhOnlineJitBackendAuto, Deep, true, 0);
#if defined(__x86_64__)
    const bool Supported = __builtin_cpu_supports("avx2") != 0;
#elif defined(__aarch64__)
    const bool Supported = PhTestPilotHasNeon() != FALSE;
#else
    const bool Supported = false;
#endif
    ASSERT_EQ(Denied, Supported ? PH_E_SYSTEM_CALL_FAILED :
                                  PH_E_NOT_IMPLEMENTED);
    EXPECT_EQ(Table->PilotBatch, nullptr);
    EXPECT_FALSE(Table->UsePrefetchBatch);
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
    EXPECT_EQ(Compile(PhOnlineJitBackendAuto, Deep, true, 0), Denied);
    EXPECT_FALSE(Table->UsePrefetchBatch);
    ASSERT_EQ(Table->PilotBatch, Installed);
    Actual.fill(UINT32_MAX);
    ASSERT_EQ(Probe(Actual), S_OK);
    EXPECT_EQ(Actual, Expected);
}

#if defined(__aarch64__)

TEST(PerfectHashOnlineJitTests, PilotWithoutNeon)
{
    struct NeonOverride {
        NeonOverride() { DisableNeon = true; }
        ~NeonOverride() { DisableNeon = false; }
    } Override;
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    std::array<uint32_t, 33> Keys{}, Expected{}, Actual{};
    PH_ONLINE_JIT_BACKEND Backend = PhOnlineJitBackendAuto;
    uint32_t Width = 0;
    uint64_t Scratch[PH_PILOT_BATCH_SCRATCH_QWORDS];
    constexpr auto Flags = PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH |
                           PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH;
    auto Compile = [&](uint32_t Requested) {
        return PhOnlineJitCompileTableEx(
            Context, Table, PhOnlineJitBackendRawDogJit, Requested,
            PhOnlineJitMaxIsaNeon, Flags, &Backend, &Width);
    };

    for (size_t Index = 0; Index < Keys.size(); ++Index) {
        Keys[Index] = uint32_t(Index) * 0x9E3779B9u;
    }
    ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Client(Context, PhOnlineJitClose);
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(
        Context, PhOnlineJitHashMultiplyShiftR, Keys.data(), Keys.size(),
        PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT, &Table), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Owner(Table, PhOnlineJitReleaseTable);
    ASSERT_EQ(PhOnlineJitIndex32Batch(Table, Keys.data(), Keys.size(),
                                      Expected.data()), S_OK);

    ASSERT_EQ(Compile(1), S_OK);
    const auto SingleSize = Table->PilotCodeSize;
    ASSERT_EQ(Compile(16), S_OK);
    ASSERT_EQ(Backend, PhOnlineJitBackendRawDogJit);
    EXPECT_EQ(Width, 16u);
    EXPECT_EQ(Table->CompiledVectorWidth, Width);
    EXPECT_GT(Table->PilotCodeSize, SingleSize);
    EXPECT_FALSE(Table->PilotHasPrefetch);
    ASSERT_NE(Table->PilotBatch, nullptr);
    Table->PilotBatch(Keys.data(), Actual.data(), Keys.size(), Scratch);
    EXPECT_EQ(Actual, Expected);

    const auto Installed = Table->PilotBatch;
    const auto Size = Table->PilotCodeSize;
    const auto Prefetch = Table->UsePrefetchBatch;
    for (uint32_t Requested : {0u, 16u}) {
        ASSERT_EQ(PhOnlineJitCompileTableEx(
            Context, Table, PhOnlineJitBackendRawDogJit, Requested,
            PhOnlineJitMaxIsaNeon,
            PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH, nullptr, nullptr),
            PH_E_NOT_IMPLEMENTED);
        ASSERT_EQ(Table->PilotBatch, Installed);
        EXPECT_EQ(Table->PilotCodeSize, Size);
        EXPECT_EQ(Table->CompiledVectorWidth, 16u);
        EXPECT_EQ(Table->UsePrefetchBatch, Prefetch);
        EXPECT_FALSE(Table->PilotHasPrefetch);
        Actual.fill(UINT32_MAX);
        ASSERT_EQ(PhOnlineJitIndex32Batch(Table, Keys.data(), Keys.size(),
                                          Actual.data()), S_OK);
        EXPECT_EQ(Actual, Expected);
    }
}

#endif

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PilotJitProtectionTest.cpp

Abstract:

    Exercise denied executable memory, unavailable ARM64 NEON and
    guarded batch entry points in an isolated static RawDog client.

--*/

#include "OnlineJitFlagWord.hpp"

#include <gtest/gtest.h>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PerfectHash.h>
#include <PerfectHash/PerfectHashOnlineJitPrivate.h>
#include <PerfectHash/PilotMphf.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <initializer_list>
#include <memory>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static thread_local bool DenyExecute;

#if defined(__aarch64__)
static thread_local bool DisableNeon;
extern "C" BOOL PhTestPilotHasNeon();
extern "C" BOOL PhTestPilotHasSve2();
extern BOOL TestHasNeon() __asm__("__wrap_GraphHasNeon");

BOOL
TestHasNeon()
{
    return DisableNeon ? FALSE : PhTestPilotHasNeon();
}
#endif

//
// Give the public dispatcher distinct entries so we can observe its choice.
// The base returns slot zero. The D32 entry at +16 returns slot one.
// On x64 the scalar entry at +64 echoes the key. The last byte
// distinguishes the scalar extension from an old batch ending in RET.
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
        ".fill 64 - (. - PilotDispatchProbe), 1, 0xcc\n"
        "endbr64\nmovl %esi, (%rdx)\nxorl %eax, %eax\nret\n"
        ".fill 318 - (. - PilotDispatchProbe), 1, 0xcc\n"
        ".byte 0xc3, 0xcc\n"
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

    PH_ONLINE_JIT_CREATE_FLAGS CreateFlags{};
    CreateFlags.CompactPilot = 1;
    ASSERT_EQ(NewTable(Context, PhOnlineJitHashMultiplyShiftR, Keys.data(),
                       Keys.size(), &CreateFlags,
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
        if constexpr (sizeof(Key) == 4) {
            // A legacy mapping uses the base entry even in D32 mode.
            // The portable lookup would return the other slot.
            Output = UINT32_MAX;
            ASSERT_EQ(PhOnlineJitIndex32(&Recording, Entries[1].Key, &Output),
                      S_OK);
            EXPECT_EQ(Output, 0u);
#if defined(__x86_64__)
            // The same function pointer can name a replacement mapping.
            // Check the active length and trailer on every lookup.
            Recording.PilotCodeSize = 320;
            ASSERT_EQ(PhOnlineJitIndex32(&Recording, UINT32_MAX, &Output),
                      S_OK);
            EXPECT_EQ(Output, UINT32_MAX);
            Recording.PilotCodeSize = 319;
            ASSERT_EQ(PhOnlineJitIndex32(&Recording, Entries[1].Key, &Output),
                      S_OK);
            EXPECT_EQ(Output, 0u);
            Recording.PilotCodeSize = 0;
#endif
        }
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

template <typename Key, typename Create, typename Scalar>
static void
CheckGuardedPilotBatch(
    PH_ONLINE_JIT_CONTEXT *Context,
    size_t NumberOfKeys,
    PH_ONLINE_JIT_MAX_ISA Isa,
    Create NewTable,
    Scalar Reference,
    bool UseAes = false
    )
{
    SCOPED_TRACE(sizeof(Key));
    SCOPED_TRACE(NumberOfKeys);
    SCOPED_TRACE(Isa);
    SCOPED_TRACE(UseAes);
    const auto MakeKey = [](uint64_t Index) {
        constexpr uint64_t Step = 0x9E3779B97F4A7C15ULL;
        if constexpr (sizeof(Key) == 16) {
            return Key{Index * Step, (Index + 7) * 0xBF58476D1CE4E5B9ULL};
        } else {
            return Key(Index * Step);
        }
    };
    constexpr size_t Counts[] = {
        0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65,
        127, 128, 511, 512, 513, 519, 4096
    };
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    std::vector<Key> Keys(NumberOfKeys);
    std::array<Key, 4096> Probes;
    std::array<uint32_t, 4096> Expected;

    for (size_t Index = 0; Index < Keys.size(); ++Index) {
        Keys[Index] = MakeKey(Index);
    }
    PH_ONLINE_JIT_CREATE_FLAGS CreateFlags{};
    CreateFlags.CompactPilot = 1;
    CreateFlags.PilotAes = UseAes;
    ASSERT_EQ(NewTable(Context, PhOnlineJitHashMultiplyShiftR, Keys.data(),
                       Keys.size(), &CreateFlags, &Table), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Owner(Table, PhOnlineJitReleaseTable);
    ASSERT_NE(Table->PilotTable, nullptr);
    ASSERT_EQ(Table->PilotTable->NumParts == 1,
              NumberOfKeys < PH_PILOT_MULTI_SHARD_MIN_KEYS);
    ASSERT_EQ(Table->PilotTable->KeySizeInBytes, sizeof(Key));
    for (size_t Index = 0; Index < Probes.size(); ++Index) {
        Probes[Index] = Index % 2 ? MakeKey(NumberOfKeys + Index) :
                                   Keys[(Index / 2) % NumberOfKeys];
    }
    auto Software = *Table->PilotTable;
    Software.Flags.HardwareAes = 0;
    Reference(&Software, Probes.data(), Probes.size(), Expected.data());

    //
    // End each array at an inaccessible page, including zero-length arrays.
    // Guard the tighter 768-byte ARM64 bound even though the common caller
    // reserves 1,152 bytes for the three x64 blocks.
    //

    const auto PageSize = sysconf(_SC_PAGESIZE);
    ASSERT_GT(PageSize, 0);
    const size_t Page = size_t(PageSize);
    const size_t Span = ((sizeof(Probes) + Page - 1) / Page + 1) * Page;
    auto Unmap = [Span](BYTE *Address) { munmap(Address, 3 * Span); };
    auto *Base = static_cast<BYTE *>(mmap(
        nullptr, 3 * Span, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(Base, MAP_FAILED);
    std::unique_ptr<BYTE, decltype(Unmap)> Memory(Base, Unmap);
    auto *Guard = Base + Span - Page;
    for (size_t Index = 0; Index < 3; ++Index) {
        ASSERT_EQ(mprotect(Guard + Index * Span, Page, PROT_NONE), 0);
    }
    auto *End = reinterpret_cast<uint64_t *>(Guard + 2 * Span);
#if defined(__aarch64__)
    constexpr size_t DeepWords = 768 / sizeof(uint64_t);
    uint64_t *Legacy = nullptr;
#else
    constexpr size_t DeepWords = PH_PILOT_BATCH_SCRATCH_QWORDS;
    auto *Legacy = End - 48;
#endif
    static_assert(DeepWords <= PH_PILOT_BATCH_SCRATCH_QWORDS);
    for (bool Deep : {false, true}) {
        PH_ONLINE_JIT_COMPILE_FLAGS Flag{};
        Flag.PrefetchBatch = !Deep;
        Flag.DeepPrefetchBatch = Deep;
        if (Isa == PhOnlineJitMaxIsaAvx && Deep) {
            continue;
        }
        SCOPED_TRACE(FlagWord(Flag));
        ASSERT_EQ(PhOnlineJitCompileTableEx(
            Context, Table, PhOnlineJitBackendRawDogJit, 16, Isa, &Flag,
            nullptr, nullptr), S_OK);
        ASSERT_NE(Table->PilotBatch, nullptr);
        const auto Mode = Isa == PhOnlineJitMaxIsaSve2 ?
                          PH_PILOT_PREFETCH_SHORT : TRUE;
        ASSERT_EQ(Table->PilotHasPrefetch,
                  Deep ? PH_PILOT_PREFETCH_D32 : Mode);
#if defined(__aarch64__)
        if (Isa == PhOnlineJitMaxIsaSve2) {
            //
            // Matching output alone cannot detect a downgrade to NEON.
            // Ignore register allocation when checking the SVE instructions.
            //

            auto *Code = reinterpret_cast<const uint32_t *>(Table->PilotBatch);
            auto *Limit = Code + Table->PilotCodeSize / sizeof(*Code);
            auto Has = [&](uint32_t Mask, uint32_t Opcode) {
                return std::any_of(Code, Limit, [=](uint32_t Word) {
                    return (Word & Mask) == Opcode;
                });
            };
            EXPECT_TRUE(Has(0xFFE0E01Fu, 0xC4608000u)); // prfb pldl1keep
            EXPECT_TRUE(Has(0xFFE0E000u, 0xC440C000u)); // ld1b gather
            EXPECT_TRUE(Has(0xFFFFE000u, 0x04D30000u)); // umulh
            if (UseAes) {
                EXPECT_TRUE(Has(0xFFFFFC00u, 0x4E284800u)); // aese
                EXPECT_TRUE(Has(0xFFFFFC00u, 0x4E286800u)); // aesmc
                EXPECT_FALSE(Has(0xFFE0E000u, 0xC5E0C000u)); // ld1d gather
            }
        }
#elif defined(__x86_64__)
        if (UseAes) {
            auto *Code = reinterpret_cast<const uint8_t *>(Table->PilotBatch);
            auto *Limit = Code + Table->PilotCodeSize;
            const auto Has = [&](std::initializer_list<uint8_t> Bytes) {
                return std::search(Code, Limit, Bytes.begin(), Bytes.end()) !=
                       Limit;
            };
            EXPECT_TRUE(Has({0x66, 0x0F, 0x38, 0xDC})); // scalar aesenc
            if (Isa == PhOnlineJitMaxIsaAvx || !PhAesVaesAvailable()) {
                EXPECT_TRUE(Has({0xC4, 0xE2, 0x79, 0xDC})); // vaesenc xmm
            } else if (Isa == PhOnlineJitMaxIsaAvx2) {
                EXPECT_TRUE(Has({0xC4, 0xE2, 0x7D, 0xDC})); // vaesenc ymm
            } else {
                EXPECT_TRUE(Has({0x62, 0xF2, 0x7D, 0x48, 0xDC})); // zmm
            }
        }
#endif
        for (size_t Count : Counts) {
            SCOPED_TRACE(Count);
            auto *Input = reinterpret_cast<Key *>(Guard) - Count;
            auto *Output = reinterpret_cast<uint32_t *>(Guard + Span) - Count;
            std::copy_n(Probes.begin(), Count, Input);
            std::fill_n(Output, Count, UINT32_MAX);
            Table->PilotBatch(Input, Output, Count, Legacy);
            ASSERT_TRUE(std::equal(Output, Output + Count, Expected.begin()));
            if (Deep) {
                auto D32 = reinterpret_cast<PH_PILOT_D32_FUNCTION>(
                    reinterpret_cast<uintptr_t>(Table->PilotBatch) +
                    PH_PILOT_D32_ENTRY_OFFSET);
                auto *Scratch = End - DeepWords;
                std::fill(Scratch, End, UINT64_MAX);
                std::fill_n(Output, Count, UINT32_MAX);
                D32(Input, Output, Count, Scratch);
                ASSERT_TRUE(std::equal(Output, Output + Count,
                                       Expected.begin()));
                if (Count == Probes.size()) {
                    EXPECT_TRUE(std::any_of(Scratch, End, [](uint64_t Word) {
                        return Word != UINT64_MAX;
                    }));
                }
            }
        }
    }
}

TEST(PerfectHashOnlineJitTests, PilotGuardedPrefetchEntries)
{
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    std::vector<PH_ONLINE_JIT_MAX_ISA> Isas;
#if defined(__aarch64__)
    if (PhTestPilotHasNeon()) {
        Isas.push_back(PhOnlineJitMaxIsaNeon);
    }
    if (PhTestPilotHasSve2()) {
        Isas.push_back(PhOnlineJitMaxIsaSve2);
    }
#elif defined(__x86_64__)
    if (__builtin_cpu_supports("avx") && PhAesAvailable()) {
        Isas.push_back(PhOnlineJitMaxIsaAvx);
    }
    if (__builtin_cpu_supports("avx2")) {
        Isas.push_back(PhOnlineJitMaxIsaAvx2);
        if (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512dq")) {
            Isas.push_back(PhOnlineJitMaxIsaAvx512);
        }
    }
#endif
    if (Isas.empty()) {
        GTEST_SKIP() << "No native CompactPilot prefetch ISA";
    }
    ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Client(Context, PhOnlineJitClose);
    ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(Context, 123456789, 1), S_OK);
    for (auto Isa : Isas) {
        for (size_t Count : {31ULL, PH_PILOT_MULTI_SHARD_MIN_KEYS}) {
            if (Isa != PhOnlineJitMaxIsaAvx) {
                CheckGuardedPilotBatch<uint32_t>(Context, Count, Isa,
                    PhOnlineJitCreateTable32Ex, PhPilotMphfIndex32BatchScalar);
                CheckGuardedPilotBatch<uint64_t>(Context, Count, Isa,
                    PhOnlineJitCreateTable64Ex, PhPilotMphfIndex64BatchScalar);
            }
            if (PhAesAvailable()) {
                CheckGuardedPilotBatch<uint32_t>(Context, Count, Isa,
                    PhOnlineJitCreateTable32Ex,
                    PhPilotMphfIndex32BatchScalar, true);
                CheckGuardedPilotBatch<uint64_t>(Context, Count, Isa,
                    PhOnlineJitCreateTable64Ex,
                    PhPilotMphfIndex64BatchScalar, true);
                CheckGuardedPilotBatch<PH_KEY128>(Context, Count, Isa,
                    PhOnlineJitCreateTable128Ex,
                    PhPilotMphfIndex128Batch, true);
            }
        }
    }
}

TEST(PerfectHashOnlineJitTests, PilotExecuteDenied)
{
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    const std::array<uint32_t, 5> Keys{0, 1, 17, 52, UINT32_MAX};
    std::array<uint32_t, Keys.size()> Expected{}, Actual{};
    PH_ONLINE_JIT_BACKEND Backend = PhOnlineJitBackendLlvmJit;
    uint32_t Width = 0;
    auto Compile = [&](PH_ONLINE_JIT_BACKEND Target,
                       PCPH_ONLINE_JIT_COMPILE_FLAGS Flags = nullptr,
                       bool Deny = true, uint32_t Requested = 16) {
        DenyExecute = Deny;
        const auto Status = PhOnlineJitCompileTableEx(
            Context, Table, Target, Requested, PhOnlineJitMaxIsaAuto, Flags,
            &Backend, &Width);
        if (Status == PH_E_SYSTEM_CALL_FAILED) {
            EXPECT_EQ(errno, EACCES);
        }
        if (Status != PH_E_NOT_IMPLEMENTED ||
            !Flags || !Flags->DeepPrefetchBatch) {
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
    PH_ONLINE_JIT_CREATE_FLAGS CreateFlags{};
    CreateFlags.CompactPilot = 1;
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(
        Context, PhOnlineJitHashMultiplyShiftR, Keys.data(), Keys.size(),
        &CreateFlags, &Table), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Owner(Table, PhOnlineJitReleaseTable);
    ASSERT_EQ(Probe(Expected), S_OK);

    PH_ONLINE_JIT_COMPILE_FLAGS Deep{};
    Deep.DeepPrefetchBatch = 1;
    PH_ONLINE_JIT_COMPILE_FLAGS Strict{};
    Strict.StrictVectorWidth = 1;
    PH_ONLINE_JIT_COMPILE_FLAGS Prefetch{};
    Prefetch.PrefetchBatch = 1;
    const auto Denied = Compile(PhOnlineJitBackendAuto, &Deep, true, 0);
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
    EXPECT_EQ(Compile(PhOnlineJitBackendAuto, &Strict),
              PH_E_NOT_IMPLEMENTED);

    ASSERT_EQ(Compile(PhOnlineJitBackendAuto, nullptr, false), S_OK);
    ASSERT_EQ(Backend, PhOnlineJitBackendRawDogJit);
    const auto Installed = Table->PilotBatch;
    ASSERT_NE(Installed, nullptr);

    EXPECT_EQ(Compile(PhOnlineJitBackendAuto, &Prefetch),
              PH_E_SYSTEM_CALL_FAILED);
    EXPECT_EQ(Compile(PhOnlineJitBackendAuto, &Deep, true, 0), Denied);
    EXPECT_FALSE(Table->UsePrefetchBatch);
    ASSERT_EQ(Table->PilotBatch, Installed);
    Actual.fill(UINT32_MAX);
    ASSERT_EQ(Probe(Actual), S_OK);
    EXPECT_EQ(Actual, Expected);
}

#if defined(__aarch64__)

template <typename Key, typename Create, typename Batch, typename Lookup>
static void
CheckSve2PilotRouting(
    PH_ONLINE_JIT_CONTEXT *Context,
    Create NewTable,
    Batch IndexBatch,
    Batch Prefetch,
    Lookup Exact
    )
{
    SCOPED_TRACE(sizeof(Key));
    PH_ONLINE_JIT_COMPILE_FLAGS Default{};
    Default.StrictVectorWidth = 0;
    PH_ONLINE_JIT_COMPILE_FLAGS Deep{};
    Deep.DeepPrefetchBatch = 1;
    PH_ONLINE_JIT_COMPILE_FLAGS Ordinary{};
    Ordinary.PrefetchBatch = 1;
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    std::vector<Key> Keys(1000000);
    std::vector<Key> Ordered(Keys.size());
    std::vector<uint32_t> Slots(Keys.size());
    std::array<Key, 64> Probes;
    std::array<uint32_t, 64> Output;
    PH_ONLINE_JIT_VERIFY Verify{};

    for (size_t Index = 0; Index < Keys.size(); ++Index) {
        Keys[Index] = Key(Index * 0x9E3779B97F4A7C15ULL);
    }
    PH_ONLINE_JIT_CREATE_FLAGS CreateFlags{};
    CreateFlags.CompactPilot = 1;
    ASSERT_EQ(NewTable(Context, PhOnlineJitHashMultiplyShiftR, Keys.data(),
                       Keys.size(), &CreateFlags,
                       &Table), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        Owner(Table, PhOnlineJitReleaseTable);
    ASSERT_EQ(IndexBatch(Table, Keys.data(), Keys.size(), Slots.data()), S_OK);
    for (size_t Index = 0; Index < Slots.size(); ++Index) {
        ASSERT_LT(Slots[Index], Ordered.size());
        Ordered[Slots[Index]] = Keys[Index];
    }
    Verify.SizeOfStruct = sizeof(Verify);
    Verify.NumberOfSlots = Ordered.size();
    Verify.Keys = Ordered.data();

    //
    // The real member maps to slot two. The recording entries return
    // zero and one, so identical slot math cannot mask a dispatch change.
    // This table also triggers automatic prefetch with no explicit flag.
    //

    Probes.fill(Ordered[2]);
    for (auto Flag : {Default, Ordinary, Deep}) {
        SCOPED_TRACE(FlagWord(Flag));
        ASSERT_EQ(PhOnlineJitCompileTableEx(
            Context, Table, PhOnlineJitBackendRawDogJit, 16,
            PhOnlineJitMaxIsaSve2, &Flag, nullptr, nullptr), S_OK);
        ASSERT_NE(Table->PilotBatch, nullptr);
        ASSERT_EQ(Table->PilotHasPrefetch, Flag.DeepPrefetchBatch ?
                  PH_PILOT_PREFETCH_D32 : PH_PILOT_PREFETCH_SHORT);
        auto Recording = *Table;
        Recording.PilotBatch = PilotDispatchProbe;
        for (auto Call : {IndexBatch, Prefetch}) {
            for (size_t Count : {63u, 64u}) {
                Output.fill(UINT32_MAX);
                ASSERT_EQ(Call(&Recording, Probes.data(), Count, Output.data()),
                          S_OK);
                EXPECT_EQ(Output[0], Flag.DeepPrefetchBatch ? 1u : (Count < 64 ? 0u : 2u));
            }
        }
        if (!Flag.DeepPrefetchBatch) {
            //
            // An older compiler replaces only the prefetch byte and
            // entry point. Neither legacy mode may retain the cutoff.
            //

            for (auto Mode : {1u, PH_PILOT_PREFETCH_D32}) {
                Recording = *Table;
                Recording.PilotHasPrefetch = static_cast<BYTE>(Mode);
                Recording.PilotBatch = PilotDispatchProbe;
                Output.fill(UINT32_MAX);
                ASSERT_EQ(Prefetch(&Recording, Probes.data(), Probes.size(),
                                   Output.data()), S_OK);
                EXPECT_EQ(Output[0], Mode == PH_PILOT_PREFETCH_D32 ? 1u : 0u);
            }
            Recording = *Table;
            Recording.PilotBatch = [](const void *, uint32_t *Out,
                                      size_t Count, uint64_t *) {
                std::fill_n(Out, Count, 0u);
            };
            Output.fill(2u);
            ASSERT_EQ(Exact(&Recording, Probes.data(), Probes.size(), &Verify,
                            Output.data()), S_OK);
            for (auto Row : Output) {
                EXPECT_EQ(Row, UINT32_MAX);
            }
        }
    }
}

TEST(PerfectHashOnlineJitTests, PilotGuardedSve2IndexRouting)
{
    if (!PhTestPilotHasSve2()) {
        GTEST_SKIP() << "SVE2 unavailable";
    }
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Client(Context, PhOnlineJitClose);
    ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(Context, 123456789, 1), S_OK);
    CheckSve2PilotRouting<uint32_t>(
        Context, PhOnlineJitCreateTable32Ex, PhOnlineJitIndex32Batch,
        PhOnlineJitIndex32BatchPrefetch, PhOnlineJitLookupExact32);
    CheckSve2PilotRouting<uint64_t>(
        Context, PhOnlineJitCreateTable64Ex, PhOnlineJitIndex64Batch,
        PhOnlineJitIndex64BatchPrefetch, PhOnlineJitLookupExact64);
}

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
    PH_ONLINE_JIT_COMPILE_FLAGS Flags{};
    Flags.StrictVectorWidth = 1;
    Flags.PrefetchBatch = 1;
    auto Compile = [&](uint32_t Requested) {
        return PhOnlineJitCompileTableEx(
            Context, Table, PhOnlineJitBackendRawDogJit, Requested,
            PhOnlineJitMaxIsaNeon, &Flags, &Backend, &Width);
    };

    for (size_t Index = 0; Index < Keys.size(); ++Index) {
        Keys[Index] = uint32_t(Index) * 0x9E3779B9u;
    }
    ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Client(Context, PhOnlineJitClose);
    PH_ONLINE_JIT_CREATE_FLAGS CreateFlags{};
    CreateFlags.CompactPilot = 1;
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(
        Context, PhOnlineJitHashMultiplyShiftR, Keys.data(), Keys.size(),
        &CreateFlags, &Table), S_OK);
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
        PH_ONLINE_JIT_COMPILE_FLAGS Deep{};
        Deep.DeepPrefetchBatch = 1;
        ASSERT_EQ(PhOnlineJitCompileTableEx(
            Context, Table, PhOnlineJitBackendRawDogJit, Requested,
            PhOnlineJitMaxIsaNeon,
            &Deep, nullptr, nullptr),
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

TEST(PerfectHashOnlineJitTests, ChmWithoutNeon)
{
    struct NeonOverride {
        NeonOverride() { DisableNeon = true; }
        ~NeonOverride() { DisableNeon = false; }
    } Override;
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    std::array<uint32_t, 33> Keys{};
    PH_ONLINE_JIT_BACKEND Backend = PhOnlineJitBackendAuto;
    uint32_t Width = 0;

    for (size_t Index = 0; Index < Keys.size(); ++Index) {
        Keys[Index] = uint32_t(Index + 1) * 0x9E3779B9u;
    }
    ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        Client(Context, PhOnlineJitClose);

    struct TableCase {
        PH_ONLINE_JIT_HASH_FUNCTION Hash;
        PH_ONLINE_JIT_CREATE_FLAGS CreateFlags;
    };
    PH_ONLINE_JIT_CREATE_FLAGS Fast{};
    Fast.FastRange = 1;
    PH_ONLINE_JIT_COMPILE_FLAGS Strict{};
    Strict.StrictVectorWidth = 1;
    const TableCase Cases[] = {
        {PhOnlineJitHashMulshrolate4RX, {}},
        {PhOnlineJitHashXorShiftMultiplyRX, Fast},
    };

    for (const auto &Case : Cases) {
        PH_ONLINE_JIT_TABLE *Table = nullptr;
        std::array<uint32_t, 33> Expected{}, Actual{};

        ASSERT_EQ(PhOnlineJitCreateTable32Ex(
            Context, Case.Hash, Keys.data(), Keys.size(),
            &Case.CreateFlags, &Table), S_OK);
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
            Owner(Table, PhOnlineJitReleaseTable);
        ASSERT_EQ(PhOnlineJitIndex32Batch(Table, Keys.data(), Keys.size(),
                                          Expected.data()), S_OK);

        struct TableShim {
            PPERFECT_HASH_TABLE_VTBL Vtbl;
        };
        auto *Inner = Table->Table;
        auto *Shim = reinterpret_cast<TableShim *>(Inner);

        // Explicit vector-only internal compile flags must reject when NEON is
        // unavailable on the host.
        PERFECT_HASH_TABLE_COMPILE_FLAGS VecOnlyFlags{};
        VecOnlyFlags.Jit = TRUE;
        VecOnlyFlags.JitBackendRawDog = TRUE;
        VecOnlyFlags.JitVectorIndex32x8 = TRUE;
        VecOnlyFlags.JitMaxIsa = PerfectHashJitMaxIsaNeon;
        EXPECT_EQ(Shim->Vtbl->Compile(Inner, &VecOnlyFlags,
                                      PerfectHashArm64CpuArchId),
                  PH_E_NOT_IMPLEMENTED);

        // Public fixed-width compiles (both Auto and Neon max-ISA caps,
        // including STRICT_VECTOR_WIDTH) must succeed via the non-NEON scalar
        // path, reporting non-vector flags and Auto effective ISA on multi-key
        // requests (ReqWidth > 1).
        for (auto MaxIsa : {PhOnlineJitMaxIsaNeon, PhOnlineJitMaxIsaAuto}) {
            for (uint32_t ReqWidth : {1u, 4u, 8u, 16u}) {
                ASSERT_EQ(PhOnlineJitCompileTableEx(
                              Context, Table, PhOnlineJitBackendRawDogJit,
                              ReqWidth, MaxIsa,
                              &Strict,
                              &Backend, &Width),
                          S_OK);
                EXPECT_EQ(Backend, PhOnlineJitBackendRawDogJit);
                EXPECT_EQ(Width, ReqWidth);

                PPERFECT_HASH_TABLE_JIT_INTERFACE JitIf = nullptr;
                ASSERT_EQ(Shim->Vtbl->QueryInterface(
                              Inner,
                              &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
                              reinterpret_cast<void **>(&JitIf)),
                          S_OK);
                ASSERT_NE(JitIf, nullptr);
                PERFECT_HASH_TABLE_JIT_INFO Info{};
                ASSERT_EQ(JitIf->Vtbl->GetInfo(JitIf, &Info), S_OK);
                JitIf->Vtbl->Release(JitIf);
                EXPECT_TRUE(Info.Flags.BackendRawDog);
                EXPECT_TRUE(Info.Flags.Index32BatchCompiled);
                EXPECT_FALSE(Info.Flags.Index32x4Vector);
                EXPECT_FALSE(Info.Flags.Index32x8Vector);
                EXPECT_FALSE(Info.Flags.Index32x16Vector);
                if (ReqWidth > 1u) {
                    EXPECT_EQ(Info.JitMaxIsa, PerfectHashJitMaxIsaAuto);
                    EXPECT_EQ(Info.TargetFeatures[0], '\0');
                }
                Actual.fill(UINT32_MAX);
                ASSERT_EQ(PhOnlineJitIndex32Batch(Table, Keys.data(),
                                                  Keys.size(), Actual.data()),
                          S_OK);
                EXPECT_EQ(Actual, Expected);
            }
        }
    }
}

#endif

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    RawDogVaRingTest.cpp

Abstract:

    Verify that CompactPilot RawDog JIT, CHM01 programmatic RawDog JIT, and
    CHM01 sentinel-patched template blobs share the co-prime 17-page rotating
    executable virtual-address hint ring across rapid create/lookup/destroy
    cycles, wrap cleanly without memory leaks, and honor low RLIMIT_AS
    compact-64-slot and unhinted fallbacks.

--*/

#define RAWDOG_SKIP_INLINE_CPU_TESTS
#include <gtest/gtest.h>

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PerfectHash.h>
#include <PerfectHash/PerfectHashOnlineJitPrivate.h>
#include <PerfectHash/PilotMphf.h>
#include "RawDogCpuFeaturesTest.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_set>
#include <vector>

namespace {

#if defined(__SANITIZE_ADDRESS__)
constexpr bool kAddressSanitizerActive = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
constexpr bool kAddressSanitizerActive = true;
#else
constexpr bool kAddressSanitizerActive = false;
#endif
#else
constexpr bool kAddressSanitizerActive = false;
#endif

uintptr_t QueryOsPageSize()
{
#if defined(_WIN32)
    SYSTEM_INFO sys_info = {};
    GetSystemInfo(&sys_info);
    return (sys_info.dwPageSize >= 4096u)
        ? static_cast<uintptr_t>(sys_info.dwPageSize)
        : static_cast<uintptr_t>(4096u);
#else
    const long sys_page = sysconf(_SC_PAGESIZE);
    return (sys_page > 0)
        ? static_cast<uintptr_t>(sys_page)
        : static_cast<uintptr_t>(4096u);
#endif
}

#if !defined(_WIN32)
bool ProcessAllowsVaHintRing(uintptr_t expected_stride)
{
    struct rlimit as_rlim = {};
    if (getrlimit(RLIMIT_AS, &as_rlim) != 0) {
        return true;
    }
    if (as_rlim.rlim_cur == RLIM_INFINITY) {
        return true;
    }
    const uint64_t min_compact_as =
        static_cast<uint64_t>(65u * expected_stride) + (96ULL << 20);
    return static_cast<uint64_t>(as_rlim.rlim_cur) >= min_compact_as;
}

bool HasRingCycle(const std::vector<uintptr_t> &stream, size_t slots,
                  uintptr_t expected_stride)
{
    // Require a complete revolution and reuse of both starting slots.
    if (stream.size() != slots + 2 || stream[slots] != stream[0] ||
        stream[slots + 1] != stream[1]) {
        return false;
    }

    size_t wraps = 0;
    for (size_t i = 1; i <= slots; ++i) {
        const auto prev = stream[i - 1];
        const auto cur = stream[i];
        if (prev > cur && prev - cur == expected_stride) {
            continue;
        }
        if (cur > prev && cur - prev == (slots - 1) * expected_stride) {
            ++wraps;
        } else {
            return false;
        }
    }
    return wraps == 1;
}

uint64_t QueryCurrentLinuxVmSizeBytes()
{
#if defined(__linux__)
    FILE *fp = std::fopen("/proc/self/status", "r");
    if (!fp) {
        return 0;
    }
    char line[256];
    uint64_t vm_kib = 0;
    while (std::fgets(line, sizeof(line), fp) != nullptr) {
        unsigned long long parsed = 0;
        if (std::sscanf(line, "VmSize: %llu kB", &parsed) == 1) {
            vm_kib = static_cast<uint64_t>(parsed);
            break;
        }
    }
    std::fclose(fp);
    return vm_kib * 1024ULL;
#else
    return 0;
#endif
}
#endif

std::vector<uint32_t> MakeTestKeys32(size_t count)
{
    std::vector<uint32_t> keys(count);
    for (size_t i = 0; i < count; ++i) {
        keys[i] = static_cast<uint32_t>((i + 1u) * 0x9E3779B9u);
    }
    return keys;
}

std::vector<uint64_t> MakeTestKeys64(size_t count)
{
    std::vector<uint64_t> keys(count);
    for (size_t i = 0; i < count; ++i) {
        keys[i] = static_cast<uint64_t>(i + 1u) * 0x9E3779B97F4A7C15ULL;
    }
    return keys;
}

void VerifyBijection32(const std::vector<uint32_t> &slots, size_t count)
{
    ASSERT_EQ(slots.size(), count);
    std::vector<uint8_t> seen(count, 0u);
    for (uint32_t slot : slots) {
        ASSERT_LT(slot, count);
        ASSERT_EQ(seen[slot], 0u);
        seen[slot] = 1u;
    }
}

#if !defined(_WIN32) && defined(__linux__)
#if defined(PH_TEST_PILOT_MMAP)
// Observe the actual request. An unhinted mapping can land at any address.
struct Mapping {
    bool hinted;
    void *base;
    size_t size;
};
thread_local Mapping last_mapping;
} // namespace

extern "C" void *__real_mmap(void *, size_t, int, int, int, off_t);
extern "C" void *__wrap_mmap(void *hint, size_t size, int prot, int flags,
                              int fd, off_t offset)
{
    void *base = __real_mmap(hint, size, prot, flags, fd, offset);
    if ((flags & MAP_ANONYMOUS) && prot == (PROT_READ | PROT_WRITE)) {
        last_mapping = {last_mapping.hinted || hint != nullptr, base, size};
    }
    return base;
}

// Linux RawDog targets are 64-bit. Large-file builds may call mmap64.
extern "C" decltype(__wrap_mmap) __wrap_mmap64
    __attribute__((alias("__wrap_mmap")));

namespace {
#endif

TEST(RawDogVaRingTest, PosixRlimitAsCompact64AndUnhintedFallbacks)
{
    if (kAddressSanitizerActive) {
        GTEST_SKIP() << "RLIMIT_AS capping is incompatible with ASan shadow VA";
    }

    const uintptr_t page_size = QueryOsPageSize();
    const uintptr_t expected_stride = 17u * page_size;

    struct rlimit orig_rlim = {};
    ASSERT_EQ(getrlimit(RLIMIT_AS, &orig_rlim), 0);

    PH_ONLINE_JIT_CONTEXT *pre_ctx = nullptr;
    ASSERT_EQ(PhOnlineJitOpen(&pre_ctx), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        pre_owner(pre_ctx, &PhOnlineJitClose);
    ASSERT_EQ(PhOnlineJitSetMaxConcurrency(pre_ctx, 1u), S_OK);
    ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(pre_ctx, 0x17171717ULL, 1u),
              S_OK);

    const auto pre_keys = MakeTestKeys32(33);
    PH_ONLINE_JIT_TABLE *pre_pilot = nullptr;
    PH_ONLINE_JIT_CREATE_FLAGS pilot_flags{};
    pilot_flags.CompactPilot = 1;
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                  pre_ctx, PhOnlineJitHashMultiplyShiftR, pre_keys.data(),
                  pre_keys.size(), &pilot_flags,
                  &pre_pilot),
              S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        pre_pilot_owner(pre_pilot, &PhOnlineJitReleaseTable);

    const uint64_t base_vm = QueryCurrentLinuxVmSizeBytes();
    ASSERT_GT(base_vm, 0u);

    const uint64_t full_probe_bytes =
        static_cast<uint64_t>(2049u * expected_stride) + (64ULL << 20);
    const uint64_t compact_probe_bytes =
        static_cast<uint64_t>(65u * expected_stride) + (4ULL << 20);

    const uint64_t compact_cap = base_vm + compact_probe_bytes + (24ULL << 20);
    const uint64_t tight_cap =
        base_vm + std::max<uint64_t>(4ULL * page_size, 2ULL << 20);
    ASSERT_LT(compact_cap, base_vm + full_probe_bytes);
    ASSERT_LT(tight_cap, base_vm + compact_probe_bytes);

    auto compile_and_check = [&](PH_ONLINE_JIT_TABLE *table) {
        std::vector<uint32_t> expected(pre_keys.size(), UINT32_MAX);
        std::vector<uint32_t> slots(pre_keys.size(), UINT32_MAX);
        ASSERT_EQ(PhOnlineJitIndex32Batch(table, pre_keys.data(),
                                          pre_keys.size(), expected.data()),
                  S_OK);
        ASSERT_NO_FATAL_FAILURE(VerifyBijection32(expected, pre_keys.size()));

#if defined(PH_TEST_PILOT_MMAP)
        last_mapping = {};
#endif
        errno = 0;
        const auto result = PhOnlineJitCompileTableEx(
            pre_ctx, table, PhOnlineJitBackendRawDogJit, 16u,
            PhOnlineJitMaxIsaAuto, nullptr, nullptr, nullptr);
        const int saved_errno = errno;
        ASSERT_EQ(result, S_OK);
        ASSERT_EQ(saved_errno, 0);
        ASSERT_NE(table->PilotBatch, nullptr);
        const auto addr = reinterpret_cast<uintptr_t>(table->PilotBatch);
        ASSERT_EQ(addr & (page_size - 1u), 0u);
#if defined(PH_TEST_PILOT_MMAP)
        if (table == pre_pilot) {
            // A sanitizer prefix can put the entry one page past the base.
            const auto base = reinterpret_cast<uintptr_t>(last_mapping.base);
            ASSERT_FALSE(last_mapping.hinted);
            ASSERT_GE(addr, base);
            ASSERT_LT(addr - base, last_mapping.size);
        }
#endif
        ASSERT_EQ(PhOnlineJitIndex32Batch(table, pre_keys.data(),
                                          pre_keys.size(), slots.data()),
                  S_OK);
        ASSERT_EQ(slots, expected);
    };

    auto run_capped = [&](bool compact, rlim_t cap) {
        struct rlimit limit = orig_rlim;
        limit.rlim_cur = cap;
        ASSERT_EQ(setrlimit(RLIMIT_AS, &limit), 0);
        if (!compact) {
            ASSERT_NO_FATAL_FAILURE(compile_and_check(pre_pilot));
            return;
        }

        // A collision can restart the compact ring at a different anchor.
        constexpr size_t slots = 64;
        std::vector<uintptr_t> stream;
        stream.reserve(slots + 2);
        for (unsigned attempt = 0; attempt < 3; ++attempt) {
            stream.clear();
            while (stream.size() < slots + 2) {
                PH_ONLINE_JIT_TABLE *raw = nullptr;
                ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                              pre_ctx, PhOnlineJitHashMultiplyShiftR,
                              pre_keys.data(), pre_keys.size(),
                              &pilot_flags, &raw),
                          S_OK);
                std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                decltype(&PhOnlineJitReleaseTable)>
                    table(raw, &PhOnlineJitReleaseTable);
                ASSERT_NO_FATAL_FAILURE(compile_and_check(table.get()));
                stream.push_back(reinterpret_cast<uintptr_t>(table->PilotBatch));
            }
            if (HasRingCycle(stream, slots, expected_stride)) {
                return;
            }
        }
        FAIL() << "No complete 64-slot cycle with reuse in three attempts";
    };

    // Re-exec this test for each limit. A plain fork inherits the parent's
    // cached ring when the suite runs in shuffled order or repeats.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    for (bool compact : {false, true}) {
        const auto cap = compact ? compact_cap : tight_cap;
        if (orig_rlim.rlim_max != RLIM_INFINITY && cap > orig_rlim.rlim_max) {
            GTEST_SKIP() << "Hard RLIMIT_AS is below the test cap " << cap;
        }
        // Distinguish a completed check from an early skip in the child.
        constexpr int checked = 42;
        ASSERT_EXIT({
            run_capped(compact, static_cast<rlim_t>(cap));
            if (HasFailure()) {
                // Death tests suppress the usual assertion output.
                const auto *test = ::testing::UnitTest::GetInstance()
                                       ->current_test_info()->result();
                for (int i = 0; i < test->total_part_count(); ++i) {
                    const auto &part = test->GetTestPartResult(i);
                    if (part.failed()) {
                        std::fprintf(stderr, "Line %d: %s\n",
                                     part.line_number(), part.summary());
                    }
                }
                _exit(1);
            }
            _exit(checked);
        }, ::testing::ExitedWithCode(checked), "")
            << (compact ? "Compact" : "Unhinted") << " limit " << cap;
    }
}
#endif

TEST(RawDogVaRingTest, RapidCompactPilotCreateLookupDestroyRotatesAndWraps)
{
    const uintptr_t page_size = QueryOsPageSize();
    ASSERT_GT(page_size, 0u);
    ASSERT_EQ(page_size & (page_size - 1u), 0u);

    PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
    ASSERT_EQ(PhOnlineJitOpen(&raw_ctx), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        ctx(raw_ctx, &PhOnlineJitClose);
    ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(ctx.get(), 0xC0FFEE17ULL, 1u),
              S_OK);

    const auto keys32 = MakeTestKeys32(65);
    const auto keys64 = MakeTestKeys64(65);

    std::vector<uintptr_t> addrs;
    addrs.reserve(64);

    PH_ONLINE_JIT_CREATE_FLAGS pilot_flags{};
    pilot_flags.CompactPilot = 1;
    for (uint32_t iter = 0; iter < 64u; ++iter) {
        const bool wide = ((iter & 1u) != 0u);
        PH_ONLINE_JIT_TABLE *raw_table = nullptr;
        if (!wide) {
            ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                          ctx.get(), PhOnlineJitHashMultiplyShiftR,
                          keys32.data(), keys32.size(),
                          &pilot_flags, &raw_table),
                      S_OK);
        } else {
            ASSERT_EQ(PhOnlineJitCreateTable64Ex(
                          ctx.get(), PhOnlineJitHashMultiplyShiftR,
                          keys64.data(), keys64.size(),
                          &pilot_flags, &raw_table),
                      S_OK);
        }
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
            table(raw_table, &PhOnlineJitReleaseTable);

        // Exercise automatic ISA selection (PhOnlineJitMaxIsaAuto) across both
        // standard and deep-prefetch D32 batch emission where supported.
        PH_ONLINE_JIT_BACKEND backend = PhOnlineJitBackendAuto;
        uint32_t eff_width = 0;
        PH_ONLINE_JIT_COMPILE_FLAGS compile_flags{};
        compile_flags.DeepPrefetchBatch = (iter & 2u) != 0u;
        int32_t hr = PhOnlineJitCompileTableEx(
            ctx.get(), table.get(), PhOnlineJitBackendRawDogJit, 16u,
            PhOnlineJitMaxIsaAuto, &compile_flags, &backend, &eff_width);
        if (compile_flags.DeepPrefetchBatch && hr == PH_E_NOT_IMPLEMENTED) {
            hr = PhOnlineJitCompileTableEx(
                ctx.get(), table.get(), PhOnlineJitBackendRawDogJit, 16u,
                PhOnlineJitMaxIsaAuto, nullptr, &backend, &eff_width);
        }
        ASSERT_EQ(hr, S_OK);
        ASSERT_EQ(backend, PhOnlineJitBackendRawDogJit);
        ASSERT_NE(table->PilotBatch, nullptr);
        ASSERT_GT(table->PilotCodeSize, 0u);

        const auto code_addr = reinterpret_cast<uintptr_t>(table->PilotBatch);
        EXPECT_EQ(code_addr & (page_size - 1u), 0u);
        addrs.push_back(code_addr);

        std::vector<uint32_t> slots(keys32.size(), UINT32_MAX);
        if (!wide) {
            ASSERT_EQ(PhOnlineJitIndex32Batch(table.get(), keys32.data(),
                                              keys32.size(), slots.data()),
                      S_OK);
            uint32_t scalar_slot = UINT32_MAX;
            ASSERT_EQ(PhOnlineJitIndex32(table.get(), keys32[7], &scalar_slot),
                      S_OK);
            EXPECT_EQ(scalar_slot, slots[7]);
        } else {
            ASSERT_EQ(PhOnlineJitIndex64Batch(table.get(), keys64.data(),
                                              keys64.size(), slots.data()),
                      S_OK);
            uint32_t scalar_slot = UINT32_MAX;
            ASSERT_EQ(PhOnlineJitIndex64(table.get(), keys64[7], &scalar_slot),
                      S_OK);
            EXPECT_EQ(scalar_slot, slots[7]);
        }
        VerifyBijection32(slots, slots.size());
    }

#if !defined(_WIN32)
    const uintptr_t expected_stride = 17u * page_size;
    if (ProcessAllowsVaHintRing(expected_stride)) {
        std::unordered_set<uintptr_t> unique_pages;
        std::unordered_set<uintptr_t> page_colors;
        size_t stride_steps = 0;
        for (size_t i = 0; i < addrs.size(); ++i) {
            unique_pages.insert(addrs[i]);
            page_colors.insert((addrs[i] / page_size) & 0xFu);
            if (i > 0 && addrs[i - 1] > addrs[i] &&
                (addrs[i - 1] - addrs[i]) == expected_stride) {
                ++stride_steps;
            }
        }
        // Prior to VA-ring unification, POSIX CompactPilot mmap(NULL) recycled
        // a single freed VMA address across every create/destroy iteration
        // (unique_pages == 1, stride_steps == 0).
        EXPECT_GE(unique_pages.size(), 32u);
        EXPECT_GE(stride_steps, 24u);
        if (stride_steps >= 16u) {
            EXPECT_EQ(page_colors.size(), 16u);
        }

        // Recompile a live table and check that released slots are reused.
        PH_ONLINE_JIT_TABLE *wrap_raw = nullptr;
        ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                      ctx.get(), PhOnlineJitHashMultiplyShiftR, keys32.data(),
                      keys32.size(), &pilot_flags,
                      &wrap_raw),
                  S_OK);
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
            wrap_table(wrap_raw, &PhOnlineJitReleaseTable);

        std::vector<uint32_t> ref_slots(keys32.size(), UINT32_MAX);
        ASSERT_EQ(PhOnlineJitIndex32Batch(wrap_table.get(), keys32.data(),
                                          keys32.size(), ref_slots.data()),
                  S_OK);
        VerifyBijection32(ref_slots, keys32.size());

        constexpr size_t compact_slots = 64;
        constexpr size_t full_slots = 2048;
        std::vector<uintptr_t> stream;
        stream.reserve(full_slots + 2);
        // mmap hints are advisory. A collision can restart the ring at a new
        // anchor, so allow up to three independent attempts to observe a cycle.
        std::vector<uint32_t> cur_slots(keys32.size());
        for (unsigned attempt = 0; attempt < 3; ++attempt) {
            stream.clear();
            while (stream.size() < full_slots + 2) {
                ASSERT_EQ(PhOnlineJitCompileTableEx(
                              ctx.get(), wrap_table.get(),
                              PhOnlineJitBackendRawDogJit, 16u,
                              PhOnlineJitMaxIsaAuto, nullptr, nullptr, nullptr),
                          S_OK);
                const auto addr =
                    reinterpret_cast<uintptr_t>(wrap_table->PilotBatch);
                ASSERT_NE(addr, 0u);
                ASSERT_EQ(addr & (page_size - 1u), 0u);
                stream.push_back(addr);

                std::fill(cur_slots.begin(), cur_slots.end(), UINT32_MAX);
                ASSERT_EQ(PhOnlineJitIndex32Batch(
                              wrap_table.get(), keys32.data(), keys32.size(),
                              cur_slots.data()),
                          S_OK);
                ASSERT_EQ(cur_slots, ref_slots);
                if (HasRingCycle(stream, compact_slots, expected_stride) ||
                    HasRingCycle(stream, full_slots, expected_stride)) {
                    return;
                }
            }
        }
        FAIL() << "No complete 64- or 2048-slot cycle with address reuse "
                  "in three attempts";
    }
#endif
}

TEST(RawDogVaRingTest, RapidChm01EmitterSentinelBlobAndCompactPilotShareRing)
{
    const uintptr_t page_size = QueryOsPageSize();
    ASSERT_GT(page_size, 0u);

    PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
    ASSERT_EQ(PhOnlineJitOpen(&raw_ctx), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        ctx(raw_ctx, &PhOnlineJitClose);
    ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(ctx.get(), 0xBADC0DE5ULL, 7u),
              S_OK);

    const auto keys = MakeTestKeys32(48);

    std::vector<uintptr_t> chm_blob_or_vec_addrs;
    std::vector<uintptr_t> interleaved_stream;
    std::vector<size_t> pilot_positions;
    chm_blob_or_vec_addrs.reserve(24);
    interleaved_stream.reserve(128);

    // A rejected width can consume a scalar slot. Reuse the width selected
    // by the first compile so no fallback splits a Pilot -> CHM transition.
    uint32_t chm_width = 8u;
    for (uint32_t iter = 0; iter < 24u; ++iter) {
        // 1. Classic non-bipartite CHM01 Mulshrolate4RX exercises
        //    CreateRawDogCode sentinel-patched template blobs where built (and
        //    programmatic RawDog vector emission otherwise), plus programmatic
        //    scalar and batch emission.
        {
            PH_ONLINE_JIT_TABLE *raw_chm = nullptr;
            ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                          ctx.get(), PhOnlineJitHashMulshrolate4RX, keys.data(),
                          keys.size(), nullptr, &raw_chm),
                      S_OK);
            std::unique_ptr<PH_ONLINE_JIT_TABLE,
                            decltype(&PhOnlineJitReleaseTable)>
                chm(raw_chm, &PhOnlineJitReleaseTable);

            PH_ONLINE_JIT_BACKEND backend = PhOnlineJitBackendAuto;
            uint32_t eff_width = 0;
            ASSERT_EQ(PhOnlineJitCompileTableEx(
                          ctx.get(), chm.get(), PhOnlineJitBackendRawDogJit,
                          chm_width, PhOnlineJitMaxIsaAuto, nullptr, &backend,
                          &eff_width),
                      S_OK);
            ASSERT_EQ(backend, PhOnlineJitBackendRawDogJit);
            if (iter == 0) {
                chm_width = eff_width;
                ASSERT_TRUE(chm_width == 8u || chm_width == 4u ||
                            chm_width == 1u);
            }
            ASSERT_EQ(eff_width, chm_width);

            RAWDOG_TEST_KERNEL_INFO kinfo = {};
            ASSERT_NE(InspectRawDogCompiledKernels(chm.get(), eff_width, &kinfo),
                      0);
            ASSERT_NE(kinfo.Index32Function, nullptr);
            ASSERT_NE(kinfo.Index32BatchFunction, nullptr);

            const auto scalar_addr =
                reinterpret_cast<uintptr_t>(kinfo.Index32Function);
            const auto batch_addr =
                reinterpret_cast<uintptr_t>(kinfo.Index32BatchFunction);
            EXPECT_EQ(scalar_addr & (page_size - 1u), 0u);
            EXPECT_EQ(batch_addr & (page_size - 1u), 0u);
            interleaved_stream.push_back(scalar_addr);

            const auto vec = chm_width == 8u ? kinfo.Index32x8Function
                                             : kinfo.Index32x4Function;
            const auto ptr = chm_width == 8u ? kinfo.Index32x8PtrFunction
                                             : kinfo.Index32x4PtrFunction;
            if (vec || ptr) {
                const auto addr = reinterpret_cast<uintptr_t>(vec ? vec : ptr);
                EXPECT_EQ(addr & (page_size - 1u), 0u);
                chm_blob_or_vec_addrs.push_back(addr);
                interleaved_stream.push_back(addr);
                if (vec && ptr) {
                    const auto ptr_addr = reinterpret_cast<uintptr_t>(ptr);
                    EXPECT_EQ(ptr_addr & (page_size - 1u), 0u);
                    interleaved_stream.push_back(ptr_addr);
                }
            }
            interleaved_stream.push_back(batch_addr);

            std::vector<uint32_t> slots(keys.size(), UINT32_MAX);
            ASSERT_EQ(PhOnlineJitIndex32Batch(chm.get(), keys.data(),
                                              keys.size(), slots.data()),
                      S_OK);
            VerifyBijection32(slots, keys.size());

            if (chm_width > 1u) {
                std::array<uint32_t, 8> out = {};
                const auto index = chm_width == 8u ? PhOnlineJitIndex32x8
                                                   : PhOnlineJitIndex32x4;
                ASSERT_EQ(index(chm.get(), keys.data(), out.data()), S_OK);
                for (size_t lane = 0; lane < chm_width; ++lane) {
                    EXPECT_EQ(out[lane], slots[lane]);
                }
            }
        }

        // 2. Interleaved CompactPilot compile immediately after CHM01 release
        //    must advance the next slot of the same shared 17-page VA ring.
        {
            PH_ONLINE_JIT_TABLE *raw_pilot = nullptr;
            PH_ONLINE_JIT_CREATE_FLAGS pilot_flags{};
            pilot_flags.CompactPilot = 1;
            ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                          ctx.get(), PhOnlineJitHashMultiplyShiftR, keys.data(),
                          keys.size(), &pilot_flags,
                          &raw_pilot),
                      S_OK);
            std::unique_ptr<PH_ONLINE_JIT_TABLE,
                            decltype(&PhOnlineJitReleaseTable)>
                pilot(raw_pilot, &PhOnlineJitReleaseTable);

            ASSERT_EQ(PhOnlineJitCompileTableEx(
                          ctx.get(), pilot.get(), PhOnlineJitBackendRawDogJit,
                          16u, PhOnlineJitMaxIsaAuto, nullptr, nullptr, nullptr),
                      S_OK);
            ASSERT_NE(pilot->PilotBatch, nullptr);
            const auto pilot_addr =
                reinterpret_cast<uintptr_t>(pilot->PilotBatch);
            EXPECT_EQ(pilot_addr & (page_size - 1u), 0u);
            pilot_positions.push_back(interleaved_stream.size());
            interleaved_stream.push_back(pilot_addr);

            std::vector<uint32_t> slots(keys.size(), UINT32_MAX);
            ASSERT_EQ(PhOnlineJitIndex32Batch(pilot.get(), keys.data(),
                                              keys.size(), slots.data()),
                      S_OK);
            VerifyBijection32(slots, keys.size());
        }
    }

#if !defined(_WIN32)
    const uintptr_t expected_stride = 17u * page_size;
    if (ProcessAllowsVaHintRing(expected_stride)) {
        if (chm_blob_or_vec_addrs.size() >= 16u) {
            std::unordered_set<uintptr_t> unique_vec_pages(
                chm_blob_or_vec_addrs.begin(), chm_blob_or_vec_addrs.end());
            // Sentinel-patched blobs previously called VirtualAlloc(NULL, ...)
            // directly and recycled the same freed VMA across table rebuilds.
            EXPECT_GE(unique_vec_pages.size(), 12u);
        }

        // Intra-CHM steps alone can satisfy the aggregate threshold. Look
        // for clean CHM batch -> Pilot -> next CHM scalar transitions too.
        auto ring_step = [expected_stride](uintptr_t from, uintptr_t to) {
            return (from > to && from - to == expected_stride) ||
                   (to > from && (to - from == 63u * expected_stride ||
                                  to - from == 2047u * expected_stride));
        };
        size_t crossings = 0;
        for (size_t i : pilot_positions) {
            if (i + 1 < interleaved_stream.size() &&
                ring_step(interleaved_stream[i - 1], interleaved_stream[i]) &&
                ring_step(interleaved_stream[i], interleaved_stream[i + 1])) {
                ++crossings;
            }
        }
        EXPECT_GE(crossings, pilot_positions.size() / 2u);

        size_t shared_ring_steps = 0;
        for (size_t i = 1; i < interleaved_stream.size(); ++i) {
            if (interleaved_stream[i - 1] > interleaved_stream[i] &&
                (interleaved_stream[i - 1] - interleaved_stream[i]) ==
                    expected_stride) {
                ++shared_ring_steps;
            }
        }
        EXPECT_GE(shared_ring_steps, interleaved_stream.size() / 2u);
    }
#endif
}

} // namespace

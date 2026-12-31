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
#include <sys/wait.h>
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
// Run FIRST before any RawDog compilation in the parent process initializes
// RawDogExecHintState, so fork() inherits RawDogExecHintState == 0 while the
// single-threaded online context is already initialized (independent of host
// logical CPU count or default pthread stack reservation).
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
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                  pre_ctx, PhOnlineJitHashMultiplyShiftR, pre_keys.data(),
                  pre_keys.size(), PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT,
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

    // 1. Child process capped between compact_probe_bytes and full_probe_bytes
    //    must clamp cleanly to the 64-slot ring, preserve errno, step by
    //    17 * page_size, and wrap cleanly across >64 CompactPilot rebuilds.
    const uint64_t compact_cap = base_vm + compact_probe_bytes + (24ULL << 20);
    ASSERT_LT(compact_cap, base_vm + full_probe_bytes);
    if (orig_rlim.rlim_max == RLIM_INFINITY ||
        compact_cap <= static_cast<uint64_t>(orig_rlim.rlim_max)) {
        const pid_t pid = fork();
        ASSERT_GE(pid, 0);
        if (pid == 0) {
            struct rlimit child_rlim = orig_rlim;
            child_rlim.rlim_cur = static_cast<rlim_t>(compact_cap);
            if (setrlimit(RLIMIT_AS, &child_rlim) != 0) {
                _exit(77);
            }

            std::vector<uint32_t> slots(pre_keys.size());
            std::vector<uintptr_t> pilot_addrs;
            pilot_addrs.reserve(72);

            for (uint32_t iter = 0; iter < 72u; ++iter) {
                PH_ONLINE_JIT_TABLE *table = nullptr;
                if (PhOnlineJitCreateTable32Ex(
                        pre_ctx, PhOnlineJitHashMultiplyShiftR,
                        pre_keys.data(), pre_keys.size(),
                        PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT,
                        &table) != S_OK) {
                    _exit(3);
                }
                errno = 0;
                PH_ONLINE_JIT_BACKEND backend = PhOnlineJitBackendAuto;
                uint32_t width = 0;
                if (PhOnlineJitCompileTableEx(
                        pre_ctx, table, PhOnlineJitBackendRawDogJit, 16u,
                        PhOnlineJitMaxIsaAuto, 0u, &backend, &width) != S_OK) {
                    _exit(4);
                }
                if (errno != 0 || !table->PilotBatch) {
                    _exit(5);
                }
                if (PhOnlineJitIndex32Batch(table, pre_keys.data(),
                                            pre_keys.size(),
                                            slots.data()) != S_OK) {
                    _exit(6);
                }
                pilot_addrs.push_back(
                    reinterpret_cast<uintptr_t>(table->PilotBatch));
                PhOnlineJitReleaseTable(table);
            }

            size_t down_steps = 0;
            size_t wrap64_steps = 0;
            std::unordered_set<uintptr_t> unique_addrs;
            for (size_t i = 0; i < pilot_addrs.size(); ++i) {
                if ((pilot_addrs[i] & (page_size - 1u)) != 0u) {
                    _exit(7);
                }
                unique_addrs.insert(pilot_addrs[i]);
                if (i > 0) {
                    if (pilot_addrs[i - 1] > pilot_addrs[i] &&
                        (pilot_addrs[i - 1] - pilot_addrs[i]) ==
                            expected_stride) {
                        ++down_steps;
                    } else if (pilot_addrs[i] > pilot_addrs[i - 1] &&
                               (pilot_addrs[i] - pilot_addrs[i - 1]) ==
                                   63u * expected_stride) {
                        ++wrap64_steps;
                    }
                }
            }
            // Under the 64-slot ring across 72 builds, we expect <= 64 unique
            // slots, >= 48 downward stride-17 steps, and at least 1 64-slot
            // wraparound reuse.
            if (unique_addrs.size() < 32u || down_steps < 48u ||
                wrap64_steps < 1u) {
                _exit(8);
            }
            _exit(0);
        }

        int status = 0;
        ASSERT_EQ(waitpid(pid, &status, 0), pid);
        ASSERT_TRUE(WIFEXITED(status));
        EXPECT_EQ(WEXITSTATUS(status), 0);
    }

    // 2. Child process capped below compact_probe_bytes must fall back cleanly
    //    to unhinted allocations without failing compilation or polluting errno.
    const uint64_t tight_headroom =
        std::max<uint64_t>(4ULL * page_size, 2ULL << 20);
    const uint64_t tight_cap = base_vm + tight_headroom;
    ASSERT_LT(tight_headroom, compact_probe_bytes);
    if (orig_rlim.rlim_max == RLIM_INFINITY ||
        tight_cap <= static_cast<uint64_t>(orig_rlim.rlim_max)) {
        const pid_t pid = fork();
        ASSERT_GE(pid, 0);
        if (pid == 0) {
            struct rlimit child_rlim = orig_rlim;
            child_rlim.rlim_cur = static_cast<rlim_t>(tight_cap);
            if (setrlimit(RLIMIT_AS, &child_rlim) != 0) {
                _exit(77);
            }
            errno = 0;
            PH_ONLINE_JIT_BACKEND backend = PhOnlineJitBackendAuto;
            uint32_t width = 0;
            if (PhOnlineJitCompileTableEx(
                    pre_ctx, pre_pilot, PhOnlineJitBackendRawDogJit, 16u,
                    PhOnlineJitMaxIsaAuto, 0u, &backend, &width) != S_OK) {
                _exit(10);
            }
            if (errno != 0 || !pre_pilot->PilotBatch) {
                _exit(11);
            }
            std::vector<uint32_t> slots(pre_keys.size(), UINT32_MAX);
            if (PhOnlineJitIndex32Batch(
                    pre_pilot, pre_keys.data(), pre_keys.size(),
                    slots.data()) != S_OK) {
                _exit(12);
            }
            _exit(0);
        }

        int status = 0;
        ASSERT_EQ(waitpid(pid, &status, 0), pid);
        ASSERT_TRUE(WIFEXITED(status));
        EXPECT_EQ(WEXITSTATUS(status), 0);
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

    for (uint32_t iter = 0; iter < 64u; ++iter) {
        const bool wide = ((iter & 1u) != 0u);
        PH_ONLINE_JIT_TABLE *raw_table = nullptr;
        if (!wide) {
            ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                          ctx.get(), PhOnlineJitHashMultiplyShiftR,
                          keys32.data(), keys32.size(),
                          PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT, &raw_table),
                      S_OK);
        } else {
            ASSERT_EQ(PhOnlineJitCreateTable64Ex(
                          ctx.get(), PhOnlineJitHashMultiplyShiftR,
                          keys64.data(), keys64.size(),
                          PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT, &raw_table),
                      S_OK);
        }
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
            table(raw_table, &PhOnlineJitReleaseTable);

        // Exercise automatic ISA selection (PhOnlineJitMaxIsaAuto) across both
        // standard and deep-prefetch D32 batch emission where supported.
        PH_ONLINE_JIT_BACKEND backend = PhOnlineJitBackendAuto;
        uint32_t eff_width = 0;
        uint32_t compile_flags =
            ((iter & 2u) != 0u)
                ? PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH
                : 0u;
        int32_t hr = PhOnlineJitCompileTableEx(
            ctx.get(), table.get(), PhOnlineJitBackendRawDogJit, 16u,
            PhOnlineJitMaxIsaAuto, compile_flags, &backend, &eff_width);
        if (compile_flags != 0u && hr == PH_E_NOT_IMPLEMENTED) {
            hr = PhOnlineJitCompileTableEx(
                ctx.get(), table.get(), PhOnlineJitBackendRawDogJit, 16u,
                PhOnlineJitMaxIsaAuto, 0u, &backend, &eff_width);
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
                      keys32.size(), PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT,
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
        auto has_cycle = [&](size_t slots) {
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
        };

        // mmap hints are advisory. A collision can restart the ring at a new
        // anchor, so allow up to three independent attempts to observe a cycle.
        std::vector<uint32_t> cur_slots(keys32.size());
        for (unsigned attempt = 0; attempt < 3; ++attempt) {
            stream.clear();
            while (stream.size() < full_slots + 2) {
                ASSERT_EQ(PhOnlineJitCompileTableEx(
                              ctx.get(), wrap_table.get(),
                              PhOnlineJitBackendRawDogJit, 16u,
                              PhOnlineJitMaxIsaAuto, 0u, nullptr, nullptr),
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
                if (has_cycle(compact_slots) || has_cycle(full_slots)) {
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
    chm_blob_or_vec_addrs.reserve(24);
    interleaved_stream.reserve(128);

    for (uint32_t iter = 0; iter < 24u; ++iter) {
        // 1. Classic non-bipartite CHM01 Mulshrolate4RX at width 8 exercises
        //    CreateRawDogCode sentinel-patched template blobs where built (and
        //    programmatic RawDog vector emission otherwise), plus programmatic
        //    scalar and batch emission.
        {
            PH_ONLINE_JIT_TABLE *raw_chm = nullptr;
            ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                          ctx.get(), PhOnlineJitHashMulshrolate4RX, keys.data(),
                          keys.size(), 0u, &raw_chm),
                      S_OK);
            std::unique_ptr<PH_ONLINE_JIT_TABLE,
                            decltype(&PhOnlineJitReleaseTable)>
                chm(raw_chm, &PhOnlineJitReleaseTable);

            PH_ONLINE_JIT_BACKEND backend = PhOnlineJitBackendAuto;
            uint32_t eff_width = 0;
            ASSERT_EQ(PhOnlineJitCompileTableEx(
                          ctx.get(), chm.get(), PhOnlineJitBackendRawDogJit, 8u,
                          PhOnlineJitMaxIsaAuto, 0u, &backend, &eff_width),
                      S_OK);
            ASSERT_EQ(backend, PhOnlineJitBackendRawDogJit);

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

            const void *vec8_fn = kinfo.Index32x8Function
                ? kinfo.Index32x8Function
                : kinfo.Index32x8PtrFunction;
            if (vec8_fn != nullptr) {
                const auto vec8_addr = reinterpret_cast<uintptr_t>(vec8_fn);
                EXPECT_EQ(vec8_addr & (page_size - 1u), 0u);
                chm_blob_or_vec_addrs.push_back(vec8_addr);
                interleaved_stream.push_back(vec8_addr);
                if (kinfo.Index32x8Function != nullptr &&
                    kinfo.Index32x8PtrFunction != nullptr) {
                    const auto ptr8_addr =
                        reinterpret_cast<uintptr_t>(kinfo.Index32x8PtrFunction);
                    EXPECT_EQ(ptr8_addr & (page_size - 1u), 0u);
                    interleaved_stream.push_back(ptr8_addr);
                }
            }
            interleaved_stream.push_back(batch_addr);

            std::vector<uint32_t> slots(keys.size(), UINT32_MAX);
            ASSERT_EQ(PhOnlineJitIndex32Batch(chm.get(), keys.data(),
                                              keys.size(), slots.data()),
                      S_OK);
            VerifyBijection32(slots, keys.size());

            std::array<uint32_t, 8> out8 = {};
            ASSERT_EQ(PhOnlineJitIndex32x8(chm.get(), keys.data(), out8.data()),
                      S_OK);
            for (size_t lane = 0; lane < 8u; ++lane) {
                EXPECT_EQ(out8[lane], slots[lane]);
            }
        }

        // 2. Interleaved CompactPilot compile immediately after CHM01 release
        //    must advance the next slot of the same shared 17-page VA ring.
        {
            PH_ONLINE_JIT_TABLE *raw_pilot = nullptr;
            ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                          ctx.get(), PhOnlineJitHashMultiplyShiftR, keys.data(),
                          keys.size(), PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT,
                          &raw_pilot),
                      S_OK);
            std::unique_ptr<PH_ONLINE_JIT_TABLE,
                            decltype(&PhOnlineJitReleaseTable)>
                pilot(raw_pilot, &PhOnlineJitReleaseTable);

            ASSERT_EQ(PhOnlineJitCompileTableEx(
                          ctx.get(), pilot.get(), PhOnlineJitBackendRawDogJit,
                          16u, PhOnlineJitMaxIsaAuto, 0u, nullptr, nullptr),
                      S_OK);
            ASSERT_NE(pilot->PilotBatch, nullptr);
            const auto pilot_addr =
                reinterpret_cast<uintptr_t>(pilot->PilotBatch);
            EXPECT_EQ(pilot_addr & (page_size - 1u), 0u);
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

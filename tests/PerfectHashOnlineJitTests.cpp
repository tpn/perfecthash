/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

#include "OnlineJitFlagWord.hpp"

#include <gtest/gtest.h>

#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PerfectHashOnlineRawdog.h>
#include <PerfectHash/PerfectHash.h>
#include <PerfectHash/PerfectHashOnlineJitPrivate.h>
#ifdef _MSC_VER
// Internal inline helpers include the solver's getenv-based worker policy.
#pragma warning(push)
#pragma warning(disable: 4514 4996)
#endif
#include <PerfectHash/PilotMphf.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#ifdef PH_LINUX
#include <sys/mman.h>
#include <sys/prctl.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__aarch64__) && defined(__linux__)
extern "C" BOOL PhTestPilotHasNeon();
extern "C" BOOL PhTestPilotHasSve2();
extern "C" void *PhTestExchangeChmBatch(PH_ONLINE_JIT_TABLE *, void *);
#endif
#if !defined(_WIN32)
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace {

// Reusable inputs for the layout and compiler matrices. Copy before
// varying a single setting so the other test cases remain independent.
struct OnlineJitCases {
  PH_ONLINE_JIT_CREATE_FLAGS Plain{}, Sort{}, Sorted{}, Preserve{}, Split{};
  PH_ONLINE_JIT_CREATE_FLAGS Fast{}, FastWide{}, SortedFast{}, FastSplit{};
  PH_ONLINE_JIT_CREATE_FLAGS Pilot{}, PilotAes{}, Large{}, Disable{};
  PH_ONLINE_JIT_COMPILE_FLAGS Default{}, Strict{}, Prefetch{}, Deep{};
  PH_ONLINE_JIT_CUDA_SOURCE_FLAGS External{}, Fragment{};

  OnlineJitCases() {
    // Activate the bitfields even when all options are off.
    Plain.SortKeys = 0;
    Default.StrictVectorWidth = 0;
    Sort.SortKeys = 1;
    Sorted.KeysAreSorted = 1;
    Preserve.PreserveKeyOrder = 1;
    Split.Bipartite = 1;
    Fast.FastRange = 1;
    FastWide = Fast;
    FastWide.NoAssigned16 = 1;
    SortedFast = Fast;
    SortedFast.KeysAreSorted = 1;
    FastSplit = Fast;
    FastSplit.Bipartite = 1;
    Pilot.CompactPilot = 1;
    PilotAes = Pilot;
    PilotAes.PilotAes = 1;
    Large.LargePages = 1;
    Disable.DisableLargePages = 1;
    Strict.StrictVectorWidth = 1;
    Prefetch.PrefetchBatch = 1;
    Deep.DeepPrefetchBatch = 1;
    External.OmitTableData = 1;
    Fragment = External;
    Fragment.OmitKernels = 1;
  }
};

const OnlineJitCases Modes;


#ifndef PERFECTHASH_TEST_BUILD_LIB_DIR
#define PERFECTHASH_TEST_BUILD_LIB_DIR ""
#endif

std::vector<uint32_t>
MakeGuardedIndexes(
    size_t Length,
    uint32_t Guard
    )
{
    std::vector<uint32_t> Indexes(Length, Guard);

    Indexes.push_back(Guard);
    return Indexes;
}

class ScopedEnvVar {
public:
  ScopedEnvVar(const char *name, const char *value) : name_(name) {
    const char *existing = std::getenv(name);
    if (existing) {
      had_old_ = true;
      old_ = existing;
    }
    Set(value);
  }

  ~ScopedEnvVar() {
    if (had_old_) {
      Set(old_.c_str());
    } else {
      Unset();
    }
  }

private:
  void Set(const char *value) {
#ifdef PH_WINDOWS
    _putenv_s(name_.c_str(), value ? value : "");
#else
    if (value) {
      setenv(name_.c_str(), value, 1);
    } else {
      unsetenv(name_.c_str());
    }
#endif
  }

  void Unset() {
#ifdef PH_WINDOWS
    _putenv_s(name_.c_str(), "");
#else
    unsetenv(name_.c_str());
#endif
  }

  std::string name_;
  bool had_old_ = false;
  std::string old_;
};

std::vector<uint64_t> MakeDownsized64Keys(size_t count) {
  std::vector<uint64_t> keys;
  keys.reserve(count);
  for (uint64_t i = 0; i < count; ++i) {
    keys.push_back((1ULL << 40) | (i << 20));
  }
  return keys;
}

uint64_t Mix64(uint64_t value) {
  value ^= value >> 30;
  value *= 0xbf58476d1ce4e5b9ULL;
  value ^= value >> 27;
  value *= 0x94d049bb133111ebULL;
  value ^= value >> 31;
  return value;
}

// Distinguishing every singleton from zero requires all 33 positions.
std::vector<uint64_t> MakeNonDownsized64Keys() {
  std::vector<uint64_t> keys{0};
  for (unsigned bit = 0; bit != 33; ++bit) {
    keys.push_back(uint64_t{1} << bit);
  }
  return keys;
}

// What each backend returns while ScriptedCompileTable stands in for a
// context's Online interface.
HRESULT scripted_rawdog_result;
HRESULT scripted_llvm_result;
int scripted_llvm_compiles;

HRESULT STDAPICALLTYPE ScriptedCompileTable(
    PPERFECT_HASH_ONLINE, PPERFECT_HASH_TABLE,
    PPERFECT_HASH_TABLE_COMPILE_FLAGS flags) {
  if (flags->JitBackendLlvm) {
    ++scripted_llvm_compiles;
    return scripted_llvm_result;
  }
  return scripted_rawdog_result;
}

#if defined(PH_HAS_RAWDOG_JIT) || defined(PH_HAS_LLVM)
static HRESULT QueryTableJit(PPERFECT_HASH_TABLE inner,
                             PPERFECT_HASH_TABLE_JIT_INTERFACE *jit) {
  struct TableShim {
    PPERFECT_HASH_TABLE_VTBL Vtbl;
  };
  auto *shim = reinterpret_cast<TableShim *>(inner);
  return shim->Vtbl->QueryInterface(
      inner,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(jit));
}
#endif

}  // namespace

#if defined(PH_HAS_RAWDOG_JIT)
#include "RawDogCpuFeaturesTest.h"

#if defined(__ELF__)
// Model an older library already in global scope. Any new six-argument
// call bound to this five-argument symbol would treat a flag as a pointer.
// Fail safely if the shared library routes pilot compilation here.
struct _RAWDOG_PILOT_CODE;
extern "C" __attribute__((visibility("default"))) HRESULT
RawDogEmitPilotBatch(const _PH_PILOT_MPHF_TABLE *, ULONG,
                     PERFECT_HASH_JIT_MAX_ISA_ID, BOOLEAN,
                     _RAWDOG_PILOT_CODE *) {
  ADD_FAILURE() << "Bound pilot compilation to the legacy ELF symbol";
  return E_FAIL;
}
struct _RAWDOG_EMIT_SPEC;
extern "C" __attribute__((visibility("default"))) HRESULT
RawDogEmitVectorFixedPtr(const _RAWDOG_EMIT_SPEC *, ULONG,
                         PERFECT_HASH_JIT_MAX_ISA_ID, PBYTE *) {
  ADD_FAILURE() << "Bound vector compilation to the legacy ELF symbol";
  return E_FAIL;
}
extern "C" __attribute__((visibility("default"))) HRESULT
RawDogEmitIndex32Batch(const _RAWDOG_EMIT_SPEC *, ULONG,
                       PERFECT_HASH_JIT_MAX_ISA_ID, PBYTE *) {
  ADD_FAILURE() << "Bound batch compilation to the legacy ELF symbol";
  return E_FAIL;
}
#endif

extern "C" BOOLEAN TestRawDogHasCodePrefix();

// The Clang function check probes the preceding eight bytes even when
// the generated entry has no signature. Check before the first call.
static void CheckRawDogEntry(const void *entry) {
  ASSERT_NE(entry, nullptr);
  if (TestRawDogHasCodePrefix()) {
    uint64_t prefix;
    std::memcpy(&prefix, static_cast<const BYTE *>(entry) - sizeof(prefix),
                sizeof(prefix));
    EXPECT_EQ(prefix, 0u);
  }
}

#if defined(__linux__)
TEST(PerfectHashOnlineJitTests, ReleaseLegacyPilotPreservesPreviousPage) {
  PH_ONLINE_JIT_CONTEXT *context = nullptr;
  PH_ONLINE_JIT_TABLE *table = nullptr;
  const uint32_t keys[] = {1, 3, 7};
  ASSERT_EQ(PhOnlineJitOpen(&context), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      client(context, PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                context, PhOnlineJitHashMultiplyShiftRX, keys, 3,
                &Modes.Pilot, &table), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      owner(table, PhOnlineJitReleaseTable);

  // Model a legacy, unprefixed entry next to a live, unrelated page.
  const size_t page = getpagesize();
  auto *base = static_cast<BYTE *>(mmap(nullptr, 2 * page,
      PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0));
  ASSERT_NE(base, MAP_FAILED);
  base[0] = 42;
  table->PilotBatch = reinterpret_cast<PH_PILOT_BATCH_FUNCTION>(base + page);
  table->PilotCodeSize = page;
  owner.reset();
  unsigned char state;
  ASSERT_EQ(mincore(base, page, &state), 0);
  EXPECT_EQ(base[0], 42);
  EXPECT_EQ(munmap(base, page), 0);
}
#endif

// Check the cap and the host independently of the last installed probe.
static bool SupportsPilotD32(PH_ONLINE_JIT_MAX_ISA cap) {
#if defined(_M_X64) || defined(__x86_64__)
  if (cap != PhOnlineJitMaxIsaAuto && cap != PhOnlineJitMaxIsaAvx2 &&
      cap != PhOnlineJitMaxIsaAvx512) {
    return false;
  }
#if defined(_MSC_VER)
  return IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != FALSE;
#else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") != 0;
#endif
#elif (defined(_MSC_VER) && defined(_M_ARM64)) || \
    (defined(__aarch64__) && (defined(__linux__) || defined(__ARM_NEON)))
  if (cap >= PhOnlineJitMaxIsaAvx && cap <= PhOnlineJitMaxIsaAvx512) {
    return false;
  }
#if defined(_WIN32)
  return IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE) != FALSE;
#elif defined(__linux__)
  return PhTestPilotHasNeon() != FALSE ||
         (cap == PhOnlineJitMaxIsaSve2 && PhTestPilotHasSve2());
#else
  return true;
#endif
#else
  return false;
#endif
}
#endif

template <typename Key, typename Lookup>
static
void
VerifyExactHitRates(
    PH_ONLINE_JIT_TABLE *Table,
    Lookup LookupExact,
    const PH_ONLINE_JIT_VERIFY &Layout,
    const Key *Ordered,
    const uint32_t *Rows,
    const std::array<Key, 3> &Misses
    )
{
    constexpr uint32_t Canary = 0xBEEFCAFEu;
    constexpr size_t Capacity = 1025;
    const bool ReturnRows = Layout.Rows || Layout.Entries;
    std::vector<Key> Probes(Capacity);
    std::array<uint32_t, Capacity> Expected;
    std::array<uint32_t, Capacity + 2> Output;
    size_t Index;

    //
    // Permute each hundred probes so sparse hits and misses cross window
    // boundaries. Rotate through a matching tag, a rejected tag and a
    // range miss (another rejected tag for CompactPilot).
    //

    for (unsigned Percent : {0u, 1u, 50u, 99u, 100u}) {
        SCOPED_TRACE(Percent);
        for (Index = 0; Index < Probes.size(); ++Index) {
            const auto Slot =
                static_cast<uint32_t>(Index % Layout.NumberOfSlots);

            if ((Index * 37) % 100 < Percent) {
                Probes[Index] = Ordered[Slot];
                Expected[Index] = ReturnRows ? Rows[Slot] : Slot;
            } else {
                Probes[Index] = Misses[Index % Misses.size()];
                Expected[Index] = UINT32_MAX;
            }
        }
        for (size_t Count : {0u, 1u, 7u, 15u, 16u, 31u, 32u, 33u, 63u,
                             64u, 65u, 100u, 511u, 512u, 513u, 1025u}) {
            SCOPED_TRACE(Count);
            Output.fill(Canary);
            ASSERT_EQ(LookupExact(Table, Probes.data(), Count, &Layout,
                                  Output.data() + 1), S_OK);
            ASSERT_EQ(Output.front(), Canary);
            ASSERT_EQ(Output[Count + 1], Canary);
            ASSERT_TRUE(std::equal(Expected.begin(), Expected.begin() + Count,
                                   Output.begin() + 1));
        }
    }
}

template <typename Key, typename Entry, typename Create, typename Index,
          typename Lookup>
static void VerifyCheckedBatch(PH_ONLINE_JIT_CONTEXT *context,
                               const PH_ONLINE_JIT_CREATE_FLAGS &flags,
                               Create create, Index index, Lookup lookup,
                               size_t count = 257) {
  SCOPED_TRACE(sizeof(Key));
  SCOPED_TRACE(FlagWord(flags));
  SCOPED_TRACE(count);
  const bool pilot = flags.CompactPilot != 0;
  std::vector<Key> keys(count);
  for (size_t i = 0; i < count; ++i) {
    keys[i] = static_cast<Key>(pilot ? i * 0x9e3779b97f4a7c15ULL : 2 * i + 1);
  }
  if constexpr (sizeof(Key) == 8) {
    if (!pilot) {
      // Skip projected zero, which collides in conventional CHM.
      keys = MakeDownsized64Keys(count + 1);
      keys.erase(keys.begin());
    }
  } else if (!pilot) {
    keys.back() |= 0x80000000u;
  }
  std::sort(keys.begin(), keys.end());
  PH_ONLINE_JIT_TABLE *raw = nullptr;
  const auto hash = flags.Bipartite
      ? PhOnlineJitHashMultiplyShiftRX : PhOnlineJitHashXorShiftMultiplyRX;
  auto options = flags;
  options.KeysAreSorted = 1;
  ASSERT_GE(create(context, hash, keys.data(), count, &options, &raw), 0);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      table(raw, &PhOnlineJitReleaseTable);
  PH_ONLINE_JIT_TABLE_INFO info{};
  ASSERT_GE(PhOnlineJitGetTableInfo(raw, &info), 0);
  const bool wide = flags.NoAssigned16 != 0;
  EXPECT_EQ(info.AssignedElementSizeInBytes, pilot ? 1u : (wide ? 4u : 2u));

  // End each verification array at a guard page. Reserve an additional
  // inaccessible span for probes that must stop at the tag check.
  SYSTEM_INFO system{};
  GetSystemInfo(&system);
  const size_t page = system.dwPageSize;
  // Reserve room for rounding up to a page and adding a guard page.
  if (!page || page > SIZE_MAX / 2 ||
      count > (SIZE_MAX - 2 * page) / sizeof(Entry)) {
    FAIL() << "A verification array exceeds the address space";
  }
  const size_t span = (count * sizeof(Entry) + page - 1) / page * page;
  const size_t stride = span + page;
  if (stride > (SIZE_MAX - span) / 4) {
    FAIL() << "Guarded verification arrays exceed the address space";
  }
  auto release = [](BYTE *p) { VirtualFree(p, 0, MEM_RELEASE); };
  std::unique_ptr<BYTE, decltype(release)> memory(
      static_cast<BYTE *>(VirtualAlloc(nullptr, 4 * stride + span,
                                      MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)),
      release);
  ASSERT_NE(memory, nullptr);
  DWORD old = 0;
  auto *end = memory.get() + span;
  for (size_t i = 0; i < 4; ++i) {
    ASSERT_TRUE(VirtualProtect(end + i * stride, page, PAGE_NOACCESS, &old));
  }
  auto *entries = reinterpret_cast<Entry *>(end) - count;
  auto *ordered = reinterpret_cast<Key *>(end + stride) - count;
  auto *rows = reinterpret_cast<uint32_t *>(end + 2 * stride) - count;
  auto *tags = end + 3 * stride - count;
  auto *cold = memory.get() + 4 * stride;
  ASSERT_TRUE(VirtualProtect(cold, span, PAGE_NOACCESS, &old));
  std::fill_n(rows, count, UINT32_MAX);
  std::vector<uint32_t> slots(count);
  for (size_t i = 0; i < count; ++i) {
    ASSERT_GE(index(raw, keys[i], &slots[i]), 0);
    const uint32_t s = slots[i];
    ASSERT_LT(s, count);
    ASSERT_EQ(rows[s], UINT32_MAX);
    if (!pilot) {
      EXPECT_EQ(s, i);
    }
    ordered[s] = entries[s].Key = keys[i];
    rows[s] = entries[s].Row = 0x80000000u + static_cast<uint32_t>(i);
    tags[s] = PH_ONLINE_JIT_TAG8(keys[i]);
  }

  std::vector<Entry> prepared(count);
  ASSERT_EQ(PhOnlineJitPrepareExactEntries(raw, keys.data(), count,
                                           sizeof(Key), prepared.data()), S_OK);
  for (size_t i = 0; i < count; ++i) {
    ASSERT_EQ(prepared[i].Key, ordered[i]);
    ASSERT_EQ(prepared[i].Row, i);
  }
  EXPECT_EQ(PhOnlineJitPrepareExactEntries(raw, keys.data(), count - 1,
                                           sizeof(Key), prepared.data()), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitPrepareExactEntries(raw, keys.data(), count,
                                           sizeof(Key) == 4 ? 8 : 4,
                                           prepared.data()),
            E_INVALIDARG);

  auto duplicate = keys;
  duplicate.back() = duplicate.front();
  EXPECT_EQ(PhOnlineJitPrepareExactEntries(raw, duplicate.data(), count,
                                           sizeof(Key), prepared.data()),
            E_INVALIDARG);

  // Find a genuine nonmember with the right slot tag. On downsized CHM
  // the upper bits disappear before hashing, so it also aliases keys[0].
  Key collision = 0;
  Key rejected = 0;
  Key self_loop = 0;
  for (uint64_t i = 1; i <= 65535 && (!collision || !rejected); ++i) {
    const Key candidate = static_cast<Key>(sizeof(Key) == 8 && !pilot
        ? keys[0] ^ (i << 48) : i << 16);
    uint32_t s;
    const auto status = index(raw, candidate, &s);
    if (status == E_FAIL && !FlagWord(flags)) {
      // A nonmember can hash to a self-loop in conventional CHM.
      self_loop = candidate;
      continue;
    }
    ASSERT_GE(status, 0);
    if (s < count && ordered[s] != candidate) {
      if (sizeof(Key) == 8 && !pilot) {
        EXPECT_EQ(s, slots[0]);
      }
      if (tags[s] == PH_ONLINE_JIT_TAG8(candidate)) {
        collision = candidate;
      } else {
        rejected = candidate;
      }
    }
  }
  ASSERT_NE(collision, 0u);
  uint32_t collision_slot = UINT32_MAX;
  ASSERT_GE(index(raw, collision, &collision_slot), 0);
  ASSERT_LT(collision_slot, count);
  duplicate = keys;
  duplicate[collision_slot == slots.back() ? 0 : count - 1] = collision;
  EXPECT_EQ(PhOnlineJitPrepareExactEntries(raw, duplicate.data(), count,
                                           sizeof(Key), prepared.data()),
            E_INVALIDARG);

  ASSERT_NE(rejected, 0u);

  // Place a verified out-of-range CHM miss in each pipeline window.
  Key miss = rejected;
  if (!pilot) {
    uint32_t slot = 0;
    for (uint64_t i = 0; i < 65536; ++i) {
      miss = static_cast<Key>(sizeof(Key) == 8 ? i << 20 : i);
      const auto status = index(raw, miss, &slot);
      if (status == E_FAIL && !FlagWord(flags)) {
        slot = 0;
        continue;
      }
      ASSERT_GE(status, 0);
      if (slot >= count && slot - count < page / sizeof(Entry)) {
        break;
      }
    }
    ASSERT_GE(slot, count);
    ASSERT_LT(slot - count, page / sizeof(Entry));
  }

  std::vector<Key> probes(4097);
  std::vector<uint32_t> expected_slots(probes.size(), UINT32_MAX);
  std::vector<uint32_t> expected_rows(probes.size(), UINT32_MAX);
  for (size_t i = 0; i < probes.size(); ++i) {
    if (i % 2 == 0) {
      const auto s = slots[(i / 2) % count];
      probes[i] = ordered[s];
      expected_slots[i] = s;
      expected_rows[i] = rows[s];
    } else {
      probes[i] = i % 4 == 1 ? collision :
                  i % 8 == 3 ? miss : static_cast<Key>(i << 16);
      ASSERT_FALSE(std::binary_search(keys.begin(), keys.end(), probes[i]));
    }
  }

  if (self_loop) {
    probes[3] = self_loop;
  }
  constexpr uint32_t size = sizeof(PH_ONLINE_JIT_VERIFY);
  PH_ONLINE_JIT_VERIFY verify{size, 0, count, ordered, nullptr, nullptr,
                             nullptr};
  const auto *input = probes.data();
  uint32_t output = 0;
  EXPECT_EQ(lookup(raw, nullptr, 0, nullptr, nullptr), 0);
  EXPECT_EQ(lookup(nullptr, input, 1, &verify, &output), E_INVALIDARG);
  EXPECT_EQ(lookup(raw, nullptr, 1, &verify, &output), E_INVALIDARG);
  EXPECT_EQ(lookup(raw, input, 1, nullptr, &output), E_INVALIDARG);
  EXPECT_EQ(lookup(raw, input, 1, &verify, nullptr), E_INVALIDARG);
  for (size_t n : {SIZE_MAX / sizeof(Key) + 1, SIZE_MAX}) {
    EXPECT_EQ(lookup(raw, input, n, &verify, &output), E_INVALIDARG);
  }
  const auto wrong = sizeof(Key) == 8
      ? PhOnlineJitLookupExact32(raw, nullptr, 0, nullptr, nullptr)
      : PhOnlineJitLookupExact64(raw, nullptr, 0, nullptr, nullptr);
  EXPECT_EQ(wrong, PH_E_NOT_IMPLEMENTED);
  const PH_ONLINE_JIT_VERIFY invalid[] = {
      {size - 1, 0, count, ordered, nullptr, nullptr, nullptr},
      {size, 1, count, ordered, nullptr, nullptr, nullptr},
      {size, 0, count - 1, ordered, nullptr, nullptr, nullptr},
      {size, 0, count, nullptr, rows, nullptr, nullptr},
      {size, 0, count, ordered, nullptr, entries, nullptr},
      {size, 0, count, nullptr, rows, entries, nullptr}};
  for (const auto &bad : invalid) {
    EXPECT_EQ(lookup(raw, input, 1, &bad, &output), E_INVALIDARG);
  }

  //
  // Valid tables are nonempty. Give a private copy and its verifier the
  // same zero count so the size mismatch check cannot mask a tag read.
  //

  if (pilot) {
    auto EmptyTable = *raw;
    auto EmptyPilot = *raw->PilotTable;
    PH_ONLINE_JIT_VERIFY Empty{size, 0, 0, ordered, nullptr, nullptr, cold};

    EmptyPilot.NumberOfKeys = 0;
    EmptyTable.PilotTable = &EmptyPilot;
    EXPECT_EQ(lookup(&EmptyTable, input, 1, &Empty, &output), E_INVALIDARG);
  }

  struct ExtendedVerifier {
    PH_ONLINE_JIT_VERIFY base;
    uint64_t extra;
  } extended{verify, 0};
  extended.base.SizeOfStruct = sizeof(extended);
  ASSERT_EQ(lookup(raw, input, 1, &extended.base, &output), S_OK);
  EXPECT_EQ(output, expected_slots[0]);

  if (!FlagWord(flags)) {
    // Zero projects to zero for both key widths. XorShiftMultiplyRX
    // maps it to vertex zero twice for every seed.
    ASSERT_EQ(index(raw, Key{0}, &output), E_FAIL);
  }

  const auto check_layouts = [&] {
    for (bool tagged : {false, true}) {
      SCOPED_TRACE(tagged);
      const auto *tag = tagged ? tags : nullptr;
      const PH_ONLINE_JIT_VERIFY layouts[] = {
          {size, 0, count, ordered, nullptr, nullptr, tag},
          {size, 0, count, ordered, rows, nullptr, tag},
          {size, 0, count, nullptr, nullptr, entries, tag}};
      for (const auto &layout : layouts) {
        SCOPED_TRACE(layout.Entries ? "packed" : layout.Rows ? "split" : "slot");
        VerifyExactHitRates(raw, lookup, layout, ordered, rows,
                            {collision, rejected, miss});
        const auto &expected = layout.Rows || layout.Entries
            ? expected_rows : expected_slots;
        for (size_t n : {0u, 1u, 2u, 3u, 7u, 8u, 15u, 16u, 17u,
                         31u, 32u, 33u, 47u, 48u, 49u, 63u, 64u, 65u,
                         95u, 96u, 97u, 127u, 128u, 511u, 512u, 513u,
                         4095u, 4096u, 4097u}) {
          SCOPED_TRACE(n);
          std::vector<uint32_t> out(n + 1, 0xBEEFCAFEu);
          ASSERT_EQ(lookup(raw, input, n, &layout, out.data()), 0);
          ASSERT_TRUE(std::equal(out.begin(), out.begin() + n, expected.begin()));
          EXPECT_EQ(out[n], 0xBEEFCAFEu);
        }

        // Exercise a self-loop in a short batch and after a full vector
        // or chunk, including RawDog builds without LLVM.
        if (!FlagWord(flags)) {
          for (size_t n : {1u, 9u, 17u, 513u}) {
            std::vector<Key> tail(n, ordered[0]);
            std::vector<uint32_t> result(n, 0);
            tail.back() = 0;
            ASSERT_EQ(lookup(raw, tail.data(), n, &layout, result.data()), S_OK);
            EXPECT_EQ(result.back(), UINT32_MAX);
          }
        }

        // Exercise the initial lookahead windows and the next chunk's
        // first probe with only the tags accessible.
        if (tagged) {
          auto blocked = layout;
          if (layout.Entries) {
            blocked.Entries = cold;
          } else {
            blocked.Keys = cold;
            if (layout.Rows) {
              blocked.Rows = reinterpret_cast<const uint32_t *>(cold);
            }
          }
          std::array<Key, 513> misses;
          std::array<uint32_t, 513> results{};
          misses.fill(rejected);
          ASSERT_EQ(lookup(raw, misses.data(), misses.size(), &blocked,
                           results.data()), S_OK);
          for (auto result : results) {
            ASSERT_EQ(result, UINT32_MAX);
          }
        }

#if defined(PH_HAS_RAWDOG_JIT)
        // Prove that every layout consumes an installed native producer,
        // even one compiled without prefetch. Give it an incorrect slot.
        if (pilot && raw->PilotBatch) {
          auto recording = *raw;
          recording.PilotBatch = [](const void *, uint32_t *out, size_t n,
                                    uint64_t *) { std::fill_n(out, n, 0u); };
          for (bool prefetch : {false, true}) {
            recording.PilotHasPrefetch = prefetch;
            output = 0;
            ASSERT_EQ(lookup(&recording, &ordered[1], 1, &layout, &output),
                      S_OK);
            EXPECT_EQ(output, UINT32_MAX);
          }
        }
#endif
      }
    }
  };
  check_layouts();
#if defined(PH_HAS_LLVM)
  if (!FlagWord(flags)) {
    ASSERT_EQ(PhOnlineJitCompileTableEx(
                  context, raw, PhOnlineJitBackendLlvmJit, 8,
                  PhOnlineJitMaxIsaAuto,
                  &Modes.Strict,
                  nullptr, nullptr), S_OK);
    check_layouts();

    if constexpr (sizeof(Key) == 4) {
      ASSERT_EQ(PhOnlineJitCompileTableEx(
                    context, raw, PhOnlineJitBackendLlvmJit, 2,
                    PhOnlineJitMaxIsaAuto,
                    &Modes.Strict,
                    nullptr, nullptr), S_OK);
      check_layouts();

      // Give every pair the wrong slot through a private copy of the
      // interface. Only the odd scalar tail should still find slot one.
      PPERFECT_HASH_TABLE_JIT_INTERFACE jit = nullptr;
      ASSERT_EQ(QueryTableJit(raw->Table, &jit), S_OK);
      ASSERT_NE(jit, nullptr);
      auto *original = jit->Vtbl;
      auto recording = *original;
      recording.Index32x2 = [](PPERFECT_HASH_TABLE_JIT_INTERFACE, ULONG, ULONG,
                               PULONG first, PULONG second) -> HRESULT {
        *first = *second = 0;
        return S_OK;
      };
      std::array<Key, 515> repeated;
      std::array<uint32_t, 515> results{};
      repeated.fill(ordered[1]);
      jit->Vtbl = &recording;
      const auto status = lookup(raw, repeated.data(), repeated.size(),
                                 &verify, results.data());
      jit->Vtbl = original;
      jit->Vtbl->Release(jit);
      ASSERT_EQ(status, S_OK);
      for (size_t i = 0; i + 1 < results.size(); ++i) {
        ASSERT_EQ(results[i], UINT32_MAX) << i;
      }
      EXPECT_EQ(results.back(), 1u);
    }
  }
#endif
#if defined(PH_HAS_RAWDOG_JIT)
  if (pilot) {
    if (flags.PilotAes && !PhAesAvailable()) {
      return;
    }
    ASSERT_GE(PhOnlineJitCompileTableEx(
                  context, raw, PhOnlineJitBackendRawDogJit, 16,
                  PhOnlineJitMaxIsaAuto,
                  &Modes.Prefetch, nullptr, nullptr),
              0);
    CheckRawDogEntry(reinterpret_cast<const void *>(raw->PilotBatch));
    check_layouts();

    // Automatic width must honor D32 for every layout.
    const bool available = SupportsPilotD32(PhOnlineJitMaxIsaAuto);
    const auto previous = raw->PilotBatch;
    uint32_t width = 0;
    const auto status = PhOnlineJitCompileTableEx(
        context, raw, PhOnlineJitBackendAuto, 0, PhOnlineJitMaxIsaAuto,
        &Modes.Deep, nullptr, &width);
    if (available) {
      ASSERT_EQ(status, S_OK);
      EXPECT_EQ(width, 16u);
      EXPECT_EQ(raw->PilotHasPrefetch, PH_PILOT_PREFETCH_D32);
    } else {
      EXPECT_EQ(status, PH_E_NOT_IMPLEMENTED);
      EXPECT_EQ(previous, raw->PilotBatch);
    }
    check_layouts();

    for (auto cap : {PhOnlineJitMaxIsaAvx2, PhOnlineJitMaxIsaAvx512,
                     PhOnlineJitMaxIsaNeon, PhOnlineJitMaxIsaSve2}) {
      if (!SupportsPilotD32(cap)) {
        continue;
      }
      SCOPED_TRACE(cap);
      ASSERT_EQ(PhOnlineJitCompileTableEx(
                    context, raw, PhOnlineJitBackendRawDogJit, 16, cap,
                    &Modes.Deep,
                    nullptr, nullptr), S_OK);
      ASSERT_EQ(raw->PilotHasPrefetch, PH_PILOT_PREFETCH_D32);
      check_layouts();
    }
  } else {
    uint32_t width = 0;
    ASSERT_EQ(PhOnlineJitCompileTableEx(
                  context, raw, PhOnlineJitBackendRawDogJit, 16,
                  PhOnlineJitMaxIsaAuto,
                  &Modes.Prefetch, nullptr, &width),
              S_OK);
    RAWDOG_TEST_KERNEL_INFO kernels{};
    ASSERT_NE(InspectRawDogCompiledKernels(raw, width, &kernels), 0);
    CheckRawDogEntry(kernels.Index32Function);
    CheckRawDogEntry(kernels.Index32BatchFunction);
    check_layouts();

#if defined(__aarch64__) && defined(__linux__)
    // Make the installed batch return the wrong slot for every probe.
    // A portable fallback would find slot one, even after downsizing.
    auto zero = +[](const ULONG *, PULONG out, SIZE_T n) {
      std::fill_n(out, n, 0u);
    };
    std::array<Key, 513> repeated;
    std::array<uint32_t, 513> results{};
    repeated.fill(ordered[1]);
    auto *saved = PhTestExchangeChmBatch(raw, reinterpret_cast<void *>(zero));
    const auto status = lookup(raw, repeated.data(), repeated.size(),
                               &verify, results.data());
    PhTestExchangeChmBatch(raw, saved);
    ASSERT_EQ(status, S_OK);
    for (auto result : results) {
      ASSERT_EQ(result, UINT32_MAX);
    }
#endif
  }
#endif
}

TEST(PerfectHashOnlineJitTests, PilotAesRoundParity) {
  PH_AES_KEYS Keys{};
  PhAesDeriveKeys(0x123456789ABCDEF0ULL, &Keys);
  EXPECT_EQ(PhAesHashSoftware(&Keys, 0x777, 0x333), 0x849F130C6F44D190ULL);
  const bool Hardware = PhAesAvailable() != 0;
  for (uint64_t Index = 0; Index < 4096; ++Index) {
    const auto Seed = Mix64(Index);
    const auto Low = Mix64(Index + 97);
    const auto High = Mix64(Index + 3);
    PhAesDeriveKeys(Seed, &Keys);
    ASSERT_EQ(Keys.Round[0][0], Mix64(Seed + 0x9E3779B97F4A7C15ULL));
    if (Hardware) {
      ASSERT_EQ(PhAesHashHardware(&Keys, Low, High),
                PhAesHashSoftware(&Keys, Low, High));
    }
  }
}

namespace {

void CheckPilotAesExports(PH_ONLINE_JIT_TABLE *Table) {
  PH_ONLINE_JIT_TABLE_METRICS Metrics{};
  PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Desc{};
  Desc.SizeOfStruct = sizeof(Desc);
  void *Data = Table;
  char *Text = nullptr;
  size_t Size = 1;
  Metrics.Flags.AsULong = UINT32_MAX;
  ASSERT_EQ(PhOnlineJitGetTableMetrics(Table, &Metrics), S_OK);
  EXPECT_EQ(FlagWord(Metrics.Flags), FlagWord(Modes.PilotAes));
  EXPECT_GT(Metrics.NumberOfAttempts, 0u);
  EXPECT_EQ(PhOnlineJitGetCudaTableDescriptor(Table, &Desc),
            PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(PhOnlineJitGetCudaTableData(Table, &Data, &Size, nullptr, nullptr),
            PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(Data, nullptr);
  EXPECT_EQ(Size, 0u);
  EXPECT_EQ(PhOnlineJitGetCudaSource(Table, &Text, &Size), PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(PhOnlineJitGetCudaSourceEx(
                Table, &Modes.External,
                &Text, &Size), PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(PhOnlineJitGetCudaPtxEx(Table, nullptr, &Text, &Size),
            PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(Text, nullptr);
  EXPECT_EQ(Size, 0u);
}

template <typename Key, typename Create, typename Batch>
void CheckPilotAes(PH_ONLINE_JIT_CONTEXT *Context, const std::vector<Key> &Keys,
                   Create NewTable, Batch IndexBatch) {
  SCOPED_TRACE(sizeof(Key));
  SCOPED_TRACE(Keys.size());
  PH_ONLINE_JIT_TABLE *Table = nullptr;
  ASSERT_EQ(NewTable(Context, PhOnlineJitHashMultiplyShiftRX, Keys.data(),
                     Keys.size(), &Modes.PilotAes, &Table), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      Owner(Table, &PhOnlineJitReleaseTable);
  if (!Table || !Table->PilotTable) {
    FAIL() << "Missing compact pilot table";
  }
  CheckPilotAesExports(Table);
  ASSERT_EQ(Table->PilotTable->KeySizeInBytes, sizeof(Key));
  ASSERT_NE(Table->PilotTable->Flags.UseAes, 0u);

  // Force the software path on the same solved image before installing code.
  const auto Hardware = Table->PilotTable->Flags.HardwareAes;
  Table->PilotTable->Flags.HardwareAes = 0;
  std::vector<uint32_t> Expected(Keys.size()), Actual(Keys.size());
  ASSERT_EQ(IndexBatch(Table, Keys.data(), Keys.size(), Expected.data()), S_OK);
  std::vector<bool> Seen(Keys.size());
  for (auto Slot : Expected) {
    ASSERT_LT(Slot, Keys.size());
    ASSERT_FALSE(Seen[Slot]);
    Seen[Slot] = true;
  }
  if constexpr (sizeof(Key) == 16) {
    EXPECT_EQ(PhOnlineJitIndex128(nullptr, Keys.front(), Actual.data()),
              E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitIndex128(Table, Keys.front(), nullptr), E_INVALIDARG);
    for (size_t Index : {size_t{0}, size_t{518}, Keys.size() - 1}) {
      uint32_t Slot = UINT32_MAX;
      ASSERT_EQ(PhOnlineJitIndex128(Table, Keys[Index], &Slot), S_OK);
      ASSERT_EQ(Slot, Expected[Index]);
    }
  } else {
    EXPECT_EQ(PhOnlineJitIndex128(Table, PH_KEY128{}, Actual.data()),
              E_INVALIDARG);
  }
  ASSERT_EQ(PhOnlineJitCompileTableEx(
                Context, Table, PhOnlineJitBackendRawDogJit, 16,
                PhOnlineJitMaxIsaAuto, nullptr, nullptr, nullptr), PH_E_NOT_IMPLEMENTED);
  ASSERT_EQ(PhOnlineJitCompileTableEx(
                Context, Table, PhOnlineJitBackendAuto, 0,
                PhOnlineJitMaxIsaAuto, nullptr, nullptr, nullptr), S_OK);
  ASSERT_EQ(Table->PilotBatch, nullptr);
  Table->PilotTable->Flags.HardwareAes = Hardware;
  const auto Check = [&] {
    ASSERT_EQ(IndexBatch(Table, nullptr, 0, nullptr), S_OK);
    for (size_t Count : {1u, 2u, 3u, 4u, 7u, 8u, 15u, 16u, 31u, 32u, 33u,
                         47u, 48u, 49u, 63u, 64u, 65u, 511u, 512u, 513u,
                         519u}) {
      SCOPED_TRACE(Count);
      ASSERT_LT(Count, Keys.size());
      std::fill_n(Actual.begin(), Count + 1, UINT32_MAX);
      ASSERT_EQ(IndexBatch(Table, Keys.data(), Count, Actual.data()), S_OK);
      ASSERT_TRUE(std::equal(Actual.data(), Actual.data() + Count,
                             Expected.data()));
      ASSERT_EQ(Actual[Count], UINT32_MAX);
    }
    if constexpr (sizeof(Key) == 16) {
      PH_DOWNSIZE_PLAN128 Plan{};
      EXPECT_EQ(IndexBatch(Table, nullptr, 1, Actual.data()), E_INVALIDARG);
      EXPECT_EQ(IndexBatch(Table, Keys.data(), 1, nullptr), E_INVALIDARG);
      EXPECT_EQ(PhOnlineJitIndex64(Table, 0, Actual.data()),
                PH_E_NOT_IMPLEMENTED);
      ASSERT_EQ(PhOnlineJitGetDownsizePlan128(Table, &Plan),
                PH_E_NOT_IMPLEMENTED);
      ASSERT_EQ(PhOnlineJitFind128Batch(Table, Keys.data(), Keys.size(),
                                        Actual.data()), S_OK);
      ASSERT_EQ(Actual, Expected);
      for (size_t Index = 0; Index < Keys.size(); ++Index) {
        uint32_t Member = UINT32_MAX;
        ASSERT_EQ(PhOnlineJitIndex128(Table, Keys[Index], &Member), S_OK);
        ASSERT_EQ(Member, Expected[Index]);
      }
      uint32_t Slot;
      for (size_t Index : {size_t{0}, size_t{518}, Keys.size() - 1}) {
        ASSERT_EQ(PhOnlineJitFind128(Table, Keys[Index], &Slot), S_OK);
        ASSERT_EQ(Slot, Expected[Index]);
      }
      ASSERT_EQ(PhOnlineJitFind128(Table, {UINT64_MAX, UINT64_MAX}, &Slot), S_OK);
      ASSERT_EQ(Slot, UINT32_MAX);
    } else {
      EXPECT_EQ(PhOnlineJitIndex128Batch(Table, nullptr, 0, nullptr),
                E_INVALIDARG);
      for (size_t Index = 0; Index < 519; Index++) {
        uint32_t Slot;
        if constexpr (sizeof(Key) == 4) {
          ASSERT_EQ(PhOnlineJitIndex32(Table, Keys[Index], &Slot), S_OK);
        } else {
          ASSERT_EQ(PhOnlineJitIndex64(Table, Keys[Index], &Slot), S_OK);
        }
        ASSERT_EQ(Slot, Expected[Index]);
      }
    }
  };
  Check();
#ifdef PH_HAS_RAWDOG_JIT
  if (Hardware) {
    for (auto Flags : {Modes.Default, Modes.Prefetch, Modes.Deep}) {
      if (Flags.DeepPrefetchBatch &&
          !SupportsPilotD32(PhOnlineJitMaxIsaAuto)) {
        continue;
      }
      ASSERT_EQ(PhOnlineJitCompileTableEx(
                    Context, Table, PhOnlineJitBackendRawDogJit, 16,
                    PhOnlineJitMaxIsaAuto, &Flags, nullptr, nullptr), S_OK);
      ASSERT_NE(Table->PilotBatch, nullptr);
      Check();
    }
  }
#endif
}

}  // namespace

TEST(PerfectHashOnlineJitTests, PilotAesStructuredInputs) {
  PH_ONLINE_JIT_CONTEXT *Context = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      Owner(Context, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(Context, 2), S_OK);
  std::vector<uint32_t> Narrow{0};
  std::vector<uint64_t> Small{0}, Aligned;
  std::vector<PH_KEY128> Large{{0, 0}}, Pairs, Uuids;
  for (unsigned Shift = 0; Shift < 64; Shift += 8) {
    for (uint64_t Byte = 1; Byte < 256; ++Byte) {
      if (Shift < 32) {
        Narrow.push_back(static_cast<uint32_t>(Byte << Shift));
      }
      Small.push_back(Byte << Shift);
      Large.push_back({Byte << Shift, 0});
      Large.push_back({0, Byte << Shift});
    }
  }
  for (uint64_t Index = 0; Index < 262145; ++Index) {
    Aligned.push_back(0x7F0000000000ULL + (Index << 12));
    Pairs.push_back({Index >> 12, Index << 32});
  }
  for (uint64_t Index = 0; Index < 1024; ++Index) {
    Uuids.push_back({(Mix64(2 * Index) >> 2) | (2ULL << 62),
                     (Mix64(2 * Index + 1) & ~0xf000ULL) | 0x4000ULL});
  }
  CheckPilotAes(Context, Narrow, PhOnlineJitCreateTable32Ex,
                PhOnlineJitIndex32Batch);
  for (auto Keys : {&Small, &Aligned}) {
    CheckPilotAes(Context, *Keys, PhOnlineJitCreateTable64Ex,
                  PhOnlineJitIndex64Batch);
  }
  for (auto Keys : {&Large, &Pairs, &Uuids}) {
    CheckPilotAes(Context, *Keys, PhOnlineJitCreateTable128Ex,
                  PhOnlineJitIndex128Batch);
  }
  PH_ONLINE_JIT_TABLE *Table = nullptr;
  constexpr auto Hash = PhOnlineJitHashMultiplyShiftRX;
  PH_ONLINE_JIT_CREATE_FLAGS Invalid{};
  Invalid.PilotAes = 1;
  EXPECT_EQ(PhOnlineJitCreateTable64Ex(Context, Hash, Small.data(), Small.size(),
                &Invalid, &Table), E_INVALIDARG);
  auto Fold = Modes.PilotAes;
  Fold.PilotTryFold = 1;
  EXPECT_EQ(PhOnlineJitCreateTable128Ex(Context, Hash, Large.data(), Large.size(),
                &Fold, &Table),
            E_INVALIDARG);
  auto Sorted = Modes.PilotAes;
  Sorted.KeysAreSorted = 1;
  EXPECT_EQ(PhOnlineJitCreateTable128Ex(Context, Hash, Large.data(), Large.size(),
                &Sorted, &Table),
            PH_E_KEYS_NOT_SORTED);
  Large.back() = Large.front();
  Small.back() = Small.front();
  EXPECT_EQ(PhOnlineJitCreateTable128Ex(Context, Hash, Large.data(), Large.size(),
                &Modes.PilotAes, &Table), PH_E_DUPLICATE_KEYS_DETECTED);
  EXPECT_EQ(PhOnlineJitCreateTable64Ex(Context, Hash, Small.data(), Small.size(),
                &Modes.PilotAes, &Table), PH_E_DUPLICATE_KEYS_DETECTED);
  EXPECT_EQ(Table, nullptr);
}

#if defined(PH_HAS_RAWDOG_JIT) && (defined(_M_X64) || defined(__x86_64__))
TEST(PerfectHashOnlineJitTests, PilotAesWidePrefetch) {
  if (!PhAesAvailable() || !SupportsPilotD32(PhOnlineJitMaxIsaAuto)) {
    GTEST_SKIP() << "Requires AES and AVX2";
  }

  PH_ONLINE_JIT_CONTEXT *Context = nullptr;
  PH_ONLINE_JIT_TABLE *Table = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      Client(Context, PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(Context, 2), S_OK);
  std::vector<PH_KEY128> Keys(1000000);
  for (size_t Index = 0; Index < Keys.size(); ++Index) {
    Keys[Index] = {Mix64(Index), Mix64(Index + Keys.size())};
  }
  ASSERT_EQ(PhOnlineJitCreateTable128Ex(Context, PhOnlineJitHashMultiplyShiftRX,
                                       Keys.data(), Keys.size(), &Modes.PilotAes,
                                       &Table), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      Owner(Table, PhOnlineJitReleaseTable);
  ASSERT_EQ(Table->PilotTable->KeySizeInBytes, sizeof(PH_KEY128));
  ASSERT_GT(Table->PilotTable->NumParts, 1u);
  ASSERT_GT(Table->PilotTable->RemapCount, 0u);
  ASSERT_GE(Table->PilotTable->TotalBuckets, 256u * 1024u);
  std::vector<uint32_t> Expected(Keys.size()), Actual(Keys.size());
  ASSERT_EQ(PhOnlineJitIndex128Batch(Table, Keys.data(), Keys.size(),
                                     Expected.data()), S_OK);
#if defined(_MSC_VER)
  int Features[4];
  __cpuidex(Features, 7, 0);
  const bool Wide = IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE)
                    && (Features[1] & (1 << 17)) && PhAesVaesAvailable();
#else
  const bool Wide = __builtin_cpu_supports("avx512f") &&
                    __builtin_cpu_supports("avx512dq") && PhAesVaesAvailable();
#endif
  for (auto Cap : {PhOnlineJitMaxIsaAuto, PhOnlineJitMaxIsaAvx2}) {
    for (auto Flags : {Modes.Default, Modes.Prefetch, Modes.Deep}) {
      const bool Ring = Flags.DeepPrefetchBatch ||
                        (Cap == PhOnlineJitMaxIsaAuto && Wide);
      ASSERT_EQ(PhOnlineJitCompileTableEx(Context, Table,
                    PhOnlineJitBackendRawDogJit, 0, Cap, &Flags, nullptr,
                    nullptr), S_OK);
      ASSERT_EQ(Table->PilotHasPrefetch == PH_PILOT_PREFETCH_D32, Ring);
      ASSERT_EQ(PhOnlineJitIndex128Batch(Table, Keys.data(), Keys.size(),
                                         Actual.data()), S_OK);
      ASSERT_EQ(Actual, Expected);
      // Exercise the short path, prefetch startup and drain on a table
      // with multiple shards. End each input at the allocation boundary.
      for (size_t Count : {0u, 1u, 2u, 3u, 4u, 7u, 8u, 15u, 16u, 17u,
                           31u, 32u, 33u, 47u, 48u, 49u, 63u, 64u, 65u,
                           511u, 512u, 513u, 519u}) {
        SCOPED_TRACE(Count);
        const auto Start = Keys.size() - Count;
        std::vector<uint32_t> Tail(Count + 1, UINT32_MAX);
        ASSERT_EQ(PhOnlineJitIndex128Batch(Table, Keys.data() + Start, Count,
                                           Tail.data()), S_OK);
        ASSERT_TRUE(std::equal(Tail.data(), Tail.data() + Count,
                               Expected.data() + Start));
        ASSERT_EQ(Tail.back(), UINT32_MAX);
      }
      for (size_t Index = 0; Index < 519; ++Index) {
        uint32_t Slot = UINT32_MAX;
        ASSERT_EQ(PhOnlineJitIndex128(Table, Keys[Index], &Slot), S_OK);
        ASSERT_EQ(Slot, Expected[Index]);
      }
    }
  }
}
#endif

TEST(PerfectHashOnlineJitTests, PilotAesProjectedRecovery) {
  // Two rows from the page-aligned input that forced projection at 50M.
  // The pairs are distinct but produce the same first direct Pilot hash.
  constexpr uint64_t Base = 0x7e0000000000ULL;
  constexpr uint64_t Seed = 0x2021050819811025ULL;
  const PH_KEY128 Keys[] = {{Base + 33406433ULL * 4096, 0},
                            {Base + 38960623ULL * 4096, 0}};
  PH_ONLINE_JIT_CONTEXT *Context = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      Client(Context, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(Context, Seed, 1), S_OK);
  PH_ONLINE_JIT_TABLE *Table = nullptr;
  ASSERT_EQ(PhOnlineJitCreateTable128Ex(Context, PhOnlineJitHashMultiplyShiftRX,
                                       Keys, 2, &Modes.PilotAes, &Table), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      Owner(Table, &PhOnlineJitReleaseTable);
  PH_DOWNSIZE_PLAN128 Plan{};
  ASSERT_EQ(PhOnlineJitGetDownsizePlan128(Table, &Plan), S_OK);
  ASSERT_EQ(Plan.OutputBits, 64u);
  CheckPilotAesExports(Table);
  uint32_t Slots[2];
  ASSERT_EQ(PhOnlineJitIndex128Batch(Table, Keys, 2, Slots), S_OK);
  ASSERT_LT(Slots[0], 2u);
  ASSERT_EQ(Slots[1], 1u - Slots[0]);
  ASSERT_EQ(PhOnlineJitCompileTable(Context, Table, PhOnlineJitBackendAuto,
                                   0, PhOnlineJitMaxIsaAuto), S_OK);
  for (size_t Index = 0; Index < 2; ++Index) {
    uint32_t Slot = UINT32_MAX;
    ASSERT_EQ(PhOnlineJitIndex128(Table, Keys[Index], &Slot), S_OK);
    EXPECT_EQ(Slot, Slots[Index]);
    ASSERT_EQ(PhOnlineJitFind128(Table, Keys[Index], &Slot), S_OK);
    EXPECT_EQ(Slot, Slots[Index]);
    ASSERT_EQ(PhOnlineJitFind128(Table, {Keys[Index].Low, 1}, &Slot), S_OK);
    EXPECT_EQ(Slot, UINT32_MAX);
  }
}

TEST(PerfectHashOnlineJitTests, CheckedBatchLayoutsAndTagCollisions) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw), 0);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)> context(
      raw, &PhOnlineJitClose);
  ASSERT_GE(PhOnlineJitSetMaxConcurrency(raw, 1), 0);
  ASSERT_GE(PhOnlineJitSetDeterministicRngSeed(raw, 123456789, 1), 0);
  static_assert(PH_ONLINE_JIT_TAG8(0) == 0);
  static_assert(PH_ONLINE_JIT_TAG8(1) == 0x9e);
  static_assert(PH_ONLINE_JIT_TAG8(UINT64_MAX) == 0x61);
  static_assert(PH_ONLINE_JIT_TAG8(static_cast<uint32_t>(-1)) ==
                PH_ONLINE_JIT_TAG8(UINT32_MAX));
  auto large = Modes.Pilot;
  large.LargePages = 1;
  auto pilotNoLargePages = Modes.Pilot;
  pilotNoLargePages.DisableLargePages = 1;
  const PH_ONLINE_JIT_CREATE_FLAGS modes[] = {
      Modes.Plain, Modes.Split, Modes.Fast, Modes.FastWide,
      Modes.Pilot, Modes.PilotAes, large, pilotNoLargePages};
  for (auto flags : modes) {
    VerifyCheckedBatch<uint32_t, PH_ONLINE_JIT_ENTRY32>(
        raw, flags, PhOnlineJitCreateTable32Ex, PhOnlineJitIndex32,
        PhOnlineJitLookupExact32);
    VerifyCheckedBatch<uint64_t, PH_ONLINE_JIT_ENTRY64>(
        raw, flags, PhOnlineJitCreateTable64Ex, PhOnlineJitIndex64,
        PhOnlineJitLookupExact64);
  }
  // Exercise tag prefetch with out-of-range slots just above the cutoff.
  VerifyCheckedBatch<uint32_t, PH_ONLINE_JIT_ENTRY32>(
      raw, Modes.Fast, PhOnlineJitCreateTable32Ex,
      PhOnlineJitIndex32, PhOnlineJitLookupExact32, 16385);
  VerifyCheckedBatch<uint64_t, PH_ONLINE_JIT_ENTRY64>(
      raw, Modes.Fast, PhOnlineJitCreateTable64Ex,
      PhOnlineJitIndex64, PhOnlineJitLookupExact64, 16385);
  // Exercise both single-part and multi-part CompactPilot placements.
  VerifyCheckedBatch<uint32_t, PH_ONLINE_JIT_ENTRY32>(
      raw, Modes.Pilot, PhOnlineJitCreateTable32Ex,
      PhOnlineJitIndex32, PhOnlineJitLookupExact32, 262144);
  VerifyCheckedBatch<uint64_t, PH_ONLINE_JIT_ENTRY64>(
      raw, Modes.Pilot, PhOnlineJitCreateTable64Ex,
      PhOnlineJitIndex64, PhOnlineJitLookupExact64, 262144);
}

#if (defined(PH_HAS_RAWDOG_JIT) || defined(PH_HAS_LLVM)) && \
    (defined(_M_ARM64) || defined(__aarch64__))
static void VerifyArm64BatchWidths(PH_ONLINE_JIT_BACKEND requested) {
  ScopedEnvVar concurrency_cap("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "4");
  const std::array<uint32_t, 16> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)> context(
      raw_context, &PhOnlineJitClose);

  for (auto hash : {PhOnlineJitHashMultiplyShiftR, PhOnlineJitHashMultiplyShiftRX,
                    PhOnlineJitHashMulshrolate2RX, PhOnlineJitHashMulshrolate4RX,
                    PhOnlineJitHashXorShiftMultiplyRX,
                    PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
    SCOPED_TRACE(hash);
    PH_ONLINE_JIT_TABLE *raw_table = nullptr;
    ASSERT_GE(PhOnlineJitCreateTable32(context.get(), hash, keys.data(),
                                       keys.size(), &raw_table), 0);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(raw_table, &PhOnlineJitReleaseTable);
    std::array<uint32_t, 16> expected;
    for (size_t i = 0; i < keys.size(); ++i) {
      ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &expected[i]), 0);
    }

    for (uint32_t requested_width : {0u, 1u, 4u, 8u, 16u}) {
      SCOPED_TRACE(requested_width);
      PH_ONLINE_JIT_BACKEND backend = PhOnlineJitBackendAuto;
      uint32_t width = 0;
      ASSERT_GE(PhOnlineJitCompileTableEx(
                    context.get(), table.get(), requested,
                    requested_width, PhOnlineJitMaxIsaAuto,
                    &Modes.Strict,
                    &backend, &width), 0);
      ASSERT_EQ(backend, requested);
      ASSERT_EQ(width, requested_width ? requested_width : 1u);

      std::array<uint32_t, 16> actual = {};
      for (size_t i = 0; i < keys.size(); i += width) {
        if (width == 1) {
          ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &actual[i]), 0);
        } else {
          const auto index = width == 4 ? PhOnlineJitIndex32x4 :
                             width == 8 ? PhOnlineJitIndex32x8 : PhOnlineJitIndex32x16;
          ASSERT_GE(index(table.get(), &keys[i], &actual[i]), 0);
        }
      }
      EXPECT_EQ(actual, expected);
    }
  }
}
#ifdef PH_HAS_RAWDOG_JIT
TEST(PerfectHashOnlineJitTests, Arm64RawDogStrictWidthsMatchScalar) {
  VerifyArm64BatchWidths(PhOnlineJitBackendRawDogJit);
}
#endif
#ifdef PH_HAS_LLVM
TEST(PerfectHashOnlineJitTests, Arm64LlvmStrictWidthsMatchScalar) {
  VerifyArm64BatchWidths(PhOnlineJitBackendLlvmJit);
}
#endif
#endif

#if defined(PH_HAS_LLVM) && defined(PH_HAS_RAWDOG_JIT)
TEST(PerfectHashOnlineJitTests, SwitchBackendsAndReportCompiledWidth) {
  ScopedEnvVar concurrency_cap("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "4");
  std::array<uint32_t, 16> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)> context(
      raw_context, &PhOnlineJitClose);
  PH_ONLINE_JIT_TABLE *raw_table = nullptr;
  ASSERT_GE(PhOnlineJitCreateTable32(context.get(), PhOnlineJitHashMultiplyShiftR,
                                     keys.data(), keys.size(), &raw_table), 0);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      table(raw_table, &PhOnlineJitReleaseTable);
  std::array<uint32_t, 16> expected;
  for (size_t i = 0; i < keys.size(); ++i) {
    ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &expected[i]), 0);
  }

  PH_ONLINE_JIT_BACKEND effective_backend = PhOnlineJitBackendAuto;
  uint32_t effective_width = 0;
  auto compile = [&](PH_ONLINE_JIT_BACKEND backend, uint32_t width,
                     PH_ONLINE_JIT_MAX_ISA isa, PCPH_ONLINE_JIT_COMPILE_FLAGS flags) {
    return PhOnlineJitCompileTableEx(context.get(), table.get(), backend, width,
                                     isa, flags, &effective_backend, &effective_width);
  };
  auto check_scalar = [&]() {
    EXPECT_EQ(PhOnlineJitIndex32(table.get(), keys[0], nullptr), E_INVALIDARG);
    for (size_t i = 0; i < keys.size(); ++i) {
      uint32_t index = 0;
      ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &index), 0);
      EXPECT_EQ(index, expected[i]);
    }
  };
  for (auto backend : {PhOnlineJitBackendRawDogJit, PhOnlineJitBackendLlvmJit,
                       PhOnlineJitBackendRawDogJit}) {
    ASSERT_GE(compile(backend, 1, PhOnlineJitMaxIsaAuto,
                      &Modes.Strict), 0);
    ASSERT_EQ(effective_backend, backend);
    ASSERT_EQ(effective_width, 1u);
    check_scalar();
  }

  const auto strict = &Modes.Strict;
  ASSERT_GE(compile(PhOnlineJitBackendLlvmJit, 8, PhOnlineJitMaxIsaAuto, strict), 0);
  auto check_x8 = [&]() {
    check_scalar();
    std::array<uint32_t, 16> actual = {};
    for (size_t i = 0; i < keys.size(); i += 8) {
      ASSERT_GE(PhOnlineJitIndex32x8(table.get(), &keys[i], &actual[i]), 0);
    }
    EXPECT_EQ(actual, expected);
  };

  // An unsupported request for either backend must keep the existing
  // x8 routine and its executable pages available.
  ASSERT_EQ(compile(PhOnlineJitBackendRawDogJit, 2, PhOnlineJitMaxIsaAuto,
                    strict), PH_E_NOT_IMPLEMENTED);
  check_x8();
  ASSERT_EQ(compile(PhOnlineJitBackendLlvmJit, 16, PhOnlineJitMaxIsaAvx2,
                    strict), PH_E_NOT_IMPLEMENTED);
  check_x8();
#if defined(_M_ARM64) || defined(__aarch64__)
  ASSERT_GE(compile(PhOnlineJitBackendRawDogJit, 8, PhOnlineJitMaxIsaAuto, strict), 0);
  ASSERT_EQ(compile(PhOnlineJitBackendLlvmJit, 16, PhOnlineJitMaxIsaAvx2,
                    strict), PH_E_NOT_IMPLEMENTED);
  check_x8();
#endif
  ASSERT_GE(compile(PhOnlineJitBackendLlvmJit, 16, PhOnlineJitMaxIsaAvx2, nullptr), 0);
  ASSERT_EQ(effective_backend, PhOnlineJitBackendLlvmJit);
  ASSERT_EQ(effective_width, 8u);
  check_x8();

  // Concurrent compiles either complete or return PH_E_TABLE_LOCKED. Query
  // the final x8 binding once both compilers have finished.
  auto recompile = [&]() {
    for (int pass = 0; pass < 8; ++pass) {
      auto result = PhOnlineJitCompileTableEx(
          context.get(), table.get(), PhOnlineJitBackendLlvmJit, 8,
          PhOnlineJitMaxIsaAuto, strict, nullptr, nullptr);
      if (result < 0 && result != PH_E_TABLE_LOCKED) {
        return false;
      }
    }
    return true;
  };
  auto first = std::async(std::launch::async, recompile);
  auto second = std::async(std::launch::async, recompile);
  EXPECT_TRUE(first.get());
  EXPECT_TRUE(second.get());
  check_x8();

  // Lock contention is not a RawDog failure. An automatic request RawDog can
  // satisfy reports RawDog or PH_E_TABLE_LOCKED, never a fallback to LLVM.
  auto recompile_auto = [&]() {
    for (int pass = 0; pass < 2000; ++pass) {
      PH_ONLINE_JIT_BACKEND backend = PhOnlineJitBackendAuto;
      auto result = PhOnlineJitCompileTableEx(
          context.get(), table.get(), PhOnlineJitBackendAuto, 1,
          PhOnlineJitMaxIsaAuto, strict, &backend, nullptr);
      if (result < 0 ? result != PH_E_TABLE_LOCKED
                     : backend != PhOnlineJitBackendRawDogJit) {
        return false;
      }
    }
    return true;
  };
  first = std::async(std::launch::async, recompile_auto);
  second = std::async(std::launch::async, recompile_auto);
  EXPECT_TRUE(first.get());
  EXPECT_TRUE(second.get());
  check_scalar();
}
#endif

TEST(PerfectHashOnlineJitTests, CreateTable64AndIndex64) {
  ScopedEnvVar concurrency_cap("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "4");
  ScopedEnvVar library_path("LD_LIBRARY_PATH", PERFECTHASH_TEST_BUILD_LIB_DIR);

  auto keys = MakeDownsized64Keys(256);
  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
      nullptr, &PhOnlineJitReleaseTable);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  PH_ONLINE_JIT_TABLE *raw_table = nullptr;

  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  ASSERT_NE(raw_context, nullptr);
  context.reset(raw_context);

  for (auto hash_fn :
       {PhOnlineJitHashMulshrolate2RX, PhOnlineJitHashXorShiftMultiplyRX}) {
    PH_ONLINE_JIT_TABLE *cur_raw_table = nullptr;
    ASSERT_GE(PhOnlineJitCreateTable64(context.get(),
                                       hash_fn,
                                       keys.data(),
                                       static_cast<uint64_t>(keys.size()),
                                       &cur_raw_table),
              0);
    ASSERT_NE(cur_raw_table, nullptr);
    table.reset(cur_raw_table);

    auto result = PhOnlineJitCompileTableEx(context.get(),
                                            table.get(),
                                            PhOnlineJitBackendRawDogJit,
                                            1,
                                            PhOnlineJitMaxIsaAuto,
                                            nullptr,
                                            nullptr,
                                            nullptr);
    if (result < 0) {
      result = PhOnlineJitCompileTableEx(context.get(),
                                         table.get(),
                                         PhOnlineJitBackendLlvmJit,
                                         1,
                                         PhOnlineJitMaxIsaAuto,
                                         nullptr,
                                         nullptr,
                                         nullptr);
    }

#if defined(PH_HAS_RAWDOG_JIT) || defined(PH_HAS_LLVM)
    ASSERT_GE(result, 0);
#endif

    // Downsizing does not change the width accepted by the public API.
    uint32_t untouched = UINT32_MAX;
    EXPECT_EQ(PhOnlineJitIndex32(table.get(), static_cast<uint32_t>(keys[0]),
                                 &untouched), PH_E_NOT_IMPLEMENTED);
    EXPECT_EQ(untouched, UINT32_MAX);

    std::unordered_set<uint32_t> seen;
    seen.reserve(keys.size());

    for (auto key : keys) {
      uint32_t index = 0;
      ASSERT_GE(PhOnlineJitIndex64(table.get(), key, &index), 0);
      ASSERT_TRUE(seen.insert(index).second);
    }
  }
  (void)raw_table;
}

TEST(PerfectHashOnlineJitTests, CreateTable32AndIndex32) {
  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
      nullptr, &PhOnlineJitReleaseTable);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  PH_ONLINE_JIT_TABLE *raw_table = nullptr;
  std::vector<uint32_t> keys = {1, 3, 5, 7, 11, 13, 17, 19};

  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  ASSERT_NE(raw_context, nullptr);
  context.reset(raw_context);

  for (auto hash_fn :
       {PhOnlineJitHashMulshrolate2RX, PhOnlineJitHashXorShiftMultiplyRX}) {
    PH_ONLINE_JIT_TABLE *cur_raw_table = nullptr;
    ASSERT_GE(PhOnlineJitCreateTable32(context.get(),
                                       hash_fn,
                                       keys.data(),
                                       static_cast<uint64_t>(keys.size()),
                                       &cur_raw_table),
              0);
    ASSERT_NE(cur_raw_table, nullptr);
    table.reset(cur_raw_table);

    auto result = PhOnlineJitCompileTableEx(context.get(),
                                            table.get(),
                                            PhOnlineJitBackendRawDogJit,
                                            1,
                                            PhOnlineJitMaxIsaAuto,
                                            nullptr,
                                            nullptr,
                                            nullptr);
    if (result < 0) {
      result = PhOnlineJitCompileTableEx(context.get(),
                                         table.get(),
                                         PhOnlineJitBackendLlvmJit,
                                         1,
                                         PhOnlineJitMaxIsaAuto,
                                         nullptr,
                                         nullptr,
                                         nullptr);
    }
#if defined(PH_HAS_RAWDOG_JIT) || defined(PH_HAS_LLVM)
    ASSERT_GE(result, 0);
#else
    // With no JIT backend, retain coverage of the scalar index fallback.
    ASSERT_TRUE(result >= 0 || result == PH_E_LLVM_BACKEND_NOT_FOUND ||
                result == PH_E_NOT_IMPLEMENTED);
#endif

    std::unordered_set<uint32_t> seen;
    for (auto key : keys) {
      uint32_t index = 0;
      ASSERT_GE(PhOnlineJitIndex32(table.get(), key, &index), 0);
      ASSERT_TRUE(seen.insert(index).second);
    }
  }
  (void)raw_table;
}

TEST(PerfectHashOnlineJitTests, AutoBackendKeepsRawDogFailureLlvmCannotExplain) {
  const std::array<uint32_t, 8> keys = {1, 3, 5, 7, 11, 13, 17, 19};
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)> context(
      raw_context, &PhOnlineJitClose);
  PH_ONLINE_JIT_TABLE *raw_table = nullptr;
  ASSERT_GE(PhOnlineJitCreateTable32(context.get(), PhOnlineJitHashMultiplyShiftR,
                                     keys.data(), keys.size(), &raw_table), 0);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)> table(
      raw_table, &PhOnlineJitReleaseTable);

  // Answer for both backends until the real interface is restored below.
  PERFECT_HASH_ONLINE_VTBL scripted = *context->Online->Vtbl;
  scripted.CompileTable = ScriptedCompileTable;
  PPERFECT_HASH_ONLINE_VTBL real = context->Online->Vtbl;
  context->Online->Vtbl = &scripted;

  PH_ONLINE_JIT_BACKEND backend = PhOnlineJitBackendAuto;
  auto compile = [&](HRESULT rawdog, HRESULT llvm) {
    scripted_rawdog_result = rawdog;
    scripted_llvm_result = llvm;
    scripted_llvm_compiles = 0;
    backend = PhOnlineJitBackendAuto;
    return PhOnlineJitCompileTableEx(context.get(), table.get(),
                                     PhOnlineJitBackendAuto, 8,
                                     PhOnlineJitMaxIsaAuto, nullptr, &backend, nullptr);
  };

  // RawDog has no routine for the request, so the absent plugin is the reason.
  EXPECT_EQ(compile(PH_E_NOT_IMPLEMENTED, PH_E_LLVM_BACKEND_NOT_FOUND),
            PH_E_LLVM_BACKEND_NOT_FOUND);

  // RawDog failed outright. An absent plugin, or one with no routine for the
  // request, does not explain that.
  EXPECT_EQ(compile(PH_E_SYSTEM_CALL_FAILED, PH_E_LLVM_BACKEND_NOT_FOUND),
            PH_E_SYSTEM_CALL_FAILED);
  EXPECT_EQ(scripted_llvm_compiles, 1);
  EXPECT_EQ(compile(PH_E_SYSTEM_CALL_FAILED, PH_E_NOT_IMPLEMENTED),
            PH_E_SYSTEM_CALL_FAILED);

  // LLVM still serves the request when it can, and reports its own failures.
  EXPECT_EQ(compile(PH_E_SYSTEM_CALL_FAILED, S_OK), S_OK);
  EXPECT_EQ(backend, PhOnlineJitBackendLlvmJit);
  EXPECT_EQ(compile(PH_E_SYSTEM_CALL_FAILED, E_OUTOFMEMORY), E_OUTOFMEMORY);

  // Contention ends the attempt before LLVM is tried.
  EXPECT_EQ(compile(PH_E_TABLE_LOCKED, S_OK), PH_E_TABLE_LOCKED);
  EXPECT_EQ(scripted_llvm_compiles, 0);

  context->Online->Vtbl = real;
}

TEST(PerfectHashOnlineJitTests, Index64On32BitTableIsNotImplemented) {
  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
      nullptr, &PhOnlineJitReleaseTable);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  PH_ONLINE_JIT_TABLE *raw_table = nullptr;
  std::vector<uint32_t> keys = {1, 3, 5, 7, 11, 13, 17, 19};
  uint32_t index = 0;

  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);
  ASSERT_GE(PhOnlineJitCreateTable32(context.get(),
                                     PhOnlineJitHashXorShiftMultiplyRX,
                                     keys.data(),
                                     static_cast<uint64_t>(keys.size()),
                                     &raw_table),
            0);
  table.reset(raw_table);

  ASSERT_EQ(PhOnlineJitIndex64(table.get(), 1ULL, &index), PH_E_NOT_IMPLEMENTED);
}

TEST(PerfectHashOnlineJitTests, ConstantOnesAndCriticalPositions64) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  for (bool preserve : {false, true}) {
    for (bool critical : {false, true}) {
      std::vector<uint64_t> keys;
      for (uint64_t i = 0; i != 256; ++i) {
        keys.push_back(critical ? (i << 56) | (Mix64(i) >> 8)
                                : (UINT64_MAX << 8) | i);
      }
      if (preserve) {
        std::reverse(keys.begin(), keys.end());
      }
      PH_ONLINE_JIT_TABLE *created = nullptr;
      auto flags = preserve ? Modes.Preserve : Modes.Sorted;
      flags.Bipartite = critical;
      ASSERT_EQ(PhOnlineJitCreateTable64Ex(
          raw, PhOnlineJitHashMultiplyShiftRX, keys.data(), keys.size(),
          &flags, &created), S_OK);
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
          table(created, &PhOnlineJitReleaseTable);
      PH_ONLINE_JIT_TABLE_INFO info{};
      ASSERT_EQ(PhOnlineJitGetTableInfo(created, &info), S_OK);
      EXPECT_EQ(info.DownsizeBitmap, critical ? 0xffULL << 56 : 0x1ffULL);
      if (!critical) {
        auto result = PhOnlineJitCompileTable(raw, created,
            PhOnlineJitBackendLlvmJit, 1, PhOnlineJitMaxIsaAuto);
        if (result != PH_E_LLVM_BACKEND_NOT_FOUND) {
          ASSERT_GE(result, 0);
        }
      }
      for (uint32_t i = 0; i != keys.size(); ++i) {
        uint32_t slot;
        ASSERT_EQ(PhOnlineJitFind64(created, keys[i], keys.data(), &slot), S_OK);
        EXPECT_EQ(slot, i);
        ASSERT_EQ(PhOnlineJitFind64(created, keys[i] ^ (1ULL << 33),
                                    keys.data(), &slot), S_OK);
        EXPECT_EQ(slot, UINT32_MAX);
      }
    }
  }
}

TEST(PerfectHashOnlineJitTests, WideGuardBeforeGapFilling) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  const uint32_t seeds[] = {0x55555555u, 0x33333333u};
  ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, seeds, 2), S_OK);
  for (unsigned width : {32u, 33u}) {
    const uint64_t prefix = 1ULL << width;
    const uint64_t keys[] = {prefix, prefix | 3, prefix | (prefix - 1)};
    PH_ONLINE_JIT_TABLE *created = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable64(raw, PhOnlineJitHashMultiplyShiftRX,
                                       keys, 3, &created), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(created, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_TABLE_INFO info{};
    ASSERT_EQ(PhOnlineJitGetTableInfo(created, &info), S_OK);
    EXPECT_NE(info.DownsizeBitmap & prefix, 0u);
    auto result = PhOnlineJitCompileTable(raw, created,
        PhOnlineJitBackendLlvmJit, 1, PhOnlineJitMaxIsaAuto);
    if (result != PH_E_LLVM_BACKEND_NOT_FOUND) {
      ASSERT_GE(result, 0);
    }
    for (uint32_t i = 0; i < 3; ++i) {
      uint32_t slot;
      ASSERT_EQ(PhOnlineJitFind64(created, keys[i], keys, &slot), S_OK);
      EXPECT_EQ(slot, i);
    }
  }
}

TEST(PerfectHashOnlineJitTests, WideNonMinimumHighBit) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  const uint32_t seeds[] = {0x55555555u, 0x33333333u};
  ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, seeds, 2), S_OK);
  const uint64_t prefix = 1ULL << 32;
  for (bool required : {false, true}) {
    std::vector<uint64_t> keys{prefix | 1};
    if (required) {
      ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, nullptr, 0), S_OK);
      keys.push_back(prefix | 2);
      keys.push_back(prefix | 3);
      for (unsigned bit = 2; bit < 32; ++bit) {
        keys.push_back(prefix | (1ULL << bit));
      }
    } else {
      keys.push_back(prefix | 0x7ffffffe);
      keys.push_back(prefix | 0x80000000);
    }
    PH_ONLINE_JIT_TABLE *created = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable64(raw, PhOnlineJitHashMultiplyShiftRX,
        keys.data(), keys.size(), &created), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(created, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR graph{};
    graph.SizeOfStruct = sizeof(graph);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(created, &graph), S_OK);
    // No pinned pair remains on the full-width case. The solver can
    // draw an even multiplier to avoid the high-bit self-loop.
    EXPECT_FALSE(graph.Flags.Bipartite);
    for (uint32_t i = 0; i < keys.size(); ++i) {
      uint32_t slot;
      ASSERT_EQ(PhOnlineJitFind64(created, keys[i], keys.data(), &slot), S_OK);
      EXPECT_EQ(slot, i);
    }
  }
}

TEST(PerfectHashOnlineJitTests, WideOddMultiplierCycles) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  const uint32_t seeds[] = {0xb8672f8du, 0xeebc1449u};
  ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, seeds, 2), S_OK);

  // Force 32 critical positions. Include an entire class of 2, 4 or
  // 8 words permuted by any odd multiplier, without zero or bit 31 alone.
  constexpr uint64_t prefix = 1ULL << 32;
  for (unsigned bits : {2u, 3u, 4u}) {
    std::vector<uint64_t> keys{prefix | 1, prefix | 2, prefix | 3};
    for (unsigned bit = 2; bit < 32 - bits; ++bit) {
      keys.push_back(prefix | (1ULL << bit));
    }
    for (unsigned i = 1; i < (1u << bits); i += 2) {
      keys.push_back(prefix | (uint64_t{i} << (32 - bits)));
    }
    PH_ONLINE_JIT_TABLE *created = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable64Ex(raw, PhOnlineJitHashMultiplyShiftRX,
        keys.data(), keys.size(), nullptr,
        &created), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(created, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR graph{};
    graph.SizeOfStruct = sizeof(graph);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(created, &graph), S_OK);
    EXPECT_EQ(graph.Info.DownsizeBitmap, UINT32_MAX);
    EXPECT_TRUE(graph.Flags.Bipartite);
    for (uint32_t i = 0; i < keys.size(); ++i) {
      uint32_t slot;
      ASSERT_EQ(PhOnlineJitFind64(created, keys[i], keys.data(), &slot), S_OK);
      EXPECT_EQ(slot, i);
    }
  }
}

TEST(PerfectHashOnlineJitTests, WidePinnedGraphChoice) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  constexpr uint64_t prefix = 1ULL << 32;
  auto solve = [&](const std::vector<uint64_t>& keys,
                   PH_ONLINE_JIT_HASH_FUNCTION hash,
                   const std::vector<uint32_t>& seeds, bool expected,
                   PCPH_ONLINE_JIT_CREATE_FLAGS requested = nullptr) {
    SCOPED_TRACE(::testing::Message() << "hash " << int(hash)
                 << ", seeds " << ::testing::PrintToString(seeds));
    ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, seeds.data(),
                                        static_cast<uint32_t>(seeds.size())),
              S_OK);
    PH_ONLINE_JIT_TABLE *created = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable64Ex(raw, hash, keys.data(), keys.size(),
        requested, &created),
        S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(created, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR graph{};
    graph.SizeOfStruct = sizeof(graph);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(created, &graph), S_OK);
    EXPECT_EQ(graph.Flags.Bipartite, expected);
    for (uint32_t i = 0; i < keys.size(); ++i) {
      uint32_t slot;
      ASSERT_EQ(PhOnlineJitFind64(created, keys[i], keys.data(), &slot), S_OK);
      EXPECT_EQ(slot, i);
    }
  };

  // Changing one pinned even multiplier can change which graph peels.
  std::vector<uint64_t> keys{prefix | 1, prefix | 2, prefix | 3};
  for (unsigned bit = 2; bit <= 30; ++bit) {
    keys.push_back(prefix | (1ULL << bit));
  }
  keys.push_back(prefix | 0xc0000000u);
  solve(keys, PhOnlineJitHashMultiplyShiftRX, {0xb8672f8d, 0xeebc1456}, 0);
  constexpr bool split = true;
  // A nonzero byte whose low five bits are zero pins x ^ (x >> 0).
  // Both legs collapse even when no multiplier is pinned.
  solve({UINT64_MAX}, PhOnlineJitHashXorShiftMultiplyRX,
        {0, 0, 0x00202000}, split);
  solve({UINT64_MAX}, PhOnlineJitHashMultiplyXorShiftMultiplyRX,
        {0, 0, 0x00202000}, split);
  // With a free XOR count, every possible product still shifts to zero.
  solve({UINT64_MAX}, PhOnlineJitHashXorShiftMultiplyRX,
        {1, 0, 0x00200000}, split);
  solve({UINT64_MAX}, PhOnlineJitHashXorShiftMultiplyRX,
        {0, 1, 0x00002000}, split);
  solve({UINT64_MAX}, PhOnlineJitHashMultiplyXorShiftMultiplyRX,
        {1, 0, 0x00200000, 1, 0}, split);
  // Nonzero counts escape the loop for this multiplier.
  solve({UINT64_MAX}, PhOnlineJitHashXorShiftMultiplyRX,
        {0x80000000, 0, 0x00200000}, 0);
  // One erased leg also loops if the other product shifts to zero.
  solve({UINT64_MAX}, PhOnlineJitHashXorShiftMultiplyRX,
        {0, 1, 0x00012000}, split);
  solve({UINT64_MAX}, PhOnlineJitHashMultiplyXorShiftMultiplyRX,
        {1, 0, 0x00200100, 1, 0}, split);
  solve(keys, PhOnlineJitHashMultiplyShiftRX,
        {0xb8672f8d, 0xeebc148c}, split, &Modes.Split);
  solve(keys, PhOnlineJitHashMultiplyShiftRX,
        {0xb8672f8d, 0xeebc148c, 0x1a}, split);
  solve(keys, PhOnlineJitHashMultiplyShiftRX,
        {0xb8672f8d, 0xeebc1456, 0x19}, 0);
  solve(keys, PhOnlineJitHashMultiplyShiftR,
        {0xb8672f8d, 0xeebc1449, 0x1a1a}, split);
  solve(keys, PhOnlineJitHashMultiplyShiftR,
        {0xb8672f8d, 0xeebc1449, 0x191a}, 0);
  solve(keys, PhOnlineJitHashMulshrolate2RX,
        {0xb8672f8d, 0xeebc1449, 0x010100}, split);
  solve(keys, PhOnlineJitHashMulshrolate2RX,
        {0xb8672f8f, 0xeebc1453, 0x040100}, 0);

  // Two zero rotations reduce each leg to one product. Different
  // odd second multipliers still permute the complete two-word class.
  solve(keys, PhOnlineJitHashMulshrolate4RX,
        {0xb8672f8d, 0xeebc1449, 0x202000, 1, 3}, split);

  // All 32 positions are critical and all low six-bit residues are
  // distinct. Each of these split graphs uses the residues as vertices.
  keys.clear();
  for (unsigned word : {1u, 2u, 3u, 4u, 8u, 16u, 32u}) {
    keys.push_back(prefix | word);
  }
  unsigned residue = 5;
  for (unsigned bit = 6; bit <= 30; ++bit) {
    if (residue == 8 || residue == 16 || residue == 32) {
      ++residue;
    }
    keys.push_back(prefix | (1ULL << bit) | residue++);
  }
  keys.push_back(prefix | 0x80000000u);
  solve(keys, PhOnlineJitHashMultiplyShiftR, {1, 1, 0x2020}, split);
  solve(keys, PhOnlineJitHashMultiplyShiftR, {2, 2, 0x0101}, split);
  solve(keys, PhOnlineJitHashMultiplyShiftR, {2, 2, 1}, split);
  // With no rotation, either even multiplier zeros the high-bit key.
  // The first multiplier on one leg is free in each of these cases.
  solve(keys, PhOnlineJitHashMulshrolate4RX,
        {0, 0x02000000, 0x00202000, 2, 2}, split);
  solve(keys, PhOnlineJitHashMulshrolate4RX,
        {0x02000000, 0, 0x00202000, 2, 2}, split);
  solve(keys, PhOnlineJitHashMulshrolate4RX, {1, 1, 0x060600, 1, 1}, split);

  solve(keys, PhOnlineJitHashMulshrolate4RX,
        {1, 1, 0x060600, 1, 0x80000001}, split);
  solve(keys, PhOnlineJitHashMulshrolate4RX, {1, 1, 0x06061a, 1, 129}, split);
  solve(keys, PhOnlineJitHashMulshrolate4RX, {1, 1, 0x06061a, 1, 128}, split);

  // The transformed words occupy different slots under this multiplier.
  constexpr uint32_t m = 0xe68be81du;
  solve(keys, PhOnlineJitHashXorShiftMultiplyRX, {m, m, 0x080800}, split);
  solve(keys, PhOnlineJitHashMultiplyXorShiftMultiplyRX,
        {1, 1, 0x080800, m, m}, split);
  solve(keys, PhOnlineJitHashXorShiftMultiplyRX, {m, 0x33333335, 0x070800}, 0);
  solve(keys, PhOnlineJitHashMultiplyXorShiftMultiplyRX,
        {1, 1, 0x070800, m, 0x33333335}, 0);

  // Constant ones are stripped. An individual word can still force
  // a self-loop without any complete trailing-zero class.
  solve({0xffffffff00000001ULL, 0xffffffff7ffffffeULL},
        PhOnlineJitHashMultiplyShiftR, {1, 0x80000001, 0x2020}, split);

  // And graphs always drop at least one bit, even if the effective
  // user shift is zero. Each split graph has two distinct edges.
  const std::vector<uint64_t> pair{
      0xffffffff00000001ULL, 0xffffffff00000002ULL};
  solve(pair, PhOnlineJitHashMultiplyShiftRX,
        {0x20000001, 0x20000000, 0x20}, split);
  solve(pair, PhOnlineJitHashMultiplyShiftRX, {0x40000002, 0x40000003}, split);
  solve(pair, PhOnlineJitHashMultiplyShiftR, {1, 0x80000001, 0x2020}, split);
  // One XOR leg is always zero. Key 2 also zeros the other product
  // before either unpinned final multiplier is applied.
  solve(pair, PhOnlineJitHashMultiplyXorShiftMultiplyRX,
        {0x80000000, 0x80000000, 0x00012000}, split);
  solve(pair, PhOnlineJitHashMultiplyXorShiftMultiplyRX,
        {0x80000000, 0, 0x00200100}, split);
  // The low bits differentiate these products only on larger graphs.
  solve(pair, PhOnlineJitHashMultiplyShiftRX, {0x40000002, 0x40000007}, split);

  // MultiplyShiftR can break the cycle with different shift counts.
  keys.clear();
  for (unsigned bit = 1; bit <= 6; ++bit) {
    keys.push_back(prefix | (1ULL << bit));
    keys.push_back(prefix | (3ULL << (bit - 1)));
  }
  for (unsigned bit = 7; bit <= 30; ++bit) {
    keys.push_back(prefix | (1ULL << bit) | (bit + 93));
  }
  keys.push_back(prefix | 0x80000000u);
  solve(keys, PhOnlineJitHashMultiplyShiftR, {1, 1, 31u << 8}, 0);
}

TEST(PerfectHashOnlineJitTests, WideGuardWith31CriticalBits) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  for (bool high : {false, true}) {
    // An additional constant bit can safely occupy projected bit zero.
    // A guard above all 31 critical bits would instead yield 0x80000000.
    const uint64_t prefix = 0xffffffff00000000ULL | (high ? 0u : 1u);
    std::vector<uint64_t> keys{prefix};
    for (unsigned i = 0; i < 31; ++i) {
      keys.push_back(prefix | (1ULL << (i + (high ? 0 : 1))));
    }
    PH_ONLINE_JIT_TABLE *created = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable64(raw, PhOnlineJitHashMultiplyShiftRX,
        keys.data(), keys.size(), &created), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(created, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR graph{};
    graph.SizeOfStruct = sizeof(graph);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(created, &graph), S_OK);
    EXPECT_EQ(graph.Info.DownsizeBitmap, high ? 0x7fffffffu : UINT32_MAX);
    EXPECT_EQ(graph.Flags.Bipartite, high);
    for (uint32_t i = 0; i < keys.size(); ++i) {
      uint32_t slot;
      ASSERT_EQ(PhOnlineJitFind64(created, keys[i], keys.data(), &slot), S_OK);
      EXPECT_EQ(slot, i);
    }
  }
}

TEST(PerfectHashOnlineJitTests, WideSingletonKeepsOneBit) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  constexpr uint64_t key = UINT64_MAX;
  PH_ONLINE_JIT_TABLE *created = nullptr;
  ASSERT_EQ(PhOnlineJitCreateTable64(raw, PhOnlineJitHashMultiplyShiftRX,
                                     &key, 1, &created), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      table(created, &PhOnlineJitReleaseTable);
  PH_ONLINE_JIT_TABLE_INFO info{};
  ASSERT_EQ(PhOnlineJitGetTableInfo(created, &info), S_OK);
  EXPECT_EQ(info.DownsizeBitmap, 1u);
  uint32_t slot;
  ASSERT_EQ(PhOnlineJitFind64(created, key, &key, &slot), S_OK);
  EXPECT_EQ(slot, 0u);
  ASSERT_EQ(PhOnlineJitFind64(created, 0, &key, &slot), S_OK);
  EXPECT_EQ(slot, UINT32_MAX);
  ASSERT_EQ(PhOnlineJitFind64(created, key ^ 2, &key, &slot), S_OK);
  EXPECT_EQ(slot, UINT32_MAX);
}

TEST(PerfectHashOnlineJitTests, CriticalRunJoiningAndTickerKeys) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  for (bool ticker : {false, true}) {
    std::vector<uint64_t> keys;
    for (uint64_t i = 0; i != 256; ++i) {
      // Two critical nibbles with an eight-bit gap and a noisy suffix.
      uint64_t key = ((i >> 4) << 60) | ((i & 15) << 48) | (Mix64(i) >> 16);
      if (ticker) {
        key = 0;
        for (unsigned j = 0; j < 8; ++j) {
          key = (key << 8) | ('A' + ((i * (2 * j + 1) + i / 26 + j) % 26));
        }
      }
      keys.push_back(key);
    }
    std::sort(keys.begin(), keys.end());
    ASSERT_EQ(std::adjacent_find(keys.begin(), keys.end()), keys.end());
    PH_ONLINE_JIT_TABLE *created = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable64Ex(raw, PhOnlineJitHashMultiplyShiftRX,
        keys.data(), keys.size(), &Modes.Split,
        &created), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(created, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_TABLE_INFO info{};
    ASSERT_EQ(PhOnlineJitGetTableInfo(created, &info), S_OK);
    if (!ticker) {
      EXPECT_EQ(info.DownsizeBitmap, 0xffffULL << 48);
    }
    for (uint32_t i = 0; i < keys.size(); ++i) {
      uint32_t slot;
      ASSERT_EQ(PhOnlineJitFind64(created, keys[i], keys.data(), &slot), S_OK);
      ASSERT_EQ(slot, i);
    }
  }
}

TEST(PerfectHashOnlineJitTests, WideKeyMembership) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);

  std::vector<PH_KEY128> ipv6, random, uuid4, uuid7, one_hot{{0, 0}};
  for (uint64_t i = 0; i != 259; ++i) {
    const uint64_t lo = Mix64(i);
    const uint64_t hi = Mix64(i + 300);
    ipv6.push_back({0xffffffff00000000ULL | i, 0x20010db800000000ULL});
    random.push_back({lo, hi});
    uuid4.push_back({(lo >> 2) | (2ULL << 62),
                     (hi & ~0xf000ULL) | 0x4000ULL});
    uuid7.push_back({(lo >> 2) | (2ULL << 62),
                     (i << 16) | 0x7000ULL | (hi & 0xfffULL)});
  }
  for (unsigned bit = 0; bit < 64; ++bit) {
    one_hot.push_back({1ULL << bit, 0});
    one_hot.push_back({0, 1ULL << bit});
  }
  for (auto *family : {&ipv6, &random, &uuid4, &uuid7, &one_hot}) {
    auto keys = *family;
    std::reverse(keys.begin(), keys.end());
    for (bool pilot : {false, true}) {
      PH_ONLINE_JIT_TABLE *created = nullptr;
      auto flags = pilot ? Modes.Pilot : Modes.Preserve;
      if (pilot && family == &one_hot) {
        std::sort(keys.begin(), keys.end(), [](PH_KEY128 a, PH_KEY128 b) {
          return a.High == b.High ? a.Low < b.Low : a.High < b.High;
        });
        flags.KeysAreSorted = 1;
      }
      ASSERT_EQ(PhOnlineJitCreateTable128Ex(
          raw, PhOnlineJitHashMultiplyShiftRX, keys.data(), keys.size(),
          &flags, &created), S_OK);
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
          table(created, &PhOnlineJitReleaseTable);
      PH_DOWNSIZE_PLAN128 plan{};
      EXPECT_EQ(PhOnlineJitLookupExact32(created, nullptr, 0, nullptr, nullptr),
                PH_E_NOT_IMPLEMENTED);
      EXPECT_EQ(PhOnlineJitLookupExact64(created, nullptr, 0, nullptr, nullptr),
                PH_E_NOT_IMPLEMENTED);
      std::vector<PH_ONLINE_JIT_ENTRY64> prepared(keys.size());
      EXPECT_EQ(PhOnlineJitPrepareExactEntries(created, keys.data(), keys.size(),
                                               sizeof(uint64_t), prepared.data()),
                PH_E_NOT_IMPLEMENTED);
      ASSERT_EQ(PhOnlineJitGetDownsizePlan128(created, &plan), S_OK);
      ASSERT_EQ(plan.OutputBits, pilot ? 64u : 32u);
      if (family == &one_hot) {
        EXPECT_NE(plan.Seed, 0u);
      } else if (family == &ipv6) {
        EXPECT_EQ(plan.Mask.Low, 511u);
        EXPECT_EQ(plan.Mask.High, 0u);
      }
      std::vector<PH_KEY128> probes = keys;
      // Each mutation targets a discarded position in one limb.
      if (!plan.Seed) {
        for (auto key : keys) {
          if (~plan.Mask.Low) {
            probes.push_back({key.Low ^ (~plan.Mask.Low & (plan.Mask.Low + 1)),
                              key.High});
          }
          if (~plan.Mask.High) {
            probes.push_back({key.Low, key.High ^
                              (~plan.Mask.High & (plan.Mask.High + 1))});
          }
        }
      }
      probes.push_back({UINT64_MAX, UINT64_MAX});
      int passes = 2;
#ifdef PH_HAS_RAWDOG_JIT
      if (pilot && SupportsPilotD32(PhOnlineJitMaxIsaAuto)) {
        ++passes;
      }
#endif
      for (int pass = 0; pass != passes; ++pass) {
#ifdef PH_HAS_RAWDOG_JIT
        if (pass == 2) {
          ASSERT_EQ(PhOnlineJitCompileTableEx(
              raw, created, PhOnlineJitBackendRawDogJit, 16,
              PhOnlineJitMaxIsaAuto,
              &Modes.Deep,
              nullptr, nullptr), S_OK);
        } else if (pass) {
          ASSERT_EQ(PhOnlineJitCompileTable(raw, created,
              PhOnlineJitBackendRawDogJit, 1, PhOnlineJitMaxIsaAuto), S_OK);
        }
#endif
        std::vector<uint32_t> slots(probes.size() + 1, 0xcafeu);
        ASSERT_EQ(PhOnlineJitFind128Batch(created, probes.data(), probes.size(),
                                          slots.data()), S_OK);
        EXPECT_EQ(slots.back(), 0xcafeu);
        std::vector<uint32_t> members(keys.size());
        ASSERT_EQ(PhOnlineJitIndex128Batch(created, keys.data(), keys.size(),
                                           members.data()), S_OK);
        EXPECT_TRUE(std::equal(members.begin(), members.end(), slots.begin()));
        std::unordered_set<uint32_t> seen;
        for (size_t i = 0; i != probes.size(); ++i) {
          uint32_t slot;
          ASSERT_EQ(PhOnlineJitFind128(created, probes[i], &slot), S_OK);
          ASSERT_EQ(slot, slots[i]);
          if (i >= keys.size()) {
            ASSERT_EQ(slot, UINT32_MAX);
          } else {
            uint32_t Member = UINT32_MAX;
            ASSERT_EQ(PhOnlineJitIndex128(created, probes[i], &Member), S_OK);
            EXPECT_EQ(Member, members[i]);
            EXPECT_LT(slot, keys.size());
            EXPECT_TRUE(seen.insert(slot).second);
            if (!pilot) {
              EXPECT_EQ(slot, i);
            }
          }
        }
      }
    }
  }
}

TEST(PerfectHashOnlineJitTests, WidePilotSpeculativeProjection) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  constexpr auto hash = PhOnlineJitHashMultiplyShiftRX;
  for (bool fold : {false, true}) {
    SCOPED_TRACE(fold);
    const auto seed = fold ? 0x9e3779b97f4a7c15ULL : 0ULL;
    // This key projects to the same word as {1, 0} in the requested mode.
    const PH_KEY128 alias{1 ^ seed, 1};
    std::vector<PH_KEY128> keys;
    for (uint64_t i = 1; i <= 129; ++i) {
      keys.push_back({i, 0});
    }
    keys.push_back({0, 1});  // Sorted by (High, Low), but not by Low.
    auto flags = Modes.Pilot;
    flags.PilotTryLow64 = !fold;
    flags.PilotTryFold = fold;
    for (bool collision : {false, true}) {
      SCOPED_TRACE(collision);
      if (collision) {
        keys.push_back(alias);
      }
      auto input = keys;
      // Put {0, 1} first. For the successful low projection the projected
      // words are now sorted even though the original pairs are not.
      std::rotate(input.begin(), input.begin() + 129, input.end());
      PH_ONLINE_JIT_TABLE *created = nullptr;
      auto sorted = flags;
      sorted.KeysAreSorted = 1;
      ASSERT_EQ(PhOnlineJitCreateTable128Ex(raw, hash, input.data(),
          input.size(), &sorted, &created), PH_E_KEYS_NOT_SORTED);
      ASSERT_EQ(created, nullptr);

      auto sort = flags;
      sort.SortKeys = 1;
      for (auto order : {flags, sorted, sort}) {
        SCOPED_TRACE(FlagWord(order));
        const auto &source = order.KeysAreSorted ? keys : input;
        ASSERT_EQ(PhOnlineJitCreateTable128Ex(raw, hash, source.data(),
            source.size(), &order, &created), S_OK);
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
            table(created, &PhOnlineJitReleaseTable);
        PH_DOWNSIZE_PLAN128 plan{};
        ASSERT_EQ(PhOnlineJitGetDownsizePlan128(created, &plan), S_OK);
        ASSERT_EQ(plan.OutputBits, 64u);
        if (collision) {
          PH_DOWNSIZE_PLAN128 stock{};
          ASSERT_EQ(PhDownsizeKeys128(raw, keys.data(), keys.size(), 64,
                                     &stock, nullptr), S_OK);
          EXPECT_EQ(plan.Mask.Low, stock.Mask.Low);
          EXPECT_EQ(plan.Mask.High, stock.Mask.High);
          EXPECT_EQ(plan.LowBits, stock.LowBits);
          EXPECT_EQ(plan.Seed, stock.Seed);
        } else {
          EXPECT_EQ(plan.Mask.Low, UINT64_MAX);
          EXPECT_EQ(plan.Mask.High, 0u);
          EXPECT_EQ(plan.LowBits, 64u);
          EXPECT_EQ(plan.Seed, seed);
        }

        auto probes = keys;
        // The fallback mask discards bit 1 of High.
        probes.push_back(collision ? PH_KEY128{1, 2} : alias);
        auto verify = [&] {
          std::vector<uint32_t> slots(probes.size());
          ASSERT_EQ(PhOnlineJitFind128Batch(created, probes.data(),
              probes.size(), slots.data()), S_OK);
          EXPECT_EQ(slots.back(), UINT32_MAX);
          // The unchecked API only promises slots for members.
          uint32_t AliasSlot = 0;
          ASSERT_EQ(PhOnlineJitFind128(created, probes.back(), &AliasSlot),
                    S_OK);
          EXPECT_EQ(AliasSlot, UINT32_MAX);
          std::unordered_set<uint32_t> seen;
          for (size_t i = 0; i < keys.size(); ++i) {
            uint32_t Member = UINT32_MAX;
            ASSERT_EQ(PhOnlineJitIndex128(created, keys[i], &Member), S_OK);
            EXPECT_EQ(Member, slots[i]);
            ASSERT_LT(slots[i], keys.size());
            EXPECT_TRUE(seen.insert(slots[i]).second);
            if (!collision) {
              const auto word = keys[i].Low ^ (keys[i].High * seed);
              uint32_t slot;
              ASSERT_EQ(PhOnlineJitIndex64(created, word, &slot), S_OK);
              EXPECT_EQ(slots[i], slot);
            }
          }
        };
        ASSERT_NO_FATAL_FAILURE(verify());
#ifdef PH_HAS_RAWDOG_JIT
        ASSERT_EQ(PhOnlineJitCompileTable(raw, created,
            PhOnlineJitBackendRawDogJit, 1, PhOnlineJitMaxIsaAuto), S_OK);
        ASSERT_NO_FATAL_FAILURE(verify());
#endif
      }
    }
    keys.push_back(keys.front());
    PH_ONLINE_JIT_TABLE *out = nullptr;
    EXPECT_EQ(PhOnlineJitCreateTable128Ex(raw, hash, keys.data(), keys.size(),
        &flags, &out), PH_E_DUPLICATE_KEYS_DETECTED);
    EXPECT_EQ(out, nullptr);
  }
}

TEST(PerfectHashOnlineJitTests, WidePilotRepeatedLowWords) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 4), S_OK);

  // All first-attempt words land in one part. Pilot must still report
  // duplicates so the wrapper can retry using the varying high words.
  std::vector<PH_KEY128> keys(100000);
  for (size_t i = 0; i < keys.size(); ++i) {
    keys[i] = {7, i};
  }
  auto flags = Modes.Pilot;
  flags.PilotTryLow64 = 1;
  PH_ONLINE_JIT_TABLE *created = nullptr;
  ASSERT_EQ(PhOnlineJitCreateTable128Ex(raw, PhOnlineJitHashMultiplyShiftRX,
      keys.data(), keys.size(), &flags, &created), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      table(created, &PhOnlineJitReleaseTable);
  PH_DOWNSIZE_PLAN128 plan{};
  ASSERT_EQ(PhOnlineJitGetDownsizePlan128(created, &plan), S_OK);
  EXPECT_EQ(plan.Mask.Low, 0u);
  EXPECT_NE(plan.Mask.High, 0u);
  EXPECT_EQ(plan.Seed, 0u);

  std::vector<uint32_t> slots(keys.size());
  ASSERT_EQ(PhOnlineJitFind128Batch(created, keys.data(), keys.size(),
                                   slots.data()), S_OK);
  std::vector<bool> seen(keys.size());
  for (auto slot : slots) {
    ASSERT_LT(slot, keys.size());
    ASSERT_FALSE(seen[slot]);
    seen[slot] = true;
  }
}

TEST(PerfectHashOnlineJitTests, WideSortedReversedWindow) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  // The 33 critical positions exceed 32 bits. The unique low words
  // give a valid projection whose order is the reverse of the input.
  std::vector<PH_KEY128> keys;
  for (unsigned i = 0; i < 34; ++i) {
    keys.push_back({33u - i, 1ULL << i});
  }
  for (auto flags : {Modes.Sorted, Modes.Sort, Modes.Plain}) {
    auto input = keys;
    if (!flags.KeysAreSorted) {
      std::rotate(input.begin(), input.begin() + 9, input.end());
    }
    PH_ONLINE_JIT_TABLE *created = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable128Ex(raw, PhOnlineJitHashMultiplyShiftRX,
        input.data(), input.size(), &flags, &created), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(created, &PhOnlineJitReleaseTable);
    for (uint32_t i = 0; i < keys.size(); ++i) {
      uint32_t slot;
      ASSERT_EQ(PhOnlineJitFind128(created, keys[i], &slot), S_OK);
      EXPECT_EQ(slot, i);
    }
  }
}

TEST(PerfectHashOnlineJitTests, WideProjectionBoundaries) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  PH_DOWNSIZE_PLAN128 plan{};
  const PH_KEY128 keys[] = {{UINT64_MAX, 42}, {0, 42}, {UINT64_MAX, 42}};
  uint64_t values[2]{};
  ASSERT_EQ(PhDownsizeKeys128(raw, keys, 2, 64, &plan, values), S_OK);
  EXPECT_EQ(plan.LowBits, 64u);
  EXPECT_EQ(values[0], UINT64_MAX);
  EXPECT_EQ(values[1], 0u);

  const PH_KEY128 unsorted[] = {{8, 2}, {0, 0}, {8, 0}};
  uint32_t narrow[4] = {0, 0, 0, 0xabcdef01u};
  ASSERT_EQ(PhDownsizeKeys128(raw, unsorted, 3, 32, &plan, narrow), S_OK);
  EXPECT_EQ(narrow[0], 3u);
  EXPECT_EQ(narrow[1], 0u);
  EXPECT_EQ(narrow[2], 1u);
  EXPECT_EQ(narrow[3], 0xabcdef01u);

  EXPECT_EQ(PhDownsizeKeys128(raw, keys, 1, 32, &plan, nullptr), S_OK);
  EXPECT_EQ(plan.LowBits, 0u);
  EXPECT_EQ(PhDownsizeKeys128(raw, keys, 3, 32, &plan, nullptr),
            PH_E_DUPLICATE_KEYS_DETECTED);
  EXPECT_EQ(PhDownsizeKeys128(raw, keys, 2, 48, &plan, nullptr), E_INVALIDARG);
  EXPECT_EQ(PhDownsizeKeys128(raw, keys, UINT64_MAX, 32, &plan, nullptr),
            E_INVALIDARG);
  PH_ONLINE_JIT_TABLE *out = nullptr;
  if (SIZE_MAX / sizeof(PH_KEY128) > 2000000000u) {
    EXPECT_EQ(PhOnlineJitCreateTable128(raw, PhOnlineJitHashMultiplyShiftRX,
                                         keys, 2000000001u, &out),
              PH_E_TOO_MANY_KEYS);
    EXPECT_EQ(out, nullptr);
    EXPECT_EQ(PhOnlineJitCreateTable128(raw, PhOnlineJitHashMultiplyShiftRX,
                                         keys, (1ULL << 30) + 1, &out),
              PH_E_TOO_MANY_VERTICES);
    EXPECT_EQ(out, nullptr);
  }
  PH_ONLINE_JIT_CREATE_FLAGS unused{0x80000000u}, low{}, fold{};
  low.PilotTryLow64 = 1;
  fold.PilotTryFold = 1;
  auto both = Modes.Pilot;
  both.PilotTryLow64 = 1;
  both.PilotTryFold = 1;
  auto split = Modes.Pilot;
  split.Bipartite = 1;
  auto preserve = Modes.Preserve;
  preserve.SortKeys = 1;
  for (auto flags : {unused, low, fold, both, split, preserve}) {
    EXPECT_EQ(PhOnlineJitCreateTable128Ex(raw, PhOnlineJitHashMultiplyShiftRX,
        keys, 3, &flags, &out), E_INVALIDARG);
    EXPECT_EQ(out, nullptr);
  }
  for (auto flags : {low, fold}) {
    flags.CompactPilot = 1;
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(raw, PhOnlineJitHashMultiplyShiftRX,
        narrow, 3, &flags, &out), E_INVALIDARG);
    EXPECT_EQ(out, nullptr);
    EXPECT_EQ(PhOnlineJitCreateTable64Ex(raw, PhOnlineJitHashMultiplyShiftRX,
        values, 2, &flags, &out), E_INVALIDARG);
    EXPECT_EQ(out, nullptr);
  }
  EXPECT_EQ(PhOnlineJitCreateTable128(raw, PhOnlineJitHashMultiplyShiftRX,
                                      keys, 3, &out),
            PH_E_DUPLICATE_KEYS_DETECTED);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(PhOnlineJitCreateTable128Ex(raw, PhOnlineJitHashMultiplyShiftRX,
      keys, 2, &Modes.Sorted, &out),
      PH_E_KEYS_NOT_SORTED);
  EXPECT_EQ(out, nullptr);
}

TEST(PerfectHashOnlineJitTests, CreateTable64RejectsNonDownsizedKeys) {
  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  PH_ONLINE_JIT_TABLE *raw_table = nullptr;
  auto keys = MakeNonDownsized64Keys();

  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  ASSERT_EQ(PhOnlineJitCreateTable64(context.get(),
                                     PhOnlineJitHashXorShiftMultiplyRX,
                                     keys.data(),
                                     static_cast<uint64_t>(keys.size()),
                                     &raw_table),
            PH_E_NOT_IMPLEMENTED);
  ASSERT_EQ(raw_table, nullptr);
}

TEST(PerfectHashOnlineJitTests, PreserveKeyOrder32AndBatchLookup) {
  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
      nullptr, &PhOnlineJitReleaseTable);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  PH_ONLINE_JIT_TABLE *raw_table = nullptr;

  std::vector<uint32_t> keys;
  for (uint32_t i = 0; i < 37; ++i) {
    keys.push_back(100000u - (i * 997u) + (i & 3u));
  }

  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  ASSERT_GE(PhOnlineJitCreateTable32Ex(context.get(),
                                       PhOnlineJitHashMultiplyShiftR,
                                       keys.data(),
                                       static_cast<uint64_t>(keys.size()),
                                       &Modes.Preserve,
                                       &raw_table),
            0);
  ASSERT_NE(raw_table, nullptr);
  table.reset(raw_table);

  const int32_t compile_hr = PhOnlineJitCompileTableEx(context.get(),
                                                       table.get(),
                                                       PhOnlineJitBackendAuto,
                                                       16,
                                                       PhOnlineJitMaxIsaAuto,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr);
  EXPECT_TRUE(compile_hr >= 0 ||
              compile_hr == PH_E_NOT_IMPLEMENTED ||
              compile_hr == PH_E_LLVM_BACKEND_NOT_FOUND);

  std::vector<uint32_t> batch_indexes(keys.size(), 0xFFFFFFFFu);
  ASSERT_GE(PhOnlineJitIndex32Batch(table.get(),
                                    keys.data(),
                                    keys.size(),
                                    batch_indexes.data()),
            0);

  for (size_t i = 0; i < keys.size(); ++i) {
    uint32_t single_index = 0xFFFFFFFFu;
    ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &single_index), 0);
    EXPECT_EQ(single_index, static_cast<uint32_t>(i));
    EXPECT_EQ(batch_indexes[i], static_cast<uint32_t>(i));
  }
}

TEST(PerfectHashOnlineJitTests, PreserveKeyOrder64AndBatchLookup) {
  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
      nullptr, &PhOnlineJitReleaseTable);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  PH_ONLINE_JIT_TABLE *raw_table = nullptr;

  std::vector<uint64_t> keys;
  for (uint64_t i = 0; i < 35; ++i) {
    keys.push_back((1ULL << 42) | ((35ULL - i) << 18));
  }

  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  ASSERT_GE(PhOnlineJitCreateTable64Ex(context.get(),
                                       PhOnlineJitHashMultiplyShiftRX,
                                       keys.data(),
                                       static_cast<uint64_t>(keys.size()),
                                       &Modes.Preserve,
                                       &raw_table),
            0);
  ASSERT_NE(raw_table, nullptr);
  table.reset(raw_table);

  const int32_t compile_hr = PhOnlineJitCompileTableEx(context.get(),
                                                       table.get(),
                                                       PhOnlineJitBackendAuto,
                                                       16,
                                                       PhOnlineJitMaxIsaAuto,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr);
  EXPECT_TRUE(compile_hr >= 0 ||
              compile_hr == PH_E_NOT_IMPLEMENTED ||
              compile_hr == PH_E_LLVM_BACKEND_NOT_FOUND);

  std::vector<uint32_t> batch_indexes(keys.size(), 0xFFFFFFFFu);
  ASSERT_GE(PhOnlineJitIndex64Batch(table.get(),
                                    keys.data(),
                                    keys.size(),
                                    batch_indexes.data()),
            0);

  for (size_t i = 0; i < keys.size(); ++i) {
    uint32_t single_index = 0xFFFFFFFFu;
    ASSERT_GE(PhOnlineJitIndex64(table.get(), keys[i], &single_index), 0);
    EXPECT_EQ(single_index, static_cast<uint32_t>(i));
    EXPECT_EQ(batch_indexes[i], static_cast<uint32_t>(i));
  }
}

TEST(PerfectHashOnlineJitTests, ZeroKeyReturnsFailureInsteadOfInvalidTable) {
  ScopedEnvVar concurrency_cap("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "2");

  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  PH_ONLINE_JIT_TABLE *raw_table = nullptr;
  std::vector<uint32_t> keys = {0, 1, 2, 3, 4, 5, 6, 7};

  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  auto hr = PhOnlineJitCreateTable32(context.get(),
                                     PhOnlineJitHashMultiplyShiftR,
                                     keys.data(),
                                     static_cast<uint64_t>(keys.size()),
                                     &raw_table);
  EXPECT_LT(hr, 0);
  EXPECT_EQ(raw_table, nullptr);
}

TEST(PerfectHashOnlineJitTests, MetricsConcurrencyAndCreateSeedControls) {
  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  EXPECT_LT(PhOnlineJitSetMaxConcurrency(nullptr, 1u), 0);
  ASSERT_GE(PhOnlineJitSetMaxConcurrency(context.get(), 1u), 0);
  ASSERT_GE(PhOnlineJitSetDeterministicRngSeed(context.get(), 0x2021050819811025ULL, 1u), 0);

  // Validate PhOnlineJitSetCreateSeeds argument validation.
  uint32_t dummy_seeds[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  EXPECT_LT(PhOnlineJitSetCreateSeeds(context.get(), dummy_seeds, 9u), 0);
  EXPECT_LT(PhOnlineJitSetCreateSeeds(context.get(), nullptr, 3u), 0);
  ASSERT_GE(PhOnlineJitSetCreateSeeds(context.get(), nullptr, 0u), 0);

  std::vector<uint32_t> keys;
  for (uint32_t i = 1; i <= 79; ++i) {
    keys.push_back(i * 2654435761u);
  }

  PH_ONLINE_JIT_TABLE *raw_table_a = nullptr;
  PH_ONLINE_JIT_TABLE *raw_table_b = nullptr;
  ASSERT_GE(PhOnlineJitCreateTable32(context.get(),
                                     PhOnlineJitHashMulshrolate2RX,
                                     keys.data(),
                                     keys.size(),
                                     &raw_table_a),
            0);
  auto table_a = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
      raw_table_a, &PhOnlineJitReleaseTable);

  ASSERT_GE(PhOnlineJitCreateTable32(context.get(),
                                     PhOnlineJitHashMulshrolate2RX,
                                     keys.data(),
                                     keys.size(),
                                     &raw_table_b),
            0);
  auto table_b = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
      raw_table_b, &PhOnlineJitReleaseTable);

  PH_ONLINE_JIT_TABLE_METRICS bad_metrics = {};
  bad_metrics.SizeOfStruct = 4;
  EXPECT_LT(PhOnlineJitGetTableMetrics(table_a.get(), &bad_metrics), 0);

  PH_ONLINE_JIT_TABLE_METRICS metrics_a = {};
  PH_ONLINE_JIT_TABLE_METRICS metrics_b = {};
  metrics_a.SizeOfStruct = sizeof(metrics_a);
  metrics_b.SizeOfStruct = sizeof(metrics_b);
  ASSERT_GE(PhOnlineJitGetTableMetrics(table_a.get(), &metrics_a), 0);
  ASSERT_GE(PhOnlineJitGetTableMetrics(table_b.get(), &metrics_b), 0);

  EXPECT_EQ(metrics_a.NumberOfKeys, keys.size());
  EXPECT_GE(metrics_a.NumberOfTableElements, keys.size() * 2);
  EXPECT_EQ(metrics_a.AssignedElementSizeInBytes, 2u);
  EXPECT_EQ(metrics_a.TableDataSizeInBytes,
            metrics_a.NumberOfTableElements * metrics_a.AssignedElementSizeInBytes);
  EXPECT_GE(metrics_a.NumberOfAttempts, 1ULL);
  // Deterministic Philox RNG + Concurrency=1 must produce identical attempt counts.
  EXPECT_EQ(metrics_a.NumberOfAttempts, metrics_b.NumberOfAttempts);
}

TEST(PerfectHashOnlineJitTests, DuplicateKeysWithPreserveKeyOrderRejected) {
  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  std::vector<uint32_t> dup_keys32 = {19u, 7u, 42u, 7u, 99u};
  PH_ONLINE_JIT_TABLE *raw_table32 = nullptr;
  EXPECT_LT(PhOnlineJitCreateTable32Ex(context.get(),
                                       PhOnlineJitHashMultiplyShiftR,
                                       dup_keys32.data(),
                                       dup_keys32.size(),
                                       &Modes.Preserve,
                                       &raw_table32),
            0);
  EXPECT_EQ(raw_table32, nullptr);
}

#if defined(PH_HAS_RAWDOG_JIT)
// Compiled width alone does not prove SIMD dispatch. Verify both the reported
// JIT info and the emitted batch instruction stream against the requested ISA.
static void CheckRawDogDispatch(PH_ONLINE_JIT_TABLE *table,
                                uint32_t width,
                                PH_ONLINE_JIT_MAX_ISA requested_isa) {
  PPERFECT_HASH_TABLE_JIT_INTERFACE jit = nullptr;
  ASSERT_GE(QueryTableJit(table->Table, &jit), 0);
  if (!jit) {
    FAIL() << "QueryTableJit returned no JIT interface";
  }
  PERFECT_HASH_TABLE_JIT_INFO info = {};
  const HRESULT result = jit->Vtbl->GetInfo(jit, &info);
  jit->Vtbl->Release(jit);
  if (FAILED(result)) {
    FAIL() << "GetInfo failed, hr=" << result;
  }
  EXPECT_TRUE(info.Flags.BackendRawDog);
  EXPECT_TRUE(info.Flags.Index32BatchCompiled);

  RAWDOG_TEST_KERNEL_INFO kinfo = {};
  ASSERT_NE(InspectRawDogCompiledKernels(table, width, &kinfo), 0);
  ASSERT_NE(kinfo.Index32BatchFunction, nullptr);

  if (width == 1) {
    EXPECT_EQ(kinfo.BatchVecMulCount, 0u);
#if defined(_WIN32) && defined(_M_X64)
    DWORD64 image_base = 0;
    EXPECT_EQ(RtlLookupFunctionEntry(
                  reinterpret_cast<DWORD64>(kinfo.Index32BatchFunction),
                  &image_base, nullptr),
              nullptr);
#endif
    return;
  }

#if defined(__aarch64__) || defined(_M_ARM64)
  const bool expect_neon =
      (kinfo.HostHasNeon != 0u) &&
      (requested_isa == PhOnlineJitMaxIsaAuto ||
       requested_isa == PhOnlineJitMaxIsaNeon ||
       requested_isa == PhOnlineJitMaxIsaSve ||
       requested_isa == PhOnlineJitMaxIsaSve2);
  if (!expect_neon) {
    EXPECT_EQ(info.JitMaxIsa, PerfectHashJitMaxIsaAuto);
    EXPECT_EQ(info.TargetFeatures[0], '\0');
    EXPECT_EQ(kinfo.BatchVecMulCount, 0u);
    if (width == 4) {
      EXPECT_TRUE(info.Flags.Index32x4Compiled);
      EXPECT_FALSE(info.Flags.Index32x4Vector);
#if !defined(PH_HAS_RAWDOG_JIT_BLOBS)
      EXPECT_TRUE(info.Flags.Index32x4PtrCompiled);
#endif
    } else if (width == 8) {
      EXPECT_TRUE(info.Flags.Index32x8Compiled);
      EXPECT_FALSE(info.Flags.Index32x8Vector);
#if !defined(PH_HAS_RAWDOG_JIT_BLOBS)
      EXPECT_TRUE(info.Flags.Index32x8PtrCompiled);
#endif
    } else {
      ASSERT_EQ(width, 16u);
      EXPECT_TRUE(info.Flags.Index32x16Compiled);
      EXPECT_FALSE(info.Flags.Index32x16Vector);
#if !defined(PH_HAS_RAWDOG_JIT_BLOBS)
      EXPECT_TRUE(info.Flags.Index32x16PtrCompiled);
#endif
    }
    return;
  }
  EXPECT_NE(info.TargetFeatures[0], '\0');
  EXPECT_EQ(info.JitMaxIsa, PerfectHashJitMaxIsaNeon);
  EXPECT_NE(kinfo.BatchHasBoundCheck, 0u);
  EXPECT_NE(kinfo.BatchHasBackEdge, 0u);
  EXPECT_EQ(kinfo.BatchSimdLanes, 4u);
  EXPECT_GE(kinfo.BatchVecMulCount, width / 2u);
  if (kinfo.UsingFastRange) {
    EXPECT_EQ(kinfo.BatchBank1RangeVec, 7u);
    EXPECT_EQ(kinfo.BatchBank2RangeVec,
              kinfo.UsingAsymmetricBipartite ? 16u : 7u);
  }
#elif defined(__x86_64__) || defined(_M_X64)
  EXPECT_NE(info.TargetFeatures[0], '\0');
  if (requested_isa == PhOnlineJitMaxIsaAvx) {
    ASSERT_EQ(width, 4u);
    EXPECT_EQ(info.JitMaxIsa, PerfectHashJitMaxIsaAvx);
  } else if (requested_isa == PhOnlineJitMaxIsaAvx2) {
    EXPECT_TRUE((width == 4u && info.JitMaxIsa == PerfectHashJitMaxIsaAvx) ||
                info.JitMaxIsa == PerfectHashJitMaxIsaAvx2);
  } else {
    EXPECT_TRUE((width == 4 && info.JitMaxIsa == PerfectHashJitMaxIsaAvx) ||
                info.JitMaxIsa == PerfectHashJitMaxIsaAvx2 ||
                (width == 16 && info.JitMaxIsa == PerfectHashJitMaxIsaAvx512));
  }
  if (info.JitMaxIsa == PerfectHashJitMaxIsaAvx) {
    EXPECT_EQ(kinfo.BatchHasAvx2Ops, 0u);
  } else if (info.JitMaxIsa == PerfectHashJitMaxIsaAvx2) {
    EXPECT_NE(kinfo.BatchHasAvx2Ops, 0u);
  }
  EXPECT_NE(kinfo.BatchHasBoundCheck, 0u);
  EXPECT_NE(kinfo.BatchHasBackEdge, 0u);
  if (width == 4) {
    EXPECT_EQ(kinfo.BatchSimdLanes, 4u);
  } else if (width == 8) {
    EXPECT_EQ(kinfo.BatchSimdLanes, 8u);
  } else if (info.JitMaxIsa == PerfectHashJitMaxIsaAvx512) {
    EXPECT_EQ(kinfo.BatchSimdLanes, 16u);
  } else {
    EXPECT_EQ(kinfo.BatchSimdLanes, 8u);
  }
  EXPECT_GE(kinfo.BatchVecMulCount * kinfo.BatchSimdLanes, 2u * width);
  if (kinfo.UsingFastRange) {
    EXPECT_EQ(kinfo.BatchBank1RangeVec, 7u);
    const bool seed4 =
        table->HashFunction == PhOnlineJitHashMulshrolate4RX ||
        table->HashFunction == PhOnlineJitHashMultiplyXorShiftMultiplyRX;
    const uint32_t asym_vec = seed4
        ? (kinfo.BatchSimdLanes == 16u ? 10u : 8u) : 5u;
    EXPECT_EQ(kinfo.BatchBank2RangeVec,
              kinfo.UsingAsymmetricBipartite ? asym_vec : 7u);
  }
#endif

  if (width == 4) {
    EXPECT_TRUE(info.Flags.Index32x4Vector);
    EXPECT_TRUE(info.Flags.Index32x4PtrCompiled);
  } else if (width == 8) {
    EXPECT_TRUE(info.Flags.Index32x8Vector);
    EXPECT_TRUE(info.Flags.Index32x8PtrCompiled);
  } else {
    ASSERT_EQ(width, 16u);
    EXPECT_TRUE(info.Flags.Index32x16Vector);
    EXPECT_TRUE(info.Flags.Index32x16PtrCompiled);
  }
}

TEST(PerfectHashOnlineJitTests,
     RawDogPointerBatchAndFixedWidthParityAcrossAllGoodHashes32And16) {
  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);
  ASSERT_GE(PhOnlineJitSetMaxConcurrency(context.get(), 2u), 0);

  auto rd_ctx = std::unique_ptr<PH_ONLINE_RAWDOG_CONTEXT, decltype(&PhOnlineRawdogClose)>(
      nullptr, &PhOnlineRawdogClose);
  PH_ONLINE_RAWDOG_CONTEXT *raw_rd_ctx = nullptr;
  ASSERT_GE(PhOnlineRawdogOpen(&raw_rd_ctx), 0);
  rd_ctx.reset(raw_rd_ctx);

  // 79 keys covers 4x16 + 15 tail, 9x8 + 7 tail, and 19x4 + 3 tail.
  std::vector<uint32_t> keys;
  keys.reserve(79);
  for (uint32_t i = 1; i <= 79; ++i) {
    keys.push_back((i * 2654435761u) ^ 0x5A5A5A5Au);
  }

  const PH_ONLINE_JIT_HASH_FUNCTION kHashes[] = {
      PhOnlineJitHashMultiplyShiftR,
      PhOnlineJitHashMultiplyShiftRX,
      PhOnlineJitHashMulshrolate2RX,
      PhOnlineJitHashMulshrolate4RX,
      PhOnlineJitHashXorShiftMultiplyRX,
      PhOnlineJitHashMultiplyXorShiftMultiplyRX,
  };
  const PH_ONLINE_RAWDOG_HASH_FUNCTION kRawdogHashes[] = {
      PhOnlineRawdogHashMultiplyShiftR,
      PhOnlineRawdogHashMultiplyShiftRX,
      PhOnlineRawdogHashMulshrolate2RX,
      PhOnlineRawdogHashMulshrolate4RX,
      PhOnlineRawdogHashXorShiftMultiplyRX,
      PhOnlineRawdogHashMultiplyXorShiftMultiplyRX,
  };

  struct WidthIsaCase {
    uint32_t width;
    PH_ONLINE_JIT_MAX_ISA isa;
    PH_ONLINE_JIT_COMPILE_FLAGS compile_flags;
  };
  const WidthIsaCase kWidthCases[] = {
#if defined(__aarch64__) || defined(_M_ARM64)
      {1u, PhOnlineJitMaxIsaAuto, Modes.Strict},
      {4u, PhOnlineJitMaxIsaNeon, Modes.Strict},
      {8u, PhOnlineJitMaxIsaNeon, Modes.Strict},
      {16u, PhOnlineJitMaxIsaNeon, Modes.Strict},
#else
      {1u, PhOnlineJitMaxIsaAuto, Modes.Strict},
      {4u, PhOnlineJitMaxIsaAvx, Modes.Strict},
      {4u, PhOnlineJitMaxIsaAvx2, Modes.Strict},
      {8u, PhOnlineJitMaxIsaAvx2, Modes.Strict},
      {16u, PhOnlineJitMaxIsaAvx2, Modes.Default},
      {16u, PhOnlineJitMaxIsaAvx512, Modes.Strict},
#endif
  };
  const size_t kBatchLengths[] = {
      0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 79};

  auto host_supports_case = [](const WidthIsaCase &wc) -> bool {
    if (wc.width == 1u) {
      return true;
    }
#if defined(__aarch64__) || defined(_M_ARM64)
    return true;
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (wc.isa == PhOnlineJitMaxIsaAvx) {
      return __builtin_cpu_supports("avx") != 0;
    }
    if (wc.isa == PhOnlineJitMaxIsaAvx2) {
      return __builtin_cpu_supports("avx2") != 0;
    }
    if (wc.isa == PhOnlineJitMaxIsaAvx512) {
      return __builtin_cpu_supports("avx512f") != 0;
    }
    return false;
#else
    return false;
#endif
  };

  for (size_t h = 0; h < 6; ++h) {
    for (bool no_assigned16 : {false, true}) {
      auto create_flags = Modes.Sort;
      create_flags.NoAssigned16 = no_assigned16;

      PH_ONLINE_JIT_TABLE *raw_table = nullptr;
      ASSERT_GE(PhOnlineJitCreateTable32Ex(context.get(),
                                           kHashes[h],
                                           keys.data(),
                                           keys.size(),
                                           &create_flags,
                                           &raw_table),
                0);
      auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
          raw_table, &PhOnlineJitReleaseTable);

      PH_ONLINE_JIT_TABLE_INFO info = {};
      ASSERT_GE(PhOnlineJitGetTableInfo(table.get(), &info), 0);
      ASSERT_EQ(info.AssignedElementSizeInBytes, no_assigned16 ? 4u : 2u);

      // Capture uncompiled C SlowIndex reference indices.
      std::vector<uint32_t> expected(keys.size(), 0xFFFFFFFFu);
      for (size_t i = 0; i < keys.size(); ++i) {
        ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &expected[i]), 0);
      }

#if defined(__x86_64__) || defined(_M_X64)
      // The x8 blob requires AVX2 even when its shift counts are immediate.
      EXPECT_EQ(PhOnlineJitCompileTableEx(
                    context.get(), table.get(), PhOnlineJitBackendRawDogJit,
                    8, PhOnlineJitMaxIsaAvx,
                    &Modes.Strict,
                    nullptr, nullptr),
                PH_E_NOT_IMPLEMENTED);
#endif

      for (const auto &wc : kWidthCases) {
        SCOPED_TRACE(::testing::Message()
                     << "hash=" << h << " width=" << wc.width
                     << " isa=" << wc.isa << " no_a16=" << no_assigned16);
        PH_ONLINE_JIT_BACKEND eff_backend = PhOnlineJitBackendAuto;
        uint32_t eff_width = 0;
        int32_t compile_hr = PhOnlineJitCompileTableEx(
            context.get(),
            table.get(),
            PhOnlineJitBackendRawDogJit,
            wc.width,
            wc.isa,
            &wc.compile_flags,
            &eff_backend,
            &eff_width);
        if (compile_hr == PH_E_NOT_IMPLEMENTED) {
          const bool expected_avx1_mulshrolate_x4_skip =
              (wc.width == 4u &&
               wc.isa == PhOnlineJitMaxIsaAvx &&
               kHashes[h] == PhOnlineJitHashMulshrolate2RX);
          if (!expected_avx1_mulshrolate_x4_skip) {
            ASSERT_FALSE(host_supports_case(wc))
                << "Expected host-supported width/ISA to compile: hash=" << h
                << " width=" << wc.width << " isa=" << static_cast<int>(wc.isa);
          }
          continue;
        }
        ASSERT_GE(compile_hr, 0) << "hash=" << h << " width=" << wc.width;
        EXPECT_EQ(eff_backend, PhOnlineJitBackendRawDogJit);
        if (wc.compile_flags.StrictVectorWidth) {
          EXPECT_EQ(eff_width, wc.width);
        } else {
          EXPECT_TRUE(eff_width == 8u || eff_width == 16u);
        }
        CheckRawDogDispatch(table.get(), eff_width, wc.isa);

        // Verify scalar RawDog Index32.
        for (size_t i = 0; i < keys.size(); ++i) {
          uint32_t idx = 0xFFFFFFFFu;
          ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &idx), 0);
          EXPECT_EQ(idx, expected[i]);
        }

        // Verify fixed-width pointer APIs.
        if (eff_width == 4) {
          uint32_t out4[4];
          for (size_t i = 0; i + 4 <= keys.size(); i += 4) {
            ASSERT_GE(PhOnlineJitIndex32x4(table.get(), &keys[i], out4), 0);
            for (size_t lane = 0; lane < 4; ++lane) {
              EXPECT_EQ(out4[lane], expected[i + lane]);
            }
          }
        } else if (eff_width == 8) {
          uint32_t out8[8];
          for (size_t i = 0; i + 8 <= keys.size(); i += 8) {
            ASSERT_GE(PhOnlineJitIndex32x8(table.get(), &keys[i], out8), 0);
            for (size_t lane = 0; lane < 8; ++lane) {
              EXPECT_EQ(out8[lane], expected[i + lane]);
            }
          }
        } else if (eff_width == 16) {
          uint32_t out16[16];
          for (size_t i = 0; i + 16 <= keys.size(); i += 16) {
            ASSERT_GE(PhOnlineJitIndex32x16(table.get(), &keys[i], out16), 0);
            for (size_t lane = 0; lane < 16; ++lane) {
              EXPECT_EQ(out16[lane], expected[i + lane]);
            }
          }
        }

        // Verify loop-in-JIT batch API across all boundary & tail lengths.
        for (size_t len : kBatchLengths) {
          auto batch_out = MakeGuardedIndexes(len, 0xDEADBEEFu);
          ASSERT_GE(PhOnlineJitIndex32Batch(table.get(),
                                            len > 0 ? keys.data() : nullptr,
                                            len,
                                            len > 0 ? batch_out.data() : nullptr),
                    0);
          for (size_t i = 0; i < len; ++i) {
            EXPECT_EQ(batch_out[i], expected[i])
                << "hash=" << h << " no_a16=" << no_assigned16
                << " width=" << wc.width << " len=" << len << " i=" << i;
          }
          // Ensure no buffer overrun past len.
          EXPECT_EQ(batch_out[len], 0xDEADBEEFu);
        }
      }

      // Also verify PhOnlineRawdogIndex32Batch direct wrapper.
      PH_ONLINE_RAWDOG_TABLE *raw_rd_table = nullptr;
      PH_ONLINE_RAWDOG_CREATE_FLAGS rd_flags = {};
      rd_flags.SortKeys = 1;
      rd_flags.NoAssigned16 = no_assigned16;
      ASSERT_GE(PhOnlineRawdogCreateTable32Ex(rd_ctx.get(),
                                              kRawdogHashes[h],
                                              keys.data(),
                                              keys.size(),
                                              &rd_flags,
                                              &raw_rd_table),
                0);
      auto rd_table =
          std::unique_ptr<PH_ONLINE_RAWDOG_TABLE, decltype(&PhOnlineRawdogReleaseTable)>(
              raw_rd_table, &PhOnlineRawdogReleaseTable);
      ASSERT_GE(PhOnlineRawdogCompileTable(rd_ctx.get(),
                                           rd_table.get(),
                                           16u,
                                           PhOnlineRawdogJitMaxIsaAuto),
                0);
      std::vector<uint32_t> rd_out(keys.size(), 0xFFFFFFFFu);
      ASSERT_GE(PhOnlineRawdogIndex32Batch(rd_table.get(),
                                           keys.data(),
                                           keys.size(),
                                           rd_out.data()),
                0);
      std::unordered_set<uint32_t> rd_seen;
      for (size_t i = 0; i < keys.size(); ++i) {
        uint32_t single = 0xFFFFFFFFu;
        ASSERT_GE(PhOnlineRawdogIndex32(rd_table.get(), keys[i], &single), 0);
        EXPECT_EQ(rd_out[i], single);
        EXPECT_TRUE(rd_seen.insert(single).second);
      }
    }
  }
}

TEST(PerfectHashOnlineJitTests, Downsized64Bmi2BatchChunkBoundariesParity) {
  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  auto keys = MakeDownsized64Keys(139);
  PH_ONLINE_JIT_TABLE *raw_table = nullptr;
  ASSERT_GE(PhOnlineJitCreateTable64Ex(context.get(),
                                       PhOnlineJitHashMulshrolate4RX,
                                       keys.data(),
                                       keys.size(),
                                       &Modes.Preserve,
                                       &raw_table),
            0);
  auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
      raw_table, &PhOnlineJitReleaseTable);

  ASSERT_GE(PhOnlineJitCompileTableEx(context.get(),
                                      table.get(),
                                      PhOnlineJitBackendRawDogJit,
                                      16u,
                                      PhOnlineJitMaxIsaAuto,
                                      nullptr,
                                      nullptr,
                                      nullptr),
            0);

  for (size_t len : {size_t{0}, size_t{1}, size_t{15}, size_t{16}, size_t{17},
                     size_t{63}, size_t{64}, size_t{65}, size_t{139}}) {
    auto out = MakeGuardedIndexes(len, 0xCAFEBABEu);
    ASSERT_GE(PhOnlineJitIndex64Batch(table.get(),
                                      len > 0 ? keys.data() : nullptr,
                                      len,
                                      len > 0 ? out.data() : nullptr),
              0);
    for (size_t i = 0; i < len; ++i) {
      EXPECT_EQ(out[i], static_cast<uint32_t>(i));
    }
    EXPECT_EQ(out[len], 0xCAFEBABEu);
  }
}
#endif // defined(PH_HAS_RAWDOG_JIT)

namespace {

#if defined(PH_LINUX) && defined(PR_GET_THP_DISABLE)
TEST(LinuxPageTests, DisabledThpDoesNotSatisfyLargePageProbe)
{
    constexpr size_t Size = 2u << 20;
    void *Huge = mmap(nullptr, Size, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB,
                      -1, 0);

    if (Huge != MAP_FAILED) {
        ASSERT_EQ(munmap(Huge, Size), 0);
        GTEST_SKIP() << "Explicit large pages are available";
    }
    if (prctl(PR_GET_THP_DISABLE, 0UL, 0UL, 0UL, 0UL) < 0) {
        GTEST_SKIP() << "Process THP policy is unavailable";
    }

    //
    // Change policy in a child so other tests keep the original state.
    //

    ASSERT_EXIT(
        {
            void *Probe;

            if (prctl(PR_SET_THP_DISABLE, 1UL, 0UL, 0UL, 0UL) < 0) {
                _exit(1);
            }
            Probe = VirtualAlloc(nullptr, Size, MEM_COMMIT | MEM_LARGE_PAGES,
                                 PAGE_READWRITE);
            _exit(Probe ? 2 : 0);
        },
        ::testing::ExitedWithCode(0), "");
}
#endif

class OnlinePageTests : public ::testing::Test {
protected:
    static constexpr auto Hash = PhOnlineJitHashXorShiftMultiplyRX;
    static constexpr uint32_t PageBytes = 2u << 20;
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    PH_ONLINE_JIT_TABLE *Table = nullptr;

#ifdef PH_LINUX
    static bool CanMapLarge(size_t Size)
    {
        //
        // Probe the actual payload size. A smaller request can succeed
        // with a limited pool even when the table needs ordinary pages.
        //

        void *Probe = VirtualAlloc(nullptr, Size,
                                   MEM_COMMIT | MEM_LARGE_PAGES,
                                   PAGE_READWRITE);

        if (!Probe) {
            return false;
        }
        EXPECT_EQ(reinterpret_cast<uintptr_t>(Probe) % PageBytes, 0u);
        EXPECT_TRUE(VirtualFree(Probe, 0, MEM_RELEASE));
        return true;
    }
#endif

    void SetUp() override
    {
        ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
        ASSERT_EQ(PhOnlineJitSetMaxConcurrency(Context, 1), S_OK);
        ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(
                      Context, 0x1a2b3c4d5e6f7890ULL, 1), S_OK);
    }

    void TearDown() override
    {
        PhOnlineJitReleaseTable(Table);
        PhOnlineJitClose(Context);
    }

    void CheckBatch(
        const std::vector<uint32_t> &Keys,
        const std::vector<uint32_t> &Expected
        )
    {
        std::vector<uint32_t> Actual(Keys.size());

#ifdef PH_HAS_RAWDOG_JIT
        if (SupportsPilotD32(PhOnlineJitMaxIsaAuto)) {
            uint32_t Width = 0;
            PH_ONLINE_JIT_BACKEND Backend = PhOnlineJitBackendAuto;

            ASSERT_EQ(PhOnlineJitCompileTableEx(
                          Context, Table, PhOnlineJitBackendRawDogJit, 16,
                          PhOnlineJitMaxIsaAuto,
                          &Modes.Strict,
                          &Backend, &Width), S_OK);
            ASSERT_EQ(Backend, PhOnlineJitBackendRawDogJit);
            ASSERT_EQ(Width, 16u);
        }
#endif
        ASSERT_EQ(PhOnlineJitIndex32Batch(Table, Keys.data(), Keys.size(),
                                         Actual.data()), S_OK);
        EXPECT_EQ(Actual, Expected);
    }
};

TEST_F(OnlinePageTests, RejectConflictingFlags)
{
    const uint32_t Narrow[] = {1, 2};
    const uint64_t Wide[] = {1, 2};
    const PH_KEY128 Pairs[] = {{1, 0}, {2, 0}};
    for (auto Flags : {Modes.Plain, Modes.Pilot}) {
        Flags.LargePages = 1;
        Flags.DisableLargePages = 1;

        EXPECT_EQ(PhOnlineJitCreateTable32Ex(Context, Hash, Narrow, 2,
                                             &Flags, &Table), E_INVALIDARG);
        ASSERT_EQ(Table, nullptr);
        EXPECT_EQ(PhOnlineJitCreateTable64Ex(Context, Hash, Wide, 2,
                                             &Flags, &Table), E_INVALIDARG);
        ASSERT_EQ(Table, nullptr);
        EXPECT_EQ(PhOnlineJitCreateTable128Ex(Context, Hash, Pairs, 2,
                                              &Flags, &Table), E_INVALIDARG);
        ASSERT_EQ(Table, nullptr);
    }
}

TEST_F(OnlinePageTests, SmallCompactPilotPagePolicy)
{
    const uint32_t Keys[] = {1, 3, 5, 7};
    const PH_KEY128 Pairs[] = {{1, 0}, {3, 0}, {5, 0}, {7, 0}};

    for (auto Policy : {Modes.Plain, Modes.Disable, Modes.Large}) {
        auto Flags = Policy;
        Flags.CompactPilot = 1;
        ASSERT_EQ(PhOnlineJitCreateTable32Ex(Context, Hash, Keys, 4,
                                             &Flags, &Table), S_OK);
#ifdef PH_LINUX
        const auto Allocation = Table->PilotTable->Flags.DataAllocation;
        if (!FlagWord(Policy)) {
            EXPECT_EQ(Allocation, PhPilotDataSeparate);
        } else if (Policy.LargePages && CanMapLarge(PageBytes)) {
            EXPECT_EQ(Allocation, PhPilotDataVirtual);
#ifdef MADV_NOHUGEPAGE
        } else if (Policy.DisableLargePages) {
            EXPECT_NE(Allocation, PhPilotDataSeparate);
#endif
        }
#endif
        PhOnlineJitReleaseTable(Table);
        Table = nullptr;
        if (FlagWord(Policy)) {
            auto Low = Flags;
            Low.PilotTryLow64 = 1;
            auto Fold = Flags;
            Fold.PilotTryFold = 1;
            for (auto Try : {Flags, Low, Fold}) {
                EXPECT_EQ(PhOnlineJitCreateTable128Ex(
                    Context, Hash, Pairs, 4, &Try, &Table),
                    E_INVALIDARG);
                ASSERT_EQ(Table, nullptr);
            }
        }
    }
}

TEST_F(OnlinePageTests, PreserveDefaultFastRangeGeometry)
{
    constexpr uint32_t Count = 600000;
    std::vector<uint32_t> Keys(Count);
    std::vector<uint32_t> Expected(Count);
    PH_ONLINE_JIT_TABLE_INFO Reference{};
    uint32_t Index;

    for (Index = 0; Index < Count; Index++) {
        Keys[Index] = Index * 2654435761u;
        Expected[Index] = Index;
    }
    std::sort(Keys.begin(), Keys.end());

    //
    // The L2 preset exceeds the 8 MiB second-bank cap with these keys.
    // Only an explicit large-page request may change that geometry.
    //

    ASSERT_EQ(PhOnlineJitSetFastRangeOptions(
                  Context, 0, 0, PhOnlineJitFastRangePresetL2), S_OK);
    for (auto Policy : {Modes.Plain, Modes.Disable, Modes.Large}) {
        PH_ONLINE_JIT_TABLE_INFO Info{};
        auto Flags = Policy;
        Flags.KeysAreSorted = 1;

        ASSERT_EQ(PhOnlineJitCreateTable32Ex(Context, Hash, Keys.data(),
                                             Count, &Flags, &Table), S_OK);
        if (!Table || !Table->Table) {
            FAIL() << "Missing native table";
        }
        ASSERT_EQ(PhOnlineJitGetTableInfo(Table, &Info), S_OK);
        ASSERT_GE(Info.NumberOfTableElements * Info.AssignedElementSizeInBytes,
                  PageBytes);
#if defined(PH_LINUX) || defined(PH_WINDOWS)
        {
            SYSTEM_INFO System{};
            PPERFECT_HASH_TABLE_VTBL Vtbl;
            PERFECT_HASH_TABLE_FLAGS State{};

            std::memcpy(&Vtbl, Table->Table, sizeof(Vtbl));
            ASSERT_EQ(Vtbl->GetFlags(Table->Table, sizeof(State), &State),
                      S_OK);
            GetSystemInfo(&System);
            if (Policy.DisableLargePages) {
                EXPECT_FALSE(State.TableDataUsesLargePages);
            }
#ifdef PH_LINUX
            if (!Policy.DisableLargePages &&
                CanMapLarge(Info.NumberOfTableElements *
                            Info.AssignedElementSizeInBytes)) {
                EXPECT_TRUE(State.TableDataUsesLargePages);
                if (Policy.LargePages && System.dwPageSize == 4096) {
                    EXPECT_GT(Info.HashMask, (8u << 20) / sizeof(uint32_t));
                }
            }
#endif
            if (System.dwPageSize == 4096 && !Policy.LargePages) {
                EXPECT_EQ(Info.HashMask, (8u << 20) / sizeof(uint32_t));
            }
        }
#endif
        if (!FlagWord(Policy)) {
            Reference = Info;
        } else if (Policy.DisableLargePages) {
            EXPECT_EQ(Info.HashMask, Reference.HashMask);
            EXPECT_EQ(Info.IndexMask, Reference.IndexMask);
            EXPECT_EQ(Info.NumberOfTableElements,
                      Reference.NumberOfTableElements);
            EXPECT_EQ(Info.Seed1, Reference.Seed1);
            EXPECT_EQ(Info.Seed2, Reference.Seed2);
            EXPECT_EQ(Info.Seed3, Reference.Seed3);
            EXPECT_EQ(Info.Seed4, Reference.Seed4);
            EXPECT_EQ(Info.Seed5, Reference.Seed5);
        }
        CheckBatch(Keys, Expected);
        PhOnlineJitReleaseTable(Table);
        Table = nullptr;
    }
}

TEST_F(OnlinePageTests, PageSearchKeepsScoringPolicyAtLargePageThreshold)
{
    constexpr auto Endpoint =
        PhOnlineJitBestCoverageLowestEndpointUsedCacheLines;
    std::vector<uint32_t> Keys(4096);

    for (uint32_t Index = 0; Index < Keys.size(); Index++) {
        Keys[Index] = Index * 2654435761u;
    }
    ASSERT_EQ(PhOnlineJitSetFastRangeOptions(Context, 64, 64, 0), S_OK);
    for (auto Type : {PhOnlineJitBestCoverageLowestWindowedEndpointPages,
                      PhOnlineJitBestCoverageLowestSimulatedDtlbMisses,
                      Endpoint}) {
        PH_ONLINE_JIT_BEST_GRAPH_FLAGS Options{};
        Options.FixedAttempts = 1;
        Options.TuneBestGraph = Type == Endpoint;

        SCOPED_TRACE(Type);
        ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(Context, Type, 4, &Options,
                                                   nullptr, 0), S_OK);
        for (auto Policy : {Modes.Plain, Modes.Disable, Modes.Large}) {
            PPERFECT_HASH_TABLE_VTBL Vtbl;
            PERFECT_HASH_TABLE_FLAGS State{};
            PH_ONLINE_JIT_TABLE_INFO Info{};

            auto Flags = Policy;
            Flags.NoAssigned16 = 1;
            ASSERT_EQ(PhOnlineJitCreateTable32Ex(Context, Hash, Keys.data(),
                                                 Keys.size(), &Flags,
                                                 &Table), S_OK);
            ASSERT_EQ(PhOnlineJitGetTableInfo(Table, &Info), S_OK);
            const auto Size =
                Info.NumberOfTableElements * Info.AssignedElementSizeInBytes;
            ASSERT_GE(Size, PageBytes);
            std::memcpy(&Vtbl, Table->Table, sizeof(Vtbl));
            ASSERT_EQ(Vtbl->GetFlags(Table->Table, sizeof(State), &State),
                      S_OK);
            if (!Policy.LargePages) {
                EXPECT_FALSE(State.TableDataUsesLargePages);
            }
#ifdef PH_LINUX
            if (Policy.LargePages && CanMapLarge(Size)) {
                EXPECT_TRUE(State.TableDataUsesLargePages);
            }
#endif
            PhOnlineJitReleaseTable(Table);
            Table = nullptr;
        }
    }
}

TEST_F(OnlinePageTests, CompactPilotImportAtLargePageThreshold)
{
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor{};
    std::vector<uint8_t> Data(PageBytes);
    std::vector<uint32_t> Keys(8193);
    std::vector<uint32_t> Expected(Keys.size());
    uint32_t Index;

    //
    // Exercise both regions in a packed import. Neither region by
    // itself reaches the threshold. Use scalar lookup as the oracle.
    //

    Descriptor.SizeOfStruct = sizeof(Descriptor);
    Descriptor.Flags = Modes.Pilot;
    Descriptor.HashAbiVersion = PH_ONLINE_JIT_HASH_ABI_VERSION;
    Descriptor.NumParts = 1;
    Descriptor.SlotsPerPart = 8192;
    Descriptor.RemapCount = 4096;
    Descriptor.TableDataSizeInBytes = Data.size();
    Descriptor.Info.KeySizeInBytes = sizeof(uint32_t);
    Descriptor.Info.OriginalKeySizeInBytes = sizeof(uint32_t);
    Descriptor.Info.AssignedElementSizeInBytes = 1;
    Descriptor.Info.HashMask = PageBytes - 4096 * sizeof(uint32_t);
    Descriptor.Info.NumberOfKeys = 4096;
    Descriptor.Info.NumberOfTableElements = Data.size();
    for (Index = 0; Index < Data.size(); Index++) {
        Data[Index] = static_cast<uint8_t>(Index);
    }
    ASSERT_EQ(PhOnlineJitImportCompactPilot(&Descriptor, Data.data(),
                                           Data.size(), &Table), E_INVALIDARG);
    ASSERT_EQ(Table, nullptr);
    for (Index = 0; Index < Descriptor.RemapCount; Index++) {
        Data[4 * Index + 1] &= 15;
        Data[4 * Index + 2] = 0;
        Data[4 * Index + 3] = 0;
    }
    ASSERT_EQ(PhOnlineJitImportCompactPilot(&Descriptor, Data.data(),
                                           Data.size(), &Table), S_OK);
#ifdef PH_LINUX
    ASSERT_NE(Table->PilotTable->Flags.DataAllocation, PhPilotDataSeparate);
    if (CanMapLarge(Data.size())) {
        EXPECT_EQ(Table->PilotTable->Flags.DataAllocation, PhPilotDataVirtual);
    }
    if (Table->PilotTable->Flags.DataAllocation == PhPilotDataVirtual) {
        EXPECT_EQ(reinterpret_cast<uintptr_t>(Table->PilotTable->Pilots) %
                      PageBytes, 0u);
    }
#endif
    for (Index = 0; Index < Keys.size(); Index++) {
        Keys[Index] = Index * 2654435761u;
        ASSERT_EQ(PhOnlineJitIndex32(Table, Keys[Index], &Expected[Index]),
                  S_OK);
        ASSERT_LT(Expected[Index], Descriptor.Info.NumberOfKeys);
    }
    CheckBatch(Keys, Expected);
}

#if defined(PH_HAS_RAWDOG_JIT) && (defined(_M_X64) || defined(__x86_64__))
TEST_F(OnlinePageTests, CompactPilotImportWideScalarSlot)
{
    constexpr uint32_t Key = 0x6b615a69u;
    constexpr uint32_t RemapCount = 513;
    std::array<uint8_t, 4 * RemapCount + 2> Data{};
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor{};
    uint32_t Expected = UINT32_MAX;
    uint32_t Actual = UINT32_MAX;

    //
    // Two parts with one bucket each need only two pilot bytes, even
    // though their combined slot count is UINT32_MAX + 513. This key
    // selects part one and slot 0x1000000cf. Subtracting UINT32_MAX
    // gives remap index 208. Truncating first would return 0xcf.
    //

    Descriptor.SizeOfStruct = sizeof(Descriptor);
    Descriptor.Flags = Modes.Pilot;
    Descriptor.HashAbiVersion = PH_ONLINE_JIT_HASH_ABI_VERSION;
    Descriptor.NumParts = 2;
    Descriptor.SlotsPerPart = 0x80000100u;
    Descriptor.RemapCount = RemapCount;
    Descriptor.TableDataSizeInBytes = Data.size();
    Descriptor.Info.KeySizeInBytes = sizeof(uint32_t);
    Descriptor.Info.OriginalKeySizeInBytes = sizeof(uint32_t);
    Descriptor.Info.AssignedElementSizeInBytes = 1;
    Descriptor.Info.HashMask = 1;
    Descriptor.Info.NumberOfKeys = UINT32_MAX;
    Descriptor.Info.NumberOfTableElements = Data.size();
    Descriptor.Info.Seed1 = 0x01020304u;
    Descriptor.Info.Seed2 = 0xdeadbeefu;

    // The packed import stores little-endian remap words before pilots.
    Data[4 * 208] = 0x78;
    Data[4 * 208 + 1] = 0x07;
    Data[4 * RemapCount] = 235;
    Data[4 * RemapCount + 1] = 141;
    ASSERT_EQ(PhOnlineJitImportCompactPilot(&Descriptor, Data.data(),
                                           Data.size(), &Table), S_OK);
    ASSERT_EQ(PhOnlineJitIndex32(Table, Key, &Expected), S_OK);
    ASSERT_EQ(Expected, 0x778u);

    ASSERT_EQ(PhOnlineJitCompileTable(
        Context, Table, PhOnlineJitBackendRawDogJit, 1, PhOnlineJitMaxIsaAuto
    ), S_OK);
    ASSERT_NE(Table->PilotBatch, nullptr);
    ASSERT_EQ(PhOnlineJitIndex32(Table, Key, &Actual), S_OK);
    EXPECT_EQ(Actual, Expected);
}
#endif

//
// Recompute both MultiplyShiftRX endpoint addresses from the public table
// snapshot. Count distinct 64-byte lines, including reads of zero entries.
//

static size_t EndpointLines(
    const PH_ONLINE_JIT_TABLE_INFO &Info,
    const std::vector<uint32_t> &Subset
    )
{
    std::unordered_set<uint32_t> Lines;

    EXPECT_EQ(Info.HashFunctionId, PhOnlineJitHashMultiplyShiftRX);
    for (auto Key : Subset) {
        for (auto Seed : {Info.Seed1, Info.Seed2}) {
            uint32_t Vertex = ((Key * Seed) >> (Info.Seed3 & 31)) &
                              Info.HashMask;

            Lines.insert(Vertex * Info.AssignedElementSizeInBytes / 64);
        }
    }
    return Lines.size();
}

using OnlineTable = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                    decltype(&PhOnlineJitReleaseTable)>;

class OnlineOutputTests : public ::testing::Test {
protected:
    const PH_ONLINE_JIT_CREATE_FLAGS Flags = Modes.SortedFast;
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;

    void SetUp() override
    {
        ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
        ASSERT_EQ(PhOnlineJitSetMaxConcurrency(Context, 1), S_OK);
        ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(Context, 50903, 1), S_OK);
    }

    void TearDown() override
    {
        PhOnlineJitClose(Context);
    }
};

template<typename Key>
static void
CheckOutputBatches(
    PH_ONLINE_JIT_CONTEXT *Context,
    PH_ONLINE_JIT_TABLE *Table,
    std::vector<Key> Keys,
    std::vector<uint32_t> Expected,
    int32_t (*Read)(PH_ONLINE_JIT_TABLE *, const Key *, size_t, uint32_t *),
    int32_t (*Rank)(PH_ONLINE_JIT_TABLE *, const Key *, size_t, uint32_t *)
    )
{
    constexpr uint32_t Guard = 0xdeadbeefu;
    std::vector<uint32_t> Values(Keys.size() + 2);
    std::vector<uint32_t> Ranks(Keys.size());
    std::reverse(Keys.begin(), Keys.end());
    std::reverse(Expected.begin(), Expected.end());
    Keys[1] = Keys.front();
    Expected[1] = Expected.front();

    ASSERT_EQ(Read(Table, nullptr, 0, nullptr), S_OK);
    EXPECT_EQ(Read(Table, nullptr, 1, Values.data()), E_INVALIDARG);
    EXPECT_EQ(Read(Table, Keys.data(), 1, nullptr), E_INVALIDARG);
    EXPECT_EQ(Read(Table, Keys.data(), SIZE_MAX, Values.data()), E_INVALIDARG);

    auto Check = [&]() {
        for (size_t N = 1; N <= Keys.size(); N++) {
            if (N > 17 && N % 64 > 1 && N % 64 < 63) {
                continue;
            }
            std::fill(Values.begin(), Values.end(), Guard);
            ASSERT_EQ(Read(Table, Keys.data(), N, Values.data() + 1), S_OK);
            ASSERT_TRUE(std::equal(Expected.begin(), Expected.begin() + N,
                                   Values.begin() + 1)) << N;
            ASSERT_EQ(Values[0], Guard);
            ASSERT_EQ(Values[N + 1], Guard);
        }
        ASSERT_EQ(Rank(Table, Keys.data(), Keys.size(), Ranks.data()), S_OK);
        for (size_t I = 0; I < Ranks.size(); I++) {
            ASSERT_EQ(Ranks[I], Keys.size() - 1 - (I == 1 ? 0 : I));
        }
    };
    Check();

#if defined(PH_HAS_RAWDOG_JIT) && (defined(__x86_64__) || defined(_M_X64))
#if defined(_MSC_VER)
    const bool Avx2 =
        IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != FALSE;
    const bool Avx512 =
        IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE) != FALSE;
#else
    const bool Avx2 = __builtin_cpu_supports("avx2") != 0;
    const bool Avx512 = __builtin_cpu_supports("avx512f") != 0;
#endif
    for (auto Width : {8u, 16u, 1u}) {
        if ((Width == 8 && !Avx2) || (Width == 16 && !Avx512)) {
            continue;
        }
        SCOPED_TRACE(Width);
        auto Isa = Width == 8 ? PhOnlineJitMaxIsaAvx2 :
                   Width == 16 ? PhOnlineJitMaxIsaAvx512 : PhOnlineJitMaxIsaAuto;
        RAWDOG_TEST_KERNEL_INFO Info{};
        uint32_t Actual = 0;
        ASSERT_EQ(PhOnlineJitCompileTableEx(Context, Table,
                      PhOnlineJitBackendRawDogJit, Width, Isa, &Modes.Strict,
                      nullptr, &Actual), S_OK);
        ASSERT_EQ(Actual, Width);
        ASSERT_NE(InspectRawDogBatch(Table, Width, 1, &Info), 0);
        if (Width == 1) {
            EXPECT_EQ(Info.BatchCode, nullptr);
        } else {
            ASSERT_NE(Info.BatchCode, nullptr);
            EXPECT_NE(Info.BatchCode, Info.Index32BatchFunction);
            EXPECT_EQ(Info.BatchSimdLanes, Width);
            EXPECT_NE(Info.BatchHasBoundCheck, 0u);
            EXPECT_NE(Info.BatchHasBackEdge, 0u);

            // A sentinel distinguishes actual dispatch from a correct
            // scalar loop. A shorter legacy state must ignore the slot.
            auto Stub = +[](const ULONG *, PULONG Out, SIZE_T Count) {
                std::fill_n(Out, Count, 0x71ee1359u);
            };
            auto Hook = reinterpret_cast<void *>(Stub);
            auto Saved = ExchangeRawDogOutputBatch(Table, Hook, 1);
            auto Legacy = Read(Table, Keys.data(), 65, Values.data());
            ExchangeRawDogOutputBatch(Table, Hook, 0);
            auto Native = Read(Table, Keys.data(), 65, Values.data() + 65);
            ExchangeRawDogOutputBatch(Table, Saved, 0);
            ASSERT_EQ(Legacy, S_OK);
            ASSERT_EQ(Native, S_OK);
            EXPECT_TRUE(std::equal(Values.begin(), Values.begin() + 65,
                                   Expected.begin()));
            EXPECT_TRUE(std::all_of(Values.begin() + 65, Values.begin() + 130,
                                    [](uint32_t X) { return X == 0x71ee1359u; }));
#ifdef _WIN32
            DWORD64 ImageBase = 0;
            EXPECT_NE(RtlLookupFunctionEntry(
                          reinterpret_cast<DWORD64>(Info.BatchCode),
                          &ImageBase, nullptr), nullptr);
#endif
        }
        Check();
    }
#else
    (void)Context;
#endif
}

TEST_F(OnlineOutputTests, FastRangeOutputsAndRanks)
{
    constexpr uint32_t Count = 257;
    std::vector<uint32_t> Keys(Count);
    std::vector<uint64_t> Wide(Count);
    std::vector<uint32_t> Expected(Count);

    for (uint32_t I = 0; I < Count; I++) {
        Keys[I] = static_cast<uint32_t>(Mix64(I));
        Expected[I] = I % 3 == 0 ? UINT32_MAX :
                      I % 3 == 1 ? 0 : I * 2654435761u;
    }
    std::sort(Keys.begin(), Keys.end());
    Keys.front() = 0;
    Keys.back() = UINT32_MAX;
    for (uint32_t I = 0; I < Count; I++) {
        Wide[I] = uint64_t(Keys[I]) << 32;
    }
    ASSERT_EQ(PhOnlineJitSetFastRangeOptions(Context, 0.75, 2.0, 0), S_OK);

    for (auto Hash : {PhOnlineJitHashMultiplyShiftR,
                      PhOnlineJitHashMultiplyShiftRX,
                      PhOnlineJitHashMulshrolate2RX,
                      PhOnlineJitHashMulshrolate4RX,
                      PhOnlineJitHashXorShiftMultiplyRX,
                      PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
        SCOPED_TRACE(Hash);
        for (auto Width : {2u, 4u}) {
            SCOPED_TRACE(Width);
            auto Options = Flags;
            Options.NoAssigned16 = Width == 4;
            for (bool IsWide : {false, true}) {
                SCOPED_TRACE(IsWide);
                PH_ONLINE_JIT_TABLE *Raw = nullptr;
                {
                    auto Values = Expected;
                    auto Status = IsWide ?
                        PhOnlineJitCreateTable64WithOutputs32(
                            Context, Hash, Wide.data(), Count, &Options,
                            Values.data(), &Raw) :
                        PhOnlineJitCreateTable32WithOutputs32(
                            Context, Hash, Keys.data(), Count, &Options,
                            Values.data(), &Raw);
                    ASSERT_EQ(Status, S_OK);
                    EXPECT_EQ(Values, Expected);
                    std::fill(Values.begin(), Values.end(), 42u);
                }
                OnlineTable Table(Raw, PhOnlineJitReleaseTable);
                PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Desc{};
                const uint32_t *Labels = nullptr;
                size_t Size = 0;
                uint32_t Value = 0;

                Desc.SizeOfStruct = sizeof(Desc);
                ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(Raw, &Desc), S_OK);
                ASSERT_EQ(Desc.Info.AssignedElementSizeInBytes, Width);
                ASSERT_EQ(PhOnlineJitGetOutputLabels32(Raw, &Labels, &Size),
                          S_OK);
                ASSERT_NE(Labels, nullptr);
                ASSERT_EQ(Size, Desc.Info.NumberOfTableElements);
                if (!IsWide) {
                    EXPECT_EQ(PhOnlineJitGetOutput32(Raw, 1ULL << 32, &Value),
                              E_INVALIDARG);
                }
                if (IsWide) {
                    EXPECT_EQ(PhOnlineJitGetOutput32BatchForKeys32(
                                  Raw, Keys.data(), 1, &Value),
                              PH_E_NOT_IMPLEMENTED);
                    CheckOutputBatches(Context, Raw, Wide, Expected,
                                       PhOnlineJitGetOutput32BatchForKeys64,
                                       PhOnlineJitIndex64Batch);
                } else {
                    EXPECT_EQ(PhOnlineJitGetOutput32BatchForKeys64(
                                  Raw, Wide.data(), 1, &Value),
                              PH_E_NOT_IMPLEMENTED);
                    CheckOutputBatches(Context, Raw, Keys, Expected,
                                       PhOnlineJitGetOutput32BatchForKeys32,
                                       PhOnlineJitIndex32Batch);
                }
                for (uint32_t I = 0; I < Count; I++) {
                    uint32_t Rank = UINT32_MAX;
                    uint64_t Key = IsWide ? Wide[I] : Keys[I];
                    ASSERT_EQ(PhOnlineJitGetOutput32(Raw, Key, &Value), S_OK);
                    ASSERT_EQ(Value, Expected[I]);
                    ASSERT_EQ(IsWide ? PhOnlineJitIndex64(Raw, Wide[I], &Rank) :
                                       PhOnlineJitIndex32(Raw, Keys[I], &Rank),
                              S_OK);
                    ASSERT_EQ(Rank, I);

                    // Check the exposed labels independently of GetOutput32.
                    // All wide keys project back to the original 32-bit keys.
                    if (Hash == PhOnlineJitHashMultiplyShiftRX) {
                        auto Vertex = [&](uint32_t Seed, uint32_t Bank) {
                            return (uint64_t(Keys[I] * Seed) * Bank) >> 32;
                        };
                        auto U = Vertex(Desc.Info.Seed1, Desc.SecondOffset);
                        auto V = Vertex(Desc.Info.Seed2, Desc.Info.HashMask) +
                                 Desc.SecondOffset;
                        ASSERT_LT(U, Size);
                        ASSERT_LT(V, Size);
                        ASSERT_EQ(Labels[U] + Labels[V], Expected[I]);
                    }
                }
            }
        }
    }
}

#ifdef PH_HAS_RAWDOG_JIT
TEST_F(OnlineOutputTests, CompilePreservesLabelsAndBatchRanks)
{
    constexpr uint32_t Count = 65537;
    auto Keys = MakeDownsized64Keys(Count);
    std::vector<uint32_t> Values(Count, UINT32_MAX);
    std::vector<uint32_t> Ranks(Count);
    PH_ONLINE_JIT_TABLE *Raw = nullptr;
    const uint32_t *Before = nullptr;
    const uint32_t *After = nullptr;
    size_t Size = 0;
    size_t NewSize = 0;

    Values.back() = 0;
    ASSERT_EQ(PhOnlineJitCreateTable64WithOutputs32(
                  Context, PhOnlineJitHashXorShiftMultiplyRX, Keys.data(),
                  Count, &Flags, Values.data(), &Raw), S_OK);
    OnlineTable Table(Raw, PhOnlineJitReleaseTable);
    ASSERT_EQ(PhOnlineJitGetOutputLabels32(Raw, &Before, &Size), S_OK);
    ASSERT_EQ(PhOnlineJitCompileTable(Context, Raw, PhOnlineJitBackendRawDogJit,
                                      1, PhOnlineJitMaxIsaAuto), S_OK);
    ASSERT_EQ(PhOnlineJitGetOutputLabels32(Raw, &After, &NewSize), S_OK);
    EXPECT_EQ(Before, After);
    EXPECT_EQ(Size, NewSize);
    ASSERT_EQ(PhOnlineJitIndex64Batch(Raw, Keys.data(), Count, Ranks.data()),
              S_OK);
    for (uint32_t I = 0; I < Count; I++) {
        uint32_t Rank;
        uint32_t Value;
        ASSERT_EQ(PhOnlineJitIndex64(Raw, Keys[I], &Rank), S_OK);
        ASSERT_EQ(Rank, I);
        ASSERT_EQ(PhOnlineJitGetOutput32(Raw, Keys[I], &Value), S_OK);
        ASSERT_EQ(Value, Values[I]);
        ASSERT_EQ(Ranks[I], I);
    }
}
#endif

TEST_F(OnlineOutputTests, RejectInvalidOutputRequests)
{
    constexpr auto Hash = PhOnlineJitHashMultiplyShiftRX;
    const uint32_t Keys[] = {1, 2, 4, 8};
    const uint64_t Unsorted[] = {8, 4, 2, 1};
    const uint32_t Values[] = {7, 7, 0, UINT32_MAX};
    PH_ONLINE_JIT_TABLE *Raw = nullptr;
    const uint32_t *Labels = nullptr;
    size_t Size = 0;
    uint32_t Value = 0;

    ASSERT_EQ(PhOnlineJitCreateTable32Ex(Context, Hash, Keys, 4, &Flags,
                                         &Raw), S_OK);
    OnlineTable Ordinary(Raw, PhOnlineJitReleaseTable);
    EXPECT_EQ(PhOnlineJitGetOutput32(Raw, 1, &Value), E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitGetOutput32BatchForKeys32(Raw, Keys, 1, &Value),
              E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitGetOutput32BatchForKeys64(nullptr, nullptr, 0, nullptr),
              E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitGetOutputLabels32(Raw, &Labels, &Size), E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitCreateTable64WithOutputs32(
                  Context, Hash, Unsorted, 4, &Flags, Values, &Raw),
              PH_E_KEYS_NOT_SORTED);
    EXPECT_EQ(Raw, nullptr);

    auto Reject = [&](PCPH_ONLINE_JIT_CREATE_FLAGS Options, const uint32_t *Input) {
        auto Out = Ordinary.get();
        EXPECT_EQ(PhOnlineJitCreateTable32WithOutputs32(
                      Context, Hash, Keys, 4, Options, Input, &Out),
                  E_INVALIDARG);
        EXPECT_EQ(Out, nullptr);
    };
    Reject(&Flags, nullptr);
    Reject(nullptr, Values);
    Reject(&Modes.Sorted, Values);
    Reject(&Modes.Fast, Values);
    auto Invalid = Flags;
    Invalid.SortKeys = 1;
    Reject(&Invalid, Values);
    Invalid = Flags;
    Invalid.PreserveKeyOrder = 1;
    Reject(&Invalid, Values);
    Invalid = Flags;
    Invalid.CompactPilot = 1;
    Reject(&Invalid, Values);
    Invalid = Flags;
    Invalid.CudaSolve = 1;
    Reject(&Invalid, Values);
    Invalid = Flags;
    Invalid.Reserved = 1;
    Reject(&Invalid, Values);
    ASSERT_EQ(PhOnlineJitSetMaxConcurrency(Context, 2), S_OK);
    Reject(&Flags, Values);
    ASSERT_EQ(PhOnlineJitSetMaxConcurrency(Context, 1), S_OK);
    ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(
                  Context, PhOnlineJitBestCoverageLowestEndpointUsedCacheLines,
                  16, nullptr, Keys, 1), S_OK);
    Reject(&Flags, Values);
}

class OnlineBestGraphTests : public ::testing::Test {
protected:
    static constexpr auto Hash = PhOnlineJitHashMultiplyShiftRX;
    static constexpr auto Endpoint =
        PhOnlineJitBestCoverageLowestEndpointUsedCacheLines;
    PH_ONLINE_JIT_BEST_GRAPH_FLAGS Fixed{};
    static constexpr uint32_t Attempts = 128;
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    std::vector<uint32_t> Keys;

    void SetUp() override
    {
        Fixed.FixedAttempts = 1;
        ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
        ASSERT_EQ(PhOnlineJitSetMaxConcurrency(Context, 1), S_OK);
        ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(
                      Context, 0x1a2b3c4d5e6f7890ULL, 1), S_OK);

        // Below the CLI's default 512-key threshold. Keep input order.
        for (uint32_t Index = 1; Index <= 257; Index++) {
            Keys.push_back(static_cast<uint32_t>(Mix64(Index)));
        }
    }

    void TearDown() override
    {
        PhOnlineJitClose(Context);
    }

    OnlineTable Create32(
        bool FastRange = false,
        PH_ONLINE_JIT_HASH_FUNCTION Function = Hash
        )
    {
        PH_ONLINE_JIT_TABLE *Table = nullptr;

        auto Flags = Modes.Preserve;
        Flags.FastRange = FastRange;
        EXPECT_EQ(PhOnlineJitCreateTable32Ex(Context, Function, Keys.data(),
                                            Keys.size(), &Flags,
                                            &Table), S_OK);
        return OnlineTable(Table, PhOnlineJitReleaseTable);
    }

    void CheckSearch(PH_ONLINE_JIT_TABLE *Table)
    {
        PH_ONLINE_JIT_TABLE_METRICS Metrics{};

        ASSERT_EQ(PhOnlineJitGetTableMetrics(Table, &Metrics), S_OK);
        EXPECT_EQ(Metrics.NumberOfAttempts, Attempts);
        EXPECT_GT(Metrics.NumberOfSolutionsFound, 1u);
    }

    void CheckOrdinals(
        PH_ONLINE_JIT_TABLE *Table,
        PH_ONLINE_JIT_BACKEND Backend = PhOnlineJitBackendAuto
        )
    {
#if defined(PH_HAS_RAWDOG_JIT) || defined(PH_HAS_LLVM)
        PH_ONLINE_JIT_INDEX32_FN Function = nullptr;

        ASSERT_EQ(PhOnlineJitCompileTable(Context, Table, Backend, 1,
                                          PhOnlineJitMaxIsaAuto), S_OK);
        ASSERT_EQ(PhOnlineJitGetScalarIndex32Function(Table, &Function), S_OK);
        ASSERT_NE(Function, nullptr);
#else
        (void)Backend;
#endif
        for (uint32_t Index = 0; Index < Keys.size(); Index++) {
            uint32_t Slot = UINT32_MAX;

            ASSERT_EQ(PhOnlineJitIndex32(Table, Keys[Index], &Slot), S_OK);
            ASSERT_EQ(Slot, Index);
#if defined(PH_HAS_RAWDOG_JIT) || defined(PH_HAS_LLVM)
            ASSERT_EQ(Function(Keys[Index]), Slot);
#endif
        }
    }
};

TEST_F(OnlineBestGraphTests, DisjointPhasesReduceEndpointLinesAndKeepOrdinals)
{
    std::vector<uint32_t> Hot[] = {
        {Keys.begin(), Keys.begin() + 16},
        {Keys.end() - 16, Keys.end()}
    };
    PH_ONLINE_JIT_TABLE_INFO Baseline{}, Selected[2]{};
    auto First = Create32();
    std::vector<OnlineTable> Tables;

    ASSERT_NE(First, nullptr);
    ASSERT_EQ(PhOnlineJitGetTableInfo(First.get(), &Baseline), S_OK);
    for (size_t Phase = 0; Phase < 2; Phase++) {
        auto Copy = Hot[Phase];

        std::sort(Copy.begin(), Copy.end());
        ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(
                      Context, Endpoint, Attempts, &Fixed, Copy.data(),
                      Copy.size()), S_OK);
        std::fill(Copy.begin(), Copy.end(), 0u);
        Tables.push_back(Create32());
        ASSERT_NE(Tables.back(), nullptr);
        CheckSearch(Tables.back().get());
        ASSERT_EQ(PhOnlineJitGetTableInfo(Tables.back().get(),
                                          &Selected[Phase]), S_OK);
    }
    ASSERT_EQ(PhOnlineJitClearBestGraphOptions(Context), S_OK);

    //
    // Each phase should beat both the initial and the other phase's graph.
    // Both tables remain callable after clearing the creation options.
    //
    for (size_t Phase = 0; Phase < 2; Phase++) {
        auto Before = EndpointLines(Baseline, Hot[Phase]);
        auto After = EndpointLines(Selected[Phase], Hot[Phase]);

        SCOPED_TRACE(Phase);
        RecordProperty(Phase ? "FirstB" : "FirstA", std::to_string(Before));
        RecordProperty(Phase ? "BestB" : "BestA", std::to_string(After));
        EXPECT_LT(After, Before);
        EXPECT_LT(After, EndpointLines(Selected[1 - Phase], Hot[Phase]));
        CheckOrdinals(Tables[Phase].get());
    }
}

TEST_F(OnlineBestGraphTests, ValidateAndReuseOptions)
{
    constexpr auto Required =
        PhOnlineJitBestCoverageLowestCacheLinesForKeysSubset;
    constexpr auto None = PhOnlineJitBestCoverageNone;
    PH_ONLINE_JIT_BEST_GRAPH_FLAGS Tune{};
    Tune.TuneBestGraph = 1;
    PH_ONLINE_JIT_BEST_GRAPH_FLAGS Score{};
    Score.TuneWithScore = 1;
    PH_ONLINE_JIT_BEST_GRAPH_FLAGS Five{};
    Five.Shortlist5 = 1;
    PH_ONLINE_JIT_BEST_GRAPH_FLAGS Invalid{};
    Invalid.Unused = 1;
    const uint32_t Duplicate[] = {1, 1};
    const uint64_t Descending[] = {2, 1};
    PH_ONLINE_JIT_TABLE *Table = nullptr;
    auto Set = [&](uint32_t Type, uint32_t Budget,
                   PCPH_ONLINE_JIT_BEST_GRAPH_FLAGS Flags) {
        return PhOnlineJitSetBestGraphOptions32(Context, Type, Budget, Flags,
                                               nullptr, 0);
    };

    std::vector<uint32_t> Probes(Keys.begin(), Keys.begin() + 16);
    std::sort(Probes.begin(), Probes.end());
    ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(
                  Context, Endpoint, Attempts, &Fixed, Probes.data(),
                  Probes.size()), S_OK);
    std::fill(Probes.begin(), Probes.end(), 0);
    auto Snapshot = [&](PH_ONLINE_JIT_TABLE_INFO &Info) {
        auto Search = Create32();

        ASSERT_NE(Search, nullptr);
        CheckSearch(Search.get());
        ASSERT_EQ(PhOnlineJitGetTableInfo(Search.get(), &Info), S_OK);
    };
    PH_ONLINE_JIT_TABLE_INFO Before{}, After{};
    ASSERT_NO_FATAL_FAILURE(Snapshot(Before));

    EXPECT_EQ(PhOnlineJitClearBestGraphOptions(nullptr), E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitSetBestGraphOptions32(nullptr, Endpoint, 1, nullptr,
                                               nullptr, 0), E_INVALIDARG);
    EXPECT_EQ(Set(UINT32_MAX, 1, nullptr), E_INVALIDARG);
    EXPECT_EQ(Set(Endpoint, 0, &Fixed), E_INVALIDARG);
    EXPECT_EQ(Set(Endpoint, 1, &Invalid), E_INVALIDARG);
    EXPECT_EQ(Set(Endpoint, 1, &Five), E_INVALIDARG);
    EXPECT_EQ(Set(Endpoint, 1, &Score), E_INVALIDARG);
    Score.Shortlist5 = 1;
    EXPECT_EQ(Set(PhOnlineJitBestCoverageLowestWindowedEndpointCacheLines,
                  1, &Score), E_INVALIDARG);
    for (auto Type : {Required,
                      PhOnlineJitBestCoverageLowestGpuSectorsThenCacheLines,
                      PhOnlineJitBestCoverageLowestGpuSectorsForKeysSubset}) {
        EXPECT_EQ(Set(Type, 1, nullptr), E_INVALIDARG);
    }
    EXPECT_EQ(Set(None, 0, &Tune), E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitSetBestGraphOptions32(
                  Context, Endpoint, 1, &Fixed, nullptr, 1), E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitSetBestGraphOptions32(
                  Context, Endpoint, 1, &Fixed, Duplicate, UINT64_MAX),
              E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitSetBestGraphOptions32(
                  Context, Endpoint, 1, &Fixed, Duplicate, 2),
              PH_E_INVALID_KEYS_SUBSET);
    EXPECT_EQ(PhOnlineJitSetBestGraphOptions64(
                  Context, Endpoint, 1, &Fixed, Descending, 2),
              PH_E_INVALID_KEYS_SUBSET);
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(Context, Hash, Keys.data(),
                                        Keys.size(), &Modes.Pilot, &Table),
              E_INVALIDARG);
    EXPECT_EQ(Table, nullptr);

    // Invalid requests must leave the copied probes and budget intact.
    ASSERT_NO_FATAL_FAILURE(Snapshot(After));
    EXPECT_EQ(Before.Seed1, After.Seed1);
    EXPECT_EQ(Before.Seed2, After.Seed2);
    EXPECT_EQ(Before.Seed3, After.Seed3);

    // Replace the subset with a bounded tune over the entire table.
    ASSERT_EQ(Set(Endpoint, Attempts, &Tune), S_OK);
    {
        auto Tuned = Create32();
        PH_ONLINE_JIT_TABLE_METRICS Search{};

        ASSERT_NE(Tuned, nullptr);
        ASSERT_EQ(PhOnlineJitGetTableMetrics(Tuned.get(), &Search), S_OK);
        EXPECT_GT(Search.NumberOfSolutionsFound, 1u);
        EXPECT_LE(Search.NumberOfAttempts, Attempts);
    }
    ASSERT_EQ(Set(None, 0, nullptr), S_OK);
    auto First = Create32();
    PH_ONLINE_JIT_TABLE_METRICS Metrics{};

    ASSERT_NE(First, nullptr);
    ASSERT_EQ(PhOnlineJitGetTableMetrics(First.get(), &Metrics), S_OK);
    EXPECT_EQ(Metrics.NumberOfSolutionsFound, 1u);
    EXPECT_LT(Metrics.NumberOfAttempts, Attempts);
}

TEST_F(OnlineBestGraphTests, BoundedSearchAcrossPredicates)
{
    std::vector<uint32_t> Probes(Keys.begin(), Keys.begin() + 16);

    std::sort(Probes.begin(), Probes.end());
    for (auto Type : {PhOnlineJitBestCoverageHighestScore,
                      PhOnlineJitBestCoverageHighestRank,
                      PhOnlineJitBestCoverageHighestEndpointReadConcentration,
                      PhOnlineJitBestCoverageLowestWindowedEndpointPages,
                      PhOnlineJitBestCoverageLowestSimulatedDtlbMisses,
                      PhOnlineJitBestCoverageHighestSameCacheLineKeys,
                      PhOnlineJitBestCoverageHighestGpuSectorScore,
                      PhOnlineJitBestCoverageLowestGpuSectorsThenCacheLines,
                      PhOnlineJitBestCoverageLowestCacheLinesForKeysSubset,
                      PhOnlineJitBestCoverageLowestGpuSectorsForKeysSubset}) {
        PH_ONLINE_JIT_TABLE_METRICS Metrics{};

        SCOPED_TRACE(Type);
        ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(Context, Type, 16, nullptr,
                                                   Probes.data(),
                                                   Probes.size()), S_OK);
        auto Table = Create32();
        ASSERT_NE(Table, nullptr);
        ASSERT_EQ(PhOnlineJitGetTableMetrics(Table.get(), &Metrics), S_OK);
        EXPECT_GE(Metrics.NumberOfSolutionsFound, 1u);
        EXPECT_LE(Metrics.NumberOfAttempts, 16u);
    }
}

TEST_F(OnlineBestGraphTests, TuneClassicFastRangeAndL1)
{
    auto Tuned = Fixed;
    Tuned.TuneBestGraph = 1;
    Tuned.Shortlist5 = 1;
    auto Scored = Fixed;
    Scored.TuneWithScore = 1;
    constexpr auto Hardware =
        PhOnlineJitBestCoverageHighestHardwareLocalityScore;
    constexpr auto Window =
        PhOnlineJitBestCoverageLowestWindowedEndpointCacheLines;
    std::vector<uint32_t> Probes(Keys.begin(), Keys.begin() + 32);

    std::sort(Probes.begin(), Probes.end());
    for (auto Preset : {PhOnlineJitFastRangePresetNone,
                        PhOnlineJitFastRangePresetL1}) {
        ASSERT_EQ(PhOnlineJitSetFastRangeOptions(Context, 0, 0, Preset), S_OK);
        for (bool FastRange : {false, true}) {
            if (Preset && FastRange) {
                continue;
            }
            for (auto Options : {Fixed, Tuned, Scored}) {
                auto Type = Options.TuneWithScore ? Window :
                            Options.TuneBestGraph ? Endpoint : Hardware;
                PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Layout{};

                SCOPED_TRACE(Preset);
                SCOPED_TRACE(FastRange);
                SCOPED_TRACE(FlagWord(Options));
                ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(
                              Context, Type, Attempts, &Options, Probes.data(),
                              Probes.size()), S_OK);
                auto Table = Create32(FastRange);
                ASSERT_NE(Table, nullptr);
                CheckSearch(Table.get());
                Layout.SizeOfStruct = sizeof(Layout);
                ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(Table.get(),
                                                            &Layout), S_OK);
                EXPECT_EQ(Layout.Flags.FastRange, Preset || FastRange);
#ifdef PH_HAS_RAWDOG_JIT
                CheckOrdinals(Table.get());
#endif
            }
        }
    }
}

TEST_F(OnlineBestGraphTests, DownsizedAddressesUseProjectedSubset)
{
    std::vector<uint64_t> Addresses;
    PH_ONLINE_JIT_TABLE *Raw = nullptr;
    PH_ONLINE_JIT_TABLE_INFO Wide{}, Narrow{};
    PH_ONLINE_JIT_INDEX32_FN Function = [](uint32_t Key) { return Key; };

    // The OR bitmap keeps the twelve high bits and bits 4 through 13.
    Keys.clear();
    for (uint32_t Index = 0; Index <= 256; Index++) {
        Addresses.push_back(0x00007ff800001000ULL + Index * 16);
        Keys.push_back(0x3ffd00u + Index);
    }
    // Distinct probes can collide when the input keeps no low address bits.
    const uint64_t Aliases[] = {Addresses[0], Addresses[0] + 1};
    ASSERT_EQ(PhOnlineJitSetBestGraphOptions64(
                  Context, Endpoint, Attempts, &Fixed, Aliases, 2), S_OK);
    EXPECT_EQ(PhOnlineJitCreateTable64(Context, Hash, Addresses.data(),
                                      Addresses.size(), &Raw),
              PH_E_INVALID_KEYS_SUBSET);
    EXPECT_EQ(Raw, nullptr);

    std::vector<uint64_t> Probes(Addresses.begin(), Addresses.begin() + 16);
    ASSERT_EQ(PhOnlineJitSetBestGraphOptions64(
                  Context, Endpoint, Attempts, &Fixed, Probes.data(),
                  Probes.size()), S_OK);
    std::fill(Probes.begin(), Probes.end(), 0);
    EXPECT_EQ(PhOnlineJitCreateTable32(Context, Hash, Keys.data(), Keys.size(),
                                      &Raw), E_INVALIDARG);
    EXPECT_EQ(Raw, nullptr);
    ASSERT_EQ(PhOnlineJitCreateTable64(Context, Hash, Addresses.data(),
                                      Addresses.size(), &Raw), S_OK);
    OnlineTable Table(Raw, PhOnlineJitReleaseTable);
    CheckSearch(Table.get());
    ASSERT_EQ(PhOnlineJitGetTableInfo(Table.get(), &Wide), S_OK);
    EXPECT_EQ(Wide.DownsizeBitmap, 0x00007ff800003ff0ULL);

    ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(
                  Context, Endpoint, Attempts, &Fixed, Keys.data(), 16), S_OK);
    auto Projected = Create32();
    ASSERT_NE(Projected, nullptr);
    ASSERT_EQ(PhOnlineJitGetTableInfo(Projected.get(), &Narrow), S_OK);
    EXPECT_EQ(Wide.Seed1, Narrow.Seed1);
    EXPECT_EQ(Wide.Seed2, Narrow.Seed2);
    EXPECT_EQ(Wide.Seed3, Narrow.Seed3);

#if defined(PH_HAS_RAWDOG_JIT) || defined(PH_HAS_LLVM)
    ASSERT_EQ(PhOnlineJitCompileTable(Context, Table.get(),
                                      PhOnlineJitBackendAuto, 1,
                                      PhOnlineJitMaxIsaAuto), S_OK);
#endif
    EXPECT_EQ(PhOnlineJitGetScalarIndex32Function(Table.get(), &Function),
              PH_E_NOT_IMPLEMENTED);
    EXPECT_EQ(Function, nullptr);
    for (uint32_t Index = 0; Index < Addresses.size(); Index++) {
        uint32_t Slot = UINT32_MAX;

        ASSERT_EQ(PhOnlineJitIndex64(Table.get(), Addresses[Index], &Slot),
                  S_OK);
        ASSERT_EQ(Slot, Index);
    }
}

TEST_F(OnlineBestGraphTests, ScalarEntriesAcrossHashesAndBackends)
{
    for (auto Algorithm : {PhOnlineJitHashMultiplyShiftR, Hash,
                           PhOnlineJitHashMulshrolate2RX,
                           PhOnlineJitHashMulshrolate4RX,
                           PhOnlineJitHashXorShiftMultiplyRX,
                           PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
        auto Table = Create32(false, Algorithm);
        PH_ONLINE_JIT_INDEX32_FN Function = [](uint32_t Key) { return Key; };

        SCOPED_TRACE(Algorithm);
        ASSERT_NE(Table, nullptr);
        EXPECT_EQ(PhOnlineJitGetScalarIndex32Function(Table.get(), nullptr),
                  E_INVALIDARG);
        EXPECT_EQ(PhOnlineJitGetScalarIndex32Function(Table.get(), &Function),
                  PH_E_NOT_IMPLEMENTED);
        EXPECT_EQ(Function, nullptr);
#ifdef PH_HAS_RAWDOG_JIT
        CheckOrdinals(Table.get(), PhOnlineJitBackendRawDogJit);
#endif
#ifdef PH_HAS_LLVM
        CheckOrdinals(Table.get(), PhOnlineJitBackendLlvmJit);
#endif
    }
}

TEST_F(OnlineBestGraphTests, RejectPilotAndProjectedScalarEntries)
{
    std::vector<PH_KEY128> Pairs;
    PH_ONLINE_JIT_TABLE *Raw = nullptr;
    PH_ONLINE_JIT_INDEX32_FN Function = [](uint32_t Key) { return Key; };

    EXPECT_EQ(PhOnlineJitGetScalarIndex32Function(nullptr, &Function),
              E_INVALIDARG);
    EXPECT_EQ(Function, nullptr);
    for (auto Key : Keys) {
        Pairs.push_back({Key, 0});
    }
    ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(
                  Context, Endpoint, Attempts, &Fixed, Keys.data(), 1), S_OK);
    EXPECT_EQ(PhOnlineJitCreateTable128(Context, Hash, Pairs.data(),
                                       Pairs.size(), &Raw), E_INVALIDARG);
    EXPECT_EQ(Raw, nullptr);
    ASSERT_EQ(PhOnlineJitClearBestGraphOptions(Context), S_OK);
    ASSERT_EQ(PhOnlineJitCreateTable128(Context, Hash, Pairs.data(),
                                       Pairs.size(), &Raw), S_OK);
    OnlineTable Projected(Raw, PhOnlineJitReleaseTable);
#ifdef PH_HAS_RAWDOG_JIT
    ASSERT_EQ(PhOnlineJitCompileTable(Context, Projected.get(),
                                      PhOnlineJitBackendRawDogJit, 1,
                                      PhOnlineJitMaxIsaAuto), S_OK);
#endif
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(
                  Context, Hash, Keys.data(), Keys.size(),
                  &Modes.Pilot, &Raw), S_OK);
    OnlineTable Pilot(Raw, PhOnlineJitReleaseTable);
    for (auto Table : {Pilot.get(), Projected.get()}) {
        Function = [](uint32_t Key) { return Key; };
        EXPECT_EQ(PhOnlineJitGetScalarIndex32Function(Table, &Function),
                  PH_E_NOT_IMPLEMENTED);
        EXPECT_EQ(Function, nullptr);
    }
}

}  // namespace

TEST(PerfectHashOnlineJitTests, AsymmetricFastRangeOptions) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  PH_ONLINE_JIT_CREATE_FLAGS skew{};
  skew.CacheSkew = 1;
  PH_ONLINE_JIT_CREATE_FLAGS disable{};
  disable.DisableCacheSkew = 1;
  constexpr auto hash = PhOnlineJitHashMulshrolate4RX;

  ASSERT_EQ(PhOnlineJitSetFastRangeOptions(raw, 0.75, 2, 0), S_OK);
  EXPECT_EQ(PhOnlineJitSetFastRangeOptions(nullptr, 0, 0, 0), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitSetFastRangeOptions(raw, 0, 0, 5), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitSetFastRangeOptions(raw, 1, 0, 1), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitSetFastRangeOptions(raw, 0, -1, 0), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitSetFastRangeOptions(
                raw, std::numeric_limits<double>::quiet_NaN(), 0, 0),
            E_INVALIDARG);

  std::vector<uint32_t> keys(25001);
  for (uint32_t i = 0; i < keys.size(); ++i) {
    keys[i] = i * 2654435761u;
  }
  PH_ONLINE_JIT_TABLE *table = nullptr;
  auto conflict = skew;
  conflict.DisableCacheSkew = 1;
  for (auto flags : {conflict, Modes.Pilot}) {
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, keys.data(), keys.size(),
                                         &flags, &table), E_INVALIDARG);
    EXPECT_EQ(table, nullptr);
  }
  auto check = [&](const PH_ONLINE_JIT_CREATE_FLAGS &flags, bool unequal, bool skewed) {
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, keys.data(), keys.size(),
                                         &flags, &table), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        owner(table, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d{};
    d.SizeOfStruct = sizeof(d);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(table, &d), S_OK);
    ASSERT_TRUE(d.Flags.FastRange);
    EXPECT_EQ(d.Info.NumberOfTableElements, uint64_t(d.SecondOffset) + d.Info.HashMask);
    EXPECT_EQ(d.SecondOffset != d.Info.HashMask, unequal);
    PH_ONLINE_JIT_TABLE_METRICS metrics{};
    metrics.Flags.AsULong = UINT32_MAX;
    ASSERT_EQ(PhOnlineJitGetTableMetrics(table, &metrics), S_OK);
    PH_ONLINE_JIT_CREATE_FLAGS expected{};
    expected.Bipartite = 1;
    expected.FastRange = 1;
    expected.CacheSkew = skewed;
    EXPECT_EQ(FlagWord(metrics.Flags), FlagWord(expected));
    if (skewed && uint64_t(d.SecondOffset) * d.Info.AssignedElementSizeInBytes >
                      32u * 1024u) {
      EXPECT_EQ((uint64_t(d.SecondOffset) * d.Info.AssignedElementSizeInBytes)
                    % 4096u, 2112u);
    }
  };
  check(Modes.Plain, true, true);
  check(disable, true, false);
  ASSERT_EQ(PhOnlineJitSetFastRangeOptions(raw, 0, 0, PhOnlineJitFastRangePresetL3),
            S_OK);
  check(Modes.Plain, true, true);
  ASSERT_EQ(PhOnlineJitSetFastRangeOptions(raw, 0, 0, 0), S_OK);
  check(Modes.Fast, false, true);
  disable.FastRange = 1;
  check(disable, false, false);
  check(skew, false, true);

  // Below the 32 KiB Bank-1 threshold, automatic FastRange leaves Bank 1
  // uninflated (UsingCacheSkew == false), while explicit CACHE_SKEW still
  // rounds Bank 1 up to a 64-byte cache line.
  std::vector<uint32_t> tiny(1000);
  for (uint32_t i = 0; i < tiny.size(); ++i) {
    tiny[i] = i * 2654435761u;
  }
  ASSERT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, tiny.data(), tiny.size(),
                                       &Modes.Fast, &table), S_OK);
  {
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        owner(table, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d{};
    d.SizeOfStruct = sizeof(d);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(table, &d), S_OK);
    EXPECT_EQ(d.SecondOffset, 1072u);
    EXPECT_EQ(d.SecondOffset, d.Info.HashMask);
    PH_ONLINE_JIT_TABLE_METRICS metrics{};
    ASSERT_EQ(PhOnlineJitGetTableMetrics(table, &metrics), S_OK);
    EXPECT_FALSE(metrics.Flags.CacheSkew);
  }
  skew.FastRange = 1;
  ASSERT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, tiny.data(), tiny.size(),
                                       &skew, &table), S_OK);
  {
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        owner(table, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d{};
    d.SizeOfStruct = sizeof(d);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(table, &d), S_OK);
    EXPECT_EQ(d.SecondOffset, 1088u);
    EXPECT_EQ(d.SecondOffset, d.Info.HashMask);
    PH_ONLINE_JIT_TABLE_METRICS metrics{};
    ASSERT_EQ(PhOnlineJitGetTableMetrics(table, &metrics), S_OK);
    EXPECT_TRUE(metrics.Flags.CacheSkew);
  }
}

TEST(PerfectHashOnlineJitTests, QueryRecommendedCpuAffinityReadOnly) {
  EXPECT_EQ(PhOnlineJitQueryRecommendedCpuAffinityForSize(1024u, nullptr),
            E_INVALIDARG);
  PH_ONLINE_JIT_CPU_AFFINITY_INFO bad{};
  bad.SizeOfStruct = 4u;
  EXPECT_EQ(PhOnlineJitQueryRecommendedCpuAffinityForSize(1024u, &bad),
            E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitGetTableRecommendedCpuAffinity(nullptr, &bad),
            E_INVALIDARG);

#if defined(__linux__)
  cpu_set_t before{};
  ASSERT_EQ(sched_getaffinity(0, sizeof(before), &before), 0);
#endif

  PH_ONLINE_JIT_CPU_AFFINITY_INFO small_info{};
  ASSERT_EQ(PhOnlineJitQueryRecommendedCpuAffinityForSize(64u * 1024u,
                                                          &small_info),
            S_OK);
  EXPECT_EQ(small_info.SizeOfStruct, sizeof(small_info));
  EXPECT_EQ(small_info.WorkingSetSizeInBytes, 64u * 1024u);

  PH_ONLINE_JIT_CPU_AFFINITY_INFO large_info{};
  large_info.SizeOfStruct = sizeof(large_info);
  ASSERT_EQ(PhOnlineJitQueryRecommendedCpuAffinityForSize(64u * 1024u * 1024u,
                                                          &large_info),
            S_OK);
  EXPECT_EQ(large_info.WorkingSetSizeInBytes, 64u * 1024u * 1024u);

#if defined(PH_WINDOWS) || defined(__linux__)
  EXPECT_TRUE(small_info.Flags.HasRecommendation);
  EXPECT_GE(small_info.PermittedCpuCount, 1u);
  EXPECT_GE(small_info.RecommendedMatchingCpuCount, 1u);
  EXPECT_LE(small_info.RecommendedMatchingCpuCount, small_info.PermittedCpuCount);
  EXPECT_NE(small_info.RecommendedGroupMask, 0ULL);
  EXPECT_NE(small_info.RecommendedCpuId, 0xffffffffu);
  if (small_info.Flags.AsymmetricL3 &&
      small_info.L2MaxCoreSizeInBytes >= 64u * 1024u &&
      large_info.L2MaxCoreSizeInBytes < 64u * 1024u * 1024u) {
    EXPECT_FALSE(small_info.Flags.PreferLargeL3);
    EXPECT_TRUE(large_info.Flags.PreferLargeL3);
  }
#endif

#if defined(__linux__)
  cpu_set_t after{};
  ASSERT_EQ(sched_getaffinity(0, sizeof(after), &after), 0);
  EXPECT_TRUE(CPU_EQUAL(&before, &after));
#endif

  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  std::vector<uint32_t> keys(512);
  for (uint32_t i = 0; i < keys.size(); ++i) {
    keys[i] = (i + 1u) * 2654435761u;
  }
  for (auto flags : {Modes.Fast, Modes.Pilot}) {
    PH_ONLINE_JIT_TABLE *tbl = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(raw,
                                         PhOnlineJitHashMulshrolate2RX,
                                         keys.data(),
                                         keys.size(),
                                         &flags,
                                         &tbl),
              S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        owner(tbl, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_TABLE_METRICS metrics{};
    metrics.SizeOfStruct = sizeof(metrics);
    ASSERT_EQ(PhOnlineJitGetTableMetrics(tbl, &metrics), S_OK);
    PH_ONLINE_JIT_CPU_AFFINITY_INFO tbl_aff{};
    tbl_aff.SizeOfStruct = sizeof(tbl_aff);
    ASSERT_EQ(PhOnlineJitGetTableRecommendedCpuAffinity(tbl, &tbl_aff), S_OK);
    EXPECT_EQ(tbl_aff.WorkingSetSizeInBytes, metrics.TableDataSizeInBytes);
  }
}

TEST(PerfectHashOnlineJitTests, AsymmetricProjectedFixedBanks) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  constexpr auto hash = PhOnlineJitHashMultiplyShiftRX;
  std::vector<uint32_t> keys(129);
  std::vector<PH_KEY128> pairs(keys.size());
  for (uint32_t i = 0; i < keys.size(); ++i) {
    keys[i] = i;
    pairs[i] = {i, 42};
  }

  for (bool skew : {false, true}) {
    PH_ONLINE_JIT_CREATE_FLAGS flags{};
    flags.CacheSkew = skew;
    ASSERT_EQ(PhOnlineJitSetFastRangeOptions(raw, skew ? 0 : 0.5,
                                              skew ? 0 : 2.5, 0), S_OK);
    PH_ONLINE_JIT_TABLE *table = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, keys.data(), keys.size(),
                                         &flags, &table), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        native(table, &PhOnlineJitReleaseTable);
    ASSERT_EQ(PhOnlineJitCreateTable128Ex(raw, hash, pairs.data(), pairs.size(),
                                          &flags, &table), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        projected(table, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR a{}, b{};
    a.SizeOfStruct = b.SizeOfStruct = sizeof(a);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(native.get(), &a), S_OK);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(projected.get(), &b), S_OK);
    EXPECT_EQ(a.SecondOffset, b.SecondOffset);
    EXPECT_EQ(a.Info.HashMask, b.Info.HashMask);
  }

  // Reject a custom bank overflow before scanning the duplicate pair.
  ASSERT_EQ(PhOnlineJitSetFastRangeOptions(raw, UINT32_MAX, 2, 0), S_OK);
  pairs[1] = pairs[0];
  PH_ONLINE_JIT_TABLE *out = nullptr;
  EXPECT_EQ(PhOnlineJitCreateTable128(raw, hash, pairs.data(), pairs.size(),
                                      &out), PH_E_TOO_MANY_VERTICES);
  EXPECT_EQ(out, nullptr);

  // Two 64-element banks cannot hold 129 edges.
  ASSERT_EQ(PhOnlineJitSetFastRangeOptions(raw, 0.25, 0.25, 0), S_OK);
  EXPECT_EQ(PhOnlineJitCreateTable128(raw, hash, pairs.data(), pairs.size(),
                                      &out),
            PH_E_NUM_VERTICES_LESS_THAN_OR_EQUAL_NUM_EDGES);
  EXPECT_EQ(out, nullptr);
  ASSERT_EQ(PhOnlineJitSetFastRangeOptions(raw, 1.0, 1.5, 0), S_OK);
  EXPECT_EQ(PhOnlineJitCreateTable128(raw, hash, pairs.data(), pairs.size(),
                                      &out), PH_E_DUPLICATE_KEYS_DETECTED);
  EXPECT_EQ(out, nullptr);
}

#if defined(PH_HAS_RAWDOG_JIT)
TEST(PerfectHashOnlineJitTests, AsymmetricRawDogAllHashesAndKeyWidths) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  constexpr uint32_t count = 1039;
  std::vector<uint32_t> keys, expected;
  std::vector<uint64_t> wide;
  std::vector<PH_KEY128> pairs;
  for (uint32_t i = 0; i < count; ++i) {
    const auto value = i * 2654435761u;
    keys.push_back(value);
    wide.push_back(uint64_t(value) << 25);
    pairs.push_back({uint64_t(value & 0xffffu) << 32, uint64_t(value >> 16) << 32});
    expected.push_back(i);
  }
  for (auto hash : {PhOnlineJitHashMultiplyShiftR, PhOnlineJitHashMultiplyShiftRX,
                    PhOnlineJitHashMulshrolate2RX, PhOnlineJitHashMulshrolate4RX,
                    PhOnlineJitHashXorShiftMultiplyRX,
                    PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
    SCOPED_TRACE(hash);
    for (auto size : {2u, 4u}) {
      SCOPED_TRACE(size);
      auto flags = Modes.Preserve;
      flags.NoAssigned16 = size == 4;
      // Exercise both orders, including a second bank above the prefetch
      // threshold and vertex numbers that exceed the 16-bit assignment.
      const bool cold = hash == PhOnlineJitHashMulshrolate4RX;
      ASSERT_EQ(PhOnlineJitSetFastRangeOptions(
          raw, cold ? 0.5 : 2.5, cold ? 1024.0 : 0.5, 0), S_OK);
      for (auto bits : {32, 64, 128}) {
        SCOPED_TRACE(bits);
        PH_ONLINE_JIT_TABLE *t = nullptr;
        const auto result = bits == 32
            ? PhOnlineJitCreateTable32Ex(raw, hash, keys.data(), count, &flags, &t)
            : bits == 64
                ? PhOnlineJitCreateTable64Ex(raw, hash, wide.data(), count, &flags, &t)
                : PhOnlineJitCreateTable128Ex(raw, hash, pairs.data(), count, &flags, &t);
        ASSERT_EQ(result, S_OK);
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
            table(t, &PhOnlineJitReleaseTable);
        PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d{};
        d.SizeOfStruct = sizeof(d);
        ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(t, &d), S_OK);
        ASSERT_EQ(d.Info.AssignedElementSizeInBytes, size);
        ASSERT_NE(d.SecondOffset, d.Info.HashMask);
        ASSERT_EQ(d.SecondOffset < d.Info.HashMask, cold);
        if (cold) {
          ASSERT_GE(d.Info.HashMask * size, 2u << 20);
        }
        PH_ONLINE_JIT_VERIFY verify{};
        verify.SizeOfStruct = sizeof(verify);
        verify.NumberOfSlots = count;
        verify.Keys = bits == 64 ? static_cast<const void *>(wide.data()) : keys.data();
        auto check = [&](bool prefetch) {
          std::vector<uint32_t> out(count, UINT32_MAX);
          if (bits == 128) {
            ASSERT_EQ(PhOnlineJitFind128Batch(t, pairs.data(), count, out.data()), S_OK);
          } else if (bits == 64) {
            auto batch = prefetch ? PhOnlineJitIndex64BatchPrefetch : PhOnlineJitIndex64Batch;
            ASSERT_EQ(batch(t, wide.data(), count, out.data()), S_OK);
          } else {
            auto batch = prefetch ? PhOnlineJitIndex32BatchPrefetch : PhOnlineJitIndex32Batch;
            ASSERT_EQ(batch(t, keys.data(), count, out.data()), S_OK);
          }
          ASSERT_EQ(out, expected);
          if (bits != 128) {
            std::fill(out.begin(), out.end(), UINT32_MAX);
            ASSERT_EQ(bits == 64
                ? PhOnlineJitLookupExact64(t, wide.data(), count, &verify, out.data())
                : PhOnlineJitLookupExact32(t, keys.data(), count, &verify, out.data()),
                S_OK);
            ASSERT_EQ(out, expected);
          }
        };
        check(true);
        for (auto width : {1u, 4u, 8u, 16u}) {
          SCOPED_TRACE(width);
          uint32_t actual = 0;
          const auto hr = PhOnlineJitCompileTableEx(
              raw, t, PhOnlineJitBackendRawDogJit, width, PhOnlineJitMaxIsaAuto,
              &Modes.Strict, nullptr, &actual);
          if (width > 1 && hr == PH_E_NOT_IMPLEMENTED) {
#if defined(__aarch64__) || defined(_M_ARM64)
            FAIL() << "NEON batch unavailable";
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            ASSERT_FALSE(__builtin_cpu_supports("avx2"));
#endif
            continue;
          }
          ASSERT_EQ(hr, S_OK);
          ASSERT_EQ(actual, width);
          CheckRawDogDispatch(t, width, PhOnlineJitMaxIsaAuto);
          check(false);
        }
        ASSERT_EQ(PhOnlineJitCompileTableEx(
            raw, t, PhOnlineJitBackendRawDogJit, 1, PhOnlineJitMaxIsaAuto,
            &Modes.Prefetch, nullptr, nullptr), S_OK);
        check(false);
      }
    }
  }
}
#endif

TEST(PerfectHashOnlineJitTests, CpuAttemptLimitAndInvalidFlags) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      ctx(raw, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(raw, 12345, 1), S_OK);
  constexpr auto hash = PhOnlineJitHashXorShiftMultiplyRX;
  EXPECT_EQ(PhOnlineJitSetMaxSolveAttempts(nullptr, 1), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitSetMaxSolveAttempts(raw, 0), E_INVALIDARG);
  ASSERT_EQ(PhOnlineJitSetMaxSolveAttempts(raw, 1), S_OK);
  const auto keys = MakeDownsized64Keys(256);
  PH_ONLINE_JIT_TABLE *created = nullptr;
  auto create = [&](PCPH_ONLINE_JIT_CREATE_FLAGS flags) {
    return PhOnlineJitCreateTable64Ex(raw, hash, keys.data(), keys.size(),
                                       flags, &created);
  };
  PH_ONLINE_JIT_CREATE_FLAGS reserved{};
  reserved.Reserved = 1;
  EXPECT_EQ(create(&reserved), E_INVALIDARG);
  EXPECT_EQ(created, nullptr);
  const uint32_t seeds[] = {1, 1, 0x101010};
  ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, seeds, 3), S_OK);
  EXPECT_EQ(create(nullptr), PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED);
  EXPECT_EQ(created, nullptr);
  for (bool fixed : {false, true}) {
    PH_ONLINE_JIT_BEST_GRAPH_FLAGS Options{};
    Options.FixedAttempts = fixed;
    ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(
                  raw, PhOnlineJitBestCoverageLowestEndpointUsedCacheLines,
                  2, &Options, nullptr, 0), S_OK);
    EXPECT_EQ(create(nullptr),
              PH_E_ONLINE_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION);
    EXPECT_EQ(created, nullptr);
  }
  ASSERT_EQ(PhOnlineJitClearBestGraphOptions(raw), S_OK);
  ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, nullptr, 0), S_OK);
  ASSERT_EQ(PhOnlineJitSetMaxSolveAttempts(raw, 4096), S_OK);
  ASSERT_EQ(create(&Modes.Split), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      table(created, &PhOnlineJitReleaseTable);
  PH_ONLINE_JIT_TABLE_METRICS metrics{};
  ASSERT_EQ(PhOnlineJitGetTableMetrics(created, &metrics), S_OK);
  EXPECT_LE(metrics.NumberOfAttempts, 4096u);
  EXPECT_EQ(metrics.NumberOfTableElements, 512u);
}

TEST(PerfectHashOnlineJitTests, CudaSolveInvalidOptionsAndFlags) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      ctx(raw, &PhOnlineJitClose);
  EXPECT_EQ(PhOnlineJitSetCudaSolveOptions(nullptr, 0, 1, 32), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitSetCudaSolveOptions(raw, -1, 1, 32), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitSetCudaSolveOptions(raw, 0, 0, 32), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitSetCudaSolveOptions(raw, 0, 65536, 32), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitSetCudaSolveOptions(raw, 0, 1, 0), E_INVALIDARG);

  const uint32_t keys[] = {1, 3, 5, 7};
  const auto keys64 = MakeNonDownsized64Keys();
  PH_ONLINE_JIT_CREATE_FLAGS gpu{};
  gpu.CudaSolve = 1;
  constexpr auto hash = PhOnlineJitHashMulshrolate4RX;
  PH_ONLINE_JIT_TABLE *table = nullptr;
  auto conflict = Modes.Sort;
  conflict.KeysAreSorted = 1;
  PH_ONLINE_JIT_CREATE_FLAGS unused{0x80000000u};
  for (auto invalid : {Modes.Pilot, Modes.Disable, conflict, unused}) {
    invalid.CudaSolve = 1;
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, keys, 4, &invalid,
                                         &table), E_INVALIDARG);
    EXPECT_EQ(table, nullptr);
    EXPECT_EQ(PhOnlineJitCreateTable64Ex(raw, hash, keys64.data(), keys64.size(),
                                         &invalid, &table), E_INVALIDARG);
    EXPECT_EQ(table, nullptr);
  }
  EXPECT_EQ(PhOnlineJitCreateTable64Ex(raw, hash, keys64.data(), keys64.size(),
                                       &gpu, &table), PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(table, nullptr);
#ifndef PH_USE_CUDA
  EXPECT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, keys, 4, &gpu, &table),
            PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(table, nullptr);
#endif

  // Reject an unavailable solver or unsupported tuning before projection.
  // These keys require 34 branching positions and exceed the fold limit.
  std::vector<PH_KEY128> wide;
  wide.reserve(262144);
  for (uint64_t i = 0; i < 262128; ++i) {
    wide.push_back({0, i});
  }
  for (unsigned bit = 18; bit < 34; ++bit) {
    wide.push_back({0, uint64_t{1} << bit});
  }
  auto CreateWide = [&]() {
    return PhOnlineJitCreateTable128Ex(raw, hash, wide.data(), wide.size(),
                                       &gpu, &table);
  };
#ifndef PH_USE_CUDA
  EXPECT_EQ(CreateWide(), PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(table, nullptr);
#endif
  PH_ONLINE_JIT_BEST_GRAPH_FLAGS tune{};
  tune.TuneBestGraph = 1;
  ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(
                raw, PhOnlineJitBestCoverageLowestEndpointUsedCacheLines, 4,
                &tune, nullptr, 0),
            S_OK);
  EXPECT_EQ(CreateWide(), PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(table, nullptr);
  ASSERT_EQ(PhOnlineJitClearBestGraphOptions(raw), S_OK);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  ASSERT_EQ(PhOnlineJitSetCudaSolveOptions(raw, 0, 2, 32), S_OK);
  EXPECT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, keys, 4, &gpu, &table),
            E_INVALIDARG);
  EXPECT_EQ(table, nullptr);
}

#ifdef PH_TEST_CUDA_SOLVE
extern "C" int SelectChm02TestDevice(int Workers, int *Ordinal);

static void CheckChm02BestGraph(PH_ONLINE_JIT_CONTEXT *Context, int Ordinal)
{
    constexpr auto Coverage =
        PhOnlineJitBestCoverageLowestEndpointUsedCacheLines;
    constexpr auto Hash = PhOnlineJitHashMultiplyShiftRX;
    PH_ONLINE_JIT_CREATE_FLAGS Cuda{};
    Cuda.CudaSolve = 1;
    PH_ONLINE_JIT_BEST_GRAPH_FLAGS Fixed{};
    Fixed.FixedAttempts = 1;
    PH_ONLINE_JIT_BEST_GRAPH_FLAGS Tune{};
    Tune.TuneBestGraph = 1;
    PH_ONLINE_JIT_TABLE *Raw = nullptr;
    PH_ONLINE_JIT_TABLE_METRICS Metrics{};
    std::vector<uint32_t> Keys;

    for (uint32_t Index = 1; Index <= 257; Index++) {
        Keys.push_back(static_cast<uint32_t>(Mix64(Index)));
    }
    std::sort(Keys.begin(), Keys.end());
    ASSERT_EQ(PhOnlineJitSetCudaSolveOptions(Context, Ordinal, 1, 128), S_OK);
    ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(
                  Context, 0x1a2b3c4d5e6f7890ULL, 1), S_OK);
    ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(
                  Context, Coverage, 32, &Tune, Keys.data(), 16), S_OK);
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(Context, Hash, Keys.data(),
                                        Keys.size(), &Cuda, &Raw),
              PH_E_NOT_IMPLEMENTED);
    EXPECT_EQ(Raw, nullptr);
    ASSERT_EQ(PhOnlineJitSetBestGraphOptions32(
                  Context, Coverage, 32, &Fixed, Keys.data(), 16), S_OK);
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(Context, Hash, Keys.data(),
                                        Keys.size(), &Cuda, &Raw), S_OK);
    OnlineTable Table(Raw, PhOnlineJitReleaseTable);
    ASSERT_EQ(PhOnlineJitGetTableMetrics(Table.get(), &Metrics), S_OK);
    EXPECT_EQ(Metrics.AlgorithmId, PerfectHashChm02AlgorithmId);
    EXPECT_EQ(Metrics.NumberOfAttempts, 32u);
    // A ranked CUDA shortlist can materialize only the winner.
    EXPECT_GT(Metrics.NumberOfSolutionsFound, 0u);
#ifdef PH_HAS_RAWDOG_JIT
    PH_ONLINE_JIT_INDEX32_FN Function = nullptr;

    ASSERT_EQ(PhOnlineJitCompileTable(Context, Table.get(),
                                      PhOnlineJitBackendRawDogJit, 1,
                                      PhOnlineJitMaxIsaAuto), S_OK);
    ASSERT_EQ(PhOnlineJitGetScalarIndex32Function(Table.get(), &Function),
              S_OK);
    ASSERT_NE(Function, nullptr);
    for (uint32_t Index = 0; Index < Keys.size(); Index++) {
        ASSERT_EQ(Function(Keys[Index]), Index);
    }
#endif
}

static void CheckChm02LowestAttemptAcrossWorkers(PH_ONLINE_JIT_CONTEXT *raw) {
  // The debug oracle uses the independent worker path. The two-worker
  // check also needs a device in default compute mode and two CPU slots.
  const char *cap = std::getenv("PERFECT_HASH_ONLINE_MAX_CONCURRENCY");
  if (std::getenv("PH_DEBUG_CUDA_CHM02") ||
      std::thread::hardware_concurrency() < 2 ||
      (cap && std::strtoul(cap, nullptr, 10) == 1)) {
    return;
  }
  int ordinal = 0;
  const int status = SelectChm02TestDevice(2, &ordinal);
  if (status == 77) {
    return;
  }
  ASSERT_EQ(status, 0);
  ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, nullptr, 0), S_OK);

  // The low 18 bits of this full-period generator yield distinct keys.
  // Serial peeling first succeeds at attempt 68. This is the first raw
  // draw after attempt 64. Forcing odd multipliers would change Seed1.
  constexpr uint32_t count = 4096;
  PH_ONLINE_JIT_CREATE_FLAGS flags{};
  flags.CudaSolve = 1;
  flags.FastRange = 1;
  std::vector<uint32_t> keys(count);
  std::vector<uint32_t> indexes(count);
  uint32_t state = 42;
  for (auto &key : keys) {
    state = state * 1664525u + 1013904223u;
    key = state & 0x3ffffu;
  }
  std::sort(keys.begin(), keys.end());
  ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(raw, 70, 1), S_OK);
  for (uint32_t workers : {1u, 2u}) {
    SCOPED_TRACE(workers);
    ASSERT_EQ(PhOnlineJitSetCudaSolveOptions(raw, ordinal, workers, 67), S_OK);
    PH_ONLINE_JIT_TABLE *missing = nullptr;
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(raw, PhOnlineJitHashMulshrolate2RX,
                                         keys.data(), count, &flags,
                                         &missing),
              PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED);
    EXPECT_EQ(missing, nullptr);

    for (auto budget : {68u, 128u}) {
      SCOPED_TRACE(budget);
      ASSERT_EQ(PhOnlineJitSetCudaSolveOptions(raw, ordinal, workers, budget),
                S_OK);
      PH_ONLINE_JIT_TABLE *created = nullptr;
      ASSERT_EQ(PhOnlineJitCreateTable32Ex(raw, PhOnlineJitHashMulshrolate2RX,
                                           keys.data(), count,
                                          &flags,
                                           &created), S_OK);
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
          table(created, &PhOnlineJitReleaseTable);
      PH_ONLINE_JIT_TABLE_METRICS metrics{};
      ASSERT_EQ(PhOnlineJitGetTableMetrics(created, &metrics), S_OK);
      EXPECT_EQ(metrics.NumberOfSolutionsFound, 1u);
      {
        PH_ONLINE_JIT_TABLE_INFO info{};
        ASSERT_EQ(PhOnlineJitGetTableInfo(created, &info), S_OK);
        EXPECT_EQ(metrics.NumberOfAttempts, 68u);
        EXPECT_EQ(metrics.NumberOfFailedAttempts, 67u);
        EXPECT_EQ(info.Seed1, 0x72bb861au);
        EXPECT_EQ(info.Seed2, 0xca539837u);
        EXPECT_EQ(info.Seed3, 0x10160d00u);
      }
      ASSERT_EQ(PhOnlineJitIndex32Batch(created, keys.data(), count,
                                        indexes.data()), S_OK);
      for (uint32_t index = 0; index < count; ++index) {
        ASSERT_EQ(indexes[index], index);
      }
    }
  }
}

TEST(PerfectHashOnlineJitTests, CudaSolveChm02AllGoodHashesAndCpuLookup) {
  int ordinal = 0;
  const int status = SelectChm02TestDevice(1, &ordinal);
  if (status == 77) {
    GTEST_SKIP() << "No compatible CUDA device for Chm02";
  }
  ASSERT_EQ(status, 0);

  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      ctx(raw, &PhOnlineJitClose);

  if (ordinal != 0) {
    ASSERT_EQ(PhOnlineJitSetCudaSolveOptions(
                  raw, ordinal, 1,
                  PH_ONLINE_JIT_CUDA_DEFAULT_MAX_SOLVE_ATTEMPTS),
              S_OK);
  }

  constexpr uint32_t count = 97;
  PH_ONLINE_JIT_CREATE_FLAGS gpu{};
  gpu.CudaSolve = 1;
  auto split_wide = Modes.Split;
  split_wide.NoAssigned16 = 1;

  {
    std::vector<PH_KEY128> keys;
    for (uint32_t i = 0; i < count; ++i) {
      keys.push_back({i, UINT64_MAX});
    }
    PH_ONLINE_JIT_TABLE *created = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable128Ex(
        raw, PhOnlineJitHashMultiplyShiftRX, keys.data(), count, &gpu,
        &created), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(created, &PhOnlineJitReleaseTable);
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t slot;
      ASSERT_EQ(PhOnlineJitFind128(created, keys[i], &slot), S_OK);
      EXPECT_EQ(slot, i);
      keys[i].High ^= 1;
      ASSERT_EQ(PhOnlineJitFind128(created, keys[i], &slot), S_OK);
      EXPECT_EQ(slot, UINT32_MAX);
    }
  }

  // With both rotations pinned to zero, odd multipliers make the high bit
  // hash to the same vertex on both legs. The default budget must
  // reach the raw seed fallback so the unpinned second multiplier can vary.
  {
    const uint32_t keys[] = {1u, 0x80000000u};
    const uint32_t seeds[] = {0x80000001u, 0u, 0x00202000u, 1u, 1u};
    ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(raw, 0x2019090319811024ULL, 1),
              S_OK);
    ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, seeds, 5), S_OK);
    PH_ONLINE_JIT_TABLE *created = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(raw, PhOnlineJitHashMulshrolate4RX,
                                         keys, 2, &gpu, &created), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(created, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_TABLE_METRICS metrics{};
    ASSERT_EQ(PhOnlineJitGetTableMetrics(created, &metrics), S_OK);
    EXPECT_LE(metrics.NumberOfAttempts, PH_ONLINE_JIT_CUDA_DEFAULT_MAX_SOLVE_ATTEMPTS);
    uint32_t indexes[2]{};
    ASSERT_EQ(PhOnlineJitIndex32Batch(created, keys, 2, indexes), S_OK);
    EXPECT_LT(indexes[0], 2u);
    EXPECT_LT(indexes[1], 2u);
    EXPECT_NE(indexes[0], indexes[1]);
    ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, nullptr, 0), S_OK);
    ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(raw, 0, 0), S_OK);
  }

  bool first = true;
  for (auto hash : {PhOnlineJitHashMultiplyShiftR, PhOnlineJitHashMultiplyShiftRX,
                    PhOnlineJitHashMulshrolate2RX, PhOnlineJitHashMulshrolate4RX,
                    PhOnlineJitHashXorShiftMultiplyRX,
                    PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
    SCOPED_TRACE(hash);
    for (auto mode : {Modes.Plain, split_wide, Modes.Fast, Modes.FastWide}) {
      SCOPED_TRACE(FlagWord(mode));
      const bool downsize = mode.FastRange != 0;
      const bool scattered = mode.FastRange && mode.NoAssigned16;
      std::array<uint32_t, count> keys{};
      std::array<uint64_t, count> keys64{};
      for (uint32_t i = 0; i < count; ++i) {
        keys[i] = (i + (!FlagWord(mode))) * 2654435761u;
        if (scattered) {
          for (uint32_t bit = 0; bit < 7; ++bit) {
            keys64[i] |= uint64_t((i >> bit) & 1u) << (32 + 4 * bit);
          }
        } else {
          keys64[i] = uint64_t(i) << 40;
        }
      }

      auto flags = mode;
      flags.CudaSolve = 1;
      flags.PreserveKeyOrder = 1;
      PH_ONLINE_JIT_TABLE *created = nullptr;
      const int32_t hr = downsize
          ? PhOnlineJitCreateTable64Ex(raw, hash, keys64.data(), count, &flags,
                                       &created)
          : PhOnlineJitCreateTable32Ex(raw, hash, keys.data(), count, &flags,
                                       &created);
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
          table(created, &PhOnlineJitReleaseTable);
      ASSERT_EQ(hr, S_OK);
      ASSERT_NE(created, nullptr);
      if (first) {
        first = false;
        // Exercise invalid ordinal cleanup and reuse the same online context.
        ASSERT_EQ(PhOnlineJitSetCudaSolveOptions(raw, INT32_MAX, 1, 32), S_OK);
        PH_ONLINE_JIT_TABLE *invalid = nullptr;
        EXPECT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, keys.data(), count,
                                             &flags, &invalid), E_INVALIDARG);
        EXPECT_EQ(invalid, nullptr);
        ASSERT_EQ(PhOnlineJitSetCudaSolveOptions(raw, ordinal, 1, 32), S_OK);
      }

      PH_ONLINE_JIT_TABLE_METRICS metrics{};
      ASSERT_EQ(PhOnlineJitGetTableMetrics(created, &metrics), S_OK);
      EXPECT_EQ(metrics.AlgorithmId, PerfectHashChm02AlgorithmId);
      EXPECT_EQ(metrics.HashFunctionId, hash);
      EXPECT_EQ(metrics.NumberOfKeys, count);
      EXPECT_EQ(metrics.AssignedElementSizeInBytes, mode.NoAssigned16 ? 4u : 2u);
      EXPECT_GT(metrics.NumberOfAttempts, 0u);
      PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR descriptor{};
      descriptor.SizeOfStruct = sizeof(descriptor);
      ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(created, &descriptor), S_OK);
      EXPECT_EQ(descriptor.Info.HashFunctionId, hash);
      EXPECT_EQ(descriptor.Info.OriginalKeySizeInBytes, downsize ? 8u : 4u);
      EXPECT_EQ(descriptor.DownsizeMode, !downsize
          ? PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE
          : (scattered ? PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX
                       : PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS));
      EXPECT_EQ(descriptor.TableDataSizeInBytes, metrics.TableDataSizeInBytes);

      std::array<uint32_t, count> indexes{};
      ASSERT_EQ(downsize
                    ? PhOnlineJitIndex64BatchPrefetch(created, keys64.data(),
                                                       count, indexes.data())
                    : PhOnlineJitIndex32BatchPrefetch(created, keys.data(),
                                                       count, indexes.data()),
                S_OK);
      for (uint32_t i = 0; i < count; ++i) {
        ASSERT_EQ(indexes[i], i);
      }

      PH_ONLINE_JIT_VERIFY verify{};
      verify.SizeOfStruct = sizeof(verify);
      verify.NumberOfSlots = count;
      if (downsize) {
        // Bit zero is absent from both 64-bit member projections.
        const uint64_t probes[] = {keys64[0], keys64[0] ^ 1u};
        verify.Keys = keys64.data();
        ASSERT_EQ(PhOnlineJitLookupExact64(created, probes, 2, &verify,
                                           indexes.data()), S_OK);
      } else {
        const uint32_t probes[] = {keys[0], (count + 1u) * 2654435761u};
        verify.Keys = keys.data();
        ASSERT_EQ(PhOnlineJitLookupExact32(created, probes, 2, &verify,
                                           indexes.data()), S_OK);
      }
      EXPECT_EQ(indexes[0], 0u);
      EXPECT_EQ(indexes[1], UINT32_MAX);
#if defined(PH_HAS_RAWDOG_JIT) || defined(PH_HAS_LLVM)
      auto check_jit = [&](PH_ONLINE_JIT_BACKEND backend) {
        ASSERT_EQ(PhOnlineJitCompileTableEx(raw, created, backend, 1,
                                            PhOnlineJitMaxIsaAuto, nullptr, nullptr,
                                            nullptr), S_OK);
        for (uint32_t i = 0; i < count; ++i) {
          uint32_t slot = UINT32_MAX;
          ASSERT_EQ(downsize ? PhOnlineJitIndex64(created, keys64[i], &slot)
                             : PhOnlineJitIndex32(created, keys[i], &slot), S_OK);
          ASSERT_EQ(slot, i);
        }
      };
#ifdef PH_HAS_RAWDOG_JIT
      check_jit(PhOnlineJitBackendRawDogJit);
#endif
#ifdef PH_HAS_LLVM
      if (!FlagWord(mode)) {
        check_jit(PhOnlineJitBackendLlvmJit);
      }
#endif
#endif
    }
  }

  ASSERT_EQ(PhOnlineJitSetCudaSolveOptions(raw, ordinal, 1, 1), S_OK);
  auto check_shift = [&](const PH_ONLINE_JIT_CREATE_FLAGS &mode,
                         uint32_t first, uint32_t second,
                         uint32_t shift, uint32_t expected, bool collision) {
    SCOPED_TRACE(FlagWord(mode));
    const bool split = mode.Bipartite != 0;
    const auto hash = split ? PhOnlineJitHashMulshrolate4RX
                            : PhOnlineJitHashMultiplyShiftRX;
    const uint32_t keys[] = {1u, 2u};
    // Nonzero 0x20 rotation bytes mask to zero.
    const uint32_t seeds[] = {first, second, 0x00202000u | shift, 1u, 1u};
    ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, seeds, split ? 5 : 3), S_OK);
    PH_ONLINE_JIT_TABLE *created = nullptr;
    auto flags = mode;
    flags.CudaSolve = 1;
    const auto result = PhOnlineJitCreateTable32Ex(
        raw, hash, keys, 2, &flags, &created);
    if (collision) {
      EXPECT_EQ(result, PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED);
      EXPECT_EQ(created, nullptr);
      return;
    }
    ASSERT_EQ(result, S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(created, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_TABLE_INFO info{};
    ASSERT_EQ(PhOnlineJitGetTableInfo(created, &info), S_OK);
    EXPECT_EQ(info.AssignedElementSizeInBytes, mode.NoAssigned16 ? 4u : 2u);
    EXPECT_EQ(info.Seed3 & 0xffu, expected);
    PH_ONLINE_JIT_TABLE_METRICS metrics{};
    ASSERT_EQ(PhOnlineJitGetTableMetrics(created, &metrics), S_OK);
    EXPECT_EQ(metrics.NumberOfAttempts, 1u);
    for (uint32_t i = 0; i < 2; ++i) {
      uint32_t index = UINT32_MAX;
      ASSERT_EQ(PhOnlineJitIndex32(created, keys[i], &index), S_OK);
      EXPECT_EQ(index, i);
    }
  };
  // Undershifts must be clamped, leaving a collision at this width.
  for (bool wide : {false, true}) {
    PH_ONLINE_JIT_CREATE_FLAGS width{};
    width.NoAssigned16 = wide;
    auto split = Modes.Split;
    split.NoAssigned16 = wide;
    check_shift(width, 0x40000801u, 0x48001801u, 1, 28, true);
    check_shift(split, 0x08000801u, 0x08001801u, 33, 29, true);
    check_shift(width, 0x40000801u, 0x60001801u, 1, 28, false);
  }
  // Raw seeds still require a safe RX shift.
  PH_ONLINE_JIT_CREATE_FLAGS raw_seeds{};
  raw_seeds.DisableOddSeeds = 1;
  check_shift(raw_seeds,
              0x40000801u, 0x48001801u, 1, 28, true);
  // A larger valid shift and the unused FastRange shift should survive.
  check_shift(Modes.Plain, 0x40000801u, 0x60001801u, 29, 29, 0);
  check_shift(Modes.Fast, 0x40000801u, 0x48001801u, 1, 1, 0);
  CheckChm02LowestAttemptAcrossWorkers(raw);
  ASSERT_EQ(PhOnlineJitSetCreateSeeds(raw, nullptr, 0), S_OK);
  CheckChm02BestGraph(raw, ordinal);
}
#endif

TEST(PerfectHashOnlineJitTests, BipartiteAndFastRangeZeroKeyAllGoodHashes32And64) {
  ScopedEnvVar concurrency_cap("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "4");

  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  std::vector<uint32_t> keys32;
  keys32.reserve(97);
  keys32.push_back(0u);
  for (uint32_t i = 1; i < 97; ++i) {
    keys32.push_back((i * 2654435761u) ^ 0x5A5A5A5Au);
  }

  // Non-bipartite mode must still reject literal key 0.
  PH_ONLINE_JIT_TABLE *rejected_table = nullptr;
  EXPECT_LT(PhOnlineJitCreateTable32Ex(context.get(),
                                       PhOnlineJitHashXorShiftMultiplyRX,
                                       keys32.data(),
                                       keys32.size(),
                                       nullptr,
                                       &rejected_table),
            0);
  EXPECT_EQ(rejected_table, nullptr);

  const PH_ONLINE_JIT_HASH_FUNCTION kHashes[6] = {
      PhOnlineJitHashMultiplyShiftR,
      PhOnlineJitHashMultiplyShiftRX,
      PhOnlineJitHashMulshrolate2RX,
      PhOnlineJitHashMulshrolate4RX,
      PhOnlineJitHashXorShiftMultiplyRX,
      PhOnlineJitHashMultiplyXorShiftMultiplyRX,
  };

  for (auto hash_fn : kHashes) {
    for (auto mode_flag : {Modes.Split, Modes.Fast}) {
      for (bool preserve_order : {false, true}) {
        auto flags = mode_flag;
        flags.PreserveKeyOrder = preserve_order;
        flags.SortKeys = !preserve_order;
        PH_ONLINE_JIT_TABLE *raw_table = nullptr;
        ASSERT_GE(PhOnlineJitCreateTable32Ex(context.get(),
                                             hash_fn,
                                             keys32.data(),
                                             keys32.size(),
                                             &flags,
                                             &raw_table),
                  0)
            << "hash=" << static_cast<int>(hash_fn) << " mode_flag=" << FlagWord(mode_flag)
            << " preserve_order=" << preserve_order;
        auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
            raw_table, &PhOnlineJitReleaseTable);

        const int32_t compile_hr = PhOnlineJitCompileTableEx(
            context.get(),
            table.get(),
            PhOnlineJitBackendAuto,
            16u,
            PhOnlineJitMaxIsaAuto,
            nullptr,
            nullptr,
            nullptr);
        EXPECT_TRUE(compile_hr >= 0 ||
                    compile_hr == PH_E_NOT_IMPLEMENTED ||
                    compile_hr == PH_E_LLVM_BACKEND_NOT_FOUND);

        std::vector<uint32_t> batch_out(keys32.size(), 0xFFFFFFFFu);
        ASSERT_GE(PhOnlineJitIndex32Batch(table.get(),
                                          keys32.data(),
                                          keys32.size(),
                                          batch_out.data()),
                  0);
        std::unordered_set<uint32_t> seen;
        for (size_t i = 0; i < keys32.size(); ++i) {
          uint32_t single = 0xFFFFFFFFu;
          ASSERT_GE(PhOnlineJitIndex32(table.get(), keys32[i], &single), 0);
          EXPECT_EQ(single, batch_out[i]);
          if (preserve_order) {
            EXPECT_EQ(single, static_cast<uint32_t>(i));
          } else {
            if (mode_flag.FastRange) {
              EXPECT_LT(single, static_cast<uint32_t>(keys32.size()));
            }
            EXPECT_TRUE(seen.insert(single).second);
          }
        }
      }
    }
  }

  // Downsized 64-bit keys containing literal 0ULL across both Bipartite & FastRange.
  std::vector<uint64_t> keys64;
  keys64.reserve(73);
  keys64.push_back(0ULL);
  for (uint64_t i = 1; i < 73; ++i) {
    keys64.push_back((1ULL << 42) | ((73ULL - i) << 19));
  }
  for (auto hash_fn : kHashes) {
    for (auto mode_flag : {Modes.Split, Modes.Fast}) {
      PH_ONLINE_JIT_TABLE *raw_table = nullptr;
      mode_flag.PreserveKeyOrder = 1;
      ASSERT_GE(PhOnlineJitCreateTable64Ex(
                    context.get(),
                    hash_fn,
                    keys64.data(),
                    keys64.size(),
                    &mode_flag,
                    &raw_table),
                0);
      auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
          raw_table, &PhOnlineJitReleaseTable);
      const int32_t compile64_hr = PhOnlineJitCompileTableEx(
          context.get(),
          table.get(),
          PhOnlineJitBackendAuto,
          16u,
          PhOnlineJitMaxIsaAuto,
          nullptr,
          nullptr,
          nullptr);
      EXPECT_TRUE(compile64_hr >= 0 ||
                  compile64_hr == PH_E_NOT_IMPLEMENTED ||
                  compile64_hr == PH_E_LLVM_BACKEND_NOT_FOUND);
      std::vector<uint32_t> batch_out(keys64.size(), 0xFFFFFFFFu);
      ASSERT_GE(PhOnlineJitIndex64Batch(table.get(),
                                        keys64.data(),
                                        keys64.size(),
                                        batch_out.data()),
                0);
      for (size_t i = 0; i < keys64.size(); ++i) {
        uint32_t single = 0xFFFFFFFFu;
        ASSERT_GE(PhOnlineJitIndex64(table.get(), keys64[i], &single), 0);
        EXPECT_EQ(single, static_cast<uint32_t>(i));
        EXPECT_EQ(batch_out[i], static_cast<uint32_t>(i));
      }
    }
  }
}

#if defined(PH_HAS_RAWDOG_JIT)
TEST(PerfectHashOnlineJitTests, BipartiteAndFastRangeBoundarySizesAndMemoryCliffEliminated) {
  ScopedEnvVar concurrency_cap("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "8");

  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  const size_t kSizes[] = {
      1, 2, 31, 32, 33, 32767, 32768, 32769, 65535, 65536, 65537, 100000};

  // Pre-generate 100,000 unique deterministic keys starting with literal 0.
  std::vector<uint32_t> master_keys;
  master_keys.reserve(100000);
  master_keys.push_back(0u);
  for (uint32_t i = 1; master_keys.size() < 100000; ++i) {
    uint32_t k = (i * 2654435761u) ^ 0xA53C9E17u;
    if (k != 0u && k != 0xFFFFFFFFu) {
      master_keys.push_back(k);
    }
  }

  for (auto hash_fn :
       {PhOnlineJitHashMulshrolate4RX, PhOnlineJitHashXorShiftMultiplyRX}) {
    for (size_t n : kSizes) {
      for (auto mode_flag : {Modes.Split, Modes.Fast}) {
        for (bool preserve_order : {false, true}) {
          auto flags = mode_flag;
          flags.PreserveKeyOrder = preserve_order;
          flags.SortKeys = !preserve_order;
          PH_ONLINE_JIT_TABLE *raw_table = nullptr;
          ASSERT_GE(PhOnlineJitCreateTable32Ex(context.get(),
                                               hash_fn,
                                               master_keys.data(),
                                               n,
                                               &flags,
                                               &raw_table),
                    0)
              << "hash=" << hash_fn << " n=" << n << " mode_flag=" << FlagWord(mode_flag)
              << " preserve_order=" << preserve_order;
          auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                       decltype(&PhOnlineJitReleaseTable)>(
              raw_table, &PhOnlineJitReleaseTable);

          PH_ONLINE_JIT_TABLE_METRICS metrics = {};
          metrics.SizeOfStruct = sizeof(metrics);
          ASSERT_GE(PhOnlineJitGetTableMetrics(table.get(), &metrics), 0);

          if (mode_flag.FastRange) {
            const double bits_per_key =
                (static_cast<double>(metrics.TableDataSizeInBytes) * 8.0) /
                static_cast<double>(n);
            if (n <= 65536) {
              EXPECT_EQ(metrics.AssignedElementSizeInBytes, 2u) << "n=" << n;
            } else {
              EXPECT_EQ(metrics.AssignedElementSizeInBytes, 4u) << "n=" << n;
            }
            if (n >= 32767 && n <= 65536) {
              // Standard CHM jumps to 128.0 bits/key at n=32769; FastRange keeps ~33.6 bits/key!
              EXPECT_LT(bits_per_key, 44.0) << "n=" << n;
            } else if (n >= 65537) {
              // Standard CHM jumps to 128.0 bits/key at n=65537; FastRange keeps ~67.2 bits/key!
              EXPECT_LT(bits_per_key, 88.0) << "n=" << n;
            }
          }

          ASSERT_GE(PhOnlineJitCompileTableEx(context.get(),
                                              table.get(),
                                              PhOnlineJitBackendRawDogJit,
                                              16u,
                                              PhOnlineJitMaxIsaAuto,
                                              nullptr,
                                              nullptr,
                                              nullptr),
                    0)
              << "n=" << n << " mode_flag=" << FlagWord(mode_flag);

          std::vector<uint32_t> batch_out(n, 0xFFFFFFFFu);
          ASSERT_GE(PhOnlineJitIndex32Batch(table.get(),
                                            master_keys.data(),
                                            n,
                                            batch_out.data()),
                    0);

          if (preserve_order) {
            for (size_t i = 0; i < n; ++i) {
              EXPECT_EQ(batch_out[i], static_cast<uint32_t>(i))
                  << "n=" << n << " i=" << i;
            }
            // Spot-check scalar Index32 on boundary positions (including key 0 at index 0).
            for (size_t idx : {size_t{0}, n / 2, n - 1}) {
              uint32_t single = 0xFFFFFFFFu;
              ASSERT_GE(PhOnlineJitIndex32(table.get(), master_keys[idx], &single),
                        0);
              EXPECT_EQ(single, static_cast<uint32_t>(idx));
            }
          } else if (mode_flag.FastRange) {
            std::vector<uint8_t> seen(n, 0);
            for (size_t i = 0; i < n; ++i) {
              ASSERT_LT(batch_out[i], static_cast<uint32_t>(n)) << "n=" << n;
              EXPECT_EQ(seen[batch_out[i]], 0u) << "collision at n=" << n;
              seen[batch_out[i]] = 1u;
            }
          } else {
            std::unordered_set<uint32_t> seen;
            seen.reserve(n);
            for (size_t i = 0; i < n; ++i) {
              EXPECT_TRUE(seen.insert(batch_out[i]).second)
                  << "collision at n=" << n;
            }
          }
        }
      }
    }
  }
}

TEST(PerfectHashOnlineJitTests, BipartiteAndFastRangeRawDogAllWidthsAndIsasExactParity) {
  ScopedEnvVar concurrency_cap("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "4");

  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  auto rd_ctx = std::unique_ptr<PH_ONLINE_RAWDOG_CONTEXT, decltype(&PhOnlineRawdogClose)>(
      nullptr, &PhOnlineRawdogClose);
  PH_ONLINE_RAWDOG_CONTEXT *raw_rd_ctx = nullptr;
  ASSERT_GE(PhOnlineRawdogOpen(&raw_rd_ctx), 0);
  rd_ctx.reset(raw_rd_ctx);

  std::vector<uint32_t> keys;
  keys.reserve(73);
  keys.push_back(0u);
  for (uint32_t i = 1; keys.size() < 73; ++i) {
    uint32_t k = (i * 2654435761u) ^ 0x3C6EF372u;
    if (k != 0u && k != 0xFFFFFFFFu) {
      keys.push_back(k);
    }
  }

  const PH_ONLINE_JIT_HASH_FUNCTION kHashes[6] = {
      PhOnlineJitHashMultiplyShiftR,
      PhOnlineJitHashMultiplyShiftRX,
      PhOnlineJitHashMulshrolate2RX,
      PhOnlineJitHashMulshrolate4RX,
      PhOnlineJitHashXorShiftMultiplyRX,
      PhOnlineJitHashMultiplyXorShiftMultiplyRX,
  };
  const PH_ONLINE_RAWDOG_HASH_FUNCTION kRawdogHashes[6] = {
      PhOnlineRawdogHashMultiplyShiftR,
      PhOnlineRawdogHashMultiplyShiftRX,
      PhOnlineRawdogHashMulshrolate2RX,
      PhOnlineRawdogHashMulshrolate4RX,
      PhOnlineRawdogHashXorShiftMultiplyRX,
      PhOnlineRawdogHashMultiplyXorShiftMultiplyRX,
  };

  struct WidthIsaCase {
    uint32_t width;
    PH_ONLINE_JIT_MAX_ISA isa;
  };
  const WidthIsaCase kWidthCases[] = {
#if defined(__aarch64__) || defined(_M_ARM64)
      {1, PhOnlineJitMaxIsaAuto},
      {4, PhOnlineJitMaxIsaNeon},
      {8, PhOnlineJitMaxIsaNeon},
      {16, PhOnlineJitMaxIsaNeon},
#else
      {1, PhOnlineJitMaxIsaAuto},
      {4, PhOnlineJitMaxIsaAvx},
      {4, PhOnlineJitMaxIsaAvx2},
      {8, PhOnlineJitMaxIsaAvx2},
      {16, PhOnlineJitMaxIsaAvx2},
      {16, PhOnlineJitMaxIsaAvx512},
#endif
  };

  auto host_supports_case = [](const WidthIsaCase &wc) -> bool {
    if (wc.width == 1u) {
      return true;
    }
#if defined(__aarch64__) || defined(_M_ARM64)
    return true;
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (wc.isa == PhOnlineJitMaxIsaAvx) {
      return __builtin_cpu_supports("avx") != 0;
    }
    if (wc.isa == PhOnlineJitMaxIsaAvx2) {
      return __builtin_cpu_supports("avx2") != 0;
    }
    if (wc.isa == PhOnlineJitMaxIsaAvx512) {
      return __builtin_cpu_supports("avx512f") != 0 &&
             __builtin_cpu_supports("avx512vl") != 0 &&
             __builtin_cpu_supports("avx512bw") != 0 &&
             __builtin_cpu_supports("avx512dq") != 0;
    }
    return false;
#else
    return false;
#endif
  };

  for (size_t h = 0; h < 6; ++h) {
    for (bool fast_range : {false, true}) {
      for (bool no_assigned16 : {false, true}) {
        auto create_flags = fast_range ? Modes.Fast : Modes.Split;
        create_flags.SortKeys = 1;
        create_flags.NoAssigned16 = no_assigned16;

        PH_ONLINE_JIT_TABLE *raw_table = nullptr;
        ASSERT_GE(PhOnlineJitCreateTable32Ex(context.get(),
                                             kHashes[h],
                                             keys.data(),
                                             keys.size(),
                                             &create_flags,
                                             &raw_table),
                  0);
        auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
            raw_table, &PhOnlineJitReleaseTable);

        PH_ONLINE_JIT_TABLE_INFO info = {};
        ASSERT_GE(PhOnlineJitGetTableInfo(table.get(), &info), 0);
        ASSERT_EQ(info.AssignedElementSizeInBytes, no_assigned16 ? 4u : 2u);

        // Capture uncompiled C SlowIndex reference indices.
        std::vector<uint32_t> expected(keys.size(), 0xFFFFFFFFu);
        for (size_t i = 0; i < keys.size(); ++i) {
          ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &expected[i]), 0);
        }

        for (const auto &wc : kWidthCases) {
          SCOPED_TRACE(::testing::Message()
                       << "hash=" << h << " width=" << wc.width
                       << " isa=" << wc.isa << " no_a16=" << no_assigned16
                       << " fast_range=" << fast_range);
          PH_ONLINE_JIT_BACKEND eff_backend = PhOnlineJitBackendAuto;
          uint32_t eff_width = 0;
          int32_t compile_hr = PhOnlineJitCompileTableEx(
              context.get(),
              table.get(),
              PhOnlineJitBackendRawDogJit,
              wc.width,
              wc.isa,
              &Modes.Strict,
              &eff_backend,
              &eff_width);
          if (compile_hr == PH_E_NOT_IMPLEMENTED) {
            ASSERT_FALSE(host_supports_case(wc))
                << "Expected host-supported width/ISA to compile: hash=" << h
                << " fast_range=" << fast_range << " width=" << wc.width
                << " isa=" << static_cast<int>(wc.isa);
            continue;
          }
          ASSERT_GE(compile_hr, 0) << "hash=" << h << " fast_range=" << fast_range
                                   << " width=" << wc.width;
          EXPECT_EQ(eff_backend, PhOnlineJitBackendRawDogJit);
          EXPECT_EQ(eff_width, wc.width);
          CheckRawDogDispatch(table.get(), eff_width, wc.isa);

          for (size_t i = 0; i < keys.size(); ++i) {
            uint32_t idx = 0xFFFFFFFFu;
            ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &idx), 0);
            EXPECT_EQ(idx, expected[i]);
          }

          if (wc.width == 4) {
            uint32_t out4[4];
            for (size_t i = 0; i + 4 <= keys.size(); i += 4) {
              ASSERT_GE(PhOnlineJitIndex32x4(table.get(), &keys[i], out4), 0);
              for (size_t lane = 0; lane < 4; ++lane) {
                EXPECT_EQ(out4[lane], expected[i + lane]);
              }
            }
          } else if (wc.width == 8) {
            uint32_t out8[8];
            for (size_t i = 0; i + 8 <= keys.size(); i += 8) {
              ASSERT_GE(PhOnlineJitIndex32x8(table.get(), &keys[i], out8), 0);
              for (size_t lane = 0; lane < 8; ++lane) {
                EXPECT_EQ(out8[lane], expected[i + lane]);
              }
            }
          } else if (wc.width == 16) {
            uint32_t out16[16];
            for (size_t i = 0; i + 16 <= keys.size(); i += 16) {
              ASSERT_GE(PhOnlineJitIndex32x16(table.get(), &keys[i], out16), 0);
              for (size_t lane = 0; lane < 16; ++lane) {
                EXPECT_EQ(out16[lane], expected[i + lane]);
              }
            }
          }

          std::vector<uint32_t> batch_out(keys.size(), 0xFFFFFFFFu);
          ASSERT_GE(PhOnlineJitIndex32Batch(table.get(),
                                            keys.data(),
                                            keys.size(),
                                            batch_out.data()),
                    0);
          EXPECT_EQ(batch_out, expected)
              << "hash=" << h << " fast_range=" << fast_range
              << " no_a16=" << no_assigned16 << " width=" << wc.width
              << " isa=" << static_cast<int>(wc.isa);
        }

        // Verify direct PhOnlineRawdogCreateTable32Ex parity as well.
        PH_ONLINE_RAWDOG_TABLE *raw_rd_table = nullptr;
        PH_ONLINE_RAWDOG_CREATE_FLAGS rd_flags = {};
        rd_flags.SortKeys = 1;
        rd_flags.FastRange = fast_range;
        rd_flags.Bipartite = !fast_range;
        rd_flags.NoAssigned16 = no_assigned16;
        ASSERT_GE(PhOnlineRawdogCreateTable32Ex(rd_ctx.get(),
                                                kRawdogHashes[h],
                                                keys.data(),
                                                keys.size(),
                                                &rd_flags,
                                                &raw_rd_table),
                  0);
        auto rd_table =
            std::unique_ptr<PH_ONLINE_RAWDOG_TABLE, decltype(&PhOnlineRawdogReleaseTable)>(
                raw_rd_table, &PhOnlineRawdogReleaseTable);
        ASSERT_GE(PhOnlineRawdogCompileTable(rd_ctx.get(),
                                             rd_table.get(),
                                             16u,
                                             PhOnlineRawdogJitMaxIsaAuto),
                  0);
        std::vector<uint32_t> rd_out(keys.size(), 0xFFFFFFFFu);
        ASSERT_GE(PhOnlineRawdogIndex32Batch(rd_table.get(),
                                             keys.data(),
                                             keys.size(),
                                             rd_out.data()),
                  0);
        for (size_t i = 0; i < keys.size(); ++i) {
          uint32_t single = 0xFFFFFFFFu;
          ASSERT_GE(PhOnlineRawdogIndex32(rd_table.get(), keys[i], &single), 0);
          EXPECT_EQ(rd_out[i], single);
        }
      }
    }
  }
}
#endif // defined(PH_HAS_RAWDOG_JIT)

TEST(PerfectHashOnlineJitTests, CompactPilotMphf32AndFullWidth64BijectionZeroKeyAndSpaceBudget) {
  ScopedEnvVar concurrency_cap("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "8");

  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  // Reject preserve_order=True on compact pilot MPHF.
  {
    std::vector<uint32_t> small_keys = {0u, 1u, 2u, 3u, 4u};
    PH_ONLINE_JIT_TABLE *rejected = nullptr;
    auto preserve = Modes.Pilot;
    preserve.PreserveKeyOrder = 1;
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(
                  context.get(),
                  PhOnlineJitHashXorShiftMultiplyRX,
                  small_keys.data(),
                  small_keys.size(),
                  &preserve,
                  &rejected),
              E_INVALIDARG);
    EXPECT_EQ(rejected, nullptr);

    // Reject duplicate 32-bit keys.
    std::vector<uint32_t> dup32 = {0u, 42u, 99u, 42u, 123u};
    EXPECT_LT(PhOnlineJitCreateTable32Ex(context.get(),
                                         PhOnlineJitHashXorShiftMultiplyRX,
                                         dup32.data(),
                                         dup32.size(),
                                         &Modes.Pilot,
                                         &rejected),
              0);
    EXPECT_EQ(rejected, nullptr);

    // Reject 70 identical 32-bit keys (> PH_PILOT_MAX_BUCKET_KEYS = 64) with
    // PH_E_DUPLICATE_KEYS_DETECTED rather than generic E_FAIL.
    std::vector<uint32_t> dup70(70, 0x12345678u);
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(context.get(),
                                         PhOnlineJitHashXorShiftMultiplyRX,
                                         dup70.data(),
                                         dup70.size(),
                                         &Modes.Pilot,
                                         &rejected),
              PH_E_DUPLICATE_KEYS_DETECTED);
    EXPECT_EQ(rejected, nullptr);

    // Reject duplicate 64-bit keys.
    std::vector<uint64_t> dup64 = {0ULL, Mix64(1), Mix64(2), Mix64(1), 0xFFFFFFFFFFFFFFFFULL};
    EXPECT_LT(PhOnlineJitCreateTable64Ex(context.get(),
                                         PhOnlineJitHashXorShiftMultiplyRX,
                                         dup64.data(),
                                         dup64.size(),
                                         &Modes.Pilot,
                                         &rejected),
              0);
    EXPECT_EQ(rejected, nullptr);
  }

  // Test 32-bit compact Pilot-MPHF across boundary sizes up to 1,000,000 keys
  // (including literal 0 and 0xFFFFFFFF, plus multi-shard parallel solve at 1M).
  std::vector<uint32_t> master32;
  master32.reserve(1000000);
  master32.push_back(0u);
  master32.push_back(0xFFFFFFFFu);
  for (uint32_t i = 1; master32.size() < 1000000; ++i) {
    uint32_t k = (i * 2654435761u) ^ 0x9E3779B9u;
    if (k != 0u && k != 0xFFFFFFFFu) {
      master32.push_back(k);
    }
  }

  for (size_t n : {size_t{1}, size_t{2}, size_t{3}, size_t{31}, size_t{32},
                   size_t{33}, size_t{64}, size_t{1000}, size_t{32769},
                   size_t{100000}, size_t{1000000}}) {
    PH_ONLINE_JIT_TABLE *raw_table = nullptr;
    ASSERT_GE(PhOnlineJitCreateTable32Ex(context.get(),
                                         PhOnlineJitHashXorShiftMultiplyRX,
                                         master32.data(),
                                         n,
                                         &Modes.Pilot,
                                         &raw_table),
              0)
        << "n=" << n;
    auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
        raw_table, &PhOnlineJitReleaseTable);

    // 64-bit lookup on 32-bit table must return PH_E_NOT_IMPLEMENTED.
    uint32_t dummy = 0;
    EXPECT_EQ(PhOnlineJitIndex64(table.get(), 0ULL, &dummy), PH_E_NOT_IMPLEMENTED);

    ASSERT_GE(PhOnlineJitCompileTableEx(context.get(),
                                        table.get(),
                                        PhOnlineJitBackendAuto,
                                        16u,
                                        PhOnlineJitMaxIsaAuto,
                                        nullptr,
                                        nullptr,
                                        nullptr),
              0);

    PH_ONLINE_JIT_TABLE_METRICS metrics = {};
    metrics.SizeOfStruct = sizeof(metrics);
    ASSERT_GE(PhOnlineJitGetTableMetrics(table.get(), &metrics), 0);
    EXPECT_EQ(metrics.AlgorithmId, PH_ONLINE_JIT_METRICS_ALGORITHM_PILOT_MPHF);
    EXPECT_EQ(metrics.NumberOfKeys, n);
    if (n >= 100000) {
      const double bpk =
          (static_cast<double>(metrics.TableDataSizeInBytes) * 8.0) /
          static_cast<double>(n);
      EXPECT_GE(bpk, 2.50) << "n=" << n;
      EXPECT_LE(bpk, 2.70) << "n=" << n;
    }

    std::vector<uint32_t> batch_out(n, 0xFFFFFFFFu);
    ASSERT_GE(PhOnlineJitIndex32Batch(table.get(),
                                      master32.data(),
                                      n,
                                      batch_out.data()),
              0);

    std::vector<uint32_t> prefetch_out(n, 0xFFFFFFFFu);
    ASSERT_GE(PhOnlineJitIndex32BatchPrefetch(table.get(),
                                              master32.data(),
                                              n,
                                              prefetch_out.data()),
              0);
    EXPECT_EQ(batch_out, prefetch_out) << "n=" << n;

    std::vector<uint8_t> seen(n, 0);
    for (size_t i = 0; i < n; ++i) {
      ASSERT_LT(batch_out[i], static_cast<uint32_t>(n)) << "n=" << n << " i=" << i;
      EXPECT_EQ(seen[batch_out[i]], 0u) << "collision at n=" << n << " idx=" << batch_out[i];
      seen[batch_out[i]] = 1u;
    }

    if (n == 1000 || n == 1000000) {
      const size_t stride = (n == 1000000) ? 997u : 1u;
      for (size_t i = 0; i < n; i += stride) {
        uint32_t single = 0xFFFFFFFFu;
        ASSERT_GE(PhOnlineJitIndex32(table.get(), master32[i], &single), 0);
        EXPECT_EQ(single, batch_out[i]);
      }
      uint32_t out16[16];
      ASSERT_GE(PhOnlineJitIndex32x16(table.get(), master32.data(), out16), 0);
      for (size_t lane = 0; lane < 16; ++lane) {
        EXPECT_EQ(out16[lane], batch_out[lane]);
      }
    }
  }

  // Full-width NON-DOWNSIZED 64-bit keys (including 0ULL and UINT64_MAX) up to 300,000 keys
  // (exercising multi-shard parallel 64-bit PilotMphf + prefetched 64-bit lookup!).
  std::vector<uint64_t> master64;
  master64.reserve(300000);
  master64.push_back(0ULL);
  master64.push_back(0xFFFFFFFFFFFFFFFFULL);
  for (uint64_t i = 1; master64.size() < 300000; ++i) {
    uint64_t k = Mix64(i);
    if (k != 0ULL && k != 0xFFFFFFFFFFFFFFFFULL) {
      master64.push_back(k);
    }
  }

  for (size_t n : {size_t{1}, size_t{65}, size_t{4096}, size_t{300000}}) {
    PH_ONLINE_JIT_TABLE *raw_table = nullptr;
    ASSERT_GE(PhOnlineJitCreateTable64Ex(context.get(),
                                         PhOnlineJitHashXorShiftMultiplyRX,
                                         master64.data(),
                                         n,
                                         &Modes.Pilot,
                                         &raw_table),
              0)
        << "n64=" << n;
    auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
        raw_table, &PhOnlineJitReleaseTable);

    uint32_t dummy = 0;
    EXPECT_EQ(PhOnlineJitIndex32(table.get(), 0u, &dummy), PH_E_NOT_IMPLEMENTED);

    if (n >= 300000) {
      PH_ONLINE_JIT_TABLE_METRICS m64 = {};
      m64.SizeOfStruct = sizeof(m64);
      ASSERT_GE(PhOnlineJitGetTableMetrics(table.get(), &m64), 0);
      const double bpk64 =
          (static_cast<double>(m64.TableDataSizeInBytes) * 8.0) /
          static_cast<double>(n);
      EXPECT_GE(bpk64, 2.55);
      EXPECT_LE(bpk64, 2.68);
    }

    std::vector<uint32_t> batch_out(n, 0xFFFFFFFFu);
    ASSERT_GE(PhOnlineJitIndex64Batch(table.get(),
                                      master64.data(),
                                      n,
                                      batch_out.data()),
              0);
    std::vector<uint32_t> pref_out(n, 0xFFFFFFFFu);
    ASSERT_GE(PhOnlineJitIndex64BatchPrefetch(table.get(),
                                              master64.data(),
                                              n,
                                              pref_out.data()),
              0);
    EXPECT_EQ(batch_out, pref_out);

    std::vector<uint8_t> seen(n, 0);
    for (size_t i = 0; i < n; ++i) {
      ASSERT_LT(batch_out[i], static_cast<uint32_t>(n));
      EXPECT_EQ(seen[batch_out[i]], 0u);
      seen[batch_out[i]] = 1u;
    }

    if (n == 65) {
      for (size_t i = 0; i < n; ++i) {
        uint32_t single = 0xFFFFFFFFu;
        ASSERT_GE(PhOnlineJitIndex64(table.get(), master64[i], &single), 0);
        EXPECT_EQ(single, batch_out[i]);
      }
    }
  }

  // Multi-shard parallel duplicate-key rejection (300,000 keys across multiple worker threads).
  {
    std::vector<uint64_t> dup_multi(master64.begin(), master64.begin() + 300000);
    dup_multi[299999] = dup_multi[12345];
    PH_ONLINE_JIT_TABLE *rejected_multi = nullptr;
    EXPECT_LT(PhOnlineJitCreateTable64Ex(context.get(),
                                         PhOnlineJitHashXorShiftMultiplyRX,
                                         dup_multi.data(),
                                         dup_multi.size(),
                                         &Modes.Pilot,
                                         &rejected_multi),
              0);
    EXPECT_EQ(rejected_multi, nullptr);
  }
}

TEST(PerfectHashOnlineJitTests, StreamingBatchAsymmetricRingBoundaries) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  ASSERT_EQ(PhOnlineJitSetDeterministicRngSeed(raw, 0x4893f934893ULL, 1), S_OK);

  constexpr uint32_t count = 257;
  std::vector<uint32_t> keys, probes, expected;
  for (uint32_t i = 0; i < count; ++i) {
    keys.push_back(i + 1);
  }
  // Permute all ordinals once, then repeatedly probe a small subset.
  for (uint32_t i = 0; i < 519; ++i) {
    const auto ordinal = i < count ? (i * 67) % count : i % 7;
    probes.push_back(keys[ordinal]);
    expected.push_back(ordinal);
  }
  for (auto hash : {PhOnlineJitHashMultiplyShiftR, PhOnlineJitHashMultiplyShiftRX,
                    PhOnlineJitHashMulshrolate2RX, PhOnlineJitHashMulshrolate4RX,
                    PhOnlineJitHashXorShiftMultiplyRX,
                    PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
    SCOPED_TRACE(hash);
    for (auto bytes : {2u, 4u}) {
      SCOPED_TRACE(bytes);
      auto flags = Modes.Preserve;
      flags.NoAssigned16 = bytes == 4;
      for (bool reverse : {false, true}) {
        SCOPED_TRACE(reverse);
        ASSERT_EQ(PhOnlineJitSetFastRangeOptions(
            raw, reverse ? 2.5 : 0.5, reverse ? 0.5 : 2.5, 0), S_OK);
        PH_ONLINE_JIT_TABLE *t = nullptr;
        ASSERT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, keys.data(), count,
                                             &flags, &t), S_OK);
        OnlineTable table(t, PhOnlineJitReleaseTable);
        PH_ONLINE_JIT_TABLE_INFO info{};
        ASSERT_EQ(PhOnlineJitGetTableInfo(t, &info), S_OK);
        ASSERT_EQ(info.AssignedElementSizeInBytes, bytes);
        ASSERT_EQ(info.NumberOfTableElements > 2ull * info.HashMask, reverse);

        auto check = [&](auto batch, size_t length) {
          auto out = MakeGuardedIndexes(length, UINT32_MAX);
          ASSERT_EQ(batch(t, probes.data(), length, out.data()), S_OK);
          EXPECT_EQ(out.back(), UINT32_MAX);
          EXPECT_TRUE(std::equal(out.begin(), out.end() - 1, expected.begin()));
        };
        check(PhOnlineJitIndex32BatchPrefetch, probes.size());
        EXPECT_EQ(PhOnlineJitIndex32BatchStreaming(t, nullptr, 0, nullptr), S_OK);
        for (auto length : {1u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u,
                            129u, 191u, 192u, 193u, 257u, 519u}) {
          SCOPED_TRACE(length);
          check(PhOnlineJitIndex32BatchStreaming, length);
        }
        EXPECT_FALSE(t->UsePrefetchBatch);
        check(PhOnlineJitIndex32BatchPrefetch, probes.size());
        check(PhOnlineJitIndex32Batch, probes.size());
      }
    }
  }
}

TEST(PerfectHashOnlineJitTests, StreamingBatchRejectsInvalidInputs) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      context(raw, PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(raw, 1), S_OK);
  constexpr auto hash = PhOnlineJitHashMultiplyShiftRX;
  std::vector<uint32_t> keys;
  std::vector<PH_KEY128> pairs;
  for (uint32_t i = 1; i <= 257; ++i) {
    keys.push_back(i);
    pairs.push_back({i, 42});
  }
  PH_ONLINE_JIT_TABLE *t = nullptr;
  uint32_t out = UINT32_MAX;
  auto stream = PhOnlineJitIndex32BatchStreaming;
  EXPECT_EQ(stream(nullptr, keys.data(), 1, &out), E_INVALIDARG);
  for (auto flags : {Modes.Plain, Modes.Split, Modes.Fast, Modes.Pilot}) {
    SCOPED_TRACE(FlagWord(flags));
    ASSERT_EQ(PhOnlineJitCreateTable32Ex(raw, hash, keys.data(), keys.size(),
                                         &flags, &t), S_OK);
    OnlineTable table(t, PhOnlineJitReleaseTable);
    EXPECT_EQ(stream(t, keys.data(), 1, &out), PH_E_NOT_IMPLEMENTED);
  }
  ASSERT_EQ(PhOnlineJitSetFastRangeOptions(raw, 0.5, 2.5, 0), S_OK);
  ASSERT_EQ(PhOnlineJitCreateTable32(raw, hash, keys.data(), keys.size(), &t),
            S_OK);
  OnlineTable native(t, PhOnlineJitReleaseTable);
  EXPECT_EQ(stream(t, nullptr, 1, &out), E_INVALIDARG);
  EXPECT_EQ(stream(t, keys.data(), 1, nullptr), E_INVALIDARG);
  auto wide = MakeDownsized64Keys(keys.size());
  ASSERT_EQ(PhOnlineJitCreateTable64(raw, hash, wide.data(), wide.size(), &t),
            S_OK);
  OnlineTable downsized(t, PhOnlineJitReleaseTable);
  EXPECT_EQ(stream(t, keys.data(), 1, &out), PH_E_NOT_IMPLEMENTED);
  ASSERT_EQ(PhOnlineJitCreateTable128(raw, hash, pairs.data(), pairs.size(), &t),
            S_OK);
  OnlineTable projected(t, PhOnlineJitReleaseTable);
  EXPECT_EQ(stream(t, keys.data(), 1, &out), PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(out, UINT32_MAX);
}

TEST(PerfectHashOnlineJitTests, PrefetchedStreamingBatchChm01ExactParityAllModesAndGoodHashes) {
  ScopedEnvVar concurrency_cap("PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "4");

  auto context = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      nullptr, &PhOnlineJitClose);
  PH_ONLINE_JIT_CONTEXT *raw_context = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_context), 0);
  context.reset(raw_context);

  std::vector<uint32_t> keys;
  keys.reserve(257);
  for (uint32_t i = 1; keys.size() < 257; ++i) {
    uint32_t k = (i * 2654435761u) ^ 0xC3A5C85Cu;
    if (k != 0u && k != 0xFFFFFFFFu) {
      keys.push_back(k);
    }
  }

  const PH_ONLINE_JIT_HASH_FUNCTION kHashes[6] = {
      PhOnlineJitHashMultiplyShiftR,
      PhOnlineJitHashMultiplyShiftRX,
      PhOnlineJitHashMulshrolate2RX,
      PhOnlineJitHashMulshrolate4RX,
      PhOnlineJitHashXorShiftMultiplyRX,
      PhOnlineJitHashMultiplyXorShiftMultiplyRX,
  };

  for (auto hash_fn : kHashes) {
    for (auto mode_flag : {Modes.Plain, Modes.Split, Modes.Fast}) {
      for (bool no_a16 : {false, true}) {
        auto create_flags = mode_flag;
        create_flags.SortKeys = 1;
        create_flags.NoAssigned16 = no_a16;
        PH_ONLINE_JIT_TABLE *raw_table = nullptr;
        ASSERT_GE(PhOnlineJitCreateTable32Ex(context.get(),
                                             hash_fn,
                                             keys.data(),
                                             keys.size(),
                                             &create_flags,
                                             &raw_table),
                  0);
        auto table = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
            raw_table, &PhOnlineJitReleaseTable);

        std::vector<uint32_t> expected(keys.size(), 0xFFFFFFFFu);
        for (size_t i = 0; i < keys.size(); ++i) {
          ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &expected[i]), 0);
        }

        // Test explicit PhOnlineJitIndex32BatchPrefetch across ring-buffer boundary lengths.
        for (size_t len : {size_t{0}, size_t{1}, size_t{31}, size_t{32}, size_t{33},
                           size_t{63}, size_t{64}, size_t{65}, size_t{257}}) {
          auto out = MakeGuardedIndexes(len, 0xBEEFCAFEu);
          ASSERT_GE(PhOnlineJitIndex32BatchPrefetch(
                        table.get(),
                        len > 0 ? keys.data() : nullptr,
                        len,
                        len > 0 ? out.data() : nullptr),
                    0);
          for (size_t i = 0; i < len; ++i) {
            EXPECT_EQ(out[i], expected[i])
                << "hash=" << static_cast<int>(hash_fn) << " mode=" << FlagWord(mode_flag)
                << " no_a16=" << no_a16 << " len=" << len << " i=" << i;
          }
          EXPECT_EQ(out[len], 0xBEEFCAFEu);
        }

        // Exercise PrefetchBatch through PhOnlineJitIndex32Batch.
        const int32_t pref_compile_hr = PhOnlineJitCompileTableEx(
            context.get(),
            table.get(),
            PhOnlineJitBackendAuto,
            16u,
            PhOnlineJitMaxIsaAuto,
            &Modes.Prefetch,
            nullptr,
            nullptr);
        EXPECT_TRUE(pref_compile_hr >= 0 ||
                    pref_compile_hr == PH_E_NOT_IMPLEMENTED ||
                    pref_compile_hr == PH_E_LLVM_BACKEND_NOT_FOUND);
        std::vector<uint32_t> batch_out(keys.size(), 0xFFFFFFFFu);
        ASSERT_GE(PhOnlineJitIndex32Batch(table.get(),
                                          keys.data(),
                                          keys.size(),
                                          batch_out.data()),
                  0);
        EXPECT_EQ(batch_out, expected);
      }
    }
  }

  // Also test 64-bit downsized PhOnlineJitIndex64BatchPrefetch across chunk boundaries.
  auto keys64 = MakeDownsized64Keys(305);
  PH_ONLINE_JIT_TABLE *raw_t64 = nullptr;
  auto preserve = Modes.Fast;
  preserve.PreserveKeyOrder = 1;
  ASSERT_GE(PhOnlineJitCreateTable64Ex(
                context.get(),
                PhOnlineJitHashMulshrolate4RX,
                keys64.data(),
                keys64.size(),
                &preserve,
                &raw_t64),
            0);
  auto t64 = std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
      raw_t64, &PhOnlineJitReleaseTable);
  std::vector<uint32_t> out64(keys64.size(), 0xFFFFFFFFu);
  ASSERT_GE(PhOnlineJitIndex64BatchPrefetch(t64.get(),
                                            keys64.data(),
                                            keys64.size(),
                                            out64.data()),
            0);
  for (size_t i = 0; i < keys64.size(); ++i) {
    EXPECT_EQ(out64[i], static_cast<uint32_t>(i));
  }

  // Verify 5-seed MultiplyXorShiftMultiplyRX compiled with
  // PrefetchBatch on both 32-bit and downsized
  // 64-bit, and verify out-of-range hash function IDs return E_INVALIDARG.
  {
    PH_ONLINE_JIT_TABLE *invalid_tbl = nullptr;
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(
                  context.get(),
                  static_cast<PH_ONLINE_JIT_HASH_FUNCTION>(99),
                  keys.data(),
                  keys.size(),
                  &Modes.Preserve,
                  &invalid_tbl),
              E_INVALIDARG);
    EXPECT_EQ(invalid_tbl, nullptr);

    for (auto five_seed_hash : {PhOnlineJitHashMulshrolate4RX,
                                PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
      PH_ONLINE_JIT_TABLE *raw_mxs32 = nullptr;
      ASSERT_GE(PhOnlineJitCreateTable32Ex(
                    context.get(),
                    five_seed_hash,
                    keys.data(),
                    keys.size(),
                    &Modes.Preserve,
                    &raw_mxs32),
                0);
      auto mxs32 = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                   decltype(&PhOnlineJitReleaseTable)>(
          raw_mxs32, &PhOnlineJitReleaseTable);
      int32_t compile32_hr = PhOnlineJitCompileTableEx(
          context.get(),
          mxs32.get(),
          PhOnlineJitBackendAuto,
          4u,
          PhOnlineJitMaxIsaAuto,
          &Modes.Prefetch,
          nullptr,
          nullptr);
      EXPECT_TRUE(compile32_hr >= 0 ||
                  compile32_hr == PH_E_LLVM_BACKEND_NOT_FOUND ||
                  compile32_hr == PH_E_NOT_IMPLEMENTED);

      std::vector<uint32_t> mxs32_batch(keys.size(), 0xFFFFFFFFu);
      std::vector<uint32_t> mxs32_pref(keys.size(), 0xFFFFFFFFu);
      ASSERT_GE(PhOnlineJitIndex32Batch(
                    mxs32.get(), keys.data(), keys.size(), mxs32_batch.data()),
                0);
      ASSERT_GE(PhOnlineJitIndex32BatchPrefetch(
                    mxs32.get(), keys.data(), keys.size(), mxs32_pref.data()),
                0);
      for (size_t i = 0; i < keys.size(); ++i) {
        EXPECT_EQ(mxs32_batch[i], static_cast<uint32_t>(i));
        EXPECT_EQ(mxs32_pref[i], static_cast<uint32_t>(i));
      }

      PH_ONLINE_JIT_TABLE *raw_mxs64 = nullptr;
      ASSERT_GE(PhOnlineJitCreateTable64Ex(
                    context.get(),
                    five_seed_hash,
                    keys64.data(),
                    keys64.size(),
                    &Modes.Preserve,
                    &raw_mxs64),
                0);
      auto mxs64 = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                   decltype(&PhOnlineJitReleaseTable)>(
          raw_mxs64, &PhOnlineJitReleaseTable);
      int32_t compile64_hr = PhOnlineJitCompileTableEx(
          context.get(),
          mxs64.get(),
          PhOnlineJitBackendAuto,
          4u,
          PhOnlineJitMaxIsaAuto,
          &Modes.Prefetch,
          nullptr,
          nullptr);
      EXPECT_TRUE(compile64_hr >= 0 ||
                  compile64_hr == PH_E_LLVM_BACKEND_NOT_FOUND ||
                  compile64_hr == PH_E_NOT_IMPLEMENTED);

      std::vector<uint32_t> mxs_batch(keys64.size(), 0xFFFFFFFFu);
      std::vector<uint32_t> mxs_pref(keys64.size(), 0xFFFFFFFFu);
      ASSERT_GE(PhOnlineJitIndex64Batch(
                    mxs64.get(), keys64.data(), keys64.size(), mxs_batch.data()),
                0);
      ASSERT_GE(PhOnlineJitIndex64BatchPrefetch(
                    mxs64.get(), keys64.data(), keys64.size(), mxs_pref.data()),
                0);
      for (size_t i = 0; i < keys64.size(); ++i) {
        EXPECT_EQ(mxs_batch[i], static_cast<uint32_t>(i));
        EXPECT_EQ(mxs_pref[i], static_cast<uint32_t>(i));
      }
    }
  }
}

TEST(PerfectHashOnlineJitTests,
     BipartiteAndFastRangeFixedSizeAnd1MKeysBijection) {
  PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_ctx), 0);
  ASSERT_NE(raw_ctx, nullptr);
  auto ctx = std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
      raw_ctx, &PhOnlineJitClose);
  ASSERT_GE(PhOnlineJitSetMaxConcurrency(ctx.get(), 1u), 0);
  ASSERT_GE(
      PhOnlineJitSetDeterministicRngSeed(ctx.get(), 0x2021050819811025ULL, 1u),
      0);

  // The default budget exhausts on this clustered set with Mulshrolate4RX.
#ifdef PERFECTHASH_TEST_ROOT_DIR
  {
    const std::string holo_path =
        std::string(PERFECTHASH_TEST_ROOT_DIR) + "/keys/HologramWorld-31016.keys";
    std::ifstream file(holo_path, std::ios::binary | std::ios::ate);
    ASSERT_TRUE(static_cast<bool>(file));
    const std::streamsize byte_len = file.tellg();
    ASSERT_GT(byte_len, 0);
    ASSERT_EQ(byte_len % static_cast<std::streamsize>(sizeof(uint32_t)), 0);
    std::vector<uint32_t> holo_keys(
        static_cast<size_t>(byte_len / sizeof(uint32_t)));
    file.seekg(0, std::ios::beg);
    ASSERT_TRUE(static_cast<bool>(
        file.read(reinterpret_cast<char *>(holo_keys.data()), byte_len)));
    std::sort(holo_keys.begin(), holo_keys.end());

    PH_ONLINE_JIT_TABLE *raw_holo = nullptr;
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(
                  ctx.get(),
                  PhOnlineJitHashMulshrolate4RX,
                  holo_keys.data(),
                  holo_keys.size(),
                  &Modes.SortedFast,
                  &raw_holo),
              PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED);
    EXPECT_EQ(raw_holo, nullptr);
    ASSERT_GE(PhOnlineJitCreateTable32Ex(
                  ctx.get(),
                PhOnlineJitHashMultiplyXorShiftMultiplyRX,
                  holo_keys.data(),
                  holo_keys.size(),
                  &Modes.SortedFast,
                  &raw_holo),
              0);
    auto holo_tbl =
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
            raw_holo, &PhOnlineJitReleaseTable);

    PH_ONLINE_JIT_TABLE_METRICS metrics = {};
    metrics.SizeOfStruct = sizeof(metrics);
    ASSERT_GE(PhOnlineJitGetTableMetrics(holo_tbl.get(), &metrics), 0);
    EXPECT_EQ(metrics.NumberOfTableElements, 67648u);
    EXPECT_EQ(metrics.AssignedElementSizeInBytes, 2u);

    std::vector<uint32_t> idx(holo_keys.size(), 0xFFFFFFFFu);
    ASSERT_GE(PhOnlineJitIndex32Batch(
                  holo_tbl.get(), holo_keys.data(), holo_keys.size(), idx.data()),
              0);
    std::vector<uint8_t> seen(holo_keys.size(), 0u);
    for (uint32_t v : idx) {
      ASSERT_LT(v, holo_keys.size());
      EXPECT_EQ(seen[v]++, 0u);
    }
  }
#endif

  ASSERT_GE(PhOnlineJitSetDeterministicRngSeed(ctx.get(), 0ULL, 0u), 0);
  ASSERT_GE(PhOnlineJitSetMaxConcurrency(ctx.get(), 16u), 0);

  // 2. 1,000,000 uniform 32-bit keys (including literal key 0, spanning all
  // 32 bits up to > 0x80000000u) under default Bipartite and FastRange modes:
  // verify the full bijection for both mixed hashes.
  {
    constexpr size_t kOneMillion = 1000000;
    auto permute32 = [](uint32_t x) -> uint32_t {
      x ^= x >> 16;
      x *= 0x7feb352du;
      x ^= x >> 15;
      x *= 0x846ca68bu;
      x ^= x >> 16;
      return x;
    };
    std::vector<uint32_t> keys1m(kOneMillion);
    keys1m[0] = 0u;
    const uint32_t fallback = permute32(0x12345678u);
    for (size_t i = 1; i < kOneMillion; ++i) {
      uint32_t v = permute32(static_cast<uint32_t>(i) ^ 0x9e3779b9u);
      keys1m[i] = (v == 0u) ? fallback : v;
    }
    std::sort(keys1m.begin(), keys1m.end());
    ASSERT_EQ(std::adjacent_find(keys1m.begin(), keys1m.end()), keys1m.end());

    for (const auto hash : {PhOnlineJitHashXorShiftMultiplyRX,
                            PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
      for (auto mode_flag : {Modes.Split, Modes.Fast}) {
        PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
        mode_flag.KeysAreSorted = 1;
        ASSERT_GE(PhOnlineJitCreateTable32Ex(
                      ctx.get(),
                      hash,
                      keys1m.data(),
                      keys1m.size(),
                      &mode_flag,
                      &raw_tbl),
                  0);
        auto tbl =
            std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
                raw_tbl, &PhOnlineJitReleaseTable);
        PH_ONLINE_JIT_TABLE_METRICS metrics{};
        ASSERT_EQ(PhOnlineJitGetTableMetrics(tbl.get(), &metrics), S_OK);
        EXPECT_EQ(metrics.NumberOfTableElements,
                  mode_flag.FastRange ?
                  2100256u : 2097152u);

        std::vector<uint32_t> idx(keys1m.size(), 0xFFFFFFFFu);
        ASSERT_GE(PhOnlineJitIndex32Batch(
                      tbl.get(), keys1m.data(), keys1m.size(), idx.data()),
                  0);
        std::vector<uint8_t> seen(keys1m.size(), 0u);
        for (uint32_t v : idx) {
          ASSERT_LT(v, keys1m.size());
          EXPECT_EQ(seen[v]++, 0u);
        }
      }
    }
  }
}

template <typename Key, typename Create, typename Scalar, typename Batch>
static void VerifyPilotRawDog(PH_ONLINE_JIT_CONTEXT *context, size_t count,
                              Create create, Scalar scalar, Batch batch,
                              Batch prefetch) {
  SCOPED_TRACE(sizeof(Key));
  SCOPED_TRACE(count);
  constexpr uint64_t multiplier = 0x9e3779b97f4a7c15ULL;
  std::vector<Key> keys(count);
  for (size_t i = 0; i < count; ++i) {
    keys[i] = static_cast<Key>(i * multiplier);
  }
  if constexpr (sizeof(Key) == 8) {
    keys[1] = uint64_t{1} << 32;  // Same low word as the zero key.
  }

  PH_ONLINE_JIT_TABLE *raw = nullptr;
  ASSERT_GE(create(context, PhOnlineJitHashMultiplyShiftR, keys.data(), count,
                   &Modes.Pilot, &raw), 0);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      table(raw, &PhOnlineJitReleaseTable);

  // Record exact member and non-member slots before any compilation.
  std::array<Key, 257> probes;
  std::array<uint32_t, 257> expected;
  for (size_t i = 0; i < probes.size(); ++i) {
    probes[i] = (i % 2) != 0 ? static_cast<Key>((count + i) * multiplier)
                             : keys[(i / 2) % count];
    ASSERT_GE(scalar(raw, probes[i], &expected[i]), 0);
  }
  ASSERT_EQ(raw->PilotBatch, nullptr);

  // Probe dispatch directly. Native and portable lookups normally return
  // identical slots. Override only a borrowed copy of the wrapper.
  auto recording = *raw;
  if constexpr (sizeof(Key) == 4) {
    recording.PilotBatch = [](const void *input, uint32_t *out, size_t n,
                              uint64_t *scratch) {
      ASSERT_EQ(n, 1u);
      EXPECT_EQ(scratch, nullptr);
      *out = *static_cast<const uint32_t *>(input);
    };
    uint32_t slot = 0;
    ASSERT_EQ(PhOnlineJitIndex32(&recording, UINT32_MAX, &slot), S_OK);
    EXPECT_EQ(slot, UINT32_MAX);
    EXPECT_EQ(PhOnlineJitIndex32(&recording, 0, nullptr), E_INVALIDARG);
  }
  recording.PilotBatch = [](const void *, uint32_t *out, size_t, uint64_t *) {
    out[0] = UINT32_MAX;
  };
  recording.UsePrefetchBatch = TRUE;
  std::array<uint32_t, 64> recorded;
  for (auto probe : {batch, prefetch}) {
    for (size_t n : {63u, 64u}) {
      recording.PilotHasPrefetch = FALSE;
      recorded.fill(UINT32_MAX - 1);
      ASSERT_GE(probe(&recording, probes.data(), n, recorded.data()), 0);
      EXPECT_EQ(recorded[0], n < 64 ? UINT32_MAX : expected[0]);
    }
    recording.PilotHasPrefetch = TRUE;
    recorded.fill(UINT32_MAX - 1);
    ASSERT_GE(probe(&recording, probes.data(), 64, recorded.data()), 0);
    EXPECT_EQ(recorded[0], UINT32_MAX);
  }
  recording.UsePrefetchBatch = FALSE;
  recording.PilotHasPrefetch = FALSE;
  // The million-key fixture crosses the 256 KiB automatic threshold.
  for (size_t n : {63u, 64u}) {
    recorded.fill(UINT32_MAX - 1);
    ASSERT_GE(batch(&recording, probes.data(), n, recorded.data()), 0);
    EXPECT_EQ(recorded[0], count == 1000000 && n >= 64 ? expected[0]
                                                      : UINT32_MAX);
  }

#ifndef PH_HAS_RAWDOG_JIT
  EXPECT_EQ(PhOnlineJitCompileTable(context, raw, PhOnlineJitBackendRawDogJit,
                                    16, PhOnlineJitMaxIsaAuto),
            PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(raw->PilotBatch, nullptr);
  std::array<uint32_t, 257> output;
  for (auto probe : {batch, prefetch}) {
    output.fill(UINT32_MAX);
    ASSERT_GE(probe(raw, probes.data(), probes.size(), output.data()), 0);
    EXPECT_EQ(output, expected);
  }
#else
  // Guard both arrays and scratch with inaccessible pages. Test every
  // remainder modulo 16 at naturally aligned, often non-vector-aligned bases.
  SYSTEM_INFO info = {};
  GetSystemInfo(&info);
  const size_t page = info.dwPageSize;
  ASSERT_GE(page, sizeof(probes));
  auto release = [](BYTE *p) { VirtualFree(p, 0, MEM_RELEASE); };
  std::unique_ptr<BYTE, decltype(release)> memory(
      static_cast<BYTE *>(VirtualAlloc(
          nullptr, 6 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)),
      release);
  ASSERT_NE(memory, nullptr);
  DWORD old = 0;
  ASSERT_TRUE(VirtualProtect(memory.get() + page, page, PAGE_NOACCESS, &old));
  ASSERT_TRUE(VirtualProtect(memory.get() + 3 * page, page, PAGE_NOACCESS,
                             &old));

  ASSERT_TRUE(VirtualProtect(memory.get() + 5 * page, page, PAGE_NOACCESS,
                             &old));
  ASSERT_GE(page, sizeof(uint64_t) * PH_PILOT_BATCH_SCRATCH_QWORDS);
  auto *scratch_end = reinterpret_cast<uint64_t *>(memory.get() + 5 * page);
#if defined(_M_X64) || defined(__x86_64__)
  auto *ordinary = scratch_end - 48;
#else
  uint64_t *ordinary = nullptr;
#endif

  const auto caps = {PhOnlineJitMaxIsaAuto, PhOnlineJitMaxIsaAvx,
                     PhOnlineJitMaxIsaAvx2, PhOnlineJitMaxIsaAvx512,
                     PhOnlineJitMaxIsaNeon, PhOnlineJitMaxIsaSve,
                     PhOnlineJitMaxIsaSve2};
  for (auto cap : caps) {
    SCOPED_TRACE(cap);
    for (uint32_t width : {1u, 2u, 4u, 8u, 16u}) {
      SCOPED_TRACE(width);
      for (auto flag : {Modes.Default, Modes.Prefetch, Modes.Deep}) {
        SCOPED_TRACE(FlagWord(flag));
        PH_ONLINE_JIT_BACKEND backend = PhOnlineJitBackendAuto;
        uint32_t actual = 0;
        const auto previous = raw->PilotBatch;
        auto options = flag;
        options.StrictVectorWidth = 1;
        const auto status = PhOnlineJitCompileTableEx(
            context, raw, PhOnlineJitBackendRawDogJit, width, cap,
            &options,
            &backend, &actual);
        if (flag.DeepPrefetchBatch && (width != 16 || !SupportsPilotD32(cap))) {
          EXPECT_EQ(status, width != 16 ? E_INVALIDARG : PH_E_NOT_IMPLEMENTED);
          EXPECT_EQ(previous, raw->PilotBatch);
          continue;
        }
        ASSERT_GE(status, 0);
        if (flag.DeepPrefetchBatch) {
          EXPECT_TRUE(raw->PilotHasPrefetch);
        }
        ASSERT_EQ(backend, PhOnlineJitBackendRawDogJit);
        ASSERT_EQ(actual, width);
        ASSERT_NE(raw->PilotBatch, nullptr);
        ASSERT_GT(raw->PilotCodeSize, 0u);
        if (!FlagWord(flag) && count != 1000000) {
          EXPECT_FALSE(raw->PilotHasPrefetch);
        }
#if defined(_M_X64) || defined(__x86_64__)
        // Parity also passes via the legacy batch entry. Check that
        // the emitter installed the scalar entry for every 32-bit table.
        const auto *code = reinterpret_cast<const BYTE *>(raw->PilotBatch);
        if constexpr (sizeof(Key) == 4) {
          ASSERT_GE(raw->PilotCodeSize, PH_PILOT_SCALAR32_SIZE);
          EXPECT_EQ(code[raw->PilotCodeSize - 1], PH_PILOT_SCALAR32_TAG);
        } else {
          EXPECT_EQ(code[raw->PilotCodeSize - 1], 0xc3u);
        }
        if (width < 4 || cap == PhOnlineJitMaxIsaAvx ||
            cap >= PhOnlineJitMaxIsaNeon) {
          EXPECT_FALSE(raw->PilotHasPrefetch);
        }
#elif defined(_M_ARM64) || defined(__aarch64__)
        if (cap >= PhOnlineJitMaxIsaAvx && cap <= PhOnlineJitMaxIsaAvx512) {
          EXPECT_FALSE(raw->PilotHasPrefetch);
        }
#endif
        EXPECT_EQ(raw->UsePrefetchBatch != FALSE, FlagWord(flag) != 0);
        auto native = raw->PilotBatch;
        auto *scratch = ordinary;
        if (flag.DeepPrefetchBatch) {
          scratch = scratch_end - PH_PILOT_BATCH_SCRATCH_QWORDS;
          ASSERT_EQ(raw->PilotHasPrefetch, PH_PILOT_PREFETCH_D32);
          native = reinterpret_cast<PH_PILOT_BATCH_FUNCTION>(
              reinterpret_cast<uintptr_t>(native) + PH_PILOT_D32_ENTRY_OFFSET);
          // Model legacy callers with a single block before a guard page
          // on x64, or no scratch at all on ARM64.
          std::array<uint32_t, 257> legacy_output{};
          raw->PilotBatch(probes.data(), legacy_output.data(), probes.size(),
                          ordinary);
          ASSERT_EQ(legacy_output, expected);
        }
        native(nullptr, nullptr, 0, scratch);
        for (size_t n = 1; n <= (flag.DeepPrefetchBatch ? 97u : 33u); ++n) {
          auto *input = reinterpret_cast<Key *>(
              memory.get() + page - n * sizeof(Key));
          auto *out = reinterpret_cast<uint32_t *>(
              memory.get() + 3 * page - n * sizeof(uint32_t));
          std::copy_n(probes.data(), n, input);
          std::fill_n(out, n, UINT32_MAX);
          native(input, out, n, scratch);
          ASSERT_TRUE(std::equal(out, out + n, expected.begin())) << n;
        }

        std::array<uint32_t, 257> output;
        for (auto probe : {batch, prefetch}) {
          output.fill(UINT32_MAX);
          ASSERT_GE(probe(raw, probes.data(), probes.size(), output.data()), 0);
          ASSERT_EQ(output, expected);
        }
        uint32_t slot;
        for (size_t i = 0; i < probes.size(); ++i) {
          slot = UINT32_MAX;
          ASSERT_EQ(scalar(raw, probes[i], &slot), S_OK);
          ASSERT_EQ(slot, expected[i]) << i;
        }
        if constexpr (sizeof(Key) == 4) {
          size_t n = 2;
          for (auto fixed : {PhOnlineJitIndex32x2, PhOnlineJitIndex32x4,
                             PhOnlineJitIndex32x8, PhOnlineJitIndex32x16}) {
            output.fill(UINT32_MAX);
            ASSERT_GE(fixed(raw, probes.data(), output.data()), 0);
            EXPECT_TRUE(std::equal(output.begin(), output.begin() + n,
                                   expected.begin()));
            EXPECT_EQ(output[n], UINT32_MAX);
            n *= 2;
          }
        } else {
          slot = UINT32_MAX;
          EXPECT_EQ(PhOnlineJitIndex32(raw, 0, &slot), PH_E_NOT_IMPLEMENTED);
          EXPECT_EQ(slot, UINT32_MAX);
        }
      }
    }
  }

  // A failed replacement must leave the previous code callable.
  const auto previous = raw->PilotBatch;
  const auto previous_size = raw->PilotCodeSize;
  raw->PilotCompileLock = 1;
  const auto locked = PhOnlineJitCompileTable(
      context, raw, PhOnlineJitBackendAuto, 1, PhOnlineJitMaxIsaAuto);
  raw->PilotCompileLock = 0;
  EXPECT_EQ(locked, PH_E_TABLE_LOCKED);
  EXPECT_EQ(PhOnlineJitCompileTable(context, raw, PhOnlineJitBackendLlvmJit,
                                    16, PhOnlineJitMaxIsaAuto),
            PH_E_NOT_IMPLEMENTED);
  EXPECT_EQ(raw->PilotBatch, previous);
  EXPECT_EQ(raw->PilotCodeSize, previous_size);
  EXPECT_EQ(raw->CompiledVectorWidth, 16u);
  std::array<uint32_t, 257> output;
  ASSERT_GE(batch(raw, probes.data(), probes.size(), output.data()), 0);
  EXPECT_EQ(output, expected);
#endif
}

TEST(PerfectHashOnlineJitTests, PilotRawDogNativeBatchParity) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw), 0);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)> context(
      raw, &PhOnlineJitClose);
  ASSERT_GE(PhOnlineJitSetMaxConcurrency(raw, 4), 0);
  ASSERT_GE(PhOnlineJitSetDeterministicRngSeed(raw, 123456789, 1), 0);
  for (size_t n : {7u, 262144u, 1000000u}) {
    VerifyPilotRawDog<uint32_t>(raw, n, PhOnlineJitCreateTable32Ex,
                                 PhOnlineJitIndex32, PhOnlineJitIndex32Batch,
                                 PhOnlineJitIndex32BatchPrefetch);
    VerifyPilotRawDog<uint64_t>(raw, n, PhOnlineJitCreateTable64Ex,
                                 PhOnlineJitIndex64, PhOnlineJitIndex64Batch,
                                 PhOnlineJitIndex64BatchPrefetch);
  }
}


TEST(PerfectHashOnlineJitTests,
     PilotEffectiveVectorWidthAndExplicitLlvmStrictWidth) {
  PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_ctx), 0);
  auto ctx =
      std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
          raw_ctx, &PhOnlineJitClose);

  std::vector<uint32_t> keys = {1, 3, 5, 7, 11, 13, 17, 19};
  PH_ONLINE_JIT_TABLE *raw_pilot = nullptr;
  auto pilot_flags = Modes.Pilot;
  pilot_flags.SortKeys = 1;
  ASSERT_GE(PhOnlineJitCreateTable32Ex(
                ctx.get(),
                PhOnlineJitHashMultiplyShiftR,
                keys.data(),
                keys.size(),
                &pilot_flags,
                &raw_pilot),
            0);
  auto pilot =
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
          raw_pilot, &PhOnlineJitReleaseTable);

  PH_ONLINE_JIT_BACKEND eff_backend = PhOnlineJitBackendAuto;
  uint32_t eff_width = 0;
  ASSERT_GE(PhOnlineJitCompileTableEx(ctx.get(),
                                      pilot.get(),
                                      PhOnlineJitBackendAuto,
                                      0,
                                      PhOnlineJitMaxIsaAuto,
                                      &Modes.Prefetch,
                                      &eff_backend,
                                      &eff_width),
            0);
  EXPECT_EQ(eff_backend, pilot->PilotBatch ? PhOnlineJitBackendRawDogJit
                                          : PhOnlineJitBackendAuto);
  if (!pilot->PilotBatch) {
    EXPECT_FALSE(pilot->PilotHasPrefetch);
  }
  EXPECT_EQ(eff_width, 16u);
  EXPECT_TRUE(pilot->UsePrefetchBatch);
#ifndef PH_HAS_RAWDOG_JIT
  EXPECT_EQ(PhOnlineJitCompileTableEx(
                ctx.get(), pilot.get(), PhOnlineJitBackendAuto, 16,
                PhOnlineJitMaxIsaAuto,
                &Modes.Strict,
                nullptr, nullptr), PH_E_NOT_IMPLEMENTED);
  EXPECT_TRUE(pilot->UsePrefetchBatch);
  EXPECT_EQ(pilot->CompiledVectorWidth, 16u);
  ASSERT_GE(PhOnlineJitCompileTableEx(
                ctx.get(), pilot.get(), PhOnlineJitBackendAuto, 16,
                PhOnlineJitMaxIsaAuto, nullptr, &eff_backend, &eff_width), 0);
  EXPECT_EQ(eff_backend, PhOnlineJitBackendAuto);
  EXPECT_EQ(eff_width, 1u);
#endif

  PH_ONLINE_JIT_TABLE *raw_chm = nullptr;
  ASSERT_GE(PhOnlineJitCreateTable32(ctx.get(),
                                     PhOnlineJitHashMultiplyShiftR,
                                     keys.data(),
                                     keys.size(),
                                     &raw_chm),
            0);
  auto chm =
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
          raw_chm, &PhOnlineJitReleaseTable);

  EXPECT_EQ(PhOnlineJitCompileTableEx(
                ctx.get(), chm.get(), PhOnlineJitBackendAuto, 16,
                PhOnlineJitMaxIsaAuto,
                &Modes.Deep,
                nullptr, nullptr), E_INVALIDARG);

  // Explicit LLVM backend with invalid width (3) must return E_INVALIDARG
  // directly rather than silently falling back across widths, and must not
  // mutate Table->UsePrefetchBatch on failure.
  eff_backend = PhOnlineJitBackendAuto;
  eff_width = 99u;
  EXPECT_EQ(chm->UsePrefetchBatch, FALSE);
  const int32_t bad_llvm_hr = PhOnlineJitCompileTableEx(
      ctx.get(),
      chm.get(),
      PhOnlineJitBackendLlvmJit,
      3,
      PhOnlineJitMaxIsaAuto,
      &Modes.Prefetch,
      &eff_backend,
      &eff_width);
  EXPECT_LT(bad_llvm_hr, 0);
  EXPECT_EQ(chm->UsePrefetchBatch, FALSE);

  // Explicit LLVM backend with strict width 16 under AVX must return
  // PH_E_NOT_IMPLEMENTED (or PH_E_LLVM_BACKEND_NOT_FOUND if absent) rather
  // than silently stepping down to a narrower width.
  eff_backend = PhOnlineJitBackendAuto;
  eff_width = 0u;
  const int32_t llvm16_hr = PhOnlineJitCompileTableEx(
      ctx.get(),
      chm.get(),
      PhOnlineJitBackendLlvmJit,
      16,
      PhOnlineJitMaxIsaAvx,
      &Modes.Strict,
      &eff_backend,
      &eff_width);
  EXPECT_LT(llvm16_hr, 0);
}

TEST(PerfectHashOnlineJitTests, CudaDescriptorSizeAndDownsizeBoundary) {
  PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw_ctx), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)> ctx(
      raw_ctx, &PhOnlineJitClose);
  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(ctx.get(), 1), S_OK);

  // Exercise the 32-bit run mask, then the four-to-five-run crossover,
  // including the highest input bit and both 32-bit halves.
  for (const uint64_t mask : {0xFFFFFFFF00000000ULL, 0xFF00FF00FF00FF00ULL,
                              0xFF00FF00FF00F700ULL}) {
    SCOPED_TRACE(mask);
    std::vector<uint64_t> keys;
    for (uint64_t i = 0; i < 128; ++i) {
      keys.push_back(Mix64(i) & mask);
    }
    PH_ONLINE_JIT_TABLE *raw = nullptr;
    ASSERT_EQ(PhOnlineJitCreateTable64Ex(ctx.get(), PhOnlineJitHashMulshrolate4RX,
                                         keys.data(), keys.size(),
                                         &Modes.Fast,
                                         &raw), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(raw, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d = {};
    EXPECT_EQ(PhOnlineJitGetCudaTableDescriptor(raw, nullptr), E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitGetCudaTableDescriptor(raw, &d), E_INVALIDARG);
    d.SizeOfStruct = sizeof(d) - 1;
    EXPECT_EQ(PhOnlineJitGetCudaTableDescriptor(raw, &d), E_INVALIDARG);
    d.SizeOfStruct = sizeof(d);
    EXPECT_EQ(PhOnlineJitGetCudaTableDescriptor(nullptr, &d), E_INVALIDARG);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(raw, &d), S_OK);
    EXPECT_EQ(d.SizeOfStruct, sizeof(d));
    EXPECT_EQ(d.HashAbiVersion, PhOnlineJitGetHashAbiVersion());
    EXPECT_EQ(d.Info.DownsizeBitmap, mask);
    EXPECT_EQ(FlagWord(d.Flags), FlagWord(Modes.FastSplit));
    EXPECT_EQ(d.SecondOffset, d.Info.HashMask);
    EXPECT_EQ(d.TableDataSizeInBytes,
              d.Info.NumberOfTableElements * d.Info.AssignedElementSizeInBytes);
    EXPECT_EQ(d.DownsizeMode, mask == 0xFF00FF00FF00F700ULL
                                 ? PH_ONLINE_JIT_CUDA_DOWNSIZE_PREFIX
                                 : PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS);

    // Verify the mapping of each input bit independently, including bits
    // that must drop out when looking up a non-member.
    uint64_t next_bit = 1;
    for (unsigned bit = 0; bit < 64; ++bit) {
      const uint64_t value = 1ULL << bit;
      uint64_t actual = 0;
      if (d.DownsizeMode == PH_ONLINE_JIT_CUDA_DOWNSIZE_RUNS) {
        for (unsigned i = 0; i < 4; ++i) {
          ASSERT_LT(d.RunShift[i], 64u);
          actual |= (value >> d.RunShift[i]) & d.RunMask[i];
        }
      } else {
        actual = value & mask;
        for (unsigned i = 0; i < 6; ++i) {
          const auto move = actual & d.MoveMask[i];
          actual = (actual ^ move) | (move >> (1u << i));
        }
      }
      EXPECT_EQ(actual, (value & mask) ? next_bit : 0) << bit;
      if (value & mask) {
        next_bit <<= 1;
      }
    }
  }
}

TEST(PerfectHashOnlineJitTests,
     CudaSourceEmitsConstantTimeDownsizeSmemHelpersAndHoistedMlpKernels) {
  PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_ctx), 0);
  auto ctx =
      std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
          raw_ctx, &PhOnlineJitClose);

  auto fetch_cuda_source = [](PH_ONLINE_JIT_TABLE *tbl,
                              PCPH_ONLINE_JIT_CUDA_SOURCE_FLAGS flags) -> std::string {
    char *raw_src = nullptr;
    size_t src_size = 0;
    if (PhOnlineJitGetCudaSourceEx(tbl, flags, &raw_src, &src_size) < 0 ||
        raw_src == nullptr) {
      return {};
    }
    std::string out(raw_src, src_size);
    PhOnlineJitFreeCudaSource(raw_src);
    return out;
  };

  // 1. 32-bit table: verify __ldg load_global_table_value, load_table_to_smem,
  // index_from_key_smem, hoisted-MLP index_kernel, and index_smem_kernel.
  {
    std::vector<uint32_t> keys32;
    for (uint32_t i = 1; i <= 128; ++i) {
      keys32.push_back(i * 2654435761u);
    }
    PH_ONLINE_JIT_TABLE *raw_t32 = nullptr;
    auto fast = Modes.Fast;
    fast.SortKeys = 1;
    ASSERT_GE(PhOnlineJitCreateTable32Ex(ctx.get(),
                                         PhOnlineJitHashMulshrolate4RX,
                                         keys32.data(),
                                         keys32.size(),
                                         &fast,
                                         &raw_t32),
              0);
    auto t32 =
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
            raw_t32, &PhOnlineJitReleaseTable);

    const std::string full_src = fetch_cuda_source(t32.get(), nullptr);
    ASSERT_FALSE(full_src.empty());
    EXPECT_NE(full_src.find("PERFECTHASH_CUDA_HOST_DEVICE"), std::string::npos);
    EXPECT_NE(full_src.find("PERFECTHASH_CUDA_TABLE_STORAGE"),
              std::string::npos);
    EXPECT_NE(full_src.find("static __device__ constexpr"), std::string::npos);
    EXPECT_NE(full_src.find("PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME"),
              std::string::npos);
    EXPECT_NE(full_src.find("inline constexpr size_t table_data_bytes ="),
              std::string::npos);
    EXPECT_NE(full_src.find("inline constexpr size_t required_smem_bytes ="),
              std::string::npos);
    EXPECT_NE(full_src.find("load_global_table_value("), std::string::npos);
    EXPECT_NE(full_src.find("__ldg(global_table + index)"), std::string::npos);
    EXPECT_NE(full_src.find("index_from_key_global("), std::string::npos);
    EXPECT_NE(full_src.find("static_cast<uint32_t>(table[slots.first])"),
              std::string::npos);
    EXPECT_NE(full_src.find("load_table_to_smem("), std::string::npos);
    EXPECT_NE(full_src.find("index_from_key_smem("), std::string::npos);
    EXPECT_NE(full_src.find("dynamic_smem_size_bytes()"), std::string::npos);
    EXPECT_NE(full_src.find("local_slots[kItemsPerThread]"), std::string::npos);
    EXPECT_EQ(full_src.find("extract_bits64"), std::string::npos);
    EXPECT_EQ(full_src.find("fits_in_default_smem"), std::string::npos);
    EXPECT_EQ(full_src.find("while (bitmap)"), std::string::npos);

    const std::string omit_both = fetch_cuda_source(
        t32.get(),
        &Modes.Fragment);
    ASSERT_FALSE(omit_both.empty());
    EXPECT_NE(omit_both.find("has_embedded_table_data = false"),
              std::string::npos);
    const size_t cuda_guard_pos =
        omit_both.rfind("#if defined(__CUDACC__) || defined(__CUDACC_RTC__)");
    ASSERT_NE(cuda_guard_pos, std::string::npos);
    const std::string host_visible_prefix = omit_both.substr(0, cuda_guard_pos);
    EXPECT_NE(host_visible_prefix.find("index_from_key("), std::string::npos);
    EXPECT_EQ(host_visible_prefix.find("threadIdx"), std::string::npos);
    EXPECT_EQ(host_visible_prefix.find("blockDim"), std::string::npos);
    EXPECT_EQ(host_visible_prefix.find("__syncthreads"), std::string::npos);
    // Every host-visible helper uses PERFECTHASH_CUDA_HOST_DEVICE rather than
    // bare __host__/__device__, so plain C++17 (-fsyntax-only without CUDA
    // headers) parses cleanly.
    const size_t ns_pos = host_visible_prefix.find("namespace perfecthash");
    ASSERT_NE(ns_pos, std::string::npos);
    const std::string ns_host_body = host_visible_prefix.substr(ns_pos);
    EXPECT_EQ(ns_host_body.find("__host__"), std::string::npos);
    EXPECT_EQ(ns_host_body.find("__forceinline__"), std::string::npos);
    EXPECT_NE(omit_both.find("load_table_to_smem("), std::string::npos);
    EXPECT_NE(omit_both.find("index_from_key_smem("), std::string::npos);
    EXPECT_EQ(omit_both.find("PERFECTHASH_ONLINE_JIT_INDEX_KERNEL_NAME("),
              std::string::npos);
    EXPECT_EQ(omit_both.find("PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME("),
              std::string::npos);
  }

  // 2. Downsized 64-bit table with <= 8 bit-runs (2 separate runs: bits [12..15]
  // and bits [40..47]): verify fused shift+mask bit-run expression in downsize_key.
  {
    std::vector<uint64_t> run2_keys;
    for (uint64_t i = 1; i <= 96; ++i) {
      const uint64_t lo_nib = (i & 0xFULL) << 12u;
      const uint64_t hi_byte = ((i * 17ULL) & 0xFFULL) << 40u;
      run2_keys.push_back((1ULL << 58u) | hi_byte | lo_nib);
    }
    for (auto run2_hash :
         {PhOnlineJitHashMulshrolate2RX, PhOnlineJitHashXorShiftMultiplyRX}) {
      PH_ONLINE_JIT_TABLE *raw_run2 = nullptr;
      ASSERT_GE(PhOnlineJitCreateTable64Ex(
                    ctx.get(),
                    run2_hash,
                    run2_keys.data(),
                    run2_keys.size(),
                    &Modes.Preserve,
                    &raw_run2),
                0);
      auto run2 = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                  decltype(&PhOnlineJitReleaseTable)>(
          raw_run2, &PhOnlineJitReleaseTable);

      PH_ONLINE_JIT_TABLE_INFO info = {};
      ASSERT_GE(PhOnlineJitGetTableInfo(run2.get(), &info), 0);
      ASSERT_NE(info.DownsizeBitmap, 0ULL);

      const std::string src = fetch_cuda_source(
          run2.get(), &Modes.External);
      ASSERT_FALSE(src.empty());
      EXPECT_NE(src.find("uint64_t result ="), std::string::npos);
      EXPECT_EQ(src.find("while (bitmap)"), std::string::npos);
    }
  }

  // 3. Downsized 64-bit table with > 8 non-adjacent 1-bit runs (12 alternating
  // even bit positions 0, 4, 8, ..., 44 plus constant bit 60): verify 6-stage
  // parallel-prefix compress emission in downsize_key with zero while-loops.
  {
    auto spread12 = [](uint32_t v) -> uint64_t {
      uint64_t out = (1ULL << 60u);
      for (unsigned b = 0; b < 12u; ++b) {
        if ((v >> b) & 1u) {
          out |= (1ULL << (b * 4u));
        }
      }
      return out;
    };
    std::vector<uint64_t> scattered_keys;
    for (uint32_t i = 1; i <= 256; ++i) {
      scattered_keys.push_back(spread12((i * 73u) & 0xFFFu));
    }
    std::sort(scattered_keys.begin(), scattered_keys.end());
    scattered_keys.erase(
        std::unique(scattered_keys.begin(), scattered_keys.end()),
        scattered_keys.end());
    ASSERT_GE(scattered_keys.size(), 128u);

    PH_ONLINE_JIT_TABLE *raw_scat = nullptr;
    ASSERT_GE(PhOnlineJitCreateTable64Ex(
                  ctx.get(),
                  PhOnlineJitHashMulshrolate4RX,
                  scattered_keys.data(),
                  scattered_keys.size(),
                  &Modes.Sorted,
                  &raw_scat),
              0);
    auto scat =
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
            raw_scat, &PhOnlineJitReleaseTable);

    PH_ONLINE_JIT_TABLE_INFO info = {};
    ASSERT_GE(PhOnlineJitGetTableInfo(scat.get(), &info), 0);
    ASSERT_NE(info.DownsizeBitmap, 0ULL);

    const std::string src = fetch_cuda_source(
        scat.get(), &Modes.External);
    ASSERT_FALSE(src.empty());
    EXPECT_NE(src.find("uint64_t x = key & downsize_bitmap;"),
              std::string::npos);
    EXPECT_NE(src.find("x = (x ^ t) | (t >>"), std::string::npos);
    EXPECT_EQ(src.find("while (bitmap)"), std::string::npos);
  }
}

TEST(PerfectHashOnlineJitTests,
     PilotMphfCudaSourceAndPackedTableData32AndFullWidth64) {
  PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_ctx), 0);
  auto ctx =
      std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
          raw_ctx, &PhOnlineJitClose);
  ASSERT_GE(PhOnlineJitSetMaxConcurrency(ctx.get(), 4u), 0);

  auto fetch_cuda_source = [](PH_ONLINE_JIT_TABLE *tbl,
                              PCPH_ONLINE_JIT_CUDA_SOURCE_FLAGS flags) -> std::string {
    char *raw_src = nullptr;
    size_t src_size = 0;
    if (PhOnlineJitGetCudaSourceEx(tbl, flags, &raw_src, &src_size) < 0 ||
        raw_src == nullptr) {
      return {};
    }
    std::string out(raw_src, src_size);
    PhOnlineJitFreeCudaSource(raw_src);
    return out;
  };

  auto parse_u64_const = [](const std::string &src,
                            const char *decl_prefix,
                            bool hex) -> uint64_t {
    const size_t pos = src.find(decl_prefix);
    if (pos == std::string::npos) {
      return 0ULL;
    }
    const char *start = src.c_str() + pos + std::char_traits<char>::length(decl_prefix);
    return static_cast<uint64_t>(std::strtoull(start, nullptr, hex ? 16 : 10));
  };

  auto host_eval_packed_pilot = [](uint64_t key64,
                                   uint64_t number_of_keys,
                                   uint64_t global_seed,
                                   uint32_t num_parts,
                                   uint32_t buckets_per_part,
                                   uint32_t slots_per_part,
                                   size_t remap_bytes,
                                   const uint8_t *packed,
                                   bool *remapped = nullptr) -> uint32_t {
    uint64_t hx = key64 ^ global_seed;
    hx ^= hx >> 30u;
    hx *= 0xBF58476D1CE4E5B9ULL;
    hx ^= hx >> 27u;
    hx *= 0x94D049BB133111EBULL;
    hx ^= hx >> 31u;

    const uint32_t h_top = static_cast<uint32_t>(hx >> 32u);
    uint32_t part = 0u;
    uint32_t rem = h_top;
    if (num_parts > 1u) {
      const uint64_t part_prod =
          static_cast<uint64_t>(h_top) * static_cast<uint64_t>(num_parts);
      part = static_cast<uint32_t>(part_prod >> 32u);
      rem = static_cast<uint32_t>(part_prod);
    }
    const uint32_t sq = static_cast<uint32_t>(
        (static_cast<uint64_t>(rem) * static_cast<uint64_t>(rem)) >> 32u);
    const uint32_t skew = sq - (sq >> 2u) + (rem >> 2u);
    const uint32_t rel_bucket = static_cast<uint32_t>(
        (static_cast<uint64_t>(skew) * static_cast<uint64_t>(buckets_per_part)) >>
        32u);
    const size_t global_bucket =
        static_cast<size_t>(part) * static_cast<size_t>(buckets_per_part) +
        static_cast<size_t>(rel_bucket);
    const uint8_t pilot = packed[remap_bytes + global_bucket];

    uint64_t coeff =
        (static_cast<uint64_t>(pilot) + 1ULL) * 0x9E3779B97F4A7C15ULL;
    coeff = ((coeff ^ (coeff >> 30u)) * 0xBF58476D1CE4E5B9ULL) | 1ULL;

    const uint64_t a = hx ^ coeff;
    const uint64_t a0 = static_cast<uint32_t>(a);
    const uint64_t a1 = a >> 32u;
    const uint64_t b0 = static_cast<uint32_t>(coeff);
    const uint64_t b1 = coeff >> 32u;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid =
        (p00 >> 32u) + static_cast<uint32_t>(p01) + static_cast<uint32_t>(p10);
    const uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32u);
    const uint64_t hi = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
    const uint64_t fold = lo ^ hi;
    const uint32_t mix32 =
        static_cast<uint32_t>(fold >> 32u) ^ static_cast<uint32_t>(fold);
    const uint32_t rel_slot = static_cast<uint32_t>(
        (static_cast<uint64_t>(mix32) * static_cast<uint64_t>(slots_per_part)) >>
        32u);
    const uint64_t global_slot =
        static_cast<uint64_t>(part) * static_cast<uint64_t>(slots_per_part) +
        static_cast<uint64_t>(rel_slot);
    if (remapped) {
      *remapped = global_slot >= number_of_keys;
    }
    if (global_slot < number_of_keys) {
      return static_cast<uint32_t>(global_slot);
    }
    const size_t base = static_cast<size_t>(global_slot - number_of_keys) * 4u;
    return static_cast<uint32_t>(packed[base]) |
           (static_cast<uint32_t>(packed[base + 1u]) << 8u) |
           (static_cast<uint32_t>(packed[base + 2u]) << 16u) |
           (static_cast<uint32_t>(packed[base + 3u]) << 24u);
  };

  // 1. 32-bit PilotMphf for N = 1, 17 and 1024 (including
  // literal key 0 and UINT32_MAX), verifying packed table layout, TableInfo vs
  // TableMetrics consistency, absence of CHM01 two-slot symbols, and 100%
  // lookup parity against PhOnlineJitIndex32Batch.
  for (size_t target_n : {size_t{1}, size_t{17}, size_t{1024}}) {
    std::vector<uint32_t> keys32;
    keys32.reserve(target_n);
    keys32.push_back(0u);
    if (target_n > 1) {
      keys32.push_back(0xFFFFFFFFu);
    }
    for (uint32_t i = 1; keys32.size() < target_n; ++i) {
      const uint32_t k = (i * 2654435761u) ^ 0x5A5AA5A5u;
      if (k != 0u && k != 0xFFFFFFFFu) {
        keys32.push_back(k);
      }
    }

    PH_ONLINE_JIT_TABLE *raw_t32 = nullptr;
    ASSERT_GE(PhOnlineJitCreateTable32Ex(
                  ctx.get(),
                  PhOnlineJitHashMulshrolate4RX,
                  keys32.data(),
                  keys32.size(),
                  &Modes.Pilot,
                  &raw_t32),
              0);
    auto t32 =
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
            raw_t32, &PhOnlineJitReleaseTable);

    PH_ONLINE_JIT_TABLE_INFO info32 = {};
    ASSERT_GE(PhOnlineJitGetTableInfo(t32.get(), &info32), 0);
    EXPECT_EQ(info32.AssignedElementSizeInBytes, 1u);

    PH_ONLINE_JIT_TABLE_METRICS metrics32 = {};
    metrics32.SizeOfStruct = sizeof(metrics32);
    ASSERT_GE(PhOnlineJitGetTableMetrics(t32.get(), &metrics32), 0);

    void *raw_data = nullptr;
    size_t data_bytes = 0;
    uint32_t elem_size = 0;
    size_t elem_count = 0;
    ASSERT_GE(PhOnlineJitGetCudaTableData(t32.get(),
                                          &raw_data,
                                          &data_bytes,
                                          &elem_size,
                                          &elem_count),
              0);
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)> data_guard(
        raw_data, &PhOnlineJitFreeCudaTableData);
    EXPECT_EQ(elem_size, 1u);
    EXPECT_EQ(data_bytes, elem_count);
    EXPECT_EQ(data_bytes, static_cast<size_t>(metrics32.TableDataSizeInBytes));
    EXPECT_EQ(info32.NumberOfTableElements * info32.AssignedElementSizeInBytes,
              metrics32.TableDataSizeInBytes);

    // Also exercise optional nullptr output pointers on PhOnlineJitGetCudaTableData.
    void *raw_data_opt = nullptr;
    size_t opt_count = 0;
    ASSERT_GE(PhOnlineJitGetCudaTableData(
                  t32.get(), &raw_data_opt, nullptr, nullptr, &opt_count),
              0);
    PhOnlineJitFreeCudaTableData(raw_data_opt);
    EXPECT_EQ(opt_count, data_bytes);

    const std::string full_src = fetch_cuda_source(t32.get(), nullptr);
    ASSERT_FALSE(full_src.empty());
    EXPECT_NE(full_src.find("inline constexpr uint32_t algorithm_id = 100u;"),
              std::string::npos);
    EXPECT_NE(full_src.find("using original_key_type = uint32_t;"),
              std::string::npos);
    EXPECT_NE(full_src.find("using table_data_type = unsigned char;"),
              std::string::npos);
    EXPECT_NE(full_src.find("__umul64hi(a, coeff)"), std::string::npos);
    EXPECT_NE(full_src.find("PERFECTHASH_ONLINE_JIT_INDEX_SMEM_KERNEL_NAME"),
              std::string::npos);
    EXPECT_NE(
        full_src.find("dynamic_smem_size_bytes() < required_smem_bytes"),
        std::string::npos);
    EXPECT_EQ(full_src.find("slot_pair_from_key"), std::string::npos);
    EXPECT_EQ(full_src.find("slot_pair_type"), std::string::npos);
    EXPECT_EQ(full_src.find("hash_mask"), std::string::npos);
    EXPECT_EQ(full_src.find("index_mask"), std::string::npos);
    EXPECT_EQ(full_src.find("downsize_bitmap"), std::string::npos);
    EXPECT_EQ(full_src.find("__SIZEOF_INT128__"), std::string::npos);

    const uint64_t global_seed32 = parse_u64_const(
        full_src, "inline constexpr uint64_t global_seed = ", true);
    const uint32_t num_parts32 = static_cast<uint32_t>(parse_u64_const(
        full_src, "inline constexpr uint32_t num_parts = ", false));
    const uint32_t buckets_per_part32 = static_cast<uint32_t>(parse_u64_const(
        full_src, "inline constexpr uint32_t buckets_per_part = ", false));
    const uint32_t slots_per_part32 = static_cast<uint32_t>(parse_u64_const(
        full_src, "inline constexpr uint32_t slots_per_part = ", false));
    const size_t remap_count32 = static_cast<size_t>(parse_u64_const(
        full_src, "inline constexpr size_t remap_count = ", false));

    std::vector<uint32_t> expected32(keys32.size(), 0xFFFFFFFFu);
    ASSERT_GE(PhOnlineJitIndex32Batch(
                  t32.get(), keys32.data(), keys32.size(), expected32.data()),
              0);
    const auto *packed32 = static_cast<const uint8_t *>(raw_data);
    for (size_t i = 0; i < keys32.size(); ++i) {
      const uint32_t got =
          host_eval_packed_pilot(static_cast<uint64_t>(keys32[i]),
                                 keys32.size(),
                                 global_seed32,
                                 num_parts32,
                                 buckets_per_part32,
                                 slots_per_part32,
                                 remap_count32 * 4u,
                                 packed32);
      ASSERT_EQ(got, expected32[i]) << "n=" << target_n << " i=" << i;
    }

    // Check a nonmember known to take the overflow remap, even for a
    // singleton where both the member and all misses map to slot zero.
    std::vector<uint32_t> ordered(target_n);
    for (size_t i = 0; i < target_n; ++i) {
      ASSERT_LT(expected32[i], target_n);
      ordered[expected32[i]] = keys32[i];
    }
    bool remapped = false;
    uint32_t miss = 1;
    for (; miss < 65536; ++miss) {
      const auto slot = host_eval_packed_pilot(
          miss, target_n, global_seed32, num_parts32, buckets_per_part32,
          slots_per_part32, remap_count32 * 4u, packed32, &remapped);
      ASSERT_LT(slot, target_n);
      if (remapped && ordered[slot] != miss) {
        break;
      }
    }
    ASSERT_LT(miss, 65536u);
    PH_ONLINE_JIT_VERIFY verify{sizeof(PH_ONLINE_JIT_VERIFY), 0, target_n,
                              ordered.data(), nullptr, nullptr, nullptr};
    const uint32_t probes[] = {0, miss};
    uint32_t slots[2]{};
    ASSERT_EQ(PhOnlineJitLookupExact32(t32.get(), probes, 2, &verify, slots),
              S_OK);
    EXPECT_EQ(slots[0], expected32[0]);
    EXPECT_EQ(slots[1], UINT32_MAX);
  }

  // 2. Multi-part full-width non-downsized 64-bit PilotMphf (262,144 keys ->
  // NumParts == 2, including 0ULL and UINT64_MAX): verify packed table data
  // layout and host-visible plain C++17 fragment invariants across all keys.
  {
    std::vector<uint64_t> keys64;
    keys64.reserve(262144);
    keys64.push_back(0ULL);
    keys64.push_back(0xFFFFFFFFFFFFFFFFULL);
    for (uint64_t i = 1; keys64.size() < 262144; ++i) {
      const uint64_t k = Mix64(i);
      if (k != 0ULL && k != 0xFFFFFFFFFFFFFFFFULL) {
        keys64.push_back(k);
      }
    }

    PH_ONLINE_JIT_TABLE *raw_t64 = nullptr;
    ASSERT_GE(PhOnlineJitCreateTable64Ex(
                  ctx.get(),
                  PhOnlineJitHashMulshrolate4RX,
                  keys64.data(),
                  keys64.size(),
                  &Modes.Pilot,
                  &raw_t64),
              0);
    auto t64 =
        std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>(
            raw_t64, &PhOnlineJitReleaseTable);

    PH_ONLINE_JIT_TABLE_METRICS metrics64 = {};
    metrics64.SizeOfStruct = sizeof(metrics64);
    ASSERT_GE(PhOnlineJitGetTableMetrics(t64.get(), &metrics64), 0);

    void *raw_data = nullptr;
    size_t data_bytes = 0;
    uint32_t elem_size = 0;
    size_t elem_count = 0;
    ASSERT_GE(PhOnlineJitGetCudaTableData(t64.get(),
                                          &raw_data,
                                          &data_bytes,
                                          &elem_size,
                                          &elem_count),
              0);
    std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)> data_guard(
        raw_data, &PhOnlineJitFreeCudaTableData);
    ASSERT_NE(raw_data, nullptr);
    EXPECT_EQ(elem_size, 1u);
    EXPECT_EQ(data_bytes, static_cast<size_t>(metrics64.TableDataSizeInBytes));

    const std::string omit_both = fetch_cuda_source(
        t64.get(),
        &Modes.Fragment);
    ASSERT_FALSE(omit_both.empty());
    EXPECT_NE(omit_both.find("using original_key_type = uint64_t;"),
              std::string::npos);
    EXPECT_EQ(omit_both.find("slot_pair_from_key"), std::string::npos);
    EXPECT_EQ(omit_both.find("slot_pair_type"), std::string::npos);
    EXPECT_EQ(omit_both.find("hash_mask"), std::string::npos);
    EXPECT_EQ(omit_both.find("index_mask"), std::string::npos);
    EXPECT_EQ(omit_both.find("downsize_bitmap"), std::string::npos);
    EXPECT_EQ(omit_both.find("__SIZEOF_INT128__"), std::string::npos);

    const size_t cuda_guard_pos =
        omit_both.rfind("#if defined(__CUDACC__) || defined(__CUDACC_RTC__)");
    ASSERT_NE(cuda_guard_pos, std::string::npos);
    const std::string host_prefix = omit_both.substr(0, cuda_guard_pos);
    const size_t ns_pos = host_prefix.find("namespace perfecthash");
    ASSERT_NE(ns_pos, std::string::npos);
    const std::string ns_host_body = host_prefix.substr(ns_pos);
    EXPECT_EQ(ns_host_body.find("__host__"), std::string::npos);
    EXPECT_EQ(ns_host_body.find("threadIdx"), std::string::npos);

    const uint64_t global_seed = parse_u64_const(
        omit_both, "inline constexpr uint64_t global_seed = ", true);
    const uint32_t num_parts = static_cast<uint32_t>(parse_u64_const(
        omit_both, "inline constexpr uint32_t num_parts = ", false));
    const uint32_t buckets_per_part = static_cast<uint32_t>(parse_u64_const(
        omit_both, "inline constexpr uint32_t buckets_per_part = ", false));
    const uint32_t slots_per_part = static_cast<uint32_t>(parse_u64_const(
        omit_both, "inline constexpr uint32_t slots_per_part = ", false));
    const size_t remap_count = static_cast<size_t>(parse_u64_const(
        omit_both, "inline constexpr size_t remap_count = ", false));
    EXPECT_GT(num_parts, 1u);
    EXPECT_GT(remap_count, 0u);

    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR d = {};
    d.SizeOfStruct = sizeof(d);
    ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(t64.get(), &d), S_OK);
    EXPECT_EQ(FlagWord(d.Flags), FlagWord(Modes.Pilot));
    EXPECT_EQ(d.TableDataSizeInBytes, data_bytes);
    EXPECT_EQ(d.DownsizeMode, PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE);
    EXPECT_EQ(d.NumParts, num_parts);
    EXPECT_EQ(d.Info.HashMask, buckets_per_part);
    EXPECT_EQ(d.SlotsPerPart, slots_per_part);
    EXPECT_EQ(d.RemapCount, remap_count);
    EXPECT_EQ((uint64_t(d.Info.Seed2) << 32) | d.Info.Seed1, global_seed);

    std::vector<uint32_t> expected(keys64.size(), 0xFFFFFFFFu);
    ASSERT_GE(PhOnlineJitIndex64Batch(
                  t64.get(), keys64.data(), keys64.size(), expected.data()),
              0);

    const auto *packed = static_cast<const uint8_t *>(raw_data);
    for (size_t i = 0; i < keys64.size(); ++i) {
      const uint32_t got = host_eval_packed_pilot(keys64[i],
                                                  keys64.size(),
                                                  global_seed,
                                                  num_parts,
                                                  buckets_per_part,
                                                  slots_per_part,
                                                  remap_count * 4u,
                                                  packed);
      ASSERT_EQ(got, expected[i]) << "i=" << i;
    }
  }
}

TEST(PerfectHashOnlineJitTests, Downsized64BatchAndPrefetchOddTailsParity) {
  PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_ctx), 0);
  auto ctx =
      std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
          raw_ctx, &PhOnlineJitClose);

  // Construct 1,029 sparse 64-bit keys spanning bit 0 through bit 63 using
  // 24 active bit positions (non-contiguous downsize bitmap <= 32 set bits).
  constexpr uint32_t kActiveBits[24] = {
      0,  2,  5,  8,  11, 14, 17, 20, 23, 26, 29, 32,
      35, 38, 41, 44, 47, 50, 53, 56, 59, 61, 62, 63};
  std::vector<uint64_t> keys(1029);
  for (size_t i = 0; i < keys.size(); ++i) {
    const uint32_t pattern =
        static_cast<uint32_t>(((i + 1u) * 0x9E3779B1u) & 0x00FFFFFFu);
    uint64_t k = 0;
    for (uint32_t b = 0; b < 24u; ++b) {
      if ((pattern >> b) & 1u) {
        k |= (1ULL << kActiveBits[b]);
      }
    }
    keys[i] = k;
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  ASSERT_EQ(keys.size(), 1029u);

  for (auto ds_hash :
       {PhOnlineJitHashMulshrolate2RX, PhOnlineJitHashXorShiftMultiplyRX}) {
    PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
    ASSERT_GE(PhOnlineJitCreateTable64Ex(
                  ctx.get(),
                  ds_hash,
                  keys.data(),
                  keys.size(),
                  &Modes.Sorted,
                  &raw_tbl),
              0);
    auto tbl = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                               decltype(&PhOnlineJitReleaseTable)>(
        raw_tbl, &PhOnlineJitReleaseTable);

    PH_ONLINE_JIT_TABLE_INFO tinfo = {};
    ASSERT_GE(PhOnlineJitGetTableInfo(tbl.get(), &tinfo), 0);
    EXPECT_NE(tinfo.DownsizeBitmap, 0ULL);

    std::vector<uint32_t> ref_indices(keys.size(), UINT32_MAX);
    std::vector<uint8_t> seen(keys.size(), 0);
    for (size_t i = 0; i < keys.size(); ++i) {
      ASSERT_GE(PhOnlineJitIndex64(tbl.get(), keys[i], &ref_indices[i]), 0);
      ASSERT_LT(ref_indices[i], keys.size());
      EXPECT_EQ(seen[ref_indices[i]]++, 0u);
    }

    // Exercise uncompiled batch + prefetched batch across odd tail lengths.
    const size_t batch_sizes[] = {0, 1, 2, 3, 5, 7, 8, 9, 15, 16, 17,
                                  63, 64, 65, 255, 256, 257, keys.size()};
    for (size_t bs : batch_sizes) {
      auto out_batch = MakeGuardedIndexes(bs, 0xDEADBEEFu);
      auto out_pref = MakeGuardedIndexes(bs, 0xDEADBEEFu);
      ASSERT_GE(PhOnlineJitIndex64Batch(tbl.get(), keys.data(), bs,
                                        bs ? out_batch.data() : nullptr),
                0);
      ASSERT_GE(PhOnlineJitIndex64BatchPrefetch(tbl.get(), keys.data(), bs,
                                                bs ? out_pref.data() : nullptr),
                0);
      for (size_t i = 0; i < bs; ++i) {
        EXPECT_EQ(out_batch[i], ref_indices[i]);
        EXPECT_EQ(out_pref[i], ref_indices[i]);
      }
      EXPECT_EQ(out_batch[bs], 0xDEADBEEFu);
      EXPECT_EQ(out_pref[bs], 0xDEADBEEFu);
    }

#if defined(PH_HAS_RAWDOG_JIT)
    {
      PH_ONLINE_JIT_BACKEND eff_backend = PhOnlineJitBackendAuto;
      uint32_t eff_width = 0;
      ASSERT_GE(PhOnlineJitCompileTableEx(ctx.get(),
                                          tbl.get(),
                                          PhOnlineJitBackendRawDogJit,
                                          16,
                                          PhOnlineJitMaxIsaAuto,
                                          nullptr,
                                          &eff_backend,
                                          &eff_width),
                0);
      for (size_t bs : batch_sizes) {
        auto out_jit = MakeGuardedIndexes(bs, 0xCAFEBABEu);
        ASSERT_GE(PhOnlineJitIndex64Batch(tbl.get(), keys.data(), bs,
                                          bs ? out_jit.data() : nullptr),
                  0);
        for (size_t i = 0; i < bs; ++i) {
          EXPECT_EQ(out_jit[i], ref_indices[i]);
        }
        EXPECT_EQ(out_jit[bs], 0xCAFEBABEu);
      }
    }
#endif

    // Also exercise the fixed-width vector chunk + scalar tail loop in
    // PhOnlineJitIndex64BatchChmNoPrefetch via the LLVM JIT backend (which
    // compiles Index32x4/8/16 without setting Index32BatchCompiled).
    {
      PH_ONLINE_JIT_BACKEND llvm_backend = PhOnlineJitBackendAuto;
      uint32_t llvm_width = 0;
      const int32_t llvm_hr = PhOnlineJitCompileTableEx(
          ctx.get(),
          tbl.get(),
          PhOnlineJitBackendLlvmJit,
          8,
          PhOnlineJitMaxIsaAuto,
          nullptr,
          &llvm_backend,
          &llvm_width);
#if defined(PH_HAS_LLVM)
      ASSERT_GE(llvm_hr, 0);
#else
      if (llvm_hr != PH_E_LLVM_BACKEND_NOT_FOUND) {
        ASSERT_GE(llvm_hr, 0);
      }
#endif
      if (llvm_hr >= 0) {
        EXPECT_EQ(llvm_backend, PhOnlineJitBackendLlvmJit);
        EXPECT_GT(llvm_width, 1u);
        for (size_t bs : batch_sizes) {
          auto out_llvm = MakeGuardedIndexes(bs, 0xFEEDFACEu);
          ASSERT_GE(PhOnlineJitIndex64Batch(tbl.get(), keys.data(), bs,
                                            bs ? out_llvm.data() : nullptr),
                    0);
          for (size_t i = 0; i < bs; ++i) {
            EXPECT_EQ(out_llvm[i], ref_indices[i]);
          }
          EXPECT_EQ(out_llvm[bs], 0xFEEDFACEu);
        }
      }
    }
  }
}

TEST(PerfectHashOnlineJitTests, RawdogCreateFlags) {
  PH_ONLINE_RAWDOG_CONTEXT *Raw = nullptr;
  ASSERT_EQ(PhOnlineRawdogOpen(&Raw), S_OK);
  std::unique_ptr<PH_ONLINE_RAWDOG_CONTEXT, decltype(&PhOnlineRawdogClose)>
      Context(Raw, &PhOnlineRawdogClose);
  const std::array<uint32_t, 8> Keys = {19, 17, 13, 11, 7, 5, 3, 1};
  PH_ONLINE_RAWDOG_CREATE_FLAGS Flags = {};

  auto Create = [&](PCPH_ONLINE_RAWDOG_CREATE_FLAGS Options,
                    PH_ONLINE_RAWDOG_TABLE **Table) {
    return PhOnlineRawdogCreateTable32Ex(
        Context.get(), PhOnlineRawdogHashMultiplyShiftR, Keys.data(),
        Keys.size(), Options, Table);
  };
  auto CheckOrder = [&](PCPH_ONLINE_RAWDOG_CREATE_FLAGS Options,
                        uint32_t Expected) {
    PH_ONLINE_RAWDOG_TABLE *Table = nullptr;
    uint32_t Index = UINT32_MAX;
    ASSERT_EQ(Create(Options, &Table), S_OK);
    EXPECT_EQ(PhOnlineRawdogIndex32(Table, Keys.front(), &Index), S_OK);
    EXPECT_EQ(Index, Expected);

    auto Rejected = Table;
    EXPECT_EQ(PhOnlineRawdogCreateTable32Ex(
                  Context.get(), PhOnlineRawdogHashMultiplyShiftR,
                  Keys.data(), 0, Options, &Rejected),
              E_INVALIDARG);
    EXPECT_EQ(Rejected, nullptr);
    PhOnlineRawdogReleaseTable(Table);
  };
  auto Reject = [&]() {
    PH_ONLINE_RAWDOG_TABLE *Table = nullptr;
    EXPECT_FALSE(IsValidPhOnlineRawdogCreateFlags(&Flags));
    EXPECT_EQ(Create(&Flags, &Table), E_INVALIDARG);
    EXPECT_EQ(Table, nullptr);
    PhOnlineRawdogReleaseTable(Table);
  };

  EXPECT_FALSE(IsValidPhOnlineRawdogCreateFlags(nullptr));
  EXPECT_TRUE(IsValidPhOnlineRawdogCreateFlags(&Flags));
  CheckOrder(nullptr, 7u);
  CheckOrder(&Flags, 7u);
  Flags.PreserveKeyOrder = 1;
  CheckOrder(&Flags, 0u);

  Flags.SortKeys = 1;
  Reject();
  Flags.KeysAreSorted = 1;
  Reject();
  Flags.SortKeys = 0;
  Reject();
  Flags.PreserveKeyOrder = 0;
  Flags.SortKeys = 1;
  Reject();

  Flags = {};
  Flags.Unused = 1;
  Reject();
  Flags.AsULong = 0x80000000u;
  Reject();
}

TEST(PerfectHashOnlineJitTests, FlagLayoutAndValidation) {
  static_assert(PH_ONLINE_JIT_HASH_ABI_VERSION == 4u);
  static_assert(offsetof(PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR, Flags) == 4);
  static_assert(offsetof(PH_ONLINE_JIT_CUDA_PTX_OPTIONS, Flags) == 4);
  static_assert(offsetof(PH_ONLINE_JIT_CUDA_BUILD_OPTIONS, Flags) == 4);
  static_assert(offsetof(PH_ONLINE_JIT_CPU_AFFINITY_INFO, Flags) == 4);
  static_assert(offsetof(PH_ONLINE_JIT_TABLE_METRICS, Flags) == 20);

  // Check the representation read by PTX and the language bindings.
  auto CheckBit = [](auto &Flags, unsigned Bit) {
    static_assert(alignof(decltype(Flags)) == alignof(uint32_t));
    EXPECT_EQ(FlagWord(Flags), uint32_t{1} << Bit);
    Flags = {};
  };
  auto CheckPadding = [](auto &Flags, auto Validate) {
    EXPECT_FALSE(Validate(nullptr));
    EXPECT_TRUE(Validate(&Flags));
    Flags.Unused = 1;
    EXPECT_FALSE(Validate(&Flags));
    Flags.AsULong = 0x80000000u;
    EXPECT_FALSE(Validate(&Flags));
  };

  PH_ONLINE_JIT_CREATE_FLAGS Create{};
  Create.SortKeys = 1;
  CheckBit(Create, 0);
  Create.PreserveKeyOrder = 1;
  CheckBit(Create, 1);
  Create.KeysAreSorted = 1;
  CheckBit(Create, 2);
  Create.NoAssigned16 = 1;
  CheckBit(Create, 3);
  Create.Bipartite = 1;
  CheckBit(Create, 4);
  Create.FastRange = 1;
  CheckBit(Create, 5);
  Create.CompactPilot = 1;
  CheckBit(Create, 6);
  Create.DisableOddSeeds = 1;
  CheckBit(Create, 7);
  Create.CudaSolve = 1;
  CheckBit(Create, 8);
  Create.Reserved = 1;
  EXPECT_FALSE(IsValidPhOnlineJitCreateFlags(&Create));
  CheckBit(Create, 9);
  Create.CacheSkew = 1;
  CheckBit(Create, 10);
  Create.DisableCacheSkew = 1;
  CheckBit(Create, 11);
  Create.LargePages = 1;
  CheckBit(Create, 12);
  Create.DisableLargePages = 1;
  CheckBit(Create, 13);
  Create.PilotTryLow64 = 1;
  CheckBit(Create, 14);
  Create.PilotTryFold = 1;
  CheckBit(Create, 15);
  Create.PilotAes = 1;
  CheckBit(Create, 16);
  CheckPadding(Create, IsValidPhOnlineJitCreateFlags);

  PH_ONLINE_JIT_COMPILE_FLAGS Compile{};
  Compile.StrictVectorWidth = 1;
  CheckBit(Compile, 0);
  Compile.PrefetchBatch = 1;
  CheckBit(Compile, 1);
  Compile.DeepPrefetchBatch = 1;
  CheckBit(Compile, 2);
  CheckPadding(Compile, IsValidPhOnlineJitCompileFlags);

  PH_ONLINE_JIT_CUDA_SOURCE_FLAGS CudaSource{};
  CudaSource.OmitKernels = 1;
  CheckBit(CudaSource, 0);
  CudaSource.OmitTableData = 1;
  CheckBit(CudaSource, 1);
  CheckPadding(CudaSource, IsValidPhOnlineJitCudaSourceFlags);

  PH_ONLINE_JIT_BEST_GRAPH_FLAGS BestGraph{};
  BestGraph.FixedAttempts = 1;
  CheckBit(BestGraph, 0);
  BestGraph.TuneBestGraph = 1;
  CheckBit(BestGraph, 1);
  BestGraph.TuneWithScore = 1;
  CheckBit(BestGraph, 2);
  BestGraph.Shortlist5 = 1;
  CheckBit(BestGraph, 3);
  CheckPadding(BestGraph, IsValidPhOnlineJitBestGraphFlags);

  PH_ONLINE_JIT_CUDA_PTX_FLAGS CudaPtx{};
  CudaPtx.OmitKernels = 1;
  CheckBit(CudaPtx, 0);
  CudaPtx.BakeDevicePointers = 1;
  CheckBit(CudaPtx, 1);
  CudaPtx.StreamIo = 1;
  CheckBit(CudaPtx, 2);
  CudaPtx.CheckMembership = 1;
  CheckBit(CudaPtx, 3);
  CudaPtx.Parameterized = 1;
  CheckBit(CudaPtx, 4);
  CudaPtx.DirectOnly = 1;
  CheckBit(CudaPtx, 5);
  CheckPadding(CudaPtx, IsValidPhOnlineJitCudaPtxFlags);

  PH_ONLINE_JIT_CUDA_BUILD_FLAGS CudaBuild{};
  CudaBuild.OrderedKeys = 1;
  CheckBit(CudaBuild, 0);
  CudaBuild.SlotToRowId = 1;
  CheckBit(CudaBuild, 1);
  CheckPadding(CudaBuild, IsValidPhOnlineJitCudaBuildFlags);

  PH_ONLINE_JIT_CPU_AFFINITY_FLAGS CpuAffinity{};
  CpuAffinity.HasRecommendation = 1;
  CheckBit(CpuAffinity, 0);
  CpuAffinity.AsymmetricL3 = 1;
  CheckBit(CpuAffinity, 1);
  CpuAffinity.PreferLargeL3 = 1;
  CheckBit(CpuAffinity, 2);
  CheckPadding(CpuAffinity, IsValidPhOnlineJitCpuAffinityFlags);
}

TEST(PerfectHashOnlineJitTests, RejectReservedInputBits) {
  PH_ONLINE_JIT_CONTEXT *Context = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&Context), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      Owner(Context, PhOnlineJitClose);
  const uint32_t Keys[] = {1, 3, 5, 7};
  const uint64_t Wide[] = {1, 3, 5, 7};
  const PH_KEY128 Pairs[] = {{1, 0}, {3, 0}, {5, 0}, {7, 0}};
  constexpr auto Hash = PhOnlineJitHashMultiplyShiftRX;
  constexpr auto Coverage = PhOnlineJitBestCoverageLowestEndpointUsedCacheLines;
  PH_ONLINE_JIT_BEST_GRAPH_FLAGS Search{};
  Search.Unused = 1;
  EXPECT_EQ(PhOnlineJitSetBestGraphOptions32(Context, Coverage, 4, &Search,
                                            nullptr, 0), E_INVALIDARG);
  EXPECT_EQ(PhOnlineJitSetBestGraphOptions64(Context, Coverage, 4, &Search,
                                            nullptr, 0), E_INVALIDARG);

  ASSERT_EQ(PhOnlineJitSetMaxConcurrency(Context, 1), S_OK);
  PH_ONLINE_JIT_TABLE *Table = nullptr;
  for (bool Reserved : {true, false}) {
    auto Create = Modes.SortedFast;
    Create.Reserved = Reserved;
    Create.Unused = !Reserved;
    EXPECT_EQ(PhOnlineJitCreateTable32Ex(Context, Hash, Keys, 4, &Create,
                                         &Table), E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitCreateTable64Ex(Context, Hash, Wide, 4, &Create,
                                         &Table), E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitCreateTable128Ex(Context, Hash, Pairs, 4, &Create,
                                          &Table), E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitCreateTable32WithOutputs32(
                  Context, Hash, Keys, 4, &Create, Keys, &Table), E_INVALIDARG);
    EXPECT_EQ(PhOnlineJitCreateTable64WithOutputs32(
                  Context, Hash, Wide, 4, &Create, Keys, &Table), E_INVALIDARG);
    EXPECT_EQ(Table, nullptr);
  }

  ASSERT_EQ(PhOnlineJitCreateTable32Ex(Context, Hash, Keys, 4, nullptr, &Table),
            S_OK);
  OnlineTable Handle(Table, PhOnlineJitReleaseTable);
  PH_ONLINE_JIT_COMPILE_FLAGS Compile{};
  Compile.Unused = 1;
  EXPECT_EQ(PhOnlineJitCompileTableEx(Context, Table, PhOnlineJitBackendAuto,
                                      0, PhOnlineJitMaxIsaAuto, &Compile,
                                      nullptr, nullptr), E_INVALIDARG);
  PH_ONLINE_JIT_CUDA_SOURCE_FLAGS Source{};
  Source.Unused = 1;
  char *Text = nullptr;
  EXPECT_EQ(PhOnlineJitGetCudaSourceEx(Table, &Source, &Text, nullptr),
            E_INVALIDARG);
  EXPECT_EQ(Text, nullptr);
}

TEST(PerfectHashOnlineJitTests, HashAbiVersionAndMetricsHashIdConsistency) {
  EXPECT_EQ(PhOnlineJitGetHashAbiVersion(), PH_ONLINE_JIT_HASH_ABI_VERSION);
  EXPECT_EQ(PH_ONLINE_RAWDOG_HASH_ABI_VERSION, 3u);
  EXPECT_EQ(PhOnlineRawdogGetHashAbiVersion(),
            PH_ONLINE_RAWDOG_HASH_ABI_VERSION);

  PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_ctx), 0);
  auto ctx =
      std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
          raw_ctx, &PhOnlineJitClose);

  const uint32_t keys[16] = {1u,  3u,  5u,  7u,  11u, 13u, 17u, 19u,
                             23u, 29u, 31u, 37u, 41u, 43u, 47u, 53u};

  for (auto hash_fn : {PhOnlineJitHashMultiplyShiftR,
                       PhOnlineJitHashMultiplyShiftRX,
                       PhOnlineJitHashMulshrolate2RX,
                       PhOnlineJitHashMulshrolate4RX,
                       PhOnlineJitHashXorShiftMultiplyRX,
                       PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
    for (auto flags : {Modes.Plain, Modes.Pilot}) {
      flags.KeysAreSorted = 1;
      PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
      ASSERT_GE(PhOnlineJitCreateTable32Ex(
                    ctx.get(),
                    hash_fn,
                    keys,
                    16u,
                    &flags,
                    &raw_tbl),
                0);
      auto tbl = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                 decltype(&PhOnlineJitReleaseTable)>(
          raw_tbl, &PhOnlineJitReleaseTable);

      PH_ONLINE_JIT_TABLE_INFO info = {};
      ASSERT_GE(PhOnlineJitGetTableInfo(tbl.get(), &info), 0);
      EXPECT_EQ(info.HashFunctionId, static_cast<uint32_t>(hash_fn));

      PH_ONLINE_JIT_TABLE_METRICS metrics = {};
      metrics.SizeOfStruct = sizeof(metrics);
      ASSERT_GE(PhOnlineJitGetTableMetrics(tbl.get(), &metrics), 0);
      EXPECT_EQ(metrics.HashFunctionId, static_cast<uint32_t>(hash_fn));
    }
  }
}

TEST(PerfectHashOnlineJitTests, DefaultOddSeedsAndDisableOddSeedsToggle) {
  PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
  ASSERT_GE(PhOnlineJitOpen(&raw_ctx), 0);
  auto ctx =
      std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
          raw_ctx, &PhOnlineJitClose);
  ASSERT_GE(PhOnlineJitSetMaxConcurrency(ctx.get(), 1u), 0);

  std::vector<uint32_t> keys;
  keys.reserve(128);
  for (uint32_t i = 1; i <= 128; ++i) {
    keys.push_back((i * 2654435761u) ^ 0xA5A55A5Au);
  }

  // Across Classic, Bipartite, and FastRange modes, default solves must emit
  // normalized multiplicative seeds and mode-appropriate shift/rotate bytes.
  bool observed_singly_even_seed2 = false;
  for (uint64_t rng_seed : {0x1111222233334444ULL,
                            0x5555666677778888ULL,
                            0x9999AAAABBBBCCCCULL,
                            0x2019090319811025ULL,
                            1ULL}) {
    for (auto mode_flag : {Modes.Plain, Modes.Split, Modes.Fast}) {
      for (auto hash_fn : {PhOnlineJitHashMultiplyShiftR,
                           PhOnlineJitHashMultiplyShiftRX,
                           PhOnlineJitHashMulshrolate2RX,
                           PhOnlineJitHashMulshrolate4RX,
                           PhOnlineJitHashXorShiftMultiplyRX,
                           PhOnlineJitHashMultiplyXorShiftMultiplyRX}) {
        ASSERT_GE(PhOnlineJitSetDeterministicRngSeed(ctx.get(), rng_seed, 1u),
                  0);
        PH_ONLINE_JIT_TABLE *raw_tbl = nullptr;
        auto flags = mode_flag;
        flags.SortKeys = 1;
        ASSERT_GE(PhOnlineJitCreateTable32Ex(
                      ctx.get(),
                      hash_fn,
                      keys.data(),
                      keys.size(),
                      &flags,
                      &raw_tbl),
                  0);
        auto tbl = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                   decltype(&PhOnlineJitReleaseTable)>(
            raw_tbl, &PhOnlineJitReleaseTable);
        PH_ONLINE_JIT_TABLE_INFO info = {};
        ASSERT_GE(PhOnlineJitGetTableInfo(tbl.get(), &info), 0);
        PH_ONLINE_JIT_TABLE_METRICS loop_metrics = {};
        loop_metrics.SizeOfStruct = sizeof(loop_metrics);
        ASSERT_GE(PhOnlineJitGetTableMetrics(tbl.get(), &loop_metrics), 0);
        EXPECT_LE(loop_metrics.NumberOfAttempts, 64u);
        EXPECT_EQ(info.Seed1 & 1u, 1u);
        const bool same_leg_count =
            (hash_fn == PhOnlineJitHashMultiplyShiftRX) ||
            (hash_fn == PhOnlineJitHashMultiplyShiftR &&
             (info.Seed3 & 31u) == ((info.Seed3 >> 8u) & 31u)) ||
            (hash_fn == PhOnlineJitHashMulshrolate2RX &&
             ((info.Seed3 >> 8u) & 31u) == ((info.Seed3 >> 16u) & 31u));
        if (!FlagWord(mode_flag) && same_leg_count &&
            (loop_metrics.NumberOfAttempts & 1u) == 0u) {
          // Classic single-multiply equal-count solves alternate Seed2 to
          // singly-even (2 * odd) specifically on even attempts.
          EXPECT_EQ(info.Seed2 & 3u, 2u);
          observed_singly_even_seed2 = true;
        } else {
          EXPECT_EQ(info.Seed2 & 1u, 1u);
        }

        if (hash_fn == PhOnlineJitHashMultiplyShiftR) {
          if (mode_flag.FastRange) {
            EXPECT_NE(info.Seed3 & 31u, 0u);
            EXPECT_NE((info.Seed3 >> 8u) & 31u, 0u);
          } else {
            uint64_t half_or_full =
                mode_flag.Bipartite
                    ? (info.NumberOfTableElements >> 1u)
                    : info.NumberOfTableElements;
            uint32_t log2v = 0u;
            while ((1ULL << log2v) < half_or_full) {
              ++log2v;
            }
            const uint32_t hash_shift = 32u - log2v;
            EXPECT_LE(info.Seed3 & 31u, hash_shift);
            EXPECT_LE((info.Seed3 >> 8u) & 31u, hash_shift);
          }
        } else if (hash_fn != PhOnlineJitHashMultiplyShiftRX) {
          EXPECT_NE((info.Seed3 >> 8u) & 31u, 0u);
          EXPECT_NE((info.Seed3 >> 16u) & 31u, 0u);
          if (hash_fn == PhOnlineJitHashMulshrolate4RX ||
              hash_fn == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
            EXPECT_EQ(info.Seed4 & 1u, 1u);
            EXPECT_EQ(info.Seed5 & 1u, 1u);
          }
        }

        // Verify CUDA source emitter emits exact masked xorshift-multiply legs
        // across Classic, Bipartite, and FastRange modes.
        if (hash_fn == PhOnlineJitHashXorShiftMultiplyRX ||
            hash_fn == PhOnlineJitHashMultiplyXorShiftMultiplyRX) {
          char *cuda_src = nullptr;
          size_t cuda_len = 0;
          ASSERT_GE(PhOnlineJitGetCudaSourceEx(
                        tbl.get(),
                        &Modes.External,
                        &cuda_src,
                        &cuda_len),
                    0);
          ASSERT_NE(cuda_src, nullptr);
          std::string src(cuda_src, cuda_len);
          PhOnlineJitFreeCudaSource(cuda_src);
          if (hash_fn == PhOnlineJitHashXorShiftMultiplyRX) {
            EXPECT_NE(src.find(">> (seed3_byte2 & 31u))) * seed1"),
                      std::string::npos);
            EXPECT_NE(src.find(">> (seed3_byte3 & 31u))) * seed2"),
                      std::string::npos);
          } else {
            EXPECT_NE(src.find(">> (seed3_byte2 & 31u))) * seed4"),
                      std::string::npos);
            EXPECT_NE(src.find(">> (seed3_byte3 & 31u))) * seed5"),
                      std::string::npos);
          }
        }
      }
    }
  }
  EXPECT_TRUE(observed_singly_even_seed2);

  // Classic MultiplyShiftRX with key 0x80000000 (both default and partial
  // PhOnlineJitSetCreateSeeds pinning Seed2 = 1) and Classic Mulshrolate2RX on
  // eight high-nibble multiples of 2^28 must solve within bounded attempts
  // at this width. Enforce a strict 5-second process timeout that cannot
  // block in std::future destruction if a worker ever stalls.
  {
    const uint32_t msb_keys[8] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 0x80000000u};
    const uint32_t high_nibble_keys[8] = {
        0x10000000u, 0x20000000u, 0x30000000u, 0x40000000u,
        0x80000000u, 0x90000000u, 0xB0000000u, 0xC0000000u};

    std::promise<std::string> solve_promise;
    auto solve_future = solve_promise.get_future();
    std::thread worker([&]() {
      auto run_checks = [&]() -> std::string {
        PH_ONLINE_JIT_CONTEXT *sub_raw = nullptr;
        int32_t hr = PhOnlineJitOpen(&sub_raw);
        if (hr < 0) {
          return "PhOnlineJitOpen failed";
        }
        auto sub_ctx =
            std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>(
                sub_raw, &PhOnlineJitClose);
        PhOnlineJitSetMaxConcurrency(sub_ctx.get(), 1u);
        PhOnlineJitSetDeterministicRngSeed(sub_ctx.get(), 0x20261212ULL, 1u);

        PH_ONLINE_JIT_TABLE *raw_msb = nullptr;
        hr = PhOnlineJitCreateTable32Ex(
            sub_ctx.get(),
            PhOnlineJitHashMultiplyShiftRX,
            msb_keys,
            8u,
            &Modes.Sorted,
            &raw_msb);
        if (hr < 0) {
          return "Default 0x80000000 MultiplyShiftRX solve failed";
        }
        auto msb_tbl = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                       decltype(&PhOnlineJitReleaseTable)>(
            raw_msb, &PhOnlineJitReleaseTable);
        PH_ONLINE_JIT_TABLE_INFO msb_info = {};
        if (PhOnlineJitGetTableInfo(msb_tbl.get(), &msb_info) < 0 ||
            (msb_info.Seed1 & 1u) != 1u || (msb_info.Seed2 & 3u) != 2u) {
          return "Unexpected seed parity on default 0x80000000 solve";
        }
        PH_ONLINE_JIT_TABLE_METRICS msb_metrics = {};
        msb_metrics.SizeOfStruct = sizeof(msb_metrics);
        if (PhOnlineJitGetTableMetrics(msb_tbl.get(), &msb_metrics) < 0 ||
            msb_metrics.NumberOfAttempts > 64u) {
          return "Unexpected attempts on default 0x80000000 solve";
        }
        std::vector<uint32_t> msb_out(8, UINT32_MAX);
        if (PhOnlineJitIndex32Batch(
                msb_tbl.get(), msb_keys, 8u, msb_out.data()) < 0 ||
            std::unordered_set<uint32_t>(msb_out.begin(), msb_out.end())
                    .size() != 8u) {
          return "Bijection check failed on default 0x80000000 solve";
        }

        const uint32_t partial_seeds[3] = {0u, 1u, 0u};
        if (PhOnlineJitSetCreateSeeds(
                sub_ctx.get(), partial_seeds, 3u) < 0) {
          return "PhOnlineJitSetCreateSeeds failed";
        }
        PH_ONLINE_JIT_TABLE *raw_pinned = nullptr;
        hr = PhOnlineJitCreateTable32Ex(
            sub_ctx.get(),
            PhOnlineJitHashMultiplyShiftRX,
            msb_keys,
            8u,
            &Modes.Sorted,
            &raw_pinned);
        if (hr < 0) {
          return "Pinned {0, 1, 0} 0x80000000 MultiplyShiftRX solve failed";
        }
        auto pinned_tbl = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                          decltype(&PhOnlineJitReleaseTable)>(
            raw_pinned, &PhOnlineJitReleaseTable);
        PH_ONLINE_JIT_TABLE_INFO pinned_info = {};
        if (PhOnlineJitGetTableInfo(pinned_tbl.get(), &pinned_info) < 0 ||
            (pinned_info.Seed1 & 3u) != 2u || pinned_info.Seed2 != 1u) {
          return "Unexpected seed parity on pinned {0, 1, 0} 0x80000000 solve";
        }
        PH_ONLINE_JIT_TABLE_METRICS pinned_metrics = {};
        pinned_metrics.SizeOfStruct = sizeof(pinned_metrics);
        if (PhOnlineJitGetTableMetrics(pinned_tbl.get(), &pinned_metrics) < 0 ||
            pinned_metrics.NumberOfAttempts > 64u) {
          return "Unexpected attempts on pinned 0x80000000 solve";
        }
        std::vector<uint32_t> pinned_out(8, UINT32_MAX);
        if (PhOnlineJitIndex32Batch(
                pinned_tbl.get(), msb_keys, 8u, pinned_out.data()) < 0 ||
            std::unordered_set<uint32_t>(pinned_out.begin(), pinned_out.end())
                    .size() != 8u) {
          return "Bijection check failed on pinned 0x80000000 solve";
        }

        if (PhOnlineJitSetCreateSeeds(sub_ctx.get(), nullptr, 0u) < 0) {
          return "PhOnlineJitSetCreateSeeds clear failed";
        }
        if (PhOnlineJitSetDeterministicRngSeed(
                sub_ctx.get(), 0x2019090319811025ULL, 1u) < 0) {
          return "PhOnlineJitSetDeterministicRngSeed high-nibble failed";
        }
        PH_ONLINE_JIT_TABLE *raw_hn = nullptr;
        hr = PhOnlineJitCreateTable32Ex(
            sub_ctx.get(),
            PhOnlineJitHashMulshrolate2RX,
            high_nibble_keys,
            8u,
            &Modes.Sorted,
            &raw_hn);
        if (hr < 0) {
          return "High-nibble Classic Mulshrolate2RX solve failed";
        }
        auto hn_tbl = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                      decltype(&PhOnlineJitReleaseTable)>(
            raw_hn, &PhOnlineJitReleaseTable);
        PH_ONLINE_JIT_TABLE_INFO hn_info = {};
        if (PhOnlineJitGetTableInfo(hn_tbl.get(), &hn_info) < 0 ||
            (((hn_info.Seed3 >> 8u) & 31u) != 0u &&
             ((hn_info.Seed3 >> 16u) & 31u) != 0u)) {
          return "Expected zero rotation count on high-nibble V=16 fallback";
        }
        PH_ONLINE_JIT_TABLE_METRICS hn_metrics = {};
        hn_metrics.SizeOfStruct = sizeof(hn_metrics);
        if (PhOnlineJitGetTableMetrics(hn_tbl.get(), &hn_metrics) < 0 ||
            hn_metrics.NumberOfAttempts <= 64u ||
            hn_metrics.NumberOfAttempts > 2048u ||
            (hn_metrics.NumberOfAttempts & 3u) != 0u) {
          return "Unexpected attempts on high-nibble fallback solve";
        }
        std::vector<uint32_t> hn_out(8, UINT32_MAX);
        if (PhOnlineJitIndex32Batch(
                hn_tbl.get(), high_nibble_keys, 8u, hn_out.data()) < 0 ||
            std::unordered_set<uint32_t>(hn_out.begin(), hn_out.end()).size() !=
                8u) {
          return "Bijection check failed on high-nibble fallback solve";
        }
        if (PhOnlineJitCompileTable(sub_ctx.get(),
                                    hn_tbl.get(),
                                    PhOnlineJitBackendRawDogJit,
                                    4u,
                                    PhOnlineJitMaxIsaAuto) >= 0) {
          std::vector<uint32_t> hn_jit_out(8, UINT32_MAX);
          if (PhOnlineJitIndex32Batch(
                  hn_tbl.get(), high_nibble_keys, 8u, hn_jit_out.data()) < 0 ||
              hn_jit_out != hn_out) {
            return "RawDog JIT batch mismatch on zero-rotate fallback solve";
          }
        }
        return {};
      };
      solve_promise.set_value(run_checks());
    });

    if (solve_future.wait_for(std::chrono::seconds(5)) !=
        std::future_status::ready) {
      worker.detach();
      ADD_FAILURE() << "Timed out waiting 5s for bounded Classic online solves";
      std::fflush(nullptr);
      std::_Exit(1);
    }
    worker.join();
    const std::string solve_err = solve_future.get();
    ASSERT_TRUE(solve_err.empty()) << solve_err;
  }

  // Compact PilotMphf must reject DisableOddSeeds
  // on both 32-bit and 64-bit create entry points.
  {
    PH_ONLINE_JIT_TABLE *rejected = nullptr;
    auto invalid = Modes.Pilot;
    invalid.SortKeys = 1;
    invalid.DisableOddSeeds = 1;
    EXPECT_EQ(
        PhOnlineJitCreateTable32Ex(ctx.get(),
                                   PhOnlineJitHashMulshrolate2RX,
                                   keys.data(),
                                   keys.size(),
                                   &invalid,
                                   &rejected),
        E_INVALIDARG);
    EXPECT_EQ(rejected, nullptr);

    const uint64_t keys64[4] = {1ULL, 3ULL, 5ULL, 7ULL};
    invalid.SortKeys = 0;
    invalid.KeysAreSorted = 1;
    EXPECT_EQ(
        PhOnlineJitCreateTable64Ex(ctx.get(),
                                   PhOnlineJitHashMulshrolate2RX,
                                   keys64,
                                   4u,
                                   &invalid,
                                   &rejected),
        E_INVALIDARG);
    EXPECT_EQ(rejected, nullptr);
  }

  // Verify DisableOddSeeds independently disables
  // BOTH odd-multiplier normalization and zero-rotate normalization across
  // deterministic RNG seeds on Mulshrolate4RX.
  bool observed_even_multiplier = false;
  bool observed_zero_rotate = false;
  for (uint64_t i = 1; i <= 16; ++i) {
    ASSERT_GE(PhOnlineJitSetDeterministicRngSeed(
                  ctx.get(), 0x2019090319811024ULL + i, 1u),
              0);
    PH_ONLINE_JIT_TABLE *raw_unfiltered = nullptr;
    auto sort = Modes.Sort;
    sort.DisableOddSeeds = 1;
    ASSERT_GE(PhOnlineJitCreateTable32Ex(
                  ctx.get(),
                  PhOnlineJitHashMulshrolate4RX,
                  keys.data(),
                  keys.size(),
                  &sort,
                  &raw_unfiltered),
              0);
    auto unfiltered = std::unique_ptr<PH_ONLINE_JIT_TABLE,
                                      decltype(&PhOnlineJitReleaseTable)>(
        raw_unfiltered, &PhOnlineJitReleaseTable);
    PH_ONLINE_JIT_TABLE_INFO raw_info = {};
    ASSERT_GE(PhOnlineJitGetTableInfo(unfiltered.get(), &raw_info), 0);
    if ((raw_info.Seed1 & 1u) == 0u || (raw_info.Seed2 & 1u) == 0u ||
        (raw_info.Seed4 & 1u) == 0u || (raw_info.Seed5 & 1u) == 0u) {
      observed_even_multiplier = true;
    }
    if (((raw_info.Seed3 >> 8u) & 31u) == 0u ||
        ((raw_info.Seed3 >> 16u) & 31u) == 0u) {
      observed_zero_rotate = true;
    }
    if (i == 1) {
      std::vector<uint32_t> batch_out(keys.size(), UINT32_MAX);
      ASSERT_GE(PhOnlineJitIndex32Batch(
                    unfiltered.get(), keys.data(), keys.size(), batch_out.data()),
                0);
      std::unordered_set<uint32_t> seen(batch_out.begin(), batch_out.end());
      EXPECT_EQ(seen.size(), keys.size());
    }
  }
  EXPECT_TRUE(observed_even_multiplier);
  EXPECT_TRUE(observed_zero_rotate);

  PH_ONLINE_RAWDOG_CONTEXT *raw_rd = nullptr;
  ASSERT_GE(PhOnlineRawdogOpen(&raw_rd), 0);
  auto rd_ctx =
      std::unique_ptr<PH_ONLINE_RAWDOG_CONTEXT, decltype(&PhOnlineRawdogClose)>(
          raw_rd, &PhOnlineRawdogClose);
  PH_ONLINE_RAWDOG_CREATE_FLAGS rd_flags = {};
  rd_flags.SortKeys = 1;
  rd_flags.DisableOddSeeds = 1;
  for (auto rd_hash : {PhOnlineRawdogHashMulshrolate2RX,
                       PhOnlineRawdogHashXorShiftMultiplyRX}) {
    PH_ONLINE_RAWDOG_TABLE *raw_rd_tbl = nullptr;
    ASSERT_GE(PhOnlineRawdogCreateTable32Ex(
                  rd_ctx.get(),
                  rd_hash,
                  keys.data(),
                  keys.size(),
                  &rd_flags,
                  &raw_rd_tbl),
              0);
    auto rd_tbl = std::unique_ptr<PH_ONLINE_RAWDOG_TABLE,
                                  decltype(&PhOnlineRawdogReleaseTable)>(
        raw_rd_tbl, &PhOnlineRawdogReleaseTable);
#if defined(PH_HAS_RAWDOG_JIT)
    ASSERT_GE(PhOnlineRawdogCompileTable(
                  rd_ctx.get(), rd_tbl.get(), 1u, PhOnlineRawdogJitMaxIsaAuto),
              0);
#endif
    std::vector<uint32_t> rd_out(keys.size(), UINT32_MAX);
    ASSERT_GE(PhOnlineRawdogIndex32Batch(
                  rd_tbl.get(), keys.data(), keys.size(), rd_out.data()),
              0);
    EXPECT_EQ(std::unordered_set<uint32_t>(rd_out.begin(), rd_out.end()).size(),
              keys.size());
  }
}

TEST(PerfectHashOnlineJitTests, WideProjectionExhaustion) {
  PH_ONLINE_JIT_CONTEXT *raw = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      ctx(raw, &PhOnlineJitClose);

  // The low window drops bit 32. Each extra pair collides under one
  // of the four 32-bit folds in the driver's check_exhaustion.py fixture.
  std::vector<PH_KEY128> keys{{0, 0}};
  for (unsigned bit = 0; bit <= 32; ++bit) {
    keys.push_back({uint64_t{1} << bit, 0});
  }
  for (uint64_t low : {4785, 14917, 1014, 66595, 48428, 72654, 44764, 82673}) {
    keys.push_back({low, 0});
  }

  constexpr auto exhausted = PH_ONLINE_JIT_E_PROJECTION_EXHAUSTED;
  EXPECT_EQ(exhausted, PH_E_PROJECTION_EXHAUSTED);
  EXPECT_NE(exhausted, PH_E_ONLINE_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION);
  PH_DOWNSIZE_PLAN128 plan{};
  EXPECT_EQ(PhDownsizeKeys128(raw, keys.data(), keys.size(), 32, &plan, nullptr),
            exhausted);
  PH_ONLINE_JIT_TABLE *table = nullptr;
  EXPECT_EQ(PhOnlineJitCreateTable128(raw, PhOnlineJitHashMultiplyShiftRX,
                                      keys.data(), keys.size(), &table),
            exhausted);
  EXPECT_EQ(table, nullptr);
  EXPECT_EQ(PhDownsizeKeys128(raw, keys.data(), keys.size(), 64, &plan, nullptr),
            S_OK);
}

#if defined(PH_HAS_RAWDOG_JIT)
TEST(PerfectHashOnlineJitTests, RawDogSequentialCompileRotationParity) {
  PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
  ASSERT_EQ(PhOnlineJitOpen(&raw_ctx), S_OK);
  std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
      ctx(raw_ctx, &PhOnlineJitClose);

  const PH_ONLINE_JIT_HASH_FUNCTION kHashes[] = {
      PhOnlineJitHashMultiplyShiftR,
      PhOnlineJitHashMultiplyShiftRX,
      PhOnlineJitHashMulshrolate2RX,
      PhOnlineJitHashMulshrolate4RX,
      PhOnlineJitHashXorShiftMultiplyRX,
      PhOnlineJitHashMultiplyXorShiftMultiplyRX,
  };
  const uint32_t kWidths[] = {1u, 4u, 8u, 16u};

  std::vector<uint32_t> keys(37);
  for (size_t i = 0; i < keys.size(); ++i) {
    keys[i] = static_cast<uint32_t>((i + 1) * 2654435761u);
  }

  // Cover all 96 uncoupled (6 hash x 2 FastRange x 2 Assigned16 x 4 width)
  // combinations and verify effective width + scalar/batch parity.
  for (uint32_t iter = 0; iter < 96; ++iter) {
    const auto hash = kHashes[iter % 6u];
    const uint32_t mode = (iter / 6u) % 4u;
    const uint32_t width = kWidths[(iter / 24u) % 4u];
    PH_ONLINE_JIT_CREATE_FLAGS create_flags{};
    create_flags.FastRange = (mode & 1u) != 0;
    create_flags.NoAssigned16 = (mode & 2u) != 0;

    PH_ONLINE_JIT_TABLE *raw_table = nullptr;
    ASSERT_GE(PhOnlineJitCreateTable32Ex(
                  ctx.get(), hash, keys.data(), keys.size(), &create_flags,
                  &raw_table),
              0);
    std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
        table(raw_table, &PhOnlineJitReleaseTable);

    std::vector<uint32_t> expected(keys.size(), UINT32_MAX);
    for (size_t i = 0; i < keys.size(); ++i) {
      ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &expected[i]), 0);
    }

    PH_ONLINE_JIT_BACKEND eff_backend = PhOnlineJitBackendAuto;
    uint32_t eff_width = 0;
    ASSERT_GE(PhOnlineJitCompileTableEx(
                  ctx.get(), table.get(), PhOnlineJitBackendRawDogJit, width,
                  PhOnlineJitMaxIsaAuto, nullptr, &eff_backend, &eff_width),
              0);
    EXPECT_EQ(eff_backend, PhOnlineJitBackendRawDogJit);
    if (width == 1u) {
      EXPECT_EQ(eff_width, 1u);
    } else if (width == 4u) {
      EXPECT_TRUE(eff_width == 1u || eff_width == 4u);
    } else if (width == 8u) {
      EXPECT_TRUE(eff_width == 1u || eff_width == 4u || eff_width == 8u);
    } else {
      EXPECT_TRUE(eff_width == 1u || eff_width == 4u ||
                  eff_width == 8u || eff_width == 16u);
    }

    for (size_t i = 0; i < keys.size(); ++i) {
      uint32_t idx = UINT32_MAX;
      ASSERT_GE(PhOnlineJitIndex32(table.get(), keys[i], &idx), 0);
      EXPECT_EQ(idx, expected[i]);
    }

    std::vector<uint32_t> batch_out(keys.size(), UINT32_MAX);
    ASSERT_GE(PhOnlineJitIndex32Batch(
                  table.get(), keys.data(), keys.size(), batch_out.data()),
              0);
    EXPECT_EQ(batch_out, expected);
  }

#if !defined(_WIN32)
  // Verify virtual code-page rotation, occupied-hint collision + reprobe, and
  // ring-slot wraparound reuse on POSIX (accounting for RLIMIT_AS caps and
  // advisory non-fixed mmap semantics).
  const long sys_page = sysconf(_SC_PAGESIZE);
  ASSERT_GT(sys_page, 0);
  const uintptr_t page_size = static_cast<uintptr_t>(sys_page);
  const uintptr_t expected_stride = 17u * page_size;

  struct rlimit as_rlim = {};
  const bool have_rlim = (getrlimit(RLIMIT_AS, &as_rlim) == 0);
  const uint64_t min_compact_as =
      static_cast<uint64_t>(65u * expected_stride) + (96ULL << 20);
  const bool allows_ring =
      !have_rlim || as_rlim.rlim_cur == RLIM_INFINITY ||
      static_cast<uint64_t>(as_rlim.rlim_cur) >= min_compact_as;

  PH_ONLINE_JIT_TABLE *rot_raw = nullptr;
  ASSERT_GE(PhOnlineJitCreateTable32Ex(
                ctx.get(), PhOnlineJitHashMultiplyShiftRX,
                keys.data(), keys.size(), nullptr, &rot_raw),
            0);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      rot_table(rot_raw, &PhOnlineJitReleaseTable);

  std::vector<uint32_t> rot_expected(keys.size(), UINT32_MAX);
  for (size_t i = 0; i < keys.size(); ++i) {
    ASSERT_GE(PhOnlineJitIndex32(rot_table.get(), keys[i], &rot_expected[i]),
              0);
  }

  auto compile_and_inspect = [&](RAWDOG_TEST_KERNEL_INFO *out_info) {
    PH_ONLINE_JIT_BACKEND eff_backend = PhOnlineJitBackendAuto;
    uint32_t eff_width = 0;
    ASSERT_GE(PhOnlineJitCompileTableEx(
                  ctx.get(), rot_table.get(), PhOnlineJitBackendRawDogJit, 1u,
                  PhOnlineJitMaxIsaAuto, nullptr, &eff_backend, &eff_width),
              0);
    ASSERT_NE(InspectRawDogCompiledKernels(rot_table.get(), 1u, out_info), 0);
    ASSERT_NE(out_info->Index32Function, nullptr);
    ASSERT_NE(out_info->Index32BatchFunction, nullptr);
  };

  std::vector<uintptr_t> scalar_addrs;
  std::vector<uintptr_t> batch_addrs;
  scalar_addrs.reserve(32);
  batch_addrs.reserve(32);
  for (uint32_t i = 0; i < 32; ++i) {
    RAWDOG_TEST_KERNEL_INFO kinfo = {};
    compile_and_inspect(&kinfo);
    scalar_addrs.push_back(reinterpret_cast<uintptr_t>(kinfo.Index32Function));
    batch_addrs.push_back(
        reinterpret_cast<uintptr_t>(kinfo.Index32BatchFunction));
  }

  std::unordered_set<uintptr_t> unique_pages;
  size_t honored_steps = 0;
  std::unordered_set<uintptr_t> colors_4k;
  for (size_t i = 0; i < scalar_addrs.size(); ++i) {
    EXPECT_EQ(scalar_addrs[i] & (page_size - 1u), 0u);
    EXPECT_EQ(batch_addrs[i] & (page_size - 1u), 0u);
    unique_pages.insert(scalar_addrs[i]);
    unique_pages.insert(batch_addrs[i]);
    colors_4k.insert((scalar_addrs[i] >> 12) & 0xFu);
    colors_4k.insert((batch_addrs[i] >> 12) & 0xFu);
    if (scalar_addrs[i] > batch_addrs[i] &&
        (scalar_addrs[i] - batch_addrs[i]) == expected_stride) {
      ++honored_steps;
    }
  }
  if (allows_ring) {
    // Without hints (mmap(NULL) recycling after munmap), unique_pages collapses
    // to <= 4 pages and honored_steps == 0.
    EXPECT_GE(unique_pages.size(), 16u);
    EXPECT_GE(honored_steps, 8u);
    if (page_size == 4096u && honored_steps >= 16u) {
      EXPECT_EQ(colors_4k.size(), 16u);
    }
  }

  // Keep the occupied slot mapped through wrap verification. Resetting the
  // old ring's slot counter alone cannot complete a cycle past that page.
  auto unmap = [page_size](void *p) { EXPECT_EQ(munmap(p, page_size), 0); };
  std::unique_ptr<void, decltype(unmap)> guard(nullptr, unmap);

  // A non-fixed hint can miss during setup or recovery. Require one complete
  // collision and reprobe, keeping safety and lookup checks on every attempt.
  if (allows_ring) {
    auto descends = [&](uintptr_t from, uintptr_t to) {
      return from > to && from - to == expected_stride;
    };
    auto ring_step = [&](uintptr_t from, uintptr_t to) {
      return descends(from, to) ||
             (to > from && (to - from == 63u * expected_stride ||
                            to - from == 2047u * expected_stride));
    };
    auto compile_pair = [&](uintptr_t &scalar, uintptr_t &batch,
                            const uint8_t *sentinel) {
      RAWDOG_TEST_KERNEL_INFO info = {};
      ASSERT_NO_FATAL_FAILURE(compile_and_inspect(&info));
      scalar = reinterpret_cast<uintptr_t>(info.Index32Function);
      batch = reinterpret_cast<uintptr_t>(info.Index32BatchFunction);
      ASSERT_EQ(scalar & (page_size - 1u), 0u);
      ASSERT_EQ(batch & (page_size - 1u), 0u);
      ASSERT_NE(scalar, batch);
      ASSERT_NE(info.Index32Function, sentinel);
      ASSERT_NE(info.Index32BatchFunction, sentinel);
      for (size_t i = 0; i < keys.size(); ++i) {
        uint32_t slot = UINT32_MAX;
        ASSERT_GE(PhOnlineJitIndex32(rot_table.get(), keys[i], &slot), 0);
        ASSERT_EQ(slot, rot_expected[i]);
      }
      std::vector<uint32_t> batch_out(keys.size(), UINT32_MAX);
      ASSERT_GE(PhOnlineJitIndex32Batch(rot_table.get(), keys.data(),
                                        keys.size(), batch_out.data()),
                0);
      ASSERT_EQ(batch_out, rot_expected);
      if (sentinel) {
        ASSERT_TRUE(std::all_of(sentinel, sentinel + page_size,
                                [](uint8_t b) { return b == 0xA5u; }));
      }
    };

    bool verified_reprobe = false;
    uintptr_t scalar = scalar_addrs.back();
    uintptr_t batch = batch_addrs.back();
    for (unsigned attempt = 0; attempt < 3; ++attempt) {
      guard.reset();
      if (attempt != 0) {
        ASSERT_NO_FATAL_FAILURE(compile_pair(scalar, batch, nullptr));
      }
      if (!ring_step(scalar, batch) || batch <= expected_stride) {
        continue;
      }

      const uintptr_t predicted = batch - expected_stride;
      void *page = mmap(reinterpret_cast<void *>(predicted), page_size,
                        PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      ASSERT_NE(page, MAP_FAILED);
      guard.reset(page);
      if (reinterpret_cast<uintptr_t>(page) != predicted) {
        // The occupied slot is still next. Consume it before sampling a
        // fresh pair so the same obstruction cannot cost two attempts.
        guard.reset();
        ASSERT_NO_FATAL_FAILURE(compile_pair(scalar, batch, nullptr));
        continue;
      }
      auto *sentinel = static_cast<uint8_t *>(page);
      std::memset(sentinel, 0xA5, page_size);

      uintptr_t moved = 0, first = 0;
      ASSERT_NO_FATAL_FAILURE(compile_pair(moved, first, sentinel));
      // A wrap can bypass the sentinel. A failed probe can also leave the
      // batch on the old ring. Neither demonstrates a new anchor.
      if (ring_step(batch, moved) || ring_step(moved, first) ||
          ring_step(predicted, first)) {
        continue;
      }

      uintptr_t second = 0, third = 0;
      ASSERT_NO_FATAL_FAILURE(compile_pair(second, third, sentinel));
      if (descends(first, second) && descends(second, third)) {
        verified_reprobe = true;
        break;
      }
    }
    ASSERT_TRUE(verified_reprobe)
        << "No occupied hint followed by a new ring in three attempts";
  }

  // Exercise full ring wraparound for whichever ring size the emitter probed
  // (compact 64 slots = 32 two-blob compiles, or standard 2048 slots = 1024
  // two-blob compiles) across the flat allocation stream so wraps either inside
  // a (scalar, batch) pair or between consecutive pairs are verified
  // identically, using a bounded 3-attempt retry for one-off advisory
  // collisions.
  bool verified_wrap_reuse = false;
  for (uint32_t attempt = 0u;
       attempt < 3u && !verified_wrap_reuse;
       ++attempt) {
    std::vector<uintptr_t> stream;
    stream.reserve(2050u);
    auto append_compile = [&]() {
      RAWDOG_TEST_KERNEL_INFO step_info = {};
      compile_and_inspect(&step_info);
      stream.push_back(reinterpret_cast<uintptr_t>(step_info.Index32Function));
      stream.push_back(
          reinterpret_cast<uintptr_t>(step_info.Index32BatchFunction));
    };

    for (uint32_t i = 0u; i < 33u; ++i) {
      append_compile();
    }

    auto check_ring_cycle = [&](size_t ring_slots) -> bool {
      if (stream.size() < ring_slots + 2u) {
        return false;
      }
      size_t down_steps = 0u;
      size_t wrap_steps = 0u;
      const uintptr_t wrap_span = (ring_slots - 1u) * expected_stride;
      for (size_t t = 0u; t < ring_slots; ++t) {
        const uintptr_t prev_addr = stream[t];
        const uintptr_t next_addr = stream[t + 1u];
        if (prev_addr > next_addr &&
            (prev_addr - next_addr) == expected_stride) {
          ++down_steps;
        } else if (next_addr > prev_addr &&
                   (next_addr - prev_addr) == wrap_span) {
          ++wrap_steps;
        } else {
          return false;
        }
      }
      return down_steps == (ring_slots - 1u) && wrap_steps == 1u &&
             stream[ring_slots] == stream[0u] &&
             stream[ring_slots + 1u] == stream[1u];
    };

    if (check_ring_cycle(64u)) {
      verified_wrap_reuse = true;
      break;
    }

    bool prefix_fits_2048 = true;
    size_t early_wraps_2048 = 0u;
    for (size_t t = 0u; t + 1u < stream.size(); ++t) {
      if (stream[t] > stream[t + 1u] &&
          (stream[t] - stream[t + 1u]) == expected_stride) {
        continue;
      }
      if (stream[t + 1u] > stream[t] &&
          (stream[t + 1u] - stream[t]) == 2047u * expected_stride &&
          early_wraps_2048 == 0u) {
        ++early_wraps_2048;
        continue;
      }
      prefix_fits_2048 = false;
      break;
    }
    if (!prefix_fits_2048) {
      continue;
    }

    for (uint32_t i = 33u; i < 1025u; ++i) {
      append_compile();
    }
    if (check_ring_cycle(2048u)) {
      verified_wrap_reuse = true;
    }
  }
  if (allows_ring) {
    EXPECT_TRUE(verified_wrap_reuse);
    const auto *sentinel = static_cast<const uint8_t *>(guard.get());
    ASSERT_TRUE(std::all_of(sentinel, sentinel + page_size,
                            [](uint8_t b) { return b == 0xA5u; }));
  }
  {
    std::vector<uint32_t> batch_out(keys.size(), UINT32_MAX);
    ASSERT_GE(PhOnlineJitIndex32Batch(rot_table.get(), keys.data(),
                                      keys.size(), batch_out.data()),
              0);
    EXPECT_EQ(batch_out, rot_expected);
  }
#endif
}

#if defined(_WIN32) && defined(_M_X64)
TEST(PerfectHashOnlineJitTests, RawDogWin64UnwindPrologBodyTailAndEpilog) {
  std::vector<uint32_t> keys(33);
  for (size_t i = 0; i < keys.size(); ++i) {
    keys[i] = static_cast<uint32_t>((i + 1) * 2654435761u);
  }

  // Test both MultiplyShiftRX (minimal XMM saves) and Mulshrolate4RX
  // (Seed5 + asymmetric FastRange + wide gather scratch saves up to XMM10).
  const PH_ONLINE_JIT_HASH_FUNCTION kHashes[] = {
      PhOnlineJitHashMultiplyShiftRX,
      PhOnlineJitHashMulshrolate4RX,
  };

  bool saw_vec_compile = false;
  bool saw_xmm_unwind_codes = false;

  enum class Shape { Classic, Symmetric, Asymmetric };
  for (auto shape : {Shape::Classic, Shape::Symmetric, Shape::Asymmetric}) {
    PH_ONLINE_JIT_CONTEXT *raw_ctx = nullptr;
    ASSERT_EQ(PhOnlineJitOpen(&raw_ctx), S_OK);
    std::unique_ptr<PH_ONLINE_JIT_CONTEXT, decltype(&PhOnlineJitClose)>
        ctx(raw_ctx, &PhOnlineJitClose);
    const auto create_flags = shape == Shape::Classic
        ? Modes.Plain : Modes.FastWide;
    if (shape == Shape::Asymmetric) {
      ASSERT_EQ(PhOnlineJitSetFastRangeOptions(ctx.get(), 0.5, 2.5, 0), S_OK);
    }
    for (auto hash : kHashes) {
      PH_ONLINE_JIT_TABLE *raw_table = nullptr;
      ASSERT_GE(PhOnlineJitCreateTable32Ex(
                    ctx.get(), hash, keys.data(), keys.size(), &create_flags,
                    &raw_table),
                0);
      std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
          table(raw_table, &PhOnlineJitReleaseTable);

      // Width-1 scalar compile: both Index32 and Index32Batch must be true
      // frameless leaf functions with no registered RUNTIME_FUNCTION.
      PH_ONLINE_JIT_BACKEND eff_backend = PhOnlineJitBackendAuto;
      uint32_t eff_width = 0;
      ASSERT_GE(PhOnlineJitCompileTableEx(
                    ctx.get(), table.get(), PhOnlineJitBackendRawDogJit, 1u,
                    PhOnlineJitMaxIsaAuto, nullptr, &eff_backend, &eff_width),
                0);
      RAWDOG_TEST_KERNEL_INFO scalar_info = {};
      ASSERT_NE(InspectRawDogCompiledKernels(table.get(), 1u, &scalar_info), 0);
      DWORD64 image_base = 0;
      EXPECT_EQ(RtlLookupFunctionEntry(
                    reinterpret_cast<DWORD64>(scalar_info.Index32Function),
                    &image_base, nullptr),
                nullptr);
      EXPECT_EQ(RtlLookupFunctionEntry(
                    reinterpret_cast<DWORD64>(scalar_info.Index32BatchFunction),
                    &image_base, nullptr),
                nullptr);

      // Compile AVX2-capped widths 4 and 8 (exercising fixed-width x4/x8 and
      // XMM8 for unequal banks with Seed4) plus Auto width 16 (including
      // XMM10 for the same case on AVX-512 hosts), verifying
      // RtlVirtualUnwind across partial prolog, body, scalar tail, XMM-restore
      // pre-epilog, and canonical epilog boundaries for every framed routine.
      struct VecReq {
        uint32_t width;
        PH_ONLINE_JIT_MAX_ISA max_isa;
      };
      const VecReq kVecReqs[] = {
          {4u, PhOnlineJitMaxIsaAvx2},
          {8u, PhOnlineJitMaxIsaAvx2},
          {16u, PhOnlineJitMaxIsaAuto},
      };

      std::vector<DWORD64> prev_registered_bases;
      for (const auto &vreq : kVecReqs) {
        ASSERT_GE(PhOnlineJitCompileTableEx(
                      ctx.get(), table.get(), PhOnlineJitBackendRawDogJit,
                      vreq.width, vreq.max_isa, nullptr, &eff_backend, &eff_width),
                  0);
        if (eff_width == 1u) {
          continue;
        }
        saw_vec_compile = true;

        RAWDOG_TEST_KERNEL_INFO vec_info = {};
        ASSERT_NE(
            InspectRawDogCompiledKernels(table.get(), eff_width, &vec_info),
            0);
        ASSERT_NE(vec_info.Index32BatchFunction, nullptr);
        if (eff_width == 4u) {
          ASSERT_NE(vec_info.Index32x4PtrFunction, nullptr);
        } else if (eff_width == 8u) {
          ASSERT_NE(vec_info.Index32x8PtrFunction, nullptr);
        } else if (eff_width == 16u) {
          ASSERT_NE(vec_info.Index32x16PtrFunction, nullptr);
        }
        struct FramedFnCase {
          const void *ptr;
          uint32_t simd_lanes;
        };
        const FramedFnCase framed_fns[] = {
            {vec_info.Index32BatchFunction, vec_info.BatchSimdLanes},
            {vec_info.Index32x4PtrFunction, 4u},
            {vec_info.Index32x8PtrFunction, 8u},
            {vec_info.Index32x16PtrFunction, vec_info.BatchSimdLanes},
        };

        std::vector<DWORD64> registered_bases;
        for (const auto &fn_case : framed_fns) {
          const void *fn_ptr = fn_case.ptr;
          if (!fn_ptr) {
            continue;
          }
          const auto base = reinterpret_cast<DWORD64>(fn_ptr);
          const auto *code_bytes = reinterpret_cast<const uint8_t *>(fn_ptr);
          registered_bases.push_back(base);

          DWORD64 lookup_base = 0;
          PRUNTIME_FUNCTION entry =
              RtlLookupFunctionEntry(base + 8u, &lookup_base, nullptr);
          ASSERT_NE(entry, nullptr);
          EXPECT_EQ(lookup_base, base);
          ASSERT_GT(entry->EndAddress, 8u);

          const auto *uinfo =
              reinterpret_cast<const uint8_t *>(base + entry->UnwindData);
          EXPECT_EQ(uinfo[0] & 0x7u, 1u);
          const uint8_t prolog_size = uinfo[1];
          const uint8_t code_count = uinfo[2];
          ASSERT_GE(code_count, 2u);

          const bool extra_range = shape == Shape::Asymmetric &&
              hash == PhOnlineJitHashMulshrolate4RX;
          const bool wide = fn_case.simd_lanes == 16u;
          const uint32_t frame_size = extra_range && wide ? 0x58u : 0x48u;

          // Decode UNWIND_CODE array to verify exact prolog offsets and saved
          // XMM128 slot records.
          uint8_t push_rsi_end = 0;
          uint8_t push_rdi_end = 0;
          uint8_t sub_rsp_end = 0;
          uint32_t saved_xmm_mask = 0;
          uint8_t xmm_save_end[16] = {};
          uint32_t xmm_slot_bytes[16] = {};
          for (uint8_t slot = 0; slot < code_count; ) {
            const uint8_t code_off = uinfo[4u + slot * 2u];
            const uint8_t op_info = uinfo[4u + slot * 2u + 1u];
            const uint8_t uw_op = op_info & 0xFu;
            const uint8_t uw_reg = (op_info >> 4) & 0xFu;
            if (uw_op == 0u) {  // UWOP_PUSH_NONVOL
              if (uw_reg == 6u) {
                push_rsi_end = code_off;
              } else if (uw_reg == 7u) {
                push_rdi_end = code_off;
              }
              slot += 1u;
            } else if (uw_op == 2u) {  // UWOP_ALLOC_SMALL
              EXPECT_EQ((uw_reg + 1u) * 8u, frame_size);
              sub_rsp_end = code_off;
              slot += 1u;
            } else if (uw_op == 8u) {  // UWOP_SAVE_XMM128
              ASSERT_LT(static_cast<uint32_t>(slot + 1u),
                        static_cast<uint32_t>(code_count));
              ASSERT_GE(uw_reg, 6u);
              ASSERT_LE(uw_reg, 10u);
              const uint16_t scaled_off = static_cast<uint16_t>(
                  uinfo[4u + (slot + 1u) * 2u] |
                  (static_cast<uint16_t>(uinfo[4u + (slot + 1u) * 2u + 1u])
                   << 8));
              saved_xmm_mask |= (1u << uw_reg);
              xmm_save_end[uw_reg] = code_off;
              xmm_slot_bytes[uw_reg] =
                  static_cast<uint32_t>(scaled_off) * 16u;
              slot += 2u;
            } else {
              FAIL() << "Unexpected UNWIND_CODE op "
                     << static_cast<int>(uw_op);
            }
          }

          EXPECT_EQ(push_rsi_end, 5u);  // endbr64 (4B) + push rsi (1B)
          EXPECT_EQ(push_rdi_end, 6u);  // + push rdi (1B)
          const bool has_xmm_frame = (sub_rsp_end != 0u);
          if (has_xmm_frame) {
            EXPECT_EQ(sub_rsp_end, 10u);  // + sub rsp, imm8 (4B)
            EXPECT_EQ(code_bytes[sub_rsp_end - 1u], frame_size);
            EXPECT_NE(saved_xmm_mask, 0u);
            saw_xmm_unwind_codes = true;
          } else {
            EXPECT_EQ(saved_xmm_mask, 0u);
          }
          if (hash == PhOnlineJitHashMulshrolate4RX && FlagWord(create_flags)) {
            EXPECT_EQ(saved_xmm_mask & ((1u << 6) | (1u << 7)),
                      ((1u << 6) | (1u << 7)));
          }
          EXPECT_EQ((saved_xmm_mask & (1u << 8)) != 0u, wide || extra_range);
          EXPECT_EQ((saved_xmm_mask & (1u << 9)) != 0u, wide);
          EXPECT_EQ((saved_xmm_mask & (1u << 10)) != 0u, wide && extra_range);

          uint32_t xmm_restore_bytes = 0u;
          for (uint32_t reg = 6u; reg <= 10u; ++reg) {
            if ((saved_xmm_mask & (1u << reg)) != 0u) {
              EXPECT_EQ(xmm_slot_bytes[reg], (reg - 6u) * 16u);
              xmm_restore_bytes += (xmm_slot_bytes[reg] == 0u) ? 6u : 10u;
            }
          }
          const uint32_t epilog_len = has_xmm_frame ? 7u : 3u;
          ASSERT_GT(entry->EndAddress,
                    static_cast<DWORD>(prolog_size + xmm_restore_bytes +
                                       epilog_len));
          const DWORD pre_epilog_off =
              entry->EndAddress - epilog_len - xmm_restore_bytes;

          alignas(16) uint8_t fake_stack[256] = {};
          uint8_t *body_sp = fake_stack + 64;
          const uint64_t kCanaryRsi = 0xA1A2A3A4A5A6A7A8ULL;
          const uint64_t kCanaryRdi = 0xB1B2B3B4B5B6B7B8ULL;
          const uint64_t kPoisonRsi = 0xDEAD0006DEAD0006ULL;
          const uint64_t kPoisonRdi = 0xDEAD0007DEAD0007ULL;
          const uint64_t kReturnRip = 0x1122334455667788ULL;
          const M128A kCanaryXmm[5] = {
              {0x6666666666666666ULL, 0x1616161616161616ULL},
              {0x7777777777777777ULL, 0x1717171717171717ULL},
              {0x8888888888888888ULL, 0x1818181818181818ULL},
              {0x9999999999999999ULL, 0x1919191919191919ULL},
              {0xAAAAAAAAAAAAAAAAULL, 0x1A1A1A1A1A1A1A1AULL},
          };
          const M128A kPoisonXmm[5] = {
              {0xBAD6BAD6BAD6BAD6ULL, 0x0606060606060606ULL},
              {0xBAD7BAD7BAD7BAD7ULL, 0x0707070707070707ULL},
              {0xBAD8BAD8BAD8BAD8ULL, 0x0808080808080808ULL},
              {0xBAD9BAD9BAD9BAD9ULL, 0x0909090909090909ULL},
              {0xBADABADABADABADAULL, 0x0A0A0A0A0A0A0A0AULL},
          };

          const size_t gpr_off = has_xmm_frame ? frame_size : 0u;
          if (has_xmm_frame) {
            for (uint32_t i = 0; i < frame_size / 16u; ++i) {
              std::memcpy(body_sp + i * 0x10u, &kCanaryXmm[i], sizeof(M128A));
            }
          }
          std::memcpy(body_sp + gpr_off + 0x00, &kCanaryRdi, sizeof(uint64_t));
          std::memcpy(body_sp + gpr_off + 0x08, &kCanaryRsi, sizeof(uint64_t));
          std::memcpy(body_sp + gpr_off + 0x10, &kReturnRip, sizeof(uint64_t));
          const DWORD64 caller_rsp =
              reinterpret_cast<DWORD64>(body_sp + gpr_off + 0x18);

          struct UnwindProbe {
            DWORD64 pc;
            DWORD64 sp;
            bool unwinds_rsi_from_stack;
            bool unwinds_rdi_from_stack;
            uint32_t unwound_xmm_mask;
          };
          std::vector<UnwindProbe> probes;
          const auto sp_ret =
              reinterpret_cast<DWORD64>(body_sp + gpr_off + 0x10);
          const auto sp_rsi =
              reinterpret_cast<DWORD64>(body_sp + gpr_off + 0x08);
          const auto sp_rdi = reinterpret_cast<DWORD64>(body_sp + gpr_off);
          const auto sp_body = reinterpret_cast<DWORD64>(body_sp);
          // Partial prolog boundary 0: after endbr64, before push rsi.
          probes.push_back({base + 4u, sp_ret, false, false, 0u});
          // Partial prolog boundary 1: after push rsi, before push rdi.
          probes.push_back({base + push_rsi_end, sp_rsi, true, false, 0u});
          // Partial prolog boundary 2: after push rdi, before sub rsp.
          probes.push_back({base + push_rdi_end, sp_rdi, true, true, 0u});
          if (has_xmm_frame) {
            // Partial prolog boundary 3: after sub rsp, before XMM saves.
            probes.push_back({base + sub_rsp_end, sp_body, true, true, 0u});
            uint32_t prefix_xmm_mask = 0u;
            for (uint32_t reg = 6u; reg <= 10u; ++reg) {
              if ((saved_xmm_mask & (1u << reg)) != 0u) {
                prefix_xmm_mask |= (1u << reg);
                probes.push_back({base + xmm_save_end[reg], sp_body,
                                  true, true, prefix_xmm_mask});
              }
            }
          }

          // Body entry boundary (base + prolog_size).
          probes.push_back(
              {base + prolog_size, sp_body, true, true, saved_xmm_mask});

          // Scalar tail instruction boundaries in Index32BatchFunction: the
          // backward `jnz TailLoopTop` sits right before pre_epilog_off.
          if (fn_ptr == vec_info.Index32BatchFunction) {
            ASSERT_GT(pre_epilog_off, static_cast<DWORD>(prolog_size + 6u));
            const DWORD tail_jnz_off = pre_epilog_off - 6u;
            ASSERT_EQ(code_bytes[tail_jnz_off], 0x0Fu);
            ASSERT_EQ(code_bytes[tail_jnz_off + 1u], 0x85u);
            int32_t tail_rel32 = 0;
            std::memcpy(&tail_rel32, code_bytes + tail_jnz_off + 2u,
                        sizeof(tail_rel32));
            ASSERT_LT(tail_rel32, 0);
            const int64_t tail_top_signed =
                static_cast<int64_t>(pre_epilog_off) + tail_rel32;
            ASSERT_GT(tail_top_signed, static_cast<int64_t>(prolog_size));
            const auto tail_top_off = static_cast<DWORD>(tail_top_signed);
            // TailLoopTop starts with `mov eax, dword ptr [r8]` (41 8B 00).
            EXPECT_EQ(code_bytes[tail_top_off], 0x41u);
            EXPECT_EQ(code_bytes[tail_top_off + 1u], 0x8Bu);
            EXPECT_EQ(code_bytes[tail_top_off + 2u], 0x00u);

            probes.push_back(
                {base + tail_top_off, sp_body, true, true, saved_xmm_mask});
            probes.push_back(
                {base + tail_jnz_off, sp_body, true, true, saved_xmm_mask});
          }

          // Pre-epilog XMM restore start boundary (before canonical add rsp).
          if (has_xmm_frame) {
            EXPECT_EQ(code_bytes[pre_epilog_off], 0xC4u);
            probes.push_back(
                {base + pre_epilog_off, sp_body, true, true, saved_xmm_mask});
            // Canonical epilog start: add rsp, imm8 (XMM loads already ran).
            EXPECT_EQ(code_bytes[entry->EndAddress - 7u], 0x48u);
            EXPECT_EQ(code_bytes[entry->EndAddress - 6u], 0x83u);
            EXPECT_EQ(code_bytes[entry->EndAddress - 5u], 0xC4u);
            EXPECT_EQ(code_bytes[entry->EndAddress - 4u], frame_size);
            probes.push_back(
                {base + entry->EndAddress - 7u, sp_body, true, true, 0u});
          }
          // Canonical GPR epilog boundaries: pop rdi; pop rsi; ret.
          EXPECT_EQ(code_bytes[entry->EndAddress - 3u], 0x5Fu);
          EXPECT_EQ(code_bytes[entry->EndAddress - 2u], 0x5Eu);
          EXPECT_EQ(code_bytes[entry->EndAddress - 1u], 0xC3u);
          probes.push_back(
              {base + entry->EndAddress - 3u, sp_rdi, true, true, 0u});
          probes.push_back(
              {base + entry->EndAddress - 2u, sp_rsi, true, false, 0u});
          probes.push_back(
              {base + entry->EndAddress - 1u, sp_ret, false, false, 0u});

          for (const auto &probe : probes) {
            CONTEXT uctx = {};
            uctx.Rip = probe.pc;
            uctx.Rsp = probe.sp;
            uctx.Rsi = probe.unwinds_rsi_from_stack ? kPoisonRsi : kCanaryRsi;
            uctx.Rdi = probe.unwinds_rdi_from_stack ? kPoisonRdi : kCanaryRdi;
            uctx.Xmm6 = kPoisonXmm[0];
            uctx.Xmm7 = kPoisonXmm[1];
            uctx.Xmm8 = kPoisonXmm[2];
            uctx.Xmm9 = kPoisonXmm[3];
            uctx.Xmm10 = kPoisonXmm[4];

            PVOID handler_data = nullptr;
            DWORD64 establisher_frame = 0;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, probe.pc, entry, &uctx,
                             &handler_data, &establisher_frame, nullptr);
            EXPECT_EQ(uctx.Rip, kReturnRip);
            EXPECT_EQ(uctx.Rsp, caller_rsp);
            EXPECT_EQ(uctx.Rsi, kCanaryRsi);
            EXPECT_EQ(uctx.Rdi, kCanaryRdi);

            const M128A *ctx_xmms[5] = {
                &uctx.Xmm6, &uctx.Xmm7, &uctx.Xmm8, &uctx.Xmm9, &uctx.Xmm10,
            };
            for (uint32_t i = 0; i < 5u; ++i) {
              const uint32_t reg = 6u + i;
              const M128A &expected_xmm =
                  ((probe.unwound_xmm_mask & (1u << reg)) != 0u)
                      ? kCanaryXmm[i]
                      : kPoisonXmm[i];
              EXPECT_EQ(
                  std::memcmp(ctx_xmms[i], &expected_xmm, sizeof(M128A)), 0)
                  << "XMM" << reg << " mismatch at PC offset "
                  << (probe.pc - base);
            }
          }
        }

        // Recompilation must unregister previous dynamic RUNTIME_FUNCTIONs.
        for (DWORD64 old_base : prev_registered_bases) {
          if (std::find(registered_bases.begin(), registered_bases.end(),
                        old_base) == registered_bases.end()) {
            DWORD64 lookup_base = 0;
            EXPECT_EQ(
                RtlLookupFunctionEntry(old_base + 8u, &lookup_base, nullptr),
                nullptr);
          }
        }
        prev_registered_bases = registered_bases;

        // Table release must unregister all remaining RUNTIME_FUNCTIONs.
        if (vreq.width == 16u) {
          table.reset();
          for (DWORD64 old_base : registered_bases) {
            DWORD64 lookup_base = 0;
            EXPECT_EQ(
                RtlLookupFunctionEntry(old_base + 8u, &lookup_base, nullptr),
                nullptr);
          }
        }
      }
    }
  }
  if (saw_vec_compile) {
    EXPECT_TRUE(saw_xmm_unwind_codes);
  }
}
#endif
#endif

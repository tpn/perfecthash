#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include <PerfectHash/PerfectHashOnline.h>
#include <PerfectHash/PerfectHash.h>

uint32_t PhBenchEffectiveCompactPilotWorkers(size_t key_count,
                                             uint32_t requested_concurrency);
void PhBenchRunOnOriginalSolveThread(bool uses_solver_workers,
                                     const std::function<void()> &fn);
bool PhBenchHasPinningError(std::string *error_out);
bool PhBenchIsPinnedGBenchActive();
int PhBenchQuerySolveCallerEligibleCpus(bool pinned_inline_solve);
int PhBenchQueryPinnedLookupCpus(int *first_cpu_out);

namespace {

void RecordPinnedLookupCountersIfActive(benchmark::State &state) {
  if (!PhBenchIsPinnedGBenchActive()) {
    return;
  }
  int pinned_cpu = -1;
  const int eligible = PhBenchQueryPinnedLookupCpus(&pinned_cpu);
  if (eligible > 0) {
    state.counters["lookup_eligible_cpus"] = static_cast<double>(eligible);
    state.counters["lookup_pinned_cpu"] = static_cast<double>(pinned_cpu);
  }
}

constexpr uint64_t kDeterministicRngSeed = 0x2021050819811025ULL;
constexpr uint32_t kKnown10MSeeds[5] = {
    0xd1b54a35u, 0x94d049bbu, 0x00130d04u, 0xbf58476du, 0x133111ebu};
constexpr uint32_t kKnown10MFastRangeSeeds[5] = {
    0x274cc8b1u, 0x149216a1u, 0x00160700u, 0x0fe27785u, 0xf5c5eb27u};

enum class KeyDistribution : int {
  Uniform32 = 0,
  Skewed32 = 1,
  HologramWorld = 2,
};

// Bijective 32-bit permutation (Murmur3 / Prospector style).
inline uint32_t Permute32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

std::vector<uint32_t> GenerateKeys32(size_t count, KeyDistribution dist) {
  if (dist == KeyDistribution::HologramWorld) {
    const std::string path =
        std::string(PERFECTHASH_TEST_ROOT_DIR) + "/keys/HologramWorld-31016.keys";
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (file) {
      std::streamsize size = file.tellg();
      if (size > 0 && (size % static_cast<std::streamsize>(sizeof(uint32_t))) == 0) {
        std::vector<uint32_t> keys(static_cast<size_t>(size / sizeof(uint32_t)));
        file.seekg(0, std::ios::beg);
        if (file.read(reinterpret_cast<char *>(keys.data()), size)) {
          return keys;
        }
      }
    }
    count = 31016;
    dist = KeyDistribution::Uniform32;
  }

  std::vector<uint32_t> keys(count);
  if (dist == KeyDistribution::Uniform32) {
    const uint32_t fallback = Permute32(static_cast<uint32_t>(count + 1) ^ 0x9e3779b9u);
    for (size_t i = 0; i < count; ++i) {
      uint32_t v = Permute32(static_cast<uint32_t>(i + 1) ^ 0x9e3779b9u);
      if (v == 0) {
        v = fallback;
      }
      keys[i] = v;
    }
  } else {
    // Skewed 28-bit bit-rotated bijection: high density in bits 20..27,
    // zero in bits 28..31, sequential low entropy in bits 0..19.
    for (size_t i = 0; i < count; ++i) {
      uint32_t x = static_cast<uint32_t>(i + 1);
      uint32_t v = ((x & 0xFFu) << 20) | (x >> 8);
      keys[i] = v;
    }
  }
  return keys;
}

std::vector<uint64_t> GenerateDownsizedKeys64(size_t count) {
  std::vector<uint64_t> keys(count);
  // Scatter 24 active bits across even bit positions 0, 2, ..., 46 plus bit 62.
  for (size_t i = 0; i < count; ++i) {
    uint32_t x = static_cast<uint32_t>(i + 1);
    uint64_t scattered = (1ULL << 62);
    for (uint32_t b = 0; b < 24; ++b) {
      if (x & (1u << b)) {
        scattered |= (1ULL << (b * 2));
      }
    }
    keys[i] = scattered;
  }
  return keys;
}

struct CachedKeySet32 {
  std::vector<uint32_t> sorted_keys;
  std::vector<uint32_t> shuffled_queries;
};

const CachedKeySet32 &GetCachedKeySet32(size_t count, KeyDistribution dist) {
  static std::mutex mu;
  static std::unordered_map<uint64_t, std::unique_ptr<CachedKeySet32>> cache;

  uint64_t tag = (static_cast<uint64_t>(static_cast<int>(dist)) << 48) |
                 static_cast<uint64_t>(count);
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(tag);
  if (it != cache.end()) {
    return *it->second;
  }

  auto entry = std::make_unique<CachedKeySet32>();
  entry->sorted_keys = GenerateKeys32(count, dist);
  std::sort(entry->sorted_keys.begin(), entry->sorted_keys.end());
  entry->sorted_keys.erase(
      std::unique(entry->sorted_keys.begin(), entry->sorted_keys.end()),
      entry->sorted_keys.end());

  // Build shuffled query buffer covering the full key set (min 4096 elements)
  // so large tables stream across the entire working set instead of looping in L1.
  const size_t min_queries = 4096;
  const size_t query_len = std::max(entry->sorted_keys.size(), min_queries);
  entry->shuffled_queries.resize(query_len);
  for (size_t i = 0; i < query_len; ++i) {
    entry->shuffled_queries[i] =
        entry->sorted_keys[i % entry->sorted_keys.size()];
  }
  std::mt19937_64 rng(0xC0FFEE123456789ULL ^ tag);
  std::shuffle(entry->shuffled_queries.begin(),
               entry->shuffled_queries.end(),
               rng);

  const CachedKeySet32 &ref = *entry;
  cache.emplace(tag, std::move(entry));
  return ref;
}

struct CachedKeySet64 {
  std::vector<uint64_t> sorted_keys;
  std::vector<uint64_t> shuffled_queries;
};

const CachedKeySet64 &GetCachedKeySet64(size_t count) {
  static std::mutex mu;
  static std::unordered_map<size_t, std::unique_ptr<CachedKeySet64>> cache;

  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(count);
  if (it != cache.end()) {
    return *it->second;
  }

  auto entry = std::make_unique<CachedKeySet64>();
  entry->sorted_keys = GenerateDownsizedKeys64(count);
  std::sort(entry->sorted_keys.begin(), entry->sorted_keys.end());

  const size_t query_len = std::max(entry->sorted_keys.size(), size_t{4096});
  entry->shuffled_queries.resize(query_len);
  for (size_t i = 0; i < query_len; ++i) {
    entry->shuffled_queries[i] =
        entry->sorted_keys[i % entry->sorted_keys.size()];
  }
  std::mt19937_64 rng(0x64646464ULL ^ count);
  std::shuffle(entry->shuffled_queries.begin(),
               entry->shuffled_queries.end(),
               rng);

  const CachedKeySet64 &ref = *entry;
  cache.emplace(count, std::move(entry));
  return ref;
}

void RecordTableCounters(benchmark::State &state,
                         const PH_ONLINE_JIT_TABLE_METRICS &metrics) {
  const double n = static_cast<double>(metrics.NumberOfKeys);
  const double total_attempts = static_cast<double>(
      metrics.NumberOfAttempts +
      metrics.TotalNumberOfAttemptsWithSmallerTableSizes);
  state.counters["keys"] = n;
  state.counters["attempts"] = total_attempts;
  state.counters["resizes"] =
      static_cast<double>(metrics.NumberOfTableResizeEvents);
  state.counters["table_bytes"] =
      static_cast<double>(metrics.TableDataSizeInBytes);
  state.counters["bits_per_key"] =
      (n > 0.0)
          ? (8.0 * static_cast<double>(metrics.TableDataSizeInBytes) / n)
          : 0.0;
  state.counters["elem_bytes"] =
      static_cast<double>(metrics.AssignedElementSizeInBytes);
}

// ---------------------------------------------------------------------------
// Construction Benchmarks (Single-Thread Deterministic & Multi-Thread)
// ---------------------------------------------------------------------------

void BM_Solve32(benchmark::State &state,
                PH_ONLINE_JIT_HASH_FUNCTION hash_fn,
                KeyDistribution dist,
                uint32_t max_concurrency) {
  const size_t count = static_cast<size_t>(state.range(0));
  const CachedKeySet32 &ks = GetCachedKeySet32(count, dist);

  PH_ONLINE_JIT_CONTEXT *ctx = nullptr;
  int32_t hr = PhOnlineJitOpen(&ctx);
  if (hr < 0 || !ctx) {
    state.SkipWithError("PhOnlineJitOpen failed");
    return;
  }
  PhOnlineJitSetMaxConcurrency(ctx, max_concurrency);
  PhOnlineJitSetDeterministicRngSeed(ctx, kDeterministicRngSeed, 1u);
  if (count >= 10000000 && hash_fn == PhOnlineJitHashMulshrolate4RX) {
    PhOnlineJitSetCreateSeeds(ctx, 3u, kKnown10MSeeds, 5u);
  }

  PH_ONLINE_JIT_TABLE_METRICS last_metrics = {};
  last_metrics.SizeOfStruct = sizeof(last_metrics);
  int observed_solve_caller_cpus = -1;

  PhBenchRunOnOriginalSolveThread(true, [&]() {
    for (auto _ : state) {
      PH_ONLINE_JIT_TABLE *table = nullptr;
      hr = PhOnlineJitCreateTable32Ex(ctx,
                                      hash_fn,
                                      ks.sorted_keys.data(),
                                      ks.sorted_keys.size(),
                                      PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED,
                                      &table);
      if (hr < 0 || !table) {
        state.SkipWithError("PhOnlineJitCreateTable32Ex failed");
        break;
      }
      PhOnlineJitGetTableMetrics(table, &last_metrics);
      PhOnlineJitReleaseTable(table);
    }

    if (PhBenchIsPinnedGBenchActive() && last_metrics.NumberOfKeys > 0) {
      observed_solve_caller_cpus = PhBenchQuerySolveCallerEligibleCpus(false);
    }
  });

  PhOnlineJitClose(ctx);

  {
    std::string pin_err;
    if (PhBenchHasPinningError(&pin_err)) {
      state.SkipWithError(pin_err.c_str());
      return;
    }
  }

  if (observed_solve_caller_cpus > 0) {
    state.counters["solve_caller_eligible_cpus"] =
        static_cast<double>(observed_solve_caller_cpus);
  }
  if (last_metrics.NumberOfKeys > 0) {
    RecordTableCounters(state, last_metrics);
    state.SetItemsProcessed(
        static_cast<int64_t>(state.iterations()) *
        static_cast<int64_t>(ks.sorted_keys.size()));
  }
}

void BM_Solve64_Downsized(benchmark::State &state,
                          PH_ONLINE_JIT_HASH_FUNCTION hash_fn,
                          uint32_t max_concurrency) {
  const size_t count = static_cast<size_t>(state.range(0));
  const CachedKeySet64 &ks = GetCachedKeySet64(count);

  PH_ONLINE_JIT_CONTEXT *ctx = nullptr;
  int32_t hr = PhOnlineJitOpen(&ctx);
  if (hr < 0 || !ctx) {
    state.SkipWithError("PhOnlineJitOpen failed");
    return;
  }
  PhOnlineJitSetMaxConcurrency(ctx, max_concurrency);
  PhOnlineJitSetDeterministicRngSeed(ctx, kDeterministicRngSeed, 1u);
  if (count >= 10000000 && hash_fn == PhOnlineJitHashMulshrolate4RX) {
    PhOnlineJitSetCreateSeeds(ctx, 3u, kKnown10MSeeds, 5u);
  }

  PH_ONLINE_JIT_TABLE_METRICS last_metrics = {};
  last_metrics.SizeOfStruct = sizeof(last_metrics);
  int observed_solve_caller_cpus = -1;

  PhBenchRunOnOriginalSolveThread(true, [&]() {
    for (auto _ : state) {
      PH_ONLINE_JIT_TABLE *table = nullptr;
      hr = PhOnlineJitCreateTable64Ex(ctx,
                                      hash_fn,
                                      ks.sorted_keys.data(),
                                      ks.sorted_keys.size(),
                                      PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED,
                                      &table);
      if (hr < 0 || !table) {
        state.SkipWithError("PhOnlineJitCreateTable64Ex failed");
        break;
      }
      PhOnlineJitGetTableMetrics(table, &last_metrics);
      PhOnlineJitReleaseTable(table);
    }

    if (PhBenchIsPinnedGBenchActive() && last_metrics.NumberOfKeys > 0) {
      observed_solve_caller_cpus = PhBenchQuerySolveCallerEligibleCpus(false);
    }
  });

  PhOnlineJitClose(ctx);

  {
    std::string pin_err;
    if (PhBenchHasPinningError(&pin_err)) {
      state.SkipWithError(pin_err.c_str());
      return;
    }
  }

  if (observed_solve_caller_cpus > 0) {
    state.counters["solve_caller_eligible_cpus"] =
        static_cast<double>(observed_solve_caller_cpus);
  }

  if (last_metrics.NumberOfKeys > 0) {
    RecordTableCounters(state, last_metrics);
    state.SetItemsProcessed(
        static_cast<int64_t>(state.iterations()) *
        static_cast<int64_t>(ks.sorted_keys.size()));
  }
}

#ifdef PH_USE_CUDA
struct PerfectHashTableShim {
  PPERFECT_HASH_TABLE_VTBL Vtbl;
};

void BM_SolveCudaChm02(benchmark::State &state,
                       PERFECT_HASH_HASH_FUNCTION_ID hash_id,
                       KeyDistribution dist) {
  const size_t count = static_cast<size_t>(state.range(0));
  const CachedKeySet32 &ks = GetCachedKeySet32(count, dist);

  PICLASSFACTORY class_factory = nullptr;
  PPERFECT_HASH_ONLINE online = nullptr;
  PPERFECT_HASH_PRINT_ERROR print_error = nullptr;
  PPERFECT_HASH_PRINT_MESSAGE print_message = nullptr;
  HMODULE module = nullptr;

  HRESULT hr = PerfectHashBootstrap(
      &class_factory, &print_error, &print_message, &module);
  if (hr < 0 || !class_factory) {
    state.SkipWithError("PerfectHashBootstrap failed");
    return;
  }

  hr = class_factory->Vtbl->CreateInstance(
      class_factory,
      nullptr,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_ONLINE,
#else
      &IID_PERFECT_HASH_ONLINE,
#endif
      reinterpret_cast<void **>(&online));
  if (hr < 0 || !online) {
    class_factory->Vtbl->Release(class_factory);
    state.SkipWithError("CreateInstance(Online) failed");
    return;
  }

  PERFECT_HASH_KEYS_LOAD_FLAGS load_flags = {};
  load_flags.KeysAreSorted = TRUE;

  PERFECT_HASH_TABLE_CREATE_FLAGS create_flags = {};
  create_flags.NoFileIo = TRUE;
  create_flags.Quiet = TRUE;

  PERFECT_HASH_TABLE_CREATE_PARAMETER params[5] = {};
  params[0].Id = TableCreateParameterGraphImplId;
  params[0].AsULong = 3;
  params[1].Id = TableCreateParameterCuConcurrencyId;
  params[1].AsULong = 1;
  params[2].Id = TableCreateParameterRngId;
  params[2].AsRngId = PerfectHashRngPhilox43210Id;
  params[3].Id = TableCreateParameterRngSeedId;
  params[3].AsULongLong = kDeterministicRngSeed;
  params[4].Id = TableCreateParameterCuRngSeedId;
  params[4].AsULongLong = kDeterministicRngSeed;

  PERFECT_HASH_TABLE_CREATE_PARAMETERS create_params = {};
  create_params.SizeOfStruct = sizeof(create_params);
  create_params.NumberOfElements = 5;
  create_params.Params = params;

  PH_ONLINE_JIT_TABLE_METRICS last_metrics = {};
  last_metrics.SizeOfStruct = sizeof(last_metrics);

  PhBenchRunOnOriginalSolveThread(true, [&]() {
    for (auto _ : state) {
      void *raw_table = nullptr;
      const int32_t create_hr = PhOnlineCreateRawTableWithConcurrency(
          online,
          static_cast<uint32_t>(PerfectHashChm02AlgorithmId),
          static_cast<uint32_t>(hash_id),
          static_cast<uint32_t>(PerfectHashAndMaskFunctionId),
          sizeof(uint32_t),
          ks.sorted_keys.size(),
          const_cast<uint32_t *>(ks.sorted_keys.data()),
          &load_flags,
          &create_flags,
          &create_params,
          2u,
          &raw_table);
      if (create_hr < 0 || !raw_table) {
        state.SkipWithError("Chm02 CreateTable failed");
        break;
      }
      PhOnlineGetRawTableMetrics(raw_table, &last_metrics);
      auto *table_ptr = reinterpret_cast<PPERFECT_HASH_TABLE>(raw_table);
      auto *shim = reinterpret_cast<PerfectHashTableShim *>(raw_table);
      shim->Vtbl->Release(table_ptr);
    }
  });

  online->Vtbl->Release(online);
  class_factory->Vtbl->Release(class_factory);

  {
    std::string pin_err;
    if (PhBenchHasPinningError(&pin_err)) {
      state.SkipWithError(pin_err.c_str());
      return;
    }
  }

  if (last_metrics.NumberOfKeys > 0) {
    RecordTableCounters(state, last_metrics);
    state.SetItemsProcessed(
        static_cast<int64_t>(state.iterations()) *
        static_cast<int64_t>(ks.sorted_keys.size()));
  }
}
#endif

// ---------------------------------------------------------------------------
// Cached Compiled Table Fixture for Fast Lookup Benchmarks
// ---------------------------------------------------------------------------

struct CompiledTableEntry {
  PH_ONLINE_JIT_CONTEXT *ctx = nullptr;
  PH_ONLINE_JIT_TABLE *table = nullptr;
  PH_ONLINE_JIT_TABLE_METRICS metrics = {};
  PH_ONLINE_JIT_BACKEND effective_backend = PhOnlineJitBackendAuto;
  uint32_t effective_width = 0;

  ~CompiledTableEntry() {
    if (table) {
      PhOnlineJitReleaseTable(table);
    }
    if (ctx) {
      PhOnlineJitClose(ctx);
    }
  }
};

const CompiledTableEntry *GetOrBuildCompiledTable32Ex(
    size_t count,
    KeyDistribution dist,
    PH_ONLINE_JIT_HASH_FUNCTION hash_fn,
    uint32_t extra_create_flags,
    bool compile_jit,
    uint32_t vector_width,
    PH_ONLINE_JIT_MAX_ISA max_isa) {
  static std::mutex mu;
  static std::unordered_map<std::string, std::unique_ptr<CompiledTableEntry>>
      cache;

  std::string key = std::to_string(count) + ":" +
                    std::to_string(static_cast<int>(dist)) + ":" +
                    std::to_string(static_cast<int>(hash_fn)) + ":" +
                    std::to_string(extra_create_flags) + ":" +
                    std::to_string(compile_jit ? 1 : 0) + ":" +
                    std::to_string(vector_width) + ":" +
                    std::to_string(static_cast<int>(max_isa));

  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second.get();
  }

  const CachedKeySet32 &ks = GetCachedKeySet32(count, dist);
  auto entry = std::make_unique<CompiledTableEntry>();
  if (PhOnlineJitOpen(&entry->ctx) < 0 || !entry->ctx) {
    cache.emplace(std::move(key), nullptr);
    return nullptr;
  }
  uint32_t solve_concurrency = 0u;
  if (count >= 10000000) {
    if (extra_create_flags == 0u) {
      solve_concurrency = 1u;
      PhOnlineJitSetMaxConcurrency(entry->ctx, 1u);
      if (hash_fn == PhOnlineJitHashMulshrolate4RX) {
        PhOnlineJitSetCreateSeeds(entry->ctx, 3u, kKnown10MSeeds, 5u);
      }
    } else if ((extra_create_flags & PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE) !=
               0u) {
      solve_concurrency = 1u;
      PhOnlineJitSetMaxConcurrency(entry->ctx, 1u);
      if (hash_fn == PhOnlineJitHashMulshrolate4RX) {
        PhOnlineJitSetCreateSeeds(
            entry->ctx, 11u, kKnown10MFastRangeSeeds, 5u);
      }
    } else {
      solve_concurrency = 0u;
      PhOnlineJitSetMaxConcurrency(entry->ctx, 0u);
    }
  } else if (count >= 1000000 &&
             (extra_create_flags & (PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE |
                                    PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE)) !=
                 0u) {
    solve_concurrency = 16u;
    PhOnlineJitSetMaxConcurrency(entry->ctx, 16u);
  }
  PhOnlineJitSetDeterministicRngSeed(entry->ctx, kDeterministicRngSeed, 1u);

  const uint32_t create_flags =
      PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED | extra_create_flags;
  const bool uses_solver_workers =
      (extra_create_flags & PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) == 0u ||
      PhBenchEffectiveCompactPilotWorkers(ks.sorted_keys.size(),
                                          solve_concurrency) > 1u;
  int32_t create_hr = -1;
  PhBenchRunOnOriginalSolveThread(uses_solver_workers, [&]() {
    create_hr = PhOnlineJitCreateTable32Ex(entry->ctx,
                                           hash_fn,
                                           ks.sorted_keys.data(),
                                           ks.sorted_keys.size(),
                                           create_flags,
                                           &entry->table);
  });
  if (PhBenchHasPinningError(nullptr) || create_hr < 0 || !entry->table) {
    cache.emplace(std::move(key), nullptr);
    return nullptr;
  }

  entry->metrics.SizeOfStruct = sizeof(entry->metrics);
  PhOnlineJitGetTableMetrics(entry->table, &entry->metrics);

  if (compile_jit) {
    int32_t hr = PhOnlineJitCompileTableEx(entry->ctx,
                                           entry->table,
                                           PhOnlineJitBackendRawDogJit,
                                           vector_width,
                                           max_isa,
                                           0,
                                           &entry->effective_backend,
                                           &entry->effective_width);
    if (hr < 0) {
      cache.emplace(std::move(key), nullptr);
      return nullptr;
    }
  }

  const CompiledTableEntry *ptr = entry.get();
  cache.emplace(std::move(key), std::move(entry));
  return ptr;
}

const CompiledTableEntry *GetOrBuildCompiledTable32(
    size_t count,
    KeyDistribution dist,
    PH_ONLINE_JIT_HASH_FUNCTION hash_fn,
    bool compile_jit,
    uint32_t vector_width,
    PH_ONLINE_JIT_MAX_ISA max_isa) {
  return GetOrBuildCompiledTable32Ex(
      count, dist, hash_fn, 0u, compile_jit, vector_width, max_isa);
}

// ---------------------------------------------------------------------------
// Lookup Benchmarks (Scalar, RawDog Scalar, AVX2 Batch, AVX-512 Batch, 64-bit)
// ---------------------------------------------------------------------------

void BM_Lookup32_Scalar(benchmark::State &state,
                        PH_ONLINE_JIT_HASH_FUNCTION hash_fn,
                        KeyDistribution dist,
                        bool use_rawdog_jit) {
  const size_t count = static_cast<size_t>(state.range(0));
  const CachedKeySet32 &ks = GetCachedKeySet32(count, dist);
  const CompiledTableEntry *compiled = GetOrBuildCompiledTable32(
      count,
      dist,
      hash_fn,
      use_rawdog_jit,
      use_rawdog_jit ? 16u : 1u,
      use_rawdog_jit ? PhOnlineJitMaxIsaAvx512 : PhOnlineJitMaxIsaAuto);
  {
    std::string pin_err;
    if (PhBenchHasPinningError(&pin_err)) {
      state.SkipWithError(pin_err.c_str());
      return;
    }
  }
  if (!compiled || !compiled->table) {
    state.SkipWithError("Failed to build/compile table");
    return;
  }

  constexpr size_t kChunk = 1024;
  const size_t qsize = ks.shuffled_queries.size();
  size_t cursor = 0;
  uint32_t acc = 0;

  for (auto _ : state) {
    for (size_t i = 0; i < kChunk; ++i) {
      uint32_t idx = 0;
      PhOnlineJitIndex32(
          compiled->table, ks.shuffled_queries[(cursor + i) % qsize], &idx);
      acc ^= idx;
    }
    cursor = (cursor + kChunk) % qsize;
    benchmark::DoNotOptimize(acc);
  }

  RecordPinnedLookupCountersIfActive(state);
  RecordTableCounters(state, compiled->metrics);
  state.SetItemsProcessed(
      static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(kChunk));
}

void BM_Lookup32_Batch(benchmark::State &state,
                       PH_ONLINE_JIT_HASH_FUNCTION hash_fn,
                       KeyDistribution dist,
                       uint32_t vector_width,
                       PH_ONLINE_JIT_MAX_ISA max_isa) {
  const size_t count = static_cast<size_t>(state.range(0));
  const CachedKeySet32 &ks = GetCachedKeySet32(count, dist);
  const CompiledTableEntry *compiled = GetOrBuildCompiledTable32(
      count, dist, hash_fn, true, vector_width, max_isa);
  {
    std::string pin_err;
    if (PhBenchHasPinningError(&pin_err)) {
      state.SkipWithError(pin_err.c_str());
      return;
    }
  }
  if (!compiled || !compiled->table) {
    state.SkipWithError("Failed to build/compile batch table");
    return;
  }

  constexpr size_t kChunk = 4096;
  std::vector<uint32_t> outputs(kChunk);
  const size_t qsize = ks.shuffled_queries.size();
  size_t cursor = 0;

  for (auto _ : state) {
    const uint32_t *src = ks.shuffled_queries.data() + cursor;
    size_t avail = qsize - cursor;
    if (avail >= kChunk) {
      PhOnlineJitIndex32Batch(compiled->table, src, kChunk, outputs.data());
    } else {
      PhOnlineJitIndex32Batch(compiled->table, src, avail, outputs.data());
      PhOnlineJitIndex32Batch(compiled->table,
                              ks.shuffled_queries.data(),
                              kChunk - avail,
                              outputs.data() + avail);
    }
    cursor = (cursor + kChunk) % qsize;
    benchmark::DoNotOptimize(outputs.data());
    benchmark::ClobberMemory();
  }

  RecordPinnedLookupCountersIfActive(state);
  RecordTableCounters(state, compiled->metrics);
  state.counters["vec_width"] = static_cast<double>(compiled->effective_width);
  state.SetItemsProcessed(
      static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(kChunk));
}

void BM_Lookup64_Batch(benchmark::State &state,
                       PH_ONLINE_JIT_HASH_FUNCTION hash_fn) {
  const size_t count = static_cast<size_t>(state.range(0));
  const CachedKeySet64 &ks = GetCachedKeySet64(count);

  PH_ONLINE_JIT_CONTEXT *ctx = nullptr;
  PH_ONLINE_JIT_TABLE *table = nullptr;
  if (PhOnlineJitOpen(&ctx) < 0 || !ctx) {
    state.SkipWithError("PhOnlineJitOpen failed");
    return;
  }
  PhOnlineJitSetDeterministicRngSeed(ctx, kDeterministicRngSeed, 1u);

  int32_t create_hr = -1;
  PhBenchRunOnOriginalSolveThread(true, [&]() {
    create_hr = PhOnlineJitCreateTable64Ex(
        ctx,
        hash_fn,
        ks.sorted_keys.data(),
        ks.sorted_keys.size(),
        PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED,
        &table);
  });
  {
    std::string pin_err;
    if (PhBenchHasPinningError(&pin_err)) {
      if (table) {
        PhOnlineJitReleaseTable(table);
      }
      PhOnlineJitClose(ctx);
      state.SkipWithError(pin_err.c_str());
      return;
    }
  }
  if (create_hr < 0 || !table) {
    PhOnlineJitClose(ctx);
    state.SkipWithError("PhOnlineJitCreateTable64Ex failed");
    return;
  }

  PH_ONLINE_JIT_BACKEND eff_backend = PhOnlineJitBackendAuto;
  uint32_t eff_width = 0;
  PhOnlineJitCompileTableEx(ctx,
                            table,
                            PhOnlineJitBackendRawDogJit,
                            16u,
                            PhOnlineJitMaxIsaAuto,
                            0,
                            &eff_backend,
                            &eff_width);

  PH_ONLINE_JIT_TABLE_METRICS metrics = {};
  metrics.SizeOfStruct = sizeof(metrics);
  PhOnlineJitGetTableMetrics(table, &metrics);

  constexpr size_t kChunk = 4096;
  std::vector<uint32_t> outputs(kChunk);
  const size_t qsize = ks.shuffled_queries.size();
  size_t cursor = 0;

  for (auto _ : state) {
    const uint64_t *src = ks.shuffled_queries.data() + cursor;
    size_t avail = qsize - cursor;
    if (avail >= kChunk) {
      PhOnlineJitIndex64Batch(table, src, kChunk, outputs.data());
    } else {
      PhOnlineJitIndex64Batch(table, src, avail, outputs.data());
      PhOnlineJitIndex64Batch(table,
                              ks.shuffled_queries.data(),
                              kChunk - avail,
                              outputs.data() + avail);
    }
    cursor = (cursor + kChunk) % qsize;
    benchmark::DoNotOptimize(outputs.data());
    benchmark::ClobberMemory();
  }

  RecordPinnedLookupCountersIfActive(state);
  RecordTableCounters(state, metrics);
  state.counters["vec_width"] = static_cast<double>(eff_width);
  state.SetItemsProcessed(
      static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(kChunk));

  PhOnlineJitReleaseTable(table);
  PhOnlineJitClose(ctx);
}

void BM_Solve32_Mode(benchmark::State &state,
                     PH_ONLINE_JIT_HASH_FUNCTION hash_fn,
                     KeyDistribution dist,
                     uint32_t extra_create_flags,
                     uint32_t max_concurrency) {
  const size_t count = static_cast<size_t>(state.range(0));
  const CachedKeySet32 &ks = GetCachedKeySet32(count, dist);

  PH_ONLINE_JIT_CONTEXT *ctx = nullptr;
  int32_t hr = PhOnlineJitOpen(&ctx);
  if (hr < 0 || !ctx) {
    state.SkipWithError("PhOnlineJitOpen failed");
    return;
  }
  PhOnlineJitSetMaxConcurrency(ctx, max_concurrency);
  PhOnlineJitSetDeterministicRngSeed(ctx, kDeterministicRngSeed, 1u);

  PH_ONLINE_JIT_TABLE_METRICS last_metrics = {};
  last_metrics.SizeOfStruct = sizeof(last_metrics);
  int observed_solve_caller_cpus = -1;

  const bool uses_solver_workers =
      (extra_create_flags & PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) == 0u ||
      PhBenchEffectiveCompactPilotWorkers(ks.sorted_keys.size(),
                                          max_concurrency) > 1u;
  PhBenchRunOnOriginalSolveThread(uses_solver_workers, [&]() {
    for (auto _ : state) {
      PH_ONLINE_JIT_TABLE *table = nullptr;
      hr = PhOnlineJitCreateTable32Ex(
          ctx,
          hash_fn,
          ks.sorted_keys.data(),
          ks.sorted_keys.size(),
          PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED | extra_create_flags,
          &table);
      if (hr < 0 || !table) {
        state.SkipWithError("PhOnlineJitCreateTable32Ex failed");
        break;
      }
      PhOnlineJitGetTableMetrics(table, &last_metrics);
      PhOnlineJitReleaseTable(table);
    }

    if (PhBenchIsPinnedGBenchActive() && last_metrics.NumberOfKeys > 0) {
      observed_solve_caller_cpus =
          PhBenchQuerySolveCallerEligibleCpus(!uses_solver_workers);
    }
  });

  PhOnlineJitClose(ctx);

  {
    std::string pin_err;
    if (PhBenchHasPinningError(&pin_err)) {
      state.SkipWithError(pin_err.c_str());
      return;
    }
  }

  if (observed_solve_caller_cpus > 0) {
    state.counters["solve_caller_eligible_cpus"] =
        static_cast<double>(observed_solve_caller_cpus);
  }
  if (last_metrics.NumberOfKeys > 0) {
    RecordTableCounters(state, last_metrics);
    state.SetItemsProcessed(
        static_cast<int64_t>(state.iterations()) *
        static_cast<int64_t>(ks.sorted_keys.size()));
  }
}

void BM_Lookup32_Mode_Scalar(benchmark::State &state,
                             PH_ONLINE_JIT_HASH_FUNCTION hash_fn,
                             KeyDistribution dist,
                             uint32_t extra_create_flags) {
  const size_t count = static_cast<size_t>(state.range(0));
  const CachedKeySet32 &ks = GetCachedKeySet32(count, dist);
  const CompiledTableEntry *compiled = GetOrBuildCompiledTable32Ex(
      count, dist, hash_fn, extra_create_flags, false, 1u, PhOnlineJitMaxIsaAuto);
  {
    std::string pin_err;
    if (PhBenchHasPinningError(&pin_err)) {
      state.SkipWithError(pin_err.c_str());
      return;
    }
  }
  if (!compiled || !compiled->table) {
    state.SkipWithError("Failed to build table");
    return;
  }

  constexpr size_t kChunk = 1024;
  const size_t qsize = ks.shuffled_queries.size();
  size_t cursor = 0;
  uint32_t acc = 0;

  for (auto _ : state) {
    for (size_t i = 0; i < kChunk; ++i) {
      uint32_t idx = 0;
      PhOnlineJitIndex32(
          compiled->table, ks.shuffled_queries[(cursor + i) % qsize], &idx);
      acc ^= idx;
    }
    cursor = (cursor + kChunk) % qsize;
    benchmark::DoNotOptimize(acc);
  }

  RecordPinnedLookupCountersIfActive(state);
  RecordTableCounters(state, compiled->metrics);
  state.SetItemsProcessed(
      static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(kChunk));
}

void BM_Lookup32_Mode_Batch(benchmark::State &state,
                            PH_ONLINE_JIT_HASH_FUNCTION hash_fn,
                            KeyDistribution dist,
                            uint32_t extra_create_flags,
                            bool use_prefetch,
                            uint32_t vector_width,
                            PH_ONLINE_JIT_MAX_ISA max_isa) {
  const size_t count = static_cast<size_t>(state.range(0));
  const CachedKeySet32 &ks = GetCachedKeySet32(count, dist);
  const bool compile_jit =
      (extra_create_flags & PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT) == 0u;
  const CompiledTableEntry *compiled = GetOrBuildCompiledTable32Ex(
      count, dist, hash_fn, extra_create_flags, compile_jit, vector_width, max_isa);
  {
    std::string pin_err;
    if (PhBenchHasPinningError(&pin_err)) {
      state.SkipWithError(pin_err.c_str());
      return;
    }
  }
  if (!compiled || !compiled->table) {
    state.SkipWithError("Failed to build/compile batch table");
    return;
  }

  constexpr size_t kChunk = 4096;
  std::vector<uint32_t> outputs(kChunk);
  const size_t qsize = ks.shuffled_queries.size();
  size_t cursor = 0;

  auto dispatch = [&](const uint32_t *src, size_t n, uint32_t *dst) {
    if (use_prefetch) {
      PhOnlineJitIndex32BatchPrefetch(compiled->table, src, n, dst);
    } else {
      PhOnlineJitIndex32Batch(compiled->table, src, n, dst);
    }
  };

  for (auto _ : state) {
    const uint32_t *src = ks.shuffled_queries.data() + cursor;
    size_t avail = qsize - cursor;
    if (avail >= kChunk) {
      dispatch(src, kChunk, outputs.data());
    } else {
      dispatch(src, avail, outputs.data());
      dispatch(ks.shuffled_queries.data(), kChunk - avail, outputs.data() + avail);
    }
    cursor = (cursor + kChunk) % qsize;
    benchmark::DoNotOptimize(outputs.data());
    benchmark::ClobberMemory();
  }

  RecordPinnedLookupCountersIfActive(state);
  RecordTableCounters(state, compiled->metrics);
  state.counters["vec_width"] = static_cast<double>(compiled->effective_width);
  state.SetItemsProcessed(
      static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(kChunk));
}

void RegisterAllPerfectHashBenchmarks() {
  static bool registered = false;
  if (registered) {
    return;
  }
  registered = true;

  // 1. Single-threaded deterministic construction across roadmap scale & boundary sizes
  const std::vector<int64_t> solve_sizes_small_med = {
      1000, 31016, 32769, 65535, 65537, 100000};
  for (int64_t n : solve_sizes_small_med) {
    benchmark::RegisterBenchmark(
        ("BM_Solve_ST/MSR/Uniform32/" + std::to_string(n)).c_str(),
        &BM_Solve32,
        PhOnlineJitHashMultiplyShiftR,
        KeyDistribution::Uniform32,
        1u)
        ->Arg(n)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();

    benchmark::RegisterBenchmark(
        ("BM_Solve_ST/MSRX/Uniform32/" + std::to_string(n)).c_str(),
        &BM_Solve32,
        PhOnlineJitHashMultiplyShiftRX,
        KeyDistribution::Uniform32,
        1u)
        ->Arg(n)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();

    benchmark::RegisterBenchmark(
        ("BM_Solve_ST/MS2RX/Uniform32/" + std::to_string(n)).c_str(),
        &BM_Solve32,
        PhOnlineJitHashMulshrolate2RX,
        KeyDistribution::Uniform32,
        1u)
        ->Arg(n)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();
  }

  // Large-scale single-thread & multi-thread construction (1M & 10M keys)
  benchmark::RegisterBenchmark("BM_Solve_ST/MS4RX/Uniform32/1000000",
                               &BM_Solve32,
                               PhOnlineJitHashMulshrolate4RX,
                               KeyDistribution::Uniform32,
                               1u)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime()
      ->Iterations(2);

  benchmark::RegisterBenchmark("BM_Solve_ST/MS4RX_KnownSeed/Uniform32/10000000",
                               &BM_Solve32,
                               PhOnlineJitHashMulshrolate4RX,
                               KeyDistribution::Uniform32,
                               1u)
      ->Arg(10000000)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime()
      ->Iterations(1);

  for (int64_t n :
       {int64_t{1000}, int64_t{31016}, int64_t{32769}, int64_t{100000},
        int64_t{1000000}}) {
    auto *mt_bench = benchmark::RegisterBenchmark(
        ("BM_Solve_MT/MS4RX/Uniform32/" + std::to_string(n)).c_str(),
        &BM_Solve32,
        PhOnlineJitHashMulshrolate4RX,
        KeyDistribution::Uniform32,
        0u)
        ->Arg(n)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();
    if (n >= 1000000) {
      mt_bench->Iterations(3);
    }
  }

  // All 6 curated good hashes on HologramWorld-31016 (ST deterministic)
  struct HashEntry {
    const char *name;
    PH_ONLINE_JIT_HASH_FUNCTION fn;
  };
  const HashEntry good_hashes[] = {
      {"MultiplyShiftR", PhOnlineJitHashMultiplyShiftR},
      {"MultiplyShiftRX", PhOnlineJitHashMultiplyShiftRX},
      {"Mulshrolate2RX", PhOnlineJitHashMulshrolate2RX},
      {"Mulshrolate4RX", PhOnlineJitHashMulshrolate4RX},
      {"XorShiftMultiplyRX", PhOnlineJitHashXorShiftMultiplyRX},
      {"MultiplyXorShiftMultiplyRX", PhOnlineJitHashMultiplyXorShiftMultiplyRX},
  };

  for (const auto &h : good_hashes) {
    benchmark::RegisterBenchmark(
        (std::string("BM_Solve_ST/Uniform31016/") + h.name).c_str(),
        &BM_Solve32,
        h.fn,
        KeyDistribution::Uniform32,
        1u)
        ->Arg(31016)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();

    benchmark::RegisterBenchmark(
        (std::string("BM_Solve_MT/HologramWorld31016/") + h.name).c_str(),
        &BM_Solve32,
        h.fn,
        KeyDistribution::HologramWorld,
        0u)
        ->Arg(31016)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();
  }

  for (const auto &h :
       {HashEntry{"MultiplyShiftRX", PhOnlineJitHashMultiplyShiftRX},
        HashEntry{"Mulshrolate2RX", PhOnlineJitHashMulshrolate2RX},
        HashEntry{"Mulshrolate4RX", PhOnlineJitHashMulshrolate4RX},
        HashEntry{"XorShiftMultiplyRX", PhOnlineJitHashXorShiftMultiplyRX},
        HashEntry{"MultiplyXorShiftMultiplyRX",
                  PhOnlineJitHashMultiplyXorShiftMultiplyRX}}) {
    benchmark::RegisterBenchmark(
        (std::string("BM_Solve_ST/HologramWorld31016/") + h.name).c_str(),
        &BM_Solve32,
        h.fn,
        KeyDistribution::HologramWorld,
        1u)
        ->Arg(31016)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();
  }

  // Skewed 32-bit & Downsized 64-bit construction
  benchmark::RegisterBenchmark("BM_Solve_ST/MS2RX/Skewed32/100000",
                               &BM_Solve32,
                               PhOnlineJitHashMulshrolate2RX,
                               KeyDistribution::Skewed32,
                               1u)
      ->Arg(100000)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime();

  benchmark::RegisterBenchmark("BM_Solve_ST/MSR/Downsized64/100000",
                               &BM_Solve64_Downsized,
                               PhOnlineJitHashMultiplyShiftR,
                               1u)
      ->Arg(100000)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime();

#ifdef PH_USE_CUDA
  benchmark::RegisterBenchmark("BM_Solve_CUDA_Chm02/MS4RX/HologramWorld31016",
                               &BM_SolveCudaChm02,
                               PerfectHashHashMulshrolate4RXFunctionId,
                               KeyDistribution::HologramWorld)
      ->Arg(31016)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime();

  benchmark::RegisterBenchmark("BM_Solve_CUDA_Chm02/MS4RX/Uniform32/100000",
                               &BM_SolveCudaChm02,
                               PerfectHashHashMulshrolate4RXFunctionId,
                               KeyDistribution::Uniform32)
      ->Arg(100000)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime();

  benchmark::RegisterBenchmark("BM_Solve_CUDA_Chm02/MS4RX/Uniform32/1000000",
                               &BM_SolveCudaChm02,
                               PerfectHashHashMulshrolate4RXFunctionId,
                               KeyDistribution::Uniform32)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime()
      ->Iterations(1);

  benchmark::RegisterBenchmark("BM_Solve_CUDA_Chm02/XSMRX/HologramWorld31016",
                               &BM_SolveCudaChm02,
                               PerfectHashHashXorShiftMultiplyRXFunctionId,
                               KeyDistribution::HologramWorld)
      ->Arg(31016)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime();

  benchmark::RegisterBenchmark("BM_Solve_CUDA_Chm02/XSMRX/Uniform32/100000",
                               &BM_SolveCudaChm02,
                               PerfectHashHashXorShiftMultiplyRXFunctionId,
                               KeyDistribution::Uniform32)
      ->Arg(100000)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime();

  benchmark::RegisterBenchmark("BM_Solve_CUDA_Chm02/XSMRX/Uniform32/1000000",
                               &BM_SolveCudaChm02,
                               PerfectHashHashXorShiftMultiplyRXFunctionId,
                               KeyDistribution::Uniform32)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime()
      ->Iterations(1);
#endif

  // 2. Lookup benchmarks across all roadmap sizes (1K -> 10M) including DRAM-resident 1M/10M
  // Use MultiplyShiftR up to 100K (where RawDog currently has both AVX2 and AVX-512)
  // and MultiplyShiftRX across 1K -> 10M (where exact HashShift scales cleanly to 10M+ keys!).
  const std::vector<int64_t> lookup_sizes = {
      1000, 31016, 32769, 65535, 65537, 100000, 1000000, 10000000};

  for (int64_t n : lookup_sizes) {
    const KeyDistribution dist =
        (n == 31016) ? KeyDistribution::HologramWorld
                     : KeyDistribution::Uniform32;
    const PH_ONLINE_JIT_HASH_FUNCTION hfn =
        (n <= 100000) ? PhOnlineJitHashMultiplyShiftR
                      : PhOnlineJitHashMulshrolate4RX;
    const std::string htag = (n <= 100000) ? "/MSR/" : "/MS4RX/";
    const std::string suffix = htag + std::to_string(n);

    benchmark::RegisterBenchmark(
        ("BM_Lookup_CRuntime_Scalar" + suffix).c_str(),
        &BM_Lookup32_Scalar,
        hfn,
        dist,
        false)
        ->Arg(n)
        ->Unit(benchmark::kNanosecond);

    benchmark::RegisterBenchmark(
        ("BM_Lookup_RawDog_Scalar" + suffix).c_str(),
        &BM_Lookup32_Scalar,
        hfn,
        dist,
        true)
        ->Arg(n)
        ->Unit(benchmark::kNanosecond);

    benchmark::RegisterBenchmark(
        ("BM_Lookup_RawDog_Avx2_Batch" + suffix).c_str(),
        &BM_Lookup32_Batch,
        hfn,
        dist,
        8u,
        PhOnlineJitMaxIsaAvx2)
        ->Arg(n)
        ->Unit(benchmark::kNanosecond);

    benchmark::RegisterBenchmark(
        ("BM_Lookup_RawDog_Avx512_Batch" + suffix).c_str(),
        &BM_Lookup32_Batch,
        hfn,
        dist,
        16u,
        PhOnlineJitMaxIsaAvx512)
        ->Arg(n)
        ->Unit(benchmark::kNanosecond);
  }

  // All 6 curated hashes batch lookup comparison (31016 Assigned16 & 100K Assigned32)
  for (const auto &h : good_hashes) {
    benchmark::RegisterBenchmark(
        (std::string("BM_Lookup_RawDog_Avx2_Batch/Hologram31016/") + h.name)
            .c_str(),
        &BM_Lookup32_Batch,
        h.fn,
        KeyDistribution::HologramWorld,
        8u,
        PhOnlineJitMaxIsaAvx2)
        ->Arg(31016)
        ->Unit(benchmark::kNanosecond);

    benchmark::RegisterBenchmark(
        (std::string("BM_Lookup_RawDog_Avx512_Batch/Hologram31016/") + h.name)
            .c_str(),
        &BM_Lookup32_Batch,
        h.fn,
        KeyDistribution::HologramWorld,
        16u,
        PhOnlineJitMaxIsaAvx512)
        ->Arg(31016)
        ->Unit(benchmark::kNanosecond);

    benchmark::RegisterBenchmark(
        (std::string("BM_Lookup_RawDog_Avx512_Batch/Uniform100K/") + h.name)
            .c_str(),
        &BM_Lookup32_Batch,
        h.fn,
        KeyDistribution::Uniform32,
        16u,
        PhOnlineJitMaxIsaAvx512)
        ->Arg(100000)
        ->Unit(benchmark::kNanosecond);
  }

  benchmark::RegisterBenchmark("BM_Lookup64_Batch/MSR/Downsized64/100000",
                               &BM_Lookup64_Batch,
                               PhOnlineJitHashMultiplyShiftR)
      ->Arg(100000)
      ->Unit(benchmark::kNanosecond);

  // 3. Track B: Bipartite & Lemire FastRange Construction, Memory Footprint, & Lookup
  for (int64_t n : solve_sizes_small_med) {
    benchmark::RegisterBenchmark(
        ("BM_Solve_Bipartite_ST/MSR/Uniform32/" + std::to_string(n)).c_str(),
        &BM_Solve32_Mode,
        PhOnlineJitHashMultiplyShiftR,
        KeyDistribution::Uniform32,
        static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE),
        1u)
        ->Arg(n)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();

    benchmark::RegisterBenchmark(
        ("BM_Solve_FastRange_ST/MSR/Uniform32/" + std::to_string(n)).c_str(),
        &BM_Solve32_Mode,
        PhOnlineJitHashMultiplyShiftR,
        KeyDistribution::Uniform32,
        static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE),
        1u)
        ->Arg(n)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();
  }

  benchmark::RegisterBenchmark("BM_Solve_Bipartite_MT/MS4RX/Uniform32/1000000",
                               &BM_Solve32_Mode,
                               PhOnlineJitHashMulshrolate4RX,
                               KeyDistribution::Uniform32,
                               static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE),
                               16u)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime()
      ->Iterations(2);

  benchmark::RegisterBenchmark("BM_Solve_FastRange_MT/MS4RX/Uniform32/1000000",
                               &BM_Solve32_Mode,
                               PhOnlineJitHashMulshrolate4RX,
                               KeyDistribution::Uniform32,
                               static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE),
                               16u)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond)
      ->UseRealTime()
      ->Iterations(2);

  // 4. Track C1 & C2: Compact 8-Bit PilotMphf (~2.6 bits/key) & Prefetched Streaming Batch
  for (int64_t n : solve_sizes_small_med) {
    benchmark::RegisterBenchmark(
        ("BM_Solve_PilotMphf_ST/Uniform32/" + std::to_string(n)).c_str(),
        &BM_Solve32_Mode,
        PhOnlineJitHashXorShiftMultiplyRX,
        KeyDistribution::Uniform32,
        static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT),
        1u)
        ->Arg(n)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();
  }

  for (int64_t n : {int64_t{100000}, int64_t{1000000}, int64_t{10000000}}) {
    auto *pilot_mt = benchmark::RegisterBenchmark(
        ("BM_Solve_PilotMphf_MT/Uniform32/" + std::to_string(n)).c_str(),
        &BM_Solve32_Mode,
        PhOnlineJitHashXorShiftMultiplyRX,
        KeyDistribution::Uniform32,
        static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT),
        0u)
        ->Arg(n)
        ->Unit(benchmark::kMillisecond)
        ->UseRealTime();
    if (n >= 10000000) {
      pilot_mt->Iterations(2);
    }
  }

  for (int64_t n : lookup_sizes) {
    const KeyDistribution dist =
        (n == 31016) ? KeyDistribution::HologramWorld
                     : KeyDistribution::Uniform32;
    const PH_ONLINE_JIT_HASH_FUNCTION hfn =
        (n <= 100000) ? PhOnlineJitHashMultiplyShiftR
                      : PhOnlineJitHashMulshrolate4RX;
    const std::string htag = (n <= 100000) ? "/MSR/" : "/MS4RX/";
    const std::string suffix = htag + std::to_string(n);

    const PH_ONLINE_JIT_HASH_FUNCTION fr_hfn =
        (n <= 100000 && dist != KeyDistribution::HologramWorld)
            ? PhOnlineJitHashMultiplyShiftR
            : PhOnlineJitHashMulshrolate4RX;
    const std::string fr_htag =
        (fr_hfn == PhOnlineJitHashMultiplyShiftR) ? "/MSR/" : "/MS4RX/";
    const std::string fr_suffix = fr_htag + std::to_string(n);

    benchmark::RegisterBenchmark(
        ("BM_Lookup_FastRange_RawDog_Avx512_Batch" + fr_suffix).c_str(),
        &BM_Lookup32_Mode_Batch,
        fr_hfn,
        dist,
        static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE),
        false,
        16u,
        PhOnlineJitMaxIsaAvx512)
        ->Arg(n)
        ->Unit(benchmark::kNanosecond);

    if (fr_hfn != PhOnlineJitHashMultiplyShiftR) {
      benchmark::RegisterBenchmark(
          ("BM_Lookup_FastRange_RawDog_Avx512_Batch/XSMRX/" + std::to_string(n))
              .c_str(),
          &BM_Lookup32_Mode_Batch,
          PhOnlineJitHashXorShiftMultiplyRX,
          dist,
          static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE),
          false,
          16u,
          PhOnlineJitMaxIsaAvx512)
          ->Arg(n)
          ->Unit(benchmark::kNanosecond);
    }

    benchmark::RegisterBenchmark(
        ("BM_Lookup_PilotMphf_Scalar/" + std::to_string(n)).c_str(),
        &BM_Lookup32_Mode_Scalar,
        PhOnlineJitHashXorShiftMultiplyRX,
        dist,
        static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT))
        ->Arg(n)
        ->Unit(benchmark::kNanosecond);

    benchmark::RegisterBenchmark(
        ("BM_Lookup_PilotMphf_Prefetch_Batch/" + std::to_string(n)).c_str(),
        &BM_Lookup32_Mode_Batch,
        PhOnlineJitHashXorShiftMultiplyRX,
        dist,
        static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT),
        true,
        16u,
        PhOnlineJitMaxIsaAuto)
        ->Arg(n)
        ->Unit(benchmark::kNanosecond);

    if (n >= 100000) {
      benchmark::RegisterBenchmark(
          ("BM_Lookup_CHM_Prefetch_Batch" + suffix).c_str(),
          &BM_Lookup32_Mode_Batch,
          hfn,
          dist,
          0u,
          true,
          16u,
          PhOnlineJitMaxIsaAuto)
          ->Arg(n)
          ->Unit(benchmark::kNanosecond);

      benchmark::RegisterBenchmark(
          ("BM_Lookup_FastRange_Prefetch_Batch" + fr_suffix).c_str(),
          &BM_Lookup32_Mode_Batch,
          fr_hfn,
          dist,
          static_cast<uint32_t>(PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE),
          true,
          16u,
          PhOnlineJitMaxIsaAvx512)
          ->Arg(n)
          ->Unit(benchmark::kNanosecond);
    }
  }
}

}  // namespace

int RunGoogleBenchmarks(int argc, char **argv) {
  RegisterAllPerfectHashBenchmarks();
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}

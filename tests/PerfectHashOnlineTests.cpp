/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

#include <gtest/gtest.h>

#include <PerfectHash/PerfectHash.h>
#include <PerfectHash/PerfectHashOnline.h>
#include <PerfectHash/PerfectHashOnlineJit.h>
#include <PerfectHash/PerfectHashOnlineJitPrivate.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(PH_HAS_RAWDOG_JIT) && (defined(_M_X64) || defined(__x86_64__))
extern "C" int CanExecuteAvx512F(PH_ONLINE_JIT_TABLE *);
extern "C" int32_t CompileRawDogWithMinimumFeatures(
    PH_ONLINE_JIT_CONTEXT *, PH_ONLINE_JIT_TABLE *, uint32_t, PH_ONLINE_JIT_MAX_ISA);
#endif

#if defined(PH_LINUX) && defined(__aarch64__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace {

//
// Check named results and pointers directly. GoogleTest's comparison
// helpers hide the branch from PREfast, including the return on failure.
//

#define PH_ASSERT_SUCCEEDED(Status)                              \
    do {                                                         \
        if (FAILED(Status)) {                                    \
            FAIL() << #Status " failed with HRESULT " << Status; \
        }                                                        \
    } while (false)

#define PH_EXPECT_HRESULT(Status, Expected)                 \
    do {                                                    \
        if ((Status) != (Expected)) {                       \
            ADD_FAILURE() << "Expected " #Expected ", got " \
                          << Status;                        \
        }                                                   \
    } while (false)

#define PH_ASSERT_NOT_NULL(Pointer)                 \
    do {                                            \
        if (!(Pointer)) {                           \
            FAIL() << #Pointer " must not be null"; \
        }                                           \
    } while (false)

struct PerfectHashTableShim {
  PPERFECT_HASH_TABLE_VTBL Vtbl;
};

ULONGLONG BuildDownsizeMask(const std::vector<ULONGLONG> &keys) {
  ULONGLONG mask = 0;
  for (auto key : keys) {
    mask |= key;
  }
  return mask;
}

ULONG DownsizeKey(ULONGLONG key, ULONGLONG mask) {
  ULONGLONG result = 0;
  ULONGLONG bitpos = 0;

  while (mask != 0) {
    if (mask & 1) {
      result |= (key & 1) << bitpos;
      bitpos++;
    }

    mask >>= 1;
    key >>= 1;
  }

  return static_cast<ULONG>(result);
}

std::string TrimWhitespace(std::string value) {
  auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
  auto begin = std::find_if(value.begin(), value.end(), not_space);
  auto end = std::find_if(value.rbegin(), value.rend(), not_space).base();
  if (begin >= end) {
    return std::string();
  }
  return std::string(begin, end);
}

bool LoadKeysFromFile(const std::string &path, std::vector<ULONG> *keys) {
  if (!keys) {
    return false;
  }

  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    return false;
  }

  std::streamsize size = file.tellg();
  if (size <= 0 || (size % static_cast<std::streamsize>(sizeof(ULONG))) != 0) {
    return false;
  }

  keys->resize(static_cast<size_t>(size / sizeof(ULONG)));
  file.seekg(0, std::ios::beg);
  if (!file.read(reinterpret_cast<char *>(keys->data()), size)) {
    return false;
  }

  return true;
}

bool ParseSeedLine(const std::string &line, size_t *index, ULONG *value) {
  if (!index || !value) {
    return false;
  }

  std::string trimmed = TrimWhitespace(line);
  if (trimmed.empty() || trimmed[0] == '#') {
    return false;
  }

  auto comment = trimmed.find('#');
  if (comment != std::string::npos) {
    trimmed = TrimWhitespace(trimmed.substr(0, comment));
    if (trimmed.empty()) {
      return false;
    }
  }

  auto equals = trimmed.find('=');
  if (equals == std::string::npos) {
    return false;
  }

  std::string left = TrimWhitespace(trimmed.substr(0, equals));
  std::string right = TrimWhitespace(trimmed.substr(equals + 1));
  if (left.rfind("Seed", 0) != 0 || left.find("Seed3_") == 0) {
    return false;
  }

  std::string suffix = left.substr(4);
  if (suffix.empty() || suffix.size() > 2) {
    return false;
  }
  for (char ch : suffix) {
    if (ch < '0' || ch > '9') {
      return false;
    }
  }

  size_t parsed_index = static_cast<size_t>(std::stoul(suffix));
  if (parsed_index == 0 || parsed_index > 8) {
    return false;
  }

  char *end = nullptr;
  unsigned long parsed_value = std::strtoul(right.c_str(), &end, 0);
  if (!end || end == right.c_str() || *end != '\0') {
    return false;
  }

  *index = parsed_index;
  *value = static_cast<ULONG>(parsed_value);
  return true;
}

bool LoadSeedsFromFile(const std::string &path, std::vector<ULONG> *seeds) {
  if (!seeds) {
    return false;
  }

  std::ifstream file(path);
  if (!file) {
    return false;
  }

  std::vector<ULONG> local_seeds(8, 0);
  size_t max_index = 0;
  std::string line;
  while (std::getline(file, line)) {
    size_t index = 0;
    ULONG value = 0;
    if (!ParseSeedLine(line, &index, &value)) {
      continue;
    }
    local_seeds[index - 1] = value;
    if (index > max_index) {
      max_index = index;
    }
  }

  if (max_index == 0) {
    return false;
  }

  local_seeds.resize(max_index);
  *seeds = std::move(local_seeds);
  return true;
}

std::vector<ULONG> MakePseudoRandomKeys(size_t count, ULONG salt = 0xA5A5A5A5u) {
  std::vector<ULONG> keys;
  keys.reserve(count);
  constexpr ULONG kMultiplier = 2654435761u;
  for (ULONG index = 1; keys.size() < count; ++index) {
    ULONG value = (index * kMultiplier) ^ salt;
    if (value == 0 || value == 0xffffffffu) {
      continue;
    }
    keys.push_back(value);
  }
  std::sort(keys.begin(), keys.end());
  return keys;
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
  std::string old_;
  bool had_old_ = false;
};

class PerfectHashOnlineTests : public ::testing::Test {
protected:
  void SetUp() override {
    HRESULT result = PerfectHashBootstrap(
        &classFactory_,
        &printError_,
        &printMessage_,
        &module_);
    PH_ASSERT_SUCCEEDED(result);
    PH_ASSERT_NOT_NULL(classFactory_);

    auto createInstance = classFactory_->Vtbl->CreateInstance;
    result = createInstance(
        classFactory_,
        nullptr,
#ifdef PH_WINDOWS
        IID_PERFECT_HASH_ONLINE,
#else
        &IID_PERFECT_HASH_ONLINE,
#endif
        reinterpret_cast<void **>(&online_));
    PH_ASSERT_SUCCEEDED(result);
    PH_ASSERT_NOT_NULL(online_);
  }

  void TearDown() override {
    if (online_) {
      online_->Vtbl->Release(online_);
      online_ = nullptr;
    }
    if (classFactory_) {
      classFactory_->Vtbl->Release(classFactory_);
      classFactory_ = nullptr;
    }
#ifdef PH_WINDOWS
    if (module_) {
      FreeLibrary(module_);
      module_ = nullptr;
    }
#endif
  }

  PPERFECT_HASH_TABLE CreateTableFromKeys(
      const std::vector<ULONG> &keys,
      PERFECT_HASH_HASH_FUNCTION_ID hashFunctionId,
      bool allowAssigned16 = false,
      ULONG graphImpl = 0,
      const std::vector<ULONG> *seeds = nullptr,
      ULONG maxSolveTimeInSeconds = 0,
      bool useSystemRng = false,
      bool useRandomStartSeed = false,
      bool skipGraphVerification = false) {
    PERFECT_HASH_KEYS_LOAD_FLAGS keysFlags = {0};
    PERFECT_HASH_TABLE_CREATE_FLAGS tableFlags = {0};
    std::vector<PERFECT_HASH_TABLE_CREATE_PARAMETER> table_params;
    PERFECT_HASH_TABLE_CREATE_PARAMETERS tableCreateParams = {};
    PPERFECT_HASH_TABLE_CREATE_PARAMETERS tableCreateParamsPtr = nullptr;
    PPERFECT_HASH_TABLE table = nullptr;

    tableFlags.NoFileIo = TRUE;
    tableFlags.Quiet = TRUE;
    tableFlags.DoNotTryUseHash16Impl = allowAssigned16 ? FALSE : TRUE;
    tableFlags.RngUseRandomStartSeed = useRandomStartSeed ? TRUE : FALSE;
    tableFlags.SkipGraphVerification = skipGraphVerification ? TRUE : FALSE;

    if (graphImpl != 0) {
      PERFECT_HASH_TABLE_CREATE_PARAMETER param = {};
      param.Id = TableCreateParameterGraphImplId;
      param.AsULong = graphImpl;
      table_params.push_back(param);
    }

    if (seeds && !seeds->empty()) {
      PERFECT_HASH_TABLE_CREATE_PARAMETER param = {};
      param.Id = TableCreateParameterSeedsId;
      param.AsValueArray.Values = const_cast<ULONG *>(seeds->data());
      param.AsValueArray.NumberOfValues = static_cast<ULONG>(seeds->size());
      param.AsValueArray.ValueSizeInBytes = sizeof(ULONG);
      table_params.push_back(param);
    }

    if (maxSolveTimeInSeconds > 0) {
      PERFECT_HASH_TABLE_CREATE_PARAMETER param = {};
      param.Id = TableCreateParameterMaxSolveTimeInSecondsId;
      param.AsULong = maxSolveTimeInSeconds;
      table_params.push_back(param);
    }

    if (useSystemRng) {
      PERFECT_HASH_TABLE_CREATE_PARAMETER param = {};
      param.Id = TableCreateParameterRngId;
      param.AsULong = PerfectHashRngSystemId;
      table_params.push_back(param);
    }

    if (!table_params.empty()) {
      tableCreateParams.SizeOfStruct = sizeof(tableCreateParams);
      tableCreateParams.NumberOfElements =
          static_cast<ULONG>(table_params.size());
      tableCreateParams.Params = table_params.data();
      tableCreateParamsPtr = &tableCreateParams;
    }

    HRESULT result = online_->Vtbl->CreateTableFromKeys(
        online_,
        PerfectHashChm01AlgorithmId,
        hashFunctionId,
        PerfectHashAndMaskFunctionId,
        sizeof(ULONG),
        static_cast<ULONGLONG>(keys.size()),
        const_cast<ULONG *>(keys.data()),
        &keysFlags,
        &tableFlags,
        tableCreateParamsPtr,
        &table);
    if (FAILED(result)) {
      ADD_FAILURE() << "CreateTableFromKeys failed with HRESULT " << result;
      return nullptr;
    }
    return table;
  }

  PPERFECT_HASH_TABLE CreateTableFromKeys64(
      const std::vector<ULONGLONG> &keys,
      PERFECT_HASH_HASH_FUNCTION_ID hashFunctionId,
      bool allowAssigned16 = false) {
    PERFECT_HASH_KEYS_LOAD_FLAGS keysFlags = {0};
    PERFECT_HASH_TABLE_CREATE_FLAGS tableFlags = {0};
    PPERFECT_HASH_TABLE table = nullptr;

    tableFlags.NoFileIo = TRUE;
    tableFlags.Quiet = TRUE;
    tableFlags.DoNotTryUseHash16Impl = allowAssigned16 ? FALSE : TRUE;

    HRESULT result = online_->Vtbl->CreateTableFromKeys(
        online_,
        PerfectHashChm01AlgorithmId,
        hashFunctionId,
        PerfectHashAndMaskFunctionId,
        sizeof(ULONGLONG),
        static_cast<ULONGLONG>(keys.size()),
        const_cast<ULONGLONG *>(keys.data()),
        &keysFlags,
        &tableFlags,
        nullptr,
        &table);
    if (FAILED(result)) {
      ADD_FAILURE() << "CreateTableFromKeys failed with HRESULT " << result;
      return nullptr;
    }
    return table;
  }

  void CheckJitIndex64(const std::vector<ULONGLONG> &keys, ULONGLONG mask);

protected:
  PICLASSFACTORY classFactory_ = nullptr;
  PPERFECT_HASH_ONLINE online_ = nullptr;
  PPERFECT_HASH_PRINT_ERROR printError_ = nullptr;
  PPERFECT_HASH_PRINT_MESSAGE printMessage_ = nullptr;
  HMODULE module_ = nullptr;
};

TEST_F(PerfectHashOnlineTests, RejectsBinaryOutputBeforeLoadingKeys) {
  // Duplicate keys would fail validation if the loader ran first.
  std::vector<ULONG> keys = {1, 1};
  PERFECT_HASH_TABLE_CREATE_FLAGS flags = {};
  flags.BinaryOnly = TRUE;
  PPERFECT_HASH_TABLE table = nullptr;
  HRESULT result = online_->Vtbl->CreateTableFromKeys(
      online_, PerfectHashChm01AlgorithmId,
      PerfectHashHashMultiplyShiftRFunctionId, PerfectHashAndMaskFunctionId,
      sizeof(ULONG), keys.size(), keys.data(), nullptr, &flags, nullptr, &table);
  PH_EXPECT_HRESULT(result, PH_E_INVALID_TABLE_CREATE_FLAGS);
  EXPECT_EQ(table, nullptr);
}

TEST_F(PerfectHashOnlineTests, UnsolvedTableDoesNotReturnAHandle) {
  // Identical fixed multipliers produce identical vertices for every key.
  std::vector<ULONG> keys = {1, 3, 5, 7};
  ULONG seeds[] = {1, 1, 0x1010};
  PERFECT_HASH_TABLE_CREATE_FLAGS flags = {};
  flags.NoFileIo = TRUE;
  flags.Quiet = TRUE;
  flags.DoNotTryUseHash16Impl = TRUE;
  flags.HashAllKeysFirst = TRUE;
  PERFECT_HASH_TABLE_CREATE_PARAMETER params[2] = {};
  params[0].Id = TableCreateParameterSeedsId;
  params[0].AsValueArray.Values = seeds;
  params[0].AsValueArray.NumberOfValues = 3;
  params[0].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
  params[1].Id = TableCreateParameterFixedAttemptsId;
  params[1].AsULong = 1;
  PERFECT_HASH_TABLE_CREATE_PARAMETERS parameters = {};
  parameters.SizeOfStruct = sizeof(parameters);
  parameters.NumberOfElements = 2;
  parameters.Params = params;
  PPERFECT_HASH_TABLE table = nullptr;
  HRESULT result = online_->Vtbl->CreateTableFromKeys(
      online_, PerfectHashChm01AlgorithmId,
      PerfectHashHashMultiplyShiftRFunctionId, PerfectHashAndMaskFunctionId,
      sizeof(ULONG), keys.size(), keys.data(), nullptr, &flags, &parameters,
      &table);
  PH_EXPECT_HRESULT(
      result, PH_E_ONLINE_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION);
  EXPECT_EQ(table, nullptr);
  if (table) {
    reinterpret_cast<PerfectHashTableShim *>(table)->Vtbl->Release(table);
  }
}

TEST_F(PerfectHashOnlineTests, SolveExhaustionOmitsCliHint) {
  ULONG Index;
  ULONG Keys[512];
  ULONG Seeds[] = {1, 1};
  PERFECT_HASH_TABLE_CREATE_FLAGS Flags = {};
  PERFECT_HASH_TABLE_CREATE_PARAMETER Params[2] = {};
  PERFECT_HASH_TABLE_CREATE_PARAMETERS Parameters = {};
  PPERFECT_HASH_TABLE Table = nullptr;
  HRESULT Result;

  // Leave Quiet and Silent clear. Pin every edge to the same pair.
  for (Index = 0; Index < 512; Index++) {
    Keys[Index] = Index + 1;
  }
  Flags.UseFastRange = TRUE;
  Params[0].Id = TableCreateParameterSeedsId;
  Params[0].AsValueArray.Values = Seeds;
  Params[0].AsValueArray.NumberOfValues = 2;
  Params[0].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
  Params[1].Id = TableCreateParameterMaxSolveAttemptsId;
  Params[1].AsULong = 1;
  Parameters.SizeOfStruct = sizeof(Parameters);
  Parameters.NumberOfElements = 2;
  Parameters.Params = Params;

  testing::internal::CaptureStderr();
  Result = online_->Vtbl->CreateTableFromKeys(
      online_, PerfectHashChm01AlgorithmId,
      PerfectHashHashMultiplyShiftRXFunctionId, PerfectHashAndMaskFunctionId,
      sizeof(ULONG), 512, Keys, nullptr, &Flags, &Parameters, &Table);
  EXPECT_EQ(testing::internal::GetCapturedStderr().find("equal-sum"),
            std::string::npos);
  PH_EXPECT_HRESULT(Result, PH_E_ONLINE_MAXIMUM_SOLVE_ATTEMPTS_REACHED);
  EXPECT_EQ(Table, nullptr);
  if (Table) {
    reinterpret_cast<PerfectHashTableShim *>(Table)->Vtbl->Release(Table);
  }
}

TEST_F(PerfectHashOnlineTests, SolveTimeoutDoesNotReturnAHandle) {
  // Identical fixed multipliers produce identical vertices for every key.
  std::vector<ULONG> keys = {1, 3, 5, 7};
  ULONG seeds[] = {1, 1, 0x1010};
  PERFECT_HASH_TABLE_CREATE_FLAGS flags = {};
  flags.NoFileIo = TRUE;
  flags.Quiet = TRUE;
  flags.DoNotTryUseHash16Impl = TRUE;
  PERFECT_HASH_TABLE_CREATE_PARAMETER params[2] = {};
  params[0].Id = TableCreateParameterSeedsId;
  params[0].AsValueArray.Values = seeds;
  params[0].AsValueArray.NumberOfValues = 3;
  params[0].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
  params[1].Id = TableCreateParameterMaxSolveTimeInSecondsId;
  params[1].AsULong = 1;
  PERFECT_HASH_TABLE_CREATE_PARAMETERS parameters = {};
  parameters.SizeOfStruct = sizeof(parameters);
  parameters.NumberOfElements = 2;
  parameters.Params = params;
  PPERFECT_HASH_TABLE table = nullptr;
  HRESULT result = online_->Vtbl->CreateTableFromKeys(
      online_, PerfectHashChm01AlgorithmId,
      PerfectHashHashMultiplyShiftRFunctionId, PerfectHashAndMaskFunctionId,
      sizeof(ULONG), keys.size(), keys.data(), nullptr, &flags, &parameters,
      &table);
  PH_EXPECT_HRESULT(result, PH_E_SOLVE_TIMEOUT_EXPIRED);
  EXPECT_EQ(table, nullptr);
  if (table) {
    reinterpret_cast<PerfectHashTableShim *>(table)->Vtbl->Release(table);
  }
}

TEST_F(PerfectHashOnlineTests, CreateTableFromKeysReturnsUniqueIndexes) {
  // A complete solve must still share one runtime across the table and its
  // graphs when the factory no longer owns the global cache.
  classFactory_->Vtbl->Release(classFactory_);
  classFactory_ = nullptr;

  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  std::unordered_set<ULONG> seen;
  seen.reserve(keys.size());

  for (ULONG key : keys) {
    ULONG index = 0;
    HRESULT result = shim->Vtbl->Index(table, key, &index);
    ASSERT_GE(result, 0);
    EXPECT_TRUE(seen.insert(index).second);
  }

  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests, SkipGraphVerificationReturnsUsableTable) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId,
                          false, 0, nullptr, 0, false, false, true);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  std::unordered_set<ULONG> seen;
  seen.reserve(keys.size());

  for (ULONG key : keys) {
    ULONG index = 0;
    HRESULT result = shim->Vtbl->Index(table, key, &index);
    ASSERT_GE(result, 0);
    EXPECT_TRUE(seen.insert(index).second);
  }

  shim->Vtbl->Release(table);
}

bool HostHasNeon() {
#if defined(PH_WINDOWS) && defined(_M_ARM64)
  return IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE);
#elif defined(PH_LINUX) && defined(__AARCH64EL__) && defined(__ARM_NEON)
  return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#elif defined(PH_MAC) && defined(__AARCH64EL__) && defined(__ARM_NEON)
  return true;
#else
  return false;
#endif
}

TEST_F(PerfectHashOnlineTests, NeonHashAllKeysHandlesWidthsTailsAndFallback) {
  const bool hasNeon = HostHasNeon();
  const PERFECT_HASH_HASH_FUNCTION_ID hashes[] = {
#define NEON_TEST_HASH(Name) PerfectHashHash##Name##FunctionId,
      PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(NEON_TEST_HASH)
#undef NEON_TEST_HASH
  };
  for (auto hash : hashes) {
    for (bool assigned16 : {false, true}) {
      for (ULONG tail = 0; tail < 4; ++tail) {
        auto keys = MakePseudoRandomKeys(100 + tail, 0x31415926u);
        PERFECT_HASH_TABLE_CREATE_FLAGS createFlags = {};
        createFlags.HashAllKeysFirst = TRUE;
        createFlags.Quiet = TRUE;
        createFlags.DoNotTryUseHash16Impl = !assigned16;
        for (bool disableNeon : {false, true}) {
          SCOPED_TRACE(::testing::Message() << "hash " << hash << ", width "
              << (assigned16 ? 16 : 32) << ", tail " << tail
              << ", disableNeon " << disableNeon);
          createFlags.DoNotTryUseNeonHashFunction = disableNeon;
          PPERFECT_HASH_TABLE table = nullptr;
          ASSERT_GE(online_->Vtbl->CreateTableFromKeys(
              online_, PerfectHashChm01AlgorithmId, hash, PerfectHashAndMaskFunctionId,
              sizeof(ULONG), keys.size(), keys.data(), nullptr, &createFlags,
              nullptr, &table), 0);
          PH_ASSERT_NOT_NULL(table);
          auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
          PERFECT_HASH_TABLE_FLAGS flags = {};
          EXPECT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
          EXPECT_EQ(flags.AssignedElementSizeInBits << 3, assigned16 ? 16u : 32u);
          EXPECT_EQ(!!flags.UsedNeonHashFunction,
                    hasNeon && !disableNeon && IsGoodPerfectHashHashFunctionId(hash));
          std::unordered_set<ULONG> seen;
          for (ULONG key : keys) {
            ULONG index = 0;
            EXPECT_GE(shim->Vtbl->Index(table, key, &index), 0);
            EXPECT_TRUE(seen.insert(index).second);
          }
          shim->Vtbl->Release(table);
        }
      }
    }
  }
}

#if defined(PH_HAS_LLVM)
// Every solver graph hashes through the table's one hash JIT with its own
// seeds, at the context's default concurrency. The key counts leave tails
// for the 16-, 8- and 4-key routines and the scalar routine.
TEST_F(PerfectHashOnlineTests, HashJitHashAllKeysServesEveryGraphAndWidth) {
  const PERFECT_HASH_HASH_FUNCTION_ID hashes[] = {
#define HASH_JIT_TEST_HASH(Name) PerfectHashHash##Name##FunctionId,
      PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(HASH_JIT_TEST_HASH)
#undef HASH_JIT_TEST_HASH
  };
  for (auto hash : hashes) {
    for (bool assigned16 : {false, true}) {
      for (size_t count : {5000u, 5015u}) {
        SCOPED_TRACE(::testing::Message() << "hash " << hash << ", width "
            << (assigned16 ? 16 : 32) << ", keys " << count);
        auto keys = MakePseudoRandomKeys(count, 0x27182818u);
        PERFECT_HASH_TABLE_CREATE_FLAGS createFlags = {};
        createFlags.HashAllKeysFirst = TRUE;
        createFlags.TryUseJitHashFunction = TRUE;
        createFlags.Quiet = TRUE;
        createFlags.DoNotTryUseHash16Impl = !assigned16;
        PPERFECT_HASH_TABLE table = nullptr;
        ASSERT_GE(online_->Vtbl->CreateTableFromKeys(
            online_, PerfectHashChm01AlgorithmId, hash, PerfectHashAndMaskFunctionId,
            sizeof(ULONG), keys.size(), keys.data(), nullptr, &createFlags,
            nullptr, &table), 0);
        PH_ASSERT_NOT_NULL(table);
        auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
        PERFECT_HASH_TABLE_FLAGS flags = {};
        EXPECT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
        EXPECT_EQ(flags.AssignedElementSizeInBits << 3, assigned16 ? 16u : 32u);
        EXPECT_TRUE(flags.UsedJitHashFunction);
        EXPECT_FALSE(flags.UsedNeonHashFunction);
        std::unordered_set<ULONG> seen;
        for (ULONG key : keys) {
          ULONG index = 0;
          EXPECT_GE(shim->Vtbl->Index(table, key, &index), 0);
          EXPECT_TRUE(seen.insert(index).second);
        }
        shim->Vtbl->Release(table);
      }
    }
  }
}
#endif

#if defined(PH_HAS_LLVM)
// The interface's Bind methods return routines that share one set of seeds
// per table: every routine hashes with the seeds of the most recent Bind.
TEST_F(PerfectHashOnlineTests, HashJitBoundRoutinesHashWithTheLatestBoundSeeds) {
  auto keys = MakePseudoRandomKeys(256, 0x27182818u);
  const PERFECT_HASH_HASH_FUNCTION_ID kHashes[] = {
      PerfectHashHashMultiplyShiftRFunctionId,
      PerfectHashHashMultiplyShiftRXFunctionId,
      PerfectHashHashMulshrolate2RXFunctionId,
      PerfectHashHashMulshrolate4RXFunctionId,
      PerfectHashHashXorShiftMultiplyRXFunctionId,
      PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
  };
  // Include Seed3.Byte1 = 31, 32, and 0 (verifying & 31u masking across scalar
  // and vector LLVM bound routines) as well as Seed3.Byte2/Byte3 = 32 vs 0.
  ULONG seed_sets[5][MAX_NUMBER_OF_SEEDS] = {
      {0x9E3779B1u, 0x85EBCA77u, 0x000B071Fu, 0xD445A349u, 0x85BC199Du},
      {0x9E3779B1u, 0x85EBCA77u, 0x000B0720u, 0xD445A349u, 0x85BC199Du},
      {0x9E3779B1u, 0x85EBCA77u, 0x000B0700u, 0xD445A349u, 0x85BC199Du},
      {0xC2B2AE3Du, 0x27D4EB2Fu, 0x00202010u, 0xE7DD8DA3u, 0xA1BE901Bu},
      {0xC2B2AE3Du, 0x27D4EB2Fu, 0x00000010u, 0xE7DD8DA3u, 0xA1BE901Bu},
  };

  for (auto hash_id : kHashes) {
    for (bool use_hash16 : {false, true}) {
      PERFECT_HASH_TABLE_CREATE_FLAGS createFlags = {};
      createFlags.NoFileIo = TRUE;
      createFlags.HashAllKeysFirst = TRUE;
      createFlags.TryUseJitHashFunction = TRUE;
      createFlags.Quiet = TRUE;
      createFlags.DoNotTryUseHash16Impl = use_hash16 ? FALSE : TRUE;
      PPERFECT_HASH_TABLE table = nullptr;
      ASSERT_GE(online_->Vtbl->CreateTableFromKeys(
                    online_, PerfectHashChm01AlgorithmId, hash_id,
                    PerfectHashAndMaskFunctionId, sizeof(ULONG), keys.size(),
                    keys.data(), nullptr, &createFlags, nullptr, &table),
                0);
      PH_ASSERT_NOT_NULL(table);
      auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
      PPERFECT_HASH_TABLE_HASH_JIT_INTERFACE jit = nullptr;
      HRESULT result = shim->Vtbl->QueryInterface(
          table,
#ifdef PH_WINDOWS
          IID_PERFECT_HASH_TABLE_HASH_JIT_INTERFACE,
#else
          &IID_PERFECT_HASH_TABLE_HASH_JIT_INTERFACE,
#endif
          reinterpret_cast<void **>(&jit));
      PH_ASSERT_SUCCEEDED(result);
      PH_ASSERT_NOT_NULL(jit);

      if (!use_hash16) {
        const ULONG mask32 = 0x1FFFFu;
        PPERFECT_HASH_SEEDED_HASH_EX_BOUND hashEx = nullptr;
        PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X4 hashEx32x4 = nullptr;
        PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X8 hashEx32x8 = nullptr;
        PPERFECT_HASH_SEEDED_HASH_EX_BOUND32X16 hashEx32x16 = nullptr;
        std::vector<ULONGLONG> results_by_set[5];

        for (size_t s = 0; s < 5; ++s) {
          auto &bound = seed_sets[s];
          // Rebinding the scalar routine alone after initial vector bind must
          // redirect all 4-, 8-, and 16-lane batch routines as well.
          if (s == 0) {
            ASSERT_GE(jit->Vtbl->BindHashEx32x4(jit, bound, mask32, &hashEx32x4),
                      0);
            ASSERT_GE(jit->Vtbl->BindHashEx32x8(jit, bound, mask32, &hashEx32x8),
                      0);
            const HRESULT bind16_hr =
                jit->Vtbl->BindHashEx32x16(jit, bound, mask32, &hashEx32x16);
            ASSERT_TRUE(bind16_hr >= 0 || bind16_hr == PH_E_NOT_IMPLEMENTED);
            if (bind16_hr >= 0) {
              ASSERT_NE(hashEx32x16, nullptr);
            } else {
              EXPECT_EQ(hashEx32x16, nullptr);
            }
          }
          ASSERT_GE(jit->Vtbl->BindHashEx(jit, bound, mask32, &hashEx), 0);
          ASSERT_NE(hashEx, nullptr);
          ASSERT_NE(hashEx32x4, nullptr);
          ASSERT_NE(hashEx32x8, nullptr);

          results_by_set[s].resize(32);
          for (size_t i = 0; i < 32; i += 16) {
            ULONGLONG pairs4[4] = {};
            ULONGLONG pairs8[16] = {};
            ULONGLONG pairs16[16] = {};
            hashEx32x4(&keys[i], pairs4);
            hashEx32x8(&keys[i], &pairs8[0]);
            hashEx32x8(&keys[i + 8], &pairs8[8]);
            if (hashEx32x16) {
              hashEx32x16(&keys[i], pairs16);
            }
            for (size_t lane = 0; lane < 16; ++lane) {
              const ULONGLONG expected =
                  shim->Vtbl->SeededHashEx(keys[i + lane], bound, mask32);
              EXPECT_EQ(hashEx(keys[i + lane]), expected)
                  << "hash=" << hash_id << " set=" << s << " lane=" << lane;
              EXPECT_EQ(pairs8[lane], expected)
                  << "hash=" << hash_id << " set=" << s << " lane=" << lane;
              if (hashEx32x16) {
                EXPECT_EQ(pairs16[lane], expected)
                    << "hash=" << hash_id << " set=" << s << " lane=" << lane;
              }
              if (lane < 4) {
                EXPECT_EQ(pairs4[lane], expected)
                    << "hash=" << hash_id << " set=" << s << " lane=" << lane;
              }
              results_by_set[s][i + lane] =
                  hashEx32x16 ? pairs16[lane] : pairs8[lane];
            }
          }
        }
        EXPECT_EQ(results_by_set[1], results_by_set[2])
            << "Byte1=32 must match Byte1=0 for hash=" << hash_id;
        EXPECT_EQ(results_by_set[3], results_by_set[4])
            << "Byte2/3=32 must match Byte2/3=0 for hash=" << hash_id;
      } else {
        const USHORT mask16 = 0x7FFFu;
        PPERFECT_HASH_SEEDED_HASH16_EX_BOUND hash16Ex = nullptr;
        PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X4 hash16Ex32x4 = nullptr;
        PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X8 hash16Ex32x8 = nullptr;
        PPERFECT_HASH_SEEDED_HASH16_EX_BOUND32X16 hash16Ex32x16 = nullptr;
        std::vector<ULONG> results_by_set[5];

        for (size_t s = 0; s < 5; ++s) {
          auto &bound = seed_sets[s];
          if (s == 0) {
            ASSERT_GE(
                jit->Vtbl->BindHash16Ex32x4(jit, bound, mask16, &hash16Ex32x4),
                0);
            ASSERT_GE(
                jit->Vtbl->BindHash16Ex32x8(jit, bound, mask16, &hash16Ex32x8),
                0);
            const HRESULT bind16_hr = jit->Vtbl->BindHash16Ex32x16(
                jit, bound, mask16, &hash16Ex32x16);
            ASSERT_TRUE(bind16_hr >= 0 || bind16_hr == PH_E_NOT_IMPLEMENTED);
            if (bind16_hr >= 0) {
              ASSERT_NE(hash16Ex32x16, nullptr);
            } else {
              EXPECT_EQ(hash16Ex32x16, nullptr);
            }
          }
          ASSERT_GE(jit->Vtbl->BindHash16Ex(jit, bound, mask16, &hash16Ex), 0);
          ASSERT_NE(hash16Ex, nullptr);
          ASSERT_NE(hash16Ex32x4, nullptr);
          ASSERT_NE(hash16Ex32x8, nullptr);

          results_by_set[s].resize(32);
          for (size_t i = 0; i < 32; i += 16) {
            ULONG pairs4[4] = {};
            ULONG pairs8[16] = {};
            ULONG pairs16[16] = {};
            hash16Ex32x4(&keys[i], pairs4);
            hash16Ex32x8(&keys[i], &pairs8[0]);
            hash16Ex32x8(&keys[i + 8], &pairs8[8]);
            if (hash16Ex32x16) {
              hash16Ex32x16(&keys[i], pairs16);
            }
            for (size_t lane = 0; lane < 16; ++lane) {
              const ULONG expected =
                  shim->Vtbl->SeededHash16Ex(keys[i + lane], bound, mask16);
              EXPECT_EQ(hash16Ex(keys[i + lane]), expected)
                  << "hash16=" << hash_id << " set=" << s << " lane=" << lane;
              EXPECT_EQ(pairs8[lane], expected)
                  << "hash16=" << hash_id << " set=" << s << " lane=" << lane;
              if (hash16Ex32x16) {
                EXPECT_EQ(pairs16[lane], expected)
                    << "hash16=" << hash_id << " set=" << s << " lane=" << lane;
              }
              if (lane < 4) {
                EXPECT_EQ(pairs4[lane], expected)
                    << "hash16=" << hash_id << " set=" << s << " lane=" << lane;
              }
              results_by_set[s][i + lane] =
                  hash16Ex32x16 ? pairs16[lane] : pairs8[lane];
            }
          }
        }
        EXPECT_EQ(results_by_set[1], results_by_set[2])
            << "Byte1=32 must match Byte1=0 for hash16=" << hash_id;
        EXPECT_EQ(results_by_set[3], results_by_set[4])
            << "Byte2/3=32 must match Byte2/3=0 for hash16=" << hash_id;
      }

      jit->Vtbl->Release(jit);
      shim->Vtbl->Release(table);
    }
  }
}
#endif

TEST_F(PerfectHashOnlineTests, CreateTableFromUnsortedKeysReturnsUniqueIndexes) {
  const std::vector<ULONG> keys = {
      37, 13, 1, 53, 7, 19, 41, 3, 47, 11, 29, 23, 5, 31, 17, 43,
  };

  PERFECT_HASH_TABLE_CREATE_FLAGS tableFlags = {0};
  tableFlags.NoFileIo = TRUE;
  tableFlags.Quiet = TRUE;
  tableFlags.DoNotTryUseHash16Impl = TRUE;

  PPERFECT_HASH_TABLE table = nullptr;
  HRESULT result = PerfectHashOnlineCreateTableFromUnsortedKeys(
      online_,
      PerfectHashChm01AlgorithmId,
      PerfectHashHashMultiplyShiftRFunctionId,
      PerfectHashAndMaskFunctionId,
      sizeof(ULONG),
      static_cast<ULONGLONG>(keys.size()),
      const_cast<ULONG *>(keys.data()),
      nullptr,
      &tableFlags,
      nullptr,
      &table);
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(table);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  std::unordered_set<ULONG> seen;
  seen.reserve(keys.size());

  for (ULONG key : keys) {
    ULONG index = 0;
    result = shim->Vtbl->Index(table, key, &index);
    ASSERT_GE(result, 0);
    EXPECT_TRUE(seen.insert(index).second);
  }

  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests, Assigned16Boundary32767Vs32768Keys) {
  const PERFECT_HASH_HASH_FUNCTION_ID hashFunctionId =
      PerfectHashHashMultiplyShiftRFunctionId;
  const auto keys32767 = MakePseudoRandomKeys(32767, 0xA5A5A5A5u);
  const auto keys32768 = MakePseudoRandomKeys(32768, 0x5A5A5A5Au);

  PPERFECT_HASH_TABLE table32767 = CreateTableFromKeys(
      keys32767,
      hashFunctionId,
      true,
      3,
      nullptr,
      20);
  ASSERT_NE(table32767, nullptr);

  auto *shim32767 = reinterpret_cast<PerfectHashTableShim *>(table32767);
  PERFECT_HASH_TABLE_FLAGS flags32767 = {0};
  ASSERT_GE(shim32767->Vtbl->GetFlags(table32767, sizeof(flags32767), &flags32767), 0);
  EXPECT_EQ(flags32767.AssignedElementSizeInBits << 3, 16u);
  EXPECT_EQ(shim32767->Vtbl->SlowIndex, nullptr);
  shim32767->Vtbl->Release(table32767);

  PPERFECT_HASH_TABLE table32768 = CreateTableFromKeys(
      keys32768,
      hashFunctionId,
      true,
      3,
      nullptr,
      20);
  ASSERT_NE(table32768, nullptr);

  auto *shim32768 = reinterpret_cast<PerfectHashTableShim *>(table32768);
  PERFECT_HASH_TABLE_FLAGS flags32768 = {0};
  ASSERT_GE(shim32768->Vtbl->GetFlags(table32768, sizeof(flags32768), &flags32768), 0);
  EXPECT_EQ(flags32768.AssignedElementSizeInBits << 3, 32u);
  EXPECT_NE(shim32768->Vtbl->SlowIndex, nullptr);
  shim32768->Vtbl->Release(table32768);
}

TEST_F(PerfectHashOnlineTests, Assigned16RequiresGraphImpl3AndOptIn) {
  const PERFECT_HASH_HASH_FUNCTION_ID hashFunctionId =
      PerfectHashHashMultiplyShiftRFunctionId;
  const auto keys = MakePseudoRandomKeys(2048, 0xDEADBEEFu);

  PPERFECT_HASH_TABLE tableGraphImpl3 = CreateTableFromKeys(
      keys,
      hashFunctionId,
      true,
      3,
      nullptr,
      20);
  ASSERT_NE(tableGraphImpl3, nullptr);

  auto *shimGraphImpl3 = reinterpret_cast<PerfectHashTableShim *>(tableGraphImpl3);
  PERFECT_HASH_TABLE_FLAGS flagsGraphImpl3 = {0};
  ASSERT_GE(
      shimGraphImpl3->Vtbl->GetFlags(
          tableGraphImpl3,
          sizeof(flagsGraphImpl3),
          &flagsGraphImpl3),
      0);
  EXPECT_EQ(flagsGraphImpl3.AssignedElementSizeInBits << 3, 16u);
  EXPECT_EQ(shimGraphImpl3->Vtbl->SlowIndex, nullptr);
  shimGraphImpl3->Vtbl->Release(tableGraphImpl3);

  PPERFECT_HASH_TABLE tableOptOut = CreateTableFromKeys(
      keys,
      hashFunctionId,
      false,
      3,
      nullptr,
      20);
  ASSERT_NE(tableOptOut, nullptr);

  auto *shimOptOut = reinterpret_cast<PerfectHashTableShim *>(tableOptOut);
  PERFECT_HASH_TABLE_FLAGS flagsOptOut = {0};
  ASSERT_GE(shimOptOut->Vtbl->GetFlags(tableOptOut, sizeof(flagsOptOut), &flagsOptOut), 0);
  EXPECT_EQ(flagsOptOut.AssignedElementSizeInBits << 3, 32u);
  EXPECT_NE(shimOptOut->Vtbl->SlowIndex, nullptr);
  shimOptOut->Vtbl->Release(tableOptOut);

  PPERFECT_HASH_TABLE tableGraphImpl2 = CreateTableFromKeys(
      keys,
      hashFunctionId,
      true,
      2,
      nullptr,
      20);
  ASSERT_NE(tableGraphImpl2, nullptr);

  auto *shimGraphImpl2 = reinterpret_cast<PerfectHashTableShim *>(tableGraphImpl2);
  PERFECT_HASH_TABLE_FLAGS flagsGraphImpl2 = {0};
  ASSERT_GE(
      shimGraphImpl2->Vtbl->GetFlags(
          tableGraphImpl2,
          sizeof(flagsGraphImpl2),
          &flagsGraphImpl2),
      0);
  EXPECT_EQ(flagsGraphImpl2.AssignedElementSizeInBits << 3, 32u);
  EXPECT_NE(shimGraphImpl2->Vtbl->SlowIndex, nullptr);
  shimGraphImpl2->Vtbl->Release(tableGraphImpl2);
}

#if defined(PH_HAS_RAWDOG_JIT)
#if defined(PH_HAS_LLVM)
TEST_F(PerfectHashOnlineTests, HeldJitInterfaceFollowsBackendRecompile) {
  const std::vector<ULONG> keys = {1, 3, 5, 7, 11, 13, 17, 19};
  auto *table = CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);
  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ULONG expected[2] = {};
  ASSERT_GE(shim->Vtbl->Index(table, keys[0], &expected[0]), 0);
  ASSERT_GE(shim->Vtbl->Index(table, keys[1], &expected[1]), 0);

  PERFECT_HASH_TABLE_COMPILE_FLAGS flags = {};
  flags.Jit = TRUE;
  flags.JitBackendRawDog = TRUE;
  ASSERT_GE(online_->Vtbl->CompileTable(online_, table, &flags), 0);
#ifdef PH_WINDOWS
  const auto &jitId = IID_PERFECT_HASH_TABLE_JIT_INTERFACE;
  const auto &unknownId = IID_PERFECT_HASH_IUNKNOWN;
#else
  const auto *jitId = &IID_PERFECT_HASH_TABLE_JIT_INTERFACE;
  const auto *unknownId = &IID_PERFECT_HASH_IUNKNOWN;
#endif
  PPERFECT_HASH_TABLE_JIT_INTERFACE held = nullptr;
  ASSERT_GE(shim->Vtbl->QueryInterface(table, jitId,
                                      reinterpret_cast<void **>(&held)), 0);
  PH_ASSERT_NOT_NULL(held);

  // Both backends replace the table's QueryInterface slot. Call it through
  // the same IUnknown before and after recompilation.
  PIUNKNOWN unknown = nullptr;
  ASSERT_GE(held->Vtbl->QueryInterface(held, unknownId,
                                      reinterpret_cast<void **>(&unknown)), 0);
  PH_ASSERT_NOT_NULL(unknown);
  ASSERT_EQ(static_cast<void *>(unknown), static_cast<void *>(table));
  auto checkIdentity = [&]() {
    PPERFECT_HASH_TABLE_JIT_INTERFACE current = nullptr;
    ASSERT_GE(unknown->Vtbl->QueryInterface(
                  unknown, jitId, reinterpret_cast<void **>(&current)), 0);
    PH_ASSERT_NOT_NULL(current);
    EXPECT_EQ(current, held);
    current->Vtbl->Release(current);
  };
  checkIdentity();

  flags.JitBackendRawDog = FALSE;
  flags.JitBackendLlvm = TRUE;
  flags.JitIndex32x2 = TRUE;
  ASSERT_GE(online_->Vtbl->CompileTable(online_, table, &flags), 0);
  PERFECT_HASH_TABLE_JIT_INFO info = {};
  ASSERT_GE(held->Vtbl->GetInfo(held, &info), 0);
  ASSERT_TRUE(info.Flags.BackendLlvm);
  ASSERT_TRUE(info.Flags.Index32x2Compiled);
  checkIdentity();
  unknown->Vtbl->Release(unknown);

  // This table has only 32-bit keys. The failed request leaves the LLVM x2
  // binding intact. The held interface owns its reference to the table.
  flags.JitIndex64 = TRUE;
  ASSERT_EQ(online_->Vtbl->CompileTable(online_, table, &flags), PH_E_NOT_IMPLEMENTED);
  shim->Vtbl->Release(table);
  ULONG actual[2] = {};
  ASSERT_GE(held->Vtbl->Index32x2(held, keys[0], keys[1], &actual[0], &actual[1]), 0);
  EXPECT_EQ(actual[0], expected[0]);
  EXPECT_EQ(actual[1], expected[1]);
  held->Vtbl->Release(held);
}
#endif

#if defined(_M_ARM64) || defined(__aarch64__)
TEST_F(PerfectHashOnlineTests, RawDogMulshrolate4RXIndex32x8NeonAndScalarFallback) {
  const bool has_neon = HostHasNeon();
  const auto keys = MakePseudoRandomKeys(64);
  const std::vector<uint32_t> queries(keys.begin(), keys.end());
  // A zero user byte keeps the random seed byte. Supply 0x20 so the
  // solver's five-bit mask fixes that vertex's rotation at zero.
  const struct {
    bool assigned16;
    ULONG seed3;
  } fixtures[] = {
      {false, 0x011f2019u}, {false, 0x01201f19u},
      {true,  0x011f2019u}, {true,  0x01201f19u},
  };
  for (const auto &[assigned16, seed3] : fixtures) {
    SCOPED_TRACE(assigned16);
    SCOPED_TRACE(seed3);
    const std::vector<ULONG> seeds = {
        0x50c187fdu, 0x66b2bc5bu, seed3, 0x448aaa9fu, 0x10f1bc81u,
    };
    auto *table = CreateTableFromKeys(keys, PerfectHashHashMulshrolate4RXFunctionId,
                                      assigned16, 3, &seeds);
    ASSERT_NE(table, nullptr);
    auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
    const auto release = [shim](PPERFECT_HASH_TABLE t) { shim->Vtbl->Release(t); };
    std::unique_ptr<PERFECT_HASH_TABLE, decltype(release)> owner(table, release);
    PH_ONLINE_JIT_TABLE wrapper = {table};
    PH_ONLINE_JIT_TABLE_INFO table_info = {};
    ASSERT_GE(PhOnlineJitGetTableInfo(&wrapper, &table_info), 0);
    ASSERT_EQ(table_info.AssignedElementSizeInBytes, assigned16 ? 2u : 4u);
    ASSERT_EQ(table_info.Seed3, seed3 & 0x1f1f1f1fu);
    std::vector<uint32_t> expected(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      ASSERT_GE(PhOnlineJitIndex32(&wrapper, queries[i], &expected[i]), 0);
    }

    for (auto cap : {PerfectHashJitMaxIsaAuto, PerfectHashJitMaxIsaNeon,
                     PerfectHashJitMaxIsaSve, PerfectHashJitMaxIsaSve2,
                     PerfectHashJitMaxIsaAvx}) {
      SCOPED_TRACE(cap);
      const bool use_neon = has_neon && cap != PerfectHashJitMaxIsaAvx;
      for (bool require_vector : {false, true}) {
        SCOPED_TRACE(require_vector);
        PERFECT_HASH_TABLE_COMPILE_FLAGS flags = {};
        flags.Jit = TRUE;
        flags.JitBackendRawDog = TRUE;
        flags.JitMaxIsa = cap;
        flags.JitRequireRequestedWidth = TRUE;
        flags.JitIndex32x8 = !require_vector;
        flags.JitVectorIndex32x8 = require_vector;
        HRESULT result = online_->Vtbl->CompileTable(online_, table, &flags);
        if (require_vector && !use_neon) {
          ASSERT_EQ(result, PH_E_NOT_IMPLEMENTED);
          continue;
        }
        ASSERT_GE(result, 0);
        PPERFECT_HASH_TABLE_JIT_INTERFACE jit = nullptr;
        result = shim->Vtbl->QueryInterface(
            table,
#ifdef PH_WINDOWS
            IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
            &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
            reinterpret_cast<void **>(&jit));
        PH_ASSERT_SUCCEEDED(result);
        PH_ASSERT_NOT_NULL(jit);
        PERFECT_HASH_TABLE_JIT_INFO info = {};
        result = jit->Vtbl->GetInfo(jit, &info);
        jit->Vtbl->Release(jit);
        PH_ASSERT_SUCCEEDED(result);
        EXPECT_TRUE(info.Flags.BackendRawDog);
        EXPECT_TRUE(info.Flags.Index32x8Compiled);
        EXPECT_EQ(!!info.Flags.Index32x8Vector, use_neon);
        if (use_neon) {
          EXPECT_EQ(info.JitMaxIsa, PerfectHashJitMaxIsaNeon);
          EXPECT_STREQ(info.TargetFeatures, "neon");
        }
        std::vector<uint32_t> actual(keys.size());
        for (size_t i = 0; i < keys.size(); i += 8) {
          ASSERT_GE(PhOnlineJitIndex32x8(&wrapper, &queries[i], &actual[i]), 0);
        }
        EXPECT_EQ(actual, expected);
      }
    }
  }
}

TEST_F(PerfectHashOnlineTests, FailedRawDogVectorCompilePreservesBatchIndex) {
  const std::vector<ULONG> keys = {1, 3, 5, 7, 11, 13, 17, 19};
  auto *table = CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);
  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ULONG expected[4] = {};
  for (size_t i = 0; i < 4; ++i) {
    ASSERT_GE(shim->Vtbl->Index(table, keys[i], &expected[i]), 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS flags = {};
  flags.Jit = TRUE;
  flags.JitBackendRawDog = TRUE;
  flags.JitIndex32x4 = TRUE;
  ASSERT_GE(online_->Vtbl->CompileTable(online_, table, &flags), 0);

  // RawDog now emits a native ARM64 NEON x4 vector kernel when NEON is allowed.
  // An incompatible ISA cap still fails vector compilation and preserves the
  // previously compiled batch binding.
  flags.JitVectorIndex32x4 = TRUE;
  if (HostHasNeon()) {
    ASSERT_GE(online_->Vtbl->CompileTable(online_, table, &flags), 0);
  }
  flags.JitMaxIsa = PerfectHashJitMaxIsaAvx2;
  ASSERT_EQ(online_->Vtbl->CompileTable(online_, table, &flags), PH_E_NOT_IMPLEMENTED);
  PERFECT_HASH_TABLE_FLAGS table_flags = {};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(table_flags), &table_flags), 0);
  ASSERT_TRUE(table_flags.JitEnabled);
  PPERFECT_HASH_TABLE_JIT_INTERFACE jit = nullptr;
  HRESULT result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jit));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jit);
  ULONG actual[4] = {};
  ASSERT_GE(jit->Vtbl->Index32x4(jit, keys[0], keys[1], keys[2], keys[3],
                                  &actual[0], &actual[1], &actual[2], &actual[3]), 0);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(actual[i], expected[i]);
  }
  jit->Vtbl->Release(jit);
#if defined(PH_HAS_LLVM)
  // With the default COM flags, LLVM can still install a usable scalar
  // index when the requested ISA cap precludes its x16 routine.
  flags = {};
  flags.Jit = TRUE;
  flags.JitBackendLlvm = TRUE;
  flags.JitIndex32x16 = TRUE;
  flags.JitMaxIsa = PerfectHashJitMaxIsaAvx2;
  ASSERT_GE(online_->Vtbl->CompileTable(online_, table, &flags), 0);
  ASSERT_GE(shim->Vtbl->Index(table, keys[0], &actual[0]), 0);
  EXPECT_EQ(actual[0], expected[0]);
#endif
  shim->Vtbl->Release(table);
}
#endif

TEST_F(PerfectHashOnlineTests, RawDogJitIndexMatchesSlowIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ASSERT_NE(shim->Vtbl->SlowIndex, nullptr);

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog MultiplyShiftR unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  for (ULONG key : keys) {
    ULONG slowIndex = 0;
    ULONG jitIndex = 0;

    result = shim->Vtbl->SlowIndex(table, key, &slowIndex);
    ASSERT_GE(result, 0);

    result = shim->Vtbl->Index(table, key, &jitIndex);
    ASSERT_GE(result, 0);

    EXPECT_EQ(slowIndex, jitIndex);
  }

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  PERFECT_HASH_TABLE_JIT_INFO info = {0};
  result = jitInterface->Vtbl->GetInfo(jitInterface, &info);
  PH_ASSERT_SUCCEEDED(result);
  EXPECT_TRUE(info.Flags.BackendRawDog);

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests, RawDogJitXorShiftMultiplyRXMatchesSlowIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashXorShiftMultiplyRXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ASSERT_NE(shim->Vtbl->SlowIndex, nullptr);

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog XorShiftMultiplyRX unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  for (ULONG key : keys) {
    ULONG slowIndex = 0;
    ULONG jitIndex = 0;

    result = shim->Vtbl->SlowIndex(table, key, &slowIndex);
    ASSERT_GE(result, 0);

    result = shim->Vtbl->Index(table, key, &jitIndex);
    ASSERT_GE(result, 0);

    EXPECT_EQ(slowIndex, jitIndex);
  }

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  PERFECT_HASH_TABLE_JIT_INFO info = {0};
  result = jitInterface->Vtbl->GetInfo(jitInterface, &info);
  PH_ASSERT_SUCCEEDED(result);
  EXPECT_TRUE(info.Flags.BackendRawDog);

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests, RawDogJitMulshrolate2RXMatchesSlowIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMulshrolate2RXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ASSERT_NE(shim->Vtbl->SlowIndex, nullptr);

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Mulshrolate2RX unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  for (ULONG key : keys) {
    ULONG slowIndex = 0;
    ULONG jitIndex = 0;

    result = shim->Vtbl->SlowIndex(table, key, &slowIndex);
    ASSERT_GE(result, 0);

    result = shim->Vtbl->Index(table, key, &jitIndex);
    ASSERT_GE(result, 0);

    EXPECT_EQ(slowIndex, jitIndex);
  }

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  PERFECT_HASH_TABLE_JIT_INFO info = {0};
  result = jitInterface->Vtbl->GetInfo(jitInterface, &info);
  PH_ASSERT_SUCCEEDED(result);
  EXPECT_TRUE(info.Flags.BackendRawDog);

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitXorShiftMultiplyRXIndex32x4MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashXorShiftMultiplyRXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x4 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x4 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 4) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;

    result = jitInterface->Vtbl->Index32x4(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitXorShiftMultiplyRXIndex32x8MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashXorShiftMultiplyRXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRIndex32x4MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x4 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x4 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 4) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;

    result = jitInterface->Vtbl->Index32x4(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRIndex32x8MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRIndex32x16MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 16) {
    ULONG index[16] = {};

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &index[0],
                                            &index[1],
                                            &index[2],
                                            &index[3],
                                            &index[4],
                                            &index[5],
                                            &index[6],
                                            &index[7],
                                            &index[8],
                                            &index[9],
                                            &index[10],
                                            &index[11],
                                            &index[12],
                                            &index[13],
                                            &index[14],
                                            &index[15]);
    PH_ASSERT_SUCCEEDED(result);

    for (size_t lane = 0; lane < 16; ++lane) {
      EXPECT_EQ(expected[i + lane], index[lane]);
    }
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRXIndex32x4MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x4 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x4 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 4) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;

    result = jitInterface->Vtbl->Index32x4(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRXIndex32x8MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRXIndex32x16MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 16) {
    ULONG index[16] = {};

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &index[0],
                                            &index[1],
                                            &index[2],
                                            &index[3],
                                            &index[4],
                                            &index[5],
                                            &index[6],
                                            &index[7],
                                            &index[8],
                                            &index[9],
                                            &index[10],
                                            &index[11],
                                            &index[12],
                                            &index[13],
                                            &index[14],
                                            &index[15]);
    PH_ASSERT_SUCCEEDED(result);

    for (size_t lane = 0; lane < 16; ++lane) {
      EXPECT_EQ(expected[i + lane], index[lane]);
    }
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRIndex32x4Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  const std::string seedsPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.MultiplyShiftR.seeds";
  std::vector<ULONG> keys;
  std::vector<ULONG> seeds;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }
  if (!LoadSeedsFromFile(seedsPath, &seeds) || seeds.size() < 3) {
    GTEST_SKIP() << "Seeds file unavailable: " << seedsPath;
  }

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyShiftRFunctionId, true, 3, &seeds);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x4 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x4 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 4);
  for (size_t i = 0; i < limit; i += 4) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;

    result = jitInterface->Vtbl->Index32x4(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRIndex32x8Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  const std::string seedsPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.MultiplyShiftR.seeds";
  std::vector<ULONG> keys;
  std::vector<ULONG> seeds;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }
  if (!LoadSeedsFromFile(seedsPath, &seeds) || seeds.size() < 3) {
    GTEST_SKIP() << "Seeds file unavailable: " << seedsPath;
  }

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyShiftRFunctionId, true, 3, &seeds);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 8);
  for (size_t i = 0; i < limit; i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRIndex32x16Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  const std::string seedsPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.MultiplyShiftR.seeds";
  std::vector<ULONG> keys;
  std::vector<ULONG> seeds;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }
  if (!LoadSeedsFromFile(seedsPath, &seeds) || seeds.size() < 3) {
    GTEST_SKIP() << "Seeds file unavailable: " << seedsPath;
  }

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyShiftRFunctionId, true, 3, &seeds);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 16);
  for (size_t i = 0; i < limit; i += 16) {
    ULONG index[16] = {};

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &index[0],
                                            &index[1],
                                            &index[2],
                                            &index[3],
                                            &index[4],
                                            &index[5],
                                            &index[6],
                                            &index[7],
                                            &index[8],
                                            &index[9],
                                            &index[10],
                                            &index[11],
                                            &index[12],
                                            &index[13],
                                            &index[14],
                                            &index[15]);
    PH_ASSERT_SUCCEEDED(result);

    for (size_t lane = 0; lane < 16; ++lane) {
      EXPECT_EQ(expected[i + lane], index[lane]);
    }
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRXIndex32x4Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  const std::string seedsPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.MultiplyShiftRX.seeds";
  std::vector<ULONG> keys;
  std::vector<ULONG> seeds;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }
  if (!LoadSeedsFromFile(seedsPath, &seeds) || seeds.size() < 3) {
    GTEST_SKIP() << "Seeds file unavailable: " << seedsPath;
  }

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyShiftRXFunctionId, true, 3, &seeds);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x4 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x4 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 4);
  for (size_t i = 0; i < limit; i += 4) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;

    result = jitInterface->Vtbl->Index32x4(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRXIndex32x8Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  const std::string seedsPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.MultiplyShiftRX.seeds";
  std::vector<ULONG> keys;
  std::vector<ULONG> seeds;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }
  if (!LoadSeedsFromFile(seedsPath, &seeds) || seeds.size() < 3) {
    GTEST_SKIP() << "Seeds file unavailable: " << seedsPath;
  }

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyShiftRXFunctionId, true, 3, &seeds);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 8);
  for (size_t i = 0; i < limit; i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyShiftRXIndex32x16Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  const std::string seedsPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.MultiplyShiftRX.seeds";
  std::vector<ULONG> keys;
  std::vector<ULONG> seeds;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }
  if (!LoadSeedsFromFile(seedsPath, &seeds) || seeds.size() < 3) {
    GTEST_SKIP() << "Seeds file unavailable: " << seedsPath;
  }

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyShiftRXFunctionId, true, 3, &seeds);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 16);
  for (size_t i = 0; i < limit; i += 16) {
    ULONG index[16] = {};

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &index[0],
                                            &index[1],
                                            &index[2],
                                            &index[3],
                                            &index[4],
                                            &index[5],
                                            &index[6],
                                            &index[7],
                                            &index[8],
                                            &index[9],
                                            &index[10],
                                            &index[11],
                                            &index[12],
                                            &index[13],
                                            &index[14],
                                            &index[15]);
    PH_ASSERT_SUCCEEDED(result);

    for (size_t lane = 0; lane < 16; ++lane) {
      EXPECT_EQ(expected[i + lane], index[lane]);
    }
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMulshrolate2RXIndex32x8Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  const std::string seedsPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.Mulshrolate2RX.seeds";
  std::vector<ULONG> keys;
  std::vector<ULONG> seeds;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }
  if (!LoadSeedsFromFile(seedsPath, &seeds) || seeds.size() < 3) {
    GTEST_SKIP() << "Seeds file unavailable: " << seedsPath;
  }

  ScopedEnvVar rawdogVectorVersion("PH_RAWDOG_VECTOR_VERSION", "4");
  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMulshrolate2RXFunctionId, true, 3, &seeds);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 8);
  for (size_t i = 0; i < limit; i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMulshrolate2RXIndex32x16Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  const std::string seedsPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.Mulshrolate2RX.seeds";
  std::vector<ULONG> keys;
  std::vector<ULONG> seeds;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }
  if (!LoadSeedsFromFile(seedsPath, &seeds) || seeds.size() < 3) {
    GTEST_SKIP() << "Seeds file unavailable: " << seedsPath;
  }

  ScopedEnvVar rawdogVectorVersion("PH_RAWDOG_VECTOR_VERSION", "4");
  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMulshrolate2RXFunctionId, true, 3, &seeds);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 16);
  for (size_t i = 0; i < limit; i += 16) {
    ULONG index[16] = {};

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &index[0],
                                            &index[1],
                                            &index[2],
                                            &index[3],
                                            &index[4],
                                            &index[5],
                                            &index[6],
                                            &index[7],
                                            &index[8],
                                            &index[9],
                                            &index[10],
                                            &index[11],
                                            &index[12],
                                            &index[13],
                                            &index[14],
                                            &index[15]);
    PH_ASSERT_SUCCEEDED(result);

    for (size_t lane = 0; lane < 16; ++lane) {
      EXPECT_EQ(expected[i + lane], index[lane]);
    }
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyXorShiftMultiplyRXIndex32x8Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  std::vector<ULONG> keys;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }

  ScopedEnvVar rawdogVectorVersion("PH_RAWDOG_VECTOR_VERSION", "4");
  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId, true, 3);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 8);
  for (size_t i = 0; i < limit; i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyXorShiftMultiplyRXIndex32x16Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  std::vector<ULONG> keys;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }

  ScopedEnvVar rawdogVectorVersion("PH_RAWDOG_VECTOR_VERSION", "4");
  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId, true, 3);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 16);
  for (size_t i = 0; i < limit; i += 16) {
    ULONG index[16] = {};

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &index[0],
                                            &index[1],
                                            &index[2],
                                            &index[3],
                                            &index[4],
                                            &index[5],
                                            &index[6],
                                            &index[7],
                                            &index[8],
                                            &index[9],
                                            &index[10],
                                            &index[11],
                                            &index[12],
                                            &index[13],
                                            &index[14],
                                            &index[15]);
    PH_ASSERT_SUCCEEDED(result);

    for (size_t lane = 0; lane < 16; ++lane) {
      EXPECT_EQ(expected[i + lane], index[lane]);
    }
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMulshrolate4RXIndex32x8Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  const std::string seedsPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.Mulshrolate4RX.seeds";
  std::vector<ULONG> keys;
  std::vector<ULONG> seeds;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }
  if (!LoadSeedsFromFile(seedsPath, &seeds) || seeds.size() < 5) {
    GTEST_SKIP() << "Seeds file unavailable: " << seedsPath;
  }

  ScopedEnvVar rawdogVectorVersion("PH_RAWDOG_VECTOR_VERSION", "4");
  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMulshrolate4RXFunctionId, true, 3, &seeds);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 8);
  for (size_t i = 0; i < limit; i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMulshrolate4RXIndex32x16Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  const std::string seedsPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.Mulshrolate4RX.seeds";
  std::vector<ULONG> keys;
  std::vector<ULONG> seeds;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }
  if (!LoadSeedsFromFile(seedsPath, &seeds) || seeds.size() < 5) {
    GTEST_SKIP() << "Seeds file unavailable: " << seedsPath;
  }

  ScopedEnvVar rawdogVectorVersion("PH_RAWDOG_VECTOR_VERSION", "4");
  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMulshrolate4RXFunctionId, true, 3, &seeds);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 16);
  for (size_t i = 0; i < limit; i += 16) {
    ULONG index[16] = {};

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &index[0],
                                            &index[1],
                                            &index[2],
                                            &index[3],
                                            &index[4],
                                            &index[5],
                                            &index[6],
                                            &index[7],
                                            &index[8],
                                            &index[9],
                                            &index[10],
                                            &index[11],
                                            &index[12],
                                            &index[13],
                                            &index[14],
                                            &index[15]);
    PH_ASSERT_SUCCEEDED(result);

    for (size_t lane = 0; lane < 16; ++lane) {
      EXPECT_EQ(expected[i + lane], index[lane]);
    }
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests, RawDogJitXorShiftMultiplyRXAssigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  std::vector<ULONG> keys;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashXorShiftMultiplyRXFunctionId, true, 3);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog XorShiftMultiplyRX unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  for (size_t i = 0; i < keys.size(); ++i) {
    ULONG index = 0;
    result = shim->Vtbl->Index(table, keys[i], &index);
    ASSERT_GE(result, 0);
    EXPECT_EQ(expected[i], index);
  }

  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitXorShiftMultiplyRXIndex32x4Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  std::vector<ULONG> keys;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashXorShiftMultiplyRXFunctionId, true, 3);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x4 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x4 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 4);
  for (size_t i = 0; i < limit; i += 4) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;

    result = jitInterface->Vtbl->Index32x4(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitXorShiftMultiplyRXIndex32x8Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  std::vector<ULONG> keys;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashXorShiftMultiplyRXFunctionId, true, 3);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 8);
  for (size_t i = 0; i < limit; i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitXorShiftMultiplyRXIndex32x16Assigned16MatchesIndex) {
  const std::string keysPath =
      std::string(PERFECTHASH_TEST_ROOT_DIR) +
      "/keys/HologramWorld-31016.keys";
  std::vector<ULONG> keys;
  if (!LoadKeysFromFile(keysPath, &keys)) {
    GTEST_SKIP() << "Keys file unavailable: " << keysPath;
  }

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashXorShiftMultiplyRXFunctionId, true, 3);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  PERFECT_HASH_TABLE_FLAGS flags = {0};
  ASSERT_GE(shim->Vtbl->GetFlags(table, sizeof(flags), &flags), 0);
  ASSERT_EQ(flags.AssignedElementSizeInBits << 3, 16u);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  const size_t limit = keys.size() - (keys.size() % 16);
  for (size_t i = 0; i < limit; i += 16) {
    ULONG index[16] = {};

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &index[0],
                                            &index[1],
                                            &index[2],
                                            &index[3],
                                            &index[4],
                                            &index[5],
                                            &index[6],
                                            &index[7],
                                            &index[8],
                                            &index[9],
                                            &index[10],
                                            &index[11],
                                            &index[12],
                                            &index[13],
                                            &index[14],
                                            &index[15]);
    PH_ASSERT_SUCCEEDED(result);

    for (size_t lane = 0; lane < 16; ++lane) {
      EXPECT_EQ(expected[i + lane], index[lane]);
    }
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitXorShiftMultiplyRXIndex32x16MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashXorShiftMultiplyRXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 16) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;
    ULONG i9 = 0;
    ULONG i10 = 0;
    ULONG i11 = 0;
    ULONG i12 = 0;
    ULONG i13 = 0;
    ULONG i14 = 0;
    ULONG i15 = 0;
    ULONG i16 = 0;

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &i1,
                                            &i2,
                                            &i3,
                                            &i4,
                                            &i5,
                                            &i6,
                                            &i7,
                                            &i8,
                                            &i9,
                                            &i10,
                                            &i11,
                                            &i12,
                                            &i13,
                                            &i14,
                                            &i15,
                                            &i16);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
    EXPECT_EQ(expected[i + 8], i9);
    EXPECT_EQ(expected[i + 9], i10);
    EXPECT_EQ(expected[i + 10], i11);
    EXPECT_EQ(expected[i + 11], i12);
    EXPECT_EQ(expected[i + 12], i13);
    EXPECT_EQ(expected[i + 13], i14);
    EXPECT_EQ(expected[i + 14], i15);
    EXPECT_EQ(expected[i + 15], i16);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMulshrolate2RXIndex32x4MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMulshrolate2RXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x4 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog Index32x4 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 4) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;

    result = jitInterface->Vtbl->Index32x4(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMulshrolate2RXIndex32x8MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMulshrolate2RXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog AVX2 Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMulshrolate2RXIndex32x16MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMulshrolate2RXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog AVX-512 Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 16) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;
    ULONG i9 = 0;
    ULONG i10 = 0;
    ULONG i11 = 0;
    ULONG i12 = 0;
    ULONG i13 = 0;
    ULONG i14 = 0;
    ULONG i15 = 0;
    ULONG i16 = 0;

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &i1,
                                            &i2,
                                            &i3,
                                            &i4,
                                            &i5,
                                            &i6,
                                            &i7,
                                            &i8,
                                            &i9,
                                            &i10,
                                            &i11,
                                            &i12,
                                            &i13,
                                            &i14,
                                            &i15,
                                            &i16);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
    EXPECT_EQ(expected[i + 8], i9);
    EXPECT_EQ(expected[i + 9], i10);
    EXPECT_EQ(expected[i + 10], i11);
    EXPECT_EQ(expected[i + 11], i12);
    EXPECT_EQ(expected[i + 12], i13);
    EXPECT_EQ(expected[i + 13], i14);
    EXPECT_EQ(expected[i + 14], i15);
    EXPECT_EQ(expected[i + 15], i16);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyXorShiftMultiplyRXMatchesSlowIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
  };

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ASSERT_NE(shim->Vtbl->SlowIndex, nullptr);

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP()
        << "RawDog MultiplyXorShiftMultiplyRX unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  for (ULONG key : keys) {
    ULONG slowIndex = 0;
    ULONG jitIndex = 0;

    result = shim->Vtbl->SlowIndex(table, key, &slowIndex);
    ASSERT_GE(result, 0);

    result = shim->Vtbl->Index(table, key, &jitIndex);
    ASSERT_GE(result, 0);

    EXPECT_EQ(slowIndex, jitIndex);
  }

  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyXorShiftMultiplyRXIndex32x8MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog AVX2 Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMultiplyXorShiftMultiplyRXIndex32x16MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog AVX-512 Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 16) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;
    ULONG i9 = 0;
    ULONG i10 = 0;
    ULONG i11 = 0;
    ULONG i12 = 0;
    ULONG i13 = 0;
    ULONG i14 = 0;
    ULONG i15 = 0;
    ULONG i16 = 0;

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &i1,
                                            &i2,
                                            &i3,
                                            &i4,
                                            &i5,
                                            &i6,
                                            &i7,
                                            &i8,
                                            &i9,
                                            &i10,
                                            &i11,
                                            &i12,
                                            &i13,
                                            &i14,
                                            &i15,
                                            &i16);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
    EXPECT_EQ(expected[i + 8], i9);
    EXPECT_EQ(expected[i + 9], i10);
    EXPECT_EQ(expected[i + 10], i11);
    EXPECT_EQ(expected[i + 11], i12);
    EXPECT_EQ(expected[i + 12], i13);
    EXPECT_EQ(expected[i + 13], i14);
    EXPECT_EQ(expected[i + 14], i15);
    EXPECT_EQ(expected[i + 15], i16);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests, RawDogJitMulshrolate4RXStrictWidthsMatchIndex) {
  const auto keys = MakePseudoRandomKeys(64);
  const std::vector<uint32_t> queries(keys.begin(), keys.end());
  PH_ONLINE_JIT_CONTEXT context = {classFactory_, online_};
  struct Request {
    uint32_t width;
    PH_ONLINE_JIT_MAX_ISA max_isa;
    bool mask_extra_features = false;
  };
  const auto compile = [&](PH_ONLINE_JIT_TABLE *table, const Request &request) {
#if defined(_M_X64) || defined(__x86_64__)
    if (request.mask_extra_features) {
      return CompileRawDogWithMinimumFeatures(&context, table, request.width,
                                              request.max_isa);
    }
#endif
    PH_ONLINE_JIT_COMPILE_FLAGS Flags{};
    Flags.StrictVectorWidth = 1;
    return PhOnlineJitCompileTableEx(
        &context, table, PhOnlineJitBackendRawDogJit, request.width, request.max_isa,
        &Flags, nullptr, nullptr);
  };

#if defined(_M_X64) || defined(__x86_64__)
  std::vector<Request> requests = {{1, PhOnlineJitMaxIsaAuto}};
  const auto add_capped_requests = [&](uint32_t width) {
    for (const auto cap : {PhOnlineJitMaxIsaAuto, PhOnlineJitMaxIsaAvx,
                           PhOnlineJitMaxIsaAvx2, PhOnlineJitMaxIsaAvx512}) {
      requests.push_back({width, cap, false});
      requests.push_back({width, cap, true});
    }
  };
  // MultiplyShiftRX has the same ISA requirements for x4 and x8.
  PH_ONLINE_JIT_TABLE *probe = nullptr;
  ASSERT_GE(PhOnlineJitCreateTable32(&context, PhOnlineJitHashMultiplyShiftRX,
                                     queries.data(), queries.size(), &probe), 0);
  std::unique_ptr<PH_ONLINE_JIT_TABLE, decltype(&PhOnlineJitReleaseTable)>
      probe_owner(probe, &PhOnlineJitReleaseTable);
  bool has_avx2 = false;
  for (uint32_t width : {4u, 8u}) {
    const auto result = compile(probe, {width, PhOnlineJitMaxIsaAuto});
    if (result == PH_E_NOT_IMPLEMENTED) {
      continue;
    }
    ASSERT_GE(result, 0);
    if (width == 4) {
      add_capped_requests(width);
    } else {
      has_avx2 = true;
      requests.push_back({width, PhOnlineJitMaxIsaAuto});
    }
  }
  const bool has_avx512f = CanExecuteAvx512F(probe);
  add_capped_requests(16);
#else
  const Request requests[] = {{1, PhOnlineJitMaxIsaAuto}, {4, PhOnlineJitMaxIsaAuto},
                              {8, PhOnlineJitMaxIsaAuto}, {16, PhOnlineJitMaxIsaAuto}};
#endif

  for (bool assigned16 : {false, true}) {
    SCOPED_TRACE(assigned16);
    PPERFECT_HASH_TABLE table = CreateTableFromKeys(
        keys, PerfectHashHashMulshrolate4RXFunctionId, assigned16, 3);
    ASSERT_NE(table, nullptr);
    const auto release = [](PPERFECT_HASH_TABLE t) {
      reinterpret_cast<PerfectHashTableShim *>(t)->Vtbl->Release(t);
    };
    std::unique_ptr<PERFECT_HASH_TABLE, decltype(release)> owner(table, release);
    PH_ONLINE_JIT_TABLE wrapper = {table};
    PH_ONLINE_JIT_TABLE_INFO info = {};
    ASSERT_GE(PhOnlineJitGetTableInfo(&wrapper, &info), 0);
    ASSERT_EQ(info.AssignedElementSizeInBytes, assigned16 ? 2u : 4u);

    std::vector<uint32_t> expected(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      ASSERT_GE(PhOnlineJitIndex32(&wrapper, queries[i], &expected[i]), 0);
    }

    for (const auto &request : requests) {
      const auto width = request.width;
      SCOPED_TRACE(width);
      SCOPED_TRACE(request.max_isa);
      SCOPED_TRACE(request.mask_extra_features);
      const auto compiled = compile(&wrapper, request);
#if defined(_M_X64) || defined(__x86_64__)
      const bool eff_has_avx2 = has_avx2 && !request.mask_extra_features;
#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
      (void)eff_has_avx2;
      if (width == 16 && (!has_avx512f || request.max_isa == PhOnlineJitMaxIsaAvx ||
                          request.max_isa == PhOnlineJitMaxIsaAvx2)) {
        ASSERT_EQ(compiled, PH_E_NOT_IMPLEMENTED);
        continue;
      }
#else
      const bool x16_avx512 =
          has_avx512f && (request.max_isa == PhOnlineJitMaxIsaAuto ||
                          request.max_isa == PhOnlineJitMaxIsaAvx512);
      const bool x16_avx2 =
          !x16_avx512 && eff_has_avx2 &&
          (request.max_isa == PhOnlineJitMaxIsaAuto ||
           request.max_isa == PhOnlineJitMaxIsaAvx2);
      if (width == 16 && !x16_avx512 && !x16_avx2) {
        ASSERT_EQ(compiled, PH_E_NOT_IMPLEMENTED);
        continue;
      }
#endif
#endif
      ASSERT_GE(compiled, 0);
#if defined(_M_X64) || defined(__x86_64__)
      if (width == 4 || width == 16) {
        auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
        PPERFECT_HASH_TABLE_JIT_INTERFACE jit = nullptr;
        HRESULT result = shim->Vtbl->QueryInterface(
            table,
#ifdef PH_WINDOWS
            IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
            &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
            reinterpret_cast<void **>(&jit));
        PH_ASSERT_SUCCEEDED(result);
        PH_ASSERT_NOT_NULL(jit);
        PERFECT_HASH_TABLE_JIT_INFO jit_info = {};
        result = jit->Vtbl->GetInfo(jit, &jit_info);
        jit->Vtbl->Release(jit);
        PH_ASSERT_SUCCEEDED(result);
#if defined(PH_HAS_RAWDOG_JIT_BLOBS)
        EXPECT_EQ(jit_info.JitMaxIsa,
                  width == 4 ? PerfectHashJitMaxIsaAvx : PerfectHashJitMaxIsaAvx512);
#else
        const auto expected_isa =
            width == 4
                ? ((eff_has_avx2 && request.max_isa != PhOnlineJitMaxIsaAvx)
                       ? PerfectHashJitMaxIsaAvx2
                       : PerfectHashJitMaxIsaAvx)
                : (x16_avx512 ? PerfectHashJitMaxIsaAvx512
                              : PerfectHashJitMaxIsaAvx2);
        EXPECT_EQ(jit_info.JitMaxIsa, expected_isa);
#endif
      }
#endif
      std::vector<uint32_t> actual(keys.size());
      for (size_t i = 0; i < keys.size(); i += width) {
        if (width == 1) {
          ASSERT_GE(PhOnlineJitIndex32(&wrapper, queries[i], &actual[i]), 0);
        } else {
          const auto index = width == 4 ? PhOnlineJitIndex32x4 :
                             width == 8 ? PhOnlineJitIndex32x8 : PhOnlineJitIndex32x16;
          ASSERT_GE(index(&wrapper, &queries[i], &actual[i]), 0);
        }
      }
      EXPECT_EQ(actual, expected);
    }
  }
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMulshrolate4RXIndex32x8MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  ScopedEnvVar rawdogVectorVersion("PH_RAWDOG_VECTOR_VERSION", "4");
  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMulshrolate4RXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog AVX2 Index32x8 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 8) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;

    result = jitInterface->Vtbl->Index32x8(jitInterface,
                                           keys[i],
                                           keys[i + 1],
                                           keys[i + 2],
                                           keys[i + 3],
                                           keys[i + 4],
                                           keys[i + 5],
                                           keys[i + 6],
                                           keys[i + 7],
                                           &i1,
                                           &i2,
                                           &i3,
                                           &i4,
                                           &i5,
                                           &i6,
                                           &i7,
                                           &i8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       RawDogJitMulshrolate4RXIndex32x16MatchesIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19,
      23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89,
      97, 101, 103, 107, 109, 113, 127, 131,
  };

  ScopedEnvVar rawdogVectorVersion("PH_RAWDOG_VECTOR_VERSION", "4");
  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMulshrolate4RXFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

  std::vector<ULONG> expected(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    HRESULT result = shim->Vtbl->Index(table, keys[i], &expected[i]);
    ASSERT_GE(result, 0);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.Jit = TRUE;
  compileFlags.JitBackendRawDog = TRUE;
  compileFlags.JitIndex32x16 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result == PH_E_NOT_IMPLEMENTED) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "RawDog AVX-512 Index32x16 unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jitInterface = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jitInterface));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jitInterface);

  for (size_t i = 0; i < keys.size(); i += 16) {
    ULONG i1 = 0;
    ULONG i2 = 0;
    ULONG i3 = 0;
    ULONG i4 = 0;
    ULONG i5 = 0;
    ULONG i6 = 0;
    ULONG i7 = 0;
    ULONG i8 = 0;
    ULONG i9 = 0;
    ULONG i10 = 0;
    ULONG i11 = 0;
    ULONG i12 = 0;
    ULONG i13 = 0;
    ULONG i14 = 0;
    ULONG i15 = 0;
    ULONG i16 = 0;

    result = jitInterface->Vtbl->Index32x16(jitInterface,
                                            keys[i],
                                            keys[i + 1],
                                            keys[i + 2],
                                            keys[i + 3],
                                            keys[i + 4],
                                            keys[i + 5],
                                            keys[i + 6],
                                            keys[i + 7],
                                            keys[i + 8],
                                            keys[i + 9],
                                            keys[i + 10],
                                            keys[i + 11],
                                            keys[i + 12],
                                            keys[i + 13],
                                            keys[i + 14],
                                            keys[i + 15],
                                            &i1,
                                            &i2,
                                            &i3,
                                            &i4,
                                            &i5,
                                            &i6,
                                            &i7,
                                            &i8,
                                            &i9,
                                            &i10,
                                            &i11,
                                            &i12,
                                            &i13,
                                            &i14,
                                            &i15,
                                            &i16);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], i1);
    EXPECT_EQ(expected[i + 1], i2);
    EXPECT_EQ(expected[i + 2], i3);
    EXPECT_EQ(expected[i + 3], i4);
    EXPECT_EQ(expected[i + 4], i5);
    EXPECT_EQ(expected[i + 5], i6);
    EXPECT_EQ(expected[i + 6], i7);
    EXPECT_EQ(expected[i + 7], i8);
    EXPECT_EQ(expected[i + 8], i9);
    EXPECT_EQ(expected[i + 9], i10);
    EXPECT_EQ(expected[i + 10], i11);
    EXPECT_EQ(expected[i + 11], i12);
    EXPECT_EQ(expected[i + 12], i13);
    EXPECT_EQ(expected[i + 13], i14);
    EXPECT_EQ(expected[i + 14], i15);
    EXPECT_EQ(expected[i + 15], i16);
  }

  jitInterface->Vtbl->Release(jitInterface);
  shim->Vtbl->Release(table);
}
#endif

#if defined(PH_HAS_LLVM)
TEST_F(PerfectHashOnlineTests, JitIndexMatchesSlowIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
  };

  const PERFECT_HASH_HASH_FUNCTION_ID hashFunctions[] = {
      PerfectHashHashMultiplyShiftRFunctionId,
      PerfectHashHashMultiplyShiftRXFunctionId,
      PerfectHashHashMulshrolate2RXFunctionId,
      PerfectHashHashMulshrolate4RXFunctionId,
      PerfectHashHashXorShiftMultiplyRXFunctionId,
      PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
  };

  for (auto hashFunctionId : hashFunctions) {
    PPERFECT_HASH_TABLE table = CreateTableFromKeys(keys, hashFunctionId);
    ASSERT_NE(table, nullptr);

    auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
    ASSERT_NE(shim->Vtbl->SlowIndex, nullptr);

    PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
    HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
    if (result < 0) {
      shim->Vtbl->Release(table);
      GTEST_SKIP() << "LLVM JIT unavailable on this host.";
    }
    ASSERT_GE(result, 0);

    for (ULONG key : keys) {
      ULONG slowIndex = 0;
      ULONG jitIndex = 0;

      result = shim->Vtbl->SlowIndex(table, key, &slowIndex);
      ASSERT_GE(result, 0);

      result = shim->Vtbl->Index(table, key, &jitIndex);
      ASSERT_GE(result, 0);

      EXPECT_EQ(slowIndex, jitIndex);
    }

    shim->Vtbl->Release(table);
  }
}

TEST_F(PerfectHashOnlineTests, JitAssigned16MatchesOriginalIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
  };

  PPERFECT_HASH_TABLE table = CreateTableFromKeys(
      keys, PerfectHashHashMultiplyShiftRFunctionId, true);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ASSERT_EQ(shim->Vtbl->SlowIndex, nullptr);

  std::vector<ULONG> expected;
  expected.reserve(keys.size());

  for (ULONG key : keys) {
    ULONG index = 0;
    HRESULT result = shim->Vtbl->Index(table, key, &index);
    ASSERT_GE(result, 0);
    expected.push_back(index);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result < 0) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "LLVM JIT unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  for (size_t i = 0; i < keys.size(); ++i) {
    ULONG index = 0;
    result = shim->Vtbl->Index(table, keys[i], &index);
    ASSERT_GE(result, 0);
    EXPECT_EQ(expected[i], index);
  }

  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       JitInterfaceIndex32x2Index32x4Index32x8MatchSlowIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
      127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ASSERT_NE(shim->Vtbl->SlowIndex, nullptr);

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.JitIndex32x2 = TRUE;
  compileFlags.JitIndex32x4 = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result < 0) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "LLVM JIT unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jit = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jit));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jit);

  for (size_t i = 0; i < keys.size(); i += 2) {
    ULONG expected1 = 0;
    ULONG expected2 = 0;
    ULONG index1 = 0;
    ULONG index2 = 0;

    result = shim->Vtbl->SlowIndex(table, keys[i], &expected1);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 1], &expected2);
    ASSERT_GE(result, 0);

    result = jit->Vtbl->Index32x2(jit, keys[i], keys[i + 1], &index1, &index2);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected1, index1);
    EXPECT_EQ(expected2, index2);
  }

  for (size_t i = 0; i < keys.size(); i += 4) {
    ULONG expected1 = 0;
    ULONG expected2 = 0;
    ULONG expected3 = 0;
    ULONG expected4 = 0;
    ULONG index1 = 0;
    ULONG index2 = 0;
    ULONG index3 = 0;
    ULONG index4 = 0;

    result = shim->Vtbl->SlowIndex(table, keys[i], &expected1);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 1], &expected2);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 2], &expected3);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 3], &expected4);
    ASSERT_GE(result, 0);

    result = jit->Vtbl->Index32x4(jit,
                               keys[i],
                               keys[i + 1],
                               keys[i + 2],
                               keys[i + 3],
                               &index1,
                               &index2,
                               &index3,
                               &index4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected1, index1);
    EXPECT_EQ(expected2, index2);
    EXPECT_EQ(expected3, index3);
    EXPECT_EQ(expected4, index4);
  }

  for (size_t i = 0; i < keys.size(); i += 8) {
    ULONG expected1 = 0;
    ULONG expected2 = 0;
    ULONG expected3 = 0;
    ULONG expected4 = 0;
    ULONG expected5 = 0;
    ULONG expected6 = 0;
    ULONG expected7 = 0;
    ULONG expected8 = 0;
    ULONG index1 = 0;
    ULONG index2 = 0;
    ULONG index3 = 0;
    ULONG index4 = 0;
    ULONG index5 = 0;
    ULONG index6 = 0;
    ULONG index7 = 0;
    ULONG index8 = 0;

    result = shim->Vtbl->SlowIndex(table, keys[i], &expected1);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 1], &expected2);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 2], &expected3);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 3], &expected4);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 4], &expected5);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 5], &expected6);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 6], &expected7);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 7], &expected8);
    ASSERT_GE(result, 0);

    result = jit->Vtbl->Index32x8(jit,
                               keys[i],
                               keys[i + 1],
                               keys[i + 2],
                               keys[i + 3],
                               keys[i + 4],
                               keys[i + 5],
                               keys[i + 6],
                               keys[i + 7],
                               &index1,
                               &index2,
                               &index3,
                               &index4,
                               &index5,
                               &index6,
                               &index7,
                               &index8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected1, index1);
    EXPECT_EQ(expected2, index2);
    EXPECT_EQ(expected3, index3);
    EXPECT_EQ(expected4, index4);
    EXPECT_EQ(expected5, index5);
    EXPECT_EQ(expected6, index6);
    EXPECT_EQ(expected7, index7);
    EXPECT_EQ(expected8, index8);
  }

  jit->Vtbl->Release(jit);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       JitVectorInterfaceIndex32x2Index32x4Index32x8MatchSlowIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
      127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ASSERT_NE(shim->Vtbl->SlowIndex, nullptr);

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.JitVectorIndex32x2 = TRUE;
  compileFlags.JitVectorIndex32x4 = TRUE;
  compileFlags.JitVectorIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result < 0) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "LLVM JIT unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jit = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jit));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jit);

  PERFECT_HASH_TABLE_JIT_INFO info = {0};
  result = jit->Vtbl->GetInfo(jit, &info);
  PH_ASSERT_SUCCEEDED(result);
  EXPECT_TRUE(info.Flags.Index32x2Vector);
  EXPECT_TRUE(info.Flags.Index32x4Vector);
  EXPECT_TRUE(info.Flags.Index32x8Vector);

  for (size_t i = 0; i < keys.size(); i += 2) {
    ULONG expected1 = 0;
    ULONG expected2 = 0;
    ULONG index1 = 0;
    ULONG index2 = 0;

    result = shim->Vtbl->SlowIndex(table, keys[i], &expected1);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 1], &expected2);
    ASSERT_GE(result, 0);

    result = jit->Vtbl->Index32x2(jit, keys[i], keys[i + 1], &index1, &index2);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected1, index1);
    EXPECT_EQ(expected2, index2);
  }

  for (size_t i = 0; i < keys.size(); i += 4) {
    ULONG expected1 = 0;
    ULONG expected2 = 0;
    ULONG expected3 = 0;
    ULONG expected4 = 0;
    ULONG index1 = 0;
    ULONG index2 = 0;
    ULONG index3 = 0;
    ULONG index4 = 0;

    result = shim->Vtbl->SlowIndex(table, keys[i], &expected1);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 1], &expected2);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 2], &expected3);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 3], &expected4);
    ASSERT_GE(result, 0);

    result = jit->Vtbl->Index32x4(jit,
                               keys[i],
                               keys[i + 1],
                               keys[i + 2],
                               keys[i + 3],
                               &index1,
                               &index2,
                               &index3,
                               &index4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected1, index1);
    EXPECT_EQ(expected2, index2);
    EXPECT_EQ(expected3, index3);
    EXPECT_EQ(expected4, index4);
  }

  for (size_t i = 0; i < keys.size(); i += 8) {
    ULONG expected1 = 0;
    ULONG expected2 = 0;
    ULONG expected3 = 0;
    ULONG expected4 = 0;
    ULONG expected5 = 0;
    ULONG expected6 = 0;
    ULONG expected7 = 0;
    ULONG expected8 = 0;
    ULONG index1 = 0;
    ULONG index2 = 0;
    ULONG index3 = 0;
    ULONG index4 = 0;
    ULONG index5 = 0;
    ULONG index6 = 0;
    ULONG index7 = 0;
    ULONG index8 = 0;

    result = shim->Vtbl->SlowIndex(table, keys[i], &expected1);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 1], &expected2);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 2], &expected3);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 3], &expected4);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 4], &expected5);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 5], &expected6);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 6], &expected7);
    ASSERT_GE(result, 0);
    result = shim->Vtbl->SlowIndex(table, keys[i + 7], &expected8);
    ASSERT_GE(result, 0);

    result = jit->Vtbl->Index32x8(jit,
                               keys[i],
                               keys[i + 1],
                               keys[i + 2],
                               keys[i + 3],
                               keys[i + 4],
                               keys[i + 5],
                               keys[i + 6],
                               keys[i + 7],
                               &index1,
                               &index2,
                               &index3,
                               &index4,
                               &index5,
                               &index6,
                               &index7,
                               &index8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected1, index1);
    EXPECT_EQ(expected2, index2);
    EXPECT_EQ(expected3, index3);
    EXPECT_EQ(expected4, index4);
    EXPECT_EQ(expected5, index5);
    EXPECT_EQ(expected6, index6);
    EXPECT_EQ(expected7, index7);
    EXPECT_EQ(expected8, index8);
  }

  jit->Vtbl->Release(jit);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests, JitInterfaceIndex32x16MatchesSlowIndex) {
  const std::vector<ULONG> keys = {
      1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
      127, 131,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ASSERT_NE(shim->Vtbl->SlowIndex, nullptr);

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.JitBackendLlvm = TRUE;
  compileFlags.JitIndex32x16 = TRUE;
  const bool arm64 = PerfectHashGetCurrentCpuArch() == PerfectHashArm64CpuArchId;
  if (arm64) {
    compileFlags.JitMaxIsa = PerfectHashJitMaxIsaNeon;
  }

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result < 0) {
    shim->Vtbl->Release(table);
#ifdef PH_HAS_LLVM
    if (arm64) {
      FAIL() << "LLVM could not compile the NEON x16 index: " << result;
    }
#endif
    GTEST_SKIP() << "LLVM JIT unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jit = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jit));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jit);

  PERFECT_HASH_TABLE_JIT_INFO info = {0};
  result = jit->Vtbl->GetInfo(jit, &info);
  PH_ASSERT_SUCCEEDED(result);

  if (!info.Flags.Index32x16Compiled) {
    jit->Vtbl->Release(jit);
    shim->Vtbl->Release(table);
    if (arm64) {
      FAIL() << "LLVM did not compile the requested ARM64 x16 index.";
    }
    GTEST_SKIP() << "JIT Index32x16 not supported on this host.";
  }

  EXPECT_TRUE(info.Flags.Index32x16Vector);

  for (size_t i = 0; i < keys.size(); i += 16) {
    ULONG expected[16] = {};
    ULONG index[16] = {};

    for (size_t lane = 0; lane < 16; ++lane) {
      result = shim->Vtbl->SlowIndex(table, keys[i + lane], &expected[lane]);
      ASSERT_GE(result, 0);
    }

    result = jit->Vtbl->Index32x16(jit,
                                   keys[i],
                                   keys[i + 1],
                                   keys[i + 2],
                                   keys[i + 3],
                                   keys[i + 4],
                                   keys[i + 5],
                                   keys[i + 6],
                                   keys[i + 7],
                                   keys[i + 8],
                                   keys[i + 9],
                                   keys[i + 10],
                                   keys[i + 11],
                                   keys[i + 12],
                                   keys[i + 13],
                                   keys[i + 14],
                                   keys[i + 15],
                                   &index[0],
                                   &index[1],
                                   &index[2],
                                   &index[3],
                                   &index[4],
                                   &index[5],
                                   &index[6],
                                   &index[7],
                                   &index[8],
                                   &index[9],
                                   &index[10],
                                   &index[11],
                                   &index[12],
                                   &index[13],
                                   &index[14],
                                   &index[15]);
    PH_ASSERT_SUCCEEDED(result);

    for (size_t lane = 0; lane < 16; ++lane) {
      EXPECT_EQ(expected[lane], index[lane]);
    }
  }

  jit->Vtbl->Release(jit);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests, JitInterfaceIndex64x2x4x8MatchesDownsizedIndex) {
  const std::vector<ULONGLONG> keys = {
      1ull, 3ull, 5ull, 7ull, 11ull, 13ull, 17ull, 19ull,
      23ull, 29ull, 31ull, 37ull, 41ull, 43ull, 47ull, 53ull,
      59ull, 61ull, 67ull, 71ull, 73ull, 79ull, 83ull, 89ull,
      97ull, 101ull, 103ull, 107ull, 109ull, 113ull, 127ull, 131ull,
  };

  CheckJitIndex64(keys, BuildDownsizeMask(keys));
}

TEST_F(PerfectHashOnlineTests, JitInterfaceIndex64ProjectsThroughBit63) {
  std::vector<ULONGLONG> keys;
  for (ULONGLONG value = 1; value <= 32; ++value) {
    keys.push_back((value << 58) | ((1ull << 50) - 1));
  }
  CheckJitIndex64(keys, 0x3full << 58);
}

void PerfectHashOnlineTests::CheckJitIndex64(
    const std::vector<ULONGLONG> &keys, ULONGLONG mask) {
  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys64(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ASSERT_NE(shim->Vtbl->SlowIndex, nullptr);

  std::vector<ULONG> expected;
  expected.reserve(keys.size());

  for (auto key : keys) {
    ULONG downsized = DownsizeKey(key, mask);
    ULONG index = 0;
    HRESULT result = shim->Vtbl->SlowIndex(table, downsized, &index);
    ASSERT_GE(result, 0);
    expected.push_back(index);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.JitIndex64 = TRUE;
  compileFlags.JitIndex32x2 = TRUE;
  compileFlags.JitIndex32x4 = TRUE;
  compileFlags.JitIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result < 0) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "LLVM JIT unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jit = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jit));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jit);

  for (size_t i = 0; i < keys.size(); ++i) {
    ULONG index = 0;
    result = jit->Vtbl->Index64(jit, keys[i], &index);
    PH_ASSERT_SUCCEEDED(result);
    EXPECT_EQ(expected[i], index);
  }

  for (size_t i = 0; i < keys.size(); i += 2) {
    ULONG index1 = 0;
    ULONG index2 = 0;

    result = jit->Vtbl->Index64x2(jit,
                                  keys[i],
                                  keys[i + 1],
                                  &index1,
                                  &index2);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], index1);
    EXPECT_EQ(expected[i + 1], index2);
  }

  for (size_t i = 0; i < keys.size(); i += 4) {
    ULONG index1 = 0;
    ULONG index2 = 0;
    ULONG index3 = 0;
    ULONG index4 = 0;

    result = jit->Vtbl->Index64x4(jit,
                                  keys[i],
                                  keys[i + 1],
                                  keys[i + 2],
                                  keys[i + 3],
                                  &index1,
                                  &index2,
                                  &index3,
                                  &index4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], index1);
    EXPECT_EQ(expected[i + 1], index2);
    EXPECT_EQ(expected[i + 2], index3);
    EXPECT_EQ(expected[i + 3], index4);
  }

  for (size_t i = 0; i < keys.size(); i += 8) {
    ULONG index1 = 0;
    ULONG index2 = 0;
    ULONG index3 = 0;
    ULONG index4 = 0;
    ULONG index5 = 0;
    ULONG index6 = 0;
    ULONG index7 = 0;
    ULONG index8 = 0;

    result = jit->Vtbl->Index64x8(jit,
                                  keys[i],
                                  keys[i + 1],
                                  keys[i + 2],
                                  keys[i + 3],
                                  keys[i + 4],
                                  keys[i + 5],
                                  keys[i + 6],
                                  keys[i + 7],
                                  &index1,
                                  &index2,
                                  &index3,
                                  &index4,
                                  &index5,
                                  &index6,
                                  &index7,
                                  &index8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], index1);
    EXPECT_EQ(expected[i + 1], index2);
    EXPECT_EQ(expected[i + 2], index3);
    EXPECT_EQ(expected[i + 3], index4);
    EXPECT_EQ(expected[i + 4], index5);
    EXPECT_EQ(expected[i + 5], index6);
    EXPECT_EQ(expected[i + 6], index7);
    EXPECT_EQ(expected[i + 7], index8);
  }

  jit->Vtbl->Release(jit);
  shim->Vtbl->Release(table);
}

TEST_F(PerfectHashOnlineTests,
       JitVectorInterfaceIndex64x2x4x8MatchesDownsizedIndex) {
  const std::vector<ULONGLONG> keys = {
      1ull, 3ull, 5ull, 7ull, 11ull, 13ull, 17ull, 19ull,
      23ull, 29ull, 31ull, 37ull, 41ull, 43ull, 47ull, 53ull,
      59ull, 61ull, 67ull, 71ull, 73ull, 79ull, 83ull, 89ull,
      97ull, 101ull, 103ull, 107ull, 109ull, 113ull, 127ull, 131ull,
  };

  PPERFECT_HASH_TABLE table =
      CreateTableFromKeys64(keys, PerfectHashHashMultiplyShiftRFunctionId);
  ASSERT_NE(table, nullptr);

  auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);
  ASSERT_NE(shim->Vtbl->SlowIndex, nullptr);

  const ULONGLONG mask = BuildDownsizeMask(keys);
  std::vector<ULONG> expected;
  expected.reserve(keys.size());

  for (auto key : keys) {
    ULONG downsized = DownsizeKey(key, mask);
    ULONG index = 0;
    HRESULT result = shim->Vtbl->SlowIndex(table, downsized, &index);
    ASSERT_GE(result, 0);
    expected.push_back(index);
  }

  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {0};
  compileFlags.JitIndex64 = TRUE;
  compileFlags.JitVectorIndex32x2 = TRUE;
  compileFlags.JitVectorIndex32x4 = TRUE;
  compileFlags.JitVectorIndex32x8 = TRUE;

  HRESULT result = online_->Vtbl->CompileTable(online_, table, &compileFlags);
  if (result < 0) {
    shim->Vtbl->Release(table);
    GTEST_SKIP() << "LLVM JIT unavailable on this host.";
  }
  ASSERT_GE(result, 0);

  PPERFECT_HASH_TABLE_JIT_INTERFACE jit = nullptr;
  result = shim->Vtbl->QueryInterface(
      table,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#else
      &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
#endif
      reinterpret_cast<void **>(&jit));
  PH_ASSERT_SUCCEEDED(result);
  PH_ASSERT_NOT_NULL(jit);

  PERFECT_HASH_TABLE_JIT_INFO info = {0};
  result = jit->Vtbl->GetInfo(jit, &info);
  PH_ASSERT_SUCCEEDED(result);
  EXPECT_TRUE(info.Flags.Index64x2Vector);
  EXPECT_TRUE(info.Flags.Index64x4Vector);
  EXPECT_TRUE(info.Flags.Index64x8Vector);

  for (size_t i = 0; i < keys.size(); ++i) {
    ULONG index = 0;
    result = jit->Vtbl->Index64(jit, keys[i], &index);
    PH_ASSERT_SUCCEEDED(result);
    EXPECT_EQ(expected[i], index);
  }

  for (size_t i = 0; i < keys.size(); i += 2) {
    ULONG index1 = 0;
    ULONG index2 = 0;

    result = jit->Vtbl->Index64x2(jit,
                                  keys[i],
                                  keys[i + 1],
                                  &index1,
                                  &index2);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], index1);
    EXPECT_EQ(expected[i + 1], index2);
  }

  for (size_t i = 0; i < keys.size(); i += 4) {
    ULONG index1 = 0;
    ULONG index2 = 0;
    ULONG index3 = 0;
    ULONG index4 = 0;

    result = jit->Vtbl->Index64x4(jit,
                                  keys[i],
                                  keys[i + 1],
                                  keys[i + 2],
                                  keys[i + 3],
                                  &index1,
                                  &index2,
                                  &index3,
                                  &index4);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], index1);
    EXPECT_EQ(expected[i + 1], index2);
    EXPECT_EQ(expected[i + 2], index3);
    EXPECT_EQ(expected[i + 3], index4);
  }

  for (size_t i = 0; i < keys.size(); i += 8) {
    ULONG index1 = 0;
    ULONG index2 = 0;
    ULONG index3 = 0;
    ULONG index4 = 0;
    ULONG index5 = 0;
    ULONG index6 = 0;
    ULONG index7 = 0;
    ULONG index8 = 0;

    result = jit->Vtbl->Index64x8(jit,
                                  keys[i],
                                  keys[i + 1],
                                  keys[i + 2],
                                  keys[i + 3],
                                  keys[i + 4],
                                  keys[i + 5],
                                  keys[i + 6],
                                  keys[i + 7],
                                  &index1,
                                  &index2,
                                  &index3,
                                  &index4,
                                  &index5,
                                  &index6,
                                  &index7,
                                  &index8);
    PH_ASSERT_SUCCEEDED(result);

    EXPECT_EQ(expected[i], index1);
    EXPECT_EQ(expected[i + 1], index2);
    EXPECT_EQ(expected[i + 2], index3);
    EXPECT_EQ(expected[i + 3], index4);
    EXPECT_EQ(expected[i + 4], index5);
    EXPECT_EQ(expected[i + 5], index6);
    EXPECT_EQ(expected[i + 6], index7);
    EXPECT_EQ(expected[i + 7], index8);
  }

  jit->Vtbl->Release(jit);
  shim->Vtbl->Release(table);
}
#else
TEST_F(PerfectHashOnlineTests, JitIndexMatchesSlowIndex) {
  GTEST_SKIP() << "LLVM support is disabled.";
}

TEST_F(PerfectHashOnlineTests, JitAssigned16MatchesOriginalIndex) {
  GTEST_SKIP() << "LLVM support is disabled.";
}

TEST_F(PerfectHashOnlineTests,
       JitInterfaceIndex32x2Index32x4Index32x8MatchSlowIndex) {
  GTEST_SKIP() << "LLVM support is disabled.";
}

TEST_F(PerfectHashOnlineTests,
       JitVectorInterfaceIndex32x2Index32x4Index32x8MatchSlowIndex) {
  GTEST_SKIP() << "LLVM support is disabled.";
}

TEST_F(PerfectHashOnlineTests, JitInterfaceIndex32x16MatchesSlowIndex) {
  GTEST_SKIP() << "LLVM support is disabled.";
}

TEST_F(PerfectHashOnlineTests, JitInterfaceIndex64x2x4x8MatchesDownsizedIndex) {
  GTEST_SKIP() << "LLVM support is disabled.";
}

TEST_F(PerfectHashOnlineTests,
       JitVectorInterfaceIndex64x2x4x8MatchesDownsizedIndex) {
  GTEST_SKIP() << "LLVM support is disabled.";
}
#endif

TEST_F(PerfectHashOnlineTests, SimdHashKeysParityAcrossAllGoodHashes32And16) {
  const PERFECT_HASH_HASH_FUNCTION_ID kGoodHashes[] = {
      PerfectHashHashMultiplyShiftRFunctionId,
      PerfectHashHashMultiplyShiftRXFunctionId,
      PerfectHashHashMulshrolate2RXFunctionId,
      PerfectHashHashMulshrolate4RXFunctionId,
      PerfectHashHashXorShiftMultiplyRXFunctionId,
      PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
  };

  // 79 keys exercises 4x16 AVX-512 vectors + 15 tail keys and 9x8 AVX2 vectors
  // + 7 tail keys, while requiring multiple failed seed attempts (testing
  // dirty-tracked GraphReset and early-collision cleanup).
  const auto keys = MakePseudoRandomKeys(79, 0x13579BDFu);
  PERFECT_HASH_KEYS_LOAD_FLAGS load_flags = {0};
  load_flags.KeysAreSorted = TRUE;

  struct ModeConfig {
    const char *name;
    BOOLEAN hash_all_first;
    BOOLEAN try_avx2;
    BOOLEAN try_avx512;
  };
  const ModeConfig kModes[] = {
      {"InlineAddKeys", FALSE, FALSE, FALSE},
      {"ScalarHashKeys", TRUE, FALSE, FALSE},
      {"Avx2HashKeys", TRUE, TRUE, FALSE},
      {"Avx512HashKeys", TRUE, TRUE, TRUE},
  };

  bool saw_multi_attempt_hash = false;
  for (PERFECT_HASH_HASH_FUNCTION_ID hash_id : kGoodHashes) {
    for (bool allow_assigned16 : {false, true}) {
      std::vector<ULONG> baseline_indexes;
      uint64_t baseline_attempts = 0;

      for (size_t mode_idx = 0; mode_idx < 4; ++mode_idx) {
        const auto &mode = kModes[mode_idx];
        PERFECT_HASH_TABLE_CREATE_FLAGS create_flags = {0};
        create_flags.NoFileIo = TRUE;
        create_flags.Quiet = TRUE;
        create_flags.DoNotTryUseHash16Impl = allow_assigned16 ? FALSE : TRUE;
        create_flags.HashAllKeysFirst = mode.hash_all_first;
        create_flags.TryUseAvx2HashFunction = mode.try_avx2;
        create_flags.TryUseAvx512HashFunction = mode.try_avx512;

        PERFECT_HASH_TABLE_CREATE_PARAMETER params[3] = {};
        params[0].Id = TableCreateParameterGraphImplId;
        params[0].AsULong = 3;
        params[1].Id = TableCreateParameterRngId;
        params[1].AsRngId = PerfectHashRngPhilox43210Id;
        params[2].Id = TableCreateParameterRngSeedId;
        params[2].AsULongLong = 0x2021050819811025ULL;

        PERFECT_HASH_TABLE_CREATE_PARAMETERS create_params = {};
        create_params.SizeOfStruct = sizeof(create_params);
        create_params.NumberOfElements = 3;
        create_params.Params = params;

        void *raw_table = nullptr;
        int32_t hr = PhOnlineCreateRawTableWithConcurrency(
            online_,
            static_cast<uint32_t>(PerfectHashChm01AlgorithmId),
            static_cast<uint32_t>(hash_id),
            static_cast<uint32_t>(PerfectHashAndMaskFunctionId),
            sizeof(ULONG),
            static_cast<uint64_t>(keys.size()),
            const_cast<ULONG *>(keys.data()),
            &load_flags,
            &create_flags,
            &create_params,
            1u,
            &raw_table);
        ASSERT_GE(hr, 0) << "hash=" << hash_id << " a16=" << allow_assigned16
                         << " mode=" << mode.name;
        PH_ASSERT_NOT_NULL(raw_table);

        auto *table = reinterpret_cast<PPERFECT_HASH_TABLE>(raw_table);
        auto *shim = reinterpret_cast<PerfectHashTableShim *>(raw_table);

        PH_ONLINE_JIT_TABLE_METRICS metrics = {};
        metrics.SizeOfStruct = sizeof(metrics);
        ASSERT_GE(PhOnlineGetRawTableMetrics(raw_table, &metrics), 0);
        EXPECT_EQ(metrics.AssignedElementSizeInBytes,
                  allow_assigned16 ? 2u : 4u);

        std::vector<ULONG> indexes(keys.size(), 0);
        std::unordered_set<ULONG> unique_check;
        for (size_t i = 0; i < keys.size(); ++i) {
          ASSERT_GE(shim->Vtbl->Index(table, keys[i], &indexes[i]), 0);
          EXPECT_LT(indexes[i], static_cast<ULONG>(metrics.NumberOfTableElements));
          EXPECT_TRUE(unique_check.insert(indexes[i]).second);
        }

        if (mode_idx == 0) {
          baseline_indexes = std::move(indexes);
          baseline_attempts = metrics.NumberOfAttempts;
          if (baseline_attempts > 1u) {
            saw_multi_attempt_hash = true;
          }
        } else {
          EXPECT_EQ(metrics.NumberOfAttempts, baseline_attempts)
              << "Attempt divergence on hash=" << hash_id
              << " a16=" << allow_assigned16 << " mode=" << mode.name;
          EXPECT_EQ(indexes, baseline_indexes)
              << "Index divergence on hash=" << hash_id
              << " a16=" << allow_assigned16 << " mode=" << mode.name;
        }

        shim->Vtbl->Release(table);
      }
    }
  }
  EXPECT_TRUE(saw_multi_attempt_hash);
}

TEST_F(PerfectHashOnlineTests, SimdHashKeysZeroRotateSeedParity) {
  // 19 keys -> 64 vertices (HashShift = 32 - 6 = 26). Setting Seed3 =
  // 0x0020201A supplies non-zero Byte2 = 0x20 and Byte3 = 0x20 so
  // GraphApplyUserSeeds overwrites both RNG bytes, after which
  // GraphApplySeedMasks (& 0x1f) forces Byte2 (Rot1) = 0 and Byte3 (Rot2) = 0.
  const auto keys = MakePseudoRandomKeys(19, 0x2468ACE0u);
  PERFECT_HASH_KEYS_LOAD_FLAGS load_flags = {0};
  load_flags.KeysAreSorted = TRUE;

  const PERFECT_HASH_HASH_FUNCTION_ID kRotateHashes[] = {
      PerfectHashHashMulshrolate2RXFunctionId,
      PerfectHashHashMulshrolate4RXFunctionId,
  };

  for (PERFECT_HASH_HASH_FUNCTION_ID hash_id : kRotateHashes) {
    // Keep Seed1/Seed2/Seed4/Seed5 = 0 (drawn deterministically from Philox RNG)
    // while fixing Seed3 = 0x0020201A so every attempt has Rotate1 = Rotate2 = 0.
    ULONG user_seeds[5] = {0u, 0u, 0x0020201Au, 0u, 0u};
    ULONG num_seeds =
        (hash_id == PerfectHashHashMulshrolate4RXFunctionId) ? 5u : 3u;

    for (bool allow_assigned16 : {false, true}) {
      std::vector<ULONG> ref_indexes;
      uint64_t ref_attempts = 0;
      for (int mode = 0; mode < 4; ++mode) {
        PERFECT_HASH_TABLE_CREATE_FLAGS flags = {0};
        flags.NoFileIo = TRUE;
        flags.Quiet = TRUE;
        flags.DoNotTryUseHash16Impl = allow_assigned16 ? FALSE : TRUE;
        flags.HashAllKeysFirst = (mode > 0) ? TRUE : FALSE;
        flags.TryUseAvx2HashFunction = (mode >= 2) ? TRUE : FALSE;
        flags.TryUseAvx512HashFunction = (mode == 3) ? TRUE : FALSE;

        PERFECT_HASH_TABLE_CREATE_PARAMETER params[4] = {};
        params[0].Id = TableCreateParameterGraphImplId;
        params[0].AsULong = 3;
        params[1].Id = TableCreateParameterSeedsId;
        params[1].AsValueArray.Values = user_seeds;
        params[1].AsValueArray.NumberOfValues = num_seeds;
        params[1].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
        params[2].Id = TableCreateParameterRngId;
        params[2].AsRngId = PerfectHashRngPhilox43210Id;
        params[3].Id = TableCreateParameterRngSeedId;
        params[3].AsULongLong = 0x2021050819811025ULL;

        PERFECT_HASH_TABLE_CREATE_PARAMETERS create_params = {};
        create_params.SizeOfStruct = sizeof(create_params);
        create_params.NumberOfElements = 4;
        create_params.Params = params;

        void *raw_table = nullptr;
        ASSERT_GE(PhOnlineCreateRawTableWithConcurrency(
                      online_,
                      static_cast<uint32_t>(PerfectHashChm01AlgorithmId),
                      static_cast<uint32_t>(hash_id),
                      static_cast<uint32_t>(PerfectHashAndMaskFunctionId),
                      sizeof(ULONG),
                      static_cast<uint64_t>(keys.size()),
                      const_cast<ULONG *>(keys.data()),
                      &load_flags,
                      &flags,
                      &create_params,
                      1u,
                      &raw_table),
                  0);
        PH_ASSERT_NOT_NULL(raw_table);
        auto *table = reinterpret_cast<PPERFECT_HASH_TABLE>(raw_table);
        auto *shim = reinterpret_cast<PerfectHashTableShim *>(raw_table);
        PH_ONLINE_JIT_TABLE_INFO info = {};
        PH_ONLINE_JIT_TABLE fake_wrapper = {};
        fake_wrapper.Table = table;
        ASSERT_GE(PhOnlineJitGetTableInfo(&fake_wrapper, &info), 0);
        EXPECT_EQ((info.Seed3 & 0x0000FF00u), 0u);
        EXPECT_EQ((info.Seed3 & 0x00FF0000u), 0u);

        PH_ONLINE_JIT_TABLE_METRICS metrics = {};
        metrics.SizeOfStruct = sizeof(metrics);
        ASSERT_GE(PhOnlineGetRawTableMetrics(raw_table, &metrics), 0);

        std::vector<ULONG> cur_indexes(keys.size(), 0);
        for (size_t i = 0; i < keys.size(); ++i) {
          ASSERT_GE(shim->Vtbl->Index(table, keys[i], &cur_indexes[i]), 0);
        }
        if (mode == 0) {
          ref_indexes = std::move(cur_indexes);
          ref_attempts = metrics.NumberOfAttempts;
        } else {
          EXPECT_EQ(metrics.NumberOfAttempts, ref_attempts)
              << "Zero-rotate attempt mismatch hash=" << hash_id
              << " a16=" << allow_assigned16 << " mode=" << mode;
          EXPECT_EQ(cur_indexes, ref_indexes)
              << "Zero-rotate mismatch hash=" << hash_id
              << " a16=" << allow_assigned16 << " mode=" << mode;
        }
        shim->Vtbl->Release(table);
      }
    }
  }

  // Probe once on non-rotational MultiplyShiftRX whether RawDog vector
  // Index32x8 (Bipartite) and LLVM vector Index32x8 (Classic) are compiled in
  // and loadable/ISA-supported on this host.
  bool rawdog_x8_supported = false;
#if defined(PH_HAS_RAWDOG_JIT)
  {
    PERFECT_HASH_TABLE_CREATE_FLAGS probe_flags = {0};
    probe_flags.NoFileIo = TRUE;
    probe_flags.Quiet = TRUE;
    probe_flags.UseBipartiteGraph = TRUE;
    void *probe_raw = nullptr;
    ASSERT_GE(PhOnlineCreateRawTableWithConcurrency(
                  online_,
                  static_cast<uint32_t>(PerfectHashChm01AlgorithmId),
                  static_cast<uint32_t>(PerfectHashHashMultiplyShiftRXFunctionId),
                  static_cast<uint32_t>(PerfectHashAndMaskFunctionId),
                  sizeof(ULONG),
                  static_cast<uint64_t>(keys.size()),
                  const_cast<ULONG *>(keys.data()),
                  &load_flags,
                  &probe_flags,
                  nullptr,
                  1u,
                  &probe_raw),
              0);
    PH_ASSERT_NOT_NULL(probe_raw);
    auto *probe_tbl = reinterpret_cast<PPERFECT_HASH_TABLE>(probe_raw);
    auto *probe_shim = reinterpret_cast<PerfectHashTableShim *>(probe_raw);
    PERFECT_HASH_TABLE_COMPILE_FLAGS probe_rd = {0};
    probe_rd.Jit = TRUE;
    probe_rd.JitBackendRawDog = TRUE;
    probe_rd.JitIndex32x8 = TRUE;
    probe_rd.JitVectorIndex32x8 = TRUE;
    HRESULT probe_hr = online_->Vtbl->CompileTable(online_, probe_tbl, &probe_rd);
    if (probe_hr >= 0) {
      rawdog_x8_supported = true;
    } else {
      EXPECT_EQ(probe_hr, PH_E_NOT_IMPLEMENTED);
    }
    probe_shim->Vtbl->Release(probe_tbl);
  }
#endif

  bool llvm_x8_supported = false;
#if defined(PH_HAS_LLVM)
  {
    PERFECT_HASH_TABLE_CREATE_FLAGS probe_flags = {0};
    probe_flags.NoFileIo = TRUE;
    probe_flags.Quiet = TRUE;
    void *probe_raw = nullptr;
    ASSERT_GE(PhOnlineCreateRawTableWithConcurrency(
                  online_,
                  static_cast<uint32_t>(PerfectHashChm01AlgorithmId),
                  static_cast<uint32_t>(PerfectHashHashMultiplyShiftRXFunctionId),
                  static_cast<uint32_t>(PerfectHashAndMaskFunctionId),
                  sizeof(ULONG),
                  static_cast<uint64_t>(keys.size()),
                  const_cast<ULONG *>(keys.data()),
                  &load_flags,
                  &probe_flags,
                  nullptr,
                  1u,
                  &probe_raw),
              0);
    PH_ASSERT_NOT_NULL(probe_raw);
    auto *probe_tbl = reinterpret_cast<PPERFECT_HASH_TABLE>(probe_raw);
    auto *probe_shim = reinterpret_cast<PerfectHashTableShim *>(probe_raw);
    PERFECT_HASH_TABLE_COMPILE_FLAGS probe_llvm = {0};
    probe_llvm.Jit = TRUE;
    probe_llvm.JitBackendLlvm = TRUE;
    probe_llvm.JitIndex32x8 = TRUE;
    probe_llvm.JitVectorIndex32x8 = TRUE;
    HRESULT probe_hr =
        online_->Vtbl->CompileTable(online_, probe_tbl, &probe_llvm);
    if (probe_hr >= 0) {
      llvm_x8_supported = true;
    } else {
      EXPECT_EQ(probe_hr, PH_E_LLVM_BACKEND_NOT_FOUND);
    }
    probe_shim->Vtbl->Release(probe_tbl);
  }
#endif

  // Verify Bipartite + Classic zero-rotate / zero-xorshift parity across ALL
  // four rotational and xorshift hashes (Mulshrolate2RX, Mulshrolate4RX,
  // XorShiftMultiplyRX, and MultiplyXorShiftMultiplyRX) when one leg's count is
  // fixed to 0 (via Byte2 = 0x20 -> 0 or Byte3 = 0x20 -> 0) and the other leg's
  // count is fixed to 7, exercising Scalar, AVX2, AVX-512, RawDog JIT (scalar +
  // vector Index32x8), and LLVM JIT (vector Index32x8)!
  const PERFECT_HASH_HASH_FUNCTION_ID kRotateAndXorShiftHashes[] = {
      PerfectHashHashMulshrolate2RXFunctionId,
      PerfectHashHashMulshrolate4RXFunctionId,
      PerfectHashHashXorShiftMultiplyRXFunctionId,
      PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
  };
  for (PERFECT_HASH_HASH_FUNCTION_ID hash_id : kRotateAndXorShiftHashes) {
    for (ULONG seed3_mask : {0x00072000u, 0x00200700u}) {
      ULONG user_seeds[5] = {0u, 0u, seed3_mask, 0u, 0u};
      ULONG num_seeds =
          (hash_id == PerfectHashHashMulshrolate4RXFunctionId ||
           hash_id == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId)
              ? 5u
              : 3u;
      std::vector<ULONG> ref_indexes;
      uint64_t ref_attempts = 0;
      for (int mode = 0; mode < 4; ++mode) {
        PERFECT_HASH_TABLE_CREATE_FLAGS flags = {0};
        flags.NoFileIo = TRUE;
        flags.Quiet = TRUE;
        flags.UseBipartiteGraph = TRUE;
        flags.HashAllKeysFirst = (mode > 0) ? TRUE : FALSE;
        flags.TryUseAvx2HashFunction = (mode >= 2) ? TRUE : FALSE;
        flags.TryUseAvx512HashFunction = (mode == 3) ? TRUE : FALSE;

        PERFECT_HASH_TABLE_CREATE_PARAMETER params[4] = {};
        params[0].Id = TableCreateParameterGraphImplId;
        params[0].AsULong = 3;
        params[1].Id = TableCreateParameterSeedsId;
        params[1].AsValueArray.Values = user_seeds;
        params[1].AsValueArray.NumberOfValues = num_seeds;
        params[1].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
        params[2].Id = TableCreateParameterRngId;
        params[2].AsRngId = PerfectHashRngPhilox43210Id;
        params[3].Id = TableCreateParameterRngSeedId;
        params[3].AsULongLong = 0x2021050819811025ULL;

        PERFECT_HASH_TABLE_CREATE_PARAMETERS create_params = {};
        create_params.SizeOfStruct = sizeof(create_params);
        create_params.NumberOfElements = 4;
        create_params.Params = params;

        void *raw_table = nullptr;
        ASSERT_GE(PhOnlineCreateRawTableWithConcurrency(
                      online_,
                      static_cast<uint32_t>(PerfectHashChm01AlgorithmId),
                      static_cast<uint32_t>(hash_id),
                      static_cast<uint32_t>(PerfectHashAndMaskFunctionId),
                      sizeof(ULONG),
                      static_cast<uint64_t>(keys.size()),
                      const_cast<ULONG *>(keys.data()),
                      &load_flags,
                      &flags,
                      &create_params,
                      1u,
                      &raw_table),
                  0);
        PH_ASSERT_NOT_NULL(raw_table);
        auto *table = reinterpret_cast<PPERFECT_HASH_TABLE>(raw_table);
        auto *shim = reinterpret_cast<PerfectHashTableShim *>(raw_table);
        PH_ONLINE_JIT_TABLE_INFO info = {};
        PH_ONLINE_JIT_TABLE fake_wrapper = {};
        fake_wrapper.Table = table;
        ASSERT_GE(PhOnlineJitGetTableInfo(&fake_wrapper, &info), 0);
        if (seed3_mask == 0x00072000u) {
          EXPECT_EQ((info.Seed3 >> 8u) & 0xFFu, 0u);
          EXPECT_EQ((info.Seed3 >> 16u) & 0xFFu, 7u);
        } else {
          EXPECT_EQ((info.Seed3 >> 8u) & 0xFFu, 7u);
          EXPECT_EQ((info.Seed3 >> 16u) & 0xFFu, 0u);
        }

        PH_ONLINE_JIT_TABLE_METRICS metrics = {};
        metrics.SizeOfStruct = sizeof(metrics);
        ASSERT_GE(PhOnlineGetRawTableMetrics(raw_table, &metrics), 0);

        std::vector<ULONG> cur_indexes(keys.size(), 0);
        for (size_t i = 0; i < keys.size(); ++i) {
          ASSERT_GE(shim->Vtbl->Index(table, keys[i], &cur_indexes[i]), 0);
        }
        if (mode == 0) {
          ref_indexes = cur_indexes;
          ref_attempts = metrics.NumberOfAttempts;

          // Verify RawDog JIT (scalar + vector Index32x8) succeeds on this
          // Bipartite Rot==0 table whenever RawDog x8 vector ISA is available,
          // and verify LLVM JIT explicitly rejects Bipartite tables with
          // PH_E_NOT_IMPLEMENTED.
          {
            PERFECT_HASH_TABLE_COMPILE_FLAGS rd_flags = {0};
            rd_flags.Jit = TRUE;
            rd_flags.JitBackendRawDog = TRUE;
            rd_flags.JitIndex32x8 = TRUE;
            rd_flags.JitVectorIndex32x8 = TRUE;
            HRESULT rd_hr =
                online_->Vtbl->CompileTable(online_, table, &rd_flags);
            if (rawdog_x8_supported) {
              ASSERT_GE(rd_hr, 0);
              for (size_t i = 0; i < keys.size(); ++i) {
                ULONG jidx = 0;
                ASSERT_GE(shim->Vtbl->Index(table, keys[i], &jidx), 0);
                EXPECT_EQ(jidx, ref_indexes[i]);
              }
              PPERFECT_HASH_TABLE_JIT_INTERFACE jit_if = nullptr;
#ifdef PH_WINDOWS
              HRESULT qi_hr = shim->Vtbl->QueryInterface(
                  table,
                  IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
                  reinterpret_cast<void **>(&jit_if));
#else
              HRESULT qi_hr = shim->Vtbl->QueryInterface(
                  table,
                  &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
                  reinterpret_cast<void **>(&jit_if));
#endif
              PH_ASSERT_SUCCEEDED(qi_hr);
              PH_ASSERT_NOT_NULL(jit_if);
              ULONG out8[8] = {};
              ASSERT_GE(jit_if->Vtbl->Index32x8(
                            jit_if,
                            keys[0], keys[1], keys[2], keys[3],
                            keys[4], keys[5], keys[6], keys[7],
                            &out8[0], &out8[1], &out8[2], &out8[3],
                            &out8[4], &out8[5], &out8[6], &out8[7]),
                        0);
              for (size_t lane = 0; lane < 8; ++lane) {
                EXPECT_EQ(out8[lane], ref_indexes[lane]);
              }
              jit_if->Vtbl->Release(jit_if);
            } else {
              EXPECT_EQ(rd_hr, PH_E_NOT_IMPLEMENTED);
            }

            PERFECT_HASH_TABLE_COMPILE_FLAGS llvm_bip_flags = {0};
            llvm_bip_flags.Jit = TRUE;
            llvm_bip_flags.JitBackendLlvm = TRUE;
            llvm_bip_flags.JitIndex32x8 = TRUE;
            llvm_bip_flags.JitVectorIndex32x8 = TRUE;
            HRESULT llvm_bip_hr =
                online_->Vtbl->CompileTable(online_, table, &llvm_bip_flags);
            if (llvm_x8_supported) {
              EXPECT_EQ(llvm_bip_hr, PH_E_NOT_IMPLEMENTED);
            } else {
              EXPECT_TRUE(llvm_bip_hr == PH_E_NOT_IMPLEMENTED ||
                          llvm_bip_hr == PH_E_LLVM_BACKEND_NOT_FOUND);
            }
          }

          // Also solve an ordinary Classic (non-bipartite) Rot==0 table so
          // LLVM JIT vector Index32x8 parity is genuinely compiled and tested!
          {
            PERFECT_HASH_TABLE_CREATE_FLAGS classic_flags = {0};
            classic_flags.NoFileIo = TRUE;
            classic_flags.Quiet = TRUE;
            classic_flags.HashAllKeysFirst = TRUE;
            void *classic_raw = nullptr;
            ASSERT_GE(PhOnlineCreateRawTableWithConcurrency(
                          online_,
                          static_cast<uint32_t>(PerfectHashChm01AlgorithmId),
                          static_cast<uint32_t>(hash_id),
                          static_cast<uint32_t>(PerfectHashAndMaskFunctionId),
                          sizeof(ULONG),
                          static_cast<uint64_t>(keys.size()),
                          const_cast<ULONG *>(keys.data()),
                          &load_flags,
                          &classic_flags,
                          &create_params,
                          1u,
                          &classic_raw),
                      0);
            PH_ASSERT_NOT_NULL(classic_raw);
            auto *classic_tbl = reinterpret_cast<PPERFECT_HASH_TABLE>(classic_raw);
            auto *classic_shim = reinterpret_cast<PerfectHashTableShim *>(classic_raw);
            std::vector<ULONG> classic_ref(keys.size(), 0);
            for (size_t i = 0; i < keys.size(); ++i) {
              ASSERT_GE(classic_shim->Vtbl->Index(classic_tbl, keys[i], &classic_ref[i]), 0);
            }

            PERFECT_HASH_TABLE_COMPILE_FLAGS llvm_flags = {0};
            llvm_flags.Jit = TRUE;
            llvm_flags.JitBackendLlvm = TRUE;
            llvm_flags.JitIndex32x8 = TRUE;
            llvm_flags.JitVectorIndex32x8 = TRUE;
            HRESULT llvm_hr =
                online_->Vtbl->CompileTable(online_, classic_tbl, &llvm_flags);
            if (llvm_x8_supported) {
              ASSERT_GE(llvm_hr, 0);
              for (size_t i = 0; i < keys.size(); ++i) {
                ULONG lidx = 0;
                ASSERT_GE(classic_shim->Vtbl->Index(classic_tbl, keys[i], &lidx), 0);
                EXPECT_EQ(lidx, classic_ref[i]);
              }
              PPERFECT_HASH_TABLE_JIT_INTERFACE llvm_jit_if = nullptr;
#ifdef PH_WINDOWS
              HRESULT llvm_qi_hr = classic_shim->Vtbl->QueryInterface(
                  classic_tbl,
                  IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
                  reinterpret_cast<void **>(&llvm_jit_if));
#else
              HRESULT llvm_qi_hr = classic_shim->Vtbl->QueryInterface(
                  classic_tbl,
                  &IID_PERFECT_HASH_TABLE_JIT_INTERFACE,
                  reinterpret_cast<void **>(&llvm_jit_if));
#endif
              PH_ASSERT_SUCCEEDED(llvm_qi_hr);
              PH_ASSERT_NOT_NULL(llvm_jit_if);
              ULONG llvm_out8[8] = {};
              ASSERT_GE(llvm_jit_if->Vtbl->Index32x8(
                            llvm_jit_if,
                            keys[0], keys[1], keys[2], keys[3],
                            keys[4], keys[5], keys[6], keys[7],
                            &llvm_out8[0], &llvm_out8[1], &llvm_out8[2], &llvm_out8[3],
                            &llvm_out8[4], &llvm_out8[5], &llvm_out8[6], &llvm_out8[7]),
                        0);
              for (size_t lane = 0; lane < 8; ++lane) {
                EXPECT_EQ(llvm_out8[lane], classic_ref[lane]);
              }
              llvm_jit_if->Vtbl->Release(llvm_jit_if);
            } else {
              EXPECT_EQ(llvm_hr, PH_E_LLVM_BACKEND_NOT_FOUND);
            }
            classic_shim->Vtbl->Release(classic_tbl);
          }
        } else {
          EXPECT_EQ(metrics.NumberOfAttempts, ref_attempts);
          EXPECT_EQ(cur_indexes, ref_indexes);
        }
        shim->Vtbl->Release(table);
      }
    }
  }
}

TEST_F(PerfectHashOnlineTests, HighDegreeStarHubPackedVertices3Promotion) {
  // 600 keys with DoNotTryUseHash16Impl=TRUE uses PackedVertices3 (Degree8).
  // Setting MultiplyShiftR Seed3.Byte2 = 31 forces Vertex2 into {0, 1}, so
  // vertices 0 and 1 receive ~300 incident edges each (>255), exercising
  // GraphPromotePackedVertices3 in both InlineAddKeys and HashKeysThenAdd3.
  std::vector<ULONG> keys;
  keys.reserve(600);
  for (ULONG i = 1; i <= 600; ++i) {
    keys.push_back(i);
  }

  PERFECT_HASH_KEYS_LOAD_FLAGS load_flags = {0};
  load_flags.KeysAreSorted = TRUE;

  // 600 keys -> 1024 edges -> 2048 vertices (11 bits, shift = 21).
  ULONG seeds[3] = {0, 0, (31u << 8) | 21u};
  bool found = false;
  for (uint32_t trial = 1; trial <= 4096 && !found; ++trial) {
    seeds[0] = (trial * 0x9E3779B1u) | 1u;
    seeds[1] = (trial * 0x85EBCA77u) | 1u;

    PERFECT_HASH_TABLE_CREATE_FLAGS flags = {0};
    flags.NoFileIo = TRUE;
    flags.Quiet = TRUE;
    flags.DoNotTryUseHash16Impl = TRUE;
    flags.HashAllKeysFirst = TRUE;
    flags.TryUseAvx2HashFunction = TRUE;
    flags.TryUseAvx512HashFunction = TRUE;

    PERFECT_HASH_TABLE_CREATE_PARAMETER params[2] = {};
    params[0].Id = TableCreateParameterGraphImplId;
    params[0].AsULong = 3;
    params[1].Id = TableCreateParameterSeedsId;
    params[1].AsValueArray.Values = seeds;
    params[1].AsValueArray.NumberOfValues = 3;
    params[1].AsValueArray.ValueSizeInBytes = sizeof(ULONG);

    PERFECT_HASH_TABLE_CREATE_PARAMETERS create_params = {};
    create_params.SizeOfStruct = sizeof(create_params);
    create_params.NumberOfElements = 2;
    create_params.Params = params;

    PPERFECT_HASH_TABLE table = nullptr;
    if (online_->Vtbl->CreateTableFromKeys(
            online_,
            PerfectHashChm01AlgorithmId,
            PerfectHashHashMultiplyShiftRFunctionId,
            PerfectHashAndMaskFunctionId,
            sizeof(ULONG),
            keys.size(),
            keys.data(),
            &load_flags,
            &flags,
            &create_params,
            &table) >= 0 &&
        table != nullptr) {
      reinterpret_cast<PerfectHashTableShim *>(table)->Vtbl->Release(table);
      found = true;
    }
  }
  ASSERT_TRUE(found) << "Expected a valid high-degree star-hub graph solution";

  std::vector<ULONG> ref_indexes;
  for (BOOLEAN hash_all_first : {FALSE, TRUE}) {
    PERFECT_HASH_TABLE_CREATE_FLAGS flags = {0};
    flags.NoFileIo = TRUE;
    flags.Quiet = TRUE;
    flags.DoNotTryUseHash16Impl = TRUE;
    flags.HashAllKeysFirst = hash_all_first;
    flags.TryUseAvx2HashFunction = hash_all_first;
    flags.TryUseAvx512HashFunction = hash_all_first;

    PERFECT_HASH_TABLE_CREATE_PARAMETER params[2] = {};
    params[0].Id = TableCreateParameterGraphImplId;
    params[0].AsULong = 3;
    params[1].Id = TableCreateParameterSeedsId;
    params[1].AsValueArray.Values = seeds;
    params[1].AsValueArray.NumberOfValues = 3;
    params[1].AsValueArray.ValueSizeInBytes = sizeof(ULONG);

    PERFECT_HASH_TABLE_CREATE_PARAMETERS create_params = {};
    create_params.SizeOfStruct = sizeof(create_params);
    create_params.NumberOfElements = 2;
    create_params.Params = params;

    PPERFECT_HASH_TABLE table = nullptr;
    ASSERT_GE(online_->Vtbl->CreateTableFromKeys(
                  online_,
                  PerfectHashChm01AlgorithmId,
                  PerfectHashHashMultiplyShiftRFunctionId,
                  PerfectHashAndMaskFunctionId,
                  sizeof(ULONG),
                  keys.size(),
                  keys.data(),
                  &load_flags,
                  &flags,
                  &create_params,
                  &table),
              0);
    PH_ASSERT_NOT_NULL(table);
    auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

    std::vector<ULONG> indexes(keys.size(), 0);
    std::unordered_set<ULONG> seen;
    for (size_t i = 0; i < keys.size(); ++i) {
      ASSERT_GE(shim->Vtbl->Index(table, keys[i], &indexes[i]), 0);
      EXPECT_TRUE(seen.insert(indexes[i]).second);
    }
    if (ref_indexes.empty()) {
      ref_indexes = std::move(indexes);
    } else {
      EXPECT_EQ(indexes, ref_indexes);
    }
    shim->Vtbl->Release(table);
  }
}

TEST_F(PerfectHashOnlineTests, KeysLoadLinearFlagTracksContiguousRange) {
  namespace fs = std::filesystem;
  const fs::path temp_keys_path =
      fs::temp_directory_path() /
      ("ph_linear_flag_" + std::to_string(std::random_device{}()) + ".keys");

  auto check_linear = [&](const std::vector<ULONG> &input_keys,
                          bool preserve_order,
                          bool expected_linear) {
    {
      std::ofstream out(temp_keys_path, std::ios::binary | std::ios::trunc);
      ASSERT_TRUE(static_cast<bool>(out));
      out.write(reinterpret_cast<const char *>(input_keys.data()),
                static_cast<std::streamsize>(input_keys.size() * sizeof(ULONG)));
    }

    PPERFECT_HASH_KEYS keys_obj = nullptr;
    const HRESULT create_keys_hr = classFactory_->Vtbl->CreateInstance(
        classFactory_,
        nullptr,
#ifdef PH_WINDOWS
        IID_PERFECT_HASH_KEYS,
#else
        &IID_PERFECT_HASH_KEYS,
#endif
        reinterpret_cast<void **>(&keys_obj));
    PH_ASSERT_SUCCEEDED(create_keys_hr);
    PH_ASSERT_NOT_NULL(keys_obj);

    PERFECT_HASH_KEYS_LOAD_FLAGS load_flags = {0};
    if (preserve_order) {
      load_flags.PreserveKeyOrder = TRUE;
    }

    std::wstring wide_path = temp_keys_path.wstring();
    UNICODE_STRING path_string = {};
    path_string.Length = static_cast<USHORT>(wide_path.size() * sizeof(WCHAR));
    path_string.MaximumLength = path_string.Length + sizeof(WCHAR);
    path_string.Buffer = wide_path.data();

    ASSERT_GE(keys_obj->Vtbl->Load(keys_obj,
                                   &load_flags,
                                   &path_string,
                                   sizeof(ULONG)),
              0);
    PERFECT_HASH_KEYS_FLAGS keys_flags = {0};
    ASSERT_GE(keys_obj->Vtbl->GetFlags(keys_obj,
                                       sizeof(keys_flags),
                                       &keys_flags),
              0);
    EXPECT_EQ(keys_flags.Linear != FALSE, expected_linear);
    keys_obj->Vtbl->Release(keys_obj);
  };

  check_linear({10, 11, 12, 13}, false, true);
  check_linear({13, 10, 12, 11}, true, true);
  check_linear({10, 11, 12, 14}, false, false);
  check_linear({14, 10, 12, 11}, true, false);

  std::error_code ec;
  fs::remove(temp_keys_path, ec);
}

#ifdef PH_USE_CUDA
TEST_F(PerfectHashOnlineTests, CudaChm02ParallelPeelingAndAssignBijection) {
  // Verify Chm02 CUDA parallel peeling + reverse assignment across:
  //   1. Sparse 16-bit graph (64 keys -> heavy K_2 isolated-edge components)
  //   2. Medium 32-bit graph (33,000 keys -> > 65,536 vertices)
  //   3. SkipMemoryCoverageInFirstGraphWinsMode both OFF and ON
  //   4. Both cooperative-grid and multi-launch fallback modes
  const char *prev_env = std::getenv("PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK");
  const std::string saved_env = prev_env ? prev_env : "";
  const bool had_env = (prev_env != nullptr);
  auto set_fallback_env = [](const char *val) {
#ifdef PH_WINDOWS
    _putenv_s("PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK", val ? val : "");
#else
    if (val) {
      setenv("PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK", val, 1);
    } else {
      unsetenv("PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK");
    }
#endif
  };
  struct EnvGuard {
    bool had;
    std::string saved;
    decltype(set_fallback_env) setter;
    ~EnvGuard() { setter(had ? saved.c_str() : nullptr); }
  } env_guard{had_env, saved_env, set_fallback_env};

  for (bool force_fallback : {false, true}) {
    set_fallback_env(force_fallback ? "1" : "0");
    for (size_t key_count : {static_cast<size_t>(64), static_cast<size_t>(33000)}) {
      std::vector<ULONG> keys;
      keys.reserve(key_count);
      for (uint32_t i = 1; keys.size() < key_count; ++i) {
        uint32_t k = (i * 2654435761u) ^ 0x13579BDFu;
        if (k != 0u && k != 0xFFFFFFFFu) {
          keys.push_back(k);
        }
      }
      std::sort(keys.begin(), keys.end());

      for (BOOLEAN skip_cov : {FALSE, TRUE}) {
        if (force_fallback && skip_cov == TRUE) {
          continue;
        }
        PERFECT_HASH_KEYS_LOAD_FLAGS load_flags = {0};
        load_flags.KeysAreSorted = TRUE;

        PERFECT_HASH_TABLE_CREATE_FLAGS flags = {0};
        flags.NoFileIo = TRUE;
        flags.Quiet = TRUE;
        flags.SkipMemoryCoverageInFirstGraphWinsMode = skip_cov;

        PERFECT_HASH_TABLE_CREATE_PARAMETER params[2] = {};
        params[0].Id = TableCreateParameterCuConcurrencyId;
        params[0].AsULong = 1;
        params[1].Id = TableCreateParameterRngId;
        params[1].AsRngId = PerfectHashRngPhilox43210Id;

        PERFECT_HASH_TABLE_CREATE_PARAMETERS create_params = {};
        create_params.SizeOfStruct = sizeof(create_params);
        create_params.NumberOfElements = 2;
        create_params.Params = params;

        for (auto cu_hash_id :
             {PerfectHashHashMulshrolate4RXFunctionId,
              PerfectHashHashXorShiftMultiplyRXFunctionId}) {
          PPERFECT_HASH_TABLE table = nullptr;
          HRESULT hr = PhOnlineCreateRawTableWithConcurrency(
              online_,
              PerfectHashChm02AlgorithmId,
              cu_hash_id,
              PerfectHashAndMaskFunctionId,
              sizeof(ULONG),
              keys.size(),
              keys.data(),
              &load_flags,
              &flags,
              &create_params,
              1,
              reinterpret_cast<void **>(&table));
          if (hr == PH_E_NVCUDA_DLL_LOAD_LIBRARY_FAILED ||
              hr == PH_E_PERFECT_HASH_CUDA_DLL_LOAD_LIBRARY_FAILED ||
              hr == PH_E_CUDA_DRIVER_API_CALL_FAILED) {
            GTEST_SKIP() << "CUDA runtime/device unavailable on host (hr=0x"
                         << std::hex << static_cast<uint32_t>(hr) << ")";
          }
          ASSERT_EQ(hr, S_OK) << "key_count=" << key_count
                              << " hash=" << static_cast<int>(cu_hash_id)
                              << " skip_cov=" << static_cast<int>(skip_cov)
                              << " force_fallback=" << force_fallback;
          PH_ASSERT_NOT_NULL(table);
          auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

          std::vector<uint8_t> seen(keys.size(), 0);
          for (size_t i = 0; i < keys.size(); ++i) {
            ULONG idx = 0xFFFFFFFFu;
            ASSERT_GE(shim->Vtbl->Index(table, keys[i], &idx), 0);
            ASSERT_LT(idx, keys.size());
            EXPECT_EQ(seen[idx], 0u) << "Duplicate index " << idx;
            seen[idx] = 1u;
          }
          shim->Vtbl->Release(table);
        }
      }
    }
  }
}
#endif

TEST_F(PerfectHashOnlineTests, BipartiteAndFastRangeScalarVsAvx2VsAvx512HashKeysParity) {
  const PERFECT_HASH_HASH_FUNCTION_ID kHashes[6] = {
      PerfectHashHashMultiplyShiftRFunctionId,
      PerfectHashHashMultiplyShiftRXFunctionId,
      PerfectHashHashMulshrolate2RXFunctionId,
      PerfectHashHashMulshrolate4RXFunctionId,
      PerfectHashHashXorShiftMultiplyRXFunctionId,
      PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
  };

  // Test both 257 keys (16-bit solver) and 32769 keys (32-bit solver + Assigned16 output in FastRange),
  // both containing literal key 0 at index 0.
  for (size_t key_count : {size_t{257}, size_t{32769}}) {
    std::vector<ULONG> keys;
    keys.reserve(key_count);
    keys.push_back(0u);
    for (ULONG i = 1; keys.size() < key_count; ++i) {
      ULONG k = (i * 2654435761u) ^ 0x7F4A7C15u;
      if (k != 0u && k != 0xFFFFFFFFu) {
        keys.push_back(k);
      }
    }
    std::sort(keys.begin(), keys.end());

    PERFECT_HASH_KEYS_LOAD_FLAGS load_flags = {0};
    load_flags.KeysAreSorted = TRUE;

    for (auto hash_id : kHashes) {
      // To keep test runtime sub-second on 32769 keys across 6 hashes, test all 6 hashes on 257 keys
      // and MultiplyShiftR + Mulshrolate4RX + XorShiftMultiplyRX across all 4 modes on 32769 keys.
      if (key_count > 1000 &&
          hash_id != PerfectHashHashMultiplyShiftRFunctionId &&
          hash_id != PerfectHashHashMulshrolate4RXFunctionId &&
          hash_id != PerfectHashHashXorShiftMultiplyRXFunctionId) {
        continue;
      }

      for (int layout : {0, 1, 2}) {
        const bool use_fast_range = layout == 1;
        const bool asymmetric = layout == 2;
        // First solve once with fixed RNG seed to obtain a valid deterministic seed vector.
        PERFECT_HASH_TABLE_CREATE_FLAGS solve_flags = {0};
        solve_flags.NoFileIo = TRUE;
        solve_flags.Quiet = TRUE;
        solve_flags.UseBipartiteGraph = TRUE;
        solve_flags.UseFastRange = use_fast_range;

        ULONGLONG rng_seed = 0x123456789ABCDEF0ULL;
        PERFECT_HASH_TABLE_CREATE_PARAMETER solve_params[4] = {};
        solve_params[0].Id = TableCreateParameterGraphImplId;
        solve_params[0].AsULong = 3;
        solve_params[1].Id = TableCreateParameterRngId;
        solve_params[1].AsRngId = PerfectHashRngPhilox43210Id;
        solve_params[2].Id = TableCreateParameterRngSeedId;
        solve_params[2].AsULongLong = rng_seed;
        solve_params[3].Id = TableCreateParameterFastRangeBank1RatioId;
        solve_params[3].AsDouble = 0.44;

        PERFECT_HASH_TABLE_CREATE_PARAMETERS solve_create_params = {};
        solve_create_params.SizeOfStruct = sizeof(solve_create_params);
        solve_create_params.NumberOfElements = asymmetric ? 4 : 3;
        solve_create_params.Params = solve_params;

        PPERFECT_HASH_TABLE solved_table = nullptr;
        ASSERT_GE(PhOnlineCreateRawTableWithConcurrency(
                      online_,
                      PerfectHashChm01AlgorithmId,
                      hash_id,
                      PerfectHashAndMaskFunctionId,
                      sizeof(ULONG),
                      keys.size(),
                      keys.data(),
                      &load_flags,
                      &solve_flags,
                      &solve_create_params,
                      1,
                      reinterpret_cast<void **>(&solved_table)),
                  0)
            << "key_count=" << key_count << " hash=" << hash_id
            << " layout=" << layout;
        PH_ASSERT_NOT_NULL(solved_table);

        // Extract winning seeds via PhOnlineJit table info or replay identical RNG seed across 4 SIMD modes!
        auto *solved_shim = reinterpret_cast<PerfectHashTableShim *>(solved_table);
        if (asymmetric) {
          PH_ONLINE_JIT_TABLE_METRICS metrics = {};
          ASSERT_EQ(S_OK, PhOnlineGetRawTableMetrics(solved_table, &metrics));
          EXPECT_TRUE(metrics.Flags.Bipartite);
          EXPECT_TRUE(metrics.Flags.FastRange);
          EXPECT_TRUE(metrics.Flags.CacheSkew);
          PH_ONLINE_JIT_TABLE wrapper{};
          wrapper.Table = solved_table;
          PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR descriptor{};
          descriptor.SizeOfStruct = sizeof(descriptor);
          ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(&wrapper, &descriptor),
                    S_OK);
          EXPECT_NE(descriptor.SecondOffset, descriptor.Info.HashMask);
        }
        std::vector<ULONG> ref_indexes(keys.size(), 0);
        for (size_t i = 0; i < keys.size(); ++i) {
          ASSERT_GE(solved_shim->Vtbl->Index(solved_table, keys[i], &ref_indexes[i]), 0);
        }
        if (asymmetric) {
          PERFECT_HASH_TABLE_COMPILE_FLAGS compile = {};
          compile.Jit = TRUE;
          compile.JitBackendRawDog = TRUE;
#if defined(PH_HAS_RAWDOG_JIT)
          ASSERT_EQ(S_OK, online_->Vtbl->CompileTable(online_, solved_table,
                                                     &compile));
          for (size_t i = 0; i < keys.size(); ++i) {
            ULONG slot = 0;
            ASSERT_EQ(S_OK, solved_shim->Vtbl->Index(solved_table, keys[i], &slot));
            ASSERT_EQ(slot, ref_indexes[i]);
          }
#else
          EXPECT_EQ(PH_E_NOT_IMPLEMENTED,
                    online_->Vtbl->CompileTable(online_, solved_table, &compile));
#endif
        }
        solved_shim->Vtbl->Release(solved_table);

        // Replay with identical single-threaded deterministic Philox RNG across:
        //   mode 0: DoNotHashAllKeysFirst (inline scalar AddKeys)
        //   mode 1: HashAllKeysFirst scalar (AVX2=OFF, AVX512=OFF)
        //   mode 2: HashAllKeysFirst AVX2   (AVX2=ON,  AVX512=OFF)
        //   mode 3: HashAllKeysFirst AVX512 (AVX2=ON,  AVX512=ON)
        for (int mode = 0; mode < 4; ++mode) {
          PERFECT_HASH_TABLE_CREATE_FLAGS flags = {0};
          flags.NoFileIo = TRUE;
          flags.Quiet = TRUE;
          flags.UseBipartiteGraph = TRUE;
          flags.UseFastRange = use_fast_range;
          flags.HashAllKeysFirst = (mode > 0) ? TRUE : FALSE;
          flags.TryUseAvx2HashFunction = (mode >= 2) ? TRUE : FALSE;
          flags.TryUseAvx512HashFunction = (mode == 3) ? TRUE : FALSE;

          PPERFECT_HASH_TABLE table = nullptr;
          ASSERT_GE(PhOnlineCreateRawTableWithConcurrency(
                        online_,
                        PerfectHashChm01AlgorithmId,
                        hash_id,
                        PerfectHashAndMaskFunctionId,
                        sizeof(ULONG),
                        keys.size(),
                        keys.data(),
                        &load_flags,
                        &flags,
                        &solve_create_params,
                        1,
                        reinterpret_cast<void **>(&table)),
                    0)
              << "key_count=" << key_count << " hash=" << hash_id
              << " layout=" << layout
              << " mode=" << mode;
          PH_ASSERT_NOT_NULL(table);
          auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

          std::vector<ULONG> cur_indexes(keys.size(), 0);
          for (size_t i = 0; i < keys.size(); ++i) {
            ASSERT_GE(shim->Vtbl->Index(table, keys[i], &cur_indexes[i]), 0);
          }
          EXPECT_EQ(cur_indexes, ref_indexes)
              << "SIMD parity mismatch key_count=" << key_count
              << " hash=" << hash_id
              << " layout=" << layout
              << " mode=" << mode;
          shim->Vtbl->Release(table);
        }
      }
    }
  }
}

TEST_F(PerfectHashOnlineTests, FastRangePht1SaveAndLoadRoundTrip32769And65536) {
  namespace fs = std::filesystem;
  const auto unique_tag =
      std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()) +
      "_" + std::to_string(reinterpret_cast<uintptr_t>(this));
  const fs::path base_dir =
      fs::temp_directory_path() /
      ("perfecthash_fastrange_pht1_roundtrip_" + unique_tag);
  std::error_code ec;
  fs::create_directories(base_dir, ec);
  struct ScopedDirCleanup {
    fs::path dir;
    ~ScopedDirCleanup() {
      std::error_code rm_ec;
      fs::remove_all(dir, rm_ec);
    }
  } cleanup{base_dir};

  struct FastRangePht1Case {
    size_t key_count;
    const char *hash_name;
  };
  const FastRangePht1Case pht1_cases[] = {
      {31016, "Mulshrolate4RX"},
      {32769, "Mulshrolate4RX"},
      {65536, "Mulshrolate4RX"},
      {65536, "XorShiftMultiplyRX"},
  };

  for (const auto &pht1_case : pht1_cases) {
    const size_t key_count = pht1_case.key_count;
    const char *hash_name = pht1_case.hash_name;
    std::vector<ULONG> keys;
    keys.reserve(key_count);
    keys.push_back(0u);
    for (ULONG i = 1; keys.size() < key_count; ++i) {
      ULONG k = (i * 2654435761u) ^ 0x5A5A5A5Au;
      if (k != 0u && k != 0xFFFFFFFFu) {
        keys.push_back(k);
      }
    }
    std::sort(keys.begin(), keys.end());

    const fs::path case_dir =
        base_dir / (std::string(hash_name) + "_" + std::to_string(key_count));
    const fs::path out_dir = case_dir / "out";
    fs::create_directories(out_dir, ec);
    const fs::path keys_path =
        case_dir / ("FastRangeKeys" + std::to_string(key_count) + ".keys");
    {
      std::ofstream out_keys(keys_path, std::ios::binary);
      ASSERT_TRUE(static_cast<bool>(out_keys));
      out_keys.write(reinterpret_cast<const char *>(keys.data()),
                     static_cast<std::streamsize>(keys.size() * sizeof(ULONG)));
      ASSERT_TRUE(static_cast<bool>(out_keys));
    }

    PPERFECT_HASH_CONTEXT context = nullptr;
    const HRESULT create_ctx_hr = classFactory_->Vtbl->CreateInstance(
        classFactory_,
        nullptr,
#ifdef PH_WINDOWS
        IID_PERFECT_HASH_CONTEXT,
#else
        &IID_PERFECT_HASH_CONTEXT,
#endif
        reinterpret_cast<void **>(&context));
    PH_ASSERT_SUCCEEDED(create_ctx_hr);
    PH_ASSERT_NOT_NULL(context);

    std::vector<std::string> args = {
        "PerfectHashCreate",
        keys_path.string(),
        out_dir.string(),
        "Chm01",
        hash_name,
        "And",
        "4",
        "--Quiet",
        "--UseFastRange",
    };
    if (key_count == 31016) {
      // Exercise 32-bit vertex pairs with a 16-bit emitted array.
      args.insert(args.end(), {"--BinaryOnly", "--FastRangeBank1Ratio=1.00",
                               "--FastRangeBank2Ratio=1.50",
                               "--MaxSolveAttempts=4096",
                               "--DisableCacheSkew"});
    }

#ifdef PH_WINDOWS
    std::vector<std::wstring> wide_args;
    std::wstring cmdline;
    for (size_t i = 0; i < args.size(); ++i) {
      if (i > 0) {
        cmdline.push_back(L' ');
      }
      wide_args.emplace_back(args[i].begin(), args[i].end());
      cmdline.append(wide_args.back());
    }
    std::vector<PWSTR> argvw;
    for (auto &w : wide_args) {
      argvw.push_back(const_cast<PWSTR>(w.c_str()));
    }
    HRESULT create_hr = context->Vtbl->TableCreateArgvW(
        context,
        static_cast<ULONG>(argvw.size()),
        argvw.data(),
        const_cast<PWSTR>(cmdline.c_str()));
#else
    std::vector<char *> argva;
    for (auto &a : args) {
      argva.push_back(const_cast<char *>(a.c_str()));
    }
    HRESULT create_hr = context->Vtbl->TableCreateArgvA(
        context, static_cast<ULONG>(argva.size()), argva.data());
#endif
    context->Vtbl->Release(context);
    ASSERT_EQ(create_hr, S_OK) << "key_count=" << key_count;

    // Locate the saved .pht1 file under out_dir.
    fs::path pht1_path;
    for (const auto &entry : fs::recursive_directory_iterator(out_dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".pht1") {
        pht1_path = entry.path();
        break;
      }
    }
    ASSERT_FALSE(pht1_path.empty()) << "Expected .pht1 file for " << key_count;

    // Load the .pht1 via a fresh PERFECT_HASH_TABLE instance.
    PPERFECT_HASH_TABLE loaded_table = nullptr;
    const HRESULT create_loaded_hr = classFactory_->Vtbl->CreateInstance(
        classFactory_,
        nullptr,
#ifdef PH_WINDOWS
        IID_PERFECT_HASH_TABLE,
#else
        &IID_PERFECT_HASH_TABLE,
#endif
        reinterpret_cast<void **>(&loaded_table));
    PH_ASSERT_SUCCEEDED(create_loaded_hr);
    PH_ASSERT_NOT_NULL(loaded_table);
    auto *loaded_shim = reinterpret_cast<PerfectHashTableShim *>(loaded_table);

    const std::string pht1_narrow = pht1_path.string();
    std::wstring pht1_wide(pht1_narrow.begin(), pht1_narrow.end());
    UNICODE_STRING table_path_u = {};
    table_path_u.Length =
        static_cast<USHORT>(pht1_wide.size() * sizeof(WCHAR));
    table_path_u.MaximumLength =
        static_cast<USHORT>((pht1_wide.size() + 1) * sizeof(WCHAR));
    table_path_u.Buffer = const_cast<PWSTR>(pht1_wide.c_str());

    HRESULT load_hr = loaded_shim->Vtbl->Load(
        loaded_table, nullptr, &table_path_u, nullptr);
    ASSERT_EQ(load_hr, S_OK) << "Load failed for key_count=" << key_count;

    PH_ONLINE_JIT_TABLE_METRICS loaded_metrics = {};
    loaded_metrics.SizeOfStruct = sizeof(loaded_metrics);
    ASSERT_GE(PhOnlineGetRawTableMetrics(loaded_table, &loaded_metrics), 0);
    EXPECT_EQ(loaded_metrics.AssignedElementSizeInBytes, 2u)
        << "Expected 16-bit Assigned16 table at key_count=" << key_count;
    EXPECT_EQ(loaded_metrics.NumberOfKeys, key_count);
    if (key_count == 31016) {
      EXPECT_GT(loaded_metrics.NumberOfTableElements, 65536u);
      EXPECT_TRUE(loaded_metrics.Flags.Bipartite);
      EXPECT_TRUE(loaded_metrics.Flags.FastRange);
      EXPECT_FALSE(loaded_metrics.Flags.CacheSkew);
      PH_ONLINE_JIT_TABLE wrapper{};
      wrapper.Table = loaded_table;
      PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR descriptor{};
      descriptor.SizeOfStruct = sizeof(descriptor);
      ASSERT_EQ(PhOnlineJitGetCudaTableDescriptor(&wrapper, &descriptor), S_OK);
      EXPECT_NE(descriptor.SecondOffset, descriptor.Info.HashMask);
    }

    std::vector<uint8_t> seen(key_count, 0);
    for (size_t i = 0; i < key_count; ++i) {
      ULONG idx = 0xFFFFFFFFu;
      ASSERT_GE(loaded_shim->Vtbl->Index(loaded_table, keys[i], &idx), 0);
      ASSERT_LT(idx, key_count) << "key_count=" << key_count << " i=" << i;
      EXPECT_EQ(seen[idx], 0u) << "collision at idx=" << idx;
      seen[idx] = 1u;
    }

    loaded_shim->Vtbl->Release(loaded_table);

    // Also verify legacy AssignedElementSizeInBytes == 0 still loads cleanly
    // while a mismatched AssignedElementSizeInBytes (e.g. 8) is rejected with
    // PH_E_INVARIANT_CHECK_FAILED.
    if (key_count == 32769) {
      const fs::path info_stream_path(pht1_path.string() + ":Info");
      std::ifstream info_in(info_stream_path, std::ios::binary | std::ios::ate);
      ASSERT_TRUE(static_cast<bool>(info_in));
      const std::streamsize info_len = info_in.tellg();
      ASSERT_GE(info_len, static_cast<std::streamsize>(36 * sizeof(uint32_t)));
      std::vector<uint32_t> orig_words(
          static_cast<size_t>(info_len / sizeof(uint32_t)));
      info_in.seekg(0, std::ios::beg);
      ASSERT_TRUE(static_cast<bool>(info_in.read(
          reinterpret_cast<char *>(orig_words.data()),
          static_cast<std::streamsize>(orig_words.size() * sizeof(uint32_t)))));
      info_in.close();

      constexpr size_t kAssignedElemBytesWordIdx = 35;
      ASSERT_EQ(orig_words[kAssignedElemBytesWordIdx], 2u);

      auto write_info_and_load = [&](uint32_t elem_bytes) -> HRESULT {
        std::vector<uint32_t> patched = orig_words;
        patched[kAssignedElemBytesWordIdx] = elem_bytes;
        {
          std::ofstream info_out(
              info_stream_path, std::ios::binary | std::ios::trunc);
          EXPECT_TRUE(static_cast<bool>(info_out));
          info_out.write(
              reinterpret_cast<const char *>(patched.data()),
              static_cast<std::streamsize>(patched.size() * sizeof(uint32_t)));
        }
        PPERFECT_HASH_TABLE probe_table = nullptr;
        const HRESULT create_probe_hr = classFactory_->Vtbl->CreateInstance(
            classFactory_,
            nullptr,
#ifdef PH_WINDOWS
            IID_PERFECT_HASH_TABLE,
#else
            &IID_PERFECT_HASH_TABLE,
#endif
            reinterpret_cast<void **>(&probe_table));
        if (FAILED(create_probe_hr) || !probe_table) {
          ADD_FAILURE() << "Table creation failed with HRESULT "
                        << create_probe_hr;
          return E_FAIL;
        }
        auto *probe_shim =
            reinterpret_cast<PerfectHashTableShim *>(probe_table);
        HRESULT hr = probe_shim->Vtbl->Load(
            probe_table, nullptr, &table_path_u, nullptr);
        probe_shim->Vtbl->Release(probe_table);
        return hr;
      };

      EXPECT_EQ(write_info_and_load(0u), S_OK);
      EXPECT_EQ(write_info_and_load(8u), PH_E_INVARIANT_CHECK_FAILED);
      EXPECT_EQ(write_info_and_load(4u), PH_E_INVARIANT_CHECK_FAILED);

      // Verify bidirectional .pht1 header versioning:
      //   1. V2 magic differs from legacy V1 magic (so pre-cull V1 binaries
      //      reject V2 .pht1 files with PH_E_INVALID_MAGIC_VALUES).
      //   2. Pre-cull V1 magic (0x25101981 / 0x17071953) is recognized and
      //      rejected with PH_E_INVALID_HASH_FUNCTION_ID.
      //   3. V2 magic lacking Flags.CuratedHashSetV2 (bit 3 of word 3) is
      //      rejected with PH_E_INVALID_HASH_FUNCTION_ID.
      //   4. Arbitrary non-V1/non-V2 magic is rejected with
      //      PH_E_INVALID_MAGIC_VALUES.
      {
        constexpr uint32_t kLegacyV1MagicLow = 0x25101981u;
        constexpr uint32_t kLegacyV1MagicHigh = 0x17071953u;
        constexpr size_t kFlagsWordIdx = 3;
        constexpr uint32_t kCuratedHashSetV2Bit = (1u << 3);
        EXPECT_NE(orig_words[0], kLegacyV1MagicLow);
        EXPECT_EQ(orig_words[0], (kLegacyV1MagicLow ^ 0x00000002u));
        EXPECT_EQ(orig_words[1], kLegacyV1MagicHigh);
        ASSERT_NE(orig_words[kFlagsWordIdx] & kCuratedHashSetV2Bit, 0u);

        auto probe_patched_words = [&](const std::vector<uint32_t> &words) -> HRESULT {
          {
            std::ofstream info_out(
                info_stream_path, std::ios::binary | std::ios::trunc);
            EXPECT_TRUE(static_cast<bool>(info_out));
            info_out.write(
                reinterpret_cast<const char *>(words.data()),
                static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
          }
          PPERFECT_HASH_TABLE probe_table = nullptr;
          const HRESULT create_probe_hr = classFactory_->Vtbl->CreateInstance(
              classFactory_,
              nullptr,
#ifdef PH_WINDOWS
              IID_PERFECT_HASH_TABLE,
#else
              &IID_PERFECT_HASH_TABLE,
#endif
              reinterpret_cast<void **>(&probe_table));
          if (FAILED(create_probe_hr) || !probe_table) {
            ADD_FAILURE() << "Table creation failed with HRESULT "
                          << create_probe_hr;
            return E_FAIL;
          }
          auto *probe_shim =
              reinterpret_cast<PerfectHashTableShim *>(probe_table);
          HRESULT hr = probe_shim->Vtbl->Load(
              probe_table, nullptr, &table_path_u, nullptr);
          probe_shim->Vtbl->Release(probe_table);
          return hr;
        };

        std::vector<uint32_t> legacy_v1_magic = orig_words;
        legacy_v1_magic[0] = kLegacyV1MagicLow;
        legacy_v1_magic[kFlagsWordIdx] &= ~kCuratedHashSetV2Bit;
        EXPECT_EQ(probe_patched_words(legacy_v1_magic),
                  PH_E_INVALID_HASH_FUNCTION_ID);

        std::vector<uint32_t> missing_v2_flag = orig_words;
        missing_v2_flag[kFlagsWordIdx] &= ~kCuratedHashSetV2Bit;
        EXPECT_EQ(probe_patched_words(missing_v2_flag),
                  PH_E_INVALID_HASH_FUNCTION_ID);

        std::vector<uint32_t> bogus_magic = orig_words;
        bogus_magic[0] = 0xDEADBEEFu;
        EXPECT_EQ(probe_patched_words(bogus_magic),
                  PH_E_INVALID_MAGIC_VALUES);

        // Restore valid :Info stream.
        std::ofstream restore_out(
            info_stream_path, std::ios::binary | std::ios::trunc);
        EXPECT_TRUE(static_cast<bool>(restore_out));
        restore_out.write(
            reinterpret_cast<const char *>(orig_words.data()),
            static_cast<std::streamsize>(orig_words.size() * sizeof(uint32_t)));
      }
    }
  }
}

TEST_F(PerfectHashOnlineTests,
       FastRange32BitAvx2MemoryCoverageCountsTopBitValues) {
  // 32-bit FastRange tables (DoNotTryUseHash16Impl=TRUE) assign modular
  // wraparound uint32_t values spanning [0, 0xFFFFFFFF], so ~50% of non-zero
  // Assigned entries have bit 31 set (>= 0x80000000). Verify that FindBestGraph
  // memory-coverage scoring produces identical winning table selections and
  // indices whether AVX2 memory coverage is enabled or disabled.
  const auto keys = MakePseudoRandomKeys(1024, 0xA5A5F00Du);
  PERFECT_HASH_KEYS_LOAD_FLAGS load_flags = {0};
  load_flags.KeysAreSorted = TRUE;

  for (auto hash_id : {PerfectHashHashMulshrolate4RXFunctionId,
                       PerfectHashHashXorShiftMultiplyRXFunctionId}) {
    std::vector<ULONG> scalar_indexes(keys.size(), 0);
    std::vector<ULONG> avx2_indexes(keys.size(), 0);
    uint64_t scalar_attempts = 0;
    uint64_t avx2_attempts = 0;

    for (bool disable_avx2_cov : {true, false}) {
      PERFECT_HASH_TABLE_CREATE_FLAGS flags = {0};
      flags.NoFileIo = TRUE;
      flags.Quiet = TRUE;
      flags.UseFastRange = TRUE;
      flags.UseBipartiteGraph = TRUE;
      flags.DoNotTryUseHash16Impl = TRUE;
      flags.FindBestGraph = TRUE;
      flags.DoNotTryUseAvx2MemoryCoverageFunction =
          disable_avx2_cov ? TRUE : FALSE;

      PERFECT_HASH_TABLE_CREATE_PARAMETER params[5] = {};
      params[0].Id = TableCreateParameterGraphImplId;
      params[0].AsULong = 3;
      params[1].Id = TableCreateParameterRngId;
      params[1].AsRngId = PerfectHashRngPhilox43210Id;
      params[2].Id = TableCreateParameterRngSeedId;
      params[2].AsULongLong = 0x2021050819811025ULL;
      params[3].Id = TableCreateParameterBestCoverageAttemptsId;
      params[3].AsULong = 3;
      params[4].Id = TableCreateParameterBestCoverageTypeId;
      params[4].AsBestCoverageType =
          BestCoverageTypeHighestNumberOfEmptyCacheLinesId;

      PERFECT_HASH_TABLE_CREATE_PARAMETERS create_params = {};
      create_params.SizeOfStruct = sizeof(create_params);
      create_params.NumberOfElements = 5;
      create_params.Params = params;

      void *raw_table = nullptr;
      ASSERT_GE(PhOnlineCreateRawTableWithConcurrency(
                    online_,
                    static_cast<uint32_t>(PerfectHashChm01AlgorithmId),
                    static_cast<uint32_t>(hash_id),
                    static_cast<uint32_t>(PerfectHashAndMaskFunctionId),
                    sizeof(ULONG),
                    static_cast<uint64_t>(keys.size()),
                    const_cast<ULONG *>(keys.data()),
                    &load_flags,
                    &flags,
                    &create_params,
                    1u,
                    &raw_table),
                0);
      PH_ASSERT_NOT_NULL(raw_table);
      auto *table = reinterpret_cast<PPERFECT_HASH_TABLE>(raw_table);
      auto *shim = reinterpret_cast<PerfectHashTableShim *>(raw_table);

      PH_ONLINE_JIT_TABLE_METRICS metrics = {};
      metrics.SizeOfStruct = sizeof(metrics);
      ASSERT_GE(PhOnlineGetRawTableMetrics(raw_table, &metrics), 0);
      EXPECT_EQ(metrics.AssignedElementSizeInBytes, 4u);

      auto &out = disable_avx2_cov ? scalar_indexes : avx2_indexes;
      for (size_t i = 0; i < keys.size(); ++i) {
        ASSERT_GE(shim->Vtbl->Index(table, keys[i], &out[i]), 0);
      }
      if (disable_avx2_cov) {
        scalar_attempts = metrics.NumberOfAttempts;
      } else {
        avx2_attempts = metrics.NumberOfAttempts;
      }
      shim->Vtbl->Release(table);
    }

    EXPECT_EQ(avx2_attempts, scalar_attempts) << "hash=" << hash_id;
    EXPECT_EQ(avx2_indexes, scalar_indexes) << "hash=" << hash_id;
  }
}

#ifdef PH_USE_CUDA
TEST_F(PerfectHashOnlineTests, Chm02FileSaveLoadAndIndexAssigned16And32) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path base_dir =
      fs::temp_directory_path(ec) /
      ("ph_chm02_load_idx_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_FALSE(static_cast<bool>(ec));
  fs::create_directories(base_dir, ec);
  ASSERT_FALSE(static_cast<bool>(ec));

  struct ScopedDirCleanup {
    fs::path dir;
    ~ScopedDirCleanup() {
      std::error_code rm_ec;
      fs::remove_all(dir, rm_ec);
    }
  } cleanup{base_dir};

  struct Chm02Case {
    const char *name;
    size_t key_count;
    const char *hash_name;
    std::vector<std::string> extra_flags;
    uint32_t expected_elem_bytes;
    bool explicit_size;
  };

  const std::vector<Chm02Case> cases = {
      {"bipartite16_ms4rx",
       12000,
       "Mulshrolate4RX",
       {"--UseBipartiteGraph", "--FindBestGraph",
        "--BestCoverageType=HighestNumberOfEmptyCacheLines",
        "--FixedAttempts=16", "--Rng=Philox43210", "--RngSeed=2026"},
       2u,
       false},
      {"bipartite16",
       12000,
       "XorShiftMultiplyRX",
       {"--UseBipartiteGraph", "--FindBestGraph",
        "--BestCoverageType=HighestNumberOfEmptyCacheLines",
        "--FixedAttempts=16", "--Rng=Philox43210", "--RngSeed=2026"},
       2u,
       false},
      {"fastrange_hybrid16_ms4rx",
       33000,
       "Mulshrolate4RX",
       {"--UseFastRange", "--FindBestGraph",
        "--BestCoverageType=HighestNumberOfEmptyCacheLines",
        "--FixedAttempts=16", "--Rng=Philox43210", "--RngSeed=2026"},
       2u,
       false},
      {"fastrange_hybrid16",
       33000,
       "MultiplyXorShiftMultiplyRX",
       {"--UseFastRange", "--FindBestGraph",
        "--BestCoverageType=HighestNumberOfEmptyCacheLines",
        "--FixedAttempts=16", "--Rng=Philox43210", "--RngSeed=2026"},
       2u,
       false},
      {"fixed32",
       32500,
       "MultiplyShiftR",
       {"--UseBipartiteGraph", "--Rng=Philox43210", "--RngSeed=12345",
        "--MaxSolveAttempts=128", "--TableElements=131072"},
       4u,
       true},
  };

  bool cuda_available = true;

  for (const auto &tc : cases) {
    std::vector<ULONG> keys;
    keys.reserve(tc.key_count);
    keys.push_back(0u);
    for (ULONG i = 1; keys.size() < tc.key_count; ++i) {
      ULONG k = (i * 2654435761u) ^ 0x5A5A5A5Au;
      if (k != 0u && k != 0xFFFFFFFFu) {
        keys.push_back(k);
      }
    }
    std::sort(keys.begin(), keys.end());

    const fs::path case_dir = base_dir / tc.name;
    const fs::path out_dir = case_dir / "out";
    fs::create_directories(out_dir, ec);
    const fs::path keys_path =
        case_dir / (std::string(tc.name) + "_" +
                    std::to_string(tc.key_count) + ".keys");
    {
      std::ofstream out_keys(keys_path, std::ios::binary);
      ASSERT_TRUE(static_cast<bool>(out_keys));
      out_keys.write(reinterpret_cast<const char *>(keys.data()),
                     static_cast<std::streamsize>(keys.size() * sizeof(ULONG)));
      ASSERT_TRUE(static_cast<bool>(out_keys));
    }

    PPERFECT_HASH_CONTEXT context = nullptr;
    const HRESULT create_ctx_hr = classFactory_->Vtbl->CreateInstance(
        classFactory_,
        nullptr,
#ifdef PH_WINDOWS
        IID_PERFECT_HASH_CONTEXT,
#else
        &IID_PERFECT_HASH_CONTEXT,
#endif
        reinterpret_cast<void **>(&context));
    PH_ASSERT_SUCCEEDED(create_ctx_hr);
    PH_ASSERT_NOT_NULL(context);

    std::vector<std::string> args = {
        "PerfectHashCreate",
        keys_path.string(),
        out_dir.string(),
        "Chm02",
        tc.hash_name,
        "And",
        "1",
        "--CuConcurrency=1",
        "--Quiet",
    };
    args.insert(args.end(), tc.extra_flags.begin(), tc.extra_flags.end());

#ifdef PH_WINDOWS
    std::vector<std::wstring> wide_args;
    std::wstring cmdline;
    for (size_t i = 0; i < args.size(); ++i) {
      if (i > 0) {
        cmdline.push_back(L' ');
      }
      wide_args.emplace_back(args[i].begin(), args[i].end());
      cmdline.append(wide_args.back());
    }
    std::vector<PWSTR> argvw;
    for (auto &w : wide_args) {
      argvw.push_back(const_cast<PWSTR>(w.c_str()));
    }
    HRESULT create_hr = context->Vtbl->TableCreateArgvW(
        context,
        static_cast<ULONG>(argvw.size()),
        argvw.data(),
        const_cast<PWSTR>(cmdline.c_str()));
#else
    std::vector<char *> argva;
    for (auto &a : args) {
      argva.push_back(const_cast<char *>(a.c_str()));
    }
    HRESULT create_hr = context->Vtbl->TableCreateArgvA(
        context, static_cast<ULONG>(argva.size()), argva.data());
#endif
    context->Vtbl->Release(context);
    if (create_hr == PH_E_NVCUDA_DLL_LOAD_LIBRARY_FAILED ||
        create_hr == PH_E_CUDA_DRIVER_API_CALL_FAILED ||
        create_hr == PH_E_CUDA_ERROR) {
      cuda_available = false;
      break;
    }
    ASSERT_EQ(create_hr, S_OK) << "case=" << tc.name;

    fs::path pht1_path;
    for (const auto &entry : fs::recursive_directory_iterator(out_dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".pht1") {
        pht1_path = entry.path();
        break;
      }
    }
    ASSERT_FALSE(pht1_path.empty()) << "Expected .pht1 for " << tc.name;

    PPERFECT_HASH_TABLE loaded_table = nullptr;
    const HRESULT create_loaded_hr = classFactory_->Vtbl->CreateInstance(
        classFactory_,
        nullptr,
#ifdef PH_WINDOWS
        IID_PERFECT_HASH_TABLE,
#else
        &IID_PERFECT_HASH_TABLE,
#endif
        reinterpret_cast<void **>(&loaded_table));
    PH_ASSERT_SUCCEEDED(create_loaded_hr);
    PH_ASSERT_NOT_NULL(loaded_table);
    auto *loaded_shim = reinterpret_cast<PerfectHashTableShim *>(loaded_table);

    const std::string pht1_narrow = pht1_path.string();
    std::wstring pht1_wide(pht1_narrow.begin(), pht1_narrow.end());
    UNICODE_STRING table_path_u = {};
    table_path_u.Length =
        static_cast<USHORT>(pht1_wide.size() * sizeof(WCHAR));
    table_path_u.MaximumLength =
        static_cast<USHORT>((pht1_wide.size() + 1) * sizeof(WCHAR));
    table_path_u.Buffer = const_cast<PWSTR>(pht1_wide.c_str());

    ASSERT_EQ(loaded_shim->Vtbl->Load(
                  loaded_table, nullptr, &table_path_u, nullptr),
              S_OK)
        << "Load failed for " << tc.name;

    PH_ONLINE_JIT_TABLE_METRICS loaded_metrics = {};
    loaded_metrics.SizeOfStruct = sizeof(loaded_metrics);
    ASSERT_GE(PhOnlineGetRawTableMetrics(loaded_table, &loaded_metrics), 0);
    EXPECT_EQ(loaded_metrics.AssignedElementSizeInBytes, tc.expected_elem_bytes)
        << "case=" << tc.name;
    EXPECT_EQ(loaded_metrics.NumberOfKeys, tc.key_count) << "case=" << tc.name;
    if (tc.explicit_size) {
      EXPECT_EQ(loaded_metrics.NumberOfTableElements, 131072u);
      EXPECT_LE(loaded_metrics.NumberOfAttempts, 128u);
    }

    std::vector<uint8_t> seen(tc.key_count, 0);
    for (size_t i = 0; i < tc.key_count; ++i) {
      ULONG idx = 0xFFFFFFFFu;
      ASSERT_GE(loaded_shim->Vtbl->Index(loaded_table, keys[i], &idx), 0)
          << "case=" << tc.name << " i=" << i;
      ASSERT_EQ(idx, static_cast<ULONG>(i))
          << "case=" << tc.name << " i=" << i;
      ASSERT_EQ(seen[idx], 0u);
      seen[idx] = 1u;
    }

    loaded_shim->Vtbl->Release(loaded_table);
  }

  if (!cuda_available) {
    GTEST_SKIP() << "No usable CUDA device available for Chm02 round-trip test.";
  }
}

TEST_F(PerfectHashOnlineTests, Chm02FixedSeed1ContractionAndTimeoutBatch) {
  namespace fs = std::filesystem;

  const auto run_argv = [&](const std::vector<std::string> &args) -> HRESULT {
    PPERFECT_HASH_CONTEXT context = nullptr;
    const HRESULT create_ctx_hr = classFactory_->Vtbl->CreateInstance(
        classFactory_,
        nullptr,
#ifdef PH_WINDOWS
        IID_PERFECT_HASH_CONTEXT,
#else
        &IID_PERFECT_HASH_CONTEXT,
#endif
        reinterpret_cast<void **>(&context));
    if (FAILED(create_ctx_hr) || !context) {
      return create_ctx_hr;
    }

#ifdef PH_WINDOWS
    std::vector<std::wstring> wide_args;
    std::wstring cmdline;
    for (size_t i = 0; i < args.size(); ++i) {
      if (i > 0) {
        cmdline.push_back(L' ');
      }
      wide_args.emplace_back(args[i].begin(), args[i].end());
      cmdline.append(wide_args.back());
    }
    std::vector<PWSTR> argvw;
    for (auto &w : wide_args) {
      argvw.push_back(const_cast<PWSTR>(w.c_str()));
    }
    const HRESULT hr = context->Vtbl->TableCreateArgvW(
        context,
        static_cast<ULONG>(argvw.size()),
        argvw.data(),
        const_cast<PWSTR>(cmdline.c_str()));
#else
    std::vector<char *> argva;
    argva.reserve(args.size());
    for (const auto &a : args) {
      argva.push_back(const_cast<char *>(a.c_str()));
    }
    const HRESULT hr = context->Vtbl->TableCreateArgvA(
        context, static_cast<ULONG>(argva.size()), argva.data());
#endif
    context->Vtbl->Release(context);
    return hr;
  };

  const fs::path work_root =
      fs::temp_directory_path() /
      ("ph_chm02_contraction_" + std::to_string(
          static_cast<unsigned long long>(
              std::chrono::steady_clock::now().time_since_epoch().count())));
  struct CleanupGuard {
    fs::path dir;
    ~CleanupGuard() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{work_root};
  ASSERT_TRUE(fs::create_directories(work_root));

  // Build a deterministic 4,096-key set that explicitly includes 0x80000000
  // so contraction exercises its singly-even Seed2 escape path.
  std::vector<ULONG> highbit_keys;
  highbit_keys.reserve(4096);
  highbit_keys.push_back(0x80000000u);
  ULONG state = 0x12345679u;
  while (highbit_keys.size() < 4096) {
    state = state * 1664525u + 1013904223u;
    if (state != 0u && state != 0x80000000u) {
      highbit_keys.push_back(state);
    }
  }
  std::sort(highbit_keys.begin(), highbit_keys.end());
  highbit_keys.erase(std::unique(highbit_keys.begin(), highbit_keys.end()),
                     highbit_keys.end());

  const fs::path highbit_keys_path = work_root / "highbit-4096.keys";
  {
    std::ofstream out(highbit_keys_path, std::ios::binary);
    ASSERT_TRUE(out.is_open());
    out.write(reinterpret_cast<const char *>(highbit_keys.data()),
              static_cast<std::streamsize>(highbit_keys.size() * sizeof(ULONG)));
    ASSERT_TRUE(out.good());
  }

  // Case 1: Fixed-Seed1 contraction with 0x80000000 present, full round-trip.
  const fs::path out_highbit = work_root / "out_highbit";
  ASSERT_TRUE(fs::create_directories(out_highbit));
  const HRESULT highbit_hr = run_argv({
      "PerfectHashCreate",
      highbit_keys_path.string(),
      out_highbit.string(),
      "Chm02",
      "MultiplyShiftRX",
      "And",
      "1",
      "--CuConcurrency=1",
      "--UseFixedSeed1Contraction",
      "--JsonOutput=" + (out_highbit / "result.jsonl").string(),
      "--BinaryOnly",
      "--Quiet",
  });
  if (highbit_hr == PH_E_NVCUDA_DLL_LOAD_LIBRARY_FAILED ||
      highbit_hr == PH_E_CUDA_DRIVER_API_CALL_FAILED ||
      highbit_hr == PH_E_CUDA_ERROR) {
    GTEST_SKIP() << "No usable CUDA device available for Chm02 contraction test.";
  }
  ASSERT_EQ(highbit_hr, S_OK);

  // The assignment pass has no information about which GPU candidate won.
  {
    std::ifstream Report(out_highbit / "result.jsonl");
    std::string Row;
    ASSERT_TRUE(std::getline(Report, Row));
    EXPECT_NE(std::string::npos, Row.find("\"solution_found\":true"));
    EXPECT_EQ(std::string::npos, Row.find("\"attempts\":0,"));
    for (const auto *Name : {"first_attempt_solved", "attempt_that_found_best_graph",
                             "rng_winning_seed", "rng_winning_subsequence",
                             "rng_winning_offset", "rng_winning_current_offset"}) {
      EXPECT_NE(std::string::npos, Row.find(std::string("\"") + Name + "\":0,"))
          << Name;
    }
  }

  fs::path pht1_path;
  for (const auto &entry : fs::recursive_directory_iterator(out_highbit)) {
    if (entry.is_regular_file() && entry.path().extension() == ".pht1") {
      pht1_path = entry.path();
      break;
    }
  }
  ASSERT_FALSE(pht1_path.empty());

  PPERFECT_HASH_TABLE loaded_table = nullptr;
  const HRESULT create_hr = classFactory_->Vtbl->CreateInstance(
      classFactory_,
      nullptr,
#ifdef PH_WINDOWS
      IID_PERFECT_HASH_TABLE,
#else
      &IID_PERFECT_HASH_TABLE,
#endif
      reinterpret_cast<void **>(&loaded_table));
  PH_ASSERT_SUCCEEDED(create_hr);
  PH_ASSERT_NOT_NULL(loaded_table);
  auto *loaded_shim = reinterpret_cast<PerfectHashTableShim *>(loaded_table);

  const std::string pht1_narrow = pht1_path.string();
  std::wstring pht1_wide(pht1_narrow.begin(), pht1_narrow.end());
  UNICODE_STRING table_path_u = {};
  table_path_u.Length = static_cast<USHORT>(pht1_wide.size() * sizeof(WCHAR));
  table_path_u.MaximumLength =
      static_cast<USHORT>((pht1_wide.size() + 1) * sizeof(WCHAR));
  table_path_u.Buffer = const_cast<PWSTR>(pht1_wide.c_str());

  ASSERT_EQ(loaded_shim->Vtbl->Load(loaded_table, nullptr, &table_path_u,
                                    nullptr),
            S_OK);
  std::vector<uint8_t> seen(highbit_keys.size(), 0);
  for (size_t i = 0; i < highbit_keys.size(); ++i) {
    ULONG idx = 0xFFFFFFFFu;
    ASSERT_GE(loaded_shim->Vtbl->Index(loaded_table, highbit_keys[i], &idx), 0);
    ASSERT_LT(idx, static_cast<ULONG>(highbit_keys.size()));
    ASSERT_EQ(seen[idx], 0u);
    seen[idx] = 1u;
  }
  loaded_shim->Vtbl->Release(loaded_table);

  // Case 2: Reject non-MultiplyShiftRX, FastRange, and keysets containing 0.
  const fs::path out_invalid = work_root / "out_invalid";
  ASSERT_TRUE(fs::create_directories(out_invalid));
  EXPECT_EQ(run_argv({
                "PerfectHashCreate",
                highbit_keys_path.string(),
                out_invalid.string(),
                "Chm02",
                "XorShiftMultiplyRX",
                "And",
                "1",
                "--CuConcurrency=1",
                "--UseFixedSeed1Contraction",
                "--NoFileIo",
                "--Quiet",
            }),
            PH_E_NOT_IMPLEMENTED);

  EXPECT_EQ(run_argv({
                "PerfectHashCreate",
                highbit_keys_path.string(),
                out_invalid.string(),
                "Chm02",
                "MultiplyShiftRX",
                "And",
                "1",
                "--CuConcurrency=1",
                "--UseFastRange",
                "--UseFixedSeed1Contraction",
                "--NoFileIo",
                "--Quiet",
            }),
            PH_E_INVALID_TABLE_CREATE_FLAGS);

  std::vector<ULONG> zero_keys = {0u, 1u, 3u, 5u, 7u, 11u, 13u, 17u};
  const fs::path zero_keys_path = work_root / "zero-8.keys";
  {
    std::ofstream out(zero_keys_path, std::ios::binary);
    ASSERT_TRUE(out.is_open());
    out.write(reinterpret_cast<const char *>(zero_keys.data()),
              static_cast<std::streamsize>(zero_keys.size() * sizeof(ULONG)));
    ASSERT_TRUE(out.good());
  }
  EXPECT_EQ(run_argv({
                "PerfectHashCreate",
                zero_keys_path.string(),
                out_invalid.string(),
                "Chm02",
                "MultiplyShiftRX",
                "And",
                "1",
                "--CuConcurrency=1",
                "--UseFixedSeed1Contraction",
                "--NoFileIo",
                "--Quiet",
            }),
            PH_E_NOT_IMPLEMENTED);

  // Case 3: Chm02 with --MaxSolveTimeInSeconds retains cooperative batching.
  const fs::path out_timeout = work_root / "out_timeout";
  ASSERT_TRUE(fs::create_directories(out_timeout));
  const HRESULT timeout_hr = run_argv({
      "PerfectHashCreate",
      highbit_keys_path.string(),
      out_timeout.string(),
      "Chm02",
      "MultiplyShiftRX",
      "And",
      "1",
      "--CuConcurrency=1",
      "--MaxSolveTimeInSeconds=10",
      "--NoFileIo",
      "--Quiet",
  });
  ASSERT_EQ(timeout_hr, S_OK);

  // Case 4: Contraction respects --MaxSolveAttempts exhaustion cleanly.
  const fs::path out_budget = work_root / "out_budget";
  ASSERT_TRUE(fs::create_directories(out_budget));
  const HRESULT budget_hr = run_argv({
      "PerfectHashCreate",
      highbit_keys_path.string(),
      out_budget.string(),
      "Chm02",
      "MultiplyShiftRX",
      "And",
      "1",
      "--CuConcurrency=1",
      "--UseFixedSeed1Contraction",
      "--MaxSolveAttempts=1",
      "--NoFileIo",
      "--Quiet",
  });
  EXPECT_TRUE(budget_hr == S_OK ||
              budget_hr == PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED);
}
#endif

TEST_F(PerfectHashOnlineTests, FixedSeed1ContractionRejectsInvalidFlags) {
  PERFECT_HASH_TABLE_CREATE_FLAGS flags = {};
  flags.UseFixedSeed1Contraction = TRUE;
  EXPECT_EQ(IsValidTableCreateFlags(&flags), S_OK);

  flags.UseFastRange = TRUE;
  EXPECT_EQ(IsValidTableCreateFlags(&flags), PH_E_INVALID_TABLE_CREATE_FLAGS);

  flags.AsULongLong = 0;
  flags.UseFixedSeed1Contraction = TRUE;
  flags.UseBipartiteGraph = TRUE;
  EXPECT_EQ(IsValidTableCreateFlags(&flags), PH_E_INVALID_TABLE_CREATE_FLAGS);

  flags.AsULongLong = 0;
  flags.UseFixedSeed1Contraction = TRUE;
  flags.FindBestGraph = TRUE;
  EXPECT_EQ(IsValidTableCreateFlags(&flags), PH_E_INVALID_TABLE_CREATE_FLAGS);

  flags.AsULongLong = 0;
  flags.UseFixedSeed1Contraction = TRUE;
  flags.DisableOddSeeds = TRUE;
  EXPECT_EQ(IsValidTableCreateFlags(&flags), PH_E_INVALID_TABLE_CREATE_FLAGS);
}

TEST_F(PerfectHashOnlineTests, SeededHashRejectsInsufficientSeedCounts) {
  const std::vector<ULONG> keys = {1u, 3u, 5u, 7u, 11u, 13u, 17u, 19u};
  ULONG seeds[5] = {0x9E3779B1u, 0x85EBCA77u, 0x000b071cu, 0xC2B2AE3Du,
                    0x27D4EB2Fu};

  struct HashSeedCase {
    PERFECT_HASH_HASH_FUNCTION_ID hash_id;
    ULONG required_seeds;
  };
  const HashSeedCase cases[] = {
      {PerfectHashHashMultiplyShiftRFunctionId, 3u},
      {PerfectHashHashMultiplyShiftRXFunctionId, 3u},
      {PerfectHashHashMulshrolate2RXFunctionId, 3u},
      {PerfectHashHashMulshrolate4RXFunctionId, 5u},
      {PerfectHashHashXorShiftMultiplyRXFunctionId, 3u},
      {PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId, 5u},
  };

  for (const auto &tc : cases) {
    PPERFECT_HASH_TABLE table = CreateTableFromKeys(keys, tc.hash_id);
    ASSERT_NE(table, nullptr);
    auto *shim = reinterpret_cast<PerfectHashTableShim *>(table);

    ULONGLONG hash_out = 0;
    EXPECT_EQ(shim->Vtbl->SeededHash(table, 1u, tc.required_seeds, nullptr,
                                     &hash_out),
              E_POINTER);
    EXPECT_EQ(
        shim->Vtbl->SeededHash(table, 1u, tc.required_seeds, seeds, nullptr),
        E_POINTER);
    for (ULONG bad_count = 0; bad_count < tc.required_seeds; ++bad_count) {
      EXPECT_EQ(
          shim->Vtbl->SeededHash(table, 1u, bad_count, seeds, &hash_out),
          PH_E_INVALID_NUMBER_OF_SEEDS)
          << "hash=" << tc.hash_id << " count=" << bad_count;
    }
    const HRESULT ok_hr =
        shim->Vtbl->SeededHash(table, 1u, tc.required_seeds, seeds, &hash_out);
    EXPECT_TRUE(ok_hr == S_OK || ok_hr == E_FAIL);

    // Verify Seed3.Byte1 shift boundary masking (& 31u) at Byte1 = 31 and
    // Byte1 = 32 (32 & 31 == 0) across SeededHash, SeededHashEx, and
    // SeededHash16Ex without undefined behavior.
    ULONG seeds_b31[5] = {seeds[0], seeds[1], 0x000b071fu, seeds[3], seeds[4]};
    ULONG seeds_b32[5] = {seeds[0], seeds[1], 0x000b0720u, seeds[3], seeds[4]};
    ULONG seeds_b00[5] = {seeds[0], seeds[1], 0x000b0700u, seeds[3], seeds[4]};
    ULONGLONG h31 = 0;
    ULONGLONG h32 = 0;
    ULONGLONG h00 = 0;
    const HRESULT hr31 = shim->Vtbl->SeededHash(
        table, 0x80002003u, tc.required_seeds, seeds_b31, &h31);
    EXPECT_TRUE(hr31 == S_OK || hr31 == E_FAIL);
    if (hr31 == S_OK) {
      EXPECT_LE(static_cast<uint32_t>(h31 & 0xFFFFFFFFULL), 1u);
      if (tc.hash_id != PerfectHashHashMultiplyShiftRFunctionId) {
        EXPECT_LE(static_cast<uint32_t>(h31 >> 32u), 1u);
      }
    }
    const HRESULT hr32 = shim->Vtbl->SeededHash(
        table, 0x80002003u, tc.required_seeds, seeds_b32, &h32);
    const HRESULT hr00 = shim->Vtbl->SeededHash(
        table, 0x80002003u, tc.required_seeds, seeds_b00, &h00);
    EXPECT_EQ(hr32, hr00);
    if (hr32 == S_OK) {
      EXPECT_EQ(h32, h00);
    }
    ASSERT_NE(shim->Vtbl->SeededHashEx, nullptr);
    EXPECT_EQ(shim->Vtbl->SeededHashEx(0x80002003u, seeds_b32, 0xFFFFu),
              shim->Vtbl->SeededHashEx(0x80002003u, seeds_b00, 0xFFFFu));
    const ULONGLONG ex31 =
        shim->Vtbl->SeededHashEx(0x80002003u, seeds_b31, 0xFFFFu);
    EXPECT_LE(static_cast<uint32_t>(ex31 & 0xFFFFFFFFULL), 1u);
    if (tc.hash_id != PerfectHashHashMultiplyShiftRFunctionId) {
      EXPECT_LE(static_cast<uint32_t>(ex31 >> 32u), 1u);
    }

    PPERFECT_HASH_TABLE table16 = CreateTableFromKeys(keys, tc.hash_id, true);
    ASSERT_NE(table16, nullptr);
    auto *shim16 = reinterpret_cast<PerfectHashTableShim *>(table16);
    ASSERT_NE(shim16->Vtbl->SeededHash16Ex, nullptr);
    EXPECT_EQ(shim16->Vtbl->SeededHash16Ex(0x80002003u, seeds_b32, 0xFFFFu),
              shim16->Vtbl->SeededHash16Ex(0x80002003u, seeds_b00, 0xFFFFu));
    const ULONG ex16_31 =
        shim16->Vtbl->SeededHash16Ex(0x80002003u, seeds_b31, 0xFFFFu);
    EXPECT_LE(static_cast<uint32_t>(ex16_31 & 0xFFFFu), 1u);
    if (tc.hash_id != PerfectHashHashMultiplyShiftRFunctionId) {
      EXPECT_LE(static_cast<uint32_t>(ex16_31 >> 16u), 1u);
    }
    shim16->Vtbl->Release(table16);

    shim->Vtbl->Release(table);
  }
}

} // namespace

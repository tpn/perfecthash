#include <gtest/gtest.h>

#include <PerfectHash/PerfectHash.h>

#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
#include <random>

namespace {

struct TableShim { PPERFECT_HASH_TABLE_VTBL Vtbl; };

class PerfectHashArgvTests : public ::testing::Test {
protected:
  void SetUp() override {
    HRESULT result = PerfectHashBootstrap(
        &classFactory_,
        &printError_,
        &printMessage_,
        &module_);
    ASSERT_GE(result, 0);

    auto createInstance = classFactory_->Vtbl->CreateInstance;
    result = createInstance(
        classFactory_,
        nullptr,
#ifdef PH_WINDOWS
        IID_PERFECT_HASH_CONTEXT,
#else
        &IID_PERFECT_HASH_CONTEXT,
#endif
        reinterpret_cast<void **>(&context_));
    ASSERT_GE(result, 0);
  }

  void TearDown() override {
    if (retryTable_) {
      reinterpret_cast<TableShim *>(retryTable_)->Vtbl->Release(retryTable_);
    }
    if (retryKeys_) {
      retryKeys_->Vtbl->Release(retryKeys_);
    }
    if (context_) {
      context_->Vtbl->Release(context_);
      context_ = nullptr;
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
    if (!retryDirectory_.empty()) {
      std::error_code ignored;
      std::filesystem::remove_all(retryDirectory_, ignored);
    }
  }

  HRESULT RunTableCreate(const std::vector<std::string> &args) {
#ifdef PH_WINDOWS
    std::vector<std::wstring> wide_args;
    wide_args.reserve(args.size());
    for (const auto &arg : args) {
      wide_args.emplace_back(arg.begin(), arg.end());
    }

    std::wstring command_line;
    for (size_t i = 0; i < wide_args.size(); ++i) {
      if (i > 0) {
        command_line.push_back(L' ');
      }
      command_line.append(wide_args[i]);
    }

    std::vector<PWSTR> argvw;
    argvw.reserve(wide_args.size());
    for (auto &arg : wide_args) {
      argvw.push_back(const_cast<PWSTR>(arg.c_str()));
    }

    return context_->Vtbl->TableCreateArgvW(
        context_,
        static_cast<ULONG>(argvw.size()),
        argvw.data(),
        const_cast<PWSTR>(command_line.c_str()));
#else
    std::vector<char *> argva;
    argva.reserve(args.size());
    for (const auto &arg : args) {
      argva.push_back(const_cast<char *>(arg.c_str()));
    }

    return context_->Vtbl->TableCreateArgvA(
        context_,
        static_cast<ULONG>(argva.size()),
        argva.data());
#endif
  }

  void OpenRetryTable(const std::filesystem::path &keysPath) {
    auto keysName = keysPath.wstring();
    UNICODE_STRING keysString = {};
    keysString.Length = static_cast<USHORT>(keysName.size() * sizeof(WCHAR));
    keysString.MaximumLength = keysString.Length + sizeof(WCHAR);
    keysString.Buffer = keysName.data();
#ifdef PH_WINDOWS
#define PH_TEST_IID(Name) Name
#else
#define PH_TEST_IID(Name) &Name
#endif
    ASSERT_EQ(S_OK, classFactory_->Vtbl->CreateInstance(
        classFactory_, nullptr, PH_TEST_IID(IID_PERFECT_HASH_KEYS),
        reinterpret_cast<void **>(&retryKeys_)));
    ASSERT_EQ(S_OK, retryKeys_->Vtbl->Load(retryKeys_, nullptr, &keysString, sizeof(ULONG)));
    ASSERT_EQ(S_OK, classFactory_->Vtbl->CreateInstance(
        classFactory_, nullptr, PH_TEST_IID(IID_PERFECT_HASH_TABLE),
        reinterpret_cast<void **>(&retryTable_)));
  }

  // A run writes its .csv report to the output directory, --NoFileIo or not.
  static bool HasCsvReport(const std::filesystem::path &outputDirectory) {
    std::error_code error;
    for (const auto &entry :
         std::filesystem::directory_iterator(outputDirectory, error)) {
      if (entry.path().extension() == ".csv") {
        return true;
      }
    }
    return false;
  }

  std::filesystem::path retryDirectory_;

  PPERFECT_HASH_TABLE retryTable_ = nullptr;
  PPERFECT_HASH_KEYS retryKeys_ = nullptr;
  PICLASSFACTORY classFactory_ = nullptr;
  PPERFECT_HASH_CONTEXT context_ = nullptr;
  PPERFECT_HASH_PRINT_ERROR printError_ = nullptr;
  PPERFECT_HASH_PRINT_MESSAGE printMessage_ = nullptr;
  HMODULE module_ = nullptr;
};

#ifndef PH_WINDOWS
// A POSIX exit status keeps the low byte of the HRESULT. No failure may
// exit with status zero, including the two error codes that end in 0x00.
TEST(PerfectHashCompatTests, ExitStatusKeepsEveryFailureNonZero) {
  EXPECT_EQ(PerfectHashExitStatus(S_OK) & 0xff, 0);
  EXPECT_EQ(PerfectHashExitStatus((unsigned)PH_E_SYSTEM_CALL_FAILED) & 0xff, 0x24);
  EXPECT_EQ(PerfectHashExitStatus((unsigned)PH_I_SOLVE_TIMEOUT_EXPIRED) & 0xff, 0x88);
  EXPECT_EQ((unsigned)PH_E_INVALID_PATH & 0xff, 0u);
  EXPECT_NE(PerfectHashExitStatus((unsigned)PH_E_INVALID_PATH) & 0xff, 0);
  EXPECT_NE(PerfectHashExitStatus(
                (unsigned)PH_E_CONTEXT_MAIN_WORK_LIST_EMPTY) & 0xff, 0);
}

// The CLIs end with ExitProcess(Result). Check the status a parent process
// sees, since no CLI run reaches either code that ends in 0x00.
TEST(PerfectHashCompatDeathTest, ExitProcessGivesEveryFailureANonZeroStatus) {
  EXPECT_EXIT(ExitProcess((unsigned)PH_E_INVALID_PATH),
              ::testing::ExitedWithCode(1), "");
  EXPECT_EXIT(ExitProcess((unsigned)PH_E_SYSTEM_CALL_FAILED),
              ::testing::ExitedWithCode(0x24), "");
  EXPECT_EXIT(ExitProcess(S_OK), ::testing::ExitedWithCode(0), "");
}
#endif

TEST_F(PerfectHashArgvTests, InvalidNumArgs) {
  const std::vector<std::string> args = {
      "PerfectHashCreate",
      "keys",
      "out",
      "Chm01",
  };

  EXPECT_EQ(PH_E_CONTEXT_TABLE_CREATE_INVALID_NUM_ARGS, RunTableCreate(args));
}

TEST_F(PerfectHashArgvTests, FailedFileCreateRegeneratesSharedFiles) {
  std::random_device entropy;
  const auto candidate = std::filesystem::temp_directory_path() /
      ("perfecthash-retry-" + std::to_string(entropy()) + "-" +
       std::to_string(entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(candidate));
  retryDirectory_ = candidate;
  const auto keysPath = retryDirectory_ / "Retry.keys";
  const auto outputPath = retryDirectory_ / "out";
  ASSERT_TRUE(std::filesystem::create_directory(outputPath));
  {
    const ULONG keys[] = {1, 3, 5, 7};
    std::ofstream file(keysPath, std::ios::binary);
    file.write(reinterpret_cast<const char *>(keys), sizeof(keys));
    ASSERT_TRUE(file.good());
  }
  // The command entry point initializes context RNG/TLS configuration. Its
  // return code describes command processing; the failed solve deletes props.
  ASSERT_EQ(S_OK, RunTableCreate({
      "PerfectHashCreate", keysPath.string(), outputPath.string(), "Chm01",
      "MultiplyShiftR", "And", "1", "--Quiet", "--DoNotTryUseHash16Impl",
      "--Seeds=1,1,0x1010", "--FixedAttempts=1"}));
  EXPECT_FALSE(std::filesystem::exists(outputPath / "CompiledPerfectHash.props"));
  ASSERT_NO_FATAL_FAILURE(OpenRetryTable(keysPath));
  auto tableVtbl = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  PERFECT_HASH_TABLE_CREATE_FLAGS flags = {};
  flags.Quiet = TRUE;
  flags.DoNotTryUseHash16Impl = TRUE;
  ULONG seeds[] = {1, 1, 0x1010};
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
  auto create = [&]() {
    return tableVtbl->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
        PerfectHashHashMultiplyShiftRFunctionId, PerfectHashAndMaskFunctionId,
        retryKeys_, &flags, &parameters);
  };
  EXPECT_EQ(PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION,
            create());
  EXPECT_FALSE(std::filesystem::exists(outputPath / "CompiledPerfectHash.props"));

  params[0] = {};
  params[0].Id = TableCreateParameterMaxSolveTimeInSecondsId;
  params[0].AsULong = 10;
  parameters.NumberOfElements = 1;
  ASSERT_EQ(S_OK, create());
  EXPECT_GT(std::filesystem::file_size(outputPath / "CompiledPerfectHash.props"), 0u);
  EXPECT_GT(std::filesystem::file_size(outputPath / "CompiledPerfectHash.h"), 0u);

  // A later failed table must retain shared files committed by this success.
  tableVtbl->Release(retryTable_);
  retryTable_ = nullptr;
  ASSERT_EQ(S_OK, classFactory_->Vtbl->CreateInstance(
      classFactory_, nullptr, PH_TEST_IID(IID_PERFECT_HASH_TABLE),
      reinterpret_cast<void **>(&retryTable_)));
  tableVtbl = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  params[0] = {};
  params[0].Id = TableCreateParameterSeedsId;
  params[0].AsValueArray.Values = seeds;
  params[0].AsValueArray.NumberOfValues = 3;
  params[0].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
  parameters.NumberOfElements = 2;
  EXPECT_EQ(PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION, create());
  EXPECT_GT(std::filesystem::file_size(outputPath / "CompiledPerfectHash.props"), 0u);
  EXPECT_GT(std::filesystem::file_size(outputPath / "CompiledPerfectHash.h"), 0u);
#undef PH_TEST_IID
}

#ifdef PH_USE_CUDA
TEST_F(PerfectHashArgvTests, RejectedCudaOrdinalsCanBeCorrectedOnSameContext) {
#ifdef PH_WINDOWS
  auto driver = LoadLibraryA("nvcuda.dll");
#else
  auto driver = LoadLibraryA("libcuda.so.1");
#endif
  if (!driver) {
    GTEST_SKIP() << "CUDA driver library unavailable";
  }
  using CuInit = int (STDAPICALLTYPE *)(unsigned);
  using CuDeviceGetCount = int (STDAPICALLTYPE *)(int *);
  auto init = reinterpret_cast<CuInit>(GetProcAddress(driver, "cuInit"));
  auto getCount = reinterpret_cast<CuDeviceGetCount>(GetProcAddress(driver, "cuDeviceGetCount"));
  int status = init && getCount ? init(0) : -1;
  int count = 0;
  if (status == 0) {
    status = getCount(&count);
  }
  FreeLibrary(driver);
  if (status == 100 || (status == 0 && count == 0)) { // CUDA_ERROR_NO_DEVICE
    GTEST_SKIP() << "No visible CUDA devices";
  }
  ASSERT_EQ(0, status);

  std::random_device entropy;
  const auto candidate = std::filesystem::temp_directory_path() /
      ("perfecthash-cuda-retry-" + std::to_string(entropy()) + "-" +
       std::to_string(entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(candidate));
  retryDirectory_ = candidate;
  const auto keysPath = candidate / "HologramWorld.keys";
  std::filesystem::copy_file(std::filesystem::path(PERFECTHASH_TEST_ROOT_DIR) /
      "keys" / "HologramWorld-31016.keys", keysPath);
  auto rejected = RunTableCreate({
      "PerfectHashCreate", keysPath.string(), candidate.string(), "Chm02",
      "Mulshrolate2RX", "And", "1", "--CuConcurrency=1", "--CuDevices=0,0",
      "--Quiet", "--NoFileIo", "--DisableCsvOutputFile"});
  ASSERT_EQ(PH_E_CU_DEVICES_COUNT_MUST_MATCH_CU_CONCONCURRENCY, rejected);

  ASSERT_NO_FATAL_FAILURE(OpenRetryTable(keysPath));
  ULONG ordinal = 0;
  ULONG seeds[] = {0x36B166E3, 0x059700B5, 0x1C080110};
  PERFECT_HASH_TABLE_CREATE_PARAMETER params[4] = {};
  params[0].Id = TableCreateParameterCuConcurrencyId;
  params[0].AsULong = 1;
  params[1].Id = TableCreateParameterCuDevicesId;
  params[1].AsValueArray.Values = &ordinal;
  params[1].AsValueArray.NumberOfValues = 1;
  params[1].AsValueArray.ValueSizeInBytes = sizeof(ordinal);
  params[2].Id = TableCreateParameterSeedsId;
  params[2].AsValueArray.Values = seeds;
  params[2].AsValueArray.NumberOfValues = 3;
  params[2].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
  auto missingPtx = (candidate / "missing.ptx").wstring();
  params[3].Id = TableCreateParameterCuPtxPathId;
  params[3].AsUnicodeString.Buffer = missingPtx.data();
  params[3].AsUnicodeString.Length = static_cast<USHORT>(missingPtx.size() * sizeof(WCHAR));
  params[3].AsUnicodeString.MaximumLength = params[3].AsUnicodeString.Length + sizeof(WCHAR);
  PERFECT_HASH_TABLE_CREATE_PARAMETERS parameters = {};
  parameters.SizeOfStruct = sizeof(parameters);
  parameters.NumberOfElements = 4;
  parameters.Params = params;
  PERFECT_HASH_TABLE_CREATE_FLAGS flags = {};
  flags.NoFileIo = TRUE;
  flags.Quiet = TRUE;
  auto vtbl = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  auto create = [&]() {
    return vtbl->Create(retryTable_, context_, PerfectHashChm02AlgorithmId,
        PerfectHashHashMulshrolate2RXFunctionId, PerfectHashAndMaskFunctionId,
        retryKeys_, &flags, &parameters);
  };
  ASSERT_EQ(PH_E_SYSTEM_CALL_FAILED, create());
  parameters.NumberOfElements = 3;
  ASSERT_EQ(S_OK, create());
  EXPECT_EQ(S_OK, vtbl->Test(retryTable_, retryKeys_, FALSE));
}
#endif

TEST_F(PerfectHashArgvTests, CreatesMissingParentsOfTheOutputDirectory) {
  std::random_device entropy;
  const auto candidate = std::filesystem::temp_directory_path() /
      ("perfecthash-parents-" + std::to_string(entropy()) + "-" +
       std::to_string(entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(candidate));
  retryDirectory_ = candidate;
  const auto keysPath = retryDirectory_ / "Parents.keys";
  {
    const ULONG keys[] = {1, 3, 5, 7};
    std::ofstream file(keysPath, std::ios::binary);
    file.write(reinterpret_cast<const char *>(keys), sizeof(keys));
    ASSERT_TRUE(file.good());
  }

  const auto outputPath = retryDirectory_ / "a" / "b" / "out";
  ASSERT_EQ(S_OK, RunTableCreate({
      "PerfectHashCreate", keysPath.string(), outputPath.string(), "Chm01",
      "MultiplyShiftR", "And", "1", "--Quiet", "--NoFileIo"}));
  EXPECT_TRUE(HasCsvReport(outputPath));
}

#ifndef PH_WINDOWS
// A relative output directory, with parents that are one character long.
TEST_F(PerfectHashArgvTests, CreatesMissingParentsOfARelativeOutputDirectory) {
  std::random_device entropy;
  const auto candidate = std::filesystem::temp_directory_path() /
      ("perfecthash-relative-" + std::to_string(entropy()) + "-" +
       std::to_string(entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(candidate));
  retryDirectory_ = candidate;
  const auto keysPath = retryDirectory_ / "Relative.keys";
  {
    const ULONG keys[] = {1, 3, 5, 7};
    std::ofstream file(keysPath, std::ios::binary);
    file.write(reinterpret_cast<const char *>(keys), sizeof(keys));
    ASSERT_TRUE(file.good());
  }

  const auto previous = std::filesystem::current_path();
  std::filesystem::current_path(retryDirectory_);
  const HRESULT result = RunTableCreate({
      "PerfectHashCreate", keysPath.string(), "a/b/out", "Chm01",
      "MultiplyShiftR", "And", "1", "--Quiet", "--NoFileIo"});
  std::filesystem::current_path(previous);

  ASSERT_EQ(S_OK, result);
  EXPECT_TRUE(HasCsvReport(retryDirectory_ / "a" / "b" / "out"));
}
#endif

TEST_F(PerfectHashArgvTests, ValidatesMinimumKeysPathLengthBeforeLoading) {
  // A valid keys path reaches the required output-directory check. This tests
  // the path length without creating a file at the root of the filesystem.
  auto validateKeysPath = [&](std::wstring path) {
    UNICODE_STRING keys = {};
    keys.Buffer = path.data();
    keys.Length = static_cast<USHORT>(path.size() * sizeof(WCHAR));
    keys.MaximumLength = keys.Length + sizeof(WCHAR);
    return context_->Vtbl->TableCreate(
        context_, &keys, nullptr, PerfectHashChm01AlgorithmId,
        PerfectHashHashMultiplyShiftRFunctionId, PerfectHashAndMaskFunctionId,
        nullptr, nullptr, nullptr, nullptr, nullptr);
  };

#ifdef PH_WINDOWS
  EXPECT_EQ(E_POINTER, validateKeysPath(L"C:\\k"));
  EXPECT_EQ(E_INVALIDARG, validateKeysPath(L"C:\\"));
#else
  EXPECT_EQ(E_POINTER, validateKeysPath(L"/k"));
  EXPECT_EQ(E_POINTER, validateKeysPath(L"k"));
#endif
}

TEST_F(PerfectHashArgvTests, InvalidAlgorithmId) {
  const std::vector<std::string> args = {
      "PerfectHashCreate",
      "keys",
      "out",
      "NotAnAlgorithm",
      "MultiplyShiftR",
      "And",
      "1",
  };

  EXPECT_EQ(PH_E_INVALID_ALGORITHM_ID, RunTableCreate(args));
}

TEST_F(PerfectHashArgvTests, InvalidHashFunctionId) {
  const std::vector<std::string> args = {
      "PerfectHashCreate",
      "keys",
      "out",
      "Chm01",
      "NotAHash",
      "And",
      "1",
  };

  EXPECT_EQ(PH_E_INVALID_HASH_FUNCTION_ID, RunTableCreate(args));
}

TEST_F(PerfectHashArgvTests, InvalidMaskFunctionId) {
  const std::vector<std::string> args = {
      "PerfectHashCreate",
      "keys",
      "out",
      "Chm01",
      "MultiplyShiftR",
      "NotAMask",
      "1",
  };

  EXPECT_EQ(PH_E_INVALID_MASK_FUNCTION_ID, RunTableCreate(args));
}

TEST_F(PerfectHashArgvTests, MissingTableCreateParamValue) {
  const std::vector<std::string> args = {
      "PerfectHashCreate",
      "keys",
      "out",
      "Chm01",
      "MultiplyShiftR",
      "And",
      "1",
      "--GraphImpl",
  };

  EXPECT_EQ(PH_E_COMMANDLINE_ARG_MISSING_VALUE, RunTableCreate(args));
}

TEST_F(PerfectHashArgvTests, InvalidCommandLineArg) {
  const std::vector<std::string> args = {
      "PerfectHashCreate",
      "keys",
      "out",
      "Chm01",
      "MultiplyShiftR",
      "And",
      "1",
      "--ThisFlagDoesNotExist",
  };

  EXPECT_EQ(PH_E_INVALID_COMMANDLINE_ARG, RunTableCreate(args));
}

TEST_F(PerfectHashArgvTests, GpuBestCoverageCsvAnd64BitTarget) {
  std::random_device entropy;
  const auto candidate = std::filesystem::temp_directory_path() /
      ("perfecthash-gpu-best-" + std::to_string(entropy()) + "-" +
       std::to_string(entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(candidate));
  retryDirectory_ = candidate;

  const auto keysDir = retryDirectory_ / "keys";
  const auto tableOut = retryDirectory_ / "table-out";
  const auto bulkOut = retryDirectory_ / "bulk-out";
  const auto targetOut = retryDirectory_ / "target-out";
  ASSERT_TRUE(std::filesystem::create_directory(keysDir));
  ASSERT_TRUE(std::filesystem::create_directory(tableOut));
  ASSERT_TRUE(std::filesystem::create_directory(bulkOut));
  ASSERT_TRUE(std::filesystem::create_directory(targetOut));

  const auto keysPath = keysDir / "GpuBest600.keys";
  {
    std::vector<ULONG> keys(600);
    for (size_t i = 0; i < keys.size(); ++i) {
      keys[i] = static_cast<ULONG>((i + 1) * 17u);
    }
    std::ofstream file(keysPath, std::ios::binary);
    file.write(reinterpret_cast<const char *>(keys.data()),
               static_cast<std::streamsize>(keys.size() * sizeof(ULONG)));
    ASSERT_TRUE(file.good());
  }

  auto runFreshContext = [&](bool bulk,
                             const std::vector<std::string> &args) -> HRESULT {
    PPERFECT_HASH_CONTEXT fresh = nullptr;
    HRESULT hr = classFactory_->Vtbl->CreateInstance(
        classFactory_,
        nullptr,
#ifdef PH_WINDOWS
        IID_PERFECT_HASH_CONTEXT,
#else
        &IID_PERFECT_HASH_CONTEXT,
#endif
        reinterpret_cast<void **>(&fresh));
    if (hr < 0 || fresh == nullptr) {
      return hr;
    }
#ifdef PH_WINDOWS
    std::vector<std::wstring> wideArgs;
    std::wstring cmd;
    for (size_t i = 0; i < args.size(); ++i) {
      wideArgs.emplace_back(args[i].begin(), args[i].end());
      if (i > 0) {
        cmd.push_back(L' ');
      }
      cmd.append(wideArgs.back());
    }
    std::vector<PWSTR> argvw;
    for (auto &w : wideArgs) {
      argvw.push_back(const_cast<PWSTR>(w.c_str()));
    }
    hr = bulk ? fresh->Vtbl->BulkCreateArgvW(
                    fresh, static_cast<ULONG>(argvw.size()), argvw.data(),
                    const_cast<PWSTR>(cmd.c_str()))
              : fresh->Vtbl->TableCreateArgvW(
                    fresh, static_cast<ULONG>(argvw.size()), argvw.data(),
                    const_cast<PWSTR>(cmd.c_str()));
#else
    std::vector<char *> argva;
    for (const auto &a : args) {
      argva.push_back(const_cast<char *>(a.c_str()));
    }
    hr = bulk ? fresh->Vtbl->BulkCreateArgvA(
                    fresh, static_cast<ULONG>(argva.size()), argva.data())
              : fresh->Vtbl->TableCreateArgvA(
                    fresh, static_cast<ULONG>(argva.size()), argva.data());
#endif
    fresh->Vtbl->Release(fresh);
    return hr;
  };

  // Negative and >64-bit integer targets must be rejected.
  EXPECT_EQ(
      PH_E_INVALID_BEST_COVERAGE_TARGET_VALUE,
      runFreshContext(
          false,
          {"PerfectHashCreate", keysPath.string(), tableOut.string(), "Chm01",
           "MultiplyShiftR", "And", "1", "--FindBestGraph",
           "--BestCoverageType=HighestGpuSectorScore",
           "--BestCoverageTargetValue=-1"}));
  EXPECT_EQ(
      PH_E_INVALID_BEST_COVERAGE_TARGET_VALUE,
      runFreshContext(
          false,
          {"PerfectHashCreate", keysPath.string(), tableOut.string(), "Chm01",
           "MultiplyShiftR", "And", "1", "--FindBestGraph",
           "--BestCoverageType=HighestGpuSectorScore",
           "--BestCoverageTargetValue=18446744073709551616"}));

  // 32-bit count predicates must reject >32-bit targets.
  EXPECT_EQ(
      PH_E_INVALID_BEST_COVERAGE_TARGET_VALUE,
      runFreshContext(
          false,
          {"PerfectHashCreate", keysPath.string(), tableOut.string(), "Chm01",
           "MultiplyShiftR", "And", "1", "--FindBestGraph",
           "--BestCoverageType=LowestNumberOfUsedGpuSectors",
           "--BestCoverageTargetValue=4294967296"}));

  auto parseFirstCsv = [](const std::filesystem::path &dir) {
    std::filesystem::path csvPath;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().extension() == ".csv") {
        csvPath = entry.path();
        break;
      }
    }
    std::ifstream in(csvPath);
    std::string headerLine;
    std::string rowLine;
    std::getline(in, headerLine);
    std::getline(in, rowLine);

    auto splitCsv = [](const std::string &line) {
      std::vector<std::string> cols;
      size_t start = 0;
      bool inQuotes = false;
      for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '"') {
          inQuotes = !inQuotes;
        } else if (line[i] == ',' && !inQuotes) {
          cols.push_back(line.substr(start, i - start));
          start = i + 1;
        }
      }
      cols.push_back(line.substr(start));
      return cols;
    };

    return std::make_pair(splitCsv(headerLine), splitCsv(rowLine));
  };

  // Single-table CSV with native Assigned16 + HighestGpuSectorRank.
  ASSERT_EQ(
      S_OK,
      runFreshContext(
          false,
          {"PerfectHashCreate", keysPath.string(), tableOut.string(), "Chm01",
           "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
           "--SkipTestAfterCreate", "--FindBestGraph",
           "--BestCoverageType=HighestGpuSectorRank",
           "--BestCoverageAttempts=1"}));
  {
    const auto [headers, row] = parseFirstCsv(tableOut);
    ASSERT_EQ(headers.size(), row.size());
    auto colVal = [&](const std::string &name) -> std::string {
      for (size_t i = 0; i < headers.size(); ++i) {
        if (headers[i] == name) {
          return row[i];
        }
      }
      return {};
    };
    const std::string bestStr = colVal("BestGraph1_Value");
    const double bestVal = std::stod(bestStr);
    const unsigned long long score = std::stoull(colVal("Score"));
    const double rank = std::stod(colVal("Rank"));
    EXPECT_GT(bestVal, 0.01);
    EXPECT_LT(bestVal, 1.0);
    const auto dotPos = bestStr.find('.');
    ASSERT_NE(std::string::npos, dotPos);
#ifndef _WIN32
    EXPECT_EQ(6u, bestStr.size() - dotPos - 1u);
#else
    EXPECT_GE(bestStr.size() - dotPos - 1u, 6u);
#endif
    EXPECT_GT(score, 0ULL);
    EXPECT_GT(rank, 0.01);
    EXPECT_LT(rank, 1.0);
  }

  // Bulk-create CSV with native Assigned16 + HighestGpuSectorRank.
  ASSERT_EQ(
      S_OK,
      runFreshContext(
          true,
          {"PerfectHashBulkCreate", keysDir.string(), bulkOut.string(), "Chm01",
           "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
           "--SkipTestAfterCreate", "--FindBestGraph",
           "--BestCoverageType=HighestGpuSectorRank",
           "--BestCoverageAttempts=1"}));
  {
    const auto [headers, row] = parseFirstCsv(bulkOut);
    ASSERT_EQ(headers.size(), row.size());
    auto colVal = [&](const std::string &name) -> std::string {
      for (size_t i = 0; i < headers.size(); ++i) {
        if (headers[i] == name) {
          return row[i];
        }
      }
      return {};
    };
    const std::string bestStr = colVal("BestGraph1_Value");
    const double bestVal = std::stod(bestStr);
    const unsigned long long score = std::stoull(colVal("Score"));
    const double rank = std::stod(colVal("Rank"));
    EXPECT_GT(bestVal, 0.01);
    EXPECT_LT(bestVal, 1.0);
    const auto dotPos = bestStr.find('.');
    ASSERT_NE(std::string::npos, dotPos);
#ifndef _WIN32
    EXPECT_EQ(6u, bestStr.size() - dotPos - 1u);
#else
    EXPECT_GE(bestStr.size() - dotPos - 1u, 6u);
#endif
    EXPECT_GT(score, 0ULL);
    EXPECT_GT(rank, 0.01);
    EXPECT_LT(rank, 1.0);
  }

  // 64-bit GpuSectorScore target 4294967296 (2^32) must parse as 2^32, not 0,
  // so solving runs all FixedAttempts=8 attempts rather than stopping on the
  // first solved graph.
  ASSERT_EQ(
      S_OK,
      runFreshContext(
          false,
          {"PerfectHashCreate", keysPath.string(), targetOut.string(), "Chm01",
           "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
           "--SkipTestAfterCreate", "--FindBestGraph",
           "--BestCoverageType=HighestGpuSectorScore",
           "--BestCoverageTargetValue=4294967296",
           "--FixedAttempts=8"}));
  {
    const auto [headers, row] = parseFirstCsv(targetOut);
    ASSERT_EQ(headers.size(), row.size());
    bool foundAttempts = false;
    bool foundSuccessful = false;
    for (size_t i = 0; i < headers.size(); ++i) {
      if (headers[i] == "Attempts") {
        foundAttempts = true;
        EXPECT_GE(std::stoull(row[i]), 8ULL);
      } else if (headers[i] == "SuccessfulAttempts") {
        foundSuccessful = true;
        EXPECT_GE(std::stoull(row[i]), 2ULL);
      }
    }
    EXPECT_TRUE(foundAttempts);
    EXPECT_TRUE(foundSuccessful);
  }

  // Ordinary (non-FindBestGraph) FixedAttempts CSV with native Assigned16
  // must also read Score and Rank from Table->Coverage16 offsets.
  const auto ordinaryOut = retryDirectory_ / "ordinary-out";
  ASSERT_TRUE(std::filesystem::create_directory(ordinaryOut));
  ASSERT_EQ(
      S_OK,
      runFreshContext(
          false,
          {"PerfectHashCreate", keysPath.string(), ordinaryOut.string(),
           "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
           "--SkipTestAfterCreate", "--FixedAttempts=5"}));
  {
    const auto [headers, row] = parseFirstCsv(ordinaryOut);
    ASSERT_EQ(headers.size(), row.size());
    auto colVal = [&](const std::string &name) -> std::string {
      for (size_t i = 0; i < headers.size(); ++i) {
        if (headers[i] == name) {
          return row[i];
        }
      }
      return {};
    };
    if (std::stoull(colVal("SuccessfulAttempts")) > 0ULL) {
      EXPECT_GT(std::stoull(colVal("Score")), 0ULL);
      EXPECT_GT(std::stod(colVal("Rank")), 0.01);
    }
  }

  // Culled hash names and legacy pre-cull numeric hash IDs must be rejected
  // specifically with PH_E_INVALID_HASH_FUNCTION_ID.
  EXPECT_EQ(
      PH_E_INVALID_HASH_FUNCTION_ID,
      runFreshContext(
          false,
          {"PerfectHashCreate", keysPath.string(), ordinaryOut.string(),
           "Chm01", "Mulshrolate3RX", "And", "1", "--Silent", "--NoFileIo"}));
  EXPECT_EQ(
      PH_E_INVALID_HASH_FUNCTION_ID,
      runFreshContext(
          false,
          {"PerfectHashCreate", keysPath.string(), ordinaryOut.string(),
           "Chm01", "23", "And", "1", "--Silent", "--NoFileIo"}));
}

TEST_F(PerfectHashArgvTests, DefaultOddSeedsAndDisableOddSeedsToggle) {
  std::random_device entropy;
  const auto candidate = std::filesystem::temp_directory_path() /
      ("perfecthash-odd-seeds-" + std::to_string(entropy()) + "-" +
       std::to_string(entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(candidate));
  retryDirectory_ = candidate;

  const auto keysDir = retryDirectory_ / "odd-seed-keys";
  const auto oddOut = retryDirectory_ / "odd-seeds-out";
  const auto rawOut1 = retryDirectory_ / "raw-seeds-out1";
  const auto rawOut2 = retryDirectory_ / "raw-seeds-out2";
  const auto msbOut = retryDirectory_ / "msb-classic-msrx-out";
  const auto maskOut = retryDirectory_ / "partial-weighted-mask-out";
  const auto rxClampOut = retryDirectory_ / "rx-byte1-clamp-out";
  ASSERT_TRUE(std::filesystem::create_directory(keysDir));
  ASSERT_TRUE(std::filesystem::create_directory(oddOut));
  ASSERT_TRUE(std::filesystem::create_directory(rawOut1));
  ASSERT_TRUE(std::filesystem::create_directory(rawOut2));
  ASSERT_TRUE(std::filesystem::create_directory(msbOut));
  ASSERT_TRUE(std::filesystem::create_directory(maskOut));
  ASSERT_TRUE(std::filesystem::create_directory(rxClampOut));

  const auto keysPath = keysDir / "OddSeeds600.keys";
  {
    std::vector<ULONG> keys(600);
    for (size_t i = 0; i < keys.size(); ++i) {
      keys[i] = static_cast<ULONG>((i + 1) * 17u);
    }
    std::ofstream file(keysPath, std::ios::binary);
    file.write(reinterpret_cast<const char *>(keys.data()),
               static_cast<std::streamsize>(keys.size() * sizeof(ULONG)));
    ASSERT_TRUE(file.good());
  }

  // Key 0x80000000 is fixed by every odd 32-bit multiplier modulo 2^32;
  // Classic non-bipartite MultiplyShiftRX must solve this keyset cleanly via
  // even-attempt singly-even Seed2 alternation.
  const auto msbKeysPath = keysDir / "MsbFixedPoint8.keys";
  {
    const std::vector<ULONG> msbKeys = {1u, 2u, 3u, 4u,
                                        5u, 6u, 7u, 0x80000000u};
    std::ofstream file(msbKeysPath, std::ios::binary);
    file.write(reinterpret_cast<const char *>(msbKeys.data()),
               static_cast<std::streamsize>(msbKeys.size() * sizeof(ULONG)));
    ASSERT_TRUE(file.good());
  }

  auto runCreate = [&](const std::vector<std::string> &args) -> HRESULT {
    PPERFECT_HASH_CONTEXT fresh = nullptr;
#ifdef PH_WINDOWS
    HRESULT hr = classFactory_->Vtbl->CreateInstance(
        classFactory_,
        nullptr,
        IID_PERFECT_HASH_CONTEXT,
        reinterpret_cast<void **>(&fresh));
#else
    HRESULT hr = classFactory_->Vtbl->CreateInstance(
        classFactory_,
        nullptr,
        &IID_PERFECT_HASH_CONTEXT,
        reinterpret_cast<void **>(&fresh));
#endif
    if (hr < 0 || fresh == nullptr) {
      return hr;
    }
#ifdef PH_WINDOWS
    std::vector<std::wstring> wideArgs;
    std::wstring cmd;
    for (size_t i = 0; i < args.size(); ++i) {
      wideArgs.emplace_back(args[i].begin(), args[i].end());
      if (i > 0) {
        cmd.push_back(L' ');
      }
      cmd.append(wideArgs.back());
    }
    std::vector<PWSTR> argvw;
    for (auto &w : wideArgs) {
      argvw.push_back(const_cast<PWSTR>(w.c_str()));
    }
    hr = fresh->Vtbl->TableCreateArgvW(fresh,
                                       static_cast<ULONG>(argvw.size()),
                                       argvw.data(),
                                       const_cast<PWSTR>(cmd.c_str()));
#else
    std::vector<char *> argva;
    for (const auto &a : args) {
      argva.push_back(const_cast<char *>(a.c_str()));
    }
    hr = fresh->Vtbl->TableCreateArgvA(
        fresh, static_cast<ULONG>(argva.size()), argva.data());
#endif
    fresh->Vtbl->Release(fresh);
    return hr;
  };

  auto parseFirstCsv = [](const std::filesystem::path &dir) {
    std::filesystem::path csvPath;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().extension() == ".csv") {
        csvPath = entry.path();
        break;
      }
    }
    std::ifstream in(csvPath);
    std::string headerLine;
    std::string rowLine;
    std::getline(in, headerLine);
    std::getline(in, rowLine);

    auto splitCsv = [](const std::string &line) {
      std::vector<std::string> cols;
      size_t start = 0;
      bool inQuotes = false;
      for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '"') {
          inQuotes = !inQuotes;
        } else if (line[i] == ',' && !inQuotes) {
          cols.push_back(line.substr(start, i - start));
          start = i + 1;
        }
      }
      cols.push_back(line.substr(start));
      return cols;
    };

    return std::make_pair(splitCsv(headerLine), splitCsv(rowLine));
  };

  auto getCol = [](const std::vector<std::string> &h,
                   const std::vector<std::string> &r,
                   const std::string &name) -> std::string {
    for (size_t i = 0; i < h.size() && i < r.size(); ++i) {
      if (h[i] == name) {
        return r[i];
      }
    }
    return {};
  };

  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", keysPath.string(), oddOut.string(),
                 "Chm01", "Mulshrolate4RX", "And", "1", "--Silent",
                 "--NoFileIo", "--Rng=Philox43210", "--RngSeed=0x20261212"}));
  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", keysPath.string(), rawOut1.string(),
                 "Chm01", "Mulshrolate4RX", "And", "1", "--Silent",
                 "--NoFileIo", "--DisableOddSeeds", "--Rng=Philox43210",
                 "--RngSeed=0x20261212"}));
  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", keysPath.string(), rawOut2.string(),
                 "Chm01", "Mulshrolate4RX", "And", "1", "--Silent",
                 "--NoFileIo", "--UseRawSeeds", "--Rng=Philox43210",
                 "--RngSeed=0x20261212"}));

  {
    const auto [oddH, oddR] = parseFirstCsv(oddOut);
    const auto [rawH1, rawR1] = parseFirstCsv(rawOut1);
    const auto [rawH2, rawR2] = parseFirstCsv(rawOut2);
    ASSERT_FALSE(oddH.empty());
    ASSERT_EQ(oddH.size(), oddR.size());
    ASSERT_FALSE(rawH1.empty());
    ASSERT_EQ(rawH1.size(), rawR1.size());
    ASSERT_FALSE(rawH2.empty());
    ASSERT_EQ(rawH2.size(), rawR2.size());

    for (const char *col :
         {"Seed1", "Seed2", "Seed3", "Seed4", "Seed5", "Attempts"}) {
      ASSERT_FALSE(getCol(oddH, oddR, col).empty()) << col;
      ASSERT_FALSE(getCol(rawH1, rawR1, col).empty()) << col;
      ASSERT_FALSE(getCol(rawH2, rawR2, col).empty()) << col;
    }

    const uint32_t oddS1 =
        static_cast<uint32_t>(std::stoul(getCol(oddH, oddR, "Seed1"), 0, 0));
    const uint32_t oddS2 =
        static_cast<uint32_t>(std::stoul(getCol(oddH, oddR, "Seed2"), 0, 0));
    const uint32_t oddS3 =
        static_cast<uint32_t>(std::stoul(getCol(oddH, oddR, "Seed3"), 0, 0));
    const uint32_t oddS4 =
        static_cast<uint32_t>(std::stoul(getCol(oddH, oddR, "Seed4"), 0, 0));
    const uint32_t oddS5 =
        static_cast<uint32_t>(std::stoul(getCol(oddH, oddR, "Seed5"), 0, 0));
    const uint64_t oddAttempts =
        std::stoull(getCol(oddH, oddR, "Attempts"), 0, 0);
    EXPECT_LE(oddAttempts, 64ULL);
    EXPECT_EQ(1u, oddS1 & 1u);
    EXPECT_EQ(1u, oddS2 & 1u);
    EXPECT_EQ(1u, oddS4 & 1u);
    EXPECT_EQ(1u, oddS5 & 1u);
    EXPECT_NE(0u, (oddS3 >> 8u) & 31u);
    EXPECT_NE(0u, (oddS3 >> 16u) & 31u);

    // Raw opt-out on this deterministic seed draw yields an even Seed5
    // (0x6e187bdc vs normalized 0x6e187bdd), proving normalization is off,
    // and both alias spellings must produce bit-identical CSV outputs.
    const uint32_t rawS5 = static_cast<uint32_t>(
        std::stoul(getCol(rawH1, rawR1, "Seed5"), 0, 0));
    EXPECT_EQ(0u, rawS5 & 1u);
    EXPECT_NE(oddS5, rawS5);
    for (const char *col :
         {"Seed1", "Seed2", "Seed3", "Seed4", "Seed5", "Attempts"}) {
      EXPECT_EQ(getCol(rawH1, rawR1, col), getCol(rawH2, rawR2, col));
    }
  }

  // Bounded Classic non-bipartite regression tests with key 0x80000000
  // present, including partial --Seeds overrides pinning one odd multiplier
  // or equal shift/rotate bytes across both legs.
  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", msbKeysPath.string(), msbOut.string(),
                 "Chm01", "MultiplyShiftRX", "And", "1", "--Silent",
                 "--NoFileIo", "--MaxNumberOfTableResizes=0",
                 "--TargetNumberOfSolutions=1", "--MaxAttempts=64",
                 "--Rng=Philox43210", "--RngSeed=0x20261212"}));
  {
    const auto [msbH, msbR] = parseFirstCsv(msbOut);
    ASSERT_EQ(msbH.size(), msbR.size());
    ASSERT_FALSE(getCol(msbH, msbR, "Seed1").empty());
    ASSERT_FALSE(getCol(msbH, msbR, "Seed2").empty());
    ASSERT_FALSE(getCol(msbH, msbR, "Attempts").empty());
    const uint32_t s1 =
        static_cast<uint32_t>(std::stoul(getCol(msbH, msbR, "Seed1"), 0, 0));
    const uint32_t s2 =
        static_cast<uint32_t>(std::stoul(getCol(msbH, msbR, "Seed2"), 0, 0));
    const uint64_t msbAttempts =
        std::stoull(getCol(msbH, msbR, "Attempts"), 0, 0);
    EXPECT_LE(msbAttempts, 64ULL);
    EXPECT_EQ(1u, s1 & 1u);
    EXPECT_EQ(2u, s2 & 3u);
  }

  const auto msbPartial1 = retryDirectory_ / "msb-partial-s2-pinned";
  const auto msbPartial2 = retryDirectory_ / "msb-partial-msr-eq-shift";
  const auto msbPartial3 = retryDirectory_ / "msb-partial-m2rx-eq-rot";
  ASSERT_TRUE(std::filesystem::create_directory(msbPartial1));
  ASSERT_TRUE(std::filesystem::create_directory(msbPartial2));
  ASSERT_TRUE(std::filesystem::create_directory(msbPartial3));

  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", msbKeysPath.string(),
                 msbPartial1.string(), "Chm01", "MultiplyShiftRX", "And", "1",
                 "--Silent", "--NoFileIo", "--MaxNumberOfTableResizes=0",
                 "--TargetNumberOfSolutions=1", "--MaxAttempts=64",
                 "--Seeds=0,1", "--Rng=Philox43210",
                 "--RngSeed=0x20261212"}));
  {
    const auto [pH, pR] = parseFirstCsv(msbPartial1);
    ASSERT_EQ(pH.size(), pR.size());
    ASSERT_FALSE(getCol(pH, pR, "Seed1").empty());
    ASSERT_FALSE(getCol(pH, pR, "Seed2").empty());
    ASSERT_FALSE(getCol(pH, pR, "Attempts").empty());
    const uint32_t s1 =
        static_cast<uint32_t>(std::stoul(getCol(pH, pR, "Seed1"), 0, 0));
    const uint32_t s2 =
        static_cast<uint32_t>(std::stoul(getCol(pH, pR, "Seed2"), 0, 0));
    const uint64_t pAttempts =
        std::stoull(getCol(pH, pR, "Attempts"), 0, 0);
    EXPECT_LE(pAttempts, 64ULL);
    EXPECT_EQ(2u, s1 & 3u);
    EXPECT_EQ(1u, s2);
  }

  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", msbKeysPath.string(),
                 msbPartial2.string(), "Chm01", "MultiplyShiftR", "And", "1",
                 "--Silent", "--NoFileIo", "--MaxNumberOfTableResizes=0",
                 "--TargetNumberOfSolutions=1", "--MaxAttempts=64",
                 "--Seeds=0,0,0x1c1c", "--Rng=Philox43210",
                 "--RngSeed=0x20261212"}));
  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", msbKeysPath.string(),
                 msbPartial3.string(), "Chm01", "Mulshrolate2RX", "And", "1",
                 "--Silent", "--NoFileIo", "--MaxNumberOfTableResizes=0",
                 "--TargetNumberOfSolutions=1", "--MaxAttempts=64",
                 "--Seeds=0,0,0x010100",
                 "--Rng=Philox43210", "--RngSeed=0x20261212"}));

  // Partial weighted seed mask (--Seed3Byte1MaskCounts pinning Byte1 = 8) must
  // still normalize and mask Seed3.Byte2 into [0, HashShift] (< 32) within the
  // bounded normalized attempt window.
  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", msbKeysPath.string(), maskOut.string(),
                 "Chm01", "MultiplyShiftR", "And", "1", "--Silent",
                 "--NoFileIo", "--MaxNumberOfTableResizes=0",
                 "--TargetNumberOfSolutions=1", "--MaxAttempts=64",
                 "--Rng=Philox43210", "--RngSeed=0x20261212",
                 "--Seed3Byte1MaskCounts=0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,"
                 "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"}));
  {
    const auto [mH, mR] = parseFirstCsv(maskOut);
    ASSERT_EQ(mH.size(), mR.size());
    ASSERT_FALSE(getCol(mH, mR, "Seed3").empty());
    ASSERT_FALSE(getCol(mH, mR, "NumberOfVertices").empty());
    ASSERT_FALSE(getCol(mH, mR, "Attempts").empty());
    const uint32_t s3 =
        static_cast<uint32_t>(std::stoul(getCol(mH, mR, "Seed3"), 0, 0));
    const uint32_t numVerts = static_cast<uint32_t>(
        std::stoul(getCol(mH, mR, "NumberOfVertices"), 0, 0));
    const uint64_t mAttempts =
        std::stoull(getCol(mH, mR, "Attempts"), 0, 0);
    EXPECT_LE(mAttempts, 64ULL);
    uint32_t log2v = 0u;
    while ((1u << log2v) < numVerts) {
      ++log2v;
    }
    const uint32_t hashShift = 32u - log2v;
    EXPECT_EQ(8u, s3 & 0xFFu);
    EXPECT_LE((s3 >> 8u) & 0xFFu, hashShift);
    EXPECT_LT((s3 >> 8u) & 0xFFu, 32u);
  }

  // Explicit --Seeds supplying an under-shifted Seed3.Byte1 (0x08 < HashShift)
  // on a maskless RX hash must clamp Byte1 up to HashShift while preserving
  // explicit rotate bytes (0x01, 0x02).
  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", msbKeysPath.string(), rxClampOut.string(),
                 "Chm01", "Mulshrolate2RX", "And", "1", "--Silent",
                 "--NoFileIo", "--Seeds=0,0,0x00020108",
                 "--Rng=Philox43210", "--RngSeed=0x20261212"}));
  {
    const auto [rxH, rxR] = parseFirstCsv(rxClampOut);
    ASSERT_EQ(rxH.size(), rxR.size());
    ASSERT_FALSE(getCol(rxH, rxR, "Seed3").empty());
    ASSERT_FALSE(getCol(rxH, rxR, "NumberOfVertices").empty());
    const uint32_t s3 =
        static_cast<uint32_t>(std::stoul(getCol(rxH, rxR, "Seed3"), 0, 0));
    const uint32_t numVerts = static_cast<uint32_t>(
        std::stoul(getCol(rxH, rxR, "NumberOfVertices"), 0, 0));
    uint32_t log2v = 0u;
    while ((1u << log2v) < numVerts) {
      ++log2v;
    }
    EXPECT_EQ(32u - log2v, s3 & 0xFFu);
    EXPECT_EQ(0x01u, (s3 >> 8u) & 0xFFu);
    EXPECT_EQ(0x02u, (s3 >> 16u) & 0xFFu);
  }

  // Eight high-nibble multiples of 2^28 have no Classic Mulshrolate2RX
  // solution at V = 16 when both rotation counts are forced nonzero; verify
  // the post-64-attempt 1-in-4 raw RNG fallback solves without resizing.
  const auto highNibKeysPath = keysDir / "HighNibble8.keys";
  {
    const std::vector<ULONG> highNibKeys = {
        0x10000000u, 0x20000000u, 0x30000000u, 0x40000000u,
        0x80000000u, 0x90000000u, 0xB0000000u, 0xC0000000u};
    std::ofstream file(highNibKeysPath, std::ios::binary);
    file.write(reinterpret_cast<const char *>(highNibKeys.data()),
               static_cast<std::streamsize>(highNibKeys.size() * sizeof(ULONG)));
    ASSERT_TRUE(file.good());
  }
  const auto highNibOut = retryDirectory_ / "high-nibble-m2rx-out";
  ASSERT_TRUE(std::filesystem::create_directory(highNibOut));
  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", highNibKeysPath.string(),
                 highNibOut.string(), "Chm01", "Mulshrolate2RX", "And", "1",
                 "--Silent", "--NoFileIo", "--MaxNumberOfTableResizes=0",
                 "--TargetNumberOfSolutions=1", "--MaxAttempts=2048",
                 "--Rng=Philox43210", "--RngSeed=0x2019090319811025"}));
  {
    const auto [hnH, hnR] = parseFirstCsv(highNibOut);
    ASSERT_EQ(hnH.size(), hnR.size());
    for (const char *col : {"Seed3", "NumberOfVertices", "Attempts"}) {
      ASSERT_FALSE(getCol(hnH, hnR, col).empty()) << col;
    }
    const uint32_t hnS3 =
        static_cast<uint32_t>(std::stoul(getCol(hnH, hnR, "Seed3"), 0, 0));
    const uint32_t hnVerts = static_cast<uint32_t>(
        std::stoul(getCol(hnH, hnR, "NumberOfVertices"), 0, 0));
    const uint64_t hnAttempts =
        std::stoull(getCol(hnH, hnR, "Attempts"), 0, 0);
    EXPECT_EQ(16u, hnVerts);
    EXPECT_GT(hnAttempts, 64ULL);
    EXPECT_LE(hnAttempts, 2048ULL);
    EXPECT_EQ(0ULL, hnAttempts & 3ULL);
    EXPECT_TRUE(((hnS3 >> 8u) & 31u) == 0u || ((hnS3 >> 16u) & 31u) == 0u);
  }
}

} // namespace

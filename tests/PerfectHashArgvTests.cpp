/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

--*/

#include <gtest/gtest.h>

#include <PerfectHash/PerfectHash.h>
#include <PerfectHash/PerfectHashCliQos.h>
#include <PerfectHash/PerfectHashPcoreSelect.h>

#include <cerrno>
#include <climits>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>

extern "C" HRESULT TestCreateArgvW(
    PPERFECT_HASH_CONTEXT Context, BOOL Bulk, ULONG Count, LPWSTR *Argv,
    LPWSTR CommandLine);
extern "C" PERFECT_HASH_CONTEXT_EXTRACT_TABLE_CREATE_ARGS_FROM_ARGVW
    TestExtractTableCreateArgsFromArgvW;
extern "C" ULONG TestMaxSolveAttempts(PPERFECT_HASH_CONTEXT Context);
extern "C" BOOLEAN TestTableUsesDefaultValues(PPERFECT_HASH_TABLE Table);
extern "C" ULONGLONG TestReserveProjectedAttempt(
    PPERFECT_HASH_CONTEXT Context, ULONG Threshold, ULONG Fixed,
    ULONG Maximum, ULONG Finished);
#ifdef PH_WINDOWS
extern "C" HANDLE TestLowMemoryEvent(PPERFECT_HASH_CONTEXT Context);
#endif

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
    if (FAILED(result) || !classFactory_) {
      FAIL() << "Bootstrap failed to return a class factory, hr=" << result;
    }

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
    if (FAILED(result) || !context_) {
      FAIL() << "CreateInstance failed to return a context, hr=" << result;
    }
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

    return TestCreateArgvW(
        context_, false,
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

  void OpenRetryTable(const std::filesystem::path &keysPath,
                      ULONG keySize = sizeof(ULONG),
                      PPERFECT_HASH_KEYS_LOAD_FLAGS LoadFlags = nullptr) {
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
    if (!retryKeys_) {
      FAIL() << "CreateInstance returned no keys";
    }
    ASSERT_EQ(S_OK, retryKeys_->Vtbl->Load(retryKeys_, LoadFlags,
                                            &keysString, keySize));
    ASSERT_EQ(S_OK, classFactory_->Vtbl->CreateInstance(
        classFactory_, nullptr, PH_TEST_IID(IID_PERFECT_HASH_TABLE),
        reinterpret_cast<void **>(&retryTable_)));
  }

  void CreateRetryDirectory() {
    std::random_device entropy;
    const auto candidate = std::filesystem::temp_directory_path() /
        ("perfecthash-optional-" + std::to_string(entropy()) + "-" +
         std::to_string(entropy()));
    ASSERT_TRUE(std::filesystem::create_directory(candidate));
    retryDirectory_ = candidate;
  }

  void OpenProjectedTable() {
    ASSERT_NO_FATAL_FAILURE(CreateRetryDirectory());
    const auto keysPath = retryDirectory_ / "Projected.8.keys";
    {
      const ULONGLONG keys[] = {0xffffffff00000001ULL, 0xffffffff00000002ULL};
      std::ofstream file(keysPath, std::ios::binary);
      file.write(reinterpret_cast<const char *>(keys), sizeof(keys));
      ASSERT_TRUE(file.good());
    }

    ASSERT_NO_FATAL_FAILURE(OpenRetryTable(keysPath, sizeof(ULONGLONG)));
    ASSERT_EQ(S_OK, context_->Vtbl->SetMaximumConcurrency(context_, 1));
  }

  void CheckTuneBestGraphBudgetConflict(const char *First, const char *Second) {
    ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
    EXPECT_EQ(PH_E_FIXED_ATTEMPTS_CONFLICTS_WITH_MINMAX_ATTEMPTS,
              RunTableCreate({
                  "PerfectHashCreate",
                  (retryDirectory_ / "Projected.8.keys").string(),
                  (retryDirectory_ / "out").string(), "Chm01",
                  "MultiplyShiftRX", "And", "1", "--NoFileIo", "--Quiet",
                  "--DisableCsvOutputFile", "--KeySizeInBytes=8",
                  "--TuneBestGraph", First, Second}));
  }

  enum class TableShape { Classic, Clamped, Bipartite, FastRange, Asymmetric };
  void CheckLoadMasks(TableShape Shape);

  void CheckContextMask(bool Bulk) {
    ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
    const auto Output = retryDirectory_ / "out";
    auto SourceName = (Bulk ? retryDirectory_ :
                       retryDirectory_ / "Projected.8.keys").wstring();
    auto OutputName = Output.wstring();
    auto AsUnicodeString = [](std::wstring &Name) {
      UNICODE_STRING String = {};
      String.Length = static_cast<USHORT>(Name.size() * sizeof(WCHAR));
      String.MaximumLength = String.Length + sizeof(WCHAR);
      String.Buffer = Name.data();
      return String;
    };
    const auto Source = AsUnicodeString(SourceName);
    const auto Destination = AsUnicodeString(OutputName);
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = {};
    Flags.NoFileIo = TRUE;
    Flags.Quiet = TRUE;
    Flags.DisableCsvOutputFile = TRUE;
    PERFECT_HASH_TABLE_CREATE_PARAMETER KeySize = {};
    KeySize.Id = TableCreateParameterKeySizeInBytesId;
    KeySize.AsULong = sizeof(ULONGLONG);
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Params = {};
    Params.SizeOfStruct = sizeof(Params);
    Params.NumberOfElements = 1;
    Params.Params = &KeySize;
    const auto Algorithm = PerfectHashChm01AlgorithmId;
    const auto Hash = PerfectHashHashMultiplyShiftRXFunctionId;
    auto Create = [&](PERFECT_HASH_MASK_FUNCTION_ID Mask) {
      if (Bulk) {
        return context_->Vtbl->BulkCreate(
            context_, &Source, &Destination, Algorithm, Hash, Mask,
            nullptr, nullptr, &Flags, nullptr, &Params);
      }
      return context_->Vtbl->TableCreate(
          context_, &Source, &Destination, Algorithm, Hash, Mask,
          nullptr, nullptr, &Flags, nullptr, &Params);
    };

    EXPECT_EQ(PH_E_INVALID_MASK_FUNCTION_ID,
              Create(PerfectHashModulusMaskFunctionId));

    // Setting the output directory consumes the context's only binding.
    EXPECT_FALSE(std::filesystem::exists(Output));
    PPERFECT_HASH_DIRECTORY Bound = nullptr;
    EXPECT_EQ(PH_E_CONTEXT_BASE_OUTPUT_DIRECTORY_NOT_SET,
              context_->Vtbl->GetBaseOutputDirectory(context_, &Bound));
    if (Bound) {
      Bound->Vtbl->Release(Bound);
    }
    ASSERT_EQ(S_OK, Create(PerfectHashAndMaskFunctionId));
    EXPECT_TRUE(std::filesystem::is_directory(Output));
  }

  static std::string SeedByteWeights(ULONG Byte) {
    return "--Seed3Byte" + std::to_string(Byte) +
        "MaskCounts=0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,"
        "0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0";
  }

  void CheckSeedThreshold(const char *seeds, ULONG expected,
                          unsigned weightedByte = 0) {
    ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
    std::vector<std::string> args = {
        "PerfectHashCreate", (retryDirectory_ / "Projected.8.keys").string(),
        (retryDirectory_ / "out").string(), "Chm01", "MultiplyShiftRX", "And",
        "1", "--NoFileIo", "--Quiet", "--DisableCsvOutputFile",
        "--KeySizeInBytes=8", seeds};
    if (weightedByte) {
      args.push_back(SeedByteWeights(weightedByte));
    }
    ASSERT_EQ(S_OK, RunTableCreate(args));
    EXPECT_EQ(expected, TestMaxSolveAttempts(context_));
  }

  void CheckFastRangeThreshold(const char *Hash, const std::string &Option,
                               ULONG Expected) {
    std::random_device Entropy;
    const auto Root = std::filesystem::temp_directory_path() /
        ("ph-range-" + std::to_string(Entropy()) + "-" +
         std::to_string(Entropy()));
    ASSERT_TRUE(std::filesystem::create_directory(Root));
    retryDirectory_ = Root;
    const auto File = Root / "Range.txt";
    {
      // Use the minimum size for --FindBestGraph to take effect.
      std::ofstream Stream(File);
      for (ULONG Key = 1; Key <= 512; ++Key) {
        Stream << Key << '\n';
      }
      ASSERT_TRUE(Stream.good());
    }
    ASSERT_EQ(S_OK, RunTableCreate({
        "PerfectHashCreate", File.string(), (Root / "out").string(),
        "Chm01", Hash, "And", "1", "--NoFileIo", "--Quiet",
        "--DisableCsvOutputFile", "--UseFastRange", "--FindBestGraph",
        "--BestCoverageAttempts=1",
        "--BestCoverageType=HighestNumberOfEmptyCacheLines", Option}));
    EXPECT_EQ(Expected, TestMaxSolveAttempts(context_));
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

TEST_F(PerfectHashArgvTests, WideProjectedFixedReservation) {
  // A fixed budget is independent of first-winner admission.
  auto reserve = [&](ULONG finished) {
    return TestReserveProjectedAttempt(context_, 2, 3, 0, finished);
  };
  ASSERT_EQ(reserve(0), 1u);
  ASSERT_EQ(reserve(0), 2u);
  EXPECT_EQ(reserve(0), 3u);
  EXPECT_EQ(reserve(1), 0u);
}

TEST_F(PerfectHashArgvTests, WideProjectedMaximumReservation) {
  auto reserve = [&] {
    return TestReserveProjectedAttempt(context_, 2, 0, 1, 0);
  };
  ASSERT_EQ(reserve(), 1u);
  EXPECT_EQ(reserve(), 0u);
}

TEST_F(PerfectHashArgvTests, WideProjectedModulusWithoutParameters) {
#define PH_TEST_HASH_ID(Name) PerfectHashHash##Name##FunctionId,
  const PERFECT_HASH_HASH_FUNCTION_ID HashIds[] = {
      PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY(PH_TEST_HASH_ID)};
#undef PH_TEST_HASH_ID
  PERFECT_HASH_TABLE_CREATE_FLAGS Flags = {};
  Flags.NoFileIo = TRUE;
  Flags.Quiet = TRUE;
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  auto Table = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  for (auto HashId : HashIds) {
    EXPECT_EQ(PH_E_INVALID_MASK_FUNCTION_ID,
              Table->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                            HashId, PerfectHashModulusMaskFunctionId,
                            retryKeys_, &Flags, nullptr)) << HashId;
  }
  EXPECT_EQ(S_OK,
            Table->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                          PerfectHashHashMultiplyShiftRXFunctionId,
                          PerfectHashAndMaskFunctionId, retryKeys_, &Flags,
                          nullptr));
}

TEST_F(PerfectHashArgvTests, Native64IndexDispatch) {
  std::random_device Entropy;
  const auto Root = std::filesystem::temp_directory_path() /
      ("ph-index-" + std::to_string(Entropy()) + "-" + std::to_string(Entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(Root));
  retryDirectory_ = Root;
  const auto File = Root / "Native.txt";
  const ULONG Members[] = {1u, 17u, 0x80000000u, 0xffffffffu};
  {
    std::ofstream Stream(File);
    for (ULONG Member : Members) {
      Stream << Member << '\n';
    }
    // The two wide members share low words with the first two keys.
    Stream << "0x100000001\n0x100000011\n";
    ASSERT_TRUE(Stream.good());
  }

  PERFECT_HASH_KEYS_LOAD_FLAGS LoadFlags = {};
  LoadFlags.DisableImplicitKeyDownsizing = TRUE;
  ASSERT_EQ(S_OK, context_->Vtbl->SetMaximumConcurrency(context_, 1));
  // The multipliers expand to 0x910a2dec00000001 and 0x31b49c251c000001.
  // Pin both seeds and check the actual vertices for key 1, including
  // the second-bank offset for each disjoint layout.
  const struct _NATIVE_HASH_CASE {
    PERFECT_HASH_HASH_FUNCTION_ID Hash;
    bool Force32;
    bool Bipartite;
    bool FastRange;
    ULONG Shift;
    ULONG First;
    ULONG Second;
  } Cases[] = {
      {PerfectHashHashMultiplyShiftRXFunctionId, false, false, false, 28, 9, 3},
      {PerfectHashHashMultiplyShiftRXFunctionId, true, false, false, 28, 9, 3},
      {PerfectHashHashMultiplyShiftRXFunctionId, true, true, false, 29, 4, 9},
      {PerfectHashHashMultiplyShiftRFunctionId, false, true, true, 0x1c1c, 1, 17},
  };
  for (const auto &Case : Cases) {
    SCOPED_TRACE(::testing::Message() << "Force32=" << Case.Force32
                                      << " Shift=" << Case.Shift);
    ASSERT_NO_FATAL_FAILURE(OpenRetryTable(File, sizeof(ULONGLONG), &LoadFlags));
    if (!retryKeys_ || !retryTable_) {
      FAIL() << "Missing native keys or table";
    }
    PERFECT_HASH_KEYS_FLAGS KeyFlags = {};
    ASSERT_EQ(S_OK, retryKeys_->Vtbl->GetFlags(retryKeys_, sizeof(KeyFlags),
                                               &KeyFlags));
    ASSERT_FALSE(KeyFlags.DownsizingOccurred);

    auto Vtbl = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
    PERFECT_HASH_TABLE_CREATE_FLAGS Flags = {};
    Flags.NoFileIo = TRUE;
    Flags.Quiet = TRUE;
    Flags.HashAllKeysFirst = TRUE;
    Flags.DoNotTryUseHash16Impl = Case.Force32;
    Flags.UseBipartiteGraph = Case.Bipartite;
    Flags.UseFastRange = Case.FastRange;
    ULONG Seeds[] = {1, 0x1c000001, Case.Shift};
    PERFECT_HASH_TABLE_CREATE_PARAMETER Params[2] = {};
    Params[0].Id = TableCreateParameterSeedsId;
    Params[0].AsValueArray.Values = Seeds;
    Params[0].AsValueArray.NumberOfValues = 3;
    Params[0].AsValueArray.ValueSizeInBytes = sizeof(ULONG);
    Params[1].Id = TableCreateParameterFixedAttemptsId;
    Params[1].AsULong = 1;
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Parameters = {};
    Parameters.SizeOfStruct = sizeof(Parameters);
    Parameters.NumberOfElements = 2;
    Parameters.Params = Params;
    ASSERT_EQ(S_OK, Vtbl->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                                 Case.Hash, PerfectHashAndMaskFunctionId,
                                 retryKeys_, &Flags, &Parameters));

    PERFECT_HASH_TABLE_FLAGS Actual = {};
    ASSERT_EQ(S_OK, Vtbl->GetFlags(retryTable_, sizeof(Actual), &Actual));
    EXPECT_EQ(Actual.AssignedElementSizeInBits << 3, Case.Force32 ? 32u : 16u);
    ASSERT_NE(Vtbl->Index, nullptr);
    EXPECT_EQ(Vtbl->FastIndex, nullptr);
    EXPECT_EQ(Vtbl->SlowIndex, Case.Force32 ? Vtbl->Index : nullptr);

    const ULONGLONG Expected = (ULONGLONG{Case.Second} << 32) | Case.First;
    EXPECT_EQ(Expected, Vtbl->HashEx(retryTable_, 1));

    if (!Case.Bipartite) {
      ULONG Swapped[] = {Seeds[1], Seeds[0], Seeds[2]};
      ULONGLONG Pair = 0;
      ASSERT_EQ(S_OK, Vtbl->SeededHash(retryTable_, 1, 3, Swapped, &Pair));
      EXPECT_EQ((9ULL << 32) | 3, Pair);
      ASSERT_EQ(S_OK, Vtbl->Hash(retryTable_, 1, &Pair));
      EXPECT_EQ(Expected, Pair);
      EXPECT_EQ(PH_E_INVALID_NUMBER_OF_SEEDS,
                Vtbl->SeededHash(retryTable_, 1, 2, Swapped, &Pair));
    }

    // The public runtime methods take only representable members.
    ULONG Rank = 0;
    for (ULONG Member : Members) {
      ULONG Index = ~0u;
      ULONGLONG Hash = 0;
      ULONGLONG Seeded = 0;
      ASSERT_EQ(S_OK, Vtbl->Hash(retryTable_, Member, &Hash));
      EXPECT_EQ(Hash, Vtbl->HashEx(retryTable_, Member));
      ASSERT_EQ(S_OK, Vtbl->SeededHash(retryTable_, Member, 3, Seeds, &Seeded));
      EXPECT_EQ(Hash, Seeded);
      ASSERT_EQ(S_OK, Vtbl->Index(retryTable_, Member, &Index));
      EXPECT_EQ(Index, Rank);
      ++Rank;
    }
    Vtbl->Release(retryTable_);
    retryTable_ = nullptr;
    retryKeys_->Vtbl->Release(retryKeys_);
    retryKeys_ = nullptr;
  }
}

TEST_F(PerfectHashArgvTests, Native64ContextFlags) {
  std::random_device Entropy;
  const auto Root = std::filesystem::temp_directory_path() /
      ("ph-native-" + std::to_string(Entropy()) + "-" + std::to_string(Entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(Root));
  retryDirectory_ = Root;
  const auto File = Root / "Wide.txt";
  {
    std::ofstream Stream(File);
    Stream << "4294967296\n";
    ASSERT_TRUE(Stream.good());
  }

  auto AsUnicodeString = [](std::wstring &Name) {
    UNICODE_STRING String = {};
    String.Buffer = Name.data();
    String.Length = static_cast<USHORT>(Name.size() * sizeof(WCHAR));
    String.MaximumLength = String.Length + sizeof(WCHAR);
    return String;
  };
  PERFECT_HASH_KEYS_LOAD_FLAGS LoadFlags = {};
  LoadFlags.DisableImplicitKeyDownsizing = TRUE;
  PERFECT_HASH_CONTEXT_BULK_CREATE_FLAGS BulkFlags = {};
  BulkFlags.TextKeys = TRUE;
  PERFECT_HASH_TABLE_CREATE_FLAGS Disabled = {};

  for (bool Bulk : {false, true}) {
    auto InputName = (Bulk ? Root : File).wstring();
    auto OutputName = (Root / (Bulk ? "bulk" : "single")).wstring();
    auto Input = AsUnicodeString(InputName);
    auto Output = AsUnicodeString(OutputName);
    for (bool Omitted : {true, false}) {
      SCOPED_TRACE(::testing::Message() << "bulk=" << Bulk << " omitted=" << Omitted);
      PPERFECT_HASH_CONTEXT Context = nullptr;
      ASSERT_EQ(S_OK, classFactory_->Vtbl->CreateInstance(
          classFactory_, nullptr, PH_TEST_IID(IID_PERFECT_HASH_CONTEXT),
          reinterpret_cast<void **>(&Context)));
      if (!Context) {
        FAIL() << "CreateInstance returned no context";
      }
      auto Flags = Omitted ? nullptr : &Disabled;
      HRESULT Result = Context->Vtbl->SetMaximumConcurrency(Context, 1);
      if (Result == S_OK) {
        Result = Bulk ? Context->Vtbl->BulkCreate(
            Context, &Input, &Output, PerfectHashChm01AlgorithmId,
            PerfectHashHashMultiplyShiftRXFunctionId, PerfectHashAndMaskFunctionId,
            &BulkFlags, &LoadFlags, Flags, nullptr, nullptr)
          : Context->Vtbl->TableCreate(
            Context, &Input, &Output, PerfectHashChm01AlgorithmId,
            PerfectHashHashMultiplyShiftRXFunctionId, PerfectHashAndMaskFunctionId,
            nullptr, &LoadFlags, Flags, nullptr, nullptr);
      }
      Context->Vtbl->Release(Context);
      EXPECT_EQ(Omitted ? S_OK : PH_E_NOT_IMPLEMENTED, Result);
    }
  }
}

#ifdef PH_LINUX
TEST_F(PerfectHashArgvTests, BinaryPublicationCountsUtf8Bytes) {
  std::random_device Entropy;
  const auto Root = std::filesystem::temp_directory_path() /
      ("ph-wide-" + std::to_string(Entropy()) + "-" + std::to_string(Entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(Root));
  retryDirectory_ = Root;
  const auto File = Root / "WidePath.txt";
  std::ofstream(File) << "1\n3\n5\n7\n";

  // U+0141 takes two bytes but one WCHAR. Only the published metadata
  // path exceeds the limit, by one byte including its terminator.
  const std::string Table = "WidePath_Chm01_MultiplyShiftR_And";
  const auto Tail = "/" + Table + "/" + Table + ".pht1:Info";
  const auto Limit = PATH_MAX - Tail.size();
  auto Parent = Root;
  ASSERT_GT(Limit, Parent.native().size() + 3);
  while (Limit - Parent.native().size() > 240) {
    Parent /= std::string(199, 'd');
  }
  const auto Fill = Limit - Parent.native().size() - 3;
  const auto Output = Parent / ("\xc5\x81" + std::string(Fill, 'z'));
  ASSERT_TRUE(std::filesystem::create_directories(Output));

  std::vector<std::wstring> Args = {
      L"PerfectHashCreate", File.wstring(),
      Parent.wstring() + L"/\u0141" + std::wstring(Fill, L'z'),
      L"Chm01", L"MultiplyShiftR", L"And", L"1", L"--Quiet",
      L"--BinaryOnly", L"--DisableCsvOutputFile"};
  std::vector<PWSTR> Argv;
  for (auto &Arg : Args) {
    Argv.push_back(Arg.data());
  }
  WCHAR Command[] = L"probe";
  EXPECT_EQ(PH_E_STRING_BUFFER_OVERFLOW, TestCreateArgvW(
      context_, false, static_cast<ULONG>(Argv.size()), Argv.data(), Command));
  EXPECT_TRUE(std::filesystem::is_empty(Output));
}
#endif

UNICODE_STRING AsString(std::wstring &Name) {
  UNICODE_STRING String = {};
  String.Buffer = Name.data();
  String.Length = static_cast<USHORT>(Name.size() * sizeof(WCHAR));
  String.MaximumLength = String.Length + sizeof(WCHAR);
  return String;
}

auto NewTestPath(PICLASSFACTORY Factory) {
  PPERFECT_HASH_PATH Path = nullptr;
  EXPECT_EQ(S_OK, Factory->Vtbl->CreateInstance(
      Factory, nullptr, PH_TEST_IID(IID_PERFECT_HASH_PATH),
      reinterpret_cast<void **>(&Path)));
  auto Release = [](PPERFECT_HASH_PATH Value) { Value->Vtbl->Release(Value); };
  return std::unique_ptr<PERFECT_HASH_PATH, decltype(Release)>(Path, Release);
}

TEST_F(PerfectHashArgvTests, PathCreateSizesParsedBaseAndClearsStream) {
  auto Source = NewTestPath(classFactory_);
  auto Dest = NewTestPath(classFactory_);
  if (!Source || !Dest) {
    FAIL() << "CreateInstance returned no path";
  }
#ifdef PH_WINDOWS
  std::wstring Name = L"C:\\tmp\\A.keys:old";
#else
  std::wstring Name = L"/tmp/A.keys:old";
#endif
  auto Input = AsString(Name);
  ASSERT_EQ(S_OK, Source->Vtbl->Copy(Source.get(), &Input, nullptr, nullptr));
  std::wstring Suffix = L"abcdefghijklmnop.bin";
  auto Extension = AsString(Suffix);
  UNICODE_STRING Empty = {};
  PCPERFECT_HASH_PATH_PARTS Parts = nullptr;
  ASSERT_EQ(S_OK, Dest->Vtbl->Create(Dest.get(), Source.get(), nullptr, nullptr,
                                     nullptr, nullptr, &Extension, &Empty,
                                     &Parts, nullptr));
  if (!Parts || !Parts->BaseNameA.Buffer || !Parts->BaseNameUpperA.Buffer) {
    FAIL() << "Missing parsed base name";
  }
  EXPECT_EQ(0, Parts->StreamName.Length);
  EXPECT_EQ(3 * sizeof(WCHAR), Parts->Extension.Length);
  EXPECT_STREQ("A_abcdefghijklmnop", Parts->BaseNameA.Buffer);
  EXPECT_STREQ("A_ABCDEFGHIJKLMNOP", Parts->BaseNameUpperA.Buffer);

  auto Wide = NewTestPath(classFactory_);
  if (!Wide) {
    FAIL() << "CreateInstance returned no path";
  }
  std::wstring Base = L"\u0141-name";
  auto Replacement = AsString(Base);
  ASSERT_EQ(S_OK, Wide->Vtbl->Create(Wide.get(), Source.get(), nullptr, nullptr,
                                     &Replacement, nullptr, nullptr, &Empty,
                                     &Parts, nullptr));
  if (!Parts || !Parts->BaseName.Buffer) {
    FAIL() << "Missing wide base name";
  }
  EXPECT_EQ(L"\u0141_name", std::wstring(Parts->BaseName.Buffer,
                                      Parts->BaseName.Length / sizeof(WCHAR)));
  EXPECT_EQ(nullptr, Parts->BaseNameA.Buffer);
}

#ifdef PH_WINDOWS
TEST_F(PerfectHashArgvTests, PathCreateChecksLengthAfterAddingDevicePrefix) {
  auto Source = NewTestPath(classFactory_);
  auto Dest = NewTestPath(classFactory_);
  if (!Source || !Dest) {
    FAIL() << "CreateInstance returned no path";
  }
  std::wstring Name = L"C:\\tmp\\A.keys";
  auto Input = AsString(Name);
  ASSERT_EQ(S_OK, Source->Vtbl->Copy(Source.get(), &Input, nullptr, nullptr));
  std::wstring Dir = L"C:\\";
  Dir.resize(32764, L'x');
  auto Directory = AsString(Dir);
  EXPECT_EQ(PH_E_STRING_BUFFER_OVERFLOW, Dest->Vtbl->Create(
      Dest.get(), Source.get(), &Directory, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr));
}

TEST_F(PerfectHashArgvTests, PathRejectsCurrentDriveRootedTableNames) {
  for (std::wstring Name : {L"\\Demo.pht1", L"\\tables\\Demo.pht1"}) {
    auto Source = NewTestPath(classFactory_);
    if (!Source) {
      FAIL() << "CreateInstance returned no path";
    }
    auto Input = AsString(Name);
    EXPECT_EQ(PH_E_PATH_PARTS_EXTRACTION_FAILED,
              Source->Vtbl->Copy(Source.get(), &Input, nullptr, nullptr));
  }
}

TEST_F(PerfectHashArgvTests, CreatesExtendedDrivePathParents) {
  ASSERT_NO_FATAL_FAILURE(CreateRetryDirectory());
  const auto Target = retryDirectory_ / "new" / "child" / "out";
  auto Name = L"\\\\?\\" + Target.wstring();
  auto Directory = AsString(Name);
  ASSERT_EQ(S_OK, context_->Vtbl->SetBaseOutputDirectory(context_, &Directory));
  EXPECT_TRUE(std::filesystem::is_directory(Target));
}
#else
TEST_F(PerfectHashArgvTests, PathCopyAndCreateKeepRootAndRelativeNames) {
  for (std::wstring Name : {L"/k.keys", L"/tmp", L"k.keys", L"k", L"ab",
                            L".", L".."}) {
    auto Source = NewTestPath(classFactory_);
    auto Dest = NewTestPath(classFactory_);
    if (!Source || !Dest) {
      FAIL() << "CreateInstance returned no path";
    }
    auto Input = AsString(Name);
    Input.MaximumLength = Input.Length;
    PCPERFECT_HASH_PATH_PARTS Parts = nullptr;
    ASSERT_EQ(S_OK, Source->Vtbl->Copy(Source.get(), &Input, &Parts, nullptr));
    if (!Parts) {
      FAIL() << "Missing path parts";
    }
    EXPECT_EQ(Name.front() == L'/' ? sizeof(WCHAR) : 0, Parts->Directory.Length);
    ASSERT_EQ(S_OK, Dest->Vtbl->Create(Dest.get(), Source.get(), nullptr, nullptr,
                                       nullptr, nullptr, nullptr, nullptr,
                                       &Parts, nullptr));
    if (!Parts || !Parts->FullPath.Buffer) {
      FAIL() << "Missing full path";
    }
    EXPECT_EQ(Name, Parts->FullPath.Buffer);
  }
}

TEST_F(PerfectHashArgvTests, PathRejectsEmptyResultAfterRemovingExtension) {
  auto Source = NewTestPath(classFactory_);
  auto Dest = NewTestPath(classFactory_);
  if (!Source || !Dest) {
    FAIL() << "CreateInstance returned no path";
  }
  std::wstring Name = L".keys";
  auto Input = AsString(Name);
  ASSERT_EQ(S_OK, Source->Vtbl->Copy(Source.get(), &Input, nullptr, nullptr));
  UNICODE_STRING Empty = {};
  EXPECT_EQ(E_INVALIDARG, Dest->Vtbl->Create(
      Dest.get(), Source.get(), nullptr, nullptr, nullptr, nullptr,
      &Empty, nullptr, nullptr, nullptr));
}

TEST_F(PerfectHashArgvTests, GeneratedFilesIgnoreColonInOutputDirectory) {
  ASSERT_NO_FATAL_FAILURE(CreateRetryDirectory());
  const auto File = retryDirectory_ / "Example.keys";
  const auto Output = retryDirectory_ / "run:1.2";
  {
    const ULONG Keys[] = {1, 3, 5, 7};
    std::ofstream Stream(File, std::ios::binary);
    Stream.write(reinterpret_cast<const char *>(Keys), sizeof(Keys));
    ASSERT_TRUE(Stream.good());
  }
  ASSERT_EQ(S_OK, RunTableCreate({
      "PerfectHashCreate", File.string(), Output.string(), "Chm01",
      "MultiplyShiftR", "And", "1", "--Quiet"}));
  EXPECT_TRUE(HasCsvReport(Output));
  const std::string Table = "Example_Chm01_MultiplyShiftR_And";
  EXPECT_TRUE(std::filesystem::is_regular_file(
      Output / Table / "CMakeLists.txt"));
  EXPECT_TRUE(std::filesystem::is_regular_file(
      Output / Table / (Table + ".pht1:Info")));
}
#endif

TEST_F(PerfectHashArgvTests, RetryTextOutputDirectory) {
  std::random_device Entropy;
  const auto Root = std::filesystem::temp_directory_path() /
      ("ph-retry-" + std::to_string(Entropy()) + "-" + std::to_string(Entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(Root));
  retryDirectory_ = Root;
  const auto RetryFile = Root / "Retry.txt";
  std::ofstream(RetryFile) << "1\n3\n5\n7\n";
  ASSERT_NO_FATAL_FAILURE(OpenRetryTable(RetryFile));
  ASSERT_EQ(S_OK, context_->Vtbl->SetMaximumConcurrency(context_, 1));
  auto Vtbl = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  PERFECT_HASH_TABLE_CREATE_FLAGS Flags = {};
  Flags.Quiet = TRUE;
  Flags.HashAllKeysFirst = TRUE;
  EXPECT_EQ(PH_E_CONTEXT_BASE_OUTPUT_DIRECTORY_NOT_SET,
            Vtbl->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                         PerfectHashHashMultiplyShiftRFunctionId,
                         PerfectHashAndMaskFunctionId, retryKeys_, &Flags, nullptr));

  const auto File = Root / "Existing.txt";
  std::ofstream(File) << "keep";
  ASSERT_TRUE(std::filesystem::is_regular_file(File));
  auto FileName = File.wstring();
  auto Invalid = AsString(FileName);
  EXPECT_EQ(PH_E_SYSTEM_CALL_FAILED,
            context_->Vtbl->SetBaseOutputDirectory(context_, &Invalid));
  EXPECT_TRUE(std::filesystem::is_regular_file(File));
  auto Name = Root.wstring();
  auto Output = AsString(Name);
  ASSERT_EQ(S_OK, context_->Vtbl->SetBaseOutputDirectory(context_, &Output));

  // Neither rejected operation may release the configured output path.
  PPERFECT_HASH_DIRECTORY Directory = nullptr;
  PPERFECT_HASH_PATH Path = nullptr;
  PPERFECT_HASH_PATH Original = nullptr;
  ASSERT_EQ(S_OK, context_->Vtbl->GetBaseOutputDirectory(context_, &Directory));
  if (!Directory) {
    FAIL() << "Missing base output directory";
  }
  ASSERT_EQ(S_OK, Directory->Vtbl->GetPath(Directory, &Original));
  if (!Original) {
    FAIL() << "Missing original directory path";
  }
  EXPECT_EQ(PH_E_DIRECTORY_ALREADY_SET,
            Directory->Vtbl->Create(Directory, Original, nullptr));
  EXPECT_EQ(PH_E_DIRECTORY_ALREADY_SET,
            Directory->Vtbl->Open(Directory, Original, nullptr));
  EXPECT_EQ(S_OK, Directory->Vtbl->GetPath(Directory, &Path));
  EXPECT_EQ(Original, Path);
  if (Path) {
    Path->Vtbl->Release(Path);
  }
  PCPERFECT_HASH_PATH_PARTS Parts = nullptr;
  EXPECT_EQ(PH_E_PATH_ALREADY_SET,
            Original->Vtbl->Copy(Original, &Invalid, nullptr, nullptr));
  EXPECT_EQ(S_OK, Original->Vtbl->GetParts(Original, &Parts));
  PPERFECT_HASH_DIRECTORY Reopened = nullptr;
  ASSERT_EQ(S_OK, classFactory_->Vtbl->CreateInstance(
      classFactory_, nullptr, PH_TEST_IID(IID_PERFECT_HASH_DIRECTORY),
      reinterpret_cast<void **>(&Reopened)));
  if (!Reopened) {
    FAIL() << "CreateInstance returned no directory";
  }
  PPERFECT_HASH_PATH FilePath = nullptr;
  ASSERT_EQ(S_OK, classFactory_->Vtbl->CreateInstance(
      classFactory_, nullptr, PH_TEST_IID(IID_PERFECT_HASH_PATH),
      reinterpret_cast<void **>(&FilePath)));
  if (!FilePath) {
    FAIL() << "CreateInstance returned no path";
  }
  ASSERT_EQ(S_OK, FilePath->Vtbl->Copy(FilePath, &Invalid, nullptr, nullptr));
  EXPECT_EQ(PH_E_SYSTEM_CALL_FAILED,
            Reopened->Vtbl->Open(Reopened, FilePath, nullptr));
  FilePath->Vtbl->Release(FilePath);
  EXPECT_EQ(S_OK, Reopened->Vtbl->Open(Reopened, Original, nullptr));
  Reopened->Vtbl->Release(Reopened);
  Original->Vtbl->Release(Original);
  Directory->Vtbl->Release(Directory);
}

TEST_F(PerfectHashArgvTests, WideCsvFieldsUseUtf8) {
  std::random_device Entropy;
  const auto Root = std::filesystem::temp_directory_path() /
      ("ph-csv-" + std::to_string(Entropy()) + "-" + std::to_string(Entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(Root));
  retryDirectory_ = Root;
  auto Directory = Root;
  auto DirectoryName = Root.wstring();
#ifndef PH_WINDOWS
  // An unpaired high surrogate must never resolve to the file named
  // by the replacement character, even for a destructive operation.
  const auto Replacement = Root / "\xef\xbf\xbd";
  std::ofstream(Replacement) << "keep";
  ASSERT_TRUE(std::filesystem::is_regular_file(Replacement));
  auto Invalid = DirectoryName + L"/" + static_cast<WCHAR>(0xd800);
  EXPECT_FALSE(DeleteFileW(Invalid.c_str()));
  EXPECT_EQ(GetLastError(), static_cast<DWORD>(EILSEQ));
  EXPECT_TRUE(std::filesystem::is_regular_file(Replacement));

  // Test the first conversion, before mkdir, and retry on the same context.
  auto SetOutput = [&](std::wstring Name) {
    UNICODE_STRING Path = {};
    Path.Buffer = Name.data();
    Path.Length = static_cast<USHORT>(Name.size() * sizeof(WCHAR));
    Path.MaximumLength = Path.Length + sizeof(WCHAR);
    return context_->Vtbl->SetBaseOutputDirectory(context_, &Path);
  };
  EXPECT_EQ(PH_E_INVALID_PATH, SetOutput(Invalid));
  EXPECT_EQ(PH_E_SYSTEM_CALL_FAILED,
            SetOutput(DirectoryName + L"/\ufffd/child"));
  EXPECT_EQ(S_OK, SetOutput(DirectoryName));
  EXPECT_TRUE(std::filesystem::is_regular_file(Replacement));

  // Truncating U+0141 to one byte selects the duplicate-key decoy.
  Directory /= "\xc5\x81";
  DirectoryName += L"/\u0141";
  ASSERT_TRUE(std::filesystem::create_directory(Directory));
  ASSERT_TRUE(std::filesystem::create_directory(Root / "A"));
  {
    std::ofstream Decoy(Root / "A" / "A.txt");
    Decoy << "1\n1\n";
    ASSERT_TRUE(Decoy.good());
  }
#endif
  const auto File = Directory / "A.txt";
  auto FileName = DirectoryName;
  FileName += std::filesystem::path::preferred_separator;
  FileName += L"A.txt";
  {
    std::ofstream Stream(File);
    Stream << "1\n3\n5\n7\n";
    ASSERT_TRUE(Stream.good());
  }

  // These are Unicode scalars, independent of the host's narrow locale.
  const std::wstring Value = L"\u00e9\u0100\U0001f680";
  const auto Remark = L"--Remark=" + Value;
  const auto Comment =
      "// [probe --Remark=" + std::string(Value.size(), '?') + "]";
  const std::string Utf8 = "\xc3\xa9\xc4\x80\xf0\x9f\x9a\x80";
  const auto Suffix = "," + Utf8 + ",\"probe --Remark=" + Utf8 + "\"";
  for (bool Bulk : {false, true}) {
    SCOPED_TRACE(Bulk ? "BulkCreateArgvW" : "TableCreateArgvW");
    const auto Output = Root / (Bulk ? "bulk" : "single");
    std::vector<std::wstring> Args = {
        Bulk ? L"PerfectHashBulkCreate" : L"PerfectHashCreate",
        Bulk ? DirectoryName : FileName, Output.wstring(), L"Chm01",
        L"MultiplyShiftRX", L"And", L"1", L"--Quiet", Remark};
    const auto RemarkIndex = Args.size() - 1;
    if (Bulk) {
      Args.emplace_back(L"--TextKeys");
    }
    std::vector<PWSTR> Argv;
    for (auto &Arg : Args) {
      Argv.push_back(Arg.data());
    }
    auto Run = [&](std::wstring Command) {
      PPERFECT_HASH_CONTEXT Context = nullptr;
      HRESULT Result = classFactory_->Vtbl->CreateInstance(
          classFactory_, nullptr, PH_TEST_IID(IID_PERFECT_HASH_CONTEXT),
          reinterpret_cast<void **>(&Context));
      if (Result == S_OK) {
        Result = TestCreateArgvW(Context, Bulk, static_cast<ULONG>(Argv.size()),
                                 Argv.data(), Command.data());
        Context->Vtbl->Release(Context);
      }
      return Result;
    };

    // The saved command can differ from the arguments supplied by the caller.
    for (WCHAR Control : {L'\r', L'\n'}) {
      std::wstring Bad = std::wstring(L"--Remark=one") + Control + L"two";
      Argv[RemarkIndex] = Bad.data();
      EXPECT_EQ(E_INVALIDARG, Run(L"probe"));
      EXPECT_FALSE(std::filesystem::exists(Output));
    }
    Argv[RemarkIndex] = Args[RemarkIndex].data();
    ASSERT_EQ(S_OK, Run(L"probe " + Remark));

    const std::string Table = "A_Chm01_MultiplyShiftRX_And";
    for (const char *Extension : {".h", ".cpp"}) {
      std::ifstream Stream(Output / Table / (Table + Extension));
      std::string Line;
      while (std::getline(Stream, Line)) {
        if (Line == Comment) {
          break;
        }
      }
      EXPECT_EQ(Line, Comment) << Extension;
    }

    ASSERT_TRUE(HasCsvReport(Output));
    for (const auto &Entry : std::filesystem::directory_iterator(Output)) {
      if (Entry.path().extension() == ".csv") {
        std::ifstream Stream(Entry.path(), std::ios::binary);
        std::string Header, Row;
        ASSERT_TRUE(std::getline(Stream, Header) && std::getline(Stream, Row));
        EXPECT_NE(Row.find(File.u8string()), std::string::npos);
        ASSERT_GE(Row.size(), Suffix.size());
        EXPECT_EQ(Row.substr(Row.size() - Suffix.size()), Suffix);
      }
    }
  }
}

TEST_F(PerfectHashArgvTests, WideProjectedAndWithoutParameters) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  auto table = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  PERFECT_HASH_TABLE_CREATE_FLAGS flags = {};
  flags.NoFileIo = TRUE;
  flags.Quiet = TRUE;
  ASSERT_EQ(S_OK,
            table->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                          PerfectHashHashMultiplyShiftRXFunctionId,
                          PerfectHashAndMaskFunctionId, retryKeys_, &flags,
                          nullptr));
  for (ULONG key : {1u, 2u}) {
    ULONG index = 0;
    ASSERT_EQ(S_OK, table->Index(retryTable_, key, &index));
    EXPECT_EQ(index, key - 1);
  }
#ifdef PH_WINDOWS
  // Direct Create owns its dummy event. A subsequent monitored solve
  // on this context must install a real low-memory notification.
  ASSERT_EQ(nullptr, TestLowMemoryEvent(context_));
  ASSERT_EQ(S_OK, RunTableCreate({
      "PerfectHashCreate", (retryDirectory_ / "Projected.8.keys").string(),
      (retryDirectory_ / "out").string(), "Chm01", "MultiplyShiftRX", "And",
      "1", "--NoFileIo", "--Quiet", "--DisableCsvOutputFile",
      "--KeySizeInBytes=8", "--MonitorLowMemory"}));
  HANDLE event = TestLowMemoryEvent(context_);
  ASSERT_NE(nullptr, event);
  BOOL low = FALSE;
  EXPECT_TRUE(QueryMemoryResourceNotification(event, &low));
#endif
}

TEST_F(PerfectHashArgvTests, WideProjectedRandomSeedDefault) {
  CheckSeedThreshold("--Seeds=0", ~0u);
}

TEST_F(PerfectHashArgvTests, WideProjectedUnusedSeedDefault) {
  CheckSeedThreshold("--Seeds=0,0,256,1,1", ~0u);
}

TEST_F(PerfectHashArgvTests, WideProjectedWeightedSeedDefault) {
  CheckSeedThreshold("--Seeds=0", 4096u, 1);
}

TEST_F(PerfectHashArgvTests, WideProjectedUnusedWeightDefault) {
  CheckSeedThreshold("--Seeds=0", ~0u, 2);
}

TEST_F(PerfectHashArgvTests, WideProjectedPinnedSeedDefault) {
  CheckSeedThreshold("--Seeds=1073741826,1342177287", 4096u);
}

// FastRange replaces the shared reduction shift. Mulshrolate2RX still
// consumes the next byte as a rotation count.
TEST_F(PerfectHashArgvTests, FastRangeUnusedShift) {
  CheckFastRangeThreshold("MultiplyShiftRX", "--Seeds=0,0,31", ~0u);
}

TEST_F(PerfectHashArgvTests, FastRangeUnusedShiftWeight) {
  CheckFastRangeThreshold("MultiplyShiftRX", SeedByteWeights(1), ~0u);
}

TEST_F(PerfectHashArgvTests, FastRangeUnusedShiftWithRotations) {
  CheckFastRangeThreshold("Mulshrolate2RX", "--Seeds=0,0,31", ~0u);
}

TEST_F(PerfectHashArgvTests, FastRangeUnusedShiftWeightWithRotations) {
  CheckFastRangeThreshold("Mulshrolate2RX", SeedByteWeights(1), ~0u);
}

TEST_F(PerfectHashArgvTests, RejectRetiredFlags) {
  PERFECT_HASH_TABLE_CREATE_FLAGS Flags = {};
  Flags.Reserved = 1;
  EXPECT_EQ(PH_E_INVALID_TABLE_CREATE_FLAGS, IsValidTableCreateFlags(&Flags));
  Flags.Reserved = 2;
  EXPECT_EQ(PH_E_INVALID_TABLE_CREATE_FLAGS, IsValidTableCreateFlags(&Flags));
}

TEST_F(PerfectHashArgvTests, StableParameterIds) {
  EXPECT_EQ(TableCreateParameterFixedAttemptsId, 6);
  EXPECT_EQ(TableCreateParameterMinNumberOfKeysForFindBestGraphId, 11);
  EXPECT_EQ(TableCreateParameterKeysSubsetId, 12);
  EXPECT_EQ(TableCreateParameterMainWorkThreadpoolPriorityId, 13);
  EXPECT_EQ(TableCreateParameterFunctionHookCallbackDllPathId, 28);
  EXPECT_EQ(TableCreateParameterBestGraphShortlistCountId, 53);
  EXPECT_EQ(TableCreateParameterTableElementsId, 55);
  EXPECT_EQ(TableCreateParameterInvalidId, 56);
  for (int Id : {1, 2, 3, 27}) {
    EXPECT_FALSE(IsValidPerfectHashTableCreateParameterId(
        static_cast<PERFECT_HASH_TABLE_CREATE_PARAMETER_ID>(Id)));
  }
  EXPECT_TRUE(IsValidPerfectHashTableCreateParameterId(
      TableCreateParameterMaxSolveAttemptsId));
  EXPECT_TRUE(IsValidPerfectHashTableCreateParameterId(
      TableCreateParameterTableElementsId));
}

TEST_F(PerfectHashArgvTests, FastRangeWeightedRotation) {
  CheckFastRangeThreshold("Mulshrolate2RX", SeedByteWeights(2), 4096u);
}

TEST_F(PerfectHashArgvTests, RejectedValueSizeRetryUsesDefault) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  auto Vtbl = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  PERFECT_HASH_TABLE_CREATE_FLAGS Flags = {};
  PERFECT_HASH_TABLE_CREATE_PARAMETER Width = {};
  PERFECT_HASH_TABLE_CREATE_PARAMETERS Parameters = {};
  auto Create = [&](PPERFECT_HASH_TABLE_CREATE_PARAMETERS Params) {
    return Vtbl->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                        PerfectHashHashMultiplyShiftRXFunctionId,
                        PerfectHashAndMaskFunctionId, retryKeys_, &Flags, Params);
  };

  Flags.NoFileIo = TRUE;
  Flags.Quiet = TRUE;
  Width.Id = TableCreateParameterValueSizeInBytesId;
  Parameters.SizeOfStruct = sizeof(Parameters);
  Parameters.NumberOfElements = 1;
  Parameters.Params = &Width;
  for (ULONG Size : {3u, 5u, 7u, 16u}) {
    Width.AsULong = Size;
    ASSERT_EQ(PH_E_INVALID_VALUE_SIZE_IN_BYTES_PARAMETER, Create(&Parameters));
  }
  ASSERT_EQ(S_OK, Create(nullptr));
  EXPECT_TRUE(TestTableUsesDefaultValues(retryTable_));
}

TEST_F(PerfectHashArgvTests, WideProjectedFixedSizeRetry) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  auto table = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  PERFECT_HASH_TABLE_CREATE_FLAGS flags = {};
  flags.NoFileIo = TRUE;
  flags.Quiet = TRUE;
  PERFECT_HASH_TABLE_CREATE_PARAMETER size = {};
  size.Id = TableCreateParameterTableElementsId;
  size.AsULongLong = 1ULL << 32;
  PERFECT_HASH_TABLE_CREATE_PARAMETERS parameters = {};
  parameters.SizeOfStruct = sizeof(parameters);
  parameters.NumberOfElements = 1;
  parameters.Params = &size;
  auto create = [&](PPERFECT_HASH_TABLE_CREATE_PARAMETERS params) {
    return table->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                         PerfectHashHashMultiplyShiftRXFunctionId,
                         PerfectHashAndMaskFunctionId, retryKeys_, &flags,
                         params);
  };
  ASSERT_EQ(E_INVALIDARG, create(&parameters));
  EXPECT_EQ(S_OK, create(nullptr));
}

TEST_F(PerfectHashArgvTests, WideProjectedRngRetry) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  auto table = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  PERFECT_HASH_TABLE_CREATE_FLAGS flags = {};
  flags.NoFileIo = TRUE;
  flags.Quiet = TRUE;
  flags.RngUseRandomStartSeed = TRUE;
  PERFECT_HASH_TABLE_CREATE_PARAMETER seed = {};
  seed.Id = TableCreateParameterRngSeedId;
  seed.AsULongLong = 42;
  PERFECT_HASH_TABLE_CREATE_PARAMETERS parameters = {};
  parameters.SizeOfStruct = sizeof(parameters);
  parameters.NumberOfElements = 1;
  parameters.Params = &seed;
  auto create = [&]() {
    return table->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                         PerfectHashHashMultiplyShiftRXFunctionId,
                         PerfectHashAndMaskFunctionId, retryKeys_, &flags,
                         &parameters);
  };
  for (int attempt = 0; attempt < 2; ++attempt) {
    ASSERT_EQ(PH_E_RNG_USE_RANDOM_START_SEED_CONFLICTS_WITH_RNG_SEED, create());
  }
  flags.RngUseRandomStartSeed = FALSE;
  EXPECT_EQ(S_OK, create());
}

#ifdef PH_USE_CUDA
TEST_F(PerfectHashArgvTests, WideProjectedChm02WithoutParameters) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  auto table = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  PERFECT_HASH_TABLE_CREATE_FLAGS flags = {};
  flags.NoFileIo = TRUE;
  flags.Quiet = TRUE;
  PERFECT_HASH_TABLE_CREATE_PARAMETERS empty = {};
  empty.SizeOfStruct = sizeof(empty);
  PPERFECT_HASH_TABLE_CREATE_PARAMETERS cases[] = {nullptr, &empty};
  for (auto params : cases) {
    EXPECT_EQ(PH_E_CU_CONCURRENCY_MANDATORY_FOR_SELECTED_ALGORITHM,
              table->Create(retryTable_, context_, PerfectHashChm02AlgorithmId,
                            PerfectHashHashMultiplyShiftRXFunctionId,
                            PerfectHashAndMaskFunctionId, retryKeys_, &flags,
                            params));
  }
}
#endif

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
  if (!retryTable_) {
    FAIL() << "CreateInstance returned no retry table";
  }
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
}

TEST_F(PerfectHashArgvTests, FileBackedKeysSubset) {
  ASSERT_NO_FATAL_FAILURE(CreateRetryDirectory());
  const auto Binary = retryDirectory_ / "hot keys.KeYs";
  const auto Text = retryDirectory_ / "hot keys.txt";
  std::vector<ULONG> Values(2048);
  {
    std::ofstream Stream(Binary, std::ios::binary);
    for (ULONG Index = 0; Index < Values.size(); ++Index) {
      const ULONG Key = (Index + 1) * 0x100001u;
      Values[Index] = Key;
      for (ULONG Shift = 0; Shift < 32; Shift += 8) {
        Stream.put(static_cast<char>((Key >> Shift) & 255u));
      }
    }
    Stream.close();
    ASSERT_TRUE(Stream.good());
  }
  {
    std::ofstream Stream(Text, std::ios::binary);
    Stream << "# decimal and hex\r\n0, 010\t0x10\n0Xff # last line\r\n"
              "4294967295 # no final newline";
    Stream.close();
    ASSERT_TRUE(Stream.good());
  }

  // Both spellings yield one ordinary, allocator-owned KeysSubset.
  auto Check = [&](const std::wstring &Option,
                   const std::vector<ULONG> &Expected) {
    SCOPED_TRACE(Option);
    std::wstring Args[] = {L"PerfectHashCreate", L"keys", L"out", L"Chm01",
                           L"MultiplyShiftR", L"And", L"1", Option};
    std::vector<PWSTR> Argv;
    for (auto &Arg : Args) {
      Argv.push_back(Arg.data());
    }
    UNICODE_STRING Keys = {}, Output = {};
    PERFECT_HASH_ALGORITHM_ID Algorithm = {};
    PERFECT_HASH_HASH_FUNCTION_ID Hash = {};
    PERFECT_HASH_MASK_FUNCTION_ID Mask = {};
    ULONG Concurrency = 0;
    PERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS ContextFlags = {};
    PERFECT_HASH_KEYS_LOAD_FLAGS KeysFlags = {};
    PERFECT_HASH_TABLE_CREATE_FLAGS CreateFlags = {};
    PERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags = {};
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Params = {};
    Params.SizeOfStruct = sizeof(Params);
    ASSERT_EQ(S_OK, classFactory_->Vtbl->CreateInstance(
        classFactory_, nullptr, PH_TEST_IID(IID_PERFECT_HASH_ALLOCATOR),
        reinterpret_cast<void **>(&Params.Allocator)));
    const auto Result = TestExtractTableCreateArgsFromArgvW(
        context_, static_cast<ULONG>(Argv.size()), Argv.data(), Argv[0],
        &Keys, &Output, &Algorithm, &Hash, &Mask, &Concurrency, &ContextFlags,
        &KeysFlags, &CreateFlags, &CompileFlags, &Params);
    EXPECT_TRUE(SUCCEEDED(Result));
    if (SUCCEEDED(Result)) {
      EXPECT_EQ(1u, Params.NumberOfElements);
      if (Params.NumberOfElements == 1) {
        const auto &Param = Params.Params[0];
        EXPECT_EQ(TableCreateParameterKeysSubsetId, Param.Id);
        const auto &Subset = Param.AsKeysSubset;
        EXPECT_EQ(sizeof(ULONG), Subset.ValueSizeInBytes);
        EXPECT_EQ(Expected.size(), Subset.NumberOfValues);
        EXPECT_NE(nullptr, Subset.Values);
        if (Subset.Values && Subset.NumberOfValues == Expected.size()) {
          const auto End = Subset.Values + Expected.size();
          EXPECT_EQ(Expected, std::vector<ULONG>(Subset.Values, End));
        }
        Params.Allocator->Vtbl->Free(Params.Allocator, Subset.Values);
      }
      Params.Allocator->Vtbl->Free(Params.Allocator, Params.Params);
    }
    Params.Allocator->Vtbl->Release(Params.Allocator);
  };
  for (const auto Prefix : {L"--KeysSubset=@", L"--KeysSubsetFile="}) {
    Check(Prefix + Binary.wstring(), Values);
    Check(Prefix + Text.wstring(), {0, 10, 16, 255, 0xffffffffu});
  }

  const auto Input = retryDirectory_ / "Input.keys";
  ASSERT_TRUE(std::filesystem::copy_file(Binary, Input));
  EXPECT_EQ(S_OK, RunTableCreate({
      "PerfectHashCreate", Input.string(), (retryDirectory_ / "out").string(),
      "Chm01", "MultiplyShiftR", "And", "1", "--NoFileIo", "--Silent",
      "--DisableCsvOutputFile", "--TuneBestGraph", "--BestCoverageAttempts=1",
      "--BestCoverageType=LowestNumberOfEndpointUsedCacheLines",
      "--KeysSubsetFile=" + Text.string()}));
}

TEST_F(PerfectHashArgvTests, KeysSubsetRejectsInvalidFilesAndDuplicates) {
  ASSERT_NO_FATAL_FAILURE(CreateRetryDirectory());
  const auto Binary = retryDirectory_ / "subset.keys";
  const auto Text = retryDirectory_ / "subset.csv";
  const auto Input = retryDirectory_ / "Input.keys";
  const auto Output = retryDirectory_ / "out";
  const auto At = "--KeysSubset=@" + Binary.string();
  const auto File = "--KeysSubsetFile=" + Text.string();
  auto Run = [&](const std::string &First, const std::string &Second = "") {
    std::vector<std::string> Args = {
        "PerfectHashCreate", Input.string(), Output.string(), "Chm01",
        "MultiplyShiftR", "And", "1", "--NoFileIo", "--Silent",
        "--DisableCsvOutputFile", "--FindBestGraph",
        "--BestCoverageType=LowestNumberOfCacheLinesUsedByKeysSubset",
        "--BestCoverageAttempts=1", First};
    if (!Second.empty()) {
      Args.push_back(Second);
    }
    return RunTableCreate(Args);
  };
  {
    std::ofstream Stream(Input, std::ios::binary);
    for (ULONG Key = 1; Key <= 4096; ++Key) {
      Stream.write(reinterpret_cast<const char *>(&Key), sizeof(Key));
    }
    Stream.close();
    ASSERT_TRUE(Stream.good());
  }
  EXPECT_EQ(PH_E_COMMANDLINE_ARG_MISSING_VALUE, Run("--KeysSubsetFile"));
  EXPECT_EQ(PH_E_INVALID_KEYS_SUBSET, Run("--KeysSubsetFile="));
  EXPECT_EQ(PH_E_INVALID_KEYS_SUBSET, Run("--KeysSubset=@"));
  EXPECT_EQ(PH_E_SYSTEM_CALL_FAILED, Run(At));
  EXPECT_EQ(PH_E_SYSTEM_CALL_FAILED, Run(File));
  EXPECT_EQ(PH_E_KEYS_SUBSET_NOT_SORTED, Run("--KeysSubset=2,1"));
  EXPECT_EQ(PH_E_DUPLICATE_VALUE_DETECTED_IN_KEYS_SUBSET,
            Run("--KeysSubset=1,1"));
  EXPECT_EQ(PH_E_DUPLICATE_TABLE_CREATE_PARAMETER_DETECTED,
            Run("--KeysSubset=1,2", File));
  for (const std::string &Bad : std::vector<std::string>{
           "", " # no values", "2 1", "10,0xa", "-1", "+1", "0x", "2.0",
           "0x1z", "1,,2", "4294967296", "0X100000000",
           std::string("1\0 2", 4)}) {
    SCOPED_TRACE(Bad);
    ASSERT_TRUE(std::ofstream(Text, std::ios::binary) << Bad);
    EXPECT_EQ(PH_E_INVALID_KEYS_SUBSET, Run(File));
  }
  for (const std::vector<ULONG> &Bad : std::vector<std::vector<ULONG>>{
           {}, {5, 4}, {1, 2, 2}}) {
    {
      std::ofstream Stream(Binary, std::ios::binary);
      for (ULONG Value : Bad) {
        Stream.write(reinterpret_cast<const char *>(&Value), sizeof(Value));
      }
      ASSERT_TRUE(Stream.good());
    }
    EXPECT_EQ(PH_E_INVALID_KEYS_SUBSET, Run(At));
  }
  ASSERT_TRUE(std::ofstream(Binary, std::ios::binary) << "1,2");
  EXPECT_EQ(PH_E_INVALID_KEYS_SUBSET, Run(At));
  ASSERT_TRUE(std::ofstream(Text) << "0, 0x10 # a valid subset\n");
  {
    std::ofstream Stream(Binary, std::ios::binary);
    for (ULONG Key = 2; Key <= 4096; Key += 2) {
      Stream.write(reinterpret_cast<const char *>(&Key), sizeof(Key));
    }
    ASSERT_TRUE(Stream.good());
  }
  const std::string Inline = "--KeysSubset=1,2";
  for (const auto &First : {Inline, At, File}) {
    for (const auto &Second : {Inline, At, File}) {
      EXPECT_EQ(PH_E_DUPLICATE_TABLE_CREATE_PARAMETER_DETECTED,
                Run(First, Second)) << First << " then " << Second;
    }
  }
  EXPECT_FALSE(std::filesystem::exists(Output));
  EXPECT_EQ(S_OK, Run(At));
}

TEST_F(PerfectHashArgvTests, RngParametersPreserveUnsignedValues) {
  std::vector<std::wstring> args = {
      L"PerfectHashCreate", L"keys", L"out", L"Chm02", L"MultiplyShiftR",
      L"And", L"1", L"--RngSeed=12345", L"--CuRngSeed=0x3039",
      L"--RngSubsequence=0xfffffffffffffffc",
      L"--CuRngSubsequence=18446744073709551612",
      L"--RngOffset=0xFFFFFFFFFFFFFFFF",
      L"--CuRngOffset=18446744073709551615", L"--CuAttemptShard=3,8",
      L"--MaxSolveAttempts=4294967295"};
  std::vector<PWSTR> argv;
  for (auto &arg : args) {
    argv.push_back(arg.data());
  }
  UNICODE_STRING keys = {}, out = {};
  PERFECT_HASH_ALGORITHM_ID algorithm = {};
  PERFECT_HASH_HASH_FUNCTION_ID hash = {};
  PERFECT_HASH_MASK_FUNCTION_ID mask = {};
  ULONG concurrency = 0;
  PERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS contextFlags = {};
  PERFECT_HASH_KEYS_LOAD_FLAGS keysFlags = {};
  PERFECT_HASH_TABLE_CREATE_FLAGS createFlags = {};
  PERFECT_HASH_TABLE_COMPILE_FLAGS compileFlags = {};
  PERFECT_HASH_TABLE_CREATE_PARAMETERS params = {};
  params.SizeOfStruct = sizeof(params);
  ASSERT_EQ(S_OK, classFactory_->Vtbl->CreateInstance(
      classFactory_, nullptr, PH_TEST_IID(IID_PERFECT_HASH_ALLOCATOR),
      reinterpret_cast<void **>(&params.Allocator)));
  const auto Allocator = params.Allocator;
  if (!Allocator) {
    FAIL() << "CreateInstance returned no allocator";
  }
  auto result = TestExtractTableCreateArgsFromArgvW(
      context_, static_cast<ULONG>(argv.size()), argv.data(), argv[0],
      &keys, &out, &algorithm, &hash, &mask, &concurrency, &contextFlags,
      &keysFlags, &createFlags, &compileFlags, &params);
  EXPECT_TRUE(SUCCEEDED(result));
  if (SUCCEEDED(result)) {
    EXPECT_EQ(8u, params.NumberOfElements);
    if (params.NumberOfElements == 8) {
      EXPECT_EQ(12345u, params.Params[0].AsULongLong);
      EXPECT_EQ(12345u, params.Params[1].AsULongLong);
      EXPECT_EQ(~0ULL - 3, params.Params[2].AsULongLong);
      EXPECT_EQ(~0ULL - 3, params.Params[3].AsULongLong);
      EXPECT_EQ(~0ULL, params.Params[4].AsULongLong);
      EXPECT_EQ(~0ULL, params.Params[5].AsULongLong);
      EXPECT_EQ(TableCreateParameterCuAttemptShardId, params.Params[6].Id);
      EXPECT_EQ(3u, params.Params[6].AsCuAttemptShard[0]);
      EXPECT_EQ(8u, params.Params[6].AsCuAttemptShard[1]);
      EXPECT_EQ(TableCreateParameterMaxSolveAttemptsId,
                params.Params[7].Id);
      EXPECT_EQ(0xFFFFFFFFu, params.Params[7].AsULong);
    }
    Allocator->Vtbl->Free(Allocator, params.Params);
  }
  Allocator->Vtbl->Release(Allocator);
}
#undef PH_TEST_IID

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
#ifdef _MSC_VER
#pragma warning(suppress: 6387)
#endif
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

TEST_F(PerfectHashArgvTests, TableCreateRejectsModulusBeforeBindingOutput) {
  CheckContextMask(false);
}

TEST_F(PerfectHashArgvTests, BulkCreateRejectsModulusBeforeBindingOutput) {
  CheckContextMask(true);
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

TEST_F(PerfectHashArgvTests, MaskNameLookupDoesNotReturnRetiredId) {
  auto Extract = [&](const WCHAR *Name, PERFECT_HASH_MASK_FUNCTION_ID &Mask) {
    std::wstring Args[] = {L"PerfectHashCreate", L"keys", L"out", L"Chm01",
                           L"MultiplyShiftR", Name, L"1"};
    std::vector<PWSTR> Argv;
    for (auto &Arg : Args) {
      Argv.push_back(Arg.data());
    }
    UNICODE_STRING Keys = {}, Output = {};
    PERFECT_HASH_ALGORITHM_ID Algorithm = {};
    PERFECT_HASH_HASH_FUNCTION_ID Hash = {};
    ULONG Concurrency = 0;
    PERFECT_HASH_CONTEXT_TABLE_CREATE_FLAGS ContextFlags = {};
    PERFECT_HASH_KEYS_LOAD_FLAGS KeysFlags = {};
    PERFECT_HASH_TABLE_CREATE_FLAGS CreateFlags = {};
    PERFECT_HASH_TABLE_COMPILE_FLAGS CompileFlags = {};
    PERFECT_HASH_TABLE_CREATE_PARAMETERS Params = {};
    Params.SizeOfStruct = sizeof(Params);
    return TestExtractTableCreateArgsFromArgvW(
        context_, static_cast<ULONG>(Argv.size()), Argv.data(), Argv[0],
        &Keys, &Output, &Algorithm, &Hash, &Mask, &Concurrency, &ContextFlags,
        &KeysFlags, &CreateFlags, &CompileFlags, &Params);
  };

  // A later ID check would also reject 1 if name lookup returned it.
  PERFECT_HASH_MASK_FUNCTION_ID Mask = PerfectHashNullMaskFunctionId;
  EXPECT_EQ(PH_E_INVALID_MASK_FUNCTION_ID, Extract(L"Modulus", Mask));
  EXPECT_NE(PerfectHashModulusMaskFunctionId, Mask);
  EXPECT_TRUE(SUCCEEDED(Extract(L"And", Mask)));
  EXPECT_EQ(PerfectHashAndMaskFunctionId, Mask);
}

TEST_F(PerfectHashArgvTests, InvalidMaskFunctionId) {
  for (const char *Mask : {"NotAMask", "Modulus", "1", "0", "3"}) {
    EXPECT_EQ(PH_E_INVALID_MASK_FUNCTION_ID,
              RunTableCreate({"PerfectHashCreate", "keys", "out", "Chm01",
                              "MultiplyShiftR", Mask, "1"})) << Mask;
  }
}

void PerfectHashArgvTests::CheckLoadMasks(TableShape Shape) {
  std::random_device Entropy;
  const auto Directory = std::filesystem::temp_directory_path() /
      ("ph-mask-" + std::to_string(Entropy()) + "-" +
       std::to_string(Entropy()));
  ASSERT_TRUE(std::filesystem::create_directory(Directory));
  retryDirectory_ = Directory;
  const auto KeysPath = Directory / "Test.keys";
  const auto Output = Directory / "out";
  {
    const ULONG Keys[] = {1, 3, 5, 7};
    std::ofstream File(KeysPath, std::ios::binary);
    File.write(reinterpret_cast<const char *>(Keys), sizeof(Keys));
    ASSERT_TRUE(File.good());
  }

  const bool Classic = (Shape == TableShape::Classic ||
                        Shape == TableShape::Clamped);
  std::vector<std::string> Args = {
      "PerfectHashCreate", KeysPath.string(), Output.string(), "Chm01",
      Classic ? "MultiplyShiftR" : "MultiplyShiftRX",
      "2", "1", "--Quiet", "--BinaryOnly"};
  if (Classic) {
    Args.emplace_back("--DoNotTryUseHash16Impl");
    if (Shape == TableShape::Clamped) {
      Args.emplace_back("--ClampNumberOfEdges");
      Args.emplace_back("--TableElements=32");
    }
  } else if (Shape == TableShape::Bipartite) {
    // A pinned shift of 30 is safe for an eight-vertex bank (minimum 29).
    Args.emplace_back("--UseBipartiteGraph");
    Args.emplace_back("--Seeds=0x20000001,0x20000001,30");
  } else if (Shape == TableShape::FastRange) {
    Args.emplace_back("--UseFastRange");
  } else {
    Args.emplace_back("--FastRangeBank1Elements=16385");
    Args.emplace_back("--FastRangeBank2Elements=49001");
  }
  ASSERT_EQ(S_OK, RunTableCreate(Args));
  std::filesystem::path TablePath;
  for (const auto &Entry :
       std::filesystem::recursive_directory_iterator(Output)) {
    if (Entry.path().extension() == ".pht1") {
      TablePath = Entry.path();
      break;
    }
  }
  ASSERT_FALSE(TablePath.empty());
  auto InfoPath = TablePath;
  InfoPath += ":Info";
  // Pin serialized TABLE_INFO_ON_DISK offsets independently of the loader.
  constexpr std::streamoff MaskIdOffset = 24;
  constexpr std::streamoff KeyCountOffset = 48;
  constexpr std::streamoff HashSizeOffset = 64;
  constexpr std::streamoff IndexSizeOffset = 68;
  constexpr std::streamoff HashMaskOffset = 80;
  constexpr std::streamoff IndexMaskOffset = 84;
  constexpr std::streamoff EdgeCountOffset = 100;
  constexpr std::streamoff SeedCountOffset = 104;
  constexpr std::streamoff Seed3Offset = 116;
  auto ReplaceField = [&](std::streamoff Offset, ULONG Value, ULONG &Previous) {
    std::fstream Info(InfoPath,
                      std::ios::binary | std::ios::in | std::ios::out);
    Info.seekg(Offset);
    Info.read(reinterpret_cast<char *>(&Previous), sizeof(Previous));
    ASSERT_TRUE(Info.good());
    Info.seekp(Offset);
    Info.write(reinterpret_cast<const char *>(&Value), sizeof(Value));
    Info.close();
    ASSERT_TRUE(Info.good());
  };

  ASSERT_NO_FATAL_FAILURE(OpenRetryTable(KeysPath));
  auto Table = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  auto Name = TablePath.wstring();
  UNICODE_STRING Path = {};
  Path.Length = static_cast<USHORT>(Name.size() * sizeof(WCHAR));
  Path.MaximumLength = Path.Length + sizeof(WCHAR);
  Path.Buffer = Name.data();

  auto CheckInvalidField = [&](std::streamoff Offset, ULONG Value,
                               HRESULT Expected) {
    ULONG Original = 0;
    ULONG Previous = 0;
    ASSERT_NO_FATAL_FAILURE(ReplaceField(Offset, Value, Original));
    if (Offset == MaskIdOffset) {
      ASSERT_EQ(2u, Original);
    } else if (Offset == EdgeCountOffset && Shape == TableShape::Clamped) {
      // The file holds one 32-bit assignment per vertex.
      ASSERT_LT(2ULL * Original * sizeof(ULONG),
                std::filesystem::file_size(TablePath));
    } else if (Offset == Seed3Offset) {
      ASSERT_EQ(30u, Original & 31u);
    }
    ASSERT_EQ(Expected, Table->Load(retryTable_, nullptr, &Path, retryKeys_))
        << Offset << " = " << Value;
    ASSERT_NO_FATAL_FAILURE(ReplaceField(Offset, Original, Previous));
    ASSERT_EQ(Value, Previous);
  };
  for (ULONG Mask : {0u, 1u, 3u, 0xffffffffu}) {
    ASSERT_NO_FATAL_FAILURE(CheckInvalidField(
        MaskIdOffset, Mask, PH_E_INVALID_MASK_FUNCTION_ID));
  }
  ASSERT_NO_FATAL_FAILURE(CheckInvalidField(
      IndexSizeOffset, 0u, PH_E_INVARIANT_CHECK_FAILED));
  ASSERT_NO_FATAL_FAILURE(CheckInvalidField(
      EdgeCountOffset, 0u, PH_E_INVARIANT_CHECK_FAILED));
  if (Shape == TableShape::Asymmetric) {
    constexpr std::streamoff FlagsOffset = 12;
    constexpr std::streamoff Bank1Offset = 96;
    auto Read = [&](std::streamoff Offset) {
      ULONG Word = 0;
      std::ifstream Info(InfoPath, std::ios::binary);
      Info.seekg(Offset);
      Info.read(reinterpret_cast<char *>(&Word), sizeof(Word));
      EXPECT_TRUE(Info.good());
      return Word;
    };
    // Bank alignment and skew require 32-bit vertices for this small set.
    const ULONG First = Read(Bank1Offset);
    const ULONG Second = Read(HashMaskOffset);
    ASSERT_EQ(First, 17440u);
    ASSERT_EQ(Second, 49024u);
    ASSERT_EQ(Read(HashSizeOffset), First + Second);
    ASSERT_EQ(std::filesystem::file_size(TablePath), 2ULL * (First + Second));
    ASSERT_EQ(Read(FlagsOffset) & 63u, 63u);
    ASSERT_NO_FATAL_FAILURE(CheckInvalidField(
        FlagsOffset, Read(FlagsOffset) & ~32u, PH_E_INVARIANT_CHECK_FAILED));
    ASSERT_NO_FATAL_FAILURE(CheckInvalidField(
        Bank1Offset, 0u, PH_E_INVARIANT_CHECK_FAILED));
  }
  if (Shape == TableShape::FastRange || Shape == TableShape::Asymmetric) {
    // Keep both bank sizes and the index mask intact.  Set the key and
    // edge counts to the combined bank size, leaving no spare vertex.
    constexpr std::streamoff Counts[] = {
        KeyCountOffset, IndexSizeOffset, EdgeCountOffset};
    ULONG Vertices = 0;
    ULONG Previous = 0;
    {
      std::ifstream Info(InfoPath, std::ios::binary);
      Info.seekg(HashSizeOffset);
      Info.read(reinterpret_cast<char *>(&Vertices), sizeof(Vertices));
      ASSERT_TRUE(Info.good());
    }
    ASSERT_GT(Vertices, 4u);
    for (auto Offset : Counts) {
      ASSERT_NO_FATAL_FAILURE(ReplaceField(Offset, Vertices, Previous));
      ASSERT_EQ(4u, Previous);
    }
    ASSERT_EQ(PH_E_INVARIANT_CHECK_FAILED,
              Table->Load(retryTable_, nullptr, &Path, nullptr));
    for (auto Offset : Counts) {
      ASSERT_NO_FATAL_FAILURE(ReplaceField(Offset, 4u, Previous));
      ASSERT_EQ(Vertices, Previous);
    }
  } else {
    // Keep both counts and the index mask consistent, but allow only
    // two edges for four keys.
    ULONG Size = 0;
    ULONG Count = 0;
    ULONG Previous = 0;
    ASSERT_NO_FATAL_FAILURE(ReplaceField(IndexSizeOffset, 2u, Size));
    ASSERT_NO_FATAL_FAILURE(ReplaceField(EdgeCountOffset, 2u, Count));
    ASSERT_EQ(Size, Count);
    ASSERT_GT(Size, 2u);
    ASSERT_NO_FATAL_FAILURE(CheckInvalidField(
        IndexMaskOffset, 1u, PH_E_INVARIANT_CHECK_FAILED));
    ASSERT_NO_FATAL_FAILURE(ReplaceField(IndexSizeOffset, Size, Previous));
    ASSERT_EQ(2u, Previous);
    ASSERT_NO_FATAL_FAILURE(ReplaceField(EdgeCountOffset, Count, Previous));
    ASSERT_EQ(2u, Previous);
  }
  ASSERT_NO_FATAL_FAILURE(CheckInvalidField(
      HashMaskOffset, 0xffffffffu, PH_E_INVARIANT_CHECK_FAILED));
  ASSERT_NO_FATAL_FAILURE(CheckInvalidField(
      IndexMaskOffset, 0u, PH_E_INVARIANT_CHECK_FAILED));
  ASSERT_NO_FATAL_FAILURE(CheckInvalidField(
      SeedCountOffset, 0u, PH_E_INVALID_NUMBER_OF_SEEDS));
  if (Shape == TableShape::Bipartite) {
    ASSERT_NO_FATAL_FAILURE(CheckInvalidField(
        Seed3Offset, 0x01010101u, PH_E_INVARIANT_CHECK_FAILED));
  }
  ASSERT_EQ(S_OK, Table->Load(retryTable_, nullptr, &Path, retryKeys_));
  EXPECT_EQ(S_OK, Table->Test(retryTable_, retryKeys_, FALSE));
}

TEST_F(PerfectHashArgvTests, LoadRejectsRetiredMaskAndAcceptsRestoredAnd) {
  CheckLoadMasks(TableShape::Classic);
}

TEST_F(PerfectHashArgvTests, LoadAcceptsClampedEdgesAtFixedSize) {
  CheckLoadMasks(TableShape::Clamped);
}

TEST_F(PerfectHashArgvTests, LoadRejectsInvalidBipartiteMasksAndShift) {
  CheckLoadMasks(TableShape::Bipartite);
}

TEST_F(PerfectHashArgvTests, LoadRejectsInvalidFastRangeMasks) {
  CheckLoadMasks(TableShape::FastRange);
}

TEST_F(PerfectHashArgvTests, LoadAsymmetricFastRangeAtFixedSize) {
  CheckLoadMasks(TableShape::Asymmetric);
}

TEST_F(PerfectHashArgvTests, RejectInvalidFastRangeOptions) {
  PERFECT_HASH_TABLE_CREATE_FLAGS Flags = {};
  Flags.UseCacheSkew = TRUE;
  Flags.DisableCacheSkew = TRUE;
  EXPECT_EQ(PH_E_INVALID_TABLE_CREATE_FLAGS, IsValidTableCreateFlags(&Flags));

  for (const auto Arg : {"--FastRangeBank1Elements=4294967296",
                         "--FastRangeBank2Elements=-1",
                         "--FastRangeBank1Ratio=0",
                         "--FastRangeBank2Ratio=0.2x",
                         "--FastRangeBank1Ratio=1e",
                         "--FastRangeBank2Ratio=1e+",
                         "--FastRangeBank1Ratio=1e9999999999999",
                         "--FastRangeAsymmetryPreset=L4"}) {
    EXPECT_EQ(E_INVALIDARG,
              RunTableCreate({"PerfectHashCreate", "keys", "out", "Chm01",
                              "MultiplyShiftR", "And", "1", Arg})) << Arg;
  }
}

TEST_F(PerfectHashArgvTests, RejectInvalidTuneBestGraphOptions) {
  for (const char *Arg : {"--TuneBestGraphOrder=",
                          "--TuneBestGraphOrder=Mix",
                          "--BestGraphShortlistCount=",
                          "--BestGraphShortlistCount=0",
                          "--BestGraphShortlistCount=4",
                          "--BestGraphShortlistCount=3x",
                          "--BestGraphShortlistCount=4294967299"}) {
    EXPECT_EQ(E_INVALIDARG, RunTableCreate({
        "PerfectHashCreate", "keys", "out", "Chm01", "MultiplyShiftR", "And",
        "1", "--TuneBestGraph", Arg})) << Arg;
  }

  for (bool TuneFirst : {false, true}) {
    EXPECT_EQ(PH_E_INVALID_TABLE_CREATE_FLAGS, RunTableCreate({
        "PerfectHashCreate", "keys", "out", "Chm01", "MultiplyShiftR", "And",
        "1", TuneFirst ? "--TuneBestGraph" : "--FirstGraphWins",
        TuneFirst ? "--FirstGraphWins" : "--TuneBestGraph"}));
  }
}

TEST_F(PerfectHashArgvTests, RejectTuneBestGraphFixedThenMaxAttempts) {
  CheckTuneBestGraphBudgetConflict("--FixedAttempts=4", "--MaxAttempts=8");
}

TEST_F(PerfectHashArgvTests, RejectTuneBestGraphMaxThenFixedAttempts) {
  CheckTuneBestGraphBudgetConflict("--MaxAttempts=8", "--FixedAttempts=4");
}

TEST_F(PerfectHashArgvTests, RejectTuneBestGraphOriginalSeededHash) {
  EXPECT_EQ(PH_E_INVALID_TABLE_CREATE_FLAGS, RunTableCreate({
      "PerfectHashCreate", "keys", "out", "Chm01", "MultiplyShiftR", "And",
      "1", "--TuneBestGraph", "--DoNotHashAllKeysFirst",
      "--UseOriginalSeededHashRoutines"}));
}

TEST_F(PerfectHashArgvTests, RejectTuneBestGraphTargetParameters) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  auto Table = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
  PERFECT_HASH_TABLE_CREATE_FLAGS Flags = {};
  Flags.NoFileIo = TRUE;
  Flags.Quiet = TRUE;
  Flags.TuneBestGraph = TRUE;
  PERFECT_HASH_TABLE_CREATE_PARAMETER Params[3] = {};
  Params[0].Id = TableCreateParameterBestCoverageTargetValueId;
  Params[0].AsULong = 1;
  Params[1].Id = TableCreateParameterBestCoverageTypeId;
  Params[1].AsBestCoverageType = BestCoverageTypeHighestScoreId;
  Params[2].Id = TableCreateParameterFixedAttemptsId;
  Params[2].AsULong = 4;
  PERFECT_HASH_TABLE_CREATE_PARAMETERS Create = {};
  Create.SizeOfStruct = sizeof(Create);
  Create.NumberOfElements = 3;
  Create.Params = Params;
  auto CreateTable = [&]() {
    return Table->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                         PerfectHashHashMultiplyShiftRXFunctionId,
                         PerfectHashAndMaskFunctionId, retryKeys_, &Flags,
                         &Create);
  };
  EXPECT_EQ(PH_E_BEST_COVERAGE_TYPE_MUST_COME_BEFORE_BEST_COVERAGE_TARGET_VALUE,
            CreateTable());

  Params[1] = Params[0];
  Params[0].Id = TableCreateParameterBestCoverageTypeId;
  for (auto Type : {BestCoverageTypeNullId, BestCoverageTypeInvalidId}) {
    Params[0].AsBestCoverageType = Type;
    EXPECT_EQ(PH_E_INVALID_BEST_COVERAGE_TYPE_ID, CreateTable());
  }
}

TEST_F(PerfectHashArgvTests, OrderRequiresTuneBestGraph) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  EXPECT_EQ(E_INVALIDARG, RunTableCreate({
      "PerfectHashCreate", (retryDirectory_ / "Projected.8.keys").string(),
      (retryDirectory_ / "out").string(), "Chm01", "MultiplyShiftRX", "And",
      "1", "--NoFileIo", "--Quiet", "--DisableCsvOutputFile",
      "--KeySizeInBytes=8", "--TuneBestGraphOrder=Auto"}));
}

TEST_F(PerfectHashArgvTests, TuneBestGraphRequiresChm01) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  EXPECT_EQ(PH_E_NOT_IMPLEMENTED, RunTableCreate({
      "PerfectHashCreate", (retryDirectory_ / "Projected.8.keys").string(),
      (retryDirectory_ / "out").string(), "Chm02", "MultiplyShiftRX", "And",
      "1", "--NoFileIo", "--Quiet", "--DisableCsvOutputFile",
      "--KeySizeInBytes=8", "--TuneBestGraph", "--TuneBestGraphOrder=Random"}));
}

TEST_F(PerfectHashArgvTests, TuneBestGraphWithDefaultBudgetAndPrimary) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  EXPECT_EQ(S_OK, RunTableCreate({
      "PerfectHashCreate", (retryDirectory_ / "Projected.8.keys").string(),
      (retryDirectory_ / "out").string(), "Chm01", "MultiplyShiftRX", "And",
      "1", "--NoFileIo", "--Quiet", "--DisableCsvOutputFile",
      "--KeySizeInBytes=8", "--TuneBestGraphOrder=Sorted",
      "--TuneBestGraph", "--BestGraphShortlistCount=5"}));
}

TEST_F(PerfectHashArgvTests, TuneBestGraphWithScore) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  EXPECT_EQ(S_OK, RunTableCreate({
      "PerfectHashCreate", (retryDirectory_ / "Projected.8.keys").string(),
      (retryDirectory_ / "out").string(), "Chm01", "MultiplyShiftRX", "And",
      "2", "--NoFileIo", "--Quiet", "--DisableCsvOutputFile",
      "--KeySizeInBytes=8", "--TuneBestGraphOrder=Sorted",
      "--BestCoverageType=LowestWindowedEndpointCacheLines",
      "--BestGraphShortlistCount=3", "--TuneBestGraphWithScore"}));
}

TEST_F(PerfectHashArgvTests, RejectTuneBestGraphWithScoreFiveSlots) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  EXPECT_EQ(E_INVALIDARG, RunTableCreate({
      "PerfectHashCreate", (retryDirectory_ / "Projected.8.keys").string(),
      (retryDirectory_ / "out").string(), "Chm01", "MultiplyShiftRX", "And",
      "1", "--NoFileIo", "--Quiet", "--DisableCsvOutputFile",
      "--KeySizeInBytes=8", "--TuneBestGraphWithScore",
      "--BestGraphShortlistCount=5"}));
}

TEST_F(PerfectHashArgvTests, RejectTuneBestGraphWithScoreOtherPrimary) {
  ASSERT_NO_FATAL_FAILURE(OpenProjectedTable());
  EXPECT_EQ(E_INVALIDARG, RunTableCreate({
      "PerfectHashCreate", (retryDirectory_ / "Projected.8.keys").string(),
      (retryDirectory_ / "out").string(), "Chm01", "MultiplyShiftRX", "And",
      "1", "--NoFileIo", "--Quiet", "--DisableCsvOutputFile",
      "--KeySizeInBytes=8", "--BestCoverageType=HighestScore",
      "--TuneBestGraphWithScore"}));
}

TEST_F(PerfectHashArgvTests, RejectScoreTuningWithOriginalHashRoutines) {
  PERFECT_HASH_TABLE_CREATE_FLAGS Flags = {};
  Flags.TuneBestGraphWithScore = TRUE;
  Flags.UseOriginalSeededHashRoutines = TRUE;
  EXPECT_EQ(PH_E_INVALID_TABLE_CREATE_FLAGS, IsValidTableCreateFlags(&Flags));
}

TEST_F(PerfectHashArgvTests, RejectTuneBestGraphWithScoreFirstWins) {
  EXPECT_EQ(PH_E_INVALID_TABLE_CREATE_FLAGS, RunTableCreate({
      "PerfectHashCreate", "keys", "out", "Chm01", "MultiplyShiftR", "And",
      "1", "--FirstGraphWins", "--TuneBestGraphWithScore"}));
}

TEST_F(PerfectHashArgvTests, RejectInvalidBestCoverageDtlbEntries) {
  for (const auto Value : {"", "-1", "0", "15", "257", "64x", "4294967360"}) {
    EXPECT_EQ(E_INVALIDARG, RunTableCreate({
        "PerfectHashCreate", "keys", "out", "Chm01", "MultiplyShiftR", "And",
        "1", std::string("--BestCoverageDtlbEntries=") + Value})) << Value;
  }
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

TEST_F(PerfectHashArgvTests, InvalidRngParameters) {
  for (const char *arg : {"--RngSeed=-1", "--RngSubsequence=18446744073709551616",
                          "--RngOffset=0x10000000000000000", "--CuRngSeed=1x",
                          "--CuRngSubsequence=0x", "--CuRngOffset="}) {
    EXPECT_EQ(E_INVALIDARG, RunTableCreate({
        "PerfectHashCreate", "keys", "out", "Chm02", "MultiplyShiftR", "And",
        "1", "--CuAttemptShard=3,8", arg})) << arg;
  }
}

TEST_F(PerfectHashArgvTests, RejectsInvalidValueSizes) {
  for (const char *Value : {"", "0", "1", "2", "3", "5", "7", "16", "-4",
                            "8junk", "4294967300",
                            "18446744073709551624"}) {
    EXPECT_EQ(PH_E_INVALID_VALUE_SIZE_IN_BYTES_PARAMETER, RunTableCreate({
        "PerfectHashCreate", "keys", "out", "Chm01", "MultiplyShiftR", "And",
        "1", std::string("--ValueSizeInBytes=") + Value})) << Value;
  }
}

TEST_F(PerfectHashArgvTests, RejectsInvalidShardBudgets) {
  for (const char *value : {"-1", "9x", "4294967296", "4294967297",
                            "0x100000001", "18446744073709551617"}) {
    EXPECT_EQ(E_INVALIDARG, RunTableCreate({
        "PerfectHashCreate", "keys", "out", "Chm02", "MultiplyShiftR", "And",
        "1", "--CuAttemptShard=0,8",
        std::string("--MaxSolveAttempts=") + value})) << value;
  }
}

TEST_F(PerfectHashArgvTests, RejectsWrappedOptionLength) {
  const std::string suffix(65536 / sizeof(WCHAR), '9');
  for (const char *arg : {"--CuAttemptShard=0,8", "--RngSeed=1"}) {
    EXPECT_EQ(E_INVALIDARG, RunTableCreate({
        "PerfectHashCreate", "keys", "out", "Chm02", "MultiplyShiftR", "And",
        "1", arg + suffix})) << arg;
  }
}

TEST_F(PerfectHashArgvTests, InvalidCuAttemptShard) {
  for (const char *value : {"", "1", ",8", "0,", "0,8,", "1,2,3", "0,0",
                            "8,8", "9,8", "-1,2", "+1,8", "0, 8", "0,8a",
                            "0,0x8", "4294967296,8", "0,4294967297"}) {
    EXPECT_EQ(E_INVALIDARG, RunTableCreate({
        "PerfectHashCreate", "keys", "out", "Chm01", "MultiplyShiftR", "And",
        "1", std::string("--CuAttemptShard=") + value})) << value;
  }
}

TEST_F(PerfectHashArgvTests, RejectReservedParameterNames) {
  for (const char *Name : {"Reserved1", "Reserved2", "Reserved3", "Reserved27"}) {
    const std::string Flag = std::string("--") + Name;
    for (const auto &Argument : {Flag, Flag + "=1"}) {
      EXPECT_EQ(PH_E_INVALID_COMMANDLINE_ARG, RunTableCreate({
          "PerfectHashCreate", "keys", "out", "Chm01", "MultiplyShiftR",
          "And", "1", Argument})) << Argument;
    }
  }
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
    hr = TestCreateArgvW(fresh, bulk, static_cast<ULONG>(argvw.size()),
                         argvw.data(), cmd.data());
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

  // For MultiplyShiftR, zero always touches one line. The maximum
  // objective ties on the next solution. The minimum hits its floor on
  // the first solution, well before the time limit. An explicit one-best
  // budget must also retain its only solution.
  for (int Budget = 0; Budget < 3; ++Budget) {
    const bool Tie = Budget == 0;
    const auto Output = retryDirectory_ / ("tune-" + std::to_string(Budget));
    ASSERT_TRUE(std::filesystem::create_directory(Output));
    ASSERT_EQ(S_OK, runFreshContext(false, {
        "PerfectHashCreate", keysPath.string(), Output.string(), "Chm01",
        "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
        "--SkipTestAfterCreate", "--TuneBestGraph", "--KeysSubset=0",
        Budget == 1 ? "--BestCoverageType=LowestWindowedEndpointCacheLines"
                    : "--BestCoverageType=HighestWindowedEndpointCacheLines",
        Tie ? "--MaxNumberOfEqualBestGraphs=1"
            : Budget == 1 ? "--MaxSolveTimeInSeconds=30"
                          : "--BestCoverageAttempts=1"}));
    const auto Row = parseFirstCsv(Output);
    const auto &Columns = Row.first;
    const auto &Values = Row.second;
    ASSERT_EQ(Columns.size(), Values.size());
    auto Field = [&](const std::string &Name) -> std::string {
      for (size_t Index = 0; Index < Columns.size(); ++Index) {
        if (Columns[Index] == Name) {
          return Values[Index];
        }
      }
      return {};
    };
    EXPECT_EQ("0", Field("FixedAttempts"));
    EXPECT_EQ(Budget == 2 ? "1" : "0", Field("BestCoverageAttempts"));
    EXPECT_EQ(Tie ? "2" : "1", Field("SuccessfulAttempts"));
    EXPECT_EQ(Tie ? "1" : "0", Field("EqualBestGraphCount"));
  }

  // Equal multipliers and shifts force a collision on every draw.
  // Only an explicit fixed-attempt benchmark may succeed without a table.
  for (bool Fixed : {false, true}) {
    const auto Output = retryDirectory_ / (Fixed ? "fixed" : "implicit");
    ASSERT_TRUE(std::filesystem::create_directory(Output));
    std::vector<std::string> Args = {
        "PerfectHashCreate", keysPath.string(), Output.string(), "Chm01",
        "MultiplyShiftR", "And", "1", "--Silent", "--BinaryOnly",
        "--TuneBestGraph", "--Seeds=1,1,0x1010"};
    if (Fixed) {
      Args.push_back("--FixedAttempts=4");
    }
    EXPECT_EQ(Fixed ? S_OK : PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION,
              runFreshContext(false, Args));
    for (const auto &File : std::filesystem::recursive_directory_iterator(Output)) {
      EXPECT_NE(".pht1", File.path().extension());
    }
  }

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
    const auto Csv = parseFirstCsv(tableOut);
    const auto &headers = Csv.first;
    const auto &row = Csv.second;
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

  // Endpoint-true HardwareLocalityScore CLI parsing + double CSV formatting,
  // integer endpoint selection + disjoint-bank early exit, validation
  // rejections, and rejected-request context reuse.
  {
    const auto hwOut = tableOut.parent_path() / "single_hw_locality";
    std::filesystem::create_directories(hwOut);
    ASSERT_EQ(
        S_OK,
        runFreshContext(
            false,
            {"PerfectHashCreate", keysPath.string(), hwOut.string(), "Chm01",
             "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
             "--SkipTestAfterCreate", "--FindBestGraph",
             "--BestCoverageType=HighestHardwareLocalityScore",
             "--BestCoverageAttempts=1"}));
    const auto [headers, row] = parseFirstCsv(hwOut);
    ASSERT_EQ(headers.size(), row.size());
    std::string bestStr;
    for (size_t i = 0; i < headers.size(); ++i) {
      if (headers[i] == "BestGraph1_Value") {
        bestStr = row[i];
      }
    }
    ASSERT_NE(std::string::npos, bestStr.find('.'));
    EXPECT_GT(std::stod(bestStr), 0.0);

    // Integer endpoint predicate + disjoint-bank early exit: on aligned
    // Bipartite/FastRange, SameCacheLine is provably 0, so
    // HighestNumberOfKeysWithVerticesMappingToSameCacheLine with
    // --BestCoverageAttempts=2 must stop after the first optimal graph instead
    // of spinning forever waiting for a second improvement.
    const auto sameLineOut = tableOut.parent_path() / "single_same_line_bipartite";
    std::filesystem::create_directories(sameLineOut);
    ASSERT_EQ(
        S_OK,
        runFreshContext(
            false,
            {"PerfectHashCreate", keysPath.string(), sameLineOut.string(),
             "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
             "--SkipTestAfterCreate", "--UseFastRange", "--FindBestGraph",
             "--BestCoverageType="
             "HighestNumberOfKeysWithVerticesMappingToSameCacheLine",
             "--BestCoverageAttempts=2"}));
    const auto [sameHeaders, sameRow] = parseFirstCsv(sameLineOut);
    ASSERT_EQ(sameHeaders.size(), sameRow.size());
    std::string sameBest1;
    std::string newBestCount;
    for (size_t i = 0; i < sameHeaders.size(); ++i) {
      if (sameHeaders[i] == "BestGraph1_Value") {
        sameBest1 = sameRow[i];
      } else if (sameHeaders[i] == "NewBestGraphCount") {
        newBestCount = sameRow[i];
      }
    }
    EXPECT_EQ("0", sameBest1);
    EXPECT_EQ("1", newBestCount);

    // The input keys are multiples of 17. A subset can also contain probes
    // outside the construction set.
    EXPECT_EQ(
        S_OK,
        runFreshContext(
            false,
            {"PerfectHashCreate", keysPath.string(), hwOut.string(), "Chm01",
             "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
             "--SkipTestAfterCreate", "--FindBestGraph",
             "--BestCoverageType="
             "HighestNumberOfKeysWithVerticesMappingToSameCacheLine",
             "--BestCoverageAttempts=1", "--KeysSubset=1,2"}));

    // Two probes give four reads and a concentration between 4 and 16.
    // The entire table fits in 16 translations. Even a request for a
    // second DTLB improvement must finish after the first solution.
    for (const std::string Predicate : {
             "LowestWindowedEndpointPages", "HighestWindowedEndpointPages",
             "HighestEndpointReadConcentration",
             "LowestEndpointReadConcentration",
             "LowestSimulatedDtlbMisses", "HighestSimulatedDtlbMisses"}) {
      SCOPED_TRACE(Predicate);
      const auto Output = tableOut.parent_path() / Predicate;
      std::filesystem::create_directories(Output);
      const bool Dtlb = Predicate.find("Dtlb") != std::string::npos;
      std::vector<std::string> Args = {
          "PerfectHashCreate", keysPath.string(), Output.string(), "Chm01",
          "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
          "--SkipTestAfterCreate", "--FindBestGraph", "--KeysSubset=17,34",
          "--BestCoverageType=" + Predicate, "--MaxAttempts=256"};
      if (Dtlb) {
        Args.push_back(Predicate == "LowestSimulatedDtlbMisses"
                           ? "--BestCoverageDtlbEntries=16"
                           : "--BestCoverageDtlbEntries=256");
        Args.push_back("--BestCoverageAttempts=2");
      } else if (Predicate == "LowestWindowedEndpointPages") {
        Args.push_back("--UseKeyDeltaPreFilter");
        Args.push_back("--BestCoverageTargetValue=4.5");
      } else if (Predicate == "LowestEndpointReadConcentration") {
        Args.push_back("--BestCoverageTargetValue=4294967296");
      } else {
        Args.push_back("--BestCoverageAttempts=1");
      }
      ASSERT_EQ(S_OK, runFreshContext(false, Args));
      const auto Row = parseFirstCsv(Output);
      const auto &Columns = Row.first;
      const auto &Values = Row.second;
      ASSERT_EQ(Columns.size(), Values.size());
      auto Field = [&](const std::string &Name) -> std::string {
        for (size_t Index = 0; Index < Columns.size(); ++Index) {
          if (Columns[Index] == Name) {
            return Values[Index];
          }
        }
        return {};
      };
      EXPECT_EQ(Predicate, Field("BestCoverageType"));
      EXPECT_EQ("2", Field("NumberOfKeysInSubset"));
      EXPECT_EQ("Y", Field("FindBestMemoryCoverageForKeysSubset"));
      EXPECT_EQ("N", Field("FindBestMemoryCoverage"));
      EXPECT_EQ("1", Field("SuccessfulAttempts"));
      const auto Value = Field("BestGraph1_Value");
      ASSERT_FALSE(Value.empty());
      if (Dtlb) {
        EXPECT_EQ("0", Value);
        EXPECT_EQ(Value, Field("SimulatedDtlbMisses"));
      } else if (Predicate.find("Pages") != std::string::npos) {
        EXPECT_NE(std::string::npos, Value.find('.'));
        EXPECT_GE(std::stod(Value), 1.0);
        EXPECT_LE(std::stod(Value), 4.0);
        EXPECT_EQ(Value, Field("WindowedEndpointPages"));
      } else {
        EXPECT_GE(std::stoull(Value), 4ULL);
        EXPECT_LE(std::stoull(Value), 16ULL);
        EXPECT_EQ(Value, Field("EndpointReadConcentration"));
      }
    }

    // GraphImpl 1 and 2 still require HashAllKeysFirst for endpoint ranking.
    for (const char *impl : {"--GraphImpl=1", "--GraphImpl=2"}) {
      EXPECT_EQ(
          PH_E_INVALID_TABLE_CREATE_PARAMETERS_FOR_FIND_BEST_GRAPH,
          runFreshContext(
              false,
              {"PerfectHashCreate", keysPath.string(), hwOut.string(), "Chm01",
               "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo", impl,
               "--DoNotHashAllKeysFirst", "--FindBestGraph",
               "--BestCoverageType=LowestNumberOfEndpointUsedCacheLines",
               "--BestCoverageAttempts=1"}));
      // Below MinNumberOfKeysForFindBestGraph disables FindBestGraph cleanly.
      const auto belowOut =
          tableOut.parent_path() / (std::string("below_thresh_") + (impl + 12));
      std::filesystem::create_directories(belowOut);
      EXPECT_EQ(
          S_OK,
          runFreshContext(
              false,
              {"PerfectHashCreate", keysPath.string(), belowOut.string(),
               "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
               "--SkipTestAfterCreate", impl, "--DoNotHashAllKeysFirst",
               "--FindBestGraph", "--MinNumberOfKeysForFindBestGraph=100000",
               "--BestCoverageType=LowestNumberOfEndpointUsedCacheLines",
               "--BestCoverageAttempts=1"}));
    }
    // --BestCoverageType (with or without --BestCoverageTargetValue) without
    // --FindBestGraph also runs first-graph-wins without trapping.
    const auto noFbgOut = tableOut.parent_path() / "no_fbg_graphimpl1";
    std::filesystem::create_directories(noFbgOut);
    EXPECT_EQ(
        S_OK,
        runFreshContext(
            false,
            {"PerfectHashCreate", keysPath.string(), noFbgOut.string(),
             "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
             "--SkipTestAfterCreate", "--GraphImpl=1",
             "--DoNotHashAllKeysFirst",
             "--BestCoverageType=LowestNumberOfEndpointUsedCacheLines"}));
    for (const char *impl : {"--GraphImpl=1", "--GraphImpl=2"}) {
      const auto noFbgTargetOut =
          tableOut.parent_path() /
          (std::string("no_fbg_target_") + (impl[12] == '1' ? "1" : "2"));
      std::filesystem::create_directories(noFbgTargetOut);
      EXPECT_EQ(
          S_OK,
          runFreshContext(
              false,
              {"PerfectHashCreate", keysPath.string(), noFbgTargetOut.string(),
               "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
               "--SkipTestAfterCreate", impl, "--DoNotHashAllKeysFirst",
               "--BestCoverageType=LowestNumberOfEndpointUsedCacheLines",
               "--BestCoverageTargetValue=1000000"}));
    }

    // 4-key one-cache-line table, 3-key 32-bit two-cache-line disjoint-bank
    // FastRange table, and 32-key / 512-key ClassicPow2 windowed optimum
    // cases: proven theoretical bounds must stop solving without exhausting
    // --MaxAttempts=256.
    auto expectSolvedCountBetween = [&](const std::filesystem::path &dir,
                                        unsigned long long minSolved,
                                        unsigned long long maxSolved) {
      const auto [hdrs, vals] = parseFirstCsv(dir);
      ASSERT_EQ(hdrs.size(), vals.size());
      bool sawSolved = false;
      for (size_t i = 0; i < hdrs.size(); ++i) {
        if (hdrs[i] == "SuccessfulAttempts") {
          sawSolved = true;
          const auto solved = std::stoull(vals[i]);
          EXPECT_GE(solved, minSolved);
          EXPECT_LE(solved, maxSolved);
        }
      }
      EXPECT_TRUE(sawSolved);
    };
    const auto tinyKeysPath = tableOut.parent_path() / "Tiny4.keys";
    {
      const uint32_t tinyKeys[4] = {1u, 3u, 5u, 7u};
      std::ofstream tinyOut(tinyKeysPath, std::ios::binary);
      tinyOut.write(reinterpret_cast<const char *>(tinyKeys), sizeof(tinyKeys));
      ASSERT_TRUE(tinyOut.good());
    }
    for (const char *pred :
         {"--BestCoverageType="
          "LowestNumberOfKeysWithVerticesMappingToSameCacheLine",
          "--BestCoverageType=LowestWindowedEndpointCacheLines"}) {
      const auto tinyOutDir =
          tableOut.parent_path() /
          (std::string("tiny_oneline_") +
           (std::string(pred).find("Window") != std::string::npos ? "win"
                                                                  : "same"));
      std::filesystem::create_directories(tinyOutDir);
      ASSERT_EQ(
          S_OK,
          runFreshContext(
              false,
              {"PerfectHashCreate", tinyKeysPath.string(), tinyOutDir.string(),
               "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
               "--SkipTestAfterCreate", "--UseFastRange", "--FindBestGraph",
               "--MinNumberOfKeysForFindBestGraph=1", pred,
               "--BestCoverageAttempts=2", "--MaxAttempts=256"}));
      expectSolvedCountBetween(tinyOutDir, 1ULL, 1ULL);
    }
    const auto tiny3KeysPath = tableOut.parent_path() / "Tiny3.keys";
    {
      const uint32_t tiny3Keys[3] = {1u, 3u, 5u};
      std::ofstream tiny3Out(tiny3KeysPath, std::ios::binary);
      tiny3Out.write(reinterpret_cast<const char *>(tiny3Keys),
                     sizeof(tiny3Keys));
      ASSERT_TRUE(tiny3Out.good());
    }
    for (const char *pred :
         {"--BestCoverageType=LowestWindowedEndpointCacheLines",
          "--BestCoverageType=HighestHardwareLocalityScore"}) {
      const auto tiny2LineOutDir =
          tableOut.parent_path() /
          (std::string("tiny_twoline32_") +
           (std::string(pred).find("Window") != std::string::npos ? "win"
                                                                  : "hw"));
      std::filesystem::create_directories(tiny2LineOutDir);
      ASSERT_EQ(
          S_OK,
          runFreshContext(
              false,
              {"PerfectHashCreate", tiny3KeysPath.string(),
               tiny2LineOutDir.string(), "Chm01", "MultiplyShiftR", "And", "1",
               "--Silent", "--NoFileIo", "--SkipTestAfterCreate",
               "--UseFastRange", "--DoNotTryUseHash16Impl", "--FindBestGraph",
               "--MinNumberOfKeysForFindBestGraph=1", pred,
               "--BestCoverageAttempts=2", "--MaxAttempts=256"}));
      expectSolvedCountBetween(tiny2LineOutDir, 1ULL, 1ULL);
    }
    const auto keys32Path = tableOut.parent_path() / "Classic32.keys";
    {
      uint32_t keys32[32];
      for (uint32_t i = 0; i < 32u; ++i) {
        keys32[i] = i + 1u;
      }
      std::ofstream out32(keys32Path, std::ios::binary);
      out32.write(reinterpret_cast<const char *>(keys32), sizeof(keys32));
      ASSERT_TRUE(out32.good());
    }
    for (const char *pred :
         {"--BestCoverageType=LowestWindowedEndpointCacheLines",
          "--BestCoverageType=HighestWindowedEndpointCacheLines"}) {
      const auto out32Dir =
          tableOut.parent_path() /
          (std::string("classic32_") +
           (std::string(pred).find("Lowest") != std::string::npos ? "low"
                                                                  : "high"));
      std::filesystem::create_directories(out32Dir);
      ASSERT_EQ(
          S_OK,
          runFreshContext(
              false,
              {"PerfectHashCreate", keys32Path.string(), out32Dir.string(),
               "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
               "--SkipTestAfterCreate", "--FindBestGraph",
               "--MinNumberOfKeysForFindBestGraph=1", pred,
               "--BestCoverageAttempts=2", "--MaxAttempts=256"}));
      expectSolvedCountBetween(out32Dir, 1ULL, 1ULL);
    }
    const auto keys512Path = tableOut.parent_path() / "Classic512.keys";
    {
      uint32_t keys512[512];
      for (uint32_t i = 0; i < 512u; ++i) {
        keys512[i] = i + 1u;
      }
      std::ofstream out512(keys512Path, std::ios::binary);
      out512.write(reinterpret_cast<const char *>(keys512), sizeof(keys512));
      ASSERT_TRUE(out512.good());
    }
    const auto out512Dir = tableOut.parent_path() / "classic512_high_win";
    std::filesystem::create_directories(out512Dir);
    ASSERT_EQ(
        S_OK,
        runFreshContext(
            false,
            {"PerfectHashCreate", keys512Path.string(), out512Dir.string(),
             "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
             "--SkipTestAfterCreate", "--FindBestGraph",
             "--BestCoverageType=HighestWindowedEndpointCacheLines",
             "--BestCoverageAttempts=2", "--MaxAttempts=256"}));
    expectSolvedCountBetween(out512Dir, 1ULL, 16ULL);

    // Exercise real GraphLoadInfo scratch allocation across a 32-bit solver
    // (--DoNotTryUseHash16Impl) and a mixed-width 33,000-key FastRange solve
    // (32-bit VertexPairs + 16-bit emitted table).
    const auto wide32Out = tableOut.parent_path() / "wide32_endpoint";
    std::filesystem::create_directories(wide32Out);
    ASSERT_EQ(
        S_OK,
        runFreshContext(
            false,
            {"PerfectHashCreate", keysPath.string(), wide32Out.string(),
             "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
             "--SkipTestAfterCreate", "--DoNotTryUseHash16Impl",
             "--FindBestGraph",
             "--BestCoverageType=LowestNumberOfEndpointUsedCacheLines",
             "--BestCoverageAttempts=1"}));
    const auto mixedKeysPath = tableOut.parent_path() / "Mixed33000.keys";
    {
      std::vector<uint32_t> mixedKeys(33000);
      for (uint32_t i = 0; i < 33000u; ++i) {
        mixedKeys[i] = (i + 1u) * 3u;
      }
      std::ofstream mixedFile(mixedKeysPath, std::ios::binary);
      mixedFile.write(reinterpret_cast<const char *>(mixedKeys.data()),
                      static_cast<std::streamsize>(mixedKeys.size() *
                                                   sizeof(uint32_t)));
      ASSERT_TRUE(mixedFile.good());
    }
    const auto mixedOut = tableOut.parent_path() / "mixed33000_fastrange";
    std::filesystem::create_directories(mixedOut);
    ASSERT_EQ(
        S_OK,
        runFreshContext(
            false,
            {"PerfectHashCreate", mixedKeysPath.string(), mixedOut.string(),
             "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
             "--SkipTestAfterCreate", "--UseFastRange", "--FindBestGraph",
             "--BestCoverageType=LowestWindowedEndpointCacheLines",
             "--BestCoverageAttempts=1"}));

    ASSERT_EQ(
        S_OK,
        runFreshContext(
            false,
            {"PerfectHashCreate", mixedKeysPath.string(), mixedOut.string(),
             "Chm01", "MultiplyShiftR", "And", "1", "--Silent", "--NoFileIo",
             "--FastRangeAsymmetryPreset=L1", "--FindBestGraph",
             "--BestCoverageType=LowestNumberOfEndpointUsedCacheLines",
             "--BestCoverageAttempts=1"}));

    // Rejected double-target request followed by integer endpoint request on
    // the same reused context_ must not retain the stale double target.
    ASSERT_NO_FATAL_FAILURE(OpenRetryTable(keysPath));
    ASSERT_EQ(S_OK, context_->Vtbl->SetMaximumConcurrency(context_, 1));
    auto retryVtbl = reinterpret_cast<TableShim *>(retryTable_)->Vtbl;
    ULONG subsetValues[] = {1, 2};
    PERFECT_HASH_TABLE_CREATE_PARAMETER retryParams[3] = {};
    retryParams[0].Id = TableCreateParameterBestCoverageTypeId;
    retryParams[0].AsBestCoverageType =
        BestCoverageTypeHighestHardwareLocalityScoreId;
    retryParams[1].Id = TableCreateParameterBestCoverageTargetValueId;
    retryParams[1].AsDouble = 1234.5;
    retryParams[2].Id = TableCreateParameterKeysSubsetId;
    retryParams[2].AsKeysSubset.Values = subsetValues;
    // Two reads per probe must fit in a 32-bit line counter.
    retryParams[2].AsKeysSubset.NumberOfValues = 0x80000000u;
    retryParams[2].AsKeysSubset.ValueSizeInBytes = sizeof(ULONG);
    PERFECT_HASH_TABLE_CREATE_PARAMETERS retryParameters = {};
    retryParameters.SizeOfStruct = sizeof(retryParameters);
    retryParameters.NumberOfElements = 3;
    retryParameters.Params = retryParams;
    retryParameters.Flags.HasBestCoverageTargetValue = TRUE;
    PERFECT_HASH_TABLE_CREATE_FLAGS retryFlags = {};
    retryFlags.NoFileIo = TRUE;
    retryFlags.Quiet = TRUE;
    retryFlags.HashAllKeysFirst = TRUE;
    retryFlags.FindBestGraph = TRUE;
    retryFlags.DisableCsvOutputFile = TRUE;
    EXPECT_EQ(
        PH_E_INVALID_TABLE_CREATE_PARAMETERS_FOR_FIND_BEST_GRAPH,
        retryVtbl->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                          PerfectHashHashMultiplyShiftRFunctionId,
                          PerfectHashAndMaskFunctionId, retryKeys_,
                          &retryFlags, &retryParameters));

    retryParams[0].AsBestCoverageType =
        BestCoverageTypeHighestNumberOfEndpointUsedCacheLinesId;
    retryParams[1] = {};
    retryParams[1].Id = TableCreateParameterBestCoverageAttemptsId;
    retryParams[1].AsULongLong = 1;
    retryParameters.NumberOfElements = 2;
    retryParameters.Flags.HasBestCoverageTargetValue = FALSE;
    EXPECT_EQ(
        S_OK,
        retryVtbl->Create(retryTable_, context_, PerfectHashChm01AlgorithmId,
                          PerfectHashHashMultiplyShiftRFunctionId,
                          PerfectHashAndMaskFunctionId, retryKeys_,
                          &retryFlags, &retryParameters));
    EXPECT_EQ(S_OK, retryVtbl->Test(retryTable_, retryKeys_, FALSE));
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
    const auto Csv = parseFirstCsv(bulkOut);
    const auto &headers = Csv.first;
    const auto &row = Csv.second;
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
    const auto Csv = parseFirstCsv(ordinaryOut);
    const auto &headers = Csv.first;
    const auto &row = Csv.second;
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
    hr = TestCreateArgvW(fresh, false, static_cast<ULONG>(argvw.size()),
                         argvw.data(), cmd.data());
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
                 "--NoFileIo",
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
                 "--Silent", "--NoFileIo",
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
                 "--Silent", "--NoFileIo",
                 "--TargetNumberOfSolutions=1", "--MaxAttempts=64",
                 "--Seeds=0,0,0x1c1c", "--Rng=Philox43210",
                 "--RngSeed=0x20261212"}));
  ASSERT_EQ(
      S_OK,
      runCreate({"PerfectHashCreate", msbKeysPath.string(),
                 msbPartial3.string(), "Chm01", "Mulshrolate2RX", "And", "1",
                 "--Silent", "--NoFileIo",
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
                 "--NoFileIo",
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
  // the post-64-attempt 1-in-4 raw RNG fallback solves.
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
                 "--Silent", "--NoFileIo",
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

  // Verify both XorShiftMultiplyRX and MultiplyXorShiftMultiplyRX clamp
  // under-shifted explicit --Seeds and --Seed3Byte1MaskCounts Seed3.Byte1
  // overrides across both 16-bit (Assigned16) and 32-bit
  // (--DoNotTryUseHash16Impl) assignment widths without out-of-bounds writes.
  int xsmIdx = 0;
  for (const char *hashName :
       {"XorShiftMultiplyRX", "MultiplyXorShiftMultiplyRX"}) {
    for (bool force32 : {false, true}) {
      const auto subSeedsOut =
          retryDirectory_ / ("xsm-seeds-" + std::to_string(xsmIdx));
      const auto subMaskOut =
          retryDirectory_ / ("xsm-mask-" + std::to_string(xsmIdx));
      ++xsmIdx;
      ASSERT_TRUE(std::filesystem::create_directory(subSeedsOut));
      ASSERT_TRUE(std::filesystem::create_directory(subMaskOut));

      std::vector<std::string> seedsArgs = {
          "PerfectHashCreate", keysPath.string(), subSeedsOut.string(),
          "Chm01",             hashName,          "And",
          "1",                 "--Silent",        "--NoFileIo",
          "--Seeds=0,0,0x000b0710",
          "--Rng=Philox43210", "--RngSeed=0x20261212"};
      if (force32) {
        seedsArgs.emplace_back("--DoNotTryUseHash16Impl");
      }
      ASSERT_EQ(S_OK, runCreate(seedsArgs));
      {
        const auto [sH, sR] = parseFirstCsv(subSeedsOut);
        ASSERT_EQ(sH.size(), sR.size());
        ASSERT_FALSE(getCol(sH, sR, "Seed3").empty());
        ASSERT_FALSE(getCol(sH, sR, "NumberOfVertices").empty());
        ASSERT_FALSE(getCol(sH, sR, "UsedAssigned16").empty());
        EXPECT_EQ(force32 ? "N" : "Y", getCol(sH, sR, "UsedAssigned16"));
        const uint32_t s3 =
            static_cast<uint32_t>(std::stoul(getCol(sH, sR, "Seed3"), 0, 0));
        const uint32_t numVerts = static_cast<uint32_t>(
            std::stoul(getCol(sH, sR, "NumberOfVertices"), 0, 0));
        uint32_t log2v = 0u;
        while ((1u << log2v) < numVerts) {
          ++log2v;
        }
        EXPECT_EQ(32u - log2v, s3 & 0xFFu);
        EXPECT_EQ(0x07u, (s3 >> 8u) & 0xFFu);
        EXPECT_EQ(0x0bu, (s3 >> 16u) & 0xFFu);
      }

      std::vector<std::string> maskArgs = {
          "PerfectHashCreate",
          keysPath.string(),
          subMaskOut.string(),
          "Chm01",
          hashName,
          "And",
          "1",
          "--Silent",
          "--NoFileIo",
          "--Seed3Byte1MaskCounts=0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,"
          "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0",
          "--Rng=Philox43210",
          "--RngSeed=0x20261212"};
      if (force32) {
        maskArgs.emplace_back("--DoNotTryUseHash16Impl");
      }
      ASSERT_EQ(S_OK, runCreate(maskArgs));
      {
        const auto [wH, wR] = parseFirstCsv(subMaskOut);
        ASSERT_EQ(wH.size(), wR.size());
        ASSERT_FALSE(getCol(wH, wR, "Seed3").empty());
        ASSERT_FALSE(getCol(wH, wR, "NumberOfVertices").empty());
        ASSERT_FALSE(getCol(wH, wR, "UsedAssigned16").empty());
        EXPECT_EQ(force32 ? "N" : "Y", getCol(wH, wR, "UsedAssigned16"));
        const uint32_t s3 =
            static_cast<uint32_t>(std::stoul(getCol(wH, wR, "Seed3"), 0, 0));
        const uint32_t numVerts = static_cast<uint32_t>(
            std::stoul(getCol(wH, wR, "NumberOfVertices"), 0, 0));
        uint32_t log2v = 0u;
        while ((1u << log2v) < numVerts) {
          ++log2v;
        }
        EXPECT_EQ(32u - log2v, s3 & 0xFFu);
        EXPECT_NE(0u, (s3 >> 8u) & 31u);
        EXPECT_NE(0u, (s3 >> 16u) & 31u);
      }
    }
  }
}

TEST(PerfectHashPcoreSelectTests,
     WindowsSelectsFastestClassAndHandlesFastestCoreExclusion) {
  EXPECT_EQ(nullptr, PhSelectBestWindowsPcore(nullptr, 0));

  // Mirror the GB10 / N1X Windows 11 ARM64 20-core CPU-set layout:
  //   LP 0..4   : Cortex-A725 E-cores (Efficiency=0, Scheduling=1)
  //   LP 5..9   : Cortex-X925 P-cores (Efficiency=1, Scheduling=5)
  //   LP 10..14 : Cortex-A725 E-cores (Efficiency=0, Scheduling=1; LP=12 boosted to 2)
  //   LP 15..18 : Cortex-X925 P-cores (Efficiency=1, Scheduling=5)
  //   LP 19     : Cortex-X925 prime P-core (Efficiency=1, Scheduling=6)
  // Append a trailing higher-FlatIndex E-core (FlatIndex=20, Group=1) so a
  // reversed efficiency/scheduling comparator or pure index tie-break fails.
  std::vector<PH_WIN_PERMITTED_CPU> all_cores;
  for (uint32_t lp = 0; lp < 20; ++lp) {
    const bool is_pcore = (lp >= 5 && lp <= 9) || (lp >= 15 && lp <= 19);
    const uint8_t eff = is_pcore ? 1u : 0u;
    const uint8_t sched =
        (lp == 19) ? 6u : (is_pcore ? 5u : (lp == 12 ? 2u : 1u));
    all_cores.push_back(
        {lp, 0u, static_cast<uint8_t>(lp), eff, sched});
  }
  all_cores.push_back({20u, 1u, 0u, 0u, 4u});

  const PH_WIN_PERMITTED_CPU *full_win =
      PhSelectBestWindowsPcore(all_cores.data(), all_cores.size());
  ASSERT_NE(nullptr, full_win);
  EXPECT_EQ(19u, full_win->FlatIndex);
  EXPECT_EQ(1u, full_win->Efficiency);
  EXPECT_EQ(6u, full_win->Scheduling);

  // Exclude the fastest CPU (LP=19): must pick runner-up P-core LP=18, not the
  // higher-FlatIndex E-core at FlatIndex=20.
  std::vector<PH_WIN_PERMITTED_CPU> without_fastest;
  for (const auto &c : all_cores) {
    if (c.FlatIndex != 19u) {
      without_fastest.push_back(c);
    }
  }
  const PH_WIN_PERMITTED_CPU *runner_up = PhSelectBestWindowsPcore(
      without_fastest.data(), without_fastest.size());
  ASSERT_NE(nullptr, runner_up);
  EXPECT_EQ(18u, runner_up->FlatIndex);
  EXPECT_EQ(1u, runner_up->Efficiency);
  EXPECT_EQ(5u, runner_up->Scheduling);

  // Exclude the entire upper P-core cluster (LP 15..19): must pick LP=9
  // (Efficiency=1) despite E-cores LP 10..14 and FlatIndex=20 having higher
  // FlatIndex values.
  std::vector<PH_WIN_PERMITTED_CPU> lower_pcluster_only;
  for (const auto &c : all_cores) {
    if (c.FlatIndex < 15u || c.FlatIndex == 20u) {
      lower_pcluster_only.push_back(c);
    }
  }
  const PH_WIN_PERMITTED_CPU *lower_p_win = PhSelectBestWindowsPcore(
      lower_pcluster_only.data(), lower_pcluster_only.size());
  ASSERT_NE(nullptr, lower_p_win);
  EXPECT_EQ(9u, lower_p_win->FlatIndex);
  EXPECT_EQ(1u, lower_p_win->Efficiency);

  // Exclude every Efficiency=1 P-core: must pick highest SchedulingClass among
  // remaining E-cores (FlatIndex=20 in Group=1 with Scheduling=4, then LP=12
  // with Scheduling=2 when Group=1 is also excluded).
  std::vector<PH_WIN_PERMITTED_CPU> ecores_multi_group;
  std::vector<PH_WIN_PERMITTED_CPU> ecores_group0;
  for (const auto &c : all_cores) {
    if (c.Efficiency == 0u) {
      ecores_multi_group.push_back(c);
      if (c.Group == 0u) {
        ecores_group0.push_back(c);
      }
    }
  }
  const PH_WIN_PERMITTED_CPU *best_ecore_mg = PhSelectBestWindowsPcore(
      ecores_multi_group.data(), ecores_multi_group.size());
  ASSERT_NE(nullptr, best_ecore_mg);
  EXPECT_EQ(20u, best_ecore_mg->FlatIndex);
  EXPECT_EQ(1u, best_ecore_mg->Group);

  const PH_WIN_PERMITTED_CPU *best_ecore_g0 =
      PhSelectBestWindowsPcore(ecores_group0.data(), ecores_group0.size());
  ASSERT_NE(nullptr, best_ecore_g0);
  EXPECT_EQ(12u, best_ecore_g0->FlatIndex);
}

TEST(PerfectHashPcoreSelectTests,
     LinuxSelectsFastestClassAndHandlesFastestCoreExclusion) {
  EXPECT_EQ(nullptr, PhSelectBestLinuxPcore(nullptr, 0, 1, 1, 1));

  // Mixed 3-tier hybrid topology where low-power and E-cores have higher CPU
  // numbers than P-cores, ensuring TypeTier/Capacity/MaxFreq/HighestPerf
  // dominate CPU index tie-breaking.
  const std::vector<PH_LINUX_PCORE_CANDIDATE> hybrid = {
      {0, 0, 256u, 1800000u, 80u},
      {2, 3, 1024u, 3900000u, 220u},
      {3, 3, 1024u, 4004000u, 255u},
      {18, 1, 512u, 2808000u, 140u},
      {19, 1, 512u, 2808000u, 160u},
      {23, 0, 256u, 1800000u, 90u},
  };

  const PH_LINUX_PCORE_CANDIDATE *win_all =
      PhSelectBestLinuxPcore(hybrid.data(), hybrid.size(), 1, 1, 1);
  ASSERT_NE(nullptr, win_all);
  EXPECT_EQ(3, win_all->Cpu);

  // Exclude fastest P-core (Cpu=3): must select runner-up P-core (Cpu=2), not
  // higher-indexed E-cores (Cpu=18, 19) or low-power core (Cpu=23).
  std::vector<PH_LINUX_PCORE_CANDIDATE> without_cpu3;
  for (const auto &c : hybrid) {
    if (c.Cpu != 3) {
      without_cpu3.push_back(c);
    }
  }
  const PH_LINUX_PCORE_CANDIDATE *win_no_cpu3 = PhSelectBestLinuxPcore(
      without_cpu3.data(), without_cpu3.size(), 1, 1, 1);
  ASSERT_NE(nullptr, win_no_cpu3);
  EXPECT_EQ(2, win_no_cpu3->Cpu);

  // Exclude all TypeTier=3 P-cores: must select highest-CPPC E-core (Cpu=19)
  // over Cpu=18 and higher-indexed TypeTier=0 low-power core (Cpu=23).
  std::vector<PH_LINUX_PCORE_CANDIDATE> without_pcores;
  for (const auto &c : hybrid) {
    if (c.TypeTier < 3) {
      without_pcores.push_back(c);
    }
  }
  const PH_LINUX_PCORE_CANDIDATE *win_ecore = PhSelectBestLinuxPcore(
      without_pcores.data(), without_pcores.size(), 1, 1, 1);
  ASSERT_NE(nullptr, win_ecore);
  EXPECT_EQ(19, win_ecore->Cpu);

  // ARM big.LITTLE without PMU TypeTier (TypeTier=0 everywhere), with P-cores
  // at lower indices (0..3) and E-cores at higher indices (4..7), plus partial
  // cpu_capacity availability (AllHaveCapacity=0) so MaxFreq must decide.
  const std::vector<PH_LINUX_PCORE_CANDIDATE> arm_freq_only = {
      {0, 0, 0u, 3900000u, 0u},
      {1, 0, 0u, 4004000u, 0u},
      {4, 0, 9999u, 2808000u, 0u},
      {7, 0, 9999u, 2808000u, 0u},
  };
  const PH_LINUX_PCORE_CANDIDATE *arm_best = PhSelectBestLinuxPcore(
      arm_freq_only.data(), arm_freq_only.size(), 0, 1, 0);
  ASSERT_NE(nullptr, arm_best);
  EXPECT_EQ(1, arm_best->Cpu);

  const std::vector<PH_LINUX_PCORE_CANDIDATE> arm_excl_best = {
      arm_freq_only[0],
      arm_freq_only[2],
      arm_freq_only[3],
  };
  const PH_LINUX_PCORE_CANDIDATE *arm_runner_up = PhSelectBestLinuxPcore(
      arm_excl_best.data(), arm_excl_best.size(), 0, 1, 0);
  ASSERT_NE(nullptr, arm_runner_up);
  EXPECT_EQ(0, arm_runner_up->Cpu);
}

#ifdef PH_WINDOWS
TEST(PerfectHashCliQosTests,
     TransitionsDefaultToHighQosRespectsKeepEnvAndExplicitEcoQos) {
  HMODULE kernel_mod = GetModuleHandleW(L"kernel32.dll");
  if (!kernel_mod) {
    kernel_mod = GetModuleHandleW(L"KernelBase.dll");
  }
  ASSERT_NE(nullptr, kernel_mod);

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4191)
#endif
  auto get_proc_info = reinterpret_cast<PPH_CLI_GET_PROCESS_INFORMATION>(
      GetProcAddress(kernel_mod, "GetProcessInformation"));
  auto set_proc_info = reinterpret_cast<PPH_CLI_SET_PROCESS_INFORMATION>(
      GetProcAddress(kernel_mod, "SetProcessInformation"));
#ifdef _MSC_VER
#pragma warning(pop)
#endif

  if (!get_proc_info || !set_proc_info) {
    GTEST_SKIP() << "ProcessPowerThrottling APIs unavailable on this Windows";
  }

  PH_CLI_POWER_THROTTLING_STATE cap_probe{};
  cap_probe.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
  if (!get_proc_info(GetCurrentProcess(),
                     PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                     &cap_probe,
                     static_cast<DWORD>(sizeof(cap_probe)))) {
    const DWORD probe_err = GetLastError();
    if (probe_err == ERROR_INVALID_PARAMETER ||
        probe_err == ERROR_NOT_SUPPORTED) {
      GTEST_SKIP() << "ProcessPowerThrottling class unsupported (" << probe_err
                   << ")";
    }
    FAIL() << "Unexpected GetProcessInformation(ProcessPowerThrottling) error: "
           << probe_err;
  }

  WCHAR child_mode[32] = {};
  const DWORD mode_len = GetEnvironmentVariableW(
      L"PH_TEST_CLI_QOS_CHILD_MODE", child_mode, ARRAYSIZE(child_mode));
  if (mode_len > 0 && mode_len < ARRAYSIZE(child_mode)) {
    const std::wstring mode(child_mode, mode_len);
    PH_CLI_POWER_THROTTLING_STATE init_state{};
    init_state.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    if (mode == L"explicit_eco") {
      init_state.ControlMask = PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
      init_state.StateMask = PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    } else {
      init_state.ControlMask = 0u;
      init_state.StateMask = 0u;
    }
    ASSERT_NE(FALSE,
              set_proc_info(GetCurrentProcess(),
                            PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                            &init_state,
                            static_cast<DWORD>(sizeof(init_state))));

    PH_CLI_POWER_THROTTLING_STATE before_state{};
    before_state.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    ASSERT_NE(FALSE,
              get_proc_info(GetCurrentProcess(),
                            PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                            &before_state,
                            static_cast<DWORD>(sizeof(before_state))));
    if (mode == L"explicit_eco") {
      ASSERT_NE(0u,
                before_state.ControlMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
      ASSERT_NE(0u,
                before_state.StateMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
    } else {
      ASSERT_EQ(0u,
                before_state.ControlMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
      ASSERT_EQ(0u,
                before_state.StateMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
    }

    if (mode == L"keep_env") {
      ASSERT_NE(FALSE, SetEnvironmentVariableW(L"PERFECT_HASH_KEEP_OS_QOS", L"1"));
    } else if (mode == L"keep_zero") {
      ASSERT_NE(FALSE, SetEnvironmentVariableW(L"PERFECT_HASH_KEEP_OS_QOS", L"0"));
    } else {
      (void)SetEnvironmentVariableW(L"PERFECT_HASH_KEEP_OS_QOS", nullptr);
    }

    PhEnableCliExecutionSpeedHighQos();

    PH_CLI_POWER_THROTTLING_STATE after_state{};
    after_state.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    ASSERT_NE(FALSE,
              get_proc_info(GetCurrentProcess(),
                            PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                            &after_state,
                            static_cast<DWORD>(sizeof(after_state))));

    if (mode == L"default" || mode == L"keep_zero") {
      EXPECT_NE(0u,
                after_state.ControlMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
      EXPECT_EQ(0u,
                after_state.StateMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
    } else if (mode == L"keep_env") {
      EXPECT_EQ(0u,
                after_state.ControlMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
      EXPECT_EQ(0u,
                after_state.StateMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
    } else if (mode == L"explicit_eco") {
      EXPECT_NE(0u,
                after_state.ControlMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
      EXPECT_NE(0u,
                after_state.StateMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
    } else {
      FAIL() << "Unknown PH_TEST_CLI_QOS_CHILD_MODE";
    }
    return;
  }

  std::vector<WCHAR> self_path_buf(MAX_PATH, L'\0');
  DWORD path_len = 0u;
  while (true) {
    SetLastError(ERROR_SUCCESS);
    path_len = GetModuleFileNameW(nullptr,
                                  self_path_buf.data(),
                                  static_cast<DWORD>(self_path_buf.size()));
    ASSERT_GT(path_len, 0u) << "GetLastError=" << GetLastError();
    if (path_len < self_path_buf.size()) {
      break;
    }
    ASSERT_LT(self_path_buf.size(), 32768u)
        << "Executable path exceeded Win32 extended path limit";
    self_path_buf.assign(self_path_buf.size() * 2u, L'\0');
  }
  const std::wstring self_path(self_path_buf.data(), path_len);

  for (const wchar_t *submode :
       {L"default", L"keep_zero", L"keep_env", L"explicit_eco"}) {
    ASSERT_NE(FALSE,
              SetEnvironmentVariableW(L"PH_TEST_CLI_QOS_CHILD_MODE", submode));
    std::wstring cmd =
        L"\"" + self_path +
        L"\" --gtest_filter=PerfectHashCliQosTests."
        L"TransitionsDefaultToHighQosRespectsKeepEnvAndExplicitEcoQos";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    const BOOL created = CreateProcessW(self_path.c_str(),
                                        cmd.data(),
                                        nullptr,
                                        nullptr,
                                        FALSE,
                                        0,
                                        nullptr,
                                        nullptr,
                                        &si,
                                        &pi);
    (void)SetEnvironmentVariableW(L"PH_TEST_CLI_QOS_CHILD_MODE", nullptr);
    ASSERT_NE(FALSE, created);
    const DWORD wait_rc = WaitForSingleObject(pi.hProcess, 30000u);
    if (wait_rc != WAIT_OBJECT_0) {
      (void)TerminateProcess(pi.hProcess, 1u);
      (void)WaitForSingleObject(pi.hProcess, 5000u);
    }
    DWORD exit_code = 1u;
    const BOOL got_code = GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    ASSERT_EQ(WAIT_OBJECT_0, wait_rc);
    ASSERT_NE(FALSE, got_code);
    EXPECT_EQ(0u, exit_code);
  }

#if defined(PERFECTHASH_TEST_CREATE_EXE) && \
    defined(PERFECTHASH_TEST_BULK_CREATE_EXE)
  struct ScopedKeepQosEnvRestore {
    bool had_prev = false;
    std::wstring prev_val;
    ScopedKeepQosEnvRestore() {
      WCHAR buf[64] = {};
      SetLastError(ERROR_SUCCESS);
      const DWORD n = GetEnvironmentVariableW(
          L"PERFECT_HASH_KEEP_OS_QOS", buf, ARRAYSIZE(buf));
      if (n == 0) {
        if (GetLastError() != ERROR_ENVVAR_NOT_FOUND) {
          had_prev = true;
          prev_val.clear();
        }
      } else if (n < ARRAYSIZE(buf)) {
        had_prev = true;
        prev_val.assign(buf, n);
      } else {
        std::vector<WCHAR> dyn(n, L'\0');
        SetLastError(ERROR_SUCCESS);
        const DWORD n2 = GetEnvironmentVariableW(
            L"PERFECT_HASH_KEEP_OS_QOS",
            dyn.data(),
            static_cast<DWORD>(dyn.size()));
        if (n2 == 0) {
          if (GetLastError() != ERROR_ENVVAR_NOT_FOUND) {
            had_prev = true;
            prev_val.clear();
          }
        } else if (n2 < dyn.size()) {
          had_prev = true;
          prev_val.assign(dyn.data(), n2);
        }
      }
    }
    ~ScopedKeepQosEnvRestore() {
      (void)SetEnvironmentVariableW(
          L"PERFECT_HASH_KEEP_OS_QOS",
          had_prev ? prev_val.c_str() : nullptr);
    }
  } restore_keep_qos;

  const std::filesystem::path temp_root =
      std::filesystem::temp_directory_path() /
      ("ph_cli_qos_" + std::to_string(GetCurrentProcessId()) + "_" +
       std::to_string(GetTickCount64()));
  struct ScopedTempDirCleanup {
    std::filesystem::path dir;
    ~ScopedTempDirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } temp_cleanup{temp_root};

  const std::filesystem::path keys_dir = temp_root / "keys";
  std::filesystem::create_directories(keys_dir);
  const std::filesystem::path keys_file = keys_dir / "Test.keys";
  {
    const uint32_t sample_keys[4] = {1u, 3u, 5u, 7u};
    std::ofstream kf(keys_file, std::ios::binary);
    ASSERT_TRUE(kf.is_open());
    kf.write(reinterpret_cast<const char *>(sample_keys), sizeof(sample_keys));
    ASSERT_TRUE(kf.good());
  }

  struct CliTarget {
    const char *label;
    std::filesystem::path exe_path;
    std::filesystem::path source_path;
  };
  const CliTarget cli_targets[] = {
      {"PerfectHashCreate",
       std::filesystem::path(PERFECTHASH_TEST_CREATE_EXE),
       keys_file},
      {"PerfectHashBulkCreate",
       std::filesystem::path(PERFECTHASH_TEST_BULK_CREATE_EXE),
       keys_dir},
  };

  struct CliQosCase {
    const char *name;
    const wchar_t *keep_env;
    bool preset_eco;
    DWORD want_ctrl;
    DWORD want_state;
  };
  const CliQosCase cli_cases[] = {
      {"default", nullptr, false,
       PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0u},
      {"keep_zero", L"0", false,
       PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0u},
      {"keep_env", L"1", false, 0u, 0u},
      {"explicit_eco", nullptr, true,
       PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
       PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED},
  };

  for (const CliTarget &target : cli_targets) {
    ASSERT_TRUE(std::filesystem::exists(target.exe_path))
        << "Missing CLI binary: " << target.exe_path.string();
    for (const CliQosCase &qcase : cli_cases) {
      SCOPED_TRACE(std::string(target.label) + "/" + qcase.name);
      const std::filesystem::path out_dir =
          temp_root / (std::string(target.label) + "_" + qcase.name);
      std::filesystem::create_directories(out_dir);

      if (qcase.keep_env != nullptr) {
        ASSERT_NE(FALSE,
                  SetEnvironmentVariableW(L"PERFECT_HASH_KEEP_OS_QOS",
                                          qcase.keep_env));
      } else {
        (void)SetEnvironmentVariableW(L"PERFECT_HASH_KEEP_OS_QOS", nullptr);
      }

      // Colliding seeds (1, 1, 0x1010) keep the CLI alive inside the solve
      // loop after Prepare*CsvFile opens its report in out_dir, allowing the
      // parent to read ProcessPowerThrottling while the child is still live
      // (Windows 11 24H2 clears EPROCESS power state during process exit).
      std::wstring cli_cmd =
          L"\"" + target.exe_path.wstring() + L"\" \"" +
          target.source_path.wstring() + L"\" \"" + out_dir.wstring() +
          L"\" Chm01 MultiplyShiftR And 1 --NoFileIo --Quiet "
          L"--DoNotTryUseHash16Impl --Seeds=1,1,0x1010 "
          L"--MaxSolveTimeInSeconds=15";
      STARTUPINFOW si{};
      si.cb = sizeof(si);
      PROCESS_INFORMATION pi{};
      const BOOL created =
          CreateProcessW(target.exe_path.wstring().c_str(),
                         cli_cmd.data(),
                         nullptr,
                         nullptr,
                         FALSE,
                         CREATE_SUSPENDED | CREATE_NO_WINDOW,
                         nullptr,
                         nullptr,
                         &si,
                         &pi);
      ASSERT_NE(FALSE, created) << "GetLastError=" << GetLastError();

      auto cleanup_proc = [&]() {
        (void)TerminateProcess(pi.hProcess, 0u);
        (void)WaitForSingleObject(pi.hProcess, 5000u);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
      };

      PH_CLI_POWER_THROTTLING_STATE init_state{};
      init_state.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
      if (qcase.preset_eco) {
        init_state.ControlMask =
            PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        init_state.StateMask =
            PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
      }
      if (!set_proc_info(pi.hProcess,
                         PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                         &init_state,
                         static_cast<DWORD>(sizeof(init_state)))) {
        const DWORD err = GetLastError();
        cleanup_proc();
        FAIL() << "SetProcessInformation(suspended CLI) failed: " << err;
      }

      PH_CLI_POWER_THROTTLING_STATE pre_state{};
      pre_state.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
      if (!get_proc_info(pi.hProcess,
                         PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                         &pre_state,
                         static_cast<DWORD>(sizeof(pre_state)))) {
        const DWORD err = GetLastError();
        cleanup_proc();
        FAIL() << "GetProcessInformation(pre CLI) failed: " << err;
      }
      const DWORD exp_pre =
          qcase.preset_eco ? PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED
                           : 0u;
      if ((pre_state.ControlMask &
           PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED) != exp_pre ||
          (pre_state.StateMask &
           PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED) != exp_pre) {
        cleanup_proc();
        FAIL() << "Unexpected pre-resume CLI ProcessPowerThrottling masks";
      }

      if (ResumeThread(pi.hThread) == static_cast<DWORD>(-1)) {
        const DWORD err = GetLastError();
        cleanup_proc();
        FAIL() << "ResumeThread(CLI) failed: " << err;
      }

      bool csv_opened = false;
      const ULONGLONG deadline = GetTickCount64() + 12000ULL;
      while (GetTickCount64() < deadline) {
        std::error_code ec;
        for (const auto &entry :
             std::filesystem::directory_iterator(out_dir, ec)) {
          if (entry.path().extension() == ".csv") {
            csv_opened = true;
            break;
          }
        }
        if (csv_opened) {
          break;
        }
        if (WaitForSingleObject(pi.hProcess, 5u) != WAIT_TIMEOUT) {
          break;
        }
      }

      const DWORD alive_before = WaitForSingleObject(pi.hProcess, 0u);
      PH_CLI_POWER_THROTTLING_STATE live_state{};
      live_state.Version = PH_CLI_PROCESS_POWER_THROTTLING_CURRENT_VERSION;
      const BOOL got_live =
          get_proc_info(pi.hProcess,
                        PH_CLI_PROCESS_POWER_THROTTLING_INFO_CLASS,
                        &live_state,
                        static_cast<DWORD>(sizeof(live_state)));
      const DWORD live_err = got_live ? 0u : GetLastError();
      const DWORD alive_after = WaitForSingleObject(pi.hProcess, 0u);
      cleanup_proc();

      ASSERT_TRUE(csv_opened) << "CLI did not open its CSV report before exit";
      ASSERT_EQ(WAIT_TIMEOUT, alive_before)
          << "CLI exited before live ProcessPowerThrottling query";
      ASSERT_NE(FALSE, got_live) << "GetLastError=" << live_err;
      ASSERT_EQ(WAIT_TIMEOUT, alive_after)
          << "CLI exited during live ProcessPowerThrottling query";
      EXPECT_EQ(qcase.want_ctrl,
                live_state.ControlMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
      EXPECT_EQ(qcase.want_state,
                live_state.StateMask &
                    PH_CLI_PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
    }
  }
#endif
}
#endif

} // namespace

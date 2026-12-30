/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    NativeTableSafety.cpp

Abstract:

    Exercise persisted FastRange metadata and COM value-slot bounds.

--*/

#include <gtest/gtest.h>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#ifndef EXTERN_C_BEGIN
#define EXTERN_C_BEGIN extern "C" {
#define EXTERN_C_END }
#endif

EXTERN_C_BEGIN
#include "PerfectHash/stdafx.h"
extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;
extern HRESULT PerfectHashDllCanUnloadNow(VOID);
EXTERN_C_END

namespace {

constexpr ULONG Capacity = 256;

static
UNICODE_STRING
PathString(
    std::wstring &Name
    )
{
    UNICODE_STRING Path = {};

    Path.Buffer = Name.data();
    Path.Length = static_cast<USHORT>(Name.size() * sizeof(WCHAR));
    Path.MaximumLength = Path.Length + sizeof(WCHAR);
    return Path;
}

template<typename T>
void
WriteFileContents(
    const std::filesystem::path &Path,
    const T &Data
    )
{
    std::ofstream File(Path, std::ios::binary);

    File.write(reinterpret_cast<const char *>(&Data), sizeof(Data));
    File.close();
    ASSERT_TRUE(File.good()) << Path;
}

class NativeTableSafety : public ::testing::TestWithParam<bool> {
protected:
    std::filesystem::path Directory;
    std::filesystem::path TablePath;
    std::filesystem::path InfoPath;
    TABLE_INFO_ON_DISK Info = {};
    PICLASSFACTORY Factory = nullptr;
    PPERFECT_HASH_TABLE Table = nullptr;
    PPERFECT_HASH_KEYS Keys = nullptr;

    template<typename T>
    void WriteAssignments(bool Corrupt)
    {
        std::array<T, Capacity> Data = {};

        //
        // Keys 1 and 2 visit (1,128) and (2,128). Modular sums -1 + 1
        // and 0 + 1 produce slots 0 and 1. Nonmember 0x02000000 visits
        // (1,129), producing the maximum unsigned slot in either width.
        //

        Data[1] = static_cast<T>(-1);
        Data[128] = 1;
        if (Corrupt) {
            Data.fill(8192);
        }
        WriteFileContents(TablePath, Data);
    }

    void SetUp() override
    {
        const ULONG Members[] = { 1, 2 };
        auto Pattern = (std::filesystem::temp_directory_path() /
                        "ph-table-XXXXXX").string();
        std::wstring Name;
        UNICODE_STRING Path;

        ASSERT_NE(nullptr, mkdtemp(Pattern.data()));
        Directory = Pattern;
        TablePath = Directory / "Sample.pht1";
        InfoPath = TablePath.string() + ":Info";
        ASSERT_NO_FATAL_FAILURE(WriteFileContents(Directory / "Sample.keys",
                                                  Members));
        Info.Magic.LowPart = TABLE_INFO_ON_DISK_MAGIC_LOWPART;
        Info.Magic.HighPart = TABLE_INFO_ON_DISK_MAGIC_HIGHPART;
        Info.SizeOfStruct = sizeof(Info);
        Info.Flags.UsingAssigned16 = GetParam();
        Info.Flags.UsingFastRange = TRUE;
        Info.Flags.UsingBipartite = TRUE;
        Info.Flags.CuratedHashSetV2 = TRUE;
        Info.AlgorithmId = PerfectHashChm01AlgorithmId;
        Info.HashFunctionId = PerfectHashHashMultiplyShiftRXFunctionId;
        Info.MaskFunctionId = PerfectHashAndMaskFunctionId;
        Info.KeySizeInBytes = Info.OriginalKeySizeInBytes = sizeof(ULONG);
        Info.TableDataArrayType = GetParam() ? ShortType : LongType;
        Info.NumberOfKeys.QuadPart = Info.NumberOfEdges = Info.IndexSize = 2;
        Info.NumberOfTableElements.QuadPart = Info.HashSize = Capacity;
        Info.Bank1Elements = Info.Bank2Elements = Capacity / 2;
        Info.IndexMask = GetParam() ? UINT16_MAX : UINT32_MAX;
        Info.NumberOfSeeds = 3;
        Info.Seed1 = 0x02000001;
        Info.Seed2 = 1;
        Info.AssignedElementSizeInBytes = GetParam() ? 2 : 4;
        ASSERT_NO_FATAL_FAILURE(WriteFileContents(InfoPath, Info));
        if (GetParam()) {
            ASSERT_NO_FATAL_FAILURE(WriteAssignments<USHORT>(false));
        } else {
            ASSERT_NO_FATAL_FAILURE(WriteAssignments<ULONG>(false));
        }

        ASSERT_EQ(S_OK, PerfectHashDllGetClassObject(
            &CLSID_PERFECT_HASH, &IID_PERFECT_HASH_ICLASSFACTORY,
            PPV(&Factory)));
        ASSERT_EQ(S_OK, Factory->Vtbl->CreateInstance(
            Factory, nullptr, &IID_PERFECT_HASH_TABLE, PPV(&Table)));
        ASSERT_EQ(S_OK, Factory->Vtbl->CreateInstance(
            Factory, nullptr, &IID_PERFECT_HASH_KEYS, PPV(&Keys)));
        Name = (Directory / "Sample.keys").wstring();
        Path = PathString(Name);
        ASSERT_EQ(S_OK, Keys->Vtbl->Load(Keys, nullptr, &Path, sizeof(ULONG)));
    }

    void TearDown() override
    {
        RELEASE(Table);
        RELEASE(Keys);
        RELEASE(Factory);
        EXPECT_EQ(S_OK, PerfectHashDllCanUnloadNow());
        if (!Directory.empty()) {
            std::filesystem::remove_all(Directory);
        }
    }

    HRESULT Load()
    {
        auto Name = TablePath.wstring();
        auto Path = PathString(Name);

        return Table->Vtbl->Load(Table, nullptr, &Path, nullptr);
    }

    void CheckValueAccessFails(ULONG Key)
    {
        ULONG Value = 42;

        EXPECT_TRUE(FAILED(Table->Vtbl->Lookup(Table, Key, &Value)));
        EXPECT_EQ(0u, Value);
        Value = 42;
        EXPECT_TRUE(FAILED(Table->Vtbl->Insert(Table, Key, 7, &Value)));
        EXPECT_EQ(0u, Value);
        Value = 42;
        EXPECT_TRUE(FAILED(Table->Vtbl->Delete(Table, Key, &Value)));
        EXPECT_EQ(0u, Value);
        EXPECT_TRUE(FAILED(Table->Vtbl->Insert(Table, Key, 7, nullptr)));
        EXPECT_TRUE(FAILED(Table->Vtbl->Delete(Table, Key, nullptr)));
    }
};

TEST_P(NativeTableSafety, MissingFilesReleaseComponents)
{
    ASSERT_TRUE(std::filesystem::remove(InfoPath));
    EXPECT_EQ(PH_E_SYSTEM_CALL_FAILED, Load());
    ASSERT_NO_FATAL_FAILURE(WriteFileContents(InfoPath, Info));
    ASSERT_TRUE(std::filesystem::remove(TablePath));
    EXPECT_EQ(PH_E_SYSTEM_CALL_FAILED, Load());
    EXPECT_EQ(PH_E_SYSTEM_CALL_FAILED, Load());
}

TEST_P(NativeTableSafety, RejectInconsistentMetadataAndRetry)
{
    auto Bad = Info;
    auto Check = [&](HRESULT Expected = PH_E_INVARIANT_CHECK_FAILED) {
        ASSERT_NO_FATAL_FAILURE(WriteFileContents(InfoPath, Bad));
        EXPECT_EQ(Expected, Load());
        Bad = Info;
    };

    Bad.SizeOfStruct++;
    Check(PH_E_INVALID_INFO_HEADER_SIZE);
    Bad.NumberOfTableElements.QuadPart = 0;
    Check(PH_E_NUM_TABLE_ELEMENTS_IS_ZERO);
    Bad.NumberOfTableElements.QuadPart = 1;
    Check(PH_E_NUM_KEYS_EXCEEDS_NUM_TABLE_ELEMENTS);
    Bad.Flags.UsingBipartite = FALSE;
    Check();
    Bad.Bank2Elements++;
    Check();
    Bad.HashShift = 1;
    Check();
    Bad.IndexShift = 1;
    Check();
    Bad.HashFold = 1;
    Check();
    Bad.IndexFold = 1;
    Check();
    Bad.AssignedElementSizeInBytes = GetParam() ? 4 : 2;
    Check();

    ASSERT_NO_FATAL_FAILURE(WriteFileContents(InfoPath, Info));
    ASSERT_EQ(S_OK, Load());
    EXPECT_EQ(S_OK, Table->Vtbl->Test(Table, Keys, FALSE));
}

TEST_P(NativeTableSafety, RejectTruncatedAndOversizedData)
{
    const auto Size = std::filesystem::file_size(TablePath);

    std::filesystem::resize_file(TablePath, Size - 1);
    EXPECT_EQ(PH_E_EXPECTED_EOF_ACTUAL_EOF_MISMATCH, Load());
    std::filesystem::resize_file(TablePath, Size + 1);
    EXPECT_EQ(PH_E_EXPECTED_EOF_ACTUAL_EOF_MISMATCH, Load());
}

TEST_P(NativeTableSafety, NonmemberCannotUseWrappedSlot)
{
    constexpr ULONG Key = 0x02000000;
    ULONG Index = 42;

    ASSERT_EQ(S_OK, Load());
    ASSERT_EQ(S_OK, Table->Vtbl->Index(Table, 1, &Index));
    EXPECT_EQ(0u, Index);
    ASSERT_EQ(S_OK, Table->Vtbl->Index(Table, 2, &Index));
    EXPECT_EQ(1u, Index);
    ASSERT_TRUE(FAILED(Table->Vtbl->Index(Table, Key, &Index)));
    EXPECT_EQ(0u, Index);
    CheckValueAccessFails(Key);
    EXPECT_EQ(S_OK, Table->Vtbl->Test(Table, Keys, FALSE));
}

TEST_P(NativeTableSafety, CorruptAssignmentsCannotAddressValues)
{
    ULONG Index = 42;

    if (GetParam()) {
        ASSERT_NO_FATAL_FAILURE(WriteAssignments<USHORT>(true));
    } else {
        ASSERT_NO_FATAL_FAILURE(WriteAssignments<ULONG>(true));
    }
    ASSERT_EQ(S_OK, Load());
    ASSERT_TRUE(FAILED(Table->Vtbl->Index(Table, 1, &Index)));
    EXPECT_EQ(0u, Index);
    CheckValueAccessFails(1);
    EXPECT_TRUE(FAILED(Table->Vtbl->Test(Table, Keys, FALSE)));
}

TEST_P(NativeTableSafety, RejectOnePastEndEvenWhenIndexSucceeds)
{
    ASSERT_EQ(S_OK, Load());
    //
    // Test exercises the first key through the value APIs. Rejecting
    // only the second key reaches the separate bitmap verification loop.
    //

    Table->Vtbl->Index = [](PPERFECT_HASH_TABLE, ULONG Key, PULONG Index) {
        *Index = (Key == 1 ? 0 : Capacity);
        return S_OK;
    };
    CheckValueAccessFails(2);
    EXPECT_EQ(PH_E_INVALID_TABLE, Table->Vtbl->Test(Table, Keys, FALSE));
}

INSTANTIATE_TEST_SUITE_P(AssignedWidths, NativeTableSafety, ::testing::Bool());

} // namespace

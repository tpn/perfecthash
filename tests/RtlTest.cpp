/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    RtlTest.cpp

Abstract:

    Exercise the RTL initialized by the online JIT.

--*/

#include <gtest/gtest.h>
#include <string>
#include <PerfectHash/PerfectHashOnlineJit.h>

#ifndef EXTERN_C_BEGIN
#define EXTERN_C_BEGIN extern "C" {
#define EXTERN_C_END }
#endif

EXTERN_C_BEGIN
#include "PerfectHash/stdafx.h"
#include "PerfectHash/PerfectHashOnlineJitPrivate.h"
EXTERN_C_END

namespace {

class RtlTest : public ::testing::Test {
protected:
    PH_ONLINE_JIT_CONTEXT *Context = nullptr;
    PRTL Rtl = nullptr;

    void SetUp() override
    {
        ASSERT_EQ(S_OK, PhOnlineJitOpen(&Context));
        ASSERT_NE(nullptr, Context);
        ASSERT_NE(nullptr, Context->Online);
        Rtl = Context->Online->Rtl;
        ASSERT_NE(nullptr, Rtl);
        ASSERT_NE(nullptr, Rtl->RtlUnicodeStringToInt64);
    }

    void TearDown() override
    {
        PhOnlineJitClose(Context);
    }
};

TEST_F(RtlTest, InitializesUserModeFunctions)
{
#if defined(_M_X64) || defined(__x86_64__)
    const auto &Brand = Rtl->CpuFeatures.Brand;

    ASSERT_GT(Brand.MaximumLength, 48);
    ASSERT_LE(Brand.Length, 48);
    EXPECT_EQ('\0', Brand.Buffer[Brand.Length]);
#endif
#ifdef PH_WINDOWS
    EXPECT_EQ(3u, Rtl->NumberOfModules);
    EXPECT_EQ(GetModuleHandleW(L"ntdll.dll"), Rtl->NtdllModule);
    EXPECT_EQ(GetModuleHandleW(L"advapi32.dll"), Rtl->Advapi32Module);
    EXPECT_EQ(GetModuleHandleW(L"crypt32.dll"), Rtl->Crypt32Module);
#define CHECK_EXPORT(Upper, Name) EXPECT_NE(nullptr, Rtl->Name);
    RTL_FUNCTION_TABLE_ENTRY(CHECK_EXPORT)
#undef CHECK_EXPORT
#endif
    EXPECT_EQ(Rtl->RtlFunctions.RtlUnicodeStringToInt64,
              Rtl->RtlUnicodeStringToInt64);
    EXPECT_NE(nullptr, Rtl->RtlUnicodeStringToInteger);
}

TEST_F(RtlTest, ConvertsCountedIntegers)
{
    static const struct {
        WCHAR Text[32];
        ULONG Base;
        LONG64 Expected;
        ULONG Consumed;
        NTSTATUS Status;
    } Cases[] = {
        { L"", 0, 0, 0, 0 },
        { L" +0x", 0, 0, 0, 0 },
        { L"\t-0b101,2", 0, -5, 7, 0 },
        { L"+0o17", 0, 15, 5, 0 },
        { L"0xAaB!", 0, 2731, 5, 0 },
        { L"1012", 2, 5, 3, 0 },
        { L"778", 8, 63, 2, 0 },
        { L"4294967297", 10, 4294967297LL, 10, 0 },
        { L"7fffffffffffffff", 16, INT64_MAX, 16, 0 },
        { L"-9223372036854775808", 0, INT64_MIN, 20, 0 },
#ifdef PH_WINDOWS
        { L"0B11", 0, 3, 4, 0 },
        { L"0O77", 0, 63, 4, 0 },
        { L"0XA", 0, 10, 3, 0 },
        { L"-0Xab", 16, -171, 5, 0 },
        { L"0xff", 16, 255, 4, 0 },
        { L"92233720368547758080", 10, INT64_MAX, 18,
          (NTSTATUS)STATUS_INTEGER_OVERFLOW },
        { L"-9223372036854775809", 10, INT64_MIN, 19,
          (NTSTATUS)STATUS_INTEGER_OVERFLOW },
#else
        { L"0X12", 0, 0, 1, 0 },
        { L"0x10", 16, 0, 1, 0 },
        { L"18446744073709551617", 0, 1, 20, 0 },
#endif
    };
    UNICODE_STRING Input = {};
    LONG64 Number = 42;
    PWSTR End = nullptr;
    WCHAR Digits[] = { L'4', L'2', L'7' };
#ifdef PH_WINDOWS
    auto RtlUnicodeStringToInt64 = Rtl->RtlUnicodeStringToInt64;
#else
    //
    // C and C++ have distinct wchar_t types for the end pointer. Verify
    // the binding and call the C function directly for the type sanitizer.
    //

    ASSERT_EQ(&RtlUnicodeStringToInt64, Rtl->RtlUnicodeStringToInt64);
#endif

    EXPECT_EQ(0, RtlUnicodeStringToInt64(&Input, 0, &Number, &End));
    EXPECT_EQ(0, Number);
    EXPECT_EQ(nullptr, End);

    for (auto Case : Cases) {
        SCOPED_TRACE(Case.Text);
        Input.Buffer = Case.Text;
        Input.Length = (USHORT)(std::char_traits<WCHAR>::length(Case.Text) *
                                sizeof(WCHAR));
        Input.MaximumLength = Input.Length;
        End = nullptr;
        Number = 42;
        EXPECT_EQ(Case.Status,
                  RtlUnicodeStringToInt64(&Input, Case.Base, &Number, &End));
        EXPECT_EQ(Case.Expected, Number);
        EXPECT_EQ(Input.Buffer + Case.Consumed, End);
    }

    Input.Buffer = Digits;
    Input.Length = Input.MaximumLength = 2 * sizeof(WCHAR);
    EXPECT_EQ(0, RtlUnicodeStringToInt64(&Input, 10, &Number, nullptr));
    EXPECT_EQ(42, Number);
    EXPECT_EQ((NTSTATUS)STATUS_INVALID_PARAMETER,
              RtlUnicodeStringToInt64(&Input, 3, &Number, nullptr));
    EXPECT_EQ(42, Number);
    EXPECT_EQ((NTSTATUS)STATUS_ACCESS_VIOLATION,
              RtlUnicodeStringToInt64(nullptr, 10, &Number, nullptr));
    EXPECT_EQ((NTSTATUS)STATUS_ACCESS_VIOLATION,
              RtlUnicodeStringToInt64(&Input, 10, nullptr, nullptr));
    Input.Buffer = nullptr;
    EXPECT_EQ((NTSTATUS)STATUS_ACCESS_VIOLATION,
              RtlUnicodeStringToInt64(&Input, 10, &Number, nullptr));
}

} // namespace

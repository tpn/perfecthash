/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    NativeCompatSafety.cpp

Abstract:

    Exercise native boundary cases and POSIX runtime conversions.

--*/

#include <gtest/gtest.h>
#include <memory>
#include <sys/time.h>

#ifndef EXTERN_C_BEGIN
#define EXTERN_C_BEGIN extern "C" {
#define EXTERN_C_END }
#endif

EXTERN_C_BEGIN
#include "stdafx.h"

VOID
ConvertStructTimevalToFileTime(
    _In_ struct timeval *Timeval,
    _Out_ LPFILETIME FileTime
    );
EXTERN_C_END

TEST(NativeCompatSafety, ValidatesDebuggerFlagsBeforeUse)
{
    DEBUGGER_CONTEXT Context = {};
    DEBUGGER_CONTEXT_FLAGS Flags = {};

    EXPECT_EQ(E_POINTER, InitializeDebuggerContext(&Context, nullptr));
    EXPECT_EQ(E_POINTER, InitializeDebuggerContext(nullptr, &Flags));
    Flags.WaitForGdb = Flags.WaitForCudaGdb = TRUE;
    EXPECT_EQ(PH_E_INVALID_DEBUGGER_CONTEXT_FLAGS,
              InitializeDebuggerContext(&Context, &Flags));
    Flags.WaitForGdb = FALSE;
    EXPECT_EQ(S_OK, InitializeDebuggerContext(&Context, &Flags));
    EXPECT_EQ(Flags.AsULong, Context.Flags.AsULong);
}

TEST(NativeCompatSafety, TracerLookupHandlesNullAndEof)
{
    DEBUGGER_TYPE Type = DebuggerTypeGdb;
    std::unique_ptr<FILE, int (*)(FILE *)> Stream(tmpfile(), fclose);

    EXPECT_EQ(PH_E_SYSTEM_CALL_FAILED, ReadTracerName(nullptr, &Type));
    EXPECT_EQ(DebuggerTypeNone, Type);
    ASSERT_NE(nullptr, Stream);
    Type = DebuggerTypeGdb;
    EXPECT_EQ(PH_E_SYSTEM_CALL_FAILED, ReadTracerName(Stream.get(), &Type));
    EXPECT_EQ(DebuggerTypeNone, Type);

    rewind(Stream.get());
    ASSERT_GE(fputs("cuda-gdb\ngdb\nother\n", Stream.get()), 0);
    rewind(Stream.get());
    EXPECT_EQ(S_OK, ReadTracerName(Stream.get(), &Type));
    EXPECT_EQ(DebuggerTypeCudaGdb, Type);
    EXPECT_EQ(S_OK, ReadTracerName(Stream.get(), &Type));
    EXPECT_EQ(DebuggerTypeGdb, Type);
    EXPECT_EQ(PH_E_UNKNOWN_DEBUGGER, ReadTracerName(Stream.get(), &Type));
    EXPECT_EQ(DebuggerTypeUnknown, Type);
}

TEST(NativeCompatSafety, RngRejectsOversizedLengthsBeforeClearing)
{
    RNG Rng = {};
    ULONG Sentinel = 0x12345678;
    SIZE_T Size = (1ULL << 32) + sizeof(Sentinel);

    Rng.State.Initialized = TRUE;
    for (auto Id : { PerfectHashRngSystemId, PerfectHashRngPhilox43210Id }) {
        Rng.RngId = Id;
        EXPECT_EQ(PH_E_RNG_GENERATE_RANDOM_BYTES_INVALID_BUFFER_SIZE,
                  RngGenerateRandomBytes(&Rng, Size, (PBYTE)&Sentinel));
        EXPECT_EQ(0x12345678u, Sentinel);
    }
}

TEST(NativeCompatSafety, PowersOfTwoAtWordBoundary)
{
    constexpr ULONGLONG Top = 1ULL << 63;
    const struct {
        ULONGLONG Input;
        ULONGLONG Rounded;
        ULONGLONG Next;
    } Cases[] = {
        { 0, 2, 2 },
        { 1, 2, 2 },
        { 2, 2, 4 },
        { 3, 4, 4 },
        { Top - 1, Top, Top },
        { Top, Top, 0 },
        { Top + 1, 0, 0 },
        { UINT64_MAX, 0, 0 },
    };

    for (const auto &Item : Cases) {
        SCOPED_TRACE(Item.Input);
        EXPECT_EQ(Item.Rounded, RoundUpPowerOfTwo64_C(Item.Input));
        EXPECT_EQ(Item.Rounded, RoundUpPowerOfTwoPointer_C(Item.Input));
        EXPECT_EQ(Item.Rounded, RoundUpPowerOfTwo64_LZCNT(Item.Input));
        EXPECT_EQ(Item.Rounded, RoundUpPowerOfTwoPointer_LZCNT(Item.Input));
        EXPECT_EQ(Item.Next, RoundUpNextPowerOfTwo64_C(Item.Input));
        EXPECT_EQ(Item.Next, RoundUpNextPowerOfTwoPointer_C(Item.Input));
        EXPECT_EQ(Item.Next, RoundUpNextPowerOfTwo64_LZCNT(Item.Input));
        EXPECT_EQ(Item.Next, RoundUpNextPowerOfTwoPointer_LZCNT(Item.Input));
    }
}

namespace {

ULONGLONG
Ticks(
    const FILETIME &Time
    )
{
    return ((ULONGLONG)Time.dwHighDateTime << 32) | Time.dwLowDateTime;
}

}

TEST(NativeCompatSafety, FileTimeCountsHundredNanoseconds)
{
    struct timeval Input = { 1798502400, 123456 };
    FILETIME File = {};
    SYSTEMTIME Time = {};

    ConvertStructTimevalToFileTime(&Input, &File);
    ASSERT_EQ(134429760001234560ULL, Ticks(File));
    ASSERT_TRUE(FileTimeToSystemTime(&File, &Time));
    EXPECT_EQ(2026, Time.wYear);
    EXPECT_EQ(12, Time.wMonth);
    EXPECT_EQ(29, Time.wDay);
    EXPECT_EQ(2, Time.wDayOfWeek);
    EXPECT_EQ(123, Time.wMilliseconds);
    ASSERT_TRUE(SystemTimeToFileTime(&Time, &File));
    EXPECT_EQ(134429760001230000ULL, Ticks(File));
}

TEST(NativeCompatSafety, UtcCalendarRoundTrips)
{
    const struct {
        ULONGLONG Count;
        SYSTEMTIME Time;
    } Cases[] = {
        { 0, { 1601, 1, 1, 1, 0, 0, 0, 0 } },
        { 116444735999990000ULL, { 1969, 12, 3, 31, 23, 59, 59, 999 } },
        { 116444736000000000ULL, { 1970, 1, 4, 1, 0, 0, 0, 0 } },
        { 125963012964560000ULL, { 2000, 2, 2, 29, 12, 34, 56, 456 } },
        { 134748576000000000ULL, { 2028, 1, 0, 2, 0, 0, 0, 0 } },
        { 134799551999990000ULL, { 2028, 2, 2, 29, 23, 59, 59, 999 } },
        { 157520160000000000ULL, { 2100, 3, 1, 1, 0, 0, 0, 0 } },
    };

    for (const auto &Item : Cases) {
        FILETIME File = {};
        SYSTEMTIME Actual = {};

        SCOPED_TRACE(Item.Time.wYear);
        ASSERT_TRUE(SystemTimeToFileTime(&Item.Time, &File));
        ASSERT_EQ(Item.Count, Ticks(File));
        ASSERT_TRUE(FileTimeToSystemTime(&File, &Actual));
        EXPECT_EQ(Item.Time.wYear, Actual.wYear);
        EXPECT_EQ(Item.Time.wMonth, Actual.wMonth);
        EXPECT_EQ(Item.Time.wDay, Actual.wDay);
        EXPECT_EQ(Item.Time.wDayOfWeek, Actual.wDayOfWeek);
        EXPECT_EQ(Item.Time.wHour, Actual.wHour);
        EXPECT_EQ(Item.Time.wMinute, Actual.wMinute);
        EXPECT_EQ(Item.Time.wSecond, Actual.wSecond);
        EXPECT_EQ(Item.Time.wMilliseconds, Actual.wMilliseconds);
    }
}

TEST(NativeCompatSafety, RejectsInvalidTimeFields)
{
    SYSTEMTIME Time = { 2100, 2, 0, 29, 12, 0, 0, 0 };
    FILETIME File = {};

    EXPECT_FALSE(SystemTimeToFileTime(&Time, &File));
    Time.wDay = 28;
    Time.wMilliseconds = 1000;
    EXPECT_FALSE(SystemTimeToFileTime(&Time, &File));
    File.dwHighDateTime = 0x80000000;
    EXPECT_FALSE(FileTimeToSystemTime(&File, &Time));
}

TEST(NativeCompatSafety, CommandLineSeparatesArguments)
{
    CHAR Program[] = "ph";
    CHAR Command[] = "create";
    CHAR Flag[] = "--test";
    CHAR Empty[] = "";
    CHAR Quoted[] = "\"two words\"";
    PSTR Arguments[] = { Program, Command, Flag, Empty, Quoted };
    PWSTR Line;

    Line = CommandLineArgvAToStringW(3, Arguments);
    ASSERT_NE(nullptr, Line);
    EXPECT_STREQ(L"ph create --test", Line);
    free(Line);

    Line = CommandLineArgvAToStringW(5, Arguments);
    ASSERT_NE(nullptr, Line);
    EXPECT_STREQ(L"ph create --test  \"two words\"", Line);
    free(Line);
}

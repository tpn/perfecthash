/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PosixRtlTest.c

Abstract:

    Exercise the POSIX runtime functions used by the solver and CLI.

--*/

#include "stdafx.h"
#include <stdio.h>

#define CHECK_RTL(Expression)                                   \
    do {                                                        \
        if (!(Expression)) {                                    \
            fprintf(stderr, "%d: %s\n", __LINE__, #Expression);  \
            return 1;                                           \
        }                                                       \
    } while (0)

int
main(
    void
    )
{
    static const struct {
        PWSTR Text;
        ULONG Base;
        LONG64 Expected;
        ULONG Consumed;
    } Cases[] = {
        { L"", 0, 0, 0 },
        { L" +0x", 0, 0, 0 },
        { L" -0b101,2", 0, -5, 7 },
        { L"\t+0o17", 0, 15, 6 },
        { L"0xAaB!0", 0, 2731, 5 },
        { L"0X12", 0, 0, 1 },
        { L"010", 0, 10, 3 },
        { L"1012", 2, 5, 3 },
        { L"778", 8, 63, 2 },
        { L"0x10", 16, 0, 1 },
        { L"ffffffff", 16, 4294967295LL, 8 },
        { L"4294967297", 10, 4294967297LL, 10 },
        { L"-9223372036854775808", 0, INT64_MIN, 20 },
        { L"18446744073709551617", 0, 1, 20 },
    };
    ULONG Index;
    ULONG Value;
    LONG64 Number;
    PWSTR End;
    WCHAR Digits[] = { L'4', L'2', L'7' };
    WCHAR Output[] = { L'4', L'2', L'7', L'8', L'9' };
    UNICODE_STRING Input = { 0 };
    UNICODE_STRING Destination = { 0 };
    ULONG Words[] = { 0xfffffff3, 0xfffffff3, 0xfffffffe };
    ULONG Word = 0xfffffff3;
    ULONGLONG Pair = 0xfffffff3fffffff3ULL;
    RTL_BITMAP Bitmap = { 0 };

    CHECK_RTL(RtlCompareMemory("abc", "abc", 3) == 3);
    CHECK_RTL(RtlCompareMemory("abc", "abc", 0) == 0);
    CHECK_RTL(RtlCompareMemory("abc", "abd", 3) == 2);

    //
    // Two equal clear runs. The first wins, and padding bits do not
    // contribute to either result.
    //

    Bitmap.Buffer = Words;
    Bitmap.SizeOfBitMap = 65;
    CHECK_RTL(RtlNumberOfSetBits(&Bitmap) == 60);
    CHECK_RTL(RtlFindLongestRunClear(&Bitmap, &Index) == 2 && Index == 2);

    //
    // A longer clear run spans two bytes of the last word. Truncate
    // the bitmap inside that run, excluding the last two clear bits.
    //

    Words[2] = 0xfffff03f;
    Bitmap.SizeOfBitMap = 78;
    CHECK_RTL(RtlNumberOfSetBits(&Bitmap) == 68);
    CHECK_RTL(RtlFindLongestRunClear(&Bitmap, &Index) == 6 && Index == 70);
    Bitmap.SizeOfBitMap = 74;
    CHECK_RTL(RtlNumberOfSetBits(&Bitmap) == 66);
    CHECK_RTL(RtlFindLongestRunClear(&Bitmap, &Index) == 4 && Index == 70);

    Words[0] = 0x3fffffff;
    Words[1] = 0xfffffffc;
    Bitmap.SizeOfBitMap = 35;
    CHECK_RTL(RtlNumberOfSetBits(&Bitmap) == 31);
    CHECK_RTL(RtlFindLongestRunClear(&Bitmap, &Index) == 4 && Index == 30);

    Bitmap.Buffer = (PULONG)&Pair;
    Bitmap.SizeOfBitMap = 64;
    CHECK_RTL(RtlNumberOfSetBits(&Bitmap) == 60);
    CHECK_RTL(RtlFindLongestRunClear(&Bitmap, &Index) == 2 && Index == 2);
    Bitmap.Buffer = &Word;
    Bitmap.SizeOfBitMap = 32;
    CHECK_RTL(RtlNumberOfSetBits(&Bitmap) == 30);
    CHECK_RTL(RtlFindLongestRunClear(&Bitmap, &Index) == 2 && Index == 2);
    Bitmap.SizeOfBitMap = 2;
    CHECK_RTL(RtlNumberOfSetBits(&Bitmap) == 2);
    CHECK_RTL(RtlFindLongestRunClear(&Bitmap, &Index) == 0 && Index == 0);

    Bitmap.SizeOfBitMap = 0;
    CHECK_RTL(RtlNumberOfSetBits(&Bitmap) == 0);
    CHECK_RTL(RtlFindLongestRunClear(&Bitmap, &Index) == 0 && Index == 0);

    CHECK_RTL(RtlEqualUnicodeString(&Destination, &Input, FALSE));
    for (Index = 0; Index < ARRAYSIZE(Cases); Index++) {
        Input.Buffer = Cases[Index].Text;
        Input.Length = (USHORT)(sizeof(WCHAR) * wcslen(Input.Buffer));
        Input.MaximumLength = Input.Length;
        CHECK_RTL(RtlUnicodeStringToInteger(&Input, Cases[Index].Base,
                                             &Value) == STATUS_SUCCESS);
        CHECK_RTL(Value == (ULONG)Cases[Index].Expected);
        CHECK_RTL(RtlUnicodeStringToInt64(&Input, Cases[Index].Base, &Number,
                                          &End) == STATUS_SUCCESS);
        CHECK_RTL(Number == Cases[Index].Expected);
        CHECK_RTL(End == Input.Buffer + Cases[Index].Consumed);
    }

    Input.Buffer = Digits;
    Input.Length = Input.MaximumLength = 2 * sizeof(WCHAR);
    CHECK_RTL(RtlUnicodeStringToInt64(&Input, 10, &Number, NULL) ==
              STATUS_SUCCESS);
    CHECK_RTL(Number == 42);
    CHECK_RTL(RtlUnicodeStringToInteger(&Input, 0, &Value) == STATUS_SUCCESS);
    CHECK_RTL(Value == 42);
    CHECK_RTL(RtlUnicodeStringToInteger(&Input, 3, &Value) ==
              STATUS_INVALID_PARAMETER);
    CHECK_RTL(Value == 42);

    Destination.Buffer = Output;
    Destination.Length = Input.Length;
    Destination.MaximumLength = 4 * sizeof(WCHAR) - 1;
    CHECK_RTL(RtlEqualUnicodeString(&Destination, &Input, FALSE));
    CHECK_RTL(!RtlEqualUnicodeString(&Destination, &Input, TRUE));
    Output[1] = L'3';
    CHECK_RTL(!RtlEqualUnicodeString(&Destination, &Input, FALSE));
    Output[1] = L'2';
    CHECK_RTL(RtlAppendUnicodeStringToString(&Destination, &Input) ==
              STATUS_BUFFER_TOO_SMALL);
    CHECK_RTL(Destination.Length == Input.Length && Output[2] == L'7');
    Destination.MaximumLength++;
    CHECK_RTL(RtlAppendUnicodeStringToString(&Destination, &Input) ==
              STATUS_SUCCESS);
    CHECK_RTL(Destination.Length == 4 * sizeof(WCHAR) && Output[4] == L'9');
    CHECK_RTL(Output[2] == L'4' && Output[3] == L'2');
    CHECK_RTL(!RtlEqualUnicodeString(&Destination, &Input, FALSE));

    //
    // A single spare byte cannot hold a terminator.
    //

    Destination.MaximumLength++;
    Destination.Length = Input.Length;
    CHECK_RTL(RtlAppendUnicodeStringToString(&Destination, &Input) ==
              STATUS_SUCCESS);
    CHECK_RTL(Destination.Length == 4 * sizeof(WCHAR) && Output[4] == L'9');

    Destination.MaximumLength = sizeof(Output);
    Destination.Length = Input.Length;
    CHECK_RTL(RtlAppendUnicodeStringToString(&Destination, &Destination) ==
              STATUS_SUCCESS);
    CHECK_RTL(Output[4] == UNICODE_NULL);
    return 0;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    unicode.c

Abstract:

    POSIX helpers for counted wide strings and numeric CLI arguments.

--*/

#include "stdafx.h"
#include <string.h>

//
// POSIX callers compare counted paths and arguments exactly. Reject a
// request for case folding, which the POSIX runtime does not support.
//

BOOLEAN
NTAPI
RtlEqualUnicodeString(
    _In_ PCUNICODE_STRING Left,
    _In_ PCUNICODE_STRING Right,
    _In_ BOOLEAN IgnoreCase
    )
{
    return !IgnoreCase && Left->Length == Right->Length &&
           (!Left->Length ||
            !memcmp(Left->Buffer, Right->Buffer, Left->Length));
}

//
// Parse only the counted characters. CLI callers can pass a slice of a
// comma-separated list without a terminator. Stop at the first non-digit,
// return zero for no digits and wrap to the requested output width.
//

static
NTSTATUS
ParseInteger(
    _In_ PCUNICODE_STRING String,
    _In_ ULONG Base,
    _Out_ PULONGLONG Number,
    _Out_opt_ PWSTR *EndPointer
    )
{
    PWSTR Text;
    SIZE_T Count;
    SIZE_T Index;
    SIZE_T FirstDigit;
    BOOLEAN Negative;
    ULONGLONG Value;
    WCHAR Character;
    ULONG Digit;

    if (Base != 0 && Base != 2 && Base != 8 && Base != 10 && Base != 16) {
        return STATUS_INVALID_PARAMETER;
    }

    Text = String->Buffer;
    Count = String->Length / sizeof(*Text);
    Index = 0;
    while (Index < Count && Text[Index] <= L' ') {
        Index++;
    }

    Negative = Index < Count && Text[Index] == L'-';
    if (Negative || (Index < Count && Text[Index] == L'+')) {
        Index++;
    }

    //
    // Only automatic base selection consumes a prefix. Leading zeroes
    // alone do not select octal, and the prefixes are lowercase.
    //

    if (!Base) {
        Base = 10;
        if (Index + 1 < Count && Text[Index] == L'0') {
            switch (Text[Index + 1]) {
                case L'b': Base = 2;  break;
                case L'o': Base = 8;  break;
                case L'x': Base = 16; break;
            }
            if (Base != 10) {
                Index += 2;
            }
        }
    }

    FirstDigit = Index;
    Value = 0;
    for (; Index < Count; Index++) {
        Character = Text[Index];
        if (Character >= L'0' && Character <= L'9') {
            Digit = Character - L'0';
        } else if (Character >= L'a' && Character <= L'f') {
            Digit = Character - L'a' + 10;
        } else if (Character >= L'A' && Character <= L'F') {
            Digit = Character - L'A' + 10;
        } else {
            break;
        }

        if (Digit >= Base) {
            break;
        }
        Value = Value * Base + Digit;
    }

    *Number = Negative ? 0ULL - Value : Value;
    if (EndPointer) {
        *EndPointer = Index == FirstDigit ? Text : Text + Index;
    }
    return STATUS_SUCCESS;
}

NTSTATUS
NTAPI
RtlUnicodeStringToInteger(
    _In_ PCUNICODE_STRING String,
    _In_ ULONG Base,
    _Out_ PULONG Value
    )
{
    ULONGLONG Parsed;
    NTSTATUS Status;

    if (!Value) {
        return STATUS_ACCESS_VIOLATION;
    }

    Status = ParseInteger(String, Base, &Parsed, NULL);
    if (Status == STATUS_SUCCESS) {
        *Value = (ULONG)Parsed;
    }
    return Status;
}

NTSTATUS
NTAPI
RtlUnicodeStringToInt64(
    _In_ PCUNICODE_STRING String,
    _In_ ULONG Base,
    _Out_ PLONG64 Number,
    _Out_opt_ PWSTR *EndPointer
    )
{
    ULONGLONG Parsed;
    NTSTATUS Status;

    if (!String || !Number || (!String->Buffer && String->Length)) {
        return STATUS_ACCESS_VIOLATION;
    }

    Status = ParseInteger(String, Base, &Parsed, EndPointer);
    if (Status == STATUS_SUCCESS) {
        *Number = (LONG64)Parsed;
    }
    return Status;
}

NTSTATUS
NTAPI
RtlAppendUnicodeStringToString(
    _Inout_ PUNICODE_STRING Destination,
    _In_ PCUNICODE_STRING Source
    )
{
    SIZE_T Length;

    if (!Source->Length) {
        return STATUS_SUCCESS;
    }

    Length = Destination->Length + Source->Length;
    if (Length > Destination->MaximumLength) {
        return STATUS_BUFFER_TOO_SMALL;
    }

    memmove((PBYTE)Destination->Buffer + Destination->Length,
            Source->Buffer,
            Source->Length);
    Destination->Length = (USHORT)Length;
    if (Length + sizeof(WCHAR) <= Destination->MaximumLength) {
        memset((PBYTE)Destination->Buffer + Length, 0, sizeof(WCHAR));
    }
    return STATUS_SUCCESS;
}

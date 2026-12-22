/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    RtlOnline.c

Abstract:

    POSIX RTL functions used by the online CPU solver. Bitmap lengths
    count bits. Key statistics can supply a 32-bit or 64-bit scalar and
    graph verification can supply a partially filled last word.

--*/

#include <PerfectHash/stdafx.h>
#include <string.h>

#if !defined(PH_ONLINE_ONLY) || !defined(PH_COMPAT) || defined(PH_USE_CUDA)
#error This adapter requires the online-only POSIX CPU build.
#endif

ULONG
NTAPI
RtlNumberOfSetBits(
    _In_ PRTL_BITMAP Bitmap
    )
{
    const BYTE *Buffer;
    ULONG Remaining;
    ULONG Count;
    ULONGLONG Word;

    Buffer = (const BYTE *)Bitmap->Buffer;
    Remaining = Bitmap->SizeOfBitMap;
    Count = 0;
    while (Remaining >= 64) {
        memcpy(&Word, Buffer, sizeof(Word));
        Count += (ULONG)__builtin_popcountll(Word);
        Buffer += sizeof(Word);
        Remaining -= 64;
    }
    if (Remaining) {
        Word = 0;
        memcpy(&Word, Buffer, (Remaining + 7) / 8);
        Count += (ULONG)__builtin_popcountll(Word & ((1ULL << Remaining) - 1));
    }
    return Count;
}

ULONG
NTAPI
RtlFindLongestRunClear(
    _In_ PRTL_BITMAP Bitmap,
    _Out_ PULONG StartingIndex
    )
{
    const BYTE *Buffer;
    ULONG Index;
    ULONG Length;
    ULONG Best;

    Buffer = (const BYTE *)Bitmap->Buffer;
    *StartingIndex = 0;
    Length = Best = 0;
    for (Index = 0; Index < Bitmap->SizeOfBitMap; Index++) {
        if (Buffer[Index / 8] & (1u << (Index % 8))) {
            Length = 0;
        } else if (++Length > Best) {
            Best = Length;
            *StartingIndex = Index + 1 - Best;
        }
    }
    return Best;
}

//
// RtlInitialize also takes the addresses of file and CLI helpers.
// The online CPU profile has no argument parsing or file output.
//

SIZE_T
NTAPI
RtlCompareMemory(
    _In_ const VOID *Left,
    _In_ const VOID *Right,
    _In_ SIZE_T Length
    )
{
    SIZE_T Index;

    for (Index = 0; Index < Length; Index++) {
        if (((const BYTE *)Left)[Index] != ((const BYTE *)Right)[Index]) {
            break;
        }
    }
    return Index;
}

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

NTSTATUS
NTAPI
RtlUnicodeStringToInteger(
    _In_ PCUNICODE_STRING String,
    _In_ ULONG Base,
    _Out_ PULONG Value
    )
{
    UNREFERENCED_PARAMETER(String);
    UNREFERENCED_PARAMETER(Base);
    UNREFERENCED_PARAMETER(Value);
    return PH_E_NOT_IMPLEMENTED;
}

NTSTATUS
RtlUnicodeStringToInt64(
    _In_ PCUNICODE_STRING String,
    _In_ ULONG Base,
    _Out_ PLONG64 Number,
    _Out_opt_ PWSTR *EndPointer
    )
{
    UNREFERENCED_PARAMETER(String);
    UNREFERENCED_PARAMETER(Base);
    UNREFERENCED_PARAMETER(Number);
    UNREFERENCED_PARAMETER(EndPointer);
    return PH_E_NOT_IMPLEMENTED;
}

NTSTATUS
NTAPI
RtlAppendUnicodeStringToString(
    _Inout_ PUNICODE_STRING Destination,
    _In_ PCUNICODE_STRING Source
    )
{
    UNREFERENCED_PARAMETER(Destination);
    UNREFERENCED_PARAMETER(Source);
    return PH_E_NOT_IMPLEMENTED;
}

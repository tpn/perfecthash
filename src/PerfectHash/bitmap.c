/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    bitmap.c

Abstract:

    POSIX bitmap helpers shared with the bundled Rust solver.
    Key statistics can supply a 32-bit or 64-bit scalar and graph
    verification can supply a partially filled last word.

--*/

#include "stdafx.h"
#include <string.h>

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

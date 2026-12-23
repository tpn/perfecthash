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
    ULONGLONG Pair;
    ULONG Word;
    ULONG Bits;

    Buffer = (const BYTE *)Bitmap->Buffer;
    Remaining = Bitmap->SizeOfBitMap;
    Count = 0;
    while (Remaining >= 64) {
        memcpy(&Pair, Buffer, sizeof(Pair));
        Count += (ULONG)__builtin_popcountll(Pair);
        Buffer += sizeof(Pair);
        Remaining -= 64;
    }

    //
    // Bits are numbered from the low end of each native ULONG. The
    // backing store includes a full word even for a partial tail.
    //

    while (Remaining) {
        Bits = Remaining < 32 ? Remaining : 32;
        memcpy(&Word, Buffer, sizeof(Word));
        Count += (ULONG)__builtin_popcount(Word & (0xffffffffU >> (32 - Bits)));
        Buffer += sizeof(Word);
        Remaining -= Bits;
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
    ULONG Word;

    Buffer = (const BYTE *)Bitmap->Buffer;
    *StartingIndex = 0;
    Length = Best = Word = 0;
    for (Index = 0; Index < Bitmap->SizeOfBitMap; Index++) {
        if (!(Index % 32)) {
            memcpy(&Word, Buffer, sizeof(Word));
            Buffer += sizeof(Word);
        }
        if (Word & 1) {
            Length = 0;
        } else if (++Length > Best) {
            Best = Length;
            *StartingIndex = Index + 1 - Best;
        }
        Word >>= 1;
    }
    return Best;
}

/*++
Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:
    Bitmap.c

Abstract:
    Check partial bitmap support for POSIX.
--*/

#include <PerfectHash/stdafx.h>
#include <stdio.h>

int
main(
    void
    )
{
    ULONG Size;
    ULONG Value;
    ULONG Index;
    ULONG Count;
    ULONG Longest;
    ULONG Start;
    ULONG Current;
    ULONG GotStart;
    ULONG Bits[5];
    RTL_BITMAP Map = { 0 };

    Map.Buffer = Bits;
    for (Size = 0; Size <= 160; Size++) {
        Map.SizeOfBitMap = Size;
        for (Value = 0; Value < 257; Value++) {
            Bits[0] = Value * 2654435761u;
            Bits[1] = Value * 123450987u;
            Bits[2] = ~Value;
            Bits[3] = 0;
            Bits[4] = ~0u;
            Count = Longest = Start = Current = 0;
            for (Index = 0; Index < Size; Index++) {
                if ((Bits[Index / 32] >> (Index % 32)) & 1) {
                    Count++;
                    Current = 0;
                } else {
                    Current++;
                    if (Current > Longest) {
                        Longest = Current;
                        Start = Index + 1 - Longest;
                    }
                }
            }
            if (RtlNumberOfSetBits(&Map) != Count ||
                RtlFindLongestRunClear(&Map, &GotStart) != Longest ||
                GotStart != Start) {
                fprintf(stderr, "Mismatch size=%u value=%u\n", Size, Value);
                return 1;
            }
        }
    }
    puts("PASS 41,377 bitmap samples");
    return 0;
}

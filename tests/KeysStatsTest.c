/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    KeysStatsTest.c

Abstract:

    Compare sorted 32-bit key statistics with scalar counts and check
    validation at the boundaries between batches.

--*/

#include "stdafx.h"
#include <stdio.h>
#include <string.h>

extern DLL_GET_CLASS_OBJECT PerfectHashDllGetClassObject;

static
BOOLEAN
CheckStats(
    _In_ PRTL Rtl,
    _In_reads_(Count) PULONG Values,
    _In_ ULONG Count,
    _In_ HRESULT Expected
    )
{
    ULONG Bit;
    ULONG Index;
    ULONG Bitmap = 0;
    ULONG BitCount[64] = { 0 };
    ULONG PopCount[64] = { 0 };
    HRESULT Result;
    PERFECT_HASH_KEYS Keys = { 0 };

    Keys.Rtl = Rtl;
    Keys.KeyArrayBaseAddress = Values;
    Keys.NumberOfKeys.QuadPart = Count;
    Result = PerfectHashKeysLoadStats32(&Keys);
    if (Result != Expected) {
        fprintf(stderr, "%u keys: expected 0x%08x, got 0x%08x\n",
                (unsigned)Count, (unsigned)Expected, (unsigned)Result);
        return FALSE;
    }
    if (FAILED(Result)) {
        return TRUE;
    }

    for (Index = 0; Index < Count; Index++) {
        ULONG Population = 0;

        Bitmap |= Values[Index];
        for (Bit = 0; Bit < 32; Bit++) {
            ULONG Set = (Values[Index] >> Bit) & 1U;

            BitCount[Bit] += Set;
            Population += Set;
        }
        PopCount[Population]++;
    }

    if (memcmp(BitCount, Keys.Stats.BitCount, sizeof(BitCount)) != 0 ||
        memcmp(PopCount, Keys.Stats.PopCount, sizeof(PopCount)) != 0 ||
        Keys.Stats.KeysBitmap.Bitmap != Bitmap ||
        Keys.Stats.KeysBitmap.Flags.HasZero != (Values[0] == 0) ||
        Keys.Stats.MinValue != Values[0] ||
        Keys.Stats.MaxValue != Values[Count - 1] ||
        Keys.Flags.Linear != (Values[Count - 1] - Values[0] == Count - 1)) {
        fprintf(stderr, "Incorrect statistics for %u keys\n", (unsigned)Count);
        return FALSE;
    }

    return TRUE;
}

int
main(
    VOID
    )
{
    static const ULONG Counts[] = { 1, 254, 255, 256, 509, 510, 511 };
    ULONG Values[511] = { 0 };
    ULONG Index;
    ULONG Count;
    ULONG Trial;
    PRTL Rtl;
    HRESULT Result;
    PICLASSFACTORY Factory;
    int ExitCode = 1;

    Result = PerfectHashDllGetClassObject(&CLSID_PERFECT_HASH,
                                          &IID_PERFECT_HASH_ICLASSFACTORY,
                                          PPV(&Factory));
    if (FAILED(Result)) {
        return 1;
    }
    Result = Factory->Vtbl->CreateInstance(Factory, NULL,
                                            &IID_PERFECT_HASH_RTL, PPV(&Rtl));
    Factory->Vtbl->Release(Factory);
    if (FAILED(Result)) {
        return 1;
    }

    if (!CheckStats(Rtl, Values, 0, PH_E_NUM_KEYS_IS_ZERO)) {
        goto End;
    }

    for (Trial = 0; Trial < ARRAYSIZE(Counts); Trial++) {
        Count = Counts[Trial];

        //
        // Saturate the upper counters in each full batch, then vary all
        // bit positions with a gapped sequence starting at zero.
        //

        for (Index = 0; Index < Count; Index++) {
            Values[Index] = 0xffffffffU - (Count - 1 - Index);
        }
        if (!CheckStats(Rtl, Values, Count, S_OK)) {
            goto End;
        }
        for (Index = 0; Index < Count; Index++) {
            Values[Index] = Index * 0x007f35bdU;
        }
        if (!CheckStats(Rtl, Values, Count, S_OK)) {
            goto End;
        }

        //
        // For lengths 256 and 511 the last pair straddles a batch boundary.
        //

        if (Count > 1) {
            Values[Count - 2] = Values[Count - 1];
            if (!CheckStats(Rtl, Values, Count, PH_E_DUPLICATE_KEYS_DETECTED)) {
                goto End;
            }
            Values[Count - 1]--;
            if (!CheckStats(Rtl, Values, Count, PH_E_KEYS_NOT_SORTED)) {
                goto End;
            }
        }
    }

    ExitCode = 0;

End:

    Rtl->Vtbl->Release(Rtl);
    return ExitCode;
}

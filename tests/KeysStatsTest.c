/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    KeysStatsTest.c

Abstract:

    Compare retained and downsized key statistics with scalar counts and
    check validation at the boundaries between batches.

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
    ULONG ShiftedMask;
    ULONG BitCount[64] = { 0 };
    ULONG PopCount[65] = { 0 };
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

    ShiftedMask = Bitmap;
    while (ShiftedMask && !(ShiftedMask & 1u)) {
        ShiftedMask >>= 1;
    }
    if (ShiftedMask & (ShiftedMask + 1u)) {
        ShiftedMask = 0;
    }

    if (memcmp(BitCount, Keys.Stats.BitCount, sizeof(BitCount)) != 0 ||
        memcmp(PopCount, Keys.Stats.PopCount, sizeof(PopCount)) != 0 ||
        Keys.Stats.KeysBitmap.Bitmap != Bitmap ||
        Keys.Stats.KeysBitmap.Flags.Contiguous != (ShiftedMask != 0) ||
        Keys.Stats.KeysBitmap.ShiftedMask != ShiftedMask ||
        Keys.Stats.KeysBitmap.Flags.HasZero != (Values[0] == 0) ||
        Keys.Stats.MinValue != Values[0] ||
        Keys.Stats.MaxValue != Values[Count - 1] ||
        Keys.Flags.Linear != (Values[Count - 1] - Values[0] == Count - 1)) {
        fprintf(stderr, "Incorrect statistics for %u keys\n", (unsigned)Count);
        return FALSE;
    }

    return TRUE;
}

static
BOOLEAN
CheckWideStats(
    _In_ PICLASSFACTORY Factory,
    _In_reads_(Count) PULONGLONG Values,
    _In_ ULONG Count,
    _In_ BOOLEAN PreserveOrder,
    _In_ BOOLEAN DisableDownsizing,
    _In_ ULONG ExpectedKeySize,
    _In_ ULONGLONG ExpectedMask,
    _In_ ULONGLONG ExpectedShiftedMask
    )
{
    HRESULT Result;
    ULONG Index;
    ULONG Bit;
    ULONG Population;
    ULONG BitCount[64] = { 0 };
    ULONG PopCount[65] = { 0 };
    ULONGLONG Bitmap = 0;
    ULONGLONG Key;
    ULONGLONG Actual;
    BOOLEAN Success = FALSE;
    PPERFECT_HASH_KEYS Keys;
    PERFECT_HASH_KEYS_LOAD_FLAGS Flags = { 0 };

    Result = Factory->Vtbl->CreateInstance(Factory, NULL,
                                           &IID_PERFECT_HASH_KEYS, PPV(&Keys));
    if (FAILED(Result)) {
        return FALSE;
    }

    Flags.PreserveKeyOrder = PreserveOrder;
    Flags.DisableImplicitKeyDownsizing = DisableDownsizing;
    Result = PerfectHashKeysLoadFromArray(Keys, &Flags, sizeof(*Values),
                                          Count, Values);
    if (FAILED(Result) || Keys->DownsizeBitmap != ExpectedMask ||
        Keys->OriginalKeySizeInBytes != sizeof(*Values) ||
        Keys->KeySizeInBytes != ExpectedKeySize ||
        Keys->Flags.DownsizingOccurred != (ExpectedKeySize == sizeof(ULONG))) {
        goto End;
    }

    for (Index = 0; Index < Count; Index++) {
        Key = Values[Index];
        if (ExpectedKeySize == sizeof(ULONG)) {
            Key = ExtractBits64_C(Key, ExpectedMask);
            Actual = ((PULONG)Keys->KeyArrayBaseAddress)[Index];
        } else {
            Actual = ((PULONGLONG)Keys->KeyArrayBaseAddress)[Index];
        }
        if (Actual != Key) {
            goto End;
        }
        Bitmap |= Key;
        Population = 0;
        for (Bit = 0; Bit < 64; Bit++) {
            ULONG Set = (ULONG)((Key >> Bit) & 1);

            BitCount[Bit] += Set;
            Population += Set;
        }
        PopCount[Population]++;
    }

    Success = (Keys->Stats.KeysBitmap.Bitmap == Bitmap &&
               Keys->Stats.KeysBitmap.Flags.Contiguous ==
                   (ExpectedShiftedMask != 0) &&
               Keys->Stats.KeysBitmap.ShiftedMask == ExpectedShiftedMask &&
               memcmp(BitCount, Keys->Stats.BitCount, sizeof(BitCount)) == 0 &&
               memcmp(PopCount, Keys->Stats.PopCount, sizeof(PopCount)) == 0);

End:
    if (!Success) {
        fprintf(stderr, "Incorrect wide statistics for %u keys (0x%08x)\n",
                (unsigned)Count, (unsigned)Result);
    }
    Keys->Vtbl->Release(Keys);
    return Success;
}

//
// A failed verification must drop both the heap allocation and its ownership
// flag before another load can install a new array or a mapped file.
//

static
BOOLEAN
CheckLoadRetry(
    _In_ PICLASSFACTORY Factory
    )
{
    ULONG Values[] = { 1, 1 };
    HRESULT Result;
    BOOLEAN Success = FALSE;
    PPERFECT_HASH_KEYS Keys;

    Result = Factory->Vtbl->CreateInstance(Factory, NULL,
                                           &IID_PERFECT_HASH_KEYS, PPV(&Keys));
    if (FAILED(Result)) {
        return FALSE;
    }

    Result = PerfectHashKeysLoadFromArray(Keys, NULL, sizeof(ULONG), 2, Values);
    if (Result != PH_E_DUPLICATE_KEYS_DETECTED || Keys->State.Loaded ||
        Keys->KeyArrayBaseAddress || Keys->OriginalKeyArrayBaseAddress ||
        Keys->Flags.KeyArrayIsHeapAllocated) {
        goto End;
    }

    Values[1] = 2;
    Result = PerfectHashKeysLoadFromArray(Keys, NULL, sizeof(ULONG), 2, Values);
    Success = (Result == S_OK && Keys->State.Loaded &&
               Keys->Flags.KeyArrayIsHeapAllocated &&
               Keys->NumberOfKeys.QuadPart == 2 &&
               !memcmp(Keys->KeyArrayBaseAddress, Values, sizeof(Values)));

End:

    Keys->Vtbl->Release(Keys);
    return Success;
}

int
main(
    VOID
    )
{
    static const ULONG Counts[] = { 1, 254, 255, 256, 509, 510, 511 };
    ULONG Values[511] = { 0 };
    ULONGLONG Wide[] = { 0, 1, 0xffffffff00000000ULL, ~0ULL };
    ULONGLONG High[] = { 1ULL << 62, 1ULL << 63 };
    ULONGLONG Reversed[34];
    const ULONGLONG Mask = 0x8000000080000001ULL;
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
    if (FAILED(Result)) {
        Factory->Vtbl->Release(Factory);
        return 1;
    }

    if (!CheckLoadRetry(Factory)) {
        fprintf(stderr, "Failed to release keys and retry a load.\n");
        goto End;
    }

    //
    // A single zero has a zero mask whether or not it is downsized.
    //

    if (!CheckWideStats(Factory, Wide, 1, FALSE, FALSE, 4, 0, 0) ||
        !CheckWideStats(Factory, Wide, 1, FALSE, TRUE, 8, 0, 0)) {
        goto End;
    }

    //
    // A native bitmap can have a contiguous run ending at bit 63.
    // Moving its lower bit down one position must break the run.
    //

    if (!CheckWideStats(Factory, High, 2, FALSE, TRUE, 8, 0, 3)) {
        goto End;
    }
    High[0] >>= 1;
    if (!CheckWideStats(Factory, High, 2, FALSE, TRUE, 8, 0, 0)) {
        goto End;
    }

    //
    // Only positions 0, 31 and 63 distinguish adjacent pairs.  Check both
    // the projected histogram and the full-width bin for all 64 bits set.
    //

    if (!CheckWideStats(Factory, Wide, 4, FALSE, FALSE, 4, Mask, 7) ||
        !CheckWideStats(Factory, Wide, 4, FALSE, TRUE, 8, 0, ~0ULL)) {
        goto End;
    }
    Wide[0] = ~0ULL;
    Wide[3] = 0;
    if (!CheckWideStats(Factory, Wide, 4, TRUE, FALSE, 4, Mask, 7)) {
        goto End;
    }

    //
    // Thirty-three critical bits force retention after the sorted scratch
    // copy has been released.  The original input must stay in order.
    //

    for (Index = 0; Index < 33; Index++) {
        Reversed[Index] = 1ULL << (32 - Index);
    }
    Reversed[33] = 0;
    if (!CheckWideStats(Factory, Reversed, 34, TRUE, FALSE, 8, 0,
                        0x1ffffffffULL)) {
        goto End;
    }

    if (!CheckStats(Rtl, Values, 0, PH_E_NUM_KEYS_IS_ZERO)) {
        goto End;
    }

    Values[0] = 1u << 30;
    Values[1] = 1u << 31;
    if (!CheckStats(Rtl, Values, 2, S_OK)) {
        goto End;
    }
    Values[0] >>= 1;
    if (!CheckStats(Rtl, Values, 2, S_OK)) {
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

    Factory->Vtbl->Release(Factory);
    Rtl->Vtbl->Release(Rtl);
    return ExitCode;
}

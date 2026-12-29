/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookReduceTests.c

Abstract:

    Seed rollover boundaries directly, including a partial last vector.

--*/

#include "WinHookAgent.h"

int
main(
    void
    )
{
    PH_WIN_BANK Bank = { 0 };
    PH_WIN_HOOK_STATUS Status = { 0 };
    ULONG Counts[9] = { 0 };
    DECLSPEC_ALIGN(64)
    ULONG Rows[PH_STRIPES + PH_HISTOGRAM_BANKS + 2][16] = { 0 };
    ULONG Index;
    ULONG64 Expected;

#if !PH_HOOK_ARM64
    if (!IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)) {
        return 77;
    }
#endif
    Bank.Counts = Counts;
    Bank.Stripes = Rows[0];
    Bank.Histogram = Rows[PH_STRIPES];
    Bank.Reduced = Rows[PH_STRIPES + PH_HISTOGRAM_BANKS];
    Bank.Wraps = Bank.Reduced + 16;

    //
    // Exercise all lanes, including multiple wraps of a single counter.
    //

    for (Index = 0; Index < 9; Index++) {
        Bank.Reduced[Index] = UINT32_MAX;
        Bank.Histogram[(Index % 4) * 16 + Index] = 2;
        Bank.Stripes[16 * (PH_STRIPES - 1) + Index] = UINT32_MAX;
    }
    Bank.Pending = 18;
    PhFoldCounters(&Bank, 9, 16, &Status);
    if (Status.TotalEvents != (18ull << 32) ||
        Status.SaturatedFunctions != 9) {
        return 1;
    }
    ZeroMemory(&Status, sizeof(Status));
    ZeroMemory(Counts, sizeof(Counts));
    Bank.Wraps[0] = 1;
    Bank.Reduced[1] = UINT32_MAX;
    Bank.Histogram[1] = 1;
    Bank.Pending = 1;
    Bank.Drained = 11;
    Bank.Drops = 7;
    Bank.Stripes[2] = UINT32_MAX;
    Bank.Stripes[16 + 2] = 1;
    Counts[3] = UINT32_MAX;
    Bank.Stripes[3] = 1;
    Counts[4] = UINT32_MAX;
    for (Index = 0; Index < PH_HISTOGRAM_BANKS; Index++) {
        Bank.Histogram[Index * 16 + 8] = Index + 1;
    }
    PhFoldCounters(&Bank, 9, 16, &Status);
    Expected = (5ull << 32) - 1 + 10;
    if (Status.TotalEvents != Expected || Status.SaturatedFunctions != 4 ||
        Counts[8] != 10 || Bank.Pending || Bank.Drained || Bank.Drops ||
        Status.EventsDrained != 11 || Status.RingDrops != 7) {
        return 1;
    }
    for (Index = 0; Index < 5; Index++) {
        if (Counts[Index] != UINT32_MAX) {
            return 1;
        }
    }
    ZeroMemory(Counts, sizeof(Counts));
    PhFoldCounters(&Bank, 9, 16, &Status);
    return Status.TotalEvents != Expected || Status.SaturatedFunctions != 0 ||
           Status.EventsDrained != 11 || Status.RingDrops != 7;
}

/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: BSD-3-Clause

Module Name:

    mem.c

Abstract:

    Count matching prefix bytes when validating CSV headers.

--*/

#include "stdafx.h"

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

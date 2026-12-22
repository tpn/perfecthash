/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhDictInternal.h

Abstract:

    Validated image offsets and process-local ownership.

--*/

#pragma once

#include <PerfectHash/PhDict.h>

struct _PH_DICT {
    const uint8_t *Bytes;
    size_t Size;
    void *Allocation;
    PH_ONLINE_JIT_TABLE *Compiled;
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor;
    size_t Table;
    size_t Pilots;
    size_t Tags;
    size_t Keys;
    size_t Rows;
    size_t Stride;
    size_t RowStride;
    uint64_t Seed;
    uint32_t Layout;
    uint32_t Version;
    int Mapped;
};

uint32_t
PhDictPortableSlot(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key
    );

void
PhDictUnmap(
    _In_ const void *Bytes,
    _In_ size_t Size
    );

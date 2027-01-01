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
    size_t Bitmap;
    size_t Exceptions;
    uint64_t Seed;
    uint64_t BaseKey;
    uint64_t DeltaMask;
    uint32_t RemBytes;
    uint32_t RowBytes;
    uint32_t ExceptionCount;
    uint32_t Layout;
    uint32_t Version;
    int Mapped;
};

#define PH_DICT_BLOCK 256u
#define PH_DICT_DISTANCE 32u

//
// A permutation of exactly 8 * (RemBytes + 1) bits. XOR with the
// seed is its own inverse, right xorshifts can be undone from the
// high end and an odd multiplier is a unit modulo any power of two.
//

static inline
uint64_t
PhDictMixDelta(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Delta
    )
{
    uint32_t Shift = 4 * (Dict->RemBytes + 1);
    uint64_t Value = (Delta ^ Dict->Seed) & Dict->DeltaMask;

    Value ^= Value >> Shift;
    Value = (Value * UINT64_C(0xBF58476D1CE4E5B9)) & Dict->DeltaMask;
    return Value ^ (Value >> Shift);
}

static inline
uint64_t
PhDictKey(
    _In_ const void *Keys,
    _In_ uint32_t Width,
    _In_ size_t Index
    )
{
    return Width == 4 ? ((const uint32_t *)Keys)[Index] :
                        ((const uint64_t *)Keys)[Index];
}

static inline
_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictIndexBatch(
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_reads_bytes_(Count * Width) const void *Keys,
    _In_ uint32_t Width,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Slots
    )
{
    if (Width == 4) {
        return PhOnlineJitIndex32Batch(Table, (const uint32_t *)Keys,
                                      Count, Slots);
    }
    return PhOnlineJitIndex64Batch(Table, (const uint64_t *)Keys, Count, Slots);
}

uint32_t
PhDictPortableSlot(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key
    );

int
PhDictPrepareScatter(
    _In_ PCPH_DICT Dict,
    _In_reads_bytes_(Count * Width) const void *Keys,
    _In_ uint32_t Width,
    _In_range_(1, PH_DICT_DISTANCE) size_t Count,
    _In_reads_(Count) const uint32_t *Slots
    );

void
PhDictUnmap(
    _In_ const void *Bytes,
    _In_ size_t Size
    );

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Lookup.c

Abstract:

    Unaligned, read-only CompactPilot probes. The optional compiled
    producer and the portable pipeline share exact verification.

--*/

#include "PhDictInternal.h"
#include <string.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include "../PerfectHash/PilotMphfHash.h"

#if defined(__GNUC__) || defined(__clang__)
#define PH_DICT_PREFETCH(Address) __builtin_prefetch(Address, 0, 3)
#elif defined(_MSC_VER) && defined(_M_X64)
#define PH_DICT_PREFETCH(Address) _mm_prefetch((const char *)(Address), _MM_HINT_T0)
#elif defined(_MSC_VER) && defined(_M_ARM64)
#define PH_DICT_PREFETCH(Address) __prefetch(Address)
#else
#define PH_DICT_PREFETCH(Address) ((void)(Address))
#endif

typedef struct _PH_DICT_PROBE {
    uint64_t Hash;
    uint32_t Part;
    uint32_t Bucket;
} PH_DICT_PROBE, *PPH_DICT_PROBE;

static inline
PH_DICT_PROBE
PhDictPrepare(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key
    )
{
    PH_DICT_PROBE Probe;
    uint32_t Buckets = Dict->Descriptor.Info.HashMask;

    Probe.Hash = PhPilotMix64(Key ^ Dict->Seed);
    Probe.Bucket = PhPilotBucketFromProduct(
        (Probe.Hash >> 32) * Dict->Descriptor.NumParts,
        Buckets,
        &Probe.Part
    );
    Probe.Bucket += Probe.Part * Buckets;
    return Probe;
}

static inline
uint32_t
PhDictSlot(
    _In_ PCPH_DICT Dict,
    _In_ PH_DICT_PROBE Probe
    )
{
    uint8_t Pilot = Dict->Bytes[Dict->Pilots + Probe.Bucket];
    uint32_t Slots = Dict->Descriptor.SlotsPerPart;
    uint64_t Count = Dict->Descriptor.Info.NumberOfKeys;
    uint64_t Slot;
    uint64_t Mask;
    size_t Index;
    uint32_t Remap;

    Slot = (uint64_t)Probe.Part * Slots +
           PhPilotHashSlotWithCoeff(Probe.Hash, PhPilotCoeff64(Pilot), Slots);

    //
    // The header guarantees Parts * Slots == Count + Remaps. Direct
    // slots select word zero, always readable even with zero remaps
    // because the pilot section occupies at least one padded line.
    //

    Mask = 0ull - (uint64_t)(Slot >= Count);
    Index = (size_t)((Slot - Count) & Mask);
    memcpy(&Remap, Dict->Bytes + Dict->Table + Index * 4, sizeof(Remap));
    return (uint32_t)((Slot & ~Mask) | (Remap & Mask));
}

uint32_t
PhDictPortableSlot(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key
    )
{
    return PhDictSlot(Dict, PhDictPrepare(Dict, Key));
}

static inline
uint32_t
PhDictVerify(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key,
    _In_ uint32_t Slot,
    _In_ uint32_t Width
    )
{
    uint64_t Stored = 0;
    uint32_t Row;
    uint32_t Count = (uint32_t)Dict->Descriptor.Info.NumberOfKeys;
    uint32_t Valid = (uint32_t)(Slot < Count);

    // Never use a corrupt remap as an address, including for prefetch.
    Slot &= 0u - Valid;
    if (Dict->Tags &&
        Dict->Bytes[Dict->Tags + Slot] != PH_ONLINE_JIT_TAG8(Key)) {
        return PH_DICT_MISS;
    }
    memcpy(&Stored, Dict->Bytes + Dict->Keys + Slot * Dict->Stride, Width);
    memcpy(&Row, Dict->Bytes + Dict->Rows + Slot * Dict->RowStride, sizeof(Row));
    Valid &= (uint32_t)(Stored == Key);
    Valid &= (uint32_t)((Dict->Version == 2) | (Row < Count));
    return Row | (Valid - 1u);
}

uint32_t
PhDictFind32(
    _In_ PCPH_DICT Dict,
    _In_ uint32_t Key
    )
{
    if (!Dict || Dict->Descriptor.Info.KeySizeInBytes != sizeof(Key)) {
        return PH_DICT_MISS;
    }
    return PhDictVerify(Dict, Key, PhDictPortableSlot(Dict, Key), 4);
}

uint32_t
PhDictFind64(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key
    )
{
    if (!Dict || Dict->Descriptor.Info.KeySizeInBytes != sizeof(Key)) {
        return PH_DICT_MISS;
    }
    return PhDictVerify(Dict, Key, PhDictPortableSlot(Dict, Key), 8);
}

#define PH_DICT_DISTANCE 32u
#define PH_DICT_BLOCK 256u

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
int32_t
PhDictBatch(
    _In_ PCPH_DICT Dict,
    _In_reads_bytes_opt_(Count * Width) const void *Keys,
    _In_ uint32_t Width,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Rows
    )
{
    PH_ONLINE_JIT_TABLE *Compiled;
    PH_DICT_PROBE Ring[PH_DICT_DISTANCE];
    uint32_t Slots[PH_DICT_BLOCK];
    size_t Index;
    size_t Block;
    size_t Lane;
    size_t Next;
    size_t Offset;
    size_t Step;
    uint64_t Key;
    uint32_t Slot;
    int32_t Status;

    if (!Dict || Width != Dict->Descriptor.Info.KeySizeInBytes ||
        (Count && (!Keys || !Rows)) || Count > SIZE_MAX / Width) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    Compiled = Dict->Compiled;
    Offset = Dict->Tags ? Dict->Tags : Dict->Keys;
    Step = Dict->Tags ? 1 : Dict->Stride;

    while (Count) {
        Block = Count < PH_DICT_BLOCK ? Count : PH_DICT_BLOCK;
        if (Compiled) {
            if (Width == 4) {
                Status = PhOnlineJitIndex32Batch(
                    Compiled, (const uint32_t *)Keys, Block, Slots
                );
            } else {
                Status = PhOnlineJitIndex64Batch(
                    Compiled, (const uint64_t *)Keys, Block, Slots
                );
            }
            if (Status) {
                // Discard partial slots. Retry this block and the remainder
                // portably without changing the handle shared by readers.
                Compiled = NULL;
            }
        }
        if (!Compiled) {
            for (Index = 0; Index < Block && Index < PH_DICT_DISTANCE; Index++) {
                Key = PhDictKey(Keys, Width, Index);
                Ring[Index] = PhDictPrepare(Dict, Key);
                PH_DICT_PREFETCH(Dict->Bytes + Dict->Pilots + Ring[Index].Bucket);
            }
        }

        //
        // Pipeline pilot loads and verification loads independently.
        // A tagged probe fetches only its tag before verification.
        //

        for (Index = 0; Index < Block; Index++) {
            Lane = Index % PH_DICT_DISTANCE;
            Next = Index + PH_DICT_DISTANCE;
            if (!Compiled) {
                Slots[Index] = PhDictSlot(Dict, Ring[Lane]);
                if (Next < Block) {
                    Key = PhDictKey(Keys, Width, Next);
                    Ring[Lane] = PhDictPrepare(Dict, Key);
                    PH_DICT_PREFETCH(Dict->Bytes + Dict->Pilots +
                                     Ring[Lane].Bucket);
                }
            }
            Slot = Slots[Index];
            if (Slot < Dict->Descriptor.Info.NumberOfKeys) {
                PH_DICT_PREFETCH(Dict->Bytes + Offset + Slot * Step);
            }
            if (Index >= PH_DICT_DISTANCE) {
                Lane = Index - PH_DICT_DISTANCE;
                Key = PhDictKey(Keys, Width, Lane);
                Rows[Lane] = PhDictVerify(Dict, Key, Slots[Lane], Width);
            }
        }
        Index = Block > PH_DICT_DISTANCE ? Block - PH_DICT_DISTANCE : 0;
        for (; Index < Block; Index++) {
            Key = PhDictKey(Keys, Width, Index);
            Rows[Index] = PhDictVerify(Dict, Key, Slots[Index], Width);
        }
        Count -= Block;
        Keys = (const uint8_t *)Keys + Block * Width;
        Rows += Block;
    }
    return PH_DICT_SUCCESS;
}

int32_t
PhDictFindBatch32(
    _In_ PCPH_DICT Dict,
    _In_reads_opt_(Count) const uint32_t *Keys,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Rows
    )
{
    return PhDictBatch(Dict, Keys, sizeof(*Keys), Count, Rows);
}

int32_t
PhDictFindBatch64(
    _In_ PCPH_DICT Dict,
    _In_reads_opt_(Count) const uint64_t *Keys,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Rows
    )
{
    return PhDictBatch(Dict, Keys, sizeof(*Keys), Count, Rows);
}

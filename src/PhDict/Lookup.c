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
#define PH_DICT_PREFETCH_WRITE(Address) __builtin_prefetch(Address, 1, 3)
#else
#if defined(_MSC_VER) && defined(_M_X64)
#define PH_DICT_PREFETCH(Address)                      \
    _mm_prefetch((const char *)(Address), _MM_HINT_T0)
#elif defined(_MSC_VER) && defined(_M_ARM64)
#define PH_DICT_PREFETCH(Address) __prefetch(Address)
#else
#define PH_DICT_PREFETCH(Address) ((void)(Address))
#endif
#define PH_DICT_PREFETCH_WRITE(Address) PH_DICT_PREFETCH(Address)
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

//
// Issue write allocations and independent pilot reads together. Verify
// the solver's slots against the exported index before writing any row.
// A corrupt slot must never participate in address arithmetic.
//

int
PhDictPrepareScatter(
    _In_ PCPH_DICT Dict,
    _In_reads_bytes_(Count * Width) const void *Keys,
    _In_ uint32_t Width,
    _In_range_(1, PH_DICT_DISTANCE) size_t Count,
    _In_reads_(Count) const uint32_t *Slots
    )
{
    PH_DICT_PROBE Probes[PH_DICT_DISTANCE];
    size_t Index;

    for (Index = 0; Index < Count; Index++) {
        uint32_t Slot = Slots[Index];
        uint64_t Key = PhDictKey(Keys, Width, Index);

        if (Slot >= Dict->Descriptor.Info.NumberOfKeys) {
            return 0;
        }
        Probes[Index] = PhDictPrepare(Dict, Key);
        PH_DICT_PREFETCH(Dict->Bytes + Dict->Pilots + Probes[Index].Bucket);
        if (Dict->Tags) {
            PH_DICT_PREFETCH_WRITE(Dict->Bytes + Dict->Tags + Slot);
        }
        PH_DICT_PREFETCH_WRITE(Dict->Bytes + Dict->Keys + Slot * Dict->Stride);
        if (Dict->Layout == PH_DICT_LAYOUT_SPLIT ||
            Dict->Layout == PH_DICT_LAYOUT_QUOTIENT_TAG8) {
            PH_DICT_PREFETCH_WRITE(Dict->Bytes + Dict->Rows + (size_t)Slot * 4);
        }
    }
    for (Index = 0; Index < Count; Index++) {
        if (PhDictSlot(Dict, Probes[Index]) != Slots[Index]) {
            return 0;
        }
    }
    return 1;
}

static
uint32_t
PhDictMatchException(
    _In_ PCPH_DICT Dict,
    _In_ uint32_t Slot,
    _In_ uint64_t Key,
    _In_ uint32_t Width
    )
{
    uint32_t Low = 0;
    uint32_t High = Dict->ExceptionCount;

    while (Low < High) {
        uint32_t Mid = Low + (High - Low) / 2;
        const uint8_t *Entry = Dict->Bytes + Dict->Exceptions +
                               (size_t)Mid * (4 + Width);
        uint32_t Candidate;
        uint64_t Stored = 0;

        memcpy(&Candidate, Entry, 4);
        if (Candidate == Slot) {
            memcpy(&Stored, Entry + 4, Width);
            return Stored == Key;
        }
        if (Candidate < Slot) {
            Low = Mid + 1;
        } else {
            High = Mid;
        }
    }
    return 0;
}

//
// A query outside the frame can only match an exception. Mark its
// remainder with an impossible eighth byte so a coincident in-band
// tag cannot turn a truncated delta into a hit.
//

static inline
uint32_t
PhDictFrameTag(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key,
    _Out_ uint64_t *Remainder
    )
{
    uint64_t Delta = Key - Dict->BaseKey;
    uint64_t Mixed = PhDictMixDelta(Dict, Delta);
    uint64_t Outside = (Key < Dict->BaseKey) | (Delta > Dict->DeltaMask);

    *Remainder = Mixed >> 8;
    if (Dict->ExceptionCount) {
        *Remainder |= Outside << 56;
        Mixed ^= (Mixed ^ PH_ONLINE_JIT_TAG8(Key)) & (0ull - Outside);
        Outside = Key < Dict->BaseKey;
    }

    //
    // Bit eight rejects a query outside the representable range.
    //

    return (uint8_t)Mixed | ((uint32_t)Outside << 8);
}

static inline
uint32_t
PhDictFrameRow(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key,
    _In_ uint32_t Slot,
    _In_ uint64_t Remainder,
    _In_ uint32_t Width,
    _In_ uint32_t Exceptions
    )
{
    const uint8_t *Address = Dict->Bytes + Dict->Rows + Slot * Dict->Stride;
    uint64_t Stored;
    uint32_t Row;
    uint32_t Valid;

    //
    // End each load at the end of its field. The leading bytes are
    // always readable (at least the tag section precedes the records).
    // Two shifts handle a zero-byte remainder without shifting by 64.
    //

    memcpy(&Stored, Address - 8, 8);
    memcpy(&Row, Address + Dict->RowBytes - 4, 4);
    Row >>= 8 * (4 - Dict->RowBytes);
    Stored >>= 8 * (7 - Dict->RemBytes);
    Valid = (Stored >> 8) == Remainder;
    if (Exceptions &&
        (Dict->Bytes[Dict->Bitmap + Slot / 8] & (1u << (Slot % 8)))) {
        Valid = PhDictMatchException(Dict, Slot, Key, Width);
    }
    return Row | (Valid - 1u);
}

static inline
uint32_t
PhDictFullRow(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key,
    _In_ uint32_t Slot,
    _In_ uint32_t Width,
    _In_ uint32_t Layout
    )
{
    uint64_t Stored = 0;
    uint32_t Row;
    uint32_t Count = (uint32_t)Dict->Descriptor.Info.NumberOfKeys;
    uint32_t Valid = 1;

    if (Slot >= Count) {
        return PH_DICT_MISS;
    }
    if (Layout == PH_DICT_LAYOUT_COMPACT12 ||
        Layout == PH_DICT_LAYOUT_PACKED) {
        const uint8_t *Record = Dict->Bytes + Dict->Keys + Slot * Dict->Stride;

        memcpy(&Stored, Record, Width);
        memcpy(&Row, Record + Width, 4);
    } else {
        memcpy(&Stored, Dict->Bytes + Dict->Keys + (size_t)Slot * Width, Width);
        memcpy(&Row, Dict->Bytes + Dict->Rows + (size_t)Slot * 4, 4);
        Valid &= (Dict->Version == 2) | (Row < Count);
    }
    Valid &= (uint32_t)(Stored == Key);
    return Row | (Valid - 1u);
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
    if (Dict->Tags) {
        uint64_t Remainder;
        uint8_t Tag;

        if (Slot >= Dict->Descriptor.Info.NumberOfKeys) {
            return PH_DICT_MISS;
        }
        Tag = Dict->Bytes[Dict->Tags + Slot];
        if (Dict->Layout == PH_DICT_LAYOUT_BYTEPACKED) {
            if (Tag != PhDictFrameTag(Dict, Key, &Remainder)) {
                return PH_DICT_MISS;
            }
            return PhDictFrameRow(Dict, Key, Slot, Remainder, Width,
                                  Dict->ExceptionCount);
        }
        if (Tag != PH_ONLINE_JIT_TAG8(Key)) {
            return PH_DICT_MISS;
        }
    }
    return PhDictFullRow(Dict, Key, Slot, Width, Dict->Layout);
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

//
// Ashton Six, "A Hash Table for Data-Intensive Work" (IkeaHT,
// Consurgent, December 2026), inspired this staged lookup.
// https://consurgent.net/blog/2026-12-31-a-hash-table-for-data-intensive-work/
// Ross (2004) explains why a selection vector avoids unpredictable
// branches in mixed streams. As in Cleary (1984), reuse information
// already available at verification time. Here the tag holds eight
// key bits. Only PFOR exceptions (Zukowski et al., 2006) need a
// separate full-key search.
//

static inline
_Success_(return != 0)
uint32_t
PhDictSelect(
    _In_ PCPH_DICT Dict,
    _In_ uint64_t Key,
    _In_ uint32_t Slot,
    _In_ int Frame,
    _When_(Frame != 0, _Out_) uint64_t *Remainder
    )
{
    uint32_t Tag;

    //
    // Reject a corrupt remap before indexing even the tag section.
    //

    if (Slot >= Dict->Descriptor.Info.NumberOfKeys) {
        return 0;
    }
    Tag = Frame ? PhDictFrameTag(Dict, Key, Remainder) :
                  PH_ONLINE_JIT_TAG8(Key);
    return Dict->Bytes[Dict->Tags + Slot] == Tag;
}

static inline
void
PhDictRetire(
    _In_ PCPH_DICT Dict,
    _In_ const void *Keys,
    _In_ uint32_t Width,
    _In_ size_t Matches,
    _In_reads_(Matches) const uint32_t *Survivors,
    _In_ const uint32_t *Slots,
    _When_(Frame != 0, _In_) const uint64_t *Remainders,
    _In_ int Frame,
    _Inout_ uint32_t *Rows
    )
{
    size_t Index;
    uint32_t Slot;
    uint32_t Lane;

    for (Index = 0; Index < Matches; Index++) {
        Slot = Slots[Survivors[Index]];
        PH_DICT_PREFETCH(Dict->Bytes + Dict->Keys + Slot * Dict->Stride);
        if (!Frame) {
            PH_DICT_PREFETCH(Dict->Bytes + Dict->Rows + (size_t)Slot * 4);
        } else if (Dict->ExceptionCount) {
            PH_DICT_PREFETCH(Dict->Bytes + Dict->Bitmap + Slot / 8);
        }
    }

    //
    // Stage 3. Only surviving lanes read payloads. Mask mismatches.
    //

    if (!Frame) {
        for (Index = 0; Index < Matches; Index++) {
            uint64_t Stored = 0;
            uint32_t Row;
            uint32_t Valid;

            Lane = Survivors[Index];
            Slot = Slots[Lane];
            memcpy(&Stored, Dict->Bytes + Dict->Keys + (size_t)Slot * Width,
                   Width);
            memcpy(&Row, Dict->Bytes + Dict->Rows + (size_t)Slot * 4, 4);
            Valid = Stored == PhDictKey(Keys, Width, Lane);
            Rows[Lane] = Row | (Valid - 1u);
        }
    } else if (!Dict->ExceptionCount) {
        for (Index = 0; Index < Matches; Index++) {
            Lane = Survivors[Index];
            Slot = Slots[Lane];
            Rows[Lane] = PhDictFrameRow(Dict, 0, Slot,
                                        Remainders[Lane], Width, 0);
        }
    } else {
        for (Index = 0; Index < Matches; Index++) {
            uint64_t Key;

            Lane = Survivors[Index];
            Slot = Slots[Lane];
            Key = PhDictKey(Keys, Width, Lane);
            Rows[Lane] = PhDictFrameRow(Dict, Key, Slot,
                                        Remainders[Lane], Width, 1);
        }
    }
}

//
// Specialize by key width and tag presence. Keep pilot prefetch,
// slot production and selection in one loop, one window apart.
//

#if defined(_MSC_VER)
#define PH_DICT_INLINE static __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define PH_DICT_INLINE static inline __attribute__((always_inline))
#else
#define PH_DICT_INLINE static inline
#endif

PH_DICT_INLINE
void
PhDictProbeBlock(
    _In_ PCPH_DICT Dict,
    _In_ const void *Keys,
    _In_ uint32_t Width,
    _In_range_(1, PH_DICT_BLOCK) size_t Block,
    _In_opt_ PH_ONLINE_JIT_TABLE *Compiled,
    _When_(Compiled != NULL, _In_reads_(Block))
    _When_(Compiled == NULL, _Out_writes_(Block)) uint32_t *Slots,
    _Out_writes_(Block) uint32_t *Rows,
    _In_ uint32_t Layout
    )
{
    uint32_t Survivors[PH_DICT_BLOCK];
    uint64_t Remainders[PH_DICT_BLOCK];
    int Frame = Layout == PH_DICT_LAYOUT_BYTEPACKED;
    int Tagged = Frame || Layout == PH_DICT_LAYOUT_QUOTIENT_TAG8;
    uint32_t Matches = 0;
    PH_DICT_PROBE Ring[PH_DICT_DISTANCE];
    size_t Index;
    size_t Lane;
    size_t Next;
    const uint8_t *Section;
    size_t Step;
    int Split;
    uint64_t Key;
    uint32_t Slot;

    //
    // A second prefetch costs more than it saves for tiny split images.
    //

    Split = Layout == PH_DICT_LAYOUT_SPLIT && Dict->Size > 32u * 1024u;
    Section = Dict->Bytes + (Tagged ? Dict->Tags : Dict->Keys);
    Step = Tagged ? 1 : Dict->Stride;

    if (!Compiled) {
        for (Index = 0; Index < Block && Index < PH_DICT_DISTANCE; Index++) {
            Key = PhDictKey(Keys, Width, Index);
            Ring[Index] = PhDictPrepare(Dict, Key);
            PH_DICT_PREFETCH(Dict->Bytes + Dict->Pilots + Ring[Index].Bucket);
        }
    }

    //
    // Stage 1. Overlap portable pilot reads with tag prefetches.
    // Untagged layouts select every lane, so use the slots directly.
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
            PH_DICT_PREFETCH(Section + Slot * Step);
            if (Split) {
                PH_DICT_PREFETCH(Dict->Bytes + Dict->Rows +
                                 (size_t)Slot * 4);
            }
        }

        //
        // Stage 2. Leave each output at MISS until verified. A rejected
        // lane adds zero so the next lane reuses its selection entry.
        // Untagged lanes retire directly.
        //

        if (Index >= PH_DICT_DISTANCE) {
            Lane = Index - PH_DICT_DISTANCE;
            Key = PhDictKey(Keys, Width, Lane);
            if (Tagged) {
                Rows[Lane] = PH_DICT_MISS;
                Survivors[Matches] = (uint32_t)Lane;
                Matches += PhDictSelect(Dict, Key, Slots[Lane], Frame,
                                        &Remainders[Lane]);
            } else {
                Rows[Lane] = PhDictFullRow(Dict, Key, Slots[Lane],
                                           Width, Layout);
            }
        }
    }
    Index = Block > PH_DICT_DISTANCE ? Block - PH_DICT_DISTANCE : 0;
    do {
        Key = PhDictKey(Keys, Width, Index);
        if (Tagged) {
            Rows[Index] = PH_DICT_MISS;
            Survivors[Matches] = (uint32_t)Index;
            Matches += PhDictSelect(Dict, Key, Slots[Index], Frame,
                                    &Remainders[Index]);
        } else {
            Rows[Index] = PhDictFullRow(Dict, Key, Slots[Index],
                                       Width, Layout);
        }
    } while (++Index < Block);
    if (Matches) {
        PhDictRetire(Dict, Keys, Width, Matches, Survivors, Slots,
                     Remainders, Frame, Rows);
    }
}

PH_DICT_INLINE
int32_t
_Success_(return == PH_DICT_SUCCESS)
PhDictBatch(
    _In_ PCPH_DICT Dict,
    _In_reads_bytes_opt_(Count * Width) const void *Keys,
    _In_ uint32_t Width,
    _In_ size_t Count,
    _Out_writes_opt_(Count) uint32_t *Rows
    )
{
    PH_ONLINE_JIT_TABLE *Compiled;
    uint32_t Slots[PH_DICT_BLOCK];
    size_t Block;
    int32_t Status;

    if (!Dict || Width != Dict->Descriptor.Info.KeySizeInBytes ||
        (Count && (!Keys || !Rows)) || Count > SIZE_MAX / Width) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    Compiled = Dict->Compiled;
    while (Count) {
        Block = Count < PH_DICT_BLOCK ? Count : PH_DICT_BLOCK;
        if (Compiled) {
            Status = PhDictIndexBatch(Compiled, Keys, Width, Block, Slots);
            if (Status) {
                // Discard partial slots. Retry this block and the remainder
                // portably without changing the handle shared by readers.
                Compiled = NULL;
            }
        }
        if (Dict->Layout == PH_DICT_LAYOUT_BYTEPACKED) {
            PhDictProbeBlock(Dict, Keys, Width, Block, Compiled, Slots,
                             Rows, PH_DICT_LAYOUT_BYTEPACKED);
        } else if (Dict->Tags) {
            PhDictProbeBlock(Dict, Keys, Width, Block, Compiled, Slots,
                             Rows, PH_DICT_LAYOUT_QUOTIENT_TAG8);
        } else if (Dict->Layout == PH_DICT_LAYOUT_SPLIT) {
            PhDictProbeBlock(Dict, Keys, Width, Block, Compiled, Slots,
                             Rows, PH_DICT_LAYOUT_SPLIT);
        } else {
            //
            // Packed and Compact12 differ only in stride.
            //

            PhDictProbeBlock(Dict, Keys, Width, Block, Compiled, Slots,
                             Rows, PH_DICT_LAYOUT_PACKED);
        }
        Count -= Block;
        Keys = (const uint8_t *)Keys + Block * Width;
        Rows += Block;
    }
    return PH_DICT_SUCCESS;
}

_Success_(return == PH_DICT_SUCCESS)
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

_Success_(return == PH_DICT_SUCCESS)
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

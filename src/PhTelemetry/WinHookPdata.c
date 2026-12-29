/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookPdata.c

Abstract:

    XorShiftMultiplyRX bucket pilots for fixed sets of unwind RVAs, slab
    granules and hotpatch lines. Only the builders use the C runtime.

--*/

#include "WinHookPdata.h"

#include <stdlib.h>
#include <string.h>

#define PH_MAX_BUCKET 32
#define PH_SEED_ATTEMPTS 32
#define PH_PILOT_ATTEMPTS 4096
#define PH_MAX_KEYS (1u << 28)

typedef struct _PH_BUCKET {
    uint32_t Head;
    uint32_t Count;
    uint32_t Next;
} PH_BUCKET, *PPH_BUCKET;

//
// Use the scalar XorShiftMultiplyRX family at both levels. Derive a
// nonzero distance from each seed so aligned keys and high address bits
// participate in the fold before the odd multiply. Retain all 64 bits
// until selecting the high bucket or slot bits.
//

static
uint32_t
PhXorShiftMultiplyRX(
    _In_ uint64_t Key,
    _In_ uint64_t Seed,
    _In_ uint32_t Shift
    )
{
    uint32_t XorShift = 1 + (uint32_t)((Seed >> 36) & 31);
    uint64_t Folded = Key ^ (Key >> XorShift);

    return (uint32_t)((Folded * (Seed | 1)) >> Shift);
}

uint32_t
PhLookupPilot(
    _In_ const PH_PILOT_TABLE *Table,
    _In_ uint64_t Key
    )
{
    uint32_t Bucket;
    uint32_t Slot;
    uint32_t Ordinal;

    if (!Table->Pilots) {
        return UINT32_MAX;
    }
    Bucket = PhXorShiftMultiplyRX(Key, Table->Seed, Table->BucketShift);
    Slot = PhXorShiftMultiplyRX(Key, Table->Pilots[Bucket],
                                Table->SlotShift);
    Ordinal = Table->Slots[Slot];
    if (Ordinal == UINT32_MAX || Table->Keys[Ordinal] != Key) {
        return UINT32_MAX;
    }
    return Ordinal;
}

void
PhFreePilot(
    _Inout_ PPH_PILOT_TABLE Table
    )
{
    free(Table->Keys);
    free(Table->Pilots);
    free(Table->Slots);
    memset(Table, 0, sizeof(*Table));
}

//
// Partition the ordinals, then visit the largest buckets first using a
// counting sort. Mark slots in place and undo only this bucket on a
// collision. A different first multiplier redistributes difficult sets.
//

static
int
PhPlaceKeys(
    _Inout_ PPH_PILOT_TABLE Table,
    _In_ uint32_t Count,
    _In_ uint32_t BucketCount,
    _Inout_ PPH_BUCKET Buckets,
    _Inout_ uint32_t *Next
    )
{
    uint32_t Heads[PH_MAX_BUCKET + 1];
    uint32_t Taken[PH_MAX_BUCKET];
    uint32_t Size;
    uint32_t Index;
    uint32_t Id;
    uint32_t Slot;
    uint32_t Attempt;
    uint32_t Used;
    uint64_t Pilot;
    PPH_BUCKET Bucket;

    memset(Buckets, 0, BucketCount * sizeof(*Buckets));
    memset(Heads, 0xff, sizeof(Heads));
    for (Index = 0; Index < Count; Index++) {
        //
        // Zero hashes to slot zero under every pilot. Claim it before
        // any bucket can place another key there.
        //

        if (!Table->Keys[Index]) {
            if (Table->Slots[0] != UINT32_MAX) {
                return 0;
            }
            Table->Slots[0] = Index;
            continue;
        }
        Id = PhXorShiftMultiplyRX(Table->Keys[Index], Table->Seed,
                                  Table->BucketShift);
        Bucket = &Buckets[Id];
        if (++Bucket->Count > PH_MAX_BUCKET) {
            return 0;
        }
        Next[Index] = Bucket->Head;
        Bucket->Head = Index;
    }
    for (Id = 0; Id < BucketCount; Id++) {
        Size = Buckets[Id].Count;
        Buckets[Id].Next = Heads[Size];
        Heads[Size] = Id;
    }
    for (Size = PH_MAX_BUCKET; Size; Size--) {
        for (Id = Heads[Size]; Id != UINT32_MAX; Id = Buckets[Id].Next) {
            Pilot = Table->Seed;
            for (Attempt = 0; Attempt < PH_PILOT_ATTEMPTS; Attempt++) {
                Pilot += UINT64_C(0x9e3779b97f4a7c16);
                Index = Buckets[Id].Head;
                for (Used = 0; Used < Size; Used++) {
                    Slot = PhXorShiftMultiplyRX(Table->Keys[Index], Pilot,
                                                Table->SlotShift);
                    if (Table->Slots[Slot] != UINT32_MAX) {
                        break;
                    }
                    Table->Slots[Slot] = Index;
                    Taken[Used] = Slot;
                    Index = Next[Index];
                }
                if (Used == Size) {
                    break;
                }
                while (Used) {
                    Table->Slots[Taken[--Used]] = UINT32_MAX;
                }
            }
            if (Attempt == PH_PILOT_ATTEMPTS) {
                return 0;
            }
            Table->Pilots[Id] = Pilot;
        }
    }
    return 1;
}

static
int
PhSolvePilot(
    _Inout_ PPH_PILOT_TABLE Table,
    _In_ uint32_t Count
    )
{
    uint32_t Slots = 4;
    uint32_t Shift = 62;
    uint32_t Attempt;
    uint32_t *Next;
    PPH_BUCKET Buckets;
    int Success = 0;

    while (Slots < Count + Count / 2) {
        Slots *= 2;
        Shift--;
    }
    Table->SlotShift = Shift;
    Table->BucketShift = Shift + 1;
    Table->Pilots = calloc(Slots / 2, sizeof(*Table->Pilots));
    Table->Slots = malloc(Slots * sizeof(*Table->Slots));
    Buckets = malloc((Slots / 2) * sizeof(*Buckets));
    Next = malloc(Count * sizeof(*Next));
    if (Table->Pilots && Table->Slots && Buckets && Next) {
        for (Attempt = 0; Attempt < PH_SEED_ATTEMPTS; Attempt++) {
            Table->Seed = UINT64_C(0xd6e8feb86659fd93) +
                          Attempt * UINT64_C(0xa0761d6478bd642e);
            memset(Table->Slots, 0xff, Slots * sizeof(*Table->Slots));
            if (PhPlaceKeys(Table, Count, Slots / 2, Buckets, Next)) {
                Success = 1;
                break;
            }
        }
    }
    free(Buckets);
    free(Next);
    return Success;
}

int
PhBuildPilot(
    _Out_ PPH_PILOT_TABLE Table,
    _In_reads_(Count) const uint64_t *Keys,
    _In_ uint32_t Count
    )
{
    memset(Table, 0, sizeof(*Table));
    if (!Count) {
        return 1;
    }
    if (!Keys || Count > PH_MAX_KEYS) {
        return 0;
    }
    Table->Keys = malloc(Count * sizeof(*Keys));
    if (!Table->Keys) {
        return 0;
    }
    memcpy(Table->Keys, Keys, Count * sizeof(*Keys));
    if (!PhSolvePilot(Table, Count)) {
        PhFreePilot(Table);
        return 0;
    }
    return 1;
}

//
// PE32+ fields are little-endian and may be unaligned. All offsets below
// are RVAs in a mapped image, never offsets in a raw file.
//

static
uint32_t
PhWord(
    _In_ const uint8_t *Data
    )
{
    return Data[0] | ((uint32_t)Data[1] << 8) |
           ((uint32_t)Data[2] << 16) | ((uint32_t)Data[3] << 24);
}

static
uint64_t
PhAddress(
    _In_ const uint8_t *Data
    )
{
    return PhWord(Data) | ((uint64_t)PhWord(Data + 4) << 32);
}

static
int
PhReadable(
    _In_opt_ const PH_PDATA_READER *Reader,
    _In_ const void *Address,
    _In_ size_t Size
    )
{
    return !Reader || Reader->Readable(Reader->Context, Address, Size);
}

static
int
PhDirectoryReadable(
    _Inout_opt_ PH_PDATA_READER *Reader,
    _In_ const void *Address,
    _In_ size_t Size
    )
{
    if (Reader && !PhReadable(Reader, Address, Size)) {
        Reader->DirectoryBlocked = 1;
        return 0;
    }
    return 1;
}

static
int
PhReadDirectory(
    _Inout_ PPH_PDATA_INDEX Index,
    _In_reads_bytes_(Size) const uint8_t *Image,
    _In_ size_t Size,
    _Inout_opt_ PH_PDATA_READER *Reader
    )
{
    const uint8_t *Nt;
    const uint8_t *Optional;
    const uint8_t *Directory;
    uint32_t Offset;
    uint32_t Machine;
    uint32_t Bytes;
    uint32_t Length;
    uint32_t Directories;
    uint32_t Stride;

    if (!Image || Size < 64 || !PhDirectoryReadable(Reader, Image, 64) ||
        (PhWord(Image) & 0xffff) != 0x5a4d) {
        return 0;
    }
    Offset = PhWord(Image + 60);
    if (Offset > Size - 24 || !PhDirectoryReadable(Reader, Image + Offset, 24)) {
        return 0;
    }
    Nt = Image + Offset;
    Length = PhWord(Nt + 20) & 0xffff;
    Machine = PhWord(Nt + 4) & 0xffff;
    if (PhWord(Nt) != 0x4550 || (Machine != 0x8664 && Machine != 0xaa64) ||
        Length < 144 || Length > Size - Offset - 24) {
        return 0;
    }
    Optional = Nt + 24;
    if (!PhDirectoryReadable(Reader, Optional, Length)) {
        return 0;
    }
    Index->Size = PhWord(Optional + 56);
    Directories = PhWord(Optional + 108);
    if ((PhWord(Optional) & 0xffff) != 0x20b || Index->Size > Size ||
        Index->Size < (size_t)Offset + 24 + Length ||
        Directories < 4 || Directories > (Length - 112) / 8) {
        return 0;
    }
    Index->Image = Image;
    Index->Arm64 = Machine == 0xaa64;
    Directory = Optional + 112 + 3 * 8;

    //
    // A hybrid image has an AMD64 header. The load config contains a VA
    // at offset 200, whereas CHPEv2 ExtraRFETable itself is an RVA.
    // Accept both relocated images and read-only unrelocated mappings.
    //

    if (!Index->Arm64 && Directories > 10) {
        const uint8_t *Config = Optional + 112 + 10 * 8;
        uint64_t Address;
        uint64_t Rva;

        Offset = PhWord(Config);
        Bytes = PhWord(Config + 4);
        if (Bytes && (!Offset || Offset >= Index->Size ||
                      Bytes > Index->Size - Offset)) {
            return 0;
        }
        if (Bytes >= 208) {
            if (!PhDirectoryReadable(Reader, Image + Offset, 208) ||
                PhWord(Image + Offset) < 208) {
                return 0;
            }
            Address = PhAddress(Image + Offset + 200);
            if (Address) {
                Rva = Address - (uintptr_t)Image;
                if (Rva >= Index->Size) {
                    Rva = Address - PhAddress(Optional + 24);
                }
                if (Rva > Index->Size - 72 ||
                    !PhDirectoryReadable(Reader, Image + Rva, 72) ||
                    PhWord(Image + Rva) != 2) {
                    return 0;
                }
                Directory = Image + Rva + 64;
                Index->Arm64 = 1;
            }
        }
    }
    Offset = PhWord(Directory);
    Bytes = PhWord(Directory + 4);
    Stride = Index->Arm64 ? 8 : 12;
    if (!Offset || (Offset & 3) || !Bytes || Bytes % Stride ||
        Offset >= Index->Size || Bytes > Index->Size - Offset ||
        Bytes / Stride > PH_MAX_KEYS ||
        !PhDirectoryReadable(Reader, Image + Offset, Bytes)) {
        return 0;
    }
    Index->Records = Image + Offset;
    Index->Count = Bytes / Stride;
    return 1;
}

void
PhFreePdata(
    _Inout_ PPH_PDATA_INDEX Index
    )
{
    PhFreePilot(&Index->Starts);
    free(Index->Ends);
    free(Index->Directory);
    memset(Index, 0, sizeof(*Index));
}

int
PhBuildPdata(
    _Out_ PPH_PDATA_INDEX Index,
    _In_reads_bytes_(Size) const uint8_t *Image,
    _In_ size_t Size,
    _Inout_opt_ PH_PDATA_READER *Reader
    )
{
    const uint8_t *Record;
    uint32_t Limit;
    uint32_t Block = 0;
    uint32_t Ordinal;
    uint32_t Previous = 0;
    uint32_t Begin;
    uint32_t End;
    uint32_t Data;
    uint32_t Words;

    memset(Index, 0, sizeof(*Index));
    if (Reader) {
        Reader->DirectoryBlocked = 0;
    }
    if (!PhReadDirectory(Index, Image, Size, Reader)) {
        goto Error;
    }
    Limit = ((Index->Size - 1) >> 8) + 1;
    Index->Directory = malloc((Limit + 1) * sizeof(*Index->Directory));
    Index->Ends = malloc(Index->Count * sizeof(*Index->Ends));
    Index->Starts.Keys = malloc(Index->Count * sizeof(*Index->Starts.Keys));
    if (!Index->Directory || !Index->Ends || !Index->Starts.Keys) {
        goto Error;
    }
    Record = Index->Records;
    for (Ordinal = 0; Ordinal < Index->Count; Ordinal++) {
        Begin = PhWord(Record);
        if (Begin < Previous || Begin >= Index->Size) {
            goto Error;
        }
        if (Index->Arm64) {
            if (Begin & 3) {
                goto Error;
            }
            Data = PhWord(Record + 4);
            if (Data & 3) {
                Words = (Data >> 2) & 0x7ff;
            } else {
                if (!Data || Data > Index->Size - 4 ||
                    !PhReadable(Reader, Image + Data, 4)) {
                    goto Error;
                }
                Words = PhWord(Image + Data) & 0x3ffff;
            }
            End = Begin + Words * 4;
            Record += 8;
        } else {
            //
            // Preserve each secondary range, including CHAININFO. The
            // prefix validator rejects the chain flag but its bytes must
            // never be classified as a leaf or as free padding.
            //

            End = PhWord(Record + 4);
            Data = PhWord(Record + 8);
            if (!Data || (Data & 3) || Data > Index->Size - 4 ||
                !PhReadable(Reader, Image + Data, 4)) {
                goto Error;
            }
            Words = Image[Data + 2];
            if (Image[Data] & 0x20) {
                Words = ((Words + 1) & ~1u) + 6;
            }
            if (Words * 2 > Index->Size - Data - 4 ||
                (Words && !PhReadable(Reader, Image + Data, 4 + Words * 2))) {
                goto Error;
            }
            Record += 12;
        }
        if (End <= Begin || End > Index->Size) {
            goto Error;
        }
        while (Block <= (Begin >> 8)) {
            Index->Directory[Block++] = Ordinal;
        }
        Index->Starts.Keys[Ordinal] = Begin;
        Index->Ends[Ordinal] = Previous = End;
    }
    while (Block <= Limit) {
        Index->Directory[Block++] = Index->Count;
    }
    if (PhSolvePilot(&Index->Starts, Index->Count)) {
        return 1;
    }

Error:
    PhFreePdata(Index);
    return 0;
}

//
// At most 256 distinct starts in a block. The preceding ordinal also
// covers a carry from any earlier block, including across empty blocks.
//

static
uint32_t
PhPredecessor(
    _In_ const PH_PDATA_INDEX *Index,
    _In_ uint32_t Rva
    )
{
    uint32_t Block = Rva >> 8;
    uint32_t Low = Index->Directory[Block];
    uint32_t High = Index->Directory[Block + 1];
    uint32_t Mid;

    while (Low < High) {
        Mid = (Low + High) >> 1;
        if (Index->Starts.Keys[Mid] <= Rva) {
            Low = Mid + 1;
        } else {
            High = Mid;
        }
    }
    return Low - 1;
}

const void *
PhLookupPdata(
    _In_ const PH_PDATA_INDEX *Index,
    _In_ uint32_t Rva
    )
{
    uint32_t Ordinal;

    if (Rva >= Index->Size) {
        return NULL;
    }
    Ordinal = PhLookupPilot(&Index->Starts, Rva);
    if (Ordinal == UINT32_MAX) {
        Ordinal = PhPredecessor(Index, Rva);
        if (Ordinal == UINT32_MAX || Rva >= Index->Ends[Ordinal]) {
            return NULL;
        }
    }
    return Index->Records + Ordinal * (Index->Arm64 ? 8 : 12);
}

uint32_t
PhPdataPad(
    _In_ const PH_PDATA_INDEX *Index,
    _In_ uint32_t Rva,
    _In_ size_t Available
    )
{
    uint32_t Previous;
    uint32_t Gap;
    uint32_t Distance;
    uint8_t Byte;

    if (Rva < 6 || Rva >= Index->Size || Available < 6 || Index->Arm64) {
        return 0;
    }
    Previous = PhPredecessor(Index, Rva - 1);
    if (Previous == UINT32_MAX) {
        return 0;
    }
    Gap = Rva - Index->Ends[Previous];
    if (Gap < 5 || Gap > 15 || Gap >= Available) {
        return 0;
    }
    for (Distance = 1; Distance <= Gap; Distance++) {
        Byte = Index->Image[Rva - Distance];
        if (Byte != 0xcc && (Distance > 5 || Byte != 0x90)) {
            return 0;
        }
    }
    return 5;
}

typedef struct _PH_CODE_LINK {
    PH_CODE_RANGE Range;
    uint32_t Owner;
    uint32_t Next;
} PH_CODE_LINK, *PPH_CODE_LINK;

void
PhFreeCodeIndex(
    _Inout_ PPH_CODE_INDEX Index
    )
{
    PhFreePilot(&Index->Lines);
    free(Index->Links);
    free(Index->Heads);
    memset(Index, 0, sizeof(*Index));
}

static
int
PhCompareLines(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    uint64_t A = *(const uint64_t *)Left;
    uint64_t B = *(const uint64_t *)Right;

    return (A > B) - (A < B);
}

int
PhBuildCodeIndex(
    _Out_ PPH_CODE_INDEX Index,
    _In_reads_(Count) const PH_CODE_RANGE *Ranges,
    _In_ uint32_t Count,
    _In_ uint32_t Shift
    )
{
    uint64_t *Keys;
    uint64_t Last;
    uint64_t Line;
    uint64_t Total = 0;
    uint32_t Item;
    uint32_t Unique;
    uint32_t Used = 0;

    memset(Index, 0, sizeof(*Index));
    if ((Shift != 4 && Shift != 16) || (Count && !Ranges)) {
        return 0;
    }
    Index->Shift = Shift;
    if (!Count) {
        return 1;
    }
    for (Item = 0; Item < Count; Item++) {
        Last = Ranges[Item].Address + Ranges[Item].Size - 1;
        if (!Ranges[Item].Size || Last < Ranges[Item].Address) {
            return 0;
        }
        Total += (Last >> Shift) - (Ranges[Item].Address >> Shift) + 1;
        if (Total > PH_MAX_KEYS || Total > SIZE_MAX / sizeof(*Index->Links)) {
            return 0;
        }
    }
    Keys = malloc((size_t)Total * sizeof(*Keys));
    if (!Keys) {
        return 0;
    }
    for (Item = 0; Item < Count; Item++) {
        Last = (Ranges[Item].Address + Ranges[Item].Size - 1) >> Shift;
        for (Line = Ranges[Item].Address >> Shift; Line <= Last; Line++) {
            Keys[Used++] = Line;
        }
    }
    qsort(Keys, Used, sizeof(*Keys), PhCompareLines);
    Unique = 1;
    for (Item = 1; Item < Used; Item++) {
        if (Keys[Item] != Keys[Unique - 1]) {
            Keys[Unique++] = Keys[Item];
        }
    }
    Index->Heads = calloc(Unique, sizeof(*Index->Heads));
    Index->Links = malloc(Used * sizeof(*Index->Links));
    if (!Index->Heads || !Index->Links ||
        !PhBuildPilot(&Index->Lines, Keys, Unique)) {
        free(Keys);
        PhFreeCodeIndex(Index);
        return 0;
    }
    free(Keys);
    return 1;
}

void
PhAddCodeRange(
    _Inout_ PPH_CODE_INDEX Index,
    _In_ const PH_CODE_RANGE *Range,
    _In_ uint32_t Owner
    )
{
    uint64_t Last = (Range->Address + Range->Size - 1) >> Index->Shift;
    uint64_t Line;
    uint32_t Item;
    PPH_CODE_LINK Link;

    for (Line = Range->Address >> Index->Shift; Line <= Last; Line++) {
        Item = PhLookupPilot(&Index->Lines, Line);
        Link = &Index->Links[Index->Used++];
        Link->Range = *Range;
        Link->Owner = Owner;
        Link->Next = Index->Heads[Item];
        Index->Heads[Item] = Index->Used;
    }
}

uint32_t
PhLookupCode(
    _In_ const PH_CODE_INDEX *Index,
    _In_ uint64_t Rip
    )
{
    uint32_t Item;
    uint32_t Head;
    const PH_CODE_LINK *Link;

    //
    // Slabs are allocation-granularity aligned. A 16-byte line can
    // intersect at most four disjoint five-byte landing pads.
    //

    Item = PhLookupPilot(&Index->Lines, Rip >> Index->Shift);
    if (Item != UINT32_MAX) {
        Head = Index->Heads[Item];
        while (Head) {
            Link = &Index->Links[Head - 1];
            if (Rip - Link->Range.Address < Link->Range.Size) {
                return Link->Owner;
            }
            Head = Link->Next;
        }
    }
    return UINT32_MAX;
}

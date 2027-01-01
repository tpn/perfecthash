/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    PhDict.c

Abstract:

    Build and open little-endian PHDICT images. Only fixed-width integers
    go on disk. Derive every section offset from the checked geometry.

--*/

#include "PhDictInternal.h"
#include <stdlib.h>
#include <string.h>

typedef struct _PH_DICT_HEADER {
    char Magic[8];
    uint32_t Version;
    uint32_t Endian;
    uint32_t HashAbi;
    uint32_t Count;
    uint32_t Parts;
    uint32_t Buckets;
    uint32_t Slots;
    uint32_t Remaps;
    uint64_t Seed;
    uint64_t Bytes;
    uint32_t Layout;
    uint32_t Reserved[15];
    uint64_t Checksum;
} PH_DICT_HEADER, *PPH_DICT_HEADER;

#define PH_DICT_V1_SIZE 64u
#define PH_DICT_ENDIAN 0x01020304u
#define PH_DICT_HASH_ABI 2u

//
// Version 3 uses the first five reserved words of the version 2 header.
//

enum {
    PhDictRemBytes,
    PhDictRowBytes,
    PhDictBaseLow,
    PhDictBaseHigh,
    PhDictExceptionCount,
    PhDictUsedWords
};

// Check the wire ABI even when MSVC compiles in legacy C mode.
typedef char PH_DICT_CHECK_V1[offsetof(PH_DICT_HEADER, Layout) == 56 ? 1 : -1];
typedef char PH_DICT_CHECK_V2[
    offsetof(PH_DICT_HEADER, Checksum) == 120 &&
    sizeof(PH_DICT_HEADER) == 128 ? 1 : -1
];
// ABI 4 retains the Pilot layout stored in dictionary images.
typedef char PH_DICT_CHECK_ABI[PH_ONLINE_JIT_HASH_ABI_VERSION == 4 ? 1 : -1];

static
int
PhDictLittleEndian(
    void
    )
{
    const uint32_t One = 1;
    return *(const unsigned char *)&One == 1;
}

static
uint64_t
PhDictChecksum(
    _In_reads_bytes_(Length) const void *Data,
    _In_ size_t Length
    )
{
    const uint8_t *Bytes = (const uint8_t *)Data;
    uint64_t Sum = UINT64_C(14695981039346656037);
    size_t Index;

    for (Index = 0; Index < Length; Index++) {
        Sum = (Sum ^ Bytes[Index]) * UINT64_C(1099511628211);
    }
    return Sum;
}

static
uint64_t
PhDictAlign(
    _In_ uint64_t Offset,
    _In_ uint64_t Alignment
    )
{
    return (Offset + Alignment - 1) & ~(Alignment - 1);
}

static
int
PhDictSetLayout(
    _Inout_ PPH_DICT Dict,
    _In_ const PH_DICT_HEADER *Header,
    _In_ uint32_t Width
    )
{
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR *Descriptor = &Dict->Descriptor;
    PH_ONLINE_JIT_TABLE_INFO *Info = &Descriptor->Info;
    uint64_t Count = Header->Count;
    uint64_t Buckets = (uint64_t)Header->Parts * Header->Buckets;
    uint64_t Slots = (uint64_t)Header->Parts * Header->Slots;
    uint64_t RemapBytes = 4ull * Header->Remaps;
    uint64_t Offset;
    uint64_t Keys;
    uint64_t Rows;
    uint64_t Tags = 0;
    uint64_t Bitmap = 0;
    uint64_t Exceptions = 0;
    uint32_t Stride = Width;
    uint32_t Layout = Header->Layout;

    if (!Count || !Buckets || Buckets > UINT32_MAX ||
        Slots != Count + Header->Remaps) {
        return 0;
    }

    //
    // The products above fit in 64 bits. From here on, even the sum of
    // all sections is below 32 * UINT32_MAX plus alignment padding.
    // Check the final extent before narrowing offsets to size_t.
    //

    Dict->Table = Header->Version == 1 ? PH_DICT_V1_SIZE : sizeof(*Header);
    Offset = PhDictAlign(Dict->Table + RemapBytes + Buckets, 64);
    if (Layout == PH_DICT_LAYOUT_QUOTIENT_TAG8 ||
        Layout == PH_DICT_LAYOUT_BYTEPACKED) {
        Tags = Offset;
        Offset = PhDictAlign(Offset + Count, 64);
    }
    Keys = Offset;
    if (Layout == PH_DICT_LAYOUT_BYTEPACKED) {
        Dict->RemBytes = Header->Reserved[PhDictRemBytes];
        Dict->RowBytes = Header->Reserved[PhDictRowBytes];
        Dict->BaseKey = Header->Reserved[PhDictBaseLow] |
                        ((uint64_t)Header->Reserved[PhDictBaseHigh] << 32);
        Dict->ExceptionCount = Header->Reserved[PhDictExceptionCount];
        if (Dict->RemBytes >= Width || !Dict->RowBytes || Dict->RowBytes > 4 ||
            Dict->BaseKey > (Width == 4 ? UINT32_MAX : UINT64_MAX) -
                            (Count - 1) ||
            Dict->ExceptionCount > Count / 20 ||
            (Dict->ExceptionCount && Dict->RemBytes + 1 == Width)) {
            return 0;
        }
        Dict->DeltaMask = UINT64_MAX >> (8 * (7 - Dict->RemBytes));
        if (Count - Dict->ExceptionCount - 1 > Dict->DeltaMask) {
            return 0;
        }
        Stride = Dict->RemBytes + Dict->RowBytes;
        Rows = Keys + Dict->RemBytes;
        Offset = Keys + Count * Stride;
        if (Dict->ExceptionCount) {
            Bitmap = PhDictAlign(Offset, 64);
            Exceptions = Bitmap + ((Count + 63) / 64) * 8;
            Offset = Exceptions + (uint64_t)Dict->ExceptionCount * (4 + Width);
        }
    } else if (Layout == PH_DICT_LAYOUT_PACKED ||
               Layout == PH_DICT_LAYOUT_COMPACT12) {
        Stride = Layout == PH_DICT_LAYOUT_PACKED ?
                 Width * 2 : Width + 4;
        Rows = Keys + Width;
        Offset = Keys + Count * Stride;
    } else {
        Rows = PhDictAlign(Keys + Count * Width, 64);
        Offset = Rows + Count * 4;
    }
    Offset = PhDictAlign(Offset, 4096);
    if (Offset > SIZE_MAX) {
        return 0;
    }
    Dict->Size = (size_t)Offset;
    Dict->Pilots = Dict->Table + (size_t)RemapBytes;
    Dict->Tags = (size_t)Tags;
    Dict->Keys = (size_t)Keys;
    Dict->Rows = (size_t)Rows;
    Dict->Stride = Stride;
    Dict->RowStride = (Layout == PH_DICT_LAYOUT_SPLIT ||
                       Layout == PH_DICT_LAYOUT_QUOTIENT_TAG8) ? 4 : Stride;
    Dict->Bitmap = (size_t)Bitmap;
    Dict->Exceptions = (size_t)Exceptions;
    Dict->Seed = Header->Seed;
    Dict->Layout = Header->Layout;
    Dict->Version = Header->Version;

    Descriptor->SizeOfStruct = sizeof(*Descriptor);
    Descriptor->Flags.CompactPilot = 1;
    Descriptor->HashAbiVersion = PH_ONLINE_JIT_HASH_ABI_VERSION;
    Descriptor->TableDataSizeInBytes = RemapBytes + Buckets;
    Descriptor->NumParts = Header->Parts;
    Descriptor->SlotsPerPart = Header->Slots;
    Descriptor->RemapCount = Header->Remaps;
    Info->KeySizeInBytes = Width;
    Info->OriginalKeySizeInBytes = Width;
    Info->AssignedElementSizeInBytes = 1;
    Info->HashMask = Header->Buckets;
    Info->IndexMask = Header->Count - 1;
    Info->Seed1 = (uint32_t)Header->Seed;
    Info->Seed2 = (uint32_t)(Header->Seed >> 32);
    Info->NumberOfKeys = Count;
    Info->NumberOfTableElements = Descriptor->TableDataSizeInBytes;
    return 1;
}

//
// Walk one bitmap word at a time, reconstructing it from strictly
// increasing slots. This also rejects stray bits beyond the last slot.
//

static
int
PhDictCheckExceptions(
    _In_ PCPH_DICT Dict,
    _In_ uint32_t Width
    )
{
    const uint8_t *Entry = Dict->Bytes + Dict->Exceptions;
    uint32_t Remaining = Dict->ExceptionCount;
    uint32_t Previous = 0;
    size_t Offset;

    for (Offset = Dict->Bitmap; Offset < Dict->Exceptions; Offset += 8) {
        uint64_t Expected = 0;
        uint64_t Actual;

        while (Remaining) {
            uint32_t Slot;
            uint64_t Key = 0;

            memcpy(&Slot, Entry, 4);
            if (Slot >= Dict->Descriptor.Info.NumberOfKeys ||
                (Remaining != Dict->ExceptionCount && Slot <= Previous)) {
                return 0;
            }
            if (Dict->Bitmap + (Slot / 64) * 8 != Offset) {
                break;
            }
            memcpy(&Key, Entry + 4, Width);
            if (Key < Dict->BaseKey || Key - Dict->BaseKey <= Dict->DeltaMask ||
                Dict->Bytes[Dict->Tags + Slot] != PH_ONLINE_JIT_TAG8(Key)) {
                return 0;
            }
            Expected |= UINT64_C(1) << (Slot % 64);
            Previous = Slot;
            Entry += 4 + Width;
            Remaining--;
        }
        memcpy(&Actual, Dict->Bytes + Offset, 8);
        if (Expected != Actual) {
            return 0;
        }
    }
    return Remaining == 0;
}

int32_t
_Success_(return == PH_DICT_SUCCESS)
PhDictOpenBuffer(
    _In_reads_bytes_(Size) const void *Bytes,
    _In_ size_t Size,
    _Outptr_result_nullonfailure_ PPH_DICT *DictPointer
    )
{
    PH_DICT_HEADER Header = {0};
    PH_DICT Parsed = {0};
    size_t Prefix = offsetof(PH_DICT_HEADER, Layout);
    uint32_t Width;
    size_t Index;

    if (!DictPointer) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    *DictPointer = NULL;
    if (!Bytes || Size < PH_DICT_V1_SIZE || !PhDictLittleEndian()) {
        return PH_DICT_INVALID_IMAGE;
    }
    memcpy(&Header, Bytes, Prefix);
    if (Header.Endian != PH_DICT_ENDIAN || Header.HashAbi != PH_DICT_HASH_ABI ||
        Header.Bytes != Size) {
        return PH_DICT_INVALID_IMAGE;
    }
    if (!memcmp(Header.Magic, "PHDICT64", 8)) {
        Width = 8;
    } else if (!memcmp(Header.Magic, "PHDICT32", 8) && Header.Version != 1) {
        Width = 4;
    } else {
        return PH_DICT_INVALID_IMAGE;
    }

    if (Header.Version == 1) {
        memcpy(&Header.Checksum, (const uint8_t *)Bytes + Prefix, 8);
        Header.Layout = PH_DICT_LAYOUT_SPLIT;
    } else if ((Header.Version == 2 || Header.Version == 3) &&
               Size >= sizeof(Header)) {
        memcpy(&Header, Bytes, sizeof(Header));
        Prefix = offsetof(PH_DICT_HEADER, Checksum);
        Index = 0;
        if (Header.Version == 3) {
            if (Header.Layout != PH_DICT_LAYOUT_BYTEPACKED) {
                return PH_DICT_INVALID_IMAGE;
            }
            Index = PhDictUsedWords;
        } else if (Header.Layout < PH_DICT_LAYOUT_SPLIT ||
                   Header.Layout > PH_DICT_LAYOUT_QUOTIENT_TAG8) {
            return PH_DICT_INVALID_IMAGE;
        }
        for (; Index < 15; Index++) {
            if (Header.Reserved[Index]) {
                return PH_DICT_INVALID_IMAGE;
            }
        }
    } else {
        return PH_DICT_INVALID_IMAGE;
    }
    if (Header.Checksum != PhDictChecksum(Bytes, Prefix) ||
        !PhDictSetLayout(&Parsed, &Header, Width) || Parsed.Size != Size) {
        return PH_DICT_INVALID_IMAGE;
    }
    Parsed.Bytes = (const uint8_t *)Bytes;
    if (Parsed.ExceptionCount && !PhDictCheckExceptions(&Parsed, Width)) {
        return PH_DICT_INVALID_IMAGE;
    }
    *DictPointer = (PPH_DICT)malloc(sizeof(Parsed));
    if (!*DictPointer) {
        return PH_DICT_NO_MEMORY;
    }
    **DictPointer = Parsed;
    return PH_DICT_SUCCESS;
}

const void *
PhDictBytes(
    _In_ PCPH_DICT Dict,
    _Out_opt_ size_t *Size
    )
{
    if (Size) {
        *Size = Dict ? Dict->Size : 0;
    }
    return Dict ? Dict->Bytes : NULL;
}

void
PhDictClose(
    _In_opt_ PPH_DICT Dict
    )
{
    if (Dict) {
        PhOnlineJitReleaseTable(Dict->Compiled);
        if (Dict->Mapped) {
            PhDictUnmap(Dict->Bytes, Dict->Size);
        }
        free(Dict->Allocation);
        free(Dict);
    }
}

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictGetSplitView(
    _In_ PCPH_DICT Dict,
    _Out_ PPH_DICT_SPLIT_VIEW View
    )
{
    if (!Dict || !View || Dict->Layout != PH_DICT_LAYOUT_SPLIT ||
        (uintptr_t)Dict->Bytes % Dict->Descriptor.Info.KeySizeInBytes) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    View->Descriptor = Dict->Descriptor;
    View->Table = Dict->Bytes + Dict->Table;
    View->Keys = Dict->Bytes + Dict->Keys;
    View->Rows = (const uint32_t *)(Dict->Bytes + Dict->Rows);
    return PH_DICT_SUCCESS;
}

int32_t
PhDictCompile(
    _Inout_ PPH_DICT Dict
    )
{
    PH_ONLINE_JIT_CONTEXT *Context = NULL;
    PH_ONLINE_JIT_TABLE *Table = NULL;
    PH_ONLINE_JIT_COMPILE_FLAGS Flags = {0};
    int32_t Status;

    if (!Dict) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    if (Dict->Compiled) {
        return PH_DICT_SUCCESS;
    }
    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
        return PH_DICT_JIT_UNAVAILABLE;
    }
    Status = PhOnlineJitImportCompactPilot(
        &Dict->Descriptor,
        Dict->Bytes + Dict->Table,
        (size_t)Dict->Descriptor.TableDataSizeInBytes,
        &Table
    );
    if (Status != 0) {
        return Status == PH_ONLINE_JIT_CUDA_E_OUT_OF_MEMORY ?
               PH_DICT_NO_MEMORY : PH_DICT_INVALID_IMAGE;
    }
    Status = PhOnlineJitOpen(&Context);
    if (!Status) {
        Flags.DeepPrefetchBatch = 1;
        Status = PhOnlineJitCompileTableEx(
            Context, Table, PhOnlineJitBackendRawDogJit, 16,
            PhOnlineJitMaxIsaAuto, &Flags, NULL, NULL
        );
        PhOnlineJitClose(Context);
    }
    if (Status) {
        PhOnlineJitReleaseTable(Table);
        return Status == PH_ONLINE_JIT_CUDA_E_OUT_OF_MEMORY ?
               PH_DICT_NO_MEMORY : PH_DICT_JIT_UNAVAILABLE;
    }
    Dict->Compiled = Table;
    return PH_DICT_SUCCESS;
}

//
// Ashton Six, "A Hash Table for Data-Intensive Work" (IkeaHT,
// Consurgent, December 2026), inspired bytepacking and staged scatter.
// https://consurgent.net/blog/2026-12-31-a-hash-table-for-data-intensive-work/
// See also Cleary (1984, quotienting), Ross (2004, selection vectors)
// and Zukowski et al. (2006, PFOR). A global remap loses the original
// shard, so only the independently stored tag can replace key bits.
//

static inline
uint32_t
PhDictBytesNeeded(
    _In_ uint64_t Value
    )
{
#if defined(__GNUC__) || defined(__clang__)
    return 8u - (uint32_t)__builtin_clzll(Value | 1) / 8u;
#else
    uint32_t Bytes = 1;

    while (Value > UINT8_MAX) {
        Value >>= 8;
        Bytes++;
    }
    return Bytes;
#endif
}

//
// Try the no-exception frame first. Admit at most five percent outliers
// and pay for the bitmap and full keys only if we save whole pages.
// Use the reader's geometry so all alignment costs enter the decision.
//

static
void
PhDictChooseFrame(
    _Inout_ PPH_DICT_HEADER Header,
    _In_reads_bytes_(Header->Count * Width) const void *Keys,
    _In_ uint32_t Width,
    _In_ uint32_t MaxRow
    )
{
    PH_DICT Candidate = {0};
    uint64_t Base = UINT64_MAX;
    uint32_t Histogram[9] = {0};
    uint32_t Count = Header->Count;
    uint32_t Index;
    uint32_t Span;
    uint32_t Exceptions = 0;
    uint32_t BestExceptions = 0;
    uint32_t BestSpan = Width;
    size_t BestSize = SIZE_MAX;

    for (Index = 0; Index < Count; Index++) {
        uint64_t Key = PhDictKey(Keys, Width, Index);

        if (Key < Base) {
            Base = Key;
        }
    }
    for (Index = 0; Index < Count; Index++) {
        uint64_t Delta = PhDictKey(Keys, Width, Index) - Base;

        Histogram[PhDictBytesNeeded(Delta)]++;
    }
    Header->Reserved[PhDictBaseLow] = (uint32_t)Base;
    Header->Reserved[PhDictBaseHigh] = (uint32_t)(Base >> 32);
    Header->Reserved[PhDictRowBytes] = PhDictBytesNeeded(MaxRow);
    for (Span = Width; Span && Exceptions <= Count / 20; Span--) {
        if (!Histogram[Span]) {
            continue;
        }
        Header->Reserved[PhDictRemBytes] = Span - 1;
        Header->Reserved[PhDictExceptionCount] = Exceptions;
        if (PhDictSetLayout(&Candidate, Header, Width) &&
            Candidate.Size < BestSize) {
            BestSize = Candidate.Size;
            BestSpan = Span;
            BestExceptions = Exceptions;
        }
        Exceptions += Histogram[Span];
    }
    Header->Reserved[PhDictRemBytes] = BestSpan - 1;
    Header->Reserved[PhDictExceptionCount] = BestExceptions;
}

static
int
PhDictCompareSlots(
    _In_ const void *Left,
    _In_ const void *Right
    )
{
    uint32_t A;
    uint32_t B;

    memcpy(&A, Left, 4);
    memcpy(&B, Right, 4);
    return (A > B) - (A < B);
}

static inline
_Success_(return != 0)
int
PhDictPack(
    _In_ PCPH_DICT Dict,
    _Inout_ uint8_t *Data,
    _Inout_updates_bytes_(Dict->Stride) uint8_t *Record,
    _In_ uint64_t Key,
    _In_ uint32_t Row,
    _In_ uint32_t Slot,
    _In_ uint32_t Width,
    _Inout_ uint32_t *Exceptions
    )
{
    uint64_t Delta = Key - Dict->BaseKey;

    if (Delta <= Dict->DeltaMask) {
        uint64_t Mixed = PhDictMixDelta(Dict, Delta);

        Data[Dict->Tags + Slot] = (uint8_t)Mixed;
        Mixed >>= 8;
        memcpy(Record, &Mixed, Dict->RemBytes);
    } else {
        uint8_t *Entry;

        if (*Exceptions >= Dict->ExceptionCount) {
            return 0;
        }
        Entry = Data + Dict->Exceptions + (size_t)*Exceptions * (4 + Width);
        (*Exceptions)++;
        Data[Dict->Tags + Slot] = PH_ONLINE_JIT_TAG8(Key);
        Data[Dict->Bitmap + Slot / 8] |=
            (uint8_t)(1u << (Slot % 8));
        memcpy(Entry, &Slot, 4);
        memcpy(Entry + 4, &Key, Width);
    }
    memcpy(Record + Dict->RemBytes, &Row, Dict->RowBytes);
    return 1;
}

static
int32_t
PhDictScatter(
    _In_ PCPH_DICT Dict,
    _Inout_ uint8_t *Data,
    _In_ PH_ONLINE_JIT_TABLE *Table,
    _In_reads_bytes_(Count * Width) const void *Keys,
    _In_reads_opt_(Count) const uint32_t *Rows,
    _In_ uint32_t Width,
    _In_ size_t Count
    )
{
    uint32_t Layout = Dict->Layout;
    uint32_t Slots[PH_DICT_BLOCK];
    int Prefetch = Dict->Size > 4u * 1024u * 1024u;
    size_t Block;
    size_t Lane;
    size_t EndLane;
    uint32_t Exceptions = 0;
    size_t Index;
    uint32_t Slot;
    uint32_t Row;
    uint64_t Key;
    int32_t Status;

    Index = 0;
    while (Index < Count) {
        Block = Count - Index;
        if (Block > PH_DICT_BLOCK) {
            Block = PH_DICT_BLOCK;
        }
        Status = PhDictIndexBatch(Table, (const uint8_t *)Keys + Index * Width,
                                  Width, Block, Slots);
        if (Status) {
            return Status;
        }

        //
        // Prefetch large scatters in groups. For smaller images the
        // direct check avoids a second pass through each group.
        //

        Lane = 0;
        while (Lane < Block) {
            EndLane = Block;
            if (Prefetch) {
                if (Block - Lane > PH_DICT_DISTANCE) {
                    EndLane = Lane + PH_DICT_DISTANCE;
                }
                if (!PhDictPrepareScatter(Dict,
                                          (const uint8_t *)Keys + Index * Width,
                                          Width,
                                          EndLane - Lane,
                                          Slots + Lane)) {
                    return PH_DICT_BUILD_FAILED;
                }
            }
            for (; Lane < EndLane; Lane++, Index++) {
                uint8_t *Record;

                Slot = Slots[Lane];
                Key = PhDictKey(Keys, Width, Index);
                if (!Prefetch &&
                    (Slot >= Count || PhDictPortableSlot(Dict, Key) != Slot)) {
                    return PH_DICT_BUILD_FAILED;
                }
                Row = Rows ? Rows[Index] : (uint32_t)Index;
                Record = Data + Dict->Keys + Slot * Dict->Stride;
                if (Layout == PH_DICT_LAYOUT_BYTEPACKED) {
                    if (!PhDictPack(Dict, Data, Record, Key, Row, Slot,
                                    Width, &Exceptions)) {
                        return PH_DICT_BUILD_FAILED;
                    }
                } else {
                    if (Dict->Tags) {
                        Data[Dict->Tags + Slot] = PH_ONLINE_JIT_TAG8(Key);
                    }
                    memcpy(Record, &Key, Width);
                    memcpy(Data + Dict->Rows + Slot * Dict->RowStride,
                           &Row, sizeof(Row));
                }
            }
        }
    }
    if (Exceptions != Dict->ExceptionCount) {
        return PH_DICT_BUILD_FAILED;
    }
    if (Exceptions) {
        qsort(Data + Dict->Exceptions, Exceptions, 4 + Width,
              PhDictCompareSlots);
    }
    return PH_DICT_SUCCESS;
}

static
_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictBuild(
    _In_reads_bytes_(Count * Width) const void *Keys,
    _In_ uint32_t Width,
    _In_reads_opt_(Count) const uint32_t *Rows,
    _In_ size_t Count,
    _In_ uint32_t Layout,
    _Outptr_result_nullonfailure_ PPH_DICT *DictPointer
    )
{
    PH_ONLINE_JIT_CONTEXT *Context = NULL;
    PH_ONLINE_JIT_TABLE *Table = NULL;
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Snapshot = {0};
    PH_ONLINE_JIT_CREATE_FLAGS Flags = {0};
    PH_DICT_HEADER Header = {0};
    PPH_DICT Dict = NULL;
    void *Packed = NULL;
    size_t PackedSize;
    uint32_t MaxRow = 0;
    uint8_t *Data;
    size_t Index;
    int32_t Status;
    int32_t Result = PH_DICT_BUILD_FAILED;

    if (!DictPointer) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    *DictPointer = NULL;
    if (!Keys || !Count || Count > UINT32_MAX || Count > SIZE_MAX / Width ||
        Layout < PH_DICT_LAYOUT_SPLIT || Layout > PH_DICT_LAYOUT_BYTEPACKED ||
        !PhDictLittleEndian()) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    if (Rows) {
        for (Index = 0; Index < Count; Index++) {
            if (Rows[Index] == PH_DICT_MISS) {
                return PH_DICT_INVALID_ARGUMENT;
            }
            if (Rows[Index] > MaxRow) {
                MaxRow = Rows[Index];
            }
        }
    } else {
        MaxRow = (uint32_t)(Count - 1);
    }
    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {
        return PH_DICT_BUILD_FAILED;
    }
    Status = PhOnlineJitOpen(&Context);
    if (Status) {
        return Status == PH_ONLINE_JIT_CUDA_E_OUT_OF_MEMORY ?
               PH_DICT_NO_MEMORY : Result;
    }
    Flags.CompactPilot = 1;
    if (Width == 4) {
        Status = PhOnlineJitCreateTable32Ex(
            Context, PhOnlineJitHashMultiplyShiftR, (const uint32_t *)Keys,
            Count, &Flags, &Table
        );
    } else {
        Status = PhOnlineJitCreateTable64Ex(
            Context, PhOnlineJitHashMultiplyShiftR, (const uint64_t *)Keys,
            Count, &Flags, &Table
        );
    }
    if (Status) {
        goto End;
    }
    Snapshot.SizeOfStruct = sizeof(Snapshot);
    Status = PhOnlineJitGetCudaTableDescriptor(Table, &Snapshot);
    if (Status || Snapshot.SizeOfStruct != sizeof(Snapshot) ||
        Snapshot.HashAbiVersion != PH_ONLINE_JIT_HASH_ABI_VERSION ||
        Snapshot.Flags.AsULong != Flags.AsULong ||
        Snapshot.DownsizeMode != PH_ONLINE_JIT_CUDA_DOWNSIZE_NONE ||
        Snapshot.Info.KeySizeInBytes != Width ||
        Snapshot.Info.OriginalKeySizeInBytes != Width ||
        Snapshot.Info.AssignedElementSizeInBytes != 1 ||
        Snapshot.Info.NumberOfKeys != Count) {
        goto End;
    }
    Status = PhOnlineJitGetCudaTableData(Table, &Packed, &PackedSize, NULL, NULL);
    if (Status || !Packed || PackedSize != Snapshot.TableDataSizeInBytes ||
        PackedSize != Snapshot.Info.NumberOfTableElements) {
        goto End;
    }

    memcpy(Header.Magic, Width == 4 ? "PHDICT32" : "PHDICT64", 8);
    Header.Version = 2;
    Header.Endian = PH_DICT_ENDIAN;
    Header.HashAbi = PH_DICT_HASH_ABI;
    Header.Count = (uint32_t)Count;
    Header.Parts = Snapshot.NumParts;
    Header.Buckets = Snapshot.Info.HashMask;
    Header.Slots = Snapshot.SlotsPerPart;
    Header.Remaps = Snapshot.RemapCount;
    Header.Seed = ((uint64_t)Snapshot.Info.Seed2 << 32) | Snapshot.Info.Seed1;
    Header.Layout = Layout;
    if (Layout == PH_DICT_LAYOUT_BYTEPACKED) {
        Header.Version = 3;
        PhDictChooseFrame(&Header, Keys, Width, MaxRow);
    }

    Dict = (PPH_DICT)calloc(1, sizeof(*Dict));
    if (!Dict) {
        Result = PH_DICT_NO_MEMORY;
        goto End;
    }
    if (!PhDictSetLayout(Dict, &Header, Width) ||
        Dict->Descriptor.TableDataSizeInBytes != PackedSize) {
        goto End;
    }
    Header.Bytes = Dict->Size;
    Header.Checksum = PhDictChecksum(&Header, offsetof(PH_DICT_HEADER, Checksum));

    if (Dict->Size > SIZE_MAX - 63) {
        Result = PH_DICT_NO_MEMORY;
        goto End;
    }
    Dict->Allocation = calloc(1, Dict->Size + 63);
    if (!Dict->Allocation) {
        Result = PH_DICT_NO_MEMORY;
        goto End;
    }
    Data = (uint8_t *)Dict->Allocation +
           ((0u - (uintptr_t)Dict->Allocation) & 63);
    Dict->Bytes = Data;
    memcpy(Data, &Header, sizeof(Header));
    memcpy(Data + Dict->Table, Packed, PackedSize);
    PhOnlineJitFreeCudaTableData(Packed);
    Packed = NULL;

    Status = PhDictScatter(Dict, Data, Table, Keys, Rows, Width, Count);
    if (Status) {
        goto End;
    }
    *DictPointer = Dict;
    Dict = NULL;
    Result = PH_DICT_SUCCESS;

End:
    PhDictClose(Dict);
    PhOnlineJitFreeCudaTableData(Packed);
    PhOnlineJitReleaseTable(Table);
    PhOnlineJitClose(Context);
    return Status == PH_ONLINE_JIT_CUDA_E_OUT_OF_MEMORY ?
           PH_DICT_NO_MEMORY : Result;
}

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictBuild32(
    _In_reads_(Count) const uint32_t *Keys,
    _In_reads_opt_(Count) const uint32_t *Rows,
    _In_ size_t Count,
    _In_ uint32_t Layout,
    _Outptr_result_nullonfailure_ PPH_DICT *DictPointer
    )
{
    return PhDictBuild(Keys, sizeof(*Keys), Rows, Count, Layout, DictPointer);
}

_Success_(return == PH_DICT_SUCCESS)
int32_t
PhDictBuild64(
    _In_reads_(Count) const uint64_t *Keys,
    _In_reads_opt_(Count) const uint32_t *Rows,
    _In_ size_t Count,
    _In_ uint32_t Layout,
    _Outptr_result_nullonfailure_ PPH_DICT *DictPointer
    )
{
    return PhDictBuild(Keys, sizeof(*Keys), Rows, Count, Layout, DictPointer);
}

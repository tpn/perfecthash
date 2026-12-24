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

// Check the wire ABI even when MSVC compiles in legacy C mode.
typedef char PH_DICT_CHECK_V1[offsetof(PH_DICT_HEADER, Layout) == 56 ? 1 : -1];
typedef char PH_DICT_CHECK_V2[
    offsetof(PH_DICT_HEADER, Checksum) == 120 &&
    sizeof(PH_DICT_HEADER) == 128 ? 1 : -1
];
// ABI 3 changes creation options and metrics, not the stored Pilot layout.
typedef char PH_DICT_CHECK_ABI[PH_ONLINE_JIT_HASH_ABI_VERSION == 3 ? 1 : -1];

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
    uint32_t Stride = Width;

    if (!Count || !Buckets || Buckets > UINT32_MAX ||
        Slots != Count + Header->Remaps) {
        return 0;
    }

    //
    // The products above fit in 64 bits. From here on, even the sum of
    // all sections is bounded by 22 * UINT32_MAX plus alignment padding.
    // Check the final extent before narrowing offsets to size_t.
    //

    Dict->Table = Header->Version == 1 ? PH_DICT_V1_SIZE : sizeof(*Header);
    Offset = PhDictAlign(Dict->Table + RemapBytes + Buckets, 64);
    if (Header->Layout == PH_DICT_LAYOUT_QUOTIENT_TAG8) {
        Tags = Offset;
        Offset = PhDictAlign(Offset + Count, 64);
    }
    Keys = Offset;
    if (Header->Layout == PH_DICT_LAYOUT_PACKED ||
        Header->Layout == PH_DICT_LAYOUT_COMPACT12) {
        Stride = Header->Layout == PH_DICT_LAYOUT_PACKED ?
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
    Dict->RowStride = Stride == Width ? 4 : Stride;
    Dict->Seed = Header->Seed;
    Dict->Layout = Header->Layout;
    Dict->Version = Header->Version;

    Descriptor->SizeOfStruct = sizeof(*Descriptor);
    Descriptor->Flags = PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT;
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

int32_t
PhDictOpenBuffer(
    _In_reads_bytes_(Size) const void *Bytes,
    _In_ size_t Size,
    _Outptr_result_maybenull_ PPH_DICT *DictPointer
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
    } else if (!memcmp(Header.Magic, "PHDICT32", 8) && Header.Version == 2) {
        Width = 4;
    } else {
        return PH_DICT_INVALID_IMAGE;
    }

    if (Header.Version == 1) {
        memcpy(&Header.Checksum, (const uint8_t *)Bytes + Prefix, 8);
        Header.Layout = PH_DICT_LAYOUT_SPLIT;
    } else if (Header.Version == 2 && Size >= sizeof(Header)) {
        memcpy(&Header, Bytes, sizeof(Header));
        Prefix = offsetof(PH_DICT_HEADER, Checksum);
        if (Header.Layout < PH_DICT_LAYOUT_SPLIT ||
            Header.Layout > PH_DICT_LAYOUT_QUOTIENT_TAG8) {
            return PH_DICT_INVALID_IMAGE;
        }
        for (Index = 0; Index < 15; Index++) {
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
    int32_t Status;

    if (!Dict) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    if (Dict->Compiled) {
        return PH_DICT_SUCCESS;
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
        Status = PhOnlineJitCompileTableEx(
            Context, Table, PhOnlineJitBackendRawDogJit, 16,
            PhOnlineJitMaxIsaAuto, PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH,
            NULL, NULL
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

static
int32_t
PhDictBuild(
    _In_reads_bytes_(Count * Width) const void *Keys,
    _In_ uint32_t Width,
    _In_reads_opt_(Count) const uint32_t *Rows,
    _In_ size_t Count,
    _In_ uint32_t Layout,
    _Outptr_result_maybenull_ PPH_DICT *DictPointer
    )
{
    PH_ONLINE_JIT_CONTEXT *Context = NULL;
    PH_ONLINE_JIT_TABLE *Table = NULL;
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Snapshot = {0};
    PH_DICT_HEADER Header = {0};
    PPH_DICT Dict = NULL;
    void *Packed = NULL;
    size_t PackedSize;
    uint32_t Slots[PH_DICT_BLOCK];
    size_t Block;
    size_t Lane;
    uint8_t *Data;
    size_t Index;
    uint32_t Slot;
    uint32_t Row;
    uint64_t Key;
    int32_t Status;
    int32_t Result = PH_DICT_BUILD_FAILED;

    if (!DictPointer) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    *DictPointer = NULL;
    if (!Keys || !Count || Count > UINT32_MAX || Count > SIZE_MAX / Width ||
        Layout < PH_DICT_LAYOUT_SPLIT || Layout > PH_DICT_LAYOUT_QUOTIENT_TAG8 ||
        !PhDictLittleEndian()) {
        return PH_DICT_INVALID_ARGUMENT;
    }
    if (Rows) {
        for (Index = 0; Index < Count; Index++) {
            if (Rows[Index] == PH_DICT_MISS) {
                return PH_DICT_INVALID_ARGUMENT;
            }
        }
    }
    Status = PhOnlineJitOpen(&Context);
    if (Status) {
        return Status == PH_ONLINE_JIT_CUDA_E_OUT_OF_MEMORY ?
               PH_DICT_NO_MEMORY : Result;
    }
    if (Width == 4) {
        Status = PhOnlineJitCreateTable32Ex(
            Context, PhOnlineJitHashMultiplyShiftR, (const uint32_t *)Keys,
            Count, PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT, &Table
        );
    } else {
        Status = PhOnlineJitCreateTable64Ex(
            Context, PhOnlineJitHashMultiplyShiftR, (const uint64_t *)Keys,
            Count, PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT, &Table
        );
    }
    if (Status) {
        goto End;
    }
    Snapshot.SizeOfStruct = sizeof(Snapshot);
    Status = PhOnlineJitGetCudaTableDescriptor(Table, &Snapshot);
    if (Status || Snapshot.SizeOfStruct != sizeof(Snapshot) ||
        Snapshot.HashAbiVersion != PH_ONLINE_JIT_HASH_ABI_VERSION ||
        Snapshot.Flags != PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT ||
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

    // Size is a positive multiple of 4096, so adding 63 cannot wrap.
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

    Index = 0;
    while (Index < Count) {
        Block = Count - Index;
        if (Block > PH_DICT_BLOCK) {
            Block = PH_DICT_BLOCK;
        }
        Status = PhDictIndexBatch(Table, (const uint8_t *)Keys + Index * Width,
                                  Width, Block, Slots);
        if (Status) {
            goto End;
        }
        for (Lane = 0; Lane < Block; Lane++, Index++) {
            Slot = Slots[Lane];
            Key = PhDictKey(Keys, Width, Index);
            // Publish only if the portable probe agrees with the solver.
            if (Slot >= Count || PhDictPortableSlot(Dict, Key) != Slot) {
                goto End;
            }
            Row = Rows ? Rows[Index] : (uint32_t)Index;
            if (Dict->Tags) {
                Data[Dict->Tags + Slot] = PH_ONLINE_JIT_TAG8(Key);
            }
            memcpy(Data + Dict->Keys + Slot * Dict->Stride, &Key, Width);
            memcpy(Data + Dict->Rows + Slot * Dict->RowStride,
                   &Row, sizeof(Row));
        }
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

int32_t
PhDictBuild32(
    _In_reads_(Count) const uint32_t *Keys,
    _In_reads_opt_(Count) const uint32_t *Rows,
    _In_ size_t Count,
    _In_ uint32_t Layout,
    _Outptr_result_maybenull_ PPH_DICT *DictPointer
    )
{
    return PhDictBuild(Keys, sizeof(*Keys), Rows, Count, Layout, DictPointer);
}

int32_t
PhDictBuild64(
    _In_reads_(Count) const uint64_t *Keys,
    _In_reads_opt_(Count) const uint32_t *Rows,
    _In_ size_t Count,
    _In_ uint32_t Layout,
    _Outptr_result_maybenull_ PPH_DICT *DictPointer
    )
{
    return PhDictBuild(Keys, sizeof(*Keys), Rows, Count, Layout, DictPointer);
}

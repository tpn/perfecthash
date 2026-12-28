/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Index.c

Abstract:

    CompactPilot address maps and persistent Build-ID snapshots.

--*/

#include "PhTelemetryInternal.h"
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#define PH_FNV_OFFSET UINT64_C(14695981039346656037)

typedef struct _PH_TABLE_HEADER {
    char Magic[8];
    uint64_t BuildId;
    uint64_t Keys;
    PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Descriptor;
    uint64_t Checksum;
} PH_TABLE_HEADER, *PPH_TABLE_HEADER;

static
uint64_t
PhDigest(
    _In_ uint64_t Hash,
    _In_reads_bytes_(Size) const void *Data,
    _In_ size_t Size
    )
{
    const uint8_t *Bytes = Data;

    while (Size--) {
        Hash = (Hash ^ *Bytes++) * UINT64_C(1099511628211);
    }
    return Hash;
}

static
int
PhLoadTable(
    _In_z_ const char *Path,
    _In_ const PH_TABLE_HEADER *Expected,
    _Inout_ PPH_TELEMETRY_INDEX Index
    )
{
    const PH_TABLE_HEADER *Header;
    const void *Base;
    size_t Size;
    uint64_t Digest;
    int Loaded = 0;

    if (PhMapFile(Path, &Base, &Size)) {
        return 0;
    }
    Header = Base;
    if (Size > sizeof(*Header) &&
        !memcmp(Header->Magic, Expected->Magic, 8) &&
        Header->Keys == Expected->Keys &&
        Header->BuildId == Expected->BuildId &&
        Header->Descriptor.Info.NumberOfKeys == Index->NumberOfFunctions &&
        Header->Descriptor.Info.KeySizeInBytes == 8) {
        Size -= sizeof(*Header);
        Digest = PhDigest(PH_FNV_OFFSET, Header,
                          offsetof(PH_TABLE_HEADER, Checksum));
        if (Header->Checksum == PhDigest(Digest, Header + 1, Size)) {
            Loaded = !PhOnlineJitImportCompactPilot(
                &Header->Descriptor, Header + 1, Size, &Index->Table
            );
        }
        Size += sizeof(*Header);
    }
    PhUnmapFile(Base, Size);
    return Loaded;
}

static
int32_t
PhSaveTable(
    _In_z_ const char *Path,
    _Inout_ PPH_TABLE_HEADER Header,
    _In_ PH_ONLINE_JIT_TABLE *Table
    )
{
    FILE *File;
    char *Temporary;
    void *Data = NULL;
    size_t Size;
    int Success;
    int32_t Status = PH_TELEMETRY_IO_ERROR;

    Header->Descriptor.SizeOfStruct = sizeof(Header->Descriptor);
    if (PhOnlineJitGetCudaTableDescriptor(Table, &Header->Descriptor) ||
        PhOnlineJitGetCudaTableData(Table, &Data, &Size, NULL, NULL)) {
        return PH_TELEMETRY_BUILD_FAILED;
    }
    Header->Checksum = PhDigest(PH_FNV_OFFSET, Header,
                                offsetof(PH_TABLE_HEADER, Checksum));
    Header->Checksum = PhDigest(Header->Checksum, Data, Size);
    File = PhCreateTemporary(Path, &Temporary);
    if (File) {
        Success = fwrite(Header, sizeof(*Header), 1, File) == 1 &&
                  fwrite(Data, 1, Size, File) == Size;
        Status = PhPublishFile(File, Temporary, Path, Success);
    }
    PhOnlineJitFreeCudaTableData(Data);
    return Status;
}

void
PhTelemetryCloseIndex(
    _In_opt_ PPH_TELEMETRY_INDEX Index
    )
{
    if (Index) {
        PhOnlineJitReleaseTable(Index->Table);
        free(Index->SlotToOrdinal);
        free(Index->PrefixEnd);
        free(Index->Functions);
        free(Index->Modules);
        free(Index->Pages);
        free(Index->Strings);
        free(Index);
    }
}

static
int
PhAddString(
    _Inout_ PPH_TELEMETRY_INDEX Index,
    _Inout_ size_t *Capacity,
    _In_opt_ const char *Text,
    _Out_ uint32_t *Offset
    )
{
    size_t Length;
    size_t Required;
    char *New;

    *Offset = 0;
    if (!Text || !*Text) {
        return 1;
    }
    Length = strlen(Text) + 1;
    if (Length > UINT32_MAX - Index->StringsSize) {
        return 0;
    }
    Required = Index->StringsSize + Length;
    if (Required > *Capacity) {
        *Capacity = Required > SIZE_MAX / 2 ? Required : Required * 2;
        New = realloc(Index->Strings, *Capacity);
        if (!New) {
            return 0;
        }
        Index->Strings = New;
    }
    *Offset = Index->StringsSize;
    memcpy(Index->Strings + *Offset, Text, Length);
    Index->StringsSize = (uint32_t)Required;
    return 1;
}

static
int32_t
PhCopySymbols(
    _Inout_ PPH_TELEMETRY_INDEX Index,
    _In_ const void *Keys,
    _In_ const PH_TELEMETRY_SYMBOLS *Symbols
    )
{
    uint32_t Count = Symbols->NumberOfFunctions;
    uint32_t Modules = Symbols->NumberOfModules;
    uint32_t Ordinal;
    uint32_t Id;
    uint32_t Previous = 0;
    uint64_t Entry;
    uint64_t Last;
    uint64_t Span;
    size_t Capacity = 1;
    PPH_PAGE_RANGE Page = NULL;
    PPH_SCOPE_FUNCTION_RECORD Function;
    PPH_SCOPE_MODULE_RECORD Module;

    if (!Modules) {
        Modules = 1;
    }
    Index->NumberOfFunctions = Count;
    Index->NumberOfModules = Modules;
    Index->Functions = calloc(Count, sizeof(*Index->Functions));
    Index->Modules = calloc(Modules, sizeof(*Index->Modules));
    Index->Pages = calloc(Count, sizeof(*Index->Pages));
    Index->SlotToOrdinal = calloc(Count, sizeof(uint32_t));
    Index->PrefixEnd = calloc(Count, sizeof(uint64_t));
    Index->Strings = calloc(Capacity, 1);
    Index->StringsSize = 1;
    if (!Index->Functions || !Index->Modules || !Index->Pages ||
        !Index->SlotToOrdinal || !Index->Strings || !Index->PrefixEnd) {
        return PH_TELEMETRY_NO_MEMORY;
    }

    for (Id = 0; Id < Modules; Id++) {
        Module = &Index->Modules[Id];
        if ((Symbols->ModuleNames &&
             !PhAddString(Index, &Capacity, Symbols->ModuleNames[Id],
                          &Module->NameStringOffset)) ||
            (Symbols->BuildIds &&
             !PhAddString(Index, &Capacity, Symbols->BuildIds[Id],
                          &Module->BuildIdStringOffset))) {
            return PH_TELEMETRY_NO_MEMORY;
        }
    }

    for (Ordinal = 0; Ordinal < Count; Ordinal++) {
        Entry = Index->Narrow ? ((const uint32_t *)Keys)[Ordinal] :
                                ((const uint64_t *)Keys)[Ordinal];
        Id = Symbols->ModuleIndices ? Symbols->ModuleIndices[Ordinal] : 0;
        if (Id >= Modules || Id < Previous ||
            (Ordinal && Entry <= Index->Functions[Ordinal - 1].EntryVa)) {
            return PH_TELEMETRY_INVALID_ARGUMENT;
        }
        Previous = Id;
        Function = &Index->Functions[Ordinal];
        Function->EntryVa = Entry;
        Function->ModuleIndex = Id;
        Function->ByteSize = Symbols->ByteSizes && Symbols->ByteSizes[Ordinal] ?
                             Symbols->ByteSizes[Ordinal] : 16;
        if (Symbols->Symbols &&
            !PhAddString(Index, &Capacity, Symbols->Symbols[Ordinal],
                         &Function->SymbolStringOffset)) {
            return PH_TELEMETRY_NO_MEMORY;
        }
        Span = Function->ByteSize - 1;
        Last = Span > UINT64_MAX - Entry ? UINT64_MAX : Entry + Span;
        Index->PrefixEnd[Ordinal] =
            Ordinal && Index->PrefixEnd[Ordinal - 1] > Last ?
            Index->PrefixEnd[Ordinal - 1] : Last;
        Module = &Index->Modules[Id];
        if (!Module->FunctionCount++) {
            Module->FirstFuncOrdinal = Ordinal;
            Module->BaseVa = Entry;
        }
        Span = Last - Module->BaseVa;
        if (Span >= Module->ByteSize) {
            Module->ByteSize = Span + (Span != UINT64_MAX);
        }
        if (!Page || Page->Page != Entry >> 16) {
            Page = &Index->Pages[Index->NumberOfPages++];
            Page->Page = Entry >> 16;
            Page->First = Ordinal;
        }
        Page->Limit = Ordinal + 1;
    }
    return PH_TELEMETRY_SUCCESS;
}

static
int32_t
PhMapOrdinals(
    _Inout_ PPH_TELEMETRY_INDEX Index,
    _In_ const void *Keys
    )
{
    uint32_t Slots[1024];
    uint32_t Offset = 0;
    uint32_t Count = Index->NumberOfFunctions;
    uint32_t Length;
    uint32_t Lane;
    uint32_t Slot;
    int32_t Status;

    memset(Index->SlotToOrdinal, 0xff, (size_t)Count * sizeof(uint32_t));
    while (Offset < Count) {
        Length = Count - Offset;
        if (Length > 1024) {
            Length = 1024;
        }
        if (Index->Narrow) {
            Status = PhOnlineJitIndex32Batch(
                Index->Table, (const uint32_t *)Keys + Offset, Length, Slots
            );
        } else {
            Status = PhOnlineJitIndex64Batch(
                Index->Table, (const uint64_t *)Keys + Offset, Length, Slots
            );
        }
        if (Status) {
            return PH_TELEMETRY_BUILD_FAILED;
        }
        for (Lane = 0; Lane < Length; Lane++) {
            Slot = Slots[Lane];
            if (Slot >= Count || Index->SlotToOrdinal[Slot] != UINT32_MAX) {
                return PH_TELEMETRY_BUILD_FAILED;
            }
            Index->SlotToOrdinal[Slot] = Offset + Lane;
        }
        Offset += Length;
    }
    return PH_TELEMETRY_SUCCESS;
}

static
int32_t
PhBuildIndex(
    _In_ const void *Keys,
    _In_ const PH_TELEMETRY_SYMBOLS *Symbols,
    _In_ int Narrow,
    _In_opt_ const char *Path,
    _In_ uint64_t BuildId,
    _Out_opt_ uint32_t *CacheHit,
    _Out_ PPH_TELEMETRY_INDEX *Output
    )
{
    PH_ONLINE_JIT_CONTEXT *Context = NULL;
    PH_TABLE_HEADER Header = {0};
    PPH_TELEMETRY_INDEX Index;
    uint32_t Count;
    int32_t Status;

    if (!Output) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    *Output = NULL;
    if (!Keys || !Symbols || !Symbols->NumberOfFunctions) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    Count = Symbols->NumberOfFunctions;
    Index = calloc(1, sizeof(*Index));
    if (!Index) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    Index->Narrow = Narrow;
    Status = PhCopySymbols(Index, Keys, Symbols);
    if (Status) {
        goto End;
    }
    Status = PH_TELEMETRY_BUILD_FAILED;
    if (PhOnlineJitOpen(&Context)) {
        goto End;
    }
    if (Path) {
        memcpy(Header.Magic, "PHTABLE1", 8);
        Header.BuildId = BuildId;
        Header.Keys = PhDigest(PH_FNV_OFFSET, Keys, (size_t)Count * 8);
        if (PhLoadTable(Path, &Header, Index)) {
            if (!PhMapOrdinals(Index, Keys)) {
                *CacheHit = 1;
                Status = PH_TELEMETRY_SUCCESS;
                goto Compile;
            }
            PhOnlineJitReleaseTable(Index->Table);
            Index->Table = NULL;
        }
    }
    if (Narrow) {
        Status = PhOnlineJitCreateTable32Ex(
            Context, PhOnlineJitHashMultiplyShiftR, Keys, Count,
            PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT, &Index->Table
        );
    } else {
        Status = PhOnlineJitCreateTable64Ex(
            Context, PhOnlineJitHashMultiplyShiftR, Keys, Count,
            PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT, &Index->Table
        );
    }
    if (Status || PhMapOrdinals(Index, Keys)) {
        Status = PH_TELEMETRY_BUILD_FAILED;
        goto End;
    }
    if (Path) {
        // Cache publication is optional once the in-memory table is valid.
        (void)PhSaveTable(Path, &Header, Index->Table);
    }
Compile:
    //
    // A portable batch implementation remains available on hosts where
    // executable memory or the native backend is unavailable.
    //
    (void)PhOnlineJitCompileTableEx(
        Context, Index->Table, PhOnlineJitBackendRawDogJit, 16,
        PhOnlineJitMaxIsaAuto, PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH,
        NULL, NULL
    );
    *Output = Index;
    Index = NULL;
End:
    PhOnlineJitClose(Context);
    PhTelemetryCloseIndex(Index);
    return Status;
}

int32_t
PhTelemetryCreateIndex64(
    _In_ const uint64_t *EntryVas,
    _In_ const PH_TELEMETRY_SYMBOLS *Symbols,
    _Out_ PPH_TELEMETRY_INDEX *Index
    )
{
    return PhBuildIndex(EntryVas, Symbols, 0, NULL, 0, NULL, Index);
}

int32_t
PhTelemetryCreateIndex32(
    _In_ const uint32_t *EntryVas,
    _In_ const PH_TELEMETRY_SYMBOLS *Symbols,
    _Out_ PPH_TELEMETRY_INDEX *Index
    )
{
    return PhBuildIndex(EntryVas, Symbols, 1, NULL, 0, NULL, Index);
}

int32_t
PhTelemetryOpenOrCreateCachedIndex64(
    _In_ const uint64_t *EntryVas,
    _In_ const PH_TELEMETRY_SYMBOLS *Symbols,
    _In_z_ const char *BuildId,
    _In_z_ const char *CacheDir,
    _Out_ uint32_t *CacheHit,
    _Out_ PPH_TELEMETRY_INDEX *Index
    )
{
    uint64_t Digest;
    size_t Size;
    char *Path;
    int32_t Status;

    if (!CacheHit || !CacheDir || !*CacheDir || !BuildId || !*BuildId) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    *CacheHit = 0;
    Digest = PhDigest(PH_FNV_OFFSET, BuildId, strlen(BuildId));
    Size = strlen(CacheDir) + 32;
    Path = malloc(Size);
    if (!Path) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    snprintf(Path, Size, "%s/%016" PRIx64 ".phtbl", CacheDir, Digest);
    Status = PhBuildIndex(EntryVas, Symbols, 0, Path, Digest, CacheHit, Index);
    free(Path);
    return Status;
}

int32_t
PhTelemetryLookupBatch64(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_reads_(Count) const uint64_t *Vas,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Ordinals
    )
{
    uint32_t Keys[256];
    size_t Length;
    size_t Lane;
    uint32_t Slot;
    uint32_t Ordinal;
    int32_t Status;

    if (!Index || (Count && (!Vas || !Ordinals))) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    while (Count) {
        Length = Count;
        if (Index->Narrow) {
            Length = Count < 256 ? Count : 256;
            for (Lane = 0; Lane < Length; Lane++) {
                Keys[Lane] = (uint32_t)Vas[Lane];
            }
            Status = PhOnlineJitIndex32Batch(Index->Table, Keys, Length,
                                             Ordinals);
        } else {
            Status = PhOnlineJitIndex64Batch(Index->Table, Vas, Length,
                                             Ordinals);
        }
        if (Status) {
            return PH_TELEMETRY_BUILD_FAILED;
        }
        for (Lane = 0; Lane < Length; Lane++) {
            Slot = Ordinals[Lane];
            Ordinal = Slot < Index->NumberOfFunctions ?
                      Index->SlotToOrdinal[Slot] : UINT32_MAX;
            Ordinals[Lane] = Ordinal != UINT32_MAX &&
                Index->Functions[Ordinal].EntryVa == Vas[Lane] ?
                Ordinal : PH_TELEMETRY_INVALID_ORDINAL;
        }
        Count -= Length;
        Vas += Length;
        Ordinals += Length;
    }
    return PH_TELEMETRY_SUCCESS;
}

int32_t
PhTelemetryLookupBatch32(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_reads_(Count) const uint32_t *Vas,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Ordinals
    )
{
    uint64_t Entries[256];
    size_t Lane;
    size_t Length;
    int32_t Status;

    if (!Index || (Count && (!Vas || !Ordinals))) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    while (Count) {
        Length = Count < 256 ? Count : 256;
        for (Lane = 0; Lane < Length; Lane++) {
            Entries[Lane] = Vas[Lane];
        }
        Status = PhTelemetryLookupBatch64(Index, Entries, Length, Ordinals);
        if (Status) {
            return Status;
        }
        Vas += Length;
        Ordinals += Length;
        Count -= Length;
    }
    return PH_TELEMETRY_SUCCESS;
}

uint32_t
PhTelemetryResolveContainingFunction64(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_ uint64_t Pc
    )
{
    uint64_t Prefix = Pc >> 16;
    uint32_t Low = 0;
    uint32_t High;
    uint32_t Middle;
    int Before;
    const PH_PAGE_RANGE *Page;
    const PH_SCOPE_FUNCTION_RECORD *Function;

    if (!Index) {
        return PH_TELEMETRY_INVALID_ORDINAL;
    }
    High = Index->NumberOfPages;
    while (Low < High) {
        Middle = Low + (High - Low) / 2;
        Before = Index->Pages[Middle].Page <= Prefix;
        Low = Before ? Middle + 1 : Low;
        High = Before ? High : Middle;
    }
    if (!Low) {
        return PH_TELEMETRY_INVALID_ORDINAL;
    }
    Page = Index->Pages + Low - 1;
    Low = Page->First;
    High = Page->Limit;
    while (Low < High) {
        Middle = Low + (High - Low) / 2;
        Before = Index->Functions[Middle].EntryVa <= Pc;
        Low = Before ? Middle + 1 : Low;
        High = Before ? High : Middle;
    }

    // Prefer the innermost entry and retain enclosing overlapping symbols.
    while (Low && Index->PrefixEnd[Low - 1] >= Pc) {
        Function = Index->Functions + --Low;
        if (Pc - Function->EntryVa < Function->ByteSize) {
            return Low;
        }
    }
    return PH_TELEMETRY_INVALID_ORDINAL;
}

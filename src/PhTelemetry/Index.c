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
typedef const PH_TABLE_HEADER *PCPH_TABLE_HEADER;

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
_Success_(return != 0)
int
PhLoadTable(
    _In_z_ const char *Path,
    _In_ PCPH_TABLE_HEADER Expected,
    _In_ uint32_t Count,
    _Out_ PPH_ONLINE_JIT_TABLE *Table
    )
{
    PCPH_TABLE_HEADER Header;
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
        Header->Descriptor.Info.NumberOfKeys == Count &&
        Header->Descriptor.Info.KeySizeInBytes == 8) {
        Size -= sizeof(*Header);
        Digest = PhDigest(PH_FNV_OFFSET, Header,
                          offsetof(PH_TABLE_HEADER, Checksum));
        if (Header->Checksum == PhDigest(Digest, Header + 1, Size)) {
            Loaded = !PhOnlineJitImportCompactPilot(
                &Header->Descriptor, Header + 1, Size, Table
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
    _In_ PPH_ONLINE_JIT_TABLE Table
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
        PhOnlineJitReleaseTable(Index->PageTable);
        free(Index->PageSlotToIndex);
        free(Index->Pages4K);
        free(Index->SlotToOrdinal);
        free(Index->EntryOffsets);
        free(Index->Enclosing);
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
    _In_opt_z_ const char *Text,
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
uint64_t
PhLastByte(
    _In_ PCPH_SCOPE_FUNCTION_RECORD Function
    )
{
    uint64_t Entry = Function->EntryVa;
    uint64_t Span = Function->ByteSize - 1;

    return Span > UINT64_MAX - Entry ? UINT64_MAX : Entry + Span;
}

static
int32_t
PhCopySymbols(
    _Inout_ PPH_TELEMETRY_INDEX Index,
    _In_ const void *Keys,
    _In_ PCPH_TELEMETRY_SYMBOLS Symbols
    )
{
    uint32_t Count = Symbols->NumberOfFunctions;
    uint32_t Modules = Symbols->NumberOfModules;
    uint32_t Ordinal;
    uint32_t Id;
    uint32_t Previous = 0;
    uint64_t PreviousLast = 0;
    int Nested = 0;
    uint64_t Entry;
    uint64_t Last;
    uint64_t Span;
    size_t Capacity = 1;
    PPH_SCOPE_FUNCTION_RECORD Function;
    PPH_SCOPE_MODULE_RECORD Module;

    if (!Modules) {
        Modules = 1;
    }
    Index->NumberOfFunctions = Count;
    Index->NumberOfModules = Modules;
    Index->Functions = calloc(Count, sizeof(*Index->Functions));
    Index->Modules = calloc(Modules, sizeof(*Index->Modules));
    Index->SlotToOrdinal = calloc(Count, sizeof(uint32_t));

    //
    // A trailing page with no starts reads 16 masked lanes at Count.
    //

    Index->EntryOffsets = calloc((size_t)Count + 16, sizeof(uint16_t));
    Index->Strings = calloc(Capacity, 1);
    Index->StringsSize = 1;
    if (!Index->Functions || !Index->Modules || !Index->SlotToOrdinal ||
        !Index->Strings || !Index->EntryOffsets) {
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
        Index->EntryOffsets[Ordinal] = (uint16_t)(Entry & 4095);
        Function->ModuleIndex = Id;
        Function->ByteSize = Symbols->ByteSizes && Symbols->ByteSizes[Ordinal] ?
                             Symbols->ByteSizes[Ordinal] : 16;
        if (Symbols->Symbols &&
            !PhAddString(Index, &Capacity, Symbols->Symbols[Ordinal],
                         &Function->SymbolStringOffset)) {
            return PH_TELEMETRY_NO_MEMORY;
        }
        Last = PhLastByte(Function);
        Nested |= Last < PreviousLast;
        PreviousLast = Last;
        Module = &Index->Modules[Id];
        if (!Module->FunctionCount++) {
            Module->FirstFuncOrdinal = Ordinal;
            Module->BaseVa = Entry;
        }
        Span = Last - Module->BaseVa;
        if (Span >= Module->ByteSize) {
            Module->ByteSize = Span + (Span != UINT64_MAX);
        }
    }

    //
    // With nondecreasing ends the latest start also has the largest
    // end. Only a decrease can expose an earlier enclosing symbol.
    //

    if (Nested) {
        uint32_t Outer = PH_TELEMETRY_INVALID_ORDINAL;
        uint64_t Maximum = 0;

        Index->Enclosing = calloc(Count, sizeof(*Index->Enclosing));
        Index->PrefixEnd = calloc(Count, sizeof(*Index->PrefixEnd));
        if (!Index->Enclosing || !Index->PrefixEnd) {
            return PH_TELEMETRY_NO_MEMORY;
        }
        for (Ordinal = 0; Ordinal < Count; Ordinal++) {
            Last = PhLastByte(&Index->Functions[Ordinal]);
            if (Last > Maximum) {
                Maximum = Last;
            }
            Index->PrefixEnd[Ordinal] = Maximum;

            //
            // Pop shorter symbols to link directly to the nearest
            // earlier function with a strictly later end.
            //

            while (Outer != PH_TELEMETRY_INVALID_ORDINAL &&
                   PhLastByte(&Index->Functions[Outer]) <= Last) {
                Outer = Index->Enclosing[Outer];
            }
            Index->Enclosing[Ordinal] = Outer;
            Outer = Ordinal;
        }
    }
    return PH_TELEMETRY_SUCCESS;
}

static
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhMapOrdinals(
    _In_ PPH_ONLINE_JIT_TABLE Table,
    _In_ int Narrow,
    _In_ const void *Keys,
    _In_ uint32_t Count,
    _Out_writes_(Count) uint32_t *Map
    )
{
    uint32_t Slots[1024];
    uint32_t Offset = 0;
    uint32_t Length;
    uint32_t Lane;
    uint32_t Slot;
    int32_t Status;

    memset(Map, 0xff, (size_t)Count * sizeof(uint32_t));
    while (Offset < Count) {
        Length = Count - Offset;
        if (Length > 1024) {
            Length = 1024;
        }
        if (Narrow) {
            Status = PhOnlineJitIndex32Batch(
                Table, (const uint32_t *)Keys + Offset, Length, Slots
            );
        } else {
            Status = PhOnlineJitIndex64Batch(
                Table, (const uint64_t *)Keys + Offset, Length, Slots
            );
        }
        if (Status) {
            return PH_TELEMETRY_BUILD_FAILED;
        }
        for (Lane = 0; Lane < Length; Lane++) {
            Slot = Slots[Lane];
            if (Slot >= Count || Map[Slot] != UINT32_MAX) {
                return PH_TELEMETRY_BUILD_FAILED;
            }
            Map[Slot] = Offset + Lane;
        }
        Offset += Length;
    }
    return PH_TELEMETRY_SUCCESS;
}

static
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhCreateTable(
    _In_ PPH_ONLINE_JIT_CONTEXT Context,
    _In_ int Narrow,
    _In_ const void *Keys,
    _In_ uint32_t Count,
    _Out_writes_(Count) uint32_t *Map,
    _Out_ PPH_ONLINE_JIT_TABLE *Table,
    _In_opt_z_ const char *Path,
    _In_ uint64_t BuildId,
    _Inout_opt_ uint32_t *CacheHit
    )
{
    PH_TABLE_HEADER Header = {0};
    PH_ONLINE_JIT_CREATE_FLAGS Flags = {0};
    int32_t Status;

    //
    // Only wide indexes have a cache path. Validate every slot even
    // after the key digest and the serialized payload have matched.
    //

    if (Path) {
        memcpy(Header.Magic, "PHTABLE1", 8);
        Header.BuildId = BuildId;
        Header.Keys = PhDigest(PH_FNV_OFFSET, Keys, (size_t)Count * 8);
        if (PhLoadTable(Path, &Header, Count, Table)) {
            if (!PhMapOrdinals(*Table, Narrow, Keys, Count, Map)) {
                if (CacheHit) {
                    *CacheHit = 1;
                }
                return PH_TELEMETRY_SUCCESS;
            }
            PhOnlineJitReleaseTable(*Table);
            *Table = NULL;
        }
    }
    Flags.CompactPilot = 1;
    if (Narrow) {
        Status = PhOnlineJitCreateTable32Ex(
            Context, PhOnlineJitHashMultiplyShiftR, Keys, Count, &Flags, Table
        );
    } else {
        Status = PhOnlineJitCreateTable64Ex(
            Context, PhOnlineJitHashMultiplyShiftR, Keys, Count, &Flags, Table
        );
    }
    if (Status || PhMapOrdinals(*Table, Narrow, Keys, Count, Map)) {
        PhOnlineJitReleaseTable(*Table);
        *Table = NULL;
        return PH_TELEMETRY_BUILD_FAILED;
    }
    if (Path) {
        (void)PhSaveTable(Path, &Header, *Table);
    }
    return PH_TELEMETRY_SUCCESS;
}

static
void
PhCompileTable(
    _In_ PPH_ONLINE_JIT_CONTEXT Context,
    _Inout_ PPH_ONLINE_JIT_TABLE Table
    )
{
    PH_ONLINE_JIT_COMPILE_FLAGS Flags = {0};

    //
    // Keep the portable batch implementation if executable memory or the
    // native backend is unavailable.
    //

    Flags.DeepPrefetchBatch = 1;
    (void)PhOnlineJitCompileTableEx(
        Context, Table, PhOnlineJitBackendRawDogJit, 16,
        PhOnlineJitMaxIsaAuto, &Flags, NULL, NULL
    );
}

//
// Entry addresses are sorted. Merge overlapping page runs by appending
// only their uncovered tails. Count first to size the directory exactly,
// even for dense symbols or widely separated modules.
//

static
uint64_t
PhCollectPages(
    _Inout_ PPH_TELEMETRY_INDEX Index
    )
{
    PCPH_SCOPE_FUNCTION_RECORD Function;
    uint32_t Ordinal;
    uint64_t Count = 0;
    uint64_t Next = 0;
    uint64_t Page;
    uint64_t Last;

    for (Ordinal = 0; Ordinal < Index->NumberOfFunctions; Ordinal++) {
        Function = &Index->Functions[Ordinal];
        Page = Function->EntryVa >> 12;
        Last = PhLastByte(Function) >> 12;
        if (Last - Page >= 64) {
            Index->HasLargeSpans = 1;
            Last = Page;
        }
        if (Last < Next) {
            continue;
        }
        if (Page < Next) {
            Page = Next;
        }
        if (Index->Pages4K) {
            while (Page <= Last) {
                Index->Pages4K[Count++].Page = Page++;
            }
        } else {
            Count += Last - Page + 1;
        }
        Next = Last + 1;
    }
    return Count;
}

//
// Use the last word of the 24-byte page record to narrow dense slices.
// Eight 512-byte bins can each hold up to 15 starts in a four-bit count.
// A zero word leaves the original slice intact, including on overflow.
//

static
uint32_t
PhPageBinCounts(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_ PCPH_PAGE4K_RANGE Range
    )
{
    uint32_t Count = Range->Limit - Range->First;
    uint32_t Bins = 0;
    uint32_t Ordinal;
    uint32_t Shift;

    if (Count <= 16 || Count > 8 * 15) {
        return 0;
    }
    for (Ordinal = Range->First; Ordinal < Range->Limit; Ordinal++) {
        Shift = 4 * (Index->EntryOffsets[Ordinal] >> 9);
        if (((Bins >> Shift) & 15) == 15) {
            return 0;
        }
        Bins += 1u << Shift;
    }
    return Bins;
}

static
int32_t
PhBuildPageDirectory(
    _In_ PPH_ONLINE_JIT_CONTEXT Context,
    _Inout_ PPH_TELEMETRY_INDEX Index,
    _In_opt_z_ const char *Path,
    _In_ uint64_t BuildId
    )
{
    uint64_t Pages = PhCollectPages(Index);
    uint32_t Count;
    uint32_t Id;
    uint32_t Ordinal = 0;
    PPH_PAGE4K_RANGE Range;
    PPH_PAGE_RANGE Page = NULL;
    uint64_t Maximum = 0;
    uint32_t *Map;
    void *Keys;

    if (Pages > UINT32_MAX) {
        return PH_TELEMETRY_OVERFLOW;
    }
    Count = Index->NumberOfPages4K = (uint32_t)Pages;
    Index->Pages4K = calloc(Count, sizeof(*Index->Pages4K));
    if (!Index->Pages4K) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    PhCollectPages(Index);

    //
    // Only a large span can reach an unlisted page. Each 64 KiB
    // fallback range has at least one 4 KiB page and one entry.
    //

    if (Index->HasLargeSpans) {
        uint32_t Capacity = Index->NumberOfFunctions;

        if (Count < Capacity) {
            Capacity = Count;
        }
        Index->Pages = calloc(Capacity, sizeof(*Index->Pages));
        if (!Index->Pages) {
            return PH_TELEMETRY_NO_MEMORY;
        }
    }
    for (Id = 0; Id < Count; Id++) {
        Range = &Index->Pages4K[Id];
        Range->First = Ordinal;
        Range->Carry = Ordinal && Maximum >= (Range->Page << 12) ?
                       Ordinal - 1 : PH_TELEMETRY_INVALID_ORDINAL;
        while (Ordinal < Index->NumberOfFunctions &&
               Index->Functions[Ordinal].EntryVa >> 12 == Range->Page) {
            Ordinal++;
        }
        Range->Limit = Ordinal;
        Range->BinCounts = PhPageBinCounts(Index, Range);
        if (Range->First == Ordinal) {
            continue;
        }
        Maximum = Index->PrefixEnd ? Index->PrefixEnd[Ordinal - 1] :
                  PhLastByte(&Index->Functions[Ordinal - 1]);
        if (Index->Pages) {
            if (!Page || Page->Page != Range->Page >> 4) {
                Page = &Index->Pages[Index->NumberOfPages++];
                Page->Page = Range->Page >> 4;
                Page->First = Range->First;
            }
            Page->Limit = Ordinal;
        }
    }
    if (Count < 2) {
        return PH_TELEMETRY_SUCCESS;
    }
    //
    // The sorted directory is complete. Keep it usable if either
    // optional allocation or the page solve fails.
    //
    Map = calloc(Count, sizeof(*Map));
    if (!Map) {
        return PH_TELEMETRY_SUCCESS;
    }
    Keys = calloc(Count, Index->Narrow ? sizeof(uint32_t) : sizeof(uint64_t));
    if (!Keys) {
        free(Map);
        return PH_TELEMETRY_SUCCESS;
    }
    for (Id = 0; Id < Count; Id++) {
        if (Index->Narrow) {
            ((uint32_t *)Keys)[Id] = (uint32_t)Index->Pages4K[Id].Page;
        } else {
            ((uint64_t *)Keys)[Id] = Index->Pages4K[Id].Page;
        }
    }
    if (PhCreateTable(Context, Index->Narrow, Keys, Count, Map,
                      &Index->PageTable, Path, BuildId, NULL)) {
        free(Map);
    } else {
        Index->PageSlotToIndex = Map;
        PhCompileTable(Context, Index->PageTable);
    }
    free(Keys);
    return PH_TELEMETRY_SUCCESS;
}

static
_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhBuildIndex(
    _In_ const void *Keys,
    _In_ PCPH_TELEMETRY_SYMBOLS Symbols,
    _In_ int Narrow,
    _In_opt_z_ const char *CacheDir,
    _In_ uint64_t BuildId,
    _Inout_opt_ uint32_t *CacheHit,
    _Out_ PPH_TELEMETRY_INDEX *Output
    )
{
    PPH_ONLINE_JIT_CONTEXT Context = NULL;
    char *Path = NULL;
    size_t Size = 0;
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
    if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION ||
        PhOnlineJitOpen(&Context)) {
        goto End;
    }
    if (CacheDir) {
        Size = strlen(CacheDir);
        if (Size > SIZE_MAX - 32) {
            Status = PH_TELEMETRY_OVERFLOW;
            goto End;
        }
        Size += 32;
        Path = malloc(Size);
        if (!Path) {
            Status = PH_TELEMETRY_NO_MEMORY;
            goto End;
        }
        snprintf(Path, Size, "%s/%016" PRIx64 ".phtbl", CacheDir, BuildId);
    }
    Status = PhCreateTable(Context, Narrow, Keys, Count, Index->SlotToOrdinal,
                           &Index->Table, Path, BuildId, CacheHit);
    if (Status) {
        //
        // The page directory can also verify exact entries if a small
        // or narrow address set cannot be solved.
        //

        if (Count != 1 && !Narrow) {
            goto End;
        }
    } else {
        PhCompileTable(Context, Index->Table);
    }

    //
    // Cache only the pilot for the occupied page keys. Reconstruct
    // these keys and every range from current byte sizes on each open.
    //

    if (Path) {
        snprintf(Path, Size, "%s/%016" PRIx64 ".ph4k", CacheDir, BuildId);
    }
    Status = PhBuildPageDirectory(Context, Index, Path, BuildId);
    if (Status) {
        goto End;
    }
    *Output = Index;
    Index = NULL;
End:
    free(Path);
    PhOnlineJitClose(Context);
    PhTelemetryCloseIndex(Index);
    return Status;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryCreateIndex64(
    _In_reads_(Symbols->NumberOfFunctions) const uint64_t *EntryVas,
    _In_ PCPH_TELEMETRY_SYMBOLS Symbols,
    _Out_ PPH_TELEMETRY_INDEX *Index
    )
{
    return PhBuildIndex(EntryVas, Symbols, 0, NULL, 0, NULL, Index);
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryCreateIndex32(
    _In_reads_(Symbols->NumberOfFunctions) const uint32_t *EntryVas,
    _In_ PCPH_TELEMETRY_SYMBOLS Symbols,
    _Out_ PPH_TELEMETRY_INDEX *Index
    )
{
    return PhBuildIndex(EntryVas, Symbols, 1, NULL, 0, NULL, Index);
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryOpenOrCreateCachedIndex64(
    _In_reads_(Symbols->NumberOfFunctions) const uint64_t *EntryVas,
    _In_ PCPH_TELEMETRY_SYMBOLS Symbols,
    _In_z_ const char *BuildId,
    _In_z_ const char *CacheDir,
    _Out_ uint32_t *CacheHit,
    _Out_ PPH_TELEMETRY_INDEX *Index
    )
{
    uint64_t Digest;

    if (!CacheHit || !CacheDir || !*CacheDir || !BuildId || !*BuildId) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    *CacheHit = 0;
    Digest = PhDigest(PH_FNV_OFFSET, BuildId, strlen(BuildId));
    return PhBuildIndex(EntryVas, Symbols, 0, CacheDir, Digest, CacheHit,
                        Index);
}

_Success_(return == PH_TELEMETRY_SUCCESS)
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
    if (!Index->Table) {
        PhTelemetryResolveContainingBatch64(Index, Vas, Count, Ordinals);
        for (Lane = 0; Lane < Count; Lane++) {
            Ordinal = Ordinals[Lane];
            if (Ordinal != PH_TELEMETRY_INVALID_ORDINAL &&
                Index->Functions[Ordinal].EntryVa != Vas[Lane]) {
                Ordinals[Lane] = PH_TELEMETRY_INVALID_ORDINAL;
            }
        }
        return PH_TELEMETRY_SUCCESS;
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

_Success_(return == PH_TELEMETRY_SUCCESS)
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

static
uint32_t
PhCheckExtent(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_ uint64_t Pc,
    _In_ uint32_t Ordinal
    )
{
    PCPH_SCOPE_FUNCTION_RECORD Function;

    //
    // A prefix maximum can belong to an earlier enclosing symbol.
    // Check the actual extent before accepting a candidate, including
    // on pages with no entries of their own.
    //
    while (Ordinal != PH_TELEMETRY_INVALID_ORDINAL) {
        Function = &Index->Functions[Ordinal];
        if (Pc - Function->EntryVa < Function->ByteSize) {
            return Ordinal;
        }
        if (!Index->PrefixEnd || Index->PrefixEnd[Ordinal] < Pc) {
            break;
        }
        Ordinal = Index->Enclosing[Ordinal];
    }
    return PH_TELEMETRY_INVALID_ORDINAL;
}

static
uint32_t
PhResolveLargeSpan(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_ uint64_t Pc
    )
{
    uint64_t Prefix = Pc >> 16;
    uint32_t Low = 0;
    uint32_t High = Index->NumberOfPages;
    uint32_t Middle;
    PCPH_PAGE_RANGE Page;

    while (Low < High) {
        Middle = Low + (High - Low) / 2;
        if (Index->Pages[Middle].Page <= Prefix) {
            Low = Middle + 1;
        } else {
            High = Middle;
        }
    }
    if (!Low) {
        return PH_TELEMETRY_INVALID_ORDINAL;
    }
    Page = Index->Pages + Low - 1;
    Low = Page->First;
    High = Page->Limit;
    while (Low < High) {
        Middle = Low + (High - Low) / 2;
        if (Index->Functions[Middle].EntryVa <= Pc) {
            Low = Middle + 1;
        } else {
            High = Middle;
        }
    }
    return PhCheckExtent(Index, Pc, Low - 1);
}

static
uint32_t
PhResolveSlice(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_ uint64_t Pc,
    _In_ PCPH_PAGE4K_RANGE Range
    )
{
    uint32_t Low = Range->First;
    uint32_t High = Range->Limit;
    uint32_t Middle;
    uint16_t Offset = (uint16_t)(Pc & 4095);
    const uint16_t *Entries;
    uint16_t Count;
    uint16_t Lane;
    uint16_t Rank = 0;
    uint32_t Prefix;
    uint32_t Pairs;

    if (Range->BinCounts) {
        //
        // Move the selected count to the top nibble. Sum adjacent
        // nibble pairs, then sum those bytes in the high byte. The
        // largest possible sum is 120, so no byte carries.
        //

        Prefix = Range->BinCounts << (28 - 4 * (Offset >> 9));
        Pairs = (Prefix & 0x0f0f0f0fu) + ((Prefix >> 4) & 0x0f0f0f0fu);
        High = Low + ((Pairs * 0x01010101u) >> 24);
        Low = High - (Prefix >> 28);
    }

    //
    // At most eight splits for 4096 distinct starts. Compare the final
    // 16 offsets together, masking out entries past the end of the slice.
    //
    while (High - Low > 16) {
        Middle = Low + (High - Low) / 2;
        if (Index->EntryOffsets[Middle] <= Offset) {
            Low = Middle + 1;
        } else {
            High = Middle;
        }
    }
    Entries = Index->EntryOffsets + Low;
    Count = (uint16_t)(High - Low);
    for (Lane = 0; Lane < 16; Lane++) {
        Rank += (Lane < Count) & (Entries[Lane] <= Offset);
    }
    Low += Rank;
    return PhCheckExtent(Index, Pc, Low == Range->First ? Range->Carry :
                                                         Low - 1);
}

static
uint32_t
PhResolvePage(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_ uint64_t Pc,
    _In_ uint32_t Slot
    )
{
    uint64_t Page = Pc >> 12;
    uint32_t Id;
    uint32_t Low = 0;
    uint32_t High = Index->NumberOfPages4K;
    PCPH_PAGE4K_RANGE Range;

    if (Index->Narrow && Page > UINT32_MAX) {
        return PH_TELEMETRY_INVALID_ORDINAL;
    }
    if (Slot < High) {
        Id = Index->PageSlotToIndex[Slot];
    } else {
        //
        // Direct singleton, or sorted pages if hashing is unavailable.
        //

        while (High - Low > 1) {
            Id = Low + (High - Low) / 2;
            if (Index->Pages4K[Id].Page <= Page) {
                Low = Id;
            } else {
                High = Id;
            }
        }
        Id = Low;
    }
    Range = &Index->Pages4K[Id];
    if (Range->Page != Page) {
        return Index->HasLargeSpans ? PhResolveLargeSpan(Index, Pc) :
                                      PH_TELEMETRY_INVALID_ORDINAL;
    }
    return PhResolveSlice(Index, Pc, Range);
}

uint32_t
PhTelemetryResolveContainingFunction64(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_ uint64_t Pc
    )
{
    uint64_t Page = Pc >> 12;
    uint32_t Slot = UINT32_MAX;

    if (!Index || (Index->Narrow && Page > UINT32_MAX)) {
        return PH_TELEMETRY_INVALID_ORDINAL;
    }
    if (Index->PageTable) {
        if (Index->Narrow) {
            PhOnlineJitIndex32(Index->PageTable, (uint32_t)Page, &Slot);
        } else {
            PhOnlineJitIndex64(Index->PageTable, Page, &Slot);
        }
    }
    return PhResolvePage(Index, Pc, Slot);
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryResolveContainingBatch64(
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_reads_(Count) const uint64_t *Pcs,
    _In_ size_t Count,
    _Out_writes_(Count) uint32_t *Ordinals
    )
{
    uint32_t Keys32[256];
    uint64_t Keys64[256];
    size_t Length;
    size_t Lane;
    int HasSlots;

    if (!Index || (Count && (!Pcs || !Ordinals))) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    while (Count) {
        Length = Count < 256 ? Count : 256;
        if (!Index->PageTable) {
            HasSlots = 0;
        } else if (Index->Narrow) {
            for (Lane = 0; Lane < Length; Lane++) {
                Keys32[Lane] = (uint32_t)(Pcs[Lane] >> 12);
            }
            HasSlots = !PhOnlineJitIndex32Batch(
                Index->PageTable, Keys32, Length, Ordinals
            );
        } else {
            for (Lane = 0; Lane < Length; Lane++) {
                Keys64[Lane] = Pcs[Lane] >> 12;
            }
            HasSlots = !PhOnlineJitIndex64Batch(
                Index->PageTable, Keys64, Length, Ordinals
            );
        }
        //
        // Verify full page tags even for narrow keys. A high PC cannot
        // alias a low page through the truncated hash input.
        //
        for (Lane = 0; Lane < Length; Lane++) {
            Ordinals[Lane] = PhResolvePage(
                Index, Pcs[Lane], HasSlots ? Ordinals[Lane] : UINT32_MAX
            );
        }
        Pcs += Length;
        Ordinals += Length;
        Count -= Length;
    }
    return PH_TELEMETRY_SUCCESS;
}

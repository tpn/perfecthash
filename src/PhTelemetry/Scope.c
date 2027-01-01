/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Scope.c

Abstract:

    PHSCOPE1 stream writer and validated zero-copy views.

--*/

#include "PhTelemetryInternal.h"
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(PH_SCOPE_HEADER) == 128, "Header stride");
_Static_assert(offsetof(PH_SCOPE_HEADER, Flags) == 12, "Flags offset");
_Static_assert(sizeof(PH_SCOPE_MODULE_RECORD) == 32, "Module stride");
_Static_assert(sizeof(PH_SCOPE_FUNCTION_RECORD) == 24, "Function stride");
_Static_assert(sizeof(PH_SCOPE_EPOCH_META) == 72, "Epoch stride");
_Static_assert(offsetof(PH_SCOPE_EPOCH_META, DataRelOffset) == 48, "Offset");

static
uint64_t
PhAlign(
    _In_ uint64_t Size
    )
{
    return (Size + 63) & ~UINT64_C(63);
}

static
int
PhCheckRecords(
    _In_ PCPH_SCOPE_HEADER Header,
    _In_ PCPH_SCOPE_MODULE_RECORD Modules,
    _In_ PCPH_SCOPE_FUNCTION_RECORD Functions,
    _In_ const char *Strings
    )
{
    uint32_t Index;
    uint32_t Count = Header->NumberOfFunctions;
    uint32_t Size = Header->StringsSize;
    PCPH_SCOPE_MODULE_RECORD Module;

    if (Header->EpochEncoding > 1 || !Size || *Strings || Strings[Size - 1]) {
        return 0;
    }
    for (Index = 0; Index < Header->NumberOfModules; Index++) {
        Module = &Modules[Index];
        if (Module->NameStringOffset >= Size ||
            Module->BuildIdStringOffset >= Size ||
            Module->FirstFuncOrdinal > Count ||
            Module->FunctionCount > Count - Module->FirstFuncOrdinal) {
            return 0;
        }
    }
    for (Index = 0; Index < Count; Index++) {
        if (Functions[Index].SymbolStringOffset >= Size ||
            Functions[Index].ModuleIndex >= Header->NumberOfModules) {
            return 0;
        }
    }
    return 1;
}

static
int
PhCheckEpoch(
    _In_ PCPH_SCOPE_HEADER Header,
    _In_ PCPH_SCOPE_EPOCH_META Meta,
    _In_ const uint32_t *Data
    )
{
    uint32_t Count = Header->NumberOfFunctions;
    uint32_t Length = Meta->RecordCount;
    uint64_t Offset = Meta->DataRelOffset;
    uint64_t Width = Header->EpochEncoding ? 8 : 4;
    uint32_t Index;
    uint32_t Active = 0;
    uint64_t Total = 0;

    if (Offset % 4 || Offset > Header->EpochsDataSize ||
        Length > (Header->EpochsDataSize - Offset) / Width ||
        (Meta->TopSpikeOrdinal != UINT32_MAX &&
         Meta->TopSpikeOrdinal >= Count) ||
        (Header->EpochEncoding ? Length > Count : Length != Count)) {
        return 0;
    }
    Data += Offset / 4;
    for (Index = 0; Index < Length; Index++) {
        if (Header->EpochEncoding) {
            if (*Data >= Count || (Index && *Data <= Data[-2])) {
                return 0;
            }
            Data++;
        }
        Active += *Data != 0;
        Total += *Data++;
    }
    return Meta->TotalEvents == Total && Meta->ActiveFunctions == Active;
}

static
int
PhSection(
    _In_ uint64_t Offset,
    _In_ uint64_t Length,
    _In_ uint64_t Limit
    )
{
    return !(Offset & 63) && Offset <= Limit && Length <= Limit - Offset;
}

_Success_(return == PH_TELEMETRY_SUCCESS)
int32_t
PhTelemetryReadScopeFile(
    _In_z_ const char *Path,
    _Out_ PPH_SCOPE_VIEW View
    )
{
    const void *Base;
    const uint8_t *Bytes;
    PCPH_SCOPE_HEADER Header;
    PH_SCOPE_VIEW Result;
    uint32_t Epoch;
    size_t Size;
    int32_t Status;

    if (!View || !Path) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    memset(View, 0, sizeof(*View));
    Status = PhMapFile(Path, &Base, &Size);
    if (Status) {
        return Status;
    }
    Bytes = Base;
    Header = Base;
    if (Size < sizeof(*Header) || memcmp(Header->Magic, "PHSCOPE1", 8) ||
        Header->Version != 1 || Header->ModulesOffset < sizeof(*Header) ||
        !PhSection(Header->ModulesOffset,
                   (uint64_t)Header->NumberOfModules * sizeof(*Result.Modules),
                   Header->FunctionsOffset) ||
        !PhSection(Header->FunctionsOffset,
                   (uint64_t)Header->NumberOfFunctions *
                       sizeof(*Result.Functions),
                   Header->EpochsMetaOffset) ||
        !PhSection(Header->EpochsMetaOffset,
                   (uint64_t)Header->NumberOfEpochs * sizeof(*Result.Epochs),
                   Header->EpochsDataOffset) ||
        !PhSection(Header->EpochsDataOffset, Header->EpochsDataSize,
                   Header->StringsOffset) ||
        !PhSection(Header->StringsOffset, Header->StringsSize, Size)) {
        goto Invalid;
    }
    Result.Header = Header;
    Result.Modules = (const void *)(Bytes + Header->ModulesOffset);
    Result.Functions = (const void *)(Bytes + Header->FunctionsOffset);
    Result.Epochs = (const void *)(Bytes + Header->EpochsMetaOffset);
    Result.Data = (const void *)(Bytes + Header->EpochsDataOffset);
    Result.Strings = (const char *)(Bytes + Header->StringsOffset);
    Result.Size = Size;
    if (!PhCheckRecords(Header, Result.Modules, Result.Functions,
                        Result.Strings)) {
        goto Invalid;
    }
    for (Epoch = 0; Epoch < Header->NumberOfEpochs; Epoch++) {
        if (!PhCheckEpoch(Header, &Result.Epochs[Epoch], Result.Data)) {
            goto Invalid;
        }
    }
    *View = Result;
    return PH_TELEMETRY_SUCCESS;

Invalid:
    PhUnmapFile(Base, Size);
    return PH_TELEMETRY_INVALID_IMAGE;
}

void
PhTelemetryCloseScopeFile(
    _Inout_ PPH_SCOPE_VIEW View
    )
{
    if (View && View->Header) {
        PhUnmapFile(View->Header, View->Size);
        memset(View, 0, sizeof(*View));
    }
}

static
int
PhWriteSection(
    _In_ FILE *File,
    _In_reads_bytes_opt_(Size) const void *Bytes,
    _In_ size_t Size
    )
{
    static const uint8_t Zeros[64] = {0};
    size_t Pad = (size_t)(PhAlign(Size) - Size);

    if (!Size) {
        return 1;
    }
    return Bytes && fwrite(Bytes, 1, Size, File) == Size &&
           fwrite(Zeros, 1, Pad, File) == Pad;
}

static
int32_t
PhWriteImage(
    _In_z_ const char *Path,
    _In_ PCPH_SCOPE_HEADER Input,
    _In_ PCPH_SCOPE_MODULE_RECORD Modules,
    _In_ PCPH_SCOPE_FUNCTION_RECORD Functions,
    _In_opt_ PCPH_SCOPE_EPOCH_META Epochs,
    _In_opt_ const uint32_t *const *Counts,
    _In_ const char *Strings,
    _In_opt_ PCPH_RETIRED_EPOCH Retired
    )
{
    PH_SCOPE_HEADER Header = *Input;
    uint32_t Count = Header.NumberOfFunctions;
    uint32_t Number = Header.NumberOfEpochs;
    uint32_t Epoch;
    uint32_t Index;
    int Sparse = Header.EpochEncoding != 0;
    uint64_t DataSize = 0;
    uint64_t Total;
    size_t Active;
    size_t ModuleBytes = Header.NumberOfModules * sizeof(*Modules);
    size_t FunctionBytes = Count * sizeof(*Functions);
    size_t MetaBytes = Number * sizeof(*Epochs);
    PPH_SCOPE_EPOCH_META Metadata = NULL;
    PPH_SCOPE_EPOCH_META Meta;
    uint32_t *Buffer = NULL;
    const uint32_t *Data;
    const uint32_t *Pair;
    FILE *File;
    char *Temporary;
    int Success;
    int32_t Status = PH_TELEMETRY_INVALID_ARGUMENT;

    if (!PhCheckRecords(&Header, Modules, Functions, Strings)) {
        return Status;
    }
    if (Number) {
        Metadata = calloc(Number, sizeof(*Metadata));
        if (!Metadata) {
            return PH_TELEMETRY_NO_MEMORY;
        }
    }
    for (Epoch = 0; Epoch < Number; Epoch++) {
        Meta = &Metadata[Epoch];
        *Meta = Retired ? Retired[Epoch].Meta : Epochs[Epoch];
        if (!Retired) {
            if (!Counts[Epoch]) {
                goto End;
            }
            Total = 0;
            Active = 0;
            for (Index = 0; Index < Count; Index++) {
                Active += Counts[Epoch][Index] != 0;
                Total += Counts[Epoch][Index];
            }
            Meta->ActiveFunctions = (uint32_t)Active;
            Meta->TotalEvents = Total;
        }
        if (Meta->TopSpikeOrdinal != UINT32_MAX &&
            Meta->TopSpikeOrdinal >= Count) {
            goto End;
        }
        Meta->ReservedF = 0;
        Meta->DataRelOffset = DataSize;
        Meta->RecordCount = Sparse ? Meta->ActiveFunctions : Count;
        DataSize += (uint64_t)Meta->RecordCount * (Sparse ? 8 : 4);
        if (DataSize < Meta->DataRelOffset) {
            Status = PH_TELEMETRY_OVERFLOW;
            goto End;
        }
    }
    memcpy(Header.Magic, "PHSCOPE1", 8);
    Header.Version = 1;
    memset(Header.Reserved, 0, sizeof(Header.Reserved));
    Header.ModulesOffset = sizeof(Header);
    Header.FunctionsOffset = Header.ModulesOffset + PhAlign(ModuleBytes);
    Header.EpochsMetaOffset = Header.FunctionsOffset + PhAlign(FunctionBytes);
    Header.EpochsDataOffset = Header.EpochsMetaOffset + PhAlign(MetaBytes);
    Header.EpochsDataSize = DataSize;
    if (DataSize > SIZE_MAX - Header.EpochsDataOffset - 63) {
        Status = PH_TELEMETRY_OVERFLOW;
        goto End;
    }
    Header.StringsOffset = Header.EpochsDataOffset + PhAlign(DataSize);
    if (Number && Count && (Sparse != (Retired != NULL))) {
        Buffer = calloc(Count, Sparse ? 8 : 4);
        if (!Buffer) {
            Status = PH_TELEMETRY_NO_MEMORY;
            goto End;
        }
    }
    File = PhCreateTemporary(Path, &Temporary);
    if (!File) {
        Status = PH_TELEMETRY_IO_ERROR;
        goto End;
    }
    Success = PhWriteSection(File, &Header, sizeof(Header)) &&
              PhWriteSection(File, Modules, ModuleBytes) &&
              PhWriteSection(File, Functions, FunctionBytes) &&
              PhWriteSection(File, Metadata, MetaBytes);
    for (Epoch = 0; Success && Epoch < Number; Epoch++) {
        Meta = &Metadata[Epoch];
        Data = Retired ? Retired[Epoch].Pairs : Counts[Epoch];
        if (Buffer && Sparse) {
            Active = 0;
            for (Index = 0; Index < Count; Index++) {
                if (Data[Index]) {
                    Buffer[Active++] = Index;
                    Buffer[Active++] = Data[Index];
                }
            }
            Data = Buffer;
        } else if (Buffer) {
            memset(Buffer, 0, Count * sizeof(*Buffer));
            Pair = Data;
            for (Index = 0; Index < Meta->ActiveFunctions; Index++) {
                Buffer[*Pair] = Pair[1];
                Pair += 2;
            }
            Data = Buffer;
        }
        if (Meta->RecordCount) {
            Success = fwrite(Data, Sparse ? 8 : 4, Meta->RecordCount, File) ==
                      Meta->RecordCount;
        }
    }
    if (Success) {
        static const uint8_t Zeros[64] = {0};
        size_t Pad = (size_t)(PhAlign(DataSize) - DataSize);

        Success = fwrite(Zeros, 1, Pad, File) == Pad &&
                  PhWriteSection(File, Strings, Header.StringsSize);
    }
    Status = PhPublishFile(File, Temporary, Path, Success);
End:
    free(Metadata);
    free(Buffer);
    return Status;
}

int32_t
PhWriteRetired(
    _In_z_ const char *Path,
    _In_ PCPH_SCOPE_HEADER Header,
    _In_ PCPH_TELEMETRY_INDEX Index,
    _In_opt_ PCPH_RETIRED_EPOCH Epochs
    )
{
    return PhWriteImage(Path, Header, Index->Modules, Index->Functions,
                        NULL, NULL, Index->Strings, Epochs);
}

int32_t
PhTelemetryWriteScopeFile(
    _In_z_ const char *Path,
    _In_ PCPH_SCOPE_HEADER Header,
    _In_ PCPH_SCOPE_MODULE_RECORD Modules,
    _In_ PCPH_SCOPE_FUNCTION_RECORD Functions,
    _In_opt_ PCPH_SCOPE_EPOCH_META Epochs,
    _In_opt_ const uint32_t *const *Counts,
    _In_ const char *Strings
    )
{
    if (!Path || !Header || !Modules || !Functions || !Strings ||
        (Header->NumberOfEpochs && (!Epochs || !Counts))) {
        return PH_TELEMETRY_INVALID_ARGUMENT;
    }
    return PhWriteImage(Path, Header, Modules, Functions,
                        Epochs, Counts, Strings, NULL);
}

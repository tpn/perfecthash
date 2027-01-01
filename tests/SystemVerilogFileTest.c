/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    SystemVerilogFileTest.c

Abstract:

    Verify that a failed extension cannot cause writes to an unmapped
    or undersized SystemVerilog output file. Check independent bank
    padding and exercise direct 64-bit keys with two pre-solved graphs
    that the CLI solver cannot construct.

--*/

#include "stdafx.h"
#include <stdio.h>
#include <string.h>

static BOOLEAN UnmapOnFailure;

static
HRESULT
STDAPICALLTYPE
FailExtend(
    _In_ PPERFECT_HASH_FILE File,
    _In_ PLARGE_INTEGER EndOfFile
    )
{
    if (EndOfFile->QuadPart <= File->FileInfo.EndOfFile.QuadPart) {
        return E_INVALIDARG;
    }
    if (UnmapOnFailure) {
        File->BaseAddress = NULL;
    }
    return E_OUTOFMEMORY;
}

//
// With a table name, write the fixture into a private generated project.
// The default test checks the same RTL in memory without any HDL tools.
//

static
_Success_(return != FALSE)
BOOLEAN
EmitFile(
    _Inout_ PPERFECT_HASH_CONTEXT Context,
    _In_ PFILE_WORK_ITEM Item,
    _In_ PFILE_WORK_CALLBACK_IMPL Callback,
    _In_z_ PCSZ Suffix,
    _In_ BOOLEAN WriteFiles,
    _Out_writes_z_(Capacity) PCHAR Output,
    _In_ SIZE_T Capacity
    )
{
    CHAR Name[256];
    PPERFECT_HASH_FILE File;
    SIZE_T Size;
    SIZE_T Written;
    FILE *Stream;
    int Length;

    File = *Item->FilePointer;
    if ((ULONGLONG)File->FileInfo.EndOfFile.QuadPart > Capacity) {
        return FALSE;
    }
    File->BaseAddress = Output;
    File->NumberOfBytesWritten.QuadPart = 0;
    if (FAILED(Callback(Context, Item))) {
        return FALSE;
    }
    Size = (SIZE_T)File->NumberOfBytesWritten.QuadPart;
    if (!Size || Size >= Capacity || File->BaseAddress != Output ||
        Size >= (SIZE_T)File->FileInfo.EndOfFile.QuadPart) {
        return FALSE;
    }
    Output[Size] = '\0';
    if (!WriteFiles) {
        return TRUE;
    }

    Length = snprintf(Name, sizeof(Name), "%s%s",
                      File->Path->TableNameA.Buffer, Suffix);
    if (Length < 0 || (SIZE_T)Length >= sizeof(Name)) {
        return FALSE;
    }
#ifdef _MSC_VER
    if (fopen_s(&Stream, Name, "wb") != 0) {
#else
    Stream = fopen(Name, "wb");
    if (!Stream) {
#endif
        return FALSE;
    }
    Written = fwrite(Output, 1, Size, Stream);
    return (fclose(Stream) == 0 && Written == Size);
}

static
BOOLEAN
CheckAsymmetric(
    _Inout_ PPERFECT_HASH_CONTEXT Context,
    _In_ PFILE_WORK_ITEM Item
    )
{
    static CHAR Name[] = "SvBanks";
    static ULONG Originals[] = { 0, 0x80000000u, 0xffffffffu };
    static ULONG Assigned[8192];
    static GRAPH Graph;
    static PERFECT_HASH_PATH Path;
    static CHAR Output[1024 * 1024];
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_KEYS Keys;
    PTABLE_INFO_ON_DISK Info;
    LONGLONG Reservation;
    LONGLONG BankReservation;
    BOOLEAN Success;

    //
    // The logical total is already a power of two, but the two ROMs
    // round independently to 4096 and 8192 words.  The extra 4096
    // initializers require three more allocation units at 48 bytes each.
    //

    Info = &Context->GraphInfoOnDisk->TableInfoOnDisk;
    Info->NumberOfTableElements.QuadPart = ARRAYSIZE(Assigned);
    Reservation = SystemVerilogFileSize(Context);
    Info->Flags.UsingBipartite = TRUE;
    Info->Flags.UsingFastRange = TRUE;
    Info->Flags.UsingAsymmetricBipartite = TRUE;
    Info->Bank1Elements = 3072;
    Info->Bank2Elements = 0x80000010u;
    Info->NumberOfTableElements.QuadPart = Info->Bank1Elements +
                                           Info->Bank2Elements;
    if (SystemVerilogFileSize(Context) < (48LL << 32)) {
        return FALSE;
    }

    Info->NumberOfTableElements.QuadPart = ARRAYSIZE(Assigned);
    Info->Bank2Elements = 5120;
    Info->IndexMask = 0xffffffffu;
    BankReservation = SystemVerilogFileSize(Context);
    if (BankReservation < Reservation + (4096 * 48) ||
        BankReservation > (LONGLONG)sizeof(Output)) {
        return FALSE;
    }

    //
    // With unit multipliers, these keys select the first, middle and
    // last words of each bank.  The sums wrap to 0, 1, 2 respectively.
    //

    Context->Table->AlgorithmId = PerfectHashChm01AlgorithmId;
    Context->Table->HashFunctionId = PerfectHashHashMultiplyShiftRXFunctionId;
    Keys = Context->Table->Keys;
    Keys->NumberOfKeys.QuadPart = ARRAYSIZE(Originals);
    Keys->KeySizeInBytes = Keys->OriginalKeySizeInBytes = 4;
    Keys->KeySizeType = Keys->OriginalKeySizeType = LongType;
    Keys->KeyArrayBaseAddress = Originals;
    Keys->OriginalKeyArrayBaseAddress = Originals;
    Context->SolvedContext = &Graph;
    Graph.Seeds[0] = Graph.Seeds[1] = 1;
    Graph.NumberOfSeeds = 3;
    Graph.Assigned = Assigned;
    Assigned[0] = 0x70000000u;
    Assigned[1536] = 1;
    Assigned[3071] = 0x80000000u;
    Assigned[3072] = 0x90000000u;
    Assigned[8191] = 0x80000002u;
    Path.TableNameA.Buffer = Name;
    Path.TableNameA.Length = sizeof(Name) - 1;
    Path.TableNameA.MaximumLength = sizeof(Name);
    File = *Item->FilePointer;
    File->Path = &Path;
    File->BaseAddress = Output;

    //
    // The stale mapping must be rejected even if extension failure
    // leaves it mapped.  A bad bank sum must also fail before writing.
    //

    UnmapOnFailure = FALSE;
    File->FileInfo.EndOfFile.QuadPart = Reservation;
    if (PrepareSystemVerilogFileChm01(Context, Item) != E_OUTOFMEMORY ||
        SaveSystemVerilogFileChm01(Context, Item) !=
            PH_E_ERROR_DURING_PREPARE_SYSTEM_VERILOG_FILE) {
        return FALSE;
    }
    File->FileInfo.EndOfFile.QuadPart = BankReservation;
    Info->Bank2Elements -= 16;
    if (SaveSystemVerilogFileChm01(Context, Item) !=
            PH_E_INVARIANT_CHECK_FAILED ||
        File->NumberOfBytesWritten.QuadPart != 0 || Output[0] != '\0') {
        return FALSE;
    }

    Info->Bank2Elements += 16;
    Success = (EmitFile(Context, Item, SaveSystemVerilogFileChm01, ".sv",
                        FALSE, Output, sizeof(Output)) &&
               strstr(Output, " BANK1_ELEMENTS = 3072;") &&
               strstr(Output, " BANK2_ELEMENTS = 5120;") &&
               strstr(Output, " BANK2_DEPTH = 33'd1 << BANK2_ADDR_BITS;") &&
               strstr(Output, " LUTRAM_MAX_ELEMENTS = 1024,") &&
               strstr(Output, "bank1_data[3071] = 32'h80000000;") &&
               strstr(Output, "bank1_data[4095] = '0;") &&
               strstr(Output, "bank2_data[0] = 32'h90000000;") &&
               strstr(Output, "bank2_data[5119] = 32'h80000002;") &&
               strstr(Output, "bank2_data[8191] = '0;"));
    memset(Info, 0, sizeof(*Info));
    return Success;
}

static
BOOLEAN
CheckDirect64(
    _Inout_ PPERFECT_HASH_CONTEXT Context,
    _In_ PFILE_WORK_ITEM Item,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID Hash,
    _In_opt_ PCHAR Name
    )
{
    //
    // The three keys agree in their low 32 bits. Multiplying by 3 and 5
    // and taking bits 63:61 gives RX edges (1,2), (3,5), (7,1). R takes
    // bits 62:60 for vertex two, giving (1,5), (3,2), (7,2). Each pair
    // sums to the key's ordinal modulo four under its own assignment.
    //

    static ULONGLONG Originals[] = {
        0x1000000000000001ULL, 0x2000000000000001ULL, 0xA000000000000001ULL
    };
    static ULONG AssignedR[] = { 1, 0, 1, 0, 0, 0, 0, 1 };
    static ULONG AssignedRX[] = { 1, 1, 3, 0, 0, 1, 0, 1 };
    static GRAPH Graph;
    static PERFECT_HASH_PATH Path;
    static PERFECT_HASH_FILE KeyFile;
    static CHAR Output[512 * 1024];
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_KEYS Keys;
    PTABLE_INFO_ON_DISK Info;
    BOOLEAN ShiftR;
    BOOLEAN WriteFiles;
    SIZE_T Length;

    WriteFiles = (Name != NULL);
    if (!Name) {
        Name = "SvDirect64";
    }
    Length = strlen(Name);
    if (!Length || Length > 200 || (Name[0] >= '0' && Name[0] <= '9') ||
        strspn(Name, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                     "abcdefghijklmnopqrstuvwxyz0123456789_") != Length) {
        return FALSE;
    }
    Path.TableNameA.Buffer = Name;
    Path.TableNameA.Length = (USHORT)Length;
    Path.TableNameA.MaximumLength = (USHORT)(Length + 1);
    File = *Item->FilePointer;
    File->Path = &Path;
    File->FileInfo.EndOfFile.QuadPart = sizeof(Output);

    Table = Context->Table;
    Table->AlgorithmId = PerfectHashChm01AlgorithmId;
    Table->MaskFunctionId = PerfectHashAndMaskFunctionId;
    Table->HashFunctionId = Hash;
    Info = &Context->GraphInfoOnDisk->TableInfoOnDisk;
    Table->TableInfoOnDisk = Info;
    Info->NumberOfTableElements.QuadPart = ARRAYSIZE(AssignedR);
    Info->HashMask = 7;
    Info->IndexMask = 3;
    Keys = Table->Keys;
    Keys->NumberOfKeys.QuadPart = ARRAYSIZE(Originals);
    Keys->KeySizeInBytes = Keys->OriginalKeySizeInBytes = 8;
    Keys->KeySizeType = Keys->OriginalKeySizeType = LongLongType;
    Keys->File = &KeyFile;
    Keys->OriginalKeyArrayBaseAddress = Originals;
    KeyFile.BaseAddress = Keys->KeyArrayBaseAddress = Originals;
    ShiftR = (Hash == PerfectHashHashMultiplyShiftRFunctionId);
    Context->SolvedContext = &Graph;
    Graph.Assigned = ShiftR ? AssignedR : AssignedRX;
    Graph.NumberOfSeeds = 3;
    Graph.Seeds[0] = 3;
    Graph.Seeds[1] = 5;
    Graph.Seeds[2] = (60UL << 8) | 61UL;

    if (!EmitFile(Context, Item, SaveSystemVerilogFileChm01, ".sv",
                  WriteFiles, Output, sizeof(Output)) ||
        !strstr(Output, " KEY_BITS = 64;") ||
        !strstr(Output, "tag_rom[2] = 64'hA000000000000001;") ||
        (strstr(Output, "SEED3_BYTE2 & (KEY_BITS-1)") != NULL) != ShiftR) {
        return FALSE;
    }

    return (EmitFile(Context, Item, SaveCppHeaderOnlyFileChm01,
                     "_CppHeaderOnly.hpp", WriteFiles, Output,
                     sizeof(Output)) &&
            EmitFile(Context, Item, SaveSystemVerilogTestFileChm01,
                     "_SvTest.cpp", WriteFiles, Output, sizeof(Output)));
}

int
main(
    _In_ int Argc,
    _In_reads_(Argc) char **Argv
    )
{
    static RTL Rtl;
    static GRAPH_INFO_ON_DISK Disk;
    static PERFECT_HASH_CONTEXT Context;
    static PERFECT_HASH_TABLE Table;
    static PERFECT_HASH_KEYS Keys;
    static PERFECT_HASH_FILE File;
    static FILE_WORK_ITEM Item;
    static BYTE Buffer[65536];
    PPERFECT_HASH_FILE Target;
    ULONG Trial;
    LONGLONG Reservation;
    SIZE_T Index;
    HRESULT Result;

    if (FAILED(RtlInitializeBitManipulationFunctionPointers(&Rtl))) {
        return 1;
    }
    Context.Rtl = &Rtl;
    Context.SystemAllocationGranularity = 65536;
    Context.GraphInfoOnDisk = &Disk;
    Context.Table = &Table;
    Table.Keys = &Keys;
    Keys.NumberOfKeys.QuadPart = 3;
    Disk.TableInfoOnDisk.NumberOfTableElements.QuadPart = 32;
    Target = &File;
    Item.FilePointer = &Target;

    if (Argc != 1) {
        PERFECT_HASH_HASH_FUNCTION_ID Hash;

        if (Argc != 3) {
            return 6;
        }
        if (!strcmp(Argv[1], "MultiplyShiftR")) {
            Hash = PerfectHashHashMultiplyShiftRFunctionId;
        } else if (!strcmp(Argv[1], "MultiplyShiftRX")) {
            Hash = PerfectHashHashMultiplyShiftRXFunctionId;
        } else {
            return 6;
        }
        return !CheckDirect64(&Context, &Item, Hash, Argv[2]);
    }

    Table.MaskFunctionId = PerfectHashAndMaskFunctionId;
    Table.HashFunctionId = PerfectHashHashMultiplyShiftRFunctionId;
    if (SystemVerilogFileSize(&Context) <= (LONGLONG)sizeof(Buffer)) {
        return 7;
    }

    //
    // A final size just over a power of two needs the entire next
    // ROM depth, including all of the padding.
    //

    Disk.TableInfoOnDisk.NumberOfTableElements.QuadPart = 65536;
    Reservation = SystemVerilogFileSize(&Context);
    Disk.TableInfoOnDisk.NumberOfTableElements.QuadPart++;
    if (SystemVerilogFileSize(&Context) <= Reservation) {
        return 9;
    }
    Reservation = SystemVerilogFileSize(&Context);
    Disk.TableInfoOnDisk.NumberOfTableElements.QuadPart = 131072;
    if (SystemVerilogFileSize(&Context) != Reservation) {
        return 10;
    }
    Disk.TableInfoOnDisk.NumberOfTableElements.QuadPart = 32;

    Table.MaskFunctionId = PerfectHashNullMaskFunctionId;
    if (SystemVerilogFileSize(&Context) != (LONGLONG)sizeof(Buffer)) {
        return 8;
    }
    Table.MaskFunctionId = PerfectHashAndMaskFunctionId;
    InitializeSRWLock(&File.Lock);
    File.Vtbl = &File.Interface;
    File.Vtbl->Extend = FailExtend;
    File.FileInfo.EndOfFile.QuadPart = sizeof(Buffer);
    memset(Buffer, 0xa5, sizeof(Buffer));

    for (Trial = 0; Trial < 2; Trial++) {
        File.BaseAddress = Buffer;
        UnmapOnFailure = (Trial != 0);
        Result = PrepareSystemVerilogFileChm01(&Context, &Item);
        if (Result != E_OUTOFMEMORY ||
            File.BaseAddress != (UnmapOnFailure ? NULL : Buffer)) {
            return 2;
        }
        Result = SaveSystemVerilogFileChm01(&Context, &Item);
        if (Result != PH_E_ERROR_DURING_PREPARE_SYSTEM_VERILOG_FILE ||
            File.NumberOfBytesWritten.QuadPart != 0) {
            return 3;
        }
    }

    Result = SaveSystemVerilogTestFileChm01(&Context, &Item);
    if (Result != PH_E_ERROR_DURING_PREPARE_SYSTEM_VERILOG_TEST_FILE ||
        File.NumberOfBytesWritten.QuadPart != 0) {
        return 4;
    }
    for (Index = 0; Index < sizeof(Buffer); Index++) {
        if (Buffer[Index] != 0xa5) {
            return 5;
        }
    }

    if (!CheckAsymmetric(&Context, &Item)) {
        return 11;
    }

    return !(CheckDirect64(&Context, &Item,
                           PerfectHashHashMultiplyShiftRFunctionId, NULL) &&
             CheckDirect64(&Context, &Item,
                           PerfectHashHashMultiplyShiftRXFunctionId, NULL));
}

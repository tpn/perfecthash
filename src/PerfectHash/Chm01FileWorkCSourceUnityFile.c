/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Chm01FileWorkCSourceUnityFile.c

Abstract:

    Emit a single C11 translation unit for Compiler Explorer. Specialize
    the hash and reduction at generation time, leaving only the selected
    operations and their constants in the user's source.

--*/

#include "stdafx.h"

static
PCHAR
OutputUnityDownsize(
    _Inout_ PCHAR Output,
    _In_ ULONGLONG Bitmap
    )
/*++

Routine Description:

    Emit the bitmap and the BMI2 and portable key extraction paths.

Arguments:

    Output - Receives the generated C source at the current file position.

    Bitmap - Selects the original key bits used by the solver.

Return Value:

    The next output position.

--*/
{
    OUTPUT_RAW("#define DOWNSIZE_BITMAP ");
    OUTPUT_HEX64(Bitmap);
    OUTPUT_RAW("ULL\n\n"
               "static\n"
               "uint32_t\n"
               "DownsizeKey(\n"
               "    uint64_t Key\n"
               "    )\n"
               "{\n"
               "#if defined(__BMI2__) && defined(__x86_64__)\n"
               "    return (uint32_t)__builtin_ia32_pext_di(Key,\n"
               "                                            DOWNSIZE_BITMAP);\n"
               "#else\n"
               "    uint64_t Mask = DOWNSIZE_BITMAP;\n"
               "    uint32_t Result = 0;\n"
               "    uint32_t Bit = 1;\n\n"
               "    //\n"
               "    // Fixed iteration count for this table, independent of Key.\n"
               "    //\n\n"
               "    while (Mask) {\n"
               "        uint64_t Lowest = Mask & (~Mask + 1u);\n\n"
               "        Result |= (uint32_t)((Key & Lowest) != 0) * Bit;\n"
               "        Mask &= Mask - 1u;\n"
               "        Bit <<= 1;\n"
               "    }\n"
               "    return Result;\n"
               "#endif\n"
               "}\n\n");
    return Output;
}

static
PCHAR
OutputUnityIndex(
    _Inout_ PCHAR Output,
    _In_ PCSTRING Name,
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PGRAPH Graph
    )
/*++

Routine Description:

    Emit the seeds and the scalar and batch index routines.

Arguments:

    Output - Receives the generated C source at the current file position.

    Name - Supplies the table name used for exported symbols.

    Table - Supplies the key width, layout and hash function.

    Graph - Supplies the winning seeds.

Return Value:

    The next output position.

--*/
{
    ULONG Index;
    ULONG Shift1;
    ULONG Shift2;
    ULONG_BYTES Seed3;
    BOOLEAN Fast;
    BOOLEAN Native;
    BOOLEAN Rotate;
    PERFECT_HASH_HASH_FUNCTION_ID Hash;

    Hash = Table->HashFunctionId;
    Fast = (Table->State.UsingFastRange != FALSE);
    Native = (Table->Keys->KeySizeInBytes == sizeof(ULONGLONG));
    Rotate = (Hash == PerfectHashHashMulshrolate2RXFunctionId ||
              Hash == PerfectHashHashMulshrolate4RXFunctionId ||
              (Fast && Hash == PerfectHashHashMultiplyShiftRFunctionId));

    Seed3.AsULong = Graph->Seeds[2];
    Shift1 = Seed3.Byte1 & 31u;
    Shift2 = Hash == PerfectHashHashMultiplyShiftRFunctionId ?
             Seed3.Byte2 & 31u : Shift1;

    for (Index = 0; Index < Graph->NumberOfSeeds; Index++) {
        if (Index == 2) {
            continue;
        }
        OUTPUT_RAW("#define SEED");
        OUTPUT_INT(Index + 1);
        OUTPUT_RAW(" ");
        if (Native) {
            OUTPUT_HEX64(PhChm01NativeMultiplier(Graph->Seeds[Index]));
            OUTPUT_RAW("ULL\n");
        } else {
            OUTPUT_HEX(Graph->Seeds[Index]);
            OUTPUT_RAW("u\n");
        }
    }

    OUTPUT_RAW("#define BANK1_ELEMENTS ");
    OUTPUT_INT(Table->Bank1Elements);
    OUTPUT_RAW("u\n#define BANK2_ELEMENTS ");
    OUTPUT_INT(Fast ? Table->Bank2Elements : Table->Bank1Elements);
    OUTPUT_RAW("u\n#define INDEX_MASK ");
    OUTPUT_HEX(Table->IndexMask);
    OUTPUT_RAW("u\n\n");

    if (KeysWereDownsized(Table->Keys)) {
        Output = OutputUnityDownsize(Output, Table->Keys->DownsizeBitmap);
    }

    if (Rotate) {
        OUTPUT_RAW("static\n"
                   "uint32_t\n"
                   "RotateRight(\n"
                   "    uint32_t Value,\n"
                   "    uint32_t Shift\n"
                   "    )\n"
                   "{\n"
                   "    return (Value >> Shift) |\n"
                   "           (Value << ((32u - Shift) & 31u));\n"
                   "}\n\n");
    }

    OUTPUT_RAW("uint32_t\n");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_Index(\n"
               "    CPHKEY Key\n"
               "    )\n"
               "{\n"
               "    uint32_t Vertex1;\n"
               "    uint32_t Vertex2;\n"
               "    uint32_t ValueHigh;\n"
               "    uint32_t ValueLow;\n");
    if (Native) {
        OUTPUT_RAW("    uint32_t Hash1 = (uint32_t)((Key * SEED1) >> 32);\n"
                   "    uint32_t Hash2 = (uint32_t)((Key * SEED2) >> 32);\n\n");
    } else {
        if (KeysWereDownsized(Table->Keys)) {
            OUTPUT_RAW("    uint32_t Word = DownsizeKey(Key);\n");
        } else {
            OUTPUT_RAW("    uint32_t Word = Key;\n");
        }
        if (Hash == PerfectHashHashXorShiftMultiplyRXFunctionId) {
            OUTPUT_RAW("    uint32_t Hash1 = Word;\n"
                       "    uint32_t Hash2 = Word;\n\n");
        } else {
            OUTPUT_RAW("    uint32_t Hash1 = Word * SEED1;\n"
                       "    uint32_t Hash2 = Word * SEED2;\n\n");
        }
    }
    if (Rotate) {
        OUTPUT_RAW("    Hash1 = RotateRight(Hash1, ");
        OUTPUT_INT(Hash == PerfectHashHashMultiplyShiftRFunctionId ?
                   Shift1 : Seed3.Byte2 & 31u);
        OUTPUT_RAW(");\n    Hash2 = RotateRight(Hash2, ");
        OUTPUT_INT(Hash == PerfectHashHashMultiplyShiftRFunctionId ?
                   Shift2 : Seed3.Byte3 & 31u);
        OUTPUT_RAW(");\n");
    } else if (Hash == PerfectHashHashXorShiftMultiplyRXFunctionId ||
               Hash == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId) {
        OUTPUT_RAW("    Hash1 ^= Hash1 >> ");
        OUTPUT_INT(Seed3.Byte2 & 31u);
        OUTPUT_RAW(";\n    Hash2 ^= Hash2 >> ");
        OUTPUT_INT(Seed3.Byte3 & 31u);
        OUTPUT_RAW(";\n");
    }

    if (Hash == PerfectHashHashXorShiftMultiplyRXFunctionId) {
        OUTPUT_RAW("    Hash1 *= SEED1;\n"
                   "    Hash2 *= SEED2;\n");
    } else if (Hash == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId ||
               Hash == PerfectHashHashMulshrolate4RXFunctionId) {
        OUTPUT_RAW("    Hash1 *= SEED4;\n"
                   "    Hash2 *= SEED5;\n");
    }

    if (Fast) {
        OUTPUT_RAW("    Vertex1 = (uint32_t)(((uint64_t)Hash1 * BANK1_ELEMENTS)"
                   " >> 32);\n"
                   "    Vertex2 = (uint32_t)(((uint64_t)Hash2 * BANK2_ELEMENTS)"
                   " >> 32);\n");
    } else {
        OUTPUT_RAW("    Vertex1 = (Hash1 >> ");
        OUTPUT_INT(Shift1);
        OUTPUT_RAW(") & (BANK1_ELEMENTS - 1u);\n    Vertex2 = (Hash2 >> ");
        OUTPUT_INT(Shift2);
        OUTPUT_RAW(") & (BANK2_ELEMENTS - 1u);\n");
    }
    if (Table->State.UsingBipartite) {
        OUTPUT_RAW("    Vertex2 += BANK1_ELEMENTS;\n");
    }
    OUTPUT_RAW("    ValueHigh = TableData[Vertex2];\n"
               "    ValueLow = TableData[Vertex1];\n"
               "    return (ValueHigh + ValueLow) & INDEX_MASK;\n"
               "}\n\n"
               "void\n");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_IndexBatch(\n"
               "    const CPHKEY *Keys,\n"
               "    size_t Count,\n"
               "    uint32_t *Indices\n"
               "    )\n"
               "{\n"
               "    size_t Index;\n\n"
               "    for (Index = 0; Index < Count; Index++) {\n"
               "        Indices[Index] = ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_Index(Keys[Index]);\n"
               "    }\n"
               "}\n\n");
    return Output;
}

static
PCHAR
OutputUnityLookup(
    _Inout_ PCHAR Output,
    _In_ PCSTRING Name,
    _In_ PPERFECT_HASH_KEYS Keys
    )
/*++

Routine Description:

    Emit the optional original key array, exact lookup and self-test.

Arguments:

    Output - Receives the generated C source at the current file position.

    Name - Supplies the table name used for exported symbols.

    Keys - Supplies the original keys and their width.

Return Value:

    The next output position.

--*/
{
    ULONG Index;
    PVOID Source;

    Source = Keys->OriginalKeyArrayBaseAddress;
    OUTPUT_RAW("#ifndef CPH_OMIT_KEYS\n"
               "#define NUMBER_OF_KEYS ");
    OUTPUT_INT(Keys->NumberOfKeys.LowPart);
    OUTPUT_RAW("u\n\nstatic const CPHKEY OriginalKeys[NUMBER_OF_KEYS] = {\n");
    for (Index = 0; Index < Keys->NumberOfKeys.LowPart; Index++) {
        if (Index % 3 == 0) {
            OUTPUT_RAW("    ");
        }
        if (Keys->OriginalKeySizeInBytes == sizeof(ULONGLONG)) {
            OUTPUT_HEX64(((PULONGLONG)Source)[Index]);
            OUTPUT_RAW("ULL,");
        } else {
            OUTPUT_HEX(((PULONG)Source)[Index]);
            OUTPUT_RAW("u,");
        }
        if (Index % 3 == 2 || Index + 1 == Keys->NumberOfKeys.LowPart) {
            OUTPUT_RAW("\n");
        }
    }
    OUTPUT_RAW("};\n\nuint32_t\n");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_Lookup(\n"
               "    CPHKEY Key\n"
               "    )\n"
               "{\n"
               "    uint32_t Index = ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_Index(Key);\n\n"
               "    if (Index < NUMBER_OF_KEYS && OriginalKeys[Index] == Key) {\n"
               "        return Index;\n"
               "    }\n"
               "    return 0xFFFFFFFFu;\n"
               "}\n\n"
               "#ifdef CPH_STANDALONE_SELFTEST\n"
               "#include <stdio.h>\n\n"
               "int\n"
               "main(\n"
               "    void\n"
               "    )\n"
               "{\n"
               "    size_t Index;\n"
               "    uint32_t Candidate;\n"
               "    CPHKEY Probe;\n"
               "    unsigned Misses = 0;\n\n"
               "    for (Index = 0; Index < NUMBER_OF_KEYS; Index++) {\n"
               "        if (");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_Lookup(OriginalKeys[Index]) != Index) {\n"
               "            return 1;\n"
               "        }\n"
               "    }\n\n"
               "    //\n"
               "    // Binary input may retain its original order. Check each\n"
               "    // hit against the key at the returned index. A narrow\n"
               "    // domain can be completely populated.\n"
               "    //\n\n"
               "    for (Candidate = 0; Misses < 4; Candidate++) {\n"
               "        Probe = (CPHKEY)Candidate;\n"
               "        if (Probe != Candidate) {\n"
               "            break;\n"
               "        }\n"
               "        Index = ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_Lookup(Probe);\n"
               "        if (Index == 0xFFFFFFFFu) {\n"
               "            Misses++;\n"
               "        } else if (Index >= NUMBER_OF_KEYS ||\n"
               "                   OriginalKeys[Index] != Probe) {\n"
               "            return 2;\n"
               "        }\n"
               "    }\n"
               "    puts(\"All keys verified.\");\n"
               "    return 0;\n"
               "}\n"
               "#endif\n"
               "#endif\n");
    return Output;
}

_Use_decl_annotations_
HRESULT
SaveCSourceUnityFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    )
{
    ULONG Value;
    ULONGLONG Index;
    ULONGLONG Count;
    PCHAR Base;
    PCHAR Output;
    PCSTRING Name;
    PGRAPH Graph;
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_TABLE Table;
    PTABLE_INFO_ON_DISK Info;

    Table = Context->Table;
    Graph = (PGRAPH)Context->SolvedContext;
    File = *Item->FilePointer;
    Name = &GetActivePath(File)->TableNameA;
    Base = Output = (PCHAR)File->BaseAddress;
    Info = &Context->GraphInfoOnDisk->TableInfoOnDisk;
    Count = Info->NumberOfTableElements.QuadPart;

    OUTPUT_RAW("/*++\n\n"
               "    Standalone perfect hash table. Compile as C11.\n"
               "    Define CPH_STANDALONE_SELFTEST to run the checks or\n"
               "    CPH_OMIT_KEYS to keep just the index routines.\n\n"
               "--*/\n\n"
               "#include <stdint.h>\n"
               "#include <stddef.h>\n\n"
               "typedef uint");
    OUTPUT_INT(Table->Keys->OriginalKeySizeInBytes * 8);
    OUTPUT_RAW("_t CPHKEY;\n\nstatic const uint");

    //
    // Use the same storage width as the compiled C table. The solver
    // can require wider entries than the final masked indices.
    //

    OUTPUT_INT(8ULL << Table->TableDataArrayType);
    OUTPUT_RAW("_t TableData[] = {\n");
    for (Index = 0; Index < Count; Index++) {
        if (Index % 5 == 0) {
            OUTPUT_RAW("    ");
        }
        Value = IsUsingAssigned16(Graph) ? Graph->Assigned16[Index] :
                                            Graph->Assigned[Index];
        if (Table->State.UsingAssigned16) {
            Value = (USHORT)Value;
        }
        OUTPUT_HEX(Value);
        OUTPUT_RAW("u,");
        if (Index % 5 == 4 || Index + 1 == Count) {
            OUTPUT_RAW("\n");
        }
    }
    OUTPUT_RAW("};\n\n");
    Output = OutputUnityIndex(Output, Name, Table, Graph);
    Output = OutputUnityLookup(Output, Name, Table->Keys);
    File->NumberOfBytesWritten.QuadPart = RtlPointerToOffset(Base, Output);
    return S_OK;
}

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Chm01FileWorkSystemVerilogFile.c

Abstract:

    Emit a pipelined CHM v1 lookup with synchronous, initialized ROMs.
    Each input consumes one clock.  Optional membership testing compares
    the original key with the key stored at the computed index.

--*/

#include "stdafx.h"

static
ULONGLONG
SystemVerilogRomDepth(
    _In_ PRTL Rtl,
    _In_ ULONGLONG Elements
    )
{
    return Rtl->RoundUpPowerOfTwo64(max(Elements, 2ULL));
}

_Use_decl_annotations_
LONGLONG
SystemVerilogFileSize(
    PPERFECT_HASH_CONTEXT Context
    )
{
    PTABLE_INFO_ON_DISK Info;
    ULONGLONG TableSlots;
    ULONGLONG KeySlots;
    ULONGLONG RequiredSize;
    PPERFECT_HASH_TABLE Table;

    //
    // Unsupported tables emit only metadata and a fixed-size stub.
    //

    Table = Context->Table;
    if (Table->MaskFunctionId != PerfectHashAndMaskFunctionId ||
        !IsGoodPerfectHashHashFunctionId(Table->HashFunctionId)) {
        return 64 * 1024;
    }

    //
    // Each FastRange bank has its own address width.  Rounding the sum
    // can miss padding, e.g. 3072 + 5120 needs 4096 + 8192 ROM words.
    // Power-of-two tables already have exact depths.
    //

    Info = &Context->GraphInfoOnDisk->TableInfoOnDisk;

    if (Info->Flags.UsingFastRange) {
        TableSlots = SystemVerilogRomDepth(Context->Rtl, Info->Bank1Elements) +
                     SystemVerilogRomDepth(Context->Rtl, Info->Bank2Elements);
    } else {
        TableSlots = SystemVerilogRomDepth(
            Context->Rtl,
            Info->NumberOfTableElements.QuadPart
        );
    }
    KeySlots = SystemVerilogRomDepth(
        Context->Rtl,
        Context->Table->Keys->NumberOfKeys.QuadPart
    );
    RequiredSize = (Context->SystemAllocationGranularity +
                    (256 * 1024) + (TableSlots * 48) + (KeySlots * 56));
    return (LONGLONG)ALIGN_UP(RequiredSize,
                              Context->SystemAllocationGranularity);
}

_Use_decl_annotations_
HRESULT
PrepareSystemVerilogFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    )
{
    HRESULT Result;
    PPERFECT_HASH_FILE File;
    LARGE_INTEGER EndOfFile;

    File = *Item->FilePointer;
    if (!File) {
        return E_UNEXPECTED;
    }

    EndOfFile.QuadPart = SystemVerilogFileSize(Context);
    if (EndOfFile.QuadPart <= File->FileInfo.EndOfFile.QuadPart) {
        return S_OK;
    }

    AcquirePerfectHashFileLockExclusive(File);
    Result = File->Vtbl->Extend(File, &EndOfFile);
    ReleasePerfectHashFileLockExclusive(File);
    if (FAILED(Result)) {
        PH_ERROR(PerfectHashFileExtend, Result);
    }

    return Result;
}

//
// Emit exactly one assignment per ROM word.  The solved graph can have
// 32-bit storage even when the table uses 16-bit modular arithmetic.
//

static
PCHAR
OutputSystemVerilogTableRom(
    _In_ PCHAR Output,
    _In_ PGRAPH Graph,
    _In_ PCSZ Name,
    _In_ PCSZ DepthName,
    _In_ ULONGLONG Offset,
    _In_ ULONGLONG Elements,
    _In_ ULONGLONG Depth,
    _In_ ULONG DataBits,
    _In_ ULONG IndexMask,
    _In_ BOOLEAN AllowDistributed
    )
{
    ULONG Value;
    ULONGLONG Index;

    if (AllowDistributed) {
        //
        // Yosys 0.33 prunes read-only memories from its XC7 distributed
        // RAM mappings.  Request LUT logic for a constant ROM instead.
        //

        OUTPUT_RAW("`ifdef YOSYS\n"
                   "    (* ram_style = USE_LUTRAM ? \"logic\" : \"block\" *)\n"
                   "`else\n"
                   "    (* ram_style = USE_LUTRAM ? "
                   "\"distributed\" : \"block\" *)\n"
                   "`endif\n");
    } else {
        OUTPUT_RAW("    (* ram_style = \"block\" *)\n");
    }
    OUTPUT_RAW("    logic [DATA_BITS-1:0] ");
    OUTPUT_CSTR(Name);
    OUTPUT_RAW(" [0:");
    OUTPUT_CSTR(DepthName);
    OUTPUT_RAW("-1];\n"
               "    initial begin\n");

    for (Index = 0; Index < Depth; Index++) {
        OUTPUT_RAW("        ");
        OUTPUT_CSTR(Name);
        OUTPUT_RAW("[");
        OUTPUT_INT(Index);
        OUTPUT_RAW("] = ");
        if (Index < Elements) {
            if (IsUsingAssigned16(Graph)) {
                Value = Graph->Assigned16[Offset + Index];
            } else {
                Value = Graph->Assigned[Offset + Index];
            }
            OUTPUT_INT(DataBits);
            OUTPUT_RAW("'h");
            OUTPUT_HEX_RAW(Value & IndexMask);
        } else {
            OUTPUT_RAW("'0");
        }
        OUTPUT_RAW(";\n");
    }

    OUTPUT_RAW("    end\n\n");
    return Output;
}

static
PCHAR
OutputSystemVerilogTagRom(
    _In_ PCHAR Output,
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ ULONGLONG Depth
    )
{
    ULONGLONG Index;
    ULONGLONG Count;
    PVOID Originals;

    Count = Keys->NumberOfKeys.QuadPart;
    Originals = KeysWereDownsized(Keys) ? Keys->File->BaseAddress :
                                         Keys->KeyArrayBaseAddress;
    OUTPUT_RAW("        (* ram_style = \"block\" *)\n"
               "        logic [ORIGINAL_KEY_BITS-1:0] tag_rom "
               "[0:TAG_DEPTH-1];\n"
               "        initial begin\n");

    for (Index = 0; Index < Depth; Index++) {
        OUTPUT_RAW("            tag_rom[");
        OUTPUT_INT(Index);
        OUTPUT_RAW("] = ");
        if (Index >= Count) {
            OUTPUT_RAW("'0");
        } else if (Keys->OriginalKeySizeType == LongType) {
            OUTPUT_RAW("32'h");
            OUTPUT_HEX_RAW(((PULONG)Originals)[Index]);
        } else {
            OUTPUT_RAW("64'h");
            OUTPUT_HEX64_RAW(((PULONGLONG)Originals)[Index]);
        }
        OUTPUT_RAW(";\n");
    }

    OUTPUT_RAW("        end\n\n");
    return Output;
}

static
PCHAR
OutputSystemVerilogProjection(
    _In_ PCHAR Output,
    _In_ ULONGLONG Bitmap,
    _In_ ULONG KeyBits
    )
{
    ULONG Source;
    ULONG Destination;

    OUTPUT_RAW("    logic [KEY_BITS-1:0] downsized;\n");
    if (!Bitmap) {
        OUTPUT_RAW("    assign downsized = key_in[KEY_BITS-1:0];\n\n");
        return Output;
    }

    Destination = 0;
    for (Source = 0; Source < 64; Source++) {
        if (Bitmap & (1ULL << Source)) {
            OUTPUT_RAW("    assign downsized[");
            OUTPUT_INT(Destination++);
            OUTPUT_RAW("] = key_in[");
            OUTPUT_INT(Source);
            OUTPUT_RAW("];\n");
        }
    }

    if (Destination < KeyBits) {
        OUTPUT_RAW("    assign downsized[KEY_BITS-1:");
        OUTPUT_INT(Destination);
        OUTPUT_RAW("] = '0;\n");
    }
    OUTPUT_RAW("\n");
    return Output;
}

//
// Keep the product width explicit.  Only the two MultiplyShift variants
// use the full projected key width, and only with power-of-two sizing.
// Each pair of nonblocking assignments below is one parallel DSP stage.
//

static
PCHAR
OutputSystemVerilogHash(
    _In_ PCHAR Output,
    _In_ PERFECT_HASH_HASH_FUNCTION_ID Hash,
    _In_ BOOLEAN FastRange,
    _In_ BOOLEAN TwoMultiplies
    )
{
    BOOLEAN ShiftR;
    BOOLEAN Wide;

    ShiftR = (Hash == PerfectHashHashMultiplyShiftRFunctionId);
    Wide = (!FastRange &&
            (ShiftR || Hash == PerfectHashHashMultiplyShiftRXFunctionId));

    if (Hash == PerfectHashHashMulshrolate2RXFunctionId ||
        Hash == PerfectHashHashMulshrolate4RXFunctionId ||
        (ShiftR && FastRange)) {
        OUTPUT_RAW(
            "    function automatic logic [31:0] rotr32(\n"
            "        input logic [31:0] value, input int unsigned shift);\n"
            "        rotr32 = (value >> (shift & 31)) |\n"
            "                 (value << ((-shift) & 31));\n"
            "    endfunction\n\n");
    }

    if (Wide) {
        OUTPUT_RAW("    logic [KEY_BITS-1:0] u1, u2;\n");
    } else {
        OUTPUT_RAW("    wire [31:0] d32 = downsized[31:0];\n"
                   "    logic [31:0] u1, u2;\n");
    }
    if (TwoMultiplies) {
        OUTPUT_RAW("    logic [31:0] p1, p2;\n");
    }
    OUTPUT_RAW("    logic [BANK1_ADDR_BITS-1:0] v1;\n"
               "    logic [BANK2_ADDR_BITS-1:0] v2;\n"
               "    always_ff @(posedge clk) begin\n");

    if (TwoMultiplies) {
        OUTPUT_RAW("        p1 <= d32 * SEED1;\n"
                   "        p2 <= d32 * SEED2;\n");
    }

    if (Wide) {
        OUTPUT_RAW("        u1 <= downsized * KEY_BITS'(SEED1);\n"
                   "        u2 <= downsized * KEY_BITS'(SEED2);\n");
    } else if (ShiftR) {
        OUTPUT_RAW("        u1 <= rotr32(d32 * SEED1, SEED3_BYTE1);\n"
                   "        u2 <= rotr32(d32 * SEED2, SEED3_BYTE2);\n");
    } else if (Hash == PerfectHashHashMultiplyShiftRXFunctionId) {
        OUTPUT_RAW("        u1 <= d32 * SEED1;\n"
                   "        u2 <= d32 * SEED2;\n");
    } else if (Hash == PerfectHashHashMulshrolate2RXFunctionId) {
        OUTPUT_RAW("        u1 <= rotr32(d32 * SEED1, SEED3_BYTE2);\n"
                   "        u2 <= rotr32(d32 * SEED2, SEED3_BYTE3);\n");
    } else if (Hash == PerfectHashHashMulshrolate4RXFunctionId) {
        OUTPUT_RAW("        u1 <= rotr32(p1, SEED3_BYTE2) * SEED4;\n"
                   "        u2 <= rotr32(p2, SEED3_BYTE3) * SEED5;\n");
    } else if (Hash == PerfectHashHashXorShiftMultiplyRXFunctionId) {
        OUTPUT_RAW("        u1 <= (d32 ^ (d32 >> (SEED3_BYTE2 & 31)))"
                   " * SEED1;\n"
                   "        u2 <= (d32 ^ (d32 >> (SEED3_BYTE3 & 31)))"
                   " * SEED2;\n");
    } else {
        OUTPUT_RAW("        u1 <= (p1 ^ (p1 >> (SEED3_BYTE2 & 31)))"
                   " * SEED4;\n"
                   "        u2 <= (p2 ^ (p2 >> (SEED3_BYTE3 & 31)))"
                   " * SEED5;\n");
    }

    if (FastRange) {
        OUTPUT_RAW("        v1 <= BANK1_ADDR_BITS'((64'(u1) *"
                   " 64'(HASH_MASK1)) >> 32);\n"
                   "        v2 <= BANK2_ADDR_BITS'((64'(u2) *"
                   " 64'(HASH_MASK2)) >> 32);\n"
                   "    end\n\n");
    } else {
        OUTPUT_RAW("    end\n"
                   "    assign v1 = BANK1_ADDR_BITS'(32'(u1 >>\n"
                   "        (SEED3_BYTE1 & (KEY_BITS-1))) & HASH_MASK1);\n"
                   "    assign v2 = BANK2_ADDR_BITS'(32'(u2 >>\n"
                   "        (");
        OUTPUT_CSTR(ShiftR ? "SEED3_BYTE2" : "SEED3_BYTE1");
        OUTPUT_RAW(" & (KEY_BITS-1))) & HASH_MASK2);\n\n");
    }

    return Output;
}

//
// Expose the same seed and table metadata in every module, including stubs.
// The two address spaces coincide in classic mode.
//

#define SV_PARAMETER(Name, Value)                           \
    do {                                                    \
        OUTPUT_RAW("    localparam int unsigned " #Name     \
                   " = ");                                  \
        OUTPUT_INT(Value);                                  \
        OUTPUT_RAW(";\n");                                  \
    } while (0)

#define SV_FLAG(Name, Value)                                \
    do {                                                    \
        OUTPUT_RAW("    localparam bit " #Name " = 1'b");   \
        OUTPUT_CHR((Value) ? '1' : '0');                    \
        OUTPUT_RAW(";\n");                                  \
    } while (0)

//
// An unequal bank can have 32 address bits.  Its padded depth then
// needs one more bit than the logical element count.
//

#define SV_ROM_SIZE(Name, Count)                                        \
    OUTPUT_RAW("    localparam int unsigned " #Name "_ADDR_BITS =\n"    \
               "        (" #Count " <= 1) ? 1 : $clog2(" #Count ");\n"  \
               "    localparam logic [32:0] " #Name "_DEPTH = "         \
               "33'd1 << " #Name "_ADDR_BITS;\n")

_Use_decl_annotations_
HRESULT
SaveSystemVerilogFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    )
{
    PRTL Rtl;
    PCHAR Base;
    PCHAR Output;
    PGRAPH Graph;
    PPERFECT_HASH_KEYS Keys;
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_TABLE Table;
    PTABLE_INFO_ON_DISK Info;
    PERFECT_HASH_HASH_FUNCTION_ID Hash;
    BOOLEAN Supported;
    BOOLEAN Bipartite;
    BOOLEAN Reloadable;
    BOOLEAN FastRange;
    BOOLEAN Assigned16;
    BOOLEAN TwoMultiplies;
    ULONG Index;
    ULONG DataBits;
    ULONG Latency;
    ULONGLONG Bitmap;
    ULONGLONG Elements;
    ULONGLONG Bank1Elements;
    ULONGLONG Bank2Elements;

    Rtl = Context->Rtl;
    Table = Context->Table;
    Info = &Context->GraphInfoOnDisk->TableInfoOnDisk;
    Keys = Table->Keys;
    Graph = (PGRAPH)Context->SolvedContext;
    File = *Item->FilePointer;

    //
    // A failed extension can leave an unmapped file, or the old, smaller
    // mapping.  Completion of the prepare event alone does not imply success.
    //

    if (!File || !File->BaseAddress ||
        File->FileInfo.EndOfFile.QuadPart < SystemVerilogFileSize(Context)) {
        return PH_E_ERROR_DURING_PREPARE_SYSTEM_VERILOG_FILE;
    }

    Base = Output = (PCHAR)File->BaseAddress;
    Hash = Table->HashFunctionId;
    Supported = (Table->MaskFunctionId == PerfectHashAndMaskFunctionId &&
                 IsGoodPerfectHashHashFunctionId(Table->HashFunctionId));
    Bipartite = (Info->Flags.UsingBipartite != FALSE);
    Reloadable = (Supported && Bipartite && Keys->KeySizeInBytes == 4);
    FastRange = (Info->Flags.UsingFastRange != FALSE);
    Assigned16 = (Info->Flags.UsingAssigned16 != FALSE);
    TwoMultiplies = (
        Hash == PerfectHashHashMulshrolate4RXFunctionId ||
        Hash == PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId
    );
    Bitmap = KeysWereDownsized(Keys) ? Keys->DownsizeBitmap : 0;
    Elements = Info->NumberOfTableElements.QuadPart;
    if (FastRange) {
        Bank1Elements = Info->Bank1Elements;
        Bank2Elements = Info->Bank2Elements;
        if (!Bipartite || !Bank1Elements || !Bank2Elements ||
            Bank1Elements + Bank2Elements != Elements) {
            return PH_E_INVARIANT_CHECK_FAILED;
        }
        DataBits = Assigned16 ? 16 : 32;
    } else {
        Bank1Elements = Bipartite ? Elements / 2 : Elements;
        Bank2Elements = Bipartite ? Elements - Bank1Elements : Elements;
        DataBits = Rtl->PopulationCount32(Info->IndexMask);
        DataBits = max(DataBits, 1UL);
    }

    OUTPUT_RAW(SYSTEM_VERILOG_BANNER "lookup. One request per clock.\n");

    //
    // Select the loader at elaboration.  Directory updates after that use
    // just the host image, with the same RTL for every supported table.
    //

    if (Reloadable) {
        OUTPUT_RAW("`ifdef PH_RELOADABLE\n"
                   "module ");
        OUTPUT_STRING(&GetActivePath(File)->TableNameA);
        OUTPUT_RAW("\n`define PH_RELOAD_TOP\n"
                   "`include \"reload_router.sv\"\n"
                   "`undef PH_RELOAD_TOP\n"
                   "`else\n");
    }
    OUTPUT_RAW("// LATENCY_CYCLES counts clocks after the sampling edge.\n"
               "module ");
    OUTPUT_STRING(&GetActivePath(File)->TableNameA);
    OUTPUT_RAW(" #(\n"
               "    parameter bit CHECK_KEY = 1'b1,\n"
               "    parameter int unsigned LUTRAM_MAX_ELEMENTS = 1024,\n"
               "    localparam int unsigned ORIGINAL_KEY_BITS = ");
    OUTPUT_INT(Keys->OriginalKeySizeInBytes * 8);
    OUTPUT_RAW("\n"
               ") (\n"
               "    input  logic clk,\n"
               "    input  logic rst,\n"
               "    input  logic valid_in,\n"
               "    input  logic [ORIGINAL_KEY_BITS-1:0] key_in,\n"
               "    output logic valid_out,\n"
               "    output logic hit_out,\n"
               "    output logic [31:0] index_out\n"
               ");\n");
    SV_PARAMETER(ALGORITHM_ID, Table->AlgorithmId);
    SV_PARAMETER(HASH_FUNCTION_ID, Hash);
    SV_PARAMETER(MASK_FUNCTION_ID, Table->MaskFunctionId);
    SV_PARAMETER(KEY_SIZE_BYTES, Keys->KeySizeInBytes);
    SV_PARAMETER(ORIGINAL_KEY_SIZE_BYTES, Keys->OriginalKeySizeInBytes);
    SV_PARAMETER(KEY_BITS, Keys->KeySizeInBytes * 8);
    SV_PARAMETER(NUMBER_OF_KEYS, Keys->NumberOfKeys.QuadPart);
    SV_PARAMETER(NUMBER_OF_TABLE_ELEMENTS, Elements);
    SV_FLAG(USING_BIPARTITE, Bipartite);
    SV_FLAG(USING_FASTRANGE, FastRange);
    SV_FLAG(USING_ASSIGNED16, Assigned16);
    SV_FLAG(SUPPORTED, Supported);
    SV_PARAMETER(DATA_BITS, DataBits);
    SV_PARAMETER(BANK1_ELEMENTS, Bank1Elements);
    SV_PARAMETER(BANK2_ELEMENTS, Bank2Elements);
    OUTPUT_RAW("    localparam bit USE_LUTRAM =\n"
               "        BANK1_ELEMENTS < BANK2_ELEMENTS &&\n"
               "        BANK1_ELEMENTS <= LUTRAM_MAX_ELEMENTS;\n");
    SV_ROM_SIZE(BANK1, BANK1_ELEMENTS);
    SV_ROM_SIZE(BANK2, BANK2_ELEMENTS);
    SV_ROM_SIZE(TABLE, NUMBER_OF_TABLE_ELEMENTS);
    SV_ROM_SIZE(TAG, NUMBER_OF_KEYS);
    SV_PARAMETER(HASH_MASK, Info->HashMask);
    OUTPUT_RAW("    localparam int unsigned HASH_MASK1 =\n"
               "        USING_FASTRANGE ? BANK1_ELEMENTS : BANK1_ELEMENTS-1;\n"
               "    localparam int unsigned HASH_MASK2 =\n"
               "        USING_FASTRANGE ? BANK2_ELEMENTS : BANK2_ELEMENTS-1;\n"
               "    localparam logic [31:0] INDEX_MASK = 32'h");
    OUTPUT_HEX_RAW(Info->IndexMask);
    OUTPUT_RAW(";\n    localparam logic [63:0] DOWNSIZE_BITMAP = 64'h");
    OUTPUT_HEX64_RAW(Bitmap);
    OUTPUT_RAW(";\n");

    //
    // Use the same seeds as the winning graph and the saved metadata.
    //

    SV_PARAMETER(NUMBER_OF_SEEDS, Graph->NumberOfSeeds);
    for (Index = 0; Index < 5; Index++) {
        OUTPUT_RAW("    localparam logic [31:0] SEED");
        OUTPUT_INT(Index + 1);
        OUTPUT_RAW(" = 32'h");
        OUTPUT_HEX_RAW(Index < Graph->NumberOfSeeds ? Graph->Seeds[Index] : 0);
        OUTPUT_RAW(";\n");
    }
    OUTPUT_RAW("    localparam int unsigned SEED3_BYTE1 = SEED3 & 255;\n"
               "    localparam int unsigned SEED3_BYTE2 = (SEED3 >> 8) & 255;\n"
               "    localparam int unsigned SEED3_BYTE3 = "
               "(SEED3 >> 16) & 255;\n"
               "    localparam int unsigned SEED3_BYTE4 = SEED3 >> 24;\n");

    Latency = 2 + (ULONG)TwoMultiplies + (ULONG)FastRange;
    OUTPUT_RAW("    localparam int unsigned LATENCY_CYCLES = ");
    if (Supported) {
        OUTPUT_INT(Latency);
        OUTPUT_RAW(" + (CHECK_KEY ? 1 : 0);\n");
    } else {
        OUTPUT_RAW("0;\n");
    }

    //
    // Some specializations use only a subset of the input and metadata.
    // Keep the complete public interface without disabling lint warnings.
    //

    if (Supported) {
        Output = OutputSystemVerilogProjection(Output,
                                               Bitmap,
                                               Keys->KeySizeInBytes * 8);
    }
    OUTPUT_RAW("    wire _unused = &{1'b0, key_in, CHECK_KEY, SUPPORTED,\n");
    if (Supported) {
        OUTPUT_RAW("        downsized,\n");
    }
    OUTPUT_RAW("        ALGORITHM_ID, HASH_FUNCTION_ID, MASK_FUNCTION_ID,\n"
               "        KEY_SIZE_BYTES, ORIGINAL_KEY_SIZE_BYTES, KEY_BITS,\n"
               "        USING_BIPARTITE, USING_ASSIGNED16, DATA_BITS,\n"
               "        USE_LUTRAM,\n"
               "        BANK1_DEPTH, BANK2_DEPTH, TABLE_DEPTH, TAG_DEPTH,\n"
               "        HASH_MASK, HASH_MASK1, HASH_MASK2, INDEX_MASK,\n"
               "        DOWNSIZE_BITMAP, NUMBER_OF_SEEDS, SEED1, SEED2,\n"
               "        SEED3_BYTE1, SEED3_BYTE2, SEED3_BYTE3, SEED3_BYTE4,\n"
               "        SEED4, SEED5, LATENCY_CYCLES, 1'b0};\n\n");

    if (!Supported) {
        OUTPUT_RAW("    always_ff @(posedge clk) begin\n"
                   "        valid_out <= !rst && valid_in;\n"
                   "        hit_out <= 1'b0;\n"
                   "        index_out <= 32'd0;\n"
                   "    end\n"
                   "endmodule\n");
        goto End;
    }

    Output = OutputSystemVerilogHash(Output, Hash, FastRange, TwoMultiplies);
    if (Bipartite) {
        Output = OutputSystemVerilogTableRom(
            Output, Graph, "bank1_data", "BANK1_DEPTH", 0, Bank1Elements,
            SystemVerilogRomDepth(Rtl, Bank1Elements), DataBits,
            Info->IndexMask, TRUE
        );
        Output = OutputSystemVerilogTableRom(
            Output, Graph, "bank2_data", "BANK2_DEPTH", Bank1Elements,
            Bank2Elements, SystemVerilogRomDepth(Rtl, Bank2Elements),
            DataBits, Info->IndexMask, FALSE
        );
    } else {
        Output = OutputSystemVerilogTableRom(
            Output, Graph, "table_data", "TABLE_DEPTH", 0, Elements,
            SystemVerilogRomDepth(Rtl, Elements), DataBits, Info->IndexMask,
            FALSE
        );
    }

    OUTPUT_RAW("    logic [DATA_BITS-1:0] word1, word2;\n"
               "    always_ff @(posedge clk) begin\n");
    if (Bipartite) {
        OUTPUT_RAW("        word1 <= bank1_data[v1];\n"
                   "        word2 <= bank2_data[v2];\n");
    } else {
        OUTPUT_RAW("        word1 <= table_data[v1];\n"
                   "        word2 <= table_data[v2];\n");
    }
    OUTPUT_RAW("    end\n\n"
               "    wire [31:0] candidate = (32'(word1) + 32'(word2))"
               " & INDEX_MASK;\n"
               "    logic [31:0] slot;\n"
               "    logic key_match;\n"
               "    generate if (CHECK_KEY) begin : checked_lookup\n");

    Output = OutputSystemVerilogTagRom(
        Output, Keys, SystemVerilogRomDepth(Rtl, Keys->NumberOfKeys.QuadPart)
    );

    OUTPUT_RAW("        logic [ORIGINAL_KEY_BITS-1:0] tag_word;\n"
               "        logic [ORIGINAL_KEY_BITS-1:0] key_pipe "
               "[0:LATENCY_CYCLES-1];\n"
               "        logic in_range;\n"
               "        integer stage;\n"
               "        always_ff @(posedge clk) begin\n"
               "            key_pipe[0] <= key_in;\n"
               "            for (stage = 1; stage < LATENCY_CYCLES; "
               "stage = stage + 1)\n"
               "                key_pipe[stage] <= key_pipe[stage-1];\n"
               "            tag_word <= "
               "tag_rom[candidate[TAG_ADDR_BITS-1:0]];\n"
               "            in_range <= candidate < NUMBER_OF_KEYS;\n"
               "            slot <= candidate;\n"
               "        end\n"
               "        assign key_match = in_range &&\n"
               "                           (tag_word == "
               "key_pipe[LATENCY_CYCLES-1]);\n"
               "    end else begin : unchecked_lookup\n"
               "        assign slot = candidate;\n"
               "        assign key_match = 1'b1;\n"
               "    end endgenerate\n\n"
               "    logic [LATENCY_CYCLES-1:0] valid_pipe;\n"
               "    always_ff @(posedge clk) begin\n"
               "        index_out <= slot;\n"
               "        if (rst) begin\n"
               "            valid_pipe <= '0;\n"
               "            valid_out <= 1'b0;\n"
               "            hit_out <= 1'b0;\n"
               "        end else begin\n"
               "            valid_pipe <= {valid_pipe[LATENCY_CYCLES-2:0],"
               " valid_in};\n"
               "            valid_out <= valid_pipe[LATENCY_CYCLES-1];\n"
               "            hit_out <= valid_pipe[LATENCY_CYCLES-1] &&"
               " key_match;\n"
               "        end\n"
               "    end\n"
               "endmodule\n");

    if (Reloadable) {
        OUTPUT_RAW("`endif\n");
    }

End:
    File->NumberOfBytesWritten.QuadPart = RtlPointerToOffset(Base, Output);
    return S_OK;
}

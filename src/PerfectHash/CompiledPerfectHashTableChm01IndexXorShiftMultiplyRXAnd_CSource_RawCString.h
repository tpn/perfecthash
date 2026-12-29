//
// Auto-generated.
//

DECLSPEC_ALIGN(16)
const CHAR CompiledPerfectHashTableChm01IndexXorShiftMultiplyRXAndCSourceRawCStr[] =
    "\n"
    "//\n"
    "// Begin CompiledPerfectHashTableChm01IndexXorShiftMultiplyRXAnd.c.\n"
    "//\n"
    "\n"
    "/*++\n"
    "\n"
    "Copyright (c) 2026 Trent Nelson <trent@trent.me>\n"
    "SPDX-License-Identifier: Apache-2.0\n"
    "\n"
    "--*/\n"
    "\n"
    "\n"
    "DECLARE_INDEX_ROUTINE()\n"
    "{\n"
    "    CPHINDEX Index;\n"
    "    CPHDKEY Vertex1;\n"
    "    CPHDKEY Vertex2;\n"
    "    CPHDKEY DownsizedKey;\n"
    "\n"
    "    //IACA_VC_START();\n"
    "\n"
    "    DownsizedKey = DOWNSIZE_KEY(Key);\n"
    "\n"
    "    Vertex1 = (DownsizedKey ^ (DownsizedKey >> (SEED3_BYTE2 & 31u))) * SEED1;\n"
    "    Vertex1 = Vertex1 >> SEED3_BYTE1;\n"
    "    Vertex1 = TABLE_DATA[Vertex1];\n"
    "\n"
    "    Vertex2 = (DownsizedKey ^ (DownsizedKey >> (SEED3_BYTE3 & 31u))) * SEED2;\n"
    "    Vertex2 = Vertex2 >> SEED3_BYTE1;\n"
    "    Vertex2 = TABLE_DATA[Vertex2];\n"
    "\n"
    "    Index = (CPHINDEX)((Vertex1 + Vertex2) & INDEX_MASK);\n"
    "\n"
    "    //IACA_VC_END();\n"
    "\n"
    "    return Index;\n"
    "}\n"
    "\n"
    "#ifndef CPH_INLINE_ROUTINES\n"
    "\n"
    "DECLARE_INDEX_IACA_ROUTINE()\n"
    "{\n"
    "    CPHINDEX Index;\n"
    "    CPHDKEY Vertex1;\n"
    "    CPHDKEY Vertex2;\n"
    "    CPHDKEY DownsizedKey;\n"
    "\n"
    "    IACA_VC_START();\n"
    "\n"
    "    DownsizedKey = DOWNSIZE_KEY(Key);\n"
    "\n"
    "    Vertex1 = (DownsizedKey ^ (DownsizedKey >> (SEED3_BYTE2 & 31u))) * SEED1;\n"
    "    Vertex1 = Vertex1 >> SEED3_BYTE1;\n"
    "    Vertex1 = TABLE_DATA[Vertex1];\n"
    "\n"
    "    Vertex2 = (DownsizedKey ^ (DownsizedKey >> (SEED3_BYTE3 & 31u))) * SEED2;\n"
    "    Vertex2 = Vertex2 >> SEED3_BYTE1;\n"
    "    Vertex2 = TABLE_DATA[Vertex2];\n"
    "\n"
    "    Index = (CPHINDEX)((Vertex1 + Vertex2) & INDEX_MASK);\n"
    "\n"
    "    IACA_VC_END();\n"
    "\n"
    "    return Index;\n"
    "}\n"
    "\n"
    "#endif\n"
    "\n"
    "//\n"
    "// End CompiledPerfectHashTableChm01IndexXorShiftMultiplyRXAnd.c.\n"
    "//\n"
    "\n"
;

const STRING CompiledPerfectHashTableChm01IndexXorShiftMultiplyRXAndCSourceRawCString = {
    sizeof(CompiledPerfectHashTableChm01IndexXorShiftMultiplyRXAndCSourceRawCStr) - sizeof(CHAR),
    sizeof(CompiledPerfectHashTableChm01IndexXorShiftMultiplyRXAndCSourceRawCStr),
#ifdef _WIN64
    0,
#endif
    (PCHAR)&CompiledPerfectHashTableChm01IndexXorShiftMultiplyRXAndCSourceRawCStr,
};

#ifndef RawCString
#define RawCString (&CompiledPerfectHashTableChm01IndexXorShiftMultiplyRXAndCSourceRawCString)
#endif

/*++

Copyright (c) 2018-2024 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Chm01FileWorkCHeaderFile.c

Abstract:

    This module implements the prepare and save file work callback routines for
    the C header file as part of the CHM v1 algorithm implementation for the
    perfect hash library.

    Example C header file (e.g. KernelBase_2415_8192_Chm01_MultiplyShiftR_And.h),
    where T## -> table name, U## -> uppercase table name:

    Prepare step:

        - Table-specific macros and constants:
            - CPH_TABLENAME
            - CPH_TABLENAME_UPPER
            - U##_NUMBER_OF_KEYS
            - U##_SEEDS
            - U##_SEED[1..N]_BYTE[1..4]
            - U##_SEED[12|23|34|45|56|67]
            - T##_Seeds[]
            - T##_Seed1 .. SeedN
            - T##_HashMask
            - T##_IndexMask
            - T##_TableData
            - T##_TableValues
            - T##_NumberOfKeys

        - #include <CompiledPerfectHashMacroGlue.h>

    Save step:

        - Table-specific values (e.g. literal hash mask, index mask etc).

        - #define CPH_INLINE_ROUTINES

        - Contents of ../CompiledPerfectHashTableRoutinesPre.c

        - Contents of specific Index() implementation for the given algo,
          hash and mask (as specified by Table->IndexImplString). E.g. the
          contents of ../CompiledPerfectHashTableChm01IndexMultiplyShiftRAnd.c.

        - Contents of ../CompiledPerfectHashTableRoutines.c

        - Contents of ../CompiledPerfectHashTableRoutinesPost.c

        - DEFINE_TABLE_ROUTINES();
          DEFINE_TEST_AND_BENCHMARK_ROUTINES();

--*/

#include "stdafx.h"

extern const STRING CompiledPerfectHashTableRoutinesPreCSourceRawCString;
extern const STRING CompiledPerfectHashTableRoutinesCSourceRawCString;
extern const STRING CompiledPerfectHashTableRoutinesPostCSourceRawCString;

//
// Keep the C header and C++ unity copy of the C implementation in sync.
// Rotation in the test and benchmark harnesses acts on the external key,
// while all arithmetic after DOWNSIZE_KEY uses the solver's width.
//

PCHAR
OutputCompiledKeyMacros(
    _In_ PPERFECT_HASH_KEYS Keys,
    _In_ PCSTRING Upper,
    _Inout_ PCHAR Output
    )
{
    if (SkipKeysVerification(Keys) || Keys->LoadFlags.PreserveKeyOrder) {
        OUTPUT_RAW("#define CPH_KEY_ORDER_UNVERIFIED 1\n");
    }

    if (KeysWereDownsized(Keys)) {
        OUTPUT_RAW("#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_KEY_DOWNSIZE_BITMAP 0x");
        OUTPUT_HEX64_RAW(Keys->DownsizeBitmap);
        OUTPUT_RAW("ULL\n");
    }

    //
    // The cast must retain this table's width even if a subsequent include
    // rebinds CPHDKEY before the caller expands the macro.
    //

    OUTPUT_RAW("#define ");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("_DOWNSIZE_KEY(Key) ((");
    OUTPUT_STRING(&NtTypeNames[Keys->KeySizeType]);
    if (KeysWereDownsized(Keys)) {
        OUTPUT_RAW(")ExtractBits64(Key, 0x");
        OUTPUT_HEX64_RAW(Keys->DownsizeBitmap);
        OUTPUT_RAW("ULL))\n");
    } else {
        OUTPUT_RAW(")(Key))\n");
    }

    OUTPUT_RAW("#define ");
    OUTPUT_STRING(Upper);
    if (Keys->OriginalKeySizeType == LongLongType) {
        OUTPUT_RAW("_ROTATE_KEY_LEFT RotateLeft64\n#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_ROTATE_KEY_RIGHT RotateRight64\n\n");
    } else if (Keys->OriginalKeySizeType == LongType) {
        OUTPUT_RAW("_ROTATE_KEY_LEFT RotateLeft32\n#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_ROTATE_KEY_RIGHT RotateRight32\n\n");
    } else {
        OUTPUT_RAW("_ROTATE_KEY_LEFT(Key, Count) "
                   "((CPHKEY)(((ULONG)(Key) << ((Count) & CPH_KEY_MASK)) | "
                   "((ULONG)(Key) >> ((0u - (Count)) & CPH_KEY_MASK))))\n");
        OUTPUT_RAW("#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_ROTATE_KEY_RIGHT(Key, Count) "
                   "((CPHKEY)(((ULONG)(Key) >> ((Count) & CPH_KEY_MASK)) | "
                   "((ULONG)(Key) << ((0u - (Count)) & CPH_KEY_MASK))))\n");
        OUTPUT_RAW("#define CPH_KEY_MASK (sizeof(CPHKEY) * 8u - 1u)\n\n");
    }
    return Output;
}

PCHAR
OutputCompiledIndexMacros(
    _In_ PPERFECT_HASH_TABLE Table,
    _In_ PGRAPH Graph,
    _In_ PCSTRING Upper,
    _Inout_ PCHAR Output
    )
{
    ULONG Bank1;
    ULONG Bank2;

    //
    // Packed seeds are header constants. Form each pair numerically so
    // leading zeroes in the low word still occupy their full 32 bits.
    //

    if (Graph->NumberOfSeeds >= 2) {
        OUTPUT_RAW("#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_SEED12 0x");
        OUTPUT_HEX64_RAW(((ULONGLONG)Graph->Seeds[1] << 32) | Graph->Seeds[0]);
        OUTPUT_RAW("ULL\n");
    }

    if (Graph->NumberOfSeeds >= 5) {
        OUTPUT_RAW("#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_SEED45 0x");
        OUTPUT_HEX64_RAW(((ULONGLONG)Graph->Seeds[4] << 32) | Graph->Seeds[3]);
        OUTPUT_RAW("ULL\n");
    }

    Bank1 = Table->Bank1Elements;
    Bank2 = Table->State.UsingFastRange ? Table->Bank2Elements : Bank1;
    OUTPUT_RAW("\n#define ");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("_HASH_MASK 0x");
    OUTPUT_HEX_RAW(Table->HashMask);
    OUTPUT_RAW("\n#define ");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("_INDEX_MASK 0x");
    OUTPUT_HEX_RAW(Table->IndexMask);
    OUTPUT_RAW("\n#define ");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("_BANK1_ELEMENTS 0x");
    OUTPUT_HEX_RAW(Bank1);
    OUTPUT_RAW("u\n#define ");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("_BANK2_ELEMENTS 0x");
    OUTPUT_HEX_RAW(Bank2);
    OUTPUT_RAW("u\n\n");

    //
    // Select the Windows interlocked intrinsic at preprocessing time in
    // both the C header and the C++ unity file.
    //

    OUTPUT_RAW("#define ");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("_VALUE_SIZE_IN_BYTES ");
    OUTPUT_INT(Table->ValueSizeInBytes);
    OUTPUT_RAW("\n#undef CPH_VALUE_SIZE_IN_BYTES\n"
               "#define CPH_VALUE_SIZE_IN_BYTES ");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("_VALUE_SIZE_IN_BYTES\n\n");

    if (Table->Keys->KeySizeInBytes == sizeof(ULONGLONG)) {
        BOOLEAN SharedShift;
        ULONG Shift1;
        ULONG Shift2;

        SharedShift = (Table->HashFunctionId ==
                       PerfectHashHashMultiplyShiftRXFunctionId);
        Shift1 = Graph->Seed3Bytes.Byte1 & 31u;
        Shift2 = SharedShift ? Shift1 : (Graph->Seed3Bytes.Byte2 & 31u);
        if (Table->State.UsingFastRange && SharedShift) {
            Shift1 = Shift2 = 0;
        }

        OUTPUT_RAW("#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_MULTIPLIER1 0x");
        OUTPUT_HEX64_RAW(PhChm01NativeMultiplier(Graph->Seeds[0]));
        OUTPUT_RAW("ULL\n#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_MULTIPLIER2 0x");
        OUTPUT_HEX64_RAW(PhChm01NativeMultiplier(Graph->Seeds[1]));
        OUTPUT_RAW("ULL\n#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_SHIFT1 ");
        OUTPUT_INT(Shift1);
        OUTPUT_RAW("\n#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_SHIFT2 ");
        OUTPUT_INT(Shift2);
        OUTPUT_RAW("\n#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_SECOND_OFFSET ");
        OUTPUT_INT(Table->State.UsingBipartite ? Bank1 : 0);
        OUTPUT_RAW("u\n\n");
    }
    return Output;
}

_Use_decl_annotations_
HRESULT
PrepareCHeaderFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    )
{
    PRTL Rtl;
    PCHAR Base;
    PCHAR Output;
    ULONG Count;
    ULONG NumberOfSeeds;
    ULONGLONG Index;
    PCSTRING Name;
    PCSTRING Upper;
    PPERFECT_HASH_KEYS Keys;
    PPERFECT_HASH_PATH Path;
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_TABLE Table;
    PTABLE_INFO_ON_DISK TableInfoOnDisk;

    //
    // Initialize aliases.
    //

    Rtl = Context->Rtl;
    Table = Context->Table;
    Keys = Table->Keys;
    File = *Item->FilePointer;
    Path = GetActivePath(File);
    Name = &Path->TableNameA;
    Upper = &Path->TableNameUpperA;
    TableInfoOnDisk = &Context->GraphInfoOnDisk->TableInfoOnDisk;
    NumberOfSeeds = TableInfoOnDisk->NumberOfSeeds;

    Base = (PCHAR)File->BaseAddress;
    Output = Base;

    //
    // Write the keys.
    //

    OUTPUT_RAW("//\n// Compiled Perfect Hash Table C Header File.  "
               "Auto-generated.\n"
               "// https://github.com/tpn/perfecthash\n"
               "//\n// Command line:\n");

    Output = OutputCommandLineComment(Context->CommandLineW, Output);

    OUTPUT_RAW("#pragma once\n\n");

    OUTPUT_OPEN_EXTERN_C_SCOPE();

    OUTPUT_INCLUDE_STDAFX_H();

    //
    // A second generated header can use the same key and value types.
    // Release the previous table's short names before binding this one.
    // Only an inherited CPH_INDEX_ONLY follows CPH_TABLE_INDEX_ONLY
    // from 1 to 0. Preserve a fresh caller definition, even an empty one.
    //

    OUTPUT_RAW("#ifdef CPH_DEFINE_TABLE_ROUTINES\n"
               "#undef CPH_DEFINE_TABLE_ROUTINES\n"
               "#undef CPH_DEFINE_TEST_AND_BENCHMARKING_ROUTINES\n"
               "#if defined(CPH_TABLE_INDEX_ONLY) && defined(CPH_INDEX_ONLY)\n"
               "#if (CPH_INDEX_ONLY + 0) == 1\n"
               "#undef CPH_TABLE_INDEX_ONLY\n"
               "#define CPH_TABLE_INDEX_ONLY 0\n"
               "#if (CPH_INDEX_ONLY + 0) == 0\n"
               "#undef CPH_INDEX_ONLY\n"
               "#endif\n"
               "#endif\n"
               "#endif\n"
               "#undef CPH_TABLE_INDEX_ONLY\n"
               "#undef CPH_TABLENAME\n"
               "#undef CPH_TABLENAME_UPPER\n"
               "#undef CPH_HAS_KEYS\n"
               "#undef CPH_KEY_ORDER_UNVERIFIED\n"
               "#undef CPH_DECLARE_INDEX_BSEARCH\n"
               "#undef CPH_INDEX_BSEARCH_ROUTINE\n"
               "#undef CPH_INDEX_BSEARCH_INLINE_ROUTINE\n"
               "#undef INDEX_ROUTINE\n"
               "#undef INDEX_BSEARCH_ROUTINE\n"
               "#undef DECLARE_INDEX_ROUTINE\n"
               "#undef DECLARE_INDEX_BSEARCH_ROUTINE\n"
               "#undef LOOKUP_ROUTINE\n"
               "#undef INSERT_ROUTINE\n"
               "#undef DELETE_ROUTINE\n"
               "#undef INTERLOCKED_INCREMENT_ROUTINE\n"
               "#undef DECLARE_LOOKUP_ROUTINE\n"
               "#undef DECLARE_INSERT_ROUTINE\n"
               "#undef DECLARE_DELETE_ROUTINE\n"
               "#undef DECLARE_INTERLOCKED_INCREMENT_ROUTINE\n"
               "#endif\n\n");

    //
    // The caller may have included this table's _Types.h before another
    // table.  Its pragma once will skip the typedef bindings on re-entry.
    // Select the working width and index-only mode here for this table.
    //

    OUTPUT_RAW("#undef CPHDKEY\n"
               "#undef PCPHDKEY\n"
               "#define CPHDKEY CPHDKEY_");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("\n#define PCPHDKEY PCPHDKEY_");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("\n\n");

    if (IsIndexOnly(Table)) {
        OUTPUT_RAW("#define CPH_TABLE_INDEX_ONLY 1\n");
    } else {
        OUTPUT_RAW("#ifdef CPH_INDEX_ONLY\n"
                   "#define CPH_TABLE_INDEX_ONLY 1\n"
                   "#endif\n");
    }

    OUTPUT_RAW("#ifdef CPH_TABLE_INDEX_ONLY\n"
               "#undef CPH_INDEX_ONLY\n"
               "#define CPH_INDEX_ONLY CPH_TABLE_INDEX_ONLY\n"
               "#endif\n\n"
               "#ifndef CPH_TABLENAME\n"
               "#define CPH_TABLENAME ");
    OUTPUT_STRING(Name);

    OUTPUT_RAW("\n#endif\n\n"
               "#ifndef CPH_TABLENAME_UPPER\n"
               "#define CPH_TABLENAME_UPPER ");
    OUTPUT_STRING(Upper);

    OUTPUT_RAW("\n#endif\n\n#define ");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("_NUMBER_OF_KEYS ");
    OUTPUT_INT(Keys->NumberOfKeys.QuadPart);

    OUTPUT_RAW("\n\nextern const CPHSEED ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_Seeds[");
    OUTPUT_INT(NumberOfSeeds);
    OUTPUT_RAW("];\n");

    OUTPUT_RAW("\n\nextern const BYTE ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_NumberOfSeeds;\n");

    for (Index = 0, Count = 1; Index < NumberOfSeeds; Index++, Count++) {
        OUTPUT_RAW("extern const CPHSEED ");
        OUTPUT_STRING(Name);
        OUTPUT_RAW("_Seed");
        OUTPUT_INT(Count);
        OUTPUT_RAW(";\n");
    }

    OUTPUT_RAW("\nextern const CPHDKEY ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_HashMask;\n");

    OUTPUT_RAW("extern const CPHDKEY ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_IndexMask;\n\n");

    OUTPUT_RAW("extern const ");
    OUTPUT_STRING(Table->TableDataArrayTypeName);
    OUTPUT_RAW(" ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_TableData[];\n");

    if (!IsIndexOnly(Table)) {
        OUTPUT_RAW("#ifndef CPH_INDEX_ONLY\n"
                   "extern CPHVALUE ");
        OUTPUT_STRING(Name);
        OUTPUT_RAW("_TableValues[];\n");

        OUTPUT_RAW("extern const ULONG ");
        OUTPUT_STRING(Name);
        OUTPUT_RAW("_TableValueSizeInBytes;\n");

        OUTPUT_RAW("extern const ULONG ");
        OUTPUT_STRING(Name);
        OUTPUT_RAW("_NumberOfTableValues;\n"
                   "#endif\n\n");
    }

    OUTPUT_RAW("extern const CPHKEY ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_Keys[];\n");

    if (KeysWereDownsized(Keys)) {
        OUTPUT_RAW("// Link the optional _DownsizedKeys.c for this array.\n");
        OUTPUT_RAW("extern const CPHDKEY ");
        OUTPUT_STRING(Name);
        OUTPUT_RAW("_DownsizedKeys[];\n");
    }

    OUTPUT_RAW("extern const ULONG ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_NumberOfKeys;\n");

    OUTPUT_RAW("extern const ULONG ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_KeySizeInBytes;\n");

    OUTPUT_RAW("extern const ULONG ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_OriginalKeySizeInBytes;\n");

    OUTPUT_RAW("extern const ULONG ");
    OUTPUT_STRING(Name);
    OUTPUT_RAW("_DownsizedKeySizeInBytes;\n\n");

    if (Table->TableCreateFlags.IncludeKeysInCompiledDll != FALSE) {
        OUTPUT_RAW("#define CPH_HAS_KEYS 1\n\n");
    }

    Output = OutputCompiledKeyMacros(Keys, Upper, Output);

    OUTPUT_RAW("#include <CompiledPerfectHashMacroGlue.h>\n");

    OUTPUT_RAW("\n\n//\n// (End of preparation phase.)\n//\n\n");

    File->NumberOfBytesWritten.QuadPart = RtlPointerToOffset(Base, Output);

    return S_OK;
}

_Use_decl_annotations_
HRESULT
SaveCHeaderFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    )
{
    PRTL Rtl;
    PCHAR Base;
    PCHAR Output;
    ULONG Count;
    PULONG Seeds;
    PGRAPH Graph;
    PULONG Source;
    ULONG NumberOfSeeds;
    ULONG_BYTES Seed;
    PCSTRING Name;
    PCSTRING Upper;
    STRING Algo = { 0 };
    ULONGLONG Index;
    HRESULT Result = S_OK;
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_PATH Path;
    PPERFECT_HASH_TABLE Table;

    //
    // Initialize aliases.
    //

    Rtl = Context->Rtl;
    Table = Context->Table;
    File = *Item->FilePointer;
    Path = GetActivePath(File);
    Name = &Path->TableNameA;
    Upper = &Path->TableNameUpperA;
    Graph = (PGRAPH)Context->SolvedContext;
    NumberOfSeeds = Graph->NumberOfSeeds;
    Source = Graph->Assigned;

    Algo.Buffer = (PSTR)(
        RtlOffsetToPointer(
            Path->TableNameUpperA.Buffer,
            Path->AdditionalSuffixAOffset
        )
    );

    Algo.Length = (
        Path->TableNameUpperA.Length -
        (USHORT)RtlPointerToOffset(Path->TableNameUpperA.Buffer, Algo.Buffer)
    );
    Algo.MaximumLength = Algo.Length;

    //
    // Pick up the offset from where we left off.
    //

    ASSERT(File->NumberOfBytesWritten.QuadPart > 0);

    Output = (PSTR)(
        RtlOffsetToPointer(
            File->BaseAddress,
            File->NumberOfBytesWritten.QuadPart
        )
    );

    //
    // Write seeds.
    //

    Seeds = &Graph->FirstSeed;

    for (Index = 0, Count = 1; Index < NumberOfSeeds; Index++, Count++) {

        //
        // Resolve the seed, then write the value in full.
        //

        Seed.AsULong = *Seeds++;
        OUTPUT_RAW("#define ");
        OUTPUT_STRING(Upper);
        OUTPUT_RAW("_SEED");
        OUTPUT_INT(Count);
        *Output++ = ' ';
        *Output++ = '0';
        *Output++ = 'x';
        OUTPUT_HEX_RAW(Seed.AsULong);
        *Output++ = '\n';

        //
        // Isolate each byte.
        //

#define WRITE_SEED_BYTE(ByteNumber)              \
        OUTPUT_RAW("#define ");                  \
        OUTPUT_STRING(Upper);                    \
        OUTPUT_RAW("_SEED");                     \
        OUTPUT_INT(Count);                       \
        OUTPUT_RAW("_BYTE" # ByteNumber);        \
        *Output++ = ' ';                         \
        *Output++ = '0';                         \
        *Output++ = 'x';                         \
        OUTPUT_HEX_RAW(Seed.Byte ## ByteNumber); \
        *Output++ = '\n';

        WRITE_SEED_BYTE(1);
        WRITE_SEED_BYTE(2);
        WRITE_SEED_BYTE(3);
        WRITE_SEED_BYTE(4);

        //
        // Isolate each word.
        //

#define WRITE_SEED_WORD(WordNumber)               \
        OUTPUT_RAW("#define ");                   \
        OUTPUT_STRING(Upper);                     \
        OUTPUT_RAW("_SEED");                      \
        OUTPUT_INT(Count);                        \
        OUTPUT_RAW("_WORD" # WordNumber);         \
        *Output++ = ' ';                          \
        *Output++ = '0';                          \
        *Output++ = 'x';                          \
        OUTPUT_HEX_RAW(Seed.UWord ## WordNumber); \
        *Output++ = '\n';

        WRITE_SEED_WORD(1);
        WRITE_SEED_WORD(2);
    }

    //
    // Write packed seeds and masks.
    //

    Output = OutputCompiledIndexMacros(Table, Graph, Upper, Output);

    //
    // Write inline routines.
    //

    OUTPUT_PRAGMA_WARNING_DISABLE_UNREFERENCED_INLINE();

    OUTPUT_RAW("#define CPH_INLINE_ROUTINES\n");

    OUTPUT_STRING(&CompiledPerfectHashTableRoutinesPreCSourceRawCString);

    OUTPUT_STRING(Table->IndexImplString);

    OUTPUT_STRING(&CompiledPerfectHashTableRoutinesCSourceRawCString);

    OUTPUT_PRAGMA_WARNING_POP();

    OUTPUT_STRING(&CompiledPerfectHashTableRoutinesPostCSourceRawCString);

    OUTPUT_RAW("\nDEFINE_TABLE_ROUTINES();\n"
               "\nDEFINE_TEST_AND_BENCHMARKING_ROUTINES();\n\n");

    //
    // Close the extern C scope opened up during the prepare phase, then close
    // the underlying file.
    //

    OUTPUT_CLOSE_EXTERN_C_SCOPE();

    //
    // Update number of bytes written.
    //

    Base = (PCHAR)File->BaseAddress;
    File->NumberOfBytesWritten.QuadPart = RtlPointerToOffset(Base, Output);

    return Result;
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

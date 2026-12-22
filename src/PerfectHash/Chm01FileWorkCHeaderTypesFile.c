/*++

Copyright (c) 2018-2022 Trent Nelson <trent@trent.me>

Module Name:

    Chm01FileWorkCHeaderTypesFile.c

Abstract:

    This module implements the prepare file work callback routine for the
    compiled perfect hash types.h C header file as part of the CHM v1 algorithm
    implementation for the perfect hash library.

    The types file (e.g. KernelBase_2486_Chm01_MultiplyShiftR_And_Types.h) is
    responsible for defining the standard C->Nt-style typedefs (i.e. ULONG etc)
    as well as the CPHKEY and CPHVALUE types.

--*/

#include "stdafx.h"

extern const STRING CompiledPerfectHashTableTypesPreCHeaderRawCString;
extern const STRING CompiledPerfectHashTableTypesPostCHeaderRawCString;

_Use_decl_annotations_
HRESULT
PrepareCHeaderTypesFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    )
{
    PCHAR Base;
    PCHAR Output;
    PCSTRING Upper;
    PPERFECT_HASH_PATH Path;
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_TABLE Table;

    //
    // Initialize aliases.
    //

    File = *Item->FilePointer;
    Path = GetActivePath(File);
    Upper = &Path->TableNameUpperA;
    Table = Context->Table;

    Base = (PCHAR)File->BaseAddress;
    Output = Base;

    //
    // Write the header.
    //

    OUTPUT_RAW("//\n// Compiled Perfect Hash Table C Header Types File.  "
               "Auto-generated.\n//\n\n"
               "#pragma once\n\n");

    if (IsIndexOnly(Table)) {
        OUTPUT_RAW("#ifndef CPH_INDEX_ONLY\n"
                   "#define CPH_INDEX_ONLY 1\n"
                   "#endif\n\n");
    }

    //
    // Write the pre glue.
    //

    OUTPUT_STRING(&CompiledPerfectHashTableTypesPreCHeaderRawCString);

    //
    // Two tables with the same external key type can use different working
    // widths.  Bind both short names before emitting the typedefs below.
    //

    OUTPUT_RAW("#undef CPHDKEY\n"
               "#undef PCPHDKEY\n"
               "#define CPHDKEY CPHDKEY_");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("\n#define PCPHDKEY PCPHDKEY_");
    OUTPUT_STRING(Upper);
    OUTPUT_RAW("\n\n");

    //
    // Write the CPHKEY, CPHDKEY, CPHVALUE, and CPHINDEX types.
    //

    OUTPUT_RAW("typedef ");
    OUTPUT_STRING(Table->OriginalKeySizeTypeName);
    OUTPUT_RAW(" CPHKEY;\n");

    OUTPUT_RAW("typedef ");
    OUTPUT_STRING(Table->KeySizeTypeName);
    OUTPUT_RAW(" CPHDKEY;\n");

    OUTPUT_RAW("typedef ");
    OUTPUT_STRING(Table->ValueTypeName);
    OUTPUT_RAW(" CPHVALUE;\n");

    OUTPUT_RAW("typedef ");
    OUTPUT_STRING(Table->SeedTypeName);
    OUTPUT_RAW(" CPHSEED;\n");

    OUTPUT_RAW("typedef ");
    OUTPUT_STRING(Table->IndexTypeName);
    OUTPUT_RAW(" CPHINDEX;\n\n");

    //
    // Write the explicit 32-bit and 64-bit versions of above.
    //

    OUTPUT_RAW("typedef unsigned int CPHKEY32;\n");
    OUTPUT_RAW("typedef unsigned int CPHDKEY32;\n");
    OUTPUT_RAW("typedef unsigned int CPHVALUE32;\n");
    OUTPUT_RAW("typedef unsigned int CPHINDEX32;\n");
    OUTPUT_RAW("typedef unsigned int CPHSEED32;\n");

    OUTPUT_RAW("typedef unsigned long long CPHKEY64;\n");
    OUTPUT_RAW("typedef unsigned long long CPHDKEY64;\n");
    OUTPUT_RAW("typedef unsigned long long CPHVALUE64;\n");
    OUTPUT_RAW("typedef unsigned long long CPHINDEX64;\n");
    OUTPUT_RAW("typedef unsigned long long CPHSEED64;\n");

    //
    // Write the post glue.
    //

    OUTPUT_STRING(&CompiledPerfectHashTableTypesPostCHeaderRawCString);

    //
    // Finish up.
    //

    File->NumberOfBytesWritten.QuadPart = RtlPointerToOffset(Base, Output);

    return S_OK;
}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

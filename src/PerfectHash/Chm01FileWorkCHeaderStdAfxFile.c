/*++

Copyright (c) 2018 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Chm01FileWorkCHeaderStdAfxFile.c

Abstract:

    This module implements the prepare file work callback routine for the
    stdafx.h C header file as part of the CHM v1 algorithm implementation
    for the perfect hash library.

--*/

#include "stdafx.h"

_Use_decl_annotations_
HRESULT
PrepareCHeaderStdAfxFileChm01(
    PPERFECT_HASH_CONTEXT Context,
    PFILE_WORK_ITEM Item
    )
{
    PCHAR Base;
    PCHAR Output;
    PCSTRING Name;
    PPERFECT_HASH_PATH Path;
    PPERFECT_HASH_FILE File;
    PPERFECT_HASH_TABLE Table;

    //
    // Initialize aliases.
    //

    File = *Item->FilePointer;
    Path = GetActivePath(File);
    Name = &Path->TableNameA;
    Table = Context->Table;

    Base = (PCHAR)File->BaseAddress;
    Output = Base;

    //
    // Write the header.
    //

    OUTPUT_RAW("//\n// Compiled Perfect Hash Table C Header StdAfx File.  "
               "Auto-generated.\n//\n\n"
               "#pragma once\n\n"
               "#include \"");

    OUTPUT_STRING(Name);
    OUTPUT_RAW("_Types.h\"\n");

    OUTPUT_RAW("#include <CompiledPerfectHash.h>\n"
               "#include \"");

    OUTPUT_STRING(Name);
    OUTPUT_RAW(".h\"\n\n");

    //
    // Finish up.
    //

    File->NumberOfBytesWritten.QuadPart = RtlPointerToOffset(Base, Output);

    return S_OK;
}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

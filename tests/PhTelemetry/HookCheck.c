/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    HookCheck.c

Abstract:

    Check the hook process output through the public native reader.

--*/

#include <string.h>
#include <PerfectHash/PhTelemetry.h>

int
main(
    _In_ int Argc,
    _In_reads_(Argc) char **Argv
    )
{
    PH_SCOPE_VIEW View;
    PCPH_SCOPE_FUNCTION_RECORD Function;
    uint32_t Index;
    int Found = 0;

    if (Argc != 2 || PhTelemetryReadScopeFile(Argv[1], &View)) {
        return 1;
    }
    if (View.Header->NumberOfEpochs == 1 &&
        View.Header->Flags.ExactHook &&
        (View.Header->NumberOfModules > 1) ==
            View.Header->Flags.MultiModule64 &&
        View.Header->EpochEncoding == PH_SCOPE_ENCODING_DENSE_U32 &&
        View.Epochs->TotalEvents == 80011 &&
        View.Functions[0].EntryVa == 42 &&
        View.Data[0] == 40001) {
        for (Index = 0; Index < View.Header->NumberOfFunctions; Index++) {
            Function = &View.Functions[Index];
            if (!strcmp(View.Strings + Function->SymbolStringOffset,
                        "HookTarget") && View.Data[Index] == 40001) {
                Found = 1;
            }
        }
    }
    PhTelemetryCloseScopeFile(&View);
    return !Found;
}

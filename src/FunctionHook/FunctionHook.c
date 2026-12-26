/*++

Copyright (c) 2022-2026 Trent Nelson <trent@trent.me>

Module Name:

    FunctionHook.c

Abstract:

    Independent callback settings for MSVC entry and exit instrumentation.

--*/

#include "stdafx.h"

volatile ULONG HookedSaveXmmRegisters;

_Use_decl_annotations_
VOID
NTAPI
SetFunctionHookSaveXmm(
    BOOLEAN SaveXmm
    )
{
    HookedSaveXmmRegisters = (SaveXmm != FALSE);
}

//
// Keep the original exported entry data symbols.  Publish an even generation
// after all fields are written so live toggles cannot mix different callbacks,
// contexts and filters in the same dispatch.  Setters are serialized by the
// owner.  Neither trampoline needs a locked instruction.
//

volatile LONG EntryGeneration;
volatile PFUNCTION_ENTRY_CALLBACK FunctionEntryCallback;
volatile PVOID FunctionEntryCallbackContext;
volatile PVOID HookedModuleBaseAddress;
volatile ULONG HookedModuleSizeInBytes;
volatile ULONG HookedModuleIgnoreRip;

volatile LONG ExitGeneration;
volatile PFUNCTION_EXIT_CALLBACK FunctionExitCallback;
volatile PVOID FunctionExitCallbackContext;
volatile PVOID ExitModuleBaseAddress;
volatile ULONG ExitModuleSizeInBytes;
volatile ULONG ExitModuleIgnoreRip;

_Use_decl_annotations_
VOID
NTAPI
SetFunctionEntryCallback(
    PFUNCTION_ENTRY_CALLBACK Callback,
    PVOID Context,
    PVOID ModuleBaseAddress,
    ULONG ModuleSizeInBytes,
    ULONG IgnoreRip
    )
{
    InterlockedIncrement(&EntryGeneration);
    FunctionEntryCallbackContext = Context;
    HookedModuleSizeInBytes = ModuleSizeInBytes;
    HookedModuleBaseAddress = ModuleBaseAddress;
    HookedModuleIgnoreRip = IgnoreRip;
    FunctionEntryCallback = Callback;
    InterlockedIncrement(&EntryGeneration);
}

_Use_decl_annotations_
VOID
NTAPI
GetFunctionEntryCallback(
    PFUNCTION_ENTRY_CALLBACK *Callback,
    PVOID *Context,
    PVOID *ModuleBaseAddress,
    PULONG ModuleSizeInBytes,
    PULONG IgnoreRip
    )
{
    *Context = FunctionEntryCallbackContext;
    *ModuleSizeInBytes = HookedModuleSizeInBytes;
    *ModuleBaseAddress = HookedModuleBaseAddress;
    *IgnoreRip = HookedModuleIgnoreRip;
    *Callback = FunctionEntryCallback;
}

BOOLEAN
NTAPI
IsFunctionEntryCallbackEnabled(
    VOID
    )
{
    return (
        FunctionEntryCallback != NULL &&
        HookedModuleBaseAddress != NULL &&
        HookedModuleSizeInBytes > 0
    );
}

_Use_decl_annotations_
VOID
NTAPI
ClearFunctionEntryCallback(
    PFUNCTION_ENTRY_CALLBACK *Callback,
    PVOID *Context,
    PVOID *ModuleBaseAddress,
    PULONG ModuleSizeInBytes,
    PULONG IgnoreRip
    )
{
    if (ARGUMENT_PRESENT(Context)) {
        *Context = FunctionEntryCallbackContext;
    }

    if (ARGUMENT_PRESENT(ModuleSizeInBytes)) {
        *ModuleSizeInBytes = HookedModuleSizeInBytes;
    }

    if (ARGUMENT_PRESENT(ModuleBaseAddress)) {
        *ModuleBaseAddress = HookedModuleBaseAddress;
    }

    if (ARGUMENT_PRESENT(IgnoreRip)) {
        *IgnoreRip = HookedModuleIgnoreRip;
    }

    if (ARGUMENT_PRESENT(Callback)) {
        *Callback = FunctionEntryCallback;
    }

    SetFunctionEntryCallback(NULL, NULL, NULL, 0, 0);
}

_Use_decl_annotations_
VOID
NTAPI
SetFunctionExitCallback(
    PFUNCTION_EXIT_CALLBACK Callback,
    PVOID Context,
    PVOID ModuleBaseAddress,
    ULONG ModuleSizeInBytes,
    ULONG IgnoreRip
    )
{
    InterlockedIncrement(&ExitGeneration);
    FunctionExitCallbackContext = Context;
    ExitModuleSizeInBytes = ModuleSizeInBytes;
    ExitModuleBaseAddress = ModuleBaseAddress;
    ExitModuleIgnoreRip = IgnoreRip;
    FunctionExitCallback = Callback;
    InterlockedIncrement(&ExitGeneration);
}

_Use_decl_annotations_
VOID
NTAPI
GetFunctionExitCallback(
    PFUNCTION_EXIT_CALLBACK *Callback,
    PVOID *Context,
    PVOID *ModuleBaseAddress,
    PULONG ModuleSizeInBytes,
    PULONG IgnoreRip
    )
{
    *Context = FunctionExitCallbackContext;
    *ModuleSizeInBytes = ExitModuleSizeInBytes;
    *ModuleBaseAddress = ExitModuleBaseAddress;
    *IgnoreRip = ExitModuleIgnoreRip;
    *Callback = FunctionExitCallback;
}

BOOLEAN
NTAPI
IsFunctionExitCallbackEnabled(
    VOID
    )
{
    return (
        FunctionExitCallback != NULL &&
        ExitModuleBaseAddress != NULL &&
        ExitModuleSizeInBytes > 0
    );
}

_Use_decl_annotations_
VOID
NTAPI
ClearFunctionExitCallback(
    PFUNCTION_EXIT_CALLBACK *Callback,
    PVOID *Context,
    PVOID *ModuleBaseAddress,
    PULONG ModuleSizeInBytes,
    PULONG IgnoreRip
    )
{
    if (ARGUMENT_PRESENT(Context)) {
        *Context = FunctionExitCallbackContext;
    }

    if (ARGUMENT_PRESENT(ModuleSizeInBytes)) {
        *ModuleSizeInBytes = ExitModuleSizeInBytes;
    }

    if (ARGUMENT_PRESENT(ModuleBaseAddress)) {
        *ModuleBaseAddress = ExitModuleBaseAddress;
    }

    if (ARGUMENT_PRESENT(IgnoreRip)) {
        *IgnoreRip = ExitModuleIgnoreRip;
    }

    if (ARGUMENT_PRESENT(Callback)) {
        *Callback = FunctionExitCallback;
    }

    SetFunctionExitCallback(NULL, NULL, NULL, 0, 0);
}

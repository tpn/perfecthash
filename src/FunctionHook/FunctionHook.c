/*++

Copyright (c) 2022-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    FunctionHook.c

Abstract:

    Independent callback settings for MSVC entry and exit instrumentation.

--*/

#include "stdafx.h"

volatile ULONG HookedSaveXmmRegisters;

//
// One CLI context owns the entry hook even while collection is off.
// All clients of this hook DLL share the same interlocked reservation.
//

LONG FunctionHookContextInUse;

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
// owner. A thread normally claims its own dispatch slot just once.
//

//
// Match the offsets and mask in _penter_x64.asm. Each slot has a single
// writer for Depth. Threads that hash to an occupied slot share Overflow.
//

typedef struct _HOOK_SLOT {
    ULONG_PTR Owner;
    volatile LONG Depth;
    volatile LONG Overflow;
    BYTE Padding[48];
} HOOK_SLOT, *PHOOK_SLOT;

C_ASSERT(sizeof(HOOK_SLOT) == 64);

#define HOOK_SLOT_COUNT 1024

__declspec(align(64)) HOOK_SLOT EntrySlots[HOOK_SLOT_COUNT];
__declspec(align(64)) HOOK_SLOT ExitSlots[HOOK_SLOT_COUNT];

static
VOID
DrainCallbacks(
    _In_reads_(HOOK_SLOT_COUNT) PHOOK_SLOT Slots
    )
{
    ULONG Index;

    //
    // The hook increments its depth before rechecking the generation.
    // Force pending stores on every processor to become visible after
    // unpublishing the callback. A later entrant sees the new generation
    // and cannot call the old pointer. Keep the fence off the hot path.
    //

    FlushProcessWriteBuffers();
    for (Index = 0; Index < HOOK_SLOT_COUNT; Index++) {
        while (Slots[Index].Depth || Slots[Index].Overflow) {
            Sleep(1);
        }
    }
}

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
    LONG Generation;
    ULONG Size;
    ULONG Ignore;
    PVOID Data;
    PVOID Base;
    PFUNCTION_ENTRY_CALLBACK Function;

    do {
        Generation = EntryGeneration;
        Data = FunctionEntryCallbackContext;
        Size = HookedModuleSizeInBytes;
        Base = HookedModuleBaseAddress;
        Ignore = HookedModuleIgnoreRip;
        Function = FunctionEntryCallback;
    } while ((Generation & 1) || Generation != EntryGeneration);

    *Context = Data;
    *ModuleSizeInBytes = Size;
    *ModuleBaseAddress = Base;
    *IgnoreRip = Ignore;
    *Callback = Function;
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
    DrainCallbacks(EntrySlots);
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
    LONG Generation;
    ULONG Size;
    ULONG Ignore;
    PVOID Data;
    PVOID Base;
    PFUNCTION_EXIT_CALLBACK Function;

    do {
        Generation = ExitGeneration;
        Data = FunctionExitCallbackContext;
        Size = ExitModuleSizeInBytes;
        Base = ExitModuleBaseAddress;
        Ignore = ExitModuleIgnoreRip;
        Function = FunctionExitCallback;
    } while ((Generation & 1) || Generation != ExitGeneration);

    *Context = Data;
    *ModuleSizeInBytes = Size;
    *ModuleBaseAddress = Base;
    *IgnoreRip = Ignore;
    *Callback = Function;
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
    DrainCallbacks(ExitSlots);
}

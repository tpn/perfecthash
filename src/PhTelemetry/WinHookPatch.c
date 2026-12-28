/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookPatch.c

Abstract:

    Prepare executable slabs before suspending the target. Installation
    and rollback use aligned compare exchanges on the original image.

--*/

#include "WinHookAgent.h"
#include "WinHookPlan.h"

#define PH_SLOTS 256
#define PH_MAX_THREADS 16384

typedef struct _PH_SLOT {
    BYTE Call[6];
    BYTE Skip[2];
    ULONG64 Thunk;
    ULONG Ordinal;
    BYTE Code[96];
    BYTE Unwind[132];
} PH_SLOT, *PPH_SLOT;

typedef struct _PH_SLAB {
    struct _PH_SLAB *Next;
    ULONG Count;
    BOOL Registered;
    RUNTIME_FUNCTION Functions[PH_SLOTS];
    PH_SLOT Slots[PH_SLOTS];
} PH_SLAB, *PPH_SLAB;

typedef struct _PH_PATCH {
    PBYTE Address;
    BYTE Original[8];
    BYTE Detour[8];
    ULONG Length;
    ULONG Stolen;
    BOOL Installed;
} PH_PATCH, *PPH_PATCH;

typedef struct _PH_SUSPENDED {
    HANDLE Handle;
    DWORD Id;
    ULONG64 Rip;
    ULONG64 Rsp;
} PH_SUSPENDED, *PPH_SUSPENDED;

typedef
LONG
(NTAPI *PPH_GET_NEXT_THREAD)(
    _In_ HANDLE Process,
    _In_opt_ HANDLE Previous,
    _In_ ACCESS_MASK Access,
    _In_ ULONG Attributes,
    _In_ ULONG Flags,
    _Out_ PHANDLE Thread
    );

static PPH_GET_NEXT_THREAD PhNextThread;
static PPH_SLAB PhSlabs;
static PPH_PATCH PhPatches;
static ULONG PhPatchCount;
static PPH_SUSPENDED PhSuspended;
static ULONG PhSuspendedCount;
static ULONG PhAgentSize;
static volatile LONG PhArmed;

static
BOOL
PhReachable(
    _In_ ULONG_PTR Address,
    _In_ ULONG_PTR Slot
    )
{
    return Slot >= Address ? Slot - Address <= INT32_MAX :
                             Address - Slot <= (1ull << 31);
}

static
PPH_SLAB
PhNearSlab(
    _In_ ULONG_PTR Entry
    )
{
    PPH_SLAB Slab;
    MEMORY_BASIC_INFORMATION Region;
    ULONG_PTR Cursor;
    ULONG_PTR Start;
    ULONG_PTR End;
    BOOL Lower;

    for (Slab = PhSlabs; Slab; Slab = Slab->Next) {
        if (Slab->Count < PH_SLOTS &&
            PhReachable(Entry, (ULONG_PTR)Slab) &&
            PhReachable(Entry + 5, (ULONG_PTR)Slab) &&
            PhReachable(Entry, (ULONG_PTR)(Slab + 1))) {
            return Slab;
        }
    }
    //
    // Search from the image outwards. Choosing the far edge of the allowed
    // interval first would strand otherwise reachable RIP-relative data.
    //

    Lower = FALSE;
    Cursor = Entry;
    for (;;) {
        if (!PhReachable(Entry, Cursor) ||
            !VirtualQuery((PVOID)Cursor, &Region, sizeof(Region))) {
            if (Lower) {
                break;
            }
            Lower = TRUE;
            Cursor = Entry;
            continue;
        }
        End = (ULONG_PTR)Region.BaseAddress + Region.RegionSize;
        Start = (ULONG_PTR)Region.BaseAddress;
        if (Lower && Region.RegionSize >= sizeof(*Slab)) {
            Start = (End - sizeof(*Slab)) & ~(ULONG_PTR)65535;
        } else {
            Start = (Start + 65535) & ~(ULONG_PTR)65535;
        }
        if (Region.State == MEM_FREE && Start >= (ULONG_PTR)Region.BaseAddress &&
            End >= Start + sizeof(*Slab) && PhReachable(Entry + 5, Start) &&
            PhReachable(Entry, Start + sizeof(*Slab))) {
            Slab = VirtualAlloc((PVOID)Start, sizeof(*Slab),
                                MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (Slab) {
                Slab->Next = PhSlabs;
                PhSlabs = Slab;
                return Slab;
            }
        }
        if (End <= Cursor) {
            break;
        }
        Cursor = Lower ? (ULONG_PTR)Region.BaseAddress - 1 : End;
    }
    return NULL;
}

//
// The call stub is a leaf with no frame of its own. During the relocated
// prefix, describe completed prologue operations using the source unwind
// instruction boundaries. A prologue is outside the language handler's
// scope. Never move body instructions covered by such a handler into a
// slab without its handler and image-relative data.
//

static
BOOL
PhUnwindPrefix(
    _In_ ULONG64 Entry,
    _In_ PPH_SLOT Slot,
    _In_ ULONG Stolen,
    _In_ PPH_WIN_RELOCATION Info
    )
{
    ULONG64 Base;
    PRUNTIME_FUNCTION Function;
    PBYTE Data;
    ULONG Index;
    ULONG Words;
    ULONG Offset;
    ULONG Used;
    ULONG Count;

    ZeroMemory(Slot->Unwind, sizeof(Slot->Unwind));
    Slot->Unwind[0] = 1;
    Function = RtlLookupFunctionEntry(Entry, &Base, NULL);
    if (!Function) {
        return TRUE;
    }
    if (Base + Function->BeginAddress != Entry) {
        return FALSE;
    }
    Data = (PBYTE)(Base + Function->UnwindData);
    if ((Data[0] & 7) != 1 || (Data[0] & 0x20) ||
        ((Data[0] & 0x18) && Stolen > Data[1])) {
        return FALSE;
    }
    Used = 0;
    Count = Data[2];
    for (Index = 0; Index < Count; Index += Words) {
        ULONG Op;
        ULONG Detail;

        Offset = Data[4 + Index * 2];
        Op = Data[5 + Index * 2] & 15;
        Detail = Data[5 + Index * 2] >> 4;
        Words = 1;
        if (Op == 1) {
            Words += Detail ? 2 : 1;
        } else if (Op == 4 || Op == 8) {
            Words++;
        } else if (Op == 5 || Op == 9) {
            Words += 2;
        }
        if (Index + Words > Count) {
            return FALSE;
        }
        if (Offset > Stolen) {
            continue;
        }
        if (!Info->EndOffset[Offset] || Used + Words > 64) {
            return FALSE;
        }
        if (Op == 3) {
            Slot->Unwind[3] = Data[3];
        }
        memcpy(Slot->Unwind + 4 + Used * 2, Data + 4 + Index * 2, Words * 2);
        Slot->Unwind[4 + Used * 2] = Info->EndOffset[Offset];
        Used += Words;
    }
    Slot->Unwind[1] = Info->EndOffset[min(Stolen, Data[1])];
    Slot->Unwind[2] = (BYTE)Used;
    return TRUE;
}

//
// A neighboring instruction can end in 90h or CCh. Require a known
// function end before the five free bytes. Allow additional unclaimed
// INT3 padding up to the usual 16-byte alignment boundary. Never infer
// ownership from a run of padding bytes alone.
//

static
ULONG
PhHotpatchPad(
    _In_ PBYTE Entry,
    _In_ const MEMORY_BASIC_INFORMATION *Region
    )
{
    ULONG64 Base;
    PRUNTIME_FUNCTION Previous;
    ULONG Distance;
    ULONG_PTR Available;
    PBYTE Cursor;

    Available = (ULONG_PTR)Entry - (ULONG_PTR)Region->BaseAddress;
    for (Distance = 1; Distance <= 16 && Distance <= Available; Distance++) {
        Cursor = Entry - Distance;
        if (Distance <= 5 && *Cursor != 0xcc && *Cursor != 0x90) {
            break;
        }
        Previous = RtlLookupFunctionEntry((ULONG64)Cursor, &Base, NULL);
        if (Previous) {
            if (Distance > 5 && Base == (ULONG64)Region->AllocationBase &&
                Base + Previous->EndAddress == (ULONG64)Cursor + 1) {
                return 5;
            }
            break;
        }
        if (Distance > 5 && *Cursor != 0xcc) {
            break;
        }
    }
    return 0;
}

static
ULONG
PhPreparePatch(
    _In_ PPH_WIN_HOOK_FUNCTION Function,
    _In_ ULONG ShadowStackEnabled,
    _Out_ PPH_PATCH Patch
    )
{
    MEMORY_BASIC_INFORMATION Region;
    PH_X64_PROLOGUE_PLAN Plan;
    PH_WIN_RELOCATION Info;
    PPH_SLAB Slab;
    PPH_SLOT Slot;
    PBYTE Entry;
    PBYTE Image;
    PRUNTIME_FUNCTION Runtime;
    ULONG Pad;
    LONG Distance;

    Entry = (PBYTE)Function->EntryVa;
    if (!VirtualQuery(Entry, &Region, sizeof(Region)) ||
        Region.State != MEM_COMMIT || Region.Type != MEM_IMAGE ||
        !(Region.Protect & (PAGE_EXECUTE_READ | PAGE_EXECUTE_WRITECOPY |
                            PAGE_EXECUTE_READWRITE)) ||
        (Region.Protect & PAGE_GUARD)) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }
    Image = Region.AllocationBase;
    if (Image == (PBYTE)PhAgentModule ||
        Image == (PBYTE)GetModuleHandleW(L"ntdll.dll") ||
        Image == (PBYTE)GetModuleHandleW(L"kernelbase.dll") ||
        Image == (PBYTE)GetModuleHandleW(L"kernel32.dll")) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }
    if (Function->ByteSize >
        (ULONG_PTR)Region.BaseAddress + Region.RegionSize - (ULONG_PTR)Entry) {
        return PH_HOOK_SKIP_TOO_SMALL;
    }
    Pad = PhHotpatchPad(Entry, &Region);
    Slab = PhNearSlab((ULONG_PTR)Entry);
    if (!Slab) {
        return PH_HOOK_SKIP_NO_SLAB;
    }
    Slot = &Slab->Slots[Slab->Count];
    Info.ShadowStackEnabled = ShadowStackEnabled;
    if (PhWinPlanX64PrologueHook(Entry, Function->ByteSize, Pad, Entry - Pad,
                                (ULONG64)Entry, (ULONG64)Slot->Code,
                                &Plan, &Info)) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }
    if (Plan.SkipReason) {
        return Plan.SkipReason;
    }
    if (!PhUnwindPrefix((ULONG64)Entry, Slot, Plan.StolenBytes, &Info)) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }

    //
    // call [rip+2], jmp short body, dq entry thunk, dd ordinal, body.
    // The thunk locates the ordinal relative to the call continuation.
    //

    Slot->Call[0] = 0xff;
    Slot->Call[1] = 0x15;
    Slot->Call[2] = 2;
    Slot->Skip[0] = 0xeb;
    Slot->Skip[1] = 12;
    Slot->Thunk = (ULONG64)PhWinHookEntryThunk;
    Slot->Ordinal = Function->Ordinal;
    memcpy(Slot->Code, Plan.RelocatedCode, Plan.RelocatedBytes);
    Runtime = &Slab->Functions[Slab->Count++];
    Runtime->BeginAddress = (DWORD)(Slot->Code - (PBYTE)Slab);
    Runtime->EndAddress = Runtime->BeginAddress + Plan.RelocatedBytes;
    Runtime->UnwindData = (DWORD)(Slot->Unwind - (PBYTE)Slab);

    Patch->Address = Entry - (Plan.UsesHotpatchPrePad ? 5 : 0);
    Patch->Length = Plan.UsesHotpatchPrePad ? 7 : 5;
    Patch->Stolen = Plan.StolenBytes + (Plan.UsesHotpatchPrePad ? 5 : 0);
    memcpy(Patch->Original, Patch->Address, Patch->Length);
    Distance = (LONG)((PBYTE)Slot - (Patch->Address + 5));
    Patch->Detour[0] = 0xe9;
    memcpy(Patch->Detour + 1, &Distance, sizeof(Distance));
    Patch->Detour[5] = 0xeb;
    Patch->Detour[6] = 0xf9;
    return PH_HOOK_SKIP_NONE;
}

static
VOID
PhResume(
    VOID
    )
{
    HANDLE Thread;

    while (PhSuspendedCount) {
        Thread = PhSuspended[--PhSuspendedCount].Handle;
        ResumeThread(Thread);
        CloseHandle(Thread);
    }
}

//
// Use the kernel thread iterator to avoid taking a heap or loader lock
// while another thread is suspended. Repeat to catch threads created
// during the first pass. All error paths resume every acquired thread.
//

static
BOOL
PhSuspend(
    VOID
    )
{
    ULONG Before;
    ULONG Index;
    DWORD Self;
    DWORD Id;
    HANDLE Previous;
    HANDLE Thread;
    BOOL Owned;
    LONG Status;
    CONTEXT Context;
    PPH_SUSPENDED State;

    Self = GetCurrentThreadId();
    do {
        Before = PhSuspendedCount;
        Previous = NULL;
        Owned = FALSE;
        for (;;) {
            Status = PhNextThread(GetCurrentProcess(), Previous,
                                  THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
                                  THREAD_QUERY_LIMITED_INFORMATION,
                                  0, 0, &Thread);
            if (Previous && !Owned) {
                CloseHandle(Previous);
            }
            if (Status == (LONG)0x8000001a) {
                break;
            }
            if (Status < 0) {
                PhResume();
                return FALSE;
            }
            Previous = Thread;
            Owned = FALSE;
            Id = GetThreadId(Thread);
            if (Id == Self) {
                continue;
            }
            for (Index = 0; Index < Before; Index++) {
                if (PhSuspended[Index].Id == Id) {
                    break;
                }
            }
            if (Index < Before) {
                continue;
            }
            if (!Id || PhSuspendedCount == PH_MAX_THREADS ||
                SuspendThread(Thread) == (DWORD)-1) {
                CloseHandle(Thread);
                PhResume();
                return FALSE;
            }
            Owned = TRUE;
            State = &PhSuspended[PhSuspendedCount++];
            State->Handle = Thread;
            State->Id = Id;
            Context.ContextFlags = CONTEXT_CONTROL;
            if (!GetThreadContext(Thread, &Context)) {
                PhResume();
                return FALSE;
            }
            State->Rip = Context.Rip;
            State->Rsp = Context.Rsp;
        }
    } while (Before != PhSuspendedCount);
    return TRUE;
}

static
BOOL
PhHasRip(
    _In_ PVOID Start,
    _In_ SIZE_T Length
    )
{
    ULONG Index;

    for (Index = 0; Index < PhSuspendedCount; Index++) {
        if (PhSuspended[Index].Rip - (ULONG64)Start < Length) {
            return TRUE;
        }
    }
    return FALSE;
}

BOOL
PhIsHookCode(
    _In_ ULONG64 Rip
    )
{
    ULONG Index;
    PPH_PATCH Patch;
    PPH_SLAB Slab;

    if (!PhArmed) {
        return FALSE;
    }
    if (Rip - (ULONG64)PhAgentModule < PhAgentSize) {
        return TRUE;
    }
    for (Slab = PhSlabs; Slab; Slab = Slab->Next) {
        if (Rip - (ULONG64)Slab < sizeof(*Slab)) {
            return TRUE;
        }
    }
    for (Index = 0; Index < PhPatchCount; Index++) {
        Patch = &PhPatches[Index];
        if (Patch->Installed && Patch->Length == 7 &&
            Rip - (ULONG64)Patch->Address < 5) {
            return TRUE;
        }
    }
    return FALSE;
}

//
// During exception dispatch the current RIP may be in a user handler
// while the saved machine context still resumes inside a slab or thunk.
// Inspect aligned x64 CONTEXT records on each suspended stack before
// unloading. A possible continuation delays detach until a later retry.
//

static
BOOL
PhPendingContinuation(
    VOID
    )
{
    ULONG Index;
    ULONG_PTR Cursor;
    ULONG_PTR End;
    MEMORY_BASIC_INFORMATION Region;
    PCONTEXT Saved;

    for (Index = 0; Index < PhSuspendedCount; Index++) {
        Cursor = PhSuspended[Index].Rsp;
        if (!VirtualQuery((PVOID)Cursor, &Region, sizeof(Region)) ||
            Region.State != MEM_COMMIT || Region.Protect != PAGE_READWRITE) {
            return TRUE;
        }
        End = (ULONG_PTR)Region.BaseAddress + Region.RegionSize;
        Cursor = (Cursor + 15) & ~(ULONG_PTR)15;
        for (; Cursor + sizeof(CONTEXT) <= End; Cursor += 16) {
            Saved = (PCONTEXT)Cursor;
            if ((Saved->ContextFlags & CONTEXT_CONTROL) != CONTEXT_CONTROL ||
                Saved->Rsp < Cursor || Saved->Rsp > End) {
                continue;
            }
            if (PhIsHookCode(Saved->Rip)) {
                return TRUE;
            }
        }
    }
    return FALSE;
}

//
// An entry can straddle an eight-byte boundary. Preserve every adjacent
// byte and compare the complete old patch before modifying either word.
// All target threads remain suspended across both exchanges.
//

static
BOOL
PhExchangePatch(
    _Inout_ PPH_PATCH Patch,
    _In_ BOOL Install
    )
{
    PBYTE Address;
    PBYTE Expected;
    PBYTE Source;
    PLONG64 Words;
    LONG64 Before[2];
    LONG64 After[2];
    ULONG Offset;
    ULONG Size;
    DWORD Old;
    DWORD Ignored;
    BOOL Success;

    Address = Patch->Address;
    Expected = Install ? Patch->Original : Patch->Detour;
    Source = Install ? Patch->Detour : Patch->Original;
    Offset = (ULONG)((ULONG_PTR)Address & 7);
    Words = (PLONG64)(Address - Offset);
    Size = Offset + Patch->Length <= 8 ? 8 : 16;
    if (!VirtualProtect(Words, Size, PAGE_EXECUTE_READWRITE, &Old)) {
        return FALSE;
    }
    memcpy(Before, Words, Size);
    Success = !memcmp((PBYTE)Before + Offset, Expected, Patch->Length);
    if (Success) {
        memcpy(After, Before, Size);
        memcpy((PBYTE)After + Offset, Source, Patch->Length);
        Success = InterlockedCompareExchange64(Words, After[0], Before[0]) ==
                  Before[0];
        if (Success && Size == 16 &&
            InterlockedCompareExchange64(Words + 1, After[1], Before[1]) !=
            Before[1]) {
            InterlockedCompareExchange64(Words, Before[0], After[0]);
            Success = FALSE;
        }
    }
    VirtualProtect(Words, Size, Old, &Ignored);
    if (Success) {
        Patch->Installed = Install;
        FlushInstructionCache(GetCurrentProcess(), Address, Patch->Length);
    }
    return Success;
}

int32_t
PhInstallPatches(
    _Inout_ PPH_WIN_CONTROL Control
    )
{
    ULONG Index;
    ULONG Reason;
    ULONG Attempt;
    DWORD Old;
    PPH_WIN_HOOK_STATUS Status;
    PPH_WIN_HOOK_FUNCTION Functions;
    PPH_PATCH Patch;
    PPH_SLAB Slab;
    PIMAGE_DOS_HEADER Dos;
    PIMAGE_NT_HEADERS Nt;

    PhNextThread = (PPH_GET_NEXT_THREAD)GetProcAddress(
        GetModuleHandleW(L"ntdll.dll"), "NtGetNextThread"
    );
    if (!PhNextThread) {
        return PH_TELEMETRY_NOT_IMPLEMENTED;
    }
    Dos = (PIMAGE_DOS_HEADER)PhAgentModule;
    Nt = (PIMAGE_NT_HEADERS)((PBYTE)Dos + Dos->e_lfanew);
    PhAgentSize = Nt->OptionalHeader.SizeOfImage;
    Status = &Control->Status;
    Status->CandidateFunctions = Control->Count;
    Functions = (PPH_WIN_HOOK_FUNCTION)(Control + 1);
    PhPatches = calloc(Control->Count, sizeof(*PhPatches));
    PhSuspended = calloc(PH_MAX_THREADS, sizeof(*PhSuspended));
    if (!PhPatches || !PhSuspended) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    for (Index = 0; Index < Control->Count; Index++) {
        Reason = PhPreparePatch(&Functions[Index], Control->ShadowStackEnabled,
                                &PhPatches[PhPatchCount]);
        if (Reason) {
            Status->SkippedCounts[Reason]++;
        } else {
            PhPatchCount++;
        }
    }
    for (Slab = PhSlabs; Slab; Slab = Slab->Next) {
        if (Slab->Count) {
            if (!RtlAddFunctionTable(Slab->Functions, Slab->Count,
                                     (ULONG64)Slab)) {
                return PH_TELEMETRY_IO_ERROR;
            }
            Slab->Registered = TRUE;
        }
        if (!VirtualProtect(Slab, sizeof(*Slab), PAGE_EXECUTE_READ, &Old) ||
            !FlushInstructionCache(GetCurrentProcess(), Slab, sizeof(*Slab))) {
            return PH_TELEMETRY_IO_ERROR;
        }
    }
    for (Attempt = 0; Attempt < 16; Attempt++) {
        if (PhSuspend()) {
            break;
        }
        Sleep(1);
    }
    if (Attempt == 16) {
        return PH_TELEMETRY_IO_ERROR;
    }
    for (Index = 0; Index < PhPatchCount; Index++) {
        Patch = &PhPatches[Index];
        if (PhHasRip(Patch->Address, Patch->Stolen)) {
            Status->SkippedCounts[PH_HOOK_SKIP_ACTIVE_THREAD_RIP]++;
        } else if (PhExchangePatch(Patch, TRUE)) {
            Status->HookedFunctions++;
            Status->HotpatchedFunctions += Patch->Length == 7;
        } else {
            Status->SkippedCounts[PH_HOOK_SKIP_UNSUPPORTED_INSN]++;
        }
    }
    InterlockedExchange(&PhArmed, TRUE);
    InterlockedExchange(&PhHooksEnabled, TRUE);
    PhResume();
    return PH_TELEMETRY_SUCCESS;
}

BOOL
PhRemovePatches(
    VOID
    )
{
    ULONG Attempt;
    ULONG Index;
    PPH_SLAB Slab;
    PPH_PATCH Patch;
    BOOL Safe;

    //
    // First close all entry points. Resuming briefly lets threads leave
    // the thunks and relocated prefixes without admitting new entrants.
    //

    for (Attempt = 0; Attempt < 64; Attempt++) {
        if (PhSuspend()) {
            //
            // A saved single-step RIP might resume at the hotpatch E9.
            // Check before replacing even one pre-pad with its old bytes.
            //

            if (PhHiddenContinuation() || PhPendingContinuation()) {
                PhResume();
                Sleep(1);
                continue;
            }
            Safe = TRUE;
            for (Index = 0; Index < PhPatchCount; Index++) {
                Patch = &PhPatches[Index];
                if (!Patch->Installed) {
                    continue;
                }
                //
                // A thread between EB F9 and the pre-pad E9 would otherwise
                // resume on a restored INT3. Let it finish this hop first.
                //
                if ((Patch->Length == 7 && PhHasRip(Patch->Address, 5)) ||
                    !PhExchangePatch(Patch, FALSE)) {
                    Safe = FALSE;
                }
            }
            if (PhHasRip(PhAgentModule, PhAgentSize)) {
                Safe = FALSE;
            }
            for (Slab = PhSlabs; Safe && Slab; Slab = Slab->Next) {
                if (PhHasRip(Slab, sizeof(*Slab))) {
                    Safe = FALSE;
                }
            }
            if (Safe) {
                Safe = PhRestoreThreads();
            }
            if (Safe) {
                InterlockedExchange(&PhArmed, FALSE);
            }
            PhResume();
            if (Safe) {
                return TRUE;
            }
        }
        Sleep(1);
    }
    return FALSE;
}

VOID
PhFreePatches(
    VOID
    )
{
    PPH_SLAB Slab;

    while (PhSlabs) {
        Slab = PhSlabs;
        PhSlabs = Slab->Next;
        if (Slab->Registered) {
            RtlDeleteFunctionTable(Slab->Functions);
        }
        VirtualFree(Slab, 0, MEM_RELEASE);
    }
    free(PhPatches);
    free(PhSuspended);
}

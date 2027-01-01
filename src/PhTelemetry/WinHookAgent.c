/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookAgent.c

Abstract:

    The remote attach thread owns patching, draining and epoch rotation.
    Hook callbacks never take the controller lock or wait for the collector.

--*/

#include "WinHookAgent.h"

#if PH_HOOK_ARM64
extern ULONG64 PhArm64ExitBase;
extern ULONG PhAgentSize;
static ULONG64 PhMaxUserAddress;
#endif

HMODULE PhAgentModule;
volatile LONG PhHooksEnabled;
static volatile LONG PhInitializing;
static volatile LONG PhEpoch;
static LONG PhRetiring;
static ULONG64 PhReapAt;
static PPH_WIN_CONTROL PhControl;
static PH_WIN_HOOK_STATUS PhStatus;
static PH_WIN_BANK PhBanks[2];
static PPH_WIN_FUNCTION_DURATION PhDurations;
static ULONG PhCount;
static ULONG PhStride;
static SLIST_HEADER PhRegistrations;
static PSLIST_ENTRY PhThreads;
static PVOID volatile PhOwners[PH_STRIPES];
static __declspec(thread) PPH_WIN_THREAD PhCurrent;
static __declspec(thread) BOOL PhBusy;
static volatile LONG PhAttached;
static volatile LONG64 PhRegistrationDrops;

//
// Order both sides of each read, including the reads used for QPC
// calibration. On Arm the timestamp is the virtual counter in CNTVCT_EL0.
//

static
ULONG64
PhReadTsc(
    VOID
    )
{
    ULONG64 Ticks;

#if PH_HOOK_ARM64
    __isb(_ARM64_BARRIER_SY);
    Ticks = (ULONG64)_ReadStatusReg(ARM64_SYSREG(3, 3, 14, 0, 2));
    __isb(_ARM64_BARRIER_SY);
#else
    _mm_lfence();
    Ticks = __rdtsc();
    _mm_lfence();
#endif
    return Ticks;
}

static
PPH_WIN_THREAD
PhRegisterThread(
    VOID
    )
{
    PPH_WIN_THREAD Thread;
    DWORD Access;
    ULONG Error;
    ULONG Stripe;

    //
    // First use only. Do not allocate from a target heap that might already
    // be locked by the instrumented routine. Register before joining an epoch.
    //

    InterlockedIncrement(&PhInitializing);
    Error = GetLastError();
    Access = SYNCHRONIZE;
#if PH_HOOK_ARM64
    Access |= THREAD_GET_CONTEXT | THREAD_SET_CONTEXT;
#endif
    Thread = VirtualAlloc(NULL, sizeof(*Thread), MEM_COMMIT | MEM_RESERVE,
                          PAGE_READWRITE);
    if (Thread) {
        if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(),
                             GetCurrentProcess(), &Thread->Handle,
                             Access, FALSE, 0)) {
            VirtualFree(Thread, 0, MEM_RELEASE);
            Thread = NULL;
        } else {
            Thread->Tib = (PNT_TIB)NtCurrentTeb();
            Thread->StackBase = Thread->Tib->StackBase;
            Stripe = (ULONG)(((ULONG_PTR)Thread->Tib >> 12) & 63);
            Thread->Stripe = Stripe;
            Thread->Exclusive = !InterlockedCompareExchangePointer(
                &PhOwners[Stripe], Thread, NULL
            );
            PhCurrent = Thread;
            InterlockedPushEntrySList(&PhRegistrations, &Thread->Link);
        }
    }
    SetLastError(Error);
    InterlockedDecrement(&PhInitializing);
    return Thread;
}

//
// Announce a bank on a private cache line, then validate the generation.
// Rotation waits only for producers that can still touch the retired bank.
//

static
ULONG
PhBeginWrite(
    _Inout_ PPH_WIN_THREAD Thread
    )
{
    LONG Epoch;

    do {
        Epoch = ReadAcquire(&PhEpoch);
        InterlockedExchange(&Thread->Writing, 1 + (Epoch & 1));
    } while (Epoch != ReadAcquire(&PhEpoch));
    return Epoch & 1;
}

VOID
PhWinHookEnter(
    _In_ ULONG Ordinal,
#if PH_HOOK_ARM64
    _Inout_ PULONG64 Slot,
    _In_ ULONG64 CallerSp
#else
    _Inout_ PULONG64 Slot
#endif
    )
{
    PPH_WIN_THREAD Thread;
    PPH_SHADOW_FRAME Frame;
    PPH_WIN_BANK Bank;
    ULONG Head;
    ULONG Depth;
    ULONG Epoch;
    ULONG Value;
    LONG Config;

    if (!ReadAcquire(&PhHooksEnabled) || PhBusy) {
        return;
    }
    PhBusy = TRUE;
    Thread = PhCurrent;
    if (!Thread) {
        Thread = PhRegisterThread();
        if (!Thread) {
            InterlockedIncrement64(&PhRegistrationDrops);
            PhBusy = FALSE;
            return;
        }
    }
    Thread->InHook = TRUE;
    Config = ReadAcquire(&PhControl->Config);
    Epoch = PhBeginWrite(Thread);
    Bank = &PhBanks[Epoch];
    switch (Config & PH_WIN_MODE_MASK) {
        case PH_WIN_COUNTER_RING_SIMD:
            Thread->HasRing = TRUE;
            Head = Thread->Head;
            if (Head - ReadULongAcquire(&Thread->Tail) < PH_RING_SIZE) {
                Thread->Ring[Head & (PH_RING_SIZE - 1)] = Ordinal |
                                                          (Epoch << 31);
                WriteULongRelease(&Thread->Head, Head + 1);
            } else {
                Thread->Drops[Epoch]++;
            }
            break;

        case PH_WIN_COUNTER_TEB_STRIPED:
            if (Thread->Exclusive) {
                Value = ++Bank->Stripes[Thread->Stripe * PhStride + Ordinal];
                if (!Value) {
                    InterlockedIncrement((PLONG)&Bank->Wraps[Ordinal]);
                }
                break;
            }
            //
            // Two TEBs can hash to the same stripe. Only its owner writes
            // there. Colliders increment the shared bank independently.
            //
            // Fall through.
            //
        default:
            if (!InterlockedIncrement((PLONG)&Bank->Counts[Ordinal])) {
                InterlockedIncrement((PLONG)&Bank->Wraps[Ordinal]);
            }
            break;
    }
    WriteRelease(&Thread->Writing, 0);
    Depth = Thread->Depth;
    if ((Config & PH_WIN_EXIT_BIT) && Depth < PH_SHADOW_SIZE &&
        !IsThreadAFiber() && Thread->StackBase == Thread->Tib->StackBase) {
        Frame = &Thread->Frames[Depth];
#if PH_HOOK_ARM64
        Frame->CallerSp = CallerSp;
#else
        Frame->ReturnSlotPtr = Slot;
#endif
        Frame->OrigReturnAddr = *Slot;
        Frame->Ordinal = Ordinal;
        Frame->EntryTsc = PhReadTsc();
        Thread->Depth = Depth + 1;
#if PH_HOOK_ARM64
        *Slot = PhArm64ExitBase + Depth * 8;
#else
        *Slot = (ULONG64)PhWinHookExitThunk;
#endif
    }
    WriteULongRelease(&Thread->InHook, FALSE);
    PhBusy = FALSE;
}

ULONG64
PhWinHookLeave(
#if PH_HOOK_ARM64
    _In_ ULONG64 CallerSp
#else
    _In_ PULONG64 Slot
#endif
    )
{
    PPH_WIN_THREAD Thread;
    PPH_SHADOW_FRAME Frame;
    PPH_WIN_TICKS Ticks;
    ULONG64 Delta;
    ULONG64 Original;
    LONG64 Previous;
    ULONG Depth;

    PhBusy = TRUE;
    Thread = PhCurrent;
    Thread->InHook = TRUE;
    //
    // Do not redirect a mismatched return to another frame's caller.
    // Only this stack is timed. Discard stale entries bypassed by a
    // nonlocal return when the matching frame is below them.
    //

    Depth = Thread->Depth;
    do {
        if (!Depth) {
            __fastfail(FAST_FAIL_INCORRECT_STACK);
        }
        Frame = &Thread->Frames[--Depth];
#if PH_HOOK_ARM64
    } while (Frame->CallerSp != CallerSp);
#else
    } while (Frame->ReturnSlotPtr != Slot);
#endif
    Original = Frame->OrigReturnAddr;
    Delta = PhReadTsc() - Frame->EntryTsc;
    Ticks = &PhBanks[PhBeginWrite(Thread)].Ticks[Frame->Ordinal];
    InterlockedIncrement64((volatile LONG64 *)&Ticks->CallCount);
    InterlockedAdd64((volatile LONG64 *)&Ticks->TotalTsc, Delta);
    Previous = (LONG64)Ticks->MaxTsc;
    while (Delta > (ULONG64)Previous) {
        LONG64 Observed;

        Observed = InterlockedCompareExchange64(
            (volatile LONG64 *)&Ticks->MaxTsc, (LONG64)Delta, Previous
        );
        if (Observed == Previous) {
            break;
        }
        Previous = Observed;
    }
    WriteRelease(&Thread->Writing, 0);
    Thread->Depth = Depth;
    WriteULongRelease(&Thread->InHook, FALSE);
    PhBusy = FALSE;
    return Original;
}

#if PH_HOOK_ARM64

typedef struct _PH_ARM64_RETURNS {
    BOOLEAN Found[PH_SHADOW_SIZE];
    BOOLEAN Ambiguous;
} PH_ARM64_RETURNS, *PPH_ARM64_RETURNS;
typedef const PH_ARM64_RETURNS *PCPH_ARM64_RETURNS;

//
// Identify the physical return by its depth-specific exit address. A
// nested callee can preserve an outer return in a register or spill it in
// its own stack window. Tail calls at the same SP share one continuation.
//

static
BOOL
PhRestoreArm64Slot(
    _In_ PPH_WIN_THREAD Thread,
    _Inout_ PULONG64 Slot,
    _Inout_ PPH_ARM64_RETURNS Returns,
    _In_ BOOL Apply
    )
{
    ULONG64 Offset;
    ULONG Index;
    PPH_SHADOW_FRAME Frame;

    Offset = *Slot - PhArm64ExitBase;
    if ((Offset & 7) || (ULONG)Offset / 8 >= Thread->Depth) {
        return FALSE;
    }
    if (Offset != (ULONG)Offset) {
        //
        // A tail callee can sign the pad even when the selected entry
        // has no signing instruction. A low word match is insufficient
        // to rewrite a pointer. Defer detach even if an unsigned copy
        // elsewhere would otherwise satisfy the frame check.
        //

        if (*Slot > PhMaxUserAddress) {
            Returns->Ambiguous = TRUE;
        }
        return FALSE;
    }
    Index = (ULONG)(Offset / 8);
    Frame = &Thread->Frames[Index];
    Returns->Found[Index] = TRUE;
    while (Index && Frame->CallerSp == Frame[-1].CallerSp &&
           Frame->OrigReturnAddr == PhArm64ExitBase + (Index - 1) * 8) {
        Returns->Found[--Index] = TRUE;
        Frame--;
    }
    if (Apply) {
        *Slot = Frame->OrigReturnAddr;
    }
    return TRUE;
}

//
// Restore the top context once. Include volatile copies in leaf routines
// and nonvolatile copies kept across blocking calls. The EC context maps
// only a subset of the registers into full-width x64 fields.
//

static
BOOL
PhRestoreArm64Registers(
    _In_ PPH_WIN_THREAD Thread,
    _Inout_ PCONTEXT Context,
    _Inout_ PPH_ARM64_RETURNS Returns
    )
{
    ULONG Index;
    BOOL Changed;
    ULONG64 Value;
#if defined(_M_ARM64EC)
    PARM64EC_NT_CONTEXT Ec = (PARM64EC_NT_CONTEXT)Context;
    PBYTE Vectors = (PBYTE)Ec->V;
    ULONG VectorBytes = sizeof(Ec->V);
    ULONG Part;
    PUSHORT Split[][4] = {
        { &Ec->X16_0, &Ec->X16_1, &Ec->X16_2, &Ec->X16_3 },
        { &Ec->X17_0, &Ec->X17_1, &Ec->X17_2, &Ec->X17_3 }
    };
    PULONG64 Registers[] = {
        &Ec->X0, &Ec->X1, &Ec->X2, &Ec->X3, &Ec->X4, &Ec->X5, &Ec->X6,
        &Ec->X7, &Ec->X8, &Ec->X9, &Ec->X10, &Ec->X11, &Ec->X12, &Ec->X15,
        &Ec->X19, &Ec->X20, &Ec->X21, &Ec->X22, &Ec->X25, &Ec->X26, &Ec->X27
    };
#else
    PBYTE Vectors = (PBYTE)Context->V;
    ULONG VectorBytes = sizeof(Context->V);
#endif

    Changed = PhRestoreArm64Slot(Thread, &PH_CONTEXT_LR(Context),
                                 Returns, TRUE);
#if defined(_M_ARM64EC)
    for (Index = 0; Index < ARRAYSIZE(Registers); Index++) {
        Changed |= PhRestoreArm64Slot(Thread, Registers[Index], Returns, TRUE);
    }
    //
    // X16 and X17 are split across the high words of x87 registers.
    //

    for (Index = 0; Index < ARRAYSIZE(Split); Index++) {
        Value = 0;
        for (Part = 0; Part < 4; Part++) {
            Value |= (ULONG64)*Split[Index][Part] << (Part * 16);
        }
        if (PhRestoreArm64Slot(Thread, &Value, Returns, TRUE)) {
            for (Part = 0; Part < 4; Part++) {
                *Split[Index][Part] = (USHORT)(Value >> (Part * 16));
            }
            Changed = TRUE;
        }
    }
#else
    for (Index = 0; Index <= 28; Index++) {
        if (Index != 18) {
            Changed |= PhRestoreArm64Slot(Thread, &Context->X[Index], Returns,
                                          TRUE);
        }
    }
#endif
    //
    // A leaf can also keep a second copy in a vector lane with FMOV.
    // Finding LR alone would leave that copy pointing into a freed slab.
    //

    for (Index = 0; Index < VectorBytes; Index += sizeof(Value)) {
        memcpy(&Value, Vectors + Index, sizeof(Value));
        if (PhRestoreArm64Slot(Thread, &Value, Returns, TRUE)) {
            memcpy(Vectors + Index, &Value, sizeof(Value));
            Changed = TRUE;
        }
    }
    return Changed;
}

static
BOOL
PhRestoreFrames(
    _Inout_ PPH_WIN_THREAD Thread,
    _Inout_opt_ PCONTEXT ExceptionContext
    )
{
    PNT_TIB Tib;
    CONTEXT Local;
    PCONTEXT Context = &Local;
    ULONG Depth;
    ULONG Index;
    ULONG64 Lo;
    ULONG64 Hi;
    PULONG64 Slot;
    PH_ARM64_RETURNS Returns = { 0 };
    BOOL Changed;

    Depth = Thread->Depth;
    if (!Depth) {
        return TRUE;
    }
    if (ExceptionContext) {
        ULONG64 Pc;

        //
        // A continuable exception can interrupt any instruction of a
        // return pad or thunk. Keep its shadow frames intact so it can
        // finish normally. Detach already waits for such continuations.
        //

        Pc = PH_CONTEXT_PC(ExceptionContext);
        if (Pc - (ULONG64)PhAgentModule < PhAgentSize ||
            Pc - PhArm64ExitBase < PH_SHADOW_SIZE * 8) {
            return FALSE;
        }
    }
    Tib = Thread->Tib;
    if (Tib->StackBase != Thread->StackBase) {
        return FALSE;
    }
    if (ExceptionContext) {
        Local = *ExceptionContext;
    } else {
        Context->ContextFlags = CONTEXT_FULL;
        if (!GetThreadContext(Thread->Handle, Context)) {
            return FALSE;
        }
    }
    Lo = max((ULONG64)Tib->StackLimit, PH_CONTEXT_SP(Context));
    Lo = (Lo + 7) & ~7ull;
    //
    // A nonlocal transfer can leave a lower, stale frame before a
    // newer call on the same stack. Include the highest live caller.
    //

    Hi = Thread->Frames[0].CallerSp;
    for (Index = 1; Index < Depth; Index++) {
        Hi = max(Hi, Thread->Frames[Index].CallerSp);
    }
#if defined(_M_ARM64EC)
    //
    // The outermost caller's home space extends beyond all shadow
    // frames. Nested home slots are already inside the scanned range.
    //

    Hi += 32;
#endif
    Hi = min(Hi, (ULONG64)Tib->StackBase);
    //
    // Validate both the context and the stack before changing either.
    // A retry must see the original stack and the full shadow depth.
    //

    Changed = PhRestoreArm64Registers(Thread, Context, &Returns);
    for (Slot = (PULONG64)Lo; (ULONG64)Slot < Hi; Slot++) {
        PhRestoreArm64Slot(Thread, Slot, &Returns, FALSE);
    }
    if (Returns.Ambiguous) {
        return FALSE;
    }
    if (ExceptionContext) {
        if (Changed) {
            *ExceptionContext = Local;
        }
    } else {
        for (Index = 0; Index < Depth; Index++) {
            if (!Returns.Found[Index] &&
                Thread->Frames[Index].CallerSp >= Lo) {
                return FALSE;
            }
        }
        if (Changed && !SetThreadContext(Thread->Handle, Context)) {
            return FALSE;
        }
    }
    for (Slot = (PULONG64)Lo; (ULONG64)Slot < Hi; Slot++) {
        PhRestoreArm64Slot(Thread, Slot, &Returns, TRUE);
    }
    Thread->Depth = 0;
    return TRUE;
}

#else

static
BOOL
PhRestoreFrames(
    _Inout_ PPH_WIN_THREAD Thread,
    _Inout_opt_ PCONTEXT ExceptionContext
    )
{
    PPH_SHADOW_FRAME Frame;
    PULONG64 Slot;
    PNT_TIB Tib;

    UNREFERENCED_PARAMETER(ExceptionContext);
    Tib = Thread->Tib;
    if (Tib->StackBase != Thread->StackBase) {
        return !Thread->Depth;
    }
    while (Thread->Depth) {
        Frame = &Thread->Frames[Thread->Depth - 1];
        Slot = Frame->ReturnSlotPtr;
        if ((ULONG_PTR)Slot >= (ULONG_PTR)Tib->StackLimit &&
            (ULONG_PTR)Slot < (ULONG_PTR)Tib->StackBase &&
            *Slot == (ULONG64)PhWinHookExitThunk) {
            *Slot = Frame->OrigReturnAddr;
        }
        Thread->Depth--;
    }
    return TRUE;
}

#endif

static
LONG
CALLBACK
PhWinHookVehRestore(
    _In_ PEXCEPTION_POINTERS Exception
    )
{
    PPH_WIN_THREAD Thread;

    Thread = PhCurrent;
    //
    // The next handler can switch fibers and hide the dispatcher frame
    // from a scan of the active stack. Remember which stack must be
    // visible at detach, including in entry-only mode.
    //

    if (PhIsHookCode(PH_CONTEXT_PC(Exception->ContextRecord))) {
        if (!Thread && !PhBusy) {
            PhBusy = TRUE;
            Thread = PhRegisterThread();
            PhBusy = FALSE;
        }
        if (Thread && !Thread->InterruptedStack) {
            Thread->InterruptedStack = Thread->Tib->StackBase;
        }
    }
    if (Thread && Thread->Depth) {
        PhRestoreFrames(Thread, Exception->ContextRecord);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

static
VOID
PhCollectRegistrations(
    VOID
    )
{
    PSLIST_ENTRY List;
    PSLIST_ENTRY Next;

    List = InterlockedFlushSList(&PhRegistrations);
    while (List) {
        Next = List->Next;
        List->Next = PhThreads;
        PhThreads = List;
        List = Next;
    }
}

BOOL
PhHiddenContinuation(
    VOID
    )
{
    PSLIST_ENTRY Link;
    PPH_WIN_THREAD Thread;

    PhCollectRegistrations();
    for (Link = PhThreads; Link; Link = Link->Next) {
        Thread = CONTAINING_RECORD(Link, PH_WIN_THREAD, Link);
        if (Thread->InterruptedStack &&
            WaitForSingleObject(Thread->Handle, 0) != WAIT_OBJECT_0 &&
            Thread->Tib->StackBase != Thread->InterruptedStack) {
            return TRUE;
        }
    }
    return FALSE;
}

BOOL
PhRestoreThreads(
    VOID
    )
{
    PSLIST_ENTRY Link;
    PPH_WIN_THREAD Thread;

    if (PhInitializing) {
        return FALSE;
    }
    PhCollectRegistrations();
    for (Link = PhThreads; Link; Link = Link->Next) {
        Thread = CONTAINING_RECORD(Link, PH_WIN_THREAD, Link);
        if (WaitForSingleObject(Thread->Handle, 0) != WAIT_OBJECT_0) {
            if (ReadULongAcquire(&Thread->InHook) ||
                !PhRestoreFrames(Thread, NULL)) {
                return FALSE;
            }
        }
    }
    return TRUE;
}

static
VOID
PhReleaseThread(
    _In_ PPH_WIN_THREAD Thread
    )
{
    InterlockedCompareExchangePointer(&PhOwners[Thread->Stripe], NULL, Thread);
    CloseHandle(Thread->Handle);
    VirtualFree(Thread, 0, MEM_RELEASE);
}

static
ULONG64
PhNanoseconds(
    _In_ ULONG64 Value,
    _In_ ULONG64 Frequency
    )
{
    return (ULONG64)((double)Value * 1.0e9 / (double)Frequency);
}

//
// Rotation drains the complete old generation before reusing its bank.
// There is at most one bank transition per snapshot. Unroll independent
// increments across four rows, with a scalar peel at a wrap or boundary.
//

static
VOID
PhAccumulate(
    _In_ PPH_WIN_THREAD Thread,
    _In_ ULONG Tail,
    _In_ ULONG Head
    )
{
    ULONG Remaining;
    ULONG Event;
    ULONG Batch;
    PULONG Source;
    PULONG Row;
    PPH_WIN_BANK Bank;

    while (Tail != Head) {
        Remaining = PH_RING_SIZE - (Tail & (PH_RING_SIZE - 1));
        Remaining = min(Head - Tail, Remaining);
        Source = &Thread->Ring[Tail & (PH_RING_SIZE - 1)];
        Event = *Source;
        Bank = &PhBanks[Event >> 31];
        Row = Bank->Histogram;
        Batch = 0;
        while (Remaining >= 4 && !((Event ^ Source[3]) >> 31)) {
            Row[Source[0] & INT32_MAX]++;
            Row[PhStride + (Source[1] & INT32_MAX)]++;
            Row[2 * PhStride + (Source[2] & INT32_MAX)]++;
            Row[3 * PhStride + (Source[3] & INT32_MAX)]++;
            Batch += 4;
            Source += 4;
            Remaining -= 4;
        }
        if (!Batch) {
            Row[(Tail & 3) * PhStride + (Event & INT32_MAX)]++;
            Batch = 1;
        }
        Bank->Drained += Batch;
        Bank->Pending += Batch;
        if (Bank->Pending >= max(4096, PhStride * 4)) {
            PhMergeBatch(Bank, PhStride);
        }
        Tail += Batch;
    }
}

static
LONG
PhDrain(
    _In_ LONG Retiring
    )
{
    PSLIST_ENTRY *Link;
    PPH_WIN_THREAD Thread;
    PPH_WIN_HOOK_STATUS Status;
    ULONG Tail;
    ULONG Head;
    ULONG64 Now;
    BOOL Reap;
    ULONG64 Drained;
    ULONG Rings;
    BOOL Dead;
    LARGE_INTEGER Start;
    LARGE_INTEGER End;

    Status = &PhStatus;
    QueryPerformanceCounter(&Start);
    PhCollectRegistrations();
    Now = GetTickCount64();
    Reap = Retiring || Now >= PhReapAt;
    if (Reap) {
        PhReapAt = Now + 100;
    }
    Rings = 0;
    Drained = 0;
    Link = &PhThreads;
    while (*Link) {
        Thread = CONTAINING_RECORD(*Link, PH_WIN_THREAD, Link);
        Dead = FALSE;
        if (Reap) {
            Dead = WaitForSingleObject(Thread->Handle, 0) == WAIT_OBJECT_0;
            while (Retiring && !Dead &&
                   ReadAcquire(&Thread->Writing) == Retiring) {
                if (GetTickCount64() - Now >= 250) {
                    return -1;
                }
                YieldProcessor();
                Dead = WaitForSingleObject(Thread->Handle, 0) == WAIT_OBJECT_0;
            }
        }
        if (Thread->HasRing) {
            Rings += !Dead;
            Tail = Thread->Tail;
            Head = ReadULongAcquire(&Thread->Head);
            if (Head != Tail) {
                PhAccumulate(Thread, Tail, Head);
                Drained += Head - Tail;
                WriteULongRelease(&Thread->Tail, Head);
            }
        }
        //
        // A drain may see both generations. Retire only the inactive
        // producer counter. A dead thread can publish both before release.
        //

        if (Dead || Retiring == 1) {
            PhBanks[0].Drops += Thread->Drops[0];
            Thread->Drops[0] = 0;
        }
        if (Dead || Retiring == 2) {
            PhBanks[1].Drops += Thread->Drops[1];
            Thread->Drops[1] = 0;
        }
        if (Dead) {
            *Link = Thread->Link.Next;
            PhReleaseThread(Thread);
        } else {
            Link = &Thread->Link.Next;
        }
    }
    Status->ActiveThreadsRings = Rings;
    if (Drained) {
        QueryPerformanceCounter(&End);
        Status->LastDrainDurationNs = PhNanoseconds(
            End.QuadPart - Start.QuadPart, Status->QpcFrequency
        );
    }
    return Drained != 0;
}

static
LONG
PhRotate(
    VOID
    )
{
    ULONG Retired;
    ULONG Index;
    PPH_WIN_BANK Bank;
    PPH_WIN_TICKS Ticks;
    PPH_WIN_FUNCTION_DURATION Duration;
    PPH_WIN_HOOK_STATUS Status;
    ULONG64 Max;
    LONG Config;

    Status = &PhStatus;
    //
    // A debugger can suspend a producer in the middle of a write. Keep
    // the retired bank reserved across retries until that writer leaves.
    //

    if (!PhRetiring) {
        Retired = InterlockedCompareExchange(&PhEpoch, 0, 0) & 1;
        ZeroMemory(PhBanks[Retired ^ 1].Counts, PhCount * sizeof(ULONG));
        PhRetiring = Retired + 1;
        InterlockedIncrement(&PhEpoch);
    }
    Retired = PhRetiring - 1;
    if (PhDrain(PhRetiring) < 0) {
        return PH_TELEMETRY_IO_ERROR;
    }
    PhRetiring = 0;
    Bank = &PhBanks[Retired];
    PhFoldCounters(Bank, PhCount, PhStride, Status);
    Status->RegistrationDrops = InterlockedCompareExchange64(
        &PhRegistrationDrops, 0, 0
    );
    for (Index = 0; Index < PhCount; Index++) {
        Ticks = &Bank->Ticks[Index];
        if (Ticks->CallCount) {
            Duration = &PhDurations[Index];
            Duration->CallCount += Ticks->CallCount;
            Duration->TotalNs += PhNanoseconds(Ticks->TotalTsc,
                                               Status->TscFrequency);
            Max = PhNanoseconds(Ticks->MaxTsc, Status->TscFrequency);
            if (Max > Duration->MaxNs) {
                Duration->MaxNs = Max;
            }
            ZeroMemory(Ticks, sizeof(*Ticks));
        }
    }
    Config = ReadAcquire(&PhControl->Config);
    Status->CounterMode = Config & PH_WIN_MODE_MASK;
    Status->Granularity = !!(Config & PH_WIN_EXIT_BIT);
    PhControl->RetiredBank = Retired;
    PhControl->Status = *Status;
    return PH_TELEMETRY_SUCCESS;
}

static
LONG
PhInitialize(
    VOID
    )
{
    ULONG Index;
    LARGE_INTEGER Start;
    LARGE_INTEGER End;
    LARGE_INTEGER Frequency;
    ULONG64 Tsc;
    PPH_WIN_BANK Bank;
    PPH_WIN_HOOK_STATUS Status;
    PROCESS_MITIGATION_USER_SHADOW_STACK_POLICY Policy = { 0 };
#if PH_HOOK_ARM64
    SYSTEM_INFO Info;

    GetSystemInfo(&Info);
    PhMaxUserAddress = (ULONG64)Info.lpMaximumApplicationAddress;
#else
    if (!IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)) {
        return PH_TELEMETRY_NOT_IMPLEMENTED;
    }
#endif
    GetProcessMitigationPolicy(GetCurrentProcess(),
                               ProcessUserShadowStackPolicy,
                               &Policy,
                               sizeof(Policy));
    PhControl->ShadowStackEnabled = Policy.EnableUserShadowStack;
    if (PhControl->ShadowStackEnabled &&
        (PhControl->Config & PH_WIN_EXIT_BIT)) {
        return PH_TELEMETRY_NOT_IMPLEMENTED;
    }
    Status = &PhControl->Status;
    QueryPerformanceFrequency(&Frequency);
    Status->QpcFrequency = Frequency.QuadPart;
#if PH_HOOK_ARM64
    Status->TscFrequency = (ULONG64)_ReadStatusReg(
        ARM64_SYSREG(3, 3, 14, 0, 0)
    );
#else
    Status->TscFrequency = 0;
#endif
    if (!Status->TscFrequency) {
        QueryPerformanceCounter(&Start);
        Tsc = PhReadTsc();
        Sleep(25);
        Tsc = PhReadTsc() - Tsc;
        QueryPerformanceCounter(&End);
        Status->TscFrequency = (ULONG64)((double)Tsc * Frequency.QuadPart /
                                        (End.QuadPart - Start.QuadPart));
    }
    PhStride = (PhCount + 15) & ~15u;
    PhDurations = (PPH_WIN_FUNCTION_DURATION)(
        (PPH_WIN_HOOK_FUNCTION)(PhControl + 1) + PhCount
    );
    for (Index = 0; Index < 2; Index++) {
        Bank = &PhBanks[Index];
        Bank->Counts = (PULONG)(PhDurations + PhCount) + PhCount * Index;
        Bank->Stripes = VirtualAlloc(NULL, PhStride * sizeof(ULONG) *
                                    (PH_STRIPES + PH_HISTOGRAM_BANKS + 2),
                                    MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        Bank->Ticks = VirtualAlloc(NULL, PhCount * sizeof(*Bank->Ticks),
                                   MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!Bank->Stripes || !Bank->Ticks) {
            return PH_TELEMETRY_NO_MEMORY;
        }
        Bank->Histogram = Bank->Stripes + PhStride * PH_STRIPES;
        Bank->Reduced = Bank->Histogram + PhStride * PH_HISTOGRAM_BANKS;
        Bank->Wraps = Bank->Reduced + PhStride;
    }
    return PhInstallPatches(PhControl);
}

static
VOID
PhFreeBank(
    _Inout_ PPH_WIN_BANK Bank
    )
{
    if (Bank->Stripes) {
        VirtualFree(Bank->Stripes, 0, MEM_RELEASE);
    }
    if (Bank->Ticks) {
        VirtualFree(Bank->Ticks, 0, MEM_RELEASE);
    }
    ZeroMemory(Bank, sizeof(*Bank));
}

static
VOID
PhCleanup(
    VOID
    )
{
    PSLIST_ENTRY Link;

    PhFreePatches();
    PhCollectRegistrations();
    while (PhThreads) {
        Link = PhThreads;
        PhThreads = Link->Next;
        PhReleaseThread(CONTAINING_RECORD(Link, PH_WIN_THREAD, Link));
    }
    PhFreeBank(&PhBanks[0]);
    PhFreeBank(&PhBanks[1]);
}

__declspec(dllexport)
DWORD
WINAPI
PhWinHookAgentAttach(
    _In_ PVOID Parameter
    )
{
    PCPH_WIN_HANDSHAKE Names;
    HANDLE Mapping;
    HANDLE Handles[2];
    HANDLE Reply;
    PVOID Handler;
    DWORD Wait;
    LONG Result;
    MEMORY_BASIC_INFORMATION Region;
    HMODULE Module;
    PPH_WIN_CONTROL Control;
    BOOL Stop;
    ULONG Active;

    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (PCWSTR)PhWinHookAgentAttach, &Module)) {
        return 1;
    }
    if (InterlockedCompareExchange(&PhAttached, 1, 0)) {
        FreeLibraryAndExitThread(Module, 1);
    }
    PhBusy = TRUE;
    PhAgentModule = Module;
    InitializeSListHead(&PhRegistrations);
    Names = Parameter;
    Mapping = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, Names->Mapping);
    Reply = OpenEventW(EVENT_MODIFY_STATE, FALSE, Names->Reply);
    Handles[0] = OpenEventW(SYNCHRONIZE, FALSE, Names->Request);
    Handles[1] = NULL;
    Handler = NULL;
    Result = PH_TELEMETRY_IO_ERROR;
    Control = Mapping ? MapViewOfFile(Mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0) :
                        NULL;
    if (!Control || !Reply || !Handles[0] ||
        !VirtualQuery(Control, &Region, sizeof(Region))) {
        goto End;
    }
    PhCount = Control->Count;
    if (Control->Version != PH_WIN_HOOK_VERSION ||
        Control->TargetPid != GetCurrentProcessId() || !PhCount ||
        PhCount > PH_WIN_MAX_FUNCTIONS ||
        Region.RegionSize < PH_WIN_MAPPING_SIZE(PhCount)) {
        goto End;
    }
    Handles[1] = OpenProcess(SYNCHRONIZE, FALSE, Control->ControllerPid);
    if (!Handles[1]) {
        goto End;
    }
    PhControl = Control;
    Handler = AddVectoredExceptionHandler(1, PhWinHookVehRestore);
    if (!Handler) {
        goto End;
    }
    Result = PhInitialize();
    PhStatus = Control->Status;
    Control->Result = Result;
    SetEvent(Reply);
    if (Result != PH_TELEMETRY_SUCCESS) {
        goto End;
    }

    //
    // Bound the idle wait in ring mode. The controller's process handle is
    // a second stop signal if the client exits without closing the capture.
    //

    Active = 0;
    for (;;) {
        Wait = WaitForMultipleObjects(2, Handles, FALSE, Active ? 0 : 1);
        if (Wait == WAIT_TIMEOUT) {
            if (PhDrain(0)) {
                Active = 256;
            } else if (Active) {
                Active--;
                YieldProcessor();
            }
            continue;
        }
        Stop = Wait != WAIT_OBJECT_0 || Control->Command == PhWinStop;
        if (!Stop) {
            Result = PhRotate();
            if (PhStatus.CounterMode == PH_WIN_COUNTER_RING_SIMD) {
                Active = 256;
            }
        } else {
            InterlockedExchange(&PhHooksEnabled, FALSE);
            //
            // A thread may have exited between stop attempts. Release
            // signaled thread handles before enumerating for suspension.
            //
            PhReapAt = 0;
            PhDrain(0);
            Result = PhRemovePatches() ? PH_TELEMETRY_SUCCESS :
                                          PH_TELEMETRY_IO_ERROR;
        }
        Control->Result = Result;
        if (Wait == WAIT_OBJECT_0) {
            SetEvent(Reply);
        }
        if (Stop && Result == PH_TELEMETRY_SUCCESS) {
            break;
        }
        if (Stop) {
            Sleep(10);
        }
    }

End:
    if (Handler) {
        RemoveVectoredExceptionHandler(Handler);
    }
    PhCleanup();
    if (Control) {
        UnmapViewOfFile(Control);
    }
    if (Mapping) {
        CloseHandle(Mapping);
    }
    if (Reply) {
        CloseHandle(Reply);
    }
    if (Handles[0]) {
        CloseHandle(Handles[0]);
    }
    if (Handles[1]) {
        CloseHandle(Handles[1]);
    }
    FreeLibraryAndExitThread(Module, (DWORD)Result);
}

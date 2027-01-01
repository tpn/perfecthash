/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookTarget.cpp

Abstract:

    Child process for the live hook tests. The parent owns the command pipe.
    Report throughput in completed, return-value-checked iterations per second.

--*/

#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>

#if defined(_M_ARM64) || defined(_M_ARM64EC)
#include <intrin.h>
#define PH_A64 1
#if defined(_M_ARM64EC)
#define PH_ARM_CONTEXT(Context) ((PARM64EC_NT_CONTEXT)(Context))
#else
#define PH_ARM_CONTEXT(Context) (Context)
#endif
#else
#define PH_A64 0
#endif

extern "C" {
    ULONG PhRip(ULONG Value);
    ULONG PhBranch(ULONG Value);
    ULONG PhHot(ULONG Value);
#if PH_A64
    VOID PhTiny(VOID);
    ULONG PhHoldOuter(volatile LONG *Gate);
    ULONG PhHoldCached(volatile LONG *Gate);
    ULONG PhHoldVolatile(volatile LONG *Gate);
    extern BYTE PhHoldOuterEnd, PhHoldCachedEnd, PhHoldVolatileEnd;
    extern BYTE PhWaitGate, PhWaitGateEnd;
#if defined(_M_ARM64EC)
    ULONG PhCallHome(volatile LONG *Gate);
    extern BYTE PhCallHomeEnd, PhHoldHome, PhHoldHomeEnd;
#endif
    ULONG PhExerciseUnwind(VOID);
    extern BYTE PhPushCookie, PhPopCookie, PhPushNoScope, PhPushRetReg;
    extern BYTE PhFragment, PhBalanced;
    ULONG *PhPage(VOID);
    ULONG PhTestFlags(ULONG Value);
    ULONG PhTestBit(ULONG Value);
    VOID PhEcho(VOID);
    VOID PhProbe(PBYTE Buffer);
    extern BYTE PhPageEnd, PhTestBitEnd, PhCondition, PhConditionEnd, PhEchoEnd;
#else
    ULONG PhTiny(VOID);
    ULONG PhStep(VOID);
    ULONG PhResume(const ULONG *Address);
    extern BYTE PhAdjacent, PhNeighbor[];
#endif
    extern ULONG PhDataLabel;
    ULONG PhHandled(const ULONG *Address);
    ULONG PhHold(volatile LONG *Gate);
    extern BYTE PhRipEnd, PhBranchEnd, PhHotEnd, PhTinyEnd, PhHoldEnd;
}

//
// Resume immediately after the faulting load in PhHandled.
// The handler applies to the very first instruction in the function.
//

extern "C"
EXCEPTION_DISPOSITION
PhContinue(
    _In_ PEXCEPTION_RECORD Record,
    _In_ PVOID Frame,
    _Inout_ PCONTEXT Context,
    _In_ PVOID Dispatcher
    )
{
    (void)Frame;
    (void)Dispatcher;
#if PH_A64
    if (Record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        PH_ARM_CONTEXT(Context)->Pc != (ULONG64)PhHandled) {
        return ExceptionContinueSearch;
    }
    PH_ARM_CONTEXT(Context)->Pc += 4;
    PH_ARM_CONTEXT(Context)->X0 = 41;
#else
    if (Record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        Context->Rip != (ULONG64)PhHandled) {
        return ExceptionContinueSearch;
    }
    Context->Rip += 2;
    Context->Rax = 41;
#endif
    return ExceptionContinueExecution;
}

//
// This symbol must be discoverable by raw C++ name only through the PDB.
// Keep real call frames on both sides of the throw.
//

__declspec(noinline)
ULONG
PhPrivateSymbol(
    _In_ ULONG Value
    )
{
    return Value + 31;
}

extern "C" __declspec(dllexport) __declspec(noinline)
ULONG
PhThrowInner(
    _In_ ULONG Value
    ) noexcept(false)
{
    if (Value) {
        throw PhPrivateSymbol(Value);
    }
    return 0;
}

extern "C" __declspec(dllexport) __declspec(noinline)
ULONG
PhThrowOuter(
    _In_ ULONG Value
    ) noexcept(false)
{
    return PhThrowInner(Value) + 1;
}

static
bool
CheckUnwind(
    void
    )
{
    try {
        PhThrowOuter(11);
    } catch (ULONG Value) {
        return Value == 42;
    }
    return false;
}

//
// Time first-chance dispatch and C++ unwinding inside the child so the
// measurement excludes the command pipe. Check every exception payload.
//

static
ULONGLONG
SampleThrows(
    void
    )
{
    const ULONG Count = 128;
    LARGE_INTEGER Frequency;
    LARGE_INTEGER Start;
    LARGE_INTEGER End;
    ULONG Index;

    QueryPerformanceFrequency(&Frequency);
    QueryPerformanceCounter(&Start);
    for (Index = 0; Index < Count; Index++) {
        if (!CheckUnwind()) {
            return 0;
        }
    }
    QueryPerformanceCounter(&End);
    return (ULONGLONG)(1.0e9 * (End.QuadPart - Start.QuadPart) /
                       Frequency.QuadPart / Count);
}

static
void
CheckFunctions(
    _In_ ULONG Value
    )
{
    if (PhRip(Value) != Value + 13 ||
        PhBranch(Value & 1) != ((Value & 1) ? 17u : 19u) ||
#if !PH_A64
        PhTiny() != 0 ||
#endif
        PhHot(Value) != Value + 23) {
        ExitProcess(2);
    }
}

typedef struct alignas(64) _WORKER {
    std::atomic<ULONGLONG> Iterations{0};
    std::thread Thread;
} WORKER, *PWORKER;

static WORKER Workers[8];
static std::atomic<bool> Running{false};
static volatile LONG Gate;
#if PH_A64

static
bool
CheckRegisters(
    _In_ bool Timed
    )
{
    alignas(16) BYTE Buffer[2][544];

    for (ULONG Index = 0; Index < sizeof(Buffer[0]); Index++) {
        Buffer[0][Index] = (BYTE)(Index * 29 + Index / 7);
    }
    memcpy(Buffer[1], Buffer[0], sizeof(Buffer[0]));
    PhProbe(Buffer[0]);
    if (Timed) {
        //
        // The return thunk uses IP0 as the branch target.
        //
        memcpy(Buffer[1] + 128, Buffer[0] + 128, sizeof(ULONG64));
    }
    return !memcmp(Buffer[0], Buffer[1], sizeof(Buffer[0]));
}

#else
static volatile LONG Blocked;
static PVOID Alternate;
static PVOID Original;
static bool Step;

static
VOID
WINAPI
PauseHandler(
    _In_opt_ PVOID Parameter
    )
{
    InterlockedExchange(&Blocked, 1);
    while (InterlockedCompareExchange(&Blocked, 1, 1) == 1) {
        Sleep(1);
    }
    if (Parameter) {
        SwitchToFiber(Original);
    }
}

static
LONG
CALLBACK
ContinueAfterStop(
    _Inout_ PEXCEPTION_POINTERS Exception
    )
{
    PCONTEXT Context = Exception->ContextRecord;
    DWORD Code = Exception->ExceptionRecord->ExceptionCode;

    if (Step && Code == EXCEPTION_SINGLE_STEP) {
        if (Context->Rip == (ULONG64)PhHot) {
            Context->EFlags |= 0x100;
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if (Context->Rip != (ULONG64)PhHot - 5) {
            ExitProcess(6);
        }
        Context->EFlags &= ~0x100;
        PauseHandler(nullptr);
    } else if (!Step && Code == EXCEPTION_ACCESS_VIOLATION) {
        if (Alternate) {
            SwitchToFiber(Alternate);
        } else {
            PauseHandler(nullptr);
        }
        Context->Rcx = (ULONG64)&PhDataLabel;
    } else {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    return EXCEPTION_CONTINUE_EXECUTION;
}

static
void
ResumeAfterFault(
    _In_ bool Fiber
    )
{
    if (Fiber) {
        Original = ConvertThreadToFiber(nullptr);
        Alternate = CreateFiber(0, PauseHandler, Original);
        if (!Original || !Alternate) {
            ExitProcess(7);
        }
    }
    if (Step ? PhStep() != 42 : PhResume(nullptr) != 124) {
        ExitProcess(5);
    }
    if (Fiber) {
        DeleteFiber(Alternate);
        Alternate = nullptr;
        ConvertFiberToThread();
    }
}

#endif

static
void
Run(
    _Inout_ PWORKER Worker
    )
{
    ULONGLONG Count = 0;

    while (Running.load(std::memory_order_relaxed)) {
        CheckFunctions(static_cast<ULONG>(Count++));
        if ((Count & 63) == 0) {
            Worker->Iterations.store(Count, std::memory_order_relaxed);
        }
    }
    Worker->Iterations.store(Count, std::memory_order_relaxed);
}

static
ULONGLONG
Iterations(
    void
    )
{
    ULONGLONG Total = 0;

    for (auto &Worker : Workers) {
        Total += Worker.Iterations.load(std::memory_order_relaxed);
    }
    return Total;
}

static
ULONGLONG
Sample(
    void
    )
{
    LARGE_INTEGER Frequency;
    LARGE_INTEGER Start;
    LARGE_INTEGER End;
    ULONGLONG Before;
    ULONGLONG Delta;

    QueryPerformanceFrequency(&Frequency);
    QueryPerformanceCounter(&Start);
    Before = Iterations();
    Sleep(1000);
    Delta = Iterations() - Before;
    QueryPerformanceCounter(&End);
    return Delta * Frequency.QuadPart / (End.QuadPart - Start.QuadPart);
}

static
void
PauseWorkers(
    void
    )
{
    if (Running.exchange(false)) {
        for (auto &Worker : Workers) {
            Worker.Thread.join();
        }
    }
}

static
void
Hold(
    void
    )
{
    if (PhHold(&Gate) != 29) {
        ExitProcess(3);
    }
}

static
void
ReportFunction(
    _In_ ULONG_PTR Entry,
    _In_ ULONG_PTR End
    )
{
    DWORD64 Base;
    PRUNTIME_FUNCTION Function;

    if (!End) {
        Function = RtlLookupFunctionEntry(Entry, &Base, nullptr);
        if (!Function || Entry != Base + Function->BeginAddress) {
            ExitProcess(4);
        }
#if PH_A64
        ULONG Data = ((PULONG)Function)[1];
        ULONG Length = (Data & 3) ? ((Data >> 2) & 0x7ff) :
                                    (*(PULONG)(Base + Data) & 0x3ffff);
        End = Entry + Length * 4;
#else
        End = Base + Function->EndAddress;
#endif
    }
    printf(" %llx %llu", Entry, End - Entry);
}

#if !PH_A64
//
// Give one unrelated leaf a private page of valid, empty unwind data.
// The index builder must leave its guard intact. Change only this test
// process's copy of the record, before attach and after detach.
//

static
bool
GuardUnwind(
    bool Enable
    )
{
    alignas(4096) static BYTE Page[4096] = { 1 };
    static DWORD Saved;
    PRUNTIME_FUNCTION Function;
    ULONG64 Base;
    MEMORY_BASIC_INFORMATION Region;
    DWORD Old;
    DWORD Ignored;

    Function = RtlLookupFunctionEntry((ULONG64)PhResume, &Base, nullptr);
    if (!Function || Base + Function->BeginAddress != (ULONG64)PhResume) {
        return false;
    }
    if (!Enable && (!VirtualQuery(Page, &Region, sizeof(Region)) ||
                    !(Region.Protect & PAGE_GUARD))) {
        return false;
    }
    if (!VirtualProtect(Page, sizeof(Page),
                        Enable ? PAGE_READWRITE | PAGE_GUARD : PAGE_READWRITE,
                        &Ignored) ||
        !VirtualProtect(Function, sizeof(*Function), PAGE_READWRITE, &Old)) {
        return false;
    }
    if (Enable) {
        Saved = Function->UnwindData;
        Function->UnwindData = (DWORD)((ULONG64)Page - Base);
    } else {
        Function->UnwindData = Saved;
    }
    return VirtualProtect(Function, sizeof(*Function), Old, &Ignored) != FALSE;
}
#endif

int
main(
    void
    )
{
    std::thread Held;
#if PH_A64
    //
    // The entry is only instruction-aligned. Read individual A64 words
    // so the linker never needs a scaled 64-bit load from this symbol.
    //

    const volatile ULONG *Landing = (const volatile ULONG *)PhHot;
    ULONG OriginalLanding[2] = { Landing[0], Landing[1] };
#else
    PVOID Handler = nullptr;
    PRUNTIME_FUNCTION Table = nullptr;
    DWORD Protection = 0;
    const BYTE *Landing = (const BYTE *)((ULONG_PTR)PhHot - 5);
    BYTE OriginalLanding[7];
#endif
    PROCESS_MITIGATION_USER_SHADOW_STACK_POLICY Policy = { 0 };
    char Command[32];
    const char *Reply;

#if !PH_A64
    memcpy(OriginalLanding, Landing, sizeof(OriginalLanding));
#endif
    printf("%llx", reinterpret_cast<ULONG_PTR>(GetModuleHandleW(nullptr)));
    ReportFunction((ULONG_PTR)PhRip, (ULONG_PTR)&PhRipEnd);
    ReportFunction((ULONG_PTR)PhBranch, (ULONG_PTR)&PhBranchEnd);
    ReportFunction((ULONG_PTR)PhHot, (ULONG_PTR)&PhHotEnd);
    ReportFunction((ULONG_PTR)PhTiny, (ULONG_PTR)&PhTinyEnd);
    ReportFunction((ULONG_PTR)PhThrowOuter, 0);
    ReportFunction((ULONG_PTR)PhThrowInner, 0);
    ReportFunction((ULONG_PTR)PhHold, (ULONG_PTR)&PhHoldEnd);
    putchar('\n');
    fflush(stdout);

    while (fgets(Command, sizeof(Command), stdin)) {
        Command[strcspn(Command, "\r\n")] = 0;
        Reply = "ok";
        if (!strcmp(Command, "once")) {
            CheckFunctions(0);
        } else if (!strcmp(Command, "run") && !Running.exchange(true)) {
            for (auto &Worker : Workers) {
                Worker.Iterations.store(0, std::memory_order_relaxed);
                Worker.Thread = std::thread(Run, &Worker);
            }
        } else if (!strcmp(Command, "sample") && Running) {
            printf("%llu\n", Sample());
            Reply = nullptr;
        } else if (!strcmp(Command, "pause")) {
            PauseWorkers();
        } else if (!strcmp(Command, "total") && !Running) {
            printf("%llu\n", Iterations());
            Reply = nullptr;
        } else if (!strcmp(Command, "cet")) {
            GetProcessMitigationPolicy(GetCurrentProcess(),
                                       ProcessUserShadowStackPolicy,
                                       &Policy, sizeof(Policy));
            Reply = Policy.EnableUserShadowStack ? "1" : "0";
        } else if (!strcmp(Command, "label")) {
            printf("%llx\n", (ULONG_PTR)&PhDataLabel);
            Reply = nullptr;
#if PH_A64
        } else if (!strcmp(Command, "frequency")) {
            printf("%llu\n", (ULONG64)_ReadStatusReg(ARM64_SYSREG(3, 3, 14, 0, 0)));
            Reply = nullptr;
        } else if (!strcmp(Command, "outer")) {
            ReportFunction((ULONG_PTR)PhHoldOuter, (ULONG_PTR)&PhHoldOuterEnd);
            putchar('\n');
            Reply = nullptr;
        } else if (!strcmp(Command, "wait-sites")) {
            ReportFunction((ULONG_PTR)PhHoldCached,
                           (ULONG_PTR)&PhHoldCachedEnd);
            ReportFunction((ULONG_PTR)&PhWaitGate, (ULONG_PTR)&PhWaitGateEnd);
            ReportFunction((ULONG_PTR)PhHoldVolatile,
                           (ULONG_PTR)&PhHoldVolatileEnd);
#if defined(_M_ARM64EC)
            ReportFunction((ULONG_PTR)&PhHoldHome, (ULONG_PTR)&PhHoldHomeEnd);
            ReportFunction((ULONG_PTR)PhCallHome, (ULONG_PTR)&PhCallHomeEnd);
#endif
            putchar('\n');
            Reply = nullptr;
        } else if ((!strcmp(Command, "nested") ||
                    !strcmp(Command, "volatile") ||
#if defined(_M_ARM64EC)
                    !strcmp(Command, "home") ||
#endif
                    !strcmp(Command, "cached")) && !Held.joinable()) {
            InterlockedExchange(&Gate, 0);
            Held = std::thread([](char Mode) {
                ULONG Value;

                if (Mode == 'c') {
                    Value = PhHoldCached(&Gate);
                } else if (Mode == 'v') {
                    Value = PhHoldVolatile(&Gate);
#if defined(_M_ARM64EC)
                } else if (Mode == 'h') {
                    Value = PhCallHome(&Gate);
#endif
                } else {
                    Value = PhHoldOuter(&Gate);
                }
                if (Value != 29) {
                    ExitProcess(8);
                }
            }, Command[0]);
            while (!InterlockedCompareExchange(&Gate, 1, 1)) {
                Sleep(1);
            }
            Reply = "held";
        } else if (!strcmp(Command, "unwind-sites")) {
            ReportFunction((ULONG_PTR)&PhPushCookie, 0);
            ReportFunction((ULONG_PTR)&PhPopCookie, 0);
            ReportFunction((ULONG_PTR)&PhPushNoScope, 0);
            ReportFunction((ULONG_PTR)&PhPushRetReg, 0);
            ReportFunction((ULONG_PTR)&PhFragment, 0);
            ReportFunction((ULONG_PTR)&PhBalanced, 0);
            putchar('\n');
            Reply = nullptr;
        } else if (!strcmp(Command, "unwind")) {
            Reply = PhExerciseUnwind() == 42 ? "ok" : "failed";
        } else if (!strcmp(Command, "extra")) {
            ReportFunction((ULONG_PTR)PhPage, (ULONG_PTR)&PhPageEnd);
            ReportFunction((ULONG_PTR)PhTestBit, (ULONG_PTR)&PhTestBitEnd);
            ReportFunction((ULONG_PTR)&PhCondition, (ULONG_PTR)&PhConditionEnd);
            ReportFunction((ULONG_PTR)PhEcho, (ULONG_PTR)&PhEchoEnd);
            putchar('\n');
            Reply = nullptr;
        } else if (!strcmp(Command, "probe") || !strcmp(Command, "timed")) {
            if (PhPage() != &PhDataLabel || PhTestBit(0) || !PhTestBit(4) ||
                !PhTestFlags(2) || PhTestFlags(1) ||
                !CheckRegisters(!strcmp(Command, "timed"))) {
                Reply = "failed";
            }
#else
        } else if (!strcmp(Command, "guard-table")) {
            ULONG64 Base;

            Table = RtlLookupFunctionEntry((ULONG64)PhHot - 6, &Base, nullptr);
            if (!Table || !VirtualProtect(Table, sizeof(*Table),
                                          PAGE_READONLY | PAGE_GUARD,
                                          &Protection)) {
                Reply = "failed";
            }
        } else if (!strcmp(Command, "restore-table")) {
            MEMORY_BASIC_INFORMATION Region;
            DWORD Ignored;

            if (!Table || !VirtualQuery(Table, &Region, sizeof(Region)) ||
                !(Region.Protect & PAGE_GUARD) ||
                !VirtualProtect(Table, sizeof(*Table), Protection, &Ignored)) {
                Reply = "failed";
            }
        } else if (!strcmp(Command, "guard")) {
            Reply = GuardUnwind(true) ? "guarded" : "failed";
        } else if (!strcmp(Command, "unguard")) {
            Reply = GuardUnwind(false) ? "intact" : "failed";
        } else if (!strcmp(Command, "adjacent")) {
            printf("%llx 3\n", (ULONG_PTR)&PhAdjacent);
            Reply = nullptr;
        } else if (!strcmp(Command, "neighbor")) {
            Reply = PhNeighbor[1] == 0x90 ? "intact" : "changed";
        } else if (!strcmp(Command, "resume-site")) {
            ReportFunction((ULONG_PTR)PhResume, 0);
            putchar('\n');
            Reply = nullptr;
        } else if (!strcmp(Command, "step-site")) {
            ReportFunction((ULONG_PTR)PhHot, (ULONG_PTR)&PhHotEnd);
            putchar('\n');
            Reply = nullptr;
        } else if ((!strcmp(Command, "block") ||
                    !strcmp(Command, "fiber") ||
                    !strcmp(Command, "step")) && !Held.joinable() && !Handler) {
            Step = !strcmp(Command, "step");
            InterlockedExchange(&Blocked, 0);
            Handler = AddVectoredExceptionHandler(0, ContinueAfterStop);
            if (!Handler) {
                Reply = "failed";
            } else {
                bool Fiber = !strcmp(Command, "fiber");

                Held = std::thread(ResumeAfterFault, Fiber);
                while (!InterlockedCompareExchange(&Blocked, 1, 1)) {
                    Sleep(1);
                }
                Reply = "blocked";
            }
        } else if (!strcmp(Command, "unblock") && Handler && Held.joinable()) {
            InterlockedExchange(&Blocked, 2);
            Held.join();
            Reply = RemoveVectoredExceptionHandler(Handler) ?
                    "resumed" : "failed";
            Handler = nullptr;
        } else if (!strcmp(Command, "release") && Handler) {
            Reply = "error";
#endif
        } else if (!strcmp(Command, "handler")) {
            ReportFunction((ULONG_PTR)PhHandled, 0);
            putchar('\n');
            Reply = nullptr;
        } else if (!strcmp(Command, "fault")) {
            Reply = PhHandled(nullptr) == 42 ? "handled" : "failed";
        } else if (!strcmp(Command, "landing")) {
#if PH_A64
            ULONG First = Landing[0];
            ULONG Second = Landing[1];

            if (First == OriginalLanding[0] && Second == OriginalLanding[1]) {
                Reply = "original";
            } else if (First == 0xd503245f &&
                       (Second & 0xfc000000) == 0x14000000) {
#else
            if (!memcmp(Landing, OriginalLanding, sizeof(OriginalLanding))) {
                Reply = "original";
            } else if (Landing[0] == 0xe9 && Landing[5] == 0xeb &&
                       Landing[6] == 0xf9) {
#endif
                Reply = "patched";
            } else {
                Reply = "other";
            }
        } else if (!strcmp(Command, "throw")) {
            Reply = CheckUnwind() ? "caught" : "failed";
        } else if (!strcmp(Command, "throw-ns")) {
            printf("%llu\n", SampleThrows());
            Reply = nullptr;
        } else if (!strcmp(Command, "hold") && !Held.joinable()) {
            InterlockedExchange(&Gate, 0);
            Held = std::thread(Hold);
            while (!InterlockedCompareExchange(&Gate, 1, 1)) {
                Sleep(1);
            }
            Reply = "held";
        } else if (!strcmp(Command, "release") && Held.joinable()) {
            InterlockedExchange(&Gate, 2);
            Held.join();
            Reply = "released";
        } else if (!strcmp(Command, "quit")) {
            break;
        } else {
            Reply = "error";
        }
        if (Reply) {
            puts(Reply);
        }
        fflush(stdout);
    }

    PauseWorkers();
    if (Held.joinable()) {
#if !PH_A64
        InterlockedExchange(&Blocked, 2);
#endif
        InterlockedExchange(&Gate, 2);
        Held.join();
    }
#if !PH_A64
    if (Handler && !RemoveVectoredExceptionHandler(Handler)) {
        return 1;
    }
#endif
    puts("bye");
    fflush(stdout);
    return 0;
}

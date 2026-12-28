/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookTarget.cpp

Abstract:

    Child process for the live x64 tests. The parent owns the command pipe.
    Report throughput in completed, return-value-checked iterations per second.

--*/

#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>

extern "C" {
    ULONG PhRip(ULONG Value);
    ULONG PhBranch(ULONG Value);
    ULONG PhHot(ULONG Value);
    ULONG PhTiny(VOID);
    ULONG PhStep(VOID);
    ULONG PhResume(const ULONG *Address);
    extern BYTE PhAdjacent, PhNeighbor[];
    extern ULONG PhDataLabel;
    ULONG PhHandled(const ULONG *Address);
    ULONG PhHold(volatile LONG *Gate);
    extern BYTE PhRipEnd, PhBranchEnd, PhHotEnd, PhTinyEnd, PhHoldEnd;
}

//
// Resume immediately after the two-byte faulting load in PhHandled.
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
    if (Record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        Context->Rip != (ULONG64)PhHandled) {
        return ExceptionContinueSearch;
    }
    Context->Rip += 2;
    Context->Rax = 41;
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

static
void
CheckFunctions(
    _In_ ULONG Value
    )
{
    if (PhRip(Value) != Value + 13 ||
        PhBranch(Value & 1) != ((Value & 1) ? 17u : 19u) ||
        PhHot(Value) != Value + 23 ||
        PhTiny() != 0) {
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
        End = Base + Function->EndAddress;
    }
    printf(" %llx %llu", Entry, End - Entry);
}

int
main(
    void
    )
{
    std::thread Held;
    PVOID Handler = nullptr;
    PROCESS_MITIGATION_USER_SHADOW_STACK_POLICY Policy = { 0 };
    char Command[32];
    const char *Reply;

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
        } else if (!strcmp(Command, "block") ||
                   !strcmp(Command, "fiber") ||
                   !strcmp(Command, "step")) {
            Step = !strcmp(Command, "step");
            InterlockedExchange(&Blocked, 0);
            Handler = AddVectoredExceptionHandler(0, ContinueAfterStop);
            Held = std::thread(ResumeAfterFault, !strcmp(Command, "fiber"));
            while (!InterlockedCompareExchange(&Blocked, 1, 1)) {
                Sleep(1);
            }
            Reply = "blocked";
        } else if (!strcmp(Command, "unblock")) {
            InterlockedExchange(&Blocked, 2);
            Held.join();
            RemoveVectoredExceptionHandler(Handler);
            Reply = "resumed";
        } else if (!strcmp(Command, "handler")) {
            ReportFunction((ULONG_PTR)PhHandled, 0);
            putchar('\n');
            Reply = nullptr;
        } else if (!strcmp(Command, "fault")) {
            Reply = PhHandled(nullptr) == 42 ? "handled" : "failed";
        } else if (!strcmp(Command, "throw")) {
            Reply = CheckUnwind() ? "caught" : "failed";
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
        InterlockedExchange(&Blocked, 2);
        InterlockedExchange(&Gate, 2);
        Held.join();
    }
    puts("bye");
    fflush(stdout);
    return 0;
}

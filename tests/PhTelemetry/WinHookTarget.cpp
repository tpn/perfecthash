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
        InterlockedExchange(&Gate, 2);
        Held.join();
    }
    puts("bye");
    fflush(stdout);
    return 0;
}

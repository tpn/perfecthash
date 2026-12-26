/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    FunctionHookTests.c

Abstract:

    Exercise the Windows x64 entry and exit hooks with an instrumented
    function and with controlled call sites. Verify the compiled table
    lookup and counter routines on the same set of keys.

--*/

#ifdef FUNCTION_HOOK_FIXTURE

//
// Compile this translation unit with /Gh /GH. Keep the two public headers
// in separate translation units as in a generated callback DLL.
//

//
// Match the inline and Spectre warning settings in PerfectHash.h.
//

#pragma warning(disable: 4710 4711 5045)
#pragma warning(push)
#pragma warning(disable: 4255 4668 4820)
#include <Windows.h>
#pragma warning(pop)

typedef ULONG CPHINDEX;
typedef ULONG CPHKEY;
typedef ULONG CPHDKEY;
typedef ULONG CPHVALUE;

#include <PerfectHash/CompiledPerfectHash.h>

#define CPH_TABLENAME Fixture
#define CPH_TABLENAME_UPPER FIXTURE
#define CPH_HAS_KEYS 1
#define CPH_VALUE_SIZE_IN_BYTES 4
#define FIXTURE_NUMBER_OF_KEYS 9
#define FIXTURE_DOWNSIZE_KEY(Key) (Key)
#define FIXTURE_SEED1 0x2265b1f5u
#define FIXTURE_SEED2 0x91b7584bu
#define FIXTURE_SEED3_BYTE1 28
#define FIXTURE_SEED3_BYTE2 28
#define FIXTURE_SEED3_BYTE3 26
#define FIXTURE_INDEX_MASK 15

#include <PerfectHash/CompiledPerfectHashMacroGlue.h>

static const CPHKEY KEYS[NUMBER_OF_KEYS] = {
    1, 11, 22, 33, 44, 45, 0x7fffffffu, 0x80000000u, 0xffffffffu
};

static const ULONG TABLE_DATA[16] = {
    0, 0, 11, 0, 0, 0, 6, 1, 0, 5, 0, 2, 13, 3, 4, 2
};

static CPHVALUE TABLE_VALUES[16];

DEFINE_TABLE_ROUTINES();
#include <CompiledPerfectHashTable/CompiledPerfectHashTableRoutinesPre.c>
#define DECLARE_INDEX_IACA_ROUTINE() \
    EXPAND_INDEX_IACA_ROUTINE_HEADER(CPH_TABLENAME)
#include <CompiledPerfectHashTable/CompiledPerfectHashTableChm01IndexXorShiftMultiplyRXAnd.c>
#include <CompiledPerfectHashTable/CompiledPerfectHashTableRoutines.c>

#else

#include <PerfectHash/FunctionHook.h>
#pragma warning(push)
#pragma warning(disable: 4255 4668 4820)
#include <immintrin.h>
#pragma warning(pop)

#endif

#include <stdio.h>
#include <string.h>

#define CHECK(Condition)                                          \
    if (!(Condition)) {                                           \
        fprintf(stderr, "Line %d: %s failed\n", __LINE__,         \
                #Condition);                                      \
        return FALSE;                                             \
    }

#ifdef FUNCTION_HOOK_FIXTURE

static volatile ULONG Calls;

__declspec(noinline)
VOID
InstrumentedFunction(
    VOID
    )
{
    Calls++;
}

static
DWORD
WINAPI
IncrementOnThread(
    _In_opt_ PVOID Parameter
    )
{
    UNREFERENCED_PARAMETER(Parameter);
    return CompiledPerfectHash_Fixture_IncrementLinear(KEYS[0]);
}

BOOLEAN
TestCompiledTable(
    VOID
    )
{
    static const PCOMPILED_PERFECT_HASH_TABLE_INTERLOCKED_INCREMENT
        IncrementRoutines[] = {
            CompiledPerfectHash_Fixture_InterlockedIncrement,
            CompiledPerfectHash_Fixture_InterlockedIncrementBsearch,
            CompiledPerfectHash_Fixture_InterlockedIncrementBsearchBranchless,
            CompiledPerfectHash_Fixture_InterlockedIncrementLinear,
            CompiledPerfectHash_Fixture_Increment,
            CompiledPerfectHash_Fixture_IncrementBsearch,
            CompiledPerfectHash_Fixture_IncrementBsearchBranchless,
            CompiledPerfectHash_Fixture_IncrementLinear
        };

    __declspec(align(64)) static BYTE Rows[2][128];
    CPHINDEX Index;
    CPHKEY Key;
    ULONG Routine;
    HANDLE Thread;
    DWORD Result;

    for (Index = 0; Index < NUMBER_OF_KEYS; Index++) {
        Key = KEYS[Index];
        CHECK(INDEX_ROUTINE(Key) == Index);
        CHECK(INDEX_BSEARCH_ROUTINE(Key) == Index);
        CHECK(CompiledPerfectHash_Fixture_IndexBsearchBranchless(Key) == Index);
        CHECK(CompiledPerfectHash_Fixture_IndexLinear(Key) == Index);
        for (Routine = 0; Routine < ARRAYSIZE(IncrementRoutines); Routine++) {
            CHECK(IncrementRoutines[Routine](Key) == Routine + 1);
            CHECK(TABLE_VALUES[Index] == Routine + 1);
        }
    }

    CHECK(INDEX_BSEARCH_ROUTINE(0) == MAXDWORD);
    CHECK(CompiledPerfectHash_Fixture_IndexBsearchBranchless(0) == MAXDWORD);
    CHECK(CompiledPerfectHash_Fixture_IndexLinear(0) == MAXDWORD);
    CHECK(CompiledPerfectHash_Fixture_InterlockedIncrementBsearch(0) == 0);
    CHECK(CompiledPerfectHash_Fixture_IncrementBsearchBranchless(0) == 0);
    CHECK(CompiledPerfectHash_Fixture_IncrementLinear(0) == 0);

    //
    // The two threads must each start with zero, leaving the shared
    // counter unchanged while per-thread counting is enabled.
    //

    CHECK(CompiledPerfectHash_Fixture_ConfigureThreadCounters(Rows, 128, 2));
    CHECK(CompiledPerfectHash_Fixture_Increment(KEYS[0]) == 1);
    Thread = CreateThread(NULL, 0, IncrementOnThread, NULL, 0, NULL);
    CHECK(Thread != NULL);
    CHECK(WaitForSingleObject(Thread, INFINITE) == WAIT_OBJECT_0);
    CHECK(GetExitCodeThread(Thread, &Result));
    CHECK(CloseHandle(Thread));
    CHECK(Result == 1);
    CHECK(CompiledPerfectHash_Fixture_IncrementBsearch(KEYS[0]) == 2);
    CHECK(TABLE_VALUES[0] == ARRAYSIZE(IncrementRoutines));
    CHECK(CompiledPerfectHash_Fixture_ConfigureThreadCounters(NULL, 0, 0));
    return TRUE;
}

#else

extern VOID InstrumentedFunction(VOID);
extern BOOLEAN TestCompiledTable(VOID);

typedef struct _CAPTURE {
    ULONG_PTR Rip;
    ULONG_PTR Stack;
    ULONG_PTR Calls;
} CAPTURE, *PCAPTURE;

typedef union _PROBE_CODE {
    PBYTE Address;
    PFUNCTION_ENTRY_CALLBACK Callback;
    BOOLEAN (*Invoke)(
        _In_reads_opt_(6) const __m256i *Input,
        _Out_writes_opt_(6) __m256i *Output,
        _In_ P_PENTER Target,
        _In_ ULONG_PTR StackSize
        );
} PROBE_CODE, *PPROBE_CODE;

//
// MSVC x64 has no inline assembler. Keep all six YMM registers live across
// the call, without giving the compiler a chance to spill or zero them.
// A null input/output pair skips AVX instructions on older processors.
// StackSize selects an ordinary call or a hook before a function prologue.
//

#define CALL_OFFSET 0x34
#define SSE_CALLBACK_OFFSET 0x70
#define GPR_CALLBACK_OFFSET 0x82

static const BYTE Code[] = {
    0x56, 0x57,                             // push rsi, push rdi
    0x48, 0x89, 0xd6,                       // mov rsi, rdx
    0x4c, 0x89, 0xcf,                       // mov rdi, r9
    0x48, 0x29, 0xfc,                       // sub rsp, rdi
    0x48, 0x85, 0xc9, 0x74, 0x23,           // test rcx, rcx / jz Call
    0xc5, 0xfe, 0x6f, 0x01,                 // vmovdqu ymm0, [rcx]
    0xc5, 0xfe, 0x6f, 0x49, 0x20,           // vmovdqu ymm1, [rcx+32]
    0xc5, 0xfe, 0x6f, 0x51, 0x40,           // vmovdqu ymm2, [rcx+64]
    0xc5, 0xfe, 0x6f, 0x59, 0x60,           // vmovdqu ymm3, [rcx+96]
    0xc5, 0xfe, 0x6f, 0xa1, 0x80, 0, 0, 0,  // vmovdqu ymm4, [rcx+128]
    0xc5, 0xfe, 0x6f, 0xa9, 0xa0, 0, 0, 0,  // vmovdqu ymm5, [rcx+160]
    0xf9,                                   // Call: stc
    0xe8, 0x34, 0, 0, 0,                    // call Thunk
    0x0f, 0x92, 0xc0,                       // setc al
    0x48, 0x01, 0xfc,                       // add rsp, rdi
    0x48, 0x85, 0xf6, 0x74, 0x26,           // test rsi, rsi / jz Done
    0xc5, 0xfe, 0x7f, 0x06,                 // vmovdqu [rsi], ymm0
    0xc5, 0xfe, 0x7f, 0x4e, 0x20,           // vmovdqu [rsi+32], ymm1
    0xc5, 0xfe, 0x7f, 0x56, 0x40,           // vmovdqu [rsi+64], ymm2
    0xc5, 0xfe, 0x7f, 0x5e, 0x60,           // vmovdqu [rsi+96], ymm3
    0xc5, 0xfe, 0x7f, 0xa6, 0x80, 0, 0, 0,  // vmovdqu [rsi+128], ymm4
    0xc5, 0xfe, 0x7f, 0xae, 0xa0, 0, 0, 0,  // vmovdqu [rsi+160], ymm5
    0xc5, 0xf8, 0x77,                       // vzeroupper
    0x5f, 0x5e, 0xc3,                       // Done: pop rdi, pop rsi, ret
    0x41, 0xff, 0xe0,                       // Thunk: jmp r8

    //
    // The SSE callback clears all six low halves before falling through
    // to the integer callback. Both clobber all volatile GPRs.
    //

    0x0f, 0x57, 0xc0, 0x0f, 0x57, 0xc9,     // xorps xmm0, xmm0 / xmm1
    0x0f, 0x57, 0xd2, 0x0f, 0x57, 0xdb,     // xorps xmm2, xmm2 / xmm3
    0x0f, 0x57, 0xe4, 0x0f, 0x57, 0xed,     // xorps xmm4, xmm4 / xmm5
    0x48, 0x89, 0x0a,                       // mov [rdx], rcx
    0x48, 0x89, 0x62, 8,                    // mov [rdx+8], rsp
    0x48, 0xff, 0x42, 16,                   // inc qword ptr [rdx+16]
    0x31, 0xc0, 0x31, 0xc9, 0x31, 0xd2,     // xor eax, ecx, edx with self
    0x45, 0x31, 0xc0, 0x45, 0x31, 0xc9,     // xor r8d, r9d with self
    0x45, 0x31, 0xd2, 0x45, 0x31, 0xdb,     // xor r10d, r11d with self
    0xc3                                    // ret
};

static
BOOLEAN
InvokeAndCheck(
    _In_ PROBE_CODE Probe,
    _In_ P_PENTER Target,
    _In_ ULONG StackSize
    )
{
    __m256i Input[6];
    __m256i Output[6];
    ULONG Index;
    BOOLEAN Carry;

    if (!IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)) {
        Carry = Probe.Invoke(NULL, NULL, Target, StackSize);
        return (Target == InstrumentedFunction || Carry);
    }

    for (Index = 0; Index < sizeof(Input); Index++) {
        ((PBYTE)Input)[Index] = (BYTE)(Index + 1);
    }
    ZeroMemory(Output, sizeof(Output));
    Carry = Probe.Invoke(Input, Output, Target, StackSize);

    //
    // A direct hook must preserve live condition codes. The compiler's
    // instrumented function can change them in its own body.
    //

    CHECK(Target == InstrumentedFunction || Carry);
    CHECK(memcmp(Input, Output, sizeof(Input)) == 0);
    return TRUE;
}

static
BOOLEAN
TestHook(
    _In_ PROBE_CODE Probe,
    _In_ P_PENTER Hook,
    _In_ PFUNCTION_ENTRY_CALLBACK Callback,
    _In_ PSET_FUNCTION_ENTRY_CALLBACK Set,
    _In_ PGET_FUNCTION_ENTRY_CALLBACK Get,
    _In_ PCLEAR_FUNCTION_ENTRY_CALLBACK Clear,
    _In_ PIS_FUNCTION_ENTRY_CALLBACK_ENABLED Enabled
    )
{
    CAPTURE Capture = { 0 };
    PFUNCTION_ENTRY_CALLBACK Saved;
    PVOID Context;
    PVOID Base;
    ULONG Size;
    ULONG Ignore;
    ULONG StackSize;

    CHECK(!Enabled());
    Set(Callback, &Capture, Probe.Address, CALL_OFFSET + 1, 0);
    CHECK(Enabled());
    Get(&Saved, &Context, &Base, &Size, &Ignore);
    CHECK(Saved == Callback && Context == &Capture);
    CHECK(Base == Probe.Address && Size == CALL_OFFSET + 1 && Ignore == 0);

    for (StackSize = 32; StackSize <= 40; StackSize += 8) {
        Capture.Calls = 0;
        CHECK(InvokeAndCheck(Probe, Hook, StackSize));
        CHECK(Capture.Calls == 1 && Capture.Rip == CALL_OFFSET);
        CHECK((Capture.Stack & 15) == 8);
    }

    //
    // A valid high-bit RVA must not be sign-extended into the callback.
    //

    if ((ULONG_PTR)Probe.Address > MAXDWORD) {
        Base = (PVOID)((ULONG_PTR)Probe.Address - 0x80000000u);
        Set(Callback, &Capture, Base, MAXDWORD, 0);
        Capture.Calls = 0;
        CHECK(Probe.Invoke(NULL, NULL, Hook, 40));
        CHECK(Capture.Calls == 1 && Capture.Rip == 0x80000000u + CALL_OFFSET);
    }

    Capture.Calls = 0;
    Set(Callback, &Capture, Probe.Address, sizeof(Code), CALL_OFFSET);
    CHECK(Probe.Invoke(NULL, NULL, Hook, 40));
    Set(Callback, &Capture, Probe.Address, CALL_OFFSET, 0);
    CHECK(Probe.Invoke(NULL, NULL, Hook, 40));
    Set(Callback, &Capture, Probe.Address + CALL_OFFSET + 1, sizeof(Code), 0);
    CHECK(Probe.Invoke(NULL, NULL, Hook, 40));
    CHECK(Capture.Calls == 0);

    Clear(&Saved, &Context, &Base, &Size, &Ignore);
    CHECK(!Enabled() && Saved == Callback && Context == &Capture);
    CHECK(Base == Probe.Address + CALL_OFFSET + 1);
    CHECK(Size == sizeof(Code) && Ignore == 0);
    CHECK(Probe.Invoke(NULL, NULL, Hook, 40));
    CHECK(Capture.Calls == 0);
    return TRUE;
}

static
VOID
NTAPI
HoldEntryCallback(
    _In_ PVOID ReturnRip,
    _In_ PVOID Context
    )
{
    UNREFERENCED_PARAMETER(ReturnRip);

    if (SetEvent(Context)) {
        while (IsFunctionEntryCallbackEnabled()) {
            YieldProcessor();
        }
        SetEvent(Context);
    }
}

static
DWORD
WINAPI
EnterOnThread(
    _In_opt_ PVOID Parameter
    )
{
    UNREFERENCED_PARAMETER(Parameter);
    InstrumentedFunction();
    return 0;
}

static
BOOLEAN
TestClearWhileActive(
    _In_ PVOID Image,
    _In_ ULONG Size
    )
{
    HANDLE Handles[2];
    DWORD Entered;
    DWORD Completed;

    //
    // Consume the first auto-reset signal before disabling the callback.
    // Also wait on the worker so a missing /Gh call fails without hanging.
    // The second signal must already be visible before joining the worker.
    //

    Handles[0] = CreateEventW(NULL, FALSE, FALSE, NULL);
    CHECK(Handles[0] != NULL);
    SetFunctionEntryCallback(HoldEntryCallback, Handles[0], Image, Size, 0);
    Handles[1] = CreateThread(NULL, 0, EnterOnThread, NULL, 0, NULL);
    if (!Handles[1]) {
        ClearFunctionEntryCallback(NULL, NULL, NULL, NULL, NULL);
        CloseHandle(Handles[0]);
        return FALSE;
    }

    Entered = WaitForMultipleObjects(2, Handles, FALSE, INFINITE);
    ClearFunctionEntryCallback(NULL, NULL, NULL, NULL, NULL);
    Completed = WaitForSingleObject(Handles[0], 0);
    CHECK(WaitForSingleObject(Handles[1], INFINITE) == WAIT_OBJECT_0);
    CHECK(CloseHandle(Handles[1]));
    CHECK(CloseHandle(Handles[0]));
    CHECK(Entered == WAIT_OBJECT_0 && Completed == WAIT_OBJECT_0);
    return TRUE;
}

static
BOOLEAN
TestHooks(
    _In_ PROBE_CODE Probe,
    _In_ BOOLEAN SaveXmm
    )
{
    static const P_PENTER EntryHooks[] = {
        _penter, _penter_fast, _penter_gpr
    };
    static const P_PENTER ExitHooks[] = {
        _pexit, _pexit_fast
    };
    CAPTURE Entry = { 0 };
    CAPTURE Exit = { 0 };
    PROBE_CODE Callback;
    PBYTE Image;
    PIMAGE_NT_HEADERS Headers;
    ULONG Size;
    ULONG Index;

    SetFunctionHookSaveXmm(SaveXmm);
    Callback.Address = Probe.Address + (SaveXmm ? SSE_CALLBACK_OFFSET :
                                                 GPR_CALLBACK_OFFSET);
    for (Index = 0; Index < ARRAYSIZE(EntryHooks); Index++) {
        if (EntryHooks[Index] == _penter_gpr && SaveXmm) {
            continue;
        }
        CHECK(TestHook(Probe, EntryHooks[Index], Callback.Callback,
                       SetFunctionEntryCallback, GetFunctionEntryCallback,
                       ClearFunctionEntryCallback,
                       IsFunctionEntryCallbackEnabled));
    }
    for (Index = 0; Index < ARRAYSIZE(ExitHooks); Index++) {
        CHECK(TestHook(Probe, ExitHooks[Index], Callback.Callback,
                       SetFunctionExitCallback, GetFunctionExitCallback,
                       ClearFunctionExitCallback,
                       IsFunctionExitCallbackEnabled));
    }

    //
    // Exercise the compiler's actual /Gh and /GH call sites together.
    //

    Image = (PBYTE)GetModuleHandleW(NULL);
    CHECK(Image != NULL);
    Headers = (PIMAGE_NT_HEADERS)(Image + ((PIMAGE_DOS_HEADER)Image)->e_lfanew);
    Size = Headers->OptionalHeader.SizeOfImage;
    SetFunctionEntryCallback(Callback.Callback, &Entry, Image, Size, 0);
    SetFunctionExitCallback(Callback.Callback, &Exit, Image, Size, 0);
    CHECK(InvokeAndCheck(Probe, InstrumentedFunction, 40));
    CHECK(Entry.Calls == 1 && Entry.Rip < Size && Image[Entry.Rip] == 0xe8);
    CHECK(Exit.Calls == 1 && Exit.Rip < Size && Image[Exit.Rip] == 0xe8);
    CHECK(Entry.Rip < Exit.Rip);
    ClearFunctionEntryCallback(NULL, NULL, NULL, NULL, NULL);
    CHECK(IsFunctionExitCallbackEnabled());
    ClearFunctionExitCallback(NULL, NULL, NULL, NULL, NULL);
    if (SaveXmm) {
        CHECK(TestClearWhileActive(Image, Size));
    }
    return TRUE;
}

int
main(
    VOID
    )
{
    PROBE_CODE Probe;
    DWORD Previous;
    BOOLEAN Passed;

    if (!TestCompiledTable()) {
        return 1;
    }
    Probe.Address = VirtualAlloc(NULL, sizeof(Code), MEM_COMMIT | MEM_RESERVE,
                                 PAGE_READWRITE);
    if (!Probe.Address) {
        return 1;
    }
    CopyMemory(Probe.Address, Code, sizeof(Code));
    Passed = (BOOLEAN)(
        VirtualProtect(Probe.Address, sizeof(Code), PAGE_EXECUTE_READ,
                       &Previous) &&
        FlushInstructionCache(GetCurrentProcess(), Probe.Address,
                              sizeof(Code)) &&
        TestHooks(Probe, FALSE) &&
        TestHooks(Probe, TRUE)
    );
    VirtualFree(Probe.Address, 0, MEM_RELEASE);
    if (!Passed) {
        return 1;
    }
    if (IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)) {
        puts("YMM0 through YMM5 preserved on entry and exit");
    } else {
        puts("AVX2 unavailable, skipping YMM checks");
    }
    return 0;
}

#endif

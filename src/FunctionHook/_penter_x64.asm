        title "FunctionHook x64 entry and exit"

;++
;
; Copyright (c) 2022-2026 Trent Nelson <trent@trent.me>
; SPDX-License-Identifier: Apache-2.0
;
; Module Name:
;
;   _penter_x64.asm
;
; Abstract:
;
;   MSVC /Gh and /GH insert five-byte direct calls.  Even volatile registers
;   can be live across those calls, including arguments and return values.
;
;--

include PerfectHash.inc

EXTERN HookedSaveXmmRegisters:ULONG
EXTERN EntrySlots:BYTE
EXTERN ExitSlots:BYTE
EXTERN EntryGeneration:ULONG
EXTERN FunctionEntryCallback:PTR PROC
EXTERN FunctionEntryCallbackContext:PVOID
EXTERN HookedModuleBaseAddress:PVOID
EXTERN HookedModuleSizeInBytes:ULONG
EXTERN HookedModuleIgnoreRip:ULONG

EXTERN ExitGeneration:ULONG
EXTERN FunctionExitCallback:PTR PROC
EXTERN FunctionExitCallbackContext:PVOID
EXTERN ExitModuleBaseAddress:PVOID
EXTERN ExitModuleSizeInBytes:ULONG
EXTERN ExitModuleIgnoreRip:ULONG

;
; Only the opt-in path enters this frame.  Legacy SSE leaves all upper
; YMM/ZMM bits intact.  The callback must observe the same restriction.
; Reserve 32 bytes of home space, six XMM slots and alignment padding.
;

        NESTED_ENTRY HookWithXmm, _TEXT$00
        alloc_stack 136
        END_PROLOGUE

        movdqu  xmmword ptr [rsp+32], xmm0
        movdqu  xmmword ptr [rsp+48], xmm1
        movdqu  xmmword ptr [rsp+64], xmm2
        movdqu  xmmword ptr [rsp+80], xmm3
        movdqu  xmmword ptr [rsp+96], xmm4
        movdqu  xmmword ptr [rsp+112], xmm5

        call    r10

        movdqu  xmm0, xmmword ptr [rsp+32]
        movdqu  xmm1, xmmword ptr [rsp+48]
        movdqu  xmm2, xmmword ptr [rsp+64]
        movdqu  xmm3, xmmword ptr [rsp+80]
        movdqu  xmm4, xmmword ptr [rsp+96]
        movdqu  xmm5, xmmword ptr [rsp+112]

        add     rsp, 136
        ret
        NESTED_END HookWithXmm, _TEXT$00

;
; The fast paths skip the register spills when disabled.  The slow paths
; retain the original 120-byte allocation and unconditional GPR spills so
; disabled and enabled timing runs pay the same save and restore costs.
;

HOOK macro Routine, Callback, UserData, Image, ImageSize, Ignore, Version, Slots, Fast, Gpr
        local   FrameSize, Restore, Done, Invoke, NoIgnore
        local   EnterSlot, EnterShared, Validate, LeaveSlot, LeaveShared

        if Fast
FrameSize = 104
        else
FrameSize = 120
        endif

        NESTED_ENTRY Routine, _TEXT$00
        push    rbp
        .pushreg rbp
        ; A leaf prologue can compute a condition before calling the hook.
        ; Save the flags before the first arithmetic instruction.
        pushfq
        .allocstack 8
        alloc_stack FrameSize
        mov     rbp, rsp
        .setframe rbp, 0
        END_PROLOGUE

        if Fast
        cmp     qword ptr Callback, 0
        je      Done
        endif

        mov     [rbp+32], rax
        mov     [rbp+40], rcx
        mov     [rbp+48], rdx
        mov     [rbp+56], r8
        mov     [rbp+64], r9
        mov     [rbp+72], r10
        mov     [rbp+80], r11

        mov     r11d, Version
        test    r11b, 1
        jnz     Restore
        mov     r10, Callback
        test    r10, r10
        jz      Restore

;
; Keep the subtraction and unsigned range check full width.  An address
; below the module wraps above the zero-extended 32-bit image size.
;

        mov     rax, Image
        test    rax, rax
        jz      Restore
        mov     rcx, [rbp+FrameSize+16]
        sub     rcx, 5
        sub     rcx, rax
        mov     eax, ImageSize
        cmp     rcx, rax
        jae     Restore
        mov     eax, Ignore
        test    eax, eax
        jz      NoIgnore
        cmp     ecx, eax
        je      Restore

NoIgnore:
;
; Publish the active call before the last generation check. Hash the
; TEB page number to one of 1024 cache lines. The owning thread can
; update its nesting depth without a lock. Only a first claim or a
; collision needs an interlocked operation. See DrainCallbacks.
;

        mov     r9, gs:[30h]
        mov     r8d, r9d
        shr     r8d, 6
        and     r8d, 0ffc0h
        lea     rdx, Slots
        add     r8, rdx
        mov     rax, [r8]
        cmp     rax, r9
        je      EnterSlot
        test    rax, rax
        jnz     EnterShared
        lock cmpxchg qword ptr [r8], r9
        je      EnterSlot
        cmp     rax, r9
        jne     EnterShared
EnterSlot:
        inc     dword ptr [r8+8]
        jmp     Validate
EnterShared:
        lock inc dword ptr [r8+12]
Validate:
        mov     [rbp+88], r8
        mov     rdx, UserData
        cmp     r11d, Version
        jne     LeaveSlot

;
; A leaf can issue the instrumentation call with no stack adjustment.
; Align both kinds of caller before dispatch, using the fixed RBP frame
; for unwinding.  The first 32 bytes are reserved for callee home space.
;

        and     rsp, -16
        xor     r8d, r8d
        xor     r9d, r9d
        if Gpr EQ 0
        cmp     HookedSaveXmmRegisters, 0
        je      Invoke
        call    HookWithXmm
        jmp     LeaveSlot
        endif
Invoke:
        call    r10

LeaveSlot:
        mov     r8, [rbp+88]
        mov     r9, gs:[30h]
        cmp     qword ptr [r8], r9
        jne     LeaveShared
        dec     dword ptr [r8+8]
        jmp     Restore
LeaveShared:
        lock dec dword ptr [r8+12]
Restore:
        mov     rax, [rbp+32]
        mov     rcx, [rbp+40]
        mov     rdx, [rbp+48]
        mov     r8,  [rbp+56]
        mov     r9,  [rbp+64]
        mov     r10, [rbp+72]
        mov     r11, [rbp+80]
Done:
        lea     rsp, [rbp+FrameSize]
        popfq
        pop     rbp
        ret
        NESTED_END Routine, _TEXT$00
        endm

ENTRY_HOOK macro Routine, Fast, Gpr
        HOOK Routine, FunctionEntryCallback, FunctionEntryCallbackContext, \
             HookedModuleBaseAddress, HookedModuleSizeInBytes, \
             HookedModuleIgnoreRip, EntryGeneration, EntrySlots, Fast, Gpr
        endm

EXIT_HOOK macro Routine, Fast
        HOOK Routine, FunctionExitCallback, FunctionExitCallbackContext, \
             ExitModuleBaseAddress, ExitModuleSizeInBytes, \
             ExitModuleIgnoreRip, ExitGeneration, ExitSlots, Fast, 0
        endm

        ENTRY_HOOK _penter_gpr,  1, 1
        ENTRY_HOOK _penter_fast, 1, 0
        ENTRY_HOOK _penter_slow, 0, 0
        EXIT_HOOK  _pexit_fast,  1
        EXIT_HOOK  _pexit_slow,  0

end

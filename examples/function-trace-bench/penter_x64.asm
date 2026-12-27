; Copyright (c) 2026 PerfectHash contributors
; SPDX-License-Identifier: Apache-2.0

; /Gh placement varies across prologues. Keep a fixed unwind frame while
; aligning the outgoing stack independently of the incoming alignment.
; Reserve our own home area. The callback must respect live vector args.
EXTERN HookBaseVa:QWORD, HookSize:QWORD, HookCallback:QWORD

NESTED_ENTRY MACRO Name
    PUBLIC Name
    Name PROC FRAME
ENDM

.code
NESTED_ENTRY _penter
    push rbp
    .pushreg rbp
    sub rsp, 96
    .allocstack 96
    mov rbp, rsp
    .setframe rbp, 0
    .endprolog
    mov [rsp+32], rcx
    mov rcx, [rbp+104]
    sub rcx, 5
    sub rcx, HookBaseVa
    cmp rcx, HookSize
    jae Done
    mov [rsp+40], rax
    mov [rsp+48], rdx
    mov [rsp+56], r8
    mov [rsp+64], r9
    mov [rsp+72], r10
    mov [rsp+80], r11
    and rsp, -16
    call QWORD PTR [HookCallback]
    mov rsp, rbp
    mov r11, [rsp+80]
    mov r10, [rsp+72]
    mov r9, [rsp+64]
    mov r8, [rsp+56]
    mov rdx, [rsp+48]
    mov rax, [rsp+40]
Done:
    mov rcx, [rsp+32]
    lea rsp, [rbp+96]
    pop rbp
    ret
_penter ENDP
END

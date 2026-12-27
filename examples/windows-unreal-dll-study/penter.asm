; Copyright (c) 2026 PerfectHash contributors
; SPDX-License-Identifier: Apache-2.0

; MSVC x64 /Gh for the generated integer-only leaves. The return PC
; uniquely identifies a site, independent of prologue size and call form.
EXTERN OnEntry:PROC
.code
PUBLIC _penter
_penter PROC FRAME
    push rbp
    .pushreg rbp
    sub rsp, 96
    .allocstack 96
    mov rbp, rsp
    .setframe rbp, 0
    .endprolog
    mov [rbp+32], rax
    mov [rbp+40], rcx
    mov [rbp+48], rdx
    mov [rbp+56], r8
    mov [rbp+64], r9
    mov [rbp+72], r10
    mov [rbp+80], r11
    mov rcx, [rbp+104]
    and rsp, -16
    call OnEntry
    mov rax, [rbp+32]
    mov rcx, [rbp+40]
    mov rdx, [rbp+48]
    mov r8, [rbp+56]
    mov r9, [rbp+64]
    mov r10, [rbp+72]
    mov r11, [rbp+80]
    lea rsp, [rbp+96]
    pop rbp
    ret
_penter ENDP
END

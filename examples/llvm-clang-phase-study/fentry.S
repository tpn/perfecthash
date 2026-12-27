// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

// SysV x86-64. Entry precedes the callee prologue. Preserve every
// caller-clobbered integer and XMM register, including AL for varargs.
// Use legacy SSE encodings. The target and hook use the baseline SSE2 ABI.
.text
.globl __fentry__
.type __fentry__, @function
.hidden ph_record
__fentry__:
    .cfi_startproc
    pushq %rbp
    .cfi_adjust_cfa_offset 8
    .cfi_offset %rbp, -16
    movq %rsp, %rbp
    .cfi_def_cfa_register %rbp
    pushq %rax
    pushq %rcx
    pushq %rdx
    pushq %rdi
    pushq %rsi
    pushq %r8
    pushq %r9
    pushq %r10
    pushq %r11
    andq $-16, %rsp
    subq $256, %rsp
    .irp reg,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    movdqa %xmm\reg, (16*\reg)(%rsp)
    .endr
    movq 8(%rbp), %rdi
    call ph_record
    .irp reg,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    movdqa (16*\reg)(%rsp), %xmm\reg
    .endr
    leaq -72(%rbp), %rsp
    popq %r11
    popq %r10
    popq %r9
    popq %r8
    popq %rsi
    popq %rdi
    popq %rdx
    popq %rcx
    popq %rax
    popq %rbp
    .cfi_def_cfa %rsp, 8
    .cfi_restore %rbp
    ret
    .cfi_endproc
.size __fentry__, .-__fentry__
.section .note.GNU-stack,"",@progbits

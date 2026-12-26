// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0

// Entered before the instrumented function's prologue. Preserve the
// argument registers, static chain and varargs count. The callback must
// respect any vector arguments live at this particular instrumentation site.
.text
.globl __fentry__
#ifndef TRACE_EXPORT_FENTRY
.hidden __fentry__
#endif
.hidden HookBaseVa, HookSize, HookCallback
.type __fentry__, @function
__fentry__:
    .cfi_startproc
    pushq %rdi
    .cfi_adjust_cfa_offset 8
    movq 8(%rsp), %rdi
    subq $5, %rdi
    subq HookBaseVa(%rip), %rdi
    cmpq HookSize(%rip), %rdi
    jae .Ldone

    pushq %rbp
    .cfi_adjust_cfa_offset 8
    .cfi_offset %rbp, -24
    movq %rsp, %rbp
    .cfi_def_cfa_register %rbp
    pushq %rax
    pushq %rsi
    pushq %rdx
    pushq %rcx
    pushq %r8
    pushq %r9
    pushq %r10
    pushq %r11
    andq $-16, %rsp
    call *HookCallback(%rip)
    leaq -64(%rbp), %rsp
    popq %r11
    popq %r10
    popq %r9
    popq %r8
    popq %rcx
    popq %rdx
    popq %rsi
    popq %rax
    popq %rbp
    .cfi_def_cfa %rsp, 16
    .cfi_restore %rbp
.Ldone:
    popq %rdi
    .cfi_adjust_cfa_offset -8
    ret
    .cfi_endproc
.size __fentry__, .-__fentry__
.section .note.GNU-stack,"",@progbits

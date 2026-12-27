// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
// SQLite is built for the baseline ABI with no wide vector arguments.
.text
.hidden ProtectedCallback
.globl SaveArguments
.hidden SaveArguments
.type SaveArguments, @function
SaveArguments:
    .cfi_startproc
    subq $136, %rsp
    .cfi_adjust_cfa_offset 136
    .irp n,0,1,2,3,4,5,6,7
    movaps %xmm\n, 16*\n(%rsp)
    .endr
    call *ProtectedCallback(%rip)
    .irp n,0,1,2,3,4,5,6,7
    movaps 16*\n(%rsp), %xmm\n
    .endr
    addq $136, %rsp
    .cfi_adjust_cfa_offset -136
    ret
    .cfi_endproc
.size SaveArguments, .-SaveArguments
.section .note.GNU-stack,"",@progbits

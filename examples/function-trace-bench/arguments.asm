; Copyright (c) 2026 PerfectHash contributors
; SPDX-License-Identifier: Apache-2.0
; Default x64 ABI, no vectorcall. SQLite can receive doubles in XMM0-3.
EXTERN ProtectedCallback:QWORD
PUBLIC SaveArguments
.code
SaveArguments PROC FRAME
    sub rsp, 136
    .allocstack 136
    .endprolog
    movaps [rsp+32], xmm0
    movaps [rsp+48], xmm1
    movaps [rsp+64], xmm2
    movaps [rsp+80], xmm3
    movaps [rsp+96], xmm4
    movaps [rsp+112], xmm5
    call QWORD PTR [ProtectedCallback]
    movaps xmm4, [rsp+96]
    movaps xmm5, [rsp+112]
    movaps xmm0, [rsp+32]
    movaps xmm1, [rsp+48]
    movaps xmm2, [rsp+64]
    movaps xmm3, [rsp+80]
    add rsp, 136
    ret
SaveArguments ENDP
END

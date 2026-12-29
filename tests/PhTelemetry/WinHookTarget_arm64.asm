;++
;
; Copyright (c) 2026 PerfectHash contributors
; SPDX-License-Identifier: Apache-2.0
;
; Module Name:
;
;   WinHookTarget_arm64.asm
;
; Abstract:
;
;   Live A64 relocation and register checks. Export function entries
;   separately from their end markers, including EC name decoration.
;
;--

        AREA |.text|, CODE, READONLY, ALIGN=4

        MACRO
        PH_FUNCTION $Name
        IF :DEF:PH_EC
        EXPORT |#$Name| [FUNC]
|#$Name| PROC
        ELSE
        EXPORT $Name [FUNC]
$Name   PROC
        ENDIF
        MEND

        MACRO
        MARK $Name
        EXPORT $Name
$Name
        MEND

        PH_FUNCTION PhRip
        ldr     w1, Value
        add     w0, w0, w1
        ret
        ENDP
        MARK PhRipEnd
Value   DCD     13

        PH_FUNCTION PhBranch
        cbz     w0, Zero
        mov     w0, #17
        ret
Zero    mov     w0, #19
        ret
        ENDP
        MARK PhBranchEnd

        PH_FUNCTION PhHot
        hint    #34                     ; BTI c stays at entry
        adr     x1, Bias
        ldr     w1, [x1]
        add     w0, w0, w1
        ret
        ENDP
        MARK PhHotEnd
Bias    DCD     23

        PH_FUNCTION PhTiny
        ret
        ENDP
        MARK PhTinyEnd

        PH_FUNCTION PhHold
HoldLeaf
        mov     w1, #1
        stlr    w1, [x0]
Waiting yield
        ldar    w1, [x0]
        cmp     w1, #2
        bne     Waiting
        mov     w0, #29
        ret
        ENDP
        MARK PhHoldEnd

; The slot leaves a temporary LR copy at caller SP - 8. The real spill
; is at caller SP - 40, with the callee's LR still live in its context.

        PH_FUNCTION PhHoldOuter
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        bl      HoldLeaf
        ldp     x29, x30, [sp], #48
        ret
        ENDP
        MARK PhHoldOuterEnd

        PH_FUNCTION PhPage
        adrp    x0, PhDataLabel
        add     x0, x0, PhDataLabel
        ret
        ENDP
        MARK PhPageEnd

        PH_FUNCTION PhTestBit
        tbz     w0, #2, Clear
        mov     w0, #1
        ret
Clear   mov     w0, #0
        ret
        ENDP
        MARK PhTestBitEnd

        PH_FUNCTION PhTestFlags
        cmp     w0, #2
        b       Condition
        ENDP
        MARK PhCondition
Condition
        beq     Equal
        mov     w0, #0
        ret
Equal   mov     w0, #1
        ret
        MARK PhConditionEnd

        PH_FUNCTION PhEcho
Echo    nop
        ret
        ENDP
        MARK PhEchoEnd

        MACRO
        SNAPSHOT
        stp     x0, x1, [x19]
        stp     x2, x3, [x19, #16]
        stp     x4, x5, [x19, #32]
        stp     x6, x7, [x19, #48]
        stp     x8, x9, [x19, #64]
        stp     x10, x11, [x19, #80]
        str     x12, [x19, #96]
        IF :LNOT: :DEF:PH_EC
        str     x13, [x19, #104]
        str     x14, [x19, #112]
        ENDIF
        str     x15, [x19, #120]
        stp     x16, x17, [x19, #128]
        mrs     x20, NZCV
        str     x20, [x19, #144]
        stp     q0, q1, [x19, #160]
        stp     q2, q3, [x19, #192]
        stp     q4, q5, [x19, #224]
        stp     q6, q7, [x19, #256]
        IF :LNOT: :DEF:PH_EC
        stp     q16, q17, [x19, #288]
        stp     q18, q19, [x19, #320]
        stp     q20, q21, [x19, #352]
        stp     q22, q23, [x19, #384]
        stp     q24, q25, [x19, #416]
        stp     q26, q27, [x19, #448]
        stp     q28, q29, [x19, #480]
        stp     q30, q31, [x19, #512]
        ENDIF
        MEND

        PH_FUNCTION PhProbe
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x29, sp
        mov     x19, x0
        ldp     x0, x1, [x19]
        ldp     x2, x3, [x19, #16]
        ldp     x4, x5, [x19, #32]
        ldp     x6, x7, [x19, #48]
        ldp     x8, x9, [x19, #64]
        ldp     x10, x11, [x19, #80]
        ldr     x12, [x19, #96]
        IF :LNOT: :DEF:PH_EC
        ldr     x13, [x19, #104]
        ldr     x14, [x19, #112]
        ENDIF
        ldr     x15, [x19, #120]
        ldp     x16, x17, [x19, #128]
        ldp     q0, q1, [x19, #160]
        ldp     q2, q3, [x19, #192]
        ldp     q4, q5, [x19, #224]
        ldp     q6, q7, [x19, #256]
        IF :LNOT: :DEF:PH_EC
        ldp     q16, q17, [x19, #288]
        ldp     q18, q19, [x19, #320]
        ldp     q20, q21, [x19, #352]
        ldp     q22, q23, [x19, #384]
        ldp     q24, q25, [x19, #416]
        ldp     q26, q27, [x19, #448]
        ldp     q28, q29, [x19, #480]
        ldp     q30, q31, [x19, #512]
        ENDIF
        cmp     x2, x2
        SNAPSHOT
        add     x19, x19, #544
        bl      Echo
        SNAPSHOT
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        ENDP

        MARK PhDataLabel
        DCD     123

        PH_FUNCTION PhHandled
Fault   ldr     w0, [x0]
        add     w0, w0, #1
        ret
        ENDP

        AREA |.pdata|, DATA, READONLY, ALIGN=2
        DCD     Fault
        RELOC   2
        DCD     Unwind
        RELOC   2

        AREA |.xdata|, DATA, READONLY, ALIGN=2
Unwind  DCD     0x08100003             ; Handler, one word, no prologue
        DCD     0xe3e3e3e4
        IF :DEF:PH_EC
        IMPORT |#PhContinue|
        DCD     |#PhContinue|
        ELSE
        IMPORT PhContinue
        DCD     PhContinue
        ENDIF
        RELOC   2
        END

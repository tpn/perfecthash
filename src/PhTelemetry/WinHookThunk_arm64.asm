;++
;
; Copyright (c) 2026 PerfectHash contributors
; SPDX-License-Identifier: Apache-2.0
;
; Module Name:
;
;   WinHookThunk_arm64.asm
;
; Abstract:
;
;   Windows ARM64 telemetry thunks. The entry slot already saved
;   x16 and the caller's LR. Use x16 for NZCV here. The exit path returns
;   through x16 with the original LR and all result registers restored.
;
;--

        AREA |.text|, CODE, READONLY, ALIGN=4
        IMPORT PhWinHookEnter
        IMPORT PhWinHookLeave
        EXPORT PhWinHookEntryThunk [FUNC]
        EXPORT PhWinHookExitThunk [FUNC]

        MACRO
        SAVE_STATE
        hint    #34                     ; BTI c
        sub     sp, sp, #544
        stp     x29, x30, [sp]
        mov     x29, sp
        mrs     x16, NZCV
        stp     x0, x1, [sp, #16]
        stp     x2, x3, [sp, #32]
        stp     x4, x5, [sp, #48]
        stp     x6, x7, [sp, #64]
        stp     x8, x9, [sp, #80]
        stp     x10, x11, [sp, #96]
        stp     x12, x13, [sp, #112]
        stp     x14, x15, [sp, #128]
        stp     x16, x17, [sp, #144]
        stp     q0, q1, [sp, #160]
        stp     q2, q3, [sp, #192]
        stp     q4, q5, [sp, #224]
        stp     q6, q7, [sp, #256]
        stp     q16, q17, [sp, #288]
        stp     q18, q19, [sp, #320]
        stp     q20, q21, [sp, #352]
        stp     q22, q23, [sp, #384]
        stp     q24, q25, [sp, #416]
        stp     q26, q27, [sp, #448]
        stp     q28, q29, [sp, #480]
        stp     q30, q31, [sp, #512]
        MEND

        MACRO
        RESTORE_STATE
        ldp     x0, x1, [sp, #16]
        ldp     x2, x3, [sp, #32]
        ldp     x4, x5, [sp, #48]
        ldp     x6, x7, [sp, #64]
        ldp     x8, x9, [sp, #80]
        ldp     x10, x11, [sp, #96]
        ldp     x12, x13, [sp, #112]
        ldp     x14, x15, [sp, #128]
        ldp     x16, x17, [sp, #144]
        ldp     q0, q1, [sp, #160]
        ldp     q2, q3, [sp, #192]
        ldp     q4, q5, [sp, #224]
        ldp     q6, q7, [sp, #256]
        ldp     q16, q17, [sp, #288]
        ldp     q18, q19, [sp, #320]
        ldp     q20, q21, [sp, #352]
        ldp     q22, q23, [sp, #384]
        ldp     q24, q25, [sp, #416]
        ldp     q26, q27, [sp, #448]
        ldp     q28, q29, [sp, #480]
        ldp     q30, q31, [sp, #512]
        msr     NZCV, x16
        ldp     x29, x30, [sp]
        add     sp, sp, #544
        MEND

PhWinHookEntryThunk PROC
        SAVE_STATE
        ldr     w0, [x30, #8]           ; Slot + 20, ordinal
        add     x1, sp, #552            ; Original LR in slot's save area
        add     x2, sp, #560            ; Caller SP
        bl      PhWinHookEnter
        RESTORE_STATE
        ret
        ENDP

PhWinHookExitThunk PROC
        SAVE_STATE
        add     x0, sp, #544            ; Caller SP
        bl      PhWinHookLeave
        str     x0, [sp, #8]            ; Restore original LR with x29
        RESTORE_STATE
        mov     x16, x30
        br      x16
        ENDP

        END

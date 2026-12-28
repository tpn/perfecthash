        title "Windows x64 live telemetry"
;++
;
; Copyright (c) 2026 Trent Nelson
; SPDX-License-Identifier: Apache-2.0
;
; Module Name:
;
;   WinHookThunk_x64.asm
;
; Abstract:
;
;   Entry is called by the slab at the original function entry. Exit is
;   reached by RET. Both start on a 16-byte boundary. Save flags before
;   arithmetic. Legacy SSE preserves every upper YMM and ZMM lane.
;
;--

        option casemap:none
        extern PhWinHookEnter:proc
        extern PhWinHookLeave:proc
        public PhWinHookEntryThunk
        public PhWinHookExitThunk

        .code

SAVE_STATE macro FrameBytes
        pushfq
        .allocstack 8
        sub     rsp, FrameBytes
        .allocstack FrameBytes
        .endprolog
        mov     [rsp+32], rax
        mov     [rsp+40], rcx
        mov     [rsp+48], rdx
        mov     [rsp+56], r8
        mov     [rsp+64], r9
        mov     [rsp+72], r10
        mov     [rsp+80], r11
        movdqu  xmmword ptr [rsp+96], xmm0
        movdqu  xmmword ptr [rsp+112], xmm1
        movdqu  xmmword ptr [rsp+128], xmm2
        movdqu  xmmword ptr [rsp+144], xmm3
        movdqu  xmmword ptr [rsp+160], xmm4
        movdqu  xmmword ptr [rsp+176], xmm5
        endm

RESTORE_STATE macro FrameBytes
        movdqu  xmm0, xmmword ptr [rsp+96]
        movdqu  xmm1, xmmword ptr [rsp+112]
        movdqu  xmm2, xmmword ptr [rsp+128]
        movdqu  xmm3, xmmword ptr [rsp+144]
        movdqu  xmm4, xmmword ptr [rsp+160]
        movdqu  xmm5, xmmword ptr [rsp+176]
        mov     rax, [rsp+32]
        mov     rcx, [rsp+40]
        mov     rdx, [rsp+48]
        mov     r8,  [rsp+56]
        mov     r9,  [rsp+64]
        mov     r10, [rsp+72]
        mov     r11, [rsp+80]
        lea     rsp, [rsp+FrameBytes]
        popfq
        endm

PhWinHookEntryThunk proc frame
        SAVE_STATE 200
        mov     rax, [rsp+208]
        mov     ecx, [rax+10]   ; short jump, thunk VA, ordinal
        lea     rdx, [rsp+216]  ; original caller return address
        call    PhWinHookEnter
        RESTORE_STATE 200
        ret
PhWinHookEntryThunk endp

PhWinHookExitThunk proc frame
        push    rax             ; recreate the consumed return slot
        SAVE_STATE 192
        lea     rcx, [rsp+200]
        call    PhWinHookLeave
        mov     [rsp+200], rax
        RESTORE_STATE 192
        ret
PhWinHookExitThunk endp
        end

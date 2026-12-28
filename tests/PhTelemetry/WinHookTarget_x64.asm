;++
;
; Copyright (c) 2026 Trent Nelson
; SPDX-License-Identifier: Apache-2.0
;
; Module Name:
;
;     WinHookTarget_x64.asm
;
; Abstract:
;
;     Deterministic entry bytes and exact function extents for the live
;     capture fixture. Only PhHot has a usable pre-pad.
;
;--

.data
PhValue DWORD 13

.code
PUBLIC PhRip, PhBranch, PhHot, PhTiny, PhHold
PUBLIC PhRipEnd, PhBranchEnd, PhHotEnd, PhTinyEnd, PhHoldEnd

ALIGN 16
        db      16 dup (0)
PhRip PROC
        mov     eax, dword ptr [PhValue]
        add     eax, ecx
        ret
PhRip ENDP
PhRipEnd:

ALIGN 16
        db      16 dup (0)
PhBranch PROC
        test    ecx, ecx
        jz      Short IsZero
        mov     eax, 17
        ret
IsZero:
        mov     eax, 19
        ret
PhBranch ENDP
PhBranchEnd:

ALIGN 16
        db      10 dup (0)
PhBeforePad PROC FRAME
        .endprolog
        ret
PhBeforePad ENDP
        db      5 dup (0cch)
PhHot PROC
        db      66h, 90h
        lea     eax, [rcx+23]
        ret
PhHot ENDP
PhHotEnd:

; Trap first at PhHot and then just after the EB F9 detour.
PUBLIC PhStep
PhStep PROC FRAME
        sub     rsp, 40
        .allocstack 40
        .endprolog
        mov     ecx, 19
        pushfq
        or      dword ptr [rsp], 100h
        popfq
        call    PhHot
        add     rsp, 40
        ret
PhStep ENDP

ALIGN 16
        db      16 dup (0)
PhTiny PROC
        xor     eax, eax
        ret
PhTiny ENDP
PhTinyEnd:

ALIGN 16
        db      16 dup (0)
PhHold PROC
        mov     dword ptr [rcx], 1
Waiting:
        pause
        cmp     dword ptr [rcx], 2
        jne     Short Waiting
        mov     eax, 29
        ret
PhHold ENDP
PhHoldEnd:

EXTERN PhContinue:PROC
PUBLIC PhHandled
ALIGN 16
        db      16 dup (0)
PhHandled PROC FRAME:PhContinue
        .endprolog
        mov     eax, dword ptr [rcx]
        add     eax, 1
        ret
PhHandled ENDP

PUBLIC PhDataLabel, PhAdjacent, PhNeighbor, PhResume
ALIGN 16
PhDataLabel DWORD 123
PhNeighbor PROC FRAME
        .endprolog
        ; The last 90h is the displacement of a short jump.
        db      0ebh, 90h
PhNeighbor ENDP
        db      4 dup (0cch)
PhAdjacent PROC
        xor     eax, eax
        ret
PhAdjacent ENDP

PhResume PROC FRAME
        .endprolog
        mov     eax, dword ptr [rcx]
        add     eax, 1
        ret
PhResume ENDP

END

;++
;
; Copyright (c) 2026 Trent Nelson <trent@trent.me>
; SPDX-License-Identifier: BSD-3-Clause
;
; PerfectHashMasm.inc
;
; Entry points and unwind directives for the Windows x64 assembler.
;
;--

        option casemap:none

PAGE_SIZE equ 4096

;
; Each RawDog object contains one NoPad routine.  The JIT extracts the
; entire .text$mn$00 section and enters it at byte zero.  These objects
; supply code bytes only.  Object unwind records cannot cover a copy in
; JIT memory.  Templates that adjust RSP need runtime unwind support
; there, independent of the statically linked procedures below.
;

PH_BEGIN_CODE macro SectionName
        ifdif <SectionName>, <_TEXT$00>
        .err <Expected _TEXT$00>
        endif
SectionName segment align(16) alias('.text$mn$00') 'CODE'
        endm

;
; Static leaves preserve RSP and nonvolatile registers.  They need no
; unwind record.  Align their entries without a six-byte hotpatch pad.
;

LEAF_ENTRY macro Routine, SectionName, OmitPadding
        PH_BEGIN_CODE SectionName
        ifb <OmitPadding>
        align 16
        endif
Routine proc
        endm

LEAF_END macro Routine, SectionName
Routine endp
SectionName ends
        endm

;
; Let ml64 generate the function table and unwind records from the
; directives paired with each operation in the prologue.
;

NESTED_ENTRY macro Routine, SectionName
        PH_BEGIN_CODE SectionName
        align 16
Routine proc frame
        endm

alloc_stack macro ByteCount
        sub rsp, ByteCount
        .allocstack ByteCount
        endm

END_PROLOGUE macro
        .endprolog
        endm

NESTED_END macro Routine, SectionName
Routine endp
SectionName ends
        endm

;
; Export the exact byte boundaries of patchable instructions.
;

altentry macro PatchPoint
        public PatchPoint
        endm

ALTERNATE_ENTRY macro PatchPoint
PatchPoint label byte
        endm

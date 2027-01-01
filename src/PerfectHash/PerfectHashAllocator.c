/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    PerfectHashAllocator.c

Abstract:

    This module implements the perfect hash allocator component.

--*/

#include "stdafx.h"

ALLOCATOR_MALLOC AllocatorMalloc;

_Use_decl_annotations_
PVOID
AllocatorMalloc(
    PALLOCATOR Allocator,
    SIZE_T Size
    )
{
    return HeapAlloc(Allocator->HeapHandle, 0, Size);
}


ALLOCATOR_CALLOC AllocatorCalloc;

_Use_decl_annotations_
PVOID
AllocatorCalloc(
    PALLOCATOR Allocator,
    SIZE_T NumberOfElements,
    SIZE_T ElementSize
    )
{
    return AllocatorReCalloc(Allocator, NULL, NumberOfElements, ElementSize);
}


ALLOCATOR_REALLOC AllocatorReAlloc;

_Use_decl_annotations_
PVOID
AllocatorReAlloc(
    PALLOCATOR Allocator,
    PVOID Address,
    SIZE_T Size
    )
{
    PVOID NewAddress;

    NewAddress = HeapReAlloc(Allocator->HeapHandle,
                             0,
                             Address,
                             Size);

    return NewAddress;
}


ALLOCATOR_RECALLOC AllocatorReCalloc;

_Use_decl_annotations_
PVOID
AllocatorReCalloc(
    PALLOCATOR Allocator,
    PVOID Address,
    SIZE_T NumberOfElements,
    SIZE_T ElementSize
    )
{
    SIZE_T Size;

    if (ElementSize && NumberOfElements > SIZE_MAX / ElementSize) {
        return NULL;
    }

    Size = NumberOfElements * ElementSize;
    if (!Address) {
        return HeapAlloc(Allocator->HeapHandle, HEAP_ZERO_MEMORY, Size);
    }

    return HeapReAlloc(Allocator->HeapHandle, HEAP_ZERO_MEMORY, Address, Size);
}


ALLOCATOR_FREE AllocatorFree;

_Use_decl_annotations_
VOID
AllocatorFree(
    PALLOCATOR Allocator,
    PVOID Address
    )
{
    if (!HeapFree(Allocator->HeapHandle, 0, Address)) {
        SYS_ERROR(HeapFree);
        PH_RAISE(E_UNEXPECTED);
    }
    return;
}


ALLOCATOR_FREE_POINTER AllocatorFreePointer;

_Use_decl_annotations_
VOID
AllocatorFreePointer(
    PALLOCATOR Allocator,
    PVOID *AddressPointer
    )
{
    if (!ARGUMENT_PRESENT(AddressPointer)) {
        return;
    }

    if (!ARGUMENT_PRESENT(*AddressPointer)) {
        return;
    }

    AllocatorFree(Allocator, *AddressPointer);
    *AddressPointer = NULL;

    return;
}


ALLOCATOR_FREE_STRING_BUFFER AllocatorFreeStringBuffer;

_Use_decl_annotations_
VOID
AllocatorFreeStringBuffer(
    PALLOCATOR Allocator,
    PSTRING String
    )
{
    if (String->Buffer) {
        AllocatorFree(Allocator, String->Buffer);
    }

    String->Buffer = NULL;
    String->Length = 0;
    String->MaximumLength = 0;
}


ALLOCATOR_FREE_UNICODE_STRING_BUFFER AllocatorFreeUnicodeStringBuffer;

_Use_decl_annotations_
VOID
AllocatorFreeUnicodeStringBuffer(
    PALLOCATOR Allocator,
    PUNICODE_STRING String
    )
{
    if (String->Buffer) {
        AllocatorFree(Allocator, String->Buffer);
    }

    String->Buffer = NULL;
    String->Length = 0;
    String->MaximumLength = 0;
}

//
// Keep the requested payload size separately from the alignment padding.
// An offset allocation can start between pointer boundaries, so place the
// header immediately before the preceding pointer boundary.
//

typedef struct _ALIGNED_ALLOCATION {
    SIZE_T Size;
    PVOID Raw;
} ALIGNED_ALLOCATION;
typedef ALIGNED_ALLOCATION *PALIGNED_ALLOCATION;

static
PALIGNED_ALLOCATION
AlignedAllocationHeader(
    _Pre_notnull_ PVOID Address
    )
{
    return (PALIGNED_ALLOCATION)ALIGN_DOWN_POINTER(Address) - 1;
}

_Must_inspect_result_
_Ret_maybenull_
_Ret_reallocated_bytes_(Previous, Size)
PVOID
AlignedOffsetReAllocBase(
    _In_ PALLOCATOR Allocator,
    _Frees_ptr_opt_ PVOID Previous,
    _In_ SIZE_T Size,
    _In_ SIZE_T Alignment,
    _In_ SIZE_T Offset,
    _In_ BOOLEAN ZeroMemory
    )
{
    PALIGNED_ALLOCATION Header;
    PBYTE Raw;
    PBYTE Address;
    SIZE_T Mask;
    SIZE_T RawSize;
    SIZE_T Padding;
    SIZE_T Delta;
    SIZE_T OldDelta = 0;
    SIZE_T CopyBytes = 0;

    if (Alignment < sizeof(PVOID) || !IsPowerOfTwo(Alignment)) {
        return NULL;
    }

    Mask = Alignment - 1;
    if (Size > SIZE_MAX - sizeof(*Header) - Mask) {
        return NULL;
    }
    RawSize = sizeof(*Header) + Mask + Size;

    if (!Previous) {
        Raw = HeapAlloc(Allocator->HeapHandle,
                        ZeroMemory ? HEAP_ZERO_MEMORY : 0,
                        RawSize);
    } else {
        Header = AlignedAllocationHeader(Previous);
        OldDelta = (ULONG_PTR)Previous - (ULONG_PTR)Header->Raw;
        CopyBytes = min(Header->Size, Size);

        //
        // A smaller alignment could truncate the old payload before
        // we can move it.  Keep its common prefix inside the raw block.
        //

        RawSize = max(RawSize, OldDelta + CopyBytes);
        Raw = HeapReAlloc(Allocator->HeapHandle, 0, Header->Raw, RawSize);
    }

    if (!Raw) {
        return NULL;
    }

    Padding = ((ULONG_PTR)Raw + sizeof(*Header) + (Offset & Mask)) & Mask;
    Delta = sizeof(*Header) + ((Alignment - Padding) & Mask);
    Address = Raw + Delta;

    //
    // The new header can overlap the old payload.  Install it last.
    //

    if (CopyBytes && Delta != OldDelta) {
        memmove(Address, Raw + OldDelta, CopyBytes);
    }
    if (OldDelta && ZeroMemory && Size > CopyBytes) {
        memset(Address + CopyBytes, 0, Size - CopyBytes);
    }

    Header = AlignedAllocationHeader(Address);
    Header->Size = Size;
    Header->Raw = Raw;
    return Address;
}

_Must_inspect_result_
_Success_(return != 0)
_Ret_maybenull_
_Post_writable_byte_size_(Size)
PVOID
AlignedOffsetAllocBase(
    _In_ PALLOCATOR Allocator,
    _In_ SIZE_T Size,
    _In_ SIZE_T Alignment,
    _In_ SIZE_T Offset,
    _In_ BOOLEAN ZeroMemory
    )
{
    return AlignedOffsetReAllocBase(Allocator,
                                    NULL,
                                    Size,
                                    Alignment,
                                    Offset,
                                    ZeroMemory);
}

//
// Aligned routines.
//

ALLOCATOR_ALIGNED_MALLOC AllocatorAlignedMalloc;

_Use_decl_annotations_
PVOID
AllocatorAlignedMalloc(
    PALLOCATOR Allocator,
    SIZE_T Size,
    SIZE_T Alignment
    )
{
    return AlignedOffsetAllocBase(Allocator,
                                  Size,
                                  Alignment,
                                  0,
                                  FALSE);
}


ALLOCATOR_ALIGNED_CALLOC AllocatorAlignedCalloc;

_Use_decl_annotations_
PVOID
AllocatorAlignedCalloc(
    PALLOCATOR Allocator,
    SIZE_T NumberOfElements,
    SIZE_T ElementSize,
    SIZE_T Alignment
    )
{
    return AllocatorAlignedOffsetCalloc(Allocator,
                                        NumberOfElements,
                                        ElementSize,
                                        Alignment,
                                        0);
}


ALLOCATOR_ALIGNED_REALLOC AllocatorAlignedReAlloc;

_Use_decl_annotations_
PVOID
AllocatorAlignedReAlloc(
    PALLOCATOR Allocator,
    PVOID Address,
    SIZE_T Size,
    SIZE_T Alignment
    )
{
    return AlignedOffsetReAllocBase(Allocator,
                                    Address,
                                    Size,
                                    Alignment,
                                    0,
                                    FALSE);
}


ALLOCATOR_ALIGNED_RECALLOC AllocatorAlignedReCalloc;

_Use_decl_annotations_
PVOID
AllocatorAlignedReCalloc(
    PALLOCATOR Allocator,
    PVOID Address,
    SIZE_T NumberOfElements,
    SIZE_T ElementSize,
    SIZE_T Alignment
    )
{
    return AllocatorAlignedOffsetReCalloc(Allocator,
                                          Address,
                                          NumberOfElements,
                                          ElementSize,
                                          Alignment,
                                          0);
}


ALLOCATOR_ALIGNED_FREE AllocatorAlignedFree;

_Use_decl_annotations_
VOID
AllocatorAlignedFree(
    PALLOCATOR Allocator,
    PVOID Buffer
    )
{
    if (Buffer) {
        AllocatorFree(Allocator, AlignedAllocationHeader(Buffer)->Raw);
    }
}


ALLOCATOR_ALIGNED_FREE_POINTER AllocatorAlignedFreePointer;

_Use_decl_annotations_
VOID
AllocatorAlignedFreePointer(
    PALLOCATOR Allocator,
    PVOID *BufferPointer
    )
{
    if (!ARGUMENT_PRESENT(BufferPointer)) {
        return;
    }

    if (!ARGUMENT_PRESENT(*BufferPointer)) {
        return;
    }

    AllocatorAlignedFree(Allocator, *BufferPointer);
    *BufferPointer = NULL;

    return;
}


//
// Offset versions.
//

ALLOCATOR_ALIGNED_OFFSET_MALLOC AllocatorAlignedOffsetMalloc;

_Use_decl_annotations_
PVOID
AllocatorAlignedOffsetMalloc(
    PALLOCATOR Allocator,
    SIZE_T Size,
    SIZE_T Alignment,
    SIZE_T Offset
    )
{
    return AlignedOffsetAllocBase(Allocator,
                                  Size,
                                  Alignment,
                                  Offset,
                                  FALSE);
}


ALLOCATOR_ALIGNED_OFFSET_CALLOC AllocatorAlignedOffsetCalloc;

_Use_decl_annotations_
PVOID
AllocatorAlignedOffsetCalloc(
    PALLOCATOR Allocator,
    SIZE_T NumberOfElements,
    SIZE_T ElementSize,
    SIZE_T Alignment,
    SIZE_T Offset
    )
{
    if (ElementSize && NumberOfElements > SIZE_MAX / ElementSize) {
        return NULL;
    }

    return AlignedOffsetAllocBase(Allocator,
                                  NumberOfElements * ElementSize,
                                  Alignment,
                                  Offset,
                                  TRUE);
}


ALLOCATOR_ALIGNED_OFFSET_REALLOC AllocatorAlignedOffsetReAlloc;

_Use_decl_annotations_
PVOID
AllocatorAlignedOffsetReAlloc(
    PALLOCATOR Allocator,
    PVOID Address,
    SIZE_T Size,
    SIZE_T Alignment,
    SIZE_T Offset
    )
{
    return AlignedOffsetReAllocBase(Allocator,
                                    Address,
                                    Size,
                                    Alignment,
                                    Offset,
                                    FALSE);
}


ALLOCATOR_ALIGNED_OFFSET_RECALLOC AllocatorAlignedOffsetReCalloc;

_Use_decl_annotations_
PVOID
AllocatorAlignedOffsetReCalloc(
    PALLOCATOR Allocator,
    PVOID Address,
    SIZE_T NumberOfElements,
    SIZE_T ElementSize,
    SIZE_T Alignment,
    SIZE_T Offset
    )
{
    if (ElementSize && NumberOfElements > SIZE_MAX / ElementSize) {
        return NULL;
    }

    return AlignedOffsetReAllocBase(Allocator,
                                    Address,
                                    NumberOfElements * ElementSize,
                                    Alignment,
                                    Offset,
                                    TRUE);
}


//
// Non-vtbl methods.
//

#ifdef PH_WINDOWS

ALLOCATOR_INITIALIZE AllocatorInitialize;

_Use_decl_annotations_
HRESULT
AllocatorInitialize(
    PALLOCATOR Allocator
    )
{
    ULONG Flags = 0;
    ULONG LastError;
    HRESULT Result = S_OK;
    ULONG_PTR MinimumSize = 0;
    ULONG_PTR MaximumSize = 0;
    PPERFECT_HASH_TLS_CONTEXT TlsContext;

    TlsContext = PerfectHashTlsGetContext();

    if (TlsContextCustomAllocatorDetailsPresent(TlsContext)) {
        Flags = TlsContext->HeapCreateFlags;
        MinimumSize = TlsContext->HeapMinimumSize;
    }

    Allocator->HeapHandle = HeapCreate(Flags, MinimumSize, MaximumSize);

    if (!Allocator->HeapHandle) {
        LastError = GetLastError();
        if (LastError != ERROR_NOT_ENOUGH_MEMORY) {
            SYS_ERROR(HeapCreate);
            Result = PH_E_SYSTEM_CALL_FAILED;
        } else {
            Result = E_OUTOFMEMORY;
        }
    }

    return Result;
}


ALLOCATOR_RUNDOWN AllocatorRundown;

_Use_decl_annotations_
VOID
AllocatorRundown(
    PALLOCATOR Allocator
    )
{
    HeapDestroy(Allocator->HeapHandle);
}

#else // PH_WINDOWS

ALLOCATOR_INITIALIZE AllocatorInitialize;

_Use_decl_annotations_
HRESULT
AllocatorInitialize(
    PALLOCATOR Allocator
    )
{
    Allocator->HeapHandle = HeapCreate(0, 0, 0);
    if (!Allocator->HeapHandle) {
        return E_OUTOFMEMORY;
    }
    return S_OK;
}


ALLOCATOR_RUNDOWN AllocatorRundown;

_Use_decl_annotations_
VOID
AllocatorRundown(
    PALLOCATOR Allocator
    )
{
    if (!Allocator) {
        return;
    }

    HeapDestroy(Allocator->HeapHandle);
    Allocator->HeapHandle = NULL;
    return;
}


#endif // PH_WINDOWS


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :

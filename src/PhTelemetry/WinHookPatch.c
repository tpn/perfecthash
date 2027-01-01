/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    WinHookPatch.c

Abstract:

    Prepare executable slabs before suspending the target. Installation
    and rollback use aligned compare exchanges on the original image.

--*/

#include "WinHookAgent.h"
#include "WinHookPlan.h"
#include "WinHookPdata.h"
#include <psapi.h>

#define PH_SLOTS 256
#define PH_MAX_THREADS 16384
#define PH_PAGE_BYTES 4096u

#if PH_HOOK_ARM64
typedef struct _PH_ARM64_RUNTIME_FUNCTION {
    ULONG BeginAddress;
    ULONG UnwindData;
} PH_ARM64_RUNTIME_FUNCTION, *PPH_ARM64_RUNTIME_FUNCTION;
typedef const PH_ARM64_RUNTIME_FUNCTION *PCPH_ARM64_RUNTIME_FUNCTION;

typedef struct _PH_SLOT {
    ULONG Entry[5];
    ULONG Ordinal;
    ULONG64 Thunk;
    BYTE Code[96];
} PH_SLOT, *PPH_SLOT;
typedef const PH_SLOT *PCPH_SLOT;

C_ASSERT(FIELD_OFFSET(PH_SLOT, Code) == 32);
#else
typedef const MEMORY_BASIC_INFORMATION *PCMEMORY_BASIC_INFORMATION;
typedef const RUNTIME_FUNCTION *PCRUNTIME_FUNCTION;

typedef struct _PH_SLOT {
    BYTE Call[6];
    BYTE Skip[2];
    ULONG64 Thunk;
    ULONG Ordinal;
    BYTE Code[96];
    BYTE Unwind[132];
} PH_SLOT, *PPH_SLOT;
typedef const PH_SLOT *PCPH_SLOT;
#endif

typedef struct _PH_SLAB PH_SLAB, *PPH_SLAB;
typedef const PH_SLAB *PCPH_SLAB;

struct _PH_SLAB {
    PPH_SLAB Next;
    ULONG Count;
    ULONG Capacity;
    SIZE_T Bytes;
    PPH_SLOT Slots;
#if !PH_HOOK_ARM64
    BOOL Registered;
    PRUNTIME_FUNCTION Functions;
#endif
};

typedef struct _PH_PATCH {
    PBYTE Address;
    BYTE Original[8];
    BYTE Detour[8];
    ULONG Length;
    ULONG Stolen;
    BOOL Installed;
} PH_PATCH, *PPH_PATCH;
typedef const PH_PATCH *PCPH_PATCH;

typedef struct _PH_SUSPENDED {
    HANDLE Handle;
    DWORD Id;
    ULONG64 Rip;
    ULONG64 Rsp;
} PH_SUSPENDED, *PPH_SUSPENDED;
typedef const PH_SUSPENDED *PCPH_SUSPENDED;

typedef
LONG
(NTAPI *PPH_GET_NEXT_THREAD)(
    _In_ HANDLE Process,
    _In_opt_ HANDLE Previous,
    _In_ ACCESS_MASK Access,
    _In_ ULONG Attributes,
    _In_ ULONG Flags,
    _Out_ PHANDLE Thread
    );

static PPH_GET_NEXT_THREAD PhNextThread;
static PPH_SLAB PhSlabs;
static PPH_SLAB PhRecent;
static ULONG PhSlabCapacity = PH_SLOTS;
static PH_CODE_INDEX PhSlabIndex;
static PH_CODE_INDEX PhPadIndex;
static PPH_PATCH PhPatches;
static ULONG PhPatchCount;
static PPH_SUSPENDED PhSuspended;
static ULONG PhSuspendedCount;
ULONG PhAgentSize;
static volatile LONG PhArmed;

static
BOOL
PhReachable(
    _In_ ULONG_PTR Address,
    _In_ ULONG_PTR Slot
    )
{
#if PH_HOOK_ARM64
    return Slot >= Address ? Slot - Address < (1ull << 27) :
                             Address - Slot <= (1ull << 27);
#else
    return Slot >= Address ? Slot - Address <= INT32_MAX :
                             Address - Slot <= (1ull << 31);
#endif
}

static
SIZE_T
PhSlabBytes(
    _In_ ULONG Capacity
    )
{
    SIZE_T Bytes = sizeof(PH_SLAB) + Capacity * sizeof(PH_SLOT);

#if !PH_HOOK_ARM64
    Bytes += Capacity * sizeof(RUNTIME_FUNCTION);
#endif
    return Bytes;
}

static
PPH_SLAB
PhAllocateSlab(
    _In_ ULONG_PTR Start,
    _In_ ULONG Capacity
    )
{
    PPH_SLAB Slab;
    SIZE_T Bytes = PhSlabBytes(Capacity);
#if defined(_M_ARM64EC)
    //
    // Windows uses the EC page bitmap to resume interrupted code.
    // A plain allocation could resume in the x64 emulator.
    //

    MEM_EXTENDED_PARAMETER Parameter = { 0 };

    Parameter.Type = MemExtendedParameterAttributeFlags;
    Parameter.ULong64 = MEM_EXTENDED_PARAMETER_EC_CODE;
    Slab = VirtualAlloc2(GetCurrentProcess(), (PVOID)Start, Bytes,
                         MEM_RESERVE, PAGE_EXECUTE_READ, &Parameter, 1);
    if (Slab && !VirtualAlloc(Slab, Bytes, MEM_COMMIT, PAGE_READWRITE)) {
        VirtualFree(Slab, 0, MEM_RELEASE);
        Slab = NULL;
    }
#else
    Slab = VirtualAlloc((PVOID)Start, Bytes, MEM_COMMIT | MEM_RESERVE,
                        PAGE_READWRITE);
#endif
    if (Slab) {
        Slab->Next = PhSlabs;
        Slab->Bytes = Bytes;
        Slab->Capacity = Capacity;
        Slab->Slots = (PPH_SLOT)(Slab + 1);
#if !PH_HOOK_ARM64
        Slab->Functions = (PRUNTIME_FUNCTION)(Slab->Slots + Capacity);
#endif
        PhRecent = PhSlabs = Slab;
    }
    return Slab;
}

static
PPH_SLAB
PhNearSlab(
    _In_ ULONG_PTR Entry
    )
{
    PPH_SLAB Slab;
    MEMORY_BASIC_INFORMATION Region;
    ULONG_PTR Cursor;
    ULONG_PTR Start;
    ULONG_PTR End;
    ULONG Capacity;
    SIZE_T Bytes;
    BOOL Lower;
#if PH_HOOK_ARM64
    //
    // B after a leading BTI.
    //

    ULONG_PTR LastPc = Entry + 4;
#else
    //
    // End of a five-byte JMP.
    //

    ULONG_PTR LastPc = Entry + 5;
#endif

    Slab = PhRecent;
    if (Slab && Slab->Count < Slab->Capacity &&
        PhReachable(LastPc, (ULONG_PTR)Slab) &&
        PhReachable(Entry, (ULONG_PTR)Slab + Slab->Bytes)) {
        return Slab;
    }
    for (Slab = PhSlabs; Slab; Slab = Slab->Next) {
        if (Slab->Count < Slab->Capacity &&
            PhReachable(LastPc, (ULONG_PTR)Slab) &&
            PhReachable(Entry, (ULONG_PTR)Slab + Slab->Bytes)) {
            PhRecent = Slab;
            return Slab;
        }
    }

    //
    // Prefer the next allocation granule after the last arena. A new
    // x64 arena holds up to 16 times the original 256 slots under
    // one sorted function table. Retry with 256 on fragmented maps.
    //

    if (PhSlabs) {
        Start = ((ULONG_PTR)PhSlabs + PhSlabs->Bytes + 65535) &
                ~(ULONG_PTR)65535;
        if (PhReachable(LastPc, Start) &&
            PhReachable(Entry, Start + PhSlabBytes(PhSlabCapacity))) {
            Slab = PhAllocateSlab(Start, PhSlabCapacity);
            if (Slab) {
                return Slab;
            }
        }
    }
    Lower = FALSE;
    Cursor = Entry;
    for (;;) {
        if (!PhReachable(Entry, Cursor) ||
            !VirtualQuery((PVOID)Cursor, &Region, sizeof(Region))) {
            if (Lower) {
                break;
            }
            Lower = TRUE;
            Cursor = Entry;
            continue;
        }
        End = (ULONG_PTR)Region.BaseAddress + Region.RegionSize;
        if (Region.State == MEM_FREE) {
            Capacity = PhSlabCapacity;
            for (;;) {
                Bytes = PhSlabBytes(Capacity);
                Start = (ULONG_PTR)Region.BaseAddress;
                if (Lower && Region.RegionSize >= Bytes) {
                    Start = (End - Bytes) & ~(ULONG_PTR)65535;
                } else {
                    Start = (Start + 65535) & ~(ULONG_PTR)65535;
                }
                if (Start >= (ULONG_PTR)Region.BaseAddress &&
                    End >= Start + Bytes && PhReachable(LastPc, Start) &&
                    PhReachable(Entry, Start + Bytes)) {
                    Slab = PhAllocateSlab(Start, Capacity);
                    if (Slab) {
                        return Slab;
                    }
                }
                if (Capacity == PH_SLOTS) {
                    break;
                }
                Capacity = PH_SLOTS;
            }
        }
        if (End <= Cursor) {
            break;
        }
        if (Lower) {
            //
            // VirtualQuery reports free space from the queried page
            // upwards. Visit each possible aligned allocation start.
            //

            Cursor = (ULONG_PTR)Region.BaseAddress;
            if (!Cursor) {
                break;
            }
            Cursor = (Cursor - 1) & ~(ULONG_PTR)65535;
        } else {
            Cursor = End;
        }
    }
    return NULL;
}

typedef struct _PH_IMAGE_INDEX PH_IMAGE_INDEX, *PPH_IMAGE_INDEX;
typedef const PH_IMAGE_INDEX *PCPH_IMAGE_INDEX;

struct _PH_IMAGE_INDEX {
    PPH_IMAGE_INDEX Next;
    PBYTE Base;
    PH_PDATA_INDEX Pdata;
    BOOL Blocked;
};

typedef struct _PH_PREPARE {
    HMODULE Ntdll;
    HMODULE KernelBase;
    HMODULE Kernel32;
    MEMORY_BASIC_INFORMATION Code;
    MEMORY_BASIC_INFORMATION Unwind;
    PPH_IMAGE_INDEX Images;
} PH_PREPARE, *PPH_PREPARE;
typedef const PH_PREPARE *PCPH_PREPARE;

static
BOOL
PhQueryRegion(
    _Inout_ PMEMORY_BASIC_INFORMATION Cache,
    _In_ PCVOID Address
    )
{
    if ((ULONG_PTR)Address - (ULONG_PTR)Cache->BaseAddress <
        Cache->RegionSize) {
        return TRUE;
    }
    if (!VirtualQuery(Address, Cache, sizeof(*Cache))) {
        Cache->RegionSize = 0;
        return FALSE;
    }
    return TRUE;
}

//
// Never probe a guard page by reading it. Doing so clears the guard
// even if an exception handler catches the fault. A table can span
// adjacent readable regions with different page protections.
//

static
BOOL
PhMetadataReadable(
    _Inout_ PVOID Context,
    _In_ PCVOID Address,
    _In_ SIZE_T Size
    )
{
    PMEMORY_BASIC_INFORMATION Cache = Context;
    PCBYTE Cursor = Address;
    SIZE_T Remaining;

    while (Size) {
        if (!PhQueryRegion(Cache, Cursor) || Cache->State != MEM_COMMIT ||
            (Cache->Protect & (PAGE_GUARD | PAGE_NOACCESS | PAGE_EXECUTE))) {
            return FALSE;
        }
        Remaining = Cache->RegionSize -
                    ((ULONG_PTR)Cursor - (ULONG_PTR)Cache->BaseAddress);
        if (Remaining >= Size) {
            break;
        }
        Size -= Remaining;
        Cursor += Remaining;
    }
    return TRUE;
}

//
// Cache failed builds too. SizeOfImage bounds RVAs but does not promise
// that every page is readable (discarded sections, for example).
//

static
_Success_(return != 0)
BOOL
PhImageIndex(
    _Inout_ PPH_PREPARE Prepare,
    _In_ PBYTE Base,
    _Out_ PCPH_PDATA_INDEX *Pdata
    )
{
    PPH_IMAGE_INDEX Image;
    MODULEINFO Info = { 0 };
    MEMORY_BASIC_INFORMATION Cache = { 0 };
    PH_PDATA_READER Reader = { PhMetadataReadable, &Cache, 0 };
    BOOL Built = FALSE;

    for (Image = Prepare->Images; Image; Image = Image->Next) {
        if (Image->Base == Base) {
            *Pdata = Image->Pdata.Count ? &Image->Pdata : NULL;
            return !Image->Blocked;
        }
    }
    *Pdata = NULL;
    Image = calloc(1, sizeof(*Image));
    if (!Image) {
        return FALSE;
    }
    Image->Base = Base;
    Image->Next = Prepare->Images;
    Prepare->Images = Image;
    if (GetModuleInformation(GetCurrentProcess(), (HMODULE)Base, &Info,
                             sizeof(Info))) {
        __try {
            Built = PhBuildPdata(&Image->Pdata, Base, Info.SizeOfImage,
                                 &Reader);
        } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ||
                    GetExceptionCode() == EXCEPTION_IN_PAGE_ERROR ?
                    EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
            Image->Blocked = TRUE;
        }
    }
    if (!Built || Image->Pdata.Arm64 != PH_HOOK_ARM64) {
        //
        // On x64 a checked exception directory suffices. On Arm,
        // native lookup may read the length from any unpacked xdata
        // record. For Arm and unverified directories, only fall back
        // if the entire image is readable. This walk only runs after
        // indexing failed or returned the wrong record format.
        //

#if PH_HOOK_ARM64
        if (!Image->Blocked) {
#else
        if (!Image->Blocked && !Reader.X64TableReadable) {
#endif
            Image->Blocked = !Info.SizeOfImage ||
                !PhMetadataReadable(&Cache, Base, Info.SizeOfImage);
        }
        PhFreePdata(&Image->Pdata);
        return !Image->Blocked;
    }
    *Pdata = &Image->Pdata;
    return TRUE;
}

static
_Success_(return != NULL)
PCVOID
PhFindRuntimeFunction(
    _In_opt_ PCPH_PDATA_INDEX Pdata,
    _In_ ULONG64 Entry,
    _Out_ PULONG64 Base
    )
{
    if (!Pdata) {
        return RtlLookupFunctionEntry(Entry, Base, NULL);
    }
    *Base = (ULONG64)Pdata->Image;
    return PhLookupPdata(Pdata, (ULONG)(Entry - *Base));
}

#if PH_HOOK_ARM64
//
// A caller can hold its return in X19 while a hooked callee holds a
// different return in LR. Give each shadow depth a distinct address so
// a register or spill identifies its owner. All pads branch directly to
// the same exit thunk and share the protection and lifetime of the slabs.
//

ULONG64 PhArm64ExitBase;

static
BOOL
PhPrepareArm64Exits(
    VOID
    )
{
    PPH_SLAB Slab;
    ULONG64 Target;
    ULONG64 Address;
    ULONG Index;
    ULONG Code[2];

    C_ASSERT(sizeof(Code) == sizeof(ULONG64));
    C_ASSERT(PH_SHADOW_SIZE * sizeof(Code) <= PH_SLOTS * sizeof(PH_SLOT));

    Target = (ULONG64)PhWinHookExitThunk;
    Slab = PhNearSlab(Target);
    if (!Slab) {
        return FALSE;
    }
    Slab->Count = (PH_SHADOW_SIZE * sizeof(Code) + sizeof(PH_SLOT) - 1) /
                  sizeof(PH_SLOT);
    PhArm64ExitBase = (ULONG64)Slab->Slots;
    for (Index = 0; Index < PH_SHADOW_SIZE; Index++) {
        Address = PhArm64ExitBase + Index * sizeof(Code);
        if (!PhReachable(Address + 4, Target)) {
            return FALSE;
        }

        //
        // Emit BTI c followed by a direct branch to the exit thunk.
        //

        Code[0] = 0xd503245f;
        Code[1] = 0x14000000 | (ULONG)(((Target - (Address + 4)) >> 2) &
                                      0x03ffffff);
        memcpy((PVOID)Address, Code, sizeof(Code));
    }
    return TRUE;
}

//
// Unwind codes are variable length, but each operation before end describes
// one instruction. Track the SP adjustment separately from instruction bytes.
// An epilog can share a suffix of another sequence, including its end.
//

static
_Success_(return != 0)
BOOL
PhWalkArm64Unwind(
    _In_reads_bytes_(Size) PCBYTE Codes,
    _In_ ULONG Size,
    _In_ ULONG Index,
    _Out_ PULONG Bytes,
    _Out_ PULONG64 Stack,
    _Out_ PBOOL HasFramePointer
    )
{
    ULONG Op;
    ULONG First;
    ULONG Second;

    *Bytes = 0;
    *Stack = 0;
    *HasFramePointer = FALSE;
    while (Index < Size) {
        Op = Codes[Index++];
        if (Op == 0xe4) {
            return TRUE;
        }
        *Bytes += 4;

        //
        // The first four ranges encode alloc_s, save_r19r20_x,
        // save_fplr and save_fplr_x. Skip save_fplr since it preserves SP.
        //

        if (Op < 0x20) {
            *Stack += Op * 16;
        } else if (Op < 0x40) {
            *Stack += (Op & 31) * 8;
        } else if (Op < 0x80) {
            continue;
        } else if (Op < 0xc0) {
            *Stack += ((Op & 63) + 1) * 8;
        } else if (Op < 0xdf) {
            if (Index == Size) {
                return FALSE;
            }
            First = Codes[Index++];
            if (Op < 0xc8) {
                *Stack += (((Op & 7) << 8) | First) * 16;
            } else if ((Op >= 0xcc && Op <= 0xcf) ||
                       Op == 0xda || Op == 0xdb) {
                *Stack += ((First & 63) + 1) * 8;
            } else if (Op == 0xd4 || Op == 0xd5 || Op == 0xde) {
                *Stack += ((First & 31) + 1) * 8;
            }
        } else if (Op == 0xe0) {
            if (Size - Index < 3) {
                return FALSE;
            }
            *Stack += ((Codes[Index] << 16) | (Codes[Index + 1] << 8) |
                       Codes[Index + 2]) * 16;
            Index += 3;
        } else if (Op == 0xe1 || Op == 0xe2) {
            *HasFramePointer = TRUE;
            if (Op == 0xe2) {
                Index++;
            }
        } else if (Op == 0xe7) {
            if (Size - Index < 2) {
                return FALSE;
            }
            First = Codes[Index++];
            Second = Codes[Index++];
            if ((First & 0x80) || (Second >> 6) == 3) {
                return FALSE;
            }
            //
            // save_any_reg encodes 0pxrrrrr. Bit x selects writeback,
            // always in 16-byte units, even for a single X or D register.
            //

            if (First & 0x20) {
                *Stack += ((Second & 63) + 1) * 16;
            }
        } else if (Op != 0xe3 && Op != 0xe6 && Op != 0xfc) {
            //
            // Reject end_c fragments, clear_unwound_to_call, special
            // frames and unknown operations. Accept nop, save_next and
            // pac_sign_lr as single instructions with no stack effect.
            //

            return FALSE;
        }
    }
    return FALSE;
}

//
// Even with the EC SDK's twelve-byte RUNTIME_FUNCTION typedef, the native
// lookup returns pairs of DWORDs. A handler limits the relocated prefix
// to the prologue. Fragments and helpers with unbalanced returns are unsafe
// for the shadow stack even when there is no handler.
//

static
BOOL
PhUnwindPrefixArm64(
    _In_opt_ PCPH_PDATA_INDEX Pdata,
    _Inout_ PMEMORY_BASIC_INFORMATION Cache,
    _In_ ULONG64 Entry,
    _In_ ULONG ByteSize,
    _In_ ULONG Prefix
    )
{
    PCPH_ARM64_RUNTIME_FUNCTION Function;
    ULONG64 Base;
    ULONG64 Available;
    PULONG Data;
    PULONG Scopes;
    ULONG Header;
    ULONG Epilogs;
    ULONG Words;
    PCBYTE Codes;
    ULONG Count;
    ULONG Index;
    ULONG Start;
    ULONG PrologBytes;
    ULONG EpilogBytes;
    ULONG64 PrologStack;
    ULONG64 EpilogStack;
    BOOL PrologFp;
    BOOL EpilogFp;
    BOOL PackedEpilog;

    Function = PhFindRuntimeFunction(Pdata, Entry, &Base);
    if (!Function) {
        return TRUE;
    }
    if (Base + Function->BeginAddress != Entry) {
        return FALSE;
    }
    if (Function->UnwindData & 3) {
        return (Function->UnwindData & 3) == 1;
    }
    Data = (PULONG)(Base + Function->UnwindData);
    if (!PhQueryRegion(Cache, Data) ||
        Cache->AllocationBase != (PVOID)Base || Cache->State != MEM_COMMIT ||
        (Cache->Protect & (PAGE_NOACCESS | PAGE_GUARD))) {
        return FALSE;
    }
    Available = ((ULONG64)Cache->BaseAddress + Cache->RegionSize -
                 (ULONG64)Data) / sizeof(ULONG);
    Header = *Data++;
    Available--;
    if (Header & (3u << 18)) {
        return FALSE;
    }
    PackedEpilog = (Header & (1u << 21)) != 0;
    Epilogs = (Header >> 22) & 31;
    Words = Header >> 27;
    if (!Words && !Epilogs) {
        if (PackedEpilog || !Available) {
            return FALSE;
        }
        Epilogs = *Data & 0xffff;
        Words = (*Data++ >> 16) & 0xff;
        Available--;
    }
    Scopes = Data;
    Count = PackedEpilog ? 0 : Epilogs;
    if (!Words || Count + Words > Available) {
        return FALSE;
    }
    Codes = (PCBYTE)(Scopes + Count);
    if (!PhWalkArm64Unwind(Codes, Words * 4, 0, &PrologBytes, &PrologStack,
                           &PrologFp) ||
        ((Header & (1u << 20)) && Prefix > PrologBytes)) {
        return FALSE;
    }

    Count = PackedEpilog ? 1 : Epilogs;
    for (Index = 0; Index < Count; Index++) {
        Start = PackedEpilog ? Epilogs : Scopes[Index] >> 22;
        if (!PhWalkArm64Unwind(Codes, Words * 4, Start, &EpilogBytes,
                               &EpilogStack, &EpilogFp)) {
            return FALSE;
        }
        //
        // Restoring SP from FP can subsume part of the allocation. Still
        // reject a push or pop on just one side of the call.
        //

        if (PrologFp || EpilogFp) {
            if ((PrologStack != 0) != (EpilogStack != 0)) {
                return FALSE;
            }
        } else if (PrologStack != EpilogStack) {
            return FALSE;
        }
    }

    //
    // A stack-pushing helper can return without describing an epilog.
    // Account for indirect returns via BR as well as RET. Respect both
    // known extents and allow functions with no apparent return.
    //

    if (!Count && PrologStack) {
        ULONG Instruction;

        Count = min(ByteSize / 4, Header & 0x3ffff);
        for (Index = 0; Index < Count; Index++) {
            Instruction = ((PULONG)Entry)[Index];
            //
            // A direct branch can reach a shared return outside this
            // record. Compute its instruction index modulo 26 bits so
            // backward branches within the record remain valid.
            //

            if (((Instruction & 0xfc000000) == 0x14000000 &&
                 ((Index + Instruction) & 0x03ffffff) >= Count) ||
                (Instruction & 0xfffffc1f) == 0xd65f0000 ||
                (Instruction & 0xfffffc1f) == 0xd61f0000 ||
                Instruction == 0xd65f0bff || Instruction == 0xd65f0fff) {
                return FALSE;
            }
        }
    }
    return TRUE;
}
#else
//
// The call stub is a leaf with no frame of its own. During the relocated
// prefix, describe completed prologue operations using the source unwind
// instruction boundaries. A prologue is outside the language handler's
// scope. Never move body instructions covered by such a handler into a
// slab without its handler and image-relative data.
//

static
BOOL
PhUnwindPrefix(
    _In_opt_ PCPH_PDATA_INDEX Pdata,
    _In_ ULONG64 Entry,
    _Inout_ PPH_SLOT Slot,
    _In_ ULONG Stolen,
    _In_ PCPH_WIN_RELOCATION Info
    )
{
    ULONG64 Base;
    PCRUNTIME_FUNCTION Function;
    PCBYTE Data;
    ULONG Index;
    ULONG Words;
    ULONG Offset;
    ULONG Used;
    ULONG Count;

    ZeroMemory(Slot->Unwind, sizeof(Slot->Unwind));
    Slot->Unwind[0] = 1;
    Function = PhFindRuntimeFunction(Pdata, Entry, &Base);
    if (!Function) {
        return TRUE;
    }
    if (Base + Function->BeginAddress != Entry) {
        return FALSE;
    }
    Data = (PCBYTE)(Base + Function->UnwindData);
    if (!Pdata) {
        MEMORY_BASIC_INFORMATION Cache = { 0 };

        //
        // The guarded record that prevented indexing may belong to
        // this very candidate. Never read it on the native path either.
        //

        if (!PhMetadataReadable(&Cache, Data, 4) ||
            !PhMetadataReadable(&Cache, Data, 4 + Data[2] * 2)) {
            return FALSE;
        }
    }
    if ((Data[0] & 7) != 1 || (Data[0] & 0x20) ||
        ((Data[0] & 0x18) && Stolen > Data[1])) {
        return FALSE;
    }
    Used = 0;
    Count = Data[2];
    for (Index = 0; Index < Count; Index += Words) {
        ULONG Op;
        ULONG Detail;

        Offset = Data[4 + Index * 2];
        Op = Data[5 + Index * 2] & 15;
        Detail = Data[5 + Index * 2] >> 4;
        Words = 1;
        if (Op == 1) {
            Words += Detail ? 2 : 1;
        } else if (Op == 4 || Op == 8) {
            Words++;
        } else if (Op == 5 || Op == 9) {
            Words += 2;
        }
        if (Index + Words > Count) {
            return FALSE;
        }
        if (Offset > Stolen) {
            continue;
        }
        if (!Info->EndOffset[Offset] || Used + Words > 64) {
            return FALSE;
        }
        if (Op == 3) {
            Slot->Unwind[3] = Data[3];
        }
        memcpy(Slot->Unwind + 4 + Used * 2, Data + 4 + Index * 2, Words * 2);
        Slot->Unwind[4 + Used * 2] = Info->EndOffset[Offset];
        Used += Words;
    }
    Slot->Unwind[1] = Info->EndOffset[min(Stolen, Data[1])];
    Slot->Unwind[2] = (BYTE)Used;
    return TRUE;
}

//
// A neighboring instruction can end in 90h or CCh. Require a known
// function end before the five free bytes. Allow additional unclaimed
// INT3 padding up to the usual 16-byte alignment boundary. Never infer
// ownership from a run of padding bytes alone.
//

static
ULONG
PhHotpatchPad(
    _In_opt_ PCPH_PDATA_INDEX Pdata,
    _In_ PCBYTE Entry,
    _In_ PCMEMORY_BASIC_INFORMATION Region
    )
{
    ULONG64 Base;
    PCRUNTIME_FUNCTION Previous;
    ULONG Distance;
    ULONG_PTR Available;
    PCBYTE Cursor;

    //
    // VirtualQuery starts at the page containing the query address.
    // Preserve that boundary even on a cache hit from an earlier page.
    //

    Available = (ULONG_PTR)Entry & (PH_PAGE_BYTES - 1);
    if (Pdata) {
        return PhPdataPad(Pdata, (ULONG)(Entry - Pdata->Image), Available);
    }
    for (Distance = 1; Distance <= 16 && Distance <= Available; Distance++) {
        Cursor = Entry - Distance;
        if (Distance <= 5 && *Cursor != 0xcc && *Cursor != 0x90) {
            break;
        }
        Previous = RtlLookupFunctionEntry((ULONG64)Cursor, &Base, NULL);
        if (Previous) {
            if (Distance > 5 && Base == (ULONG64)Region->AllocationBase &&
                Base + Previous->EndAddress == (ULONG64)Cursor + 1) {
                return 5;
            }
            break;
        }
        if (Distance > 5 && *Cursor != 0xcc) {
            break;
        }
    }
    return 0;
}

#endif

static
_Success_(return == PH_HOOK_SKIP_NONE)
ULONG
PhPreparePatch(
    _Inout_ PPH_PREPARE Prepare,
    _In_ PCPH_WIN_HOOK_FUNCTION Function,
    _In_ ULONG ShadowStackEnabled,
    _Out_ PPH_PATCH Patch
    )
{
    PMEMORY_BASIC_INFORMATION Region = &Prepare->Code;
    PCPH_PDATA_INDEX Pdata;
    PPH_SLAB Slab;
    PPH_SLOT Slot;
    PBYTE Entry;
    PBYTE Image;
#if PH_HOOK_ARM64
    PH_ARM64_PROLOGUE_PLAN Plan;
    ULONG Branch;
#else
    PH_X64_PROLOGUE_PLAN Plan;
    PH_WIN_RELOCATION Info;
    PRUNTIME_FUNCTION Runtime;
    ULONG Pad;
    LONG Distance;
#endif

    Entry = (PBYTE)Function->EntryVa;
    if (!PhQueryRegion(Region, Entry) ||
        Region->State != MEM_COMMIT || Region->Type != MEM_IMAGE ||
        !(Region->Protect & (PAGE_EXECUTE_READ | PAGE_EXECUTE_WRITECOPY |
                            PAGE_EXECUTE_READWRITE)) ||
        (Region->Protect & PAGE_GUARD)) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }
#if defined(_M_ARM64EC)
    //
    // A mixed module can contain x64 code even when its process is EC.
    // Check the actual page, including for caller-supplied addresses.
    //

    if (!RtlIsEcCode((DWORD64)Entry)) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }
#endif
    Image = Region->AllocationBase;
    if (Image == (PBYTE)PhAgentModule ||
        Image == (PBYTE)Prepare->Ntdll ||
        Image == (PBYTE)Prepare->KernelBase ||
        Image == (PBYTE)Prepare->Kernel32) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }
    if (Function->ByteSize > Region->RegionSize -
        ((ULONG_PTR)Entry - (ULONG_PTR)Region->BaseAddress)) {
        return PH_HOOK_SKIP_TOO_SMALL;
    }
    Slab = PhNearSlab((ULONG_PTR)Entry);
    if (!Slab) {
        return PH_HOOK_SKIP_NO_SLAB;
    }
    if (!PhImageIndex(Prepare, Image, &Pdata)) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }
    Slot = &Slab->Slots[Slab->Count];
#if PH_HOOK_ARM64
    UNREFERENCED_PARAMETER(ShadowStackEnabled);
    if (PhWinPlanArm64PrologueHook(Entry, Function->ByteSize, (ULONG64)Entry,
                                  (ULONG64)Slot, (ULONG64)Slot->Code, &Plan)) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }
    if (Plan.SkipReason) {
        return Plan.SkipReason;
    }
    //
    // The live patch is one atomic instruction. Never overwrite a second
    // instruction or consume X16 before the thunk has saved it.
    //

    if (!Plan.UsesNearBranch) {
        return PH_HOOK_SKIP_NO_SLAB;
    }
    if (!PhUnwindPrefixArm64(Pdata, &Prepare->Unwind, (ULONG64)Entry,
                             Function->ByteSize,
                             Plan.PatchOffset + Plan.StolenBytes)) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }

    //
    // Emit the entry sequence in order.
    //
    //     stp x16, x30, [sp, #-16]!
    //     ldr x16, [pc, #20]
    //     blr x16
    //     ldp x16, x30, [sp], #16
    //     b Slot->Code
    //

    Slot->Entry[0] = 0xa9bf7bf0;
    Slot->Entry[1] = 0x580000b0;
    Slot->Entry[2] = 0xd63f0200;
    Slot->Entry[3] = 0xa8c17bf0;
    Slot->Entry[4] = 0x14000004;
    Slot->Ordinal = Function->Ordinal;
    Slot->Thunk = (ULONG64)PhWinHookEntryThunk;
    memcpy(Slot->Code, Plan.RelocatedCode, Plan.RelocatedBytes);
    Slab->Count++;

    Patch->Address = Entry + Plan.PatchOffset;
    Patch->Length = Patch->Stolen = Plan.StolenBytes;
    Branch = (ULONG)(((ULONG64)Slot - (ULONG64)Patch->Address) >> 2);
    Branch = 0x14000000 | (Branch & 0x03ffffff);
    memcpy(Patch->Original, Patch->Address, sizeof(Branch));
    memcpy(Patch->Detour, &Branch, sizeof(Branch));
#else
    Pad = PhHotpatchPad(Pdata, Entry, Region);
    Info.ShadowStackEnabled = ShadowStackEnabled;
    if (PhWinPlanX64PrologueHook(Entry, Function->ByteSize, Pad, Entry - Pad,
                                (ULONG64)Entry, (ULONG64)Slot->Code,
                                &Plan, &Info)) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }
    if (Plan.SkipReason) {
        return Plan.SkipReason;
    }
    if (!PhUnwindPrefix(Pdata, (ULONG64)Entry, Slot, Plan.StolenBytes, &Info)) {
        return PH_HOOK_SKIP_UNSUPPORTED_INSN;
    }

    //
    // call [rip+2], jmp short body, dq entry thunk, dd ordinal, body.
    // The thunk locates the ordinal relative to the call continuation.
    //

    Slot->Call[0] = 0xff;
    Slot->Call[1] = 0x15;
    Slot->Call[2] = 2;
    Slot->Skip[0] = 0xeb;
    Slot->Skip[1] = 12;
    Slot->Thunk = (ULONG64)PhWinHookEntryThunk;
    Slot->Ordinal = Function->Ordinal;
    memcpy(Slot->Code, Plan.RelocatedCode, Plan.RelocatedBytes);
    Runtime = &Slab->Functions[Slab->Count++];
    Runtime->BeginAddress = (DWORD)(Slot->Code - (PBYTE)Slab);
    Runtime->EndAddress = Runtime->BeginAddress + Plan.RelocatedBytes;
    Runtime->UnwindData = (DWORD)(Slot->Unwind - (PBYTE)Slab);

    Patch->Address = Entry - (Plan.UsesHotpatchPrePad ? 5 : 0);
    Patch->Length = Plan.UsesHotpatchPrePad ? 7 : 5;
    Patch->Stolen = Plan.StolenBytes + (Plan.UsesHotpatchPrePad ? 5 : 0);
    memcpy(Patch->Original, Patch->Address, Patch->Length);
    Distance = (LONG)((PBYTE)Slot - (Patch->Address + 5));
    Patch->Detour[0] = 0xe9;
    memcpy(Patch->Detour + 1, &Distance, sizeof(Distance));
    Patch->Detour[5] = 0xeb;
    Patch->Detour[6] = 0xf9;
#endif
    return PH_HOOK_SKIP_NONE;
}

static
VOID
PhResume(
    VOID
    )
{
    HANDLE Thread;

    while (PhSuspendedCount) {
        Thread = PhSuspended[--PhSuspendedCount].Handle;
        ResumeThread(Thread);
        CloseHandle(Thread);
    }
}

//
// In-place heapsort avoids CRT calls with target threads frozen. Move
// complete records so stack pointers and handles stay with their PCs.
//

static
VOID
PhSortSuspended(
    VOID
    )
{
    ULONG Limit = PhSuspendedCount;
    ULONG Parent = Limit / 2;
    ULONG Index;
    ULONG Child;
    PH_SUSPENDED State;

    while (Limit > 1) {
        if (Parent) {
            Index = --Parent;
            State = PhSuspended[Index];
        } else {
            Index = 0;
            State = PhSuspended[--Limit];
            PhSuspended[Limit] = PhSuspended[0];
        }
        while ((Child = 2 * Index + 1) < Limit) {
            if (Child + 1 < Limit &&
                PhSuspended[Child].Rip < PhSuspended[Child + 1].Rip) {
                Child++;
            }
            if (PhSuspended[Child].Rip <= State.Rip) {
                break;
            }
            PhSuspended[Index] = PhSuspended[Child];
            Index = Child;
        }
        PhSuspended[Index] = State;
    }
}

//
// Use the kernel thread iterator to avoid taking a heap or loader lock
// while another thread is suspended. Repeat to catch threads created
// during the first pass. All error paths resume every acquired thread.
//

static
BOOL
PhSuspend(
    VOID
    )
{
    ULONG Before;
    ULONG Index;
    DWORD Self;
    DWORD Id;
    HANDLE Previous;
    HANDLE Thread;
    BOOL Owned;
    LONG Status;
    CONTEXT Context;
    PPH_SUSPENDED State;

    Self = GetCurrentThreadId();
    do {
        Before = PhSuspendedCount;
        Previous = NULL;
        Owned = FALSE;
        for (;;) {
            Status = PhNextThread(GetCurrentProcess(), Previous,
                                  THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
                                  THREAD_QUERY_LIMITED_INFORMATION,
                                  0, 0, &Thread);
            if (Previous && !Owned) {
                CloseHandle(Previous);
            }
            if (Status == (LONG)0x8000001a) {
                break;
            }
            if (Status < 0) {
                PhResume();
                return FALSE;
            }
            Previous = Thread;
            Owned = FALSE;
            Id = GetThreadId(Thread);
            if (Id == Self) {
                continue;
            }
            for (Index = 0; Index < Before; Index++) {
                if (PhSuspended[Index].Id == Id) {
                    break;
                }
            }
            if (Index < Before) {
                continue;
            }
            if (!Id || PhSuspendedCount == PH_MAX_THREADS ||
                SuspendThread(Thread) == (DWORD)-1) {
                CloseHandle(Thread);
                PhResume();
                return FALSE;
            }
            Owned = TRUE;
            State = &PhSuspended[PhSuspendedCount++];
            State->Handle = Thread;
            State->Id = Id;
#if PH_HOOK_ARM64
            Context.ContextFlags = CONTEXT_FULL;
#else
            Context.ContextFlags = CONTEXT_CONTROL;
#endif
            if (!GetThreadContext(Thread, &Context)) {
                PhResume();
                return FALSE;
            }
            State->Rip = PH_CONTEXT_PC(&Context);
            State->Rsp = PH_CONTEXT_SP(&Context);
        }
    } while (Before != PhSuspendedCount);
    PhSortSuspended();
    return TRUE;
}

static
BOOL
PhHasRip(
    _In_ PCVOID Start,
    _In_ SIZE_T Length
    )
{
    ULONG Low = 0;
    ULONG High = PhSuspendedCount;
    ULONG Mid;

    while (Low < High) {
        Mid = (Low + High) >> 1;
        if (PhSuspended[Mid].Rip < (ULONG64)Start) {
            Low = Mid + 1;
        } else {
            High = Mid;
        }
    }
    return Low < PhSuspendedCount &&
           PhSuspended[Low].Rip - (ULONG64)Start < Length;
}

static
BOOL
PhPopulateCodeIndexes(
    _Inout_updates_(Capacity) PPH_CODE_RANGE Ranges,
    _In_ ULONG Capacity
    )
{
    PPH_SLAB Slab;
    ULONG Slabs = 0;
    ULONG Pads = 0;
    ULONG Index;

    for (Slab = PhSlabs; Slab; Slab = Slab->Next) {
        if (Slabs >= Capacity) {
            return FALSE;
        }
        Ranges[Slabs].Address = (ULONG64)Slab;
        Ranges[Slabs++].Size = Slab->Bytes;
    }
    if (!PhBuildCodeIndex(&PhSlabIndex, Ranges, Slabs, 16)) {
        return FALSE;
    }
    for (Index = 0; Index < Slabs; Index++) {
        PhAddCodeRange(&PhSlabIndex, &Ranges[Index], Index);
    }
    for (Index = 0; Index < PhPatchCount; Index++) {
        if (PhPatches[Index].Length == 7) {
            if (Pads >= Capacity) {
                return FALSE;
            }
            Ranges[Pads].Address = (ULONG64)PhPatches[Index].Address;
            Ranges[Pads++].Size = 5;
        }
    }
    return PhBuildCodeIndex(&PhPadIndex, Ranges, Pads, 4);
}

static
BOOL
PhPrepareCodeIndexes(
    VOID
    )
{
    PPH_SLAB Slab;
    PPH_CODE_RANGE Ranges;
    ULONG Slabs = 0;
    ULONG Pads = 0;
    ULONG Index;
    ULONG Capacity;
    BOOL Success;

    for (Slab = PhSlabs; Slab; Slab = Slab->Next) {
        Slabs++;
    }
    for (Index = 0; Index < PhPatchCount; Index++) {
        Pads += PhPatches[Index].Length == 7;
    }
    Capacity = max(Slabs, Pads);
    if (!Capacity) {
        return TRUE;
    }
    Ranges = calloc(Capacity, sizeof(*Ranges));
    if (!Ranges) {
        return FALSE;
    }
    Success = PhPopulateCodeIndexes(Ranges, Capacity);
    free(Ranges);
    return Success;
}

BOOL
PhIsHookCode(
    _In_ ULONG64 Rip
    )
{
    ULONG Index;

    if (!ReadAcquire(&PhArmed)) {
        return FALSE;
    }
    if (Rip - (ULONG64)PhAgentModule < PhAgentSize ||
        PhLookupCode(&PhSlabIndex, Rip) != UINT32_MAX) {
        return TRUE;
    }
    Index = PhLookupCode(&PhPadIndex, Rip);
    return Index != UINT32_MAX && PhPatches[Index].Installed;
}

//
// During exception dispatch the current RIP may be in a user handler
// while the saved machine context still resumes inside a slab or thunk.
// Inspect aligned CONTEXT records on each suspended stack before
// unloading. A possible continuation delays detach until a later retry.
//

static
BOOL
PhPendingContinuation(
    VOID
    )
{
    ULONG Index;
    ULONG_PTR Cursor;
    ULONG_PTR End;
    MEMORY_BASIC_INFORMATION Region;
    PCONTEXT Saved;

    for (Index = 0; Index < PhSuspendedCount; Index++) {
        Cursor = PhSuspended[Index].Rsp;
        if (!VirtualQuery((PVOID)Cursor, &Region, sizeof(Region)) ||
            Region.State != MEM_COMMIT || Region.Protect != PAGE_READWRITE) {
            return TRUE;
        }
        End = (ULONG_PTR)Region.BaseAddress + Region.RegionSize;
        Cursor = (Cursor + 15) & ~(ULONG_PTR)15;
        for (; Cursor + sizeof(CONTEXT) <= End; Cursor += 16) {
            Saved = (PCONTEXT)Cursor;
            if ((Saved->ContextFlags & CONTEXT_CONTROL) != CONTEXT_CONTROL ||
                PH_CONTEXT_SP(Saved) < Cursor || PH_CONTEXT_SP(Saved) > End) {
                continue;
            }
            if (PhIsHookCode(PH_CONTEXT_PC(Saved))) {
                return TRUE;
            }
        }
    }
    return FALSE;
}

//
// Consecutive exchanges on one page share its writable interval. Finish
// the interval before resuming any thread, including on a detach retry.
// Both words of a crossing patch were checked in the same code region.
//

typedef struct _PH_PATCH_PAGE {
    PVOID Base;
    SIZE_T Size;
    DWORD Protection;
} PH_PATCH_PAGE, *PPH_PATCH_PAGE;
typedef const PH_PATCH_PAGE *PCPH_PATCH_PAGE;

static
VOID
PhFinishPage(
    _Inout_ PPH_PATCH_PAGE Page
    )
{
    DWORD Ignored;

    if (Page->Base) {
        VirtualProtect(Page->Base, Page->Size, Page->Protection, &Ignored);
        FlushInstructionCache(GetCurrentProcess(), Page->Base, Page->Size);
        Page->Base = NULL;
    }
}

//
// An entry can straddle an eight-byte boundary. Preserve every adjacent
// byte and compare the complete old patch before modifying either word.
// All target threads remain suspended across both exchanges.
//

static
BOOL
PhExchangePatch(
    _Inout_ PPH_PATCH_PAGE Page,
    _Inout_ PPH_PATCH Patch,
    _In_ BOOL Install
    )
{
    PBYTE Address;
    PCBYTE Expected;
    PCBYTE Source;
    PLONG64 Words;
    LONG64 Before[2];
    LONG64 After[2];
    ULONG Offset;
    ULONG Size;
    ULONG_PTR Base;
    SIZE_T Span;
    BOOL Success;

    Address = Patch->Address;
    Expected = Install ? Patch->Original : Patch->Detour;
    Source = Install ? Patch->Detour : Patch->Original;
    Offset = (ULONG)((ULONG_PTR)Address & 7);
    Words = (PLONG64)(Address - Offset);
    Size = Offset + Patch->Length <= 8 ? 8 : 16;
    Base = (ULONG_PTR)Words & ~(ULONG_PTR)(PH_PAGE_BYTES - 1);
    Span = PH_PAGE_BYTES;
    if ((ULONG_PTR)Words + Size - Base > Span) {
        Span += PH_PAGE_BYTES;
    }
    if ((ULONG_PTR)Page->Base != Base || Span > Page->Size) {
        PhFinishPage(Page);
        if (!VirtualProtect((PVOID)Base, Span, PAGE_EXECUTE_READWRITE,
                            &Page->Protection)) {
            return FALSE;
        }
        Page->Base = (PVOID)Base;
        Page->Size = Span;
    }
    memcpy(Before, Words, Size);
    Success = !memcmp((PBYTE)Before + Offset, Expected, Patch->Length);
    if (Success) {
        memcpy(After, Before, Size);
        memcpy((PBYTE)After + Offset, Source, Patch->Length);
        Success = InterlockedCompareExchange64(Words, After[0], Before[0]) ==
                  Before[0];
        if (Success && Size == 16 &&
            InterlockedCompareExchange64(Words + 1, After[1], Before[1]) !=
            Before[1]) {
            InterlockedCompareExchange64(Words, Before[0], After[0]);
            Success = FALSE;
        }
    }
    if (Success) {
        Patch->Installed = Install;
    }
    return Success;
}

LONG
PhInstallPatches(
    _Inout_ PPH_WIN_CONTROL Control
    )
{
    ULONG Index;
    ULONG Reason;
    ULONG Attempt;
    DWORD Old;
    PPH_WIN_HOOK_STATUS Status;
    PCPH_WIN_HOOK_FUNCTION Functions;
    PPH_PATCH Patch;
    PPH_SLAB Slab;
    PIMAGE_DOS_HEADER Dos;
    PIMAGE_NT_HEADERS Nt;
    PH_PATCH_PAGE Page = { 0 };
    PH_PREPARE Prepare = { 0 };
    PPH_IMAGE_INDEX Image;

    Prepare.Ntdll = GetModuleHandleW(L"ntdll.dll");
    Prepare.KernelBase = GetModuleHandleW(L"kernelbase.dll");
    Prepare.Kernel32 = GetModuleHandleW(L"kernel32.dll");
    if (!Prepare.Ntdll || !Prepare.KernelBase || !Prepare.Kernel32) {
        return PH_TELEMETRY_NOT_IMPLEMENTED;
    }
    PhNextThread = (PPH_GET_NEXT_THREAD)GetProcAddress(
        Prepare.Ntdll, "NtGetNextThread"
    );
    if (!PhNextThread) {
        return PH_TELEMETRY_NOT_IMPLEMENTED;
    }
    Dos = (PIMAGE_DOS_HEADER)PhAgentModule;
    Nt = (PIMAGE_NT_HEADERS)((PBYTE)Dos + Dos->e_lfanew);
    PhAgentSize = Nt->OptionalHeader.SizeOfImage;
    Status = &Control->Status;
    Status->CandidateFunctions = Control->Count;
    Functions = (PCPH_WIN_HOOK_FUNCTION)(Control + 1);
    PhPatches = calloc(Control->Count, sizeof(*PhPatches));
    PhSuspended = calloc(PH_MAX_THREADS, sizeof(*PhSuspended));
    if (!PhPatches || !PhSuspended) {
        return PH_TELEMETRY_NO_MEMORY;
    }
#if PH_HOOK_ARM64
    if (!PhPrepareArm64Exits()) {
        return PH_TELEMETRY_NO_MEMORY;
    }
#else
    PhSlabCapacity = min(16 * PH_SLOTS, max(PH_SLOTS, Control->Count));
#endif
    for (Index = 0; Index < Control->Count; Index++) {
        Reason = PhPreparePatch(&Prepare, &Functions[Index],
                                Control->ShadowStackEnabled,
                                &PhPatches[PhPatchCount]);
        if (Reason) {
            Status->SkippedCounts[Reason]++;
        } else {
            PhPatchCount++;
        }
    }
    while (Prepare.Images) {
        Image = Prepare.Images;
        Prepare.Images = Image->Next;
        PhFreePdata(&Image->Pdata);
        free(Image);
    }
    for (Slab = PhSlabs; Slab; Slab = Slab->Next) {
#if !PH_HOOK_ARM64
        if (Slab->Count) {
            if (!RtlAddFunctionTable(Slab->Functions, Slab->Count,
                                     (ULONG64)Slab)) {
                return PH_TELEMETRY_IO_ERROR;
            }
            Slab->Registered = TRUE;
        }
#endif
        if (!VirtualProtect(Slab, Slab->Bytes, PAGE_EXECUTE_READ, &Old) ||
            !FlushInstructionCache(GetCurrentProcess(), Slab, Slab->Bytes)) {
            return PH_TELEMETRY_IO_ERROR;
        }
#if defined(_M_ARM64EC)
        if (!RtlIsEcCode((DWORD64)Slab->Slots)) {
            return PH_TELEMETRY_IO_ERROR;
        }
#endif
    }
    if (!PhPrepareCodeIndexes()) {
        return PH_TELEMETRY_NO_MEMORY;
    }
    for (Attempt = 0; Attempt < 16; Attempt++) {
        if (PhSuspend()) {
            break;
        }
        Sleep(1);
    }
    if (Attempt == 16) {
        return PH_TELEMETRY_IO_ERROR;
    }
    for (Index = 0; Index < PhPatchCount; Index++) {
        Patch = &PhPatches[Index];
        if (PhHasRip(Patch->Address, Patch->Stolen)) {
            Status->SkippedCounts[PH_HOOK_SKIP_ACTIVE_THREAD_RIP]++;
        } else if (PhExchangePatch(&Page, Patch, TRUE)) {
            Status->HookedFunctions++;
            if (Patch->Length == 7) {
                PH_CODE_RANGE Range = { (ULONG64)Patch->Address, 5 };

                PhAddCodeRange(&PhPadIndex, &Range, Index);
                Status->HotpatchedFunctions++;
            }
        } else {
            Status->SkippedCounts[PH_HOOK_SKIP_UNSUPPORTED_INSN]++;
        }
    }
    PhFinishPage(&Page);
    InterlockedExchange(&PhArmed, TRUE);
    InterlockedExchange(&PhHooksEnabled, TRUE);
    PhResume();
    return PH_TELEMETRY_SUCCESS;
}

BOOL
PhRemovePatches(
    VOID
    )
{
    ULONG64 Start;
    ULONG Attempt;
    ULONG Index;
    PPH_SLAB Slab;
    PPH_PATCH Patch;
    BOOL Safe;
    PH_PATCH_PAGE Page = { 0 };

    //
    // First close all entry points. Resuming briefly lets threads leave
    // the thunks and relocated prefixes without admitting new entrants.
    // Keep a minimum retry window even with a 1 ms timer resolution.
    //

    Start = GetTickCount64();
    for (Attempt = 0;
         Attempt < 64 || GetTickCount64() - Start < 2500;
         Attempt++) {
        if (PhSuspend()) {
            //
            // A saved single-step RIP might resume at the hotpatch E9.
            // Check before replacing even one pre-pad with its old bytes.
            //

            if (PhHiddenContinuation() || PhPendingContinuation()) {
                PhResume();
                Sleep(Attempt < 32 ? 1 : 5);
                continue;
            }
            Safe = TRUE;
            for (Index = 0; Index < PhPatchCount; Index++) {
                Patch = &PhPatches[Index];
                if (!Patch->Installed) {
                    continue;
                }
                //
                // A thread between EB F9 and the pre-pad E9 would otherwise
                // resume on a restored INT3. Let it finish this hop first.
                //
                if ((Patch->Length == 7 && PhHasRip(Patch->Address, 5)) ||
                    !PhExchangePatch(&Page, Patch, FALSE)) {
                    Safe = FALSE;
                }
            }
            PhFinishPage(&Page);
            if (PhHasRip(PhAgentModule, PhAgentSize)) {
                Safe = FALSE;
            }
            for (Slab = PhSlabs; Safe && Slab; Slab = Slab->Next) {
                if (PhHasRip(Slab, Slab->Bytes)) {
                    Safe = FALSE;
                }
            }
            if (Safe) {
                Safe = PhRestoreThreads();
            }
            if (Safe) {
                InterlockedExchange(&PhArmed, FALSE);
            }
            PhResume();
            if (Safe) {
                return TRUE;
            }
        }
        Sleep(Attempt < 32 ? 1 : 5);
    }
    return FALSE;
}

VOID
PhFreePatches(
    VOID
    )
{
    PPH_SLAB Slab;

    PhFreeCodeIndex(&PhSlabIndex);
    PhFreeCodeIndex(&PhPadIndex);
    PhRecent = NULL;
    PhSlabCapacity = PH_SLOTS;
    while (PhSlabs) {
        Slab = PhSlabs;
        PhSlabs = Slab->Next;
#if !PH_HOOK_ARM64
        if (Slab->Registered) {
            RtlDeleteFunctionTable(Slab->Functions);
        }
#endif
        VirtualFree(Slab, 0, MEM_RELEASE);
    }
    free(PhPatches);
    free(PhSuspended);
    PhPatches = NULL;
    PhSuspended = NULL;
    PhPatchCount = 0;
}

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    classifier.bpf.c

Abstract:

    One XDP program for immutable Chm01 and CompactPilot snapshots.

--*/

#include <linux/bpf.h>
#include "bpf/bpf_helpers.h"
#include "table.h"

typedef __u8 BYTE;
typedef __u32 ULONG;
typedef __u64 ULONGLONG;

//
// Map attribute names follow the BTF loader convention. The inner map
// is read-only to programs. User space freezes it before publication.
//

struct InnerMap {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __uint(map_flags, BPF_F_RDONLY_PROG);
    __type(key, ULONG);
    __type(value, RULE_SET);
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY_OF_MAPS);
    __uint(max_entries, 1);
    __type(key, ULONG);
    __array(values, struct InnerMap);
} Active SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, ULONG);
    __type(value, VERDICTS);
} Counters SEC(".maps");

//
// XdpValid establishes the logical layout. Independently constrain
// every dynamic map access, including keys and actions. Keep the mask
// visible even when LLVM deduces a tighter range from prior checks.
//

static
__always_inline
ULONG
Word(
    _In_ const RULE_SET *Table,
    _In_ ULONGLONG Index
    )
{
    asm volatile("" : "+r"(Index));
    return Table->Words[Index & (XDP_WORDS - 1)];
}

static
__always_inline
ULONGLONG
MultiplyHigh(
    _In_ ULONGLONG Left,
    _In_ ULONGLONG Right
    )
{
    ULONGLONG A = (ULONG)Left;
    ULONGLONG B = Left >> 32;
    ULONGLONG C = (ULONG)Right;
    ULONGLONG D = Right >> 32;
    ULONGLONG Middle = ((A * C) >> 32) + (ULONG)(A * D) + (ULONG)(B * C);

    return B * D + ((A * D) >> 32) + ((B * C) >> 32) + (Middle >> 32);
}

static
__always_inline
ULONG
Candidate(
    _In_ const RULE_SET *Table,
    _In_ ULONGLONG Key
    )
{
    const XDP_HEADER *Header = &Table->Header;
    ULONGLONG Hash;
    ULONGLONG Product;
    ULONGLONG Coefficient;
    ULONGLONG Value;
    ULONGLONG Fold;
    ULONG Part;
    ULONG Remainder;
    ULONG Square;
    ULONG Skew;
    ULONG Bucket;
    ULONG Offset;
    ULONG Pilot;
    ULONG Mix;
    ULONG Slot;

    if (Header->Algorithm == XDP_CHM) {
        ULONG Shift = Header->Seed3 & 31;
        ULONG X = (ULONG)Key ^ ((ULONG)Key >> ((Header->Seed3 >> 8) & 31));
        ULONG Y = (ULONG)Key ^ ((ULONG)Key >> ((Header->Seed3 >> 16) & 31));
        ULONG First = ((X * Header->Seed1) >> Shift) & Header->Mask1;
        ULONG Second = ((Y * Header->Seed2) >> Shift) & Header->Mask1;

        return (Word(Table, First) + Word(Table, Header->Bank2 + Second)) &
               Header->Mask2;
    }

    Hash = Key ^ (Header->Seed1 | ((ULONGLONG)Header->Seed2 << 32));
    Hash = (Hash ^ (Hash >> 30)) * 0xBF58476D1CE4E5B9ULL;
    Hash = (Hash ^ (Hash >> 27)) * 0x94D049BB133111EBULL;
    Hash ^= Hash >> 31;
    Product = (Hash >> 32) * Header->Parts;
    Part = (ULONG)(Product >> 32);
    Remainder = (ULONG)Product;
    Square = (ULONG)(((ULONGLONG)Remainder * Remainder) >> 32);
    Skew = Square - (Square >> 2) + (Remainder >> 2);
    Bucket = Part * Header->Buckets +
             (ULONG)(((ULONGLONG)Skew * Header->Buckets) >> 32);
    Offset = Header->Remaps + (Bucket >> 2);
    if (Offset >= Header->IndexWords) {
        return Header->Count;
    }
    Pilot = (Word(Table, Offset) >> ((Bucket & 3) * 8)) & 255;
    Coefficient = (Pilot + 1) * 0x9E3779B97F4A7C15ULL;
    Coefficient ^= Coefficient >> 30;
    Coefficient = (Coefficient * 0xBF58476D1CE4E5B9ULL) | 1;
    Value = Hash ^ Coefficient;
    Fold = (Value * Coefficient) ^ MultiplyHigh(Value, Coefficient);
    Mix = (ULONG)(Fold >> 32) ^ (ULONG)Fold;
    Slot = Part * Header->Slots +
           (ULONG)(((ULONGLONG)Mix * Header->Slots) >> 32);
    if (Slot < Header->Count) {
        return Slot;
    }
    Offset = Slot - Header->Count;
    if (Offset >= Header->Remaps) {
        return Header->Count;
    }
    return Word(Table, Offset);
}

static
__always_inline
ULONG
Read16(
    _In_ const BYTE *Bytes
    )
{
    return ((ULONG)Bytes[0] << 8) | Bytes[1];
}

static
__always_inline
ULONG
Read32(
    _In_ const BYTE *Bytes
    )
{
    return (Read16(Bytes) << 16) | Read16(Bytes + 2);
}

static
__always_inline
ULONG
Lookup(
    _In_ const RULE_SET *Table,
    _In_ const BYTE *Frame,
    _In_ const BYTE *End
    )
{
    const XDP_HEADER *Header = &Table->Header;
    const BYTE *Ip;
    ULONG Type;
    ULONG Length;
    ULONG First;
    ULONG Second = 0;
    ULONG Third = 0;
    ULONG Fourth = 0;
    ULONG Slot;
    ULONG Base;
    ULONG Action;
    ULONG Wide = Header->Kind >= XDP_IPV6;

    if (!XdpValid(Header) || Frame + 14 > End) {
        return XDP_PASS;
    }
    Type = Read16(Frame + 12);
    Ip = Frame + 14;
    if (Type == 0x8100 || Type == 0x88A8) {
        if (Ip + 4 > End) {
            return XDP_PASS;
        }
        Type = Read16(Ip + 2);
        Ip += 4;
        if (Type == 0x8100 || Type == 0x88A8) {
            if (Ip + 4 > End) {
                return XDP_PASS;
            }
            Type = Read16(Ip + 2);
            Ip += 4;
        }
    }

    if (Header->Kind == XDP_IPV6) {
        if (Type != 0x86DD || Ip + 40 > End || (Ip[0] >> 4) != 6 ||
            Ip + 40 + Read16(Ip + 4) > End) {
            return XDP_PASS;
        }
        First = Read32(Ip + 8);
        Second = Read32(Ip + 12);
        Third = Read32(Ip + 16);
        Fourth = Read32(Ip + 20);
    } else {
        if (Type != 0x0800 || Ip + 20 > End || Ip[0] != 0x45 ||
            (Read16(Ip + 6) & 0xBFFF)) {
            return XDP_PASS;
        }
        Length = Read16(Ip + 2);
        if (Length < 20 || Ip + Length > End) {
            return XDP_PASS;
        }
        First = Read32(Ip + 12);
        if (Header->Kind == XDP_DEST) {
            First = Read32(Ip + 16);
        } else if (Header->Kind == XDP_FLOW) {
            Fourth = Ip[9];

            //
            // LLVM can infer these fixed bounds from Ip + Length.
            // The verifier needs the explicit packet pointer comparisons.
            //

            asm volatile("" : "+r"(Length));
            if (Fourth == 17) {
                ULONG UdpLength;

                if (Length < 28 || Ip + 28 > End) {
                    return XDP_PASS;
                }
                UdpLength = Read16(Ip + 24);
                if (UdpLength < 8 || UdpLength > Length - 20) {
                    return XDP_PASS;
                }
            } else if (Fourth == 6) {
                if (Length < 40 || Ip + 40 > End ||
                    Ip[32] < 0x50 || (Ip[32] >> 4) * 4 > Length - 20) {
                    return XDP_PASS;
                }
            } else {
                return XDP_PASS;
            }
            Second = Read32(Ip + 16);
            Third = Read32(Ip + 20);
        }
    }

    Slot = Candidate(Table, Wide ? XdpFold(First, Second, Third, Fourth)
                                 : First);
    if (Slot >= Header->Count) {
        return XDP_PASS;
    }
    Base = Header->IndexWords + Slot * (Wide ? 4 : 1);
    if (Word(Table, Base) != First ||
        (Wide && (Word(Table, Base + 1) != Second ||
                  Word(Table, Base + 2) != Third ||
                  Word(Table, Base + 3) != Fourth))) {
        return XDP_PASS;
    }
    Base = Header->IndexWords + Header->Count * (Wide ? 4 : 1);
    Action = Word(Table, Base + Slot);
    return Action == XDP_DROP || Action == XDP_TX ? Action : XDP_PASS;
}

SEC("xdp")
int
Classify(
    _In_ struct xdp_md *Context
    )
{
    const BYTE *Frame = (const BYTE *)(unsigned long)Context->data;
    const BYTE *End = (const BYTE *)(unsigned long)Context->data_end;
    ULONG Zero = 0;
    ULONG Action = XDP_PASS;
    PVERDICTS Stats;
    PRULE_SET Table;
    void *Inner;

    Inner = bpf_map_lookup_elem(&Active, &Zero);
    if (Inner) {
        Table = bpf_map_lookup_elem(Inner, &Zero);
        if (Table) {
            Action = Lookup(Table, Frame, End);
        }
    }
    Stats = bpf_map_lookup_elem(&Counters, &Zero);
    if (Stats) {
        __sync_fetch_and_add(&Stats->Count[Action & 3], 1);
    }
    return Action;
}

char License[] SEC("license") = "Apache 2.0";

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    classifier.bpf.c

Abstract:

    Classify the source IPv4 address of an offline Ethernet fixture.
    Include the generated constants for one immutable table at compile time.

--*/

#include <linux/bpf.h>
#include "bpf/bpf_helpers.h"

#define _In_
#define _In_reads_(Count)

typedef __u8 BYTE;
typedef __u32 ULONG;
typedef __u64 ULONGLONG;

typedef struct _RULE_SET {
    ULONG RuleCount;
    ULONG IndexWords;
    ULONG Index[INDEX_WORDS];
    ULONG Keys[RULE_COUNT];
} RULE_SET, *PRULE_SET;

//
// BTF map attribute names are defined by libbpf.
//

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, ULONG);
    __type(value, RULE_SET);
} Rules SEC(".maps");

#if USE_PILOT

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
    _In_reads_(INDEX_WORDS) const ULONG *Index,
    _In_ ULONG Key
    )
{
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

    Hash = Key ^ (SEED_ONE | ((ULONGLONG)SEED_TWO << 32));
    Hash = (Hash ^ (Hash >> 30)) * 0xBF58476D1CE4E5B9ULL;
    Hash = (Hash ^ (Hash >> 27)) * 0x94D049BB133111EBULL;
    Hash ^= Hash >> 31;
    Product = (Hash >> 32) * PARTS;
    Part = (ULONG)(Product >> 32);
    Remainder = (ULONG)Product;
    Square = (ULONG)(((ULONGLONG)Remainder * Remainder) >> 32);
    Skew = Square - (Square >> 2) + (Remainder >> 2);
    Bucket = Part * BUCKETS + (ULONG)(((ULONGLONG)Skew * BUCKETS) >> 32);
    Offset = REMAPS + (Bucket >> 2);
    if (Offset >= INDEX_WORDS) {
        return RULE_COUNT;
    }
    Pilot = (Index[Offset] >> ((Bucket & 3) * 8)) & 255;
    Coefficient = (Pilot + 1) * 0x9E3779B97F4A7C15ULL;
    Coefficient ^= Coefficient >> 30;
    Coefficient = (Coefficient * 0xBF58476D1CE4E5B9ULL) | 1;
    Value = Hash ^ Coefficient;
    Fold = (Value * Coefficient) ^ MultiplyHigh(Value, Coefficient);
    Mix = (ULONG)(Fold >> 32) ^ (ULONG)Fold;
    Slot = Part * SLOTS + (ULONG)(((ULONGLONG)Mix * SLOTS) >> 32);
    if (Slot < RULE_COUNT) {
        return Slot;
    }
    Offset = Slot - RULE_COUNT;
    if (Offset >= REMAPS) {
        return RULE_COUNT;
    }
    return Index[Offset];
}

#else

static
__always_inline
ULONG
Candidate(
    _In_reads_(INDEX_WORDS) const ULONG *Index,
    _In_ ULONG Key
    )
{
    ULONG X = Key ^ (Key >> FIRST_XOR);
    ULONG Y = Key ^ (Key >> SECOND_XOR);
    ULONG First = ((X * SEED_ONE) >> SHIFT) & HASH_MASK;
    ULONG Second = ((Y * SEED_TWO) >> SHIFT) & HASH_MASK;

    return (Index[First] + Index[SECOND_OFFSET + Second]) & INDEX_MASK;
}

#endif

SEC("xdp")
int
Classify(
    _In_ struct xdp_md *Context
    )
{
    const BYTE *Frame = (const BYTE *)(unsigned long)Context->data;
    const BYTE *End = (const BYTE *)(unsigned long)Context->data_end;
    ULONG Zero = 0;
    ULONG Length;
    ULONG Key;
    ULONG Slot;
    PRULE_SET Table;

    //
    // Accept only untagged IPv4 with no options or fragmentation.
    // The header and entire declared IP payload must be present.
    //

    if (Frame + 34 > End || Frame[12] != 8 || Frame[13] != 0 ||
        Frame[14] != 0x45 || (Frame[20] & 0xBF) || Frame[21]) {
        return XDP_PASS;
    }
    Length = ((ULONG)Frame[16] << 8) | Frame[17];
    if (Length < 20 || Frame + 14 + Length > End) {
        return XDP_PASS;
    }

    Key = ((ULONG)Frame[26] << 24) | ((ULONG)Frame[27] << 16) |
          ((ULONG)Frame[28] << 8) | Frame[29];
    Table = bpf_map_lookup_elem(&Rules, &Zero);
    if (!Table || Table->RuleCount != RULE_COUNT ||
        Table->IndexWords != INDEX_WORDS) {
        return XDP_PASS;
    }
    Slot = Candidate(Table->Index, Key);
    if (Slot >= RULE_COUNT || Table->Keys[Slot] != Key) {
        return XDP_PASS;
    }
    return XDP_DROP;
}

char License[] SEC("license") = "Apache 2.0";

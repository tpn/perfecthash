/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    table.h

Abstract:

    Shared little-endian XDP image ABI. The file omits the unused tail
    of the array value. All offsets after the header count 32-bit words.

--*/

#pragma once

#include <linux/types.h>

#ifndef _In_
#define _In_
#endif

#define XDP_MAGIC 0x50485801U
#define XDP_CHM 1U
#define XDP_PILOT 2U
#define XDP_SOURCE 1U
#define XDP_DEST 2U
#define XDP_IPV6 3U
#define XDP_FLOW 4U

#define XDP_WORDS (1U << 25)
#define XDP_MAX_VERTICES (1U << 24)
#define XDP_MAX_SLOTS 5000000U
#define XDP_MAX_REMAPS (1U << 23)

typedef struct _XDP_HEADER {
    __u32 Count;
    __u32 IndexWords;
    __u32 Magic;
    __u32 Algorithm;
    __u32 HashId;
    __u32 Kind;
    __u32 Bank1;
    __u32 Bank2;
    __u32 Parts;
    __u32 Buckets;
    __u32 Slots;
    __u32 Remaps;
    __u32 Seed1;
    __u32 Seed2;
    __u32 Seed3;
    __u32 Seed4;
    __u32 Mask1;
    __u32 Mask2;
    __u32 MaxVertices;
    __u32 MaxSlots;
    __u32 MaxRemaps;
    __u32 Reserved;
    __u64 DownsizeBitmap;
} XDP_HEADER, *PXDP_HEADER;

typedef struct _VERDICTS {
    __u64 Count[4];
} VERDICTS, *PVERDICTS;

typedef struct _RULE_SET {
    XDP_HEADER Header;
    __u32 Words[XDP_WORDS];
} RULE_SET, *PRULE_SET;

static inline __attribute__((always_inline))
__u64
XdpFold(
    _In_ __u32 First,
    _In_ __u32 Second,
    _In_ __u32 Third,
    _In_ __u32 Fourth
    )
{
    return (((__u64)First << 32) | Second) ^
           ((((__u64)Third << 32) | Fourth) * 0x9E3779B97F4A7C15ULL);
}

static inline __attribute__((always_inline))
__u64
XdpImageBytes(
    _In_ const XDP_HEADER *Header
    )
{
    __u64 Stride = Header->Kind >= XDP_IPV6 ? 5 : 2;

    return sizeof(*Header) + 4 * (Header->IndexWords + Stride * Header->Count);
}

static inline __attribute__((always_inline))
int
XdpValid(
    _In_ const XDP_HEADER *Header
    )
{
    __u64 PilotBytes;
    __u32 Bank;

    if (Header->Magic != XDP_MAGIC || Header->HashId != 4 ||
        Header->DownsizeBitmap || Header->Reserved || Header->Bank1 ||
        Header->Kind < XDP_SOURCE || Header->Kind > XDP_FLOW ||
        Header->MaxVertices != XDP_MAX_VERTICES ||
        Header->MaxSlots != XDP_MAX_SLOTS ||
        Header->MaxRemaps != XDP_MAX_REMAPS ||
        Header->Count < 2 || Header->Count > XDP_MAX_SLOTS ||
        !Header->IndexWords || XdpImageBytes(Header) > sizeof(RULE_SET)) {
        return 0;
    }
    if (Header->Algorithm == XDP_CHM) {
        Bank = Header->Bank2;
        return Header->Kind <= XDP_DEST && !Header->Parts &&
               !Header->Buckets && !Header->Slots && !Header->Remaps &&
               Bank >= Header->Count && Bank <= XDP_MAX_VERTICES / 2 &&
               !(Bank & (Bank - 1)) && Header->Mask1 == Bank - 1 &&
               Header->Mask2 == Bank - 1 && Header->IndexWords == 2 * Bank;
    }

    PilotBytes = (__u64)Header->Parts * Header->Buckets;
    return Header->Algorithm == XDP_PILOT && !Header->Bank2 &&
           Header->Parts && Header->Buckets &&
           Header->Buckets == Header->Mask1 &&
           Header->Mask2 == Header->Count - 1 &&
           Header->Remaps <= XDP_MAX_REMAPS &&
           (__u64)Header->Parts * Header->Slots ==
               Header->Count + Header->Remaps &&
           Header->IndexWords == Header->Remaps + ((PilotBytes + 3) >> 2);
}

/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    Split.h

Abstract:

    Bounded searches for one LUT6 that bisects each consecutive group
    of keys. The caller supplies Groups equal, even-sized groups from
    at most 8192 keys. A false return leaves the outputs unchanged.

--*/

#pragma once

#include <stdint.h>
#if defined(_MSC_VER)
#include <sal.h>
#else
#include <PerfectHash/no_sal2.h>
#endif

//
// Anchor selects six key bits for up to eight groups. Pins[0] selects
// the least significant address bit of the returned truth table.
//

_Success_(return)
bool
Anchor(
    _In_ uint32_t N,
    _In_ uint32_t Groups,
    _In_reads_(N) const uint32_t *Keys,
    _In_ uint32_t Seed,
    _Out_writes_(6) uint8_t *Pins,
    _Out_ uint64_t *Table
    );

//
// Prefix reserves the high Inner address bits (0, 1 or 2) for earlier
// output bits. Each of the 2^Inner consecutive slices contains an equal
// number of groups, at most 64. Pins specifies only the low address bits.
//

_Success_(return)
bool
Prefix(
    _In_ uint32_t N,
    _In_ uint32_t Groups,
    _In_reads_(N) const uint32_t *Keys,
    _In_ uint32_t Inner,
    _In_ uint32_t Seed,
    _Out_writes_(6 - Inner) uint8_t *Pins,
    _Out_ uint64_t *Table
    );

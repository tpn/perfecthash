/*++
    Copyright (c) 2026 Trent Nelson
    SPDX-License-Identifier: Apache-2.0

    A wire is a key bit (0..31) or the output of an earlier LUT (32+i).
--*/
#pragma once

#include <array>
#include <vector>
#include "Split.h"

using WIRES = std::vector<uint32_t>;

typedef struct _GATE {
    std::array<uint32_t, 6> Pins;
    uint64_t Init;
    uint32_t HardMux;
} GATE, *PGATE;

typedef struct _CIRCUIT {
    std::vector<GATE> Gates;
    WIRES Outputs;
} CIRCUIT, *PCIRCUIT;

CIRCUIT
BuildIndex(
    _In_ const std::vector<uint32_t> &Keys,
    _In_ uint32_t Seed,
    _In_ bool FallbackOnly,
    _Out_ std::vector<uint32_t> &Slots
    );

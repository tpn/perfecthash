# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from enum import StrEnum


class GoodHashFunction(StrEnum):
    """Curated hash functions for Chm01 tables.

    Each function maps a 32-bit solver key to two graph vertices. Members are
    strings, so APIs that take a hash function also accept the exact name.
    CompactPilot tables use their own mixer and ignore this choice.
    """

    MultiplyShiftR = "MultiplyShiftR"
    MultiplyShiftRX = "MultiplyShiftRX"
    Mulshrolate2RX = "Mulshrolate2RX"
    Mulshrolate4RX = "Mulshrolate4RX"
    XorShiftMultiplyRX = "XorShiftMultiplyRX"
    MultiplyXorShiftMultiplyRX = "MultiplyXorShiftMultiplyRX"


GOOD_HASH_FUNCTIONS: tuple[GoodHashFunction, ...] = tuple(GoodHashFunction)
"""Every curated hash function, in native ID order."""

GOOD_HASH_FUNCTION_NAMES: tuple[str, ...] = tuple(
    hash_function.value for hash_function in GOOD_HASH_FUNCTIONS
)
"""Names of the curated hash functions, in the same order."""

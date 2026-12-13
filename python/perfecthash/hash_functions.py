from __future__ import annotations

from enum import StrEnum


class GoodHashFunction(StrEnum):
    MultiplyShiftR = "MultiplyShiftR"
    MultiplyShiftRX = "MultiplyShiftRX"
    Mulshrolate2RX = "Mulshrolate2RX"
    Mulshrolate4RX = "Mulshrolate4RX"
    XorShiftMultiplyRX = "XorShiftMultiplyRX"
    MultiplyXorShiftMultiplyRX = "MultiplyXorShiftMultiplyRX"


GOOD_HASH_FUNCTIONS: tuple[GoodHashFunction, ...] = tuple(GoodHashFunction)
GOOD_HASH_FUNCTION_NAMES: tuple[str, ...] = tuple(
    hash_function.value for hash_function in GOOD_HASH_FUNCTIONS
)

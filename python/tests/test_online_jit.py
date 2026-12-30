# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from perfecthash import build_table
from perfecthash.online import find_default_jit_library_path


@pytest.mark.skipif(
    find_default_jit_library_path() is None,
    reason="PerfectHash shared library not found for online JIT tests.",
)
@pytest.mark.parametrize("high_guard", [False, True])
def test_wide_guard_with_31_critical_bits(high_guard: bool) -> None:
    # Only a low guard can keep the 32-bit projection nonzero and single-bank.
    prefix = 0xFFFFFFFF00000000 if high_guard else 0xFFFFFFFF00000001
    first_bit = 0 if high_guard else 1
    keys = [prefix, *(prefix | (1 << (i + first_bit)) for i in range(31))]
    with build_table(
        keys, key_size_bytes=8, hash_function="MultiplyShiftRX", fast_range=False
    ) as table:
        assert not table.fast_range
        assert table.bipartite is high_guard
        assert table.lookup_exact_many(keys) == list(range(len(keys)))

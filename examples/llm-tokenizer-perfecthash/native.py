# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Compile a table for the two tiktoken 0.14.0 pre-tokenizers."""
from functools import cache, partial


@cache
def unicode_classes():
    import tiktoken

    # A one-scalar pattern selects just the matching code points. With
    # byte ranks equal to byte values there are no merges, so the Rust
    # tokenizer itself supplies the property sets, including newly assigned
    # characters. Never mix Python and Rust versions of the Unicode tables.
    ranks = {bytes([i]): i for i in range(256)}
    table = bytearray(b"." * 0x110000)
    probes = []
    for label, pattern in [
        ("U", r"[\p{Lu}\p{Lt}]"), ("L", r"\p{Ll}"),
        ("B", r"[\p{Lm}\p{Lo}]"), ("M", r"\p{M}"),
        ("N", r"\p{N}"), ("S", r"\s"),
    ]:
        probe = tiktoken.Encoding(name="class", pat_str=pattern,
                                  mergeable_ranks=ranks, special_tokens={})
        probes.append((ord(label), probe))
    for start in range(0, len(table), 0x10000):
        scalars = "".join(map(chr, range(start, start + 0x10000)))
        if not start:
            scalars = scalars[:0xd800] + scalars[0xe000:]  # skip surrogates
        for label, probe in probes:
            for ch in bytes(probe.encode_ordinary(scalars)).decode():
                table[ord(ch)] = label
    return bytes(table)


def splitter(enc):
    import tiktoken
    from ph_bpe import presplit

    if (tiktoken.__version__ != "0.14.0"
            or enc.name not in ("cl100k_base", "o200k_base")):
        raise ValueError(
            "native splitting requires cl100k_base or o200k_base on tiktoken 0.14.0")
    if enc._pat_str != tiktoken.get_encoding(enc.name)._pat_str:
        raise ValueError("unexpected encoding pattern")
    return partial(presplit, classes=unicode_classes(), o200k=enc.name == "o200k_base")

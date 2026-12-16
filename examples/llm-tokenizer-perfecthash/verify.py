# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Compare complete output streams with the Rust tiktoken implementation."""
import argparse
from pathlib import Path

import numpy as np
import regex
import tiktoken

from ph_bpe import Model
from plan import merges, split, train


def samples():
    yield ""
    yield "std::vector<int> n;\n\t__init__(self)\r\n" * 5
    yield "a  <|endoftext|>\t<|<|endoftext|> 1234567890"
    yield "👨‍👩‍👧‍👦 ɑβγ𐐴\n\n 你好 Aʙİक्ष\t 1234__init__ e\u0301\u00a0\0"
    for length in [31, 32, 33, 63, 64, 65, 99, 100, 101, 4097]:
        yield "a" * length + "b" * length + " " * length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--train", type=Path)
    args = parser.parse_args()
    for name in ["cl100k_base", "o200k_base"]:
        enc = tiktoken.get_encoding(name)
        pattern = regex.compile(enc._pat_str)
        vocab = enc._mergeable_ranks
        rules = merges(vocab)
        cache = train(enc, args.train.read_text("utf-8"), 250000) if args.train else {}
        model = Model(vocab, rules, cache, True)
        for text in [*samples(), *(p.read_bytes().decode() for p in args.files)]:
            data, ends = split(pattern, text)
            actual, stats = model.encode(data, ends)
            np.testing.assert_array_equal(actual, enc.encode_ordinary(text))
            if sum(stats.values()) != len(ends) - 1:
                raise AssertionError("piece accounting")
            print(name, len(data), len(actual), stats)


if __name__ == "__main__":
    main()

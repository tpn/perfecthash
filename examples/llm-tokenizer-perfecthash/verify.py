# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Compare complete output streams with the Rust tiktoken implementation."""
import argparse
import os
from itertools import accumulate, chain, product
from pathlib import Path

import numpy as np
import tiktoken
from native import splitter
from plan import encode_allowed, merges, read_utf8, train


def samples():
    yield ""
    yield "std::vector<int> n;\n\t__init__(self)\r\n" * 5
    yield "a  <|endoftext|>\t<|<|endoftext|> 1234567890"
    yield "👨‍👩‍👧‍👦 ɑβγ𐐴\n\n 你好 Aʙİक्ष\t 1234__init__ e\u0301\u00a0\0"
    for length in [31, 32, 33, 63, 64, 65, 99, 100, 101, 4097]:
        yield "a" * length + "b" * length + " " * length


def verify_boundaries(enc, prepare):
    # A whole-piece hit for every substring exposes the Rust engine's
    # boundaries, even if a different split gives identical BPE token IDs.
    alphabet = "Aa'漢\u0301※1\r\n/\t "
    cases = ["".join(x) for n in range(5) for x in product(alphabet, repeat=n)]
    cases.extend(["A漢BCd", "a\U00011de0234", "😀\x00\u0301", "we'\u017f",
                  "a'LLb'VeC'rE", " \r\n\t ", "٢٣④𝟓", "ab\u0558c"])
    ranks = {bytes([i]): i for i in range(256)}
    for text in cases:
        for i in range(len(text)):
            for j in range(i + 1, len(text) + 1):
                ranks.setdefault(text[i:j].encode(), len(ranks))
    probe = tiktoken.Encoding(name="boundaries", pat_str=enc._pat_str,
                              mergeable_ranks=ranks, special_tokens={})
    lengths = list(map(len, ranks))
    for text in cases:
        ids = probe.encode_ordinary(text)
        expected = list(accumulate(map(lengths.__getitem__, ids), initial=0))
        data, ends = prepare(text)
        if data != text.encode() or ends.tolist() != expected:
            raise AssertionError((enc.name, text, ends, expected))
    print("boundary cases", enc.name, len(cases))


def main():
    # All lookup comparisons use the same host pilot builder.
    os.environ["PERFECT_HASH_PILOT_CUDA"] = "0"
    from ph_bpe import Model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--gpu", choices=("global", "shared", "cuco", "ordered"),
                        action="append", default=[])
    args = parser.parse_args()
    if len(args.gpu) != len(set(args.gpu)):
        parser.error("each GPU mode can be requested only once")
    smaller = None
    for name in ["cl100k_base", "o200k_base"]:
        enc = tiktoken.get_encoding(name)
        prepare = splitter(enc)
        verify_boundaries(enc, prepare)
        vocab = enc._mergeable_ranks
        rules = merges(vocab)
        cache = train(enc, read_utf8(args.train), 250000) if args.train else {}
        model = Model(vocab, rules, cache, True)
        for mode in ["cpu", *args.gpu]:
            if mode != "cpu":
                model.prepare(mode)
            if mode == "shared" and smaller is not None:
                # Regression test for accidentally lowering the per-kernel
                # limit after preparing a large model. Test in this order.
                smaller.prepare(mode)
                smaller = None
            verify(enc, prepare, model, mode, args.files)
            special = "a\U00011de0234  <|" + "".join(enc._special_tokens) + " 中"
            np.testing.assert_array_equal(
                encode_allowed(model, enc, special, mode != "cpu", prepare=prepare),
                enc.encode(special, allowed_special="all"))
        if name == "cl100k_base" and "shared" in args.gpu:
            smaller = model


def verify(enc, prepare, model, mode, files):
    for text in chain(samples(), (read_utf8(p) for p in files)):
        data, ends = prepare(text)
        actual, stats = model.encode(data, ends, int(mode != "cpu"))
        np.testing.assert_array_equal(actual, enc.encode_ordinary(text))
        if mode == "cpu" and sum(stats.values()) != len(ends) - 1:
            raise AssertionError("piece accounting")
        print(enc.name, mode, len(data), len(actual), stats)
        # Release the previous corpus before the iterator reads another.
        del text, data, ends, actual, stats


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Compare a Warp prefix search and a byte trie on already normalized words."""
import argparse
import os
from functools import partial
from pathlib import Path
from statistics import median

import regex
from timing import timed


def load_vocab(path):
    with path.open(encoding="utf-8") as stream:
        return [line.rstrip("\n") for line in stream]


def main():
    # All lookup comparisons use the same host pilot builder.
    os.environ["PERFECT_HASH_PILOT_CUDA"] = "0"
    from ph_bpe import WordPiece
    from tokenizers import Tokenizer, models

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vocab", type=Path)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    vocab = load_vocab(args.vocab)
    text = args.input.read_bytes().decode().lower()
    words = regex.findall(r"\S+", text)
    words.extend(["a" * 100, "a" * 101, "ab🫠", "\u03b1\u03b1", "é" * 100, "##s", "中"])
    oracle = Tokenizer(models.WordPiece({s: i for i, s in enumerate(vocab)},
                                        unk_token="[UNK]"))
    expected = [i for w in words for i in oracle.encode(w).ids]
    for gpu in [False, True]:
        setup, model = timed(partial(WordPiece, vocab, gpu))
        if model.encode(words) != expected:
            raise AssertionError("WordPiece mismatch")
        ms = median(timed(partial(model.encode, words))[0] for _ in range(5))
        print("gpu" if gpu else "trie", len(words), len(expected), setup, ms)


if __name__ == "__main__":
    main()

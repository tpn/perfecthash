# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Compare a Warp prefix search and a byte trie on already normalized words."""
import argparse
from pathlib import Path
from statistics import median

import regex
from tokenizers import Tokenizer, models

from benchmark import timed
from ph_bpe import WordPiece


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vocab", type=Path)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    vocab = args.vocab.read_text("utf-8").splitlines()
    text = args.input.read_bytes().decode().lower()
    words = regex.findall(r"\S+", text)
    words.extend(["a" * 100, "a" * 101, "ab🫠", "αα", "é" * 100, "##s", "中"])
    oracle = Tokenizer(models.WordPiece({s: i for i, s in enumerate(vocab)},
                                        unk_token="[UNK]"))
    expected = [i for w in words for i in oracle.encode(w).ids]
    setup, model = timed(lambda: WordPiece(vocab))
    for gpu in [False, True]:
        upload = timed(model.prepare)[0] if gpu else 0
        if model.encode(words, gpu) != expected:
            raise AssertionError("WordPiece mismatch")
        ms = median(timed(lambda: model.encode(words, gpu))[0] for _ in range(5))
        print("gpu" if gpu else "trie", len(words), len(expected), setup + upload, ms)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise rank order, byte permutation, verified misses and cache entries."""
import os
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from benchmark import parse_args
from corpora import million_prompt
from ph_bpe import Model, WordPiece
from plan import merges, read_utf8, train

MODES = os.environ.get('BPE_TEST_MODES', '').split()


class TestModel(unittest.TestCase):
    def setUp(self):
        self.vocab = {bytes([x]): 255 - x for x in range(256)}
        self.vocab.update({b'aa': 256, b'ab': 257, b'bc': 258, b'aab': 259})
        self.rules = merges(self.vocab)

    def test_gpu_options(self):
        flags = ["text", "--gpu", "global", "--gpu", "shared", "cuco"]
        self.assertEqual(parse_args(flags).gpu, ["global", "shared", "cuco"])
        for mode in ("global", "shared", "cuco", "rawdog"):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ex:
                parse_args(flags + ["--gpu", mode])
            self.assertEqual(ex.exception.code, 2)

    def test_repetition(self):
        # A merge across each boundary halves the initial estimate.
        for boundary in ("ba", "dc"):
            enc = SimpleNamespace(
                encode_ordinary=lambda s: s.replace(boundary, "!").encode(),
                decode=lambda ids: ids.decode().replace("!", boundary))
            text = boundary[::-1]
            prompt = million_prompt(enc, text)
            self.assertGreater(len(prompt), 1_000_000)
            self.assertEqual(len(enc.encode_ordinary(prompt)), 1_000_000)

    def test_recovery(self):
        # Both a + ab and aa + b are vocabulary splits. The earlier
        # rank of aa determines the final merge in this ambiguous case.
        self.assertEqual(self.rules, [(158, 158, 256), (158, 157, 257),
                                      (157, 156, 258), (256, 157, 259)])
        model = Model(self.vocab, self.rules, {}, False)
        ids, _ = model.encode(b'aaba', np.array([0, 4], dtype=np.uint32))
        self.assertEqual(ids.tolist(), [259, 158])

    def test_training_newlines(self):
        enc = SimpleNamespace(
            _pat_str=r"\r\n|\n", _mergeable_ranks=self.vocab,
            _encode_single_piece=lambda piece: [self.vocab[bytes([b])] for b in piece])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.txt"
            path.write_bytes(b"\r\n\r\n")
            cache = train(enc, read_utf8(path), 1)
        model = Model(self.vocab, self.rules, cache, False)
        ids, stats = model.encode(b"\r\n", np.array([0, 2], dtype=np.uint32))
        self.assertEqual(ids.tolist(), [242, 245])
        self.assertEqual(stats["cache"], 1)

    def test_encode(self):
        data = b'aaabc' + b'aba' + b'aba!' + bytes([0, 255])
        ends = np.array([0, 5, 8, 12, 14], dtype=np.uint32)
        for jit in [False, True]:
            for cache in [{}, {b'aba': [257, 158]}]:
                model = Model(self.vocab, self.rules, cache, jit)
                ids, stats = model.encode(data, ends)
                self.assertEqual(ids.tolist(), [256, 257, 156, 257, 158,
                                                257, 158, 222, 255, 0])
                self.assertEqual(stats['cache'], len(cache))

    def test_wordpiece(self):
        vocab = ["[UNK]", "ab", "a", "##b", "##c", "é", "##é"]
        words = ["abc", "abc!", "abb", "é" * 100, "é" * 101]
        expected = [1, 4, 0, 1, 3, 5] + [6] * 99 + [0]
        self.assertEqual(WordPiece(vocab).encode(words), expected)
        if MODES:
            self.assertEqual(WordPiece(vocab, True).encode(words), expected)

    @unittest.skipUnless(MODES, "CUDA not requested")
    def test_warp(self):
        model = Model(self.vocab, self.rules, {b'aba': [257, 158]}, True)
        pieces = [b'aaabc', b'aba', b'!', b'aab', b'aaba', b'abab', b'aaab'] * 37
        pieces += [b'a' * i for i in range(1, 67)]
        data = b''.join(pieces)
        ends = np.cumsum([0] + list(map(len, pieces)), dtype=np.uint32)
        expected, _ = model.encode(data, ends)
        for mode in MODES:
            model.prepare(mode)
            actual, stats = model.encode(data, ends, 3)
            self.assertEqual(stats["fallback_bytes"], sum(range(33, 67)))
            np.testing.assert_array_equal(actual, expected)

    def test_byte_only(self):
        vocab = {bytes([x]): 255 - x for x in range(256)}
        for cache in [{}, {b'ab': [158, 157]}]:
            model = Model(vocab, [], cache, False)
            ends = np.array([0, 2, 5], dtype=np.uint32)
            ids, stats = model.encode(b'ababc', ends)
            self.assertEqual(ids.tolist(), [158, 157, 158, 157, 156])
            self.assertEqual(stats['cache'], len(cache))

    def test_edges(self):
        model = Model(self.vocab, self.rules, {}, False)
        ids, _ = model.encode(b'', np.array([0], dtype=np.uint32))
        self.assertEqual(len(ids), 0)
        for ends in [[], [1, 2], [0, 0, 2], [0, 3, 2], [0, 1], [[0, 2]]]:
            with self.assertRaises(ValueError):
                model.encode(b'ab', np.array(ends, dtype=np.uint32))


if __name__ == '__main__':
    unittest.main()

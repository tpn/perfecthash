# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise rank order, byte permutation, verified misses and cache entries."""
import csv
import multiprocessing as mp
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from io import StringIO
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import benchmark
import numpy as np
from benchmark import batch, break_even, parse_args, prepare
from corpora import million_prompt
from ph_bpe import Model, WordPiece, presplit
from plan import encode_allowed, merges, read_utf8, train
from wordpiece import load_vocab

MODES = os.environ.get('BPE_TEST_MODES', '').split()


def alternate(ends, ready, stop):
    # Both positions differ only in one byte.
    ends[1] = 513
    ready.set()
    while not stop.is_set():
        ends[1] = 512
        ends[1] = 513


class TestModel(unittest.TestCase):
    def setUp(self):
        self.vocab = {bytes([x]): 255 - x for x in range(256)}
        self.vocab.update({b'aa': 256, b'ab': 257, b'bc': 258, b'aab': 259})
        self.rules = merges(self.vocab)

    def test_presplit(self):
        # Keep this synthetic suite usable without tiktoken or vocabulary
        # files. verify.py checks the real Rust-derived table separately.
        classes = bytearray(b"." * 0x110000)
        for label, chars in [("U", "AB"), ("L", "abeéw\u017f"), ("B", "中"),
                             ("N", "1234"), ("S", "\r \t")]:
            for ch in chars:
                classes[ord(ch)] = ord(label)
        table = bytes(classes)
        for large in (False, True):
            scan = partial(presplit, classes=table, o200k=large)

            for text, offsets in [
                ("", [0]), ("a\0b", [0, 1, 3]), ("é1", [0, 2, 3]),
                ("A中B", [0, 4, 5] if large else [0, 5]),
                ("\r \t", [0, 1, 3] if large else [0, 3]),
                ("a\U00011de0234", [0, 1, 5, 8]),
                ("we'\u017f", [0, 5] if large else [0, 2, 5]),
            ]:
                data, ends = scan(text)
                self.assertEqual(data, text.encode())
                self.assertEqual(ends.dtype, np.uint32)
                self.assertEqual(ends.tolist(), offsets)
            # Check the single-pass cutoff and exact-size path with
            # sparse, dense and multibyte inputs.
            for text, offsets in [("a" * 1000000, [0, 1000000]),
                                  ("é" * 65536, [0, 131072]),
                                  ("中" * 65537, [0, 196611]),
                                  ("a1" * 45000, range(90001))]:
                np.testing.assert_array_equal(scan(text)[1], offsets)
            data, ends = prepare(scan, ["a", "ab", "😀"])
            self.assertEqual(data, "aab😀".encode())
            self.assertEqual(ends.tolist(), [0, 1, 3, 7])
            model = Model(self.vocab, self.rules, {}, True)
            expected = [158, 257, *[255 - b for b in "😀".encode()]]
            self.assertEqual(model.encode(data, ends)[0].tolist(), expected)
            for mode in MODES:
                model.prepare(mode)
                self.assertEqual(model.encode(data, ends, 1)[0].tolist(), expected)
        with self.assertRaises(ValueError):
            presplit("A", b"", False)
        with self.assertRaises(UnicodeEncodeError):
            presplit("\ud800", table, False)

    def test_gpu_options(self):
        flags = ["text", "--gpu", "global", "--gpu", "shared", "cuco"]
        self.assertEqual(parse_args(flags).gpu, ["global", "shared", "cuco"])
        self.assertEqual(parse_args(flags).trials, 3)
        paired = [*flags, "--splitter", "both"]
        self.assertEqual(parse_args(paired).trials, 4)
        self.assertEqual(parse_args([*paired, "--trials", "6"]).trials, 6)
        for mode in ("global", "shared", "cuco", "rawdog"):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ex:
                parse_args([*flags, "--gpu", mode])
            self.assertEqual(ex.exception.code, 2)

    @unittest.skipIf(MODES, "offset stress uses a CPU model")
    def test_shared_offsets(self):
        model = Model(self.vocab, self.rules, {}, False)
        data = b'a' * 1024

        def encode(offsets):
            return model.encode(data, offsets)[0].tobytes()

        valid = {encode(np.array([0, n, 1024], dtype=np.uint32))
                 for n in (512, 513)}
        self.assertEqual(len(valid), 2)
        ctx = mp.get_context("spawn")
        shared = ctx.RawArray('I', [0, 512, 1024])
        offsets = np.frombuffer(shared, dtype=np.uint32)
        ready, stop = ctx.Event(), ctx.Event()
        writer = ctx.Process(target=alternate, args=(shared, ready, stop))
        writer.start()
        try:
            self.assertTrue(ready.wait(30))
            for _ in range(2048):
                self.assertIn(encode(offsets), valid)
        finally:
            stop.set()
            writer.join(10)
            if writer.is_alive():
                writer.terminate()
                writer.join()
        self.assertEqual(writer.exitcode, 0)

    def test_batch_and_reuse(self):
        for n in (1, 4, 65535, 65536, 65537):
            records = batch("\U0001d538אa".encode(), n)
            self.assertEqual(sum(len(x.encode()) for x in records), n)
        self.assertEqual(break_even(1.0, 1, 1.1), 10)
        self.assertEqual(break_even(1.01, 1, 1.1), 11)
        self.assertEqual(break_even(1, 1, 1), "")

    @unittest.skipIf(MODES, "paired benchmark uses CPU models")
    def test_paired(self):
        enc = SimpleNamespace(
            name="fixture", _mergeable_ranks=self.vocab, _pat_str=".+",
            _encode_single_piece=lambda x: [257, 257],
            encode_ordinary=lambda x: [257, 257],
            encode_ordinary_batch=lambda records, num_threads: [[257, 257]])
        library = SimpleNamespace(get_encoding=lambda name: enc)
        order = []

        def segment(path, text):
            order.append(path)
            return text.encode(), np.array([0, 4], dtype=np.uint32)

        def fixed_cost(fn):
            result = fn()
            if callable(result):  # native splitter
                return 2, result
            if isinstance(result, benchmark.regex.Pattern):
                return 4, result
            return 1, result

        with TemporaryDirectory() as directory:
            path = Path(directory) / "input"
            path.write_text("abab")
            args = parse_args([str(path), "--train", str(path), "--sizes", "4",
                               "--splitter", "both", "--capacity", "0", "1"])
            output = StringIO()
            with (patch.dict("sys.modules", tiktoken=library),
                  patch.dict(os.environ),
                  patch.object(benchmark, "parse_args", return_value=args),
                  patch.object(benchmark, "timed", fixed_cost),
                  patch.object(benchmark, "perf_counter_ns", count().__next__),
                  patch.object(benchmark, "splitter", lambda e: partial(segment, "N")),
                  patch.object(benchmark, "split", lambda pattern, t: segment("R", t)),
                  redirect_stdout(output)):
                benchmark.main()
        self.assertEqual("".join(order), "NRRNNRRNNR" * 4)
        rows = [r for r in csv.DictReader(StringIO(output.getvalue())) if r["splitter"]]
        # Rule recovery, training and model construction cost one each.
        expected = {("native", "0"): 5, ("native", "1"): 9,
                    ("regex", "0"): 7, ("regex", "1"): 7}
        self.assertCountEqual(
            [(r["mode"], r["splitter"], r["capacity"], float(r["setup_ms"]))
             for r in rows],
            [(model, path, cap, cost) for model in ("scalar", "rawdog")
             for (path, cap), cost in expected.items()])

    def test_special(self):
        model = Model(self.vocab, self.rules, {}, False)
        enc = SimpleNamespace(_special_tokens={"<|a|>": 301, "<|b|>": 302},
                              _pat_str="(?s).+")
        self.assertEqual(encode_allowed(model, enc, "a<<|a|><|b|>b"),
                         [158, 195, 301, 302, 157])

    def test_repetition(self):
        # A merge across each boundary halves the initial estimate.
        for boundary in ("ba", "dc"):
            enc = SimpleNamespace(
                encode_ordinary=lambda s, b=boundary: s.replace(b, "!").encode(),
                decode=lambda ids, b=boundary: ids.decode().replace("!", b))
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

    def test_vocab_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.txt"
            path.write_bytes("[UNK]\r\na\u2028b\r\nlast".encode())
            vocab = load_vocab(path)
        self.assertEqual(vocab, ["[UNK]", "a\u2028b", "last"])
        self.assertEqual(WordPiece(vocab).encode(["last"]), [2])

    def test_wordpiece(self):
        vocab = ["[UNK]", "ab", "a", "##b", "##c", "é", "##é"]
        words = ["abc", "abc!", "abb", "é" * 100, "é" * 101]
        expected = [1, 4, 0, 1, 3, 5] + [6] * 99 + [0]
        # Search more than one warp of prefix lengths before a hit.
        vocab.extend(["z" * 70, "##x"])
        words.extend(["a" + "x" * 65, "z" * 70, "z" * 71])
        expected.extend([2] + [8] * 65 + [7, 0])
        long_word = "a" * (1 << 20)
        for gpu in ([False, True] if MODES else [False]):
            tokenizer = WordPiece(vocab, gpu)
            self.assertEqual(tokenizer.encode(words), expected)
            self.assertEqual(tokenizer.encode([long_word, "é" * 101]), [0, 0])
            self.assertEqual(tokenizer.encode([long_word, "ab", long_word]),
                             [0, 1, 0])

    @unittest.skipUnless(MODES, "CUDA not requested")
    def test_warp(self):
        # Exercise a 64-byte whole hit, a long verified miss and a
        # piece beyond the resolver's 512-byte probe limit.
        for size in (4, 8, 16, 32, 64):
            self.vocab[b'a' * size] = len(self.vocab)
        model = Model(self.vocab, merges(self.vocab), {b'aba': [257, 158]}, True)
        pieces = [b'aaabc', b'aba', b'!', b'aab', b'aaba', b'abab', b'aaab'] * 37
        pieces += [b'a' * i for i in range(1, 67)] + [b'a' * 513]
        data = b''.join(pieces)
        ends = np.cumsum([0, *map(len, pieces)], dtype=np.uint32)
        expected, _ = model.encode(data, ends)
        for mode in MODES:
            model.prepare(mode)
            # No block has any work in the merge kernel.
            hits, _ = model.encode(b"aba!aa", np.array([0, 3, 4, 6], np.uint32), 1)
            self.assertEqual(hits.tolist(), [257, 158, 222, 256])
            actual, stats = model.encode(data, ends, 3)
            self.assertEqual(stats["fallback_bytes"], sum(range(33, 67)) - 64 + 513)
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

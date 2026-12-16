# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise rank order, byte permutation, verified misses and cache entries."""
import unittest

import numpy as np

from ph_bpe import Model


class TestModel(unittest.TestCase):
    def setUp(self):
        self.vocab = {bytes([x]): 255 - x for x in range(256)}
        self.vocab.update({b'aa': 256, b'ab': 257, b'bc': 258, b'aab': 259})
        self.rules = [(158, 158, 256), (158, 157, 257),
                      (157, 156, 258), (256, 157, 259)]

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

    def test_edges(self):
        model = Model(self.vocab, self.rules, {}, False)
        ids, _ = model.encode(b'', np.array([0], dtype=np.uint32))
        self.assertEqual(len(ids), 0)
        for ends in [[], [1, 2], [0, 0, 2], [0, 3, 2], [0, 1]]:
            with self.assertRaises(ValueError):
                model.encode(b'ab', np.array(ends, dtype=np.uint32))


if __name__ == '__main__':
    unittest.main()

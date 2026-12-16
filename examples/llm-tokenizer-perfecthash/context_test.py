# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Switch contexts on one GPU without destroying the original allocations."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import sys
import unittest

import numpy as np

from ph_bpe import Model, WordPiece


class TestContext(unittest.TestCase):
    def setUp(self):
        vocab = {bytes([b]): b for b in range(256)}
        vocab.update({b"aa": 256, b"ab": 257, b"ba": 258, b"bb": 259})
        model = Model(vocab, [(97, 97, 256), (97, 98, 257),
                              (98, 97, 258), (98, 98, 259)], {}, False)
        model.prepare("global")
        prefix = WordPiece(["[UNK]", "a", "##b", "ab"], True)
        ends = np.array([0, 3], dtype=np.uint32)
        self.model, self.prefix, self.ends = model, prefix, ends

    def test_new_thread(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            ids, _ = pool.submit(self.model.encode, b"aaa", self.ends, 1).result()
            self.assertEqual(ids.tolist(), [256, 97])
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertEqual(pool.submit(self.prefix.encode, ["ab"]).result(), [3])

    def test_foreign_context(self):
        model, prefix, ends = self.model, self.prefix, self.ends
        driver = (ct.WinDLL("nvcuda.dll") if sys.platform == "win32"
                  else ct.CDLL("libcuda.so.1"))
        ordinal = ct.c_int()
        other = ct.c_void_p()
        self.assertEqual(driver.cuCtxGetDevice(ct.byref(ordinal)), 0)
        # CU_DEVICE_ATTRIBUTE_COMPUTE_MODE and CU_COMPUTEMODE_EXCLUSIVE_PROCESS.
        mode = ct.c_int()
        self.assertEqual(driver.cuDeviceGetAttribute(ct.byref(mode), 20, ordinal), 0)
        if mode.value == 3:
            self.skipTest("exclusive-process GPU permits only one context")
        self.assertEqual(driver.cuCtxCreate_v2(ct.byref(other), 0, ordinal), 0)
        try:
            with self.assertRaisesRegex(RuntimeError, "context changed"):
                model.encode(b"aaa", ends, 1)
            with self.assertRaisesRegex(RuntimeError, "context changed"):
                prefix.encode(["ab"])
        finally:
            self.assertEqual(driver.cuCtxDestroy_v2(other), 0)

        ids, _ = model.encode(b"aaa", ends, 1)
        self.assertEqual(ids.tolist(), [256, 97])
        self.assertEqual(prefix.encode(["ab"]), [3])


if __name__ == "__main__":
    unittest.main()

# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Reader compatibility, sidecar binding, and independent process checks."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from columnar import ipc, pa, pq, publish, resolve, sidecar


class RoundTrip(unittest.TestCase):
    def test_failed_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dim.parquet"
            keys = pa.array([1, 2], pa.uint64())
            with patch("columnar.pq.write_table", side_effect=OSError):
                with self.assertRaises(OSError):
                    publish(tool, keys, path)
            self.assertFalse(path.exists())
            self.assertFalse(sidecar(path).exists())
            sidecar(path).write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                publish(tool, keys, path)
            self.assertEqual(sidecar(path).read_bytes(), b"existing")

    def test_index(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            keys = pa.array([17, 2**64 - 1, 0, 2**32, 1, 2**63], pa.uint64())[1:]
            probes = root / "probes"
            probes.write_bytes(struct.pack("<6Q", 0, 1, 2**63, 7, 2**32, 2**64 - 1))
            for suffix in (".arrow", ".parquet"):
                path = root / ("dim" + suffix)
                publish(tool, keys, path)
                if suffix == ".arrow":
                    with ipc.open_file(path) as source:
                        col = source.get_batch(0).column(0)
                        self.assertTrue(col.dictionary.equals(keys))
                else:
                    parquet = pq.ParquetFile(path)
                    col = parquet.read().column(0)
                    encodings = parquet.metadata.row_group(0).column(0).encodings
                    self.assertIn("RLE_DICTIONARY", encodings)
                self.assertEqual(col.to_pylist(), keys.to_pylist())
                out = root / ("rows" + suffix)
                subprocess.run([tool, "probe", resolve(path), probes, out], check=True)
                self.assertEqual(struct.unpack("<6I", out.read_bytes()),
                                 (1, 3, 4, 0xffffffff, 2, 0))
                with self.assertRaises(FileExistsError):
                    publish(tool, keys, path)
                other = root / ("other" + suffix)
                publish(tool, keys.slice(1), other)
                sidecar(other).replace(sidecar(path))
                with self.assertRaises(ValueError):
                    resolve(path)


if __name__ == "__main__":
    tool = Path(sys.argv.pop(1)).resolve()
    unittest.main()

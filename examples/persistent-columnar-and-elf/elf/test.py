# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
import csv
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from stage import stage


def output(*args):
    result = subprocess.run(args, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout


class SymbolTests(unittest.TestCase):
    def test_sections(self):
        # dlopen needs executable mappings, which system temp may forbid.
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            root = Path(temp)
            staged = list(stage(tool, objcopy, root / "copies", [owner, peer]))
            indexed = [s[0] for s in staged]
            output(fixture, indexed[0])
            if Path("/dev/full").is_char_device():
                try:
                    fd = os.open("/dev/full", os.O_WRONLY)
                except OSError:
                    pass  # The device may be restricted in a container.
                else:
                    with os.fdopen(fd, "wb") as full:
                        failure = subprocess.run([tool, "bench", "172", *indexed],
                                                 stdout=full, stderr=subprocess.PIPE)
                    self.assertEqual(failure.returncode, 1)
                    self.assertIn(b"write benchmark CSV", failure.stderr)
            reference = None
            for mode in ("bench", "bench-reverse"):
                raw = output(tool, mode, "172", *indexed)
                rows = list(csv.DictReader(raw.splitlines()))
                methods = {r["method"] for r in rows}
                self.assertEqual(methods, {"gnu", "ph"})
                self.assertEqual({r["placement"] for r in rows},
                                 {"early", "late", "mixed", "shared"})
                self.assertEqual(rows[0]["method"], "gnu" if mode == "bench" else "ph")
                pairs = {}
                for r in rows:
                    if r["method"] == "ph":
                        self.assertEqual(int(r["section_bytes"]),
                            sum(s[1] for s in staged[:int(r["objects"])]))
                    key = tuple(r[k] for k in ("objects", "placement",
                        "batch_miss_pct", "kind", "pass", "first", "signature",
                        "queries", "name_bytes", "misses", "probes", "rejections"))
                    pairs.setdefault(key, []).append(r["method"])
                self.assertEqual(len(pairs), 6 * (7 + 8 + 7))
                if reference is not None:
                    self.assertEqual(reference, set(pairs))
                reference = set(pairs)
                for pair in pairs.values():
                    self.assertCountEqual(pair, methods)
            self.assertFalse(list((root / "copies").glob("*.ph.hash")))
            # Move the section name table to an extended index and use
            # section zero for both escape values.
            data = bytearray(indexed[0].read_bytes())
            offset, = struct.unpack_from("<Q", data, 40)
            count, strings = struct.unpack_from("<HH", data, 60)
            table = bytearray(data[offset:offset + count * 64])
            names = table[strings * 64:(strings + 1) * 64]
            table.extend(bytes(0xff00 * 64 - len(table)))
            table.extend(names)
            struct.pack_into("<HH", data, 60, 0, 0xffff)
            struct.pack_into("<Q", data, 40, len(data))
            struct.pack_into("<QI", table, 32, 0xff01, 0xff00)
            extended = root / "extended.so"
            extended.write_bytes(data + table)
            output(tool, "bench", "172", extended)
            struct.pack_into("<Q", table, 32, (1 << 64) - 1)
            extended.write_bytes(data + table)
            self.reject(tool, "bench", "172", extended)
            payload = root / "for-corruption.ph.hash"
            output(tool, "build", owner, payload)
            image = payload.read_bytes()
            bad = root / "bad.bin"
            broken = root / "bad.so"
            names, = struct.unpack_from("<I", image, 12)
            count_offset = 32 + 8 * ((names + 3) // 4) + 4
            index_bytes, = struct.unpack_from("<Q", image, 24)
            for offset in (0, 8, 12, 16, 20, 24, count_offset,
                           len(image) - index_bytes):
                data = bytearray(image)
                data[offset] ^= 0x80
                bad.write_bytes(data)
                output(objcopy, "--add-section", f".ph.hash={bad}", owner, broken)
                self.reject(tool, "bench", "172", broken)
            self.reject(tool, "bench", "172", owner)
            self.reject(tool, "bench", "-1", indexed[0])
            self.reject(tool, "build", indexed[0], root / "again")
            self.reject(tool, "build", owner, bad)
            bad.write_bytes(b"ELF")
            self.reject(tool, "build", bad, root / "short")

    def reject(self, *args):
        result = subprocess.run(args, capture_output=True)
        self.assertEqual(result.returncode, 1, result.stderr)


if __name__ == "__main__":
    _, objcopy, tool, fixture, owner, peer, *paths = sys.argv
    scratch = paths[0] if paths else None
    unittest.main(argv=[sys.argv[0]])

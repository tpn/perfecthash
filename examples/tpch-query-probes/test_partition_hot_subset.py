# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise candidate paths without requiring DuckDB or a TPC-H dataset."""

import json
import math
import os
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from extract_tpch_query_probes import (
    materialize_build_keys,
    materialize_probe_stream,
    write_top_distinct_subset,
)
from partition_hot_subset import partition


class CandidatePaths(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.root = Path("output/candidate")
        self.root.mkdir(parents=True)
        self.summary = self.root / "summary.json"
        self.outside = self.root.parent / "candidate-other"
        self.outside.write_bytes(struct.pack("<Q", 11))

    def write_summary(self, prefix=Path(), override=None):
        summary = {"build_rows": 1}
        for key, values in (
            ("build_keys", [11]),
            ("top1pct_distinct_keys", [11]),
            ("top10pct_distinct_keys", [11]),
            ("probe_stream", [11, 22]),
        ):
            (self.root / key).write_bytes(struct.pack(f"<{len(values)}Q", *values))
            summary[key] = {"path": str(prefix / key), "count": len(values)}
        if override:
            key, path = override
            summary[key]["path"] = str(path)
        self.summary.write_text(json.dumps(summary))

    def test_extractor_records_relative_names(self):
        con = sqlite3.connect(":memory:")
        self.addCleanup(con.close)
        con.create_function("ceil", 1, math.ceil)
        con.create_function("greatest", 2, max)
        build = materialize_build_keys(con, self.root / "build", "select 11 as k")
        probe = materialize_probe_stream(con, self.root / "probe", "select 11")
        subset = write_top_distinct_subset(
            con, self.root / "subset", "select 11 as k, 1 as cnt", 0.01
        )
        self.assertEqual(build["path"], "build")
        self.assertEqual(probe["path"], "probe")
        self.assertEqual(subset["path"], "subset")

    def test_relative_absolute_and_legacy_prefixed_paths(self):
        Path("staging").mkdir()
        legacy = Path("staging/..") / self.root
        for prefix in (Path(), self.root.resolve(), self.root, legacy):
            for candidate in (self.root, self.root.resolve(), legacy):
                with self.subTest(prefix=prefix, candidate=candidate):
                    self.write_summary(prefix)
                    partition(candidate)
                    hot = self.root / "probe_hot_top1pct-64.bin"
                    cold = self.root / "probe_cold_top1pct-64.bin"
                    self.assertEqual(hot.read_bytes(), struct.pack("<Q", 11))
                    self.assertEqual(cold.read_bytes(), struct.pack("<Q", 22))

    def test_old_relative_producer_outside_working_directory(self):
        candidate = self.root.resolve()
        self.write_summary(Path("..") / self.root)
        Path("work").mkdir()
        os.chdir("work")
        partition(candidate)
        hot = candidate / "probe_hot_top1pct-64.bin"
        self.assertEqual(hot.read_bytes(), struct.pack("<Q", 11))

    def test_output_alias_of_input(self):
        output = self.root / "probe_cold_buildhit_top10pct-64.bin"
        output.write_bytes(struct.pack("<QQ", 11, 22))
        for name in (output.name, output.name.upper()):
            if (self.root / name).exists():
                with self.subTest(name=name):
                    self.write_summary(override=("probe_stream", name))
                    with self.assertRaisesRegex(ValueError, "Unsafe partition output"):
                        partition(self.root)
                    self.assertEqual(output.read_bytes(), struct.pack("<QQ", 11, 22))
                    self.assertFalse((self.root / "build_hot_top1pct-64.keys").exists())

    def test_output_link(self):
        self.write_summary()
        output = self.root / "buildhit_top10pct_partition_summary.json"
        try:
            output.symlink_to(self.outside.resolve())
        except OSError as error:
            self.skipTest(str(error))
        with self.assertRaisesRegex(ValueError, "Unsafe partition output"):
            partition(self.root)
        self.assertEqual(self.outside.read_bytes(), struct.pack("<Q", 11))
        self.assertFalse((self.root / "build_hot_top1pct-64.keys").exists())

    def check_escape(self, path):
        for key in (
            "build_keys",
            "probe_stream",
            "top1pct_distinct_keys",
            "top10pct_distinct_keys",
        ):
            with self.subTest(key=key, path=path):
                self.write_summary(override=(key, path))
                with self.assertRaisesRegex(ValueError, "outside candidate"):
                    partition(self.root)
                self.assertFalse((self.root / "build_hot_top1pct-64.keys").exists())

    def test_parent_and_absolute_escapes(self):
        self.check_escape(Path("..") / self.outside.name)
        self.check_escape(self.outside.resolve())
        self.check_escape(self.root / ".." / self.outside.name)

    def test_symlink_escape(self):
        try:
            (self.root / "link").symlink_to(self.outside.resolve())
        except OSError as error:
            self.skipTest(str(error))
        self.check_escape("link")


if __name__ == "__main__":
    unittest.main()

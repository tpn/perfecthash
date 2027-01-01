# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise Q21 extraction and partitioning without DuckDB or a TPC-H dataset."""

import json
import math
import os
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from extract_tpch_query_probes import (
    extract_q21,
    materialize_build_keys,
    materialize_probe_stream,
    write_top_distinct_subset,
)
from partition_hot_subset import partition, read_u64_file


class Q21Probes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.con = sqlite3.connect(":memory:")
        self.addCleanup(self.con.close)
        self.con.create_function("ceil", 1, math.ceil)
        self.con.create_function("greatest", 2, max)
        self.con.executescript("""
            create table nation(n_nationkey, n_name);
            insert into nation values (1, 'SAUDI ARABIA'), (2, 'CANADA');
            create table supplier(s_suppkey, s_nationkey);
            insert into supplier values (11, 1), (22, 2), (33, 1);
            create table orders(o_orderkey, o_orderstatus);
            insert into orders values
                (1, 'F'), (2, 'F'), (3, 'F'), (4, 'F'), (5, 'O'), (6, 'F');
            create table lineitem(
                l_orderkey, l_suppkey, l_receiptdate, l_commitdate
            );
            insert into lineitem values
                -- One supplier, even though there are two items.
                (1, 33, 2, 1), (1, 33, 1, 1),
                -- Both late items from 11 count. Supplier 22 was on time.
                (2, 11, 2, 1), (2, 11, 3, 1), (2, 22, 1, 1),
                -- The only late supplier is outside the build domain.
                (3, 22, 2, 1), (3, 11, 1, 1),
                -- Two late suppliers, an open order and no late items.
                (4, 11, 2, 1), (4, 22, 2, 1),
                (5, 11, 2, 1), (5, 22, 1, 1),
                (6, 11, 1, 1), (6, 22, 1, 1);
        """)

    def test_incoming_probes_and_frequencies(self):
        summary = extract_q21(self.con, self.root)
        self.assertEqual(summary["candidate"], "q21_supplier_lineitem")
        candidate = self.root / summary["candidate"]

        def keys(field):
            return read_u64_file(candidate / summary[field]["path"])

        self.assertEqual(keys("build_keys"), [11, 33])
        self.assertEqual(keys("probe_stream"), [11, 11, 22])
        self.assertEqual(summary["probe_rows"], 3)
        self.assertEqual(summary["probe_distinct_keys"], 2)
        self.assertEqual(summary["max_frequency"], 2)
        for pct in (1, 10):
            self.assertEqual(summary[f"top{pct}_mass"], 2 / 3)
            self.assertEqual(keys(f"top{pct}pct_distinct_keys"), [11])

        partition(candidate)
        hot = candidate / "probe_hot_top1pct-64.bin"
        self.assertEqual(read_u64_file(hot), [11, 11])
        self.assertEqual(read_u64_file(candidate / "probe_cold_top1pct-64.bin"), [22])

    def test_postfilter_preserves_duplicate_hits(self):
        summary = extract_q21(self.con, self.root, postfilter=True)
        self.assertEqual(summary["candidate"], "q21_supplier_lineitem_postfilter")
        probes = self.root / summary["candidate"] / summary["probe_stream"]["path"]
        self.assertEqual(read_u64_file(probes), [11, 11])
        self.assertEqual(summary["probe_rows"], 2)
        self.assertEqual(summary["probe_distinct_keys"], 1)

    def test_empty_stream(self):
        self.con.execute("update orders set o_orderstatus = 'O'")
        summary = extract_q21(self.con, self.root)
        candidate = self.root / summary["candidate"]
        self.assertEqual(summary["probe_rows"], 0)
        partition(candidate)
        for tag in ("top1pct", "top10pct", "buildhit_top1pct", "buildhit_top10pct"):
            path = candidate / f"{tag}_partition_summary.json"
            result = json.loads(path.read_text())
            self.assertEqual(result["hit_mass"], 0)
            self.assertEqual(result["miss_mass"], 0)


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

    def test_bad_input_lengths_leave_outputs_untouched(self):
        existing = self.root / "build_hot_top1pct-64.keys"
        existing.write_bytes(b"previous")
        for name in (
            "probe_stream",
            "build_keys",
            "top1pct_distinct_keys",
            "top10pct_distinct_keys",
        ):
            for change in (-8, -1, 8):
                with self.subTest(name=name, change=change):
                    self.write_summary()
                    path = self.root / name
                    size = path.stat().st_size + change
                    path.write_bytes(bytes(size))
                    with self.assertRaisesRegex(ValueError, name):
                        partition(self.root)
                    self.assertEqual(existing.read_bytes(), b"previous")
                    self.assertFalse((self.root / "probe_hot_top1pct-64.bin").exists())

    def test_inconsistent_summary(self):
        for field, value in (
            ("build_rows", 2),
            ("build_rows", True),
            ("probe_rows", 1),
            ("probe_stream", {"count": 1}),
            ("top10pct_distinct_keys", {"bytes": 16}),
        ):
            with self.subTest(field=field):
                self.write_summary()
                summary = json.loads(self.summary.read_text())
                if isinstance(value, dict):
                    summary[field].update(value)
                else:
                    summary[field] = value
                self.summary.write_text(json.dumps(summary))
                with self.assertRaisesRegex(ValueError, field):
                    partition(self.root)
                self.assertFalse((self.root / "build_hot_top1pct-64.keys").exists())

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

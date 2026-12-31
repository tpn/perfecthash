# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Exercise query generation and the optional benchmark executable."""

import ctypes
import errno
import io
import os
import random
import runpy
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import ClassVar
from unittest.mock import Mock, patch


class QueryTest(unittest.TestCase):
    benchmark = None
    controls: ClassVar = []

    def require_publish(self, root):
        publish = runpy.run_path(str(Path(__file__).with_name("queries.py")))["publish"]
        stage = Path(root) / "probe"
        stage.mkdir()
        try:
            publish(stage, Path(root) / "published")
        except OSError as error:
            if error.errno in (errno.ENOSYS, errno.ENOTSUP):
                self.skipTest("filesystem lacks exclusive rename")
            if sys.platform.startswith("linux") and error.errno == errno.EINVAL:
                # Linux also returns EINVAL for unknown flags. Independently
                # probe the kernel's RENAME_NOREPLACE value before skipping.
                rename = ctypes.CDLL(None, use_errno=True).renameat2
                other = os.fsencode(Path(root) / "other")
                result = rename(-100, os.fsencode(stage), -100, other, 1)
                if result != 0 and ctypes.get_errno() == errno.EINVAL:
                    self.skipTest("filesystem rejects RENAME_NOREPLACE")
            raise

    def test_exclusive_publish(self):
        publish = runpy.run_path(str(Path(__file__).with_name("queries.py")))["publish"]
        with tempfile.TemporaryDirectory() as root:
            self.require_publish(root)
            stage, target = Path(root) / "stage", Path(root) / "target"
            stage.mkdir()
            (stage / "keys.txt").write_bytes(b"abc")
            target.mkdir()
            with self.assertRaises(FileExistsError):
                publish(stage, target)
            self.assertEqual(list(target.iterdir()), [])
            self.assertTrue((stage / "keys.txt").is_file())

    @unittest.skipUnless(os.name == "posix", "POSIX directory permissions")
    def test_shared_parent(self):
        with tempfile.TemporaryDirectory() as root:
            keys = Path(root) / "keys"
            keys.write_bytes(b"key\n")
            shared = Path(root) / "shared"
            shared.mkdir()
            shared.chmod(0o770)
            target = shared / "out"
            script = Path(__file__).with_name("queries.py")
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(script),
                    str(keys),
                    str(target),
                    "exact",
                    "--count",
                    "20",
                ],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"private output parent", result.stderr)
            self.assertEqual(list(shared.iterdir()), [])

    @unittest.skipUnless(os.name == "posix", "POSIX directory permissions")
    def test_private_ancestors(self):
        with tempfile.TemporaryDirectory() as root:
            self.require_publish(root)
            keys = Path(root) / "keys"
            keys.write_bytes(b"key\n")
            first = Path(root) / "new"
            second = first / "inner"
            target = second / "out"
            script = Path(__file__).with_name("queries.py")
            command = [
                sys.executable, "-I", str(script), str(keys), str(target),
                "exact", "--count", "20",
            ]
            previous = os.umask(0)
            try:
                subprocess.run(command, check=True)
            finally:
                os.umask(previous)
            for folder in (first, second, target):
                self.assertEqual(folder.stat().st_mode & 0o077, 0)
            for path in (target / "keys.txt", target / "queries.tsv"):
                self.assertEqual(path.stat().st_mode & 0o077, 0)

    @unittest.skipUnless(os.name == "posix", "POSIX directory permissions")
    def test_parent_resolution(self):
        prepare = runpy.run_path(str(Path(__file__).with_name("queries.py")))[
            "prepare_parent"
        ]
        with tempfile.TemporaryDirectory() as root:
            child = Path(root) / "new"
            prepare(child / ".." / "out")
            self.assertTrue(child.is_dir())
            self.assertFalse((Path(root) / "out").exists())

            visible = Path(root) / "results"
            visible.mkdir()
            visible.chmod(0o755)
            nested = Path(root) / "missing" / ".." / "results" / "inner"
            prepare(nested / "out")
            self.assertTrue((visible / "inner").is_dir())
            self.assertEqual(visible.stat().st_mode & 0o777, 0o755)
            self.assertEqual(nested.stat().st_mode & 0o077, 0)

            # Deterministically insert the other creator after stat.
            mkdir = os.mkdir
            common = Path(root) / "common"

            def compete(path, mode):
                mkdir(path, mode)
                mkdir(path, mode)

            with patch.object(Path, "mkdir", compete):
                prepare(common / "out")
            self.assertTrue(common.is_dir())

            def redirect(path, mode):
                Path(path).symlink_to(common, target_is_directory=True)
                mkdir(path, mode)

            redirect_mkdir = patch.object(Path, "mkdir", redirect)
            with redirect_mkdir, self.assertRaises(FileExistsError):
                prepare(Path(root) / "link" / "out")

    def test_nested(self):
        if self.benchmark is None:
            self.skipTest("pass the string-bench executable to test the driver")
        with tempfile.TemporaryDirectory() as root:
            keys = Path(root) / "keys"
            queries = Path(root) / "queries"
            keys.write_bytes(b"a\nabcdef\nabcxyz\nb\n")
            queries.write_bytes(b"0\tabcdeX\n1\tabcdefg\n4294967295\tc\n")
            args = [self.benchmark, str(keys), str(queries), "longest"]
            result = subprocess.run(args, check=True, capture_output=True)
            # Reading a directory either fails to open or fails at read.
            unreadable = subprocess.run(
                [self.benchmark, str(keys), root, "longest"], capture_output=True
            )
            self.assertNotEqual(unreadable.returncode, 0)
            self.assertEqual(unreadable.stdout, b"")
            self.assertIn(b"input", unreadable.stderr)
            # Linux procfs supplies a complete line but reports zero bytes.
            comm = Path("/proc/self/comm")
            if (
                sys.platform.startswith("linux")
                and comm.is_file()
                and comm.stat().st_size == 0
            ):
                mismatch = subprocess.run(
                    [self.benchmark, str(keys), str(comm), "longest"],
                    capture_output=True,
                )
                self.assertNotEqual(mismatch.returncode, 0)
                self.assertEqual(mismatch.stdout, b"")
                self.assertIn(b"Input size changed during read", mismatch.stderr)
            rows = [line.split(b",") for line in result.stdout.splitlines()]
            self.assertEqual(
                Counter(row[0] for row in rows),
                {b"PhPrefix": 7, b"scalar": 7, b"radix": 7},
            )
            for row in rows:
                self.assertEqual(len(row), 7)
                self.assertEqual(int(row[-1]), 2**32)
            if sys.platform.startswith("linux") and Path("/dev/full").exists():
                with open("/dev/full", "wb") as sink:
                    full = subprocess.run(args, stdout=sink, stderr=subprocess.PIPE)
                self.assertNotEqual(full.returncode, 0)
                self.assertIn(b"Cannot write benchmark output", full.stderr)
            for ending in [b"", b"\n", b"\r\n"]:
                queries.write_bytes(b"0\ta" + ending)
                subprocess.run(args, check=True, capture_output=True)
            queries.write_bytes(b"0\ta\r")
            invalid = subprocess.run(args, capture_output=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertEqual(invalid.stdout, b"")
            self.assertIn(b"printable ASCII", invalid.stderr)
            queries.write_bytes(b"0\ta\n4\tb\n")
            invalid = subprocess.run(args, capture_output=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertEqual(invalid.stdout, b"")
            self.assertEqual(invalid.stderr.strip(), b"Invalid ID at query 1")
            queries.write_bytes(b"1\tabcdeX\n")
            bad = subprocess.run(args, capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(b"result mismatch at query 0, expected 1, got 0", bad.stderr)

            # The queried key is valid even if the reader ignores the bad key.
            keys.write_bytes(b"a\nb\r")
            queries.write_bytes(b"0\ta\n")
            invalid = subprocess.run(args, capture_output=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertEqual(invalid.stdout, b"")
            self.assertIn(b"printable ASCII", invalid.stderr)

            # A rightmost group after a singleton must remain intact.
            keys.write_bytes(b"a\ny\nz1\nz2\nz3\n")
            queries.write_bytes(b"0\ta\n1\tyy\n2\tz1!\n3\tz2!\n4\tz3!\n")
            result = subprocess.run(args, check=True, capture_output=True)
            self.assertEqual(result.stdout.count(b"radix,"), 7)

            keys.write_bytes(b"".join(b"x" * i + b"\n" for i in range(1, 601)))
            queries.write_bytes(b"599\t" + b"x" * 601 + b"\n")
            result = subprocess.run(args, check=True, capture_output=True)
            self.assertEqual(result.stdout.count(b"radix,"), 7)

    def test_exact(self):
        if self.benchmark is None:
            self.skipTest("pass the string-bench executable to test the driver")
        table = Path(__file__).with_name("controls") / "ntfs.gperf"
        records = table.read_text("ascii").split("%%")[1].strip().splitlines()
        entries = [row.split(", ") for row in records]
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / ("索引-Δ" if os.name == "nt" else "input")
            folder.mkdir()
            keys = folder / "keys"
            queries = folder / "queries"
            keys.write_text("".join(f"{key}\n" for key, _ in entries), "ascii")
            hits = "".join(f"{idx}\t{key}\n" for key, idx in entries)
            misses = "4294967295\t$Mfx\n4294967295\t$MftX\n"
            queries.write_text(hits + misses, "ascii")
            result = subprocess.run(
                [self.benchmark, str(keys), str(queries), "exact"],
                check=True,
                capture_output=True,
            )
            methods = Counter(row.split(b",")[0] for row in result.stdout.splitlines())
            for name in [b"PhString", *self.controls]:
                self.assertEqual(methods[name], 7, name)

    def test_query_ends_before_terminal(self):
        for path in ("a/payload", "/payload/payload"):
            with self.subTest(path=path):
                self.check_path(path)

    def check_path(self, path):
        # The only open path needs one more byte to match a key.
        with tempfile.TemporaryDirectory() as root:
            keys = Path(root) / "keys"
            target = Path(root) / "out"
            self.require_publish(root)
            branches = [
                path[:i] + chr(c)
                for i in range(len(path) + 1)
                for c in range(32, 127)
                if i == len(path) or chr(c) != path[i]
            ]
            keys.write_text("\n".join(branches), "ascii")
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(Path(__file__).with_name("queries.py")),
                    str(keys),
                    str(target),
                    "longest",
                    "--count",
                    "20",
                ],
                check=True,
            )
            rows = (target / "queries.tsv").read_bytes().splitlines()
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows.count(b"4294967295\t" + path.encode("ascii")), 19)

    def test_mixed_prefix_gap(self):
        module = runpy.run_path(str(Path(__file__).with_name("queries.py")))
        # A single open path, with all non-space mutations covered.
        keys = [" " * i + chr(c) for i in range(300) for c in range(33, 127)]
        terminals = module["shortest_prefixes"](keys)
        self.assertEqual(
            module["prefix_miss"](terminals, set(keys), "/payload"),
            " " * 300 + "/payload",
        )

    def test_short_prefix_seed(self):
        module = runpy.run_path(str(Path(__file__).with_name("queries.py")))
        chars = [chr(c) for c in range(32, 127)]
        keys = [c for c in chars if c != "a"] + ["a" + c for c in chars if c != "!"]
        terminals = module["shortest_prefixes"](keys)
        self.assertIsNone(module["prefix_probe"](terminals, "/payload", terminals))
        self.assertEqual(
            module["prefix_miss"](terminals, set(keys), "/payload"), "a!/payload"
        )
        # A long first terminal proves feasibility, but there is a
        # short miss among one-byte mutations of a two-byte key.
        keys = chars[1:] + [" " + c for c in chars[1:]] + ["  " + "x" * 4096]
        terminals = module["shortest_prefixes"](keys)
        self.assertEqual(
            module["prefix_miss"](terminals, set(keys), "/payload"), "  /payload"
        )

    def test_late_sibling(self):
        module = runpy.run_path(str(Path(__file__).with_name("queries.py")))
        chars = [chr(c) for c in range(32, 127)]
        pairs = [a + b for a in chars[1:] for b in chars]
        for tail in ("!", "~"):
            keys = [*pairs, " " + tail + "x" * 4096]
            terminals = module["shortest_prefixes"](keys)
            seed = module["prefix_probe"](terminals, "/payload", terminals)
            self.assertIs(seed[0], terminals[0])
            for initial in (seed, None):
                result = module["prefix_miss"](
                    terminals, set(keys), "/payload", initial
                )
                self.assertEqual(len(result), 10)
                self.assertFalse(any(result.startswith(k) for k in keys))

    def test_short_mutation_diverges_later(self):
        module = runpy.run_path(str(Path(__file__).with_name("queries.py")))
        alphabet = [chr(c) for c in range(32, 127)]
        keys = [" " + "z" * 4096]
        for first in alphabet[1:]:
            for size in range(4):
                keys.extend(first + "z" * size + c for c in alphabet if c != "z")
            keys.append(first + "z" * 4)
        terminals = module["shortest_prefixes"](keys)
        miss = module["prefix_miss"](terminals, set(keys), "/payload")
        self.assertEqual(len(miss), 10)
        self.assertFalse(any(miss.startswith(k) for k in keys))

    def test_gap_before_shorter_match(self):
        module = runpy.run_path(str(Path(__file__).with_name("queries.py")))
        keys = [chr(c) for c in range(32, 127) if chr(c) not in ("a", "b")]
        keys.extend(["a!x", "a/p"])
        keys.extend("b" + chr(c) for c in range(32, 127))
        terminals = module["shortest_prefixes"](keys)
        self.assertEqual(
            module["prefix_miss"](terminals, set(keys), "/payload"), "a!/payload"
        )

    def test_longer_generated_hit(self):
        with tempfile.TemporaryDirectory() as root:
            self.require_publish(root)
            keys = Path(root) / "keys"
            keys.write_bytes(b"/v1\n/v1/payload\n")
            out = Path(root) / "data"
            subprocess.run(
                [
                    sys.executable, "-I", str(Path(__file__).with_name("queries.py")),
                    str(keys), str(out), "longest", "--count", "20", "--miss", "0",
                ],
                check=True,
            )
            rows = (out / "queries.tsv").read_bytes().splitlines()
            self.assertEqual(len(rows), 20)
            self.assertEqual(set(rows), {b"1\t/v1/payload", b"1\t/v1/payload/payload"})

    def test_finite_neighbors(self):
        neighbor = runpy.run_path(str(Path(__file__).with_name("queries.py")))[
            "has_neighbor"
        ]
        for alphabet in ("bc", "bcdefghijklmnopqrstuvwxyz"):
            group = {a + b for a in alphabet for b in alphabet}
            self.assertFalse(neighbor("aa", group, group))
            self.assertTrue(neighbor("ab", group, group))

    def test_stream_bounds(self):
        module = runpy.run_path(str(Path(__file__).with_name("queries.py")))
        payload = b"x" * (2**20 - 1) + b"\r\ny\nz"
        read = module["read_keys"]
        self.assertEqual(read(io.BytesIO(payload), None, 2**20 + 1), [
            "x" * (2**20 - 1), "y", "z"
        ])
        for ending in (b"\n", b"\r\n"):
            record = "x" * (2**20)
            source = io.BytesIO(record.encode("ascii") + ending)
            self.assertEqual(read(source, None, len(record)), [record])
        source = io.BytesIO(b"x" * (2**21))
        with self.assertRaisesRegex(ValueError, "arena"):
            read(source, 1, 1000, collect=False)
        self.assertEqual(source.tell(), 2**20)
        source = io.BytesIO(b"a\n" + payload)
        self.assertEqual(read(source, 1, 1), ["a"])
        self.assertEqual(source.tell(), 2)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            read(io.BytesIO(b"\n" * 100), None, 100, collect=False)
        self.assertEqual(module["trim_pool"](["x" * 1000, "aa", "b"]), ["aa", "b"])
        rng = random.Random(1701)
        before = rng.getstate()
        self.assertIsNone(module["mutate"](rng, "long", "/payload", 32, 11))
        self.assertEqual(rng.getstate(), before)
        covered = [chr(c) for c in range(33, 127)]
        for _ in range(100):
            self.assertIsNone(
                module["mutate"](
                    rng, "X" * 4096, "/payload", 33, None, covered, covered
                )
            )
        # A leading edit can hit a one-byte terminal even when the
        # original key has no shorter match.
        key = " " + "x" * 4096
        draw = Mock()
        draw.randrange.side_effect = [1, 33, 1, 33]
        draw.choice.side_effect = [0, 1]
        args = (draw, key, "/payload", 33, None, None, covered)
        self.assertIsNone(module["mutate"](*args))
        self.assertEqual(module["mutate"](*args), " !" + key[2:] + "/payload")
        rows = list(module["schedule"](40020, 95, rng))
        self.assertEqual(len(rows), 40020)
        self.assertEqual(sum(rows[:40000]), 38000)
        self.assertEqual(sum(rows[40000:]), 19)

    def test_contributing_keys(self):
        with tempfile.TemporaryDirectory() as root:
            self.require_publish(root)
            keys = Path(root) / "keys"
            command = [
                sys.executable, "-I", str(Path(__file__).with_name("queries.py")),
                str(keys),
            ]
            options = ["exact", "--expand", "2", "--count", "20"]
            keys.write_bytes(b"\xff\n")
            out = Path(root) / "invalid"
            result = subprocess.run(
                [*command, str(out), *options, "--length", "6"],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"printable ASCII", result.stderr)
            self.assertFalse(out.exists())
            for mode, data, flags, expected in (
                ("names", b"a\nb\n", [], [b"a/000000", b"b/000001"]),
                ("fixed", b"a\n", ["--length", "6"], [b"000000", b"000001"]),
            ):
                keys.write_bytes(data + b"\xff")
                out = Path(root) / mode
                subprocess.run([*command, str(out), *options, *flags], check=True)
                self.assertEqual((out / "keys.txt").read_bytes().splitlines(), expected)

    def test_expansion_limit(self):
        with tempfile.TemporaryDirectory() as root:
            keys = Path(root) / "keys"
            keys.write_bytes(b"x" * 4290)
            output = Path(root) / "out"
            command = [
                sys.executable, "-I", str(Path(__file__).with_name("queries.py")),
                str(keys), str(output), "exact", "--expand", "1000000",
            ]
            for flags in ([], ["--length", "4295"]):
                result = subprocess.run(command + flags, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn(b"32-bit arena", result.stderr)
                self.assertFalse(output.exists())

    def test_exact_gap(self):
        miss = runpy.run_path(str(Path(__file__).with_name("queries.py")))["exact_miss"]
        pairs = {chr(a) + chr(b) for a in range(32, 127) for b in range(32, 127)}
        sparse = miss({"zz"}, 2)
        self.assertEqual(len(sparse), 2)
        self.assertEqual(sum(c != "z" for c in sparse), 1)
        for gap in ("  ", " A", "A ", "~~"):
            self.assertEqual(miss(pairs - {gap}, 2), gap)

    def test_edit_chunks(self):
        module = runpy.run_path(str(Path(__file__).with_name("queries.py")))
        for width in (4095, 4096, 4097, 8200):
            key = "a" * width
            for pos in (0, 4095, 4096, 8191, 8192, width - 1):
                if pos >= width:
                    continue
                edit = (key, pos, "b")
                q = module["apply_edit"](edit, "/payload")
                for other in (q[:pos + 1], q, q[:-2], q + "x", q[:-1] + "a"):
                    terms = sorted(["!", "~", key, other])
                    self.assertEqual(
                        module["edit_hits"](edit, "/payload", terms),
                        any(q.startswith(k) for k in terms),
                    )

    def test_suffix_order_and_scratch(self):
        module = runpy.run_path(str(Path(__file__).with_name("queries.py")))
        edit = ("a" * 8193, 4096, "b")
        head = module["apply_edit"](edit, "")
        terms = [head + c for c in "bdf"]
        for c in "abcdefg":
            self.assertEqual(
                module["edit_hits"](edit, c, terms), c in "bdf"
            )

        # Disallow slices larger than one comparison chunk, including
        # on a rejected edit where only the appended payload matches.
        class Bounded(str):
            def __getitem__(self, key):
                if (
                    isinstance(key, slice)
                    and len(range(*key.indices(len(self)))) > module["EDIT_CHUNK"]
                ):
                    raise AssertionError("unbounded query slice")
                return super().__getitem__(key)

        long_key = Bounded("a" * (1 << 20))
        terminal = "b" + "a" * (len(long_key) - 1) + "/pay"
        self.assertIsNone(
            module["guarded_edit"]((long_key, 0, "b"), "/payload", [terminal])
        )

    def test_short_misses(self):
        module = runpy.run_path(str(Path(__file__).with_name("queries.py")))
        alphabet = [chr(c) for c in range(32, 127)]
        neighbors = {"a" + c for c in alphabet} | {c + "a" for c in alphabet}
        self.assertEqual(
            set(module["short_misses"](2, {"aa"}, "", [])), neighbors - {"aa"}
        )
        terminals = sorted(neighbors)
        long_key = "a" * 4096
        for pos in (0, 1, 2, len(long_key) - 1):
            self.assertIsNone(
                module["guarded_edit"]((long_key, pos, " "), "/payload", terminals)
            )
        gaps = {"~a", "!b"}
        pairs = {a + b for a in alphabet for b in alphabet} - gaps
        for suffix, terminals in [("", []), ("/payload", sorted(pairs))]:
            queries = module["short_misses"](2, pairs, suffix, terminals)
            self.assertEqual(set(queries), {gap + suffix for gap in gaps})

    def test_dense_exact(self):
        self.check_dense("exact", b"")

    def test_dense_prefix(self):
        self.check_dense("longest", b"/payload")

    def check_dense(self, mode, suffix):
        with tempfile.TemporaryDirectory() as root:
            keys = Path(root) / "keys"
            target = Path(root) / "data"
            command = [
                sys.executable,
                "-I",
                str(Path(__file__).with_name("queries.py")),
                str(keys),
                str(target),
                mode,
                "--count",
                "20",
            ]
            for invalid in (
                b"\xff",
                b"foo\vbar",
                b"foo\fbar",
                b"foo\rbar",
                b"\n",
                b"a\na",
            ):
                keys.write_bytes(invalid)
                self.assertEqual(
                    subprocess.run(command, capture_output=True).returncode, 2
                )
                self.assertFalse(target.exists())

            alphabet = [bytes([code]) for code in range(32, 127)]
            extra = [b"X" * (1 << 20)] if suffix else []
            keys.write_bytes(b"\n".join(alphabet + extra))
            invalid_out = command.copy()
            parent = Path(root) / "should-not-exist"
            invalid_out[4] = str(parent / "stream")
            result = subprocess.run(invalid_out, capture_output=True, timeout=30)
            self.assertFalse(parent.exists())
            self.assertIn(b"no single-byte mutation", result.stderr)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(target.exists())

            if suffix:
                # Every non-space initial and every space + byte match.
                # Later positions of the long key cannot make a miss.
                dense = alphabet[1:] + [b" " + c for c in alphabet] + extra
                keys.write_bytes(b"\n".join(dense))
                result = subprocess.run(command, capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 2)
                self.assertIn(b"no single-byte mutation", result.stderr)
                self.assertFalse(target.exists())

                path = b"a" * 300
                unreachable = [
                    path[:i] + c
                    for i in range(len(path) + 1)
                    for c in alphabet
                    if i == len(path) or c != path[i : i + 1]
                ]
                pairs = [a + b for a in alphabet for b in alphabet]
                nested = [b"X" * n for n in range(1024, 2048)]
                for branches in (pairs, unreachable):
                    keys.write_bytes(b"\n".join(branches + nested))
                    result = subprocess.run(command, capture_output=True, timeout=30)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(b"no single-byte mutation", result.stderr)
                    self.assertFalse(target.exists())

            self.require_publish(root)
            # The only short miss is space. Short and long keys should
            # both contribute, even if only the long ones are sparse.
            for n in (8, 512):
                mixed = alphabet[1:] + [
                    b" " + str(i).zfill(4095).encode() for i in range(n)
                ]
                keys.write_bytes(b"\n".join(mixed))
                probe = command.copy()
                probe[4] = str(Path(root) / f"mixed{n}")
                probe[-1] = "200"
                result = subprocess.run(probe, check=True, capture_output=True)
                self.assertNotIn(b"fallback", result.stderr)
                rows = (Path(probe[4]) / "queries.tsv").read_bytes().splitlines()
                short = rows.count(b"4294967295\t " + suffix)
                if n == 8:
                    self.assertTrue(140 < short < 190, short)
                else:
                    self.assertTrue(0 < short < 80, short)
            # All ordinary replacements hit. The rare long key must
            # still contribute a miss through a leading space edit.
            if suffix:
                blocked = alphabet[1:-1] + [b"~" + c for c in alphabet[1:]]
                keys.write_bytes(b"\n".join([*blocked, b"x" * 4096]))
                probe = command.copy()
                probe[4] = str(Path(root) / "blocked")
                probe[-1] = "2000"
                subprocess.run(probe, check=True)
                rows = (Path(probe[4]) / "queries.tsv").read_bytes().splitlines()
                self.assertTrue(b"4294967295\t " + b"x" * 4095 + suffix in rows)
            else:
                pairs = [a + b for a in alphabet[1:] for b in alphabet[1:]]
                keys.write_bytes(b"\n".join([*pairs, b"x" * 4096]))
                probe = command.copy()
                probe[4] = str(Path(root) / "blocked")
                probe[-1] = "2000"
                subprocess.run(probe, check=True)
                rows = (Path(probe[4]) / "queries.tsv").read_bytes().splitlines()
                short = {row for row in rows if row.startswith(b"4294967295\t")}
                self.assertGreater(len(short), 160)
            if suffix:
                # Every edit of a long key still has a stored prefix.
                mixed = [*alphabet[1:], b" /", b" x"]
                mixed += [f"xx{i:06}".encode() for i in range(50000)]
                keys.write_bytes(b"\n".join(mixed))
                probe[4] = str(Path(root) / "crowded")
                subprocess.run(probe, check=True)
                rows = (Path(probe[4]) / "queries.tsv").read_bytes().splitlines()
                negatives = {row for row in rows if row.startswith(b"4294967295\t")}
                self.assertGreater(len(negatives), 1)
            # Comparable widths also need access to space mutations.
            keys.write_bytes(
                b"\n".join(alphabet[1:] + [b" " + c for c in alphabet[1:]])
            )
            probe = command.copy()
            probe[4] = str(Path(root) / "adjacent")
            probe[-1] = "200"
            subprocess.run(probe, check=True)
            rows = (Path(probe[4]) / "queries.tsv").read_bytes().splitlines()
            if suffix:
                # The " /" prefix covers the one-byte space mutation.
                self.assertEqual(rows.count(b"4294967295\t  " + suffix), 190)
            else:
                self.assertTrue(50 < rows.count(b"4294967295\t ") < 140)

            if suffix:
                # Only one pair is missing. Put its neighbors last.
                gap = b"  "
                almost = sorted((k for k in pairs if k != gap), key=lambda k: b" " in k)
                keys.write_bytes(b"\n".join(almost))
                probe = command.copy()
                probe[4] = str(Path(root) / "gap")
                subprocess.run(probe, check=True)
                rows = (Path(root) / "gap" / "queries.tsv").read_bytes().splitlines()
                self.assertEqual(rows.count(b"4294967295\t" + gap + suffix), 19)
            else:
                # All one-byte strings match. Sample only two-byte keys
                # for negatives, without changing the hit population.
                keys.write_bytes(b"\n".join([*alphabet, b"xx"]))
                probe = command.copy()
                probe[4] = str(Path(root) / "width")
                result = subprocess.run(probe, check=True, capture_output=True)
                self.assertNotIn(b"fallback", result.stderr)
                stream = Path(probe[4]) / "queries.tsv"
                misses = [
                    row.split(b"\t")[1]
                    for row in stream.read_bytes().splitlines()
                    if row.startswith(b"4294967295\t")
                ]
                self.assertEqual(len(misses), 19)
                self.assertTrue(all(len(q) == 2 for q in misses))
                dense = alphabet[1:] + [
                    a + b for a in alphabet for b in alphabet if a + b != b"  "
                ]
                keys.write_bytes(b"\n".join(dense))
                probe = command.copy()
                probe[4] = str(Path(root) / "several")
                probe[-1] = "4000"
                subprocess.run(probe, check=True)
                stream = Path(probe[4]) / "queries.tsv"
                misses = {
                    row.split(b"\t")[1]
                    for row in stream.read_bytes().splitlines()
                    if row.startswith(b"4294967295\t")
                }
                self.assertEqual(misses, {b" ", b"  "})
            keys.write_bytes(b"\r\n".join(alphabet[1:]) + b"\r\n")
            subprocess.run(command, check=True)
            stream = target / "queries.tsv"
            if os.name == "posix":
                self.assertEqual(target.stat().st_mode & 0o077, 0)
                for path in target.iterdir():
                    self.assertEqual(path.stat().st_mode & 0o077, 0)
            rows = stream.read_bytes().splitlines()
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows.count(b"4294967295\t " + suffix), 19)
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)
            self.assertEqual(stream.read_bytes().splitlines(), rows)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--benchmark":
        QueryTest.benchmark = sys.argv[2]
        del sys.argv[1:3]
    if "--absl" in sys.argv:
        sys.argv.remove("--absl")
        QueryTest.controls.append(b"absl")
    if "--ntfs" in sys.argv:
        sys.argv.remove("--ntfs")
        QueryTest.controls.extend([b"gperf", b"frozen"])
    unittest.main()

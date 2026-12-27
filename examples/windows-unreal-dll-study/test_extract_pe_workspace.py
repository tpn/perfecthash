# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable x64 PE parser cases and a reusable 50-module CTest workspace."""

import contextlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import extract_pe_workspace as pe
import sample_windows as sampler

BASE = 0x180000000
OPTIONAL = 0x98
DIRECTORIES = OPTIONAL + 112


def align(size, alignment):
    return (size + alignment - 1) & -alignment


def image(count=2, base=BASE):
    # Nonuniform spacings leave gaps where a sampled PC has no unwind record.
    starts = [0x1000 + 32 * i + 16 * (i % 2) for i in range(count)]
    code_size = align(32 * count + 0x100, 512)
    rva = align(0x1000 + code_size, 4096)
    raw = 0x200 + code_size
    size = align(12 * count, 512)
    pdata = rva + 4096
    data = bytearray(raw + 0x400 + size)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 60, OPTIONAL - 24)
    struct.pack_into(
        "<4sHH12xH2xH", data, OPTIONAL - 24, b"PE\0\0", 0x8664, 3, 240, 0x20B
    )
    struct.pack_into("<QII", data, OPTIONAL + 24, base, 4096, 512)
    struct.pack_into("<II", data, OPTIONAL + 56, align(pdata + size, 4096), 512)
    struct.pack_into("<I", data, OPTIONAL + 108, 16)
    struct.pack_into(
        "<8sIIII12xI",
        data,
        OPTIONAL + 240,
        b".text",
        code_size,
        0x1000,
        code_size,
        0x200,
        0x60000020,
    )
    struct.pack_into(
        "<8sIIII12xI",
        data,
        OPTIONAL + 280,
        b".rdata",
        0x400,
        rva,
        0x400,
        raw,
        0x40000040,
    )
    struct.pack_into(
        "<8sIIII12xI",
        data,
        OPTIONAL + 320,
        b".pdata",
        12 * count,
        pdata,
        size,
        raw + 0x400,
        0x40000040,
    )

    struct.pack_into("<II", data, DIRECTORIES + 3 * 8, pdata, 12 * count)
    data[raw + 0x300] = 1
    for index, start in enumerate(starts):
        struct.pack_into(
            "<III", data, raw + 0x400 + 12 * index, start, start + 12, rva + 0x300
        )
    # Guard table pointer is a VA with a 5-byte stride per entry.
    struct.pack_into("<II", data, DIRECTORIES + 10 * 8, rva, 148)
    struct.pack_into("<I", data, raw, 148)
    struct.pack_into("<QQI", data, raw + 128, base + rva + 0x100, 2, 0x10000400)
    struct.pack_into("<IBIB", data, raw + 0x100, 0x1000, 1, 0x1010, 0)
    # One name, one ordinal, an alias, a hole, data, and a forwarder.
    struct.pack_into("<II", data, DIRECTORIES, rva + 0x200, 0x80)
    struct.pack_into(
        "<7I",
        data,
        raw + 0x20C,
        rva + 0x248,
        1,
        6,
        1,
        rva + 0x230,
        rva + 0x250,
        rva + 0x254,
    )
    struct.pack_into("<8sIH8s", data, raw + 0x248, b"sim.dll", rva + 0x256, 0, b"Tick")
    struct.pack_into("<10s", data, raw + 0x270, b"core.Next")
    struct.pack_into(
        "<6I", data, raw + 0x230, 0x1000, 0x1020, 0x1000, 0, rva + 0x300, rva + 0x270
    )
    return data


def run(*args):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        pe.main(list(map(str, args)))
    return json.loads(stdout.getvalue())


def fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    # CTest owns this generated data. Keep the parser's empty-directory rule
    # on repeat runs and leave all unrelated paths untouched.
    output = root / "workspace"
    marker = root / ".generated-pe-fixture"
    if output.exists() and not marker.is_file():
        raise ValueError("use a fresh fixture directory")
    marker.touch()
    for name in ("modules.txt", "counts.json", "process-64.keys"):
        (output / name).unlink(missing_ok=True)
    for index in range(50):
        for ext in ("keys", "ranges"):
            (output / f"{index}.{ext}").unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        paths = []
        count, extra = divmod(131072, 50)
        for index in range(50):
            path = Path(tmp) / f"{index}.dll"
            path.write_bytes(image(count + (index < extra)))
            paths.append(path)
        summary = run("--output", output, *paths)
        if summary["keys"] != 131072 or summary["modules"] != 50:
            raise ValueError("unexpected fixture dimensions")
        return summary


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "work"
        self.first = self.root / "image one.dll"
        self.second = self.root / "image two.exe"
        self.first.write_bytes(image())
        self.second.write_bytes(image(3))

    def test_directories(self):
        for mode, expected in [
            ("pdata", (0x1000, 0x1030)),
            ("guard", (0x1000, 0x1010)),
            ("exports", (0x1000, 0x1020)),
            ("union", (0x1000, 0x1010, 0x1020, 0x1030)),
        ]:
            output = self.root / mode
            result = run(
                self.first,
                "--layout",
                "preferred",
                "--source",
                mode,
                "--output",
                output,
            )
            self.assertEqual(result["keys"], len(expected))
            self.assertEqual(
                (output / "0.keys").read_bytes(),
                struct.pack(f"<{len(expected)}I", *expected),
            )
            self.assertEqual(
                (output / "0.ranges").read_bytes(),
                struct.pack("<4I", 0x1000, 0x100C, 0x1030, 0x103C),
            )
            self.assertEqual(
                (output / "process-64.keys").read_bytes(),
                struct.pack(f"<{len(expected)}Q", *(BASE + a for a in expected)),
            )
        self.assertEqual(self.first.read_bytes(), image())

    def test_live_order(self):
        bases = self.root / "map.txt"
        bases.write_text(
            f"0x200000000 {self.first}\n{BASE} {self.second}\n", encoding="utf-8-sig"
        )
        result = run("--bases", bases, "--output", self.output)
        self.assertEqual(result["keys"], 5)
        self.assertEqual(
            (self.output / "modules.txt").read_text().splitlines(),
            [f"{BASE} 16384 0", f"{0x200000000} 16384 1"],
        )
        self.assertEqual(
            struct.unpack("<5Q", (self.output / "process-64.keys").read_bytes()),
            (BASE + 0x1000, BASE + 0x1030, BASE + 0x1040, 0x200001000, 0x200001030),
        )
        counts = json.loads((self.output / "counts.json").read_text())
        self.assertEqual([m["input"] for m in counts], [1, 0])
        self.assertNotIn("image", json.dumps(counts))

    def test_sampler_relocation(self):
        child = Mock()
        child.poll.side_effect = [None] * 8 + [0]
        args = SimpleNamespace(
            command=[self.second], seconds=2, prefix="", stream=True, burst=2
        )
        dll = (16, self.first)
        exe = (16, self.second)
        maps = [{100: dll}, {100: dll, 200: exe}, {200: exe}]
        rows = [(1, 101), (2, 116), (3, 208)]
        bases, samples, stream = io.StringIO(), io.StringIO(), io.StringIO()
        reference = {self.first.name: 500}
        with (
            patch.object(sampler, "snapshot", return_value=rows),
            patch.object(sampler, "modules", side_effect=maps),
            patch.object(
                sampler.time,
                "perf_counter_ns",
                side_effect=[
                    0,
                    0,
                    20_000_000,
                    40_000_000,
                    50_000_000,
                    80_000_000,
                    85_000_000,
                ],
            ),
            contextlib.redirect_stdout(stream),
        ):
            stats = sampler.capture(None, child, args, bases, samples, reference)
        self.assertEqual(stats["thread_contexts"], 15)
        self.assertEqual(stats["dll_samples"], 2)
        self.assertEqual(samples.getvalue(), "1 1 101\n2 1 101\n3 3 208\n4 3 208\n")
        self.assertEqual(stream.getvalue(), "1 1 501\n2 1 501\n")
        self.assertEqual(bases.getvalue(), f"100 {self.first}\n200 {self.second}\n")
        with self.assertRaises(ValueError):
            sampler.publish({100: dll}, {200: dll}, bases)
        with self.assertRaises(ValueError):
            sampler.publish({100: dll}, {108: exe}, bases)

    def test_blocked_stream_deadline(self):
        args = SimpleNamespace(
            command=[self.second], seconds=0.25, prefix="", stream=True, burst=1
        )
        # A stalled consumer releases stdout only once the child is gone.
        stream = Mock()
        with (
            subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(15)"]
            ) as child,
            patch.object(sampler, "snapshot", return_value=[(1, 101)]),
            patch.object(sampler, "modules", return_value={100: (16, self.first)}),
            contextlib.redirect_stdout(stream),
        ):
            stream.flush.side_effect = lambda: child.wait(timeout=5)
            stats = sampler.supervise(
                None, child, args, io.StringIO(), io.StringIO(), None
            )
        stream.flush.assert_called_once()
        self.assertTrue(stats["timed_out"])
        self.assertEqual(stats["seconds"], args.seconds)
        self.assertNotEqual(stats["exit_code"], 0)

    def test_early_exit(self):
        child = Mock(returncode=0)
        child.poll.return_value = 0
        args = SimpleNamespace(seconds=8, burst=1)
        stats = sampler.supervise(None, child, args, None, None, None)
        self.assertFalse(stats["timed_out"])
        self.assertEqual(stats["exit_code"], 0)
        child.terminate.assert_not_called()

    def test_layouts(self):
        images = self.root / "list"
        images.write_text(f"{self.first}\n{self.second}\n", encoding="utf-8")
        for layout in ("packed", "aslr"):
            folder = self.root / layout
            run("--output", folder, "--images", images, "--layout", layout)
            bases = [
                int(line.split()[0])
                for line in (folder / "modules.txt").read_text().splitlines()
            ]
            self.assertTrue(all(base % 65536 == 0 for base in bases))
            self.assertGreaterEqual(bases[1] - bases[0], 65536)
            self.assertEqual(bases[0] >> 32 == bases[1] >> 32, layout == "packed")
        run("--output", self.output, self.first, self.second)
        self.assertEqual(
            (self.output / "process-64.keys").read_bytes(),
            (self.root / "aslr/process-64.keys").read_bytes(),
        )

    def test_missing_source(self):
        self.second.write_bytes(image(0))
        result = run("--output", self.output, self.first, self.second)
        self.assertEqual((result["modules"], result["skipped"]), (1, 1))
        self.assertEqual(result["exports"], 4)

    def test_rejected(self):
        for args in [
            ("--layout", "preferred", self.first, self.second),
            (self.first, self.first),
        ]:
            stderr = contextlib.redirect_stderr(io.StringIO())
            with self.assertRaises(SystemExit), stderr:
                run("--output", self.output, *args)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        marker = self.output / "modules.txt"
        marker.write_bytes(b"original")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            run("--output", self.output, self.first)
        self.assertEqual(marker.read_bytes(), b"original")

    def test_malformed_tables(self):
        for offset, value in [
            (OPTIONAL - 20, 0xAA64),  # wrong machine
            (OPTIONAL + 108, 17),  # directory overrun
            (DIRECTORIES + 24, 0x23FF),  # crossing end of section
            (DIRECTORIES + 28, 23),  # partial exception record
            (0x400 + 136, 0xFFFFFFFF),  # Guard count overrun
            (0x400 + 0x214, 0xFFFFFFFF),  # export count overrun
            (0x400 + 0x404, 0x1000),  # empty exception range
            (0x400 + 0x40C, 0x1008),  # overlapping ranges
        ]:
            data = image()
            struct.pack_into("<I", data, offset, value)
            self.first.write_bytes(data)
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                pe.extract(self.first, "pdata")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--fixture":
        print(json.dumps(fixture(Path(sys.argv[2]))))
    else:
        unittest.main()

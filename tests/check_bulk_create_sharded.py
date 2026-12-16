# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise BulkCreate sharding with real processes and simulated solver CSVs."""

import argparse
import csv
import fcntl
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bulk_create_sharded as bulk
from check_chm02_benchmark import PREFIX, WINNER, result

UUID = "GPU-12345678-1234-1234-1234-123456789012"
NAMES = ("Absent.keys", "First.keys", "Race-A.keys")
SEEDS = {
    1: [2083340039, 3986390571, 236456704],
    3: [3552926975, 2131928965, 487592192],
    8: [1344785935, 2742131009, 454366976],
    0: [0, 0, 0],
}


def fake_worker():
    """The same 11 global positions on two ranks in different file orders."""
    mode = os.environ["FAKE_MODE"]
    rank = int(Path.cwd().name)
    limit = 6 - rank
    if (
        os.environ["CUDA_VISIBLE_DEVICES"] != f"7,{UUID}"
        or f"--CuDevices={1 - rank}" not in sys.argv
        or f"--CuAttemptShard={rank},2" not in sys.argv
        or f"--AttemptsBeforeTableResize={limit}" not in sys.argv
        or "--MaxNumberOfTableResizes=0" not in sys.argv
    ):
        sys.exit(31)
    Path("pid.tmp").write_text(str(os.getpid()))
    Path("pid.tmp").rename("pid")
    peer = Path.cwd().parent / str(1 - rank) / "pid"
    deadline = time.monotonic() + 5
    while not peer.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    if not peer.exists():
        sys.exit(32)
    if rank == 1 and mode in ("timeout", "bad-peer"):
        # Rank 0 exits with a valid CSV or a missing row. The latter must
        # stop this worker even when there is no deadline.
        time.sleep(10)
        sys.exit(32)
    if mode == "nohup" and rank == 1:
        os.kill(os.getppid(), signal.SIGHUP)
    if mode in ("failure", "interrupt", "hangup", "quit"):
        if rank == 1:
            if mode == "failure":
                sys.exit(17)
            signals = {"hangup": signal.SIGHUP, "quit": signal.SIGQUIT}
            os.kill(os.getppid(), signals.get(mode, signal.SIGTERM))
        time.sleep(10)
    cancel = mode != "uncancelled"
    if cancel:
        fd = int(os.environ["PH_BULK_BOUND_FD"])
        header = struct.pack("<8sII48x", b"PHBOUND1", 2, len(NAMES))
        seals = 2 | 4  # F_SEAL_SHRINK | F_SEAL_GROW
        if (
            os.pread(fd, 64, 0) != header
            or fcntl.fcntl(fd, getattr(fcntl, "F_GET_SEALS", 1034)) & seals != seals
            or os.fstat(fd).st_size != 64 + len(NAMES) * 320
        ):
            sys.exit(33)
    elif "PH_BULK_BOUND_FD" in os.environ:
        sys.exit(34)
    if mode == "multiarch":
        first = os.environ["LD_LIBRARY_PATH"].split(os.pathsep)[0]
        if Path(first) != Path(sys.argv[0]).parents[1] / "lib/x86_64-linux-gnu":
            sys.exit(36)

    rows = []
    code = 0
    for name in reversed(NAMES) if rank else NAMES:
        bound = 0
        if name == "First.keys":
            hit = 1 if rank == 0 else 0
            if rank and cancel:
                bound = 3 if mode == "unverified" else 1
        elif name == "Race-A.keys":
            hit = (3, 8)[rank]
        else:
            hit = 0
        if cancel:
            offset = 64 + NAMES.index(name) * 320
            if os.pread(fd, 256, offset) != name.encode().ljust(256, b"\0"):
                sys.exit(35)
            if hit and not rank and mode != "missing-winner":
                os.pwrite(fd, struct.pack("<Q", hit), offset + 256)
            if mode != "legacy":
                print(f"PHBOUND1 {name} {bound}", file=sys.stderr)

        count = limit
        if hit:
            count = (hit + 1) // 2
        elif bound:
            count = bound // 2
        row = result(WINNER if hit else PREFIX)
        row.update(
            CommandLineW="".join(sys.argv),
            KeysFullPath=str(Path(sys.argv[1]) / name),
            MaximumConcurrency=1,
            Attempts=count,
            FailedAttempts=count - bool(hit),
            AttemptThatFoundBestGraph=count if hit else 0,
            WarpVertexCollisionFailures=0,
            CyclicGraphFailures=count - bool(hit),
            RngWinningSubsequence=hit,
            Seed1=SEEDS[hit][0],
            Seed2=SEEDS[hit][1],
            Seed3=SEEDS[hit][2],
        )
        if mode == "double-slash":
            row["KeysFullPath"] = "/" + row["KeysFullPath"]
        if mode == "wrong-directory":
            row["KeysFullPath"] = "//other/" + name
        if bound:
            row["TableCreateResult"] = bulk.chm02.NO_SOLUTION
        if not hit:
            code = code or (129 if bound else 130)
        rows.append(row)
    with Path("PerfectHashBulkCreate_1.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[:-1] if mode in ("missing-row", "bad-peer") else rows)
    sys.exit(code)


class BulkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.keys = self.root / "keys"
        self.keys.mkdir()
        for name in NAMES:
            with (self.keys / name).open("wb") as stream:
                stream.truncate(WINNER.size * 4)
        self.exe = self.root / "bin" / "PerfectHashBulkCreate"
        self.exe.parent.mkdir()
        self.exe.write_text(
            f"#!{sys.executable} -B\nimport sys\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
            "from check_bulk_create_sharded import fake_worker\nfake_worker()\n"
        )
        self.exe.chmod(0o700)
        lib = self.root / "lib"
        lib.mkdir()
        for name in ("libPerfectHash.so", "libPerfectHashCuda.so"):
            (lib / name).touch()

    def launch(self, mode, failure=None):
        out = self.root / mode
        cmd = [
            sys.executable,
            "-B",
            bulk.__file__,
            "--exe",
            str(self.exe),
            "--gpus",
            f"{UUID},0",
            "--attempts",
            "11",
            "--timeout",
            {"timeout": "2", "bad-peer": "0"}.get(mode, "8"),
            str(self.keys),
            str(out),
        ]
        if mode == "uncancelled":
            cmd.append("--no-cancel")
        if mode == "multiarch":
            lib = self.root / "lib/x86_64-linux-gnu"
            lib.mkdir()
            for path in lib.parent.glob("*.so"):
                path.rename(lib / path.name)
            cmd.extend(["--lib-dir", str(lib)])
        env = dict(
            os.environ,
            FAKE_MODE=mode,
            CUDA_VISIBLE_DEVICES=f"7,{UUID}",
            PH_BULK_BOUND_FD="999",
        )

        # Set dispositions only in this single-threaded test's child.
        def set_signals():
            hup = signal.SIG_IGN if mode == "nohup" else signal.SIG_DFL
            signal.signal(signal.SIGHUP, hup)
            signal.signal(signal.SIGQUIT, signal.SIG_DFL)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)

        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            preexec_fn=set_signals,
        )
        if failure:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(failure, proc.stderr)
            self.assertFalse((out / "summary.json").exists())
            return None
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ordinals and UUIDs", proc.stderr)
        self.assertIn("Race-A.keys\t3\t0", proc.stdout)
        return json.loads((out / "summary.json").read_text())["tables"]

    def test_earliest_and_exhausted(self):
        for mode in ("cancel", "uncancelled"):
            with self.subTest(mode=mode):
                tables = self.launch(mode)
                self.assertEqual(list(tables), list(NAMES))
                self.assertEqual(tables["Race-A.keys"]["seeds"], SEEDS[3])
                self.assertEqual(tables["Race-A.keys"]["shards"][1]["winner"], 8)
                self.assertIsNone(tables["Absent.keys"]["winner"])
                self.assertEqual(tables["Absent.keys"]["attempts"], 11)
                self.assertEqual(
                    tables["First.keys"]["attempts"], 1 if mode == "cancel" else 6
                )

    def test_linux_leading_separators(self):
        self.launch("double-slash")
        self.launch("wrong-directory", "unexpected or duplicate input")

    def test_directory_aliases(self):
        other = self.root / "other"
        other.mkdir()
        name = NAMES[0]
        (other / name).write_bytes(b"data")
        with bulk.group_inputs([self.keys, other], self.root / "out") as (
            stage,
            files,
            names,
        ):
            self.assertEqual(len(files), len(NAMES) + 1)
            paths = {source: stage / alias for alias, source in names.items()}
            self.assertEqual(paths[f"1/{name}"].read_bytes(), b"data")
            self.assertTrue(paths[f"0/{name}"].samefile(self.keys / name))
        self.assertFalse(stage.exists())
        with (
            self.assertRaisesRegex(ValueError, "input files changed"),
            bulk.group_inputs([self.keys], self.root / "single"),
        ):
            (self.keys / name).unlink()

    def test_invalid_inputs_leave_destination_available(self):
        self.launch('bad"output', "unsupported double quote")
        self.assertFalse((self.root / 'bad"output').exists())
        saved = self.keys.rename(self.root / "saved")
        self.launch("retry", "no .keys files")
        self.assertFalse((self.root / "retry").exists())
        saved.rename(self.keys)
        self.launch("retry")

    def test_output_cannot_add_an_input(self):
        for output in (self.keys / "New.keys", self.keys / "New.keys" / "results"):
            with (
                self.assertRaisesRegex(ValueError, "output would add"),
                bulk.group_inputs([self.keys], output),
            ):
                self.fail("accepted a conflicting output directory")
            self.assertFalse((self.keys / "New.keys").exists())

    def test_multiarch_library_layout(self):
        self.launch("multiarch")

    def test_bad_evidence(self):
        for mode, expected in (
            ("legacy", "PHBOUND1"),
            ("unverified", "unverified bound"),
            ("missing-winner", "shared minimum"),
            ("missing-row", "missing CSV inputs"),
        ):
            with self.subTest(mode=mode):
                self.launch(mode, expected)

    def test_inherited_hangup_ignore(self):
        self.launch("nohup")

    def test_failure_reaps_workers(self):
        for mode, expected in (
            ("failure", "rank 1 exited 17"),
            ("timeout", "workers exceeded"),
            ("bad-peer", "missing CSV inputs"),
            ("interrupt", "interrupted"),
            ("hangup", "interrupted"),
            ("quit", "interrupted"),
        ):
            with self.subTest(mode=mode):
                self.launch(mode, expected)
                for rank in ("0", "1"):
                    pid = int((self.root / mode / rank / "pid").read_text())
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)

    def test_reject_bad_row(self):
        row = result(WINNER)
        row.update(MaximumConcurrency="1")
        bulk.check_row(row, WINNER, 0, 1, 0)
        for key in (
            "Attempts",
            "Seed3",
            "Algorithm",
            "FailedAttempts",
            "CuVerifyMicroseconds",
            "NumberOfVertices",
            "RngWinningSubsequence",
            "NumberOfTableResizeEvents",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bulk.check_row(
                    {**row, key: "0" if row[key] != "0" else "1"}, WINNER, 0, 1, 0
                )
        with self.assertRaisesRegex(ValueError, "cancellation"):
            bulk.check_row(result(PREFIX), WINNER, 0, 1, WINNER.limit)

    def test_device_mask(self):
        # Even if CUDA stops before the final entry, the worker sees
        # the original mask and must request ordinal 2 within that mask.
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,999,1"):
            args = argparse.Namespace(
                exe=self.exe, keys=self.keys, seed=12345, gpus=bulk.devices("2")
            )
            self.assertIn("--CuDevices=2", bulk.command(args, 0, self.root, 8))
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,999,0"),
            self.assertRaisesRegex(ValueError, "duplicate"),
        ):
            bulk.devices("2")
        uuid = UUID.replace("1234", "aBcD")
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=uuid):
            self.assertEqual(bulk.devices(uuid.upper()), bulk.devices("0"))
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5,4"):
            self.assertEqual(bulk.devices("1,0"), ["4", "5"])
            for value in ("2", "-1", UUID, "0,", "0.1"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    bulk.devices(value)


if __name__ == "__main__":
    unittest.main()

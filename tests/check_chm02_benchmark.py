# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks for the fixed-size CUDA benchmark."""

import argparse
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_chm02 as bench

WINNER = bench.Case("winner", 12288, "fastrange", 12345, 2409991)
PREFIX = bench.Case("prefix", 12288, "fastrange", 12345, 2409990)


def result(case):
    """Representative first-winner and exhausted-prefix CSV fields."""
    winner = case == WINNER
    return {
        "Algorithm": "Chm02",
        "HashFunction": "Mulshrolate2RX",
        "MaskFunction": "And",
        "RngName": "Philox43210",
        "RngFlags": "0",
        "RngStartSeed": "0x3039",
        "RngStartSubsequence": "0",
        "RngStartOffset": "0",
        "RngWinningSeed": "0x3039" if winner else "0",
        "RngWinningSubsequence": "0x24c607" if winner else "0",
        "RngWinningOffset": "0",
        "RngWinningCurrentOffset": "3" if winner else "0",
        "NumberOfKeys": "12288",
        "NumberOfEdges": "12288",
        "NumberOfVertices": "25824",
        "NumberOfTableResizeEvents": "0",
        "InitialNumberOfTableResizes": "0",
        "UsePreviousTableSize": "N",
        "MaximumConcurrency": "2",
        "FixedAttempts": "0",
        "MinAttempts": "0",
        "MaxAttempts": "0",
        "FirstGraphWins": "Y",
        "NumberOfUserSeeds": "0",
        "NumberOfSeeds": "3",
        "SolutionFound": "Y" if winner else "N",
        "TableCreateResult": "S_OK" if winner else bench.PREFIX_LIMIT,
        "Attempts": "2409991" if winner else "2409990",
        "SuccessfulAttempts": "1" if winner else "0",
        "NumberOfSolutionsFound": "1" if winner else "0",
        "AttemptThatFoundBestGraph": "2409991" if winner else "0",
        "FailedAttempts": "2409990",
        "VertexCollisionFailures": "0",
        "GpuAndCpuAddKeysSuccess": "0",
        "GpuAndCpuIsAcyclicSuccess": "0",
        "GpuAddKeysSuccessButCpuAddKeysFailures": "0",
        "GpuIsAcyclicButCpuIsCyclicFailures": "0",
        "LowMemory": "N",
        "OutOfMemory": "N",
        "OtherMemoryIssue": "N",
        "WarpVertexCollisionFailures": "1863",
        "CyclicGraphFailures": "2408127",
        "HighestDeletedEdgesCount": "12284",
        "Seed1": "1826357255" if winner else "0",
        "Seed2": "1890374585" if winner else "0",
        "Seed3": "286396928" if winner else "0",
        "SolveMicroseconds": "1000000" if winner else "0",
        "CuVerifyMicroseconds": "10" if winner else "0",
        "VerifyMicroseconds": "11" if winner else "0",
    }


class RunnerTests(unittest.TestCase):
    def test_shard_positions(self):
        for case in (PREFIX, WINNER):
            for width in range(1, 33):
                shards = [bench.local_case(case, r, width) for r in range(width)]
                self.assertEqual(sum(s.limit for s in shards), case.limit)
                for rank, s in enumerate(shards):
                    last = 1 + rank + (s.limit - 1) * width
                    self.assertLessEqual(last, case.limit)
                    self.assertGreater(last + width, case.limit)
                    self.assertEqual(s.kind == "winner", last == bench.FIRST_WIN)
        self.assertEqual(bench.local_case(WINNER, 6, 8).limit, 301249)
        self.assertEqual(bench.local_case(WINNER, 7, 8).limit, 301248)

    def test_shard_local_counter_and_global_subsequence(self):
        case = bench.local_case(WINNER, 6, 8)
        row = dict(
            result(WINNER),
            MaximumConcurrency="1",
            Attempts="301249",
            AttemptThatFoundBestGraph="301249",
            FailedAttempts="301248",
            WarpVertexCollisionFailures="123",
            CyclicGraphFailures="301125",
            HighestDeletedEdgesCount="12280",
        )
        self.assertTrue(bench.validate(row, case, [0], 0, (6, 8))["winner"])
        for field, value in [
            ("RngWinningSubsequence", "301249"),
            ("AttemptThatFoundBestGraph", "2409991"),
            ("WarpVertexCollisionFailures", "122"),
            ("NumberOfTableResizeEvents", "1"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                bench.validate({**row, field: value}, case, [0], 0, (6, 8))
        with self.assertRaisesRegex(ValueError, "wrong global"):
            bench.validate(row, case, [0], 0, (5, 8))

    def test_shard_launch(self):
        devices = [2, 0, 1]
        uuids = {i: f"GPU-00000000-0000-0000-0000-{i + 10:012x}" for i in devices}
        driver = Mock()
        driver.cuInit.return_value = 0

        def get_device(pointer, ordinal):
            pointer._obj.value = ordinal + 10
            return 0

        def get_uuid(buffer, device):
            buffer.raw = device.value.to_bytes(16, "big")
            return 0

        driver.cuDeviceGet.side_effect = get_device
        driver.cuDeviceGetUuid.side_effect = get_uuid
        driver.cuDeviceGetUuid_v2.side_effect = get_uuid
        launches = []

        def simulate(args, *, cwd, env, **kwargs):
            rank, width = map(int, args[-1].split("=")[1].split(","))
            self.assertEqual(args[-1], f"--CuAttemptShard={rank},{width}")
            self.assertEqual(args[6:9], ["1", "--CuConcurrency=1", "--CuDevices=0"])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], uuids[devices[rank]])
            self.assertIn("--MaxNumberOfTableResizes=0", args)
            limit = int(
                next(
                    a.split("=")[1]
                    for a in args
                    if a.startswith("--AttemptsBeforeTableResize=")
                )
            )
            winner = 1 + rank + (limit - 1) * width == bench.FIRST_WIN
            warp = {1: [1863], 2: [405, 1458], 3: [620, 653, 590]}[width][rank]
            highest = {1: [12284], 2: [12284, 12278], 3: [12284, 12280, 12280]}
            row = dict(
                result(WINNER if winner else PREFIX),
                KeysFullPath=args[1],
                CommandLineW="".join(args),
                MaximumConcurrency="1",
                Attempts=str(limit),
                FailedAttempts=str(limit - winner),
                WarpVertexCollisionFailures=str(warp),
                CyclicGraphFailures=str(limit - winner - warp),
                HighestDeletedEdgesCount=str(highest[width][rank]),
                AttemptThatFoundBestGraph=str(limit if winner else 0),
            )
            with (cwd / "PerfectHashTableCreate_test.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
                writer.writerow(row)
            launches.append(rank)
            proc = Mock(pid=10 + rank, returncode=0 if winner else 130)
            proc.poll.return_value = proc.returncode
            return proc

        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "sharded"
            exe = Path(root) / "PerfectHashCreate"
            exe.touch(mode=0o700)
            argv = [
                "bench",
                "--exe",
                str(exe),
                "--long-solve",
                "--shard",
                "--devices",
                "2,0,1",
                "--output",
                str(out),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, clear=True),
                patch.object(os, "access", return_value=True),
                patch.object(bench, "libraries", return_value=[exe]),
                patch.object(bench.ctypes, "CDLL", return_value=driver) as load,
                patch.object(bench.subprocess, "Popen", side_effect=simulate),
                # All three widths and both limits finish before a late poll.
                patch.object(
                    bench.time,
                    "perf_counter_ns",
                    side_effect=[0, 300_000_000_001, 300_000_000_002] * 6,
                ),
            ):
                bench.main()
                load.assert_called_once_with("libcuda.so.1")
                load.reset_mock()
                load.side_effect = [OSError(), driver]
                self.assertEqual(bench.visible_uuids(devices), uuids)
                self.assertEqual(
                    load.call_args_list, [call("libcuda.so.1"), call("libcuda.so")]
                )
                load.side_effect = OSError()
                with self.assertRaises(OSError):
                    bench.visible_uuids(devices)
                load.side_effect = None
                driver.cuDeviceGet.side_effect = lambda ptr, _: get_device(ptr, 0)
                with self.assertRaisesRegex(ValueError, "distinct"):
                    bench.visible_uuids(devices)
            self.assertEqual(launches, [0, 0, 1, 0, 1, 2] * 2)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(len(summary), 6)
            for cell in summary:
                self.assertTrue(cell["sharded"])
                self.assertEqual(cell["attempts"], cell["limit"])
                self.assertEqual(list(cell["medians"]), ["wall_us"])
            receipt = out / "trial-00005/rank-01/process.json"
            self.assertEqual(json.loads(receipt.read_text())["uuid"], uuids[0])

    def test_shard_failure_stops_other_workers(self):
        failed = Mock(pid=11, returncode=94)
        failed.poll.return_value = 94
        busy = Mock(pid=12, returncode=-9)
        busy.poll.return_value = None
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(bench.subprocess, "Popen", side_effect=[busy, failed]),
            patch.object(bench.time, "perf_counter_ns", side_effect=[0, 2_000_000_000]),
            self.assertRaisesRegex(ValueError, "rank 1 exited 94"),
        ):
            bench.run_shards(
                "exe",
                "lib",
                WINNER,
                [0, 1],
                Path(root),
                Path(root) / "trial",
                1,
                {0: "GPU-a", 1: "GPU-b"},
            )
        failed.kill.assert_not_called()
        busy.kill.assert_called_once()
        for proc in [failed, busy]:
            proc.wait.assert_called_once()

    def test_shard_sigterm_during_launch(self):
        worker = Mock(pid=11, returncode=-9)
        worker.poll.return_value = None
        previous = bench.signal.getsignal(bench.signal.SIGTERM)

        def interrupt(*args, **kwargs):
            handler = bench.signal.getsignal(bench.signal.SIGTERM)
            self.assertIsNot(handler, previous)
            handler(bench.signal.SIGTERM, None)
            return worker

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(bench.subprocess, "Popen", side_effect=interrupt) as launch,
            self.assertRaisesRegex(InterruptedError, "SIGTERM"),
        ):
            bench.run_shards(
                "exe",
                "lib",
                WINNER,
                [0, 1],
                Path(root),
                Path(root) / "trial",
                1,
                {0: "GPU-a", 1: "GPU-b"},
            )
        launch.assert_called_once()
        worker.kill.assert_called_once()
        worker.wait.assert_called_once()
        self.assertIs(bench.signal.getsignal(bench.signal.SIGTERM), previous)

    def test_shard_timeout_reaps_every_worker(self):
        procs = [Mock(pid=i, returncode=-9) for i in (11, 12)]
        for proc in procs:
            proc.poll.return_value = None
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(bench.subprocess, "Popen", side_effect=procs),
            patch.object(bench.time, "perf_counter_ns", side_effect=[0, 2_000_000_000]),
            self.assertRaises(TimeoutError),
        ):
            bench.run_shards(
                "exe",
                "lib",
                WINNER,
                [0, 1],
                Path(root),
                Path(root) / "trial",
                1,
                {0: "GPU-a", 1: "GPU-b"},
            )
        for proc in procs:
            proc.kill.assert_called_once()
            proc.wait.assert_called_once()

    def test_widths_and_limits(self):
        large = bench.Case("uniform", 10000000, "bipartite", bench.INTENDED_SEED, 4096)
        devices = [2, 0, 3, 1]
        plan = bench.plan([WINNER, large], devices)
        self.assertEqual([d for _, d in plan], [[2], [2, 0], devices, [2]])
        for case, ordinals in plan:
            cmd = bench.command("exe", case, ordinals, Path("keys"), Path("out"))
            self.assertEqual(cmd[6], str(len(ordinals)))
            self.assertIn(f"--CuConcurrency={len(ordinals)}", cmd)
            self.assertIn("--CuDevices=" + ",".join(map(str, ordinals)), cmd)
            self.assertIn("--MaxNumberOfTableResizes=0", cmd)
            self.assertIn("--InitialNumberOfTableResizes=0", cmd)
            self.assertIn(f"--AttemptsBeforeTableResize={case.limit}", cmd)
            self.assertFalse(any(x.startswith("--FixedAttempts") for x in cmd))
        self.assertIn("--UseBipartiteGraph", cmd)
        self.assertIn("--RngSeed=2315137215790911525", cmd)
        self.assertEqual(large.dimensions, (16777216, 33554432))
        for value in ("0x2021050819811025", "0,0", "-1", "1,"):
            with self.assertRaises(argparse.ArgumentTypeError):
                bench.decimals(value)

    def test_seed_and_size_control(self):
        fast = bench.Case("uniform", 10000000, "fastrange", 0, 4096)
        self.assertEqual(fast.dimensions, (10000000, 21000032))
        self.assertEqual(
            bench.winning_seeds(fast, 5),
            ([3421934605, 2855075035, 453184256, 456478241, 1624676071], 5),
        )
        cyclic = bench.Case("cyclic", 1048576, "fastrange", 12345, 1024)
        cmd = bench.command("exe", cyclic, [0, 1], Path("keys"), Path("out"))
        self.assertIn("--FixedAttempts=1024", cmd)
        self.assertIn("--UseFastRange", cmd)

    def test_reject_false_winners(self):
        row = result(WINNER)
        self.assertTrue(bench.validate(row, WINNER, [0, 1], 0)["winner"])
        with self.assertRaises(ValueError):
            bench.validate(row, WINNER, [0, 1], 130)
        for key in (
            "FirstGraphWins",
            "RngWinningCurrentOffset",
            "SolveMicroseconds",
            "VerifyMicroseconds",
            "GpuAndCpuAddKeysSuccess",
            "GpuAndCpuIsAcyclicSuccess",
            "NumberOfTableResizeEvents",
            "InitialNumberOfTableResizes",
            "NumberOfVertices",
            "MaximumConcurrency",
            "RngStartSeed",
            "WarpVertexCollisionFailures",
            "Attempts",
            "CyclicGraphFailures",
            "RngWinningSubsequence",
            "Seed3",
            "CuVerifyMicroseconds",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.validate(
                    {**row, key: "1" if row[key] == "0" else "0"}, WINNER, [0, 1], 0
                )

    def test_uniform_and_cyclic_rows(self):
        uniform = bench.Case("uniform", 10000000, "fastrange", 0, 4096)
        row = dict(
            result(WINNER),
            HashFunction="MultiplyXorShiftMultiplyRX",
            MaximumConcurrency="1",
            NumberOfKeys="10000000",
            NumberOfEdges="10000000",
            NumberOfVertices="21000032",
            KeysBitmapFlagsHasZero="Y",
            NumberOfSeeds="5",
            RngStartSeed="0",
            RngWinningSeed="0",
            RngWinningSubsequence="5",
            RngWinningCurrentOffset="5",
            Attempts="5",
            AttemptThatFoundBestGraph="5",
            FailedAttempts="4",
            CyclicGraphFailures="4",
            HighestDeletedEdgesCount="9999998",
            WarpVertexCollisionFailures="0",
            Seed1="3421934605",
            Seed2="2855075035",
            Seed3="453184256",
            Seed4="456478241",
            Seed5="1624676071",
        )
        self.assertTrue(bench.validate(row, uniform, [0], 0)["winner"])
        with self.assertRaises(ValueError):
            bench.validate(dict(row, KeysBitmapFlagsHasZero="N"), uniform, [0], 0)

        cyclic = bench.Case("cyclic", 1048576, "fastrange", 12345, 1024)
        row = dict(
            result(PREFIX),
            TableCreateResult=bench.NO_SOLUTION,
            NumberOfKeys="1048576",
            NumberOfEdges="1048576",
            NumberOfVertices="2202048",
            FirstGraphWins="N",
            FixedAttempts="1024",
            Attempts="1024",
            FailedAttempts="1024",
            CyclicGraphFailures="1024",
            WarpVertexCollisionFailures="0",
            HighestDeletedEdgesCount="1040787",
            SolveMicroseconds="50000",
        )
        self.assertFalse(bench.validate(row, cyclic, [0, 1], 0)["winner"])
        with self.assertRaises(ValueError):
            bench.validate(dict(row, FixedAttempts="0"), cyclic, [0, 1], 0)

    def test_negative_control_requires_exact_outcome(self):
        row = result(PREFIX)
        self.assertFalse(bench.validate(row, PREFIX, [0, 1], 130)["winner"])
        with self.assertRaises(ValueError):
            bench.validate(row, PREFIX, [0, 1], 0)
        with self.assertRaisesRegex(ValueError, "EMBEDDED_ERROR_STRINGS"):
            bench.validate(dict(row, TableCreateResult="Unknown"), PREFIX, [0, 1], 130)
        for k, v in (
            ("TableCreateResult", bench.NO_SOLUTION),
            ("Seed1", "1"),
            ("NumberOfSolutionsFound", "1"),
            ("HighestDeletedEdgesCount", "0"),
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                bench.validate({**row, k: v}, PREFIX, [0, 1], 130)

    def test_corrupt_input_and_bad_csv(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            bench.check_inputs([WINNER, PREFIX], folder, prepare=True)
            (folder / WINNER.filename).write_bytes(bytes(12288 * 4))
            with self.assertRaises(ValueError):
                bench.check_inputs([WINNER], folder)
            path = folder / "PerfectHashTableCreate_test.csv"
            for data in ("a,a\n1,2\n", "a,b\n1\n", "a\n1\n2\n", "a\n"):
                path.write_text(data)
                with self.assertRaises(ValueError):
                    bench.read_row(folder)

    def test_preflight(self):
        with patch.dict(os.environ, clear=True):
            bench.check_environment()
            for flag in ("PH_DEBUG_CUDA_CHM02", "PH_VERIFY_CUDA_BATCH"):
                for value in ("", "0", "00", "1"):
                    with (
                        patch.dict(os.environ, {flag: value}),
                        self.assertRaisesRegex(ValueError, flag),
                    ):
                        bench.check_environment()
            for flag in (
                "PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK",
                "PH_FORCE_CUDA_HOST_WAVE_LOOP",
                "PH_FORCE_CUDA_TAIL_LAUNCH_PEEL",
                "CUDA_LAUNCH_BLOCKING",
                "LD_PRELOAD",
                "LD_AUDIT",
                "LD_DEBUG",
            ):
                with (
                    patch.dict(os.environ, {flag: "1"}),
                    self.assertRaisesRegex(ValueError, flag),
                ):
                    bench.check_environment()
                if flag.startswith("PH_"):
                    with patch.dict(os.environ, {flag: "00"}):
                        bench.check_environment()

    def test_csv_paths(self):
        paths = [Path(name) for name in ("keys", "output", "candidate", "baseline")]
        with self.assertRaisesRegex(ValueError, "keys,other"):
            bench.check_paths(Path("keys,other"), paths[1], paths[2:])
        for i in range(len(paths)):
            bad = paths.copy()
            bad[i] = Path('bad"path')
            with self.assertRaisesRegex(ValueError, "double quote"):
                bench.check_paths(bad[0], bad[1], bad[2:])

    def test_library_layouts(self):
        for directory, config in (
            ("lib", ""),
            ("lib64", ""),
            ("lib", "Release"),
            ("lib", "bad;path"),
            ("lib", "$ORIGIN"),
        ):
            with tempfile.TemporaryDirectory() as root:
                exe = Path(root) / "bin" / config / "PerfectHashCreate"
                lib = Path(root) / directory / config
                lib.mkdir(parents=True)
                paths = [lib / "libPerfectHash.so", lib / "libPerfectHashCuda.so"]
                for path in paths:
                    path.touch()
                if config in ("bad;path", "$ORIGIN"):
                    with self.assertRaisesRegex(ValueError, "LD_LIBRARY_PATH"):
                        bench.libraries(exe)
                else:
                    self.assertEqual(bench.libraries(exe), paths)

    def test_paired_processes(self):
        def simulate(args, *, cwd, env, **kwargs):
            lib = Path(args[0]).parent.parent / "lib"
            self.assertEqual(env["LD_LIBRARY_PATH"], str(lib))
            winner = "--AttemptsBeforeTableResize=2409991" in args
            row = result(WINNER if winner else PREFIX)
            separator = " " if lib.parent.name == "new" else ""
            row.update(
                MaximumConcurrency="1",
                KeysFullPath=args[1],
                CommandLineW=separator.join(args),
            )
            with (cwd / "PerfectHashTableCreate_test.csv").open(
                "w", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow(row)
            return CompletedProcess(args, 0 if winner else 130, b"", b"")

        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "paired"
            keys = Path(root) / "keys"
            prepare = ["bench", "--long-solve", "--prepare-only", "--output", str(keys)]
            with patch.object(sys, "argv", prepare):
                bench.main()
            argv = [
                "bench",
                "--long-solve",
                "--repeats",
                "2",
                "--output",
                str(out),
                "--keys-dir",
                str(keys),
            ]
            for flag, name in [("--exe", "new"), ("--baseline-exe", "old")]:
                sdk = Path(root) / name
                (sdk / "lib").mkdir(parents=True)
                (sdk / "bin").mkdir()
                for lib in ("libPerfectHash.so", "libPerfectHashCuda.so"):
                    (sdk / "lib" / lib).touch()
                exe = sdk / "bin" / "PerfectHashCreate"
                exe.touch(mode=0o700)
                argv.extend([flag, str(exe)])
            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, clear=True),
                patch.object(os, "access", return_value=True),
                patch.object(
                    bench, "generate", side_effect=AssertionError("staged input")
                ),
                patch.object(bench.subprocess, "run", side_effect=simulate),
                patch.object(bench, "libraries", wraps=bench.libraries) as libs,
            ):
                bench.main()
            self.assertEqual(libs.call_count, 2)
            rows = (out / "trials.jsonl").read_text().splitlines()
            self.assertEqual(
                [json.loads(line)["build"] for line in rows],
                ["candidate", "baseline"] * 2 + ["baseline", "candidate"] * 2,
            )
            self.assertEqual(len(json.loads((out / "summary.json").read_text())), 4)

    def test_failed_cell_prevents_summary(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            out = base / "results"
            exe = base / "PerfectHashCreate"
            exe.touch(mode=0o700)
            argv = ["bench", "--exe", str(exe), "--long-solve", "--output", str(out)]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, clear=True),
                patch.object(os, "access", return_value=True),
                patch.object(bench, "libraries", return_value=[exe]),
                patch.object(bench, "run_trial", side_effect=RuntimeError("failed")),
                self.assertRaisesRegex(RuntimeError, "failed"),
            ):
                bench.main()
            self.assertEqual(json.loads((out / "plan.json").read_text())["planned"], 2)
            self.assertTrue((out / "failure.json").exists())
            self.assertFalse((out / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()

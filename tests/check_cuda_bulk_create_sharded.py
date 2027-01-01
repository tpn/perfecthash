# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise two real BulkCreate ranks on a single CUDA device."""

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bulk_create_sharded as bulk
from check_cuda_device_selection import visible_devices


def check_cancellation(exe, lib, early):
    # Let rank 0 publish attempt 3 before rank 1 starts. Rank 1 must still
    # check position 2, then stop before position 4 even on a fast device.
    keys = early.parent.parent / "ordered"
    keys.mkdir()
    (keys / early.name).write_bytes(early.read_bytes())
    # A winner at position 1 must allow a peer to stop with zero attempts.
    (keys / "First.keys").write_bytes(early.read_bytes()[: 1040 * 4])
    args = SimpleNamespace(
        exe=exe, keys=keys, gpus=bulk.devices("0,0"), seed=12345, cancel=True
    )
    files = bulk.inputs(keys)
    env = bulk.chm02.environment(str(lib))
    env["CUDA_VISIBLE_DEVICES"] = args.gpus[0]

    def ordered(order):
        results = [None, None]
        with bulk.shared_bounds(files, 2, True) as fd:
            env[bulk.BOUND_FD] = str(fd)
            for rank in order:
                folder = keys.parent / f"start{order[0]}-rank{rank}"
                folder.mkdir()
                cmd = bulk.command(args, rank, folder, 2)
                with (folder / "stderr.log").open("wb") as stderr:
                    proc = subprocess.run(
                        cmd,
                        cwd=folder,
                        env=env,
                        pass_fds=(fd,),
                        stderr=stderr,
                        timeout=60,
                    )
                results[rank] = bulk.check_rank(
                    args, files, rank, 2, cmd, proc.returncode
                )
            return bulk.combine(files, results, fd)

    # Rank 1 finds position 4. Rank 0 must subsequently lower the shared
    # minimum to 1, even though rank 1 has already finished the input.
    race = ordered([1, 0])["First.keys"]
    if race["shards"][1]["winner"] != 4 or race["winner"] != 1:
        raise AssertionError(f"Missing improvement of the bound: {race}")

    tables = ordered([0, 1])
    # Each remark appears in its own field and in the command. Five
    # rows exceed the old 128 KiB mapping even with 64 KiB alignment.
    repeated = keys.parent / "repeated"
    repeated.mkdir()
    for index in range(5):
        (repeated / f"Win{index}.keys").write_bytes((keys / "First.keys").read_bytes())
    wide = keys.parent / "wide"
    wide.mkdir()
    remark = "x" * 16000
    env.pop(bulk.BOUND_FD)
    cmd = bulk.command(args, 0, wide, 2)
    cmd[1] = str(repeated)
    cmd.append(f"--Remark={remark}")
    subprocess.run(
        cmd,
        cwd=wide,
        env=env,
        timeout=60,
        check=True,
    )
    with (wide / "results.jsonl").open(encoding="utf-8") as stream:
        rows = list(bulk.chm02.read_results(stream, "bulk_create"))
    if len(rows) != 5 or any(
        row["remark"] != remark
        or row["table_create_result"] != "S_OK"
        or row["command_line"] not in ("".join(cmd), " ".join(cmd))
        for row in rows
    ):
        raise AssertionError("Missing or truncated BulkCreate remarks")

    # Direct BulkCreate must reject a descriptor without shrink/grow seals.
    invalid = keys.parent / "invalid"
    invalid.mkdir()
    with os.fdopen(bulk.create_memfd(), "w+b") as unsealed:
        unsealed.write(bulk.HEADER.pack(b"PHBOUND1", 2, len(files)))
        for name in files:
            unsealed.write(bulk.RECORD.pack(name.encode("ascii"), 0))
        unsealed.flush()
        fd = unsealed.fileno()
        env[bulk.BOUND_FD] = str(fd)
        proc = subprocess.run(
            bulk.command(args, 0, invalid, 2),
            cwd=invalid,
            env=env,
            pass_fds=(fd,),
            capture_output=True,
            timeout=60,
        )
        if not proc.returncode or b"PH_BULK_BOUND_FD: invalid" not in proc.stderr:
            raise AssertionError(f"Accepted an invalid descriptor: {proc}")
    for name, attempts, stop in (("First.keys", 0, 1), (early.name, 1, 3)):
        peer = tables[name]["shards"][1]
        if peer["attempts"] != attempts or peer["stop_bound"] != stop:
            raise AssertionError(f"Missing native cancellation: {tables[name]}")


def main():
    if "MIG-" in os.getenv("CUDA_VISIBLE_DEVICES", "").upper() or not visible_devices():
        print("No supported whole GPU visible")
        return 77

    exe, source, lib = (Path(p).resolve() for p in sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        keys = Path(tmp) / "keys"
        output = Path(tmp) / "output"
        keys.mkdir()
        # CheckAttemptShard's raw winning draw and two Hologram prefixes.
        # A serial peel found first hits at 3 and 2,409,991 respectively.
        spread = [
            1 + 4 * i + ((((i ^ (i >> 7)) * 0x9E3779B9) & 0xFFFFFFFF) >> 30)
            for i in range(3008)
        ]
        (keys / "Spread.keys").write_bytes(struct.pack("<3008I", *spread))
        data = source.read_bytes()
        (keys / "Early.keys").write_bytes(data[: 6752 * 4])
        (keys / "Long.keys").write_bytes(data[: 12288 * 4])

        # The launcher checks coverage and all rank JSONL files.
        # The number of peers still in flight at publication can vary.
        cmd = [
            sys.executable,
            "-B",
            bulk.__file__,
            "--exe",
            exe,
            "--lib-dir",
            lib,
            "--gpus",
            "0,0",
            "--seed",
            "12345",
            "--attempts",
            "1901",
            "--timeout",
            "60",
            keys,
            output,
        ]
        process = subprocess.run(cmd)
        if process.returncode:
            for log in output.glob("*/stderr.log"):
                print(log, log.read_text(errors="replace")[-2000:])
            process.check_returncode()
        tables = json.loads((output / "summary.json").read_text())["tables"]
        for name, winner, rank, seeds in (
            ("Early.keys", 3, 0, [3552926975, 2131928965, 487592192]),
            ("Spread.keys", 1900, 1, [1828714831, 3552235572, 153033472]),
            ("Long.keys", None, None, None),
        ):
            row = tables[name]
            if (row["winner"], row["rank"], row["seeds"]) != (winner, rank, seeds):
                raise AssertionError(f"Unexpected result for {name}: {row}")
        if [s["attempts"] for s in tables["Long.keys"]["shards"]] != [951, 950]:
            raise AssertionError("Both shards must exhaust their share of 1,901 draws")
        check_cancellation(exe, lib, keys / "Early.keys")

        # Group two directories and verify independent bounds for the same
        # basename, even if one input exhausts its entire prefix.
        other = keys.parent / "other"
        other.mkdir()
        (other / "Early.keys").write_bytes((keys / "Long.keys").read_bytes())
        grouped = keys.parent / "grouped"
        subprocess.run([*cmd[:-1], other, grouped], check=True)
        matched = json.loads((grouped / "summary.json").read_text())["tables"]
        if (
            matched["0/Early.keys"]["winner"] != 3
            or matched["1/Early.keys"]["winner"] is not None
            or len(matched) != 4
        ):
            raise AssertionError(f"Input directories shared a bound: {matched}")
        # The grouped directory occurs in keys_full_path and the command.
        # Together these rows exceed the former header-based mapping.
        many = keys.parent / "many"
        many.mkdir()
        for index in range(80):
            (many / f"Key{index}.keys").write_bytes(data[: 1040 * 4])
        deep = keys.parent.joinpath(*["x" * 190] * 10)
        out = deep / "results"
        subprocess.run([*cmd[:-2], many, other, out], check=True)
        summary = json.loads((out / "summary.json").read_text())
        expected = [f"0/{name}" for name in bulk.inputs(many)] + ["1/Early.keys"]
        if list(summary["tables"]) != expected:
            raise AssertionError("Missing or unordered rows with long paths")
    return 0


if __name__ == "__main__":
    sys.exit(main())

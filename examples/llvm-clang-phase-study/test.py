# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

"""Count every event independently of the profiler and of the replay."""

import csv
import json
import os
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from analyze_llvm_phases import overlaps, read_epochs
from extract import digest, extract


def drivers():
    # Give ./clang++ and clang++ distinct targets. Both must see their
    # original driver names and emit the same object for the comparison.
    with tempfile.TemporaryDirectory() as name:
        base = Path(name).resolve()
        (base / "bin").mkdir()
        for folder in (base, base / "bin"):
            program = folder / "compiler"
            program.write_text(
                "#!/bin/sh\n"
                "for last do :; done\n"
                'printf "%s" "$0" > "$last.driver"\n'
                'printf object > "$last"\n'
            )
            program.chmod(0o755)
            (folder / "clang++").symlink_to("compiler")
        (base / "image.sha256").write_text(digest(base / "clang++"))
        subprocess.run(
            [
                sys.executable,
                "-B",
                Path(__file__).with_name("measure.py"),
                "--compiler",
                "./clang++",
                "--native",
                "clang++",
                "--source",
                "src",
                "--library",
                "unused",
                "--domain",
                ".",
                "--out",
                "runs",
                "--modes",
                "instrumented",
                "native",
            ],
            cwd=base,
            env=dict(os.environ, PATH=str(base / "bin")),
            check=True,
        )
        for mode, folder in (("instrumented", base), ("native", base / "bin")):
            path = base / f"runs/1-{mode}/unit.o.driver"
            assert path.read_text() == str(folder / "clang++")


def check_routes(source, keys, rows, log):
    subsets = [
        {key for (key,) in struct.iter_unpack("<I", path.read_bytes())}
        for path in sorted((source / "plan").glob("phase-*.keys"))
    ]
    expected = [0, 0]
    for row in rows:
        scores = [
            sum(count for i, count in row.items() if keys[i] in hot) for hot in subsets
        ]
        expected.append(scores.index(max(scores)) if any(scores) else expected[-1])
    assert [int(line["phase"]) for line in log] == expected[: len(rows)]


def record(program, source, out, mode, banks, method="ph-first", sequence=False):
    prefix = 8201 if sequence else 37
    env = dict(
        os.environ,
        PH_DIR=str(source),
        PH_PLAN=str(source / "plan"),
        PH_OUT=str(out),
        PH_PROFILER_MODE=mode,
        PH_METHOD=method,
        PH_ATTEMPTS="12",
        PH_MS="2",
        PH_PREFIX=str(prefix),
        PH_BANKS=str(banks),
    )
    command = [program, source / "image.keys"]
    if sequence:
        command.append("sequence")
    subprocess.run(command, env=env, check=True, timeout=15)
    domain = (source / "image.keys").stat().st_size // 4
    keys = struct.unpack(f"<{domain}I", (source / "image.keys").read_bytes())
    rows, ends, period = read_epochs(out / "epochs.bin", domain)
    with (out / "live.csv").open() as stream:
        log = list(csv.DictReader(stream))
    assert len(rows) == len(log) and period == 2
    if method == "ph-phase-switched":
        check_routes(source, keys, rows, log)
    result = Counter()
    ordered = []
    with (out / "events.bin").open("rb") as stream:
        for i, row in enumerate(rows):
            end, line = ends[i], log[i]
            assert int(line["end_ns"]) == end
            assert int(line["calls"]) == sum(row.values())
            (size,) = struct.unpack("<I", stream.read(4))
            assert size == min(prefix, sum(row.values()))
            events = struct.unpack(f"<{size}I", stream.read(4 * size))
            assert not Counter(events) - Counter({keys[j]: n for j, n in row.items()})
            if sequence:
                ordered.extend(events)
            result.update(row)
        assert not stream.read(1)
    if sequence:
        assert ordered == [keys[(i * 17) % len(keys)] for i in range(8201)]
    return result, log


def hook(data, probe, mode):
    target = data / mode
    extract(probe, target, mode)
    counts, _ = record(probe, target, target, "bsearch-inline", 2)
    symbols = json.loads((target / "symbols.json").read_text(encoding="utf-8"))
    names = [symbols[str(k)] for k in sorted(map(int, symbols))]
    assert sum(n for i, n in counts.items() if "combine" in names[i]) == 1001
    assert sum(n for i, n in counts.items() if names[i] in ("main", "_main")) == 1


def copy_stress_keys(data):
    tmp_root = os.path.realpath(data)
    target = os.path.realpath(data / "stress/image.keys")
    if os.path.commonpath([tmp_root, target]) != tmp_root:
        raise ValueError("Stress fixture outside test directory")
    Path(target).write_bytes((data / "image.keys").read_bytes())


def rotations(data, producers, bench):
    if sys.platform == "linux":
        drivers()
    summary = json.loads((data / "plan/summary.json").read_text())
    assert summary["keys"] == 65536 and summary["calls"] == 98304
    assert len(summary["cluster_epochs"]) == 5
    assert sum(summary["group_calls"].values()) == summary["calls"]
    assert summary["subset_size"] == 656
    routes = struct.unpack("<25I", (data / "plan/routes.bin").read_bytes())
    assert routes[12] == routes[11] and set(routes) == set(range(5))
    rows, _, _ = read_epochs(data / "epochs.bin", 65536)
    actual = Counter()
    for row in rows:
        actual.update(row)
    keys = struct.unpack("<65536I", (data / "image.keys").read_bytes())
    order = sorted(range(65536), key=lambda i: (-actual[i], i))
    hot = sorted(keys[j] for j in order[:656])
    assert (data / "plan/whole.keys").read_bytes() == struct.pack("<656I", *hot)
    (pair,) = overlaps({0: {0: 3, 1: 4}, 1: {0: 2}}, 2)
    assert pair["jaccard_pct"] == 50 and abs(pair["cosine"] - 0.6) < 1e-9
    for mode in ("inline-atomic-nbuf", "ring-batch-nbuf"):
        record(producers, data, data / "stress", mode, 2, sequence=True)
    expected = Counter()
    for p in range(6):
        for worker in range(3):
            for i in range(32771):
                expected[128 + p * 2048 + (i + worker) % 128] += 1
    for mode, banks, method in (
        ("bsearch-inline", 2, "ph-first"),
        ("ring-batch-nbuf", 4, "ph-first"),
        ("inline-atomic-nbuf", 2, "ph-preserve-order"),
        ("inline-atomic-nbuf", 2, "ph-phase-switched"),
        ("inline-atomic-nbuf", 4, "ph-phase-switched"),
    ):
        result, log = record(producers, data, data / "stress", mode, banks, method)
        assert result == expected and len(log) > banks
        assert log[-1]["threads"] == "3"
        if mode == "ring-batch-nbuf":
            assert int(log[-1]["width"]) >= 4
            copy_stress_keys(data)
            subprocess.run(
                [bench, data / "stress", "--method", "ph-ring-batch", "--events"],
                check=True,
                timeout=15,
            )

    # A mismatched domain can return a slot in the rounded-up CHM range
    # above the end of the counters. Reject it before the scatter.
    wrong = data / "wrong"
    wrong.mkdir(exist_ok=True)
    (wrong / "image.keys").write_bytes(struct.pack("<32769I", *keys[::2], keys[-1]))
    for mode, domain, message in (
        ("ring-batch-nbuf", wrong, b"batch index outside"),
        ("inline-atomic-nbuf", data, b"PH_METHOD must select"),
    ):
        result = subprocess.run(
            [producers, data / "image.keys"],
            env=dict(
                os.environ,
                PH_DIR=str(domain),
                PH_OUT=str(wrong),
                PH_PROFILER_MODE=mode,
                PH_METHOD="ph-ring-batch-x16",
            ),
            capture_output=True,
            timeout=15,
        )
        assert result.returncode == 2 and message in result.stderr

    (wrong / "whole.keys").write_bytes(struct.pack("<2I", keys[1], keys[0]))
    for args, message in (
        (["--method", "ph-whole-subset", "--plan", wrong], b"sorted, nonempty subset"),
        (["--events", "--samples", "0"], b"either --events or --samples"),
        (["--samples", "512", "--events"], b"either --events or --samples"),
    ):
        result = subprocess.run([bench, data, *args], capture_output=True)
        assert result.returncode == 1 and message in result.stderr

    # Reject a damaged final record even when all preceding epochs are valid.
    bad = data / "stress"
    copy_stress_keys(data)
    hist = bad / "epochs.bin"
    hist.write_bytes(hist.read_bytes()[:-1])
    result = subprocess.run(
        [bench, bad, "--method", "hash-open-addr"], capture_output=True
    )
    assert result.returncode == 1 and b"Truncated" in result.stderr


if __name__ == "__main__":
    for name in list(os.environ):
        if name.startswith("PH_"):
            del os.environ[name]
    directory, target, arg = sys.argv[1:]
    if arg in {"functions", "fentry"}:
        hook(Path(directory), Path(target), arg)
    else:
        rotations(Path(directory), Path(target), arg)

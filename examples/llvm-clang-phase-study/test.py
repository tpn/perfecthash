# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

"""Count every event independently of the profiler and of the replay."""

import csv
import json
import os
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

from analyze_llvm_phases import overlaps, read_epochs
from extract import extract


def record(program, source, out, mode, banks, method="ph-first"):
    env = dict(
        os.environ,
        PH_DIR=str(source),
        PH_PLAN=str(source / "plan"),
        PH_OUT=str(out),
        PH_PROFILER_MODE=mode,
        PH_METHOD=method,
        PH_ATTEMPTS="12",
        PH_MS="2",
        PH_BANKS=str(banks),
    )
    subprocess.run([program, source / "image.keys"], env=env, check=True, timeout=15)
    domain = (source / "image.keys").stat().st_size // 4
    rows, ends, period = read_epochs(out / "epochs.bin", domain)
    with (out / "live.csv").open() as stream:
        log = list(csv.DictReader(stream))
    assert len(rows) == len(log) and period == 2
    result = Counter()
    for i, row in enumerate(rows):
        end, line = ends[i], log[i]
        assert int(line["end_ns"]) == end
        assert int(line["calls"]) == sum(row.values())
        result.update(row)
    return result, log


def hook(data, probe, mode):
    target = data / mode
    extract(probe, target, mode)
    counts, _ = record(probe, target, target, "bsearch-inline", 2)
    symbols = json.loads((target / "symbols.json").read_text(encoding="utf-8"))
    names = [symbols[str(k)] for k in sorted(map(int, symbols))]
    assert sum(n for i, n in counts.items() if "combine" in names[i]) == 1001
    assert sum(n for i, n in counts.items() if names[i] in ("main", "_main")) == 1


def rotations(data, producers, bench):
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
    expected = Counter()
    for p in range(6):
        for worker in range(3):
            for i in range(32771):
                expected[128 + p * 2048 + (i + worker) % 128] += 1
    for mode, banks, method in (
        ("bsearch-inline", 2, "ph-first"),
        ("ring-batch-nbuf", 4, "ph-first"),
        ("inline-atomic-nbuf", 2, "ph-preserve-order"),
        ("inline-atomic-nbuf", 4, "ph-phase-switched"),
    ):
        result, log = record(producers, data, data / "stress", mode, banks, method)
        assert result == expected and len(log) > banks
        assert log[-1]["threads"] == "3"
        if mode == "ring-batch-nbuf":
            assert int(log[-1]["width"]) >= 4

    # Reject a damaged final record even when all preceding epochs are valid.
    bad = data / "stress"
    (bad / "image.keys").write_bytes((data / "image.keys").read_bytes())
    hist = bad / "epochs.bin"
    hist.write_bytes(hist.read_bytes()[:-1])
    result = subprocess.run(
        [bench, bad, "--method", "hash-open-addr"], capture_output=True
    )
    assert result.returncode == 1 and b"Truncated" in result.stderr


if __name__ == "__main__":
    directory, target, arg = sys.argv[1:]
    if arg in {"functions", "fentry"}:
        hook(Path(directory), Path(target), arg)
    else:
        rotations(Path(directory), Path(target), arg)

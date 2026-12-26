# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check the two smoke reports without imposing any latency targets."""

import csv
import io
import itertools
import os
import subprocess
import sys


def check(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def batch(rows):
    for row in rows:
        if row["status"] == "N/A":
            check(row["repeats"] == "0" and row["ns_launch"] == "N/A", row)
        else:
            check(row["status"] == "ok" and row["repeats"] == "1", row)
            if float(row["ns_launch"]) == 0:
                check(row["mprobes_s"] == "N/A", row)
            else:
                check(float(row["mprobes_s"]) > 0, row)
    methods = {row["method"] for row in rows}
    pilots = {"pilot-packed16", "pilot-split12", "pilot-tag8", "pilot-tag16"}
    check(
        pilots | {"chm01-proj23", "direct23", "cpu-inline-packed"} <= methods, methods
    )
    for method in methods:
        selected = [row for row in rows if row["method"] == method]
        if method == "cpu-inline-packed":
            check(len(selected) == 1 and selected[0]["status"] == "ok", selected)
            continue
        normal = [row for row in selected if row["stage"] == "global"]
        check(len(normal) == 2 and all(r["status"] == "ok" for r in normal), normal)
        if method not in pilots:
            shared = [r for r in selected if r["stage"] in ("pilots", "shared")]
            check(
                len(shared) == 2 and all(r["status"] == "N/A" for r in shared), shared
            )


def packets(rows):
    count = int(sys.argv[sys.argv.index("--packet-count") + 1])
    cut = count // 8 * 4 + 2
    window = 2 * min(cut, count - cut, 1024)
    ring = "pilot-packed16-ring"
    methods = ["cpu-inline-packed", "pilot-packed16-launch", ring]
    expected = set(itertools.product(methods, ["open", "closed"], ["8", "30"]))
    modes = ["reload-open", "reload-window", "reload-cutover"]
    expected.update(itertools.product([ring], modes, ["8", "30"]))
    actual = {(r["method"], r["mode"], r["width"]) for r in rows}
    check(actual == expected and len(rows) == len(expected), actual ^ expected)
    for row in rows:
        samples = {"reload-window": window, "reload-cutover": 1}.get(row["mode"], count)
        check(int(row["packets"]) == samples, row)
        times = [int(row[k + "_ns"]) for k in ("min", "p50", "p99", "p999", "max")]
        check(times == sorted(times), row)


command = sys.argv[1:]
result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
if result.returncode:
    sys.exit(result.returncode)
report = list(csv.DictReader(io.StringIO(result.stdout)))
for directory, dist in itertools.product(["equity", "options"], ["uniform", "zipf"]):
    group = [
        r for r in report if r["directory"] == directory and r["distribution"] == dist
    ]
    (batch if "--batch" in command else packets)(group)

if "--packets" in command:
    result = subprocess.run(
        command, env=dict(os.environ, CUDA_LAUNCH_BLOCKING="1"), capture_output=True
    )
    check(
        result.returncode == 1 and b"unset CUDA_LAUNCH_BLOCKING" in result.stderr,
        result,
    )

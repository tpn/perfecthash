# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import itertools
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from compare import wins

for a, p, b, q in itertools.product(range(9), repeat=4):
    interval = wins(a, p, b, q)
    for k in range(1, 18):
        predicted = bool(interval and interval[0] <= k and
                         (interval[1] is None or k <= interval[1]))
        if predicted != (a + k*p < b + k*q):
            raise RuntimeError((a, p, b, q, k, interval))

header = ("method,mode,keys,probes,misses,threads,index_bytes,verification_bytes,"
          "payload_bytes,setup_ns,pass_ns,build_ns,fingerprint\n")
base = "base,checked,1024,50,25,2,100,0,0,1,10,1,42\n"
for tail, message in [("5,1,43", "mismatched workload"),
                      ("0,1,42", "invalid count or duration")]:
    result = subprocess.run(
        [
            sys.executable,
            str(pathlib.Path(__file__).resolve().parents[1] / "compare.py"),
            "base",
            "checked",
        ],
        input=header + base + "test,checked,1024,50,25,2,100,0,0,1," + tail + "\n",
        text=True,
        capture_output=True,
    )
    if result.returncode != 2 or result.stdout or message not in result.stderr:
        raise RuntimeError(result)


def matched(rows, producer, message=None):
    result = subprocess.run(
        [
            sys.executable,
            str(pathlib.Path(__file__).resolve().parents[1] / "compare.py"),
            producer,
            "checked",
            "--matched",
        ],
        input=header + "".join(rows),
        text=True,
        capture_output=True,
    )
    if message:
        if result.returncode != 2 or result.stdout or message not in result.stderr:
            raise RuntimeError(result)
        return
    result.check_returncode()
    rows = [line.split(",") for line in result.stdout.splitlines()[1:]]
    if len(rows) != 4:
        raise RuntimeError(result)
    for i, row in enumerate(rows):
        layout = "packed" if i >= 2 else "split"
        suffix = f"-{layout}-{1 + i % 2}"
        if (row[0] != "pilot" + suffix or row[6] != producer + suffix
                or float(row[3]) != 5 or float(row[8]) != 2.5
                or row[4:6] != ["1", "unbounded"]):
            raise RuntimeError(row)


for name in ("ptrhash", "ptrhash-prfm"):
    rows = []
    for method, slots, cost in (("pilot", 1024, 10), (name, 1040, 20)):
        for layout in ("split", "packed"):
            size = 100 + (4 * slots if layout == "packed" else 0)
            for stage in (1, 2):
                rows.append(f"{method}-{layout}-{stage},checked,1024,50,25,2,"
                            f"{size},{8*slots},{4*slots},1,{cost},1,42\n")
    matched(rows[::-1], name)
    matched(rows[:-1], name, "missing matched method")
    matched(rows + rows[:1], name, "duplicate method")
    matched([*rows[:-1], rows[-1].replace(",4260,", ",100,")], name,
            "inconsistent layout bytes")
    matched(rows, "ptrhash-stock", "--matched requires")
    matched([row.replace(",25,2,", ",25,0,") for row in rows],
            name, "require CPU workers")
    for timing in (",2,20,1,42", ",1,20,0,42"):
        matched([*rows[:-1], rows[-1].replace(",1,20,1,42", timing)], name,
                "inconsistent setup or build times")


# A bare name still identifies the old checked tier and the Arm index.
for mode in ("checked", "index"):
    suffix = "-split-1" if mode == "checked" else ""
    baseline = base.replace("checked", mode)
    for producer in ("ptrhash", "ptrhash-stock", "ptrhash-prfm", "ptrhash-nohint"):
        control = baseline.replace("base", producer + suffix)
        other = baseline.replace("base", producer + "-packed-2") if suffix else ""
        other = other.replace(",10,1,42", ",20,1,42")
        result = subprocess.run(
            [
                sys.executable,
                str(pathlib.Path(__file__).resolve().parents[1] / "compare.py"),
                "ptrhash",
                mode,
            ],
            input=header + baseline + control + other,
            text=True,
            capture_output=True,
        )
        result.check_returncode()
        if not result.stdout.splitlines()[1].endswith(",never,"):
            raise RuntimeError(result)

    controls = [baseline.replace("base", name + suffix)
                for name in ("ptrhash-stock", "ptrhash-prfm")]
    result = subprocess.run(
        [
            sys.executable,
            str(pathlib.Path(__file__).resolve().parents[1] / "compare.py"),
            "ptrhash",
            mode,
        ],
        input=header + "".join(controls),
        text=True,
        capture_output=True,
    )
    if (
        result.returncode != 2
        or result.stdout
        or "expected one baseline" not in result.stderr
    ):
        raise RuntimeError(result)

# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Check workload and backend coverage in addition to the C++ ordinal oracle."""

import os
import subprocess
import sys


def check(binary, *args):
    result = subprocess.run(
        [binary, "--unwind-bench", *args], text=True, capture_output=True
    )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    rows = [
        dict(field.split("=", 1) for field in line.split())
        for line in result.stdout.splitlines()
        if line.startswith("workload=")
    ]
    if not rows:
        raise RuntimeError(result.stdout)
    return rows


def require(rows, workload, method, threads=1, batch=False):
    for row in rows:
        if (
            row["workload"] == workload
            and row.get("method") == method
            and int(row["threads"]) == threads
            and "scalar_ns" in row
            and ("batch_ns" in row) == batch
        ):
            return
    raise RuntimeError(f"missing {workload} {method} {threads}T")


if __name__ == "__main__":
    program, mode = sys.argv[1:]
    slabs = mode == "slabs"
    args = ["--slabs", "166", "--threads", "8"] if slabs else ["--modules", "5"]
    rows = check(program, *args, "--repeat", "1", "--events", "8193")
    methods = ["pdata-range-two-level-bsearch", "flat-range-va64-bsearch"]
    if sys.platform == "win32":
        methods += ["ntdll-rtl-lookup-null", "ntdll-rtl-lookup-history"]
    for name in methods:
        require(rows, "hotpatch", name)
    require(rows, "hotpatch", "ph-hotpatch-boundary")
    if slabs:
        for count in (1, 8):
            for name in methods:
                require(rows, "interior", name, count)
            require(rows, "interior", "ph-jitslab-64k", count, batch=True)
    else:
        rejected = subprocess.run(
            [program, "--unwind-bench", "--verify"],
            env=dict(os.environ, PERFECT_HASH_PILOT_CUDA="1"),
            capture_output=True,
        )
        if (
            rejected.returncode != 1
            or b"PERFECT_HASH_PILOT_CUDA=0" not in rejected.stderr
        ):
            raise RuntimeError("CPU study must reject CUDA construction")
        workloads = ["return-shuffle", "return-zipf", "interior"]
        # The loaded DLL's linker controls the available gaps on Windows.
        if sys.platform != "win32" or any(
            r["workload"] == "pad16-and-hit" for r in rows
        ):
            workloads.append("pad16-and-hit")
        for workload in workloads:
            for name in methods:
                require(rows, workload, name)
            require(rows, workload, "ph-block256-simd", batch=True)
            require(rows, workload, "ph-callsite-ret-pilot", batch=True)
            tags = next(
                r for r in rows if r["workload"] == workload and "callsite_hits" in r
            )
            if workload.startswith("return-") and tags["block_fallbacks"] != "0":
                raise RuntimeError("known return missed")
            if workload == "interior" and int(tags["block_fallbacks"]) == 0:
                raise RuntimeError("no fallback exercised")

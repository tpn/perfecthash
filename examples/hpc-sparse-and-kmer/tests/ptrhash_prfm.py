# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Exercise the optional staged PtrHash pilot hint with a native SDK build."""

import csv
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: ptrhash_prfm.py path-to-sparse-bench")
example = Path(__file__).resolve().parents[1]
bench = str(Path(sys.argv[1]).resolve())
producer = ("ptrhash-prfm" if platform.machine().lower() in ("aarch64", "arm64")
            else "ptrhash")
with tempfile.TemporaryDirectory() as directory:
    stage = Path(directory).resolve() / "staged"
    subprocess.run([sys.executable, example / "ptrhash/stage_prfm.py", stage],
                   check=True)
    # The Arm code is conditionally compiled out on x86.
    if "prfm pldl1keep" not in (stage / "ptr_hash/src/util.rs").read_text(
        encoding="utf-8"
    ):
        raise RuntimeError("missing staged pilot prefetch")
    target = stage / "target"
    subprocess.run(["cargo", "build", "--release", "--locked", "--target-dir", target,
                    "--manifest-path", stage / "Cargo.toml"], check=True)
    consumer = (
        target / "release" / ("ptr-baseline.exe" if os.name == "nt" else "ptr-baseline")
    )
    env = dict(os.environ, OMP_NUM_THREADS="1", PERFECT_HASH_PILOT_CUDA="0")
    args = ["65536", "8193", "50"]
    # Keep the narrow C++ argv and Rust file prefix identical on Windows.
    subprocess.run(
        [bench, "export", *args, "input"], cwd=directory, env=env, check=True
    )
    pilot = subprocess.check_output([bench, "pipeline", *args], env=env, text=True)
    ptr = subprocess.check_output(
        [consumer, "input", "1", "7"], cwd=directory, text=True
    )
    output = subprocess.check_output(
        [sys.executable, example / "compare.py", producer, "checked", "--matched"],
        input=pilot + ptr, text=True)
    pairs = [(r["method"], r["baseline"]) for r in csv.DictReader(output.splitlines())]
    expected = [(f"pilot-{suffix}", f"{producer}-{suffix}")
                for suffix in ("split-1", "split-2", "packed-1", "packed-2")]
    if sorted(pairs) != sorted(expected):
        raise RuntimeError(f"unexpected matched methods: {pairs}")
    print(f"Verified four matched pairs with {producer}")

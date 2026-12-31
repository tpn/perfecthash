# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Run a client whose PerfectHashLLVM plugin lacks required entry points.

The loader must refuse the plugin, say why once however many compiles follow,
and report every LLVM compile as a missing backend.
"""
import os
import subprocess
import sys
from pathlib import Path

PH_E_LLVM_BACKEND_NOT_FOUND = "0xe004041c"
variant = sys.argv[2] if len(sys.argv) > 2 else "unversioned"
if variant == "stale":
    missing = [
        "PerfectHashTableCompileHashJitV2",
        "PerfectHashTableHashJitRundownV2",
    ]
else:
    missing = [
        "PerfectHashTableCompileJitV2",
        "PerfectHashTableJitRundownV2",
        "PerfectHashTableCompileHashJitV2",
        "PerfectHashTableHashJitRundownV2",
    ]
report = ("LLVM JIT support is unavailable: the PerfectHashLLVM library lacks "
          f"these entry points: {', '.join(missing)}. "
          "It was built from a different PerfectHash version.")

env = os.environ.copy()
if os.name != "nt":
    variable = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    directory = str(Path(sys.argv[1]).resolve().parent)
    env[variable] = os.pathsep.join(filter(None, [directory, env.get(variable)]))
result = subprocess.run(
    [sys.argv[1]], capture_output=True, text=True, env=env, timeout=60
)
if result.returncode:
    raise AssertionError(
        f"{sys.argv[1]} returned {result.returncode}: {result.stdout}{result.stderr}"
    )
if result.stdout.split() != [PH_E_LLVM_BACKEND_NOT_FOUND] * 2:
    raise AssertionError(f"LLVM compiles returned {result.stdout!r}")
if result.stderr.splitlines() != [report]:
    raise AssertionError(f"Expected only {report!r} on stderr, got {result.stderr!r}")

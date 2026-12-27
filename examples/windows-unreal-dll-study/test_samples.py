# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise interior PCs, missing ranges, idle frames and malformed input."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(binary, workspace, text, expected=0, extra=()):
    result = subprocess.run(
        [binary, "--workspace", workspace, "--only", "ph-two-level-rva32",
         "--samples", "-", "--threads", "3", "--repeat", "1", *extra],
        input=text, text=True, capture_output=True, timeout=60,
    )
    if result.returncode != expected:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


if __name__ == "__main__":
    program, path = sys.argv[1:]
    keys = (Path(path) / "process-64.keys").read_bytes()
    first = struct.unpack_from("<Q", keys)[0]
    last = struct.unpack_from("<Q", keys, len(keys) - 8)[0]
    rows = [(0, 1, first + 11), (0, 2, first), (1, 2, first + 12),
            (1, 1, first - 1), (3, 1, last + 4), (3, 1, last + 12),
            (4, 3, last), (5, 4, first)]
    result = run(program, path, "".join(f"{f} {t} {pc}\n" for f, t, pc in rows))
    for field in ("frames=6 events=5 misses=3", "frame=4 cosine=1 ",
                  "top=0/2\n", "top=131071/1\n"):
        if field not in result:
            raise RuntimeError(result)
    with tempfile.TemporaryDirectory() as folder:
        training = Path(folder) / "sites.txt"
        training.write_text(f"0 1 {first}\n0 1 {first + 1}\n0 1 {last}\n")
        result = run(program, path, f"0 1 {last}\n1 1 {first}\n",
                     extra=("--subset", "3", "--train", training))
        if "subset=2 " not in result or "cosine=0 change=1 " not in result:
            raise RuntimeError(result)
    for bad in ("", "0 1 0\n", "malformed\n", f"2 1 {last}\n1 1 {first}\n"):
        run(program, path, bad, 1)

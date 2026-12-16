# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Compare CPU and CUDA lookups on full-width keys and partial blocks."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def test(cpu, gpu, method):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        keys = [0, 2**64 - 1, 42, 2**32, 2**63]
        probes = (keys + [2**32 + 42, 2**63 - 1, 7]) * 37 + [0]
        index = root / "test.ph"
        (root / "keys").write_bytes(struct.pack(f"<{len(keys)}Q", *keys))
        (root / "probes").write_bytes(struct.pack(f"<{len(probes)}Q", *probes))
        subprocess.run([cpu, "build", root / "keys", index], check=True)
        expected = [keys.index(k) if k in keys else 0xffffffff for k in probes]
        for tool, mode in [(cpu, "probe"), (gpu, method)]:
            out = root / Path(tool).name
            subprocess.run([tool, mode, index, root / "probes", out], check=True)
            if out.read_bytes() != struct.pack(f"<{len(probes)}I", *expected):
                raise RuntimeError(f"{mode} returned incorrect row IDs")


if __name__ == "__main__":
    test(*sys.argv[1:])

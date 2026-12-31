# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Compare CPU and CUDA lookups on full-width keys and partial blocks."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def test(cpu, gpu, method, scratch=None):
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        root = Path(temp)
        keys = [0, 2**64 - 1, 42, 2**32, 2**63]
        probes = [*keys, 2**32 + 42, 2**63 - 1, 7] * 37
        probes.append(0)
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

        # Probe every ordinal of a dictionary that spans multiple parts.
        count = 300276
        large = root / "multi.ph"
        source = root / "multi-keys"
        source.write_bytes(b"".join(struct.pack("<Q", i << 32)
                                    for i in range(count)))
        subprocess.run([cpu, "build", source, large], check=True)
        with large.open("rb") as stream:
            parts, = struct.unpack_from("<I", stream.read(64), 24)
        if parts < 2:
            raise RuntimeError("Expected a multi-partition fixture")
        result = root / "multi-rows"
        subprocess.run([gpu, method, large, source, result], check=True)
        if result.read_bytes() != struct.pack(f"<{count}I", *range(count)):
            raise RuntimeError(f"{method} lost multi-partition row IDs")

        # Damage only one row. A device lookup must reject count as an ID.
        data = bytearray(index.read_bytes())
        n, parts, buckets, _, remaps = struct.unpack_from("<5I", data, 20)
        start = (64 + parts * buckets + 4 * remaps + 63) & ~63
        rows = (start + 8 * n + 63) & ~63
        original, = struct.unpack_from("<I", data, rows)
        struct.pack_into("<I", data, rows, n)
        index.write_bytes(data)
        expected = [0xffffffff if v == original else v for v in expected]
        out = root / "damaged"
        subprocess.run([gpu, method, index, root / "probes", out], check=True)
        if out.read_bytes() != struct.pack(f"<{len(probes)}I", *expected):
            raise RuntimeError(f"{method} accepted an out-of-range row")


if __name__ == "__main__":
    test(*sys.argv[1:])

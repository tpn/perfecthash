# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the public CLI against real extracted keys and a live pass."""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from python.summarize import summarize


def main(exe, image, directory):
    directory = Path(directory)
    for name in ("image.keys", "symbols.json"):
        shutil.copyfile(Path(image) / name, directory / name)
    summary = summarize(directory)
    if sum(n > 0 for n in summary["histogram"].values()) != 4096:
        raise RuntimeError(
            "expected a distinct instrumented entry for every bank function"
        )
    if any(count < 16384 for count in summary["phase_events"].values()):
        raise RuntimeError("missing phase events")

    trace = (directory / "trace.bin").read_bytes()
    tmp_root = os.path.realpath(directory)
    for payload in (
        trace[:-1],
        b"\xff" * 4 + trace[4:],
        trace[:4] + b"\x01\x00" + trace[6:],
    ):
        target = os.path.realpath(directory / "bad.bin")
        if os.path.commonpath([tmp_root, target]) != tmp_root:
            raise ValueError("Trace fixture outside test directory")
        bad = Path(target)
        bad.write_bytes(payload)
        result = subprocess.run(
            [exe, "--trace=" + str(bad), "--keys=" + str(directory / "image.keys")],
            capture_output=True,
        )
        if result.returncode != 1:
            raise RuntimeError("expected graceful failure on malformed trace")
    (directory / "summary.json").write_text(json.dumps(summary))

    with tempfile.TemporaryDirectory() as tmp:
        graph = Path(tmp) / "graphs.txt"
        graph.write_text("saved graph")
        result = subprocess.run(
            [
                exe,
                "--live",
                "--keys=" + str(directory / "image.keys"),
                "--solves=" + tmp,
                "--capture=" + str(graph),
            ],
            capture_output=True,
        )
        if result.returncode != 1 or graph.read_text() != "saved graph":
            raise RuntimeError("capture can overwrite graph input")

        times = Path(tmp) / "windows.csv"
        times.write_text("previous run")
        folder = Path(tmp) / "directory"
        folder.mkdir()
        result = subprocess.run(
            [exe, "--self-test", "--capture=" + str(folder)],
            capture_output=True,
        )
        if result.returncode != 1 or times.read_text() != "previous run":
            raise RuntimeError("failed capture can overwrite previous timestamps")
        times.unlink()

        # A short synthetic phase must reach ranks beyond the 16-bit boundary.
        n = 131071
        keys = Path(tmp) / "large.keys"
        keys.write_bytes(struct.pack(f"<{n}I", *range(n)))
        sample = Path(tmp) / "large.bin"
        subprocess.run(
            [
                exe,
                "--keys=" + str(keys),
                "--zipf=1024",
                "--method=hash-open-addr",
                "--capture=" + str(sample),
            ],
            check=True,
        )
        records = struct.iter_unpack("<IH", sample.read_bytes())
        if not any(rva >= 65535 and window == 0 for rva, window in records):
            raise RuntimeError("synthetic rank is limited to 16 bits")


if __name__ == "__main__":
    main(*sys.argv[1:])

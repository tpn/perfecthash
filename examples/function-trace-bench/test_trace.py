# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the public CLI against real extracted keys and a live pass."""

import json
import shutil
import subprocess
import sys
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
    bad = directory / "bad.bin"
    for payload in (
        trace[:-1],
        b"\xff" * 4 + trace[4:],
        trace[:4] + b"\x01\x00" + trace[6:],
    ):
        bad.write_bytes(payload)
        result = subprocess.run(
            [exe, "--trace=" + str(bad), "--keys=" + str(directory / "image.keys")],
            capture_output=True,
        )
        if result.returncode != 1:
            raise RuntimeError("expected graceful failure on malformed trace")
    (directory / "summary.json").write_text(json.dumps(summary))


if __name__ == "__main__":
    main(*sys.argv[1:])

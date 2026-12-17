# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Add a read-only, non-allocated .ph.hash section to fresh benchmark copies."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns


def stage(tool, objcopy, root, files):
    root.mkdir(mode=0o700)
    for number, source in enumerate(files):
        raw = root / f"{number:03}.ph.hash"
        target = root / f"{number:03}.so"
        start = perf_counter_ns()
        subprocess.run([tool, "build", source, raw], check=True)
        built = perf_counter_ns()
        subprocess.run([objcopy, "--add-section", f".ph.hash={raw}",
                        "--set-section-flags", ".ph.hash=readonly",
                        source, target], check=True)
        end = perf_counter_ns()
        size = raw.stat().st_size
        raw.unlink()
        yield target, size, built - start, end - built


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objcopy", default="objcopy")
    parser.add_argument("tool", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("libraries", type=Path, nargs="+")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["file", "section_bytes", "build_process_ns", "objcopy_ns"])
    for row in stage(args.tool.resolve(), args.objcopy, args.directory.resolve(),
                     [f.resolve(strict=True) for f in args.libraries]):
        writer.writerow(row)
        sys.stdout.flush()

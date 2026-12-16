# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import csv
from pathlib import Path
import subprocess
import sys
import tempfile

# Keep the runner's working directory and pass a relative ASCII file name.
with tempfile.TemporaryDirectory(dir=".") as directory:
    path = Path(Path(directory).name) / "matrix.mtx"
    fingerprints = set()
    for size in (2, 5):
        path.write_text("%%MatrixMarket matrix coordinate pattern symmetric\n"
                        f"{size} {size} 2\n1 1\n2 1\n")
        output = subprocess.check_output(
            [*sys.argv[1:-1], str(Path(sys.argv[-1]).resolve()), "matrix", str(path)],
            text=True)
        rows = list(csv.DictReader(output.splitlines()))
        sample = {int(row["fingerprint"]) for row in rows}
        if len(sample) != 1 or sample & fingerprints:
            raise RuntimeError(f"incorrect matrix fingerprint: {output}")
        fingerprints.update(sample)

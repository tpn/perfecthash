# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check the effective graph without asking the CLI for a bipartite table."""

import csv
import io
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "one-hot.keys"
    # The 32 one-hot values leave no room for a nonzero guard bit.
    prefix = 0xffffffff00000000
    path.write_bytes(struct.pack("<33Q", prefix,
                                 *(prefix | (1 << i) for i in range(32))))
    result = subprocess.run(
        [sys.argv[1], "--keys-file", str(path), "--max-probe-keys", "1",
         "--hash", "multiplyshiftrx", "--analysis-only", "--csv",
         "--csv-header"], check=True, text=True, stdout=subprocess.PIPE)

row, = csv.DictReader(io.StringIO(result.stdout))
if row["table_variant"] != "chm01-bipartite-and":
    raise AssertionError(row["table_variant"])
for level in ("warp", "block"):
    if float(row[level + "_unique_requests_avg"]) != 2:
        raise AssertionError(row)

# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Require both the expected exit code and a matching result or diagnostic."""

import re
import subprocess
import sys

code, pattern, *command = sys.argv[1:]
result = subprocess.run(command, capture_output=True)
output = result.stderr if int(code) else result.stdout
text = output.decode("utf-8", errors="replace").replace("\r\n", "\n")
if result.returncode != int(code) or not re.search(pattern, text):
    sys.stderr.buffer.write(result.stdout + result.stderr)
    raise SystemExit(f"Exit {result.returncode}, expected {code} and /{pattern}/")

# Each aligned cuco slot has an 8-byte key, 4-byte row and 4-byte pad.
for index, keys in re.findall(r"cuco,assembly,\d+,\d+,0,0,(\d+),(\d+),", text):
    if index != keys:
        raise SystemExit("cuco routing and padding must match key bytes")

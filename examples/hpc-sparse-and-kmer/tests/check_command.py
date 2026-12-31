# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Require both the expected exit code and a matching result or diagnostic."""

import re
import subprocess
import sys

pipeline = sys.argv[1] == "--pipeline"
code, pattern, *command = sys.argv[2 if pipeline else 1:]
result = subprocess.run(command, capture_output=True)
if pipeline and result.returncode == 77 and b"D32 unavailable" in result.stderr:
    sys.stderr.buffer.write(result.stderr)
    raise SystemExit(77)
output = result.stderr if int(code) else result.stdout
text = output.decode("utf-8", errors="replace").replace("\r\n", "\n")
if result.returncode != int(code) or not re.search(pattern, text):
    sys.stderr.buffer.write(result.stdout + result.stderr)
    raise SystemExit(f"Exit {result.returncode}, expected {code} and /{pattern}/")

# Each aligned cuco slot has an 8-byte key, 4-byte row and 4-byte pad.
for index, keys in re.findall(r"cuco,assembly,\d+,\d+,0,0,(\d+),(\d+),", text):
    if index != keys:
        raise SystemExit("cuco routing and padding must match key bytes")

# Only a direct invocation (executable plus four arguments) promises
# unmixed CSV. Launchers can add arbitrary output to the child's stream.
# All runs check every ordinal inside the benchmark, including misses.
if pipeline and len(command) == 5 and not int(code):
    header = (
        "method,mode,keys,probes,misses,threads,index_bytes,"
        "verification_bytes,payload_bytes,setup_ns,pass_ns,build_ns,fingerprint"
    )
    lines = text.splitlines()
    if not lines or lines[0] != header:
        raise SystemExit("expected pipeline CSV header")
    methods = {f"pilot-{layout}-{stage}" for layout in ("split", "packed")
               for stage in (1, 2)}
    rows = []
    columns = header.split(",")
    for line in lines[1:]:
        fields = line.split(",")
        if len(fields) != len(columns):
            raise SystemExit(f"invalid pipeline column count: {line}")
        rows.append({name: fields[i] for i, name in enumerate(columns)})
    if sorted(row["method"] for row in rows) != sorted(methods):
        raise SystemExit("missing, duplicate or unexpected pipeline method")
    keys, probes, percent = map(int, command[-3:])
    for row in rows:
        if any(
            not re.fullmatch("[0-9]+", value or "") or int(value) >= 2**64
            for field, value in row.items()
            if field not in ("method", "mode")
        ):
            raise SystemExit(f"invalid pipeline CSV: {row}")
    # Short smoke tests can finish within one clock tick. compare.py
    # independently rejects zero durations when analyzing timing data.
    sdk = next(row for row in rows if row["method"] == "pilot-split-1")
    if not int(sdk["index_bytes"]):
        raise SystemExit("expected a nonempty CompactPilot index")
    if probes == 1 and int(sdk["threads"]) < 2:
        raise SystemExit("expected an empty worker slice")
    for row in rows:
        padding = 4 * keys if row["method"].startswith("pilot-packed-") else 0
        if (
            row["mode"] != "checked"
            or int(row["keys"]) != keys
            or int(row["probes"]) != probes
            or int(row["misses"]) != probes * percent // 100
            or row["fingerprint"] != sdk["fingerprint"]
            or row["threads"] != sdk["threads"]
            or int(row["threads"]) == 0
            or int(row["build_ns"]) > int(row["setup_ns"])
            or int(row["index_bytes"]) != int(sdk["index_bytes"]) + padding
            or int(row["verification_bytes"]) != 8 * keys
            or int(row["payload_bytes"]) != 4 * keys
        ):
            raise SystemExit(f"inconsistent pipeline result: {row}")

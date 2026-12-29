# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Check the embedded help printed by PerfectHashCreate without arguments."""

import re
import subprocess
import sys
from pathlib import Path

PH_E_CONTEXT_TABLE_CREATE_INVALID_NUM_ARGS = 0xE0040349

exe, embedded = sys.argv[1:]
result = subprocess.run([exe], capture_output=True, timeout=60)
expected = PH_E_CONTEXT_TABLE_CREATE_INVALID_NUM_ARGS
if sys.platform != "win32":
    expected &= 0xFF
if result.returncode != expected:
    raise AssertionError(f"Got {result.returncode:#x}, expected {expected:#x}")

# Windows always links the message resource. POSIX builds can omit it.
if sys.platform != "win32" and embedded == "0":
    sys.exit(0)

printed = (result.stdout + result.stderr).replace(b"\r\n", b"\n")
lines = printed.splitlines()
for heading in (
    b"PerfectHashBulkCreate.exe Usage:",
    b"PerfectHashCreate.exe Usage:",
    b"Table Compile Flags:",
    b"Mask Functions:",
):
    if heading not in lines:
        raise AssertionError(f"Missing usage heading: {heading!r}")

# POSIX builds embed a precompiled message table. Catch stale resources
# even when all four headings are still present.
catalog = Path(__file__).resolve().parents[1] / "src/PerfectHash/PerfectHashErrors.mc"
messages = dict(
    re.findall(
        r"^SymbolicName=PH_MSG_PERFECT_HASH_(\w+)\nLanguage=English\n(.*?)^\.$",
        catalog.read_text(encoding="utf-8"),
        re.MULTILINE | re.DOTALL,
    )
)
sections = ("USAGE", "USAGE_CONTINUED_1", "ALGO_HASH_MASK_NAMES")
help_text = "".join(messages[name] for name in sections).replace("%%", "%")
if printed != help_text.encode("utf-8"):
    raise AssertionError("Embedded help differs from PerfectHashErrors.mc")

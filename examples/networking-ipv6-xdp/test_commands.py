# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Build Python subprocess commands from unexpanded CTest properties."""

import subprocess
import sys


def arguments(value, preserve_empty):
    # CMake list separators are unescaped semicolons outside balanced
    # square brackets. CMake counts unmatched closing brackets too.
    # Only the backslash immediately before a semicolon
    # is removed. An absent property is the empty list under both policies.
    if not value:
        return
    depth = start = 0
    for index, char in enumerate(value):
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
        elif char == ";" and depth == 0 and (not index or value[index - 1] != "\\"):
            if preserve_empty or index != start:
                yield value[start:index].replace("\\;", ";")
            start = index + 1
    if preserve_empty or start < len(value):
        yield value[start:].replace("\\;", ";")


def commands(args):
    if not args or args[0] not in ("0", "1") or (len(args) - 1) % 3:
        raise ValueError("expected an empty-argument policy and command triples")
    keep = args[0] == "1"
    for offset in range(1, len(args), 3):
        launcher, emulator, executable = args[offset:offset + 3]
        if not executable:
            raise ValueError("missing test executable")
        yield [*arguments(launcher, keep), *arguments(emulator, keep), executable]


if __name__ == "__main__":
    if sys.argv.pop(1) != "rules$<CONFIG>;input.bin":
        raise ValueError("CTest evaluated or split a literal path")
    probe, = commands(sys.argv[2:6])
    child = subprocess.run(
        [sys.executable, *probe], check=True, capture_output=True, text=True)
    wanted = ["", "last"] if sys.argv[1] == "preserve" else ["last"]
    if child.stdout.strip() != repr(wanted):
        raise ValueError(f"unexpected child arguments {child.stdout!r}")

    # Match list(LENGTH ...) and foreach(IN LISTS ...) even for
    # unmatched brackets in the original target property.
    for value in ("a];b;c", "a[;b;c"):
        if list(arguments(value, False)) != [value]:
            raise ValueError("unexpected CMake bracket splitting")

    for policy in ("0", "1"):
        extra = [""] if policy == "1" else []
        expected = [
            ["wrapper", "--begin-replay-ipv4", "path with spaces\\", "emit"],
            ["env", *extra, "PH_TEST=1", "--tag=a;b", "[x;y]", "replay"],
        ]
        actual = list(commands([policy, *sys.argv[6:]]))
        if actual != expected:
            raise ValueError(f"unexpected CTest arguments {actual!r}")

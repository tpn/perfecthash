# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Unpack the launcher, emulator and executable for each CTest target."""

import sys


def commands(args):
    while args:
        sizes = [int(value) for value in args[:2]]
        if len(sizes) != 2 or min(sizes) < 0:
            raise ValueError("invalid command sizes")
        args = args[2:]
        command = []
        for size in sizes:
            # Older COMMAND_EXPAND_LISTS drops an empty list. Newer
            # versions pass one empty argument for it.
            if not size and args[:1] == [""]:
                args = args[1:]
            command.extend(args[:size])
            args = args[size:]
        if not args or not args[0]:
            raise ValueError("missing test executable")
        yield [*command, args[0]]
        args = args[1:]


if __name__ == "__main__":
    expected = [
        ["wrapper", "--begin-replay-ipv4", "path with spaces\\", "emit"],
        ["vm", "--tag=a;b", "replay"],
    ]
    actual = list(commands(sys.argv[1:]))
    if actual != expected:
        raise ValueError(f"unexpected CTest arguments {actual!r}")

# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check both generated wire formats and short or duplicate input."""
import subprocess
import sys
import tempfile
from pathlib import Path

from test_commands import commands


def main():
    checker, = commands(sys.argv[1:])
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "wide"
        generator = Path(__file__).with_name("make_flows.py")
        subprocess.run([sys.executable, "-B", generator, root, "--count", "4111"],
                       check=True)
        for family, file in (("host128", "host128.bin"), ("flow104", "flows.bin"),
                             ("flow128", "flow128.bin")):
            source = root / file
            command = [*checker, family, source]
            result = subprocess.run(command, check=True, capture_output=True)
            if b"members=4111 misses=4111" not in result.stdout:
                raise ValueError("incomplete verification")
            raw = source.read_bytes()
            for data, message in ((raw[:-1], b"incomplete"), (raw + raw, b"duplicate")):
                source.write_bytes(data)
                error = subprocess.run(command, capture_output=True)
                if error.returncode != 1 or message not in error.stderr:
                    raise ValueError("invalid input was not rejected as expected")


if __name__ == "__main__":
    main()

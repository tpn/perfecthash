# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check both generated wire formats and short or duplicate input."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from test_commands import commands
from test_streams import check_csv


def main():
    checker, = commands(sys.argv[2:])
    methods = {"chain", "CompactPilot"}
    if sys.argv[1] == "1":
        methods.add("AbseilXXH3")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "wide"
        generator = Path(__file__).with_name("make_flows.py")
        subprocess.run([sys.executable, "-B", generator, root, "--count", "4111"],
                       check=True)
        # A low window suffices for dense keys. The second fixture
        # matches WideProjectionExhaustion in the SDK tests and also
        # defeats all four seeded 32-bit folds.
        projection = root / "projection.bin"
        benchmark = [*checker, "host128", projection, "--bench", "test", "129", "1"]
        if len(checker) == 1:
            rejected = subprocess.run(benchmark, capture_output=True,
                                      env=dict(os.environ, PERFECT_HASH_PILOT_CUDA="1"))
            if (rejected.returncode != 1
                    or b"PERFECT_HASH_PILOT_CUDA=0" not in rejected.stderr):
                raise ValueError("CPU measurements must reject the CUDA builder")
        exhausted = [0, *(1 << n for n in range(33)),
                     4785, 14917, 1014, 66595, 48428, 72654, 44764, 82673]
        for keys, chm in ((range(4096), True), (exhausted, False)):
            projection.write_bytes(b"".join(k.to_bytes(16, "big") for k in keys))
            report = subprocess.run(benchmark, check=True, capture_output=True)
            if chm:
                if b"no Chm01 result" in report.stderr:
                    raise ValueError("missing CHM benchmark")
            elif (b"32-bit projection exhausted" not in report.stderr or
                  b",Chm01Portable," in report.stdout):
                raise ValueError("wrong projection exhaustion result")
            expected = methods | {"Chm01Portable"} if chm else methods
            check_csv(report.stdout, {"uniform", "zipf", "miss"}, expected)
        for family, file in (("host128", "host128.bin"), ("flow104", "flows.bin"),
                             ("flow128", "flow128.bin")):
            source = root / file
            command = [*checker, family, source]
            result = subprocess.run(command, check=True, capture_output=True)
            if b"members=4111 misses=4111" not in result.stdout:
                raise ValueError("incomplete verification")
            benchmark = [*command, "--bench", "test", "129", "1"]
            report = subprocess.run(benchmark, check=True, capture_output=True)
            check_csv(report.stdout, {"uniform", "zipf", "miss"}, methods)
            if family == "host128" and len(checker) == 1 and os.name == "posix":
                # A read-only stdout descriptor fails on the first flush.
                with open(os.devnull, "rb") as sink:
                    failed = subprocess.run(benchmark, stdout=sink,
                                            stderr=subprocess.PIPE)
                if failed.returncode != 1 or b"failed to write" not in failed.stderr:
                    raise ValueError("failed output was not reported")
            raw = source.read_bytes()
            for data, message in ((raw[:-1], b"incomplete"), (raw + raw, b"duplicate")):
                source.write_bytes(data)
                error = subprocess.run(command, capture_output=True)
                if error.returncode != 1 or message not in error.stderr:
                    raise ValueError("invalid input was not rejected as expected")


if __name__ == "__main__":
    main()

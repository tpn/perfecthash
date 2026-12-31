# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check lookup results, including tables with no uncovered addresses."""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

from test_commands import commands


def check_csv(report, workloads, required):
    checksums = {}
    pairs = set()
    for row in csv.DictReader(report.decode("ascii").splitlines()):
        stream = row["workload"]
        pair = (row["method"], stream)
        if pair in pairs or stream not in workloads:
            raise ValueError(f"unexpected row {pair}")
        pairs.add(pair)
        misses = 129 if stream == "miss" else 0
        if int(row["queries"]) != 129 or int(row["misses"]) != misses:
            raise ValueError(f"wrong query counts for {pair}")
        checksum = int(row["checksum"])
        if checksums.setdefault(stream, checksum) != checksum:
            raise ValueError(f"methods disagree on {stream}")
    methods = {method for method, _ in pairs}
    if not required <= methods or len(pairs) != len(methods) * len(workloads):
        raise ValueError(f"incomplete benchmark output {pairs}")


def check_routes(result, workloads, ipv4=False):
    methods = {"radix", "multibit", "tiered"}
    if ipv4:
        methods.add("dir24-8")
    fallback = b"measuring sorted fallback" in result.stderr
    if sys.argv[1] == "sorted" and not fallback:
        raise ValueError("missing forced fallback diagnostic")
    if sys.argv[1] != "0":
        if fallback:
            methods.add("PhPrefixSorted")
        else:
            methods.update({"PhPrefix", "PhPrefixScalar"})
    rows = csv.DictReader(result.stdout.decode().splitlines())
    actual = {row["method"] for row in rows}
    if actual != methods:
        raise ValueError(f"expected {methods}, found {actual}")
    check_csv(result.stdout, workloads, methods)


def main():
    checker, = commands(sys.argv[2:])
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "routes.bin"
        command = [*checker, "6", source, "--bench", "test", "129", "1"]
        # Complementary /1s cover the IPv4 address space without /0.
        source.write_bytes(bytes([1, 0, 0, 0, 0, 1, 128, 0, 0, 0]))
        ipv4 = [*checker, "4", source, "--bench", "test", "129", "1"]
        result = subprocess.run(ipv4, check=True, capture_output=True)
        if b"omitting miss workload" not in result.stderr:
            raise ValueError("expected diagnostic for full IPv4 coverage")
        check_routes(result, {"uniform", "zipf"}, ipv4=True)
        # Binary prefixes 1, 01, 001, ... leave only the all-zero address.
        almost = b"".join(bytes([n]) + (1 << (128 - n)).to_bytes(16, "big")
                          for n in range(1, 129))
        for default in (False, True):
            other = "default-only" if default else "miss"
            for full in (False, True):
                routes = (bytes(17) if default else b"") + almost
                if full:
                    routes += bytes([128]) + bytes(16)
                source.write_bytes(routes)
                result = subprocess.run(command, check=True, capture_output=True)
                names = {"uniform", "zipf"}
                if full:
                    if f"omitting {other} workload".encode() not in result.stderr:
                        raise ValueError("expected diagnostic for full coverage")
                else:
                    names.add(other)
                check_routes(result, names)


if __name__ == "__main__":
    main()

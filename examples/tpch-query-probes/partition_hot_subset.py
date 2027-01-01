#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import struct
from contextlib import suppress
from pathlib import Path


def read_u64_file(path: Path):
    with path.open("rb") as f:
        data = f.read()
    if len(data) % 8 != 0:
        raise ValueError(f"{path} size is not a multiple of 8")
    return [value[0] for value in struct.iter_unpack("<Q", data)]


def write_u64_file(path: Path, values):
    count = 0
    with path.open("wb") as f:
        for value in values:
            f.write(struct.pack("<Q", int(value)))
            count += 1
    return count


def partition_probe_stream(
    probe_path: Path, hot_keys: set[int], hot_out: Path, cold_out: Path
):
    hot_count = 0
    cold_count = 0
    with probe_path.open("rb") as src, \
            hot_out.open("wb") as hot_f, \
            cold_out.open("wb") as cold_f:
        while True:
            chunk = src.read(8 * 100_000)
            if not chunk:
                break
            for (value,) in struct.iter_unpack("<Q", chunk):
                if value in hot_keys:
                    hot_f.write(struct.pack("<Q", value))
                    hot_count += 1
                else:
                    cold_f.write(struct.pack("<Q", value))
                    cold_count += 1
    return hot_count, cold_count


def summarize_build_key_frequencies(
    probe_path: Path, build_keys: set[int]
) -> dict[int, int]:
    counts = dict.fromkeys(build_keys, 0)
    with probe_path.open("rb") as src:
        while True:
            chunk = src.read(8 * 100_000)
            if not chunk:
                break
            for (value,) in struct.iter_unpack("<Q", chunk):
                if value in counts:
                    counts[value] += 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", required=True)
    args = parser.parse_args()

    partition(Path(args.candidate_dir))


def check_count(field, recorded, actual):
    if type(recorded) is not int or recorded != actual:
        raise ValueError(f"{field}: summary records {recorded!r}, file has {actual}")


def partition(candidate_dir: Path):
    candidate_root = os.path.realpath(candidate_dir)
    # Older extractors included the relative output directory in each path.
    prefix = candidate_dir
    if candidate_dir.is_absolute():
        # Different Windows drives have no relative path.
        with suppress(ValueError):
            prefix = Path(os.path.relpath(candidate_dir))

    def resolve_summary_path(path_text: str) -> Path:
        path = Path(path_text)
        if (
            not path.is_absolute()
            and not path.parent.is_relative_to(prefix)
            and os.path.realpath(path.parent) != candidate_root
        ):
            path = candidate_dir / path
        target = os.path.realpath(path)
        if os.path.commonpath([candidate_root, target]) != candidate_root:
            raise ValueError(f"Path outside candidate directory: {path_text}")
        return Path(target)

    summary_path = resolve_summary_path("summary.json")
    if not summary_path.exists():
        raise SystemExit(f"Missing summary.json in {candidate_dir}")

    with summary_path.open() as f:
        summary = json.load(f)

    # Even a whole-record truncation invalidates the partition fractions.
    # Check all four files before opening the first output.
    inputs = [summary_path.stat()]

    def checked_input(name):
        entry = summary[name]
        path = resolve_summary_path(entry["path"])
        info = path.stat()
        inputs.append(info)
        if not stat.S_ISREG(info.st_mode) or info.st_size % 8:
            raise ValueError(f"{name}: expected a file of 64-bit keys at {path}")
        count = info.st_size // 8
        check_count(f"{name}.count", entry.get("count"), count)
        if "bytes" in entry:
            check_count(f"{name}.bytes", entry["bytes"], info.st_size)
        return path, count

    build_path, build_count = checked_input("build_keys")
    probe_path, probe_count = checked_input("probe_stream")
    check_count("build_rows", summary["build_rows"], build_count)
    if "probe_rows" in summary:
        check_count("probe_rows", summary["probe_rows"], probe_count)
    subsets = {
        name: checked_input(name)[0]
        for name in ("top1pct_distinct_keys", "top10pct_distinct_keys")
    }

    outputs = {}
    for tag in ("top1pct", "top10pct", "buildhit_top1pct", "buildhit_top10pct"):
        paths = (
            candidate_dir / f"build_hot_{tag}-64.keys",
            candidate_dir / f"probe_hot_{tag}-64.bin",
            candidate_dir / f"probe_cold_{tag}-64.bin",
            candidate_dir / f"{tag}_partition_summary.json",
        )
        # All output names are direct children. Never overwrite a link or
        # let an input selected by summary.json double as an output.
        for path in paths:
            if path.is_symlink():
                raise ValueError(f"Unsafe partition output: {path}")
            if not path.exists():
                continue
            info = path.stat()
            if not path.is_file() or info.st_nlink > 1 or any(
                os.path.samestat(info, source) for source in inputs
            ):
                raise ValueError(f"Unsafe partition output: {path}")
        outputs[tag] = paths

    build_keys = set(read_u64_file(build_path))

    for subset_name, subset_path in subsets.items():
        probe_hot_distinct = read_u64_file(subset_path)
        build_hot_distinct = sorted(set(probe_hot_distinct).intersection(build_keys))

        tag = "top10pct" if subset_name.startswith("top10") else "top1pct"
        build_hot_path, hot_probe_path, cold_probe_path, out_path = outputs[tag]

        build_hot_count = write_u64_file(build_hot_path, build_hot_distinct)
        hot_probe_count, cold_probe_count = partition_probe_stream(
            probe_path, set(build_hot_distinct), hot_probe_path, cold_probe_path
        )

        derived = {
            "tag": tag,
            "build_hot_keys": {
              "path": str(build_hot_path),
              "count": build_hot_count,
              "bytes": build_hot_count * 8,
            },
            "probe_hot_stream": {
              "path": str(hot_probe_path),
              "count": hot_probe_count,
              "bytes": hot_probe_count * 8,
            },
            "probe_cold_stream": {
              "path": str(cold_probe_path),
              "count": cold_probe_count,
              "bytes": cold_probe_count * 8,
            },
            "hit_mass": (hot_probe_count / probe_count) if probe_count else 0.0,
            "miss_mass": (cold_probe_count / probe_count) if probe_count else 0.0,
            "build_hot_fraction_of_build": (build_hot_count / build_count)
            if build_count
            else 0.0,
        }

        with out_path.open("w") as f:
            json.dump(derived, f, indent=2, sort_keys=True)

        print(
            candidate_dir.name,
            tag,
            build_hot_count,
            hot_probe_count,
            cold_probe_count,
            f"hit_mass={derived['hit_mass']:.4f}",
            f"build_hot_frac={derived['build_hot_fraction_of_build']:.4f}",
        )

    counts = summarize_build_key_frequencies(probe_path, build_keys)
    ranked_build_hits = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    for fraction, tag in [(0.01, "buildhit_top1pct"), (0.10, "buildhit_top10pct")]:
        keep = max(1, math.ceil(build_count * fraction))
        hot_keys = sorted(key for key, _ in ranked_build_hits[:keep] if _ > 0)

        build_hot_path, hot_probe_path, cold_probe_path, out_path = outputs[tag]

        build_hot_count = write_u64_file(build_hot_path, hot_keys)
        hot_probe_count, cold_probe_count = partition_probe_stream(
            probe_path, set(hot_keys), hot_probe_path, cold_probe_path
        )

        derived = {
            "tag": tag,
            "fraction_of_build": fraction,
            "build_hot_keys": {
                "path": str(build_hot_path),
                "count": build_hot_count,
                "bytes": build_hot_count * 8,
            },
            "probe_hot_stream": {
                "path": str(hot_probe_path),
                "count": hot_probe_count,
                "bytes": hot_probe_count * 8,
            },
            "probe_cold_stream": {
                "path": str(cold_probe_path),
                "count": cold_probe_count,
                "bytes": cold_probe_count * 8,
            },
            "hit_mass": (hot_probe_count / probe_count) if probe_count else 0.0,
            "miss_mass": (cold_probe_count / probe_count) if probe_count else 0.0,
            "build_hot_fraction_of_build": (build_hot_count / build_count)
            if build_count
            else 0.0,
            "min_hot_frequency": min((counts[k] for k in hot_keys), default=0),
            "max_hot_frequency": max((counts[k] for k in hot_keys), default=0),
        }

        with out_path.open("w") as f:
            json.dump(derived, f, indent=2, sort_keys=True)

        print(
            candidate_dir.name,
            tag,
            build_hot_count,
            hot_probe_count,
            cold_probe_count,
            f"hit_mass={derived['hit_mass']:.4f}",
            f"build_hot_frac={derived['build_hot_fraction_of_build']:.4f}",
            f"min_hot_freq={derived['min_hot_frequency']}",
            f"max_hot_freq={derived['max_hot_frequency']}",
        )


if __name__ == "__main__":
    main()

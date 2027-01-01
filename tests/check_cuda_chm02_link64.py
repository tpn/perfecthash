#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Compare the Chm02 default Link64 solver with the peeling solver.

Link64 replaces the peel and the level-order assignment with a
union-find.  Its verdict on each attempt is exact, so on the same random
stream it must fail and solve the same attempts as the peel.  The assigned
values may differ, and they must still map every key to its own index.

Where the first solution wins, both solvers must therefore win with the
same seeds, and those runs compare the seeds.  A search for the best graph
ranks solutions by memory coverage, which depends on the assigned values,
so those runs compare the attempt history and the number of solutions and
leave the winner out.
"""

from __future__ import annotations

import argparse
import array
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_cuda_chm02_fastrange_peeling as chm02
from telemetry_json_schema import read_single_result

HASHES = (
    "MultiplyShiftR",
    "MultiplyShiftRX",
    "Mulshrolate2RX",
    "Mulshrolate4RX",
    "XorShiftMultiplyRX",
    "MultiplyXorShiftMultiplyRX",
)

LAYOUTS = (
    ("fastrange", ["--UseFastRange"]),
    ("bipartite", ["--UseBipartiteGraph"]),
    ("classic", []),
)

TRACE = "PH_CHM02_CUDA_LINK64_ASSIGN_OK"

# The attempt history and the winner.  Scores and coverage are absent on
# purpose: they depend on which vertex of each tree holds zero.
SAME = (
    "table_create_result",
    "attempts",
    "failed_attempts",
    "number_of_solutions_found",
    "number_of_vertices",
    "number_of_keys",
    "number_of_table_resize_events",
    "used_assigned16",
)

SEEDS = ("number_of_seeds", "seeds")


def clean_environment() -> None:
    for name in list(os.environ):
        if name in (
            "PH_DEBUG_CUDA_CHM02",
            "PH_VERIFY_CUDA_BATCH",
            "PH_CUDA_LINK64",
            "PH_CUDA_LINK64_TRACE",
        ) or name.startswith("PH_FORCE_CUDA_"):
            del os.environ[name]


def solve(exe, keys, out, hash_name, flags, *, link64, extra_env=None):
    env = dict(extra_env or {})
    if link64:
        env["PH_CUDA_LINK64_TRACE"] = "1"
    else:
        env["PH_CUDA_LINK64"] = "0"
    row, stderr = chm02.run_chm02(
        exe,
        keys,
        out,
        hash_name,
        flags,
        extra_env=env,
        require_debug_tokens=False,
    )
    return row, stderr.count(TRACE)


def expect_same(label, peel, link, fields):
    for field in fields:
        if peel[field] != link[field]:
            raise AssertionError(
                f"{label}: {field} differs, peel {peel[field]!r}, "
                f"Link64 {link[field]!r}"
            )


def compare_chm01(exe, keys, out, row, table, layout, *, narrow=False):
    """Replay the winner with the same shape and compare all assigned bytes."""
    out.mkdir()
    seeds = ",".join(map(str, row["seeds"]))
    flags = [
        "--BinaryOnly",
        "--GraphImpl=3",
        f"--JsonOutput={out / 'results.jsonl'}",
        "--MaxAttempts=1",
        "--SkipMemoryCoverageInFirstGraphWinsMode",
        f"--Seeds={seeds}",
        f"--TableElements={row['number_of_vertices']}",
        *layout,
    ]
    if not narrow:
        flags.append("--DoNotTryUseHash16Impl")
    subprocess.run(
        [exe, str(keys), str(out), "Chm01", row["hash_function"], "And", "1", *flags],
        check=True,
        timeout=180,
    )
    reference = read_single_result(out)
    expect_same(
        str(keys),
        reference,
        row,
        ("table_create_result", "number_of_vertices", "number_of_keys",
         "used_assigned16", "number_of_seeds"),
    )
    # Seed3's top byte carries unused normalization entropy. The CLI
    # preserves random bytes for zero-valued byte overrides.
    for index, seed in enumerate(row["seeds"]):
        mask = 0xFFFFFF if index == 2 else 0xFFFFFFFF
        if (reference["seeds"][index] ^ seed) & mask:
            raise AssertionError(f"Chm01 replay changed seed {index + 1}")
    (host,) = out.rglob("*.pht1")
    if host.read_bytes() != table.read_bytes():
        raise AssertionError(f"Chm01 and Link64 assigned bytes differ for {keys}")


def check_first_solution(exe, root, name, keys_path, keys, hash_name, layout):
    """The first acyclic attempt wins, so both solvers pick the same seeds."""
    layout_name, layout_flags = layout
    label = f"{name}/{hash_name}/{layout_name}"
    flags = [
        "--CuDevices=0",
        "--BinaryOnly",
        "--DoNotTryUseHash16Impl",
        "--Rng=Philox43210",
        "--RngSeed=20261227",
        "--CuRngSeed=20261227",
        "--SkipMemoryCoverageInFirstGraphWinsMode",
        *layout_flags,
    ]
    rows = {}
    for mode in ("peel", "link64"):
        out = root / f"{name}-{hash_name}-{layout_name}-{mode}"
        row, traces = solve(
            exe, keys_path, out, hash_name, flags, link64=(mode == "link64")
        )
        if (traces > 0) != (mode == "link64"):
            raise AssertionError(f"{label}: {mode} ran {traces} Link64 solves")
        (table,) = out.rglob("*.pht1")
        chm02.verify_loaded_pht1_via_table_index(exe, table, keys)
        if layout_name == "fastrange":
            chm02.verify_fastrange_pht1(
                table, keys, row, assigned16=False, expect_normalized_seeds=False
            )
        if mode == "link64":
            compare_chm01(exe, keys_path, out / "host", row, table, layout_flags)
        rows[mode] = row
    expect_same(label, rows["peel"], rows["link64"], SAME + SEEDS)
    print(
        f"{label}: attempt {rows['link64']['attempts']} won under both "
        f"solvers, {rows['link64']['number_of_vertices']} vertices",
        flush=True,
    )


def check_best_graph(exe, root, keys_path, keys):
    """Every attempt is scored, so both solvers solve the same number.

    The winner is the solution with the best coverage score.  The scores
    follow the assigned values, so the winning seeds are not compared.
    """
    for hash_name, attempts in (("MultiplyShiftR", 48), ("Mulshrolate4RX", 48)):
        flags = [
            "--CuDevices=0",
            "--NoFileIo",
            "--UseFastRange",
            "--DoNotTryUseHash16Impl",
            "--FindBestGraph",
            "--Rng=Philox43210",
            "--RngSeed=11",
            "--CuRngSeed=11",
            "--BestCoverageType=HighestScore",
            f"--FixedAttempts={attempts}",
        ]
        rows = {}
        traces = {}
        for mode in ("peel", "link64"):
            out = root / f"best-{hash_name}-{mode}"
            rows[mode], traces[mode] = solve(
                exe, keys_path, out, hash_name, flags, link64=(mode == "link64")
            )
        label = f"best/{hash_name}"
        expect_same(label, rows["peel"], rows["link64"], SAME)
        # Link64 must rank the same assignment with and without file I/O.
        saved, _ = solve(
            exe,
            keys_path,
            root / f"best-{hash_name}-file",
            hash_name,
            ["--BinaryOnly" if flag == "--NoFileIo" else flag for flag in flags],
            link64=True,
        )
        expect_same(label, saved, rows["link64"], SAME + SEEDS)
        solutions = rows["link64"]["number_of_solutions_found"]
        if solutions < 2:
            raise AssertionError(f"{label}: only {solutions} solutions")
        if traces["peel"] != 0 or traces["link64"] != solutions:
            raise AssertionError(
                f"{label}: {traces['link64']} Link64 solves for {solutions} "
                f"solutions ({traces['peel']} under the peel)"
            )
        print(
            f"{label}: {solutions} of {attempts} attempts solved under " "both solvers",
            flush=True,
        )


def check_steps_aside(exe, root, keys_path, keys):
    """Where the mode does not apply, the result is the peel's exactly."""
    base = [
        "--CuDevices=0",
        "--BinaryOnly",
        "--UseFastRange",
        "--Rng=Philox43210",
        "--RngSeed=7",
        "--CuRngSeed=7",
    ]
    cases = (
        # A host graph shadows the device and validates its peel order.
        (
            "compare",
            ["--DoNotTryUseHash16Impl", "--CompareGpuAndCpuGraphs"],
            {},
        ),
        # Batch validation replays rejected candidates by peel count.
        (
            "validate",
            ["--DoNotTryUseHash16Impl"],
            {"PH_VERIFY_CUDA_BATCH": "1"},
        ),
    )
    for name, extra, env in cases:
        rows = {}
        for mode in ("peel", "link64"):
            out = root / f"aside-{name}-{mode}"
            row, traces = solve(
                exe,
                keys_path,
                out,
                "MultiplyShiftRX",
                [*base, *extra],
                link64=(mode == "link64"),
                extra_env=env,
            )
            if traces:
                raise AssertionError(f"aside/{name}: {mode} used Link64")
            (table,) = out.rglob("*.pht1")
            chm02.verify_loaded_pht1_via_table_index(exe, table, keys)
            rows[mode] = (row, table.read_bytes())
        expect_same(f"aside/{name}", rows["peel"][0], rows["link64"][0], SAME + SEEDS)
        if rows["peel"][1] != rows["link64"][1]:
            raise AssertionError(f"aside/{name}: the saved tables differ")
        print(f"aside/{name}: identical table", flush=True)


def check_narrow_and_hot(exe, root):
    keys = list(range(1, 12001))
    path = root / "Monotone.keys"
    chm02.write_keys(path, keys)
    flags = [
        "--CuDevices=0",
        "--BinaryOnly",
        "--UseFastRange",
        "--Rng=Philox43210",
        "--RngSeed=11",
        "--CuRngSeed=11",
        "--SkipMemoryCoverageInFirstGraphWinsMode",
    ]
    for hot in (False, True):
        out = root / ("hot" if hot else "narrow")
        extra = ["--KeysSubset=11997,11998,11999,12000"] if hot else []
        row, trace = chm02.run_chm02(
            exe,
            path,
            out,
            "MultiplyShiftRX",
            flags + extra,
            extra_env={"PH_CUDA_LINK64_TRACE": "1"},
            require_debug_tokens=False,
        )
        if TRACE not in trace or row["used_assigned16"] is not True:
            raise AssertionError(f"Expected a narrow Link64 table: {trace}")
        (table,) = out.rglob("*.pht1")
        chm02.verify_loaded_pht1_via_table_index(exe, table, keys)
        if not hot:
            compare_chm01(
                exe, path, out / "host", row, table, ["--UseFastRange"], narrow=True
            )
            continue
        if "PH_CHM02_MONOTONE_BANK" not in trace or "PH_CHM02_HOT_PINS" not in trace:
            raise AssertionError(f"Missing hot assignment: {trace}")
        bank = row["number_of_vertices"] // 2
        scale = row["seeds"][0]
        quotient = 0xFFFFFFFF // max(keys)
        expected_scale = quotient if quotient & 1 else quotient - 1
        if row["attempts"] != 1 or scale != expected_scale:
            raise AssertionError(f"Expected a monotone first bank: {scale}")
        assigned = table.read_bytes()
        # The first bank is injective. Keys 841 and 12000 share the
        # same second vertex, so the larger endpoint starts at 11159.
        # Pinning it to zero must move the smaller endpoint as well.
        second = row["seeds"][1]
        cold, hot_key = 841, keys[-1]
        cold_b = (((cold * second) & 0xFFFFFFFF) * bank) >> 32
        hot_b = (((hot_key * second) & 0xFFFFFFFF) * bank) >> 32
        if cold_b != hot_b:
            raise AssertionError("The fixture no longer shares a second vertex")
        for key, expected in ((hot_key, 0), (cold, (cold - hot_key) & 0xFFFF)):
            vertex = (key * scale * bank) >> 32
            if struct.unpack_from("<H", assigned, 2 * vertex)[0] != expected:
                raise AssertionError(f"Wrong pinned assignment for key {key}")

    _, trace = chm02.run_chm02(
        exe,
        path,
        root / "hot-raw",
        "MultiplyShiftRX",
        [*flags, "--UseRawSeeds", "--KeysSubset=11997,11998,11999,12000"],
        extra_env={"PH_CUDA_LINK64_TRACE": "1"},
        require_debug_tokens=False,
    )
    if "PH_CHM02_MONOTONE_BANK" in trace or "PH_CHM02_HOT_PINS" not in trace:
        raise AssertionError("Raw draws must keep their seeds during hot assignment")


def check_contract(exe, root):
    # Two direct failures, two contracted failures and a winning retry.
    path = root / "Contraction.keys"
    with path.open("wb") as stream:
        array.array(
            "I",
            ((i << 10) | ((i * 2654435761 ^ (i >> 5)) & 1023) for i in range(4000000)),
        ).tofile(stream)
    out = root / "contract"
    row, trace = chm02.run_chm02(
        exe,
        path,
        out,
        "MultiplyXorShiftMultiplyRX",
        [
            "--CuDevices=0",
            "--UseFastRange",
            "--BinaryOnly",
            "--DoNotTryUseHash16Impl",
            "--SkipMemoryCoverageInFirstGraphWinsMode",
            "--Rng=Philox43210",
            "--RngSeed=1",
            "--CuRngSeed=1",
            "--MaxSolveAttempts=5",
        ],
        extra_env={"PH_CUDA_LINK64_TRACE": "1"},
        require_debug_tokens=False,
    )
    if TRACE not in trace or row["attempts"] != 5:
        raise AssertionError(f"Unexpected winning draw: {trace}")
    if row["highest_deleted_edges_count"]:
        raise AssertionError("A rejected Link64 draw has no partial peel")
    for draw in range(1, 4):
        if f"PH_CHM02_CONTRACT attempt={draw + 2} draw={draw} " not in trace:
            raise AssertionError(f"Missing contracted retry {draw}: {trace}")
    (table,) = out.rglob("*.pht1")
    compare_chm01(exe, path, out / "host", row, table, ["--UseFastRange"])

    # The same Philox stream without normalization needs more draws.
    # It must stay independent even after two direct failures.
    raw, trace = chm02.run_chm02(
        exe,
        path,
        root / "contract-raw",
        "MultiplyXorShiftMultiplyRX",
        [
            "--CuDevices=0",
            "--UseFastRange",
            "--NoFileIo",
            "--UseRawSeeds",
            "--SkipMemoryCoverageInFirstGraphWinsMode",
            "--Rng=Philox43210",
            "--RngSeed=1",
            "--CuRngSeed=1",
            "--MaxSolveAttempts=32",
        ],
        extra_env={"PH_CUDA_LINK64_TRACE": "1"},
        require_debug_tokens=False,
    )
    if TRACE not in trace or "PH_CHM02_CONTRACT" in trace or raw["attempts"] != 13:
        raise AssertionError(f"Changed raw retry sequence: {trace}")


def run(exe, root, quick):
    small = chm02.make_sorted_keys(31016, include_zero=False)
    small_path = root / "Link64-31016.keys"
    chm02.write_keys(small_path, small)

    hashes = HASHES[:2] if quick else HASHES
    for hash_name in hashes:
        for layout in LAYOUTS:
            check_first_solution(
                exe, root, "small", small_path, small, hash_name, layout
            )

    if not quick:
        large = chm02.make_sorted_keys(250000, include_zero=False)
        large_path = root / "Link64-250000.keys"
        chm02.write_keys(large_path, large)
        for hash_name in ("Mulshrolate4RX", "MultiplyXorShiftMultiplyRX"):
            check_first_solution(
                exe, root, "large", large_path, large, hash_name, LAYOUTS[0]
            )

    check_narrow_and_hot(exe, root)
    if not quick:
        check_contract(exe, root)
    check_best_graph(exe, root, small_path, small)
    check_steps_aside(exe, root, small_path, small)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument(
        "--library-dir",
        type=Path,
        help="Prepend this build directory to LD_LIBRARY_PATH",
    )
    parser.add_argument("--output", type=Path, help="Fresh directory to keep")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    exe = str(args.exe.resolve(strict=True))
    clean_environment()
    if args.library_dir is not None and os.name == "posix":
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(
                None,
                [
                    str(args.library_dir.resolve(strict=True)),
                    os.environ.get("LD_LIBRARY_PATH"),
                ],
            )
        )
    if args.output is not None:
        args.output.mkdir(parents=True)
        run(exe, args.output.resolve(), args.quick)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(exe, Path(tmp).resolve(), args.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

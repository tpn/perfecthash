"""Verify Chm02 CUDA Bipartite, FastRange, table resize, and device-resident peeling."""

from __future__ import annotations

import csv
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def make_sorted_keys(count: int, *, include_zero: bool) -> list[int]:
    seen: set[int] = set()
    if include_zero:
        seen.add(0)
    state = 0x9E3779B9
    while len(seen) < count:
        state = (state + 0x9E3779B9) & 0xFFFFFFFF
        val = state
        val = ((val ^ (val >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        val = ((val ^ (val >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        val = (val ^ (val >> 16)) & 0xFFFFFFFF
        if val != 0 and val != 0xFFFFFFFF:
            seen.add(val)
    return sorted(seen)


def write_keys(path: Path, keys: list[int]) -> None:
    path.write_bytes(struct.pack(f"<{len(keys)}I", *keys))


def read_single_csv_row(out_dir: Path) -> dict[str, str]:
    csv_files = sorted(out_dir.glob("*.csv"))
    if len(csv_files) != 1:
        raise AssertionError(f"Expected 1 CSV in {out_dir}, found {csv_files}")
    with csv_files[0].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise AssertionError(f"Expected 1 CSV row in {csv_files[0]}, found {len(rows)}")
    return rows[0]


def rotr32(val: int, shift: int) -> int:
    shift &= 31
    if shift == 0:
        return val & 0xFFFFFFFF
    return (
        ((val & 0xFFFFFFFF) >> shift) | ((val << (32 - shift)) & 0xFFFFFFFF)
    ) & 0xFFFFFFFF


def fastrange32(word: int, span: int) -> int:
    return ((word & 0xFFFFFFFF) * (span & 0xFFFFFFFF)) >> 32


def verify_fastrange_pht1_mulshrolate3rx(
    pht1_path: Path,
    keys: list[int],
    row: dict[str, str],
    *,
    assigned16: bool,
) -> None:
    raw = pht1_path.read_bytes()
    num_elements = int(row["NumberOfVertices"])
    elem_bytes = 2 if assigned16 else 4
    if len(raw) != num_elements * elem_bytes:
        raise AssertionError(
            f"Unexpected .pht1 byte size {len(raw)} != {num_elements * elem_bytes}"
        )
    fmt = f"<{num_elements}{'H' if assigned16 else 'I'}"
    table = struct.unpack(fmt, raw)
    half = num_elements >> 1
    seed1 = int(row["Seed1"], 0)
    seed2 = int(row["Seed2"], 0)
    seed3 = int(row["Seed3"], 0)
    seed4 = int(row["Seed4"], 0)
    s3_b2 = (seed3 >> 8) & 0xFF
    s3_b3 = (seed3 >> 16) & 0xFF
    index_mask = 0xFFFF if assigned16 else 0xFFFFFFFF

    for expected_idx, key in enumerate(keys):
        u1 = (rotr32((key * seed1) & 0xFFFFFFFF, s3_b2) * seed4) & 0xFFFFFFFF
        u2 = rotr32((key * seed2) & 0xFFFFFFFF, s3_b3)
        v1 = fastrange32(u1, half)
        v2 = half + fastrange32(u2, half)
        got = (table[v1] + table[v2]) & index_mask
        if got != expected_idx:
            raise AssertionError(
                f"FastRange .pht1 mismatch at key[{expected_idx}]=0x{key:08x}: "
                f"got {got}, expected {expected_idx}"
            )


def run_chm02(
    exe: str,
    keys_path: Path,
    out_dir: Path,
    hash_name: str,
    extra_args: list[str],
    *,
    extra_env: dict[str, str] | None = None,
    require_debug_tokens: bool = True,
) -> tuple[dict[str, str], str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if require_debug_tokens:
        env["PH_DEBUG_CUDA_CHM02"] = "1"
    else:
        env.pop("PH_DEBUG_CUDA_CHM02", None)
    if extra_env:
        env.update(extra_env)

    cmd = [
        exe,
        str(keys_path),
        str(out_dir),
        "Chm02",
        hash_name,
        "And",
        "1",
        "--CuConcurrency=1",
        *extra_args,
    ]
    res = subprocess.run(
        cmd,
        env=env,
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"Chm02 failed (exit {res.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{res.stdout[-2000:]}\nstderr:\n{res.stderr[-3000:]}"
        )
    if require_debug_tokens:
        for token in (
            "PH_CHM02_CUDA_ORDER_OK",
            "PH_CHM02_CUDA_ASSIGN_OK",
            "PH_CHM02_CUDA_VERIFY_OK",
        ):
            if token not in res.stderr:
                joined_cmd = " ".join(cmd)
                raise AssertionError(
                    f"Missing {token} for {joined_cmd}\n"
                    f"stderr:\n{res.stderr[-3000:]}"
                )
    row = read_single_csv_row(out_dir)
    if row["TableCreateResult"] != "S_OK":
        raise AssertionError(f"Expected S_OK, got {row['TableCreateResult']}")
    bad_gpu_cpu = row.get("GpuAddKeysSuccessButCpuAddKeysFailures", "0")
    if int(bad_gpu_cpu) != 0:
        raise AssertionError(
            "GPU and CPU hash functions diverged: "
            f"GpuAddKeysSuccessButCpuAddKeysFailures={bad_gpu_cpu}"
        )
    return row, res.stderr


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit(
            "Usage: check_cuda_chm02_fastrange_peeling.py "
            "<PerfectHashCreate> <HologramKeys>"
        )

    exe = sys.argv[1]
    hologram_keys = Path(sys.argv[2]).resolve()

    with tempfile.TemporaryDirectory(prefix="ph-chm02-pr5-") as tmp_root:
        root = Path(tmp_root)

        # 1. Bipartite Assigned16 + literal key 0
        keys_12k_z = make_sorted_keys(12000, include_zero=True)
        path_12k_z = root / "ZeroBipartite-12000.keys"
        write_keys(path_12k_z, keys_12k_z)
        row_bip16, _ = run_chm02(
            exe,
            path_12k_z,
            root / "out-bip16",
            "Mulshrolate3RX",
            ["--UseBipartiteGraph", "--NoFileIo"],
        )
        if row_bip16["UsedAssigned16"] != "Y":
            got_a16 = row_bip16["UsedAssigned16"]
            raise AssertionError(
                f"Expected UsedAssigned16=Y for 12k Bipartite, got {got_a16}"
            )

        # 2. FastRange hybrid Assigned16 + key 0 at 33,000 keys (V > 65,536, u16 .pht1)
        keys_33k_z = make_sorted_keys(33000, include_zero=True)
        path_33k_z = root / "ZeroFastRangeHybrid-33000.keys"
        write_keys(path_33k_z, keys_33k_z)
        row_fr_hyb_mem, _ = run_chm02(
            exe,
            path_33k_z,
            root / "out-fr33k-nofileio",
            "Mulshrolate3RX",
            ["--UseFastRange", "--NoFileIo"],
        )
        if row_fr_hyb_mem["UsedAssigned16"] != "Y":
            got_a16 = row_fr_hyb_mem["UsedAssigned16"]
            raise AssertionError(
                f"Expected UsedAssigned16=Y for 33k FastRange, got {got_a16}"
            )

        row_fr_hyb_disk, _ = run_chm02(
            exe,
            path_33k_z,
            root / "out-fr33k-fileio",
            "Mulshrolate3RX",
            ["--UseFastRange"],
        )
        pht1_files = list((root / "out-fr33k-fileio").rglob("*.pht1"))
        if len(pht1_files) != 1:
            raise AssertionError(f"Expected 1 .pht1 file, found {pht1_files}")
        verify_fastrange_pht1_mulshrolate3rx(
            pht1_files[0], keys_33k_z, row_fr_hyb_disk, assigned16=True
        )

        # 3. FastRange Assigned32 + key 0 across curated hashes
        keys_70k_z = make_sorted_keys(70000, include_zero=True)
        path_70k_z = root / "ZeroFastRange32-70000.keys"
        write_keys(path_70k_z, keys_70k_z)
        for hash_name in ("MultiplyShiftR", "MultiplyShiftRX", "Mulshrolate4RX"):
            row_fr32, _ = run_chm02(
                exe,
                path_70k_z,
                root / f"out-fr70k-{hash_name}",
                hash_name,
                ["--UseFastRange", "--NoFileIo"],
            )
            if row_fr32["UsedAssigned16"] != "N":
                raise AssertionError(
                    f"Expected UsedAssigned16=N for 70k FastRange ({hash_name}), "
                    f"got {row_fr32['UsedAssigned16']}"
                )

        # 4. Device-resident non-cooperative single-block peeling (V <= 262,144)
        hologram_copy = root / "HologramWorld-31016.keys"
        hologram_copy.write_bytes(hologram_keys.read_bytes())
        run_chm02(
            exe,
            hologram_copy,
            root / "out-single-block-fallback",
            "Mulshrolate3RX",
            [
                "--FixedAttempts=2",
                "--Seeds=0xF0192B55,0xD9C83970,0x0C1E0D10,0xD11A5847",
                "--NoFileIo",
            ],
            extra_env={"PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": "1"},
        )

        # 5. Device-resident non-cooperative multi-block tail-launch peeling:
        #    (a) GRAPH16 forced tail-launch, and (b) GRAPH32 natural V > 262,144
        run_chm02(
            exe,
            path_12k_z,
            root / "out-tail-launch-16",
            "Mulshrolate2RX",
            ["--UseFastRange", "--NoFileIo"],
            extra_env={
                "PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": "1",
                "PH_FORCE_CUDA_TAIL_LAUNCH_PEEL": "1",
            },
        )

        keys_140k_z = make_sorted_keys(140000, include_zero=True)
        path_140k_z = root / "ZeroFastRangeLarge-140000.keys"
        write_keys(path_140k_z, keys_140k_z)
        row_tail32, _ = run_chm02(
            exe,
            path_140k_z,
            root / "out-tail-launch-32",
            "Mulshrolate3RX",
            ["--UseFastRange", "--NoFileIo"],
            extra_env={"PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": "1"},
        )
        if int(row_tail32["NumberOfVertices"]) <= 262144:
            raise AssertionError(
                "Expected V > 262144 for natural multi-block tail-launch test, "
                f"got {row_tail32['NumberOfVertices']}"
            )

        # 6. Chm02 automatic GPU table resize (16-bit GRAPH16 -> 32-bit GRAPH32
        #    promotion on both standard And and Bipartite modes)
        row_resize_and, _ = run_chm02(
            exe,
            hologram_copy,
            root / "out-resize-16to32",
            "MultiplyShiftR",
            [
                "--Rng=Philox43210",
                "--RngSeed=12345",
                "--AttemptsBeforeTableResize=8",
                "--MaxNumberOfTableResizes=4",
                "--NoFileIo",
            ],
        )
        resizes_and = int(row_resize_and["NumberOfTableResizeEvents"])
        if resizes_and < 1:
            raise AssertionError(
                "Expected >= 1 GPU table resize event on HologramWorld with "
                f"AttemptsBeforeTableResize=8, got {resizes_and}"
            )
        if row_resize_and["UsedAssigned16"] != "N":
            raise AssertionError(
                "Expected 16->32 resize on HologramWorld (65536 -> 131072 vertices) "
                f"to produce UsedAssigned16=N, got {row_resize_and['UsedAssigned16']}"
            )

        row_resize_bip, _ = run_chm02(
            exe,
            hologram_copy,
            root / "out-resize-bipartite",
            "MultiplyShiftRX",
            [
                "--UseBipartiteGraph",
                "--Rng=Philox43210",
                "--RngSeed=12345",
                "--AttemptsBeforeTableResize=8",
                "--MaxNumberOfTableResizes=4",
                "--NoFileIo",
            ],
        )
        if int(row_resize_bip["NumberOfTableResizeEvents"]) < 1:
            raise AssertionError(
                "Expected >= 1 GPU table resize event on Bipartite HologramWorld, "
                f"got {row_resize_bip['NumberOfTableResizeEvents']}"
            )

        # 7. Pure-device solver buffers + FindBestGraph spare-graph swaps +
        #    host coverage calculation under FastRange + literal key 0
        row_best_fr, _ = run_chm02(
            exe,
            path_12k_z,
            root / "out-bestgraph-fastrange",
            "Mulshrolate3RX",
            [
                "--UseFastRange",
                "--FindBestGraph",
                "--BestCoverageType=HighestNumberOfEmptyCacheLines",
                "--FixedAttempts=48",
                "--Rng=Philox43210",
                "--RngSeed=2026",
            ],
        )
        if int(row_best_fr["NumberOfSolutionsFound"]) < 2:
            raise AssertionError(
                "Expected multiple FastRange solutions under FindBestGraph, "
                f"got {row_best_fr['NumberOfSolutionsFound']}"
            )
        pht1_best = list((root / "out-bestgraph-fastrange").rglob("*.pht1"))
        if len(pht1_best) != 1:
            raise AssertionError(
                f"Expected 1 .pht1 for FindBestGraph FastRange, found {pht1_best}"
            )
        verify_fastrange_pht1_mulshrolate3rx(
            pht1_best[0], keys_12k_z, row_best_fr, assigned16=True
        )

        # 8. Production non-debug path (PH_DEBUG_CUDA_CHM02 unset, where host
        #    Order is not copied back from CuDeviceOrder) across FindBestGraph
        #    FastRange (.pht1 verified), V > 262,144 tail-launch (.pht1 verified),
        #    and automatic GPU table resize.
        row_prod_best, _ = run_chm02(
            exe,
            path_12k_z,
            root / "out-prod-bestgraph-fastrange",
            "Mulshrolate3RX",
            [
                "--UseFastRange",
                "--FindBestGraph",
                "--BestCoverageType=HighestNumberOfEmptyCacheLines",
                "--FixedAttempts=48",
                "--Rng=Philox43210",
                "--RngSeed=2026",
            ],
            require_debug_tokens=False,
        )
        pht1_prod_best = list((root / "out-prod-bestgraph-fastrange").rglob("*.pht1"))
        if len(pht1_prod_best) != 1:
            raise AssertionError(
                f"Expected 1 .pht1 for non-debug FindBestGraph, found {pht1_prod_best}"
            )
        verify_fastrange_pht1_mulshrolate3rx(
            pht1_prod_best[0], keys_12k_z, row_prod_best, assigned16=True
        )

        row_prod_tail32, _ = run_chm02(
            exe,
            path_140k_z,
            root / "out-prod-tail-launch-32",
            "Mulshrolate3RX",
            ["--UseFastRange"],
            extra_env={"PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": "1"},
            require_debug_tokens=False,
        )
        pht1_prod_tail = list((root / "out-prod-tail-launch-32").rglob("*.pht1"))
        if len(pht1_prod_tail) != 1:
            raise AssertionError(
                f"Expected 1 .pht1 for non-debug tail-launch, found {pht1_prod_tail}"
            )
        verify_fastrange_pht1_mulshrolate3rx(
            pht1_prod_tail[0], keys_140k_z, row_prod_tail32, assigned16=False
        )

        row_prod_resize, _ = run_chm02(
            exe,
            hologram_copy,
            root / "out-prod-resize",
            "MultiplyShiftR",
            [
                "--Rng=Philox43210",
                "--RngSeed=12345",
                "--AttemptsBeforeTableResize=8",
                "--MaxNumberOfTableResizes=4",
                "--NoFileIo",
            ],
            require_debug_tokens=False,
        )
        if int(row_prod_resize["NumberOfTableResizeEvents"]) < 1:
            raise AssertionError(
                "Expected >= 1 GPU resize event in production non-debug mode, "
                f"got {row_prod_resize['NumberOfTableResizeEvents']}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

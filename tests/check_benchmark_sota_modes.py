"""Verify deferred preset seed selection and 2026 SOTA benchmark CLI flags."""
import os
import re
import subprocess
import sys


EXE = sys.argv[1:]
ENV = dict(os.environ, PERFECT_HASH_ONLINE_MAX_CONCURRENCY="1")


def run(*arguments, expect_ok=True):
    cmd = [*EXE, *arguments]
    proc = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=90,
        env=ENV,
    )
    if expect_ok and proc.returncode != 0:
        raise AssertionError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}"
        )
    if not expect_ok and proc.returncode == 0:
        raise AssertionError(
            f"Expected command failure, got 0: {' '.join(cmd)}\n{proc.stdout}"
        )
    return proc.stdout


def main():
    fast = ("--iterations=1", "--loops=1", "--no-std-map-baselines")

    # 1. Default 32-bit preset seed works with --fixed-attempts=1.
    out32 = run("--preset=hologramworld-msr", "--fixed-attempts=1", *fast)
    if "0xd5557d96,0x37bc1058,0x1010" not in out32.lower():
        raise AssertionError(f"Expected 32-bit preset seed in output:\n{out32}")
    if "Assigned element bits:   32" not in out32:
        raise AssertionError(f"Expected 32-bit Assigned elements:\n{out32}")

    # 2. --allow-assigned16 selects the 16-bit HashKeys16 preset seed regardless
    #    of whether --allow-assigned16 precedes or follows --preset.
    for flag_order in (
        ("--preset=hologramworld-msr", "--allow-assigned16", "--fixed-attempts=1"),
        ("--allow-assigned16", "--preset=hologramworld-msr", "--fixed-attempts=1"),
    ):
        out16 = run(*flag_order, *fast)
        if "0x41ad0edf,0x5f8d672d,0xd09" not in out16.lower():
            raise AssertionError(
                f"Expected 16-bit preset seed for {flag_order}:\n{out16}"
            )
        if "Assigned element bits:   16" not in out16:
            raise AssertionError(
                f"Expected 16-bit Assigned elements for {flag_order}:\n{out16}"
            )

    # 3. Explicit --seed1/2/3 overrides preset seed selection.
    out_override = run(
        "--preset=hologramworld-msr",
        "--allow-assigned16",
        "--seed1=0x41AD0EDF",
        "--seed2=0x5F8D672D",
        "--seed3=0x0D09",
        "--fixed-attempts=1",
        *fast,
    )
    if "0x41ad0edf,0x5f8d672d,0xd09" not in out_override.lower():
        raise AssertionError(f"Explicit seed override lost:\n{out_override}")

    # 4. --preset=hologramworld-msr + --compare-backends-process + --allow-assigned16
    #    with --fixed-attempts=1 succeeds across isolated child processes.
    out_proc_preset = run(
        "--preset=hologramworld-msr",
        "--compare-backends-process",
        "--allow-assigned16",
        "--fixed-attempts=1",
        "--process-iterations=1",
        *fast,
    )
    if "0x41ad0edf,0x5f8d672d,0xd09" not in out_proc_preset.lower():
        raise AssertionError(
            f"Expected 16-bit preset seed in process comparison:\n{out_proc_preset}"
        )
    for backend in ("llvm", "rawdog"):
        if not re.search(rf"^{backend}\s+\d", out_proc_preset, re.MULTILINE):
            raise AssertionError(
                f"Missing {backend} row in process comparison:\n{out_proc_preset}"
            )

    # 5. Individual 2026 SOTA modes: --bipartite, --fast-range, --compact-pilot,
    #    --prefetch-batch, and --index-batch.
    out_bip = run("--keys=256", "--bipartite", "--allow-assigned16", *fast)
    if "Bipartite:  on" not in out_bip or "FastRange:  off" not in out_bip:
        raise AssertionError(f"Unexpected bipartite status:\n{out_bip}")

    out_fr = run("--keys=256", "--fast-range", "--allow-assigned16", *fast)
    if "Bipartite:  on" not in out_fr or "FastRange:  on" not in out_fr:
        raise AssertionError(f"Unexpected fast-range status:\n{out_fr}")

    out_pilot = run("--keys=256", "--compact-pilot", *fast)
    if "Compact Pilot: on" not in out_pilot or "Assigned element bits:   8" not in out_pilot:
        raise AssertionError(f"Unexpected compact-pilot output:\n{out_pilot}")

    out_prefetch_nojit = run("--keys=256", "--no-jit", "--prefetch-batch", *fast)
    if "Prefetch Batch: on" not in out_prefetch_nojit:
        raise AssertionError(f"Unexpected prefetch-batch output:\n{out_prefetch_nojit}")

    out_batch = run("--keys=256", "--fast-range", "--index-batch", "--index32x8", *fast)
    if "Index Batch: on" not in out_batch:
        raise AssertionError(f"Unexpected index-batch output:\n{out_batch}")

    out_pilot_batch = run(
        "--keys=256", "--compact-pilot", "--prefetch-batch", "--index-batch", *fast
    )
    if "Compact Pilot: on" not in out_pilot_batch:
        raise AssertionError(f"Unexpected compact-pilot batch output:\n{out_pilot_batch}")

    # Invalid combination is rejected cleanly.
    out_invalid = run("--keys=64", "--compact-pilot", "--fast-range", *fast, expect_ok=False)
    if "--compact-pilot cannot be combined" not in out_invalid:
        raise AssertionError(f"Expected conflict diagnostic:\n{out_invalid}")

    # 6. --compare-isa and --compare-backends-process across SOTA modes.
    # Standard And + --prefetch-batch + --index-batch exercises both llvm and rawdog.
    out_isa_batch = run(
        "--keys=256", "--compare-isa", "--prefetch-batch", "--index-batch", *fast
    )
    for backend in ("llvm", "rawdog"):
        if not re.search(
            rf"^{backend}\s+\w+\s+\w+\s+x1\s+\d", out_isa_batch, re.MULTILINE
        ):
            raise AssertionError(
                f"Missing {backend} scalar row in --compare-isa --index-batch:\n{out_isa_batch}"
            )

    out_proc_batch = run(
        "--keys=256",
        "--compare-backends-process",
        "--prefetch-batch",
        "--index-batch",
        "--process-iterations=1",
        *fast,
    )
    for backend in ("llvm", "rawdog"):
        if not re.search(rf"^{backend}\s+\d", out_proc_batch, re.MULTILINE):
            raise AssertionError(
                f"Missing {backend} row in --compare-backends-process --index-batch:\n{out_proc_batch}"
            )

    # Bipartite/FastRange and CompactPilot skip unsupported llvm cleanly and run rawdog.
    out_isa_fr = run(
        "--keys=256", "--compare-isa", "--fast-range", "--index-batch", *fast
    )
    if "Skipping unsupported llvm backend for requested table mode" not in out_isa_fr:
        raise AssertionError(f"Expected llvm skip notice for --fast-range:\n{out_isa_fr}")
    if not re.search(r"^rawdog\s+\w+\s+\w+\s+x1\s+\d", out_isa_fr, re.MULTILINE):
        raise AssertionError(
            f"Missing rawdog scalar row in --compare-isa --fast-range:\n{out_isa_fr}"
        )

    out_proc_fr = run(
        "--keys=256",
        "--compare-backends-process",
        "--fast-range",
        "--prefetch-batch",
        "--index-batch",
        "--process-iterations=1",
        *fast,
    )
    if "Skipping unsupported llvm backend for requested table mode" not in out_proc_fr:
        raise AssertionError(
            f"Expected llvm skip notice in --compare-backends-process --fast-range:\n{out_proc_fr}"
        )
    if not re.search(r"^rawdog\s+\d", out_proc_fr, re.MULTILINE):
        raise AssertionError(
            f"Missing rawdog row in --compare-backends-process --fast-range:\n{out_proc_fr}"
        )

    out_inproc_fr = run(
        "--keys=256", "--compare-backends", "--fast-range", "--index-batch", *fast
    )
    if "Skipping unsupported llvm backend for requested table mode" not in out_inproc_fr:
        raise AssertionError(
            f"Expected llvm skip notice in --compare-backends --fast-range:\n{out_inproc_fr}"
        )
    if not re.search(r"^rawdog\s+\d", out_inproc_fr, re.MULTILINE):
        raise AssertionError(
            f"Missing rawdog row in --compare-backends --fast-range:\n{out_inproc_fr}"
        )

    out_isa_pilot = run(
        "--keys=256", "--compare-isa", "--compact-pilot", "--index-batch", *fast
    )
    if "Skipping unsupported llvm backend for requested table mode" not in out_isa_pilot:
        raise AssertionError(f"Expected llvm skip notice for --compact-pilot:\n{out_isa_pilot}")
    if not re.search(r"^rawdog\s+\w+\s+\w+\s+x1\s+\d", out_isa_pilot, re.MULTILINE):
        raise AssertionError(
            f"Missing rawdog row in --compare-isa --compact-pilot:\n{out_isa_pilot}"
        )

    out_proc_pilot = run(
        "--keys=256",
        "--compare-backends-process",
        "--compact-pilot",
        "--prefetch-batch",
        "--process-iterations=1",
        *fast,
    )
    if "Skipping unsupported llvm backend for requested table mode" not in out_proc_pilot:
        raise AssertionError(
            f"Expected llvm skip notice in process compare:\n{out_proc_pilot}"
        )
    if not re.search(r"^rawdog\s+\d", out_proc_pilot, re.MULTILINE):
        raise AssertionError(
            f"Missing rawdog row in process compare --compact-pilot:\n{out_proc_pilot}"
        )


if __name__ == "__main__":
    main()

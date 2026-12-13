"""Verify deferred preset seed selection and 2026 SOTA benchmark CLI flags."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import struct
import subprocess
import sys
import tempfile

EXE = sys.argv[1:]
ENV = dict(os.environ, PERFECT_HASH_ONLINE_MAX_CONCURRENCY="1")
ENV.pop("PERFECT_HASH_KEEP_OS_QOS", None)
HAS_PROCESS_COMPARE = sys.platform != "win32"
SKIP_LLVM_NOTICE = "Skipping unsupported llvm backend for requested table mode"


def run(*arguments, expect_ok=True, env=None):
    cmd = [*EXE, *arguments]
    proc = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=90,
        env=ENV if env is None else env,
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

    # 3. Explicit --seed1/2/3 overrides preset seed selection (verified without
    #    --allow-assigned16 so the explicit tuple differs from the 32-bit preset
    #    default and genuinely discriminates override precedence).
    out_override = run(
        "--preset=hologramworld-msr",
        "--seed1=0x41AD0EDF",
        "--seed2=0x5F8D672D",
        "--seed3=0x0D09",
        "--fixed-attempts=1",
        *fast,
    )
    if "0x41ad0edf,0x5f8d672d,0xd09" not in out_override.lower():
        raise AssertionError(f"Explicit seed override lost:\n{out_override}")

    # 3b. Partial explicit seed overrides preserve unspecified preset slots.
    out_partial = run(
        "--preset=hologramworld-msr",
        "--seed3=0x1010",
        "--fixed-attempts=1",
        *fast,
    )
    if "0xd5557d96,0x37bc1058,0x1010" not in out_partial.lower():
        raise AssertionError(
            f"Partial --seed3 override dropped preset seeds:\n{out_partial}"
        )

    out_partial_bytes = run(
        "--preset=hologramworld-msr",
        "--allow-assigned16",
        "--seed3-byte1=0x09",
        "--fixed-attempts=1",
        *fast,
    )
    if "0x41ad0edf,0x5f8d672d,0xd09" not in out_partial_bytes.lower():
        raise AssertionError(
            f"Partial --seed3-byte1 override dropped preset seeds:\n{out_partial_bytes}"
        )

    # 4. --preset=hologramworld-msr + --compare-backends-process + --allow-assigned16
    #    with --fixed-attempts=1 succeeds across isolated child processes on POSIX.
    if HAS_PROCESS_COMPARE:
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
                f"Expected 16-bit preset seed in process compare:\n{out_proc_preset}"
            )
        for backend in ("llvm", "rawdog"):
            if not re.search(rf"^{backend}\s+\d", out_proc_preset, re.MULTILINE):
                raise AssertionError(
                    f"Missing {backend} row in process compare:\n{out_proc_preset}"
                )

    # 5. Individual 2026 SOTA modes: --bipartite, --fast-range, --compact-pilot,
    #    --prefetch-batch, and --index-batch.
    out_bip = run("--keys=256", "--bipartite", "--allow-assigned16", *fast)
    if "Bipartite:  on" not in out_bip or "FastRange:  off" not in out_bip:
        raise AssertionError(f"Unexpected bipartite status:\n{out_bip}")

    out_fr = run("--keys=256", "--fast-range", "--allow-assigned16", *fast)
    if "Bipartite:  on" not in out_fr or "FastRange:  on" not in out_fr:
        raise AssertionError(f"Unexpected fast-range status:\n{out_fr}")

    # Verify standalone --compact-pilot prints std::unordered_map and std::map
    # lookup baselines and omits fabricated JIT backend / JIT compile lines.
    out_pilot_baselines = run(
        "--keys=128", "--compact-pilot", "--iterations=1", "--loops=1"
    )
    if (
        "Compact Pilot: on" not in out_pilot_baselines
        or "Assigned element bits:   8" not in out_pilot_baselines
        or "Lookup avg (unordered_map):" not in out_pilot_baselines
        or "Lookup avg (map):" not in out_pilot_baselines
    ):
        raise AssertionError(
            "Missing baselines or status in compact-pilot output:\n"
            f"{out_pilot_baselines}"
        )
    if (
        "Active JIT backend:" in out_pilot_baselines
        or "JIT compile time:" in out_pilot_baselines
    ):
        raise AssertionError(
            "Unexpected JIT attribution in compact-pilot output:\n"
            f"{out_pilot_baselines}"
        )

    # Compact-pilot x2 works consistently even when --jit-backend=rawdog is set.
    out_pilot_x2 = run(
        "--keys=128", "--compact-pilot", "--index32x2", "--jit-backend=rawdog", *fast
    )
    if "Compact Pilot: on" not in out_pilot_x2:
        raise AssertionError(f"Expected compact-pilot x2 to succeed:\n{out_pilot_x2}")

    out_prefetch_nojit = run("--keys=256", "--no-jit", "--prefetch-batch", *fast)
    if "Prefetch Batch: on" not in out_prefetch_nojit:
        raise AssertionError(f"Unexpected prefetch-batch output:\n{out_prefetch_nojit}")

    # Host-independent --fast-range --index-batch (no hardcoded AVX2/NEON-x8 width).
    out_batch = run("--keys=256", "--fast-range", "--index-batch", *fast)
    if "Index Batch: on" not in out_batch:
        raise AssertionError(f"Unexpected index-batch output:\n{out_batch}")

    out_pilot_batch = run(
        "--keys=256", "--compact-pilot", "--prefetch-batch", "--index-batch", *fast
    )
    if "Compact Pilot: on" not in out_pilot_batch:
        raise AssertionError(
            f"Unexpected compact-pilot batch output:\n{out_pilot_batch}"
        )

    # Invalid combinations and unsupported CHM solver controls on --compact-pilot
    # are rejected cleanly.
    out_invalid = run(
        "--keys=64", "--compact-pilot", "--fast-range", *fast, expect_ok=False
    )
    if "--compact-pilot cannot be combined" not in out_invalid:
        raise AssertionError(f"Expected conflict diagnostic:\n{out_invalid}")

    for unsupported_flag in (
        "--hash=Mulshrolate2RX",
        "--graph-impl=2",
        "--fixed-attempts=1",
        "--max-solve-time=1",
        "--seed1=1",
        "--allow-assigned16",
    ):
        out_bad_pilot = run(
            "--keys=64", "--compact-pilot", unsupported_flag, *fast, expect_ok=False
        )
        if "--compact-pilot does not support" not in out_bad_pilot:
            raise AssertionError(
                f"Expected compact-pilot diagnostic for {unsupported_flag}:\n"
                f"{out_bad_pilot}"
            )

    # 6. --compare-isa, --compare-backends, and --compare-backends-process across
    #    SOTA modes.
    # 6a. Standard And + --index-batch (without --prefetch-batch) genuinely runs
    #     both llvm and rawdog JIT batch code.
    out_isa_batch = run("--keys=256", "--compare-isa", "--index-batch", *fast)
    for backend in ("llvm", "rawdog"):
        if not re.search(
            rf"^{backend}\s+\w+\s+\w+\s+x1\s+\d", out_isa_batch, re.MULTILINE
        ):
            raise AssertionError(
                f"Missing {backend} scalar row in --compare-isa --index-batch:\n"
                f"{out_isa_batch}"
            )

    # 6b. --prefetch-batch alone reports a single native prefetch baseline row
    #     without fabricating llvm/rawdog JIT rows; combining --prefetch-batch
    #     with --index-batch reports the native prefetch baseline plus genuine
    #     JIT --index-batch rows.
    out_isa_prefetch_only = run(
        "--keys=256", "--compare-isa", "--prefetch-batch", *fast
    )
    if not re.search(
        r"^native\s+prefetch\s+none\s+batch\s+\d",
        out_isa_prefetch_only,
        re.MULTILINE,
    ):
        raise AssertionError(
            "Missing native prefetch row in --compare-isa --prefetch-batch:\n"
            f"{out_isa_prefetch_only}"
        )
    if re.search(r"^(llvm|rawdog)\s+", out_isa_prefetch_only, re.MULTILINE):
        raise AssertionError(
            "Unexpected JIT rows in --compare-isa --prefetch-batch:\n"
            f"{out_isa_prefetch_only}"
        )

    out_isa_prefetch_vs_jit = run(
        "--keys=256", "--compare-isa", "--prefetch-batch", "--index-batch", *fast
    )
    for pattern in (
        r"^native\s+prefetch\s+none\s+batch\s+\d",
        r"^llvm\s+\w+\s+\w+\s+x1\s+\d",
        r"^rawdog\s+\w+\s+\w+\s+x1\s+\d",
    ):
        if not re.search(pattern, out_isa_prefetch_vs_jit, re.MULTILINE):
            raise AssertionError(
                f"Missing {pattern!r} in --compare-isa --prefetch-batch "
                f"--index-batch:\n{out_isa_prefetch_vs_jit}"
            )

    if HAS_PROCESS_COMPARE:
        out_proc_batch = run(
            "--keys=256",
            "--compare-backends-process",
            "--index-batch",
            "--process-iterations=1",
            *fast,
        )
        for backend in ("llvm", "rawdog"):
            if not re.search(rf"^{backend}\s+\d", out_proc_batch, re.MULTILINE):
                raise AssertionError(
                    f"Missing {backend} row in process --index-batch:\n"
                    f"{out_proc_batch}"
                )

    # 6c. Bipartite/FastRange skip unsupported llvm cleanly and run rawdog.
    out_isa_fr = run(
        "--keys=256", "--compare-isa", "--fast-range", "--index-batch", *fast
    )
    if SKIP_LLVM_NOTICE not in out_isa_fr:
        raise AssertionError(
            f"Expected llvm skip notice for --fast-range:\n{out_isa_fr}"
        )
    if not re.search(r"^rawdog\s+\w+\s+\w+\s+x1\s+\d", out_isa_fr, re.MULTILINE):
        raise AssertionError(
            f"Missing rawdog scalar row in --compare-isa --fast-range:\n{out_isa_fr}"
        )

    if HAS_PROCESS_COMPARE:
        out_proc_fr = run(
            "--keys=256",
            "--compare-backends-process",
            "--fast-range",
            "--prefetch-batch",
            "--index-batch",
            "--process-iterations=1",
            *fast,
        )
        if SKIP_LLVM_NOTICE not in out_proc_fr:
            raise AssertionError(
                f"Expected llvm skip notice in process --fast-range:\n{out_proc_fr}"
            )
        for row_label in ("native", "rawdog"):
            if not re.search(rf"^{row_label}\s+\d", out_proc_fr, re.MULTILINE):
                raise AssertionError(
                    f"Missing {row_label} row in process --fast-range:\n"
                    f"{out_proc_fr}"
                )

    out_inproc_fr = run(
        "--keys=256", "--compare-backends", "--fast-range", "--index-batch", *fast
    )
    if SKIP_LLVM_NOTICE not in out_inproc_fr:
        raise AssertionError(
            f"Expected llvm skip notice in --compare-backends:\n{out_inproc_fr}"
        )
    if not re.search(r"^rawdog\s+\d", out_inproc_fr, re.MULTILINE):
        raise AssertionError(
            f"Missing rawdog row in --compare-backends --fast-range:\n{out_inproc_fr}"
        )

    # 6d. CompactPilot compare modes report native C rows only (no fabricated
    #     rawdog AVX/AVX2/AVX-512 ISA rows).
    out_isa_pilot = run(
        "--keys=256", "--compare-isa", "--compact-pilot", "--index-batch", *fast
    )
    if not re.search(
        r"^native\s+batch\s+none\s+batch\s+\d", out_isa_pilot, re.MULTILINE
    ):
        raise AssertionError(
            f"Missing native batch row in --compare-isa:\n{out_isa_pilot}"
        )
    if re.search(r"^(llvm|rawdog)\s+", out_isa_pilot, re.MULTILINE):
        raise AssertionError(
            f"Unexpected JIT rows in --compare-isa --compact-pilot:\n{out_isa_pilot}"
        )

    if HAS_PROCESS_COMPARE:
        out_proc_pilot = run(
            "--keys=256",
            "--compare-backends-process",
            "--compact-pilot",
            "--prefetch-batch",
            "--process-iterations=1",
            *fast,
        )
        if not re.search(r"^native\s+\d", out_proc_pilot, re.MULTILINE):
            raise AssertionError(
                f"Missing native row in process --compact-pilot:\n{out_proc_pilot}"
            )
        if re.search(r"^(llvm|rawdog)\s+", out_proc_pilot, re.MULTILINE):
            raise AssertionError(
                f"Unexpected JIT row in process --compact-pilot:\n{out_proc_pilot}"
            )

    # 7. Execution-speed QoS & heterogeneous performance-core pinning flags.
    def parse_lookup_affinity(output: str) -> tuple[int, int]:
        m_lookup = re.search(
            r"^Lookup eligible CPUs:\s+(\d+)\s+\(cpu\s+(-?\d+)\)$",
            output,
            re.MULTILINE,
        )
        if not m_lookup:
            raise AssertionError(f"Missing lookup eligible CPU telemetry:\n{output}")
        return int(m_lookup.group(1)), int(m_lookup.group(2))

    def parse_solve_caller_affinity(output: str) -> int | None:
        m_solve = re.search(
            r"^Solve caller eligible CPUs:\s+(\d+)$", output, re.MULTILINE
        )
        return int(m_solve.group(1)) if m_solve else None

    def parse_linux_cpu_list_file(path: str) -> set[int] | None:
        try:
            with open(path, encoding="utf-8") as fh:
                line = fh.read().strip()
        except OSError:
            return None
        if not line:
            return None
        cpus: set[int] = set()
        for raw_tok in line.split(","):
            tok = raw_tok.strip()
            if not tok:
                continue
            if "-" in tok:
                lo_s, hi_s = tok.split("-", 1)
                lo_v = int(lo_s)
                hi_v = int(hi_s)
                if lo_v > hi_v:
                    return None
                cpus.update(range(lo_v, hi_v + 1))
            else:
                cpus.add(int(tok))
        return cpus if cpus else None

    def read_linux_sysfs_u64(path: str) -> int | None:
        try:
            with open(path, encoding="utf-8") as fh:
                parts = fh.read().strip().split()
                return int(parts[0]) if parts else None
        except (OSError, ValueError):
            return None

    def rank_linux_pcore_candidates(
        allowed_cpus: list[int],
    ) -> dict[int, tuple[int, int, int, int]] | None:
        if not allowed_cpus:
            return None
        core_cpus = parse_linux_cpu_list_file("/sys/devices/cpu_core/cpus")
        atom_cpus = parse_linux_cpu_list_file("/sys/devices/cpu_atom/cpus")
        lowpower_cpus = parse_linux_cpu_list_file("/sys/devices/cpu_lowpower/cpus")
        have_pmu = any(x is not None for x in (core_cpus, atom_cpus, lowpower_cpus))
        if not have_pmu:
            is_x86 = platform.machine().lower() in (
                "x86_64",
                "amd64",
                "i386",
                "i686",
            )
            max_cpuid_level: int | None = None
            try:
                with open("/proc/cpuinfo", encoding="utf-8") as fh:
                    for raw in fh:
                        if ":" not in raw:
                            continue
                        k, v = raw.split(":", 1)
                        key = k.strip()
                        if key in ("flags", "Features") and ("hybrid" in v.split()):
                            return None
                        if is_x86 and key == "cpuid level":
                            try:
                                lvl = int(v.strip())
                                max_cpuid_level = (
                                    lvl
                                    if max_cpuid_level is None
                                    else max(max_cpuid_level, lvl)
                                )
                            except ValueError:
                                return None
            except OSError:
                return None
            # Without sysfs PMU core lists, an x86 host supporting CPUID leaf
            # 0x1a (26) can still classify hybrid P/E cores directly via CPUID.
            if is_x86 and (max_cpuid_level is None or max_cpuid_level >= 0x1A):
                return None

        tiers: dict[int, int] = {}
        caps: dict[int, int | None] = {}
        freqs: dict[int, int | None] = {}
        cppcs: dict[int, int | None] = {}
        for cpu in allowed_cpus:
            if have_pmu:
                if core_cpus and cpu in core_cpus:
                    tiers[cpu] = 3
                elif atom_cpus and cpu in atom_cpus:
                    tiers[cpu] = 1
                elif lowpower_cpus and cpu in lowpower_cpus:
                    tiers[cpu] = 0
                else:
                    tiers[cpu] = 2
            else:
                tiers[cpu] = 0
            base = f"/sys/devices/system/cpu/cpu{cpu}"
            caps[cpu] = read_linux_sysfs_u64(f"{base}/cpu_capacity")
            freqs[cpu] = read_linux_sysfs_u64(f"{base}/cpufreq/cpuinfo_max_freq")
            cppcs[cpu] = read_linux_sysfs_u64(f"{base}/acpi_cppc/highest_perf")

        all_cap = all(v is not None for v in caps.values())
        all_freq = all(v is not None for v in freqs.values())
        all_cppc = all(v is not None for v in cppcs.values())
        return {
            cpu: (
                tiers[cpu],
                int(caps[cpu] or 0) if all_cap else 0,
                int(freqs[cpu] or 0) if all_freq else 0,
                int(cppcs[cpu] or 0) if all_cppc else 0,
            )
            for cpu in allowed_cpus
        }

    def compute_expected_linux_pcore(allowed_cpus: list[int]) -> int | None:
        if not allowed_cpus:
            return None
        if len(allowed_cpus) == 1:
            return allowed_cpus[0]
        ranks = rank_linux_pcore_candidates(allowed_cpus)
        if ranks is None:
            return None
        return max(allowed_cpus, key=lambda c: (*ranks[c], c))

    def read_linux_sysfs_str(path: str) -> str:
        try:
            with open(path, encoding="utf-8") as fh:
                line = fh.readline()
                return line.strip() if line else ""
        except OSError:
            return ""

    def linux_has_distinguishing_or_homogeneous_topology(
        allowed_cpus: list[int],
    ) -> bool:
        if len(allowed_cpus) <= 1:
            return True
        if any(
            parse_linux_cpu_list_file(p) is not None
            for p in (
                "/sys/devices/cpu_core/cpus",
                "/sys/devices/cpu_atom/cpus",
                "/sys/devices/cpu_lowpower/cpus",
            )
        ):
            return True

        caps = [
            read_linux_sysfs_u64(f"/sys/devices/system/cpu/cpu{c}/cpu_capacity")
            for c in allowed_cpus
        ]
        if all(v is not None for v in caps) and len(set(caps)) > 1:
            return True

        freqs = [
            read_linux_sysfs_u64(
                f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"
            )
            for c in allowed_cpus
        ]
        if all(v is not None for v in freqs) and len(set(freqs)) > 1:
            return True

        cppcs = [
            read_linux_sysfs_u64(
                f"/sys/devices/system/cpu/cpu{c}/acpi_cppc/highest_perf"
            )
            for c in allowed_cpus
        ]
        if all(v is not None for v in cppcs) and len(set(cppcs)) > 1:
            return True

        if read_linux_sysfs_str("/sys/devices/cpu_atom/cpus") or read_linux_sysfs_str(
            "/sys/devices/cpu_lowpower/cpus"
        ):
            return False

        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                lines = fh.readlines()
        except OSError:
            return False

        allowed_set = set(allowed_cpus)
        sig_by_cpu: dict[int, tuple[str, ...]] = {}
        cur_proc = -1
        fields: dict[str, str] = {}
        saw_hybrid = False

        def flush_stanza() -> bool:
            nonlocal cur_proc, fields, saw_hybrid
            if cur_proc in allowed_set:
                if saw_hybrid:
                    return False
                has_x86 = bool(fields.get("vendor_id") and fields.get("model"))
                has_arm = bool(fields.get("CPU implementer") and fields.get("CPU part"))
                has_rv = bool(fields.get("isa") or fields.get("uarch"))
                if not (has_x86 or has_arm or has_rv):
                    return False
                cbase = f"/sys/devices/system/cpu/cpu{cur_proc}/cache"
                sig_by_cpu[cur_proc] = (
                    fields.get("vendor_id", ""),
                    fields.get("cpu family", ""),
                    fields.get("model", ""),
                    fields.get("CPU implementer", ""),
                    fields.get("CPU architecture", ""),
                    fields.get("CPU variant", ""),
                    fields.get("CPU part", ""),
                    fields.get("isa", ""),
                    fields.get("uarch", ""),
                    read_linux_sysfs_str(f"{cbase}/index2/size"),
                    read_linux_sysfs_str(f"{cbase}/index3/size"),
                )
            cur_proc = -1
            fields = {}
            saw_hybrid = False
            return True

        for raw in lines:
            if not raw.strip():
                if not flush_stanza():
                    return False
                continue
            if ":" not in raw:
                continue
            k_raw, v_raw = raw.split(":", 1)
            k = k_raw.strip()
            v = v_raw.strip()
            if k == "processor":
                if cur_proc >= 0 and not flush_stanza():
                    return False
                try:
                    cur_proc = int(v)
                except ValueError:
                    cur_proc = -1
            elif k in ("flags", "Features"):
                if "hybrid" in v.split():
                    saw_hybrid = True
            else:
                fields[k] = v
        if not flush_stanza():
            return False
        if len(sig_by_cpu) != len(allowed_set):
            return False
        return len(set(sig_by_cpu.values())) == 1

    def query_windows_permitted_cpus() -> list[tuple[int, int, int, int, int]] | None:
        if sys.platform != "win32":
            return None
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_cpu_sets = getattr(kernel32, "GetSystemCpuSetInformation", None)
        if get_cpu_sets is None:
            return None

        cur_proc = ctypes.c_void_p(-1)
        cur_thread = ctypes.c_void_p(-2)
        ptr_bits = ctypes.sizeof(ctypes.c_size_t) * 8

        class GroupAffinity(ctypes.Structure):
            _fields_ = [
                ("Mask", ctypes.c_size_t),
                ("Group", ctypes.c_uint16),
                ("Reserved", ctypes.c_uint16 * 3),
            ]

        class ProcessorNumber(ctypes.Structure):
            _fields_ = [
                ("Group", ctypes.c_uint16),
                ("Number", ctypes.c_uint8),
                ("Reserved", ctypes.c_uint8),
            ]

        def query_u32_id_array(fn_name: str, handle: ctypes.c_void_p) -> list[int]:
            fn = getattr(kernel32, fn_name, None)
            if fn is None:
                return []
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            fn.restype = ctypes.c_int
            req = ctypes.c_uint32(0)
            ok = fn(handle, None, 0, ctypes.byref(req))
            if not ok and ctypes.get_last_error() != 122:
                return []
            if req.value == 0:
                return []
            arr = (ctypes.c_uint32 * req.value)()
            ret = ctypes.c_uint32(0)
            if not fn(handle, arr, req.value, ctypes.byref(ret)):
                return []
            return [int(arr[i]) for i in range(ret.value)]

        thread_sets = query_u32_id_array("GetThreadSelectedCpuSets", cur_thread)
        proc_sets = query_u32_id_array("GetProcessDefaultCpuSets", cur_proc)
        effective_sets = set(thread_sets if thread_sets else proc_sets)

        proc_groups: set[int] = set()
        get_proc_groups = getattr(kernel32, "GetProcessGroupAffinity", None)
        if get_proc_groups is not None:
            get_proc_groups.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_uint16),
            ]
            get_proc_groups.restype = ctypes.c_int
            gcount = ctypes.c_uint16(64)
            garr = (ctypes.c_uint16 * 64)()
            if get_proc_groups(cur_proc, ctypes.byref(gcount), garr):
                proc_groups = {int(garr[i]) for i in range(gcount.value)}

        caller_ga = GroupAffinity()
        has_caller_ga = False
        get_thread_ga = getattr(kernel32, "GetThreadGroupAffinity", None)
        if get_thread_ga is not None:
            get_thread_ga.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(GroupAffinity),
            ]
            get_thread_ga.restype = ctypes.c_int
            if get_thread_ga(cur_thread, ctypes.byref(caller_ga)) and caller_ga.Mask:
                has_caller_ga = True

        proc_mask = ctypes.c_size_t(0)
        sys_mask = ctypes.c_size_t(0)
        get_proc_aff = kernel32.GetProcessAffinityMask
        get_proc_aff.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        get_proc_aff.restype = ctypes.c_int
        has_proc_mask = bool(
            get_proc_aff(cur_proc, ctypes.byref(proc_mask), ctypes.byref(sys_mask))
        )
        single_group_proc_restricted = (
            has_proc_mask and proc_mask.value != 0 and proc_mask.value != sys_mask.value
        )

        get_cpu_sets.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        get_cpu_sets.restype = ctypes.c_int
        needed = ctypes.c_uint32(0)
        get_cpu_sets(None, 0, ctypes.byref(needed), cur_proc, 0)
        if needed.value == 0:
            return None
        buf = ctypes.create_string_buffer(needed.value)
        ret_bytes = ctypes.c_uint32(0)
        if not get_cpu_sets(buf, needed.value, ctypes.byref(ret_bytes), cur_proc, 0):
            return None
        raw = buf.raw[: ret_bytes.value]

        raw_entries: list[tuple[int, int, int, int, int, int, int]] = []
        full_group_masks: dict[int, int] = {}
        probe_other: tuple[int, int] | None = None
        off = 0
        flat_idx = 0
        while off + 32 <= len(raw):
            size, etype, eid, group = struct.unpack_from("<IIIH", raw, off)
            if size == 0 or off + size > len(raw):
                break
            if etype == 0:
                lp_idx, _core, _llc, _numa, eff, flags, sched = struct.unpack_from(
                    "<BBBBBBB", raw, off + 14
                )
                cur_flat = flat_idx
                flat_idx += 1
                raw_entries.append((cur_flat, eid, group, lp_idx, eff, flags, sched))
                if lp_idx < ptr_bits:
                    full_group_masks[group] = full_group_masks.get(group, 0) | (
                        1 << lp_idx
                    )
                    if (
                        has_caller_ga
                        and probe_other is None
                        and group != caller_ga.Group
                        and not ((flags & 0x2) != 0 and (flags & 0x4) == 0)
                        and (not effective_sets or eid in effective_sets)
                        and (not proc_groups or group in proc_groups)
                    ):
                        probe_other = (group, lp_idx)
            off += size

        caller_group_bound = False
        if has_caller_ga:
            fg_mask = full_group_masks.get(int(caller_ga.Group), 0)
            if fg_mask != 0 and (caller_ga.Mask & fg_mask) != fg_mask:
                caller_group_bound = True
            elif probe_other is not None:
                get_ideal = getattr(kernel32, "GetThreadIdealProcessorEx", None)
                set_ideal = getattr(kernel32, "SetThreadIdealProcessorEx", None)
                if get_ideal is not None:
                    get_ideal.argtypes = [
                        ctypes.c_void_p,
                        ctypes.POINTER(ProcessorNumber),
                    ]
                    get_ideal.restype = ctypes.c_int
                if set_ideal is not None:
                    set_ideal.argtypes = [
                        ctypes.c_void_p,
                        ctypes.POINTER(ProcessorNumber),
                        ctypes.POINTER(ProcessorNumber),
                    ]
                    set_ideal.restype = ctypes.c_int
                orig_ideal = ProcessorNumber()
                if (
                    get_ideal is None
                    or set_ideal is None
                    or not get_ideal(cur_thread, ctypes.byref(orig_ideal))
                ):
                    caller_group_bound = True
                elif orig_ideal.Group == caller_ga.Group:
                    probe_pn = ProcessorNumber(probe_other[0], probe_other[1], 0)
                    if set_ideal(cur_thread, ctypes.byref(probe_pn), None):
                        set_ideal(cur_thread, ctypes.byref(orig_ideal), None)
                    else:
                        caller_group_bound = True

        permitted: list[tuple[int, int, int, int, int]] = []
        for cur_flat, eid, group, lp_idx, eff, flags, sched in raw_entries:
            if lp_idx >= ptr_bits:
                continue
            if (flags & 0x2) != 0 and (flags & 0x4) == 0:
                continue
            if effective_sets and eid not in effective_sets:
                continue
            if proc_groups and group not in proc_groups:
                continue
            if caller_group_bound and (
                group != caller_ga.Group or (caller_ga.Mask & (1 << lp_idx)) == 0
            ):
                continue
            if single_group_proc_restricted:
                allowed_group = int(caller_ga.Group) if has_caller_ga else 0
                if group != allowed_group or (proc_mask.value & (1 << lp_idx)) == 0:
                    continue
            permitted.append((cur_flat, group, lp_idx, eff, sched))
        return permitted

    mt_env = dict(os.environ, PERFECT_HASH_ONLINE_MAX_CONCURRENCY="2")
    mt_env.pop("PERFECT_HASH_KEEP_OS_QOS", None)

    linux_caller_cpus = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    )
    linux_missing_topo_msg = (
        "Unable to determine performance core on Linux without "
        "core-type or frequency/capacity topology (use --pin-cpu=N)."
    )
    win_helper = (
        "import ctypes, subprocess, sys\n"
        "mask = int(sys.argv[1])\n"
        "k32 = ctypes.WinDLL('kernel32', use_last_error=True)\n"
        "k32.SetProcessAffinityMask.argtypes = ["
        "ctypes.c_void_p, ctypes.c_size_t]\n"
        "k32.SetProcessAffinityMask.restype = ctypes.c_int\n"
        "if not k32.SetProcessAffinityMask("
        "ctypes.c_void_p(-1), ctypes.c_size_t(mask)):\n"
        "    sys.exit(98)\n"
        "sys.exit(subprocess.call(sys.argv[2:]))\n"
    )
    win_permitted = query_windows_permitted_cpus() if sys.platform == "win32" else None

    pcore_proc = subprocess.run(
        [*EXE, "--keys=256", "--pin-pcore", *fast],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=60,
        env=ENV,
    )
    win_detected_pin_cpu = 0
    if pcore_proc.returncode == 0:
        if "Lookup avg (PerfectHash):" not in pcore_proc.stdout:
            raise AssertionError(
                f"Expected lookup output with --pin-pcore:\n{pcore_proc.stdout}"
            )
        if (
            sys.platform == "darwin"
            and "QOS_CLASS_USER_INTERACTIVE" not in pcore_proc.stdout
        ):
            raise AssertionError(
                "Expected macOS QoS scheduling hint telemetry for --pin-pcore:\n"
                f"{pcore_proc.stdout}"
            )
        if sys.platform.startswith("linux") or sys.platform == "win32":
            pcore_lookup_cpus, pcore_cpu = parse_lookup_affinity(pcore_proc.stdout)
            if pcore_lookup_cpus != 1 or pcore_cpu < 0:
                raise AssertionError(
                    "Expected 1-CPU pinned lookup worker for --pin-pcore:\n"
                    f"{pcore_proc.stdout}"
                )
            if linux_caller_cpus and pcore_cpu not in linux_caller_cpus:
                raise AssertionError(
                    f"--pin-pcore selected CPU {pcore_cpu} outside "
                    f"{linux_caller_cpus}"
                )
            if sys.platform.startswith("linux"):
                expected_linux_pcore = compute_expected_linux_pcore(linux_caller_cpus)
                if (
                    expected_linux_pcore is not None
                    and pcore_cpu != expected_linux_pcore
                ):
                    raise AssertionError(
                        f"--pin-pcore selected CPU {pcore_cpu}, expected "
                        f"independently ranked P-core {expected_linux_pcore} "
                        f"within {linux_caller_cpus}:\n{pcore_proc.stdout}"
                    )
                if len(linux_caller_cpus) >= 2:
                    excl_cpus = sorted(set(linux_caller_cpus) - {pcore_cpu})
                    excl_proc = subprocess.run(
                        [*EXE, "--keys=256", "--pin-pcore", *fast],
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        timeout=60,
                        env=ENV,
                        preexec_fn=lambda: os.sched_setaffinity(0, set(excl_cpus)),
                    )
                    if excl_proc.returncode == 0:
                        excl_lk, excl_cpu = parse_lookup_affinity(excl_proc.stdout)
                        if (
                            excl_lk != 1
                            or excl_cpu == pcore_cpu
                            or excl_cpu not in excl_cpus
                        ):
                            raise AssertionError(
                                "Fastest-core-excluded --pin-pcore picked invalid "
                                f"CPU ({excl_lk}, {excl_cpu}) outside {excl_cpus}:\n"
                                f"{excl_proc.stdout}"
                            )
                        expected_excl = compute_expected_linux_pcore(excl_cpus)
                        if expected_excl is not None and excl_cpu != expected_excl:
                            raise AssertionError(
                                "Fastest-core-excluded --pin-pcore selected CPU "
                                f"{excl_cpu}, expected {expected_excl} within "
                                f"{excl_cpus}:\n{excl_proc.stdout}"
                            )
                    elif (
                        len(excl_cpus) >= 2
                        and not linux_has_distinguishing_or_homogeneous_topology(
                            excl_cpus
                        )
                        and linux_missing_topo_msg in excl_proc.stdout
                    ):
                        pass
                    else:
                        raise AssertionError(
                            "Fastest-core-excluded --pin-pcore failed unexpectedly "
                            f"({excl_proc.returncode}):\n{excl_proc.stdout}"
                        )

                    full_excl_ranks = rank_linux_pcore_candidates(excl_cpus)
                    if full_excl_ranks is not None:
                        per_cpu_metrics: dict[
                            int, tuple[int, int | None, int | None, int | None]
                        ] = {}
                        for c_id in excl_cpus:
                            c_base = f"/sys/devices/system/cpu/cpu{c_id}"
                            per_cpu_metrics[c_id] = (
                                full_excl_ranks[c_id][0],
                                read_linux_sysfs_u64(f"{c_base}/cpu_capacity"),
                                read_linux_sysfs_u64(
                                    f"{c_base}/cpufreq/cpuinfo_max_freq"
                                ),
                                read_linux_sysfs_u64(
                                    f"{c_base}/acpi_cppc/highest_perf"
                                ),
                            )
                        mixed_pair: tuple[int, int] | None = None
                        for hi_c in excl_cpus:
                            t_h, cap_h, fr_h, cp_h = per_cpu_metrics[hi_c]
                            for lo_c in excl_cpus:
                                if lo_c <= hi_c:
                                    continue
                                t_l, cap_l, fr_l, cp_l = per_cpu_metrics[lo_c]
                                b_cap = cap_h is not None and cap_l is not None
                                b_fr = fr_h is not None and fr_l is not None
                                b_cp = cp_h is not None and cp_l is not None
                                rk_h = (
                                    t_h,
                                    int(cap_h or 0) if b_cap else 0,
                                    int(fr_h or 0) if b_fr else 0,
                                    int(cp_h or 0) if b_cp else 0,
                                )
                                rk_l = (
                                    t_l,
                                    int(cap_l or 0) if b_cap else 0,
                                    int(fr_l or 0) if b_fr else 0,
                                    int(cp_l or 0) if b_cp else 0,
                                )
                                if rk_h > rk_l:
                                    mixed_pair = (hi_c, lo_c)
                                    break
                            if mixed_pair is not None:
                                break
                        if mixed_pair is not None:
                            hi_cand, e_higher_idx = mixed_pair
                            pair_set = {hi_cand, e_higher_idx}
                            p_expected = compute_expected_linux_pcore(sorted(pair_set))
                            if p_expected is None:
                                raise AssertionError(
                                    f"Expected pair winner for {sorted(pair_set)}"
                                )
                            mix_proc = subprocess.run(
                                [*EXE, "--keys=256", "--pin-pcore", *fast],
                                text=True,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                timeout=60,
                                env=ENV,
                                preexec_fn=lambda: os.sched_setaffinity(0, pair_set),
                            )
                            if mix_proc.returncode != 0:
                                raise AssertionError(
                                    "Mixed-class Linux --pin-pcore failed "
                                    f"({mix_proc.returncode}):\n{mix_proc.stdout}"
                                )
                            mix_lk, mix_cpu = parse_lookup_affinity(mix_proc.stdout)
                            if mix_lk != 1 or mix_cpu != p_expected:
                                raise AssertionError(
                                    f"Mixed-class Linux --pin-pcore selected CPU "
                                    f"{mix_cpu} instead of P-core {p_expected} over "
                                    f"higher-index slower CPU {e_higher_idx}:\n"
                                    f"{mix_proc.stdout}"
                                )
            elif sys.platform == "win32":
                if win_permitted:
                    expected_win_best = max(
                        win_permitted, key=lambda e: (e[3], e[4], e[0])
                    )
                    if pcore_cpu != expected_win_best[0]:
                        raise AssertionError(
                            f"Windows --pin-pcore selected CPU {pcore_cpu}, "
                            f"expected independently ranked P-core "
                            f"{expected_win_best[0]} from {win_permitted}:\n"
                            f"{pcore_proc.stdout}"
                        )
                    win_groups = {e[1] for e in win_permitted}
                    if win_groups == {0} and len(win_permitted) >= 2:
                        excl_entries = [
                            e for e in win_permitted if e[0] != expected_win_best[0]
                        ]
                        expected_win_excl = max(
                            excl_entries, key=lambda e: (e[3], e[4], e[0])
                        )
                        win_mask_cases: list[tuple[int, int, str]] = [
                            (
                                sum(1 << e[2] for e in excl_entries),
                                expected_win_excl[0],
                                "fastest-core-excluded",
                            )
                        ]
                        win_mixed: tuple[int, int] | None = None
                        for p_e in excl_entries:
                            for lo_e in excl_entries:
                                if (p_e[3], p_e[4]) > (lo_e[3], lo_e[4]) and (
                                    lo_e[0] > p_e[0]
                                ):
                                    win_mixed = ((1 << p_e[2]) | (1 << lo_e[2]), p_e[0])
                                    break
                            if win_mixed is not None:
                                break
                        if win_mixed is None:
                            for p_e in excl_entries:
                                for lo_e in excl_entries:
                                    if (p_e[3], p_e[4]) > (lo_e[3], lo_e[4]):
                                        win_mixed = (
                                            (1 << p_e[2]) | (1 << lo_e[2]),
                                            p_e[0],
                                        )
                                        break
                                if win_mixed is not None:
                                    break
                        if win_mixed is not None:
                            win_mask_cases.append(
                                (
                                    win_mixed[0],
                                    win_mixed[1],
                                    "mixed-class-pcore-vs-ecore",
                                )
                            )
                        for mask_bits, exp_flat, label in win_mask_cases:
                            wsub = subprocess.run(
                                [
                                    sys.executable,
                                    "-c",
                                    win_helper,
                                    str(mask_bits),
                                    *EXE,
                                    "--keys=256",
                                    "--pin-pcore",
                                    *fast,
                                ],
                                text=True,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                timeout=60,
                                env=ENV,
                            )
                            if wsub.returncode != 0:
                                raise AssertionError(
                                    f"Windows {label} --pin-pcore failed "
                                    f"({wsub.returncode}, mask=0x{mask_bits:x}):\n"
                                    f"{wsub.stdout}"
                                )
                            w_lk, w_cpu = parse_lookup_affinity(wsub.stdout)
                            if w_lk != 1 or w_cpu != exp_flat:
                                raise AssertionError(
                                    f"Windows {label} --pin-pcore selected CPU "
                                    f"{w_cpu} (lk={w_lk}), expected {exp_flat} "
                                    f"(mask=0x{mask_bits:x}):\n{wsub.stdout}"
                                )
            win_detected_pin_cpu = pcore_cpu
    elif (
        sys.platform.startswith("linux")
        and len(linux_caller_cpus) >= 2
        and not linux_has_distinguishing_or_homogeneous_topology(linux_caller_cpus)
        and linux_missing_topo_msg in pcore_proc.stdout
    ):
        pass
    else:
        raise AssertionError(
            f"--pin-pcore failed unexpectedly ({pcore_proc.returncode}):\n"
            f"{pcore_proc.stdout}"
        )

    # Deterministic multi-threaded solve vs 1-CPU lookup affinity checks use an
    # explicitly permitted --pin-cpu on Linux/Windows (--pin-pcore on macOS).
    use_win_2cpu_mask = (
        sys.platform == "win32"
        and bool(win_permitted)
        and {e[1] for e in win_permitted} == {0}
        and len(win_permitted) >= 2
    )
    win_2cpu_mask = 0
    if sys.platform.startswith("linux"):
        explicit_cpu = linux_caller_cpus[-1]
        explicit_pin_flag = f"--pin-cpu={explicit_cpu}"
    elif sys.platform == "win32":
        if use_win_2cpu_mask and win_permitted:
            win_2cpu_mask = (1 << win_permitted[0][2]) | (1 << win_permitted[-1][2])
            explicit_cpu = win_permitted[-1][0]
        else:
            explicit_cpu = win_detected_pin_cpu
        explicit_pin_flag = f"--pin-cpu={explicit_cpu}"
    else:
        explicit_cpu = -1
        explicit_pin_flag = "--pin-pcore"

    out_pin_mt = run("--keys=1024", explicit_pin_flag, *fast, env=mt_env)
    if "Lookup avg (PerfectHash):" not in out_pin_mt:
        raise AssertionError(
            f"Expected lookup output for multi-threaded {explicit_pin_flag}:\n"
            f"{out_pin_mt}"
        )

    if sys.platform.startswith("linux") or sys.platform == "win32":
        lookup_cpus, pinned_cpu = parse_lookup_affinity(out_pin_mt)
        solve_caller_cpus = parse_solve_caller_affinity(out_pin_mt)
        if lookup_cpus != 1 or pinned_cpu != explicit_cpu:
            raise AssertionError(
                f"Expected 1-CPU lookup on cpu {explicit_cpu}, got "
                f"lookup_cpus={lookup_cpus}, pinned_cpu={pinned_cpu}:\n{out_pin_mt}"
            )
        if solve_caller_cpus is None or solve_caller_cpus < 1:
            raise AssertionError(
                "Expected positive solve_caller_cpus telemetry, got "
                f"{solve_caller_cpus}:\n{out_pin_mt}"
            )
        out_pin_pilot_inline = run(
            "--keys=1024", "--compact-pilot", explicit_pin_flag, *fast, env=mt_env
        )
        pilot_lk_cpus, pilot_lk_pin = parse_lookup_affinity(out_pin_pilot_inline)
        pilot_solve_cpus = parse_solve_caller_affinity(out_pin_pilot_inline)
        if pilot_lk_cpus != 1 or pilot_lk_pin != explicit_cpu or pilot_solve_cpus != 1:
            raise AssertionError(
                "Expected single-shard --compact-pilot solve & lookup on 1 pinned "
                f"CPU ({explicit_cpu}), got solve={pilot_solve_cpus}, "
                f"lookup=({pilot_lk_cpus}, {pilot_lk_pin}):\n{out_pin_pilot_inline}"
            )
        if sys.platform.startswith("linux") and len(linux_caller_cpus) >= 2:
            if solve_caller_cpus != len(linux_caller_cpus):
                raise AssertionError(
                    "Expected Linux solve-launch caller thread to retain all "
                    f"{len(linux_caller_cpus)} permitted CPUs, got "
                    f"{solve_caller_cpus}:\n{out_pin_mt}"
                )
            subset = {linux_caller_cpus[0], linux_caller_cpus[-1]}
            sub_proc = subprocess.run(
                [*EXE, "--keys=1024", explicit_pin_flag, *fast],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=60,
                env=mt_env,
                preexec_fn=lambda: os.sched_setaffinity(0, subset),
            )
            if sub_proc.returncode != 0:
                raise AssertionError(
                    f"2-CPU restricted {explicit_pin_flag} failed "
                    f"({sub_proc.returncode}):\n{sub_proc.stdout}"
                )
            sub_lookup, sub_cpu = parse_lookup_affinity(sub_proc.stdout)
            sub_solve_caller = parse_solve_caller_affinity(sub_proc.stdout)
            if sub_solve_caller != 2 or sub_lookup != 1 or sub_cpu != explicit_cpu:
                raise AssertionError(
                    "Expected 2-CPU solve-caller mask & 1-CPU lookup on cpu "
                    f"{explicit_cpu} within {sorted(subset)}, got "
                    f"solve_caller={sub_solve_caller}, lookup={sub_lookup}, "
                    f"cpu={sub_cpu}:\n{sub_proc.stdout}"
                )
        elif sys.platform == "win32" and win_permitted:
            if solve_caller_cpus != len(win_permitted):
                raise AssertionError(
                    "Expected Windows solve-launch caller thread to retain all "
                    f"{len(win_permitted)} permitted CPUs, got "
                    f"{solve_caller_cpus}:\n{out_pin_mt}"
                )
            if use_win_2cpu_mask:
                w2_proc = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        win_helper,
                        str(win_2cpu_mask),
                        *EXE,
                        "--keys=1024",
                        explicit_pin_flag,
                        *fast,
                    ],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=60,
                    env=mt_env,
                )
                if w2_proc.returncode != 0:
                    raise AssertionError(
                        f"Windows 2-CPU restricted {explicit_pin_flag} failed "
                        f"({w2_proc.returncode}, mask=0x{win_2cpu_mask:x}):\n"
                        f"{w2_proc.stdout}"
                    )
                w2_lookup, w2_cpu = parse_lookup_affinity(w2_proc.stdout)
                w2_solve = parse_solve_caller_affinity(w2_proc.stdout)
                if w2_solve != 2 or w2_lookup != 1 or w2_cpu != explicit_cpu:
                    raise AssertionError(
                        "Expected Windows 2-CPU solve-caller mask & 1-CPU lookup "
                        f"on cpu {explicit_cpu} (mask=0x{win_2cpu_mask:x}), got "
                        f"solve_caller={w2_solve}, lookup={w2_lookup}, "
                        f"cpu={w2_cpu}:\n{w2_proc.stdout}"
                    )

    out_keep_qos = run("--keys=256", "--keep-os-qos", *fast)
    if "Lookup avg (PerfectHash):" not in out_keep_qos:
        raise AssertionError(
            f"Expected lookup output with --keep-os-qos:\n{out_keep_qos}"
        )

    if sys.platform == "darwin":
        out_darwin_cpu = run("--keys=256", "--pin-cpu=0", *fast, expect_ok=False)
        if "not supported on macos" not in out_darwin_cpu.lower():
            raise AssertionError(
                f"Expected macOS --pin-cpu rejection:\n{out_darwin_cpu}"
            )
        out_darwin_conflict = run(
            "--keys=256", "--pin-pcore", "--keep-os-qos", *fast, expect_ok=False
        )
        if "cannot be combined" not in out_darwin_conflict.lower():
            raise AssertionError(
                "Expected macOS --pin-pcore + --keep-os-qos diagnostic:\n"
                f"{out_darwin_conflict}"
            )
        darwin_env_qos = dict(ENV, PERFECT_HASH_KEEP_OS_QOS="1")
        out_darwin_env_conflict = run(
            "--keys=256", "--pin-pcore", *fast, expect_ok=False, env=darwin_env_qos
        )
        if "cannot be combined" not in out_darwin_env_conflict.lower():
            raise AssertionError(
                "Expected macOS --pin-pcore + PERFECT_HASH_KEEP_OS_QOS diagnostic:\n"
                f"{out_darwin_env_conflict}"
            )

    if HAS_PROCESS_COMPARE:
        out_proc_pin = run(
            "--keys=256",
            "--compare-backends-process",
            explicit_pin_flag,
            "--process-iterations=1",
            *fast,
        )
        if not re.search(r"^rawdog\s+\d", out_proc_pin, re.MULTILINE):
            raise AssertionError(
                f"Missing rawdog row in process {explicit_pin_flag}:\n{out_proc_pin}"
            )

        out_proc_keep_qos = run(
            "--keys=256",
            "--compare-backends-process",
            "--keep-os-qos",
            "--process-iterations=1",
            *fast,
        )
        if not re.search(r"^rawdog\s+\d", out_proc_keep_qos, re.MULTILINE):
            raise AssertionError(
                f"Missing rawdog row in process --keep-os-qos:\n{out_proc_keep_qos}"
            )

    # Mutually exclusive --pin-pcore and --pin-cpu=0 must fail cleanly.
    out_conflict = run(
        "--keys=256", "--pin-pcore", "--pin-cpu=0", *fast, expect_ok=False
    )
    if "mutually exclusive" not in out_conflict.lower():
        raise AssertionError(
            "Expected mutual-exclusion diagnostic for --pin-pcore --pin-cpu=0:\n"
            f"{out_conflict}"
        )

    # Out-of-range --pin-cpu must fail cleanly.
    run("--keys=256", "--pin-cpu=999999", *fast, expect_ok=False)

    # When built with Google Benchmark enabled, verify pinned --gbench runs
    # unpinned threadpool/multi-threaded solves and restores 1-CPU lookup affinity.
    expect_gbench = os.environ.get("PERFECTHASH_TEST_EXPECT_GBENCH", "")
    gb_probe = subprocess.run(
        [*EXE, "--gbench", "--benchmark_list_tests=true"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
        env=mt_env,
    )
    if gb_probe.returncode != 0:
        disabled_msg = "Google Benchmark support was disabled at build time"
        if expect_gbench == "1" or disabled_msg not in gb_probe.stdout:
            raise AssertionError(
                f"Unexpected --gbench probe failure ({gb_probe.returncode}):\n"
                f"{gb_probe.stdout}"
            )
    else:
        if expect_gbench == "0":
            raise AssertionError(
                "Expected --gbench to be disabled at build time, "
                f"but probe succeeded:\n{gb_probe.stdout}"
            )
        with tempfile.TemporaryDirectory() as td:
            gb_json_path = os.path.join(td, "gbench_pin.json")
            expected_gbench_names = (
                "BM_Solve_ST/MSR/Uniform32/1000/1000/real_time",
                "BM_Solve_PilotMphf_ST/Uniform32/1000/1000/real_time",
                "BM_Solve_PilotMphf_MT/Uniform32/100000/100000/real_time",
                "BM_Solve_PilotMphf_MT/Uniform32/1000000/1000000/real_time",
                "BM_Solve_MT/MS4RX/Uniform32/1000/1000/real_time",
                "BM_Lookup_CRuntime_Scalar/MSR/1000/1000",
            )
            filter_re = "^(" + "|".join(expected_gbench_names) + ")$"
            use_linux_2cpu_gbench = (
                sys.platform.startswith("linux") and len(linux_caller_cpus) >= 2
            )
            gb_subset = (
                {linux_caller_cpus[0], linux_caller_cpus[-1]}
                if use_linux_2cpu_gbench
                else None
            )
            gb_cmd = [
                *EXE,
                "--gbench",
                explicit_pin_flag,
                f"--benchmark_filter={filter_re}",
                "--benchmark_min_time=0.02s",
                f"--benchmark_out={gb_json_path}",
                "--benchmark_out_format=json",
            ]
            gb_exec_cmd = (
                [sys.executable, "-c", win_helper, str(win_2cpu_mask), *gb_cmd]
                if use_win_2cpu_mask
                else gb_cmd
            )
            gb_run = subprocess.run(
                gb_exec_cmd,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=120,
                env=mt_env,
                preexec_fn=(
                    (lambda: os.sched_setaffinity(0, gb_subset))
                    if gb_subset is not None
                    else None
                ),
            )
            if gb_run.returncode != 0:
                raise AssertionError(
                    f"Pinned --gbench failed ({gb_run.returncode}): "
                    f"{' '.join(gb_cmd)}\n{gb_run.stdout}"
                )
            with open(gb_json_path, encoding="utf-8") as fh:
                gb_data = json.load(fh)
            by_name = {b.get("name"): b for b in gb_data.get("benchmarks", [])}
            for expected_name in expected_gbench_names:
                row = by_name.get(expected_name)
                if not row:
                    raise AssertionError(
                        f"Missing expected gbench row {expected_name!r} "
                        f"in {list(by_name)}"
                    )
                if row.get("error_occurred") or int(row.get("iterations", 0)) < 1:
                    raise AssertionError(
                        f"Failed or empty gbench row {expected_name!r}: {row}"
                    )
                if float(row.get("real_time", 0.0)) <= 0.0:
                    raise AssertionError(
                        f"Expected non-zero real_time for {expected_name!r}: {row}"
                    )
                if (
                    sys.platform != "win32" or not expected_name.endswith("/real_time")
                ) and float(row.get("cpu_time", 0.0)) <= 0.0:
                    raise AssertionError(
                        f"Expected non-zero cpu_time for {expected_name!r}: {row}"
                    )

            if sys.platform.startswith("linux") or sys.platform == "win32":
                lookup_row = by_name["BM_Lookup_CRuntime_Scalar/MSR/1000/1000"]
                lk_cpus = round(float(lookup_row.get("lookup_eligible_cpus", -1)))
                lk_pin = round(float(lookup_row.get("lookup_pinned_cpu", -1)))
                if lk_cpus != 1 or lk_pin != explicit_cpu:
                    raise AssertionError(
                        f"Expected gbench lookup pinned to cpu {explicit_cpu} "
                        f"(eligible=1), got {lookup_row}"
                    )
                for inline_pilot_name in (
                    "BM_Solve_PilotMphf_ST/Uniform32/1000/1000/real_time",
                    "BM_Solve_PilotMphf_MT/Uniform32/100000/100000/real_time",
                ):
                    pilot_inline_row = by_name[inline_pilot_name]
                    pilot_inline_cpus = round(
                        float(pilot_inline_row.get("solve_caller_eligible_cpus", -1))
                    )
                    if pilot_inline_cpus != 1:
                        raise AssertionError(
                            f"Expected inline {inline_pilot_name} "
                            f"solve_caller_eligible_cpus=1: {pilot_inline_row}"
                        )
                unpinned_solve_names = (
                    "BM_Solve_ST/MSR/Uniform32/1000/1000/real_time",
                    "BM_Solve_MT/MS4RX/Uniform32/1000/1000/real_time",
                    "BM_Solve_PilotMphf_MT/Uniform32/1000000/1000000/real_time",
                )
                if use_linux_2cpu_gbench or use_win_2cpu_mask:
                    for solve_name in unpinned_solve_names:
                        srow = by_name[solve_name]
                        scpus = round(float(srow.get("solve_caller_eligible_cpus", -1)))
                        if scpus != 2:
                            raise AssertionError(
                                f"Expected gbench {solve_name} "
                                "solve_caller_eligible_cpus=2 "
                                f"under 2-CPU mask, got {scpus}: {srow}"
                            )
                elif sys.platform == "win32" and win_permitted:
                    for solve_name in unpinned_solve_names:
                        srow = by_name[solve_name]
                        scpus = round(float(srow.get("solve_caller_eligible_cpus", -1)))
                        if scpus != len(win_permitted):
                            raise AssertionError(
                                f"Expected Windows gbench {solve_name} "
                                f"solve_caller_eligible_cpus={len(win_permitted)}, "
                                f"got {scpus}: {srow}"
                            )


if __name__ == "__main__":
    main()

"""Verify Chm02 CUDA Bipartite, FastRange, table resize, reload/Index, and peeling."""

from __future__ import annotations

import csv
import ctypes
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


class _Guid(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_uint8 * 8),
    ]


class _UnicodeString(ctypes.Structure):
    _fields_ = [
        ("Length", ctypes.c_uint16),
        ("MaximumLength", ctypes.c_uint16),
        ("Buffer", ctypes.c_wchar_p),
    ]


def _make_guid(
    d1: int, d2: int, d3: int, d4: tuple[int, int, int, int, int, int, int, int]
) -> _Guid:
    arr_type = ctypes.c_uint8 * 8
    return _Guid(d1, d2, d3, arr_type(*d4))


CLSID_PERFECT_HASH = _make_guid(
    0x402045FD, 0x72F4, 0x4A05, (0x90, 0x2E, 0xD2, 0x2B, 0x7C, 0x18, 0x77, 0xB4)
)
IID_PERFECT_HASH_ICLASSFACTORY = _make_guid(
    0x00000001, 0x0000, 0x0000, (0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46)
)
IID_PERFECT_HASH_TABLE = _make_guid(
    0xC265816F, 0xC6A9, 0x4B44, (0xBC, 0xEE, 0xEC, 0x5A, 0x12, 0xAB, 0xE1, 0xEF)
)


def find_perfecthash_shared_lib(exe_path: Path) -> Path:
    exe_dir = exe_path.resolve().parent
    if sys.platform == "win32":
        candidates = [
            exe_dir / "PerfectHash.dll",
            exe_dir.parent / "lib" / "PerfectHash.dll",
            exe_dir.parent.parent / "lib" / exe_dir.name / "PerfectHash.dll",
        ]
    elif sys.platform == "darwin":
        candidates = [
            exe_dir / "libPerfectHash.dylib",
            exe_dir.parent / "lib" / "libPerfectHash.dylib",
            exe_dir.parent.parent / "lib" / exe_dir.name / "libPerfectHash.dylib",
        ]
    else:
        candidates = [
            exe_dir / "libPerfectHash.so",
            exe_dir.parent / "lib" / "libPerfectHash.so",
            exe_dir.parent.parent / "lib" / exe_dir.name / "libPerfectHash.so",
        ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise AssertionError(
        f"Unable to locate PerfectHash shared library near {exe_path}; "
        f"checked {[str(c) for c in candidates]}"
    )


def verify_loaded_pht1_via_table_index(
    exe: str, pht1_path: Path, keys: list[int]
) -> None:
    """Reload saved Chm02 .pht1 via PerfectHashTableLoad and test Index()."""
    lib_path = find_perfecthash_shared_lib(Path(exe))
    try:
        lib = (
            ctypes.WinDLL(str(lib_path))
            if sys.platform == "win32"
            else ctypes.CDLL(str(lib_path))
        )
    except OSError as exc:
        # On Windows 11 ARM64 hosts running x64-emulated Python against a native
        # ARM64 PerfectHash.dll, WinError 193 prevents in-process ctypes loading
        # (covered natively by perfecthash.cuda.chm02.load-index-roundtrip).
        if sys.platform == "win32" and getattr(exc, "winerror", None) == 193:
            return
        raise
    fn_factory = ctypes.WINFUNCTYPE if sys.platform == "win32" else ctypes.CFUNCTYPE
    get_class_obj = getattr(lib, "PerfectHashDllGetClassObject", None)
    if get_class_obj is None:
        get_class_obj = lib.DllGetClassObject
    get_class_obj.argtypes = [
        ctypes.POINTER(_Guid),
        ctypes.POINTER(_Guid),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    get_class_obj.restype = ctypes.c_int32

    factory_ptr = ctypes.c_void_p()
    hr = get_class_obj(
        ctypes.byref(CLSID_PERFECT_HASH),
        ctypes.byref(IID_PERFECT_HASH_ICLASSFACTORY),
        ctypes.byref(factory_ptr),
    )
    if hr < 0 or not factory_ptr.value:
        raise AssertionError(f"DllGetClassObject failed: hr=0x{hr & 0xFFFFFFFF:08x}")

    factory_vtbl_ptr = ctypes.cast(
        factory_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))
    )[0]
    release_proto = fn_factory(ctypes.c_uint32, ctypes.c_void_p)
    create_instance_proto = fn_factory(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_Guid),
        ctypes.POINTER(ctypes.c_void_p),
    )

    factory_release = release_proto(factory_vtbl_ptr[2])
    factory_create = create_instance_proto(factory_vtbl_ptr[3])

    table_ptr = ctypes.c_void_p()
    try:
        hr = factory_create(
            factory_ptr,
            None,
            ctypes.byref(IID_PERFECT_HASH_TABLE),
            ctypes.byref(table_ptr),
        )
        if hr < 0 or not table_ptr.value:
            raise AssertionError(
                f"CreateInstance(IID_PERFECT_HASH_TABLE) failed: "
                f"hr=0x{hr & 0xFFFFFFFF:08x}"
            )

        table_vtbl_ptr = ctypes.cast(
            table_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))
        )[0]
        table_release = release_proto(table_vtbl_ptr[2])
        table_load_proto = fn_factory(
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_UnicodeString),
            ctypes.c_void_p,
        )
        table_index_proto = fn_factory(
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        )

        pht1_str = str(pht1_path.resolve())
        wchar_size = ctypes.sizeof(ctypes.c_wchar)
        ustr = _UnicodeString(
            Length=len(pht1_str) * wchar_size,
            MaximumLength=(len(pht1_str) + 1) * wchar_size,
            Buffer=pht1_str,
        )
        table_load = table_load_proto(table_vtbl_ptr[6])
        hr = table_load(table_ptr, None, ctypes.byref(ustr), None)
        if hr != 0:
            raise AssertionError(
                f"Table->Vtbl->Load({pht1_str}) failed: hr=0x{hr & 0xFFFFFFFF:08x}"
            )

        # Re-read Vtbl[13] AFTER Load(), since CompletePerfectHashTableInitialization
        # populates Vtbl->Index dynamically during Load!
        table_vtbl_after = ctypes.cast(
            table_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))
        )[0]
        if not table_vtbl_after[13]:
            raise AssertionError("Table->Vtbl->Index is NULL after Load()")
        table_index = table_index_proto(table_vtbl_after[13])

        out_idx = ctypes.c_uint32()
        n_keys = len(keys)
        seen = bytearray(n_keys)
        # Verify order-preserving bijective indices across sampled + boundary keys
        # (and full sweep when n_keys <= 40,000).
        indices_to_check = (
            range(n_keys)
            if n_keys <= 40000
            else [
                *range(512),
                *range(512, n_keys - 512, 17),
                *range(n_keys - 512, n_keys),
            ]
        )
        for expected_idx in indices_to_check:
            key = keys[expected_idx]
            hr = table_index(table_ptr, key, ctypes.byref(out_idx))
            if hr != 0:
                raise AssertionError(
                    f"Loaded Table->Index(0x{key:08x}) failed: "
                    f"hr=0x{hr & 0xFFFFFFFF:08x}"
                )
            got = out_idx.value
            if got >= n_keys:
                raise AssertionError(
                    f"Loaded Table->Index(0x{key:08x}) out of range: {got} >= {n_keys}"
                )
            if seen[got]:
                raise AssertionError(
                    f"Loaded Table->Index collision at index {got} for key 0x{key:08x}"
                )
            seen[got] = 1
            if got != expected_idx:
                raise AssertionError(
                    f"Loaded Table->Index mismatch at key[{expected_idx}]=0x{key:08x}: "
                    f"got {got}, expected {expected_idx}"
                )
    finally:
        if table_ptr.value:
            table_release(table_ptr)
        factory_release(factory_ptr)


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


def verify_fastrange_pht1(
    pht1_path: Path,
    keys: list[int],
    row: dict[str, str],
    *,
    assigned16: bool,
    expect_normalized_seeds: bool = True,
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
    info = Path(str(pht1_path) + ":Info").read_bytes()
    flags, = struct.unpack_from("<I", info, 12)
    bank2, bank1 = struct.unpack_from("<I12xI", info, 80)
    if bank1 + bank2 != num_elements or bool(flags & 32) != (bank1 != bank2):
        raise AssertionError(f"Inconsistent FastRange banks {bank1=} {bank2=}")
    hash_type = row["HashFunction"]
    is_five_seed = hash_type in ("Mulshrolate4RX", "MultiplyXorShiftMultiplyRX")
    seed1 = int(row["Seed1"], 0)
    seed2 = int(row["Seed2"], 0)
    seed3 = int(row["Seed3"], 0)
    seed4 = int(row["Seed4"], 0) if is_five_seed else 1
    seed5 = int(row["Seed5"], 0) if is_five_seed else 1
    s3_b2 = (seed3 >> 8) & 0x1F
    s3_b3 = (seed3 >> 16) & 0x1F
    if expect_normalized_seeds and (
        (seed1 & 1) == 0
        or (seed2 & 1) == 0
        or (is_five_seed and ((seed4 & 1) == 0 or (seed5 & 1) == 0))
        or s3_b2 == 0
        or s3_b3 == 0
    ):
        raise AssertionError(
            f"Expected default odd/non-zero seeds in Chm02 ({hash_type}), got "
            f"seed1=0x{seed1:08x} seed2=0x{seed2:08x} seed3=0x{seed3:08x} "
            f"seed4=0x{seed4:08x} seed5=0x{seed5:08x}"
        )
    index_mask = 0xFFFF if assigned16 else 0xFFFFFFFF

    for expected_idx, key in enumerate(keys):
        if hash_type == "MultiplyShiftR":
            u1 = rotr32(key * seed1, seed3 & 31)
            u2 = rotr32(key * seed2, s3_b2)
        elif hash_type == "MultiplyShiftRX":
            u1, u2 = key * seed1, key * seed2
        elif hash_type == "Mulshrolate2RX":
            u1 = rotr32(key * seed1, s3_b2)
            u2 = rotr32(key * seed2, s3_b3)
        elif hash_type == "Mulshrolate4RX":
            u1 = (rotr32((key * seed1) & 0xFFFFFFFF, s3_b2) * seed4) & 0xFFFFFFFF
            u2 = (rotr32((key * seed2) & 0xFFFFFFFF, s3_b3) * seed5) & 0xFFFFFFFF
        elif hash_type == "XorShiftMultiplyRX":
            u1 = ((key ^ (key >> s3_b2)) * seed1) & 0xFFFFFFFF
            u2 = ((key ^ (key >> s3_b3)) * seed2) & 0xFFFFFFFF
        elif hash_type == "MultiplyXorShiftMultiplyRX":
            p1 = (key * seed1) & 0xFFFFFFFF
            p2 = (key * seed2) & 0xFFFFFFFF
            u1 = ((p1 ^ (p1 >> s3_b2)) * seed4) & 0xFFFFFFFF
            u2 = ((p2 ^ (p2 >> s3_b3)) * seed5) & 0xFFFFFFFF
        else:
            raise AssertionError(f"Unsupported hash_type in verifier: {hash_type}")
        v1 = fastrange32(u1, bank1)
        v2 = bank1 + fastrange32(u2, bank2)
        got = (table[v1] + table[v2]) & index_mask
        if got != expected_idx:
            raise AssertionError(
                f"FastRange .pht1 mismatch ({hash_type}) at "
                f"key[{expected_idx}]=0x{key:08x}: got {got}, expected {expected_idx}"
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
    expected_result: str = "S_OK",
    workers: int = 1,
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
        str(workers),
        f"--CuConcurrency={workers}",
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
    if expected_result == "S_OK" and res.returncode != 0:
        raise AssertionError(
            f"Chm02 failed (exit {res.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{res.stdout[-2000:]}\nstderr:\n{res.stderr[-3000:]}"
        )
    if require_debug_tokens and expected_result == "S_OK":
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
    if row["TableCreateResult"] != expected_result:
        raise AssertionError(
            f"Expected {expected_result}, got {row['TableCreateResult']}\n"
            f"cmd: {' '.join(cmd)}\nstderr:\n{res.stderr[-2000:]}"
        )
    bad_gpu_cpu = row.get("GpuAddKeysSuccessButCpuAddKeysFailures", "0")
    if int(bad_gpu_cpu) != 0:
        raise AssertionError(
            "GPU and CPU hash functions diverged: "
            f"GpuAddKeysSuccessButCpuAddKeysFailures={bad_gpu_cpu}"
        )
    return row, res.stderr


def check_implicit_zero_split(exe: str, root: Path) -> None:
    # Zero needs disjoint vertex ranges. These inputs must select them
    # without an explicit layout flag and keep sorted, zero-extended keys.
    for width in (1, 2, 4):
        if width == 4:
            path = root / "Zero.txt"
            keys = make_sorted_keys(257, include_zero=True)
            path.write_text("".join(f"0x{key:X}\n" for key in reversed(keys)))
            flags = []
        else:
            path = root / f"Zero{width}.keys"
            keys = [*range(128), (1 << (8 * width)) - 1]
            fmt = "B" if width == 1 else "H"
            path.write_bytes(struct.pack(f"<{len(keys)}{fmt}", *keys))
            flags = [f"--KeySizeInBytes={width}"]
        out = root / f"out-zero-{width}"
        run_chm02(exe, path, out, "MultiplyShiftRX", ["--BinaryOnly", *flags])
        table, = out.glob("*/*.pht1")
        verify_loaded_pht1_via_table_index(exe, table, keys)


def check_unbounded_pinned_search(exe: str, root: Path) -> None:
    # With two reachable vertices and three edges the classic graph
    # cannot peel. Zero disables the only remaining stopping condition.
    path = root / "Pinned.txt"
    path.write_text("1\n2\n3\n")
    out = root / "unbounded"
    out.mkdir()
    cmd = [
        exe, str(path), str(out), "Chm02", "MultiplyShiftRX", "And", "1",
        "--GraphImpl=1", "--Seeds=1,0,31", "--CuConcurrency=1",
        "--AttemptsBeforeTableResize=0", "--NoFileIo", "--Quiet",
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    expected = 0xE0040360 if sys.platform == "win32" else 0x60
    if result.returncode != expected:
        raise AssertionError(f"{cmd} returned {result.returncode:#x}")

    # A fixed limit still permits one draw without a resize threshold.
    bounded = root / "bounded"
    bounded.mkdir()
    cmd[2] = str(bounded)
    subprocess.run([*cmd, "--FixedAttempts=1"], capture_output=True,
                   timeout=30, check=True)
    row = read_single_csv_row(bounded)
    if (int(row["Attempts"]) != 1 or int(row["NumberOfTableResizeEvents"]) or
            row["TableCreateResult"] !=
            "PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION"):
        raise AssertionError(f"Unexpected fixed search result: {row}")

    # Preserve resize exhaustion before the first solution. Explicit
    # solve-wide limits take priority. After a win, identical graphs
    # cannot improve the coverage a second time.
    for name, shift, resizes, flags, expected, status in (
        ("resize", 0, 0, [], 0x60040082,
         "PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED"),
        ("attempts", 0, 0, ["--MaxAttempts=4096"], 0x60040081,
         "PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION"),
        ("tied", 22, 2, ["--UseBipartiteGraph", "--AttemptsBeforeTableResize=4"],
         0, "S_OK"),
    ):
        path.write_text("".join(f"{key << shift}\n" for key in range(1, 513)))
        out = root / f"pinned-{name}"
        out.mkdir()
        cmd = [
            exe, str(path), str(out), "Chm02", "MultiplyShiftRX", "And", "1",
            "--CuConcurrency=1", "--NoFileIo", "--Quiet", "--Seeds=1,1",
            "--FindBestGraph", "--BestCoverageAttempts=2",
            "--BestCoverageType=HighestNumberOfEmptyCacheLines",
            f"--MaxNumberOfTableResizes={resizes}", *flags,
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        code = expected if sys.platform == "win32" else expected & 0xff
        row = read_single_csv_row(out)
        if (result.returncode != code or row["TableCreateResult"] != status or
                int(row["NumberOfTableResizeEvents"]) != int(status == "S_OK") or
                int(row["Attempts"]) != 4096):
            raise AssertionError(f"{cmd} returned {result.returncode:#x}: {row}")


def check_projected_attempt_cap(exe: str, root: Path) -> None:
    # The first key loops at 16 vertices, but not at 32. Chm02 checks
    # the solve-wide attempt cap before resizing, so it must split now.
    pair = root / "Capped.8.keys"
    pair.write_bytes(struct.pack("<QQ", 0xffffffff00000001, 0xffffffff00000002))
    # The second multiplier pair first peels at 64 vertices. Each
    # growth consumes 16 attempts, leaving one for that graph at 33.
    for cap, multiplier, expected in (
        (16, 0x48000007, (0, 16)),
        (32, 0x44000007, (0, 16)),
        (33, 0x44000007, (2, 64)),
    ):
        row, _ = run_chm02(
            exe,
            pair,
            root / f"out-projected-cap-{cap}",
            "MultiplyShiftRX",
            [
                "--NoFileIo", "--KeySizeInBytes=8", f"--FixedAttempts={cap}",
                "--AttemptsBeforeTableResize=16", "--MaxNumberOfTableResizes=2",
                f"--Seeds=1073741826,{multiplier}",
            ],
            require_debug_tokens=False,
        )
        observed = (int(row["NumberOfTableResizeEvents"]),
                    int(row["NumberOfVertices"]))
        if observed != expected:
            raise AssertionError(f"Cap {cap} expected {expected}, got {observed}")


def check_philox_offset(exe: str, root: Path) -> None:
    # Start on the last word of a Philox block. The next seeds span
    # the boundary. Check both production screening and scalar replay.
    keys = make_sorted_keys(4096, include_zero=False)
    path = root / "Offset.keys"
    write_keys(path, keys)
    env = {"PH_VERIFY_CUDA_BATCH": "1"}
    if sys.platform.startswith("linux"):
        # Device Philox must work without the host cuRAND shared library.
        # An invalid ELF header stops the loader finding a system copy.
        (root / "libcurand.so.10").write_bytes(b"invalid")
        search = [str(root)]
        if os.environ.get("LD_LIBRARY_PATH"):
            search.append(os.environ["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(search)
    for debug in (False, True):
        out = root / f"offset-{debug}"
        row, _ = run_chm02(
            exe, path, out, "Mulshrolate2RX",
            ["--BinaryOnly", "--UseFastRange", "--Rng=Philox43210",
             "--RngSeed=12391", "--RngSubsequence=10", "--RngOffset=3",
             "--AttemptsBeforeTableResize=128",
             "--SkipMemoryCoverageInFirstGraphWinsMode"],
            require_debug_tokens=debug,
            extra_env=env,
        )
        fields = ("Attempts", "Seed1", "Seed2", "Seed3")
        winner = tuple(int(row[field]) for field in fields)
        if winner != (11, 252922169, 1824124225, 136188928):
            raise AssertionError(f"Unexpected Philox winner {debug=} {winner=}")
        table, = out.glob("*/*.pht1")
        verify_loaded_pht1_via_table_index(exe, table, keys)


def check_shard_output(exe: str, root: Path) -> None:
    # Use the raw winner from CheckAttemptShard. A concurrent creator may
    # have opened the shared size file without extending it yet.
    keys = [
        1 + i * 4 + ((((i ^ (i >> 7)) * 0x9E3779B9) & 0xFFFFFFFF) >> 30)
        for i in range(3008)
    ]
    path = root / "Shard.keys"
    write_keys(path, keys)
    sidecar = Path(f"{path}:Chm02_Mulshrolate2RX_And.TableSize")
    sidecar.write_bytes(b"")
    # Force scalar comparisons with two configured GPU solvers. Only
    # one may reserve attempts, including the winning ninth draw.
    out = root / "shard"
    row, _ = run_chm02(
        exe, path, out, "Mulshrolate2RX",
        ["--BinaryOnly", "--UseFastRange", "--Rng=Philox43210",
         "--RngSeed=0x3039", "--RngSubsequence=0x728", "--CuAttemptShard=3,8",
         "--AttemptsBeforeTableResize=9", "--MaxNumberOfTableResizes=0",
         "--SkipMemoryCoverageInFirstGraphWinsMode", "--CuDevices=0,0",
         "--CompareGpuAndCpuGraphs"],
        require_debug_tokens=False,
        workers=2,
    )
    if int(row["GpuAndCpuAddKeysSuccess"]) != 9:
        raise AssertionError("Expected nine scalar shard comparisons")
    winner = int(row["RngWinningSubsequence"], 0)
    if sidecar.read_bytes() or int(row["Attempts"]) != 9 or winner != 1900:
        raise AssertionError("Shard changed the size file or the winning draw")
    table, = out.glob("*/*.pht1")
    verify_loaded_pht1_via_table_index(exe, table, keys)


def check_high_degree_scalar(exe: str, root: Path) -> None:
    # Check scalar failure accounting on the high-degree fixture replayed
    # with batch validation in CudaSolveFailureTest.c.
    path = root / "HighDegree.keys"
    write_keys(path, list(range(4096)))
    row, _ = run_chm02(
        exe, path, root / "high-degree", "MultiplyXorShiftMultiplyRX",
        ["--UseFastRange", "--NoFileIo", "--FixedAttempts=68",
         "--AttemptsBeforeTableResize=68", "--MaxNumberOfTableResizes=0",
         "--Rng=Philox43210", "--RngSeed=2315137215790911525",
         "--RngSubsequence=2552"],
        require_debug_tokens=False,
        extra_env={"PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": "1"},
    )
    fields = ("Attempts", "NumberOfSolutionsFound", "CyclicGraphFailures",
              "WarpVertexCollisionFailures", "NumberOfTableResizeEvents")
    counts = tuple(int(row[field]) for field in fields)
    if counts != (68, 27, 40, 1, 0):
        raise AssertionError(f"Unexpected high-degree results {counts=}")


def check_failed_rebuild(exe: str, root: Path, fault_exe: str | None = None) -> None:
    # Preparing the smaller replacement used to truncate a published table
    # before the solver knew whether it could commit the new files.
    keys = make_sorted_keys(4096, include_zero=False)
    path = root / "Rebuild.keys"
    write_keys(path, keys)
    out = root / "rebuild"
    run_chm02(
        exe, path, out, "MultiplyShiftR",
        ["--DoNotTryUseHash16Impl", "--Rng=Philox43210", "--RngSeed=13"],
        require_debug_tokens=False,
    )
    table, = out.glob("*/*.pht1")
    info = Path(f"{table}:Info")

    def saved_files():
        # Include the Windows metadata stream and shared project headers.
        shared = ("CompiledPerfectHash.h", "CompiledPerfectHashMacroGlue.h",
                  "CompiledPerfectHash.props", "no_sal2.h")
        return (table.read_bytes(), info.read_bytes(),
                *((out / name).read_bytes() for name in shared))

    original = saved_files()
    for name in ("CMakeLists.txt", "Cargo.toml", f"test_{table.stem}_python.py"):
        if table.stem.encode() not in (table.parent / name).read_bytes():
            raise AssertionError(f"Missing published table name in {name}")

    report, = out.glob("*.csv")
    report.unlink()
    run_chm02(
        exe, path, out, "MultiplyShiftR",
        ["--Seeds=1,1,0x1010", "--FixedAttempts=1"],
        require_debug_tokens=False,
        expected_result="PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION",
    )
    if saved_files() != original:
        raise AssertionError("Failed rebuild damaged the previous project")
    if any(out.glob("PhStage_*")):
        raise AssertionError("Failed rebuild left staged files")

    if fault_exe:
        # A hard error exits before writing a CSV row. Check the CLI
        # status and require injection between verification and file I/O.
        result = subprocess.run(
            [fault_exe, path, out, "Chm02", "MultiplyShiftR", "And", "1",
             "--CuConcurrency=1", "--Rng=Philox43210", "--RngSeed=13",
             "--DisableCsvOutputFile"],
            capture_output=True, text=True, timeout=30,
        )
        if (result.returncode != (0xE0040398 & 0xFF)
                or "0xe0040398" not in result.stderr.lower()
                or "PH_TEST_RELEASE_AFTER_VERIFY" not in result.stderr):
            raise AssertionError(f"Expected post-verify release failure: {result.stderr}")
        if saved_files() != original or any(out.glob("PhStage_*")):
            raise AssertionError("Failed teardown published or left staged files")
    verify_loaded_pht1_via_table_index(exe, table, keys)

    if os.name == "posix":
        # A successful full rebuild must retain the private directory.
        table.parent.chmod(0o700)
        previous = table.parent.stat()
        report.unlink()
        run_chm02(
            exe, path, out, "MultiplyShiftR",
            ["--Rng=Philox43210", "--RngSeed=13"],
            require_debug_tokens=False,
        )
        current = table.parent.stat()
        if not os.path.samestat(previous, current) or current.st_mode & 0o077:
            raise AssertionError("Rebuild replaced or opened up a private project")
        verify_loaded_pht1_via_table_index(exe, table, keys)

    # A resize that changes the project name publishes by directory
    # rename. Rebuilding must archive the previous project intact.
    named = root / "named"
    flags = [
        "--UseFastRange", "--AttemptsBeforeTableResize=1",
        "--MaxNumberOfTableResizes=9", "--Rng=Philox43210",
        "--RngSeed=12391", "--RngSubsequence=22",
        "--IncludeNumberOfTableResizeEventsInOutputPath",
        "--IncludeNumberOfTableElementsInOutputPath",
    ]
    for index in range(2):
        row, _ = run_chm02(
            exe, path, named, "Mulshrolate2RX", flags,
            require_debug_tokens=False,
        )
        if not int(row["NumberOfTableResizeEvents"]):
            raise AssertionError("Expected a name-changing resize")
        binary, = named.glob("*/*.pht1")
        cmake = (binary.parent / "CMakeLists.txt").read_bytes()
        if binary.stem.encode() not in cmake or b"PhStage_" in cmake:
            raise AssertionError("Missing final project name")
        verify_loaded_pht1_via_table_index(exe, binary, keys)
        if index == 0:
            previous = binary.read_bytes(), Path(f"{binary}:Info").read_bytes()
            next(named.glob("*.csv")).unlink()

            # Publication must fail without consuming the destination or
            # leaving another full project on disk with every retry.
            blocker = named / "old"
            blocker.write_bytes(b"blocked")
            for _ in range(2):
                failed = subprocess.run(
                    [exe, path, named, "Chm02", "Mulshrolate2RX", "And", "1",
                     "--CuConcurrency=1", "--DisableCsvOutputFile", *flags],
                    capture_output=True, timeout=30,
                )
                status = 0xe0040224 if os.name == "nt" else 0x24
                if (failed.returncode != status or
                        blocker.read_bytes() != b"blocked"):
                    raise AssertionError("Expected archive failure")
                info = Path(f"{binary}:Info")
                current = binary.read_bytes(), info.read_bytes()
                if current != previous or len(list(named.glob("*/*.pht1"))) > 2:
                    raise AssertionError("Archive lost or leaked tables")
            blocker.unlink()
    prior, = (named / "old").glob("*/*.pht1")
    if (prior.read_bytes(), Path(f"{prior}:Info").read_bytes()) != previous:
        raise AssertionError("Rebuild changed the archived table")
    verify_loaded_pht1_via_table_index(exe, prior, keys)


def check_warp_collisions(exe: str, root: Path) -> None:
    # With both multipliers set to one, FastRange maps evenly spaced keys
    # to disjoint edges. Move the last active key in the first warp next to
    # its predecessor to duplicate just that edge while keeping keys unique.
    for count in (31, 32, 33):
        for collision in (False, True):
            keys = [(i << 32) // count for i in range(count)]
            if collision:
                lane = min(count, 32) - 1
                keys[lane] = keys[lane - 1] + 1
            name = "WarpCollision" if collision else "WarpDistinct"
            path = root / f"{name}-{count}.keys"
            write_keys(path, keys)
            expected = (
                "PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION"
                if collision
                else "S_OK"
            )
            for width in (16, 32):
                flags = [
                    "--UseFastRange",
                    "--Seeds=1,1,0",
                    "--FixedAttempts=1",
                    "--NoFileIo",
                ]
                if width == 32:
                    flags.append("--DoNotTryUseHash16Impl")
                row, _ = run_chm02(
                    exe,
                    path,
                    root / f"{name}-{count}-{width}",
                    "MultiplyShiftRX",
                    flags,
                    expected_result=expected,
                )
                if (
                    row["UsedAssigned16"] != ("Y" if width == 16 else "N")
                    or int(row["WarpVertexCollisionFailures"]) != int(collision)
                    or int(row["VertexCollisionFailures"]) != 0
                    or int(row["Attempts"]) != 1
                ):
                    raise AssertionError(
                        f"{name} failed with {count} keys and Assigned{width}: "
                        f"warp={row['WarpVertexCollisionFailures']}, "
                        f"vertex={row['VertexCollisionFailures']}, "
                        f"attempts={row['Attempts']}, "
                        f"UsedAssigned16={row['UsedAssigned16']}"
                    )


def check_bulk_comparison(exe: str, bulk: str, root: Path) -> None:
    # Reuse the worker with a different key set. The CPU peel state and
    # comparison counters must both start fresh for the second table.
    # Seed 4 exercises cyclic rejections before each winning peel.
    inputs = root / "bulk-keys"
    output = root / "bulk-out"
    inputs.mkdir()
    output.mkdir()
    names = {70000: "First", 78000: "Second"}
    for count, name in names.items():
        write_keys(inputs / f"{name}.keys", make_sorted_keys(count, include_zero=True))

    env = dict(os.environ)
    env.pop("PH_DEBUG_CUDA_CHM02", None)
    subprocess.run(
        [
            bulk, str(inputs), str(output), "Chm02", "MultiplyXorShiftMultiplyRX",
            "And", "1", "--CuConcurrency=1", "--UseFastRange", "--BinaryOnly",
            "--CompareGpuAndCpuGraphs", "--SkipMemoryCoverageInFirstGraphWinsMode",
            "--Rng=Philox43210", "--RngSeed=4", "--CuRngSeed=4",
        ],
        env=env,
        timeout=180,
        check=True,
    )
    (report,) = output.glob("*.csv")
    with report.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if sorted(int(row["NumberOfKeys"]) for row in rows) != sorted(names):
        raise AssertionError("Expected one bulk result for each input")
    for row in rows:
        count = int(row["NumberOfKeys"])
        cyclic = int(row["CyclicGraphFailures"])
        if (
            row["TableCreateResult"] != "S_OK"
            or int(row["GpuAddKeysSuccessButCpuAddKeysFailures"]) != 0
            or cyclic < 1
            or int(row["GpuAndCpuAddKeysSuccess"]) != cyclic + 1
            or int(row["GpuAndCpuIsAcyclicSuccess"]) != 1
            or int(row["GpuIsAcyclicButCpuIsCyclicFailures"]) != 0
        ):
            raise AssertionError(f"Unexpected comparison for {count} keys: {row}")
        (table,) = output.rglob(f"{names[count]}*.pht1")
        keys = make_sorted_keys(count, include_zero=True)
        verify_fastrange_pht1(table, keys, row, assigned16=False)
        verify_loaded_pht1_via_table_index(exe, table, keys)


def check_asymmetric_banks(exe: str, root: Path) -> None:
    keys = make_sorted_keys(31016, include_zero=True)
    path = root / "Asymmetric.keys"
    write_keys(path, keys)
    for index, name in enumerate((
        "MultiplyShiftR", "MultiplyShiftRX", "Mulshrolate2RX",
        "Mulshrolate4RX", "XorShiftMultiplyRX", "MultiplyXorShiftMultiplyRX",
    )):
        out = root / f"asym-{index}"
        flags = ["--BinaryOnly", "--FastRangeBank2Ratio=2.50",
                 "--AttemptsBeforeTableResize=32", "--Rng=Philox43210"]
        if index % 2:
            flags.append("--DoNotTryUseHash16Impl")
        flags.append("--RngSeed=12391")
        row, _ = run_chm02(exe, path, out, name, flags,
                           require_debug_tokens=False,
                           extra_env={"PH_VERIFY_CUDA_BATCH": "1"})
        scalar, _ = run_chm02(exe, path, root / f"scalar-{index}", name, flags)
        for field in ("Attempts", "NumberOfVertices", "Seed1", "Seed2",
                      "Seed3", "Seed4", "Seed5"):
            if row[field] != scalar[field]:
                raise AssertionError(f"Scalar and ordered {name} differ in {field}")
        table, = out.glob("*/*.pht1")
        info = Path(str(table) + ":Info").read_bytes()
        bank2, bank1 = struct.unpack_from("<I12xI", info, 80)
        if bank1 >= bank2 or bank1 + bank2 <= 65536 or info[12] & 48 != 48:
            raise AssertionError(f"Expected two unequal banks for {name}")
        verify_fastrange_pht1(table, keys, row, assigned16=index % 2 == 0,
                              expect_normalized_seeds=False)
        verify_loaded_pht1_via_table_index(exe, table, keys)


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit(
            "Usage: check_cuda_chm02_fastrange_peeling.py "
            "<PerfectHashCreate> <HologramKeys> [PerfectHashBulkCreate] [FileFault]"
        )

    exe = sys.argv[1]
    hologram_keys = Path(sys.argv[2]).resolve()

    with tempfile.TemporaryDirectory(prefix="ph-chm02-pr5-") as tmp_root:
        root = Path(tmp_root)
        check_asymmetric_banks(exe, root)
        check_implicit_zero_split(exe, root)
        check_philox_offset(exe, root)
        check_shard_output(exe, root)
        check_high_degree_scalar(exe, root)
        check_failed_rebuild(exe, root, sys.argv[4] if len(sys.argv) > 4 else None)
        check_warp_collisions(exe, root)
        if len(sys.argv) > 3:
            check_bulk_comparison(exe, sys.argv[3], root)

        # 1. Bipartite Assigned16 + literal key 0 (file-backed + Table->Load/Index)
        keys_12k_z = make_sorted_keys(12000, include_zero=True)
        path_12k_z = root / "ZeroBipartite-12000.keys"
        write_keys(path_12k_z, keys_12k_z)
        for bip_hash in ("Mulshrolate4RX", "XorShiftMultiplyRX"):
            out_dir = root / f"out-bip16-{bip_hash}"
            row_bip16, _ = run_chm02(
                exe,
                path_12k_z,
                out_dir,
                bip_hash,
                ["--UseBipartiteGraph"],
            )
            if row_bip16["UsedAssigned16"] != "Y":
                got_a16 = row_bip16["UsedAssigned16"]
                raise AssertionError(
                    f"Expected UsedAssigned16=Y for 12k Bipartite, got {got_a16}"
                )
            pht1_bip16 = list(out_dir.rglob("*.pht1"))
            if len(pht1_bip16) != 1:
                raise AssertionError(
                    f"Expected 1 .pht1 for 12k Bipartite, found {pht1_bip16}"
                )
            verify_loaded_pht1_via_table_index(exe, pht1_bip16[0], keys_12k_z)

        # 2. FastRange hybrid Assigned16 + key 0 at 33,000 keys (V > 65,536, u16 .pht1),
        #    plus Table->Load/Index round-trip AND --UsePreviousTableSize persistence!
        keys_33k_z = make_sorted_keys(33000, include_zero=True)
        for hyb_hash in ("Mulshrolate4RX", "XorShiftMultiplyRX"):
            path_33k_z = root / f"ZeroFastRangeHybrid-{hyb_hash}-33000.keys"
            write_keys(path_33k_z, keys_33k_z)
            row_fr_hyb_mem, _ = run_chm02(
                exe,
                path_33k_z,
                root / f"out-fr33k-nofileio-{hyb_hash}",
                hyb_hash,
                ["--UseFastRange", "--NoFileIo"],
            )
            if row_fr_hyb_mem["UsedAssigned16"] != "Y":
                got_a16 = row_fr_hyb_mem["UsedAssigned16"]
                raise AssertionError(
                    f"Expected UsedAssigned16=Y for 33k FastRange, got {got_a16}"
                )

            out_hyb_disk = root / f"out-fr33k-fileio-{hyb_hash}"
            row_fr_hyb_disk, _ = run_chm02(
                exe,
                path_33k_z,
                out_hyb_disk,
                hyb_hash,
                ["--UseFastRange", "--UsePreviousTableSize"],
            )
            pht1_files = list(out_hyb_disk.rglob("*.pht1"))
            if len(pht1_files) != 1:
                raise AssertionError(f"Expected 1 .pht1 file, found {pht1_files}")
            verify_fastrange_pht1(
                pht1_files[0], keys_33k_z, row_fr_hyb_disk, assigned16=True
            )
            verify_loaded_pht1_via_table_index(exe, pht1_files[0], keys_33k_z)

            # Second create on the SAME .keys file with cached non-power-of-two
            # FastRange .TableSize must succeed both with --UseFastRange
            # --UsePreviousTableSize and when switching back to --UseBipartiteGraph!
            row_fr_prev, _ = run_chm02(
                exe,
                path_33k_z,
                root / f"out-fr33k-prevsize-{hyb_hash}",
                hyb_hash,
                ["--UseFastRange", "--UsePreviousTableSize", "--NoFileIo"],
            )
            if row_fr_prev["NumberOfVertices"] != row_fr_hyb_disk["NumberOfVertices"]:
                raise AssertionError(
                    "Expected --UsePreviousTableSize to reuse FastRange vertex count "
                    f"{row_fr_hyb_disk['NumberOfVertices']}, got "
                    f"{row_fr_prev['NumberOfVertices']}"
                )
            run_chm02(
                exe,
                path_33k_z,
                root / f"out-fr33k-switch-bipartite-{hyb_hash}",
                hyb_hash,
                ["--UseBipartiteGraph", "--UsePreviousTableSize", "--NoFileIo"],
            )

        # 3. FastRange Assigned32 + key 0 across curated hashes
        keys_70k_z = make_sorted_keys(70000, include_zero=True)
        path_70k_z = root / "ZeroFastRange32-70000.keys"
        write_keys(path_70k_z, keys_70k_z)
        for hash_name in (
            "MultiplyShiftR",
            "MultiplyShiftRX",
            "Mulshrolate4RX",
            "XorShiftMultiplyRX",
            "MultiplyXorShiftMultiplyRX",
        ):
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

        # Only explicit diagnostics require CPU replay. Skipping the
        # final verification is independent of checking the peel.
        skip = "--SkipMemoryCoverageInFirstGraphWinsMode"
        for mode, flags in (
            ("device", [skip]),
            ("coverage", []),
            ("compare", [skip, "--CompareGpuAndCpuGraphs"]),
            ("paranoid", [skip, "--Paranoid"]),
            ("unverified", [skip, "--SkipGraphVerification"]),
            ("check-only", [skip, "--CompareGpuAndCpuGraphs",
                            "--SkipGraphVerification"]),
        ):
            out_dir = root / f"out-binary-{mode}"
            row, stderr = run_chm02(
                exe, path_70k_z, out_dir, "MultiplyXorShiftMultiplyRX",
                ["--BinaryOnly", "--UseFastRange", "--Rng=Philox43210",
                 "--RngSeed=0", *flags],
                require_debug_tokens=False,
            )
            compare = mode in ("compare", "check-only")
            oracle = compare or mode == "paranoid"
            for token in ("PH_CHM02_CUDA_ORDER_OK", "CpuAcyclicOracleResult=0x00000000"):
                if (token in stderr) != compare:
                    raise AssertionError(f"{mode}: unexpected comparison log: {stderr}")
            for counter, expected in (
                ("GpuAndCpuAddKeysSuccess", oracle),
                ("GpuAndCpuIsAcyclicSuccess", oracle),
                ("GpuIsAcyclicButCpuIsCyclicFailures", False),
            ):
                if (int(row[counter]) > 0) != expected:
                    raise AssertionError(f"{mode}: unexpected {counter}={row[counter]}")
            verified = mode not in ("unverified", "check-only")
            if (int(row["CuVerifyMicroseconds"]) > 0) != verified:
                raise AssertionError(f"{mode}: unexpected CUDA verification")
            (table,) = out_dir.rglob("*.pht1")
            verify_fastrange_pht1(table, keys_70k_z, row, assigned16=False)
            verify_loaded_pht1_via_table_index(exe, table, keys_70k_z)

        # Sparse FastRange builds only the edges left after round zero.
        # Exercise a partial warp and the fallback that builds all edges.
        sparse_args = [
            "--UseFastRange",
            "--InitialNumberOfTableResizes=16",
            "--Rng=Philox43210",
        ]
        for fallback in ("0", "1"):
            out_dir = root / f"out-sparse-{fallback}"
            row, _ = run_chm02(
                exe,
                path_70k_z,
                out_dir,
                "Mulshrolate4RX",
                sparse_args + ["--RngSeed=2026"],
                extra_env={"PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": fallback},
            )
            if int(row["NumberOfVertices"]) < max(1 << 22, 8 * len(keys_70k_z)):
                raise AssertionError("Expected a sparse FastRange table")
            (table,) = out_dir.rglob("*.pht1")
            verify_fastrange_pht1(
                table, keys_70k_z, row, assigned16=False
            )

        # Without the debug CPU graph, the cooperative path can skip the
        # bulk vertex clear. Philox subsequence 1 leaves two parallel edges
        # (key indices 25231 and 31851). Subsequence 3 must solve on that
        # same graph and stay the winner while the spare solves twice more.
        expected_sparse = {
            "NumberOfTableResizeEvents": 16,
            "Attempts": 4,
            "GpuAndCpuAddKeysSuccess": 0,
            "CyclicGraphFailures": 1,
            "HighestDeletedEdgesCount": len(keys_70k_z) - 2,
            "FailedAttempts": 1,
            "SuccessfulAttempts": 3,
            "NumberOfSolutionsFound": 3,
            "FirstAttemptSolved": 2,
            "AttemptThatFoundBestGraph": 2,
            "RngWinningSubsequence": 3,
            "Seed1": 1908011297,
            "Seed2": 3881241967,
            "Seed3": 50530304,
            "Seed4": 282133785,
            "Seed5": 3212395879,
        }
        for fallback in ("0", "1"):
            out_dir = root / f"out-sparse-reuse-{fallback}"
            row, _ = run_chm02(
                exe,
                path_70k_z,
                out_dir,
                "Mulshrolate4RX",
                sparse_args + ["--RngSeed=3059", "--FixedAttempts=4"],
                extra_env={"PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": fallback},
                require_debug_tokens=False,
            )
            vertices = int(row["NumberOfVertices"])
            if (
                row["UsedAssigned16"] != "N"
                or vertices <= (1 << 22)
                or vertices < 8 * len(keys_70k_z)
            ):
                raise AssertionError("Expected sparse GRAPH32 outside the batch path")
            for field, expected in expected_sparse.items():
                if int(row[field], 0) != expected:
                    raise AssertionError(
                        f"Sparse reuse (fallback={fallback}) expected "
                        f"{field}={expected}, got {row[field]}"
                    )
            (table,) = out_dir.rglob("*.pht1")
            verify_fastrange_pht1(table, keys_70k_z, row, assigned16=False)
            verify_loaded_pht1_via_table_index(exe, table, keys_70k_z)

        # GRAPH32 bitmaps with a full reset, outside batching. Five resizes
        # put V above 2^22 and V/8 < N <= V/2. Serial peeling leaves 29,740
        # edges on subsequence 17. Subsequence 18 must solve on the retry.
        bitmap_path = root / "Bitmap-700001.keys"
        write_keys(bitmap_path, list(range(700001)))
        expected_bitmap = {
            "NumberOfVertices": 4486592,
            "Attempts": 2,
            "CyclicGraphFailures": 1,
            "HighestDeletedEdgesCount": 670261,
            "GpuAndCpuAddKeysSuccess": 0,
            "RngWinningSubsequence": 18,
            "Seed1": 324275595,
            "Seed2": 1550892261,
            "Seed3": 420873472,
        }
        for fallback in ("0", "1"):
            row, _ = run_chm02(
                exe,
                bitmap_path,
                root / f"out-bitmap-{fallback}",
                "Mulshrolate2RX",
                [
                    "--UseFastRange", "--NoFileIo",
                    "--InitialNumberOfTableResizes=5",
                    "--MaxNumberOfTableResizes=5",
                    "--AttemptsBeforeTableResize=2",
                    "--SkipMemoryCoverageInFirstGraphWinsMode",
                    "--Rng=Philox43210", "--RngSeed=2026", "--RngSubsequence=16",
                ],
                extra_env={"PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": fallback},
                require_debug_tokens=False,
            )
            if row["UsedAssigned16"] != "N" or int(row["CuVerifyMicroseconds"]) <= 0:
                raise AssertionError("Expected GPU verification of a GRAPH32 table")
            for field, expected in expected_bitmap.items():
                if int(row[field], 0) != expected:
                    raise AssertionError(
                        f"Bitmap (fallback={fallback}) expected "
                        f"{field}={expected}, got {row[field]}"
                    )

        # 4. Device-resident non-cooperative single-block peeling (V <= 262,144)
        hologram_copy = root / "HologramWorld-31016.keys"
        hologram_copy.write_bytes(hologram_keys.read_bytes())
        # The known seeds solve on every attempt. Without FindBestGraph the
        # first winner must survive a second complete solve on the spare.
        for width in (16, 32):
            flags = [
                "--FixedAttempts=2",
                "--Seeds=0x36B166E3,0x059700B5,0x1C080110",
                "--NoFileIo",
            ]
            if width == 32:
                flags.append("--DoNotTryUseHash16Impl")
            row, trace = run_chm02(
                exe,
                hologram_copy,
                root / f"out-single-block-fallback-{width}",
                "Mulshrolate2RX",
                flags,
                extra_env={"PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": "1"},
            )
            if (
                row["UsedAssigned16"] != ("Y" if width == 16 else "N")
                or int(row["Attempts"]) != 2
                or int(row["NumberOfSolutionsFound"]) != 2
                or int(row["AttemptThatFoundBestGraph"]) != 1
                or trace.count("PH_CHM02_CUDA_ASSIGN_OK") != 2
            ):
                raise AssertionError(
                    f"Assigned{width} should retain the first of two solves: "
                    f"attempts={row['Attempts']}, "
                    f"solutions={row['NumberOfSolutionsFound']}, "
                    f"winner={row['AttemptThatFoundBestGraph']}"
                )

        # With coverage enabled, resetting the CPU reference graph must
        # not consume the only GPU attempt before the known seeds run.
        row_budget, _ = run_chm02(
            exe,
            hologram_copy,
            root / "out-coverage-budget",
            "Mulshrolate2RX",
            [
                "--AttemptsBeforeTableResize=1",
                "--MaxNumberOfTableResizes=1",
                "--Seeds=0x36B166E3,0x059700B5,0x1C080110",
                "--NoFileIo",
            ],
        )
        if (
            int(row_budget["Attempts"]) != 1
            or int(row_budget["NumberOfTableResizeEvents"]) != 0
        ):
            raise AssertionError("Known seeds should solve in one GPU attempt")
        row_fixed, _ = run_chm02(
            exe,
            hologram_copy,
            root / "out-coverage-fixed",
            "Mulshrolate2RX",
            [
                "--FixedAttempts=1",
                "--Seeds=0x36B166E3,0x059700B5,0x1C080110",
                "--NoFileIo",
            ],
        )

        if int(row_fixed["Attempts"]) != 1:
            raise AssertionError("FixedAttempts=1 should record one GPU attempt")

        # 5. Non-cooperative multi-block tail-launch AND host-wave-loop fallbacks
        #    across both GRAPH16 and GRAPH32.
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
        run_chm02(
            exe,
            path_12k_z,
            root / "out-host-wave-16",
            "Mulshrolate2RX",
            ["--UseFastRange", "--NoFileIo"],
            extra_env={
                "PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": "1",
                "PH_FORCE_CUDA_HOST_WAVE_LOOP": "1",
            },
        )

        keys_140k_z = make_sorted_keys(140000, include_zero=True)
        path_140k_z = root / "ZeroFastRangeLarge-140000.keys"
        write_keys(path_140k_z, keys_140k_z)
        for tail_hash in ("Mulshrolate4RX", "XorShiftMultiplyRX"):
            row_tail32, _ = run_chm02(
                exe,
                path_140k_z,
                root / f"out-tail-launch-32-{tail_hash}",
                tail_hash,
                ["--UseFastRange", "--NoFileIo"],
                extra_env={"PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": "1"},
            )
            if int(row_tail32["NumberOfVertices"]) <= 262144:
                raise AssertionError(
                    "Expected V > 262144 for natural multi-block tail-launch test, "
                    f"got {row_tail32['NumberOfVertices']}"
                )
            run_chm02(
                exe,
                path_140k_z,
                root / f"out-host-wave-32-{tail_hash}",
                tail_hash,
                ["--UseFastRange", "--NoFileIo"],
                extra_env={
                    "PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": "1",
                    "PH_FORCE_CUDA_HOST_WAVE_LOOP": "1",
                },
            )

        # 6. Chm02 automatic GPU table resize (16-bit GRAPH16 -> 32-bit GRAPH32
        #    promotion on both standard And and Bipartite modes), plus global
        #    FixedAttempts cap precedence when FixedAttempts == resize threshold.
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
        closest_and = int(
            row_resize_and["ClosestWeCameToSolvingGraphWithSmallerTableSizes"]
        )
        if not (0 <= closest_and <= 31016):
            raise AssertionError(
                "Expected ClosestWeCameToSolvingGraphWithSmallerTableSizes in "
                f"[0, 31016] (measured against NumberOfKeys), got {closest_and}"
            )

        check_unbounded_pinned_search(exe, root)
        check_projected_attempt_cap(exe, root)
        row_fixed_cap, _ = run_chm02(
            exe,
            hologram_copy,
            root / "out-fixed-cap-no-resize",
            "MultiplyShiftR",
            [
                "--Rng=Philox43210",
                "--RngSeed=12345",
                "--FixedAttempts=8",
                "--AttemptsBeforeTableResize=8",
                "--MaxNumberOfTableResizes=4",
                "--NoFileIo",
            ],
            require_debug_tokens=False,
            expected_result="PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION",
        )
        if int(row_fixed_cap["NumberOfTableResizeEvents"]) != 0:
            raise AssertionError(
                "Expected FixedAttempts=8 to stop before resizing when "
                "AttemptsBeforeTableResize=8, got resizes="
                f"{row_fixed_cap['NumberOfTableResizeEvents']}"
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
        #    host coverage calculation AND KeysSubset coverage under FastRange + key 0!
        subset_spec = ",".join(str(keys_12k_z[idx]) for idx in (0, 1, 7, 64, 512, 4096))
        for best_hash in ("Mulshrolate4RX", "XorShiftMultiplyRX"):
            out_best = root / f"out-bestgraph-fastrange-{best_hash}"
            row_best_fr, _ = run_chm02(
                exe,
                path_12k_z,
                out_best,
                best_hash,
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
            pht1_best = list(out_best.rglob("*.pht1"))
            if len(pht1_best) != 1:
                raise AssertionError(
                    f"Expected 1 .pht1 for FindBestGraph FastRange, found {pht1_best}"
                )
            verify_fastrange_pht1(
                pht1_best[0], keys_12k_z, row_best_fr, assigned16=True
            )

            row_subset_fr, _ = run_chm02(
                exe,
                path_12k_z,
                root / f"out-keyssubset-fastrange-{best_hash}",
                best_hash,
                [
                    "--UseFastRange",
                    "--FindBestGraph",
                    "--BestCoverageType=LowestNumberOfCacheLinesUsedByKeysSubset",
                    f"--KeysSubset={subset_spec}",
                    "--FixedAttempts=32",
                    "--Rng=Philox43210",
                    "--RngSeed=2026",
                    "--NoFileIo",
                ],
            )
            if row_subset_fr["FindBestMemoryCoverageForKeysSubset"] != "Y":
                raise AssertionError(
                    "Expected FindBestMemoryCoverageForKeysSubset=Y, got "
                    f"{row_subset_fr['FindBestMemoryCoverageForKeysSubset']}"
                )

        # 8. Chm02 MaxSolveTimeInSeconds timeout -> PH_I_SOLVE_TIMEOUT_EXPIRED
        run_chm02(
            exe,
            hologram_copy,
            root / "out-timeout-chm02",
            "MultiplyShiftR",
            [
                "--Seeds=1,1,0x1010",
                "--MaxNumberOfTableResizes=0",
                "--MaxSolveTimeInSeconds=1",
                "--NoFileIo",
            ],
            require_debug_tokens=False,
            expected_result="PH_I_SOLVE_TIMEOUT_EXPIRED",
        )

        # 9. Production non-debug path (PH_DEBUG_CUDA_CHM02 unset) across FindBestGraph
        #    FastRange, V > 262,144 Assigned32 .pht1 + Table->Load/Index, and resize.
        for prod_best_hash in ("Mulshrolate4RX", "XorShiftMultiplyRX"):
            out_prod_best = root / f"out-prod-bestgraph-fastrange-{prod_best_hash}"
            row_prod_best, _ = run_chm02(
                exe,
                path_12k_z,
                out_prod_best,
                prod_best_hash,
                [
                    "--UseFastRange",
                    "--FindBestGraph",
                    "--BestCoverageType=HighestNumberOfEmptyCacheLines",
                    "--FixedAttempts=48",
                    "--Rng=Philox43210",
                    "--RngSeed=2026",
                ],
                # Replay rejected candidates on the scalar GPU path too.
                extra_env={"PH_VERIFY_CUDA_BATCH": "1"},
                require_debug_tokens=False,
            )
            pht1_prod_best = list(out_prod_best.rglob("*.pht1"))
            if len(pht1_prod_best) != 1:
                raise AssertionError(
                    "Expected 1 .pht1 for non-debug FindBestGraph, "
                    f"found {pht1_prod_best}"
                )
            verify_fastrange_pht1(
                pht1_prod_best[0], keys_12k_z, row_prod_best, assigned16=True
            )

        row_raw_fr, _ = run_chm02(
            exe,
            path_12k_z,
            root / "out-raw-seeds-fastrange",
            "Mulshrolate4RX",
            [
                "--UseFastRange",
                "--DisableOddSeeds",
                "--Rng=Philox43210",
                "--RngSeed=2026",
            ],
            require_debug_tokens=False,
        )
        pht1_raw_fr = list((root / "out-raw-seeds-fastrange").rglob("*.pht1"))
        if len(pht1_raw_fr) != 1:
            raise AssertionError(
                f"Expected 1 .pht1 for --DisableOddSeeds FastRange, found {pht1_raw_fr}"
            )
        verify_fastrange_pht1(
            pht1_raw_fr[0],
            keys_12k_z,
            row_raw_fr,
            assigned16=True,
            expect_normalized_seeds=False,
        )
        raw_mults = [
            int(row_raw_fr[col], 0) for col in ("Seed1", "Seed2", "Seed4", "Seed5")
        ]
        raw_s3 = int(row_raw_fr["Seed3"], 0)
        if (
            all((m & 1) == 1 for m in raw_mults)
            and ((raw_s3 >> 8) & 0x1F) != 0
            and ((raw_s3 >> 16) & 0x1F) != 0
        ):
            raise AssertionError(
                "Expected --DisableOddSeeds Chm02 solve to observe at least "
                f"one unnormalized seed, got row={row_raw_fr}"
            )

        for prod_tail_hash in ("Mulshrolate4RX", "MultiplyXorShiftMultiplyRX"):
            out_prod_tail = root / f"out-prod-tail-launch-32-{prod_tail_hash}"
            row_prod_tail32, _ = run_chm02(
                exe,
                path_140k_z,
                out_prod_tail,
                prod_tail_hash,
                ["--UseFastRange"],
                extra_env={"PH_FORCE_CUDA_MULTI_LAUNCH_FALLBACK": "1"},
                require_debug_tokens=False,
            )
            pht1_prod_tail = list(out_prod_tail.rglob("*.pht1"))
            if len(pht1_prod_tail) != 1:
                raise AssertionError(
                    "Expected 1 .pht1 for non-debug tail-launch, "
                    f"found {pht1_prod_tail}"
                )
            verify_fastrange_pht1(
                pht1_prod_tail[0], keys_140k_z, row_prod_tail32, assigned16=False
            )
            verify_loaded_pht1_via_table_index(exe, pht1_prod_tail[0], keys_140k_z)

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

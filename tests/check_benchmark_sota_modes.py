# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Verify deferred preset seed selection and 2026 SOTA benchmark CLI flags."""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import platform
import re
import struct
import subprocess
import sys
import tempfile
import time

EXE = sys.argv[1:]
ENV = dict(os.environ, PERFECT_HASH_ONLINE_MAX_CONCURRENCY="1")
ENV.pop("PERFECT_HASH_KEEP_OS_QOS", None)
HAS_PROCESS_COMPARE = sys.platform != "win32"
SKIP_LLVM_NOTICE = "Skipping unsupported llvm backend for requested table mode"
WIN_PIN_PLACEHOLDER = "__PH_WIN_PIN_CPU_FLAG__"
WIN_EXCLUDED_PIN_PLACEHOLDER = "__PH_WIN_EXCLUDED_PIN_CPU_FLAG__"


def query_windows_fallback_pin_cpu() -> tuple[bool, int | None]:
    """Return (has_cpu_sets_api, permitted_group0_cpu) for Windows fallback checks."""
    if sys.platform != "win32":
        return False, None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    has_cpu_sets = getattr(k32, "GetSystemCpuSetInformation", None) is not None

    get_active_groups = getattr(k32, "GetActiveProcessorGroupCount", None)
    if get_active_groups is not None:
        get_active_groups.argtypes = []
        get_active_groups.restype = ctypes.c_uint16
        if int(get_active_groups()) != 1:
            return has_cpu_sets, None

    cur_proc = ctypes.c_void_p(-1)
    cur_thread = ctypes.c_void_p(-2)
    ptr_bits = ctypes.sizeof(ctypes.c_size_t) * 8

    get_proc_groups = getattr(k32, "GetProcessGroupAffinity", None)
    if get_proc_groups is not None:
        get_proc_groups.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
        ]
        get_proc_groups.restype = ctypes.c_int
        gcnt = ctypes.c_uint16(64)
        garr = (ctypes.c_uint16 * 64)()
        if get_proc_groups(cur_proc, ctypes.byref(gcnt), garr) and (
            int(gcnt.value) > 1 or (int(gcnt.value) == 1 and int(garr[0]) != 0)
        ):
            return has_cpu_sets, None

    k32.GetProcessAffinityMask.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    k32.GetProcessAffinityMask.restype = ctypes.c_int
    pmask = ctypes.c_size_t(0)
    smask = ctypes.c_size_t(0)
    if not k32.GetProcessAffinityMask(
        cur_proc, ctypes.byref(pmask), ctypes.byref(smask)
    ):
        return has_cpu_sets, None
    eff_mask = int(pmask.value)

    get_tga = getattr(k32, "GetThreadGroupAffinity", None)
    if get_tga is not None:

        class GroupAffinity(ctypes.Structure):
            _fields_ = [
                ("Mask", ctypes.c_size_t),
                ("Group", ctypes.c_uint16),
                ("Reserved", ctypes.c_uint16 * 3),
            ]

        get_tga.argtypes = [ctypes.c_void_p, ctypes.POINTER(GroupAffinity)]
        get_tga.restype = ctypes.c_int
        tga = GroupAffinity()
        if get_tga(cur_thread, ctypes.byref(tga)):
            if int(tga.Group) != 0:
                return has_cpu_sets, None
            if int(tga.Mask) != 0:
                eff_mask = (eff_mask & int(tga.Mask)) if eff_mask else int(tga.Mask)

    eff_mask &= (1 << ptr_bits) - 1
    if eff_mask == 0:
        return has_cpu_sets, None
    return has_cpu_sets, (eff_mask & -eff_mask).bit_length() - 1


def query_windows_own_group_cpus(
    all_groups: bool = False,
) -> tuple[int, list[tuple[int, int, int, int, int, int]]] | None:
    """Query process-inherited permitted CPUs (own group or all groups)."""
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

    own_group = 0
    get_thread_ga = getattr(kernel32, "GetThreadGroupAffinity", None)
    if get_thread_ga is not None:
        get_thread_ga.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GroupAffinity),
        ]
        get_thread_ga.restype = ctypes.c_int
        ga = GroupAffinity()
        if get_thread_ga(cur_thread, ctypes.byref(ga)) and ga.Mask:
            own_group = int(ga.Group)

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
        if get_proc_groups(cur_proc, ctypes.byref(gcount), garr) and gcount.value > 0:
            proc_groups = {int(garr[i]) for i in range(gcount.value)}
            if own_group not in proc_groups:
                own_group = min(proc_groups)

    proc_sets: set[int] = set()
    get_default_sets = getattr(kernel32, "GetProcessDefaultCpuSets", None)
    if get_default_sets is not None:
        get_default_sets.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        get_default_sets.restype = ctypes.c_int
        req = ctypes.c_uint32(0)
        ok = get_default_sets(cur_proc, None, 0, ctypes.byref(req))
        if (ok or ctypes.get_last_error() == 122) and req.value > 0:
            arr = (ctypes.c_uint32 * req.value)()
            ret = ctypes.c_uint32(0)
            if get_default_sets(cur_proc, arr, req.value, ctypes.byref(ret)):
                proc_sets = {int(arr[i]) for i in range(ret.value)}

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
        len(proc_groups) <= 1
        and has_proc_mask
        and proc_mask.value != 0
        and proc_mask.value != sys_mask.value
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
    size_err = ctypes.get_last_error()
    if needed.value == 0:
        raise RuntimeError(
            "GetSystemCpuSetInformation size query returned 0 bytes "
            f"(err={size_err})"
        )
    buf_size = int(needed.value)
    raw = b""
    for _attempt in range(4):
        buf = ctypes.create_string_buffer(buf_size)
        ret_bytes = ctypes.c_uint32(0)
        if get_cpu_sets(buf, buf_size, ctypes.byref(ret_bytes), cur_proc, 0):
            if ret_bytes.value == 0:
                raise RuntimeError("GetSystemCpuSetInformation succeeded with 0 bytes")
            raw = buf.raw[: ret_bytes.value]
            break
        q_err = ctypes.get_last_error()
        if q_err == 122 and ret_bytes.value > buf_size:
            buf_size = int(ret_bytes.value)
            continue
        raise RuntimeError(
            f"GetSystemCpuSetInformation data query failed (err={q_err}, "
            f"buf_size={buf_size}, ret_bytes={ret_bytes.value})"
        )
    else:
        raise RuntimeError(
            "GetSystemCpuSetInformation exhausted ERROR_INSUFFICIENT_BUFFER "
            f"retries (last buf_size={buf_size})"
        )

    permitted: list[tuple[int, int, int, int, int, int]] = []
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
            group_ok = (
                (not proc_groups or group in proc_groups)
                if all_groups
                else (group == own_group)
            )
            mask_ok = (
                (
                    not single_group_proc_restricted
                    or (group == own_group and (proc_mask.value & (1 << lp_idx)) != 0)
                )
                if all_groups
                else (
                    not has_proc_mask
                    or proc_mask.value == 0
                    or (proc_mask.value & (1 << lp_idx)) != 0
                )
            )
            if (
                group_ok
                and lp_idx < ptr_bits
                and not ((flags & 0x2) != 0 and (flags & 0x4) == 0)
                and (not proc_sets or eid in proc_sets)
                and mask_ok
            ):
                permitted.append((cur_flat, group, lp_idx, eff, sched, int(eid)))
        off += size
    return own_group, permitted


def spawn_windows_child_with_verified_group_affinity(
    cmd: list[str],
    target_group: int,
    target_mask: int,
    target_cpu_set_ids: list[int],
    wait_timeout_ms: int,
    thread_only: bool = False,
    cpuset_only: bool = False,
    create_no_window: bool = False,
    keep_qos_env: bool | None = None,
) -> tuple[int, str | None]:
    """Launch cmd suspended, bind & verify CPU sets + group affinity, and wait."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class GroupAffinity(ctypes.Structure):
        _fields_ = [
            ("Mask", ctypes.c_size_t),
            ("Group", ctypes.c_uint16),
            ("Reserved", ctypes.c_uint16 * 3),
        ]

    class StartupInfoW(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("lpReserved", ctypes.c_wchar_p),
            ("lpDesktop", ctypes.c_wchar_p),
            ("lpTitle", ctypes.c_wchar_p),
            ("dwX", ctypes.c_uint32),
            ("dwY", ctypes.c_uint32),
            ("dwXSize", ctypes.c_uint32),
            ("dwYSize", ctypes.c_uint32),
            ("dwXCountChars", ctypes.c_uint32),
            ("dwYCountChars", ctypes.c_uint32),
            ("dwFillAttribute", ctypes.c_uint32),
            ("dwFlags", ctypes.c_uint32),
            ("wShowWindow", ctypes.c_uint16),
            ("cbReserved2", ctypes.c_uint16),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", ctypes.c_void_p),
            ("hStdOutput", ctypes.c_void_p),
            ("hStdError", ctypes.c_void_p),
        ]

    class ProcessInformation(ctypes.Structure):
        _fields_ = [
            ("hProcess", ctypes.c_void_p),
            ("hThread", ctypes.c_void_p),
            ("dwProcessId", ctypes.c_uint32),
            ("dwThreadId", ctypes.c_uint32),
        ]

    active_groups = 1
    get_groups = getattr(k32, "GetActiveProcessorGroupCount", None)
    if get_groups is not None:
        get_groups.argtypes = []
        get_groups.restype = ctypes.c_uint16
        active_groups = max(1, int(get_groups()))

    if active_groups == 1 and not thread_only and not cpuset_only:
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = ctypes.c_int
        if not k32.SetProcessAffinityMask(
            ctypes.c_void_p(-1), ctypes.c_size_t(target_mask)
        ):
            return 98, (
                f"SetProcessAffinityMask(0x{target_mask:x}) failed "
                f"(err={ctypes.get_last_error()})"
            )

    k32.GetStdHandle.argtypes = [ctypes.c_uint32]
    k32.GetStdHandle.restype = ctypes.c_void_p
    k32.CreateProcessW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_wchar_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.POINTER(StartupInfoW),
        ctypes.POINTER(ProcessInformation),
    ]
    k32.CreateProcessW.restype = ctypes.c_int
    k32.SetThreadGroupAffinity.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(GroupAffinity),
        ctypes.POINTER(GroupAffinity),
    ]
    k32.SetThreadGroupAffinity.restype = ctypes.c_int
    k32.GetThreadGroupAffinity.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(GroupAffinity),
    ]
    k32.GetThreadGroupAffinity.restype = ctypes.c_int
    k32.ResumeThread.argtypes = [ctypes.c_void_p]
    k32.ResumeThread.restype = ctypes.c_uint32
    k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.TerminateProcess.restype = ctypes.c_int
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.WaitForSingleObject.restype = ctypes.c_uint32
    k32.GetExitCodeProcess.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    k32.GetExitCodeProcess.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int

    def terminate_and_close(pi_obj: ProcessInformation, code: int) -> None:
        k32.TerminateProcess(pi_obj.hProcess, code)
        k32.WaitForSingleObject(pi_obj.hProcess, 5000)
        k32.CloseHandle(pi_obj.hThread)
        k32.CloseHandle(pi_obj.hProcess)

    if keep_qos_env is not None:
        k32.SetEnvironmentVariableW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
        k32.SetEnvironmentVariableW.restype = ctypes.c_int
        k32.SetEnvironmentVariableW(
            "PERFECT_HASH_KEEP_OS_QOS", "1" if keep_qos_env else None
        )
    try:
        si = StartupInfoW()
        si.cb = ctypes.sizeof(StartupInfoW)
        if not create_no_window:
            si.dwFlags = 0x00000100  # STARTF_USESTDHANDLES
            si.hStdInput = k32.GetStdHandle(0xFFFFFFF6)
            si.hStdOutput = k32.GetStdHandle(0xFFFFFFF5)
            si.hStdError = k32.GetStdHandle(0xFFFFFFF4)
        pi = ProcessInformation()
        cmd_buf = ctypes.create_unicode_buffer(subprocess.list2cmdline(cmd))
        creation_flags = (
            0x08000004 if create_no_window else 0x00000004  # CREATE_SUSPENDED
        )
        if not k32.CreateProcessW(
            None,
            cmd_buf,
            None,
            None,
            not create_no_window,
            creation_flags,
            None,
            None,
            ctypes.byref(si),
            ctypes.byref(pi),
        ):
            return 97, f"CreateProcessW failed (err={ctypes.get_last_error()})"

        set_def_sets = getattr(k32, "SetProcessDefaultCpuSets", None)
        get_def_sets = getattr(k32, "GetProcessDefaultCpuSets", None)
        if cpuset_only and (
            set_def_sets is None or get_def_sets is None or not target_cpu_set_ids
        ):
            terminate_and_close(pi, 93)
            return 93, "SetProcessDefaultCpuSets unavailable for cpuset_only mode"
        if (
            not thread_only
            and set_def_sets is not None
            and get_def_sets is not None
            and target_cpu_set_ids
        ):
            set_def_sets.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32,
            ]
            set_def_sets.restype = ctypes.c_int
            get_def_sets.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            get_def_sets.restype = ctypes.c_int
            n_sets = len(target_cpu_set_ids)
            in_sets = (ctypes.c_uint32 * n_sets)(*target_cpu_set_ids)
            out_sets = (ctypes.c_uint32 * (n_sets + 4))()
            req_sets = ctypes.c_uint32(0)
            ok_s = bool(set_def_sets(pi.hProcess, in_sets, n_sets))
            s_err = ctypes.get_last_error()
            ok_g = bool(
                get_def_sets(pi.hProcess, out_sets, n_sets + 4, ctypes.byref(req_sets))
            )
            got_ids = (
                {int(out_sets[i]) for i in range(req_sets.value)} if ok_g else set()
            )
            if not ok_s or not ok_g or got_ids != set(target_cpu_set_ids):
                terminate_and_close(pi, 93)
                return 93, (
                    f"SetProcessDefaultCpuSets bind/verify failed: set={ok_s} "
                    f"(err={s_err}), get={ok_g}, wanted={sorted(target_cpu_set_ids)}, "
                    f"got={sorted(got_ids)}"
                )

        if not cpuset_only:
            req_ga = GroupAffinity(target_mask, target_group, (0, 0, 0))
            obs_ga = GroupAffinity()
            ok_set = bool(
                k32.SetThreadGroupAffinity(pi.hThread, ctypes.byref(req_ga), None)
            )
            set_err = ctypes.get_last_error()
            ok_get = bool(k32.GetThreadGroupAffinity(pi.hThread, ctypes.byref(obs_ga)))
            if (
                not ok_set
                or not ok_get
                or int(obs_ga.Group) != target_group
                or int(obs_ga.Mask) != target_mask
            ):
                terminate_and_close(pi, 99)
                return 99, (
                    f"Child group-affinity bind/verify failed: set={ok_set} "
                    f"(err={set_err}), get={ok_get}, "
                    f"wanted=({target_group}, 0x{target_mask:x}), "
                    f"got=({obs_ga.Group}, 0x{obs_ga.Mask:x})"
                )

        if k32.ResumeThread(pi.hThread) == 0xFFFFFFFF:
            r_err = ctypes.get_last_error()
            terminate_and_close(pi, 96)
            return 96, f"ResumeThread failed (err={r_err})"

        wait_rc = k32.WaitForSingleObject(pi.hProcess, wait_timeout_ms)
        exit_code = ctypes.c_uint32(1)
        if wait_rc != 0:
            terminate_and_close(pi, 95)
            return 95, (
                f"WaitForSingleObject timed out/failed ({wait_rc}, "
                f"budget={wait_timeout_ms}ms)"
            )

        k32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code))
        k32.CloseHandle(pi.hThread)
        k32.CloseHandle(pi.hProcess)
        return int(exit_code.value), None
    finally:
        if keep_qos_env is not None:
            k32.SetEnvironmentVariableW("PERFECT_HASH_KEEP_OS_QOS", None)


def run_windows_child_helper(argv: list[str]) -> int:
    """Establish and verify an explicit group+mask policy on the benchmark child."""
    mode = argv[0]
    meta_path = argv[1]
    wait_timeout_ms = max(5000, int(argv[2]))
    cmd = list(argv[3:])

    thread_only = mode in (
        "thread_only_exclude_fastest_pcore",
        "thread_only_reject_excluded_cpu",
    )
    cpuset_only = mode in (
        "cpuset_only_exclude_fastest_pcore",
        "cpuset_only_reject_excluded_cpu",
    )
    if cpuset_only:
        k32_probe = ctypes.WinDLL("kernel32", use_last_error=True)
        if (
            getattr(k32_probe, "SetProcessDefaultCpuSets", None) is None
            or getattr(k32_probe, "GetProcessDefaultCpuSets", None) is None
        ):
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump({"supported": False, "skipped": True}, fh)
            return 0

    try:
        info = query_windows_own_group_cpus(all_groups=cpuset_only)
    except RuntimeError as exc:
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(
                {"supported": True, "skipped": False, "error": str(exc)},
                fh,
            )
        return 91
    if info is None:
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump({"supported": False, "skipped": True}, fh)
        return 0

    own_group, group_cpus = info
    if not group_cpus:
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "supported": True,
                    "skipped": False,
                    "error": "GetSystemCpuSetInformation returned 0 permitted CPUs",
                },
                fh,
            )
        return 92

    selected: list[tuple[int, int, int, int, int, int]] = []
    excluded_cpu = -1
    if mode in ("full_pcore", "full_mt"):
        selected = list(group_cpus)
    elif mode in (
        "exclude_fastest_pcore",
        "thread_only_exclude_fastest_pcore",
        "thread_only_reject_excluded_cpu",
        "cpuset_only_exclude_fastest_pcore",
        "cpuset_only_reject_excluded_cpu",
    ):
        if len(group_cpus) < 2:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump({"supported": True, "skipped": True}, fh)
            return 0
        best_full = max(group_cpus, key=lambda e: (e[3], e[4], e[0]))
        excluded_cpu = best_full[0]
        selected = [e for e in group_cpus if e[0] != best_full[0]]
    elif mode == "mixed_class_pcore":
        if len(group_cpus) < 2:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump({"supported": True, "skipped": True}, fh)
            return 0
        best_full = max(group_cpus, key=lambda e: (e[3], e[4], e[0]))
        excl_pool = [e for e in group_cpus if e[0] != best_full[0]]
        pair: list[tuple[int, int, int, int, int, int]] = []
        for pool in (excl_pool, group_cpus):
            for p_e in pool:
                for lo_e in pool:
                    if (p_e[3], p_e[4]) > (lo_e[3], lo_e[4]) and lo_e[0] > p_e[0]:
                        pair = [lo_e, p_e]
                        break
                if pair:
                    break
            if not pair:
                for p_e in pool:
                    for lo_e in pool:
                        if (p_e[3], p_e[4]) > (lo_e[3], lo_e[4]):
                            pair = [lo_e, p_e]
                            break
                    if pair:
                        break
            if pair:
                break
        if not pair:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump({"supported": True, "skipped": True}, fh)
            return 0
        selected = pair
    elif mode == "two_cpu_mt":
        if len(group_cpus) < 2:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump({"supported": True, "skipped": True}, fh)
            return 0
        selected = [group_cpus[0], group_cpus[-1]]
    else:
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(
                {"supported": True, "skipped": False, "error": f"Unknown mode: {mode}"},
                fh,
            )
        return 94

    mask_bits = 0 if cpuset_only else sum(1 << e[2] for e in selected)
    cpu_set_ids = [e[5] for e in selected]
    expected_best = max(selected, key=lambda e: (e[3], e[4], e[0]))[0]
    pin_cpu = selected[-1][0]
    resolved_cmd = [
        (
            f"--pin-cpu={pin_cpu}"
            if arg == WIN_PIN_PLACEHOLDER
            else (
                f"--pin-cpu={excluded_cpu}"
                if arg == WIN_EXCLUDED_PIN_PLACEHOLDER
                else arg
            )
        )
        for arg in cmd
    ]
    meta_record: dict[str, int | bool | str] = {
        "supported": True,
        "skipped": False,
        "thread_only": thread_only,
        "cpuset_only": cpuset_only,
        "group": own_group,
        "mask": mask_bits,
        "permitted_count": len(selected),
        "expected_pcore": expected_best,
        "excluded_cpu": excluded_cpu,
        "pin_cpu": pin_cpu,
    }
    rc, err_msg = spawn_windows_child_with_verified_group_affinity(
        resolved_cmd,
        own_group,
        mask_bits,
        cpu_set_ids,
        wait_timeout_ms,
        thread_only=thread_only,
        cpuset_only=cpuset_only,
    )
    if err_msg is not None:
        meta_record["error"] = err_msg
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta_record, fh)
    return rc


def query_windows_worker_caches(k32) -> tuple[int, dict[tuple[int, int], int]]:
    """Read the ARM64 cache topology independently of worker selection."""
    query = k32.GetLogicalProcessorInformationEx
    query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    query.restype = ctypes.c_int
    relation_cache = 2
    size = ctypes.c_uint32()
    query(relation_cache, None, ctypes.byref(size))
    if not size.value:
        raise ctypes.WinError(ctypes.get_last_error())
    buf = ctypes.create_string_buffer(size.value)
    if not query(relation_cache, buf, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())

    # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX for RelationCache, followed
    # by one or more GROUP_AFFINITY records. Older SDKs reserve GroupCount.
    cache = struct.Struct("<IIB3xII18xH")
    affinity = struct.Struct("<QH6x")
    max_l2 = 0
    l3 = {}
    offset = 0
    while offset < size.value:
        _, length, level, capacity, kind, count = cache.unpack_from(buf, offset)
        count = count or 1
        if length < cache.size + count * affinity.size or offset + length > size.value:
            raise RuntimeError("Invalid Windows cache relationship size")
        if kind in (0, 2) and capacity:  # Unified or data cache.
            if level == 2:
                max_l2 = max(max_l2, capacity)
            elif level == 3:
                for i in range(count):
                    pos = offset + cache.size + i * affinity.size
                    mask, group = affinity.unpack_from(buf, pos)
                    for lp in range(mask.bit_length()):
                        if mask & (1 << lp):
                            l3[group, lp] = capacity
        offset += length
    return max_l2, l3


def run_cph_worker_pin_child_mode(mode: str, exe_path: str) -> int:
    """Run one generated CphCycleBenchmarkWorker placement/QoS mode on Windows ARM64."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    cpuset_only = mode == "cpuset_only_exclude_fastest"
    if cpuset_only and (
        getattr(k32, "SetProcessDefaultCpuSets", None) is None
        or getattr(k32, "GetProcessDefaultCpuSets", None) is None
    ):
        print(
            json.dumps(
                {
                    "skipped": True,
                    "mode": mode,
                    "reason": "no_process_default_cpu_sets",
                }
            )
        )
        return 0

    try:
        info = query_windows_own_group_cpus(all_groups=cpuset_only)
    except RuntimeError as exc:
        sys.stderr.write(f"GetSystemCpuSetInformation failed for {mode}: {exc}\n")
        return 91
    if info is None or not info[1]:
        sys.stderr.write(
            f"GetSystemCpuSetInformation unavailable or empty for {mode}\n"
        )
        return 92

    own_grp, gcpus = info
    if mode in ("full", "keep_qos"):
        sel = list(gcpus)
    elif mode == "exclude_fastest":
        if len(gcpus) < 2:
            print(
                json.dumps(
                    {"skipped": True, "mode": mode, "reason": "fewer_than_2_cpus"}
                )
            )
            return 0
        top = max(gcpus, key=lambda e: (e[3], e[4], e[1], e[2]))
        sel = [e for e in gcpus if (e[1], e[2]) != (top[1], top[2])]
    elif mode == "cpuset_only_exclude_fastest":
        if len(gcpus) < 2:
            print(
                json.dumps(
                    {"skipped": True, "mode": mode, "reason": "fewer_than_2_cpus"}
                )
            )
            return 0
        tiers = sorted({(e[3], e[4]) for e in gcpus})
        if len(tiers) >= 2:
            sel = [e for e in gcpus if (e[3], e[4]) != tiers[-1]]
        else:
            sel = [min(gcpus, key=lambda e: (e[3], e[4], e[1], e[2]))]
    elif mode == "mixed_class":
        if len(gcpus) < 2:
            print(
                json.dumps(
                    {"skipped": True, "mode": mode, "reason": "fewer_than_2_cpus"}
                )
            )
            return 0
        top = max(gcpus, key=lambda e: (e[3], e[4], e[1], e[2]))
        excl = [e for e in gcpus if (e[1], e[2]) != (top[1], top[2])]
        pair: list[tuple[int, int, int, int, int, int]] = []
        for pool in (excl, gcpus):
            for pe in pool:
                for le in pool:
                    if (pe[3], pe[4]) > (le[3], le[4]) and le[2] > pe[2]:
                        pair = [le, pe]
                        break
                if pair:
                    break
            if not pair:
                for pe in pool:
                    for le in pool:
                        if (pe[3], pe[4]) > (le[3], le[4]):
                            pair = [le, pe]
                            break
                    if pair:
                        break
            if pair:
                break
        if not pair:
            print(
                json.dumps(
                    {
                        "skipped": True,
                        "mode": mode,
                        "reason": "homogeneous_cpu_classes",
                    }
                )
            )
            return 0
        sel = pair
    else:
        return 94

    mask_bits = 0 if cpuset_only else sum(1 << e[2] for e in sel)
    set_ids = [e[5] for e in sel]

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [
            ("Version", ctypes.c_uint32),
            ("ControlMask", ctypes.c_uint32),
            ("StateMask", ctypes.c_uint32),
        ]

    set_pi = getattr(k32, "SetProcessInformation", None)
    if set_pi is not None:
        set_pi.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        set_pi.restype = ctypes.c_int
        zero_pts = PowerThrottlingState(1, 0, 0)
        set_pi(
            ctypes.c_void_p(-1),
            4,
            ctypes.byref(zero_pts),
            ctypes.sizeof(zero_pts),
        )

    worst = min(sel, key=lambda e: (e[3], e[4], e[1], e[2]))
    with tempfile.TemporaryDirectory() as td:
        rep_path = os.path.join(td, "worker_report.txt")
        child_args = (
            [exe_path, "-", "-", rep_path]
            if cpuset_only
            else [exe_path, str(worst[1]), str(worst[2]), rep_path]
        )
        rc, lerr = spawn_windows_child_with_verified_group_affinity(
            child_args,
            own_grp,
            mask_bits,
            set_ids,
            40000,
            cpuset_only=cpuset_only,
            create_no_window=True,
            keep_qos_env=(mode == "keep_qos"),
        )
        if lerr is not None:
            sys.stderr.write(
                f"cph_worker_pin_test ({mode}) launch failed ({rc}): {lerr}\n"
            )
            return rc
        if rc != 0 or not os.path.exists(rep_path):
            sys.stderr.write(f"cph_worker_pin_test ({mode}) failed ({rc})\n")
            return 3
        with open(rep_path, encoding="utf-8") as rfh:
            rep_txt = rfh.read()

    m = re.search(
        r"init_group=(\d+)\s+group=(\d+)\s+lp=(\d+)\s+"
        r"mask=0x([0-9a-fA-F]+)\s+qos_known=(\d+)\s+"
        r"qos_status=0x([0-9a-fA-F]+)\s+qos_retlen=(\d+)\s+"
        r"qos_ctrl=(\d+)\s+qos_state=(\d+)\s+working_set=(\d+)",
        rep_txt,
    )
    if not m:
        sys.stderr.write(f"Missing worker telemetry ({mode}): {rep_txt}\n")
        return 4
    if not cpuset_only and int(m.group(1)) != own_grp:
        sys.stderr.write(f"Unexpected child init_group={m.group(1)} vs {own_grp}\n")
        return 8
    obs_g, obs_lp = int(m.group(2)), int(m.group(3))
    obs_mask = int(m.group(4), 16)
    obs_qk = int(m.group(5))
    obs_qst = int(m.group(6), 16)
    obs_qrl = int(m.group(7))
    obs_qc, obs_qs = int(m.group(8)), int(m.group(9))
    if obs_mask != (1 << obs_lp):
        sys.stderr.write(
            f"Generated worker ({mode}) thread mask 0x{obs_mask:x} "
            f"did not single-pin lp={obs_lp}\n"
        )
        return 5
    max_l2, l3 = query_windows_worker_caches(k32)
    asymmetric = len(set(l3.values())) > 1
    prefer_large = int(m.group(10)) > max_l2

    # Asymmetric workers are selected on the caller before thread creation.
    # A deliberate single-CPU caller pin then narrows the process CPU set.
    candidates = [worst] if asymmetric and not cpuset_only else sel

    def worker_rank(cpu):
        cache = l3.get((cpu[1], cpu[2]), 0) if asymmetric else 0
        return cpu[3], bool(cache), cache if prefer_large else -cache, cpu[4]

    best_tier = max(map(worker_rank, candidates))
    best = [cpu for cpu in candidates if worker_rank(cpu) == best_tier]
    best_gps_lps = [(cpu[1], cpu[2]) for cpu in best]
    best_lps = [cpu[2] for cpu in best]
    if (obs_g, obs_lp) not in best_gps_lps:
        sys.stderr.write(
            f"Generated worker ({mode}) picked (group={obs_g}, lp={obs_lp}), "
            f"expected one of best tier {best_gps_lps} (all={sel})\n"
        )
        return 5
    qos_skip_reason = None
    if obs_qk == 1:
        if mode == "keep_qos":
            if (obs_qc & 1) != 0:
                sys.stderr.write(
                    "Expected PERFECT_HASH_KEEP_OS_QOS=1 to skip HighQoS, "
                    f"got ctrl={obs_qc}\n"
                )
                return 6
        elif (obs_qc & 1) != 1 or (obs_qs & 1) != 0:
            sys.stderr.write(
                f"Expected worker HighQoS (1, 0), got ({obs_qc}, {obs_qs})\n"
            )
            return 7
    else:
        unsupported_nt = {0xC0000002, 0xC0000003, 0xC00000BB}
        if obs_qst not in unsupported_nt:
            sys.stderr.write(
                f"Unexpected NtQueryInformationThread(49) failure ({mode}): "
                f"status=0x{obs_qst:08x}, retlen={obs_qrl}\n"
            )
            return 13
        qos_skip_reason = f"unsupported_thread_qos_readback_ntstatus_0x{obs_qst:08x}"

    out_rec: dict[str, object] = {
        "skipped": False,
        "mode": mode,
        "group": obs_g,
        "lp": obs_lp,
        "best_lps": best_lps,
        "qos_known": bool(obs_qk),
    }
    if qos_skip_reason is not None:
        out_rec["qos_skipped"] = True
        out_rec["qos_skip_reason"] = qos_skip_reason
    print(json.dumps(out_rec))
    return 0


def run_verify_cph_worker_pin(argv: list[str]) -> int:
    """Orchestrate isolated generated-worker pinning/QoS checks on Windows ARM64."""
    exe_path = argv[0]
    require_qos = (
        len(argv) >= 2 and argv[1] in ("1", "ON", "TRUE", "True")
    ) or os.environ.get("PERFECTHASH_TEST_REQUIRE_WIN_QOS_READBACK") == "1"
    required_modes = {"full", "keep_qos"}
    for mode in (
        "full",
        "exclude_fastest",
        "cpuset_only_exclude_fastest",
        "mixed_class",
        "keep_qos",
    ):
        p = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--verify-cph-worker-pin-child",
                mode,
                exe_path,
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        if p.returncode != 0:
            sys.stderr.write(f"Mode {mode} failed ({p.returncode}):\n{p.stdout}\n")
            return p.returncode
        lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
        if not lines:
            sys.stderr.write(f"Mode {mode} produced no JSON result\n")
            return 10
        try:
            res = json.loads(lines[-1])
        except ValueError:
            sys.stderr.write(f"Mode {mode} produced invalid JSON:\n{p.stdout}\n")
            return 11
        if res.get("skipped"):
            if mode in required_modes:
                sys.stderr.write(
                    f"Required worker mode {mode} unexpectedly skipped: {res}\n"
                )
                return 9
            if not res.get("reason"):
                sys.stderr.write(f"Skipped worker mode {mode} missing reason: {res}\n")
                return 12
        elif not res.get("qos_known"):
            if require_qos and mode in required_modes:
                sys.stderr.write(
                    f"Required Windows ARM64 CI gate mode {mode} did not observe "
                    f"worker thread QoS readback: {res}\n"
                )
                return 14
            if not (res.get("qos_skipped") and res.get("qos_skip_reason")):
                sys.stderr.write(
                    f"Worker mode {mode} omitted QoS readback without skip "
                    f"reason: {res}\n"
                )
                return 15
            print(f"CAPABILITY_SKIP ({mode}): {res['qos_skip_reason']}")
    return 0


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

    def query_x86_cpuid_hybrid_bit() -> bool | None:
        if len(EXE) > 1 or platform.machine().lower() not in (
            "x86_64",
            "amd64",
            "i386",
            "i686",
        ):
            return None
        # push rbx/ebx; xor eax,eax; cpuid; cmp eax,7; jb .no;
        # mov eax,7; xor ecx,ecx; cpuid; mov eax,edx; jmp .done;
        # .no: xor eax,eax; .done: pop rbx/ebx; ret
        stub = (
            b"\x53\x31\xc0\x0f\xa2\x83\xf8\x07\x72\x0d"
            b"\xb8\x07\x00\x00\x00\x31\xc9\x0f\xa2\x89\xd0\xeb\x02"
            b"\x31\xc0\x5b\xc3"
        )
        buf = None
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            mprotect = getattr(libc, "mprotect", None)
            if mprotect is None:
                return None
            mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            mprotect.restype = ctypes.c_int
            buf = mmap.mmap(-1, mmap.PAGESIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            buf.write(stub)
            addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
            if (
                mprotect(
                    ctypes.c_void_p(addr),
                    mmap.PAGESIZE,
                    mmap.PROT_READ | mmap.PROT_EXEC,
                )
                != 0
            ):
                return None
            try:
                fn = ctypes.CFUNCTYPE(ctypes.c_uint32)(addr)
                edx = int(fn())
            finally:
                mprotect(
                    ctypes.c_void_p(addr),
                    mmap.PAGESIZE,
                    mmap.PROT_READ | mmap.PROT_WRITE,
                )
            return bool(edx & (1 << 15))
        except OSError:
            return None
        finally:
            if buf is not None:
                buf.close()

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
            # Without sysfs PMU core lists, only an x86 host with the CPUID
            # leaf 7 EDX[15] Hybrid feature bit set classifies P/E cores via
            # CPUID leaf 0x1a; non-hybrid x86 hosts keep sysfs ranking.
            if (
                is_x86
                and (max_cpuid_level is None or max_cpuid_level >= 0x1A)
                and query_x86_cpuid_hybrid_bit() is not False
            ):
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
        l3_by_cpu: dict[int, int] = {}
        all_l3: set[int] = set()
        for cpu in range(max(allowed_cpus) + 1):
            cbase = f"/sys/devices/system/cpu/cpu{cpu}/cache"
            for idx in range(8):
                lvl = read_linux_sysfs_str(f"{cbase}/index{idx}/level")
                if not lvl:
                    break
                ctype = read_linux_sysfs_str(f"{cbase}/index{idx}/type")
                if lvl == "3" and ctype in ("Data", "Unified"):
                    raw = read_linux_sysfs_str(f"{cbase}/index{idx}/size")
                    mult = (
                        1024
                        if raw.endswith(("K", "k"))
                        else (1048576 if raw.endswith(("M", "m")) else 1)
                    )
                    digits = raw.rstrip("KkMm")
                    if digits.isdigit() and int(digits) > 0:
                        sz = int(digits) * mult
                        all_l3.add(sz)
                        if cpu in allowed_cpus:
                            l3_by_cpu[cpu] = sz
        if len(all_l3) > 1:
            # Asymmetric L3 (e.g. dual-CCD X3D): --keys=256 fits in L2 so
            # RtlSelectPreferredAffinityForWorkingSet prefers the smaller L3
            # slice within the top core tier, breaking ties by highest CPPC
            # and lowest CPU index.
            is_amd = False
            try:
                with open("/proc/cpuinfo", encoding="utf-8") as fh:
                    is_amd = "AuthenticAMD" in fh.read()
            except OSError:
                pass
            have_pmu = any(
                parse_linux_cpu_list_file(p) is not None
                for p in (
                    "/sys/devices/cpu_core/cpus",
                    "/sys/devices/cpu_atom/cpus",
                    "/sys/devices/cpu_lowpower/cpus",
                )
            )
            cppcs = {
                c: read_linux_sysfs_u64(
                    f"/sys/devices/system/cpu/cpu{c}/acpi_cppc/highest_perf"
                )
                for c in allowed_cpus
            }
            all_cppc = all(v is not None for v in cppcs.values())

            def asym_key(c: int) -> tuple[int, int, int, int, int]:
                t, cap, freq, cppc = ranks[c]
                tier = t if (have_pmu or is_amd) else (cap or freq or cppc)
                l3 = l3_by_cpu.get(c, 0)
                has_l3 = 1 if l3 > 0 else 0
                sched = int(cppcs[c] or 0) if all_cppc else 0
                return (tier, has_l3, -l3 if l3 else 0, sched, -c)

            return max(allowed_cpus, key=asym_key)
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

        is_x86_host = len(EXE) == 1 and platform.machine().lower() in (
            "x86_64",
            "amd64",
            "i386",
            "i686",
        )
        if is_x86_host and query_x86_cpuid_hybrid_bit() is not False:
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

    def run_windows_policy_child(
        mode: str,
        *bench_args: str,
        env: dict[str, str] | None = None,
        timeout: int = 60,
    ) -> tuple[dict[str, int | bool | str], subprocess.CompletedProcess[str]]:
        inner_wait_ms = max(5, timeout - 15) * 1000
        with tempfile.TemporaryDirectory() as meta_dir:
            meta_path = os.path.join(meta_dir, "win_policy_meta.json")
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--win-child-helper",
                    mode,
                    meta_path,
                    str(inner_wait_ms),
                    *EXE,
                    *bench_args,
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                env=ENV if env is None else env,
            )
            if not os.path.exists(meta_path):
                raise AssertionError(
                    f"Windows policy helper ({mode}) exited ({proc.returncode}) "
                    f"without writing metadata:\n{proc.stdout}"
                )
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
        if meta.get("error"):
            raise AssertionError(
                f"Windows policy helper ({mode}) failed ({proc.returncode}): "
                f"{meta['error']}\n{proc.stdout}"
            )
        return meta, proc

    mt_env = dict(os.environ, PERFECT_HASH_ONLINE_MAX_CONCURRENCY="2")
    mt_env.pop("PERFECT_HASH_KEEP_OS_QOS", None)

    linux_caller_cpus = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    )
    linux_missing_topo_msg = (
        "Unable to determine performance core on Linux without "
        "core-type or frequency/capacity topology (use --pin-cpu=N)."
    )
    win_missing_pcore_msg = (
        "Unable to select or pin a permitted performance core on Windows."
    )
    win_has_cpu_sets_api, win_fallback_pin_cpu = query_windows_fallback_pin_cpu()

    pcore_proc = subprocess.run(
        [*EXE, "--keys=256", "--pin-pcore", *fast],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=60,
        env=ENV,
    )
    win_detected_pin_cpu = (
        win_fallback_pin_cpu if win_fallback_pin_cpu is not None else 0
    )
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
                for win_mode in (
                    "full_pcore",
                    "exclude_fastest_pcore",
                    "thread_only_exclude_fastest_pcore",
                    "cpuset_only_exclude_fastest_pcore",
                    "mixed_class_pcore",
                ):
                    w_meta, w_proc = run_windows_policy_child(
                        win_mode, "--keys=256", "--pin-pcore", *fast
                    )
                    if not w_meta.get("supported") or w_meta.get("skipped"):
                        continue
                    if w_proc.returncode != 0:
                        raise AssertionError(
                            f"Windows {win_mode} --pin-pcore failed "
                            f"({w_proc.returncode}, meta={w_meta}):\n{w_proc.stdout}"
                        )
                    w_lk, w_cpu = parse_lookup_affinity(w_proc.stdout)
                    exp_pcore = int(w_meta["expected_pcore"])
                    if w_lk != 1 or w_cpu != exp_pcore:
                        raise AssertionError(
                            f"Windows {win_mode} --pin-pcore selected CPU "
                            f"{w_cpu} (lk={w_lk}), expected {exp_pcore} "
                            f"(meta={w_meta}):\n{w_proc.stdout}"
                        )
                for rej_mode in (
                    "thread_only_reject_excluded_cpu",
                    "cpuset_only_reject_excluded_cpu",
                ):
                    w_rej_meta, w_rej_proc = run_windows_policy_child(
                        rej_mode,
                        "--keys=256",
                        WIN_EXCLUDED_PIN_PLACEHOLDER,
                        *fast,
                    )
                    if w_rej_meta.get("supported") and not w_rej_meta.get("skipped"):
                        if w_rej_proc.returncode == 0:
                            raise AssertionError(
                                f"Expected --pin-cpu ({rej_mode}) on excluded CPU "
                                f"({w_rej_meta.get('excluded_cpu')}) to fail "
                                f"(meta={w_rej_meta}):\n{w_rej_proc.stdout}"
                            )
                        if (
                            "excluded by process/thread affinity"
                            not in w_rej_proc.stdout.lower()
                            and "setthreadaffinitymask failed"
                            not in w_rej_proc.stdout.lower()
                        ):
                            raise AssertionError(
                                f"Expected exclusion diagnostic ({rej_mode}) for "
                                f"--pin-cpu={w_rej_meta.get('excluded_cpu')}:\n"
                                f"{w_rej_proc.stdout}"
                            )
            win_detected_pin_cpu = pcore_cpu
    elif (
        sys.platform.startswith("linux")
        and len(linux_caller_cpus) >= 2
        and not linux_has_distinguishing_or_homogeneous_topology(linux_caller_cpus)
        and linux_missing_topo_msg in pcore_proc.stdout
    ) or (
        sys.platform == "win32"
        and not win_has_cpu_sets_api
        and win_missing_pcore_msg in pcore_proc.stdout
    ):
        pass
    else:
        raise AssertionError(
            f"--pin-pcore failed unexpectedly ({pcore_proc.returncode}):\n"
            f"{pcore_proc.stdout}"
        )

    # Deterministic multi-threaded solve vs 1-CPU lookup affinity checks use an
    # explicitly permitted --pin-cpu on Linux/Windows (--pin-pcore on macOS).
    if sys.platform.startswith("linux"):
        explicit_cpu = linux_caller_cpus[-1]
        explicit_pin_flag = f"--pin-cpu={explicit_cpu}"
    elif sys.platform == "win32":
        explicit_cpu = win_detected_pin_cpu
        explicit_pin_flag = f"--pin-cpu={explicit_cpu}"
    else:
        explicit_cpu = -1
        explicit_pin_flag = "--pin-pcore"

    if sys.platform == "win32":
        w_mt_meta, w_mt_proc = run_windows_policy_child(
            "full_mt", "--keys=1024", WIN_PIN_PLACEHOLDER, *fast, env=mt_env
        )
        if w_mt_meta.get("supported") and not w_mt_meta.get("skipped"):
            if w_mt_proc.returncode != 0:
                raise AssertionError(
                    f"Windows full_mt pinned run failed ({w_mt_proc.returncode}, "
                    f"meta={w_mt_meta}):\n{w_mt_proc.stdout}"
                )
            explicit_cpu = int(w_mt_meta["pin_cpu"])
            explicit_pin_flag = f"--pin-cpu={explicit_cpu}"
            out_pin_mt = w_mt_proc.stdout
            lookup_cpus, pinned_cpu = parse_lookup_affinity(out_pin_mt)
            solve_caller_cpus = parse_solve_caller_affinity(out_pin_mt)
            exp_full_cnt = int(w_mt_meta["permitted_count"])
            if (
                lookup_cpus != 1
                or pinned_cpu != explicit_cpu
                or solve_caller_cpus != exp_full_cnt
            ):
                raise AssertionError(
                    f"Expected Windows full_mt solve_caller={exp_full_cnt} & "
                    f"1-CPU lookup on cpu {explicit_cpu}, got "
                    f"solve_caller={solve_caller_cpus}, lookup={lookup_cpus}, "
                    f"cpu={pinned_cpu}:\n{out_pin_mt}"
                )
            w_pil_meta, w_pil_proc = run_windows_policy_child(
                "full_mt",
                "--keys=1024",
                "--compact-pilot",
                WIN_PIN_PLACEHOLDER,
                *fast,
                env=mt_env,
            )
            if w_pil_proc.returncode != 0:
                raise AssertionError(
                    f"Windows full_mt compact-pilot failed ({w_pil_proc.returncode}):\n"
                    f"{w_pil_proc.stdout}"
                )
            pil_lk, pil_pin = parse_lookup_affinity(w_pil_proc.stdout)
            pil_solve = parse_solve_caller_affinity(w_pil_proc.stdout)
            exp_pil_pin = int(w_pil_meta["pin_cpu"])
            if pil_lk != 1 or pil_pin != exp_pil_pin or pil_solve != 1:
                raise AssertionError(
                    "Expected Windows single-shard --compact-pilot solve & lookup "
                    f"on 1 pinned CPU ({exp_pil_pin}), got solve={pil_solve}, "
                    f"lookup=({pil_lk}, {pil_pin}):\n{w_pil_proc.stdout}"
                )
            w2_meta, w2_proc = run_windows_policy_child(
                "two_cpu_mt", "--keys=1024", WIN_PIN_PLACEHOLDER, *fast, env=mt_env
            )
            if not w2_meta.get("skipped"):
                if w2_proc.returncode != 0:
                    raise AssertionError(
                        f"Windows two_cpu_mt failed ({w2_proc.returncode}, "
                        f"meta={w2_meta}):\n{w2_proc.stdout}"
                    )
                w2_lookup, w2_cpu = parse_lookup_affinity(w2_proc.stdout)
                w2_solve = parse_solve_caller_affinity(w2_proc.stdout)
                exp_w2_pin = int(w2_meta["pin_cpu"])
                if w2_solve != 2 or w2_lookup != 1 or w2_cpu != exp_w2_pin:
                    raise AssertionError(
                        "Expected Windows 2-CPU solve-caller mask & 1-CPU lookup "
                        f"on cpu {exp_w2_pin} (meta={w2_meta}), got "
                        f"solve_caller={w2_solve}, lookup={w2_lookup}, "
                        f"cpu={w2_cpu}:\n{w2_proc.stdout}"
                    )
        elif not win_has_cpu_sets_api and win_fallback_pin_cpu is None:
            out_no_fallback = run(
                "--keys=256", "--pin-cpu=0", *fast, expect_ok=False, env=mt_env
            )
            if win_missing_pcore_msg not in out_no_fallback:
                raise AssertionError(
                    "Expected Windows multi-group without CPU sets to reject "
                    f"--pin-cpu=0:\n{out_no_fallback}"
                )
        else:
            out_pin_mt = run("--keys=1024", explicit_pin_flag, *fast, env=mt_env)
            lookup_cpus, pinned_cpu = parse_lookup_affinity(out_pin_mt)
            solve_caller_cpus = parse_solve_caller_affinity(out_pin_mt)
            if (
                lookup_cpus != 1
                or pinned_cpu != explicit_cpu
                or solve_caller_cpus is None
                or solve_caller_cpus < 1
            ):
                raise AssertionError(
                    f"Unexpected fallback Windows affinity telemetry:\n{out_pin_mt}"
                )
    else:
        out_pin_mt = run("--keys=1024", explicit_pin_flag, *fast, env=mt_env)
        if "Lookup avg (PerfectHash):" not in out_pin_mt:
            raise AssertionError(
                f"Expected lookup output for multi-threaded {explicit_pin_flag}:\n"
                f"{out_pin_mt}"
            )
        if sys.platform.startswith("linux"):
            lookup_cpus, pinned_cpu = parse_lookup_affinity(out_pin_mt)
            solve_caller_cpus = parse_solve_caller_affinity(out_pin_mt)
            if lookup_cpus != 1 or pinned_cpu != explicit_cpu:
                raise AssertionError(
                    f"Expected 1-CPU lookup on cpu {explicit_cpu}, got "
                    f"lookup_cpus={lookup_cpus}, pinned_cpu={pinned_cpu}:\n"
                    f"{out_pin_mt}"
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
            if (
                pilot_lk_cpus != 1
                or pilot_lk_pin != explicit_cpu
                or pilot_solve_cpus != 1
            ):
                raise AssertionError(
                    "Expected single-shard --compact-pilot solve & lookup on 1 "
                    f"pinned CPU ({explicit_cpu}), got solve={pilot_solve_cpus}, "
                    f"lookup=({pilot_lk_cpus}, {pilot_lk_pin}):\n"
                    f"{out_pin_pilot_inline}"
                )
            if len(linux_caller_cpus) >= 2:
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

    out_keep_qos = run("--keys=256", "--keep-os-qos", *fast)
    if "Lookup avg (PerfectHash):" not in out_keep_qos:
        raise AssertionError(
            f"Expected lookup output with --keep-os-qos:\n{out_keep_qos}"
        )

    if sys.platform == "win32":
        k32_qos = ctypes.WinDLL("kernel32", use_last_error=True)
        get_proc_info = getattr(k32_qos, "GetProcessInformation", None)
        set_proc_info = getattr(k32_qos, "SetProcessInformation", None)
        if get_proc_info is not None and set_proc_info is not None:

            class PowerThrottlingState(ctypes.Structure):
                _fields_ = [
                    ("Version", ctypes.c_uint32),
                    ("ControlMask", ctypes.c_uint32),
                    ("StateMask", ctypes.c_uint32),
                ]

            class QosStartupInfoW(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("lpReserved", ctypes.c_wchar_p),
                    ("lpDesktop", ctypes.c_wchar_p),
                    ("lpTitle", ctypes.c_wchar_p),
                    ("dwX", ctypes.c_uint32),
                    ("dwY", ctypes.c_uint32),
                    ("dwXSize", ctypes.c_uint32),
                    ("dwYSize", ctypes.c_uint32),
                    ("dwXCountChars", ctypes.c_uint32),
                    ("dwYCountChars", ctypes.c_uint32),
                    ("dwFillAttribute", ctypes.c_uint32),
                    ("dwFlags", ctypes.c_uint32),
                    ("wShowWindow", ctypes.c_uint16),
                    ("cbReserved2", ctypes.c_uint16),
                    ("lpReserved2", ctypes.c_void_p),
                    ("hStdInput", ctypes.c_void_p),
                    ("hStdOutput", ctypes.c_void_p),
                    ("hStdError", ctypes.c_void_p),
                ]

            class QosProcessInfo(ctypes.Structure):
                _fields_ = [
                    ("hProcess", ctypes.c_void_p),
                    ("hThread", ctypes.c_void_p),
                    ("dwProcessId", ctypes.c_uint32),
                    ("dwThreadId", ctypes.c_uint32),
                ]

            get_proc_info.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            get_proc_info.restype = ctypes.c_int
            set_proc_info.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            set_proc_info.restype = ctypes.c_int
            k32_qos.CreateProcessW.argtypes = [
                ctypes.c_wchar_p,
                ctypes.c_wchar_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.POINTER(QosStartupInfoW),
                ctypes.POINTER(QosProcessInfo),
            ]
            k32_qos.CreateProcessW.restype = ctypes.c_int
            k32_qos.SetEnvironmentVariableW.argtypes = [
                ctypes.c_wchar_p,
                ctypes.c_wchar_p,
            ]
            k32_qos.SetEnvironmentVariableW.restype = ctypes.c_int
            k32_qos.ResumeThread.argtypes = [ctypes.c_void_p]
            k32_qos.ResumeThread.restype = ctypes.c_uint32
            k32_qos.WaitForSingleObject.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            k32_qos.WaitForSingleObject.restype = ctypes.c_uint32
            k32_qos.GetExitCodeProcess.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            k32_qos.GetExitCodeProcess.restype = ctypes.c_int
            k32_qos.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32_qos.TerminateProcess.restype = ctypes.c_int
            k32_qos.CloseHandle.argtypes = [ctypes.c_void_p]
            k32_qos.CloseHandle.restype = ctypes.c_int

            class QosSecurityAttributes(ctypes.Structure):
                _fields_ = [
                    ("nLength", ctypes.c_uint32),
                    ("lpSecurityDescriptor", ctypes.c_void_p),
                    ("bInheritHandle", ctypes.c_int),
                ]

            k32_qos.CreatePipe.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(QosSecurityAttributes),
                ctypes.c_uint32,
            ]
            k32_qos.CreatePipe.restype = ctypes.c_int
            k32_qos.SetHandleInformation.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
            ]
            k32_qos.SetHandleInformation.restype = ctypes.c_int
            k32_qos.CreateFileW.argtypes = [
                ctypes.c_wchar_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(QosSecurityAttributes),
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            k32_qos.CreateFileW.restype = ctypes.c_void_p
            k32_qos.PeekNamedPipe.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]
            k32_qos.PeekNamedPipe.restype = ctypes.c_int
            k32_qos.ReadFile.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]
            k32_qos.ReadFile.restype = ctypes.c_int

            def probe_benchmark_qos_transition(
                extra_args: tuple[str, ...],
                keep_env_val: str | None,
                preset_eco: bool,
            ) -> tuple[int, int]:
                prev_conc = os.environ.get("PERFECT_HASH_ONLINE_MAX_CONCURRENCY")
                k32_qos.SetEnvironmentVariableW(
                    "PERFECT_HASH_ONLINE_MAX_CONCURRENCY", "1"
                )
                k32_qos.SetEnvironmentVariableW(
                    "PERFECT_HASH_KEEP_OS_QOS", keep_env_val
                )
                r_pipe = ctypes.c_void_p()
                w_pipe = ctypes.c_void_p()
                nul_h = None
                try:
                    sa = QosSecurityAttributes(
                        ctypes.sizeof(QosSecurityAttributes), None, 1
                    )
                    if not k32_qos.CreatePipe(
                        ctypes.byref(r_pipe),
                        ctypes.byref(w_pipe),
                        ctypes.byref(sa),
                        0,
                    ):
                        raise AssertionError(
                            "CreatePipe failed for QoS probe "
                            f"(err={ctypes.get_last_error()})"
                        )
                    if not k32_qos.SetHandleInformation(r_pipe, 1, 0):
                        h_err = ctypes.get_last_error()
                        raise AssertionError(
                            f"SetHandleInformation(r_pipe) failed (err={h_err})"
                        )
                    raw_nul = k32_qos.CreateFileW(
                        "NUL",
                        0xC0000000,
                        3,
                        ctypes.byref(sa),
                        3,
                        0,
                        None,
                    )
                    invalid_handle = ctypes.c_void_p(-1).value
                    if not raw_nul or raw_nul == invalid_handle:
                        f_err = ctypes.get_last_error()
                        raise AssertionError(
                            f"CreateFileW(NUL) failed for QoS probe (err={f_err})"
                        )
                    nul_h = raw_nul

                    si = QosStartupInfoW()
                    si.cb = ctypes.sizeof(QosStartupInfoW)
                    si.dwFlags = 0x00000100  # STARTF_USESTDHANDLES
                    si.hStdInput = nul_h
                    si.hStdOutput = w_pipe
                    si.hStdError = nul_h
                    pi = QosProcessInfo()
                    # Colliding seeds keep perfecthash_benchmarks alive inside
                    # the solve loop after ConfigureBenchmarkExecutionQos() and
                    # the flushed startup banner, so we read ProcessPowerThrottling
                    # while the child is still live (Windows 11 24H2 clears
                    # EPROCESS power state during process exit).
                    cmd_str = subprocess.list2cmdline(
                        [
                            *EXE,
                            "--keys=256",
                            "--no-jit",
                            "--no-std-map-baselines",
                            "--seed1=1",
                            "--seed2=1",
                            "--seed3=0x1010",
                            "--max-solve-time=15",
                            *extra_args,
                        ]
                    )
                    cmd_buf = ctypes.create_unicode_buffer(cmd_str)
                    created = bool(
                        k32_qos.CreateProcessW(
                            None,
                            cmd_buf,
                            None,
                            None,
                            True,
                            0x08000004,  # CREATE_SUSPENDED | CREATE_NO_WINDOW
                            None,
                            None,
                            ctypes.byref(si),
                            ctypes.byref(pi),
                        )
                    )
                    c_err = ctypes.get_last_error()
                    k32_qos.CloseHandle(w_pipe)
                    w_pipe = ctypes.c_void_p()
                    k32_qos.CloseHandle(nul_h)
                    nul_h = None
                    if not created:
                        k32_qos.CloseHandle(r_pipe)
                        r_pipe = ctypes.c_void_p()
                        raise AssertionError(
                            f"CreateProcessW failed for QoS probe (err={c_err})"
                        )

                    def close_qos_child(pi_obj: QosProcessInfo) -> None:
                        k32_qos.TerminateProcess(pi_obj.hProcess, 0)
                        k32_qos.WaitForSingleObject(pi_obj.hProcess, 5000)
                        k32_qos.CloseHandle(pi_obj.hThread)
                        k32_qos.CloseHandle(pi_obj.hProcess)
                        if r_pipe.value:
                            k32_qos.CloseHandle(r_pipe)
                            r_pipe.value = None

                    init_qos = PowerThrottlingState(
                        1, 1 if preset_eco else 0, 1 if preset_eco else 0
                    )
                    if not set_proc_info(
                        pi.hProcess,
                        4,
                        ctypes.byref(init_qos),
                        ctypes.sizeof(init_qos),
                    ):
                        close_qos_child(pi)
                        raise AssertionError(
                            "SetProcessInformation failed on suspended QoS child"
                        )
                    pre_qos = PowerThrottlingState(1, 0, 0)
                    if not get_proc_info(
                        pi.hProcess,
                        4,
                        ctypes.byref(pre_qos),
                        ctypes.sizeof(pre_qos),
                    ):
                        close_qos_child(pi)
                        raise AssertionError(
                            "GetProcessInformation(pre) failed on QoS child"
                        )
                    exp_pre = (1, 1) if preset_eco else (0, 0)
                    got_pre = (
                        int(pre_qos.ControlMask & 1),
                        int(pre_qos.StateMask & 1),
                    )
                    if got_pre != exp_pre:
                        close_qos_child(pi)
                        raise AssertionError(
                            f"Unexpected pre-run QoS {got_pre}, wanted {exp_pre}"
                        )
                    if k32_qos.ResumeThread(pi.hThread) == 0xFFFFFFFF:
                        r_err = ctypes.get_last_error()
                        close_qos_child(pi)
                        raise AssertionError(
                            f"ResumeThread failed on QoS probe child (err={r_err})"
                        )

                    marker = b"PerfectHash benchmarks"
                    collected = bytearray()
                    deadline = time.monotonic() + 12.0
                    while len(collected) < len(marker) and time.monotonic() < deadline:
                        avail = ctypes.c_uint32(0)
                        if not k32_qos.PeekNamedPipe(
                            r_pipe, None, 0, None, ctypes.byref(avail), None
                        ):
                            break
                        if avail.value > 0:
                            chunk = (ctypes.c_char * min(int(avail.value), 512))()
                            n_read = ctypes.c_uint32(0)
                            if k32_qos.ReadFile(
                                r_pipe,
                                chunk,
                                ctypes.sizeof(chunk),
                                ctypes.byref(n_read),
                                None,
                            ):
                                collected.extend(chunk.raw[: n_read.value])
                                if marker in collected:
                                    break
                        if k32_qos.WaitForSingleObject(pi.hProcess, 5) != 0x00000102:
                            break

                    alive_before = k32_qos.WaitForSingleObject(pi.hProcess, 0)
                    live_qos = PowerThrottlingState(1, 0, 0)
                    ok_live = bool(
                        get_proc_info(
                            pi.hProcess,
                            4,
                            ctypes.byref(live_qos),
                            ctypes.sizeof(live_qos),
                        )
                    )
                    alive_after = k32_qos.WaitForSingleObject(pi.hProcess, 0)
                    close_qos_child(pi)
                    if (
                        marker not in collected
                        or alive_before != 0x00000102
                        or not ok_live
                        or alive_after != 0x00000102
                    ):
                        raise AssertionError(
                            "Live QoS probe child failed synchronization "
                            f"(banner={marker in collected}, "
                            f"alive_before={alive_before:#x}, "
                            f"ok_live={ok_live}, alive_after={alive_after:#x})"
                        )
                    return (
                        int(live_qos.ControlMask & 1),
                        int(live_qos.StateMask & 1),
                    )
                finally:
                    if w_pipe.value:
                        k32_qos.CloseHandle(w_pipe)
                    if nul_h:
                        k32_qos.CloseHandle(nul_h)
                    if r_pipe.value:
                        k32_qos.CloseHandle(r_pipe)
                    k32_qos.SetEnvironmentVariableW("PERFECT_HASH_KEEP_OS_QOS", None)
                    k32_qos.SetEnvironmentVariableW(
                        "PERFECT_HASH_ONLINE_MAX_CONCURRENCY", prev_conc
                    )

            cap_qos = PowerThrottlingState(1, 0, 0)
            cap_qos_supported = bool(
                get_proc_info(
                    ctypes.c_void_p(-1),
                    4,
                    ctypes.byref(cap_qos),
                    ctypes.sizeof(cap_qos),
                )
            )
            if not cap_qos_supported:
                cap_err = ctypes.get_last_error()
                if cap_err not in (50, 87):
                    raise AssertionError(
                        "Unexpected GetProcessInformation(ProcessPowerThrottling) "
                        f"probe failure (err={cap_err})"
                    )

            qos_cases = (
                ("default_high_qos", (), None, False, (1, 0)),
                ("keep_env_zero_high_qos", (), "0", False, (1, 0)),
                ("flag_keep_os_qos", ("--keep-os-qos",), None, False, (0, 0)),
                ("env_keep_os_qos", (), "1", False, (0, 0)),
                ("preserve_explicit_eco_qos", (), None, True, (1, 1)),
            )
            if cap_qos_supported:
                for qlabel, qargs, qenv, qeco, qwant in qos_cases:
                    qgot = probe_benchmark_qos_transition(qargs, qenv, qeco)
                    if qgot != qwant:
                        raise AssertionError(
                            f"Windows ProcessPowerThrottling mismatch for {qlabel}: "
                            f"got (ctrl, state)={qgot}, expected {qwant}"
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

    # Out-of-range, negative, or signed/wraparound --pin-cpu must fail cleanly.
    for bad_pin in ("999999", "-1", "-18446744073709551615", "+0"):
        run("--keys=256", f"--pin-cpu={bad_pin}", *fast, expect_ok=False)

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
        gb_neg = subprocess.run(
            [
                *EXE,
                "--gbench",
                "--pin-cpu=-18446744073709551615",
                "--benchmark_list_tests=true",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
            env=mt_env,
        )
        if gb_neg.returncode == 0:
            raise AssertionError(
                "Expected --gbench to reject negative wraparound --pin-cpu:\n"
                f"{gb_neg.stdout}"
            )
        if (
            sys.platform == "win32"
            and not win_has_cpu_sets_api
            and win_fallback_pin_cpu is None
        ):
            gb_no_fallback = subprocess.run(
                [
                    *EXE,
                    "--gbench",
                    "--pin-cpu=0",
                    "--benchmark_filter=^BM_Lookup_CRuntime_Scalar/MSR/1000/1000$",
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=30,
                env=mt_env,
            )
            if (
                gb_no_fallback.returncode == 0
                or win_missing_pcore_msg not in gb_no_fallback.stdout
            ):
                raise AssertionError(
                    "Expected --gbench on multi-group Windows without CPU sets "
                    f"to reject --pin-cpu=0:\n{gb_no_fallback.stdout}"
                )
            return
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
            win_gb_expected_solve_cpus: int | None = None
            win_gb_expected_pin_cpu = explicit_cpu
            if sys.platform == "win32":
                gb_win_args = (
                    "--gbench",
                    WIN_PIN_PLACEHOLDER,
                    f"--benchmark_filter={filter_re}",
                    "--benchmark_min_time=0.02s",
                    f"--benchmark_out={gb_json_path}",
                    "--benchmark_out_format=json",
                )
                gb_meta, gb_run = run_windows_policy_child(
                    "two_cpu_mt", *gb_win_args, env=mt_env, timeout=120
                )
                if gb_meta.get("supported") and gb_meta.get("skipped"):
                    gb_meta, gb_run = run_windows_policy_child(
                        "full_mt", *gb_win_args, env=mt_env, timeout=120
                    )
                if gb_meta.get("supported") and not gb_meta.get("skipped"):
                    win_gb_expected_solve_cpus = int(gb_meta["permitted_count"])
                    win_gb_expected_pin_cpu = int(gb_meta["pin_cpu"])
                else:
                    gb_cmd = [
                        *EXE,
                        "--gbench",
                        explicit_pin_flag,
                        f"--benchmark_filter={filter_re}",
                        "--benchmark_min_time=0.02s",
                        f"--benchmark_out={gb_json_path}",
                        "--benchmark_out_format=json",
                    ]
                    gb_run = subprocess.run(
                        gb_cmd,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        timeout=120,
                        env=mt_env,
                    )
            else:
                gb_cmd = [
                    *EXE,
                    "--gbench",
                    explicit_pin_flag,
                    f"--benchmark_filter={filter_re}",
                    "--benchmark_min_time=0.02s",
                    f"--benchmark_out={gb_json_path}",
                    "--benchmark_out_format=json",
                ]
                gb_run = subprocess.run(
                    gb_cmd,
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
                    f"Pinned --gbench failed ({gb_run.returncode}):\n{gb_run.stdout}"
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
                expected_gb_pin = (
                    win_gb_expected_pin_cpu if sys.platform == "win32" else explicit_cpu
                )
                lookup_row = by_name["BM_Lookup_CRuntime_Scalar/MSR/1000/1000"]
                lk_cpus = round(float(lookup_row.get("lookup_eligible_cpus", -1)))
                lk_pin = round(float(lookup_row.get("lookup_pinned_cpu", -1)))
                if lk_cpus != 1 or lk_pin != expected_gb_pin:
                    raise AssertionError(
                        f"Expected gbench lookup pinned to cpu {expected_gb_pin} "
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
                if use_linux_2cpu_gbench:
                    for solve_name in unpinned_solve_names:
                        srow = by_name[solve_name]
                        scpus = round(float(srow.get("solve_caller_eligible_cpus", -1)))
                        if scpus != 2:
                            raise AssertionError(
                                f"Expected gbench {solve_name} "
                                "solve_caller_eligible_cpus=2 "
                                f"under 2-CPU mask, got {scpus}: {srow}"
                            )
                elif sys.platform == "win32" and win_gb_expected_solve_cpus is not None:
                    for solve_name in unpinned_solve_names:
                        srow = by_name[solve_name]
                        scpus = round(float(srow.get("solve_caller_eligible_cpus", -1)))
                        if scpus != win_gb_expected_solve_cpus:
                            raise AssertionError(
                                f"Expected Windows gbench {solve_name} "
                                "solve_caller_eligible_cpus="
                                f"{win_gb_expected_solve_cpus}, "
                                f"got {scpus}: {srow}"
                            )


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--win-child-helper":
        sys.exit(run_windows_child_helper(sys.argv[2:]))
    if len(sys.argv) >= 4 and sys.argv[1] == "--verify-cph-worker-pin-child":
        sys.exit(run_cph_worker_pin_child_mode(sys.argv[2], sys.argv[3]))
    if len(sys.argv) >= 3 and sys.argv[1] == "--verify-cph-worker-pin":
        sys.exit(run_verify_cph_worker_pin(sys.argv[2:]))
    main()

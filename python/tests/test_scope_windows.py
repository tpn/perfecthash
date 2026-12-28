# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import ctypes as ct
import platform
import subprocess
import sys
from unittest.mock import Mock

import pytest

from perfecthash.scope.windows import Process, _ThreadEntry, open_process


def test_snapshot_decodes_only_live_x64_contexts() -> None:
    if ct.sizeof(ct.c_void_p) != 8:
        pytest.skip("x64 thread context")
    # Verify the Win64 structure layout independently of the field declarations.
    assert ct.sizeof(_ThreadEntry) == 120
    assert _ThreadEntry.context.offset == 112
    context = (ct.c_uint64 * 32)()
    context[-1] = 0x7FFE_0123_4567
    thread = _ThreadEntry()
    thread.context_size = ct.sizeof(context)
    assert thread.ip() == 0
    thread.context = ct.addressof(context)
    assert thread.ip() == context[-1]
    thread.flags = 1  # terminated
    assert thread.ip() == 0
    thread.flags = 0
    thread.context_size -= 1
    assert thread.ip() == 0


@pytest.fixture
def kernel() -> Mock:
    kernel = Mock()
    kernel.PssCaptureSnapshot.return_value = 0
    kernel.PssWalkMarkerCreate.return_value = 0
    kernel.PssWalkMarkerFree.return_value = 0
    kernel.PssFreeSnapshot.return_value = 0
    kernel.GetCurrentProcess.return_value = -1
    return kernel


def test_failed_walk_releases_marker_and_local_snapshot(kernel: Mock) -> None:
    kernel.PssWalkSnapshot.return_value = 6  # ERROR_INVALID_HANDLE
    with pytest.raises(OSError):
        Process(kernel, 17).snapshot()
    kernel.PssWalkMarkerFree.assert_called_once()
    kernel.PssFreeSnapshot.assert_called_once()
    assert kernel.PssFreeSnapshot.call_args.args[0] == -1


@pytest.mark.parametrize("pid", [-1, 0, 1 << 32])
def test_invalid_pid(pid: int) -> None:
    with pytest.raises(ValueError, match="invalid PID"), open_process(pid):
        pytest.fail("invalid PID opened")


@pytest.mark.skipif(
    sys.platform != "win32" or platform.machine().lower() != "amd64",
    reason="native Windows x64 required",
)
def test_snapshot_live_target() -> None:
    command = [sys.executable, "-c", "print(1,flush=True); input()"]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        assert child.stdout and child.stdout.readline().strip() == b"1"
        with open_process(child.pid) as target:
            assert target.alive()
            ips = target.snapshot()
            assert ips and all(ip > 0 for ip in ips)
            child.communicate(b"\n", timeout=5)
            assert child.returncode == 0
            assert not target.alive()
            assert target.snapshot() == ()


def test_missing_threads_after_exit_is_an_empty_sample(kernel: Mock) -> None:
    kernel.PssWalkSnapshot.return_value = 1168  # ERROR_NOT_FOUND
    kernel.WaitForSingleObject.return_value = 0
    assert Process(kernel, 17).snapshot() == ()
    kernel.WaitForSingleObject.return_value = 258
    with pytest.raises(OSError):
        Process(kernel, 17).snapshot()

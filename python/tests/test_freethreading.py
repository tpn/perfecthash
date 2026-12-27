# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import os
import sys
import sysconfig
import threading
from types import ModuleType

import pytest
import typer
from typer.testing import CliRunner

from perfecthash import _freethreading as ft
from perfecthash import cli


def test_runtime() -> None:
    info = ft.RuntimeThreadingInfo.current()
    assert info.free_threaded_build == bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    if sys._xoptions.get("gil") == "0" or os.getenv("PYTHON_GIL") == "0":
        assert info.free_threaded_build
        # The project also targets Python 3.12, which lacks this probe.
        if sys.version_info >= (3, 13):
            assert not sys._is_gil_enabled()
        assert not info.gil_enabled
    if info.gil_enabled:
        assert info.worker_threads == 1
        with pytest.raises(RuntimeError, match=r"capture.*python3.14t -X gil=0"):
            ft.require_free_threading("capture")
    else:
        assert "NOGIL" in info.badge_text
        assert info.worker_threads == min(
            getattr(os, "process_cpu_count", os.cpu_count)() or os.cpu_count() or 4, 16
        )
        ft.require_free_threading()
    assert ft.default_worker_threads(32) == 32
    with pytest.raises(ValueError):
        ft.default_worker_threads(0)


def test_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(sys, "_is_gil_enabled", raising=False)
    assert ft.is_gil_enabled()


def test_workers() -> None:
    barrier = threading.Barrier(16, timeout=15)

    def run(n: int) -> tuple[int, int]:
        barrier.wait()
        return n, threading.get_ident()

    with ft.ParallelChunkExecutor(16) as pool:
        results = pool.map(run, range(16))
        assert [n for n, _ in results] == list(range(16))
        assert len({worker for _, worker in results}) == 16
        with pytest.raises(ZeroDivisionError):
            pool.map(lambda n: 1 / n, [1, 0, 2])
        assert pool.map(str, range(2)) == ["0", "1"]
    with pytest.raises(RuntimeError):
        pool.map(str, [1])


def test_dynamic_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    def example() -> None:
        typer.echo("loaded")

    try:
        with monkeypatch.context() as patch:
            for name in ("scope", "bolt"):
                module = ModuleType(f"perfecthash.{name}.cli")
                app = typer.Typer()
                app.command()(example)
                patch.setattr(module, "app", app, raising=False)
                patch.setitem(sys.modules, module.__name__, module)
            importlib.reload(cli)
            for name in ("scope", "bolt"):
                result = CliRunner().invoke(cli.app, [name, "example"])
                assert result.exit_code == 0 and "loaded" in result.stdout
    finally:
        importlib.reload(cli)

# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Runtime probes and ordered CPU workers shared by the capture tools."""

from __future__ import annotations

import os
import platform
import sys
import sysconfig
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from types import TracebackType
from typing import Self

from pydantic import BaseModel, ConfigDict


def is_gil_enabled() -> bool:
    probe = getattr(sys, "_is_gil_enabled", None)
    return True if probe is None else bool(probe())


def is_free_threaded_build() -> bool:
    return sysconfig.get_config_var("Py_GIL_DISABLED") in (1, "1")


def require_free_threading(context: str = "perfecthash server") -> None:
    if not is_free_threaded_build() or is_gil_enabled():
        raise RuntimeError(
            f"{context} requires a free-threaded build with the GIL disabled. "
            "Use python3.14t -X gil=0, python3.15t -X gil=0 or "
            "uv run --python 3.14t python -X gil=0."
        )


def default_worker_threads(requested: int | None = None) -> int:
    if requested is not None:
        if requested < 1:
            raise ValueError("worker count must be positive")
        return requested
    if is_gil_enabled():
        return 1
    available = getattr(os, "process_cpu_count", os.cpu_count)
    return min(available() or os.cpu_count() or 4, 16)


class RuntimeThreadingInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    python_version: str
    abiflags: str
    free_threaded_build: bool
    gil_enabled: bool
    worker_threads: int
    badge_text: str

    @classmethod
    def current(cls, workers: int | None = None) -> Self:
        version = platform.python_version()
        flags = getattr(sys, "abiflags", "")
        free = is_free_threaded_build()
        gil = is_gil_enabled()
        count = default_worker_threads(workers)
        badge = (
            f"{platform.python_implementation()} {version}{'t' if free else ''}"
            f" · {'GIL' if gil else 'NOGIL'} · {count}T"
        )
        return cls(
            python_version=version,
            abiflags=flags,
            free_threaded_build=free,
            gil_enabled=gil,
            worker_threads=count,
            badge_text=badge,
        )


class ParallelChunkExecutor:
    """Share a pool across reductions. Results follow input order."""

    def __init__(self, workers: int | None = None) -> None:
        self.workers = default_worker_threads(workers)
        self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="ph-chunk")

    def map[T, R](self, fn: Callable[[T], R], chunks: Iterable[T]) -> list[R]:
        return list(self._pool.map(fn, chunks))

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.shutdown()

# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Target discovery, symbol association and capture operations for the viewer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .server import ScopeLiveServer


@dataclass(frozen=True, slots=True)
class ProcessSummary:
    pid: int
    name: str
    exe_path: str = ""
    arch: str = "x64"
    parent_pid: int = 0
    session_id: int = 0
    is_self: bool = False
    attachable: bool = True
    hook_eligible: bool = True


@dataclass(frozen=True, slots=True)
class ModuleSummary:
    module_index: int
    name: str
    path: str
    base_va: int
    byte_size: int
    build_id: str = ""
    codeview_guid: str = ""
    codeview_age: int = 0
    embedded_pdb_path: str = ""
    resolved_pdb_path: str = ""
    pdb_status: str = "none"
    function_count: int = 0
    named_function_count: int = 0


@dataclass(frozen=True, slots=True)
class CaptureConfigRequest:
    pid: int
    capture_backend: str = "hook"
    counter_mode: str = "ring_simd"
    granularity: str = "entry"
    module_paths: tuple[str, ...] = ()
    symbol_filter: str = ""
    max_functions: int = 16384
    epoch_ms: int = 10


@dataclass(frozen=True, slots=True)
class LiveCaptureStatus:
    active: bool
    pid: int | None = None
    target_name: str = ""
    platform: str = ""
    capture_backend: str = "none"
    supports_live_toggle: bool = False
    counter_mode: str = "ring_simd"
    granularity: str = "entry"
    candidate_functions: int = 0
    hooked_functions: int = 0
    hotpatched_functions: int = 0
    skipped_functions: int = 0
    skipped_reasons: dict[str, int] = field(default_factory=dict)
    total_events: int = 0
    ring_drops: int = 0
    last_drain_ns: int = 0
    message: str = ""
    registration_drops: int = 0
    saturated_counts: int = 0
    incomplete_tail: bool = False


@dataclass(frozen=True, slots=True)
class DurationSpikeStat:
    ordinal: int
    symbol: str
    module: str
    entry_va: int
    call_count: int
    total_ns: int
    mean_ns: float
    max_ns: int


@runtime_checkable
class ScopeTargetController(Protocol):
    """Supply snapshots to a ScopeLiveServer without a platform dependency.

    The server serializes controller requests. Implementations synchronize
    snapshots with their capture worker. On start, install the new artifact
    with server.reset_artifact() before publishing epochs via server.push_epoch().
    Quiesce the producer before returning from stop_capture().
    """

    def capabilities(self) -> dict[str, object]:
        """Return platform, backends (hook/pss/perf), supports_pdb, and lists
        of supported counter_modes and granularities for the hook backend.
        """
        ...

    def list_processes(self, query: str = "") -> Sequence[ProcessSummary]: ...

    def list_modules(self, pid: int) -> Sequence[ModuleSummary]: ...

    def associate_pdb(
        self, pid: int, module_path: str, pdb_path: str, *, force: bool = False
    ) -> ModuleSummary: ...

    def start_capture(
        self, request: CaptureConfigRequest, server: ScopeLiveServer
    ) -> LiveCaptureStatus: ...

    def update_live_config(
        self, *, counter_mode: str | None = None, granularity: str | None = None
    ) -> LiveCaptureStatus: ...

    def stop_capture(self) -> LiveCaptureStatus: ...

    def capture_status(self) -> LiveCaptureStatus: ...

    def top_durations(self, limit: int = 25) -> Sequence[DurationSpikeStat]: ...

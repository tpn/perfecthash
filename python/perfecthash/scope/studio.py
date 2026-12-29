# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Process picker, live acquisition and Windows hook controls for Scope."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from threading import Event, Lock, Thread

from .. import _telemetry as native
from ..ui import (
    CaptureConfigRequest,
    DurationSpikeStat,
    LiveCaptureStatus,
    ModuleSummary,
    ProcessSummary,
)
from ..ui.phscope_io import ScopeArtifact
from ..ui.server import ScopeLiveServer
from . import capture, perf, symbols, windows
from .live import Checkpoints, Display

_BACKENDS = {"win32": ("hook", "pss"), "linux": ("perf",)}
_COUNTERS = {
    "interlocked": native.WIN_COUNTER_INTERLOCKED,
    "striped": native.WIN_COUNTER_TEB_STRIPED,
    "ring_simd": native.WIN_COUNTER_RING_SIMD,
}
_LEVELS = {
    "entry": native.WIN_GRANULARITY_ENTRY_ONLY,
    "entry_exit": native.WIN_GRANULARITY_ENTRY_EXIT,
}
_SKIPS = (
    "none",
    "too_small",
    "early_ret_or_trap",
    "interior_branch",
    "rip_out_of_range",
    "unsupported_insn",
    "active_thread_rip",
    "no_slab",
)


def _can_sample(pid: int) -> bool:
    # A snapshot requires fewer process rights than installing hooks.
    with windows.open_process(pid) as process:
        return process.alive()


def _windows_process(p: native.ProcessInfo) -> ProcessSummary:
    arch = {1: "x64", 2: "arm64", 3: "x86"}.get(p.target_arch, "unknown")
    is_self = p.pid == os.getpid()
    try:
        attachable = not is_self and (
            p.is_attachable or (p.target_arch in (1, 2) and _can_sample(p.pid))
        )
    except windows.EmulatedX64Error:
        # Enumeration can report the host architecture for a zero guest.
        arch = "x64"
        attachable = False
    except (OSError, ValueError):
        attachable = False
    return ProcessSummary(
        p.pid,
        p.image_name,
        p.executable_path,
        arch,
        p.parent_pid,
        p.session_id,
        is_self,
        attachable,
        p.is_attachable,
    )


def _linux_processes() -> list[ProcessSummary]:
    processes = []
    for directory in Path("/proc").iterdir():
        if not directory.name.isdecimal():
            continue
        pid = int(directory.name)
        try:
            exe = directory / "exe"
            path = os.readlink(exe)
            with exe.open("rb") as file:
                machine = int.from_bytes(file.read(20)[18:], "little")
            name = (directory / "comm").read_text(errors="replace").strip()
            stat = (directory / "stat").read_bytes().rsplit(b")", 1)[1].split()
        except OSError:
            # Kernel threads, inaccessible processes and tasks that just exited.
            continue
        arch = {62: "x64", 183: "arm64", 3: "x86"}.get(machine, "unknown")
        processes.append(
            ProcessSummary(
                pid,
                name,
                path,
                arch,
                int(stat[1]),
                int(stat[3]),
                pid == os.getpid(),
                pid != os.getpid() and machine in (62, 183),
            )
        )
    return processes


def _hook_trace(
    table: symbols.Symbols, options: capture.Options, target_arch: int
) -> ScopeArtifact:
    flags = native.EXACT_HOOK
    if len(table.modules) > 1:
        flags |= native.MULTI_MODULE_64
    if options.granularity == "entry_exit":
        flags |= native.DURATION_RDTSC
    return ScopeArtifact(
        table.modules,
        table.functions,
        flags=flags,
        target_arch=target_arch,
        epoch_period_ns=options.period_ns,
    )


class LiveScopeTargetController:
    """One live producer. The last trace and duration ranking survive detach."""

    def __init__(self, workers: int | None = None, *, fixed_target: bool = False):
        self.workers = workers
        self._fixed = fixed_target
        self._symbol_cache = symbols.SymbolCache()
        self._pdbs: dict[tuple[int, str], tuple[str, bool]] = {}
        self._created: dict[int, int] = {}
        self._control = Lock()
        self._state = Lock()
        self._status = LiveCaptureStatus(False, platform=sys.platform)
        self._thread: Thread | None = None
        self._stop = Event()
        self._hook: native.WinLiveHookCapture | None = None
        self._trace: ScopeArtifact | None = None
        self._durations: dict[int, native.FunctionDurationStat] = {}
        self.error: Exception | None = None

    def capabilities(self) -> dict[str, object]:
        return {
            "platform": sys.platform,
            "fixed_target": self._fixed,
            "backends": list(_BACKENDS.get(sys.platform, ())),
            "counter_modes": list(_COUNTERS) if sys.platform == "win32" else [],
            "granularities": list(_LEVELS) if sys.platform == "win32" else [],
            "supports_pdb": sys.platform == "win32",
        }

    def list_processes(self, query: str = "") -> list[ProcessSummary]:
        key = query.strip().casefold()
        if sys.platform == "win32":
            return [
                _windows_process(p)
                for p in native.enum_processes()
                if key in f"{p.pid} {p.image_name} {p.executable_path}".casefold()
            ]
        if sys.platform != "linux":
            raise OSError("live discovery requires Windows or Linux")
        return [
            p
            for p in _linux_processes()
            if key in f"{p.pid} {p.name} {p.exe_path}".casefold()
        ]

    def _forget(self, pid: int) -> None:
        self._created.pop(pid, None)
        for key in tuple(self._pdbs):
            if key[0] == pid:
                del self._pdbs[key]

    def _overrides(self, pid: int) -> symbols.PdbMap:
        with self._state:
            if pid not in self._created:
                return {}
            with windows.open_process(pid) as process:
                if process.creation_time() != self._created[pid]:
                    self._forget(pid)
                    return {}
            return {k: v for (target, k), v in self._pdbs.items() if target == pid}

    def list_modules(self, pid: int) -> tuple[ModuleSummary, ...]:
        return symbols.list_modules(
            symbols.snapshot(pid),
            self.workers,
            pdbs=self._overrides(pid),
            cache=self._symbol_cache,
        )

    def associate_pdb(
        self, pid: int, module_path: str, pdb_path: str, *, force: bool = False
    ) -> ModuleSummary:
        if sys.platform != "win32":
            raise ValueError("PDB association requires Windows")
        with windows.open_process(pid) as process:
            created = process.creation_time()
        images = symbols.snapshot(pid)
        selected = symbols.select(images, (module_path,), exact=True)
        path = symbols.norm_path(module_path)
        summary = symbols.list_modules(
            selected,
            self.workers,
            pdbs={path: (pdb_path, force)},
            cache=self._symbol_cache,
        )
        if not summary:
            raise ValueError("cannot inspect the selected module")
        if summary[0].pdb_status not in ("matched", "forced"):
            raise ValueError(f"PDB {summary[0].pdb_status} for {module_path}")
        with self._state:
            if self._created.get(pid) != created:
                self._forget(pid)
                self._created[pid] = created
            self._pdbs[pid, path] = (pdb_path, force)
        return replace(summary[0], module_index=images.index(selected[0]))

    def capture_status(self) -> LiveCaptureStatus:
        with self._state:
            return self._status

    def _progress(self, total: int) -> None:
        with self._state:
            self._status = replace(self._status, total_events=total)

    def top_durations(self, limit: int = 25) -> list[DurationSpikeStat]:
        with self._state:
            trace, stats = self._trace, self._durations
        if trace is None or limit <= 0:
            return []
        result = []
        for ordinal in sorted(stats, key=lambda i: -stats[i].max_ns)[:limit]:
            fn = trace.functions[ordinal]
            stat = stats[ordinal]
            result.append(
                DurationSpikeStat(
                    ordinal,
                    fn.symbol,
                    trace.modules[fn.module_index].name,
                    fn.entry_va,
                    stat.call_count,
                    stat.total_ns,
                    stat.mean_ns,
                    stat.max_ns,
                )
            )
        return result

    def start_capture(
        self, request: CaptureConfigRequest, server: ScopeLiveServer
    ) -> LiveCaptureStatus:
        if self._fixed:
            raise RuntimeError("use scope studio to choose a different target")
        if request.capture_backend != "hook" and request.max_functions != 16384:
            raise ValueError("Studio max_functions is a hook limit")
        options = capture.Options(
            mode=request.capture_backend,
            modules=request.module_paths,
            counter_mode=request.counter_mode,
            granularity=request.granularity,
            period_ns=request.epoch_ms * 1_000_000,
            symbol_filter=request.symbol_filter,
            max_functions=(
                request.max_functions if request.capture_backend == "hook" else None
            ),
        )
        return self._start(request.pid, options, server)

    def _start(
        self,
        pid: int,
        options: capture.Options,
        server: ScopeLiveServer | None,
        trace: ScopeArtifact | None = None,
    ) -> LiveCaptureStatus:
        if pid == os.getpid() or not 0 < pid <= 0xFFFFFFFF:
            raise ValueError("select another process")
        if not 1_000_000 <= options.period_ns <= 1_000_000_000:
            raise ValueError("epoch period must be between 1 and 1000 ms")
        if options.counter_mode not in _COUNTERS or options.granularity not in _LEVELS:
            raise ValueError("invalid counter mode or granularity")
        if options.mode not in _BACKENDS.get(sys.platform, ()):
            raise ValueError("capture backend is unavailable on this platform")
        with self._control:
            if self.capture_status().active:
                raise RuntimeError("detach the active capture first")
            if self._thread:
                self._thread.join()
            self._stop.clear()
            self.error = None
            ready: Future[None] = Future()
            self._thread = Thread(
                target=self._acquire,
                args=(pid, options, server, trace, ready),
                name="scope-acquire",
            )
            self._thread.start()
            ready.result()
            return self.capture_status()

    def _acquire(
        self,
        pid: int,
        options: capture.Options,
        server: ScopeLiveServer | None,
        trace: ScopeArtifact | None,
        ready: Future[None],
    ) -> None:
        # Keep the previous replay available on a failed start. The server
        # serializes commands but the producer must never need its control lock.
        with self._state:
            previous = self._status, self._trace, self._durations
        message = ""
        exited = False
        try:
            # Enumerating every process can outlast a short-lived child.
            if sys.platform == "win32":
                images = symbols.snapshot(pid)
                name = images[0].path.name if images else str(pid)
            else:
                name = Path(f"/proc/{pid}/comm").read_text(errors="replace").strip()
            with self._state:
                self._status = LiveCaptureStatus(
                    True,
                    pid,
                    name,
                    sys.platform,
                    options.mode,
                    options.mode == "hook",
                    options.counter_mode,
                    options.granularity,
                )
                self._trace, self._durations = trace, {}
            if options.mode == "hook":
                with windows.open_process(pid) as process:
                    if trace is None:
                        table = capture.resolve_target(
                            symbols.snapshot(pid),
                            options,
                            self.workers,
                            pdbs=self._overrides(pid),
                            cache=self._symbol_cache,
                        )
                        trace = _hook_trace(table, options, process.target_arch)
                    exited = self._record_hooks(
                        pid, options, process, trace, server, ready
                    )
            else:
                assert server is not None
                studio = capture.StudioSampling(
                    server,
                    self._stop,
                    ready,
                    self._overrides(pid),
                    self._progress,
                    cache=self._symbol_cache,
                )
                with ExitStack() as stack:
                    source = "snapshot"
                    if options.mode == "perf":
                        source, reserve = perf.prepare("auto")
                        stack.enter_context(reserve)
                    capture._sample(
                        pid,
                        None,
                        source,
                        options,
                        Display(workers=self.workers),
                        studio=studio,
                    )
                exited = not self._stop.is_set()
            message = "Target exited" if exited else "Detached"
        except Exception as exc:
            self.error = exc
            message = str(exc)
        finally:
            with self._state:
                try:
                    self._detach()
                except OSError as exc:
                    # Keep acquisition errors independent of a retryable stop.
                    message = f"Detach failed, retry stop: {exc}"
                if exited:
                    self._forget(pid)
                if not ready.done() and self._hook is None:
                    self._status, self._trace, self._durations = previous
                else:
                    self._status = replace(
                        self._status,
                        active=self._hook is not None,
                        supports_live_toggle=False,
                        incomplete_tail=exited and options.mode == "hook",
                        message=message,
                    )
            if not ready.done():
                ready.set_exception(self.error or RuntimeError(message))

    def _record_hooks(
        self,
        pid: int,
        options: capture.Options,
        process: windows.Process,
        trace: ScopeArtifact,
        server: ScopeLiveServer | None,
        ready: Future[None],
    ) -> bool:
        """Return whether the process exited, even if a stop raced the poll."""
        entries = ((f.entry_va, f.byte_size, i) for i, f in enumerate(trace.functions))
        hook = native.start_win_live_hook_capture(
            pid,
            entries,
            counter_mode=_COUNTERS[options.counter_mode],
            granularity=_LEVELS[options.granularity],
        )
        with self._state:
            self._hook, self._trace = hook, trace
        phases = capture.Phases()
        start = last = time.perf_counter_ns()
        while True:
            # Retire one final bank *after* the stop request, even when
            # the preceding poll was still publishing its results.
            stopping = self._stop.is_set()
            try:
                poll = hook.poll()
            except OSError:
                if not process.alive(timeout_ms=50):
                    return True
                # A suspended producer can temporarily prevent bank retirement.
                poll = hook.poll()
            now = time.perf_counter_ns()
            skipped = {
                k: n for k, n in zip(_SKIPS, poll.skipped_counts, strict=True) if n
            }
            if not poll.hooked_functions:
                raise RuntimeError(f"no hooks installed: {skipped}")
            counts = Counter({i: n for i, n in enumerate(poll.counts) if n})
            phase = phases.observe(counts)
            if server and not ready.done():
                server.reset_artifact(trace)
            publish = server.push_epoch if server else trace.append_epoch
            publish(
                counts,
                start_ns=last - start,
                duration_ns=now - last,
                phase_id=phase,
            )
            durations = (
                hook.read_durations() if trace.flags & native.DURATION_RDTSC else {}
            )
            with self._state:
                self._durations = durations
                self._status = replace(
                    self._status,
                    candidate_functions=poll.candidate_functions,
                    hooked_functions=poll.hooked_functions,
                    hotpatched_functions=poll.hotpatched_functions,
                    skipped_functions=poll.candidate_functions - poll.hooked_functions,
                    skipped_reasons=skipped,
                    total_events=poll.total_events,
                    ring_drops=poll.ring_drops,
                    registration_drops=poll.registration_drops,
                    saturated_counts=self._status.saturated_counts
                    + poll.saturated_functions,
                    last_drain_ns=poll.last_drain_duration_ns,
                )
            if not ready.done():
                ready.set_result(None)
            if not process.alive():
                return True
            if stopping:
                return False
            last = now
            delay = now + options.period_ns - time.perf_counter_ns()
            # Event.wait rounds short waits to the Windows scheduler tick.
            # Use Python's high-resolution sleep for the last few milliseconds.
            if delay > 25_000_000:
                self._stop.wait((delay - 20_000_000) / 1e9)
                delay = now + options.period_ns - time.perf_counter_ns()
            if delay > 0 and not self._stop.is_set():
                time.sleep(delay / 1e9)

    def update_live_config(
        self, *, counter_mode: str | None = None, granularity: str | None = None
    ) -> LiveCaptureStatus:
        with self._control, self._state:
            if (
                not self._status.supports_live_toggle
                or not self._hook
                or self._trace is None
            ):
                raise RuntimeError("no active hook capture")
            mode = self._status.counter_mode if counter_mode is None else counter_mode
            level = self._status.granularity if granularity is None else granularity
            if mode not in _COUNTERS or level not in _LEVELS:
                raise ValueError("invalid counter mode or granularity")
            self._hook.set_config(
                counter_mode=_COUNTERS[mode], granularity=_LEVELS[level]
            )
            if level == "entry_exit":
                self._trace.flags |= native.DURATION_RDTSC
            self._status = replace(self._status, counter_mode=mode, granularity=level)
            return self._status

    def _detach(self) -> None:
        if self._hook:
            # Retain the native handle exclusively for a retry on failure.
            self._hook.stop()
            self._hook = None

    def stop_capture(self) -> LiveCaptureStatus:
        with self._control:
            self._stop.set()
            if self._thread:
                self._thread.join()
            with self._state:
                if self._hook:
                    self._detach()
                    self._status = replace(
                        self._status, active=False, message="Detached"
                    )
                return self._status


def serve(display: Display) -> None:
    """Open an empty studio and keep its last recording available for replay."""
    controller = LiveScopeTargetController(display.workers)
    with (
        ScopeArtifact([], []) as trace,
        display.open(trace, live=True, controller=controller),
    ):
        try:
            while True:
                time.sleep(0.25)
        except KeyboardInterrupt:
            return


def run_hook(
    pid: int,
    options: capture.Options,
    display: Display,
    child: subprocess.Popen[bytes] | None = None,
) -> int:
    """Attach as soon as the Windows loader publishes the executable."""
    controller = LiveScopeTargetController(display.workers, fixed_target=True)
    with windows.open_process(pid) as target, ExitStack() as stack:
        deadline = time.monotonic() + 2
        wildcard = any(c in pattern for pattern in options.modules for c in "*?[")
        while True:
            try:
                mappings = symbols.snapshot(pid)
                if mappings:
                    if child is not None and options.modules:
                        # Startup DLLs may arrive after the main executable.
                        selected = symbols.select(mappings, options.modules)
                        if options.pdb:
                            # A glob may already match a different DLL.
                            symbols.pdb_overrides(
                                selected, options.pdb, allow_renamed=not wildcard
                            )
                    break
            except (OSError, ValueError):
                if child is None or time.monotonic() >= deadline or not target.alive():
                    raise
            if not target.alive() or time.monotonic() >= deadline:
                raise RuntimeError("no live executable available for hooks")
            time.sleep(0.001)
        table = capture.resolve_target(mappings, options, display.workers)
        trace = stack.enter_context(_hook_trace(table, options, target.target_arch))
        views = stack.enter_context(
            display.open(trace, live=True, controller=controller)
        )
        checkpoints = Checkpoints(options.save, trace, stack)
        interrupted = False
        try:
            status = controller._start(pid, options, views.server, trace)
            print(
                f"hook · PID {pid} · {status.hooked_functions} hooked · "
                f"{status.skipped_functions} skipped",
                file=sys.stderr,
                flush=True,
            )
            deadline = time.monotonic() + (options.duration_s or float("inf"))
            while controller.capture_status().supports_live_toggle:
                if time.monotonic() >= deadline or views.done() or controller.error:
                    break
                checkpoints.update()
                time.sleep(0.01)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            # A failed detach can be retried after the producer has joined.
            # Save the retired banks even if cleanup still reports an error.
            try:
                status = controller.stop_capture()
            finally:
                if len(trace):
                    checkpoints.update(final=True)
        if controller.error:
            raise controller.error
        print(
            f"{len(trace)} epochs · {status.total_events:,} entries · "
            f"{status.ring_drops:,} ring drops · "
            f"{status.registration_drops:,} registration drops · "
            f"{status.saturated_counts:,} saturated counts",
            file=sys.stderr,
        )
        if status.incomplete_tail:
            print(
                "Target exited. Entries after the last poll may be missing.",
                file=sys.stderr,
            )
        if interrupted:
            return 130
        if child is not None:
            if child.poll() is not None:
                return child.returncode
            if status.message == "Target exited" or (
                views.server and time.monotonic() < deadline and not views.done()
            ):
                # The browser's Detach button only releases instrumentation.
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    return child.wait(remaining if options.duration_s else None)
                except subprocess.TimeoutExpired:
                    return 0
        return 0

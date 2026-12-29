# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Capture timestamped PCs and retire sparse epochs in observation order."""

from __future__ import annotations

import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from queue import SimpleQueue
from threading import Event, current_thread, main_thread
from types import FrameType

from .. import _telemetry as native
from .._freethreading import ParallelChunkExecutor
from ..ui.phscope_io import ScopeArtifact
from ..ui.server import ScopeLiveServer
from . import symbols, windows
from .live import Checkpoints, Display, Viewers, check_destination, save_capture
from .perf import Perf, prepare, process_fd


@dataclass(frozen=True)
class Options:
    mode: str = "auto"
    period_ns: int = 10_000_000
    banks: int = 4
    duration_s: float | None = None
    save: Path | None = None
    pdb: tuple[str, ...] = ()
    force_pdb: bool = False
    modules: tuple[str, ...] = ()
    symbol_filter: str = ""
    max_functions: int | None = None
    counter_mode: str = "ring_simd"
    granularity: str = "entry"


@dataclass(frozen=True)
class StudioSampling:
    """Retire the regular sampling stream into an existing browser session."""

    server: ScopeLiveServer
    stop: Event
    ready: Future[None]
    pdbs: symbols.PdbMap
    progress: Callable[[int], None]
    cache: symbols.SymbolCache | None = None


def resolve_target(
    mappings: tuple[symbols.Mapping, ...],
    options: Options,
    workers: int | None,
    *,
    pdbs: symbols.PdbMap | None = None,
    cache: symbols.SymbolCache | None = None,
) -> symbols.Symbols:
    hook = options.mode == "hook"
    if hook and not options.modules:
        # Toolhelp puts the main executable first. Never patch every loaded
        # DLL by default.
        mappings = mappings[:1]
    elif options.modules:
        mappings = symbols.select(mappings, options.modules, exact=pdbs is not None)
    if options.pdb:
        pdbs = symbols.pdb_overrides(mappings, options.pdb, force=options.force_pdb)
    if cache is None and not (
        pdbs or hook or options.symbol_filter or options.max_functions
    ):
        return symbols.resolve(mappings, workers)
    return symbols.resolve(
        mappings,
        workers,
        pdbs=pdbs,
        symbol_filter=options.symbol_filter,
        max_functions=options.max_functions or (16384 if hook else None),
        hook=hook,
        cache=cache,
    )


@dataclass(frozen=True, slots=True)
class Window:
    start_ns: int
    duration_ns: int
    addresses: tuple[int, ...]
    removed: frozenset[int] = frozenset()


class Phases:
    """Begin a new span when adjacent non-empty vectors have cosine < 0.5."""

    def __init__(self) -> None:
        self.phase = 0
        self.previous: Counter[int] = Counter()

    def observe(self, counts: Counter[int]) -> int:
        if counts:
            if self.previous:
                dot = sum(n * self.previous[o] for o, n in counts.items())
                norm = sum(n * n for n in counts.values())
                prior = sum(n * n for n in self.previous.values())
                if 4 * dot * dot < norm * prior:
                    self.phase += 1
            self.previous = counts
        return self.phase


def _resolve(
    table: symbols.Symbols, index: native.TelemetryIndex, window: Window
) -> Counter[int]:
    # Resolve each distinct PC once, batching only exact misses for range lookup.
    pcs = Counter(map(table.normalize, window.addresses))
    pcs.pop(0, None)
    exact = index.lookup_batch(pcs)
    missed_keys = [
        key
        for key, ordinal in zip(pcs, exact, strict=True)
        if ordinal == native.INVALID_ORDINAL
    ]
    interior = iter(index.resolve_containing_batch(missed_keys) if missed_keys else [])
    counts: Counter[int] = Counter()
    for key, ordinal in zip(pcs, exact, strict=True):
        if ordinal == native.INVALID_ORDINAL:
            ordinal = next(interior)
        if ordinal != native.INVALID_ORDINAL:
            if window.removed:
                image = table.modules[table.functions[ordinal].module_index]
                if image.base_va in window.removed:
                    continue
            counts[ordinal] += pcs[key]
    return counts


type Stream = SimpleQueue[Window | None]


def _batches(stream: Stream, banks: int) -> Iterator[list[Window]]:
    # Resolve consecutive windows in parallel when catching up. Never
    # delay a live epoch just to fill the next bank.
    while (first := stream.get()) is not None:
        batch = [first]
        while len(batch) < banks and not stream.empty():
            window = stream.get()
            if window is None:
                yield batch
                return
            batch.append(window)
        yield batch


def _consume(
    stream: Stream,
    stop: Event,
    mappings: tuple[symbols.Mapping, ...],
    flags: int,
    options: Options,
    display: Display,
    studio: StudioSampling | None = None,
    *,
    target_arch: int | None = None,
) -> int:
    start = time.monotonic()
    table = resolve_target(
        mappings,
        options,
        display.workers,
        pdbs=studio.pdbs if studio else None,
        cache=studio.cache if studio else None,
    )
    if len(table.modules) > 1:
        flags |= native.MULTI_MODULE_64
    source = table.unfiltered or table
    selected = (
        {fn.entry_va: i for i, fn in enumerate(table.functions)}
        if table.unfiltered
        else None
    )
    with ExitStack() as stack:
        indexed = time.monotonic()
        index = stack.enter_context(source.normalized_index())
        ready = time.monotonic()
        print(
            f"{len(table.modules)} images, {len(table.functions)} functions · "
            f"symbols {(indexed-start)*1000:.2f} ms · .phtbl "
            f"{'hit' if index.cache_hit else 'miss'} {(ready-indexed)*1000:.2f} ms",
            file=sys.stderr,
            flush=True,
        )
        trace = ScopeArtifact(
            table.modules,
            table.functions,
            flags=flags,
            # Mixed ARM64EC processes can have an x64 DLL first in the table.
            target_arch=target_arch if target_arch is not None else table.target_arch,
            epoch_period_ns=options.period_ns,
        )
        if studio:
            # The browser keeps the trace for replay after the producer exits.
            studio.server.reset_artifact(trace)
            views = Viewers(studio.server, None)
            studio.ready.set_result(None)
        else:
            stack.enter_context(trace)
            views = stack.enter_context(display.open(trace, live=True))
        checkpoints = Checkpoints(options.save, trace, stack)
        executor = (
            views.server.executor
            if views.server
            else stack.enter_context(ParallelChunkExecutor(display.workers))
        )

        def count(window: Window) -> Counter[int]:
            hits = _resolve(source, index, window)
            if selected is None:
                return hits
            return Counter(
                {
                    selected[va]: n
                    for ordinal, n in hits.items()
                    if (va := source.functions[ordinal].entry_va) in selected
                }
            )

        phases = Phases()
        total = 0
        for batch in _batches(stream, options.banks):
            for window, counts in zip(batch, executor.map(count, batch), strict=True):
                total += counts.total()
                phase = phases.observe(counts)
                if views.server:
                    views.server.push_epoch(
                        counts,
                        start_ns=window.start_ns,
                        duration_ns=window.duration_ns,
                        phase_id=phase,
                    )
                else:
                    trace.append_epoch(
                        counts,
                        start_ns=window.start_ns,
                        duration_ns=window.duration_ns,
                        phase_id=phase,
                        executor=executor,
                    )
                if studio:
                    studio.progress(total)
                checkpoints.update()
                if views.done():
                    stop.set()
        checkpoints.update(final=True)
        print(f"{len(trace)} epochs · {total:,} indexed events", file=sys.stderr)
        return total


class WindowsImages:
    """Check loaded images at acquisition, independent of worker lag."""

    def __init__(self) -> None:
        self.current: frozenset[symbols.Mapping] = frozenset()
        self.removed: frozenset[int] = frozenset()

    def images(self) -> tuple[symbols.Mapping, ...]:
        # A base reused during startup is ambiguous in queued windows.
        return tuple(m for m in self.current if m.start not in self.removed)

    def refresh(self, pid: int, *, startup: bool) -> None:
        try:
            loaded = frozenset(symbols.snapshot(pid))
        except OSError:
            # The loader can be busy at startup or the last thread gone.
            if startup:
                return
            raise
        if loaded and loaded != self.current:
            if not startup:
                print(
                    "Loaded modules changed. Only initial images are indexed.",
                    file=sys.stderr,
                )
            self.removed = self.removed.union(m.start for m in self.current - loaded)
            self.current = loaded


def _sample(
    pid: int,
    child: subprocess.Popen[bytes] | None,
    source: str,
    options: Options,
    display: Display,
    gate: socket.socket | None = None,
    studio: StudioSampling | None = None,
) -> int:
    with ExitStack() as stack:
        # Linux timestamps must match the perf clock. On Windows use
        # QueryPerformanceCounter even on Python versions before 3.13.
        clock = time.monotonic_ns if sys.platform == "linux" else time.perf_counter_ns
        attaching = clock()
        perf: Perf | None = None
        target: windows.Process | None = None
        period = options.period_ns
        buckets: dict[int, list[int]] = {}
        seconds = options.duration_s
        if sys.platform == "linux":
            import select

            process = process_fd(pid)
            stack.callback(os.close, process)
            waiter = select.poll()
            waiter.register(process, select.POLLIN)
            perf = Perf(pid, source, on_exec=gate is not None)
            stack.callback(perf.close)
            flags = perf.flags
            start = perf.start_ns
            if gate is not None:
                start = clock()
                gate.sendall(b"1")
        else:
            target = stack.enter_context(windows.open_process(pid))
            flags = native.PSS_SAMPLED
            start = clock()
        elapsed = (clock() - attaching) / 1e6
        print(
            f"{source} · PID {pid} · attached in {elapsed:.3f} ms",
            file=sys.stderr,
            flush=True,
        )
        limit = start + int(seconds * 1e9) if seconds else None
        stream: Stream = SimpleQueue()
        stop = studio.stop if studio else Event()
        pool = stack.enter_context(ThreadPoolExecutor(1, "scope-retire"))
        worker: Future[int] | None = None
        modules = WindowsImages()
        cursor = 0
        observed = 0
        interrupted = False

        # Do not interrupt a ring read after advancing its tail. Set the
        # cutoff and let the next poll drain samples through that time.
        def interrupt(signum: int, frame: FrameType | None) -> None:
            nonlocal interrupted, limit
            interrupted = True
            now = clock()
            limit = min(limit, now) if limit else now

        end = start
        main = current_thread() is main_thread()
        previous = signal.getsignal(signal.SIGINT)
        try:
            if main and previous is not None:
                signal.signal(signal.SIGINT, interrupt)
            if perf is not None and gate is None:
                worker = pool.submit(
                    _consume,
                    stream,
                    stop,
                    symbols.snapshot(pid),
                    flags,
                    options,
                    display,
                    studio,
                )
            while True:
                # Perf defers records newer than the start of a poll. A
                # detach during that poll needs one more drain to this cutoff.
                stopping = stop.is_set()
                now = clock()
                if stopping:
                    limit = min(limit, now) if limit else now
                if target is not None:
                    alive = target.alive()
                    if alive and (limit is None or now < limit):
                        ips = target.snapshot()
                        buckets.setdefault((now - start) // period, []).extend(ips)
                        observed += len(ips)
                elif sys.platform == "linux" and perf is not None:
                    alive = not waiter.poll(0)
                    for stamp, addresses in perf.poll(exited=not alive):
                        if limit is None or stamp < limit:
                            slot = max(cursor, (stamp - start) // period)
                            buckets.setdefault(slot, []).extend(addresses)
                            observed += len(addresses)
                else:
                    raise RuntimeError("capture source unavailable")
                finished = not alive or stopping or (limit is not None and now >= limit)
                if (
                    target is not None
                    and alive
                    and (
                        worker is None
                        or finished
                        or now >= start + (cursor + 1) * period
                    )
                ):
                    try:
                        modules.refresh(pid, startup=worker is None)
                    except OSError:
                        # Toolhelp can fail with ERROR_PARTIAL_COPY while
                        # the loader is tearing down, just before the
                        # process handle signals. Retry only a live target.
                        if target.alive(timeout_ms=50):
                            modules.refresh(pid, startup=False)
                        else:
                            finished = True
                if worker is None and (
                    finished
                    or (perf is not None and perf.ready(now))
                    or (
                        target is not None
                        and (child is None or now - start >= 50_000_000)
                    )
                ):
                    # The kernel records mappings as the loader runs. Even
                    # an exited process can have enough data for a trace.
                    images = perf.images() if perf else modules.images()
                    if not images:
                        if child is not None and (code := child.poll()) is not None:
                            print(
                                "Child exited without usable image mappings.",
                                file=sys.stderr,
                            )
                            return code
                        raise ValueError("no usable executable mappings recorded")
                    worker = pool.submit(
                        _consume,
                        stream,
                        stop,
                        images,
                        flags,
                        options,
                        display,
                        studio,
                        target_arch=target.target_arch if target else None,
                    )
                if worker is not None and worker.done():
                    worker.result()
                end = min(now, limit) if limit else now
                while start + (cursor + 1) * period <= end:
                    stream.put(
                        Window(
                            cursor * period,
                            period,
                            tuple(buckets.pop(cursor, ())),
                            modules.removed,
                        )
                    )
                    cursor += 1
                if finished:
                    break
                # Bound the backlog while allowing at least five seconds
                # to index large binaries even at the shortest period.
                if stream.qsize() > max(1024, 5_000_000_000 // period):
                    raise RuntimeError("capture backlog exceeded, increase --epoch-ms")
                delay = min(period, 2_000_000, start + (cursor + 1) * period - now)
                if limit:
                    delay = min(delay, limit - now)
                if delay > 0:
                    time.sleep(delay / 1e9)
        finally:
            try:
                remaining = end - start - cursor * period
                if remaining or buckets:
                    stream.put(
                        Window(
                            cursor * period,
                            max(1, remaining),
                            tuple(va for values in buckets.values() for va in values),
                            modules.removed,
                        )
                    )
            finally:
                stream.put(None)
                if main and previous is not None:
                    signal.signal(signal.SIGINT, previous)
        if child is not None and child.poll() is None:
            _terminate(child)
            # TerminateProcess uses status 1. A positive POSIX status
            # comes from the workload's own termination handler.
            result = 0 if target else max(0, child.returncode)
        else:
            result = child.returncode if child is not None else 0
        if worker is None:
            return 130
        total = worker.result()
        lost = perf.lost if perf else 0
        print(
            f"{source} · {observed:,} observed addresses · "
            f"{observed-total:,} unresolved · {lost:,} lost samples",
            file=sys.stderr,
        )
        if perf:
            if source.startswith("lbr"):
                print(
                    f"LBR sample weights · {perf.overlap:,} overlaps removed",
                    file=sys.stderr,
                )
            print(
                "Thread discovery is polled. Short-lived threads may be missed.",
                file=sys.stderr,
            )
        if not total:
            print(
                "No indexed samples. Check workload duration and symbols.",
                file=sys.stderr,
            )
        return 130 if interrupted else result


def _terminate(child: subprocess.Popen[bytes]) -> None:
    child.terminate()
    try:
        child.wait(2)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


@contextmanager
def _child(
    command: list[str],
    env: dict[str, str] | None = None,
    pass_fds: tuple[int, ...] = (),
) -> Iterator[subprocess.Popen[bytes]]:
    child = subprocess.Popen(command, env=env, pass_fds=pass_fds)
    try:
        yield child
    finally:
        if child.poll() is None:
            _terminate(child)


def _hook(command: list[str], options: Options, display: Display) -> int:
    shim = native.find_hook_shim_path()
    if shim is None:
        raise FileNotFoundError(
            "libPerfectHashHookShim.so not found. Set PERFECTHASH_PREFIX."
        )
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "hook.phscope"
        env = os.environ.copy()
        env["LD_PRELOAD"] = f"{shim}:{env.get('LD_PRELOAD','')}".rstrip(":")
        env["PERFECTHASH_SCOPE_OUT"] = str(output)
        with _child(command, env) as child:
            try:
                code = child.wait(options.duration_s)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    "hook capture needs a normal exit before the deadline"
                ) from exc
        if code < 0 or (code and not output.exists()):
            # A signal bypasses the process exit handler.
            return code
        if not output.exists():
            raise ValueError("no hook data. Use a -finstrument-functions executable.")
        # The shim publishes one exact epoch via atexit. Preserve its measured
        # duration instead of spreading totals across invented windows.
        with ScopeArtifact.open(output) as trace:
            if not trace.functions:
                raise ValueError(
                    "no hook entries. Use a -finstrument-functions executable."
                )
            # The shim's output path is inherited. Do not present a
            # descendant's independent executable as the requested target.
            executable = Path(shutil.which(command[0]) or command[0]).resolve()
            if not any(Path(m.name) == executable for m in trace.modules):
                raise ValueError("no hook entries from the launched executable")
            if options.save:
                save_capture(trace, options.save)
            print(
                f"hook · {trace.meta(0).total_events:,} exact entries", file=sys.stderr
            )
            display.replay(trace)
        return code


# Wait for enable_on_exec without preexec_fn (unsafe in threaded parents).
# The socket is closed before exec and target argv never goes through a shell.
_LAUNCHER = """
import os, signal, sys
fd = int(sys.argv[1])
os.write(fd, b"1")
if not os.read(fd, 1):
    sys.exit(1)
os.close(fd)
for name in ("SIGPIPE", "SIGXFSZ"):
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), signal.SIG_DFL)
if sys.argv[2]:
    os.environ["LC_CTYPE"] = sys.argv[2][1:]
else:
    os.environ.pop("LC_CTYPE", None)
try:
    os.execvp(sys.argv[3], sys.argv[3:])
except OSError as error:
    print(error, file=sys.stderr)
    sys.exit(127 if isinstance(error, FileNotFoundError) else 126)
"""


def capture(
    options: Options,
    display: Display,
    *,
    command: list[str] | None = None,
    pid: int | None = None,
) -> int:
    if not 1_000_000 <= options.period_ns <= 1_000_000_000:
        raise ValueError("epoch period must be between 1 and 1000 ms")
    if not 2 <= options.banks <= 8:
        raise ValueError("expected between 2 and 8 banks")
    if options.save is not None:
        check_destination(options.save)
    if options.duration_s is not None and not 0 < options.duration_s < math.inf:
        raise ValueError("duration must be positive and finite")
    if options.force_pdb and not options.pdb:
        raise ValueError("--force-pdb requires --pdb")
    if sys.platform != "win32" and (options.pdb or options.mode == "pss"):
        raise ValueError("PDBs and PSS sampling require Windows")
    if (sys.platform != "win32" or options.mode != "hook") and (
        options.counter_mode != "ring_simd" or options.granularity != "entry"
    ):
        raise ValueError("--counter-mode and --granularity require Windows hooks")
    if options.mode == "hook":
        if sys.platform == "win32":
            from .studio import run_hook

            if pid is not None:
                return run_hook(pid, options, display)
            if not command:
                raise ValueError("expected a command after --")
            with _child(command) as child:
                return run_hook(
                    child.pid, options, replace(display, interactive=False), child
                )
        if not command:
            raise ValueError("hook mode requires launching an instrumented command")
        if options.modules or options.symbol_filter or options.max_functions:
            raise ValueError("the Linux hook shim does not support function filters")
        return _hook(command, options, display)
    if sys.platform != "linux" and (
        sys.platform != "win32" or options.mode not in ("auto", "pss")
    ):
        raise ValueError(
            "use auto or pss on Windows for native x64 or ARM64 snapshots, "
            "or lbr/pmu on Linux"
        )
    if native.find_telemetry_library_path() is None:
        raise FileNotFoundError(
            "PerfectHashTelemetry not found. Set PERFECTHASH_PREFIX."
        )
    with ExitStack() as stack:
        source = "snapshot"
        if sys.platform == "linux":
            setup = time.monotonic_ns()
            source, reservation = prepare(options.mode)
            stack.enter_context(reservation)
            elapsed = (time.monotonic_ns() - setup) / 1e6
            print(f"PMU setup {elapsed:.3f} ms", file=sys.stderr)
        if pid is not None:
            return _sample(pid, None, source, options, display)
        if not command:
            raise ValueError("expected a command after --")
        # Do not let the terminal reader compete with the child's stdin.
        display = replace(display, interactive=False)
        if sys.platform == "linux":
            parent, peer = socket.socketpair()
            with parent, peer:
                fd = peer.fileno()
                # Restore LC_CTYPE after CPython's startup locale coercion.
                locale = os.environ.get("LC_CTYPE")
                arg = "" if locale is None else "=" + locale
                launch = [
                    sys.executable,
                    "-IS",
                    "-c",
                    _LAUNCHER,
                    str(fd),
                    arg,
                    *command,
                ]
                with _child(launch, pass_fds=(fd,)) as child:
                    peer.close()
                    if not parent.recv(1):
                        raise RuntimeError("could not start capture launcher")
                    return _sample(child.pid, child, source, options, display, parent)
        with _child(command) as child:
            return _sample(child.pid, child, source, options, display)

# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Live Windows smoke test for CTest using only the Python standard library."""

import ctypes
import platform
import subprocess
import sys
from pathlib import Path
from threading import Timer
from unittest.mock import patch

from perfecthash import _telemetry as telemetry

ARM64 = platform.machine().lower() in {"arm64", "aarch64"}


def check(condition: bool, detail: object) -> None:
    if not condition:
        raise AssertionError(detail)


def exercise(target: Path, agent: Path) -> None:
    with subprocess.Popen(
        [str(target)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as child:
        watchdog = Timer(45, child.kill)
        watchdog.start()
        try:
            reader, writer = child.stdout, child.stdin
            if reader is None or writer is None:
                raise RuntimeError("missing target pipes")
            line = reader.readline().split()
            check(len(line) == 15, line)
            functions = [
                (int(line[i], 16), int(line[i + 1]), i // 2) for i in range(1, 15, 2)
            ]
            base = int(line[0], 16)
            symbols = telemetry.resolve_module_symbols_win(target, base)
            check(
                symbols.pdb_status == telemetry.PDB_STATUS_MATCHED, symbols.pdb_status
            )
            check(
                any("?PhPrivateSymbol@" in s.symbol_name for s in symbols.symbols),
                "missing private symbol",
            )

            def send(command: str, expected: str | None = None) -> str:
                writer.write(command + "\n")
                writer.flush()
                reply = reader.readline().strip()
                if not reply or (expected is not None and reply != expected):
                    raise AssertionError((command, expected, reply))
                return reply

            def attach_one(command: str) -> telemetry.WinLiveHookCapture:
                entry, size = send(command).split()
                return telemetry.start_win_live_hook_capture(
                    child.pid, [(int(entry, 16), int(size), 0)], agent_path=agent
                )

            def sites(command: str) -> list[tuple[int, int, int]]:
                fields = send(command).split()
                check(len(fields) % 2 == 0, fields)
                return [
                    (int(fields[i], 16), int(fields[i + 1]), i // 2)
                    for i in range(0, len(fields), 2)
                ]

            label_rva = int(send("label"), 16) - base
            check(
                label_rva > 0 and all(s.rva != label_rva for s in symbols.symbols),
                "data label in executable section reported as a function",
            )
            policy = send("cet")
            check(policy in ("0", "1"), policy)
            cet = policy == "1"
            with telemetry.start_win_live_hook_capture(
                child.pid, functions, agent_path=agent
            ) as capture:
                send("landing", "patched")
                initial = capture.poll()
                check(initial.candidate_functions == len(functions), initial)
                if not ARM64:
                    check(initial.hotpatched_functions >= 1, initial)
                for mode in range(3):
                    capture.set_config(counter_mode=mode)
                    send("once", "ok")
                    status = capture.poll()
                    check(status.counts == (1, 1, 1, 0, 0, 0, 0), status)
                try:
                    capture.set_config(granularity=telemetry.WIN_GRANULARITY_ENTRY_EXIT)
                except NotImplementedError:
                    if not cet:
                        raise
                else:
                    check(not cet, "exit timing accepted with hardware shadow stacks")
                send("once", "ok")
                status = capture.poll()
                expected = (
                    telemetry.WIN_GRANULARITY_ENTRY_ONLY
                    if cet
                    else telemetry.WIN_GRANULARITY_ENTRY_EXIT
                )
                check(status.granularity == expected, status)
                check(status.counts == (1, 1, 1, 0, 0, 0, 0), status)
                timings = capture.read_durations()
                check(set(timings) == (set() if cet else {0, 1, 2}), timings)
                throw_ns = int(send("throw-ns"))
                check(throw_ns > 0, throw_ns)
                print(f"{throw_ns} ns per throw/catch with active hooks")
                send("hold", "held")
                status = capture.poll()
                # CET precludes synthetic returns for a relocated CALL.
                skipped = (
                    status.skipped_counts[telemetry.HOOK_SKIP_UNSUPPORTED_INSN]
                    if cet
                    else 0
                )
                check(status.counts[6] == 1, status)
                throws = status.counts[4:6]
                check(set(throws) <= {0, 128}, status)
                check(sum(throws) == 128 * (2 - skipped), status)
                check(capture.read_durations() == timings, status)
            send("release", "released")
            send("landing", "original")
            send("throw", "caught")
            send("once", "ok")
            # An image handler covering a fault in the first instruction
            # must still run. The agent should decline this candidate.
            with attach_one("handler") as guarded:
                status = guarded.poll()
                check(
                    status.skipped_counts[telemetry.HOOK_SKIP_UNSUPPORTED_INSN] == 1,
                    status,
                )
                send("fault", "handled")
            if ARM64:
                entry, size = send("outer").split()
                frames = [(int(entry, 16), int(size), 0), (*functions[6][:2], 1)]
                with telemetry.start_win_live_hook_capture(
                    child.pid, frames, agent_path=agent
                ) as nested:
                    nested.set_config(granularity=telemetry.WIN_GRANULARITY_ENTRY_EXIT)
                    send("nested", "held")
                    status = nested.poll()
                    check(status.counts == (1, 1), status)
                    frequency = int(send("frequency"))
                    check(frequency > 0 and status.tsc_frequency == frequency, status)
                send("release", "released")

                def check_wait(command: str, *targets: tuple[int, int, int]) -> None:
                    hooks = [
                        (start, size, i) for i, (start, size, _) in enumerate(targets)
                    ]
                    with telemetry.start_win_live_hook_capture(
                        child.pid,
                        hooks,
                        agent_path=agent,
                        granularity=telemetry.WIN_GRANULARITY_ENTRY_EXIT,
                    ) as blocked:
                        send(command, "held")
                        status = blocked.poll()
                        check(status.counts == (1,) * len(hooks), status)
                        check(not blocked.read_durations(), status)
                    send("release", "released")

                # Stop with a cached or spilled LR. In the nested cases,
                # each frame must resume at its own return address.
                cached, gate, volatile, *ec = sites("wait-sites")
                check_wait("cached", cached)
                check_wait("cached", cached, gate)
                check_wait("volatile", volatile)
                if target.stem.endswith("Ec"):
                    home, caller = ec
                    check_wait("home", home)
                    check_wait("home", home, caller)

                # The unbalanced helpers and chained fragment must stay
                # unpatched. Only the balanced function should be timed.
                with telemetry.start_win_live_hook_capture(
                    child.pid,
                    sites("unwind-sites"),
                    agent_path=agent,
                    granularity=telemetry.WIN_GRANULARITY_ENTRY_EXIT,
                ) as unwind:
                    status = unwind.poll()
                    check(status.hooked_functions == 1, status)
                    skipped = status.skipped_counts[
                        telemetry.HOOK_SKIP_UNSUPPORTED_INSN
                    ]
                    check(skipped == 5, status)
                    send("unwind", "ok")
                    status = unwind.poll()
                    check(status.counts == (0, 0, 0, 0, 0, 1), status)
                    check(set(unwind.read_durations()) == {5}, status)

                with telemetry.start_win_live_hook_capture(
                    child.pid, sites("extra"), agent_path=agent
                ) as probes:
                    send("probe", "ok")
                    status = probes.poll()
                    check(status.counts == (1, 2, 2, 1), status)
                    probes.set_config(granularity=telemetry.WIN_GRANULARITY_ENTRY_EXIT)
                    send("timed", "ok")
                    status = probes.poll()
                    check(status.counts == (1, 2, 2, 1), status)
                    check(len(probes.read_durations()) == 4, status)
            else:
                # The OS lookup itself would consume this table guard.
                send("guard-table", "ok")
                with attach_one("step-site") as blocked_table:
                    status = blocked_table.poll()
                    check(status.hooked_functions == 0, status)
                    send("landing", "original")
                send("restore-table", "ok")

                # Unrelated guarded unwind data must survive the fallback.
                send("guard", "guarded")
                with attach_one("step-site") as fallback:
                    check(fallback.poll().hotpatched_functions == 1, "missing pad")
                    send("landing", "patched")
                with attach_one("resume-site") as protected:
                    status = protected.poll()
                    check(status.hooked_functions == 0, status)
                    check(
                        status.skipped_counts[telemetry.HOOK_SKIP_UNSUPPORTED_INSN]
                        == 1,
                        status,
                    )
                send("unguard", "intact")
                send("landing", "original")

                # Apparent padding belongs to the preceding instruction.
                with attach_one("adjacent") as adjacent:
                    status = adjacent.poll()
                    check(status.hooked_functions == 0, status)
                    check(
                        status.skipped_counts[telemetry.HOOK_SKIP_TOO_SMALL] == 1,
                        status,
                    )
                    send("neighbor", "intact")

                # The saved exception context points into the trampoline even
                # while the faulting thread is executing its handler elsewhere.
                for command in ("block", "fiber", "step"):
                    site = "step-site" if command == "step" else "resume-site"
                    with attach_one(site) as pending:
                        status = pending.poll()
                        check(status.hooked_functions == 1, status)
                        if command == "step":
                            check(status.hotpatched_functions == 1, status)
                        send(command, "blocked")
                        try:
                            pending.stop()
                        except OSError:
                            pass
                        else:
                            raise AssertionError("detached with a pending continuation")
                        send("unblock", "resumed")
                        pending.stop()
            send("quit", "bye")
            result = child.wait(timeout=5)
            check(result == 0, result)
        finally:
            watchdog.cancel()
            watchdog.join()
            if child.poll() is None:
                child.kill()


if __name__ == "__main__":
    if not ARM64 and not ctypes.windll.kernel32.IsProcessorFeaturePresent(40):
        sys.exit(77)
    # Pin CMake's exact DLL even in multi-config, out-of-source builds.
    with patch.object(
        telemetry, "find_telemetry_library_path", return_value=Path(sys.argv[2])
    ):
        exercise(Path(sys.argv[1]), Path(sys.argv[3]))

# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Live x64 smoke test for CTest using only the Python standard library."""

import ctypes
import subprocess
import sys
from pathlib import Path
from threading import Timer
from unittest.mock import patch

from perfecthash import _telemetry as telemetry


def exercise(target: Path, agent: Path) -> None:
    with subprocess.Popen(
        [str(target)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as child:
        watchdog = Timer(45, child.kill)
        watchdog.start()
        try:
            assert child.stdout is not None
            line = child.stdout.readline().split()
            assert len(line) == 15
            functions = [
                (int(line[i], 16), int(line[i + 1]), i // 2) for i in range(1, 15, 2)
            ]
            symbols = telemetry.resolve_module_symbols_win(target, int(line[0], 16))
            assert symbols.pdb_status == telemetry.PDB_STATUS_MATCHED
            assert any("?PhPrivateSymbol@" in s.symbol_name for s in symbols.symbols)

            def send(command: str, expected: str) -> None:
                assert child.stdin is not None and child.stdout is not None
                child.stdin.write(command + "\n")
                child.stdin.flush()
                assert child.stdout.readline().strip() == expected, command

            with telemetry.start_win_live_hook_capture(
                child.pid, functions, agent_path=agent
            ) as capture:
                for mode in range(3):
                    capture.set_config(counter_mode=mode)
                    send("once", "ok")
                    assert capture.poll().counts == (1, 1, 1, 0, 0, 0, 0)
                capture.set_config(granularity=telemetry.WIN_GRANULARITY_ENTRY_EXIT)
                send("throw", "caught")
                send("hold", "held")
                assert capture.poll().counts[4:] == (1, 1, 1)
            send("release", "released")
            send("once", "ok")
            # An image handler covering a fault in the first instruction
            # must still run. The agent should decline this candidate.
            assert child.stdin is not None
            child.stdin.write("handler\n")
            child.stdin.flush()
            entry, size = child.stdout.readline().split()
            with telemetry.start_win_live_hook_capture(
                child.pid, [(int(entry, 16), int(size), 0)], agent_path=agent
            ) as guarded:
                status = guarded.poll()
                assert status.skipped_counts[telemetry.HOOK_SKIP_UNSUPPORTED_INSN] == 1
                send("fault", "handled")
            send("quit", "bye")
            assert child.wait(timeout=5) == 0
        finally:
            watchdog.cancel()
            watchdog.join()
            if child.poll() is None:
                child.kill()


if __name__ == "__main__":
    if not ctypes.windll.kernel32.IsProcessorFeaturePresent(40):  # PF_AVX2
        sys.exit(77)
    # Pin CMake's exact DLL even in multi-config, out-of-source builds.
    with patch.object(
        telemetry, "find_telemetry_library_path", return_value=Path(sys.argv[2])
    ):
        exercise(Path(sys.argv[1]), Path(sys.argv[3]))

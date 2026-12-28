# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""A terminal export must preserve the dashboard's ordering and profile counts."""

import pytest

from perfecthash.scope.export import export
from perfecthash.ui.phscope_io import FunctionRecord, ModuleRecord, ScopeArtifact
from perfecthash.ui.server import ScopeLiveServer


def test_per_module_phase_order() -> None:
    trace = ScopeArtifact(
        [ModuleRecord(0, 4096, "exe"), ModuleRecord(4096, 4096, "lib")],
        [
            FunctionRecord(16, 16, 0, "init"),
            FunctionRecord(32, 16, 0, "emit"),
            FunctionRecord(48, 16, 0, "parse"),
            FunctionRecord(4096, 16, 1, "emit"),
        ],
    )
    trace.append_epoch([3, 2, 6, 100])
    trace.append_epoch([1, 26, 1, 100], phase_id=1)
    assert export(trace, "lld", 0) == b"parse\ninit\nemit\n"
    assert export(trace, "msvc", 0) == b"parse\r\ninit\r\nemit\r\n"
    assert export(trace, "fdata", 1) == b"no_lbr\n1 emit 0 200\n"
    with ScopeLiveServer(trace, mode="replay") as server:
        for fmt in ("lld", "msvc", "fdata"):
            assert export(trace, fmt, 0) == server.export(fmt, module_index=0)
    for module in (-1, 2, None):
        with pytest.raises(ValueError, match="module"):
            export(trace, "lld", module)
    with pytest.raises(ValueError, match="format"):
        export(trace, "other", 0)


def test_single_module_escaping_and_unnamed_symbols() -> None:
    trace = ScopeArtifact(
        [ModuleRecord(0, 4096, "exe")],
        [
            FunctionRecord(0, 4, 0, ""),
            FunctionRecord(4, 4, 0, "x y"),
            FunctionRecord(8, 4, 0, "x y"),
            FunctionRecord(12, 4, 0, "x\ny"),
        ],
    )
    trace.append_epoch([1, 2, 3, 4])
    assert export(trace, "fdata") == b"no_lbr\n1 x\\ y 0 5\n"

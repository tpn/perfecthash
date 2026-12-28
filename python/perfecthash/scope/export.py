# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Phase-clustered linker order files and count-only profiles."""

from perfecthash.ui.phscope_io import ScopeArtifact
from perfecthash.ui.server import _export


def export(trace: ScopeArtifact, fmt: str, module_index: int | None = None) -> bytes:
    """Use the dashboard's per-image exporter without opening a server socket."""
    if fmt not in ("lld", "msvc", "fdata"):
        raise ValueError("unsupported export format")
    if module_index is None:
        if len(trace.modules) != 1:
            raise ValueError("select a module for export")
        module_index = 0
    if not 0 <= module_index < len(trace.modules):
        raise ValueError("invalid module index")
    return _export(trace, fmt, module_index)

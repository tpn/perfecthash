#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Compatibility wrapper for perfecthash.docs.build_research_catalog."""

import sys
from importlib.util import find_spec
from pathlib import Path

PYTHON_SRC = Path(__file__).resolve().parents[1] / "python"

# Standalone archive builds run on system Python without package dependencies.
if __name__ == "__main__" or find_spec("pydantic") is None:
    sys.path.insert(0, str(PYTHON_SRC / "perfecthash"))
    from docs import build_research_catalog as _impl
else:
    sys.path.insert(0, str(PYTHON_SRC))
    from perfecthash.docs import build_research_catalog as _impl

if __name__ == "__main__":
    raise SystemExit(_impl.main())


def __getattr__(name: str) -> object:
    return getattr(_impl, name)


sys.modules[__name__] = _impl

#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Compatibility wrapper for perfecthash.docs.site."""

import sys
from pathlib import Path

PYTHON_SRC = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(PYTHON_SRC))
from perfecthash.docs import site as _impl  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(_impl.main())


def __getattr__(name: str) -> object:
    return getattr(_impl, name)


sys.modules[__name__] = _impl

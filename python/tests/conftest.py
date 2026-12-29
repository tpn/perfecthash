# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the maintainer command and inventory tests."""

from __future__ import annotations

import importlib
from collections.abc import Iterator

import pytest
import typer


@pytest.fixture(scope="module")
def app() -> Iterator[typer.Typer]:
    """Opt into maintainer commands when CI tests an installed wheel."""
    from perfecthash import cli
    from perfecthash.discovery import source_checkout_root

    if source_checkout_root(cli.__file__) is not None:
        yield cli.app
        return
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("PERFECTHASH_DEV_CLI", "1")
            yield importlib.reload(cli).app
    finally:
        importlib.reload(cli)

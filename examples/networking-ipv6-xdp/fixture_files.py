# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Keep failed writes from leaving a valid-looking prefix of a fixture."""

import os
import stat
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def directory_mask():
    """Allow owner access during mkdir in these single-threaded tools."""
    if os.name != "posix":
        yield 0
        return
    # Repairing permissions after creation can clear inherited setgid.
    # Restore the original mask before opening any fixture files.
    mask = os.umask(0o077)
    try:
        os.umask(mask & ~0o700)
        yield mask
    finally:
        os.umask(mask)


def undo_link(source, path):
    with suppress(FileNotFoundError):
        if os.path.samestat(source.stat(), path.lstat()):
            path.unlink()


@contextmanager
def new_files(*paths):
    # A killed writer may leave scratch files. Only publish closed streams
    # and never replace a destination created while generation was running.
    scratch = ExitStack()
    try:
        pending = []
        with ExitStack() as opened:
            files = []
            for path in paths:
                if os.path.lexists(path):
                    raise FileExistsError(path)
                with directory_mask():
                    directory = scratch.enter_context(
                        TemporaryDirectory(dir=path.parent, prefix=".fixture-"))
                source = Path(directory) / path.name
                files.append(opened.enter_context(source.open("xb")))
                parent = path.parent.stat()
                if (parent.st_mode & stat.S_ISGID and
                        os.fstat(files[-1].fileno()).st_gid != parent.st_gid):
                    raise PermissionError("fixture did not inherit its parent group")
                pending.append((source, path))
            yield files
        with ExitStack() as rollback:
            for source, path in pending:
                os.link(source, path)
                rollback.callback(undo_link, source, path)
            rollback.pop_all()
    finally:
        # A reader can temporarily prevent deletion on Windows. Removing
        # the scratch links must not change the result of publication.
        with suppress(OSError):
            scratch.close()

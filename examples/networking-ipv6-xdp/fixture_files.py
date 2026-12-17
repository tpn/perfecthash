# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Keep failed writes from leaving a valid-looking prefix of a fixture."""

import os
import stat
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def directory_mask(search_only=False):
    """Allow owner access during mkdir in these single-threaded tools."""
    if os.name != "posix":
        yield 0
        return
    # Repairing permissions after creation can clear inherited setgid.
    # Restore the original mask before opening any fixture files.
    mask = os.umask(0o077)
    try:
        # O_PATH lets a writer keep an inherited setgid directory
        # with write and search but no read permission.
        if search_only and not mask & 0o300:
            os.umask(mask)
            yield 0
        else:
            os.umask(mask & ~0o700)
            yield mask
    finally:
        os.umask(mask)


@contextmanager
def directory_handle(path, created, parent=None):
    """Open a new directory even if a Linux default ACL removed owner read."""
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    if not created.st_mode & stat.S_IRUSR and hasattr(os, "O_PATH"):
        # O_PATH cannot be passed to fchmod. Follow only the descriptor
        # we own, never the original name, when restoring owner access.
        handle = os.open(path, flags | os.O_PATH, dir_fd=parent)
        try:
            if not os.path.samestat(created, os.fstat(handle)):
                raise OSError("output directory changed")
            if created.st_mode & 0o700 == 0o300:
                # Relative links need only write and search. Keeping this
                # handle avoids a chmod that might clear inherited setgid.
                yield handle
                return
            bound = f"/proc/self/fd/{handle}"
            mode = stat.S_IMODE(created.st_mode) | 0o700
            if not os.path.isdir("/proc/self/fd"):
                raise PermissionError("owner ACL repair requires descriptor links")
            os.chmod(bound, mode)
            if stat.S_IMODE(os.fstat(handle).st_mode) != mode:
                raise PermissionError("cannot preserve inherited setgid")
            fd = os.open(bound, os.O_DIRECTORY | os.O_RDONLY)
        finally:
            os.close(handle)
    else:
        fd = os.open(path, flags | os.O_RDONLY, dir_fd=parent)
    try:
        if not os.path.samestat(created, os.fstat(fd)):
            raise OSError("output directory changed")
        yield fd
    finally:
        os.close(fd)


def private_directory(path):
    if os.name == "posix":
        info = path.lstat()
        # A restrictive default ACL may already allow write and search.
        # Avoid chmod in that case to retain a nonmember setgid group.
        if info.st_mode & 0o777 not in (0o300, 0o700):
            with directory_handle(path, info) as fd:
                mode = 0o700 | (info.st_mode & stat.S_ISGID)
                os.fchmod(fd, mode)
                if stat.S_IMODE(os.fstat(fd).st_mode) != mode:
                    raise PermissionError("cannot preserve private staging mode")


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
                    stage = Path(scratch.enter_context(
                        TemporaryDirectory(dir=path.parent, prefix=".fixture-")))
                private_directory(stage)
                source = stage / path.name
                files.append(opened.enter_context(source.open("xb")))
                parent = path.parent.stat()
                if (parent.st_mode & stat.S_ISGID and
                        os.fstat(files[-1].fileno()).st_gid != parent.st_gid):
                    raise PermissionError("fixture did not inherit its parent group")
                pending.append((source, path))
            yield files
        # Catch a competing writer before publishing any part. A final
        # name may change ownership immediately after link(), so never
        # attempt to unlink a public path during rollback.
        for _, path in pending:
            if os.path.lexists(path):
                raise FileExistsError(path)
        for source, path in pending:
            os.link(source, path)
    finally:
        # A reader can temporarily prevent deletion on Windows. Removing
        # the scratch links must not change the result of publication.
        with suppress(OSError):
            scratch.close()

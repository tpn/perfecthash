# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Keep failed writes from leaving a valid-looking prefix of a fixture."""

import os
import secrets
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


@contextmanager
def staging_area(path):
    if os.name == "nt":
        with TemporaryDirectory(dir=path.parent, prefix=".fixture-") as stage:
            yield Path(stage) / path.name, None, None
        return

    access = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
    parent = os.open(path.parent, access | os.O_DIRECTORY)
    try:
        name = ".fixture-" + secrets.token_hex(12)
        with directory_mask():
            os.mkdir(name, 0o700, dir_fd=parent)
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        try:
            with directory_handle(name, info, parent) as fd:
                # Avoid chmod if owner write and search are sufficient.
                if info.st_mode & 0o777 not in (0o300, 0o700):
                    mode = 0o700 | (info.st_mode & stat.S_ISGID)
                    os.fchmod(fd, mode)
                    if stat.S_IMODE(os.fstat(fd).st_mode) != mode:
                        raise PermissionError("cannot preserve private staging mode")
                yield path.parent / name / path.name, parent, fd
        finally:
            with suppress(OSError):
                current = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if os.path.samestat(info, current):
                    os.rmdir(name, dir_fd=parent)
    finally:
        os.close(parent)


def check_parent(path, parent):
    if parent is not None and not os.path.samestat(os.fstat(parent), path.parent.stat()):
        raise OSError("output parent changed")


def open_fixture(source, fd):
    if fd is None:
        return source.open("xb")
    return open(source, "xb", opener=lambda _, flags:
                os.open(source.name, flags, 0o666, dir_fd=fd))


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
                source, parent, fd = scratch.enter_context(staging_area(path))
                stream = opened.enter_context(open_fixture(source, fd))
                if fd is not None:
                    scratch.callback(os.unlink, source.name, dir_fd=fd)
                    info = os.fstat(parent)
                    if (info.st_mode & stat.S_ISGID and
                            os.fstat(stream.fileno()).st_gid != info.st_gid):
                        raise PermissionError("fixture did not inherit its parent group")
                files.append(stream)
                pending.append((source, path, parent, fd))
            yield files
        # A final name may change ownership immediately after link().
        # Never attempt to unlink a public path during rollback.
        for _, path, parent, _ in pending:
            check_parent(path, parent)
            if os.path.lexists(path):
                raise FileExistsError(path)
        for source, path, parent, fd in pending:
            if fd is None:
                os.link(source, path)
            else:
                check_parent(path, parent)
                os.link(source.name, path.name, src_dir_fd=fd, dst_dir_fd=parent)
        for _, path, parent, _ in pending:
            check_parent(path, parent)
    finally:
        # A reader can temporarily prevent deletion on Windows. Removing
        # the scratch links must not change the result of publication.
        with suppress(OSError):
            scratch.close()

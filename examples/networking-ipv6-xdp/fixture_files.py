# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Keep failed writes from leaving a valid-looking prefix of a fixture."""

import ctypes
import errno
import os
import secrets
import stat
import sys
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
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


def check_stage(parent, name, fd):
    current = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not os.path.samestat(os.fstat(fd), current):
        raise OSError("staging directory changed")


def rename_new(parent, source, target):
    # Like the string-prefix example, require an exclusive rename.
    # Ordinary POSIX rename can replace an existing empty directory.
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rename, exclusive = libc.renameat2, 1  # RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(libc, "renameatx_np"):
        rename, exclusive = libc.renameatx_np, 4  # RENAME_EXCL
    else:
        raise OSError(errno.ENOSYS, "exclusive directory rename unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                       ctypes.c_char_p, ctypes.c_uint]
    if rename(parent, os.fsencode(source), parent, os.fsencode(target), exclusive):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


@contextmanager
def cleanup_slot(parent, name, fd):
    # Reserve an empty sibling before writing. Rollback can then replace
    # it even when the failed write has exhausted the filesystem quota.
    trash = Path(name).with_name(".discard-" + secrets.token_hex(12))
    os.mkdir(trash, 0, dir_fd=parent)
    reserved = os.stat(trash, dir_fd=parent, follow_symlinks=False)

    def discard(files, writable=None):
        # A concurrent rename out of the staging name and this claim
        # cannot both win. Check identity again after taking the name.
        check_stage(parent, name, fd)
        current = os.stat(trash, dir_fd=parent, follow_symlinks=False)
        if not os.path.samestat(reserved, current):
            raise OSError("cleanup directory changed")
        os.replace(name, trash, src_dir_fd=parent, dst_dir_fd=parent)
        try:
            check_stage(parent, trash, fd)
        except OSError:
            try:
                rename_new(parent, trash, name)
            except OSError:
                print(f"preserved displaced directory at {trash}", file=sys.stderr)
            raise
        if writable is not None:
            os.fchmod(fd, writable)
        for file in files:
            with suppress(OSError):
                os.unlink(file, dir_fd=fd)
        os.rmdir(trash, dir_fd=parent)

    try:
        yield discard
    finally:
        with suppress(OSError):
            current = os.stat(trash, dir_fd=parent, follow_symlinks=False)
            if os.path.samestat(reserved, current):
                os.rmdir(trash, dir_fd=parent)


@dataclass
class Parent:
    fd: int
    base: Path
    info: os.stat_result

    def check(self, path):
        if not os.path.samestat(self.info, path.parent.stat()):
            raise OSError("output parent changed")
        if self.fd is not None:
            current = os.stat(self.base, dir_fd=self.fd)
            if not os.path.samestat(self.info, current):
                raise OSError("output anchor moved")


@contextmanager
def output_parent(path):
    access = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
    try:
        parent = os.open(path.parent, access | os.O_DIRECTORY)
    except PermissionError:
        if access != os.O_RDONLY:
            raise
    else:
        try:
            yield Parent(parent, Path("."), os.fstat(parent))
        finally:
            os.close(parent)
        return

    # Some POSIX builds lack a search-only open. A separate scratch
    # directory gives us a stable path to its parent even if the owner
    # mask removes all access from the final rule directory.
    original = path.parent.stat()
    anchor = path.parent / (".anchor-" + secrets.token_hex(12))
    with directory_mask():
        anchor.mkdir(mode=0o700)
    info = anchor.lstat()
    try:
        with directory_handle(anchor, info) as fd:
            handle = Parent(fd, Path(".."), original)
            handle.check(path)
            try:
                yield handle
            finally:
                with suppress(OSError):
                    name = handle.base / anchor.name
                    check_stage(fd, name, fd)
                    os.rmdir(name, dir_fd=fd)
    finally:
        with suppress(OSError):
            if os.path.samestat(info, anchor.lstat()):
                anchor.rmdir()


@contextmanager
def staging_area(path):
    if os.name == "nt":
        with TemporaryDirectory(dir=path.parent, prefix=".fixture-") as stage:
            parent = Parent(None, Path("."), path.parent.stat())
            yield Path(stage) / path.name, parent, None, None
        return

    with output_parent(path) as handle:
        parent = handle.fd
        leaf = ".fixture-" + secrets.token_hex(12)
        name = handle.base / leaf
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
                with cleanup_slot(parent, name, fd) as discard:
                    yield path.parent / leaf / path.name, handle, fd, discard
        finally:
            with suppress(OSError):
                current = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if os.path.samestat(info, current):
                    os.rmdir(name, dir_fd=parent)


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
                area = scratch.enter_context(staging_area(path))
                source, parent, fd, discard = area
                stream = opened.enter_context(open_fixture(source, fd))
                if fd is not None:
                    scratch.callback(discard, (source.name,))
                    if (parent.info.st_mode & stat.S_ISGID and
                            os.fstat(stream.fileno()).st_gid != parent.info.st_gid):
                        raise PermissionError("fixture did not inherit its parent group")
                files.append(stream)
                pending.append((source, path, parent, fd))
            yield files
        # A final name may change ownership immediately after link().
        # Never attempt to unlink a public path during rollback.
        for _, path, parent, _ in pending:
            parent.check(path)
            if os.path.lexists(path):
                raise FileExistsError(path)
        for source, path, parent, fd in pending:
            parent.check(path)
            if fd is None:
                os.link(source, path)
            else:
                check_stage(parent.fd, parent.base / source.parent.name, fd)
                os.link(source.name, parent.base / path.name,
                        src_dir_fd=fd, dst_dir_fd=parent.fd)
        for _, path, parent, _ in pending:
            parent.check(path)
    finally:
        # A reader can temporarily prevent deletion on Windows. Removing
        # the scratch links must not change the result of publication.
        with suppress(OSError):
            scratch.close()

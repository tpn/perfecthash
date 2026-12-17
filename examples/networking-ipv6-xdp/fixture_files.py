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
def directory_handle(path, created, parent=None, *, private=False):
    """Open a new directory even if a Linux default ACL removed owner read."""
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    if not created.st_mode & stat.S_IRUSR and hasattr(os, "O_PATH"):
        # O_PATH cannot be passed to fchmod. Follow only the descriptor
        # we own, never the original name, when restoring owner access.
        handle = os.open(path, flags | os.O_PATH, dir_fd=parent)
        try:
            if not os.path.samestat(created, os.fstat(handle)):
                raise OSError("output directory changed")
            if created.st_mode & (0o777 if private else 0o700) == 0o300:
                # Relative links need only write and search. Keeping this
                # handle avoids a chmod that might clear inherited setgid.
                yield handle
                return
            bound = f"/proc/self/fd/{handle}"
            mode = stat.S_IMODE(created.st_mode) | 0o700
            if private:
                mode &= ~0o077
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


def rename_new(parent, source, target, destination=None):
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
    dest = parent if destination is None else destination
    if rename(parent, os.fsencode(source), dest, os.fsencode(target), exclusive):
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
            # A failed mode change may have left write access intact.
            with suppress(OSError):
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
    info: os.stat_result

    def check(self, path):
        if not os.path.samestat(self.info, path.parent.stat()):
            raise OSError("output parent changed")


@contextmanager
def output_parent(path):
    # A pathname, or ".." through a movable child, can redirect a
    # hard link after the last identity check. Require the parent
    # descriptor itself before creating any scratch files.
    access = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
    parent = os.open(path.parent, access | os.O_DIRECTORY)
    try:
        yield Parent(parent, os.fstat(parent))
    finally:
        os.close(parent)


@contextmanager
def windows_directory(directory, names, mode=0o777):
    """Deny renames of this Windows scratch directory until close."""
    from ctypes import wintypes as win

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    create = api.CreateFileW
    create.argtypes = (win.LPCWSTR, win.DWORD, win.DWORD, win.LPVOID,
                       win.DWORD, win.DWORD, win.HANDLE)
    create.restype = win.HANDLE
    close = api.CloseHandle
    close.argtypes = (win.HANDLE,)
    update = api.SetFileInformationByHandle
    update.argtypes = (win.HANDLE, ctypes.c_int, win.LPVOID, win.DWORD)
    directory.mkdir(mode=mode)
    original = directory.lstat()

    # DELETE access, share read/write only, OPEN_EXISTING,
    # FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT.
    handle = create(str(directory), 0x10000, 3, None, 3, 0x02200000, None)
    if handle == win.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())

    def publish(target):
        name = os.path.abspath(target).encode("utf-16-le", "surrogatepass")

        class RenameInfo(ctypes.Structure):
            _fields_ = [("flags", win.DWORD), ("root", win.HANDLE),
                        ("length", win.DWORD), ("name", ctypes.c_char * len(name))]

        info = RenameInfo()
        info.length = len(name)
        ctypes.memmove(ctypes.addressof(info) + RenameInfo.name.offset, name, len(name))
        # FileRenameInfo, full path and no replacement.
        if not update(handle, 3, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())

    try:
        if not os.path.samestat(original, directory.lstat()):
            raise OSError("staging directory changed")
        yield publish
    finally:
        try:
            # A successful rename removed the scratch name. Otherwise
            # discard only known files while the name is still locked.
            with suppress(OSError):
                if os.path.samestat(original, directory.lstat()):
                    for name in names:
                        with suppress(OSError):
                            (directory / name).unlink()
                    # FileDispositionInfo deletes the empty directory on
                    # close. A busy file may prevent scratch cleanup.
                    delete = ctypes.c_ubyte(1)
                    update(handle, 4, ctypes.byref(delete), ctypes.sizeof(delete))
        finally:
            close(handle)


@contextmanager
def staging_area(path):
    if os.name == "nt":
        parent = Parent(None, path.parent.stat())
        stage = path.with_name(".fixture-" + secrets.token_hex(12))
        with windows_directory(stage, (path.name,), 0o700):
            yield stage / path.name, parent, None, None
        return

    with output_parent(path) as handle:
        parent = handle.fd
        name = ".fixture-" + secrets.token_hex(12)
        with directory_mask():
            os.mkdir(name, 0o700, dir_fd=parent)
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        try:
            with directory_handle(name, info, parent, private=True) as fd:
                # Avoid chmod if owner write and search are sufficient.
                if os.fstat(fd).st_mode & 0o777 not in (0o300, 0o700):
                    mode = 0o700 | (info.st_mode & stat.S_ISGID)
                    os.fchmod(fd, mode)
                    if stat.S_IMODE(os.fstat(fd).st_mode) != mode:
                        raise PermissionError("cannot preserve private mode and setgid")
                with cleanup_slot(parent, name, fd) as discard:
                    yield path.parent / name / path.name, handle, fd, discard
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
                check_stage(parent.fd, source.parent.name, fd)
                os.link(source.name, path.name,
                        src_dir_fd=fd, dst_dir_fd=parent.fd)
        for _, path, parent, _ in pending:
            parent.check(path)
    finally:
        # A reader can temporarily prevent deletion on Windows. Removing
        # the scratch links must not change the result of publication.
        with suppress(OSError):
            scratch.close()

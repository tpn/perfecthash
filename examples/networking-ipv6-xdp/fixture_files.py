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
def scratch_acl(kernel, private):
    """Keep extracted files private, including their final hard links."""
    from ctypes import wintypes as win

    if not private:
        yield None
        return
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    convert = security.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = (win.LPCWSTR, win.DWORD, ctypes.POINTER(win.LPVOID), win.LPVOID)
    release = kernel.LocalFree
    release.argtypes = (win.LPVOID,)
    release.restype = win.LPVOID
    # Protected DACL, full control for System, administrators and owner.
    policy = "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)"
    descriptor = win.LPVOID()
    if not convert(policy, 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield descriptor
    finally:
        release(descriptor)


@contextmanager
def windows_directory(path, prefix, names, *, private=False):
    """Create and lock a Windows scratch directory in one operation."""
    import msvcrt
    from ctypes import wintypes as win

    # Native rename does not perform Win32 name normalization.
    reserved = (os.path.isreserved(path.name) if hasattr(os.path, "isreserved")
                else path.is_reserved())
    if (not path.name or path.name.endswith((" ", ".")) or reserved or
            any(ord(char) < 32 or char in '<>:"|?*' for char in path.name)):
        raise ValueError("expected a regular Windows output name")

    # Resolve junctions once. Use this canonical path for file writes
    # and a handle to its parent for directory creation and publication.
    base = path.parent.resolve(strict=True)
    parent = Parent(None, base.stat())
    directory = base / (prefix + secrets.token_hex(12))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    nt = ctypes.WinDLL("ntdll")

    class UnicodeString(ctypes.Structure):
        _fields_ = [("length", win.USHORT), ("maximum", win.USHORT),
                    ("buffer", win.LPWSTR)]

    class Attributes(ctypes.Structure):
        _fields_ = [("size", win.DWORD), ("root", win.HANDLE),
                    ("name", ctypes.POINTER(UnicodeString)), ("flags", win.DWORD),
                    ("security", win.LPVOID), ("quality", win.LPVOID)]

    create = kernel.CreateFileW
    create.argtypes = (win.LPCWSTR, win.DWORD, win.DWORD, win.LPVOID,
                       win.DWORD, win.DWORD, win.HANDLE)
    create.restype = win.HANDLE
    close = kernel.CloseHandle
    close.argtypes = (win.HANDLE,)
    mkdir = nt.NtCreateFile
    mkdir.argtypes = (ctypes.POINTER(win.HANDLE), win.DWORD, win.LPVOID,
                      win.LPVOID, win.LPVOID, win.DWORD, win.DWORD,
                      win.DWORD, win.DWORD, win.LPVOID, win.DWORD)
    update = nt.NtSetInformationFile
    update.argtypes = (win.HANDLE, win.LPVOID, win.LPVOID, win.DWORD, win.DWORD)
    # Add subdirectory, traverse and read attributes, no delete sharing,
    # OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS.
    root = create(str(base), 0xa4, 3, None, 3, 0x02000000, None)
    if root == win.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    root_fd = None
    handle = win.HANDLE()
    io = (win.LPVOID * 2)()  # IO_STATUS_BLOCK
    discard = True

    def publish():
        nonlocal discard
        parent.check(path)
        name = path.name.encode("utf-16-le", "surrogatepass")

        class RenameInfo(ctypes.Structure):
            _fields_ = [("flags", win.DWORD), ("root", win.HANDLE),
                        ("length", win.DWORD),
                        ("name", ctypes.c_char * (len(name) + 2))]

        info = RenameInfo(0, root, len(name))
        ctypes.memmove(ctypes.addressof(info) + RenameInfo.name.offset, name, len(name))
        # FileRenameInformation. On interruption, never delete a set
        # that might already be visible under its final name.
        discard = False
        status = update(handle, io, ctypes.byref(info), ctypes.sizeof(info), 10)
        if status < 0:
            discard = True
            raise ctypes.WinError(nt.RtlNtStatusToDosError(status))
        parent.check(path)

    try:
        # open_osfhandle transfers ownership of the handle to the fd.
        root_fd = msvcrt.open_osfhandle(root, os.O_RDONLY)
        if not os.path.samestat(parent.info, os.fstat(root_fd)):
            raise OSError("output handle changed")
        parent.check(path)
        length = 2 * len(directory.name)  # ASCII scratch name
        name = UnicodeString(length, length + 2, directory.name)
        attributes = Attributes(ctypes.sizeof(Attributes), root, ctypes.pointer(name))
        # DELETE | SYNCHRONIZE, no delete sharing, FILE_CREATE,
        # FILE_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT.
        with scratch_acl(kernel, private) as security:
            attributes.security = security
            status = mkdir(ctypes.byref(handle), 0x110000, ctypes.byref(attributes),
                           io, None, 0, 3, 2, 0x21, None, 0)
        if status < 0:
            raise ctypes.WinError(nt.RtlNtStatusToDosError(status))
        try:
            yield directory, parent, publish
        finally:
            if discard:
                for leaf in names:
                    with suppress(OSError):
                        os.unlink(directory / leaf)
                # FileDispositionInformation deletes the empty directory on
                # close. A busy file may prevent scratch cleanup.
                delete = ctypes.c_ubyte(1)
                update(handle, io, ctypes.byref(delete), ctypes.sizeof(delete), 13)
    finally:
        if handle.value:
            close(handle)
        if root_fd is None:
            close(root)
        else:
            os.close(root_fd)


@contextmanager
def staging_area(path):
    if os.name == "nt":
        with windows_directory(path, ".fixture-", (path.name,), private=True) as area:
            stage, parent, _ = area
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
                        raise PermissionError(
                            "fixture did not inherit its parent group")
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
                os.link(source, source.parent.parent / path.name)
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

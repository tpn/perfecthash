# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import bz2
import io
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from extract_rib import HEADER, networks
from fixture_files import new_files, open_fixture
from make_flows import output_directory, publish, rule_files
from test_commands import commands
from test_rules import prepare_group


def record(subtype, length, prefix, count=1):
    data = (bytes(4) + bytes([length]) + prefix + struct.pack(">H", count)
            + (bytes(6) + b"\0\2ab") * count)
    return HEADER.pack(1, 13, subtype, len(data)) + data


CHECKER = []
if __name__ == "__main__" and sys.argv[1:2] == ["--commands"]:
    CHECKER, = commands(sys.argv[2:])
    del sys.argv[1:]
elif __name__ == "__main__" and "--checker" in sys.argv:
    start = sys.argv.index("--checker")
    CHECKER = sys.argv[start + 1:]
    if not CHECKER:
        raise SystemExit("--checker requires a command")
    del sys.argv[start:]


class RibTest(unittest.TestCase):
    def test_canonical(self):
        v4 = record(2, 25, b"\xc0\x00\x02\xff", 2)
        v6 = record(4, 65, b"\x20\x01" + bytes(6) + b"\x80")
        raw = (v4 + v6 + record(2, 25, b"\xc0\x00\x02\x80")
               + record(4, 0, b"") + record(4, 8, b"\xff", 0))
        self.assertEqual(networks(io.BytesIO(raw), 4), {b"\x19\xc0\0\x02\x80"})
        self.assertEqual(networks(io.BytesIO(raw), 6),
                         {bytes(17), b"\x41\x20\x01" + bytes(6) + b"\x80" + bytes(7)})

    @unittest.skipUnless(CHECKER, "provide route-check path")
    def test_replay(self):
        extractor = Path(__file__).with_name("extract_rib.py")
        for family, subtype, width in (("4", 2, 4), ("6", 4, 16)):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                rib = Path(tmp) / "rib.bz2"
                name = "networks-\U0001f310.bin" if sys.platform == "win32" else "networks.bin"
                output = Path(tmp) / name
                # /32 ranks first by frequency. Only /64 is eligible
                # among the two equally frequent long IPv6 prefixes.
                lengths = list(range(16)) + [32]
                if family == "6":
                    lengths.extend((64, 65))
                raw = record(subtype, 32, b"\x20\x01\x0d\xb8")
                if family == "6":
                    raw += record(subtype, 64, b"\x80" + bytes(7))
                    raw += record(subtype, 65, bytes(8) + b"\x80")
                for n in reversed(lengths):
                    raw += record(subtype, n, bytes((n + 7) // 8))
                rib.write_bytes(bz2.compress(raw))
                result = subprocess.run(
                    [sys.executable, "-B", extractor, family, rib, output],
                    check=True, capture_output=True, text=True,
                )
                expected = bytearray()
                rows = ["family,length,networks,lane"]
                for n in lengths:
                    expected += bytes([n]) + bytes(width)
                    if n == 32:
                        expected += b"\x20\x20\x01\x0d\xb8" + bytes(width - 4)
                        rows.append(f"{family},32,2,0")
                    elif n == 64:
                        expected += b"\x40\x80" + bytes(15)
                        rows.append("6,64,2,1")
                    elif n == 65:
                        expected += b"\x41" + bytes(8) + b"\x80" + bytes(7)
                        rows.append("6,65,2,")
                    else:
                        pos = n + (2 if family == "6" else 1)
                        lane = pos if pos < 16 else ""
                        rows.append(f"{family},{n},1,{lane}")
                self.assertEqual(result.stdout.splitlines(), rows)
                self.assertEqual(output.read_bytes(), expected)
                command = [*CHECKER, family, output]
                success = subprocess.run(command, check=True, capture_output=True, text=True)
                count = len(expected) // (width + 1)
                self.assertIn(f"checked {count} networks", success.stdout)
                if os.name == "posix" and len(CHECKER) == 1:
                    with open(os.devnull, "rb") as sink:
                        failed = subprocess.run(command, stdout=sink,
                                                stderr=subprocess.PIPE)
                    self.assertEqual(failed.returncode, 1)
                    self.assertIn(b"failed to write verification report", failed.stderr)
                output.write_bytes(expected[:-1])
                failure = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(failure.returncode, 1)
                self.assertIn("invalid network record", failure.stderr)

    def test_truncated_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            rib, output = Path(tmp) / "rib.bz2", Path(tmp) / "fixture"
            rib.write_bytes(bz2.compress(record(2, 0, b""))[:-1])
            result = subprocess.run(
                [sys.executable, "-B", Path(__file__).with_name("extract_rib.py"),
                 "4", rib, output], capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_output_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            for paths in ((first,), (first, second)):
                with self.assertRaises(OSError):
                    with new_files(*paths) as files:
                        files[0].write(bytes(4))
                        raise OSError("simulated short fixture")
                self.assertFalse(first.exists())
                self.assertFalse(second.exists())
            second.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                with new_files(first, second):
                    self.fail("opened existing file")
            self.assertFalse(first.exists())
            self.assertEqual(second.read_bytes(), b"original")

    def test_interrupted_writer(self):
        # Exit after flushing one complete IPv6 record without unwinding
        # any context managers, as when a job is terminated mid-write.
        code = """
import os, sys
sys.path.insert(0, os.getcwd())
from pathlib import Path
from fixture_files import new_files

with new_files(Path(sys.argv[1])) as (stream,):
    stream.write(bytes(17))
    stream.flush()
    os._exit(42)
"""
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp).absolute() / "networks.bin"
            result = subprocess.run([sys.executable, "-I", "-B", "-c", code, output],
                                    cwd=Path(__file__).parent)
            self.assertEqual(result.returncode, 42)
            self.assertFalse(output.exists())
            with new_files(output) as (stream,):
                stream.write(bytes(34))
            self.assertEqual(output.read_bytes(), bytes(34))

    def test_competing_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            with self.assertRaises(FileExistsError):
                with new_files(first, second) as files:
                    for stream in files:
                        stream.write(b"staged")
                    second.write_bytes(b"original")
            self.assertFalse(first.exists())
            self.assertEqual(second.read_bytes(), b"original")
            self.assertEqual(list(Path(tmp).iterdir()), [second])

    @unittest.skipUnless(os.name == "posix", "POSIX file modes")
    def test_read_only_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "fixture"
            reference = Path(tmp) / "reference"
            prepare_group(tmp)
            original = os.umask(0o277)
            try:
                reference.write_bytes(bytes(17))
                with new_files(output) as (stream,):
                    scratch = Path(stream.name).parent.stat()
                    self.assertIn(scratch.st_mode & 0o777, (0o300, 0o700))
                    if sys.platform == "linux" and os.stat(tmp).st_mode & stat.S_ISGID:
                        self.assertTrue(scratch.st_mode & stat.S_ISGID)
                    stream.write(bytes(17))
            finally:
                os.umask(original)
            self.assertEqual(output.stat().st_mode, reference.stat().st_mode)
            self.assertEqual(output.stat().st_gid, reference.stat().st_gid)
            # An inherited owner ACL may also deny reading the files.
            output.chmod(0o600)
            reference.chmod(0o600)
            self.assertEqual(output.read_bytes(), reference.read_bytes())

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_parent_handle_required(self):
        original = os.open

        def denied(name, flags, *args, **kwargs):
            if name == parent:
                raise PermissionError("parent read denied")
            return original(name, flags, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            output = parent / "routes"
            with patch.object(os, "O_SEARCH", os.O_RDONLY, create=True), \
                    patch.object(os, "open", denied):
                for writer in (new_files(output), rule_files(output, ("flow",))):
                    with self.assertRaisesRegex(PermissionError, "parent read denied"):
                        with writer:
                            self.fail("unanchored writer")
            self.assertEqual(list(parent.iterdir()), [])

    @unittest.skipUnless(hasattr(os, "O_PATH") or hasattr(os, "O_SEARCH"),
                         "requires search handles")
    def test_search_only_parent_swap(self):
        link = os.link

        def swap(*args, **kwargs):
            parent.rename(moved)
            parent.mkdir()
            link(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            parent, moved = Path(tmp) / "before", Path(tmp) / "after"
            parent.mkdir()
            parent.chmod(0o300)
            try:
                with rule_files(parent / "rules", ("flow",)) as (stream,):
                    stream.write(b"rules")
                with patch.object(os, "link", swap):
                    with self.assertRaisesRegex(OSError, "output parent changed"):
                        with new_files(parent / "routes") as (stream,):
                            stream.write(b"complete")
            finally:
                (moved if moved.exists() else parent).chmod(0o700)
            self.assertEqual(list(parent.iterdir()), [])
            self.assertEqual((moved / "routes").read_bytes(), b"complete")
            self.assertEqual((moved / "rules/flow").read_bytes(), b"rules")
            self.assertEqual(set(moved.iterdir()), {moved / "routes", moved / "rules"})

    @unittest.skipUnless(sys.platform == "linux" and os.path.isdir("/proc/self/fd"),
                         "Linux descriptor links")
    def test_restrict_scratch_with_group_access(self):
        original = os.mkdir

        def inherited(name, mode, *, dir_fd=None):
            original(name, mode, dir_fd=dir_fd)
            os.chmod(name, 0o350, dir_fd=dir_fd)

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "routes"
            with patch.object(os, "mkdir", inherited):
                with new_files(output) as (stream,):
                    scratch = Path(stream.name).parent
                    self.assertEqual(scratch.stat().st_mode & 0o777, 0o700)
                    stream.write(b"complete")
            self.assertEqual(output.read_bytes(), b"complete")
            self.assertEqual(list(Path(tmp).iterdir()), [output])

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_denied_restore_keeps_cleanup(self):
        mkdir, chmod = os.mkdir, os.fchmod
        writing = False

        def restrict(name, mode=0o777, *, dir_fd=None):
            mkdir(name, mode & ~0o200, dir_fd=dir_fd)

        def deny(fd, mode):
            if writing:
                raise PermissionError("denied restore")
            chmod(fd, mode)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(os, "mkdir", restrict), patch.object(os, "fchmod", deny):
                with self.assertRaisesRegex(PermissionError, "denied restore"):
                    with rule_files(Path(tmp) / "rules", ("flow",)) as (stream,):
                        stream.write(b"complete")
                        writing = True
            self.assertEqual(list(Path(tmp).iterdir()), [])

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_no_allocation_during_rollback(self):
        for extractor in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "routes"
                writer = new_files(output) if extractor else rule_files(output, ("routes",))
                original = os.mkdir
                full = False

                def mkdir(*args, **kwargs):
                    if full:
                        raise OSError("no space")
                    original(*args, **kwargs)

                with patch.object(os, "mkdir", mkdir), self.assertRaisesRegex(OSError, "quota"):
                    with writer as (stream,):
                        stream.write(b"partial")
                        full = True
                        raise OSError("quota exhausted")
                self.assertEqual(list(Path(tmp).iterdir()), [])

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_replaced_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            other = Path(tmp) / "other"
            other.mkdir()
            before = other.stat().st_mode
            with self.assertRaises(FileExistsError):
                with rule_files(output, ("fixture",)) as (stream,):
                    output.symlink_to(other, target_is_directory=True)
                    stream.write(b"private")
            self.assertEqual(other.stat().st_mode, before)
            self.assertTrue(output.is_symlink())
            self.assertEqual(list(other.iterdir()), [])
            self.assertEqual(set(Path(tmp).iterdir()), {output, other})

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_moved_parent_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent, moved = Path(tmp) / "parent", Path(tmp) / "moved"
            parent.mkdir()
            output = parent / "rules"
            with self.assertRaisesRegex(OSError, "writer failed"):
                with rule_files(output, ("first", "second")) as files:
                    files[0].write(b"staged")
                    parent.rename(moved)
                    raise OSError("writer failed")
            self.assertEqual(list(moved.iterdir()), [])

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_parent_access_revoked(self):
        original = os.stat
        revoked = False

        def lookup(path, *args, **kwargs):
            if revoked and kwargs.get("dir_fd") is not None:
                raise PermissionError("parent access revoked")
            return original(path, *args, **kwargs)

        def moved(parent, source, target, destination, fd):
            nonlocal revoked
            os.rename(source, target, src_dir_fd=parent, dst_dir_fd=destination)
            revoked = True
            raise PermissionError("access lost after move")

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "rules"
            with patch.object(os, "stat", lookup), patch("make_flows.publish", moved):
                with self.assertRaisesRegex(PermissionError, "access lost after move"):
                    with rule_files(output, ("first",)) as (stream,):
                        stream.write(b"complete")
            self.assertEqual((output / "first").read_bytes(), b"complete")

        revoked = False
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "rules"
            with patch.object(os, "stat", lookup), self.assertRaises(PermissionError):
                with rule_files(output, ("first",)) as (stream,):
                    stream.write(b"complete")
                    next(Path(tmp).glob(".fixture-*/.flows-*")).rename(output)
                    revoked = True
            self.assertEqual((output / "first").read_bytes(), b"complete")

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_move_during_cleanup(self):
        def race(source, target, **kwargs):
            os.rename(source, "saved", src_dir_fd=kwargs["src_dir_fd"],
                      dst_dir_fd=kwargs["src_dir_fd"])
            raise FileNotFoundError(source)

        for extractor in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "routes"
                writer = new_files(output) if extractor else rule_files(output, ("routes",))
                with patch.object(os, "replace", race), self.assertRaisesRegex(OSError, "abort"):
                    with writer as (stream,):
                        stream.write(b"complete")
                        raise OSError("abort")
                self.assertFalse(output.exists())
                pattern = "saved/routes" if extractor else ".fixture-*/saved/routes"
                self.assertEqual(next(Path(tmp).glob(pattern)).read_bytes(), b"complete")

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_restore_displaced_stage(self):
        replace = os.replace

        def swap(name, target, **kwargs):
            parent = kwargs["src_dir_fd"]
            os.rename(name, "saved", src_dir_fd=parent, dst_dir_fd=parent)
            os.mkdir(name, dir_fd=parent)
            (root / name / "other").write_bytes(b"other")
            replace(name, target, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(os, "replace", swap), self.assertRaisesRegex(OSError, "abort"):
                with new_files(root / "routes") as (stream,):
                    stage = Path(stream.name).parent
                    stream.write(b"complete")
                    raise OSError("abort")
            self.assertEqual((root / "saved/routes").read_bytes(), b"complete")
            self.assertEqual((stage / "other").read_bytes(), b"other")
            self.assertEqual(set(root.iterdir()), {stage, root / "saved"})

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_moved_parent_before_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent, moved = Path(tmp) / "parent", Path(tmp) / "moved"
            parent.mkdir()
            with self.assertRaisesRegex(OSError, "output parent changed"):
                with rule_files(parent / "rules", ("first",)) as (stream,):
                    stream.write(b"fixture")
                    parent.rename(moved)
                    parent.mkdir()
            self.assertEqual(list(moved.iterdir()), [])
            self.assertEqual(list(parent.iterdir()), [])

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_interrupted_after_rename(self):
        def interrupt(*args):
            publish(*args)
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "rules"
            names = ("first", "second")
            with patch("make_flows.publish", interrupt), self.assertRaises(KeyboardInterrupt):
                with rule_files(output, names) as files:
                    for stream in files:
                        stream.write(b"complete")
            for name in names:
                self.assertEqual((output / name).read_bytes(), b"complete")

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_replaced_rule_directory(self):
        def swap(parent, source, target, destination, fd):
            os.rename(source, "saved", src_dir_fd=parent, dst_dir_fd=parent)
            os.mkdir(source, dir_fd=parent)
            stage = next(root.glob(".fixture-*")) / source
            (stage / "other").write_bytes(b"unrelated")
            publish(parent, source, target, destination, fd)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("make_flows.publish", swap):
                with self.assertRaisesRegex(OSError, "staging directory changed"):
                    with rule_files(root / "rules", ("first",)) as (stream,):
                        stream.write(b"complete")
            self.assertFalse((root / "rules").exists())
            other = next(root.glob(".fixture-*/.flows-*/other"))
            self.assertEqual(other.read_bytes(), b"unrelated")
            self.assertEqual((other.parent.parent / "saved/first").read_bytes(),
                             b"complete")

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_replaced_outer_name(self):
        def swap(parent, source, target, destination, fd):
            outer = next(root.glob(".fixture-*"))
            outer.rename(root / "moved")
            outer.mkdir()
            (outer / source).mkdir()
            (outer / source / "other").write_bytes(b"unrelated")
            publish(parent, source, target, destination, fd)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "rules"
            with patch("make_flows.publish", swap):
                with rule_files(output, ("first",)) as (stream,):
                    stream.write(b"complete")
            self.assertEqual((output / "first").read_bytes(), b"complete")
            other = next(root.glob(".fixture-*/.flows-*/other"))
            self.assertEqual(other.read_bytes(), b"unrelated")
            self.assertEqual(list((root / "moved").iterdir()), [])

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_moved_before_rename(self):
        def moved(parent, source, target, destination, fd):
            os.rename(source, target, src_dir_fd=parent, dst_dir_fd=destination)
            raise FileNotFoundError(source)

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "rules"
            with patch("make_flows.publish", moved), self.assertRaises(FileNotFoundError):
                with rule_files(output, ("first",)) as (stream,):
                    stream.write(b"complete")
            self.assertEqual((output / "first").read_bytes(), b"complete")

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_search_only_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cwd = root / "cwd"
            cwd.mkdir()
            cwd.chmod(0o100)
            original = os.getcwd()
            try:
                os.chdir(cwd)
                output = root / "rules"
                with rule_files(output, ("fixture",)) as (stream,):
                    stream.write(b"anchored")
                self.assertTrue(os.path.samefile(".", cwd))
                self.assertEqual((output / "fixture").read_bytes(), b"anchored")
            finally:
                os.chdir(original)
                cwd.chmod(0o700)

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("setfacl"),
                         "Linux default ACLs require setfacl")
    def test_restrictive_directory_acl(self):
        import fcntl

        for permissions in ("r-x", "-wx", "---"):
            with self.subTest(owner=permissions), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                prepare_group(root)
                acl = f"d:u::{permissions},d:g::r-x,d:o::---"
                result = subprocess.run(["setfacl", "-m", acl, root], capture_output=True)
                if result.returncode:
                    self.skipTest("temporary filesystem lacks default ACLs")
                reference = root / "direct"
                reference.write_bytes(b"direct")
                control = root / "control"
                control.mkdir()
                output = root / "out"
                if permissions == "---" and not os.path.isdir("/proc/self/fd"):
                    with self.assertRaises(PermissionError):
                        with output_directory(output):
                            self.fail("inaccessible staging directory")
                    with self.assertRaises(PermissionError):
                        with new_files(root / "fixture"):
                            self.fail("inaccessible staging directory")
                    self.assertFalse(output.exists())
                    self.assertFalse((root / "fixture").exists())
                    continue
                with output_directory(output) as fd:
                    if permissions == "-wx" and hasattr(os, "O_PATH"):
                        self.assertTrue(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_PATH)
                        self.assertEqual(os.fstat(fd).st_mode, control.stat().st_mode)
                with new_files(root / "fixture") as (stream,):
                    scratch = Path(stream.name).parent.stat()
                    expected = 0o300 if permissions == "-wx" else 0o700
                    self.assertEqual(scratch.st_mode & 0o777, expected)
                    stream.write(b"fixture")
                self.assertEqual(output.stat().st_mode, control.stat().st_mode)
                output.chmod(0o700)
                generated = root / "generated"
                with rule_files(generated, ("flow",)) as (stream,):
                    stream.write(b"fixture")
                self.assertEqual(generated.stat().st_mode, control.stat().st_mode)
                generated.chmod(0o700)
                for path in (root / "fixture", generated / "flow"):
                    self.assertEqual(path.stat().st_mode, reference.stat().st_mode)
                    self.assertEqual(path.stat().st_gid, reference.stat().st_gid)

    @unittest.skipUnless(sys.platform == "linux", "Linux without procfs")
    def test_no_procfs(self):
        isdir = os.path.isdir

        def without_procfs(path):
            return path != "/proc/self/fd" and isdir(path)

        cases = [(0o777, False), (0o477, False)]
        if shutil.which("setfacl"):
            cases.append((0o777, True))
        for mask, acl in cases:
            with self.subTest(mask=mask, acl=acl), tempfile.TemporaryDirectory() as tmp:
                if acl:
                    result = subprocess.run(
                        ["setfacl", "-m", "d:u::rwx,d:g::---,d:o::---", tmp],
                        capture_output=True)
                    if result.returncode:
                        self.skipTest("temporary filesystem lacks default ACLs")
                output, direct = Path(tmp) / "generated", Path(tmp) / "direct"
                original = os.umask(mask)
                try:
                    direct.mkdir()
                    with patch.object(os.path, "isdir", without_procfs), \
                            patch.object(os, "chmod", side_effect=AssertionError):
                        with rule_files(output, ("flow",)) as (stream,):
                            stream.write(b"fixture")
                    self.assertEqual(output.stat().st_mode, direct.stat().st_mode)
                finally:
                    os.umask(original)
                    if direct.exists():
                        direct.chmod(0o700)
                    if output.exists():
                        output.chmod(0o700)
                if acl:
                    self.assertEqual((output / "flow").read_bytes(), b"fixture")

    @unittest.skipUnless(sys.platform == "linux", "Linux setgid inheritance")
    def test_lost_setgid(self):
        chmod = os.fchmod
        mkdir = os.mkdir

        def read_only(path, mode=0o777, *, dir_fd=None):
            # Exercise the inner rule directory's setgid check even
            # when a default ACL overrides umask.
            if str(path).startswith(".flows-"):
                mode &= ~0o200
            mkdir(path, mode, dir_fd=dir_fd)

        def clear_setgid(fd, mode):
            chmod(fd, mode & ~stat.S_ISGID)

        with tempfile.TemporaryDirectory() as tmp:
            prepare_group(tmp)
            if not os.stat(tmp).st_mode & stat.S_ISGID:
                self.skipTest("filesystem lacks setgid")
            output = Path(tmp) / "out"
            original = os.umask(0o277)
            try:
                with patch.object(os, "fchmod", clear_setgid), \
                        patch.object(os, "mkdir", read_only):
                    with self.assertRaisesRegex(PermissionError, "inherited setgid"):
                        with output_directory(output):
                            self.fail("lost setgid before publishing")
            finally:
                os.umask(original)
            self.assertFalse(output.exists())

    @unittest.skipUnless(os.name == "posix", "POSIX directory descriptors")
    def test_moved_extraction_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent, moved = Path(tmp) / "parent", Path(tmp) / "moved"
            parent.mkdir()
            with self.assertRaisesRegex(OSError, "output parent changed"):
                with new_files(parent / "routes") as (stream,):
                    stream.write(bytes(17))
                    parent.rename(moved)
                    parent.mkdir()
            self.assertEqual(list(parent.iterdir()), [])
            self.assertEqual(list(moved.iterdir()), [])

    def test_cleanup_after_publish(self):
        target = (os, "unlink")
        cleanup = getattr(*target)
        called = False

        def busy(*args, **kwargs):
            nonlocal called
            cleanup(*args, **kwargs)
            called = True
            raise PermissionError("simulated busy staging directory")

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "networks.bin"
            with patch.object(*target, busy):
                with new_files(output) as (stream,):
                    stream.write(bytes(17))
            self.assertTrue(called)
            self.assertEqual(output.read_bytes(), bytes(17))

    @unittest.skipUnless(os.name == "nt", "Windows directory handles")
    def test_windows_stage_locked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "rules-\U0001f310"
            with rule_files(output, ("first",)) as (stream,):
                stream.write(b"complete")
                stream.close()
                stage = next(root.glob(".flows-*"))
                with self.assertRaises(OSError):
                    stage.rename(root / "moved")
            self.assertEqual((output / "first").read_bytes(), b"complete")
            # Cover every alignment of the UTF-16 length modulo four,
            # including a name that leaves no spare structure padding.
            aligned = [root / ("a" * n) for n in range(4, 8)]
            for target in aligned:
                with rule_files(target, ("first",)) as (stream,):
                    stream.write(b"aligned")
                self.assertEqual((target / "first").read_bytes(), b"aligned")
            with self.assertRaises(OSError):
                with rule_files(root / "occupied", ("first",)) as (stream,):
                    stream.write(b"private")
                    (root / "occupied").mkdir()
            self.assertEqual(set(root.iterdir()), {output, *aligned, root / "occupied"})
            self.assertEqual(list((root / "occupied").iterdir()), [])
            with new_files(root / "routes") as (stream,):
                stream.write(b"complete")
                stream.close()
                stage = next(root.glob(".fixture-*"))
                with self.assertRaises(OSError):
                    stage.rename(root / "moved")
            self.assertEqual((root / "routes").read_bytes(), b"complete")
            self.assertEqual(list(root.glob(".fixture-*")), [])

    @unittest.skipUnless(os.name == "nt", "Windows directory handles")
    def test_windows_retargeted_parent(self):
        # Changing cwd retargets a relative path just as replacing a
        # junction would, including on hosts that disallow junctions.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            original, replacement = root / "original", root / "replacement"
            original.mkdir()
            replacement.mkdir()
            previous = os.getcwd()
            try:
                os.chdir(original)
                with self.assertRaisesRegex(OSError, "output parent changed"):
                    with rule_files(Path("rules"), ("first",)) as (stream,):
                        stream.write(b"complete")
                        os.chdir(replacement)
                self.assertEqual(list(original.iterdir()), [])
                self.assertEqual(list(replacement.iterdir()), [])
            finally:
                os.chdir(previous)

    @unittest.skipUnless(os.name == "nt", "Windows directory handles")
    def test_windows_parent_replaced_before_open(self):
        from fixture_files import Parent

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            original = root / "original"
            original.mkdir()
            previous = os.getcwd()

            def move(fd, info):
                # Keep the relative path pointing at the original
                # directory while replacing the resolved path.
                os.chdir(root)
                original.rename(root / "moved")
                original.mkdir()
                os.chdir(root / "moved")
                return Parent(fd, info)

            try:
                os.chdir(original)
                with patch("fixture_files.Parent", move):
                    with self.assertRaisesRegex(OSError, "output handle changed"):
                        with rule_files(Path("rules"), ("first",)):
                            self.fail("opened a replacement directory")
            finally:
                os.chdir(previous)
            self.assertEqual(list(original.iterdir()), [])
            self.assertEqual(list((root / "moved").iterdir()), [])

    @unittest.skipUnless(os.name == "nt", "Windows filename normalization")
    def test_windows_ambiguous_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            for leaf in ("rules.", "rules ", "rules:stream"):
                with self.assertRaises(ValueError):
                    with rule_files(Path(tmp) / leaf, ("first",)):
                        self.fail("accepted ambiguous destination")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_close_failure(self):
        @contextmanager
        def failing_close(path, fd):
            with open_fixture(path, fd) as stream:
                yield stream
            if path.name == second.name:
                raise OSError("simulated close failure")

        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            with patch("fixture_files.open_fixture", failing_close):
                with self.assertRaisesRegex(OSError, "close failure"):
                    with new_files(first, second) as files:
                        for stream in files:
                            stream.write(bytes(4))
            self.assertFalse(first.exists())
            self.assertFalse(second.exists())

    def test_reject(self):
        valid = record(2, 0, b"")
        for bad in (b"", valid[:-1], valid[:10], record(8, 0, b""),
                    record(2, 33, bytes(5)), valid[:-4] + b"\0\3ab",
                    record(4, 96, b""), record(4, 0, b"")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                networks(io.BytesIO(bad), 4)


if __name__ == "__main__":
    unittest.main()

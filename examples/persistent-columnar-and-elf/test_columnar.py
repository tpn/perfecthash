# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Reader compatibility, sidecar binding, and independent process checks."""

import gc
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import weakref
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from columnar import (
    DIGEST,
    ORDER,
    ipc,
    key_bytes,
    ordered_digest,
    pa,
    pq,
    probe,
    publish,
    resolve,
    sidecar,
    stage_file,
)


class RoundTrip(unittest.TestCase):
    def check_unmapped(self, path):
        maps = Path("/proc/self/maps")
        if sys.platform == "linux" and maps.is_file():
            name = os.fsencode(path.resolve())
            self.assertFalse(name in maps.read_bytes())

    def test_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            keys, probes = root / "keys", root / "queries"
            keys.write_bytes(struct.pack("<3Q", 7, 2**63, 0))
            probes.write_bytes(struct.pack("<3Q", 0, 8, 2**63))
            cli = [sys.executable, "-B", Path(__file__).with_name("columnar.py"),
                   tool]
            for suffix in (".arrow", ".parquet"):
                dim = root / ("dim" + suffix)
                out = root / ("out" + suffix)
                subprocess.run([*cli, "build", keys, dim], check=True, timeout=30)
                subprocess.run([*cli, "probe", dim, probes, out],
                               check=True, timeout=30)
                self.assertEqual(struct.unpack("<3I", out.read_bytes()),
                                 (2, 0xffffffff, 1))

    def test_long_staging_paths(self):
        # Both published names can fit the legacy Windows path limit
        # even though the temporary builder inputs exceed it.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).absolute()
            dest = root
            try:
                while len(str(dest)) < 247:
                    length = min(32, max(1, 246 - len(str(dest))))
                    dest = dest / ("x" * length)
                    dest.mkdir()
                # mkdir preserves the Win32 error when long paths are off.
                (dest / "long-path-check").mkdir()
            except OSError as error:
                if os.name == "nt" and error.winerror in (3, 206):
                    self.skipTest("Python cannot create long paths here")
                raise
            queries = dest / "q"
            queries.write_bytes(struct.pack("<2Q", 6, 3))
            for suffix in (".arrow", ".parquet"):
                path = dest / ("k" + suffix)
                rows = dest / ("r" + suffix)
                publish(tool, pa.array([2, 4, 6], pa.uint64()), path)
                probe(tool, path, queries, rows)
                self.assertEqual(struct.unpack("<2I", rows.read_bytes()),
                                 (2, 0xffffffff))

    def test_batch_lifetime(self):
        decoded = []

        def track(keys):
            decoded.append(weakref.ref(keys))
            return key_bytes(keys)

        inputs = []

        def make_batch(value):
            keys = pa.array([value], pa.uint64()).dictionary_encode()
            batch = pa.record_batch([keys], names=["key"])
            inputs.append(weakref.ref(batch))
            return batch

        def batches():
            for value in (7, 9):
                yield make_batch(value)
                gc.collect()
                self.assertIsNone(decoded[-1]())
                self.assertIsNone(inputs[-1]())

        with patch("columnar.key_bytes", track):
            schema = pa.schema([("key", pa.dictionary(pa.int32(), pa.uint64()))])
            result = ordered_digest(schema, batches())
        data = struct.pack("<2Q", 7, 9)
        self.assertEqual(result, hashlib.sha256(data).hexdigest().encode())

    def test_bounded_copy(self):
        class Partial(BytesIO):
            def read(self, size):
                if not 0 < size <= 1024 * 1024:
                    raise AssertionError("Unbounded read")
                return super().read(min(size, 8191))

        data = bytes(range(251)) * 5000
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "copy"
            result = stage_file(Partial(data), len(data), path)
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(result, hashlib.sha256(data).hexdigest().encode())

    def test_staging_length(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, "Short read"):
                stage_file(BytesIO(b"abc"), 4, root / "short")
            with self.assertRaisesRegex(ValueError, "grew"):
                stage_file(BytesIO(b"abc"), 2, root / "long")

    def test_failed_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dim.parquet"
            keys = pa.array([1, 2], pa.uint64())
            for suffix, target in ((".parquet", "columnar.pq.write_table"),
                                   (".arrow", "columnar.ipc.new_file")):
                with patch(target, side_effect=OSError("write failed")):
                    try:
                        publish(tool, keys, path.with_suffix(suffix))
                    except OSError as error:
                        self.assertIn("write failed", str(error))
                        self.check_unmapped(Path(temp))
                    else:
                        self.fail("Writer failure was ignored")
                self.assertEqual(list(Path(temp).iterdir()), [])
            sidecar(path).write_bytes(b"existing")
            with patch("columnar.stage_keys") as stage:
                with self.assertRaises(FileExistsError):
                    publish(tool, keys, path)
                stage.assert_not_called()
            self.assertEqual(sidecar(path).read_bytes(), b"existing")

    def test_second_link_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dim.arrow"
            keys = pa.array([4, 7, 1], pa.uint64())
            link = os.link

            def fail_last(source, dest):
                if dest == path:
                    raise OSError("second link failed")
                link(source, dest)

            with (
                patch("columnar.os.link", side_effect=fail_last),
                self.assertRaisesRegex(OSError, "second link failed"),
            ):
                publish(tool, keys, path)
            self.assertFalse(path.exists())
            self.assertFalse(sidecar(path).exists())
            publish(tool, keys, path)
            self.assertEqual(resolve(path), sidecar(path))

    def test_interrupted_link(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dim.parquet"
            keys = pa.array([4, 7, 1], pa.uint64())
            link = os.link
            for target in (sidecar(path), path):
                def interrupt_after(source, dest, target=target):
                    link(source, dest)
                    if dest == target:
                        raise KeyboardInterrupt

                with (
                    patch("columnar.os.link", side_effect=interrupt_after),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    publish(tool, keys, path)
                if target == path:
                    self.assertEqual(resolve(path), sidecar(path))
                else:
                    self.assertFalse(path.exists())
                    self.assertFalse(sidecar(path).exists())

    def test_input_changed_after_staging(self):
        run = subprocess.run
        with tempfile.TemporaryDirectory() as temp:
            for suffix in (".parquet", ".arrow"):
                path = Path(temp) / ("snapshot" + suffix)
                data = bytearray(struct.pack("<3Q", 4, 7, 1))
                keys = pa.Array.from_buffers(pa.uint64(), 3,
                                             [None, pa.py_buffer(data)])

                def change_input(*args, data=data, **kwargs):
                    struct.pack_into("<Q", data, 0, 9)
                    return run(*args, **kwargs)

                with patch("columnar.subprocess.run", side_effect=change_input):
                    publish(tool, keys, path)
                self.assertEqual(keys[0].as_py(), 9)
                if suffix == ".arrow":
                    with path.open("rb") as stream, ipc.open_file(stream) as reader:
                        column = reader.read_all().column(0).to_pylist()
                else:
                    column = pq.read_table(path).column(0).to_pylist()
                self.assertEqual(column, [4, 7, 1])
                self.assertEqual(resolve(path), sidecar(path))
                probes = path.with_name("queries")
                probes.write_bytes(struct.pack("<2Q", 4, 9))
                rows = Path(str(path) + ".rows")
                other = path.with_name("other" + suffix)
                publish(tool, keys, other)

                def replace_index(*args, other=other, path=path, **kwargs):
                    sidecar(other).replace(sidecar(path))
                    return run(*args, **kwargs)

                with patch("columnar.subprocess.run", side_effect=replace_index):
                    probe(tool, path, probes, rows)
                self.assertEqual(struct.unpack("<2I", rows.read_bytes()),
                                 (0, 0xffffffff))
                with self.assertRaisesRegex(ValueError, "sidecar digest"):
                    resolve(path)

    def test_missing_binding_skips_column_scan(self):
        with tempfile.TemporaryDirectory() as temp:
            for metadata in (None, {DIGEST: b"0" * 64}, {ORDER: b"0" * 64}):
                table = pa.table({"key": pa.array([1], pa.uint64())},
                                 metadata=metadata)
                for suffix in (".arrow", ".parquet"):
                    path = Path(temp) / ("ordinary" + suffix)
                    with path.open("wb") as stream:
                        if suffix == ".arrow":
                            with ipc.new_file(stream, table.schema) as writer:
                                writer.write_table(table)
                        else:
                            pq.write_table(table, stream)
                    with patch("columnar.ordered_digest") as scan:
                        with self.assertRaisesRegex(ValueError, "Missing .*digest"):
                            resolve(path)
                        scan.assert_not_called()

    def test_empty_dimensions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for suffix in (".arrow", ".parquet"):
                path = root / ("empty" + suffix)
                publish(tool, pa.array([2, 4, 6], pa.uint64()), path)
                (root / "queries").write_bytes(struct.pack("<Q", 4))
                index = sidecar(path).read_bytes()
                metadata = {
                    DIGEST: hashlib.sha256(index).hexdigest().encode(),
                    ORDER: hashlib.sha256(b"").hexdigest().encode(),
                }
                for name, kind, reason in [
                    ("key", pa.uint64(), "nonempty"),
                    ("key", pa.int64(), "uint64"),
                    ("other", pa.uint64(), "one dimension column"),
                ]:
                    table = pa.table({name: pa.array([], kind)}, metadata=metadata)
                    with path.open("wb") as output:
                        if suffix == ".arrow":
                            # Valid IPC file, no batches at all.
                            with ipc.new_file(output, table.schema):
                                pass
                        else:
                            pq.write_table(table, output)
                    with self.assertRaisesRegex(ValueError, reason):
                        resolve(path)
                    with self.assertRaisesRegex(ValueError, reason):
                        probe(tool, path, root / "queries", root / "rows")

    def test_invalid_ipc_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.arrow"
            table = pa.table({"key": pa.array([1, None], pa.uint64())},
                             metadata={DIGEST: b"0" * 64, ORDER: b"0" * 64})
            with (
                path.open("wb") as stream,
                ipc.new_file(stream, table.schema) as writer,
            ):
                writer.write_table(table)
            try:
                resolve(path)
            except ValueError as error:
                self.assertIn("without nulls", str(error))
                path.unlink()
                self.check_unmapped(path)
            else:
                self.fail("Null key was accepted")

    def test_preserved_metadata_after_sort(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # Cross the default ParquetFile.iter_batches() batch size.
            split = 65536
            for suffix in (".parquet", ".arrow"):
                path = root / ("sorted" + suffix)
                keys = pa.array(range(split + 2), pa.uint64())
                publish(tool, keys, path)
                if suffix == ".parquet":
                    original = pq.read_table(path)
                else:
                    with path.open("rb") as stream, ipc.open_file(stream) as reader:
                        original = reader.read_all()

                def write_split(table, path=path):
                    with path.open("wb") as output:
                        if path.suffix == ".parquet":
                            pq.write_table(table, output, row_group_size=split)
                        else:
                            with ipc.new_file(output, table.schema) as writer:
                                writer.write_table(table, max_chunksize=split)

                write_split(original)
                self.assertEqual(resolve(path), sidecar(path))
                # Only the last two rows change. Keep both original digests.
                write_split(original.take([*range(split), split + 1, split]))
                with self.assertRaisesRegex(ValueError, "ordered key"):
                    resolve(path)
                with patch("columnar.stage_file") as copy:
                    with self.assertRaisesRegex(ValueError, "ordered key"):
                        probe(tool, path, root / "queries", root / "rows")
                    copy.assert_not_called()
                # Keep the traceback live while deleting the rejected file.
                try:
                    resolve(path)
                except ValueError as error:
                    self.assertIn("ordered key", str(error))
                    path.unlink()
                    self.check_unmapped(path)
                else:
                    self.fail("Reordered input was accepted")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_fifo(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fifo"
            os.mkfifo(path)
            result = subprocess.run([tool, "build", path, path.with_suffix(".ph")],
                                    capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 1)
            self.assertIn(b"nonempty file", result.stderr)
            cli = Path(__file__).with_name("columnar.py")
            dim = path.with_suffix(".arrow")
            rows = path.with_suffix(".rows")

            def reject(*args):
                result = subprocess.run([sys.executable, "-B", cli, tool, *args],
                                        capture_output=True, timeout=15)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"regular file", result.stderr)

            reject("build", path, dim)
            for suffix in (".arrow", ".parquet"):
                fifo = path.with_suffix(suffix)
                os.mkfifo(fifo)
                reject("probe", fifo, path, rows)
                fifo.unlink()
            publish(tool, pa.array([1, 2, 3], pa.uint64()), dim)
            path.replace(sidecar(dim))
            reject("probe", dim, path, rows)

    def test_index(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            keys = pa.array([17, 2**64 - 1, 0, 2**32, 1, 2**63], pa.uint64())[1:]
            probes = root / "probes"
            probes.write_bytes(struct.pack("<6Q", 0, 1, 2**63, 7, 2**32, 2**64 - 1))
            for suffix in (".arrow", ".parquet"):
                path = root / ("dim" + suffix)
                publish(tool, keys, path)
                if suffix == ".arrow":
                    with path.open("rb") as stream, ipc.open_file(stream) as source:
                        col = source.get_batch(0).column(0)
                        self.assertTrue(col.dictionary.equals(keys))
                else:
                    with pq.ParquetFile(path) as parquet:
                        col = parquet.read().column(0)
                        encodings = parquet.metadata.row_group(0).column(0).encodings
                    self.assertIn("RLE_DICTIONARY", encodings)
                self.assertEqual(col.to_pylist(), keys.to_pylist())
                out = root / ("rows" + suffix)
                subprocess.run([tool, "probe", resolve(path), probes, out], check=True)
                self.assertEqual(struct.unpack("<6I", out.read_bytes()),
                                 (1, 3, 4, 0xffffffff, 2, 0))
                with self.assertRaises(FileExistsError):
                    publish(tool, keys, path)
                other = root / ("other" + suffix)
                publish(tool, keys.slice(1), other)
                sidecar(other).replace(sidecar(path))
                with self.assertRaises(ValueError):
                    resolve(path)


if __name__ == "__main__":
    tool = Path(sys.argv.pop(1)).resolve()
    if len(sys.argv) > 1 and sys.argv[1].startswith("--scratch="):
        directory = sys.argv.pop(1).removeprefix("--scratch=")
        if directory:
            if not Path(directory).is_dir():
                sys.exit(f"Missing columnar test scratch directory: {directory}")
            # Cover both this process and the command-line probe it starts.
            tempfile.tempdir = str(Path(directory).resolve())
            os.environ["TMPDIR"] = tempfile.tempdir
    unittest.main()

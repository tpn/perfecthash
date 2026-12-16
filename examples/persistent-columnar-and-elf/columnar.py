# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Write a dictionary of distinct dimension keys and bind its sidecar."""

import argparse
from contextlib import contextmanager
import hashlib
import mmap
import os
from pathlib import Path
import stat
import subprocess
import tempfile

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

DIGEST = b"perfecthash.key.u64.v1.sha256"
ORDER = b"perfecthash.key.u64.v1.ordered_keys_sha256"


def key_bytes(keys):
    if keys.type != pa.uint64() or keys.null_count:
        raise ValueError("Expected uint64 values without nulls")
    if not len(keys):
        return b""
    return keys.buffers()[1].slice(keys.offset * 8, len(keys) * 8)


def verify_keys(metadata, batches):
    checksum = hashlib.sha256()
    for batch in batches:
        if batch.schema.names != ["key"]:
            raise ValueError("Expected one dimension column")
        keys = batch.column(0)
        if pa.types.is_dictionary(keys.type):
            keys = keys.dictionary_decode()
        checksum.update(key_bytes(keys))
    if not metadata or metadata.get(ORDER) != checksum.hexdigest().encode("ascii"):
        raise ValueError("Missing or mismatched ordered key digest")


@contextmanager
def regular(path):
    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=opener) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError("Expected a nonempty regular file")
        yield stream


def digest(path):
    with regular(path) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().encode("ascii")


def sidecar(path):
    return path.with_name(path.name + ".ph")


def linked(source, destination):
    try:
        return os.path.samestat(source.stat(), destination.lstat())
    except FileNotFoundError:
        return False


def stage_file(stream, size, target):
    """Snapshot the checked file once, detecting short reads before use."""
    checksum = hashlib.sha256()
    with target.open("xb") as output:
        while size:
            data = stream.read(min(size, 1024 * 1024))
            if not data:
                raise ValueError("Short read while staging input")
            output.write(data)
            checksum.update(data)
            size -= len(data)
        if stream.read(1):
            raise ValueError("Input grew during staging")
    return checksum.hexdigest().encode("ascii")


def stage_keys(keys, raw, limit):
    if isinstance(keys, Path):
        with regular(keys) as stream:
            size = os.fstat(stream.fileno()).st_size
            if not size or size % 8 or size // 8 > limit:
                raise ValueError("Invalid uint64 key file size")
            return stage_file(stream, size, raw)
    if keys.type != pa.uint64() or keys.null_count or not 0 < len(keys) <= limit:
        raise ValueError("Expected a nonempty uint64 array within the row limit")
    raw.write_bytes(key_bytes(keys))
    return digest(raw)


def publish(tool, keys, path):
    """Build from a path to raw uint64 keys or an in-memory Arrow array."""
    if path.suffix not in (".parquet", ".arrow"):
        raise ValueError("Use .parquet or .arrow")
    limit = 2**31 - 1 if path.suffix == ".arrow" else 2**32 - 1
    if path.exists():
        raise FileExistsError(path)
    index = sidecar(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        raw = Path(temp) / "keys"
        ordered = stage_keys(keys, raw, limit)
        staged = Path(temp) / "dictionary"
        companion = Path(temp) / "index"
        subprocess.run([tool, "build", raw, companion], check=True)
        metadata = {DIGEST: digest(companion), ORDER: ordered}
        # Reuse the builder's input. The caller's mapping may have changed.
        # On Windows a writer traceback can keep the Arrow table alive.
        # Read after the builder exits so cleanup never unlinks a live map.
        open_input = pa.OSFile if os.name == "nt" else pa.memory_map
        with open_input(str(raw), "r") as source:
            snapshot = pa.Array.from_buffers(pa.uint64(), source.size() // 8,
                                             [None, source.read_buffer()])
            if path.suffix == ".arrow":
                codes = pa.array(range(len(snapshot)), type=pa.int32())
                column = pa.DictionaryArray.from_arrays(codes, snapshot)
                table = pa.table({"key": column}, metadata=metadata)
                with staged.open("wb") as output:
                    with ipc.new_file(output, table.schema) as writer:
                        writer.write_table(table)
            else:
                table = pa.table({"key": snapshot}, metadata=metadata)
                with staged.open("wb") as output:
                    pq.write_table(table, output, use_dictionary=["key"])

        # Stage both on the destination filesystem. Make the dictionary
        # visible last and never replace an existing output.
        try:
            os.link(companion, index)
            os.link(staged, path)
        except BaseException:
            # An interrupt may arrive just after either link succeeds.
            if linked(companion, index) and not linked(staged, path):
                index.unlink()
            raise


def expected_digest(path):
    with regular(path) as stream:
        if path.suffix == ".arrow":
            # A traceback can keep the Arrow buffers alive. On Windows a
            # retained mapping would prevent removal of a rejected file.
            source = stream
            if os.name != "nt":
                image = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
                source = pa.BufferReader(pa.py_buffer(image))
            with ipc.open_file(source) as reader:
                metadata = reader.schema.metadata
                verify_keys(metadata, (reader.get_batch(i)
                                       for i in range(reader.num_record_batches)))
        elif path.suffix == ".parquet":
            with pq.ParquetFile(stream) as reader:
                metadata = reader.metadata.metadata
                verify_keys(metadata, reader.iter_batches())
        else:
            raise ValueError("Use .parquet or .arrow")
    if not metadata or DIGEST not in metadata:
        raise ValueError("Missing sidecar digest")
    return metadata[DIGEST]


def verify(actual, expected):
    if actual != expected:
        raise ValueError("Missing or mismatched sidecar digest")


def resolve(path):
    """Check an immutable pair that the caller keeps stable through use."""
    index = sidecar(path)
    expected = expected_digest(path)
    verify(digest(index), expected)
    return index


def probe(tool, path, probes, rows):
    # The subprocess opens a path. Pin the verified bytes across that open.
    expected = expected_digest(path)
    # Prefer the system temporary root on POSIX. On Windows use the same
    # code-page-compatible directory as the native output.
    scratch = rows.parent if os.name == "nt" else None
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        index = Path(temp) / "index"
        with regular(sidecar(path)) as source:
            actual = stage_file(source, os.fstat(source.fileno()).st_size, index)
        verify(actual, expected)
        subprocess.run([tool, "probe", index, probes, rows], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("keys", type=Path)
    build.add_argument("dictionary", type=Path)
    reader = sub.add_parser("probe")
    reader.add_argument("dictionary", type=Path)
    reader.add_argument("probes", type=Path)
    reader.add_argument("rows", type=Path)
    args = parser.parse_args()
    tool = args.tool.resolve()
    if args.command == "build":
        publish(tool, args.keys, args.dictionary)
    else:
        probe(tool, args.dictionary, args.probes, args.rows)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Write a dictionary of distinct dimension keys and bind its sidecar."""

import argparse
import hashlib
import os
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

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


def ordered_digest(schema, batches):
    # Empty IPC files may supply a schema but no batches to inspect.
    if schema.names != ["key"]:
        raise ValueError("Expected one dimension column")
    kind = schema.field(0).type
    if pa.types.is_dictionary(kind):
        kind = kind.value_type
    if kind != pa.uint64():
        raise ValueError("Expected a uint64 dimension")
    checksum = hashlib.sha256()
    count = 0
    for batch in batches:
        keys = batch.column(0)
        if pa.types.is_dictionary(keys.type):
            keys = keys.dictionary_decode()
        checksum.update(key_bytes(keys))
        count += len(keys)
        # Release both the decoded array and the input before advancing.
        del keys, batch
    if not count:
        raise ValueError("Expected a nonempty dimension")
    return checksum.hexdigest().encode("ascii")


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
    index = sidecar(path)
    for destination in (path, index):
        if os.path.lexists(destination):
            raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        raw = Path(temp) / "keys"
        ordered = stage_keys(keys, raw, limit)
        staged = Path(temp) / "dictionary"
        companion = Path(temp) / "index"
        subprocess.run([tool, "build", raw, companion], check=True)
        metadata = {DIGEST: digest(companion), ORDER: ordered}
        # Reuse the builder's input. The caller's mapping may have changed.
        # Read after the builder exits. A failed writer can retain the
        # table through its traceback, so keep the staged file unmapped.
        with pa.OSFile(str(raw), "r") as source:
            snapshot = pa.Array.from_buffers(pa.uint64(), source.size() // 8,
                                             [None, source.read_buffer()])
            if path.suffix == ".arrow":
                codes = pa.array(range(len(snapshot)), type=pa.int32())
                column = pa.DictionaryArray.from_arrays(codes, snapshot)
                table = pa.table({"key": column}, metadata=metadata)
                with (
                    staged.open("wb") as output,
                    ipc.new_file(output, table.schema) as writer,
                ):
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


def checked_metadata(metadata):
    # An ordinary columnar file needs no scan when it has no sidecar binding.
    if not metadata or ORDER not in metadata:
        raise ValueError("Missing ordered key digest")
    if DIGEST not in metadata:
        raise ValueError("Missing sidecar digest")
    return metadata


def read_dimension(path):
    with regular(path) as stream:
        if path.suffix == ".arrow":
            # A retained traceback must not pin a rejected file's mapping.
            with ipc.open_file(stream) as reader:
                metadata = checked_metadata(reader.schema.metadata)
                batches = reader.num_record_batches
                ordered = ordered_digest(
                    reader.schema, (reader.get_batch(i) for i in range(batches))
                )
        elif path.suffix == ".parquet":
            with pq.ParquetFile(stream) as reader:
                metadata = checked_metadata(reader.metadata.metadata)
                ordered = ordered_digest(reader.schema_arrow, reader.iter_batches())
        else:
            raise ValueError("Use .parquet or .arrow")
    return metadata, ordered


def expected_digest(path):
    # Drop readers and decoded arrays before reporting a digest mismatch.
    metadata, ordered = read_dimension(path)
    if metadata[ORDER] != ordered:
        raise ValueError("Mismatched ordered key digest")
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

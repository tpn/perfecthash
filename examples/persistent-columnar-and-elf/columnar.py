# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Write a dictionary of distinct dimension keys and bind its sidecar."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

DIGEST = b"perfecthash.key.u64.v1.sha256"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().encode("ascii")


def sidecar(path):
    return path.with_name(path.name + ".ph")


def publish(tool, keys, path):
    if path.suffix not in (".parquet", ".arrow"):
        raise ValueError("Use .parquet or .arrow")
    if keys.type != pa.uint64() or keys.null_count or not len(keys):
        raise ValueError("Expected a nonempty uint64 array without nulls")
    if path.exists():
        raise FileExistsError(path)
    index = sidecar(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        raw = Path(temp) / "keys"
        with raw.open("wb") as stream:
            stream.write(keys.buffers()[1].slice(keys.offset * 8, len(keys) * 8))
        staged = Path(temp) / "dictionary"
        companion = Path(temp) / "index"
        subprocess.run([tool, "build", raw, companion], check=True)
        metadata = {DIGEST: digest(companion)}
        if path.suffix == ".arrow":
            codes = pa.array(range(len(keys)), type=pa.int32())
            column = pa.DictionaryArray.from_arrays(codes, keys)
            table = pa.table({"key": column}, metadata=metadata)
            with ipc.new_file(staged, table.schema) as f:
                f.write_table(table)
        else:
            table = pa.table({"key": keys}, metadata=metadata)
            pq.write_table(table, staged, use_dictionary=["key"])

        # Stage both on the destination filesystem. Make the dictionary
        # visible last and never replace an existing output.
        os.link(companion, index)
        try:
            os.link(staged, path)
        except OSError:
            index.unlink()
            raise


def resolve(path):
    if path.suffix == ".arrow":
        with pa.memory_map(str(path), "r") as source:
            metadata = ipc.open_file(source).schema.metadata
    elif path.suffix == ".parquet":
        metadata = pq.read_metadata(path).metadata
    else:
        raise ValueError("Use .parquet or .arrow")
    index = sidecar(path)
    if not metadata or metadata.get(DIGEST) != digest(index):
        raise ValueError("Missing or mismatched sidecar digest")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("keys", type=Path)
    build.add_argument("dictionary", type=Path)
    probe = sub.add_parser("probe")
    probe.add_argument("dictionary", type=Path)
    probe.add_argument("probes", type=Path)
    probe.add_argument("rows", type=Path)
    args = parser.parse_args()
    tool = args.tool.resolve()
    if args.command == "build":
        with pa.memory_map(str(args.keys), "r") as source:
            if source.size() % 8:
                parser.error("Partial uint64 key")
            keys = pa.Array.from_buffers(pa.uint64(), source.size() // 8,
                                         [None, source.read_buffer()])
            publish(tool, keys, args.dictionary)
    else:
        subprocess.run([tool, "probe", resolve(args.dictionary), args.probes,
                        args.rows], check=True)


if __name__ == "__main__":
    main()

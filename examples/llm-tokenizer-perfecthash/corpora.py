# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Prepare external WikiText-2 raw parquet splits in a fresh directory."""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import tiktoken


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.out
    output.mkdir(parents=True)
    for name in ["train", "test"]:
        text = "".join(pq.read_table(getattr(args, name))["text"].to_pylist())
        (output / (name + ".txt")).write_bytes(text.encode())
    rows = [dict(i=i, raw=line) for i, line in enumerate(text.splitlines())]
    (output / "min.json").write_bytes(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode())
    paths = ["src/PerfectHash/PilotMphf.c", "src/PerfectHashCuda/PilotMphfCuda.cu",
             "examples/cpp-cuda-device-view-join-remap/src/main.cu",
             "examples/llm-tokenizer-perfecthash/verify.py"]
    (output / "code.txt").write_bytes(b"\n".join((root / p).read_bytes() for p in paths))
    for name in ["cl100k_base", "o200k_base"]:
        enc = tiktoken.get_encoding(name)
        ids = enc.encode_ordinary(text * 4)
        for k in range(20):
            prompt = enc.decode(ids[:1_000_000 - k]) + " !" * k
            if len(enc.encode_ordinary(prompt)) == 1_000_000:
                (output / (name + ".txt")).write_bytes(prompt.encode())
                break
        else:
            raise RuntimeError("could not construct a million-token prompt")


if __name__ == "__main__":
    main()

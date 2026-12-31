# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Prepare external WikiText-2 raw parquet splits in a fresh directory."""
import argparse
import json
from pathlib import Path


def million_prompt(enc, text):
    ids = enc.encode_ordinary(text)
    if not ids:
        raise ValueError("no test tokens")
    copies = 1
    while len(ids) < 1_000_000:
        # Merges can cross a repetition boundary. Measure the actual
        # token count and adjust again if the estimate undershoots.
        copies = (copies * 1_000_000 + len(ids) - 1) // len(ids)
        ids = enc.encode_ordinary(text * copies)
    for k in range(20):
        prompt = enc.decode(ids[:1_000_000 - k]) + " !" * k
        if len(enc.encode_ordinary(prompt)) == 1_000_000:
            return prompt
    raise RuntimeError("could not construct a million-token prompt")


def main():
    import pyarrow.parquet as pq
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.out
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    files = {}
    for name in ["train", "test"]:
        text = "".join(pq.read_table(getattr(args, name))["text"].to_pylist())
        if not text:
            raise ValueError(f"empty {name} split")
        files[name + ".txt"] = text.encode()
    test = files["test.txt"].decode()
    rows = [{"i": i, "raw": line} for i, line in enumerate(test.splitlines())]
    files["min.json"] = json.dumps(
        rows, ensure_ascii=False, separators=(",", ":")).encode()
    paths = ["src/PerfectHash/PilotMphf.cpp", "src/PerfectHashCuda/PilotMphfCuda.cu",
             "examples/cpp-cuda-device-view-join-remap/src/main.cu",
             "examples/llm-tokenizer-perfecthash/verify.py"]
    files["code.txt"] = b"\n".join((root / p).read_bytes() for p in paths)
    for name in ["cl100k_base", "o200k_base"]:
        enc = tiktoken.get_encoding(name)
        files[name + ".txt"] = million_prompt(enc, test).encode()

    output.mkdir(parents=True)
    for filename, data in files.items():
        (output / filename).write_bytes(data)


if __name__ == "__main__":
    main()

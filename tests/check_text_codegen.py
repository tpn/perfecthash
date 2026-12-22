# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Check generated code against the original narrow and projected text keys."""

import re
import runpy
import subprocess
import sys
from pathlib import Path

source, directory, name, *options = sys.argv[1:]
table = Path(directory)
lines = Path(source).read_text().splitlines()
keys = sorted(int(line.partition("#")[0], 16) for line in lines)

python_file = table / f"{name}_Python.py"
module = runpy.run_path(str(python_file))
if module["KEYS"] != keys:
    raise AssertionError("Python KEYS differ from the sorted text input")
for rank, key in enumerate(keys):
    actual = module["index"](key)
    if actual != rank:
        raise AssertionError(
            f"Python index({key:#x}) returned {actual}, expected {rank}"
        )

# Check the embedded CUDA keys even on hosts without a CUDA device.
cuda_file = table / f"{name}.cu"
array = re.search(r"\bkeys\[number_of_keys\]\s*=\s*\{([^}]*)\}", cuda_file.read_text())
if not array:
    raise AssertionError(f"Missing CUDA keys in {cuda_file}")
values = [int(word, 0) for word in array[1].split(",") if word.strip()]
if values != keys:
    raise AssertionError("CUDA keys differ from the sorted text input")

# Supply the same expected keys to the C++ checker.
(table / "ExpectedKeys.inc").write_text("".join(f"{key:#x}ULL,\n" for key in keys))

if options and options[0]:
    tests = table / "tests"
    tests.mkdir(exist_ok=True)
    literals = ",\n        ".join(hex(key) for key in keys)
    (tests / "text_keys.rs").write_text(f"""use perfecthash_generated as ph;

#[test]
fn text_keys() {{
    let keys: &[ph::OriginalKeyType] = &[
        {literals},
    ];
    assert_eq!(&ph::KEYS_STORAGE[..], keys);
    for (rank, &key) in keys.iter().enumerate() {{
        assert_eq!(ph::index(key), rank as u32, "key {{key:#x}}");
    }}
}}
""")
    subprocess.run(
        [options[0], "test", "--quiet", "--offline", "--test", "text_keys"],
        cwd=table,
        check=True,
        timeout=120,
    )

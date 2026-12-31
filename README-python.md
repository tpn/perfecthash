# PerfectHash for Python

Map a fixed set of distinct integer keys to slots without collisions. Build
the table once, then use those slots to read a price, a row number or another
value from an array. If the key set changes, rebuild the table.

## Install

Use Python 3.12 or later. The platform wheels include the native runtime,
the offline code generators and the WebAssembly core. On Linux (`x86_64`
and `aarch64`) and Windows (`x86_64`), the wheels also bundle the
`PerfectHashCuda` plugin with a statically linked CUDA runtime: CPU paths
run on machines without an NVIDIA driver, while GPU `Chm02`
(`ph create --algorithm Chm02`) and GPU `CompactPilot`
(`PERFECT_HASH_PILOT_CUDA=1`) activate automatically when a compatible
NVIDIA GPU and driver are present.

```sh
pip install tpn-perfecthash
```

For a standalone CLI, install the tool with uv or run it directly with uvx.
The commands `ph`, `perfecthash` and `tpn-perfecthash` share one interface.

```sh
uv tool install tpn-perfecthash
ph --version
uvx tpn-perfecthash advise --preset sqlite-dimension-join
```

## Look up a row

```python
from perfecthash import build_table

item_ids = [9001, 17, 420, 77]
prices = [450, 125, 999, 300]  # cents

with build_table(item_ids, preserve_order=True) as table:
    assert prices[table.index(420)] == 999
    assert table.lookup_exact_many([17, 555, 9001]) == [1, 0xFFFFFFFF, 0]
```

Use `index`, `index_many` and `index_into` only for known members. An unknown
key can land on a valid slot. Use `lookup_exact_many` when a key might be absent.
It compares the full key and returns `0xFFFFFFFF` for a miss. Check for
that value before indexing an array.

## Choose an index

- **Chm01** is the `build_table()` default. It uses `XorShiftMultiplyRX`
  and FastRange, accepts zero and returns sorted ranks. Set
  `preserve_order=True` for input positions, as above. For nonzero keys,
  `fast_range=False` selects the classic power-of-two layout.
- **CompactPilot** (`algorithm="pilot_mphf"`) is a minimal perfect hash
  function (MPHF). It assigns its own permutation of `range(len(keys))`
  and uses about 2.65 bits per key for the index on large sets.

The default key width is 32 bits. Set `key_size_bytes=8` for 64-bit keys.
Chm01 needs a projection that distinguishes them in 32 bits. CompactPilot
handles the full 64 bits. For 128-bit keys such as `uuid.UUID.int`, pass
Python integers with `key_size_bytes=16`. Use `find128` for a single checked
probe.

`table.bits_per_key` measures the index alone. Exact lookup adds 8 bytes
per 32-bit key or 16 bytes per 64-bit key. Set `exact=False` to omit those
entries when every probe is a member. The native 128-bit table always
keeps the original keys.

## Query batches without copying

```python
from array import array
from perfecthash import build_table

keys = array("I", [0, 17, 77, 420, 9001])
probes = memoryview(array("I", [420, 555, 17]))
slots = array("I", [0]) * len(probes)

with build_table(keys) as table:
    table.lookup_exact_many(probes, out=slots)
    assert slots.tolist() == [3, 0xFFFFFFFF, 1]
```

Pass aligned, contiguous, one-dimensional buffers in native byte order.
Use unsigned 32- or 64-bit input matching the table and a separate writable
`uint32` output. Without `out=`, batch methods return a Python list.
NumPy arrays and raw PyArrow CPU buffers also support zero-copy batches.
Install both with `pip install 'tpn-perfecthash[buffers]'`. This replaces
the old `analysis` extra. Install Matplotlib or SciPy separately if you
use them.

```python
import numpy as np
import pyarrow as pa
from perfecthash import build_table

keys = np.array([0, 17, 77, 420, 9001], dtype=np.uint32)
probes = pa.py_buffer(np.array([420, 555, 17], dtype=np.uint32))
slots = np.empty(3, dtype=np.uint32)

with build_table(keys) as table:
    table.lookup_exact_many(probes, out=slots)
    assert slots.tolist() == [3, 0xFFFFFFFF, 1]
```

Threads can share a finished table for lock-free native lookups, including
on free-threaded CPython 3.14t (`python3.14t -X gil=0`). Keep inputs stable,
give each worker its own output and join all workers before closing the table.

## Generate code and WebAssembly bundles

```sh
printf '%s\n' 17 77 420 9001 > Items.txt
ph create "$PWD/Items.txt" "$PWD/tables" --key-size-bytes 4
ph wasm pack Items.txt -o Items.phwasm --emit-mjs
ph wasm inspect Items.phwasm
```

For 32-bit input, `ph create` and `ph bulk-create` use the same CHM defaults
as Python. For 64-bit input or text with automatic width detection, they
choose `MultiplyShiftRX` so the solver can keep all 64 bits if needed.
Pass `--no-fast-range` or `--disable-fast-range` to opt out. For
`ph wasm pack`, Node.js runs the bundled core. Without Node.js, the
Python solver can pack 32-bit Chm01 keys.

Use `ph advise` to choose a configuration, `ph scope` to record or replay
execution profiles and `ph bolt` to generate linker orders and LLVM BOLT
profiles.

[Python guide](https://perfecthash.trent.me/user-guide/python-guide/) ·
[API reference](https://perfecthash.trent.me/api/python/) ·
[CLI flags](https://perfecthash.trent.me/api/cli-flags/) ·
[Documentation](https://perfecthash.trent.me/) ·
[Source](https://github.com/tpn/perfecthash)

# PerfectHash Python

This is the supported Python package for PerfectHash.

The current goal is to build a modern, testable Python package and migrate
useful legacy functionality over in small, verifiable slices.

## Status

There are currently five Python-facing workflows:

1. Flag-driven Markdown / JSON configuration advisor via `ph advise` (`--preset`, `--workload-fit`, `--schema`, `--format json`, and `perfecthash.advise_configuration()`)
2. Offline CLI workflow via `ph create` (supports `--bipartite`, `--fast-range`, and `--disable-odd-seeds`)
3. Offline CLI workflow via `ph bulk-create` (supports `--bipartite`, `--fast-range`, and `--disable-odd-seeds`)
4. Online verification CLI workflow via `ph build-online` (`--algorithm chm01|pilot_mphf`, `--bipartite`, `--fast-range`, `--disable-odd-seeds`, `--prefetch`, `--key-size-bytes 4|8`)
5. In-process programmatic workflow via `build_table()` (`TableAlgorithm.Chm01` and compact ~2.6 bits/key `TableAlgorithm.PilotMphf`, 32-bit/64-bit keys, `preserve_order`, `bipartite`, `fast_range`, `disable_odd_seeds`, `prefetch`, `index_many()`, `lookup_exact_many()`, `index_into()`)

These are intentionally different:

- `ph create` maps to the existing offline C creation workflow and is meant
  to generate offline table artifacts.
- `ph bulk-create` maps to the existing offline C bulk-create workflow and is
  meant to generate offline tables for a directory of key files.
- `build_table()` is the in-process native runtime path for code that wants
  to create and use a table from within Python.

## CLI

Show the current CLI surface with:

```bash
env -u PYTHONPATH uv run python -m perfecthash --help
env -u PYTHONPATH uv run python -m perfecthash create --help
env -u PYTHONPATH uv run python -m perfecthash bulk-create --help
```

The current `ph create` command translates modern Python-style options into
the existing `PerfectHashCreate` contract, then shells out to the C create
binary.

Example dry run:

```bash
env -u PYTHONPATH uv run python -m perfecthash create \
  keys/example.keys \
  out \
  --hash-function MultiplyShiftR \
  --graph-impl 3 \
  --create-binary build/bin/PerfectHashCreate \
  --dry-run
```

Current output:

```text
<checkout>/build/bin/PerfectHashCreate keys/example.keys out Chm01 MultiplyShiftR And 0 --GraphImpl=3
```

Useful control flags:

- `--emit-c-argv` prints the abstract translated C argv.
- `--dry-run` prints the resolved executable command.
- `--create-binary` points explicitly at the offline create binary.
- `--binary-only` saves the `.pht1` table and its `:Info` metadata without
  generating source or build files. Keep the two files together on systems
  that store the metadata separately. Omit `--compile` in this mode.
  Use a fresh output directory. A successful rerun archives the entire
  existing table directory under `old`, including any unrelated files.
- `--skip-test-after-create` skips the separate post-create test. Graph
  verification still runs.

There is also an initial `ph bulk-create` command with the same execution
model for the offline bulk-create workflow.

Discovery now prefers installation-oriented locations first:

- package-bundled native dirs such as `perfecthash/_native/bin` and
  `perfecthash/_native/lib`
- explicit install-prefix env vars like `PERFECTHASH_PREFIX`
- the active Python / conda prefix (`sys.prefix`, `CONDA_PREFIX`)
- development-tree fallbacks last

For now, you may still need to pass `--create-binary` or set
`PERFECTHASH_CREATE_BINARY`, but the package no longer assumes a source-tree
build first.

## Packaging

The current packaging split is:

- standalone release wheels bundle native assets under `perfecthash/_native/`
- conda installs the Python package unbundled and relies on the matching native
  `perfecthash-full` package in the same prefix

Python package versions are resolved from the same release/tag inputs as the
native build so tagged releases ship matching native and Python versions.

## Programmatic API

The current in-process runtime entry point is `build_table()`:

```python
from perfecthash import build_table

with build_table([1, 3, 5, 7, 11, 13, 17, 19], hash_function="MultiplyShiftR") as table:
    print(table.backend)
    print(table.hash_function)
    print(table.key_count)
    print(table.index(13))
```

Current output from a local verification run:

```text
rawdog_jit
MultiplyShiftR
8
5
```

### Batch lookup

Use `index_many` for known members. A perfect hash can give a nonmember
the same slot as a member. Use `lookup_exact_many` when membership is
uncertain. It checks the full original key and returns `0xFFFFFFFF` on a miss.

```python
from array import array
from perfecthash import build_table

keys = array("I", [37, 13, 1, 53, 7, 19, 41, 3])
with build_table(keys, preserve_order=True) as table:
    assert table.index_many(keys) == list(range(len(keys)))
    probes = array("I", [7, 9, 37])
    out = array("I", [0]) * len(probes)
    table.lookup_exact_many(memoryview(probes), out=out)
    assert out.tolist() == [4, 0xFFFFFFFF, 0]
```

Both methods return a list by default. Pass a writable uint32 buffer
as `out=` to reuse storage and avoid creating Python integers. The method
returns that same buffer and writes one slot per key, leaving any extra
capacity untouched. For a raw PyArrow input, the key count is the buffer
size in bytes divided by `key_size_bytes`. `index_into(keys, out)` returns
the number written.

- Use aligned, one-dimensional, contiguous, native-endian unsigned buffers.
  Examples include `array("I")`, `memoryview` and NumPy `uint32` arrays.
  Set `key_size_bytes=8` and use `array("Q")` or `uint64` for wide keys.
  Raw PyArrow CPU buffers are interpreted at the table's key width, or
  as uint32 for output. Slice the buffer to the intended elements first.
- Read-only inputs work. Keep buffers separate and stable during the call.
  Finish all queries before closing the table. Other integer iterables are
  validated and packed once. For compatibility, each element of a `bytes`,
  `bytearray`, byte-sized integer `array` or contiguous 1-D `memoryview`
  of signed or unsigned bytes is one key.
  NumPy and PyArrow are optional.
- Slots are table indexes. Chm01 with `preserve_order=True` returns input
  positions. CompactPilot assigns its own permutation. Chm01 requires
  64-bit keys to downsize to 32 bits. Use `algorithm="pilot_mphf"` for
  full-width keys.
- By default the table builds packed verification entries once. They cost
  8 bytes per 32-bit key or 16 bytes per 64-bit key in addition to the
  hash structure measured by `table_size_bytes` and `bits_per_key`.
  Set `exact=False` for an index-only table to omit that storage.
- Each nonempty buffer query uses one native batch call on current libraries.
  For CompactPilot at width 16 or automatic width, `deep_prefetch_batch=True`
  requests the RawDog D32 prefetch schedule. If unavailable the binding
  retries ordinary compilation. Use `deep_prefetch_batch=False` to disable
  the request. Older libraries without batch indexing use scalar indexing.
  Exact lookup requires the corresponding native exact lookup export.

### Batch throughput

These are medians of five runs after one warm-up on one pinned Linux
x86-64 core with AVX-512 and CPython 3.13.5. Each run queried one million
distinct members in an `array("I")`, generated as `i * 2654435761 & 0xffffffff`
for `i` from 1 to 1,000,000. Both tables used RawDog, MultiplyShiftR and
vector width 16 with deep prefetch requested for CompactPilot.

| Table | Query | ns/key | Mkeys/s | Speedup |
| --- | --- | ---: | ---: | ---: |
| CompactPilot | Python loop | 1257.89 | 0.79 | 1× |
| CompactPilot | `index_many` | 2.26 | 441.84 | 556× |
| CompactPilot | `lookup_exact_many` | 5.21 | 191.91 | 241× |
| Chm01 | Python loop | 1168.32 | 0.86 | 1× |
| Chm01 | `index_many` | 2.33 | 428.51 | 501× |
| Chm01 | `lookup_exact_many` | 7.57 | 132.09 | 154× |

All three paths wrote to a preallocated uint32 array and produced identical
slots. Speedups use the unchecked Python loop `out[i] = table.index(key)`
as the baseline. Exact lookup also verifies membership. Timings exclude
table construction, input generation and result checks. Query order rotated
between runs. Results depend on hardware, table layout and hit rate.

## Curated Hash Functions

The currently supported curated set is:

- `MultiplyShiftR`
- `MultiplyShiftRX`
- `Mulshrolate2RX`
- `Mulshrolate4RX`
- `XorShiftMultiplyRX`
- `MultiplyXorShiftMultiplyRX`

These names are preserved exactly as-is in the Python CLI and API.

## More Detail

See [docs/python-cli-and-api.md](docs/python-cli-and-api.md) for a fuller
overview of the current Python package direction.

## Development

Install the baseline developer environment with:

```bash
env -u PYTHONPATH uv sync
```

For editable installs with native artifacts from this checkout, use the
repo-local install prefix helper:

```bash
./scripts/install-python-native-prefix.sh
export PERFECTHASH_PREFIX="$PWD/.perfecthash-prefix"
env -u PYTHONPATH uv sync
```

This keeps Python editable while making binary/library discovery behave more
like a packaged install.

Run the baseline checks with:

```bash
env -u PYTHONPATH uv run pytest
env -u PYTHONPATH uv run ruff check python python/tests
env -u PYTHONPATH uv run black --check python python/tests
env -u PYTHONPATH uv run mypy
```

Install the git hook with:

```bash
env -u PYTHONPATH uv run pre-commit install
```

The explicit `env -u PYTHONPATH` is there to avoid inheriting any legacy
PerfectHash Python path overrides from an existing shell session.

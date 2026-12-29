# PerfectHash

[![macos](https://github.com/tpn/perfecthash/actions/workflows/macos.yml/badge.svg)](https://github.com/tpn/perfecthash/actions/workflows/macos.yml)
[![linux](https://github.com/tpn/perfecthash/actions/workflows/linux.yml/badge.svg)](https://github.com/tpn/perfecthash/actions/workflows/linux.yml)
[![windows](https://github.com/tpn/perfecthash/actions/workflows/windows.yml/badge.svg)](https://github.com/tpn/perfecthash/actions/workflows/windows.yml)
[![docs](https://github.com/tpn/perfecthash/actions/workflows/docs.yml/badge.svg)](https://perfecthash.trent.me/)

[**User Guide**](https://perfecthash.trent.me/) · [Quickstart](https://perfecthash.trent.me/quickstart/) · [Install](https://perfecthash.trent.me/install/) · [Live WASM Demo](https://perfecthash.trent.me/demo/) · [Interactive Advisor](https://perfecthash.trent.me/advisor/) · [Benchmarks](https://perfecthash.trent.me/benchmarks/) · [Research Hub](https://perfecthash.trent.me/research/) · [API Reference](https://perfecthash.trent.me/api/) · [Blog](https://perfecthash.trent.me/blog/)

**Turn a fixed set of keys into a collision-free array index.** Build the
table once, then go straight from an opcode to its handler, a product ID
to its row, or a byte string to its token. Rebuild when the key set changes.
Values can change in place.

PerfectHash handles 8-, 16-, 32-, 64- and 128-bit integers, byte strings
and prefixes. Build in memory, generate standalone lookup code, or
[try it in your browser](https://perfecthash.trent.me/demo/) with your own keys.

## Choose a table

| What you need | Where to start |
| --- | --- |
| A specific slot for each key | [Chm01 (CPU) and Chm02 (CUDA)](https://perfecthash.trent.me/user-guide/algorithms/) preserve key order. The 1.0 front ends default to `XorShiftMultiplyRX` + `FastRange` for general CHM builds. |
| A small index for millions of keys | [CompactPilot](https://perfecthash.trent.me/user-guide/algorithms/) builds a minimal perfect hash function (MPHF) in about **2.65 bits/key** at scale, excluding values and membership checks. It chooses the slot order. |
| Exact strings or shortest and longest prefixes | [PhString and PhPrefix](https://perfecthash.trent.me/user-guide/strings-and-prefixes/) match sequences of bytes, including embedded zeros. |
| An integer dictionary you can reopen | [PhDict](https://perfecthash.trent.me/api/c-dict-and-string/) supports memory-mapped lookups. |

See [when to use PerfectHash](https://perfecthash.trent.me/user-guide/when-to-use/)
and [which key widths each interface accepts](https://perfecthash.trent.me/user-guide/key-widths/).

## Install

These commands target PerfectHash 1.0. Check the
[release list](https://github.com/tpn/perfecthash/releases) for available
versions and platform builds. Unpinned installs can still select an older release.

| Interface | Command |
| --- | --- |
| `ph` command line | `uv tool install tpn-perfecthash` |
| Python 3.12+ and `ph` | `pip install tpn-perfecthash` |
| Conda (Linux x86-64) | `mamba install -c perfecthash -c conda-forge perfecthash` |
| WebAssembly SDK | `npm install perfecthash` |
| Rust bindings | `cargo add perfecthash` |
| Native tools and SDK on Linux or macOS | `curl -fsSL https://perfecthash.trent.me/install.sh \| bash` |
| Native tools and SDK on Windows | `irm https://perfecthash.trent.me/install.ps1 \| iex` |
| CMake with an installed SDK | `find_package(PerfectHash CONFIG REQUIRED)` |

The [Bash](docs/guide/install.sh) and [PowerShell](docs/guide/install.ps1)
installers verify the native archive's SHA-256 before extraction.
Install the Python package separately for `ph` and Scope Studio.
See [installation options](https://perfecthash.trent.me/install/)
for version pins, SDK paths and source builds.

## Look up a key in Python

Suppose five sensors already have rows in a readings array. Keep that
order, even though the sensor IDs are unsorted.

```python
from perfecthash import build_table

sensors = [30, 10, 50, 20, 40]
readings = [21.3, 23.1, 19.7, 22.4, 20.8]

with build_table(sensors, preserve_order=True) as table:
    assert readings[table.index(50)] == 19.7
    assert table.lookup_exact_many([30, 99]) == [0, 0xFFFFFFFF]
```

> **Unchecked `index()` assumes build-set membership**, so
> use `lookup_exact()` in Rust or `lookup_exact_many()` in Python to verify arbitrary queries.

See [checked lookups](https://perfecthash.trent.me/user-guide/checked-lookups/)
for the cost of rejecting misses and the
[Python guide](https://perfecthash.trent.me/user-guide/python-guide/) for batch buffers.

## Generate a lookup function

Start with one unsigned integer per line. Inspect a recommendation for
a compiler's keyword table, then generate code for the sensor IDs.

```sh
ph advise --preset compiler-keywords
printf '30\n10\n50\n20\n40\n' > Sensors.txt
mkdir -p out
ph create "$PWD/Sensors.txt" "$PWD/out" --hash-function XorShiftMultiplyRX --fast-range
```

The [offline generator](https://perfecthash.trent.me/user-guide/offline-codegen/)
can emit C, C++17, Rust, CUDA and SystemVerilog RTL. For a small C
integration, start with the generated `_Unity.c` file.

## Build at runtime

Point `CMAKE_PREFIX_PATH` at the installed SDK version directory.
Link the online core to build a table from keys your application discovers
at startup.

```cmake
find_package(PerfectHash CONFIG REQUIRED)
add_executable(sensor_lookup main.cpp)
target_link_libraries(sensor_lookup PRIVATE PerfectHash::PerfectHashOnlineCore)
```

- [RawDog JIT](https://perfecthash.trent.me/user-guide/online-jit/) generates SIMD lookup code on x64 and ARM64, including AVX-512 and NEON/SVE2 paths. Selected CPU hash kernels can use hardware AES or VAES.
- [NVIDIA CUDA](https://perfecthash.trent.me/user-guide/cuda-gpu/) supports GPU construction and device views for lookups inside your own kernels.
- [Scope and Bolt](https://perfecthash.trent.me/user-guide/scope-and-bolt/) apply perfect hashing to profiling. Follow live execution with `ph scope` and generate code layout inputs with `ph bolt`.

[What's new in PerfectHash 1.0](https://perfecthash.trent.me/blog/perfecthash-1-0/) · [Release notes](RELEASE-NOTES.md) · [Examples](examples/) · [Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [Third-party notices](THIRD-PARTY-NOTICES.md)

## Citing PerfectHash

If PerfectHash contributes to your research, please cite the version you
used. For 1.0.0, you can use this BibTeX entry.

```bibtex
@software{nelson2026perfecthash,
  author  = {Nelson, Trent},
  title   = {{PerfectHash}},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/tpn/perfecthash/releases/tag/v1.0.0}
}
```

[Machine-readable metadata](CITATION.cff) · [Archived releases and reproducible benchmarks](CITATION.md)

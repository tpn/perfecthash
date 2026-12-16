# Persistent dimension dictionaries

Build a CompactPilot index when writing a dimension. A reader maps a companion
file and returns the original zero-based row for each matching uint64 key.
The missing row is `UINT32_MAX`. Zero and `UINT64_MAX` are ordinary keys.
The reader never constructs a hash table or generates machine code.

## Standalone build

Use a little-endian 64-bit POSIX system with GCC or Clang, C++17 and an
installed PerfectHash online SDK (hash ABI 2). From the repository root:

```sh
cmake -S . -B build-sdk -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit \
  -DCMAKE_BUILD_TYPE=Release -DPERFECTHASH_ENABLE_INSTALL=ON \
  -DCMAKE_INSTALL_PREFIX="$PWD/sdk" -DBUILD_TESTING=OFF
cmake --build build-sdk --target install
cd examples/persistent-columnar-and-elf
cmake -S . -B build -DCMAKE_PREFIX_PATH="$PWD/../../sdk" \
  -DCMAKE_BUILD_TYPE=Release -DPH_TEST_COLUMNAR=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The columnar test and helper require Python 3.11+ and PyArrow. Omit
`-DPH_TEST_COLUMNAR=ON` for the C++ format test alone. The example has
its own CMake project and adds no dependencies to the SDK.

## Write once and probe from another process

```sh
python3 -c 'import struct; open("keys", "xb").write(struct.pack("<3Q", 9, 0, 2**63))'
python3 -c 'import struct; open("queries", "xb").write(struct.pack("<3Q", 0, 5, 9))'
python3 columnar.py build/dictionary build keys dim.parquet
python3 columnar.py build/dictionary probe dim.parquet queries rows
python3 -c 'import struct; print(struct.unpack("<3I", open("rows", "rb").read()))'
# (1, 4294967295, 0)
```

Use `dim.arrow` and a fresh output path for Arrow IPC. Input arrays are
nonempty, headerless little-endian uint64. Build keys must be unique.
The companion path is the dictionary path plus `.ph`. The writer records
its SHA-256 in the standard Parquet key-value metadata or Arrow schema
metadata, which also appears in the IPC footer. The helper checks the digest
before probing. This scan costs O(file size) and must be charged separately.
The Arrow file uses a single immutable dictionary. For Parquet, row IDs are
logical dimension ordinals across the file, independent of row groups or
a writer falling back to plain encoding. A lookup does not locate individual
compressed pages or enumerate repeated fact rows.

## Experimental v1 format

| Region | File offset | Bytes |
|---|---:|---:|
| Header | 0 | 64 |
| Packed SDK table | 64 | 4 × remaps + parts × buckets per part |
| Full keys in slot order | next 64-byte boundary | 8 × N |
| Original ordinals in slot order | next 64-byte boundary | 4 × N |
| Zero padding | end of ordinals | round file up to 4096 |

The header stores magic, version, endian marker, hash ABI, key count,
partition geometry, remap count, seed, total bytes and an FNV-1a checksum
of the preceding 56 bytes. The table holds little-endian remap words
followed by byte pilots. The reader derives all offsets from the counts.
It bounds the candidate slot before comparing the complete key, then
bounds the returned ordinal.

For previously verified, immutable inputs the native commands are
`build/dictionary build keys dim.ph` and
`build/dictionary probe dim.ph queries rows`. The native reader checks
structure and header damage only. Body corruption may change answers.
Use trusted file pairs, protect them from replacement and truncation
through the last probe, and regenerate both files after rewriting a
dimension. A digest does not authenticate a writer. Use new output names
and publish completed files together. Discard partial output on failure.

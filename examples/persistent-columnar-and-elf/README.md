# Persistent dimension dictionaries

Build a CompactPilot index when writing a dimension. A reader maps a companion
file and returns the original zero-based row for each matching uint64 key.
The missing row is `UINT32_MAX`. Zero and `UINT64_MAX` are ordinary keys.
The reader never constructs a hash table or generates machine code.

## Standalone build

Use a little-endian 64-bit system with C++17. Install the PerfectHash
online SDK from this checkout. It must provide hash ABI 2, CompactPilot
descriptor export and `PerfectHashCudaDeviceView.cuh`. The Linux commands
below start at the repository root. On Windows use x64 or ARM64, paths
representable in the system code page and a matching SDK. Put any optional
CUDA runtime DLLs on PATH.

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
nonempty, headerless little-endian uint64. Build keys must be unique. The native builder
accepts at most 4,294,967,295 keys.
The CLI copies the raw input in bounded chunks and hashes it as it goes.
The helper uses the staged builder input when writing the dimension to
keep both outputs consistent. It reads the staged keys into an 8 × N byte
buffer after the builder exits. A writer error can retain the table in
memory through its traceback. Release errors promptly in batch jobs.
The helper stages both files in the destination directory and uses hard
links to publish the dictionary last. Use one publisher per path.
The companion path is the dictionary path plus `.ph`. If a publisher dies
between links, first confirm that it
has stopped, the dictionary is absent and the companion belongs to that
failed attempt. Move the orphan aside before retrying, or use a new name.

The writer records SHA-256 digests of the sidecar and ordered keys in
standard Parquet key-value metadata or Arrow schema metadata, also present
in the IPC footer.

The helper scans both inputs before probing. Decoding the key column
catches rewrites that retain old metadata. The IPC verifier reads batches
from the checked stream. Budget memory for the dictionary and decoded
batch. Retaining a validation error will not pin a mapping of the input.
Charge this linear validation cost separately.

The Python probe command copies the sidecar to private temporary storage
while hashing it. The subprocess opens that verified copy. Budget one
extra sidecar in the system temporary directory on POSIX or beside the
output on Windows. Use trusted directories for all files, including
temporary files. Prevent replacement of directories and files until the
commands finish. To avoid copying, use the native fast path on a previously
verified pair that stays immutable.

The Arrow file uses one dictionary with at most 2,147,483,647 rows for
int32 indices. The example builds those codes from a Python range.
Include that conversion in Arrow writer timings. For Parquet, row IDs are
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
`build/dictionary probe dim.ph queries native-rows`. The native reader checks
structure and header damage only. Body corruption may change answers.
Use trusted file pairs, protect them from replacement and truncation
through the last probe, and regenerate both files after rewriting a
dimension. A digest does not authenticate a writer. Use new output names
and publish completed files together. Discard partial output on failure.

## Optional CUDA reader and comparisons

Configure the standalone project with `-DPH_WITH_CUDA=ON` and your
`CMAKE_CUDA_ARCHITECTURES`. With tests enabled, the CUDA tests require a
device and Python 3.8+. Add `-DPH_WITH_CUFILE=ON` with CUDA 12.2 or
newer, Linux cuFile (GDS 1.7 or newer) and a compatible filesystem.
By default CMake searches the selected toolkit for cuFile. If overriding
`CUFILE_LIBRARY`, supply a matching version. Use a fresh build directory
when switching toolkits. For a stale cuFile path within the same toolkit,
clear just that cached path with `-UCUFILE_LIBRARY`.
The reader opens files without `O_DIRECT`. The cuFile test creates its
fixture in the build directory by default. To change this, set
`-DPH_CUFILE_TEST_DIR=/path/to/scratch` to an existing directory on a
compatible filesystem. The reader borrows pointers derived from one device
allocation. No pointers are stored or patched in the file.

```sh
build/dictionary-gpu probe dim.parquet.ph queries gpu-rows
cmp rows gpu-rows
build/dictionary-gpu cufile dim.parquet.ph queries storage-rows
cmp rows storage-rows
```

Both commands assume a verified, immutable companion file. The first submits
a single `cudaMemcpyAsync` for the entire mapped image. Pageable input can
require blocking host staging. The second uses `cuFileRead` on the same open
file descriptor as the mapping. Success alone cannot establish a direct
storage path because the driver can select compatibility mode.

To compare with runtime-built maps, add `-DPH_WITH_ABSL=ON` with an
installed Abseil CMake package or set `-DCUCO_ROOT=/path/to/cuCollections`
with CUDA enabled. Set `CCCL_ROOT` if cuCollections needs a separate CCCL
checkout. The cuco comparator was tested on Linux. With MSVC 19.44 and
nvcc 13.5, the tested cuCollections headers failed to compile. Leave
`CUCO_ROOT` unset to build the Windows CUDA reader independently.

Benchmark tests require Python 3.8+, including the CPU-only
Abseil test. Set `-DBUILD_TESTING=OFF` to omit tests and their dependencies.
Build all selected targets. Use the same distinct build column,
probe column and independent expected row file for every comparison.
Keep these files immutable across input checks, warmup and measurement.

```sh
python3 -c 'import struct; open("oracle", "xb").write(struct.pack("<3I", 1, 2**32-1, 0))'
build/bench mmap dim.parquet.ph queries oracle
build/bench absl keys queries oracle
build/bench-gpu dma dim.parquet.ph queries oracle
build/bench-gpu cuco5 keys queries oracle
```

The cuco suffix selects a load factor from 0.4 through 0.9. This reference
reserves the maximum key, so exclude that value from both input columns
when comparing with cuco. Every measured pass must match the oracle.

Each process runs one untimed setup and probe to warm libraries, the file
cache and the CUDA context. The timed run starts with a fresh mapping.
Setup includes mapping and header checks or runtime map construction.
On the GPU it includes allocation, transfer of the index or raw keys, and
stream synchronization. Probes and output space are already resident.
The first pass includes any remaining faults. Eleven subsequent passes
measure reuse. Every GPU pass includes a stream wait. Output downloads and
oracle checks occur outside the timers between passes. The CSV reports
nanoseconds and resident data bytes, including the complete padded sidecar,
the Abseil object and allocation, or cuco capacity times pair size. The
cuco example also holds 8 × N bytes of input keys during the trial. Account
for these separately when comparing peak device allocation.

For K passes, compare setup + first + (K − 1) × median resident time.
The reader does no construction, but the writer, integrity scan and file
cache state still matter. Measure the writer and digest policy separately.
These warm trials exclude SQL planning, decoding and cold storage I/O.

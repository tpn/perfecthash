# Persistent dimension dictionaries

Build a CompactPilot index when writing a dimension. A reader maps a companion
file and returns the original zero-based row for each matching uint64 key.
The missing row is `UINT32_MAX`. Zero and `UINT64_MAX` are ordinary keys.
The mapped reader needs neither construction nor generated machine code.
The separate `sdk-d32` benchmark starts from raw keys and charges for both.

## Standalone build

Use a little-endian 64-bit system with C++17. Install the PerfectHash
online SDK from this checkout. It must provide hash ABI 4, CompactPilot
descriptor export and `PerfectHashCudaDeviceView.cuh`. The Linux commands
below start at the repository root. On Windows use x64 or ARM64, paths
representable in the system code page and a matching SDK. Native tools
use wide file opens and extend long drive and UNC paths. Python must
also support long paths for deeply nested staging directories. Put optional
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
Python-driven tests require a native configuration. The build checks
that it can run a small C++ executable directly, including when a macOS
build selects another architecture. Multi-configuration generators get
a separate launch check per configuration. Python-driven GPU tests also
require a successful launch of a CUDA host executable linked to the selected
shared CUDA runtime. These small probes check compiler output. Running
the actual tests still requires a working GPU for CUDA and all enabled
dependencies such as the SDK and cuFile. The standalone probes omit
RPATH entries that reference project targets. Keep each expression
within one list element. If the tools use executable-relative paths
or target expressions, pass `-DPH_PROBE_RPATH=/path/to/lib` to use a
literal search path in the temporary probe directories. This explicitly
enables a build RPATH for the probes even if the tools suppress it or
use an install RPATH. Global `CMAKE_SKIP_RPATH` still applies. The actual
tools retain their original settings.
When CMake reports cross-compilation
or the direct launch fails, CTest can still run the C++ format test if
`CMAKE_CROSSCOMPILING_EMULATOR` or, on CMake 3.29+, `CMAKE_TEST_LAUNCHER`
supplies a runner. For native builds, leave the emulator unset or select
CMake policy CMP0158 `NEW` to bypass emulation. The project's 3.20 policy
baseline honors a configured emulator by default. A configured launcher
must be able to run the target with the selected emulator settings.

The columnar and benchmark tests use system temporary storage on POSIX
and the build directory on Windows. Set `-DPH_TEST_SCRATCH=/path/to/dir`
to use another existing writable directory. Relative paths start at the
example source directory. The columnar fixtures need hard links and, on
POSIX, FIFOs.

On Linux with a dynamically linked GNU or Clang toolchain, CMake 3.29+,
Ninja and Python 3.11+, run the optional registration check from a writable,
executable build directory. Pass the SDK prefix as the argument. For the
paths above, use `cd build` and then
`python3 ../test_runners.py ../../../sdk`. It inspects CTest metadata
for both Ninja generators, including an unavailable ELF interpreter and
a runner selected only in Release. For a compiler that defaults to at
least C++17 and accepts `-std=c++20`, append `--cxx20` to check that
the probe preserves the caller's newer language mode.
With the CUDA and cuFile dependencies
below, append `--cufile` to check relative and empty fixture paths.
With `nvcc` and a compatible `c++` on PATH, append `--nvcc` to verify
that the CUDA host probe honors a custom Debug library path and that
a CUDA-only loader failure in Release preserves all CPU tests. This
fixture selects the compilers on PATH regardless of `CUDACXX` and
`CUDAHOSTCXX`.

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

The helper requires a nonempty uint64 key column and scans both
inputs before probing. Decoding the key column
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

The file keeps hash ID 2 for the packed CompactPilot mapping. The SDK
calling convention changed in ABI 4 and the stored bytes remain compatible.
The header stores magic, version, endian marker, hash ID, key count,
partition geometry, remap count, seed, total bytes and an FNV-1a checksum
of the preceding 56 bytes. The table holds little-endian remap words
followed by byte pilots. The reader derives all offsets from the counts.
The CPU `probe` command keeps the scalar loop for at most 16,384 keys or
fewer than 32 probes. Otherwise it streams blocks of 32 queries through
three stages.
It locates and prefetches pilots, resolves the previous block and prefetches
both slot arrays, then checks the oldest block against the full keys.
Remapped slots are bounds-checked before forming either address. Rows outside
the dictionary are misses. The scalar and batch paths share the hash and
verification code and accept unaligned v1 images. The layout and the CUDA
reader are unchanged.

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
compatible filesystem. Relative paths start at the example source directory.
An empty setting uses the build directory. The reader borrows pointers
derived from one device allocation. No pointers are stored or patched in
the file.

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
build/bench mmap-batch dim.parquet.ph queries oracle
build/bench sdk-d32 keys queries oracle
build/bench absl keys queries oracle
build/bench absl-prefetch keys queries oracle
build/bench-gpu dma dim.parquet.ph queries oracle
build/bench-gpu cuco5 keys queries oracle
```

The SDK exports the pilot bytes but has no public API to borrow a mapped v1
image as a `PH_ONLINE_JIT_TABLE`. `mmap` keeps its scalar semantics.
`mmap-batch` runs the three-stage reader directly on that image.
`absl` uses scalar `find`. `absl-prefetch` also calls the map's `prefetch`
32 probes ahead where possible. This pays for a second hash and depends
on prefetch support in the Abseil build. To compare with a
live table, `sdk-d32` requests `PH_ONLINE_JIT_COMPILE_FLAGS.DeepPrefetchBatch`
and checks for RawDog at width 16 with 32-key lookahead. It scatters
16-byte `PH_ONLINE_JIT_ENTRY64` records in slot order and probes them with
`PhOnlineJitLookupExact64`. It rejects GPU construction
(`PERFECT_HASH_PILOT_CUDA=1`) and fails if D32 is unavailable. Use a
compatible CPU and SDK and enable `PH_TEST_D32` with `PH_WITH_ABSL`
to test this path.
The SDK setup includes loading the keys, construction, compilation and
scatter. Its reported bytes count table data and packed entries, excluding
code, handles and temporary arrays.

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

### CPU results for one pass

**The mapped reader beat a fresh Abseil map on 4 of 10 streams both
before and after batching.** The batch path improved on the old executable
on seven streams and on today's scalar path on five. It lost ground
against both on Q21 incoming, Q21 March and Q8. The original #178
1M-key all-hit result (9.99 vs 40.15 ms) was one case in an earlier run.

These are paired reruns on one pinned Threadripper PRO 7975WX logical CPU
using GCC 13.3 Release and Abseil 20260107.1. The first six streams are
SF10 TPC-H-derived columns. The last four use sparse 64-bit integers.
Each method ran in 11 fresh processes per stream, rotating the order
and using identical probes and expected ordinals. An exclusive Linux
`flock` on a shared file serialized cooperating benchmarks. Other host
load can vary.

The table gives median **setup + first probe pass** in ms with a warm
filesystem cache. Old is the original scalar executable. Scalar (`mmap`)
and batch (`mmap-batch`) share a precomputed 256-entry pilot coefficient
table. All three use the same v1 files. Abseil PF adds 32-ahead hints
to Abseil. Plain Abseil had the lower one-pass median on every stream.

| Stream | Keys | Probes | Old | Scalar | Batch | Abseil | Abseil PF | SDK D32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q21 incoming | 4,010 | 990,572 | 6.432 | 5.732 | 7.008 | 3.517 | 4.688 | 3.531 |
| Q21 March prefilter | 4,010 | 2,862,110 | 18.701 | 16.984 | 20.603 | 10.093 | 13.677 | 9.181 |
| Q21 postfilter | 4,010 | 39,448 | 0.286 | 0.239 | 0.271 | 0.174 | 0.249 | 0.786 |
| Q3 customers | 300,276 | 7,289,442 | 94.873 | 81.906 | 65.293 | 63.210 | 70.778 | 85.070 |
| Q5 suppliers | 20,037 | 1,825,856 | 17.425 | 16.442 | 15.456 | 10.769 | 13.722 | 8.548 |
| Q8 parts | 13,452 | 3,638,929 | 22.367 | 20.013 | 24.729 | 32.765 | 38.159 | 12.827 |
| Sparse 100K, ~5% hits | 100,000 | 1,000,000 | 8.422 | 7.423 | 7.641 | 8.932 | 9.994 | 21.531 |
| Sparse 100K, hits | 100,000 | 1,000,000 | 9.194 | 8.257 | 7.468 | 5.266 | 7.113 | 21.767 |
| Sparse 1M, ~5% hits | 1,000,000 | 1,000,000 | 12.568 | 11.782 | 7.517 | 46.443 | 47.007 | 203.184 |
| Sparse 1M, hits | 1,000,000 | 1,000,000 | 11.909 | 10.601 | 7.273 | 51.799 | 52.527 | 198.240 |

The table measures the two strategies separately. The CLI cutoff is a
heuristic based on these data. The 4,010- and 13,452-key dimensions favor
scalar lookup, and batch wins on the 20,037-key dimension. The 100K
sparse mix shows that key count alone cannot predict the faster path.

For the 1M all-hit stream, batch mapping and header checks took 0.020 ms
and the first probe pass took 7.254 ms (separate medians). The one-pass
times ranged from 6.70 to 15.82 ms for batch versus 10.46 to 18.13 ms for
old. Across trials, the median of each trial's 11 resident samples was
7.146 ms for batch mmap and 5.827 ms for SDK D32. The latter paid
193.150 ms median setup.

The one-pass results include the cost to rebuild each live map but
assume an existing verified sidecar. The 12,333,056-byte image exceeds
the 8,000,000 bytes of raw keys. Cold storage reads, column decoding,
`columnar.py` SHA-256 verification and its private copy are all outside
these timings. Charge those costs before using the results to estimate
an end-to-end query.

## Linux ELF symbol comparison

Enable `PH_WITH_ELF` on Linux to build `elf-index`. It links the
`PerfectHash::PhString` target from the online SDK installed above.
Staging ELF64 libraries requires Python 3.8+ and objcopy (or
`--objcopy llvm-objcopy`).
The native tests also need a linker supporting GNU hash and version
scripts, and a runtime with `dlvsym`. Tests default to on. To build just
the index tool without test dependencies, configure with `-DBUILD_TESTING=OFF`
and build the `elf-index` target.
Run these commands in `examples/persistent-columnar-and-elf` after installing
the SDK as above. The last commands compare the versioned test objects.
Replace them with paths to your own trusted shared libraries for a larger run.

```sh
cmake -S . -B build-elf -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/../../sdk" -DPH_WITH_ELF=ON
cmake --build build-elf -j
ctest --test-dir build-elf --output-on-failure
python3 elf/stage.py build-elf/elf-index copies \
  build-elf/libelf-owner.so build-elf/libelf-peer.so > writers.csv
build-elf/elf-index bench 172 copies/*.so > lookups.csv
build-elf/elf-index bench-reverse 172 copies/*.so > reversed.csv
```

The destination directory must be new. Allow room for a full copy of
each library plus the indexes. The writer scans eligible definitions in
`.dynsym` and validates their names against the existing GNU table. It
constructs PhString on sorted, distinct names, checks every returned ID
and exports its per-length byte selections. Up to eight selected bytes
form a 64-bit projection mixed with the name length. Distinct projections
feed one CompactPilot table. Names sharing a projection occupy a range
in its slot order. A binary search resolves names within each range.
The temporary PhString owner dies in the writer.

`elf-index build input.so output.ph.hash` emits a position-independent
section payload. The staging script calls objcopy on a copy to add this
read-only, non-allocated section, then removes the separate payload.
Existing loader behavior is unchanged.
Only use ordinary uncompressed, immutable little-endian ELF64 shared
objects with section headers, a dynamic string table and GNU hash.
The reader maps each copy once for both methods. It checks section bounds,
layout and every exported ID before the timed search. It assumes trusted
input and stable mappings throughout. Leave the copies out of loader paths.

| Component in file order | Bytes |
|---|---:|
| PHSYM64 header, version 1 | 32 |
| Two-bit test within a sampled Bloom word | 8 × ceil(names / 4) |
| PhString length, count, end-relative offsets and reserved bytes | 16 × distinct lengths |
| Group boundaries in pilot slot order | 4 × (distinct projections + 1) |
| Dynamic symbol indexes | 4 × names |
| Padding relative to the section start | 0 to 63 |
| PHSLOT64 header, remaps and pilots for a nonempty index | 64 + packed bytes |

PHSLOT64 uses the dictionary header geometry and checksum with a distinct
magic and size. Only the packed candidate data follows it. Both methods
borrow the same ELF symbol, string and version tables. The section byte
counts include each complete index and exclude those shared tables.
Every candidate must pass an exact name comparison. This simulation returns
the first eligible unversioned definition, including default versions.
It omits hidden versions, relocation processing, namespace rules, IFUNC
execution and other loader work. It does not measure application startup.

### Where repeated searches pay off

These original #178 timings predate the 256-entry coefficient table
now shared by the mapped and ELF readers. The ELF measurements have
not been repeated with that change. In the experiment with 150 shared
objects and successful mangled-name searches, owner position mattered. For a last
owner, resident `.ph.hash` won all eight seed/order pairs (four seeds, both
orders). Across the 40 resident batches the medians were 433 ns/name for
`.ph.hash` and 591 for `.gnu.hash`. With the owner first, GNU won all eight
pairs (103 vs 105 ns/name). The comparison includes `strlen` and a sample of
up to 24 bytes on the stored path versus a full GNU hash. The stored index
also spends about 16 Bloom bits per name and uses 4,331,403 bytes across
the scope versus 3,140,600 for GNU, a 38% premium. The timing cannot
isolate the effect of perfect hashing from those differences.

Repeated late-scope lookups in a plugin registry, JIT or `dlsym`-like
resolver are the intended use. Even with the owner last, GNU edged the
stored index on pass zero (838 vs 851 ns/name). Those private page faults
occurred with a warm filesystem cache. One-shot cold `ld.so` startup
requires a separate end-to-end measurement.

### Reading the ELF CSV

Put the owner first in the input list, followed by up to 149 peers.
The owner needs unique Itanium-mangled exports in each tested scope.
The late search places it last. Early moves it first with identical names.
Mixed draws from distinct mangled exports across the scope. Shared draws
from names defined by multiple objects. Empty pools are skipped. Every
lookup checks both the expected object position and dynamic symbol index
against a separate scan. Each batch samples 10,000 queries with replacement.
At 0%, 50% or 100% query misses, negatives change a single byte and
retain the length and `_Z` prefix. Edits alternate between the tail and
positions across the name. All negatives are checked absent. The fraction
`rejections / probes` counts unsuccessful object visits, including those
in successful searches.

At each scope the GNU path computes one hash and walks the mapped Bloom,
bucket and chain arrays. The persistent path pays for one length scan and
one shared sample of the beginning, middle and end. Each object tests its
own mapped Bloom filter before looking up that length and its selected
positions. Only null-terminated query pointers enter either search.

Run each seed in both orders. `bench` runs GNU first and `bench-reverse`
runs the stored index first with the same queries. Compare
identical seed, scope, placement, miss percentage, signature, kind and pass.
`ns` is elapsed nanoseconds for the entire record. Divide by `queries`
for time per name. Each single hit or miss and each batch at pass zero
follows `MADV_DONTNEED` on all private object mappings. This leaves parsed
headers and the filesystem cache available. The five following batches use
resident pages. Single samples include timer overhead. The CSV includes
minor and major page fault deltas. Report writer and objcopy process times
separately from reader probes.

# Sparse assembly and fixed-width indexing

Standalone C++17 consumer of the installed PerfectHash online SDK. Use a
64-bit build with OpenMP and RawDog enabled. Run these commands from the repository root.

```sh
cmake -S examples/hpc-sparse-and-kmer -B build/sparse \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build/sparse
ctest --test-dir build/sparse --output-on-failure
export OMP_NUM_THREADS=8 OMP_PROC_BIND=false PERFECT_HASH_PILOT_CUDA=0
build/sparse/sparse-bench hex 34
build/sparse/sparse-bench tet 42
build/sparse/sparse-bench matrix examples/hpc-sparse-and-kmer/tests/general.mtx
build/sparse/sparse-bench keys 10000000 10000000 50
```

When CTest finds Python 3.7 or newer, it checks the CSV output, exit codes
and error messages. Otherwise it runs smoke tests that rely on the
benchmarks' own result checks. Use CMake 3.31 or newer for test launchers
that require empty arguments.

The mesh side is in cells. Each hex or tet emits all ordered node pairs.
Each pass zeros the CSR values and atomically adds one per pair. The
Matrix Market reader uses one-based square coordinate patterns, expands
symmetric off-diagonals, ignores numerical values and includes explicit
zeros. This is a replay of stored coordinates, without element connectivity.
The independent reference sorts and deduplicates pairs and counts updates.

The last command generates distinct 62-bit integers, samples hits with
replacement and requests 50% distinct misses. The two input ranges of a bijective
mixer are disjoint. Checked lookups compare full keys and return the sorted
input position or UINT32_MAX. Set the last argument to zero for an additional
known-member test that returns a bare slot and verifies the permutation.

The final CSV field fingerprints both ordered input streams and, for CSR
workloads, the row count including trailing empty rows.
CSV times are wall-clock nanoseconds. All workloads start with resident
input keys. For assembly, graph and tensor runs, the corresponding CSR
row offsets and columns are also resident. CSR search therefore has zero
setup. Building or uploading CSR first would favor methods that avoid
this cost. Costs shared by two methods cancel. Setup charges each index for
construction, compilation and slot layout. The build column isolates
construction. Pass time is the median of seven runs after one warmup.
Index, verification and payload columns count logical bytes used by the
lookup plus the CSR value array for assembly. They exclude input streams,
query output, code, allocator overhead, validation and temporary build
storage. Cached scatter requires a fixed contribution order.
RawDog requests an AVX-512 or SVE2 cap. The SDK chooses
the actual instruction path, which can include portable batch prefetch.

## GPU and external controls

Use a matching CUDA SDK and toolkit on a GPU with stream-ordered memory
pools. cuCollections and PTHash are optional and use existing source trees.
These commands show the Linux builds from the root of this repository.

```sh
git clone https://github.com/NVIDIA/cuCollections.git build/cuco
git -C build/cuco switch --detach e7283ed941badd33cbffcf820bcc47a65545f07d
git clone https://github.com/jermp/pthash.git build/pt
git -C build/pt switch --detach aea56137938e03b0b35ebd046f917b0d73169ce1
git -C build/pt submodule update --init --recursive
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PWD/install" -DPERFECTHASH_ENABLE_INSTALL=ON \
    -DPERFECTHASH_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/sdk --target install --parallel 4
cmake -S examples/hpc-sparse-and-kmer -B build/sparse \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/install" \
    -DSPARSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCUCO_ROOT="$PWD/build/cuco" -DPTHASH_ROOT="$PWD/build/pt"
cmake --build build/sparse --parallel 4
ctest --test-dir build/sparse --output-on-failure
build/sparse/sparse-gpu hex 34 > hex.csv &&
    python3 examples/hpc-sparse-and-kmer/compare.py csr-gpu assembly < hex.csv
build/sparse/sparse-gpu graph 131072 10000000 50
build/sparse/sparse-gpu tensor 262144 10000000 50
compute-sanitizer --tool memcheck --leak-check full build/sparse/sparse-gpu tet 6
```

Use CMake 3.24 or later for `native` or set the GPU architecture explicitly.
When moving binaries between CPUs, build the SDK with
`-DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF`. Build upstream PTHash and PtrHash
on the host that will run them.

### What each pass measures

- CSR and ELL search sorted row columns. ELL includes the row starts and
  pads to the maximum width, skipping layouts above eight times the
  number of unique entries. GPU ELL setup includes host padding and
  uploading the padded columns. Cached scatter pays for a binary search per
  contribution at setup. The assembly payload is the dense 32-bit count
  array. CompactPilot needs a 32-bit slot-to-row permutation per key.
  Compare plain Pilot to the other methods for one atomic per update.
  The additional Pilot warp variant combines equal destinations among
  participating lanes on capable GPUs. Only Pilot has this variant here.
  Unit weights make the integer check order independent.
- Chm02 solves on the GPU for square patterns with at most 65,536 nodes
  and at least 1,024 entries. Sorted packed coordinates can be losslessly
  downsized to 32 bits in this range. Setup includes the host API solve,
  table export and upload. The kernel uses the SDK descriptor and the
  matching precompiled runtime helpers. Every build key must return its
  exact CSR offset without a permutation.
- Graph and tensor runs materialize matching row IDs. Both keep 2²² entries
  and 65,536 nonempty rows. Parameter H (64 through 262,144) adds
  floor(H / rank) entries to a uniform background adjusted to keep the
  total constant. Graph pairs are canonical undirected edges. This synthetic
  membership test samples stored edges with replacement. It does not use a
  wedge-derived probe distribution or count triangles. Tensors pack four
  16-bit coordinates. CSR indexes the upper pair and searches the lower
  pair. For both workloads a miss flips the low bit of a sampled even
  suffix, keeping the row present.
- Checked Pilot uses split 8-byte keys and 4-byte row IDs or packed
  16-byte entries. The packed variant charges padding to index bytes.
  cuco::static_map uses one lane per query and target load 0.75. Storage
  includes empty slots. Each slot holds a verification key and a row ID.
  Checked lookup returns that ID as payload. In assembly the ID is part
  of the index and only the CSR counters count as payload.
- Thread count zero denotes a CUDA run. GPU timing includes launch and
  completion, with input uploads and output validation outside the interval.

Each setup is one observation in a fixed order. With lazy CUDA module
loading, the first layout that launches a shared kernel may also pay its
loading cost. Split Pilot runs before packed Pilot. To isolate this effect,
repeat the whole command with `CUDA_MODULE_LOADING=EAGER`.

The reported array sizes describe the representation required for a pass.
They exclude retained reference arrays. Peak construction memory can be
much larger. At 500 million keys the split dictionary alone needs 6 GB
before the index, and the solver also allocates multiple full-size arrays.
Size scratch, inputs and validation buffers before choosing the device.

### Fixed 62-bit key comparison

Each C++ binary generates the same sorted keys and random probe stream
with a fixed seed in one standard library build. Use the exporter for
byte-identical input to upstream PtrHash with Rust 1.88 or newer.
Keep compiler and standard library versions fixed when repeating a
comparison. Pass a fresh prefix to the exporter because it replaces all
three files. The PTHash executable also supports this export command.
Its dense benchmark requires at least 65,536 keys.

```sh
set -e
export OMP_NUM_THREADS=32 OMP_PROC_BIND=false PERFECT_HASH_PILOT_CUDA=0
manifest=examples/hpc-sparse-and-kmer/ptrhash/Cargo.toml
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --manifest-path "$manifest"
prefix=$(mktemp -d)/input
build/sparse/sparse-bench export 10000000 10000000 0 "$prefix"
build/sparse/sparse-bench keys 10000000 10000000 0 > cpu.csv
build/sparse/sparse-pthash keys 10000000 10000000 0 > pt.csv
tail -n +2 pt.csv >> cpu.csv
examples/hpc-sparse-and-kmer/ptrhash/target/release/ptr-baseline "$prefix" 32 7 >> cpu.csv
python3 examples/hpc-sparse-and-kmer/compare.py ptrhash checked < cpu.csv
build/sparse/sparse-gpu keys 10000000 10000000 0
```

To add the cross-language CTest, reconfigure with
`-DPTRHASH_BINARY=/absolute/path/to/ptr-baseline` and Python 3.7 or newer installed.
The Rust consumer must run on the test host. When cross-compiling,
CMake passes its configured emulator to the C++ exporter.

Keep OpenMP binding disabled during construction. Binding the initial
thread to one CPU can also restrict the C++ workers launched by a builder.
Check the process CPU set as well as the requested thread count.

The exported little-endian arrays are 64-bit keys, 64-bit probes and
32-bit expected rows. PTHash uses its dense partitioned example with
XXHash128 and the R_int encoder. PtrHash 1.1.0 streams with lookahead 32.
The measured 10M, 100M and 500M cases use its default preset. Inputs below
one million keys use default_fast(), including the small CTest fixtures.
Minimal remapping is used only for known members. The checked build
turns off remapping and stores full keys and rows across the entire slot
range. Index bytes come from the SDK metrics, PTHash num_bits rounded up
to bytes or PtrHash pilot and remap sizes. These are logical structure
sizes, excluding process RSS and container headers.

Compare one workload, device, mode and concurrency at a time. The script
reports the positive integer interval satisfying
`A + K*p < A_base + K*p_base`. Ties are excluded. A lower setup cost and
slower pass can win for a finite prefix only. The build rate for scatter,
ELL and cuco represents complete setup normalized by the unique key count.

### CPU prefetch experiment

Use `sparse-bench pipeline N Q MISS_PERCENT` in place of the `keys` command
above to compare checked lookups on the same CompactPilot table. The
`pilot-cpu` control uses the existing SDK batch API. The example copies the
public CompactPilot snapshot to host memory and checks its inlined slot
calculation against every member's SDK slot before measuring queries.
Pipeline output goes to stdout. Check the exit status before consuming
a redirected CSV. Native CTest runs with Python validate the complete
CSV. Like the other examples, runs through launchers or emulators only
look for a result marker in potentially mixed output. The executable
checks every lookup in either case.

This path works with a CPU-only SDK. It depends on the pilot hash ABI and
little-endian remap layout. Keep it in sync with `PilotMphf.c`.

Each worker hashes a probe and prefetches its pilot, resolves the slot
(including any overflow remap) after D probes, then verifies the full key
after another D probes. Hits return the input ordinal and misses return
`UINT32_MAX`. Every configuration checks the full batch against the
reference. The method suffix gives D in probes per stage (8, 16, 32, 64).
The zero suffix is a direct inlined control without rings or prefetch
hints. Whether the processor honors a hint depends on the target.

- `pilot-prefetch-D` prefetches separate 8-byte key and 4-byte row arrays.
- `pilot-packed-prefetch-D` prefetches one aligned 16-byte entry. The
  4 bytes of padding per slot are charged to `index_bytes`.

Setup includes the shared build, compilation and slot mapping, the chosen
layout and, for the inlined variants, snapshot export and remap checks.
The byte columns count one resident dictionary. During the experiment
the SDK table coexists with the snapshot. The driver also keeps inputs,
reference outputs and temporary build and validation arrays. The two
rings use 20D bytes per worker on 64-bit targets. Repeat each comparison
with fresh processes and report each distance to expose tuning effects.

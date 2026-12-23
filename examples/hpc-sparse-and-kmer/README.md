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
that require empty arguments. The four pipeline tests run by default.
If D32 compilation returns `PH_E_NOT_IMPLEMENTED`, the command exits
with code 77 and CTest reports a skip. Configure with
`-DPH_REQUIRE_D32=ON` to make this a test failure. Other compilation
errors and unexpected backend or width results always fail.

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

The CPU benchmark requests an AVX-512 cap on x86-64 and an SVE2 cap on
ARM64. The SDK can select AVX2 or NEON respectively.

In the `keys` command, each worker calls `PhOnlineJitIndex64Batch` with
up to 4,096 keys at a time. The command sets no prefetch flag. The SDK
requests prefetch automatically when the pilot and remap arrays total
at least 256 KiB.

With ordinary SVE2 prefetch, the cutoff applies **per call**. Full calls
and any tail of 64 or more keys use the portable prefetch loop with a
32-key lead. Only a final call of 1–63 keys stays native. D32 and exact
lookup keep the compiled producer on both sides of this cutoff.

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
python3 examples/hpc-sparse-and-kmer/compare.py pilot-cpu checked < cpu.csv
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

### Comparing the same CPU lookup work

The [earlier 500M comparison](https://github.com/tpn/perfecthash/pull/190)
combined two changes. On a Threadripper PRO 7975WX with 64 threads and
10M hits per pass, CompactPilot reached 590.9 Mqueries/s with packed D16
and 498.0 with split D16. PtrHash reached 566.5 with split storage and
only a pilot hint. Packed CompactPilot used 130.66 bits/key against 99.26
for that PtrHash baseline. The padding alone cost 2 GB at 500M keys.
Those measurements cannot attribute the packed result to the hash function.

The `pipeline` command compares four verification strategies with the same
CompactPilot D32 producer. It requests
`PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH` at automatic width and
checks that RawDog returns width 16. D32 supports AVX2, AVX-512, NEON and
SVE2. On supported ARM64 systems the example's explicit SVE2 cap enables
gather prefetch. On ARM64, `PhOnlineJitMaxIsaAuto` selects NEON.

| Method suffix | Verification and payload | Prefetch targets |
| --- | --- | --- |
| `split-1` | separate 8-byte keys and 4-byte rows | pilot only |
| `split-2` | same two arrays | pilot, then key and row |
| `packed-1` | one 16-byte key and row entry | pilot only |
| `packed-2` | same entries | pilot, then entry |

CompactPilot D32 prefetches pilots 32 probes ahead. PtrHash uses the same
distance on x86-64 and in the Arm PRFM control below. The second stage
prefetches verification data 32 probes ahead. Each method checks all
outputs against the reference. The packed layouts charge four bytes of
padding per slot to `index_bytes`. PtrHash also pays for its unused slots.
CompactPilot remaps overflow slots.
Neither method uses a probabilistic membership check.

- CompactPilot processes up to 512 probes per window. Only
  `pilot-packed-2` calls `PhOnlineJitLookupExact64` with untagged
  `PH_ONLINE_JIT_ENTRY64` entries. The SDK uses the same compiled slot
  producer for packed and split exact lookups. For both untagged layouts,
  it prefetches up to 32 records at the start of each window.
- The other three controls call `PhOnlineJitIndex64Batch` and verify slots
  in [`pipeline.hpp`](pipeline.hpp). In `pilot-split-2`, the first prefetch
  targets the key and row for probe 32 while the loop verifies probe 0.
  The first 32 probes in each window get no verification prefetch.
  Moving from `pilot-packed-1` to `pilot-packed-2` also replaces the
  example's bounds check and conditional row selection with the SDK's
  branchless verifier for in-range pilot slots. Neither that timing
  difference nor the split-to-packed comparison isolates a single effect.
- PtrHash uses upstream `index_stream` with a 32-slot ring added for
  stage two. Its Rayon chunks span at most 16,384 probes. The Rust
  verifier uses relaxed atomic loads and conditionally reads the row
  after comparing keys. The two implementations match layouts and hint
  tiers, while their instruction sequences, tails and scheduling differ.
  A hint does not guarantee a cache hit.

For a paired sweep, build the C++ consumer with `-DCMAKE_CXX_FLAGS=-march=native`
and the Rust binary as above. Use the same pinned CPU for both commands
and serialize runs with other benchmarks. For example, wrap the sweep
script with `flock "$shared_lock" bash sweep.sh` where all cooperating
processes use the same lock file. Here is a single-worker Linux sweep.

```sh
set -e
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false PERFECT_HASH_PILOT_CUDA=0
example=examples/hpc-sparse-and-kmer
ptr="$example/ptrhash/target/release/ptr-baseline"
producer=ptrhash
cpu=0
prefix=$(mktemp -d)/input
for size in 65536:8193 1000000:1000000 10000000:10000000 50000000:10000000
do
    n=${size%:*}
    q=${size#*:}
    for misses in 0 50
    do
        csv="pairs-$n-$misses.csv"
        taskset -c "$cpu" build/sparse/sparse-bench export "$n" "$q" "$misses" "$prefix"
        if [ "$misses" = 50 ]; then
            taskset -c "$cpu" "$ptr" "$prefix" 1 7 > "$prefix.ptr"
        fi
        taskset -c "$cpu" build/sparse/sparse-bench pipeline "$n" "$q" "$misses" > "$csv"
        if [ "$misses" = 0 ]; then
            taskset -c "$cpu" "$ptr" "$prefix" 1 7 > "$prefix.ptr"
        fi
        cat "$prefix.ptr" >> "$csv"
        python3 "$example/compare.py" "$producer" checked --matched < "$csv"
    done
done
rm "$prefix.keys" "$prefix.probes" "$prefix.expected" "$prefix.ptr"
```

`--matched` requires all four pairs, the same stream fingerprint and
worker count, and consistent storage and setup accounting. It compares
each CompactPilot configuration only with the corresponding PtrHash row.
Check exit status before consuming redirected output. If you include
additional methods, keep all rows on one workload and machine.
Without `--matched`, the old `ptrhash checked` command selects the
original split one-stage control. A bare `ptrhash` also accepts a single
Arm producer in checked or index mode. If both Arm builds are present,
name the baseline explicitly, for example `ptrhash-stock-split-1`.

#### Enabling the Arm pilot hint

PtrHash 1.1.0 disables its AArch64 pilot hint. On Arm the ordinary binary
labels rows `ptrhash-stock`, so even stage two only hints the verifier.
For a matched Arm comparison, run these commands before the sweep, using
the resulting `ptr` and `producer` variables instead of the two x86
assignments. The script stages the pinned dependency and adapter in a
new directory. The patch enables `PRFM PLDL1KEEP` at the crate's existing
pilot prefetch site and labels Arm output `ptrhash-prfm`. The registry
and the source tree stay unchanged.

```sh
python3 examples/hpc-sparse-and-kmer/ptrhash/stage_prfm.py build/ptr-prfm
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked \
    --manifest-path build/ptr-prfm/Cargo.toml --target-dir build/ptr-prfm/target
ptr=build/ptr-prfm/target/release/ptr-baseline
producer=ptrhash-prfm
```

To test the staging step on a native D32 host, run the optional
integration check from the repository root. It builds a fresh locked
copy, exports a mixed workload and verifies all four matched pairs.
Expect `ptrhash-prfm` on Arm and `ptrhash` on x86-64.

```sh
python3 examples/hpc-sparse-and-kmer/tests/ptrhash_prfm.py build/sparse/sparse-bench
```

#### Single-worker measurements

Each cell gives **CompactPilot / PtrHash** in millions of checked
queries per second on a Threadripper PRO 7975WX. Both processes ran on
the same pinned logical CPU with native release builds (GCC 13.3 and
Rust 1.99.1). Each row uses one pair of fresh processes. CompactPilot
ran first for hits and PtrHash first for half misses. Each process
measured split before packed and stage one before stage two, taking
the median of seven passes after a warmup. PtrHash uses `default_fast`
at 65,536 keys and `default` at 1M and above. The two layouts share one
checked index per producer. Setups count the chosen layout, including
the SDK slot mapping for CompactPilot and direct slot scatter for PtrHash.
The rates below exclude setup. The miss percentage rounds down to
a whole probe count.

| Keys | Probes | Misses | Split 1 | Split 2 | Packed 1 | Packed 2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 8,193 | 0% | 353.5 / 316.3 | 341.1 / 258.6 | 402.2 / 321.2 | 389.9 / 327.9 |
| 65,536 | 8,193 | 50% | 364.7 / 301.4 | 323.8 / 243.6 | 376.1 / 230.8 | 382.1 / 293.3 |
| 1,000,000 | 1,000,000 | 0% | 130.6 / 112.5 | 196.1 / 166.3 | 180.7 / 113.1 | 226.8 / 194.9 |
| 1,000,000 | 1,000,000 | 50% | 126.3 / 53.7 | 139.0 / 104.7 | 84.0 / 68.1 | 174.1 / 128.0 |
| 10,000,000 | 10,000,000 | 0% | 54.2 / 25.5 | 55.5 / 47.4 | 74.6 / 27.3 | 80.2 / 83.3 |
| 10,000,000 | 10,000,000 | 50% | 43.1 / 20.0 | 46.3 / 43.8 | 61.3 / 18.4 | 77.8 / 80.9 |
| 50,000,000 | 10,000,000 | 0% | 41.9 / 24.7 | 45.4 / 37.6 | 64.5 / 27.3 | 68.7 / 59.8 |
| 50,000,000 | 10,000,000 | 50% | 48.0 / 13.5 | 47.1 / 26.6 | 49.4 / 23.4 | 63.9 / 57.0 |

PtrHash led packed two-stage lookup at 10M keys for both mixes.
With 50M keys and all hits, packed PtrHash measured 27.3 Mqueries/s
with one stage and 59.8 with two. Packed CompactPilot measured 64.5
and 68.7, respectively. For the two-stage pair, CompactPilot used 130.66
bits/key versus 131.58 and took 9.58 s to prepare versus 6.88 s.
With the unrounded timings and 10M hits per batch, CompactPilot first
recovers that setup difference on batch 125.

**The 50M half-miss pair had unequal CPU availability.** The PtrHash
process received CPU time for 85.9% of elapsed time versus 99.3% for
CompactPilot, including setup and validation. The measured wall times
cannot establish a winner for that mix.

Repeating both 50M pairs with the **process order reversed** gave
67.1 / 48.9 Mqueries/s on hits for packed two-stage lookup. The
estimated crossover moved from batch 125 to batch 47. On half misses
the ordering flipped to 73.5 / 79.8 Mqueries/s, with both processes
receiving 99.98% CPU time.

We repeated the sweep in its original order after adding the D32
exit code. At 50M, packed two-stage rates were 62.9 / 41.0 on hits
and 44.7 / 90.2 on half misses. CPU time as a share of elapsed time
was 97.5% / 91.6% and 95.1% / 84.5% respectively. At 10M, PtrHash
again led both packed two-stage pairs. The lock serialized cooperating
benchmarks, but other work varied. These few single-worker trials with
fixed layout order cannot establish a winner at the older 64-thread,
500M scale.

### What transfers to other workloads

CompactPilot supports arbitrary static 64-bit integer dictionaries. The
synthetic 62-bit keys here fit the width of a 31-mer but have no genomic
sequence context. Exact keys and input rows bring the large checked
dictionaries to roughly 99–132 bits/key. Specialized structures can use
roughly [4–12 bits/k-mer](https://doi.org/10.1093/bioinformatics/btag264)
on genomic datasets. SSHash exploits shared sequence in a
spectrum-preserving string set, while SBWT indexes the de Bruijn graph.
[Fulgor](https://doi.org/10.1186/s13015-024-00251-9) adds color queries
to an SSHash dictionary. These space figures exclude a separate arbitrary
32-bit row payload and any additional color data.

GPU construction and resident queries are separate advantages. In the
[CUDA construction study](https://github.com/tpn/perfecthash/pull/149),
the fastest 50M-key `PilotMphfCuda` medians on RTX 5080 and B300 were
81.72 and 52.45 ms, respectively (roughly 610–950 Mkeys/s). These used
device-resident 32-bit keys and excluded dictionary layout. Each median
covered five builds after one warmup. In a separate
[500M-key run](https://github.com/tpn/perfecthash/pull/177) on RTX A6000,
packed Pilot served 10M checked hits in 3.03 ms (3.30 Gqueries/s) versus
2.41 Gqueries/s for cuco. This example uses the `static_mphf_ref` index
underlying the SDK `device_view` with its own packed verifier. The extra
setup took 1,718 such passes to recover on that GPU, and the H100 PCIe
run never recovered it. These are historical GPU results, separate from
the CPU sweep above.

# Game engine cook-time lookups

Build a table offline and pay for exact membership checks at runtime.
The clearest use here is a fixed dictionary of non-spatial keys. For
coherent ray walks the sparse Morton tree wins the camera comparison.
The large improvement within Chm02 comes from skipping empty cells.
See the [measurements](#measurements) for the paired controls.

Use matching headers and libraries from this checkout, including the
checked 128-bit API from #174. CMake links a probe against the selected
SDK to reject stale imports. To install the SDK and build the standalone
CPU example, run these commands from the
repository root. For GPU lookups also pass
`-DPERFECTHASH_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native` to the
SDK configuration command (CMake 3.24+).

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release \
    -DPERFECTHASH_ENABLE_INSTALL=ON -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build/sdk --target install --config Release
cmake -S examples/game-engine-lookups -B build/game \
    -DCMAKE_PREFIX_PATH="$PWD/install" -DCMAKE_BUILD_TYPE=Release
cmake --build build/game --config Release
ctest --test-dir build/game -C Release --output-on-failure
build/game/game-cpu 10000 100000 5 7 > cpu.csv &&
python3 examples/game-engine-lookups/crossover.py < cpu.csv
```

Use the Release subdirectory with multi-configuration generators.
For cross builds, set `CMAKE_CROSSCOMPILING_EMULATOR` to run the CPU
workload and command-line tests on the build host. Without an emulator
CTest keeps the host-side checks. The Python tests that launch benchmark
processes directly require a native build.

Windows builds check the machine type and exports of the selected
PerfectHashOnlineCore DLL, then copy it beside game-cpu so an older copy on PATH cannot take precedence. This also
supports the shared-only online-rawdog-jit SDK profile. For spatial
tests put the matching SDK and CUDA DLL directories on PATH.
The CUDA build checks the selected PerfectHashCuda DLL machine type,
exports and shared CUDA runtime dependencies for each configuration.
A plugin with a static runtime has no cudart import. Keep dumpbin,
llvm-objdump or objdump available for DLL inspection, including
for CPU-only builds. The build stages the DLL and the
toolkit's shared runtime beside both CUDA clients. The runtime search checks the PE machine
type and required client exports in the toolkit's architecture
subdirectory across toolchain roots before falling back to plain bin
directories. This includes the asynchronous allocator for SDKs built
with CUDA 11.2 or later and `cudaStreamGetDevice` for 12.8 or later.
For split installations, set `-DGAME_CUDART_OVERRIDE=...` to
the full path to the matching shared CUDA runtime DLL. Keep the same
version available on PATH for the standalone solver. Add
`-DGAME_ABSL=ON` with an installed Abseil package for
`absl::flat_hash_map`. Add `-DGAME_TEST_RAWDOG=ON` to test an SDK
with native RawDog code generation and append `--rawdog-jit` to the
command to measure its scalar probe. An unavailable explicit backend
fails the run. On Unix the CPU client checks the provider of every
SDK function it uses against the library selected at configure time.
This includes context and table lifetimes, because an older preloaded
library can shadow the release function while leaving wide lookups
untouched. The Linux CUDA shader client checks both SDK libraries.
Both clients check the context factory when the SDK exports it.
A hidden SDK factory binds internally. The Linux factory tests use
`nm` or `llvm-nm` to distinguish these builds.
These checks target incompatible runtime installations and do not
audit every internal symbol in the dynamic loader.
Keep that SDK in place and remove conflicting loader overrides. Use a
fresh install prefix. Reconfigure and rebuild after replacing the SDK.

## CPU workloads

Arguments are key count (10,000–250,000), queries per pass (1–10M),
miss probability in percent (0–100) and measured passes (1–101).

- A shader key selects one feature from each of six 10-bit groups.
  The payload is its pipeline state object (PSO) slot. `shader64` packs
  all six groups into the low 60 bits. `shader128` places three groups
  in the top 30 bits of each limb, including bit 127. Each limb also
  has three low flags, one per group, set for choices five to nine.
  This gives 66 varying bits for the 64-bit projection. Both widths
  use the same permutation IDs and queries. The wide dictionaries
  use `PhFoldKey128` for hashing and compare both limbs.
- A 64-bit asset ID maps to a page-aligned archive offset.
- An ECS key concatenates an archetype ID and a component ID. Toggling
  the corresponding bit adds or removes that component. Each source has
  up to 16 outgoing edges. The destination ID can name an archetype
  outside the sampled sources. The per-archetype baseline uses 32
  linearly probed slots per source. The ecs-rebuild case times one
  fresh build of the post-registration key set with one extra component
  per sampled source. It excludes insertion, teardown and handoff costs.
  Missing components always query the original sampled source.

All methods consume the same deterministic probe stream. CompactPilot
scatters full keys and payloads into candidate order and compares the
key before returning a value. Every build key and every result is
checked outside the pass timer. For 128-bit masks the SDK builds the
projection with `PhOnlineJitCreateTable128Ex` and keeps the full keys.
The timed probe calls `PhOnlineJitFind128` and reads the slot payload.
RawDog compiles the inner probe. Both scalar and batch checks must
reject two extra nonmembers whose projections match a build key.
The pass includes output writes.
The independent pass measures throughput. A separate `chain_ns` pass
decodes each query by XOR with the preceding result to measure serial
latency on the same inputs. Keep `PERFECT_HASH_PILOT_CUDA` unset for
CPU construction. The executable rejects a value of 1.

`setup_ns` measures one construction in a reusable context, including
placement and any native compilation (`compile_ns`). `pass_ns` is the
upper median after one warm-up. Divide it by `queries` for amortized
nanoseconds per lookup. `misses` counts actual misses. `bytes` counts
resident lookup data including verification and payloads. It uses
the SDK table image plus slots, live map allocation requests or the
per-source slot array. It excludes executable code, fixed host handles,
allocator overhead, scratch, inputs and outputs.

Feed one run to `crossover.py` to compare exact methods in both directions.
It reports the first positive integer K at which the candidate's
`setup_ns + K * pass_ns` is strictly smaller and stays smaller, or
`never`. This estimate uses the recorded samples. Repeat fresh builds
to study noise before interpreting a small difference. A short pass
can fit within a single clock tick. If the median is zero, the tool
rejects the run. Increase the query count per pass and try again.

## CUDA lookups

The full SDK source build was tested with CUDA 13.5. Its graph
kernels use `__grid_constant__`, which needs at least CUDA 11.7
and compute capability 7.0. For a prebuilt SDK, both the SDK and the
client CUDA toolkit must be at least CUDA 11.2 for the default
stream-ordered allocator. When the SDK links `PerfectHashCuda` against
`cudart_static` (`PERFECTHASH_STATIC_CUDART=ON`, the default), the
plugin carries its own CUDA runtime; when built with
`PERFECTHASH_STATIC_CUDART=OFF`, use a client toolkit of the same CUDA
major version at least as new as the SDK toolkit. The tests need
PerfectHashCreate, the device-key API,
`--BinaryOnly`, `--CuAttemptShard`, the endpoint objective from
[#192](https://github.com/tpn/perfecthash/pull/192) and Python 3.8+
with NumPy. Select that interpreter with `-DPython3_EXECUTABLE=/path/to/python`.
These commands assume a little-endian system and CMake 3.24+.
With an older CMake, specify your CUDA architecture number. The shell
commands below assume a single-configuration Linux build. On Windows
use the same `--cudart` argument with the path from the configuration
file. Pass `install/bin/PerfectHashCreate.exe` to the cooker and use
`build/rays/Release/game-spatial.exe` with a Release Visual Studio build.
Windows test builds put the shader in `build/rays/shader/Release`
by default to exercise DLL staging separately. To check a clean
shader-only build, build the `game-shader-cuda` target first and run
`ctest --test-dir build/rays -C Release -R game.staged`. The three
checks compare the DLLs beside the executable against their sources.

```sh
src=examples/game-engine-lookups
python_bin="$(command -v python3)"
cmake -S "$src" -DPython3_EXECUTABLE="$python_bin" -B build/rays -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$PWD/install" -DGAME_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/rays --config Release
ctest --test-dir build/rays -C Release --output-on-failure
build/rays/game-shader-cuda 10000 200000 5 7 > shaders.csv
"$python_bin" "$src/cook.py" install/bin/PerfectHashCreate build/scene 1024 \
    --cudart "$(cat build/rays/game-cudart-Release.txt)"
build/rays/game-spatial build/scene 65536 7 > rays.csv &&
"$python_bin" "$src/crossover.py" < rays.csv
```

For cuco add `-DCUCO_ROOT=/path/to/cucollections`. The example uses
the toolkit's CCCL. The CUDA build was tested with Toolkit 13.5 and
cuCollections `e7283ed941badd33cbffcf820bcc47a65545f07d`.
Use the same CUDA device for cooking and lookup. The Python CUDA tests
launch target binaries directly and run only in native builds. Keep each solver
`results.jsonl` file local. It includes machine information.

### Shader permutation lookup

`game-shader-cuda` accepts the four numeric CPU arguments. Use a
toolkit of the SDK's CUDA major version and at least its minor version.
On Linux the client checks the CPU downsizer and CUDA builder libraries
before reporting results. Both sets of masks are already available on
host and device. Setup includes `PhDownsizeKeys128` on the host for the
wide case, the device-key build, ordered keys, slot-to-row mapping and
view creation. Each CUDA thread looks up one mask with `find` or
`find128`, tests for a miss and writes a 32-bit PSO ID. The slot-to-row
array is the payload. Resident bytes include the index, the original
8- or 16-byte verification keys and the 4-byte IDs. CPU values use
8 bytes throughout. Both views must recover every build row and
match the CPU reference on all queries. The wide view must also
reject both projection aliases. Timing uses the same event method
as the ray marcher below.

### Cook a spatial scene

Unset `PH_DEBUG_CUDA_CHM02` and `PH_VERIFY_CUDA_BATCH` before cooking.
Logging and replaying candidates distort setup times. In the current
SDK a zero-prefixed verification setting also disables replay. Older
verifiers could enable replay on the variable's presence alone. The cooker also
checks for forced CUDA launch modes, blocking launches and loader
interposition as in `scripts/benchmark_chm02.py`.

Use a fresh, short local scene directory with room for the solver's
generated subdirectories. Native solver path limits apply. The cooker
keeps tables and diagnostics in place and reads metrics up to the
unquoted path field. On Linux it prepends the selected SDK library
directory to the solver's search path. Install one matching pair of
`libPerfectHash.so` and `libPerfectHashCuda.so` in `lib` or `lib64`
beside `bin`. Multi-config build trees use the same configuration
name below both directories. For a custom install path, append
`--library-dir /path/to/sdk/lib/x86_64-linux-gnu` to the Linux cooker
command. For matched setup and query measurements, pass the CUDA
runtime path recorded by CMake for the selected configuration as
shown above. Keep the toolkit’s normal versioned `libcudart.so` links
in place. The cooker creates a temporary directory containing only
links to the selected runtime. The solver searches it before the
SDK directory and inherited loader paths, including during the probe.
A fixed DT_RPATH can take precedence and must resolve to the same
file. When `libPerfectHashCuda.so` links `cudart_static` (default),
the cooker detects from its ELF dependencies that no shared
`libcudart.so` should be initialized during the solve (pass
`--static-cudart` or `--shared-cudart` to enforce one mode explicitly).
Without `--cudart` a standalone Linux cook checks the SDK pair
but leaves CUDA runtime selection to the loader. CTest supplies both
the SDK directory and the CUDA runtime.

On Windows `--cudart` stages a private copy of the solver next to the
selected DLL. Use an installed `PerfectHashCreate.exe` with matching
`PerfectHash.dll` and `PerfectHashCuda.dll` beside it. The cooker keeps
application-local DLLs except for older CUDA runtimes. Keep CMake
and a PE inspector available so it can check the plugin’s imported
runtime name. A plugin linked to the static runtime continues using
its built-in code regardless of the selected client DLL. The probe and
measured solves use this same private directory, so an old runtime
beside the installed solver cannot override the selected file.
Staging takes place before setup timing. Without `--cudart`, Windows
uses the installed solver and its normal DLL search.

Before creating the scene the cooker checks that a separate untimed
Chm02 solve on temporary keys can write a `--BinaryOnly` table with
the same first-winner and `--CuAttemptShard` options as the cook. On
Windows it uses the scene volume for this check because table metadata
uses a named stream. On Windows run CTest in a writable build
directory on a volume that supports named streams. On Linux the
cooker checks the files glibc initialized
during this probe. This covers both the host library
and the CUDA module loaded later with `dlopen`. An embedded RPATH may
override the chosen directory. A mismatch or missing trace stops the
cook. Only this probe enables `LD_DEBUG=libs`. The measured solves run
with tracing off. The probe can warm the driver and filesystem caches.

Unset `CUDA_LAUNCH_BLOCKING` when measuring an existing scene too.
Blocking the host between event submissions can inflate pass times.
At startup on Linux, `game-spatial` checks the loaded device-key entry
points against the CUDA library selected by CMake. Both GPU clients
also verify the provider of the CUDA runtime version, the asynchronous
allocator and, for SDKs built with CUDA 12.8 or newer,
`cudaStreamGetDevice`. A conflicting `LD_LIBRARY_PATH` can override
RUNPATH even when both PerfectHash libraries match. Remove the conflicting path or
reconfigure against the intended SDK if the client rejects it.

The grid dimensions 256, 1024 and 4096
produce 100,352, 1,002,528 and 9,999,392 bricks respectively. The fixture
samples two curved surfaces of a thin shell. Their Morton codes occupy
24 to 36 bits in a 64-bit word. Each high four-bit prefix selects a
shard for both CHM solvers. Within that shard all 32 low bits participate
in the FastRange hash. The sorted keys make the recovered ordinal a Morton rank.

The first Chm02 solution and the 32-attempt `HighestGpuSectorScore` search
use identical dimensions and Philox seed 11. The first solve skips
coverage collection. With `--CuAttemptShard=0,2` it visits the same odd
Philox subsequences as the coverage search, up to 32 candidates.
The cooker verifies that the first solve reported no page or cache-line
coverage and that the search scored at least as high. It reconstructs
the winning score as the sum of squared nonzero assignment counts per
32-byte sector. A higher score can leave empty sectors that rays still read. The
`.occupancy` files contain one byte per sector, each from 0 to 8.

Re-cook older scenes for the Chm01 controls. The SDK requires
host vertex pairs for `LowestWindowedEndpointCacheLines`. It rejects
this objective on Chm02. A single CPU worker compares the first solution
against a search over 32 consecutive Philox attempts, again with seed 11.
The cooker checks that the winning mean is at most the first mean. If
either search retains its first solution, the winning seeds must match
that solver’s separate first solve. Comparing the two solvers directly
would also change the sequence of candidates.

For each shard the cooker reconstructs both FastRange endpoints for
every build key, even when the assignment is zero. It reports the mean
distinct 64-byte lines per 256 consecutive Morton ranks (stride 128
with a final window anchored at the end), and the number of distinct
all-zero 32-byte sectors touched by those endpoints. It checks the
winning objective against `best_coverage_value` in each solver’s
`--JsonOutput` record. These are address counts
on build keys. The GPU may cache, combine or skip requests during a walk.

For assignment tables larger than 32 KiB per shard, the +33 controls
put bank two at a displacement of 33 × 64 bytes modulo 4096 relative
to bank one. All layouts use the same GPU code with explicit offsets.

- `-sized33` repeats the Chm01 pair with #192's skewed FastRange
  dimensions. The cooker passes the fixed vertex count via
  `--TableElements` and verifies the resulting dimensions.
  The new range can change the winning seeds as well as the layout.
- `-skew33` instead pads between banks after solving each default-size
  Chm01 and Chm02 graph. This keeps the hash range, seeds and assignments
  fixed. Setup includes repacking time and resident bytes include padding.

### March

Specify 1 to 262,144 rays and 1 to 101 measured passes. Each thread
samples 64 positions, including repeats. Orthographic rays advance
along z in raster order and wrap around the sampled window. Secondary
rays start on the front surface and sample isotropic directions with
fixed-point increments. Every method writes one 32-bit result per
step. Each exact method checks all build keys and compares the last
pass with host binary search. The payload is a 28-bit attribute
derived from the brick's rank.

The `hits` control reads a separate input array of 64 × rays resident
keys in runs of 256 adjacent Morton ranks. Each run starts at a
pseudorandom rank and wraps at the end. It measures clustered lookups
with zero misses, including query loads and output writes. Compare
methods within a trace. The two ray traces compute their keys inline.

| Name | Resident data |
|---|---|
| chm-first, chm-sector | Chm02 shard directory, assignments, full keys and payloads |
| chm-cpu-first, chm-endpoint | Same GPU probe with Chm01 assignments |
| packed, tagged | CompactPilot plus 36-bit key and 28-bit payload in one word, optionally a 16-bit rejection tag |
| split | CompactPilot device_view with ordered full keys, row permutation and Morton-order payloads |
| tree | Sparse 3-level Morton tree with four octree levels per radix step and mask plus rank in the leaves |
| cuco5, cuco8 | cuco::static_map with scalar linear probing at requested loads of 0.5 and 0.8 |
| xor-grid | Single-resolution Instant-NGP-style prime-XOR grid with last writer winning collisions |

The grid illustrates aliasing and omits interpolation and training.
`errors` counts all mismatches and `false_hits` counts the subset on
empty samples. The grid is excluded from break-even estimates.
Each method also runs with a shared design for rejecting empty 8³
cells (`-mask`). This avoids lookups while keeping the step count fixed.

The setup clock starts with sorted keys available on both host and
device. It covers building and uploading method-specific data, plus
the occupancy mask when used. Both CHM solvers charge for per-shard key
files and solver processes, including startup, search, output and
reading the generated tables.
The solver runs with `--SkipTestAfterCreate` to exclude its separate CPU
tests and microbenchmarks. The GPU client checks every build key outside
the setup timer for each exact method.
Reading and writing the intermediate benchmark image, auditing scores,
checking the SDK installation and generating the scene are excluded.
Compare setup as end-to-end costs of these integration paths. The event
interval brackets one resident launch. It can include gaps between
submissions for short kernels. The pass time in ms is `pass_ns / 1e6`.
On the camera and diffuse traces, throughput in billions of 64-step rays/s
is `rays / pass_ns`.

Profile separately. For example, with one repeat the trace contains a
warm-up and a measured kernel for each output row in CSV order.
Use a normal run for timing and a separate run for counters.

```sh
ncu --kernel-name-base function -k March --page raw --csv \
    --metrics l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,lts__t_sectors_srcunit_tex_op_read.sum \
    --log-file counters.csv build/rays/game-spatial build/scene 16384 1
```

These are whole-kernel counters. Divide L1 global load sectors by
requests for sectors per request. Divide by queries for sectors per
sample. Gather timing and profiling use different cache conditions.

## Measurements

### Where the camera gain comes from

In the [#173 runs](https://trent.me/posts/game-engine/), 65,536 camera
rays through the 4096³ shell missed on 4,128,768 of 4,194,304 samples
(98.44%). On the RTX 5080 the first Chm02 graph went from 158.592 to
36.576 µs in the first run. **The 4.34× gain came from adding the 16 MiB
occupancy mask** to that same graph. Searching for a better sector score
alone took the pass to 157.088 µs. The same mask worked with the sparse
Morton tree, which took 33.536 µs.

The three RTX A6000 builds also show the benefit of the mask. On the
same camera workload, `chm-first` took 1,190.624–1,191.936 µs,
`chm-first-mask` took 197.632–198.848 µs and `tree-mask` took 51.200 µs
in all three. Neighboring rays can share paths in this VDB-style radix tree.
This comparison measures the tree in this example, without a full VDB
implementation.

### RTX 5080 locality retest

Use the CUDA commands above with dimension 4096, 65,536 rays and 17
measured passes. These are resident µs per 4,194,304 samples, taking the
median across four process runs on one cook of 9,999,392 keys. Each
run used the same method order and took the median after one warm-up.
The mask columns use the same table as the preceding column.

| Method | Camera | Camera + mask | Hits | Hits + mask |
|---|---:|---:|---:|---:|
| chm-first | 158.56 | 36.32 | 647.36 | 650.43 |
| chm-sector | 158.14 | 36.72 | 649.30 | 645.31 |
| chm-first-skew33 | 159.20 | 36.32 | 649.68 | 648.29 |
| chm-sector-skew33 | 159.01 | 36.67 | 646.34 | 643.78 |
| chm-cpu-first | 154.54 | 37.06 | 649.26 | 647.60 |
| chm-endpoint | 155.17 | 36.35 | 650.99 | 646.93 |
| chm-cpu-first-skew33 | 155.04 | 36.38 | 647.36 | 648.34 |
| chm-endpoint-skew33 | 155.68 | 36.69 | 649.41 | 648.78 |
| chm-cpu-first-sized33 | 154.98 | 36.78 | 652.45 | 650.37 |
| chm-endpoint-sized33 | 155.82 | 36.32 | 649.39 | 645.30 |
| tree | 36.29 | 33.01 | 80.03 | 86.22 |

In the Chm02 pair, build keys touched 27,527 all-zero sectors with
`chm-first` and 29,240 with `chm-sector`. The latter lost all four
unmasked hit comparisons but won all four masked hit comparisons.
Its score ignores reads of zero assignments. The ordering did not
hold up across four more runs after extracting the hit generator for
testing. With the same cook, `chm-sector` won two of four hit pairs
with the mask and two of four without it. The camera medians were
158.45 µs for `chm-first`, 37.18 µs with its mask and 33.20 µs for
the masked tree.

For Chm01, the endpoint search reduced the mean distinct lines per
window from 511.28 to 511.09, or from 511.40 to 510.93 when sizing the
banks for +33. Across eight shards, `-sized33` added 55,296 bytes and
`-skew33` added 27,648. Neither placement gave a consistent speedup
across traces. Small differences overlap the run-to-run variation.
The tree led these CHM methods on both traces, especially on adjacent
Morton ranks.

### Non-spatial keys

The #173 campaign used 250,000 cooked 128-bit shader permutations with
9,995 misses in 200,000 queries. Full-key GPU verification and PSO IDs
fit in 5,083,418 bytes. Four RTX 5080 builds took 11.07–11.71 µs per
resident pass. In the retest, `game-shader-cuda 250000 200000 5 17`
took 11.10 µs at the median of four runs (10.59–11.65 µs), again in
5.08 MB. This measures lookup with the tables already on device. It
excludes shader compilation, rendering and pipeline creation.

For global asset IDs (64-bit here) and ECS transitions, the CPU
CompactPilot tables used 4.08 MB each versus 8.91 MB for Abseil at
250,000 keys. That is a space saving. Abseil led independent probes on
the Threadripper PRO 7975WX. On dependent ECS transitions, the
per-archetype arrays took 15.6–15.7 ns per query, ahead of both global
tables at about 25 ns. These #173 CPU and GPU figures are medians of seven
passes after warm-up, summarized across builds where ranges are given.

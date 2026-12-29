# Windows multi-DLL address lookup and frame telemetry

A profiler can index a known function entry with a perfect hash. A sampled
instruction pointer needs one more step. First find its containing unwind
range and reject gaps. This study separates those costs and asks when a
process-wide index beats a second lookup within the owning image.

[Measurements and limitations](RESULTS.md) cover Unreal Engine 5 editor
DLLs, a packaged executable, two headless commandlet runs per machine and
a reproducible, instrumented two-DLL workload. The example contains only
original test data generators. No engine installation is needed to build
or run CTest.

## Build from the repository root

Use a native x64 or ARM64 C++17 compiler, CMake 3.22+, CPython 3.9+, Ninja
and an SDK from this checkout. On Windows use a matching Native Tools
shell. The default build runs entirely on the CPU.

```sh
cmake -G Ninja -S . -B sdk-build -DCMAKE_BUILD_TYPE=Release -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit -DPERFECTHASH_ENABLE_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$PWD/sdk"
cmake --build sdk-build --target install -j 6
cmake -G Ninja -S examples/windows-unreal-dll-study -B bench -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/sdk"
cmake --build bench -j 6
ctest --test-dir bench --output-on-failure
bench/unreal_va_profiler --packed --threads 11 --frames 120 --events 16384 --hz 60
```

For CUDA, configure **both** builds in fresh directories. Add
`-DPERFECTHASH_USE_CUDA=ON` to the SDK and `-DSTUDY_CUDA=ON` to the
example. Set `-DCMAKE_CUDA_ARCHITECTURES=120` on both for an RTX 5090 or
5070, or `89` for an RTX 4090. Use a toolkit supporting the target. The
CUDA runtime must be on the loader path. CUDA 13 on Windows can require
adding the toolkit's `bin\x64` directory to PATH. With a multi-config
generator, build and test Release and use the Release executable directory.

CTest synthesizes 50 x64 PE images with 131,072 unwind entries, exercises
all three metadata sources, repeats ordered and gapped PC samples, checks
compact and non-projectable layouts, and wraps two and four banks. MSVC
x64 adds a real `/Gh` test. CUDA adds an independent top-32 and cosine
oracle, bank-order checks and, with the CUDA solver, Chm02 refresh tests.
The executable and tests try the current GPU first, then other visible
devices. Use `CUDA_VISIBLE_DEVICES` to restrict this search. They return
77 when there is no compatible device or driver.

## Find a containing unwind record

Use `--unwind-bench` as the first argument. This CPU-only mode builds its
own data and exits before frame collection. Leave `PERFECT_HASH_PILOT_CUDA`
unset or set it to `0`. The study rejects `1` to avoid selecting a GPU
builder through a CUDA-enabled SDK. The earlier commands for
workspace replay, sampling, hooks and CUDA are independent of this mode.

```sh
ctest --test-dir bench -R unwind --output-on-failure
bench/unreal_va_profiler --unwind-bench --verify
for n in 25 50 128 332 600; do
    bench/unreal_va_profiler --unwind-bench --modules "$n" --events 131072 --repeat 5
done
for n in 166 512 1024 2048; do
    bench/unreal_va_profiler --unwind-bench --slabs "$n" --threads 32 --events 8388608 --repeat 5
done
```

Equivalent Windows PowerShell sweep, including extra points near 512
loaded copies, from a single-configuration Release build.

```powershell
$exe = ".\bench\unreal_va_profiler.exe"
foreach ($n in 25,50,128,332,480,512,513,600) {
    & $exe --unwind-bench --modules $n --events 131072 --repeat 5
    if ($LASTEXITCODE) { throw "Module benchmark failed" }
}
foreach ($n in 166,512,1024,2048) {
    & $exe --unwind-bench --slabs $n --threads 32 --events 8388608 --repeat 5
    if ($LASTEXITCODE) { throw "Slab benchmark failed" }
}
```

Each lookup returns the global ordinal of the range containing the
**unadjusted** PC, or `UINT32_MAX` for a gap. Ranges are half open.
The ordinal is the position in the concatenated, address-ordered unwind
tables. For nested ranges the latest containing start wins. A parent
becomes visible again when its child ends.

| Method | Work per query |
| --- | --- |
| `pdata-range-two-level-bsearch` | Search module bases, then local start RVAs and test the end. |
| `flat-range-va64-bsearch` | Search a single array of 64-bit intervals. Both searches use prefix maxima to recover enclosing records. |
| `ntdll-rtl-lookup-null`, `ntdll-rtl-lookup-history` | Call the Windows export with NULL or a private, initially zeroed `UNWIND_HISTORY_TABLE` per worker and pass. Check the returned image and convert the function pointer to an ordinal. |
| `ph-callsite-ret-pilot` | Hash the full return VA. Select the stored ordinal by exact tag comparison. A tag miss invokes the block index, including on batch lanes. |
| `ph-block256-simd` | Hash `pc >> 8`. Verify the block tag and compare RVAs against eight half-open intervals per 64-byte leaf using two SSE2 or NEON vectors, or one AVX2 vector. Carry spanning records into later blocks with their original ordinals. Dense blocks use more leaves. |
| `ph-hotpatch-boundary` | Given the image and entry RVA, use one XorShiftMultiplyRX FastRange lookup, verify the start and check the preceding end and pad bytes. Identical layouts share one RVA index. |
| `ph-jitslab-64k` | Hash `pc >> 16`, check the granule tag and search the selected slab's sorted records. The directory is immutable while readers run. |

The three VA indexes require CompactPilot and RawDog JIT. If the strict
D32 prefetch pipeline is unsupported, the study requests the standard
RawDog schedule and reports `pilot_schedule=standard`. The SSE2 leaf
works without AVX2. Batch rows include key conversion, `Index64Batch`
in chunks of up to 256 and result resolution. The benchmark fails if a
required compiled probe is unavailable. AVX2 is isolated in its own
translation unit and runs only after a CPU capability check.

* `--modules N` selects 2–1,024 images (default 50). Windows loads distinct
  temporary copies of the adjacent `unwind_fixture.dll`, reads their
  exception directories and identifies direct x64 CALL or ARM64 BL sites
  targeting the fixture's exported helper. This matching is specific to the
  fixture. Other systems use deterministic, scattered bases and one modeled
  return per function. `return-shuffle` visits all indexed returns once.
  `return-zipf` samples shuffled ranks with weights proportional to
  rank raised to −1.1. `interior` chooses a record then a byte within it.
* `--slabs N` selects 2–2,048 tables of 128 entries. Windows commits
  alternating 64 KiB granules, leaves gaps uncommitted and registers each
  table with `RtlAddFunctionTable` using x64 unwind data or ARM64 packed
  records. The pages are never executed. Readers finish before table
  deletion and memory release. `--threads N` adds interior runs at 1, 8
  and 16 workers below N, then runs N (default 1, maximum 32).
* `hotpatch` compares complete decisions on shuffled known entries.
  Windows reads the actual pads from x64 DLLs and from slabs on either
  ISA. The other inputs model x64 pads with 0xCC and alternate the last
  five bytes between 0xCC and 0x90. A valid gap is
  5–15 bytes with a preceding end hit within 16 probes. `pad16-and-hit`
  times individual PCs in image gaps at least 16 bytes wide, probing
  entry minus 1 through 16 and then the preceding record's last byte.
* `--events N` sets the total interior or Zipf query count (default
  65,536). `--repeat N` sets timed passes after one warm-up (default 5).
  Output reports upper-median elapsed ns per query, or per decision for
  `hotpatch`. Each pass checks every result outside timing.
* `--verify` checks every byte of three synthetic granules, including
  nested, overlapping, adjacent and multi-block ranges, empty blocks,
  malformed pads, outer gaps and address extremes. Each timed scenario
  also checks boundaries and gaps before reporting lookup times.

On one Windows 11 Threadripper PRO 7975WX run the following medians
included tag checks and ordinal resolution. The history column measures
passing a zero-initialized table, leaving `Search` initially zero. Windows
may follow the same path as NULL. The large interior history gap did
not repeat in two further launches. See [full measurements and
limits](RESULTS.md#containing-unwind-ranges) for the other processors.

| Workload | Native NULL | Native history | PerfectHash scalar / batch |
| --- | ---: | ---: | ---: |
| 600 DLLs, shuffled returns | 221.77 | 221.10 | 8.73 / 2.73 |
| 600 DLLs, interior, AVX2 leaf | 157.80 | 220.06 | 18.02 / 7.74 |
| 2,048 slabs, 1 worker | 99.74 | 100.95 | 55.25 / 40.84 |
| 2,048 slabs, 32 workers | 44.09 | 42.77 | 2.38 / 1.85 |

## Extract private data

Use only binaries that you are authorized to inspect. Keep inputs, copies,
keys, samples, load maps, logs and per-function output private. Publish
aggregate results only. Pass a **new output directory outside the input
trees**. The extractor reads PE files through read-only mappings and
never loads them as code.

```sh
cd examples/windows-unreal-dll-study
python3 extract_pe_workspace.py --images images.txt --output wide
python3 extract_pe_workspace.py --images images.txt --layout packed --output tight
python3 extract_pe_workspace.py --layout preferred --output mono application.exe
python3 extract_pe_workspace.py --source union --output combined first.dll second.dll
```

* `--images` takes one path per UTF-8 line. Relative paths are relative
  to the working directory. The input format is AMD64 PE32+.
* `--source pdata` (default) uses the exception directory. Begin/end pairs
  describe half-open code ranges. Leaf routines can lack unwind records
  and one source function can have several entries. Counts refer to distinct
  entries. `guard` follows the load-config VA, respects variable GFIDS
  stride and includes suppressed executable entries as candidate keys.
  `exports` includes executable ordinal-only exports and excludes data,
  forwarders and holes. `union` deduplicates all three sources. Images
  without matching keys are skipped.
* `--layout aslr` shuffles modules and inserts random 64 KiB gaps in a
  high address window. `packed` shuffles into a contiguous, aligned region.
  Both simulate placement with `--seed 42` by default. `preferred` keeps
  PE image bases and rejects overlaps. `--bases` uses actual load addresses.
* `modules.txt` contains decimal base, image size and ID in address order.
  Each ID names a sorted 32-bit `.keys` file and a `.ranges` file of 32-bit
  begin/end pairs. `process-64.keys` holds sorted 64-bit entry VAs.
  All binary records are little-endian. `counts.json` maps IDs to zero-based
  input positions and source counts. Preserve the ordered image list.

## Run the comparison

```sh
../../bench/unreal_va_profiler --workspace wide --repeat 5 --threads 11 --frames 60
../../bench/unreal_va_profiler --workspace tight --subset 4096 --preset 2 --large-pages --chm02
../../bench/unreal_va_profiler --workspace mono --banks 2 --gpu --hz 120
```

Without a workspace the executable synthesizes 50 images. Use `--packed`
for the compact control. Use `--only NAME` for one row, `--pipeline hash`
to run frame telemetry only on hash rows, or `--pipeline none` for lookup
measurements alone.

| Name | Work per known entry |
| --- | --- |
| `pdata-two-level-bsearch` | Search module bases, subtract the base and search the module's start RVAs. |
| `flat-va64-bsearch` | Search one sorted VA array. Both predecessor loops use a conditional update suitable for a conditional move. |
| `ph-two-level-rva32` | Hash occupied 64 KiB granules to owner IDs, group batches by module, run FastRange RVA32 and restore input order. Range dispatch is reported if a granule is shared or cannot be projected. |
| `ph-unified-downsize64` | Create one FastRange CHM with a 64-to-32-bit projection. The library chooses the mask. |
| `ph-unified-compactpilot` | Use all 64 bits and remap pilot slots to the same ordinal space. The inverse permutation costs four bytes per key. |

`critical_bits` counts distinct highest differing bits of adjacent sorted
VAs. `downsize_bits` reports the SDK's selected bitmap width on unified
CHM and on the page index for two-level lookup. A rejected unified layout
prints `downsize-unsupported`. The default comparison continues with
CompactPilot and also runs it for successful projections. The SDK can
emit a diagnostic on stderr for the rejected attempt. `cpu_bmi2` describes
hardware capability. Check emitted instructions separately. A successful
strict D32 batch compile is reported as `d32=1`. Review `portable_tables`
and `min_batch_width` before interpreting JIT results.

`--preset 1` selects L1, `--preset 2` L2. `--large-pages` requests large
pages. Real backing depends on privileges and the OS. `--subset K` tunes
CHM with up to K hottest entries from the first simulated frame or a
`--train FILE` PC stream. The solver uses 32 fixed attempts and retries
an exhausted search with 256. Use the same load map for training and
evaluation. Reusing one trace measures in-sample tuning.

Each row checks **every** shuffled key with scalar and batch APIs and
compares every frame bin with its input ordinal histogram. Times are
median ns per key over `--repeat` passes (upper middle for even counts).
The shuffled known-entry benchmark excludes PC normalization and frame
work. It models two searches, without the cache, locking or dynamic
function tables of a Windows unwinder. Key and table payload bytes
exclude allocator overhead, code and process working memory.

## Frame pipeline

The default replay moves a hot region through four equal phases modeling
startup, compilation, gameplay and collection. One third of events target
a single site at the start of collection. Eleven producers can represent
game, render, RHI and eight workers. With `--hooks` on MSVC x64 they
actually call 1,024 integer-only leaves in each of two DLLs. An initial
pass discovers and checks one unique hook return PC per leaf. Only those
translation units receive `/Gh`. The MASM bridge is specific to these
no-argument leaves.

Each producer writes one four-chunk SPSC ring (512 VAs per chunk). Release
and acquire operations transfer chunk ownership. Full rings apply
backpressure. Even an idle producer publishes a final marker. A single
consumer partitions each batch into 16 KiB counter tiles and serializes
increments within each tile, including duplicate slots. Only after all
markers arrive can it publish the frame and advance modulo `--banks 2`
or `4` (default). A CUDA completion event gates reuse. No concurrent
writer touches a published bank.

Windows `--consumer p-core` and `e-core` keep producers on performance
cores. `freq` and `vcache` use the smaller L3 group for producers and
select the smaller or larger group for the consumer. Affinity excludes
the consumer logical processor, allows SMT siblings, requires a single
processor group and fails if the requested distinction is absent.
Default placement follows the OS.

* `--gpu` queues pinned host snapshots and a CUDA stream ordered by frame.
  Positive spikes rank by **current count minus prior EMA**, then by
  ordinal. The mean starts at zero and uses a 60-frame span (2/61).
  `change=1` flags adjacent nonempty frames with cosine below 0.5.
  Cosine is zero for an empty vector. The CPU independently checks the
  device output. `--chm02` also builds an asynchronous GPU-solved table
  of up to 32 spike ordinals, optimizing the hottest eight. Refreshes
  start at least 60 frames apart. The updater verifies every key
  before publishing. The collector checks each hit against the stored
  ordinal before counting a recurring spike.
* `drain_us` includes producer wake-up, streaming, backpressure, indexing
  and scatter. The reader resolves sampled PCs before any producer
  timing or drain timing starts. `Mevents_s` uses total drain time.
  `producer_ns` sums producer loop times per event, including contention
  and any leaf calls.
  It excludes wake-up and the last partial chunk publication.
  CUDA events bracket H2D (`copy_us`) and update, sort and reduction
  (`gpu_us`) on the stream. These intervals exclude CPU staging, D2H
  and the separate solver. They can include host submission gaps,
  first-use latency and contention from a concurrent Chm02 solve.
* `--hz 60` paces ticks from a steady-clock origin. `late` counts ticks
  still running at their next deadline, including input preparation and
  CPU verification. Omit pacing for throughput. These are harness costs.
  They do not measure frame-rate impact inside a game.

## Live sampling on Windows x64

Use a disposable, runnable copy of the application **and runtime data**.
Launch only a short, self-contained child with no project or links back
to the originals. The child can create files and services. The sampler
sets its working directory, TEMP and TMP to the new capture directory.
Use application-specific options to redirect user data, logging and caches.
Check both the child's exit code and timeout in `summary.json`.

From the example directory in a native tools command prompt, replace the
binary, prefix and arguments with those of your staged application.

```bat
python -B sample_windows.py --output capture --prefix Editor- --burst 8 -- app\Editor-Cmd.exe -help
python -B extract_pe_workspace.py --bases capture\bases.txt --output live
..\..\bench\unreal_va_profiler.exe --workspace live --samples capture\samples.txt --threads 11 --chm02
python -B sample_windows.py --output second --stream --reference-bases capture\bases.txt --prefix Editor- --burst 8 -- app\Editor-Cmd.exe -help | ..\..\bench\unreal_va_profiler.exe --workspace live --samples - --only ph-unified-compactpilot --banks 2 --chm02
```

Windows Process Snapshotting captures wall-time thread contexts. It can
perturb the application. Two surrounding module walks must agree for
each retained address. Only matching images beside the child executable
are eligible. The sampler assumes stable mappings between walks. It
rejects detected base reuse and rebasing within a capture. The default
eight-second limit applies to the direct child. A watchdog can stop
the child even while a pipe blocks the sampler. The sampler itself can
still wait for the reader before writing the summary.

`bases.txt` contains a base and image path per line. `samples.txt` holds
decimal 60 Hz time bin, thread ID and RIP. Replay uses the actual load map.
For a subsequent live stream, `--reference-bases` relocates matching
basenames into the first run's map on stdout. Use identical staged builds.
Unmatched images are omitted from the pipe. On disk the second capture
retains its own original addresses. A pipe can backpressure the sampler.

The profiler maps thread IDs onto producer rings, fills intervening idle
bins and resolves interior PCs against validated unwind ranges. PCs in
gaps count as misses. Samples include blocked threads and do not give
exact call counts or engine frame boundaries.

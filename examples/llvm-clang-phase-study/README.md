# Profiling Clang with a full-image perfect hash

A compiler can have a large address space and still spend most of a
compilation in a small set of functions. This example separates three costs
that matter when choosing a profiler.

* How long does a lookup and a counter increment take on the same events?
* How much wall time does collecting those events add to a real build?
* How long would we have to wait for a new graph?

See [the measurements and phase plots](RESULTS.md) for a 156,431-site
Clang build, including replay on Zen 4 and Neoverse-V2. The tools also
run on generated input without LLVM, a GPU or a Python package install.

## Build and test

Use CMake 3.20+, Python 3.9+, C++17 and a native shared PerfectHash SDK.
Run from the repository root. Use an out-of-tree build for each architecture.

```sh
src=$PWD/examples/llvm-clang-phase-study
cmake -S . -B ph-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit -DPERFECTHASH_ENABLE_TESTS=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/sdk"
cmake --build ph-build --target install -j 8
cmake -S "$src" -B study -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/sdk"
cmake --build study -j 8
ctest --test-dir study --output-on-failure
```

On Windows use an x64 developer shell and Ninja, or omit `-G Ninja`,
select `-A x64`, build with `--config Release` and use `ctest -C Release`.
The replay benchmark, analyzer and three-producer rotation tests run on
Windows, Linux and macOS. Linux and macOS also build the shared entry
profiler and exercise compiler instrumentation,
including a variadic call with eight floating-point arguments. Linux x86-64
uses GNU objdump and `-pg -mfentry`. Linux ARM64, macOS and
`-DPH_PHASE_PORTABLE=ON` use `-finstrument-functions` and nm.

To exercise the GPU paths add `-DPERFECTHASH_USE_CUDA=ON` to the SDK,
`-DPH_PHASE_CUDA=ON` to the example and select the target with
`-DCMAKE_CUDA_ARCHITECTURES=120` on both for an RTX 5080.
CUDA is optional even for replay of a trace captured on such a machine.
Enabling `PH_PHASE_CUDA` adds two CTests for the reducer and Chm02.
Running them requires a compatible GPU and a CUDA-enabled SDK.

## Start with a fixture

```sh
python3 "$src/fixture.py" sample
python3 study/clang_phase_analyzer sample --clusters 5 --percent 1 --out plan
study/clang_phase_bench sample --plan plan --events --repeat 3
study/clang_phase_bench sample --plan plan --samples 0
```

The fixture has 65,536 keys, six overlapping phases, an empty epoch and
a short last interval. The benchmark checks every key against independently
accumulated counts. It checks that raw scalar and batch indices agree on
the complete domain. A failed solve, unsupported SIMD configuration or
mismatched count fails the run.

## Capture an upstream compiler

Use Linux x86-64 with Bash 4.4+, Clang, Ninja, binutils including gold, and the build
prerequisites of LLVM 19. The script checks out the public release, verifies
its commit and builds two Release compilers. Both target X86 only. The
instrumented build adds `-pg -mfentry` to object compilation using a compiler
launcher. Linking normally leaves a dynamically bound `__fentry__` and avoids
generating gmon files. Adjust parallelism to available memory.

```sh
JOBS=32 bash "$src/build_clang.sh" llvm-study
cc=$PWD/llvm-study/build/bin
plain=$PWD/llvm-study/plain/bin
lib=$PWD/study/libph_fentry_profiler.so
python3 "$src/extract.py" "$cc/clang++" image --cxxfilt llvm-cxxfilt-18
mkdir cpp
cp image/image.keys image/symbols.json cpp/
PH_DIR="$PWD/image" PH_OUT="$PWD/cpp" PH_PROFILER_MODE=inline-atomic-nbuf \
  PH_MS=10 PH_BANKS=4 LD_PRELOAD="$lib" \
  "$cc/clang++" -fintegrated-cc1 -std=c++20 -DSHARDS=16 -O3 \
  -c "$src/workload.cpp" -o cpp/unit.o
python3 "$src/analyze_llvm_phases.py" cpp --clusters 5 --percent 1 --out cpp-plan
```

Use `--cxxfilt` with an available LLVM demangler to translate any names
GNU objdump leaves mangled, or omit the option. The extractor decodes PLT
and GOT calls and stores **return PCs** relative to the ELF load bias.
It uses the address after each call so the hook needs no instruction-length
guess. PIE rebasing works across processes. The recorder accepts up to
1,048,576 keys.

Use one compiler process with integrated cc1 and one fresh output directory
per translation unit. Repeat with `-DSHARDS=32` for a second C++20 TU.
For C use `"$cc/clang" -fintegrated-cc1 -std=gnu17 -O3 -c` with the
[SQLite amalgamation](../sqlite-online-jit/sqlite/VERSION.txt) and a fresh
object path. The compiler itself is the instrumented program. Leave the
translation units free of hook flags.

### Runtime controls

| Setting | Effect |
| --- | --- |
| `PH_DIR`, `PH_OUT` | Exact executable's key directory and capture destination, both default to the working directory. Capture replaces the three output files. |
| `PH_PROFILER_MODE` | `inline-atomic-nbuf`, `ring-batch-nbuf` or `bsearch-inline`. Unset disables capture. |
| `PH_METHOD` | Inline RawDog treatment, default `ph-first`. The table below lists the alternatives. |
| `PH_MS`, `PH_BANKS` | Requested period in milliseconds (1–1000, default 10) and banks per thread (2 or 4, default 4). |
| `PH_PLAN`, `PH_ATTEMPTS` | Analysis directory for subset and ordering treatments and fixed best-graph budget (default 32). |
| `PH_PREFIX` | Maximum RVAs retained per epoch for ordered replay (default 4096, zero disables prefix collection). Histograms always count every entry. |
| `PH_WORKER` | Linux CPU for the background thread. Choose a separate physical core from the compiler. |

The SysV entry stub preserves caller-clobbered integer registers and all
16 XMM registers. It realigns the stack before the callback. The example
targets the baseline SSE2 ABI. It does not promise upper YMM/ZMM state.
For compiler callbacks, link the uninstrumented library into the target,
compile only the target with `-finstrument-functions -fno-inline`, and
extract with `--mode functions`. This mode uses symbol entry addresses
(relative to the main image header on Mach-O). Keep text symbols available.

The capture contract is a single known main executable, an uninstrumented
runtime and dependencies, joined producers and normal process exit.
Avoid fork, signal-handler instrumentation, unloading and detached threads.
The library starts during initialization and drains at shutdown. It has
a recursion guard. The steady-state hook expects **member keys**. A perfect
hash alone cannot detect a mismatched image. Never reuse keys after relinking.
The Linux measurement driver checks the executable digest. Run a
`bsearch-inline` capture on a new image to catch missing interior keys
before using RawDog. Use the correct extraction mode even if the digest
matches. Both hooks ignore addresses outside the domain bounds.

### Where the work happens

Each thread registers once. Inline mode marks the producer busy before
loading the active bank and calling the graph's borrowed scalar entry.
The timer publishes the next bank atomically, waits for old writers to
leave and merges the retired bank in sorted RVA order. Each bank selects
an immutable graph. All graphs stay alive through the final drain.
With phase switching the worker scores the mass of the retired epoch on
each candidate subset. Epoch t chooses the graph for t+2 because t+1
already has writers. No clustering runs in the hook.

Ring mode puts a 16 KiB SPSC array on each producer. It publishes chunks
of 64 RVAs and exposes an exact cursor for the partial chunk at an epoch
boundary. A full ring applies backpressure. The worker snapshots each
cursor, drains through the snapshot and merges its private counters.
It calls `PhOnlineJitIndex32Batch` and coalesces repeated indices in a
128-slot scratch table before scattering. The producer touches neither
the Assigned array nor the value banks on its steady-state path.
The recorder reads the clock just after the inline bank flip or the
last ring snapshot. With several producers those snapshots are sequential.
The worker shares the timer duty, so a slow drain can extend an epoch.
Use the recorded end times when interpreting the plot. Registration,
scheduling and blocked producers can affect wall time.

## Interpret and replay

`clang_phase_analyzer` is the executable copy of `analyze_llvm_phases.py`.
Fit 4, 5 or 6 clusters with `--clusters`. Use `--percent 0.5`, `1` or `2`
and a separate output directory per plan. Optional NumPy and SciPy speed
up sparse cosine products for 128 or more epochs. Spherical k-means uses
unit-length histograms, farthest-first seeds and a 30-iteration limit.
It prefers substantial epochs as seeds and carries the prior label across
empty intervals. Short captures need at least K nonempty intervals.

* `epochs.csv` contains per-family totals, top five functions and a label
  for every epoch. `spectrogram.svg` uses actual elapsed time on the x-axis.
* `summary.json` compares cluster and subsystem pairs by Jaccard percentage
  of observed top functions and cosine similarity of complete count vectors.
  Subsystem attribution uses a plurality of matched namespace and class
  names. Shared helpers can dominate and appear as Other. These labels
  are independent of clustering.
* `phase-N.keys` and `whole.keys` are sorted subsets for
  `PhOnlineJitSetBestGraphOptions32`. If too few functions ran, the analyzer
  fills the remaining probe slots from the whole-trace ranking.
  `order.keys` ranks **all** keys by descending frequency.
  `routes.bin` contains one zero-based cluster per epoch.

| Replay method | What changes |
| --- | --- |
| `bsearch-branchless`, `bsearch-eytzinger`, `hash-open-addr` | Ordered predecessor search with conditional moves on GNU-style x86-64 builds, breadth-first layout, or linear probing. |
| `ph-first`, `ph-global-best` | First solution or minimum endpoint cache lines across the entire domain. |
| `ph-fastrange-l1`, `ph-fastrange-l2` | FastRange bank presets. Check actual bytes in the CSV. |
| `ph-large-pages` | Explicit large-page request. Other CPU graphs disable large pages. Linux reports the process-wide anonymous huge-page delta during creation. |
| `ph-preserve-order` | Preserve the hot-first permutation, packing the hottest 256 counters in the first KiB. |
| `ph-whole-subset`, `ph-phase-switched` | Minimize cache lines touched by a whole-trace subset or by each cluster's subset. All graphs still solve the entire image. |
| `ph-ring-batch-x16` | Strict logical x16 with a second thread. The default suite requests x16 then tries x8 and x4 only if unsupported and reports the chosen width. |

```sh
taskset -c 2 study/clang_phase_bench cpp --plan cpp-plan --events --worker 3 --repeat 3
study/clang_phase_bench cpp --plan cpp-plan --solve-only
study/clang_phase_bench cpp --plan cpp-plan --solve-only --gpu
study/phase_reduce cpp
```

Use `--method NAME` for one treatment and `--epochs N` for a prefix.
`--events` preserves each recorded prefix in producer-registration order.
This is one contiguous prefix per nonempty epoch for single-threaded Clang.
Default histogram replay takes up to 4096 systematic samples per epoch
and shuffles them using a fixed seed. The exact order depends on the C++
standard library. `--samples 0` expands every count,
which can require many GiB. Replay keeps the selected stream in memory
and uses 32-bit counters. Replay time includes increments and ring drain,
excludes graph setup, and uses fitted routes on the training trace.
It measures an offline choice with knowledge of the epoch. Live routing
only sees the past.

The benchmark creates graphs on an async worker and can load the trace
concurrently. Use `--solve-only` for build time and page comparisons to
exclude interference from trace loading. The CSV reports the logical
width returned by the SDK. The `cpu_isa` field is a capability estimate.
Inspect the generated code to establish which instructions ran.
The two solve-only commands build K graphs sequentially on
that worker with Chm01 or CUDA_SOLVE Chm02. Compare `solve_ms` including
the first device initialization separately from subsequent creations.
The optional CUDA reducer overlaps pinned transfers with ordered kernels.
It verifies per-key totals, squared norms and adjacent dot products against
the CPU before reporting times. Timings include staging and transfers,
excluding parsing, allocation, initialization and warmup.

## Measure whole builds on Linux

```sh
python3 "$src/measure.py" --compiler "$cc/clang++" --native "$plain/clang++" \
  --source "$src/workload.cpp" --flag=-std=c++20 --flag=-DSHARDS=16 \
  --domain image --library "$lib" --plan cpp-plan --out builds \
  --cpu 2 --worker 3 --perf perf --repeat 2 \
  --modes native instrumented bsearch-inline ph-first ring-batch-nbuf ph-phase-switched
```

Choose CPUs and `--events` supported by the machine. Always pair `--cpu`
with `--worker` on a different physical core for timing. Otherwise the
worker inherits the single-CPU mask. The driver clears inherited `PH_*`
settings, using 4096 prefix slots and 32 best-graph attempts. Omit `--perf` for
wall time only. Both compiler options accept a path or an executable
name on PATH. Use `./clang++` for a driver in the current directory.
The driver validates object identity. Its `builds.csv` includes call totals,
switches, count digests and three timing columns.

* `wall_ns` covers the entire command, including perf if enabled.
* `capture_ns` runs from recorder start after graph construction through
  the final epoch boundary. It includes worker startup and runtime costs.
* `outside_capture_ns` is the difference. It includes graph construction,
  process launch and final drain and teardown. Use the separate solve-only
  benchmark for graph construction in isolation.

The last two columns are blank for builds without the recorder.
The driver reverses the order on alternate
trials. Native uses the plain compiler. Instrumented uses the instrumented
compiler with the system hook. Each treatment retains its own capture and
raw perf output. Counters normally include the worker. Use
`--producer-only` for perf's `--no-inherit` view of the compiler thread.
Perf can scale multiplexed counts. Check time running and unavailable events.

## Trace layout

All integers are little-endian. Use one domain and matching plan.

* `image.keys` is a flat sorted uint32 array. `symbols.json` maps decimal
  RVA strings to names. `image.sha256` binds the capture driver to the image.
* `epochs.bin` starts with the eight bytes `PHEPOCH1`, uint32 key count
  and period in ms. Each record has uint64 elapsed end ns, uint32 pair
  count and sorted pairs of uint32 key ordinal and positive uint32 count.
* `events.bin` has one uint32 length and that many uint32 RVAs per epoch.
  `live.csv` records the same boundaries, call totals, graph, registered
  threads and width. Capture fails on a discrepancy between producer
  totals and merged counts. A final partial or empty epoch is valid.

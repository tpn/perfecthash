# Adaptive phase tracer

When a program moves from startup through parsing to steady work, different
functions get hot. Can we pick a cheaper graph for each part of a run and
still keep one set of counters? This example trains on function entry
traces, then replays them through native RawDog scalar functions. It checks
every compiled entry against **every** key before publication and checks the
final counter for each key against an independent histogram.

## Build and try it

Use CMake 3.20+, a C++17 compiler and an installed PerfectHash SDK with
RawDog on x86-64 or ARM64. From the repository root on Linux, run

```sh
cmake -S . -B sdk-build -DCMAKE_BUILD_TYPE=Release \
    -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit \
    -DPERFECTHASH_ENABLE_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$PWD/sdk"
cmake --build sdk-build --target install -j 4

cmake -S examples/adaptive-phase-tracer -B tracer -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$PWD/sdk"
cmake --build tracer -j 4
ctest --test-dir tracer --output-on-failure
cd tracer
./adaptive-phase-tracer --keys=test.keys --trace=test.bin --phases=6 \
    --attempts=64 --method=oracle --cache=test.phphase
```

On x86-64 with AVX2, add `-DADAPTIVE_AVX2=ON` to the tracer configure
command to enable byte dot products. The default is portable scalar code.
On Windows, use a Visual Studio x64 developer shell with Ninja and the same
SDK profile. With the SDK installed in `sdk`, run these commands in PowerShell.

```powershell
cmake -G Ninja -S examples/adaptive-phase-tracer -B tracer -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$PWD/sdk"
cmake --build tracer
ctest --test-dir tracer -C Release --output-on-failure
tracer/adaptive-phase-tracer.exe --keys=tracer/test.keys --trace=tracer/test.bin --method=drift
```

The `profile` test creates the small, six-phase fixture in the build
directory. Other tests exercise seed reconstruction, bad inputs, learned
transitions, the dwell head, real background solves, ring overflow and
105 replacements and retirements with both 16 and 32 readers.

## Replay an image

Use the [function trace benchmark](https://github.com/tpn/perfecthash/tree/81f4d981f6f8972ccf27317c1de2203de608bb74/examples/function-trace-bench)
to capture a matching pair of files. Supply strictly increasing
little-endian uint32 RVAs in `image.keys` and packed little-endian records in `trace.bin` (uint32 RVA,
uint16 capture window ID). Replay ignores the ID. The input pass rejects
unknown RVAs. An unchecked function cannot test membership in a live hook.

From the tracer build directory with those files, choose a new cache name.
The first command fits the profile and populates the cache. The remaining
invocations reuse it.

```sh
for method in mlp oracle drift mlp; do
    ./adaptive-phase-tracer --keys=image.keys --trace=trace.bin \
        --method="$method" --phases=4 --attempts=128 --cache=batch.phphase
done
for method in bsearch first global subset atomic sample; do
    ./adaptive-phase-tracer --keys=image.keys --trace=trace.bin --method="$method"
done
```

Use `--repeat=N` to replay the events N times in one continuous session.
The tick, sketch history and counters carry across repetitions. Short
streams that end between sample points will therefore expose the router
to different samples on the next pass.

| Method | What the replay measures |
|---|---|
| `bsearch` | Binary search with a data-dependent select (GCC x64 emits `cmov`) |
| `first` | First successful FastRange graph |
| `global` | Highest hardware locality score over the whole domain |
| `subset` | One L1 graph scored on the busiest RVAs across the run |
| `oracle` | Switch by the known sequence of fitted labels for this trace |
| `drift` | React after two consecutive low-coverage windows |
| `mlp` | Predict the next phase and remaining calls from sampled traffic |
| `atomic`, `sample` | Same first graph, with atomic dispatch alone or with sampling and a ring consumer |

### Profile and cache

[profile.cpp](profile.cpp) partitions the stream into 8,192-call windows,
including any final partial window. Spherical k-means groups sparse
per-RVA histograms by cosine similarity. Choose `--phases=2` through
`--phases=6` (default 4) with at least that many windows. Ties can produce
identical subsets. Each cluster supplies its busiest keys, up to 2% of the
domain rounded up. The solver receives them sorted by RVA.

[tables.cpp](tables.cpp) uses `XorShiftMultiplyRX`, one worker and the same
sorted full key set in every call to `PhOnlineJitCreateTable32Ex`.
`PhOnlineJitSetBestGraphOptions32` scores just the subset with
`PhOnlineJitBestCoverageLowestEndpointUsedCacheLines` and the asymmetric
L1 preset. The default search budget is 128 draws. The equivalent CLI
inputs are `--KeysSubset=@hot.keys` and `--KeysSubsetFile=hot.keys`.
A key outside the hot set still maps to the same ordinal in every table.

By default, the profiling pass sees the stream being measured. For a
held-out replay, use `--profile=training.bin --trace=other.bin` with
`drift` or `mlp` on the same image. Training only runs on a cache miss.
If you specify `--profile` on a cache hit, the tracer reads it to verify
the training fingerprint. Omit it to reuse a profile without that file.
`oracle` requires the original event stream. Its schedule is an offline
comparison, with no guarantee that any graph minimizes elapsed time.

The optional `.phphase` file is local to the same build and architecture.
It stores the exact keys, settings, subsets, schedule, trained router,
estimated solve cost, graph seeds and geometry. On a hit, each table
gets one pinned reconstruction and a fresh compilation. The process
never loads executable bytes from disk. An incompatible or damaged file
fails the run. Use a new path to retrain or change the settings. Treat
these files as private inputs from a trusted local producer.

### Inside the hook

A thread keeps a [Reader](runtime.hpp) with its own counter array, tick
and single-producer/single-consumer ring. Each entry loads one atomic
function pointer, calls it and increments the counter. Every 1,024th entry
reports a quiescent state and offers a timestamped RVA to the ring. A
full ring drops the sample and counts the drop. The counter update
always happens. Avoid recursive instrumentation of the hook itself.

The example replays a single ordered stream with a separate manager
thread. A publisher may also serve multiple readers as in
[stress.cpp](stress.cpp). Register every slot before starting. Each slot
has one owner and `finish()` permanently unregisters it. Retain the slot
storage, dispatcher and cached tables until all threads have joined.

* Between cached phases the manager publishes one 8-byte release store.
  The table owns both the function and its assigned array.
* To retire a temporary graph, the publisher stores its replacement
  first, then advances the epoch. The next reader acknowledgement
  follows its last use of the old code. Acquiring that epoch also
  orders subsequent calls after the pointer change.
* The manager waits for every slot to acknowledge the new epoch or
  finish before releasing the old handle. A paused reader can delay
  retirement and stop the manager from draining samples or switching
  tables. No locks, migrations or reference counts enter the hook.

[controller.hpp](controller.hpp) aggregates eight samples per observation.
The drift policy uses a decaying 32-entry Space-Saving table and a
64-bucket histogram. If the active subset covers less than `--tau=0.5`
of the samples twice in a row, the manager looks for the cached subset
with the highest qualifying coverage, breaking ties by sketch mass.
Without a match it considers a graph for recent heavy hitters. The
32-entry limit also caps the number of probes for a dynamic graph,
even on an image with hundreds of hot keys.

[router.cpp](router.cpp) trains an eight-unit hidden layer with clipped
ReLU, a next-phase softmax objective and log dwell regression using
C++ SGD. Training uses four consecutive sketches, absolute bucket
changes, collision entropy and a nominal 400 million calls/s. Live rate
comes from sample times. On untimed captures the trainer folds the
constant rate into the bias before quantization. This keeps the phase
and dwell outputs independent of an untrained rate coefficient. Bucket
shifts supply Novel examples.
The last training window predicts the start of the next batch. The
quantized model uses 2,880 signed bytes of weights including padding,
unsigned activations in [0,127] and floating point scales and biases.

A known prediction selects the cached phase. For Novel, the estimated
remaining calls times `--saving-ns` must exceed the measured build time.
The manager discounts the calls expected to pass during the solve,
using the live call rate.
The default 0.5 ns saving per lookup is a modeling assumption. Set it to
zero to prevent neural rebuilds. The longest training run bounds the
prediction. On the Linux imports trace this was 93 windows, or 761,856
calls. Even at that bound, the default estimate saves under 0.4 ms.
Building one graph averaged 11.0 ms, so no prediction could pay for a
rebuild. The profile test also sets a low initial cost and a deliberately
high saving to check for a single solve under sustained Novel input.

Both policies require the proposed subset to cover at least `--tau` of
the latest samples. They skip identical searches for the active subset.
The neural policy also reuses a temporary table while it covers that
fraction of heavy hitters and latest samples. During a solve the manager can
still switch cached tables. A result arriving after the reader stops
is late. A result is stale if the requested subset no longer covers
enough of the current heavy hitters or latest samples, or if the router
now predicts a known phase. After a stale result the manager waits four
windows before retrying, doubling the delay up to 64 windows until a
new build is installed.

## Measurements

The CSV separates profile or cache setup from reader time in
`ns_per_lookup` and elapsed `batch_ms` including thread startup and
drain. All three exclude reading the replay trace and checking the final
counters. The `setup_ms` time includes reading a separate `--profile`
trace if you supplied one.
`solve_ms` overlaps reader work. `late` and `stale` count completed
builds that missed the batch or the hot set. Check `dropped` and
`windows` alongside timing. The manager counts leftover samples at
shutdown without routing them.

For Linux hardware events, open control and acknowledgement pipes
on file descriptors 3 and 4. By default the counters include the manager and any concurrent solve
inside the batch interval. Add `--no-inherit` to `perf stat` to measure
only the reader thread.

```bash
(
    tmp=$(mktemp -d)
    mkfifo "$tmp/ctl" "$tmp/ack"
    exec 3<>"$tmp/ctl" 4<>"$tmp/ack"
    rm "$tmp/ctl" "$tmp/ack"
    rmdir "$tmp"
    perf stat -D -1 --control=fd:3,4 -e cycles,instructions,L1-dcache-load-misses,dTLB-load-misses \
        -- ./adaptive-phase-tracer --perf --method=mlp --cache=batch.phphase \
        --keys=image.keys --trace=trace.bin
)
```

### Replay results

These timings and hardware counts use [the measured revision](https://github.com/tpn/perfecthash/tree/ca1bc354bb558bded5d22fe0bac9b6156f308c58/examples/adaptive-phase-tracer).
It predates the adjustments for untimed training data, time spent
solving and stale results. Use a fresh cache to repeat the experiment
on a different build.

Median ns per entry including the counter update, three runs in
alternating order, four phases, 128 draws, AVX2 enabled. Each process
had three logical CPUs available on one chiplet. On Linux these were
three different physical cores. The reader and manager could migrate
within this set. The CPython 3.12.15
imports and SQLite traces came from the corresponding platform.
The DLL column uses the same Windows capture on both platforms.

| Platform and method | Imports | SQLite | DLL |
|---|---:|---:|---:|
| Linux, GCC 13.3, binary search | 8.63 | 8.64 | 10.94 |
| First | 2.06 | 2.05 | 2.21 |
| Global | 2.06 | 2.03 | 2.08 |
| Whole-run subset | 2.07 | 2.03 | 2.11 |
| Oracle | 2.21 | 2.05 | 2.13 |
| Drift | 2.31 | 2.50 | 2.52 |
| Int8 cold | 2.34 | 2.52 | 2.52 |
| Int8 warm | 2.32 | 2.53 | 2.53 |
| Atomic | 2.05 | 2.04 | 2.06 |
| Sample | 2.30 | 2.50 | 2.48 |
| Windows, MSVC 19.52, binary search | 7.85 | 8.80 | 9.79 |
| First | 2.06 | 2.26 | 2.26 |
| Global | 2.07 | 2.25 | 2.22 |
| Whole-run subset | 2.05 | 2.23 | 2.19 |
| Oracle | 2.06 | 2.11 | 2.10 |
| Drift | 2.27 | 2.32 | 2.37 |
| Int8 cold | 2.32 | 2.28 | 2.35 |
| Int8 warm | 2.27 | 2.36 | 2.35 |
| Atomic | 2.02 | 2.05 | 2.08 |
| Sample | 2.31 | 2.25 | 2.34 |

Both machines used AMD Ryzen Threadripper PRO 7975WX CPUs. Each timed
run replayed imports once, SQLite 128 times and the DLL four times. The
DLL used four generated banks of 7,754 functions each with MSVC `/Gh`.
Each phase swept its bank once, then favored low ranks for the remainder
of 1,048,576 top-level calls. Nested calls brought the stream to
5,052,491 events. All 31,016 RVAs appeared. This workload deliberately
has disjoint phases. The imports trace had substantial overlap.

On a Ryzen 9 7950X3D under Windows, the DLL replay took 2.06 ns for the
first graph, 1.77 ns for the oracle and 2.16 ns for warm Int8 on the
32 MiB chiplet. On the 96 MiB chiplet these took 2.25, 2.11 and 2.36 ns.
A separate loop alternating cached publications took 0.99 to 1.46 ns per
store across the Windows systems. This measures writer throughput.
Observation by another core can take longer.

The three DLL runs took 2.18–2.27 ns for the first graph and
2.09–2.11 ns for the known schedule on Windows Threadripper. On
Linux those ranges were 2.05–2.21 and 2.12–2.23 ns. In two earlier
Windows builds the order reversed, even though neither loop runs the
controller. Recheck the comparison in the target application.

In the Linux import replay the hardware counters covered the whole
batch including the manager. A second pass used `--no-inherit` to
exclude background threads. These are misses per million calls.

| Configuration | L1 data load | Data TLB load |
|---|---:|---:|
| First, all threads | 118,046 | 991 |
| Warm Int8, all threads | 477,412 | 1,036 |
| First, reader | 130,787 | 995 |
| Warm Int8, reader | 126,977 | 1,039 |

First runs on one thread in both passes. Its L1 counts differed by
about 11% between passes. The smaller difference between the two
reader-only L1 counts does not establish a locality improvement.

Sampling and draining the ring added 0.24 ns per entry over atomic
dispatch in this replay. Both controllers took longer than the first
graph even though the trained AVX2 router itself took under
200 ns per window in isolation.

### Predicting the next phase

On the original training import trace at a nominal 400 million calls/s,
the
router predicted 2,523 of 2,571 next labels correctly. Repeating the
current label would get 2,389. The router anticipated 140 of 182 changes.
Mean absolute error in remaining duration was about 100,100 calls.

Before the stale-solve backoff change, we reused that import profile on two other
CPython batches from the same image, compiling an AST and transforming
data. Six replays of each batch triggered 12 drift solves, all too late.
The dwell gate rejected all 1,603 Novel predictions. The new batches had
no reference phase labels for measuring prediction accuracy.

### Live process checks

These separate experiments used [the original tracer](https://github.com/tpn/perfecthash/tree/5e0e612db5f886b6a0c7b71b04863b6ce4db0faf/examples/adaptive-phase-tracer)
before the check for repeated searches of the active subset. On Linux,
a launcher connected the reader to `__fentry__` in a CPython 3.12.15
shared library. The import batch took
102 ms with an uninstrumented interpreter, 134 ms with entry hooks
disabled, 262 ms with the first graph and 279 ms with warm Int8. Fitting
the profile and building the phase tables in the cold process raised
the Int8 time to 777 ms. These are medians across six fresh processes
per method in alternating order, including process startup and exit.

To isolate sampling during imports, we kept the same first graph, atomic
dispatch and thread-local counters. Adding the sampler and a drain thread
cost a median 0.806 ns per call inside the interpreter. We ran 64 pairs
in balanced order. Another 64 pairs with sampling off in both processes
had a median difference of 0.022 ns per call. All 1,315,904 samples
reached the drain thread.

Across imports, AST compilation and ETL, the drift controller started
14 builds in 18 runs. All 14 results were stale by completion. At the
default savings estimate, the dwell gate rejected all 743 Novel predictions
across 36 cold and warm runs. For short jobs, measure the cost of building
a table before counting on a faster lookup to pay for it.

In a short SQLite job on Linux, executing the SQL took 0.323 ms with
callbacks disabled, 0.786 ms with the first graph and 0.799 ms with
warm Int8. The warm setup alone cost 6.44 ms. These are medians from
eight alternating runs per method.

In the Windows DLL, both controllers switched three times and retained
all 4,934 samples. The drift solve finished after the hot set had changed
in each of six trials. The median time from setup through drain was
90.51 ms for the first graph, 104.76 ms for drift, 104.48 ms for warm
Int8 and 486.92 ms for cold Int8. These timings exclude process launch.

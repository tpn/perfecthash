# Batch RVA capture and rotating counter tables

How much time can a program save by moving instrumentation to another core?
This C++17 example separates three costs. It times counter updates on known
ordinals, repeats them with RawDog batch lookup, then compares inline counting
with a producer and a dedicated consumer during a memory-sensitive workload.
An optional CUDA executable compares sending complete histograms with sending
the RVAs themselves. Both paths count every event.

## Build and run

From the repository root, install the online SDK and build the standalone
consumer. The CPU path requires CMake 3.20+, threads and either ARM64 or
x86-64 with AVX2 or AVX-512F. This x86 requirement comes from the width-16
RawDog JIT even when the scatter implementation uses only SSE2.

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit -DPERFECTHASH_USE_CUDA=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build/sdk --target install --config Release --parallel 8

example=examples/batch-ring-nbuffer-gpu
cmake -S "$example" -B build/batch -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/install" -DBATCH_NBUF_ISA=BASE \
  -DBATCH_NBUF_ENABLE_CUDA=OFF
cmake --build build/batch --config Release --parallel 8
ctest --test-dir build/batch -C Release --output-on-failure
build/batch/batch_nbuffer --repeats 5 > cpu.csv
```

Select the scatter ISA **when configuring**. Use `BASE` for SSE2 or NEON,
`AVX2` for AVX2 with POPCNT, or `AVX512` on a processor supporting the
compiler's AVX-512 target including F, CD and VPOPCNTDQ. Only run a build
on a compatible host. The separate RawDog JIT uses auto ISA selection and
strict logical width 16. Each table construction checks scalar and batch
ordinals for every member.

Use a CUDA toolkit with CUB, the same major version as the SDK and at
least its minor version. Use a GPU of compute capability 8.0 or newer
as device zero. Set `CUDA_VISIBLE_DEVICES` to select it.
These commands use CMake 3.24+ for `native`. A numeric target also works.
With a CUDA SDK the example checks for a CUDA
compiler by default. Either `-DBATCH_NBUF_ENABLE_CUDA=OFF` or
`-DENABLE_CUDA=OFF` in a fresh build selects CPU only.

```sh
cmake -S . -B build/sdk-cu -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit -DPERFECTHASH_USE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_INSTALL_PREFIX="$PWD/build/install-cu"
cmake --build build/sdk-cu --target install --config Release --parallel 8
cmake -S examples/batch-ring-nbuffer-gpu -B build/batch-cu \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/build/install-cu" \
  -DCMAKE_CUDA_ARCHITECTURES=native -DBATCH_NBUF_ENABLE_CUDA=ON
cmake --build build/batch-cu --config Release --parallel 8
ctest --test-dir build/batch-cu -C Release --output-on-failure
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99 \
  build/batch-cu/gpu_nbuffer --test
build/batch-cu/gpu_nbuffer --keys 262144 --epochs 16 --events 1048576 \
  --chunk 4096 --method scalar-unrolled > gpu.csv
```

Multi-config generators put executables under `Release`. On Windows use
an x64 developer shell and put the toolkit runtime DLLs on `PATH`.
The example copies the SDK DLLs beside the executables.

## Capture, lookup and handoff

* **Capture** in [ring.hpp](ring.hpp) uses one SPSC queue per producer.
  The hook body is `try_push(rva)`. A producer appends a 32-bit RVA, publishes
  a chunk with a release store and calls `flush()` at the end of a stream.
  The default four 1,024-entry slots use 16 KiB of payload. Only the reader
  releases a slot, after lookup or after its DMA event. The producer never
  reads the graph or histogram.
* **Aggregation** in [pipeline.hpp](pipeline.hpp) visits rings round-robin.
  One writer calls `PhOnlineJitIndex32Batch` into reusable scratch. A
  FastRange CHM graph maps sorted, distinct member RVAs to their original
  zero-based ordinals. RawDog entry points are unchecked. The replay reader
  validates membership before timing.
* **Rotation** finishes deferred updates before advancing the atomic bank
  index modulo B. This makes the old bank quiescent. An analyzer consumes
  retired banks in order, clears each one and publishes it for reuse.
  The active writer and up to B−1 retired banks can coexist. The lock-free
  queue operations report full or empty. The lossless callers retry when
  rings fill or all spare banks are busy. A stalled analyzer can therefore
  slow the application. There is no sampling or overwrite policy.
* Epochs use **consumed chunks** on CPU and **events** on GPU. Every epoch
  fits 32-bit counters. CPU runs also cap the complete population at
  `UINT32_MAX`. CPU totals sum corresponding ordinals across all banks.

### Six update strategies

| `--method` | Work inside one epoch |
| --- | --- |
| `scalar-unrolled` | Four independent statements per iteration, including repeated ordinals. |
| `simd-gather-scatter` | AVX-512CD chooses the first pending lane per key, gathers, increments, scatters and repeats. AVX2 gathers in hardware and corrects duplicate scalar stores. NEON and SSE2 use scalar loads and stores with vector increments. |
| `simd-conflict-dedup` | AVX-512CD unions predecessor masks to find final occurrences. Vector popcounts give multiplicities. Compressed unique lanes each make one scalar update. Narrow paths group equal lanes by SIMD comparison. |
| `multi-bank-simd-merge` | Lane modulo four selects an independent histogram. Stream a SIMD sum into the first histogram and clear the other three at epoch end. |
| `l1-radix-partition` | Stage 2,048 ordinals per bucket selected by `index >> 13`. Drain each full 8 KiB bucket into a 32 KiB counter slice, then flush tails at rotation. Cache residency depends on competing traffic and associativity. |
| `simd-sort-rle` | Bitonic four-lane sorting and merging, then adjacent SIMD equality tests to emit one ascending update per run. |

### CPU experiments

```sh
bench=build/batch/batch_nbuffer
# Choose two logical CPUs from the local topology on Linux or Windows.
"$bench" --producer 4 --consumer 26 --repeats 5 > matrix.csv
"$bench" --keys 262144 --events 4194304 --chunk 4096 --slots 2 \
  --banks 8 --epoch-chunks 256 --method multi-bank-simd-merge > walk.csv
# A capture directory produced by examples/function-trace-bench
"$bench" --trace run --repeats 3 > replay.csv
```

The default sweep uses 8,063, 31,016, 131,072 and 262,144 synthetic
16-byte-spaced RVAs. Each distribution has 1,048,576 events by default.
Uniform draws, Zipf exponents 1.1 and 1.4, and runs of 32 identical
draws share a fixed seed. Zipf rank equals ordinal, so the hottest counters
are adjacent. Scattered hot functions can have worse locality. Distributions
and shuffles may differ between C++ standard libraries.

A replay reads sorted little-endian
32-bit `image.keys` and packed `trace.bin` records (32-bit RVA followed by
16-bit window). It keeps capture order, ignores the window and uses the
entire file unless `--events` limits the prefix.

* `scatter` reads precomputed ordinals. `batch` includes lookup. Both rotate
  method order across trials, time all six methods, include periodic merge
  and flush costs, and exclude allocation, generating input and checking
  the full histogram against inline lookup. These single-consumer rows
  use one cumulative destination and exclude ring and analyzer costs.
  Each scatter-only trial starts with a fresh copy of the ordinal stream
  because sorting changes its input. This can warm the cache before timing.
* `inline` and `ring` alternate order after a warm-up at 262,144 keys or
  the requested single size. Each simulated entry follows four dependent
  links through a random 256 KiB cycle and calls the hook for one of up to
  2,000 randomly selected hot functions. Both runs check the final node and
  all counters. This is an application loop with explicit calls, without
  compiler trampoline overhead. `--method` selects the ring consumer only.
* `ns_per_event` includes any producer backpressure. `blocked_pushes` counts
  events that needed a retry. `drained_ns_per_event` includes the final drain
  and join for the application comparison. `thread_cycles_per_event` uses
  user-mode PMU cycles on Linux or `QueryThreadCycleTime` on Windows.
  `tsc_per_event` is elapsed x86 timestamp-counter ticks. Missing counters
  stay blank. These clocks have different meanings across platforms.
* The defaults are `--chunk 1024 --slots 4 --banks 4 --epoch-chunks 1024`.
  Select 1–8,192 events per chunk, 2–64 slots and 2–8 banks. An epoch
  ends at the selected number of chunks or the final partial chunk.
  Omit CPU IDs for scheduler placement, including on macOS.

### GPU experiments

Both modes in [gpu.cu](gpu.cu) sweep B = 2, 4 and 8. A producer streams
two phases of known RVAs through four pinned slots. Every fourth call is a
cold probe. Hot calls repeat in groups from a set of 16 that changes after
two epochs. A CUDA event orders the input stream before analytics on a
separate stream.

* **Host** aggregates with RawDog and the selected scatter, copies the
  quiescent pinned histogram with `cudaMemcpyAsync` and clears its mapped
  host allocation with `cudaMemsetAsync`. After two stable epochs
  (adjacent cosine ≥ 0.9), a cosine below 0.5 triggers one Chm02 rebuild.
  The analyzer passes the sorted top 16 RVAs to
  `PhOnlineJitSetBestGraphOptions32`, scores endpoint cache lines over 128
  draws and solves the whole image with `FASTRANGE | CUDA_SOLVE`. After
  compiling RawDog and checking every ordinal, a release store publishes
  an immutable table containing both scalar and batch entries. Aggregation
  takes one snapshot per epoch. Both generations live through thread join.
  The analyzer recycles the drift epoch's bank before rebuilding. With
  eight banks the writer can start epoch 10 before publication, but must
  wait for the analyzer to retire epoch 3 before starting epoch 11. This
  is why the run requires at least 12 epochs, numbered from zero.
* **PTX** uploads raw chunks directly to device staging. An epoch launch
  combines the `OMIT_KERNELS` function from `PhOnlineJitGetCudaPtxEx` with
  [a PTX histogram entry](gpu_ptx.hpp). A ballot handles a partial final
  warp. `match.any.sync` selects peers sharing an ordinal. Only their
  leader adds the group size to the active VRAM bank. No CPU lookup or
  counter increment occurs in the capture or aggregation loop.
* [GPU analytics](gpu_analytics.hpp) retains B histograms in VRAM,
  compares each new epoch against lags 1 through B−1 with zero prehistory,
  and computes total calls, L1 distance, cosine and Shannon entropy in bits.
  CUB sorts packed count/RVA pairs for exact top 16, breaking ties by
  smaller RVA. CPU references are prepared before capture.
* Wall throughput includes thread startup, retries, transfers, verification,
  any rebuild and drain. CUDA events time histogram upload or the PTX
  lookup-plus-histogram kernel, and separately time analytics including
  host clear when applicable and the small result download. Raw chunk DMA
  is outside the PTX kernel timer. Rebuild time includes solve, compile and
  ordinal checks. Compilation is also timed separately.

## Measured results

These are per-machine medians from one experiment. Each synthetic trial
processed 1,048,576 events with 1,024-entry chunks. The application used
four slots, four banks and scalar-unrolled updates on the consumer.
At 1,024 chunks per epoch each trial fills just one bank. The drain includes
one histogram merge. For multiple rotations try `--epoch-chunks 64`.
Only the producer and consumer were pinned. The analyzer yields while it
waits and can share a physical core with either thread, adding variance.
Check local topology before reusing the logical CPU selections below.

| Processor | Producer → consumer | System | Synthetic trials |
| --- | --- | --- | --- |
| AMD Ryzen Threadripper PRO 7975WX | 4 → 26, separate CCDs | Linux, GCC 13, AVX-512 | 11 |
| AMD Ryzen 9 7950X3D | 22 → 4, frequency CCD to 96 MiB L3 CCD | Windows, MSVC, AVX-512 | 5 |
| Intel Core i9-14900K | 4 → 22, P-core to E-core | Windows, MSVC, AVX2 | 11 |
| ARM Neoverse-V2 | 6 → 42, shared L3 | Linux on WSL2, GCC 13, NEON | 5 |

### Application time at 262,144 RVAs

Median ns/event. The ring column stops at the producer's final flush.
Blocked pushes are median counts per trial. The ring shortened the timed
producer loop on these machines, even with occasional full slots. This
uses an extra core and analyzer thread. The small differences on the
7950X3D in particular should be checked on the target application.

| Processor | Inline | Ring | Ring drained | Blocked pushes |
| --- | --- | --- | --- | --- |
| 7975WX | 15.72 | 13.22 | 13.40 | 0 |
| 7950X3D | 11.65 | 10.90 | 11.33 | 0 |
| i9-14900K | 12.54 | 11.31 | 11.62 | 6 |
| Neoverse-V2 | 20.76 | 13.96 | 14.10 | 1 |

### Repeated bank rotation

With `--epoch-chunks 64` each trial retires 16 histograms. The table
reports median **inline / ring / ring drained** in ns/event across five
trials per configuration. Use the same processor placements and add
`--keys 262144 --banks 2 --epoch-chunks 64` to the first
CPU command above, then repeat with four and eight banks.

| Processor | B = 2 | B = 4 | B = 8 |
| --- | --- | --- | --- |
| 7975WX | 15.85 / 13.17 / 13.22 | 15.78 / 13.19 / 13.25 | 15.79 / 13.16 / 13.27 |
| 7950X3D | 12.00 / 10.92 / 11.19 | 12.00 / 10.89 / 11.21 | 11.95 / 10.89 / 11.12 |
| i9-14900K | 12.54 / 11.67 / 11.90 | 12.32 / 11.50 / 11.74 | 12.48 / 12.17 / 12.42 |
| Neoverse-V2 | 17.99 / 13.45 / 13.60 | 19.16 / 13.58 / 13.68 | 20.53 / 14.02 / 14.22 |

The producer medians stayed below inline across this sweep. More banks
did not consistently improve throughput. On the i9-14900K with eight
banks, the drained time was within 1% of inline. Variation between
inline runs, especially on ARM64, limits comparisons across bank counts.

### Batch lookup and updates

Uniform inputs with scalar-unrolled updates, in ns/event across table sizes.

| Processor | 8,063 | 31,016 | 131,072 | 262,144 |
| --- | --- | --- | --- | --- |
| 7975WX | 1.01 | 1.28 | 1.76 | 1.95 |
| 7950X3D | 1.23 | 1.35 | 1.75 | 1.94 |
| i9-14900K | 2.32 | 2.46 | 2.77 | 3.00 |
| Neoverse-V2 | 1.25 | 1.73 | 4.25 | 6.60 |

All six methods in ns/event, including lookup. The four synthetic traces
here use 262,144 keys. The last two rows per processor use three full
replays. CPython startup and imports were captured on Windows with
8,063 keys and 23,967,878 entries. The DLL case uses 262,144 synthetic
Zipf events across four phases on 31,016 HologramWorld keys. The last column
converts the fastest median to millions of events per second.

| Processor | Trace | Scalar | Gather | Dedup | Banks | Radix | Sort | Best Mevents/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7975WX | uniform | 1.95 | 2.51 | 4.47 | 3.19 | 2.44 | 13.01 | 514 |
| 7975WX | zipf1.1 | 1.45 | 3.18 | 4.02 | 2.23 | 2.70 | 12.67 | 691 |
| 7975WX | zipf1.4 | 1.99 | 5.47 | 4.31 | 2.18 | 2.97 | 12.48 | 503 |
| 7975WX | burst | 2.31 | 13.68 | 4.57 | 3.06 | 2.72 | 12.31 | 433 |
| 7975WX | CPython | 1.10 | 3.95 | 3.67 | 1.04 | 2.37 | 11.87 | 963 |
| 7975WX | DLL | 0.97 | 2.04 | 3.66 | 1.36 | 2.28 | 11.74 | 1032 |
| 7950X3D | uniform | 1.94 | 2.57 | 3.94 | 1.96 | 2.59 | 10.65 | 515 |
| 7950X3D | zipf1.1 | 1.39 | 3.09 | 3.63 | 1.51 | 2.24 | 10.67 | 718 |
| 7950X3D | zipf1.4 | 1.05 | 4.19 | 3.31 | 1.05 | 2.54 | 8.74 | 954 |
| 7950X3D | burst | 1.09 | 10.99 | 3.09 | 1.58 | 2.24 | 7.54 | 918 |
| 7950X3D | CPython | 1.01 | 3.94 | 3.34 | 1.00 | 1.91 | 9.92 | 1001 |
| 7950X3D | DLL | 1.04 | 1.94 | 3.58 | 1.33 | 2.15 | 10.12 | 959 |
| i9-14900K | uniform | 3.00 | 4.03 | 7.52 | 4.37 | 3.68 | 19.00 | 333 |
| i9-14900K | zipf1.1 | 2.14 | 3.60 | 7.54 | 2.70 | 3.78 | 19.40 | 468 |
| i9-14900K | zipf1.4 | 2.16 | 3.07 | 6.32 | 2.24 | 4.01 | 18.36 | 462 |
| i9-14900K | burst | 3.04 | 3.53 | 1.80 | 4.28 | 4.13 | 18.30 | 555 |
| i9-14900K | CPython | 3.21 | 3.09 | 5.75 | 1.46 | 4.29 | 35.81 | 686 |
| i9-14900K | DLL | 1.64 | 2.86 | 5.91 | 1.78 | 2.91 | 17.93 | 611 |
| Neoverse-V2 | uniform | 6.60 | 7.05 | 9.06 | 7.96 | 6.54 | 18.93 | 153 |
| Neoverse-V2 | zipf1.1 | 2.83 | 3.69 | 6.14 | 2.99 | 3.87 | 13.00 | 353 |
| Neoverse-V2 | zipf1.4 | 1.85 | 2.56 | 6.03 | 2.04 | 4.15 | 11.65 | 539 |
| Neoverse-V2 | burst | 2.80 | 3.27 | 2.55 | 2.94 | 3.96 | 11.36 | 392 |
| Neoverse-V2 | CPython | 1.30 | 1.93 | 4.07 | 1.46 | 3.35 | 11.50 | 771 |
| Neoverse-V2 | DLL | 1.36 | 1.63 | 4.04 | 1.64 | 2.65 | 11.71 | 736 |

### Updates alone

Each cell gives ns / thread cycles per event, without lookup, at 262,144
keys. The Gather column uses AVX-512 hardware scatter only on the AMD
systems. The E-core uses AVX2 gather and scalar stores. NEON has software
gather and scatter. Wall and cycle medians are independent.

| Processor | Trace | Scalar | Gather | Dedup | Banks |
| --- | --- | --- | --- | --- | --- |
| 7975WX | uniform | 0.73 / 3.23 | 1.11 / 4.92 | 3.12 / 13.90 | 2.09 / 9.29 |
| 7975WX | burst | 0.65 / 2.86 | 11.12 / 49.67 | 2.76 / 12.34 | 1.83 / 8.18 |
| 7950X3D | uniform | 0.74 / 2.97 | 0.94 / 3.94 | 2.88 / 12.09 | 1.05 / 4.42 |
| 7950X3D | burst | 0.42 / 1.77 | 10.31 / 43.24 | 2.35 / 9.87 | 0.87 / 3.66 |
| i9-14900K | uniform | 1.67 / 4.90 | 1.80 / 5.67 | 4.80 / 14.67 | 2.09 / 6.65 |
| i9-14900K | burst | 0.69 / 1.93 | 1.63 / 5.09 | 0.44 / 1.41 | 2.02 / 6.28 |
| Neoverse-V2 | uniform | 1.11 / 3.56 | 2.07 / 6.77 | 4.05 / 13.22 | 2.31 / 7.59 |
| Neoverse-V2 | burst | 1.42 / 4.58 | 1.89 / 6.25 | 1.22 / 4.00 | 1.49 / 4.88 |

Identical bursts make the AVX-512 scatter loop serialize duplicate lanes.
Coalescing avoids those extra gathers and scatters, but its instruction
cost still matters. The E-core and Neoverse-V2 both benefited from
equality grouping on bursts. No one method won across distributions.
CPU frequency, preemption and other workloads varied during these runs.
The E-core and Threadripper synthetic sweeps were repeated with 11 trials
after substantial scheduling variance in the initial five.

### CUDA

Five runs per card at 262,144 keys, 16 epochs of 1,048,576 calls, 4,096
RVAs per chunk, scalar-unrolled host updates. M/s is millions of events
per second through the whole pipeline. Kernel G/s is billions of events
per second in the PTX kernel alone. The first host case in each process
uses two banks and includes cold solver costs. The two modes do different
work. Only the host path rebuilds the graph.

| Card | B | Host M/s | PTX M/s | H2D µs | Kernel G/s | Rebuild ms | Compile µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RTX 5080 | 2 | 176 | 178 | 47.3 | 28.12 | 45.9 | 78.2 |
| RTX 5080 | 4 | 187 | 337 | 49.9 | 27.38 | 17.3 | 84.0 |
| RTX 5080 | 8 | 137 | 168 | 51.6 | 24.64 | 19.9 | 84.2 |
| RTX 4090 | 2 | 194 | 241 | 48.1 | 8.05 | 48.7 | 54.8 |
| RTX 4090 | 4 | 264 | 241 | 49.6 | 7.31 | 33.7 | 62.9 |
| RTX 4090 | 8 | 284 | 240 | 51.6 | 7.37 | 35.3 | 54.5 |
| RTX 5090 | 2 | 190 | 231 | 42.6 | 21.90 | 46.5 | 57.5 |
| RTX 5090 | 4 | 243 | 232 | 45.0 | 22.13 | 34.3 | 60.2 |
| RTX 5090 | 8 | 280 | 205 | 45.7 | 8.44 | 34.7 | 60.8 |

The combined lookup and counting kernel ran below 60 billion events/s.
Its rate alone cannot predict the speed of the pipeline. Chunk uploads,
synchronization and the cost of retaining more history matter. These runs
used CUDA 13.5 on the RTX 5080 and RTX 5090, and 12.6 on the RTX 4090.

## Checks

* `ring_nbuffer_tests` exercises deferred release, every bank count from
  two to eight, distinct ordered epochs with a partial tail, and 16 or 32
  producers feeding one writer with each method and B = 2, 4, 8.
* `batch_scatter_parity_tests` checks all 65,536 binary duplicate masks
  for 16 lanes, arbitrary tails, bucket flushes and unsigned wraparound.
  `batch_nbuffer_smoke` compares each measured histogram with inline lookup.
  `batch_nbuffer_replay` covers packed records, prefix limits and rejection
  of truncated records and nonmember RVAs.
* `gpu_nbuffer_tests` checks every histogram bin, exact top 16 and integer
  metrics, floating-point metrics within 1e-8, publication and reuse.
  Two sizes exercise partial warps and both Assigned widths. The test
  returns skip code 77 for no visible device, an insufficient driver or
  device zero below compute capability 8.0. The driver library must be
  installed for the executable to load.
* CPU CTest passed with GCC and Clang on x86-64 and ARM64 and with MSVC
  on x64. Linux x86-64 also passed ASan + UBSan and separate TSan runs on
  the example linked to a Release SDK. For sanitizer builds use a fresh
  build directory and add `-DCMAKE_CXX_FLAGS="-g -fsanitize=address,undefined"`
  or `-DCMAKE_CXX_FLAGS="-g -fsanitize=thread"`. To avoid an address mapping
  conflict with GCC 14 TSan on Linux, this run used `-no-pie` and
  `setarch x86_64 -R ctest --test-dir build/tsan --output-on-failure`.
  The Clang function-type check cannot read compiler metadata ahead of a
  JIT page, so only that check on the generated call is excluded.
* GPU CTest passed on all three cards. RTX 5080 memcheck reported zero
  errors and leaks using Compute Sanitizer from CUDA 13.1 and also from
  13.5 with `--report-api-errors explicit`. With extended API reporting,
  13.3 and 13.5 counted three fabric handle warnings from the SDK's Chm02
  occupancy query as errors.

# Can one table cover a large Windows engine?

Yes for these images with CompactPilot. With Downsize64 the answer
depended on placement. **The same 869,657 entries across 25 DLLs needed
a 29-bit projection when packed. The spread-out layout was rejected.**
For sampling, even a fast entry lookup leaves the cost of finding the
containing unwind range. The [containment study](#containing-unwind-ranges)
measures that step for sampled PCs and call-site returns.

## Domains

Two local Unreal Engine 5.8.2 builds, Windows x64, MSVC Release, CUDA
13.5. Each installation had 491 matching editor DLLs. The three largest
had 162,723, 94,697 and 76,667 unwind starts. The top 25 also supplied
77,943 executable export RVAs. These images reported no Guard CF entries.
As a positive control, a system DLL supplied 1,536 GFIDS entries on
each machine. The counts describe metadata, not distinct source functions.

We ranked by decreasing file size, then name, extracted whole images
with the default seed and varied layout. The two builds differed slightly
in some counts. Critical bits describe an order-preserving projection,
not general information entropy. Success was tested with the actual
64-bit SDK creation call.

| Images | Entries | Wide critical bits | Packed bitmap bits |
| --- | ---: | ---: | ---: |
| Ranks 7–26 | 422,152 | 34 | 28 |
| Top 20 | 793,669 | 34 | 29 |
| Top 25 | 869,657 | 38 | 29 |
| Top 50 | 1,147,606 | 37 | 29 |
| Top 200 | 1,621,734–1,621,735 | 43 | 30 |

All five wide layouts declined Downsize64. All packed layouts passed.
A packaged executable at its preferred base had 1,134,694 or 1,134,016
starts and used a 31-bit bitmap. The ranges above are observations for
these images and one seed. DLL count alone is a poor predictor.

## Lookup cost

Median ns per entry, **scalar / batch**, five timed shuffled full-domain
passes after validation. We reset the output slots before starting each
timer. Fixed row order, L1 preset, large pages requested, no subset in
this table. The whole-array batch includes module grouping
or the pilot inverse permutation as applicable. The smaller batches used
for frame counting have different costs. The lookup pass uses default OS
placement before pinning the frame consumer.

| CPU and layout | Two searches | Flat VA | RVA32 | Downsize64 | CompactPilot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Core i9-14900K, wide 25 | 69.05 / 73.93 | 70.80 / 67.05 | 55.52 / 11.73 | declined | 24.30 / 6.80 |
| Core i9-14900K, packed 25 | 68.11 / 67.56 | 71.79 / 75.87 | 56.72 / 11.10 | 23.74 / 6.05 | 25.18 / 6.00 |
| Core i9-14900K, packaged | 67.53 / 69.76 | 83.73 / 82.39 | 17.10 / 6.71 | 26.13 / 6.75 | 29.50 / 6.70 |
| Threadripper PRO 7975WX, wide 25 | 42.54 / 41.91 | 37.31 / 36.51 | 28.44 / 6.13 | declined | 11.60 / 2.23 |
| Threadripper PRO 7975WX, packed 25 | 43.57 / 42.60 | 36.99 / 38.34 | 28.93 / 5.94 | 10.11 / 2.83 | 11.50 / 2.25 |
| Threadripper PRO 7975WX, packaged | 45.70 / 45.02 | 42.35 / 43.03 | 10.54 / 2.51 | 12.57 / 3.33 | 12.50 / 2.66 |

On the 7975WX packed 25 case, flat keys took 6.63 MiB. The RVA32
tables plus dispatch arrays took 11.14 MiB, unified CHM 9.51 MiB,
and CompactPilot 0.28 MiB plus 3.32 MiB to restore ordinals. One
32-bit counter bank added 3.32 MiB per route. These payloads exclude
the common input, staging and verification storage. MSVC emitted
`cmovbe` for both predecessor loops. The hash rows used RawDog and
the pilot rows reported D32.

## Live windows and exact calls

We launched a short, headless, unattended editor commandlet from
disposable runtime copies. Both machines completed both measured launches
with exit code zero. The first pass captured actual ASLR bases for 332
matching images. Replay used four banks, 11 producers, L2, large pages
requested and up to 512 in-sample hot probes. Each available route
produced the same bins. A second run piped samples into CompactPilot
using two banks and the first run's layout. Both used bursts of eight
process snapshots between module walks.

| CPU / GPU | Loaded entries | Replay resolved / gaps | Stream resolved / gaps | Stream bins | Median H2D / GPU µs | Chm02 updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Core i9-14900K / RTX 5090 | 1,437,717 | 1,356 / 94 | 534 / 53 | 109 | 185.95 / 254.08 | 2 |
| Threadripper PRO 7975WX / RTX 5070 | 1,437,720 | 1,175 / 50 | 937 / 49 | 134 | 156.93 / 474.83 | 3 |

With the actual load maps, Downsize64 declined both VA sets (35 and
37 critical bits in table order). The 6,388 occupied 64 KiB pages fit a
31-bit dispatch bitmap on both. On the full shuffled entry sets, median
batch lookup took 26.82 and 15.15 ns with per-image RVA32 tables, versus
7.23 and 3.58 ns with CompactPilot. These times exclude sample resolution.

Here the copy and analysis visit over a million counters for a handful
of samples per bin. The largest positive deviations from the EMA were
16.0 and 17.9 samples respectively. Cosine fell below 0.5 between
nonempty bins 60 and 53 times. Sparse samples alone provide weak evidence
of a hitch. We cannot assign those changes to garbage collection or
infer gameplay latency from commandlet startup.

The two-DLL MSVC control invoked 2,048 distinct instrumented leaves.
Each available route verified 1,064,960 events over 65 ticks at a target
60 Hz. With CompactPilot the producer loops took 92.18 and 38.97 ns per
event respectively, including leaf dispatch and instrumentation. These
measurements do **not** establish sub-nanosecond hook overhead.

After updating sampler timeouts and producer cancellation, we repeated
the stream and hook tests. The two streams resolved 603 and 1,055
samples with median GPU analysis times of 231.25 and 484.48 µs. The
hook producer loops took 72.33 and 49.31 ns per event. The short runs
show considerable variability.

## Moving the frame consumer

CompactPilot, four banks, 11 producers, 16,384 events per tick, 66 ticks
at a target 60 Hz, GPU analysis and Chm02 enabled. CPU utilization was
below 15% at the start of each run. Each number is a run's mean drain
time in microseconds. AB then BA reverses order. AA repeats placement A.
We repeated the series after changing producer cancellation to avoid
throwing across the hook bridge.

| Processor and data | A / B | AB | BA | AA |
| --- | --- | ---: | ---: | ---: |
| Core i9-14900K, packed 25, RTX 5090 | P / E | 289 / 869 | 823 / 309 | 303 / 283 |
| Core i9-14900K, repeat | P / E | 330 / 759 | 1,021 / 360 | 359 / 363 |
| Ryzen 9 7950X3D, synthetic packed 50, RTX 4090 | 32 / 96 MiB L3 | 165 / 162 | 173 / 164 | 160 / 160 |
| Ryzen 9 7950X3D, repeat | 32 / 96 MiB L3 | 179 / 146 | 167 / 171 | 166 / 165 |

In the first pair, the Core i9 processed 56.78 and 18.86 million events
per second of drain time. The Ryzen 9 processed 99.47 and 101.18 million.
These rates exclude frame pacing and the GPU work after publication.

The E-core spared a performance logical processor but took longer to
drain. For 131,072 synthetic entries the two CCD comparisons disagreed
on direction in the initial series. Both repeats favored the larger
cache, by 33 and 4 µs. Affinity also changes producer eligibility.
These short placement trials cannot isolate the effect of V-Cache.

Both controls detected the synthetic phase boundaries at ticks 17, 33
and 50 and the recovery at 51. The injected burst at tick 50 produced
a peak deviation of about 5,462 events. Each run published two subset
tables. Mean drain time alone misses scheduling tails and checking costs.
The first Intel AB runs finished 11 and 21 ticks late respectively,
including CPU verification. Neither placement guarantees a frame budget.

## Containing unwind ranges

On the Windows 11 Threadripper PRO 7975WX, the 600-DLL test took **148.70 ns**
per arbitrary PC with a NULL history, **70.80 ns** by flat binary search
and **18.25 ns** with a scalar block lookup and AVX2 leaf. For known
returns the call-site index took **8.89 ns** scalar or **2.87 ns** batched.
For arbitrary samples, probing that index first cost an extra 10.32 ns
per scalar query over going straight to the block index.

### What was timed

[Reproduction commands](README.md#find-a-containing-unwind-record).
Release builds, default OS scheduling, fixed row order, one warm-up and
five timed passes per method. Numbers are medians in ns per lookup unless
marked per decision. Timing includes output stores and ordinal resolution.
The Windows rows include converting the returned pointer to an ordinal
using the image-base map for DLLs or a contiguous entry array for slabs.
NULL and history both call `ntdll!RtlLookupFunctionEntry`. Each worker
starts each history pass with a zeroed table and reuses it throughout.
The benchmark does not control how Windows consults that table.

Each test image has 128 unwind records and 128 indexed returns. The
600-image runs therefore have 76,800 records. Windows loads compiler-built
copies with distinct names and bases. Linux and macOS simulate scattered
images with different code lengths and gaps. Compare methods **within**
a row. The test domains are separate from the engine captures above.
No engine binaries or application traces are needed. The study measures
lookup only, excluding construction, registration, verification, context
capture and stack walking.

* Linux x86-64 uses a Threadripper PRO 7975WX with GCC 13 or Clang 18.
  macOS 15 uses an Apple M1, Clang 21 SDK and AppleClang 17 consumer.
* Windows 11 uses MSVC 19.52 on a Threadripper PRO 7975WX, Core i9-14900K,
  Ryzen 9 7950X3D and 72-core Arm Neoverse V2. The latter runs native ARM64.
* A dash means the method or instruction set is unavailable. Every timed
  pass matched the ordinal oracle. None of the return-only queries needed
  the block fallback. This measures coverage of a known set of call sites.
  Coverage on real stack frames depends on which sites can be identified.

### Interior PCs in 600 images

131,072 queries, one worker. The last three columns give **scalar / batch**.
Return + fallback first checks the exact VA tag. Only 7,711 of the
Windows x64 interior probes and 6,524 on Windows ARM64 matched that tag.
The block index handles the rest, including multi-block functions.

| Platform | Two-level | Flat | NULL | History | Return + fallback | SSE2 | AVX2 or NEON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux GCC | 73.58 | 75.82 | — | — | 32.67 / 23.25 | 23.15 / 11.07 | 21.27 / 9.57 |
| Linux Clang | 45.04 | 43.64 | — | — | 33.33 / 22.81 | 20.79 / 10.01 | 21.03 / 8.91 |
| macOS M1 | 40.91 | 46.40 | — | — | 32.90 / 19.81 | — | 16.57 / 8.14 |
| 7975WX | 68.21 | 70.80 | 148.70 | 151.00 | 28.57 / 18.26 | 18.93 / 8.82 | 18.25 / 8.19 |
| 14900K | 102.86 | 98.87 | 188.42 | 178.40 | 43.80 / 27.84 | 28.20 / 13.14 | 22.97 / 16.70 |
| 7950X3D | 69.64 | 64.93 | 137.09 | 130.41 | 27.19 / 17.08 | 17.01 / 8.25 | 16.57 / 7.53 |
| Neoverse V2 | 100.49 | 126.05 | 157.71 | 157.42 | 91.35 / 47.58 | — | 48.41 / 19.15 |

### Does lookup cost jump above 512 DLLs?

Each cell gives **NULL / history / block** scalar ns per interior PC,
with AVX2 on x64 and NEON on ARM64. Counts refer to additional test DLLs.
Other modules are already present in the process.

| CPU | 25 | 50 | 128 | 332 | 600 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7975WX | 50.51 / 51.81 / 11.25 | 57.69 / 57.79 / 11.54 | 60.92 / 61.19 / 12.37 | 72.36 / 73.41 / 14.76 | 148.70 / 151.00 / 18.25 |
| 14900K | 77.46 / 76.33 / 19.33 | 83.47 / 84.24 / 19.05 | 89.58 / 90.02 / 21.54 | 110.50 / 111.18 / 23.39 | 188.42 / 178.40 / 22.97 |
| 7950X3D | 57.28 / 55.45 / 14.43 | 61.03 / 72.86 / 20.46 | 97.01 / 81.38 / 23.95 | 69.36 / 69.09 / 13.52 | 137.09 / 130.41 / 16.57 |
| Neoverse V2 | 63.11 / 63.29 / 16.93 | 69.28 / 69.19 / 18.03 | 71.45 / 71.45 / 20.19 | 86.48 / 86.71 / 29.74 | 157.71 / 157.42 / 48.41 |

Additional runs around 512 copies, with the 600-copy result repeated
for comparison.

| CPU | 480 | 512 | 513 | 600 |
| --- | ---: | ---: | ---: | ---: |
| 7975WX | 79.18 / 79.58 / 17.51 | 97.49 / 101.75 / 17.17 | 93.99 / 97.03 / 17.49 | 148.70 / 151.00 / 18.25 |
| 14900K | 129.31 / 124.97 / 29.97 | 132.44 / 133.22 / 34.85 | 127.14 / 134.33 / 40.59 | 188.42 / 178.40 / 22.97 |
| 7950X3D | 75.06 / 75.23 / 14.94 | 82.99 / 84.80 / 15.23 | 82.94 / 85.08 / 14.89 | 137.09 / 130.41 / 16.57 |
| Neoverse V2 | 101.57 / 101.67 / 41.75 | 111.83 / 110.54 / 43.68 | 108.85 / 111.40 / 43.35 | 157.71 / 157.42 / 48.41 |

Native NULL times rose on all four CPUs between 332 and 600. The
512-to-513 step alone shows no consistent penalty. The block lookup
does the same directory probe on both sides of 512. Its working set
still grows. The 14900K timings near 512 were especially variable.
These runs cannot identify an internal loader threshold or isolate
cache effects.

### Return addresses in 600 images

The shuffled pass visits all 76,800 direct return sites. The Zipf pass
samples 131,072 returns with replacement. Pilot cells give **scalar /
batch** and include the tag check. The benefit depends on the query
mix, as the interior results above show.

| Platform | Shuffle NULL | Shuffle history | Shuffle pilot | Zipf NULL | Zipf history | Zipf pilot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux GCC | — | — | 9.97 / 3.06 | — | — | 8.69 / 2.77 |
| Linux Clang | — | — | 10.45 / 2.87 | — | — | 10.19 / 2.71 |
| macOS M1 | — | — | 9.62 / 4.41 | — | — | 9.09 / 4.14 |
| 7975WX | 149.27 | 150.48 | 8.89 / 2.87 | 121.50 | 121.22 | 8.31 / 2.75 |
| 14900K | 243.03 | 172.81 | 11.28 / 5.30 | 144.97 | 150.14 | 13.92 / 6.40 |
| 7950X3D | 134.47 | 132.59 | 8.16 / 2.65 | 108.33 | 109.00 | 7.27 / 2.61 |
| Neoverse V2 | 156.30 | 158.70 | 20.64 / 6.23 | 118.83 | 118.36 | 13.01 / 5.58 |

### Hotpatch pre-pads in 600 images

The first three columns time **one decision** given an image and entry.
The scan can issue up to 16 native calls. The boundary method hashes the
start once and checks the predecessor. The test DLL layout here has
enough padding to exhaust the scan and reject the patch. The synthetic
and slab controls also include short accepted pads. Bytes are modeled
as x64 padding on every CPU, including ARM64.

The last three columns time **one PC** in a stream of 16 backward gap
misses followed by the preceding function's final byte. PC block gives
**scalar / batch** with AVX2 or NEON. That final hit is a separate
query outside the decision's 16-probe budget.

| Platform | Scan NULL | Scan history | Boundary | PC NULL | PC history | PC block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux GCC | — | — | 12.39 | — | — | 10.51 / 5.46 |
| Linux Clang | — | — | 13.68 | — | — | 10.49 / 4.97 |
| macOS M1 | — | — | 13.92 | — | — | 14.47 / 6.08 |
| 7975WX | 1502.37 | 1325.11 | 6.11 | 72.07 | 83.16 | 10.64 / 5.00 |
| 14900K | 1460.05 | 1425.06 | 6.05 | 75.93 | 78.98 | 15.45 / 9.68 |
| 7950X3D | 1217.15 | 1224.32 | 5.65 | 67.05 | 67.08 | 8.71 / 4.07 |
| Neoverse V2 | 1133.22 | 1136.05 | 13.55 | 62.84 | 62.60 | 15.29 / 6.67 |

### Dynamic 64 KiB slabs

Each cell gives **1 worker / 32 workers**. All workers together query
524,288 interior PCs, split into disjoint chunks. Time runs from first
worker start to last finish, divided by the total query count. This is
reciprocal aggregate throughput. Individual requests need not complete
in the displayed time. Thread creation and joining are excluded.
Windows registers one table per committed slab. Linux and macOS run the
same sizes against synthetic layouts without OS registration.

| Platform | Slabs | Two-level | Flat | NULL | History | Slab scalar | Slab batch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux GCC | 166 | 61.70 / 5.03 | 59.98 / 4.59 | — | — | 50.02 / 3.89 | 36.86 / 2.98 |
| Linux GCC | 2048 | 93.64 / 6.52 | 112.88 / 11.16 | — | — | 67.10 / 8.11 | 47.80 / 4.08 |
| Linux Clang | 166 | 36.24 / 3.64 | 33.30 / 3.24 | — | — | 26.28 / 3.00 | 16.40 / 3.06 |
| Linux Clang | 2048 | 56.33 / 6.53 | 99.53 / 8.86 | — | — | 41.25 / 5.48 | 28.70 / 4.22 |
| macOS M1 | 166 | 35.68 / 7.73 | 41.97 / 8.14 | — | — | 27.06 / 6.19 | 15.53 / 3.67 |
| macOS M1 | 2048 | 47.40 / 9.99 | 60.61 / 14.09 | — | — | 34.38 / 7.93 | 21.26 / 4.91 |
| 7975WX | 166 | 57.33 / 2.82 | 53.40 / 2.97 | 62.99 / 47.01 | 63.35 / 45.90 | 42.64 / 2.37 | 32.36 / 2.28 |
| 7975WX | 2048 | 84.08 / 4.06 | 101.89 / 4.85 | 100.02 / 46.26 | 100.40 / 46.95 | 55.22 / 3.13 | 41.33 / 2.58 |
| 14900K | 166 | 94.02 / 6.24 | 83.04 / 5.72 | 100.51 / 118.40 | 96.03 / 121.44 | 66.08 / 4.34 | 55.06 / 3.57 |
| 14900K | 2048 | 125.28 / 10.64 | 132.03 / 11.35 | 150.27 / 105.80 | 144.26 / 105.79 | 74.19 / 5.09 | 68.88 / 4.02 |
| 7950X3D | 166 | 56.17 / 4.14 | 51.96 / 3.85 | 59.88 / 69.77 | 60.87 / 65.43 | 41.23 / 2.12 | 31.81 / 1.52 |
| 7950X3D | 2048 | 81.11 / 5.79 | 96.54 / 6.83 | 94.11 / 70.88 | 95.02 / 68.82 | 52.85 / 4.12 | 39.18 / 3.13 |
| Neoverse V2 | 166 | 81.02 / 2.69 | 77.25 / 2.67 | 75.82 / 136.40 | 76.08 / 135.75 | 62.35 / 2.14 | 45.75 / 1.57 |
| Neoverse V2 | 2048 | 144.49 / 4.79 | 246.61 / 8.49 | 140.45 / 130.54 | 140.77 / 128.45 | 100.72 / 3.36 | 74.82 / 2.78 |

Windows worker sweep. Each cell gives **native NULL / scalar slab
dispatcher** for the indicated worker count.

| CPU | Slabs | 1 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7975WX | 166 | 62.99 / 42.64 | 41.34 / 5.88 | 45.47 / 3.62 | 47.01 / 2.37 |
| 7975WX | 512 | 72.08 / 45.47 | 43.61 / 6.35 | 42.20 / 3.42 | 41.83 / 2.93 |
| 7975WX | 1024 | 85.33 / 50.15 | 44.68 / 6.87 | 44.20 / 3.91 | 42.43 / 2.44 |
| 7975WX | 2048 | 100.02 / 55.22 | 46.02 / 7.57 | 43.79 / 4.51 | 46.26 / 3.13 |
| 14900K | 166 | 100.51 / 66.08 | 101.04 / 8.00 | 115.57 / 4.52 | 118.40 / 4.34 |
| 14900K | 512 | 111.54 / 70.07 | 89.64 / 9.00 | 92.38 / 7.48 | 97.23 / 4.45 |
| 14900K | 1024 | 132.34 / 70.15 | 102.67 / 8.81 | 106.78 / 7.61 | 108.05 / 4.61 |
| 14900K | 2048 | 150.27 / 74.19 | 103.58 / 9.10 | 105.53 / 7.69 | 105.80 / 5.09 |
| 7950X3D | 166 | 59.88 / 41.23 | 51.63 / 5.93 | 69.28 / 3.26 | 69.77 / 2.12 |
| 7950X3D | 512 | 68.38 / 43.41 | 52.69 / 5.95 | 63.61 / 3.48 | 66.40 / 2.20 |
| 7950X3D | 1024 | 80.43 / 47.67 | 54.73 / 6.79 | 78.94 / 3.99 | 79.36 / 2.89 |
| 7950X3D | 2048 | 94.11 / 52.85 | 56.23 / 7.67 | 70.50 / 4.33 | 70.88 / 4.12 |
| Neoverse V2 | 166 | 75.82 / 62.35 | 138.26 / 7.97 | 135.49 / 4.04 | 136.40 / 2.14 |
| Neoverse V2 | 512 | 87.14 / 69.64 | 133.05 / 8.82 | 135.27 / 4.45 | 136.08 / 2.35 |
| Neoverse V2 | 1024 | 107.51 / 82.64 | 134.15 / 10.76 | 139.23 / 5.35 | 135.06 / 2.77 |
| Neoverse V2 | 2048 | 140.45 / 100.72 | 130.58 / 13.07 | 132.32 / 6.54 | 130.54 / 3.36 |

At 2,048 slabs the scalar dispatcher gained about 17.6× throughput on
the 7975WX and 30.0× on Neoverse V2 at 32 workers. The corresponding
native NULL gains were 2.2× and 1.1×. The hash path has no OS table
lock on reads. These are end-to-end lookup timings without internal
lock instrumentation. Scheduling, cache contention and memory traffic
can also affect scaling. No concurrent table updates were measured.

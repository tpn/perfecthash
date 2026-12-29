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

On the Windows 11 Threadripper PRO 7975WX, the 600-DLL test took **152.63 ns**
per arbitrary PC with a NULL history, **67.91 ns** by flat binary search
and **17.91 ns** with a scalar block lookup and AVX2 leaf. For known
returns the call-site index took **8.85 ns** scalar or **2.75 ns** batched.
For arbitrary samples, probing that index first cost an extra 11.27 ns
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
| Linux GCC | 77.51 | 82.42 | — | — | 45.14 / 24.62 | 23.27 / 10.68 | 22.00 / 9.92 |
| Linux Clang | 46.90 | 44.18 | — | — | 35.39 / 22.80 | 21.35 / 10.36 | 21.13 / 9.44 |
| macOS M1 | 42.08 | 43.43 | — | — | 28.99 / 19.48 | — | 16.27 / 7.99 |
| 7975WX | 67.92 | 67.91 | 152.63 | 149.09 | 29.18 / 18.87 | 18.62 / 8.96 | 17.91 / 7.82 |
| 14900K | 106.74 | 95.09 | 184.65 | 180.80 | 45.01 / 30.65 | 23.99 / 12.37 | 23.68 / 11.61 |
| 7950X3D | 66.29 | 65.02 | 124.95 | 126.53 | 26.75 / 17.16 | 17.36 / 8.33 | 16.77 / 7.50 |
| Neoverse V2 | 95.35 | 118.53 | 158.82 | 159.06 | 90.88 / 47.75 | — | 48.82 / 19.23 |

### Does lookup cost jump above 512 DLLs?

Each cell gives **NULL / history / block** scalar ns per interior PC,
with AVX2 on x64 and NEON on ARM64. Counts refer to additional test DLLs.
Other modules are already present in the process.

| CPU | 25 | 50 | 128 | 332 | 600 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7975WX | 51.19 / 51.78 / 11.34 | 57.40 / 57.76 / 12.16 | 62.04 / 61.52 / 12.46 | 74.34 / 73.79 / 14.83 | 152.63 / 149.09 / 17.91 |
| 14900K | 79.15 / 79.83 / 18.94 | 109.60 / 88.30 / 19.20 | 91.71 / 96.43 / 24.49 | 116.61 / 112.16 / 23.25 | 184.65 / 180.80 / 23.68 |
| 7950X3D | 49.38 / 49.96 / 9.88 | 53.92 / 54.53 / 10.12 | 58.05 / 58.50 / 10.98 | 67.85 / 68.27 / 13.69 | 124.95 / 126.53 / 16.77 |
| Neoverse V2 | 61.77 / 61.40 / 16.86 | 65.99 / 66.22 / 17.82 | 72.09 / 71.79 / 20.22 | 87.83 / 87.28 / 31.33 | 158.82 / 159.06 / 48.82 |

Runs around 512 copies, with the 600-copy result repeated
for comparison.

| CPU | 480 | 512 | 513 | 600 |
| --- | ---: | ---: | ---: | ---: |
| 7975WX | 78.61 / 79.86 / 16.89 | 96.54 / 96.80 / 17.51 | 93.79 / 94.18 / 17.20 | 152.63 / 149.09 / 17.91 |
| 14900K | 123.82 / 128.03 / 25.74 | 129.77 / 126.84 / 26.10 | 133.33 / 129.66 / 22.97 | 184.65 / 180.80 / 23.68 |
| 7950X3D | 76.15 / 77.25 / 14.81 | 87.06 / 87.99 / 15.19 | 84.32 / 85.43 / 15.10 | 124.95 / 126.53 / 16.77 |
| Neoverse V2 | 100.75 / 101.10 / 40.23 | 110.81 / 111.00 / 41.87 | 118.53 / 118.94 / 43.50 | 158.82 / 159.06 / 48.82 |

Native NULL times rose on all four CPUs between 332 and 600. The
512-to-513 step alone shows no consistent penalty. The block lookup
does the same directory probe on both sides of 512. Its working set
still grows.
These runs cannot identify an internal loader threshold or isolate
cache effects.

### Return addresses in 600 images

The shuffled pass visits all 76,800 direct return sites. The Zipf pass
samples 131,072 returns with replacement. Pilot cells give **scalar /
batch** and include the tag check. The benefit depends on the query
mix, as the interior results above show.

| Platform | Shuffle NULL | Shuffle history | Shuffle pilot | Zipf NULL | Zipf history | Zipf pilot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux GCC | — | — | 10.71 / 3.24 | — | — | 9.05 / 2.92 |
| Linux Clang | — | — | 10.62 / 2.91 | — | — | 10.66 / 3.02 |
| macOS M1 | — | — | 9.54 / 4.34 | — | — | 8.97 / 4.06 |
| 7975WX | 149.48 | 150.79 | 8.85 / 2.75 | 125.33 | 124.72 | 9.30 / 3.21 |
| 14900K | 187.80 | 189.52 | 11.28 / 5.33 | 131.57 | 136.28 | 11.20 / 6.16 |
| 7950X3D | 124.96 | 125.95 | 7.91 / 2.58 | 103.15 | 104.47 | 7.39 / 2.48 |
| Neoverse V2 | 159.42 | 160.35 | 19.73 / 6.04 | 120.54 | 122.50 | 14.11 / 6.65 |

### Hotpatch pre-pads in 600 images

The first three columns time **one decision** given an image and entry.
The scan can issue up to 16 native calls. The boundary method hashes the
start once and checks the predecessor. The test DLL layout here has
enough padding to exhaust the scan and reject the patch. The synthetic
and slab controls also include short accepted pads. The x64 DLL and
registered slab tests use bytes copied from the mappings before timing.
The ARM64 DLL run and portable simulations model x64 padding bytes.

The last three columns time **one PC** in a stream of 16 backward gap
misses followed by the preceding function's final byte. PC block gives
**scalar / batch** with AVX2 or NEON. That final hit is a separate
query outside the decision's 16-probe budget.

| Platform | Scan NULL | Scan history | Boundary | PC NULL | PC history | PC block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux GCC | — | — | 15.43 | — | — | 11.37 / 5.88 |
| Linux Clang | — | — | 14.16 | — | — | 11.13 / 5.52 |
| macOS M1 | — | — | 14.51 | — | — | 14.53 / 6.09 |
| 7975WX | 1306.80 | 1498.45 | 6.13 | 73.28 | 72.30 | 10.62 / 5.01 |
| 14900K | 1437.58 | 1429.68 | 6.54 | 71.53 | 71.82 | 15.28 / 9.30 |
| 7950X3D | 1156.03 | 1161.80 | 5.71 | 64.72 | 64.72 | 8.42 / 4.38 |
| Neoverse V2 | 1128.71 | 1127.22 | 11.68 | 63.10 | 63.00 | 15.18 / 6.56 |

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
| Linux GCC | 166 | 64.16 / 8.74 | 62.24 / 7.51 | — | — | 64.62 / 5.59 | 48.05 / 4.84 |
| Linux GCC | 2048 | 96.11 / 11.31 | 124.93 / 12.03 | — | — | 72.94 / 6.53 | 54.87 / 6.15 |
| Linux Clang | 166 | 39.16 / 4.91 | 34.97 / 6.91 | — | — | 28.73 / 4.56 | 17.17 / 3.21 |
| Linux Clang | 2048 | 59.67 / 8.40 | 124.13 / 9.32 | — | — | 46.32 / 5.66 | 30.32 / 4.90 |
| macOS M1 | 166 | 35.66 / 7.44 | 40.76 / 8.69 | — | — | 27.19 / 6.48 | 15.66 / 3.82 |
| macOS M1 | 2048 | 46.62 / 10.12 | 59.42 / 14.67 | — | — | 34.33 / 8.09 | 21.25 / 5.29 |
| 7975WX | 166 | 55.64 / 2.91 | 55.19 / 2.96 | 63.22 / 46.37 | 63.40 / 42.44 | 42.37 / 2.53 | 32.45 / 2.53 |
| 7975WX | 2048 | 82.80 / 4.13 | 102.74 / 4.76 | 99.83 / 41.75 | 100.23 / 43.17 | 55.62 / 2.63 | 42.50 / 2.62 |
| 14900K | 166 | 90.32 / 8.03 | 78.61 / 6.39 | 101.17 / 95.26 | 99.09 / 95.77 | 65.31 / 4.25 | 53.14 / 3.72 |
| 14900K | 2048 | 125.07 / 8.95 | 136.12 / 9.41 | 149.22 / 121.57 | 151.04 / 120.17 | 78.56 / 5.95 | 62.27 / 4.48 |
| 7950X3D | 166 | 54.82 / 4.14 | 53.51 / 4.19 | 60.83 / 72.77 | 60.95 / 70.81 | 41.97 / 3.20 | 32.77 / 2.63 |
| 7950X3D | 2048 | 80.95 / 5.96 | 101.36 / 7.09 | 96.04 / 67.47 | 95.76 / 66.23 | 52.72 / 4.24 | 40.31 / 2.94 |
| Neoverse V2 | 166 | 80.39 / 2.71 | 77.02 / 2.61 | 76.32 / 135.54 | 76.58 / 149.48 | 62.69 / 2.14 | 46.00 / 1.60 |
| Neoverse V2 | 2048 | 144.62 / 4.91 | 256.16 / 8.59 | 138.68 / 139.48 | 139.57 / 139.13 | 96.79 / 3.35 | 70.41 / 2.55 |

Windows worker sweep. Each cell gives **native NULL / scalar slab
dispatcher** for the indicated worker count.

| CPU | Slabs | 1 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7975WX | 166 | 63.22 / 42.37 | 39.57 / 5.81 | 49.71 / 4.11 | 46.37 / 2.53 |
| 7975WX | 512 | 74.99 / 45.85 | 44.21 / 6.99 | 48.10 / 4.31 | 43.35 / 2.49 |
| 7975WX | 1024 | 86.99 / 50.59 | 44.12 / 7.30 | 45.86 / 3.50 | 44.49 / 2.82 |
| 7975WX | 2048 | 99.83 / 55.62 | 43.21 / 8.29 | 49.17 / 4.71 | 41.75 / 2.63 |
| 14900K | 166 | 101.17 / 65.31 | 89.41 / 8.00 | 92.92 / 7.51 | 95.26 / 4.25 |
| 14900K | 512 | 120.61 / 71.66 | 92.99 / 9.04 | 103.31 / 7.44 | 107.25 / 4.91 |
| 14900K | 1024 | 129.63 / 72.84 | 98.62 / 9.61 | 105.61 / 6.16 | 115.19 / 5.09 |
| 14900K | 2048 | 149.22 / 78.56 | 106.95 / 9.47 | 117.86 / 7.70 | 121.57 / 5.95 |
| 7950X3D | 166 | 60.83 / 41.97 | 81.48 / 5.86 | 65.33 / 3.73 | 72.77 / 3.20 |
| 7950X3D | 512 | 71.52 / 44.17 | 70.73 / 6.54 | 60.58 / 3.78 | 67.70 / 3.37 |
| 7950X3D | 1024 | 82.14 / 49.30 | 68.00 / 7.04 | 67.61 / 4.91 | 71.93 / 4.23 |
| 7950X3D | 2048 | 96.04 / 52.72 | 60.54 / 7.26 | 67.41 / 4.31 | 67.47 / 4.24 |
| Neoverse V2 | 166 | 76.32 / 62.69 | 152.35 / 7.92 | 153.10 / 4.03 | 135.54 / 2.14 |
| Neoverse V2 | 512 | 90.72 / 68.30 | 137.20 / 8.81 | 138.82 / 4.47 | 136.94 / 2.58 |
| Neoverse V2 | 1024 | 108.90 / 85.33 | 162.67 / 10.82 | 135.28 / 5.64 | 135.53 / 3.08 |
| Neoverse V2 | 2048 | 138.68 / 96.79 | 138.89 / 12.69 | 172.28 / 6.42 | 139.48 / 3.35 |

At 2,048 slabs the scalar dispatcher gained about 21.1× throughput on
the 7975WX and 28.9× on Neoverse V2 at 32 workers. The corresponding
native NULL ratios were 2.39× and 0.99×. The hash path has no OS table
lock on reads. These are end-to-end lookup timings without internal
lock instrumentation. Scheduling, cache contention and memory traffic
can also affect scaling. No concurrent table updates were measured.

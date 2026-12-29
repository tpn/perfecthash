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

On the Windows 11 Threadripper PRO 7975WX, the 600-DLL test took **157.80 ns**
per arbitrary PC with a NULL history, **68.50 ns** by flat binary search
and **18.02 ns** with a scalar block lookup and AVX2 leaf. For known
returns the call-site index took **8.73 ns** scalar or **2.73 ns** batched.
For arbitrary samples, probing that index first cost an extra 9.97 ns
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
The caller never requests a search via `Search`, initially zero.
The history rows measure the cost of passing that pointer. Windows
may take the same path as NULL. These timings cannot establish whether
Windows searched the table or whether a particular lookup was a cache hit.

Each test image has 128 unwind records and 128 indexed returns. The
600-image runs therefore have 76,800 records. Windows loads compiler-built
copies with distinct names and bases. Linux and macOS simulate scattered
bases using one synthetic layout whose lengths and gaps differ from the
DLL layout. Shuffles and Zipf samples can vary by C++ standard library.
Compare methods **within** a row. The test domains are separate from
the engine captures above.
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
Interior sampling is byte-granular on all platforms. In particular, this
includes unaligned ARM64 addresses and does not estimate tag hit rates
for a trace of executing instructions.

| Platform | Two-level | Flat | NULL | History | Return + fallback | SSE2 | AVX2 or NEON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux GCC | 73.69 | 76.31 | — | — | 33.02 / 22.51 | 22.66 / 10.50 | 21.28 / 9.52 |
| Linux Clang | 46.08 | 44.40 | — | — | 34.07 / 24.97 | 26.05 / 10.99 | 21.19 / 9.40 |
| macOS M1 | 147.24 | 153.44 | — | — | 122.73 / 31.98 | — | 48.96 / 11.34 |
| 7975WX | 69.05 | 68.50 | 157.80 | 220.06 | 27.99 / 17.96 | 18.57 / 8.66 | 18.02 / 7.74 |
| 14900K | 105.59 | 99.26 | 180.69 | 185.02 | 42.77 / 27.32 | 30.57 / 12.49 | 29.67 / 12.32 |
| 7950X3D | 67.24 | 64.37 | 123.60 | 126.87 | 26.57 / 16.61 | 16.40 / 7.95 | 15.88 / 7.20 |
| Neoverse V2 | 96.94 | 126.81 | 155.25 | 157.44 | 89.96 / 47.59 | — | 47.83 / 19.20 |

The 7975WX history time of 220.06 ns stood out. Two more launches with
the same arguments measured 165.49 / 166.56 and 160.99 / 159.70 ns
for NULL / history, with scalar AVX2 block times of 19.61 and 19.74 ns.
The original sweep remains in the tables. The large difference between
the two native calls did not repeat.

### Does lookup cost jump above 512 DLLs?

Each cell gives **NULL / history / block** scalar ns per interior PC,
with AVX2 on x64 and NEON on ARM64. Counts refer to additional test DLLs.
Other modules are already present in the process.

| CPU | 25 | 50 | 128 | 332 | 600 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7975WX | 53.70 / 54.41 / 11.79 | 59.66 / 60.36 / 11.99 | 63.43 / 64.10 / 13.06 | 74.90 / 76.57 / 15.56 | 157.80 / 220.06 / 18.02 |
| 14900K | 89.05 / 77.66 / 18.91 | 82.65 / 88.91 / 19.19 | 87.82 / 91.08 / 21.77 | 113.90 / 126.71 / 23.08 | 180.69 / 185.02 / 29.67 |
| 7950X3D | 49.36 / 50.27 / 10.12 | 55.58 / 55.94 / 10.43 | 58.16 / 59.12 / 11.09 | 69.00 / 69.46 / 13.22 | 123.60 / 126.87 / 15.88 |
| Neoverse V2 | 60.14 / 60.28 / 16.79 | 66.03 / 65.90 / 17.83 | 70.92 / 71.11 / 20.48 | 86.94 / 87.11 / 27.70 | 155.25 / 157.44 / 47.83 |

Runs around 512 copies, with the 600-copy result repeated
for comparison.

| CPU | 480 | 512 | 513 | 600 |
| --- | ---: | ---: | ---: | ---: |
| 7975WX | 80.42 / 82.45 / 17.87 | 95.40 / 96.14 / 17.61 | 101.90 / 100.61 / 17.10 | 157.80 / 220.06 / 18.02 |
| 14900K | 123.27 / 125.53 / 31.79 | 133.87 / 136.71 / 24.17 | 134.71 / 148.34 / 30.02 | 180.69 / 185.02 / 29.67 |
| 7950X3D | 74.32 / 76.28 / 14.41 | 88.01 / 88.50 / 15.64 | 84.49 / 85.82 / 15.77 | 123.60 / 126.87 / 15.88 |
| Neoverse V2 | 100.46 / 100.82 / 40.73 | 110.62 / 108.89 / 42.31 | 110.09 / 110.05 / 42.68 | 155.25 / 157.44 / 47.83 |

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
| Linux GCC | — | — | 10.21 / 3.16 | — | — | 8.67 / 2.86 |
| Linux Clang | — | — | 10.55 / 2.95 | — | — | 8.99 / 2.68 |
| macOS M1 | — | — | 11.84 / 5.64 | — | — | 11.72 / 11.78 |
| 7975WX | 221.77 | 221.10 | 8.73 / 2.73 | 146.75 | 213.47 | 8.94 / 2.83 |
| 14900K | 174.75 | 173.15 | 11.20 / 6.09 | 152.47 | 144.83 | 12.78 / 5.04 |
| 7950X3D | 126.17 | 126.98 | 8.01 / 2.64 | 104.40 | 104.26 | 7.39 / 2.69 |
| Neoverse V2 | 159.20 | 158.43 | 20.09 / 6.05 | 119.09 | 124.67 | 13.10 / 5.42 |

### Hotpatch pre-pads in 600 images

The first three columns time **one decision** given an image and entry.
The scan can issue up to 16 native calls. The boundary method hashes the
start once and checks the predecessor. The test DLL layout here has
enough padding to exhaust the scan and reject the patch. The synthetic
and slab controls also include short accepted pads. The x64 DLL and
registered slab tests use bytes copied from the mappings before timing.
The ARM64 DLL run and portable simulations model x64 padding bytes.

The decision comparison changes the algorithm as well as the index.
A sorted entry search could use the same predecessor shortcut. The
difference includes eliminating repeated probes and cannot isolate the
gain from hashing. All images in a run share one 128-key RVA table.

The last three columns time **one PC** in a stream of 16 backward gap
misses followed by the preceding function's final byte. PC block gives
**scalar / batch** with AVX2 or NEON. That final hit is a separate
query outside the decision's 16-probe budget.

| Platform | Scan NULL | Scan history | Boundary | PC NULL | PC history | PC block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux GCC | — | — | 12.46 | — | — | 10.92 / 5.67 |
| Linux Clang | — | — | 13.73 | — | — | 11.27 / 5.65 |
| macOS M1 | — | — | 16.84 | — | — | 28.70 / 7.98 |
| 7975WX | 2400.68 | 2396.64 | 6.10 | 90.12 | 98.83 | 10.56 / 5.08 |
| 14900K | 1479.34 | 1453.24 | 6.29 | 74.32 | 78.45 | 16.43 / 9.60 |
| 7950X3D | 1162.21 | 1146.38 | 5.25 | 63.31 | 63.33 | 8.84 / 4.07 |
| Neoverse V2 | 1131.40 | 1119.13 | 12.93 | 63.37 | 63.12 | 15.19 / 6.53 |

### Dynamic 64 KiB slabs

Each cell gives **1 worker / 32 workers**. All workers together query
8,388,608 interior PCs, split into disjoint chunks. Time runs from first
worker start to last finish, divided by the total query count. This is
reciprocal aggregate throughput. Individual requests need not complete
in the displayed time. Thread creation and joining are excluded. With 32 workers,
each processes 262,144 queries. Workers wake on a condition variable.
Wake-up skew after the first worker starts is included and can affect
the fastest rows.
Windows registers one table per committed slab. Linux and macOS run the
same sizes against synthetic layouts without OS registration.

| Platform | Slabs | Two-level | Flat | NULL | History | Slab scalar | Slab batch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linux GCC | 166 | 62.44 / 3.72 | 60.98 / 3.50 | — | — | 49.75 / 2.99 | 37.50 / 2.36 |
| Linux GCC | 2048 | 95.11 / 4.54 | 119.48 / 5.96 | — | — | 66.49 / 3.37 | 48.29 / 2.76 |
| Linux Clang | 166 | 37.13 / 2.84 | 34.26 / 2.29 | — | — | 28.23 / 2.15 | 17.38 / 1.40 |
| Linux Clang | 2048 | 57.44 / 4.31 | 102.20 / 4.58 | — | — | 40.71 / 2.80 | 31.03 / 2.49 |
| macOS M1 | 166 | 83.07 / 26.09 | 89.20 / 32.40 | — | — | 68.12 / 28.18 | 37.80 / 19.00 |
| macOS M1 | 2048 | 69.63 / 22.07 | 234.59 / 49.34 | — | — | 102.48 / 15.86 | 66.16 / 8.51 |
| 7975WX | 166 | 56.06 / 2.24 | 54.24 / 2.23 | 63.55 / 44.91 | 63.69 / 43.80 | 42.19 / 1.79 | 31.91 / 1.42 |
| 7975WX | 2048 | 83.41 / 3.28 | 106.72 / 4.09 | 99.74 / 44.09 | 100.95 / 42.77 | 55.25 / 2.38 | 40.84 / 1.85 |
| 14900K | 166 | 93.17 / 5.84 | 82.50 / 5.22 | 100.23 / 112.78 | 105.37 / 114.73 | 64.99 / 4.17 | 57.13 / 3.48 |
| 14900K | 2048 | 127.25 / 7.90 | 143.25 / 9.04 | 148.58 / 108.31 | 146.76 / 108.87 | 75.72 / 4.78 | 61.14 / 3.88 |
| 7950X3D | 166 | 54.25 / 2.72 | 52.95 / 3.59 | 59.91 / 65.06 | 60.27 / 62.78 | 41.15 / 2.66 | 31.79 / 1.83 |
| 7950X3D | 2048 | 80.77 / 4.42 | 99.98 / 5.83 | 96.16 / 74.71 | 96.74 / 72.18 | 53.38 / 4.00 | 40.76 / 3.01 |
| Neoverse V2 | 166 | 82.72 / 2.58 | 79.45 / 2.48 | 78.12 / 131.63 | 77.92 / 130.58 | 64.11 / 2.01 | 48.21 / 1.48 |
| Neoverse V2 | 2048 | 148.13 / 4.61 | 267.24 / 8.38 | 146.34 / 139.05 | 146.92 / 137.75 | 102.66 / 3.23 | 76.03 / 2.37 |

Windows worker sweep. Each cell gives **native NULL / scalar slab
dispatcher** for the indicated worker count.

| CPU | Slabs | 1 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7975WX | 166 | 63.55 / 42.19 | 38.28 / 5.75 | 44.34 / 3.07 | 44.91 / 1.79 |
| 7975WX | 512 | 72.71 / 44.96 | 42.77 / 6.13 | 42.42 / 3.11 | 44.88 / 1.87 |
| 7975WX | 1024 | 87.05 / 50.99 | 61.12 / 6.79 | 47.77 / 3.42 | 49.52 / 2.30 |
| 7975WX | 2048 | 99.74 / 55.25 | 48.21 / 7.48 | 46.12 / 3.83 | 44.09 / 2.38 |
| 14900K | 166 | 100.23 / 64.99 | 104.99 / 7.69 | 111.57 / 4.38 | 112.78 / 4.17 |
| 14900K | 512 | 117.13 / 72.98 | 92.91 / 8.38 | 100.02 / 5.02 | 106.77 / 4.52 |
| 14900K | 1024 | 127.63 / 75.17 | 88.18 / 8.53 | 92.64 / 5.73 | 98.58 / 4.78 |
| 14900K | 2048 | 148.58 / 75.72 | 93.76 / 8.74 | 102.30 / 4.98 | 108.31 / 4.78 |
| 7950X3D | 166 | 59.91 / 41.15 | 51.13 / 5.39 | 65.05 / 3.27 | 65.06 / 2.66 |
| 7950X3D | 512 | 69.62 / 46.61 | 70.87 / 5.75 | 66.64 / 3.45 | 65.60 / 3.03 |
| 7950X3D | 1024 | 81.29 / 47.84 | 55.41 / 6.35 | 67.54 / 3.77 | 66.31 / 2.45 |
| 7950X3D | 2048 | 96.16 / 53.38 | 57.13 / 6.96 | 74.64 / 4.25 | 74.71 / 4.00 |
| Neoverse V2 | 166 | 78.12 / 64.11 | 142.06 / 7.84 | 136.42 / 3.99 | 131.63 / 2.01 |
| Neoverse V2 | 512 | 89.54 / 72.00 | 130.09 / 8.63 | 138.45 / 4.44 | 130.28 / 2.16 |
| Neoverse V2 | 1024 | 114.20 / 89.26 | 130.49 / 10.72 | 153.15 / 5.35 | 149.34 / 2.66 |
| Neoverse V2 | 2048 | 146.34 / 102.66 | 135.23 / 12.90 | 140.09 / 6.42 | 139.05 / 3.23 |

At 2,048 slabs the scalar dispatcher gained about 23.2× throughput on
the 7975WX and 31.8× on Neoverse V2 at 32 workers. The corresponding
native NULL ratios were 2.26× and 1.05×. The hash path has no OS table
lock on reads. These are end-to-end lookup timings without internal
lock instrumentation. Scheduling, cache contention and memory traffic
can also affect scaling. No concurrent table updates were measured.

# Can one table cover a large Windows engine?

Yes for these images with CompactPilot. With Downsize64 the answer
depended on placement. **The same 869,657 entries across 25 DLLs needed
a 29-bit projection when packed. The spread-out layout was rejected.**
For sampling, even a fast entry lookup leaves the cost of finding the
containing unwind range.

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

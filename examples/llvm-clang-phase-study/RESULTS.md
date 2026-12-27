# Clang 19.1.7 function entry study

The ring worker gave the lowest observed compile times among the live
profilers. Across four alternating-order runs of the smaller C++20
translation unit, median compile time fell from
7.25 seconds with inline counting to 5.80 seconds with a ring worker.
Building and using five phase-specific graphs took 7.84 seconds. Most of
the difference from inline counting fell outside the recording interval.
The plain compiler took 1.97 seconds. In a tight replay loop without
compilation work to overlap, the ring cost more per entry than inline
lookup. The [CPU measurements](#cpu-time) show the cost of the extra core.

## Working set

The [public release](https://github.com/llvm/llvm-project/tree/llvmorg-19.1.7)
was built with Clang 18.1.3, Release, X86 only, once with entry instrumentation
and once without. An independent scan of calls to the entry PLT stub at
text symbols agreed with all **156,431** return PCs extracted by objdump.
The sorted keys and each uint32 counter bank occupy 625,724 bytes apiece.
The instrumented executable and key file had these SHA-256 digests.
Link layout can change across builds, so always extract a fresh domain.

```text
7db8325a1438cca294c292102f821c29c3fa4f27ee918c069b7a4822a4a57d50  clang-19
941042491a79dcf23db4cd97db8178d10d2d9eb0ba945f494c6c100d23b2c9c5  image.keys
```

The standard bipartite graph used 2,097,152 bytes of 32-bit Assigned data.
That alone exceeds this Zen 4 core's 1 MiB L2. A separate inspection of
the addresses embedded in the scalar probe found 2,048 KiB of anonymous
huge pages in the 2,048 KiB mapping with explicit large pages and zero
with first-graph ordinary pages. FastRange L1 used 3,936,576 bytes and
L2 used 1,346,944. A bank preset is a sizing policy. Even the smallest
full table here exceeded L2, while a phase could touch much less.

## What ran

Training captures used one process per translation unit at `-O3`.
TU16 and TU32 below both use **C++20**, with 16 and 32 specializations
of [the same ranges workload](workload.cpp). C uses the repository's
SQLite 3.51.2 amalgamation and GNU C17. The 10 ms captures used inline
first-graph counting. The 25 ms training run used a preliminary ring that
published every entry. All timed ring measurements below use 64-entry
chunks. Training ran separately without CPU affinity. The 99th percentile
of the measured intervals was 10.012 ms for TU16, 25.001 ms for TU32 and
10.045 ms for C.

| Input | Period | Epochs | Entries | Distinct sites | Ordered events kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| TU16 | 10 ms | 665 | 267,741,978 | 19,952 | 2,715,656 |
| TU32 | 25 ms | 951 | 479,489,550 | 19,969 | 3,895,296 |
| C | 10 ms | 4,998 | 1,691,774,696 | 20,651 | 20,463,616 |

### C++20, 16 specializations

![C++ compilation. Parsing and semantic analysis dominate the first part, followed by optimization and register allocation.](cpp16.png)

### C, SQLite

![SQLite compilation. Short front end followed by a long optimizer interval and machine code emission.](sqlite.png)

Each column represents an epoch, with duration on the horizontal axis.
Blue intensity tracks log counts within each plot. The colored top strip
shows five clusters fitted independently for each input. Cluster numbers
are local to a plot. The names give a separate heuristic view. Narrow
symbol rules leave 84–86% of calls, including common helpers, in Other.
We assigned each epoch to the subsystem with the most recognized calls,
then included **all** calls in that epoch when comparing groups.

| Groups | TU16 Jaccard | Cosine | C Jaccard | Cosine |
| --- | ---: | ---: | ---: | ---: |
| Front end / IR generation | 15.67% | 0.686 | 18.65% | 0.247 |
| Front end / optimizer | 1.23% | 0.048 | 3.33% | 0.023 |
| Front end / back end | 0.97% | 0.102 | 2.45% | 0.040 |
| IR generation / optimizer | 5.99% | 0.140 | 6.57% | 0.142 |
| IR generation / back end | 3.23% | 0.177 | 3.78% | 0.091 |
| Optimizer / back end | 16.31% | 0.388 | 14.65% | 0.382 |

Jaccard uses the hottest 1% of the image (up to 1,565 observed sites per
group). Cosine uses counts over all sites. The front end and optimizer
shared very few hot functions. That separation alone did not predict
an end-to-end benefit from preparing and using five graphs per process.

The following times mark the end of the epoch containing each family's
median entry, in seconds from recorder start. These give a sense of the
ordering even where subsystems overlap. For example, the median Sema
call came 21% of the way through TU16 and 2% of the way through C.

| Input | Lex | Sema | IR generation | Scalar transforms | RegAlloc | MC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TU16 | 0.44 | 1.41 | 2.79 | 4.52 | 6.34 | 6.49 |
| TU32 | 0.68 | 2.65 | 5.23 | 12.08 | 22.15 | 22.95 |
| C | 0.78 | 0.96 | 1.99 | 16.36 | 41.07 | 48.70 |

## Measurement versions

The initial perf tables, the shuffled replay and the main replay sweep
use the implementation in `a7d4072b`. We then added a bounds check to
the ring scatter to reject out-of-range indices from a mismatched domain.
The repeated live measurements and the final ring replays below include
that check. All runs used matching input files.

These runs read the clock when the worker decided to retire the epoch.
The final recorder reads it immediately after the bank flip or cursor
snapshots, reducing the effect of scheduling delays before the cut.
We checked the change with a further single pass in reverse treatment
order on each input. Objects matched again. Across these nine captures,
the 99th percentile of epoch length was at most 10.012 ms at a 10 ms
period and 25.016 ms at a 25 ms period, rounded to the nearest microsecond.

| Input | Ring | Phase-switched | First |
| --- | ---: | ---: | ---: |
| TU16 | 5.74 s | 7.34 s | 7.08 s |
| TU32 | 10.21 s | 13.81 s | 11.98 s |
| C | 36.88 s | 46.87 s | 46.26 s |

## Same-event replay

Median ns per entry across three processes with three replays each.
Each process tested methods in the listed order. The producer and worker
used separate physical cores on a Ryzen Threadripper PRO 7975WX.
Arm is a Neoverse-V2 running Linux under WSL2. We pinned threads to
different virtual CPUs there. Physical placement was outside our control.
Both replayed the same
x86-64 RVAs. A debugger trace through the batch API on each system
confirmed AVX-512 and NEON vector arithmetic with indexed scalar loads.
The benchmark verified all counters per key and the stream checksums
also agreed across architectures.

| Method | Zen TU16 | Zen TU32 | Zen C | Arm TU16 | Arm TU32 | Arm C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bsearch-branchless | 16.06 | 16.09 | 15.89 | 20.16 | 19.97 | 20.00 |
| bsearch-eytzinger | 26.53 | 26.51 | 25.67 | 32.14 | 32.02 | 31.04 |
| hash-open-addr | 2.51 | 2.24 | 2.03 | 3.14 | 2.82 | 2.50 |
| ph-first | 2.06 | 2.05 | 2.08 | 2.04 | 2.08 | 2.00 |
| ph-fastrange-l1 | 2.06 | 2.06 | 2.08 | 2.23 | 2.23 | 2.17 |
| ph-fastrange-l2 | 2.07 | 2.05 | 2.07 | 2.34 | 2.34 | 2.30 |
| ph-large-pages | 2.07 | 2.05 | 2.06 | 1.94 | 1.90 | 1.82 |
| ph-global-best | 2.08 | 2.07 | 2.07 | 2.09 | 2.03 | 1.96 |
| ph-whole-subset | 2.07 | 2.08 | 2.07 | 2.06 | 2.06 | 2.00 |
| ph-phase-switched | 2.28 | 2.18 | 2.15 | 2.43 | 2.14 | 2.14 |
| ph-preserve-order | 2.06 | 2.06 | 2.08 | 2.02 | 1.99 | 1.96 |
| ph-ring-batch-x16 | 5.35 | 5.29 | 4.92 | 7.19 | 7.16 | 6.78 |

We repeated the x16 row with the bounds check, again using nine passes.
For TU16, TU32 and C respectively the medians were 5.49, 5.40 and 5.09 ns
on Zen 4 and 7.46, 7.42 and 7.34 ns on Arm.

Only the first 4,096 entries of each epoch were retained in order.
Histograms were lossless. These prefixes overrepresent the beginnings
of epochs, and the fitted routes use the same trace. The switched row
changed graphs 16, 19 and 1,441 times respectively. All graph comparisons
used XorShiftMultiplyRX, one solver, seed 50903 and, for best-graph
search, 32 fixed attempts. Small differences in these short, fixed-order
runs should not be interpreted as stable rankings.

The scalar replay loop calls the borrowed JIT entry directly. The
non-JIT baselines call a shared lookup routine that checks the selected
layout per entry. Those checks are part of the reported cost and may
matter for the short open-addressing lookup.

As a sensitivity check we expanded **all 267,741,978** TU16 calls and
shuffled entries within each epoch. Three passes in one Zen 4 process
gave medians of 2.13 ns for ph-first, 2.12 for ph-phase-switched, 2.11
for ph-preserve-order and 7.35 for the ring. The switched penalty largely
disappeared. This test changes both sampling and ordering, so it cannot
separate the two effects. Neither replay predicts compiler wall time.

## Full build costs on Zen 4

Linux perf stat covered the compiler and the worker including setup and
shutdown. Counts are millions of events, multiplexed and scaled by perf.
L2 is the combined instruction and data miss event
`l2_cache_req_stat.ic_dc_miss_in_l2`. The other columns use
`L1-dcache-load-misses`, `dTLB-load-misses` and `branch-misses`.
For this processor we passed the following list to `measure.py --events`.

```text
cycles,instructions,L1-dcache-load-misses,l2_cache_req_stat.dc_access_in_l2,l2_cache_req_stat.ic_dc_miss_in_l2,dTLB-load-misses,branch-misses
```

The compiler and worker ran on two cores sharing L3. The builds used
separate processes and produced byte-identical objects per input.
Compiler entry counts varied slightly between runs. Each capture checked
its own producer total against the sum of all retired histograms.

### TU16, four banks at 10 ms

| Treatment | Seconds | L1D misses | L2 misses | dTLB misses | Branch misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| native | 2.51 | 182.88 | 172.91 | 2.97 | 97.69 |
| instrumented | 3.30 | 188.37 | 205.42 | 3.60 | 111.04 |
| bsearch-inline | 16.86 | 806.59 | 327.83 | 7.16 | 133.66 |
| ph-first | 9.03 | 945.18 | 235.17 | 6.86 | 112.71 |
| ring-batch-nbuf | 6.34 | 922.94 | 294.41 | 5.08 | 233.74 |
| ph-phase-switched | 10.01 | 1214.43 | 315.78 | 6.82 | 138.17 |
| ph-fastrange-l1 | 9.18 | 952.31 | 213.18 | 6.51 | 112.22 |
| ph-fastrange-l2 | 8.02 | 697.68 | 243.74 | 5.27 | 110.59 |
| ph-large-pages | 7.28 | 520.42 | 279.98 | 4.48 | 110.29 |
| ph-preserve-order | 6.91 | 523.81 | 282.55 | 5.97 | 113.36 |
| ph-global-best | 8.21 | 629.98 | 315.38 | 9.76 | 125.76 |
| ph-whole-subset | 8.15 | 895.92 | 314.69 | 7.54 | 121.15 |

A separate pass in reverse order used `perf stat --no-inherit` to isolate
the initial compiler thread. L1D misses fell from 486.71 million with
ph-first to 266.13 million with the ring. dTLB misses fell from 4.97
million to 2.64 million. The combined counts above show the price of
the extra worker, especially in branches. This comparison includes
different synchronization costs. Inline producers publish a busy flag
per entry and ring producers publish complete chunks to the consumer.
The plain compiler also moved from 2.51 to 1.93 seconds between passes.
These are exploratory observations on shared machines. The perf tables
show one build per treatment and counter scope.

### Repeated TU16 builds

We alternated the treatment order to check for order effects. An initial
four runs gave medians of 7.43 s for ph-first, 8.02 s for the switched
method and 6.04 s for the ring. We repeated the experiment with the
bounds check enabled. The following table gives the new wall times in
seconds with process-wide counters.
All 20 objects had the same digest as the first TU16 build.

| Treatment | Forward 1 | Reverse 1 | Forward 2 | Reverse 2 | Median |
| --- | ---: | ---: | ---: | ---: | ---: |
| native | 1.99 | 1.95 | 1.94 | 2.02 | 1.97 |
| instrumented | 2.94 | 3.00 | 2.90 | 3.03 | 2.97 |
| ph-first | 7.26 | 7.34 | 7.14 | 7.24 | 7.25 |
| ph-phase-switched | 7.90 | 7.92 | 7.77 | 7.63 | 7.84 |
| ring-batch-nbuf | 5.81 | 5.91 | 5.70 | 5.79 | 5.80 |

### Where the time went

The recorder starts **after** graph creation and permutation checks.
We used the last epoch end time to measure the recording interval for
each build. Subtracting that interval from wall time leaves process
launch, graph preparation, final drain, teardown and measurement overhead.
The table reports independent medians in seconds from the four repeats
above. They need not add exactly.

| TU16 method | Wall | Recording interval | Outside interval |
| --- | ---: | ---: | ---: |
| ph-first | 7.248 | 7.206 | 0.043 |
| ph-phase-switched | 7.838 | 7.296 | 0.542 |
| ring-batch-nbuf | 5.800 | 5.758 | 0.043 |

The five-graph build added 0.590 s in median wall time. The difference
in median recording intervals was just 0.090 s, smaller than the spread
within either treatment. These builds give little evidence for a
steady-state gain or penalty from switching. The process-wide perf
counters include the solver too, so they cannot isolate routing costs.

### CPU time

We added `task-clock` to the perf event list and repeated TU16 once in
the order below and once in reverse with the revised epoch timestamps.
The table gives arithmetic means in seconds. CPU time sums scheduled
time across threads over the entire command. The ring worker polls while
the compiler runs. That saved 1.44 s of wall time relative to ph-first
and used 3.97 more CPU-seconds.

| Method | Wall | CPU | Recording interval | Outside interval |
| --- | ---: | ---: | ---: | ---: |
| native | 1.943 | 1.907 | — | — |
| instrumented | 2.985 | 2.969 | — | — |
| ph-first | 7.137 | 7.356 | 7.095 | 0.042 |
| ph-phase-switched | 7.495 | 7.711 | 6.963 | 0.532 |
| ring-batch-nbuf | 5.696 | 11.330 | 5.653 | 0.043 |
| ph-global-best | 7.343 | 7.555 | 7.208 | 0.135 |
| ph-whole-subset | 7.287 | 7.484 | 7.136 | 0.151 |

Here the five-graph recording interval was slightly shorter than the
first graph's, reversing the small difference in the previous table.
Preparing five graphs for each new compiler process still raised total
wall time. Reusing graphs across processes remains unmeasured.

### TU32, two banks at 25 ms

| Treatment | Seconds | L1D misses | L2 misses | dTLB misses | Branch misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| native | 3.62 | 304.96 | 343.62 | 6.03 | 175.61 |
| instrumented | 5.59 | 312.79 | 370.68 | 7.03 | 233.16 |
| ph-first | 12.33 | 882.82 | 510.58 | 12.72 | 198.62 |
| ph-phase-switched | 13.09 | 1049.89 | 600.55 | 12.89 | 226.84 |
| ring-batch-nbuf | 10.34 | 830.45 | 491.43 | 7.05 | 394.46 |

### C, four banks at 10 ms

| Treatment | Seconds | L1D misses | L2 misses | dTLB misses | Branch misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| native | 13.66 | 1366.05 | 861.72 | 32.04 | 687.21 |
| instrumented | 19.25 | 1297.36 | 888.79 | 32.36 | 730.17 |
| ph-first | 43.47 | 3054.36 | 1205.76 | 61.77 | 748.50 |
| ph-phase-switched | 44.14 | 3304.61 | 1311.39 | 54.62 | 782.80 |
| ring-batch-nbuf | 38.02 | 3283.05 | 1318.08 | 39.41 | 1400.63 |
| bsearch-inline | 115.18 | 5601.17 | 1653.65 | 67.75 | 911.68 |

The live worker changed graphs 17, 13 and 1,219 times on TU16, TU32 and
C respectively. On C, the recording intervals for ph-first and
ph-phase-switched were 43.423 s and 43.581 s. On TU32 they were
12.272 s and 12.533 s. We also linked the C++20 objects with `ld -r`.
All five treatments
common to both translation units produced the same combined object.

We repeated the three profiler builds below with the bounds check
enabled. Wall times include setup and drain. Each result is a single
run and the compiled objects matched the original digests.

| Input | ph-first | ph-phase-switched | ring-batch-nbuf |
| --- | ---: | ---: | ---: |
| TU32 | 12.26 s | 12.98 s | 10.17 s |
| C | 43.56 s | 45.87 s | 37.10 s |

## Sensitivity to the subset

Median Zen 4 ns per replayed entry for three processes with three
passes each. The five-cluster 1% case uses the trials reported above.
The plans use 783, 1,565 and 3,129 probe RVAs **per cluster**. All graphs
cover all 156,431 sites.

| Input | Clusters | 0.5% | 1% | 2% |
| --- | ---: | ---: | ---: | ---: |
| TU16 | 4 | 2.26 | 2.26 | 2.26 |
| TU16 | 5 | 2.29 | 2.28 | 2.28 |
| TU16 | 6 | 2.34 | 2.30 | 2.29 |
| C | 4 | 2.17 | 2.21 | 2.15 |
| C | 5 | 2.23 | 2.15 | 2.20 |
| C | 6 | 2.25 | 2.30 | 2.18 |

## Graph creation and reduction

For each workload we measured three fresh processes on each solver.
Each process used one asynchronous worker for five full-domain
`LowestCacheLinesForKeysSubset` solves. Times in ms cover the create
calls, excluding subsequent JIT compilation, permutation checks and file
I/O. The total is the median sum of all five calls in each process.
The other columns report medians for the first call and the remaining
four calls pooled across processes.

| Input | Solver | First | Subsequent | All five |
| --- | --- | ---: | ---: | ---: |
| TU16 | Chm01 | 124.65 | 122.70 | 610.35 |
| TU16 | Chm02 | 181.25 | 11.30 | 232.57 |
| TU32 | Chm01 | 126.34 | 122.00 | 617.47 |
| TU32 | Chm02 | 168.03 | 6.89 | 206.64 |
| C | Chm01 | 125.19 | 120.89 | 607.56 |
| C | Chm02 | 136.57 | 6.69 | 164.68 |

The RTX 5080 took longer on the first creation and less time for a set
of five. Its first creation included device setup. The solvers used the
same attempt budget but found different candidate sets. Two clusters can
choose identical seeds. For example, Chm01 chose three distinct seed
triples across the five TU16 tables. A routing change need not improve
locality. Even warm Chm02 exceeded a 10 ms interval in some trials. The
live profiler therefore precomputes the tables and switches among them.
A separate Chm02 run overlapped trace loading with graph construction
and verified the replay counters for TU16 and C.

We also reduced the original sparse histograms across all epochs. CPU
and GPU agreed exactly on per-site totals, squared norms and adjacent
dot products. The two-stream reducer's transfers and launches cost enough
that it lost to CPU reduction at these sizes. The table gives medians of
three runs, including one 140.33 ms GPU outlier for TU16. Cosine excludes
pairs containing an empty epoch.

| Input | CPU ms | GPU ms | Mean adjacent cosine |
| --- | ---: | ---: | ---: |
| TU16 | 3.39 | 6.87 | 0.843 |
| TU32 | 4.73 | 5.15 | 0.855 |
| C | 25.43 | 30.44 | 0.705 |

See the [reproduction instructions](README.md) for the compiler, workload
and input formats. These measurements use an instrumented x86-64 compiler.
The Arm comparison covers replay on native Arm hardware.

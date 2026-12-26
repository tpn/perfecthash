# Exact ticker routing on CUDA

Route a prepacked 64-bit symbol to its original 32-bit order-book ID.
The two synthetic directories reproduce the CPU and RTL ticker example.
One has 10,000 eight-byte equities. The other has 1,500,000 option series.
The application owns book state. An MPHF slot may change after a rebuild,
so every router stores the ID explicitly and checks the full key.

## Build and check

Use a CUDA-enabled PerfectHash SDK, C++17, CUDA Toolkit 11.3 or newer
and a GPU with mapped host memory, unified addressing, compute capability
7.0 or newer and stream-ordered memory pools. From the repository root
with CMake 3.24 or newer, run

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release \
  -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit -DPERFECTHASH_USE_CUDA=ON \
  -DBUILD_TESTING=OFF -DCMAKE_CUDA_ARCHITECTURES=native \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build/sdk --config Release --target install --parallel 8

cmake -S examples/cuda-hft-ticker-routing -B build/hft -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/install" -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/hft --config Release --parallel 8
ctest --test-dir build/hft -C Release --output-on-failure

bench=build/hft/cuda-hft-check
"$bench" --check
for tool in memcheck initcheck racecheck synccheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 99 "$bench" \
    --options-roots 10 --packet-count 136 || exit 1
done
```

With CMake 3.20–3.23 or a headless build host, specify the target CUDA
architecture number in both builds. Use the same toolkit major as the SDK
and at least its minor version. Multi-configuration generators put
the executable under `Release`. Windows builds check device-key DLL exports
with dumpbin or objdump, then copy the two SDK DLLs and the selected CUDA
runtime DLL when available. Put other runtime dependencies on `PATH`.

To enable cuCollections, add `-DCUCO_ROOT="$HOME/src/cucollections"` and,
if needed, `-DCCCL_ROOT="$HOME/src/cccl"` to the example configuration.
The build fetches nothing. Tested with cuCollections
`e7283ed941badd33cbffcf820bcc47a65545f07d` and CCCL
`c3366544195eabcff22be3ffa3e3b25f5ac7d8f6`.

CTest runs `cuda-hft-check` with 100 roots, plus `cuda-hft-bench-smoke`
with 10 roots and an incomplete final tile. A third test exercises the packet
CSV path. Leave `CUDA_LAUNCH_BLOCKING` unset for the producer and GPU to
make progress concurrently. CTest sets it to zero. Tests skip with exit 77 when
the CUDA device, driver or required memory features are unavailable.
The full check above uses 1,500 roots. It tests every member and three
negatives per key, directed collisions on the actual Tag8 and Tag16
slots, zero separately, every supported batch layout, packet completion
and the epoch switch. No test depends on a performance threshold.
Use batch mode for `--stage`, `--probes`, `--repeats` and explicit `N/A`
rows. Check mode always tries all supported stages without writing CSV.

## Inputs and variants

[workload.hpp](src/workload.hpp) packs the equity's first letter into
the least significant byte. Options use a base-27 root at bit 44,
days since 2000-01-01 at bit 28, a put bit at 27 and strike thousandths
below it. Each root has ten weekly dates from 2027-01-15 through
2027-03-19, 50 strikes from 50 through 99 and both sides. A directory
ordinal starts at zero. The miss value is `UINT32_MAX`. No generated key
or query uses the cuco empty sentinel `UINT64_MAX`.

Uniform draws are independent. Zipf draws use fixed-point 1/rank weights,
a shuffled rank-to-ID mapping and bursts of one to four probes. At the
requested miss probability, one third of negative draws flip bit 63.
The other two thirds add one or 500 strike ticks for options. One tick
preserves the projection. Adding 500 aliases a live projection for 36 of
50 strikes. Equity negatives extend the ticker by a fifth letter, sometimes
also changing the first letter to Z. Batch CSVs include actual miss counts
and an input signature. Packet `trace_hash` identifies the original
30-key trace, with the 8-key case using its prefix.

| Method | Lookup and storage | Bytes at 1.5M |
|---|---|---:|
| cpu-inline-packed | Single-thread scalar InlinePacked on the same index and records | 24,500,492 |
| pilot-packed16 | Four slots per lane and one aligned 128-bit load per candidate | 24,500,492 |
| pilot-split12 | Separate 64-bit keys and 32-bit IDs | 18,500,492 |
| pilot-tag8 | Split plus the high byte of the fingerprint | 20,000,492 |
| pilot-tag16 | Split plus the full fingerprint | 21,500,492 |
| chm01-proj23 | Grid-specific bit-mask projection, bipartite Chm01, keys and IDs | 34,777,216 |
| direct23 | Grid-specific bit-mask projection, 2²³ aligned 16-byte records | 134,217,728 |
| cuco-map5 | Linear probing, load 0.5 | 48,000,000 |
| cuco-map8 | Linear probing, load 0.8 | 30,000,000 |

Bytes count the arrays accessed by one router. Excluded are the other
variants, construction scratch, padding outside allocations, host mirrors
and I/O. [pilot.cuh](src/pilot.cuh) solves on device, exports the index
(500,492 bytes here) and uses the CPU inline calculation to arrange
records by slot. CompactPilot accepts arbitrary distinct 64-bit keys.
A tag mismatch avoids a candidate key read. A match always requires exact
verification. The fingerprint is the high 16 bits of
`(key ^ (key >> 31)) * 0xa0761d6478bd642f` modulo 2⁶⁴.

[projected.cuh](src/projected.cuh) extracts the fixture masks in ascending
bit order. The actual equity mask `0x1f1f1f` has 15 bits and the equity
LUT uses 512 KiB. The 23-bit option mask keeps 12 root bits, four day
bits, side and six strike bits. Chm01 recodes them for MultiplyShiftR.
Overlapping bank windows and fixed seeds work on the larger option grids.
Other grids may have projection collisions or need a new solve.
The builder checks each projected destination. Assigned16 requires at
most 65,536 vertices. Equities use 32,768 vertices and full options use
4,194,304 with Assigned32. [maps.cuh](src/maps.cuh) calls the device
`cuco::static_map` find reference in the same batch kernel. Capacity
times the size of the pair gives the slot allocation including holes.

## Measure

```sh
for rate in 0 10 50 90; do
  "$bench" --batch --miss-pct "$rate" --repeats 9 > "batch-$rate.csv"
  "$bench" --packets --miss-pct "$rate" --packet-count 20000 > "packets-$rate.csv"
done
```

Use `--help` for bounds and filters. The default seed is 7. Both modes
run both directories and distributions. Reduce the option grid with
`--options-roots R` for 1,000 × R series. For a pinned single-core control
on Linux, prefix each invocation with `taskset -c CPU_NUMBER`.

### Batch

[batch.cuh](src/batch.cuh) sweeps 32, 256, 4,096, 65,536 and 4,194,304
probes unless `--probes N` selects one size. The kernel reads device keys
and writes final IDs in order. All GPU methods share the launch geometry,
except staged kernels cap blocks at one resident wave. Two warmups precede
each measurement. Median CUDA event time gives `ns_launch`, `ns_key` and
`mprobes_s`. Median `host_ns` includes event submission, kernel launch and
waiting for completion. The CPU row reports one entire host pass in both
time columns. Input preparation, copies, construction and result checks
are outside these intervals.

* `--stage global` uses ordinary loads. `persist` applies a stream access
  policy to a contiguous directory prefix up to both device limits.
  Compare `window_bytes` with `bytes` for a partial window. The program
  clears the window, resets persisting L2 lines and restores the previous
  set-aside. At 4,194,304 probes the 48 MiB of input and output traffic
  outside the window competes for cache space.
* `pilots` stages just the CompactPilot pilot bytes. `shared` includes
  the remap. Unsupported combinations report `N/A`, including shared
  storage exceeding block limits and persistence for the 128 MiB LUT.
* `pressure_bytes=0` means repeated warm probes. The other GPU row
  writes twice L2 capacity before each pass outside the timer. Neither
  this sweep nor a persistence hint guarantees a particular cache state.
  `filtered_misses` counts logical early exits computed from the same
  solved slots outside the timer. Actual traffic also depends on caching.

### Packets and epoch change

[packets.cuh](src/packets.cuh) compares CPU lookup, one CUDA launch per
packet and a resident one-warp Packed16 consumer. A single producer
publishes to 64 mapped, cacheable host slots with system-scope release
stores. Acquire loads protect both input and completion. Each slot has
one outstanding sequence at most. The producer waits for startup, times
the doorbell through observed completion and checks each reply. The CPU
path uses the same host slots and timer. A shutdown token ends the
consumer. A three-second idle timeout bounds a lost producer. On WDDM
the kernel has a 150 ms budget and the host uses short chunks.

Closed loop allows one outstanding packet. Open loop schedules four
packets every 40 µs regardless of service. Queueing after publication
counts toward latency. Waiting for a free slot before publication does
not. `backpressured` counts affected submissions. Timings include host
polling and scheduling jitter. Percentiles use nearest ranks.

Both immutable generations are ready before launch. Epoch B replaces
strike 50 with 100 on both sides of every expiry, or rotates 2% of
equities. Only retired IDs are reused. A full replay checks state by ID
for every survivor. During `reload-open`, three lanes in each packet
test a retired key, its replacement and a survivor. A single atomic word
publishes B and its first sequence within a burst. Earlier requests stay
on A even if the consumer sees publication first. Ordered acknowledgments
through the last A packet establish the grace period for reclamation.
There is no allocation, drain wait or kernel restart at publication.
`reload-cutover` times the first B packet including publication.
`reload-window` covers up to 1,024 packets on either side. This measures
an already prepared switch. It gives no worst-case latency guarantee.

## Measurements

Linux, CUDA 13.5, Release, one pinned host thread on an AMD Ryzen
Threadripper PRO 7975WX with NVIDIA GeForce RTX 5080 (SM 12.0), or on
a Cortex-X925 with NVIDIA GB10 (SM 12.1). The commands above produced
paired traces on both machines. Both passed CTest, the full check and
all four sanitizer tools on the reduced grid, including ring wrap and
reload. The RTX 5080 also ran the cuco controls.

### Batch throughput in Gprobes/s

Median of nine launches at 4,194,304 probes and 10% target misses.
These are warm global results. Zipf traffic benefits from both bursts
and repeated hot keys.

| Router | RTX equity uniform | RTX options uniform | RTX options Zipf | GB10 equity uniform | GB10 options uniform | GB10 options Zipf |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 0.144 | 0.062 | 0.086 | 0.190 | 0.025 | 0.052 |
| Packed16 | 83.65 | 35.09 | 76.74 | 19.78 | 5.54 | 12.55 |
| Split12 | 71.35 | 24.26 | 59.66 | 19.39 | 11.07 | 11.41 |
| Tag8 | 63.08 | 18.40 | 47.94 | 18.60 | 8.74 | 12.51 |
| Tag16 | 45.10 | 18.24 | 47.96 | 18.27 | 7.53 | 11.83 |
| Chm01 | 25.47 | 18.40 | 47.28 | 12.11 | 1.31 | 6.41 |
| Direct23 | 74.56 | 61.36 | 102.96 | 19.30 | 4.22 | 13.29 |
| cuco-map5 | 36.97 | 28.34 | 42.92 | — | — | — |
| cuco-map8 | 9.83 | 9.28 | 10.21 | — | — | — |

For uniform options, these are global → persist rates. RTX 5080 has
64 MiB of L2 and a 40 MiB set-aside limit. GB10 has 24 MiB and an
18 MiB limit. Only Split12 among these option layouts fits the entire
GB10 window. A partial window slowed multiple GB10 cases.

| Device | Router | Warm | After sweep |
|---|---|---:|---:|
| RTX 5080 | Packed16 | 35.09 → 35.09 | 24.91 → 34.85 |
| RTX 5080 | Split12 | 24.26 → 24.29 | 20.64 → 24.01 |
| GB10 | Packed16 | 5.54 → 3.21 | 4.82 → 3.16 |
| GB10 | Split12 | 11.07 → 9.68 | 7.71 → 9.21 |

Direct23 was fastest on warm uniform options on RTX 5080 despite its
128 MiB allocation. The probes only touch a subset of the grid.
After the sweep it fell to 18.42 Gprobes/s. On equities, staging Packed16
pilots or the entire index reached 69.28 or 69.79 Gprobes/s on RTX 5080
and 18.94 or 18.42 on GB10.

The following uniform option passes compare CPU / GPU host-observed ns
for Packed16. The first sampled GPU win was at 4,096 probes on both
devices. These runs assume the data and downstream consumer are already
on device. A feed with host I/O needs its own transfer and batching budget.

| Probes | RTX 5080 system | GB10 system |
|---:|---:|---:|
| 32 | 200 / 7,000 | 144 / 8,976 |
| 256 | 1,703 / 7,011 | 1,104 / 9,360 |
| 4,096 | 33,442 / 9,023 | 21,088 / 9,008 |
| 65,536 | 750,403 / 9,054 | 604,769 / 13,104 |
| 4,194,304 | 67,508,902 / 123,731 | 168,247,277 / 761,473 |

### Miss filtering and memory traffic

For uniform options on RTX 5080, the three numbers in each cell are
Split12 / Tag8 / Tag16. Rates are from the uninstrumented global runs.
Counters are from separate Nsight Compute 2026.4 runs on the same inputs.
They include probe traffic. The extra tag reads cost L2 requests even at
90% misses. Tag8 reduced DRAM reads there, but Split12 still ran faster.

| Miss target | Gprobes/s | Million L2 read sectors | DRAM read MB |
|---:|---|---|---|
| 10% | 24.26 / 18.40 / 18.24 | 12.99 / 16.78 / 16.76 | 52.11 / 53.60 / 55.12 |
| 50% | 27.92 / 22.93 / 22.91 | 11.28 / 13.38 / 13.34 | 52.24 / 53.57 / 55.06 |
| 90% | 32.87 / 30.43 / 30.41 | 9.56 / 9.99 / 9.95 | 51.44 / 49.12 / 50.51 |

To reproduce with the cuco build, skip the 56 equity probe launches.
Take the fourth launch per method, after validation and two warmups.
Profiler replay can perturb cache state. Discard instrumented timings.

```sh
for rate in 10 50 90; do
  ncu --config-file off --cache-control none --clock-control none \
    --kernel-name-base function -k 'regex:Probe' --launch-skip 56 --launch-count 56 \
    --csv --page raw --log-file "metrics-$rate.csv" \
    --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_read_lookup_hit.sum,dram__bytes_op_read.sum \
    "$bench" --batch --stage global --distribution uniform --probes 4194304 \
    --miss-pct "$rate" --repeats 1
done
```

### Micro-burst latency in µs

Each cell gives p50 / p99 / p99.9 for 20,000 Zipf packets with 10%
target misses. The reload window uses 2,048 samples with the directed
changes described above. CPU, launch and ring columns use closed loop.
The last two columns use open loop.

| Device | Directory | Keys | CPU | Launch | Ring | Ring open | Reload window |
|---|---|---:|---|---|---|---|---|
| RTX 5080 | equity | 8 | 0.080 / 0.250 / 0.381 | 6.019 / 6.300 / 11.217 | 3.326 / 3.646 / 7.161 | 8.153 / 11.618 / 12.328 | 7.021 / 12.289 / 13.030 |
| RTX 5080 | equity | 30 | 0.250 / 0.401 / 0.641 | 6.050 / 6.350 / 11.037 | 3.265 / 3.475 / 6.841 | 8.262 / 11.728 / 11.888 | 8.242 / 12.469 / 13.401 |
| RTX 5080 | options | 8 | 0.200 / 0.571 / 0.791 | 6.309 / 6.891 / 11.638 | 3.335 / 3.485 / 7.691 | 8.233 / 11.618 / 12.819 | 8.874 / 13.651 / 130.310 |
| RTX 5080 | options | 30 | 0.571 / 0.972 / 1.412 | 6.230 / 6.680 / 11.238 | 3.335 / 3.976 / 8.372 | 8.203 / 12.669 / 14.802 | 7.602 / 13.651 / 13.942 |
| GB10 | equity | 8 | 0.064 / 0.304 / 0.448 | 6.288 / 6.592 / 16.288 | 2.720 / 2.960 / 3.232 | 6.800 / 10.256 / 59.328 | 6.080 / 10.080 / 10.304 |
| GB10 | equity | 30 | 0.176 / 0.272 / 0.816 | 6.304 / 6.576 / 13.728 | 3.024 / 3.744 / 17.792 | 6.704 / 10.192 / 53.232 | 6.576 / 10.000 / 10.272 |
| GB10 | options | 8 | 0.192 / 0.768 / 1.120 | 6.544 / 7.008 / 13.648 | 2.704 / 2.976 / 3.648 | 6.880 / 17.952 / 55.776 | 6.224 / 11.088 / 11.360 |
| GB10 | options | 30 | 0.528 / 1.296 / 2.288 | 6.496 / 7.008 / 13.376 | 3.008 / 3.264 / 4.080 | 6.704 / 24.320 / 90.768 | 6.192 / 11.136 / 11.360 |

A single CPU thread had lower median latency at both packet sizes. Some
GB10 eight-key CPU minima were below timer resolution and recorded as
zero. The persistent kernel reduced closed-loop GPU latency. Open-loop
tails included long outliers. In the 30-key RTX 5080 Zipf option run,
44 submissions encountered a full queue during the 20,000-packet reload
replay. None were inside its 2,048-packet window. All replies were
checked in order.

Across 64 switches, publication never waited for the previous generation
and no switch packet encountered a full queue. The slowest first B
packet took 10.225 µs. Other packets near publication could take much
longer. For example, the eight-key RTX 5080 Zipf option window had a
130.310 µs p99.9 while the first B packet took 9.705 µs.

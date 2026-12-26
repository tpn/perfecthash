# Exact ticker routing on CUDA

Route a prepacked 64-bit symbol to its original 32-bit order-book ID.
The two synthetic directories reproduce the CPU and RTL ticker example.
One has 10,000 eight-byte equities. The other has 1,500,000 option series.
The application owns book state. An MPHF slot may change after a rebuild,
so every router stores the ID explicitly and checks the full key.

## Build and check

Use a CUDA-enabled PerfectHash SDK, C++17 and a toolkit with system-scope
`cuda::atomic_ref`. CMake checks this feature and requires CUDA 11.3 or
newer. Only CUDA 13.5 was tested. The GPU needs mapped host memory,
unified addressing, compute capability 7.0 or newer and stream-ordered
memory pools. From the repository root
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
Windows DLL staging and WDDM execution remain untested.

To enable cuCollections, add `-DCUCO_ROOT="$HOME/src/cucollections"` and,
if needed, `-DCCCL_ROOT="$HOME/src/cccl"` to the example configuration.
The build fetches nothing. Tested with cuCollections
`e7283ed941badd33cbffcf820bcc47a65545f07d` and CCCL
`c3366544195eabcff22be3ffa3e3b25f5ac7d8f6`.

CTest runs `cuda-hft-check` with 100 roots, plus `cuda-hft-bench-smoke`
with 10 roots and an incomplete final tile. A third test exercises the packet
CSV path across 1,027 packets. With Python 3.8 or newer available,
the smoke tests also parse the CSVs and check the blocking-launch guard.
Leave `CUDA_LAUNCH_BLOCKING` unset for the producer and GPU to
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
time columns. If a pass rounds to zero on the timer, it retains its
repeat count and reports only the undefined rate as `N/A`.
Input preparation, copies, construction and result checks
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
or a GPU reporting a kernel timeout, each launch has a 150 ms budget
and serves at most 512 packets. The arrival clock spans restarts. Startup
and drain happen outside the doorbell interval at chunk boundaries.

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
through the last A packet establish when A could be retired. This example
retains both allocations until the consumer exits.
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
| CPU | 0.147 | 0.067 | 0.087 | 0.191 | 0.026 | 0.053 |
| Packed16 | 82.64 | 35.70 | 77.70 | 19.81 | 5.45 | 12.59 |
| Split12 | 72.34 | 24.55 | 60.35 | 19.41 | 9.55 | 12.20 |
| Tag8 | 63.11 | 18.34 | 48.26 | 19.32 | 8.81 | 11.93 |
| Tag16 | 45.64 | 18.56 | 48.35 | 17.81 | 7.52 | 11.82 |
| Chm01 | 25.48 | 18.52 | 47.28 | 12.04 | 1.34 | 6.43 |
| Direct23 | 74.64 | 61.48 | 101.37 | 19.48 | 4.25 | 13.29 |
| cuco-map5 | 37.64 | 28.70 | 43.27 | — | — | — |
| cuco-map8 | 9.88 | 9.22 | 10.17 | — | — | — |

For uniform options, these are global → persist rates. RTX 5080 has
64 MiB of L2 and a 40 MiB set-aside limit. GB10 has 24 MiB and an
18 MiB limit. Only Split12 among these option layouts fits the entire
GB10 window. A partial window slowed multiple GB10 cases.

| Device | Router | Warm | After sweep |
|---|---|---:|---:|
| RTX 5080 | Packed16 | 35.70 → 35.69 | 24.90 → 35.00 |
| RTX 5080 | Split12 | 24.55 → 24.28 | 20.68 → 24.25 |
| GB10 | Packed16 | 5.45 → 3.51 | 4.77 → 3.43 |
| GB10 | Split12 | 9.55 → 8.41 | 7.71 → 8.68 |

Direct23 was fastest on warm uniform options on RTX 5080 despite its
128 MiB allocation. The probes only touch a subset of the grid.
After the sweep it fell to 18.22 Gprobes/s. On equities, staging Packed16
pilots or the entire index reached 69.50 or 69.87 Gprobes/s on RTX 5080
and 18.95 or 19.04 on GB10.

The following uniform option passes compare CPU / GPU host-observed ns
for Packed16. The first sampled GPU win was at 4,096 probes on both
devices. These runs assume the data and downstream consumer are already
on device. A feed with host I/O needs its own transfer and batching budget.

| Probes | RTX 5080 system | GB10 system |
|---:|---:|---:|
| 32 | 200 / 7,071 | 160 / 9,024 |
| 256 | 1,673 / 6,990 | 1,104 / 8,976 |
| 4,096 | 32,259 / 9,033 | 20,704 / 9,040 |
| 65,536 | 743,071 / 9,034 | 624,613 / 13,040 |
| 4,194,304 | 62,896,008 / 121,676 | 161,076,567 / 774,757 |

### Miss filtering and memory traffic

For uniform options on RTX 5080, the three numbers in each cell are
Split12 / Tag8 / Tag16. Rates are from uninstrumented global runs after
the cache sweep. Counters are from the same pass in separate Nsight
Compute 2026.4 runs. They include probe traffic. Even without the sweep,
profiled DRAM reads were nearly identical to the after-sweep counts.
These counters do not establish warm-cache residency. At 90% misses
both tag layouts reduced DRAM reads and improved after-sweep rates
slightly, even with the additional L2 read requests. At 10% and 50%,
Split12 was faster.

| Miss target | Gprobes/s | Million L2 read sectors | DRAM read MB |
|---:|---|---|---|
| 10% | 20.68 / 16.63 / 16.22 | 12.99 / 16.78 / 16.76 | 52.11 / 53.63 / 55.12 |
| 50% | 23.24 / 20.47 / 19.90 | 11.28 / 13.38 / 13.34 | 52.17 / 53.57 / 55.07 |
| 90% | 27.35 / 28.35 / 27.97 | 9.56 / 9.98 / 9.95 | 51.44 / 49.12 / 50.52 |

To reproduce with the cuco build, skip the 56 equity probe launches.
Take launch seven per method, the measured pass after the sweep.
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
| RTX 5080 | equity | 8 | 0.080 / 0.251 / 0.361 | 6.009 / 6.550 / 10.796 | 3.325 / 3.486 / 6.530 | 8.212 / 19.450 / 173.877 | 6.681 / 12.279 / 13.030 |
| RTX 5080 | equity | 30 | 0.250 / 0.500 / 0.812 | 6.040 / 6.540 / 11.057 | 3.275 / 3.475 / 7.211 | 8.172 / 11.708 / 11.899 | 8.283 / 12.469 / 13.961 |
| RTX 5080 | options | 8 | 0.200 / 0.571 / 0.801 | 6.160 / 6.520 / 10.967 | 3.315 / 3.465 / 6.410 | 8.183 / 13.321 / 396.529 | 8.032 / 13.270 / 13.541 |
| RTX 5080 | options | 30 | 0.571 / 1.021 / 1.603 | 6.229 / 6.671 / 10.526 | 3.265 / 3.465 / 7.011 | 8.222 / 13.230 / 382.037 | 7.412 / 13.551 / 13.791 |
| GB10 | equity | 8 | 0.064 / 0.304 / 0.448 | 6.240 / 6.480 / 8.256 | 2.672 / 2.880 / 3.184 | 6.865 / 51.313 / 201.410 | 6.704 / 10.000 / 22.176 |
| GB10 | equity | 30 | 0.176 / 0.304 / 0.816 | 6.256 / 6.544 / 9.744 | 2.976 / 3.216 / 3.520 | 6.768 / 50.049 / 159.969 | 6.592 / 10.145 / 11.872 |
| GB10 | options | 8 | 0.192 / 0.752 / 1.120 | 6.417 / 9.424 / 31.472 | 2.672 / 2.864 / 3.408 | 6.656 / 14.465 / 109.153 | 7.616 / 68.992 / 103.153 |
| GB10 | options | 30 | 0.544 / 1.408 / 2.368 | 6.464 / 6.960 / 13.904 | 3.024 / 3.232 / 3.360 | 6.720 / 27.200 / 101.265 | 6.560 / 11.120 / 11.456 |

A single CPU thread had lower median latency at both packet sizes. Some
GB10 eight-key CPU minima were below timer resolution and recorded as
zero. The persistent kernel reduced closed-loop GPU latency. Open-loop
tails included long outliers. Both GPUs reported a kernel time limit, so
these runs used 512-packet chunks. Each 20,000-packet replay switched
generations at packet index 10,002 in the reload case, without a restart
at publication. Its 2,048-packet window spans four chunk boundaries.

Across 64 switches, publication never waited for the previous generation
and no switch packet encountered a full queue. All replies were checked
in order. The slowest first B packet took 10.026 µs. In the eight-key
GB10 Zipf option run that packet took 8.144 µs, while the surrounding
window had a p99.9 of 103.153 µs. In the eight-key RTX 5080 uniform
equity reload at the same miss rate, 146 submissions encountered a full
queue, including 46 in the window. Its window p99.9 was 771.385 µs.

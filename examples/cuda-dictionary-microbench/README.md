# CUDA dictionary microbenchmarks

Which part of an exact static lookup limits throughput? This standalone
C++17 example separates arithmetic, dependent loads, cache residency and
probe divergence. It builds a CompactPilot image on the CPU and uses the
installed CUDA device view for tiled lookups. Every exact method returns
the original zero-based directory ordinal as its 32-bit payload, or
`UINT32_MAX` on a miss. The index alone cannot establish membership.

## Build

From the repository root with CMake 3.24+, a CUDA toolkit and a visible
GPU, run the following. With CMake 3.20–3.23 or a cross build, supply an
explicit architecture number instead of `native`.

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DPERFECTHASH_USE_CUDA=ON -DPERFECTHASH_ENABLE_INSTALL=ON \
    -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build/sdk --target install --config Release --parallel 8
cmake -S examples/cuda-dictionary-microbench -B build/dict \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build/dict --config Release
ctest --test-dir build/dict -C Release --output-on-failure
bench=build/dict/cuda-dictionary-microbench
```

Use CUDA 11.3 or later. The device-key API is a configure-time SDK
version check. The benchmark builds from host keys. On multi-config
generators use the Release subdirectory. On Windows put
the CUDA runtime on PATH. To include the two device-side map controls,
add `-DCUCO_ROOT="$HOME/src/cucollections" -DCCCL_ROOT="$HOME/src/cccl"`
when configuring the example. Both paths are local checkouts. Omit
`CCCL_ROOT` to use compatible toolkit headers. No downloads are required.
Tested on Linux with CUDA 13.5, cuCollections `e7283ed9` and CCCL
`c3366544`. Release and RelWithDebInfo include NVCC line information.

## Run

Leave `PERFECT_HASH_PILOT_CUDA` unset or set it to `0`. The fixture
rejects `1` because the GPU solver can change the partition geometry
used for comparison with the arithmetic kernels. CTest sets it to `0`.

```sh
"$bench" --method alu --repeats 25
"$bench" --method hops --keys 1500000 --queries 1048576
for n in 16384 262144 1500000 8000000; do
    q=1048576
    if [ "$n" = 8000000 ]; then q=8388608; fi
    "$bench" --method cache --keys "$n" --queries "$q"
done
for m in 0 10 50 99; do
    "$bench" --method probes --items 1 --options-roots 1500 --queries 1048576 --miss "$m"
    "$bench" --method probes --items 1 --options-roots 1500 --queries 1048576 --miss "$m" --zipf
done
```

Select a group, one method below, or `all` (default). Omit `--items` to
sweep 1, 2, 4 and 8 independent queries per lane. One block has 128
threads. Consecutive lanes read consecutive queries. The tile interleaves
independent pilot loads before resolving their slots. The SDK may read a
32-bit remap for an overflow candidate. Hop counts below describe the
ordinary path, excluding input and output.

| Group | Methods | Work measured |
|---|---|---|
| `alu` | `pilot1`, `pilot2`, `pilot12` | SplitMix64 and quadratic bucket skew, pilot scramble and 128-bit multiply fold, or both through the raw slot |
| `alu` | `msr`, `msrx`, `mulshrolate2rx` | MultiplyShiftR, MultiplyShiftRX or Mulshrolate2RX on already projected 32-bit input, returning two 16-bit vertices |
| `alu` | `contiguous`, `sparse` | Low limb of projection128, bits 17–48 or six parallel extraction stages selecting odd positions |
| `hops` | `hop1`, `hop2` | One direct 16-byte read using a supplied slot, or pilot byte then a packed 16-byte record |
| `hops` | `hop3`, `hop-tag16` | Pilot, full key, conditional payload or pilot, 16-bit tag, conditional packed record |
| `cache` | `packed`, `persist` | Native packed lookup with default policy or a persisting window covering only remaps and pilots |
| `cache` | `index`, `index-persist` | Same policy pair returning the unchecked MPHF slot, including on misses |
| `probes` | `packed`, `tag16` | Native packed lookup without or with an early negative filter. Every matching tag still requires full key equality |
| `probes` | `direct23-grid` | Grid-specific 23-bit bit-mask projection and 128 MiB direct LUT. Build rejects collisions and lookup checks all 64 bits |
| `probes` | `map50`, `map80` | Optional cuco::static_map with linear probing, one thread per probe, target loads 0.5 and 0.8. Select items 1 or omit the filter |

**Arithmetic.** Each rate launch runs 65,536 lanes with four independent
chains of 63 steps. Each latency launch runs one warp with a single
511-step recurrence per lane. Lane zero reports its last `clock64()`
interval per step, including feedback, salt and loop overhead. Use
`cycles_per_step` for latency and `gops` on rate rows for throughput.
Event rates on a single warp include launch overhead. Host arithmetic
checks the results. The synthetic pilot geometry fixes 15 partitions
of 27,473 buckets and 101,440 slots each, matching the tested 1.5M CPU
fixture. Check the reported dimensions when changing SDK versions.
Stage one retains the bucket XOR the low hash word.
Stage two takes a synthetic hash with its low byte as pilot and part zero.
The combined chain substitutes the low bucket byte for the pilot read.
These kernels make no dictionary reads. Operation counts include every
chain step. Rates exclude the final host verification.

**Matching footprints.** At fixed N the four hop controls have a common
budget equal to the sum of the index, 16N record bytes and 2N tag bytes,
each rounded to 32-byte sectors. Smaller layouts spread their records
or payloads evenly to the last available position using a fixed-point
stride. Thus the full build set spans the budget without a cold padding
allocation at the end. A particular trace can touch fewer sectors.
Each method consumes identical 16-byte (key XOR slot, slot) probes and
writes eight bytes (slot and book). Only hop1 uses the supplied slot
as its address. It is an oracle-assisted control. Hash work, address
arithmetic, conditional reads and coalescing also differ. Compare
register use, sectors and stalls before attributing a timing difference
to dependency depth alone.

The native methods read eight-byte probes and write four-byte answers.
`table_bytes` reports the layout under test, excluding probes, outputs,
construction buffers and unrelated allocations. For the map it includes
unused capacity. The access window requests hit ratio 1, subject to
hardware policy. The program checks limits, reports the reservation
to stderr, clears the window, resets persisting lines and releases the
set-aside between variants. This reset does not empty L2. Unsupported
windows and out-of-domain direct tables emit `N/A`.

**Traces.** `--keys` selects 1,000–8,000,000 keys (default 16,384).
`--options-roots R` selects 1,000R. The first 1,500 roots match the
[option directory](../hft-ticker-routing/symbols.hpp) in order. Larger
runs continue the three-letter sequence and disable the grid-specific
control. `--equities` selects the separate 10,000-symbol directory.
CompactPilot needs no projection mask. A fixed seed shuffles the miss
positions. The requested percentage rounds down to whole queries. A
negative changes the strike by one tick or sets the equity high bit.
Uniform and Zipf (exponent one, randomly permuted ranks) draw both
hits and negatives from the same popularity law. The empty map key
`UINT64_MAX` is excluded. Reproducibility of standard-library random
distributions assumes the same implementation.

The default is 262,144 queries with no misses and five measured launches
after one warmup. CSV reports operations per launch, mean CUDA event
milliseconds and billion operations/s. Every output is compared before
reporting a digest. The solver, uploads and map inserts are outside the
event interval. `--check` appends every member, zero and a searched
Tag16 collision to the random trace. Its miss percentage describes only
the random portion. CTest exercises all compiled methods including a
partial tile and a separate equity smoke case. Missing devices, insufficient
drivers and unavailable stream-ordered pools return 77. No timing gates
are used.

```sh
for tool in memcheck initcheck racecheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 99 "$bench" \
        --check --options-roots 4 --queries 8193 --miss 50 --zipf --repeats 1
done
```

## Inspect a launch

Use the architecture of the running binary. The example below targets
SM 12.0. Check metric availability with `ncu --query-metrics`. Some
devices expose only L2 system-memory fills in place of DRAM byte counters.
The preload shown works around a profiler teardown issue with Nsight
Compute 2026.4 and CUDA 13 on Linux. Adapt or omit it on other toolchains.

```sh
cuobjdump --gpu-architecture sm_120 --dump-sass "$bench" >dict.sass
cuobjdump --gpu-architecture sm_120 --dump-resource-usage "$bench" >dict.resources
metrics=smsp__inst_executed.sum,smsp__issue_active.avg.pct_of_peak_sustained_active
for stall in long_scoreboard short_scoreboard math_pipe_throttle mio_throttle wait; do
    metrics="$metrics,smsp__warp_issue_stalled_${stall}_per_warp_active.pct"
done
metrics="$metrics,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,lts__t_sectors.sum,dram__bytes.sum"
for mode in all none; do
    ncu --preload-library /usr/local/cuda/lib64/libcudart.so.13 \
        --profile-from-start off --cache-control "$mode" -o "dict-$mode" \
        --metrics "$metrics,inst_executed,thread_inst_executed_true,memory_l2_theoretical_sectors_global" \
        "$bench" --profile --method packed --items 1 --keys 1500000 --queries 1048576
done
ncu --preload-library /usr/local/cuda/lib64/libcudart.so.13 \
    --replay-mode range --cache-control none -o dict-range --metrics "$metrics" \
    "$bench" --profile-batch 16 --method packed --items 1 --keys 1500000 --queries 1048576
```

`--profile` brackets a single replay with profiler API calls after the
same untimed kernel. `all` flushes caches between passes. `none` allows
reuse but profiler replay can still perturb residency. The range uses
16 identical launches inside each pass to check steady state. Divide
traffic by the full number of operations in the range. Collect timings
in a **separate uninstrumented process**. Profiling suppresses timing
columns. Inspect the source page for executed opcode counts and compare
with the static dump. In particular check the pilot byte load and
`LDG.E.128` for packed records. The matched controls also load a 128-bit
input. A 32-byte sector request for a single byte at the SM need not
reach DRAM. Warp stall shares describe active warps and can overlap
useful issue in other warps.

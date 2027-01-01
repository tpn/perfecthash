# Three-dimension star join with RawDog PTX

Given three foreign-key columns, count facts that match all three distinct
dimensions and sum the three matched amounts. The first dimension also has
a category predicate. Keys are non-null unsigned integers. A hash slot
alone does not prove membership, so each probe compares the full key.

[RawDog](rawdog.hpp) asks `PhOnlineJitGetCudaPtxEx` for three uniquely named
device functions with baked 64-bit addresses. A single entry calls them in
order. A miss or a failed category check skips the remaining probes.
Each thread accumulates its matches. Shuffles reduce each warp's totals,
then one lane combines eight warp totals and issues two 64-bit atomic adds
per block. The kernel streams the fact columns once without writing
per-fact intermediates.

[NVRTC](nvrtc.hpp) compiles the same query in CUDA C++17 from three
`PhOnlineJitGetCudaSourceEx` fragments. Both modules belong to one context
and one set of immutable allocations. Rebuild them when addresses or table
contents change.

[The pipeline](pipeline.cuh) runs three successive joins followed by a
reduction. Each join updates a global array of slot and running amount
pairs, leaving a miss sentinel for rejected rows. The default baseline uses
`perfecthash::cuda::device_view`. Optionally, three half-full
`cuco::static_map` instances map keys to original rows for the same pipeline.

## Build and check

Use an SM 7.0 or newer GPU and a matching CUDA-enabled PerfectHash SDK with
the PTX emitter. For SM 7.0 and 7.2 use CUDA 12.x.
These commands build both from the repository root.
Set `CUDA_VISIBLE_DEVICES` to select one GPU.

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release \
    -DPERFECTHASH_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
    -DPERFECTHASH_ENABLE_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build/sdk --config Release --target install --parallel

cmake -S examples/cpp-cuda-rawdog-ptx-star-join -B build/star \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build/star --config Release
ctest --test-dir build/star -C Release --output-on-failure
export PERFECT_HASH_PILOT_CUDA=1
bench=build/star/star-join
compute-sanitizer --tool memcheck --leak-check full "$bench" 4194304 4096 half 1 warm compare
```

Pass `-DCUCO_ROOT=/path/to/cuCollections` at example configuration for the
optional baseline. Use headers compatible with the toolkit's CCCL.
With a multi-config generator use the executable under `Release/`. Keep
the SDK, toolkit and CUDA driver libraries on the loader path. CTest sets
the solver switch and serializes these cases on one GPU. Once the executable
loads, it skips with exit 77 if CUDA reports no device, an insufficient
driver or a stub driver, or if the GPU predates SM 7.0
(SM 7.5 with CUDA 13).
The half-hit tests also exercise unloading and reloading each module.
The filter tests exercise the profiler start and stop calls.

Six CTest cases cover both dimension sizes and hit, half and filter at
1,000,003 facts. Five more use 4,096-key dimensions. They run all three
modes at the compact threshold of 4,194,304 facts and repeat the warm
half-hit test one fact below and above it. The comparison tests include
a single fact, a one-row tail after a complete tile and clustered filters
that span many tiles.

The loop below also covers small grids and runs every mode on both sides
of the threshold. Each method checks its hit count and sum against the
CPU result. The loop stops on the first error.

```sh
(
    set -e
    for n in 1 257 4194303 4194304 4194305; do
        "$bench" "$n" 4096 hit 2
        "$bench" "$n" 4096 half 2 warm
        "$bench" "$n" 4096 filter 2
    done
)
```

## Pack selective joins

Pass `compare` after the trial to run up to two more four-pass plans alongside
the original methods. For example, compare a uniform 5% predicate
with the same fraction of hits concentrated in long runs.

```sh
"$bench" 10000000 4096 uniform5 15 first compare
"$bench" 10000000 4096 clustered5 15 first compare
```

[The packed plan](packed.cuh) probes four keys per lane with
`lookup_tile<4>`. Each probe bounds the slot and checks the original key.
In the first pass, four warp ballots identify the matches that also meet
the category threshold. A nonempty warp reserves one span with an atomic
add. Each lane counts the matches before it to find its output positions.
The pairs now hold fact indices and amounts. Later passes use those indices
to gather the next keys and update the pairs in place. The reduction ignores
misses. The order of pairs can vary, but the integer totals are exact.

With an SM 9.0 or newer device image built by NVCC 12 or later, the packed
passes use programmatic dependent launch. Each join lets its successor
start early. For small dimensions the next join copies its own immutable
index into shared memory before waiting for the previous grid. All reads
of the survivor count and pairs come after the wait. The scheduler decides
whether the grids overlap. Older targets use ordinary stream ordering.

[The streaming plan](stream.cuh) changes just the first pass. A ninth warp
issues TMA bulk copies of 1,024 keys into alternating shared buffers while
eight warps process the current tile. A partial tile uses bounded direct
loads. On SM 10.x with an SM 10.x image built by NVCC 12.8 or later,
`stream-clc` claims additional tiles by canceling pending blocks with
cluster launch control. Other supported images, including SM 9.0 and
12.0, use a shared global work counter (`stream-atomic`). The streaming
row is omitted on the ordinary launch fallback.

Compare `packed` and the streaming row with `view` at the same selectivity.
Packing saves the most intermediate traffic when many facts fail early.
At high selectivity, reservation, extra gathers and synchronization can
cost more than they save. Compare with the single-kernel methods too.

## Small dimensions

With 4,096 keys per dimension and at least 4,194,304 facts, RawDog uses
a compact copy if every category and amount fits in 16 unsigned bits.
The existing scatter launches also write a single 32 KiB allocation in
slot order. The first dimension packs the category above the amount in a
32-bit word. The other two store only 16-bit amounts. All three checks
still use full keys. The PTX payload working set shrinks from 96 to
32 KiB. Traffic depends on early exits, key reuse and cache behavior.
The original arrays stay available to the other methods. Allocating
the copy after the three PerfectHash tables preserves their allocation
order. The optional cuCollections maps are built later. The copy lives
through both module loads in a warm trial.

The compact kernel launches one wave of 256-thread blocks using the
driver's occupancy estimate. For staged kernels on compute capability
12.0 only, it requests a 25% shared memory carveout before querying
occupancy to leave more room for L1. The driver chooses the actual split.

The threshold is a conservative choice for this workload. Below it, or
when a field is too wide, RawDog uses the original `ld.global.nc.v2.u32`
loads and eight blocks per SM. Both small-table grids are capped at the
number of blocks needed to cover the facts once. The 2,097,152-key path,
NVRTC and the original pipeline keep their payloads and launch policies.

## Experiments

Each run checks count and sum after every launch sequence against a CPU
reference computed from the original rows. Use 1–100,000,000 facts and
1–1,000 repetitions. All three dimensions have the specified size.

```sh
for n in 1000000 10000000 50000000; do
    for dim in 4096 2097152; do
        for mode in hit half filter; do
            CUDA_CACHE_DISABLE=1 "$bench" "$n" "$dim" "$mode" 15
            "$bench" "$n" "$dim" "$mode" 15 warm
        done
    done
done
```

- `hit` joins every row. In `half`, odd rows miss exactly one dimension,
  rotating among all three. In `filter`, every key matches but only the
  first row in each group of ten has category zero and passes.
- `uniformN` and `clusteredN` accept a percentage from 1 through 100.
  All keys match. The first mode walks a permutation of 100 categories
  every 100 facts. The second groups each category into a run of 10,000
  facts, repeating after one million. Incomplete cycles can change the
  observed fraction. Read `hits` for the exact count.
- For 4,096 keys each PerfectHash block stages the packed pilot and remap
  index in shared memory. The PTX example adapts the SDK's global lookup
  fragment for those two loads, checking the expected instruction spelling.
  At 2,097,152 keys the indexes stay in global memory. Ordered keys and
  payloads always use global memory. Cache residency depends on the device.
- The default `first` trial inherits the driver's cache settings. `warm`
  first compiles, loads and unloads the identical query. A driver cache
  hit depends on the exact PTX, including addresses.

## Read the CSV

`dim_build_ms` measures all three builds through synchronization. PerfectHash
uses the online CUDA pilot solver, exports the packed indexes to the host,
uploads them and scatters keys and payloads into slot order. When enabled,
the compact allocation and extra stores are included in this shared time
for all PerfectHash rows. The pipeline also pays `scratch_ms` once for
its intermediate buffer. The comparison plans reuse that space with
one extra pair for counters. Their scratch time includes checking the
compiled target. Counter resets are included in query timing. Input
generation, common uploads, context
creation, verification and teardown are excluded.

`emit_ms` covers PTX stitching or C++ generation and NVRTC compilation.
`query_codegen_ms` includes that work plus driver module load and function
resolution, including any carveout and occupancy calls. RawDog runs before
NVRTC and can pay one-time driver initialization costs that the next module
avoids. `first_exec_ms` times the first result clear, launch sequence and
synchronization on the host. Their sum with setup
(`dim_build_ms + scratch_ms + query_codegen_ms + first_exec_ms`) is the
single-query `ad_hoc_total_ms`. Shared setup is charged once per alternative.

`kernel_exec_ms` is the median repeated CUDA event interval for one full
query, excluding the result clear. `k_vs_view` projects the first positive
integer K for which setup plus K kernel intervals beats the device-view
pipeline and stays ahead. Setup includes code generation. Zero means no
sustained win. This estimate excludes launch warmup and synchronization
overhead. The kernel comparison includes differences in payload layout and
launch geometry as well as fusion. For a single query compare
`ad_hoc_total_ms`, since compilation can dominate. Repeat with
representative data before choosing a plan.

## Measure DRAM traffic

```sh
ncu --profile-from-start off --cache-control none --clock-control none \
    --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum \
    "$bench" 50000000 2097152 hit 1 profile
```

Use the DRAM byte names listed by `ncu --query-metrics` on the target.
The profile windows cover only the repeated launches. Sum four kernels
for each pipeline and compare with one for each fused query in CSV order.
Uncontrolled caches allow reuse between operators. Device traffic includes
cache effects and can vary with other activity. Ignore profiler-run timings.

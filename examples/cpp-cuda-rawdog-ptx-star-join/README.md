# Fuse a three-dimension star join with RawDog PTX

Given three foreign-key columns, count facts that match all three distinct
dimensions and sum the three matched amounts. The first dimension also has
a category predicate. Keys are non-null unsigned integers. A hash slot
alone does not prove membership, so each probe compares the full key.

[RawDog](rawdog.hpp) asks `PhOnlineJitGetCudaPtxEx` for three uniquely named
device functions with baked 64-bit addresses. A single entry calls them in
order. A miss or a failed category check skips the remaining probes. Each
`ld.global.nc.v2.u32` gathers a category and amount. A thread accumulates its
matches, a warp reduces with shuffles, then one lane combines eight warp
totals and issues two 64-bit atomic adds per block. The kernel streams the
fact columns once without writing per-fact intermediates.

[NVRTC](nvrtc.hpp) compiles the equivalent CUDA C++17 kernel from three
`PhOnlineJitGetCudaSourceEx` fragments. Both modules belong to one context
and one set of immutable allocations. Rebuild them when addresses or table
contents change.

[The pipeline](pipeline.cuh) runs three successive joins followed by a
reduction. Each join updates a global array of slot and running amount
pairs, leaving a miss sentinel for rejected rows. The default baseline uses
`perfecthash::cuda::device_view`. Optionally, three half-full
`cuco::static_map` instances map keys to original rows for the same pipeline.

## Build and check

Use an SM 8.0 or newer GPU and a matching CUDA-enabled PerfectHash SDK with
the PTX emitter. These commands build both from the repository root.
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
compute-sanitizer --tool memcheck --leak-check full "$bench" 1000003 4096 half 1 warm
```

Pass `-DCUCO_ROOT=/path/to/cuCollections` at example configuration for the
optional baseline. Use headers compatible with the toolkit's CCCL.
With a multi-config generator use the executable under `Release/`. Keep
the SDK, toolkit and CUDA driver libraries on the loader path. CTest sets
the solver switch and serializes these cases on one GPU. Once the executable
loads, it skips with exit 77 if CUDA reports no device, an insufficient
driver or a stub driver, or if the selected GPU predates SM 8.0.
The half-hit tests also exercise unloading and reloading each module.
The filter tests exercise the profiler start and stop calls.

## Experiments

Each run checks count and sum after every launch sequence against a CPU
reference computed from the original rows. Use 1–50,000,000 facts and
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
uploads them and scatters keys and payloads into slot order. The pipeline
also pays `scratch_ms` once for its intermediate buffer. Input generation,
common uploads, context creation, verification and teardown are excluded.

`emit_ms` covers PTX stitching or C++ generation and NVRTC compilation.
`query_codegen_ms` includes that work plus driver module load and function
resolution. RawDog runs before NVRTC and can pay one-time driver
initialization costs that the next module avoids. `first_exec_ms` times
the first result clear, launch sequence
and synchronization on the host. Their sum with setup
(`dim_build_ms + scratch_ms + query_codegen_ms + first_exec_ms`) is the
single-query `ad_hoc_total_ms`. Shared setup is charged once per alternative.

`kernel_exec_ms` is the median repeated CUDA event interval for one full
query, excluding the result clear. `k_vs_view` projects the first positive
integer K for which setup plus K kernel intervals beats the device-view
pipeline and stays ahead. Setup includes code generation. Zero means no
sustained win. This estimate excludes launch warmup and synchronization
overhead. Repeat with representative data before choosing a plan.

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

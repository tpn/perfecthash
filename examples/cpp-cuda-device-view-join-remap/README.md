# Device-resident dimension lookup and dictionary remapping

Build a lookup table once, then map each probe key to the **original input
row**, including misses. The join also returns that row's payload. The default
methods write the final output in one kernel. The optional partition
benchmark groups probes before reading the dimension columns.

This example covers a distinct, non-null `uint64_t` dimension. The default
methods preserve probe order and duplicates. It does not implement a many-to-many join, SQL
null semantics or dictionary discovery. The dictionary is already known.
Use the [online CUDA driver](../cpp-console-online-cuda-nvrtc/README.md) to
compare solver and kernel compilation modes.

## Build and run

Use a CUDA-enabled PerfectHash SDK with `launch_bulk_lookup` in
`PerfectHashCudaDeviceView.cuh` and
the device-key API (`PhOnlineJitCreateTableFromDeviceKeys64Ex`,
`PhOnlineJitGetCudaDeviceTable` and `PhOnlineJitReleaseCudaTable`). Use
C++17, CUDA Toolkit 11.3 or newer and a GPU with stream-ordered memory
pools. The commands below use CMake 3.24 or newer to target the local
GPU. With CMake 3.20–3.23, replace `native` with
the CUDA architecture number. Run from the repository root.

```sh
cmake -S . -B build/sdk -DPERFECTHASH_USE_CUDA=ON \
    -DPERFECTHASH_ENABLE_INSTALL=ON -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build/sdk --config Release --target install --parallel

example=cpp-cuda-device-view-join-remap
cmake -S "examples/$example" -B build/join -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build/join --config Release
ctest --test-dir build/join -C Release --output-on-failure

bench=build/join/$example
"$bench" --keys 4096 --probes 1000000 --hit-rate 50 --dense
"$bench" --keys 200000 --probes 4000000 --hit-rate 1 --op join --stage global
```

On multi-configuration generators use the executable in the `Release`
subdirectory. The top-level test build also registers the example when
`BUILD_TESTING`, `PERFECTHASH_ENABLE_TESTS` and `PERFECTHASH_USE_CUDA` are
on. Run `ctest --test-dir build/sdk -C Release -R join_remap`. CTest marks
exit 77 as skipped if the device, driver or pool support is unavailable.
Python 3.7+ enables extra tests for colliding hashes, gaps and malformed
files.

On Windows, use the import library and DLL from the same SDK build.
The standalone build copies the SDK DLL and the selected toolkit's CUDA
runtime DLL when available. Put any additional runtime required by the
SDK on `PATH`. The [export check](cmake/CheckDeviceDll.cmake)
uses `dumpbin` or `objdump` to verify each selected SDK DLL without loading
it. Include the `cmake` directory when copying this example.
If a parent project adds this example with `add_subdirectory`, the parent
provides the CUDA runtime DLL for its executable directory or on `PATH`.

### Optional cuCollections controls

For the additional map and set references, point CMake at local source
trees. No external sources are fetched by this example. Tested with CUDA
13.5, cuCollections `d3f8e6129b2c56267ac6c419baf4bcd9395d7663` and CCCL
`1688744243a87466d58ced2a23d6bf8e243db36b`. The toolkit's CCCL can be
used instead when compatible with the chosen cuCollections headers.

```sh
cmake -S "examples/$example" -B build/join-cuco -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_PREFIX_PATH="$PWD/install" \
    -DCUCO_ROOT="$HOME/src/cucollections" -DCCCL_ROOT="$HOME/src/cccl"
cmake --build build/join-cuco --config Release
ctest --test-dir build/join-cuco -C Release --output-on-failure
build/join-cuco/"$example" --keys 31000 --probes 4000000 --op remap > remap.csv
```

## Compare direct and partitioned probes

Use `--method sweep` for `ordered`, `bag` and `wide`. Each runs a direct
control (suffix `1`) followed by the requested partition count, if larger.
The original `--method all` set and CSV columns stay unchanged.

```sh
"$bench" --op join --keys 8000000 --probes 40000000 --hit-rate 100 \
    --method sweep --partitions 32
"$bench" --op join --keys 8000000 --probes 40000000 --zipf \
    --method ordered --window 8388608 --partitions 16
"$bench" --op remap --keys 8000000 --probes 40000000 --hit-rate 100 \
    --method bulk --partitions 64
```

| Method | Result | Host check |
|---|---|---|
| `ordered` | Split row and payload at the input position | Compare each probe |
| `bag` | Same words in bucket order, including one sentinel per miss | Compare every payload and row multiplicity |
| `wide` | Original row and upper half of a sum over four 64-bit slot columns | Recompute the sum from the input row |
| `widebag` | Same four-column result as `wide` in bucket order | Recompute sums and check multiplicity |
| `bulk` | Known-member slots in pilot bucket order | Convert slots to rows and compare all counts |

`bulk` requires `--op remap` and all hits. Both `ordered` and `bag` support
remapping. Choose `--stage global`, `persist` or `auto` to control pilot
persistence. Generated probes default to uniform sampling. `--zipf`
samples rank `k` with probability proportional to `1/k` within the hit
and miss domains. Use the same input hash and hit rate for comparisons.

[partition.cuh](src/partition.cuh) reads the input once per pass and
places 16-byte records in pages. Each probe window reuses one workspace.
The second kernel reads those records in bucket order and checks the
full dimension key for joins. Cache residency depends on the hardware
and distribution. Time both kernels, including the metadata clear for
each window. Compare the same output, window and cache pressure.
`--partitions auto` estimates a count from the dimension and L2 sizes
for bag outputs. Ordered, Zipfian and known-member probes default to
direct lookup. Force a count to compare either path on your GPU.
`--partitions 1` skips the workspace. A window bounds the scratch space
and the output range touched by each scatter. The input and final output
still occupy the full batch. Bucket order restarts in each window.

## Follow one row

1. [main.cu](src/main.cu) uploads build and probe keys once. It adds a
   payload column only for `--op join` or `--op both`. Applications with
   device columns can supply their pointers directly in `Columns`.
   Use the current CUDA device, a common stream and a reusable mapped host
   control word. Keep borrowed inputs alive through the last consumer.
2. [pilot.cuh](src/pilot.cuh) passes the build pointer to
   `PhOnlineJitCreateTableFromDeviceKeys64Ex`. Its default allocator uses
   `cudaMallocAsync` on that stream. The solver waits internally for control
   decisions. No host copy of the keys or table image is needed during
   construction. The device descriptor borrows its storage from the handle.
3. In `packed` mode a scatter kernel uses unchecked lookup only for known
   members. Each destination is one aligned 16-byte `ulonglong2` with the
   full key and encoded value. In `split` mode the solver produces ordered
   keys and a slot-to-row permutation. Payloads stay in input order.
4. The packed probe calls `static_mphf_ref::lookup_tile` on four keys per
   lane. It checks the candidate range and matches the full key before
   accepting either half of the value. The split probe uses
   `perfecthash::cuda::device_view::find` and gathers by the recovered row.
   A hash slot alone never proves membership.
5. The output is a 32-bit row for `remap` or a 64-bit word for `join`.
   The join stores the row in the low 32 bits and the payload in the high
   32 bits. All bits set means a miss. The test payload is
   `(row + 317) * 2654435761` modulo 2³². Every method checks all outputs
   against the original rows on the host, outside the timers. Release the
   table on the same stream after its final use.

## Choose a reference and storage policy

| `--method` | Representation | What remains resident during probes |
|---|---|---|
| `packed` | CompactPilot and 16 bytes per slot | Index and packed slots |
| `tagged` | Packed plus 2 bytes per slot | Index, packed slots and fingerprints |
| `split` | CompactPilot and 12 bytes per slot | Index, ordered keys, rows and original payloads for join |
| `direct` | Known inclusive range up to 16 million positions | One output word per position, including holes |
| `map` | cuco static map at requested loads 0.4, 0.5, 0.7, 0.8 and 0.9 | Full key and encoded value per slot |
| `set` | cuco static set at load 0.5 | Hash and build row, original keys and payloads for join |

The optional `tagged` probe first checks a 16-bit fingerprint in a compact
side column. This can avoid reading a random packed entry on a miss. It
adds a dependent read on hits. A matching fingerprint always leads to
a full key comparison.

`--method all` includes all applicable controls. In the output `map4` means
load 0.4 and `set5` means load 0.5. The direct reference assumes known
minimum and maximum keys and checks the probe range before reading.
[references.cuh](src/references.cuh) uses a one-lane linear probe and one
slot per bucket. For the tested headers the default key hash is xxHash32.
The set stores a 32-bit hash alongside the original row like a distinct
join. Its probe compares full keys even on a fingerprint collision. This
models a single-column implementation without requiring libcudf.

`--stage auto` stages the CompactPilot index when it fits in dynamic shared
memory and the probe batch can amortize the per-block copies. Only the
pilots and remap move into shared memory. Use the descriptor's byte size,
including rounding and overflow entries, instead of a fixed bits-per-key
estimate. Each block uses a collective load, then processes multiple tiles.
Auto requires at least 1,024 probes per SM and a copy budget of at least
one index per SM. It limits the grid to one resident wave and the aggregate
copy size to the probe input bytes. A block handles up to 4,096 probes per
tile, so a short batch can still leave some SMs idle. Compare with
`--stage global` for such batches. The global path uses read-only loads and
requests a persisting L2 window when supported and the index fits the
device limits and 75% of L2. Every eligible reference gets the same
opportunity. The runtime may evict lines from these windows.

Use `--stage global` to disable staging and persistence for all methods.
`shared` forces the full index, `pilots` stages only pilot bytes and
`persist` requires a usable L2 window for CompactPilot. The forced modes
fail when the requested CompactPilot layout cannot be used. Other
references fall back to ordinary global loads. The CSV records the actual
storage mode. Compare forced modes on your own probe distribution.

## Inputs and interpretation

Run `--help` for switches. Generated keys cover a sparse 64-bit domain
unless `--dense` is supplied. Hit counts round down. Separate positive
`--seed`, `--build-seed`, `--hash-seed` and `--order-seed` values control
data, construction, cuco hashing and method order. For external data supply
three raw little-endian columns in this order.

```sh
"$bench" --files build.u64 probes.u64 original-rows.u32 --repeats 15
```

Build keys in files must be strictly increasing. Probes may be in any
order. Use zero-based build ordinals and `UINT32_MAX` for misses. The
reader independently checks each ordinal by binary search. Neither key
column may contain `UINT64_MAX`, the empty map key. Each column must have
between 1 and `INT32_MAX` entries. Use the input fingerprint to check
probe order when comparing runs on different standard libraries.

[benchmark.cuh](src/benchmark.cuh) primes each method and keeps freed
storage in the same CUDA pool. Before each construction it writes the
pressure buffer and waits for the stream, outside the setup timer, to
reduce input reuse between methods. For each operator and method, one
fresh construction produces two records with the same setup time.

- `setup_ms` is host wall time through stream synchronization. It includes
  method allocations, initialization, insertion or solving, permutation
  and cache policy setup. It excludes common input staging, validation,
  teardown and the initial warmup.
- `pass_*_ms` are individual CUDA event times after five warmups.
  `pressure_bytes=0` reuses the same input and output. The other row
  writes at least 128 MiB and twice the reported L2 size before each
  timed launch. This traffic is outside the event interval. It cannot
  guarantee eviction.
- `table_bytes` counts CompactPilot metadata. `logical_bytes` includes
  that index and all method-specific slot storage. `live_bytes` and
  `peak_bytes` measure used pool memory above the shared input, output
  and pressure buffers. Pool reservation and host memory are excluded.

Repeated launches on one construction are correlated. For crossover
estimates, repeat the process with independent seeds, keep paired
methods together and include setup. A projected win at K requires
`setup + K * pass` to be strictly smaller than the corresponding total
for every eligible alternative. Check the previous pass and confirm
with end-to-end timing. These isolated operator measurements cannot
predict a complete SQL query.

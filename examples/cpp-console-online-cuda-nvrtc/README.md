# cpp-console-online-cuda-nvrtc

Minimal C++ example and benchmark driver that:

1. builds a perfect hash table on CPU via `PerfectHashOnlineJit` (classic `Chm01`,
   `--bipartite`, `--fastrange`, or 8-bit sharded `--compact-pilot` `PilotMphf`),
2. requests the fragment-only generated CUDA lookup source,
3. uploads the table payload separately by default (`--embed-table-data` to inline),
4. composes specialized warp-striped coalesced device kernels (`direct`,
   persistent CTA `smem`, two-phase CTA-partitioned `twophase-smem` /
   `twophase-smem-coalesced`, `warpcache`, `split`, `blocksort`),
5. compiles the combined translation unit with NVRTC (`ptx` or `lto`), and
6. launches and verifies the kernel via the CUDA driver API (with optional L2
   access-policy-window persistence and `.cs` cache-streaming I/O).

It can run against:

- the built-in 64-bit sample domain,
- deterministic synthetic 64-bit domains (`--synthetic-keys <N>` — full-width
  non-downsized 64-bit SplitMix64 keys under `--compact-pilot`, or minimal-bit
  two-run 64-bit keys under `Chm01`), with optional random probe streams
  (`--probe-count <N>`), or
- raw little-endian `uint64_t` `.keys` files (`--keys-file <path>`, plus optional
  external `--probe-keys-file <path>` membership filtering).

## Build

### Linux/macOS

```bash
cmake -S examples/cpp-console-online-cuda-nvrtc \
      -B build/examples/cpp-console-online-cuda-nvrtc \
      -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit

cmake --build build/examples/cpp-console-online-cuda-nvrtc -j
```

### Local Tree Fallback

```bash
cmake -S examples/cpp-console-online-cuda-nvrtc \
      -B build/examples/cpp-console-online-cuda-nvrtc \
      -DPH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT=OFF \
      -DPERFECTHASH_ROOT=/path/to/perfecthash/build-verify-full

cmake --build build/examples/cpp-console-online-cuda-nvrtc -j
```

## Run

```bash
./build/examples/cpp-console-online-cuda-nvrtc/cpp-console-online-cuda-nvrtc \
  --synthetic-keys 14000 \
  --probe-count 16777216 \
  --hash mulshrolate3rx \
  --lookup-mode smem \
  --table-load-mode readonly \
  --items-per-thread 8 \
  --threads 256
```

### Optional Arguments

- `--keys-file <path>` / `--synthetic-keys <N>`
- `--probe-keys-file <path>` / `--probe-count <N>`
- `--max-keys <N>` / `--max-probe-keys <N>`
- `--hash <name>` (`multiplyshiftr`, `multiplyshiftrx`, `mulshrolate1rx`..`mulshrolate4rx`)
- `--compact-pilot` (`PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT`, ~2.55–2.62 bits/key sharded 8-bit `PilotMphf` supporting full-width 64-bit keys)
- `--fastrange` (`PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE | PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE`)
- `--bipartite` (`PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE`)
- `--build-threads <N>` (host CPU solver concurrency; `0` defaults to `min(16, hardware_concurrency)`)
- `--initial-resizes <N>` (pre-scale initial CHM01 vertex capacity via `PhOnlineJitSetCreateSeeds`)
- `--items-per-thread <N>` / `--threads <N>`
- `--iterations <N>` / `--warmup <N>`
- `--device <ordinal>`
- `--compile-mode <ptx|lto>`
- `--lookup-mode <direct|smem|twophase-smem|twophase-smem-coalesced|split|warpcache|blocksort>`
- `--table-load-mode <generic|readonly>`
- `--l2-persist <off|auto|on>` / `--l2-flush-mb <N>`
- `--stream-io`
- `--cpu-backend <none|rawdog-jit|llvm-jit|auto>`
- `--cpu-vector-width <1|2|4|8|16>` / `--cpu-strict-vector-width <0|1>`
- `--analyze-slot-reuse` / `--analysis-only`
- `--dump-fragment` / `--source-out <path>` / `--embed-table-data`
- `--csv` / `--csv-header`
- `--no-verify`

### Lookup Modes & Cache Controls

- `direct`: Warp-striped coalesced key loads (`tile_base + item * blockDim.x + threadIdx.x`)
  and hoisted multi-item MLP before table gathers (`slot_pair_from_key` for `Chm01`,
  `pilot_bucket_from_key` + `pilot_finalize_slot*` for `PilotMphf`).
- `smem`: Persistent-wave CTA dynamic `__shared__` table residency using
  `generated::load_table_to_smem` + `generated::index_from_key_smem` up to the
  device opt-in shared-memory limit (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`).
- `twophase-smem` & `twophase-smem-coalesced`: Two-phase CTA-partitioned `smem`
  streaming for `Chm01` tables larger than single-CTA shared memory. Phase 1 bins
  half-lookups by power-of-two table partition (`slot >> PART_SHIFT`); Phase 2
  loads each partition once into CTA `__shared__` memory and services its bin
  entirely on-chip (`twophase-smem` accumulates back into input order;
  `twophase-smem-coalesced` emits coalesced partition-ordered resolved values
  for order-insensitive join/aggregation consumers).
- `--l2-persist <off|auto|on>`: Configures a `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`
  pinning the device table buffer in L2 (`CU_ACCESS_PROPERTY_PERSISTING`). In
  `auto` mode, persistence activates only when
  `table_data_bytes <= min(persistingL2CacheMaxSize, 0.75 * l2CacheSize)` so
  oversized tables never thrash smaller unified-cache GPUs.
- `--stream-io`: Uses cache-streaming global PTX loads/stores (`ld.global.cs` /
  `st.global.cs`) for probe keys and output indices so large streaming batches do
  not evict L2-resident hash tables.

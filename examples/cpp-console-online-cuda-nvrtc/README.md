# cpp-console-online-cuda-nvrtc

This standalone C++17 driver times table construction and repeated GPU
lookups independently. Choose the solver and lookup implementation separately.

- The default CPU solver builds a `Chm01` table. `--cuda-solve` builds the same
  representation with GPU `Chm02` on the selected device. The CUDA solver
  and its tests require an SDK with hash ABI 3. Both solvers support
  `--bipartite` and `--fastrange`. Use one of these modes for literal key zero.
  `--compact-pilot` selects the separate `PilotMphf` bucket and pilot solver,
  which runs on the CPU by default.
- `--cuda-pilot` builds a CompactPilot table directly from a device column.
  It borrows the solver's packed table for GPU lookup and never builds a host
  table. An unsupported device or a failed CUDA solve is an error.
- The default `--compile-mode ptx` generates and compiles table-specific
  lookup code with NVRTC. `lto` adds a link step via nvJitLink. Both upload
  detached table data unless `--embed-table-data` is specified. With
  `--cuda-pilot`, they compile a kernel using
  [PerfectHashCudaDeviceView.cuh](../../include/PerfectHash/PerfectHashCudaDeviceView.cuh)
  and pass the device reference by value.
- `--compile-mode rawdog-ptx` uses
  [PhOnlineJitGetCudaPtxEx](../../include/PerfectHash/PerfectHashOnlineJit.h)
  to emit PTX for the selected GPU. If the SDK does not recognize a newer
  GPU target, the example retries with the `sm_80` baseline on SM 8.0 or
  later. The CSV `arch` field identifies the device. Use `--source-out` to
  see the PTX target. The CUDA driver compiles and loads the PTX via
  `cuModuleLoadDataEx`. This path skips NVRTC and nvJitLink.
- `--compile-mode rawdog-ptx-reusable` emits PTX that reads seeds, masks,
  offsets and sizes from the current table descriptor, passed by value.
  Tables that emit identical PTX can share the same compiled kernel.
- `--compile-mode rawdog-cubin` loads a [precompiled package](#offline-compilation)
  for the same descriptor-based kernel. It requires no runtime compiler.
- `--compile-mode aot` selects an nvcc-compiled kernel from
  [PerfectHashOnlineJitCudaRuntime.cuh](../../include/PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh).
  The kernel takes a descriptor by value and reads a detached table.
  The driver skips CUDA source generation, NVRTC, nvJitLink and explicit
  driver module loading for each table.

Choose among three key sources.

- the built-in 64-bit sample domain,
- deterministic synthetic 64-bit domains (`--synthetic-keys <N>` — full-width
  non-downsized 64-bit SplitMix64 keys under `--compact-pilot`, or minimal-bit
  two-run 64-bit keys under `Chm01` or `Chm02`), with optional random probe streams
  (`--probe-count <N>`), or
- raw little-endian `uint64_t` `.keys` files (`--keys-file <path>`, plus optional
  external `--probe-keys-file <path>` membership filtering).

## Build

Use CUDA Toolkit 12.0 or later. CMake enables the `ptx` and `lto` modes
by default when the `CUDA::nvrtc` and `CUDA::nvJitLink` targets are
available. This build links both libraries even when running another mode.
To build an executable without those dependencies, configure with
`-DPH_ONLINE_CUDA_ENABLE_NVRTC=OFF`. This requires a PerfectHash SDK
with `PhOnlineJitGetCudaPtxEx` and defaults to `rawdog-ptx` for host tables.
Without NVRTC, `--cuda-pilot` requires AOT and defaults to `aot`.

For an imported Windows SDK, provide the matching runtime DLL with the
import library. If a parent project stages a DLL with a different base
name, set `PERFECTHASH_ONLINE_JIT_RUNTIME_DLL` to that file so CMake can
verify the PTX exports.

The default `-DPH_ONLINE_CUDA_ENABLE_AOT=AUTO` checks for a working nvcc and a
PerfectHash SDK with the lookup header and descriptor API on each configure.
To restore automatic detection in a build directory with a cached `ON` or
`OFF`, configure it once with `-DPH_ONLINE_CUDA_ENABLE_AOT=AUTO`.
With an older SDK that provides the NVRTC APIs but lacks the AOT runtime,
automatic selection builds the NVRTC driver. Explicitly enabling AOT then
reports a configuration error. Use headers and libraries from the same SDK.
The driver lists and accepts `xorshiftmultiplyrx` and
`multiplyxorshiftmultiplyrx` only with SDKs that define their hash IDs.
The benchmark checks the library's hash ABI when the SDK exposes it.
The precompiled runtime also checks the descriptor's hash ABI before
selecting a kernel.
Set `-DPH_ONLINE_CUDA_ENABLE_AOT=OFF` to skip precompiled lookup kernels.

GPU construction is a separate opt-in. For a fetched build, add
`-DPERFECTHASH_USE_CUDA=ON` to the configure command below to use
`--cuda-solve` or `--cuda-pilot`. The CUDA solver requires compute capability
7.0 or later. Device-key construction also requires CUDA memory pool support.
For a local SDK, CMake checks for the device-view header and links a
small program against the `PerfectHashCuda` library beside the selected
online library. This also works with a parent project's imported
`PerfectHash::OnlineJit` target. If any selected configuration lacks the
three device-key functions, the example builds without `--cuda-pilot`.
Reconfigure after adding the CUDA library to an existing SDK.

On Linux, `--cuda-pilot` loads the configured solver library before the
build timer starts. Keep that library at its configured path and make
its dependencies available to the dynamic loader. CPU solving remains
available if the solver is missing.

A Windows SDK needs the import library and DLL for each selected build
configuration. For a local SDK, the [DLL checker](cmake/CheckDeviceDll.cmake)
uses `dumpbin` or `objdump` to verify the exports at configure time.
If a broken inspector disabled `rawdog-ptx` or `--cuda-pilot`, rerun CMake
with the appropriate cache override and the actual path to a working tool.

- For MSVC use `"-D_ph_dumpbin:FILEPATH=C:/path/to/dumpbin.exe"`.
- For a MinGW cross-build without `dumpbin` use
  `-DCMAKE_OBJDUMP:FILEPATH=/usr/bin/x86_64-w64-mingw32-objdump`.

The benchmark also checks the functions at run time. It loads the staged
solver DLL only for `--cuda-pilot`. For example, a CUDA 12 solver still
needs `cudart64_12.dll` with a CUDA 13 benchmark. When CMake can verify
the solver's exports and read its imports at build time, it copies the
extra runtime from beside the solver DLL if present. For a local SDK
with a custom runtime directory, set `PERFECTHASH_ONLINE_JIT_RUNTIME_DLL`
to the online DLL. CMake also checks that directory for the solver.
When the Windows staging helper is available, the example copies the
verified PTX runtime DLL beside the executable for each configuration.

When the solver and the benchmark import the same CUDA runtime DLL name,
supply a single version that provides the entry points both require.
Staging preserves the benchmark's runtime DLL. If the solver requires a
newer runtime, install a compatible version beside the executable.

If staging cannot verify the solver DLL, check that it exports the
device-key API. To replace a broken inspector, rerun CMake with the
explicit tool path above and rebuild. This also applies when the solver
is a target in the same build. If an extra runtime is missing, place
the matching DLL beside the executable yourself.
The optional solver load excludes the working directory and `PATH` from
its dependency search. A missing solver dependency leaves CPU solving
available.
Keep the `cmake` directory when copying this example. Without the runtime
staging helper, copy both the solver DLL and any extra runtime yourself.
For NVRTC device-key lookup,
keep the configured SDK, CUDA and libcudacxx include directories
available at run time.
Leave GPU construction and AOT off to build the example without nvcc.

Use native GPU code for the device under test to avoid the driver's PTX
fallback. With CMake 3.24+ the example selects `native` when nvcc's
`__nvcc_device_query` detects GPUs, the compiler supports every visible GPU,
native detection is enabled and no architectures were specified. Fetched
solver builds also require SM 7.0 or later on all visible devices for native
targeting.

Without native detection or an explicit target, the standalone example
targets SM 7.0 with PTX for newer GPUs when building the solver with
nvcc 12. Other compiler versions use the nvcc default. If a parent
CMake project declares or configures PerfectHash first, set
`CMAKE_CUDA_ARCHITECTURES` in that project before it configures the solver.
A parent that sets `CMAKE_CUDA_ARCHITECTURES=OFF` takes responsibility
for the compiler flags. With nvcc 12, pass a supported architecture
such as `-arch=sm_80` for Chm02. The default SM 5.2 cannot build it.
Use a fresh build directory when changing the GPUs visible to a
native build. Disable detection with
`-DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF`
or pass an explicit architecture such as `-DCMAKE_CUDA_ARCHITECTURES=120-real`.

### Linux/macOS

```bash
cmake -S examples/cpp-console-online-cuda-nvrtc \
      -B build/examples/cpp-console-online-cuda-nvrtc \
      -DCMAKE_BUILD_TYPE=Release \
      -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit

cmake --build build/examples/cpp-console-online-cuda-nvrtc -j
```

### Windows

With Visual Studio, add `--config Release` to the build command. The fetched
build stages its PerfectHash DLLs beside the executable, including
`PerfectHashCuda.dll` when enabled. Keep the benchmark's startup CUDA
runtime DLLs on `PATH`. With a local SDK, also add its runtime directory
to `PATH`.
Use separate output directories for fetched and local builds. A DLL left
beside the executable can take precedence over the SDK on `PATH`. For the
optional CUDA pilot builder, put the matching `PerfectHashCuda.dll` beside
the loaded PerfectHash DLL or the statically linked executable.

If the optional LLVM plugin uses shared LLVM, put the directory containing
`LLVM-C.dll` on `PATH` or place that DLL next to the plugin.

### Local Tree Fallback

Use matching headers and libraries from the same checkout. GPU solving
requires a library built with `-DPERFECTHASH_USE_CUDA=ON` and a loadable
`PerfectHashCuda` library. On Linux add its directory to `LD_LIBRARY_PATH`
if the runtime loader cannot find it.

On Unix the shared build prefers `PerfectHash`, then `PerfectHashOnlineCore`
and `PerfectHashOnline`. The finder searches by library name within an SDK.
For a checkout with both `build-verify-full/lib/libPerfectHash.so` and
`build/lib/libPerfectHash.so`, the former takes priority by default.
A name alone does not indicate CUDA support. If a checkout has multiple
builds, select the exact CUDA-enabled library with
`-DPERFECTHASH_ONLINE_JIT_LIBRARY=/path/to/build/lib/libPerfectHashOnlineCore.so`
or restrict the search to its build root as below.

```bash
cmake -S examples/cpp-console-online-cuda-nvrtc \
      -B build/examples/cpp-console-online-cuda-nvrtc \
      -DCMAKE_BUILD_TYPE=Release \
      -DPH_ONLINE_CUDA_NVRTC_USE_FETCHCONTENT=OFF \
      -DPERFECTHASH_ONLINE_JIT_INCLUDE_DIR=/path/to/perfecthash/include \
      -DPERFECTHASH_ROOT=/path/to/perfecthash/build-verify-full

cmake --build build/examples/cpp-console-online-cuda-nvrtc -j
```

## Run

Compare modes using a fixed solver seed and one CPU build thread.
Include the `ptx` and `aot` commands only if those modes were built.

```bash
bench=./build/examples/cpp-console-online-cuda-nvrtc/cpp-console-online-cuda-nvrtc
args=(--synthetic-keys 4096 --probe-count 1048579 --build-threads 1 --rng-seed 12345
      --table-load-mode readonly --csv-header)
"$bench" --compile-mode rawdog-ptx "${args[@]}" --source-out lookup.ptx
"$bench" --compile-mode ptx "${args[@]}"
"$bench" --compile-mode aot "${args[@]}"
```

For cold and warm driver cache measurements, use a fresh `CUDA_CACHE_PATH`
directory and repeat the same command with that directory. Keep the
emitted PTX identical across runs. `--warmup` only warms up kernel launches
after module loading.

For a fixed-size Chm02 search with an AOT-enabled driver, run

```bash
"$bench" --cuda-solve --fastrange --cuda-max-solve-attempts 4096 \
         --hash multiplyxorshiftmultiplyrx --synthetic-keys 4096 --compile-mode aot --csv-header
```

The next commands require an SDK with the descriptor API and a driver
built with AOT enabled. The first also requires a CUDA-enabled PerfectHash
library and a loadable `PerfectHashCuda` solver.

```bash
"$bench" --cuda-solve --cuda-max-solve-attempts 128 --compile-mode aot \
         --synthetic-keys 4096 --csv-header
"$bench" --compact-pilot --compile-mode aot --keys-file build.keys \
         --probe-keys-file mixed.keys --lookup-mode smem --csv-header
```

Run both lookup paths on a CUDA-built CompactPilot table with the device-key
API. The second command checks exact membership on external probes.

```bash
"$bench" --cuda-pilot --compile-mode ptx --synthetic-keys 4097 \
         --probe-count 8193 --csv-header
"$bench" --cuda-pilot --compile-mode aot --keys-file build.keys \
         --probe-keys-file mixed.keys --lookup-mode smem --csv-header
```

To run the GPU smoke tests, configure with
`-DPH_ONLINE_CUDA_NVRTC_TESTS=ON`, build, then run
`ctest --test-dir build/examples/cpp-console-online-cuda-nvrtc -C Release --output-on-failure`.
The same option registers the GPU-free runtime staging check. To run
it alone, use `ctest -C Release -R perfecthash.cuda.runtime_staging` in that build.
The RawDog PTX tests use a host solver and check full-width hits, misses,
repeated probes and partial tiles. Native builds with Python 3.8+, a
compatible `ptxas` and a reusable PTX SDK also check offline assembly,
cross-table reuse and package rejection. CMake checks the selected
toolkit for `ptxas` first and then searches `PATH`. An SDK with the CUDA
device-key API also enables GPU solver tests. All lookup tests require
a visible GPU.

This custom tiling example requires an NVRTC-enabled build.

```bash
./build/examples/cpp-console-online-cuda-nvrtc/cpp-console-online-cuda-nvrtc \
  --compile-mode ptx \
  --synthetic-keys 14000 \
  --probe-count 16777216 \
  --hash xorshiftmultiplyrx \
  --lookup-mode smem \
  --table-load-mode readonly \
  --items-per-thread 8 \
  --threads 256
```

### Offline compilation

Use an SDK that exports `PhOnlineJitGetCudaPtxSupportedFlags` and supports
`PH_ONLINE_JIT_CUDA_PTX_FLAG_PARAMETERIZED`. CMake checks imported libraries
before enabling the two reusable modes. The first command builds a table
on the CPU and emits PTX for SM 12.0. Replace
`120` with the target GPU's compute capability. The second command uses
Python 3.8+ and the CUDA Toolkit's `ptxas` on the build machine. The last
command loads the package on the target GPU with a different solver seed.

```bash
shape=(--synthetic-keys 4096 --build-threads 1 --lookup-mode direct)
"$bench" "${shape[@]}" --rng-seed 42 --compile-mode rawdog-ptx-reusable \
  --emit-only-sm 120 --source-out lookup.ptx
python3 examples/cpp-console-online-cuda-nvrtc/precompile.py lookup.ptx -o lookup.phcubin
"$bench" "${shape[@]}" --rng-seed 215 --compile-mode rawdog-cubin \
  --cubin lookup.phcubin --probe-count 1048579 --csv-header
```

`--emit-only-sm` skips GPU initialization, probe generation, launching
and timing. Specify `--probe-keys-file` to emit membership checks even
when the probe file is only available at runtime. Offline emission does
not read probe keys. It may open an existing file to check its identity.
An absent probe file is allowed. If permissions prevent the identity
check, choose an accessible path or the name of a missing probe file.
Use a separate output file for the package, including when
working with hard links.

The executable still needs its linked libraries. Leave GPU solving off, set
`PERFECT_HASH_PILOT_CUDA=0` for CompactPilot and omit CSV and analysis
options. Alternatively, run `rawdog-ptx-reusable` with `--source-out` on
the target GPU. Check that the PTX `.target` matches the exact device SM.
Reusable PTX can fall back to `sm_80` for newer devices. Native packages
require an SDK and assembler that support the exact target.
Pass `--ptxas /path/to/ptxas` to the Python helper if the
assembler is outside `PATH`. Only the resulting package is needed for
`rawdog-cubin` at runtime. Configure `-DPH_ONLINE_CUDA_ENABLE_NVRTC=OFF`
to remove the benchmark's NVRTC and nvJitLink dependencies.

The package contains the emitted PTX and a native cubin. Before loading
the binary the benchmark checks lengths, CRC-32 and an exact match with
the PTX it emits for the current table and device. It checks the kernel's
SM before launching. Use only packages from a trusted build. The checksum
detects accidental corruption and provides no authentication. A missing,
damaged or incompatible package fails without a PTX compilation fallback.

Keep the same lookup mode, items per thread, streaming and membership
settings. Direct lookup emits just the global-memory kernel. Shared-memory
lookup includes both kernels. The kernel still specializes the hash,
range operation, key and slot widths, extraction plan and pilot partition
strategy. Regenerate the package whenever the emitted PTX changes. The
number of threads per block can vary at launch.

### Optional Arguments

- `--keys-file <path>` / `--synthetic-keys <N>`
- `--probe-keys-file <path>` / `--probe-count <N>`
- `--max-keys <N>` / `--max-probe-keys <N>`
- `--hash <name>` (`multiplyshiftr`, `multiplyshiftrx`, `mulshrolate2rx`, `mulshrolate4rx`, `xorshiftmultiplyrx`, `multiplyxorshiftmultiplyrx`)
- `--compact-pilot` (`PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT`, 8-bit `PilotMphf` supporting full-width 64-bit keys). Sharded tables use about 2.65–2.68 bits/key, including rounding each shard up to a whole number of 64-slot occupancy words.
- `--cuda-solve` (`PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE`, GPU `Chm02` with Philox43210 and
  128 attempts, incompatible with `--compact-pilot`). This budget
  lets the solver try raw seeds every fourth attempt after 64 attempts.
  `--cuda-max-solve-attempts <N>` sets a positive attempt budget via
  `PhOnlineJitSetCudaSolveOptions`. The limit applies across all workers.
  The driver retains the selected primary context before solving and uses
  it for lookup. In exclusive-process mode it defers its own retention
  until lookup so older solvers can use their private context. Recent
  Chm02 builds automatically screen batches of Philox
  seeds on eligible problems (128 through 1,048,576 keys). Hardware,
  memory availability and solver options can select scalar GPU attempts.
  A successful solve alone does not establish that batching ran.
- `--cuda-pilot` implies `--compact-pilot`, accepts `direct` or `smem` with
  `readonly` loads, and requires `--cpu-backend none`. Omit `--cuda-solve`,
  `--hash`, `--build-threads`, `--rng-seed` and `--embed-table-data`.
  GPU construction and lookup use the same nonblocking stream on the
  requested device. Creation synchronizes for solver decisions.
- `--fastrange` (`PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE | PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE`)
- `--bipartite` (`PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE`)
- `--build-threads <N>` (solver concurrency, defaults to one GPU solver with `--cuda-solve` or `min(16, hardware_concurrency)` on CPU)
- `--rng-seed <N>` accepts an unsigned decimal 64-bit value. With
  `--compact-pilot`, zero selects the default base seed.
- Chm01 and Chm02 use fixed graph dimensions. CPU creation allows 4,096
  attempts by default. Exhaustion returns an error.
- `--items-per-thread <N>` / `--threads <N>`
- `--iterations <N>` / `--warmup <N>`
- `--device <ordinal>` (default 0, used by both explicit GPU solvers and GPU probing)
- `--compile-mode <ptx|lto|rawdog-ptx|rawdog-ptx-reusable|rawdog-cubin|aot>`
- `--emit-only-sm <N>` with `rawdog-ptx-reusable` and `--source-out`
- `--cubin <path>` with `rawdog-cubin`
- `--lookup-mode <direct|smem|twophase-smem|twophase-smem-coalesced|split|warpcache|blocksort>`
- `--table-load-mode <generic|readonly>`
- `--l2-persist <off|auto|on>` / `--l2-flush-mb <N>`
- `--stream-io`
- `--cpu-backend <none|rawdog-jit|llvm-jit|auto>`
  - Both CHM solvers support the same CPU backends. LLVM supports plain And.
    For bipartite and FastRange use RawDog, or `auto` with RawDog available.
- `--cpu-vector-width <1|2|4|8|16>` / `--cpu-strict-vector-width <0|1>`
- `--analyze-slot-reuse` / `--analysis-only`
- `--dump-fragment` / `--source-out <path>` / `--embed-table-data`
- `--csv` / `--csv-header`
- `--no-verify`

### Lookup Modes & Cache Controls

- `direct` computes several independent hashes before global table gathers
  (vertex pairs for `Chm01` and `Chm02`, pilot buckets and remapped slots for
  `PilotMphf`). NVRTC stripes keys across a warp using
  `tile_base + item * blockDim.x + threadIdx.x`.
- `smem` stages the table in each persistent CTA's dynamic shared memory up to the
  device opt-in shared-memory limit (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`).
  For host tables, `--table-load-mode readonly` selects read-only global
  gathers (`__ldg` in CUDA C++ or `ld.global.nc` in direct PTX). NVRTC
  also supports `generic` global pointer loads for these tables.

With `--cuda-pilot`, only `readonly` is supported. The direct device view
reads the index with `__ldg`. In shared-memory mode NVRTC uses
`load_to_smem` and AOT uses the runtime's table loader. Both use
asynchronous copies where available and read the staged index from
shared memory.

Both CHM solvers support additional NVRTC modes.

- `twophase-smem` and `twophase-smem-coalesced` stream tables too large
  for one CTA. Phase 1 bins half-lookups by power-of-two table partition
  (`slot >> PART_SHIFT`). Phase 2 stages each partition into shared
  memory for the CTAs assigned to its bin. `twophase-smem` combines
  and masks full MPHF indices in input order. `twophase-smem-coalesced`
  times binning and the coalesced gather without final pair reduction.
- `split` separates slot-pair hash computation
  (`compute_slots_kernel`) from `Assigned[]` table gathering (`gather_kernel`).
- `warpcache` deduplicates intra-warp
  `Assigned[]` slot requests via `__match_any_sync` + `__shfl_sync` (requires SM 7.0+).
- `blocksort` uses a shared-memory bitonic sort to deduplicate
  intra-block `Assigned[]` slot requests before table loads (`threads * items_per_thread * 2`
  must be a power of two).

#### Mode compatibility

- `rawdog-ptx`, `rawdog-ptx-reusable` and `rawdog-cubin` support
  `direct` and `smem`, with 1, 2, 4 (default) or 8
  items per thread, `readonly` table loads and optional `--stream-io`.
  It takes a detached table from Chm01, `--cuda-solve` or `--compact-pilot`.
  Omit `--embed-table-data` and `--cuda-pilot`. The latter returns a
  device-only handle and the PTX emitter requires a host table.
  The two PTX modes accept `--dump-fragment` and `--source-out`.
  The cubin mode requires `--cubin` and rejects both source options.
- `aot` supports `direct` and `smem`, with four items per thread and
  `readonly` table loads. When both key and index buffers are aligned
  to 16 bytes and streaming is off, each thread handles four consecutive
  queries using 128-bit transfers.
  Streaming I/O and less-aligned slices use striped scalar transfers.
  Direct membership checks also use striped loads and stores for
  multi-part 64-bit CompactPilot tables larger than the device's L2 cache.
  Index-only lookups on these tables still use the aligned vector path.
  Slot reuse analysis counts the last one to three queries separately
  when they follow vector transfers. In `smem` mode the runtime can stage several
  CTAs per SM, limited by the common occupancy of the kernels the plan can launch.
  This example passes its thread count explicitly. Callers that omit
  it let `Prepare` choose a staged block size for the batch. Direct and
  streaming lookups default to 256 threads. Staged streaming uses at
  most one CTA per SM. Other staged plans can exceed one CTA per SM
  when each gets at least two full tiles and total staging fits within
  the input key byte count.
  AOT rejects `--embed-table-data`, `--dump-fragment`, `--source-out` and
  incompatible tiling or load options.
  Use `direct` for tables larger than the opt-in shared-memory limit.
- `--compact-pilot` supports `direct` and `smem` (and `--cpu-backend auto` for host baselines).
- External `--probe-keys-file` device membership filtering (`0xFFFFFFFF` for
  non-members) is supported in `direct`, `smem`, and `twophase-smem`.

#### Cache controls

- `--l2-persist <off|auto|on>` configures `cudaLimitPersistingL2CacheSize` and
  `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` (`CU_ACCESS_PROPERTY_PERSISTING`) on
  detached global table buffers. Omit `--embed-table-data`. `on`
  fails explicitly if detached persisting L2 is unavailable, while `auto`
  activates only when `table_data_bytes <= min(persist_max, window_max, 0.75 * l2_bytes)`.
- `--l2-flush-mb <N>` streams a device-to-device `N` MiB copy before each timed
  iteration to evict non-persisting L2 lines and measure cold/multi-tenant L2 behavior.
- `--stream-io` uses cache-streaming global PTX loads/stores (`ld.global.cs` /
  `st.global.cs`) for probe keys and output indices so large streaming batches do
  not evict L2-resident hash tables.

### CSV timings and reuse

`--csv-header` prints a header and one result row. `--csv` prints just the row.
All modes use the same columns in the same order.
`table_variant` identifies the solver (`chm01-*`, `chm02-*`, `pilot-mphf`, or `pilot-mphf-cuda`).
`mode` records the selected `--compile-mode`.

| Field | Measurement |
| --- | --- |
| `build_input_ms` | With `--cuda-pilot`, allocate and upload the example's host build keys, then synchronize. An application with resident keys skips this step. |
| `cuda_max_solve_attempts` | Configured Chm02 budget. Zero for other solvers. |
| `build_ms` | Open the online context, configure the solver, create the table and read its metadata. For `--cuda-pilot`, time `PhOnlineJitCreateTableFromDeviceKeys64Ex` through stream synchronization, including optional output columns. Excludes driver initialization and the caller's primary context retention. |
| `table_export_ms` | Copy the detached payload and export its descriptor for AOT, reusable PTX and precompiled cubins. With `--cuda-pilot`, borrow and validate the device snapshot without copying the payload. |
| `emit_ms`, `compose_ms` | Generate the CUDA fragment and compose the benchmark translation unit. All RawDog GPU modes charge PTX emission to `emit_ms`. Only `rawdog-cubin` also charges package reading and validation to `compose_ms`. |
| `compile_ms`, `link_ms`, `module_load_ms` | NVRTC compilation, optional nvJitLink and explicit `cuModuleLoadDataEx`. For RawDog GPU modes only `module_load_ms` applies. It includes any driver JIT compilation for PTX. Offline `ptxas` time is excluded for `rawdog-cubin`, whose `image_bytes` measures the native binary. These and both source-generation times are zero for AOT. Its `fragment_bytes`, `combined_bytes` and `image_bytes` are also zero. |
| `alloc_ms` | Device allocations for probes, outputs, mode-specific buffers and detached host-table uploads. With `--cuda-pilot` the solver allocates its table and optional columns in `build_ms`. The estimate below excludes `alloc_ms`. |
| `table_h2d_ms` | Upload the detached payload. Already included in `h2d_ms`, which also includes probe and membership keys. |
| `kernel_avg_ms` | Mean CUDA event time for one pass over all probes, excluding warmups. |
| `kernel_setup_ms` | Prepare the AOT launch plan and call `cudaFuncGetAttributes` to include [lazy kernel loading](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html) before warmup. For NVRTC and RawDog GPU modes, resolve module functions, check the cubin target when applicable and configure launch geometry and shared memory. Excludes two-phase partition planning and phase-specific block counts. |
| `membership_setup_ms` | For external probes on a host table, build the slot-ordered key array on CPU and upload it. Only the upload overlaps `h2d_ms`. With `--cuda-pilot`, the solver produces those keys in `build_ms`. |
| `aot_cached_setup_ms` | Repeat AOT plan preparation and the attribute query in the same context with the kernel resident. Zero for the other modes. |

Set `CUDA_MODULE_LOADING=LAZY` to measure first-use kernel loading in
`kernel_setup_ms`. With eager loading, CUDA can load the kernel during
context initialization before that timer starts.

For `--cuda-pilot`, both `table_h2d_ms` and `membership_setup_ms` are zero.
By default the build also emits a 32-bit slot-to-row permutation for
verification. This adds four bytes per build key to the reported logical
device footprint. During `verify_ms` the driver downloads only that
permutation, checks it is bijective, and reconstructs the expected keys
from the original host input. No table or ordered keys are downloaded.
`--no-verify` omits this column and check. To include input staging in
a host-origin setup estimate, add `build_input_ms` once.

Use `PERFECT_HASH_PILOT_CUDA=0` for the CPU CompactPilot baseline.
In a CUDA-enabled SDK with the optional GPU pilot builder, setting it to
`1` requests that builder for the host-table `--compact-pilot` route.
The explicit `--cuda-pilot` route is independent of this setting.
The host-table builder uses the current CUDA runtime device before the
benchmark selects its lookup context. Set `CUDA_VISIBLE_DEVICES` to a single GPU and use device 0 for
both phases. Any CUDA initialization performed by the pilot builder
counts toward `build_ms`.

Compare to [cuco::static_map](../cpp-console-cuco-static-map-bench/) using
identical build and probe files. External probes check exact membership
even when all probes hit. Use the default `--l2-persist off` and no L2
flush for this comparison.

The formula compares selected setup costs and steady-state probes.
PerfectHash uses wall time for construction, including internal allocations
and graph verification. Membership setup includes temporary storage and
permutation checks. The cuco benchmark uses CUDA events for build-key
upload, pair preparation and insertion. It creates and initializes the map
before timing and can load its lookup kernel during warmup. Both estimates
exclude driver and primary context startup, separate probe buffer allocation
and upload, cache configuration, CPU baselines and final result verification.
Excluding `alloc_ms` also omits the device allocations for the detached
table and ordered membership keys. This can lower the estimated pass count
for PerfectHash. The omitted cuco costs can raise it.

For the first table, the estimate includes any lazy loading of the
precompiled kernel. For a subsequent table using the same specialization
in the same context, substitute `aot_cached_setup_ms` for `kernel_setup_ms`.

```text
setup = build_ms + table_export_ms + emit_ms + compose_ms + compile_ms
        + link_ms + module_load_ms + kernel_setup_ms + table_h2d_ms
        + membership_setup_ms
PerfectHash(K) = setup + K * kernel_avg_ms
static_map(K) = cuco.build_ms + K * cuco.lookup_avg_ms
```

For a faster PerfectHash probe, the first positive pass count that recovers
the setup cost is
`max(1, ceil((setup - cuco.build_ms) / (cuco.lookup_avg_ms - kernel_avg_ms)))`.
When PerfectHash starts more expensive and probes no faster, reuse cannot
recover that difference.

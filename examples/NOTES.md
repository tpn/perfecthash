# Examples Project Notes

## Objective
Build a new example project rooted in `examples/` that demonstrates a minimal C++ CMake console application using PerfectHash online mode with RawDog JIT to generate a runtime perfect hash table for 32-bit keys.

## User Requirements (Captured)
- Use CMake to find and consume the online + RawDog runtime.
- Target the smallest shippable runtime artifact (`.so` / `.dylib` / `.dll` + `.lib`, or static `.a` / `.lib` where needed).
- Keep architecture-specific behavior clean: `x86_64` builds should only carry x86_64 hash/JIT routines, and `arm64` builds should only carry arm64 hash/JIT routines.
- Work across Windows, Linux, and macOS.
- Work across mainstream compilers (MSVC, clang-cl, Clang, GCC, AppleClang).
- Treat this as a human-readable and LLM-ingestable reference integration.

## Current Technical Observations
- Existing online-related CMake targets already exist: `PerfectHashOnline`, `PerfectHashOnlineStatic`, `PerfectHashOnlineCore`, and `PerfectHashOnlineCoreStatic`.
- `PerfectHashOnlineCore` excludes `ChmOnline01.c` (LLVM-heavy path), which makes it the leading candidate for the smallest RawDog-focused runtime.
- RawDog availability and arch macros are already wired in the core build (`PH_HAS_RAWDOG_JIT`, `PH_RAWDOG_X64`, `PH_RAWDOG_ARM64`).
- The root project currently installs targets but does not yet export an installed CMake package config for downstream `find_package(...)`.

## Working Assumption
Start with `PerfectHashOnlineCore` / `PerfectHashOnlineCoreStatic` as the baseline runtime to ship for this example, and verify by:
- dependency surface (no LLVM runtime dependency),
- binary size comparisons,
- successful runtime JIT path using `PERFECT_HASH_TABLE_COMPILE_FLAGS` with `Jit=TRUE` + `JitBackendRawDog=TRUE`.

## Proposed Example Layout
- `examples/AGENTS.md`: local agent workflow guardrails for this subtree.
- `examples/NOTES.md`: evolving architecture/design decisions.
- `examples/LOG.md`: append-only execution log.
- `examples/TODO.md`: actionable task tracker.
- `examples/cpp-console-online-rawdog-jit/`: standalone C++ CMake project.

## Planned Implementation Phases
1. Ledger setup and planning docs.
2. Define downstream CMake discovery contract for online/RawDog-JIT runtime.
3. Create minimal console example that loads/provides a 32-bit key set, creates a table via online API, compiles the table with the RawDog JIT backend, and validates lookup uniqueness.
4. Add platform-aware CMake logic for Windows/Linux/macOS and x86_64/arm64 routing.
5. Add verification notes and copy/paste build instructions for each platform/compiler family.

## Open Questions To Resolve During Implementation
- Preferred external `find_package` UX: `find_package(PerfectHash CONFIG REQUIRED)` (if we add package export), or `find_package(PerfectHashOnline REQUIRED)` via a module in `examples/`.
- Whether the sample should default to shared or static linking for easiest cross-platform adoption.
- Whether to include a tiny generated key dataset in-tree or build keys at runtime in code.

## Current Direction (2026-02-27)
- Added a new slim public header: `include/PerfectHash/PerfectHashOnlineRawdog.h`.
- Added a new wrapper implementation: `src/PerfectHash/PerfectHashOnlineRawdog.c`.
- Wrapper API hides internal COM-style interfaces and exposes a compact C API for:
- open/close online context,
- create 32-bit table,
- compile table with RawDog JIT flags,
- index 32-bit keys,
- release table.
- Enabled RawDog compile flow for `PH_ONLINE_CORE_ONLY` builds by routing
  core-only JIT compile stubs through RawDog paths when requested.
- Enabled RawDog compile defines for `PerfectHashOnlineCore` targets in CMake.
- Example project name is now fixed as `cpp-console-online-rawdog-jit`.
- The console example handles `PH_E_NOT_IMPLEMENTED` from RawDog JIT as a
  host/table capability fallback and still verifies index uniqueness via
  non-JIT indexing.

## PH_E_NOT_IMPLEMENTED Investigation (2026-02-27)
- Reproduced the issue on x64 AVX-512 host with `--hash mulshrolate4rx --vector-width 16`.
- Enabled RawDog JIT CPU tracing and confirmed host detection is healthy:
  `AVX=1`, `AVX2=1`, `AVX512F=1`, `OSXSAVE=1`, valid `XCR0`.
- Root cause is vector kernel availability for specific hash + vector-width
  combinations (notably `mulshrolate4rx` under default
  `PH_RAWDOG_VECTOR_VERSION=3`), not ISA detection failure.
- Mitigation added in slim API wrapper: compile retries smaller vector widths
  before returning `PH_E_NOT_IMPLEMENTED`, which keeps RawDog JIT enabled when
  at least scalar JIT codegen is available.

## Dual-Backend Console Example (2026-02-27)
- Added `include/PerfectHash/PerfectHashOnlineJit.h` and
  `src/PerfectHash/PerfectHashOnlineJit.c` as a slim public online API that
  supports both RawDog JIT and LLVM JIT backends.
- Added a second C++ CMake sample:
  `examples/cpp-console-online-jit/`.
- New sample supports `--backend rawdog-jit|llvm-jit|auto`.
- Default hash for the console flow is `mulshrolate2rx`.
- Finder module (`FindPerfectHashOnlineJit.cmake`) resolves both:
- `PerfectHashOnline` runtime (main API surface),
- `PerfectHashLLVM` runtime (needed for LLVM JIT backend use).

## CI Matrix Coverage For Examples (2026-02-27)
- Linux, macOS, and Windows workflows now build and execute:
- `cpp-console-online-rawdog-jit`
- `cpp-console-online-jit` in both backend modes:
  `--backend rawdog-jit` and `--backend llvm-jit`.
- This gives platform-matrix coverage for the minimal RawDog-JIT runtime path
  and the dual-backend path.

## SQLite Online JIT Integration Direction (Draft, 2026-02-27)
- Reviewed upstream sqlite planner/virtual-table internals to identify the
  lowest-risk integration seam:
- `sqlite/src/where.c` (`xBestIndex` planning/loop costing hooks),
- `sqlite/src/vtab.c` (module lifecycle and registration),
- `sqlite/ext/misc/series.c` (reference virtual table implementation style).
- Chosen first strategy: integrate PerfectHash as a virtual table module
  backed by an in-memory perfect hash index for 32-bit keys, instead of
  patching sqlite core planner internals in v1.
- Planned A/B benchmark modes:
- baseline join (`fact` + `dim` with sqlite B-tree index),
- PerfectHash virtual-table join (`fact` + `dim_ph`),
- backend variant toggle (`rawdog-jit` vs `llvm-jit`) for the PerfectHash path.

## SQLite Online JIT Prototype Implemented (2026-02-27)
- Added `examples/sqlite-online-jit/` CMake project with vendored sqlite
  amalgamation (`3.51.2` / `3510200`).
- Implemented `perfecthash` sqlite virtual table module in
  `src/perfecthash_vtab.cpp`.
- Module builds a PerfectHash table from sqlite source table rows
  (`source_table`, `key_column`, `value_column`) and serves lookup rows via:
- `xBestIndex` equality planning on key,
- `xFilter`/`xColumn` point-lookup fast path backed by `PhOnlineJitIndex32()`.
- Implemented benchmark runner in `src/main.cpp` with direct A/B execution:
- baseline sqlite join against B-tree path,
- PerfectHash virtual-table join using selectable backend
  (`rawdog-jit`, `llvm-jit`, `auto`).
- Added result parity check (baseline sum must equal PerfectHash sum) and
  reported average runtime + speedup.

## SQLite Permutation Matrix Expansion (2026-02-27)
- Expanded sqlite benchmark runner to compare full permutations of:
- backend: `rawdog-jit`, `llvm-jit`,
- hash function: all curated 32-bit hashes,
- vector width: `1`, `2`, `4`, `8`, `16` (including AVX-512 width `16`).
- Matrix mode is now the default when no single-run override flags are passed.
- Added strict vector-width compile support to slim online API:
  `PhOnlineJitCompileTableEx(..., Flags, EffectiveBackend, EffectiveVectorWidth)`
  with `PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH`.
- sqlite virtual-table integration now records and reports per-run compile
  metadata:
- requested/effective backend,
- requested/effective vector width,
- compile HRESULT,
- JIT enabled/disabled state.

## Windows Runtime Packaging (2026-11-18)
- `PerfectHashLLVM` has no link or load dependency on `PerfectHash`. It reaches
  its host through the table it is handed. Deploy `PerfectHashLLVM.dll` alone
  beside a statically linked executable; `LLVM-C.dll` is still found beside the
  plugin or on `PATH`.
- A plugin and an `LLVM-C.dll` in the same directory are still treated as one
  bundle by the finder, so a nested or excluded SDK cannot supply half of it.
- The three modules in `<example>/cmake/` stay as per-example copies so that an
  example copied out of the tree keeps working. They must be byte-identical.
  Per-example choices belong in that example's `CMakeLists.txt`:
  - `PH_ONLINE_JIT_LIBRARY_NAMES`: preferred online library names, in order.
    `cpp-console-online-jit` prefers `PerfectHashOnlineCore`;
    `sqlite-online-jit` prefers `PerfectHashOnline`.
  - `PH_ONLINE_JIT_HEADER_NAMES`: accepted spellings of the public header.
  - `PH_ONLINE_JIT_HEADER_SUFFIXES`: extra `PATH_SUFFIXES` for that header.
- Staging is a custom command whose output is
  `<output dir>/<example>.runtime.stamp`. Its dependencies are the selected
  DLLs, `StagePerfectHashRuntime.cmake`, and
  `CMakeFiles/perfecthash-runtime/<config>.selection`, which CMake rewrites only
  when the selected files or the destination change.
- Assumption: the stamp directory is the target's `RUNTIME_OUTPUT_DIRECTORY`,
  or the build directory, plus the configuration name for multi-config
  generators. With a per-configuration or generator-expression output
  directory the stamp lands elsewhere; staging still follows its dependencies,
  but deleting the real output directory no longer triggers it.
- Known limit: deleting one staged DLL by hand does not stage again. Build
  `<example>-runtime` after deleting the stamp, or clean, to force it.
- The selected files go to `DEPENDS` as one quoted list. Each configuration's
  files sit inside one generator expression, and an unquoted list would split it
  at the semicolons.
- Validation status: Linux x86_64 and Windows ARM64 verified locally. Windows
  x64 and macOS are covered only by hosted CI and were not run locally.

## CUDA NVRTC Runtime Lookup Driver (`cpp-console-online-cuda-nvrtc`, 2026-12-12)
- `PhOnlineJitCreateTable64Ex` produces tables with `OriginalKeySizeInBytes == 8` (downsized to 32-bit for `Chm01`, or full 64-bit for `PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT`). Host CPU baselines therefore dispatch through `PhOnlineJitIndex64Batch` (`Chm01` compiled `rawdog-jit` / `llvm-jit`) and `PhOnlineJitIndex64BatchPrefetch` (`PilotMphf`), applying `ordered_build_keys` membership filtering when `--probe-keys-file` is active.
- Synthetic `Chm01` 64-bit keys (`--synthetic-keys <N>`) use a 4-round Feistel permutation within the exact minimal bit budget `ceil(log2(N + 1))` split across two non-adjacent bit-runs (`<< 4` and `<< 36`), exercising device 64-to-32 bit-run downsizing while avoiding exhaustive `C(32, k)` subset-mask searches at multi-million-key scale.
- `--l2-persist auto` enables `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` only on detached global tables when `table_data_bytes <= min(persist_max, window_max, 0.75 * l2_bytes)`, preventing cache thrashing on unified-L2 devices when tables exceed safe set-aside capacity; `--l2-persist on` fails explicitly if persistence cannot be activated or if `cudaDeviceGetLimit(cudaLimitPersistingL2CacheSize)` reports zero effective set-aside, and restores the prior `cudaLimitPersistingL2CacheSize` value on teardown or stream attribute failure.
- Validation status: Verified end-to-end across Linux x86_64 (GeForce RTX 5080, SM 12.0), Windows 11 x64 (GeForce RTX 5090, SM 12.0, MSVC + CUDA), Linux ARM64 (GB10, SM 12.1), and WSL2 ARM64 (SM 12.0 and SM 10.3).

## Compact pilot sizing (2026-12-13)
- Sharded tables target 3.64 keys per pilot byte and 98.6% slot occupancy. The packed cost is `(8 * TotalBuckets + 32 * RemapCount) / NumberOfKeys` bits/key. Rounding each shard to 64 slots affects the remap length. The occupancy bitmap is temporary.

## Precompiled CUDA lookup in `cpp-console-online-cuda-nvrtc` (2026-12-12)

- `--cuda-solve` selects Chm02 for table creation. `--compile-mode aot` selects the lookup implementation independently. CompactPilot retains its bucket and pilot solver.
- `src/aot.cu` instantiates `PerfectHashOnlineJitCudaRuntime.cuh` with four items per thread. Direct lookup uses read-only table loads. Shared lookup stages the table in each CTA and caps the grid at the SM count. Both check original-width keys for external probe streams.
- AOT has no NVRTC or explicit module-load step. The driver charges lazy kernel loading to `kernel_setup_ms`. Use `aot_cached_setup_ms` only to estimate repeated preparation with the same kernel resident.
- The [benchmark README](cpp-console-online-cuda-nvrtc/README.md) defines the setup and probe costs for comparisons with `cpp-console-cuco-static-map-bench`. Use identical external probe files and check the setup exclusions before interpreting a crossover.
- The shared SDK finder keeps the full library as the first default on Unix. With CPU and CUDA builds in one SDK, use `PERFECTHASH_ONLINE_JIT_LIBRARY` to choose the CUDA library explicitly.
- Automatic architecture selection applies to the solver and the AOT driver independently of which lookup implementation is enabled.
- Visual Studio needs the CUDA build integration for its selected toolset. Its isolated CMake language check runs before enabling CUDA. Other generators probe nvcc with the selected host compiler and flags.
- The precompiled lookup uses the public hash ID from the same SDK as the library. Its value can differ from the internal raw table hash ID.
- Chm02 resets its attempt counter on resize. The example uses the SDK default of 128 attempts per graph size to allow the periodic raw seed draws starting at attempt 68.
- The SDK added XorShiftMultiplyRX and MultiplyXorShiftMultiplyRX together without changing the hash ABI version. The benchmark checks the selected header before offering them.
- The standalone example selects its fetched solver architecture. A parent that declares PerfectHash first can configure the dependency before the example checks nvcc, so it must set the architecture before that step.
- When a parent declares PerfectHash through FetchContent, check for the solver target after configuration. The CPU library can be available even when CUDA was requested and no compiler was found.
- A numeric solver architecture below SM 7.0 can come from a CUDA 12 parent that enabled CUDA before selecting an architecture. Diagnose it on the fetched target and leave the parent's architecture list intact.
- With `CMAKE_CUDA_ARCHITECTURES=OFF` a parent can supply its own `-arch` or `-gencode` flags. Keep that path available to solver builds targeting SM 7.0 and newer.
- Older Chm02 solvers create a private CUDA context. In exclusive-process mode the benchmark defers retaining the primary context until the solve finishes. Recent solvers share the primary context and can test a batch of seeds.
- Set `PERFECT_HASH_PILOT_CUDA=0` to reproduce CPU CompactPilot measurements. For the optional CUDA builder, expose a single GPU so that construction and lookup use the same device.
- CMake checks CUDA in a separate project that does not inherit `CUDAToolkit_ROOT`. For solver-only builds, pass the toolkit compiler to this check when the caller and generator have left the compiler unspecified.
- A usable NVRTC toolkit can lack the static runtime needed for nvcc compiler identification. Retry normal discovery only after an automatically selected compiler fails the check.

## Device-resident joins and CUDA solving

- The join example defines a hit by equality of the original 64-bit key. `static_mphf_ref::lookup_tile` supplies packed slot candidates. `device_view::find` checks the separate ordered-key column in the split layout. Return original build ordinals in either layout.
- Stage the index once per resident block when its actual size and the probe count justify it. Keep packed entries in global memory. Compare automatic and forced global loads on the same inputs. Neither a stream policy nor a pressure sweep guarantees a particular cache state.
- In the online benchmark, `--cuda-pilot` starts from device keys and borrows the device table through its last use. The host-table `--compact-pilot` path retains its export and CPU comparison options.
- On Windows, load the staged CUDA solver DLL for device-key construction before starting the build timer. The driver and solver may depend on different CUDA runtime DLLs.
- The CUDA join and NVRTC examples each ship `cmake/CheckDeviceDll.cmake` so a standalone copy checks its own SDK. Keep the two files identical.
- On Linux, resolve the optional device-key API from the solver chosen at configure time. On Windows, retain the executable's CUDA runtime when both imports use the same DLL name.

## Fixed-size CUDA console searches

The optional `--no-table-resize` argument requires CHM. The SDK must
expose its fixed-size creation flag. Reject the request with older
headers so benchmarks cannot silently use automatic growth.

## Static string keys

The standalone string example uses the CPU SDK's bipartite CHM export.
Length-specific offsets feed one table. Sorted alias groups preserve exact
results when a projection or its 32-bit folded value collides. Even a
matching tag requires a byte comparison. Prefix lanes use stored lengths.

XorShiftMultiplyRX kept fixed-size construction practical on the large
numbered prefix set. The benchmark records setup separately and compares
all query outputs to the independent oracle outside the timed region.

The generator can test prefix membership by a predecessor search on
lexically sorted shortest prefixes. These strings cover disjoint intervals.
The original full dictionary resolves the longest match for output IDs.

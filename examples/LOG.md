# Examples Work Log

This file is append-only. Add new entries at the end with an explicit date.

- 2026-02-27: Created branch `examples-dev` for examples-focused work.
- 2026-02-27: Created `examples/` ledger files (`NOTES.md`, `LOG.md`, `AGENTS.md`, `TODO.md`).
- 2026-02-27: Audited existing targets and build wiring for online/rawdog support; identified `PerfectHashOnlineCore` as the current minimal-runtime candidate to validate.
- 2026-02-27: Refined ledger content for readability/ingestion and aligned TODO phases for the first implementation pass.
- 2026-02-27: Added slim public online/rawdog header `include/PerfectHash/PerfectHashOnlineRawdog.h` and wrapper implementation `src/PerfectHash/PerfectHashOnlineRawdog.c`.
- 2026-02-27: Wired wrapper API into `src/PerfectHash/CMakeLists.txt` and Visual Studio project files.
- 2026-02-27: Created example project `examples/cpp-console-online-rawdog-jit/` (CMake finder module, console app, README).
- 2026-02-27: Added static-link fallback dependencies in the example finder module (`PerfectHashAsm`, `Threads`, `rt`/`rpcrt4` as applicable).
- 2026-02-27: Enabled core-only online compile and JIT stubs to route RawDog backend requests instead of unconditional `PH_E_NOT_IMPLEMENTED`.
- 2026-02-27: Enabled RawDog compile definitions for `PerfectHashOnlineCore` targets.
- 2026-02-27: Validated Linux configure/build/run for the new example with static and shared discovery; observed expected RawDog capability fallback (`PH_E_NOT_IMPLEMENTED`) on this host and retained non-JIT verification path.
- 2026-02-27: Investigated `PH_E_NOT_IMPLEMENTED` on x64 AVX-512 host; confirmed CPU feature detection is correct and failure was due to hash/vector kernel availability (`mulshrolate4rx` vector path with default `PH_RAWDOG_VECTOR_VERSION=3`), not missing AVX-512 support.
- 2026-02-27: Updated slim RawDog JIT API compile wrapper to retry smaller vector widths (e.g., 16->8->4->1) before surfacing `PH_E_NOT_IMPLEMENTED`.
- 2026-02-27: Changed console example default hash to `multiplyshiftr` for a cross-platform RawDog JIT-success default path.
- 2026-02-27: Updated console example default hash to `mulshrolate2rx` per user direction.
- 2026-02-27: Fixed Windows build break in `PerfectHashOnlineRawdog.c` by using GUID pointer forms (`&CLSID`, `&IID`) for `PerfectHashDllGetClassObject()` / `CreateInstance()` arguments.
- 2026-02-27: Added slim dual-backend online API (`PerfectHashOnlineJit.h` + `PerfectHashOnlineJit.c`) supporting RawDog JIT and LLVM JIT backend selection.
- 2026-02-27: Added `examples/cpp-console-online-jit/` C++ CMake sample for runtime table generation with `rawdog-jit`, `llvm-jit`, or `auto`.
- 2026-02-27: Added GitHub Actions coverage to build/run both C++ online JIT examples on Linux/macOS/Windows matrices.
- 2026-02-27: Began sqlite integration discovery by ingesting sqlite upstream source and reviewing `src/where.c`, `src/vtab.c`, and `ext/misc/series.c`.
- 2026-02-27: Added sqlite example planning scaffold under `examples/sqlite-online-jit/` with integration and benchmark design notes.
- 2026-02-27: Vendored sqlite amalgamation snapshot `3.51.2` (`3510200`) into `examples/sqlite-online-jit/sqlite/`.
- 2026-02-27: Added `examples/sqlite-online-jit/CMakeLists.txt` and finder wiring for `PerfectHashOnlineJit`.
- 2026-02-27: Implemented `perfecthash` sqlite virtual table module (`src/perfecthash_vtab.cpp`) backed by runtime PerfectHash index generation.
- 2026-02-27: Implemented sqlite benchmark runner (`src/main.cpp`) with A/B comparison between baseline B-tree join and PerfectHash virtual-table join.
- 2026-02-27: Validated local runs for backends `rawdog-jit`, `llvm-jit`, and `auto` with matching results and reported speedups.
- 2026-02-27: Added GitHub Actions workflow coverage to build and run `examples/sqlite-online-jit` on Linux/macOS/Windows.
- 2026-02-27: Fixed Windows `PerfectHashOnlineJit` build issues by adding `PERFECT_HASH_ONLINE_JIT_BUILD` to the core `PerfectHash` target definitions and handling `PhOnlineJitBackendAuto` explicitly in backend switch logic.
- 2026-02-27: Fixed Linux/macOS example discovery in CI by extending example finder module library path suffixes for multi-config output directories (`lib/Release`, `lib/RelWithDebInfo`, `lib/Debug`, and static variants).
- 2026-02-27: Made `FindPerfectHashOnlineJit.cmake` treat `PerfectHashLLVM` as optional so Windows CI can run examples when LLVM runtime artifacts are unavailable (runtime backend-not-found fallback remains supported).
- 2026-02-27: Re-monitored PR #70 checks after CI fixes and confirmed all checks are green (`13/13` passed).
- 2026-02-27: Added `PhOnlineJitCompileTableEx()` and `PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH` to the slim online JIT API, including effective backend/vector-width outputs.
- 2026-02-27: Expanded `sqlite-online-jit` benchmark runner to a full permutation matrix mode (RawDog-JIT + LLVM-JIT x curated hash functions x vector widths `1/2/4/8/16`).
- 2026-02-27: Added per-permutation compile metadata reporting in sqlite integration (requested/effective backend and vector width, compile HRESULT, JIT enabled state).
- 2026-02-27: Validated local matrix runs on x64 AVX-512 host and confirmed AVX-512 (`vector-width=16`) permutations are exercised and reported.
- 2026-11-18: Stopped linking `PerfectHashLLVM` against `PerfectHash` (`src/PerfectHash/CMakeLists.txt`); the plugin now needs only LLVM and the C runtime. Removed the `PerfectHash.dll` companion requirement from both `FindPerfectHashOnlineJit.cmake` copies, the FetchContent staging lists, the staging hint, both example READMEs and `tests/installed-online-jit`.
- 2026-11-18: Made the three CMake modules under `cpp-console-online-jit/cmake` and `sqlite-online-jit/cmake` byte-identical. Each example's `CMakeLists.txt` now sets `PH_ONLINE_JIT_LIBRARY_NAMES`, `PH_ONLINE_JIT_HEADER_NAMES` and `PH_ONLINE_JIT_HEADER_SUFFIXES` before `find_package`. Added three `perfecthash.examples.online-jit-cmake-in-sync.*` tests in `tests/CMakeLists.txt`.
- 2026-11-18: Replaced the always-run `<example>-runtime` staging target with a stamp-based custom command in both examples.
- 2026-11-18: Validated on Linux x86_64 (nv1): Release and Debug plugins have no `NEEDED libPerfectHash.so` and no unresolved symbols; both examples build and run `rawdog-jit` and `llvm-jit`; installed shared and static Core clients pass with `libPerfectHash.so` removed from the prefix (client built with `PhOnlineJitMaxIsaAuto`, because the checked-in client requests NEON).
- 2026-11-18: Validated on Windows ARM64 (volt, MSVC 19.51, LLVM 23.1.6): Release and Debug plugins link and import no `PerfectHash.dll`; build-tree, static-only SDK, installed-client, FetchContent and Visual Studio generator runs pass; a rebuild with no changes does not stage, and replacing a DLL, deleting the output directory or switching linkage does.
- 2026-12-12: Upgraded `examples/cpp-console-online-cuda-nvrtc` to support `--compact-pilot` (full-width 64-bit `PilotMphf`), `--fastrange`, `--bipartite`, deterministic synthetic key/probe generation, persistent-wave CTA `smem`, two-phase CTA-partitioned `twophase-smem` / `twophase-smem-coalesced`, guarded L2 persistence (`--l2-persist`, `--l2-flush-mb`), and `.cs` streaming I/O (`--stream-io`).
- 2026-12-12: Addressed review feedback in `examples/cpp-console-online-cuda-nvrtc`: routed 64-bit CHM01 CPU baselines through `PhOnlineJitIndex64Batch` with shared `ordered_build_keys` membership filtering, switched external membership verification to sorted `ordered_build_keys` binary search, widened two-phase slice arithmetic to `size_t`, gated `__match_any_sync` emission to `warpcache`, added grid-stride tile loops to `split`/`warpcache`/`blocksort`, enforced `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE` + effective `cudaDeviceGetLimit(cudaLimitPersistingL2CacheSize)` checks with prior-limit restoration, enforced pre-allocation CHM01/two-phase count caps and `std::from_chars` CLI validation, aligned warp slot-reuse analysis with warp-striped tiles, and validated across Linux x86_64 (SM 12.0), Windows 11 x64 (SM 12.0), Linux ARM64 (SM 12.1), and WSL2 ARM64 (SM 12.0 and SM 10.3).
- 2026-12-12: Guarded persisting-L2 set-aside updates behind successful `cudaDeviceGetLimit` reads and verified rollback return codes before clearing teardown restoration state; rejected unsupported `--compact-pilot` two-slot lookup modes during CLI argument parsing.
- 2026-12-12: Synchronized all four standalone examples (`cpp-console-online-jit`, `cpp-console-online-rawdog-jit`, `cpp-console-online-cuda-nvrtc`, `sqlite-online-jit`) and their READMEs with the post-cull symmetric 4-hash curated roster (`MultiplyShiftR`, `MultiplyShiftRX`, `Mulshrolate2RX`, `Mulshrolate4RX`), removing retired `Mulshrolate1RX` and `Mulshrolate3RX` variants.
- 2026-12-13: Extended all four standalone examples (`cpp-console-online-jit`, `cpp-console-online-rawdog-jit`, `cpp-console-online-cuda-nvrtc`, `sqlite-online-jit`) and their READMEs to expose `XorShiftMultiplyRX` and `MultiplyXorShiftMultiplyRX` across CLI parsers, virtual-table mappings, and benchmark matrices.
- 2026-12-13: Updated the `--compact-pilot` size estimate in the CUDA NVRTC example README for the revised shard dimensions and slot rounding.
- 2026-12-12 added Chm02 construction and precompiled direct and shared-memory lookup to `cpp-console-online-cuda-nvrtc`. Preserved the NVRTC-only build and appended setup timings. Increased CSV timing precision in both CUDA drivers.
- 2026-12-12 verified CPU, PTX and AOT parity on Linux x86-64 and ARM64 WSL. Compared 4,096, 31,016 and 1,048,576 keys with all-hit and half-hit probes at two cuco load factors on RTX 5080, RTX PRO 6000 and GB300.
- 2026-12-12 checked SDK upgrades and downgrades, compiler wrappers, missing nvcc, architecture overrides and paired library selection. Built the example with AOT, with AOT and the CUDA solver, and with only the NVRTC host driver.
- 2026-12-12 verified the AOT probe with CUDA flags, host compiler and wrapper arguments on CMake 3.28 and 4.3. Checked the shared SDK default, explicit library and library name preference.
- 2026-12-12 built the NVRTC-only example with an older local SDK, switched to AOT with the fetched sources and switched back in the same directory. Verified native detection, disabling it on reconfigure and explicit CUDA architecture selections.
- 2026-12-12 verified the fetched CUDA solver retains the native target across four AOT on/off configurations in the same directory.
- 2026-12-12 checked compiler discovery with a required host compiler and arguments, and verified automatic native targeting with devices hidden, visible, hidden and visible again.
- 2026-12-12 verified compiler fallback and the legacy USE_CUDA spelling with fetched sources. Simulated a Visual Studio toolset detection failure on Linux. Native Windows CUDA remains untested.
- 2026-12-12 tested propagation and restoration of CUDA flags in the isolated CMake compiler check on CMake 3.28 and 4.3 with nvcc on Linux.
- 2026-12-12 verified six combinations of solver and LLVM DLL staging with Ninja Multi-Config on Linux using fixture libraries. Native Windows GPU execution remains untested.
- 2026-12-12 checked that switching from fetched sources to a local SDK retires stale DLLs. An isolated copy of the example used the staging helper in its fetched sources. Both ran with Ninja Multi-Config fixtures on Linux.
- 2026-12-12 documented lazy loading for reproducible first-use setup measurements.
- 2026-12-12 verified checkout selection with two libPerfectHash.so builds. An explicit file or library directory still takes precedence. Documented the optional shared LLVM dependency on Windows.
- 2026-12-12 tested alternate SDK roots in the environment and CMake, explicit library overrides and standalone staging after removing the fetched SDK source hint.
- 2026-12-13 aligned precompiled lookup with the four public hashes in hash ABI v2 and verified that the CUDA benchmark rejects all five retired online hash names.
- 2026-12-13 reproduced incorrect lookup with a library that used different hash IDs. Verified rejection of an incompatible library and an incompatible CUDA descriptor before lookup. Both PTX and AOT passed with a matching SDK.
- 2026-12-13 removed the fallback to cached GPU detection. Verified the nvcc default without a device query, native targeting with a visible device and explicit architecture overrides.
- 2026-12-13 built the fetched solver and benchmark with CUDA 12.8 without the device-query helper and verified mixed probes on SM 12.0. Checked automatic selection and explicit targets with CUDA 12.8 and 13.5.
- 2026-12-13 reproduced the solver architecture mismatch with nvcc 12.8 and a CUDA 13.5 toolkit and in reverse. Verified all four solver builds with AOT lookup enabled and disabled, native detection and explicit targets. Documented the CUDA 12.0 minimum for nvJitLink.
- 2026-12-13 checked automatic targeting against eight simulated mixed GPU queries on CUDA 12.8 and 13.5. A visible pre-Volta device no longer forces an unsupported native solver build. Explicit targets still win.
- 2026-12-13 verified native targeting with nvcc wrappers and symlinked toolkit directories outside PATH. The CUDA architecture test now checks the fetched solver with a different NVRTC toolkit version and a simulated mixed GPU host.
- 2026-12-13 verified the fetched Release example on Windows x64 with MSVC 19.52, CUDA 13.5 and an RTX 5070. Chm02 AOT direct, CompactPilot AOT shared memory and Chm01 PTX verified synthetic and mixed external probes. All five focused GPU tests passed.
- 2026-12-13 reproduced an unsupported native AOT target with nvcc 13.5 and simulated SM 7.0 and SM 7.5 devices. Verified native selection against nvcc’s code list in nine AOT-only and eight solver configurations.
- 2026-12-13 built the benchmark from parent projects that declared or already configured PerfectHash. A manual compiler wrapper requiring a CUDA flag built the solver with AOT off and automatic. Both verified 1,048,576 mixed probes. Reconfiguring after a failed compiler check also restored the solver.
- 2026-12-13 manually verified compiler wrappers, toolkit symlinks and AOT-only GPU selection separately from the solver CTest. CUDA 12.8 with native detection off produced an SM 5.2 cubin and verified mixed probes via PTX fallback on SM 12.0.
- 2026-12-13 verified NVRTC fallback when nvcc can compile but cannot link without libcudart_static. Both AUTO and OFF built and ran PTX on that partial installation. The native probe links a test program without running it.
- 2026-12-13 tested parent-provided SDKs with no fetch access. Both existing source targets and a parent FetchContent declaration used AOT with this SDK. An earlier SDK selected NVRTC. Each verified 1,048,576 mixed probes.
- 2026-12-13 reproduced the GPU resize limit with two keys and pinned zero rotations. The online and example defaults now allow 128 attempts. The regression solved on the first raw seed draw at attempt 68. The three benchmark sets used the same attempt counts at 32 and 128.
- 2026-12-13 verified that a parent-provided local SDK determines the AOT header check. Earlier and current imported targets selected PTX and AOT respectively. Both verified 1,048,576 mixed probes. A local include path ending in PerfectHash also passed with AOT enabled and disabled.
- 2026-12-13 verified the two new multiply hashes across CPU, PTX and AOT lookup. Built the NVRTC driver with an older SDK and checked that it rejects unavailable hash names.
- 2026-12-13 checked that a missing CUDA compiler stops configuration for an explicitly requested fetched solver and still permits NVRTC lookup with CPU solving. Built the solver with CUDA 12.8 for a parent-selected SM 8.0 and the standalone SM 7.0 fallback.
- 2026-12-13 verified the missing solver diagnostic with a parent FetchContent declaration and with the standalone example. Rechecked the parent and standalone solver builds with CUDA 12.8 and verified 1,048,576 PTX probes with CPU solving and nvcc unavailable.
- 2026-12-13 reproduced CUDA 12.8 parent builds passing SM 5.2 or an SM 6.1 virtual target to the solver. Both now stop at configure time. The SM 7.0 and 8.0 solver build and the lookup-only build with the compiler default both passed.
- 2026-12-13 built the CUDA 12.8 benchmark with parent-managed architecture flags. With CMake architecture selection off, the solver built with `-arch=sm_80` and the lookup-only example built with the compiler default.
- 2026-12-13 verified with Nsight Systems that Chm02 destroys its solver context before the benchmark retains a primary context for lookup. Analysis-only runs skipped that retain. On ARM64 an SM 10.3-only build selected the GB300 at ordinal 1 for all four GPU tests.
- 2026-12-13 checked raw Chm02 seed selection with a CPU reference graph. A single GPU worker still uses the odd Philox subsequences relative to the base. Seed normalization now counts each GPU attempt once. Even-attempt multiplier changes and periodic raw draws can produce different seeds and tables for the same RNG seed.
- 2026-12-13 verified the CUDA pilot builder with 4,096 and 1,048,576 build keys, detached PTX and AOT lookup, and 1,048,576 mixed probes. Direct lookup passed at both sizes and shared memory passed at 4,096 keys.
- 2026-12-13 verified a fetched Chm02 build with AOT off and nvcc outside PATH. CUDA 12.8 and 13.5 configured with the toolkit compiler. The CUDA 13.5 build verified 1,048,576 mixed probes with PTX lookup.
- 2026-12-13 selected an NVRTC toolkit without the static CUDA runtime. Both AUTO and OFF built the Chm02 solver with nvcc on PATH and verified 1,048,576 mixed probes. Explicit compiler settings still took precedence.
- 2026-12-14 added `cpp-cuda-device-view-join-remap` and exercised generated and file-backed inputs with CUDA 12.8 and 13.5. The SDK build also passed with optional cuCollections controls. A negative test that skipped full-key equality accepted a miss sharing the member's slot and fingerprint.
- 2026-12-14 verified online `--cuda-pilot` lookup with PTX, LTO and AOT using a CUDA SDK. Checked that a fetched CPU-only build ignores a separate local CUDA library. Traced a batched Chm02 solve with Nsight Systems.
- 2026-12-14 checked the join example in-tree and against an installed SDK with and without cuCollections. The file test caught reversed row and payload fields and an incorrect value in a direct-address hole. Checked DLL selection with simulated Windows toolkit layouts.
- 2026-12-14 tested NVRTC configuration with older CUDA libraries and parent-supplied SDK targets. A missing device-key function disabled the optional pilot mode while CPU solving still worked. Rebuilt the join example with missing and replaced runtime files in simulated Windows layouts.
- 2026-12-14 checked detection of Windows device-key exports with cross-compiled DLLs. A stale runtime with the missing function present only as an import left the optional solver disabled. Compiled PTX and LTO with CUDA 12.8, CUDA 13.5 and a mixed C header and libcudacxx layout.
- 2026-12-14 tested an installed SDK imported by a parent CMake project. All four CUDA smoke tests passed. Checked Windows imports with current and older libraries and verified the inspection fallback when the first tool was unavailable.
- 2026-12-14 checked the NVRTC device-key probe with a relocated CUDA runtime and with imports mapped from an empty build type. The probe agreed with the selected SDK configuration.
- 2026-12-14 verified standalone join configuration with current and older SDK components. A remap-only run succeeded with the payload allocation blocked. Rechecked all join tests in-tree and with both standalone builds.
- 2026-12-14 inspected Windows cross-builds with different CUDA runtime versions for the online example and its optional solver. The driver no longer imports the solver at startup. Checked error handling and release order with a simulated loader.
- 2026-12-14 checked Windows DLL exports for multiple SDK configurations with cross-compiled fixtures. Both examples rejected a stale runtime with a current import library. Verified the NVRTC solver's dependency search flags with a simulated loader.
- 2026-12-14 tested the join example in an isolated directory with its own DLL checker. Cross-built the NVRTC driver against SDKs using older CUDA runtime DLLs and checked the staged files after changes to each SDK.
- 2026-12-14 tested an isolated NVRTC directory with Ninja. Removing, replacing and restoring the solver's companion runtime refreshed the staged set. Replacing the solver DLL updated pilot availability without manual reconfiguration.
- 2026-12-14 checked an SDK directory containing brackets with a competing DLL in a nearby directory. Incremental builds used only the runtime beside the selected solver.
- 2026-12-14 checked automatic staging with short and long probe columns and with explicit storage choices. The eligibility checks now precede shared-kernel setup. The device instructions were unchanged.
- 2026-12-14 tested the join example as a subdirectory of C and CUDA projects with imported SDKs. Checked Windows runtime staging after linking both source-built and imported solver DLLs in cross-builds.
- 2026-12-14 verified that incremental builds used the DLL inspector selected at configure time. Tested with a simulated inspector outside the build environment's search path and with an invalid companion location.
- 2026-12-14 verified fallback to a working build-time inspector when the original tool was still present but failed. A working configured inspector retained priority.
- 2026-12-14 tested independent inspector paths with a failed tool beside the original linker and with a bracket in the tool directory. The build used the working inspector and staged the expected DLL.
- 2026-12-14 checked the staging fallback with the replacement inspector available only through `CMAKE_PROGRAM_PATH` or only through `PATH`.
- 2026-12-14 set the build shell's `CMAKE_PROGRAM_PATH` environment variable to the original tool directory. A failed configured inspector still allowed the working tool on `PATH` to stage the companion DLL.
- 2026-12-14 reproduced the staging diagnostic with a broken first `dumpbin` on `PATH`. Putting the working tool first restored the extra CUDA runtime in the staging test.
- 2026-12-14 checked the DLL export test with a failed cached inspector. Overriding its path when rerunning CMake restored export detection.
- 2026-12-14 repeated the configure-time DLL check without `dumpbin`. Pointing `CMAKE_OBJDUMP` to the MinGW inspector restored export detection.
- 2026-12-14 simplified NVRTC staging recovery to use an explicit inspector path for both imported and locally built solver targets.
- 2026-12-15 verified Linux Debug and Release startup and CPU CompactPilot with the optional solver removed, and restored device-key construction with the selected library.
- 2026-12-15 checked Windows staging in a MinGW cross-build with a custom SDK runtime directory, including a same-name toolkit DLL that staging must preserve.
- 2026-12-15 checked Windows solver discovery with a stale DLL in the import library directory. Added a Linux startup dependency check that rejects a directly linked solver.
- 2026-12-15 checked Debug and Release solver staging with a flat Release runtime, an older preferred DLL and an alias into an excluded SDK.
- 2026-12-15 verified that the solver search rejects excluded SDK symlinks and skips stale runtime candidates. Restored the original boundary for host source emission timing.
- 2026-12-15 checked Linux SDK overrides with an outer prefix listed first. A solver beside the selected online library stayed available and an alias into another SDK stayed disabled.
- 2026-12-15 cross-built a parent project with a static Windows online target. Release staged the solver from the flat bin directory and Debug ignored it.

- 2026-12-15 added `--no-table-resize` to the online CUDA console. Verified
  AOT lookups with both CHM solvers using FastRange and power-of-two
  bipartite graphs. Checked rejection with old headers, both Pilot modes
  and nonzero initial resizes.
- 2026-12-15 confirmed that the CUDA console returns the fixed-size limit
  on a one-attempt search. Registered this check on SDKs with the flag.
- 2026-12-15 added the standalone PhString and PhPrefix consumer with
  binary string, projection alias, prefix chain and page-boundary tests.
- 2026-12-15 added checked exact and longest-prefix streams, optional
  C++ and Rust controls, forced solver exhaustion and native ISA tests.
  Validated x86-64 scalar, AVX2 and AVX-512F plus AArch64 NEON and SVE2.
- 2026-12-15 checked the SDK consumer with MSVC, staged complete query
  streams before publication and added dense-alphabet regression tests.
- 2026-12-15 verified that generating a stream preserves a concurrently
  created directory and rejects complete one-byte prefix coverage.
  Checked nested radix matches and rejection of incorrect benchmark IDs.
- 2026-12-15 added exclusive directory publication, covered deeper
  printable prefix sets and separated native driver tests from generation.
- 2026-12-15 bounded the prefix coverage test by the shortest generated
  query and verified owner-only access to published POSIX directories.
- 2026-12-15 checked a trie-based mutation search for dense prefix sets
  and added Rust integration fixtures for exact and anchored controls.
- 2026-12-15 removed the radix depth limit, checked output failures,
  and replaced the fallback's per-byte nodes with sorted, disjoint
  prefix ranges. Verified 600 nested keys and saturated exact inputs.
- 2026-12-15 streamed key output, used a lexical gap to find rare
  exact misses and limited prefix mutations to relevant bytes. Checked
  both query modes with one missing three-byte printable key.
- 2026-12-15 checked finite query suffixes in fully covered prefix sets,
  verified sparse exact neighbors and tested Linux rename support separately.
- 2026-12-15 used a lexical gap for equal-width prefix terminals and
  cross-checked random misses. Covered repeated suffixes, rare gaps
  and the complete NTFS control dictionary in the driver tests.
- 2026-12-15 searched mixed prefix widths by traversing ranges of
  sorted terminals. Checked a 300-level path and added exact driver
  coverage for Abseil with or without fixed NTFS controls.
- 2026-12-15 rejected impossible prefix streams before staging and
  probed one-byte substitutions for dense finite candidates. Checked
  475 heads and 500,000 unrelated keys, plus both exact miss shapes.
- 2026-12-15 documented why endpoint bytes can reject shared-prefix
  mutations, named the fixed-size status and tested null tables. Added
  a bounded feasibility probe, checked the projected key arena before
  expansion and tested dense fallback misses at two lengths.
- 2026-12-15 bounded schedule shuffles to 40,000 rows, skipped
  ineligible lengths and checked large files before retaining keys.
  Tested a second partial block and limited long fallback outliers.
- 2026-12-15 validated contributing keys incrementally, rejected
  over-budget records mid-read and handled CRLF across buffer edges.
  Trimmed pooled queries relative to the shortest verified miss.
- 2026-12-15 discarded fixed-length placeholders while validating,
  checked exact block boundaries with LF and CRLF, tested the CLI
  input limits and pruned the miss pool as shorter entries arrived.
- 2026-12-15 rejected overlong candidates before constructing a
  mutation, verified invalid placeholders and documented the endpoint
  bias of the query distribution and the tested gperf version.
- 2026-12-15 separated the prefix feasibility probe from reusable
  miss selection. Checked a missing interior byte, long outliers and
  a complete exact length with another length available for misses.
- 2026-12-15 retained occupied siblings after the first gap and kept
  the verified endpoint candidate. Tested short finite negatives behind
  an open edge with and without a seed.
- 2026-12-15 checked short endpoint probes independently of lexical
  order, pruned exhausted gap ranges and used native wide arguments
  in the Windows benchmark. Added a Unicode input-directory test.
- 2026-12-15 required the SDK probe to link despite compile-only
  toolchain defaults. Tested a missing export library, a shorter finite
  miss after a gap and generated hit IDs with nested payloads.
- 2026-12-15 released the graph before constructing controls to
  measure each resident index independently. Skipped edits that
  preserve a prefix before copying the query. Checked stream digests.
- 2026-12-15 skipped redundant prefix searches for dictionaries
  without nested keys. Verified identical workloads and made the
  Rust integration test require a wrong ID to fail with its query.
- 2026-12-15 kept a source reference and edit for the prefix
  feasibility check. Restored early rejection of one-byte terminals
  without a per-query binary search. Clarified the benchmark graph
  requirement and made C++ test failures print the reported error.
- 2026-12-15 used the verified fallback pool when an eligible exact
  length can cover every non-space string. Added mixed-width negative
  coverage and fixed the replacement position in the prefix guard test.
- 2026-12-15 retried rejected short edits locally in mixed-width
  dictionaries. Checked exact and longest workloads with both rare
  and common long keys. Kept ordinary sampling for sparse lengths.
- 2026-12-15 replaced short-length retries with direct sampling from
  reachable misses for densely populated lengths. Tested adjacent
  lengths, all non-space pairs and prefix coverage by the suffix.
- 2026-12-15 limited exhaustive checks to the single-byte alphabet.
  Retried congested lengths with a space and tested mixed-width
  prefix misses and diversity across reachable pairs.
- 2026-12-15 checked processor bits and enabled register state in
  MSVC configure probes. Bounded direct miss discovery to two bytes
  and spread fallback draws across eligible lengths.
- 2026-12-16 checked terminal coverage before copying the tail of
  an edited key. Tested sparse two-byte neighborhoods and removed
  lengths that exceed the current fallback bound.
- 2026-12-16 compared proposed prefix mutations in bounded chunks
  before copying a long query, including the appended payload.
  Checked terminal ordering across chunk and suffix boundaries.
- 2026-12-16 used sorted child boundaries to avoid rescanning a
  nested radix chain. Added row and ID diagnostics, nullable result
  annotations and tests for suffix ordering and bounded slices.
- 2026-12-16 selected NEON with the native MSVC ARM64 architecture
  macro. Skipped radix boundary searches for singleton children and
  tested a multi-entry rightmost branch next to a singleton.
- 2026-12-16 checked read errors and regular-file byte counts before
  benchmarking. Added a failing input fixture and restricted GxHash
  padding to the Rust exact lookup path.
- 2026-12-16 documented reliable regular-file sizes, accepted final
  rows and how to compare SHA-256 digests before and after each run.
  Confirmed that dropping a complete row fails the digest check.
- 2026-12-16 applied the regular-file byte count check to the Rust
  controls and clarified how the generator counts retry attempts.
  Tested both shorter and longer reads on x86-64 and ARM64.
- 2026-12-16 disabled inherited AVX-512F on the GCC and Clang AVX2
  test target and probe. Confirmed 256-bit gathers with native flags.
  Added a Linux driver check for a regular file reporting the wrong size.
- 2026-12-16 required trusted output paths for generated streams and
  owner-only POSIX files. Tested refusal of an unsafe shared parent.
  Checked both text drivers with LF, CRLF, no final newline and a
  bare CR. All 136 regenerated benchmark input files match.
- 2026-12-16 made every new POSIX output parent private. Checked
  nested paths and the README commands with umask 000. Verified that
  both readers reject a bad key even when all queries are valid.
- 2026-12-16 checked copied workloads with relative hashes and rejected
  out-of-range query IDs before graph setup. Tested traversal and
  concurrent output generation under private common directories.
- 2026-12-16 verified input sizes and uniqueness before timing Rust
  controls. Covered an unused duplicate and traversal through a new
  directory to a pre-existing output subtree.

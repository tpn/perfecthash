# Examples TODO

## Ledger Bootstrap
- [x] Create `examples/` ledgers: `NOTES.md`, `LOG.md`, `AGENTS.md`, `TODO.md`.
- [x] Capture initial technical assumptions for online/RawDog-JIT integration.
- [x] Confirm with user that ledger direction and scope are acceptable before code scaffolding.

## Discovery and Packaging Contract
- [x] Decide initial downstream discovery mechanism: module-based `find_package(PerfectHashOnlineRawdog)` in the example subtree.
- [ ] Verify minimal shippable runtime artifact choice (`PerfectHashOnlineCore` shared/static) with dependency and size checks.
- [x] Define stable imported target name for the example project: `PerfectHash::OnlineRawdog`.

## Example Project Scaffolding
- [x] Create `examples/cpp-console-online-rawdog-jit/` CMake project skeleton.
- [x] Add platform-aware find logic and runtime-copy/build-rpath handling in CMake.
- [x] Add 32-bit key runtime create/compile/query flow using online API and RawDog JIT flags.
- [x] Add a new slim public C API/header pair for online+RawDog usage.

## Validation
- [x] Test configure/build/run on Linux (`gcc`) for static and shared finder paths.
- [ ] Test configure/build/run on Linux (`clang`).
- [ ] Test configure/build/run on macOS (`appleclang`).
- [ ] Test configure/build/run on Windows (`msvc`, `clang-cl`).
- [ ] Verify x86_64 and arm64 builds only include their respective RawDog-JIT routines.

## Docs and Handoff
- [x] Add `README.md` inside the example with quickstart and troubleshooting.
- [ ] Add compact architecture diagram or bullet walkthrough for human + LLM ingestion.
- [ ] Record final results and residual follow-up ideas (e.g., UnrealEngine/sqlite3 integrations).

## Dual-Backend Example (`cpp-console-online-jit`)
- [x] Add slim public online API that supports RawDog JIT and LLVM JIT.
- [x] Add `examples/cpp-console-online-jit/` with CMake finder + console app.
- [x] Support explicit backend selection (`rawdog-jit`, `llvm-jit`, `auto`).
- [x] Ensure default hash is `mulshrolate2rx`.

## CI Coverage
- [x] Add GitHub Actions steps for Linux/macOS/Windows to build and run both
  C++ online JIT examples.
- [x] Monitor PR checks and confirm all platform jobs are green after push.

## SQLite Online JIT Example
- [x] Ingest sqlite source tree for design review and identify integration seam.
- [x] Review sqlite planner/virtual-table internals (`where.c`, `vtab.c`,
  `ext/misc/series.c`).
- [x] Select initial integration strategy (virtual table module + PerfectHash
  online JIT).
- [x] Draft `examples/sqlite-online-jit/README.md` and `PLAN.md`.
- [x] Choose and document sqlite vendoring approach for this repo
  (`amalgamation` snapshot vs full mirror snapshot).
- [x] Scaffold `examples/sqlite-online-jit/` CMake project (sqlite + PerfectHash).
- [x] Implement PerfectHash-backed virtual table module.
- [x] Add benchmark harness with easy A/B toggles.
- [x] Expand benchmark harness to full permutation matrix:
  backend x hash function x vector width.
- [x] Add strict vector-width benchmarking mode to distinguish AVX/AVX2/AVX-512
  variant outcomes per permutation.
- [x] Add CI execution for sqlite example.

## Windows Runtime Packaging (PR #90 review, 2026-11-18)
- [x] Stop requiring and staging `PerfectHash.dll` beside `PerfectHashLLVM.dll`
  in `cpp-console-online-jit` and `sqlite-online-jit`.
- [x] Keep `FindPerfectHashOnlineJit.cmake`, `PerfectHashOnlineJitRoots.cmake`
  and `StagePerfectHashRuntime.cmake` byte-identical across both examples and
  test for drift (`perfecthash.examples.online-jit-cmake-in-sync.*`).
- [x] Stage Windows runtime DLLs only when the selection, a selected DLL or the
  staging script changes.
- [ ] Confirm the hosted Windows x64 and macOS jobs stay green with these
  changes (validated locally on Linux x86_64 and Windows ARM64 only).

## CUDA NVRTC Runtime Lookup Driver (`cpp-console-online-cuda-nvrtc`, 2026-12-12)
- [x] Add `--compact-pilot` (`PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT`), `--fastrange`, `--bipartite`, `--synthetic-keys`, `--probe-count`, `--build-threads`, and `--initial-resizes` options to `examples/cpp-console-online-cuda-nvrtc`.
- [x] Add persistent-wave CTA dynamic `__shared__` lookup mode (`--lookup-mode smem`) and two-phase CTA-partitioned shared-memory streaming modes (`twophase-smem`, `twophase-smem-coalesced`).
- [x] Add guarded L2 access-policy-window persistence (`--l2-persist <off|auto|on>`, `--l2-flush-mb`) and `.cs` cache-streaming PTX loads/stores (`--stream-io`).
- [x] Validate across Linux x86_64 (GeForce RTX 5080, SM 12.0), Windows 11 x64 (GeForce RTX 5090, SM 12.0), Linux ARM64 (GB10, SM 12.1), and WSL2 ARM64 (SM 10.3 and SM 12.0).

## Curated Hash Roster Consolidation (`examples/*`, 2026-12-12)
- [x] Align `cpp-console-online-jit`, `cpp-console-online-rawdog-jit`, `cpp-console-online-cuda-nvrtc`, and `sqlite-online-jit` CLI parsers, virtual-table hash mapping, matrix benchmarks, and READMEs with the symmetric 4-hash curated set (`MultiplyShiftR`, `MultiplyShiftRX`, `Mulshrolate2RX`, `Mulshrolate4RX`).
- [x] Extend all four standalone examples and their READMEs to support the new symmetric `XorShiftMultiplyRX` (`xorshiftmultiplyrx`) and `MultiplyXorShiftMultiplyRX` (`multiplyxorshiftmultiplyrx`) hash functions.

## Compact pilot sizing (2026-12-13)
- [x] Update the CUDA NVRTC example README for the sharded pilot table dimensions.

## CUDA online solving and precompiled lookup (2026-12-12)
- [x] Add independent `--cuda-solve` and `--compile-mode aot` controls to `cpp-console-online-cuda-nvrtc`.
- [x] Compare all-hit and mixed external probes against `cpp-console-cuco-static-map-bench` on Linux x86-64 and ARM64 WSL.
- [x] Verify the final SDK, compiler and architecture selection paths and retain the NVRTC-only build.
- [x] Check automatic AOT detection with user-supplied CUDA flags and SDK overrides.
- [x] Verify switching between a local SDK and fetched sources in the same build directory.
- [x] Verify that enabling and disabling AOT keeps the fetched solver on its selected architecture.
- [x] Reconfigure AOT across changes in GPU visibility without changing explicit compiler targets.
- [x] Check automatic CUDA compiler detection with a Visual Studio generator and the legacy solver option.
- [x] Check the configured CUDA flags when probing the Visual Studio toolset.
- [x] Stage the Windows GPU solver beside the fetched benchmark executable.
- [x] Test Windows staging across fetched and local SDK selections and a standalone fetched build.
- [x] Document the CUDA module loading mode for setup measurements.
- [x] Verify that a CUDA-enabled verification build retains priority over a CPU-only library with the same name.
- [x] Exercise alternate SDK roots and keep the staging manifest usable after a standalone build switches to an installed package.
- [x] Align precompiled CUDA lookup and the benchmark with hash ABI v2.
- [x] Check the hash ABI before building and probing CUDA tables.
- [x] Ignore stale native GPU detection when nvcc cannot query current devices.
- [x] Build the fetched Chm02 solver when older nvcc defaults to a pre-Volta GPU.
- [x] Select the fetched solver fallback from the compiler that builds it.
- [x] Keep a compatible solver target when older GPUs share a build host.
- [x] Locate native GPU detection through nvcc wrappers and test the fetched solver fallback.
- [x] Skip native builds when nvcc does not support a visible GPU.
- [x] Reuse parent PerfectHash targets and pass compiler options to the solver-only CUDA check.
- [x] Detect missing nvcc link inputs before enabling automatic AOT.
- [x] Use the same headers for AOT detection and compilation when a parent already supplies the SDK.
- [x] Let online GPU solves reach the periodic raw seed fallback before resizing.
- [x] Use the imported SDK target for both the header probe and the local link.
- [x] Verify AOT dispatch and the CUDA benchmark for both new multiply hashes.
- [x] Keep the NVRTC-only driver usable with SDKs that lack the new hash IDs.
- [x] Check the fetched solver diagnostic without a CUDA compiler and document who selects the solver architecture.
- [x] Verify the solver target when a parent declares or configures PerfectHash before the benchmark.
- [x] Diagnose a CUDA 12 parent passing an unsupported solver architecture.
- [x] Confirm CUDA 12 solver builds with architecture flags managed by the parent.
- [x] Defer the lookup context until Chm02 releases the solver GPU and avoid retaining one for analysis only.
- [x] Clarify how counting one attempt per GPU graph affects seed normalization for raw Chm02 callers.
- [x] Confirm the optional CUDA pilot builder works with detached lookup and document the CPU benchmark setting.
- [x] Use the selected CUDA toolkit for a fetched Chm02 build when AOT is off and nvcc is outside PATH.
- [x] Preserve compiler discovery on PATH when the selected NVRTC toolkit cannot link a CUDA program.

## CUDA join and key remapping

- [x] Build and verify a device-resident exact join and dictionary remap with CompactPilot, direct addressing and optional cuCollections.
- [x] Exercise device input and Chm02 solving in the online CUDA benchmark.
- [x] Verify both examples against the source tree and a separate SDK.
- [x] Check the installed device-key API and omit unused remap payloads.
- [x] Keep Windows CPU solving independent of the CUDA solver DLL at startup.
- [x] Verify Windows solver exports for the standalone join example.
- [x] Restrict the NVRTC solver dependency search to the SDK loader's directories.
- [x] Keep the Windows join SDK check in standalone copies and stage the solver's companion CUDA runtime when needed.
- [x] Check the Windows SDK in an isolated NVRTC copy and refresh optional runtime staging on incremental builds.
- [x] Keep SDK directory names literal when tracking the optional runtime.
- [x] Check imported join SDKs in parent builds and stage the runtime used by source-built solvers.
- [x] Skip shared-kernel setup when a short probe batch cannot use automatic staging.
- [x] Preserve the Windows DLL inspection tool across configuration and staging.
- [x] Check the staging tool fallback after changing build environments.
- [x] Keep the original linker directory separate from the build shell's inspector search.
- [x] Retain the standard CMake program search when staging the Windows solver.
- [x] Preserve the shell fallback when the CMake environment still names the previous tool.
- [x] Explain how to restore optional solver staging when DLL inspection fails.
- [x] Distinguish configure-time SDK detection from build-time runtime staging in the NVRTC instructions.
- [x] Cover cross-toolchain export checks and staging of source-built solvers in the Windows instructions.
- [x] Give a single staging recovery path that also works when CMake has no cached inspector.
- [x] Keep the online benchmark usable without the optional solver at startup and honor a custom Windows SDK runtime directory.
- [x] Prefer the paired Windows solver DLL and check Linux solver startup dependencies.
- [x] Match solver DLLs to selected core configurations, honor SDK exclusions and check fallback exports.
- [x] Preserve host emit timing and probe eligible solver libraries across SDK layouts.
- [x] Allow a matching Linux solver beside an explicitly selected online library in a nested SDK.
- [x] Match the flat Release DLL fallback for parent Windows targets and clarify legacy CUDA context ownership.

## Fixed-size CHM benchmarks
- [x] Support fixed-size creation for both CHM solvers in the CUDA console.
- [x] Check CLI exhaustion with the fixed-size SDK.

## Static string keys
- [x] Check dense inputs and keep incomplete query streams out of timings.
- [x] Build and validate PhString and PhPrefix with bounded reads.
- [x] Compare checked lookups and construction against string indexes.
- [x] Bound dense prefix miss search and reserve the output directory.
- [x] Publish the whole stream exclusively and separate native driver tests.
- [x] Verify finite prefix queries and preserve private stream permissions.
- [x] Bound fallback work on dense keys and test checked Rust controls.
- [x] Check benchmark output, long prefix chains and saturated input sets.
- [x] Check rare exact misses and avoid repeating long prefix mutations.
- [x] Distinguish unsupported renames from incorrect flags in tests.
- [x] Check uniform prefix gaps, repeated suffixes and NTFS controls.
- [x] Bound mixed prefix gap search and exercise optional exact controls.
- [x] Check prefix miss feasibility before staging files.
- [x] Document constant offsets and align status and null contracts.
- [x] Bound generator scheduling and inspect large key files before loading.
- [x] Limit source reads to contributing keys and trim long pooled misses.
- [x] Validate synthetic placeholders without retaining their bytes.
- [x] Skip long outliers before mutation and test invalid placeholders.
- [x] Favor short reusable misses and skip complete exact lengths.
- [x] Retain later sibling ranges after an open byte.
- [x] Prefer short endpoint probes, prune gap scans and test Windows Unicode paths.
- [x] Link SDK probes and verify generated nested prefix IDs.
- [x] Separate resident indexes during comparisons and skip covered mutations.
- [x] Skip redundant prefix guards and exercise Rust mismatch diagnostics.
- [x] Retain compact feasibility edits and reject one-byte terminals early.
- [x] Avoid amplifying long keys when short exact misses require spaces.
- [x] Preserve long-key traffic while recovering dense short misses.
- [x] Sample admissible dense misses directly and skip covered lengths.
- [x] Recover blocked mutations by length without enumerating large alphabets.
- [x] Check Windows ISA prerequisites and diversify short misses.
- [x] Check covered prefix edits and trim ineligible fallback lengths.
- [x] Bound scratch space while testing edits against prefix terminals.
- [x] Improve radix setup, mismatch diagnostics and edit coverage.
- [x] Detect MSVC ARM64 NEON and skip singleton child searches.
- [x] Detect input errors before measurement and avoid unused padding.
- [x] Explain file assumptions and how to verify benchmark inputs.
- [x] Apply regular-file read checks to Rust and clarify retry counts.
- [x] Isolate AVX2 tests and exercise the C++ input size mismatch.
- [x] Protect staged input files and align the text benchmark readers.
- [x] Keep new output ancestors private and isolate malformed key tests.
- [x] Keep workload checks portable and reject impossible IDs before setup.
- [x] Check existing output subtrees and validate Rust input dictionaries.

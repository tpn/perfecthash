# Release Notes

## Agent Instructions

- Update this file in every change set that affects release behavior, build output, packaging, or CI/CD.
- Add new bullets under `## Unreleased` in the most relevant section.
- Keep bullets concise, user-facing, and outcome-focused.
- Do not rewrite or delete historical release sections.
- When cutting a release tag `vX.Y.Z`, copy `Unreleased` entries into a new `## vX.Y.Z - YYYY-MM-DD` section, then reset `Unreleased` to empty templates.
- If a change is not shipped, remove it from `Unreleased` before release.

## Unreleased

### Added
- Python tables accept reusable uint32 output buffers for `index_many`
  and `lookup_exact_many`. Exact lookup checks original 32-bit or 64-bit
  keys and returns `0xFFFFFFFF` on misses. Use `exact=False` to skip the
  extra verification storage on index-only tables.
- Release wheels now target manylinux 2.28 on x86-64 and Arm64, macOS 14
  on Intel and Apple Silicon, and Windows x64. CI checks repaired wheels
  in fresh Python environments.
- The Linux conda recipes now share build scripts and check that the
  Python package uses the matching full native runtime.
- All SDK profiles install `PerfectHash::PhString` for exact and prefix
  queries and `PerfectHash::PhDict` for memory-mapped integer dictionaries.
  PhDict supports four verification layouts and reads PHDICT64 v1 files.
- Create tables from unsigned decimal or hexadecimal integers in `.txt`
  files. Bulk create accepts `--TextKeys` to scan just those files.
  The Python CLI accepts `--text-keys`.
- Paste the generated `_Unity.c` into Compiler Explorer for scalar and
  batch indexing and exact lookup. Define `CPH_STANDALONE_SELFTEST` to
  check the table using only the C standard library.
- Generated C preserves 8-, 16-, 32- and 64-bit key types. Chm01 can
  hash full-width 64-bit keys with `MultiplyShiftR` or `MultiplyShiftRX`
  when a 32-bit projection is unavailable or disabled.
- Added `--CuAttemptShard=R,W` to split a fixed-size Chm02 Philox search
  across independent GPU processes. [Each rank searches every Wth attempt](docs/chm02-cuda-mainline.md#splitting-a-search-across-independent-processes).
- Added `--BinaryOnly` to create and bulk create. It saves the table and
  its `:Info` metadata without generating source files or build projects.
  Successful binary-only reruns archive the previous table directory
  under `old`. The Python CLI accepts `--binary-only`.
- `PerfectHashOnlineJit` can build CHM tables on a GPU with
  `PH_ONLINE_JIT_CREATE_FLAG_CUDA_SOLVE`. The new CUDA C++17 runtime
  header supports precompiled lookup for Chm01, Chm02 and CompactPilot.
  The CUDA benchmark accepts `--cuda-solve` and `--compile-mode aot`
  independently.
- `PH_ONLINE_JIT_CREATE_FLAG_NO_TABLE_RESIZE` keeps the original CHM
  graph size. Search stops at the CPU threshold of 4096 attempts or
  the configured CUDA budget. Exhaustion returns `0xE0040082` and no
  table. CompactPilot and nonzero initial resizes are incompatible.
- Added symmetric `XorShiftMultiplyRX` (3 seeds, 1 multiply/leg) and
  `MultiplyXorShiftMultiplyRX` (5 seeds, 2 multiplies/leg) hash functions across
  scalar C, AVX2, AVX-512, ARM64 NEON, RawDog JIT (x64 & ARM64), LLVM JIT,
  CUDA `Chm02`, NVRTC/CUDA codegen, C/C++/Rust/Python codegen, Online C APIs,
  and Python bindings.
- Added `--DisableOddSeeds` (`--UseRawSeeds`), `PH_ONLINE_JIT_CREATE_FLAG_DISABLE_ODD_SEEDS`,
  `PH_ONLINE_RAWDOG_CREATE_FLAG_DISABLE_ODD_SEEDS`, and Python `disable_odd_seeds` /
  `--disable-odd-seeds` to revert to unfiltered RNG seed draws for A/B comparison.
- Release automation now builds bundled standalone Python wheels for the `full`
  profile and a matching source distribution on Linux x86_64.
- Conda packaging now includes a `perfecthash-python` output, and the top-level
  `perfecthash` package now installs both the native full profile and the
  Python package.
- Release automation now publishes bundled Python wheels to TestPyPI from the
  shared `release.yml` workflow before any real PyPI publish.
- The online CUDA console accepts `--no-table-resize` for fixed-size
  CPU and GPU CHM builds.
- The new CUDA join and remap example checks full keys and returns
  original row IDs or payloads. The online CUDA benchmark accepts
  `--cuda-pilot` to build a CompactPilot table from device keys.

### Changed
- FetchContent and subdirectory builds with installation enabled now build
  the entire exported profile. With `PERFECTHASH_ENABLE_INSTALL=OFF`
  these builds exclude unused core and companion libraries from the
  default build. Assembly and resource targets can still build.
- MSVC installs keep separate CMake artifacts for each configuration.
  Standalone tools still use the flat files from the last installation.
- Windows x64 assembly builds no longer need WDK headers. The source
  tree no longer bundles IACA, pdbex, timemem or deviceQuery.
- Native archives, CMake installs, Python distributions and conda packages
  include `THIRD-PARTY-NOTICES.md` alongside the project license.
- Python table construction and batch queries now reject misaligned,
  non-contiguous, signed or incorrectly sized typed buffers. Use an aligned
  native uint32 or uint64 buffer matching the table, or pass an iterable
  of Python integers. Byte sequences and byte-sized Python arrays and
  memoryviews retain their one-key-per-element behavior.
- Retired the unsupported `Modulus` mask (ID 1). Use `And` (still ID 2).
  Name lookup no longer resolves `Modulus`. The CLI, creation, table-size
  lookup and loading reject unsupported masks with
  `PH_E_INVALID_MASK_FUNCTION_ID`. Create and bulk create check the mask
  before binding the output directory. For capability checks, use
  `IsSupportedPerfectHashMaskFunctionId` in place of the removed
  `IsModulusMasking` helper. The header now defines the IDs explicitly
  and no longer provides the `EXPAND_AS_MASK_FUNCTION_ENUM` macro.
  The message ID for
  `PH_E_INITIAL_RESIZES_NOT_SUPPORTED_FOR_MODULUS_MASKING` remains
  reserved, but creation no longer returns this error.
- The installed and generated copies of `CompiledPerfectHashMacroGlue.h`
  no longer define the unused hash and index modulus macros. Generated
  tables still expose both masks and the FastRange bank sizes.
- Loading an And table with inconsistent mask dimensions now returns
  `PH_E_INVARIANT_CHECK_FAILED`. A seed count that disagrees with the
  hash function returns `PH_E_INVALID_NUMBER_OF_SEEDS`.
- `--TryInferKeySizeFromKeysFilename` now matches the entire trailing
  number. `Ids164.keys` defaults to 32 bits. Use `Ids1-64.keys` or pass
  `--KeySizeInBytes=8` without inference for 64-bit binary data. The
  loader rejects partial keys at the end of a binary file.
- With `--SkipKeysVerification`, a binary file containing zero now
  selects a bipartite graph for the curated Chm01 and Chm02 hashes.
  This requires `And` and `--GraphImpl=3` and excludes
  `--UseOriginalSeededHashRoutines`.
- With `--SkipKeysVerification` and pinned or weighted seeds for a
  curated hash, binary inputs now default to 4,096 attempts before a
  permitted resize, including during best-graph search. Set
  `--AttemptsBeforeTableResize` or an explicit attempt limit to
  control the search.
- CUDA `Chm02` can screen wider batches during long FastRange searches
  on small graphs when the first solution wins and coverage is skipped.
  A single search using two to eight GPUs can now screen up to 128
  candidates per GPU in each late wave.
- CUDA `Chm02` no longer requires the host cuRAND library at runtime.
  Batched screening avoids retrying atomic updates when many leaves
  share a neighbor.
- Create and bulk create reject `--CreateOnly` when a post-create test or
  JIT compilation needs the in-memory table. JIT compilation now keeps
  that table even with `--SkipTestAfterCreate`.
- Accelerated key statistics for sorted 32-bit inputs. Verified 32-bit
  FastRange CUDA solves can skip rebuilding the CPU graph in first-winner
  mode when memory coverage is skipped. CPU comparison counters stay at
  zero when no comparison runs. `--CompareGpuAndCpuGraphs` now checks the
  GPU peel order and CPU acyclicity even when CUDA debug logging is off.
  A disagreement stops creation instead of retrying with new seeds.
- Chm02 now counts each GPU attempt and its CPU reference check once.
  Fixed and maximum attempt budgets can therefore allow more GPU work.
  Seed normalization follows the new attempt numbers, so raw Chm02 runs
  with CPU checks can produce different tables for the same RNG seed.
- Multiplicative 32-bit random seed draws now default to odd (`|= 1`, with
  Classic non-bipartite even-attempt singly-even alternation on
  `MultiplyShiftRX` and equal-5-bit-count `MultiplyShiftR`/`Mulshrolate2RX` so
  `0x80000000` avoids guaranteed odd-multiplier fixed-point self-loops whenever
  its shifted/rotated bit remains nonzero), shift/rotate seed bytes are
  normalized into valid ranges (`[1, 31]` for rotational/xorshift hashes and
  FastRange `MultiplyShiftR`; `[0, HashShift]` for power-of-two
  `MultiplyShiftR`), and after 64 attempts at a given table size every 4th
  attempt falls back to raw RNG seed draws across all CPU solving modes and
  CUDA `Chm02` host-side seeding (`GraphCuLoadNewSeeds`) unless
  `--DisableOddSeeds` is set.
- Consolidated the supported hash roster to the curated symmetric 6-hash set
  (`MultiplyShiftR`, `MultiplyShiftRX`, `Mulshrolate2RX`, `Mulshrolate4RX`,
  `XorShiftMultiplyRX`, `MultiplyXorShiftMultiplyRX`), retiring asymmetric
  `Mulshrolate1RX`/`Mulshrolate3RX` and 34 legacy hash variants. This is an
  intentional breaking renumbering of native/CLI numeric hash IDs (`1..6`),
  public online hash enums (`PH_ONLINE_JIT_HASH_FUNCTION` and
  `PH_ONLINE_RAWDOG_HASH_FUNCTION` `0..5`, guarded at runtime by Python
  `PhOnline*GetHashAbiVersion() == 2` checks, advisory C ABI version queries,
  and `PerfectHashLLVM`/`PerfectHashCuda` V2 plugin symbols;
  `PhOnlineJitGetTableMetrics()` also now reports the public
  `PH_ONLINE_JIT_HASH_FUNCTION` enum in `HashFunctionId`), and `.pht1` on-disk
  headers (bidirectional V2 magic + `CuratedHashSetV2`; pre-cull `.pht1` files
  must be regenerated).
- The supported Python package now resolves its version from the same tag/CI
  inputs as the native release path instead of using a hard-coded pre-release
  version string.
- Linux branch CI now validates the root Python package, bundled-wheel build,
  and runtime smoke path on the `linux-x86_64-py313` leg.
- The published Python distribution name is now `tpn-perfecthash`, while the
  import package and CLI entry point remain `perfecthash` and `ph`.

### Fixed
- The CLI aligns guard pages to the runtime page size so an Arm64 build
  made on a 4 KiB system can write CSV rows on a larger-page kernel.
- Creation ignores cached And table sizes that would leave fewer edges
  than keys after the key set grows.
- Generated C tables now retain all 64 bits of values written with
  `--ValueSizeInBytes=8`, including carries on interlocked increments.
  The default value width remains four bytes. Creation now rejects
  value widths other than 4 and 8, including values previously rounded
  up to a supported width.
- Combining `--FixedAttempts` with `--MinAttempts` or `--MaxAttempts`
  now returns the documented argument error before starting the search.
- Generated C `IndexBsearch` compares the original full-width key and
  returns `(CPHINDEX)-1` for a miss. Check for this value before indexing
  a payload array. Index-only builds also provide this function when
  the library includes keys.
- With the seed overrides described above, best-graph searches now
  have a default attempt limit. Repeating a solved graph can no longer
  block creation while waiting for another improvement. See
  `--AttemptsBeforeTableResize` for the budgets and overrides.
- CSV bitmap statistics recognize contiguous runs that reach bit 31
  of a 32-bit key or bit 63 of a 64-bit key.
- CMake now honors explicit `-mcpu` and `-march` flags in C and C++ builds.
  This prevents the default `-march=native` from enabling instructions
  unavailable on the target CPU when building on a different machine.
- `--AttemptsBeforeTableResize` rejects invalid or overflowing unsigned
  32-bit values so the requested search budget cannot silently wrap.
- RNG and CUDA RNG seeds, subsequences and offsets now preserve hexadecimal
  values on platforms where a second decimal conversion read them as zero.
  Replaying a command with hexadecimal inputs can therefore change the
  result. Negative, malformed or overflowing values are rejected. A leading
  `+` is still accepted. Reusing a context now restores the default
  Philox generator, zero subsequence and zero offset for omitted options.
- When CMake warns that it disabled CUDA because it could not find a
  compiler or toolkit, the CPU build no longer references GPU symbols.
- Chm02 reports worker failures to the caller and discards failed GPU
  contexts. A failed key upload no longer hangs the Windows solver when
  standard input is redirected.
- Tag-triggered conda publication now expands the built package artifact list before invoking the Anaconda CLI, avoiding literal `**` glob failures in GitHub Actions.
- Standalone bundled Python wheels now report the installed package version
  correctly outside a git checkout by preferring wheel metadata at runtime.
- Python release publication now uses GitHub OIDC trusted publishing instead of
  long-lived index API tokens.

### Docs
- Release, packaging, CI, and Python docs now describe the root Python package,
  bundled-wheel release assets, and the legacy status of `python/`.
- Release docs now cover the GitHub environment approvals and TestPyPI/PyPI
  trusted publisher setup for Python releases.

## v0.72.2 - 2026-03-08

### Added
- No new additions.

### Changed
- No changes.

### Fixed
- Tag-triggered Linux conda packaging now installs and resolves NASM reliably on GitHub runners by provisioning `nasm` in the workflow environment and preferring PATH-based NASM discovery before BUILD_PREFIX fallback.

### Docs
- No documentation-only updates.

## v0.72.1 - 2026-03-08

### Added
- No new additions.

### Changed
- No changes.

### Fixed
- Improved tag-triggered conda packaging NASM discovery by allowing the recipe build to prefer a BUILD_PREFIX-provided assembler when available.

### Docs
- No documentation-only updates.

## v0.72.0 - 2026-03-07

### Added
- Repo-local release-engineering and conda-packaging skills now capture the maintainer workflows used to cut releases, validate conda packages, and publish org-channel artifacts.

### Changed
- Installed public headers now live under `include/PerfectHash/`, and public consumers use `<PerfectHash/...>` include paths instead of polluting the flat include directory.
- Conda packaging now propagates the package version into CMake/binaries via `PERFECTHASH_VERSION_OVERRIDE`, so org-channel builds report the shipped version instead of the latest git tag.

### Fixed
- Windows RawDog MASM header generation now resolves the new public include root correctly after the header-layout refactor.
- Conda profile variants now declare solver-level mutual exclusion, preventing co-install of conflicting profile packages.

### Docs
- Added `docs/packaging.md` and refreshed release/CI notes to reflect the current conda workflow, org-channel publishing, and release-versioning policy.

## v0.70.7 - 2026-02-28

### Added
- No new additions.

### Changed
- Dependency-mode defaults now disable `PERFECTHASH_BUILD_EXES` and `PERFECTHASH_ENABLE_TESTS` when PerfectHash is consumed as a subproject.

### Fixed
- FetchContent consumer `ALL` builds now avoid multi-target RawDog header generation races for `online-rawdog-llvm` and `full` profiles.

### Docs
- Release engineering ledgers now include the full FetchContent profile-matrix validation and `v0.70.7` release verification trail.

## v0.70.6 - 2026-02-28

### Added
- No new additions.

### Changed
- Conda recipe now relies on canonical `build.sh` behavior without duplicate `build.script` declaration.
- Conda recipe build requirements now include `nasm` for Linux/macOS assembly builds.

### Fixed
- Windows release packaging now uses strict error handling and consistent stage/package naming so `.zip` artifacts are generated reliably.

### Docs
- Updated release engineering ledgers with post-release validation outcomes and run references.

## v0.70.5 - 2026-02-28

### Added
- Tag-derived CMake version resolution with optional explicit override for release automation.
- CMake package export/config support for downstream `find_package(PerfectHash CONFIG REQUIRED)` usage.
- Build profiles: `full`, `online-rawdog`, and `online-rawdog-llvm`.
- New consumer example at `examples/cmake-fetchcontent-consumer` covering FetchContent and installed-package flows.
- Auto-generated release note script (`ci/generate-release-notes.sh`) for commit summaries since prior tag.
- New tag-cut helper `ci/cut-release.sh` with preflight checks and optional tag push.

### Changed
- Release scripts now resolve version from git tags before file-based fallbacks.
- Release scripts and GitHub release workflow now support profile-aware builds and profile-tagged artifact names.
- Release workflow now generates release body content from repository history plus curated notes.
- Release docs now direct maintainers to use `ci/cut-release.sh` for cutting tags.

### Fixed
- Installed CMake package now exports only profile-relevant targets, enabling slim-profile install + consume flows.
- Slim-profile FetchContent consumers no longer pull unnecessary ALL-target build edges that caused RawDog object race failures.

### Docs
- Release engineering ledgers added under `agents/RELEASE-ENGINEERING-*`.
- Removed references to the legacy manual version-bump flow.

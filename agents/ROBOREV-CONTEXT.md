# Roborev Context For PerfectHash

This file provides review context for Roborev and the main Codex session in
this repo.

## What This Repo Covers

PerfectHash spans several surfaces that often move together:

- native library and CLI code under `src/**` and `include/**`,
- generated-file plumbing in `src/PerfectHash/**`,
- Python bindings and tests under `python/perfecthash/**` and `python/tests/**`,
- build, preset, packaging, and release automation under `CMakeLists.txt`,
  `CMakePresets.json`, `ci/**`, `conda/**`, and `scripts/**`.

## Review Boundary

When reviewing a diff:

- focus on correctness, regressions, missing targeted validation, and docs/API
  drift in the touched scope,
- prefer concrete findings tied to the actual files changed,
- avoid broad cleanup asks unless the current diff makes them necessary,
- verify added source files are mirrored in the relevant CMake and Visual
  Studio project files when required.

## Threat Model & Out-of-Scope Findings

- **Trusted local filesystem and build environment**: CLI commands, offline
  table/code generators, CMake configure and runtime-staging scripts, benchmark
  drivers, Python helpers, and `examples/**` run under the invoking developer's
  own account on trusted local inputs. Do **not** flag adversarial concurrent
  filesystem mutation (mid-command symlink retargeting, inode recycling,
  `renameat2` / `RENAME_EXCHANGE` rollback races, POSIX/macOS extended ACL or
  xattr preservation, file leases, NTFS reparse/trailing-dot aliasing, or
  Unicode NFD caseless path collisions).
- **Proportionality over defensive bloat**: Prefer small, readable, idiomatic
  code. Flag over-engineering when defensive wrappers or helper scripts grow
  disproportionate to the feature, and rely on existing solver attempt/resize
  bounds rather than requesting static algebraic unsolvability provers for
  expert/debug flags such as `--Seeds`.

## Priority Review Areas

For new or changed PerfectHash flag sets in C sources and headers, including
standalone `<stdint.h>` APIs, reject `#define *_FLAG_*` bitmasks and raw
integer `Flags` parameters or fields. Leave unrelated declarations and
constants from external APIs alone.
Require documented `typedef union _*_FLAGS` bitfields with per-bit comments,
whole-word views, a size check and an inline `IsValid*Flags()` padding check.
Standalone headers put the unsigned word first. Check pointer direction
and nullability, e.g. `_In_opt_ PCPH_*_FLAGS` or `_Out_ PPH_*_FLAGS`.
Structs embed `PH_*_FLAGS Flags;`. When converting `PerfectHashWasm.h`,
allow `PH_WASM_FLAGS` by value only for `PhWasmSolveChm01`,
`PhWasmBuildChm01FromSeeds` and `PhWasmBuildChm01FromSeedsEx`. Check for
Clang's `transparent_union` on the wasm32 C union with `AsULong` first.
Require a JS test that checks the effect of a nonzero flag. An `i32`
parameter can also carry an address.

Review the following areas when the diff touches them.

- generated-file ordering and callback wiring invariants,
- curated good-hash selection consistency in `include/PerfectHash/PerfectHash.h`,
- CMake preset/build-profile regressions across default, online, and CUDA paths,
- Python CLI/API behavior drift relative to docs and tests,
- missing CTest or `pytest` coverage for changed user-facing behavior,
- release/versioning mistakes when release notes, packaging, or workflows are
  touched.

## Validation Expectations

Prefer targeted validation for the touched area, for example:

- `env -u PYTHONPATH uv run pre-commit run --files ...`
- `env -u PYTHONPATH uv run pytest`
- `cmake --build ...`
- `ctest --test-dir ... --output-on-failure`

If a finding depends on a platform-specific path, call out the exact platform,
build profile, or preset implicated.

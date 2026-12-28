# PerfectHash Agent Notes

## C coding style (Cutler Normal Form)
- All C code and C headers (`src/**/*.c`, `include/**/*.h`, generated C templates, and C-style CUDA kernels in `src/PerfectHashCuda/**`) follow Windows NT **Cutler Normal Form (CNF)**:
  - **Capitalized (`PascalCase`) identifiers**: Every local variable, loop counter (`Index`, `Outer`, `Inner`, `Offset`, `Count`), function parameter, struct/union field, function name, and macro parameter must be `PascalCase` (e.g., `NumberOfKeys`, `TableInfoOnDisk`, `Vertex1`, `Result`). Never use `snake_case`, `camelCase`, lowercase loop variables (`i`, `j`, `b`, `v`), or Hungarian `g_`/`m_`/`s_` prefixes.
  - **Types, structs, and macros**: Use `_UPPER_SNAKE_CASE` struct/union tags with `UPPER_SNAKE_CASE` value typedefs and `P...`/`PC...` pointer typedefs (`typedef struct _FOO_BAR { ... } FOO_BAR, *PFOO_BAR;`). Preprocessor macros/constants use `UPPER_SNAKE_CASE`; enum members use `PascalCase`. Prefer NT primitive types (`ULONG`, `ULONGLONG`, `USHORT`, `BYTE`, `PBYTE`, `BOOLEAN`, `SIZE_T`, `PVOID`, `HRESULT`, `VOID`, `TRUE`, `FALSE`) in internal modules; standalone public ABI headers may use `<stdint.h>`/`<stddef.h>` types while still keeping all identifier names `PascalCase`.
  - **Top-of-block declarations**: Declare local variables at the top of their enclosing function or scope block before executable statements (keep `.c` files clean under `-Wdeclaration-after-statement` and avoid C99 `for (ULONG Index = 0; ...)` initial declarations).
  - **Function & control-flow formatting**: Place qualifiers and return type on their own lines above the function name (at column 0), indent parameters 4 spaces one per line with SAL annotations (`_In_`, `_Out_`, `_Inout_`, `_In_reads_`, `_Out_writes_`), put the closing `)` indented 4 spaces on its own line, and place `{` at column 0. Use 4-space indentation (spaces only, 80-column target width), always brace `if`/`else`/`for`/`while` bodies, use `/*++ ... --*/` file banners, and format multi-line comments with `//` border lines.

## API documentation and developer tools
- Follow `skills/api-docs/SKILL.md` when translating Cutler and binding contracts into Quarto chapters. Run `uv run ph docs inventory` and `uv run ph docs check-api` to compare source and guide coverage.
- Use `uv run ph docs build` and `uv run ph docs check` for the guide. Use `uv run ph dev lint` (`--fix` to format/sync) for fast preflight checks (`tsa` macro alignment, `raw-c-strings` sync, `PerfectHashFileWork.h` ordering invariants, `ruff`, `black`, `mypy`, JS/Rust/config hygiene), `uv run ph dev install-hooks` to configure local Git `pre-commit` hooks, and `uv run ph dev --help` for key extraction, code generation, WASM builds and package notice checks.

## How to add new generated files
- Add a new entry to `src/PerfectHash/PerfectHashFileWork.h` in the `VERB_FILE_WORK_TABLE` macro with the right suffix/extension/EOF size; keep invariants (streams follow their owning files, VC project entries stay contiguous, context file entries stay contiguous).
- Implement the prepare/save callbacks in `src/PerfectHash/Chm01FileWork*.c`; if a stage is intentionally unused, add a `#define PrepareXxxChm01 NULL` or `#define SaveXxxChm01 NULL` in `src/PerfectHash/Chm01FileWork.h`.
- If you need a new file extension, add a `UNICODE_STRING` in `src/PerfectHash/PerfectHashConstants.c` and reference it in the file work table entry.
- Register new source files in `src/PerfectHash/CMakeLists.txt`; for Visual Studio builds, mirror additions in `src/PerfectHash/PerfectHash.vcxproj` and `src/PerfectHash/PerfectHash.vcxproj.filters`.
- If the filename needs custom path behavior (special base name, directory, or stream rules), update `src/PerfectHash/Chm01FileWork.c` where paths are constructed.
- Update tests or CMakeLists generators if the new file needs compilation or validation coverage.
- See `skills/add-new-file/SKILL.md` for the full step-by-step checklist.

## Main hash functions
- Use `PERFECT_HASH_GOOD_HASH_FUNCTION_TABLE_ENTRY` and `IsGoodPerfectHashHashFunctionId()` in `include/PerfectHash/PerfectHash.h` to identify the curated hash set for downstream outputs.
- Current good set: MultiplyShiftR, MultiplyShiftRX, Mulshrolate2RX, Mulshrolate4RX, XorShiftMultiplyRX, MultiplyXorShiftMultiplyRX.

## File enum capacity
- File enums are tracked via a 64-bit bitmap. When we run out of bits, add a new enum group with a `_2`, `_3`, etc. suffix and keep the existing enum ordering rules intact.

## Packaging
- Use `skills/perfecthash-conda-packaging/SKILL.md` for PerfectHash conda build/smoke-test/upload flows, Anaconda.org org-channel publishing, and conda-forge bootstrap/feedstock workflow updates.

## Release Engineering
- Use `skills/perfecthash-release-engineering/SKILL.md` for tag-first release cutting, release workflow validation, release-notes/doc synchronization, and release automation audits.
- Release versioning rule: reserve patch (`X.Y.Z`) bumps for release-oriented non-functional fixes only. Use a minor or major bump for functional changes, new features, or user-visible behavior changes.

## macOS Pre-PR Verification (`ssh air`)
- GitHub-hosted macOS runners (`.github/workflows/macos.yml` and the `macos-*` legs of `.github/workflows/rust.yml`) are disabled on `pull_request` (they still run on `push` to `main` and `workflow_dispatch`).
- Before opening or updating any PR that touches native C/C++ sources or headers, CMake/build configs, CLI/codegen, Python bindings/CLI, or `rust/**` (skip only for pure docs/markdown/UI/WASM/CUDA-only changes), run equivalent macOS verification on `ssh -x air` (Apple Silicon macOS 15, 8 cores / 16 GB RAM) and record the result in the PR description or ledger:
  - **Isolation & cleanup**: Never mutate `~/src/perfecthash` on `air`. Stream the committed tree into a unique `/tmp/ph-air-<slug>-$$` directory, cap build concurrency at `-j 6`, and always remove `/tmp/ph-air-<slug>-$$` on exit (`trap`):
    ```bash
    REMOTE_TMP="/tmp/ph-air-$(basename "$PWD")-$$"
    trap 'ssh -x -o BatchMode=yes air "rm -rf $REMOTE_TMP" >/dev/null 2>&1 || true' EXIT
    git archive --format=tar HEAD | gzip -1 | ssh -x -o BatchMode=yes air "mkdir -p $REMOTE_TMP/src && tar -xzf - -C $REMOTE_TMP/src"
    ```
  - **Baseline native `arm64` gate (~55s, required for all non-excluded PRs)**: Activate the matching Conda toolchain (`dev-macos_os-macos_arch-arm64_py-313_cuda-none_compiler-llvm`), pass `-D_LIBCPP_DISABLE_AVAILABILITY` for LLVM 21 `libc++` `<charconv>` under `MACOSX_DEPLOYMENT_TARGET=14.0`, build Release, and run `fast` CTests:
    ```bash
    ssh -x -o BatchMode=yes air "set -euo pipefail
      source \"\$HOME/mambaforge/etc/profile.d/conda.sh\"
      conda activate dev-macos_os-macos_arch-arm64_py-313_cuda-none_compiler-llvm
      export MACOSX_DEPLOYMENT_TARGET=14.0
      export CXXFLAGS=\"\${CXXFLAGS:-} -D_LIBCPP_DISABLE_AVAILABILITY\"
      cd $REMOTE_TMP/src
      cmake --preset ninja-multi -DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF
      cmake --build build --config Release -j 6
      ctest --test-dir build -C Release -L fast --no-tests=error --output-on-failure -j 4"
    ```
  - **Scope-matched checks on `air`**:
    - *CLI / `PerfectHashFileWork` / codegen edits*: also run `ctest --test-dir build -C Release -R '^perfecthash[.]cli[.]' --output-on-failure -j 3`.
    - *Public headers / `OnlineJit` / SDK / x86-64 Darwin or CMake export edits*: install to `"$REMOTE_TMP/prefix"` and build + `ctest` `tests/installed-online-jit` (with `DYLD_LIBRARY_PATH` and `DYLD_FALLBACK_LIBRARY_PATH` unset), and verify Intel `x86_64` Mach-O compilation/linking in a clean subshell (`unset CC CXX CFLAGS CXXFLAGS LDFLAGS SDKROOT CONDA_BUILD_SYSROOT && CC=/usr/bin/clang CXX=/usr/bin/clang++ cmake --preset ninja-multi-macos-x86_64 -DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF -DPERFECTHASH_ENABLE_LLVM=OFF && cmake --build build-macos-x86_64 --config Release -j 6`; compile-verify only—do not run AVX/VAES x86_64 JIT tests under Rosetta 2).
    - *Python edits (`python/**`, packaging)*: install `"$REMOTE_TMP/prefix"` and run `PERFECTHASH_PREFIX="$REMOTE_TMP/prefix" env -u PYTHONPATH pytest -q python/tests`.
    - *Rust / `OnlineCore` FFI edits (`rust/**`)*: run `(cd "$REMOTE_TMP/src/rust" && cargo test --workspace)` (~15s).

## Roborev Workflow
- Repo-local Roborev defaults live in `.roborev.toml`; review scope and operating notes live in `ROBOREV-CONTEXT.md`, `ROBOREV-LOCAL.md`, and `ROBOREV-PLAYBOOK.md`.
- For new machines or fresh clones, use `ROBOREV-BOOTSTRAP.md` and `scripts/bootstrap-roborev-local.sh` instead of `roborev init`; this repo already tracks its Roborev config and hook scripts.
- After every local commit in this repo, wait for the automatic Roborev review to finish with `roborev wait`, inspect it with `roborev show HEAD`, and address actionable findings before considering the work complete.
- Use `scripts/roborev-matrix-review.sh HEAD^..HEAD` for an explicit two-agent commit-level gate, and `scripts/roborev-matrix-review.sh` for a branch-level gate before push or PR updates.
- Read `.roborev/last-review.md` after the matrix script finishes and fix any concrete correctness, regression, build, packaging, or docs issues it identifies in the touched scope.

## Review Convergence & Anti-Rabbit-Hole Guardrails
- **Advisory reviews & 3-round cap**: Automated and multi-agent reviews (`roborev`, matrix gates, Fable, Astra) are advisory quality checks, not an unbounded unanimous-zero loop. Cap review-and-fix iterations at **3 rounds** per feature/PR; after Round 3, only genuine High-severity correctness, crash/UB, ABI, or CI failures warrant further code edits, and remaining Medium/Low items should be dispositioned briefly in the PR description or ledger (or escalated to the user if genuinely ambiguous).
- **Trusted-local-filesystem threat model**: CLI commands, offline generators, CMake scripts, Python helpers, benchmarks, and `examples/**` assume a non-adversarial local developer/build environment. Do **not** implement kernel/daemon-grade TOCTOU defenses (such as `renameat2`/`RENAME_EXCHANGE` rollback state machines, symlink-hop pinning, POSIX/Darwin ACL preservation, file leases, NTFS reparse/object-ID pinning, or Unicode NFD path-folding tables) to satisfy hypothetical concurrent-attacker review comments—disposition them as out of threat model.
- **Proportionality & diff-budget circuit breaker**: Check `git diff --stat` after every review-fix pass. A defensive fix must remain small and proportional to the feature; never build a multi-hundred-line subsystem (or static algebraic prover for expert flags like `--Seeds`) to guard a corner case when normal error returns or existing attempt/resize bounds suffice. If a defensive wrapper begins generating secondary review findings in the wrapper itself, revert to the simple baseline and document the boundary.

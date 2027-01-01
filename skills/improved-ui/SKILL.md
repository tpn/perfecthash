---
name: improved-ui
description: Agent companion for the PerfectHash UI: command builder guidance, environment/bootstrap steps, build flows, tests, and analysis checkpoints.
---

# Improved UI Companion

## User / Create
- Generate a CLI command for a single keys file:
  - `PerfectHashCreate.exe <KeysPath> <OutputDir> Chm01 MultiplyShiftRX And <MaxConcurrency>`
- Bulk create across a keys directory:
  - `PerfectHashBulkCreate.exe <KeysDir> <OutputDir> Chm01 MultiplyShiftRX And <MaxConcurrency>`
- UI runner (local):
  - Use Node.js 24 and `cd ui && npm ci`.
  - `npm run server` starts the loopback-only runner. Keep the shell API private.
  - Or `npm run dev:full` to run UI + runner together.
- Set `PERFECTHASH_UI_SERVER_PORT` for both Vite and the runner to override port 7071.
- Create can target a custom endpoint via `VITE_RUNNER_URL`.
- Recommended hash set for exploration: MultiplyShiftR, MultiplyShiftRX, Mulshrolate2RX, Mulshrolate4RX, XorShiftMultiplyRX, MultiplyXorShiftMultiplyRX.
- Use repository-relative paths in the runner. The POSIX executables omit `.exe`.
- Keep `keys/HologramWorld-31016.keys` at 32 bits. Inference treats its trailing 16 as a width.
- Select classic, `--UseBipartiteGraph` or `--UseFastRange` with And masking.
- For Chm02 supply `--CuConcurrency=1` or another positive count within total concurrency.
- Common flags:
  - `--SkipTestAfterCreate` to skip verification/benchmarks.
  - `--Compile` to build generated outputs (msbuild must be on PATH).
  - `--IndexOnly` to omit table values array and associated projects.

## Developer / Environment
- Install OS dependencies:
  - `scripts/install-deps/ubuntu.sh`
  - `scripts/install-deps/fedora.sh`
  - `scripts/install-deps/arch.sh`
  - `scripts/install-deps/windows.ps1`
- Optional Rust/Cargo install:
  - `WITH_RUST=1 scripts/install-deps/ubuntu.sh`
  - `WITH_RUST=1 scripts/install-deps/fedora.sh`
  - `WITH_RUST=1 scripts/install-deps/arch.sh`
  - `WITH_RUST=1 powershell -ExecutionPolicy Bypass -File scripts/install-deps/windows.ps1`
- Linux conda environment:
  - `mamba env create -f conda/environments/dev-linux_os-linux_arch-x86_64_py-313_cuda-none_compiler-llvm.yaml`
  - `mamba activate dev-linux_os-linux_arch-x86_64_py-313_cuda-none_compiler-llvm`
- UI setup:
  - `cd ui && npm ci`
- Environment UI bootstrap:
  - Use the Bootstrap button to run system prerequisites then conda create.
  - Conda create uses composable Python/CUDA/compiler selections and `conda run`.
  - The runner uses noninteractive sudo. For password-protected installs, run the displayed script in a local terminal and use Create for the Conda step.

## Developer / Build
- Configure and build with Ninja Multi-Config:
  - `cmake --preset ninja-multi`
  - `cmake --build build --config Release`
- Generate and build a Visual Studio solution on Windows x64
  - `cmake -S . -B build-vs -A x64`
  - `cmake --build build-vs --config Release --parallel`
- Build UI:
  - Use the CMake configure/build/install rows to run `cmake` commands with selected generators, build types, and PerfectHash options.

## Developer / Test
- For the Visual Studio solution, use `build-vs` in place of `build` in the CTest commands below.
- CMake/CTest:
  - `ctest --test-dir build -C Release --output-on-failure`
- CLI regression:
  - `ctest --test-dir build -C Release --no-tests=error -R '^perfecthash[.]cli[.](create|bulk)$'`
  - `ctest --test-dir build -C Release --no-tests=error -R '^perfecthash[.]cli[.]codegen'`
- UI:
  - `cd ui && npm test`
  - `cd ui && npm run test:e2e`

## Analysis
- Set **JSONL output** to a path without whitespace (`--JsonOutput=<path>`) or `-` for standard output. Telemetry is off by default.
- Each run replaces the specified file and writes one JSON object per completed solve, even with `--NoFileIo`.
- Check `table_create_result === "S_OK"` before comparing timings. An exhausted attempt budget can exit zero.
- Keep the `.pht1` table and `:Info` together when using `--BinaryOnly`.
- Use the curated good hash set when benchmarking.
- Track output DLL size and Index() throughput across runs.

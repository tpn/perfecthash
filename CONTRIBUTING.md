# Contributing to PerfectHash

## How to contribute

- Search [GitHub Issues](https://github.com/tpn/perfecthash/issues).
  If nothing matches, open an issue to ask for support, report a bug
  or request a feature. For a bug, include the commit,
  OS, architecture, compiler, exact command, expected and actual results,
  and a minimal shareable key set or generator. For a feature, describe the
  workload and the behavior you need.
- Fork the repository, branch from `main` and open a focused pull request
  against `main`. For code generation or JIT changes, include a test that
  compares the emitted code with the reference implementation. Identify
  the backend and vector widths you exercised.
- Submit reproducible CPU measurements to
  [tpn/perfecthash-benchmarks](https://github.com/tpn/perfecthash-benchmarks).
  Run `python3 scripts/run_benchmark.py` there, follow its validation
  instructions and review the results for private data before opening a PR.

## Build and test

Start at the repository root with CMake 3.20 or newer, Ninja, Python 3.12+
and Rust (including Cargo) on your path. CMake downloads GoogleTest.
Generated C++ tests need a 64-bit toolchain with C++23 support.
Choose Clang or GCC on Linux or Xcode Command Line Tools on macOS.
On Windows, use [Visual Studio Developer PowerShell](README.md#windows)
with the C++ tools targeting x64 or ARM64.
On Linux and macOS, install Make too. The code generation tests build
generated projects with Unix Makefiles as well as testing the Ninja build.
The [development environments](conda/environments) list CI dependencies.

### CPU and generated Rust

Generated projects detect CUDA independently, even in a CPU build. If
the toolkit is installed but no GPU is usable, build and test in a shell
without CUDA tools. Alternatively, with CMake 3.21+, save these lines as
`no-cuda.cmake` outside the checkout and set the `CMAKE_TOOLCHAIN_FILE`
environment variable to its absolute path in a fresh shell.

```cmake
set(CMAKE_CUDA_COMPILER "NOTFOUND" CACHE FILEPATH "" FORCE)
set(CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit ON CACHE BOOL "" FORCE)
```

Keep that variable set through CTest so nested builds inherit it. Use
a separate shell without the override for CUDA builds.

Run the same out-of-tree Release build on all three platforms. The last
command reruns just the code generation tests, which include Cargo tests
and execution of generated Rust programs.

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib -DPERFECTHASH_ENABLE_LLVM=OFF -DPERFECTHASH_ENABLE_TESTS=ON -DBUILD_TESTING=ON
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --no-tests=error --output-on-failure
ctest --test-dir build-cpu -R "^perfecthash[.]cli[.]codegen" --no-tests=error --output-on-failure
```

### CUDA and online LLVM JIT

The full CUDA suite requires a compatible GPU, driver and CUDA Toolkit
with `nvcc` on Linux or Windows. Without a GPU, use the CPU workflow above.
Use `PERFECTHASH_USE_CUDA` to enable CUDA. CMake ignores
`-DPERFECTHASH_ENABLE_CUDA=ON`.

```sh
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DPERFECTHASH_USE_CUDA=ON
cmake --build build-cuda --target PerfectHashCuda all --parallel
ctest --test-dir build-cuda --no-tests=error --output-on-failure
```

For the online JIT, install LLVM 15+ development files. If discovery fails,
pass `"-DLLVM_DIR=path/to/lib/cmake/llvm"` with the directory containing
`LLVMConfig.cmake`. On Windows ARM64, keep the absolute path to the LLVM
development archive's `bin` directory on `PATH` so tests can load
`LLVM-C.dll`.
Both builds name the plugin target explicitly so that a missing optional
dependency fails the build.

```sh
cmake -S . -B build-llvm -G Ninja -DCMAKE_BUILD_TYPE=Release -DPERFECTHASH_ENABLE_LLVM=ON
cmake --build build-llvm --target PerfectHashLLVM all --parallel
ctest --test-dir build-llvm --no-tests=error --output-on-failure
```

### Python bindings

Use a fresh virtual environment (venv or conda) with `PYTHONPATH` unset.
Install the CPU build into a local prefix and use an editable install so tests can
find the native library and the source checkout. Check the skip reasons
if the library is missing. On Linux and macOS, run

```sh
export PERFECTHASH_PREFIX="$PWD/build-cpu/python-prefix"
cmake --install build-cpu --prefix "$PERFECTHASH_PREFIX"
python -m pip install -e ".[dev]"
python -m pytest -q -rs python/tests
```

In Windows PowerShell, focus on the native bindings. Some CLI test
fixtures assume POSIX paths and extensionless executables, while Windows
discovery looks for `.exe` files.

```powershell
$env:PERFECTHASH_PREFIX = "$PWD/build-cpu/python-prefix"
cmake --install build-cpu --prefix "$env:PERFECTHASH_PREFIX"
python -m pip install -e ".[dev]"
python -m pytest -q -rs python/tests/test_table.py python/tests/test_online_rawdog.py
```

## Coding conventions

Follow Cutler Normal Form in C and CUDA sources, headers and generated C.

- Use `PascalCase` for functions, parameters, variables, fields and loop
  counters. Pair a struct tag like `_TABLE_INFO` with `TABLE_INFO`,
  `PTABLE_INFO` and `PCTABLE_INFO` for the value, pointer and pointer to const.
- Declare locals at the top of each block. Keep C clean under
  `-Wdeclaration-after-statement`. Use four spaces, aim for 80 columns,
  brace control flow and put each parameter on its own line with SAL
  annotations such as `_In_`, `_Out_` and `_Inout_`.
- Use `IsGoodPerfectHashHashFunctionId()` in
  [PerfectHash.h](include/PerfectHash/PerfectHash.h) for the curated set
  of six hashes. It covers `MultiplyShiftR`, `MultiplyShiftRX`,
  `Mulshrolate2RX`, `Mulshrolate4RX`, `XorShiftMultiplyRX` and
  `MultiplyXorShiftMultiplyRX`.

## Before submitting a pull request

- Explain what changed and why. Keep each commit message line at 72
  characters or fewer. Link the issue and report tests, skips and any
  untested platforms. Fetch the latest `main` from the upstream repository
  and run `git diff --check upstream/main...HEAD` (replace `upstream` with
  your remote name). Follow the Linux, macOS and Windows
  [CI runs](https://github.com/tpn/perfecthash/actions).
- For CLI changes, update the [embedded help](src/PerfectHash/PerfectHashErrors.mc)
  and the [CLI flags guide](docs/guide/api/cli-flags.qmd). Keep CMake, `.vcxproj`
  and `.vcxproj.filters` in sync when adding files. Match public
  declarations to Windows `.def` exports. For generated files, follow
  the [file work checklist](skills/add-new-file/SKILL.md).
- By submitting a contribution, you agree to the project's
  [BSD-3-Clause license](LICENSE) unless the file carries a different
  license. For those files, contribute under the license in the header.
  Preserve existing notices. For new files, credit the copyright holder
  and use BSD-3-Clause by default. Follow the Apache-2.0 SPDX convention
  for helper scripts where established, as in
  [benchmark_chm02.py](scripts/benchmark_chm02.py).
- Reserve patch releases for nonfunctional release fixes. Functional
  changes require a minor or major version bump.

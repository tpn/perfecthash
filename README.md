# Perfect Hash

[![macos](https://github.com/tpn/perfecthash/actions/workflows/macos.yml/badge.svg)](https://github.com/tpn/perfecthash/actions/workflows/macos.yml)
[![linux](https://github.com/tpn/perfecthash/actions/workflows/linux.yml/badge.svg)](https://github.com/tpn/perfecthash/actions/workflows/linux.yml)
[![windows](https://github.com/tpn/perfecthash/actions/workflows/windows.yml/badge.svg)](https://github.com/tpn/perfecthash/actions/workflows/windows.yml)
[![docs](https://github.com/tpn/perfecthash/actions/workflows/docs.yml/badge.svg)](https://perfecthash.trent.me/)

- **[User Guide & Documentation](https://perfecthash.trent.me/)** (`docs/guide/`, rendered with Quarto via `python3 scripts/build_docs.py`)
- **[Interactive Configuration Advisor](https://perfecthash.trent.me/advisor.html)** (9-step decision tree with SOTA exit-ramps, 12 workload presets, memory/cache estimator, and CLI/agent JSON API via `ph advise`)
- **[Helper Utility for Generating Command Line Syntax](https://perfecthash.trent.me/create/)** (`ui/`, companion web UI for low-level CLI flag construction; see [ui/README.md](ui/README.md))

## Project Status (2026)

- Cross-platform CMake builds and CI are active for Linux, macOS, and Windows.
- Tag-driven release automation is available via GitHub Actions (`.github/workflows/release.yml`).
- CMake build profiles are supported:
  - `full`
  - `online-rawdog-jit`
  - `online-rawdog-and-llvm-jit`
  - `online-llvm-jit`
- CMake package export/config support is available for downstream
  `find_package(PerfectHash CONFIG REQUIRED)` consumers.


## Overview

This project is a library for creating perfect hash tables from 32-bit key sets.
It is based on the acyclic random 2-part hypergraph algorithm.  Its
primary goal is finding the fastest possible runtime solution.

It is geared toward offline table generation: a command line application is used
to generate a small C library that implements an `Index()` routine, which, given
an input key, will return the order-preserved index of that key within the
original key set, e.g.:

```c
    uint32_t ix;
    uint32_t key = 0x20190903;

    ix = Index(key);
```

This allows the efficient implementation of key-value tables, e.g.:

```c
    extern uint32_t Table[];

    uint32_t
    Lookup(uint32_t Key)
    {
        return Table[Index(Key)]
    };

    void
    Insert(uint32_t Key, uint32_t Value)
    {
        Table[Index(Key)] = Value;
    }

    void
    Delete(uint32_t Key)
    {
        Table[Index(Key)] = 0;
    }

```

The fastest `Index()` routine is the [MultiplyShiftRX](https://github.com/tpn/perfecthash/blob/main/src/CompiledPerfectHashTable/CompiledPerfectHashTableChm01IndexMultiplyShiftRXAnd.c)
routine, which clocks in at about 6 cycles in practice, and boils down to
something like this:

```c
extern uint32_t Assigned[];

uint32_t
Index(uint32_t Key)
{
    uint32_t Vertex1;
    uint32_t Vertex2;

    Vertex1 = ((Key * Seed1) >> Shift);
    Vertex2 = ((Key * Seed2) >> Shift);

    return ((Assigned[Vertex1] + Assigned[Vertex2]) & IndexMask);
}
```
N.B. `Seed1`, `Seed2`, `Shift`, and `IndexMask` will all be literal
constants in the final source code, not variables.

This compiles down to:
```assembly
lea     r8, ptr [rip+0x23fc0]
imul    edx, ecx, 0xe8d9cdf9
shr     rdx, 0x10
movzx   eax, word ptr [r8+rdx*2]
imul    edx, ecx, 0xc2e3c0b7
shr     rdx, 0x10
movzx   ecx, word ptr [r8+rdx*2]
add     eax, ecx
ret
```

The IACA profile reports 8 uops:

```
Intel(R) Architecture Code Analyzer Version -  v3.0-28-g1ba2cbb build date: 2017-10-23;17:30:24
Analyzed File -  .\x64\Release\HologramWorld_31016_Chm01_MultiplyShiftRX_And.dll
Binary Format - 64Bit
Architecture  -  SKL
Analysis Type - Throughput

Throughput Analysis Report
--------------------------
Block Throughput: 10.00 Cycles       Throughput Bottleneck: Backend
Loop Count:  26
Port Binding In Cycles Per Iteration:
----------------------------------------------------------------------------
| Port   |  0  - DV  |  1  |  2  - D   |  3  - D   |  4  |  5  |  6  |  7  |
----------------------------------------------------------------------------
| Cycles | 1.3   0.0 | 2.0 | 1.0   1.0 | 1.0   1.0 | 0.0 | 1.3 | 1.3 | 0.0 |
----------------------------------------------------------------------------

| # Of |         Ports pressure in cycles                     |
| Uops |0 - DV | 1   | 2 - D   | 3 - D    | 4 | 5   | 6   | 7 |
---------------------------------------------------------------
|  1   |       |     |         |          |   | 1.0 |     |   | lea r8, ptr [rip+0x23fc0]
|  1   |       | 1.0 |         |          |   |     |     |   | imul edx, ecx, 0xe8d9cdf9
|  1   | 0.3   |     |         |          |   |     | 0.7 |   | shr rdx, 0x10
|  1   |       |     | 1.0 1.0 |          |   |     |     |   | movzx eax, word ptr [r8+rdx*2]
|  1   |       | 1.0 |         |          |   |     |     |   | imul edx, ecx, 0xc2e3c0b7
|  1   | 0.7   |     |         |          |   |     | 0.3 |   | shr rdx, 0x10
|  1   |       |     |         | 1.0  1.0 |   |     |     |   | movzx ecx, word ptr [r8+rdx*2]
|  1   | 0.3   |     |         |          |   | 0.3 | 0.3 |   | add eax, ecx
Total Num of Uops: 8
```

The "cost" behind the perfect hash table is the `Assigned` array.  The size of
this array will be the number of keys, rounded up to a power of two, and then
doubled.  E.g. `HologramWorld-31016.keys` has 31,016 keys.  Rounded up to a
power of two is 32,768, then doubled: 65,336.

The data type used by the `Assigned` array is the smallest C data type that
can hold the number of keys rounded up to a power of two.  Thus, a 16-bit
`unsigned short int` can be used for the `HologramWorld-31016.keys` array:

```c
unsigned short int Assigned[65336] = { ... };
```
Thus, `sizeof(Assigned)` will be 131,072, or 128KB.

The `Index()` routine will perform two memory lookups into this array per call.
No pointer chasing or indirection is required.  The most frequent keys will have
both locations in L1 cache; the worst-case scenario is two memory lookups for
both locations for cold or infrequent keys.

## Quick Guide

Current development is CMake-first and cross-platform. CI continuously builds
Linux, macOS, and Windows configurations, and release automation is tag-driven.
The historical Visual Studio solution remains available for Windows workflows.

The generated compiled perfect hash tables are cross-platform, and will work on
Windows, Mac, Linux, x86, x64, and ARM64.

### Building
#### Windows

```
mkdir c:\src
cd src
git clone https://github.com/tpn/perfecthash
git clone https://github.com/tpn/perfecthash-keys

cd perfecthash/src
```
The `PerfectHash.sln` file lives in `perfecthash/src`.  You can either build
this directly via Visual Studio, use one of the `build-*.bat` files, or just
use `msbuild` from a Visual Studio 2022 command prompt:

```
msbuild /nologo /m /t:Rebuild /p:Configuration=Release;Platform=x64
```

For a native Windows ARM64 CMake build, enter an ARM64 developer PowerShell
(for example, with Visual Studio 2026 installed):

```powershell
& "${env:ProgramFiles}/Microsoft Visual Studio/18/Professional/Common7/Tools/Launch-VsDevShell.ps1" -Arch arm64 -HostArch arm64 -SkipAutomaticLocation
$env:PATH = "$env:USERPROFILE/.cargo/bin;$env:PATH"
cmake --preset ninja-multi
cmake --build --preset ninja-release --parallel
cmake --build --preset ninja-debug --parallel
$env:CMAKE_GENERATOR = 'Ninja Multi-Config'
ctest --test-dir build -C Release --output-on-failure --timeout 300
```

Adjust the Visual Studio path for your installed version/edition. Install CMake,
Ninja, Python, and native ARM64 Rust/Cargo first; the code-generation tests compile
and validate the emitted C, C++, Python, Rust, and, when available, CUDA outputs.
For both JITs on Windows ARM64, extract the **clang+llvm AArch64 Windows MSVC
development archive** from an LLVM release. The following configuration was
tested with LLVM 23.1.6. Run it in the native developer shell above and adjust
the archive location for your machine. [LLVM 23.1.6 release](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.6)

```powershell
$llvm = 'D:/src/clang+llvm-23.1.6-aarch64-pc-windows-msvc'
$env:PATH = "$llvm/bin;$env:PATH"
cmake --preset ninja-multi -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl "-DLLVM_DIR=$llvm/lib/cmake/llvm" -DPERFECTHASH_STATIC_LLVM=OFF
cmake --build --preset ninja-release --parallel
```

RawDog uses `clang` and `llvm-objcopy` at build time. The LLVM backend uses
`LLVM-C.dll` at runtime, so keep the absolute path to the archive's `bin`
directory on `PATH` when running the examples, tests or benchmarks.
Windows loads `PerfectHashLLVM.dll` from the directory containing the
PerfectHash host DLL. When linking Online or OnlineCore statically into an
executable, deploy `PerfectHashLLVM.dll` beside the executable. The plugin
needs no other PerfectHash DLL. A build without the optional tools
continues to support native lookup.

Windows ARM64 RawDog provides scalar and 4-, 8-, and 16-key batch lookup for
MultiplyShiftR, MultiplyShiftRX, Mulshrolate2RX, Mulshrolate4RX,
XorShiftMultiplyRX, and MultiplyXorShiftMultiplyRX.
On ARM64 hosts with NEON, RawDog computes the two vertices for all six
hashes in groups of four keys, then reads the assigned values for each
lane. The 4-, 8-, and 16-key batches use one, two, and four groups
respectively. Both ClassicPow2 and BipartiteFastRange support 16-bit
and 32-bit assigned tables. At compiled widths of 4, 8, and 16, non-prefetched
batch lookups select NEON automatically when the ISA cap permits it.
LLVM can generate SIMD lookup kernels for the same hashes on ClassicPow2
tables.

With `--HashAllKeysFirst` on little-endian ARM64 hosts with NEON, the solver
hashes blocks of 16 keys for MultiplyShiftR, MultiplyShiftRX, Mulshrolate2RX,
Mulshrolate4RX, XorShiftMultiplyRX, and MultiplyXorShiftMultiplyRX.  It
handles the remainder in groups of four, then hashes any final keys
individually.  Both 16-bit and 32-bit vertex pairs are supported.

A hash JIT selected with `--TryUseJitHashFunction` takes precedence at any
concurrency.  Independently, NEON can use RawDog to specialize a loop for
the current shifts, rotations and layout.  For fewer than 131,072 keys,
it waits for a repeated candidate before generating code.  Larger tables
can use a generated loop immediately.  NEON uses static code for selected
common cases and when executable memory is unavailable or RawDog is
disabled at build time (`-DPERFECTHASH_ENABLE_RAWDOG_JIT=OFF`).

To compare NEON with scalar hashing, leave `--TryUseJitHashFunction` off in
both runs and add `--DoNotTryUseNeonHashFunction` to the scalar run.  The CSV
field `UsedNeonHashFunction` covers both static and generated NEON loops.
`UsedJitHashFunction` records use of the separately selected hash JIT.
Lookups in a solved table use the backend and batch width the caller chose.
[Grace lookup and solver benchmarks](docs/benchmarks/windows-arm64-grace-jit/README.md)

You can also download the latest binaries from the [Releases](https://github.com/tpn/perfecthash/releases/)
page.  The `PGO` zip files refer to profile-guided optimization builds, and are
generally faster than the `Release` builds by up to 30-40%.

Once built or downloaded, there are two main command line executables:
`PerfectHashCreate.exe`, and `PerfectHashBulkCreate.exe`.  The former is for
creating a single table, and it takes a single input key file.  The latter
can be pointed at a directory of keys, and it will create tables for all of
them.

#### Linux

Prerequisites: C compiler (GCC 10 tested), CMake.  Optional: Ninja.

Recommended (mamba/conda) environment:

```
# x86_64 (pre-generated)
mamba env create -f conda/environments/dev-linux_os-linux_arch-x86_64_py-313_cuda-none_compiler-llvm.yaml
mamba activate dev-linux_os-linux_arch-x86_64_py-313_cuda-none_compiler-llvm

# ARM64 / aarch64 (pre-generated)
mamba env create -f conda/environments/dev-linux-arm64_os-linux_arch-aarch64_py-313_cuda-none_compiler-llvm.yaml
mamba activate dev-linux-arm64_os-linux_arch-aarch64_py-313_cuda-none_compiler-llvm
```

Generated environment files live under `conda/environments/` and are produced
from `dependencies.yaml` using `rapids-dependency-file-generator`.
Python package metadata is maintained separately in the repo-root
`pyproject.toml`; `dependencies.yaml` is no longer used to generate the legacy
`python/` package metadata.

If you need a different Python version, pick the matching `py-314` environment
file from `conda/environments/`.  You can also create a minimal dev/test
environment manually:

```
mamba create -y -n perfecthash-dev -c conda-forge \
  python=3.12 rust cmake ninja make pkg-config clang clangxx lld llvmdev pytest
mamba activate perfecthash-dev
```

```
mkdir -p ~/src && cd ~/src
git clone https://github.com/tpn/perfecthash
git clone https://github.com/tpn/perfecthash-keys

cd perfecthash
cmake -S . -B build -G"Ninja Multi-Config"
cmake --build build --config Release
cmake --build build --config Debug
```

By default, PerfectHash adds `-march=native` on supported compilers. An
explicit `-mcpu=` or `-march=` in the C or C++ flags suppresses that default
for both languages in the affected configuration. This includes flags
that CMake picks up from `CFLAGS` and `CXXFLAGS` on the first configure.
An explicit flag applies only to the language you set it for. For example,
`CFLAGS=-march=native` alone leaves C++ at its compiler default.

PerfectHash checks inherited `add_compile_options()` and direct compile
options from targets named in `link_libraries()`. It resolves simple
configuration and language guards, including imported configuration
mappings. If a target property, an unresolved expression or an escaped
list separator could hide a CPU flag, PerfectHash conservatively disables
the native default. This can also happen for inactive `debug` or
`optimized` link entries.

To disable the default without specifying a CPU, set
`-DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF`. Also use this setting for CPU
flags supplied through `add_definitions()`, transitive dependencies,
options added after target creation, or complex expressions that
construct option names or select linked targets.

When building for another CPU, set both `CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS`.
For a Jetson Orin build on another Arm host, use
`-DCMAKE_C_FLAGS=-mcpu=cortex-a78ae -DCMAKE_CXX_FLAGS=-mcpu=cortex-a78ae`.
For CUDA builds, also set `CMAKE_CUDA_ARCHITECTURES` for the target GPU.

Build profile examples:

```
cmake -S . -B build-full -G"Ninja Multi-Config" -DPERFECTHASH_BUILD_PROFILE=full
cmake -S . -B build-online-rawdog -G"Ninja Multi-Config" -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit
cmake -S . -B build-online-rawdog-llvm -G"Ninja Multi-Config" -DPERFECTHASH_BUILD_PROFILE=online-rawdog-and-llvm-jit
cmake -S . -B build-online-llvm -G"Ninja Multi-Config" -DPERFECTHASH_BUILD_PROFILE=online-llvm-jit
```

Profile-Guided Optimization (PGO) build (MSVC, GCC, and Clang / AppleClang):

```
# Automated 4-stage PGO build + ~35s training sweep across all 6 curated hashes:
python3 scripts/build-pgo.py --build-dir build-pgo -G Ninja

# Or target a specific library/profile (e.g., lean online-rawdog-jit):
python3 scripts/build-pgo.py --build-dir build-pgo-online -G Ninja \
    --cmake-arg=-DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit \
    --target PerfectHashOnlineCore
```

Direct CMake PGO cache options (`PERFECTHASH_ENABLE_PGO_GENERATE` and
`PERFECTHASH_ENABLE_PGO_USE` are mutually exclusive; `PERFECTHASH_PGO_DIR`
defaults to `<build-dir>/pgo-profiles`):

```
cmake -S . -B build-pgo -G Ninja \
    -DPERFECTHASH_ENABLE_PGO_GENERATE=ON \
    -DPERFECTHASH_PGO_DIR="$PWD/build-pgo/pgo-profiles"
cmake --build build-pgo --config Release

# Run representative training workload(s); on Clang merge raw profiles to
# <pgo-dir>/perfecthash.profdata (on MSVC merge with `pgomgr /merge`):
#   llvm-profdata merge -output=build-pgo/pgo-profiles/perfecthash.profdata \
#       build-pgo/pgo-profiles/*.profraw

cmake -S . -B build-pgo -G Ninja \
    -DPERFECTHASH_ENABLE_PGO_USE=ON \
    -DPERFECTHASH_PGO_DIR="$PWD/build-pgo/pgo-profiles"
cmake --build build-pgo --config Release
```

CUDA build (Ninja Multi-Config):

```
cmake -S . -B build-cuda -G"Ninja Multi-Config" -DPERFECTHASH_USE_CUDA=ON
cmake --build build-cuda --config Release
```
CUDA builds require CUDAToolkit on PATH. When `CMAKE_CUDA_ARCHITECTURES` (and
`CUDAARCHS`) is unset, native builds (`PERFECTHASH_ENABLE_NATIVE_ARCH=ON` and
not cross-compiling) with a visible GPU default `CMAKE_CUDA_ARCHITECTURES` to
`native`; pass `-DCMAKE_CUDA_ARCHITECTURES=<sm>` (e.g., `86`, `89`, `90`, `103`,
`120`) to target specific GPU architectures explicitly.
For normal Makefile support:

```
cd perfecthash
cmake -S . -B build -G"Unix Makefiles"
cmake --build build
```

#### Tests (Linux/macOS)

Unit tests and CLI integration tests are available via CTest.  They require a
build with tests enabled and use the `keys/HologramWorld-31016.keys` fixture.
The codegen tests require `cargo` (from the Rust toolchain) to be available.

```
cmake -S . -B build-tests -G Ninja -DPERFECTHASH_ENABLE_TESTS=ON -DBUILD_TESTING=ON
cmake --build build-tests
ctest --test-dir build-tests --output-on-failure
```

#### Mac

Prerequisites: Xcode Command Line Tools, CMake, Ninja. Optional: mamba/conda.

Recommended (mamba/conda) environment:

```
# Apple Silicon (arm64)
mamba env create -f conda/environments/dev-macos_os-macos_arch-arm64_py-313_cuda-none_compiler-llvm.yaml
mamba activate dev-macos_os-macos_arch-arm64_py-313_cuda-none_compiler-llvm

# Intel (x86_64)
mamba env create -f conda/environments/dev-macos_os-macos_arch-x86_64_py-313_cuda-none_compiler-llvm.yaml
mamba activate dev-macos_os-macos_arch-x86_64_py-313_cuda-none_compiler-llvm
```

```
mkdir -p ~/src && cd ~/src
git clone https://github.com/tpn/perfecthash
git clone https://github.com/tpn/perfecthash-keys

cd perfecthash
cmake -S . -B build-macos -G"Ninja Multi-Config"
cmake --build build-macos --config Release
cmake --build build-macos --config Debug
```

For Intel macOS CI (or cross-build on Apple Silicon), you can use the preset:

```
cmake --preset ninja-multi-macos-x86_64
cmake --build --preset ninja-macos-x86_64-release
```

Tests:

```
ctest --test-dir build-macos --output-on-failure -C Release
```

### CMake Consumer Integration

Installed-package flow:

```
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=$PWD/install
cmake --build build --config Release
cmake --install build --config Release
```

In a downstream CMake project:

```cmake
find_package(PerfectHash CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE PerfectHash::PerfectHashOnlineCore)
```

FetchContent/CPM-style consumer example:

- `examples/cmake-fetchcontent-consumer`

### Usage

The usage options are almost identical for both programs.  If you run either one
without arguments, it will print detailed usage instructions, also available
[here](https://github.com/tpn/perfecthash/blob/main/USAGE.txt).

The main usage follows:

```
PerfectHashBulkCreate.exe Usage:
    <KeysDirectory> <OutputDirectory>
    <Algorithm> <HashFunction> <MaskFunction>
    <MaximumConcurrency>
    [BulkCreateFlags] [KeysLoadFlags] [TableCreateFlags]
    [TableCompileFlags] [TableCreateParameters]

PerfectHashCreate.exe Usage:
    <KeysPath> <OutputDirectory>
    <Algorithm> <HashFunction> <MaskFunction>
    <MaximumConcurrency>
    [CreateFlags] [KeysLoadFlags] [TableCreateFlags]
    [TableCompileFlags] [TableCreateParameters]
```

Assuming you have built a `Release` version of the library, from a Visual Studio
2022 command prompt (i.e. so the compiler is available in your `PATH`):

```
mkdir c:\Temp\ph.out
cd c:\src\perfecthash\src
..\bin\timemem.exe x64\Release\PerfectHashCreate.exe c:\src\perfecthash\keys\HologramWorld-31016.keys c:\Temp\ph.out Chm01 MultiplyShiftR And 0 --Compile
```

On Linux this would look like:
```
mkdir -p ~/tmp/ph.out
cd ~/src/perfecthash/src
time ../x64/Release/PerfectHashCreateExe $HOME/src/perfecthash-keys/sys32/HologramWorld-31016.keys ~/tmp/ph.out Chm01 MultiplyShiftR And 0 --DisableCsvOutputFile
```

This should result in some output that looks like this:
```
c:\src\perfecthash\src>..\bin\timemem x64\Release\PerfectHashCreate.exe c:\src\perfecthash\keys\HologramWorld-31016.keys c:\Temp\ph.out Chm01 MultiplyShiftR And 0 --Compile

Keys File Name:                                    HologramWorld-31016.keys
Number of Keys:                                    31016
Number of Table Resize Events:                     0
Keys to Edges Ratio:                               0.946533203125
Duration:                                          0 hours, 0 mins, 0 secs
Duration Since Last Best Graph:
Attempts:                                          8633
Attempts Per Second:                               53956.250000000
Current Attempts:                                  8633
Current Attempts Per Second:                       53956.250000000
Successful Attempts:                               1
Failed Attempts:                                   8625
First Attempt Solved:                              0
Most Recent Attempt Solved:                        8562
Predicted Attempts to Solve:                       8634
Predicted Attempts Remaining until next Solve:     8563
Estimated Seconds until next Solve:                0.15870265261206998
New Best Graph Count:                              0
Equal Best Graph Count:                            0
Solutions Found Ratio:                             0.00011583458820803892
Vertex Collision Failures:                         4294
Cyclic Graph Failures:                             4331
Vertex Collision to Cyclic Graph Failure Ratio:    0.99145693835142
Highest Deleted Edges Count:                       31008
[r] Refresh [f] Finish [e] Resize [c] Toggle Callback [?] More Help
.
Exit code      : 0
Elapsed time   : 2.89
Kernel time    : 0.00 (0.0%)
User time      : 2.97 (102.7%)
page fault #   : 6504
Working set    : 24164 KB
Paged pool     : 167 KB
Non-paged pool : 52 KB
Page file size : 32280 KB
```
N.B. Console output isn't supported on Linux yet.

N.B. If you get an error like this, it means `msbuild` couldn't be found on
your path; make sure to launch a Visual Studio 2022 command prompt:

```
C:\src\perfecthash\src\PerfectHash\PerfectHashTableCompile.c: 217: CreateProcessW failed with error: 2 (0x2).  The system cannot find the file specified.
C:\src\perfecthash\src\PerfectHash\PerfectHashContextTableCreate.c: 492: PerfectHashTableCompile failed with error: 3758359076 (0xe0040224).  System call failed.
```

If you look in `C:\Temp\ph.out`, you'll see something along the following lines.
Intermediate build files have been omitted for brevity.

```
C:\Temp\ph.out>tree /f
Folder PATH listing for volume Windows
Volume serial number is 2490-4F03
C:.
│   CompiledPerfectHash.h
│   CompiledPerfectHash.props
│   CompiledPerfectHashMacroGlue.h
│   no_sal2.h
│   PerfectHashTableCreate_10A0ED40.csv
│
├───HologramWorld_31016_Chm01_MultiplyShiftR_And
│       HologramWorld_31016_Chm01_MultiplyShiftR_And.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And.def
│       HologramWorld_31016_Chm01_MultiplyShiftR_And.h
│       HologramWorld_31016_Chm01_MultiplyShiftR_And.pht1
│       HologramWorld_31016_Chm01_MultiplyShiftR_And.sln
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_BenchmarkFull.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_BenchmarkFull.mk
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_BenchmarkFullExe.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_BenchmarkFullExe.vcxproj
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_BenchmarkIndex.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_BenchmarkIndex.mk
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_BenchmarkIndexExe.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_BenchmarkIndexExe.vcxproj
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_Build.bat
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_Dll.vcxproj
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_Keys.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_Lib.mk
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_So.mk
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_StdAfx.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_StdAfx.h
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_Support.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_Support.h
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_TableData.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_TableValues.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_Test.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_Test.mk
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_TestExe.c
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_TestExe.vcxproj
│       HologramWorld_31016_Chm01_MultiplyShiftR_And_Types.h
│       main.mk
│       Makefile
│
└───x64
    └───Release
            BenchmarkFull_HologramWorld_31016_Chm01_MultiplyShiftR_And.exe
            BenchmarkFull_HologramWorld_31016_Chm01_MultiplyShiftR_And.pdb
            BenchmarkIndex_HologramWorld_31016_Chm01_MultiplyShiftR_And.exe
            BenchmarkIndex_HologramWorld_31016_Chm01_MultiplyShiftR_And.pdb
            HologramWorld_31016_Chm01_MultiplyShiftR_And.dll
            HologramWorld_31016_Chm01_MultiplyShiftR_And.lib
            HologramWorld_31016_Chm01_MultiplyShiftR_And.pdb
            Test_HologramWorld_31016_Chm01_MultiplyShiftR_And.exe
            Test_HologramWorld_31016_Chm01_MultiplyShiftR_And.pdb
```

The main library implementing the perfect hash table is the `.dll` file.  There
are three helper `.exe` utilities also compiled for benchmarking and testing.
You can assess the performance of just the `Index()` routine via:
`BenchmarkIndex_HologramWorld_31016_Chm01_MultiplyShiftR_And.exe`:

```
cd /d c:\Temp\ph.out\x64\Release
c:\src\perfecthash\bin\timemem.exe BenchmarkIndex_HologramWorld_31016_Chm01_MultiplyShiftR_And.exe
```

On Windows, the output will look like this:
```
C:\Temp\ph.out\x64\Release>c:\src\perfecthash\bin\timemem.exe BenchmarkIndex_HologramWorld_31016_Chm01_MultiplyShiftR_And.exe
Exit code      : 7106
Elapsed time   : 0.01
Kernel time    : 0.00 (0.0%)
User time      : 0.00 (0.0%)
page fault #   : 849
Working set    : 3220 KB
Paged pool     : 22 KB
Non-paged pool : 5 KB
Page file size : 520 KB
```

The exit code, 7106 in this case, is the minimum number of cycles it took, out
of 1000 attempts, to do 1000 calls to the `Index()` routine.  So, you can
divide by 1000 to get the approximate number of cycles per call, in this case,
about 7.

The `BenchmarkFull` executable returns the minimum number of cycles it took, out
of 100 attempts, to do 10 iterations of the following:

- For each key, call `Insert(Key, RotateLeft(Key, 15))`.
- For each key, call `Value = Lookup(Key)`.
- For each key, call `Previous = Delete(Key)`.

```
C:\Temp\ph.out\x64\Release>c:\src\perfecthash\bin\timemem.exe BenchmarkFull_HologramWorld_31016_Chm01_MultiplyShiftR_And.exe
Exit code      : 7321346
Elapsed time   : 0.28
Kernel time    : 0.00 (0.0%)
User time      : 0.16 (55.7%)
page fault #   : 1036
Working set    : 3832 KB
Paged pool     : 31 KB
Non-paged pool : 5 KB
Page file size : 564 KB
```

The `.dll` files are compiled with special `IACA` versions of each `Index()`
routine (i.e. `IndexIaca()`), so you can call `iaca.exe` on them to get an
analysis of the generated code, e.g.:

```
C:\Temp\ph.out\x64\Release>c:\src\perfecthash\bin\iaca.exe HologramWorld_31016_Chm01_MultiplyShiftR_And.dll
Intel(R) Architecture Code Analyzer Version -  v3.0-28-g1ba2cbb build date: 2017-10-23;17:30:24
Analyzed File -  HologramWorld_31016_Chm01_MultiplyShiftR_And.dll
Binary Format - 64Bit
Architecture  -  SKL
Analysis Type - Throughput

Throughput Analysis Report
--------------------------
Block Throughput: 8.93 Cycles       Throughput Bottleneck: Backend
Loop Count:  30
Port Binding In Cycles Per Iteration:
--------------------------------------------------------------------------------------------------
|  Port  |   0   -  DV   |   1   |   2   -  D    |   3   -  D    |   4   |   5   |   6   |   7   |
--------------------------------------------------------------------------------------------------
| Cycles |  1.0     0.0  |  1.0  |  1.0     1.0  |  1.0     1.0  |  0.0  |  1.0  |  1.0  |  0.0  |
--------------------------------------------------------------------------------------------------

DV - Divider pipe (on port 0)
D - Data fetch pipe (on ports 2 and 3)
F - Macro Fusion with the previous instruction occurred
* - instruction micro-ops not bound to a port
^ - Micro Fusion occurred
# - ESP Tracking sync uop was issued
@ - SSE instruction followed an AVX256/AVX512 instruction, dozens of cycles penalty is expected
X - instruction not supported, was not accounted in Analysis

| Num Of   |                    Ports pressure in cycles                         |      |
|  Uops    |  0  - DV    |  1   |  2  -  D    |  3  -  D    |  4   |  5   |  6   |  7   |
-----------------------------------------------------------------------------------------
|   1      |             | 1.0  |             |             |      |      |      |      | imul ecx, ecx, 0xff8d672d
|   1      | 1.0         |      |             |             |      |      |      |      | shr rax, 0x9
|   1*     |             |      |             |             |      |      |      |      | movzx edx, ax
|   1      |             |      |             |             |      |      | 1.0  |      | shr rcx, 0xd
|   1      |             |      | 1.0     1.0 |             |      |      |      |      | movzx eax, word ptr [r8+rdx*2]
|   1*     |             |      |             |             |      |      |      |      | movzx edx, cx
|   1      |             |      |             | 1.0     1.0 |      |      |      |      | movzx ecx, word ptr [r8+rdx*2]
|   1      |             |      |             |             |      | 1.0  |      |      | add eax, ecx
Total Num Of Uops: 8
Analysis Notes:
Backend allocation was stalled due to unavailable allocation resources.
```

Although note that this isn't an exact science, sometimes the compiler
reorders the `IACA_VC_START()` and `IACA_VC_END()` markers such that you end up
missing a couple of instructions in the analysis.  In the example above, the
actual assembly for the `Index()` routine is as follows:

```
C:\Temp\ph.out\x64\Release>dumpbin /disasm HologramWorld_31016_Chm01_MultiplyShiftR_And.dll
Microsoft (R) COFF/PE Dumper Version 14.34.31935.0
Copyright (C) Microsoft Corporation.  All rights reserved.


Dump of file HologramWorld_31016_Chm01_MultiplyShiftR_And.dll

File Type: DLL

CompiledPerfectHash_HologramWorld_31016_Chm01_MultiplyShiftR_And_Index:
  0000000180001000: 69 C1 DF 0E AD FF  imul        eax,ecx,0FFAD0EDFh
  0000000180001006: 4C 8D 05 F3 3F 02  lea         r8,[HologramWorld_31016_Chm01_MultiplyShiftR_And_TableData]
                    00
  000000018000100D: 69 C9 2D 67 8D FF  imul        ecx,ecx,0FF8D672Dh
  0000000180001013: 48 C1 E8 09        shr         rax,9
  0000000180001017: 0F B7 D0           movzx       edx,ax
  000000018000101A: 48 C1 E9 0D        shr         rcx,0Dh
  000000018000101E: 41 0F B7 04 50     movzx       eax,word ptr [r8+rdx*2]
  0000000180001023: 0F B7 D1           movzx       edx,cx
  0000000180001026: 41 0F B7 0C 50     movzx       ecx,word ptr [r8+rdx*2]
  000000018000102B: 03 C1              add         eax,ecx
  000000018000102D: 25 FF 7F 00 00     and         eax,7FFFh
  0000000180001032: C3                 ret
```

### Linux Compilation
To compile the hash table on Linux (using WSL1 and GCC 9 as an example):
```
% cd /mnt/c/Temp/ph.out/HologramWorld_31016_Chm01_MultiplyShiftR_And
% make
% export LD_LIBRARY_PATH=.
% ./BenchmarkIndex_HologramWorld_31016_Chm01_MultiplyShiftR_And
8094
```

With clang (version 10):
```
% make clean
% CC=clang make
% ./BenchmarkIndex_HologramWorld_31016_Chm01_MultiplyShiftR_And
7068
```

### Mac Compilation
Identical to Linux, except you don't need `export LD_LIBRARY_PATH=.`:
```
% make
% ./BenchmarkIndex_HologramWorld_31016_Chm01_MultiplyShiftR_And
```

## Citing PerfectHash

Cite the version you used. The example below cites
[v0.74.0 archived by Software Heritage](https://archive.softwareheritage.org/swh:1:rel:b8cc710fddf799459b47c6efb382c7635613b1ab/).
See [CITATION.cff](https://github.com/tpn/perfecthash/blob/main/CITATION.cff)
for the latest release metadata. The
[release checklist](https://github.com/tpn/perfecthash/blob/main/skills/perfecthash-release-engineering/SKILL.md#release-workflow)
explains how to update it and verify the archive.

We plan to issue a version-specific Zenodo DOI for each tagged release,
starting with the first GPU release that includes both CUDA lookup kernel
specialization and PTX generation.

```bibtex
@software{nelson2026perfecthash,
  author  = {Nelson, Trent},
  title   = {{PerfectHash}},
  version = {0.74.0},
  year    = {2026},
  url     = {https://github.com/tpn/perfecthash},
  swhid   = {swh:1:rel:b8cc710fddf799459b47c6efb382c7635613b1ab},
  note    = {Version 0.74.0, archived by Software Heritage as swh:1:rel:b8cc710fddf799459b47c6efb382c7635613b1ab}
}
```

If you discuss the CPU or GPU algorithms, cite the corresponding
forthcoming paper.

```bibtex
@unpublished{nelson2026perfecthash_cpu,
  author = {Nelson, Trent},
  title  = {{Building Order-Preserving Perfect Hashes for Structured Integer Keys on CPUs}},
  year   = {2026},
  note   = {Preprint forthcoming}
}

@unpublished{nelson2026perfecthash_gpu,
  author = {Nelson, Trent},
  title  = {{GPU-Native Perfect Hashing: Packed Modular-Sum Two-Graph Peeling, Transactional Pilot-Cuckoo Construction, and Device-Resident Lookup}},
  year   = {2026},
  note   = {Preprint forthcoming}
}
```

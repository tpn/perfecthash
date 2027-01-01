# Reproduce FastRange comparisons

Run from the source root on Linux with GCC, Ninja, a full SDK build,
Python 3.10+ and NumPy. Use a new output directory per build and host.
The commands set `CMAKE_INSTALL_LIBDIR=lib`. For an existing `lib64`
build, substitute `$build/lib64` for `$build/lib` in the shell commands.
The Python driver reads this setting from the CMake cache.
Record the Git revision, compiler, CPU, page size and GPU driver with
your samples. Keep the machine idle and serialize timing locally. The
sample uses the same advisory lock for all CPU timings on one machine.
Pin the process to a single suitable core, for example with `taskset`.

Run `python3 tests/test_asymmetric_benchmark.py` to exercise series
validation and the missed-write check without building the SDK.

## CPU

```sh
out=$(mktemp -d)
build="$out/build"
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_LIBDIR=lib -DPERFECTHASH_BUILD_PROFILE=full \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$build"
export LD_LIBRARY_PATH="$build/lib:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1
cpu=scripts/asymmetric/cpu.py
lock="$out/cpu.lock"
python3 "$cpu" build "$build" "$out"
for n in 31016 262144 1000000 10000000
do
    flock "$lock" python3 "$cpu" prepare "$build" "$out" --size "$n"
    for i in 0 1 2 3 4 5 6 7
    do
        flock "$lock" python3 "$cpu" run "$build" "$out" \
            --size "$n" --placement "$i" > "$out/$n.$i.jsonl" || exit 1
    done
    python3 tests/check_asymmetric_benchmark.py "$out/$n".*.jsonl \
        > "$out/$n.csv" || exit 1
done
```

- Use a shared lock path if other processes also benchmark the host.
  On macOS use Clang, `DYLD_LIBRARY_PATH` and an equivalent lock such as
  Python's `fcntl.flock`. The harness requires strict RawDog widths
  1, 4, 8 and 16. Use AVX-512-capable x86-64 or ARM64 with NEON.
- To test 2 MiB transparent huge pages, repeat the one-million-key
  `run` commands with `--huge` and separate output names. The benchmark
  checks Linux `smaps` for the full assignment mapping. It uses the same
  saved tables for both page modes, so `Auto` retains its base-page sizes.
- For the generated C++20 comparison add `--emit` to the ten-million-key
  `prepare` command, then run `python3 "$cpu" aot "$build" "$out"` and add
  `--with-aot` to each ten-million-key `run` and `--aot` to the checker.
  Plan disk space first. The CLI can preallocate over 150 GiB for one
  generated file on a non-sparse filesystem. Alternatively copy the
  two emitted `*_CppHeaderOnly.hpp` files from a matching SDK build
  into the corresponding directories beside the binary tables before
  the `aot` step. The benchmark checks the arrays against the saved
  table bytes and loads both locally scoped arrays. Compilation disables
  automatic vectorization for the scalar and batch loops.

`prepare` runs PerfectHashCreate once per table and saves the command,
digests, CLI solve time and process wall time in `solve.json`. The small
fixture uses both assignment widths, first success and two 128-attempt
searches. Each lookup process loads the saved tables and replays their
winning seeds through the SDK because RawDog requires online creation.
The adapter checks the resulting metadata and assignment bytes. It
redirects the online table to a randomized copy for placement tests.
For 16-bit assignments the JIT can use a separate padded copy. The
JSON records the active addresses and a digest of the first 4 KiB of
each batch entry. Inspect the corresponding `code/*.bin` with a native
disassembler to check the emitted loops.

Keep raw JSON private. Each row includes the host, CPU affinity where
available, and hashes of the loaded SDK, adapter, control, keys and saved
tables. AOT runs also record both compiled library hashes. The adapter
checks the loaded SDK path against the build directory.
Use the same build and core for every placement in a series. The checker
requires at least seven distinct addresses for each arm and a shared
address for all portable controls on that arm within one placement.

The query stream is a permutation of all keys. The small fixture also
uses Zipf exponent 1.2, sorted keys and a shuffled pass after touching
8 MiB outside the timed interval. Each call returns every ordinal.
The harness resets outputs to an invalid ordinal before each timed call
and checks warm-up and every timed output against the input positions.
The checker takes the median time per key for each placement
and reports the median within-pair percentage change. Negative is faster.
A and B are always equal and unequal banks respectively, including BA
runs. The mode order reverses with the arm order.

`policy` and `repeat` both call the portable SDK index batch entry, which
prefetches both banks. The `none` control recompiles the same SDK
translation unit with the prefetch intrinsic disabled. Use
`policy_vs_none` to measure prefetching on the same asymmetric table and
`policy_vs_repeat` to estimate noise. The checker also accepts historical
series where `policy` prefetched only Bank 2 and `both` was a separate
control. See [FastRange bank sizing](https://perfecthash.trent.me/developer-guide/solvers-and-locality/#sec-solvers-fastrange)
([source](../../docs/guide/developer-guide/solvers-and-locality/index.qmd))
for the distinction between portable and native batches.

## CUDA

Use a CUDA-enabled full build, choose the target architecture and expose
one idle device. Unset CUDA debugging, verification, forced launch
and loader overrides before running. The executable names any override
it detects. Also serialize GPU access with other users of that device.

```sh
python3 scripts/benchmark_chm02.py --prepare-only --sizes 1000000,10000000 \
    --hard-attempts 0 --output "$out/keys"
nvcc -O3 -std=c++17 -arch=sm_120 -Iinclude scripts/asymmetric/gpu.cu \
    -L"$build/lib" -lPerfectHash -o "$out/gpu"
flock "$lock" flock "$out/gpu.lock" "$out/gpu" "$out/keys" > "$out/gpu.csv"
```

The executable measures online Chm02 creation and warmed, device-resident
lookup separately. It exports the production table descriptor, places the
payload at a randomized offset, launches the CUDA runtime header and
checks every output ordinal. At ten million keys it also tries a persisting
cache window for the smaller bank if supported. To compare CLI solve
times separately, use the same ZeroUniform32 keys with Chm02,
`MultiplyXorShiftMultiplyRX And 1`, one CUDA solver and the matching
Philox seeds and ratios from the GPU benchmark CSV and source. Compare
`solve_microseconds` in the CLI's JSONL results within each seed pair.

For example, this reproduces the asymmetric half of the second pair.
Use a fresh directory for each command and omit both ratio options for A.
Use `--BinaryOnly` in place of `--NoFileIo` to retain the first pair.

```sh
mkdir "$out/solve"
flock "$lock" flock "$out/gpu.lock" "$build/bin/PerfectHashCreate" \
    "$out/keys/ZeroUniform32-1000000.keys" "$out/solve" \
    Chm02 MultiplyXorShiftMultiplyRX And 1 --CuConcurrency=1 --CuDevices=0 \
    --NoFileIo --SkipTestAfterCreate --UseFastRange \
    --JsonOutput="$out/solve/results.jsonl" \
    --MaxSolveAttempts=128 --Rng=Philox43210 \
    --RngSeed=2315137215790911526 --CuRngSeed=2315137215790911526 \
    --SkipMemoryCoverageInFirstGraphWinsMode \
    --FastRangeBank1Ratio=0.20 --FastRangeBank2Ratio=5.50
```

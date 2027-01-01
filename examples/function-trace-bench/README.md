# Function entry lookup benchmark

Given a return address in a known image, which lookup should a profiler
use to increment a 32-bit counter? Compare seven conventional lookups
and several PerfectHash configurations on the same events. Check every
counter against an independent histogram.

## Build and test

Use CMake 3.20+, C++17, Python 3.9+ and a native PerfectHash SDK with
RawDog enabled. These commands start at the PerfectHash repository root.
They include the optional SQLite 3.51.2 workload and offline solver tests.
Omit `TRACE_SQLITE` for the standalone 4,096-function bank. An
OnlineCore-only SDK works without `TRACE_CREATOR`.

```sh
cmake -S . -B sdk-build -DCMAKE_BUILD_TYPE=Release \
  -DPERFECTHASH_ENABLE_TESTS=OFF -DPERFECTHASH_ENABLE_LLVM=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/sdk"
cmake --build sdk-build --target install -j 8
src=examples/function-trace-bench
cmake -S "$src" -B bench -DCMAKE_BUILD_TYPE=Release \
  -DPERFECTHASH_ROOT="$PWD/sdk" -DTRACE_CREATOR="$PWD/sdk/bin/PerfectHashCreate" \
  -DTRACE_SQLITE="$PWD/examples/sqlite-online-jit/sqlite/sqlite3.c"
cmake --build bench -j 8
ctest --test-dir bench --output-on-failure
```

For Windows, use an x64 Native Tools PowerShell prompt and an installed
SDK. Build the SDK with the same settings as above using
`cmake --build sdk-build --config Release --target INSTALL`.

```powershell
$src = "examples/function-trace-bench"
cmake -S $src -B bench -A x64 "-DPERFECTHASH_ROOT=$PWD/sdk" `
  "-DTRACE_CREATOR=$PWD/sdk/bin/PerfectHashCreate.exe" `
  "-DTRACE_SQLITE=$PWD/examples/sqlite-online-jit/sqlite/sqlite3.c"
cmake --build bench --config Release --parallel 8
ctest --test-dir bench -C Release --output-on-failure
bench/Release/trace-bench.exe --live --keys=bench/Release/image.keys --workload=mixed
```

## Capture, train, replay

Building `trace-bench` or `extract-rvas` writes `image.keys` and
`symbols.json` to the build directory (the configuration subdirectory
for multi-config builds). Building only `hooked_workload` skips extraction.
Keep the exact binary, keys, stream and trained graphs together. Rebuilds
can change RVAs. Use a separate directory per capture. `--capture` requires
both the event file and its sibling `windows.csv` to be new.

```sh
mkdir run
cp bench/image.keys bench/symbols.json run/
bench/trace-bench --live --keys=run/image.keys --workload=mixed \
  --capture=run/trace.bin --method=ph-first
python3 "$src/python/summarize.py" run
python3 "$src/solve.py" --create "$PWD/sdk/bin/PerfectHashCreate" \
  --keys run/image.keys --trace run/trace.bin --percent 1 --out run
bench/trace-bench --keys=run/image.keys --trace=run/trace.bin --solves=run
bench/trace-bench --keys=run/image.keys --live --workload=mixed --solves=run
bench/trace-bench --keys=run/image.keys --trace=run/trace.bin --solves=run \
  --counters=atomic --threads=2 --repeat=5
bench/trace-bench --keys=run/image.keys --interactive
bench/trace-bench --keys=keys/HologramWorld-31016.keys --zipf=65536
```

* `--workload=bank` (default) visits each function once, then samples
  with approximately equal mass per octave within each phase. Every fifth
  nonzero node also calls a hotter parent. Phases change the hot set.
  `--workload=sqlite` runs in-memory DDL and inserts, prepares a self-join,
  runs point lookups and transactional updates, then drops the table and
  closes the database. The driver warms SQLite once before capturing.
  `mixed` interleaves the two workloads by phase.
* Live mode captures a training pass, then reruns the workload under each
  hook. Replay trains the hot order and subset on the same stream it times.
  It preserves event order and excludes application execution.
  `--zipf=N` generates N synthetic events per phase over supplied keys.
  [Capture real CPython 3.12 workloads](python/README.md) for either OS.
* Files use little-endian sorted unique uint32 RVAs and packed six-byte
  `<IH` events (RVA, zero-based window ID). `windows.csv` records phase
  and relative start time in ns. `summary.json` includes each RVA count
  and top 1%, 5% and 10% sets. `symbols.json` maps decimal RVAs to names.
* Interactive mode polls the terminal between live batches. Press 0 to
  pause, 1–7 for the first seven rows below, 8 for RawDog First or q to
  quit. The lookup pointer changes atomically. `--method=NAME` selects
  one row for a noninteractive run. Override SIMD with `--simd=avx2`,
  `avx512` or `neon`. An unavailable ISA never silently runs scalar code.
* Each replay worker processes the full stream. Compare `--counters=tls`
  (default, private banks reduced after timing) with `--counters=atomic`
  (one shared bank). Times include dispatch and increment, and exclude
  capture, training, verification and worker creation. Threaded rates are
  aggregate and include worker wake-up and join. Increase `--repeat` for
  short streams. Use one thread for live hooks.

## How the comparison works

All input keys must be members of the static set. The harness checks this
before timing, verifies every ordinal including cold keys, then compares
the complete counter vector in symbol order. Perfect hashes alone cannot
test membership. The linear and tree layouts remap their results to sorted
ordinals. The open-addressed table uses Fibonacci multiplication, linear
probing and twice the next power of two in slots.

The four scalar RawDog JIT cases use XorShiftMultiplyRX and FastRange.
`ph-first` uses the first successful graph. With `--solves`, the helper
searches 256 attempts with one solver, trains a global graph with
`HighestHardwareLocalityScore` and `--TuneBestGraph`, then minimizes
`LowestNumberOfEndpointUsedCacheLines` on the selected hot subset with
asymmetric L1 banks and cache skew. Use `--percent 1`, `5` or `10`.
Long lists require a CLI supporting `--KeysSubset=@file`. The harness
pins the seeds with `PhOnlineJitSetCreateSeeds` and checks the resulting
graph and training order.

`ph-subset-preserve-order` reuses that subset graph with
`PH_ONLINE_JIT_CREATE_FLAGS.PreserveKeyOrder` set. Descending frequency
(ties by ascending RVA) puts the first 16 counters on one aligned 64-byte
line and the first 256 in 1 KiB. Without solves, the L1 order-preserving
case is a fresh `ph-first-preserve-order` graph. The Assigned line counts
model offsets from the start of the array. Actual heap alignment can differ.
The +33-line skew policy only takes effect above the SDK's first-bank
size threshold. The smaller L1 banks here stayed below it.

`ph-aot` is the ahead-of-time C++ scalar implementation using the First
graph's runtime data. To compile the seeds and Assigned array into the
executable too, generate a fresh header and request `ph-aot-fixed`.
The fixed method checks all ordinals against the supplied keys.

```sh
bench/trace-bench --keys=run/image.keys --trace=run/trace.bin \
  --method=ph-aot --emit-aot=run/table.hpp
cmake -S "$src" -B fixed -DPERFECTHASH_ROOT="$PWD/sdk" \
  -DCMAKE_BUILD_TYPE=Release -DTRACE_AOT_HEADER="$PWD/run/table.hpp"
cmake --build fixed -j 8
fixed/trace-bench --keys=run/image.keys --trace=run/trace.bin --method=ph-aot-fixed
```

## Entry ABI and extraction

Linux x86-64 checks `-pg -mfentry`. MSVC x64 uses `/Gh` with MASM unwind
metadata. Both compute `return IP - 5 - image base`, including for six-byte
GCC calls. Only the workload objects are instrumented. The trampolines save
GPRs and align the outgoing stack. They rely on the integer-only bank ABI.
SQLite uses a separate argument-saving bridge for baseline floating-point
calls. Do not attach an arbitrary vector-using callback to code with live
wide vector arguments. The CPython recorder uses a GPR-only callback.

`-DTRACE_PORTABLE=ON` selects `-finstrument-functions` on Unix. This is
also the ARM64 and macOS path. It records the function address passed by
the compiler. Windows ARM64 and clang-cl use replay and `--self-test`.
Use unstripped native images and their matching toolchain.

```sh
python3 "$src/extract_rvas.py" bench/libhooked_workload.so --mode fentry \
  --keys image.keys --symbols symbols.json
```

Use `--mode functions` for ELF function symbols or thin Mach-O text
symbols, `--mode penter --map image.map` for PE calls, or `--mode cfg`
for a Guard CF table. Supply `--hook-rva 0x...` for a hidden target.
Use `--objdump` to select GNU objdump, llvm-objdump or dumpbin. Disassembly
and unwind boundaries depend on the input toolchain. A static function or
CFG table can include entries that never receive a hook.

## Sample measurements

AMD Ryzen Threadripper PRO 7975WX, x64 Windows, MSVC Release, one pinned
thread, TLS counters, AVX-512 scan. Values are ns per replayed entry from
one pass per method. The first three columns are CPython 3.12.15
(8,063 keys). SQLite and Mixed use the same 6,673-key DLL. World uses
31,016 keys and 262,144 synthetic events. Training used the top 1%.

| Method | Imports | AST | ETL | SQLite | Mixed | World |
|---|---:|---:|---:|---:|---:|---:|
| `linear-scalar` | 1066.74 | 1046.93 | 1086.85 | 1082.41 | 748.75 | 2677.16 |
| `linear-simd` | 142.81 | 143.65 | 144.10 | 147.30 | 103.27 | 362.59 |
| `linear-hot-front` | 18.40 | 20.33 | 22.50 | 18.58 | 102.75 | 877.65 |
| `bsearch-branchy` | 27.77 | 30.08 | 28.97 | 27.09 | 32.37 | 44.67 |
| `bsearch-branchless` | 11.74 | 12.45 | 12.37 | 11.71 | 12.32 | 15.74 |
| `bsearch-eytzinger` | 15.90 | 16.64 | 16.60 | 17.04 | 20.01 | 29.11 |
| `hash-open-addr` | 4.01 | 4.11 | 4.10 | 3.83 | 4.64 | 4.56 |
| `ph-first` | 6.29 | 6.51 | 6.65 | 6.19 | 6.47 | 6.13 |
| `ph-best-global` | 6.39 | 6.44 | 6.88 | 6.55 | 6.36 | 6.33 |
| `ph-subset-l1` | 6.45 | 6.43 | 6.71 | 6.51 | 6.15 | 6.33 |
| `ph-subset-preserve-order` | 6.35 | 6.44 | 6.66 | 6.62 | 6.62 | 6.34 |
| `ph-aot` | 3.99 | 4.14 | 4.15 | 4.04 | 4.07 | 4.13 |

Live Mixed included application work. Over three passes RawDog First took
15.51 ns per entry and open addressing took 12.93 ns. Locality training
didn't consistently improve elapsed time. The JIT rows include the
`PhOnlineJitIndex32` API call. Small differences need repeated trials.

Linux GCC Release on the same CPU model, 6,715 static keys, 160,727
Mixed events per pass. Here are scaled `perf stat` misses per **1,000**
replayed entries, TLS, pinned thread, 32 passes per row. Events were
multiplexed and other builds were active. Treat these as an example
of the counters to examine on a particular system.

| Method | Branch misses | L1 data load misses |
|---|---:|---:|
| Branchy | 1517.69 | 551.20 |
| Branchless | 9.37 | 519.12 |
| Eytzinger | 517.28 | 1036.21 |
| Open addressing | 198.66 | 459.75 |
| First | 6.71 | 709.93 |
| Global | 5.35 | 593.35 |
| Subset L1 | 4.51 | 665.48 |
| Subset preserve order | 3.70 | 609.01 |
| AOT | 3.20 | 535.43 |

Start perf disabled. The benchmark enables it around the timed region
and waits for acknowledgment using inherited descriptors 3 and 4.

```sh
mkfifo run/ctl run/ack
taskset -c 12 perf stat -D -1 --control=fd:3,4 \
  -e cycles,instructions,branches,branch-misses,L1-dcache-loads,L1-dcache-load-misses \
  -- bench/trace-bench --perf --method=ph-subset-l1 --repeat=32 \
  --keys=run/image.keys --trace=run/trace.bin --solves=run 3<>run/ctl 4<>run/ack
rm run/ctl run/ack
```

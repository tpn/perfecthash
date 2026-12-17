# HFT ticker routing

A standalone C++17 consumer of the online RawDog SDK. Build from the
repository root on x86-64 or ARM64 with executable memory enabled.

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release \
  -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build/sdk --config Release
cmake --install build/sdk --config Release
cmake -S examples/hft-ticker-routing -B build/hft -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/hft --config Release
ctest --test-dir build/hft -C Release --output-on-failure
```

`hft-check` parses synthetic fields and tests all members and both alias and unrelated
misses before and after scalar RawDog compilation. A hit returns the
original zero-based book ID. The two symbol namespaces are separate.

* Equities use eight right-padded bytes with the first byte least significant.
  The example accepts one to eight uppercase letters. Its fixed directory
  has 10,000 four-letter symbols.
* The OSI subset uses a six-byte field with one to four uppercase letters
  and canonical space padding, a real YYMMDD date in 2000–2099, C or P,
  and eight decimal strike digits in thousandths. Base-27 digits 1–26
  fit in 20 bits. Days since 2000-01-01 take 16 bits, the side takes one,
  and the strike takes 27. The fixture has 1,500 roots, ten weekly
  expirations, two sides and 50 strikes. This is a symbol-field exercise.
  Feed framing and corporate action identifiers are out of scope.

CompactPilot sees the complete packed key. Chm01 needs at most 32 selected
bits. Equity keys fit directly and `option_mask` selects 23 bits specific
to this grid before the 64-bit API downsizes them. A different directory
can require a new mask or a different solver. Construction must produce
a permutation, and lookup checks bounds and the **full** original tag.
A perfect index on the build set alone cannot reject unknown symbols.

## SystemVerilog snapshot

Configure the standalone project with `-DHFT_RTL=ON` for Verilator and
GNU Make. Rebuild and run CTest as above. The emitter writes
`snapshot.svh`, `left.hex`, `right.hex`, `tags.hex` and `vectors.txt` in
its working directory. CTest uses `build/hft/snapshot`. Run in an empty
directory when invoking the emitter manually. For a synthesis estimate
from the repository root with Yosys and ABC installed, run

```sh
(cd build/hft/snapshot && yosys -p '
    read_verilog -sv ../../../examples/hft-ticker-routing/router.sv
    synth_xilinx -family xc7 -top router
    stat
')
```

`router.sv` includes the generated tap wiring, masks and seeds. The emitter
reads the public descriptor and Assigned export of the **same** solved
equity table. Neither operation needs a GPU. It splits at the second
partition offset, retaining just the low index bits of each assignment.
The sum wraps at that width. The padded tag ROM covers the entire index
range. A separate bound test rejects padding even if the tag compares equal.

| Rising edge | Registered data |
| --- | --- |
| t | Extract selected bits from the packed 64-bit input |
| t+1 | Low 32 bits of each multiply |
| t+2 | Synchronous reads from two independent banks |
| t+3 | Masked candidate sum |
| t+4 | Full tag and delayed slot |
| t+5 | Valid, hit and raw index |

Assert synchronous reset at startup. It discards pending inputs and
suppresses the current input. There is no backpressure. `valid_out`
qualifies a result and `hit` qualifies a member. `index_out` is the raw
C index, including on valid misses. Use it only on a hit and arrange
downstream books in slot order. The scoreboard compares against the
uncompiled C API on every member and three negative probes per member,
then injects bubbles. A separate sparse ROM fixture routes zero to a
padded zero tag to test the bound check. This is a fixed ROM image. Changing the directory
requires regenerating the snapshot and resynthesizing. Resource estimates
depend on the ROM contents and toolchain. No frequency guarantee follows.

## CPU experiment

On Linux x86-64 or ARM64, install Abseil with CMake config files, the
ankerl unordered_dense v4.5.0 and tsl robin-map v1.2.1 headers, and
HdrHistogram_c 0.11.8 with its static library. When Python 3.7+ is available,
CTest also checks the crossover calculator. Without a configured emulator,
the Python wrapper also verifies the benchmark's CSV array sizes. With an
emulator configured, CTest launches the benchmark target directly so it
can apply the selected emulator policy. Configure with `-DHFT_BENCH=ON`.
Add dependency prefixes to `CMAKE_PREFIX_PATH` alongside
the SDK. With CPU 4 available, a sample run is

```sh
build/hft/hft-bench 4 10000000 7 10 > run.csv
python3 examples/hft-ticker-routing/reuse.py < run.csv > reuse.csv
```

Arguments are CPU number (or `auto` to pin the current CPU), query count
per case (1 to 100 million), seed and target percentage of misses (0–100).
This example uses a fixed Linux affinity mask. Choose an available CPU
with ID below `CPU_SETSIZE`, including when using `auto`. Larger CPU IDs
are rejected before timing. An optional fifth 64-bit unsigned decimal
specifies a **host-specific** raw L2 miss event. Zero or omission disables
it. Select it only after checking `perf list --details` on the target.
Generic L1D and LLC read misses and optional L2 misses cover a
separate replay of the entire independent pass, one pinned event at a
time. Unsupported, unrequested or unscheduled counters read `NA`.

* Each router sees the same prepacked trace. Ranks are shuffled, sampled
  with weights 1/rank and repeated in bursts of one to four. Misses mix
  valid absent fields. Half the option miss draws add one strike tick,
  preserving the projection. The other draws add 500 ticks, which match
  another live projection for 36 of 50 fixture strikes. Equity misses
  extend the symbol with a fifth letter and sometimes set the first
  letter to Z. Extension alone preserves the direct PEXT projection,
  whereas Chm01 retains a space bit in that byte. These are shared inputs,
  with different alias rates per method. The separate C and RTL tests
  also flip bit 63 to force a Chm01 equity alias outside the ASCII subset.
  Change the seed to rotate router order and the popularity map. Each case gets a warm pass.
* `directory_ns` covers shared fixture generation including parsing.
  `setup_ns` starts with packed keys and includes allocations, solve,
  verification array construction and `jit_ns` where applicable.
  Every route returns the original 32-bit book ID or the miss sentinel.
  `pass_ns` is an independent throughput replay over all queries.
  Pressure adds four pseudo-random counter updates in a 64 MiB array
  per probe. Updates count in pass time and precede each sampled interval.
* Latency columns use HdrHistogram with three significant digits. `p999`
  through `p999999` mean p99.9 through p99.9999. They include the timer
  bracket. `empty_p50` measures its floor. x86 uses fenced RDTSCP in
  reference ticks. ARM uses the virtual timer with its frequency in
  `timer`, often too coarse for individual hot lookups. These are not
  core cycles. A million samples leave about one observation beyond
  p99.9999. Treat extreme percentiles as diagnostics, especially on
  shared machines. No CPU jitter bound is implied.
* `index_bytes` isolates the exported PerfectHash data. `total_bytes`
  counts requested array bytes retained by each router. It includes tags,
  book IDs, the padded RawDog copy for 16-bit assignments and the unused
  SDK values array (four bytes per Chm01 table element). Untouched pages
  may have no physical backing. This metric differs from RSS. Maps use a
  counting allocator including unused capacity. Binary search uses
  sorted key/ID pairs. The x86 BMI2 direct LUT uses the low five bits
  of each of the first three letters (15 bits) or the option mask
  (23 bits). Construction checks each projected slot.
  For runtime feature detection the LUT uses a BMI2-targeted function.
  On generic x86 builds this can include a call per probe, whereas the
  compiler can inline the other baselines. Excludes code,
  object headers, allocator metadata, scratch, trace and pressure buffers.
* `reuse.py` consumes one run. It compares setup plus K times pass time,
  using exact integer ceiling division for each pair. Query counts use
  linear interpolation per query. Zero means always at least tied,
  `never` means no sustained crossover. Repeat measurements to assess
  noise before interpreting small differences.

## Paired option lookups

With the same Linux dependencies, run the following from the repository
root. Use a whole number of eight-key packets for the paired experiment.
The optional raw L2 event applies only to the original benchmark.

```sh
build/hft/hft-bench --paired 4 10000000 7 10 > paired.csv
python3 examples/hft-ticker-routing/reuse.py < paired.csv > paired-reuse.csv
```

All cases replay the same option trace and return checked book IDs. The
reference methods are the original scalar RawDog CompactPilot and Chm01
paths, Robin Hood hashing and, on BMI2-capable x86, direct PEXT. Compare
them with three variations on the same 64-bit CompactPilot calculation.

* `InlineSplit` uses the SDK's validated descriptor and the exported
  little-endian remap words and pilot bytes. It keeps the original split
  key and ID arrays. The hot path in `pilot.hpp` needs no library calls.
* `InlinePacked` uses the same index and one 16-byte aligned slot per key.
  Each entry contains an eight-byte key, a four-byte ID and four bytes of
  padding. A single candidate entry carries both values at the cost of
  six million more bytes across this directory. Both inline setups include
  solving, exporting, populating the slots and releasing the solver.
* `Prefetch8` reuses that packed router, including its setup cost. It issues
  pilot prefetches for a packet, then resolves the slots and prefetches
  the entries, then checks all eight keys. Compare against `InlinePacked`
  in the same packet mode to measure the effect of staging and prefetching.

The CSV has three modes. In `independent` each query arrives ready to use.
In `dependent` the trace stores each key XORed with the previous expected
result, starting with zero. Decoding uses the previous **actual** result,
including the miss sentinel. The timed lookup includes that XOR. The
uninterrupted pass exposes a true dependency chain. Both single-key sample
loops fence every lookup, which limits overlap even in independent mode.

In `packet8` one timing sample covers eight results in input order. Each
method receives the whole packet before the opening timestamp. No packet
assembly delay is modeled. With pressure on, all 32 book updates precede
that timestamp. Single-message samples have four updates before each.
The `p50`, `p99`, `p999` and `p9999` columns are ticks per **sample**.
Divide `pass_ns` by `queries` for nanoseconds per **key** in every mode,
including book updates. The paired run omits performance counters.
`reuse.py` only pairs rows within one mode. Its per-query thresholds are
linear projections, so round up to a whole packet for packet feeds.

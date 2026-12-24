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
| t+1 | Bank addresses from the shifted low 32-bit products |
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

## Runtime Chm01 reload

The same `-DHFT_RTL=ON` build also tests `reload_router.sv` and
`pilot_router.sv`. Use Verilator 5.020 or newer and GNU Make. To repeat
the two equity models and the option models from the repository root, run

```sh
ctest --test-dir build/hft -R 'hft-(reload|pilot)' -V
```

The equity bitstream has space for 16,384 left assignments, 32,768 right
assignments and 16,384 full tags by default. Set `CAP_BANK1`, `CAP_BANK2`
and `CAP_TAGS` at synthesis (1 to 65,536 each). Counts within these limits,
the hash and the directory can change without rebuilding the bitstream.
Bipartite And and FastRange support all six curated hashes on 32-bit inputs
or a 64-bit key projected to at most 32 bits. Use the original 64 bits
for membership. Zero-extend native 32-bit keys. Both assignment widths
use the same 32-bit physical words. Set `BANK1_RAM_STYLE="distributed"`
for a small left bank. The default is `"block"`.

Use `reload_router` directly, or compile `router.sv` with
`-DPH_RELOADABLE` and this directory on the include path to expose the
same bus interface as `router`. In the latter case compile the three
helper files separately and let the top include `reload_router.sv`.
Without the define, `router.sv` retains the five-cycle snapshot interface.

### Offline table and host image

Given a generated bipartite project with a 32-bit hash input, run these
commands in its directory. Set `HFT` to the absolute path of this example
and `TABLE` to the generated module name. Keep the four `reload_*.sv`
files together when packaging the RTL. The image exporter only needs
the generated C++ header and scoreboard.

```sh
c++ -std=c++23 -DPH_RELOAD_IMAGE "${TABLE}_SvTest.cpp" -o export-image
./export-image >reload.txt
verilator -Wall --cc --exe --build --build-jobs 4 --language 1800-2012 \
  --top-module "$TABLE" --prefix Vreload_router -DPH_RELOADABLE -I"$HFT" \
  "$TABLE.sv" "$HFT/reload_mul.sv" "$HFT/reload_lane.sv" \
  "$HFT/reload_memory.sv" "$HFT/reload_test.cpp" -CFLAGS -std=c++17
obj_dir/Vreload_router --image reload.txt
```

The first twelve hexadecimal words in an image are mode, key count, index
mask, five seeds, both bank counts, bitmap and probe count. Then come
the two assignment arrays, the original keys in slot order, and one
`key slot hit` triple per probe. Use only the metadata and arrays for
loading. The triples exercise the simulator. `hft-reload-emit` writes
multiple images in this format from online solves. The generated exporter
writes one with all member probes. Always pair arrays with their own
solve and check the physical capacities before beginning a reload.

### AXI4-Lite register map

Use one clock, synchronous active-high reset and byte addresses. Tie
the bus and stream to the lookup clock or supply a separate clock
converter. One read and one write may be outstanding. AW and W can
arrive in either order. Read and write responses persist until accepted.
Write a full little-endian word (WSTRB 15). Zero strobes do nothing on
writable registers. Partial, unaligned, unknown or disallowed accesses
return SLVERR. A command response acknowledges the write. Poll STATUS
for completion. Offsets below are hexadecimal.

| Offset | Access | Field |
|---|---|---|
| 00 | R | ID and ABI, 0x50480001 |
| 04 | W | Command, one of 1 freeze, 2 begin, 4 seal, 8 activate, 16 resume, 32 read word |
| 08 | R | State [3:0], frozen [4], drained [5], active image [6], loader busy [7], complete [8], read valid [9], any error [10] |
| 0C | W1C/R | Errors [0:8] in order of bus, state, config, depth, address, data, incomplete, conflict, epoch |
| 10, 14, 18 | R | Epoch, queries in flight, lookup latency in cycles |
| 1C | R | Hash bits [5:0], And [6], FastRange [7], Assigned16 [8], Assigned32 [9], distributed [10], maintenance writes [11] |
| 20, 24, 28, 2C | R | Bank 1, bank 2 and tag capacities in words, then next epoch |
| 30, 34, 38, 3C | RW | Image epoch, mode, number of keys, index mask |
| 40…50 | RW | Seeds 1 through 5, including unused words |
| 54 | R | Alias of seed 3. Its low three bytes provide the hash-specific shift and rotate selectors |
| 58, 5C | RW | Bank 1 and bank 2 counts |
| 60, 64 | RW | And masks (count minus one) or both zero for FastRange |
| 68, 6C | RW | Downsize bitmap low and high. Selected input bits pack in ascending order |
| 70 | RW | Loader, 0 indirect A, 1 stream A, 2 indirect B for frozen BRAM maintenance |
| 74, 78 | RW | Cursor bank (0 left, 1 right, 2 tags) and local word address |
| 7C, 80 | W | Assignment or low tag half, then high tag half for tags only |
| 84, 88, 8C | R | Completed words per bank and tags |
| 90, 94 | R | Last read word low and high |
| 98 | R | Written configuration bitmap, 0xffff when complete |

Mode bits [2:0] are the online hash ordinals 0–5 in order
`MultiplyShiftR`, `MultiplyShiftRX`, `Mulshrolate2RX`, `Mulshrolate4RX`,
`XorShiftMultiplyRX`, `MultiplyXorShiftMultiplyRX`. Bit 3 selects FastRange,
bit 4 selects Assigned16 and bit 5 selects identity on the low 32 bits
with bitmap zero. For FastRange use the actual aligned element counts,
including solver rounding, and the unsigned high half of each product
with its own count. Split the image at the first count. Each hardware
bank starts at zero. Index addition wraps at 16 or 32 bits in FastRange
and uses the supplied contiguous index mask for And.

1. Reset leaves EMPTY (0). To change a running table (RUN, 1), issue
   freeze. The last handshake on the execution edge belongs to the old
   epoch. Hold a pending key while `ready_in` is low. DRAIN (2) continues
   retiring results until busy reaches zero. Wait for QUIET (3). Resume
   can return to the old image only before begin.
2. Begin from EMPTY or QUIET. This is an in-place replacement with no
   rollback. Write all 16 configuration words in CONFIG (4), including
   the next epoch from 2C. Seal starts VALIDATE (5), which scans 64 bits
   and checks the fields. A rejected image returns to CONFIG with errors.
3. In LOAD (6) write every word of banks 0, 1 and 2 in that order with
   contiguous addresses from zero. Indirect writes advance the cursor
   after each completed word. Reset the cursor at each bank. Write low
   then high to commit a 64-bit tag atomically. In stream mode hold
   `wr_en, wr_bank_sel, wr_addr, wr_data` through `wr_ready`. Zero-extend
   assignments. A bad stream word stops loading until a new begin.
4. Wait for COMPLETE (7), check counters and errors. Set cursor and issue
   read word, poll read valid and fetch both halves to verify contents.
   Activate requires clear errors through the execution edge, including
   concurrent AXI reads. It enters ARM (8) then RUN and publishes the new
   epoch. Reset drops all pending work and requires a fresh load. The
   loader checks coverage and dimensions. The host owns image integrity.

### Query timing and reload evidence

`valid_in && ready_in` accepts the key at t. Sample every `valid_out`
without backpressure. The raw `index_out` is meaningful as a candidate
even on a miss. Route only on `hit_out`. Use `epoch_out` to select the
corresponding book mapping.

| Edge after t | Registered work |
|---|---|
| 1–3 | Three 4:1 bit-selector levels |
| 4–12 | Optional XOR/shift, operand registers, first pair of pipelined products |
| 13–21 | Split rotate or XOR/shift, second products with seed 4/5 or unity |
| 22–31 | Final shift and mask or unsigned high multiply, bank addresses |
| 32–36 | Two synchronous reads, leaf registers, three levels of bank selection |
| 37–40 | Wrapped sum, index mask, full bound check and safe tag address |
| 41–45 | Tag read, leaf register and pipelined tile selection |
| 46–47 | Four 16-bit equalities followed by hit, valid, index and epoch |

In Verilator, the first 10,000-symbol image used 6,016 + 20,000 16-bit
assignments. The next used 4,400 + 25,008 32-bit assignments and changed
all five seeds, selectors, projection and half the members. Each stream
sustained 25,000 consecutive queries, 10,000 hits and 15,000 misses.
The same running model drained, reloaded and resumed without resetting.
The scoreboard compared every raw slot with the scalar C API, including
zero, all ones, aliases and out-of-range candidates. Twelve smaller
images exercise all six hashes and both reductions for a total of 87,404
checks per memory style. Separate cases cover torn writes, strobe errors,
stalled responses, readback, bad epochs, padding and mid-flight reset.

## CompactPilot options

`pilot_router.sv` accepts the complete packed 64-bit option key. The
fixed geometry for the 1,500,000-series synthetic directory is 15 parts,
27,473 buckets and 101,440 slots per part. The image stores 412,095
one-byte pilots and 21,600 overflow remaps. Each 21-bit remap replaces
an out-of-range raw slot. An 8- or 16-bit fingerprint costs 12 or 24
million bits. Keeping all original keys on chip would take 96 million
bits before book IDs.

`hft-pilot-emit` writes `pilot.bin`. After ASCII `PHO1` come four
little-endian 32-bit words (count, parts, buckets/part, slots/part), the
64-bit seed, SDK 32-bit remaps, pilot bytes, then slot records with a
16-bit fingerprint, 64-bit original key and 32-bit book, without padding.
The remaining 64-bit query and 32-bit slot pairs are test vectors.

* Stop input and wait for `idle` before replacing an active image.
  Reset the router and verifier together. Install the external records
  for the new epoch. On `load_valid && load_ready` send one zero-extended
  word per beat, in order of seed (with `load_epoch`), pilots, remaps and
  tags. For Tag8 use the high byte of Tag16. Set `load_last` only on the
  last tag. Reset and retry on `load_error`. Wait for `active`.
* Take keys on `in_valid && in_ready`. The SplitMix64 finalizer completes
  at +26, part selection at +32, integer quadratic skew at +40 and bucket
  at +47. Read the pilot by +53, fold both halves of the 128-bit product
  at +67, project the raw slot by +75 and select direct/remapped slot by
  +83. The tag arrives at +89 and `candidate_valid` at +90. The high
  bits of `(key ^ (key >> 31)) * 0xa0761d6478bd642f` modulo 2^64 form the
  fingerprint. A positive filter result requires a full-key check.
* An ordered external adapter accepts `req_epoch, req_id, req_slot` on
  `req_valid && req_ready` and returns `rsp_epoch, rsp_id, rsp_key,
  rsp_book, rsp_error` on `rsp_valid && rsp_ready`. An AXI/HBM bridge can
  read a padded 16-byte record at `base[epoch] + 16*slot`, with full key
  in the low 64 bits and book in the next 32. Preserve request order
  and identity. Hold payloads until transfer. On a bus error the result
  reports `out_error`. An ID or epoch mismatch sets `protocol_error` and
  stops new requests. A request already offered stays valid until
  accepted or reset. Reset the router and adapter together after this
  fault. Only accept a book on a transferred hit.
* A 256-query window bounds the queues. Exact throughput depends on the
  verifier and sink. With the simulated adapter accepting a read per
  clock, requests transferred at +92 and responses eight clocks later.
  Exact hits transferred at +102 with `out_ready` held high. A full-rate
  16-byte read stream would require 5.15625 GB/s at the target clock.

Both Verilator models sustained 1,500,000 consecutive member hits at II=1,
including 21,196 remapped slots. Both rejected every absent strike after
verification. The empirical rejection rates below use one absent strike
tick per member. Directed collisions, stalls, resets, bubbles, bus faults
and mismatched response identities were tested separately. A second
image replaces one member at the same slot and checks that only the
new strike hits after reloading.

| Filter | Unknown queries | Verifier reads | Rejected on chip | False final hits |
|---|---:|---:|---:|---:|
| Tag8 | 1,500,000 | 5,823 | 99.6118% | 0 |
| Tag16 | 1,500,000 | 23 | 99.99847% | 0 |

## Synthesis and timing

Use one empty working directory per run. Set `HFT` to the absolute path
of this example. For the default reload geometry run

```sh
yosys -Q -p "read_verilog -sv $HFT/reload*.sv
    hierarchy -check -top reload_router
    synth_xilinx -family xc7 -flatten -top reload_router
    check -assert
    stat -tech xilinx
    write_json mapped.json
    ltp -noff" >synth.log 2>&1
yosys -Q -p 'read_json mapped.json
    ltp -noff w:* t:LUT* t:CARRY4 t:MUXF* t:INV t:IBUF t:OBUF t:RAM64M' >logic.log
python3 "$HFT/xc7_depth.py" mapped.json depth.csv
```

For the hybrid estimate, insert
`chparam -set BANK1_RAM_STYLE \"distributed\" -set CAP_BANK1 1024 reload_router`
before `hierarchy` inside the double quotes. This smaller left bank is
an area example. The distributed simulation keeps the full capacity.
For options change `reload*.sv` to `pilot*.sv`, both tops to
`pilot_router` and insert `chparam -set TAG_BITS 8 pilot_router` or use 16.

The following counts use Yosys 0.33 and ABC 1.01. ABC counts LUTs
before final technology mapping. FF counts exclude shift registers.
The option profiles include the verifier queues and exclude external
storage and the bus bridge.

| Profile | ABC LUT | Mapped LUT | FF | DSP48E1 | RAMB18E1 | RAMB36E1 | RAM64M |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reload | 7056 | 6964 | 9873 | 20 | 0 | 80 | 0 |
| Hybrid | 6721 | 6524 | 8847 | 20 | 0 | 64 | 176 |
| Pilot8 | 2961 | 2949 | 4996 | 58 | 1 | 492 | 0 |
| Pilot16 | 3808 | 3796 | 7949 | 58 | 1 | 860 | 0 |

| Profile | Raw ltp | Logic ltp | LUT | MUXF | CARRY4 | LUTRAM |
|---|---:|---:|---:|---:|---:|---:|
| Reload | 331 | 16 | 7 | 6 | 9 | 0 |
| Hybrid | 223 | 15 | 7 | 6 | 9 | 1 |
| Pilot8 | 522 | 11 | 6 | 5 | 9 | 0 |
| Pilot16 | 523 | 11 | 5 | 5 | 9 | 0 |

Raw `ltp -noff` traverses sequential Xilinx primitives and reports
feedback loops. The second pass selects combinational cells. The last
four columns are independent maxima over capture pins and outputs from
`depth.csv`. The audit conservatively includes all carry inputs per
CARRY4 and stops at synchronous memories, DSP registers, fixed-tap
shift registers and flip-flops. `check -assert` passed for all profiles.

All DSPs used MREG=PREG=1. The Chm01 block memories mapped to true
dual-port RAMs with both write enables wired. The RTL registers the read
data before tile selection. Yosys left those registers outside the
primitives (DOA_REG=DOB_REG=0). Inspect packing in the target tool.
The mapper also reports port resizing and conversion of small pipeline
arrays to registers. The pilot count alone understates the memory
budget substantially, especially with 16-bit tags.

### Vivado out-of-context flow

```sh
set -e
for profile in reload pilot8 pilot16; do
    mkdir -p "$profile"
    (cd "$profile" && vivado -mode batch -source "$HFT/synth_ooc_timing.tcl" \
        -tclargs "$profile")
done
```

The requested part is `xcku5p-ffvb676-2-e`. The script checks for that
part, synthesizes out of context, optimizes, places, physically optimizes
and routes. `constraints_322mhz.xdc` sets 3.103 ns for the 322.265625 MHz
target and assumes 0–0.5 ns input and output delays. Replace these
budgets for the actual system. Check `route_status.rpt`, `drc.rpt`,
`check_timing.rpt`, `timing.rpt` (including unconstrained paths),
`utilization.rpt` and `primitives.txt`. Negative setup or hold slack
fails the run. Vivado was unavailable for these measurements. Fit,
routed slack and maximum clock frequency remain unverified. A large
option image may require a larger device or a different memory tier.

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

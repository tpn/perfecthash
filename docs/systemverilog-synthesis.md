# Sizing a Chm01 SystemVerilog lookup

The two bipartite ROMs have independent address widths. FastRange maps each
32-bit hash into its own bank with the high half of a multiply by the bank
size. Bank 2 starts at `Bank1Elements` in the solved assignment array. Its
first word goes to address zero in the second ROM. No padding from the first
ROM enters that offset.

For example, 576 and 3,200 elements occupy 1,024 and 4,096 initialized ROM
words. Rounding the combined 3,776 elements to 4,096 would omit 1,024 words.
The module fills unused addresses with zeros. FastRange keeps the full
16-bit or 32-bit sum modulo the assignment width. Power-of-two indexing
can discard bits above the index mask.

## Choosing the memory style

When Bank 1 is smaller than Bank 2 and has at most `LUTRAM_MAX_ELEMENTS`
entries (default 1,024), the module requests distributed storage. Set the
parameter to zero to request block RAM for both banks. Bank 2 and the
optional original-key tag ROM always request block RAM. Classic tables
use one dual-port block ROM.

Yosys 0.33 excludes read-only memories from its XC7 distributed RAM
mappings. The generated module requests `ram_style = "logic"` under
`YOSYS` for the small ROM and `"distributed"` otherwise. Inspect the
synthesized cells to see how the tool implemented the hint. The pipeline
still accepts one key per clock. For a membership test, leave `CHECK_KEY`
enabled. Disabling it removes the tag lookup and one cycle of latency.
Every valid input then reports a hit, including nonmembers.

## Xilinx 7-series synthesis

These Yosys 0.33 (`2584903a060`) estimates use 1,280 distinct 32-bit keys,
`MultiplyShiftRX`, a single solver thread, Philox seed 12345 and the first
solution. Each pair lists **checked / unchecked** counts. LUT totals sum
`LUT1` through `LUT6`. All rows used zero `RAM32M` and `RAM64M` cells.
The counts describe mapped primitives before placement and routing. They
give no clock frequency or board throughput.

To reproduce the 0.44 / 2.50 row, run the following in an empty directory
with Python 3.12, `PerfectHashCreate` and Yosys on the search path.

```sh
python3 - <<'END'
import random, struct
from pathlib import Path
keys = sorted(random.Random(42).sample(range(2**32), 1280))
Path("Study.keys").write_bytes(struct.pack("<1280I", *keys))
END
PerfectHashCreate "$PWD/Study.keys" "$PWD" Chm01 MultiplyShiftRX And 1 \
    --Quiet --SkipTestAfterCreate --Rng=Philox43210 --RngSeed=12345 \
    --MaxNumberOfTableResizes=0 \
    --FastRangeBank1Ratio=0.44 --FastRangeBank2Ratio=2.50

top=Study_Chm01_MultiplyShiftRX_And
yosys -p "read_verilog -sv $top/$top.sv
          chparam -set CHECK_KEY 1 -set LUTRAM_MAX_ELEMENTS 1024 $top
          synth_xilinx -family xc7 -top $top
          stat
          write_json xc7.json"
```

Change `LUTRAM_MAX_ELEMENTS` to zero for the block-only comparison or
`CHECK_KEY` to zero for unchecked lookup. To compare layouts, replace
both ratio flags with `--UseBipartiteGraph`, `--UseFastRange` or
`--FastRangeAsymmetryPreset=L1`. Add `--DoNotTryUseHash16Impl` to
select 32-bit assignments. Use a fresh directory for each solve.

| Layout | Bank sizes | Assigned bits → DATA_BITS | Bank 1 | LUTs | DSP48E1 | RAMB18E1 | RAMB36E1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Bipartite And | 2048 + 2048 | 16 or 32 → 11 | block | 39 / 11 | 6 / 6 | 0 / 0 | 4 / 2 |
| FastRange | 1360 + 1360 | 16 → 16 | block | 49 / 16 | 10 / 10 | 0 / 0 | 4 / 2 |
| FastRange | 1360 + 1360 | 32 → 32 | block | 66 / 32 | 10 / 10 | 0 / 0 | 6 / 4 |
| L1 preset | 1280 + 1408 | 16 → 16 | block | 49 / 16 | 10 / 10 | 0 / 0 | 4 / 2 |
| L1 preset | 1280 + 1408 | 32 → 32 | block | 66 / 32 | 10 / 10 | 0 / 0 | 6 / 4 |
| 0.44 / 2.50 | 576 + 3200 | 16 → 16 | block | 49 / 16 | 10 / 10 | 1 / 1 | 4 / 2 |
| 0.44 / 2.50 | 576 + 3200 | 16 → 16 | LUTs | 179 / 148 | 10 / 10 | 0 / 0 | 4 / 2 |
| 0.44 / 2.50 | 576 + 3200 | 32 → 32 | block | 66 / 32 | 10 / 10 | 0 / 0 | 7 / 5 |
| 0.44 / 2.50 | 576 + 3200 | 32 → 32 | LUTs | 197 / 164 | 10 / 10 | 0 / 0 | 6 / 4 |

At 16 bits with checking enabled, moving the 576-word bank to LUTs
saved one RAMB18E1 for 130 additional LUTs. The two RAMB36E1 cells for
Bank 2 and two for tags remained. This matched the symmetric design's
BRAM count. At 32 bits, moving the small bank saved one RAMB36E1 for
131 additional LUTs. Compare styles on the same solve to isolate that
tradeoff. Changing the layout also changes address arithmetic and padding.

### Does a sparser graph save resources?

Using `--FindBestGraph --BestCoverageType=HighestNumberOfEmptyVertices`
with `--FixedAttempts=256` selected the same table as the first solution
for every bipartite layout above. The GraphImpl 3 CSV counter reported zero
empty vertices even when counting untouched endpoints independently gave
2,209 for the 576 + 3,200 table. The selection therefore gives no evidence
of an area benefit from maximizing that counter.

As a positive control, classic `--GraphImpl=1` with 32-bit assignments
increased the empty count from 2,185 to 2,246 and selected attempt 55.
Both checked designs used 39 LUTs, six DSP48E1, three RAMB18E1 and two
RAMB36E1. For a separate comparison, the first solutions for Philox seeds
12345 through 12376 produced 2,164 to 2,232 untouched vertices on the
16-bit asymmetric layout. Synthesizing the two extremes with Bank 1 in
LUTs gave 183 LUTs each with checking and 154 versus 151 without it.
Seed changes also change the hash multipliers and ROM contents.

## Comparing the HFT example

For a directory that changes after synthesis, see the
[AXI4-Lite reload interface](../examples/hft-ticker-routing/README.md#runtime-chm01-reload).
The following measurements describe the default static configuration.

The [HFT router](../examples/hft-ticker-routing/README.md#systemverilog-snapshot)
preserves one online SDK solve and a fixed five-cycle interface. Offline
generation solves the supplied key file and embeds all ROMs in one module.
Use its `rst`, `hit_out` and `LATENCY_CYCLES` contract. Compare membership
across implementations and compare each raw slot with its own software
reference. Rebuild the slot-to-book mapping if the solve or key order changes.

A replay using the example's 10,000 equity symbols, 10,000 projection
aliases and 20,000 extended-symbol misses sustained 40,000 consecutive
results in simulation. The offline bipartite And module with
`MultiplyShiftR` returned results three clocks after the input edge with
checking and two without. With the same keys and hash, the 0.44 / 2.50
FastRange module used banks of 4,416 and 25,024 elements. It sustained
one result per clock with four cycles of latency when checked and three
when unchecked. Only the checked modules can reject the misses.

## One-cycle known-member index

Use `PerfectHashLut6` when the input stream contains **only known keys**
and the application can reorder its payloads. This separate offline tool
produces a permutation of the slots `0..N-1`. It does no membership test.
**An unknown key can silently select another key's payload.** If misses
are possible, check membership separately or use the Chm01 module above
with `CHECK_KEY=1`.

Build the `PerfectHashLut6` CMake target with the full profile and
`PERFECTHASH_BUILD_EXES=ON`. The executable needs no FPGA tools at
generation time. In an empty directory with the executable on PATH,
this example creates a fixture and permutes its payloads.

```sh
python3 - <<'PY'
import random, struct, subprocess
from pathlib import Path

keys = random.Random(220).sample(range(1 << 32), 512)
Path("sample.keys").write_bytes(struct.pack("<512I", *keys))
subprocess.run(["PerfectHashLut6", "--known-members-only", "sample.keys",
                "index.sv", "slots.txt"], check=True)
slots = [int(line) for line in Path("slots.txt").read_text().splitlines()]
assert sorted(slots) == list(range(len(keys)))
payload = [f"value for {key}" for key in keys]
ordered = [None] * len(keys)
for row, slot in enumerate(slots):
    ordered[slot] = payload[row]
assert all(ordered[slot] == payload[row] for row, slot in enumerate(slots))
PY
```

The input is a headerless array of distinct little-endian unsigned
32-bit keys in any order. The count must be a power of two from 2 to
8,192 inclusive. Both output paths must be new. Each decimal line in
the slot file corresponds to one input row. Keep the two files together
and rebuild the payload layout whenever the circuit changes.

The generator first tries a balanced key bit, then bounded searches for
LUT truth tables that halve every group sharing an output prefix. Later
decisions can use earlier outputs as selectors. If the search fails,
the generator compares against each group's median using LUTs. This
guarantees progress for distinct keys but can produce much larger and
deeper circuits. The tool verifies every split and the complete member
permutation before writing the files. A generation error returns nonzero.

Insert `--seed N` before the input path to change the search seed (decimal
uint32, default 220). Results are repeatable with the same executable.
Different standard libraries may shuffle candidates differently.
`--fallback-only` skips the searches and uses balanced wires and median
comparisons. It is useful for checking the fallback on small fixtures.

### Connecting the generated module

`PerfectHashLut6Index` uses Xilinx 7-series LUT6, MUXF7 and MUXF8
primitives. Use the vendor primitive library for simulation. Assert
synchronous active-high `reset` on a rising `clk` edge before the first
request. A reset clears pending validity and discards the current input.
With reset low, present a 32-bit `key_in` with `valid_in` high at edge
*k*. Sample the 32-bit zero-extended `index_out` after edge *k+1* when
`valid_out` is high. A downstream register captures that result at
edge *k+2*. Consecutive requests are accepted every clock.
A low `valid_in` inserts a bubble. Ignore the index while output validity
is low. No tag, payload storage or backpressure interface is included.

Run this on the emitted example to inspect mapped cells with Yosys.

```sh
yosys -p 'read_verilog -sv index.sv
          synth_xilinx -family xc7 -flatten -noiopad -noclkbuf -top PerfectHashLut6Index
          check -assert
          stat'
```

Count LUT1 through LUT6 separately from dedicated muxes and registers.
The circuit trades offline construction time and combinational depth for
a single register interval without block RAM. Clock frequency and fit
depend on placement and routing. The CLI test checks input errors and
permutation order. At configure time, Verilator 5.020+ enables cycle
checks and Yosys enables mapped resource checks. Run the available
checks with `ctest -R lut6`.

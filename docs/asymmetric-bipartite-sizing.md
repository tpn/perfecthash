# Asymmetric bipartite sizing

A FastRange lookup reads one entry from each of two contiguous banks of
`Assigned`. Shrinking Bank 1 can keep more of those reads in cache. Bank 2
then needs more space for the solver to find an acyclic graph reliably.
The extra pages can make the second read more expensive. Start with
`Auto` and compare against equal banks on your own query stream.

## Create two tables

From the repository root, use a full build with `PerfectHashCreate` on
`PATH`. Run each configuration in a fresh directory.

```sh
keys="$PWD/keys/HologramWorld-31016.keys"
mkdir -p equal auto
PerfectHashCreate "$keys" "$PWD/equal" Chm01 MultiplyXorShiftMultiplyRX And 1 \
    --UseFastRange
PerfectHashCreate "$keys" "$PWD/auto" Chm01 MultiplyXorShiftMultiplyRX And 1 \
    --FastRangeAsymmetryPreset=Auto
```

Check `bank1_elements` and `bank2_elements` in the generated
`*_CppHeaderOnly.hpp` for the final dimensions. The CSV field
`UsedAssigned16` reports whether the output uses 16-bit entries.
To save only the table and its metadata, add `--BinaryOnly`. Keep the
`.pht1` file with its `:Info` stream when copying it. A loader that assumes
equal banks cannot load the unequal layout.

## Choose a split: the two-constraint asymmetry law

For $N$ keys, let $M_1$ and $M_2$ be the number of entries in each bank
and $\alpha_i = M_i / N$ the corresponding ratios ($w \in \{16, 32\}$ bits per entry). Each key connects one
vertex in each bank. Two simultaneous physical constraints govern asymmetric sizing:

1. **Subcritical 2-step graph branching ($\alpha_1 \alpha_2 > 1$)**: With independent uniform endpoints, the Galton–Watson approximation gives an expected $N / M_i = 1 / \alpha_i$ further edges at a vertex in bank $i$. After two steps (Bank 1 $\to$ Bank 2 $\to$ Bank 1) the expected branching factor is $(\alpha_1 \alpha_2)^{-1}$. Keeping $\alpha_1 \alpha_2 \ge 1.10$ places the random 2-graph in the subcritical acyclic regime (e.g., $\alpha_1 = 0.50, \alpha_2 = 2.20$ or $\alpha_1 = 0.44, \alpha_2 = 2.50$). Individual seed pairs can still cycle.
2. **Bank-2 data-TLB page reach ($M_2 \cdot w/8 \le \text{DTLB\_Reach}(\text{PageSize})$)**: Compressing Bank 1 by $5\times$ forces Bank 2 to expand by $\sim 5\times$ to preserve $\alpha_1 \alpha_2 \ge 1.10$. If Bank 2 overflows L2 DTLB translation reach on `4 KiB` base pages (`~6–12 MiB`), page-table walks on every cold Bank 2 load overwhelm the cache hits gained on Bank 1. In a controlled comparison at $N = 10^6$ keys (`0.20 / 5.50` split = `781 KiB` Bank 1 + `21.0 MiB` Bank 2 = `21.8 MiB` combined across `5,580` 4 KiB pages vs. `349` 64 KiB pages), **identical NVIDIA Grace Neoverse-V2 silicon slowed down `+11.52%` under `4 KiB` OS pages (`+55%` to `+134%` across 4 KiB x86-64 hosts) yet sped up `-13.19%` under `64 KiB` OS pages!** Once symmetric tables already overflow L2 DTLB reach ($N = 10^7$, `84 MB` / `80.1 MiB`), moderate L3-pinned asymmetry (`0.44 / 2.50`, `16.8 MiB` Bank 1 + `95.4 MiB` Bank 2) won across every evaluated x86-64 and ARM64 system (`18 / 18` hosts, `-5.10%` fleet median).

| CLI choice | Sizing before alignment and page limits |
| --- | --- |
| `--UseFastRange` | Two equal banks of about $1.05N$ entries each. |
| `--FastRangeAsymmetryPreset=L1` | Target 24 KiB for Bank 1, with a minimum of $0.18N$ and a maximum of $N$ entries. |
| `--FastRangeAsymmetryPreset=L2` | Target just under 512 KiB for Bank 1, with a minimum of $0.20N$ and a maximum of $N$ entries. |
| `--FastRangeAsymmetryPreset=L3` | Use $0.44N$ and $2.50N$ entries. |
| `--FastRangeAsymmetryPreset=Auto` | Choose L1 if $0.18N$ entries fit in 24 KiB. Otherwise choose L2 if $1.05N$ entries fit in 8 MiB, or L3 for larger tables. |

These are sizing targets. Actual cache residency depends on the hardware
and competing accesses. For the L1 and L2 targets the solver derives
$M_2 = 1.10N^2/M_1$. With 31,016 keys the 24 KiB target holds 12,288
16-bit entries or 6,144 32-bit entries. Use `--DoNotTryUseHash16Impl` for
the 32-bit comparison. A solver that uses 32-bit vertex IDs can still emit
16-bit assignments for up to 65,536 keys.

For explicit sizes, replace the preset with one of these pairs.

| Example | Effect |
| --- | --- |
| `--FastRangeBank1Ratio=0.50 --FastRangeBank2Ratio=2.20` | Start with half as many Bank 1 entries as keys. |
| `--FastRangeBank1Ratio=0.44 --FastRangeBank2Ratio=2.50` | At ten million keys, target about 16.8 MiB and 95.4 MiB with 32-bit entries. |
| `--FastRangeBank1Elements=6144 --FastRangeBank2Elements=172240` | Set counts directly for the 31,016-key, 32-bit example. |

Use a positive ratio or element count per bank. If you omit Bank 2, its
ratio is $\max(1.10/\alpha_1, 1.05)$. If you omit Bank 1, its ratio is
$\max(1.10/\alpha_2, 0.10)$. Supplying both fixes the targets even
if the product is below 1.10. The aligned total must exceed the key count.
Both banks stay fixed throughout the solve. For equal banks with an
explicit total, use `--UseFastRange --TableElements=V` without a preset,
bank options or `--UseCacheSkew`. See [the sizing rules](../USAGE.txt).
If a first-winner search exhausts `--MaxSolveAttempts`, try another hash
or a higher attempt limit at the same geometry.

## Cache lines, `+33` cache-line skew, and page translations

Active presets and explicit sizes imply FastRange and enable cache skew.
The solver rounds each custom bank up to whole 64-byte lines. Once Bank 1
exceeds 32 KiB, skew extends it until the Bank 2 offset from the start of
the array is **`2,112` bytes modulo `4,096`**. This shifts Bank 2 by **`+33` cache
lines** (`32 + 1` lines = half of a `32 KiB` 8-way L1d set ring plus 1 odd line) relative to a `4 KiB` page boundary:

- **Defeating power-of-two $K$-way L1d set cliffs**: In an 8-way `32 KiB` L1d (`64` sets × `64 B` = `4,096 B` set period), nine hot lines spaced by `4,096 B` multiples thrash a single set at `30.92` cycles/load; rotating the stride by `+1` odd cache line (`4,160 B`) spreads them across sets at `4.00` cycles/load (`7.72×` faster).
- **Defeating L1d linear-address way-predictor (`uTag`) self-eviction**: On processors using an 8-bit virtual-address micro-tag predictor (such as AMD Zen 4, where $\operatorname{uTag}(\text{VA}) = \text{VA}[19:12] \oplus (\text{VA}[24:20] \ll 3)$ permits only one L1d-resident line per `(set, uTag)` pair), two addresses separated by exact page strides (`0x108 × 4 KiB = 1,056 KiB`, `0x210 × 4 KiB = 2,112 KiB`, `0x420 × 4 KiB = 4,224 KiB`, `0x840 × 4 KiB = 8,448 KiB`) suffer **100% L1d eviction (`25.04` vs. `4.00` cycles/load) even with 6 of 8 ways empty**. Offsetting Bank 2 by `+33` cache lines breaks `4 KiB`-aligned Bank 1 / Bank 2 set and `uTag` collisions at **zero ALU instruction cost** on the lookup path (delivering up to `-31.2%` on `4 MiB + 4 MiB` `Zipf(1.2)` probes, whereas 1-cycle XOR index swizzling adds `+22%` to `+42%` ALU overhead on L1/L2-resident tables).

A `24 KiB` Bank 1 stays unchanged. Use `--DisableCacheSkew` for a control. To test
skew with equal banks, use `--UseFastRange --UseCacheSkew`, which keeps
both sizes equal.

The data translation lookaside buffer (DTLB) caches page translations.
Estimate its reach for a page size by multiplying that size by the number
of translations available for it. For example, 2,048 translations of
4 KiB pages cover 8 MiB. At one million keys, a 0.20/5.50 split with
32-bit entries gives Bank 2 **22,000,000 bytes**. Covering that bank alone
takes at least 5,372 pages of 4 KiB, 336 pages of 64 KiB or 11 pages of
2 MiB. An unaligned start can add a page.

On 4 KiB pages, if $1.05N$ entries fit in 8 MiB, all active presets cap
the Bank 2 target at 8 MiB. When this cap applies, Bank 1 grows
to maintain the product and holds at least $0.44N$ entries. Explicit
ratios and counts bypass this guard.
CUDA attempt shards use the 4 KiB rule for consistent dimensions.

On a 4 KiB Windows or Linux host, `--TryLargePagesForTableData` lets the
preset probe an explicit large-page allocation. A successful probe lifts
the cap. Verify the actual mapping used for lookup because the probe is
temporary. On Linux, check the table's mapping in `/proc/<pid>/smaps`.
A transparent huge page hint alone leaves the sizing rule unchanged.
The 4 KiB cap also does not apply to 16 KiB or 64 KiB base pages. Check
translation pressure and throughput on each target.

## Lookup paths: RawDog `Assigned2Base` and cold-leg-first ordering

RawDog JIT precomputes a dedicated Bank 2 base pointer (`Assigned2Base = Assigned + M1` in its own register) and issues the colder Bank 2 load ahead of the hotter Bank 1 load. Generated C (`BANK1_ELEMENTS + V2`), C++17 (`bank2_base + v2`), and Rust (`BANK1_ELEMENTS as usize + v2`) place the Bank 2 array read first in source order using compile-time constant bank offsets (which compilers can fold into constant base addresses, subject to compiler and out-of-order CPU scheduling), while generated SystemVerilog instantiates separate Bank 1 and Bank 2 ROMs read in parallel on the same clock edge:

- **Dedicated RawDog AGU base register**: Hoisting `Assigned2Base` into a register in RawDog JIT removes `Vertex2 += M1` from the per-lookup address-generation critical path (`mov edx, [rcx + rdx*4]; mov eax, [r10 + rax*4]; add eax, edx` on x86-64; `ldr w4, [x10, w4, uxtw #2]; ldr w3, [x9, w3, uxtw #2]; add w3, w3, w4` on ARM64).
- **Per-lane cold-leg-first MLP without register spills**: Issuing the likely-missing Bank 2 load first lets its L2/L3/DRAM line fill overlap the L1/L2-hitting Bank 1 load in the core's Miss Address Buffers. Doing so *per lane* (rather than splitting an 8-key batch into two separate loops that hold 8 live intermediate words) avoids stack spills on 16-GPR x86-64 while preserving dual-AGU overlap on both x86-64 and 31-GPR ARM64.

Batch software prefetch is a separate choice:

- For online CHM creation, call `PhOnlineJitSetFastRangeOptions` with
  ratios or a preset on the context before creating the table. Passing
  three zeros after the context resets those options.
- For supported CHM tables, `PhOnlineJitIndex32BatchPrefetch` prefetches
  both vertices 32 keys ahead. Batches shorter than 64 keys use direct
  loads. The compile flag `PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH`
  requests this portable pipeline for ordinary batch calls too. To
  measure native RawDog batches, omit the flag and use
  `PhOnlineJitIndex32Batch`.
- The separate CHM exact lookup block pipeline still prefetches only
  Bank 2 when Bank 1 is smaller and at most 32 MiB and Bank 2 is at
  least 2 MiB. Otherwise it prefetches both.
- The generated C++ `index_batch` uses a 32-key lookahead for Bank 2
  when it is larger than Bank 1 and at least 2 MiB. This path has no
  32 MiB limit on Bank 1. Compare with scalar `index` on the same keys.

For CUDA FastRange lookups, `SecondOffset` holds $M_1$ and `Info.HashMask`
holds $M_2$ in the [table descriptor](../include/PerfectHash/PerfectHashOnlineJit.h).
Pair it with the device copy of the same table's payload.
**Regenerate cached FastRange PTX and rebuild its cubins before using
unequal banks.** Older code can assume a single range even though the
descriptor size is unchanged. Use `PhOnlineJitGetCudaPtxEx` and reuse a
module only for byte-identical PTX and a compatible target. Rebuild
consumers of `PerfectHashOnlineJitCudaRuntime.cuh` with the current header.

See [Chm02 cache search](chm02-cache-search.md) and the [Cache-Locality Search guide](guide/cache-locality.qmd) to compare endpoint
locality within each layout.

## What changed in measured lookups

We compared the [production SDK paths](../scripts/asymmetric/README.md)
on shuffled hits with `MultiplyXorShiftMultiplyRX`. CPU percentages below
give the median change in **time per key** over eight paired placements
with alternating run order. Negative values are faster. Layout comparisons
include the different seed winners, bank sizes and default skew. They
cannot isolate cache residency.

At 31,016 keys on Zen 4, switching equal banks to L1 changed scalar
RawDog time by less than 0.3% for 16-bit assignments across first success
and both graph searches on shuffled hits. For 32-bit assignments it cost
1.9–2.4%. At 262,144 keys, the 0.50/2.20 split put 526,400 bytes in
Bank 1. Scalar time changed by +1.0% on Zen 4 and −2.6% on a Xeon W-2275.

### One million keys

On 4 KiB Linux systems, `Auto` produced banks of 2,099,264 and 8,388,608
bytes. On Zen 4 this took 1.9% more scalar RawDog time than equal banks.
Forcing 0.20/5.50 cost 123%. With the same tables copied to verified
2 MiB transparent huge pages, the penalties were 0.2% and 35.7%.
In a separate counter run, the extreme split went from about 474 data
page-walk requests per thousand lookups to 0.18. Removing most translation
work still left a slower lookup. On an Apple M1 with 16 KiB pages,
`Auto` selected the uncapped split and scalar time grew by 185%.

These historical measurements compare the former **Bank 2 only**
policy for portable batch indexing with other prefetch choices on the
same asymmetric table. The last column repeats that policy as a noise
check. All rows use 0.44/2.50 and native base pages.

| CPU | vs both banks | vs no prefetch | vs repeat |
| --- | ---: | ---: | ---: |
| Zen 4 | +25.9% | −5.4% | −0.1% |
| Xeon W-2275 | −8.2% | −34.9% | −0.5% |
| Apple M1 | +6.4% | −27.9% | +0.3% |
| Cortex-X925 | −5.0% | −49.2% | +0.2% |
| Cortex-A725 | +19.4% | −54.6% | +0.5% |

### Ten million keys

The 0.44/2.50 layout used 117,602,624 bytes versus 84,000,128 for equal
banks. The generated C++ batch comparison includes the header's prefetch
policy. The RawDog columns use native batches without portable prefetch.

| CPU | RawDog scalar | RawDog x8 | RawDog x16 | C++ scalar | C++ batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zen 4 | −2.7% | −9.0% | −15.4% | −3.2% | −22.7% |
| Xeon W-2275 | −6.1% | −6.6% | −4.3% | −6.2% | −20.2% |
| Apple M1 | −3.7% | −6.4% | −7.3% | −2.0% | −7.4% |
| Cortex-X925 | −6.4% | −5.9% | −5.8% | −7.3% | −20.3% |
| Cortex-A725 | −3.2% | −9.9% | −10.6% | +1.1% | +24.5% |

On the same asymmetric layout, the former Bank 2-only policy for
portable batch indexing took 2.6–49.0% more time than prefetching both
across these CPUs. Test the lookup route you plan to ship, even when
native batches benefit.

### CUDA solve and lookup

A GeForce RTX 5080 reported 64 MiB of L2. At ten million keys, neither
full layout fit, but the asymmetric first bank took only 16.8 MiB.
Resident CUDA lookup **throughput** rose from 7.79 to 8.96 billion keys/s
(+15.3% paired). A persisting access policy window over Bank 1 raised
it to 10.36 billion keys/s (+15.6% paired over default asymmetric).
This hint does not guarantee residency. At one million keys both tables
fit and throughput changed by −0.1% with 0.20/5.50.

Across eight matched starting seeds, CLI Chm02 `SolveMicroseconds`
fell 3.3% at one million and 12.5% at ten million. Online creation wall
time including setup rose 75.7% and 46.6% respectively. These are times
to first success with variable attempt counts. The resident lookup
measurements exclude creation, transfers and warm-up.

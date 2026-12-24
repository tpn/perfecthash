# Reproduce a cache placement win on attempt 12

This example reproduces a CUDA search for clustered assignments.
A first-solution search would stop on attempt 1. The eighth solution,
found on attempt 12, has the best score through attempt 256 under two
different objectives.

From the repository root with the README's Ninja Multi-Config CUDA build, run

```sh
python3 tests/check_cuda_chm02_best_graph.py \
    --exe build-cuda/bin/Release/PerfectHashCreate --output /tmp/ph-coverage
```

Adjust the executable path for other builds and use a fresh output
directory. On Linux, if another build is on `LD_LIBRARY_PATH`, add
`--library-dir build-cuda/lib/Release` to put the matching library first.
CTest passes the configured library directory automatically.

The script generates keys 1 through 31,016
as little-endian 32-bit integers. It runs Chm02 with one GPU worker,
MultiplyShiftR, Philox43210 seed **11**, FastRange (bipartite), 65,152
vertices and 32-bit assignments. Both the initial and maximum resize counts
are zero. Seed 11 was selected by screening seeds from zero for a clear
early improvement. This is a deterministic demonstration, not an estimate of
the usual time to a good graph.

For each objective the script runs `--FindBestGraph` with three independent
`--FixedAttempts` budgets. At 11 attempts there are seven solutions. At
12 there are eight, with winning seeds **37031609, 1296881941, 1310**.
At 256 there are 122. The last run checks that searching further keeps
the same winner. The CSV reports each new record in the `BestGraphN_*`
fields. N counts improvements starting at one. Use `AttemptThatFoundBestGraph`
for the winning attempt.

| Attempt | HighestScore, 64 B | HighestGpuSectorScore, 32 B | Used 64 B lines |
| ---: | ---: | ---: | ---: |
| 1 | 247,061 | 131,759 | 4,072 |
| 2 | 324,488 | 166,716 | 4,061 |
| 3 | 404,303 | 203,619 | 3,555 |
| 10 | 409,785 | 207,599 | 3,568 |
| 12 | 461,728 | 232,004 | 2,343 |

Each score sums the squares of nonzero assignment counts per line or
sector. Concentrating assignments raises the score. It can also increase
the number of used lines, as on attempt 10. The test reconstructs each
line score from its histogram. Both objectives happen to agree on the
winning seeds here. The layout leaves 1,729 of 4,072 lines empty, but
lookups can still read zero entries. Measure cache misses and query
throughput separately on the intended workload.

Read `BestGraph5_ElapsedMilliseconds` for the time to the winning record
in the 12- and 256-attempt runs. Compare with `BestGraph1_ElapsedMilliseconds`
for the first solution. These record times mark host registration, which
can include screening other candidates. Multiple records can share a
timestamp. `SolveMicroseconds` covers the entire search budget, including
attempts after the winner. Process time also includes verification, CLI
overhead and CUDA startup, which can dominate this small example. Use this
fixture to compare placement and search order. A longer search is better
suited to comparing throughput.

The [original cache occupancy experiment](https://github.com/tpn/perfecthash-notebooks/tree/261b832eebf2d0028f52c0db1bac3391242c09d0/Experiment%204%20-%20Cache%20Occupancy%20-%20Ridgelines%20and%20Heatmaps)
used HologramWorld and a larger Chm01 graph. Record index 12 in that
experiment was the thirteenth improvement, at attempt 1,648,720. This
fixture keeps the key count and line width while changing the keys,
graph size and search stream. Compare scores within each experiment.

## Scoring lookup addresses on Chm01 and Chm02

Every lookup reads two endpoints, even when a tree root stores zero.
Changing the root can change an assignment score while the lookup addresses
stay fixed. Both algorithms can rank graphs by these addresses with
`--FindBestGraph`. Use the emitted table width when interpreting the
metrics. A solver with 32-bit vertex pairs can emit a 16-bit table.
The model assumes a cache-line-aligned table and 64-byte lines.

Run this command from the directory containing the generated keys and an
existing `output` directory. Pass absolute paths to the CLI.

```sh
PerfectHashCreate "$PWD/Sequential31016.keys" "$PWD/output" \
    Chm02 MultiplyShiftR And 1 \
    --CuConcurrency=1 --UseFastRange --NoFileIo --FindBestGraph \
    --BestCoverageType=LowestWindowedEndpointCacheLines \
    --Rng=Philox43210 --RngSeed=11 --CuRngSeed=11 --FixedAttempts=4096
```

Supply `--KeysSubset` to score a probe stream while still solving and
verifying the full table. Chm02 maps probes to device edges once per graph
load and keeps their order and multiplicity. If any probe is absent, the
host hashes the probe stream with each candidate's seeds and uploads the
pairs. Chm01 graph implementations 1 and 2 require `--HashAllKeysFirst`.

- `LowestGpuSectorsThenCacheLines` requires `--KeysSubset`. It minimizes
  distinct 32-byte sectors, then distinct 64-byte lines. See the
  [fixed-budget subset search](guide/cache-locality.qmd#breaking-sector-ties-with-64-byte-lines)
  for the accelerated case and its solution counters.
- `LowestNumberOfEndpointUsedCacheLines` / `HighestNumberOfEndpointEmptyCacheLines`:
  minimizes distinct 64-byte cache lines touched across all `{v1(x), v2(x)}`
  endpoints (counting zero-valued root reads).
- `HighestNumberOfKeysWithVerticesMappingToSameCacheLine`: maximizes keys
  whose two endpoints land in the same 64-byte cache line. On `Bipartite` and
  `FastRange` tables whose Bank 2 byte offset is 64-byte-aligned, Bank 1 and
  Bank 2 occupy disjoint cache lines, so this count is provably zero and the
  search stops immediately after the first solved graph (unless
  `--FixedAttempts` is active).
- `LowestWindowedEndpointCacheLines`: minimizes mean distinct cache lines
  touched per sliding window of up to 256 consecutive keys (sampled at stride
  128 with an anchored final window covering trailing keys) for sequential or
  locality-clustered probe streams. When a graph reaches the theoretical
  per-window floor or ceiling, solving stops early unless `--FixedAttempts` is
  active.
- `HighestHardwareLocalityScore`: combines same-line coalescing, 256-key
  sliding-window line reuse, and endpoint empty lines with an L2 set-access
  $\chi^2$ imbalance penalty to avoid half-cache set pile-ups on skewed
  workloads.
- `LowestWindowedEndpointPages` counts distinct pages over the same
  windows using the requested output page size.
- `HighestEndpointReadConcentration` maximizes the sum of squared read
  counts per cache line. A pair on one line contributes two reads.
- `LowestSimulatedDtlbMisses` minimizes misses during the second traversal
  of the probe stream through a fully associative LRU cache. Set
  `--BestCoverageDtlbEntries` to a capacity from 16 to 256 (default 64).

See the [locality guide](guide/cache-locality.qmd) for the opposite
comparisons, line-window tie breaks and the limits of these models.

## Comparing FastRange layouts

The attempt-12 fixture depends on its equal bank sizes. For a separate
experiment, run the endpoint search above in fresh output directories,
first with `--UseFastRange` and then with
`--FastRangeAsymmetryPreset=L1` in its place. Try
`--BestCoverageType=HighestHardwareLocalityScore` and
`--BestCoverageType=LowestNumberOfEndpointUsedCacheLines` with the same
attempt budget for each layout. Add `--DoNotTryUseHash16Impl` to both
commands for a 32-bit assignment comparison.

[Bank sizing](asymmetric-bipartite-sizing.md) changes the addresses a
seed pair produces. Rank candidates within each layout and compare
the winners with identical lookup streams. Keep `SolveMicroseconds`
separate from lookup throughput. Omit `--NoFileIo` and use
`--BinaryOnly` to save the table and its metadata for replay.

## What runs on the GPU

After peeling, Chm02 scores the selected predicate from device vertex
pairs. One block sorts up to 512 line indices per window. The same sort
gives distinct line and page counts. A single warp maintains the ordered
DTLB model when the table exceeds its capacity. A DTLB search runs that
replay during ranking. Other endpoint searches defer it to the selected
winner unless tracing needs all metrics. For the hardware score,
the host evaluates the floating-point penalty in set order from at most
2,048 counters. The solver transfers summaries during ranking and runs
assignment and full coverage on promotions. Tracing can also require
assignment for events.

After 1,024 attempts at the same size, eligible FastRange searches with
at most 32,768 vertices can screen up to 128 candidates per GPU per wave.
The ordered solver can issue a full packet to each of up to eight GPUs.
A smaller remaining budget shortens the wave. Screening keeps the paired
Philox subsequences and the host consumes candidates in attempt order.
A screened row counts as an attempt only when admitted by the solver.

To bound a ranked search by attempts and solutions, replace
`--FixedAttempts=4096` in the example with `--MaxAttempts=4096`
`--TargetNumberOfSolutions=128` and `--BestCoverageAttempts=4096`.
Without `--FixedAttempts`, provide either `--BestCoverageAttempts` or
`--BestCoverageTargetValue`. A fixed budget takes precedence over the
solution count. An explicit `--BestCoverageTargetValue` can still stop
that search early.

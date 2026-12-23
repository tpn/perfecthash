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

## Endpoint-true CPU cache-locality objectives

Because nonzero-assignment objectives (`HighestScore`, `HighestRank`,
`HighestNumberOfEmptyCacheLines`) ignore zero-valued tree roots that
`Assigned[v1] + Assigned[v2]` still reads at lookup time—and vary under
BFS root selection or bipartite $+t/-t$ assignment shifts that leave every
memory address unchanged—`Chm01` also provides endpoint-true
`--BestCoverageType` predicates evaluated directly over host `VertexPairs`
(modeling 64-byte cache lines at the runtime `Assigned` element width [16-bit
or 32-bit] relative to a 64-byte-aligned table base—generated C and C++ source
emissions may use narrower downsized integer types). Supply `--KeysSubset`
to restrict scoring to the selected probes. Graph implementations 1 and 2
require `--HashAllKeysFirst`. These objectives remain unavailable on `Chm02`.
The [CPU locality guide](guide/cache-locality.qmd) covers page windows,
simulated DTLB misses and endpoint read concentration.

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

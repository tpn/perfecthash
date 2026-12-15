# Reproduce a cache placement win on attempt 12

This example measures how long a CUDA search takes to reach a known level
of assignment clustering. A first-solution benchmark would stop on attempt
1. Here the eighth solution, on attempt 12, has the best score through
attempt 256 under two different objectives.

From the repository root with a CUDA Release build, run

```sh
python3 tests/check_cuda_chm02_best_graph.py \
    --exe build/bin/PerfectHashCreate --output /tmp/ph-coverage
```

Use a fresh output directory. The script generates keys 1 through 31,016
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

Use the process time of the 12-attempt run for end-to-end latency at the
known budget. It includes CUDA startup, verification and CLI overhead. The
256-attempt run continues after the winner. Its full runtime cannot measure
time to attempt 12.

The [original cache occupancy experiment](https://github.com/tpn/perfecthash-notebooks/tree/261b832eebf2d0028f52c0db1bac3391242c09d0/Experiment%204%20-%20Cache%20Occupancy%20-%20Ridgelines%20and%20Heatmaps)
used HologramWorld and a larger Chm01 graph. Record index 12 in that
experiment was the thirteenth improvement, at attempt 1,648,720. This
fixture keeps the key count and line width while changing the keys,
graph size and search stream. Compare scores within each experiment.

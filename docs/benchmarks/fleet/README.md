# Public benchmark inputs

Run `uv run ph docs sync-benchmarks` from the repository root to rebuild
both JSON files and both JavaScript bundles. The command and
`uv run ph docs build` use these snapshots and the research catalog
sources. Neither needs another checkout or a live GPU.

* `companion.json` holds the CPU leaderboard, measured cache and clock
  counters, scalar and SIMD results, and earlier solver and GPU figures.
  To refresh it from the same [benchmark repository](https://github.com/tpn/perfecthash-benchmarks),
  use the command below with the path to that checkout.
* `gpu/` holds 15 GPU models measured in 16 environments. The two GB300
  records share a hardware profile. Both workstation samples used WSL2
  with a CUDA 13.5 driver interface and the 13.4.92 compiler. The paired
  Link64 timings and Rot31 policy results include the matching controls
  from the same verified runs.
* `sota/` holds twelve CPU snapshots and the historical GPU comparison
  data. The three original CPU datasets remain in the research catalog
  builder. Some measurements apply to several output contracts, so a
  count of category rows differs from a count of independent experiments.

```sh
uv run ph docs sync-benchmarks --benchmarks-repo ../perfecthash-benchmarks \
    --git-ref 0749ebba104f2922a55e58bb4c2343fd4377004b
```

## Reading the measurements

The December 2026 sweep used PerfectHash
`40c8298942415f0a7e9971965709f95ea8eec203`. The field
`runtime_lookups_commit` identifies runtime measurements retained from
`4b9f128ae7c4578dacff03708f8b33682287d42c` and the three new runtime
samples. The datacenter shortlist replays use the newer code. The earlier
H100 sample reported 60 MiB of L2 and the new one reported 50 MiB.

The star join uses 4,194,304 matching facts. Each of the direct and staged
speedups is the median of ten pipeline-to-single-pass time ratios with
alternating execution order. The original `star_join_vs_pipeline_x` field
is the staged result. The 10M Rot31 cache sweeps report the measured
window and reservation sizes alongside normal, half and full policy
rates. The 100M CompactPilot trials use a different table and workload.

Compare rows with matching input, output, miss rate, device sample and
timing boundary. A device solve, a host round trip and a table ready for
CPU queries include different work. Keep missing counters and skipped
tests empty. The CPU snapshots document affinity and protocol details.
Apple M1 ran unpinned. Guest affinity does not establish physical core or
chiplet placement.

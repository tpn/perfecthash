# Fixed-size CUDA Chm02 benchmarks

[The runner](../scripts/benchmark_chm02.py) normally times a fresh Linux
`PerfectHashCreate` process per trial. It checks both the graph size and the
result of every process. Each trial holds the vertex count fixed. First-winner
runs use `--MaxSolveAttempts` and the rejection control uses `--FixedAttempts`.
GPU verification runs for every winning graph. The runner uses `--NoFileIo` and
`--SkipTestAfterCreate` to exclude project generation and the CPU post-create
test.

Use a fresh directory for each CUDA build or installation. Each prefix
must contain `bin/PerfectHashCreate` and a single matching pair of
`libPerfectHash.so` and `libPerfectHashCuda.so`. The runner checks `lib`
before `lib64`. Stale libraries left under `lib` can override a newer
`lib64` installation. Check the paths and hashes in `plan.json`.

Use the default `PERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS=ON` for each
build so the CSV names the negative control statuses. Keep both installations
unchanged during the run and use the stock loader configuration.
Use Python 3.10 or newer. Generating uniform inputs requires NumPy. Each
output directory must be new. The CLI writes the keys path to CSV without
quoting it, so keep commas and line breaks out of that path. Avoid double
quotes in executable, keys and output paths because the CLI does not escape
them in the command line column. Keep colons, semicolons and dollar signs out
of library paths to avoid loader separators and token expansion.

Unset `LD_PRELOAD`, `LD_AUDIT`, `LD_DEBUG`, `PH_DEBUG_CUDA_CHM02` and
`PH_VERIFY_CUDA_BATCH` before timing. On Linux, even
`PH_DEBUG_CUDA_CHM02=0` enables debug logging. Also disable
`CUDA_LAUNCH_BLOCKING` and the `PH_FORCE_CUDA_*` launch overrides.

```sh
python3 scripts/benchmark_chm02.py --exe build/bin/PerfectHashCreate \
    --modes fastrange,bipartite --devices 0 --repeats 5 --output runs/sizes

# Release layout with the ninja-multi-cuda preset
python3 scripts/benchmark_chm02.py --exe build-cuda/bin/Release/PerfectHashCreate \
    --long-solve --devices 0 --output runs/first-winner
```

## Workloads

* The default uniform workloads use 1,000,000 and 10,000,000 sorted 32-bit
  keys including zero, `MultiplyXorShiftMultiplyRX` and FastRange. FastRange
  always splits the vertices into two disjoint halves. The optional
  `bipartite` control uses power-of-two sizing. At 10M the fixed sizes
  are 21,000,032 and 33,554,432 vertices, respectively. The first eligible
  winner must occur within 4,096 attempts. Use `--sizes` to select other
  supported counts from `--help`. Use `--seeds` for a comma-separated list
  of decimal Philox seeds. The defaults are 0 and 2315137215790911525.
  The latter is the decimal value of `0x2021050819811025`. An older command
  passed that literal to the CLI's decimal parser and actually timed seed 0.
  Running both preserves that control.
* The separate rejection control repeats the 31,016 Hologram keys with
  offsets of 2^20 until there are 1,048,576 keys. With FastRange,
  `Mulshrolate2RX` and seed 12345 all 1,024 attempts must fail with cycles.
  Use `--hard-attempts 256` or `4096` to change the budget and `0` to
  disable this control. Measure attempted graphs per second here.
* `--long-solve` runs only a pair of first-winner tests on the first 12,288
  [Hologram keys](../keys/HologramWorld-31016.keys), with 25,824 vertices,
  FastRange, `Mulshrolate2RX` and seed 12345. A serial graph peel established
  that the first solution is attempt **2,409,991**. With a limit one lower,
  the CLI must report `PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED`
  (Linux exit 130) with 1,863 warp collisions and
  2,408,127 cycles. With the limit at the winning attempt, the same failures
  precede one verified solution with seeds 1826357255, 1890374585 and 286396928.
  The pair checks the first-winner boundary without supplying the winning
  seeds to the hash or setting a fixed attempt count.

## Staging and comparisons

Prepare fixtures on the source host. Copy the runner and the prepared
directory to the test host alongside two separate installations. The staged
run uses only the Python standard library. Prepare the long-solve inputs
separately with `--prepare-only --long-solve`.

```sh
python3 scripts/benchmark_chm02.py --prepare-only --output inputs

python3 benchmark_chm02.py --keys-dir inputs --devices 0,1,2,3 \
    --exe candidate/bin/PerfectHashCreate \
    --baseline-exe baseline/bin/PerfectHashCreate \
    --repeats 6 --output paired
```

The runner starts with the candidate and alternates build order across
repetitions. Use an even repeat count to balance the order. It tries prefixes of
the visible ordinal list of length 1, 2, 4 and so on, plus the full list.
The positional concurrency and `--CuConcurrency` equal the prefix length.
Above 1,048,576 keys the solver cannot use ordered screening, so only the
first ordinal is requested. A successful command confirms requested
concurrency. Use separate device traces to check actual participation and
overlap. Easy cases can finish on one device before batched screening starts.

## Divide one search among independent processes

By default one process divides each batch into disjoint ranges on the
selected GPUs. For the long solve, `--shard` instead launches one process
per GPU. Both modes cover the same attempts. Use a build supporting
`--CuAttemptShard` for every executable in a sharded run. If the first
trial exits with code 94 (`PH_E_INVALID_COMMANDLINE_ARG`), check that
the build recognizes this option.

```sh
python3 scripts/benchmark_chm02.py --exe build/bin/PerfectHashCreate \
    --long-solve --shard --devices 0,1,2,3 --output sharded
```

This runs the two boundaries at widths 1, 2 and 4. For width `W`, rank
`R` starts at global attempt `1 + R` and advances by `W` each time. For
example, at width 8 the first GPU takes attempts 1, 9, 17 and so on,
skipping seven between draws. The CLI uses the global position for both
Philox and seed normalization. Changing only the starting subsequence would
restart the normalization schedule on each worker.

The runner caps each rank at the number of its attempts in the requested
prefix. At width 8, rank 6 finds attempt 2,409,991 at local attempt 301,249.
Rank 7 stops at 301,248. All other ranks must exhaust their budgets, as
must every rank in the shorter search. The runner checks each CSV, the
global winning subsequence, the total rejections and the maximum number
of edges deleted on failed attempts. At widths 1, 2, 4 and 8 it also checks
each rank's rejection counts and deletion maximum against the serial peel.

Use whole GPUs. Before timing, the runner resolves the requested CUDA
ordinals to device UUIDs, honoring the inherited `CUDA_VISIBLE_DEVICES`.
Make the host driver available on the library search path of both Python
and the CLI. Both try `libcuda.so.1` first and then `libcuda.so` if needed.
Each child sees just its UUID as device 0. Sending `SIGTERM` to the
runner during a sharded trial stops the remaining workers.
The `rank-*` directories retain commands, logs, CSVs and process records
with the requested UUID and PID. Check actual overlap with a trace.

For a sharded trial, `wall_us` runs from the start of the first launch
through the last child exit, including CLI verification and teardown.
The `--timeout` limit applies to the whole group. At the first poll on
or after the deadline the runner stops any remaining workers. A completed
group counts even if the runner checks it late, so the measured wall time
can exceed the timeout. Compare one search at a time, even when the
winning rank finishes early. The summary reports only wall time because
the individual solver timers measure different intervals. UUID lookup
initializes the CUDA driver before timing and may reduce device startup
costs compared with the default run.

## Reading results

`plan.json` records the matrix, hashes and build paths. Each trial directory
contains commands, logs, exit codes and solver CSVs. In the default mode
it also contains process timing. For sharded runs, read the group's wall
time from `trials.jsonl` after validation. A timeout retains commands and
any captured output. The first failed check stops the run.
A successful run requires exit code zero and `summary.json`. The runner
writes this file with medians only after every planned cell and the final
artifact checks pass. Even a complete-looking `trials.jsonl` can belong to
a failed run. Use it to inspect individual checked results.

Keep machine identity, driver versions, clocks and source revisions with
the results. Run on idle devices and repeat any trials affected by another
workload.

* `wall_us` covers the full process including startup and teardown.
* `solve_us` is the CLI solve timer. For a winner it ends after assignment,
  before verification. The exhausted long-solve prefix has no solve timer
  and reports zero. Compare wall time for that control.
* `verify_us` is the GPU verification timer. Rejections have no assignment
  to verify.

For first-winner runs, attempts count the committed prefix. Screening can
perform extra speculative work. Report verified tables per second separately
from failed attempts per second. Compare algorithms at the same mode, size,
seed, and device count.

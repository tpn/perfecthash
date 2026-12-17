# Chm02 CUDA Mainline Note

## Summary

This note captures the intent of the `issue-79-chm02-cuda-mainline` branch.

The branch promotes the legacy `Chm02` CUDA path from a CPU-assisted bring-up
 state toward a first-class correctness path by moving the major solve phases
 (`IsAcyclic`, `Assign`, `Verify`) onto the GPU while keeping CPU-oracle-style
 validation and debugging support available during bring-up.

## Current FastRange behavior

The CUDA solver uses the device Philox implementation from
`curand_kernel.h`. Chm02 no longer loads the host cuRAND library.
For deterministic GPU-only solves, eligible batches screen candidates
before the solver assigns and verifies the winner. The screen counts
removed edges by atomically subtracting each claimed leaf from its
neighbor. This keeps concurrent removals at a high-degree vertex from
retrying the same compare-and-swap loop.

For FastRange first-winner solves that skip memory coverage, the solver
widens batches after 1,024 failed attempts at the current size on graphs
with at most 32,768 vertices. A single process with up to eight eligible
devices can screen up to 128 candidates per device in one wave. Larger
device pools and searches using `--CuAttemptShard` keep the limit of 128
per wave. The solver caps the whole wave at the remaining attempt budget
and consumes results in order, even when one device accepts less work.

Each device can use up to 64 resident rows, or 16 MiB of vertex scratch.
When growing scratch, the solver retains the original allocation (up to
8 MiB of vertex scratch) until the new one succeeds. If memory is tight,
it continues with the smaller allocation. Older CUDA libraries keep
the original 32-candidate limit. Attempt order, stop conditions and
resize limits stay the same.

Only debug, paranoid and explicit comparison modes require CPU replay.
The solver still verifies winning graphs on the GPU unless the caller
disables verification. Set `PH_VERIFY_CUDA_BATCH=1` to replay committed
screening decisions with the scalar CUDA solver.

`--CompareGpuAndCpuGraphs` validates the GPU peel order and runs the CPU
acyclicity check independently of debug logging. Different valid orders
are allowed. Once the GPU accepts a graph, a CPU-only collision, a CPU
cycle or an invalid GPU order stops the solve with
`PH_E_INVARIANT_CHECK_FAILED`. Failure to allocate comparison scratch
returns `PH_I_OUT_OF_MEMORY` without saving a table. With only
`PH_DEBUG_CUDA_CHM02` enabled, order validation is diagnostic.

The CSV counters are per table. `GpuAndCpuAddKeysSuccess` counts successful
replays. `GpuAndCpuIsAcyclicSuccess` counts successful comparisons.
`GpuIsAcyclicButCpuIsCyclicFailures` counts CPU cycles after a successful
GPU peel, even when the GPU order is also invalid. The last two counters
stay zero unless the CPU acyclicity check runs.

## Splitting a search across independent processes

A single deterministic, GPU-only Chm02 solve already divides each batch
among its eligible devices. For separate processes, use
`--CuAttemptShard=R,W`. Both values are unsigned decimal 32-bit integers.
Choose a common shard count `W` and assign each process a distinct rank
`R` from zero through `W - 1`. Use identical keys, graph settings, Philox
seed and base subsequence. Give each process its own output directory.
Workers can share the input keys file. Shards leave its `.TableSize`
sidecar untouched even when saving tables.

For example, rank 3 of 8 on GPU 3 can search its share of the first
one million global attempts with this command.

```sh
CUDA_VISIBLE_DEVICES=3 PerfectHashCreate keys.keys out3 Chm02 Mulshrolate2RX And 1 \
    --CuConcurrency=1 --CuDevices=0 --UseFastRange --NoFileIo \
    --Rng=Philox43210 --RngSeed=12345 --CuAttemptShard=3,8 \
    --SkipMemoryCoverageInFirstGraphWinsMode --AttemptsBeforeTableResize=125000 \
    --InitialNumberOfTableResizes=0 --MaxNumberOfTableResizes=0
```

Local attempt `L` starts at 1. Its global attempt is
`1 + R + (L - 1) * W`. Rank 3 visits 4, 12, 20 and so on. Its ninth draw
uses the seed rules for global attempt 68. The CSV reports local
`Attempts` and `AttemptThatFoundBestGraph`. On success,
`RngWinningSubsequence` is the common `--RngSubsequence` (default zero)
plus the global attempt. Distinct positions can produce equal seed values.

Rank throughput may vary. With eight shards and default seed normalization,
ranks 3 and 7 use only raw draws after global attempt 64 because they own
every fourth position. This preserves the original single-process sequence.

To cover a prefix of length `N`, give each rank `floor(N / W)` attempts
and add one for ranks below `N % W`. Omit ranks with zero work. Each
process stops at its own first winner or limit. A winner is the earliest
in the global sequence only once every earlier position has been checked.

Sharding requires a deterministic GPU-only Chm02 search, first winner
with memory coverage skipped. Use the same positive value for the
positional maximum concurrency and `--CuConcurrency`. Give each rank a local
`--AttemptsBeforeTableResize` from 1 through 4,294,967,295 and set
`--MaxNumberOfTableResizes=0`. Use zero initial resizes, zero RNG offsets
and zero `--CuRngSubsequence`. Avoid previous table sizes, random or
pinned seeds, deadlines and alternate stopping rules. If specifying
`--CuRngSeed`, match `--RngSeed`. A range that would wrap the 64-bit
subsequence is rejected.

When a shard cannot batch, one solver checks the same positions in order
using scalar CUDA regardless of `--CuConcurrency`. This includes older
CUDA libraries and runs with `--CompareGpuAndCpuGraphs`. If the local
budget runs out without a winner, the CSV reports
`PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED`.

### Searching directories with shared winning attempts

On Linux, [bulk_create_sharded.py](../scripts/bulk_create_sharded.py) starts one
`PerfectHashBulkCreate` process per GPU. Each process handles every input so
CUDA setup is shared across files. Ranks use the disjoint attempt sequences
above. Each file has its own winning bound. When a rank verifies a solution,
it lowers that bound. Peers finish work already in flight and stop once their
next position cannot beat the bound. A later report can still improve the
winner. Use `--no-cancel` to run each rank to its own first hit or limit.

Use Python 3.10 or newer with [benchmark_chm02.py](../scripts/benchmark_chm02.py)
beside the launcher and a [matching CUDA build](chm02-fixed-benchmark.md)
with embedded error strings. For libraries outside the default `lib` or
`lib64` layout, pass `--lib-dir` with the directory containing both
`libPerfectHash.so` and `libPerfectHashCuda.so`. The example creates two
sorted 32-bit inputs from the repository fixture and compares both modes.

```sh
mkdir sample-keys
head -c 49152 keys/HologramWorld-31016.keys > sample-keys/Long.keys
head -c 4096 keys/HologramWorld-31016.keys > sample-keys/Short.keys
python3 scripts/bulk_create_sharded.py --exe build/bin/PerfectHashBulkCreate \
    --gpus 0,1 --seed 12345 --attempts 2409991 sample-keys results/shared
python3 scripts/bulk_create_sharded.py --exe build/bin/PerfectHashBulkCreate \
    --gpus 0,1 --seed 12345 --attempts 2409991 --no-cancel sample-keys results/independent
```

* Use one to eight whole GPUs. Ordinals index the inherited
  `CUDA_VISIBLE_DEVICES` list when set. Full `GPU-` UUIDs are accepted
  directly when unmasked or explicitly listed there. Workers keep an inherited
  mask intact and select one visible ordinal with `--CuDevices`. Without a
  mask each worker sees only its requested GPU. Inherited masks must have
  unique entries. Repeating a device in `--gpus` runs several ranks on it
  and prints a warning. Use one naming scheme for all devices. Mixing
  ordinals and UUIDs can name the same GPU twice. The launcher warns about
  mixed identifiers without resolving aliases to physical GPUs.
* Supply a fresh output directory. The launcher checks inputs and command
  paths before creating it. Use simple ASCII filenames ending in
  `.keys` with an initial letter or underscore. Subsequent characters may
  include digits, dots, hyphens and underscores. Keep the inputs unchanged.
* The decimal Philox seed defaults to 12345. The global cap per file defaults
  to 1,000,000 and ranges from the rank count through 4,294,967,295. The
  search uses `Chm02 Mulshrolate2RX And`, FastRange and zero resizes.
  `--NoFileIo` disables table and project generation. GPU verification
  stays enabled. With `--timeout N`, the launcher must observe all workers
  exit within N seconds of starting the group. It checks completed ranks
  while peers are running. A failed check stops the remaining workers even
  with the default timeout of zero. Validation may finish after the deadline
  if all workers have exited.

For `Long.keys`, both commands should report winner 2,409,991 on rank 0.
The launcher checks the command, geometry, rejection counts, verified seed
words and earlier coverage for each input. Read the tabular output or
`summary.json` after a successful exit. `winner` is the earliest global
position and `attempts` sums committed work across ranks, including any
later positions. A fully exhausted file has a null winner. Each numbered
directory retains that rank's command, stdout, stderr and native CSV.
Missing records, unverified cancellations or failed processes fail the run.
The launcher reserves `PH_BULK_BOUND_FD` for its private Linux shared memory
descriptor. Leave it unset when calling BulkCreate directly.

#### Reuse GPU workers across directories

Pass all input directories before the new output directory to pay for one
CUDA initialization and shutdown per rank. For example, to search two
directories in one invocation, run

```sh
python3 scripts/bulk_create_sharded.py --exe build/bin/PerfectHashBulkCreate \
    --gpus 0,1 day-one day-two results/together
```

For multiple directories the launcher makes temporary symbolic links under
the output directory and removes them on completion or handled interruption.
`inputs.json` maps the short names in the native CSVs
to the zero-based directory index and filename. The printed results and
`summary.json` distinguish `0/Example.keys` from `1/Example.keys`. Each
input has its own attempt budget and winning bound. The workers exit after
the group finishes. A new invocation pays the cold setup cost again.

## Original branch goals

- Fix correctness blockers in the existing `Chm02` CUDA path.
- Make known-seed CLI runs succeed on Linux in both no-file-io and file-io
  configurations.
- Add regression coverage for:
  - known-seed `Chm02` CUDA runs
  - a generated non-`Assigned16` case
  - timing-field presence
- Expose explicit per-phase CUDA timing fields for measurement.

## Original Mainline Meaning

For this branch, “mainline” means:

- the major `Chm02` solve phases are GPU-backed
- the path is correctness-first, not throughput-first
- CPU graph state is still required as part of the current implementation for
  bring-up compatibility and oracle-style validation support

## Non-Goals

- High-throughput GPU solving.
- Batched multi-attempt GPU construction.
- Replacing the standalone GPU peeling POC.
- Eliminating all CPU-oracle/debug-only code from the branch.

The current `Chm02` CUDA implementation remains correctness-first, not
 throughput-first.

## Supported Scope

- Algorithm: `Chm02`
- Hash path: the branch is only accepted against the combinations covered by
  the focused regression matrix below; broader hash-family support remains a
  follow-on concern
- CUDA path: single-graph bring-up / validation
- Platform focus:
  - Linux with CUDA enabled
  - existing regression coverage on the configured CUDA host

The following supporting code changes are considered in-scope for this branch:

- Linux file-work compatibility fixes needed for the `Chm02Compat` path
- CSV/timing schema updates needed to surface CUDA phase timing
- the Linux `QueryPerformanceFrequency()` correction that makes those timings
  sane on non-Windows builds

## Fallback / Debugging Policy

- Normal operation should use the GPU path for add-keys, acyclic detection,
  assignment, and verify.
- CPU-oracle and order-validation logic is intended as bring-up/debug support.
- `PH_DEBUG_CUDA_CHM02` enables extra logging and validation details for
  troubleshooting.

## Timing Contract

The following CSV fields are emitted:

- `CuAddKeysMicroseconds`
- `CuIsAcyclicMicroseconds`
- `CuAssignMicroseconds`
- `CuVerifyMicroseconds`

These are synchronized phase timings around the CUDA-backed phase wrappers, not
 raw kernel-only device timings.

Compatibility note:

- the original branch kept `GpuIsAcyclicButCpuIsCyclicFailures` as a
  zero-valued stub. The column now records CPU cycles as described above.
- this branch intentionally adds the four `Cu*` timing fields above
- the existing non-CUDA timing fields should continue to use the same timing
  base; the Linux `QueryPerformanceFrequency()` fix is included specifically so
  those timings remain coherent on this platform as well as for the new CUDA
  timing fields

## Failure-Path Expectations

- Cyclic graphs are expected to return normal non-success solve results; they
  are not considered internal errors.
- CUDA-disabled builds are expected to continue using the non-CUDA code paths.
- The original branch enabled order validation and CPU checks through
  `PH_DEBUG_CUDA_CHM02`. Callers can now request them explicitly.
- Non-debug runs are expected to surface failure through the normal `HRESULT`
  and verification paths, not through verbose stderr diagnostics.
- The current serial CUDA kernels are correctness-first and must not be treated
  as throughput-optimized production behavior.

## Debug Surface

The following debug surface is intentionally supported for this bring-up phase:

- `PH_DEBUG_CUDA_CHM02`
- stderr logging from the CUDA `Chm02` path
- stable debug tokens used by the known-seed regression harnesses:
  - `PH_CHM02_CUDA_ORDER_OK`
  - `PH_CHM02_CUDA_ASSIGN_OK`
  - `PH_CHM02_CUDA_VERIFY_OK`

This surface is explicitly considered temporary bring-up instrumentation, not a
 long-term stable user-facing API.

For this branch, however, the three `PH_CHM02_CUDA_*_OK` tokens are treated as
 a supported test contract for the focused known-seed regression harness.

In addition to the debug-token path, this branch also requires one non-debug
 known-seed regression to pass, in order to prove that the release-like path
 succeeds without depending on `PH_DEBUG_CUDA_CHM02`.

## Staged Task List

1. Fix correctness blockers in the legacy CUDA `Chm02` path.
2. Establish known-seed Linux no-file-io parity.
3. Establish Linux file-io parity.
4. Move assignment and verify onto the GPU.
5. Expose explicit per-phase CUDA timing fields for measurement.
6. Add focused CUDA regression coverage:
   - known-seed path
   - non-debug known-seed path
   - non-`Assigned16` generated path
   - timing-field presence
7. Verify release-like behavior without relying on a silent CPU fallback:
   - no-file-io path
   - file-io path
   - non-debug failure propagation remains via normal `HRESULT` / verify paths

## Acceptance

- The focused CUDA `Chm02` regression tests pass when CUDA is enabled.
- Known-seed Linux coverage passes for:
  - HologramWorld known-seed, no-file-io
  - HologramWorld known-seed, file-io
  - HologramWorld known-seed, non-debug no-file-io
- Generated non-`Assigned16` coverage passes for:
  - generated `33000`-key case
- Timing fields are present and non-negative in CSV output.
- CUDA-disabled builds continue to use the non-CUDA path.

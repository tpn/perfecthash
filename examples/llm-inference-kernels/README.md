# CUDA lookup kernels for inference

These standalone synthetic experiments test three uses of a static
64-bit dictionary. They measure lookup and data movement. Model training,
draft acceptance, tokenizer normalization and grammar compilation are
outside the experiment.

## Build and check

Use the [CUDA SDK build instructions](../cpp-cuda-device-view-join-remap/README.md#build-and-run)
to install PerfectHash with CUDA enabled into `install/`. From the repository
root with CMake 3.24 or newer, a CUDA compiler and a GPU with memory pools:

```sh
cmake -S examples/llm-inference-kernels -B build/llm \
    -DCMAKE_PREFIX_PATH="$PWD/install" -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_BUILD_TYPE=Release
cmake --build build/llm --config Release
ctest --test-dir build/llm -C Release --output-on-failure
bench=build/llm/llm-inference-kernels
export CUDA_MODULE_LOADING=EAGER
"$bench" smoke
"$bench" draft 65536
"$bench" dfa
"$bench" embedding 65536 512 fp8 mapped 33554432
"$bench" embedding 65536 512 fp8 device 33554432
```

With CMake 3.20–3.23 use a numeric CUDA architecture instead of
`native`. For multi-configuration generators use the executable under `Release/`.
Put the CUDA runtime on PATH on Windows. CTest skips the GPU smoke test
on exit 77 when the driver, device or memory pools are unavailable.
If Python 3.7 or newer is available, CTest also checks the smoke CSV
for missing methods, incorrect hit counts and inconsistent byte totals.
Add `-DCUCO_ROOT=/path/to/cuCollections` at configure time for an exact
`cuco::static_map` control at requested load 0.5. This option uses local
headers only. Tested with CUDA 13.5 and cuCollections
`e7283ed941badd33cbffcf820bcc47a65545f07d`.

## What a slot means

[The kernels](layouts.cuh) take distinct keys. A successful CompactPilot
build maps each member to its own slot. A nonmember can reach any slot.
The exact path calls `device_view::find` before reading the input row ID.
[Construction](experiment.cuh) uses the CUDA device-key API on the default
stream and keeps the owner alive through all probes. Rows stay in input
order. Query batches and payloads use the same order for each method.

- **Embedding.** Pack three 21-bit token IDs into a 63-bit key. One warp
  copies a full row or writes zeros. FP8 and BF16 specify byte widths.
  The deterministic row pattern checks every 16-byte vector without
  interpreting floats. `tag8`, `tag16` and `tag32` replace full keys with
  approximate fingerprints. A matching tag on a miss returns a wrong
  row, counted as a false accept. The four-head modular control hashes
  each key to four independently addressed quarter rows. It always reads
  a full row's worth of data and has no membership semantics. Head sharing
  and false acceptance are different events. This experiment is inspired by
  [Engram](https://arxiv.org/abs/2601.07372). Changing addressing in a
  trained embedding table would change its semantics.
- **Draft.** Each triple has one preselected continuation of four 16-bit
  tokens. Store a separate presence flag so zero and all-ones words are
  both valid. Resolve duplicate contexts and restrict continuation IDs
  to 0–65535 before building. This fixed-context lookup omits the dynamic
  tree and scoring used in [SuffixDecoding](https://arxiv.org/abs/2411.04975).
- **DFA.** Pack a 32-bit state and token into each key. All methods
  return the same next state and preserve or mask the logit. Rejection
  yields negative infinity and UINT32_MAX. Queries use in-range states
  and tokens. The [reference layouts](transitions.cuh) exploit sorted
  inputs and fixed degree. CSR uses implicit offsets. The dense bitset
  uses a prefix count per 32-bit word to locate the next state. Each
  batch tests 32, 4096 or all 262144 tokens per state for 32 states.
  This is a point-lookup comparison. A complete grammar engine such as
  [XGrammar](https://arxiv.org/abs/2411.15100) does additional work.

## Measurement boundaries

The last embedding argument caps **payload bytes only**. Budget
`N × dimension × element bytes` before starting. Choose 512, 1024 or
2048 elements, FP8 (1 byte) or BF16 (2 bytes), and device memory or
mapped pinned host memory. A 50M × 2048 BF16 run pins or allocates
204.8 GB. Allow additional device space for keys, the index, temporary
solver storage, queries and output. The example accepts 2–250M rows.
Large pinned allocations can affect the whole machine.

Each CSV row describes a warmed batch. The requested hit percentage
is rounded to a count. Use `misses / queries` for the actual miss rate,
especially for small batches and sparse transitions. For DFA the dimension
column is the degree, and hit percentage is rounded from observed hits.

- `build_ns` is synchronized wall time from resident keys and payload to
  a usable lookup structure. It includes index allocation and construction.
  Startup exercises each selected constructor on a small sample before
  measurement. Eager module loading further reduces first-use effects.
  Data generation, uploads, validation and release are outside the interval.
  Modular heads have no index to build.
- `probe_ns` is the mean CUDA event interval per launch over the same
  resident batch after one warmup. Embeddings use 10 launches, drafts 100
  and transitions 30. Small batches can be launch limited. Smoke uses
  one launch and covers unaligned batch sizes and a small exhaustive DFA.
- `index_bytes` includes the logical table, verification column and row
  IDs, or the reference index storage. `total_bytes` adds payload storage.
  These figures exclude allocator padding, construction scratch and I/O
  buffers. `read_bytes` counts logical payload bytes requested. Dividing by
  `probe_ns` gives decimal GB/s. Cache hits and bus transaction sizes can
  change physical traffic.
- To compare exact methods over K batches, solve
  `A_pilot + K * p_pilot <= A_reference + K * p_reference` for positive
  integers using build and probe nanoseconds. If Pilot builds more slowly
  and probes faster, the first qualifying K is the ceiling of the extra
  setup divided by the per-batch saving. No such K exists if it also
  probes more slowly.

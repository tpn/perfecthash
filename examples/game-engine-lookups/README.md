# Game engine cook-time lookups

Build a table offline and pay for exact membership checks at runtime.
This standalone C++17 example uses an installed PerfectHash SDK. From
the repository root, with a release build of that SDK in `install`, run

```sh
cmake -S examples/game-engine-lookups -B build/game \
    -DCMAKE_PREFIX_PATH="$PWD/install" -DCMAKE_BUILD_TYPE=Release
cmake --build build/game --config Release
ctest --test-dir build/game -C Release --output-on-failure
build/game/game-cpu 10000 100000 5 7 > cpu.csv &&
python3 examples/game-engine-lookups/crossover.py < cpu.csv
```

Use the Release subdirectory with multi-configuration generators.
On Windows put the matching SDK DLL directory on PATH. Add
`-DGAME_ABSL=ON` with an installed Abseil package for
`absl::flat_hash_map`. Add `-DGAME_TEST_RAWDOG=ON` to test an SDK
with native RawDog code generation and append `--rawdog-jit` to the
command to measure its scalar probe. An unavailable explicit backend
fails the run.

## CPU workloads

Arguments are key count (10,000–250,000), queries per pass (1–10M),
miss probability in percent (0–100) and measured passes (1–101).

- A shader key selects one feature from each of six 10-bit groups.
  The payload is its pipeline state object (PSO) slot.
- A 64-bit asset ID maps to a page-aligned archive offset.
- An ECS key concatenates an archetype ID and a component ID. Toggling
  the corresponding bit adds or removes that component. Each source has
  up to 16 outgoing edges. The destination ID can name an archetype
  outside the sampled sources. The per-archetype baseline uses 32
  linearly probed slots per source. The ecs-rebuild case registers one
  more component for every sampled source and times a full replacement
  build. The old table is discarded before this separate measurement.
  This models rebuild cost without measuring an incremental insertion.

All methods consume the same deterministic probe stream. CompactPilot
scatters full keys and payloads into candidate order and compares the
key before returning a value. Every build key and every result is
checked outside the pass timer. The pass includes output writes.
The independent pass measures throughput. A separate `chain_ns` pass
decodes each query by XOR with the preceding result to measure serial
latency on the same inputs. Keep `PERFECT_HASH_PILOT_CUDA` unset for
CPU construction. The executable rejects a value of 1.

`setup_ns` measures one construction in a reusable context, including
placement and any native compilation (`compile_ns`). `pass_ns` is the
upper median after one warm-up. Divide it by `queries` for amortized
nanoseconds per lookup. `misses` counts actual misses. `bytes` counts
resident lookup data including verification and payloads. It uses
the SDK table image plus slots, live map allocation requests or the
per-source slot array. It excludes executable code, fixed host handles,
allocator overhead, scratch, inputs and outputs.

Feed one run to `crossover.py` to compare exact methods in both directions.
It reports the first positive integer K at which the candidate's
`setup_ns + K * pass_ns` is strictly smaller and stays smaller, or
`never`. This estimate uses the recorded samples. Repeat fresh builds
to study noise before interpreting a small difference.

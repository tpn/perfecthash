# Architecture

PerfectHash assigns a distinct slot to each key in a fixed set. Build a table
offline to ship generated source with an application, or build it in memory
when the keys become available at run time. An unchecked index is valid for a
known member. If queries can miss, use an exact lookup API or check the
slot bounds and compare the stored key before reading its payload.

## Offline creation

The installed `PerfectHashCreate` command processes one key file.
`PerfectHashBulkCreate` scans a directory. Their entry points live in
`src/PerfectHashCreateExe/` and `src/PerfectHashBulkCreateExe/`. Both call
`PerfectHashBootstrap` and pass the arguments to a context through the
COM-style interfaces in [PerfectHash.h](include/PerfectHash/PerfectHash.h).

Follow a creation request through [src/PerfectHash/](src/PerfectHash/).

1. `PerfectHashContextTableCreate.c` and `PerfectHashContextBulkCreate.c`
   coordinate creation. `PerfectHashKeysLoad.c` reads binary or text input
   with 1-, 2-, 4- or 8-byte keys.
   `PerfectHashTableCreate.c` dispatches to the selected algorithm.
2. The CPU solver starts in `Chm01.c` on Windows and `Chm01Compat.c` on
   Linux and macOS. Both use `Chm01Shared.c` to size the graph. Each key
   forms an edge between two hashed vertices. For an acyclic graph, the
   solver peels edges at degree-one vertices, then walks the order backward
   to assign values.
   A lookup adds the two values and masks the sum to recover the key's index.
3. `PerfectHashFileWork.h` lists the outputs. The `Chm01FileWork*.c`
   callbacks prepare and save table data, source, headers, build files,
   tests and benchmarks. [src/CompiledPerfectHashTable/](src/CompiledPerfectHashTable/)
   supplies the C index and support templates. Run `uv run ph dev raw-c-strings`
   after editing a template to refresh the embedded `*_RawCString.h` copies.
4. Build the generated project with CMake on Linux or macOS. On Windows,
   `--Compile` invokes MSBuild. Adding a JIT flag selects in-process
   compilation instead.

For solver changes, start with `Graph.c`, the implementations in `GraphImpl1.c`,
`GraphImpl2.c` and `GraphImpl3.cpp`, and the locality scoring in
`GraphCoverage.cpp`. See the [solver guide](docs/guide/developer-guide/solvers-and-locality/index.qmd)
and [CLI flags](docs/guide/api/cli-flags/index.qmd) for layout and key width limits.

## In-memory construction and lookup

[PerfectHashOnlineJit.h](include/PerfectHash/PerfectHashOnlineJit.h) exposes
the C API for 32-, 64- and 128-bit keys. Link `PerfectHash::PerfectHashOnlineCore`
to use it without the offline file writers. `src/PerfectHash/PerfectHashOnlineJit.c`
implements table creation, compilation and lookup.

- CHM returns the sorted rank by default and can preserve input order.
  CompactPilot (`PilotMphf.cpp`) chooses a pilot byte for each bucket and
  remaps overflow slots. Use the resulting slot order when arranging payloads.
- RawDog specializes native lookup routines for CHM and CompactPilot.
  The optional LLVM plugin handles conventional, non-bipartite CHM with
  32-bit keys or 64-bit keys that downsize to 32 bits.
- For exact membership, use `PhOnlineJitLookupExact32` or
  `PhOnlineJitLookupExact64` with verification data, or `PhOnlineJitFind128Batch`
  for 128-bit keys. The [online API guide](docs/guide/api/c-online-jit/index.qmd)
  covers buffer ownership, supported layouts and concurrent access.

## Native libraries and build

See `CMakePresets.json` for presets and `cmake/PerfectHashProject.cmake` for
build options and defaults. The root `CMakeLists.txt` installs
the public headers from `include/PerfectHash/` and exports CMake targets
under `PerfectHash::`.

- With a CUDA toolkit, configure with `-DPERFECTHASH_USE_CUDA=ON` for
  `src/PerfectHashCuda/`, including Chm02 graph solving and CompactPilot
  construction from device keys.
- `src/PhDict/` builds immutable, memory-mapped CompactPilot dictionaries.
  `src/PhString/` provides exact string and prefix indexes.
  `src/PerfectHashAlgebraic/` implements the Rot31 and TwoEq64 families.
- `src/PhTelemetry/` indexes function addresses and records counters and
  branch data. `src/FunctionHook/` supports MSVC entry and exit callbacks.
  The Windows ETW manifest is `src/PerfectHash/PerfectHashEvents.man`.

## Language bindings and tools

- In [python/perfecthash/](python/perfecthash/), `cli.py` defines `ph`.
  `c_cli.py` runs the native commands. `table.py` uses the OnlineJit bindings
  in `online/` for in-process lookup. `dev/` hosts developer tools and
  `docs/` inventories APIs and builds the Quarto guide in `docs/guide/`.
- The [Rust workspace](rust/) pairs the `perfecthash-sys` OnlineJit bindings
  with the safe `perfecthash` crate.
- `src/PerfectHashWasm/` implements the freestanding WebAssembly solver and
  runtime. [wasm/](wasm/) contains JavaScript bindings, tools and tests.

Sample inputs live in `keys/` and `data/`. See [examples/](examples/) for
applications and [tests/](tests/) for the native and CLI test suites.

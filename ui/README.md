# PerfectHash UI

Build Create and Bulk Create commands, configure a native build, run CTest
and interpret optional JSONL telemetry. The UI and the native tools are
separate builds.

## Getting started

Use Node.js 24 and npm. The terminal runner uses `node-pty`, which may need
Python and a native compiler during installation.

```bash
cd ui
npm ci
npm run dev
```

For local execution, use `npm run dev:full` instead. This starts Vite and
the runner together. You can also start the runner with `npm run server`.
Use the local URL printed by Vite.

The runner can start shells, install packages and run commands with your
account's privileges. Run it only on a trusted machine. It listens on
`127.0.0.1:7071` and expects a local Host and same-origin browser requests.
The Vite proxy only accepts local clients for `/api`. Do not expose the
runner through a tunnel or reverse proxy. Set `PERFECTHASH_UI_SERVER_PORT`
for both processes to change the port. `VITE_RUNNER_URL` overrides only
the Create endpoint for a custom runner.

If a developer command loses its terminal connection, use **Reconnect**
to replay up to 1 MiB of recent output. The terminal scrollback holds
10,000 lines. The runner keeps completed sessions for five minutes.
Stop signals the terminal process and, on POSIX, its process group.
A child can outlive its parent. Check for remaining processes before
restarting an interrupted build. After a runner restart or session
expiry, verify the process has stopped before dismissing the session.
Leaving the page can lose the controls while the command keeps running.
The local runner
accepts one Create or Bulk Create request at a time through `/api/run`.
Other shells and build scripts can start their own processes. For
parallel runs, use separate output directories. Workers can share the input keys.

The terminal is output-only. On Linux, Install and Bootstrap use
noninteractive sudo. If sudo needs a password, run the displayed
prerequisite command in your own terminal and use **Create** under
**Conda environment** afterward. The UI never asks for your password.
`PERFECTHASH_UI_ALLOWED_HOSTS` allows extra Vite preview hosts only.
It does not grant access to the local runner.

## Create a table

1. Use **Developer → Build** with the full profile to build the CLI tools.
   From the repository root, a single-configuration build works as follows.

   ```bash
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
   cmake --build build --target PerfectHashCreateExe PerfectHashBulkCreateExe
   ```

2. In **User → Create**, enter `keys/HologramWorld-31016.keys` and keep
   the 32-bit binary default. For Bulk Create, enter the directory `keys`.
   Paths are relative to the repository root. The executable defaults to the selected
   build directory's `bin` or `bin/<config>` folder. Override it for other
   layouts. The runner launches the program directly with an argument array.
   The shell choice controls preview quoting and the default executable.
   Choose the runner’s platform to run locally. You can still copy commands
   for another platform.
3. Choose classic, bipartite or FastRange sizing. Leave **Table elements**
   blank to let the CLI choose a fixed vertex count or supply
   `--TableElements=<V>` via that field. For dense FastRange graphs try
   `XorShiftMultiplyRX` or `MultiplyXorShiftMultiplyRX`. Automatic selects
   `XorShiftMultiplyRX` for 32-bit keys and narrower inputs. It selects
   `MultiplyShiftRX` for 64-bit, inferred or automatic text widths to
   support native 64-bit Chm01 output.
   **Max solve attempts** defaults to `--MaxSolveAttempts=128` and stops
   early on success. Clear it to use the CLI default. Choosing highest
   hardware locality switches to `--FindBestGraph` with `--FixedAttempts=128`
   in place of the first-solution limit. Both Chm01 and Chm02 support
   endpoint objectives. Chm02 requires a CUDA build and GPU.
4. Choose table and source files, binary only, or no table output. Use a
   fresh destination. A failed full-source run can replace existing files.
5. To collect telemetry, set **JSONL output** to a path without whitespace
   such as `results.jsonl` (`--JsonOutput=results.jsonl`). Each run replaces
   the file and writes one JSON object per completed solve, even with
   `--NoFileIo`. Enter `-` for standard output or leave the field blank to
   skip telemetry. A zero exit code can include an unsolved search. Check
   `table_create_result === "S_OK"` in each record before comparing results.

For **FastRange**, choose **Auto** to size the first bank for cache, or
target L1, L2 or L3. For manual sizing, set each bank under **Advanced
options** as a multiple of the key count or a number of elements. Omit
one bank to derive its size. Active presets and custom banks enable skew
by default. Leave these options at their defaults for a fixed vertex count.

For **Create**, enter a comma-separated **Keys subset** in ascending order
to score endpoint reads for selected probes. To load the subset from a file,
enter `@probes.keys` in this field or use `--KeysSubsetFile=probes.keys` in
**Extra arguments**. The CLI reads and validates the file when you run the
command. The GPU sectors then cache lines objective requires a subset.
The solver still builds the whole table.

On Chm01, **CPU tuning** replaces fixed attempts with a maximum and times
shortlisted graphs on the current CPU. The solver needs 32-bit keys after
downsizing. With automatic probe order and no subset, leaving the primary
at its default mixes sorted and random probes. Explicitly selecting the
fewest windowed endpoint cache lines uses sorted probes. Tuning with score
requires this primary and a three-rule shortlist.

For a single `.txt` file, **Automatic** chooses 32 bits unless a value
exceeds 4294967295, then uses 64 bits. Select 8, 16, 32 or 64 bits to
reject text values outside that unsigned range. For text directories,
add `--TextKeys` in **Extra arguments**. Binary **Infer from filename**
uses the entire number before the extension. `K16.keys` selects 16 bits,
while `HologramWorld-31016.keys` falls back to 32 bits.

See [CLI options](../docs/guide/api/cli-flags/index.qmd) for extra arguments. The UI splits these
on whitespace outside single or double quotes and preserves backslashes.
The UI checks for conflicts with the search and layout controls.
If you supply the whole ranked search here, clear **Max solve attempts**
first. For example, use
`--FindBestGraph --BestCoverageType=HighestRank --BestCoverageTargetValue=0.9 --MaxAttempts=4096`.
A target can be unreachable and takes precedence over an improvement
count. The UI requires an independent attempt or time limit for ranked
searches with conditional stops. Fixed attempts allow a target value but
override improvement, tie and solution counts. Use `--MaxAttempts` or
`--MaxSolveTimeInSeconds` to keep those counts effective. Tuning alone
uses the CLI default of 256 attempts.

Check other combinations against the CLI options before running.
The analysis pages offer examples and guidance. They do not upload or
parse local files. Online lookup features such as CompactPilot, checked
lookup, RawDog and LLVM JIT, and CUDA device views have separate
[examples](../examples).

## Developer tests

The Test page runs registered CTest cases in the selected build tree.
Configure with tests enabled and build the relevant targets first. Online
profiles omit the CLI tools. Use separate build directories for different
profiles or **Fresh CMake cache** with CMake 3.24 or newer.

## UI tests

From `ui/`, run the following commands.

```bash
npm test
npm run build
npx playwright install --with-deps chromium --only-shell
npm run test:e2e
```

Playwright starts the runner and Vite on loopback ports 7071 and 4173.
To include the Linux native tests, run
`PERFECTHASH_UI_CLI_DIR=build/bin npm run test:e2e`. This path is
relative to the repository root. CI builds the tools and runs these tests
on UI changes and changes to the CLI, key fixtures and build configuration.
They exercise both executables and check the generated JSONL records.

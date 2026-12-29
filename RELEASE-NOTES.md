# Release Notes

## Agent Instructions

- Update this file in every change set that affects release behavior, build output, packaging, or CI/CD.
- Add new bullets under `## Unreleased` in the most relevant section.
- Keep bullets concise, user-facing, and outcome-focused.
- Do not rewrite or delete historical release sections.
- When cutting a release tag `vX.Y.Z`, copy `Unreleased` entries into a new `## vX.Y.Z - YYYY-MM-DD` section, then reset `Unreleased` to empty templates.
- If a change is not shipped, remove it from `Unreleased` before release.

<!-- The release helper treats flush-left ## headings as release boundaries.
Indent section headings one space to keep them in the generated body. -->

## Unreleased

[**User Guide**](https://perfecthash.trent.me/) · [Quickstart](https://perfecthash.trent.me/quickstart/) · [Live WASM Demo](https://perfecthash.trent.me/demo/) · [Interactive Advisor](https://perfecthash.trent.me/advisor/) · [Benchmarks](https://perfecthash.trent.me/benchmarks/) · [API Reference](https://perfecthash.trent.me/api/) · [Blog](https://perfecthash.trent.me/blog/)

PerfectHash 1.0 turns a static set of keys into an array index. Give it
the entry addresses of the functions in a program, for example, and it
can assign each function its own counter. Keep your existing row order
with **Chm01** on a CPU or **Chm02** on an NVIDIA GPU. If you can arrange
the counters after the build, **CompactPilot** brings the index down to
about **2.65 bits per key** on large sets. Values and exact membership
checks take additional space.

Version 1.0 adds new ways to deploy a table. Generate a standalone
C file for an embedded application, compile a SIMD probe when a program
starts, pass a device view into a CUDA kernel, or build and query a table
in a web browser. The 1.0 front ends start general CHM builds with
`XorShiftMultiplyRX` and `FastRange`. Upgrading an existing application
requires rebuilding its saved tables and native clients.

> **[Read the full PerfectHash 1.0 release article →](https://perfecthash.trent.me/blog/perfecthash-1-0/)**
>
> Work through a four-key graph, see which changes cut solver CPU time
> on 13,637 Windows key sets, and follow the index into a GPU kernel,
> a hardware pipeline and a live profiler.

 ## Highlights

- **Solve structured key sets in fewer attempts.** On the 31,016-key
  HologramWorld set, 26.85% of attempts succeeded with `XorShiftMultiplyRX`
  and symmetric FastRange, up from 0.00299% with `MultiplyShiftRX` and
  classic sizing. Both the hash and the layout changed.
  [Measurements](https://perfecthash.trent.me/user-guide/hash-functions/) ·
  [#143](https://github.com/tpn/perfecthash/pull/143) ·
  [#111](https://github.com/tpn/perfecthash/pull/111)
- **Choose where the two CHM reads land.** Use asymmetric banks to put
  one side of the graph in a smaller cache. Generate the same layout
  for a fixed key set or compile it at runtime.
  [#230](https://github.com/tpn/perfecthash/pull/230) ·
  [#233](https://github.com/tpn/perfecthash/pull/233) ·
  [#236](https://github.com/tpn/perfecthash/pull/236)
- **Index wider keys.** Use full-width 64-bit keys with CompactPilot
  or bring 128-bit IDs to the online API. Check a UUID against the
  original 128 bits even when a projection suffices for indexing.
  [#174](https://github.com/tpn/perfecthash/pull/174) ·
  [#301](https://github.com/tpn/perfecthash/pull/301) ·
  [#375](https://github.com/tpn/perfecthash/pull/375)
- **Keep batch lookups moving.** RawDog generates SIMD probes on x64
  and ARM64. CompactPilot adds hardware AES mapping on supported CPUs,
  and a 32-key lookahead can overlap the pilot loads for one block
  with work on another.
  [#203](https://github.com/tpn/perfecthash/pull/203) ·
  [#336](https://github.com/tpn/perfecthash/pull/336) ·
  [#375](https://github.com/tpn/perfecthash/pull/375)
- **Use the table inside your CUDA kernel.** Build CompactPilot from
  device keys, pass a device view to a join or remapping kernel, or
  specialize the probe by emitting PTX directly.
  [#149](https://github.com/tpn/perfecthash/pull/149) ·
  [#150](https://github.com/tpn/perfecthash/pull/150) ·
  [#225](https://github.com/tpn/perfecthash/pull/225)
- **Match strings, prefixes and integer IDs.** `PhString` verifies
  bytes, `PhPrefix` finds the shortest or longest matching prefix, and
  `PhDict` reopens an integer dictionary from a memory-mapped image.
  [#211](https://github.com/tpn/perfecthash/pull/211) ·
  [#185](https://github.com/tpn/perfecthash/pull/185)
- **Generate code and hardware from fixed inputs.** Start with text
  keys, compile the generated C file with its built-in self-test, or
  evaluate the SystemVerilog, LUT6 and R11 FPGA designs.
  [#215](https://github.com/tpn/perfecthash/pull/215) ·
  [#213](https://github.com/tpn/perfecthash/pull/213) ·
  [#253](https://github.com/tpn/perfecthash/pull/253) ·
  [#256](https://github.com/tpn/perfecthash/pull/256)
- **Find short-lived hot spots.** `ph scope` groups function activity
  into time windows. Inspect the live waterfall, then use `ph bolt` to
  produce function orders or profiles for binary optimization.
  [#326](https://github.com/tpn/perfecthash/pull/326) ·
  [#371](https://github.com/tpn/perfecthash/pull/371) ·
  [#323](https://github.com/tpn/perfecthash/pull/323)

 ## Quick start

[Try the demo](https://perfecthash.trent.me/demo/) with no installation,
or install the Python package into a Python 3.12+ environment.

```sh
python -m pip install tpn-perfecthash
ph --version
```

Imagine a catalog whose product IDs are already in shelf order. We want
to keep prices in the same order, and we need to recognize an unknown ID
at checkout.

```python
from perfecthash import build_table

products = [30, 10, 50, 20, 40]
prices = [299, 450, 195, 810, 625]

with build_table(products, preserve_order=True) as table:
    assert prices[table.index(50)] == 195
    slots = table.lookup_exact_many([20, 99, 10])
    assert slots == [3, 0xFFFFFFFF, 1]
    total = sum(prices[i] for i in slots if i != 0xFFFFFFFF)
    assert total == 1260
```

**Use `index()` only for keys known to be members.** A missing key can
alias another product or yield a slot outside the array. An exact lookup
checks the original key before returning a hit. The Python batch method
returns `0xFFFFFFFF` for a miss. Keep `exact=True`, the default, for
queries from external sources.

If the keys are known at build time, generate the lookup once. With Bash
and a C11 compiler, run the following in an empty directory.

```sh
printf '30\n10\n50\n20\n40\n' > Products.txt
mkdir -p out
ph create "$PWD/Products.txt" "$PWD/out" \
  --hash-function XorShiftMultiplyRX --fast-range --maximum-concurrency 1
table=Products_Chm01_XorShiftMultiplyRX_And
cc -O3 -std=c11 -DCPH_STANDALONE_SELFTEST "out/$table/${table}_Unity.c" -o check
./check
```

The self-test prints `All keys verified.` The file loader sorts these
IDs, so the generated table gives `10` slot zero. The Python example
asked for input order and gave `30` slot zero. Reorder any parallel
payload array to match the table that will read it.

For a different workload, run `ph advise --list-presets`. Try
`ph advise --preset gpu-columnar-join` to see an example with exact
membership on a GPU. The [advisor](https://perfecthash.trent.me/advisor/)
also estimates memory for a proposed configuration.

 ## Install

Choose the package that supplies your interface. These are the 1.0
installation commands. Check the [published releases](https://github.com/tpn/perfecthash/releases)
and the target registry before relying on an unpinned version.

| Interface | Command | What you get |
| --- | --- | --- |
| Command line | `uv tool install tpn-perfecthash` | `ph` in an isolated environment |
| Single invocation | `uvx tpn-perfecthash advise --list-presets` | The 1.0 CLI without a persistent tool install |
| Python | `pip install tpn-perfecthash` | `import perfecthash` and `ph` in the active environment |
| Conda on Linux x86-64 | `mamba install -c perfecthash -c conda-forge perfecthash` | Matched Python and native packages |
| JavaScript | `npm install perfecthash` | WebAssembly SDK and SIMD128 code generation |
| Rust | `cargo add perfecthash` | Safe bindings backed by `perfecthash-sys` |

The Python wheels target Linux x86-64 and ARM64 (manylinux 2.28),
macOS 14+ on Intel and Apple Silicon, and Windows x64. The Rust bindings
build native code by default and need a C/C++ toolchain and CMake.
For a CUDA build, follow the [build profiles](https://perfecthash.trent.me/install/#sec-install-profiles)
and verify the CUDA backend on the target GPU.

### Standalone native tools and SDK

On Linux or macOS, use Bash.

```sh
curl -fsSL https://perfecthash.trent.me/install.sh | bash
```

On Windows, use PowerShell.

```powershell
irm https://perfecthash.trent.me/install.ps1 | iex
```

The [Bash](https://perfecthash.trent.me/install.sh) and
[PowerShell](https://perfecthash.trent.me/install.ps1) scripts follow
the latest stable GitHub release. They verify the `full` archive against
its SHA-256 sidecar before extracting it. Set `PERFECTHASH_VERSION` to
an exact version such as `1.0.0rc0` to test a published candidate.
The scripts keep each SDK in its own directory so that its binaries
can find the matching libraries.

Add `~/.local/bin` or `%LOCALAPPDATA%\PerfectHash\bin` to your path for
`PerfectHashCreate`, `PerfectHashBulkCreate`, `PerfectHashLut6` and
`PerfectHashR11`. Install `tpn-perfecthash` separately for the Python
`ph` commands and Scope Studio. The
[installation guide](https://perfecthash.trent.me/install/#sec-install-native)
includes download-and-inspect instructions, alternate directories and
uninstall commands.

### CMake

Set `CMAKE_PREFIX_PATH` to the installed version directory, for example
`~/.local/share/perfecthash/1.0.0` on Linux. A project that builds its
own tables at startup can request just the online core.

```cmake
find_package(PerfectHash CONFIG REQUIRED COMPONENTS OnlineCore)
add_executable(lookup main.c)
target_link_libraries(lookup PRIVATE PerfectHash::PerfectHashOnlineCore)
```

Use the [quickstart program](https://perfecthash.trent.me/quickstart/)
as `main.c`. Keep the full SDK directory intact when relocating it.

 ## Upgrading from 0.74.0

- PerfectHash licenses new releases and generated lookup code under
  [Apache-2.0](https://github.com/tpn/perfecthash/blob/main/LICENSE).
  Earlier releases keep their original terms. See the
  [third-party notices](https://github.com/tpn/perfecthash/blob/main/THIRD-PARTY-NOTICES.md)
  for bundled libraries and assets.

**Keep the original keys and regenerate your tables.** Install 1.0 in
a separate prefix, rebuild clients and check both a hit and a miss before
switching readers. Keep the previous table and runtime together if you
need to roll back.

### Rebuild tables and consumers

1. **Select a hash by name.** The supported CHM roster is
   `MultiplyShiftR`, `MultiplyShiftRX`, `Mulshrolate2RX`, `Mulshrolate4RX`,
   `XorShiftMultiplyRX` and `MultiplyXorShiftMultiplyRX`. Numeric IDs
   changed. Update serialized settings and use the enum from the interface
   you call. The offline and online enumerations have different bases.
   [#141](https://github.com/tpn/perfecthash/pull/141)
2. **Replace legacy `.pht1` files.** The extension stays the same.
   The V2 format (PHT2) changes the magic in the `:Info` metadata.
   The loader recognizes the legacy header and returns
   `PH_E_INVALID_HASH_FUNCTION_ID` to prevent old IDs from selecting
   different routines. Rebuild from keys. Copy the metadata with the
   table, including the alternate data stream on NTFS. Verify that your
   transfer or archive tool preserves it.
3. **Check OnlineJit Hash ABI v3.** Recompile native applications and
   regenerate code against matching headers and libraries. If you load
   the library dynamically, compare `PhOnlineJitGetHashAbiVersion()`
   with `PH_ONLINE_JIT_HASH_ABI_VERSION` before interpreting IDs.
   The hash ABI, file format and SDK version number serve different
   purposes. See the [OnlineJit API](https://perfecthash.trent.me/api/c-online-jit/).
4. **Use `And` for the native mask argument.** The `Modulus` mask has
   been retired. `And` keeps ID 2. FastRange uses multiply-high reduction
   for the two vertex banks and still takes `And` in that argument.
   [#205](https://github.com/tpn/perfecthash/pull/205) ·
   [#248](https://github.com/tpn/perfecthash/pull/248)

### Update solver settings

CHM construction is **fixed-size**. Remove the old `TableResize` options
from scripts. Pick the dimensions up front and set a search budget with
`--max-solve-attempts` in `ph create`, `--MaxSolveAttempts` in the native
CLI or `PhOnlineJitSetMaxSolveAttempts` in C. A retry can use another
hash or layout. Inspect the number of attempts and success status before
using any output.
[#251](https://github.com/tpn/perfecthash/pull/251) ·
[#252](https://github.com/tpn/perfecthash/pull/252)

An offline search that exhausts its attempt budget reports
`PH_I_MAXIMUM_SOLVE_ATTEMPTS_REACHED` (`0x60040082`). In a native
caller, a check for negative HRESULTs alone misses this informational
status. Online creation reports an error (`0xE0040082`) because it has
no usable table to return.

For general CHM tables, the Python API, `ph create`, `ph bulk-create`
and the Rust builder now start with `XorShiftMultiplyRX` + `FastRange`.
Two banks accommodate a literal zero key and avoid rounding the entire
graph up to the next power of two. To reproduce an earlier experiment,
specify the hash and layout explicitly and record the resolved choices.

| Configuration | What to check |
| --- | --- |
| Classic power-of-two graph | Use `--no-fast-range` or Python `fast_range=False`. The C API retains classic sizing for `Flags == 0`. |
| Equal power-of-two banks | Request bipartite mode and leave FastRange off. |
| CompactPilot | Omit CHM hash and bank options. Populate values by computed slot. |
| LLVM JIT | Use classic CHM on supported keys. |
| Offline 8-byte or auto-width text input | The CLI defaults to `MultiplyShiftRX` to handle possible wide keys. For 32-bit text input, pass `--key-size-bytes 4` to get `XorShiftMultiplyRX`. |
| Offline native 64-bit CHM | Use `MultiplyShiftR` or `MultiplyShiftRX` with `Chm01`. Generate C for this path. |
| Fixed first-seed contraction | Use `MultiplyShiftRX` with classic sizing. |
| Key delta prefilter | Select `MultiplyShiftR` or `MultiplyShiftRX`. |

With `ph create`, add `--emit-c-argv` to inspect the translated arguments.
Check [hash selection](https://perfecthash.trent.me/user-guide/hash-functions/)
against your own data. For example, on the 283,263-key `msedge` input,
`XorShiftMultiplyRX` solved 58.10% of attempts with classic sizing and
25.25% with symmetric FastRange. A smaller index can take more attempts.

### Check inputs and outputs

- Pass the key width explicitly for binary inputs. With filename
  inference, the entire trailing number matters. `Ids1-64.keys` ends
  in a width of 64, while `Ids164.keys` falls back to 32. Reject partial
  records before sending a file to the loader.
- Use aligned, contiguous, native-endian unsigned buffers of the right
  width for Python batch operations. A separate writable `uint32` output
  buffer can be reused across calls. Plain iterables of Python integers
  also work. [#207](https://github.com/tpn/perfecthash/pull/207)
- If you set `exact=False` for a 32- or 64-bit Python table, keep
  arbitrary queries out of that path. With verification enabled, budget
  another 8 bytes per 32-bit key or 16 bytes per 64-bit key.
- Keep a slot-to-row mapping when external row numbers must survive a
  CompactPilot rebuild. For projected keys, compare the original full
  key on a candidate hit. A projection can be unique across members
  and still admit an unrelated key with the same projected bits.

### API Stability Tiers

- **Core 1.x** covers the documented public C API and ABI and Python
  table API. Backward-compatible fixes go into patch releases. New
  functionality goes into minor releases.
- **Rust 0.1** evolves separately. The `perfecthash` and `perfecthash-sys`
  crates target the 1.0 SDK with their own version numbers.
  [#214](https://github.com/tpn/perfecthash/pull/214)
- **Internal tools** such as `FunctionHook`, `PhTelemetry` and
  `PerfectHashAlgebraic` follow their consumers. Build them together
  from the same source revision.

See [Testing and Release](https://perfecthash.trent.me/developer-guide/testing-and-release/#sec-testing-stability)
for the branch and compatibility policy.

 ## What changed

| Subsystem | Capabilities in 1.0 |
| --- | --- |
| [Integer keys](https://perfecthash.trent.me/user-guide/key-widths/) | Generated C keeps 8- and 16-bit inputs. Use 32- and 64-bit integer paths or the online 128-bit API for UUIDs and IPv6 addresses. |
| [Offline generation](https://perfecthash.trent.me/user-guide/offline-codegen/) | Generate C, C++17, Rust, Python, CUDA and SystemVerilog for supported tables. Use binary-only output to skip source and project files. |
| [Runtime](https://perfecthash.trent.me/user-guide/online-jit/) | RawDog specializes CPU code for a table and instruction set, including AVX-512, VAES, NEON and opt-in SVE2 paths. LLVM remains available for classic CHM. |
| [CUDA](https://perfecthash.trent.me/user-guide/cuda-gpu/) | Solve Chm02 on the GPU, build CompactPilot from device memory and use views or generated code to probe inside a kernel. |
| [Dictionaries](https://perfecthash.trent.me/api/c-dict-and-string/) | Use exact integer rows from a persistent image, compare byte strings or match a prefix without copying a substring. |
| [WebAssembly](https://perfecthash.trent.me/api/wasm/) | Build in the browser, compile scalar or SIMD128 lookup modules and exchange `.phwasm1` bundles with `ph wasm pack`. |
| [Profiling](https://perfecthash.trent.me/user-guide/scope-and-bolt/) | Capture activity over time, inspect Windows x64, ARM64 and ARM64EC targets and generate layout inputs for LLVM BOLT. |

 ## Known limitations

- **Changing key sets require a rebuild.** For frequent inserts and
  deletes, see [when to use PerfectHash](https://perfecthash.trent.me/user-guide/when-to-use/)
  before replacing a mutable map.
- **Key widths and outputs vary by backend.** Native 64-bit offline CHM
  produces compiled C. The runtime cannot reload those tables. CPU AES
  options do not transfer to CUDA or WebAssembly.
- **Runtime compilation depends on platform policy.** Check executable
  memory permissions for native JITs. Use generated C when the target
  environment prohibits runtime code generation.
- **GPU features require a compatible build, driver and hardware.**
  Verify that the installed SDK includes the CUDA targets you use.
  Measure host-to-device transfers separately when comparing a GPU
  kernel with an in-process CPU lookup.

[Full comparison since v0.74.0 on main](https://github.com/tpn/perfecthash/compare/v0.74.0...main)

## v0.72.2 - 2026-03-08

### Added
- No new additions.

### Changed
- No changes.

### Fixed
- Tag-triggered Linux conda packaging now installs and resolves NASM reliably on GitHub runners by provisioning `nasm` in the workflow environment and preferring PATH-based NASM discovery before BUILD_PREFIX fallback.

### Docs
- No documentation-only updates.

## v0.72.1 - 2026-03-08

### Added
- No new additions.

### Changed
- No changes.

### Fixed
- Improved tag-triggered conda packaging NASM discovery by allowing the recipe build to prefer a BUILD_PREFIX-provided assembler when available.

### Docs
- No documentation-only updates.

## v0.72.0 - 2026-03-07

### Added
- Repo-local release-engineering and conda-packaging skills now capture the maintainer workflows used to cut releases, validate conda packages, and publish org-channel artifacts.

### Changed
- Installed public headers now live under `include/PerfectHash/`, and public consumers use `<PerfectHash/...>` include paths instead of polluting the flat include directory.
- Conda packaging now propagates the package version into CMake/binaries via `PERFECTHASH_VERSION_OVERRIDE`, so org-channel builds report the shipped version instead of the latest git tag.

### Fixed
- Windows RawDog MASM header generation now resolves the new public include root correctly after the header-layout refactor.
- Conda profile variants now declare solver-level mutual exclusion, preventing co-install of conflicting profile packages.

### Docs
- Added `docs/packaging.md` and refreshed release/CI notes to reflect the current conda workflow, org-channel publishing, and release-versioning policy.

## v0.70.7 - 2026-02-28

### Added
- No new additions.

### Changed
- Dependency-mode defaults now disable `PERFECTHASH_BUILD_EXES` and `PERFECTHASH_ENABLE_TESTS` when PerfectHash is consumed as a subproject.

### Fixed
- FetchContent consumer `ALL` builds now avoid multi-target RawDog header generation races for `online-rawdog-llvm` and `full` profiles.

### Docs
- Release engineering ledgers now include the full FetchContent profile-matrix validation and `v0.70.7` release verification trail.

## v0.70.6 - 2026-02-28

### Added
- No new additions.

### Changed
- Conda recipe now relies on canonical `build.sh` behavior without duplicate `build.script` declaration.
- Conda recipe build requirements now include `nasm` for Linux/macOS assembly builds.

### Fixed
- Windows release packaging now uses strict error handling and consistent stage/package naming so `.zip` artifacts are generated reliably.

### Docs
- Updated release engineering ledgers with post-release validation outcomes and run references.

## v0.70.5 - 2026-02-28

### Added
- Tag-derived CMake version resolution with optional explicit override for release automation.
- CMake package export/config support for downstream `find_package(PerfectHash CONFIG REQUIRED)` usage.
- Build profiles: `full`, `online-rawdog`, and `online-rawdog-llvm`.
- New consumer example at `examples/cmake-fetchcontent-consumer` covering FetchContent and installed-package flows.
- Auto-generated release note script (`ci/generate-release-notes.sh`) for commit summaries since prior tag.
- New tag-cut helper `ci/cut-release.sh` with preflight checks and optional tag push.

### Changed
- Release scripts now resolve version from git tags before file-based fallbacks.
- Release scripts and GitHub release workflow now support profile-aware builds and profile-tagged artifact names.
- Release workflow now generates release body content from repository history plus curated notes.
- Release docs now direct maintainers to use `ci/cut-release.sh` for cutting tags.

### Fixed
- Installed CMake package now exports only profile-relevant targets, enabling slim-profile install + consume flows.
- Slim-profile FetchContent consumers no longer pull unnecessary ALL-target build edges that caused RawDog object race failures.

### Docs
- Release engineering ledgers added under `agents/RELEASE-ENGINEERING-*`.
- Removed references to the legacy manual version-bump flow.

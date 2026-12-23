# Static byte strings and prefix matching

The PerfectHash SDK installs PhString and PhPrefix in every build
profile. The example links the SDK's static PhString library. Table
construction runs on the CPU and needs no GPU.

For a small application, try the [phone prefix example](../phone-prefix-perfecthash/README.md).
It maps a longest match back to a routing rule and includes an optional
[libphonenumber comparison](https://trent.me/posts/libphonenumber-perfecthash/).
The [WordPiece study](https://trent.me/posts/wordpiece-perfecthash/)
shows how often a tokenizer can skip prefix search entirely.

From the repository root, build and install the SDK, then run the example
tests. Python 3.8 or newer enables the query generator and driver tests.
The C and C++ lookup tests run in the SDK build with testing enabled.

```sh
cmake -S . -B build-online -DCMAKE_BUILD_TYPE=Release \
    -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit -DBUILD_TESTING=ON
cmake --build build-online --config Release
ctest --test-dir build-online -C Release -R phstring --output-on-failure
cmake --install build-online --config Release --prefix "$PWD/sdk"
cmake -S examples/string-prefix-perfecthash -B build-strings \
    -DCMAKE_PREFIX_PATH="$PWD/sdk" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CONFIGURATION_TYPES=Release
cmake --build build-strings --config Release
ctest --test-dir build-strings -C Release --output-on-failure
```

## Consume the installed library

Use the same SDK for headers, archives and the online core shared library.
PhString installs a separate archive for each configuration. Outside
MSVC, the archive stays in `<libdir>/PhString/<config>/`, for example
`lib/PhString/Release/libPhString.a` with the default Release build.
Use that directory when linking the archive manually. Match the
C++ standard library ABI in the archive and client, including iterator
debug settings such as `_GLIBCXX_DEBUG`. On MSVC, also match the runtime
and install each configuration you consume. For a Release-only installation
with a multi-config generator, configure the consumer with
`-DCMAKE_CONFIGURATION_TYPES=Release`.

Enable C++ for linking even if the entry point is C. For example, to
build an application in `main.c` use

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_app LANGUAGES C CXX)
find_package(PerfectHash CONFIG REQUIRED)
add_executable(my_app main.c)
target_link_libraries(my_app PRIVATE PerfectHash::PhString)
```

The compatibility target `PhString::PhString` refers to the same library.
See [the C tests](../../tests/PhString/TestC.c) for the C interface, or
use the C++17 owner.

```cpp
#include <PerfectHash/PhString.hpp>

perfect_hash::PhString routes({"/v1", "/v1/items"});
auto exact = routes.Find("/v1");                 // 0
auto longest = routes.Longest("/v1/items/7");    // 1
auto shortest = routes.Shortest("/v1/items/7");  // 0

std::string_view queries[] = {"/v1/items/7", "/v1", "/missing"};
uint32_t results[3];
routes.LongestBatch(queries, 3, results);        // 1, 0, UINT32_MAX
```

The batch methods `FindBatch`, `LongestBatch` and `ShortestBatch` write
one result per query in input order. The C equivalents are
`PhStringFindBatch`, `PhPrefixLongestBatch` and `PhPrefixShortestBatch`.
They accept a table, a `PH_STRING_VIEW` array, a query count, and a
separate output array. Each query uses the same lookup as a single call.

The owner copies unique byte strings, including embedded zeros. An empty
key matches every prefix query. A miss returns `UINT32_MAX`. Duplicate
keys, more than INT32_MAX keys, more than UINT32_MAX bytes, oversized
graphs, SDK or allocation failures throw in C++ and return NULL from the
C constructor. Finish all reads before destruction.

Each populated length selects up to eight offsets from its first and last
128 bytes by minimizing remaining equal pairs on up to 512 samples. A
shared XorShiftMultiplyRX graph indexes distinct 32-bit projections. A sorted
range resolves projection aliases. On Unix the online solver builds the
graph on the calling thread. If the bounded graph search exhausts its
budget, lookup binary-searches the sorted codes. Every candidate
needs exact verification. A hit can read the entire key. The benchmark
requires a solved graph and exits before running controls if the search
budget is exhausted.

The compiler target selects scalar, AVX2, AVX-512F, NEON or SVE2 at build
time. Target only instructions available on the machine running the binary.

Prefix search checks short terminals first. The empty key has its own ID.
A direct first-byte table holds one-byte IDs and bounds a sorted search
for a second byte. Shortest match can stop here. Longest match keeps the
best short ID in case no longer key matches.

For lengths of three or more, a bitmap column maps the first three bytes
to a mask of possible lengths. Up to seven more columns intersect pairs
at offsets (3, 4), (7, 8), through (27, 28). The columns occupy at most
16 KiB. A key too short for a pair sets its bit in every bucket of that
column. A query never reads a pair beyond its end. Hash collisions can
keep extra lengths alive. Only exact verification can accept a long key.

A 256-byte table counts how many long lengths fit each query through
255 bytes. Larger queries can use binary search after filtering.
An empty mask skips the graph. With up to 64 eligible long lengths,
sparse masks visit candidates in match order. Bits are shared modulo 64.
If more than 64 long lengths fit the query, a nonempty mask triggers the
full eligible scan. This scan and the
dense case can use SIMD. `LongestScalar` shares the filter and omits the
parallel length scan.

On Windows the example stages the online core DLL next to the executable.
Native x86-64 SDK builds also test AVX2 and AVX-512F when configure-time
probes succeed. To select AVX2 lookup even on an AVX-512 host, configure
the SDK with GCC or Clang and pass `-DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF`
and `-DCMAKE_CXX_FLAGS="-mavx2 -mno-avx512f"`.

A selection that fits entirely in one valid 16-byte window can use a byte shuffle.
All other selections read individual bytes. For groups larger than the
sample, tied columns favor the ends. Even a constant byte there can
reject a miss that mutates a shared prefix. This can also prevent a
single-window shuffle on long hits.

## Reproduce a comparison

From this example directory, supply unique printable ASCII keys, one per
line. The query generator accepts an output directory that does not yet
exist. Use a trusted path whose ancestors other users cannot replace.
On POSIX, the nearest existing parent must belong to you or root. If it is
group or world writable it must have the sticky bit set. Use a private
directory when sharing a workspace. The mode check cannot detect every
access policy or guarantee a stable path. New POSIX directories are
private, including intermediate directories.

The generator stages both files in a temporary sibling directory, then
publishes the whole directory with an exclusive rename. Use Windows,
Linux with `renameat2`, or macOS with `renamex_np` and a filesystem
supporting the operation. The generator fails if it cannot publish
without replacing an existing destination. POSIX output directories
use owner-only permissions because the files contain the original keys.

Use stable, ordinary files for both drivers. Each reader checks for
I/O errors and compares the bytes read with the size reported by the
opened regular file. Virtual files such as procfs entries can report
a different size. Copy their contents to ordinary files first.

The default stream contains 40,000 queries with exactly 95% misses.
Larger streams use shuffled blocks of up to 40,000 queries with the
same requested ratio per block. Use `--miss 0` for hits. Each negative
mutates the first, last or a random byte. Exact queries use dictionary
membership. Prefix queries append `/payload` and check misses against
sorted, disjoint shortest prefixes. Endpoint mutations can favor
selections biased toward the ends. The mix is not uniform over offsets.
A separate scan of eligible lengths determines the longest match on
hits and checks the first random miss and any fallback. If 1,000 key draws
fail to produce a miss, the generator samples up to 1,000 more
mutations including space. Retries on the same key count as part of
that draw. It pools up to 32 verified misses,
reports the pool size and draws subsequent misses from it. A small
pool can skew timings. Exact keys contribute lexical gaps from up to
eight unsaturated lengths. The pool excludes queries longer than
twice the shortest pooled miss.

The generator checks reachable one- and two-byte edits, including
the prefix suffix when applicable. It excludes those lengths if no
edit can miss. For longer keys only a fully populated length is
excluded up front. The fallback sampler cycles through lengths under
its size limit. If a length covers at least
half its alphabet or rejects 32 consecutive mutations, it switches on
additional retries at that length. One-byte prefixes covering half
the alphabet trigger retries at all lengths. The retry samples verified
short misses directly. For longer keys it tries a space before redrawing. Exact lookup can reuse a
lexical gap and prefix lookup can try both endpoints. These streams
preserve the requested miss ratio but do not guarantee a distribution
over lengths or a minimum number of distinct negative queries.

The prefix generator samples up to 32 endpoint
mutations of the shortest prefixes to establish feasibility. If that
fails or it needs a reusable miss, it tries up to 32 more mutations
among the shortest keys. It can then search ranges of sorted terminals
for a missing edge or a query ending inside a terminal. It favors
short queries without guaranteeing a minimum length. Impossible miss streams fail before
the output directory is created. The benchmark reads all keys, queries
and outputs into memory. Size the stream for available memory before
using large counts or long keys.

```sh
work=$(mktemp -d ./ph-inputs.XXXXXXXX) || exit 1
printf '%s\n' /v1 /v1/items /v2/items > "$work/routes.txt"
python3 queries.py "$work/routes.txt" "$work/stream" longest --expand 4096
```

### Verify the workload

The drivers accept a complete final row with or without a trailing
newline. Use LF or CRLF and printable ASCII. A bare carriage return is
invalid. Both drivers check the expected IDs in the rows supplied. An earlier
truncation at a row boundary or a shorter query with the same expected ID
can pass that check. The CSV checksum sums IDs and cannot identify the
input bytes.

For comparisons across builds or hosts, save digests immediately after
generation. On Linux with GNU coreutils, run the first command once,
then run the second before and after each comparison. Keep the digest
file with the original results and transfer it alongside the inputs.
Discard a run if verification fails.

```sh
(cd "$work" && sha256sum stream/keys.txt stream/queries.tsv > workload.sha256)
(cd "$work" && sha256sum --check workload.sha256)
```

Set `work` to the copy you want to check. The recorded names are relative
to that directory. Repeat the check after timing.

On macOS use `shasum -a 256` and `shasum -a 256 -c` respectively.
On Windows compare both `Get-FileHash -Algorithm SHA256` results
with the saved values.

### Run the comparison

```sh
../../build-strings/string-bench \
    "$work/stream/keys.txt" "$work/stream/queries.tsv" longest \
    > "$work/timings.csv" 2> "$work/offsets.csv"
```

With a multi-config generator use `../../build-strings/Release/string-bench`
(`string-bench.exe` on Windows). Use the same mode in both commands.
`--expand N` reads up to N input keys and appends numbered suffixes,
cycling through the input if necessary. With `--length L` the generator
validates one complete nonempty placeholder record without keeping
its bytes. Supply a short, newline-terminated record. Only the generated
keys consume the 32-bit arena. They have L bytes and end in six decimal
digits. Either series supports up to one million keys.

- Exact lookup optionally compares Abseil's flat hash map of string
  views. Configure with `-DPH_STRING_ABSL=ON` and an Abseil CMake package.
  Storage includes the backing string, which is already loaded at setup.
- With gperf 3.1 and Frozen installed, `-DPH_STRING_NTFS=ON` also compares
  the original 16 NTFS names in the order in `controls/ntfs.gperf`.
  Obtain the key file with
  `awk -F, '/^%%/{n++;next} n==1{print $1}' controls/ntfs.gperf > ntfs.txt`.
  Generated tables have zero runtime setup. This excludes generation
  and compilation. Static data sizes estimate the gperf 3.1 arrays and
  Frozen object plus string literals.
- Longest prefix includes an iterative compressed radix control
  and a scalar PhPrefix control. It keeps the same short terminals,
  bitmap filter and byte extraction, disabling the parallel length scan.
- Optional Rust controls use PtrHash with GxHash, unremapped slots and
  original byte verification, anchored leftmost-longest Aho-Corasick
  and an ASCII ZeroTrie cursor. Build on a host with AES support.

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --locked --release \
    --manifest-path controls/Cargo.toml
RUSTFLAGS="-C target-cpu=native" cargo build --locked --release \
    --manifest-path controls/Cargo.toml
RAYON_NUM_THREADS=1 controls/target/release/ph-string-controls \
    "$work/stream/keys.txt" "$work/stream/queries.tsv" longest > "$work/controls.csv"
```

The TSV has an unsigned expected ID, a tab and the query. Both drivers
compare every output outside timing, drop two warmups and emit seven
headerless CSV rows per method. Columns are method, runtime setup ns,
resident bytes, repetition, pass ns, user CPU cycles and ID checksum.
Cycle counts are blank without an available Linux hardware counter.
Resident bytes estimate the index, verification storage and ID payload.
They exclude allocator overhead, code, input parsing, query and result
buffers. The C++ driver releases the graph and its arena before building
a control. The Rust driver likewise measures one index at a time.
Rust validates input sizes and uniqueness before setup and drops the
temporary sorted views. Each control still builds its own index and
verification data in the timed setup. The PhString constructor also
checks for duplicates as part of building its sorted candidate ranges.
Setup may use temporary graph and export buffers that are not resident
after construction. Aho-Corasick uses its library estimate. The C++ driver writes
key length, population and selected offset to standard error on success.

For setup A and median pass p, compare A + Kp with each control at
positive integer K. If the candidate saves time per pass, its first
strict win is max(1, floor((A - A_control) / (p_control - p)) + 1).
Equal pass costs require cheaper setup. A slower pass cannot give a
sustained win. Setup is a single observation per invocation, so repeat
the entire process to study its variation.

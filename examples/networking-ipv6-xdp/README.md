# Offline IPv6 longest-prefix match and XDP experiments

Build the standalone scalar reference with CMake 3.20+, C++17 and Python
3.8+ for the extraction and rule generator tests. CTest uses synthetic
data only by default. Use private scratch space under your control.
The extractor and emitter need hard links. The rule generator needs
exclusive directory rename as described below. Use a filesystem that
supports both for the Python temporary directory and the test build.
On POSIX the writers require a handle to the actual output parent to
prevent publication into a replacement directory. If Python provides
neither `O_SEARCH` nor `O_PATH`, the parent must also grant read access.
On Linux, if a default ACL denies both owner read and the ability to
create files, the extractor and rule generator require
`/proc/self/fd` to repair the scratch directory. A restrictive umask
alone needs no such repair. When a required mode change clears an
inherited setgid bit these tools stop before publishing any files.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Replay a public snapshot

Run from this directory on a Unix-like host with a single-config build.
Use fresh output paths. Each binary fixture is published with a hard
link after the writer closes it. Choose a filesystem that supports hard
links. An interrupted writer can leave a hidden staging directory.
Both generators can leave a private `.discard-*` directory if cleanup
is interrupted. Keep scratch locations private until the writer exits.
The two collectors below are separate views.

```sh
(
set -e
archive=https://archive.routeviews.org
rib=bgpdata/2025.12/RIBS/rib.20251201.0000.bz2
curl -fSL "$archive/route-views6/$rib" -o build/v6.bz2
curl -fSL "$archive/$rib" -o build/v4.bz2
if command -v sha256sum >/dev/null; then
    (cd build && sha256sum -c ../rib.sha256)
else
    (cd build && shasum -a 256 -c ../rib.sha256)
fi
python3 extract_rib.py 6 build/v6.bz2 build/v6.bin >build/v6.csv
python3 extract_rib.py 4 build/v4.bz2 build/v4.bin >build/v4.csv
build/route-check 6 build/v6.bin
build/route-check 4 build/v4.bin
)
```

The extractor reads [TABLE_DUMP_V2](https://www.rfc-editor.org/rfc/rfc6396#section-4.3)
unicast records, ignores empty entries, clears host bits and deduplicates
networks across peers. It checks entry sizes but does not parse path
attributes, select best paths or infer traffic from announcement counts.
Each sorted binary record holds a length byte followed by 4 or 16 network
bytes in big-endian order. Supply the matching address family when reading
this headerless file. The one-based record number is the synthetic payload.

The CSV suggests up to 16 lanes by frequency among lengths through /64,
breaking ties by shorter length. The scalar simulation looks up full masked
addresses per length. Even after a common match it checks all potentially
longer lengths in the other tier. A binary radix trie independently checks
both endpoints of every network and 4,096 pseudorandom addresses. Both
collectors include /0, so use synthetic fixtures for genuine misses.
The same probes also check a multibit trie with an 8-bit root and
4-bit strides. IPv4 adds a DIR-24-8 reference with a 64 MiB root and
256-entry extension tables. These two indexes require canonical networks
in nondecreasing prefix length and fewer than 2^31 routes. They reserve
the high bit of each 32-bit entry for child references. The byte counts
include vector capacities and the index objects, excluding the input,
test oracles and allocator overhead. The default run only checks correctness.

| Snapshot at 2025-12-01 00:00 UTC | Unique networks | Lengths | Top 16 through /64 | Longer than /64 |
|---|---:|---:|---:|---:|
| RouteViews v6 | 245,009 | 52 | 239,768 | 21 |
| RouteViews v4 (route-views2) | 1,076,659 | 26 | 1,076,021 | 0 |

## Build the online SDK

Build the SDK from this checkout with a C and C++ toolchain, Ninja and
NASM on x86-64. Run from this example directory.

```sh
(
set -e
cmake -S ../.. -B build/ph -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit \
  -DPERFECTHASH_ENABLE_INSTALL=ON -DPERFECTHASH_ENABLE_TESTS=OFF \
  -DPERFECTHASH_BUILD_EXES=OFF -DCMAKE_INSTALL_PREFIX="$PWD/build/ph-sdk"
cmake --build build/ph --target install
)
```

## Compare SIMD and scalar prefix probes

PhPrefix does not require uBPF. These commands assume the online SDK
from the previous section is installed in `build/ph-sdk`, the snapshot
files above are present, and the executing CPU supports AVX-512F.

```sh
cmake -S . -B build/prefix -DCMAKE_BUILD_TYPE=Release \
  -DNETWORKING_TEST_PHPREFIX=ON -DCMAKE_PREFIX_PATH="$PWD/build/ph-sdk" \
  -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_FLAGS=-mavx512f
cmake --build build/prefix
ctest --test-dir build/prefix --output-on-failure
build/prefix/route-check 6 build/v6.bin
build/prefix/route-check 4 build/v4.bin
```

The option compiles [PhString.cpp](../string-prefix-perfecthash/src/PhString.cpp)
directly into `route-check`. It can be combined with `NETWORKING_TEST_XDP`.
Instruction selection is compile-time. For AVX2 use `-mavx2` instead.
Omit the x86 flag on ARM64 and for a baseline compiler target.

PhPrefix matches byte strings. To retain partial octets, the encoder
emits one byte at every populated bit length and every octet boundary.
For example, with only /13 and /24 routes, the query 192.43.2.1 begins
with 192, 40 (the high five bits of 43), 43 and 2. Each stored string
stops at its own prefix boundary. All preceding octets are represented,
including those without a route boundary. The empty string represents /0.
The encoder preserves embedded zeros and needs at most 128 bytes per query.

A single PhPrefix index covers every length independently of the two-tier
reference. The test checks each exact route ordinal with `Find`, then
compares `Longest` and `LongestScalar` with the radix result on every
probe. Both paths check short keys and use PhPrefix's bitmap to rule
out lengths. With at most 64 eligible lengths beyond the short keys,
a sparse bitmap selects individual probes. Above 64, lengths share
bits and even a sparse nonempty bitmap can lead to vector probes.
With `index=CHM`, `Longest` can check groups of 16 lengths on AVX-512F
or 8 on AVX2, NEON or SVE2. It checks the tail one length at a time.
`LongestScalar` and the sorted fallback (`index=sorted`) use scalar
probes throughout. The byte count includes the encoder, root filter,
index, encoded verification keys and original ordinals. It excludes
temporary construction buffers.

Building with a SIMD target does not guarantee a vector probe. With the
root filter from #185, Clang source coverage showed that the synthetic
boundary test reached the vector candidate loop on AVX-512F and AVX2.
Neither of the two snapshots above entered that loop on those builds.
Use these replays for correctness checks.

## Exact host and flow lookups

Build the online SDK above first. Run the following commands from this
example directory.

```sh
cmake -S . -B build/lookup -DCMAKE_BUILD_TYPE=Release \
  -DNETWORKING_TEST_WIDE=ON -DNETWORKING_TEST_PHPREFIX=ON \
  -DCMAKE_PREFIX_PATH="$PWD/build/ph-sdk"
cmake --build build/lookup
ctest --test-dir build/lookup --output-on-failure
python3 make_flows.py build/rules --count 5000000
export PERFECT_HASH_PILOT_CUDA=0
build/lookup/wide-check host128 build/rules/host128.bin
build/lookup/wide-check flow104 build/rules/flows.bin
build/lookup/wide-check flow128 build/rules/flow128.bin
```

The CPU benchmark rejects `PERFECT_HASH_PILOT_CUDA=1` so a CUDA-enabled
SDK cannot silently include GPU construction in a CPU setup time.
CTest sets this variable to `0` for the wide-key and XDP tests.

Use a new destination under a private directory. The single-threaded
generator closes all four files before publishing the directory with an
exclusive rename. This requires Windows rename semantics, Linux
`renameat2` with `RENAME_NOREPLACE` or macOS `renameatx_np` with
`RENAME_EXCL`, including support in the C library and filesystem.
On Windows the writers hold a directory handle that prevents renaming
the scratch directory until close. The generator publishes the set by
renaming that handle without replacing an existing destination. Use
ordinary Windows filenames without reserved names, trailing spaces
or trailing periods. Windows rule sets inherit parent permissions.
For extracted routes on Windows, the extractor sets a protected
discretionary access control list on the staging directory. Its files
inherit access for the owner, administrators and System. Publication
by hard link retains those permissions. To share with another account,
copy the completed fixture with the appropriate access controls.

On POSIX an extracted file keeps its creation permissions (mode
0666 filtered by the umask or inherited ACL) when linked. With umask
022 and no default ACL that means 0644. Keep the output directory
private if access must be restricted.

On POSIX the rule writer stages the set inside a private `.fixture-*`
directory. It claims the completed set under a fresh name and checks
its identity before publishing. Give the writer exclusive use of this
private directory until exit, including during cleanup. POSIX rename
cannot enforce a source inode check against a process that can modify
the private contents. Moving between parents can require owner write
access. For a read-only output the writer checks the final mode before
the rename and removes temporary owner write access immediately after
it. Interruption or loss of access can leave that bit set on a complete
set or leave hidden scratch directories. Require a successful exit
before using the output. Cleanup preserves files whenever it cannot verify
that the staging name still points to the directory it opened. Allow
room for a full set even on failure. The four headerless files use
network byte order and occupy 245,000,000 bytes at five million rows.
The generator can also produce standalone fixtures outside the
2 to 5,000,000 row range accepted by `wide-check` and `emit-ipv4`.

| File | Row bytes | Fields |
|---|---:|---|
| `ipv4.bin` | 4 | IPv4 source for offline XDP |
| `host128.bin` | 16 | IPv6 host in 2001:db8::/32 with 16 hosts per /64 |
| `flows.bin` | 13 | IPv4 source, destination, source port, destination port, protocol |
| `flow128.bin` | 16 | 24-bit tenant followed by the same 13-byte tuple |

The reader zero-extends 13-byte tuples into the SDK's two-word key.
The tenant is an additional namespace. A pair of IPv6 addresses plus
ports and protocol would need more than 128 bits. The synthetic port
pair is a permutation of the input row number. These structured keys
do not establish how well a production flow table will compress.

The native SDK plans a projection using varying or distinguishing bits
of sorted key pairs. Its fallback can also verify a low window or a
seeded fold. The checker builds a 64-bit CompactPilot projection, maps
each slot back to its one-based input row and calls
`PhOnlineJitFind128Batch`. The SDK compares the original key before
returning a slot. A miss becomes row zero. The checker tests every row,
then flips a network bit for hosts or the low protocol bit for flows and
confirms absence independently against a sorted copy. It rejects files
with duplicate keys, partial records or a near-miss control that is a
member. Supply 2 to 5,000,000 rows in the declared format.

The `projected-aliases` test uses a different set that needs bits from
both words. It changes an omitted bit and checks that both scalar and
batched lookups reject the resulting aliases for Chm01 and CompactPilot.
Lookups run on the CPU. Outside benchmark mode a CUDA-enabled SDK
can build CompactPilot on the GPU. Leave `PERFECT_HASH_PILOT_CUDA`
unset or set it to `0` for CPU-only verification. The optional XDP
path uses only IPv4.

### Check Windows DLL staging

Pass the directory containing the installed shared SDK's
`PerfectHashConfig.cmake`. Adjust the path if the SDK was installed
with a custom `PERFECTHASH_INSTALL_CMAKEDIR`. Match the generator
(`-G`), platform (`-A`) and toolset (`-T`) to the SDK as needed.
Omitted options use CMake defaults. For example, from this directory
on Windows with Visual Studio 2022 and an x64 SDK, run

```powershell
python -B test_runtime.py C:/ph-sdk/lib/cmake/PerfectHash -G "Visual Studio 17 2022" -A x64
```

For an ARM64 SDK use `-A ARM64` with Visual Studio. With Ninja, omit
`-A` and run from a developer shell targeting the SDK's architecture.
The test verifies the selected config file and creates a temporary
Release build under the working directory. It puts executables in
separate directories and builds each target alone. Only that target's
DLL should appear. After the copy is deleted, an incremental build
should restore it without relinking.

## Reproduce the lookup measurements

Enable `NETWORKING_ABSL=ON` with an installed Abseil CMake package and
`xxhash.h` for the optional flat hash map. To override header discovery,
pass a single absolute directory, e.g. `'-DXXHASH_PATH=/opt/xxhash/include'`.
Use a plain path for incremental builds. A semicolon in a header path
can make Ninja recompile the checker on every build. On Windows with a
shared build of Abseil, add its DLL directory to `PATH` before running
CTest or `wide-check`. Choose the compiler target for the executing CPU
as in the prefix section. Multi-config builds check all configurations
by default. For a Release-only dependency, select
`-DCMAKE_TRY_COMPILE_CONFIGURATION=Release` and build with
`--config Release`. For example, after building
and extracting the snapshots above, use these commands on a Linux host
with logical CPU 0 available.

```sh
(
set -e
run_lookup() { taskset -c 0 "$@" --bench local 262144 7; }
run_lookup build/lookup/route-check 6 build/v6.bin
run_lookup build/lookup/route-check 4 build/v4.bin
run_lookup build/lookup/wide-check host128 build/rules/host128.bin
run_lookup build/lookup/wide-check flow104 build/rules/flows.bin
run_lookup build/lookup/wide-check flow128 build/rules/flow128.bin
)
```

Each command prints a separate CSV. Use an odd number of repetitions.
Each method builds once, warms up once per workload and reports the median
resident pass in nanoseconds. The pass includes writing the payload IDs.
The checker compares every result with the oracle after each pass.
Input decoding, query generation, warmup and validation are outside the
timed regions. Each construction includes its own index and payload setup.
The two PhPrefix modes share one build. If the fixed-size CHM search
exhausts its candidates, the CSV identifies the scalar fallback as
`PhPrefixSorted` and retains the other methods. To exercise that path,
build the prefix example with `-DNETWORKING_FORCE_SORTED=ON`
and run the `route-streams` test. For exact keys each SDK build
includes opening a context, projection, solving and mapping slots to
input rows. `Chm01Portable` uses the uncompiled checked lookup because
LLVM cannot compile the bipartite layout. CompactPilot setup includes
automatic backend selection and compilation where available. The
diagnostics report the installed backend. This does not identify every
instruction executed. The SDK handles 128-bit batches in chunks of 64.
With a CompactPilot footprint of at least 256 KiB and an installed
probe without prefetch, full chunks use the portable prefetch path.
This covers every timed chunk in the five-million-key CompactPilot
trials here. They request width one and use 262,144 queries per pass. If the 32-bit projection or
CHM search exhausts its candidates, the checker prints a diagnostic
and omits Chm01 timing. The CompactPilot trial runs independently.

- For routes, uniform queries sample addresses. Zipf(1) samples a shuffled
  list of networks and fills in random host bits. The radix oracle resolves
  any more-specific route. The third stream selects only the default route
  when one exists, or a genuine miss otherwise. Both snapshots contain /0.
  If more specific routes cover the whole address space, the checker
  reports the omission on standard error and keeps the other streams.
- For exact keys, uniform and Zipf(1) sample input rows. All miss queries
  change a network or protocol bit. The chain baseline stores one-based
  links in a contiguous node array, with a power-of-two bucket count.
  Abseil uses `flat_hash_map` with XXH3.
- Bytes describe lookup storage. For exact SDK tables this is the packed
  index, projection plan, 16 verification bytes and a four-byte payload
  per key. Chains count allocated buckets and nodes. Abseil counts slot
  capacity times the value size plus one control byte per slot. These
  figures exclude allocator and SDK runtime overhead, compiled code,
  build scratch, input data and query buffers. They are not process RSS.

For a batch of N queries and a median pass p in nanoseconds, throughput
in millions of lookups per second is 1000 N / p. Compare setup A plus K
passes with the baseline using the strict inequality
`A + K*p < A_ref + K*p_ref`. When p is smaller, the first winning pass
is `max(1, floor((A - A_ref) / (p_ref - p)) + 1)`. A slower lookup can
only win temporarily if its setup is cheaper.

### What the two runs showed

[All 120 measurements](measurements.csv) use 262,144 queries per pass
and seven measured passes on one pinned CPU thread. These are CPU
lookups on a Threadripper PRO 7975WX and a DGX Spark GB10. The table
shows setup A and median pass p in milliseconds, decimal MB of index
and result storage, and millions of lookups per second. Crossover counts
use the unrounded nanoseconds in the CSV.

| CPU | Input | Method | A (ms) | p (ms) | MB | M/s |
|---|---|---|---:|---:|---:|---:|
| 7975WX | IPv6 Zipf | multibit | 16.58 | 6.673 | 8.86 | 39.29 |
| 7975WX | IPv6 Zipf | PhPrefix | 60.75 | 44.126 | 13.75 | 5.94 |
| 7975WX | IPv4 Zipf | DIR-24-8 | 44.91 | 0.404 | 68.91 | 649.49 |
| 7975WX | host128 uniform | AbseilXXH3 | 197.75 | 6.839 | 209.72 | 38.33 |
| 7975WX | host128 uniform | CompactPilot | 1564.58 | 4.819 | 101.66 | 54.40 |
| GB10 | host128 uniform | AbseilXXH3 | 114.62 | 4.661 | 209.72 | 56.25 |
| GB10 | host128 uniform | CompactPilot | 1068.93 | 4.260 | 101.66 | 61.53 |
| 7975WX | flow104 miss | AbseilXXH3 | 196.43 | 1.433 | 209.72 | 182.93 |
| 7975WX | flow104 miss | CompactPilot | 1711.51 | 2.915 | 101.66 | 89.94 |

On uniform IPv6 host hits, CompactPilot first beat Abseil including
setup at pass 677 on the 7975WX and 2,383 on GB10. For the 104-bit
all-miss stream, Abseil beat CompactPilot at every reuse count on
both CPUs. Including setup, chaining was cheapest for passes 1 to 8
on the 7975WX. Abseil took the lead at pass 9 there and pass 1 on
GB10. Multibit beat PhPrefix on IPv6 Zipf for both setup and lookup. The wide 32-bit
projection search exhausted its candidates for all three five-million-key
sets. Each 64-bit plan used bits from both words. These experiments
measure no kernel, NIC or packet forwarding costs.

### Check the xxHash header override

This optional Linux regression test uses Clang and Ninja. Run it from
this directory with the SDK above installed, an Abseil package on the
CMake search path and `XXHASH_HEADER` set to the absolute path of a
working `xxhash.h`. It leaves the builds and logs under `build/`.
The first configuration must reject a directory named `xxhash.h` even
with a fallback header available. A deliberate error then tests which
header the configuration probe reads. Finally, Clang traces the header
selected for the actual build.

```sh
(
set -eu
work=$(mktemp -d "$PWD/build/xxhash.XXXXXXXX")
inc="$work/"'include;test-$<CONFIG>'
mkdir "$inc"
configure_wide_check() {
    cmake -G Ninja -S . -B "$1" -DCMAKE_BUILD_TYPE=Release \
      -DNETWORKING_TEST_WIDE=ON -DNETWORKING_ABSL=ON \
      -DCMAKE_PREFIX_PATH="$PWD/build/ph-sdk" \
      -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_FLAGS=-H \
      "-DXXHASH_PATH=$inc"
}
mkdir "$inc/xxhash.h"
if (export CPLUS_INCLUDE_PATH="$(dirname "$XXHASH_HEADER")"
    configure_wide_check "$work/bad") > "$work/bad.log" 2>&1; then
    exit 1
fi
grep -F 'XXHASH_PATH must contain xxhash.h' "$work/bad.log"
rmdir "$inc/xxhash.h"
echo '#error wide_probe_selected_override' > "$inc/xxhash.h"
if configure_wide_check "$work/probe" > "$work/probe.log" 2>&1; then
    exit 1
fi
grep -F 'wide_probe_selected_override' "$work/probe.log"
cp "$XXHASH_HEADER" "$inc/xxhash.h"
configure_wide_check "$work/real"
cmake --build "$work/real" --target wide-check > "$work/build.log" 2>&1
grep -F '/include;test-$<CONFIG>/xxhash.h' "$work/build.log"
)
```

## Optional XDP bytecode test

On little-endian 64-bit Linux, install Linux UAPI and libbpf headers,
Clang with BPF support and LLVM object tools. Use a uBPF build with ELF
support. The emitter needs the online SDK's deterministic seed and CUDA
table export APIs. Earlier SDKs such as v0.74.0 lack them. CMake
checks that the selected SDK can compile and link the emitter.

Build the [online SDK](#build-the-online-sdk) first. From this example
directory, install uBPF and build the offline tests.

```sh
(
set -e
PH_SDK="$PWD/build/ph-sdk"
git clone https://github.com/iovisor/ubpf.git build/ubpf
git -C build/ubpf switch --detach 59f74ef200ccb346a9d6e0b67bfc361f8afea12e
cmake -S build/ubpf -B build/vm -DCMAKE_BUILD_TYPE=Release \
  -DUBPF_ENABLE_INSTALL=ON -DUBPF_SKIP_EXTERNAL=ON \
  -DUBPF_INSTALL_GIT_HOOKS=OFF -DCMAKE_INSTALL_PREFIX="$PWD/build/sdk"
cmake --build build/vm --config Release --target install
cmake -S . -B build/xdp -DNETWORKING_TEST_XDP=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="${PH_SDK:?};$PWD/build/sdk"
cmake --build build/xdp --config Release
ctest --test-dir build/xdp -C Release --output-on-failure -V
)
```

Override `BPF_CLANG`, `BPF_OBJDUMP`, `BPF_OBJCOPY`, `BPF_INCLUDE` (parent
of `bpf/bpf_helpers.h`) or `ARCH_INCLUDE` (parent of `asm/types.h`) at
configure time for nonstandard installations. Use absolute paths for
overrides. The build checks the unversioned Clang first and then versioned
names from 23 through 14. It probes object tools beside Clang first,
then beside its resolved path, then in the normal search directories.
At each location it prefers the matching major version, then the
unversioned name, then other suffixes from 23 through 14.

CMake 3.25+ can reject individual executables during discovery. On
3.20–3.24, if a rejected tool reappears, the example retries the
remaining `PATH` directories when environment searches are enabled.
Use absolute tool overrides if discovery still fails. For example,
older CMake versions cannot exclude multiple search roots with
unmatched brackets together or reliably distinguish tools with the
same relative path under different sysroots.

The VM needs an available address
below 4 GiB to represent the XDP context's data pointers. If the initial
hints are busy, the harness checks gaps in `/proc/self/maps` with
non-replacing hints. If procfs is unavailable it tries individual
pages.

BPF Clang uses `BPF_INCLUDE` only for quoted helper headers. To select
a Linux UAPI tree explicitly, set `BPF_UAPI_INCLUDE` to the parent of
`linux/bpf.h`. For a combined SDK, set both variables to its include
directory. For angle-bracket includes BPF Clang searches that UAPI root
when specified, then `ARCH_INCLUDE` if available, then its default paths.
A complete UAPI tree can supply `asm/types.h` itself. Native replay
uses the uBPF SDK and compiler headers, adding `ARCH_INCLUDE` if explicitly
set or if the initial native build probe fails.

For each backend, `emit-ipv4` takes sorted or unsorted distinct IPv4 keys
and writes a header and a matching map image to new files.
It builds bipartite Chm01 with 32-bit assignments and XorShiftMultiplyRX,
or CompactPilot with a little-endian remap followed by packed pilot bytes.
The latter uses four 32-bit partial products for the high half of a
64-bit multiplication.
The one-element array's value starts with two 32-bit words for the
rule count and index length in words. The padded index follows, then
one full 32-bit key per occupied slot. The payload is implicit in
membership. Replay requires a nonzero declared index length and a rule
count matching the fixture. It checks that the image contains exactly
`8 + 4 * (index words + rule count)` bytes before running the program.
The classifier returns `XDP_PASS` if either the declared rule count
or index length differs from the compiled constant. This includes
an uninitialized map value. Equal dimensions cannot identify a
build. Always generate the constants and image together.

`check_bpf.py` specializes `classifier.bpf.c` with each header, disassembles
the object, checks the instruction graph, then runs the same ELF entry
point in the uBPF interpreter with a simulated array lookup. Use verbose
CTest output to inspect the disassembly. The test checks all 1,001
members, mixed probes, a guaranteed miss, every header truncation,
a complete and a truncated payload, the Don't Fragment flag, fragment
offsets, unsupported headers, a missing map value, an uninitialized
value and each nonzero dimension mismatch. An additional pass
samples only members and checks that the explicit nonmember accounts
for exactly one verified miss.

The synthetic test uses `--test-missing-hint` to withhold one preferred
address and check the skip report with writable and unwritable stdout.
The `occupied-xdp` test first checks a synthetic mapping list covering
the entire low address range. It then replays both classifiers with
all 15 preferred addresses reserved, repeats the replay with an
unavailable mapping list and checks that reservations are intact. CTest
reports a skip if another mapping, such as sanitizer shadow memory,
prevents the harness from reserving all 15 addresses.

A direct emitter run also checks cleanup after a file size limit
interrupts a map write. This check is skipped for wrapped commands so
the limit cannot affect a launcher's own output. Only use this harness
on trusted, locally generated objects.

The `multipart-xdp` test checks that 262,144 generated keys produce
multiple CompactPilot parts and replays members and misses. The
`relative-xdp` test reads `test-ipv4.keys` as four consecutive network-order
addresses in 16 bytes. A fresh out-of-source build puts an invalid file
of the same name in the working directory to catch path resolution errors.

The emitter requires Linux `O_TMPFILE` and hard links in each output
directory. When the kernel denies `AT_EMPTY_PATH`, it also needs
`/proc/self/fd` for the descriptor link. For outputs in the same
directory, choose new ASCII filenames that differ by more than case.
This rules out Unicode normalization and case-folding aliases. Both files are
written and synced without names before either is linked. A failed
write releases the unnamed data on close even on a full filesystem.

Use a private directory and require a successful exit before using
the pair. Each link is exclusive. Interruption or a filesystem-specific
alias can leave one complete output. The emitter never removes a
published name. Use fresh paths on retry.

Both the emitter and replay accept 2 through 5,000,000 distinct
addresses. Pass the original rule file to replay. Generate the
files above for the five-million-rule case and reconfigure the same build.
Relative values of `NETWORKING_IPV4_KEYS` start in this example's source
directory. Use an absolute path for fixtures stored elsewhere. The index
and image sizes printed exclude builder scratch and kernel overhead.

```sh
cmake -S . -B build/xdp -DNETWORKING_IPV4_KEYS="$PWD/build/rules/ipv4.bin" &&
  cmake --build build/xdp --config Release &&
  ctest --test-dir build/xdp -C Release --no-tests=error -R '^extra-xdp$' -V
```

The classifier drops matching source addresses in untagged, unfragmented
IPv4 fixtures without IP options. Missing data, unsupported layouts,
truncated frames and nonmembers pass. This example does no checksum
validation. It never attaches to an interface. No kernel map allocation,
verifier acceptance, JIT performance or line rate follows from these tests.
